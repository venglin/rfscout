"""Core DSP: spectra, noise floor, signal detection, phase-continuous channelizer, FM discriminator."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.fft as sfft
from scipy import ndimage, signal


# ----------------------------------------------------------------------------- spectra

def spectrogram(iq, nfft: int = 4096, max_frames: int = 6000, skip_s: float = 0.0,
                max_seconds: float | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """Power spectrogram (dB) of an IQFile, evenly sub-sampled to at most ``max_frames`` frames.

    Returns (P_db [frames x nfft], frequency axis in Hz (absolute), seconds per frame step).
    """
    n0 = int(skip_s * iq.fs)
    n1 = iq.n_samples if max_seconds is None else min(iq.n_samples, n0 + int(max_seconds * iq.fs))
    nfr = max(1, (n1 - n0) // nfft)
    step = max(1, nfr // max_frames)
    w = np.hanning(nfft).astype(np.float32)
    rows = []
    batch = 64
    ks = list(range(0, nfr, step))
    for i in range(0, len(ks), batch):
        blk = np.stack([iq.read(n0 + k * nfft, nfft) for k in ks[i:i + batch]])
        if blk.shape[1] < nfft:
            break
        rows.append(np.abs(sfft.fftshift(sfft.fft(blk * w, axis=1, workers=-1), axes=1)) ** 2)
    P = 10 * np.log10(np.concatenate(rows) + 1e-3)
    f = iq.fc + sfft.fftshift(sfft.fftfreq(nfft, 1 / iq.fs))
    return P.astype(np.float32), f, step * nfft / iq.fs


def welch(z: np.ndarray, fs: float, nperseg: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided Welch PSD, fftshifted (frequency offsets from the centre)."""
    nperseg = int(min(nperseg, max(16, len(z))))
    fr, P = signal.welch(z, fs, nperseg=nperseg, return_onesided=False, detrend=False)
    return np.fft.fftshift(fr), np.fft.fftshift(P)


def noise_floor(spec_db: np.ndarray, bins: int = 201) -> np.ndarray:
    """Noise floor estimate across frequency: running median (robust to signals narrower than ``bins``)."""
    bins = int(bins) | 1
    if bins >= len(spec_db):
        return np.full_like(spec_db, np.median(spec_db))
    return signal.medfilt(spec_db, bins)


# ----------------------------------------------------------------------------- detection

@dataclass
class Detection:
    f_hz: float                 # centre of the occupied interval (absolute)
    f_peak_hz: float            # strongest bin
    bw_hz: float                # width at half the peak excess (in dB)
    snr_db: float               # peak excess over floor (max-hold or mean, whichever found it)
    snr_median_db: float = 0.0  # excess of the median-over-time spectrum (continuous part of the signal)
    duty: float = 0.0           # fraction of frames with the peak region > floor + thr
    first_s: float = 0.0
    last_s: float = 0.0
    n_bursts: int = 0
    found_by: str = ''
    flags: list = field(default_factory=list)
    burst_times_s: list = field(default_factory=list)   # start of each burst (weak-burst search only)
    period_s: float | None = None                       # repetition period, if the bursts are regular

    def as_dict(self):
        d = dict(self.__dict__)
        d.pop('best', None)
        for k in ('f_hz', 'f_peak_hz', 'bw_hz'):
            d[k] = round(d[k], 1)
        for k in ('snr_db', 'snr_median_db'):
            d[k] = round(d[k], 1)
        d['duty'] = round(d['duty'], 4)
        d['first_s'] = round(d['first_s'], 3)
        d['last_s'] = round(d['last_s'], 3)
        if not self.burst_times_s:                      # only for signals from the weak-burst search
            del d['burst_times_s'], d['period_s']
        return d


def _interval(ex: np.ndarray, i: int, level: float) -> tuple[int, int]:
    a = i
    while a > 0 and ex[a - 1] > level:
        a -= 1
    b = i
    while b < len(ex) - 1 and ex[b + 1] > level:
        b += 1
    return a, b


def detect(P_db: np.ndarray, f: np.ndarray, frame_s: float, usable: np.ndarray | None = None,
           thr_mean: float = 4.0, thr_max: float = 14.0, thr_duty: float = 10.0,
           floor_bins: int = 201, t0: float = 0.0) -> tuple[list[Detection], np.ndarray]:
    """Find signals in a spectrogram.

    Continuous signals are found in the time-averaged and the median spectrum (low threshold,
    averaging gain; the median ignores impulsive interference), bursts in the max-hold spectrum
    (higher threshold). The floor is a running median across
    frequency of the per-bin *median over time*, so a continuous carrier does not raise its own
    floor (a lesson from trigger recorders that learned the floor at start-up and went blind to
    signals already on the air). Returns (detections sorted by frequency, floor_db).
    """
    lin = 10 ** (P_db / 10)
    mean = 10 * np.log10(lin.mean(0))
    mxh = P_db.max(0)
    floor = noise_floor(np.median(P_db, 0), floor_bins)
    usable = np.ones(len(f), bool) if usable is None else usable
    df = f[1] - f[0]
    found: list[tuple[int, int, int, float, str]] = []
    # Each detector is compared with a running median of *its own* spectrum: impulsive wideband
    # interference (e.g. Wi-Fi bursts leaking into the receiver) lifts the mean and the max-hold
    # everywhere, and must not turn the whole band into one "signal".
    med = np.median(P_db, 0)
    for name, S, thr in (('mean', mean - noise_floor(mean, floor_bins), thr_mean),
                         ('median', med - floor, thr_mean),          # robust to impulsive interference
                         ('maxhold', mxh - noise_floor(mxh, floor_bins), thr_max)):
        ex = np.where(usable, S, -99.0)
        pk, _ = signal.find_peaks(ex, height=thr, prominence=thr / 2, distance=3)
        for i in pk[np.argsort(-ex[pk])]:
            a, b = _interval(ex, i, max(ex[i] / 2, thr * 0.75))
            found.append((a, b, int(i), float(ex[i]), name))
    # merge overlapping intervals, keep the strongest peak as representative
    found.sort(key=lambda r: r[0])
    merged: list[list] = []
    for a, b, i, s, name in found:
        if merged and a <= merged[-1][1] + 1:
            m = merged[-1]
            m[1] = max(m[1], b)
            if s > m[3]:
                m[2], m[3] = i, s
            if name not in m[4]:
                m[4].append(name)
        else:
            merged.append([a, b, i, s, [name]])
    dets = []
    act_all = P_db > (floor + thr_duty)
    for a, b, i, s, names in merged:
        lo, hi = max(a, i - 2), min(b, i + 2)
        act = act_all[:, lo:hi + 1].any(1)
        on = np.flatnonzero(act)
        d = np.diff(np.r_[0, act.astype(np.int8), 0])
        dets.append(Detection(
            f_hz=float((f[a] + f[b]) / 2), f_peak_hz=float(f[i]), bw_hz=float((b - a + 1) * df),
            snr_db=s, snr_median_db=float(med[i] - floor[i]), duty=float(act.mean()),
            first_s=t0 + float(on[0] * frame_s) if len(on) else 0.0,
            last_s=t0 + float(on[-1] * frame_s) if len(on) else 0.0,
            n_bursts=int((d == 1).sum()), found_by='+'.join(names)))
    return dets, floor


def wide_blocks(P_db: np.ndarray, f: np.ndarray, usable: np.ndarray, min_width: float = 0.9e6,
                thr: float = 5.0) -> list[tuple[int, int]]:
    """Bin ranges (first, last) of raised blocks at least ``min_width`` wide.

    ``detect`` measures against a running median about 400 kHz wide, which follows the top of a
    wider signal and cuts it into fragments. Here the reference is one level for the whole band.
    """
    df = f[1] - f[0]
    lin = (10 ** (P_db / 10)).mean(0)
    k = max(3, int(200e3 / df)) | 1                  # bridges the gaps between the subcarriers of an idle LTE cell
    S = 10 * np.log10(np.convolve(lin, np.ones(k) / k, 'same') + 1e-12)
    ref = np.percentile(10 * np.log10(lin[usable] + 1e-12), 20)
    up = usable & (S > ref + thr)
    d = np.diff(np.r_[0, up.astype(np.int8), 0])
    out = []
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        hot = a + np.flatnonzero(10 * np.log10(lin[a:b] + 1e-12) > max(ref + thr, S[a:b].max() - 10))   # undo the smearing
        if len(hot) and (hot[-1] - hot[0] + 1) * df >= min_width:
            out.append((int(hot[0]), int(hot[-1])))
    return out


def repetition_period(t: list[float], tol: float = 0.3) -> float | None:
    """Period of start times ``t`` (>= 3) when every interval is a multiple of the shortest one."""
    d = np.diff(np.sort(np.asarray(t, float)))
    if len(d) < 2 or d.min() < 2.0:
        return None
    k = np.round(d / d.min())
    p = float(d.sum() / k.sum())
    return round(p, 2) if np.all(np.abs(d - k * p) < tol) else None


def weak_bursts(iq, nfft: int, skip_s: float = 0.0, max_seconds: float | None = None, busy: list | None = None,
                block_s: float = 0.05, nsigma: float = 8.0) -> list[Detection]:
    """Find narrow transmissions of about 0.05-2 s that are too weak for single frames and too short
    for the average of the whole recording (e.g. a distant 433 MHz sensor: 0.5 s once a minute).

    Every sample is used. Spectra are averaged over ``block_s``, divided by the median over time of
    each bin (removes steady lines) and by the local median over frequency (removes level changes
    and broad interference), then compared with the measured scatter in windows of 0.1 and 0.4 s.
    ``busy``: (lo, hi) ranges already explained by other detections. One Detection per frequency.
    """
    n0 = int(skip_s * iq.fs)
    n1 = iq.n_samples if max_seconds is None else min(iq.n_samples, n0 + int(max_seconds * iq.fs))
    k = max(4, int(round(max(block_s, (n1 - n0) / iq.fs / 12000) * iq.fs / nfft)))      # memory bound for long files
    nb = (n1 - n0) // (k * nfft)
    dt = k * nfft / iq.fs
    if nb * dt < 3.0 or nb < 30:
        return []
    f = iq.fc + sfft.fftshift(sfft.fftfreq(nfft, 1 / iq.fs))
    df = f[1] - f[0]
    use = (np.abs(f - iq.fc) <= 0.45 * iq.fs) & (np.abs(f - iq.fc) > max(15e3, 5 * df))
    lo, hi = np.flatnonzero(use)[[0, -1]]
    use = use[lo:hi + 1]
    f = f[lo:hi + 1]
    w = np.hanning(nfft).astype(np.float32)
    A = np.empty((nb, len(f)), np.float32)
    for i in range(nb):
        z = iq.read(n0 + i * k * nfft, k * nfft).reshape(k, nfft)
        X = sfft.fft(z * w, axis=1, workers=-1)
        A[i] = sfft.fftshift((X.real ** 2 + X.imag ** 2).mean(0))[lo:hi + 1]
    for a, b in busy or []:
        use &= ~((f >= a - 3 * df) & (f <= b + 3 * df))
    A /= np.median(A, 0) + 1e-20
    A = ndimage.uniform_filter1d(A, 3, axis=1)
    side = max(9, int(60e3 / df)) | 1
    for i in range(nb):                                      # local level, sampled every few bins to stay fast
        step = max(1, side // 16)
        m = ndimage.median_filter(A[i, ::step], size=max(5, side // step) | 1, mode='nearest')
        A[i] /= np.interp(np.arange(A.shape[1]), np.arange(0, A.shape[1], step), m)
    hot = np.zeros(A.shape, bool)
    score = np.zeros(A.shape, np.float32)
    for win in sorted({max(1, int(round(0.1 / dt))), max(1, int(round(0.4 / dt)))}):
        B = ndimage.uniform_filter1d(A, win, axis=0) - 1 if win > 1 else A - 1
        mad = 1.4826 * np.median(np.abs(B[:, use]), axis=0) if use.any() else np.ones(1)
        sig = np.full(A.shape[1], np.inf, np.float32)
        sig[use] = np.maximum(mad, np.median(mad))           # a restless bin needs a stronger burst
        B = B / sig
        hot |= B > nsigma
        np.maximum(score, B, out=score)
    lab, _ = ndimage.label(ndimage.binary_closing(hot, np.ones((5, 3))) | hot, np.ones((3, 3)))
    ev = []
    for s in ndimage.find_objects(lab):
        t0, t1 = s[0].start, s[0].stop
        a, b = s[1].start, s[1].stop
        if (t1 - t0) > 0.5 * nb or (b - a) * df > 60e3:      # not a burst, or not narrow
            continue
        prof = np.maximum(A[t0:t1].mean(0)[a:b] - 1, 0)
        lev = A[t0:t1, a:b].mean(1) - 1
        half = np.flatnonzero(lev > 0.5 * lev.max())         # the averaging window blurs the edges
        if len(half):
            t0, t1 = t0 + int(half[0]), t0 + int(half[-1]) + 1
        ev.append((float((prof * f[a:b]).sum() / (prof.sum() + 1e-20)), t0 * dt, (t1 - t0) * dt, (b - a) * df,
                   float(A[t0:t1, a:b].mean(0).max()), float(score[s].max())))
    ev.sort()
    groups: list[list] = []
    for e in ev:
        if groups and e[0] - groups[-1][-1][0] < max(1.2 * df, 1.5e3):
            groups[-1].append(e)
        else:
            groups.append([e])
    out = []
    for g in groups:
        g.sort(key=lambda e: e[1])
        best = max(g, key=lambda e: e[5])
        t = [skip_s + e[1] for e in g]
        out.append(Detection(
            f_hz=float(np.median([e[0] for e in g])), f_peak_hz=best[0], bw_hz=float(np.median([e[3] for e in g])),
            snr_db=float(10 * np.log10(max(best[4] - 1, 1e-3))), duty=float(sum(e[2] for e in g) / (nb * dt)),
            first_s=t[0], last_s=t[-1] + g[-1][2], n_bursts=len(g), found_by=f'burst_average ({best[5]:.0f} sigma)',
            burst_times_s=[round(x, 2) for x in t], period_s=repetition_period(t)))
        out[-1].best = (skip_s + best[1], best[2])           # not a dataclass field: used by scan only
    return out


# ----------------------------------------------------------------------------- channelizer

def _smooth_size(fs: float) -> int:
    """FFT block ~0.16 s, a multiple of 16 and FFT-friendly (fs multiple of 100 kHz -> 5-smooth)."""
    nb = int(round(fs * 0.16 / 16)) * 16
    while sfft.next_fast_len(nb) != nb:
        nb += 16
    return nb


class Channelizer:
    """Streaming overlap-save FFT channelizer: one big FFT per block, any number of channels.

    Each channel takes ``K`` FFT bins around its centre, applies a raised-cosine taper (flat to
    0.36 * out_fs, zero at 0.48 * out_fs) and an inverse FFT of size K -> complex baseband at
    ``out_fs = fs * K / NB`` (multiples of 100 Hz with the default block size).

    Two details make the output phase-continuous across blocks (verified: the instantaneous
    frequency of a pure carrier shows no steps at block joints):
    * the taper is given a linear phase = delay of OV/2 input samples, so its impulse response is
      causal within the discarded overlap instead of wrapping around the block;
    * every block is multiplied by exp(-2j*pi*k0*(start mod NB)/NB), which continues the mixing
      oscillator of bin k0 from where the previous block ended.
    """

    def __init__(self, fs: float, nb: int | None = None):
        self.fs = float(fs)
        self.nb = nb or _smooth_size(fs)
        if self.nb % 16:
            raise ValueError('block size must be a multiple of 16')
        self.ov = self.nb // 16
        self.hop = self.nb - self.ov
        self.tail = np.zeros(self.ov, np.complex64)
        self.blk = 0
        self.channels: dict = {}
        self._buf = np.zeros(0, np.complex64)

    def add(self, key, f_offset: float, out_fs: float) -> dict:
        """Add a channel at ``f_offset`` Hz from the stream centre. Returns its parameters."""
        k = max(16, int(round(out_fs * self.nb / self.fs / 16)) * 16)
        k0 = int(round(f_offset / self.fs * self.nb))
        ofs = self.fs * k / self.nb
        fo = np.fft.fftfreq(k, 1 / ofs)
        taper = (0.5 + 0.5 * np.cos(np.pi * np.clip((np.abs(fo) - 0.36 * ofs) / (0.12 * ofs), 0, 1)))
        taper = (taper * np.exp(-2j * np.pi * fo * (self.ov // 2) / self.fs)).astype(np.complex64)
        idx = (k0 + np.fft.fftfreq(k, 1 / k).astype(int)) % self.nb
        ch = dict(key=key, k0=k0, K=k, out_fs=ofs, f_offset=k0 * self.fs / self.nb, taper=taper, idx=idx,
                  drop=self.ov * k // self.nb, scale=k / self.nb)
        self.channels[key] = ch
        return ch

    def remove(self, key):
        self.channels.pop(key, None)

    def _block(self, x: np.ndarray) -> dict:
        X = sfft.fft(np.concatenate([self.tail, x]), workers=-1)
        start = self.blk * self.hop - self.ov
        out = {}
        for key, c in self.channels.items():
            z = sfft.ifft(X[c['idx']] * c['taper']) * c['scale']
            z = z[c['drop']:] * np.exp(-2j * np.pi * c['k0'] * (start % self.nb) / self.nb)
            out[key] = z.astype(np.complex64)
        self.tail = x[-self.ov:].copy()
        self.blk += 1
        return out

    def process(self, x: np.ndarray) -> dict:
        """Feed any number of samples; returns {key: output samples} for completed blocks."""
        self._buf = np.concatenate([self._buf, x.astype(np.complex64, copy=False)])
        res: dict = {k: [] for k in self.channels}
        while len(self._buf) >= self.hop:
            blk, self._buf = self._buf[:self.hop], self._buf[self.hop:]
            if not self.channels:
                self.tail = blk[-self.ov:].copy()
                self.blk += 1
                continue
            for k, z in self._block(blk).items():
                res.setdefault(k, []).append(z)
        return {k: (np.concatenate(v) if v else np.zeros(0, np.complex64)) for k, v in res.items()}

    def reset_stream(self):
        """Call after a gap in the input (device restart): forget the overlap history."""
        self.tail[:] = 0
        self._buf = np.zeros(0, np.complex64)


def extract(iq, channels: list[tuple], max_seconds: float | None = None, skip_s: float = 0.0) -> dict:
    """Extract narrowband channels from an IQFile in one pass.

    channels: list of (key, f_abs_hz, out_fs). Returns {key: (z, out_fs, f_abs_actual)}.
    The first ``nb/16`` output-equivalent samples (filter start-up) are dropped.
    """
    ch = Channelizer(iq.fs)
    for key, f_abs, ofs in channels:
        ch.add(key, f_abs - iq.fc, ofs)
    n0 = int(skip_s * iq.fs)
    n1 = iq.n_samples if max_seconds is None else min(iq.n_samples, n0 + int(max_seconds * iq.fs))
    parts: dict = {k: [] for k, _, _ in channels}
    for _, x in iq.chunks(ch.hop * 4, n0, n1):
        for k, z in ch.process(x).items():
            parts[k].append(z)
    out = {}
    for key, f_abs, _ in channels:
        c = ch.channels[key]
        z = np.concatenate(parts[key]) if parts[key] else np.zeros(0, np.complex64)
        out[key] = (z[c['drop']:], c['out_fs'], iq.fc + c['f_offset'])
    return out


# ----------------------------------------------------------------------------- narrowband helpers

def fm_discriminator(z: np.ndarray, fs: float) -> np.ndarray:
    """Instantaneous frequency in Hz (length len(z) - 1)."""
    return np.angle(z[1:] * np.conj(z[:-1])) * (fs / (2 * np.pi))


def mix(z: np.ndarray, f: float, fs: float) -> np.ndarray:
    return (z * np.exp(-2j * np.pi * f / fs * np.arange(len(z)))).astype(np.complex64)


def lowpass(z: np.ndarray, cutoff: float, fs: float, taps: int = 129) -> np.ndarray:
    cutoff = min(cutoff, fs * 0.49)
    return signal.lfilter(signal.firwin(taps, cutoff, fs=fs), 1, z).astype(z.dtype)


def suppress_neighbours(z: np.ndarray, fs: float, half: float) -> np.ndarray:
    """Reduce strong lines outside +-``half`` Hz to the noise level of the outer part of the channel.

    For wide signals: the receiver's DC spike or a neighbour next to the signal can be stronger in one bin
    than the signal itself. The outer noise stays, because the noise estimate needs it.
    """
    n = sfft.next_fast_len(len(z))
    Z = sfft.fft(z, n, workers=-1)
    f = np.abs(np.fft.fftfreq(n, 1 / fs))
    out = (f > half) & (f < 0.48 * fs)
    if out.sum() < 100:
        return z
    mag = np.abs(Z[out])
    level = float(np.median(mag))
    Z[out] *= np.where(mag > 4 * level, level / (mag + 1e-20), 1.0).astype(np.float32)
    return sfft.ifft(Z, workers=-1)[:len(z)].astype(np.complex64)


def occupied(z: np.ndarray, fs: float, noise_psd: float | None = None, frac: float = 0.99,
             nperseg: int = 4096) -> dict:
    """Occupied bandwidth (``frac`` of excess power), centre (median of excess) and -10 dB width."""
    fr, P = welch(z, fs, nperseg)
    nd = np.percentile(P, 10) * 1.25 if noise_psd is None else noise_psd
    # a bin counts if its 5-bin neighbourhood is > 3 dB over the floor, or it is a strong line
    # (> 8 dB); lone noise outliers do not count
    above = (np.convolve(P, np.ones(5) / 5, 'same') > 2 * nd) | (P > 6 * nd)
    pk = int(np.argmax(P))
    if not above[pk]:
        return dict(bw_hz=0.0, center_hz=0.0, bw10_hz=0.0, peak_hz=0.0, line_fraction=0.0)
    # keep the cluster of above-floor bins connected to the strongest one (gaps up to 10 % of fs,
    # enough to bridge the two lobes of a wide FSK signal)
    gap = max(3, int(0.1 * len(P)))
    idx = np.flatnonzero(above)
    k = int(np.searchsorted(idx, pk))
    a = b = k
    while a > 0 and idx[a] - idx[a - 1] <= gap:
        a -= 1
    while b < len(idx) - 1 and idx[b + 1] - idx[b] <= gap:
        b += 1
    ex = np.zeros_like(P)
    sl = slice(idx[a], idx[b] + 1)
    ex[sl] = np.where(above[sl], P[sl] - nd, 0.0)
    if ex.sum() <= 0:
        return dict(bw_hz=0.0, center_hz=0.0, bw10_hz=0.0, peak_hz=0.0, line_fraction=0.0)
    c = np.cumsum(ex) / ex.sum()
    lo = fr[np.searchsorted(c, (1 - frac) / 2)]
    hi = fr[min(np.searchsorted(c, 1 - (1 - frac) / 2), len(fr) - 1)]
    above = np.flatnonzero(P > P[pk] / 10)
    line = float(ex[max(0, pk - 3):pk + 4].sum() / ex.sum())
    return dict(bw_hz=float(hi - lo + (fr[1] - fr[0])), center_hz=float(fr[np.searchsorted(c, 0.5)]),
                bw10_hz=float(fr[above[-1]] - fr[above[0]] + (fr[1] - fr[0])), peak_hz=float(fr[pk]),
                line_fraction=line)


def spectral_line(spec: np.ndarray, freqs: np.ndarray, lo: float, hi: float, guard: int = 0) -> tuple[float, float]:
    """Strongest bin in [lo, hi] and its ratio to the median of that range."""
    sel = (freqs >= lo) & (freqs <= hi)
    if sel.sum() < 5:
        return 0.0, 0.0
    s = spec[sel]
    i = int(np.argmax(s))
    return float(freqs[sel][i]), float(s[i] / (np.median(s) + 1e-20))


def runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and end (exclusive) indices of True runs."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)
