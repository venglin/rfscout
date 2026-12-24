"""Feature extraction for one signal in a narrowband complex baseband channel.

``analyze(z, fs)`` expects the signal roughly centred and the channel at least ~2x wider than
the signal (so part of the channel is noise). It returns a flat dict of numbers that the rule
classifier (``classify.py``) and humans can read. All frequencies are in Hz, times in seconds
unless the key says otherwise.

Key ideas (each one was needed to tell real signals apart in practice):
* activity is measured on the band-limited signal against a spectral noise estimate, and a weak
  but steady signal is recognised from the spectrum even if its power never crosses the
  time-domain threshold;
* constant envelope is judged against what a constant-envelope signal *plus noise* would give at
  the measured SNR: std/mean of |z|^2 = sqrt(2s+1)/(s+1) (0.55 at 7 dB), Gaussian noise gives 1.0;
* symbol rate comes from the spectral line of the transition train of the hard-sliced FM
  discriminator (FSK) or of |z|^2 (linear modulations), snapped to a list of common rates;
* FSK level count comes from the histogram of the discriminator sampled at symbol centres;
* FM audio is checked for CTCSS, a voice-band shape, data tone pairs and a 19 kHz stereo pilot;
* OOK pulse widths give a time unit (and a Manchester test: only 1T/2T durations);
* OFDM shows up as a peak in |autocorrelation| at the useful symbol time Tu (cyclic prefix).
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from .dsp import fm_discriminator, lowpass, mix, occupied, runs, spectral_line, welch

COMMON_RATES = [50, 100, 300, 512, 600, 1000, 1024, 1200, 2000, 2400, 3600, 4000, 4800, 6000, 8000,
                9600, 10000, 12500, 16000, 18000, 19200, 25000, 32768, 38400, 40000, 50000, 57600,
                76800, 100000, 115200, 125000, 250000]


def snap_rate(r: float, tol: float = 0.015) -> float | None:
    for c in COMMON_RATES:
        if abs(r - c) <= tol * c:
            return float(c)
    return None


def _hist_levels(v: np.ndarray, bins: int = 160, prom: float = 0.08) -> list[float]:
    if len(v) < 50:
        return []
    lo, hi = np.percentile(v, [0.5, 99.5])
    if hi <= lo:
        return [float(lo)]
    h, e = np.histogram(v, bins=bins, range=(lo, hi))
    hs = np.convolve(h, np.ones(5) / 5, 'same')
    pk, _ = signal.find_peaks(np.r_[0, hs, 0], prominence=hs.max() * prom, distance=bins // 16)
    pk = pk - 1
    return [float((e[i] + e[i + 1]) / 2) for i in pk]


def symbol_samples(d: np.ndarray, fs: float, rate: float, sps: int = 8) -> np.ndarray:
    """Resample a real waveform to ``sps`` samples/symbol and pick the phase with max spread."""
    n_out = int(len(d) * rate * sps / fs)
    if n_out < sps * 20:
        return np.zeros(0)
    dd = signal.resample(d, n_out)
    k = max(1, sps // 3)
    dd = np.convolve(dd, np.ones(k) / k, 'same')
    ph = max(range(sps), key=lambda p: np.var(dd[p::sps]))
    return dd[ph::sps]


def hysteresis_slice(x: np.ndarray, mid: float, h: float) -> np.ndarray:
    """Schmitt-trigger slicer (vectorised): noise near the threshold does not create glitch pairs,
    which would otherwise put a strong line at twice the symbol rate."""
    hi, lo = x > mid + h, x < mid - h
    dec = hi | lo
    idx = np.where(dec, np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    st = hi[idx].astype(np.float32)
    st[:np.argmax(dec)] = st[np.argmax(dec)] if dec.any() else 0
    return st


def transition_line(d: np.ndarray, fs: float, smooth: int, fmin: float, fmax: float) -> tuple[float, float]:
    """Symbol-rate line of a hard-sliced waveform: (freq, ratio over local median)."""
    if len(d) < 256:
        return 0.0, 0.0
    ds = np.convolve(d, np.ones(smooth) / smooth, 'same') if smooth > 1 else d
    b = hysteresis_slice(ds, np.median(ds), 0.2 * np.std(ds))
    tr = np.abs(np.diff(b))
    tr -= tr.mean()
    n = 1 << int(np.ceil(np.log2(min(len(tr), int(fs * 20)))))
    T = np.abs(np.fft.rfft(tr[:n], n))
    ft = np.fft.rfftfreq(n, 1 / fs)
    f0, r0 = spectral_line(T, ft, fmin, min(fmax, fs * 0.45))
    if r0 > 6:
        f1, coh, alts = best_rate(d, fs, f0, fmin)
        transition_line.last = (coh, alts)
        if f1 != f0:
            df = ft[1]                               # short input: 1 % of a low rate is less than one bin
            sel = np.abs(ft - f1) <= max(f1 * 0.01, df)
            loc = np.abs(ft - f1) <= max(f1 * 0.3, 3 * df)
            return f1, float(T[sel].max() / (np.median(T[loc]) + 1e-20))
    return f0, r0


def coherence(t_idx: np.ndarray, fs: float, rate: float, block_s: float = 0.04) -> float:
    """How well transition instants fit a symbol grid at ``rate``: |mean exp(2j*pi*rate*t)| per
    short block (tolerant to small rate errors), averaged. ~1 for the true rate and its
    multiples, ~0 for rate/2, rate/3 (only some boundaries carry transitions)."""
    if len(t_idx) < 8:
        return 0.0
    blk = (t_idx / (fs * block_s)).astype(int)
    ph = np.exp(2j * np.pi * rate * t_idx / fs)
    s = np.bincount(blk, ph.real) + 1j * np.bincount(blk, ph.imag)
    n = np.bincount(blk)
    ok = n >= 4
    return float(np.sum(np.abs(s[ok])) / max(n[ok].sum(), 1))


def best_rate(x: np.ndarray, fs: float, f0: float, fmin: float, mid: float | None = None,
              hyst: float | None = None) -> float:
    """Resolve harmonic ambiguity of a symbol-rate line found in waveform ``x``: for each
    candidate f0/k (k = 1..4) re-slice ``x`` with smoothing matched to that rate (0.4 symbol)
    and measure the grid coherence of the transitions; pick the lowest coherent rate."""
    cands = []
    for k in (1, 2, 3, 4):
        r = f0 / k
        if r < fmin:
            break
        sm = max(1, int(0.4 * fs / r))
        xs = np.convolve(x, np.ones(sm) / sm, 'same') if sm > 1 else x
        m = np.median(xs) if mid is None else mid
        h = 0.2 * np.std(xs) if hyst is None else hyst
        t_idx = np.flatnonzero(np.diff(hysteresis_slice(xs, m, h)) != 0)
        grid = r * (1 + np.linspace(-0.01, 0.01, 41))
        cs = [coherence(t_idx, fs, g) for g in grid]
        j = int(np.argmax(cs))
        cands.append((r, grid[j], cs[j]))
    if not cands:
        return f0
    cmax = max(c for _, _, c in cands)
    for r, g, c in sorted(cands, key=lambda t: t[0]):
        if c >= 0.75 * cmax and c > 0.2:
            alts = [round(float(g2)) for _, g2, c2 in cands if g2 != g and c2 >= 0.6 * cmax]
            return float(g), round(float(c), 3), alts
    return f0, round(float(cmax), 3), []


def refine_line(x: np.ndarray, fs: float, f0: float, rel: float = 0.02) -> float:
    """Refine a spectral line position with a long zero-padded FFT around f0."""
    n = 1 << int(np.ceil(np.log2(len(x)))) + 1
    X = np.abs(np.fft.rfft(x - x.mean(), n))
    f = np.fft.rfftfreq(n, 1 / fs)
    sel = (f > f0 * (1 - rel)) & (f < f0 * (1 + rel))
    return float(f[sel][np.argmax(X[sel])]) if sel.any() else f0


def audio_fsk_features(d: np.ndarray, fs: float, fa: float = 24000.0) -> dict:
    """Tone pair and baud of FFSK/AFSK audio carried by FM. Speech gives a broad histogram."""
    from fractions import Fraction
    fr = Fraction(fa / fs).limit_denominator(2000)
    a = signal.resample_poly(d, fr.numerator, fr.denominator)
    if len(a) < fa * 0.05:
        return {}
    b = signal.filtfilt(*signal.butter(4, [700, 3200], btype='band', fs=fa), a)
    zt = signal.hilbert(b)
    amp = np.abs(zt)[1:]
    fi = signal.medfilt(np.diff(np.unwrap(np.angle(zt))) * fa / (2 * np.pi), 9)
    on = amp > 0.3 * np.percentile(amp, 99)
    fo = fi[on]
    if len(fo) < fa * 0.03:
        return {}
    h, e = np.histogram(fo, bins=52, range=(600, 3200))
    hs = np.convolve(h, np.ones(3) / 3, 'same')
    pk, pr = signal.find_peaks(np.r_[0, hs, 0], prominence=hs.max() * 0.25, distance=6)
    pk = pk - 1
    out = {'audio_tone_peaks_hz': [round(float((e[i] + e[i + 1]) / 2)) for i in pk]}
    if len(pk) >= 2:
        top = sorted(pk[np.argsort(-hs[pk])][:2])
        f1, f2 = [float((e[i] + e[i + 1]) / 2) for i in top]
        # share of samples near the two tones: high for FSK, low for speech
        near = np.mean((np.abs(fo - f1) < 150) | (np.abs(fo - f2) < 150))
        sl = hysteresis_slice(fi, (f1 + f2) / 2, 0.15 * abs(f2 - f1))
        tr = np.abs(np.diff(sl))
        tr -= tr.mean()
        n = 1 << int(np.ceil(np.log2(len(tr))))
        T = np.abs(np.fft.rfft(tr, n))
        ft = np.fft.rfftfreq(n, 1 / fa)
        bl, bsnr = spectral_line(T, ft, 250, 3000)
        if bsnr > 6:
            bl = best_rate(fi, fa, bl, 250, (f1 + f2) / 2, 0.15 * abs(f2 - f1))[0]
        out.update(audio_fsk_tones_hz=[round(f1), round(f2)], audio_fsk_tone_share=round(float(near), 3),
                   audio_fsk_baud=round(bl, 1), audio_fsk_baud_snr=round(bsnr, 1))
    return out


LTE_TU_S = 1 / 15e3


def lte_cp(z: np.ndarray, fs: float) -> tuple[float, float]:
    """Cyclic-prefix test at the LTE / NR 15 kHz useful symbol time (66.67 us).

    A lightly loaded LTE cell sends mostly reference symbols, whose regular subcarrier spacing
    gives autocorrelation peaks at fractions of Tu that can exceed the cyclic-prefix peak. A
    search for the highest peak then finds the wrong numerology, so this looks at the one known
    lag. Returns (correlation at Tu, its ratio to the median of the surrounding lags).
    """
    lag = LTE_TU_S * fs
    if len(z) < 100 * lag or lag < 40:
        return 0.0, 0.0
    lags = np.arange(int(lag * 0.86), int(lag * 1.14) + 2)      # stay clear of the peaks at 5/6 and 7/6 Tu
    nfft = 1 << int(np.ceil(np.log2(len(z) + lags[-1] + 1)))
    R = np.abs(np.fft.ifft(np.abs(np.fft.fft(z, nfft)) ** 2))
    r = R[lags] / (R[0] + 1e-20)
    near = np.abs(lags - lag) <= 1.0
    away = np.abs(lags - lag) > 0.05 * lag
    peak = float(r[near].max())
    if peak < r[away].max() * 1.2:              # not a peak of its own: a comb or a slow decay
        return round(peak, 4), 0.0
    return round(peak, 4), round(peak / (float(np.median(r[away])) + 1e-12), 1)


def analyze(z: np.ndarray, fs: float, max_seconds: float = 60.0) -> dict:
    z = np.asarray(z[:int(max_seconds * fs)], np.complex64)
    F: dict = {'fs': float(fs), 'seconds': round(len(z) / fs, 3)}
    if len(z) < fs * 0.02:
        F['empty'] = True
        return F
    # --- noise estimate and coarse occupancy
    nper = int(2 ** np.clip(np.round(np.log2(fs / 25)), 8, 16))      # ~25 Hz resolution
    fr, P = welch(z, fs, nper)
    inner = np.abs(fr) < 0.34 * fs                   # inside the flat part of rfscout channel filters
    Pi = np.convolve(P, np.ones(9) / 9, 'same')[inner]
    Pi = Pi[Pi > np.median(Pi) / 30]                  # ignore a filter stopband (pre-filtered input)
    noise_psd = float(np.percentile(Pi, 3))            # works while >= ~5 % of the channel is noise
    occ = occupied(z, fs, noise_psd, nperseg=nper)
    F['spec_snr_db'] = round(float(10 * np.log10(P[inner].max() / noise_psd + 1e-12)), 1)
    if occ['bw_hz'] <= 0 or F['spec_snr_db'] < 4:
        F['weak'] = True
        return F
    # --- centre and band-limit the signal
    cen = occ['center_hz']
    half = max(occ['bw_hz'] * 0.75, 200.0)
    zc = lowpass(mix(z, cen, fs), half, fs, taps=257 if fs / half < 40 else 513)
    noise_pow = noise_psd * 2 * half
    # --- activity (0.5 ms power)
    L = max(1, int(fs * 0.0005))
    k = len(zc) // L
    pw = (np.abs(zc[:k * L]) ** 2).reshape(k, L).mean(1) / noise_pow
    on = pw > 2.5
    on = np.convolve(on, np.ones(3), 'same') >= 2
    if on.mean() < 0.02 and F['spec_snr_db'] > 8:
        on[:] = True
        F['weak_continuous'] = True
    F['duty'] = round(float(on.mean()), 4)
    st, en = runs(on)
    dur = (en - st) * L / fs
    keep = dur >= 0.001
    st, en, dur = st[keep], en[keep], dur[keep]
    F['n_bursts'] = int(len(dur))
    if len(dur):
        F['burst_ms_median'] = round(float(np.median(dur) * 1e3), 2)
        F['burst_ms_max'] = round(float(dur.max() * 1e3), 2)
    if len(st) > 2:
        gaps = np.diff(st) * L / fs
        F['burst_period_ms'] = round(float(np.median(gaps) * 1e3), 2)
        F['burst_period_cv'] = round(float(np.std(gaps) / (np.mean(gaps) + 1e-9)), 3)
    # analyse the long bursts when they carry most of the activity: short blips (interference,
    # noise peaks) would otherwise dilute every statistic of a rarely active signal
    long_ = dur >= 0.02
    on_used = on
    if long_.any() and dur[long_].sum() >= 0.1 and long_.sum() < len(dur):
        on_used = np.zeros_like(on)
        for a_, b_ in zip(st[long_], en[long_]):
            on_used[a_:b_] = True
        F['analysed_bursts'] = int(long_.sum())
    mask = np.r_[np.repeat(on_used, L), np.zeros(len(zc) - k * L, bool)]
    if mask.sum() < fs * 0.01:
        F['weak'] = True
        return F
    xo = zc[mask]
    F['on_seconds'] = round(float(len(xo) / fs), 3)
    snr_lin = max(float(np.mean(pw[on_used])) - 1.0, 1e-3)
    F['snr_db'] = round(float(10 * np.log10(snr_lin)), 1)
    # --- bandwidth of the active part, measured on the un-filtered channel
    occ_on = occupied(z[mask], fs, noise_psd * 1.0, nperseg=nper)
    F['center_offset_hz'] = round(float(cen + 0.0), 1)
    F['bw99_hz'] = round(occ_on['bw_hz'], 1)
    F['bw10_hz'] = round(occ_on['bw10_hz'], 1)
    F['line_fraction'] = round(occ_on['line_fraction'], 3)          # share of power in the strongest line
    # --- envelope
    p = np.abs(xo) ** 2
    r = float(np.std(p) / (np.mean(p) + 1e-20))
    ce = float(np.sqrt(2 * snr_lin + 1) / (snr_lin + 1))
    F['env_ratio'] = round(r, 3)
    F['env_ratio_ce_expected'] = round(ce, 3)
    F['env_excess'] = round(r - ce, 3)
    # --- FM discriminator on active samples
    d_all = fm_discriminator(zc, fs)
    dm = mask[1:]
    d = d_all[dm]
    F['fm_dev_hz'] = round(float((np.percentile(d, 97.5) - np.percentile(d, 2.5)) / 2), 1)
    F['fm_std_hz'] = round(float(np.std(d)), 1)
    # --- symbol rate: FSK transition line and |z|^2 line
    smooth = max(1, int(fs / (2.2 * max(occ_on['bw_hz'], 200))))
    if F['duty'] > 0.5:
        dseg = d_all                     # (nearly) continuous: keep the time axis intact
    else:
        s0, e0 = runs(on_used)
        segs = [d_all[a * L:min(b * L, len(d_all))] for a, b in zip(s0, e0) if (b - a) * L > 64]
        dseg = np.concatenate(segs) if segs else d
    transition_line.last = (None, [])
    fl, fsnr = transition_line(dseg, fs, smooth, 40, max(occ_on['bw_hz'] * 1.2, 400))
    coh, alts = transition_line.last
    if fsnr > 8 and fl > 0:
        ds_ = np.convolve(dseg, np.ones(smooth) / smooth, 'same')
        b_ = hysteresis_slice(ds_, np.median(ds_), 0.2 * np.std(ds_))
        fl = refine_line(np.abs(np.diff(b_)), fs, fl)
    F['fsk_line_hz'] = round(fl, 2)
    F['fsk_line_snr'] = round(fsnr, 1)
    seg = xo[:int(min(len(xo), fs * 20))]
    e = np.abs(seg) ** 2
    nf = 1 << int(np.ceil(np.log2(max(len(e), 2))))
    E = np.abs(np.fft.rfft(e - e.mean(), nf))
    fe = np.fft.rfftfreq(nf, 1 / fs)
    F['sq_line_hz'], F['sq_line_snr'] = [round(v, 2 if i == 0 else 1) for i, v in
                                         enumerate(spectral_line(E, fe, 500, min(fs * 0.45, occ_on['bw_hz'] * 1.5 + 1000)))]
    rate = fl if fsnr > 8 else 0.0
    if rate:
        F['symbol_rate'] = round(rate, 2)
        F['symbol_rate_nominal'] = snap_rate(rate)
        if coh is not None:
            F['symbol_rate_coherence'] = coh
        if alts:
            F['symbol_rate_alternatives'] = alts
        sym = symbol_samples(dseg, fs, rate)
        lv = _hist_levels(sym)
        F['fsk_levels'] = len(lv)
        F['fsk_levels_hz'] = [round(v, 0) for v in lv]
        if len(lv) >= 2:
            span = max(lv) - min(lv)
            F['fsk_shift_hz'] = round(span, 0)
            F['fsk_mod_index'] = round(span / rate / (len(lv) - 1), 3)
    # --- FM audio
    dd = d - np.mean(d)
    n2 = 1 << int(np.floor(np.log2(max(min(len(dd), int(fs * 8)), 256))))
    nseg = min(n2, 1 << int(np.round(np.log2(fs / 2))))                # ~2 Hz resolution
    fa, Dm = signal.welch(dd[:max(n2, nseg)], fs, nperseg=min(nseg, len(dd)))
    ct, cs = spectral_line(Dm, fa, 60, 260)
    if cs > 20:
        ct = refine_line(dd[:int(fs * 20)], fs, ct, 0.01)
    F['ctcss_hz'], F['ctcss_snr'] = round(ct, 1), round(cs, 1)

    if F.get('symbol_rate') and F['ctcss_snr'] > 20 and any(
            abs(F['symbol_rate'] - k * F['ctcss_hz']) < 0.03 * k * F['ctcss_hz'] for k in (1, 2, 3)):
        # a CTCSS sub-tone makes the sliced discriminator toggle at 2x its frequency
        F['symbol_rate_rejected'] = f"{F.pop('symbol_rate')} Hz = CTCSS harmonic"
        for key in ('symbol_rate_nominal', 'fsk_levels', 'fsk_levels_hz', 'fsk_shift_hz', 'fsk_mod_index'):
            F.pop(key, None)

    def band(a, b):
        s = (fa >= a) & (fa < b)
        return float(Dm[s].mean()) if s.any() else 0.0
    F['audio_voice_ratio'] = round(band(300, 3000) / (band(4000, min(9000, fs / 2.2)) + 1e-20), 2)
    tones = []
    sel = (fa >= 500) & (fa <= 3200)
    if sel.sum() > 10:
        med = np.median(Dm[sel])
        pk, _ = signal.find_peaks(Dm * sel, height=med * 12, distance=max(1, int(150 / (fa[1] - fa[0]))))
        for i in pk[np.argsort(-Dm[pk])][:4]:
            tones.append([round(float(fa[i]), 1), round(float(Dm[i] / med), 1)])
    F['audio_tones'] = tones
    if fs > 45000:
        F['pilot19k_snr'] = round(spectral_line(Dm, fa, 18800, 19200)[1], 1)
    # --- data tones over FM (FFSK/AFSK): histogram of the audio's instantaneous frequency
    if F['env_excess'] < 0.3 and fs >= 8000 and len(dd) > fs * 0.05:
        F.update(audio_fsk_features(dd[:int(fs * 8)], fs))
    # --- AM: envelope audio
    a = np.abs(xo)
    fa2, Am = signal.welch(a - a.mean(), fs, nperseg=min(nseg, len(a)))
    s1 = (fa2 >= 300) & (fa2 < 3000)
    s2 = (fa2 >= 4000) & (fa2 < min(9000, fs / 2.2))
    F['env_voice_ratio'] = round(float(Am[s1].mean() / (Am[s2].mean() + 1e-20)) if s1.any() and s2.any() else 0.0, 2)
    # --- OOK pulse structure (fine time resolution inside bursts)
    if F['env_excess'] > 0.2:
        Lf = max(1, int(fs * 10e-6))
        kf = len(zc) // Lf
        pf = (np.abs(zc[:kf * Lf]) ** 2).reshape(kf, Lf).mean(1)
        hi_ = np.percentile(pf, 99)
        onf = pf > np.sqrt(noise_pow * hi_)                       # geometric mean of noise and pulse level
        onf = np.convolve(onf, np.ones(3), 'same') >= 2           # remove single-sample glitches
        s2_, e2_ = runs(onf)
        if len(s2_) > 8:
            pulses = (e2_ - s2_) * Lf / fs
            gaps_ = (s2_[1:] - e2_[:-1]) * Lf / fs
            gaps_ = gaps_[gaps_ < 4 * np.median(pulses)]
            allw = np.r_[pulses, gaps_]
            allw = allw[allw >= 3 * Lf / fs]
            if len(allw) > 8:
                u0 = float(np.percentile(allw, 25))
                near = allw[(allw > 0.6 * u0) & (allw < 1.4 * u0)]
                unit = float(np.median(near)) if len(near) else u0
                ratio = allw / unit
                F['ook_pulses'] = int(len(pulses))
                F['ook_unit_us'] = round(unit * 1e6, 1)
                F['ook_baud'] = round(1 / unit, 1)
                F['ook_manchester_fraction'] = round(float(np.mean((np.abs(ratio - 1) < 0.3) | (np.abs(ratio - 2) < 0.4))), 3)
                F['ook_pulses_per_burst'] = round(len(pulses) / max(len(dur), 1), 1)
    # --- TDMA / periodic structure from the 0.5 ms activity series
    if len(on) > 2000 and 0.05 < on.mean() < 0.97:
        zz = on[:40000].astype(float) - on[:40000].mean()
        ac = signal.fftconvolve(zz, zz[::-1], 'full')[len(zz) - 1:]
        ac /= ac[0] + 1e-9
        lag = np.arange(len(ac)) * L / fs * 1e3
        s_ = (lag > 5) & (lag < 400)
        if s_.any():
            j = int(np.argmax(ac[s_]))
            F['period_ms'] = round(float(lag[s_][j]), 2)
            F['period_corr'] = round(float(ac[s_][j]), 3)
    # --- OFDM cyclic prefix (wideband only)
    if occ_on['bw_hz'] > 600e3:
        F['lte_cp_corr'], F['lte_cp_ratio'] = lte_cp(z[:int(fs)], fs)
    if occ_on['bw_hz'] > 150e3:
        sg = seg[:int(min(len(seg), fs * 0.2))]
        nfft = 1 << int(np.ceil(np.log2(2 * len(sg))))
        R = np.abs(np.fft.ifft(np.abs(np.fft.fft(sg, nfft)) ** 2))[:len(sg) // 2]
        R /= R[0] + 1e-20
        tmin = max(4, int(4 * fs / occ_on['bw_hz']))
        tmax = min(len(R) - 1, int(fs * 2.5e-3))
        if tmax > tmin + 10:
            j = tmin + int(np.argmax(R[tmin:tmax]))
            loc = R[max(tmin, j - 200):j + 200]
            F['ofdm_tu_us'] = round(j / fs * 1e6, 2)
            F['ofdm_cp_corr'] = round(float(R[j]), 4)
            F['ofdm_cp_ratio'] = round(float(R[j] / (np.median(loc) + 1e-12)), 1)
            # a cyclic prefix repeats once; a pulse train (switching power supply) also matches at 2x the lag
            w = max(3, int(0.008 * j))
            two = R[max(0, 2 * j - w):2 * j + w + 1]
            if len(two) and two.max() > 4 * np.median(R[max(0, 2 * j - 200):2 * j + 200]):
                F['ofdm_repeat_ratio'] = round(float(two.max() / (R[j] + 1e-12)), 3)
    return F
