"""Synthetic test signals (complex baseband) for self-tests, demos and regression tests.

Structures are simplified (random payloads, correct physical layer and sync patterns) - they
exercise the detector and classifier, they are not standards-conformant transmissions.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from . import protocols

RNG = np.random.default_rng(12345)


def rng(seed=None):
    return np.random.default_rng(seed) if seed is not None else RNG


def add_noise(z: np.ndarray, snr_db: float, fs: float, bw: float, seed=None) -> np.ndarray:
    """Add complex white noise so that signal power / noise power within ``bw`` = snr_db."""
    on = np.abs(z) > 0
    ps = np.mean(np.abs(z[on]) ** 2) if on.any() else 1.0
    n0 = ps / 10 ** (snr_db / 10) / bw                 # noise density
    sigma = np.sqrt(n0 * fs / 2)
    r = rng(seed)
    return (z + sigma * (r.standard_normal(len(z)) + 1j * r.standard_normal(len(z)))).astype(np.complex64)


def fm(inst_freq: np.ndarray, fs: float) -> np.ndarray:
    return np.exp(2j * np.pi * np.cumsum(inst_freq) / fs).astype(np.complex64)


def gaussian_taps(bt: float, sps: int, span: int = 4) -> np.ndarray:
    t = np.arange(-span * sps, span * sps + 1) / sps
    a = np.sqrt(np.log(2) / 2) / bt
    h = np.sqrt(np.pi) / a * np.exp(-(np.pi * t / a) ** 2)
    return h / h.sum()


def fsk(symbols_: np.ndarray, rate: float, fs: float, dev_per_level: float, bt: float | None = None) -> np.ndarray:
    """Continuous-phase FSK. ``symbols_`` are levels (e.g. +-1 or +-1/+-3); freq = level * dev_per_level."""
    sps = fs / rate
    n = int(len(symbols_) * sps)
    idx = np.minimum((np.arange(n) / sps).astype(int), len(symbols_) - 1)
    f = symbols_[idx].astype(float) * dev_per_level
    if bt:
        f = np.convolve(f, gaussian_taps(bt, int(round(sps))), 'same')
    return fm(f, fs)


def bits_to_levels(bits: np.ndarray) -> np.ndarray:
    return 2.0 * bits - 1.0


def cw(fs: float, seconds: float, f: float = 0.0) -> np.ndarray:
    return np.exp(2j * np.pi * f * np.arange(int(fs * seconds)) / fs).astype(np.complex64)


def speechlike(fs: float, seconds: float, seed=None) -> np.ndarray:
    """Band-limited (300-3000 Hz) noise with syllable-rate amplitude modulation."""
    r = rng(seed)
    n = int(fs * seconds)
    x = signal.sosfilt(signal.butter(4, [300, 3000], btype='band', fs=fs, output='sos'), r.standard_normal(n))
    env = 0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 3.0 * np.arange(n) / fs + r.uniform(0, 6)))
    x = x * env
    return x / (np.percentile(np.abs(x), 99) + 1e-9)


def nfm_voice(fs: float, seconds: float, dev: float = 2500, ctcss: float | None = 127.3, seed=None) -> np.ndarray:
    a = speechlike(fs, seconds, seed) * dev
    if ctcss:
        a = a + 0.12 * dev * np.sin(2 * np.pi * ctcss * np.arange(len(a)) / fs)
    return fm(a, fs)


def am_voice(fs: float, seconds: float, depth: float = 0.7, seed=None) -> np.ndarray:
    return (1 + depth * speechlike(fs, seconds, seed)).astype(np.complex64)


def dmr(fs: float, seconds: float, role: str = 'DMR BS data', seed=None) -> np.ndarray:
    """4FSK 4800 sym/s bursts of 132 symbols (27.5 ms) with the sync in the middle.
    Base station: a burst every 30 ms (continuous carrier); handheld: one burst per 60 ms."""
    r = rng(seed)
    rate = 4800
    period = 144 if 'BS' in role else 288                       # symbols between burst starts
    nsym = int(seconds * rate)
    lv = np.array([-3, -1, 1, 3], float)
    sym = np.zeros(nsym)
    on = np.zeros(nsym, bool)
    sync = protocols.PAT4[role]
    for s0 in range(0, nsym - 132, period):
        b = lv[r.integers(0, 4, 132)]
        b[54:78] = sync
        sym[s0:s0 + 132] = b
        on[s0:s0 + (132 if 'MS' in role else period)] = True
    if 'BS' in role:
        on[:] = True                                            # base station keeps the carrier up
    z = fsk(sym, rate, fs, 648.0, bt=None)
    z = signal.lfilter(signal.firwin(101, 3500, fs=fs), 1, z)  # RRC-ish band limit
    sps = fs / rate
    mask = on[np.minimum((np.arange(len(z)) / sps).astype(int), nsym - 1)]
    return (z * mask).astype(np.complex64)


def bitstream_with_sync(nbits: int, sync: np.ndarray, every: int, seed=None, preamble: int = 0) -> np.ndarray:
    r = rng(seed)
    b = r.integers(0, 2, nbits).astype(np.uint8)
    if preamble:
        b[:preamble] = np.arange(preamble) % 2 == 0
    for p in range(preamble, nbits - len(sync), every):
        b[p:p + len(sync)] = sync
    return b


def dstar(fs: float, seconds: float, seed=None) -> np.ndarray:
    rate = 4800
    pat = protocols.SYNC2['D-STAR frame sync'][0]
    bits = bitstream_with_sync(int(seconds * rate), pat, 2016, seed, preamble=64)
    return fsk(bits_to_levels(bits), rate, fs, rate / 4, bt=0.5)


def rs41(fs: float, seconds: float, seed=None) -> np.ndarray:
    rate = 4800
    pat = protocols.SYNC2['RS41 header'][0]
    bits = bitstream_with_sync(int(seconds * rate), pat, 4800, seed)
    return fsk(bits_to_levels(bits), rate, fs, 2400, bt=0.5)


def pocsag(fs: float, seconds: float, rate: int = 1200, seed=None) -> np.ndarray:
    pat = protocols.SYNC2['POCSAG sync codeword'][0]
    bits = bitstream_with_sync(int(seconds * rate), pat, 544, seed, preamble=576)
    return fsk(bits_to_levels(bits), rate, fs, 4500)


def fsk_packets(fs: float, seconds: float, rate: float = 19200, dev: float = 18000, sync: int = 0x2DD4,
                every_s: float = 0.25, payload_bits: int = 160, seed=None) -> np.ndarray:
    """Packet radio: 32-bit 1010 preamble + 16-bit sync word + random payload, repeated."""
    r = rng(seed)
    n = int(fs * seconds)
    z = np.zeros(n, np.complex64)
    sb = np.array([(sync >> (15 - i)) & 1 for i in range(16)], np.uint8)
    for t in np.arange(0.01, seconds - 0.05, every_s):
        bits = np.r_[np.arange(32) % 2 == 0, sb, r.integers(0, 2, payload_bits)].astype(np.uint8)
        p = fsk(bits_to_levels(bits), rate, fs, dev, bt=0.5)
        a = int(t * fs)
        z[a:a + len(p)] = p[:n - a]
    return z


def ook_manchester(fs: float, seconds: float, baud: float = 1024, frames: int = 4, every_s: float = 0.3, seed=None) -> np.ndarray:
    r = rng(seed)
    n = int(fs * seconds)
    z = np.zeros(n, np.complex64)
    half = fs / baud / 2
    for k in range(frames):
        a = int((0.02 + k * every_s) * fs)
        bits = np.r_[np.ones(10), [0, 1, 0, 1], r.integers(0, 2, 50)]
        chips = np.ravel([[1, 0] if b else [0, 1] for b in bits])
        env = np.repeat(chips, int(round(half))).astype(np.float32)
        z[a:a + len(env)] = env[:max(0, n - a)]
    return z


def audio_fsk(fs: float, seconds: float, bits: np.ndarray, f1: float, f0: float, baud: float = 1200,
              dev: float = 1500) -> np.ndarray:
    """FFSK/AFSK audio (continuous phase): bit 1 -> f1, bit 0 -> f0; FM-modulated with ``dev`` peak."""
    n = int(fs * seconds)
    idx = np.minimum((np.arange(n) * baud / fs).astype(int), len(bits) - 1)
    tone = np.where(bits[idx] > 0, f1, f0)
    audio = np.sin(2 * np.pi * np.cumsum(tone) / fs)
    return fm(audio * dev, fs)


def mpt1327(fs: float, seconds: float, seed=None) -> np.ndarray:
    bits = bitstream_with_sync(int(seconds * 1200) + 10, protocols.MPT_SYNC['MPT1327 SYNC'], 128, seed, preamble=32)
    return audio_fsk(fs, seconds, bits, 1200, 1800)


def ax25(fs: float, seconds: float, seed=None) -> np.ndarray:
    r = rng(seed)
    nrzi_bits = []
    while len(nrzi_bits) < seconds * 1200:
        nrzi_bits += [0, 1, 1, 1, 1, 1, 1, 0] * 20 + list(r.integers(0, 2, 400))
    data = np.array(nrzi_bits[:int(seconds * 1200) + 10], np.uint8)
    tone = np.zeros(len(data), np.uint8)                       # NRZI: 0 = change tone, 1 = keep
    t = 1
    for i, b in enumerate(data):
        if b == 0:
            t ^= 1
        tone[i] = t
    return audio_fsk(fs, seconds, tone, 1200, 2200, dev=3000)


def ofdm(fs: float, seconds: float, tu_s: float, cp_frac: float = 0.25, occ: float = 0.6, seed=None) -> np.ndarray:
    """Generic OFDM with a cyclic prefix: useful time tu_s, ``occ`` of the band filled with QPSK."""
    r = rng(seed)
    N = int(round(tu_s * fs))
    ncp = int(N * cp_frac)
    k = np.fft.fftfreq(N)
    used = (np.abs(k) < occ / 2) & (k != 0)
    out = []
    total = 0
    while total < fs * seconds:
        X = np.zeros(N, complex)
        X[used] = (r.choice([-1, 1], used.sum()) + 1j * r.choice([-1, 1], used.sum())) / np.sqrt(2)
        x = np.fft.ifft(X) * np.sqrt(N)
        out.append(np.r_[x[-ncp:], x])
        total += N + ncp
    return np.concatenate(out)[:int(fs * seconds)].astype(np.complex64)


def place(fs: float, seconds: float, items: list[tuple], noise_db: float = 0.0, seed=None) -> np.ndarray:
    """Build a wideband capture: items = [(f_offset_hz, complex_signal_at_fs, amplitude), ...]."""
    n = int(fs * seconds)
    z = np.zeros(n, np.complex64)
    t = np.arange(n) / fs
    for f, s, a in items:
        s = s[:n]
        z[:len(s)] += (a * s * np.exp(2j * np.pi * f * t[:len(s)])).astype(np.complex64)
    r = rng(seed)
    sigma = 10 ** (noise_db / 20) / np.sqrt(2)
    return (z + sigma * (r.standard_normal(n) + 1j * r.standard_normal(n))).astype(np.complex64)


def to_cs8(z: np.ndarray, path: str, scale: float | None = None) -> None:
    scale = scale or 90 / (np.percentile(np.abs(np.r_[z.real, z.imag]), 99.9) + 1e-9)
    v = np.empty(2 * len(z), np.int8)
    v[0::2] = np.clip(np.round(z.real * scale), -127, 127)
    v[1::2] = np.clip(np.round(z.imag * scale), -127, 127)
    v.tofile(path)
