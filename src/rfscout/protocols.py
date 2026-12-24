"""Protocol identification by frame-sync / known-pattern search.

This module *identifies* a transmission type; it does not decode message content. It reports
how many sync patterns were found, their spacing and polarity - enough to name the system
(DMR base station vs. handheld, D-STAR, P25, POCSAG, MPT1327, AX.25 packet, RS41 radiosonde, a
transceiver chip's default sync word) without reading anyone's traffic.

Inputs are the band-limited, centred complex baseband ``zc`` (or its FM discriminator) and the
activity runs found by ``features.analyze``.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

from .dsp import fm_discriminator, lowpass, mix

# ---- 4FSK (+3/-3 symbol) frame syncs; dibit -> symbol map used by DMR and P25: 01:+3 00:+1 10:-1 11:-3
_MAP4 = {0b01: 3, 0b00: 1, 0b10: -1, 0b11: -3}
SYNC4 = {
    'DMR BS voice': 0x755FD7DF75F7, 'DMR BS data': 0xDFF57D75DF5D,
    'DMR MS voice': 0x7F7D5DD57DFD, 'DMR MS data': 0xD5D7F77FD757, 'DMR RC': 0x77D55F7DFD77,
    'DMR DM TS1 voice': 0x5D577F7757FF, 'DMR DM TS1 data': 0xF7FDD5DDFD55,
    'DMR DM TS2 voice': 0x7DFFD5F55D5F, 'DMR DM TS2 data': 0xD7557F5FF7F5,
    'P25 FSW': 0x5575F5FF77FF,
}


def _pat4(v: int, nsym: int = 24) -> np.ndarray:
    return np.array([_MAP4[(v >> (2 * nsym - 2 - 2 * i)) & 3] for i in range(nsym)], float)


PAT4 = {k: _pat4(v) for k, v in SYNC4.items()}


def _bits_msb(v: int, n: int) -> np.ndarray:
    return np.array([(v >> (n - 1 - i)) & 1 for i in range(n)], np.uint8)


def _bits_lsb_bytes(bs: bytes) -> np.ndarray:
    return np.array([(b >> i) & 1 for b in bs for i in range(8)], np.uint8)


# ---- 2-level syncs in transmission order: name -> (bits, max bit errors, expected rates or None, note)
SYNC2 = {
    'D-STAR frame sync': (np.array([int(c) for c in '101010101011010001101000'], np.uint8), 1, [4800],
                          'D-STAR (GMSK 4800): repeats every 21 voice frames = 420 ms'),
    'POCSAG sync codeword': (_bits_msb(0x7CD215D8, 32), 2, [512, 1200, 2400], 'POCSAG pager'),
    'RS41 header': (_bits_lsb_bytes(bytes([0x10, 0xB6, 0xCA, 0x11, 0x22, 0x96, 0x12, 0xF8])), 4, [4800],
                    'Vaisala RS41 radiosonde (frame every 1 s)'),
}
# Expected repetition of each sync, in bits (2-level) or seconds; hits must fit integer multiples.
PERIOD_BITS = {'D-STAR frame sync': 2016, 'POCSAG sync codeword': 544, 'RS41 header': 4800}
PERIOD_S = {'DMR': 0.030, 'P25': 0.180}
# Default sync words of common sub-GHz transceiver chips (only matched right after a preamble).
CHIP_SYNC = {
    0xD391: 'TI CC1101/CC1100 default sync word',
    0x2DD4: 'Silicon Labs Si443x default sync word (also used by many RFM69 libraries)',
}
# ---- audio-FSK (FFSK/AFSK over an FM voice channel)
MPT_SYNC = {'MPT1327 SYNC': _bits_msb(0xC4D7, 16), 'MPT1327 SYNT': _bits_msb(0x3B28, 16)}
HDLC_FLAG = _bits_msb(0x7E, 8)


AFSK_MIN_BW = 2400.0        # FM by a 1200 Hz tone has sidebands at +-1200 Hz; anything narrower is a carrier
AX25_MIN_QUALITY = 0.5      # tone decision quality: >= 0.65 for real AFSK, 0.3-0.4 for a carrier with hum


# ----------------------------------------------------------------------------- helpers

def resample_to(d: np.ndarray, fs: float, fs_out: float) -> np.ndarray:
    fr = Fraction(fs_out / fs).limit_denominator(2000)
    if fr.numerator == 0:                # a very low rate from a wide channel
        fr = Fraction(1, int(round(fs / fs_out)))
    return signal.resample_poly(d, fr.numerator, fr.denominator)


def segments(n: int, starts, ends, L: int, min_len: int) -> list[tuple[int, int]]:
    """Active runs (in 0.5 ms units of length L) converted to sample ranges; whole range if none."""
    segs = [(int(a * L), int(min(b * L, n))) for a, b in zip(starts, ends) if (b - a) * L >= min_len]
    return segs or [(0, n)]


def symbols(d: np.ndarray, fs: float, rate: float, sps: int = 10, block: int = 2000):
    """Hard symbol values (sampled discriminator) at ``rate``; the sampling phase is chosen per
    block of ``block`` symbols (tolerates clock drift between transmitter and receiver)."""
    dd = resample_to(d, fs, rate * sps)
    dd = np.convolve(dd, np.ones(sps) / sps, 'same')            # integrate over one symbol (matched to NRZ)
    out = []
    for a in range(0, len(dd), block * sps):
        seg = dd[a:a + block * sps + sps]
        if len(seg) < 4 * sps:
            break
        ph = max(range(sps), key=lambda p: np.mean(np.abs(seg[p::sps] - np.median(seg[p::sps]))))
        out.append(seg[ph::sps][:block])
    return np.concatenate(out) if out else np.zeros(0)


def _hamming_hits(bits: np.ndarray, pat: np.ndarray, maxerr: int) -> tuple[np.ndarray, np.ndarray]:
    if len(bits) < len(pat):
        return np.zeros(0, int), np.zeros(0, int)
    W = sliding_window_view(bits, len(pat))
    err = (W != pat).sum(1)
    pos = np.flatnonzero(err <= maxerr)
    neg = np.flatnonzero(err >= len(pat) - maxerr)
    return pos, neg


def _dedup(h: np.ndarray, gap: int) -> np.ndarray:
    return h[np.r_[True, np.diff(h) > gap]] if len(h) else h


def period_fit(times_s, period_s: float, tol_s: float) -> float:
    """Fraction of consecutive hit intervals within ``tol_s`` of an integer multiple of
    ``period_s`` (absolute tolerance: a few symbols, so random hits rarely fit)."""
    t = np.sort(np.asarray(times_s, float))
    if len(t) < 2 or not period_s:
        return 0.0
    dt = np.diff(t)
    dt = dt[dt > 0.5 * period_s]
    if not len(dt):
        return 0.0
    return float(np.mean(np.abs(dt - np.round(dt / period_s) * period_s) <= tol_s))


def _spacing(times_s: list[float]) -> float | None:
    t = np.sort(np.asarray(times_s))
    if len(t) < 2:
        return None
    dt = np.diff(t)
    dt = dt[dt > 1e-3]
    return round(float(np.median(dt)) * 1e3, 2) if len(dt) else None


# ----------------------------------------------------------------------------- searches

def search_4fsk(zc: np.ndarray, fs: float, segs, rate: float = 4800) -> dict:
    """DMR / P25 frame syncs in a 4FSK signal (normalised correlation > 0.85 against +-3 pattern)."""
    d = fm_discriminator(zc, fs)
    res: dict = {}
    for a, b in segs:
        s = symbols(d[a:b], fs, rate)
        if len(s) < 48:
            continue
        s = s - np.median(s)
        q = s / (np.percentile(np.abs(s), 85) / 3 + 1e-9)
        W = sliding_window_view(q, 24)
        nrm = np.linalg.norm(W, axis=1) + 1e-9
        for name, p in PAT4.items():
            cc = W @ p / (nrm * np.linalg.norm(p))
            for sign, hits in ((1, np.flatnonzero(cc > 0.85)), (-1, np.flatnonzero(cc < -0.85))):
                hits = _dedup(hits, 5)
                if len(hits):
                    r = res.setdefault((name, sign), [])
                    r += [a / fs + h / rate for h in hits]
    return {f"{n}{' (inverted)' if s < 0 else ''}": {'hits': len(t), 'spacing_ms': _spacing(t),
                                                       'period_fit': round(period_fit(t, PERIOD_S[n.split(' ')[0]], 3 / rate), 2)}
            for (n, s), t in sorted(res.items(), key=lambda kv: (-len(kv[1]), kv[0][1] < 0))}


def search_2fsk(zc: np.ndarray, fs: float, segs, rate: float) -> dict:
    """Known 2-level syncs plus 'preamble + sync word' candidates in a 2FSK/GFSK/GMSK signal."""
    d = fm_discriminator(zc, fs)
    hits: dict = {}
    cands: dict = {}
    nbits = 0
    for a, b in segs:
        s = symbols(d[a:b], fs, rate)
        if len(s) < 32:
            continue
        bits = (s > np.median(s)).astype(np.uint8)
        nbits += len(bits)
        for name, (pat, maxerr, rates, _) in SYNC2.items():
            if rates and not any(abs(rate - r) < 0.03 * r for r in rates):
                continue
            pos, neg = _hamming_hits(bits, pat, maxerr)
            for sign, h in ((1, pos), (-1, neg)):
                h = _dedup(h, len(pat))
                if len(h):
                    hits.setdefault((name, sign), []).extend(a / fs + h / rate)
        # preamble 1010... of >= 16 bits followed by a sync word: collect the next 32 bits
        alt = (bits[1:] != bits[:-1]).astype(np.int8)
        dd = np.diff(np.r_[0, alt, 0])
        for x0, x1 in zip(np.flatnonzero(dd == 1), np.flatnonzero(dd == -1)):
            if x1 - x0 >= 16 and x1 + 33 <= len(bits):
                cands.setdefault('w', []).append(bits[x1 - 1:x1 + 33])   # 2 preamble bits + 32
    out: dict = {'bits_examined': int(nbits), 'syncs': {}}
    for (n, s), t in sorted(hits.items(), key=lambda kv: (-len(kv[1]), kv[0][1] < 0)):
        out['syncs'][f"{n}{' (inverted)' if s < 0 else ''}"] = {
            'hits': len(t), 'spacing_ms': _spacing(t), 'period_fit': round(period_fit(t, PERIOD_BITS[n] / rate, 3 / rate), 2)}
    if cands.get('w'):
        out['preamble_sync'] = sync_consensus(np.array(cands['w']))
    return out


def sync_consensus(W: np.ndarray) -> dict:
    """Bits that follow a 1010 preamble: the prefix shared by most packets is the sync word.
    Rows are [2 preamble bits + 32 following bits]; outliers (noise runs) are ignored."""
    body = W[:, 2:]
    r = {'preambles': int(len(W))}
    keys = [int(''.join(map(str, row[:16])), 2) for row in body]
    vals, cnt = np.unique(keys, return_counts=True)
    best = int(vals[np.argmax(cnt)])
    rows = body[np.array(keys) == best]
    r['packets_matching'] = int(len(rows))
    if len(rows) < 2:
        return r
    frac = np.maximum(rows.mean(0), 1 - rows.mean(0))
    n = int(np.argmax(frac < 1.0)) if (frac < 1.0).any() else rows.shape[1]
    maj = rows[0][:n]
    r['sync_bits'] = int(n)
    r['sync_word'] = f"0x{int(''.join(map(str, maj)), 2):0{(n + 3) // 4}X}"
    ctx = ''.join(map(str, W[np.array(keys) == best][0, :2])) + ''.join(map(str, maj))
    for sw, note in CHIP_SYNC.items():
        p = format(sw, '016b')
        inv = ''.join('1' if c == '0' else '0' for c in p)
        if p in ctx:
            r['known'] = note
        elif inv in ctx:
            r['known'] = note + ' (inverted polarity)'
    return r


def audio_fsk_bits(audio: np.ndarray, fa: float, baud: float, f_lo: float, f_hi: float):
    """Per-bit tone decision for FFSK/AFSK audio. Returns (bits 1=f_lo, quality 0..1)."""
    seg = signal.filtfilt(*signal.butter(3, [max(300, f_lo * 0.5), min(fa * 0.45, f_hi * 1.5)], btype='band', fs=fa), audio)
    spb = fa / baud
    n = np.arange(len(seg)) / fa
    c1 = np.r_[0, np.cumsum(seg * np.exp(-2j * np.pi * f_lo * n))]
    c2 = np.r_[0, np.cumsum(seg * np.exp(-2j * np.pi * f_hi * n))]
    best = None
    for off in np.linspace(0, spb, 16, endpoint=False):
        st = (off + np.arange(int((len(seg) - off) // spb)) * spb).astype(int)
        en = (st + spb).astype(int)
        ok = en < len(c1)
        st, en = st[ok], en[ok]
        e1, e2 = np.abs(c1[en] - c1[st]), np.abs(c2[en] - c2[st])
        q = float(np.mean(np.abs(e1 - e2)) / (np.mean(e1 + e2) + 1e-9))
        if best is None or q > best[0]:
            best = (q, (e1 > e2).astype(np.uint8))
    return (best[1], best[0]) if best else (np.zeros(0, np.uint8), 0.0)


def search_audio_fsk(zc: np.ndarray, fs: float, segs, tones: list | None = None, baud: float = 1200) -> dict:
    """FFSK/AFSK over FM: MPT1327 syncs (1200 Bd, 1200/1800 Hz) and AX.25 HDLC flags (1200/2200 Hz, NRZI)."""
    d = fm_discriminator(zc, fs)
    fa = 24000.0
    out: dict = {}
    pairs = []
    if tones and len(tones) == 2:
        f1, f2 = sorted(tones)
        for kind, a, b in (('mpt1327', 1200, 1800), ('ax25', 1200, 2200), ('ffsk2400', 1200, 2400)):
            if abs(f1 - a) < 120 and abs(f2 - b) < 150:
                pairs.append((kind, a, b))
        if not pairs:
            pairs.append(('audio_fsk', f1, f2))
    else:
        pairs = [('mpt1327', 1200, 1800), ('ax25', 1200, 2200)]
    for kind, f1, f2 in pairs:
        qs, mpt, flags, nb = [], {}, 0, 0
        for a, b in segs:
            if (b - a) / fs < 0.05:
                continue
            au = resample_to(d[a:b], fs, fa)
            bits, q = audio_fsk_bits(au, fa, baud, f1, f2)
            qs.append(q)
            nb += len(bits)
            if kind == 'mpt1327':
                for name, pat in MPT_SYNC.items():
                    pos, neg = _hamming_hits(bits, pat, 0)
                    for sign, h in ((1, pos), (-1, neg)):
                        if len(h):
                            mpt.setdefault((name, sign), []).extend(h.tolist())
            elif kind == 'ax25':
                nrzi = (bits[1:] == bits[:-1]).astype(np.uint8)          # no tone change = 1
                pos, _ = _hamming_hits(nrzi, HDLC_FLAG, 0)
                if len(pos) > 1:
                    flags += int(np.sum(np.diff(pos) == 8))              # back-to-back flags
        entry = {'tones_hz': [f1, f2], 'baud': baud, 'bits': nb, 'tone_quality': round(float(np.mean(qs)), 3) if qs else 0.0}
        if kind == 'mpt1327':
            entry['syncs'] = {}
            for (n, s), h in mpt.items():
                h = np.sort(h)
                mod64 = float(np.mean((np.diff(h) % 64) == 0)) if len(h) > 1 else 0.0
                entry['syncs'][f"{n}{' (inverted)' if s < 0 else ''}"] = {'hits': len(h), 'spacing_mod64_fraction': round(mod64, 2)}
        if kind == 'ax25':
            entry['hdlc_flag_pairs'] = flags
        out[kind] = entry
    return out


def identify(z: np.ndarray, fs: float, F: dict) -> dict:
    """Run the searches that fit the measured features; returns {} when nothing applies."""
    if F.get('empty') or F.get('weak') or not F.get('bw99_hz'):
        return {}
    zc = lowpass(mix(z, F['center_offset_hz'], fs), max(F['bw99_hz'] * 0.75, 1500.0), fs, 257)
    L = max(1, int(fs * 0.0005))
    on = np.abs(zc) ** 2
    k = len(on) // L
    pw = on[:k * L].reshape(k, L).mean(1)
    thr = np.percentile(pw, 10) * 2.5 if F.get('duty', 1) < 0.9 else 0
    act = pw > thr
    d = np.diff(np.r_[0, act.astype(np.int8), 0])
    segs = segments(len(zc) - 1, np.flatnonzero(d == 1), np.flatnonzero(d == -1), L, int(fs * 0.002))
    out: dict = {}
    rate = F.get('symbol_rate_nominal') or F.get('symbol_rate')
    lv = F.get('fsk_levels', 0)
    bw = F.get('bw99_hz', 0)
    ce = F.get('env_excess', 1) < 0.35
    # 4800 sym/s systems (DMR, P25, D-STAR, RS41) are searched whenever the width fits, even if the
    # symbol-rate estimate failed (fading, short bursts): the sync search is cheap and decisive
    std4800 = 4e3 < bw < 16e3 and ce
    if (rate and abs(rate - 4800) < 100) or std4800:
        r4 = search_4fsk(zc, fs, segs, 4800)
        if r4:
            out['fsk4_syncs'] = r4
    if rate and lv != 4 and ce:
        out['fsk2'] = search_2fsk(zc, fs, segs, float(rate))
    if std4800 and not (rate and abs(rate - 4800) < 100):
        r2 = search_2fsk(zc, fs, segs, 4800.0)
        if r2.get('syncs'):
            out.setdefault('fsk2', {'bits_examined': 0, 'syncs': {}})['syncs'].update(r2['syncs'])
    tones = F.get('audio_fsk_tones_hz')
    if bw < AFSK_MIN_BW:
        return out
    if tones and F.get('audio_fsk_baud_snr', 0) > 6 and F.get('bw99_hz', 0) < 30e3:
        from .features import snap_rate
        baud = snap_rate(F['audio_fsk_baud'], 0.03) or F['audio_fsk_baud']
        r = search_audio_fsk(zc, fs, segs, tones, baud)
        if r:
            out['audio_fsk'] = r
    elif ce and bw < 20e3 and F.get('audio_voice_ratio', 0) > 10:
        # MSK-like FFSK (1200/1800 Hz at 1200 Bd) often shows a single smeared tone peak:
        # try the standard pairs; only sync words / HDLC flags can confirm anything
        r = search_audio_fsk(zc, fs, segs)
        if r:
            out['audio_fsk'] = r
    return out


def summarize(P: dict) -> list[dict]:
    """Flatten protocol results to a list of confirmed identifications with evidence strings."""
    ids = []
    seen = set()
    for name, r in (P.get('fsk4_syncs') or {}).items():
        base = name.replace(' (inverted)', '')
        twin = {'voice': 'data', 'data': 'voice'}
        partner = ' '.join(base.split(' ')[:-1] + [twin.get(base.split(' ')[-1], '')])
        if name.endswith('(inverted)') and partner in seen:
            continue                     # voice/data syncs are bitwise complements of each other
        seen.add(base)
        if r['hits'] >= 3 and r.get('period_fit', 0) >= 0.5:
            ids.append({'protocol': name.split(' ')[0], 'detail': name, 'hits': r['hits'], 'spacing_ms': r['spacing_ms']})
    f2 = P.get('fsk2') or {}
    for name, r in (f2.get('syncs') or {}).items():
        if (r['hits'] >= 3 and r.get('period_fit', 0) >= 0.5) or (r['hits'] == 2 and r.get('period_fit', 0) == 1.0
                                                                  and not name.startswith('D-STAR')):
            ids.append({'protocol': name.split(' ')[0], 'detail': name, 'hits': r['hits'], 'spacing_ms': r['spacing_ms']})
    ps = f2.get('preamble_sync') or {}
    if ps.get('known') and ps.get('packets_matching', 0) >= 2:
        ids.append({'protocol': 'chip-default-sync', 'detail': ps['known'], 'hits': ps['packets_matching'], 'sync': ps.get('sync_word')})
    au = P.get('audio_fsk') or {}
    m = au.get('mpt1327')
    if m:
        good = [v for v in m.get('syncs', {}).values() if v['hits'] >= 3 and v['spacing_mod64_fraction'] >= 0.5]
        h = sum(v['hits'] for v in good)
        if good:
            ids.append({'protocol': 'MPT1327', 'detail': 'FFSK 1200 Bd, 1200/1800 Hz, SYNC/SYNT codewords', 'hits': h})
    a = au.get('ax25')
    if a and a.get('tone_quality', 0) >= AX25_MIN_QUALITY and a.get('hdlc_flag_pairs', 0) >= 10 and a['hdlc_flag_pairs'] / max(a.get('bits', 1), 1) * 1e4 >= 5:
        ids.append({'protocol': 'AX.25', 'detail': 'AFSK 1200 Bd (Bell 202), HDLC flags', 'hits': a['hdlc_flag_pairs']})
    return ids
