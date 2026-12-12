"""Live measurements (HackRF or UHD device): survey a frequency range, verify a signal is real."""
from __future__ import annotations

import os
import tempfile
import time

import numpy as np

from . import artifacts, bands, dsp, iq, scan
from .radio import Radio


def tiles(f_lo: float, f_hi: float, fs: float, guard: float = 0.12e6) -> list[tuple[float, float, float]]:
    """Capture plan: (fc, lo, hi) tiles that keep the DC spike and the band edges outside the
    range of interest (each tile uses fc + guard .. fc + 0.42*fs)."""
    w = 0.42 * fs - guard
    out = []
    lo = f_lo
    while lo < f_hi:
        hi = min(lo + w, f_hi)
        out.append((lo - guard, lo, hi))
        lo = hi
    return out


def survey(f_lo: float, f_hi: float, seconds: float = 10.0, fs: float = 8e6, out_dir: str | None = None,
           keep: bool = False, lna: int = 32, vga: int = 30, amp: bool = False, identify: bool = True,
           progress=None, radio: Radio | None = None) -> dict:
    """Capture and analyse every tile of [f_lo, f_hi]; returns merged scan results."""
    rad = radio or Radio('hackrf', lna, vga, amp)
    plan = tiles(f_lo, f_hi, fs)
    tmp = out_dir or tempfile.mkdtemp(prefix='rfscout_')
    os.makedirs(tmp, exist_ok=True)
    res = {'schema': 'rfscout.survey/1', 'range_hz': [f_lo, f_hi], 'seconds_per_tile': seconds, 'fs_hz': fs,
           'tiles': [], 'signals': [], 'warnings': [], 'bands': [b['name'] for b in bands.overlapping(f_lo, f_hi)],
           'receiver': rad.settings()}
    for k, (fc, lo, hi) in enumerate(plan):
        path = os.path.join(tmp, f'survey_{fc/1e6:.3f}MHz{rad.ext}')
        if progress:
            progress(f"tile {k+1}/{len(plan)}: {lo/1e6:.3f}-{hi/1e6:.3f} MHz (fc {fc/1e6:.3f})")
        cap = rad.capture(path, fc, fs, seconds)
        rad.write_meta(path, fs, fc, cap['start_unix'])
        with iq.open_iq(path) as x:
            r = scan.scan(x, identify=identify, f_range=(lo, hi), progress=progress)
        res['tiles'].append({'fc_hz': fc, 'lo_hz': lo, 'hi_hz': hi, 'file': path if keep or out_dir else None,
                             'clip_fraction': r['clip_fraction'], 'warnings': r['warnings']})
        res['signals'] += r['signals']
        res['warnings'] += [f"tile {fc/1e6:.3f} MHz: {w}" for w in r['warnings']]
        if not (keep or out_dir):
            os.remove(path)
            os.remove(iq.meta_path(path))
    res['signals'].sort(key=lambda s: s['f_hz'])
    return res


def _level_at(path: str, fc: float, fs: float, f: float, width: float) -> dict:
    with iq.open_iq(path, fs, fc) as x:
        P, fr, _ = dsp.spectrogram(x, 4096, skip_s=0.25)
    mean = 10 * np.log10(np.mean(10 ** (P / 10), 0))
    floor = dsp.noise_floor(np.median(P, 0), 201)
    m = np.abs(fr - f) <= max(width / 2, 2 * fs / 4096)
    i = np.flatnonzero(m)[np.argmax(mean[m])]
    return {'level_db': round(float(mean[i]), 1), 'snr_db': round(float(mean[i] - floor[i] - 1.6), 1),
            'peak_hz': round(float(fr[i])), 'maxhold_snr_db': round(float(P[:, i].max() - floor[i]), 1),
            '_mean': mean, '_floor': floor, '_f': fr}


def verify(f: float, width: float = 25e3, seconds: float = 3.0, fs: float = 2e6, gain_test: bool = False,
           lna: int = 32, vga: int = 30, amp: bool = False, keep_dir: str | None = None,
           radio: Radio | None = None) -> dict:
    """Retune test (and optional gain-step test) for a signal at ``f``.

    A real signal stays at the same absolute frequency with a similar level when the receiver is
    retuned; a receiver artifact (clock harmonic, image, spur) moves or vanishes. In the gain test
    a linear signal changes level by ~1 dB per dB of gain; an intermodulation product of strong
    signals changes 2-3 dB per dB.
    """
    rad = radio or Radio('hackrf', lna, vga, amp)
    tmp = keep_dir or tempfile.mkdtemp(prefix='rfscout_verify_')
    os.makedirs(tmp, exist_ok=True)
    los = [f - 0.31 * fs, f + 0.23 * fs]
    meas = []
    for lo in los:
        p = os.path.join(tmp, f'verify_{lo/1e6:.4f}{rad.ext}')
        cap = rad.capture(p, lo, fs, seconds)
        rad.write_meta(p, fs, lo, cap['start_unix'])
        m = _level_at(p, lo, fs, f, width)
        # same baseband offset as seen from the other tuning -> would an artifact land here?
        meas.append((lo, p, m))
    (loA, pA, A), (loB, pB, B) = meas
    shifted = f + (loB - loA)
    mB_shift = _level_at(pB, loB, fs, shifted, width) if abs(shifted - loB) < 0.45 * fs else None
    res = {'schema': 'rfscout.verify/1', 'f_hz': f, 'width_hz': width,
           'receiver': rad.settings(), 'tunings': [{'fc_hz': lo, **{k: v for k, v in m.items() if not k.startswith('_')}} for lo, _, m in meas]}
    a_ok, b_ok = A['snr_db'] > 6, B['snr_db'] > 6
    if a_ok and b_ok and abs(A['snr_db'] - B['snr_db']) < 6 and abs(A['peak_hz'] - B['peak_hz']) < max(width / 4, 3e3):
        verdict = 'real: same absolute frequency and similar level at both tunings'
    elif a_ok != b_ok:
        mv = mB_shift and mB_shift['snr_db'] > 6 and not b_ok
        verdict = ('receiver artifact: it moves with the tuning' if mv else
                   'probably a receiver artifact or intermittent signal: seen at one tuning only')
    elif not a_ok and not b_ok:
        verdict = 'not seen at either tuning (signal off or intermittent - capture longer)'
    else:
        verdict = 'inconclusive: level differs by more than 6 dB between tunings'
    res['verdict'] = verdict
    grid = rad.clock_grid(fs)
    g = artifacts.nearest_harmonic(f, grid)
    if abs(f - g) < 2e3 and width <= 10e3:
        res['note'] = (f"{g/1e6:.1f} MHz is on the {'/'.join(f'{x/1e6:g}' for x in grid)} MHz clock grid: likely a harmonic of the receiver's own clock. It is radiated "
                       'inside the receiver, so it does not move with tuning. Definitive test: replace the antenna with a '
                       '50-ohm terminator - an internal harmonic stays, an external signal disappears.')
    if gain_test:
        step = rad.gain_step()
        low = rad.less_gain(step)
        p = os.path.join(tmp, f'verify_gain_{loA/1e6:.4f}{rad.ext}')
        cap = low.capture(p, loA, fs, seconds)
        low.write_meta(p, fs, loA, cap['start_unix'])
        G = _level_at(p, loA, fs, f, width)
        d_sig = A['level_db'] - G['level_db']
        d_floor = float(np.median(A['_floor']) - np.median(G['_floor']))
        ratio = d_sig / step
        res['gain_test'] = {'lna_step_db': step, 'gain_step_db': step, 'level_change_db': round(d_sig, 1), 'floor_change_db': round(d_floor, 1),
                            'db_per_db': round(ratio, 2),
                            'verdict': ('intermodulation/overload product (changes much faster than the gain)' if ratio > 1.7 else
                                        'linear (consistent with a real external signal)' if 0.6 < ratio < 1.4 else 'inconclusive')}
    if not keep_dir:
        for fn in os.listdir(tmp):
            os.remove(os.path.join(tmp, fn))
        os.rmdir(tmp)
    return res
