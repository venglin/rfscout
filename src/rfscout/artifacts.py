"""Receiver and local-interference artifact checks.

Every one of these was mistaken for a real transmitter at least once during field work with a
HackRF One. They are *flags*, not verdicts: a flagged detection can still be real. When in
doubt, run ``rfscout verify`` (retune test) - a real signal stays at the same absolute
frequency when the receiver is retuned, an internal artifact moves with the tuning.

Flags:
  dc_spike         at the tuned centre (LO leakage / DC offset)
  band_edge        in the outer part of the captured band (filter roll-off, aliasing)
  clock_harmonic   narrow line on the receiver's clock grid: a multiple of 2.5 MHz for the HackRF
                   (10 MHz reference and its sub-multiples); for a USRP B2x0 a multiple of its
                   40 MHz reference or of the master clock (from the recording's metadata);
                   appears *exactly* on the grid
                   because tuning uses the same clock
  iq_image         a much stronger signal sits at the mirror frequency 2*fc - f
  comb             one of >= 5 equally spaced narrow lines (switching power supplies, USB,
                   displays; drift together over time)
  alias_of         a much stronger signal of similar width sits exactly one sample rate away: it
                   folds into the band because the analogue filter is not steep enough. One
                   recording cannot show this, so ``survey`` compares its tiles and
                   ``sweep analyze`` its emitters (hackrf_sweep samples at 20 Msps)
  overload         ADC clipping: intermodulation and many images expected
"""
from __future__ import annotations

import numpy as np

GRID_HZ = 2.5e6
LOW_LEVEL_RMS = 1.0         # ADC steps; HackRF, steady carrier: SNR -0.4 dB at 1.1, -1.5 dB at 0.94, -7 dB at 0.74


def nearest_harmonic(f_hz: float, grid_hz) -> float:
    """Nearest multiple of any clock in ``grid_hz`` (one spacing or a list of them)."""
    grids = grid_hz if isinstance(grid_hz, (list, tuple)) else [grid_hz]
    return min((round(f_hz / g) * g for g in grids if g), key=lambda h: abs(f_hz - h))


def flag_capture(dets: list, fc: float, fs: float, rbw: float, clip_fraction: float = 0.0,
                 grid_hz=GRID_HZ) -> list[str]:
    """Add flags to Detection objects in place; returns capture-level warnings."""
    warnings = []
    for d in dets:
        off = d.f_hz - fc
        if abs(d.f_peak_hz - fc) < max(3 * rbw, 15e3) and d.bw_hz < 60e3:
            d.flags.append('dc_spike')
        if abs(off) > 0.42 * fs:
            d.flags.append('band_edge')
        g = nearest_harmonic(d.f_peak_hz, grid_hz)
        if abs(d.f_peak_hz - g) <= max(1.5 * rbw, 1.5e3) and d.bw_hz <= max(4 * rbw, 5e3) and d.duty > 0.8:
            d.flags.append(f'clock_harmonic:{g/1e6:.1f}MHz')
    for d in dets:
        m = 2 * fc - d.f_hz
        for o in dets:
            if o is d or (d.burst_times_s and o.duty > 0.8):      # short bursts are no image of a steady signal
                continue
            if abs(o.f_hz - m) < (o.bw_hz + d.bw_hz) / 2 + 2 * rbw and o.snr_db > d.snr_db + 20:
                d.flags.append(f'iq_image_of:{o.f_hz/1e6:.4f}MHz')
                break
    for spacing, members in find_combs([d.f_peak_hz for d in dets if d.bw_hz < 20e3], rbw):
        for d in dets:
            if any(abs(d.f_peak_hz - f) < rbw for f in members):
                d.flags.append(f'comb:{spacing/1e3:.2f}kHz')
    if clip_fraction > 1e-3:
        warnings.append(f'overload: {clip_fraction*100:.2f}% of samples clipped - reduce the gain (HackRF: LNA/VGA, amp off); '
                        'expect intermodulation products and images')
    return warnings


def find_combs(freqs: list[float], rbw: float, min_lines: int = 5) -> list[tuple[float, list[float]]]:
    """Find arithmetic progressions of >= min_lines frequencies (tolerance ~1 RBW)."""
    f = np.sort(np.asarray(freqs, float))
    if len(f) < min_lines:
        return []
    tol = max(rbw * 1.2, 500.0)
    used = set()
    combs = []
    for i in range(len(f)):
        for j in range(i + 1, len(f)):
            s = f[j] - f[i]
            if s < 5 * rbw or s > 5e6:
                continue
            members = [f[i]]
            k = 1
            while True:
                tgt = f[i] + k * s
                n = np.argmin(np.abs(f - tgt))
                if abs(f[n] - tgt) > tol:
                    break
                members.append(f[n])
                k += 1
            if len(members) >= min_lines and not any(abs(s - c[0]) < tol and abs(members[0] - c[1][0]) < s for c in combs):
                key = tuple(np.round(members, -2))
                if key in used:
                    continue
                used.add(key)
                combs.append((float(s), [float(m) for m in members]))
    # keep the comb with the most members per spacing family
    combs.sort(key=lambda c: -len(c[1]))
    out: list = []
    for s, m in combs:
        if not any(set(np.round(m, -2)) <= set(np.round(o[1], -2)) for o in out):
            out.append((s, m))
    return out[:5]


def level_warning(rms: float | None) -> str | None:
    """Warning for an 8-bit recording whose noise does not reach one ADC step."""
    if rms is None or rms >= LOW_LEVEL_RMS:
        return None
    return (f'low level: the samples are only {rms:.2f} ADC steps rms, weak signals are lost in quantisation - '
            'raise the gain (HackRF: --vga, then --lna)')


def alias_source(lo: float, hi: float, level_db: float, others, fs: float, tol: float, margin_db: float,
                 max_ratio: float = 4.0) -> float | None:
    """Centre of the signal that lo..hi may be an alias of, or None.

    ``others``: (lo, hi, level_db) of the other signals. The source is one sample rate away, at
    least ``margin_db`` stronger, covers the shifted interval and is at most ``max_ratio`` times as wide.
    """
    best = None
    for a, b, lev in others:
        if lev < level_db + margin_db or (b - a) > max_ratio * (hi - lo):
            continue
        if any(a - tol <= lo + s and hi + s <= b + tol for s in (fs, -fs)) and (best is None or lev > best[0]):
            best = (lev, (a + b) / 2)
    return best[1] if best else None


def sweep_grid_spur(f_lo: float, f_hi: float, bin_hz: float, always_on: bool, grid: float = GRID_HZ) -> bool:
    """hackrf_sweep tunes in fixed steps; narrow always-on lines on a 2.5 MHz grid are artifacts."""
    if not always_on or (f_hi - f_lo) > 3 * bin_hz:
        return False
    c = (f_lo + f_hi) / 2
    return abs(c - round(c / grid) * grid) <= 2 * bin_hz


def point_flags(f_hz: float, bw_hz: float, grid_hz=GRID_HZ) -> list[str]:
    """Flags that depend only on the frequency (for single-channel recordings)."""
    g = nearest_harmonic(f_hz, grid_hz)
    if abs(f_hz - g) <= 1.5e3 and bw_hz <= 5e3:
        return [f'clock_harmonic:{g/1e6:.1f}MHz']
    return []
