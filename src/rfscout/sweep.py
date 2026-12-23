"""Long unattended sweep logging (hours; hackrf_sweep, or retuning sweeps on a UHD device) and analysis
of activity over time.

Logger (``log``): the bin set is fixed from the first complete sweeps; for each interval one row
is appended (constant memory, append-only, safe to interrupt) to:

    f.npy      bin centres (Hz)
    mx.f16     max power per bin                         (float16 dB)
    mean.f16   10*log10(linear mean) per bin             (float16 dB)
    cnt.u16    sweeps with the bin > floor + THR dB      (duty = cnt / nsweep)
    fl.f16     floor used per bin (tracks down fast, up slowly, 25th pct over +-0.5 MHz)
    rows.csv   t_s, unix_time, nsweep

Analyser (``analyze``): emitters = runs of adjacent active bins; per emitter mean duty, share of
intervals active, first/last seen, kind (continuous / intermittent / rare), band names and
artifact flags (sweep tuning-grid lines).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
from scipy.ndimage import percentile_filter

from . import artifacts, bands
from .radio import Radio

THR_DB = 8.0
HACKRF_SWEEP_FS = 20e6           # fixed in hackrf_sweep; strong signals alias by this much
SCHEMA = 'rfscout.sweep/1'


def log(out: str, f_lo_mhz: int, f_hi_mhz: int, seconds: float, interval_s: float = 10.0,
        bin_hz: float = 25e3, lna: int = 32, vga: int = 30, amp: bool = False, status=None,
        radio: Radio | None = None, rate: float | None = None) -> dict:
    rad = radio or Radio('hackrf', lna, vga, amp)
    os.makedirs(out, exist_ok=True)
    rad.keep_awake(True)
    lg = open(os.path.join(out, 'log.jsonl'), 'a')

    def L(**k):
        k['t'] = round(time.time(), 2)
        lg.write(json.dumps(k) + '\n')
        lg.flush()
        if status:
            status(k)
    prm = dict(f_lo_mhz=f_lo_mhz, f_hi_mhz=f_hi_mhz, bin_hz=bin_hz, interval_s=interval_s, thr_db=THR_DB,
               **rad.settings(), start=time.time())
    if rad.is_uhd:
        from . import uhd
        prm['sweep_rate'] = rate or uhd.SWEEP_RATE
    json.dump(prm, open(os.path.join(out, 'params.json'), 'w'))
    key2idx: dict = {}
    cache: dict = {}
    F = None
    fh: dict = {}
    st = dict(mx=None, s=None, c=None, fl=None, nsw=0)
    t0 = time.time()
    first_lo = None
    seen = 0
    rows = 0
    restarts = 0

    def idx_for(lo, bw, nv):
        k = (lo, bw, nv)
        a = cache.get(k)
        if a is None:
            keys = np.round((lo + bw * (np.arange(nv) + 0.5)) / 100.0).astype(np.int64) * 100
            a = np.array([key2idx.get(int(kk), -1) for kk in keys])
            cache[k] = a
        return a

    def fix_bins():
        nonlocal F
        F = np.array(sorted(key2idx))
        for i, k in enumerate(F):
            key2idx[int(k)] = i
        cache.clear()
        np.save(os.path.join(out, 'f.npy'), F.astype(np.float64))
        for nm in ('mx.f16', 'mean.f16', 'cnt.u16', 'fl.f16'):
            fh[nm] = open(os.path.join(out, nm), 'ab')
        fh['rows'] = open(os.path.join(out, 'rows.csv'), 'a')
        st.update(mx=np.full(len(F), -200.0), s=np.zeros(len(F)), c=np.zeros(len(F)))
        L(ev='bins', n=len(F), f0=float(F[0]), f1=float(F[-1]))
        if rad.cal.get('source') not in (None, 'none'):          # correction known once the radio is open
            L(ev='calibration', **rad.cal)
            prm.update(rad.settings())
            json.dump(prm, open(os.path.join(out, 'params.json'), 'w'))

    def flush(now):
        nsw = max(st['nsw'], 1)
        mean = 10 * np.log10(st['s'] / nsw + 1e-20)
        fh['mx.f16'].write(st['mx'].astype(np.float16).tobytes())
        fh['mean.f16'].write(mean.astype(np.float16).tobytes())
        fh['cnt.u16'].write(np.minimum(st['c'], 65535).astype(np.uint16).tobytes())
        fh['fl.f16'].write((st['fl'] if st['fl'] is not None else mean).astype(np.float16).tobytes())
        fh['rows'].write(f"{now - t0:.1f},{now:.1f},{st['nsw']}\n")
        for f_ in fh.values():
            f_.flush()
        base = mean if st['fl'] is None else np.minimum(mean, st['fl'] + 0.3)
        w = max(3, int(round(1e6 / np.median(np.diff(F)))) | 1)
        st['fl'] = np.minimum(base, percentile_filter(base, 25, size=w, mode='nearest') + 1.0)
        st['mx'][:] = -200
        st['s'][:] = 0
        st['c'][:] = 0
        st['nsw'] = 0

    t_iv = None
    L(ev='start', f_lo_mhz=f_lo_mhz, f_hi_mhz=f_hi_mhz, seconds=seconds)
    try:
        while time.time() - t0 < seconds:
            for lo, bw, v in rad.sweep_lines(f_lo_mhz, f_hi_mhz, bin_hz, rate):
                if F is None:
                    if first_lo is None:
                        first_lo = lo
                    elif lo == first_lo:
                        seen += 1
                        if seen >= 2:
                            fix_bins()
                            t_iv = time.time()
                    if F is None:
                        for kk in np.round((lo + bw * (np.arange(len(v)) + 0.5)) / 100.0).astype(np.int64) * 100:
                            key2idx.setdefault(int(kk), len(key2idx))
                        continue
                ix = idx_for(lo, bw, len(v))
                ok = ix >= 0
                ix, v = ix[ok], v[ok]
                if lo == first_lo:
                    st['nsw'] += 1
                st['mx'][ix] = np.maximum(st['mx'][ix], v)
                st['s'][ix] += 10 ** (v / 10)
                if st['fl'] is not None:
                    st['c'][ix] += v > st['fl'][ix] + THR_DB
                now = time.time()
                if now - t_iv >= interval_s:
                    flush(now)
                    t_iv = now
                    rows += 1
                    if rows % 60 == 0:
                        L(ev='progress', rows=rows, restarts=restarts, elapsed_s=round(now - t0))
                if now - t0 > seconds:
                    break
            if time.time() - t0 < seconds:
                restarts += 1
                L(ev='restart', n=restarts)
                time.sleep(2)
    finally:
        if F is not None and st['nsw']:
            flush(time.time())
            rows += 1
        L(ev='done', rows=rows, restarts=restarts)
        rad.keep_awake(False)
    return {'out': out, 'rows': rows, 'restarts': restarts}


def analyze(run: str, out: str | None = None, band_list: list | None = None, dmin: float = 0.003,
            plots: bool = False) -> dict:
    F = np.load(os.path.join(run, 'f.npy'))
    NB = len(F)
    rows = np.loadtxt(os.path.join(run, 'rows.csv'), delimiter=',', ndmin=2)
    NT = min(len(rows), os.path.getsize(os.path.join(run, 'cnt.u16')) // (2 * NB))
    if NT < 2:
        raise ValueError('need at least 2 intervals')
    rows = rows[:NT]
    nsw = np.maximum(rows[:, 2], 1)

    def mm(nm, dt):
        return np.memmap(os.path.join(run, nm), dt, 'r', shape=(NT, NB))
    cnt, mx, fl = mm('cnt.u16', np.uint16), mm('mx.f16', np.float16), mm('fl.f16', np.float16)
    sel = np.ones(NB, bool)
    pp = os.path.join(run, 'params.json')
    prm = json.load(open(pp)) if os.path.exists(pp) else {}
    hackrf_grid = prm.get('device', 'hackrf') == 'hackrf'     # tuning-grid lines are a hackrf_sweep artifact
    if not band_list and prm:                         # hackrf_sweep covers whole 20 MHz steps: crop to the request
        band_list = [(prm['f_lo_mhz'] * 1e6, prm['f_hi_mhz'] * 1e6)]
    if band_list:
        sel[:] = False
        for a, b in band_list:
            sel |= (F >= a) & (F <= b)
    cols = np.flatnonzero(sel)
    Fs = F[cols]
    bw = float(np.median(np.diff(F)))
    D = cnt[:, cols].astype(np.float32) / nsw[:, None].astype(np.float32)
    D[0] = 0                                       # first interval has no floor yet
    MX = mx[:, cols].astype(np.float32)
    flr = np.median(fl[1:, cols].astype(np.float32), axis=0)
    dmean = D.mean(0)
    hot = (dmean > dmin) | ((D >= 0.05).sum(0) >= 3)
    runs_ = []
    i = 0
    while i < len(cols):
        if not hot[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(cols) and (hot[j + 1] or (j + 2 < len(cols) and hot[j + 2]) or
                                     (j + 3 < len(cols) and hot[j + 3])) and Fs[j + 1] - Fs[j] < 1.5 * bw:
            j += 1
        while not hot[j]:
            j -= 1
        runs_.append((i, j))
        i = j + 1
    t_h = rows[:, 0] / 3600
    EM = []
    for i, j in runs_:
        sl = slice(i, j + 1)
        act = D[:, sl].max(1)
        pk = i + int(np.argmax(dmean[sl]))
        on = act >= 0.02
        e = dict(f_hz=round(float((Fs[i] + Fs[j]) / 2)), f_peak_hz=round(float(Fs[pk])),
                 f_lo_hz=round(float(Fs[i] - bw / 2)), f_hi_hz=round(float(Fs[j] + bw / 2)),
                 width_hz=round(float(Fs[j] - Fs[i] + bw)), duty_mean=round(float(act[1:].mean()), 4),
                 frac_intervals_on=round(float(on[1:].mean()), 4), n_intervals_on=int(on.sum()),
                 peak_db_over_floor=round(float((MX[1:, sl] - flr[sl]).max()), 1),
                 first_h=round(float(t_h[on][0]), 3) if on.any() else None,
                 last_h=round(float(t_h[on][-1]), 3) if on.any() else None, flags=[])
        e['kind'] = ('continuous' if e['frac_intervals_on'] > 0.95 and e['duty_mean'] > 0.8 else
                     'intermittent' if e['frac_intervals_on'] > 0.05 else 'rare')
        if hackrf_grid and artifacts.sweep_grid_spur(Fs[i], Fs[j], bw, e['frac_intervals_on'] > 0.9):
            e['flags'].append('sweep_grid')
        e['bands'] = bands.names(e['f_hz'])
        e['_act'] = act
        EM.append(e)
    if hackrf_grid:
        spans = [(e['f_lo_hz'], e['f_hi_hz'], e['peak_db_over_floor']) for e in EM]
        for e in EM:
            src = artifacts.alias_source(e['f_lo_hz'], e['f_hi_hz'], e['peak_db_over_floor'], spans, HACKRF_SWEEP_FS, bw, 15.0)
            if src:
                e['flags'].append(f'alias_of:{src/1e6:.4f}MHz')
    EM.sort(key=lambda e: -e['duty_mean'] * max(e['width_hz'], 1))
    res = {'schema': SCHEMA, 'run': run, 'intervals': int(NT), 'hours': round(float(rows[-1, 0] / 3600), 3),
           'bins': int(len(cols)), 'bin_hz': bw, 'emitters': [{k: v for k, v in e.items() if not k.startswith('_')} for e in EM]}
    if out:
        os.makedirs(out, exist_ok=True)
        json.dump(res, open(os.path.join(out, 'emitters.json'), 'w'), indent=1)
        if plots:
            _plots(out, D, Fs, rows, NT, EM, band_list or [(Fs[0], Fs[-1])])
    return res


def _plots(out, D, Fs, rows, NT, EM, band_list):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for a, b in band_list:
        m = (Fs >= a) & (Fs <= b)
        if not m.any():
            continue
        k = max(1, NT // 1500)
        img = D[:NT // k * k, m].reshape(-1, k, m.sum()).max(1)
        fig = plt.figure(figsize=(18, 9))
        plt.imshow(img, aspect='auto', origin='lower', cmap='magma', vmin=0, vmax=0.5,
                   extent=[a / 1e6, b / 1e6, 0, rows[-1, 0] / 3600], interpolation='nearest')
        plt.colorbar(label='duty cycle')
        plt.xlabel('MHz')
        plt.ylabel('hours since start')
        plt.title(f'duty cycle {a/1e6:.1f}-{b/1e6:.1f} MHz')
        plt.tight_layout()
        plt.savefig(os.path.join(out, f'duty_{a/1e6:.0f}-{b/1e6:.0f}.png'), dpi=70)
        plt.close(fig)
