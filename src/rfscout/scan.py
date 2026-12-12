"""Scan pipeline for recordings: spectrogram -> detections -> artifact flags -> per-signal
feature extraction, protocol search and classification. Produces plain JSON-able dicts."""
from __future__ import annotations

import time

import numpy as np

from . import artifacts, bands, classify, dsp, features, protocols
from .iq import IQFile

SCHEMA = 'rfscout.scan/1'


def default_nfft(fs: float) -> int:
    """~1-2 kHz resolution bandwidth."""
    return int(2 ** np.clip(np.round(np.log2(fs / 1500)), 6, 16))


def channel_rate(bw: float, fs: float) -> float:
    """Output rate for a signal of width ``bw``: >= 3x its width, >= 25 kHz, <= input rate."""
    return float(min(fs, max(25e3, 3 * bw)))


MAX_SAMPLES = 6_000_000        # per-signal analysis budget (wideband signals need far fewer seconds)


def identify_channel(z: np.ndarray, fs: float, max_seconds: float = 60.0) -> dict:
    max_seconds = min(max_seconds, MAX_SAMPLES / fs)
    F = features.analyze(z, fs, max_seconds)
    P = protocols.identify(z[:int(max_seconds * fs)], fs, F)
    ids = protocols.summarize(P)
    C = classify.classify(F, P, ids)
    return {'classification': C, 'protocols': ids, 'protocol_search': P, 'features': F}


def scan(iq: IQFile, nfft: int | None = None, skip_s: float = 0.25, max_seconds: float | None = None,
         identify: bool = True, max_identify: int = 40, identify_seconds: float = 60.0,
         include_flagged: bool = False, min_snr: float = 0.0, f_range: tuple | None = None,
         progress=None, keep_spectrum: bool = False) -> dict:
    """Full analysis of one recording. Set ``identify=False`` for detection only."""
    t_start = time.time()
    nfft = nfft or default_nfft(iq.fs)
    P, f, frame_s = dsp.spectrogram(iq, nfft, skip_s=skip_s, max_seconds=max_seconds)
    rbw = iq.fs / nfft
    usable = np.abs(f - iq.fc) <= 0.47 * iq.fs
    dets, floor = dsp.detect(P, f, frame_s, usable, t0=skip_s)
    dets = [d for d in dets if d.snr_db >= min_snr]
    clip = iq.clip_fraction()
    warnings = artifacts.flag_capture(dets, iq.fc, iq.fs, rbw, clip, iq.clock_grid)
    if f_range:                       # flag on the whole band (images, combs), report the range only
        dets = [d for d in dets if f_range[0] <= d.f_hz < f_range[1]]
    if iq.fs >= 1e6 and 0.0 < (iq.duration - skip_s) < 1.0:
        warnings.append('short recording: duty cycles and burst statistics are unreliable below ~1 s')
    out = {
        'schema': SCHEMA, 'file': iq.path, 'fc_hz': iq.fc, 'fs_hz': iq.fs, 'format': iq.fmt,
        'duration_s': round(iq.duration, 3), 'skip_s': skip_s, 'rbw_hz': round(rbw, 2),
        'frames': int(P.shape[0]), 'clip_fraction': round(clip, 6),
        'noise_floor_db_median': round(float(np.median(floor)), 2), 'warnings': warnings, 'signals': [],
    }
    sig = []
    for d in dets:
        e = d.as_dict()
        e['bands'] = bands.names(d.f_hz)
        sig.append(e)
    todo = []
    if identify and sig:
        todo = [(i, s) for i, s in enumerate(sig) if include_flagged or not _hard_flag(s['flags'])]
        todo = sorted(todo, key=lambda t: -t[1]['snr_db'])[:max_identify]
        chans = [(i, s['f_hz'], channel_rate(max(s['bw_hz'], 2 * rbw), iq.fs)) for i, s in todo]
    if todo:
        if progress:
            progress(f"extracting {len(chans)} channels")
        wide = max(c[2] for c in chans)
        X = dsp.extract(iq, chans, max_seconds=min(identify_seconds, max(MAX_SAMPLES / wide, 2.0) if wide > 1e6 else identify_seconds),
                        skip_s=skip_s)
        for i, s in todo:
            z, ofs, fabs = X[i]
            r = identify_channel(z, ofs, identify_seconds)
            off = r['features'].get('center_offset_hz', 0.0)
            s['f_center_hz'] = round(fabs + off, 1)
            s['channel_fs_hz'] = round(ofs, 1)
            s.update(r)
    for s in sig:
        if 'classification' not in s:
            s['classification'] = {'label': 'artifact?' if _hard_flag(s['flags']) else 'not_identified',
                                   'confidence': 0.0, 'summary': ', '.join(s['flags']) or 'skipped', 'evidence': []}
    out['signals'] = sig
    out['elapsed_s'] = round(time.time() - t_start, 2)
    if keep_spectrum:
        out['_spectrum'] = (P, f, frame_s, floor)
    return out


def _hard_flag(flags: list[str]) -> bool:
    return any(f.startswith(('dc_spike', 'clock_harmonic', 'iq_image_of', 'band_edge')) for f in flags)


def identify_file(iq: IQFile, f_abs: float | None = None, width: float | None = None,
                  skip_s: float = 0.0, max_seconds: float = 60.0) -> dict:
    """Identify one signal. Narrowband files (fs <= 500 kHz) with no ``f_abs`` are analysed whole."""
    t0 = time.time()
    if f_abs is None and iq.fs <= 500e3:
        z = iq.read(int(skip_s * iq.fs), int(max_seconds * iq.fs))
        r = identify_channel(z, iq.fs, max_seconds)
        fabs, ofs = iq.fc, iq.fs
    else:
        if f_abs is None:
            raise ValueError('wideband file: give the signal frequency (--at)')
        ofs = channel_rate(width or 25e3, iq.fs)
        z, ofs, fabs = dsp.extract(iq, [(0, f_abs, ofs)], max_seconds=max_seconds, skip_s=skip_s)[0]
        r = identify_channel(z, ofs, max_seconds)
    off = r['features'].get('center_offset_hz', 0.0)
    flags = artifacts.point_flags(fabs + off, r['features'].get('bw99_hz') or 0.0, iq.clock_grid)
    if flags and r['classification']['label'] in ('cw', 'unknown', 'noise_like'):
        r['classification']['summary'] += f" - on the {'/'.join(f'{g/1e6:g}' for g in iq.clock_grid)} MHz clock grid: probably a harmonic of the receiver clock"
    return {'schema': 'rfscout.identify/1', 'file': iq.path, 'f_center_hz': round(fabs + off, 1),
            'channel_fs_hz': round(ofs, 1), 'bands': bands.names(fabs + off), 'flags': flags, **r,
            'elapsed_s': round(time.time() - t0, 2)}
