"""IQ file access: raw formats, SigMF-style metadata sidecars, chunked reading.

Supported sample formats (interleaved I/Q):

    cs8   int8      (hackrf_transfer native)
    cu8   uint8     (rtl_sdr native, offset 127.5)
    cs16  int16 little-endian
    cf32  float32 little-endian, also written as .c64 / .cfile (numpy complex64)

Metadata (sample rate, centre frequency, start time) is stored in a SigMF-compatible JSON
sidecar ``<stem>.sigmf-meta``. The data file keeps its native extension and is referenced via
``core:dataset`` (SigMF "non-conforming dataset"), so files stay usable by other tools.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import numpy as np

FORMATS = {
    'cs8': (np.int8, 'ci8'),
    'cu8': (np.uint8, 'cu8'),
    'cs16': (np.int16, 'ci16_le'),
    'cf32': (np.float32, 'cf32_le'),
}
EXT_FORMAT = {'.cs8': 'cs8', '.s8': 'cs8', '.cu8': 'cu8', '.u8': 'cu8', '.cs16': 'cs16', '.s16': 'cs16',
              '.cf32': 'cf32', '.c64': 'cf32', '.cfile': 'cf32', '.fc32': 'cf32'}
SIGMF_FORMAT = {v[1]: k for k, v in FORMATS.items()}


def meta_path(path: str) -> str:
    stem = path[:-len('.sigmf-data')] if path.endswith('.sigmf-data') else os.path.splitext(path)[0]
    return stem + '.sigmf-meta'


def write_meta(path: str, fs: float, fc: float, fmt: str, start_unix: float | None = None,
               hw: str = 'HackRF One', **extra) -> str:
    """Write a SigMF-compatible sidecar next to ``path``. Extra keys go under ``rfscout:``."""
    start_unix = time.time() if start_unix is None else start_unix
    meta = {
        'global': {
            'core:datatype': FORMATS[fmt][1],
            'core:sample_rate': float(fs),
            'core:version': '1.0.0',
            'core:dataset': os.path.basename(path),
            'core:hw': hw,
            'core:recorder': 'rfscout',
            **{f'rfscout:{k}': v for k, v in extra.items()},
        },
        'captures': [{
            'core:sample_start': 0,
            'core:frequency': float(fc),
            'core:datetime': time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(start_unix))
            + f'.{int((start_unix % 1) * 1000):03d}Z',
        }],
        'annotations': [],
    }
    mp = meta_path(path)
    with open(mp, 'w') as fh:
        json.dump(meta, fh, indent=1)
    return mp


def read_meta(path: str) -> dict:
    """Return dict(fs, fc, fmt, start) from the sidecar, or {} if there is none."""
    mp = meta_path(path)
    if not os.path.exists(mp):
        return {}
    m = json.load(open(mp))
    g = m.get('global', {})
    cap = (m.get('captures') or [{}])[0]
    out = {'fs': g.get('core:sample_rate'), 'fc': cap.get('core:frequency'),
           'fmt': SIGMF_FORMAT.get(g.get('core:datatype', ''), None), 'start': cap.get('core:datetime'),
           'hw': g.get('core:hw'), 'clock_grid_hz': g.get('rfscout:clock_grid_hz')}
    return {k: v for k, v in out.items() if v is not None}


def guess_format(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == '.sigmf-data':
        return read_meta(path).get('fmt', 'cf32')
    if ext not in EXT_FORMAT:
        raise ValueError(f"cannot infer sample format from extension '{ext}'; pass fmt explicitly")
    return EXT_FORMAT[ext]


@dataclass
class IQFile:
    """Memory-mapped IQ recording. ``read(start, n)`` returns complex64 samples."""
    path: str
    fs: float
    fc: float = 0.0
    fmt: str = 'cs8'
    start: str | None = None
    clock_grid: tuple = (2.5e6,)       # spacings of the receiver's clock harmonics (HackRF: 2.5 MHz)
    _mm: np.memmap = field(default=None, repr=False)

    def __post_init__(self):
        dt = FORMATS[self.fmt][0]
        self._mm = np.memmap(self.path, dt, 'r')

    @property
    def n_samples(self) -> int:
        return len(self._mm) // 2

    @property
    def duration(self) -> float:
        return self.n_samples / self.fs

    def read(self, start: int = 0, n: int | None = None) -> np.ndarray:
        n = self.n_samples - start if n is None else min(n, self.n_samples - start)
        if n <= 0:
            return np.zeros(0, np.complex64)
        raw = self._mm[2 * start:2 * (start + n)]
        return to_complex(raw, self.fmt)

    def chunks(self, size: int, start: int = 0, stop: int | None = None):
        stop = self.n_samples if stop is None else min(stop, self.n_samples)
        for a in range(start, stop, size):
            yield a, self.read(a, min(size, stop - a))

    def close(self) -> None:
        """Release the memory map (needed on Windows before the file can be deleted)."""
        if self._mm is not None:
            mm = getattr(self._mm, '_mmap', None)
            self._mm = None
            if mm is not None:
                mm.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def clip_fraction(self, n: int = 4_000_000) -> float:
        """Fraction of int samples at full scale (ADC overload indicator). 0 for float files."""
        raw = np.asarray(self._mm[:2 * n])
        if self.fmt == 'cs8':
            return float(np.mean(np.abs(raw.astype(np.int16)) >= 127))
        if self.fmt == 'cu8':
            return float(np.mean((raw == 0) | (raw == 255)))
        if self.fmt == 'cs16':
            return float(np.mean(np.abs(raw.astype(np.int32)) >= 32000))     # 12-bit ADCs scaled by 16 top out at 32752
        return 0.0


    def level_rms(self, n: int = 4_000_000) -> float | None:
        """RMS of the samples in ADC steps without the DC offset (8-bit formats, else None)."""
        if self.fmt not in ('cs8', 'cu8') or self.n_samples == 0:
            return None
        a = 2 * max(0, (self.n_samples - n) // 2)          # middle of the file: no start-up transient
        raw = np.asarray(self._mm[a:a + 2 * n]).astype(np.float32)
        raw = raw[:len(raw) // 2 * 2]
        return float(np.sqrt((raw[0::2].var() + raw[1::2].var()) / 2))


def to_complex(raw: np.ndarray, fmt: str) -> np.ndarray:
    """Convert interleaved raw samples to complex64 (integer formats keep their native scale)."""
    if fmt == 'cf32':
        return np.ascontiguousarray(raw).view(np.complex64).copy()
    if fmt == 'cu8':
        return (raw.astype(np.float32) - 127.5).view(np.complex64)
    return np.ascontiguousarray(raw).astype(np.float32).view(np.complex64)


def open_iq(path: str, fs: float | None = None, fc: float | None = None, fmt: str | None = None) -> IQFile:
    """Open a recording; arguments override the sidecar metadata."""
    m = read_meta(path)
    fmt = fmt or m.get('fmt') or guess_format(path)
    fs = fs or m.get('fs')
    if not fs:
        raise ValueError(f"{path}: sample rate unknown (no .sigmf-meta sidecar); pass --rate")
    fc = fc if fc is not None else m.get('fc', 0.0)
    g = m.get('clock_grid_hz') or 2.5e6
    grid = tuple(float(x) for x in (g if isinstance(g, list) else [g]))
    return IQFile(path, float(fs), float(fc), fmt, m.get('start'), grid)


def save_c64(path: str, z: np.ndarray, fs: float, fc: float, **extra) -> None:
    z.astype(np.complex64).tofile(path)
    write_meta(path, fs, fc, 'cf32', **extra)
