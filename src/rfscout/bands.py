"""Band-plan lookup (informational; see data/bands.json). A user file can extend or override it
via $RFSCOUT_BANDS (same JSON layout)."""
from __future__ import annotations

import json
import os
from functools import lru_cache

_HERE = os.path.dirname(__file__)


@lru_cache(maxsize=1)
def load() -> list[dict]:
    bands = json.load(open(os.path.join(_HERE, 'data', 'bands.json')))['bands']
    extra = os.environ.get('RFSCOUT_BANDS')
    if extra and os.path.exists(extra):
        bands = json.load(open(extra))['bands'] + bands
    return bands


def lookup(f_hz: float) -> list[dict]:
    """All band entries containing ``f_hz``, narrowest first."""
    mhz = f_hz / 1e6
    hits = [b for b in load() if b['lo'] <= mhz <= b['hi']]
    return sorted(hits, key=lambda b: b['hi'] - b['lo'])


def names(f_hz: float) -> list[str]:
    return [b['name'] for b in lookup(f_hz)]


def overlapping(lo_hz: float, hi_hz: float) -> list[dict]:
    return [b for b in load() if b['lo'] * 1e6 < hi_hz and b['hi'] * 1e6 > lo_hz]
