"""Satellite pass prediction from TLEs, with no external libraries.

Propagation: Keplerian orbit from the TLE mean elements plus J2 secular drift of RAAN, argument
of perigee and mean anomaly, and the TLE ndot term. Good to roughly +-30 s in pass times for a few
days around the TLE epoch (no short-period terms, no drag beyond ndot) - enough for scheduling a
recording. For precise work use SGP4.

Also gives the Doppler shift; useful as a test: during a satellite pass the received frequency
always *decreases* (approaching -> receding). A signal whose frequency rises during a session is
not a satellite (thermal drift of a ground transmitter rises too, typically after switch-on).
"""
from __future__ import annotations

import datetime as dt
import math

import numpy as np

MU = 398600.4418
RE = 6378.137
J2 = 1.08262668e-3
FLAT = 1 / 298.257223563
C_KMS = 299792.458


def parse_tle(paths: list[str], names: list[str] | None = None) -> list[dict]:
    want = [n.strip().upper() for n in names] if names else None
    sats = []
    for fn in paths:
        L = [l.rstrip() for l in open(fn, encoding='ascii', errors='replace') if l.strip()]
        i = 0
        while i < len(L) - 2:
            if not (L[i + 1].startswith('1 ') and L[i + 2].startswith('2 ')):
                i += 1
                continue
            nm, l1, l2 = L[i].strip(), L[i + 1], L[i + 2]
            i += 3
            if want and not any(w == nm.upper() or w in nm.upper() for w in want):
                continue
            yy = int(l1[18:20])
            doy = float(l1[20:32])
            ep = dt.datetime(2000 + yy if yy < 57 else 1900 + yy, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(days=doy - 1)
            sats.append(dict(name=nm, norad=int(l1[2:7]), epoch=ep, ndot=float(l1[33:43]) * 2 * math.pi / 1440 ** 2,
                             inc=math.radians(float(l2[8:16])), raan=math.radians(float(l2[17:25])),
                             ecc=float('0.' + l2[26:33]), argp=math.radians(float(l2[34:42])),
                             M=math.radians(float(l2[43:51])), n=float(l2[52:63]) * 2 * math.pi / 1440))
    return sats


def eci(s: dict, minutes) -> np.ndarray:
    t = np.asarray(minutes, float)
    n0 = s['n']
    e = s['ecc']
    i = s['inc']
    a0 = (MU / (n0 / 60) ** 2) ** (1 / 3)
    p = a0 * (1 - e * e)
    k = 1.5 * J2 * (RE / p) ** 2 * n0
    raan = s['raan'] - k * math.cos(i) * t
    argp = s['argp'] + k * (2 - 2.5 * math.sin(i) ** 2) * t
    M = s['M'] + (n0 + k * math.sqrt(1 - e * e) * (1 - 1.5 * math.sin(i) ** 2)) * t + s['ndot'] * t ** 2
    n = n0 + 2 * s['ndot'] * t
    a = (MU / (n / 60) ** 2) ** (1 / 3)
    E = M.copy()
    for _ in range(8):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    r = a * (1 - e * np.cos(E))
    u = argp + nu
    cO, sO, ci, si = np.cos(raan), np.sin(raan), math.cos(i), math.sin(i)
    return np.stack([r * (cO * np.cos(u) - sO * np.sin(u) * ci), r * (sO * np.cos(u) + cO * np.sin(u) * ci),
                     r * np.sin(u) * si], -1)


def gmst(t_unix) -> np.ndarray:
    jd = np.asarray(t_unix) / 86400.0 + 2440587.5
    T = (jd - 2451545.0) / 36525
    g = 280.46061837 + 360.98564736629 * (jd - 2451545.0) + 0.000387933 * T * T
    return np.radians(g % 360)


def look(s: dict, t_unix, lat: float, lon: float, alt_m: float = 0.0):
    """Elevation (deg), azimuth (deg), range (km) at unix times."""
    t_unix = np.atleast_1d(np.asarray(t_unix, float))
    r = eci(s, (t_unix - s['epoch'].timestamp()) / 60)
    th = gmst(t_unix)
    c, sn = np.cos(th), np.sin(th)
    xe, ye, ze = c * r[:, 0] + sn * r[:, 1], -sn * r[:, 0] + c * r[:, 1], r[:, 2]
    la, lo = math.radians(lat), math.radians(lon)
    e2 = FLAT * (2 - FLAT)
    N = RE / math.sqrt(1 - e2 * math.sin(la) ** 2)
    h = alt_m / 1000
    ox, oy, oz = (N + h) * math.cos(la) * math.cos(lo), (N + h) * math.cos(la) * math.sin(lo), (N * (1 - e2) + h) * math.sin(la)
    dx, dy, dz = xe - ox, ye - oy, ze - oz
    S = math.sin(la) * math.cos(lo) * dx + math.sin(la) * math.sin(lo) * dy - math.cos(la) * dz
    E = -math.sin(lo) * dx + math.cos(lo) * dy
    Z = math.cos(la) * math.cos(lo) * dx + math.cos(la) * math.sin(lo) * dy + math.sin(la) * dz
    rng = np.sqrt(dx * dx + dy * dy + dz * dz)
    return np.degrees(np.arcsin(Z / rng)), np.degrees(np.arctan2(E, -S)) % 360, rng


def doppler_hz(s: dict, t_unix, lat: float, lon: float, f_hz: float, alt_m: float = 0.0) -> np.ndarray:
    """Received-frequency offset (Hz) from the range rate (finite difference, 1 s)."""
    t = np.atleast_1d(np.asarray(t_unix, float))
    r1 = look(s, t - 0.5, lat, lon, alt_m)[2]
    r2 = look(s, t + 0.5, lat, lon, alt_m)[2]
    return -(r2 - r1) / C_KMS * f_hz


def predict(sats: list[dict], lat: float, lon: float, start: dt.datetime, hours: float = 48,
            min_el: float = 10.0, alt_m: float = 0.0, step_s: float = 10.0, f_hz: float | None = None) -> list[dict]:
    T = start.timestamp() + np.arange(0, hours * 3600, step_s)
    out = []
    for s in sats:
        el, az, rng = look(s, T, lat, lon, alt_m)
        up = el > 0
        d = np.diff(np.r_[0, up.astype(np.int8), 0])
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            k = a + int(np.argmax(el[a:b]))
            if el[k] < min_el:
                continue
            p = dict(satellite=s['name'], norad=s['norad'], aos_unix=float(T[a]), tca_unix=float(T[k]),
                     los_unix=float(T[b - 1]), max_el_deg=round(float(el[k]), 1), az_aos_deg=round(float(az[a])),
                     az_tca_deg=round(float(az[k])), az_los_deg=round(float(az[b - 1])),
                     range_tca_km=round(float(rng[k])), tle_age_days=round((start - s['epoch']).total_seconds() / 86400, 2))
            for key in ('aos', 'tca', 'los'):
                p[key] = dt.datetime.fromtimestamp(p[f'{key}_unix']).astimezone().isoformat(timespec='seconds')
            if f_hz:
                dop = doppler_hz(s, np.array([T[a], T[b - 1]]), lat, lon, f_hz, alt_m)
                p['doppler_aos_hz'] = round(float(dop[0]))
                p['doppler_los_hz'] = round(float(dop[1]))
            out.append(p)
    return sorted(out, key=lambda p: p['aos_unix'])


def frequency_trend_test(times_s: np.ndarray, freqs_hz: np.ndarray) -> dict:
    """Is a measured frequency track compatible with a satellite pass (monotonic decrease)?"""
    t = np.asarray(times_s, float)
    f = np.asarray(freqs_hz, float)
    if len(t) < 3:
        return {'verdict': 'insufficient data'}
    slope = float(np.polyfit(t - t[0], f, 1)[0])
    verdict = ('compatible with a satellite (frequency falling)' if slope < 0 else
               'not a satellite pass (frequency rising: typical of oscillator warm-up)')
    return {'slope_hz_per_s': round(slope, 3), 'verdict': verdict}
