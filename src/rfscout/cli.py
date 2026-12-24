"""rfscout command line. Every command prints a human-readable summary, or JSON with --json
(stable schemas, see docs/json-output.md). Progress and logs go to stderr, results to stdout.

Exit codes: 0 ok, 1 error, 2 bad usage, 3 receiver (HackRF / UHD) not available.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time

import numpy as np

from . import __version__

_SUFFIX = {'k': 1e3, 'K': 1e3, 'M': 1e6, 'm': 1e6, 'G': 1e9, 'g': 1e9}


def freq(s: str) -> float:
    """Parse '433.92M', '8e6', '100k', '1.2G' -> Hz."""
    m = re.fullmatch(r'\s*([0-9.eE+-]+)\s*([kKmMgG]?)(?:[hH][zZ])?\s*', str(s))
    if not m:
        raise argparse.ArgumentTypeError(f"not a frequency: {s!r}")
    return float(m.group(1)) * _SUFFIX.get(m.group(2), 1.0)


def frange(s: str) -> tuple[float, float]:
    a, b = s.split(':')
    lo, hi = freq(a), freq(b)
    if hi <= lo:
        raise argparse.ArgumentTypeError('range must be LO:HI with HI > LO')
    return lo, hi


def _jsonable(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (dt.datetime, dt.date)):
        return o.isoformat()
    return str(o)


def emit(args, obj: dict, human) -> None:
    obj = {k: v for k, v in obj.items() if not k.startswith('_')}
    if getattr(args, 'out_json', None):
        with open(args.out_json, 'w') as fh:
            json.dump(obj, fh, indent=1, default=_jsonable)
    if args.json:
        json.dump(obj, sys.stdout, indent=1, default=_jsonable)
        sys.stdout.write('\n')
    else:
        human(obj)


def err(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def mhz(f) -> str:
    return f"{f/1e6:.4f}"


# ----------------------------------------------------------------------------- human printers

def print_signals(sigs: list, header: str = '') -> None:
    if header:
        print(header)
    if not sigs:
        print('  no signals detected')
        return
    print(f"  {'MHz':>11} {'bw kHz':>7} {'SNR':>5} {'duty':>5}  {'label':<14} {'conf':>4}  summary / flags")
    for s in sigs:
        c = s.get('classification', {})
        fl = (' [' + ', '.join(s['flags']) + ']') if s.get('flags') else ''
        f0 = s.get('f_center_hz', s['f_hz'])
        print(f"  {mhz(f0):>11} {s['bw_hz']/1e3:7.1f} {s['snr_db']:5.1f} {s['duty']:5.2f}  "
              f"{c.get('label', '?'):<14} {c.get('confidence', 0):4.2f}  {c.get('summary', '')}{fl}")
        if s.get('bands'):
            print(f"  {'':>11} band: {', '.join(s['bands'][:2])}")


def print_scan(r: dict) -> None:
    print(f"{r['file']}: fc {mhz(r['fc_hz'])} MHz, fs {r['fs_hz']/1e6:.3f} Msps, {r['duration_s']:.1f} s, "
          f"RBW {r['rbw_hz']:.0f} Hz, clipped {r['clip_fraction']*100:.3f}%")
    for w in r['warnings']:
        print(f"  WARNING: {w}")
    print_signals(r['signals'])
    print(f"  ({r['elapsed_s']} s)")


def print_identify(r: dict) -> None:
    c = r['classification']
    print(f"{r['file']}: {mhz(r['f_center_hz'])} MHz (channel {r['channel_fs_hz']/1e3:.1f} ksps)")
    print(f"  label      {c['label']}  (confidence {c['confidence']:.2f})")
    print(f"  summary    {c['summary']}")
    for e in c.get('evidence', []):
        print(f"  evidence   {e}")
    if c.get('alternatives'):
        print(f"  also fits  {', '.join(c['alternatives'])}")
    if r.get('bands'):
        print(f"  band       {', '.join(r['bands'])}")
    F = r['features']
    keys = ['snr_db', 'bw99_hz', 'duty', 'n_bursts', 'burst_ms_median', 'burst_period_ms', 'env_excess', 'fm_dev_hz',
            'symbol_rate', 'fsk_levels_hz', 'ctcss_hz', 'audio_fsk_tones_hz', 'ook_unit_us', 'ofdm_tu_us']
    print('  features   ' + ', '.join(f"{k}={F[k]}" for k in keys if F.get(k) not in (None, [], 0)))


# ----------------------------------------------------------------------------- commands

def cmd_doctor(a):
    from . import hackrf, uhd
    from .radio import device_name
    r = {'schema': 'rfscout.doctor/1', 'version': __version__, 'python': sys.version.split()[0],
         'numpy': np.__version__}
    import scipy
    r['scipy'] = scipy.__version__
    try:
        import matplotlib
        r['matplotlib'] = matplotlib.__version__
    except ImportError:
        r['matplotlib'] = None
    r.update(hackrf.info())
    r['uhd'] = uhd.info(a.uhd_args or '')
    hk_ok = bool(r['tools'].get('hackrf_transfer')) and bool(r['devices'])
    uhd_ok = bool(r['uhd']['tools'].get('uhd')) and bool(r['uhd']['devices'])
    want = device_name(a.device) if (a.device or os.environ.get('RFSCOUT_DEVICE')) else None
    r['ok'] = {'hackrf': hk_ok, 'uhd': uhd_ok, None: hk_ok or uhd_ok}[want]

    def human(r):
        print(f"rfscout {r['version']}  python {r['python']}  numpy {r['numpy']}  scipy {r['scipy']}  "
              f"matplotlib {r['matplotlib'] or '(not installed: no PNG output)'}")
        for t, p in r['tools'].items():
            print(f"  {t:16s} {p or 'NOT FOUND'}")
        for d in r['devices']:
            print(f"  device: serial {d.get('serial', '?')}  firmware {d.get('firmware', '?')}")
        if not r['devices']:
            print('  no HackRF found')
        if r.get('busy'):
            print('  HackRF is busy (another program is using it)')
        u = r['uhd']
        print(f"  {'uhd library':16s} {u['tools'].get('uhd') or 'NOT FOUND'}")
        for d in u['devices']:
            print(f"  device: USRP {d.get('product', '?')}  serial {d.get('serial', '?')}  name {d.get('name', '')}  (use --device uhd)")
        if u['tools'].get('uhd') and not u['devices']:
            print('  no UHD device found')
        if not r['ok']:
            print('  (offline commands still work: scan, identify, sweep analyze, passes, bands, synth)')
    emit(a, r, human)
    return 0 if r['ok'] else 3


def cmd_bands(a):
    from . import bands
    r = {'schema': 'rfscout.bands/1', 'f_hz': a.freq, 'bands': bands.lookup(a.freq)}

    def human(r):
        print(f"{mhz(r['f_hz'])} MHz:")
        for b in r['bands'] or [{'name': 'no entry', 'use': '', 'lo': 0, 'hi': 0, 'modes': []}]:
            print(f"  {b['name']} ({b['lo']}-{b['hi']} MHz): {b['use']}" + (f"; expect {', '.join(b['modes'])}" if b['modes'] else ''))
    emit(a, r, human)
    return 0


def cmd_capture(a):
    from . import iq
    from .radio import Radio
    rad = Radio.from_args(a)
    out = a.out or f"cap_{a.freq/1e6:.3f}MHz_{time.strftime('%Y%m%d_%H%M%S')}{rad.ext}"
    if iq.EXT_FORMAT.get(os.path.splitext(out)[1].lower(), rad.fmt) != rad.fmt:
        err(f"error: {rad.hw} records {rad.fmt}; use a {rad.ext} file name")
        return 2
    err(f"capturing {a.seconds} s at {mhz(a.freq)} MHz, {a.rate/1e6:g} Msps ({rad.hw}) -> {out}")
    cap = rad.capture(out, a.freq, a.rate, a.seconds)
    rad.write_meta(out, a.rate, a.freq, cap['start_unix'])
    if rad.settings().get('ppm_source'):
        s = rad.settings()
        err(f"frequency correction {s['ppm']:+.3f} ppm ({s['ppm_source']})")
    r = {'schema': 'rfscout.capture/1', **cap, 'meta': iq.meta_path(out)}
    emit(a, r, lambda r: print(f"wrote {r['path']} ({r['samples']/r['fs']:.1f} s) + {r['meta']}"))
    return 0


def cmd_calibrate(a):
    from . import uhd
    from .radio import device_name
    if device_name(a.device or 'uhd') != 'uhd':
        err('calibrate needs a UHD device with a PPS input (the HackRF has none)')
        return 2
    err(f"measuring the reference against the PPS input for {a.seconds:g} s ...")
    r = {'schema': 'rfscout.calibrate/1', **uhd.calibrate(a.uhd_args or '', a.seconds)}

    def human(r):
        print(f"{r['device_name']}: reference error {r['ppm']:+.4f} ppm (+-{r['ppm_err']:.4f}), "
              f"{r['edges']} PPS edges over {r['span_s']:g} s, jitter {r['jitter_ns']:g} ns")
        for f in (100e6, 433.92e6, 1090e6):
            print(f"  at {f/1e6:g} MHz signals appear {-r['ppm'] * f / 1e6:+.0f} Hz off without correction")
        print(f"  correct with: --ppm {r['ppm']:.3f}   (or measure each time: --pps-cal)")
    emit(a, r, human)
    return 0


def _open(a):
    from . import iq
    return iq.open_iq(a.file, a.rate, a.freq, a.format)


def cmd_scan(a):
    from . import scan
    with _open(a) as x:
        r = scan.scan(x, nfft=a.nfft, skip_s=a.skip, max_seconds=a.max_seconds, identify=not a.no_identify,
                      max_identify=a.max_identify, identify_seconds=a.identify_seconds, include_flagged=a.all,
                      min_snr=a.min_snr, f_range=a.range, progress=None if a.json else err, keep_spectrum=bool(a.png),
                      weak_bursts=not a.no_weak_bursts)
    if a.png:
        from . import plot
        plot.scan_png(r, a.png, *(a.range or (None, None)))
        r['png'] = a.png
    emit(a, r, print_scan)
    return 0


def cmd_identify(a):
    from . import scan
    with _open(a) as x:
        r = scan.identify_file(x, a.at, a.width, a.skip, a.seconds)
    emit(a, r, print_identify)
    return 0


def cmd_survey(a):
    from . import live
    from .radio import Radio
    r = live.survey(a.range[0], a.range[1], a.seconds, a.rate, a.out, a.keep, a.lna, a.vga, a.amp,
                    not a.no_identify, progress=err, radio=Radio.from_args(a))

    def human(r):
        print(f"survey {mhz(r['range_hz'][0])}-{mhz(r['range_hz'][1])} MHz, {len(r['tiles'])} tile(s) x {r['seconds_per_tile']} s")
        if r['bands']:
            print(f"  bands: {'; '.join(r['bands'])}")
        for w in r['warnings']:
            print(f"  WARNING: {w}")
        print_signals(r['signals'])
    emit(a, r, human)
    return 0


def cmd_verify(a):
    from . import live
    from .radio import Radio
    r = live.verify(a.at, a.width, a.seconds, a.rate, a.gain_test, a.lna, a.vga, a.amp, a.keep, radio=Radio.from_args(a))

    def human(r):
        print(f"verify {mhz(r['f_hz'])} MHz:")
        for t in r['tunings']:
            print(f"  tuned {mhz(t['fc_hz'])}: SNR {t['snr_db']:5.1f} dB (max-hold {t['maxhold_snr_db']:.1f}), peak at {mhz(t['peak_hz'])}")
        print(f"  -> {r['verdict']}")
        if r.get('note'):
            print(f"  note: {r['note']}")
        if 'gain_test' in r:
            g = r['gain_test']
            print(f"  gain test: gain -{g['gain_step_db']} dB -> level -{g['level_change_db']} dB ({g['db_per_db']} dB/dB): {g['verdict']}")
    emit(a, r, human)
    return 0


def cmd_watch(a):
    from . import watch
    from .radio import Radio
    res = watch.run_window(a.out, a.freq, a.start, a.end, a.seconds, fs=a.rate, thr_db=a.thr, min_width=a.min_width,
                           max_width=a.max_width, persist=a.persist, close_after=a.close_after, out_rate=a.out_rate,
                           identify=not a.no_identify, lna=a.lna, vga=a.vga, amp=a.amp, force_khz=a.force, radio=Radio.from_args(a),
                           status=(lambda k: print(json.dumps(k, default=_jsonable), file=sys.stderr, flush=True)) if not a.quiet else None)
    r = {'schema': 'rfscout.watch/1', 'out': a.out, 'channels': res}

    def human(r):
        print(f"watch finished: {len(r['channels'])} channel(s) recorded in {r['out']}")
        for c in r['channels']:
            print(f"  {c['f_khz']/1e3:.3f} MHz  {c['label']:<12} {c['confidence']:.2f}  {c['summary']}")
    emit(a, r, human)
    return 0


def cmd_sweep_log(a):
    from . import sweep
    from .radio import Radio
    rad = Radio.from_args(a)
    lo, hi = (a.range[0] / 1e6, a.range[1] / 1e6) if rad.is_uhd else (int(a.range[0] / 1e6), int(np.ceil(a.range[1] / 1e6)))
    r = sweep.log(a.out, lo, hi, a.hours * 3600, a.interval, a.bin, a.lna, a.vga, a.amp,
                  status=None if a.quiet else (lambda k: err(json.dumps(k))), radio=rad, rate=a.rate)
    emit(a, {'schema': 'rfscout.sweep_log/1', **r}, lambda r: print(f"{r['rows']} intervals written to {r['out']} ({r['restarts']} restarts)"))
    return 0


def cmd_sweep_analyze(a):
    from . import sweep
    r = sweep.analyze(a.run, a.out, a.bands, a.dmin, a.plots)

    def human(r):
        print(f"{r['run']}: {r['intervals']} intervals ({r['hours']} h), {r['bins']} bins of {r['bin_hz']/1e3:.2f} kHz, "
              f"{len(r['emitters'])} emitters")
        print(f"  {'MHz':>10} {'width kHz':>9} {'duty':>6} {'on':>6} {'peak dB':>7}  {'kind':<12} band / flags")
        for e in r['emitters'][:a.top]:
            print(f"  {mhz(e['f_hz']):>10} {e['width_hz']/1e3:9.1f} {e['duty_mean']:6.3f} {e['frac_intervals_on']:6.3f} "
                  f"{e['peak_db_over_floor']:7.1f}  {e['kind']:<12} {(e['bands'] or [''])[0]}{' [' + ', '.join(e['flags']) + ']' if e['flags'] else ''}")
    emit(a, r, human)
    return 0


def cmd_passes(a):
    from . import passes
    if a.lat is None or a.lon is None:
        lat, lon = os.environ.get('RFSCOUT_LAT'), os.environ.get('RFSCOUT_LON')
        if lat is None or lon is None:
            err('give --lat/--lon (or set RFSCOUT_LAT / RFSCOUT_LON)')
            return 2
        a.lat, a.lon = float(lat), float(lon)
    sats = passes.parse_tle(a.tle, a.sat.split('|') if a.sat else None)
    if not sats:
        err('no matching satellites in the TLE file(s)')
        return 1
    start = dt.datetime.now(dt.timezone.utc) if a.start == 'now' else dt.datetime.fromisoformat(a.start).astimezone(dt.timezone.utc)
    ps = passes.predict(sats, a.lat, a.lon, start, a.hours, a.min_el, a.alt, f_hz=a.freq)
    r = {'schema': 'rfscout.passes/1', 'start': start.isoformat(), 'hours': a.hours, 'min_el_deg': a.min_el, 'passes': ps}

    def human(r):
        for p in r['passes']:
            dop = f"  Doppler {p['doppler_aos_hz']:+d}..{p['doppler_los_hz']:+d} Hz" if 'doppler_aos_hz' in p else ''
            print(f"{p['satellite']:<24} AOS {p['aos'][5:16].replace('T', ' ')}  TCA {p['tca'][11:19]}  LOS {p['los'][11:19]}  "
                  f"max {p['max_el_deg']:4.0f} deg  az {p['az_aos_deg']:3.0f}->{p['az_tca_deg']:3.0f}->{p['az_los_deg']:3.0f}{dop}"
                  f"  (TLE {p['tle_age_days']:.1f} d)")
        if not r['passes']:
            print('no passes above the elevation limit')
    emit(a, r, human)
    return 0


SYNTH = ['cw', 'nfm', 'am', 'dmr', 'dmr-ms', 'dstar', 'rs41', 'pocsag', 'mpt1327', 'ax25', 'ook', 'fsk', 'ofdm', 'mix']


def make_synth(kind: str, fs: float, seconds: float, snr: float):
    from . import synth as S
    gen = {
        'cw': (lambda: S.cw(fs, seconds), 200), 'nfm': (lambda: S.nfm_voice(fs, seconds), 12e3),
        'am': (lambda: S.am_voice(fs, seconds), 6e3), 'dmr': (lambda: S.dmr(fs, seconds, 'DMR BS data'), 9e3),
        'dmr-ms': (lambda: S.dmr(fs, seconds, 'DMR MS voice'), 9e3), 'dstar': (lambda: S.dstar(fs, seconds), 6e3),
        'rs41': (lambda: S.rs41(fs, seconds), 9e3), 'pocsag': (lambda: S.pocsag(fs, seconds), 12e3),
        'mpt1327': (lambda: S.mpt1327(fs, seconds), 12e3), 'ax25': (lambda: S.ax25(fs, seconds), 12e3),
        'ook': (lambda: S.ook_manchester(fs, seconds, frames=max(2, int(seconds / 0.3))), 5e3),
        'fsk': (lambda: S.fsk_packets(fs, seconds), 60e3), 'ofdm': (lambda: S.ofdm(fs, seconds, 66.67e-6), fs * 0.6),
    }
    z, bw = gen[kind][0](), gen[kind][1]
    return S.add_noise(z, snr, fs, bw)


def cmd_synth(a):
    from . import iq, synth as S
    if a.kind == 'mix':
        fs = a.rate or 2e6
        nb = 50e3
        items = [(-600e3, make_synth('dmr', nb, a.seconds, 80), 1.0), (-200e3, make_synth('nfm', nb, a.seconds, 80), 1.0),
                 (250e3, make_synth('pocsag', nb, a.seconds, 80), 1.0), (550e3, make_synth('cw', nb, a.seconds, 80), 0.5)]
        from scipy import signal
        up = [(f, signal.resample_poly(z, int(fs / nb), 1).astype(np.complex64), amp) for f, z, amp in items]
        z = S.place(fs, a.seconds, up, noise_db=-30)
    else:
        fs = a.rate or 50e3
        z = make_synth(a.kind, fs, a.seconds, a.snr)
    out = a.out
    if out.endswith('.cs8'):
        S.to_cs8(z, out)
        iq.write_meta(out, fs, a.freq, 'cs8', hw='synthetic', synth=a.kind)
    else:
        iq.save_c64(out, z, fs, a.freq, synth=a.kind)
    r = {'schema': 'rfscout.synth/1', 'kind': a.kind, 'path': out, 'fs_hz': fs, 'seconds': a.seconds}
    emit(a, r, lambda r: print(f"wrote {r['path']} ({r['kind']}, {r['fs_hz']/1e3:g} ksps, {r['seconds']} s)"))
    return 0


EXPECT = {'cw': 'cw', 'nfm': 'nfm_voice', 'am': 'am_voice', 'dmr': 'dmr', 'dmr-ms': 'dmr', 'dstar': 'dstar',
          'rs41': 'rs41', 'pocsag': 'pocsag', 'mpt1327': 'mpt1327', 'ax25': 'ax25', 'ook': 'ook', 'fsk': 'fsk2',
          'ofdm': 'ofdm'}


def cmd_selftest(a):
    from . import scan, synth
    synth.RNG = np.random.default_rng(a.seed)
    rows = []
    ok = 0
    for kind, exp in EXPECT.items():
        fs = 250e3 if kind == 'fsk' else 2e6 if kind == 'ofdm' else 50e3
        z = make_synth(kind, fs, 4.0 if kind != 'ofdm' else 0.5, a.snr)
        t = time.time()
        c = scan.identify_channel(z, fs)['classification']
        good = c['label'] == exp
        ok += good
        rows.append({'signal': kind, 'expected': exp, 'got': c['label'], 'confidence': c['confidence'], 'pass': good,
                     'summary': c['summary'], 'seconds': round(time.time() - t, 2)})
    r = {'schema': 'rfscout.selftest/1', 'snr_db': a.snr, 'passed': ok, 'total': len(rows), 'results': rows}

    def human(r):
        for x in r['results']:
            print(f"  {'PASS' if x['pass'] else 'FAIL'}  {x['signal']:<8} -> {x['got']:<12} {x['confidence']:.2f}  {x['summary']}")
        print(f"{r['passed']}/{r['total']} passed at {r['snr_db']} dB SNR")
    emit(a, r, human)
    return 0 if ok == len(rows) else 1


# ----------------------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='rfscout', description='Scan the spectrum with a HackRF One or a USRP B2x0 (UHD) '
                                'and identify signals.')
    p.add_argument('--version', action='version', version=f'rfscout {__version__}')
    sub = p.add_subparsers(dest='cmd', required=True, metavar='COMMAND')

    def common(sp, out_json=True):
        sp.add_argument('--json', action='store_true', help='print JSON to stdout')
        if out_json:
            sp.add_argument('--out-json', metavar='PATH', help='also write the JSON result to a file')

    def device(sp):
        sp.add_argument('--device', help='receiver: hackrf (default, or $RFSCOUT_DEVICE) or uhd (USRP B200/B210 and clones)')
        sp.add_argument('--uhd-args', default='', help='UHD device args, e.g. serial=<serial> (default: first device)')

    def gains(sp):
        device(sp)
        sp.add_argument('--lna', type=int, default=32, help='HackRF LNA (IF) gain 0-40 dB, step 8 (default 32)')
        sp.add_argument('--vga', type=int, default=30, help='HackRF VGA (baseband) gain 0-62 dB, step 2 (default 30)')
        sp.add_argument('--amp', action='store_true', help='HackRF: enable the +14 dB RF amplifier (beware of overload)')
        sp.add_argument('--gain', type=float, help='UHD RX gain in dB (B210: 0-76, default 50)')
        sp.add_argument('--antenna', default='RX2', help='UHD RX antenna port (default RX2; B210 also TX/RX)')
        sp.add_argument('--ppm', type=float, default=0.0,
                        help='correct a known reference error in ppm (negative = receiver clock slow; see "calibrate")')
        sp.add_argument('--pps-cal', type=float, nargs='?', const=10.0, default=0.0, metavar='SECONDS',
                        help='UHD: first measure the reference error against the PPS input (GPS) for SECONDS '
                             '(default 10), then correct it')

    def filein(sp):
        sp.add_argument('file', help='IQ recording (.cs8 .cu8 .cs16 .cf32/.c64, or .sigmf-data)')
        sp.add_argument('--freq', type=freq, help='centre frequency (if no .sigmf-meta sidecar)')
        sp.add_argument('--rate', type=freq, help='sample rate (if no sidecar)')
        sp.add_argument('--format', choices=['cs8', 'cu8', 'cs16', 'cf32'], help='sample format (default: from extension)')

    s = sub.add_parser('doctor', help='check installation and receivers (HackRF, UHD)')
    device(s)
    common(s)
    s.set_defaults(fn=cmd_doctor)

    s = sub.add_parser('bands', help='what is this frequency allocated to (informational band plan)')
    s.add_argument('freq', type=freq)
    common(s)
    s.set_defaults(fn=cmd_bands)

    s = sub.add_parser('capture', help='record IQ (HackRF: cs8, UHD: cs16; + .sigmf-meta)')
    s.add_argument('--freq', type=freq, required=True)
    s.add_argument('--rate', type=freq, default=8e6)
    s.add_argument('--seconds', type=float, default=10)
    s.add_argument('--out', help='output path (.cs8 for HackRF, .cs16 for UHD)')
    gains(s)
    common(s)
    s.set_defaults(fn=cmd_capture)

    s = sub.add_parser('calibrate', help='live, UHD: measure the reference error (ppm) against a PPS input (GPS)')
    s.add_argument('--seconds', type=float, default=20, help='measurement time (default 20)')
    device(s)
    common(s)
    s.set_defaults(fn=cmd_calibrate)

    s = sub.add_parser('scan', help='detect, flag and identify all signals in a recording')
    filein(s)
    s.add_argument('--range', type=frange, help='only report signals in LO:HI')
    s.add_argument('--nfft', type=int, help='FFT size (default: ~1.5 kHz RBW)')
    s.add_argument('--skip', type=float, default=0.25, help='skip the first seconds (receiver settling, default 0.25)')
    s.add_argument('--max-seconds', type=float, help='analyse at most this much of the file for detection')
    s.add_argument('--identify-seconds', type=float, default=60, help='seconds per signal used for identification')
    s.add_argument('--max-identify', type=int, default=40, help='identify at most N strongest signals')
    s.add_argument('--no-identify', action='store_true', help='detection and artifact flags only (fast)')
    s.add_argument('--all', action='store_true', help='also identify signals flagged as likely artifacts')
    s.add_argument('--min-snr', type=float, default=0, help='drop detections below this SNR (dB)')
    s.add_argument('--no-weak-bursts', action='store_true', help='skip the search for weak short transmissions (faster)')
    s.add_argument('--png', help='write a spectrum + waterfall PNG (needs matplotlib)')
    common(s)
    s.set_defaults(fn=cmd_scan)

    s = sub.add_parser('identify', help='identify one signal (narrowband file, or --at in a wideband file)')
    filein(s)
    s.add_argument('--at', type=freq, help='signal frequency (wideband recordings)')
    s.add_argument('--width', type=freq, default=25e3, help='approximate signal width (default 25k)')
    s.add_argument('--skip', type=float, default=0.0)
    s.add_argument('--seconds', type=float, default=60, help='analyse at most this many seconds')
    common(s)
    s.set_defaults(fn=cmd_identify)

    s = sub.add_parser('survey', help='live: capture a frequency range in tiles and identify what is on the air')
    s.add_argument('--range', type=frange, required=True, help='LO:HI, e.g. 433M:435M')
    s.add_argument('--seconds', type=float, default=10, help='seconds per tile (default 10)')
    s.add_argument('--rate', type=freq, default=8e6)
    s.add_argument('--out', help='keep the recordings in this directory')
    s.add_argument('--keep', action='store_true', help='keep recordings (in a temp dir if --out is not given)')
    s.add_argument('--no-identify', action='store_true')
    gains(s)
    common(s)
    s.set_defaults(fn=cmd_survey)

    s = sub.add_parser('verify', help='live: is a signal real or a receiver artifact? (retune / gain tests)')
    s.add_argument('--at', type=freq, required=True)
    s.add_argument('--width', type=freq, default=25e3)
    s.add_argument('--seconds', type=float, default=3)
    s.add_argument('--rate', type=freq, default=2e6)
    s.add_argument('--gain-test', action='store_true', help='also step the LNA gain (intermodulation test)')
    s.add_argument('--keep', help='keep the recordings in this directory')
    gains(s)
    common(s)
    s.set_defaults(fn=cmd_verify)

    s = sub.add_parser('watch', help='live, unattended: record every signal that appears, identify each recording')
    s.add_argument('--freq', type=freq, required=True, help='centre frequency of the watched band')
    s.add_argument('--rate', type=freq, default=8e6)
    s.add_argument('--out', required=True, help='output directory')
    s.add_argument('--start', help='HH:MM local time to start (default now)')
    s.add_argument('--end', help='HH:MM local time to stop')
    s.add_argument('--seconds', type=float, help='duration (instead of --end)')
    s.add_argument('--thr', type=float, default=12, help='detection threshold over the floor, dB (default 12)')
    s.add_argument('--min-width', type=freq, default=4e3)
    s.add_argument('--max-width', type=freq, default=30e3)
    s.add_argument('--persist', type=int, default=3, help='seconds (of the last 5) a signal must be seen to open a channel')
    s.add_argument('--close-after', type=float, default=90, help='close a channel after this many quiet seconds')
    s.add_argument('--out-rate', type=freq, default=50e3, help='channel sample rate (default 50k)')
    s.add_argument('--force', type=int, action='append', help='always record this channel (kHz), e.g. for tests')
    s.add_argument('--no-identify', action='store_true')
    s.add_argument('--quiet', action='store_true', help='no event log on stderr')
    gains(s)
    common(s)
    s.set_defaults(fn=cmd_watch)

    s = sub.add_parser('sweep', help='long sweep logging (hackrf_sweep or UHD) and activity analysis')
    ss = s.add_subparsers(dest='sweep_cmd', required=True, metavar='SUBCOMMAND')
    t = ss.add_parser('log', help='live: log duty cycle over hours')
    t.add_argument('--range', type=frange, required=True)
    t.add_argument('--hours', type=float, required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--bin', type=freq, default=25e3, help='bin width (default 25k)')
    t.add_argument('--interval', type=float, default=10, help='seconds per stored row (default 10)')
    t.add_argument('--rate', type=freq, help='UHD: sample rate per tuning (default 30.72M; each tuning covers ~0.38x of it)')
    t.add_argument('--quiet', action='store_true')
    gains(t)
    common(t)
    t.set_defaults(fn=cmd_sweep_log)
    t = ss.add_parser('analyze', help='find emitters and their activity in a sweep log')
    t.add_argument('run', help='directory written by "sweep log"')
    t.add_argument('--bands', type=lambda s: [frange(x) for x in s.split(',')], help='LO:HI[,LO:HI...]')
    t.add_argument('--out', help='write emitters.json (and plots) here')
    t.add_argument('--plots', action='store_true', help='duty-cycle waterfall PNGs (needs matplotlib)')
    t.add_argument('--dmin', type=float, default=0.003, help='minimum mean duty for an emitter')
    t.add_argument('--top', type=int, default=60, help='rows to print')
    common(t)
    t.set_defaults(fn=cmd_sweep_analyze)

    s = sub.add_parser('passes', help='satellite passes from TLE files (offline)')
    s.add_argument('--tle', type=lambda s: s.split(','), required=True, help='TLE file(s), comma separated')
    s.add_argument('--sat', help='name filter, "NAME1|NAME2" (substring match)')
    s.add_argument('--lat', type=float, help='observer latitude (or $RFSCOUT_LAT)')
    s.add_argument('--lon', type=float, help='observer longitude (or $RFSCOUT_LON)')
    s.add_argument('--alt', type=float, default=0, help='observer altitude, m')
    s.add_argument('--hours', type=float, default=48)
    s.add_argument('--min-el', type=float, default=10)
    s.add_argument('--start', default='now', help='ISO time or "now"')
    s.add_argument('--freq', type=freq, help='downlink frequency: adds Doppler at AOS/LOS')
    common(s)
    s.set_defaults(fn=cmd_passes)

    s = sub.add_parser('synth', help='write a synthetic test recording')
    s.add_argument('kind', choices=SYNTH)
    s.add_argument('--out', required=True, help='.c64 (complex64) or .cs8')
    s.add_argument('--rate', type=freq, help='sample rate (default 50k; mix: 2M)')
    s.add_argument('--seconds', type=float, default=5)
    s.add_argument('--snr', type=float, default=20)
    s.add_argument('--freq', type=freq, default=433.92e6, help='nominal centre frequency for the metadata')
    common(s)
    s.set_defaults(fn=cmd_synth)

    s = sub.add_parser('selftest', help='classify synthetic signals and report pass/fail')
    s.add_argument('--snr', type=float, default=15)
    s.add_argument('--seed', type=int, default=1)
    common(s)
    s.set_defaults(fn=cmd_selftest)
    return p


def main(argv=None) -> int:
    from .hackrf import DeviceError
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a) or 0
    except DeviceError as e:
        err(f"receiver: {e}")
        return 3
    except (ValueError, FileNotFoundError) as e:
        err(f"error: {e}")
        return 1
    except KeyboardInterrupt:
        err('interrupted')
        return 130


if __name__ == '__main__':
    sys.exit(main())
