"""Ettus USRP (B200/B210 and compatible clones) access through the UHD C API, loaded with ctypes.

No compiled extension and no Python UHD bindings are needed: only the UHD library itself
(``uhd.dll`` / ``libuhd.so`` / ``libuhd.dylib``), as shipped by the Ettus installers and distro
packages. The library is found via $RFSCOUT_UHD_LIB (a file or a directory), the usual install
dirs, then the system library search path.

Same interface as ``hackrf``: ``info``, ``capture``, ``Stream``, ``sweep_lines``.

* Samples are received as sc16 (12-bit ADC values scaled to 16 bits by UHD). ``capture`` writes
  them unchanged (cs16 files); ``Stream`` yields complex64 in the same scale.
* One overall RX gain (B210: 0-76 dB) replaces the HackRF LNA/VGA/amp settings.
* ``sweep_lines`` emulates hackrf_sweep: the band is covered by retuning, keeping the DC offset
  residue out. Every bin is measured from an LO below it and from an LO above it, and the lower
  value is kept, which removes IQ images of strong signals (see ``sweep_plan``). Rows have the
  hackrf_sweep shape (low edge, bin width, dB values), so the sweep logger works unchanged.
* Frequency correction: ``ppm`` (known reference error) or ``pps_cal`` (measure it first from
  a 1 PPS signal on the PPS input, e.g. a GPS module, for that many seconds). The radio is then
  tuned to f / (1 + ppm*1e-6), so the actual LO lands on f. All synthesised frequencies of a
  B2x0 come from one reference, so one number corrects them all. ``calibrate`` only measures.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import queue
import sys
import threading
import time

import numpy as np

from .hackrf import DeviceError, keep_awake  # noqa: F401  (re-exported: same error type for all devices)

GAIN_RANGE = (0.0, 76.0)          # B200/B210; other devices are clipped by UHD itself
DEFAULT_GAIN = 50.0               # B210 front end: external noise dominates from ~30 dB up
DEFAULT_ANTENNA = 'RX2'
SWEEP_RATE = 30.72e6              # sweep_lines sample rate: master clock 61.44 MHz, decimation 2.
                                  # (40 Msps runs the FPGA at decimation 1 and showed tuning-dependent
                                  # wideband humps on a B210; 30.72 Msps was clean.)

WIN_DEFAULT_DIRS = [r'C:\Program Files\UHD\bin', r'C:\Program Files (x86)\UHD\bin',
                    r'C:\Program Files\PothosSDR\bin']
POSIX_DEFAULT_DIRS = ['/usr/local/lib', '/usr/lib', '/usr/lib/x86_64-linux-gnu', '/usr/lib/aarch64-linux-gnu',
                      '/opt/homebrew/lib', '/opt/local/lib']

# Time sources that may carry the PPS. A B2x0 has it on 'external' (the PPS connector); some FPGA images
# for B210 clones put the on-board GPS module's PPS on 'gpsdo' only, others merge both into either.
PPS_SOURCES = ('external', 'gpsdo')
PPS_FIND_S = 3.5                  # wait this long for two regular edges on each source

# 16-bit samples above this rate need the largest USB frame: with UHD's default (8176 bytes) Windows
# lost most of a 25-30 Msps stream, with 16360 none up to 35 Msps. Only for sc16: sc8 would also need
# spp=4090 in the stream arguments (UHD's 4092 overflows the B210's packet FIFO at full rate).
# 512 frames: at 61.44 Msps with RAW_IO 256 still gave one 9 ms gap in 45 s, 512 none in 40 s.
BIG_FRAME_ABOVE = 20e6
BIG_FRAME_ARGS = {'recv_frame_size': '16360', 'num_recv_frames': '512'}

# Windows without WinUSB's RAW_IO mode does about 20000 USB reads per second, one at a time, and a packet
# that fills the 16360-byte frame costs two: sc16 stops at ~35 Msps. 3834 samples (15352 bytes) end within
# the frame's first 15360 bytes and cost one, which is enough for 61.44 Msps.
# A UHD that enables the mode (github.com/EttusResearch/uhd/pull/961, libusb 1.0.30) imports this name.
NO_RAW_IO_MAX = 35e6
ONE_READ_ARGS = 'spp=3834'
RAW_IO_SYMBOL = b'libusb_endpoint_set_raw_io'

_STREAM_START, _STREAM_STOP, _STREAM_NUM_DONE = 97, 111, 100
_POLICY_AUTO = 65
_MD_ERRORS = {0x0: 'none', 0x1: 'timeout', 0x2: 'late_command', 0x4: 'broken_chain', 0x8: 'overflow',
              0xC: 'alignment', 0xF: 'bad_packet'}


class _StreamArgs(ctypes.Structure):
    _fields_ = [('cpu_format', ctypes.c_char_p), ('otw_format', ctypes.c_char_p), ('args', ctypes.c_char_p),
                ('channel_list', ctypes.POINTER(ctypes.c_size_t)), ('n_channels', ctypes.c_int)]


class _StreamCmd(ctypes.Structure):
    _fields_ = [('stream_mode', ctypes.c_int), ('num_samps', ctypes.c_size_t), ('stream_now', ctypes.c_bool),
                ('time_spec_full_secs', ctypes.c_int64), ('time_spec_frac_secs', ctypes.c_double)]


class _TuneRequest(ctypes.Structure):
    _fields_ = [('target_freq', ctypes.c_double), ('rf_freq_policy', ctypes.c_int), ('rf_freq', ctypes.c_double),
                ('dsp_freq_policy', ctypes.c_int), ('dsp_freq', ctypes.c_double), ('args', ctypes.c_char_p)]


class _TuneResult(ctypes.Structure):
    _fields_ = [('clipped_rf_freq', ctypes.c_double), ('target_rf_freq', ctypes.c_double),
                ('actual_rf_freq', ctypes.c_double), ('target_dsp_freq', ctypes.c_double),
                ('actual_dsp_freq', ctypes.c_double)]


_lib = None
_lib_path = None


def _candidates() -> list[str]:
    names = {'win32': ['uhd.dll'], 'darwin': ['libuhd.dylib']}.get(sys.platform, ['libuhd.so', 'libuhd.so.4'])
    out = []
    env = os.environ.get('RFSCOUT_UHD_LIB')
    if env:
        out += [env] if os.path.isfile(env) else [os.path.join(env, n) for n in names]
    dirs = WIN_DEFAULT_DIRS if sys.platform == 'win32' else POSIX_DEFAULT_DIRS
    out += [os.path.join(d, n) for d in dirs for n in names]
    found = ctypes.util.find_library('uhd')
    if found:
        out.append(found)
    return out


def load(required: bool = True):
    """Load the UHD library once; returns the ctypes handle (or None if not found and not required)."""
    global _lib, _lib_path
    if _lib is not None:
        return _lib
    errors = []
    for c in _candidates():
        if os.path.isabs(c) and not os.path.isfile(c):
            continue
        try:
            if sys.platform == 'win32' and os.path.isabs(c):
                os.add_dll_directory(os.path.dirname(c))      # libusb and friends live next to uhd.dll
            lib = ctypes.CDLL(c)
        except OSError as e:
            errors.append(f"{c}: {e}")
            continue
        _declare(lib)
        _lib, _lib_path = lib, c
        return lib
    if required:
        raise DeviceError('UHD library not found; install UHD or set RFSCOUT_UHD_LIB'
                          + (f" ({'; '.join(errors)})" if errors else ''))
    return None


def raw_io(path: str | None = None) -> bool | None:
    """Does the UHD library read USB with WinUSB RAW_IO? None: does not apply (not Windows) or unknown."""
    path = path or _lib_path
    if sys.platform != 'win32' or not path:
        return None
    if os.environ.get('UHD_USB_RAW_IO') == '0':
        return False
    try:
        with open(path, 'rb') as f:
            return RAW_IO_SYMBOL in f.read()
    except OSError:
        return None


def _declare(L) -> None:
    vp, sz, cp, d, i = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_double, ctypes.c_int
    P = ctypes.POINTER
    sig = {
        'uhd_get_last_error': [cp, sz],
        'uhd_string_vector_make': [P(vp)], 'uhd_string_vector_free': [P(vp)],
        'uhd_string_vector_size': [vp, P(sz)], 'uhd_string_vector_at': [vp, sz, cp, sz],
        'uhd_usrp_find': [cp, P(vp)],
        'uhd_usrp_make': [P(vp), cp], 'uhd_usrp_free': [P(vp)], 'uhd_usrp_last_error': [vp, cp, sz],
        'uhd_usrp_get_mboard_name': [vp, sz, cp, sz],
        'uhd_usrp_set_rx_rate': [vp, d, sz], 'uhd_usrp_get_rx_rate': [vp, sz, P(d)],
        'uhd_usrp_set_rx_freq': [vp, P(_TuneRequest), sz, P(_TuneResult)], 'uhd_usrp_get_rx_freq': [vp, sz, P(d)],
        'uhd_usrp_set_rx_gain': [vp, d, sz, cp], 'uhd_usrp_get_rx_gain': [vp, sz, cp, P(d)],
        'uhd_usrp_set_rx_agc': [vp, ctypes.c_bool, sz],
        'uhd_usrp_set_rx_antenna': [vp, cp, sz],
        'uhd_usrp_set_rx_bandwidth': [vp, d, sz], 'uhd_usrp_get_rx_bandwidth': [vp, sz, P(d)],
        'uhd_usrp_set_rx_dc_offset_enabled': [vp, ctypes.c_bool, sz],
        'uhd_usrp_get_rx_stream': [vp, P(_StreamArgs), vp],
        'uhd_rx_streamer_make': [P(vp)], 'uhd_rx_streamer_free': [P(vp)],
        'uhd_rx_streamer_max_num_samps': [vp, P(sz)],
        'uhd_rx_streamer_issue_stream_cmd': [vp, P(_StreamCmd)],
        'uhd_rx_streamer_recv': [vp, P(vp), sz, P(vp), d, ctypes.c_bool, P(sz)],
        'uhd_rx_streamer_last_error': [vp, cp, sz],
        'uhd_rx_metadata_make': [P(vp)], 'uhd_rx_metadata_free': [P(vp)],
        'uhd_rx_metadata_error_code': [vp, P(i)],
        'uhd_usrp_set_time_source': [vp, cp, sz],
        'uhd_usrp_get_time_last_pps': [vp, sz, P(ctypes.c_int64), P(d)],
    }
    for name, args in sig.items():
        fn = getattr(L, name)
        fn.argtypes = args
        fn.restype = ctypes.c_int


def _check(code: int, what: str, last=None) -> None:
    if code:
        buf = ctypes.create_string_buffer(1024)
        try:
            (last or (lambda b, n: _lib.uhd_get_last_error(b, n)))(buf, 1024)
        except Exception:
            pass
        raise DeviceError(f"UHD {what} failed (error {code}): {buf.value.decode(errors='replace').strip()}")


def find(args: str = '') -> list[dict]:
    """Devices UHD can see (``uhd_find_devices``), as dicts of their address keys."""
    L = load()
    sv = ctypes.c_void_p()
    _check(L.uhd_string_vector_make(ctypes.byref(sv)), 'string_vector_make')
    try:
        _check(L.uhd_usrp_find(args.encode(), ctypes.byref(sv)), 'find')
        n = ctypes.c_size_t()
        L.uhd_string_vector_size(sv, ctypes.byref(n))
        out = []
        buf = ctypes.create_string_buffer(1024)
        for k in range(n.value):
            L.uhd_string_vector_at(sv, k, buf, 1024)
            out.append(dict(kv.split('=', 1) for kv in buf.value.decode().split(',') if '=' in kv))
        return out
    finally:
        L.uhd_string_vector_free(ctypes.byref(sv))


def info(args: str = '') -> dict:
    """Library path, version and the devices found (no device is opened)."""
    out = {'tools': {}, 'devices': []}
    try:
        load()
    except DeviceError as e:
        out['tools']['uhd'] = None
        out['error'] = str(e)
        return out
    out['tools']['uhd'] = _lib_path
    out['raw_io'] = raw_io()
    try:
        for d in find(args):
            out['devices'].append({'serial': d.get('serial'), 'product': d.get('product'), 'name': d.get('name'),
                                   'type': d.get('type')})
    except DeviceError as e:
        out['error'] = str(e)
    return out


def ppm_from_pps(edges: list[float]) -> dict:
    """Reference error from PPS edge times read off the device clock (seconds, in order).

    Consecutive distinct readings are normally 1 s apart in true time; an interval near 2 s means a
    missed poll. The longest run of consistent intervals is fitted (device time vs edge number):
    the slope is 1 + error. Negative ppm = the device clock runs slow, its LO sits below the
    requested frequency and signals appear higher by f*|ppm|.
    """
    t = np.asarray(edges, float)
    if len(t) < 2:
        raise DeviceError('no PPS edges seen (nothing on the PPS input, or the GPS has no fix yet)')
    d = np.diff(t)
    k = np.round(d)
    ok = (k >= 1) & (np.abs(d - k) < 1e-3)
    runs, cur = [], [0]
    for j in range(len(d)):
        if ok[j]:
            cur.append(j + 1)
        else:
            runs.append(cur)
            cur = [j + 1]
    runs.append(cur)
    best = max(runs, key=len)
    if len(best) < 4:
        raise DeviceError(f'PPS edges are not 1 s apart ({len(t)} edges, intervals {np.round(d, 4).tolist()[:6]})')
    n = np.concatenate([[0.0], np.cumsum(k[best[0]:best[-1]])])
    tt = t[best]
    A = np.c_[n, np.ones_like(n)]
    coef, *_ = np.linalg.lstsq(A, tt, rcond=None)
    resid = tt - A @ coef
    rms = float(np.sqrt(np.mean(resid ** 2)))
    # error of the slope; at least 10 ns of timing noise (clock-tick quantisation can give rms 0)
    err = max(rms, 10e-9) / np.sqrt(max(float(np.sum((n - n.mean()) ** 2)), 1e-12))
    return {'ppm': round(float((coef[0] - 1) * 1e6), 4), 'ppm_err': round(float(err * 1e6), 4),
            'edges': len(best), 'span_s': round(float(n[-1]), 1), 'jitter_ns': round(rms * 1e9, 1),
            'rejected': int(len(t) - len(best))}


class Usrp:
    """One opened USRP, RX channel 0. Use as a context manager."""

    def __init__(self, args: str = '', antenna: str = DEFAULT_ANTENNA):
        self.L = load()
        self.args = args
        self.h = ctypes.c_void_p()
        _check(self.L.uhd_usrp_make(ctypes.byref(self.h), args.encode()), f"opening the device ({args or 'first found'})")
        self.rx = ctypes.c_void_p()
        self.md = ctypes.c_void_p()
        _check(self.L.uhd_rx_streamer_make(ctypes.byref(self.rx)), 'rx_streamer_make')
        _check(self.L.uhd_rx_metadata_make(ctypes.byref(self.md)), 'rx_metadata_make')
        self.streaming = False
        self.stream_ready = False
        self.ppm = 0.0                       # reference error corrected at tuning
        if antenna:
            self._u(self.L.uhd_usrp_set_rx_antenna(self.h, antenna.encode(), 0), f'set antenna {antenna}')

    def _u(self, code, what):
        _check(code, what, lambda b, n: self.L.uhd_usrp_last_error(self.h, b, n))

    def _r(self, code, what):
        _check(code, what, lambda b, n: self.L.uhd_rx_streamer_last_error(self.rx, b, n))

    def name(self) -> str:
        buf = ctypes.create_string_buffer(256)
        self.L.uhd_usrp_get_mboard_name(self.h, 0, buf, 256)
        return buf.value.decode()

    def set_rate(self, fs: float) -> float:
        self._u(self.L.uhd_usrp_set_rx_rate(self.h, float(fs), 0), 'set rate')
        got = ctypes.c_double()
        self.L.uhd_usrp_get_rx_rate(self.h, 0, ctypes.byref(got))
        return got.value

    def set_bandwidth(self, bw: float) -> None:
        self._u(self.L.uhd_usrp_set_rx_bandwidth(self.h, float(bw), 0), 'set bandwidth')

    def set_gain(self, gain: float) -> float:
        self.L.uhd_usrp_set_rx_agc(self.h, False, 0)
        self._u(self.L.uhd_usrp_set_rx_gain(self.h, float(gain), 0, b''), 'set gain')
        got = ctypes.c_double()
        self.L.uhd_usrp_get_rx_gain(self.h, 0, b'', ctypes.byref(got))
        return got.value

    def measure_pps(self, seconds: float = 10.0, poll: float = 0.05) -> dict:
        """Measure the reference error against the 1 PPS input for ``seconds``. The PPS is looked for
        on each of PPS_SOURCES; the time source is restored to internal afterwards."""
        try:
            src = self.find_pps(poll)
            edges = self._pps_edges(1.2 + seconds, poll)
        finally:
            self.L.uhd_usrp_set_time_source(self.h, b'internal', 0)
        r = ppm_from_pps(edges)
        r['source'] = 'pps'
        r['time_source'] = src
        return r

    def _pps_edges(self, seconds: float, poll: float, enough=None) -> list[float]:
        """Device times (s, from an arbitrary whole second) of the PPS edges in the next ``seconds``;
        returns early once ``enough(edges)``."""
        fs, fr = ctypes.c_int64(), ctypes.c_double()
        edges, last, base = [], None, 0
        t_end = time.time() + seconds
        while time.time() < t_end:
            self.L.uhd_usrp_get_time_last_pps(self.h, 0, ctypes.byref(fs), ctypes.byref(fr))
            v = (fs.value, fr.value)
            if last is None:
                base = v[0]                               # latched earlier: not an edge of this source
            elif v != last:
                # relative to base: a double holding GPS time (1.8e9 s) resolves only 240 ns
                edges.append((v[0] - base) + v[1])
                if enough and enough(edges):
                    break
            last = v
            time.sleep(poll)
        return edges

    def find_pps(self, poll: float = 0.05) -> str:
        """Select the first time source with regular 1 s edges and return its name."""
        def regular(e):
            return len(e) > 1 and abs(e[-1] - e[-2] - 1) < 1e-3
        for src in PPS_SOURCES:
            if self.L.uhd_usrp_set_time_source(self.h, src.encode(), 0):
                continue                                  # this device does not have it
            if regular(self._pps_edges(PPS_FIND_S, poll, regular)):
                return src
        raise DeviceError(f"no PPS edges seen on time source {' or '.join(PPS_SOURCES)} (nothing on the PPS "
                          "input, or the GPS has no fix yet)")

    def tune(self, f: float) -> float:
        """Tune RX to ``f`` (RF LO plus DSP correction, so the centre is exact; the reference error
        ``self.ppm`` is compensated). Returns the actual RF LO in device units."""
        f = float(f) / (1 + self.ppm * 1e-6)
        req = _TuneRequest(float(f), _POLICY_AUTO, 0.0, _POLICY_AUTO, 0.0, b'')
        res = _TuneResult()
        self._u(self.L.uhd_usrp_set_rx_freq(self.h, ctypes.byref(req), 0, ctypes.byref(res)), f'tune {f/1e6:.4f} MHz')
        return res.actual_rf_freq

    def setup_stream(self, otw: str = 'sc16') -> int:
        """Set the receive stream up once; returns the samples per packet."""
        if not self.stream_ready:
            ch = (ctypes.c_size_t * 1)(0)
            sa = _StreamArgs(b'sc16', otw.encode(), stream_args(self.args).encode(), ch, 1)
            self._u(self.L.uhd_usrp_get_rx_stream(self.h, ctypes.byref(sa), self.rx), 'get_rx_stream')
            self.stream_ready = True
        n = ctypes.c_size_t()
        self.L.uhd_rx_streamer_max_num_samps(self.rx, ctypes.byref(n))
        return n.value

    def command(self, mode: int, n: int = 0) -> None:
        cmd = _StreamCmd(mode, int(n), True, 0, 0.0)
        self._r(self.L.uhd_rx_streamer_issue_stream_cmd(self.rx, ctypes.byref(cmd)), 'stream command')

    def start(self) -> None:
        self.setup_stream()
        self.command(_STREAM_START)
        self.streaming = True

    def stop(self) -> None:
        if self.streaming:
            self.command(_STREAM_STOP)
            self.streaming = False
            buf = np.empty(2 * 65536, np.int16)            # drain what is still in flight
            while self.recv(buf, timeout=0.1)[0]:
                pass

    def recv(self, buf: np.ndarray, timeout: float = 1.0, one_packet: bool = False) -> tuple[int, str]:
        """Receive into an int16 array (interleaved I/Q). Returns (samples, metadata error name)."""
        ptr = ctypes.c_void_p(buf.ctypes.data)
        got = ctypes.c_size_t()
        self._r(self.L.uhd_rx_streamer_recv(self.rx, ctypes.byref(ptr), len(buf) // 2, ctypes.byref(self.md),
                                             float(timeout), bool(one_packet), ctypes.byref(got)), 'recv')
        code = ctypes.c_int()
        self.L.uhd_rx_metadata_error_code(self.md, ctypes.byref(code))
        return got.value, _MD_ERRORS.get(code.value, hex(code.value))

    def read(self, n: int, timeout: float = 1.0) -> tuple[np.ndarray, int]:
        """Burst of exactly ``n`` samples (num_samps_and_done). Returns (int16 I/Q array, overflows)."""
        self.setup_stream()
        buf = np.empty(2 * n, np.int16)
        self.command(_STREAM_NUM_DONE, n)
        got, ovf = 0, 0
        while got < n:
            k, e = self.recv(buf[2 * got:], timeout)
            got += k
            if e == 'overflow':
                ovf += 1
            elif e not in ('none',) and k == 0:
                raise DeviceError(f"UHD receive error: {e} after {got}/{n} samples")
        return buf, ovf

    def close(self) -> None:
        try:
            self.stop()
        except DeviceError:
            pass
        for fn, h in (('uhd_rx_metadata_free', self.md), ('uhd_rx_streamer_free', self.rx), ('uhd_usrp_free', self.h)):
            if h and h.value:
                getattr(self.L, fn)(ctypes.byref(h))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def master_clock(fs: float, max_mcr: float = 61.44e6) -> float:
    """AD9361 master clock for a sample rate: fs times the largest power of two that fits, so the
    FPGA decimation is even (halfband filters on, no CIC rolloff) and the clock stays legal."""
    k = int(np.floor(np.log2(max_mcr / fs))) if fs < max_mcr else 0
    return fs * 2 ** max(k, 0)


def usb_args(args: str, fs: float) -> str:
    """Add the USB buffer settings an sc16 stream at ``fs`` needs, unless ``args`` sets them."""
    if fs <= BIG_FRAME_ABOVE:
        return args
    return ','.join([x for x in (args,) if x] + [f'{k}={v}' for k, v in BIG_FRAME_ARGS.items() if k not in args])


def stream_args(args: str) -> str:
    """Stream arguments for an sc16 stream from a device opened with ``args``."""
    return ONE_READ_ARGS if 'recv_frame_size=16360' in args and raw_io() is False else ''


def open_rx(fc: float, fs: float, gain: float, args: str = '', antenna: str = DEFAULT_ANTENNA,
            bw: float | None = None, ppm: float = 0.0, pps_cal: float = 0.0, cal: dict | None = None) -> Usrp:
    """Open, configure and tune. ``cal`` (a dict) receives the correction actually used."""
    if 'master_clock_rate' not in args:
        args = ','.join(x for x in (args, f'master_clock_rate={master_clock(fs):.0f}') if x)
    args = usb_args(args, fs)
    u = Usrp(args, antenna)
    if fs > NO_RAW_IO_MAX and raw_io() is False and not stream_args(args):
        print(f"warning: {fs/1e6:g} Msps will lose samples: with this recv_frame_size a UHD library "
              f"without RAW_IO is good to about {NO_RAW_IO_MAX/1e6:g} Msps on Windows (see README)", file=sys.stderr)
    try:
        if pps_cal:
            r = u.measure_pps(pps_cal)
        else:
            r = {'ppm': float(ppm), 'source': 'manual'} if ppm else {'ppm': 0.0, 'source': 'none'}
        u.ppm = r['ppm']
        u.cal = r
        if cal is not None:
            cal.clear()
            cal.update(r)
        u.actual_fs = u.set_rate(fs)
        if abs(u.actual_fs - fs) > 1:
            raise DeviceError(f"sample rate {fs/1e6:g} Msps not available (device gives {u.actual_fs/1e6:g} Msps)")
        u.set_bandwidth(bw or fs * 0.8)
        u.actual_gain = u.set_gain(gain)
        u.tune(fc)
        time.sleep(0.05)                       # LO and DC-offset tracking settle
    except Exception:
        u.close()
        raise
    return u


def capture(path: str, fc: float, fs: float, seconds: float, gain: float = DEFAULT_GAIN, args: str = '',
            antenna: str = DEFAULT_ANTENNA, bw: float | None = None, settle_s: float = 0.1, ppm: float = 0.0,
            pps_cal: float = 0.0, cal: dict | None = None) -> dict:
    """Record ``seconds`` of cs16 IQ to ``path``. Overflows (lost samples) are counted, not fatal."""
    n = int(seconds * fs)
    with open_rx(fc, fs, gain, args, antenna, bw, ppm, pps_cal, cal) as u:
        spp = max(u.setup_stream(), 1)
        buf = np.empty(2 * spp * 64, np.int16)
        drop = int(settle_s * fs)
        got, ovf = 0, 0
        u.start()
        t0 = time.time()
        with open(path, 'wb') as fh:
            while got < n:
                k, e = u.recv(buf, timeout=1.0)
                if e == 'overflow':
                    ovf += 1
                elif e != 'none' and k == 0:
                    raise DeviceError(f"UHD receive error: {e} after {got}/{n} samples")
                if drop:
                    skip = min(drop, k)
                    drop -= skip
                    if skip == k:
                        t0 = time.time()
                        continue
                    data = buf[2 * skip:2 * k]
                else:
                    data = buf[:2 * k]
                take = min(len(data) // 2, n - got)
                fh.write(data[:2 * take].tobytes())
                got += take
        u.stop()
        name = u.name()
        g = u.actual_gain
        corr = u.cal
    return {'path': path, 'fc': fc, 'fs': fs, 'samples': got, 'start_unix': t0, 'gain': g, 'overflows': ovf,
            'device_name': name, 'correction': corr}


class Stream:
    """Continuous complex64 stream (sc16 scale) in fixed-size chunks; same use as ``hackrf.Stream``.

    A receiver thread pulls packets so numpy work in the consumer does not cause overflows.
    Overflows are logged as events and listed in ``gaps``; the stream continues.
    """

    def __init__(self, fc: float, fs: float, chunk: int, seconds: float | None = None, gain: float = DEFAULT_GAIN,
                 args: str = '', antenna: str = DEFAULT_ANTENNA, bw: float | None = None, log=None,
                 ppm: float = 0.0, pps_cal: float = 0.0, cal: dict | None = None):
        self.fc, self.fs, self.chunk, self.seconds = fc, fs, chunk, seconds
        self.ppm, self.pps_cal, self.cal = ppm, pps_cal, cal if cal is not None else {}
        self.gain, self.args, self.antenna, self.bw = gain, args, antenna, bw
        self.log = log or (lambda **k: None)
        self.gaps: list[float] = []
        self.qmax = 0.0
        self._stop = threading.Event()
        self._thread = None
        self._err = None

    def _rx(self, u: Usrp, q: queue.Queue, pend: list):
        spp = max(u.setup_stream(), 1)
        try:
            u.start()
            while not self._stop.is_set():
                buf = np.empty(2 * spp * 32, np.int16)
                k, e = u.recv(buf, timeout=1.0)
                if e == 'overflow':
                    self.gaps.append(time.time())
                    q.put(('ovf', None))
                elif e != 'none' and k == 0:
                    raise DeviceError(f"UHD receive error: {e}")
                if k:
                    pend[0] += k
                    q.put(('data', buf[:2 * k]))
        except Exception as ex:                 # surfaced in the consumer
            self._err = ex
        finally:
            try:
                u.stop()
            except Exception:
                pass
            q.put(('end', None))

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(5)

    def __iter__(self):
        need = None if self.seconds is None else int(self.seconds * self.fs)
        u = open_rx(self.fc, self.fs, self.gain, self.args, self.antenna, self.bw, self.ppm, self.pps_cal, self.cal)
        if u.cal.get('source') != 'none':
            self.log(ev='calibration', **u.cal)
        q: queue.Queue = queue.Queue()
        pend = [0]
        self._thread = threading.Thread(target=self._rx, args=(u, q, pend), daemon=True)
        self._thread.start()
        delivered = 0
        parts: list = []
        have = 0
        try:
            while need is None or delivered < need:
                kind, data = q.get()
                if kind == 'end':
                    if self._err:
                        raise self._err
                    return
                if kind == 'ovf':
                    self.log(ev='overflow', samples=delivered)
                    continue
                pend[0] -= len(data) // 2
                self.qmax = max(self.qmax, pend[0] / self.fs)
                parts.append(data)
                have += len(data) // 2
                while have >= self.chunk:
                    allb = np.concatenate(parts) if len(parts) > 1 else parts[0]
                    x = allb[:2 * self.chunk].astype(np.float32).view(np.complex64)
                    rest = allb[2 * self.chunk:]
                    parts = [rest] if len(rest) else []
                    have -= self.chunk
                    yield delivered, x
                    delivered += self.chunk
                    if need is not None and delivered >= need:
                        return
        finally:
            self.stop()
            u.close()


def sweep_plan(f_lo: float, f_hi: float, bin_hz: float, fs: float = SWEEP_RATE, dc_guard: float = 0.5e6,
               edge: float = 0.40, sides: int = 2) -> dict:
    """Tunings that cover [f_lo, f_hi], each output bin seen from ``sides`` sides of an LO.

    Output bin b (0 .. n-1) is centred at f_lo + (b + 0.5)*df. Each LO sits on a bin centre, given as
    its bin index in ``bins`` (may be negative or >= n) and as a frequency in ``los``. A tuning
    uses FFT bins j0 .. j0+m-1 away from the LO, i.e. dc_guard .. edge*fs: on the upper side only
    (``sides=1``), or on both sides (``sides=2``). With LOs m bins apart, every output bin then has
    exactly one LO below it and, for ``sides=2``, exactly one LO above it. The two measurements
    have their IQ images on opposite sides (2*LO - f), so the smaller of the two is free of the
    image of a strong signal unless both image frequencies are occupied.
    """
    if sides not in (1, 2):
        raise ValueError('sides must be 1 or 2')
    nfft = int(round(fs / bin_hz))
    df = fs / nfft
    j0 = int(np.ceil(dc_guard / df))
    m = int(np.floor(edge * fs / df)) - j0
    if m < 8:
        raise ValueError('bin width too large for the sweep sample rate')
    n = max(1, int(np.ceil((f_hi - f_lo) / df - 1e-9)))
    if sides == 1:
        bins = list(range(-j0, n - j0, m))
    else:
        bins = None
        for first in range(-j0 - m + 1, -j0 + 1):       # bin 0 must lie on the upper side of the first LO
            k = int(np.ceil((n - 1 + j0 - first) / m))  # ... and bin n-1 on the lower side of the last
            if bins is None or k + 1 < len(bins):
                bins = [first + i * m for i in range(k + 1)]
    los = [f_lo + (L + 0.5) * df for L in bins]
    return {'fs': fs, 'nfft': nfft, 'df': df, 'j0': j0, 'm': m, 'n': n, 'sides': sides,
            'bins': bins, 'los': los}


def sweep_lines(f_lo_mhz: float, f_hi_mhz: float, bin_hz: float = 100e3, gain: float = DEFAULT_GAIN, args: str = '',
                antenna: str = DEFAULT_ANTENNA, fs: float = SWEEP_RATE, one_shot: bool = False, navg: int = 4,
                ppm: float = 0.0, pps_cal: float = 0.0, cal: dict | None = None, sides: int = 2):
    """Yield (hz_low, bin_width, values_dB) rows like hackrf_sweep, sweep after sweep.

    Each measurement is the average of ``navg`` consecutive FFTs (default 4, i.e. 0.64 ms with
    6.25 kHz bins). A single FFT of noise exceeds its mean by 8 dB in ~0.2 % of the
    bins; averaging four makes that ~1e-7, so the duty counts of the sweep logger reflect signals,
    not noise statistics, while bursts of a millisecond or more still register.

    With ``sides=2`` (default) every bin is measured from an LO below it and from an LO above it,
    one or two tunings (a few ms) apart, and the lower value is reported: this removes the IQ
    images of strong signals (B210 image rejection is only ~40-50 dB, so e.g. FM broadcast
    otherwise reappears mirrored above 108 MHz) and spurs fixed to a baseband offset. The rows of
    a sweep are therefore yielded together once the sweep is complete, ``m`` bins per row.
    ``sides=1`` uses the upper side only and yields each row as soon as it is measured.
    """
    plan = sweep_plan(f_lo_mhz * 1e6, f_hi_mhz * 1e6, bin_hz, fs, sides=sides)
    nfft, j0, m, df, n = plan['nfft'], plan['j0'], plan['m'], plan['df'], plan['n']
    f0 = f_lo_mhz * 1e6
    jj = np.arange(j0, j0 + m)
    win = np.hanning(nfft).astype(np.float32)
    norm = 10 * np.log10(float(np.sum(win) ** 2) * 32768.0 ** 2)
    settle = max(nfft, int(fs * 200e-6))           # discard after each retune
    single = len(plan['los']) == 1
    u = open_rx(plan['los'][0], fs, gain, args, antenna, fs * 0.9, ppm, pps_cal, cal)

    def db(pw):
        return 10 * np.log10(pw + 1e-20) - norm

    try:
        u.setup_stream()
        while True:
            acc = np.full((sides, n), np.inf, dtype=np.float64)
            for L, lo in zip(plan['bins'], plan['los']):
                if not single:
                    u.tune(lo)
                raw, _ = u.read((settle if not single else 0) + navg * nfft)
                x = raw[-2 * navg * nfft:].astype(np.float32).view(np.complex64).reshape(navg, nfft)
                pw = (np.abs(np.fft.fft(x * win, axis=1)) ** 2).mean(0)
                b = L + jj                                       # upper side of this LO
                ok = (b >= 0) & (b < n)
                if sides == 1:
                    if ok.any():
                        yield f0 + b[ok][0] * df, df, db(pw[jj[ok]])
                    continue
                acc[0, b[ok]] = pw[jj[ok]]
                b = L - jj                                       # lower side: FFT bins -j
                ok = (b >= 0) & (b < n)
                acc[1, b[ok]] = pw[nfft - jj[ok]]
            if sides == 2:
                p = db(acc.min(0))
                for s in range(0, n, m):
                    yield f0 + s * df, df, p[s:s + m]
            if one_shot:
                return
    finally:
        u.close()


def calibrate(args: str = '', seconds: float = 20.0) -> dict:
    """Open the device and measure its reference error against the PPS input (nothing is tuned)."""
    if 'master_clock_rate' not in args:
        args = ','.join(x for x in (args, 'master_clock_rate=32000000') if x)
    with Usrp(args, '') as u:
        r = u.measure_pps(seconds)
        r['device_name'] = u.name()
    return r
