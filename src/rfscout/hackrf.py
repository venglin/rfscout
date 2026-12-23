"""HackRF One access through the stock command-line tools (hackrf_info, hackrf_transfer, hackrf_sweep).

Using the CLI tools instead of libhackrf bindings keeps the dependency list at numpy + scipy and
works with any packaged build (PothosSDR on Windows, distro packages on Linux, Homebrew on macOS).

Lessons built in:
* On Windows some hackrf_transfer builds write samples to stdout in *text* mode, so every 0x0A
  byte arrives as 0x0D 0x0A. Replacing CRLF by LF is an exact inverse (every LF got a CR
  prepended). ``Stream`` detects the mode from the data itself and only repairs when needed.
* The stdout pipe must be drained by a dedicated thread, otherwise the device drops samples
  while numpy work runs.
* hackrf_transfer occasionally exits early (USB hiccup); long runs restart it and log the gap.
* Long unattended runs must keep Windows and macOS from idle-sleeping (``keep_awake``).
"""
from __future__ import annotations

import os
import queue
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

WIN_DEFAULT_DIRS = [r'C:\Program Files\PothosSDR\bin', r'C:\Program Files (x86)\PothosSDR\bin']
LNA_STEPS = range(0, 41, 8)
VGA_STEPS = range(0, 63, 2)


class DeviceError(RuntimeError):
    pass


def find_tool(name: str) -> str:
    """Locate a HackRF tool: $RFSCOUT_HACKRF_BIN, then PATH, then the usual Windows install dirs."""
    exe = name + ('.exe' if sys.platform == 'win32' else '')
    env = os.environ.get('RFSCOUT_HACKRF_BIN')
    cands = [os.path.join(env, exe)] if env else []
    w = shutil.which(name)
    if w:
        cands.append(w)
    if sys.platform == 'win32':
        cands += [os.path.join(d, exe) for d in WIN_DEFAULT_DIRS]
    for c in cands:
        if c and os.path.isfile(c):
            return c
    raise DeviceError(f"{name} not found; install the HackRF tools or set RFSCOUT_HACKRF_BIN")


def info() -> dict:
    """Run hackrf_info; return tool paths, serials and firmware versions."""
    out = {'tools': {}, 'devices': []}
    for t in ('hackrf_info', 'hackrf_transfer', 'hackrf_sweep'):
        try:
            out['tools'][t] = find_tool(t)
        except DeviceError:
            out['tools'][t] = None
    if not out['tools']['hackrf_info']:
        return out
    try:
        r = subprocess.run([out['tools']['hackrf_info']], capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired:
        out['error'] = 'hackrf_info timed out'
        return out
    dev = None
    for line in (r.stdout + r.stderr).splitlines():
        line = line.strip()
        if line.startswith('Found HackRF') or line.startswith('Index:'):
            if dev:
                out['devices'].append(dev)
            dev = {}
        if dev is None or ':' not in line:
            continue
        k, v = [s.strip() for s in line.split(':', 1)]
        key = {'Serial number': 'serial', 'Firmware Version': 'firmware', 'Board ID Number': 'board',
               'Hardware Revision': 'hw_revision', 'Part ID Number': 'part_id'}.get(k)
        if key:
            dev[key] = v
    if dev:
        out['devices'].append(dev)
    if 'No HackRF boards found' in r.stdout + r.stderr:
        out['devices'] = []
    if any('Resource busy' in s or 'busy' in s.lower() for s in (r.stderr,)):
        out['busy'] = True
    return out


_caffeinate: subprocess.Popen | None = None


def _keep_awake_macos(on: bool) -> None:
    global _caffeinate
    running = _caffeinate is not None and _caffeinate.poll() is None
    if on and not running:
        try:                                   # -w: caffeinate ends with this process, even if it is killed
            _caffeinate = subprocess.Popen(['/usr/bin/caffeinate', '-i', '-w', str(os.getpid())], stdin=subprocess.DEVNULL,
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            _caffeinate = None
    elif not on:
        if running:
            _caffeinate.terminate()
            _caffeinate.wait()
        _caffeinate = None


def keep_awake(on: bool = True) -> None:
    """Ask Windows or macOS not to idle-sleep while a long recording runs (no-op elsewhere).
    Closing a laptop lid still puts it to sleep."""
    if sys.platform == 'darwin':
        _keep_awake_macos(on)
        return
    if sys.platform != 'win32':
        return
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)
    except Exception:
        pass


def _gains(lna: int, vga: int, amp: bool) -> list[str]:
    lna = min(LNA_STEPS, key=lambda g: abs(g - lna))
    vga = min(VGA_STEPS, key=lambda g: abs(g - vga))
    return ['-l', str(lna), '-g', str(vga), '-a', '1' if amp else '0']


def baseband_filter(fs: float) -> float:
    """Default analog baseband filter: 75 % of the sample rate (HackRF picks the nearest step;
    the smallest one is 1.75 MHz)."""
    return max(1.75e6, fs * 0.75)


def capture(path: str, fc: float, fs: float, seconds: float, lna: int = 32, vga: int = 30,
            amp: bool = False, bw: float | None = None, timeout_extra: float = 20) -> dict:
    """Record ``seconds`` of cs8 IQ to ``path`` (hackrf_transfer writes the file itself: binary-safe)."""
    exe = find_tool('hackrf_transfer')
    n = int(seconds * fs)
    cmd = [exe, '-r', path, '-f', str(int(fc)), '-s', str(int(fs)), '-b', str(int(bw or baseband_filter(fs))),
           '-n', str(n)] + _gains(lna, vga, amp)
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=seconds + timeout_extra)
    got = os.path.getsize(path) // 2 if os.path.exists(path) else 0
    if got < n * 0.99:
        raise DeviceError(f"hackrf_transfer returned {got}/{n} samples: {r.stderr.strip()[-400:]}")
    return {'path': path, 'fc': fc, 'fs': fs, 'samples': got, 'start_unix': t0,
            'lna': lna, 'vga': vga, 'amp': amp}


class Stream:
    """Continuous complex64 sample stream from hackrf_transfer stdout, in fixed-size chunks.

    Iterate over it to get ``(sample_index, chunk)``; restarts the process if it exits early
    until ``seconds`` of samples have been delivered (``None`` = forever). ``gaps`` lists restarts.
    """

    def __init__(self, fc: float, fs: float, chunk: int, seconds: float | None = None,
                 lna: int = 32, vga: int = 30, amp: bool = False, bw: float | None = None, log=None):
        self.fc, self.fs, self.chunk, self.seconds = fc, fs, chunk, seconds
        self.args = _gains(lna, vga, amp)
        self.bw = bw or baseband_filter(fs)
        self.exe = find_tool('hackrf_transfer')
        self.log = log or (lambda **k: None)
        self.gaps: list[float] = []
        self.qmax = 0.0                      # worst input backlog (seconds of samples) since last reset
        self._proc = None
        self._crlf: bool | None = None if sys.platform == 'win32' else False

    def _start(self, remaining: float | None):
        cmd = [self.exe, '-r', '-', '-f', str(int(self.fc)), '-s', str(int(self.fs)), '-b', str(int(self.bw))]
        if remaining is not None:
            cmd += ['-n', str(int(remaining * self.fs))]
        self._proc = subprocess.Popen(cmd + self.args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        q: queue.Queue = queue.Queue()
        self._pending = [0]

        def reader(p=self._proc, pend=self._pending):
            while True:
                c = p.stdout.read(1 << 20)
                pend[0] += len(c)
                q.put(c)
                if not c:
                    break
        threading.Thread(target=reader, daemon=True).start()
        return q

    def _detect_crlf(self, b: bytes) -> bool:
        lf = np.frombuffer(b, np.uint8) == 10
        idx = np.flatnonzero(lf)
        idx = idx[idx > 0]
        if len(idx) < 50:
            return False
        return bool(np.all(np.frombuffer(b, np.uint8)[idx - 1] == 13))

    def stop(self):
        if self._proc and self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait()

    def __iter__(self):
        delivered = 0
        need = None if self.seconds is None else int(self.seconds * self.fs)
        while need is None or delivered < need:
            remaining = None if need is None else (need - delivered) / self.fs
            q = self._start(remaining)
            buf = bytearray()
            carry = False
            try:
                while True:
                    c = q.get()
                    if not c:
                        break
                    self._pending[0] -= len(c)
                    self.qmax = max(self.qmax, self._pending[0] / 2 / self.fs)   # backlog in seconds
                    if self._crlf is None:
                        self._crlf = self._detect_crlf(c)
                        self.log(ev='stdout_mode', crlf_repair=self._crlf)
                    if self._crlf:
                        if carry:
                            c = b'\r' + c
                            carry = False
                        if c.endswith(b'\r'):
                            c = c[:-1]
                            carry = True
                        c = c.replace(b'\r\n', b'\n')
                    buf += c
                    while len(buf) >= 2 * self.chunk:
                        raw = np.frombuffer(bytes(buf[:2 * self.chunk]), np.int8)
                        del buf[:2 * self.chunk]
                        yield delivered, raw.astype(np.float32).view(np.complex64)
                        delivered += self.chunk
                        if need is not None and delivered >= need:
                            return
            finally:
                self.stop()
            if need is None or delivered < need - self.chunk:
                self.gaps.append(time.time())
                self.log(ev='restart', samples=delivered)
                time.sleep(1)
            else:
                return


def sweep_lines(f_lo_mhz: int, f_hi_mhz: int, bin_hz: float = 100e3, lna: int = 32, vga: int = 30,
                amp: bool = False, one_shot: bool = False):
    """Yield (hz_low, bin_width, values_dB) rows from hackrf_sweep (stdout is text; no CRLF issue)."""
    exe = find_tool('hackrf_sweep')
    cmd = [exe, '-f', f'{int(f_lo_mhz)}:{int(f_hi_mhz)}', '-w', str(int(bin_hz))] + _gains(lna, vga, amp)[:4]
    if amp:
        cmd += ['-a', '1']
    if one_shot:
        cmd += ['-1']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=1 << 20)
    try:
        for raw in p.stdout:
            parts = raw.split(b',', 6)
            if len(parts) < 7:
                continue
            try:
                lo = float(parts[2])
                bw = float(parts[4])
                v = np.array(parts[6].split(b','), dtype=np.float64)
            except ValueError:
                continue
            yield lo, bw, v
    finally:
        if p.poll() is None:
            p.kill()
        p.wait()
