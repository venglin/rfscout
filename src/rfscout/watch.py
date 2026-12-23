"""Unattended watch: stream a band, open a narrowband recording channel for every signal that
appears, close it when the signal has been gone for a while, then identify the recording.

Typical uses: radiosondes on 400-406 MHz for a few hours, an ISM band overnight, a repeater
output during the evening. One receiver stream (default 8 Msps; HackRF or UHD device) feeds a single FFT channelizer, so
many simultaneous channels cost little. Outputs in OUTDIR:

    log.jsonl              events: wait, start, peaks (once a minute), open, close, identify, stat, restart, done
    ch_<kHz>.c64           complex64 baseband per channel (out_rate, default 50 ksps), + .sigmf-meta
    ch_<kHz>.idx           "sample_offset unix_time" rows, so gaps and timing are known
"""
from __future__ import annotations

import datetime as dt
import json
import os
import time
from collections import deque

import numpy as np
import scipy.fft as sfft
from scipy import signal

from . import iq, scan
from .radio import Radio
from .dsp import Channelizer
from .hackrf import keep_awake


def at_time(hhmm: str, after: dt.datetime) -> dt.datetime:
    h, m = map(int, hhmm.split(':'))
    t = after.replace(hour=h, minute=m, second=0, microsecond=0)
    return t if t > after else t + dt.timedelta(days=1)


class Watcher:
    def __init__(self, out: str, fc: float, fs: float = 8e6, thr_db: float = 12.0, min_width: float = 4e3,
                 max_width: float = 30e3, persist: int = 3, close_after: float = 90.0, out_rate: float = 50e3,
                 identify: bool = True, nfft: int = 8192, status=None):
        self.out, self.fc, self.fs = out, fc, fs
        self.thr, self.minw, self.maxw = thr_db, min_width, max_width
        self.persist, self.close_after, self.out_rate = persist, close_after, out_rate
        self.identify, self.nfft = identify, nfft
        os.makedirs(out, exist_ok=True)
        self._log = open(os.path.join(out, 'log.jsonl'), 'a')
        self.status = status
        self.ch = Channelizer(fs)
        self.f = fc + np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs))
        self.df = fs / nfft
        self.usable = (np.abs(self.f - fc) > 60e3) & (np.abs(self.f - fc) < 0.44 * fs)
        self.win = np.hanning(nfft).astype(np.float32)
        self.hist: deque = deque(maxlen=5)
        self.chans: dict = {}
        self.acc = None
        self.nacc = 0
        self.npsd = 0
        self.nsamp = 0
        self.ptime = 0.0
        self.results: list = []

    def log(self, **k):
        k['t'] = round(time.time(), 2)
        k['local'] = time.strftime('%H:%M:%S')
        s = json.dumps(k, default=float)
        self._log.write(s + '\n')
        self._log.flush()
        if self.status:
            self.status(k)

    # -- detection -------------------------------------------------------------------------
    def peaks(self, S: np.ndarray) -> list[tuple[int, float, float]]:
        ex = np.where(self.usable, S - signal.medfilt(S, 301), -99)
        pk, _ = signal.find_peaks(ex, height=self.thr, distance=max(1, int(self.maxw / self.df)))
        res = []
        for i in pk:
            half = ex[i] - 6
            a = b = i
            while a > 0 and ex[a - 1] > half:
                a -= 1
            while b < len(ex) - 1 and ex[b + 1] > half:
                b += 1
            w = (b - a + 1) * self.df
            if self.minw <= w <= self.maxw:
                res.append((int(round(self.f[(a + b) // 2] / 1e3)), float(ex[i]), w))
        return res

    def open_ch(self, k: int, snr: float, w: float):
        base = os.path.join(self.out, f'ch_{k}')
        c = self.ch.add(k, k * 1e3 - self.fc, self.out_rate)
        n0 = os.path.getsize(base + '.c64') // 8 if os.path.exists(base + '.c64') else 0
        c.update(last=time.time(), n=n0, fh=open(base + '.c64', 'ab'), ih=open(base + '.idx', 'a'), opened=time.time())
        rad = getattr(self, 'radio', None)
        iq.write_meta(base + '.c64', c['out_fs'], self.fc + c['f_offset'], 'cf32', hw=rad.hw if rad else 'HackRF One',
                      source_fc=self.fc, source_fs=self.fs, **(rad.settings() if rad else {}))
        self.chans[k] = c
        self.log(ev='open', f_khz=k, snr_db=round(snr, 1), width_khz=round(w / 1e3, 1))

    def close_ch(self, k: int):
        c = self.chans.pop(k)
        self.ch.remove(k)
        c['fh'].close()
        c['ih'].close()
        self.log(ev='close', f_khz=k, samples=c['n'], seconds=round(c['n'] / c['out_fs'], 1))
        if self.identify and c['n'] > c['out_fs'] * 0.5:
            path = os.path.join(self.out, f'ch_{k}.c64')
            try:
                with iq.open_iq(path) as x:
                    r = scan.identify_file(x, max_seconds=120)
                C = r['classification']
                self.log(ev='identify', f_khz=k, label=C['label'], confidence=C['confidence'], summary=C['summary'],
                         protocols=r['protocols'])
                self.results.append({'f_khz': k, **C})
            except Exception as e:                       # never let analysis stop the recorder
                self.log(ev='identify_error', f_khz=k, error=str(e))

    # -- stream processing ------------------------------------------------------------------
    def process(self, x: np.ndarray):
        fr = x[:(len(x) // self.nfft) * self.nfft].reshape(-1, self.nfft)[::4]
        P = np.mean(np.abs(np.fft.fftshift(sfft.fft(fr * self.win, axis=1, workers=-1), axes=1)) ** 2, 0)
        self.acc = P if self.acc is None else self.acc + P
        self.nacc += 1
        if self.nacc * len(x) >= self.fs:                                  # ~1 s of data
            S = 10 * np.log10(self.acc / self.nacc + 1e-9)
            self.acc, self.nacc = None, 0
            cand = self.peaks(S)
            self.hist.append({k: (s, w) for k, s, w in cand})
            self.npsd += 1
            if self.npsd % 60 == 1:
                ex = np.where(self.usable, S - signal.medfilt(S, 301), -99)
                top, sel = np.argsort(ex)[::-1], []
                for i in top:
                    if all(abs(i - j) > 10 for j in sel):
                        sel.append(i)
                    if len(sel) == 6:
                        break
                self.log(ev='peaks', top=[(round(self.f[i] / 1e6, 4), round(float(ex[i]), 1)) for i in sel], cand=cand)
            now = time.time()
            for k, (s, w) in self.hist[-1].items():
                near = [kk for kk in self.chans if abs(kk - k) <= max(8, self.maxw / 2e3)]
                if near:
                    self.chans[near[0]]['last'] = now
                    continue
                if sum(any(abs(kk - k) <= 3 for kk in h) for h in self.hist) >= self.persist:
                    self.open_ch(k, s, w)
            for k in [k for k, c in self.chans.items() if now - c['last'] > self.close_after and not c.get('forced')]:
                self.close_ch(k)
        if self.chans:
            for k, z in self.ch.process(x).items():
                c = self.chans.get(k)
                if c is None or not len(z):
                    continue
                c['ih'].write(f"{c['n']} {time.time():.2f}\n")
                c['fh'].write(z.tobytes())
                c['n'] += len(z)
        else:
            self.ch.process(x)
        self.nsamp += len(x)

    def run(self, seconds: float, lna: int = 32, vga: int = 30, amp: bool = False, force_khz: list | None = None,
            radio: Radio | None = None):
        rad = radio or Radio('hackrf', lna, vga, amp)
        self.radio = rad
        rad.keep_awake(True)
        self.log(ev='start', fc=self.fc, fs=self.fs, seconds=round(seconds), receiver=rad.settings())
        for k in force_khz or []:
            self.open_ch(int(k), 0.0, 0.0)
            self.chans[int(k)]['forced'] = True
        st = rad.stream(self.fc, self.fs, self.ch.hop, seconds, log=self.log)
        last_stat = time.time()
        try:
            for _, x in st:
                t = time.time()
                self.process(x)
                self.ptime += time.time() - t
                if time.time() - last_stat > 30:
                    self.log(ev='stat', backlog_s=round(st.qmax, 2), proc_s=round(self.ptime, 1), samples_s=round(self.nsamp / self.fs, 1),
                             open=sorted(self.chans))
                    st.qmax = 0.0
                    last_stat = time.time()
                if st.gaps and st.gaps[-1] > last_stat - 31:
                    self.ch.reset_stream()
        finally:
            st.stop()
            for k in list(self.chans):
                self.close_ch(k)
            self.log(ev='done', seconds=round(self.nsamp / self.fs), channels=len(self.results))
            rad.keep_awake(False)
        return self.results


def run_window(out: str, fc: float, start: str | None, end: str | None, seconds: float | None, **kw) -> list:
    """Wait for START (HH:MM local, today or tomorrow) if given, then watch until END or for SECONDS."""
    run_kw = {k: kw.pop(k) for k in ('lna', 'vga', 'amp', 'force_khz', 'radio') if k in kw}
    w = Watcher(out, fc, **kw)
    now = dt.datetime.now()
    t0 = at_time(start, now - dt.timedelta(minutes=1)) if start else now
    if end:
        t1 = at_time(end, t0)
        seconds = (t1 - t0).total_seconds()
    if not seconds:
        raise ValueError('give --end or --seconds')
    w.log(ev='wait', start=str(t0), seconds=round(seconds))
    keep_awake(True)                                 # also while waiting for the start time
    try:
        while dt.datetime.now() < t0:
            time.sleep(min(30, max(1, (t0 - dt.datetime.now()).total_seconds())))
        return w.run(seconds, **run_kw)
    finally:
        keep_awake(False)
