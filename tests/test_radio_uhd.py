"""Receiver layer and UHD backend logic that needs no hardware (and no UHD library)."""
import io
import itertools
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import numpy as np

from rfscout import artifacts, cli, iq, radio, sweep, uhd


class TestRadio(unittest.TestCase):
    def test_device_names(self):
        self.assertEqual(radio.device_name('B210'), 'uhd')
        self.assertEqual(radio.device_name('usrp'), 'uhd')
        self.assertEqual(radio.device_name('hackrf'), 'hackrf')
        with mock.patch.dict(os.environ, {'RFSCOUT_DEVICE': 'uhd'}):
            self.assertEqual(radio.device_name(None), 'uhd')
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(radio.device_name(None), 'hackrf')
        with self.assertRaises(ValueError):
            radio.device_name('rtlsdr')

    def test_settings_and_formats(self):
        h = radio.Radio('hackrf', lna=24, vga=20)
        self.assertEqual((h.fmt, h.ext, h.clock_grid()), ('cs8', '.cs8', [2.5e6]))
        self.assertEqual(h.settings(), {'device': 'hackrf', 'lna': 24, 'vga': 20, 'amp': False})
        self.assertEqual(h.less_gain(8).lna, 16)
        u = radio.Radio('b210', gain=30, args='serial=X')
        self.assertEqual((u.fmt, u.ext), ('cs16', '.cs16'))
        self.assertEqual(u.settings(), {'device': 'uhd', 'gain': 30.0, 'antenna': 'RX2', 'uhd_args': 'serial=X'})
        self.assertEqual(u.less_gain(8).gain, 22.0)
        self.assertEqual(radio.Radio('uhd').uhd_gain, uhd.DEFAULT_GAIN)
        self.assertEqual(u.clock_grid(8e6), [32e6, 40e6])          # master clock 32 MHz at 8 Msps

    def test_meta_roundtrip_cs16(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.cs16')
            raw = np.zeros(2000, np.int16)
            raw[:20] = 32752                                          # 12-bit full scale after UHD scaling
            raw.tofile(p)
            radio.Radio('uhd').write_meta(p, 8e6, 433.92e6)
            with iq.open_iq(p) as x:
                self.assertEqual(x.fmt, 'cs16')
                self.assertEqual(x.clock_grid, (32e6, 40e6))
                self.assertAlmostEqual(x.clip_fraction(), 0.01)
            m = json.load(open(iq.meta_path(p)))['global']
            self.assertEqual(m['core:hw'], 'USRP (UHD)')
            self.assertEqual(m['rfscout:device'], 'uhd')

    def test_clock_harmonic_any_grid(self):
        self.assertEqual(artifacts.nearest_harmonic(160.0004e6, [32e6, 40e6]), 160e6)
        self.assertEqual(artifacts.nearest_harmonic(96.0e6 + 300, (32e6, 40e6)), 96e6)
        self.assertEqual(artifacts.point_flags(147.5e6, 100, [32e6, 40e6]), [])
        self.assertEqual(artifacts.point_flags(147.5e6, 100), ['clock_harmonic:147.5MHz'])


class TestUhdPlan(unittest.TestCase):
    def test_master_clock(self):
        self.assertEqual(uhd.master_clock(8e6), 32e6)
        self.assertEqual(uhd.master_clock(2e6), 32e6)
        self.assertEqual(uhd.master_clock(10e6), 40e6)
        self.assertEqual(uhd.master_clock(30.72e6), 61.44e6)
        self.assertEqual(uhd.master_clock(61.44e6), 61.44e6)

    def test_sweep_plan_covers_band_without_dc(self):
        for fs, (lo_f, hi_f), sides in itertools.product((30.72e6, 40e6, 20e6),
                                                         ((144e6, 182e6), (433e6, 434e6), (100e6, 100.05e6)),
                                                         (1, 2)):
            p = uhd.sweep_plan(lo_f, hi_f, 6.25e3, fs, sides=sides)
            n, df, jj = p['n'], p['df'], p['j0'] + np.arange(p['m'])
            self.assertAlmostEqual(lo_f + n * df, hi_f, delta=df)
            seen = np.zeros((2, n), int)
            for L, lo in zip(p['bins'], p['los']):
                self.assertAlmostEqual(lo, lo_f + (L + 0.5) * df)
                for side, b in ((0, L + jj), (1, L - jj)):
                    b = b[(b >= 0) & (b < n)]
                    c = lo_f + (b + 0.5) * df
                    self.assertTrue(np.all(np.abs(c - lo) >= 0.5e6))     # DC residue stays outside
                    self.assertTrue(np.all(np.abs(c - lo) <= 0.4 * fs))  # filter roll-off stays outside
                    seen[side, b] += 1
            self.assertTrue(np.all(seen[0] == 1))                        # one LO below every bin
            if sides == 2:
                self.assertTrue(np.all(seen[1] == 1))                    # ... and one above it
                self.assertLessEqual(len(p['bins']), int(np.ceil(n / p['m'])) + 2)

    def test_two_sided_sweep_drops_image(self):
        fs, df = 30.72e6, 6.25e3
        p = uhd.sweep_plan(110e6, 150e6, df, fs)
        self.assertEqual(p['n'], uhd.sweep_plan(110e6, 150e6, df, fs, sides=1)['n'])
        f_sig = 125.0e6 + 3 * df

        class FakeUsrp:
            lo = None

            def setup_stream(self):
                pass

            def tune(self, f):
                self.lo = f

            def read(self, n):
                t = np.arange(n) / fs
                off = f_sig - self.lo                                 # strong carrier + its -40 dB image
                x = 3000 * np.exp(2j * np.pi * off * t) + 30 * np.exp(-2j * np.pi * off * t)
                rng = np.random.default_rng(int(self.lo) % 1000)
                x = x + rng.normal(0, 3, n) + 1j * rng.normal(0, 3, n)
                iq = np.empty(2 * n, np.int16)
                iq[0::2], iq[1::2] = np.round(x.real), np.round(x.imag)
                return iq, 0

            def close(self):
                pass

        for sides, image_seen in ((1, True), (2, False)):
            fake = FakeUsrp()
            with mock.patch.object(uhd, 'open_rx', lambda *a, **k: fake):
                rows = list(uhd.sweep_lines(110, 150, df, one_shot=True, sides=sides))
            f = np.concatenate([lo + (np.arange(len(v)) + 0.5) * bw for lo, bw, v in rows])
            v = np.concatenate([r[2] for r in rows])
            self.assertTrue(np.allclose(np.diff(f), p['df']))
            self.assertEqual(len(f), p['n'])
            floor = np.median(v)
            self.assertGreater(v[np.argmin(np.abs(f - f_sig))] - floor, 40)
            images = [2 * lo - f_sig for lo in uhd.sweep_plan(110e6, 150e6, df, fs, sides=sides)['los']]
            peaks = [v[np.argmin(np.abs(f - fi))] - floor for fi in images if 110e6 < fi < 150e6]
            self.assertEqual(any(pk > 10 for pk in peaks), image_seen)

    def test_info_without_library(self):
        with mock.patch.object(uhd, '_lib', None), mock.patch.object(uhd, '_candidates', return_value=[]):
            r = uhd.info()
        self.assertIsNone(r['tools']['uhd'])
        self.assertEqual(r['devices'], [])


class TestSweepLogBackend(unittest.TestCase):
    def test_log_with_uhd_shaped_rows(self):
        df = 6250.0

        def fake_lines(self, lo_mhz, hi_mhz, bin_hz, fs=None):
            rng = np.random.default_rng(0)
            while True:
                for k in range(3):
                    lo = 100e6 + k * 64 * df + 0.123             # float edges, as from sweep_plan
                    v = rng.normal(-80, 1, 64)
                    if k == 1:
                        v[10] = -50                               # a carrier in the middle segment
                    yield lo, df, v

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(radio.Radio, 'sweep_lines', fake_lines), \
                mock.patch.object(radio.Radio, 'keep_awake', lambda self, on=True: None):
            r = sweep.log(d, 100.0, 101.2, seconds=1.2, interval_s=0.2, bin_hz=df, radio=radio.Radio('uhd'))
            self.assertGreater(r['rows'], 2)
            self.assertEqual(json.load(open(os.path.join(d, 'params.json')))['device'], 'uhd')
            self.assertEqual(len(np.load(os.path.join(d, 'f.npy'))), 3 * 64)
            a = sweep.analyze(d)
            top = max(a['emitters'], key=lambda e: e['duty_mean'])
            self.assertAlmostEqual(top['f_hz'], 100e6 + (64 + 10.5) * df, delta=df)
            self.assertEqual(top['flags'], [])


class TestCli(unittest.TestCase):
    def test_capture_rejects_wrong_extension_for_device(self):
        buf, ebuf = io.StringIO(), io.StringIO()
        with redirect_stdout(buf), redirect_stderr(ebuf):
            code = cli.main(['capture', '--device', 'uhd', '--freq', '433.92M', '--out', 'x.cs8'])
        self.assertEqual(code, 2)
        self.assertIn('cs16', ebuf.getvalue())


class TestPpmCorrection(unittest.TestCase):
    def test_ppm_from_pps(self):
        rng = np.random.default_rng(3)
        k = np.arange(30.0)
        t = 1000.0 + k * (1 - 0.9e-6) + rng.normal(0, 10e-9, len(k))
        t = np.delete(t, 12)                                   # a missed poll: one 2 s interval
        r = uhd.ppm_from_pps(list(t))
        self.assertAlmostEqual(r['ppm'], -0.9, delta=0.01)
        self.assertEqual(r['edges'], 29)
        self.assertLess(r['jitter_ns'], 30)
        self.assertGreater(r['ppm_err'], 0)
        bad = [0.0, 0.3, 0.9, 1.2]
        with self.assertRaises(uhd.DeviceError):
            uhd.ppm_from_pps(bad)
        with self.assertRaises(uhd.DeviceError):
            uhd.ppm_from_pps([])

    def _pps_device(self, live, base=1_800_000_000):
        """Fake Usrp with a -0.9 ppm clock and PPS edges only on the time source ``live``."""
        t = [0.0]
        src = ['internal']

        def set_source(h, name, mb):
            src[0] = name.decode()
            return 0

        def last_pps(h, mb, fs, fr):
            n = int(t[0]) if src[0] == live else 0
            dev = n * (1 - 0.9e-6) + 0.25
            fs._obj.value, fr._obj.value = base + int(dev), dev - int(dev)
            return 0
        u = object.__new__(uhd.Usrp)
        u.L = mock.Mock(uhd_usrp_set_time_source=set_source, uhd_usrp_get_time_last_pps=last_pps)
        u.h = None
        clock = mock.Mock(time=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s))
        return u, src, mock.patch.object(uhd, 'time', clock)

    def test_pps_source_fallback(self):
        for live in ('external', 'gpsdo'):
            u, src, patched = self._pps_device(live)
            with patched:
                r = u.measure_pps(10)
            self.assertEqual((r['source'], r['time_source']), ('pps', live))
            self.assertAlmostEqual(r['ppm'], -0.9, delta=0.001)       # exact in spite of GPS-epoch time
            self.assertEqual(src[0], 'internal')
        u, src, patched = self._pps_device('none')
        with patched, self.assertRaisesRegex(uhd.DeviceError, 'external or gpsdo'):
            u.measure_pps(10)
        self.assertEqual(src[0], 'internal')

    def test_usb_args(self):
        self.assertEqual(uhd.usb_args('serial=X', 20e6), 'serial=X')
        self.assertEqual(uhd.usb_args('', 30.72e6), 'recv_frame_size=16360,num_recv_frames=512')
        self.assertEqual(uhd.usb_args('recv_frame_size=8176', 30.72e6), 'recv_frame_size=8176,num_recv_frames=512')

    def test_stream_args(self):
        big = uhd.usb_args('', 61.44e6)
        for raw, args, want in ((False, big, 'spp=3834'), (True, big, ''), (None, big, ''),
                                (False, 'recv_frame_size=8176', ''), (False, '', '')):
            with mock.patch.object(uhd, 'raw_io', return_value=raw):
                self.assertEqual(uhd.stream_args(args), want)

    def test_raw_io_detection(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(uhd.sys, 'platform', 'win32'), \
                mock.patch.dict(uhd.os.environ):
            uhd.os.environ.pop('UHD_USB_RAW_IO', None)
            new, old = os.path.join(d, 'new.dll'), os.path.join(d, 'old.dll')
            with open(new, 'wb') as f:
                f.write(b'\0libusb_open\0libusb_endpoint_set_raw_io\0')
            with open(old, 'wb') as f:
                f.write(b'\0libusb_open\0')
            self.assertIs(uhd.raw_io(new), True)
            self.assertIs(uhd.raw_io(old), False)
            self.assertIsNone(uhd.raw_io(os.path.join(d, 'missing.dll')))
            uhd.os.environ['UHD_USB_RAW_IO'] = '0'
            self.assertIs(uhd.raw_io(new), False)
        with mock.patch.object(uhd.sys, 'platform', 'linux'):
            self.assertIsNone(uhd.raw_io(new))

    def test_tune_compensates_reference(self):
        u = object.__new__(uhd.Usrp)
        seen = {}

        def set_freq(h, req, chan, res):
            seen['f'] = req._obj.target_freq
            return 0
        u.L = mock.Mock(uhd_usrp_set_rx_freq=set_freq)
        u.h = None
        u.ppm = -0.9
        u.tune(400e6)
        self.assertAlmostEqual(seen['f'], 400e6 / (1 - 0.9e-6), places=3)   # ~360 Hz higher request
        self.assertAlmostEqual(seen['f'] - 400e6, 360.0, delta=0.5)

    def test_radio_correction_settings(self):
        self.assertNotIn('ppm', radio.Radio('uhd').settings())
        r = radio.Radio('uhd', ppm=-0.9)
        self.assertEqual(r._correction(), (-0.9, 0.0, r.cal))
        r = radio.Radio('uhd', pps_cal=10)
        self.assertEqual(r.settings()['ppm_source'], 'pps pending')
        r.cal.update(ppm=-0.897, ppm_err=0.001, source='pps')
        self.assertEqual(r._correction(), (-0.897, 0.0, None))              # measured once, then reused
        self.assertEqual(r.settings()['ppm'], -0.897)
        self.assertIs(r.less_gain(8).cal, r.cal)
        with self.assertRaises(ValueError):
            radio.Radio('hackrf', pps_cal=10)

    def test_hackrf_manual_ppm(self):
        got = {}

        def fake_capture(path, fc, fs, seconds, lna, vga, amp):
            got['fc'] = fc
            return {'path': path, 'fc': fc, 'fs': fs, 'samples': 1, 'start_unix': 0.0}
        from rfscout import hackrf
        with mock.patch.object(hackrf, 'capture', fake_capture):
            cap = radio.Radio('hackrf', ppm=2.0).capture('x.cs8', 100e6, 2e6, 1)
        self.assertAlmostEqual(got['fc'], 100e6 / (1 + 2e-6), places=3)
        self.assertEqual(cap['fc'], 100e6)
        self.assertEqual((cap['ppm'], cap['ppm_source']), (2.0, 'manual'))
        with self.assertRaises(ValueError):
            radio.Radio('hackrf', ppm=1.0).sweep_lines(400, 410, 25e3)


if __name__ == '__main__':
    unittest.main()
