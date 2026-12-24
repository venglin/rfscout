"""Interference and carriers must not be reported as OFDM, AX.25 or MPT1327."""
import os
import tempfile
import unittest

import numpy as np

from rfscout import cli, iq, protocols, scan, synth
from test_wideband_awake import lte_like


def awgn(n, seed):
    r = np.random.default_rng(seed)
    return ((r.standard_normal(n) + 1j * r.standard_normal(n)) / np.sqrt(2)).astype(np.complex64)


class TestPulseTrain(unittest.TestCase):
    def test_not_ofdm(self):
        fs, n = 600e3, 600_000
        for period in (1e-3, 1.625e-3):
            p = int(period * fs)
            r = np.random.default_rng(7)
            shape = np.convolve(r.standard_normal(p) + 1j * r.standard_normal(p), np.ones(3) / 3, 'same')
            z = np.tile(shape, n // p + 1)[:n] * 0.8 + awgn(n, 8) + 2 * np.convolve(awgn(n, 9), np.ones(3) / 3, 'same')
            c = scan.identify_channel(z.astype(np.complex64), fs)['classification']
            self.assertNotEqual(c['label'], 'ofdm', c)
            self.assertIn('repeating every', c['summary'])

    def test_real_dab_keeps_its_name(self):
        fs = 4.6e6                                   # 3x the signal width, as scan extracts it
        z = synth.ofdm(fs, 0.5, 1e-3, occ=1.536e6 / fs, seed=1)
        c = scan.identify_channel(z + 0.05 * awgn(len(z), 2), fs)['classification']
        self.assertEqual(c['label'], 'ofdm')
        self.assertIn('DAB', c['summary'])
        self.assertGreaterEqual(c['confidence'], 0.85)

    def test_too_narrow_for_dab(self):
        z = synth.ofdm(1e6, 0.5, 1e-3, occ=0.3, seed=1)
        c = scan.identify_channel(z + 0.05 * awgn(len(z), 2), 1e6)['classification']
        self.assertLessEqual(c['confidence'], 0.4)


class TestCarrierIsNoPacketRadio(unittest.TestCase):
    def test_hum_on_a_carrier(self):
        fs = 50e3
        t = np.arange(int(12 * fs)) / fs
        for hum in (50, 100, 150, 300):
            z = 6 * np.exp(1j * 0.3 * np.sin(2 * np.pi * hum * t)) + awgn(len(t), hum)
            self.assertEqual(scan.identify_channel(z.astype(np.complex64), fs)['protocols'], [], hum)

    def test_flags_need_clear_tones(self):
        a = {'hdlc_flag_pairs': 16, 'bits': 14000, 'tone_quality': 0.33}
        self.assertEqual(protocols.summarize({'audio_fsk': {'ax25': a}}), [])
        self.assertEqual(len(protocols.summarize({'audio_fsk': {'ax25': dict(a, tone_quality=0.65)}})), 1)

    def test_weak_real_signals_still_found(self):
        for kind in ('ax25', 'mpt1327'):
            r = scan.identify_channel(cli.make_synth(kind, 50e3, 4.0, 8), 50e3)
            self.assertEqual(r['classification']['label'], kind)


class TestLineBesideWideSignal(unittest.TestCase):
    def test_lte_next_to_a_strong_line(self):
        fs, sec = 3.84e6, 1.5
        t = np.arange(int(fs * sec)) / fs
        z = synth.place(fs, sec, [(0.2e6, lte_like(fs, sec, True), 3.0), (-1.2e6, np.exp(0j * t), 6.0)], seed=2)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.cs8')
            synth.to_cs8(z, p)
            with iq.open_iq(p, fs, 500e6) as x:
                res = scan.scan(x)
        self.assertEqual(res['warnings'], [])
        s = [s for s in res['signals'] if s['bw_hz'] > 0.9e6]
        self.assertEqual(len(s), 1)
        self.assertIn('LTE', s[0]['classification']['summary'])
        self.assertAlmostEqual(s[0]['f_center_hz'], 500.2e6, delta=60e3)

    def test_very_low_rate(self):
        y = protocols.resample_to(np.ones(3_300_000), 3.3e6, 400.0)
        self.assertAlmostEqual(len(y), 400, delta=2)


if __name__ == '__main__':
    unittest.main()
