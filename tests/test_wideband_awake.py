"""LTE carriers in a wideband scan, the two sample rates of verify, sleep prevention."""
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from rfscout import features, hackrf, iq, live, radio, scan, synth


def lte_like(fs, seconds, sparse, seed=1):
    """1.08 MHz of 15 kHz OFDM with a short prefix; ``sparse``: only every 6th subcarrier (idle cell)."""
    r = np.random.default_rng(seed)
    n = int(round(fs / 15e3))
    k = np.r_[-36:0, 1:37]
    out = []
    for i in range(int(seconds * 15e3) + 1):
        X = np.zeros(n, complex)
        kk = k[(k % 6) == 0] if sparse and i % 7 else k
        X[kk] = r.choice([-1, 1], len(kk)) + 1j * r.choice([-1, 1], len(kk))
        x = np.fft.ifft(X) * n / 12
        out.append(np.r_[x[-int(n * 0.07):], x])
    return np.concatenate(out)[:int(fs * seconds)].astype(np.complex64)


class TestLte(unittest.TestCase):
    def scan(self, items, fs=3.84e6, seconds=1.2):
        z = synth.place(fs, seconds, items, seed=2)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.cs8')
            synth.to_cs8(z, p)
            with iq.open_iq(p, fs, 500e6) as x:
                return scan.scan(x)['signals']

    def test_one_signal(self):
        fs = 3.84e6
        for sparse in (False, True):
            s = self.scan([(0.7e6, lte_like(fs, 1.2, sparse), 3.0)])
            wide = [x for x in s if 500.1e6 < x['f_hz'] < 501.3e6]
            self.assertEqual(len(wide), 1, sparse)
            self.assertEqual(wide[0]['classification']['label'], 'ofdm')
            self.assertIn('1.4 MHz LTE', wide[0]['classification']['summary'])
            self.assertAlmostEqual(wide[0]['f_hz'], 500.7e6, delta=40e3)

    def test_other_wideband_not_confirmed(self):
        r = np.random.default_rng(3)
        noise = (r.standard_normal(2_000_000) + 1j * r.standard_normal(2_000_000)).astype(np.complex64)
        self.assertLess(features.lte_cp(noise, 1.92e6)[1], 5)
        dab = synth.ofdm(2e6, 1.0, 1e-3, seed=4)
        self.assertLess(features.lte_cp(dab, 2e6)[1], 5)


class TestRobustness(unittest.TestCase):
    def test_low_rate_short_input(self):
        fs = 25e3
        for seed in range(300):
            r = np.random.default_rng(seed)
            n = int(fs * r.uniform(0.15, 0.6))
            sq = np.sign(np.sin(np.pi * r.uniform(45, 120) * np.arange(n) / fs + r.uniform(0, 6)))
            features.transition_line(sq * 1000 + r.normal(0, r.uniform(100, 1500), n), fs, int(r.integers(1, 12)), 40, 4000)

    def test_one_failure_keeps_the_scan(self):
        z = synth.place(1e6, 1.2, [(1e5, np.ones(1_200_000, np.complex64), 3.0)], seed=2)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(scan, 'identify_channel', side_effect=ValueError('boom')):
            synth.to_cs8(z, os.path.join(d, 'x.cs8'))
            with iq.open_iq(os.path.join(d, 'x.cs8'), 1e6, 500e6) as x:
                res = scan.scan(x)
        self.assertTrue(any('boom' in w for w in res['warnings']))
        self.assertEqual({s['classification']['label'] for s in res['signals']}, {'not_identified'})


class TestSurveyMerge(unittest.TestCase):
    def test_fragments_and_aliases(self):
        def s(f, bw, snr, label):
            return {'f_hz': f, 'bw_hz': bw, 'snr_db': snr, 'flags': [], 'classification': {'label': label}}
        sig = live.drop_fragments([s(500.2e6, 18e3, 13, 'psk_linear'), s(500.7e6, 1.1e6, 36, 'ofdm'),
                                   s(502.0e6, 2e3, 7, 'cw'), s(508.75e6, 12e3, 4, 'fsk4'), s(510.5e6, 12e3, 4, 'fsk4')])
        self.assertEqual([round(x['f_hz'] / 1e6, 3) for x in sig], [500.7, 502.0, 508.75, 510.5])
        live.flag_aliases(sig, 8e6)
        self.assertEqual([x['flags'] for x in sig], [[], [], ['alias_of:500.7000MHz'], []])


class TestVerifyRates(unittest.TestCase):
    def run_verify(self, source_hz):
        """Fake receiver without an anti-alias filter: a carrier at ``source_hz`` folds into the band."""
        def capture(self_, path, fc, fs, seconds):
            n = int(fs * seconds)
            t = np.arange(n) / fs
            r = np.random.default_rng(0)
            z = 20 * np.exp(2j * np.pi * ((source_hz - fc) % fs) * t) + r.standard_normal(n) + 1j * r.standard_normal(n)
            synth.to_cs8(z.astype(np.complex64), path)
            return {'start_unix': 0.0}
        with mock.patch.object(radio.Radio, 'capture', capture):
            return live.verify(600.3e6, 10e3, seconds=0.6)['verdict']

    def test_alias_is_not_real(self):
        self.assertTrue(self.run_verify(600.3e6).startswith('real'))
        self.assertFalse(self.run_verify(600.3e6 - 2e6).startswith('real'))


class TestKeepAwake(unittest.TestCase):
    def test_macos(self):
        with mock.patch.object(hackrf.sys, 'platform', 'darwin'), mock.patch.object(hackrf.subprocess, 'Popen') as P:
            P.return_value.poll.return_value = None
            hackrf.keep_awake(True)
            hackrf.keep_awake(True)
            self.assertEqual(P.call_count, 1)
            self.assertIn(str(os.getpid()), P.call_args[0][0])
            hackrf.keep_awake(False)
            hackrf.keep_awake(False)
            self.assertEqual(P.return_value.terminate.call_count, 1)


if __name__ == '__main__':
    unittest.main()
