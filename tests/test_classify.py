import unittest

import numpy as np

from rfscout import cli, scan, synth

CASES = {'cw': 'cw', 'nfm': 'nfm_voice', 'am': 'am_voice', 'dmr': 'dmr', 'dmr-ms': 'dmr', 'dstar': 'dstar',
         'rs41': 'rs41', 'pocsag': 'pocsag', 'mpt1327': 'mpt1327', 'ax25': 'ax25', 'ook': 'ook', 'fsk': 'fsk2'}


class TestClassify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        synth.RNG = np.random.default_rng(42)

    def test_synthetic_signals(self):
        for kind, exp in CASES.items():
            fs = 250e3 if kind == 'fsk' else 50e3
            z = cli.make_synth(kind, fs, 4.0, 18)
            with self.subTest(kind=kind):
                r = scan.identify_channel(z, fs)
                self.assertEqual(r['classification']['label'], exp, r['classification'])
                self.assertTrue(r['classification']['evidence'])

    def test_dmr_role(self):
        z = cli.make_synth('dmr-ms', 50e3, 4.0, 18)
        c = scan.identify_channel(z, 50e3)['classification']
        self.assertIn('handheld', c['summary'])

    def test_chip_sync_word(self):
        z = cli.make_synth('fsk', 250e3, 3.0, 20)
        r = scan.identify_channel(z, 250e3)
        self.assertEqual(r['protocol_search']['fsk2']['preamble_sync']['sync_word'][:6], '0x2DD4')

    def test_noise_is_not_a_protocol(self):
        rng = np.random.default_rng(5)
        for fs in (50e3, 250e3):
            z = (rng.standard_normal(int(fs * 4)) + 1j * rng.standard_normal(int(fs * 4))).astype(np.complex64)
            r = scan.identify_channel(z, fs)
            self.assertEqual(r['protocols'], [])
            self.assertEqual(r['classification']['label'], 'noise_like')

    def test_ofdm_numerology(self):
        z = cli.make_synth('ofdm', 2e6, 0.5, 20)
        c = scan.identify_channel(z, 2e6)['classification']
        self.assertEqual(c['label'], 'ofdm')
        self.assertIn('LTE', c['summary'])


if __name__ == '__main__':
    unittest.main()
