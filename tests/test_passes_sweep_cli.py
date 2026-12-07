import datetime as dt
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np

from rfscout import cli, passes, sweep

GEO_TLE = """TESTSAT GEO
1 99999U 26001A   26340.50000000  .00000000  00000-0  00000-0 0  9990
2 99999   0.0100  10.0000 0001000  90.0000 260.0000  1.00273790    10
"""


class TestPasses(unittest.TestCase):
    def test_geostationary_is_fixed(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'geo.txt')
            open(p, 'w').write(GEO_TLE)
            s = passes.parse_tle([p])[0]
            t0 = s['epoch'].timestamp()
            T = t0 + np.arange(0, 86400, 3600.0)
            # find the sub-satellite longitude, then look from the equator below it
            el, az, rng = passes.look(s, T, 0.0, 0.0)
            lons = np.arange(-180, 180, 1.0)
            best = max(lons, key=lambda lo: passes.look(s, [t0], 0.0, lo)[0][0])
            el, az, rng = passes.look(s, T, 0.0, best)
            self.assertGreater(el.min(), 85)
            self.assertLess(np.ptp(rng), 100)
            self.assertLess(abs(passes.doppler_hz(s, [t0], 0.0, best, 1.7e9)[0]), 50)

    def test_trend(self):
        self.assertIn('not a satellite', passes.frequency_trend_test([0, 60, 120], [437.350e6, 437.355e6, 437.360e6])['verdict'])


class TestSweepAnalyze(unittest.TestCase):
    def test_emitter_found(self):
        with tempfile.TemporaryDirectory() as d:
            F = 430e6 + np.arange(400) * 25e3
            NT = 20
            np.save(os.path.join(d, 'f.npy'), F)
            rows = np.c_[np.arange(NT) * 10.0, 1.8e9 + np.arange(NT) * 10.0, np.full(NT, 50)]
            np.savetxt(os.path.join(d, 'rows.csv'), rows, delimiter=',')
            cnt = np.zeros((NT, len(F)), np.uint16)
            cnt[:, 200:203] = 40                          # an emitter at 435.0-435.05 MHz, duty 0.8
            cnt[::2, 100] = 10                            # an intermittent one
            cnt.tofile(os.path.join(d, 'cnt.u16'))
            np.full((NT, len(F)), -60, np.float16).tofile(os.path.join(d, 'mx.f16'))
            np.full((NT, len(F)), -70, np.float16).tofile(os.path.join(d, 'fl.f16'))
            np.full((NT, len(F)), -70, np.float16).tofile(os.path.join(d, 'mean.f16'))
            r = sweep.analyze(d)
            fs = [e['f_hz'] for e in r['emitters']]
            self.assertTrue(any(abs(f - 435.025e6) < 30e3 for f in fs), fs)
            self.assertTrue(any(abs(f - 432.5e6) < 30e3 for f in fs), fs)


class TestCLI(unittest.TestCase):
    def run_cli(self, *args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(list(args))
        return code, buf.getvalue()

    def test_freq_parser(self):
        self.assertEqual(cli.freq('433.92M'), 433.92e6)
        self.assertEqual(cli.freq('100k'), 100e3)
        self.assertEqual(cli.freq('2.4G'), 2.4e9)
        self.assertEqual(cli.freq('8e6'), 8e6)

    def test_bands_json(self):
        code, out = self.run_cli('bands', '403.5M', '--json')
        self.assertEqual(code, 0)
        self.assertIn('Meteorological aids', [b['name'] for b in json.loads(out)['bands']])

    def test_synth_scan_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'mix.cs8')
            self.assertEqual(self.run_cli('synth', 'mix', '--out', p, '--seconds', '3')[0], 0)
            code, out = self.run_cli('scan', p, '--json')
            self.assertEqual(code, 0)
            r = json.loads(out)
            self.assertEqual(r['schema'], 'rfscout.scan/1')
            labels = {s['classification']['label'] for s in r['signals']}
            self.assertTrue({'dmr', 'nfm_voice', 'pocsag'} <= labels, labels)


if __name__ == '__main__':
    unittest.main()
