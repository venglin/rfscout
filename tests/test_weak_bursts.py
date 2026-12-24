"""Weak short transmissions (averaged-burst search), repetition period, low ADC level warning."""
import os
import tempfile
import unittest

import numpy as np

from rfscout import artifacts, dsp, iq, scan, synth

FS, FC = 250e3, 500e6


def noise(seconds, seed):
    r = np.random.default_rng(seed)
    n = int(FS * seconds)
    return ((r.standard_normal(n) + 1j * r.standard_normal(n)) / np.sqrt(2)).astype(np.complex64)


def sensor(z, times, offset, snr_db, dur=0.5, seed=5):
    """Add OOK bursts; ``snr_db`` is the mean burst power in a 2 kHz bandwidth."""
    r = np.random.default_rng(seed)
    n = int(dur * FS)
    key = np.repeat(r.integers(0, 2, int(dur * 2000) + 1), int(FS / 2000))[:n]
    amp = np.sqrt(2 * 10 ** (snr_db / 10) * 2e3 / FS)
    for t in times:
        i = int(t * FS)
        z[i:i + n] += (amp * key * np.exp(2j * np.pi * offset * np.arange(n) / FS)).astype(np.complex64)
    return z


class Base(unittest.TestCase):
    def run_scan(self, z, scale=10.0, **kw):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.cs8')
            synth.to_cs8(z, p, scale)
            with iq.open_iq(p, FS, FC) as x:
                return scan.scan(x, **kw)


class TestWeakBursts(Base):
    def test_periodic_sensor(self):
        times = [3.0, 10.0, 17.0, 24.0]
        z = sensor(noise(30, 1), times, 41e3, 1.0)
        r = self.run_scan(z)
        hit = [s for s in r['signals'] if abs(s['f_hz'] - FC - 41e3) < 2e3]
        self.assertEqual(len(hit), 1, [(s['f_hz'], s['found_by']) for s in r['signals']])
        s = hit[0]
        self.assertTrue(s['found_by'].startswith('burst_average'))
        self.assertEqual(s['n_bursts'], 4)
        self.assertAlmostEqual(s['period_s'], 7.0, delta=0.1)
        for a, b in zip(s['burst_times_s'], times):
            self.assertAlmostEqual(a, b, delta=0.35)            # random OOK data: a burst can start with zeros
        self.assertEqual(s['classification']['label'], 'unknown')
        self.assertRegex(s['classification']['summary'], r'4x, every (6\.9|7)')
        self.assertFalse([s for s in self.run_scan(z, weak_bursts=False)['signals'] if abs(s['f_hz'] - FC - 41e3) < 2e3])

    def test_no_false_alarms(self):
        for seed in range(4):
            z = noise(20, 10 + seed)
            t = np.arange(len(z)) / FS
            if seed == 1:                                     # receiver level steps
                z *= (1 + 0.3 * (np.floor(t) % 2)).astype(np.float32)
            if seed == 2:                                     # broad interference that drifts
                hum = dsp.lowpass(noise(20, 99), 15e3, FS)
                z += (hum * np.exp(2j * np.pi * (30e3 * t + 5e3 * np.sin(t)))).astype(np.complex64)
            if seed == 3:                                     # steady weak carrier
                z += (0.02 * np.exp(2j * np.pi * -60e3 * t)).astype(np.complex64)
            weak = [s for s in self.run_scan(z, identify=False)['signals'] if 'burst_times_s' in s]
            self.assertEqual(weak, [], seed)

    def test_period(self):
        self.assertAlmostEqual(dsp.repetition_period([4.0, 44.1, 84.0, 124.2, 164.1]), 40.02, delta=0.05)
        self.assertAlmostEqual(dsp.repetition_period([0, 40, 120]), 40, delta=0.05)          # one missed
        self.assertIsNone(dsp.repetition_period([0, 10, 27]))
        self.assertIsNone(dsp.repetition_period([0, 10]))


class TestLowLevel(Base):
    def test_warning(self):
        z = noise(2, 3)
        self.assertTrue(any('low level' in w for w in self.run_scan(z, 0.9, identify=False)['warnings']))
        self.assertFalse(any('low level' in w for w in self.run_scan(z, 4.0, identify=False)['warnings']))
        self.assertIsNone(artifacts.level_warning(None))


if __name__ == '__main__':
    unittest.main()
