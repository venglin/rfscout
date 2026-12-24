import unittest

from rfscout import artifacts
from rfscout.dsp import Detection


def det(f, bw=2e3, snr=20, duty=1.0):
    return Detection(f_hz=f, f_peak_hz=f, bw_hz=bw, snr_db=snr, duty=duty)


class TestArtifacts(unittest.TestCase):
    def test_flags(self):
        fc, fs, rbw = 433.92e6, 8e6, 2e3
        ds = [det(fc), det(435.0e6), det(fc + 1.5e6, snr=50), det(fc - 1.5e6, snr=15), det(fc + 3.9e6)]
        artifacts.flag_capture(ds, fc, fs, rbw)
        self.assertIn('dc_spike', ds[0].flags)
        self.assertTrue(any(f.startswith('clock_harmonic') for f in ds[1].flags))
        self.assertTrue(any(f.startswith('iq_image_of') for f in ds[3].flags))
        self.assertFalse(any(f.startswith('iq_image_of') for f in ds[2].flags))
        self.assertIn('band_edge', ds[4].flags)

    def test_burst_is_no_image_of_a_carrier(self):
        fc = 500e6
        ds = [det(fc + 1.5e6, snr=30), det(fc - 1.5e6, snr=-3, duty=0.01)]
        ds[1].burst_times_s = [1.0, 7.0]
        artifacts.flag_capture(ds, fc, 8e6, 2e3)
        self.assertEqual(ds[1].flags, [])

    def test_comb(self):
        freqs = [100e6 + k * 355.8e3 for k in range(8)] + [100.123e6]
        combs = artifacts.find_combs(freqs, 2e3)
        self.assertTrue(combs)
        self.assertAlmostEqual(combs[0][0], 355.8e3, delta=1e3)
        self.assertGreaterEqual(len(combs[0][1]), 8)

    def test_alias_source(self):
        lte = (500.15e6, 501.25e6, 40)
        a = artifacts.alias_source(508.2e6, 509.1e6, 15, [lte], 8e6, 4e3, 10)
        self.assertAlmostEqual(a, 500.7e6, delta=1)
        self.assertIsNone(artifacts.alias_source(508.2e6, 509.1e6, 35, [lte], 8e6, 4e3, 10))     # not much weaker
        self.assertIsNone(artifacts.alias_source(508.2e6, 509.1e6, 15, [lte], 10e6, 4e3, 10))    # other sample rate
        self.assertIsNone(artifacts.alias_source(508.60e6, 508.61e6, 15, [lte], 8e6, 4e3, 10))   # far narrower

    def test_overload_warning(self):
        self.assertTrue(artifacts.flag_capture([], 100e6, 8e6, 2e3, clip_fraction=0.01))

    def test_point_flags(self):
        self.assertTrue(artifacts.point_flags(440.0003e6, 100))
        self.assertFalse(artifacts.point_flags(439.27e6, 100))


if __name__ == '__main__':
    unittest.main()
