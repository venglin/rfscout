import os
import tempfile
import unittest

import numpy as np

from rfscout import dsp, iq, synth


class TestChannelizer(unittest.TestCase):
    def test_phase_continuity(self):
        """A pure tone through the channelizer must have no frequency steps at block joints."""
        fs = 2e6
        n = int(fs * 1.0)
        x = np.exp(2j * np.pi * 123456.7 * np.arange(n) / fs).astype(np.complex64)
        ch = dsp.Channelizer(fs)
        c = ch.add('a', 120e3, 25e3)
        out = []
        for a in range(0, n, 300_001):                     # odd chunk sizes on purpose
            out.append(ch.process(x[a:a + 300_001])['a'])
        z = np.concatenate(out)[c['drop'] * 2:]
        f = dsp.fm_discriminator(z, c['out_fs'])
        self.assertLess(np.std(f), 0.5)                    # Hz
        self.assertAlmostEqual(float(np.mean(f)), 123456.7 - c['f_offset'], delta=0.5)

    def test_extract_matches_offset(self):
        fs = 1e6
        z = synth.place(fs, 0.5, [(200e3, synth.cw(fs, 0.5), 1.0)], noise_db=-40)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.c64')
            iq.save_c64(p, z, fs, 100e6)
            with iq.open_iq(p) as f:
                (y, ofs, fabs), = dsp.extract(f, [(0, 100.2e6, 25e3)]).values()
            self.assertAlmostEqual(fabs, 100.2e6, delta=10)
            self.assertLess(abs(np.mean(dsp.fm_discriminator(y[1000:], ofs))), 1.0)


class TestDetect(unittest.TestCase):
    def test_finds_signals_and_ignores_impulsive_noise(self):
        fs = 2e6
        rng = np.random.default_rng(0)
        z = synth.place(fs, 2.0, [(-300e3, synth.cw(fs, 2.0), 0.05), (400e3, synth.nfm_voice(fs, 2.0, seed=1), 0.05)],
                        noise_db=-20, seed=2)
        # wideband bursts (Wi-Fi-like) every 100 ms must not merge the band into one detection
        for t in np.arange(0.05, 2.0, 0.1):
            a = int(t * fs)
            z[a:a + 1000] += (rng.standard_normal(1000) + 1j * rng.standard_normal(1000)) * 0.5
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.c64')
            iq.save_c64(p, z, fs, 433.92e6)
            with iq.open_iq(p) as x:
                P, f, frame_s = dsp.spectrogram(x, 2048)
            dets, _ = dsp.detect(P, f, frame_s)
        freqs = sorted(round((d.f_hz - 433.92e6) / 1e3) for d in dets)
        self.assertTrue(any(abs(x + 300) < 3 for x in freqs), freqs)
        self.assertTrue(any(abs(x - 400) < 10 for x in freqs), freqs)
        self.assertTrue(all(d.bw_hz < 100e3 for d in dets), [d.bw_hz for d in dets])


class TestOccupied(unittest.TestCase):
    def test_carrier_is_narrow(self):
        fs = 50e3
        z = synth.add_noise(synth.cw(fs, 5), 20, fs, 200, seed=3)
        o = dsp.occupied(z, fs, nperseg=2048)
        self.assertLess(o['bw10_hz'], 100)
        self.assertGreater(o['line_fraction'], 0.7)


if __name__ == '__main__':
    unittest.main()
