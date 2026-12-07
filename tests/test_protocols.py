import unittest

import numpy as np

from rfscout import protocols as P


class TestProtocols(unittest.TestCase):
    def test_dmr_voice_data_are_complements(self):
        # this is why the voice/data distinction depends on polarity, and inverted twins are suppressed
        self.assertTrue(np.array_equal(P.PAT4['DMR BS voice'], -P.PAT4['DMR BS data']))
        self.assertTrue(np.array_equal(P.PAT4['DMR MS voice'], -P.PAT4['DMR MS data']))

    def test_period_fit(self):
        t = np.array([0.0, 0.42, 1.26, 2.1])
        self.assertEqual(P.period_fit(t, 0.42, 0.001), 1.0)
        rng = np.random.default_rng(0)
        self.assertLess(P.period_fit(np.sort(rng.uniform(0, 30, 10)), 0.42, 3 / 4800), 0.3)

    def test_sync_consensus_with_outlier(self):
        sync = [int(c) for c in format(0xD391, '016b')]
        rng = np.random.default_rng(1)
        rows = [np.r_[[1, 0], sync, rng.integers(0, 2, 16)] for _ in range(6)]
        rows.append(np.r_[[1, 0], rng.integers(0, 2, 32)])          # a noise "preamble"
        r = P.sync_consensus(np.array(rows, np.uint8))
        self.assertEqual(r['sync_word'][:6], '0xD391')
        self.assertIn('CC1101', r['known'])

    def test_summarize_requires_periodic_hits(self):
        res = {'fsk2': {'syncs': {'D-STAR frame sync': {'hits': 5, 'spacing_ms': 4000.0, 'period_fit': 0.2}}}}
        self.assertEqual(P.summarize(res), [])
        res['fsk2']['syncs']['D-STAR frame sync']['period_fit'] = 1.0
        self.assertEqual(P.summarize(res)[0]['protocol'], 'D-STAR')


if __name__ == '__main__':
    unittest.main()
