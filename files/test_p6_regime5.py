import unittest
import numpy as np
import audit_p6_regime5 as m


class RegimeFiveTests(unittest.TestCase):
    def test_market_bits(self):
        c = np.ones((181, 25))
        c[-42:] = np.linspace(1, 2, 42)[:, None]
        c[-1, 2:] += 1
        v = np.ones((84, 25))
        v[42:] *= 2
        np.testing.assert_equal(m.bits(c, v, 0, 1), np.ones(8))
        c[:1, 1:] = np.nan
        self.assertTrue(np.isnan(m.bits(c, v, 0, 1)).all())

    def test_pair_average(self):
        a = np.random.default_rng(4).normal(size=(42, 20))
        self.assertAlmostEqual(m.correlation(a), np.corrcoef(a.T)[np.triu_indices(20, 1)].mean())

    def test_weekly_purge(self):
        t = np.arange(21)*42
        flags = np.zeros((21, 8))
        y = np.zeros(21, int)
        y[-1] = 1
        p, _ = m.forecast(t[-1]+42, t, y, flags, flags[0])
        self.assertAlmostEqual(p[0], 21/24)
        self.assertIsNone(m.forecast(t[-1], t, y, flags, flags[0])[0])
        self.assertIsNone(m.forecast(999, t//2, y, flags, flags[0])[0])

    def test_abstain_without_future(self):
        t = np.arange(22)*42
        flags = np.ones((22, 8))
        y = np.arange(22)%4
        net = np.ones((22, 5))
        net[:20, 4] = 2
        net[20:, 1] = 200
        picks, scores = m.choose(21, t, y, flags, t+42, net)
        self.assertEqual(picks["all"], -1)
        self.assertEqual(picks["prob"], 4)
        self.assertAlmostEqual(scores[0], .25)
        y[-1] = 3
        self.assertEqual(picks, m.choose(21, t, y, flags, t+42, net)[0])
