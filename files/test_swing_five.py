import unittest

import numpy as np

import audit_swing_five as f


class FiveTest(unittest.TestCase):
    def test_flow_excludes_trigger_candle(self):
        q = np.ones(44)*100
        q[36:42] = 200
        count = np.ones(44)*10
        buy = q*.53
        buy[42:] = 0
        self.assertEqual(f.flow(q, count, buy, 42), (.53, 2.))
        q[12] = np.nan
        self.assertIsNone(f.flow(q, count, buy, 42))

    def test_positioning_ignores_later_ticks(self):
        t = 100*f.HOUR
        oi = {t-300000: 101, t-300000-4*f.HOUR: 100, t: 80}
        funding = np.array([[t-8*f.HOUR, .0001], [t, .002]])
        change, rate = f.position(t, oi, funding)
        self.assertAlmostEqual(change, .01)
        self.assertEqual(rate, .0001)
        del oi[t-300000]
        change, rate = f.position(t, oi, funding)
        self.assertIsNone(change)
        self.assertEqual(rate, .0001)
        self.assertEqual(f.position(t+6*f.HOUR, oi, funding[:1]), (None, None))

    def test_regime_requires_coverage_and_change(self):
        self.assertEqual(f.regime(.23, .35, .4, .65, 20), (True, True))
        self.assertEqual(f.regime(.23, .35, .4, .65, 19), (None, None))
        self.assertEqual(f.regime(.63, .8, .55, .65, 30), (False, False))

    def test_decision_indices_exclude_fill_and_cancel_at_support(self):
        self.assertEqual(f.delays([100, 101, 102, 99, 100], 98, 2), (4, 2, 1))
        self.assertEqual(f.delays([100, 98, 102, 103], 98, 2), (None, None, None))
        self.assertEqual(f.delays([100, 99, np.nan, 101, 102], 95, 2), (None, None, None))
        self.assertEqual(f.delays([100]*7+[102, 103], 98, 2), (None, None, None))

    def test_delay_can_lose_early_credit_and_requires_own_exit(self):
        c = np.array([100., 101., 102., 106., 101., 108.])[:, None]
        p = dict(c=c, o=c+.1, atr=np.ones_like(c), sd=c*0+.1)
        result = f.replay_delays(p, [(0, 1, 4)], [[2]], 0, 6)
        self.assertEqual(result[0], [(0, 3, 5)])
        self.assertFalse(f.a.hit((0, 4, 2), 100, 120, 3, 5, 102, 119)[0])


if __name__ == "__main__":
    unittest.main()
