import unittest
import numpy as np
import pandas as pd
import audit_p6_quality as q


class QualityTests(unittest.TestCase):
    def test_closed_only(self):
        bars = np.ones((50, 5))
        bars[:, 0] = np.arange(50)
        bars[:, 4] = 1.1
        market, volume = np.zeros(50), np.ones(50)
        result = q.features(bars, market, volume, 42)
        bars[42:] = np.nan
        market[42:] = volume[42:] = np.nan
        np.testing.assert_allclose(q.features(bars, market, volume, 42), result)
        np.testing.assert_allclose(result, [1, 42*np.log(1.1), 0, 0, 1])

    def test_volume_direction_and_zero(self):
        bars = np.ones((42, 5))
        bars[-1, 4] = .5
        v = np.zeros(42)
        self.assertEqual(q.features(bars, v, v, 42)[-1], 0)
        self.assertAlmostEqual(q.features(bars, v, v+1, 42)[-1], -1/6)

    def test_ranks_ignore_labels(self):
        g = pd.DataFrame(dict(lead=[0]*3, price=[0]*3, hit=[1, 0, 0]))
        for name in "ABCDE":
            g[name] = [0, 2, 1]
        ranks = q.rank(g)
        g.hit = 0
        for key in q.RULES:
            np.testing.assert_equal(q.rank(g)[key], ranks[key])
            np.testing.assert_equal(q.s.weights(ranks[key]), [0, .5, .5])

    def test_joint_signs(self):
        x = np.ones((12, 1))
        self.assertEqual(q.adjusted(x)[0], q.adjusted(np.tile(x, (1, 12)))[0])
        self.assertEqual(q.adjusted(x*0)[0], 1)
        self.assertEqual(q.adjusted(-x)[0], 1)
