import unittest
import numpy as np
import exp03_s05 as m


class Feasibility(unittest.TestCase):
    def test_review_rebuilds_clocks(self):
        from verify_exp03_s05 import rebuild
        # Adjacent phases independent, same phase +3h still busy.
        ticks = np.array([0, 6, 36, 72, 4020, 4032])
        mask = np.ones(len(ticks), bool)
        np.testing.assert_equal(rebuild(ticks, mask), [1, 1, 0, 1, 0, 1])

    def test_liquid_controls_never_keep_self_or_redraw(self):
        ok = np.array([[1, 1, 0], [1, 1, 1], [0, 0, 0]], bool)
        y = np.array([[1., 3., np.nan], [1., 2., np.nan], [1., 2., 3.]])
        pool, benchmark = m.controls(np.array(["A", "C", "Z"]), ["A", "B", "C"], ok, y)
        np.testing.assert_equal(pool.sum(1), [1, 2, 0])
        np.testing.assert_equal(benchmark, [3., 1.5, np.nan])
        y[0, 1] = np.nan
        frozen, changed = m.controls(np.array(["A", "C", "Z"]), ["A", "B", "C"], ok, y)
        np.testing.assert_equal(frozen, pool)
        self.assertTrue(np.isnan(changed[0]))

    def test_weights_and_empty(self):
        np.testing.assert_equal(m.ratio(np.array([5., 10.]), np.array([0, 2])),
                                [-np.inf, 5.])
        windows = m.sample(np.arange(1, 14.), np.ones(13), 4, 0, 20)
        self.assertTrue(((windows >= 2.5) & (windows <= 11.5)).all())
        self.assertEqual(m.sample(np.ones(12), np.ones(12)*2, 4, 0, 5).tolist(), [.5]*5)

    def test_decompose(self):
        parts = m.decompose({"A": (2, 1), "B": (2, 2)}, {"A": (3, 0), "C": (1, 1)})
        self.assertAlmostEqual(sum(parts.values()), -.5)
        self.assertAlmostEqual(parts["within"], -.3125)

    def test_power_is_location_invariant(self):
        n = np.arange(1, 53)
        sums = (n % 7-3)*n
        a = m.power(sums, n, 4)
        b = m.power(sums+10*n, n, 4)
        self.assertAlmostEqual(a["mde"], b["mde"])
        self.assertGreater(a["power"], .99)

    def test_fail_closed(self):
        good = [{"mde": 8, "size": .05}]
        self.assertFalse(m.feasible(good, .98, True))
        self.assertFalse(m.feasible(good, 1, False))
        self.assertFalse(m.feasible(good+[{"mde": 11, "size": .05}], 1, True))
        self.assertTrue(m.feasible(good, 1, True))
