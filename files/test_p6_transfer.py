import unittest
import numpy as np

import audit_aw_selection as a
import audit_p6_transfer as m
from audit_aw_calendar import calendar, costs


class AWSelectionTests(unittest.TestCase):
    def test_overlap_and_cooldown_are_independent(self):
        args = [0, 2, 6, 7], [0]*4, [2, 10, 7, 9]
        np.testing.assert_equal(a.accept(*args, True, False), [1, 1, 0, 0])
        np.testing.assert_equal(a.accept(*args, False, True), [1, 0, 1, 0])
        np.testing.assert_equal(a.accept(*args, True, True), [1, 0, 1, 0])

    def test_sale_first_and_no_retroactive_admission(self):
        args = [0, 1, 1, 2], [0, 1, 2, 3], [2, 5, 6, 7]
        np.testing.assert_equal(a.accept(*args, True, True, 2), [1, 1, 0, 1])

    def test_adaptive_weight(self):
        self.assertAlmostEqual(a.fraction(.04, 0., .25, "aw"), .08)
        self.assertAlmostEqual(a.fraction(.04, .01, .25, "no_corr"), .125)
        self.assertAlmostEqual(a.fraction(.02, .02, 0., "aw"), .16)
        self.assertAlmostEqual(a.fraction(.1, 0., 1., "aw"), .04)
        self.assertAlmostEqual(a.fraction(.02, 0., 0., "no_vol"), .10)
        self.assertAlmostEqual(a.fraction(.04, .01, 0., "no_margin"), .10)

    def test_same_clock_does_not_look_ahead(self):
        p = dict(o=np.ones((200, 3)), c=np.ones((200, 3)))
        events = [(95, np.array([0, 1])), (101, np.array([2]))]
        d = dict(rows=[[95, 0, "a", 0, 101, 200, 1, 97, 0],
                       [95, 1, "b", 0, 120, 200, 0, 0, 0],
                       [101, 0, "a", 0, 121, 200, 0, 0, 0]], events=events, panel=p,
                 symbol=np.array([0, 1, 0]), buy=np.ones(3), sd=np.full(3, .04),
                 gross=np.array([2., 1., 1.]), cache={}, origin=0)
        paid, reasons, load = a.account(d, "fixed")
        np.testing.assert_equal(load, [0, 1, 1])
        np.testing.assert_allclose(paid[:2], 1000.)
        self.assertGreater(paid[2], 1000)
        self.assertEqual(reasons[2], "filled")
        d["gross"][1] = 20
        np.testing.assert_equal(a.account(d, "fixed")[0], paid)

    def test_unique_peaks_distinct_from_signal_precision(self):
        d = dict(rows=[[0, 0, "a", 1, 1, 5, 3, 4]]*3, net=np.array([.1, .1, np.nan]),
                 grade=np.array([3, 3, -1]))
        r = a.score(d, np.ones(3, bool))
        self.assertEqual((r["early"], r["known"], r["peaks"], r["cycles"], r["sold"]), (2, 2, 1, 1, 2))

    def test_stress_charges_each_side_once(self):
        base = np.array([1., 1.25, .70])
        net = base*.9985/1.0015-1
        np.testing.assert_allclose(costs(net), base*.997/1.003-1)

    def test_common_clock_ignores_current_starts(self):
        levels = calendar([(2, 5), (3, 4), (4, 6)], 2, [[0, 7, []]], 8)
        np.testing.assert_equal(levels, [-1, -1, 0, 1, 1, 1, 0, -1])


class TransferTests(unittest.TestCase):
    def test_joint_schedule_not_intersection(self):
        args = [0, 1, 6], [0]*3, [1, 9, 10]
        n, h, nh = (m.support(*args, *z) for z in ((True, False), (False, True), (True, True)))
        self.assertFalse((n & h)[2])
        self.assertTrue(nh[2])
        np.testing.assert_equal(m.choose(dict(N=n, H=h, NH=nh), "NH")[1], nh)

    def test_rank_on_distinct_symbols(self):
        stamp = np.array([1, 1, 1, 1, 2])
        np.testing.assert_equal(m.leaders(stamp, np.array([2, 2, 4, 5, 6])), [1, 0, 1, 0, 1])

    def test_prior_only(self):
        values = np.arange(185)
        h = m.history(values)
        self.assertTrue(np.isnan(h[179]))
        self.assertEqual(h[180], 89.5)
        values[180:] = 10000
        self.assertEqual(m.history(values)[180], 89.5)

    def test_load_counts_distinct_prior_holdings(self):
        stamp = np.array([1, 1, 2, 3, 8])
        active, _, count, _ = m.pressure(stamp, np.arange(5), np.array([3, 10, 4, 9, 10]),
                                           np.ones(5, bool), 0)
        np.testing.assert_equal(active, [0, 0, 2, 2, 2])
        np.testing.assert_equal(count, [0, 0, 2, 3, 2])

    def test_no_capacity_cutoff(self):
        stamp = np.ones(350, int)
        keep = m.support(stamp, np.arange(350), stamp+10, True, True)
        self.assertTrue(keep.all())

    def test_closed_returns_only(self):
        close = np.tile(np.exp(np.sin(np.arange(120))), (3, 1))
        args = np.array([90, 90, 91, 92]), np.array([0, 1, 2, 2]), np.array([92, 92, 93, 94])
        live = np.array([True, True, True, False])
        corr = m.correlations(*args, live, close, 0)
        np.testing.assert_allclose(corr, [0, 0, 1, 0])
        close[:, 91:] = np.nan
        np.testing.assert_allclose(m.correlations(*args, live, close, 0), corr)
        close[0, 90] = np.nan
        self.assertTrue(np.isnan(m.correlations(*args, live, close, 0)[2]))

    def test_missing_coverage(self):
        valid, high = m.choose(dict(N=np.ones(3), K=np.array([-1, 0, 1])), "NK")
        np.testing.assert_equal(valid, [0, 1, 1])
        np.testing.assert_equal(high, [0, 0, 1])
        self.assertEqual(len(set(m.KEYS)), 66)

    def test_zero_is_not_positive(self):
        base = dict(non_early_mean=-.02, **{k: 100 for k in m.prev.SETS})
        pick = dict(sold=100, mean=0., precision=.14, non_early_mean=-.01,
                    **{"keep_"+k: 94 for k in m.prev.SETS})
        ctrl = dict(precision=.1, precision_low=.01, mean_low=-.01)
        self.assertEqual(m.gate(pick, base, base, ctrl), ("FAIL", "FAIL", False))
        pick["mean"] = .01
        self.assertEqual(m.gate(pick, base, base, ctrl), ("PASS", "FAIL", False))
        pick["sold"] = 99
        self.assertEqual(m.gate(pick, base, base, ctrl)[0], "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
