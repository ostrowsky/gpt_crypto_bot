"""Timing, censoring and denominator tests for P6 entry research."""
import unittest
from unittest.mock import patch

import numpy as np

import audit_p6_entry as e


class EntryReplay(unittest.TestCase):
    def setUp(self):
        self.rows = np.zeros((3, 14))
        self.rows[:, e.T] = 20
        self.rows[:, e.BUY] = 100
        self.rows[:, e.LIMIT] = 40
        self.rows[:, e.READY] = [-1, 35, 37]
        self.rows[:, e.PEAK] = [0, 25, 25]
        self.rows[:, e.FLOOR] = [0, 120, 120]
        self.rows[:, e.EASY] = 26
        self.rows[:, e.ADV] = [30, 35, 36]
        self.flags = np.array([False, True, True])
        self.extra = np.array([False, False, True])

    def test_features_cannot_use_buy_bar(self):
        p = {k: np.linspace(1., 2., 65) for k in ("c", "h", "l", "v", "sd", "atr")}
        before = e.inputs(p, 60, 54, 2)
        for col in p.values():
            col[60:] = np.nan
        self.assertEqual(len(before), len(e.FEATURES))
        self.assertEqual(before, e.inputs(p, 60, 54, 2))

    def test_recoveries_have_no_future_p6_veto(self):
        c = np.exp(np.arange(20)*.01)
        p = dict(c=c, l=c, sd=np.full(20, .1))
        low = np.zeros(20, int)
        self.assertEqual(list(e.recoveries(p, low, 3, {5})), [4])
        self.assertEqual(list(e.recoveries(p, low, 3, {4})), [10])

    def test_one_extension_and_guard(self):
        p = dict(o=np.full(50, 100.), c=np.full(50, 110.), sd=np.full(50, .05))
        self.assertEqual(e.extend(p, 4, 8, {}), 8)
        self.assertEqual(e.extend(p, 4, 8, {8}), 26)
        p["c"][9] = 130.
        self.assertEqual(e.extend(p, 4, 8, {8}), 10)
        p["c"][7] = 99.
        self.assertEqual(e.extend(p, 4, 8, {8}), 8)

    def test_censor_late_extensions(self):
        p = dict(o=np.full(10, 100.), c=np.full(10, 110.), sd=np.full(10, .05))
        self.assertEqual(e.extend(p, 4, 8, {8}), 10)

    def test_unresolved_entries_and_delayed_d_label(self):
        hits = np.zeros((3, 5), bool)
        hits[:, 2] = True
        ok, d = e.trainable(self.rows, 35, hits)
        np.testing.assert_array_equal(ok, [False, True, False])
        self.assertFalse(d.any())
        self.assertTrue(e.trainable(self.rows, 36, hits)[1][1])
        self.rows[1, e.B] = 1
        self.assertFalse(e.trainable(self.rows, 36, hits)[1][1])

    def test_cycle_clock_and_price_threshold(self):
        for x, sale, success in [(32, 120, True), (33, 120, False), (26, 119, False)]:
            hit = e.wins(self.rows, np.full((3, 1), x), np.full((3, 1), sale))
            np.testing.assert_array_equal(hit[:, 0], self.flags & success)

    def test_filter_union_and_missing(self):
        score = np.array([.20, -1., .3])
        for key, idx in [("A", [0]), ("C", [1]), ("AC", [0, 1]), ("AB", [0, 2]), ("ABCDE", [0, 1, 2])]:
            np.testing.assert_array_equal(np.flatnonzero(e.select(key, self.extra, score, self.flags)), idx)

    def test_sale_policy_is_orthogonal(self):
        score = np.array([-1., .50, .49])
        np.testing.assert_array_equal(e.policy("ABCDE", score, self.flags), [1, 4, 3])
        for key in e.r.KEYS:
            self.assertTrue(np.array_equal(e.select(key, self.extra, score, self.flags),
                                           e.select(key+"DE", self.extra, score, self.flags)))

    def test_identical_peaks_not_duplicates_in_coverage(self):
        q = e.entries(~self.extra | self.flags, self.flags, self.flags, np.array([0, 25, 25]),
                      np.array([0., 1.6, 1.3]), 2, {30})
        self.assertEqual((q["unknown"], q["early"], q["unique"], q["new"], q["lost"]), (1, 2, 1, 1, 1))
        self.assertEqual(q["coverage"], .5)
        self.assertEqual((q["hits30"], q["hits60"]), (2, 1))

    def test_control_matches_source_excludes_unknowns(self):
        q = e.control(np.ones(3, bool), self.flags, self.flags, self.extra, np.array([0, 0, 1]))
        self.assertEqual(q["random_known"], 1.5)
        self.assertAlmostEqual(q["random_precision"], 2/3)

    def test_unavailable_fixed_horizon(self):
        with patch.object(e.cap, "market", return_value={"X": (0, np.full(40, 100.), None, None)}):
            self.assertTrue(np.isnan(e.fixed_returns(self.rows, ["X"], 20)).all())
            self.assertTrue((e.fixed_returns(self.rows, ["X"], 19) < 0).all())

    def test_retention_and_exit_gates_both_required(self):
        ref = dict(unique=100, precision=.15, cycles=30)
        q = dict(known=500, precision=.22, random_precision=.16, unique=89, cycles=31,
                 capture=.6, reference=.6, common=50)
        arms = dict(simple=ref, A=ref, AD=q)
        self.assertFalse(e.gate(arms, "AD")["passed"])
        q["unique"] = 90
        self.assertTrue(e.gate(arms, "AD")["passed"])
        q["capture"] = .59
        self.assertFalse(e.gate(arms, "AD")["passed"])


if __name__ == "__main__":
    unittest.main()
