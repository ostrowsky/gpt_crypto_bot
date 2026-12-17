import unittest

import numpy as np

import audit_swing_transition as t


class TransitionTests(unittest.TestCase):
    def setUp(self):
        self.p = {k: np.full(130, v, float) for k, v in
                  dict(o=100, c=100, h=101, l=99, v=1, sd=.02, atr=1).items()}
        self.p["t"] = t.m.BOUND[-1]+np.arange(130)

    def test_flags_boundaries(self):
        self.assertEqual(t.detect(-1, 1, -1, .1, .99, .1, .51, .5, .1, 0), 7)
        self.assertEqual(t.detect(-1, 1, -.99, .1, 1, .1, .51, .5, .1, .1), 0)
        self.assertEqual(t.detect(-1, 1, -1, .1, .99, .1, .5, .49, .1, 0), 1)

    def test_feature_prefix(self):
        p = self.p
        last = p["t"][-1]
        common, btc = np.zeros((last+1, 2)), np.ones(last+1)
        p["c"][59] = 102
        first, x = t.entry(p, 60, common, btc)
        common[p["t"][60]:] = 10
        btc[p["t"][60]:] = 5
        for k in ("o", "c", "v", "l", "h", "sd"):
            p[k][60:] = 80
        second, y = t.entry(p, 60, common, btc)
        self.assertEqual(first, second)
        np.testing.assert_array_equal(x, y)

    def test_horizons_no_future_across_gap(self):
        self.p["c"][[77, 119]] = 104
        self.assertEqual(t.targets(self.p, 60, 120), [1, 0, 1])
        self.assertTrue(np.isnan(t.targets(self.p, 60, 119)[2]))

    def test_freeze_at_january_and_missing_scores(self):
        end = t.m.BOUND[-1]
        self.assertEqual([t.year_for(v) for v in (end-1, end, end+8000)], [2023, 2024, 2024])
        self.assertFalse(t.admit(end, [1], [], {}))
        self.assertFalse(t.admit(end, [np.nan], [], {2024: .2}))

    def test_armed_at_next_open_and_original_deadline(self):
        self.p["c"][65] = 109
        model = {2024: ((np.zeros(7), np.ones(7), np.r_[-2., np.zeros(7)]), .5)}
        self.assertEqual(t.sell(self.p, 60, 80, 90, model), 66)
        self.assertEqual(t.sell(self.p, 60, 64, 90, model), 64)
        self.assertEqual(t.sell(self.p, 60, 80, 90, {}), 80)
        self.p["c"][66:] = 500
        self.assertEqual(t.sell(self.p, 60, 80, 90, model), 66)

    def test_union_and_independent_accounts(self):
        rows = [(True, 0, False), (False, 1, False), (False, 3, True), (False, 0, True)]
        self.assertEqual(t.select(rows, "", True), rows[:1])
        self.assertEqual(t.select(rows, "AB", True), rows[:3])
        self.assertEqual(t.select(rows, "ABCDE", True), rows[2:3])
        self.assertEqual(t.select(rows[1:], "E", False), rows[1:])
        self.assertEqual(t.select(rows[1:], "D", False), rows[2:])
        self.assertEqual(len(t.r.KEYS), 32)

    def test_control_deduplicates_across_strata(self):
        rows = [(core, 1, True, [i, 0, "X", 8, 8, 10, grade, 7])
                for i, (core, grade) in enumerate([(True, 3), (True, 0), (False, 3), (False, -1)])]
        months = [1]*4
        counts = t.strata(rows, months, 3)
        self.assertEqual(t.control(rows[::2], months, counts), (.75, 1.5))

    def test_control_keeps_aw_and_same_monthly_draw_counts(self):
        rows = [(i == 0, flag, False, [i, 0, "X"], None)
                for i, flag in enumerate([0, 1, 1, 0, 1, 0, 0])]
        months = [0, 1, 1, 1, 2, 2, 3]
        orders = t.random_orders(rows, months, np.random.default_rng(17))
        self.assertEqual([months[v[0]] for v in orders], [0, 1, 1, 2])
        self.assertEqual(len(set(v[0] for v in orders)), 4)

    def test_supplemental_never_displaces_existing_alerts(self):
        watch = [[1, 0, "A", 8, 8, 30, 3, 10]]
        turns = [[2, 0, "A", 7, 7, 30, 3, 10], [3, 0, "B", 9, 9, 30, 3, 11]]
        result = t.supplemental([], watch, turns)
        self.assertEqual(result["both"]["additional"]["entries"], 1)
        self.assertEqual(result["both"]["full"], 2)
        self.assertEqual(result["quiet"]["full"], 1)

    def test_verdict_rejects_a_single_weak_window(self):
        base = dict(known=100, full=3, precision=.03, net=.2, stress=.1, gap_loss=.1)
        better = dict(known=120, full=6, precision=.05, net=.3, stress=.2, gap_loss=.2, dd=.2)
        def sample(random):
            return dict(btc=.1, arms=dict(base=dict(portfolio=base),
                        A=dict(portfolio=better, precision=.04, random=random)))
        results = dict(validation=sample(.02), test=sample(.05))
        self.assertEqual(t.verdict(results, "A"), "reject")
        results["test"] = sample(.03)
        self.assertEqual(t.verdict(results, "A"), "economic_shadow")
        better["known"] = 99
        self.assertEqual(t.verdict(results, "A"), "unknown")
