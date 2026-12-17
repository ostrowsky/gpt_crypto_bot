import unittest

import numpy as np

import audit_swing_lifecycle as t


class LifeCycleTests(unittest.TestCase):
    def setUp(self):
        self.p = {k: np.full(120, v, float) for k, v in
                  dict(o=100, c=100, l=99, h=101, v=1, atr=1, sd=.02).items()}
        self.p["t"] = t.m.BOUND[-1]+np.arange(120)

    def test_label_resolution_matches_every_prefix(self):
        rng = np.random.default_rng(782)
        c = np.exp(np.cumsum(rng.normal(.003, .02, 300)))
        sd = rng.uniform(.01, .06, len(c))
        resolved = t.resolution(c, sd)
        for i in range(len(c)):
            low = t.a.swings(c[:i+1], sd[:i+1])[1]
            np.testing.assert_array_equal((resolved >= 0) & (resolved <= i), np.arange(len(c)) <= low)

    def test_watch_confirmation_needs_three_closed_bars(self):
        p = self.p
        p["c"][50:53] = [101, 99, 102]
        self.assertFalse(t.confirmed(p, 50))
        p["l"][52] = 100
        self.assertTrue(t.confirmed(p, 50))
        first = t.post_entry(p, 50, [])
        p["c"][53:] = 50
        self.assertTrue(t.confirmed(p, 50))
        np.testing.assert_array_equal(first, t.post_entry(p, 50, []))

    def test_four_day_label(self):
        self.p["c"][[55, 61, 67, 73]] = [101, 99, 101, 104]
        self.assertEqual(t.sustained(self.p, 50), 1)
        self.p["c"][55] = 99
        self.assertEqual(t.sustained(self.p, 50), 0)

    def test_horizon_training_respects_boundary(self):
        p = self.p
        p["t"] -= 60
        p["state"] = np.zeros(120, int)
        p["c"] += np.arange(120)
        counts = np.zeros((4, 8, 2, 96))
        t.count_states(p, 0, counts)
        for i, n in enumerate(t.DAYS):
            self.assertEqual(counts[i, 6, 0, 0], 60-n*6)
            self.assertEqual(counts[i, 6, 1, 0], 60-n*6)
            self.assertEqual(counts[i, 7, 0, 0], 60)
        p["c"][60:] = 0.1
        check = np.zeros_like(counts)
        t.count_states(p, 0, check)
        np.testing.assert_array_equal(counts[:, :7], check[:, :7])

    def test_families_have_precedence(self):
        for f, expected in [([.03, 0, 2, -4], 0), ([.04, 0, 2, -4], 1),
                            ([.04, 0, 1, -1], 2), ([.04, 0, .2, -1], 3)]:
            self.assertEqual(t.family(f), expected)

    def test_stops_use_next_open_and_earliest_wins(self):
        p = self.p
        p["c"][50:55] = [101, 102, 103, 105, 101]
        weak = np.ones(120, bool)
        feat = t.r.entry_features(p, 50)
        model = {2024: ((np.zeros(10), np.ones(10), np.r_[-3., np.zeros(10)]), .5)}
        stops = t.sales(p, 50, feat, model, weak)
        self.assertEqual(stops[0], t.w.exits(p, 50, 120)[0])
        self.assertEqual(stops[1], 53)
        self.assertEqual(stops[2], 54)
        self.assertEqual(stops[3], 53)
        self.assertEqual(stops[7], 53)
        self.assertEqual(t.sales(p, 50, feat, {}, weak)[1], stops[0])

    def test_cutoff_excludes_sale_at_unavailable_open(self):
        out = t.grade_paths(self.p, 50, [60, 61, 62], 61, {}, 60)
        self.assertEqual(out, [(10, 0, 0), (11, -1, 0), (11, -1, 0)])

    def test_filters_and_counterfactual_prices(self):
        before = [[6, 3, 22]]*8
        after = [[7, 0, 0]]*8
        rows = [[10, 1, "A", 50, .2, True, True, before, after],
                [10, 1, "B", 50, .3, True, False, before, after],
                [10, 0, "C", 50, .1, False, True, before, after],
                [10, 0, "D", 12, .4, True, False, before, None]]
        pool, chosen = t.orders_for(rows, "ABCDE")
        self.assertEqual(len(pool), 3)
        self.assertEqual(len(chosen), 1)
        self.assertEqual(chosen[0], (13, (-.2, 1), "A", 20, 20, 50, 0, 0))
        self.assertEqual([v[2] for v in t.orders_for(rows, "E")[1]], ["D", "B", "A"])
        self.assertEqual(len(t.r.KEYS), 32)

    def test_no_two_positions_in_one_symbol_and_stressed_gap(self):
        prices = {"X": (np.ones(30), np.ones(30))}
        tickets = [(1, 0, "X", 7, 7, 7, -1, 0), (3, 0, "X", 7, 7, 7, -1, 0)]
        book, fills, _ = t.m.fixed(tickets, prices, 0, 10)
        self.assertEqual(len(fills), 1)
        self.assertEqual(book["interrupted"], 1)
        self.assertLess(book["gap_loss"], book["stress"])

    def test_control_and_both_late_windows_required(self):
        ref = dict(known=100, full=3, precision=.03, net=.2, stress=.1, gap_loss=.1)
        port = dict(known=100, full=5, precision=.05, net=.3, stress=.2, gap_loss=.2, dd=.2)
        row = dict(portfolio=port, precision=.03, random=.04)
        sample = dict(arms=dict(base=dict(portfolio=ref), B=row), btc=.1)
        z = dict(validation=sample, test=sample)
        self.assertEqual(t.verdict(z, "B"), "reject")
        row["random"] = .01
        self.assertEqual(t.verdict(z, "B"), "economic_shadow")
        port["known"] = 99
        self.assertEqual(t.verdict(z, "B"), "unknown")
