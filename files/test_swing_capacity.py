import unittest

import numpy as np

import audit_swing_capacity as t


class CapacityTests(unittest.TestCase):
    def setUp(self):
        self.p = {k: np.full(60, v, float) for k, v in
                  dict(o=100, c=100, h=101, l=99, v=1, atr=1, sd=.02).items()}
        self.prices = {s: (0, np.full(20, 100.), np.full(20, 100.), np.zeros(20))
                       for s in "ABCDEFGHIJKL"}

    @staticmethod
    def ticket(sym, e=1, score=0., keep=True):
        return (e, 0, sym, 15, 15, 18, 0, 0, score, [], keep)

    def test_prefix(self):
        self.p["c"][20:28] = np.arange(100, 108)
        x, votes = t.indicators(self.p)
        for k in self.p:
            self.p[k][28:] *= 2
        y, later = t.indicators(self.p)
        np.testing.assert_array_equal(x[:28], y[:28])
        np.testing.assert_array_equal(votes[votes < 28], later[later < 28])

    def test_ranking_resets_and_filters_first(self):
        rows = [self.ticket("A", score=5, keep=False), self.ticket("B", score=1),
                self.ticket("C", score=0), self.ticket("D", score=3), self.ticket("E", 2)]
        self.assertEqual([v[2] for v in t.select(rows, "A")[1]], ["A", "D", "E"])
        self.assertEqual([v[2] for v in t.select(rows, "AE")[1]], ["D", "B", "E"])
        self.assertEqual(t.select(rows, "")[1], rows)

    def test_grade_unknown_and_boundaries(self):
        self.assertEqual(t.grade(None, 5, 15, 100, 110), (-1, 0))
        self.assertEqual(t.grade([12, 108], 15, 15, 100, None), (-1, 0))
        self.assertEqual(t.grade([12, 108], 6, 15, 100, 112), (1, 12))
        self.assertEqual(t.grade([12, 108], 7, 15, 100, 108), (3, 12))
        self.assertEqual(t.grade([12, 108], 7, 15, 100, 107), (2, 12))

    def test_exhaustion_only_near_armed_peak_and_next_open(self):
        p = self.p
        p["c"][25:29] = [105, 111, 103, 110]
        votes = np.array([24, 25, 27, 28])
        self.assertEqual(t.exhaustion(p, 25, 42, votes), 29)
        self.assertEqual(t.exhaustion(p, 25, 28, votes), 28)

    def test_rotation_has_age_margin_loss_and_one_swap_limit(self):
        pool = [self.ticket(s) for s in "ABCDEFGHIJ"]
        for s in "AB":
            self.prices[s][2][5:7] = 99
            self.prices[s][3][6:8] = -.5
        self.prices["A"][1][7] = 97
        orders = pool+[self.ticket("K", 6, 1), self.ticket("K", 7, .5), self.ticket("L", 7, 1)]
        base, _ = t.account(orders, self.prices, 0, 18, False, t.a.COST)
        port, fills = t.account(orders, self.prices, 0, 18, True, t.a.COST)
        self.assertEqual(port["swaps"], 1)
        self.assertEqual(fills[0][4], 7)
        self.assertEqual(fills[-1][2], "K")
        self.assertEqual(len(fills), 11)
        self.assertLess(port["net"], base["net"])
        self.assertEqual(pool[0][4], 15)

    def test_rotation_regrades_old_sale_and_stress_ticks(self):
        orders = [self.ticket(s) for s in "ABCDEFGHIJ"]
        orders[0] = (*orders[0][:9], [6, 106], True)
        orders.append(self.ticket("K", 7, .6))
        self.prices["A"][2][6] = 99
        self.prices["A"][3][7] = -.5
        self.prices["A"][1][7] = 110
        p, fills = t.account(orders, self.prices, 0, 18, True, .003)
        q, _ = t.account(orders, self.prices, 0, 18, True, .003, ledger=False)
        self.assertEqual(p["net"], q["net"])
        self.assertEqual(fills[0][6:], (3, 6))

    def test_delayed_watch_is_not_an_entry(self):
        variant = [1., 10, 8, []]
        rows = [[1, 0, "A", 15, True, variant], [2, 0, "B", 15, True, variant, variant]]
        confirmed = t.proposals(rows, self.prices, 3, True)
        self.assertEqual(len(confirmed), 1)
        self.assertEqual(confirmed[0][:5], (5, 0, "B", 8, 8))

    def test_per_scan_control_collapses_same_peak(self):
        v = list(self.ticket("A"))
        v[6:8] = 3, 14
        controls = t.random_control([v, v, self.ticket("B")], [v], np.arange(20))
        self.assertAlmostEqual(controls["full"], 2/3)
        self.assertEqual(controls["known"], 1)

    def test_early_dispositions_are_unique_and_prefer_full_sale(self):
        rows = [[1, 0, sym, 40, False, False, False, [[x, g, 14]], None]
                for sym, x, g in [("A", 3, 1), ("A", 15, 3), ("B", 5, 1),
                                  ("C", 28, 1), ("D", 14, 2), ("E", 7, -1)]]
        self.assertEqual(t.missed_exits(rows, False),
                         dict(before=1, after=1, insufficient=1, captured=1))
        self.assertFalse(t.missed_exits(rows, True))

    def test_notice_only_does_not_promote_portfolio(self):
        base = dict(known=120, full=5, precision=5/120, dd=.1, net=.3, stress=.2, gap_loss=.2)
        row = dict(portfolio=base, visible=dict(known=150, full=10, precision=10/150))
        sample = dict(arms=dict(base=row, C=row), btc=.1)
        results = dict(validation=sample, test=sample)
        self.assertEqual(t.screen(results, "C"), dict(timing=True, funded=False, economic=False))
        self.assertEqual(len(t.r.KEYS), 32)
