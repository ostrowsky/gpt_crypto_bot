import unittest

import numpy as np

import audit_swing_hold as h
from test_swing_factorial import market


class HoldTests(unittest.TestCase):
    def setUp(self):
        p = self.p = market(100)
        p["prob"] = np.zeros_like(p["c"])
        p["width"] = np.full_like(p["c"], .06)
        p["daily"] = np.arange(100) % 6 == 5
        p["c"][48:55, 1] = [110, 105, 105, 105, 105, 105, 102]

    def test_daily_confirmation_and_override(self):
        order = (1, 48, 50, "solo", 1)
        self.assertEqual(h.exit_plan(self.p, order, 80, "D"), (54, 49))
        self.p["prob"][53, 1] = .7
        self.p["c"][54, 1] = 95
        self.assertEqual(h.exit_plan(self.p, order, 80, "DM"), (55, 49))

    def test_adaptive_and_simultaneous(self):
        order = (1, 48, 50, "solo", 1)
        self.assertEqual(h.exit_plan(self.p, order, 80, "A"), (55, 49))
        self.assertEqual(h.exit_plan(self.p, order, 80, ""), (50, 49))
        self.assertEqual(h.exit_plan(self.p, order, 49, ""), (None, None))

    def test_forward_labels_obey_boundary_and_gaps(self):
        p = self.p
        p["c"][78, 2] = 110
        p["c"][67, 0] = np.nan
        p["sd"][67, 0] = np.nan
        _, y = h.context(p)
        self.assertEqual(y[48, 2], 1)
        self.assertEqual(y[47, 2], 0)
        self.assertTrue(np.isnan(y[48, 0]))
        self.assertTrue(np.isnan(y[70, 2]))

    def test_partial_cash_and_one_slot(self):
        p = self.p
        p["o"][49, 1] = 110
        p["o"][55, 1] = 120
        orders = {48: [(1, 55, 49)], 50: [(1, 60, None)]}
        result = h.account(p, orders, [(0, 80, {1})], .0015, True)
        self.assertEqual(result["tickets"], [(1, 48, 55, 49)])
        self.assertAlmostEqual(result["final"], 9000+1000*.9985/1.0015*1.175)
        self.assertEqual(result["partials"], 1)

    def test_forced_mark_does_not_resolve(self):
        p = self.p
        orders = {48: [(1, 55, 49)]}
        result = h.account(p, orders, [(0, 50, {1})], 0., True)
        self.assertEqual(result["tickets"], [(1, 48, None, 49)])
        self.assertAlmostEqual(result["final"], 10037.5)

    def test_weighted_price_and_peak_fraction(self):
        p = self.p
        p["c"][79, 1] = 120
        p["o"][80, 1] = 118
        truth = np.ones_like(p["c"], bool), {(1, 48): 0}, [(47, 79, 52)]
        p["o"][49, 1] = 105
        score = h.score(p, [(1, 48, 80, 49)], truth)
        self.assertEqual(score["full"], 0)
        p["o"][49, 1] = 112
        score = h.score(p, [(1, 48, 80, 49)], truth)
        self.assertEqual(score["full"], 1)
        self.assertEqual(score["peak_units"], .75)

    def test_cash_regime_uses_prior_close(self):
        p = self.p
        p["c"][47, :] = 105
        _, _ = h.context(p)
        self.assertTrue(p["regime"][47])
        self.assertFalse(p["regime"][48])

    def test_feature_prefix_excludes_future_and_current_day_from_width(self):
        p = self.p
        p["ma"][:] = 90
        p["c"][72, 1] = 120
        features, _ = h.context(p)
        previous = p["width"].copy()
        p["c"][83:, 1] = 150
        p["volume"][83:, 1] = 500
        updated, _ = h.context(p)
        np.testing.assert_array_equal(features[:83], updated[:83])
        np.testing.assert_array_equal(previous[:84], p["width"][:84])

    def test_all_combinations_and_no_double_sale(self):
        self.assertEqual(len(set(h.ARMS)), 32)
        self.assertIn("DAMCP", h.ARMS)
        p = self.p
        p["c"][48, 1] = 125
        p["c"][49, 1] = 119
        exit_at, partial = h.exit_plan(p, (1, 48, None, "market", 1), 55, "")
        self.assertEqual((exit_at, partial), (50, 49))
        orders = {48: [(1, exit_at, partial)], 50: [(1, None, None)]}
        row = h.account(p, orders, [(0, 55, {1})], 0., True)
        self.assertEqual(len(row["tickets"]), 1)
        self.assertEqual(row["partials"], 1)
        self.assertEqual(row["busy"], 1)
