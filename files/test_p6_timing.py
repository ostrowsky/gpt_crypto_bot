"""Focused tests for time alignment, competing barriers and adaptive entry."""
from unittest.mock import patch
import unittest

import numpy as np

import audit_p6_timing as t


class TimingTest(unittest.TestCase):
    def setUp(self):
        self.rank = np.array([[.9, .1, .8, .2, .3], [.1, .2, .9, .9, .9],
                              [.7, .1, .2, .2, .3], [.7, .8, .8, .9, .9]])
        self.valid = np.ones_like(self.rank, bool)
        self.confirm = np.tile([False, True, False, True, True], (4, 1))

    def plan(self, f=False, a=False):
        return t.decide(self.rank, self.valid, self.confirm, f, a)

    def test_static_initial_and_confirmation(self):
        np.testing.assert_array_equal(self.plan(), [0, -1, 0, 0])
        np.testing.assert_array_equal(self.plan(True), [1, -1, 1, 1])

    def test_promotion_and_demotion(self):
        np.testing.assert_array_equal(self.plan(a=True), [0, 2, -1, 1])
        np.testing.assert_array_equal(self.plan(True, True), [-1, 3, -1, 1])

    def test_cannot_select_missing_or_later_bar(self):
        self.valid[1, 3:] = False
        self.assertEqual(self.plan(True, True)[1], -1)
        self.rank[3, 2:] = np.nan
        self.assertEqual(self.plan(True, True)[3], 1)

    def test_exclusive_first_entry_and_factorial(self):
        desc = np.zeros((4, 5, 9))
        desc[:, :, t.CONFIRM] = self.confirm
        rules = t.strategies(dict(slots=self.valid, desc=desc), np.tile(self.rank, (8, 1, 1)))
        self.assertEqual(len(rules), 49)
        np.testing.assert_array_equal(rules["raw_confirm8"], [-1]*4)
        np.testing.assert_array_equal(rules["H_wait24"], [4, -1, 4, 4])
        np.testing.assert_array_equal(rules["CRFMA"], self.plan(True, True))

    def test_confirmation_includes_guard(self):
        self.assertTrue(t.confirmation(np.array([98., 101.]), 100., .05))
        self.assertFalse(t.confirmation(np.array([100., 94., 108.]), 100., .05))
        self.assertFalse(t.confirmation(np.array([100., 108., 104.]), 100., .05))

    def test_orders_of_competing_barriers(self):
        rel = np.ones((3, 84))
        rel[0, :3] = [.95, 1.3, 1.6]
        rel[1, :3] = [1.3, .90, 1.6]
        rel[2, :3] = [.90, 1.6, .8]
        y = t.barriers(rel, np.array([.05]*3))
        np.testing.assert_array_equal(y, [[0, 1, 0, 1, 0], [1, 1, 0, 0, 0], [0, 0, 0, 0, 1]])

    def test_relative_risk_uses_initial_scale(self):
        rel = np.ones((2, 84))
        rel[:, :2] = [.92, 1.4]
        np.testing.assert_array_equal(t.barriers(rel, np.array([.05, .10]))[:, -1], [True, False])

    def test_frozen_reference_percentiles(self):
        pred = np.linspace(.1, .8, 48).reshape(8, 6)
        prior = np.arange(8) < 5
        before = t.scores(pred, prior)
        pred[-1] = 0
        for a, b in zip(before, t.scores(pred, prior)):
            np.testing.assert_array_equal(a[:-1], b[:-1])

    def test_delay_horizons_and_exit_censoring(self):
        x = np.zeros((1, 5, 9))
        x[:, :, t.SALE] = 106
        x[:, :, t.RESET] = [106, 107, 110, -1, -1]
        x[:, :, t.PEAK] = 104
        active, known, early, sold, week = t.clock_masks(x, 100+t.LAGS[None], self.valid[:1], 106)
        self.assertEqual(active.sum(), 4)
        self.assertEqual(known.sum(), 1)
        self.assertEqual(early.sum(), 1)
        self.assertFalse(sold.any() or week.any())

    def test_match_by_delay_and_source(self):
        b = np.array([[0, 1], [0, 1], [2, 3]])
        active = np.array([[1, 1], [1, 1], [1, 0]], bool)
        y = np.array([[0, 1], [0, 0], [1, 0]], bool)
        q = t.matched(b, active, active, y, active, y.astype(float), 4)
        np.testing.assert_allclose(q[:, 1], [0., .5, 1., 0.])
        self.assertEqual(q[3].sum(), 0.)

    def test_buy_bar_not_in_features(self):
        p = {key: np.linspace(1., 2., 100) for key in ("c", "o", "sd", "atr", "v", "l", "h")}
        p["t"] = np.arange(100)
        market = np.linspace(3., 5., 100)
        before = t.features(p, 60, 57, 55, 2, market)
        for key in p:
            if key != "t":
                p[key][60:] = np.nan
        market[60:] = np.nan
        self.assertEqual(t.features(p, 60, 57, 55, 2, market), before)

    def test_missing_and_rare_fit(self):
        x = np.ones((500, 2))
        y = np.zeros(500)
        y[:8] = 1
        out, status = t.classify(x, y, np.arange(500) < 399)
        self.assertEqual(status, "missing")
        self.assertTrue(np.isnan(out).all())
        out, status = t.classify(x, y, np.arange(500) < 400)
        self.assertEqual(status, "prior")
        np.testing.assert_allclose(out, .02)

    def test_output_boundary(self):
        with patch.object(t.Path, "open", autospec=True) as op:
            t.export_csv("matrix", [{"rule": "F"}])
            self.assertEqual(op.call_args.args[0], t.OUT/"matrix.csv")
        self.assertNotEqual(t.OUT, t.v.OUT)

    def test_gate_requires_entry_precision(self):
        q = dict(precision=.15, sold=200, non_early_mean=-.02, mean=.01, cycles=20,
                 unique=100, unique30=80, unique60=20, p6_low=.01, control_low=.01)
        ref = dict(q, non_early_mean=-.04)
        self.assertFalse(t.gate(q, ref)["passed"])
        q["precision"] = .16
        self.assertTrue(t.gate(q, ref)["passed"])


if __name__ == "__main__":
    unittest.main()
