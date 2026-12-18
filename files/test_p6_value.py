"""Causality, censoring and matched evaluation for the uncapped entry study."""
import unittest
from unittest.mock import patch

import numpy as np

import audit_p6_value as v

e = v.e


class EntryValue(unittest.TestCase):
    def test_exports_stay_in_this_study(self):
        self.assertNotEqual(v.OUT, v.c.OUT)
        with patch.object(v.Path, "open", autospec=True) as handle:
            v.export_csv("matrix", [{"source": "P6", "mean": 0.}])
            handle.assert_called_once()
            self.assertEqual(handle.call_args.args[0], v.OUT/"matrix.csv")
        self.assertEqual(v.OUT.name, "p6_value_20261218")

    def test_pre_rise_depth_excludes_later_crash(self):
        x = np.ones((2, 84))
        x[0, :4] = [.95, 1.08, .60, 1.30]
        x[1, :3] = [.92, 1.05, 1.01]
        out = v.excursions(x)
        np.testing.assert_allclose(out[0], [0., .05, 1., 1., 0., .30, .40])
        np.testing.assert_allclose(out[1], [1., .08, 0., 0., 0., .05, .08])

    def test_no_positive_or_negative_move(self):
        x = np.full((2, 84), 1.6)
        x[1] = .8
        out = v.excursions(x)
        self.assertEqual(out[0, 4], 1)
        self.assertEqual(out[0, 6], 0)
        self.assertEqual(out[1, 5], 0)
        self.assertAlmostEqual(out[1, 1], .2)

    def test_independent_resolution_and_exit_clocks(self):
        rows = np.zeros((2, 14))
        rows[:, e.T] = 10
        rows[:, e.BUY] = 100
        rows[:, e.READY] = [30, -1]
        rows[:, e.PEAK] = [20, 0]
        rows[:, e.EASY] = [94, 40]
        rows[:, e.LIMIT] = [94, 93]
        close = np.full(94, 100.)
        close[9] = 999.
        close[93] = 117.
        with patch.object(v.cap, "market", return_value={"X": (0, None, close, None)}):
            y, clock = v.targets(rows, ["X"], np.array([np.nan, 100.]))
        np.testing.assert_array_equal(clock[:, :3], [[30, -1, 94], [-1, 41, -1]])
        self.assertTrue(np.isnan(y[1, 2:]).all())
        self.assertAlmostEqual(y[0, 7], .17)
        self.assertLess(y[1, 1], 0)

    def test_midpoint_ties_and_limits(self):
        got = v.percentile([1., 1., 3., 4.], [0., 1., 2., 4., 5.])
        np.testing.assert_allclose(got, [0., .25, .5, .875, 1.])

    def test_scores_do_not_rank_against_future_candidates(self):
        raw = np.vstack([np.full(9, x) for x in (0., .5, 1., .7, .8)])
        prior = np.arange(5) < 3
        before = v.score_blocks(raw, prior)
        raw[-1] = 100.
        after = v.score_blocks(raw, prior)
        for k in before:
            self.assertEqual(before[k][3], after[k][3])
        self.assertLess(after["D"][3], after["D"][0])
        self.assertGreater(after["U"][3], after["U"][0])

    def test_empty_and_split_arms(self):
        self.assertEqual(len(set(v.KEYS)), 32)
        blocks = dict(H=.1, D=.4, E=.2, U=.8, Q=.6)
        self.assertEqual(v.combine(blocks, ""), .1)
        self.assertEqual(v.combine(blocks, "S"), .1)
        self.assertAlmostEqual(v.combine(blocks, "EDUQS"), .5)
        self.assertAlmostEqual(v.combine(blocks, "UD"), .6)

    def test_insufficient_data_and_rare_events(self):
        x = np.ones((500, 2))
        y = np.zeros(500)
        y[:5] = 1
        missing, status = v.train_one(x, y, np.arange(500) < 399, "risk")
        self.assertEqual(status, "missing")
        self.assertTrue(np.isnan(missing).all())
        p, status = v.train_one(x, y, np.arange(500) < 400, "risk")
        self.assertEqual(status, "prior")
        np.testing.assert_allclose(p, 5/400)

    def test_matching_preserves_month_and_source(self):
        bucket = np.array([0, 0, 1, 1, 3])
        pool = np.array([True, True, True, False, True])
        chosen = np.array([True, False, True, False, False])
        p = v.inclusion(bucket, pool, chosen)
        np.testing.assert_allclose(p, [.5, .5, 1., 0., 0.])
        self.assertEqual(p.sum(), chosen.sum())

    def test_zero_weight_is_unknown(self):
        out = v.draws(np.array([1., 0., 1.]), np.array([0, 1, 0]), np.array([.3, 0., .1]), np.eye(2))
        self.assertAlmostEqual(out[0], .2)
        self.assertTrue(np.isnan(out[1]))
        self.assertEqual(v.interval(out[1:]), [None, None])

    def test_prior_controls_and_factorial(self):
        masks = dict(v.masks(np.ones((32, 2), bool), np.array([[.2, -1.]]*3)))
        self.assertEqual(len(masks), 36)
        np.testing.assert_array_equal(masks["prevT"], [True, False])

    def test_selection_rolls_back_rejected_steps(self):
        def arm(mean, false, large):
            return dict(mean=mean, non_early_mean=false, unique30=large)
        arms = dict(H=arm(0, -.1, 100), E=arm(.1, -.05, 89), D=arm(.05, -.06, 90),
                    DU=arm(.1, -.07, 100), DQ=arm(.1, -.04, 90), DQS=arm(.1, -.03, 90))
        self.assertEqual(v.sequential(arms)["retained"], "DQ")

    def test_gate_blocks_return_without_large_trends(self):
        ref = dict(unique=110, unique30=100, unique60=40, cycles=30, non_early_mean=-.05)
        q = dict(ref, mean=.01, sold=300, p6_low=.001, control_low=.005, non_early_mean=-.03)
        self.assertTrue(v.gate(q, ref)["passed"])
        q["unique60"] = 35
        self.assertFalse(v.gate(q, ref)["passed"])
        q.update(unique60=40, control_low=-.001)
        self.assertFalse(v.gate(q, ref)["passed"])


if __name__ == "__main__":
    unittest.main()
