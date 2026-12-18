"""Causal windows and comparison rules for the continuation experiment."""
import unittest

import numpy as np

import audit_p6_continuation as c


class ContinuationTest(unittest.TestCase):
    def test_flow_stops_at_previous_close(self):
        p = dict(c=np.full(20, 2.), o=np.ones(20), v=np.ones(20), h=np.full(20, 3.), l=np.ones(20))
        before = c.pressure(p, 18)
        for v in p.values():
            v[18:] = np.nan
        self.assertEqual(before, c.pressure(p, 18))
        self.assertEqual(before[:3], [1., 1., 1.])

    def test_first_pullback_can_be_partial(self):
        x = np.array([100., 110., 105., 108., 112., 90.])
        v = np.ones(6)
        self.assertEqual(c.pullback(x[:2], v[:2], .05), [0.]*7)
        self.assertEqual(c.pullback(x[:4], v[:4], .05)[:2], [1., 0.])
        self.assertEqual(c.pullback(x, v, .05), c.pullback(x[:-1], v[:-1], .05))
        self.assertEqual(c.pullback(x, v, .05)[:2], [1., 1.])

    def test_market_gap_is_flagged(self):
        close = np.linspace(2., 3., 19)
        btc = close[::-1].copy()
        relative = c.relative(close, btc, .1)
        self.assertEqual(relative[0], 0)
        self.assertGreater(relative[1], 0)
        self.assertEqual(relative[-1], 1.)
        btc[5] = np.nan
        self.assertEqual(c.relative(close, btc, .1), [1.]+[0.]*6)

    def test_squeeze_excludes_release(self):
        close = np.linspace(2., 3., 43)
        before = c.squeeze(close, .1)
        close[-3:] *= 2
        after = c.squeeze(close, .1)
        self.assertEqual(before[:3], after[:3])
        self.assertGreater(after[3], before[3])

    def test_only_levels_before_first_loss(self):
        x = np.ones(42)
        x[:3] = [1.25, .85, 2.]
        self.assertEqual(c.trajectory(x, 1., .1), [1, 1, 0])
        self.assertEqual(c.trajectory(x[1:], 1., .1), [-1]*3)
        x[0] = .8
        self.assertEqual(c.trajectory(x, 1., .1), [0, 0, 0])

    def test_training_uses_closed_horizon(self):
        rows = np.zeros((3, 14))
        rows[:, c.e.T] = [10, 11, 10]
        rows[:, c.e.LIMIT] = [52, 60, 51]
        np.testing.assert_array_equal(c.forward(rows, 52), [True, False, False])

    def test_no_incomplete_class_fits(self):
        self.assertFalse(c.enough(np.ones(700)))
        self.assertFalse(c.enough(np.arange(499) < 25))
        self.assertTrue(c.enough(np.arange(500) < 20))

    def test_total_factorial_and_no_missing_scores(self):
        self.assertEqual(len(set(c.KEYS)), 32)
        p = np.full((32, 3), [-1., .199, .20])
        arms = dict(c.variants(p, p >= .19, p[0]))
        self.assertEqual(len(arms), 66)
        np.testing.assert_array_equal(arms["priority_VPRST"], [False, False, True])
        np.testing.assert_array_equal(arms["broad_T"], [False, True, True])

    def test_no_horizon_sale_at_boundary(self):
        z = dict.fromkeys(["4", "7"], np.array([.01, -.03, np.nan]))
        q = c.horizons(z, np.array([10, 11, 1]), 35, np.arange(3))
        self.assertEqual(q["positive4"], 1)
        self.assertEqual(q["available4"], 1)
        self.assertIsNone(q["p7"])

    def test_counts_preserved_inside_each_stratum(self):
        bucket = np.array([0, 1, 1, 0, 2])
        ref = c.matched_ranking(bucket, np.array([3, 0, 1, 2, 4]), np.array([1, 2, 0]))
        np.testing.assert_array_equal(ref, [3, 1, 2])

    def test_priority_gate_requires_persistence_and_coverage(self):
        ref = dict(precision=.15, unique=100, p4=.42, p7=.4)
        q = dict(precision=.22, known=400, unique=90, p4=.43, p7=.39,
                 random_precision=.1, matched_precision=.20)
        self.assertFalse(c.gate(q, ref, ref)["passed"])
        q["p7"] = .41
        self.assertTrue(c.gate(q, ref, ref)["passed"])
        q["unique"] = 89
        self.assertFalse(c.gate(q, ref, ref)["passed"])

    def test_sequence_reverts_failed_additions(self):
        arms = {"priority_"+k: dict(precision=.16, p4=.4, p7=.4) for k in ("G", "V", "P", "PR", "PS", "PT")}
        arms["priority_P"] = dict(precision=.2, p4=.45, p7=.41)
        self.assertEqual(c.sequential(arms)["retained"], "P")

    def test_current_batch_cannot_set_its_own_cutoff(self):
        t = np.r_[np.arange(100), 100, 100, 100, 700]
        source = np.zeros(len(t), int)
        source[-2] = 1
        g = np.r_[np.full(50, .3), np.zeros(54)]
        score = np.r_[np.linspace(.1, .2, 100), .151, .16, .16, .16]
        mask = c.past_threshold(t, source, g, score)
        np.testing.assert_array_equal(mask[-4:], [True, True, False, False])
        score[100] = .01
        g[100] = .99
        np.testing.assert_array_equal(c.past_threshold(t, source, g, score)[101:], mask[101:])

    def test_months_without_resolved_comparators_are_unknown(self):
        idx = np.array([0, 2])
        result = c.paired_months(idx, idx+1, np.array([0, 0, 1, 1]),
                                 np.array([True, True, False, True]), np.array([True, False, True, True]))
        self.assertEqual(result["months"], 1)
        self.assertEqual(result["better"], 1)


if __name__ == "__main__":
    unittest.main()
