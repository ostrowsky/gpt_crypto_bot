import unittest
from unittest.mock import patch

import numpy as np

import audit_p6_stages as m


class StageTests(unittest.TestCase):
    def setUp(self):
        self.d = dict(slots=np.ones((3, 5), bool), desc=np.zeros((3, 5, 9)),
                      times=100+np.tile(m.t.LAGS, (3, 1)))
        self.d["desc"][:, :, m.t.CONFIRM] = 1
        self.h = np.full((3, 5), .9)
        self.z = dict(review=np.array([1, 2, 4]), p=np.array([.7, .4, np.nan]),
                      risk=self.h.copy(), quality=self.d["slots"].copy())

    def check(self, key, expected):
        np.testing.assert_array_equal(m.choose(key, self.h, self.d, self.z), expected)

    def test_immutable_baseline_and_grid(self):
        self.h[:, 0] = [5/6, .81, .80]
        self.h[1, 1] = 2/3
        self.d["slots"][2, 1:] = False
        plans = m.strategies(self.d, self.h, self.z)
        self.assertEqual(len(plans), 40)
        self.assertEqual(len(set(m.KEYS)), 32)
        self.assertIn("STQPR", plans)
        np.testing.assert_array_equal(plans["A"], [0, 1, -1])
        self.check("", [0, 1, -1])

    def test_stage_requires_prior_rank_and_current_confirmation(self):
        self.h[0, 0] = .49
        self.d["desc"][1, 1, m.t.CONFIRM] = 0
        self.h[2, 0] = .50
        self.check("S", [2, 2, 1])
        self.d["slots"][2, 0] = False
        self.check("S", [2, 2, 2])

    def test_schedule_and_missing_checkpoint(self):
        x = np.zeros((4, 14))
        x[:, 2], x[:, 13] = [1, 0, 1, 0], [1, 1, 0, 0]
        np.testing.assert_array_equal(m.schedules(x, [1, 1]), [1, 2, 3, 4])
        self.d["slots"][1, 2] = False
        self.check("T", [1, 3, 4])

    def test_joint_forecast_cannot_override_stage_or_quality(self):
        self.check("TP", [0, 2, -1])
        self.z["quality"][0, :2] = False
        self.check("TQP", [2, 2, -1])
        self.check("STP", [1, 2, -1])

    def test_dynamic_balance(self):
        self.z["risk"][0, :3] = .1
        self.z["risk"][1] = np.nan
        self.check("R", [3, -1, 0])

    def test_continuation_votes(self):
        close = np.ones((3, 6))
        low = np.tile([.1, .2, .3, .4, .5, .6], (3, 1))
        low[1:, -1] = .5
        o = close.copy()
        o[:2, -3:] = .95
        features = m.continuation(o, low, close, close, np.ones(3), np.array([0., .50, .51]))
        np.testing.assert_array_equal(features[:, -1], [3, 2, 0])

    def test_first_barrier_and_no_event(self):
        path = np.ones((3, 42))
        path[0, :2], path[1, :2] = [1.3, .7], [.7, 1.3]
        actual = m.competing(path, np.ones(3), np.full(3, .1))
        np.testing.assert_array_equal(actual, [[1, 0], [0, 1], [0, 0]])
        with self.assertRaises(AssertionError):
            m.competing(path[:, :-1], np.ones(3), np.full(3, .1))

    def test_target_maturity_and_unknowns(self):
        x = self.d["desc"][:, 2]
        x[:, m.t.NET] = [.05, np.nan, np.nan]
        x[0, m.t.SALE] = 123
        x[1, m.t.CONFIRM] = 0
        y, clock = m.confirmation_labels(self.d)
        np.testing.assert_equal(y, [[1, 1], [0, 0], [1, np.nan]])
        np.testing.assert_equal(clock, [[102, 124], [102, 102], [102, -1]])
        self.d["slots"][0, 2] = False
        self.assertTrue(np.isnan(m.confirmation_labels(self.d)[0][0]).all())

    def test_future_labels_not_trained(self):
        result, record = m.predict(self.h, np.array([1., 0., np.nan]), np.array([101, 102, -1]),
                                   101, np.ones(3, bool))
        self.assertTrue(np.isnan(result).all())
        self.assertEqual(record, dict(n=1, hits=1, last=101))

    def test_reference_population(self):
        prior = np.array([True, True, False, False])
        out = m.normalize(np.array([.1, .9, .2, .99]), np.array([1, 2, 1, 3]), prior, ~prior)
        self.assertEqual(out[2], 1)
        self.assertTrue(np.isnan(out[3]))

    def test_period_end_not_executable(self):
        np.testing.assert_array_equal(m.cohort(self.d, np.array([1, 2, -1]), np.ones(3, bool), 102), [0])

    def test_gate_preserves_large_moves(self):
        a = dict(sold=200, precision=.18, mean=-.01, non_early_mean=-.03, unique=200,
                 unique30=160, unique60=100, cycles=120)
        q = dict(a, precision=.19, non_early_mean=-.02, control_precision=.17, unique60=90)
        self.assertTrue(m.quality(q, a)["passed"])
        self.assertFalse(m.quality(dict(q, unique60=89), a)["passed"])

    def test_sequential_selection(self):
        a = dict(mean=0, precision=.2, unique30=100)
        good = dict(mean=.01, precision=.21, unique30=90)
        self.assertEqual(m.sequential(dict(A=a, S=good, ST=a, SQ=a, SP=a, SR=a))["retained"], "S")

    def test_export_boundary(self):
        with patch.object(m.Path, "open", autospec=True) as op:
            m.export_csv("matrix", [{"x": 1}])
            self.assertEqual(op.call_args.args[0], m.OUT/"matrix.csv")


if __name__ == "__main__":
    unittest.main()
