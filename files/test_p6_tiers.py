import unittest
from unittest.mock import patch

import numpy as np

import audit_p6_tiers as m


class TierTests(unittest.TestCase):
    def setUp(self):
        self.d = dict(source=np.array([0, 1, 2, 2]), slots=np.ones((4, 5), bool),
                      x=np.ones((4, 5, 22)), desc=np.zeros((4, 5, 9)),
                      times=100+np.tile(m.t.LAGS, (4, 1)), sid=np.arange(4))
        self.d["x"][:, :, 11] = 0
        self.d["x"][:, :, 2] = .04
        self.d["x"][:, :, 19] = 0
        self.h = np.full((4, 5), .9)
        self.votes = self.d["slots"].copy()

    def check(self, rule, expected):
        np.testing.assert_array_equal(m.choose(rule, self.d, self.h, self.votes), expected)

    def test_does_not_delay_p6(self):
        self.check("D", [0, 0, 1, 1])
        self.d["slots"][2, 1:3] = False
        self.check("D", [0, 0, 3, 1])

    def test_b_override_only(self):
        self.h[:, 0] = 2/3
        self.check("E", [1, 1, 0, 0])
        self.votes[2, 0] = False
        self.h[3, 0] = .66
        self.check("DE", [1, 1, 1, 1])

    def test_strength_and_missing_btc(self):
        self.d["x"][2, 0, 10] = 0
        self.d["x"][3, 0, 11] = 1
        self.check("DE", [0, 0, 1, 1])
        self.d["x"][2, 0, 10] = 1
        self.d["x"][2, 0, 12] = 0
        self.check("DE", [0, 0, 1, 1])

    def test_lag_budget_allows_retracement(self):
        self.h[:, 0] = .50
        self.d["x"][:, 1:, 19] = .70
        self.d["x"][0, 2, 19] = .66
        self.d["x"][1, 0, 2] = .01
        self.d["x"][2, 3, 19] = -.1
        self.check("L", [2, 1, 3, -1])

    def test_rank_missing_and_no_lookahead(self):
        self.h[2, 0] = np.nan
        self.h[3, 1:] = np.nan
        self.check("DELM", [0, 0, 1, 0])
        self.h[2, 2:] = 0
        self.check("DELM", [0, 0, 1, 0])

    def test_separate_model_changes_rank_only(self):
        plans = m.strategies(self.d, self.h, self.h*.8, self.votes)
        self.assertEqual(len(plans), 49)
        np.testing.assert_array_equal(plans["A"], [0]*4)
        np.testing.assert_array_equal(plans["M"], [1]*4)
        for key in m.KEYS:
            plan = plans[key or "A"]
            high, rest = plans[key+"V"], plans[key+"Std"]
            np.testing.assert_array_equal(np.maximum(high, rest), plan)
            self.assertFalse(((high >= 0) & (rest >= 0)).any())

    def test_no_future_priority_upgrade(self):
        self.h[0, 1] = .89
        high, rest = m.tiers(np.array([1, 2, -1, 0]), self.h)
        np.testing.assert_array_equal(high, [-1, 2, -1, 0])
        np.testing.assert_array_equal(rest, [1, -1, -1, -1])

    def test_censor_and_peak_identity(self):
        x = self.d["desc"][:, 0]
        x[:, m.t.RESET] = [104, 103, -1, 106]
        x[:, m.t.PEAK] = 102
        x[:, m.t.PRICE] = 1
        x[:, m.t.TOP] = [1.3, 1.6, 2, 2]
        x[:, m.t.HIT] = 1
        x[:, m.t.SALE] = [103, 104, 105, 106]
        sets, _ = m.observations(self.d, np.zeros(4, int), np.ones(4, bool), 104)
        self.assertEqual([len(sets[k]) for k in m.SETS], [2, 2, 1, 1])

    def test_equal_counts_do_not_imply_retention(self):
        prior = {k: set(range(20)) for k in m.SETS}
        current = dict(prior, cycles=set(range(1, 21)))
        q = dict(sold=500, precision=.21, control_precision=.15, mean=-.01, non_early_mean=-.03)
        base = dict(q, precision=.20)
        self.assertTrue(m.compare(q, base, current, prior)["passed"])
        current["cycles"] = set(range(2, 22))
        self.assertFalse(m.compare(q, base, current, prior)["passed"])

    def test_parent_matching_lag_and_subtype(self):
        obs = (np.arange(4), np.array([0, 0, 0, 1]), np.ones(4, bool), np.array([1, 0, 1, 1]),
               np.ones(4, bool), np.array([.2, -.2, .3, .4]))
        result = m.matched_priority(obs, np.array([0, 0, 1, 0]), np.array([0, -1, -1, -1]),
                                    np.zeros(4, int), np.ones((10, 1)))
        self.assertEqual(result["precision"], .5)
        self.assertEqual(result["precision_low"], .5)
        self.assertEqual(result["mean"], 0.)

    def test_priority_requires_economics(self):
        q = dict(sold=100, precision=.22, mean=.001, non_early_mean=-.04)
        parent = dict(q, precision=.20, non_early_mean=-.03)
        self.assertFalse(m.tier_check(q, parent, parent, dict(precision_low=.01))["passed"])

    def test_only_deliberate_skips_can_contribute_zero(self):
        self.d["desc"][2:, 0, m.t.NET] = -.1
        self.d["desc"][2:, 1, m.t.NET] = np.nan
        plans = dict(A=np.zeros(4, int), D=np.array([0, 0, -1, 1]))
        result = m.decompose(self.d, self.h, plans, 99, 110)
        self.assertEqual(result["all"]["original"], 2)
        self.assertEqual(result["skipped"]["watches"], 1)
        self.assertEqual(result["all"]["A_other"]["per_watch"], -.1)
        self.assertEqual(result["all"]["D_other"]["per_watch"], 0)
        self.assertIsNone(result["delayed"]["D_other"]["per_watch"])

    def test_local_export(self):
        with patch.object(m.Path, "open", autospec=True) as op:
            m.export("matrix", [{"x": 1}])
            self.assertEqual(op.call_args.args[0], m.OUT/"matrix.csv")


if __name__ == "__main__":
    unittest.main()
