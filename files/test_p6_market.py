"""Focused tests for the frozen market audit."""
import unittest

import numpy as np

import audit_p6_market as a
import fetch_p6_market as fetch


class MarketTest(unittest.TestCase):
    def test_closed_hours_only(self):
        t = np.arange(1, 9)*a.HOUR
        values = np.arange(1., 9.)
        out = a.book(t, t, values)
        self.assertTrue(np.isnan(out[:4]).all())
        self.assertEqual(out[4], 2.5)
        values[2] = np.nan
        self.assertTrue(np.isnan(a.book(t, t, values)[4:7]).all())
        self.assertEqual(a.book(t, t, values)[7], 5.5)

    def test_depth_sign_level_and_last_window(self):
        csv = """timestamp,percentage,depth,notional
2024-04-01 00:00:00,-1,1,2
2024-04-01 00:00:00,1,2,2
2024-04-01 00:59:59,-1,1,3
2024-04-01 00:59:59,1,2,1
2024-04-01 00:59:59,2,3,50
2024-04-01 01:00:00,1,4,9
2024-04-01 01:00:00,-1,4,1"""
        point = a.utc_ms("2024-04-01T01:00:00Z")
        self.assertEqual(fetch.parse(csv, "2024-04-01"), {point: .25})

    def test_delayed_and_revised(self):
        stamp = a.utc_ms("2024-01-04")
        ts = stamp+np.array([-1, 0, 4, 24])*a.HOUR
        row = {"time": "2024-01-01", a.IN: "2", a.EX: "3",
               a.IN+"-status-time": "2024-01-02", a.EX+"-status-time": "2024-01-04"}
        strict, revised = a.flows(ts, [row])
        np.testing.assert_equal(strict, [np.nan, np.nan, 1., np.nan])
        np.testing.assert_equal(revised, [np.nan, 1., 1., np.nan])
        del row[a.IN+"-status-time"]
        self.assertTrue(np.isnan(a.flows(ts, [row])[0]).all())

    def test_placebo_respects_missing_month_and_hour(self):
        grid = a.utc_ms("2024-01-29")//a.x.STEP+np.arange(42)
        flag = np.zeros(len(grid), int)
        flag[0], flag[6] = 1, -1
        shifts = a.rotations(grid, flag)
        np.testing.assert_equal(shifts[0], flag)
        self.assertTrue((shifts[:, 6] == -1).all())
        self.assertTrue((shifts[:, 18:] == 0).all())
        self.assertTrue((shifts[:, 1::6] == 0).all())
        self.assertEqual(shifts[1, 12], 1)

    def test_matched_control_and_unknowns(self):
        obs = dict(bucket=np.array([0, 0, 0, 1, 1, 15, 15]), month=np.array([0]*5+[1]*2),
                   known=np.array([1, 1, 0, 1, 1, 0, 0]), early=np.array([1, 0, 0, 0, 1, 0, 0]),
                   sold=np.array([1, 0, 1, 1, 1, 1, 1]), net=np.array([1., 0., 2., -1., 4., 0., 6.]))
        valid = np.array([1, 1, 1, 1, 0, 1, 1], bool)
        take = np.array([1, 0, 0, 1, 0, 1, 0], bool)
        total = a.statistics(obs, valid, take[None, :]).sum(1)
        np.testing.assert_allclose(total[0], [2, 5/3, 1, 1/3, 3, 8/3, 0, 3])
        np.testing.assert_allclose(a.effects(total)[0], [0, .3, -9/8])

    def test_no_variation_cannot_beat_placebo(self):
        month = np.arange(6)
        obs = dict(month=month, bucket=month, known=np.ones(6), early=np.ones(6),
                   sold=np.ones(6), net=np.full(6, .01))
        stats = a.uncertainty(obs, np.ones(6, bool), np.ones((31, 6)), np.full(6, 30), [.01, 0, 0])
        self.assertEqual(stats["early_gain_p"], 1.)
        self.assertEqual(stats["net_gain_p"], 1.)
        self.assertEqual(stats["net_gain_lower"], 0.)

    def test_decision_requires_both_lifts_support_and_correction(self):
        r = dict(mean=.02, early_gain=.1, net_gain=.01, non_early_mean=-.01, eligible_bad=-.02,
                 sold=100, sale_months=6, grade_months=6, mean_lower=.01, early_gain_lower=.02,
                 net_gain_lower=.001, early_gain_p=.001, net_gain_p=.001)
        self.assertEqual(a.decision(r), "PASS")
        for field in ("early_gain_p", "net_gain_p"):
            self.assertEqual(a.decision({**r, field: .01}), "FAIL")
        for field in ("early_gain_lower", "net_gain_lower", "mean_lower"):
            self.assertEqual(a.decision({**r, field: 0}), "FAIL")
        self.assertEqual(a.decision(dict(r, sold=99)), "UNKNOWN")
        self.assertEqual(a.decision(dict(r, grade_months=5)), "UNKNOWN")
        self.assertEqual(a.decision(dict(r, non_early_mean=-.03)), "FAIL")

    def test_guardrails_block_regime_dependence(self):
        r = dict(status="PASS", sold=200, known=201, mean=.02, early_gain=.1, net_gain=.01)
        rows = [dict(r, period=p, segment="all") for p in a.LATE]
        rows.extend(dict(r, period="continuous", segment=s) for s in ("core", "outside", "rising", "other"))
        self.assertEqual(a.gate(rows), "PASS")
        rows[-1]["mean"] = -.01
        self.assertEqual(a.gate(rows), "FAIL")
        rows[0]["status"] = "UNKNOWN"
        self.assertEqual(a.gate(rows), "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
