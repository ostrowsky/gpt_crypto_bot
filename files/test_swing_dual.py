import unittest

import numpy as np

import audit_swing_dual as d
from test_swing_factorial import market


class DualTests(unittest.TestCase):
    def test_quiet_recovery_is_causal(self):
        p = market(160)
        p["c"][90:100, 1:] = 90.
        p["low_bar"][90:100, 1:] = 89.
        p["c"][100:102, 1:] = [[91., 91.], [92., 92.]]
        p["low_bar"][100:102, 1:] = [[90., 90.], [91., 91.]]
        p["sd"][:, 2] = .04
        early, confirmed = d.signals(p)
        self.assertTrue(early[100, 1])
        self.assertFalse(early[100, 2])
        self.assertFalse(confirmed[100, 1])
        self.assertTrue(confirmed[101, 1])
        p["c"][102:] *= 1.5
        np.testing.assert_equal(d.signals(p)[0][:102], early[:102])
        p["c"][99, 1] = np.nan
        self.assertFalse(d.signals(p)[0][100, 1])

    def test_priority_cooldown_and_expiry(self):
        p = market(160)
        core = {100: [(0, 103, 0.)]}
        extra = {100: [(0, 110, 0.)], 104: [(0, 110, 0.)], 106: [(1, None, 0.)]}
        row = d.account(p, [(0, 150, {0, 1})], core, extra, "two", 0.)
        self.assertEqual([t[:3] for t in row["tickets"]], [(0, 100, 103), (1, 106, None)])
        self.assertEqual(row["blocked"], [0, 2])
        self.assertEqual(row["final"], 10000.)

    def test_sleeves_do_not_transfer_proceeds(self):
        p = market(160)
        p["o"][110, 1] = 120.
        extra = {100: [(1, 110, 0.), (2, 120, 0.)], 110: [(0, 115, 0.)]}
        res = d.account(p, [(0, 150, {0, 1, 2})], {}, extra, "split", 0.)
        # Equity now 1100, including 500 still held. Reinvest half.
        self.assertEqual([t[4] for t in res["tickets"]], [500., 500., 550.])
        self.assertAlmostEqual(res["final"], 10100.)
        self.assertEqual(res["pnl"], [0., 100.])

    def test_single_slot_and_fees(self):
        p = market(160)
        extra = {100: [(0, 110, 0.), (1, 111, 0.)]}
        res = d.account(p, [(0, 150, {0, 1})], {}, extra, "one", .0015)
        self.assertEqual(len(res["tickets"]), 1)
        self.assertAlmostEqual(res["final"], 9750.+250*.9985/1.0015)

    def test_deduplicated_union(self):
        p = market(160)
        p["c"][130, 1] = 130
        p["o"][131, 1] = 129
        truth = np.ones_like(p["c"], bool), {(1, 99): 0, (1, 100): 0}, [(95, 130, 106)]
        s = d.score(p, [(1, 99, 131), (1, 100, 131), (2, 100, None)], truth)
        self.assertEqual(s["full"], 1)
        self.assertEqual(s["known"], 2)
        self.assertEqual(s["unknown"], 1)

    def test_watch_releases_unresolved_fill_after_gap(self):
        p = market(160)
        p["t"] = np.arange(160)
        p["syms"] = ["A", "B", "C"]
        truth = np.ones_like(p["c"], bool), {}, []
        orders = {101: [(1, 102, 0.)], 121: [(1, 125, 0.)]}
        spans = [(90, 110, {1}), (120, 140, {1})]
        summary, notes = d.watch(p, orders, truth, [(1, 100, None)], [set()]*3, spans)
        self.assertEqual(notes, [(1, 121, 125)])
        self.assertEqual(summary["combined"]["signals"], 2)
        self.assertEqual(summary["combined"]["unknown"], 1)

    def test_gate_uses_only_prior_exits_and_resets(self):
        p = market(200)
        p["o"][20:120:10, 1] = 103.
        stream = {i: [(1, i+5, 0.)] for i in range(15, 115, 10)}
        stream.update({i: [(2, None, 0.)] for i in (110, 111, 151)})
        spans = [(0, 150, {1, 2}), (150, 199, {1, 2})]
        self.assertEqual(list(d.profitable(p, stream, spans)), [111])
        p["o"][110, 1] = 60.
        self.assertEqual(d.profitable(p, stream, spans), {})

    def test_shortlist_requires_both_windows_and_fee_stress(self):
        ref = dict(net=.1, stress=.05, score=dict(full=10))
        arm = dict(net=.2, stress=.15, drawdown=.24, score=dict(full=11, known=100))
        data = {name: dict(base=ref, both=arm.copy()) for name in ("validation", "test")}
        self.assertEqual(d.decision(data, "both"), "shortlist")
        data["test"]["both"]["stress"] = .05
        self.assertEqual(d.decision(data, "both"), "reject")
        arm["score"]["known"] = 99
        self.assertEqual(d.decision(data, "both"), "unknown")
