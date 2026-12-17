import unittest

import numpy as np

import audit_swing_progression as t


class ProgressionTests(unittest.TestCase):
    def setUp(self):
        self.p = {k: np.full(140, v, float) for k, v in
                  dict(o=100, c=100, l=99, h=101, v=1, atr=2, sd=.02).items()}
        self.p["t"] = np.arange(140)
        self.p["c"][60:65] = [102, 106, 108, 112, 108]
        self.p["c"][65:] = 108

    def test_reason_and_full_lock(self):
        kind, peak, share = t.reason(self.p, 60, 65, 100)
        self.assertEqual(kind, "lock")
        self.assertEqual(peak, 112)
        self.assertAlmostEqual(share, 2/3)
        self.assertEqual(t.reason(self.p, 60, 65, 65)[0], "open")

    def test_only_deep_overshoot_uses_bounce(self):
        p = self.p
        p["c"][65:69] = [108, 110, 111, 105]
        self.assertEqual(t.refined(p, 60, 65, 100, .9), 68)
        self.assertEqual(t.refined(p, 60, 65, 100, .8), 67)
        p["c"][64] = 109
        self.assertEqual(t.refined(p, 60, 65, 100, .9), 65)
        p["c"][64] = 98
        self.assertEqual(t.refined(p, 60, 65, 100, .8), 65)

    def test_guard_timeout_and_censoring(self):
        p = self.p
        self.assertEqual(t.wait(p, 60, 65, 100, 112, "bounce"), 83)
        self.assertEqual(t.wait(p, 60, 65, 70, 112, "bounce"), 70)
        p["c"][67] = 105
        self.assertEqual(t.wait(p, 60, 65, 100, 112, "bounce"), 68)
        self.assertEqual(t.wait(p, 60, 65, 100, 112, "recovery"), 68)

    def test_recovery_rearms_without_second_delay(self):
        self.p["c"][65:69] = [109, 113, 117, 111]
        self.assertEqual(t.wait(self.p, 60, 65, 100, 112, "recovery"), 69)

    def test_structure_uses_completed_utc_blocks_and_prior_day(self):
        p = self.p
        p["c"][57:] = 105
        p["c"][65] = 104
        self.assertEqual(t.wait(p, 60, 65, 100, 107, "structure"), 66)
        p["c"][65:69] = [105, 104, 104, 104]
        self.assertEqual(t.wait(p, 60, 65, 100, 107, "structure"), 69)
        p["c"][66] = 98
        self.assertEqual(t.wait(p, 60, 65, 100, 107, "structure"), 67)

    def test_features_available_before_fill(self):
        p = self.p
        before = t.features(p, 60, 65, 112)
        for k in ("o", "c", "atr", "sd", "v"):
            p[k][65:] *= 2
        np.testing.assert_array_equal(before, t.features(p, 60, 65, 112))

    def test_reentry_requires_profit_higher_low_fresh_break(self):
        p = self.p
        p["c"][66] = 115
        p["l"][66] = 102
        self.assertIsNone(t.reentry(p, 60, 65, 80))
        p["o"][65] = 108
        self.assertEqual(t.reentry(p, 60, 65, 80)[0], 67)
        self.assertIsNone(t.reentry(p, 60, 65, 67))

    def test_only_funded_sale_can_queue_reentry(self):
        prices = {sym: (0, np.full(30, 100.), np.full(30, 100.), None) for sym in ("X", "Y")}
        prices["X"][1][7] = 105
        rows = [[1, 0, "X", 25, [[7, 3, 8, [10, 16]]]],
                [2, 0, "X", 25, [[5, 3, 8, [8, 10]]]],
                [2, 0, "Y", 25, [[5, 0, 0, None]]]]
        p, fills, extra = t.book(rows, [], prices, 0, 25, .0015, True)
        self.assertEqual(p["reentries"], 1)
        self.assertEqual(extra[0][0], 10)
        self.assertEqual(t.w.score(fills)["full"], 1)
        self.assertEqual(len(fills), 2)

    def test_rejected_step_is_not_inherited(self):
        row = [1, 0, "X", 50, [[8, 1, 10, None], [11, 3, 10, None],
                              [12, 1, 10, None], [8, 1, 10, None]]]
        self.assertEqual(t.ticket(row, [1, 3])[4], 11)
        self.assertEqual(t.ticket(row, [1, 2, 3])[4], 12)

    def test_one_weak_period_rejects_even_if_total_is_best(self):
        def entry(n):
            return dict(signals=dict(full=n, known=200, precision=n/200), compare=dict(net=1))
        z = {k: dict(P0=entry(10), P1=entry(11)) for k in ("full", "validation", "test")}
        self.assertTrue(t.improves(z, "P0", "P1"))
        z["test"]["P1"]["compare"]["net"] = 0
        self.assertFalse(t.improves(z, "P0", "P1"))
        z["test"]["P1"] = entry(10)
        self.assertFalse(t.improves(z, "P0", "P1"))

    def test_paired_removes_new_unknown_and_duplicate_peak(self):
        old = [(i, 0, "X", 8, 8, 10, 3, 7) for i in (1, 2)]
        new = [(1, 0, "X", 10, 10, 10, -1, 0), old[1]]
        v = t.paired(old, new)
        self.assertEqual((v["net"], v["common"], v["new_unknown"]), (0, 1, 1))
