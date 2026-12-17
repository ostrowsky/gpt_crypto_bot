import unittest

import numpy as np

import audit_swing_opportunity as study


class OpportunityTests(unittest.TestCase):
    def setUp(self):
        self.prices = {s: (0, np.full(40, 100.), np.full(40, 100.), None)
                       for s in "ABCDEFGHIJKLM"}

    @staticmethod
    def position(sym, stop, branch):
        return (1, None, stop, branch, None, 0)

    @staticmethod
    def entry(symbol, t=1, original=20, branch=""):
        return ((t, 0, symbol, 20, 20, 30, 0, 0), original, branch, [7, 105])

    def test_preserve_newer_than_current_and_prefer_structure(self):
        active = dict(A=self.position("A", 4, "R"), B=self.position("B", 6, "H"),
                      C=self.position("C", 6, "H"))
        self.assertIsNone(study.release(active, 3))
        self.assertEqual(study.release(active, 5), "A")
        self.assertEqual(study.release(active, 6), "B")

    def test_no_pressure_no_sale(self):
        rows = [self.entry("A", original=3, branch="R"), self.entry("B", t=6)]
        q, fills, released = study.account(rows, self.prices, 0, 30, True)
        self.assertFalse(released)
        self.assertEqual(fills[0][4], 20)
        self.assertEqual(q["extra_bars"]["R"], 17)

    def test_displacement_and_actual_sale_grade(self):
        rows = [self.entry("A", original=4, branch="R")]+[self.entry(s) for s in "BCDEFGHIJ"]
        rows.extend([self.entry("A", t=6), self.entry("K", t=7), self.entry("L", t=8)])
        self.prices["A"][1][7] = 110
        p, fills, released = study.account(rows, self.prices, 0, 30, True)
        self.assertEqual(released, [(7, "A", "K", "R", 3)])
        self.assertEqual(fills[0][4:], (7, 30, 3, 7))
        self.assertEqual(p["blocked"], 2)
        self.assertEqual(p["extra_bars"]["R"], 3)
        self.assertEqual(len(fills), 11)
        self.assertEqual(rows[0][0][4], 20)

    def test_both_removals_keep_signal_identity(self):
        orig = self.entry("A", t=1)[0]
        held = (*orig[:3], 25, 25, *orig[5:])
        rows = [(orig, held, "H", [])]
        self.assertEqual(study.stream(rows, "R")[0][0], orig)
        for k in ("P6", "P7", "H"):
            self.assertEqual(study.stream(rows, k)[0][0], held)

    def test_reject_weaker_precision(self):
        base = dict(full=3, known=120, precision=.025, dd=.2, net=.2, stress=.15, gap_loss=.1)
        stronger = dict(full=4, known=120, precision=4/120, dd=.15, net=.3, stress=.2, gap_loss=.2)
        sample = dict(btc=.05, arms={k: dict(portfolio=stronger if k == "P7" else base)
                                     for k in ("P0", "P6", "P7")})
        data = dict(full=sample, validation=sample, test=sample)
        self.assertEqual(study.verdict(data), dict(retain=True, economic=True))
        stronger["precision"] = .01
        self.assertFalse(study.verdict(data)["retain"])
