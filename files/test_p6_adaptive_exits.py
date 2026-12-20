import unittest
import numpy as np
import audit_p6_adaptive_exits as a


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.p = dict(o=np.full(21, 100.), c=np.full(21, 101.), l=np.full(21, 99.),
                      atr=np.ones(21), sd=np.full(21, .02))
        self.m = np.zeros(21)

    def paths(self, normal=12, wide=16):
        return dict(zip(a.RULES, a.choices(self.p, 2, normal, wide, self.m)))

    def test_loss_and_combination(self):
        self.p["c"][2:4] = [99.8, 99.]
        r = self.paths()
        self.assertEqual(len(r), 32)
        self.assertEqual(r[""], 12)
        self.assertEqual(r["A"], 4)
        self.assertEqual(r["ABCDE"], 4)

    def test_confirmation_must_precede_exit(self):
        self.p["c"][2:5] = [101., 102., 103.]
        self.assertEqual(self.paths()["B"], 16)
        self.assertEqual(self.paths(4)["B"], 4)
        self.assertEqual(self.paths(12, 10)["B"], 12)

    def test_lagged_relative_exit(self):
        self.m[8:] = .03
        self.assertEqual(self.paths()["C"], 9)
        self.m[9:] = -.05
        self.assertEqual(self.paths()["C"], 9)

    def test_lows_wait_bounded(self):
        self.p["l"] = np.arange(21.)
        self.assertEqual(self.paths()["D"], 18)
        self.p["l"][12] = 0
        self.assertEqual(self.paths()["D"], 13)
        self.p["c"][11] = 100
        self.assertEqual(self.paths()["D"], 12)

    def test_exhaustion_next_open(self):
        self.p["c"][8:10] = [110., 109.]
        self.assertEqual(self.paths()["E"], 10)
        self.assertEqual(self.paths(8)["E"], 8)

    def test_gate_all_conditions(self):
        good = dict(cycles=11, capture=.47, bad=-.03, net=.01, excess=.005, delta=0.)
        self.assertTrue(a.passed(good, dict(cycles=10)))
        for key in good:
            self.assertFalse(a.passed({**good, key: -1}, dict(cycles=10)))
