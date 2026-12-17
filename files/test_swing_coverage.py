import unittest

import numpy as np

import audit_swing_coverage as w


class CoverageTests(unittest.TestCase):
    def test_require_all_quarters(self):
        z = dict.fromkeys("ohlc", np.ones(32))
        z["t"] = np.arange(32)*900000
        self.assertEqual(len(w.aggregate(z)), 2)
        z["t"][7] += 900000
        self.assertEqual(len(w.aggregate(z)), 1)

    def test_lock_fires_on_close_and_sells_next_open(self):
        c = np.array([100., 100., 106., 105., 104., 98., 98.])
        p = dict(c=c, o=np.full(7, 100.), sd=np.full(7, .02), atr=np.ones(7))
        self.assertEqual(w.exits(p, 1, 7), (6, 4))
        self.assertEqual(w.exits(p, 1, 4), (None, None))

    def test_breakout_is_causal(self):
        c = np.full(100, 100.)
        c[60] = 101.
        p = dict(c=c, low_bar=c-1, sd=np.full(100, .04))
        self.assertTrue(w.flags(p)[1][60])
        self.assertFalse(w.flags(p)[0][60])
        c[61:] *= 3
        self.assertTrue(w.flags(p)[1][60])

    def test_both_sales_must_be_near_top_and_vwap_must_retain_gain(self):
        c = np.full(60, 100.)
        c[40] = 120.
        o = c.copy()
        o[[33, 39, 42]] = 119.
        p = dict(o=o, c=c)
        leg = (1, 40, 15)
        self.assertEqual(w.grade(p, 8, 33, 42, leg, 44), 1)
        self.assertEqual(w.grade(p, 8, 39, 42, leg, 44), 3)
        o[39] = 110.
        self.assertEqual(w.grade(p, 8, 39, 42, leg, 44), 2)
        self.assertEqual(w.grade(p, 8, 39, None, leg, 44), -1)

    def test_account_partial_sale_and_no_duplicate(self):
        prices = {"A": ({1: 100., 2: 120., 3: 90.}, {3: 100.})}
        ticket = (1, 0, "A", 2, 3, 4, 0, 0)
        z, filled = w.account([ticket, ticket], prices, 0, 4, 0.)
        self.assertEqual(len(filled), 1)
        self.assertAlmostEqual(z["net"], .005)
        self.assertAlmostEqual(z["dd"], 1-10050/10200)

    def test_writeoff_unavailable_remainder_only(self):
        prices = {"A": ({1: 100., 2: 120.}, {2: 110.})}
        order = (1, 0, "A", 2, 3, 3, -1, 0)
        z, _ = w.account([order], prices, 0, 5, 0., True)
        self.assertAlmostEqual(z["net"], -.04)
        z, _ = w.account([order], prices, 0, 3, 0., True)
        self.assertAlmostEqual(z["net"], .015)

    def test_no_false_cycle_on_missing_or_duplicated_fills(self):
        t = (10, 0, "A", 15, 15, 20, 3, 16)
        unknown = (25, 0, "B", 27, 27, 27, -1, 0)
        s = w.score([t, t, unknown])
        self.assertEqual((s["full"], s["known"], s["entries"]), (1, 2, 3))

    def test_censored_second_sale_retains_first(self):
        self.assertEqual(w.fills((20, 15), "H", 20), (15, None))
        self.assertEqual(w.fills((20, 15), "L", 20), (15, 15))
        self.assertEqual(w.fills((20, 15), "P", 20), (None, None))

    def test_random_baseline_counts_each_cycle_once(self):
        c = np.r_[np.linspace(100., 120., 31), np.full(10, 100.)]
        o = np.r_[c[0], c[:-1]]
        p = dict(warm=0, c=c, o=o, sd=np.full(41, .02), t=np.arange(41), month=np.zeros(41))
        acc = {k: [] for k in w.ARMS}
        acc.update(pairs=set(), trends=0, null={k: [0., 0.] for k in w.ARMS})
        # Two draws, each with 2/3 chance of the same full cycle.
        paths = {1: (31, 31), 2: (31, 31), 32: (33, 33)}
        w.window(p, "A", 0, 41, [(1, True, False), (32, True, False)],
                 {0: [1, 2, 32]}, paths, acc)
        self.assertEqual(acc["trends"], 1)
        self.assertEqual(len(acc["RP"]), 2)
        self.assertAlmostEqual(acc["null"]["RP"][1], 8/9)
