import unittest

import numpy as np

import audit_swing_cycle as a


class SwingTest(unittest.TestCase):
    def test_reversal_below_trough_records_peak_before_reset(self):
        c = np.r_[np.linspace(100, 110, 25), 99.]
        legs, boundary = a.swings(c, np.full(len(c), .02))
        self.assertEqual(legs, [(0, 24, 8)])
        self.assertEqual(boundary, 25)
        self.assertFalse(a.swings(c[:-1], np.full(25, .02))[0])
        self.assertFalse(a.swings(c, np.full(26, .03))[0])
        self.assertFalse(a.swings(np.delete(c, 1), np.full(25, .02))[0])

    def test_same_ticket_price_and_time(self):
        # Entry and exit indices are opens. Close 24 occurs at open 25.
        leg = (0, 24, 8)
        for e, x, px, expect in [(1, 31, 108, (True, True, True)),
                                 (1, 32, 110, (True, False, False)),
                                 (1, 25, 107, (True, True, False)),
                                 (9, 25, 110, (False, False, False)),
                                 (0, 25, 110, (False, False, False))]:
            self.assertEqual(a.hit(leg, 100, 110, e, x, 101, px), expect)
        self.assertFalse(a.hit(leg, 100, 110, 2, 25, 104, 110)[0])

    def test_no_cross_gap_or_backward_fill(self):
        self.assertEqual(a.runs(np.array([1, 1, 0, 1, 0], bool)), [(0, 2), (3, 4)])
        c = np.exp(np.arange(500) / 10000)
        t = np.arange(500) * a.STEP
        f = a.indicators(t, c, c + .01, c - .01)
        self.assertTrue(np.isnan(f["sd"][364]))
        self.assertAlmostEqual(f["sd"][365], .01)
        c[430:] *= 2
        for k, v in a.indicators(t, c, c + .01, c - .01).items():
            np.testing.assert_allclose(v[:430], f[k][:430], equal_nan=True)

    def test_closed_decision_next_open_stop_and_missing_bar(self):
        c = np.array([100., 105., 102., 103., 100.])[:, None]
        sig = np.ones((1, len(c), 1), bool)
        p = dict(c=c, o=c + .1, sd=c * 0 + .02, atr=c * 0 + 1)
        trades = a.simulate(p, sig, ["atr2"], 0, len(c))[0]
        self.assertEqual(trades, [(0, 1, 3)])
        c[1] = np.nan
        self.assertFalse(any(t[1] == 1 for t in a.simulate(p, sig, ["atr2"], 0, len(c))[0]))

    def test_capacity_cost_and_final_liquidation(self):
        price = np.full((10, 11), 100.)
        p = dict(o=price, c=price, syms=["BTCUSDT"] + [str(i) for i in range(10)])
        out = a.account(p, [(i, 1, None) for i in range(11)], 0, 10, list(range(11)), .0015)
        self.assertEqual(out["opened"], 10)
        self.assertEqual(out["missed"], 1)
        self.assertAlmostEqual(out["net"], out["btc"], places=5)
        self.assertLess(out["net"], 0)

    def test_throttle_uses_current_scores_only(self):
        f = np.ones((6, 2), bool)
        r2 = np.array([[.1, .9], [.2, .9], [.8, .3]] * 2)
        self.assertEqual(np.argwhere(a.throttle(f, r2)).tolist(), [[0, 1], [2, 0], [4, 1]])

    def test_profit_lock_waits_for_activation_then_sells_next_open(self):
        c = np.array([100., 103., 102., 110., 108., 107.])[:, None]
        op = c.copy()
        op[1] = 100
        p = dict(c=c, o=op, sd=c*0+.02, atr=c*0+4)
        trades = a.simulate(p, np.ones((1, 6, 1), bool), ["lock"], 0, len(c))[0]
        self.assertEqual(trades, [(0, 1, 5)])

    def test_gap_liquidation_does_not_mark_missing_btc(self):
        c = np.full((9, 2), 1.)
        c[4] = np.nan
        p = dict(o=c, c=c, t=np.arange(9)*a.STEP, syms=["BTCUSDT", "X"])
        result = a.historical(p, [(1, 1, 8)], 9)
        self.assertEqual(len(result["blocks"]), 2)
        self.assertEqual(result["bars"], 8)
        self.assertAlmostEqual(result["net"], .1*((1-a.COST)/(1+a.COST)-1))


if __name__ == "__main__":
    unittest.main()
