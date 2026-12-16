import unittest

import numpy as np

import audit_swing_extension as x
from test_swing_factorial import market


class ExtensionTests(unittest.TestCase):
    def test_quiet_growth_and_causal_clock(self):
        p = market(210)
        p["low_bar"][:, 1] = np.linspace(90, 99, 210)
        p["ret"][:, 1] = .01
        p["rise"][185:, 1] = .02
        p["r2"][:, 1] = .7
        p["volume"][:, 1] = 0
        first = x.smooth(p)
        self.assertEqual(np.flatnonzero(first[:, 1]).tolist(), [185])
        p["low_bar"][186:, 1] = 10
        np.testing.assert_array_equal(x.smooth(p)[:186], first[:186])

    def test_groups_use_past_turnover(self):
        p = market(210)
        p["sd"][:] = [.021, .05, .07]
        p["volume"][:, 2] *= 2
        p["volume"][200:, 1] *= 5
        groups = x.groups(p, 1)
        self.assertEqual(groups[199].tolist(), [0, 2, 1])

    def test_hold_horizon_and_gaps(self):
        p = market(100)
        p["o"][73, 1] = 102
        p["c"][69, 2] = np.nan
        _, y = x.hold_data(p)
        self.assertAlmostEqual(y[60, 1], 1.)
        self.assertTrue(np.isnan(y[60, 2]))
        self.assertTrue(np.isnan(y[-13:]).all())

    def test_exit_acceleration_loss_timeout_and_censor(self):
        p = market(90)
        p["extra"] = p["c"]*0+.2
        self.assertEqual(x.sell(p, 1, 50, 60, 90), 66)
        self.assertIsNone(x.sell(p, 1, 50, 60, 63))
        p["c"][61, 1] = 95
        self.assertEqual(x.sell(p, 1, 50, 60, 90), 62)
        p["c"][54, 1] = 110
        p["extra"][54, 1] = -.2
        self.assertEqual(x.sell(p, 1, 50, 60, 90), 55)

    def test_regime_specific_hurdles(self):
        predictions = np.array([[.03, .02, -.001, -.001]+[-.04]*4]*2)
        state = np.array([1, 0])
        result = x.risk_margin(predictions, state, True)
        self.assertGreater(result[0], 0)
        self.assertLess(result[1], 0)
        self.assertTrue((x.risk_margin(predictions, state, False) < 0).all())

    def test_size_and_correlation(self):
        p = market(150)
        p["sd"][:] = .04
        p["c"][:] = np.exp(np.sin(np.arange(150)[:, None]/5))
        self.assertAlmostEqual(x.weight(p, 110, 1, [], 0), .1)
        self.assertAlmostEqual(x.weight(p, 110, 1, [2], 0), .05)
        p["c"][110:, 2] *= 50
        self.assertAlmostEqual(x.weight(p, 110, 1, [2], .02), .065)
        orders = {110: [(1, 120, None), (2, 120, None)]}
        out = x.h.account(p, orders, [(0, 149, {1, 2})], 0, False,
                          sizing=lambda i, s, book: x.weight(p, i, s, book, 0))
        np.testing.assert_allclose(out["debits"], [1000., 500.])

    def test_smooth_can_recover_rejected_but_not_replace_accepted(self):
        pool = [(0, 12, 18, "market", 1), (1, 12, 26, "solo", 1)]
        extra = [(0, 12, 28, .9), (1, 12, 22, .8), (2, 12, 19, .95)]
        args = pool, extra, [True, False], [.1, .1], [.01, .02]
        self.assertEqual(len(x.orders_for(*args, False)), 1)
        orders = x.orders_for(*args, True)
        self.assertEqual([v[:4] for v in orders], [(0, 12, 18, False),
                                                   (2, 12, 19, True), (1, 12, 22, True)])
        self.assertEqual(len(set(x.ARMS)), 32)

    def test_cash_is_never_borrowed(self):
        p = market()
        p["c"] = p["o"] = np.full((64, 12), 100.)
        orders = {20: [(s, 45, None) for s in range(12)]}
        out = x.h.account(p, orders, [(0, 64, set(range(12)))], 0., False,
                          sizing=lambda *_: .16)
        self.assertEqual(out["debits"], [1600.]*6+[400.])
        self.assertEqual(out["final"], 10000.)
        self.assertEqual(out["missed"], 5)
