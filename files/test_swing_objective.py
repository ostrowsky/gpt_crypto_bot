import unittest
from unittest.mock import patch

import numpy as np

import audit_swing_objective as o
from test_swing_factorial import market


class ObjectiveTests(unittest.TestCase):
    def test_bear_no_buy_bull_and_sideways(self):
        x = np.array([1., -1., 1., 1., 1.])
        gate, state = o.regimes(x, x, np.array([.6, .3, .48, .48, .6]),
                                np.array([30, 30, 30, 30, 19]), x*2, x, x,
                                np.array([.1, .9, .7, .6, .9]))
        self.assertEqual(gate.tolist(), [True, False, True, False, False])
        self.assertEqual(state.tolist(), [1, -1, 0, 0, -2])

    def test_joint_horizons_and_gap(self):
        p = market(150)
        p["c"][57, 1] = 110
        p["low_bar"][60, 1] = 80
        p["c"][110, 2] = np.nan
        y = o.outcomes(p, [(1, 40, None, "", 1), (2, 40, None, "", 1),
                           (1, 80, None, "", 1)])
        np.testing.assert_allclose(y[0], [.1, 0, 0, 0, -.01, -.2, -.2, -.2])
        self.assertTrue(np.isnan(y[1:]).all())

    def test_exit_priority_and_gain(self):
        p = market(90)
        p["c"][56:60, 1] = 110
        pool = [(1, 50, 61, "solo", 1), (1, 58, 59, "solo", 1)]
        events = np.zeros_like(p["c"], bool)
        events[[51, 57, 59], 1] = True
        self.assertEqual(o.accelerate(p, pool, events, 90), [58, 59])
        self.assertEqual(o.accelerate(p, [(1, 50, None, "", 1)], events, 58), [None])

    def test_outcome_price_cutoff(self):
        p = market()
        p["c"][50, 1] = 120
        p["o"][51, 1] = 119
        pool = [(1, 22, 51, "", 1), (1, 22, None, "", 1), (2, 22, 31, "", 1)]
        truth = np.ones_like(p["c"], bool), {(1, 22): 0}, [(20, 50, 25)]
        y = o.utility(p, pool, truth, 52)
        self.assertAlmostEqual(y[0], .995)
        self.assertTrue(np.isnan(y[1]))
        self.assertAlmostEqual(y[2], -.05)
        self.assertTrue(np.isnan(o.utility(p, pool, truth, 51)[0]))

    def test_peak_feature_clock_and_purge(self):
        p = market(150)
        p["high_bar"] = p["c"]+1
        p["don"] = p["c"].copy()
        p["c"][90, 1] = 110
        x, eligible, _, labels = o.peaks(p)
        self.assertTrue(eligible[90, 1])
        self.assertEqual(labels[90, 1], 1)
        p["c"][91:, 1] = 120
        after, _, _, changed = o.peaks(p)
        np.testing.assert_allclose(x[:91], after[:91])
        self.assertEqual(changed[90, 1], 0)
        self.assertTrue(np.isnan(changed[-18:]).all())

    def test_selection_and_order(self):
        pool = [(0, 5, 9, "", 1), (1, 5, 9, "", 1), (2, 5, 9, "", 1)]
        ac = np.array([True, True, False])
        orders = o.schedule(pool, [9]*3, ac, np.array([1., 5., 0.]),
                            np.array([2., 1., 3.]), "RFO")
        self.assertEqual(orders[5], [(0, 9, None), (1, 9, None)])
        self.assertEqual(len(set(o.ARMS)), 32)

    def test_train_and_apply_all_models_on_purged_prefix(self):
        n = 1520
        p = market(n)
        p["t"] = np.r_[o.a.ms("2017-08-17")+np.arange(200)*o.a.STEP,
                       o.a.ms("2023-02-01")+np.arange(1300)*o.a.STEP,
                       o.a.ms("2024-01-01")+np.arange(20)*o.a.STEP]
        rng = np.random.default_rng(7)
        rows = rng.normal(size=(1350, 4))
        pool = [(1, e, None, "solo", 1) for e in range(150, 1500)]
        x = rng.normal(size=(n, 3, 4))
        flags = np.ones((n, 3), bool)
        y = (x[:, :, 0] > 0).astype(float)
        with (patch.object(o.f, "features", return_value=rows),
              patch.object(o, "outcomes", return_value=rng.normal(size=(1350, 8))),
              patch.object(o, "peaks", return_value=(x, flags, flags, y)),
              patch.object(o.a, "labels", return_value=None),
              patch.object(o, "utility", side_effect=lambda p, v, *_: rows[:len(v), 0]),
              patch.object(o, "save") as save):
            (multi, direct, cut), _, (top, _, _) = o.train(p, pool, 1500)
        record = save.call_args.args[1][2024]
        self.assertEqual(record["top"], (1500-18)*3)
        self.assertEqual(record["forecast"], 1267)
        self.assertEqual(record["objective"], 1170)
        self.assertEqual(o.forecast(multi, rows[:5]).shape, (5,))
        self.assertTrue(np.isfinite(direct.predict(rows[:5])-cut).all())
        self.assertTrue(top[1500:].any())
