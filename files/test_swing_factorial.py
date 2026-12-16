import unittest

import numpy as np

import audit_swing_factorial as f


def market(n=64):
    x = np.full((n, 3), 100.)
    return dict(syms=["BTCUSDT", "A", "B"], c=x.copy(), o=x.copy(), ma=x.copy(),
                low_bar=x-1, volume=x*2, rise=x*0, r2=x*0+.5, floor=x-3,
                sd=x*0+.02, atr=x*0+1., ret=x*0, t=np.arange(n)*f.a.STEP)


class FactorialTests(unittest.TestCase):
    def test_feature_clock(self):
        p = market()
        pool = [(1, 54, 61, "market", 2)]
        data = f.features(p, pool)
        for k, x in p.items():
            if k not in ("t", "syms"):
                x[54:] *= 3
        np.testing.assert_array_equal(data, f.features(p, [(1, 54, None, "market", 2)]))

    def test_label_excludes_unresolved_and_late_price(self):
        p = market()
        p["c"][52, 1] = 130
        p["o"][45, 2] = 120
        pool = [(i, 45, None, "market", 1) for i in range(3)]
        known = np.ones_like(p["c"], bool)
        known[45, 0] = False
        truth = known, {(1, 45): 0, (2, 45): 0}, [(40, 52, 46)]
        y = f.targets(p, pool, truth)
        self.assertTrue(np.isnan(y[0, 0]))
        np.testing.assert_allclose(y[1], [1., 8/6, np.log(1.3)])
        self.assertEqual(y[2, 0], 0)

    def test_exit_uses_closed_bar(self):
        p = market()
        p["c"][52, 1] = 106
        p["rise"][46, 1] = .05
        p["ret"][52, 1] = -.01
        out = f.exhaustion(p, [(1, 50, 51, "market", 1)], 64)
        self.assertEqual(out, [53])
        p["c"][50, 1] = 95
        self.assertEqual(f.exhaustion(p, [(1, 50, None, "market", 1)], 64), [51])

    def test_swaps_charge_both_and_require_elapsed_day(self):
        p = market()
        p["ret"][:, 1:] = [-.03, .05]
        p["rise"][:, 1:] = [-.02, .04]
        p["c"][50:, 1:] = [98, 102]
        p["c"][54:56, 2] = [103, 104]
        pool = [(1, 50, 61, "market", 1), (2, 55, 60, "solo", 1),
                (2, 56, 61, "solo", 1)]
        orders = f.schedule(p, pool, [None]*3, np.ones(3), "S", {1, 2})
        r = f.account(p, orders, 0, 64, .0015, True, capacity=1)
        self.assertEqual(r["tickets"], [(1, 50, 56), (2, 56, 61)])
        self.assertEqual(r["swaps"], 1)
        self.assertEqual(r["evictions"], {0: 1})
        self.assertAlmostEqual(r["final"], 10000*(.9985/1.0015)**2)

    def test_intra_bar_replacement_does_not_fund_earlier_purchase(self):
        p = market()
        p["c"][55, 1] = 93
        p["o"][56, 1] = 110
        p["ret"][55, 1] = p["rise"][55, 1] = -.02
        orders = {50: [(1, 60, False, 1.)],
                  56: [(0, 60, False, 1.), (2, 60, True, 1.)]}
        row = f.account(p, orders, 0, 64, 0., True, capacity=2)
        self.assertEqual(row["amounts"], [5000., 5000., 5250.])
        self.assertEqual(row["evictions"], {0: 2})

    def test_rank_filter_priority_and_duplicate(self):
        p = market()
        pool = [(1, 50, 61, "market", 1), (2, 50, 61, "solo", 1),
                (2, 52, 60, "market", 1), (1, 53, 60, "solo", 1)]
        orders = f.schedule(p, pool, [None]*4, np.array([1., 1.4, 2., .9]), "R", {1, 2})
        r = f.account(p, orders, 0, 64, .0015, False)
        self.assertEqual(r["tickets"], [(2, 50, 61), (1, 50, 61)])
        self.assertEqual(r["busy"], 1)

    def test_censor_and_flatten(self):
        p = market()
        orders = f.schedule(p, [(1, 50, 62, "market", 1)], [None], [1.], "E", {1})
        r = f.account(p, orders, 0, 64, .0015, False)
        self.assertEqual(r["tickets"], [(1, 50, None)])
        self.assertAlmostEqual(r["final"], 10000*(.9+.1*.9985/1.0015))
