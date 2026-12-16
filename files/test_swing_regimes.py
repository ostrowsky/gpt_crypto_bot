import unittest

import numpy as np

import audit_swing_regimes as r


class RegimeTests(unittest.TestCase):
    def test_detectors_are_independent(self):
        flags = r.rules(dict(old_up=.4, up=.7, n=21, breadth=.45, gain=.12,
                             daily=.02, btc=-.01, short_high=99, close=100, higher=True,
                             rise=.05, sd=.02, r2=.8, drop=.12, spike=2.5,
                             rising=True, fading=True, mean=99, trend=True,
                             depth=2, reclaim=True, ceiling=99, width=.03,
                             narrow=True, volume=1.6))
        self.assertEqual(len(flags), 10)
        self.assertTrue(all(flags.values()))

    def test_prefix_and_gap(self):
        rng = np.random.default_rng(4)
        x = np.exp(rng.normal(0, .01, (550, 3)).cumsum(axis=0))
        p = dict(syms=["BTCUSDT", "A", "B"], c=x, high_bar=x*1.01,
                 low_bar=x*.99, volume=x**2, ma=x*.99, sd=x*0+.02,
                 ret=x-1, atr=x*.02, r2=x*0+.8, rise=x*.03,
                 high=x*1.01, floor=x*.97, don=x*1.01)
        before = r.detectors(p)
        for key, field in p.items():
            if key != "syms":
                field[500:] *= 3
                field[505] = np.nan
        for key, flags in r.detectors(p).items():
            np.testing.assert_array_equal(before[key][:500], flags[:500])
            self.assertFalse(flags[505].any())
        self.assertTrue(any(v.any() for v in before.values()))

    def test_separate_exit_profiles(self):
        c = np.array([100., 100., 105., 104., 101.5, 100., 99.])[:, None]
        p = dict(c=c, o=c, sd=c*0+.02, atr=c*0+1.)
        entries = np.zeros((3, len(c), 1), bool)
        entries[:, 0] = True
        out = r.a.simulate(p, entries, ["fast", "lock", "patient"], 0, len(c))
        self.assertEqual([v[0][2] for v in out], [4, 5, 6])

    def test_owner_slot_and_no_replacement(self):
        p = dict(syms=["BTCUSDT", "A"], o=np.ones((12, 2)), c=np.ones((12, 2)),
                 r2=np.full((12, 2), .5))
        groups = {"x": [(0, 1, 8), (1, 1, 4)], "y": [(0, 1, 3), (0, 7, 9)]}
        pool = r.merge(p, groups, ["x", "y"])
        self.assertEqual(pool[0][:4], (0, 1, 8, "x"))
        out = r.account(p, pool, 0, 12, [0, 1], .0015, capacity=1)
        self.assertEqual(out["accepted"], [(0, 1, 8)])
        self.assertEqual(out["busy"], 1)
        self.assertEqual(out["missed"], 1)
        self.assertAlmostEqual(out["net"], .9985/1.0015-1)
        self.assertAlmostEqual(sum(out["pnl"].values()), 10000*out["net"])

    def test_cash_released_before_buys_and_final_liquidation(self):
        p = dict(syms=["BTCUSDT", "A"], o=np.ones((12, 2)), c=np.ones((12, 2)))
        pool = [(0, 1, 3, "x", 1), (1, 3, None, "y", 1)]
        out = r.account(p, pool, 0, 12, [0, 1], .0015, capacity=1)
        self.assertEqual(len(out["accepted"]), 2)
        self.assertEqual(out["missed"], 0)
        self.assertAlmostEqual(out["net"], (.9985/1.0015)**2-1)

    def test_unresolved_owner_stays_until_a_gap(self):
        c = np.ones((23, 1))
        pool = [(0, 1, None, "x", 1), (0, 8, 10, "y", 1), (0, 17, None, "y", 1)]
        self.assertEqual(r.without_cap(pool, c), [(0, 1, None)])
        c[12, 0] = np.nan
        self.assertEqual(r.without_cap(pool, c), [(0, 1, None), (0, 17, None)])

    def test_balanced_cap_does_not_block_other_modes(self):
        p = dict(syms=["BTCUSDT", "A", "B", "C"], o=np.ones((10, 4)), c=np.ones((10, 4)))
        pool = [(s, 1, 5, "x" if s < 3 else "y", 1) for s in range(4)]
        r0 = r.account(p, pool, 0, 10, set(range(4)), .0015, per_mode=2)
        self.assertEqual(r0["by_mode"], {"x": 2, "y": 1})
        self.assertEqual(r0["limited"], 1)
        self.assertEqual(r0["missed"], 0)


if __name__ == "__main__":
    unittest.main()
