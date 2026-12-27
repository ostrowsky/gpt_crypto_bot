import unittest
import numpy as np
import audit_p6_broad27 as b
import audit_live_broad27 as a


class BroadTests(unittest.TestCase):
    def test_lifecycle(self):
        g = a.pd.DataFrame({"sym": ["BTCUSDT"]*4, "tf": ["1h", "1h", "15m", "1h"],
                            "hour": [10, 11, 12, 13], "sec": [1, 2, 3, 4],
                            "action": ["buy_candidate"]*3+["sell_candidate"]})
        result, opened = a.pairs(g)
        self.assertEqual(opened, 1)
        self.assertEqual(result.hour.tolist(), [10])
        self.assertEqual(result.end.tolist(), [13])

    def test_exit_equivalence(self):
        for start in [0, 1, 2]:
            rng = np.random.default_rng(start)
            c = np.exp(np.cumsum(rng.normal(.001, .025, 800)))
            o = np.r_[1, c[:-1]]
            sd = np.full(len(o), .03)
            atr = c*.015
            ix = np.arange(20, len(c))
            sold = b.exits(o, c, sd, atr, start, ix)
            for i, sale in zip(ix, sold):
                expected = b.s.ordinary((0, start, o, c, sd, atr), i)
                if np.isnan(expected):
                    self.assertEqual(sale, len(c))
                else:
                    self.assertAlmostEqual(o[sale]/o[i]*b.FEE-1, expected)

    def test_cut_and_cap(self):
        d = np.array([[4, 0, 6, .8], [4, 1, 7, -.2], [4, 2, 8, -.9], [5, 3, 6, .1]])
        i, y = b.training(d, 8)
        np.testing.assert_equal(i, [0, 1])
        np.testing.assert_allclose(y, [25, -25])

    def test_previous_days_only(self):
        score = np.arange(91*6*3.).reshape(-1, 3)
        before = b.floors(score)
        score[-6:] = 10000
        self.assertEqual(before[-1], b.floors(score)[-1])
        self.assertTrue(np.isinf(before[:90]).all())
        self.assertEqual(before[-1], sorted(score[:540].reshape(90, 6, 3).max(1).ravel())[-135])

    def test_accuracy_is_rolling(self):
        t = np.arange(100)
        signals = np.zeros(100)
        signals[[0, 2, 5, 21, 22]] = 1
        self.assertEqual(a.evaluated_count(t, signals, 25*3600+30, 3600), 3)
        self.assertEqual(a.evaluated_count(t, signals, 25*3600+30, 3600, 6), 1)

    def test_transition_not_bootstrap(self):
        e = dict(previous_state=None, action="buy_candidate")
        self.assertIsNone(a.kind(e, "trace"))
        e["previous_state"] = "watch"
        self.assertEqual(a.kind(e, "trace"), "buy_candidate")

    def test_recovery_waits_one_open(self):
        op = np.array([[9.], [10.], [11.], [12.]])
        self.assertEqual(a.recovery(op, b.NAMES[0], a.START, 10), a.START+3)
        op[1] = np.nan
        self.assertIsNone(a.recovery(op, b.NAMES[0], a.START, 10))

    def test_near_uses_unknown_neighbor(self):
        d = np.zeros((12, 16))
        d[:, 1] = d[:, 15] = np.arange(12)
        d[1, 3] = np.nan
        self.assertTrue(np.isnan(b.peers(d, 0)[1]))
