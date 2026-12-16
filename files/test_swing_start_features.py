import unittest

import numpy as np

import audit_swing_start_features as f


class StartsTest(unittest.TestCase):
    def test_bounce_is_distinct_from_early_and_other(self):
        path = np.full(24, 100.)
        self.assertEqual(f.outcomes(100, .04, path, False), (False, False))
        path[5] = 102
        path[23] = 105
        self.assertEqual(f.outcomes(100, .04, path, False), (True, True))
        self.assertEqual(f.outcomes(100, .04, path, True), (False, True))
        self.assertIsNone(f.outcomes(100, .04, path[:-1], False))
        path[10] = np.nan
        self.assertIsNone(f.outcomes(100, .04, path, False))

    def test_signal_features_cannot_read_fill_or_future(self):
        v = np.arange(1, 171, dtype=float)[:, None]
        c = 100 + v / 10
        p = dict(c=c, o=c-.3, high_bar=c+.2, low_bar=c-.4, volume=v,
                 sd=c*0+.05, ma=c-3, r2=c*0+.8, syms=["BTCUSDT"])
        before = f.features(p, [(0, 155, 158)])
        for field in ("c", "o", "high_bar", "low_bar", "volume", "ma", "sd"):
            p[field][155:] *= 3
        after = f.features(p, [(0, 155, None)])
        self.assertEqual(set(before), set(after))
        for k in before:
            np.testing.assert_allclose(before[k], after[k])
        self.assertAlmostEqual(before["volume_4h"][0], 155/np.mean(np.arange(113, 155)))

    def test_discovery_only_threshold_and_missing_feature(self):
        x = np.arange(100.)
        y = x < 10
        rule = f.tail(x, y)
        self.assertEqual(rule, (-1, 24.75))
        self.assertEqual(f.apply_tail(np.array([1., 25., np.nan]), rule).tolist(),
                         [True, False, False])

    def test_logistic_is_frozen_and_handles_constant_columns(self):
        x = np.column_stack([np.arange(100.), np.ones(100)])
        predict = f.fit(x, x[:, 0] > 70)
        self.assertGreater(predict(x)[90], predict(x)[1])
        np.testing.assert_allclose(predict(x[:5]), predict(x)[:5])

    def test_unknown_and_month_matched_control(self):
        y = np.array([1, 1, 0, 0], bool)
        chosen = np.array([1, 0, 1, 0], bool)
        days = np.array([1, 1, 2, 2])
        self.assertAlmostEqual(f.peer_delta(y, chosen, days), 0.)
        self.assertIsNone(f.peer_delta(y, ~y, days))
        self.assertIsNone(f.interval(y, chosen, np.ones(4)))

    def test_independent_rise_requires_weak_btc_and_rising_structure(self):
        v = {k: np.ones(5) for k in ("vs_btc", "ret_24h", "low_change", "signed_volume", "r2")}
        v["btc_return"] = np.array([0., .02, -.02, -.03, -.01])
        v["compression"] = np.array([.7, .7, 1.1, .6, .8])
        v["low_change"][4] = 0
        slope = np.array([.01, .01, .01, -.01, .01])
        self.assertEqual(f.independent(v, slope).tolist(), [True, False, False, False, False])


if __name__ == "__main__":
    unittest.main()
