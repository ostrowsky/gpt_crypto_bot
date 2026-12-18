"""Regression tests for the P6 independent exit study."""
import unittest
import numpy as np
import audit_p6_crest as m


def path():
    n = 112
    c = np.full(n, 100.)
    c[10:20] = np.linspace(100., 102., 10)
    c[20:37] = np.linspace(103., 112., 17)
    c[37:] = 110.5
    return dict(t=np.arange(n), o=np.r_[100., c[:-1]], c=c, h=c+1, l=c-1,
                atr=np.full(n, 2.), sd=np.full(n, .02), v=np.ones(n))


def row():
    return [10, 0, "x", 50, [30, 45, 49], [[32, True, False, False, 0],
            [35, False, True, True, 1]], [33, 107], 2, 33]


class TimingTests(unittest.TestCase):
    def test_low_is_prefix_only_and_resets(self):
        c = np.array([10, 11, 10.9, 10.1, 11, 9.9, 15.])
        sd = np.full(7, .02)
        out = m.origins(c, sd, 0)
        self.assertEqual(out.tolist(), [0, 0, 0, 3, 3, 5, 5])
        for k in range(1, len(c)):
            np.testing.assert_array_equal(m.origins(c[:k], sd[:k], 0), out[:k])

    def test_mature_requires_age_size_and_prebuy_crossing(self):
        self.assertTrue(m.observed(100., .02, 24, 112., 103., 102.))
        self.assertFalse(m.observed(100., .02, 23, 112., 103., 102.))
        self.assertFalse(m.observed(100., .03, 24, 112., 103., 102.))
        self.assertFalse(m.observed(100., .02, 24, 112., 104., 102.))
        self.assertFalse(m.observed(100., .02, 24, 112., 101., 105.))

    def test_hold_immature_and_protect_mature(self):
        p = path()
        start = m.origins(p["c"], p["sd"], 0)
        x, guard, zone = m.trace(p, start, 15, 23)
        self.assertEqual((x, guard), (38, 65))
        self.assertGreaterEqual(zone[0][0], 35)
        self.assertTrue(next(z[1] for z in zone if z[0] == 38))
        self.assertEqual(m.trace(p, start, 15, 37)[0], 37)

    def test_later_data_cannot_change_closed_features(self):
        p = path()
        start = m.origins(p["c"], p["sd"], 0)
        before = m.trace(p, start, 15, 23)
        for key in ("o", "c", "h", "l", "v"):
            p[key][38:] *= 1.5
        after = m.trace(p, m.origins(p["c"], p["sd"], 0), 15, 23)
        self.assertEqual(before[0], after[0])
        self.assertEqual([z for z in before[2] if z[0] <= 38], [z for z in after[2] if z[0] <= 38])

    def test_reset_stops_extension(self):
        p = path()
        p["c"][25] = 95.
        low = m.origins(p["c"], p["sd"], 0)
        self.assertEqual(m.trace(p, low, 15, 23)[:2], (26, 26))
        self.assertEqual(m.trace(p, low, 15, 30)[:2], (30, 30))

    def test_volume_precedes_current_bar(self):
        p = path()
        p["v"][36] = 2
        p["c"][36] = 120.
        p["h"][36] = 130.
        weak, surge, impulse, f = m.cues(p, 36, 10, 36, 101., 101.)
        self.assertTrue(surge and impulse and not weak)
        self.assertEqual(len(f), len(m.FEATURES))
        self.assertAlmostEqual(f[m.FEATURES.index("volume")], np.log(3))

    def test_actions_cannot_change_past_or_use_truth(self):
        x = row()
        pred = [-1., .5]
        expected = [30, 30, 45, 32, 35, 35, 35, 32]
        for truth in (None, [], [35, 150.]):
            x[6] = truth
            self.assertEqual([m.decide(x, pred, k) for k in
                              ("", "BCDE", "A", "AB", "AC", "AD", "AE", "ABCDE")], expected)

    def test_unknown_and_execution_delay(self):
        p = path()
        prices = {"x": (0, p["o"], p["c"], None)}
        self.assertEqual(m.ticket(row(), 35, prices)[6], 3)
        self.assertEqual(m.ticket(row(), 49, prices, 1)[6], -1)
        x = row()
        x[6] = None
        self.assertEqual(m.ticket(x, 35, prices)[6], -1)

    def test_constant_probability_unique_and_fallback(self):
        p = path()
        prices = {"x": (0, p["o"], p["c"], None)}
        x = row()
        x[6] = [33, 101.]
        stats = m.hazard_control([x, x], prices, .5)
        self.assertEqual(stats["expected"], 1-.25**2)
        self.assertEqual(stats["accelerated"], 1.5)
        self.assertEqual(m.immediate(x, False), 30)
        self.assertEqual(m.immediate(x, True), 32)

    def test_restricted_delay_leaves_earlier_exit_untouched(self):
        p = path()
        prices = {"x": (0, p["o"], p["c"], None)}
        p["c"][29] = 90
        self.assertEqual(m.guarded(row(), 45, prices), 30)
        self.assertEqual(m.guarded(row(), 25, prices), 25)

    def test_step_requires_positive_paired_gain_on_both_windows(self):
        data = {n: dict(arms=dict(P6=dict(known=150, full=7, precision=7/150),
                                    A=dict(known=150, full=8, precision=8/150, vs_parent=dict(net=1))))
                for n in m.p6.WINDOWS}
        self.assertTrue(m.eligible(data, "P6", "A"))
        data["test"]["arms"]["A"]["vs_parent"]["net"] = 0
        self.assertFalse(m.eligible(data, "P6", "A"))
