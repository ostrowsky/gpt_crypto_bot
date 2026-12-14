import unittest
import numpy as np
import exp03_s03 as s


class Horizons(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(s.H, (1, 3, 6, 12, 24, 48, 72))
        ticks = np.array([0, 36, 42, 3900, 4020])
        self.assertEqual(s.schedule(ticks, np.ones(5, bool), 3), [0, 2, 3])
        self.assertEqual(s.schedule(ticks, ticks > 0, 3), [1, 3])

    def test_past_only(self):
        a = np.ones((882, 3))
        a[:12, 2] = 5000
        self.assertTrue(s.measure(a)[0])
        a[12:, 2] = 0
        self.assertTrue(s.measure(a)[0])
        self.assertTrue(np.isnan(s.measure(a)[1]).all())
        a[0, 2] = 999
        a[1, 2] = 99999
        self.assertFalse(s.measure(a)[0])

    def test_return(self):
        a = np.ones((882, 3))
        a[18, 0] = 2
        a[29, 1] = 3
        a[30] = np.nan
        r = s.measure(a)[1]
        self.assertEqual(r[0], .5)
        self.assertTrue(np.isnan(r[1:]).all())

    def test_adjustment(self):
        x = np.arange(20.)
        a = np.stack([x, x*x, 2+x-x*x, x*0], axis=1)
        self.assertAlmostEqual(s.metrics(a, np.ones((1, 20)))[0, 1], 2)
        self.assertEqual(s.FAMILY, 126)

    def test_phase_reset_and_missing(self):
        t = np.array([0, 36, 72, 6, 4032])
        take = s.selection(t, np.ones(len(t), bool), 3)
        np.testing.assert_equal(take, [True, False, True, True, True])
        r = np.zeros((len(t), 8))
        r[0, 1] = np.nan
        a = s.replay(t, r, take)
        self.assertTrue(np.isnan(a[0, 0]).all())
        np.testing.assert_allclose(a[1, 0, :, 2], [-.022, -.035, -.044])
        report = s.analyze(t, r, take, a, np.ones((2, 185)))
        self.assertEqual(report["complete"], 184)
        self.assertEqual(report["used"], 1)
        self.assertEqual(report["status"], "UNKNOWN")

    def test_weighted_regression(self):
        a = np.random.default_rng(37).normal(size=(30, 4))
        w = np.arange(len(a)) % 4
        x = np.repeat(a, w, axis=0)
        fit = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x[:, :2]]),
                              x[:, 2]-x[:, 3], rcond=None)[0]
        self.assertAlmostEqual(s.metrics(a, w[None])[0, 1], fit[0])
