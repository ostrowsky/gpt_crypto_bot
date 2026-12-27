import unittest
import numpy as np
import audit_p6_path14 as p


class PathTests(unittest.TestCase):
    def test_exit_uses_previous_close(self):
        c = np.arange(1., 110.)
        f = np.full(len(c), .6)
        c[17] = 1
        y = p.decisions(c, np.ones(len(c)), f, 15, 16, 60)
        self.assertEqual(y.tolist(), [3, 84, 3, 3])
        c[18:] = 200
        np.testing.assert_equal(p.decisions(c, np.ones(len(c)), f, 15, 16, 60), y)

    def test_flow_and_guard(self):
        c = np.ones(110)
        flow = np.full(len(c), .7)
        flow[18] = .4
        self.assertEqual(p.decisions(c, c, flow, 15, 1, 10).tolist(), [10, 4, 10, 10])
        flow[:] = np.nan
        self.assertEqual(p.decisions(c, c, flow, 15, .9, 10).tolist(), [84, 10, 84, 84])

    def test_matched_age(self):
        v = np.array([[1., 4.], [2., 5.]])
        got, expected = p.compare(v, np.array([.75, .25]), np.array([0, 1]))
        self.assertEqual(got, 2.)
        self.assertEqual(expected, 2.)
        v = np.eye(2)
        self.assertEqual(p.compare(v, np.array([.5, .5]), np.array([0, 1])), (1., .5))

    def test_flow_window_and_gap(self):
        raw = np.ones((9, 5))
        raw[:, 0] = np.arange(9)
        spot = np.ones((9, 4))
        spot[:, 0] = raw[:, 0]*p.x.cr.STEP
        spot[:, 3] = .6
        sim = raw.copy()
        sim[:, 4] = .9
        got = p.rolling_fraction(raw, sim, spot[:-1])
        self.assertTrue(np.isnan(got[:5]).all())
        self.assertTrue(np.isnan(got[-1]))
        np.testing.assert_allclose(got[5:8], .4)
        self.assertTrue(np.isnan(p.rolling_fraction(raw, sim, spot[:0])).all())
