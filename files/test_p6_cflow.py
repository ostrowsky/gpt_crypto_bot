import unittest
import numpy as np
import audit_p6_cflow as m


class Demand(unittest.TestCase):
    def test_unavailable_mass(self):
        x = np.arange(6.)
        y = -x.copy()
        y[-1] = np.nan
        np.testing.assert_allclose(m.stage(x, y, 2), [0, 0, .25, .25, 0, .5])
        np.testing.assert_allclose(m.stage(x, y, 1), [0, 0, 0, 0, 0, 1])

    def test_ties(self):
        np.testing.assert_allclose(m.stage(np.ones(6), np.ones(6), 1), np.ones(6)/6)

    def test_lag(self):
        a = np.array([[i*m.x.cr.STEP, i] for i in (3, 9, 10)])
        np.testing.assert_allclose(m.interest(a, np.array([10, 11])), [np.log(3), np.nan])

    def test_closed_windows(self):
        a = np.array([[i*m.x.cr.STEP, 1, 20, i] for i in range(13)])
        bars = np.ones((13, 5))
        bars[:, 0] = np.arange(13)
        a[-1, -1] = 999
        np.testing.assert_allclose(m.dynamics(a, bars, bars, np.array([12])), [[.05, .15, .30]])
        a[0, 1] = 0
        np.testing.assert_allclose(m.dynamics(a, bars, bars, np.array([12])), [[.05, .15, np.nan]])

    def test_last_trough(self):
        a = np.array([[1.]*15+[1., 4., 2.]])
        np.testing.assert_allclose(m.recovery(a), [[np.log(2)/2, .5]])
