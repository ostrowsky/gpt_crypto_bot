import unittest
import numpy as np
import audit_p6_cdemand as m


class DemandIsolation(unittest.TestCase):
    def test_fallback(self):
        w = m.choose(np.arange(3), np.ones((3, 2)), np.ones((3, 5)), np.array([1, 0, 0], bool))
        for name in m.ARMS:
            np.testing.assert_equal(w[name], [0, 0, 1])

    def test_availability(self):
        z = np.ones((3, 5))
        z[0, 0] = 2
        w = m.choose(np.arange(3), np.ones((3, 2)), z, np.array([1, 1, 0], bool))
        np.testing.assert_equal(w["availability"], [0, 1, 0])
        np.testing.assert_equal(w["route"], [.5, .5, 0])
        np.testing.assert_equal(w["change"], [0, 0, 1])
        for weights in w.values():
            self.assertAlmostEqual(weights.sum(), 1)

    def test_partial_tie(self):
        w = m.choose(np.ones(3), np.ones((3, 2)), np.ones((3, 5)), np.array([1, 1, 0], bool))
        np.testing.assert_allclose(w["steady"], np.ones(3)/3)
        np.testing.assert_allclose(w["joint"], [.5, .5, 0])

    def test_terminal_spike_and_flip(self):
        feed = np.array([[i*m.x.cr.STEP, 1, 10, 5] for i in range(7)])
        feed[-2:, 3] = [9, 1]
        bars = np.ones((7, 5))
        bars[:, 0] = np.arange(7)
        np.testing.assert_allclose(m.persistence(feed, bars, bars, np.array([6])), [[.1, .4]])
        sim = bars.copy()
        sim[5, 4] = .9
        np.testing.assert_allclose(m.persistence(feed, bars, sim, np.array([6])), [[.5, 0]])
        feed[0, 2] = 0
        self.assertTrue(np.isnan(m.persistence(feed, bars, sim, np.array([6]))).all())
