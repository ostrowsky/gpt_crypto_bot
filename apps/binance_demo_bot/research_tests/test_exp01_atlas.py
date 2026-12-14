import unittest
import numpy as np
import exp01_atlas as m


class Atlas(unittest.TestCase):
    def test_common_support(self):
        a = np.array([[3., 2.], [np.nan, 5.], [2., 4.]])
        np.testing.assert_equal(m.common(a), [[3., 2.], [2., 4.]])

    def test_past_quantiles(self):
        daily = np.array([[1, 0, 2], [2, 0, 6], [5, 1, 8888]], float)
        pred = m.forecast(daily, 1, 5)
        np.testing.assert_allclose(pred[0], [2.4, 4, 5.6])
        np.testing.assert_equal(pred[1], pred[-1])
        daily[-1, -1] = -1000
        np.testing.assert_equal(pred, m.forecast(daily, 1, 5))

    def test_block_weights(self):
        # A block of 10 trades is not equal to a single trade.
        x = m.interval(np.array([[1, 1], [0, 2], [1, 0]]), np.array([1, 10]),
                       np.array([20., -100.]))
        np.testing.assert_allclose(x, np.quantile([-80/11, -10, 20], [.025, .975]))

    def test_lost(self):
        self.assertRaises(ValueError, m.check_counts, 7, 8, np.array([[3, 1, 3, 1]]))
        self.assertRaises(ValueError, m.check_counts, 10, 8, np.array([[4, 1, 3, 1]]))
