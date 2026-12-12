import unittest
import numpy as np
from exp01_h02 import matched, replay


class H02Tests(unittest.TestCase):
    def test_common_support(self):
        t = np.arange(581)*300000
        prices = np.ones(581)*100
        prices[4] = 101
        indices, gain = matched(t, prices, prices)
        self.assertEqual(indices.tolist(), [4])
        self.assertEqual(gain.shape, (1, 2, 9))
        self.assertEqual(gain[0, 0, 0], 0)
        self.assertLess(gain[0, 0, -1], 0)
        self.assertEqual(gain[0, 1, -1], 0)
        t[500:] += 300000
        self.assertFalse(len(matched(t, prices, prices)[0]))

    def test_no_future_entry_filter(self):
        data = np.full((300, 4), 100.)
        data[5] = np.nan
        result = replay(data, 0, 60, 22)
        self.assertEqual(result["entries"], 1)
        self.assertTrue(result["unknown"])

    def test_stops_and_cost(self):
        data = np.full((300, 4), 100.)
        data[1, 3] = 90
        result = replay(data, 0, 5, 22)
        self.assertEqual(result["entries"], 1)
        self.assertLess(result["equity"], 97)
        self.assertTrue(result["stopped"])
