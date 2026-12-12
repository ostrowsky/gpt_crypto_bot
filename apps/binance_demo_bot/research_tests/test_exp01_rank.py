import unittest
import numpy as np
from exp01_rank import summarize, sample_mask


class RankingTests(unittest.TestCase):
    def test_no_backfill_or_cross_group_leak(self):
        times = np.array([2,2,3,3])
        scores = np.array([1,2,1,2])
        y = np.array([[1.],[np.nan],[3.],[5.]])
        chosen, result = summarize(times,scores,y,1)
        self.assertEqual(chosen.tolist(), [1,3])
        self.assertTrue(np.isnan(result[0,0]))
        self.assertEqual(result[1,0],5)
        _, result = summarize(times,scores,y,2)
        self.assertTrue(np.isnan(result[0,0]))
        self.assertEqual(result[1,0],4)

    def test_embargo_and_sampling(self):
        t = np.arange(2000)
        rows = t[sample_mask(t,0,2000,4)]
        self.assertGreater(len(rows), 3)
        self.assertTrue(np.all(rows < 2000-192))
        self.assertTrue(np.all(np.diff(rows)==384))
