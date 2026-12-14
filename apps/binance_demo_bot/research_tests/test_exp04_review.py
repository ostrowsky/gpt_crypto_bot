import unittest

import numpy as np

import exp04_review as r


class ReviewTests(unittest.TestCase):
    def test_marks(self):
        self.assertEqual(r.mark(100, 50, 45, [102, 101], 388), (-1000., -10000.))
        for t, op, close, gaps, end in [(100, 50, 45, [101], 387), (100, 50, 45, [388], 400),
                                         (100, np.nan, 45, [101], 400), (100, 50, 45, [100], 400),
                                         (100, 50, 45, [99,110], 400), (100, 50, np.nan, [101], 400)]:
            self.assertIsNone(r.mark(t, op, close, gaps, end))

    def test_exact_bases(self):
        self.assertEqual(len(r.EXCLUDE), 28)
        self.assertIn("AUDUSDT", r.EXCLUDE)
        self.assertNotIn("AUDIOUSDT", r.EXCLUDE)
        self.assertNotIn("BTTCUSDT", r.EXCLUDE)
        self.assertNotIn("BTCUSDT", r.EXCLUDE)

    def test_denominators(self):
        y = np.array([5., np.nan, 15., np.nan])
        ids = np.array([0,0,1,-1])
        s = r.composition(y,ids,["GBPUSDT","BTCUSDT"])
        self.assertEqual((s["choices"],s["ex_choices"],s["observed"],s["ex_observed"]), (3,2,2,1))
        self.assertEqual(s["retained"], 15.)

    def test_days(self):
        x = np.r_[np.ones(96)*10, 2, np.full(191, np.nan)]
        d = r.daily(x)
        self.assertTrue(np.isnan(d[2]))
        self.assertEqual(np.nanmean(d), 6)
        self.assertEqual(np.nanmean(r.daily(x, full=True)),10)
        self.assertTrue(np.allclose(r.interval(np.ones(32)*4), [4,4]))

    def test_pairs(self):
        x = r.diff(np.array([10., np.nan]),np.array([1., 6.]))
        self.assertEqual(x[0],10)
        self.assertTrue(np.isnan(x[1]))

    def test_missing(self):
        self.assertEqual(r.trim_delta(np.arange(99.)),0)
        with self.assertRaises(ValueError):
            r.match_count(100,99)
