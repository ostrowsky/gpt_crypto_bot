import unittest
import numpy as np
import pandas as pd
import audit_p6_c_review as r


class ReviewTests(unittest.TestCase):
    def test_flow_not_current(self):
        a = np.ones((7, 4))
        a[:, 0] = np.arange(7)*r.STEP
        a[-1, 3] = 0
        self.assertEqual(r.share(a, 6, np.ones(6)), 1)
        self.assertTrue(np.isnan(r.share(a[1:], 6, np.ones(6))))
        self.assertTrue(np.isnan(r.share(a, 6, np.zeros(6))))
        a[1, 3] = 2
        self.assertTrue(np.isnan(r.share(a, 6, np.ones(6))))

    def test_reclaim(self):
        c = np.ones(42)
        c[:3] = [2, 1, 2]
        self.assertEqual(r.continuation(c, 1), (1, 0))
        c[-1] = 3
        self.assertEqual(r.continuation(c, 1), (1, 1))
        self.assertTrue(np.isnan(r.continuation(c[:-1], 1)).all())

    def test_exit_partition(self):
        self.assertEqual(r.classify(1, 0, 3, 10, .31), [1, 0, 1, 0, 0])
        self.assertEqual(r.classify(1, 0, 4, 10, .21), [0, 1, 0, 0, 1])
        self.assertEqual(r.classify(1, 0, 17, 10, .21), [0, 1, 0, 1, 0])
        self.assertTrue(np.isnan(r.classify(1, np.nan, 17, 10, .21)).all())

    def test_no_imputation(self):
        d = pd.DataFrame(np.ones((10, len(r.FIELDS))), columns=r.FIELDS)
        d = d.assign(t=42, lead=0, onset=0, correction=np.arange(10), flow=.5)
        d.loc[0, "flow"] = np.nan
        f = r.events(d).set_index("rule")
        self.assertNotIn("flow", f.index)
        self.assertAlmostEqual(f.loc["removed", "mass"], f.loc["added", "mass"])
