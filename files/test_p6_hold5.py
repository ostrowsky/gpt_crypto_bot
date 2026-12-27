import unittest
import numpy as np
import pandas as pd
import audit_p6_hold5 as h


class HoldTests(unittest.TestCase):
    def test_recovered_only(self):
        self.assertAlmostEqual(h.recovered([10, 8, 11, 4]), .2)
        self.assertEqual(h.recovered([10, 9, 10]), 0)

    def test_cap_and_no_future(self):
        c = np.arange(1., 100.)
        m = np.zeros(100)
        old = h.sales(c, m, 50, 60)
        self.assertEqual(old[3:6], [66, 66, 66])
        self.assertEqual(old[8], 66)
        c[60:] = 0.5
        self.assertEqual(h.sales(c, m, 50, 60)[5], 61)
        c[61:] = 100
        self.assertEqual(h.sales(c, m, 50, 60)[5], 61)

    def test_failure_at_first_open(self):
        c = np.ones(75)
        self.assertEqual(h.sales(c, c, 50, 60), [60, 61, 66, 60, 60, 61, 60, 60, 61])

    def test_retry_costs(self):
        c = np.ones(30)
        c[10:12] = [2, .5]
        o = np.ones(30)
        o[11:13] = [3, 1.5]
        self.assertEqual(h.again(c, 0, 10), (11, 12))
        result = h.grade(o, c, 0, 10, (12, 1.2), True)
        self.assertAlmostEqual(result[0], .5*h.s.b.FEE**2-1)
        self.assertEqual(result[1:], [0, 12, 1])

    def test_unknown_and_missed_rise(self):
        self.assertIsNone(h.again(np.ones(13), 0, 10))
        c = np.ones(30)
        c[10:] = 3
        o = np.ones(30)
        o[10], o[11], o[17] = 1.1, 3, 3.1
        result = h.grade(o, c, 0, 10, (17, 2.8), True)
        self.assertGreater(result[0], 0)
        self.assertEqual(result[1], 0)

    def test_common_groups(self):
        f = pd.DataFrame([(1, t, stream, rule, 0.) for t in (1, 2)
                          for stream in h.STREAMS for rule in h.NAMES],
                         columns="month t stream rule net".split())
        f.loc[0, "net"] = np.nan
        self.assertEqual(h.paired(f, "net").index.tolist(), [(1, 2)])
