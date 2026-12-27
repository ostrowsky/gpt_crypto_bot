import unittest
import numpy as np
import audit_p6_froute as m


class FRouteTests(unittest.TestCase):
    def test_parallel_denominators(self):
        a = m.pd.DataFrame(dict(seed=0, metric="net", rotation=[.1, .1],
                                defense=[.1, 0], combined=[0, 0], rotation_id=0,
                                defense_id=[0, -1], combined_id=-1))
        b = m.pd.DataFrame(dict(seed=[0], net=[.05]))
        z = m.parallel(a, b).set_index("rule")
        self.assertAlmostEqual(z.loc["combined", "emitted"], .05)
        self.assertAlmostEqual(z.loc["combined", "opportunity"], .05/3)

    def test_trigger(self):
        n = np.full(220, 50)
        hits = np.zeros(220)
        hits[[0, 1, 96, 97, 194]] = 25
        n[0] = 49
        self.assertEqual(m.crash.detect(n, hits), [1, 194])

    def test_gate(self):
        self.assertLess(m.cluster_lower(np.ones(5), np.ones(5)), 0)
        self.assertGreater(m.cluster_lower(np.ones(5), np.arange(5)), 0)
        self.assertLess(m.cluster_lower(np.array([-1., 0., 1.]), np.arange(3)), 0)

    def test_no_unresolved_or_future(self):
        ts = np.arange(31)
        y = np.zeros((31, 5))
        y[:25, 4] = 1
        y[25:, 2] = 100
        long = np.ones(31)
        args = ts, ts+5, y, ts//5, np.ones((31, 2)), long, long*0, np.zeros(31)
        self.assertEqual(m.pick(30, *args), (4, [4]*6))
        long[-1] = 0
        self.assertEqual(m.pick(30, *args)[1][-2:], [-1, -1])
        args[-1][-1] = 1
        self.assertEqual(m.pick(30, *args)[1][-2:], [1, -1])

    def test_empty_prior(self):
        prior = np.array([1., 2.])
        np.testing.assert_equal(m.shrink(np.empty((0, 2)), prior), prior)
