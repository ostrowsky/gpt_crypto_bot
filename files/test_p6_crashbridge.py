import unittest
import numpy as np
import audit_p6_crashbridge as b


class CrashTests(unittest.TestCase):
    def test_log_threshold_and_cooldown(self):
        a = np.ones((120, 50))
        a[30:, :25] *= np.exp(-.101)
        a[54:, :25] *= np.exp(-.101)
        uni = [np.array([])]+[np.arange(50)]*4
        self.assertEqual([t for t, _ in b.detect(a, uni)], [32, 57])
        a[:, 0] = np.nan
        self.assertEqual(b.detect(a, uni), [])

    def test_matched_and_unknown(self):
        p = np.ones((400, 51))
        p[24, 0] = np.nan
        p[24, 1:] = 1.1
        row = b.event(p, 0, np.arange(51))
        self.assertEqual(row[2], 50)
        self.assertAlmostEqual(row[3], .097)
        self.assertAlmostEqual(row[-1], .1)
        self.assertIsNone(b.event(p[:300], 0, np.arange(51)))

    def test_phase_no_future(self):
        labels, _ = b.regime(np.array([99, 100, 1540, 10180]), np.array([100]))
        self.assertEqual(labels.tolist(), ["outside", "day", "week", "outside"])

    def test_today_does_not_enter_ranking(self):
        z = np.ones((61*24, 6))
        z[:, 0] = b.START+np.arange(len(z))
        z[-24:, 5] = 1e6
        higher = z.copy()
        higher[:-24, 5] = 2
        universe = b.universe([(0, z), (1, higher)])
        self.assertFalse(len(universe[59]))
        self.assertEqual(universe[60].tolist(), [1, 0])
