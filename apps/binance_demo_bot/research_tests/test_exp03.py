import unittest
import numpy as np
import exp03 as e


class Selection(unittest.TestCase):
    def test_A(self):
        x = np.arange(160.)
        np.testing.assert_allclose(e.size(2*x, x), [.5, 1])
        self.assertIsNone(e.size(x[:-1], x[:-1]))
        self.assertIsNone(e.size(x, x*0))
        self.assertEqual(e.target(240, 5), 1452)
        self.assertFalse(e.complete(np.array([[1., np.nan], [2., 3.]]))[0])

    def test_B(self):
        f = .0022/2
        self.assertAlmostEqual(e.net([.1, .1], [1, 1], 22),
                               100*((1.1*(1-f)/(1+f))**2-1))
        self.assertEqual(e.net([], [], 44), 0)

    def test_C(self):
        x = np.arange(10.)
        self.assertAlmostEqual(e.alpha(3+x+x*x, x, x*x), 3)
        self.assertTrue(np.isnan(e.alpha(x, x, x)))
        self.assertFalse(e.accept(149, np.ones(9), np.ones(18)))
        self.assertFalse(e.accept(180, np.ones(9), np.zeros(18)))
        self.assertFalse(e.accept(180, np.zeros(9), np.ones(18)))

    def test_D(self):
        self.assertEqual(e.N, 185*112)
        self.assertEqual(e.target(e.N+238, 5), (e.N+240)*6)
        ids = np.zeros((6, e.N), int)
        mask = ids.astype(bool)
        mask[5, -16:] = True
        x = np.arange((e.N+240)*6, dtype=float)/1e6
        _, counts = e.simulate(ids, mask, x[None], x, x)
        self.assertEqual(counts.sum(), 0)
        self.assertEqual(e.report(np.zeros((185, 6, 9)), counts)["status"], "UNKNOWN")

    def test_missing_future_preserves_signal_and_invalidates_pair(self):
        ids = np.zeros((6, e.N), int)
        mask = ids.astype(bool)
        mask[0, [0, 111]] = True
        x = np.arange((e.N+240)*6, dtype=float)/1e6
        y = x.copy()
        y[1447] = np.nan
        result, counts = e.simulate(ids, mask, y[None], x, x)
        np.testing.assert_equal(counts[0, 0], [1, 1, 1])
        self.assertTrue(np.isnan(result[0, 0]).all())
