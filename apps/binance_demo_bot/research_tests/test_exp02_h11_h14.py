import unittest
import numpy as np
import exp02_h11_h14 as m


class Validation(unittest.TestCase):
    def test_H11(self):
        self.assertEqual(len(m.GRID),36)
        x = np.arange(100,dtype=float)
        self.assertEqual(m.lags(x,np.array([60]))[0].tolist(),list(range(60,3,-8)))
        a = np.full(112,-1)
        a[0] = 1
        g = m.tm.portfolio(a,0,1,False,initial=40.,minimums=np.full(112,45.1))
        with self.assertRaises(StopIteration):
            next(g)

    def test_H12(self):
        self.assertAlmostEqual(m.minimum(45,80),45.18)
        self.assertEqual(m.minimum(15,22),15.1)

    def test_H13(self):
        a = np.tile([15.,30.,45.,30.],56)
        mask = np.arange(len(a))%3!=0
        b = m.shuffle(a,mask,65001)
        np.testing.assert_equal(b[~mask],a[~mask])
        self.assertTrue(np.any(b!=a))
        for j in (0,112):
            np.testing.assert_equal(np.sort(b[j:j+112]),np.sort(a[j:j+112]))
        self.assertEqual(m.bounds([1.,3.,np.nan],2.),(.5,.75))

    def test_H14(self):
        self.assertEqual(m.trim([1,2,-3,6],.01),0)
        self.assertEqual(m.top({"X":1,"Z":10},{"X":11,"Y":1}),["X","Y"])
