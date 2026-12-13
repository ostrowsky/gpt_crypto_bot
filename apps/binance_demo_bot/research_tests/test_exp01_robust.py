import unittest
import numpy as np
import exp01_robust as r


class Robust(unittest.TestCase):
    def test_C1(self):
        np.testing.assert_allclose(r.weights([]),np.ones(3)/3)
        self.assertGreater(r.weights([[1,2,3]])[0],.5)

    def test_C23(self):
        p = np.array([[.01],[.01],[-.01]])
        self.assertTrue(r.accept(p,22,"vote2")[0])
        self.assertFalse(r.accept(p,22,"vote3")[0])
        self.assertFalse(r.accept(p,22,"sd25")[0])

    def test_C4(self):
        a = np.tile([100.,101.,99.,100.],(576,1))
        self.assertEqual(r.path_exit(a,False,12,6)[0],143)

    def test_C5(self):
        self.assertEqual(r.recent([0,1,288,9000],8640,30).tolist(),[True,True,True,False])

    def test_C6(self):
        self.assertEqual(r.allocation(90,100,10),15)
        self.assertEqual(r.allocation(96,100,10),30)

    def test_C7(self):
        self.assertTrue(r.timely(100,399))
        self.assertFalse(r.timely(100,400))
        self.assertFalse(r.timely(100,99))
