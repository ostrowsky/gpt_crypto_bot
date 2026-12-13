import unittest
import numpy as np
import exp02_h01_h04 as m


class Selection(unittest.TestCase):
    def test_H04_A(self):
        path = [101.]*13+[104.,103.,100.]
        self.assertEqual(m.split_net(path,112),(4.,-4.))
        self.assertEqual(m.split_net(path,0),(0.,0.))

    def test_H01(self):
        np.testing.assert_equal(m.threshold(["up","down","flat","unknown"]),[22,60,35,35])

    def test_H02(self):
        x = np.zeros((10,31))
        x[7,:15] = .1
        x[0,-1] = np.nan
        b = m.breadth(x)
        self.assertEqual(b[0],.5)
        x[-1] = 10
        self.assertEqual(m.breadth(x)[0],.5)
        self.assertTrue(np.isnan(m.breadth(x[:,:29])[0]))

    def test_H03(self):
        a = np.array([[4.,1.,1.,1.,1.,1.,np.nan,np.nan],[4.,1.,1.,1.,1.,np.nan,np.nan,np.nan]])
        delta = m.relative(a)
        self.assertEqual(delta[0],3)
        self.assertTrue(np.isnan(delta[1]))

    def test_H04(self):
        np.testing.assert_equal(m.mature(np.array([1,2,3]),11),[True,True,False])
        x = np.arange(80,dtype=float).reshape(40,2)
        x[1,1] = np.nan
        y = np.arange(40)>=20
        p = m.predict(x,y,x)
        self.assertGreater(p[-1],p[0])
        self.assertAlmostEqual(p[0],m.predict(x,y,np.vstack((x[0],[1e6,1e6])))[0])
        self.assertAlmostEqual(m.ap(np.array([1,0,1]),np.array([.5,.5,.5])),2/3)
