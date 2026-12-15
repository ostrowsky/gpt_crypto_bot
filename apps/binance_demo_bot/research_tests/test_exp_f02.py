import unittest
import numpy as np
import exp_f02 as m


class Screen(unittest.TestCase):
    def test_prior(self):
        ft = np.array([0,32,64])
        r = np.array([.01,-.02,0.])
        self.assertEqual(m.prior(ft,r,32),(0,.01))
        self.assertEqual(m.prior(ft,r,65),(64,0.))
        for tick in (0,97):
            with self.assertRaises(ValueError):
                m.prior(ft,r,tick)

    def test_liquidity(self):
        t = np.arange(10)
        q = np.full(10,62500.)
        q[5] = 1
        self.assertTrue(m.allowed(t,q,5))
        self.assertFalse(m.allowed(t,q,6))
        self.assertFalse(m.allowed(t[2:],q[2:],5))

    def test_random(self):
        w = m.weights(np.array([1,1,1,2]),np.array([0,0,1,0]),[True,False,True,False])
        np.testing.assert_equal(w,[.5,.5,1,0])

    def test_margin(self):
        self.assertFalse(m.breach([1.1,1.5],[0.,0.],[.001,.001]))
        self.assertTrue(m.breach([1.1,1.99],[0.,0.],[.001,.001]))
        self.assertTrue(m.breach([1.95,1.4],[-.05,.2],[.001,.001]))

    def test_cash(self):
        # Each row reserves 6000; no re-use before release.
        rows = [(0,2,100.),(1,3,90.),(2,4,-6000.),(3,5,100.),(4,6,2.)]
        a = m.account(rows,6000)
        self.assertEqual((a["taken"],a["skipped"],a["end"]),(2,3,4100.))
        self.assertIsNone(m.account([(1,3,None)],6000)["end"])
        self.assertEqual(m.account([(1,3,None)],6000,True)["end"],4000.)

    def test_missing(self):
        x = np.ones((100,4))
        x[3,1] = np.nan
        x[4] = 100
        s = m.infer(x,14)
        self.assertEqual(s["days"],99)
        self.assertEqual(s["blocks"],6)
        np.testing.assert_allclose(s["mean"],2.)

    def test_aggregate(self):
        self.assertEqual(m.capacity([(1,"X",.006),(1,"X",.005),(1,"Y",.009)]),(1,2))
