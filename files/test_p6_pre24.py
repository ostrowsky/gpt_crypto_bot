import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import audit_p6_pre24 as a


class Pre24(unittest.TestCase):
    def test_cut_boundary(self):
        z = np.ones((8,6))
        z[:,0] = np.arange(a.END-5,a.END+3)
        self.assertEqual(len(a.cut(z)),5)
        self.assertLess(a.cut(z)[-1,0],a.END)

    def test_replay(self):
        z = np.ones((4800,6))
        z[:,0] = a.FIRST+np.arange(len(z))
        c = np.exp(np.cumsum(np.random.default_rng(1).normal(0,.005,len(z))))
        z[:,4] = c
        z[:,1] = np.r_[1,c[:-1]]
        z[:,2] = np.maximum(z[:,1],c)*1.001
        z[:,3] = np.minimum(z[:,1],c)*.999
        _,r = a.block(z,0)
        self.assertTrue(len(r))
        self.assertTrue((r[:,7]==1).any())
        self.assertTrue(np.all(r[np.isfinite(r[:,10]),10]>r[np.isfinite(r[:,10]),1]))

    def test_one_position_and_fee(self):
        s = pd.DataFrame(dict(sym=["X","X"],sid=0,entry=[0,1],exit=2,hit=False,leg=-1))
        with patch.object(a,"END",3),patch.object(a,"START",0):
            r = a.book(s,np.array([[1.],[1.],[2.]]),np.ones(3),0)
        self.assertEqual(r[0],1)
        self.assertAlmostEqual(r[2],.95+.10*a.b.FEE)
        self.assertEqual(r[-2],0)

    def test_twenty_slots(self):
        s = pd.DataFrame(dict(sym=list(map(str,range(24))),sid=range(24),
                              entry=np.arange(24),exit=np.nan,hit=False,leg=-1))
        with patch.object(a,"END",24),patch.object(a,"START",0):
            r = a.book(s,np.ones((24,24)),np.ones(24),0)
        self.assertEqual(r[0],20)
        self.assertEqual(r[-2],20)

    def test_same_hour_draw(self):
        g = pd.DataFrame(dict(sym=["A","B","C"],entry=[3,3,4],hit=[True,False,False],leg=[1,-1,-1]))
        self.assertAlmostEqual(a.expected(g,g.iloc[[1]],"entry"),.5)

    def test_gap_stress(self):
        s = pd.DataFrame(dict(sym=["X"],sid=0,entry=[0],exit=np.nan,hit=False,leg=-1))
        px = np.ones((170,1))
        with patch.object(a,"END",170),patch.object(a,"START",0):
            px[1:20] = np.nan
            self.assertEqual(a.book(s,px,np.ones(170),0,True)[-2:],[1,0])
            px[1:] = np.nan
            r = a.book(s,px,np.ones(170),0,True)
            self.assertEqual(r[-2:],[0,1])
            self.assertAlmostEqual(r[2],.95)

    def test_daily_basket_prefix(self):
        px = np.ones((1600,2))
        px[-1,0] = 2
        m = a.daily_basket(px)
        self.assertAlmostEqual(m[-1],1.5)
        np.testing.assert_array_equal(m[:-1],a.daily_basket(px[:-1]))
