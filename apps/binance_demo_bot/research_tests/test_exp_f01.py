import unittest
import numpy as np
import exp_f01 as f


class Weakness(unittest.TestCase):
    def test_empty_grid(self):
        p = f.pd.DataFrame({"tick":[f.LO+80],"short":[""],"long":[""],"spot":[0]})
        d,_ = f.simulate(p,{},4)
        self.assertTrue(d.net.iloc[:2].isna().all())
        self.assertEqual(d.net.iloc[2],0)

    def test_ledger(self):
        p = f.pd.DataFrame({"tick":[f.LO+80],"short":["S"],"long":["L"],"spot":[20]})
        t = np.arange(f.LO,f.LO+130)
        v = np.ones(len(t))
        def leg(o):
            return t,o,o,o,v*1e7,t[::32],np.zeros(5)
        z,_ = f.simulate(p,{"S":leg(v),"L":leg(v+(t>=f.LO+96)*.1)},4)
        self.assertAlmostEqual(z.net.iloc[0],245)
        self.assertAlmostEqual(z.net.iloc[1],-5.25)

    def test_archive(self):
        self.assertTrue(f.include("XUSDT-15m-2023-01.zip",2023,2026))
        for s in ["X-15m-2022-12.zip","X-15m-2026-11.zip","X-15m-2024-12.zip.CHECKSUM"]:
            self.assertFalse(f.include(s,2023,2026))

    def test_before(self):
        t = np.arange(6)
        q = np.array([25000.,75000.,75000.,75000.,0.,900000.])
        self.assertTrue(f.liquid(t,q,np.array([0]),np.array([4]))[0])
        self.assertFalse(f.liquid(t,q,np.array([4]),np.array([4]))[0])
        self.assertFalse(f.liquid(t,q,np.array([0]),np.array([5]))[0])
        self.assertFalse(f.liquid(t[1:],q[1:],np.array([0]),np.array([4]))[0])

    def test_match(self):
        v = np.arange(20.)
        z = np.zeros((20,4))
        s = -v
        ok = np.ones(20,bool)
        s[1] = -18.5
        self.assertEqual(f.match(v,s,z,ok)[:2],(19,18))
        z[18,2] = .201
        self.assertEqual(f.match(v,s,z,ok)[:2],(-1,-1))

    def test_funding_and_path(self):
        t = np.arange(65)
        o = np.ones(65)*100
        o[33:] = 110
        q = np.ones(65)*1e6
        data = (t,o,o,o,q,np.array([0,32,64]),np.array([.02,.01,.03]))
        price, fund, cost, cap, risk = f.path(data,16,32,2500,-1)
        self.assertAlmostEqual(price.sum(),-250)
        self.assertAlmostEqual(fund.sum(),25)
        self.assertAlmostEqual(cost.sum(),5.25)
        self.assertFalse(cap or risk)
        self.assertIsNone(f.path(data[:5]+(np.array([0,64]),np.zeros(2)),16,32,2500,1))
        q[16] = 0
        self.assertIsNone(f.path(data,16,32,2500,1))

    def test_block(self):
        x = np.ones((14*31+1,4))
        x[1,2] = np.nan
        self.assertEqual(len(f.blocks(x,14)),30)
        np.testing.assert_allclose(f.holm([.01,.03,.9,1]),[.04,.09,1,1])
