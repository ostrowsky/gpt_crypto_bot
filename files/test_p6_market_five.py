import unittest
import numpy as np
import pandas as pd
import audit_p6_market_five as m


class Market(unittest.TestCase):
    def test_ridge_prior_year(self):
        x = np.arange(730).reshape(-1,1).astype(float)
        y = np.sin(x[:,0])
        years = np.repeat([2018,2019],365)
        base = m.ridge(x,y,years)
        y[365:] = 10
        np.testing.assert_array_equal(base,m.ridge(x,y,years))
        self.assertTrue(np.isfinite(base[-1]))

    def test_same_day_duplicates(self):
        g = pd.DataFrame(dict(sym=["A","A","B","C","A","D"],
                              day=[1,1,1,1,2,2],leg=[1,1,-1,-1,1,-1],
                              hit=[True,True,False,False,True,False]))
        self.assertAlmostEqual(m.expected(g,g.iloc[[0,1,4]]),1-1/12)
        self.assertEqual(m.expected(g,g.iloc[:0]),0)
        self.assertEqual(m.expected(g.iloc[:0],g.iloc[:0]),0)

    def test_shuffle_preserves_missing(self):
        a = np.arange(len(m.YEAR)*2,dtype=float).reshape(-1,2)
        a[::3] = np.nan
        z = m.permute(a,3,19)
        np.testing.assert_array_equal(np.isnan(a),np.isnan(z))
        for year in np.unique(m.YEAR):
            np.testing.assert_array_equal(np.sort(a[m.YEAR==year,0]),np.sort(z[m.YEAR==year,0]))

    def test_lag(self):
        n = len(m.DATES)
        rng = np.random.default_rng(8)
        r = rng.normal(0,.02,(n,20))
        q = np.ones((n,20,2))
        der = np.ones((n,3))
        d = pd.DataFrame(dict(day=[m.END-1],sid=[0]))
        from unittest.mock import patch
        with patch.object(m,"NAMES",np.arange(20)):
            base = m.gates(d,0,r,q,der)
            r[-1],q[-1],der[-1] = 1,0,-1
            for key,value in m.gates(d,0,r,q,der).items():
                np.testing.assert_array_equal(value,base[key])
