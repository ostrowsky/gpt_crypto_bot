import unittest
import numpy as np
import pandas as pd
import audit_p6_b_null as b


class Null(unittest.TestCase):
    def test_geometry(self):
        z = np.ones((100,6))
        z[:,0] = np.arange(100)+b.m.prior.jan(2024)-50
        z[:,4] = np.arange(100)+100
        z[:,1] = z[:,4]*.98
        z[:,2] = z[:,4]*1.01
        z[:,3] = z[:,4]*.96
        z[:,5] = np.arange(len(z))
        s = b.shuffle(z,1,2)
        np.testing.assert_array_equal(b.shuffle(z,0,2),z)
        np.testing.assert_array_equal(b.shuffle(z,1,2),s)
        self.assertFalse(np.allclose(s,z))
        np.testing.assert_allclose(s[[49,99],4],z[[49,99],4])
        np.testing.assert_allclose(s[:,2]/s[:,4],1.01)
        np.testing.assert_array_equal(np.sort(s[:50,5]),np.arange(50))

    def test_breadth_lag(self):
        z = np.ones((48,6))
        z[:,0] = np.arange(48)
        z[23,4] = 2
        s = b.calendar(z)
        self.assertEqual(s.to_dict(),{1:1.,2:0.})
        self.assertNotIn(1,b.calendar(np.delete(z,10,axis=0)))

    def test_first_two_not_best_two(self):
        d = pd.DataFrame(dict(entry=[0,1,2],P6A=[False,False,True],
                              b=[.65,.8,.99],sym=["A","B","C"],day=0))
        self.assertEqual(b.first_two(d).index.tolist(),[0,1])
