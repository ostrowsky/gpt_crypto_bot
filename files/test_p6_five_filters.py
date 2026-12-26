import unittest
import numpy as np
import pandas as pd
import audit_p6_five_filters as m


class Five(unittest.TestCase):
    def test_confirmation(self):
        z = np.ones((12,6))
        z[4,4] = 1.1
        self.assertEqual(m.confirm(z,np.array([3]),np.array([6]))[0],2)
        self.assertEqual(m.confirm(z,np.array([3]),np.array([5]))[0],0)
        z[5:] *= 10
        self.assertEqual(m.confirm(z,np.array([3]),np.array([9]))[0],2)

    def test_merge(self):
        s = pd.DataFrame(dict(sym=["X"]*5+["Y"],time=[0,12,20,60,68,3],
                              P6A=[False,False,True,False,False,False]))
        self.assertEqual(set(m.merge(s).index),{0,2,4,5})

    def test_regrade(self):
        s = pd.DataFrame(dict(time=[4,6],wait=[2,0],known=True,net=.1,hit=True,leg=3,
                              newknown=True,newnet=-.1,newhit=False,newleg=-1))
        out = m.delayed(s,s.time<0,s.time>0)
        self.assertEqual(out.time.tolist(),[6])
        self.assertFalse(out.hit.any())
        self.assertEqual(out.leg.tolist(),[-1])

    def test_same_leg(self):
        s = pd.DataFrame(dict(sym=["X","X","Y"],leg=[10,10,10]))
        self.assertEqual(len(m.legs(s)),2)
