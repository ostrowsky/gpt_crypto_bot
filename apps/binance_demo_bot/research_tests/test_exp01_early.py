import unittest
import numpy as np
from exp01_early import features, neighbors, spread


class EarlyTests(unittest.TestCase):
    def test_volume_buy_flow_and_future(self):
        a=np.tile([0.,100,101,99,100,10,5],(300,1))
        a[:,0]=np.arange(300)*300000
        a[285:288,5:]=[40,32]
        row=features(a)[0]
        self.assertEqual(row[1],4)
        self.assertAlmostEqual(row[3],.3,places=6)
        a[288:,4]=200
        np.testing.assert_equal(features(a)[0],row)
        self.assertFalse(len(features(np.delete(a,100,axis=0))))

    def test_breakout(self):
        a=np.tile([0.,100,105,95,100,10,5],(288,1))
        a[:,0]=np.arange(288)*300000
        a[213:285,2:4]=[101,99]
        a[287,4]=102
        self.assertAlmostEqual(features(a)[0,2],102/101-1,places=6)

    def test_neighbors(self):
        x=np.random.default_rng(1).normal(size=(240,3))
        x[:,1]=x[:,0]
        x[100:,2]=np.nan
        peer,corr=neighbors(x)
        self.assertEqual(peer.tolist(),[1,0,-1])
        s=spread(np.array([[.03,.003,.004]]),peer,corr)
        self.assertAlmostEqual(s[0,1],.027)
        self.assertFalse(np.isfinite(s[0,0]))
        self.assertFalse(np.isfinite(s[0,2]))
