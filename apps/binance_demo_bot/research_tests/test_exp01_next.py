import unittest
import numpy as np
from exp01_next import peers, forecast, exit_price


class ContinuationTests(unittest.TestCase):
    def test_self_excluded(self):
        x = np.array([[9.,2.,3.,4.,100.]])
        groups = np.array([0,0,0,0,1])
        self.assertEqual(peers(x,groups)[0,0],3)
        self.assertTrue(np.isnan(peers(x,groups)[0,4]))

    def test_embargo(self):
        x = np.arange(100,dtype=float)
        a = forecast(x,99)
        x[97:] = -10000
        self.assertEqual(a,forecast(x,99))
        self.assertTrue(np.isnan(forecast(x,59)[0]))

    def test_barrier_order(self):
        self.assertEqual(exit_price(100,105,90,99,101,True),99)
        self.assertEqual(exit_price(100,105,90,99,101,False),101)
        self.assertEqual(exit_price(95,105,90,99,101,False),95)

class AdaptiveTests(unittest.TestCase):
    def test_only_past(self):
        from exp01_next_replay import adaptive
        x = np.tile([.01,.02,-.04],(100,1))
        x[97:] = 100
        self.assertEqual(adaptive(x,99),(.01,.02,True))
        self.assertIsNone(adaptive(x,20))
