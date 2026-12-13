import unittest
import numpy as np
import exp02_execution as e


class Execution(unittest.TestCase):
    def setUp(self):
        self.a = np.tile([100.,101.,99.,100.,100.,10000.,10.],(580,1))

    def test_A(self):
        self.assertEqual(e.stamp(1700000000000000),1700000000000)
        self.assertEqual(e.stamp(1700000000000),1700000000000)

    def test_B(self):
        self.a[:2,4:] = 0
        r = e.trade(self.a,"B")
        self.assertEqual([x[0] for x in r["fills"]],[2,576])
        self.a[2,4:] = 0
        self.assertFalse(e.trade(self.a,"B")["fills"])

    def test_C(self):
        self.a[:3,4:6] = [5,500]
        self.a[576,4:6] = [10,1000]
        r = e.trade(self.a,"C")
        self.assertEqual(len(r["fills"]),5)
        self.assertAlmostEqual(r["bought"],15)
        self.assertAlmostEqual(r["net"],-.033)

    def test_D_E_F(self):
        self.a[0,5] = 10050
        self.assertEqual(e.trade(self.a,"D")["fills"][0][1],100.5)
        self.assertEqual(e.delay("E"),3)
        self.assertLess(e.trade(self.a,"F")["net"],e.trade(self.a,"C")["net"])

    def test_stop_gap(self):
        self.a[1,2] = 90
        self.a[2,4:] = 0
        self.assertEqual(e.trade(self.a,"B")["fills"][-1][0],3)
        self.a[2] = np.nan
        self.assertIsNone(e.trade(self.a,"B")["net"])
        self.assertEqual(e.trade(self.a,"B",True)["fills"][-1][0],3)
        self.assertIsNone(e.trade(self.a[:3],"B",True)["net"])

    def test_portfolio(self):
        a = self.a.copy()
        a[:3,4:] = 0
        a[3] = np.nan
        self.assertEqual(e.trade(a,"C")["net"],0)
        self.assertEqual(e.policy("base",0,[1,2],np.ones(2,bool),
                                  lambda j:e.trade(self.a,"C"),100.,0)["count"],1)

    def test_A_patch(self):
        a = self.a.copy()
        e.apply_daily(a,"BTCUSDT",5468185)
        self.assertEqual(a[0,0],100)
        e.apply_daily(a,"LINKDOWNUSDT",5468184)
        self.assertEqual(a[0,0],100)
        self.assertEqual(a[1,6],50)
        self.assertEqual(a[1,5],4017.1642954)
