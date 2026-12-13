import unittest
import numpy as np
import exp02_diagnosis as m


class Diagnosis(unittest.TestCase):
    def test_D1(self):
        np.testing.assert_equal(m.daily([100.,101.,99.]),[0,1,-2])

    def test_D2(self):
        x = np.zeros((16,3))
        x[0,0] = .2
        x[1,0] = -.1
        x[8,1] = np.nan
        x[2,2] = np.nan
        day,hours,hit = m.future(x)
        np.testing.assert_allclose(day,[.08,0,np.nan])
        np.testing.assert_equal(hours,[6,np.nan,np.nan])
        self.assertTrue(hit[0])
        day,hours,hit = m.future(np.zeros((16,1)))
        self.assertEqual(hours[0],48)
        self.assertFalse(hit[0])

    def test_D3(self):
        x = np.arange(100,dtype=float)
        self.assertAlmostEqual(m.correlation(x,-x),-1)
        self.assertTrue(np.isnan(m.correlation(x[:79],x[:79])))

    def test_D4(self):
        self.assertEqual(m.rate(0,2),0)
        self.assertIsNone(m.rate(0,0))

    def test_D5(self):
        a = np.tile([1.,1.,1.,1.,5000.,5000.,1.],(580,1))
        a[2,2] = .8
        a[576:,5] *= 2
        trade = m.ex.trade(a,"C")
        self.assertEqual(trade["fills"][-1][0],3)
        self.assertAlmostEqual(m.hold(a,trade),30-.099)
        a[100] = np.nan
        self.assertIsNone(m.hold(a,trade))
