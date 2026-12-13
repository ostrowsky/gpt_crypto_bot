import unittest
import numpy as np
import exp01_seven as s


class Seven(unittest.TestCase):
    def test_S1(self):
        self.assertEqual(s.HOURS,(48,60,72,96,120,168))
        self.assertLess(55*36+1+168*12,4032)
        a = np.array([[100,110,98,105],[95,106,90,100]],float)
        self.assertEqual(s.exit_at(a,8),(1,95.))

    def test_S2_S3(self):
        self.assertAlmostEqual(s.regime(np.arange(100,125))[0],.24)
        self.assertFalse(s.outside(1609372800))
        self.assertTrue(s.outside(1640995200))

    def test_S4_S7(self):
        a = np.tile([100.,100.,100.,100.],(3,576,1))
        r = s.port([1,2,1],a,22,slots=2)
        self.assertEqual(len(r["trades"]),2)
        self.assertAlmostEqual(r["net"],-.066)
        self.assertAlmostEqual(r["daily"][-1],99.934)
        a[0,5] = np.nan
        self.assertIsNone(s.port([1,2,1],a,22)["net"])

    def test_S5_S6(self):
        self.assertEqual(s.cutoff(19),10)
        self.assertEqual(s.cutoff(20),20)
        a = np.tile([100.,101.,99.,100.],(576,1))
        a[13,0] = 101
        features,labels = s.continue_rows(a)
        self.assertAlmostEqual(labels[0],100/101-1)
        a[12:,1] = 200
        np.testing.assert_equal(features[0],s.continue_rows(a)[0][0])

    def test_S7_carry(self):
        a = np.tile([100.,100.,100.,100.],(1,576,1))
        r = s.port([1],a,22,capital=99.2,peak=100.3)
        self.assertEqual(r["trades"],[])
        self.assertEqual(s.terminal(r), "halt")
        self.assertEqual(s.terminal({"net":None}), "gap")
        self.assertTrue(s.latched(True,{"stopped":False}))
