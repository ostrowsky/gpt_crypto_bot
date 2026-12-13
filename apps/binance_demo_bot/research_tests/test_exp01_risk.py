import unittest
import numpy as np
import exp01_risk as r


class Recovery(unittest.TestCase):
    def test_R1(self):
        gate = r.Gate("6",100)
        gate.advance(0,np.array([98.]+[99.]*71))
        self.assertTrue(gate.blocked)
        gate.advance(72,np.array([99.]))
        self.assertFalse(gate.blocked)
        self.assertEqual(gate.peak,99)

    def test_R2_R3(self):
        gate = r.Gate("day2",100)
        gate.advance(0,np.array([98.]*287))
        self.assertTrue(gate.blocked)
        gate.advance(287,np.array([97.]))
        self.assertFalse(gate.blocked)
        self.assertAlmostEqual(gate.limit,1.94)

    def test_R4_R6(self):
        self.assertEqual(r.size("risk",100,.02),12.5)
        self.assertEqual(r.size("vol",100,.02),15)
        self.assertEqual(r.size("cat2",100,.02),15)

    def test_R5(self):
        self.assertEqual(r.cutoff(29),20)
        self.assertFalse(r.admit(.0022,22))
        self.assertTrue(r.admit(.003,22))

    def test_R7(self):
        a = np.array([[100,100,100,100],[np.nan]*4,[90,91,89,90]])
        self.assertTrue(np.isnan(r.path_exit(a,False)[1]))
        self.assertEqual(r.path_exit(a,True),(2,90,True))
        self.assertTrue(np.isnan(r.path_exit(a[:2],True)[1]))

    def test_R7b(self):
        a = np.array([[100,100,100,100],[np.nan]*4])
        self.assertEqual(r.extend_gap(a,4,lambda i: [90]*4 if i==3 else None,False),(3,90,True))
        self.assertEqual(r.extend_gap(a,4,lambda i: None,True),(3,0,True))
        self.assertTrue(np.isnan(r.extend_gap(a,4,lambda i: None,False)[1]))
