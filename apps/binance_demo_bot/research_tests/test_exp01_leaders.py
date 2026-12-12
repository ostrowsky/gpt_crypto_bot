import unittest
import numpy as np
from exp01_leaders import simulate


class LeadersTest(unittest.TestCase):
    def test_slot_and_fee(self):
        r = simulate(np.zeros(96,dtype=int),0,60,22,lambda s,t: (100,100))
        self.assertEqual(len(r["trades"]),8)
        self.assertAlmostEqual(r["net"],-8*.066)

    def test_future_gap(self):
        r = simulate(np.zeros(96,dtype=int),0,60,22,lambda s,t: (100,100) if t==1 else None)
        self.assertEqual(r["unknown"],2)
        self.assertEqual(len(r["trades"]),0)

    def test_protected_stop(self):
        r = simulate(np.zeros(96,dtype=int),0,5,22,lambda s,t: (100,90))
        self.assertEqual(len(r["trades"]),1)
        self.assertTrue(r["stopped"])
