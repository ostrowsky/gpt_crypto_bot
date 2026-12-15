import unittest
import numpy as np
import exp_p0 as p


class Lifecycle(unittest.TestCase):
    def setUp(self):
        t = np.arange(6)
        o = np.ones(6)*100
        self.d = (t,o,o.copy(),o.copy(),np.ones(6),np.array([0,2,4]),np.array([0,.01,.5]))

    def test_overlay(self):
        row = np.array([[6*900000,100,105,95,101,20]])
        out = p.overlay(self.d,row,6,1)
        self.assertEqual(out[4][-1],1900)
        self.assertEqual(len(self.d[0]),6)
        for change in [-900000,1]:
            bad = row.copy()
            bad[0,0] += change
            with self.assertRaises(ValueError):
                p.overlay(self.d,bad,bad[0,0]//900000,1)
        row[0,2] = 90
        with self.assertRaises(ValueError):
            p.overlay(self.d,row,6,1)

    def test_exact(self):
        self.assertEqual(p.reason(self.d,1,4),'known')
        self.assertAlmostEqual(p.scenario(self.d,1,4,100,1),.8)
        self.assertAlmostEqual(p.scenario(self.d,1,4,100,2),.6)
        self.d[0][2] = 3
        self.assertEqual(p.reason(self.d,1,4),'gap')
        self.assertIsNone(p.scenario(self.d,1,4,100,1))

    def test_terminal(self):
        self.d[4][2:] = 0
        self.d[1][2] = 120
        self.assertEqual(p.reason(self.d,1,4),'terminal')
        self.assertAlmostEqual(p.scenario(self.d,1,4,100,1),-20.22)
        self.d[4][5] = 1
        self.d[1][2] = 100
        self.assertEqual(p.reason(self.d,1,4),'inactive')
        self.assertAlmostEqual(p.scenario(self.d,1,4,100,1),.8)

    def test_guard(self):
        self.d[2][3] = 210
        self.assertEqual(p.scenario(self.d,1,4,100,1),-100)
        self.d[4][1] = 0
        self.assertIsNone(p.scenario(self.d,1,4,100,1))

    def test_funding(self):
        self.d[5][-1] = 3
        self.assertEqual(p.reason(self.d,1,4),'funding')
        self.assertIsNone(p.scenario(self.d,1,4,100,1))

    def test_strict(self):
        out = p.accounts([(1,5,None,20,10),(2,6,10,10,5)],10000,[0])
        self.assertEqual(out['strict']['reason'],'panel')
        self.assertEqual(out['proxy']['end'],10020)
        self.assertEqual(out['proxy']['skipped'],1)
        self.assertEqual(out['downside']['end'],0)
        self.assertEqual(out['stress']['end'],10010)
