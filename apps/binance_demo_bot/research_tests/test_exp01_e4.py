import unittest
import numpy as np
import exp01_e4 as e


class Extended(unittest.TestCase):
    def setUp(self):
        self.a = np.tile([100.,101.,99.,100.],(576,1))

    def test_X0_X1(self):
        self.assertEqual(len(e.GRID),28)
        self.assertEqual(e.HOURS[-1],48)
        self.a[0,1] = 110
        s = e.levels(self.a,1,5,22)
        self.assertEqual(s[0],95)
        self.assertEqual(s[1],104.5)

    def test_X2_X4(self):
        self.a[1,1] = 103
        self.assertEqual(e.levels(self.a,2,2,22)[1],0)
        self.assertAlmostEqual(e.levels(self.a,2,2,22)[2],97.85)
        self.assertAlmostEqual(e.levels(self.a,4,2,22)[2],100.22)

    def test_X3(self):
        self.a[:12,1:3] = [100.2,99.8]
        s = e.levels(self.a,3,5,22)
        self.assertTrue(np.all(np.diff(s)>=0))
        self.assertAlmostEqual(s[12],100.2*.98)

    def test_X5_X6(self):
        self.assertEqual(e.exit_tick(np.array([-1,1])),13)
        self.assertEqual(e.exit_tick(np.array([np.nan,-1])),25)
        self.assertIsNone(e.fit(np.ones((999,5))))
        self.assertTrue(np.isfinite(e.fit(np.ones((1000,5)))).all())
