import unittest
import numpy as np
import exp01_holds as h


class Holds(unittest.TestCase):
    def test_EH1(self):
        self.assertEqual(tuple(h.H), (5,15,30,60,120,240,480,1440))
        with self.assertRaises(ValueError):
            h.verify(1440, {"net":1}, {"net":2})

    def test_EH2(self):
        a = np.array([[100,101,100,100],[100,105,100,101],[101,105,101,104]])
        self.assertAlmostEqual(h.paths(a)[0,0], 1)
        self.assertEqual(h.paths(a)[1,1], 10)

    def test_EH3(self):
        a = np.array([[100,100,100,100],[100,103,99,100],[100,100,100,100]])
        np.testing.assert_equal(h.paths(a)[1,2:], [0]*4+[1]*4)
        a[1,0] = 102
        np.testing.assert_equal(h.paths(a)[1,2:], [1,1,1,0]+[1]*4)

    def test_EH4(self):
        a = np.array([[100,100,100,100],[np.nan]*4,[100,105,100,100]])
        self.assertTrue(np.isnan(h.paths(a)[1:]).all())
        self.assertEqual(h.paths(a)[0,0], 0)
