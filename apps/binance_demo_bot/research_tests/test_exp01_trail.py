import unittest
from exp01_fixed import trail, replay


class Trail(unittest.TestCase):
    def test_ET1(self):
        self.assertIsNone(trail((100,110,99,109),100,500,1))
        self.assertEqual(trail((109,109,104,105),110,500,1),104.5)

    def test_ET2(self):
        for mode in (1,2,3):
            self.assertEqual(trail((90,120,85,100),100,50,mode),90)

    def test_ET3(self):
        bar = (100,110,99,109)
        self.assertIsNone(trail(bar,100,500,2))
        self.assertEqual(trail(bar,100,500,3),104.5)
        self.assertEqual(trail((100,110,99,102),100,500,2),104.5)
        self.assertEqual(trail((110,115,102,108),100,500,2),104.5)

    def test_ET4(self):
        bars = {1:(100,110,99,109),2:(109,109,104,105)}
        r = replay([0],0,15,22,500,1,lambda s,t: bars.get(t),trailing=True)
        self.assertEqual(r["reasons"],["stop"])
        self.assertAlmostEqual(r["net"],1.284)
        self.assertEqual(r["trades"][0][2],3)
