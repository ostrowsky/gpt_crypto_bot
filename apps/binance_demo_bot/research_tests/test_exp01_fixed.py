import unittest
from exp01_fixed import replay


class Fixed(unittest.TestCase):
    def run_case(self, bars, target=100, adverse=True):
        return replay([2],0,15,22,target,adverse,lambda sid,t: bars.get(t))

    def test_EF1_timeout(self):
        bars = {i:(100,100.4,100,100) for i in (1,2,3)}
        r = self.run_case(bars)
        self.assertEqual(r["trades"][0][1:3],[1,4])
        self.assertAlmostEqual(r["net"],-.066)
        self.assertAlmostEqual(r["peak"][0],.4)

    def test_EF2_order(self):
        bars = {1:(100,102,98,100)}
        self.assertEqual(self.run_case(bars)["trades"][0][4],99.5)
        self.assertEqual(self.run_case(bars,100,False)["trades"][0][4],101)
        self.assertEqual(self.run_case(bars)["peak"],[0])

    def test_EF3_missing(self):
        self.assertIsNone(self.run_case({1:(100,100,100,100)})["net"])

    def test_EF4_gap(self):
        r = self.run_case({1:(100,100,100,100),2:(95,105,94,100)})
        self.assertTrue(r["stopped"])
        self.assertAlmostEqual(r["net"],-1.566)
