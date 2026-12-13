import unittest
import numpy as np
import exp01_boost as b
from exp01_risk import run_block,Gate


class Boost(unittest.TestCase):
    def test_B123(self):
        np.testing.assert_allclose(b.blend(dict(cat=[.01],light=[.02],xgb=[.03])),[.02])

    def test_B4(self):
        self.assertEqual(b.choose([[0,1,2,3,4]]*19),0)
        self.assertEqual(b.choose([[0,1,2,3,4]]*20),200)
        self.assertEqual(b.choose([[0,1,2,3,4]]*19+[[1,None,2,3,4]]),0)

    def test_B5(self):
        np.testing.assert_equal(b.budget(np.array([.003,.008,.02]),22),[10,20,30])
        a = np.tile([100.,100.,100.,100.],(1,576,1))
        r = run_block((0,[1],a,np.ones((1,2)),{}),"day5",22,Gate("day5",100),100,
                      budgets=[10])
        self.assertAlmostEqual(r["net"],-.022)

    def test_B6(self):
        a = np.array([[100,110,99,110],[105,110,90,95]],float)
        self.assertAlmostEqual(b.utility(a,.5),.012-.5*.088)

    def test_B7(self):
        self.assertEqual(b.first_day(0,86400),1)
        self.assertEqual(b.first_day(96,0),0)
