import unittest
import numpy as np
import exp02_costs as m


class Costs(unittest.TestCase):
    def test_T1(self):
        self.assertEqual(len(set(m.GRID)),30)
        p = np.array([[.0022,.0035,.0101]])
        np.testing.assert_equal(m.mask(p,22),[False,True,True])
        np.testing.assert_equal(m.mask(p,35),[False,False,True])

    def test_T2(self):
        a = np.array([[1,1,1,1,1000,1000,1]]*580,float)
        a[576:,5] = 2000
        raw = m.ex.trade(a,"C")
        self.assertEqual(m.reprice(raw,22),raw)
        high = m.reprice(raw,80)
        np.testing.assert_allclose(high["marks"][:3],[-.04,-.08,-.12])
        self.assertAlmostEqual(high["net"],30-.36)
        self.assertAlmostEqual(high["marks"][-1],high["net"])
        self.assertIsNone(m.reprice(m.ex.trade(a[:4],"C"),80)["net"])
        self.assertAlmostEqual(m.reserve(80),30.12)
        self.assertEqual(m.reserve(22),30.1)

    def test_T3(self):
        a = np.array([[1.,0],[2.,np.nan],[0.,0.]])
        np.testing.assert_equal(m.common(a),[[1.,0],[np.nan,np.nan],[0.,0.]])
        self.assertEqual(m.crossings([1,-1,2,0,-1]),["22-35","35-44","60"])
        self.assertEqual(m.crossings([1]*5),[])
