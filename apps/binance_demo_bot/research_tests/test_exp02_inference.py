import unittest
import numpy as np
import exp02_inference as m


class Inference(unittest.TestCase):
    def test_I1(self):
        a = np.array([1.,0.,np.nan])
        d,aliases = m.unique({"x":a,"y":a.copy(),"z":np.array([1.,0.,0.])})
        self.assertEqual(list(d),["x","z"])
        self.assertEqual(aliases["y"],"x")
        with self.assertRaises(ValueError):
            m.date_check(1,"2019-11-01")
        self.assertEqual(m.date_check(1,"2019-11-15"),1)

    def test_I2(self):
        np.testing.assert_allclose(m.holm([.04,.01,.03]),[.06,.03,.06])
        x = np.arange(185,dtype=float)
        x[5] = np.nan
        s = m.infer(np.column_stack((x,x,-x)),2,4,999)
        self.assertEqual(s["n"],184)
        self.assertTrue(np.all(s["adjusted"]>=s["raw"]))
        self.assertEqual(s["adjusted"][0],s["adjusted"][1])
        self.assertGreater(s["adjusted"][2],.9)
        self.assertTrue(0<s["spa"]<=1 and 0<s["white"]<=1)

    def test_I3(self):
        x = np.arange(200)%2
        k,n = m.pbo(np.column_stack((x+1,x-1)))
        self.assertEqual((k,n),(0,252))
        self.assertGreater(m.dsr(np.column_stack((x+1,x-1)))[0],.5)

    def test_I4(self):
        x = np.random.default_rng(42).normal(size=(185,3))
        before = m.nested(x)
        x[65:] = np.nan
        self.assertEqual(before[0],m.nested(x)[0])
        self.assertEqual(len(before),10)
        self.assertEqual(before[0][0],65)

    def test_I5(self):
        z = np.linspace(-2,2,500)
        low = m.power(z,1,.1)
        high = m.power(z,3,.1)
        self.assertGreater(high[0],low[0])
        self.assertLessEqual(high[2],low[2])
