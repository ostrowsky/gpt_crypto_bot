import unittest
import numpy as np
import exp02_h15_h17 as m


class Sizing(unittest.TestCase):
    def test_H15(self):
        np.testing.assert_equal(m.continuous(np.array([np.nan,0,1,2,3])),
                                [30,15,22.5,37.5,45])

    def test_H16(self):
        a = np.full((2,7),.10)
        a[1,:3] = np.nan
        np.testing.assert_allclose(m.forecast(a),[.1,np.nan])
        a[0,0] = .20
        self.assertGreater(m.forecast(a)[0],m.forecast(a[:,::-1])[0])

    def test_H17(self):
        ids = np.full(112,-1)
        ids[:5] = [1,1,2,3,4]
        def trade(j,stake):
            return dict(marks=[0.]*109+[1.],net=1.,bought=stake,fills=[],gaps=0)
        q,peak = m.sim(ids,np.full(112,22.5),trade,2,False)
        self.assertEqual([o["j"] for o in q["orders"]],[0,2,4])
        self.assertEqual(peak,45)
        self.assertEqual(q["daily"][-1],103)
        def gap(j,stake):
            return dict(trade(j,stake),net=None,marks=[0.]*20)
        self.assertIsNone(m.sim(ids,np.full(112,22.5),gap,2,False)[0]["net"])
        with self.assertRaises(ValueError):
            m.sim(ids,np.full(112,30.),trade,2,False)
