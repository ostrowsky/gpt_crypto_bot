import unittest
import numpy as np
import exp02_stability as m


class Stability(unittest.TestCase):
    def test_S7(self):
        from unittest.mock import patch
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d, patch.object(m,"ROOT",Path(d)):
            m.write("test.csv","symbol",[["币USDT"]])
            self.assertEqual((Path(d)/"test.csv").read_text(encoding="utf8").splitlines(),["symbol","币USDT"])

    def test_half_hour_clock(self):
        a = np.full(m.SIZE,-1)
        a[[1,2,3,576]] = 1
        g = m.tm.portfolio(a,0,1,False,step=6)
        self.assertEqual(next(g),1)
        trade = dict(marks=[0.]*7,net=0.,fills=[],gaps=0,bought=30.)
        self.assertEqual(g.send(trade),3)
        with self.assertRaises(StopIteration) as end:
            g.send(trade)
        self.assertEqual(len(end.exception.value["daily"]),14)

    def test_S1(self):
        self.assertTrue(m.lever("BTCUPUSDT") and m.lever("BEARUSDT"))
        self.assertFalse(m.lever("JUPUSDT") or m.lever("SYRUPUSDT"))
        self.assertTrue(m.available([0,5,9],5))
        self.assertFalse(m.available([0,9],5))

    def test_S2(self):
        self.assertEqual([m.regime(x) for x in [np.nan,.11,-.11,.1]],
                         ["unknown","up","down","flat"])

    def test_S3_S4(self):
        self.assertEqual(m.trim([1,-3,5],.01),-2)
        self.assertEqual(m.attribute([dict(symbol="X",net=2),dict(symbol="X",net=-1),
                                      dict(symbol="Y",net=5)]),{"X":1,"Y":5})

    def test_S5_S6(self):
        a = np.array([1,2,1,2,2,-1,-1,-1,-1,-1,2])
        rep,vote = m.confirm(a)
        self.assertEqual(np.flatnonzero(rep>=0).tolist(),[4])
        self.assertEqual(np.flatnonzero(vote>=0).tolist(),[2,4])
        for b,c in zip(m.confirm(a[:3]),(rep,vote)):
            np.testing.assert_equal(b,c[:3])
        self.assertFalse((m.confirm(np.array([-1,2]))[0]>=0).any())
