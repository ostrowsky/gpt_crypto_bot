import unittest
import numpy as np
import exp02_timing as m


class Timing(unittest.TestCase):
    def test_T4d(self):
        self.assertIsNone(m.delta(None,1))
        self.assertIsNone(m.delta(1,None))
        self.assertEqual(m.delta(0,2),-2)

    def test_T4a(self):
        a = np.ones((360,7))
        a[:,0] = np.arange(360)*m.STEP
        a[287,4] = 2
        a[288:,4] = 99
        t,r = m.returns(a)
        self.assertEqual((t[0],r[0]),(288,1))
        a[285:288,5] = 0
        self.assertNotIn(288,m.returns(a)[0])
        self.assertNotIn(288,m.returns(np.delete(a,30,axis=0))[0])

    def test_T4b(self):
        self.assertEqual(len(set(m.GRID)),72)
        self.assertTrue(m.allowed(4032-577,4032))
        self.assertFalse(m.allowed(4032-576,4032))

    def test_T4c(self):
        ids = np.full(224,-1)
        ids[[111,112,113]] = 1
        def lookup(j):
            return dict(net=1.,marks=[0.]*40+[1.],fills=[],bought=30.,gaps=0)
        r = m.simulate(ids,0,1,lookup,True)
        self.assertEqual([o["j"] for o in r["orders"]],[111,113])
        self.assertEqual(r["daily"][-1],102.)
        self.assertEqual(m.simulate(ids,0,1,lookup,False)["net"],1.)
        def short(j):
            return dict(lookup(j),marks=[0.]*34+[1.])
        self.assertEqual(m.simulate(ids,0,1,short,True)["count"],3)
        ids[113] = -1
        self.assertEqual(m.simulate(ids,0,1,lookup,False)["orders"][0]["j"],112)
