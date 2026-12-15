import unittest
import numpy as np
import exp_f04 as m


class Attribution(unittest.TestCase):
    def test_digest(self):
        m.check({"a":"X"},{"a":"X","unused":"Y"})
        with self.assertRaises(ValueError):
            m.check({"a":"X"},{"a":"x"})

    def test_decision(self):
        t = np.arange(40)
        q = np.full(40,62500.)
        q[32:] = 0
        self.assertTrue(m.admit(t,q,np.array([0]),32))
        self.assertFalse(m.admit(t,q,np.array([32]),32))
        q[31] -= 1
        self.assertFalse(m.admit(t,q,np.array([0]),32))
        self.assertFalse(m.admit(t[1:],q[1:],np.array([0]),4))

    def test_leg(self):
        t = np.arange(100)
        p = np.where(t<48,100.,120.)
        z = (t,p,p,p,np.full(100,50000.),np.array([0,32,64,96]),np.full(4,.01))
        at_entry = m.leg(z,32,32,2500,-1)
        self.assertAlmostEqual(at_entry[1].sum(),25.)
        # Move the middle settlement to tick 48, after the price change.
        z = (*z[:5],np.array([16,48,64,96]),z[-1])
        a = m.leg(z,32,32,2500,-1)
        self.assertAlmostEqual(a[0].sum(),-500.)
        self.assertAlmostEqual(a[1].sum(),30.)
        self.assertAlmostEqual(a[2].sum(),5.5)
        np.testing.assert_allclose(a[3:5],[.05,.06])
        self.assertIsNone(m.leg(z,64,48,2500,1))

    def test_midnight(self):
        day = np.zeros((2,3))
        m.post(day,95,([0.,10.,20.],[0.,2.,0.],[1.,0.,3.]))
        np.testing.assert_equal(day,[[10,0,1],[20,2,3]])

    def test_mismatch(self):
        m.same([1,np.nan],[1+1e-9,np.nan])
        for x in [[1,0],[1.000001,np.nan]]:
            with self.assertRaises(AssertionError):
                m.same([1,np.nan],x)

    def test_masks(self):
        y = np.ones((30,2))
        y[0,1] = np.nan
        self.assertEqual(np.flatnonzero(m.mask(y,14)).tolist(),list(range(14,28)))

    def test_verdict(self):
        row = {"blocks":30,"lo":[1.],"p":[.001]}
        scores = {k:row for k in (14,28,56)}
        self.assertEqual(m.decision(scores,scores,.01),"FUTURE_STUDY_ONLY")
        for k in (14,28,56):
            bad = dict(scores)
            bad[k] = dict(row,blocks=29)
            self.assertEqual(m.decision(scores,bad,.01),"INCONCLUSIVE")
