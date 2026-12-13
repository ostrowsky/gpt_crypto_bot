import unittest
import numpy as np
import exp02_controls as m


class Controls(unittest.TestCase):
    def test_cache_publish(self):
        import tempfile
        from pathlib import Path
        import gzip
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"test.gz"
            m.publish(p,{"a":1})
            with self.assertRaises(ValueError):
                m.publish(p,{"a":np.nan})
            self.assertEqual(m.json.loads(gzip.decompress(p.read_bytes())),{"a":1})
            self.assertEqual(list(p.parent.iterdir()),[p])

    def test_long_exit(self):
        from unittest.mock import patch
        with patch.object(m.ex,'bars',side_effect=lambda s,t,n: n), patch.object(
                m.ex,'trade',side_effect=lambda n,mode: dict(net=None if n==600 else 1,marks=[0]*n)):
            self.assertEqual(m.strict_trade(0,0,1)['net'],1)

    def test_C(self):
        x = np.array([[1.,1],[np.nan,0],[1,1],[2,2],[4,5],[5,5],[6,7],[10,12]])
        ids,d = m.match(x,0)
        np.testing.assert_equal(ids,[2,3,4,5,6])
        self.assertEqual(d[0],0)
        self.assertEqual(len(m.match(x,1)[0]),0)

    def test_D(self):
        y = np.array([[0,.021,.01],[0,0,0]])
        np.testing.assert_equal(m.pick(y,np.array([1,0,-1]),np.ones(3)),[0,-1])
        np.testing.assert_equal(m.pick(y,np.arange(3),np.ones(3)),[-1,-1])

    def test_G(self):
        x = np.random.default_rng(7).normal(size=(250,4))
        x[:,2] = 3*x[:,0]-x[:,1]
        a = m.residual(x[:240],x[240:],0,1)
        self.assertTrue(np.isnan(a[:,:2]).all())
        self.assertLess(np.abs(a[:,2]).max(),1e-10)
        x[-1] = 1000
        np.testing.assert_allclose(m.residual(x[:240],x[240:],0,1)[:-1],a[:-1])

    def test_pairs(self):
        a = np.array([[1.,3],[np.nan,2]])
        np.testing.assert_equal(m.paired([3,4],a),[1,np.nan])
        self.assertEqual(len(m.SEEDS),20)
