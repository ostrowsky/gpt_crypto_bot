import tempfile
from pathlib import Path
import unittest
import numpy as np
import exp01_rediscovery as r


class Discovery(unittest.TestCase):
    def test_extremes_and_tie(self):
        a = np.full((700, 4), 100.)
        a[4, 1:3] = [101., 99.]
        a[5:7, 1] = 102.
        a[9, 2] = 97.
        x = r.excursions(a, np.array([4]))
        np.testing.assert_allclose(x[0, 0, :4], [100, -100, 0, 0])
        np.testing.assert_allclose(x[0, 2, :4], [200, -300, 5, 25])
        np.testing.assert_equal(x[0, :, 4], 2)
        a[4] = 100
        a[5] = [101, 102, 98, 101]
        x = r.excursions(a, np.array([4]))
        self.assertEqual(x[0, 0, 4], 3)
        self.assertEqual(x[0, 1, 4], 0)

    def test_chunks_and_reference(self):
        rng = np.random.default_rng(73)
        a = np.ones((1500, 4))
        a[:, 1] += rng.random(len(a))*.0051
        a[:, 2] -= rng.random(len(a))*.0051
        ids = np.arange(4, 900, 3)
        y = r.excursions(a, ids)
        np.testing.assert_equal(y, np.concatenate([r.excursions(a, t) for t in np.array_split(ids, 7)]))
        for i in (0, 50, 260):
            for k, h in enumerate(r.HORIZONS):
                b = a[ids[i]:ids[i]+h//5]
                hi = np.flatnonzero(b[:, 1] >= 1.005)
                lo = np.flatnonzero(b[:, 2] <= .995)
                u, d = hi[0] if hi.size else 999, lo[0] if lo.size else 999
                self.assertEqual(y[i, k, 4], 3 if min(u, d)==999 else 2 if u==d else int(d<u))
                self.assertEqual(y[i, k, 2], b[:, 1].argmax()*5)
                self.assertEqual(y[i, k, 3], b[:, 2].argmin()*5)

    def test_cutoff_and_liquidity(self):
        a = np.ones((600, 6))
        a[:, 0] = np.arange(600)*300000
        before = r.groups(a, np.array([289]))
        a[288:, 1:] = 99999
        np.testing.assert_equal(before, r.groups(a, np.array([289])))
        a[287, 5] = 20000
        self.assertNotEqual(before[0], r.groups(a, np.array([289]))[0])

    def test_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"one.npz"
            self.assertFalse(r.ready(p, "a"))
            r.save(p, "a", x=np.arange(3))
            self.assertTrue(r.ready(p, "a"))
            self.assertFalse(r.ready(p, "b"))
            p.write_bytes(b"truncated")
            self.assertFalse(r.ready(p, "a"))

    def test_quantile(self):
        np.testing.assert_allclose(r.pinball(np.array([1., 2.]), np.array([0., 2., 4.])),
                                   [.15, .25, .25])
