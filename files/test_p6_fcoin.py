import tempfile
import unittest
from pathlib import Path
import numpy as np
import audit_p6_fcoin as m


class CoinTests(unittest.TestCase):
    def test_exact_slots(self):
        score = np.array([4, 3, 3, 2])
        np.testing.assert_equal(m.slot(score, 1), [1, 0, 0, 0])
        np.testing.assert_equal(m.slot(score, 2), [0, .5, .5, 0])
        np.testing.assert_allclose(m.rank(score), [4, 2.5, 2.5, 1])

    def test_missing_flow_fallback(self):
        v = np.arange(10)
        data = np.ones((10, 2))
        data[0, 1] = np.nan
        scores, w = m.selectors(v, v, v, data, "first")
        self.assertNotIn("perp", scores)
        np.testing.assert_equal(w["combined"], w["F"])
        np.testing.assert_equal((w["F1"]+w["F2"])/2, w["F"])
        self.assertAlmostEqual(w["Frest"].sum(), 1.)

    def test_flow_is_lagged(self):
        raw = np.ones((7, 5))
        raw[:, 0] = np.arange(7)
        spot = np.ones((7, 4))
        spot[:, 0] = raw[:, 0]*m.x.cr.STEP
        spot[:, 3] = .3
        spot[-1, 3] = 1
        sim = raw.copy()
        sim[:, 4] = .9
        np.testing.assert_allclose(m.shares(spot, raw, sim, [6], True), [.7])
        self.assertTrue(np.isnan(m.shares(spot[1:], raw, sim, [6], True)[0]))

    def test_shadow_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"events"
            m.append_chain(path, [[1]])
            digest = m.append_chain(path, [[1], [2]])
            before = path.read_bytes()
            self.assertEqual(m.append_chain(path, [[1], [2]]), digest)
            with self.assertRaises(ValueError):
                m.append_chain(path, [[1]])
            with self.assertRaises(ValueError):
                m.append_chain(path, [[1], [3]])
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(m.verify(path, digest), 2)
            path.write_bytes(before.splitlines(keepends=True)[0])
            with self.assertRaises(ValueError):
                m.verify(path, digest)

    def test_neutral_missing(self):
        np.testing.assert_equal(m.neutral(np.array([2., np.nan, 1.])), [.25, 0, -.25])
