import unittest
import numpy as np
import exp03_s02 as s


class Controls(unittest.TestCase):
    def test_journal(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"test.csv"
            with s.journal(path) as stream:
                stream.write("币USDT")
            self.assertEqual(path.read_bytes(), "币USDT".encode())

    def test_A(self):
        a = np.ones((36, 7))
        a[-1, 3] = 1.5
        self.assertEqual(s.recover(a), (.5, "restored"))
        a[0, 4] = 0
        self.assertIsNone(s.recover(a)[0])
        a[3, 1] = np.nan
        self.assertEqual(s.recover(a)[1], "gap")

    def test_B(self):
        v = np.ones(14)
        v[1] = np.nan
        v[2] = 0
        k = s.draw(v, 0, 1, 2)
        self.assertIn(k, range(3, 13))
        self.assertEqual(k, s.draw(v, 0, 1, 2))
        self.assertIsNone(s.draw(v[:3], 0, 1, 2))

    def test_C(self):
        self.assertAlmostEqual(s.fixed([.1, -.1], 35), -.07)
        self.assertTrue(np.isnan(s.fixed([-1]*10, 44)))
        self.assertEqual(s.fixed([], 22), 0)

    def test_volatility_cutoff(self):
        a = np.arange(250., dtype=float)[:, None]
        a[0] = 12345
        a[241:] = np.nan
        vol = s.volatility(a)
        self.assertAlmostEqual(vol[0, 0], np.std(a[1:241]))
        self.assertTrue(np.isnan(vol[1:]).all())
