import unittest
import numpy as np
import exp03_s04 as m


class Concentration(unittest.TestCase):
    def test_rank(self):
        x = np.r_[1., np.arange(100)/1000, .099, .101]
        phase = np.zeros(len(x), int)
        r = m.ranks(x, phase)
        self.assertTrue((r[:101] > 50).all())
        self.assertEqual(r[101], 2)
        self.assertEqual(r[102], 1)
        phase[-1] = 1
        self.assertGreater(m.ranks(x, phase)[-1], 50)
        self.assertEqual(m.ranks(x[:-1], phase[:-1])[-1], 2)

    def test_gate(self):
        self.assertEqual(m.FAMILY, 756)
        self.assertFalse(m.support(149, [100]*6))
        self.assertFalse(m.support(180, [16]*6))
        self.assertFalse(m.support(180, [50]*5+[0]))
        self.assertTrue(m.support(150, [20]*6))

    def test_first(self):
        # 1% ambiguous, 2% up first, 3% down first, 5% neither
        a = np.array([[100,101,99,100], [100,102,99,101], [101,101,97,100]])
        np.testing.assert_equal(m.first(a), [2, 0, 1, 3])
        np.testing.assert_equal(m.first(a[:1]), [2, 3, 3, 3])
