import unittest
import numpy as np
import exp01_reconcile as r


class Review(unittest.TestCase):
    def test_capital(self):
        t = [1, 1, 2, 10, 11, 3, .066, 102.934]
        self.assertAlmostEqual(r.ledger([t], 22, 102.934), .066)
        for wrong in ([t, t], [[*t[:-2], .132, 102.868]],
                      [[1, 1, 2, 10, 11, 4, .088, 103.912]]):
            with self.assertRaises(ValueError):
                r.ledger(wrong, 22, wrong[-1][-1])

    def test_multiplicity(self):
        np.testing.assert_allclose(r.holm([.3, .001, .01, 1]), [.6, .004, .03, 1])

    def test_check_purge(self):
        self.assertTrue(r.purge(100, 293))
        self.assertFalse(r.purge(101, 293))

    def test_empty_day(self):
        self.assertEqual(r.maxdd([100, 80, 90]), .2)
        self.assertAlmostEqual(r.maxdd([100, 120, 100]), 1/6)
