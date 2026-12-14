import unittest
import verify_discovery as v


class Portable(unittest.TestCase):
    def test_cost_and_overlap(self):
        trade = ["x", "0", "1", "2", "10", "11", "3", ".066", "102.934"]
        self.assertAlmostEqual(v.audit([trade], 22), 2.934)
        with self.assertRaises(ValueError):
            v.audit([trade, trade], 22)
        with self.assertRaises(ValueError):
            v.audit([trade[:-2]+[".132", "102.868"]], 22)

    def test_holm(self):
        self.assertEqual(v.adjust([.1, .75, .01]), [.2, .75, .03])
