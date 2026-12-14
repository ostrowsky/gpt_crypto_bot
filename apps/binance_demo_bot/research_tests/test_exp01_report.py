import unittest
from exp01_discovery_report import basic, heat, average


class Presentation(unittest.TestCase):
    def test_checked_denominators(self):
        obj = basic([dict(trades="0", stopped="0", net="0"),
                     dict(trades="5", stopped="1", net="2")])
        self.assertEqual(obj, (1, 1, 5, 1))
        self.assertEqual(average([dict(n=1, coverage=0), dict(n=3, coverage=1)], "coverage"), .75)

    def test_unknown_not_zero(self):
        self.assertIn("—", heat(float("nan")))
        self.assertIn("0.00", heat(0.))
