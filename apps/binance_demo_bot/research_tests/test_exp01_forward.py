import unittest
import exp01_forward as f


class Forward(unittest.TestCase):
    def test_C7a(self):
        bars = [[i*300000,100,101,99,100,1,i*300000+299999,1] for i in range(289)]
        self.assertEqual(len(f.closed(bars,86400)),288)
        with self.assertRaises(ValueError):
            f.closed(bars[1:],86400)

    def test_C7b(self):
        p = f.wallet()
        p["pending"] = ["BTCUSDT",300]
        f.mark(p,300,[100,120,98,112],8,48)
        self.assertEqual(p["position"]["high"],120)
        f.mark(p,600,[105,110,103,108],8,48)
        self.assertIsNone(p["position"])
        self.assertAlmostEqual(p["cash"],101.434)
