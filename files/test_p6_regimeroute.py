import unittest
import numpy as np
import audit_p6_regimeroute as r


class RegimeTests(unittest.TestCase):
    def test_closed_only(self):
        c = np.ones(182)
        for long, short, label in [(1, 1, "up"), (3, 1, "recovery"),
                                   (1, 3, "pullback"), (3, 3, "down")]:
            c[0], c[138], c[180], c[181] = long, short, 2, np.nan
            self.assertEqual(r.state(c, 181), label)
        c[100] = np.nan
        self.assertEqual(r.state(c, 181), "missing")

    def test_unclosed_and_same_time_excluded(self):
        net = np.ones((42, 5))
        net[:20, 1] = 2
        net[20:40, 2] = 4
        net[40:, 4] = 100
        states = np.array(["up"]*20+["down"]*22)
        sold = np.arange(42)
        self.assertEqual(r.select(40, "up", states, sold, net), (2, 1, True))
        self.assertEqual(r.select(40, "missing", states, sold, net), (2, 2, False))
        net[0, :] = np.nan
        self.assertEqual(r.select(40, "up", states, sold, net), (2, 2, False))
        self.assertEqual(r.select(19, "up", states, sold, net), (3, 3, False))
