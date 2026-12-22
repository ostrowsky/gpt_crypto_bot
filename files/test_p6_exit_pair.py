import unittest
import numpy as np
import audit_p6_exit_pair as a
import audit_p6_rescue as b
import audit_btc_watch as btc


class Comparison(unittest.TestCase):
    def test_breakout_requires_two_minutes_and_continuity(self):
        z = np.ones((250, 6))
        z[:, 0] = np.arange(250)*60000
        z[:, 2] = 2
        z[70:72, 3:] = [1.2, 4, 3.5]
        z[73, 2:4] = 3
        np.testing.assert_array_equal(btc.events(z), [73])
        z[70, 5] = 2
        self.assertFalse(len(btc.events(z)))
        z[70, 5] = 3.5
        z[60:, 0] += 60000
        self.assertFalse(len(btc.events(z)))

    def test_existing_protection_survives_switch(self):
        p = dict(o=np.full(8, 100.), c=np.array([100., 101., 102., 103., 97.5, 96., 95., 94.]),
                 atr=np.ones(8), sd=np.full(8, .03))
        self.assertEqual(a.alternate(p, 1, np.zeros(8, int), np.arange(8)), [5, 5, 6])
        p["c"][4] = 98.5
        self.assertEqual(a.alternate(p, 1, np.zeros(8, int), np.arange(8)), [5, 6, 6])

    def test_armed_profit_lock(self):
        p = dict(o=np.full(6, 100.), c=np.array([100., 104., 108., 115., 110., 106.]),
                 atr=np.ones(6)*3, sd=np.full(6, .02))
        self.assertEqual(a.alternate(p, 1, np.zeros(6, int), np.arange(6)), [5]*3)

    def test_zone_next_open(self):
        p = dict(o=np.ones(27)*100, c=np.linspace(100., 109., 27),
                 atr=np.ones(27), sd=np.ones(27)*.015)
        self.assertEqual(a.alternate(p, 1, np.zeros(27, int), np.arange(27)), [25]*3)

    def test_held_uses_initial_members_and_last_quote(self):
        prices = np.array([[1., 2., np.nan], [2., 2., 5.], [3., 2., 50.]])
        live = np.array([[1, 1, 0], [1, 0, 1], [1, 0, 1]], bool)
        self.assertEqual(a.benchmarks((4, prices, live, np.array([1., 1., 3.])), 4, 6), (1., 2.))

    def test_depth_excludes_future(self):
        h = np.arange(1000)*b.HOUR
        bid = np.ones((1000, 6))
        ask = bid.copy()
        bid[901:] = 100
        np.testing.assert_allclose(b.features(h, bid, ask, h[900]), 0)
        self.assertTrue(np.isnan(b.features(h, bid, ask, h[5])).all())
