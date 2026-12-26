import unittest
from unittest.mock import patch
import numpy as np
import audit_p6_hour_bridge as m
from p6_hour_archive import valid_hours


class Bridge(unittest.TestCase):
    def setUp(self):
        self.z = np.ones((40, 6))*100
        self.z[1:, 4] = 102
        self.z[3:, 1] = 102
        self.f = [np.zeros(40), np.zeros(40, bool), np.ones(40)*5,
                  np.zeros(40), np.ones(40, bool)]
        self.f[0][0] = 35
        self.f[3][2] = 1

    def run_rule(self, rule, tracks=None):
        return m.combine(self.z, 1, self.f, tracks or {}, rule)

    def test_volume_and_bridge(self):
        self.assertEqual(self.run_rule("base"), {1: 3})
        self.assertEqual(self.run_rule("B"), {1: 11})
        self.assertEqual(self.run_rule("E", {2: 15}), {1: 15, 2: 15})
        self.assertEqual(self.run_rule("ABCDE", {2: 15}), {1: 15, 2: 15})

    def test_threshold_and_breakout(self):
        self.f[0][4] = 24
        self.assertIn(5, self.run_rule("C"))
        self.assertNotIn(5, self.run_rule("base"))
        self.z[3, 1] = 99
        self.assertNotIn(5, self.run_rule("C"))
        self.f[1][4] = True
        self.assertIn(5, self.run_rule("D"))

    def test_refresh_after_expiry(self):
        b = np.ones((30,5))*100
        b[:, 0] = np.arange(30)
        b[16:19, 4] = 101
        b[18, 3] = 101
        core = np.isin(b[:,0], [9,15])
        with patch.object(m.live, "features", return_value=(np.full(30,.02), np.ones(30),
                                                          core, core)):
            self.assertFalse(m.tracks(b, False)[1])
            self.assertIn(76, m.tracks(b, True)[1])

    def test_live_parity(self):
        c = 100*np.exp(np.cumsum(np.random.default_rng(235).normal(0,.01,4000)))
        b = np.column_stack((np.arange(len(c)), c, c*1.01, c*.99, c))
        trades = m.tracks(b, False)[1]
        self.assertTrue(trades)
        b[:,0] *= m.live.STEP
        events = m.live.advance({}, b)
        expected = {4*e["t"]:4*len(b) for e in events if e["kind"]=="start"}
        expected.update({4*e["entry"]:4*e["t"] for e in events if e["kind"]=="end"})
        self.assertEqual(trades, expected)

    def test_no_lookahead(self):
        z = np.random.default_rng(31).uniform(98,102,(500,6))
        z[:,0] = np.arange(len(z))
        for a,b in zip(m.hourly(z), m.hourly(z[:420])):
            np.testing.assert_allclose(a[:420], b)

    def test_invalid_hour_creates_break(self):
        z = np.ones((5, 6))
        z[:, 0] = np.arange(5)*3600000
        z[1, 1] = 0
        z[2, 0] += 1
        z[3, 5] = -1
        np.testing.assert_array_equal(z[valid_hours(z), 0], [0, 14400000])

    def test_p6_collision_and_open_tail(self):
        self.f[0][-2] = 35
        self.assertEqual(self.run_rule("base", {1: 5}), {1: 5, 39: 40})

    def test_same_leg_counts_once_per_symbol(self):
        d = m.pd.DataFrame([["base","X",1,True], ["A","Y",1,True],
                            ["A","Y",1,True], ["A","X",1,False]],
                           columns=["rule","sym","leg","hit"])
        self.assertEqual(m.changes(d)["A"], (1, 1))
