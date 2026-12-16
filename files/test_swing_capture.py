import unittest

import numpy as np

import audit_swing_capture as c
from test_swing_factorial import market


class CaptureTests(unittest.TestCase):
    def test_outcomes_and_gap(self):
        p = market(200)
        p["c"][50:85, 1] = 103.
        p["c"][110, 1] = 114.
        candidates = [(1, 50, None, "smooth", 1)]
        smooth, duration = c.targets(p, candidates)
        self.assertEqual((smooth[0], duration[0]), (1, 20))
        p["c"][109, 1] = 115.
        self.assertEqual(c.targets(p, candidates)[1][0], 10)
        p["c"][75, 1] = np.nan
        self.assertTrue(np.isnan(c.targets(p, candidates)).all())

    def test_accumulation_causal(self):
        p = market(200)
        p["high_bar"] = p["c"]+4
        p["o"] += 1
        p["high_bar"][138:150, 1] = 100.1
        p["o"][138:150, 1] = 99.9
        p["low_bar"][144:150, 1] = 99.5
        p["c"][150, 1] = 100.4
        p["o"][150, 1] = 100.2
        x = c.accumulate(p)
        self.assertTrue(x[150, 1])
        p["c"][151:] *= 2
        np.testing.assert_array_equal(x[:151], c.accumulate(p)[:151])

    def test_chosen_risk(self):
        rows = [dict(net=.2, drawdown=.26, full=40, precision=.2),
                dict(net=0, drawdown=.1, full=32, precision=.3),
                dict(net=.01, drawdown=.25, full=21, precision=.4),
                dict(net=.9, drawdown=.16, full=15, precision=.8)]
        self.assertIs(c.select(rows), rows[2])
        self.assertIsNone(c.select(rows[:2]))

    def test_two_fills_cash_and_fees(self):
        p = market(100)
        orders = {50: [(1, 65, 54, 0., "smooth")]}
        p["o"][54, 1] = 110.
        p["o"][65, 1] = 120.
        out = c.account(p, orders, [(0, 90, {1})], .0015, True, 1., fixed=True)
        self.assertAlmostEqual(out["final"], 9000+(350/100+650/110)*120*.9985/1.0015)
        self.assertEqual(out["tickets"][0][3:6], [54, 350., 650.])

    def test_late_add_does_not_create_early_cycle(self):
        p = market(100)
        p["c"][80, 1] = 130
        p["o"][81, 1] = 129
        truth = np.ones_like(p["c"], bool), {(1, 50): 0}, [(46, 80, 55)]
        trades = [(1, 50, 81, 56, 350., 650., "smooth")]
        self.assertEqual(c.score(p, trades, truth)["early"], 0)
        trades = [(1, 50, 81, 54, 350., 650., "smooth")]
        self.assertEqual(c.score(p, trades, truth)["full"], 1)

    def test_boundary_and_exit_before_add(self):
        p = market(100)
        p["c"][51, 1] = 102
        self.assertIsNone(c.plan(p, 1, 50, 52, 0, 60)[1])
        out = c.account(p, {50: [(1, 68, 52, 0., "aw")]},
                        [(0, 52, {1})], 0., True, 1., fixed=True)
        self.assertEqual(out["tickets"][0][2:4], [None, None])
        self.assertEqual(len(c.ARMS), 32)

    def test_duplicate_source_and_threshold(self):
        paths = {j: [(25+j, None), (40+j, None)] for j in range(3)}
        rows = [(0, 1, 10, "aw", (0, .002), -.002, (.04, .04)),
                (1, 1, 10, "smooth", (1, -.8), .01, (0., 0.)),
                (2, 1, 10, "accumulation", (2, -.7), 0., (0., 0.))]
        self.assertEqual(c.schedule(rows, paths, "SAD", 0)[10], [(1, 41, None, 0., "smooth")])
        self.assertEqual(c.schedule(rows, paths, "SAD", -.005)[10], [(1, 40, None, .04, "aw")])

    def test_duration_exit_and_add_are_prefix_stable(self):
        p = market(100)
        p["c"][51:54, 1] = [102, 106, 103]
        original = c.plan(p, 1, 50, None, 3, 100)
        self.assertEqual(original, (54, 52))
        p["c"][54:, 1] = 90
        self.assertEqual(c.plan(p, 1, 50, None, 3, 100), original)
