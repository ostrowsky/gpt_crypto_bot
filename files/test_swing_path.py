import unittest

import numpy as np

import audit_swing_path as m


class PathTests(unittest.TestCase):
    def test_factorial(self):
        arms = set(m.KEYS) | {k+"E" for k in m.KEYS}
        self.assertEqual(len(arms), 32)
        self.assertIn("ABCDE", arms)

    def test_exhaustion_and_continuation_use_next_open(self):
        close = np.array([100., 100., 104., 105., 105.])
        self.assertIsNone(m.stop(close, 100., .02, 1, 4, np.full(5, .44)))
        self.assertEqual(m.stop(close, 100., .02, 1, 5, np.full(5, .44)), 4)
        self.assertIsNone(m.stop(close, 100., .02, 1, 5, np.full(5, .51)))

    def test_advance_window_excludes_last_day(self):
        p = dict(c=np.linspace(100., 130., 80), tr=np.ones(80), v=np.arange(1., 81.))
        ref = m.advance(p, 70)
        for v in p.values():
            v[64:] *= 10
        np.testing.assert_allclose(ref, m.advance(p, 70))
        p["v"][60] *= 10
        self.assertNotEqual(ref[1], m.advance(p, 70)[1])

    def test_label_requires_sustained_growth_and_limited_drawdown(self):
        p = dict(o=np.ones(50), c=np.full(50, np.exp(.03)), sd=np.full(50, .02))
        np.testing.assert_allclose(m.targets(p, 8), [1, 1.5, 0])
        p["c"][9] = np.exp(-.04)
        np.testing.assert_allclose(m.targets(p, 8), [0, 1.5, 2])
        self.assertTrue(np.isnan(m.targets(p, 9)).all())

    def test_continuation_state_is_prefix_stable(self):
        c = np.linspace(80., 110., 100)
        sd = c*.0002
        old = m.state(c, sd)
        c[71:] = 50.
        self.assertTrue((old < 96).all())
        np.testing.assert_equal(old[:71], m.state(c, sd)[:71])

    def test_warning_overlay_never_delays_and_keeps_margin(self):
        tickets = [(1, 0, "B", 12, 12, 14, 1, 8, .3)]
        table = np.zeros((1, 27))
        table[0, 18:] = [12, 1, 8, 9, 2, 8, 10, 3, 8]
        self.assertEqual(m.overlay(tickets, table, True, True)[0],
                         (1, 0, "B", 9, 9, 14, 2, 8, .3))
        self.assertEqual(m.overlay(tickets, table, False, False), tickets)

    def test_missing_training_abstains_only_on_gated_entries(self):
        data = np.full((1, 8), np.nan)
        self.assertTrue(m.choose(data, "")[0])
        self.assertFalse(m.choose(data, "B")[0])
        self.assertFalse(m.choose(data, "", duration=True)[0])

    def test_economic_interest_requires_both_late_windows(self):
        reference = dict(known=105, full=5, precision=.048, net=.03, stress=.01)
        raised = dict(known=105, full=6, precision=.057, net=.08, stress=.04, dd=.24)
        arms = dict(E=dict(entries=200, portfolio=reference),
                    AE=dict(entries=150, precision=.07, random=.05, portfolio=raised))
        rows = dict(validation=dict(arms=arms, btc=.02), test=dict(arms=arms, btc=.02))
        self.assertEqual(m.verdict(rows, "AE", "E"), "economic_shadow")
        rows["test"]["btc"] = .09
        self.assertEqual(m.verdict(rows, "AE", "E"), "shadow_only")
        arms["AE"]["random"] = .08
        self.assertEqual(m.verdict(rows, "AE", "E"), "reject")
        raised["known"] = 99
        self.assertEqual(m.verdict(rows, "AE", "E"), "unknown")
