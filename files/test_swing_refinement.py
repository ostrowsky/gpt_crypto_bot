import unittest

import numpy as np

import audit_swing_refinement as r


class RefinementTests(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(len(set(r.KEYS)), 32)
        self.assertIn("ABCDE", r.KEYS)

    def test_gate_boundaries(self):
        self.assertEqual(r.stage(False, 0., False, -0.001, 1.), ("regime", False))
        self.assertEqual(r.stage(False, 0., True, -0.005, 0.), ("utility", True))
        self.assertEqual(r.stage(False, 0., True, -0.001, -1.), ("utility", False))
        self.assertEqual(r.stage(True, -0.05, False, 0., 0.), ("smooth", True))
        self.assertEqual(r.stage(True, -0.051, False, 0., 0.), ("smooth", False))

    def test_empirical_cutoff_has_embargo(self):
        t = r.m.BOUND[-1]
        rows = [[t-12, j % 2, j] for j in range(30)]
        rows.extend([[t-11, 1, 99], [t-12, 0, np.nan]])
        models, stats = r.fit_samples(rows, 12, 30)
        self.assertEqual(list(models), [2024])
        self.assertEqual(stats[2024]["n"], 30)
        self.assertEqual(stats[2024]["positive"], 15)

    def setUp(self):
        self.p = {k: np.full(80, v, float) for k, v in
                  dict(o=100, c=100, h=101, l=99, v=1, sd=.02, atr=1).items()}
        self.p["t"] = r.m.BOUND[-1]+np.arange(80)
        self.p["c"][50:55] = [103, 110, 109, 107, 105]
        self.p["c"][55:57] = [104, 111]
        self.models = {2024: ((np.zeros(7), np.ones(7), np.r_[1., np.zeros(7)]), .5)}

    def test_recovery_uses_only_prefix_and_sells_at_next_open(self):
        before = r.correction_features(self.p, 50, 55)
        self.assertEqual(r.defer(self.p, 50, 55, 75, self.models), 57)
        self.p["c"][57:] = 300
        self.assertEqual(r.defer(self.p, 50, 55, 75, self.models), 57)
        self.p["c"][55:] = 103.5
        np.testing.assert_allclose(before, r.correction_features(self.p, 50, 55))
        self.assertEqual(r.defer(self.p, 50, 55, 75, self.models), 61)
        self.assertEqual(r.defer(self.p, 50, 55, 58, self.models), 58)
        self.assertTrue(np.isnan(r.recovery(self.p, 50, 55, 66)))

    def test_extension_stops_on_loss_or_missing_model(self):
        self.assertEqual(r.defer(self.p, 50, 55, 75, {}), 55)
        self.p["c"][55] = 101
        self.assertEqual(r.defer(self.p, 50, 55, 75, self.models), 56)
        self.p["c"][54] = 99
        self.assertEqual(r.defer(self.p, 50, 55, 75, self.models), 55)

    def test_structure_overrides_extension_after_arming(self):
        self.assertEqual(r.exit_paths(self.p, 50, 55, 75, self.models, np.array([50, 54])),
                         {"": 55, "D": 57, "E": 55, "DE": 55})
        self.assertEqual(r.exit_paths(self.p, 50, 55, 75, self.models, np.array([52]))["E"], 53)

    def test_structure_needs_confirmation(self):
        p = {k: v[:6] for k, v in self.p.items()}
        p["h"][3:] -= 1
        p["l"][3:] -= 1
        btc = np.ones(6)
        self.assertFalse(len(r.structure(p, btc)))
        btc[-1] = 2
        self.assertEqual(r.structure(p, btc).tolist(), [5])
        p["l"][3:] += 1
        self.assertFalse(len(r.structure(p, btc)))

    def test_separate_alert_clock_and_unique_legs(self):
        rows = [[t, 0, "TRX", t+2, t+2, 40, 3, 20] for t in [1, 4, 7, 13]]
        alerts = r.notify(rows, [[0, 0, "TRX", 7, 7, 40, -1, 0]])
        self.assertEqual([v[0] for v in alerts], [7, 13])
        self.assertEqual(r.w.score(alerts)["full"], 1)
        self.assertEqual(r.compare([rows[0]], alerts)["new_full"], 0)

    def test_control_matches_month_and_counts_duplicate_hits_once(self):
        pool = [[i, 0, "S", 7, 7, 9, grade, 7] for i, grade in enumerate([3, 3, -1])]
        self.assertEqual(r.control(pool, pool, [1, 1, 2]), (1, 2))
        self.assertEqual(r.control(pool, pool[2:], [1, 1, 2]), (0, 0))

    def test_more_alerts_cannot_qualify_account(self):
        p = dict(known=120, full=5, precision=5/120, dd=.1, net=.3, stress=.2)
        row = dict(portfolio=p, combined=dict(known=150, full=10, precision=10/150))
        period = dict(arms=dict(base=row, C=row), btc=.1)
        results = dict(validation=period, test=period)
        self.assertEqual(r.verdict(results, "C"), "alert_shadow")
        p["known"] = 99
        self.assertEqual(r.verdict(results, "C"), "unknown")
