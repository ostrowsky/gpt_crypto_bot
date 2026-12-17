import unittest

import numpy as np

import audit_swing_selection as s


class SelectionTests(unittest.TestCase):
    def test_volume_uses_whole_interval(self):
        t = np.arange(32)*900000
        np.testing.assert_equal(s.quarters(t, np.arange(32), np.array([0, 14400000])), [120, 376])
        t[4] += 1
        with self.assertRaises(ValueError):
            s.quarters(t, np.arange(32), np.array([0]))

    def test_combinations(self):
        self.assertEqual(len(set(s.ARMS)), 32)
        self.assertIn("ABCDE", s.ARMS)
        self.assertIn("", s.ARMS)

    def test_prefix_at_entry(self):
        c = np.arange(210, dtype=float)+100.
        p = dict(c=c, l=c-2, h=c+1, sd=c*.0001, v=c*5, atr=c*.001)
        before = s.features(p, 110, np.zeros(2))
        for x in p.values():
            x[110:] *= .01
        np.testing.assert_equal(before, s.features(p, 110, np.zeros(2)))

    def test_duration_purge_and_labels(self):
        p = dict(o=np.full(100, 100.), c=np.full(100, 110.), sd=np.full(100, .02))
        self.assertEqual(s.targets(p, 16), [1, 1, 1, 1])
        self.assertTrue(np.isnan(s.targets(p, 17)).all())
        rows = np.ones((3, 22))
        rows[2, 18] = np.nan
        np.testing.assert_equal(s.training(np.array([16, 17, 12]), rows, 100), [True, False, False])
        p["c"][16:28] = 99.
        self.assertEqual(s.targets(p, 16), [0, 0, 1, 1])

    def test_exhaustion_requires_two_signs_and_four_days(self):
        c = np.full(40, 110.)
        p = dict(o=np.full(40, 100.), h=c+1, l=c-11, c=c,
                 v=np.full(40, 10.), sd=np.full(40, .02), atr=np.ones(40))
        p["h"][21] = 125.
        p["v"][21:] = 1.
        self.assertIsNone(s.warning(p, 1, 30))
        p["h"][24] = 125.
        self.assertEqual(s.warning(p, 1, 30), 25)
        self.assertIsNone(s.warning(p, 1, 25))
        p["c"][25:] = 50.
        self.assertEqual(s.warning(p, 1, 30), 25)

    def test_exact_random_deduplication_across_months(self):
        wins = {(0, "X", 42): 2, (1, "X", 42): 1}
        self.assertAlmostEqual(s.expected_unique({0: 4, 1: 2}, {0: 2, 1: 1}, wins), 1-1/12)

    def test_frozen_ranks_and_missing(self):
        got = s.percentile(np.array([0, 2, 4, np.nan]), np.array([1, 2, 3]))
        np.testing.assert_allclose(got, [0, 2/3, 1, np.nan])
        scores = np.zeros((3, len(s.SELECT)))
        scores[:, 0] = [np.nan, .2, -.1]
        rows = [[0, 0, k] for k in "ABC"]
        self.assertEqual([v[2] for v in s.selected(rows, scores, "A")], ["B"])

    def test_stress_is_the_same_as_bar_replay(self):
        prices = {k: (np.arange(10.)+100, np.arange(10.)+110) for k in "ABC"}
        orders = [(1, 0, "A", 3, 3, 10, 0, 0), (2, 0, "B", 5, 5, 5, -1, 0),
                  (3, 0, "C", 8, 8, 10, 0, 0)]
        for loss in (False, True):
            ref = s.w.account(orders, prices, 0, 10, .003, loss)[0]
            self.assertAlmostEqual(ref["net"], s.stress(orders, prices, 10, loss))

    def test_shadow_needs_both_late_windows(self):
        base = dict(full=5, precision=.03, net=.2, stress=.1)
        p = dict(base, full=7, precision=.04, dd=.23, known=150)
        arms = dict(UP=dict(portfolio=base), A=dict(portfolio=p, precision=.02, random=.01))
        window = dict(arms=arms, btc=.5)
        z = dict(external=dict(validation=window, test=window))
        self.assertEqual(s.verdict(z, "A"), "shadow_only")
        p["full"] = 5
        self.assertEqual(s.verdict(z, "A"), "reject")
