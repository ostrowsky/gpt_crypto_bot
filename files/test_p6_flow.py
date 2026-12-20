import unittest

import numpy as np

import audit_p6_flow as a
import p6_flow_data as m
import fetch_p6_flow as fetch


class Signals(unittest.TestCase):
    def setUp(self):
        self.bars = np.ones((1, 198, 5))*10
        self.bars[0, -1, 4] = 11
        self.spot = np.ones((1, 198, 3))*10
        self.spot[0, -1, 0] = 11
        self.spot[0, :, 2] = 5
        self.perp = self.spot[:, -4:].copy()

    def votes(self, oi=9):
        f = m.flow(self.bars, self.spot, self.perp, np.array([10]), np.array([oi]))
        return dict(zip(m.LABELS, f[0]))

    def test_strength_and_prior_baseline(self):
        self.spot[0, -18:, 2] = 6
        self.assertEqual(self.votes()["P"], 1)
        self.spot[0, :-18, 2] = 7
        self.assertEqual(self.votes()["P"], 0)
        self.spot[0, :-18, 2] = 4
        self.spot[0, -3:, 2] = 5
        self.assertEqual(self.votes()["P"], 0)

    def test_missing_long_history_not_borrowed(self):
        self.spot[0, 0] = np.nan
        r = self.votes()
        self.assertEqual((r["P"], r["A"], r["T"]), (-1, 0, 0))

    def test_mechanism(self):
        self.spot[0, -4:, 2] = 6
        self.assertEqual(self.votes()["M"], 1)
        self.assertEqual(self.votes(11)["M"], 0)
        self.assertEqual(self.votes(10)["M"], 0)
        self.spot[0, -1, 2] = 7
        self.assertEqual(self.votes(11)["M"], 1)
        self.assertEqual(self.votes(np.nan)["T"], -1)
        self.assertEqual(self.votes(9)["C"], 1)
        self.assertEqual(self.votes(11)["F"], 1)

    def test_lead_requires_earlier_crossing(self):
        self.spot[0, -2:, 2] = 6
        self.assertEqual(self.votes()["L"], 1)
        self.perp[0, -1, 2] = 6
        self.assertEqual(self.votes()["L"], 1)
        self.perp[0, -2, 2] = 6
        self.assertEqual(self.votes()["L"], 0)
        self.perp[0, -2, 2] = 5
        self.perp[0, -4, 2] = 6
        self.assertEqual(self.votes()["L"], 0)

    def test_price_mapping(self):
        self.perp[0, :, 0] *= 1000
        self.assertEqual(self.votes()["L"], 0)
        self.perp[0, -2, 0] *= 2
        self.assertEqual(self.votes()["L"], -1)
        self.spot[0, -1, 0] = 30
        self.assertEqual(self.votes()["T"], -1)

    def test_absorption(self):
        self.spot[0, -3:, 2] = 4
        self.bars[0, -5, 3] = 9
        self.assertEqual(self.votes()["A"], 1)
        self.bars[0, -3, 3] = 8
        self.assertEqual(self.votes()["A"], 0)
        self.bars[0, -3, 3] = 10
        self.bars[0, -3, 1] = 12
        self.assertEqual(self.votes()["A"], 0)

    def test_timing_requires_demand(self):
        self.spot[0, -2:, 2] = [3, 4]
        self.assertEqual(self.votes()["T"], 0)
        self.spot[0, -2:, 2] = [6, 6]
        self.assertEqual(self.votes()["T"], 1)
        self.assertEqual(self.votes(11)["T"], 0)
        self.spot[0, -1, 2] = 7
        self.assertEqual(self.votes(11)["T"], 1)


class Replay(unittest.TestCase):
    def test_existing_schedule(self):
        d = dict(slots=np.ones((3, 5), bool), source=np.array([1, 2, 0]))
        h = np.array([[.9, .8, .7, .7, .6], [.95, .8, .8, .6, .6], [.7, .7, .6, .6, .6]])
        slots = a.schedule(d, h, "D")
        np.testing.assert_equal(a.t.first_true(slots), [0, 1, 1])
        np.testing.assert_equal(a.t.first_true(slots), a.prev.choose("D", dict(d, x=None), h, None))
        self.assertTrue(a.schedule(d, h, "raw").all())

    def test_no_oracle_and_missing(self):
        mask = np.ones((4, 5), bool)
        mask[2, 1] = False
        votes = np.array([[0, 1, 1, 0, 1], [0, 0, 0, 0, 0], [0, 1, 0, -1, 1], [-1, 1, 0, 0, 0]])
        np.testing.assert_equal(a.dynamic(mask, votes), [1, -1, 3, 0])
        votes[0, 2:] = 0
        self.assertEqual(a.dynamic(mask, votes)[0], 1)

    def test_complete_case_and_unanimity(self):
        flags = np.array([[0, 0, 0, -1], [1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 0]])
        valid, high, no = a.masks(flags, "PMLA")
        np.testing.assert_equal(valid, [0, 1, 1, 1])
        np.testing.assert_equal(high, [0, 0, 0, 1])
        np.testing.assert_equal(no, [0, 0, 1, 0])
        self.assertEqual(len(a.KEYS)*2, 32)

    def test_branch_matched_only(self):
        f = np.array([[0, 1, 0, 0, 1, 1, 0], [0, 0, 0, 0, 0, 1, 0], [0, 1, 0, 0, 1, 0, 1]])
        valid, yes, reject = a.masks(f, "C+")
        np.testing.assert_equal(valid, [1, 1, 0])
        np.testing.assert_equal(yes, [1, 0, 0])
        np.testing.assert_equal(reject, [0, 1, 0])

    def test_random_timing_preserves_eligibility_and_skips(self):
        group = np.array([0, 0, 0, 1])
        rows = np.array([0, 0, 1, 1, 2, 2, 3])
        col = np.array([0, 1, 0, 1, 0, 1, 1])
        p = a.lag_weights(group, np.array([0, 1, -1, 1]), rows, col)
        np.testing.assert_allclose(p, [1/3]*6+[1])
        self.assertAlmostEqual(p.sum(), 3)

    def test_transitions_include_skips_and_missing(self):
        d = dict(times=np.array([[0, 1, 2]]*5))
        cases = a.transitions(d, np.ones(5, bool), np.zeros(5, int), np.array([0, 1, -1, 2, 0]),
                              np.array([[1, 1, 1], [0, 1, 0], [0, 0, 0], [0, 0, 1], [-1, 1, 1]]), 2)
        for k, ids in dict(same=[0, 4], later=[1], skipped=[2, 3], fallback=[4], supported=[0, 1]).items():
            np.testing.assert_equal(cases[k], ids)

    def test_shared_mature_outcomes_only(self):
        before = dict(known=np.array([1, 0, 1], bool), sold=np.array([1, 1, 0], bool),
                      early=np.array([0, 0, 1], bool), net=np.array([.1, .2, 0]), month=np.zeros(3, int))
        after = dict(known=np.array([1, 1, 0], bool), sold=np.array([0, 1, 1], bool),
                     early=np.array([1, 0, 0], bool), net=np.array([0, .3, .4]))
        r = a.paired_entries(before, after)
        self.assertEqual((r["precision_n"], r["precision_delta"], r["mean_n"]), (1, 1., 1))
        self.assertAlmostEqual(r["mean_delta"], .1)

    def test_common_support_and_pattern_counts(self):
        f = np.array([[1, 0, 1, 0], [0, 1, 1, 1], [1, 1, -1, 0], [0, 0, 0, 0]])
        groups = list(a.shared_support(f))
        self.assertEqual(sum(s.sum() for k, h, s in groups), 3)
        self.assertEqual(groups[0][1].sum(), 3)
        self.assertEqual(groups[-1][1].sum(), 1)
        self.assertEqual(next(s.sum() for k, h, s in groups if k == "MLA"), 1)

    def test_gate(self):
        ref = dict(precision=.1, mean=0, non_early_mean=-.04, **{k: 100 for k in a.SETS})
        stat = dict(precision=.2, mean=.01, non_early_mean=-.04, sold=100,
                    **{"keep_"+k: 95 for k in a.SETS})
        c = dict(mean_low=.001, precision_low=.01)
        self.assertEqual(a.gate(stat, ref, ref, c), ("PASS", True))
        stat["keep_cycles"] = 94
        self.assertEqual(a.gate(stat, ref, ref, dict(c, mean_low=0)), ("FAIL", False))
        self.assertEqual(a.gate(dict(stat, sold=99), ref, ref, c)[0], "UNKNOWN")

    def test_perpetual_path(self):
        self.assertIn("/um/monthly/klines/", fetch.url("U", "BTCUSDT", "2020-01"))
        self.assertIn("/um/daily/klines/", fetch.url("U", "BTCUSDT", "2026-12-01"))
        with self.assertRaises(AssertionError):
            fetch.target("U", "../x", "2026-12")

    def test_archives_prioritize_new(self):
        a1 = {"k": np.array([[11, 2], [12, 4]])}
        a2 = {"k": np.array([[12, 3]])}
        np.testing.assert_equal(m.combined([a1, a2], "k"), [[11, 2], [12, 3]])


if __name__ == "__main__":
    unittest.main()
