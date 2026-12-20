import unittest
import tempfile
from pathlib import Path
import zipfile

import numpy as np

import audit_p6_external as m
from fetch_p6_external import DAY, MIN, STEP


class MarketTests(unittest.TestCase):
    def test_parse_epoch_and_field_mapping(self):
        raw = b"1764547200000000,1,2,3,4,5,6,70,8,9,40,11"
        self.assertEqual(list(m.market_rows("S", raw)), [(1764547200000, 4., 70., 40.)])
        row = b"create_time,symbol\n2026-12-01 00:00:00,TEST,10,20,30,40,50,60"
        self.assertEqual(list(m.market_rows("O", row)), [(m.source.DEC, 10., 40., 50.)])

    def test_exact_stamp_only(self):
        result = m.lookup(np.array([[1, .4], [3, .7]]), np.array([0, 1, 2, 3, 4]))
        np.testing.assert_equal(result[:, 0], [np.nan, .4, np.nan, .7, np.nan])

    def test_spot_strength_and_price_alignment(self):
        data = np.array([[i*STEP, 100, 10, 6 if i != 0 else 4] for i in range(5)], float)
        def flag():
            return m.spot_votes(data, np.array([4*STEP]), np.full((1, 4), 100))[0]
        data[4, 3] = 0
        self.assertEqual(flag(), 1)
        data[0, 2] = 20
        self.assertEqual(flag(), 0)
        data[1, 1] = 99
        self.assertEqual(flag(), -1)
        data[1, 1] = 100
        data[1, 2] = 0
        self.assertEqual(flag(), -1)

    def test_open_interest_and_participant_ratio(self):
        data = np.array([[0, 5, 1.5, 1.], [STEP-10*MIN, 4, 1.6, 1.1],
                         [STEP, 3, 1.6, 1.], [2*STEP-10*MIN, 6, 1.7, 1.]])
        oi, large, cover = m.derivative_votes(data, np.arange(1, 4)*STEP, np.ones(3, bool))
        np.testing.assert_equal(oi, [0, 1, -1])
        np.testing.assert_equal(large, [0, 1, -1])
        np.testing.assert_equal(cover, [1, 0, -1])

    def test_funding_clock_and_staleness(self):
        data = np.array([[10, .0001], [20, .001], [40, np.nan]])
        np.testing.assert_equal(m.funding_votes(data, np.array([10, 20, 21, 41])), [-1, 1, 0, -1])
        np.testing.assert_equal(m.funding_votes(data[:1], np.array([DAY])), [-1])

    def test_paths(self):
        self.assertEqual(m.source.filename("S", "\u5e01USDT", "2025-12").suffix, ".zip")
        with self.assertRaises(AssertionError):
            m.source.filename("S", "../escape", "2025-12")
        self.assertTrue(m.source.url("O", "A", "2026-01-01").endswith("/A/A-metrics-2026-01-01.zip"))

    def test_compressed_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"O"/"A_2026-12-01.zip"
            path.parent.mkdir()
            with zipfile.ZipFile(path, "w") as output:
                output.writestr("day.csv", "create_time,symbol\n2026-12-01 03:50:00,A,10,20,30,40,50,60\n"
                                "2026-12-01 03:55:00,A,10,20,30,40,50,60")
            key, record, data = m.parse_file(path)
            self.assertEqual(key, ("O", "A"))
            self.assertEqual(len(record[1]), 64)
            np.testing.assert_equal(data, [[m.source.DEC+STEP-10*MIN, 10., 40., 50.]])


class ParticipantTests(unittest.TestCase):
    def test_no_future_rank_or_coverage(self):
        cut = 60*DAY
        series = dict(a=[[cut-1, 1], [cut, -1]], b=[[cut-1, -1], [cut, 1]],
                      c=[[cut-46*DAY, 2]], d=[[cut-2, 3]], e=[[cut-2, 3]])
        accounts = {k: dict(first=0, complete=True) for k in series}
        accounts["d"]["first"] = cut
        accounts["e"]["complete"] = False
        self.assertEqual(m.leaders(series, accounts, cut), ["a"])

    def test_cover_not_long_and_no_future_fill(self):
        fills = [[1, -8, 100], [2, 0, 100], [3, 2, 100], [4, 1, 100]]
        observed, up, down = m.wallet_flow(fills, np.arange(2, 6), np.full(4, 100.))
        np.testing.assert_equal(observed, [0, 1, 1, 1])
        np.testing.assert_equal(up, [0, 0, 1, 1])
        np.testing.assert_equal(down, [0, 0, 0, 0])
        self.assertFalse(m.wallet_flow(fills, np.array([DAY+6]), np.array([100.]))[0][0])

    def test_participant_alignment(self):
        fills = [[1, 5, 100], [2, 0, 100]]
        observed, _, down = m.wallet_flow(fills, np.array([3, 4]), np.array([.1, .5]), 1000)
        np.testing.assert_equal(observed, [1, 0])
        np.testing.assert_equal(down, [1, 0])

    def test_weekly_lag(self):
        history = [[1, 0, 80], [2*DAY, 10, 80], [4*DAY, 0, 80]]
        times = np.array([4*DAY])
        self.assertFalse(m.wallet_flow(history, times, np.array([80]))[0][0])
        self.assertTrue(m.wallet_flow(history, times, np.array([80]), span=7*DAY)[1][0])


class EvidenceTests(unittest.TestCase):
    def test_all_combinations(self):
        self.assertEqual(len(set(m.KEYS)), 31)
        self.assertIn("SOFLW", m.KEYS)

    def test_missing_never_vetoes(self):
        f = np.array([[1, 1, 1, 0, -1], [0, 0, 0, 0, 0], [1, 0, 1, 1, 0]])
        valid, high, every, reject = m.masks(f, "SOFLW")
        np.testing.assert_equal(valid, [0, 1, 1])
        np.testing.assert_equal(high, [0, 0, 1])
        np.testing.assert_equal(every, [0, 0, 0])
        np.testing.assert_equal(reject, [0, 1, 0])
        np.testing.assert_equal(m.masks(f, "partial")[1], [1, 0, 1])

    def test_matching_and_empty_control(self):
        valid = np.ones(4, bool)
        high = np.array([1, 0, 0, 0], bool)
        obs = dict(bucket=np.array([1, 1, 2, 3]), month=np.zeros(4, int), early=high,
                   known=valid, sold=valid, net=np.array([.1, -.1, .5, .8]))
        result = m.control(obs, valid, high)
        self.assertEqual(result["precision"], .5)
        self.assertEqual(result["mean"], 0.)
        self.assertIsNone(result["mean_low"])
        self.assertIsNone(m.control(obs, ~valid, ~valid)["precision"])

    def test_unknown_cannot_pass(self):
        base = dict(sold=200, **{k: 100 for k in m.prev.SETS})
        veto = dict(sold=200, precision=0, **{"keep_"+k: 94 for k in m.prev.SETS})
        status = m.verdict(base, {}, dict(sold=0), veto, dict(precision_low=None))
        self.assertEqual((status["priority"], status["veto"]), ("UNKNOWN", "UNKNOWN"))
        self.assertFalse(status["retention"])

    def test_bar_control_keeps_singletons(self):
        valid = np.ones(3, bool)
        obs = dict(bar_bucket=np.array([0, 1, 1]), month=np.zeros(3, int), early=valid, known=valid,
                   sold=valid, net=np.array([.1, -.1, .1]))
        q = m.same_bar(obs, valid, np.array([True, True, False]))
        self.assertEqual(q["alternatives"], 1)
        self.assertAlmostEqual(q["bar_mean"], .05)

    def test_intersection_and_unknown_outcome(self):
        yes = np.ones(3, bool)
        obs = dict(early=yes, known=yes, sold=np.array([1, 1, 0], bool), net=np.array([.2, .1, 0.]),
                   week=yes, r7=np.ones(3), hit=yes, growth=np.array([1.3, 1.6, 1.7]),
                   keys=np.array([1, 1, 2]), sid=np.array([1, 1, 2]))
        q, _ = m.summarize(obs, yes)
        self.assertEqual((q["unique"], q["unique60"], q["cycles"], q["pending"]), (2, 2, 1, 1))
        self.assertAlmostEqual(q["mean"], .15)


if __name__ == "__main__":
    unittest.main()
