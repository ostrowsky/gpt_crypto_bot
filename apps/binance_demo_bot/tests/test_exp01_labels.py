import unittest

from binance_demo_bot.exp01_labels import window_outcome


class WindowOutcomeTests(unittest.TestCase):
    # Rows contain UTC opening milliseconds, open, high, low and close.
    bars = [(300000, 100, 102, 98, 101), (600000, 101, 104, 100, 103)]

    def test_entry_after_availability_and_cost_once(self):
        result = window_outcome(self.bars, available_ms=299999, horizon_minutes=10,
                                cost_bps=22, target=.01, stop=.01)
        self.assertAlmostEqual(result["gross_bps"], 300)
        self.assertAlmostEqual(result["net_bps"], 278)
        self.assertAlmostEqual(result["mfe_bps"], 400)
        self.assertAlmostEqual(result["mae_bps"], -200)
        self.assertEqual(result["barrier_orders"], ("STOP", "TARGET"))
        self.assertEqual(result["mature_ms"], 900000)

    def test_gap_and_immature_tail(self):
        for bars in [self.bars[:1], [self.bars[0], (900000, 101, 103, 100, 102)]]:
            self.assertEqual(window_outcome(bars, available_ms=299999, horizon_minutes=10,
                                            cost_bps=22, target=.01, stop=.01)["state"], "UNKNOWN")

    def test_equal_timestamp_is_not_available_entry(self):
        result = window_outcome(self.bars, available_ms=300000, horizon_minutes=5,
                                cost_bps=22, target=.01, stop=.01)
        self.assertEqual(result["entry_ms"], 600000)

    def test_missing_first_eligible_bar_does_not_shift_trade(self):
        result = window_outcome(self.bars[1:], available_ms=299999, horizon_minutes=5,
                                cost_bps=22, target=.01, stop=.01)
        self.assertEqual(result["state"], "UNKNOWN")
