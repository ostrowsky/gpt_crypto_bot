import unittest
from decimal import Decimal
from binance_demo_bot.exp01_account import ReplayAccount


class ReplayAccountTests(unittest.TestCase):
    def test_partial_purchase_preserves_cash_and_blocks_second_position(self):
        a = ReplayAccount()
        a.reserve("A", Decimal("30"))
        a.buy(Decimal("1"), Decimal("10"), Decimal(".01"))
        self.assertEqual(a.free, Decimal("70"))
        self.assertEqual(a.reserved, Decimal("19.99"))
        with self.assertRaises(ValueError):
            a.reserve("B", Decimal("30"))
        a.cancel_remainder()
        self.assertEqual(a.mark(Decimal("10")), Decimal("99.99"))
        a.sell(Decimal(".4"), Decimal("11"), Decimal(".01"))
        self.assertEqual(a.quantity, Decimal(".6"))
        a.sell(Decimal(".6"), Decimal("11"), Decimal(".01"))
        self.assertEqual(a.free, Decimal("100.97"))
        self.assertEqual(a.fees, Decimal(".03"))

    def test_stop_persists_after_recovery_and_keeps_exit_available(self):
        a = ReplayAccount()
        a.reserve("A", Decimal("30"))
        a.buy(Decimal("1"), Decimal("30"), Decimal("0"))
        a.mark(Decimal("29"))
        self.assertTrue(a.stopped)
        a.sell(Decimal("1"), Decimal("31"), Decimal("0"))
        with self.assertRaises(ValueError):
            a.reserve("A", Decimal("30"))

    def test_invalid_fill_leaves_state_intact(self):
        a = ReplayAccount()
        a.reserve("A", Decimal("30"))
        for price in [Decimal("31"), Decimal("NaN"), Decimal("-1")]:
            with self.assertRaises(ValueError):
                a.buy(Decimal("1"), price, Decimal("0"))
        self.assertEqual((a.free, a.reserved, a.quantity), (70, 30, 0))
