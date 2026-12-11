"""Cash and inventory accounting for the offline EXP-01 single-slot replay."""
from decimal import Decimal


def _valid(amount, *, zero=False):
    return isinstance(amount, Decimal) and amount.is_finite() and (amount >= 0 if zero else amount > 0)


class ReplayAccount:
    def __init__(self):
        self.free = Decimal("100")
        self.reserved = Decimal(0)
        self.quantity = Decimal(0)
        self.fees = Decimal(0)
        self.symbol = None
        self.high_water = self.free
        self.stopped = False

    def reserve(self, symbol, debit):
        if self.stopped or self.symbol is not None or not symbol:
            raise ValueError("Entry blocked")
        if not _valid(debit) or debit > min(self.free, Decimal(30)):
            raise ValueError("Invalid entry debit")
        self.free -= debit
        self.reserved = debit
        self.symbol = symbol

    def buy(self, quantity, price, fee):
        if not all((_valid(quantity), _valid(price), _valid(fee, zero=True))):
            raise ValueError("Invalid fill")
        debit = quantity * price + fee
        if not self.symbol or debit > self.reserved:
            raise ValueError("Fill exceeds reservation")
        self.reserved -= debit
        self.quantity += quantity
        self.fees += fee
        self.mark(price)

    def cancel_remainder(self):
        self.free += self.reserved
        self.reserved = Decimal(0)
        if not self.quantity:
            self.symbol = None

    def sell(self, quantity, price, fee):
        if not all((_valid(quantity), _valid(price), _valid(fee, zero=True))):
            raise ValueError("Invalid fill")
        proceeds = quantity * price - fee
        if quantity > self.quantity or proceeds < 0 or self.reserved:
            raise ValueError("Invalid exit")
        self.quantity -= quantity
        self.free += proceeds
        self.fees += fee
        if not self.quantity:
            self.symbol = None
        self.mark(price)

    def mark(self, price):
        if not _valid(price):
            raise ValueError("Invalid mark")
        equity = self.free + self.reserved + self.quantity * price
        self.high_water = max(self.high_water, equity)
        if equity <= 99 or self.high_water - equity >= 1:
            self.stopped = True
        return equity
