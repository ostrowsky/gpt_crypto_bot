"""Causal scheduling, cash, strict grading and attribution for P6."""
import unittest
import numpy as np

import audit_swing_allocation as m


def candidate(symbol, start=0, end=3, arm=1, prob=.1, truth=None, limit=5):
    return start, 0, symbol, end, limit, arm, prob, truth


def market(symbols, values=(100., 110., 120., 130., 140.)):
    return {s: (0, np.asarray(values), np.asarray(values), None) for s in symbols}


class TimingTests(unittest.TestCase):
    def test_split_loses_price_floor(self):
        row = candidate("x", truth=(2, 125))
        v = m.ticket(row, market("x"), True)
        self.assertEqual((v[6], v[9], v[10]), (2, 3, False))
        self.assertEqual(m.ticket(row, market("x"), False)[6], 3)

    def test_both_sales_near_peak_is_stronger(self):
        prices = market("x", np.arange(12)+100)
        v = m.ticket(candidate("x", end=10, truth=(9, 105), limit=11), prices, True)
        self.assertEqual(v[6], 3)
        self.assertFalse(v[10])
        self.assertEqual(m.measure([v])["both"], 0)

    def test_same_open_priority_and_censoring(self):
        row = candidate("x", arm=3, truth=(2, 125))
        self.assertEqual(m.ticket(row, market("x"), True)[8], 0)
        cut = m.ticket(candidate("x", limit=3, truth=(2, 125)), market("x"), True)
        self.assertEqual(cut[6], -1)
        self.assertIsNone(m.measure([cut])["precision"])

    def test_shadow_unique_and_unfunded(self):
        prices = market("xy")
        rows = [m.ticket(candidate(s, truth=(2, 120)), prices, False) for s in "xy"]
        old = m.expose(rows[:1], rows, False)
        new = m.expose(rows[:1], rows+rows, True)
        self.assertEqual((old["full"], new["full"], new["extra"]), (1, 2, 1))

    def test_early_read_stops_at_decision(self):
        c = np.array([99., 99., 99., 100., 102., 105., 104., 90.])
        self.assertTrue(m.earlier(c, 3, 7))
        self.assertFalse(m.earlier(c, 3, 6))
        c[7] = 200.
        self.assertTrue(m.earlier(c, 3, 7))
        self.assertEqual(m.correction(True, c[3:7], 106, c[1:7]), "intact")
        self.assertEqual(m.correction(True, c[3:7], 105, c[1:7]), "armed")
        self.assertEqual(m.correction(True, c[3:8], 205, c[2:8]), "intact")
        self.assertEqual(m.correction(True, c[3:7], 106, np.full(6, 105)), "weak")

    def test_ranking_does_not_filter_or_move_entries(self):
        prices = market("abc")
        rows = [m.ticket(candidate(s, start=t, prob=p, arm=2), prices, False)
                for s, t, p in (("a", 0, .1), ("b", 0, .5), ("c", 1, .7))]
        orders, _ = m.plan(rows, prices, 0, 5, rank=True)
        self.assertEqual([v[0][2] for batch in orders for v in batch], list("bac"))

    def test_causal_activation_and_capacity(self):
        self.assertEqual(m.capacity(17, 3, 2), 21)
        self.assertEqual(m.capacity(39, 10, 5), 40)
        self.assertEqual(m.capacity(10, 0, 0), 10)
        prices = market("ab")
        rows = [m.ticket(candidate(s), prices, False) for s in "ab"]
        orders, _ = m.plan(rows, prices, 0, 5)
        self.assertEqual(len(m.book((orders, [1]*6), 0, True, 0.)[1]), 2)

    def test_mature_slot_only_after_close(self):
        prices = market("ab")
        for arm, n in ((1, 2), (2, 1)):
            rows = [m.ticket(candidate("a", arm=arm), prices, False),
                    m.ticket(candidate("b", start=1, arm=3), prices, False)]
            orders, _ = m.plan(rows, prices, 0, 5)
            self.assertEqual(len(m.book((orders, [1]*6), 0, True, 0.)[1]), n)

    def test_half_sales_release_one_whole_unit(self):
        prices = market("abc")
        for partial, expected in ((False, 2), (True, 3)):
            rows = [m.ticket(candidate("a"), prices, True)]
            rows.append(m.ticket(candidate("b"), prices, partial))
            rows.append(m.ticket(candidate("c", start=1, arm=3), prices, False))
            orders, _ = m.plan(rows, prices, 0, 5)
            q, fills = m.book((orders, [2]*6), 0, False, 0.)
            self.assertEqual(len(fills), expected)
            self.assertEqual(q["max_units"], 2)

    def test_split_cash_and_costs(self):
        prices = market("a")
        rows = [m.ticket(candidate("a"), prices, True)]
        q, _ = m.book(m.plan(rows, prices, 0, 5), 0, False, .01)
        self.assertAlmostEqual(q["net"], .025*(120*.99/101-1))
        self.assertAlmostEqual(q["fees"], 250/101*220*.01)
        self.assertEqual(q["splits"], 1)

    def test_interruption_only_loses_open_half(self):
        prices = market("a")
        rows = [m.ticket(candidate("a", limit=3), prices, True)]
        q, _ = m.book(m.plan(rows, prices, 0, 5), 0, False, 0., True)
        self.assertAlmostEqual(q["net"], .025*(.55-1))
        self.assertEqual(q["interrupted"], 1)

    def test_ordering_control_and_late_gate(self):
        def row(n):
            return dict(portfolio=dict(full=n, precision=n/200, known=200, dd=.1, net=.2, stress=.1, gap_loss=.1))
        data = {k: dict(arms=dict(P6=row(5), A=row(7)), btc=0.) for k in m.p6.WINDOWS}
        control = {k: dict(precision=.03) for k in data}
        self.assertEqual(m.screen(data, "A", "P6", control), dict(timing=True, economic=False))
        control["validation"]["precision"] = .04
        self.assertFalse(m.screen(data, "A", "P6", control)["timing"])
        self.assertEqual(len(m.CASH_KEYS), 16)
