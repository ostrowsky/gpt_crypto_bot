"""Regression tests for the offline P6 capacity study."""
import unittest
import numpy as np
import audit_swing_adaptive as m


def ticket(sym, t=0, x=2, end=4, rank=1):
    return t, rank, sym, x, x, end, 0, 0


def market(rows):
    return {v[2]: (0, np.full(5, 10.), np.full(5, 9.), None) for v in rows}


class PortfolioTests(unittest.TestCase):
    def test_slot_bounds(self):
        self.assertEqual([m.slots(n) for n in (0, 10, 11, 40, 159, 170)], [10, 10, 11, 20, 40, 40])

    def test_unique_demand_and_expiry(self):
        rows = [ticket(str(i)) for i in range(10)]+[ticket("1", x=3), ticket("new", t=1, x=3)]
        plan = m.schedule(rows, market(rows), 0, 4)
        self.assertEqual(plan[1], [10, 11, 10, 10, 10])
        q, fills = m.book(plan, 0, "adaptive", 0)
        self.assertEqual(q["blocked"], dict(duplicate=1, cash=1))
        self.assertEqual(len(fills), 10)
        case = m.admission(rows, {"adaptive": fills}, [1, 1, "new"])
        self.assertEqual(case["modes"]["adaptive"], dict(limit=11, occupied=10, reason="cash"))

    def test_reserve_sizes_for_future_slots_without_early_expansion(self):
        rows = [ticket(str(i), x=3) for i in range(10)]+[ticket("next", t=1, x=3)]
        plan = m.schedule(rows, market(rows), 0, 4)
        q, fills = m.book(plan, 0, "reserve", .0015)
        self.assertEqual(fills, rows)
        self.assertEqual(q["peak_slots"], 11)
        self.assertEqual(q["clipped"], 0)
        self.assertEqual(len(m.book(plan, 0, "adaptive", .0015)[1]), 10)

    def test_contraction_keeps_existing_positions(self):
        rows = [ticket(str(i), x=1 if i < 5 else 3) for i in range(40)]
        rows += [ticket("last", t=1, x=3)]
        plan = m.schedule(rows, market(rows), 0, 4)
        q, fills = m.book(plan, 0, "adaptive", 0)
        self.assertEqual((plan[1][0], plan[1][1]), (20, 19))
        self.assertEqual(q["peak_slots"], 20)
        self.assertEqual(fills[:20], rows[:20])
        self.assertEqual(fills[-1], rows[-1])
        self.assertEqual(q["net"], 0)

    def test_no_forced_sale_above_shrunken_cap(self):
        rows = [ticket(str(i), x=3 if i < 20 else 1) for i in range(40)]
        plan = m.schedule(rows, market(rows), 0, 4)
        q, fills = m.book(plan, 0, "adaptive", 0)
        self.assertEqual(plan[1][1], 15)
        self.assertEqual(q["mean_slots"], 15)
        self.assertEqual(len(fills), 20)

    def test_sale_before_buy_and_costs(self):
        rows = [ticket("x", x=1), ticket("x", t=1)]
        q, fills = m.book(m.schedule(rows, market(rows), 0, 4), 0, "fixed10", .01)
        self.assertEqual(fills, rows)
        self.assertAlmostEqual(q["net"], (1-.1*.02/1.01)**2-1)
        self.assertAlmostEqual(q["fees"], -10000*q["net"])
        self.assertAlmostEqual(q["dd"], -q["net"])

    def test_interruption_vs_boundary(self):
        rows = [ticket("x", x=2, end=2), ticket("y", x=4)]
        plan = m.schedule(rows, market(rows), 0, 4)
        q, _ = m.book(plan, 0, "fixed10", 0, True)
        self.assertEqual(q["interrupted"], 1)
        self.assertAlmostEqual(q["net"], -.11)
        self.assertAlmostEqual(m.book(plan, 0, "fixed10", 0)[0]["net"], -.02)

    def test_future_stops_cannot_change_earlier_fills(self):
        def buys(x):
            rows = [ticket(str(i), x=x) for i in range(16)]
            return [v[:3] for v in m.book(m.schedule(rows, market(rows), 0, 4), 0, "adaptive", .0015)[1]]
        self.assertEqual(buys(1), buys(3))


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.p = {k: np.full(100, v) for k, v in (("sd", .01), ("c", 100.), ("l", 99.),
                                                  ("o", 100.), ("atr", 2.))}

    def test_first_pullback(self):
        self.p["l"][50:56] = 100
        self.p["c"][50:56] = [102, 103, 104, 105, 104, 103]
        self.assertTrue(m.first_pullback(self.p, 50, 56))
        self.p["c"][52] = 101
        self.assertFalse(m.first_pullback(self.p, 50, 56))

    def test_maturity_and_trailing_at_next_open(self):
        self.p["c"][50:54] = [109, 107, 112, 110]
        self.assertEqual(m.protections(self.p, 50, 55), (52, 54))
        self.p["c"][49] = 98.
        self.assertEqual(m.protections(self.p, 50, 55), (55, 54))

    def test_risk_label_bounds(self):
        self.p["c"][61] = 180
        self.assertIsNone(m.excursions(self.p, 50, 83))
        np.testing.assert_allclose(m.excursions(self.p, 50, 60), [6, 0])
        x = np.ones((4, 2))
        np.testing.assert_allclose(m.estimate(m.ridge(x, x), x), x)

    def test_veto_and_first_stop(self):
        paths = [[t, 0, 0] for t in (5, 8, 7, 4)]
        event = (1, 1, "z", 9, True, False, .1, False, paths)
        def sale(key):
            return m.tickets([event], key)[0][4]
        self.assertEqual([sale(k) for k in ("", "A", "C", "AC", "AB", "ABD")], [5, 8, 5, 5, 7, 4])
        self.assertFalse(m.tickets([event], "ABCDE"))

    def test_filtered_priority(self):
        paths = [[3, 0, 0]]*4
        events = [(1, i, str(i), 9, False, False, i*.1, True, paths) for i in (1, 2)]
        self.assertEqual(m.tickets(events, "E")[0][2], "2")
        self.assertEqual(m.tickets(events, "A")[0][2], "1")
        self.assertEqual(len(set(m.r.KEYS)), 32)

    def test_exit_change_and_composition_are_separate(self):
        old = ticket("x")[:6]+(3, 1)
        new = ticket("x")[:6]+(1, 1)
        added = ticket("y")[:6]+(3, 1)
        result = m.attribute([old], [added], {(0, "x"): new})
        self.assertEqual((result["exit_delta"], result["composition_delta"]), (-1, 1))
        self.assertEqual(result["original"], result["actual"])

    def test_both_late_periods_required(self):
        def arm(n):
            return dict(signals=dict(full=n, known=200, precision=n/200), random=dict(precision=.03))
        data = {n: dict(arms=dict(P6=arm(5), E=arm(7))) for n in m.p6.WINDOWS}
        self.assertTrue(m.advance(data, "E", "P6"))
        data["test"]["arms"]["E"] = arm(6)
        self.assertFalse(m.advance(data, "E", "P6"))
        data["test"]["arms"]["E"] = arm(4)
        self.assertFalse(m.advance(data, "E", "P6"))
