import unittest
import numpy as np
import audit_p6_cmlead as m


class Lead(unittest.TestCase):
    def test_month_control(self):
        from unittest.mock import patch
        rows = [[0, seed, 202001, t, rule, a, a*.01] for seed in range(21)
                for t in (1, 2) for rule in ("wait1", "wait2", "wait3", "waitMix",
                                           "confirm1", "confirm2", "confirm3", "joint")
                for a in [float(t == 1 or rule.startswith("wait"))]]
        data = m.pd.DataFrame(rows, columns="part seed month t rule active net".split())
        with patch("builtins.print") as log:
            m.delayed_diagnostic(data)
        log.assert_any_call("monthly delayed", "confirm2", 0., 0)

    def test_strict_funding(self):
        a = np.array([[1, .1], [2, .2]])
        np.testing.assert_allclose(m.funding(a, np.array([1, 2, 3, 3*m.STEP+3])),
                                   [np.nan, .1, .2, np.nan])

    def test_missing_heat(self):
        z = np.ones((3, 9))
        z[-1, 6] = np.nan
        z[-1, 3:5] = -1
        w = m.select(np.arange(3.), np.ones((3, 2)), z)
        np.testing.assert_equal(w["heat"], w["C1"])
        np.testing.assert_equal(w["mix"], w["C1"])
        for v in w.values():
            self.assertAlmostEqual(v.sum(), 1)

    def test_ablation(self):
        z = np.ones((3, 9))
        z[0, 3] = -1
        w = m.select(np.ones(3), np.ones((3, 2)), z)
        np.testing.assert_equal(w["M"], [0, .5, .5])
        np.testing.assert_allclose(w["noOI"], np.ones(3)/3)

    def test_delay(self):
        n = 500
        price = np.linspace(100, 120, n)
        bars = np.column_stack([np.arange(n), price, price+1, price-1, price+.01])
        a = m.delayed(bars, np.array([400]), np.array([403]))[0]
        self.assertAlmostEqual(a[0, 0], price[403]/price[401]*m.s.b.FEE-1)
        self.assertAlmostEqual(a[1, 5], price[402]/price[400]-1)
        self.assertEqual(a[0, 4], 1)
        np.testing.assert_equal(a[2], np.zeros(6))
