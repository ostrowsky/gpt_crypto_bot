import unittest
import numpy as np
import pandas as pd
import audit_p6_faudit as a


class FrozenAuditTests(unittest.TestCase):
    def test_permission(self):
        c = np.ones(a.s.END)
        t = np.array([200])
        self.assertFalse(a.permission(c, c, t)[0])
        c[200] = 99
        self.assertFalse(a.permission(c, c, t)[0])
        c[199] = 2
        self.assertTrue(a.permission(c, c, t)[0])
        c[199] = np.nan
        self.assertTrue(a.permission(c, c, t)[0])

    def test_rank_sign_and_uniform(self):
        g = pd.DataFrame(dict(lead=[-2, -1, 0], price=[-3, -2, 0], corrScore=[3, 2, 1]))
        for name in ("first", "price", "joint", "C"):
            self.assertEqual(a.scores(g, name).idxmax(), 0)
        self.assertEqual(a.scores(g, "P6A").nunique(), 1)

    def test_year_effect(self):
        year = pd.Series([1, 1, 2, 2, 2, 2])
        m = pd.Series([True, False, False, True, True, True])
        y = year*100+m*2
        self.assertAlmostEqual(a.within(y, m, year), 2)
        z = a.rotate_by_year(m.to_numpy(), year.to_numpy(), np.random.default_rng(42))
        for k in (1, 2):
            self.assertEqual(z[year == k].sum(), m[year == k].sum())
