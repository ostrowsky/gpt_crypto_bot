import unittest
import numpy as np
import pandas as pd
import audit_p6_exitprobe as m


class ProbeTests(unittest.TestCase):
    def test_flow_inversion_and_future(self):
        bars = np.ones((7, 5))
        bars[:, 0] = np.arange(7)
        spot = np.ones((7, 4))
        spot[:, 0] = bars[:, 0]*m.cr.STEP
        spot[:, 3] = .7
        sim = bars.copy()
        sim[:6, 4] = .8
        spot[-1, 3] = np.nan
        self.assertAlmostEqual(m.fraction(spot, bars, sim, 6), .3)
        self.assertAlmostEqual(m.fraction(spot, bars, bars, 6), .7)
        spot[0, 3] = 2
        self.assertTrue(np.isnan(m.fraction(spot, bars, sim, 6)))

    def test_exclude_self_and_open(self):
        c = np.arange(1., 12.)
        paths = {0: (0, c[::-1]), 1: (0, c)}
        x = m.observed(c, 1, 9, 1)
        c[9:] = 0
        np.testing.assert_equal(m.observed(c, 1, 9, 1), x)
        np.testing.assert_allclose(m.peer_stats(paths, 0, 9), [1, np.log(3)])

    def test_purge_at_boundary_and_fallback(self):
        jan = int(np.datetime64("2022", "h").astype(int))//4
        d = pd.DataFrame(dict(t=np.arange(22), sale=[jan-10]*20+[jan-6, jan],
                              net=0., later=[.2]*20+[10., 100.], x=1.))
        self.assertAlmostEqual(m.predict(d, ["x"])[-1], .2)
        d.loc[0, "t"] = 1
        self.assertTrue(np.isnan(m.predict(d, ["x"])[-1]))

    def test_tied_rank_mass(self):
        d = pd.DataFrame(dict(t=[1]*10+[2]*11, lead=0, price=0, corrScore=np.arange(21)))
        for key, w in m.weights(d):
            np.testing.assert_allclose(w.groupby(d.t).sum(), 1)
            if key == "C":
                self.assertEqual(w[9], .5)
