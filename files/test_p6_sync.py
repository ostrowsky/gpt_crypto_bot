import unittest
import numpy as np
import pandas as pd
import audit_p6_sync as m


class SyncTests(unittest.TestCase):
    def test_partial_summary_rejected(self):
        raw = pd.DataFrame([(1, mode, i) for mode in ("solo", "group") for i in range(10)],
                           columns=["t", "mode", "sid"])
        events = pd.DataFrame([(1, mode, i, 10) for mode in ("solo", "group") for i in range(5)],
                              columns=["t", "mode", "name", "size"])
        m.validate(raw, events)
        with self.assertRaises(AssertionError):
            m.validate(raw, events.iloc[:-1])

    def test_common_and_identity(self):
        z = np.array([[0, 1, 1.3, .9, 1.2], [1, 1.2, 1.4, .8, 1.]])
        market = np.log(z[:, 4]/z[:, 1])
        self.assertIs(m.shuffle(z, market, None, 0, 1), z)
        x = m.shuffle(z, market, -np.ones(2), 1, 0)
        np.testing.assert_allclose(x, m.shuffle(z, market, -np.ones(2), 1, 2))
        self.assertEqual(x[1, 1], x[0, 4])
        np.testing.assert_allclose(x[:, 4]/x[:, 1], np.exp(-market)/np.cosh(market))
        self.assertTrue((x[:, 2] >= x[:, [1, 4]].max(axis=1)).all())
        self.assertTrue((x[:, 3] <= x[:, [1, 4]].min(axis=1)).all())

    def test_ranks_and_ties(self):
        g = pd.DataFrame(dict(lead=[-2, -1, -1, 0], price=[0, -2, -1, -3]))
        scores = m.scores(g)
        for key, target in [('first', [.5, .25, .25, 0]), ('random', [.25]*4),
                            ('last', [0, .25, .25, .5]), ('price', [0, .5, 0, .5])]:
            np.testing.assert_allclose(m.weights(scores[key].to_numpy()), target)

    def test_onset_no_future(self):
        c = np.ones(60)
        c[50:53] = [.8, 1.2, 2]
        self.assertEqual(m.onset(c, 52), -1)
        self.assertEqual(m.onset(c, 51), 0)

    def test_strict_minority_next_open(self):
        def item(c):
            return (0, 0, np.ones(len(c)), c), 0
        self.assertEqual(m.clock([item([2, 1, 2]), item([1, 1, 2])]), 2)
        self.assertIsNone(m.clock([item([2, 1]), item([1, 1])]))

    def test_book_no_duplicates_and_costs(self):
        from types import SimpleNamespace
        t = m.END-2
        p = SimpleNamespace(sid=0, sale=t+1, hit=1)
        result = m.portfolio({t: [p, p]}, np.ones((m.END-m.a.START//4, 1)))
        self.assertEqual(result[:2], (1, 1))
        self.assertAlmostEqual(result[2], .95+.05*m.b.FEE)
