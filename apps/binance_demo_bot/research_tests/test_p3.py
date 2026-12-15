import unittest
import numpy as np
import p3


class Pilot(unittest.TestCase):
    def test_latency(self):
        self.assertEqual(p3.latency([-60,-60],195.5,300),436)
        self.assertEqual(p3.latency([-260],195,300),300)

    def test_asof(self):
        v = p3.mark(([100, 200], [10., 20.]), np.array([100, 200, 2200, 2201]))
        np.testing.assert_equal(v, [np.nan, 10., 20., np.nan])

    def test_trigger(self):
        t = np.arange(1000, 66000, 1000)
        a = (t-1, 100*1.001**np.arange(len(t)))
        b = (t-1, np.ones(len(t)))
        np.testing.assert_equal(p3.events(a,b,t)[0], [2000,63000])
        self.assertEqual(len(p3.events(a,a,t)[0]), 0)

    def test_execution(self):
        q = ([1, 100, 1100], [98., 99., 101.], [99., 100., 102.])
        np.testing.assert_allclose(p3.book(q,np.array([90,2000]),1),[100., np.nan])

    def test_gate(self):
        x = [dict(n=30, events=35, gross=14., days=3)]*12
        self.assertEqual(p3.gate(x), 'STOP')
        for change in [dict(days=2),dict(gross=15),dict(n=29),dict(events=40)]:
            self.assertEqual(p3.gate(x[:-1]+[dict(x[0],**change)]),'INCONCLUSIVE')
        self.assertEqual(p3.gate(x[:-1]),'INCONCLUSIVE')

    def test_bad_data(self):
        with self.assertRaises(ValueError):
            p3.clean([2],[-1],0)
        with self.assertRaises(ValueError):
            p3.clean([86400000],[1],0)
