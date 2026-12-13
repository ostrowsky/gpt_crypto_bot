import unittest
import numpy as np
import exp02_h05_h10 as m


def candles():
    return np.tile([1.,1.,1.,1.,5000.,5000.,1.],(910,1))


class Management(unittest.TestCase):
    def test_isolation(self):
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root/"old"
            old.mkdir()
            with patch.object(m,"ROOT",root), patch.object(m.prev,"ROOT",old):
                m.write("fits.csv","test",[[1]])
                self.assertFalse((old/"fits.csv").exists())
                self.assertTrue((root/"fits.csv").exists())

    def test_ramp_notice(self):
        halt = 1656907200//300
        self.assertFalse(m.blocked("RAMPUSDT",halt-578))
        self.assertTrue(m.blocked("RAMPUSDT",halt-577))
        self.assertFalse(m.blocked("RAMPUSDT",halt-8*288))
        self.assertFalse(m.blocked("BTCUSDT",halt-577))

    def test_P0(self):
        a = candles()
        self.assertEqual(m.ex.trade(a,"C"),m.ex.trade(a,"C",stake=30.,trail=.08))

    def test_H05(self):
        a = candles()
        events = {}
        r = m.ex.trade(a,"C",switch_at=36,events=events)
        self.assertEqual(r["fills"][-1][0],36)
        self.assertEqual(m.reentry(36,r,events),38)
        a[36,4:6] = 100.
        r = m.ex.trade(a,"C",switch_at=36,events={})
        self.assertIsNone(m.reentry(36,r,events))
        a[2,2] = .8
        events = {}
        m.ex.trade(a,"C",switch_at=36,events=events)
        self.assertFalse(events.get("changed"))
        checked = []
        m.ex.trade(a,"C",switch_at=lambda t: checked.append(t))
        self.assertNotIn(36,checked)
        self.assertIn(2,checked)

    def test_H06(self):
        self.assertEqual([m.stop(v) for v in [0.,.2,np.nan]],[.04,.12,.08])
        a = candles()
        a[3,2] = .94
        self.assertEqual(m.ex.trade(a,"C",trail=.05)["fills"][-1][0],4)

    def test_H07(self):
        a = candles()
        a[576:,1:4] = 1.2
        self.assertEqual(m.ex.trade(a,"C",extend=True)["fills"][-1][0],576)
        a[575,3] = 1.11
        self.assertEqual(m.ex.trade(a,"C",extend=True)["fills"][-1][0],864)
        a[580,2] = .8
        self.assertEqual(m.ex.trade(a,"C",extend=True)["fills"][-1][0],581)

    def test_H08(self):
        self.assertEqual([m.amount(v,.005,.01) for v in [.004,.005,.01,np.nan]],[15,30,45,30])
        self.assertEqual(m.ex.trade(candles(),"C",stake=45)["bought"],45.)

    def test_H09(self):
        self.assertEqual([m.amount(p,.05,.1) for p in [.03,.09,.12]],[15,30,45])

    def test_H10(self):
        self.assertFalse(m.mature(1,25))
        self.assertTrue(m.mature(1,26))
        a = np.arange(100,dtype=float).reshape(50,2)
        y = np.tile([2.,-1.],25)
        r = m.expected(a,y,a[:2])
        np.testing.assert_allclose(r[:,3],r[:,0]*r[:,1]-(1-r[:,0])*r[:,2])
        np.testing.assert_allclose(r[0],m.expected(a,y,np.vstack((a[0],[1e6,1e6])))[0])
