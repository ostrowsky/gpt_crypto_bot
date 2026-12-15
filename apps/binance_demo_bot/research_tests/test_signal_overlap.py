import unittest
import numpy as np
import signal_overlap as s


class Audit(unittest.TestCase):
    def test_wait(self):
        b = np.column_stack([np.arange(100),np.ones(100),np.full(100,5000.)])
        b[[10,59],2] = 0
        b[60,1] = 1.01
        start,end,bp = s.wait_price(b,10)
        self.assertEqual((start,end),(11,60))
        self.assertAlmostEqual(bp,100)
        b[10:17,2] = 0
        self.assertIsNone(s.wait_price(b,10))
        self.assertIsNone(s.wait_price(np.delete(b,30,axis=0),20))

    def test_extended_slot(self):
        out = s.book([(0,0.,0.,49)]*10+[(48,10.,5.,96)],22)
        self.assertEqual(len(out),10)
        self.assertEqual(out[0][0],49)

    def test_confirmation(self):
        rows = [(10,'A','G','trend','15m'),(15,'B','C','trend','15m'),
                (3610,'A','C','impulse','15m'),(3620,'A','C','trend','1h')]
        self.assertEqual(list(s.confirm(rows)),[(3610,'A','GC','trend+impulse','15m')])
        self.assertFalse(list(s.confirm([rows[0],rows[3]])))

    def test_pause(self):
        rows = [(t,'A','G','trend','15m') for t in [0,1,14399,14400]]
        self.assertEqual(list(s.pause(rows)),[rows[0],rows[3]])

    def test_clock(self):
        self.assertEqual(s.entry(300),3)
        self.assertEqual(s.entry(299),2)

    def test_path(self):
        b = np.column_stack([np.arange(310),np.ones(310),np.full(310,5000.)])
        b[[24,36,60],1] = 1.01
        self.assertTrue(s.measure(b,12)[1])
        b[60,1] = 1
        self.assertFalse(s.measure(b,12)[1])
        b[60,2] = 0
        self.assertTrue(np.isnan(s.measure(b,12)[2]))
        b[0,2] -= 1
        self.assertFalse(s.measure(b,12)[0])

    def test_capacity(self):
        rows = [(0,0.,0.)]*11
        out = s.book(rows,22)
        self.assertEqual(len(out),10)
        self.assertAlmostEqual(sum(v[1] for v in out),-.22)
        # After losses only nine more whole tickets fit.
        self.assertEqual(len(s.book(rows+[(48,0.,0.)]*10,22)),19)
        self.assertIsNone(s.book([(0,np.nan,0.)],22))
