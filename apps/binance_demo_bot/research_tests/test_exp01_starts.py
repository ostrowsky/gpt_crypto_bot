import unittest
import numpy as np
from exp01_starts import windows, select, audit


class StartTests(unittest.TestCase):
    def test_nonoverlap(self):
        periods = list(windows(2597*96))
        self.assertEqual(len(periods),185)
        self.assertEqual(periods[0].stop,periods[1].start)
        self.assertEqual(2597*96-periods[-1].stop,672)

    def test_freeze_last_day_without_mutation(self):
        a = np.arange(14*96)
        b = select(a,slice(0,len(a)))
        self.assertTrue((b[-96:]==-1).all())
        self.assertEqual(a[-1],1343)
        self.assertEqual(b[-97],1247)

    def test_wrong_equity(self):
        with self.assertRaises(ValueError):
            audit(dict(trades=[[1,1,2,10,11,1,0,102]],net=2,unknown=None))
