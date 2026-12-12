import unittest
import numpy as np
from exp01_h04 import panel


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.bars = np.full((900, 6), 100.)
        self.bars[:, 0] = np.arange(900)*300000
        self.bars[:, 5] = 1

    def test_features_frozen(self):
        first = panel(self.bars)
        self.bars[288:, 1:5] = 125
        self.bars[289, 4] = 150
        changed = panel(self.bars)
        self.assertEqual(first[0, 0], 96)
        np.testing.assert_equal(first[0, :9], changed[0, :9])
        self.assertAlmostEqual(changed[0, 9], 2000)

    def test_delisting_and_gap(self):
        last = panel(self.bars[:288])
        self.assertEqual(len(last), 1)
        self.assertTrue(np.isnan(last[0, 9:]).all())
        gap = panel(np.delete(self.bars, 290, axis=0))
        self.assertEqual(gap[0, 9], 0)
        self.assertTrue(np.isnan(gap[0, 10:]).all())
        self.assertFalse(np.any((gap[:, 0] > 96) & (gap[:, 0] < 193)))
