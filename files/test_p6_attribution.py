import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

import p6_shadow as s
import audit_p6_attribution as a


class TestObserver(unittest.TestCase):
    def test_market_compounds_and_skips_gap(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"bars.npz"
            step = a.x.STEP
            np.savez(p, A=[[0, 1], [step, 2], [2*step, 1]], B=[[0, 1], [2*step, 4]])
            with np.load(p) as bars:
                index, gaps = a.index(bars)
            self.assertAlmostEqual(index[2], 0.)
            self.assertEqual(gaps[2], 0)
            self.assertEqual(gaps[3], 1)

    def test_width_only(self):
        p = dict(o=np.ones(4)*100, c=np.array([100, 95, 96, 98]),
                 atr=np.ones(4), sd=np.ones(4)*.03)
        self.assertEqual(a.trail(p, 1, 4), 2)
        self.assertEqual(a.trail(p, 1, 6), 4)
        self.assertTrue((p["atr"] == 1).all())

    def test_first_observation_is_immutable(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            s.record(root, dict(clock=1, observed=16000, events=[]))
            s.record(root, dict(clock=1, observed=14401, events=[1]))
            result = json.loads((root/"snapshot-1.json").read_bytes())
            self.assertTrue(result["late"])
            self.assertEqual(result["events"], [])

    def test_live_feed_refreshes_previous_close_and_masks_forming_bar(self):
        step = a.x.STEP
        def request(url):
            if url == "exchangeInfo":
                return dict(symbols=[dict(symbol="BTCUSDT", status="TRADING", isSpotTradingAllowed=True)])
            k = 3 if "limit=2&" in url else 2
            return [[i*step, 1, 2, 1, 2, 5] for i in (k-1, k)]
        with TemporaryDirectory() as tmp, patch.object(s.feed, "ROOT", Path(tmp)), patch.object(
                s.feed, "request", request), patch.object(s.t, "sample", return_value=dict(symbols=["BTCUSDT"])):
            s.feed.collect(2)
            folder, _, missing = s.feed.collect(3)
            self.assertFalse(missing)
            bars = np.load(folder/"BTCUSDT.npy")
            self.assertEqual(len(bars), 3)
            self.assertTrue(np.isnan(bars[-1, 2:]).all())
            self.assertEqual(bars[-2, 4], 2)
