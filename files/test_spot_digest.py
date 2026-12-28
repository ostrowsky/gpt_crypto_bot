import unittest
import json
import tempfile
from datetime import datetime
from pathlib import Path

from spot_digest import forward, short, TZ, net
from spot_universe import select


class SpotTests(unittest.TestCase):
    def test_nonstandard_symbols(self):
        from telegram_delivery_audit import classify_message
        for pair in ("USDTUSD", "牛来USDT", "币安人生USDT", "1USDT"):
            self.assertEqual(classify_message(f"*{pair}* [15m]")["sym"], pair)

    def test_daily_text_no_invented_history(self):
        import learning_progress_report as report
        import spot_digest
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root/"watchlist.json").write_text('["BTCUSDT"]')
        (root/"bot_events.jsonl").write_text("")
        payload = dict(latest_day="2026-12-27", latest={}, training_results={},
                       exit_failure_learning={}, automatic_learning_loop={},
                       shadow_tail_selector={}, shadow_entry_admission={},
                       blocker_reward={}, portfolio_replacement={},
                       spot_daily=spot_digest.build(root,"2026-12-27"))
        text = report.render_text(payload)
        self.assertIn("Нет живых срезов", text)
        self.assertIn("Spot 1", text)
        self.assertIn("0/90", text)
        self.assertNotIn("100.0%", text)
        self.assertLess(len(text),3500)

    def test_rate_limit_isolates_p6(self):
        import strategy
        from unittest.mock import patch
        with patch.object(strategy, "_next_request", {}):
            for _ in range(1084):
                wait = strategy._reserve_request("15m", 1000, 12, 1.)
            self.assertGreater(wait, 90)
            self.assertEqual(strategy._reserve_request("4h", 1000, 12, 1.), 0)
            self.assertAlmostEqual(strategy._reserve_request("4h", 1000, 12, 1.), .2)

    def test_markets(self):
        def row(b, q, status="TRADING", spot=True):
            return dict(baseAsset=b, quoteAsset=q, symbol=b+q, status=status, isSpotTradingAllowed=spot)
        info = {"symbols": [row("BTC","EUR"), row("BTC","USDT"), row("USDT","USD"),
                            row("牛来","USDT"), row("X","USDT","BREAK"), row("Y","USDT",spot=False)]}
        self.assertEqual(select(info, ["BTCUSDT"]), ["BTCUSDT","USDTUSD","牛来USDT"])

    def test_repeated_exit_and_fresh_entry(self):
        base = dict(ts="2026-12-27T22:00:00Z", sym="UNIUSDT", tf="1h")
        entry = dict(base, event="entry", price=10)
        exit_row = dict(base, event="exit", entry_price=10, exit_price=11)
        d = short([entry,exit_row,exit_row,entry], datetime(2026,12,28,tzinfo=TZ))
        self.assertEqual(d["repeat_keys"], 1)
        self.assertEqual(d["windows"]["1"]["entries"], 2)
        self.assertEqual(d["windows"]["1"]["n"], 1)
        self.assertAlmostEqual(d["windows"]["1"]["avg"], net(10,11))

    def test_closed_cycle_control_and_gap(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        first = 124800
        for i in range(40):
            px = 99+i if i <= 31 else 105
            events = []
            if i == 3:
                events.append(dict(kind="start", t=first+i, price=px))
            if i == 31:
                events.append(dict(kind="end", t=first+i, entry=first+3, price=px))
            frame = {"AUSDT":[px, px if i else 110, .02, events],
                     "BUSDT":[100,100,.02,[]]}
            (folder/f"{first+i}.json").write_text(json.dumps(frame))
        end = datetime(2026,12,28,tzinfo=TZ)
        d = forward(folder,end)["30"]
        self.assertEqual((d["scored"],d["early"],d["cycles"]),(1,1,1))
        self.assertAlmostEqual(d["excess"]["avg"],net(102,130)-net(100,100))
        (folder/f"{first+12}.json").unlink()
        self.assertEqual(forward(folder,end)["30"]["scored"],0)
