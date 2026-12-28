import unittest
from unittest.mock import patch
from types import SimpleNamespace

import trend_menu as ui


class TrendMenuTests(unittest.TestCase):
    def test_all_tracks_and_late_data(self):
        rows = {f"A{i:02}USDT": dict(ready=True, cursor=200, price=110,
                active=[dict(t=10+i, buy=100, peak=112)]) for i in range(17)}
        rows["WAITUSDT"] = dict(ready=True, cursor=200, price=1, pending=dict(t=199,buy=1))
        rows["OLDUSDT"] = dict(rows["A00USDT"], cursor=199)
        a, menu = ui.view("positions",0,rows,"",[],200)
        b, _ = ui.view("positions",1,rows,"",[],200)
        self.assertIn("сопровождение · 17", a)
        self.assertIn("Новых сигналов покупки здесь нет", a)
        self.assertNotIn("🟢", a+b)
        self.assertIn("От пика", a)
        self.assertLess(a.index("A16USDT"),a.index("A15USDT"))
        self.assertEqual((a+b).count("USDT"),17)
        self.assertIn("positions:1",menu.to_json())
        self.assertNotIn("OLDUSDT",a+b)
        self.assertNotIn("WAITUSDT",a+b)
        self.assertIn("+10.00%",a)
        pending,_ = ui.view("pending",0,rows,"",[],200)
        self.assertIn("WAITUSDT",pending)
        self.assertNotIn("A16USDT",pending)

    def test_offline(self):
        with patch.object(ui.p6,"load",side_effect=ValueError()):
            states, message = ui.snapshot()
            self.assertTrue(message)
            self.assertEqual(states, {})

    def test_no_ranking(self):
        rows = ui.short_rows({"ZUSDT":SimpleNamespace(tf="1h",entry_price=4)},
                             {"AUSDT|15m":{"entry_price":2,"tf":"15m","score":999}})
        text,_ = ui.view("short",0,{},"",rows,200)
        self.assertLess(text.index("AUSDT"),text.index("ZUSDT"))
        self.assertNotIn("999",text)
        shadow,_ = ui.view("shadow",0,{},"",rows,200)
        self.assertNotIn("AUSDT",shadow)
