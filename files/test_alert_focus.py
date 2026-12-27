import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import alert_focus as a


class FocusTests(unittest.TestCase):
    buy = "🟢 *СИГНАЛ ПОКУПКИ* — test\n*BTCUSDT* `[15m]`\n⚙️ Стоп"
    sell = "🔴 *СИГНАЛ ПРОДАЖИ*\n*BTCUSDT* [15m]"

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.enterContext(patch.multiple(a, DB=Path(d.name)/"db", PIN=Path(d.name)/"pin"))
        self.enterContext(patch.object(a.config, "FOCUSED_ALERTS_ENABLED", True))

    def test_cross_process(self):
        text, ticket = a.route("bot", self.buy, 100)
        self.assertEqual(a.classify_message(text)["message_kind"], "watch")
        self.assertNotIn("Стоп", text)
        agent = "🟢 СИГНАЛ ПОКУПКИ — test\nBTCUSDT [1h]"
        self.assertIsNone(a.route("agent", agent, 14499)[0])
        self.assertIsNone(a.route("agent", "BTCUSDT [1h]\n💰 Выход: 1", 14499)[0])
        self.assertTrue(a.route("bot", self.sell, 14499)[0].startswith("🏁"))
        self.assertTrue(a.route("agent", agent, 14500)[1])

    def test_failure_retry(self):
        ticket = a.route("bot", self.buy, 100)[1]
        a.release(ticket)
        self.assertTrue(a.route("bot", "🔁 *ПОВТОРНЫЙ ВХОД #2*\nBTCUSDT [15m]", 101)[1])

    def test_preserve(self):
        for msg in ("P6 BTCUSDT [4h]", "WATCH ONLY BTCUSDT [15m]", "Меню"):
            self.assertEqual(a.route("bot", msg), (msg, None))
        self.assertTrue(a.route("bot", self.sell)[0])
        self.assertIsNone(a.route("agent", "WATCH ONLY - agent soft-block candidate")[0])
        with patch.object(a.config, "FOCUSED_ALERTS_ENABLED", False):
            self.assertEqual(a.route("bot", self.buy), (self.buy, None))

    def test_pin(self):
        self.assertTrue(a.allowed(1))
        a.PIN.write_text("-2")
        self.assertTrue(a.allowed(-2))
        self.assertFalse(a.allowed(1))
