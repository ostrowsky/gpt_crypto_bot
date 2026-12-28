import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import monitor as m


class RestartTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(tmp) / "positions.json"
        self.enterContext(patch.object(m.config, "POSITIONS_FILE", str(self.path), create=True))
        self.enterContext(patch.object(m, "_trim_restored_positions", lambda p: (p, [])))
        self.enterContext(patch.object(m, "_needs_ranker_metadata_backfill", return_value=False))
        self.enterContext(patch.object(m, "_maybe_backfill_position_metadata", return_value=False))
        self.positions = {s: m.OpenPosition(s, "1h", 10, 0, 1000, 10, 1, 20, 50, 2)
                          for s in ("UNIUSDT", "BCHUSDT", "ZILUSDT")}
        m._write_snapshot(str(self.path), self.positions)

    def test_interrupt_before_labels(self):
        sent = []
        for sym in ("UNIUSDT", "BCHUSDT"):
            pos = self.positions[sym]
            for _ in range(2):
                if m._commit_exit(self.positions, pos):
                    sent.append(sym)
            self.positions = m.load_positions()
            self.assertNotIn(sym, self.positions)
        self.assertEqual(sent, ["UNIUSDT", "BCHUSDT"])
        self.assertEqual(list(m.load_positions()), ["ZILUSDT"])

    def test_failure_and_reentry(self):
        pos = self.positions["UNIUSDT"]
        with patch.object(m, "_os_pers") as os_mock, self.assertLogs(level="ERROR"):
            os_mock.replace.side_effect = PermissionError()
            self.assertFalse(m._commit_exit(self.positions, pos))
        self.assertIs(self.positions[pos.symbol], pos)
        restored = m.load_positions()
        self.assertFalse(m._commit_exit(restored, pos))
        self.assertTrue(m._commit_exit(restored, restored[pos.symbol]))


class MenuTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_snapshot_after_two_closures(self):
        import atexit
        import sys
        from contextlib import chdir
        # The Telegram module takes a cwd-relative process lock on import.
        loaded = "bot" in sys.modules
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            import bot
            if not loaded:
                atexit.unregister(bot._release_lock)
                bot._release_lock()
        pos = m.OpenPosition("ZILUSDT", "15m", 10, 0, 1000, 10, 1, 20, 50, 2)
        agent = {"ZILUSDT|15m": dict(symbol="ZILUSDT",tf="15m",entry_price=9)}
        with patch.object(bot.state, "positions", {"ZILUSDT": pos}), patch.object(
                bot, "_load_agent_positions", return_value=agent):
            text, keyboard = await bot._section_message("short")
            self.assertEqual(text.count("ZILUSDT"), 1)
            self.assertIn("сканер 15m · 10", text)
            self.assertIn("агент 15m · 9", text)
            self.assertNotIn("score", text)
            self.assertNotIn("forecast", text)
            self.assertNotIn("Top-", text)
            self.assertEqual(bot.kb_main().inline_keyboard[0][0].callback_data, "positions")
            agent.clear()
            with patch.object(bot.state, "positions", {}):
                text, _ = await bot._section_message("short")
                self.assertNotIn("ZILUSDT", text)
