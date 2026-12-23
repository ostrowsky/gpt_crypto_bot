import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import monitor
import audit_impulse_universe as study


class NoticeTests(unittest.IsolatedAsyncioTestCase):
    async def test_broadcast_rejects_double_failure(self):
        import bot
        with patch.object(bot, "_raw_send_message", AsyncMock(side_effect=TimeoutError())), \
             patch.object(bot, "_send_message_retry", AsyncMock(side_effect=PermissionError())):
            with self.assertRaises(PermissionError):
                await bot._send(123, "test", SimpleNamespace())

    async def test_full_book_kept_and_independent_bars(self):
        state = SimpleNamespace(positions={str(i): i for i in range(10)})
        before = state.positions.copy()
        send = AsyncMock()
        with patch.object(monitor.config, "CAPACITY_WATCH_ALERTS", True):
            for tf, clock in (("1h", 10), ("1h", 10), ("15m", 10), ("1h", 11)):
                await monitor._capacity_notice(state, send, "BTCUSDT", tf, clock, "impulse_speed", 45000.)
        self.assertEqual(send.await_count, 3)
        self.assertIn("BTCUSDT", send.await_args.args[0])
        self.assertIn("Позиция не открыта", send.await_args.args[0])
        self.assertEqual(state.positions, before)

    async def test_retry_and_rollback(self):
        state = SimpleNamespace()
        send = AsyncMock(side_effect=[ValueError(), None])
        for flag in (False, True, True):
            with patch.object(monitor.config, "CAPACITY_WATCH_ALERTS", flag):
                await monitor._capacity_notice(state, send, "BTCUSDT", "1h", 1, "test", 1.)
        self.assertEqual(send.await_count, 2)

    def test_repeated_block(self):
        z = np.ones((5, 6))
        z[:, 0] = [0, 1, 2, 1, 2]
        z[4, 1] = 2
        np.testing.assert_equal(study.normalize(z), z[:2])

    def test_month_boundaries(self):
        z = np.ones((500, 6))
        z[:, 0] = np.arange(500)*60000
        z[:, 2] = 2
        z[198:200, 3:] = [1.2, 4., 3.5]
        z[201:203, 2:4] = [[3, 3], [4, 4]]
        def run(parts):
            state = dict(bars=0, last=0, tail=[], events=[], gaps=0)
            for chunk in parts:
                study.update(state, chunk)
            return state
        one = run([z])
        self.assertEqual(len(one["events"]), 1)
        self.assertEqual(one, run([z[:200], z[200:323], z[323:]]))
        z[240:, 0] += 60000
        self.assertEqual(run([z])["events"], [])
