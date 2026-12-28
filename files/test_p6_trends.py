import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import p6_trends as p


def bars(n=440):
    c = 100.+np.sin(np.arange(n)/10.)
    return np.column_stack((np.arange(n)*p.STEP, c, c+2, c-2, c))


class TrendTests(unittest.TestCase):
    def test_signal_card_is_live_only(self):
        start = dict(kind="start", t=439, price=100, watch=436)
        end = dict(kind="end", t=445, entry=439, buy=100, price=95)
        self.assertIn("🟢 СИГНАЛ ПОКУПКИ", p.signal_card("TESTUSDT", start))
        self.assertNotIn("СИГНАЛ ПОКУПКИ", p.event_text("TESTUSDT", start))
        self.assertIn("🔴 СИГНАЛ ПРОДАЖИ", p.signal_card("TESTUSDT", end))
        self.assertIn("-5.00%", p.signal_card("TESTUSDT", end))
        for kind in ("watch", "expired", "unknown"):
            self.assertNotIn("СИГНАЛ", p.signal_card("TESTUSDT",dict(start,kind=kind)))

    def test_short_listing_is_warming_not_an_alert(self):
        state, events = p.update({"error":"ValueError"}, bars(32), 31, True)
        self.assertFalse(state["ready"])
        self.assertEqual(state["cursor"], 31)
        self.assertNotIn("error", state)
        self.assertEqual(events, [])

    def test_current_candle_not_used(self):
        b = bars()
        state = {}
        p.advance(state, b)
        b[-1, 2:] = [300., 12., 278.]
        other = {}
        p.advance(other, b)
        self.assertEqual(state, other)
        self.assertEqual(p.advance(state, b), [])

    def test_restart_matches_uninterrupted(self):
        b = bars(620)
        a, z = {}, {}
        expected = p.advance(a, b)
        events = p.advance(z, b[:480])
        z = json.loads(json.dumps(z))
        events.extend(p.advance(z, b))
        self.assertEqual(events, expected)
        self.assertEqual(z, a)

    def test_gap_is_not_a_sale(self):
        b = bars(560)
        state = {}
        p.advance(state, b[:440])
        state["active"] = [dict(t=432, buy=100)]
        events = p.advance(state, b[445:])
        self.assertTrue(any(v["kind"] == "unknown" for v in events))
        self.assertFalse(state["active"])
        self.assertFalse(state["ready"])

    def test_partial_overlap_after_long_outage_is_unknown(self):
        state = dict(cursor=430, ready=True, active=[p.track(400, 100., .02, 1.)])
        events = p.advance(state, bars(1300)[300:])
        self.assertEqual(events[0], dict(kind="unknown", t=431, entry=400))
        self.assertEqual(state["cursor"], 1299)
        self.assertTrue(state["ready"])

    def test_follow_after_removal(self):
        s = {"AAAUSDT": dict(active=[dict(t=9)]), "BBBUSDT": dict(pending={"t": 9}), "OLD": {}}
        self.assertEqual(p.universe(["NEW"], s), {"NEW", "AAAUSDT", "BBBUSDT"})

    def test_bounce_confirmation_and_timeout(self):
        signal = p.track(7, 100., .01, 4.)
        self.assertFalse(p.exit_due(signal, 8, 112., 4., 100., True))
        self.assertFalse(p.exit_due(signal, 9, 107., 4., 100., True))
        self.assertTrue(p.exit_due(signal, 10, 110., 4., 100., True))
        signal.update(phase="bounce", until=25, guard=101.)
        self.assertTrue(p.exit_due(signal, 25, 105., 4., 100., True))

    def test_multiple_tracks_do_not_clip(self):
        data = {f"C{i}USDT": dict(cursor=555, ready=True, active=[p.track(440, 100., .02, 2.)])
                for i in range(125)}
        pages = p.render(data, "", 555)
        self.assertTrue(all(len(page) < 4000 for page in pages))
        for key in data:
            self.assertIn(key, "\n".join(pages))
        self.assertIn("C3USDT", "".join(p.render(data, "C3", 555)))
        self.assertNotIn("C4USDT", "".join(p.render(data, "C3", 555)))

    def test_store_and_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"db.json"
            self.assertEqual(p.load(path), {})
            p.store(path, {"a": 1})
            self.assertEqual(p.load(path), {"a": 1})
            p.subscribe(path, 18, True)
            p.subscribe(path, 18, True)
            self.assertTrue(p.load(path)["18"])
            p.subscribe(path, 18, False)
            self.assertNotIn("18", p.load(path))

class WorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_subscribers_and_immediate_opt_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"subscriptions.json"
            sent = []

            async def notify(chat, msg):
                sent.append((chat, msg))
                p.subscribe(path, chat, False)

            await p.deliver(["before"], notify, path)
            p.subscribe(path, 7, True)
            await p.deliver(["first", "second"], notify, path)
            self.assertEqual(sent, [(7, "first")])

    async def test_cold_start_then_one_delivery_and_restart(self):
        b = bars()
        b[-4:, 1:] = [[100, 102, 98, 101], [101, 103, 99, 102],
                        [102, 105, 101, 104], [104, 110, 99, 105]]
        calls = []

        async def fetch(sym):
            calls.append(sym)
            return b

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.json"
            symbols = [f"T{i}USDT" for i in range(15)]
            self.assertEqual(await p.scan(symbols, fetch, 439, path), [])
            self.assertEqual(len(p.load(path)), 15)
            tape = path.parent / "p6_forward"
            self.assertTrue(all(not v[3] for v in p.load(tape/"439.json").values()))
            self.assertTrue(all(not v["active"] for v in p.load(path).values()))
            self.assertEqual(await p.scan(symbols, fetch, 439, path), [])
            self.assertEqual(len(calls), 15)
            state = dict(cursor=438, ready=True, pending=dict(t=436, buy=100), active=[])
            p.store(path, {s: state for s in symbols})
            notifications = await p.scan([], fetch, 439, path)
            self.assertEqual(sum(len(v["active"]) for v in p.load(path).values()), 15)
            self.assertIn("T14USDT", "".join(notifications))
            self.assertEqual(p.load(tape/"439.json")["T14USDT"][3][0]["kind"], "start")
            self.assertEqual(await p.scan([], fetch, 439, path), [])

    async def test_bad_fetch_is_unknown_and_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.json"
            previous = dict(cursor=438, ready=True, active=[p.track(436, 100., .01, 3.)])
            p.store(path, {"TRXUSDT": previous})

            async def missing(sym):
                return None

            async def good(sym):
                return bars()

            await p.scan([], missing, 439, path)
            failed = p.load(path)["TRXUSDT"]
            self.assertIn("error", failed)
            self.assertEqual(failed["active"], previous["active"])
            self.assertEqual(failed["cursor"], 438)
            await p.scan([], good, 439, path)
            self.assertEqual(p.load(path)["TRXUSDT"]["cursor"], 439)

    def test_out_of_date_series_does_not_mutate(self):
        state = dict(cursor=438, active=[])
        with self.assertRaises(ValueError):
            p.update(state, bars(), 440, True)
        self.assertEqual(state, dict(cursor=438, active=[]))
