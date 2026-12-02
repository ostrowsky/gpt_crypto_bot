from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from binance_demo_bot.adapter import AdapterError
from binance_demo_bot.continuous_observer import LegacyPilot, ReadOnlyObserver, publish_observation


def pilot_fixture(path):
    records = [
        ('BIND', {'account_identity': 'a' * 64, 'opening_sha256': 'b' * 64, 'expires_ms': 4}),
        ('PREPARED', {'action': 'buy-4'}), ('START', {'action': 'buy-4'}),
        ('ACK', {'action': 'buy-4'}), ('PREPARED', {'action': 'buy-5'}),
        ('START', {'action': 'buy-5'}), ('UNKNOWN', {'action': 'buy-5'}),
    ]
    previous = '0' * 64
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('CREATE TABLE records (seq INTEGER PRIMARY KEY, kind, payload_json, content_sha256)')
        for seq, (operation, value) in enumerate(records, 1):
            row = dict(seq=seq, kind='DECISION', previous_sha256=previous, data=dict(operation=operation, value=value))
            raw = json.dumps(row)
            previous = hashlib.sha256(raw.encode()).hexdigest()
            connection.execute('INSERT INTO records VALUES (?, ?, ?, ?)', (seq, 'DECISION', raw, previous))
    return records[0][1]


class LegacyPilotTests(unittest.TestCase):
    def test_D4_READ_02_readonly_replay_preserves_unknown_and_detects_new_tail(self):
        with TemporaryDirectory() as folder:
            db = Path(folder) / 'pilot.sqlite'
            profile = pilot_fixture(db)
            before = db.read_bytes()
            pilot = LegacyPilot(db, profile)
            self.assertEqual(pilot.unresolved, ('buy-5',))
            self.assertTrue(pilot.pinned())
            self.assertEqual(db.read_bytes(), before)
            with closing(sqlite3.connect(db)) as connection, connection:
                connection.execute("INSERT INTO records VALUES (8, 'DECISION', '{}', 'changed')")
            self.assertFalse(pilot.pinned())

    def test_D4_READ_02_corrupt_or_foreign_journal_cannot_supply_evidence(self):
        with TemporaryDirectory() as folder:
            db = Path(folder) / 'pilot.sqlite'
            profile = pilot_fixture(db)
            with self.assertRaisesRegex(AdapterError, 'PILOT_BINDING_MISMATCH'):
                LegacyPilot(db, dict(profile, account_identity='c' * 64))
            with closing(sqlite3.connect(db)) as connection, connection:
                connection.execute("UPDATE records SET payload_json='{}' WHERE seq=3")
            with self.assertRaisesRegex(AdapterError, 'PILOT_JOURNAL_INTEGRITY'):
                LegacyPilot(db, profile)


class ObserverTests(unittest.TestCase):
    def snapshot(self, data, time=None):
        return dict(data=data, received_at_ms=self.now if time is None else time,
                    source_sha256='c' * 64, audit_end_event_id='end')

    def setUp(self):
        self.now = 1_000
        self.pilot = Mock(account_identity='a' * 64, expires_ms=4, unresolved=('buy-5',), tip=(7, 'b' * 64))
        self.pilot.pinned.return_value = True
        self.account = Mock()
        self.account.read_account.side_effect = lambda: self.snapshot(
            dict(account_identity='a' * 64, balances=[dict(asset='USDT', free='100', locked='0')],
                 can_trade=True, permissions=['SPOT']))
        self.account.read_open_orders.side_effect = lambda: self.snapshot([])
        self.account.read_open_order_lists.side_effect = lambda: self.snapshot([])
        self.market = Mock()
        self.market.read_exchange_info.side_effect = lambda: self.snapshot({'symbols': [
            dict(symbol=s+'USDT', baseAsset=s, quoteAsset='USDT', status='TRADING',
                 isSpotTradingAllowed=True, permissionSets=[['SPOT']]) for s in ('BTC', 'ETH')
        ]})
        self.quotes = [dict(symbol=s, bidPrice='99', askPrice='100', bidQty='1', askQty='2')
                       for s in ('BTCUSDT', 'ETHUSDT')]
        self.market.read_book_tickers.side_effect = lambda: self.snapshot(self.quotes)
        self.publish = Mock()
        self.observer = ReadOnlyObserver(self.account, self.market, self.pilot, clock_ms=lambda: self.now,
                                         publish=self.publish)

    def test_D4_READ_03_fresh_reads_report_market_and_preserve_unknown_order(self):
        status = self.observer.step()
        self.assertEqual(status['market']['valid_quote_pairs_n'], 2)
        self.assertEqual(status['market']['available_usdt_pairs_N'], 2)
        self.assertEqual(status['exchange_account']['open_orders_n'], 0)
        self.assertEqual(status['unresolved_pilot_actions'], ['buy-5'])
        self.assertEqual(status['protection_observation'], 'NO_OPEN_LISTS_OBSERVED')
        self.assertFalse(status['entry_preconditions_met'])
        self.assertFalse(status['order_send_enabled'])
        self.assertIsNone(status['daily_net_pnl_usdt'])
        self.assertEqual([call[0] for call in self.account.method_calls], [
            'sync_clock', 'read_account', 'read_open_orders', 'read_open_order_lists',
        ])

    def test_D4_READ_04_repeated_reads_reuse_catalog_and_detect_partial_quotes(self):
        self.observer.step()
        self.now += 30_000
        self.quotes.pop()
        current = self.observer.step()
        self.market.read_exchange_info.assert_called_once()
        self.assertEqual(self.market.read_book_tickers.call_count, 2)
        self.assertEqual(current['market']['valid_quote_pairs_n'], 1)
        self.assertIn('MARKET_NOT_READY', current['entry_blockers'])

    def test_D4_READ_03_identity_and_private_failure_do_not_reuse_old_account(self):
        self.observer.step()
        self.account.read_account.side_effect = lambda: self.snapshot(dict(account_identity='d' * 64))
        current = self.observer.step()
        self.assertEqual(current['operations']['account']['reason'], 'PILOT_ACCOUNT_CHANGED')
        self.assertEqual(current['operations']['protection']['state'], 'UNKNOWN')
        self.assertIsNone(current['exchange_account'])
        self.assertIn('MARKET_UNAVAILABLE', current['entry_blockers'])
        self.assertIsNone(current['market'])

    def test_D4_READ_04_transient_private_failure_can_continue_public_observation(self):
        self.observer.step()
        self.now += 30_000
        self.account.sync_clock.side_effect = AdapterError('CLOCK_QUALITY')
        current = self.observer.step()
        self.assertIsNone(current['exchange_account'])
        self.assertEqual(current['market']['valid_quote_pairs_n'], 2)
        self.assertEqual(current['operations']['account']['state'], 'UNKNOWN')

    def test_D4_READ_04_slow_catalog_refresh_rechecks_account_before_open_orders(self):
        read_catalog = self.market.read_exchange_info.side_effect

        def slow_catalog():
            received = read_catalog()
            self.now += 31_000
            return received

        self.market.read_exchange_info.side_effect = slow_catalog
        current = self.observer.step()
        self.assertEqual([call[0] for call in self.account.method_calls], [
            'sync_clock', 'read_account', 'sync_clock', 'read_account',
            'read_open_orders', 'read_open_order_lists',
        ])
        self.assertEqual(current['operations']['account']['state'], 'CONFIRMED')
        self.assertEqual(current['exchange_account']['sources']['account']['received_at_ms'], self.now)
        self.assertEqual(current['market']['valid_quote_pairs_n'], 2)

    def test_D4_READ_04_metadata_error_does_not_erase_private_reads(self):
        self.market.read_exchange_info.side_effect = AdapterError('READ_UNAVAILABLE')
        current = self.observer.step()
        self.assertEqual(current['operations']['account']['state'], 'CONFIRMED')
        self.assertEqual(current['operations']['market']['reason'], 'READ_UNAVAILABLE')
        self.assertIsNone(current['market'])

    def test_D4_READ_02_changed_pilot_and_future_private_sources_fail_closed(self):
        self.pilot.pinned.return_value = False
        self.account.read_open_order_lists.side_effect = lambda: self.snapshot([], self.now + 1)
        current = self.observer.step()
        self.assertEqual(current['pilot_projection_state'], 'CHANGED')
        self.assertIsNone(current['unresolved_pilot_actions'])
        self.assertEqual(current['operations']['account']['reason'], 'OBSERVATION_CLOCK_INVALID')
        self.assertFalse(current['entry_preconditions_met'])

    def test_D4_READ_02_changed_pilot_does_not_publish_stale_action_count(self):
        self.pilot.pinned.return_value = False
        current = self.observer.step()
        self.assertNotIn('unresolved_orders_n', current['operations']['account'])
        self.assertNotIn('UNRESOLVED_ORDERS', current['entry_blockers'])
        self.assertIn('PILOT_JOURNAL_CHANGED', current['entry_blockers'])
        self.assertEqual(current['exchange_account']['open_orders_n'], 0)

    def test_D4_READ_05_publication_requires_acknowledged_audit(self):
        with TemporaryDirectory() as folder:
            file = Path(folder) / 'status.json'
            audit = Mock()
            audit.append.side_effect = AdapterError('AUDIT_UNAVAILABLE')
            with self.assertRaisesRegex(AdapterError, 'AUDIT_UNAVAILABLE'):
                publish_observation(audit, file, {'checked_at_ms': self.now})
            self.assertFalse(file.exists())
            audit.append.side_effect = None
            audit.append.return_value = 'record-1'
            publish_observation(audit, file, {'checked_at_ms': self.now})
            self.assertEqual(json.loads(file.read_text())['decision_audit_id'], 'record-1')
