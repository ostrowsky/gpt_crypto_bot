"""Audited GET-only account and market observations for the continuous Demo cycle."""

import argparse
from contextlib import closing
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from threading import Event
import uuid

from .adapter import AdapterError, BinanceDemoAdapter, DemoHttpTransport
from .continuous_lifecycle import AccountCheck, ContinuousDemoLifecycle, HealthCheck
from .interaction_audit import AuditJournal
from .isolation import AppPaths, assert_clean_pythonpath, load_demo_credentials
from .market_data import DemoMarketClient
from .pilot_service import write_json
from .usdt_scope import usdt_catalog


_SHA256 = re.compile(r'[0-9a-f]{64}')
_BINDING_FIELDS = ('account_identity', 'opening_sha256', 'expires_ms')
_ACTIVE_ACTIONS = {'PREPARED', 'START', 'UNKNOWN'}
_ACTION_EVENTS = _ACTIVE_ACTIONS | {'ACK', 'REJECT'}
_CATALOG_TTL_MS = 900_000
_OBSERVATION_TTL_MS = 30_000


def _read_database(path):
    return closing(sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True))


class LegacyPilot:
    """Verify and pin the existing audit chain without taking its writer lease."""

    def __init__(self, path, profile):
        self.path = Path(path)
        actions = {}
        binding = None
        tip = (0, '0' * 64)
        try:
            with _read_database(self.path) as connection:
                rows = connection.execute('SELECT seq, kind, payload_json, content_sha256 FROM records ORDER BY seq')
                for seq, kind, raw, digest in rows:
                    row = json.loads(raw)
                    if (seq != tip[0] + 1 or row['seq'] != seq or row['kind'] != kind
                            or row['previous_sha256'] != tip[1]
                            or hashlib.sha256(raw.encode('utf-8')).hexdigest() != digest):
                        raise AdapterError('PILOT_JOURNAL_INTEGRITY')
                    tip = (seq, digest)
                    if kind != 'DECISION':
                        continue
                    operation, value = row['data']['operation'], row['data']['value']
                    if operation == 'BIND':
                        if binding is not None:
                            raise AdapterError('PILOT_JOURNAL_INTEGRITY')
                        binding = value
                    elif operation in _ACTION_EVENTS:
                        action = value['action']
                        if not isinstance(action, str) or not action:
                            raise AdapterError('PILOT_JOURNAL_INTEGRITY')
                        previous = actions.get(action)
                        if (operation == 'PREPARED' and previous is not None
                                or operation != 'PREPARED' and previous not in _ACTIVE_ACTIONS):
                            raise AdapterError('PILOT_JOURNAL_INTEGRITY')
                        actions[action] = operation
            if (binding is None or any(binding[key] != profile[key] for key in _BINDING_FIELDS)
                    or not all(isinstance(binding[key], str) and _SHA256.fullmatch(binding[key])
                               for key in _BINDING_FIELDS[:2])
                    or type(binding['expires_ms']) is not int):
                raise AdapterError('PILOT_BINDING_MISMATCH')
        except AdapterError:
            raise
        except (sqlite3.Error, KeyError, TypeError, ValueError, AttributeError):
            raise AdapterError('PILOT_JOURNAL_INTEGRITY') from None
        self.account_identity = binding['account_identity']
        self.expires_ms = binding['expires_ms']
        self.tip = tip
        self.unresolved = tuple(sorted(name for name, state in actions.items() if state in _ACTIVE_ACTIONS))

    def pinned(self):
        try:
            with _read_database(self.path) as connection:
                return connection.execute('SELECT seq, content_sha256 FROM records ORDER BY seq DESC LIMIT 1').fetchone() == self.tip
        except sqlite3.Error:
            return False


def _source(observation, now_ms):
    received = observation.get('received_at_ms')
    sha = observation.get('source_sha256')
    audit_id = observation.get('audit_end_event_id')
    if type(received) is not int or not 0 <= received <= now_ms:
        raise AdapterError('OBSERVATION_CLOCK_INVALID')
    if not isinstance(sha, str) or not _SHA256.fullmatch(sha) or not isinstance(audit_id, str) or not audit_id:
        raise AdapterError('OBSERVATION_SOURCE_MISSING')
    return dict(received_at_ms=received, source_sha256=sha, audit_end_event_id=audit_id)


def _valid_quotes(rows, eligible):
    if not isinstance(rows, list):
        raise AdapterError('USDT_QUOTES_INVALID')
    seen = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('symbol'), str):
            raise AdapterError('USDT_QUOTES_INVALID')
        symbol = row['symbol']
        if symbol not in eligible:
            continue
        if symbol in seen and seen[symbol] != row:
            raise AdapterError('USDT_QUOTES_CONFLICT')
        seen[symbol] = row
    ready = set()
    for symbol, row in seen.items():
        try:
            bid, ask, bid_qty, ask_qty = (Decimal(row[key]) for key in ('bidPrice', 'askPrice', 'bidQty', 'askQty'))
        except (InvalidOperation, KeyError, TypeError, ValueError):
            continue
        if all(value.is_finite() and value > 0 for value in (bid, ask, bid_qty, ask_qty)) and ask >= bid:
            ready.add(symbol)
    return ready


class ReadOnlyObserver:
    def __init__(self, account, market, pilot, *, clock_ms, publish, interval_seconds=30):
        self.account = account
        self.market = market
        self.pilot = pilot
        self.clock_ms = clock_ms
        self.publish = publish
        self._catalog = None
        self._catalog_error = None
        self._permissions = None
        self._account = None
        self._market = None
        self._lifecycle = ContinuousDemoLifecycle(
            reconcile=self._reconcile, check_protection=self._check_protection,
            observe_market=self._observe_market, read_admission=lambda: None,
            publish=self._publish, clock_ms=clock_ms, max_age_ms=_OBSERVATION_TTL_MS,
            interval_seconds=interval_seconds,
        )

    def _read_account(self):
        self.account.sync_clock()
        snapshot = self.account.read_account()
        account = snapshot['data']
        if account['account_identity'] != self.pilot.account_identity:
            self._permissions = self._catalog = None
            raise AdapterError('PILOT_ACCOUNT_CHANGED')
        permissions = tuple(sorted(account['permissions'] or ()))
        if self._permissions != permissions or account['can_trade'] is not True:
            self._catalog = None
        self._permissions = permissions if account['can_trade'] is True else None
        _source(snapshot, self.clock_ms())
        return snapshot

    def _current_catalog(self):
        if self._catalog is None:
            return False
        _, source = self._catalog
        return 0 <= self.clock_ms() - source['received_at_ms'] < _CATALOG_TTL_MS

    def _reconcile(self):
        self._account = None
        self._market = None
        self._catalog_error = None
        snapshot = self._read_account()
        if not self._current_catalog() and self._permissions is not None:
            try:
                metadata = self.market.read_exchange_info()
                metadata_source = _source(metadata, self.clock_ms())
                catalog = usdt_catalog(metadata['data'], self._permissions, can_trade=True)
                universe = frozenset(row['symbol'] for row in catalog if row['monitored'])
                self._catalog = (universe, metadata_source)
            except AdapterError as error:
                self._catalog_error = error
            if self.clock_ms() - snapshot['received_at_ms'] > _OBSERVATION_TTL_MS // 2:
                snapshot = self._read_account()

        account = snapshot['data']
        orders = self.account.read_open_orders()
        lists = self.account.read_open_order_lists()
        now = self.clock_ms()
        sources = {name: _source(observation, now) for name, observation in (
            ('account', snapshot), ('open_orders', orders), ('open_order_lists', lists),
        )}
        earliest = min(source['received_at_ms'] for source in sources.values())
        balances = account['balances']
        self._account = dict(
            account_identity_matched=True, account_can_trade=account['can_trade'],
            returned_assets_N=len(balances),
            nonzero_assets_n=sum(Decimal(row['free']) != 0 or Decimal(row['locked']) != 0 for row in balances),
            locked_assets_n=sum(Decimal(row['locked']) != 0 for row in balances),
            open_orders_n=len(orders['data']), open_order_lists_n=len(lists['data']),
            sources=sources, time_basis='SEPARATE_RESPONSES',
        )
        return AccountCheck(earliest, False, len(self.pilot.unresolved), True)

    def _check_protection(self):
        if self._account is None:
            raise AdapterError('ACCOUNT_OBSERVATION_REQUIRED')
        received_at_ms = self._account['sources']['open_order_lists']['received_at_ms']
        return HealthCheck(received_at_ms, False)

    def _observe_market(self):
        if not self._current_catalog():
            if self._catalog_error is not None:
                raise self._catalog_error
            raise AdapterError('VERIFIED_USDT_SCOPE_REQUIRED')
        universe, metadata_source = self._catalog
        quotes = self.market.read_book_tickers()
        quote_source = _source(quotes, self.clock_ms())
        ready = _valid_quotes(quotes['data'], universe)
        self._market = dict(available_usdt_pairs_N=len(universe), valid_quote_pairs_n=len(ready),
                            missing_or_invalid_n=len(universe - ready), exchange_quote_age='UNKNOWN',
                            catalog_source=metadata_source, quote_source=quote_source)
        return HealthCheck(quote_source['received_at_ms'], bool(universe) and ready == universe)

    def _publish(self, status):
        pinned = self.pilot.pinned()
        account = self._account if status['operations']['account']['state'] == 'CONFIRMED' else None
        market = self._market if status['operations']['market']['state'] == 'CONFIRMED' else None
        protection = 'UNKNOWN'
        if account is not None and status['operations']['protection']['state'] == 'CONFIRMED':
            protection = 'OPEN_LISTS_UNATTRIBUTED' if account['open_order_lists_n'] else 'NO_OPEN_LISTS_OBSERVED'
        if not pinned:
            status['operations']['account'].pop('unresolved_orders_n', None)
            if 'UNRESOLVED_ORDERS' in status['entry_blockers']:
                status['entry_blockers'].remove('UNRESOLVED_ORDERS')
            status['entry_blockers'].append('PILOT_JOURNAL_CHANGED')
            status['entry_preconditions_met'] = False
        status.update(
            environment='BINANCE_SPOT_DEMO', observation_only=True, exchange_account=account,
            market=market, protection_observation=protection, protection_ownership_verified=False,
            legacy_pilot_expired=status['checked_at_ms'] >= self.pilot.expires_ms,
            pilot_projection_state='PINNED' if pinned else 'CHANGED',
            pilot_journal_tip_sha256=self.pilot.tip[1],
            unresolved_pilot_actions=list(self.pilot.unresolved) if pinned else None,
            financial_status='PENDING', daily_net_pnl_usdt=None,
        )
        self.publish(status)

    def step(self):
        return self._lifecycle.step()

    def run(self, stop):
        self._lifecycle.run(stop)


def publish_observation(audit, path, status):
    audit_id = audit.append('DECISION', status, wall_ms=status['checked_at_ms'])
    write_json(path, dict(status, decision_audit_id=audit_id))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cycles', type=int, help='Number of read-only verification cycles')
    args = parser.parse_args(argv)
    if args.cycles is not None and args.cycles < 1:
        parser.error('--cycles must be positive')
    stop = Event()
    try:
        assert_clean_pythonpath(os.environ.get('PYTHONPATH'))
        paths = AppPaths(Path(__file__).resolve().parents[2])
        profile = json.loads(paths.runtime_path('pilot/profile.json').read_text(encoding='utf-8'))
        pilot = LegacyPilot(paths.runtime_path('pilot/journal.sqlite'), profile)
        namespace = dict(account_alias='demo-primary', episode_id='opening-candidate-20261027',
                         scope_id='continuous-demo-observation')
        audit = AuditJournal(paths, **namespace, database='continuous-observer/audit.sqlite')
        try:
            with closing(BinanceDemoAdapter(
                load_demo_credentials(paths), **namespace, credential_generation='observer-' + uuid.uuid4().hex,
                identity_key=paths.runtime_path('account-identity.key').read_bytes(),
                transport=DemoHttpTransport(), audit=audit,
            )) as account:
                cycles = verified = 0

                def publish(status):
                    nonlocal cycles, verified
                    publish_observation(audit, paths.runtime_path('continuous-observer/status.json'),
                                        dict(status, pid=os.getpid(), run_id=audit.run_id, cycle=cycles + 1))
                    cycles += 1
                    if status['exchange_account'] is not None and status['market'] is not None:
                        verified += 1
                    if args.cycles is not None and cycles >= args.cycles:
                        stop.set()

                observer = ReadOnlyObserver(account, DemoMarketClient(account), pilot,
                                            clock_ms=account.clock.wall_ms, publish=publish)
                observer.run(stop)
        finally:
            audit.close()
        print(json.dumps(dict(run_id=audit.run_id, cycles=cycles, observed_cycles_n=verified,
                              order_send_enabled=False)))
        return 0 if cycles == verified else 2
    except KeyboardInterrupt:
        return 130
    except AdapterError as error:
        print(error.reason, file=sys.stderr)
        return 2
    except (ValueError, OSError) as error:
        print(type(error).__name__, file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
