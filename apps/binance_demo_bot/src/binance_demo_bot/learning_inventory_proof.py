"""GET-only present-inventory qualification for the original ambiguous Demo BUY."""

import json
import re
import sqlite3
import time
from contextlib import closing
from decimal import Decimal

from .account_evidence import normalized_fill
from .adapter import AdapterError, _sha
from .journal import _digest


DAY_MS = 86_400_000
FRESH_MS = 30_000
ASSET = '1000SATS'
SYMBOL = ASSET + 'USDT'
CONTROL = 'BTCUSDT'
CLIENT_ID = 'bq_5470cc3a33efde33613779175ffded4e'


def now_ms():
    return time.time_ns() // 1_000_000


def eligible(legacy, now):
    """read_legacy authenticates the chain and opening before this scope check."""
    try:
        action = legacy['unresolved']['buy-5']
        params = action['params']
        state = legacy['state']
        expiry = legacy['expires_ms']
        return (set(legacy['unresolved']) == {'buy-5'} and legacy['attempts'] == state['cycles'] == 5
                and action['action'] == 'buy-5' and action['method'] == 'POST'
                and action['path'] == '/api/v3/order'
                and params == dict(symbol=SYMBOL, side='BUY', type='MARKET', quoteOrderQty='30',
                                   newClientOrderId=CLIENT_ID, newOrderRespType='FULL')
                and state['symbol'] == SYMBOL and state['base_asset'] == ASSET
                and state['phase'] == 'RECOVERY_REQUIRED' and state['recovery_phase'] == 'BUY_PENDING'
                and state['entry_killed'] is True and expiry - DAY_MS <= state['origin_ms'] < expiry
                and expiry + DAY_MS <= now and {CONTROL,SYMBOL} <= legacy['symbols']
                and all(isinstance(legacy[key],str) and re.fullmatch('[0-9a-f]{64}',legacy[key])
                        for key in ('tip','opening_sha256','account_identity')))
    except (KeyError, TypeError):
        return False


def _source(obs, endpoint):
    start = obs['request_started_at_ms']
    end = obs['received_at_ms']
    if (obs['source_method'] != 'GET' or obs['environment'] != 'BINANCE_SPOT_DEMO'
            or obs['source_endpoint'] != '/api/v3/' + endpoint or not obs.get('audit_end_event_id')
            or obs['source_sha256'] != _sha(obs['data']) or not start <= end <= now_ms()
            or now_ms() - start > FRESH_MS):
        raise AdapterError('LEARNING_INVENTORY_SOURCE_INVALID')
    return {key: obs[key] for key in ('source_endpoint','source_sha256','audit_end_event_id',
                                      'request_started_at_ms','received_at_ms')}


def _account(client, identity):
    account = client.read_account()
    reference = _source(account, 'account')
    data = account['data']
    if data['account_identity'] != identity or data['can_trade'] is not True or 'SPOT' not in data['permissions']:
        raise AdapterError('LEARNING_INVENTORY_ACCOUNT')
    rows = {row['asset']: {key: str(row[key]) for key in ('free','locked')} for row in data['balances']}
    if (ASSET not in rows or Decimal(rows[ASSET]['free']) != 0
            or any(Decimal(row['locked']) != 0 for row in rows.values())):
        raise AdapterError('LEARNING_LEGACY_INVENTORY_PRESENT_OR_MISSING')
    return rows, reference


def _open_orders(client):
    orders = client.read_open_orders()
    lists = client.read_open_order_lists()
    refs = [_source(orders,'openOrders'), _source(lists,'openOrderList')]
    if orders['data'] or lists['data']:
        raise AdapterError('LEARNING_OPEN_OR_LOCKED')
    return refs


def _funded(rows):
    return {asset: row for asset,row in rows.items() if Decimal(row['free']) or Decimal(row['locked'])}


def confirm_current(client, account_identity):
    client.sync_clock()
    rows, ref = _account(client, account_identity)
    _open_orders(client)
    if now_ms() - ref['request_started_at_ms'] > FRESH_MS:
        raise AdapterError('LEARNING_INVENTORY_SOURCE_STALE')
    return _funded(rows), ref['received_at_ms']


def _known_fills(paths):
    uri = paths.runtime_path('pilot/account-evidence.sqlite').as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        known = {}
        for raw, digest in conn.execute('SELECT data_json,content_sha256 FROM fills'):
            row = json.loads(raw)
            key = (row['symbol'], row['order_id'], row['trade_id'])
            if _digest(row) != digest or key in known:
                raise AdapterError('LEARNING_ARCHIVED_FILL_CONFLICT')
            known[key] = normalized_fill(row)
    if not known:
        raise AdapterError('LEARNING_ARCHIVED_FILLS_MISSING')
    return known


def _trade_history(client, legacy, known):
    sources = {}
    actual = {}
    for symbol in sorted(legacy['symbols']):
        result = client.recover_fills(symbol, from_id=0)
        pages = result['page_observations']
        if (result['symbol'] != symbol or result['tail_exhausted'] is not True
                or result['starting_from_id'] != 0 or not pages):
            raise AdapterError('LEARNING_FILL_HISTORY_PARTIAL')
        sources[symbol] = dict(combined=_source(result,'myTrades'),
                               pages=[_source(page,'myTrades') for page in pages])
        for fill in result['data']:
            key = (symbol, fill['order_id'], fill['trade_id'])
            if (key in actual or fill['symbol'] != symbol or (symbol,fill['order_id']) not in legacy['owned_keys']
                    or symbol == SYMBOL):
                raise AdapterError('LEARNING_UNEXPECTED_FILL')
            actual[key] = normalized_fill(fill)
    if actual != known:
        raise AdapterError('LEARNING_FILL_HISTORY_MISMATCH')
    return sources


def _order_history(client, legacy, known):
    end = legacy['expires_ms'] - 1
    start = legacy['expires_ms'] - DAY_MS
    sources = {}
    for symbol in (SYMBOL,CONTROL):
        result = client.read_order_window(symbol,start,end)
        sources[symbol] = _source(result,'allOrders')
        if (result['symbol'] != symbol or result['start_ms'] != start or result['end_ms'] != end
                or result['saturated'] is not False):
            raise AdapterError('LEARNING_HISTORY_WINDOW_INCOMPLETE')
        if symbol == SYMBOL and result['data']:
            raise AdapterError('LEARNING_LEGACY_ORDER_REQUIRES_RECOVERY')
        if symbol == CONTROL:
            fills = [r for r in known.values() if r['symbol']==CONTROL and start<=r['exchange_event_time_ms']<=end]
            for order in result['data']:
                owned = [r for r in fills if r['order_id'] == order['order_id']]
                if (order['symbol'] == CONTROL and order['status']=='FILLED' and owned
                        and start <= order['time_ms'] <= end and all(r['side'] == order['side'] for r in owned)
                        and sum(Decimal(r['quantity']) for r in owned) == Decimal(order['executed_quantity'])
                        and sum(Decimal(r['quote_quantity']) for r in owned) == Decimal(order['cumulative_quote_quantity'])):
                    sources['control_order_id'] = order['order_id']
                    break
            else:
                raise AdapterError('LEARNING_POSITIVE_CONTROL_MISSING')
    return dict(start_ms=start,end_ms=end,sources=sources)


def prove(paths, client, legacy):
    from .learning_trading import reconcile_legacy, totals

    if not eligible(legacy,now_ms()):
        raise AdapterError('LEARNING_INVENTORY_REVIEW_OUT_OF_SCOPE')
    known = _known_fills(paths)
    client.sync_clock()
    before, first = _account(client, legacy['account_identity'])
    opening_orders = _open_orders(client)
    trade_refs = _trade_history(client,legacy,known)
    order_refs = _order_history(client,legacy,known)
    closing_orders = _open_orders(client)
    after, last = _account(client, legacy['account_identity'])
    if before != after or now_ms() - first['request_started_at_ms'] > FRESH_MS:
        raise AdapterError('LEARNING_INVENTORY_BRACKET_CHANGED_OR_STALE')
    balances = _funded(after)
    reconcile_legacy(legacy,list(known.values()),totals(balances))
    proof = dict(scope='AS_OF_SPOT_INVENTORY', historical_outcome='UNKNOWN',
                 legacy_tip=legacy['tip'], opening_sha256=legacy['opening_sha256'],
                 account_identity=legacy['account_identity'], checked_at_ms=last['received_at_ms'],
                 balance_before=first, balance_after=last, open_before=opening_orders,
                 open_after=closing_orders, fill_sources=trade_refs, order_window=order_refs,
                 legacy_symbol=SYMBOL, known_fills_n=len(known))
    return balances,last['received_at_ms'],proof
