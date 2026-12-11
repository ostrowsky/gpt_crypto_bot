"""Read-side qualification of the original, isolated learning timer stop."""

import json
import sqlite3
from contextlib import closing
from decimal import Decimal

from . import learning_inventory_proof as inventory
from .account_evidence import normalized_fill
from .adapter import AdapterError
from .execution_pilot import fill_inventory
from .journal import _digest


PREVIOUS_SOURCE = '073f54178f0ebbf78a21f958b704d8b28ece88f96e2ecbfc93cdfa1fef6a17f1'
SYMBOL = 'BTCUSDT'


def require(condition):
    if not condition:
        raise AdapterError('LEARNING_TIMER_REVIEW_FAILED')


def timer_history(rows, ticket):
    phases = []
    binds = buys = risks = closed = 0
    observed_ms = None
    for row in rows:
        op, value = row['operation'], row['value']
        if op == 'BIND':
            require(value.get('admission') == ticket and value.get('mode') == 'LEARNING_COLLECTION')
            binds += 1
        elif op == 'DECISION':
            action = value['action']
            if action == 'BUY':
                require(phases == ['BUY_PENDING'] and value.get('admission_id') == ticket['admission_id']
                        and value.get('policy') == ticket['policy'])
                buys += 1
            elif action == 'SHARED_RISK':
                require(buys == 1 and phases == ['BUY_PENDING'])
                risks += 1
            else:
                require(action == 'WAIT' and value.get('reason') == 'ENTRY_GUARD' and closed == 1)
        elif op == 'STATE':
            phase = value['phase']
            require(value.get('cycles') == 1 and value.get('symbol') == SYMBOL)
            if phase in ('BUY_PENDING','PROTECTION_PENDING'):
                require(value.get('entry_killed') is False and value.get('reason') is None)
            elif phase == 'OPEN':
                elapsed = value.get('unprotected_duration_ms')
                require(value.get('entry_killed') is True and value.get('reason') == 'UNPROTECTED_DEADLINE_BREACH'
                        and type(elapsed) is int and elapsed > 10000 and observed_ms in (None,elapsed))
                observed_ms = elapsed
            else:
                require(phase == 'IDLE' and closed == 1 and value.get('reason') == 'PROBE_TIME'
                        and value.get('entry_killed') is True and value.get('qualified') is True
                        and observed_ms is not None and value.get('unprotected_duration_ms') == observed_ms)
            if not phases or phases[-1] != phase:
                phases.append(phase)
        elif op == 'OUTCOME':
            require(phases == ['BUY_PENDING','PROTECTION_PENDING','OPEN'] and value.get('cycle') == 1
                    and value.get('state') == 'CLOSED' and value.get('symbol') == SYMBOL
                    and value.get('source_kind') == 'ACTUAL_DEMO' and value.get('private_delivery_matched') is True
                    and value.get('technical_probe') is True and value.get('exit_reason') == 'PROBE_TIME'
                    and value.get('admission_id') == ticket['admission_id'] and value.get('policy') == ticket['policy'])
            closed += 1
        else:
            require(op in ('PREPARED','START','ACK'))
    require(binds == buys == risks == closed == 1 and phases == ['BUY_PENDING','PROTECTION_PENDING','OPEN','IDLE'])
    return observed_ms


def acknowledgements(actions):
    require(set(actions) == {'buy-1','protect-1','cancel-1','sell-1'})
    require(all(a.get('state') == 'ACKNOWLEDGED' for a in actions.values()))
    responses = {name:entry['response'] for name,entry in actions.items()}
    require(all(row.get('symbol') == SYMBOL for row in responses.values()))
    buy, sell = responses['buy-1'], responses['sell-1']
    require(buy['status'] == sell['status'] == 'FILLED' and buy['side'] == 'BUY'
            and sell['side'] == 'SELL' and buy['orderId'] != sell['orderId'])
    protective, cancel = responses['protect-1'], responses['cancel-1']
    legs = protective['orders']
    require(len(legs) == 2 and len({leg['orderId'] for leg in legs}) == 2
            and all(leg['symbol'] == SYMBOL for leg in legs) and cancel['listOrderStatus'] == 'ALL_DONE'
            and cancel['orderListId'] == protective['orderListId']
            and sorted(legs,key=lambda r:r['orderId']) == sorted(cancel['orders'],key=lambda r:r['orderId']))
    return responses


def matched_fills(ack, fills):
    matched = [r for r in fills if (r['symbol'],r['order_id']) == (ack['symbol'],ack['orderId'])]
    require(matched and all(r['side'] == ack['side'] for r in matched)
            and sum(Decimal(r['quantity']) for r in matched) == Decimal(ack['executedQty'])
            and sum(Decimal(r['quote_quantity']) for r in matched) == Decimal(ack['cummulativeQuoteQty']))
    return matched


def private_fills(paths, identity):
    """Check private trade delivery independently of the exchange REST tail."""
    uri = paths.runtime_path('learning-trading/account-evidence.sqlite').as_uri() + '?mode=ro'
    fills, events = {}, {}
    with closing(sqlite3.connect(uri,uri=True)) as db:
        for raw,digest in db.execute("SELECT payload_json,content_sha256 FROM records WHERE kind='EVENT'"):
            item = json.loads(raw)
            require(_digest(item) == digest and item.get('account_identity') == identity
                    and item.get('environment') == 'BINANCE_SPOT_DEMO'
                    and item.get('source_sha256') == _digest(item['data']))
            fill = item['data'].get('fill')
            if fill:
                fill = normalized_fill(fill)
                key = (fill['symbol'],fill['order_id'],fill['trade_id'])
                require(key not in fills or fills[key] == fill)
                fills[key] = fill
                events[key] = item['event_id']
        projection = {}
        for raw,digest in db.execute('SELECT data_json,content_sha256 FROM fills'):
            fill = json.loads(raw)
            require(_digest(fill) == digest)
            key = (fill['symbol'],fill['order_id'],fill['trade_id'])
            require(key not in projection)
            projection[key] = normalized_fill(fill)
    require(fills and fills == projection)
    return fills,sorted(events.values())


def review(paths, client, legacy, ticket, book):
    from .learning_protection import measure
    from .learning_trading import (FOLDER, POLICY, account_risk, inventory_ticket_applies, now_ms,
                                   reconcile_legacy, records, totals)

    require(ticket['source_sha256'] == PREVIOUS_SOURCE and ticket['policy'] == POLICY
            and ticket['start_ms'] <= now_ms() < ticket['expires_ms'] and ticket['inherited_attempts'] == 5
            and ticket['account_identity'] == legacy['account_identity']
            and inventory_ticket_applies(ticket,legacy) and inventory.eligible(legacy,now_ms())
            and not any(paths.runtime_path(folder+'/stop-entries').exists() for folder in ('pilot',FOLDER)))
    elapsed = timer_history(records(paths.runtime_path(FOLDER+'/journal.sqlite')),ticket)
    actions = book.actions()
    responses = acknowledgements(actions)
    require(len(book.outcomes()) == 1)
    outcome = book.outcomes()[0]
    closed_fills, private_events = private_fills(paths,ticket['account_identity'])
    fills = list(closed_fills.values())
    buys = matched_fills(responses['buy-1'],fills)
    sells = matched_fills(responses['sell-1'],fills)
    require(len(buys)+len(sells) == len(fills) == outcome['fills_N']
            and sorted(r['trade_id'] for r in fills) == sorted(outcome['trade_ids']))
    fees = fill_inventory(fills,{r['order_id'] for r in fills})['fees']
    require(fees == outcome['fees'])
    qty = actions['protect-1']['params']['quantity']
    require(Decimal(qty) == Decimal(book.state()['protected_quantity']))
    timing = measure(responses['buy-1'],responses['protect-1'],buys,expected_quantity=qty)
    require(timing['state'] == 'PASS')

    known = inventory._known_fills(paths)
    require(known.keys().isdisjoint(closed_fills))
    full = known | closed_fills
    union = dict(legacy,owned_keys=set(legacy['owned_keys']) | set(book.owned_order_keys()))
    client.sync_clock()
    before,first = inventory._account(client,ticket['account_identity'])
    initial_orders = inventory._open_orders(client)
    sources = inventory._trade_history(client,union,full)
    final_orders = inventory._open_orders(client)
    after,last = inventory._account(client,ticket['account_identity'])
    require(before == after and now_ms() - first['request_started_at_ms'] <= inventory.FRESH_MS)
    balances = inventory._funded(after)
    reconcile_legacy(union,list(full.values()),totals(balances))
    cohort = dict(symbols={SYMBOL},owned_keys=set(book.owned_order_keys()),balances=ticket['opening_balances'])
    reconcile_legacy(cohort,fills,totals(balances))
    peak = max(Decimal(ticket['inherited_peak']),Decimal(book.state()['peak_equity']),book.shared_peak)
    equity = account_risk(client,legacy,balances,peak,last['received_at_ms'])
    require(now_ms() < ticket['expires_ms'])
    return dict(reviewed_cycle=1,timing=timing,decision_to_confirmation_ms=elapsed,
                before=first,after=last,initial_orders=initial_orders,final_orders=final_orders,
                fill_sources=sources,private_fill_events=private_events,known_fills_n=len(full),cohort_fills_n=len(fills),
                reviewed_equity=str(equity),reviewed_peak=str(max(peak,equity)),checked_at_ms=now_ms())
