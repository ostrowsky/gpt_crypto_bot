"""Measure exposure from native BUY trades to acceptance of both protective legs."""
from decimal import Decimal, InvalidOperation


def _require(condition):
    if not condition:
        raise ValueError('inconsistent exchange evidence')


def _integer(value, minimum):
    _require(type(value) is int and value >= minimum)
    return value


def _quantity(value):
    _require(isinstance(value, (str, Decimal)))
    value = Decimal(value)
    _require(value.is_finite() and value > 0)
    return value


def measure(buy_response, protect_response, buys, *, expected_quantity=None):
    """Both responses belong to the submitted BUY/OCO; buys are owned REST fills."""
    unknown = dict(state='UNKNOWN', unprotected_duration_ms=None, first_fill_ms=None,
                   protection_active_ms=None, buy_order_id=None, order_list_id=None,
                   leg_order_ids=[], trade_ids=[])
    try:
        buy, oco = buy_response, protect_response
        symbol = buy['symbol']
        _require(symbol == 'BTCUSDT' and buy['type'] == 'MARKET' and buy['side'] == 'BUY'
                 and buy['status'] in ('FILLED', 'PARTIALLY_FILLED'))
        buy_id = _integer(buy['orderId'], 0)
        native_fills = {_integer(r['tradeId'], 0): _quantity(r['qty']) for r in buy['fills']}
        _require(native_fills and len(native_fills) == len(buy['fills']))
        quantities, times = {}, []
        for r in buys:
            _require(r['symbol'] == symbol and r['side'] == 'BUY' and _integer(r['order_id'], 0) == buy_id)
            trade_id = _integer(r['trade_id'], 0)
            _require(trade_id not in quantities)
            quantities[trade_id] = _quantity(r['quantity'])
            times.append(_integer(r['exchange_event_time_ms'], 1))
        _require(quantities == native_fills and sum(quantities.values()) == _quantity(buy['executedQty']))

        list_id = _integer(oco['orderListId'], 0)
        accepted = _integer(oco['transactionTime'], 1)
        _require(oco['symbol'] == symbol and oco['contingencyType'] == 'OCO'
                 and oco['listOrderStatus'] == 'EXECUTING' and oco['listStatusType'] == 'EXEC_STARTED'
                 and accepted >= max(times))
        _require(len(oco['orders']) == len(oco['orderReports']) == 2)
        order_ids = {}
        for order in oco['orders']:
            _require(order['symbol'] == symbol and isinstance(order['clientOrderId'], str) and order['clientOrderId'])
            order_ids[_integer(order['orderId'], 0)] = order['clientOrderId']
        _require(len(order_ids) == len(set(order_ids.values())) == 2 and buy_id not in order_ids)
        reports = oco['orderReports']
        _require({_integer(r['orderId'], 0) for r in reports} == set(order_ids))
        _require({r['type'] for r in reports} == {'LIMIT_MAKER', 'STOP_LOSS'})
        protected = _quantity(reports[0]['origQty'])
        if expected_quantity is not None:
            _require(protected == _quantity(expected_quantity))
        active = accepted
        for r in reports:
            _require(r['symbol'] == symbol and r['side'] == 'SELL' and r['status'] == 'NEW'
                     and _integer(r['orderListId'], 0) == list_id and r['clientOrderId'] == order_ids[r['orderId']]
                     and _quantity(r['origQty']) == protected and Decimal(r['executedQty']) == 0
                     and _integer(r['transactTime'], 1) == accepted)
            working = _integer(r['workingTime'], -1)
            # A conditional stop accepted by the engine is armed before it enters the matching book.
            if r['type'] == 'STOP_LOSS' and working == -1:
                continue
            _require(working >= accepted)
            active = max(active, working)
    except (KeyError, TypeError, ValueError, InvalidOperation):
        return unknown
    first_fill = min(times)
    duration = active - first_fill
    return dict(state='PASS' if duration <= 10000 else 'BREACH', unprotected_duration_ms=duration,
                first_fill_ms=first_fill, protection_active_ms=active, buy_order_id=buy_id,
                order_list_id=list_id, leg_order_ids=sorted(order_ids), trade_ids=sorted(quantities))


def apply_measurement(state, snapshot, buy_response, protect_response, buys):
    proof = measure(buy_response, protect_response, buys, expected_quantity=state.get('protected_quantity'))
    state.update(protection_timing=proof, unprotected_duration_ms=proof['unprotected_duration_ms'],
                 decision_to_confirmation_ms=snapshot['now_ms'] - state['origin_ms'])
    if proof['state'] != 'PASS':
        reason = 'UNPROTECTED_DEADLINE_BREACH' if proof['state'] == 'BREACH' else 'UNPROTECTED_TIMING_UNKNOWN'
        state.update(entry_killed=True, reason=reason)
