"""LT-07 exchange fill-to-protection timing for a verified BTCUSDT OCO."""
from copy import deepcopy
import unittest

import _support
from binance_demo_bot.learning_protection import apply_measurement, measure


def receipts():
    buy = dict(symbol='BTCUSDT', side='BUY', type='MARKET', status='FILLED', orderId=4,
               executedQty='.003', fills=[dict(tradeId=2, qty='.002'), dict(tradeId=1, qty='.001')])
    rows = [dict(symbol='BTCUSDT', side='BUY', order_id=4, trade_id=t, quantity=q,
                 exchange_event_time_ms=at) for t, q, at in [(2,'.002',1050), (1,'.001',1000)]]
    legs = [dict(symbol='BTCUSDT', orderId=i, clientOrderId=c, orderListId=5, side='SELL',
                 type=k, status='NEW', origQty='.0029', executedQty='0', transactTime=2000,
                 workingTime=w) for i,c,k,w in [(6,'above','LIMIT_MAKER',2000),(7,'below','STOP_LOSS',-1)]]
    oco = dict(symbol='BTCUSDT', contingencyType='OCO', listOrderStatus='EXECUTING',
               listStatusType='EXEC_STARTED', orderListId=5, transactionTime=2000,
               orders=[{k:r[k] for k in ('symbol','orderId','clientOrderId')} for r in legs],
               orderReports=legs)
    return buy, oco, rows


class LearningProtectionTests(unittest.TestCase):
    def test_earliest_fill_and_latest_native_protection(self):
        buy, oco, rows = receipts()
        oco['orderReports'][0]['workingTime'] = 2005
        result = measure(buy, oco, rows)
        self.assertEqual(result['state'], 'PASS')
        self.assertEqual((result['first_fill_ms'], result['protection_active_ms'],
                          result['unprotected_duration_ms']), (1000, 2005, 1005))
        self.assertEqual(result['trade_ids'], [1,2])
        self.assertEqual(result['leg_order_ids'], [6,7])

    def test_exact_ten_seconds_accepted_and_breach_keeps_exit_supervision(self):
        buy, oco, rows = receipts()
        for end, verdict in [(11000,'PASS'), (11001,'BREACH')]:
            oco['orderReports'][0]['workingTime'] = end
            state = dict(phase='OPEN', origin_ms=500, entry_killed=False)
            apply_measurement(state, {'now_ms':20000}, buy, oco, rows)
            self.assertEqual(state['protection_timing']['state'],verdict)
            self.assertEqual(state['unprotected_duration_ms'],end-1000)
            self.assertEqual(state['decision_to_confirmation_ms'],19500)
            self.assertEqual(state['entry_killed'],verdict=='BREACH')
            self.assertEqual(state['phase'],'OPEN')

    def test_unbound_or_incomplete_evidence_is_unknown(self):
        for change in (
            lambda b,o,f: f.pop(), lambda b,o,f: f.append(deepcopy(f[0])),
            lambda b,o,f: f[0].update(side='SELL'), lambda b,o,f: f[0].update(symbol='ETHUSDT'),
            lambda b,o,f: f[0].update(order_id=9), lambda b,o,f: f[0].update(trade_id=9),
            lambda b,o,f: b.update(executedQty='1'), lambda b,o,f: b['fills'][0].update(qty='2'),
            lambda b,o,f: f[0].pop('exchange_event_time_ms'),
            lambda b,o,f: f[0].update(exchange_event_time_ms=2100),
            lambda b,o,f: o.update(symbol='ETHUSDT'), lambda b,o,f: o.update(listOrderStatus='ALL_DONE'),
            lambda b,o,f: o.update(transactionTime=False),
            lambda b,o,f: o['orders'][0].update(clientOrderId='foreign'),
            lambda b,o,f: o['orderReports'][0].update(orderId=7),
            lambda b,o,f: o['orderReports'][0].update(orderListId=6),
            lambda b,o,f: o['orderReports'][1].update(origQty='.0031'),
            lambda b,o,f: o['orderReports'][0].update(status='CANCELED'),
            lambda b,o,f: o['orderReports'][1].pop('transactTime'),
            lambda b,o,f: o['orderReports'][0].update(workingTime=-1),
        ):
            with self.subTest(change=change):
                buy, oco, fills = receipts()
                change(buy,oco,fills)
                state = dict(phase='OPEN', origin_ms=500, entry_killed=False)
                apply_measurement(state,{'now_ms':3000},buy,oco,fills)
                self.assertEqual(state['protection_timing']['state'],'UNKNOWN')
                self.assertIsNone(state['unprotected_duration_ms'])
                self.assertTrue(state['entry_killed'])
                self.assertEqual(state['phase'],'OPEN')
