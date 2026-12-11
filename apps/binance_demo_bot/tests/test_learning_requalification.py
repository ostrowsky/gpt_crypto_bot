import unittest
from copy import deepcopy

from binance_demo_bot import learning_requalification as rq
from binance_demo_bot.adapter import AdapterError


def event(operation, **value):
    return dict(operation=operation,value=value)


class TimerReviewTests(unittest.TestCase):
    def setUp(self):
        self.ticket = dict(admission_id='demo',policy='btc15m-execution-sample-v1')
        self.outcome = dict(cycle=1, state='CLOSED', symbol='BTCUSDT', source_kind='ACTUAL_DEMO',
                            admission_id='demo', policy=self.ticket['policy'], technical_probe=True,
                            private_delivery_matched=True, exit_reason='PROBE_TIME')
        self.rows = [event('BIND',admission=self.ticket,mode='LEARNING_COLLECTION'),
                     event('STATE',phase='BUY_PENDING',entry_killed=False,reason=None),
                     event('DECISION',action='BUY',admission_id='demo',policy=self.ticket['policy']),
                     event('DECISION',action='SHARED_RISK',peak='100'),
                     event('STATE',phase='PROTECTION_PENDING',entry_killed=False,reason=None),
                     event('STATE',phase='OPEN',entry_killed=True,reason='UNPROTECTED_DEADLINE_BREACH',
                           unprotected_duration_ms=10100),
                     event('OUTCOME',**self.outcome),
                     event('STATE',phase='IDLE',entry_killed=True,reason='PROBE_TIME',qualified=True,
                           unprotected_duration_ms=10100),
                     event('DECISION',action='WAIT',reason='ENTRY_GUARD')]
        for row in self.rows:
            if row['operation']=='STATE':
                row['value'].update(cycles=1,symbol='BTCUSDT')

    def test_only_original_timer_path_can_be_requalified(self):
        self.assertEqual(rq.timer_history(self.rows,self.ticket),10100)
        for idx,field,value in [(2,'action','SELL'),(2,'admission_id','other'),(5,'reason','RISK_LIMIT'),
                                (5,'unprotected_duration_ms',9000),(6,'private_delivery_matched',False),
                                (7,'qualified',False),(7,'cycles',2),(8,'reason','REVOKED')]:
            rows=deepcopy(self.rows)
            rows[idx]['value'][field]=value
            with self.subTest(idx=idx,field=field),self.assertRaises(AdapterError):
                rq.timer_history(rows,self.ticket)

    def test_any_second_entry_or_requalification_fails(self):
        for row in [self.rows[2],self.rows[0],self.rows[6],event('DECISION',action='TIMER_REQUALIFIED'),
                    event('UNKNOWN',action='buy-1'),event('STATE',phase='HALTED',symbol='BTCUSDT',cycles=1)]:
            with self.subTest(row=row),self.assertRaises(AdapterError):
                rq.timer_history([*self.rows,row],self.ticket)

    def test_require_entry_exit_and_matching_cancelled_legs(self):
        def ack(**value):
            return dict(state='ACKNOWLEDGED',response=dict(symbol='BTCUSDT',**value))
        legs=[{'orderId':10,'symbol':'BTCUSDT'},{'orderId':11,'symbol':'BTCUSDT'}]
        actions={'buy-1':ack(side='BUY',status='FILLED',orderId=1),
                 'protect-1':ack(orderListId=7,orders=legs),
                 'sell-1':ack(side='SELL',status='FILLED',orderId=2),
                 'cancel-1':ack(orderListId=7,orders=legs,listOrderStatus='ALL_DONE')}
        self.assertEqual(set(rq.acknowledgements(actions)),set(actions))
        for path,value in [(('buy-1','state'),'QUERY_REQUIRED'),(('sell-1','response','status'),'NEW'),
                           (('cancel-1','response','orderListId'),8),(('cancel-1','response','orders'),[])]:
            edited=deepcopy(actions)
            item=edited
            for key in path[:-1]:
                item=item[key]
            item[path[-1]]=value
            with self.subTest(path=path),self.assertRaises(AdapterError):
                rq.acknowledgements(edited)

    def test_fill_economics_must_equal_ack(self):
        ack=dict(symbol='BTCUSDT',orderId=1,side='BUY',executedQty='0.5',cummulativeQuoteQty='10')
        fills=[dict(symbol='BTCUSDT',order_id=1,side='BUY',quantity='0.5',quote_quantity='10')]
        self.assertEqual(rq.matched_fills(ack,fills),fills)
        for key,value in [('symbol','ETHUSDT'),('quote_quantity','9.99'),('order_id',2),('side','SELL')]:
            with self.subTest(key=key),self.assertRaises(AdapterError):
                rq.matched_fills(ack,[dict(fills[0],**{key:value})])
