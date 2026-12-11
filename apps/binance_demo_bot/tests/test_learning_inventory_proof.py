import json
import sqlite3
import tempfile
import unittest
from copy import deepcopy
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from binance_demo_bot.adapter import AdapterError, _sha
from binance_demo_bot.journal import _digest
from binance_demo_bot import learning_inventory_proof as proof


DAY = 86_400_000
NOW = 10 * DAY
ORIGIN = 2 * DAY
SYMBOL = '1000SATSUSDT'
UID = 'a' * 64
ORDER = dict(symbol='BTCUSDT', order_id=22, status='FILLED', time_ms=ORIGIN - 1500,
             executed_quantity='0.3', cumulative_quote_quantity='30', side='BUY')
FILL = dict(symbol='BTCUSDT', trade_id=30, order_id=22, order_list_id=-1,
            quantity='0.3', price='100', quote_quantity='30', commission_quantity='0.001',
            commission_asset='BTC', side='BUY', ownership='UNATTRIBUTED', is_maker=False,
            exchange_event_time_ms=ORIGIN - 1000)


def legacy_case():
    params = dict(side='BUY', type='MARKET', symbol=SYMBOL, quoteOrderQty='30',
                  newClientOrderId='bq_5470cc3a33efde33613779175ffded4e', newOrderRespType='FULL')
    return dict(account_identity=UID, opening_sha256='b' * 64, tip='c' * 64,
                expires_ms=ORIGIN + 10000, attempts=5, symbols={SYMBOL,'BTCUSDT'},
                owned_keys={('BTCUSDT', 22)}, state=dict(phase='RECOVERY_REQUIRED',
                origin_ms=ORIGIN, recovery_phase='BUY_PENDING',symbol=SYMBOL,
                cycles=5,entry_killed=True,base_asset='1000SATS'),
                balances={'USDT': {'free':'100','locked':'0'}},
                unresolved={'buy-5': dict(action='buy-5',method='POST',path='/api/v3/order',params=params)})


class FakeClient:
    def __init__(self):
        self.clock = NOW - 1000
        self.rows = [dict(asset=a,free=f,locked='0') for a,f in
                     [('USDT','70'),('BTC','0.299'),('1000SATS','0')]]
        self.orders = []
        self.lists = []
        self.windows = {SYMBOL:[], 'BTCUSDT':[deepcopy(ORDER)]}
        self.fills = {SYMBOL:[], 'BTCUSDT':[deepcopy(FILL)]}
        self.uid = UID
        self.saturated = False
        self.tail = True
        self.account_reads = 0
        self.on_second = None

    def obs(self,endpoint,data):
        self.clock += 2
        return dict(source_endpoint='/api/v3/'+endpoint, source_method='GET',
                    environment='BINANCE_SPOT_DEMO', data=deepcopy(data),
                    request_started_at_ms=self.clock-1, received_at_ms=self.clock,
                    audit_end_event_id=format(self.clock, '032x'),source_sha256=_sha(data))

    def sync_clock(self):
        pass

    def read_account(self):
        self.account_reads += 1
        if self.account_reads == 2 and self.on_second:
            self.on_second()
        return self.obs('account',dict(balances=self.rows,account_identity=self.uid,
                                        can_trade=True, permissions=['SPOT']))

    def read_open_orders(self):
        return self.obs('openOrders',self.orders)

    def read_open_order_lists(self):
        return self.obs('openOrderList',self.lists)

    def read_order_window(self,symbol,start_ms,end_ms):
        return dict(self.obs('allOrders',self.windows[symbol]),symbol=symbol,
                    start_ms=start_ms,end_ms=end_ms,saturated=self.saturated)

    def recover_fills(self,symbol,*,from_id):
        obs = self.obs('myTrades',self.fills[symbol])
        return dict(obs,symbol=symbol,tail_exhausted=self.tail,starting_from_id=from_id,
                    page_observations=[obs])


class InventoryProofTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root/'pilot').mkdir()
        with closing(sqlite3.connect(self.runtime_path('pilot/account-evidence.sqlite'))) as db:
            db.execute('CREATE TABLE fills(data_json TEXT,content_sha256 TEXT)')
            db.execute('INSERT INTO fills VALUES (?,?)',(json.dumps(FILL),_digest(FILL)))
            db.commit()
        self.client = FakeClient()
        self.legacy = legacy_case()
        clock = patch.object(proof,'now_ms',return_value=NOW)
        clock.start()
        self.addCleanup(clock.stop)

    def runtime_path(self,name):
        return self.root/name

    def test_eligible_applies_only_to_original_buy(self):
        self.assertTrue(proof.eligible(self.legacy,NOW))
        self.assertFalse(proof.eligible({},NOW))
        self.assertFalse(proof.eligible(self.legacy,self.legacy['expires_ms']+DAY-1))
        for path,value in [
            (('state','phase'),'IDLE'),(('state','recovery_phase'),'OPEN'),
            (('attempts',),4),(('opening_sha256',),None), (('tip',),''),
            (('unresolved','buy-5','params','newClientOrderId'),'other'),
            (('unresolved','buy-5','params','quoteOrderQty'),'31'),
            (('unresolved','buy-5','params','side'),'SELL'),
            (('unresolved','sell-4'),{})]:
            old = deepcopy(self.legacy)
            node=old
            for key in path[:-1]:
                node=node[key]
            node[path[-1]]=value
            with self.subTest(path=path):
                self.assertFalse(proof.eligible(old,NOW))

    def test_valid_window_preserves_unknown_and_source_times(self):
        balances,at,cert=proof.prove(self,self.client,self.legacy)
        self.assertEqual('0.299',balances['BTC']['free'])
        self.assertLessEqual(at,NOW)
        self.assertEqual((cert['scope'],cert['historical_outcome'],cert['legacy_tip']),
                         ('AS_OF_SPOT_INVENTORY','UNKNOWN',self.legacy['tip']))
        self.assertGreaterEqual(self.client.account_reads,2)
        self.assertIn('source_sha256',json.dumps(cert))
        self.assertIn('audit_end_event_id',json.dumps(cert))

    def test_current_requires_explicit_zero_and_empty_global_orders(self):
        for field,value in [('rows',self.client.rows[:-1]),('orders',[{}]),('lists',[{}]),
                            ('uid','different'),('clock',NOW-120000)]:
            client=FakeClient()
            setattr(client,field,value)
            with self.subTest(field=field), self.assertRaises(AdapterError):
                proof.confirm_current(client,UID)
        for field in ('free','locked'):
            client=FakeClient()
            client.rows[-1][field]='1'
            with self.subTest(field=field), self.assertRaises(AdapterError):
                proof.confirm_current(client,UID)

    def test_rejects_missing_control_or_history_ownership_or_fee(self):
        for mode in ('partial','saturated','foreign_order','missing_control','wrong_control_amount',
                     'wrong_control_id','different_fee','missing_fill','changed_balance','bracket_changed'):
            client=FakeClient()
            if mode=='partial': client.tail=False
            if mode=='saturated': client.saturated=True
            if mode=='foreign_order': client.windows[SYMBOL]=[ORDER]
            if mode=='missing_control': client.windows['BTCUSDT']=[]
            if mode=='wrong_control_amount': client.windows['BTCUSDT'][0]['executed_quantity']='0.9'
            if mode=='wrong_control_id': client.windows['BTCUSDT'][0]['order_id']=23
            if mode=='different_fee': client.fills['BTCUSDT'][0]['commission_asset']='USDT'
            if mode=='missing_fill': client.fills['BTCUSDT']=[]
            if mode=='changed_balance': client.rows[0]['free']='80'
            if mode=='bracket_changed': client.on_second=lambda: client.rows[-1].update(free='1')
            with self.subTest(mode=mode), self.assertRaises(AdapterError):
                proof.prove(self,client,self.legacy)
