"""Learning collection contracts; all prices, identities and fills are synthetic."""
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import _support
from binance_demo_bot.adapter import AdapterError
from binance_demo_bot.isolation import AppPaths
from test_pilot_service import Exchange


class LearningTradesTests(unittest.TestCase):
    def test_one_timer_amendment_preserves_attempts_cadence_and_later_stop_on_restart(self):
        from unittest.mock import patch
        with patch.object(self.mode,'policy_source',return_value='1'*64):
            self.ticket=self.mode.make_ticket(self.legacy,self.start,self.seed,'d'*64)
        self.legacy['attempts']=3
        with closing(self.book()) as book:
            state=dict(phase='IDLE',cycles=1,entry_killed=True,qualified=True,
                       reason='PROBE_TIME',next_entry_ms=self.start+10_800_000)
            book.save_state(state)
            proof={'timing':{'state':'PASS'},'reviewed_cycle':1,'reviewed_peak':'100.4'}
            with patch.object(self.mode,'policy_source',return_value='2'*64):
                book.qualify_timer(proof)
                self.assertEqual(book.active_source(),'2'*64)
                self.assertEqual(book.shared_peak,Decimal('100.4'))
                self.assertFalse(book.state()['entry_killed'])
                self.assertEqual(book.state()['next_entry_ms'],state['next_entry_ms'])
                self.assertEqual(book.state()['cycles'],1)
                book.save_state(dict(state,reason='NEW_PROTECTION_FAILURE'))
        with closing(self.book()) as reopened:
            self.assertTrue(reopened.state()['entry_killed'])
            self.assertEqual(reopened.state()['reason'],'NEW_PROTECTION_FAILURE')
            self.assertEqual(reopened.active_source(),'2'*64)
            with self.assertRaisesRegex(AdapterError,'ALREADY_REQUALIFIED'):
                reopened.qualify_timer(proof)
            self.assertEqual(self.mode.read_ticket(self.paths),self.ticket)

    def test_disallow_requalification_of_open_expired_or_changed_parent(self):
        from unittest.mock import Mock,patch
        now=self.mode.now_ms()
        for change in ('open','source','expired','stop','parent','reference'):
            with self.subTest(change=change),TemporaryDirectory(dir=self.fixture_dir) as folder:
                self.paths=AppPaths(Path(folder))
                start=now-self.mode.DAY_MS-1 if change=='expired' else now
                old='9'*64 if change=='source' else self.mode.timer_review.PREVIOUS_SOURCE
                with patch.object(self.mode,'policy_source',return_value=old):
                    self.ticket=self.mode.make_ticket(self.legacy,start,self.seed,'d'*64)
                with closing(self.book()) as book:
                    book.save_state(dict(phase='OPEN' if change=='open' else 'IDLE',cycles=1,
                                         entry_killed=True,reason='PROBE_TIME',qualified=True))
                if change=='stop':
                    self.paths.runtime_path('learning-trading/stop-entries').touch()
                legacy=dict(self.legacy,tip='x' if change=='parent' else self.legacy['tip'])
                history={'history_sha256':'f'*64 if change=='reference' else 'd'*64}
                with patch.object(self.mode.timer_review,'review') as review:
                    with self.assertRaises(AdapterError):
                        self.mode.requalify(self.paths,Mock(),legacy,self.ticket,history)
                    review.assert_not_called()

    def test_requalification_is_idempotent_and_keeps_original_ticket_and_cadence(self):
        from unittest.mock import Mock,patch
        now=self.mode.now_ms()
        with patch.object(self.mode,'policy_source',return_value=self.mode.timer_review.PREVIOUS_SOURCE):
            self.ticket=self.mode.make_ticket(self.legacy,now,self.seed,'d'*64)
        with closing(self.book()) as book:
            book.save_state(dict(phase='IDLE',cycles=1,entry_killed=True,reason='PROBE_TIME',
                                 qualified=True,next_entry_ms=now+10_800_000))
        history={'history_sha256':'d'*64}
        with patch.object(self.mode.timer_review,'review',return_value={
                'timing':{'state':'PASS'},'reviewed_cycle':1,'reviewed_peak':'100'}) as review:
            first=self.mode.requalify(self.paths,Mock(),self.legacy,self.ticket,history)
            second=self.mode.requalify(self.paths,Mock(),self.legacy,self.ticket,history)
        self.assertEqual(first,second)
        self.assertEqual(review.call_count,1)
        self.assertEqual(self.mode.read_ticket(self.paths)['expires_ms'],now+self.mode.DAY_MS)
        self.assertEqual(self.mode.admission_status(self.paths,self.legacy,now+1000,'run')['blockers'],[])

    def test_qualified_current_inventory_survives_restart_with_historical_unknown(self):
        from unittest.mock import Mock, patch
        current=self.mode.now_ms()
        proof={'scope':'AS_OF_SPOT_INVENTORY','historical_outcome':'UNKNOWN','legacy_tip':self.legacy['tip']}
        self.legacy.update(unresolved={'buy-5':{'method':'POST','path':'/api/v3/order',
                                        'params':{'side':'BUY','quoteOrderQty':'30'}}},attempts=5)
        self.legacy['state']['phase']='RECOVERY_REQUIRED'
        client=Mock()
        with patch.object(self.mode.inventory_proof,'eligible',return_value=True), \
             patch.object(self.mode.inventory_proof,'prove',return_value=(self.seed,current,proof)) as prove:
            self.assertFalse(self.mode.admission_status(self.paths,self.legacy,current,'admit')['can_register'])
            ticket=self.mode.register(self.paths,client,self.legacy,{'history_sha256':'d'*64})
            prove.assert_called_once_with(self.paths,client,self.legacy)
            self.assertEqual(ticket['inventory_proof'],proof)
            self.assertEqual(ticket['inherited_attempts'],5)
            self.assertEqual(ticket,self.mode.read_ticket(self.paths))
            result=self.mode.admission_status(self.paths,self.legacy,current+1000,'run')
            self.assertEqual(result['blockers'],[])
            self.assertEqual(result['unresolved_actions'],['buy-5'])
            self.assertEqual(result['reserved_quote_usdt'],'30')
            self.assertEqual(result['legacy_exposure_basis'],'TICKET_REQUIRES_FRESH_SPOT_CHECK')
            self.legacy['tip']='f'*64
            self.assertIn('LEARNING_PARENT_CHANGED',
                          self.mode.admission_status(self.paths,self.legacy,current+1000,'run')['blockers'])

    def test_failed_inventory_proof_cannot_grant_or_mint_ticket(self):
        from unittest.mock import Mock, patch
        self.legacy.update(unresolved={'buy-5':{'method':'POST','path':'/api/v3/order',
                                        'params':{'side':'BUY','quoteOrderQty':'30'}}},attempts=5)
        self.legacy['state']['phase']='RECOVERY_REQUIRED'
        with patch.object(self.mode.inventory_proof,'eligible',return_value=True), \
             patch.object(self.mode.inventory_proof,'prove',side_effect=AdapterError('STALE_OBSERVATION')):
            with self.assertRaisesRegex(AdapterError,'STALE_OBSERVATION'):
                self.mode.register(self.paths,Mock(),self.legacy,{'history_sha256':'d'*64})
            self.assertIsNone(self.mode.read_ticket(self.paths))

    def test_admitted_legacy_exception_rechecks_exchange_before_an_actual_buy(self):
        from contextlib import ExitStack
        from unittest.mock import Mock, patch
        self.start=self.exchange.now=self.mode.now_ms()
        self.legacy['state']['phase']='RECOVERY_REQUIRED'
        self.legacy.update(unresolved={'buy-5':{'method':'POST','path':'/api/v3/order',
                              'params':{'side':'BUY','quoteOrderQty':'30'}}},attempts=5)
        proof={'scope':'AS_OF_SPOT_INVENTORY','historical_outcome':'UNKNOWN','legacy_tip':self.legacy['tip']}
        self.ticket=self.mode.make_ticket(self.legacy,self.start,self.seed,'d'*64,inventory=proof)
        with closing(self.book()):
            pass
        self.exchange.close=lambda:None
        reader=Mock()
        reader.health.return_value={'transport_healthy':True}
        client=Mock()
        with ExitStack() as stack:
            for name,value in [('LearningGateway',self.exchange),('PrivateEventReader',reader),
                               ('AccountEvidenceStore',Mock())]:
                stack.enter_context(patch.object(self.mode,name,return_value=value))
            stack.enter_context(patch.object(self.mode.inventory_proof,'eligible',return_value=True))
            recheck=stack.enter_context(patch.object(self.mode.inventory_proof,'confirm_current',
                                               side_effect=AdapterError('CURRENT_BALANCE_CHANGED')))
            status=self.mode.execute(self.paths,client,self.legacy,self.ticket,stack,True)
            recheck.assert_called_once_with(client,self.legacy['account_identity'])
            self.assertEqual(status['reason'],'CURRENT_BALANCE_CHANGED')
            self.assertFalse(self.exchange.calls)

    def setUp(self):
        from binance_demo_bot import learning_trading
        self.mode = learning_trading
        self.fixture_dir = Path(__file__).resolve().parents[1]/'.runtime'/'unit-fixtures'
        self.fixture_dir.mkdir(parents=True, exist_ok=True)
        self.temp = TemporaryDirectory(dir=self.fixture_dir)
        self.addCleanup(self.temp.cleanup)
        self.paths = AppPaths(Path(self.temp.name))
        self.exchange = Exchange()
        self.start = self.exchange.now
        self.seed = {'USDT': {'free': '100', 'locked': '0'}}
        self.legacy = dict(account_identity='a'*64, opening_sha256='c'*64,
                           tip='b'*64, expires_ms=1900, attempts=2, unresolved={},
                           state={'phase':'FINISHED', 'peak_equity':'100'}, balances=self.seed,
                           owned_keys=set(), symbols=set())
        self.ticket = self.mode.make_ticket(self.legacy, self.start, self.seed, 'd'*64)

    def book(self, guard=lambda: None):
        return self.mode.LearningBook(self.paths, self.ticket, before_buy=guard,
                                      clock_ms=lambda: self.exchange.now)

    def test_independent_admission_namespace_and_restart(self):
        self.assertIsNone(self.mode.read_ticket(self.paths))
        with closing(self.book()) as journal:
            order_id = journal.client_id('buy-1')
            self.assertEqual(self.mode.read_ticket(self.paths), self.ticket)
            self.assertEqual(journal._binding['mode'], 'LEARNING_COLLECTION')
            self.assertTrue(journal._audit.path.is_relative_to(self.paths.runtime_path('learning-trading')))
        with closing(self.book()) as reopened:
            self.assertEqual(order_id, reopened.client_id('buy-1'))
        self.ticket = dict(self.ticket, expires_ms=self.ticket['expires_ms']+1)
        with self.assertRaises((AdapterError,ValueError)):
            self.book()

    def test_unresolved_legacy_buy_reserves_full_requested_quote(self):
        self.legacy['unresolved'] = {'buy-5':{'method':'POST','path':'/api/v3/order',
                                    'params':{'side':'BUY','quoteOrderQty':'30'}}}
        view=self.mode.legacy_review(self.legacy,self.start)
        self.assertEqual(view['reserved_quote_usdt'],'30')
        self.assertIn('LEGACY_POSITION_SLOT_RESERVED',view['blockers'])
        self.legacy['unresolved']['buy-5']['params']={}
        self.assertIsNone(self.mode.legacy_review(self.legacy,self.start)['reserved_quote_usdt'])

    def test_cash_drawdown_dust_and_carry_checked_together(self):
        for cash, base, peak in [('98.9','0','100'), ('100','0','101'), ('100','0.025','100')]:
            with self.subTest(cash=cash,base=base,peak=peak), self.assertRaises(AdapterError):
                self.mode.check_risk(self.seed,{'USDT':cash,'BTC':base},{'BTC':('100','101')},peak)
        self.mode.check_risk(self.seed,{'USDT':'99.6','BTC':'0.004'},{'BTC':('100','101')},'100')

    def test_two_closed_cycles_capture_distinct_fills_and_fees(self):
        with closing(self.book()) as journal:
            service=self.mode.LearningService(journal,self.exchange)
            for number in (1,2):
                self.assertEqual(service.tick()['phase'],'OPEN')
                self.exchange.now+=910000
                self.assertEqual(service.tick()['phase'],'IDLE')
                self.exchange.now+=10800000
            a,b=journal.outcomes()
            self.assertEqual(a['fills_N'],2)
            self.assertEqual(b['fills_N'],2)
            self.assertTrue(set(a['trade_ids']).isdisjoint(b['trade_ids']))
            self.assertEqual(Decimal(b['fees']['USDT']),Decimal(self.exchange.rows[-1]['commission_quantity']))
            self.assertEqual(a['admission_id'],b['admission_id'])
            self.assertFalse(b['daily_objective_eligible'])
            self.assertLessEqual(b['feature_available_at_ms'],b['origin_ms'])
            self.assertEqual(b['source_kind'],'ACTUAL_DEMO')

    def test_unsent_buy_denied_but_existing_exit_survives_revocation(self):
        blocked=False
        def guard():
            if blocked: raise AdapterError('LEARNING_REVOKED')
        with closing(self.book(guard)) as journal:
            service=self.mode.LearningService(journal,self.exchange)
            self.assertEqual(service.tick()['phase'],'OPEN')
            blocked=True
            self.exchange.now+=61000
            self.assertEqual(service.tick()['phase'],'IDLE')
            old=len(self.exchange.calls)
            self.exchange.now+=10800000
            state=service.tick()
            self.assertEqual(len(self.exchange.calls),old)
            self.assertEqual(state['phase'],'HALTED')
            self.assertEqual(state['reason'],'LEARNING_REVOKED')

    def test_expired_ticket_and_prior_attempts_cannot_buy(self):
        for which in ('expiry','attempts'):
            with self.subTest(which=which), TemporaryDirectory(dir=self.fixture_dir) as temp:
                self.paths=AppPaths(Path(temp))
                self.exchange=Exchange()
                self.legacy['attempts']=8 if which=='attempts' else 0
                self.ticket=self.mode.make_ticket(self.legacy,self.start,self.seed,'d'*64)
                if which=='expiry':self.exchange.now=self.ticket['expires_ms']
                with closing(self.book()) as journal:
                    self.mode.LearningService(journal,self.exchange).tick()
                    self.assertFalse(self.exchange.calls)

    def test_unknown_buy_is_not_resent_after_restart(self):
        self.exchange.unknown_buy=True
        with closing(self.book()) as journal:
            self.assertEqual(self.mode.LearningService(journal,self.exchange).tick()['phase'],'RECOVERY_REQUIRED')
        with closing(self.book()) as journal:
            self.assertEqual(journal.actions()['buy-1']['state'],'QUERY_REQUIRED')
            self.mode.LearningService(journal,self.exchange).recover_once()
            buys=[p for _,_,p in self.exchange.calls if p.get('side')=='BUY']
            self.assertEqual(len(buys),1)

    def test_check_and_run_without_ticket_cannot_create_ticket(self):
        from unittest.mock import Mock
        self.legacy['unresolved']={'buy-5':{'method':'POST','path':'/api/v3/order',
                                            'params':{'side':'BUY','quoteOrderQty':'30'}}}
        for operation in ('check','admit','run'):
            result=self.mode.admission_status(self.paths,self.legacy,self.start,operation)
            self.assertFalse(result['can_register'])
            self.assertIn('LEGACY_POSITION_SLOT_RESERVED',result['blockers'])
        client=Mock()
        with self.assertRaisesRegex(AdapterError,'LEGACY_POSITION_SLOT_RESERVED'):
            self.mode.register(self.paths,client,self.legacy,{'history_sha256':'d'*64})
        self.assertFalse(client.mock_calls)
        self.assertIsNone(self.mode.read_ticket(self.paths))
        self.legacy['unresolved']={}
        result=self.mode.admission_status(self.paths,self.legacy,self.start,'run')
        self.assertIn('LEARNING_TICKET_REQUIRED',result['blockers'])
        self.assertFalse(result['can_register'])

    def test_closed_bar_requires_close_before_request_and_clock_margin(self):
        bars=[[0,0,0,0,0,0,end] for end in (99,100,350,370)]
        selected=self.mode.LearningGateway.closed_bars(bars,{'request_started_at_ms':350},400)
        self.assertEqual([r[6] for r in selected],[99])

    def test_unattributed_fill_or_balance_disagrees_at_admission(self):
        with self.assertRaises(AdapterError):
            self.mode.reconcile_legacy(self.legacy,[],{'USDT':'99'})
        self.exchange.mutate('POST','/api/v3/order',dict(side='BUY',quoteOrderQty='30',newClientOrderId='test'))
        with self.assertRaises(AdapterError):
            self.mode.reconcile_legacy(self.legacy,self.exchange.rows,{'USDT':'100'})
        self.mode.reconcile_legacy(self.legacy,[],{'USDT':'100'})

    def test_inherited_budget_exhaustion_finishes_without_phantom_buy(self):
        self.legacy['attempts']=7
        self.ticket=self.mode.make_ticket(self.legacy,self.start,self.seed,'d'*64)
        with closing(self.book()) as book:
            service=self.mode.LearningService(book,self.exchange)
            service.tick()
            self.exchange.now+=61000
            service.tick()
            self.exchange.now+=10800000
            state=service.tick()
            self.assertEqual(state['phase'],'FINISHED')
            self.assertEqual(state['cycles'],1)
            self.assertNotIn('buy-2',book.actions())

    def test_ticket_check_detects_corruption_after_binding(self):
        import sqlite3
        with closing(self.book()) as book:
            book.decision({'action':'WAIT'})
        with closing(sqlite3.connect(self.paths.runtime_path(self.mode.LearningBook.journal_database))) as db:
            db.execute('DROP TRIGGER immutable_records_UPDATE')
            db.execute("UPDATE records SET content_sha256='bad' WHERE seq=(SELECT max(seq) FROM records)")
            db.commit()
        with self.assertRaises(AdapterError):
            self.mode.read_ticket(self.paths)

    def test_missing_journal_with_previous_worker_state_cannot_reseed(self):
        status=self.paths.runtime_path('learning-trading/status.json')
        status.parent.mkdir(parents=True)
        status.write_text('{}')
        with self.assertRaisesRegex(AdapterError,'LEARNING_JOURNAL_MISSING'):
            self.mode.read_ticket(self.paths)

    def test_fresh_native_admission_persists_opening_and_peak(self):
        from unittest.mock import Mock
        import time
        def observed():
            return {'received_at_ms':time.time_ns()//1000000,
                    'data':{'account_identity':self.legacy['account_identity'],'can_trade':True,
                            'balances':[{'asset':'USDT','free':Decimal('100.7'),'locked':Decimal(0)}]}}
        client=Mock()
        client.read_account.side_effect=observed
        client.read_open_orders.return_value=client.read_open_order_lists.return_value={'data':[]}
        # Sell-side proceeds from a previously closed, fully-owned round trip.
        self.legacy['symbols']={'BTCUSDT'}
        self.legacy['owned_keys']={('BTCUSDT',11),('BTCUSDT',12)}
        def fill(order,side,quote):
            return dict(symbol='BTCUSDT',trade_id=order,order_id=order,side=side,
                        quantity='1',quote_quantity=quote,commission_quantity='0',commission_asset='USDT')
        client.recover_fills.return_value={'tail_exhausted':True,
                                          'data':[fill(11,'BUY','10'),fill(12,'SELL','10.7')]}
        ticket=self.mode.register(self.paths,client,self.legacy,{'history_sha256':'d'*64})
        self.assertEqual(ticket,self.mode.read_ticket(self.paths))
        self.assertEqual(Decimal(ticket['inherited_peak']),Decimal('100.7'))
        self.assertEqual(ticket['expires_ms']-ticket['start_ms'],86400000)
        self.assertEqual(client.read_account.call_count,2)

    def test_stale_frozen_unsent_intent_never_reaches_exchange(self):
        with closing(self.book()) as book:
            book.save_state(dict(phase='BUY_PENDING',cycles=1,origin_ms=self.start,
                                 feature_end_ms=self.start-1,features=[0.0],start_equity='100'))
            self.exchange.now+=6000
            state=self.mode.LearningService(book,self.exchange).tick()
            self.assertFalse(self.exchange.calls)
            self.assertEqual(state['phase'],'HALTED')

    def test_run_once_supervises_position_and_writes_actual_handoff(self):
        from contextlib import ExitStack
        import json
        from unittest.mock import Mock, patch
        self.start=self.exchange.now=self.mode.now_ms()
        self.ticket=self.mode.make_ticket(self.legacy,self.start,self.seed,'d'*64)
        with closing(self.book()):
            pass
        self.exchange.quote_cutoff=self.start
        self.exchange.close=lambda: None
        client=Mock()
        client.capabilities.return_value={'KEY_TRADE_VALIDATED':{'state':'SUPPORTED'}}
        client.read_account.return_value={'data':{'account_identity':'a'*64,'can_trade':True,
                                          'balances':[{'asset':'USDT','free':Decimal(100),'locked':Decimal(0)}]},
                                          'received_at_ms':self.start}
        client.read_open_orders.return_value=client.read_open_order_lists.return_value={'data':[]}
        reader=Mock()
        reader.health.return_value={'transport_healthy':True}
        def advance(_):
            self.exchange.now+=61000
        with ExitStack() as stack:
            for name,value in [('LearningGateway',self.exchange),('PrivateEventReader',reader),
                               ('AccountEvidenceStore',Mock())]:
                stack.enter_context(patch.object(self.mode,name,return_value=value))
            stack.enter_context(patch.object(self.mode.time,'sleep',side_effect=advance))
            status=self.mode.execute(self.paths,client,self.legacy,self.ticket,stack,True)
        self.assertEqual(status['phase'],'IDLE')
        self.assertEqual(status['closed_cycles'],1)
        result=json.loads(self.paths.runtime_path('learning-trading/outcomes.json').read_text())
        self.assertEqual(result[0]['admission_id'],self.ticket['admission_id'])
        self.assertEqual(result[0]['fills_N'],2)
