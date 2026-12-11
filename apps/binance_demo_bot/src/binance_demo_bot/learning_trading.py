"""Independently admitted, protected Binance Spot Demo execution samples."""

import argparse
import hashlib
import json
import os
import sqlite3
import time
import uuid
from contextlib import ExitStack, closing
from decimal import Decimal
from pathlib import Path

from .account_evidence import AccountEvidenceStore
from .adapter import AdapterError, BinanceDemoAdapter, _sha
from .continuous_observer import LegacyPilot
from .execution_pilot import PilotJournal, fail, fill_inventory
from .interaction_audit import AuditJournal
from .isolation import AppPaths, load_demo_credentials
from .journal import WriterBusy, _WriterLease
from . import learning_inventory_proof as inventory_proof
from . import learning_protection, learning_requalification as timer_review
from .market_data import DemoMarketClient
from .pilot_research import learning_handoff, reference_replay
from .pilot_service import LiveGateway, PilotService, pilot_sleep_seconds, write_json
from .private_stream import PrivateEventReader
from .usdt_scope import decode_identifiers, portfolio_inventory


POLICY = 'btc15m-execution-sample-v1'
FOLDER = 'learning-trading'
DAY_MS = 86_400_000
NAMESPACE = dict(account_alias='demo-primary', episode_id='opening-candidate-20261027',
                 scope_id='learning-trading')


def now_ms():
    return time.time_ns() // 1_000_000


def policy_source():
    folder = Path(__file__).parent
    names = ('learning_trading.py','learning_inventory_proof.py','learning_protection.py',
             'learning_requalification.py','execution_pilot.py','pilot_service.py','pilot_research.py',
             'adapter.py','usdt_scope.py','order_validation.py','private_stream.py')
    return _sha({name: hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in names})


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def records(path):
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as conn:
        for raw, in conn.execute("SELECT payload_json FROM records WHERE kind='DECISION' ORDER BY seq"):
            yield json.loads(raw)['data']


def read_legacy(paths):
    path = paths.runtime_path('pilot/journal.sqlite')
    profile = read_json(paths.runtime_path('pilot/profile.json'))
    pilot = LegacyPilot(path, profile)
    prepared, owned_keys, symbols = {}, set(), set()
    binding = state = None
    for event in records(path):
        op = event['operation']
        if op not in ('BIND', 'STATE', 'PREPARED', 'ACK'):
            continue
        value = decode_identifiers(event['value'])
        if op == 'BIND':
            binding = value
        elif op == 'STATE':
            state = value
        elif op == 'PREPARED':
            prepared[value['action']] = value
            symbols.add(value['params']['symbol'])
        elif prepared[value['action']]['method'] == 'POST':
            response = value['response']
            orders = response['orders'] if 'orderList' in prepared[value['action']]['path'] else [response]
            owned_keys.update((response['symbol'], r['orderId']) for r in orders)
    if (not pilot.pinned() or not state or binding['initial_balances'] != profile['initial_balances']
            or binding['start_ms'] != profile['start_ms']):
        fail('LEARNING_LEGACY_INTEGRITY')
    return dict(account_identity=pilot.account_identity, opening_sha256=binding['opening_sha256'],
                tip=pilot.tip[1], expires_ms=pilot.expires_ms, attempts=state['cycles'],
                unresolved={name: prepared[name] for name in pilot.unresolved}, state=state,
                balances=binding['initial_balances'], owned_keys=owned_keys, symbols=symbols)


def legacy_review(legacy, now):
    reasons = []
    reserved = Decimal(0)
    for action in legacy['unresolved'].values():
        p = action['params']
        if (action['method'], action['path'], p.get('side')) != ('POST','/api/v3/order','BUY'):
            reserved = None
            break
        value = Decimal(p['quoteOrderQty']) if 'quoteOrderQty' in p else None
        if value is None or not value.is_finite() or value <= 0:
            reserved = None
            break
        reserved += value
    if legacy['unresolved']:
        reasons.append('LEGACY_POSITION_SLOT_RESERVED')
    state = legacy['state']
    if now < legacy['expires_ms'] or state['phase'] not in ('IDLE', 'FINISHED') or state.get('entry_killed'):
        reasons.append('LEGACY_NOT_RETIRED_FLAT')
    if type(legacy['attempts']) is not int or not 0 <= legacy['attempts'] < 8:
        reasons.append('SHARED_ATTEMPT_LIMIT')
    return dict(blockers=reasons, unresolved_actions=sorted(legacy['unresolved']),
                reserved_quote_usdt=str(reserved) if reserved is not None else None,
                inherited_attempts=legacy['attempts'])


def totals(balances):
    return {asset: Decimal(row['free']) + Decimal(row['locked']) for asset, row in balances.items()}


def check_risk(seed, current, marks, peak):
    original = totals(seed)
    equity = Decimal(100)
    gross = Decimal(0)
    for asset in original.keys() | current.keys():
        delta = Decimal(current.get(asset, 0)) - original.get(asset, 0)
        if asset == 'USDT':
            equity += delta
        elif delta:
            if delta < 0 or asset not in marks:
                fail('LEARNING_UNOWNED_INVENTORY')
            bid, ask = (Decimal(x) for x in marks[asset])
            if not 0 < bid <= ask:
                fail('LEARNING_MARK_INVALID')
            gross += delta * ask
            equity += delta * bid
    if gross + 30 > 32 or equity <= 99 or Decimal(peak) - equity >= 1:
        fail('LEARNING_SHARED_RISK_LIMIT')
    if Decimal(current.get('USDT', 0)) < 31:
        fail('LEARNING_CASH_REQUIRED')
    return equity


def make_ticket(legacy, start, balances, history_sha, *, opening_equity=None, inventory=None):
    peak = Decimal(legacy['state']['peak_equity'])
    if opening_equity is not None:
        peak = max(peak, opening_equity)
    ticket = dict(policy=POLICY, source_sha256=policy_source(), account_identity=legacy['account_identity'],
                  start_ms=start, expires_ms=start + DAY_MS, opening_sha256=legacy['opening_sha256'],
                  opening_balances=balances, legacy_tip=legacy['tip'], history_sha256=history_sha,
                  inherited_attempts=legacy['attempts'], inherited_peak=str(peak))
    if inventory is not None:
        ticket['inventory_proof'] = inventory
    return dict(ticket, admission_id=_sha(ticket))


def read_ticket(paths):
    path = paths.runtime_path(LearningBook.journal_database)
    if not path.exists():
        if any(path.with_name(name).exists() for name in
               ('admission-receipt.json','status.json','outcomes.json','account-evidence.sqlite')):
            fail('LEARNING_JOURNAL_MISSING')
        return None
    with closing(records(path)) as rows:
        for event in rows:
            if event['operation'] == 'BIND':
                binding = event['value']
                if binding.get('mode') != LearningBook.mode:
                    fail('LEARNING_WRONG_JOURNAL')
                ticket = binding['admission']
                LegacyPilot(path, ticket)
                if ticket['admission_id'] != _sha({k:v for k,v in ticket.items() if k!='admission_id'}):
                    fail('LEARNING_ADMISSION_CHANGED')
                return ticket
    fail('LEARNING_ADMISSION_MISSING_IN_EXISTING_JOURNAL')


class EntryDeniedBeforeSend(AdapterError):
    """No PREPARED or transport record was created for this new action."""


class LearningBook(PilotJournal):
    mode = 'LEARNING_COLLECTION'
    journal_scope = FOLDER
    journal_database = FOLDER + '/journal.sqlite'

    def __init__(self, paths, ticket, *, before_buy, clock_ms=now_ms):
        self.ticket = ticket
        self.before_buy = before_buy
        self.clock = clock_ms
        if ticket['admission_id'] != _sha({k:v for k,v in ticket.items() if k!='admission_id'}):
            fail('LEARNING_ADMISSION_CHANGED')
        super().__init__(paths, account_identity=ticket['account_identity'], start_ms=ticket['start_ms'],
                         expires_ms=ticket['expires_ms'], initial_balances=ticket['opening_balances'],
                         opening_sha256=ticket['opening_sha256'], enabled=True)

    def _admission_binding(self):
        return dict(admission=self.ticket)

    def decision(self,value):
        if value.get('action')=='BUY':
            value=dict(value,reason='LEARNING_COLLECTION',policy=POLICY,admission_id=self.ticket['admission_id'])
        super().decision(value)

    def _apply(self,event):
        super()._apply(event)
        if event['operation']=='DECISION' and event['value'].get('action')=='SHARED_RISK':
            self.shared_peak=Decimal(event['value']['peak'])
        if event['operation']=='DECISION' and event['value'].get('action')=='TIMER_REQUALIFICATION':
            change=event['value']
            if (getattr(self,'qualification',None) or change['admission_id']!=self.ticket['admission_id']
                    or change['previous_source']!=self.ticket['source_sha256']
                    or self._state.get('phase')!='IDLE' or not self._state.get('entry_killed')
                    or change['review']['reviewed_cycle']!=self._state.get('cycles')
                    or change['review']['timing']['state']!='PASS'):
                fail('LEARNING_REQUALIFICATION_INTEGRITY')
            self.qualification=change
            self.shared_peak=max(Decimal(change['review']['reviewed_peak']),
                                 getattr(self,'shared_peak',Decimal(self.ticket['inherited_peak'])))
            self._state=dict(self._state,entry_killed=False,reason='TIMER_REQUALIFIED')

    def active_source(self):
        change=getattr(self,'qualification',None)
        return change['current_source'] if change else self.ticket['source_sha256']

    def qualify_timer(self,proof):
        if getattr(self,'qualification',None):
            fail('LEARNING_ALREADY_REQUALIFIED')
        self.decision(dict(action='TIMER_REQUALIFICATION',admission_id=self.ticket['admission_id'],
                      previous_source=self.ticket['source_sha256'],current_source=policy_source(),
                      review=proof,at_ms=now_ms()))

    def call(self, action, method, path, params, broker):
        if method == 'POST' and params.get('side') == 'BUY' and action not in self.actions():
            state = self.state()
            if not 0 <= self.clock()-state['origin_ms'] <= 5000:
                raise EntryDeniedBeforeSend('LEARNING_DECISION_STALE')
            try:
                self.before_buy()
            except AdapterError as error:
                raise EntryDeniedBeforeSend(error.reason) from error
            if not self.ticket['start_ms'] <= self.clock() < self.ticket['expires_ms']:
                raise EntryDeniedBeforeSend('LEARNING_ADMISSION_EXPIRED')
            if self._audit.path.parent.joinpath('stop-entries').exists():
                raise EntryDeniedBeforeSend('LEARNING_REVOKED')
            if self.ticket['inherited_attempts'] + state['cycles'] > 8:
                raise EntryDeniedBeforeSend('LEARNING_ATTEMPT_LIMIT')
        return super().call(action,method,path,params,broker)


class LearningService(PilotService):
    def _protection_timing(self,state,snapshot,buy_response,protect_response,buys):
        learning_protection.apply_measurement(state,snapshot,buy_response,protect_response,buys)

    def tick(self):
        state = self.book.state()
        if (state.get('phase','IDLE') == 'IDLE'
                and state.get('cycles',0) + self.book.ticket['inherited_attempts'] >= 8):
            state.update(phase='FINISHED', reason='LEARNING_ATTEMPT_LIMIT')
            return self._save(state)
        return super().tick()

    def _entry(self,state,snapshot):
        try:
            return super()._entry(state,snapshot)
        except EntryDeniedBeforeSend as error:
            state.update(phase='HALTED',entry_killed=True,reason=error.reason)
            self.book.decision(dict(action='BLOCK',reason=error.reason,cycle=state['cycles']))
            return self._save(state)

    def _record_outcome(self, outcome, rows):
        cycle = outcome['cycle']
        order_ids = set()
        actions = self.book.actions()
        for prefix in ('buy','protect','sell'):
            action = actions.get(f'{prefix}-{cycle}')
            if action and action['state'] == 'ACKNOWLEDGED':
                response = action['response']
                owned = response['orders'] if prefix == 'protect' else [response]
                order_ids.update(r['orderId'] for r in owned)
        fills = [row for row in rows if row['order_id'] in order_ids]
        inventory = fill_inventory(fills,order_ids)
        self.book.outcome(dict(outcome, policy=POLICY, admission_id=self.book.ticket['admission_id'],
                               fees=inventory['fees'], fills_N=inventory['fills_n'],
                               trade_ids=sorted({r['trade_id'] for r in fills})))


class LearningGateway(LiveGateway):
    @staticmethod
    def snapshot_provenance(barmeta,quotes):
        return dict(feature_available_at_ms=barmeta['received_at_ms'],quote_available_at_ms=quotes['received_at_ms'])

    @staticmethod
    def closed_bars(bars, meta, now):
        cutoff = min(now, meta['request_started_at_ms']) - 250
        return [row for row in bars if int(row[6]) < cutoff]

    def preflight(self,snapshot):
        ready = super().preflight(snapshot)
        self.quote_cutoff = snapshot['quote_available_at_ms']
        return ready


def needs_inventory_proof(legacy, now, reasons):
    return (set(reasons) == {'LEGACY_POSITION_SLOT_RESERVED','LEGACY_NOT_RETIRED_FLAT'}
            and inventory_proof.eligible(legacy, now))


def inventory_ticket_applies(ticket, legacy):
    proof = ticket.get('inventory_proof') or {}
    return (proof.get('scope') == 'AS_OF_SPOT_INVENTORY' and proof.get('historical_outcome') == 'UNKNOWN'
            and proof.get('legacy_tip') == legacy['tip'] == ticket['legacy_tip'])


def admission_status(paths, legacy, now, operation):
    review = legacy_review(legacy, now)
    ticket = read_ticket(paths)
    reasons = review['blockers']
    if ticket and needs_inventory_proof(legacy, now, reasons) and inventory_ticket_applies(ticket, legacy):
        reasons.clear()
        review['legacy_exposure_basis'] = 'TICKET_REQUIRES_FRESH_SPOT_CHECK'
    if paths.runtime_path('pilot/stop-entries').exists() or paths.runtime_path(FOLDER+'/stop-entries').exists():
        reasons.append('LEARNING_REVOKED')
    if ticket:
        if ticket['legacy_tip'] != legacy['tip'] or ticket['account_identity'] != legacy['account_identity']:
            reasons.append('LEARNING_PARENT_CHANGED')
        active_source=ticket['source_sha256']
        if active_source != policy_source():
            with closing(records(paths.runtime_path(LearningBook.journal_database))) as history:
                for event in history:
                    if event['operation']=='DECISION' and event['value'].get('action')=='TIMER_REQUALIFICATION':
                        active_source=event['value']['current_source']
        if active_source != policy_source():
            reasons.append('LEARNING_SOURCE_CHANGED')
        if not ticket['start_ms'] <= now < ticket['expires_ms']:
            reasons.append('LEARNING_ADMISSION_EXPIRED')
    elif operation == 'run':
        reasons.append('LEARNING_TICKET_REQUIRED')
    return dict(review, mode='LEARNING_COLLECTION', policy=POLICY,
                can_attempt_inventory_proof=(operation=='admit' and not ticket
                                             and needs_inventory_proof(legacy, now, reasons)),
                admission_id=ticket['admission_id'] if ticket else None,
                can_register=not reasons and ticket is None and operation=='admit',
                checked_at_ms=now)


def reconcile_legacy(legacy, fills, current):
    bases = {symbol:symbol[:-4] for symbol in legacy['symbols'] if symbol.endswith('USDT')}
    inventory = portfolio_inventory(fills,legacy['owned_keys'],bases)
    expected = totals(legacy['balances'])
    for asset, delta in inventory['deltas'].items():
        expected[asset] = expected.get(asset,Decimal(0)) + Decimal(delta)
    if any(expected.get(a,0) != Decimal(current.get(a,0)) for a in expected.keys() | current.keys()):
        fail('LEARNING_OPENING_BALANCES_MISMATCH')


def verified_history(paths):
    folder = paths.runtime_path('pilot-research')
    manifest = read_json(folder/'manifest.json')
    digest = hashlib.sha256()
    bars = []
    with (folder/'btc-15m.jsonl').open('rb') as stream:
        for line in stream:
            digest.update(line)
            bars.append(json.loads(line))
    if (manifest['state']!='MAXIMUM_AVAILABLE_FETCH_COMPLETE' or manifest['symbol']!='BTCUSDT'
            or manifest['interval']!='15m' or manifest['request_start_ms']!=0 or not bars
            or manifest['history_sha256']!=digest.hexdigest() or len(bars)!=manifest['bars_N']
            or bars[0][0]!=manifest['first_open_ms'] or bars[-1][6]!=manifest['last_close_ms']):
        fail('LEARNING_REFERENCE_INTEGRITY')
    replay = reference_replay(bars)
    if replay != read_json(folder/'replay.json'):
        fail('LEARNING_REFERENCE_REPLAY_CHANGED')
    return dict(history_sha256=digest.hexdigest(), bars=len(bars), trades=replay['trades_n'],
                first_open_ms=bars[0][0], last_close_ms=bars[-1][6], source='SIMULATION')


def flat_account(client, identity):
    client.sync_clock()
    account = client.read_account()
    data = account['data']
    if data['account_identity'] != identity or data['can_trade'] is not True:
        fail('LEARNING_ACCOUNT_NOT_READY')
    if (client.read_open_orders()['data'] or client.read_open_order_lists()['data']
            or any(Decimal(row['locked']) for row in data['balances'])):
        fail('LEARNING_OPEN_OR_LOCKED')
    balances = {r['asset']:{k:str(r[k]) for k in ('free','locked')}
                for r in data['balances'] if r['free'] or r['locked']}
    return balances, account['received_at_ms']


def account_risk(client, legacy, balances, peak, at):
    initial = totals(legacy['balances'])
    current = totals(balances)
    symbols = sorted(a+'USDT' for a in current.keys() | initial.keys()
                     if a!='USDT' and current.get(a,0)!=initial.get(a,0))
    marks = {}
    if symbols:
        obs = DemoMarketClient(client).read_book_tickers(symbols)
        marks = {r['symbol'][:-4]:(r['bidPrice'],r['askPrice']) for r in obs['data']}
        if not 0 <= now_ms()-obs['received_at_ms'] <= 5000:
            fail('LEARNING_MARK_STALE')
    if not 0 <= now_ms()-at <= 30000:
        fail('LEARNING_ACCOUNT_STALE')
    return check_risk(legacy['balances'],current,marks,peak)


def register(paths, client, legacy, history):
    review = admission_status(paths,legacy,now_ms(),'admit')
    proof = None
    if review['can_attempt_inventory_proof']:
        balances, at, proof = inventory_proof.prove(paths, client, legacy)
    elif review['can_register']:
        balances, at = reconciled_opening(client, legacy)
    else:
        fail(next(iter(review['blockers']),'LEARNING_ALREADY_REGISTERED'))
    equity = account_risk(client,legacy,balances,legacy['state']['peak_equity'],at)
    ticket = make_ticket(legacy,now_ms(),balances,history['history_sha256'],opening_equity=equity,inventory=proof)
    def registration_only():
        fail('LEARNING_REGISTRATION_ONLY')
    with closing(LearningBook(paths,ticket,before_buy=registration_only)):
        write_json(paths.runtime_path(FOLDER+'/admission-receipt.json'),
                   dict(admission_id=ticket['admission_id'],start_ms=ticket['start_ms']))
        return ticket


def reconciled_opening(client, legacy):
    start_balances, _ = flat_account(client,legacy['account_identity'])
    fills = []
    for symbol in sorted(legacy['symbols']):
        result = client.recover_fills(symbol,from_id=0)
        if not result['tail_exhausted']:
            fail('LEARNING_FILL_HISTORY_PARTIAL')
        fills.extend(result['data'])
    balances, at = flat_account(client,legacy['account_identity'])
    if totals(start_balances)!=totals(balances):
        fail('LEARNING_OPENING_CHANGED')
    reconcile_legacy(legacy,fills,totals(balances))
    return balances, at


def requalify(paths,client,legacy,ticket,history):
    if (not ticket or ticket['source_sha256']!=timer_review.PREVIOUS_SOURCE
            or ticket['history_sha256']!=history['history_sha256']):
        fail('LEARNING_REQUALIFICATION_SOURCE')
    status=admission_status(paths,legacy,now_ms(),'requalify')
    if set(status['blockers']) - {'LEARNING_SOURCE_CHANGED'}:
        fail('LEARNING_REQUALIFICATION_BLOCKED')
    for marker in ('pilot/stop-entries',FOLDER+'/stop-entries'):
        if paths.runtime_path(marker).exists():
            fail('LEARNING_REVOKED')
    def no_order():
        fail('LEARNING_REQUALIFICATION_READ_ONLY')
    with closing(LearningBook(paths,ticket,before_buy=no_order)) as book:
        if getattr(book,'qualification',None):
            if book.active_source()!=policy_source():
                fail('LEARNING_REQUALIFICATION_SOURCE')
            return book.qualification
        state=book.state()
        if not (state.get('phase')=='IDLE' and state.get('entry_killed') and state.get('qualified')
                and state.get('cycles')==1 and state.get('reason')=='PROBE_TIME'):
            fail('LEARNING_REQUALIFICATION_PHASE')
        proof=timer_review.review(paths,client,legacy,ticket,book)
        if now_ms()>=ticket['expires_ms']:
            fail('LEARNING_ADMISSION_EXPIRED')
        book.qualify_timer(proof)
        return book.qualification


def execute(paths, client, legacy, ticket, stack, once):
    def guard():
        reasons = legacy_review(legacy,now_ms())['blockers']
        current_inventory = needs_inventory_proof(legacy,now_ms(),reasons) and inventory_ticket_applies(ticket,legacy)
        if ((reasons and not current_inventory) or ticket['legacy_tip']!=legacy['tip']
                or book.active_source()!=policy_source() or ticket['policy']!=POLICY
                or paths.runtime_path('pilot/stop-entries').exists()):
            fail('LEARNING_ENTRY_BLOCKED')
        if not reader.health()['transport_healthy']:
            fail('LEARNING_PRIVATE_STREAM_REQUIRED')
        inventory = service._inventory()
        read_current = inventory_proof.confirm_current if current_inventory else flat_account
        balances, at = read_current(client,ticket['account_identity'])
        if not service._account_agrees({'balances':balances},inventory):
            fail('LEARNING_BALANCE_MISMATCH')
        peak = getattr(book,'shared_peak',Decimal(ticket['inherited_peak']))
        equity = account_risk(client,legacy,balances,peak,at)
        book.decision(dict(action='SHARED_RISK',peak=str(max(peak,equity)),at_ms=at))
        if not 0 <= now_ms()-getattr(gateway,'quote_cutoff',0) <= 5000:
            fail('LEARNING_PREFLIGHT_QUOTE_STALE')
        if client.capabilities()['KEY_TRADE_VALIDATED']['state']!='SUPPORTED':
            fail('LEARNING_PERMISSION_STALE')

    book = stack.enter_context(closing(LearningBook(paths,ticket,before_buy=guard)))
    evidence = stack.enter_context(closing(AccountEvidenceStore(
        paths,**NAMESPACE,account_identity=ticket['account_identity'],database=FOLDER+'/account-evidence.sqlite')))
    reader = stack.enter_context(closing(PrivateEventReader(client,evidence,process_instance_id=uuid.uuid4().hex,
                                                          background=True)))
    reader.start()
    gateway = stack.enter_context(closing(LearningGateway(client,evidence,reader)))
    service = LearningService(book,gateway)
    while True:
        client.sync_clock()
        state = service.recover_once() if book.state().get('phase')=='RECOVERY_REQUIRED' else service.tick()
        checked = now_ms()
        outcomes = book.outcomes()
        status = dict(mode=book.mode, policy=POLICY, admission_id=ticket['admission_id'],
                      pid=os.getpid(),entry_killed=state.get('entry_killed'),next_entry_ms=state.get('next_entry_ms'),
                      phase=state['phase'], reason=state.get('reason'), closed_cycles=len(outcomes),
                      checked_at_ms=checked, expires_ms=ticket['expires_ms'], promotion_allowed=False)
        write_json(paths.runtime_path(FOLDER+'/status.json'),status)
        write_json(paths.runtime_path(FOLDER+'/outcomes.json'),outcomes)
        write_json(paths.runtime_path(FOLDER+'/learning-handoff.json'),learning_handoff(outcomes,fit_cutoff_ms=checked))
        if state['phase'] in ('FINISHED','HALTED') or (once and state['phase']=='IDLE'):
            return status
        time.sleep(pilot_sleep_seconds(state,checked))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    for flag in ('check','admit','run','requalify'):
        group.add_argument('--'+flag,action='store_const',const=flag,dest='operation')
    parser.add_argument('--once',action='store_true',help='Stop after a flat cycle; supervise open or uncertain orders')
    args = parser.parse_args(argv)
    operation = args.operation or 'check'
    if args.once and operation!='run':
        parser.error('--once requires --run')
    paths = AppPaths(Path(__file__).resolve().parents[2])
    folder = paths.runtime_path(FOLDER)
    folder.mkdir(exist_ok=True)
    report = dict(mode='LEARNING_COLLECTION',operation=operation,checked_at_ms=now_ms())
    try:
        with ExitStack() as stack:
            stack.enter_context(closing(_WriterLease(paths.runtime_path('pilot/journal.sqlite.writer.lock'))))
            legacy = read_legacy(paths)
            report.update(admission_status(paths,legacy,now_ms(),operation))
            ticket = read_ticket(paths)
            if operation!='run':
                report['reference'] = verified_history(paths)
            verifying_source=(operation=='requalify' and ticket and
                              set(report['blockers']) <= {'LEARNING_SOURCE_CHANGED'})
            if (operation=='check' or (report['blockers'] and not report['can_attempt_inventory_proof']
                                      and not (operation=='run' and ticket) and not verifying_source)):
                return 2 if report['blockers'] else 0
            if operation=='admit' and ticket:
                return 0
            audit = stack.enter_context(closing(AuditJournal(paths,**NAMESPACE,database=FOLDER+'/network.sqlite')))
            client = stack.enter_context(closing(BinanceDemoAdapter(load_demo_credentials(paths),**NAMESPACE,
                credential_generation='learning-'+uuid.uuid4().hex, audit=audit,
                identity_key=paths.runtime_path('account-identity.key').read_bytes())))
            if operation=='admit':
                ticket = register(paths,client,legacy,report['reference'])
                report.update(admission_status(paths,legacy,now_ms(),operation))
                report.update(admission_id=ticket['admission_id'],registered=True)
            elif operation=='requalify':
                amendment=requalify(paths,client,legacy,ticket,report['reference'])
                report.update(admission_status(paths,legacy,now_ms(),operation))
                report.update(requalified=True,timing=amendment['review']['timing'])
            else:
                client.sync_clock()
                if client.read_account()['data']['account_identity']!=ticket['account_identity']:
                    fail('LEARNING_ACCOUNT_CHANGED')
                report['worker'] = execute(paths,client,legacy,ticket,stack,args.once)
            return 0
    except (AdapterError,WriterBusy,OSError,ValueError,KeyError,sqlite3.Error) as error:
        report['error'] = getattr(error,'reason',type(error).__name__)
        return 2
    finally:
        write_json(folder/('review-'+uuid.uuid4().hex+'.json'),report)
        print(json.dumps(report))


if __name__ == '__main__':
    raise SystemExit(main())
