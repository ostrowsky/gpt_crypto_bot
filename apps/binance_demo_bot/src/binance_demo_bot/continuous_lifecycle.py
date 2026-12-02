"""Coordinate Demo checks without taking ownership of order execution."""

from dataclasses import dataclass
from math import isfinite

from .adapter import AdapterError


@dataclass(frozen=True)
class AccountCheck:
    confirmed_at_ms: int
    reconciled: bool
    unresolved_orders_n: int
    entry_killed: bool


@dataclass(frozen=True)
class HealthCheck:
    confirmed_at_ms: int
    ready: bool


@dataclass(frozen=True)
class PolicyAdmission:
    policy_id: str
    valid_from_ms: int
    expires_ms: int


def _timestamp(value):
    return type(value) is int and value >= 0


def _read(operation):
    try:
        return operation(), None
    except AdapterError as error:
        return None, error.reason


def _valid_result(result, expected):
    if type(result) is not expected or not _timestamp(result.confirmed_at_ms):
        return False
    if expected is AccountCheck:
        return (
            type(result.reconciled) is bool
            and _timestamp(result.unresolved_orders_n)
            and type(result.entry_killed) is bool
        )
    return type(result.ready) is bool


def _operation_status(result, error, name, expected, now_ms, max_age_ms):
    if error is not None:
        return {'state': 'UNKNOWN', 'reason': error}, [name + '_UNAVAILABLE']
    if not _valid_result(result, expected):
        return {'state': 'UNKNOWN', 'reason': 'INVALID_EVIDENCE'}, [name + '_INVALID']

    confirmed_at_ms = result.confirmed_at_ms
    if confirmed_at_ms > now_ms:
        return {'state': 'UNKNOWN', 'reason': 'FUTURE_EVIDENCE'}, [name + '_FUTURE']
    if now_ms - confirmed_at_ms > max_age_ms:
        return {'state': 'UNKNOWN', 'reason': 'STALE_EVIDENCE'}, [name + '_STALE']

    status = {'state': 'CONFIRMED', 'confirmed_at_ms': confirmed_at_ms}
    blockers = []
    if expected is AccountCheck:
        status.update(reconciled=result.reconciled,
                      unresolved_orders_n=result.unresolved_orders_n,
                      entry_killed=result.entry_killed)
        if not result.reconciled:
            blockers.append('ACCOUNT_NOT_RECONCILED')
        if result.unresolved_orders_n:
            blockers.append('UNRESOLVED_ORDERS')
        if result.entry_killed:
            blockers.append('ENTRY_STOP_ACTIVE')
    else:
        status['ready'] = result.ready
        if not result.ready:
            blockers.append(name + '_NOT_READY')
    return status, blockers


def _admission_status(admission, error, now_ms):
    if error is not None or admission is None:
        return {'state': 'UNAVAILABLE', 'reason': error}, 'POLICY_ADMISSION_UNAVAILABLE'
    if (
        type(admission) is not PolicyAdmission
        or type(admission.policy_id) is not str or not admission.policy_id.strip()
        or not _timestamp(admission.valid_from_ms) or not _timestamp(admission.expires_ms)
        or admission.valid_from_ms >= admission.expires_ms
    ):
        return {'state': 'INVALID'}, 'POLICY_ADMISSION_INVALID'
    status = {'policy_id': admission.policy_id, 'valid_from_ms': admission.valid_from_ms,
              'expires_ms': admission.expires_ms}
    if now_ms < admission.valid_from_ms:
        return dict(status, state='NOT_YET_VALID'), 'POLICY_ADMISSION_NOT_YET_VALID'
    if now_ms >= admission.expires_ms:
        return dict(status, state='EXPIRED'), 'POLICY_ADMISSION_EXPIRED'
    return dict(status, state='CURRENT'), None


class ContinuousDemoLifecycle:
    """Run account and market checks even when evaluating BUY is blocked."""

    def __init__(self, *, reconcile, check_protection, observe_market, read_admission,
                 publish, clock_ms, max_age_ms, interval_seconds):
        if not _timestamp(max_age_ms) or max_age_ms == 0:
            raise ValueError('Expected a positive evidence age limit in milliseconds')
        if (type(interval_seconds) not in (int, float) or not isfinite(interval_seconds)
                or interval_seconds <= 0):
            raise ValueError('Expected a finite positive interval between cycles')
        self.reconcile = reconcile
        self.check_protection = check_protection
        self.observe_market = observe_market
        self.read_admission = read_admission
        self.publish = publish
        self.clock_ms = clock_ms
        self.max_age_ms = max_age_ms
        self.interval_seconds = interval_seconds

    def step(self):
        checks = (
            ('account', AccountCheck, _read(self.reconcile)),
            ('protection', HealthCheck, _read(self.check_protection)),
            ('market', HealthCheck, _read(self.observe_market)),
        )
        admission, admission_error = _read(self.read_admission)
        now_ms = self.clock_ms()
        if not _timestamp(now_ms):
            raise ValueError('Expected a nonnegative integer decision clock in milliseconds')

        operations = {}
        blockers = []
        for name, expected, (result, error) in checks:
            status, reasons = _operation_status(result, error, name.upper(), expected, now_ms, self.max_age_ms)
            operations[name] = status
            blockers.extend(reasons)
        policy, reason = _admission_status(admission, admission_error, now_ms)
        if reason is not None:
            blockers.append(reason)

        report = {
            'mode': 'DEMO_LIFECYCLE_CHECKS',
            'checked_at_ms': now_ms,
            'operations': operations,
            'policy_admission': policy,
            'entry_preconditions_met': not blockers,
            'entry_blockers': blockers,
            'order_send_enabled': False,
        }
        self.publish(report)
        return report

    def run(self, stop):
        """Run until a threading.Event-compatible stop signal is set."""
        while not stop.is_set():
            self.step()
            if stop.wait(self.interval_seconds):
                break
