import unittest
from datetime import datetime, timezone
from unittest.mock import Mock

from binance_demo_bot.adapter import AdapterError
from binance_demo_bot.continuous_lifecycle import (
    AccountCheck, ContinuousDemoLifecycle, HealthCheck, PolicyAdmission,
)


class ContinuousLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.now_ms = 10_000
        self.account = AccountCheck(self.now_ms, True, 0, False)
        self.protection = HealthCheck(self.now_ms, True)
        self.market = HealthCheck(self.now_ms, True)
        self.admission = PolicyAdmission('demo-policy', 9_000, 11_000)
        self.calls = []

    def lifecycle(self):
        def record(name, field):
            self.calls.append(name)
            value = getattr(self, field)
            if isinstance(value, AdapterError):
                raise value
            return value

        return ContinuousDemoLifecycle(
            reconcile=lambda: record('reconcile', 'account'),
            check_protection=lambda: record('protection', 'protection'),
            observe_market=lambda: record('market', 'market'),
            read_admission=lambda: record('admission', 'admission'),
            publish=lambda status: self.calls.append(('publish', status)),
            clock_ms=lambda: self.now_ms,
            max_age_ms=500,
            interval_seconds=2,
        )

    def test_blocked_entries_leave_other_operations_active(self):
        self.admission = None
        status = self.lifecycle().step()
        self.assertEqual(self.calls, ['reconcile', 'protection', 'market', 'admission', ('publish', status)])
        self.assertEqual(status['entry_blockers'], ['POLICY_ADMISSION_UNAVAILABLE'])
        self.assertEqual(status['operations']['protection']['state'], 'CONFIRMED')
        self.assertFalse(status['order_send_enabled'])

    def test_transport_failure_recovers_without_retaining_stale_success(self):
        service = self.lifecycle()
        self.assertTrue(service.step()['entry_preconditions_met'])
        self.account = AdapterError('READ_UNAVAILABLE')
        failed = service.step()
        self.assertFalse(failed['entry_preconditions_met'])
        self.assertEqual(failed['operations']['account'], {'state': 'UNKNOWN', 'reason': 'READ_UNAVAILABLE'})
        self.assertEqual(failed['operations']['market']['state'], 'CONFIRMED')
        self.account = AccountCheck(self.now_ms, True, 0, False)
        self.assertTrue(service.step()['entry_preconditions_met'])

    def test_inclusive_freshness_and_future_evidence(self):
        service = self.lifecycle()
        self.market = HealthCheck(self.now_ms - 500, True)
        self.assertTrue(service.step()['entry_preconditions_met'])
        self.market = HealthCheck(self.now_ms - 501, True)
        self.protection = HealthCheck(self.now_ms + 1, True)
        status = service.step()
        self.assertEqual(status['entry_blockers'], ['PROTECTION_FUTURE', 'MARKET_STALE'])

    def test_all_risk_blocks_reported_without_enabling_execution(self):
        self.account = AccountCheck(self.now_ms, False, 1, True)
        self.protection = HealthCheck(self.now_ms, False)
        status = self.lifecycle().step()
        self.assertEqual(status['entry_blockers'], [
            'ACCOUNT_NOT_RECONCILED', 'UNRESOLVED_ORDERS', 'ENTRY_STOP_ACTIVE', 'PROTECTION_NOT_READY',
        ])
        self.assertFalse(status['order_send_enabled'])

    def test_malformed_expected_evidence_fails_closed(self):
        self.account = AccountCheck(self.now_ms, True, None, False)
        self.market = HealthCheck(self.now_ms, 'READY')
        self.admission = PolicyAdmission('demo-policy', 11_000, 10_000)
        status = self.lifecycle().step()
        self.assertEqual(status['entry_blockers'], ['ACCOUNT_INVALID', 'MARKET_INVALID', 'POLICY_ADMISSION_INVALID'])

    def test_policy_half_open_window_does_not_enable_sender(self):
        service = self.lifecycle()
        self.admission = PolicyAdmission('demo-policy', self.now_ms + 1, self.now_ms + 2)
        self.assertEqual(service.step()['entry_blockers'], ['POLICY_ADMISSION_NOT_YET_VALID'])
        self.now_ms += 1
        ready = service.step()
        self.assertTrue(ready['entry_preconditions_met'])
        self.assertFalse(ready['order_send_enabled'])
        self.now_ms += 1
        self.assertEqual(service.step()['entry_blockers'], ['POLICY_ADMISSION_EXPIRED'])

    def test_service_keeps_cycling_across_midnights_and_admission_expiry(self):
        self.now_ms = int(datetime(2026, 12, 2, 22, 59, tzinfo=timezone.utc).timestamp() * 1000)
        self.admission = PolicyAdmission('demo-policy', self.now_ms - 1, self.now_ms + 1)
        stop = Mock()
        stop.is_set.return_value = False
        checks = []

        def wait(seconds):
            self.assertEqual(seconds, 2)
            checks.append(seconds)
            self.now_ms += 86_400_000
            self.account = AccountCheck(self.now_ms, True, 0, False)
            self.protection = self.market = HealthCheck(self.now_ms, True)
            return len(checks) == 3

        self.account = AccountCheck(self.now_ms, True, 0, False)
        self.protection = self.market = HealthCheck(self.now_ms, True)
        stop.wait.side_effect = wait
        self.lifecycle().run(stop)
        self.assertEqual(self.calls.count('reconcile'), 3)
        self.assertEqual(self.calls.count('protection'), 3)
        published = [call[1] for call in self.calls if isinstance(call, tuple)]
        self.assertTrue(published[0]['entry_preconditions_met'])
        self.assertEqual(published[-1]['entry_blockers'], ['POLICY_ADMISSION_EXPIRED'])

    def test_signal_prevents_work_and_publish_failure_is_visible(self):
        service = self.lifecycle()
        stop = Mock()
        stop.is_set.return_value = True
        service.run(stop)
        self.assertEqual(self.calls, [])
        service.publish = Mock(side_effect=OSError('disk full'))
        with self.assertRaisesRegex(OSError, 'disk full'):
            service.step()
