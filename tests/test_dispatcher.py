"""Offline tests for the host-owned worker dispatcher core."""
from __future__ import annotations

import hashlib
import unittest

from capri_runtime.dispatch import (
    DispatchContractError, DispatchPlan, DispatchState, canonical_request_digest,
)
from capri_runtime.dispatcher import (
    DispatchAuditError, DispatchQuarantined, DispatchReconciliationRequired,
    DispatchRejected, WorkerDispatcher,
)
from capri_runtime.worker_protocol import WorkerRequest, WorkerResponse
from capri_runtime.worker_transport import WorkerTransportTimeout


class FakeClock:
    def __init__(self) -> None:
        self.value = 1_000_000_000

    def __call__(self) -> int:
        self.value += 1_000_000
        return self.value


class FakeTransport:
    def __init__(self, worker_id: str, response: bytes | Exception) -> None:
        self.authenticated_worker_id = worker_id
        self.response = response
        self.calls = 0
        self.last_request = None
        self.on_exchange = None

    def exchange(self, request: bytes, *, timeout_ms: int) -> bytes:
        self.calls += 1
        self.last_request = request
        if self.on_exchange is not None:
            self.on_exchange()
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class WorkerDispatcherTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        self.request = WorkerRequest(
            "dispatch-req-1", "math.factorial", {"value": 5}, 100,
        )
        self.plan = DispatchPlan(
            principal_id="alice",
            task_id="task-1",
            worker_id="worker-1",
            descriptor_revision=2,
            capability="math.factorial",
            protocol_version=1,
            reservation_id_digest=hashlib.sha256(b"reservation-token").hexdigest(),
            request=self.request,
            request_digest=canonical_request_digest(self.request),
        )
        self.response = WorkerResponse(
            self.request.request_id, "worker-1", "succeeded", 1,
            output={"value": 120},
        ).to_json().encode("utf-8")
        self.transport = FakeTransport("worker-1", self.response)
        self.receipts = []
        self.calls = {"authorize": 0, "budget": 0, "reservation": 0, "pre_dispatch": 0, "release": 0}

    def make_dispatcher(self, **overrides):
        callbacks = {
            "authorize": lambda plan: self.calls.__setitem__(
                "authorize", self.calls["authorize"] + 1
            ) or True,
            "reserve_budget": lambda plan: self.calls.__setitem__(
                "budget", self.calls["budget"] + 1
            ) or True,
            "verify_reservation": lambda plan: self.calls.__setitem__(
                "reservation", self.calls["reservation"] + 1
            ) or True,
            "pre_dispatch_check": lambda plan: self.calls.__setitem__(
                "pre_dispatch", self.calls["pre_dispatch"] + 1
            ) or True,
            "release_reservation": lambda plan: self.calls.__setitem__(
                "release", self.calls["release"] + 1
            ) or True,
            "record_receipt": lambda plan, receipt: self.receipts.append(receipt),
            "monotonic_ns": self.clock,
        }
        callbacks.update(overrides)
        return WorkerDispatcher(self.transport, **callbacks)

    def test_valid_exchange_records_ordered_receipts_and_releases_capacity(self):
        result = self.make_dispatcher().dispatch(self.plan)
        self.assertEqual(result.response, WorkerResponse.from_json(self.response))
        self.assertEqual(
            [item.state for item in result.receipts],
            [
                DispatchState.PLANNED,
                DispatchState.POLICY_CHECKED,
                DispatchState.BUDGET_RESERVED,
                DispatchState.WORKER_RESERVED,
                DispatchState.RESERVATION_COMMITTED,
                DispatchState.DISPATCH_STARTED,
                DispatchState.RESPONSE_RECEIVED,
                DispatchState.RESPONSE_VALIDATED,
                DispatchState.COMPLETED,
            ],
        )
        self.assertEqual(self.transport.calls, 1)
        self.assertEqual(self.calls["release"], 1)
        self.assertEqual(self.receipts, list(result.receipts))

    def test_policy_denial_stops_before_budget_and_transport(self):
        with self.assertRaises(DispatchRejected):
            self.make_dispatcher(authorize=lambda plan: False).dispatch(self.plan)
        self.assertEqual([r.state for r in self.receipts], [
            DispatchState.PLANNED, DispatchState.FAILED,
        ])
        self.assertEqual(self.calls["budget"], 0)
        self.assertEqual(self.transport.calls, 0)

    def test_budget_denial_stops_before_transport(self):
        with self.assertRaises(DispatchRejected):
            self.make_dispatcher(reserve_budget=lambda plan: False).dispatch(self.plan)
        self.assertEqual(self.receipts[-1].state, DispatchState.FAILED)
        self.assertEqual(self.transport.calls, 0)

    def test_unavailable_reservation_stops_before_transport(self):
        with self.assertRaises(DispatchRejected):
            self.make_dispatcher(verify_reservation=lambda plan: False).dispatch(self.plan)
        self.assertEqual(self.receipts[-1].state, DispatchState.FAILED)
        self.assertEqual(self.transport.calls, 0)

    def test_transport_identity_mismatch_releases_without_sending(self):
        self.transport.authenticated_worker_id = "worker-forged"
        with self.assertRaises(DispatchRejected):
            self.make_dispatcher().dispatch(self.plan)
        self.assertEqual(self.transport.calls, 0)
        self.assertEqual(self.calls["release"], 1)
        self.assertEqual(self.receipts[-1].state, DispatchState.FAILED)

    def test_final_policy_recheck_denial_releases_without_sending(self):
        with self.assertRaises(DispatchRejected):
            self.make_dispatcher(pre_dispatch_check=lambda plan: False).dispatch(self.plan)
        self.assertEqual(self.transport.calls, 0)
        self.assertEqual(self.calls["release"], 1)
        self.assertEqual(self.receipts[-1].state, DispatchState.FAILED)

    def test_transport_timeout_requires_reconciliation_and_never_releases(self):
        self.transport.response = WorkerTransportTimeout("timeout")
        with self.assertRaises(DispatchReconciliationRequired):
            self.make_dispatcher().dispatch(self.plan)
        self.assertEqual(self.transport.calls, 1)
        self.assertEqual(self.receipts[-1].state, DispatchState.RECONCILIATION_REQUIRED)
        self.assertEqual(self.calls["release"], 0)

    def test_malformed_response_is_quarantined_and_never_released(self):
        self.transport.response = b"not-json"
        with self.assertRaises(DispatchQuarantined):
            self.make_dispatcher().dispatch(self.plan)
        self.assertEqual(self.receipts[-1].state, DispatchState.QUARANTINED)
        self.assertEqual(self.calls["release"], 0)

    def test_late_response_requires_reconciliation(self):
        self.transport.on_exchange = lambda: setattr(
            self.clock, "value", self.clock.value + 101_000_000
        )
        with self.assertRaises(DispatchReconciliationRequired):
            self.make_dispatcher().dispatch(self.plan)
        self.assertEqual(self.receipts[-1].state, DispatchState.RECONCILIATION_REQUIRED)
        self.assertEqual(self.calls["release"], 0)

    def test_receipt_failure_before_dispatch_prevents_transport(self):
        def fail(plan, receipt):
            raise OSError("private audit detail")
        with self.assertRaises(DispatchAuditError):
            self.make_dispatcher(record_receipt=fail).dispatch(self.plan)
        self.assertEqual(self.transport.calls, 0)

    def test_receipt_failure_after_dispatch_requires_reconciliation(self):
        def fail_on_response(plan, receipt):
            if receipt.state is DispatchState.RESPONSE_RECEIVED:
                raise OSError("private audit detail")
            self.receipts.append(receipt)
        with self.assertRaises(DispatchReconciliationRequired):
            self.make_dispatcher(record_receipt=fail_on_response).dispatch(self.plan)
        self.assertEqual(self.transport.calls, 1)
        self.assertEqual(self.receipts[-1].state, DispatchState.DISPATCH_STARTED)
        self.assertEqual(self.calls["release"], 0)

    def test_callback_cannot_mutate_the_internal_request_snapshot(self):
        def mutate(plan):
            plan.request.input["value"] = 999
            return True
        result = self.make_dispatcher(authorize=mutate).dispatch(self.plan)
        self.assertIn(b'"value":5', self.transport.last_request)
        self.assertEqual(result.response.output, {"value": 120})

    def test_backwards_clock_after_response_requires_reconciliation(self):
        values = iter((1_000_000_000, 1_100_000_000, 999_000_000))
        dispatcher = self.make_dispatcher(monotonic_ns=lambda: next(values))
        with self.assertRaises(DispatchReconciliationRequired):
            dispatcher.dispatch(self.plan)
        self.assertEqual(self.receipts[-1].state, DispatchState.RECONCILIATION_REQUIRED)
        self.assertEqual(self.calls["release"], 0)

    def test_invalid_clock_after_response_requires_reconciliation(self):
        values = iter((1_000_000_000, 1_100_000_000, "invalid"))
        dispatcher = self.make_dispatcher(monotonic_ns=lambda: next(values))
        with self.assertRaises(DispatchReconciliationRequired):
            dispatcher.dispatch(self.plan)
        self.assertEqual(self.receipts[-1].state, DispatchState.RECONCILIATION_REQUIRED)
        self.assertEqual(self.calls["release"], 0)

    def test_policy_denial_releases_the_committed_reservation(self):
        with self.assertRaises(DispatchRejected):
            self.make_dispatcher(authorize=lambda plan: False).dispatch(self.plan)
        self.assertEqual(self.calls["release"], 1)
        self.assertEqual(self.transport.calls, 0)

    def test_budget_denial_releases_the_committed_reservation(self):
        with self.assertRaises(DispatchRejected):
            self.make_dispatcher(reserve_budget=lambda plan: False).dispatch(self.plan)
        self.assertEqual(self.calls["release"], 1)
        self.assertEqual(self.transport.calls, 0)

    def test_reservation_change_after_budget_stops_and_releases(self):
        checks = iter((True, False))
        dispatcher = self.make_dispatcher(
            verify_reservation=lambda plan: next(checks),
        )
        with self.assertRaises(DispatchRejected):
            dispatcher.dispatch(self.plan)
        self.assertEqual(self.receipts[-1].state, DispatchState.FAILED)
        self.assertEqual(self.calls["release"], 1)
        self.assertEqual(self.transport.calls, 0)

    def test_receipt_failure_before_dispatch_releases_verified_reservation(self):
        def fail(plan, receipt):
            if receipt.state is DispatchState.POLICY_CHECKED:
                raise OSError("private audit detail")
            self.receipts.append(receipt)
        with self.assertRaises(DispatchAuditError):
            self.make_dispatcher(record_receipt=fail).dispatch(self.plan)
        self.assertEqual(self.calls["release"], 1)
        self.assertEqual(self.transport.calls, 0)

    def test_release_failure_after_policy_denial_requires_reconciliation(self):
        with self.assertRaises(DispatchReconciliationRequired):
            self.make_dispatcher(
                authorize=lambda plan: False,
                release_reservation=lambda plan: False,
            ).dispatch(self.plan)
        self.assertEqual(self.receipts[-1].state, DispatchState.RECONCILIATION_REQUIRED)
        self.assertEqual(self.transport.calls, 0)

    def test_dispatch_plan_rejects_unsupported_protocol_version(self):
        from dataclasses import replace
        with self.assertRaises(DispatchContractError):
            replace(self.plan, protocol_version=2)

    def test_transport_identity_is_rechecked_after_dispatch_receipt(self):
        def mutate_identity(plan, receipt):
            self.receipts.append(receipt)
            if receipt.state is DispatchState.DISPATCH_STARTED:
                self.transport.authenticated_worker_id = "worker-forged"
        with self.assertRaises(DispatchRejected):
            self.make_dispatcher(record_receipt=mutate_identity).dispatch(self.plan)
        self.assertEqual(self.transport.calls, 0)
        self.assertEqual(self.calls["release"], 1)
        self.assertEqual(self.receipts[-1].state, DispatchState.FAILED)

    def test_slow_response_receipt_persistence_cannot_extend_deadline(self):
        def slow_sink(plan, receipt):
            self.receipts.append(receipt)
            if receipt.state is DispatchState.RESPONSE_VALIDATED:
                self.clock.value += 101_000_000
        with self.assertRaises(DispatchReconciliationRequired):
            self.make_dispatcher(record_receipt=slow_sink).dispatch(self.plan)
        self.assertEqual(self.receipts[-1].state, DispatchState.RECONCILIATION_REQUIRED)
        self.assertEqual(self.calls["release"], 0)

    def test_worker_reported_failure_is_a_valid_completed_exchange(self):
        self.transport.response = WorkerResponse(
            self.request.request_id, "worker-1", "failed", 1,
            error="worker reported failure",
        ).to_json().encode("utf-8")
        result = self.make_dispatcher().dispatch(self.plan)
        self.assertEqual(result.response.status, "failed")
        self.assertEqual(result.receipts[-1].state, DispatchState.COMPLETED)


if __name__ == "__main__":
    unittest.main()
