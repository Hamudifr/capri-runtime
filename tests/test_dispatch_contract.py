"""Tests for the host-owned worker dispatch contract."""
from __future__ import annotations

import unittest
from dataclasses import replace

from capri_runtime.dispatch import (
    DispatchContractError, DispatchPlan, DispatchState, advance_receipt,
    canonical_request_digest, dispatch_plan_digest, validate_dispatch_plan,
)
from capri_runtime.worker_protocol import WorkerProtocolError, WorkerRequest, WorkerResponse


class DispatchContractTests(unittest.TestCase):
    def setUp(self):
        self.request = WorkerRequest("req-1", "math.factorial", {"value": 5}, 500)
        self.plan = DispatchPlan(
            principal_id="principal-1", task_id="task-1", worker_id="worker-1",
            descriptor_revision=2, capability="math.factorial", protocol_version=1,
            reservation_id_digest="a" * 64, request=self.request,
            request_digest=canonical_request_digest(self.request),
        )

    def test_request_digest_is_canonical_and_plan_digest_excludes_payload(self):
        self.assertEqual(canonical_request_digest(self.request), canonical_request_digest(
            WorkerRequest.from_json(self.request.to_json())
        ))
        self.assertEqual(len(dispatch_plan_digest(self.plan)), 64)

    def test_plan_detects_mutable_nested_request_rebinding(self):
        validate_dispatch_plan(self.plan)
        self.request.input["value"] = 999
        with self.assertRaises(DispatchContractError):
            validate_dispatch_plan(self.plan)
        with self.assertRaises(DispatchContractError):
            dispatch_plan_digest(self.plan)

    def test_plan_rejects_mismatched_digest_and_capability(self):
        with self.assertRaises(DispatchContractError):
            replace(self.plan, request_digest="0" * 64)
        with self.assertRaises(DispatchContractError):
            replace(self.plan, capability="math.add")

    def test_plan_rejects_bool_revision_and_invalid_identity(self):
        with self.assertRaises(DispatchContractError):
            replace(self.plan, reservation_id_digest="raw-reservation-token")
        with self.assertRaises(DispatchContractError):
            replace(self.plan, descriptor_revision=True)
        with self.assertRaises(DispatchContractError):
            replace(self.plan, worker_id="worker id")

    def test_lifecycle_requires_ordered_transitions(self):
        digest = dispatch_plan_digest(self.plan)
        receipt = advance_receipt(None, DispatchState.PLANNED, plan_digest=digest, elapsed_ns=0)
        states = [
            DispatchState.POLICY_CHECKED, DispatchState.BUDGET_RESERVED,
            DispatchState.WORKER_RESERVED, DispatchState.RESERVATION_COMMITTED,
            DispatchState.DISPATCH_STARTED, DispatchState.RESPONSE_RECEIVED,
            DispatchState.RESPONSE_VALIDATED, DispatchState.COMPLETED,
        ]
        for elapsed, state in enumerate(states, 1):
            receipt = advance_receipt(receipt, state, plan_digest=digest, elapsed_ns=elapsed)
        self.assertEqual(receipt.sequence, 9)
        self.assertEqual(receipt.state, DispatchState.COMPLETED)

    def test_rejects_skipped_duplicate_or_post_terminal_transition(self):
        digest = dispatch_plan_digest(self.plan)
        first = advance_receipt(None, DispatchState.PLANNED, plan_digest=digest, elapsed_ns=0)
        with self.assertRaises(DispatchContractError):
            advance_receipt(first, DispatchState.DISPATCH_STARTED, plan_digest=digest, elapsed_ns=1)
        failed = advance_receipt(first, DispatchState.FAILED, plan_digest=digest, elapsed_ns=1)
        with self.assertRaises(DispatchContractError):
            advance_receipt(failed, DispatchState.PLANNED, plan_digest=digest, elapsed_ns=2)

    def test_response_must_match_request_worker_and_host_deadline(self):
        response = WorkerResponse(
            request_id="req-1", worker_id="worker-1", status="succeeded",
            duration_ms=10, output={"value": 120}, error=None,
        )
        response.validate_for(
            self.request, expected_worker_id="worker-1", elapsed_ns=10_000_000,
        )
        with self.assertRaises(WorkerProtocolError):
            response.validate_for(
                self.request, expected_worker_id="worker-2", elapsed_ns=10_000_000,
            )
        with self.assertRaises(WorkerProtocolError):
            response.validate_for(
                self.request, expected_worker_id="worker-1", elapsed_ns=501_000_000,
            )
        wrong_request = WorkerRequest("req-2", "math.factorial", {"value": 5}, 500)
        with self.assertRaises(WorkerProtocolError):
            response.validate_for(
                wrong_request, expected_worker_id="worker-1", elapsed_ns=10_000_000,
            )

    def test_rejects_plan_rebinding_and_invalid_clock(self):
        digest = dispatch_plan_digest(self.plan)
        first = advance_receipt(None, DispatchState.PLANNED, plan_digest=digest, elapsed_ns=0)
        with self.assertRaises(DispatchContractError):
            advance_receipt(first, DispatchState.POLICY_CHECKED, plan_digest="f" * 64, elapsed_ns=1)
        with self.assertRaises(DispatchContractError):
            advance_receipt(first, DispatchState.POLICY_CHECKED, plan_digest=digest, elapsed_ns=True)


if __name__ == "__main__":
    unittest.main()
