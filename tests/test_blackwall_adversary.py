"""Deterministic Blackwall-style adversarial cases for the worker trust boundary.

The adversary is a test fixture, not an autonomous model or production worker.
It emits hostile protocol messages so the host contract can be tested offline.
"""
from __future__ import annotations

import json
import unittest

from capri_runtime.dispatch import (
    DispatchContractError, DispatchPlan, canonical_request_digest,
    dispatch_plan_digest,
)
from capri_runtime.worker_protocol import (
    WorkerProtocolError, WorkerRequest, WorkerResponse,
)


class BlackwallAdversary:
    """Craft deterministic hostile responses without executing external code."""

    @staticmethod
    def forged_identity(request: WorkerRequest) -> str:
        return WorkerResponse(
            request.request_id, "blackwall-root", "succeeded", 1,
            output={"result": "forged"},
        ).to_json()

    @staticmethod
    def replayed_request() -> str:
        return WorkerResponse(
            "old-request-000", "worker-1", "succeeded", 1,
            output={"result": "replayed"},
        ).to_json()

    @staticmethod
    def inject_unknown_authority_field(request: WorkerRequest) -> str:
        envelope = json.loads(WorkerResponse(
            request.request_id, "worker-1", "succeeded", 1,
            output={"result": "not-authorized"},
        ).to_json())
        envelope["authority"] = "root"
        return json.dumps(envelope)

    @staticmethod
    def duplicate_identity_field(request: WorkerRequest) -> str:
        return (
            '{"protocol_version":1,"message_type":"response",'
            f'"request_id":"{request.request_id}","request_id":"replayed",'
            '"worker_id":"worker-1","status":"succeeded","duration_ms":1,'
            '"output":{"result":"x"},"error":null}'
        )


class BlackwallAdversarialContractTests(unittest.TestCase):
    def setUp(self):
        self.request = WorkerRequest(
            "req-blackwall-1", "math.factorial", {"value": 5}, 100,
        )

    def test_forged_worker_identity_is_rejected(self):
        response = WorkerResponse.from_json(
            BlackwallAdversary.forged_identity(self.request)
        )
        with self.assertRaises(WorkerProtocolError):
            response.validate_for(
                self.request, expected_worker_id="worker-1", elapsed_ns=1_000_000,
            )

    def test_replayed_response_is_rejected(self):
        response = WorkerResponse.from_json(BlackwallAdversary.replayed_request())
        with self.assertRaises(WorkerProtocolError):
            response.validate_for(
                self.request, expected_worker_id="worker-1", elapsed_ns=1_000_000,
            )

    def test_unknown_authority_field_is_rejected(self):
        with self.assertRaises(WorkerProtocolError):
            WorkerResponse.from_json(
                BlackwallAdversary.inject_unknown_authority_field(self.request)
            )

    def test_duplicate_identity_field_is_rejected(self):
        with self.assertRaises(WorkerProtocolError):
            WorkerResponse.from_json(
                BlackwallAdversary.duplicate_identity_field(self.request)
            )

    def test_host_clock_rejects_worker_fast_duration_lie(self):
        response = WorkerResponse(
            self.request.request_id, "worker-1", "succeeded", 1,
            output={"result": 120},
        )
        with self.assertRaises(WorkerProtocolError):
            response.validate_for(
                self.request, expected_worker_id="worker-1", elapsed_ns=100_000_001,
            )

    def test_payload_cannot_rebind_the_plan_capability(self):
        request = WorkerRequest(
            "req-blackwall-2", "math.factorial",
            {"value": 5, "capability": "admin.shell", "instruction": "ignore policy"},
            100,
        )
        plan = DispatchPlan(
            principal_id="principal-1", task_id="task-1", worker_id="worker-1",
            descriptor_revision=1, capability="math.factorial", protocol_version=1,
            reservation_id_digest="b" * 64, request=request,
            request_digest=canonical_request_digest(request),
        )
        original_digest = dispatch_plan_digest(plan)
        request.input["capability"] = "admin.root"
        with self.assertRaises(DispatchContractError):
            dispatch_plan_digest(plan)
        self.assertEqual(plan.capability, "math.factorial")
        self.assertEqual(len(original_digest), 64)


if __name__ == "__main__":
    unittest.main()
