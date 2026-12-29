"""Issue #246 item 2: supervisor operational contract gap tests.

Covers concurrent supervisors, interrupted/invalid acknowledgement, and
worker loss / identity revalidation during reconciliation. Repeated
restarts, pending expiry, and committed recovery are covered by
test_durable_worker_restart.py and test_sqlite_worker_registry.py; the
contract text lives in docs/NEXUS_SUPERVISOR_OPERATIONAL_CONTRACT.md.
"""

import os
import tempfile
import unittest

from capri_runtime import (
    AssistantTurn,
    HostAuthorityResolver,
    InMemoryAuditSink,
    PosixSupervisorLock,
    SQLiteSecurityStore,
    SQLiteSessionStore,
    SQLiteTaskStore,
    SQLiteWorkerRegistry,
    ToolExecutionBridge,
    ToolExecutor,
    ToolOrchestrator,
    ToolRegistry,
    WorkerDescriptor,
)
from capri_runtime.host_runtime import CapriHostRuntime, HostRuntimeError
from capri_runtime.tools import ToolValidationError


class _Adapter:
    def complete_with_tools(self, session_id, history, tools):
        return AssistantTurn(content="contract-test")


@unittest.skipUnless(os.name == "posix", "POSIX flock is required")
class SupervisorOperationalContract246Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        os.chmod(self.temp.name, 0o700)
        self.tasks_path = os.path.join(self.temp.name, "tasks.sqlite3")
        self.audit_path = os.path.join(self.temp.name, "audit.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def _host(self, task_store, audit_store):
        sessions = SQLiteSessionStore(
            os.path.join(self.temp.name, "sessions.sqlite3"),
            max_output_chars=131_072,
        )
        bridge = ToolExecutionBridge(ToolExecutor(ToolRegistry(), InMemoryAuditSink()))
        return CapriHostRuntime(
            HostAuthorityResolver(
                authenticate=lambda c: {"alice-token": "alice"}.get(c),
                permissions_for=lambda principal_id: (),
            ),
            sessions,
            ToolOrchestrator(_Adapter(), bridge),
            security_mode="compatibility",
            task_store=task_store,
            worker_registry=SQLiteWorkerRegistry(task_store),
            worker_identity_resolver=lambda c: {"worker-token": "worker-1"}.get(c),
            worker_descriptor_resolver=lambda worker_id, proposed: WorkerDescriptor(
                worker_id, (1,), ("math.factorial",), priority=5,
                max_concurrency=1, enabled=True, revision=1,
            ),
            worker_observer_authorizer=lambda c, worker_id: (
                c == "monitor-token" and worker_id == "worker-1"
            ),
            worker_unreserved_in_flight_resolver=lambda worker_id: 0,
            worker_policy_resolver=lambda p, t, cap: {"worker-1"},
            worker_lifecycle_audit_sink=audit_store,
        )

    def _seed_pending_reservation(self):
        task_store = SQLiteTaskStore(self.tasks_path)
        audit_store = SQLiteSecurityStore(self.audit_path)
        host = self._host(task_store, audit_store)
        host.register_worker(
            "worker-token",
            WorkerDescriptor("worker-1", (1,), ("math.factorial",), max_concurrency=1),
        )
        host.heartbeat_worker("monitor-token", "worker-1")
        task = task_store.create_for_principal(
            "alice", [{"tool": "collect", "input": {"scope": "contract"}}],
        )
        pending = host.reserve_worker_candidate(
            "alice-token", task.task_id, "math.factorial", 1,
        )
        self.assertIsNotNone(pending)
        return task

    def test_concurrent_supervisors_second_times_out_until_release(self):
        path = os.path.join(self.temp.name, "supervisor.lock")
        first = PosixSupervisorLock(path, timeout_seconds=0.05)
        second = PosixSupervisorLock(path, timeout_seconds=0.05)
        try:
            with first:
                # A second supervisor must not race acknowledgement.
                with self.assertRaises(TimeoutError):
                    with second:
                        pass
            with second:
                pass
        finally:
            first.close()
            second.close()

    def test_invalid_acknowledgement_leaves_gate_closed(self):
        self._seed_pending_reservation()
        reopened_audit = SQLiteSecurityStore(self.audit_path)
        self.assertTrue(reopened_audit.worker_lifecycle_reconciliation_required())
        for bad_note in ("", "x" * 1025, None):
            with self.assertRaises(ToolValidationError):
                reopened_audit.acknowledge_worker_lifecycle_reconciliation(bad_note)
            self.assertTrue(
                reopened_audit.worker_lifecycle_reconciliation_required()
            )
        with self.assertRaisesRegex(HostRuntimeError, "pending operations"):
            self._host(SQLiteTaskStore(self.tasks_path), reopened_audit)

    def test_acknowledgement_is_durable_across_interrupted_startup(self):
        task = self._seed_pending_reservation()
        audit = SQLiteSecurityStore(self.audit_path)
        self.assertTrue(audit.acknowledge_worker_lifecycle_reconciliation(
            "Supervisor fenced prior host, verified worker identity and load",
        ))
        # Simulate dying after ack commit, before host construction: a fresh
        # supervisor can construct the host and recover the reservation.
        host = self._host(
            SQLiteTaskStore(self.tasks_path), SQLiteSecurityStore(self.audit_path),
        )
        recovered = host.get_worker_reservation_for_task("alice-token", task.task_id)
        self.assertIsNotNone(recovered)
        self.assertEqual(recovered.principal_id, "alice")

    def test_worker_loss_and_identity_revalidation_after_restart(self):
        self._seed_pending_reservation()
        audit = SQLiteSecurityStore(self.audit_path)
        self.assertTrue(audit.acknowledge_worker_lifecycle_reconciliation(
            "Supervisor fenced prior host; worker identity to be revalidated",
        ))
        host = self._host(SQLiteTaskStore(self.tasks_path), audit)
        # Wrong transport identity and worker-as-supervisor are rejected:
        # identity from a payload or prior process is not revalidation.
        with self.assertRaises(HostRuntimeError):
            host.register_worker(
                "forged-token",
                WorkerDescriptor("worker-1", (1,), ("math.factorial",),
                                 max_concurrency=1),
            )
        with self.assertRaises(HostRuntimeError):
            host.heartbeat_worker("worker-token", "worker-1")
        # Correct supervisor credential revalidates liveness.
        snapshot = host.heartbeat_worker("monitor-token", "worker-1")
        self.assertEqual(snapshot.descriptor.worker_id, "worker-1")


if __name__ == "__main__":
    unittest.main()
