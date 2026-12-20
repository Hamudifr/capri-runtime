"""Security tests for the Phase 9 Phase 3 authority-lifecycle hardening.

Covers GPT's adversarial-review findings:
- Child seals must never outlive their parent (for_operation + delegate).
- The production startup invariant enforces the expiration/replay lifecycle
  policy (seals expire by default, replay protection enabled, max age set).
- Replay consumption is pluggable and the durable FileReplayStore coordinates
  across process instances (survives restarts, blocks cross-process replay).
"""
import os
import stat
import fcntl
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

try:
    import nacl  # noqa: F401
    _HAS_NACL = True
except ImportError:
    _HAS_NACL = False
from capri_runtime.testing import make_authority
from capri_runtime.trust_boundary import (
    FileReplayStore,
    InMemoryReplayStore,
    TrustBoundaryError,
    TrustLevel,
)
from capri_runtime.tools import (
    ExecutionContext,
    HostAuthorityError,
    HostAuthorityResolver,
    InMemoryAuditSink,
    ToolExecutor,
    ToolRegistry,
    validate_provenance_configuration,
)


@unittest.skipUnless(_HAS_NACL, "PyNaCl provenance extra not installed")
class ExpiryInheritanceTests(unittest.TestCase):
    """T_child <= T_parent: a child must never outlive its parent."""

    def setUp(self):
        self.issuer, self.verifier = make_authority()

    def test_delegate_child_capped_to_parent_expiry(self):
        parent = self.issuer.issue(
            "alice", {"tools:read"}, TrustLevel.USER, ttl_seconds=10)
        child = self.issuer.delegate(parent, {"tools:read"})
        self.assertEqual(child.expires_at, parent.expires_at,
                         "delegated child must not outlive the parent")

    def test_for_operation_child_capped_to_parent_expiry(self):
        parent = self.issuer.issue(
            "alice", {"tools:read"}, TrustLevel.USER, ttl_seconds=10)
        resolver = HostAuthorityResolver(
            lambda c: "alice", lambda p: ("tools:read",),
            provenance_issuer=self.issuer)
        ctx = ExecutionContext(
            "alice", frozenset({"tools:read"}), None, TrustLevel.USER, parent)
        new_ctx = resolver.for_operation(ctx, "op-bound")
        self.assertEqual(
            new_ctx.provenance_seal.expires_at, parent.expires_at,
            "operation-converted child must not outlive the parent")

    def test_child_does_not_extend_longer_than_parent(self):
        parent = self.issuer.issue(
            "alice", {"tools:read"}, TrustLevel.USER, ttl_seconds=3600)
        child = self.issuer.delegate(parent, {"tools:read"})
        self.assertLessEqual(child.expires_at, parent.expires_at)


@unittest.skipUnless(_HAS_NACL, "PyNaCl provenance extra not installed")
class LifecyclePolicyTests(unittest.TestCase):
    """Startup validation must enforce the expiration/replay policy."""

    def _build(self, issuer, verifier):
        resolver = HostAuthorityResolver(
            lambda c: "alice", lambda p: ("tools:read",),
            provenance_issuer=issuer)
        executor = ToolExecutor(
            ToolRegistry(), InMemoryAuditSink(), provenance_verifier=verifier)
        return resolver, executor

    def test_lifecycle_compliant_configuration_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            issuer, verifier = make_authority(
                enforce_lifecycle=True,
                replay_store=FileReplayStore(os.path.join(directory, "replay.store")),
            )
            validate_provenance_configuration(*self._build(issuer, verifier))

    def test_process_local_replay_store_is_not_production_compliant(self):
        issuer, verifier = make_authority(enforce_lifecycle=True)
        with self.assertRaisesRegex(HostAuthorityError, "durable shared replay store"):
            validate_provenance_configuration(*self._build(issuer, verifier))

    def test_durable_replay_store_must_implement_atomic_consume_contract(self):
        class BrokenDurableStore:
            durable = True

        issuer, verifier = make_authority(
            enforce_lifecycle=True,
            replay_store=BrokenDurableStore(),
        )
        with self.assertRaisesRegex(HostAuthorityError, "durable shared replay store"):
            validate_provenance_configuration(*self._build(issuer, verifier))

    def test_missing_default_ttl_refused(self):
        issuer, verifier = make_authority(enforce_lifecycle=False)
        with self.assertRaises(HostAuthorityError):
            validate_provenance_configuration(*self._build(issuer, verifier))

    def test_replay_disabled_refused(self):
        issuer, _ = make_authority(enforce_lifecycle=True)
        from capri_runtime.trust_boundary import ProvenanceVerifier
        with tempfile.TemporaryDirectory() as directory:
            verifier = ProvenanceVerifier(
                issuer.public_key, expected_issuer_id=issuer.issuer_id,
                replay_protection=False, max_age_seconds=3600,
                replay_store=FileReplayStore(os.path.join(directory, "replay.store")))
            with self.assertRaises(HostAuthorityError):
                validate_provenance_configuration(*self._build(issuer, verifier))

    def test_missing_max_age_refused(self):
        issuer, _ = make_authority(enforce_lifecycle=True)
        from capri_runtime.trust_boundary import ProvenanceVerifier
        with tempfile.TemporaryDirectory() as directory:
            verifier = ProvenanceVerifier(
                issuer.public_key, expected_issuer_id=issuer.issuer_id,
                replay_protection=True, max_age_seconds=None,
                replay_store=FileReplayStore(os.path.join(directory, "replay.store")))
            with self.assertRaises(HostAuthorityError):
                validate_provenance_configuration(*self._build(issuer, verifier))


@unittest.skipUnless(_HAS_NACL, "PyNaCl provenance extra not installed")
class ReplayStoreTests(unittest.TestCase):
    """Replay consumption is pluggable and durable across instances."""

    def test_inmemory_store_blocks_replay(self):
        store = InMemoryReplayStore()
        self.assertTrue(store.consume("issuer", "n1"))
        self.assertFalse(store.consume("issuer", "n1"))
        self.assertTrue(store.consume("issuer", "n2"))

    def test_file_store_is_durable_and_cross_instance(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "replay.store")
            store1 = FileReplayStore(path)
            store2 = FileReplayStore(path)  # a separate open file description
            self.assertTrue(store1.consume("issuer", "n1"))
            self.assertFalse(store2.consume("issuer", "n1"))
            self.assertTrue(store2.consume("issuer", "n2"))

    def test_file_store_blocks_replay_across_process_restarts(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "replay.store")
            script = (
                "import sys; "
                "from capri_runtime.trust_boundary import FileReplayStore; "
                "print(FileReplayStore(sys.argv[1]).consume('issuer', 'restart-nonce'))"
            )
            first = subprocess.run(
                [sys.executable, "-c", script, path],
                cwd=os.getcwd(), capture_output=True, text=True, check=True,
            )
            second = subprocess.run(
                [sys.executable, "-c", script, path],
                cwd=os.getcwd(), capture_output=True, text=True, check=True,
            )
            self.assertEqual(first.stdout.strip(), "True")
            self.assertEqual(second.stdout.strip(), "False")

    def test_file_store_serializes_simultaneous_process_consumers(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "replay.store")
            FileReplayStore(path).consume("issuer", "seed")
            lock_path = path + ".lock"
            script = (
                "import sys; "
                "from pathlib import Path; "
                "from capri_runtime.trust_boundary import FileReplayStore; "
                "Path(sys.argv[2]).write_text('ready'); "
                "print(FileReplayStore(sys.argv[1]).consume('issuer', 'race-nonce'))"
            )
            ready_paths = [os.path.join(d, f"ready-{i}") for i in range(2)]
            processes = []
            with open(lock_path, "a+b") as held_lock:
                fcntl.flock(held_lock, fcntl.LOCK_EX)
                try:
                    for ready_path in ready_paths:
                        processes.append(subprocess.Popen(
                            [sys.executable, "-c", script, path, ready_path],
                            cwd=os.getcwd(), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True,
                        ))
                    deadline = time.monotonic() + 10
                    while not all(os.path.exists(p) for p in ready_paths):
                        if time.monotonic() >= deadline:
                            self.fail("concurrent replay consumers did not become ready")
                        if any(p.poll() is not None for p in processes):
                            self.fail("a concurrent replay consumer exited before lock release")
                        time.sleep(0.005)
                    # Both children have announced immediately before consume().
                    # Keep the parent lock held briefly so both contend on flock.
                    time.sleep(0.05)
                    if any(p.poll() is not None for p in processes):
                        self.fail("a consumer bypassed the held interprocess lock")
                finally:
                    fcntl.flock(held_lock, fcntl.LOCK_UN)

            results = []
            for process in processes:
                stdout, stderr = process.communicate(timeout=10)
                self.assertEqual(process.returncode, 0, stderr)
                results.append(stdout.strip())
            self.assertEqual(sorted(results), ["False", "True"])

    def test_verifier_uses_durable_store(self):
        issuer, _ = make_authority(enforce_lifecycle=True)
        with tempfile.TemporaryDirectory() as d:
            from capri_runtime.trust_boundary import ProvenanceVerifier
            store = FileReplayStore(os.path.join(d, "replay.store"))
            verifier = ProvenanceVerifier(
                issuer.public_key, expected_issuer_id=issuer.issuer_id,
                replay_protection=True, max_age_seconds=3600,
                replay_store=store)
            seal = issuer.issue(
                "alice", {"tools:read"}, TrustLevel.USER, ttl_seconds=3600)
            ctx = ExecutionContext(
                "alice", frozenset({"tools:read"}), None, TrustLevel.USER, seal)
            self.assertTrue(verifier.verify(seal, ctx))
            self.assertFalse(verifier.verify(seal, ctx))


@unittest.skipUnless(_HAS_NACL, "PyNaCl provenance extra not installed")
class ReplayToMintHardeningTests(unittest.TestCase):
    """Regression tests for the replay-to-mint gap (pen-test finding).

    for_operation() and delegate() must consume the parent seal's nonce so a
    captured parent cannot be replayed to mint unlimited valid children.
    """

    def setUp(self):
        self.issuer, self.verifier = make_authority(enforce_lifecycle=True)
        self.resolver = HostAuthorityResolver(
            lambda c: "alice", lambda p: ("tools:read",),
            provenance_issuer=self.issuer)

    def test_for_operation_consumes_parent_nonce(self):
        seal = self.issuer.issue(
            "alice", {"tools:read"}, TrustLevel.USER, ttl_seconds=3600)
        ctx = ExecutionContext(
            "alice", frozenset({"tools:read"}), None, TrustLevel.USER, seal)
        # First transformation succeeds.
        child = self.resolver.for_operation(ctx, "op-first")
        self.assertIsNotNone(child.provenance_seal)
        # Second transformation from the SAME parent must fail (nonce consumed).
        with self.assertRaises(HostAuthorityError):
            self.resolver.for_operation(ctx, "op-second")

    def test_delegate_consumes_parent_nonce(self):
        parent = self.issuer.issue(
            "alice", {"tools:read"}, TrustLevel.USER, ttl_seconds=3600)
        child = self.issuer.delegate(parent, {"tools:read"})
        self.assertIsNotNone(child)
        # A second delegation from the same parent must fail (nonce consumed).
        with self.assertRaises(TrustBoundaryError):
            self.issuer.delegate(parent, {"tools:read"})

    def test_issue_rejects_invalid_operation_id(self):
        with self.assertRaises(TrustBoundaryError):
            self.issuer.issue(
                "alice", {"tools:read"}, TrustLevel.USER,
                operation_id="not valid", ttl_seconds=3600)

    def test_invalid_delegate_operation_id_does_not_consume_parent(self):
        parent = self.issuer.issue(
            "alice", {"tools:read"}, TrustLevel.USER, ttl_seconds=3600)
        with self.assertRaises(TrustBoundaryError):
            self.issuer.delegate(
                parent, {"tools:read"}, operation_id="not valid")
        # A rejected request must leave the parent usable for a valid child.
        child = self.issuer.delegate(
            parent, {"tools:read"}, operation_id="op-valid")
        self.assertEqual(child.operation_id, "op-valid")

    def test_failed_transformation_does_not_consume_parent(self):
        # A FAILED for_operation (e.g. op-swap) must not burn the parent nonce.
        seal = self.issuer.issue(
            "alice", {"tools:read"}, TrustLevel.USER, operation_id="op-A",
            ttl_seconds=3600)
        ctx = ExecutionContext(
            "alice", frozenset({"tools:read"}), "op-A", TrustLevel.USER, seal)
        with self.assertRaises(HostAuthorityError):
            self.resolver.for_operation(ctx, "op-B")
        # Parent still usable for a valid transformation.
        ok = self.resolver.for_operation(ctx, "op-A")
        self.assertIsNotNone(ok.provenance_seal)


@unittest.skipUnless(_HAS_NACL, "PyNaCl provenance extra not installed")
class FileReplayStoreTamperTests(unittest.TestCase):
    """FileReplayStore must fail closed on deletion / header tampering."""

    def test_deletion_of_store_file_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            store = FileReplayStore(os.path.join(d, "replay.store"))
            self.assertTrue(store.consume("issuer", "n1"))
            # Delete the store file (but not the .epoch sidecar).
            os.remove(os.path.join(d, "replay.store"))
            # Must fail closed, not treat the store as empty.
            self.assertFalse(store.consume("issuer", "n2"))

    def test_header_tamper_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "replay.store")
            store = FileReplayStore(path)
            self.assertTrue(store.consume("issuer", "n1"))
            # Corrupt the header line.
            with open(path, "r") as f:
                content = f.read()
            newline = chr(10)
            body = content.split(newline, 1)[1] if newline in content else ""
            with open(path, "w") as f:
                f.write("GARBAGE" + newline + body)
            self.assertFalse(store.consume("issuer", "n2"))


@unittest.skipUnless(_HAS_NACL, "PyNaCl provenance extra not installed")
class FileReplayStoreDirectoryDurabilityTests(unittest.TestCase):
    """Directory entries must be durable, not only file contents."""

    def test_first_use_fsyncs_epoch_and_store_directory_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            store = FileReplayStore(os.path.join(directory, "replay.store"))
            real_fsync = os.fsync
            directory_syncs = []

            def record_fsync(fd):
                if stat.S_ISDIR(os.fstat(fd).st_mode):
                    directory_syncs.append(fd)
                return real_fsync(fd)

            with patch("capri_runtime.trust_boundary.os.fsync", side_effect=record_fsync):
                self.assertTrue(store.consume("issuer", "nonce-1"))

            # One sync follows the epoch sidecar rename and one follows
            # creation of the replay-store file itself.
            self.assertEqual(len(directory_syncs), 2)

    def test_directory_fsync_failure_leaves_store_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            store = FileReplayStore(os.path.join(directory, "replay.store"))
            real_fsync = os.fsync

            def fail_directory_fsync(fd):
                if stat.S_ISDIR(os.fstat(fd).st_mode):
                    raise OSError("directory fsync failed")
                return real_fsync(fd)

            with patch("capri_runtime.trust_boundary.os.fsync", side_effect=fail_directory_fsync):
                with self.assertRaises(OSError):
                    store.consume("issuer", "nonce-1")

            # The epoch sidecar exists but the store file was not durably
            # established, so a retry must not silently initialize a new store.
            self.assertFalse(store.consume("issuer", "nonce-2"))

    def test_epoch_read_error_does_not_reinitialize_missing_store(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "replay.store")
            store = FileReplayStore(path)
            self.assertTrue(store.consume("issuer", "nonce-1"))
            os.remove(path)  # Keep the epoch sidecar, remove only the store.
            real_open = open

            def deny_epoch_read(file, *args, **kwargs):
                if os.fspath(file) == store._epoch_path:
                    raise PermissionError("epoch sidecar is unreadable")
                return real_open(file, *args, **kwargs)

            with patch("builtins.open", side_effect=deny_epoch_read):
                with self.assertRaises(PermissionError):
                    store.consume("issuer", "nonce-2")

            self.assertFalse(os.path.exists(path))


if __name__ == "__main__":
    unittest.main()
