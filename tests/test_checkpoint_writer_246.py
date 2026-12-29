"""Checkpoint writer coordinator tests (#246 phase 4).

Deterministic offline adapters: in-memory reference store (not a trust
root), host-supplied HMAC key, fake fence/positions/clock.
"""
import contextlib
import threading
import unittest
import uuid

from capri_runtime.audit_checkpoints import (
    CheckpointConflictError, HmacCheckpointSigner, HmacCheckpointVerifier,
    InMemoryCheckpointStore, StreamPosition,
)
from capri_runtime.checkpoint_writer import (
    CheckpointWriter, CheckpointWriterError,
)

SCOPE = "nexus-worker-lifecycle-v1"
KEY = b"0123456789abcdef0123456789abcdef"
REG = str(uuid.UUID("11111111-2222-4333-8444-555555555555"))
LIFE = str(uuid.UUID("aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"))
NOW = 1_700_000_000.0


def pos(db, seq, head, schema=1):
    return StreamPosition(db, schema, seq, head * 64)


class Harness:
    def __init__(self, **writer_kw):
        self.store = InMemoryCheckpointStore(clock=lambda: NOW)
        self.registry = pos(REG, 3, "a", schema=2)
        self.lifecycle = pos(LIFE, 5, "b")
        self.epoch = 1
        self.pending = 0
        self.fence_entries = 0
        self.now = NOW
        self.registry_heads = {3: "a" * 64, 4: "c" * 64, 5: "d" * 64}
        self.lifecycle_heads = {5: "b" * 64, 6: "e" * 64, 7: "f" * 64}

        @contextlib.contextmanager
        def fence():
            self.fence_entries += 1
            yield

        self.writer = CheckpointWriter(
            store=self.store,
            signer=HmacCheckpointSigner(KEY, "key-1"),
            verifier=HmacCheckpointVerifier(KEY, "key-1"),
            scope_id=SCOPE,
            registry_position=lambda: self.registry,
            lifecycle_position=lambda: self.lifecycle,
            registry_anchor_head=lambda seq: self.registry_heads.get(seq),
            lifecycle_anchor_head=lambda seq: self.lifecycle_heads.get(seq),
            fencing_epoch=lambda: self.epoch,
            fence=fence,
            pending_markers=lambda: self.pending,
            clock=lambda: self.now,
            **writer_kw)


class WriterTests(unittest.TestCase):
    def test_genesis_write_readback_health_and_no_advance_skip(self):
        h = Harness()
        self.assertEqual(h.writer.health().status, "never_written")
        result = h.writer.write_once()
        self.assertEqual((result.status, result.generation), ("written", 1))
        health = h.writer.health()
        self.assertEqual((health.status, health.last_generation),
                         ("healthy", 1))
        again = h.writer.write_once(force=True)  # never burns a generation
        self.assertEqual((again.status, again.generation),
                         ("skipped_no_advance", 1))
        self.assertEqual(h.store.read_latest(SCOPE).generation, 1)
        self.assertGreaterEqual(h.fence_entries, 2)

    def test_cadence_interval_and_advance_then_force(self):
        h = Harness(min_interval_seconds=60, min_sequence_advance=2)
        h.writer.write_once()
        h.registry = pos(REG, 4, "c", schema=2)  # advance 1 < 2
        h.now = NOW + 3600
        self.assertEqual(h.writer.write_once().status, "skipped_cadence")
        h.registry = pos(REG, 5, "d", schema=2)  # advance 2, interval ok
        h.now = NOW + 30  # interval not elapsed since append at NOW
        self.assertEqual(h.writer.write_once().status, "skipped_cadence")
        self.assertEqual(h.writer.write_once(force=True).generation, 2)
        self.assertEqual(h.writer.health().unanchored_registry, 0)

    def test_pending_markers_block_without_append(self):
        h = Harness()
        h.pending = 1
        with self.assertRaises(CheckpointWriterError):
            h.writer.write_once()
        self.assertIsNone(h.store.read_latest(SCOPE))
        self.assertEqual(h.writer.health().status, "blocked")
        h.pending = 0
        self.assertEqual(h.writer.write_once().status, "written")

    def test_epoch_regression_identity_change_and_rollback_block(self):
        h = Harness()
        h.writer.write_once()
        h.registry = pos(REG, 4, "c", schema=2)
        h.epoch = 0
        with self.assertRaises(CheckpointWriterError):
            h.writer.write_once()
        h.epoch = 1
        h.registry = pos(LIFE, 4, "c", schema=2)  # identity swap
        with self.assertRaises(CheckpointWriterError):
            h.writer.write_once()
        h.registry = pos(REG, 2, "c", schema=2)  # rollback
        with self.assertRaises(CheckpointWriterError):
            h.writer.write_once()
        self.assertEqual(h.store.read_latest(SCOPE).generation, 1)

    def test_tampered_latest_blocks_extension(self):
        h = Harness()
        h.writer.write_once()
        stored = h.store.read_latest(SCOPE)
        from capri_runtime.audit_checkpoints import SignedCheckpoint, StoredCheckpoint
        forged = StoredCheckpoint(
            SignedCheckpoint(stored.signed.checkpoint, b"\x00" * 32),
            SCOPE, 1, stored.fencing_epoch, stored.append_timestamp)
        h.store._rows[(SCOPE, 1)] = forged  # simulate store tampering
        h.registry = pos(REG, 4, "c", schema=2)
        with self.assertRaises(Exception):
            h.writer.write_once()
        self.assertEqual(h.store.read_latest(SCOPE).generation, 1)

    def test_cas_conflict_reloads_recaptures_and_retries(self):
        h = Harness()
        h.writer.write_once()
        real_append = h.store.append_if_generation
        state = {"raced": False}

        def racing_append(scope, expected, epoch, signed):
            if not state["raced"]:
                state["raced"] = True
                # competing writer lands a DIFFERENT generation 2 first
                from capri_runtime.audit_checkpoints import (
                    CHECKPOINT_FORMAT_VERSION, CompositeCheckpoint,
                    previous_checkpoint_digest, sign_checkpoint)
                latest = h.store.read_latest(scope)
                rival = CompositeCheckpoint(
                    CHECKPOINT_FORMAT_VERSION, scope, expected + 1,
                    previous_checkpoint_digest(latest),
                    signed.checkpoint.registry, pos(LIFE, 6, "e"),
                    epoch, "key-1", signed.checkpoint.algorithm,
                    signed.checkpoint.issued_at)
                real_append(scope, expected, epoch,
                            sign_checkpoint(
                                HmacCheckpointSigner(KEY, "key-1"), rival))
                raise CheckpointConflictError("raced")
            return real_append(scope, expected, epoch, signed)

        # competing envelope differs from ours: advance lifecycle meanwhile
        h.registry = pos(REG, 4, "c", schema=2)
        orig_lifecycle = h.lifecycle
        calls = {"n": 0}

        def lifecycle_position():
            calls["n"] += 1
            return orig_lifecycle if calls["n"] == 1 else pos(LIFE, 7, "f")

        h.writer._lifecycle_position = lifecycle_position
        h.store.append_if_generation = racing_append
        result = h.writer.write_once()
        self.assertEqual(result.status, "written")
        self.assertEqual(result.generation, 3)
        latest = h.store.read_latest(SCOPE)
        self.assertEqual(latest.signed.checkpoint.lifecycle.sequence, 7)

    def test_timeout_after_append_recovers_without_new_generation(self):
        h = Harness()
        real_append = h.store.append_if_generation

        def timeout_append(scope, expected, epoch, signed):
            real_append(scope, expected, epoch, signed)
            raise TimeoutError("response lost")

        h.store.append_if_generation = timeout_append
        result = h.writer.write_once()
        self.assertEqual((result.status, result.generation),
                         ("recovered", 1))
        self.assertEqual(h.store.read_latest(SCOPE).generation, 1)
        self.assertEqual(h.writer.health().status, "healthy")

    def test_ambiguous_failure_requires_reconciliation(self):
        h = Harness()

        def failing_append(scope, expected, epoch, signed):
            raise ConnectionError("store unavailable")

        h.store.append_if_generation = failing_append
        with self.assertRaises(CheckpointWriterError):
            h.writer.write_once()
        self.assertIsNone(h.store.read_latest(SCOPE))
        self.assertEqual(h.writer.health().status,
                         "reconciliation_required")

    def test_concurrent_write_reports_in_progress(self):
        h = Harness()
        entered = threading.Event()
        release = threading.Event()

        @contextlib.contextmanager
        def blocking_fence():
            entered.set()
            release.wait(5)
            yield

        h.writer._fence = blocking_fence
        results = []
        thread = threading.Thread(
            target=lambda: results.append(h.writer.write_once().status))
        thread.start()
        self.assertTrue(entered.wait(5))
        self.assertEqual(h.writer.write_once().status, "in_progress")
        release.set()
        thread.join(5)
        self.assertEqual(results, ["written"])

    def test_divergent_prefix_blocks_extension(self):
        h = Harness()
        h.writer.write_once()
        h.registry = pos(REG, 4, "c", schema=2)
        h.registry_heads[3] = "9" * 64  # prefix rewritten behind anchor
        with self.assertRaises(Exception):
            h.writer.write_once()
        self.assertEqual(h.store.read_latest(SCOPE).generation, 1)

    def test_missing_anchor_head_blocks_extension(self):
        h = Harness()
        h.writer.write_once()
        h.registry = pos(REG, 4, "c", schema=2)
        h.registry_heads.clear()
        with self.assertRaises(Exception):
            h.writer.write_once()
        self.assertEqual(h.store.read_latest(SCOPE).generation, 1)

    def test_matching_prefix_extends(self):
        h = Harness()
        h.writer.write_once()
        h.registry = pos(REG, 4, "c", schema=2)
        result = h.writer.write_once()
        self.assertEqual((result.status, result.generation), ("written", 2))

    def test_constructor_validation(self):
        h = Harness()
        base = dict(
            store=h.store, signer=HmacCheckpointSigner(KEY, "key-1"),
            verifier=HmacCheckpointVerifier(KEY, "key-1"), scope_id=SCOPE,
            registry_position=lambda: h.registry,
            lifecycle_position=lambda: h.lifecycle,
            fencing_epoch=1, fence=contextlib.nullcontext)
        for bad in ({"fencing_epoch": True}, {"fencing_epoch": -1},
                    {"min_interval_seconds": -1},
                    {"min_sequence_advance": 0},
                    {"max_cas_retries": 4}, {"fence": None},
                    {"scope_id": ""}):
            with self.assertRaises(CheckpointWriterError):
                CheckpointWriter(**{**base, **bad})


if __name__ == "__main__":
    unittest.main()
