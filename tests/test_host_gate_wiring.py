"""D1-D4 host-gate wiring tests (#19 + #246)."""
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from capri_runtime.audit_checkpoints import (
    ALGORITHM_HMAC_SHA256,
    CHECKPOINT_FORMAT_VERSION,
    CompositeCheckpoint,
    SignedCheckpoint,
    StoredCheckpoint,
    StreamPosition,
)
from capri_runtime.checkpoint_host_policy import CheckpointHostPolicy
from capri_runtime.checkpoint_writer import CheckpointWriteResult
from capri_runtime.host_gate import (
    HostGateDecision,
    HostGateRejectReason,
    HostGateVerdict,
)
from capri_runtime.host_gate_wiring import (
    FileLease,
    HostGateWiringError,
    ManualCheckpointHost,
    ReadOnlyMemorySync,
    hmac_pair_from_env,
)
from capri_runtime.recording_host import main as recording_main

KEY = "k" * 40
UUID = "123e4567-e89b-12d3-a456-426614174000"
DIGEST = "a" * 64


def stored_checkpoint():
    pos = StreamPosition(UUID, 1, 1, DIGEST)
    signer, _ = hmac_pair_from_env("CAPRI_TEST_KEY", "key-1",
                                   environ={"CAPRI_TEST_KEY": KEY})
    checkpoint = CompositeCheckpoint(
        CHECKPOINT_FORMAT_VERSION, "scope-v1", 3, None, pos, pos, 0,
        "key-1", ALGORITHM_HMAC_SHA256, 100)
    signed = SignedCheckpoint(checkpoint, signer.sign(
        "key-1", checkpoint.canonical_bytes()))
    return StoredCheckpoint(signed, "scope-v1", 3, 0, 100)


class Lease:
    def __init__(self):
        self.entered = 0

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *exc):
        return False


def fake_policy(stored):
    policy = object.__new__(CheckpointHostPolicy)
    policy.mode = "checkpointed"
    policy.calls = 0

    def write_once():
        policy.calls += 1
        return CheckpointWriteResult("written", 3, stored, 0, 0)

    policy.write_once = write_once
    return policy


def ready_gate(scope="scope-v1"):
    return HostGateDecision(HostGateVerdict.HOST_GATE_READY,
                            HostGateRejectReason.NONE,
                            approval_scope="memory-replication:plan-only",
                            drill_scope_id=scope, generation=3)


class WiringTests(unittest.TestCase):
    def test_rejected_gate_and_scope_mismatch_write_nothing(self):
        policy = fake_policy(stored_checkpoint())
        host = ManualCheckpointHost(policy, lease=Lease(),
                                    expected_scope_id="scope-v1")
        rejected = HostGateDecision(HostGateVerdict.REJECTED,
                                    HostGateRejectReason.DRILL_NOT_FRESH)
        with self.assertRaises(HostGateWiringError):
            host.write_once(rejected)
        with self.assertRaises(HostGateWiringError):
            host.write_once(ready_gate("other"))
        self.assertEqual(policy.calls, 0)

    def test_ready_gate_writes_under_lease_digest_only_export(self):
        policy = fake_policy(stored_checkpoint())
        lease = Lease()
        exported = []
        host = ManualCheckpointHost(policy, lease=lease,
                                    expected_scope_id="scope-v1",
                                    digest_export=exported.append)
        result = host.write_once(ready_gate())
        self.assertEqual((result.status, result.export_status),
                         ("written", "exported"))
        self.assertEqual(lease.entered, 1)
        self.assertEqual(len(exported[0]["checkpoint_sha256"]), 64)
        self.assertNotIn(KEY, json.dumps(exported))
        self.assertNotIn("signature", exported[0])

    def test_export_failure_reported_not_disguised(self):
        host = ManualCheckpointHost(
            fake_policy(stored_checkpoint()), lease=Lease(),
            expected_scope_id="scope-v1",
            digest_export=lambda payload: (_ for _ in ()).throw(OSError()))
        self.assertEqual(host.write_once(ready_gate()).export_status,
                         "failed")

    def test_hmac_env_explicit_and_fail_closed(self):
        signer, verifier = hmac_pair_from_env(
            "CAPRI_KEY", "key-1", environ={"CAPRI_KEY": KEY})
        sig = signer.sign("key-1", b"msg")
        self.assertTrue(verifier.verify("key-1", b"msg", sig))
        for name, env in (("lower", {"lower": KEY}),
                          ("CAPRI_KEY", {}),
                          ("CAPRI_KEY", {"CAPRI_KEY": "short"})):
            with self.assertRaises(HostGateWiringError):
                hmac_pair_from_env(name, "key-1", environ=env)

    def test_file_lease_nested_same_path_no_deadlock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "host.lock"
            with FileLease(path):
                with FileLease(path):  # host lease + writer fence nesting
                    pass
            with FileLease(path):  # released: reacquirable
                pass

    def test_read_only_sync_refuses_writes(self):
        class Adapter:
            def get(self, x): return x
            def search(self, q): return [q]
            def search_active(self, q): return [q]
            def domain_events(self): return []
            def export_json(self): return "{}"
            def create(self, **kw): return "written"

        sync = ReadOnlyMemorySync(Adapter())
        self.assertEqual(sync.search("x"), ["x"])
        for name in ("create", "correct", "archive", "delete", "expire"):
            with self.assertRaises(PermissionError):
                getattr(sync, name)()

    def test_recording_outcome_only_tokens_null(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.chmod(tmp, 0o700)
            base = ["--db", str(Path(tmp) / "c.db"), "--outcomes",
                    str(Path(tmp) / "o.json"), "--agent", "capri-muse"]
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = recording_main(base + [
                    "record-task", "--task-id", "t1", "--task-type",
                    "merge", "--outcome-only", "--case-id", "case-a"])
            self.assertEqual(code, 0, err.getvalue())
            self.assertIsNone(json.loads(out.getvalue())["tokens"])
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                code = recording_main(base + [
                    "record-task", "--task-id", "t2", "--task-type",
                    "merge", "--outcome-only", "--input-tokens", "5"])
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
