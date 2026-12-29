from __future__ import annotations

import unittest

from capri_runtime.audit_checkpoints import CompositeCheckpoint, StreamPosition
from capri_runtime.checkpoint_restore_pair import RestoreCandidate, validate_restore_pair

REG_ID = "11111111-1111-4111-8111-111111111111"
LIFE_ID = "22222222-2222-4222-8222-222222222222"
H1, H2 = "a" * 64, "b" * 64


def checkpoint(reg_seq=5, life_seq=7):
    return CompositeCheckpoint(
        format_version=1, scope_id="scope-1", generation=3,
        previous_checkpoint_sha256="c" * 64,
        registry=StreamPosition(REG_ID, 1, reg_seq, H1),
        lifecycle=StreamPosition(LIFE_ID, 1, life_seq, H2),
        supervisor_fencing_epoch=2, key_id="key-1",
        algorithm="HMAC-SHA256", issued_at=100)


def candidate(db_id, seq, head, capture="cap-1", fenced=True, anchor=None, markers=()):
    return RestoreCandidate(StreamPosition(db_id, 1, seq, head), capture,
                            fenced, anchor, markers)


def exact_pair():
    return (candidate(REG_ID, 5, H1), candidate(LIFE_ID, 7, H2))


class RestorePairTests(unittest.TestCase):
    def validate(self, registry, lifecycle, verified=True):
        return validate_restore_pair(registry=registry, lifecycle=lifecycle,
                                     checkpoint=checkpoint(),
                                     checkpoint_verified=verified)

    def test_exact_pair_accepted(self):
        result = self.validate(*exact_pair())
        self.assertTrue(result.accepted, result.errors)
        self.assertEqual(result.classification, "exact")

    def test_ahead_pair_accepted_with_unanchored_tails(self):
        result = self.validate(candidate(REG_ID, 8, "d" * 64, anchor=H1),
                               candidate(LIFE_ID, 7, H2))
        self.assertTrue(result.accepted, result.errors)
        self.assertEqual((result.classification, result.registry_unanchored), ("ahead", 3))

    def test_unverified_checkpoint_rejected(self):
        result = self.validate(*exact_pair(), verified=False)
        self.assertFalse(result.accepted)

    def test_missing_store_rejected(self):
        self.assertFalse(self.validate(None, exact_pair()[1]).accepted)
        self.assertFalse(self.validate(exact_pair()[0], None).accepted)

    def test_mixed_capture_and_unfenced_rejected(self):
        reg, life = exact_pair()
        result = self.validate(reg, candidate(LIFE_ID, 7, H2, capture="cap-2"))
        self.assertFalse(result.accepted)
        result = self.validate(candidate(REG_ID, 5, H1, fenced=False), life)
        self.assertFalse(result.accepted)

    def test_pending_markers_rejected(self):
        reg, life = exact_pair()
        result = self.validate(candidate(REG_ID, 5, H1, markers=("op-9",)), life)
        self.assertFalse(result.accepted)

    def test_stale_backup_and_head_mismatch_rejected(self):
        reg, life = exact_pair()
        self.assertFalse(self.validate(candidate(REG_ID, 4, H1), life).accepted)
        self.assertFalse(self.validate(candidate(REG_ID, 5, "d" * 64), life).accepted)

    def test_database_id_mismatch_rejected(self):
        other = "33333333-3333-4333-8333-333333333333"
        result = self.validate(candidate(other, 5, H1), exact_pair()[1])
        self.assertFalse(result.accepted)
        self.assertTrue(any("database_id" in e for e in result.errors))

    def test_ahead_without_anchor_proof_rejected(self):
        result = self.validate(candidate(REG_ID, 9, "d" * 64), exact_pair()[1])
        self.assertFalse(result.accepted)
        result = self.validate(candidate(REG_ID, 9, "d" * 64, anchor="e" * 64),
                               exact_pair()[1])
        self.assertFalse(result.accepted)


if __name__ == "__main__":
    unittest.main()
