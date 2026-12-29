"""Signed approval tests (#19): fabrication must fail."""
import dataclasses
import unittest

from capri_runtime.memory_replication_approval import (
    ApprovalRecord, ApprovalVerdict,
)
from capri_runtime.signed_approval import (
    SignedApproval, sign_approval, verify_signed_approval_consumption,
)

KEY = b"k" * 40
FP = "a" * 64
RECORD = ApprovalRecord("appr-1", FP, "operator", "checkpoint-drill:manual",
                        1000, 2000)
KW = dict(expected_plan_fingerprint=FP, expected_approver="operator",
          expected_scope="checkpoint-drill:manual", now=1500,
          max_ttl_seconds=3600, consumed_approval_ids=frozenset())


class SignedApprovalTests(unittest.TestCase):
    def test_signed_approval_consumed_once(self):
        signed = sign_approval(RECORD, key=KEY)
        decision = verify_signed_approval_consumption(
            signed, key=KEY, **KW)
        self.assertIs(decision.verdict, ApprovalVerdict.APPROVED_FOR_HOST_GATE)
        replay = verify_signed_approval_consumption(
            signed, key=KEY,
            **{**KW, "consumed_approval_ids": decision.consumed_approval_ids})
        self.assertIs(replay.verdict, ApprovalVerdict.REJECTED)

    def test_fabricated_or_tampered_record_rejected(self):
        forged = SignedApproval(RECORD, b"\x00" * 32)
        self.assertIs(verify_signed_approval_consumption(
            forged, key=KEY, **KW).verdict, ApprovalVerdict.REJECTED)
        signed = sign_approval(RECORD, key=KEY)
        tampered = SignedApproval(
            dataclasses.replace(RECORD, scope="memory-replication:write"),
            signed.signature)
        self.assertIs(verify_signed_approval_consumption(
            tampered, key=KEY,
            **{**KW, "expected_scope": "memory-replication:write"}).verdict,
            ApprovalVerdict.REJECTED)

    def test_wrong_or_short_key_rejected(self):
        signed = sign_approval(RECORD, key=KEY)
        self.assertIs(verify_signed_approval_consumption(
            signed, key=b"x" * 40, **KW).verdict, ApprovalVerdict.REJECTED)
        with self.assertRaises(ValueError):
            sign_approval(RECORD, key=b"short")


if __name__ == "__main__":
    unittest.main()
