"""#19 approval expiry + single-use consumption verifier tests."""
import unittest

from capri_runtime.memory_replication_approval import (
    ApprovalRecord,
    ApprovalRejectReason,
    ApprovalVerdict,
    verify_approval_consumption,
)

FP = "a" * 64


def approval(**over):
    base = dict(approval_id="appr-1", plan_fingerprint=FP,
                approver="operator", scope="memory-replication:plan-only",
                issued_at=1000, expires_at=1600)
    base.update(over)
    return ApprovalRecord(**base)


_DEFAULT=object()
def verify(appr=_DEFAULT, **over):
    kw = dict(expected_plan_fingerprint=FP, expected_approver="operator",
              expected_scope="memory-replication:plan-only",
              now=1200, max_ttl_seconds=3600,
              consumed_approval_ids=frozenset())
    kw.update(over)
    return verify_approval_consumption(
        approval() if appr is _DEFAULT else appr, **kw)


class ApprovalConsumptionTests(unittest.TestCase):
    def test_happy_path_approves_for_host_gate_and_consumes(self):
        consumed = frozenset({"old-1"})
        d = verify(consumed_approval_ids=consumed)
        self.assertIs(d.verdict, ApprovalVerdict.APPROVED_FOR_HOST_GATE)
        self.assertIs(d.reason, ApprovalRejectReason.NONE)
        self.assertEqual(d.consumed_approval_ids,
                         frozenset({"old-1", "appr-1"}))
        self.assertEqual(consumed, frozenset({"old-1"}))  # input untouched

    def test_replay_rejected(self):
        first = verify()
        second = verify(consumed_approval_ids=first.consumed_approval_ids)
        self.assertIs(second.verdict, ApprovalVerdict.REJECTED)
        self.assertIs(second.reason, ApprovalRejectReason.REPLAYED)
        self.assertEqual(second.consumed_approval_ids,
                         first.consumed_approval_ids)

    def test_fingerprint_mismatch(self):
        d = verify(approval(plan_fingerprint="b" * 64))
        self.assertIs(d.reason, ApprovalRejectReason.FINGERPRINT_MISMATCH)

    def test_approver_mismatch(self):
        d = verify(approval(approver="someone-else"))
        self.assertIs(d.reason, ApprovalRejectReason.APPROVER_MISMATCH)

    def test_scope_mismatch_including_prefix(self):
        for scope in ("memory-replication", "memory-replication:plan-only:x",
                      "*"):
            d = verify(approval(scope=scope))
            self.assertIs(d.reason, ApprovalRejectReason.SCOPE_MISMATCH, scope)

    def test_expired_boundary_rejects(self):
        self.assertIs(verify(now=1600).reason,
                      ApprovalRejectReason.EXPIRED)
        self.assertIs(verify(now=1599).verdict,
                      ApprovalVerdict.APPROVED_FOR_HOST_GATE)

    def test_not_yet_valid(self):
        self.assertIs(verify(now=999).reason,
                      ApprovalRejectReason.NOT_YET_VALID)

    def test_ttl_over_caller_cap(self):
        d = verify(max_ttl_seconds=599)
        self.assertIs(d.reason, ApprovalRejectReason.TTL_EXCEEDS_CAP)

    def test_zero_and_negative_ttl(self):
        self.assertIs(verify(approval(expires_at=1000)).reason,
                      ApprovalRejectReason.NON_POSITIVE_TTL)
        self.assertIs(verify(approval(expires_at=900)).reason,
                      ApprovalRejectReason.NON_POSITIVE_TTL)
        self.assertIs(verify(max_ttl_seconds=0).reason,
                      ApprovalRejectReason.NON_POSITIVE_TTL)

    def test_type_attacks_reject_without_raising(self):
        cases = [
            approval(issued_at=True), approval(expires_at=1600.0),
            approval(issued_at="1000"), approval(approval_id=""),
            approval(plan_fingerprint=""), approval(approver=None),
            approval(scope=None), None, "appr-1", 42,
        ]
        for appr in cases:
            d = verify(appr)
            self.assertIs(d.verdict, ApprovalVerdict.REJECTED, repr(appr))
            self.assertIs(d.reason, ApprovalRejectReason.MALFORMED,
                          repr(appr))
        for over in (dict(now=True), dict(now=1200.5), dict(now="1200"),
                     dict(max_ttl_seconds="3600"),
                     dict(expected_plan_fingerprint="not-a-digest"),
                     dict(expected_approver=""), dict(expected_scope=None),
                     dict(consumed_approval_ids=["appr-0"]),
                     dict(consumed_approval_ids=frozenset({1})),
                     dict(consumed_approval_ids=None)):
            d = verify(**over)
            self.assertIs(d.reason, ApprovalRejectReason.MALFORMED,
                          repr(over))

    def test_deterministic_and_no_record_mutation(self):
        appr = approval()
        self.assertEqual(verify(appr), verify(appr))
        self.assertEqual(appr, approval())

    def test_verdict_vocabulary_never_authorizes_write(self):
        self.assertEqual(
            {v.name for v in ApprovalVerdict},
            {"APPROVED_FOR_HOST_GATE", "REJECTED"})
        for v in ApprovalVerdict:
            self.assertNotIn("WRITE", v.name)
            self.assertNotIn("AUTHORIZED", v.name)

    def test_rejection_does_not_consume(self):
        d = verify(now=9999)
        self.assertEqual(d.consumed_approval_ids, frozenset())

    def test_distinct_approval_after_consumption_still_approves(self):
        first = verify()
        second = verify(approval(approval_id="appr-2"),
                        consumed_approval_ids=first.consumed_approval_ids)
        self.assertIs(second.verdict,
                      ApprovalVerdict.APPROVED_FOR_HOST_GATE)
        self.assertEqual(second.consumed_approval_ids,
                         frozenset({"appr-1", "appr-2"}))


if __name__ == "__main__":
    unittest.main()


class ApprovalBindingTests(unittest.TestCase):
    def test_success_carries_binding(self):
        d = verify()
        self.assertEqual(d.scope, "memory-replication:plan-only")
        self.assertEqual(d.plan_fingerprint, FP)
        self.assertEqual(d.approval_id, "appr-1")

    def test_reject_carries_binding_malformed_empty(self):
        d = verify(approval(scope="other"))
        self.assertEqual(d.scope, "other")
        d = verify("junk")
        self.assertEqual((d.scope, d.plan_fingerprint, d.approval_id),
                         ("", "", ""))
