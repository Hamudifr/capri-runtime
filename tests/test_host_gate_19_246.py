"""Host-gate composer tests (#19 + #246)."""
import unittest

from capri_runtime.host_gate import (
    HostGateRejectReason as R,
    HostGateVerdict as V,
    compose_host_gate,
)
from capri_runtime.memory_replication_approval import (
    ApprovalDecision,
    ApprovalRejectReason,
    ApprovalVerdict,
)
from capri_runtime.restore_drill_evidence import (
    DrillEvidenceDecision,
    DrillEvidenceRejectReason,
    DrillEvidenceVerdict,
)

FP = "a" * 64


def approval(**over):
    base = dict(
        verdict=ApprovalVerdict.APPROVED_FOR_HOST_GATE,
        reason=ApprovalRejectReason.NONE,
        consumed_approval_ids=frozenset({"appr-1"}),
        scope="memory-replication:plan-only",
        plan_fingerprint=FP,
        approval_id="appr-1",
    )
    base.update(over)
    return ApprovalDecision(**base)


def drill(**over):
    base = dict(
        verdict=DrillEvidenceVerdict.DRILL_EVIDENCE_FRESH,
        reason=DrillEvidenceRejectReason.FRESH,
        scope_id="scope-v1",
        generation=3,
        checkpoint_sha256=FP,
    )
    base.update(over)
    return DrillEvidenceDecision(**base)


_DEFAULT = object()


def compose(appr=_DEFAULT, dr=_DEFAULT, **over):
    kw = dict(
        approval_decision=approval() if appr is _DEFAULT else appr,
        drill_decision=drill() if dr is _DEFAULT else dr,
        expected_approval_scope="memory-replication:plan-only",
        expected_drill_scope_id="scope-v1",
        expected_generation=3,
    )
    kw.update(over)
    return compose_host_gate(**kw)


class HostGateTests(unittest.TestCase):
    def test_happy_path_ready_never_authorized_vocabulary(self):
        d = compose()
        self.assertEqual((d.verdict, d.reason), (V.HOST_GATE_READY, R.NONE))
        self.assertEqual(d.generation, 3)
        self.assertNotIn("authoriz", d.verdict.value)
        self.assertNotIn("allowed", d.verdict.value)

    def test_malformed_types(self):
        for bad in ("junk", None, 42, object()):
            self.assertEqual(compose(appr=bad).reason, R.MALFORMED)
            self.assertEqual(compose(dr=bad).reason, R.MALFORMED)
        self.assertEqual(compose(expected_generation=True).reason,
                         R.MALFORMED)
        self.assertEqual(compose(expected_generation=0).reason, R.MALFORMED)
        self.assertEqual(compose(expected_approval_scope="").reason,
                         R.MALFORMED)

    def test_approval_not_approved_precedes_drill(self):
        d = compose(
            appr=approval(verdict=ApprovalVerdict.REJECTED,
                          reason=ApprovalRejectReason.EXPIRED),
            dr=drill(verdict=DrillEvidenceVerdict.REJECTED,
                     reason=DrillEvidenceRejectReason.STALE))
        self.assertEqual(d.reason, R.APPROVAL_NOT_APPROVED)

    def test_drill_not_fresh(self):
        d = compose(dr=drill(verdict=DrillEvidenceVerdict.REJECTED,
                             reason=DrillEvidenceRejectReason.STALE))
        self.assertEqual(d.reason, R.DRILL_NOT_FRESH)

    def test_unbound_decisions_rejected(self):
        self.assertEqual(compose(appr=approval(scope="")).reason,
                         R.UNBOUND_DECISION)
        self.assertEqual(compose(dr=drill(scope_id="")).reason,
                         R.UNBOUND_DECISION)
        self.assertEqual(compose(dr=drill(generation=0)).reason,
                         R.UNBOUND_DECISION)

    def test_scope_and_generation_mismatch(self):
        self.assertEqual(compose(appr=approval(scope="other")).reason,
                         R.APPROVAL_SCOPE_MISMATCH)
        self.assertEqual(compose(dr=drill(scope_id="other")).reason,
                         R.DRILL_SCOPE_MISMATCH)
        self.assertEqual(compose(dr=drill(generation=4)).reason,
                         R.GENERATION_MISMATCH)
        self.assertEqual(compose(expected_generation=4).reason,
                         R.GENERATION_MISMATCH)


if __name__ == "__main__":
    unittest.main()
