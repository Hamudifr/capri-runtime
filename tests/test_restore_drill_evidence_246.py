"""Restore-drill evidence verifier tests (#246)."""
import dataclasses
import unittest

from capri_runtime.checkpoint_restore_drill import RestoreDrillReport
from capri_runtime.restore_drill_evidence import (
    DrillEvidenceRejectReason as R,
    DrillEvidenceVerdict as V,
    verify_drill_evidence,
)

NOW = 1_700_000_100
DIGEST = "a" * 64


def report(**over):
    base = dict(
        accepted=True, classification="exact", errors=(), generation=1,
        registry_unanchored=0, lifecycle_unanchored=0,
        production_restore=False, scope_id="scope-v1",
        checkpoint_sha256=DIGEST, registry_head_sha256="b" * 64,
        lifecycle_head_sha256="c" * 64,
        checkpoint_issued_at=NOW - 50, completed_at=NOW - 10,
    )
    base.update(over)
    return RestoreDrillReport(**base)


def verify(rep, **over):
    args = dict(now=NOW, max_age_seconds=60, expected_scope_id="scope-v1",
                expected_generation=1, expected_checkpoint_sha256=DIGEST)
    args.update(over)
    return verify_drill_evidence(rep, **args)


class DrillEvidenceTests(unittest.TestCase):
    def assertReject(self, decision, reason):
        self.assertEqual(decision.verdict, V.REJECTED)
        self.assertEqual(decision.reason, reason)

    def test_happy_path_fresh(self):
        d = verify(report())
        self.assertEqual((d.verdict, d.reason), (V.DRILL_EVIDENCE_FRESH, R.FRESH))

    def test_production_restore_identity_not_equality(self):
        for bad in (True, 0, None, "false"):
            self.assertReject(verify(report(production_restore=bad)),
                              R.PRODUCTION_RESTORE_NOT_FALSE)

    def test_incomplete_pair_and_anchor(self):
        self.assertReject(verify(report(registry_head_sha256=None)),
                          R.INCOMPLETE_PAIR)
        self.assertReject(verify(report(lifecycle_head_sha256="x")),
                          R.INCOMPLETE_PAIR)
        self.assertReject(verify(report(checkpoint_sha256=None)),
                          R.INCOMPLETE_ANCHOR)

    def test_drill_not_successful(self):
        self.assertReject(verify(report(accepted=False)),
                          R.DRILL_NOT_SUCCESSFUL)
        self.assertReject(verify(report(classification="rejected")),
                          R.DRILL_NOT_SUCCESSFUL)
        self.assertReject(verify(report(errors=("boom",))),
                          R.DRILL_NOT_SUCCESSFUL)

    def test_digest_scope_generation_mismatch(self):
        self.assertReject(verify(report(checkpoint_sha256="d" * 64)),
                          R.DIGEST_MISMATCH)
        self.assertReject(verify(report(scope_id="other")), R.SCOPE_MISMATCH)
        self.assertReject(verify(report(generation=2)),
                          R.GENERATION_MISMATCH)

    def test_stale_boundary_half_open(self):
        self.assertReject(verify(report(completed_at=NOW - 60, checkpoint_issued_at=NOW - 70)), R.STALE)
        d = verify(report(completed_at=NOW - 59, checkpoint_issued_at=NOW - 70))
        self.assertEqual(d.verdict, V.DRILL_EVIDENCE_FRESH)

    def test_future_dated_and_now_boundary(self):
        self.assertReject(verify(report(completed_at=NOW + 1)),
                          R.FUTURE_DATED)
        self.assertEqual(verify(report(completed_at=NOW)).verdict,
                         V.DRILL_EVIDENCE_FRESH)

    def test_type_attacks_no_exception(self):
        for bad_now in (True, 1.5, "now", None, -1):
            self.assertReject(verify(report(), now=bad_now), R.INVALID_NOW)
        self.assertReject(verify(None), R.MALFORMED_REPORT)
        self.assertReject(verify(report(completed_at=True)),
                          R.MALFORMED_REPORT)
        self.assertReject(verify(report(completed_at=None)),
                          R.MALFORMED_REPORT)
        self.assertReject(
            verify(report(completed_at=NOW - 60,
                          checkpoint_issued_at=NOW - 10)),
            R.MALFORMED_REPORT)

    def test_caller_arg_attacks(self):
        for bad in (0, -1, True, "60"):
            self.assertReject(verify(report(), max_age_seconds=bad),
                              R.INVALID_MAX_AGE)
        self.assertReject(verify(report(), expected_scope_id=""),
                          R.INVALID_EXPECTED_BINDING)
        self.assertReject(verify(report(), expected_generation=True),
                          R.INVALID_EXPECTED_BINDING)
        self.assertReject(verify(report(), expected_checkpoint_sha256="zz"),
                          R.INVALID_EXPECTED_BINDING)

    def test_precedence_production_before_stale(self):
        self.assertReject(
            verify(report(production_restore=True, completed_at=NOW - 9999,
                          checkpoint_issued_at=NOW - 10000)),
            R.PRODUCTION_RESTORE_NOT_FALSE)

    def test_purity_and_no_mutation(self):
        rep = report()
        before = dataclasses.asdict(rep)
        self.assertEqual(verify(rep), verify(rep))
        self.assertEqual(dataclasses.asdict(rep), before)

    def test_vocabulary_never_restore_authorized(self):
        self.assertEqual({v.name for v in V},
                         {"DRILL_EVIDENCE_FRESH", "REJECTED"})


if __name__ == "__main__":
    unittest.main()


class DrillBindingTests(unittest.TestCase):
    def test_success_carries_binding(self):
        d = verify(report())
        self.assertEqual((d.scope_id, d.generation, d.checkpoint_sha256),
                         ("scope-v1", 1, DIGEST))

    def test_reject_carries_binding_malformed_empty(self):
        d = verify(report(scope_id="other"))
        self.assertEqual(d.scope_id, "other")
        d = verify("junk")
        self.assertEqual((d.scope_id, d.generation, d.checkpoint_sha256),
                         ("", 0, ""))
