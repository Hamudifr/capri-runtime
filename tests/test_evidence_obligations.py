"""Tests for capri_runtime.evidence_obligations - fail-closed evidence gates."""
from __future__ import annotations

import unittest

from capri_runtime.evidence_obligations import (
    EVIDENCE_BASES,
    MUST,
    OBLIGATION_SEVERITIES,
    RECORD,
    SHOULD,
    WORLD,
    EvidenceObligation,
    EvidenceObligationError,
    ObligationDischarge,
    ObligationReport,
    ObligationSet,
    check_obligations,
)


def _ob(condition, basis=RECORD, severity=MUST, description=""):
    return EvidenceObligation(condition=condition, basis=basis,
                              severity=severity, description=description)


class EvidenceObligationValidationTests(unittest.TestCase):

    def test_invalid_condition_rejected(self) -> None:
        with self.assertRaises(EvidenceObligationError):
            _ob("")
        with self.assertRaises(EvidenceObligationError):
            _ob("x" * 300)

    def test_invalid_basis_rejected(self) -> None:
        with self.assertRaises(EvidenceObligationError):
            _ob("k", basis="bogus")

    def test_invalid_severity_rejected(self) -> None:
        with self.assertRaises(EvidenceObligationError):
            _ob("k", severity="maybe")

    def test_invalid_description_rejected(self) -> None:
        with self.assertRaises(EvidenceObligationError):
            _ob("k", description="x" * 500)

    def test_valid_obligation(self) -> None:
        ob = _ob("k", basis=WORLD, severity=SHOULD)
        self.assertEqual(ob.condition, "k")
        self.assertEqual(ob.basis, WORLD)
        self.assertEqual(ob.severity, SHOULD)
        self.assertFalse(ob.is_must)


class ObligationSetTests(unittest.TestCase):

    def test_must_and_should_views(self) -> None:
        ob_set = ObligationSet((
            _ob("a", severity=MUST),
            _ob("b", severity=SHOULD),
        ))
        self.assertEqual(len(ob_set.must), 1)
        self.assertEqual(len(ob_set.should), 1)
        self.assertFalse(ob_set.empty)

    def test_empty_set(self) -> None:
        self.assertTrue(ObligationSet(()).empty)

    def test_too_many_obligations_rejected(self) -> None:
        with self.assertRaises(EvidenceObligationError):
            ObligationSet(tuple(_ob(f"k{i}") for i in range(40)))

    def test_invalid_element_rejected(self) -> None:
        with self.assertRaises(EvidenceObligationError):
            ObligationSet((("not", "an", "obligation"),))


class CheckObligationsRecordTests(unittest.TestCase):

    def test_record_obligation_discharged_by_evidence(self) -> None:
        report = check_obligations(
            [_ob("independent")], record_evidence={"independent": 4.0})
        self.assertTrue(report.all_must_discharged)
        self.assertEqual(report.discharged_count, 1)

    def test_record_obligation_missing_is_unmet(self) -> None:
        report = check_obligations(
            [_ob("missing")], record_evidence={"independent": 4.0})
        self.assertFalse(report.all_must_discharged)
        self.assertEqual(len(report.unmet_must), 1)

    def test_record_obligation_falsy_value_is_unmet(self) -> None:
        report = check_obligations(
            [_ob("flag")], record_evidence={"flag": False})
        self.assertFalse(report.all_must_discharged)

    def test_record_obligation_truthy_value_discharged(self) -> None:
        report = check_obligations(
            [_ob("flag")], record_evidence={"flag": True})
        self.assertTrue(report.all_must_discharged)


class CheckObligationsWorldTests(unittest.TestCase):

    def test_world_obligation_needs_world_check(self) -> None:
        # Even if the record claims the world property holds, a WORLD
        # obligation cannot be settled by record alone.
        report = check_obligations(
            [_ob("delivered", basis=WORLD)],
            record_evidence={"delivered": True},
        )
        self.assertFalse(report.all_must_discharged)
        self.assertIn("world-check", report.discharges[0].reason)

    def test_world_obligation_confirmed_by_world_check(self) -> None:
        report = check_obligations(
            [_ob("delivered", basis=WORLD)],
            record_evidence={},
            world_check=lambda ob: True,
        )
        self.assertTrue(report.all_must_discharged)

    def test_world_obligation_refuted_by_world_check(self) -> None:
        report = check_obligations(
            [_ob("delivered", basis=WORLD)],
            record_evidence={},
            world_check=lambda ob: False,
        )
        self.assertFalse(report.all_must_discharged)


class CheckObligationsSeverityTests(unittest.TestCase):

    def test_should_obligation_unmet_does_not_block(self) -> None:
        report = check_obligations(
            [_ob("advisory", severity=SHOULD)], record_evidence={})
        self.assertTrue(report.all_must_discharged)
        self.assertEqual(report.unmet_must, ())

    def test_mixed_must_world_unmet_blocks(self) -> None:
        report = check_obligations(
            [_ob("rec_ok", basis=RECORD), _ob("world_ok", basis=WORLD)],
            record_evidence={"rec_ok": True},
        )
        self.assertFalse(report.all_must_discharged)
        self.assertEqual(len(report.unmet_must), 1)

    def test_empty_obligations_vacuously_discharged(self) -> None:
        report = check_obligations([], record_evidence={})
        self.assertTrue(report.all_must_discharged)


class CheckObligationsInputTests(unittest.TestCase):

    def test_obligation_set_accepted(self) -> None:
        report = check_obligations(
            ObligationSet((_ob("k"),)), record_evidence={"k": 1})
        self.assertTrue(report.all_must_discharged)

    def test_single_obligation_accepted(self) -> None:
        report = check_obligations(_ob("k"), record_evidence={"k": 1})
        self.assertTrue(report.all_must_discharged)

    def test_none_accepted(self) -> None:
        report = check_obligations(None, record_evidence={})
        self.assertTrue(report.all_must_discharged)

    def test_invalid_record_evidence_rejected(self) -> None:
        with self.assertRaises(EvidenceObligationError):
            check_obligations([_ob("k")], record_evidence="not-a-mapping")

    def test_invalid_obligations_rejected(self) -> None:
        with self.assertRaises(EvidenceObligationError):
            check_obligations("not-obligations", record_evidence={})


class ReportValidationTests(unittest.TestCase):

    def test_invalid_discharge_rejected(self) -> None:
        with self.assertRaises(EvidenceObligationError):
            ObligationDischarge(obligation=_ob("k"), discharged="yes", reason="r")

    def test_invalid_report_rejected(self) -> None:
        with self.assertRaises(EvidenceObligationError):
            ObligationReport(discharges=(), unmet_must=(),
                             all_must_discharged="yes")


class ConstantsTests(unittest.TestCase):

    def test_vocabularies(self) -> None:
        self.assertEqual(EVIDENCE_BASES, frozenset({RECORD, WORLD}))
        self.assertEqual(OBLIGATION_SEVERITIES, frozenset({MUST, SHOULD}))


if __name__ == "__main__":
    unittest.main()
