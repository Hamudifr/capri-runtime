import json
import multiprocessing
import os
import sqlite3
import stat
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest.mock import patch

from capri_core import learning as learning_module
from capri_core.learning_review import (
    DatasetReview,
    REQUIRED_REVIEW_DIMENSIONS,
    REVIEW_RUBRIC_VERSION,
)
from capri_core.learning import (
    LearningConsent,
    LearningDataError,
    LearningExample,
    LearningExportOutcomeUncertainError,
    LearningStore,
)


def example(**overrides):
    values = dict(
        example_id="ex-001", task_id="task-001", capability="tool_execution",
        prompt="Use the read-only status tool.", completion="Returned the verified status.",
        outcome="verified_success", evidence_ref="test://evidence/001",
        quality_score=0.98, consent=True, privacy_reviewed=True,
        consent_id="consent-001",
    )
    values.update(overrides)
    return LearningExample(**values)


def dataset_review(export_id, artifact_sha256, reviewer_id):
    return DatasetReview(
        review_id=f"review-{reviewer_id}",
        export_id=export_id,
        artifact_sha256=artifact_sha256,
        reviewer_id=reviewer_id,
        rubric_version=REVIEW_RUBRIC_VERSION,
        reviewed_at="2026-12-07T08:00:00+01:00",
        decision="approve",
        dimension_results={dimension: "pass" for dimension in REQUIRED_REVIEW_DIMENSIONS},
        attestation_ref=f"test://review/{reviewer_id}",
        evidence_refs=(f"test://review-evidence/{reviewer_id}",),
    )


def task_id_for_split(split, prefix):
    for index in range(10_000):
        task_id = f"{prefix}-{index}"
        if LearningStore._split(task_id) == split:
            return task_id
    raise AssertionError(f"could not find a task id for {split}")


def _reconcile_learning_exports_worker(database, start_event, result_queue):
    if not start_event.wait(10):
        result_queue.put(("error", "start_timeout"))
        return
    try:
        store = LearningStore(database)
        result_queue.put(("reconciled", store.reconcile_pending_exports()))
    except Exception as exc:
        result_queue.put(("error", type(exc).__name__))


def _revoke_learning_consent_worker(database, consent_id, start_event, result_queue):
    if not start_event.wait(10):
        result_queue.put(("error", "start_timeout"))
        return
    try:
        store = LearningStore(database)
        deleted = store.revoke_consent(
            consent_id, "2026-11-25T00:30:00+00:00"
        )
        result_queue.put(("revoked", deleted))
    except Exception as exc:
        result_queue.put(("error", type(exc).__name__))


class LearningStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = LearningStore(
            self.root / "learning.sqlite3",
            consent_verifier=lambda consent: (
                consent.evidence_ref.startswith("test://consent/")
                and consent.policy_version == "learning-consent-v1"
            ),
            reviewer_verifier=lambda review: review.attestation_ref.startswith("test://review/"),
        )
        self.store.record_consent(LearningConsent(
            consent_id="consent-001",
            scope="curated_training_examples",
            policy_version="learning-consent-v1",
            evidence_ref="test://consent/001",
            granted_at="2026-11-06T11:00:00+00:00",
        ))

    def tearDown(self):
        self.temp.cleanup()

    def test_migrates_legacy_learning_database_for_consent_provenance(self):
        legacy_path = self.root / "legacy-learning.sqlite3"
        connection = sqlite3.connect(legacy_path)
        try:
            connection.execute(
                """CREATE TABLE learning_examples (
                    example_id TEXT PRIMARY KEY, task_id TEXT NOT NULL,
                    capability TEXT NOT NULL, prompt TEXT NOT NULL,
                    completion TEXT NOT NULL, outcome TEXT NOT NULL,
                    evidence_ref TEXT NOT NULL, quality_score REAL NOT NULL,
                    consent INTEGER NOT NULL, privacy_reviewed INTEGER NOT NULL,
                    sensitive INTEGER NOT NULL, source TEXT NOT NULL,
                    schema_version INTEGER NOT NULL, content_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            connection.execute(
                """INSERT INTO learning_examples
                (example_id, task_id, capability, prompt, completion, outcome,
                 evidence_ref, quality_score, consent, privacy_reviewed, sensitive,
                 source, schema_version, content_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("legacy-001", "legacy-task", "research", "old prompt", "old completion",
                 "verified_success", "test://legacy/001", 0.99, 1, 1, 0, "capri_task", 1, "a" * 64),
            )
            connection.commit()
        finally:
            connection.close()
        os.chmod(legacy_path, 0o600)

        migrated = LearningStore(legacy_path)
        connection = sqlite3.connect(legacy_path)
        try:
            columns = {
                row[1] for row in connection.execute(
                    "PRAGMA table_info(learning_examples)"
                ).fetchall()
            }
            consent_table = connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='learning_consents'"
            ).fetchone()
        finally:
            connection.close()
        self.assertIn("consent_id", columns)
        self.assertIsNotNone(consent_table)
        self.assertEqual(migrated.counts(), {"verified_success": 1})
        output = self.root / "legacy-export.jsonl"
        counts = migrated.export_jsonl(output)
        self.assertEqual(sum(counts[name] for name in ("train", "validation", "test")), 0)
        self.assertEqual(output.read_text(), "")

    def test_migrates_existing_export_registry_with_recovery_columns(self):
        database = self.root / "legacy-export-registry.sqlite3"
        connection = sqlite3.connect(database)
        try:
            connection.execute(
                """CREATE TABLE learning_exports (
                    export_id TEXT PRIMARY KEY,
                    bundle_sha256 TEXT NOT NULL,
                    manifest_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN
                        ('publishing', 'active', 'invalidated', 'failed')),
                    created_at TEXT NOT NULL
                )"""
            )
            connection.commit()
        finally:
            connection.close()
        os.chmod(database, 0o600)

        LearningStore(database)
        connection = sqlite3.connect(database)
        try:
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(learning_exports)")
            }
        finally:
            connection.close()
        self.assertTrue({"export_kind", "artifact_path", "staging_path"}.issubset(columns))

    def test_rejects_example_without_active_consent_record(self):
        with self.assertRaises(LearningDataError):
            self.store.record(example(consent_id="unknown-consent"))

    def test_record_consent_requires_trusted_evidence_verifier(self):
        store = LearningStore(self.root / "missing-verifier.sqlite3")
        consent = LearningConsent(
            "consent-no-verifier", "curated_training_examples", "v1",
            "test://consent/no-verifier", "2026-11-06T11:00:00+00:00",
        )
        with self.assertRaisesRegex(LearningDataError, "trusted consent-evidence verifier"):
            store.record_consent(consent)

    def test_record_consent_rejects_unauthenticated_evidence(self):
        store = LearningStore(
            self.root / "reject-verifier.sqlite3",
            consent_verifier=lambda consent: False,
        )
        consent = LearningConsent(
            "consent-rejected", "curated_training_examples", "v1",
            "test://consent/rejected", "2026-11-06T11:00:00+00:00",
        )
        with self.assertRaisesRegex(LearningDataError, "not authenticated"):
            store.record_consent(consent)

    def test_record_consent_fails_closed_when_verifier_raises(self):
        def broken_verifier(consent):
            raise RuntimeError("verifier unavailable")

        store = LearningStore(
            self.root / "broken-verifier.sqlite3",
            consent_verifier=broken_verifier,
        )
        consent = LearningConsent(
            "consent-error", "curated_training_examples", "v1",
            "test://consent/error", "2026-11-06T11:00:00+00:00",
        )
        with self.assertRaisesRegex(LearningDataError, "verification failed"):
            store.record_consent(consent)

    def test_rejects_invalid_consent_scope_and_naive_grant_time(self):
        invalid_records = (
            LearningConsent(
                "bad-scope", "all_data", "v1", "test://consent/bad",
                "2026-11-06T11:00:00+00:00",
            ),
            LearningConsent(
                "naive-time", "curated_training_examples", "v1",
                "test://consent/naive", "2026-11-06T11:00:00",
            ),
        )
        for record in invalid_records:
            with self.subTest(consent_id=record.consent_id):
                with self.assertRaises(LearningDataError):
                    self.store.record_consent(record)

    def test_revocation_deletes_examples_and_blocks_future_export(self):
        self.store.record(example())
        removed = self.store.revoke_consent(
            "consent-001", "2026-11-07T12:00:00+00:00"
        )
        self.assertEqual(removed, 1)
        self.assertEqual(self.store.counts(), {})
        with self.assertRaises(LearningDataError):
            self.store.record(example(example_id="after-revocation"))
        output = self.root / "after-revocation.jsonl"
        counts = self.store.export_jsonl(output)
        self.assertEqual(sum(counts[name] for name in ("train", "validation", "test")), 0)
        self.assertEqual(output.read_text(), "")
        self.assertEqual(
            self.store.revoke_consent("consent-001", "2026-11-08T12:00:00+00:00"),
            0,
        )

    def test_revocation_cannot_precede_consent_grant(self):
        self.store.record(example())
        with self.assertRaises(LearningDataError):
            self.store.revoke_consent(
                "consent-001", "2026-11-05T12:00:00+00:00"
            )
        self.store.record(example(example_id="still-active"))

    def test_training_readiness_rejects_empty_partitions(self):
        output = self.root / "empty-training.jsonl"
        result = self.store.export_jsonl(output)
        readiness = self.store.validate_training_readiness(
            result["export_id"], output,
            min_examples_per_split=1, min_task_groups_per_split=1,
        )
        self.assertFalse(readiness["ready"])
        self.assertEqual(readiness["reason"], "insufficient_partition_coverage")
        self.assertEqual(readiness["split_counts"], {"train": 0, "validation": 0, "test": 0})

    def test_training_readiness_accepts_verified_jsonl_with_all_partitions(self):
        for split in ("train", "validation", "test"):
            task_id = task_id_for_split(split, f"readiness-{split}")
            self.store.record(example(
                example_id=f"readiness-{split}", task_id=task_id,
                prompt=f"Prompt for {split}", completion=f"Verified completion for {split}",
            ))
        output = self.root / "ready-training.jsonl"
        result = self.store.export_jsonl(output)
        readiness = self.store.validate_training_readiness(
            result["export_id"], output,
            min_examples_per_split=1, min_task_groups_per_split=1,
        )
        self.assertTrue(readiness["ready"], readiness)
        self.assertEqual(readiness["split_counts"], {"train": 1, "validation": 1, "test": 1})
        self.assertEqual(readiness["task_counts"], {"train": 1, "validation": 1, "test": 1})
        self.assertEqual(readiness["dataset_schema"], learning_module.SFT_DATASET_SCHEMA)
        self.assertEqual(readiness["split_algorithm"], learning_module.SPLIT_ALGORITHM)

    def test_training_readiness_accepts_verified_zip_bundle(self):
        for split in ("train", "validation", "test"):
            task_id = task_id_for_split(split, f"bundle-readiness-{split}")
            self.store.record(example(
                example_id=f"bundle-readiness-{split}", task_id=task_id,
                prompt=f"Bundle prompt for {split}", completion=f"Bundle completion for {split}",
            ))
        output = self.root / "ready-training.zip"
        result = self.store.export_bundle(output)
        readiness = self.store.validate_training_readiness(
            result["export_id"], output,
            min_examples_per_split=1, min_task_groups_per_split=1,
        )
        self.assertTrue(readiness["ready"], readiness)
        self.assertEqual(readiness["row_count"], 3)

    def test_training_readiness_rejects_split_not_matching_task_hash(self):
        task_id = task_id_for_split("train", "tampered-split")
        self.store.record(example(task_id=task_id))
        output = self.root / "tampered-split.jsonl"
        result = self.store.export_jsonl(output)
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        rows[0]["split"] = "validation"
        output.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
        artifact_hash = __import__("hashlib").sha256(output.read_bytes()).hexdigest()
        status = self.store.get_export_status(result["export_id"])
        manifest = json.loads(status["manifest_json"])
        manifest["artifact_sha256"] = artifact_hash
        manifest["split_counts"] = {"train": 0, "validation": 1, "test": 0}
        with self.store._connection() as connection:
            connection.execute(
                "UPDATE learning_exports SET bundle_sha256=?, manifest_json=? WHERE export_id=?",
                (artifact_hash, json.dumps(manifest), result["export_id"]),
            )
        self.assertTrue(self.store.verify_export(result["export_id"], output)["valid"])
        readiness = self.store.validate_training_readiness(
            result["export_id"], output,
            min_examples_per_split=1, min_task_groups_per_split=1,
        )
        self.assertFalse(readiness["ready"])
        self.assertEqual(readiness["reason"], "task_split_mismatch")

    def test_training_readiness_rejects_unknown_row_schema_even_with_recomputed_hash(self):
        task_id = task_id_for_split("train", "tampered-row-schema")
        self.store.record(example(task_id=task_id))
        output = self.root / "tampered-row-schema.jsonl"
        result = self.store.export_jsonl(output)
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        rows[0]["schema_version"] = 99
        output.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
        artifact_hash = __import__("hashlib").sha256(output.read_bytes()).hexdigest()
        status = self.store.get_export_status(result["export_id"])
        manifest = json.loads(status["manifest_json"])
        manifest["artifact_sha256"] = artifact_hash
        with self.store._connection() as connection:
            connection.execute(
                "UPDATE learning_exports SET bundle_sha256=?, manifest_json=? WHERE export_id=?",
                (artifact_hash, json.dumps(manifest), result["export_id"]),
            )
        self.assertTrue(self.store.verify_export(result["export_id"], output)["valid"])
        readiness = self.store.validate_training_readiness(
            result["export_id"], output,
            min_examples_per_split=1, min_task_groups_per_split=1,
        )
        self.assertFalse(readiness["ready"])
        self.assertEqual(readiness["reason"], "unsupported_row_schema")

    def test_zip_export_rejects_duplicate_dataset_and_manifest_members(self):
        for duplicate_name in ("dataset.jsonl", "manifest.json"):
            with self.subTest(duplicate_name=duplicate_name):
                output = self.root / f"duplicate-{duplicate_name.replace('.', '-')}.zip"
                result = self.store.export_bundle(output)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    with zipfile.ZipFile(output, "a") as archive:
                        archive.writestr(duplicate_name, b"duplicate member")

                artifact_hash = __import__("hashlib").sha256(output.read_bytes()).hexdigest()
                with self.store._connection() as connection:
                    connection.execute(
                        "UPDATE learning_exports SET bundle_sha256=? WHERE export_id=?",
                        (artifact_hash, result["export_id"]),
                    )

                verification = self.store.verify_export(result["export_id"], output)
                self.assertFalse(verification["valid"])
                self.assertEqual(verification["reason"], "unexpected_bundle_members")

                with patch.object(
                    self.store,
                    "verify_export",
                    side_effect=[
                        {"valid": True, "status": "active", "artifact_sha256": artifact_hash},
                        {"valid": True, "status": "active", "artifact_sha256": artifact_hash},
                    ],
                ):
                    readiness = self.store.validate_training_readiness(
                        result["export_id"], output,
                        min_examples_per_split=1, min_task_groups_per_split=1,
                    )
                self.assertFalse(readiness["ready"])
                self.assertEqual(readiness["reason"], "unexpected_bundle_members")

    def test_training_readiness_rejects_revoked_export(self):
        self.store.record(example())
        output = self.root / "revoked-training.jsonl"
        result = self.store.export_jsonl(output)
        self.store.revoke_consent("consent-001", "2026-11-07T12:00:00+00:00")
        readiness = self.store.validate_training_readiness(
            result["export_id"], output,
            min_examples_per_split=1, min_task_groups_per_split=1,
        )
        self.assertFalse(readiness["ready"])
        self.assertEqual(readiness["reason"], "invalidated")

    def test_training_readiness_rejects_legacy_manifest_without_split_contract(self):
        self.store.record(example())
        output = self.root / "legacy-training.jsonl"
        result = self.store.export_jsonl(output)
        with self.store._connection() as connection:
            row = connection.execute(
                "SELECT manifest_json FROM learning_exports WHERE export_id=?",
                (result["export_id"],),
            ).fetchone()
            manifest = json.loads(row["manifest_json"])
            manifest.pop("split_algorithm")
            connection.execute(
                "UPDATE learning_exports SET manifest_json=? WHERE export_id=?",
                (json.dumps(manifest), result["export_id"]),
            )
        self.assertTrue(self.store.verify_export(result["export_id"], output)["valid"])
        readiness = self.store.validate_training_readiness(
            result["export_id"], output,
            min_examples_per_split=1, min_task_groups_per_split=1,
        )
        self.assertFalse(readiness["ready"])
        self.assertEqual(readiness["reason"], "unsupported_split_algorithm")

    def test_training_readiness_validates_thresholds(self):
        output = self.root / "threshold-training.jsonl"
        result = self.store.export_jsonl(output)
        for value in (0, -1, True, 1.5, "1", 10**100):
            with self.subTest(value=value):
                with self.assertRaises(LearningDataError):
                    self.store.validate_training_readiness(
                        result["export_id"], output,
                        min_examples_per_split=value,
                    )

    def test_export_includes_consent_provenance(self):
        self.store.record(example())
        output = self.root / "consent-provenance.jsonl"
        self.store.export_jsonl(output)
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual(rows[0]["consent_id"], "consent-001")
        self.assertEqual(rows[0]["consent_policy_version"], "learning-consent-v1")

    def test_standalone_jsonl_export_is_registered_and_revocable(self):
        self.store.record(example())
        output = self.root / "registered.jsonl"
        result = self.store.export_jsonl(output)
        self.assertEqual(result["status"], "active")
        status = self.store.get_export_status(result["export_id"])
        self.assertEqual(status["export_kind"], "jsonl")
        self.assertEqual(status["artifact_path"], str(output.absolute()))
        self.assertEqual(status["status"], "active")
        self.assertTrue(self.store.verify_export(result["export_id"], output)["valid"])

        self.store.revoke_consent("consent-001", "2026-11-07T12:00:00+00:00")
        status = self.store.get_export_status(result["export_id"])
        self.assertEqual(status["status"], "invalidated")
        verification = self.store.verify_export(result["export_id"], output)
        self.assertFalse(verification["valid"])
        self.assertEqual(verification["reason"], "invalidated")

    def test_rejects_missing_consent(self):
        with self.assertRaises(LearningDataError):
            self.store.record(example(consent=False))

    def test_rejects_missing_privacy_review(self):
        for value in (False, "yes", 1):
            with self.subTest(value=value):
                with self.assertRaises(LearningDataError):
                    self.store.record(example(privacy_reviewed=value))

    def test_rejects_non_boolean_consent(self):
        with self.assertRaises(LearningDataError):
            self.store.record(example(consent="yes"))

    def test_rejects_unclassified_sensitive_flag(self):
        with self.assertRaises(LearningDataError):
            self.store.record(example(sensitive=None))

    def test_rejects_sensitive_content(self):
        with self.assertRaises(LearningDataError):
            self.store.record(example(sensitive=True))

    def test_rejects_invalid_quality(self):
        for value in (1.1, -0.1, float("nan"), float("inf"), float("-inf"), "0.9", True):
            with self.subTest(value=value):
                with self.assertRaises(LearningDataError):
                    self.store.record(example(quality_score=value))

    def test_rejects_duplicate_identifier(self):
        self.store.record(example())
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.record(example())

    def test_only_verified_success_is_exported(self):
        self.store.record(example())
        self.store.record(example(
            example_id="ex-002", task_id="task-002",
            outcome="verified_failure", prompt="bad", completion="bad",
        ))
        self.store.record(example(
            example_id="ex-003", task_id="task-003",
            outcome="unverified", prompt="unknown", completion="unknown",
        ))
        output = self.root / "dataset.jsonl"
        counts = self.store.export_jsonl(output)
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual(sum(counts[s] for s in ("train", "validation", "test")), 1)
        self.assertEqual([row["example_id"] for row in rows], ["ex-001"])

    def test_quality_threshold_excludes_low_quality(self):
        self.store.record(example(quality_score=0.89))
        counts = self.store.export_jsonl(self.root / "out.jsonl")
        self.assertEqual(sum(counts[s] for s in ("train", "validation", "test")), 0)

    def test_duplicate_content_is_exported_once(self):
        self.store.record(example())
        self.store.record(example(
            example_id="ex-002", task_id="task-002",
            evidence_ref="test://evidence/002",
        ))
        counts = self.store.export_jsonl(self.root / "out.jsonl")
        self.assertEqual(counts["excluded_duplicate"], 1)
        self.assertEqual(sum(counts[s] for s in ("train", "validation", "test")), 1)

    def test_splits_are_deterministic(self):
        self.store.record(example())
        first = self.root / "first.jsonl"
        second = self.root / "second.jsonl"
        self.store.export_jsonl(first)
        self.store.export_jsonl(second)
        self.assertEqual(first.read_text(), second.read_text())
        rows = [json.loads(line) for line in first.read_text().splitlines()]
        self.assertIn(rows[0]["split"], {"train", "validation", "test"})

    def test_rejects_non_integer_schema_version(self):
        for value in (1.0, True, "1"):
            with self.subTest(value=value):
                with self.assertRaises(LearningDataError):
                    self.store.record(example(schema_version=value))

    def test_rejects_oversized_integer_quality_score(self):
        with self.assertRaises(LearningDataError):
            self.store.record(example(quality_score=10**10000))

    def test_rejects_invalid_export_threshold(self):
        for value in (-0.1, 1.1, float("nan"), float("inf"), float("-inf"), "0.9", True):
            with self.subTest(value=value):
                with self.assertRaises(LearningDataError):
                    self.store.export_jsonl(self.root / "bad.jsonl", minimum_quality=value)

    def test_examples_from_same_task_share_a_split(self):
        self.store.record(example())
        self.store.record(example(
            example_id="ex-002", prompt="A different prompt",
            completion="A different completion",
        ))
        output = self.root / "grouped.jsonl"
        self.store.export_jsonl(output)
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["split"], rows[1]["split"])

    def test_rejects_oversized_integer_export_threshold(self):
        with self.assertRaises(LearningDataError):
            self.store.export_jsonl(
                self.root / "bad-large-threshold.jsonl",
                minimum_quality=10**10000,
            )


    def test_creates_private_storage_directories(self):
        database_dir = self.root / "new-database-dir" / "nested"
        LearningStore(database_dir / "learning.sqlite3")
        self.assertEqual(stat.S_IMODE(database_dir.parent.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(database_dir.stat().st_mode), 0o700)

        export_dir = self.root / "new-export-dir" / "nested"
        self.store.record(example())
        self.store.export_jsonl(export_dir / "dataset.jsonl")
        self.assertEqual(stat.S_IMODE(export_dir.parent.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(export_dir.stat().st_mode), 0o700)

    def test_database_file_is_owner_only(self):
        mode = stat.S_IMODE((self.root / "learning.sqlite3").stat().st_mode)
        self.assertEqual(mode, 0o600)

    def test_rejects_group_writable_non_sticky_ancestor(self):
        unsafe_parent = self.root / "unsafe-parent"
        unsafe_parent.mkdir(mode=0o700)
        os.chmod(unsafe_parent, 0o770)
        private_child = unsafe_parent / "private-child"
        private_child.mkdir(mode=0o700)
        with self.assertRaises(LearningDataError):
            LearningStore(private_child / "learning.sqlite3")

    def test_rejects_symlinked_directory_ancestor(self):
        real_parent = self.root / "real-parent"
        real_parent.mkdir(mode=0o700)
        linked_parent = self.root / "linked-parent"
        linked_parent.symlink_to(real_parent, target_is_directory=True)
        with self.assertRaises(LearningDataError):
            LearningStore(linked_parent / "learning.sqlite3")

    def test_rejects_non_private_database_directory(self):
        public_dir = self.root / "public-db"
        public_dir.mkdir(mode=0o755)
        os.chmod(public_dir, 0o755)
        with self.assertRaises(LearningDataError):
            LearningStore(public_dir / "learning.sqlite3")

    def test_rejects_existing_non_private_database_file(self):
        database = self.root / "public.sqlite3"
        database.write_bytes(b"not a database")
        os.chmod(database, 0o644)
        with self.assertRaises(LearningDataError):
            LearningStore(database)

    def test_rejects_database_symlink(self):
        target = self.root / "target.sqlite3"
        target.write_bytes(b"do not follow")
        link = self.root / "linked.sqlite3"
        link.symlink_to(target)
        with self.assertRaises(LearningDataError):
            LearningStore(link)

    def test_export_is_private_and_never_overwrites(self):
        self.store.record(example())
        output = self.root / "dataset.jsonl"
        self.store.export_jsonl(output)
        original = output.read_bytes()
        self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o600)
        with self.assertRaises(FileExistsError):
            self.store.export_jsonl(output)
        self.assertEqual(output.read_bytes(), original)

    def test_export_rejects_non_private_directory(self):
        public_dir = self.root / "public-export"
        public_dir.mkdir(mode=0o755)
        os.chmod(public_dir, 0o755)
        with self.assertRaises(LearningDataError):
            self.store.export_jsonl(public_dir / "dataset.jsonl")

    def test_failed_atomic_publication_leaves_no_partial_export(self):
        self.store.record(example())
        output = self.root / "dataset.jsonl"
        with patch("capri_core.learning.os.link", side_effect=OSError("link unavailable")):
            with self.assertRaises(OSError):
                self.store.export_jsonl(output)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".dataset.jsonl.*.tmp")), [])

    def test_export_refuses_symlink_destination(self):
        self.store.record(example())
        existing = self.root / "existing.jsonl"
        existing.write_text("preserve me")
        link = self.root / "dataset.jsonl"
        link.symlink_to(existing)
        with self.assertRaises(FileExistsError):
            self.store.export_jsonl(link)
        self.assertTrue(link.is_symlink())
        self.assertEqual(existing.read_text(), "preserve me")

    def test_export_surfaces_post_publish_directory_fsync_uncertainty(self):
        self.store.record(example())
        output = self.root / "dataset.jsonl"
        with patch("capri_core.learning._fsync_directory", side_effect=OSError("fsync failed")):
            with self.assertRaises(LearningExportOutcomeUncertainError) as raised:
                self.store.export_jsonl(output)
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual([row["example_id"] for row in rows], ["ex-001"])
        self.assertEqual(
            self.store.get_export_status(raised.exception.export_id)["status"],
            "publishing",
        )

    def test_reconcile_recovers_published_jsonl_after_interrupted_activation(self):
        self.store.record(example())
        output = self.root / "recoverable.jsonl"
        with patch(
            "capri_core.learning._fsync_directory",
            side_effect=OSError("directory sync interrupted"),
        ):
            with self.assertRaises(LearningExportOutcomeUncertainError) as raised:
                self.store.export_jsonl(output)

        export_id = raised.exception.export_id
        self.assertEqual(self.store.get_export_status(export_id)["status"], "publishing")
        recovered = self.store.reconcile_pending_exports()
        self.assertIn(export_id, recovered["activated"])
        self.assertTrue(self.store.verify_export(export_id, output)["valid"])
        second_pass = self.store.reconcile_pending_exports()
        self.assertEqual(second_pass["examined"], 0)
        self.assertEqual(second_pass["activated"], [])

    def test_reconcile_marks_legacy_pathless_publishing_export_failed(self):
        export_id = "00000000-0000-4000-8000-000000000123"
        with self.store._connection() as connection:
            connection.execute(
                """INSERT INTO learning_exports
                (export_id, bundle_sha256, manifest_json, status, created_at)
                VALUES (?, ?, ?, 'publishing', ?)""",
                (export_id, "0" * 64, "{}", "2026-11-24T12:00:00+00:00"),
            )
        recovered = self.store.reconcile_pending_exports()
        self.assertIn(export_id, recovered["failed"])
        self.assertEqual(self.store.get_export_status(export_id)["status"], "failed")

    def test_pathless_legacy_staging_path_is_retained_for_operator_review(self):
        export_id = "00000000-0000-4000-8000-000000000124"
        staging = self.root / ".orphaned-legacy-export.stage"
        staging.write_bytes(b"synthetic staging bytes")
        with self.store._connection() as connection:
            connection.execute(
                """INSERT INTO learning_exports
                (export_id, bundle_sha256, manifest_json, status, created_at, staging_path)
                VALUES (?, ?, ?, 'publishing', ?, ?)""",
                (
                    export_id, "0" * 64, "{}", "2026-11-24T12:00:00+00:00",
                    str(staging),
                ),
            )

        recovered = self.store.reconcile_pending_exports()
        status = self.store.get_export_status(export_id)
        self.assertIn(export_id, recovered["failed"])
        self.assertEqual(status["status"], "failed")
        self.assertEqual(status["artifact_path"], "")
        self.assertEqual(status["staging_path"], str(staging))
        self.assertTrue(staging.is_file())
        self.assertEqual(staging.read_bytes(), b"synthetic staging bytes")

        # Repeated reconciliation must not infer a safe deletion target from
        # a staging path when its intended artifact path is absent.
        second = self.store.reconcile_pending_exports()
        self.assertEqual(second["cleaned_staging"], 0)
        self.assertEqual(self.store.get_export_status(export_id)["staging_path"], str(staging))
        self.assertTrue(staging.is_file())

    def test_reconcile_fails_closed_when_pending_jsonl_artifact_is_missing(self):
        self.store.record(example())
        output = self.root / "missing-after-crash.jsonl"
        with patch(
            "capri_core.learning._fsync_directory",
            side_effect=OSError("directory sync interrupted"),
        ):
            with self.assertRaises(LearningExportOutcomeUncertainError) as raised:
                self.store.export_jsonl(output)
        output.unlink()

        recovered = self.store.reconcile_pending_exports()
        self.assertIn(raised.exception.export_id, recovered["failed"])
        self.assertEqual(
            self.store.get_export_status(raised.exception.export_id)["status"],
            "failed",
        )

    def test_reconcile_never_reactivates_revoked_pending_jsonl(self):
        self.store.record(example())
        output = self.root / "revoked-pending.jsonl"
        with patch(
            "capri_core.learning._fsync_directory",
            side_effect=OSError("directory sync interrupted"),
        ):
            with self.assertRaises(LearningExportOutcomeUncertainError) as raised:
                self.store.export_jsonl(output)
        self.store.revoke_consent("consent-001", "2026-11-07T12:00:00+00:00")

        recovered = self.store.reconcile_pending_exports()
        self.assertNotIn(raised.exception.export_id, recovered["activated"])
        self.assertEqual(
            self.store.get_export_status(raised.exception.export_id)["status"],
            "invalidated",
        )

    def test_rejects_oversized_example_fields(self):
        cases = {
            "example_id": "x" * (learning_module.MAX_EXAMPLE_ID_CHARS + 1),
            "task_id": "x" * (learning_module.MAX_TASK_ID_CHARS + 1),
            "capability": "x" * (learning_module.MAX_CAPABILITY_CHARS + 1),
            "prompt": "x" * (learning_module.MAX_PROMPT_CHARS + 1),
            "completion": "x" * (learning_module.MAX_COMPLETION_CHARS + 1),
            "evidence_ref": "x" * (learning_module.MAX_EVIDENCE_REF_CHARS + 1),
            "source": "x" * (learning_module.MAX_SOURCE_CHARS + 1),
        }
        for field, value in cases.items():
            with self.subTest(field=field):
                with self.assertRaises(LearningDataError):
                    self.store.record(example(**{field: value}))

    def test_rejects_oversized_and_invalid_capability_allowlists(self):
        output = self.root / "too-many-capabilities.jsonl"
        capabilities = (f"capability-{index}" for index in range(
            learning_module.MAX_ALLOWED_CAPABILITIES + 1
        ))
        with self.assertRaises(LearningDataError):
            self.store.export_jsonl(output, allowed_capabilities=capabilities)
        self.assertFalse(output.exists())

        for value in ("tool_execution", [None], ["x" * (learning_module.MAX_CAPABILITY_CHARS + 1)]):
            with self.subTest(value_type=type(value).__name__):
                with self.assertRaises(LearningDataError):
                    self.store.export_jsonl(self.root / "invalid-allowlist.jsonl", allowed_capabilities=value)

    def test_export_applies_capability_allowlist_before_duplicate_selection(self):
        self.store.record(example(capability="blocked"))
        self.store.record(example(
            example_id="ex-002", task_id="task-002", capability="tool_execution",
        ))
        output = self.root / "allowlisted-duplicate.jsonl"
        counts = self.store.export_jsonl(output, allowed_capabilities={"tool_execution"})
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual([row["example_id"] for row in rows], ["ex-002"])
        self.assertEqual(counts["excluded_duplicate"], 0)

    def test_export_streams_many_rows_and_preserves_duplicate_counts(self):
        for index in range(300):
            self.store.record(example(
                example_id=f"stream-{index:04d}",
                task_id=f"stream-task-{index:04d}",
                prompt=f"prompt-{index}",
                completion=f"completion-{index}",
            ))
        output = self.root / "streamed.jsonl"
        counts = self.store.export_jsonl(output)
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual(len(rows), 300)
        self.assertEqual(sum(counts[name] for name in ("train", "validation", "test")), 300)
        self.assertEqual(counts["excluded_duplicate"], 0)

    def test_export_rejects_too_many_consent_dependencies(self):
        dependency_count = learning_module.MAX_EXPORT_CONSENTS + 1
        with self.store._connection() as connection:
            for index in range(dependency_count):
                consent_id = f"bulk-consent-{index}"
                connection.execute(
                    """INSERT INTO learning_consents
                    (consent_id, scope, policy_version, evidence_ref, granted_at, revoked_at)
                    VALUES (?, 'curated_training_examples', 'learning-consent-v1', ?, 
                            '2026-11-06T11:00:00+00:00', NULL)""",
                    (consent_id, f"test://consent/{index}"),
                )
                connection.execute(
                    """INSERT INTO learning_examples (
                        example_id, task_id, capability, prompt, completion, outcome,
                        evidence_ref, quality_score, consent, privacy_reviewed, sensitive,
                        source, schema_version, content_hash, consent_id
                    ) VALUES (?, ?, 'tool_execution', 'p', 'c', 'verified_success',
                              'test://evidence/bulk', 0.98, 1, 1, 0, 'capri_task', 1, ?, ?)""",
                    (f"bulk-example-{index}", f"bulk-task-{index}", f"{index:064x}", consent_id),
                )
        output = self.root / "too-many-consents.jsonl"
        with self.assertRaises(LearningDataError):
            self.store.export_jsonl(output)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(f".{output.name}.*.jsonl.tmp")), [])

    def test_export_dependency_cap_counts_only_deduplicated_rows(self):
        dependency_count = learning_module.MAX_EXPORT_CONSENTS + 1
        with self.store._connection() as connection:
            for index in range(dependency_count):
                consent_id = f"duplicate-consent-{index}"
                connection.execute(
                    """INSERT INTO learning_consents
                    (consent_id, scope, policy_version, evidence_ref, granted_at, revoked_at)
                    VALUES (?, 'curated_training_examples', 'learning-consent-v1', ?,
                            '2026-11-06T11:00:00+00:00', NULL)""",
                    (consent_id, f"test://consent/duplicate/{index}"),
                )
                connection.execute(
                    """INSERT INTO learning_examples (
                        example_id, task_id, capability, prompt, completion, outcome,
                        evidence_ref, quality_score, consent, privacy_reviewed, sensitive,
                        source, schema_version, content_hash, consent_id
                    ) VALUES (?, ?, 'tool_execution', 'same prompt', 'same completion',
                              'verified_success', 'test://evidence/duplicate', 0.98,
                              1, 1, 0, 'capri_task', 1, ?, ?)""",
                    (
                        f"duplicate-example-{index}",
                        f"duplicate-task-{index}",
                        "b" * 64,
                        consent_id,
                    ),
                )
        output = self.root / "deduplicated-consent-cap.jsonl"
        self.store.export_jsonl(output)
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["consent_id"], "duplicate-consent-0")

    def test_capability_allowlist(self):
        self.store.record(example(capability="research"))
        counts = self.store.export_jsonl(
            self.root / "out.jsonl", allowed_capabilities={"tool_execution"}
        )
        self.assertEqual(sum(counts[s] for s in ("train", "validation", "test")), 0)


    def test_bundle_manifest_hash_and_registry_verification(self):
        self.store.record(example())
        output = self.root / "bundle.zip"
        result = self.store.export_bundle(output)
        self.assertEqual(result["status"], "active")
        self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o600)
        status = self.store.get_export_status(result["export_id"])
        self.assertEqual(status["status"], "active")
        verified = self.store.verify_export(result["export_id"], output)
        self.assertTrue(verified["valid"])
        self.assertEqual(verified["row_count"], 1)
        import zipfile
        with zipfile.ZipFile(output) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            dataset = archive.read("dataset.jsonl")
        self.assertEqual(manifest["consent_ids"], ["consent-001"])
        self.assertEqual(manifest["consent_policy_versions"], ["learning-consent-v1"])
        self.assertEqual(
            __import__("hashlib").sha256(dataset).hexdigest(),
            manifest["dataset_sha256"],
        )

    def test_bundle_file_is_fsynced_before_atomic_publication(self):
        self.store.record(example())
        output = self.root / "durable-bundle.zip"
        real_fsync = os.fsync
        real_link = os.link
        regular_file_fsync_sizes = []

        def tracked_fsync(descriptor):
            info = os.fstat(descriptor)
            if stat.S_ISREG(info.st_mode):
                regular_file_fsync_sizes.append(info.st_size)
            return real_fsync(descriptor)

        def tracked_link(source, destination, *args, **kwargs):
            if Path(destination) == output:
                # One regular-file fsync belongs to the JSONL staging file.
                # The second must be the completed ZIP archive, before publish.
                self.assertGreaterEqual(len(regular_file_fsync_sizes), 2)
            return real_link(source, destination, *args, **kwargs)

        with patch("capri_core.learning.os.fsync", side_effect=tracked_fsync):
            with patch("capri_core.learning.os.link", side_effect=tracked_link):
                result = self.store.export_bundle(output)

        self.assertEqual(result["status"], "active")
        self.assertGreaterEqual(len(regular_file_fsync_sizes), 2)

    def test_bundle_archive_fsync_failure_prevents_publication(self):
        self.store.record(example())
        output = self.root / "failed-durable-bundle.zip"
        real_fsync = os.fsync
        regular_file_calls = 0

        def fail_archive_fsync(descriptor):
            nonlocal regular_file_calls
            if stat.S_ISREG(os.fstat(descriptor).st_mode):
                regular_file_calls += 1
                if regular_file_calls == 2:
                    raise OSError("archive fsync failed")
            return real_fsync(descriptor)

        with patch("capri_core.learning.os.fsync", side_effect=fail_archive_fsync):
            with self.assertRaisesRegex(OSError, "archive fsync failed"):
                self.store.export_bundle(output)

        self.assertEqual(regular_file_calls, 2)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".failed-durable-bundle.zip.*.jsonl")), [])
        self.assertEqual(list(self.root.glob(".failed-durable-bundle.zip.*.tmp")), [])
        with self.store._connection() as connection:
            export_count = connection.execute(
                "SELECT COUNT(*) FROM learning_exports"
            ).fetchone()[0]
        self.assertEqual(export_count, 0)


    def test_bundle_directory_fsync_failure_keeps_published_bundle_nonactive(self):
        self.store.record(example())
        output = self.root / "uncertain-durable-bundle.zip"
        real_sync = learning_module._fsync_directory
        sync_calls = 0

        def fail_bundle_directory_sync(directory):
            nonlocal sync_calls
            sync_calls += 1
            if sync_calls == 1:
                raise OSError("bundle directory fsync failed")
            return real_sync(directory)

        with patch("capri_core.learning._fsync_directory", side_effect=fail_bundle_directory_sync):
            with self.assertRaises(LearningExportOutcomeUncertainError) as raised:
                self.store.export_bundle(output)

        self.assertEqual(sync_calls, 1)
        self.assertTrue(output.is_file())
        export_id = raised.exception.export_id
        self.assertEqual(raised.exception.path, str(output))
        status = self.store.get_export_status(export_id)
        self.assertIsNotNone(status)
        self.assertEqual(status["status"], "publishing")
        verification = self.store.verify_export(export_id, output)
        self.assertFalse(verification["valid"])
        self.assertEqual(verification["reason"], "publishing")
        self.assertEqual(verification["row_count"], 1)
        self.assertEqual(list(self.root.glob(".uncertain-durable-bundle.zip.*.jsonl")), [])
        self.assertEqual(list(self.root.glob(".uncertain-durable-bundle.zip.*.tmp")), [])
        recovered = self.store.reconcile_pending_exports()
        self.assertIn(export_id, recovered["activated"])
        self.assertTrue(self.store.verify_export(export_id, output)["valid"])
        self.assertEqual(self.store.reconcile_pending_exports()["examined"], 0)

    def test_bundle_is_invalidated_when_any_source_consent_is_revoked(self):
        self.store.record(example())
        output = self.root / "revocable.zip"
        result = self.store.export_bundle(output)
        self.assertTrue(self.store.verify_export(result["export_id"], output)["valid"])
        self.store.revoke_consent("consent-001", "2026-11-23T12:00:00+00:00")
        status = self.store.get_export_status(result["export_id"])
        self.assertEqual(status["status"], "invalidated")
        verification = self.store.verify_export(result["export_id"], output)
        self.assertFalse(verification["valid"])
        self.assertEqual(verification["reason"], "invalidated")

    def test_verify_export_observes_consent_revoked_during_file_verification(self):
        self.store.record(example())
        output = self.root / "revoked-during-verification.zip"
        result = self.store.export_bundle(output)
        self.assertEqual(result["status"], "active")

        original_read = learning_module.zipfile.ZipFile.read
        revoked = False

        def revoke_after_manifest_read(archive, name, pwd=None):
            nonlocal revoked
            content = original_read(archive, name, pwd)
            if name == "manifest.json" and not revoked:
                revoked = True
                self.store.revoke_consent(
                    "consent-001", "2026-11-24T12:00:00+00:00"
                )
            return content

        with patch.object(
            learning_module.zipfile.ZipFile,
            "read",
            autospec=True,
            side_effect=revoke_after_manifest_read,
        ):
            verification = self.store.verify_export(result["export_id"], output)

        self.assertTrue(revoked)
        self.assertFalse(verification["valid"])
        self.assertEqual(verification["reason"], "invalidated")
        self.assertEqual(verification["status"], "invalidated")

    def test_bundle_detects_tampering_and_unknown_registry_entries(self):
        self.store.record(example())
        output = self.root / "tampered.zip"
        result = self.store.export_bundle(output)
        output.write_bytes(output.read_bytes() + b"tamper")
        self.assertEqual(
            self.store.verify_export(result["export_id"], output)["reason"],
            "bundle_hash_mismatch",
        )
        self.assertEqual(
            self.store.verify_export("00000000-0000-4000-8000-000000000000", output)["reason"],
            "unregistered",
        )

    def test_bundle_never_overwrites_existing_destination(self):
        self.store.record(example())
        output = self.root / "existing.zip"
        output.write_bytes(b"preserve")
        with self.assertRaises(FileExistsError):
            self.store.export_bundle(output)
        self.assertEqual(output.read_bytes(), b"preserve")
        with self.store._connection() as connection:
            count = connection.execute("SELECT COUNT(*) FROM learning_exports").fetchone()[0]
        self.assertEqual(count, 0)

    def test_bundle_with_no_eligible_rows_has_empty_consent_dependencies(self):
        self.store.record(example(outcome="verified_failure"))
        output = self.root / "empty.zip"
        result = self.store.export_bundle(output)
        self.assertTrue(self.store.verify_export(result["export_id"], output)["valid"])
        import zipfile
        with zipfile.ZipFile(output) as archive:
            manifest = json.loads(archive.read("manifest.json"))
        self.assertEqual(manifest["consent_ids"], [])
        self.assertEqual(manifest["row_count"], 0)


    def test_export_registry_enforces_consent_and_export_foreign_keys(self):
        with self.store._connection() as connection:
            enabled = connection.execute("PRAGMA foreign_keys").fetchone()[0]
            references = connection.execute(
                "PRAGMA foreign_key_list(learning_export_consents)"
            ).fetchall()
        self.assertEqual(enabled, 1)
        self.assertEqual(
            {(row["table"], row["from"], row["to"]) for row in references},
            {
                ("learning_exports", "export_id", "export_id"),
                ("learning_consents", "consent_id", "consent_id"),
            },
        )

    def test_dataset_reviews_persist_and_reauthenticate(self):
        output = self.root / "reviewed-export.jsonl"
        result = self.store.export_jsonl(output)
        verification = self.store.verify_export(result["export_id"], output)
        reviews = [
            dataset_review(result["export_id"], verification["artifact_sha256"], "reviewer-a"),
            dataset_review(result["export_id"], verification["artifact_sha256"], "reviewer-b"),
        ]
        recorded = self.store.record_dataset_reviews(result["export_id"], output, reviews)
        status = self.store.get_dataset_review_status(result["export_id"], output)
        self.assertTrue(recorded["approved"])
        self.assertTrue(status["approved"])
        self.assertEqual(recorded["review_digest"], status["review_digest"])

    def test_dataset_reviews_require_a_trusted_verifier(self):
        unverified_store = LearningStore(self.root / "unverified.sqlite3")
        with self.assertRaises(LearningDataError):
            unverified_store.record_dataset_reviews("not-an-export", self.root / "missing.jsonl", [])

    def test_dataset_reviews_become_unusable_after_consent_revocation(self):
        self.store.record(example())
        output = self.root / "reviewed-revocable.jsonl"
        result = self.store.export_jsonl(output, minimum_quality=0.0)
        verification = self.store.verify_export(result["export_id"], output)
        reviews = [
            dataset_review(result["export_id"], verification["artifact_sha256"], "reviewer-a"),
            dataset_review(result["export_id"], verification["artifact_sha256"], "reviewer-b"),
        ]
        self.store.record_dataset_reviews(result["export_id"], output, reviews)
        self.assertTrue(self.store.get_dataset_review_status(result["export_id"], output)["approved"])
        self.store.revoke_consent("consent-001", "2026-12-07T09:00:00+00:00")
        status = self.store.get_dataset_review_status(result["export_id"], output)
        self.assertFalse(status["approved"])
        self.assertEqual(status["reason"], "invalidated")

    def test_dataset_reviews_are_unique_per_reviewer_and_artifact(self):
        output = self.root / "review-unique.jsonl"
        result = self.store.export_jsonl(output)
        verification = self.store.verify_export(result["export_id"], output)
        reviews = [
            dataset_review(result["export_id"], verification["artifact_sha256"], "reviewer-a"),
            dataset_review(result["export_id"], verification["artifact_sha256"], "reviewer-b"),
        ]
        self.store.record_dataset_reviews(result["export_id"], output, reviews)
        with self.assertRaises(LearningDataError):
            self.store.record_dataset_reviews(result["export_id"], output, reviews)

    def test_backup_round_trip_preserves_all_five_tables_and_export_dependencies(self):
        self.store.record(example())
        jsonl_path = self.root / "backup-source.jsonl"
        jsonl_result = self.store.export_jsonl(jsonl_path, minimum_quality=0.0)
        bundle_path = self.root / "backup-source.zip"
        bundle_result = self.store.export_bundle(bundle_path, minimum_quality=0.0)
        jsonl_verification = self.store.verify_export(jsonl_result["export_id"], jsonl_path)
        self.store.record_dataset_reviews(
            jsonl_result["export_id"],
            jsonl_path,
            [
                dataset_review(jsonl_result["export_id"], jsonl_verification["artifact_sha256"], "reviewer-a"),
                dataset_review(jsonl_result["export_id"], jsonl_verification["artifact_sha256"], "reviewer-b"),
            ],
        )
        backup_path = self.root / "learning-backup.sqlite3"

        self.assertEqual(self.store.integrity_check(), "ok")
        self.assertEqual(
            self.store.backup_to(backup_path), str(backup_path.absolute())
        )
        self.assertEqual(stat.S_IMODE(backup_path.stat().st_mode), 0o600)

        restored = LearningStore(
            backup_path,
            reviewer_verifier=lambda review: review.attestation_ref.startswith("test://review/"),
        )
        self.assertEqual(restored.integrity_check(), "ok")
        self.assertTrue(
            restored.get_dataset_review_status(jsonl_result["export_id"], jsonl_path)["approved"]
        )
        self.assertEqual(restored.counts(), {"verified_success": 1})
        self.assertTrue(restored.verify_export(jsonl_result["export_id"], jsonl_path)["valid"])
        self.assertTrue(restored.verify_export(bundle_result["export_id"], bundle_path)["valid"])

        connection = sqlite3.connect(backup_path)
        try:
            counts = {
                table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in (
                    "learning_examples", "learning_consents",
                    "learning_exports", "learning_export_consents",
                    "learning_dataset_reviews",
                )
            }
        finally:
            connection.close()
        self.assertEqual(
            counts,
            {
                "learning_examples": 1,
                "learning_consents": 1,
                "learning_exports": 2,
                "learning_export_consents": 2,
                "learning_dataset_reviews": 2,
            },
        )

    def test_backup_refuses_existing_destination_and_live_database(self):
        destination = self.root / "private-backup.sqlite3"
        self.store.backup_to(destination)
        with self.assertRaises(LearningDataError):
            self.store.backup_to(destination)
        with self.assertRaises(LearningDataError):
            self.store.backup_to(self.store.database)

    def test_backup_rejects_example_content_hash_corruption(self):
        self.store.record(example())
        with self.store._connection() as connection:
            connection.execute(
                "UPDATE learning_examples SET content_hash=? WHERE example_id=?",
                ("0" * 64, "ex-001"),
            )
        self.assertEqual(self.store.integrity_check(), "semantic validation failed")
        with self.assertRaises(LearningDataError):
            self.store.backup_to(self.root / "corrupt-example-backup.sqlite3")
        self.assertFalse((self.root / "corrupt-example-backup.sqlite3").exists())

    def test_backup_rejects_export_dependency_manifest_mismatch(self):
        self.store.record(example())
        output = self.root / "dependency-mismatch.zip"
        result = self.store.export_bundle(output, minimum_quality=0.0)
        with self.store._connection() as connection:
            row = connection.execute(
                "SELECT manifest_json FROM learning_exports WHERE export_id=?",
                (result["export_id"],),
            ).fetchone()
            manifest = json.loads(row["manifest_json"])
            manifest["consent_ids"] = []
            connection.execute(
                "UPDATE learning_exports SET manifest_json=? WHERE export_id=?",
                (json.dumps(manifest, sort_keys=True, separators=(",", ":")), result["export_id"]),
            )
        self.assertEqual(self.store.integrity_check(), "semantic validation failed")
        with self.assertRaises(LearningDataError):
            self.store.backup_to(self.root / "corrupt-export-backup.sqlite3")

    def test_backup_rejects_active_export_with_revoked_consent(self):
        self.store.record(example())
        output = self.root / "revoked-active.zip"
        result = self.store.export_bundle(output, minimum_quality=0.0)
        self.store.revoke_consent("consent-001", "2026-11-24T12:00:00+00:00")
        with self.store._connection() as connection:
            connection.execute(
                "UPDATE learning_exports SET status='active' WHERE export_id=?",
                (result["export_id"],),
            )
        self.assertEqual(self.store.integrity_check(), "semantic validation failed")
        with self.assertRaises(LearningDataError):
            self.store.backup_to(self.root / "revoked-export-backup.sqlite3")

    def test_multiprocess_reconciliation_never_reactivates_revoked_export(self):
        self.store.record(example())
        output = self.root / "multiprocess-reconcile.zip"
        result = self.store.export_bundle(output, minimum_quality=0.0)
        with self.store._connection() as connection:
            connection.execute(
                "UPDATE learning_exports SET status='publishing' WHERE export_id=?",
                (result["export_id"],),
            )

        context = multiprocessing.get_context("spawn")
        start_event = context.Event()
        result_queue = context.Queue()
        reconcile = context.Process(
            target=_reconcile_learning_exports_worker,
            args=(self.store.database, start_event, result_queue),
        )
        revoke = context.Process(
            target=_revoke_learning_consent_worker,
            args=(self.store.database, "consent-001", start_event, result_queue),
        )
        reconcile.start()
        revoke.start()
        start_event.set()
        reconcile.join(20)
        revoke.join(20)
        if reconcile.is_alive():
            reconcile.terminate()
            reconcile.join()
        if revoke.is_alive():
            revoke.terminate()
            revoke.join()
        results = [result_queue.get(timeout=5) for _ in range(2)]
        exitcodes = (reconcile.exitcode, revoke.exitcode)
        result_queue.close()
        result_queue.join_thread()
        reconcile.close()
        revoke.close()

        self.assertEqual(exitcodes, (0, 0))
        self.assertEqual({result[0] for result in results}, {"reconciled", "revoked"})
        self.assertNotIn("error", {result[0] for result in results})
        status = self.store.get_export_status(result["export_id"])
        self.assertEqual(status["status"], "invalidated")
        self.assertFalse(self.store.verify_export(result["export_id"], output)["valid"])
        self.assertEqual(self.store.counts(), {})


if __name__ == "__main__":
    unittest.main()
