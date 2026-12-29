import tempfile
import unittest
from pathlib import Path

from capri_core.adaptation import (
    authorize_training,
    check_training_export_active,
    hash_local_model_directory,
    load_authorized_partition,
)
from capri_core.lora_training import run_local_lora_sft
from capri_core.learning import (
    LearningConsent,
    LearningDataError,
    LearningExample,
    LearningStore,
)
from capri_core.learning_review import (
    DatasetReview,
    REQUIRED_REVIEW_DIMENSIONS,
    REVIEW_RUBRIC_VERSION,
)


def task_id_for_split(split):
    for index in range(100_000):
        task_id = f"adaptation-task-{index}"
        if LearningStore._split(task_id) == split:
            return task_id
    raise AssertionError(f"could not find a task ID for {split}")


class AdaptationAuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = LearningStore(
            self.root / "learning.sqlite3",
            consent_verifier=lambda consent: consent.evidence_ref.startswith("test://consent/"),
            reviewer_verifier=lambda review: review.attestation_ref.startswith("test://review/"),
        )
        self.store.record_consent(LearningConsent(
            consent_id="consent-adaptation",
            scope="curated_training_examples",
            policy_version="learning-consent-v1",
            evidence_ref="test://consent/adaptation",
            granted_at="2026-12-08T08:00:00+00:00",
        ))
        for split in ("train", "validation", "test"):
            task_id = task_id_for_split(split)
            self.store.record(LearningExample(
                example_id=f"example-{split}",
                task_id=task_id,
                capability="tool_execution",
                prompt=f"Prompt for {split}",
                completion=f"Verified completion for {split}",
                outcome="verified_success",
                evidence_ref=f"test://evidence/{split}",
                quality_score=0.99,
                consent=True,
                privacy_reviewed=True,
                sensitive=False,
                consent_id="consent-adaptation",
            ))
        self.artifact = self.root / "dataset.jsonl"
        self.model_path = self.root / "local-model"
        self.model_path.mkdir()
        (self.model_path / "config.json").write_text('{"model_type":"test"}', encoding="utf-8")
        self.export = self.store.export_jsonl(self.artifact, minimum_quality=0.0)
        verified = self.store.verify_export(self.export["export_id"], self.artifact)
        self.reviews = [
            self._review("reviewer-a", verified["artifact_sha256"]),
            self._review("reviewer-b", verified["artifact_sha256"]),
        ]
        self.store.record_dataset_reviews(self.export["export_id"], self.artifact, self.reviews)

    def tearDown(self):
        self.temp.cleanup()

    def _review(self, reviewer_id, digest, export_id=None):
        return DatasetReview(
            review_id=f"review-{reviewer_id}",
            export_id=export_id or self.export["export_id"],
            artifact_sha256=digest,
            reviewer_id=reviewer_id,
            rubric_version=REVIEW_RUBRIC_VERSION,
            reviewed_at="2026-12-08T08:30:00+00:00",
            decision="approve",
            dimension_results={dimension: "pass" for dimension in REQUIRED_REVIEW_DIMENSIONS},
            attestation_ref=f"test://review/{reviewer_id}",
            evidence_refs=(f"test://review-evidence/{reviewer_id}",),
        )

    def _authorize(self, **overrides):
        options = {
            "store": self.store,
            "export_id": self.export["export_id"],
            "artifact_path": self.artifact,
            "model_path": self.model_path,
            "model_id": "local/test-model",
            "license_id": "Apache-2.0",
            "license_verifier": lambda model_id, license_id, model_path, model_sha256: (
                model_id == "local/test-model"
                and license_id == "Apache-2.0"
                and Path(model_path) == self.model_path
                and len(model_sha256) == 64
            ),
            "training_authorizer": lambda request: "host-approval-test-001",
            "min_examples_per_split": 1,
            "min_task_groups_per_split": 1,
        }
        options.update(overrides)
        return authorize_training(**options)

    def test_authorized_loader_exposes_train_and_validation_but_not_test(self):
        authorization = self._authorize()
        train = load_authorized_partition(
            self.store, self.artifact, authorization, partition="train",
        )
        validation = load_authorized_partition(
            self.store, self.artifact, authorization, partition="validation",
        )
        self.assertEqual([row["split"] for row in train], ["train"])
        self.assertEqual([row["split"] for row in validation], ["validation"])
        self.assertNotIn("test", {row["split"] for row in train + validation})
        with self.assertRaises(LearningDataError):
            load_authorized_partition(
                self.store, self.artifact, authorization, partition="test",
            )

    def test_zip_export_uses_the_same_authorized_partition_boundary(self):
        bundle = self.root / "dataset.zip"
        export = self.store.export_bundle(bundle, minimum_quality=0.0)
        verified = self.store.verify_export(export["export_id"], bundle)
        reviews = [
            self._review("zip-reviewer-a", verified["artifact_sha256"], export["export_id"]),
            self._review("zip-reviewer-b", verified["artifact_sha256"], export["export_id"]),
        ]
        self.store.record_dataset_reviews(export["export_id"], bundle, reviews)
        authorization = authorize_training(
            self.store,
            export["export_id"],
            bundle,
            model_path=self.model_path,
            model_id="local/test-model",
            license_id="Apache-2.0",
            license_verifier=lambda model_id, license_id, model_path, model_sha256: True,
            training_authorizer=lambda request: "host-approval-zip-001",
            min_examples_per_split=1,
            min_task_groups_per_split=1,
        )
        train = load_authorized_partition(
            self.store, bundle, authorization, partition="train",
        )
        validation = load_authorized_partition(
            self.store, bundle, authorization, partition="validation",
        )
        self.assertEqual([row["split"] for row in train], ["train"])
        self.assertEqual([row["split"] for row in validation], ["validation"])

    def test_model_artifact_change_invalidates_training_authorization(self):
        authorization = self._authorize()
        before = hash_local_model_directory(self.model_path)
        (self.model_path / "weights.bin").write_bytes(b"changed model bytes")
        after = hash_local_model_directory(self.model_path)
        self.assertNotEqual(before, after)
        with self.assertRaises(LearningDataError):
            run_local_lora_sft(
                self.store,
                self.artifact,
                authorization,
                model_path=self.model_path,
                output_dir=self.root / "adapter-output",
            )

    def test_license_denial_fails_closed(self):
        with self.assertRaises(LearningDataError):
            self._authorize(license_verifier=lambda model_id, license_id, model_path, model_sha256: False)

    def test_host_authorization_denial_fails_closed(self):
        with self.assertRaises(LearningDataError):
            self._authorize(training_authorizer=lambda request: "")

    def test_consent_revocation_invalidates_existing_training_capability(self):
        authorization = self._authorize()
        self.store.revoke_consent(
            "consent-adaptation", "2026-12-08T09:00:00+00:00",
        )
        with self.assertRaises(LearningDataError):
            load_authorized_partition(
                self.store, self.artifact, authorization, partition="train",
            )

    def test_fast_registry_check_stops_after_consent_revocation(self):
        authorization = self._authorize()
        check_training_export_active(self.store, authorization)
        self.store.revoke_consent(
            "consent-adaptation", "2026-12-08T09:00:00+00:00",
        )
        with self.assertRaises(LearningDataError):
            check_training_export_active(self.store, authorization)

    def test_revocation_during_host_authorization_prevents_capability_issuance(self):
        def revoke_during_authorization(request):
            self.store.revoke_consent(
                "consent-adaptation", "2026-12-08T09:00:00+00:00",
            )
            return "host-approval-test-002"

        with self.assertRaises(LearningDataError):
            self._authorize(training_authorizer=revoke_during_authorization)

    def test_unissued_capability_is_rejected(self):
        authorization = self._authorize()
        forged = type(authorization)(
            export_id=authorization.export_id,
            artifact_sha256=authorization.artifact_sha256,
            model_artifact_sha256=authorization.model_artifact_sha256,
            review_digest=authorization.review_digest,
            model_id=authorization.model_id,
            license_id=authorization.license_id,
            authorization_ref=authorization.authorization_ref,
            readiness_report=authorization.readiness_report,
            _seal=object(),
        )
        with self.assertRaises(LearningDataError):
            load_authorized_partition(
                self.store, self.artifact, forged, partition="train",
            )


if __name__ == "__main__":
    unittest.main()
