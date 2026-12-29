import tempfile
import unittest
from pathlib import Path

from capri_core.learning_review import DatasetReview, REQUIRED_REVIEW_DIMENSIONS, REVIEW_RUBRIC_VERSION
from capri_core.repository_corpus import build_repository_corpus
from capri_core.repository_corpus_adaptation import (
    RepositoryCorpusAuthorizationError,
    authorize_repository_corpus_training,
    load_authorized_repository_partition,
    validate_repository_corpus_reviews,
)

REVISION = "a" * 40
SOURCE = b"repository source\n"


def make_artifact():
    examples = []
    for split_name in ("train", "validation", "test"):
        # Search deterministic IDs until each split has five distinct task groups.
        found = []
        i = 0
        while len(found) < 5:
            task_id = f"{split_name}-{i}"
            from capri_core.repository_corpus import split_for_repository_task
            if split_for_repository_task(task_id) == split_name:
                found.append(task_id)
            i += 1
        for task_index, task_id in enumerate(found):
            examples.append({
                "example_id": f"{split_name}-{task_index}",
                "task_id": task_id,
                "capability": "repo_knowledge",
                "prompt": f"Question {split_name} {task_index}",
                "completion": f"Grounded answer {split_name} {task_index}",
                "source_paths": ["docs/guide.md"],
            })
    return build_repository_corpus(examples, {"docs/guide.md": SOURCE}, source_revision=REVISION)


def make_reviews(corpus_id, digest):
    reviews = []
    for reviewer in ("reviewer-a", "reviewer-b"):
        reviews.append(DatasetReview(
            review_id=f"review-{reviewer}",
            export_id=corpus_id,
            artifact_sha256=digest,
            reviewer_id=reviewer,
            rubric_version=REVIEW_RUBRIC_VERSION,
            reviewed_at="2026-12-08T10:00:00+01:00",
            decision="approve",
            dimension_results={name: "pass" for name in REQUIRED_REVIEW_DIMENSIONS},
            attestation_ref=f"attestation:{reviewer}",
            evidence_refs=(f"evidence:{reviewer}",),
        ))
    return reviews


class RepositoryCorpusAdaptationTests(unittest.TestCase):
    def setUp(self):
        self.artifact = make_artifact()
        self.review_calls = []
        report = validate_repository_corpus_reviews(
            self.artifact,
            # The helper derives the exact corpus ID from the artifact digest.
            self._reviews(),
            reviewer_verifier=lambda review: self.review_calls.append(review.reviewer_id) is None or True,
        )
        self.reviews = self._reviews()
        self.assertTrue(report["approved"])

    def _reviews(self):
        from capri_core.repository_corpus import validate_repository_corpus_artifact
        from capri_core.repository_corpus_adaptation import _corpus_id
        digest = validate_repository_corpus_artifact(self.artifact)["artifact_sha256"]
        return make_reviews(_corpus_id(digest), digest)

    def test_reviews_are_bound_to_exact_artifact_and_distinct_reviewers(self):
        calls = []
        report = validate_repository_corpus_reviews(
            self.artifact, self.reviews, reviewer_verifier=lambda review: calls.append(review.reviewer_id) is None or True,
        )
        self.assertTrue(report["approved"])
        self.assertEqual(set(calls), {"reviewer-a", "reviewer-b"})
        with self.assertRaises(RepositoryCorpusAuthorizationError):
            validate_repository_corpus_reviews(
                self.artifact, self.reviews[:1], reviewer_verifier=lambda review: True,
            )

    def test_authorization_and_partition_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text('{"model":"test"}', encoding="utf-8")
            requests = []
            authorization = authorize_repository_corpus_training(
                self.artifact,
                self.reviews,
                reviewer_verifier=lambda review: True,
                model_path=directory,
                model_id="local-test-model",
                license_id="Apache-2.0",
                license_verifier=lambda *args: True,
                training_authorizer=lambda request: requests.append(request) or "host-approval-1",
                min_examples_per_split=5,
                min_task_groups_per_split=5,
            )
            self.assertEqual(authorization.authorization_ref, "host-approval-1")
            self.assertEqual(len(load_authorized_repository_partition(
                self.artifact, authorization, partition="train",
                authorization_checker=lambda ref, request: True,
            )), 5)
            self.assertEqual(len(load_authorized_repository_partition(
                self.artifact, authorization, partition="validation",
                authorization_checker=lambda ref, request: True,
            )), 5)
            self.assertEqual(requests[0]["test_partition_policy"],
                             "frozen_holdout_never_available_to_training_or_validation")
            with self.assertRaises(RepositoryCorpusAuthorizationError):
                load_authorized_repository_partition(
                    self.artifact, authorization, partition="test",
                    authorization_checker=lambda ref, request: True,
                )

    def test_default_minimums_reject_small_corpus_before_callbacks(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(RepositoryCorpusAuthorizationError, "examples"):
                authorize_repository_corpus_training(
                    self.artifact, self.reviews,
                    reviewer_verifier=lambda review: True,
                    model_path=directory,
                    model_id="local-test-model",
                    license_id="Apache-2.0",
                    license_verifier=lambda *args: True,
                    training_authorizer=lambda request: "approval",
                )

    def test_license_or_host_denial_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text("{}", encoding="utf-8")
            kwargs = dict(
                reviewer_verifier=lambda review: True,
                model_path=directory,
                model_id="local-test-model",
                license_id="Apache-2.0",
                min_examples_per_split=5,
                min_task_groups_per_split=5,
            )
            with self.assertRaises(RepositoryCorpusAuthorizationError):
                authorize_repository_corpus_training(
                    self.artifact, self.reviews, license_verifier=lambda *args: False,
                    training_authorizer=lambda request: "approval", **kwargs,
                )
            with self.assertRaises(RepositoryCorpusAuthorizationError):
                authorize_repository_corpus_training(
                    self.artifact, self.reviews, license_verifier=lambda *args: True,
                    training_authorizer=lambda request: (_ for _ in ()).throw(RuntimeError()),
                    **kwargs,
                )

    def test_host_revocation_is_rechecked_before_partition_access(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text("{}", encoding="utf-8")
            authorization = authorize_repository_corpus_training(
                self.artifact, self.reviews,
                reviewer_verifier=lambda review: True,
                model_path=directory,
                model_id="local-test-model",
                license_id="Apache-2.0",
                license_verifier=lambda *args: True,
                training_authorizer=lambda request: "approval",
                min_examples_per_split=5,
                min_task_groups_per_split=5,
            )
            with self.assertRaisesRegex(RepositoryCorpusAuthorizationError, "revoked"):
                load_authorized_repository_partition(
                    self.artifact, authorization, partition="train",
                    authorization_checker=lambda ref, request: False,
                )

    def test_model_artifact_change_during_authorization_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            model_file = Path(directory, "config.json")
            model_file.write_text("before", encoding="utf-8")

            def mutate_model(request):
                model_file.write_text("after", encoding="utf-8")
                return "approval"

            with self.assertRaisesRegex(RepositoryCorpusAuthorizationError, "changed during authorization"):
                authorize_repository_corpus_training(
                    self.artifact, self.reviews,
                    reviewer_verifier=lambda review: True,
                    model_path=directory,
                    model_id="local-test-model",
                    license_id="Apache-2.0",
                    license_verifier=lambda *args: True,
                    training_authorizer=mutate_model,
                    min_examples_per_split=5,
                    min_task_groups_per_split=5,
                )

    def test_changed_artifact_cannot_use_existing_capability(self):
        from dataclasses import replace
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text("{}", encoding="utf-8")
            authorization = authorize_repository_corpus_training(
                self.artifact, self.reviews,
                reviewer_verifier=lambda review: True,
                model_path=directory,
                model_id="local-test-model",
                license_id="Apache-2.0",
                license_verifier=lambda *args: True,
                training_authorizer=lambda request: "approval",
                min_examples_per_split=5,
                min_task_groups_per_split=5,
            )
            changed = replace(self.artifact, examples_jsonl=self.artifact.examples_jsonl + " ")
            with self.assertRaises(RepositoryCorpusAuthorizationError):
                load_authorized_repository_partition(
                    changed, authorization, partition="train",
                    authorization_checker=lambda ref, request: True,
                )


if __name__ == "__main__":
    unittest.main()
