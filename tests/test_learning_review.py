import unittest

from capri_core.learning_review import (
    DatasetReview,
    DatasetReviewError,
    REQUIRED_REVIEW_DIMENSIONS,
    REVIEW_RUBRIC_VERSION,
    validate_dataset_reviews,
)

EXPORT_ID = "7b8d4a9e-6c2f-4b1a-8d3e-123456789abc"
ARTIFACT_HASH = "a" * 64


def make_review(reviewer_id, *, decision="approve", failed=(), review_id=None):
    dimensions = {
        name: ("fail" if name in failed else "pass")
        for name in REQUIRED_REVIEW_DIMENSIONS
    }
    return DatasetReview(
        review_id=review_id or f"review-{reviewer_id}",
        export_id=EXPORT_ID,
        artifact_sha256=ARTIFACT_HASH,
        reviewer_id=reviewer_id,
        rubric_version=REVIEW_RUBRIC_VERSION,
        reviewed_at="2026-12-07T08:00:00+01:00",
        decision=decision,
        dimension_results=dimensions,
        attestation_ref=f"attestation:{reviewer_id}",
        evidence_refs=(f"evidence:{reviewer_id}",),
    )


class DatasetReviewTests(unittest.TestCase):
    def test_two_authenticated_independent_approvals_pass(self):
        reviews = [make_review("reviewer-a"), make_review("reviewer-b")]
        report = validate_dataset_reviews(
            EXPORT_ID, ARTIFACT_HASH, reviews, reviewer_verifier=lambda review: True
        )
        self.assertTrue(report["approved"])
        self.assertEqual(report["review_count"], 2)
        self.assertEqual(report["reviewer_count"], 2)
        self.assertEqual(len(report["review_digest"]), 64)

    def test_one_reviewer_is_insufficient(self):
        with self.assertRaises(DatasetReviewError):
            validate_dataset_reviews(
                EXPORT_ID, ARTIFACT_HASH, [make_review("reviewer-a")],
                reviewer_verifier=lambda review: True,
            )

    def test_same_reviewer_cannot_supply_two_reviews(self):
        reviews = [
            make_review("reviewer-a", review_id="r1"),
            make_review("reviewer-a", review_id="r2"),
        ]
        with self.assertRaises(DatasetReviewError):
            validate_dataset_reviews(
                EXPORT_ID, ARTIFACT_HASH, reviews,
                reviewer_verifier=lambda review: True,
            )

    def test_unauthenticated_reviewer_fails_closed(self):
        reviews = [make_review("reviewer-a"), make_review("reviewer-b")]
        with self.assertRaises(DatasetReviewError):
            validate_dataset_reviews(
                EXPORT_ID, ARTIFACT_HASH, reviews,
                reviewer_verifier=lambda review: False,
            )

    def test_verifier_exception_fails_closed(self):
        def broken(_review):
            raise RuntimeError("verifier unavailable")
        with self.assertRaises(DatasetReviewError):
            validate_dataset_reviews(
                EXPORT_ID, ARTIFACT_HASH,
                [make_review("reviewer-a"), make_review("reviewer-b")],
                reviewer_verifier=broken,
            )

    def test_artifact_hash_mismatch_fails(self):
        review = make_review("reviewer-a")
        bad = DatasetReview(**{**review.__dict__, "artifact_sha256": "b" * 64})
        with self.assertRaises(DatasetReviewError):
            validate_dataset_reviews(
                EXPORT_ID, ARTIFACT_HASH, [bad, make_review("reviewer-b")],
                reviewer_verifier=lambda review: True,
            )

    def test_approval_with_failed_dimension_is_invalid(self):
        bad = make_review("reviewer-a", failed={"privacy_and_sensitivity"})
        with self.assertRaises(DatasetReviewError):
            validate_dataset_reviews(
                EXPORT_ID, ARTIFACT_HASH, [bad, make_review("reviewer-b")],
                reviewer_verifier=lambda review: True,
            )

    def test_rejection_produces_non_approved_report(self):
        reviews = [
            make_review("reviewer-a", decision="reject", failed={"evidence_support"}),
            make_review("reviewer-b"),
        ]
        report = validate_dataset_reviews(
            EXPORT_ID, ARTIFACT_HASH, reviews, reviewer_verifier=lambda review: True
        )
        self.assertFalse(report["approved"])
        self.assertEqual(report["failed_dimensions"], ["evidence_support"])

    def test_missing_dimension_fails(self):
        review = make_review("reviewer-a")
        dimensions = dict(review.dimension_results)
        dimensions.pop("licensing_and_usage_rights")
        bad = DatasetReview(**{**review.__dict__, "dimension_results": dimensions})
        with self.assertRaises(DatasetReviewError):
            validate_dataset_reviews(
                EXPORT_ID, ARTIFACT_HASH, [bad, make_review("reviewer-b")],
                reviewer_verifier=lambda item: True,
            )

    def test_timezone_is_required(self):
        review = make_review("reviewer-a")
        bad = DatasetReview(**{**review.__dict__, "reviewed_at": "2026-12-07T08:00:00"})
        with self.assertRaises(DatasetReviewError):
            validate_dataset_reviews(
                EXPORT_ID, ARTIFACT_HASH, [bad, make_review("reviewer-b")],
                reviewer_verifier=lambda item: True,
            )


    def test_review_timestamp_is_bounded(self):
        review = make_review("reviewer-a")
        bad = DatasetReview(**{**review.__dict__, "reviewed_at": "2" * 65})
        with self.assertRaises(DatasetReviewError):
            validate_dataset_reviews(
                EXPORT_ID, ARTIFACT_HASH, [bad, make_review("reviewer-b")],
                reviewer_verifier=lambda item: True,
            )

    def test_digest_is_deterministic_for_review_order(self):
        first_review, second_review = make_review("reviewer-a"), make_review("reviewer-b")
        first = validate_dataset_reviews(
            EXPORT_ID, ARTIFACT_HASH, [first_review, second_review],
            reviewer_verifier=lambda item: True,
        )
        second = validate_dataset_reviews(
            EXPORT_ID, ARTIFACT_HASH, [second_review, first_review],
            reviewer_verifier=lambda item: True,
        )
        self.assertEqual(first["review_digest"], second["review_digest"])


if __name__ == "__main__":
    unittest.main()
