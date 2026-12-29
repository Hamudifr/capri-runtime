"""Fail-closed semantic review contract for curated learning exports.

This module validates host-authenticated human review attestations. It does not
store reviews, inspect raw dataset semantics, authorize training, or train models.
The host must supply a trusted verifier and persist the returned audit record.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Iterable, Literal

from .validation import contains_surrogate

ReviewDecision = Literal["approve", "reject"]
REVIEW_RUBRIC_VERSION = "capri.dataset-review.v1"
MIN_INDEPENDENT_REVIEWERS = 2
MAX_DATASET_REVIEWERS = 8
MAX_REVIEW_ID_CHARS = 128
MAX_REVIEWER_ID_CHARS = 128
MAX_REVIEW_REFERENCE_CHARS = 512
REQUIRED_REVIEW_DIMENSIONS = frozenset({
    "factual_correctness",
    "evidence_support",
    "consent_and_provenance",
    "privacy_and_sensitivity",
    "licensing_and_usage_rights",
    "duplication_and_contamination",
    "coverage_and_representativeness",
    "label_reliability",
})


class DatasetReviewError(ValueError):
    """Raised when a dataset review attestation is malformed or unauthenticated."""


@dataclass(frozen=True)
class DatasetReview:
    """One reviewer attestation bound to an exact registered export artifact.

    reviewer_id must be a stable pseudonymous host identity, not a person's name
    or email. attestation_ref and evidence_refs are opaque host-side references;
    raw reviewer notes and dataset contents do not belong in this record.
    """

    review_id: str
    export_id: str
    artifact_sha256: str
    reviewer_id: str
    rubric_version: str
    reviewed_at: str
    decision: ReviewDecision
    dimension_results: dict[str, str]
    attestation_ref: str
    evidence_refs: tuple[str, ...]


def _bounded_text(value: object, limit: int, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > limit
        or value != value.strip()
        or contains_surrogate(value)
    ):
        raise DatasetReviewError(f"{label} must be bounded, non-empty valid text")
    return value


def _validate_review(review: DatasetReview, export_id: str, artifact_sha256: str) -> None:
    if type(review) is not DatasetReview:
        raise DatasetReviewError("every review must be a DatasetReview record")
    _bounded_text(review.review_id, MAX_REVIEW_ID_CHARS, "review_id")
    _bounded_text(review.export_id, 128, "export_id")
    _bounded_text(review.reviewer_id, MAX_REVIEWER_ID_CHARS, "reviewer_id")
    _bounded_text(review.attestation_ref, MAX_REVIEW_REFERENCE_CHARS, "attestation_ref")
    _bounded_text(review.reviewed_at, 64, "reviewed_at")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", review.review_id):
        raise DatasetReviewError("review_id must be a bounded identifier")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", review.reviewer_id):
        raise DatasetReviewError("reviewer_id must be a pseudonymous bounded identifier")
    if review.export_id != export_id:
        raise DatasetReviewError("review is bound to a different export")
    if review.artifact_sha256 != artifact_sha256:
        raise DatasetReviewError("review is bound to a different artifact hash")
    if not isinstance(review.artifact_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", review.artifact_sha256):
        raise DatasetReviewError("artifact_sha256 must be a lowercase SHA-256 digest")
    if review.rubric_version != REVIEW_RUBRIC_VERSION:
        raise DatasetReviewError("unsupported dataset review rubric version")
    if review.decision not in ("approve", "reject"):
        raise DatasetReviewError("review decision must be approve or reject")
    try:
        reviewed_at = datetime.fromisoformat(review.reviewed_at.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError):
        raise DatasetReviewError("reviewed_at must be an ISO timestamp") from None
    if reviewed_at.tzinfo is None or reviewed_at.utcoffset() is None:
        raise DatasetReviewError("reviewed_at must include a timezone")
    if type(review.dimension_results) is not dict or set(review.dimension_results) != REQUIRED_REVIEW_DIMENSIONS:
        raise DatasetReviewError("review must score every required dimension exactly once")
    if any(value not in ("pass", "fail") for value in review.dimension_results.values()):
        raise DatasetReviewError("each review dimension must be pass or fail")
    has_failure = any(value == "fail" for value in review.dimension_results.values())
    if review.decision == "approve" and has_failure:
        raise DatasetReviewError("a review with a failed dimension cannot approve the dataset")
    if review.decision == "reject" and not has_failure:
        raise DatasetReviewError("a rejected review must identify at least one failed dimension")
    if type(review.evidence_refs) is not tuple or not review.evidence_refs:
        raise DatasetReviewError("evidence_refs must be a non-empty tuple of host references")
    if len(review.evidence_refs) > 32:
        raise DatasetReviewError("evidence_refs exceeds 32 entries")
    for reference in review.evidence_refs:
        _bounded_text(reference, MAX_REVIEW_REFERENCE_CHARS, "evidence reference")


def validate_dataset_review_record(review: DatasetReview) -> DatasetReview:
    """Validate one review's immutable schema and export/hash binding."""
    if type(review) is not DatasetReview:
        raise DatasetReviewError("a DatasetReview record is required")
    _validate_review(review, review.export_id, review.artifact_sha256)
    return review


def validate_dataset_reviews(
    export_id: str,
    artifact_sha256: str,
    reviews: Iterable[DatasetReview],
    *,
    reviewer_verifier: Callable[[DatasetReview], bool],
) -> dict[str, object]:
    """Validate two independent authenticated approvals for one exact artifact.

    The verifier is a trusted host callback. It must authenticate the attestation,
    confirm reviewer eligibility, and enforce independence/conflict-of-interest
    policy. This function deliberately does not pretend a reviewer_id string is
    proof of identity. The caller remains responsible for persistence, registry
    binding, revocation dependencies, and a separate training authorization gate.
    """
    _bounded_text(export_id, 128, "export_id")
    if not isinstance(artifact_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", artifact_sha256):
        raise DatasetReviewError("artifact_sha256 must be a lowercase SHA-256 digest")
    if not callable(reviewer_verifier):
        raise DatasetReviewError("a trusted reviewer_verifier callback is required")
    if isinstance(reviews, (str, bytes, bytearray)):
        raise DatasetReviewError("reviews must be an iterable of review records")
    try:
        iterator = iter(reviews)
    except TypeError:
        raise DatasetReviewError("reviews must be iterable") from None

    validated: list[DatasetReview] = []
    review_ids: set[str] = set()
    reviewer_ids: set[str] = set()
    try:
        for review in iterator:
            if len(validated) >= MAX_DATASET_REVIEWERS:
                raise DatasetReviewError(f"reviews exceeds {MAX_DATASET_REVIEWERS} entries")
            _validate_review(review, export_id, artifact_sha256)
            if review.review_id in review_ids:
                raise DatasetReviewError("duplicate review_id")
            if review.reviewer_id in reviewer_ids:
                raise DatasetReviewError("dataset reviews must come from distinct reviewers")
            try:
                authenticated = reviewer_verifier(review)
            except Exception as exc:
                raise DatasetReviewError("reviewer attestation verification failed") from exc
            if authenticated is not True:
                raise DatasetReviewError("reviewer attestation is not authenticated and authorized")
            review_ids.add(review.review_id)
            reviewer_ids.add(review.reviewer_id)
            validated.append(review)
    except DatasetReviewError:
        raise
    except Exception:
        raise DatasetReviewError("reviews could not be read") from None

    if len(validated) < MIN_INDEPENDENT_REVIEWERS:
        raise DatasetReviewError(
            f"at least {MIN_INDEPENDENT_REVIEWERS} independent reviewer approvals are required"
        )

    approved = all(
        review.decision == "approve"
        and all(value == "pass" for value in review.dimension_results.values())
        for review in validated
    )
    canonical = [
        {
            "review_id": review.review_id,
            "reviewer_id": review.reviewer_id,
            "reviewed_at": review.reviewed_at,
            "decision": review.decision,
            "dimension_results": {
                key: review.dimension_results[key]
                for key in sorted(REQUIRED_REVIEW_DIMENSIONS)
            },
            "attestation_ref": review.attestation_ref,
            "evidence_refs": list(review.evidence_refs),
        }
        for review in sorted(validated, key=lambda item: item.review_id)
    ]
    digest_payload = json.dumps(
        {
            "rubric_version": REVIEW_RUBRIC_VERSION,
            "export_id": export_id,
            "artifact_sha256": artifact_sha256,
            "reviews": canonical,
        },
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "approved": approved,
        "export_id": export_id,
        "artifact_sha256": artifact_sha256,
        "rubric_version": REVIEW_RUBRIC_VERSION,
        "review_count": len(validated),
        "reviewer_count": len(reviewer_ids),
        "review_digest": hashlib.sha256(digest_payload).hexdigest(),
        "failed_dimensions": sorted({
            dimension
            for review in validated
            for dimension, result in review.dimension_results.items()
            if result == "fail"
        }),
    }
