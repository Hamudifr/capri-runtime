"""Review-gated access to repository-derived knowledge corpus partitions.

This path is intentionally separate from outcome-based LearningStore exports.
It reuses the shared semantic-review rubric, but binds reviews to the exact
repository-corpus artifact digest and never exposes the test partition.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Literal

from .adaptation import hash_local_model_directory
from .learning_review import DatasetReview, validate_dataset_reviews
from .repository_corpus import (
    RepositoryCorpusArtifact,
    RepositoryCorpusError,
    validate_repository_corpus_artifact,
)

RepositoryPartition = Literal["train", "validation"]
_AUTHORIZATION_SEAL = object()
_MAX_PARTITION_ROWS = 1_000_000


class RepositoryCorpusAuthorizationError(ValueError):
    """Raised when repository-corpus review or authorization is not valid."""


@dataclass(frozen=True, repr=False)
class RepositoryCorpusAuthorization:
    """Process-local capability bound to one reviewed corpus and local model."""

    corpus_id: str
    artifact_sha256: str
    review_digest: str
    model_id: str
    license_id: str
    model_artifact_sha256: str
    authorization_ref: str
    split_counts: dict[str, int] = field(repr=False, compare=False)
    task_group_counts: dict[str, int] = field(repr=False, compare=False)
    _seal: object = field(repr=False, compare=False)


def _identifier(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 256
        or value != value.strip()
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/@+-]{0,255}", value)
    ):
        raise RepositoryCorpusAuthorizationError(f"{label} must be a bounded identifier")
    return value


def _corpus_id(artifact_sha256: str) -> str:
    return "repo-corpus-" + artifact_sha256[:32]


def _corpus_counts(artifact: RepositoryCorpusArtifact) -> tuple[dict[str, int], dict[str, int]]:
    try:
        verified = validate_repository_corpus_artifact(artifact)
        rows = [json.loads(line) for line in artifact.examples_jsonl.splitlines()]
    except (RepositoryCorpusError, json.JSONDecodeError) as exc:
        raise RepositoryCorpusAuthorizationError("repository corpus artifact is invalid") from exc
    if verified["training_status"] != "candidate_unreviewed_not_authorized":
        raise RepositoryCorpusAuthorizationError("repository corpus is not in candidate state")
    splits = {"train": 0, "validation": 0, "test": 0}
    groups: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    for row in rows:
        split = row["split"]
        splits[split] += 1
        groups[split].add(row["task_id"])
    return splits, {name: len(values) for name, values in groups.items()}


def validate_repository_corpus_reviews(
    artifact: RepositoryCorpusArtifact,
    reviews: Iterable[DatasetReview],
    *,
    reviewer_verifier: Callable[[DatasetReview], bool],
) -> dict[str, object]:
    """Authenticate independent semantic reviews bound to this exact artifact.

    The host verifier must authenticate each attestation and enforce reviewer
    eligibility, independence, and conflict-of-interest policy. The host must
    persist the source attestations and manage their revocation lifecycle.
    """
    verified = validate_repository_corpus_artifact(artifact)
    corpus_id = _corpus_id(str(verified["artifact_sha256"]))
    try:
        report = validate_dataset_reviews(
            corpus_id,
            str(verified["artifact_sha256"]),
            reviews,
            reviewer_verifier=reviewer_verifier,
        )
    except ValueError as exc:
        raise RepositoryCorpusAuthorizationError("repository corpus semantic review failed") from exc
    return {**report, "corpus_id": corpus_id, "source_revision": verified["source_revision"]}


def authorize_repository_corpus_training(
    artifact: RepositoryCorpusArtifact,
    reviews: Iterable[DatasetReview],
    *,
    reviewer_verifier: Callable[[DatasetReview], bool],
    model_path: str | Path,
    model_id: str,
    license_id: str,
    license_verifier: Callable[[str, str, str, str], bool],
    training_authorizer: Callable[[dict[str, object]], str],
    min_examples_per_split: int = 20,
    min_task_groups_per_split: int = 5,
) -> RepositoryCorpusAuthorization:
    """Issue a train/validation capability only after all independent gates pass.

    The license verifier must assess the exact local model artifact and intended
    use. The host authorizer must enforce explicit operator approval, compute
    budget, privacy/usage-rights policy, holdout restrictions, and audit storage.
    """
    for value, label in (
        (min_examples_per_split, "min_examples_per_split"),
        (min_task_groups_per_split, "min_task_groups_per_split"),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise RepositoryCorpusAuthorizationError(f"{label} must be a positive integer")
    if not callable(reviewer_verifier) or not callable(license_verifier) or not callable(training_authorizer):
        raise RepositoryCorpusAuthorizationError("trusted reviewer, license, and host authorization callbacks are required")
    model_id = _identifier(model_id, "model_id")
    license_id = _identifier(license_id, "license_id")
    model_path = Path(model_path)
    try:
        verified = validate_repository_corpus_artifact(artifact)
        splits, groups = _corpus_counts(artifact)
    except RepositoryCorpusError as exc:
        raise RepositoryCorpusAuthorizationError("repository corpus artifact is invalid") from exc

    for split in ("train", "validation", "test"):
        if splits[split] < min_examples_per_split:
            raise RepositoryCorpusAuthorizationError(
                f"{split} partition has {splits[split]} examples; {min_examples_per_split} required"
            )
        if groups[split] < min_task_groups_per_split:
            raise RepositoryCorpusAuthorizationError(
                f"{split} partition has {groups[split]} task groups; {min_task_groups_per_split} required"
            )

    review = validate_repository_corpus_reviews(
        artifact, reviews, reviewer_verifier=reviewer_verifier,
    )
    if review.get("approved") is not True:
        raise RepositoryCorpusAuthorizationError("repository corpus reviews did not unanimously approve")
    try:
        model_hash = hash_local_model_directory(model_path)
    except Exception as exc:
        raise RepositoryCorpusAuthorizationError("local model artifact could not be safely hashed") from exc
    try:
        licensed = license_verifier(model_id, license_id, str(model_path), model_hash)
    except Exception as exc:
        raise RepositoryCorpusAuthorizationError("model license verification failed") from exc
    if licensed is not True:
        raise RepositoryCorpusAuthorizationError("model license or intended use was not approved")

    request: dict[str, object] = {
        "corpus_id": review["corpus_id"],
        "artifact_sha256": verified["artifact_sha256"],
        "source_revision": verified["source_revision"],
        "review_digest": review["review_digest"],
        "model_id": model_id,
        "license_id": license_id,
        "model_artifact_sha256": model_hash,
        "split_counts": dict(splits),
        "task_group_counts": dict(groups),
        "min_examples_per_split": min_examples_per_split,
        "min_task_groups_per_split": min_task_groups_per_split,
        "test_partition_policy": "frozen_holdout_never_available_to_training_or_validation",
    }
    try:
        authorization_ref = _identifier(training_authorizer(dict(request)), "authorization_ref")
    except Exception as exc:
        raise RepositoryCorpusAuthorizationError("host training authorization failed") from exc

    # Revalidate both immutable inputs after external callbacks have run.
    final = validate_repository_corpus_artifact(artifact)
    if final["artifact_sha256"] != verified["artifact_sha256"]:
        raise RepositoryCorpusAuthorizationError("repository corpus changed during authorization")
    try:
        final_model_hash = hash_local_model_directory(model_path)
    except Exception as exc:
        raise RepositoryCorpusAuthorizationError("local model artifact changed or became unreadable during authorization") from exc
    if final_model_hash != model_hash:
        raise RepositoryCorpusAuthorizationError("local model artifact changed during authorization")
    return RepositoryCorpusAuthorization(
        corpus_id=str(review["corpus_id"]),
        artifact_sha256=str(verified["artifact_sha256"]),
        review_digest=str(review["review_digest"]),
        model_id=model_id,
        license_id=license_id,
        model_artifact_sha256=model_hash,
        authorization_ref=authorization_ref,
        split_counts=dict(splits),
        task_group_counts=dict(groups),
        _seal=_AUTHORIZATION_SEAL,
    )



def _check_host_authorization(
    authorization: RepositoryCorpusAuthorization,
    partition: RepositoryPartition,
    authorization_checker: Callable[[str, dict[str, object]], bool],
) -> None:
    request = {
        "corpus_id": authorization.corpus_id,
        "artifact_sha256": authorization.artifact_sha256,
        "review_digest": authorization.review_digest,
        "model_id": authorization.model_id,
        "license_id": authorization.license_id,
        "model_artifact_sha256": authorization.model_artifact_sha256,
        "partition": partition,
    }
    try:
        active = authorization_checker(authorization.authorization_ref, request)
    except Exception as exc:
        raise RepositoryCorpusAuthorizationError("host authorization revalidation failed") from exc
    if active is not True:
        raise RepositoryCorpusAuthorizationError("host authorization or reviewer approval has been revoked")


def load_authorized_repository_partition(
    artifact: RepositoryCorpusArtifact,
    authorization: RepositoryCorpusAuthorization,
    *,
    partition: RepositoryPartition,
    authorization_checker: Callable[[str, dict[str, object]], bool],
    max_examples: int = _MAX_PARTITION_ROWS,
) -> list[dict[str, object]]:
    """Return only train or validation rows; test is not a supported option.

    The host callback must recheck the persisted authorization and review
    revocation state. It is checked before and after reading the partition.
    """
    if partition not in ("train", "validation"):
        raise RepositoryCorpusAuthorizationError("only train and validation partitions are accessible")
    if (
        type(authorization) is not RepositoryCorpusAuthorization
        or authorization._seal is not _AUTHORIZATION_SEAL
    ):
        raise RepositoryCorpusAuthorizationError("a live process-issued corpus authorization is required")
    if not callable(authorization_checker):
        raise RepositoryCorpusAuthorizationError("a trusted host authorization checker is required")
    if isinstance(max_examples, bool) or not isinstance(max_examples, int) or not 1 <= max_examples <= _MAX_PARTITION_ROWS:
        raise RepositoryCorpusAuthorizationError("max_examples must be between 1 and 1,000,000")
    try:
        verified = validate_repository_corpus_artifact(artifact)
    except RepositoryCorpusError as exc:
        raise RepositoryCorpusAuthorizationError("repository corpus artifact is invalid") from exc
    if (
        verified["artifact_sha256"] != authorization.artifact_sha256
        or _corpus_id(str(verified["artifact_sha256"])) != authorization.corpus_id
    ):
        raise RepositoryCorpusAuthorizationError("authorization is stale or bound to a different corpus")
    _check_host_authorization(authorization, partition, authorization_checker)
    rows: list[dict[str, object]] = []
    for line in artifact.examples_jsonl.splitlines():
        row = json.loads(line)
        if row["split"] == partition:
            if len(rows) >= max_examples:
                raise RepositoryCorpusAuthorizationError("partition exceeds the configured example limit")
            rows.append(row)
    if not rows:
        raise RepositoryCorpusAuthorizationError(f"authorized {partition} partition is empty")
    _check_host_authorization(authorization, partition, authorization_checker)
    return rows
