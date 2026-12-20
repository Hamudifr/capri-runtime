"""Host-authorized access to approved SFT training and validation partitions.

This module does not train a model. It creates a process-local capability only
after structural readiness, semantic review, model-license verification, and
an explicit host training-authorization callback all pass.
"""
from __future__ import annotations

import io
import hashlib
import json
import os
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

from .learning import LearningDataError, LearningStore

TrainingPartition = Literal["train", "validation"]
_AUTHORIZATION_SEAL = object()
_MAX_PARTITION_ROWS = 1_000_000


@dataclass(frozen=True, repr=False)
class TrainingAuthorization:
    """Process-local capability bound to one reviewed export and model policy."""

    export_id: str
    artifact_sha256: str
    model_artifact_sha256: str
    review_digest: str
    model_id: str
    license_id: str
    authorization_ref: str
    readiness_report: dict[str, object] = field(repr=False, compare=False)
    _seal: object = field(repr=False, compare=False)


def _bounded_identifier(value: object, label: str, limit: int = 256) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > limit
        or value != value.strip()
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/@+-]{0,255}", value)
    ):
        raise LearningDataError(f"{label} must be a bounded identifier")
    return value


def hash_local_model_directory(model_path: str | Path) -> str:
    """Hash a local model directory deterministically; reject symlinks and special files."""
    path = Path(model_path)
    if path.is_symlink() or not path.is_dir() or os.path.realpath(path) != os.path.abspath(path):
        raise LearningDataError("model_path must be an existing local directory without symlink ancestors")
    digest = hashlib.sha256()
    digest.update(b"capri-local-model-directory-v1\0")
    total_bytes = 0
    file_count = 0
    def walk_error(error: OSError) -> None:
        raise LearningDataError("local model directory could not be enumerated") from error

    for root, directories, filenames in os.walk(
        path, topdown=True, onerror=walk_error, followlinks=False,
    ):
        directories.sort()
        filenames.sort()
        root_path = Path(root)
        for directory in directories:
            candidate = root_path / directory
            if candidate.is_symlink() or not candidate.is_dir():
                raise LearningDataError("model directory must not contain symlink or non-directory entries")
        for filename in filenames:
            candidate = root_path / filename
            if candidate.is_symlink() or not candidate.is_file():
                raise LearningDataError("model directory must contain only regular files")
            relative = candidate.relative_to(path).as_posix().encode("utf-8")
            file_size = candidate.stat().st_size
            digest.update(len(relative).to_bytes(4, "big"))
            digest.update(relative)
            digest.update(file_size.to_bytes(8, "big"))
            try:
                descriptor = os.open(
                    candidate,
                    os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
                )
                with os.fdopen(descriptor, "rb") as stream:
                    bytes_read = 0
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        bytes_read += len(chunk)
                        total_bytes += len(chunk)
                        if total_bytes > 100 * 1024 * 1024 * 1024:
                            raise LearningDataError("local model directory exceeds the 100 GiB safety limit")
                        digest.update(chunk)
                after = candidate.stat(follow_symlinks=False)
                if bytes_read != file_size or after.st_size != file_size:
                    raise LearningDataError("model files changed while their digest was being computed")
            except OSError as exc:
                raise LearningDataError("local model files could not be read safely") from exc
            file_count += 1
            if file_count > 100_000:
                raise LearningDataError("local model directory contains too many files")
    if not file_count:
        raise LearningDataError("local model directory is empty")
    return digest.hexdigest()


def authorize_training(
    store: LearningStore,
    export_id: str,
    artifact_path: str | Path,
    *,
    model_path: str | Path,
    model_id: str,
    license_id: str,
    license_verifier: Callable[[str, str, str, str], bool],
    training_authorizer: Callable[[dict[str, object]], str],
    min_examples_per_split: int = 20,
    min_task_groups_per_split: int = 5,
) -> TrainingAuthorization:
    """Issue a local training capability only after every independent gate passes.

    The license verifier must check the actual model artifact and intended use.
    The host authorizer must enforce operator approval, compute/privacy policy,
    holdout policy, and any deployment-specific restrictions. Both callbacks
    must return the exact boolean True (license) or a bounded approval reference
    (host authorization). Callback errors fail closed.
    """
    if not isinstance(store, LearningStore):
        raise LearningDataError("a LearningStore instance is required")
    model_id = _bounded_identifier(model_id, "model_id")
    license_id = _bounded_identifier(license_id, "license_id")
    model_path = Path(model_path)
    model_artifact_sha256 = hash_local_model_directory(model_path)
    if not callable(license_verifier) or not callable(training_authorizer):
        raise LearningDataError("trusted license and training authorization callbacks are required")

    readiness = store.validate_training_readiness(
        export_id,
        artifact_path,
        min_examples_per_split=min_examples_per_split,
        min_task_groups_per_split=min_task_groups_per_split,
    )
    if readiness.get("ready") is not True:
        raise LearningDataError(
            f"training readiness gate rejected the export: {readiness.get('reason', 'not_ready')}"
        )
    verification = store.verify_export(export_id, artifact_path)
    if (
        verification.get("valid") is not True
        or verification.get("status") != "active"
        or verification.get("artifact_sha256") != readiness.get("artifact_sha256")
    ):
        raise LearningDataError("export is not active and verified at authorization time")

    review = store.get_dataset_review_status(export_id, artifact_path)
    if (
        review.get("approved") is not True
        or review.get("artifact_sha256") != verification.get("artifact_sha256")
    ):
        raise LearningDataError(
            f"semantic review gate rejected the export: {review.get('reason', 'not_approved')}"
        )

    try:
        licensed = license_verifier(model_id, license_id, str(model_path), model_artifact_sha256)
    except Exception as exc:
        raise LearningDataError("model license verification failed") from exc
    if licensed is not True:
        raise LearningDataError("model license or intended use was not approved")

    request: dict[str, object] = {
        "export_id": export_id,
        "artifact_sha256": verification["artifact_sha256"],
        "review_digest": review["review_digest"],
        "model_id": model_id,
        "license_id": license_id,
        "model_artifact_sha256": model_artifact_sha256,
        "readiness_report": dict(readiness),
    }
    try:
        authorization_ref = training_authorizer(dict(request))
    except Exception as exc:
        raise LearningDataError("host training authorization failed") from exc
    authorization_ref = _bounded_identifier(authorization_ref, "authorization_ref")

    # Recheck mutable external state after callbacks have run.
    final_verification = store.verify_export(export_id, artifact_path)
    final_review = store.get_dataset_review_status(export_id, artifact_path)
    if (
        final_verification.get("valid") is not True
        or final_verification.get("status") != "active"
        or final_verification.get("artifact_sha256") != verification["artifact_sha256"]
        or final_review.get("approved") is not True
        or final_review.get("review_digest") != review["review_digest"]
    ):
        raise LearningDataError("export or review changed during training authorization")

    return TrainingAuthorization(
        export_id=export_id,
        artifact_sha256=str(verification["artifact_sha256"]),
        review_digest=str(review["review_digest"]),
        model_id=model_id,
        model_artifact_sha256=model_artifact_sha256,
        license_id=license_id,
        authorization_ref=authorization_ref,
        readiness_report=dict(readiness),
        _seal=_AUTHORIZATION_SEAL,
    )


def _check_authorization(
    store: LearningStore,
    artifact_path: str | Path,
    authorization: TrainingAuthorization,
) -> None:
    if (
        type(authorization) is not TrainingAuthorization
        or authorization._seal is not _AUTHORIZATION_SEAL
    ):
        raise LearningDataError("a live TrainingAuthorization issued by this process is required")
    verification = store.verify_export(authorization.export_id, artifact_path)
    if (
        verification.get("valid") is not True
        or verification.get("status") != "active"
        or verification.get("artifact_sha256") != authorization.artifact_sha256
    ):
        raise LearningDataError("training authorization is stale or the export is no longer active")
    review = store.get_dataset_review_status(authorization.export_id, artifact_path)
    if (
        review.get("approved") is not True
        or review.get("artifact_sha256") != authorization.artifact_sha256
        or review.get("review_digest") != authorization.review_digest
    ):
        raise LearningDataError("training authorization is stale or semantic review is no longer approved")


def check_training_export_active(
    store: LearningStore,
    authorization: TrainingAuthorization,
) -> None:
    """Cheap per-step revocation check against the authoritative SQLite registry."""
    if (
        type(authorization) is not TrainingAuthorization
        or authorization._seal is not _AUTHORIZATION_SEAL
    ):
        raise LearningDataError("a live TrainingAuthorization issued by this process is required")
    record = store.get_export_status(authorization.export_id)
    if (
        record is None
        or record.get("status") != "active"
        or record.get("bundle_sha256") != authorization.artifact_sha256
    ):
        raise LearningDataError("consent or export state changed; training must stop")


def check_training_authorization(
    store: LearningStore,
    artifact_path: str | Path,
    authorization: TrainingAuthorization,
) -> None:
    """Revalidate export and reviewer state; raises if authorization is stale."""
    _check_authorization(store, artifact_path, authorization)


def load_authorized_partition(
    store: LearningStore,
    artifact_path: str | Path,
    authorization: TrainingAuthorization,
    *,
    partition: TrainingPartition,
    max_examples: int = _MAX_PARTITION_ROWS,
) -> list[dict[str, object]]:
    """Load only train or validation rows; test is deliberately not an API option.

    The whole artifact is reverified before and after reading. Test rows are
    never returned to the caller or passed to a trainer.
    """
    if partition not in ("train", "validation"):
        raise LearningDataError("only train and validation partitions are accessible")
    if (
        isinstance(max_examples, bool)
        or not isinstance(max_examples, int)
        or not 1 <= max_examples <= _MAX_PARTITION_ROWS
    ):
        raise LearningDataError("max_examples must be between 1 and 1,000,000")
    _check_authorization(store, artifact_path, authorization)

    path = Path(artifact_path)
    record = store.get_export_status(authorization.export_id)
    if record is None:
        raise LearningDataError("registered export disappeared")
    rows: list[dict[str, object]] = []
    try:
        if record["export_kind"] == "jsonl":
            with path.open("r", encoding="utf-8") as stream:
                rows = _collect_partition(stream, partition, max_examples)
        elif record["export_kind"] == "zip":
            with zipfile.ZipFile(path, "r") as archive:
                names = archive.namelist()
                if len(names) != 2 or set(names) != {"dataset.jsonl", "manifest.json"}:
                    raise LearningDataError("unexpected ZIP bundle members")
                with archive.open("dataset.jsonl", "r") as binary_stream:
                    with io.TextIOWrapper(binary_stream, encoding="utf-8") as stream:
                        rows = _collect_partition(stream, partition, max_examples)
        else:
            raise LearningDataError("unsupported training artifact type")
    except (OSError, UnicodeError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
        raise LearningDataError("training partition could not be read") from exc

    _check_authorization(store, artifact_path, authorization)
    if not rows:
        raise LearningDataError(f"authorized {partition} partition is empty")
    return rows


def _collect_partition(stream: object, partition: TrainingPartition, max_examples: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line_number, raw_line in enumerate(stream, start=1):  # type: ignore[union-attr]
        if not raw_line.strip():
            raise LearningDataError(f"blank JSONL row at line {line_number}")
        row = json.loads(raw_line)
        if type(row) is not dict:
            raise LearningDataError(f"invalid JSONL row at line {line_number}")
        if row.get("split") != partition:
            continue
        if len(rows) >= max_examples:
            raise LearningDataError("partition exceeds the configured example limit")
        rows.append(row)
    return rows
