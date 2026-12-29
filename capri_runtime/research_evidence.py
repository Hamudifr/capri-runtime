"""Immutable, local-first evidence records for Capri research workflows.

Retrieved material is untrusted data. This store does not grant tool authority,
policy permissions, or execution capabilities. It is separate from execution evidence.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from functools import wraps
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4


class ResearchEvidenceError(ValueError):
    """Invalid research evidence input or persistence operation."""


def _serialized(method):
    """Serialize store operations per instance.

    Shared-cache in-memory SQLite takes table locks that bypass
    busy_timeout (SQLITE_LOCKED), so concurrent writers on one store
    otherwise fail with raw OperationalError. A per-store lock makes
    the documented :memory: mode safe for threaded hosts; file-backed
    stores keep cross-process busy_timeout behavior.
    """
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


RELATIONS = frozenset({"supports", "contradicts", "qualifies"})
STATUSES = frozenset({"open", "answered", "disputed", "partly_answered", "blocked"})
CONFIDENCE = frozenset({"established", "strongly_supported", "plausible", "disputed", "weak", "unsupported", "unresolved"})
SOURCE_TYPES = frozenset({"primary", "secondary", "tertiary", "commentary", "dataset", "other"})
INDEPENDENCE = frozenset({"independent", "dependent", "unclear"})
PROXIMITY = frozenset({"direct", "near_contemporary", "later", "unknown"})
QUALITY = frozenset({"high", "moderate", "low", "unknown"})


def _text(value: object, field: str, limit: int = 512, *, empty: bool = False) -> str:
    if type(value) is not str or len(value) > limit or (not empty and not value.strip()):
        raise ResearchEvidenceError(f"{field} must be a string within {limit} characters")
    if value != value.strip() or any(0xD800 <= ord(c) <= 0xDFFF for c in value):
        raise ResearchEvidenceError(f"{field} is not canonical text")
    return value


def _timestamp(value: datetime | str | None, field: str) -> str:
    if value is None:
        value = datetime.now(timezone.utc)
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            raise ResearchEvidenceError(f"{field} must be ISO-8601") from None
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ResearchEvidenceError(f"{field} must include a timezone")
    return value.astimezone(timezone.utc).isoformat()


def _json(value: Any) -> str:
    try:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        encoded.encode("utf-8", errors="strict")
        return encoded
    except (TypeError, ValueError, UnicodeError):
        raise ResearchEvidenceError("value must be finite UTF-8 JSON data") from None


def _url(value: object) -> str:
    value = _text(value, "source_url", 4096)
    try:
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError
        _ = parsed.port
    except ValueError:
        raise ResearchEvidenceError("source_url must be an absolute HTTP(S) URL without embedded credentials") from None
    return value


@dataclass(frozen=True, slots=True)
class SourceSnapshot:
    source_id: str
    canonical_url: str
    retrieved_at: str
    content_sha256: str
    content: str
    source_type: str
    title: str
    publisher: str
    published_at: str | None
    metadata_json: str


@dataclass(frozen=True, slots=True)
class SourceRevision:
    revision: int
    snapshot: SourceSnapshot


@dataclass(frozen=True, slots=True)
class ClaimRecord:
    claim_id: str
    wording: str
    status: str
    confidence: str
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class SourceAssessment:
    assessment_id: str
    source_id: str
    independence: str
    proximity: str
    quality: str
    limitations: str
    rationale: str
    assessment_sha256: str
    assessed_at: str


@dataclass(frozen=True, slots=True)
class EvidenceLink:
    link_id: str
    claim_id: str
    source_id: str
    relation: str
    excerpt: str
    locator: str
    rationale: str
    evidence_sha256: str
    created_at: str


@dataclass(frozen=True, slots=True)
class ResearchCheckpoint:
    run_id: str
    checkpoint_key: str
    payload_json: str
    payload_sha256: str
    updated_at: str


class SQLiteResearchEvidenceStore:
    """Append-only source/evidence archive with versioned claims and checkpoints.

    Source snapshots, assessments, claim events, and evidence links are immutable.
    All reads, deduplicated source hits, and checkpoint replays verify
    stored content digests before returning stored data. Checkpoint keys are
    idempotent and reject a replay whose payload differs. Operations are
    serialized per store instance, so shared in-memory use is thread-safe.
    """

    def __init__(self, path: str = ":memory:") -> None:
        if type(path) is not str or not path:
            raise ResearchEvidenceError("database path is required")
        self._uri = path == ":memory:"
        self._db = f"file:capri-research-{uuid4().hex}?mode=memory&cache=shared" if self._uri else path
        self._lock = threading.RLock()
        self._keeper = sqlite3.connect(self._db, uri=self._uri) if self._uri else None
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS research_sources (
                    source_id TEXT PRIMARY KEY, canonical_url TEXT NOT NULL, retrieved_at TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL, content TEXT NOT NULL, source_type TEXT NOT NULL,
                    title TEXT NOT NULL, publisher TEXT NOT NULL, published_at TEXT, metadata_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS research_source_revisions (
                    canonical_url TEXT NOT NULL, content_sha256 TEXT NOT NULL,
                    source_id TEXT NOT NULL UNIQUE REFERENCES research_sources(source_id),
                    revision INTEGER NOT NULL CHECK(revision > 0),
                    PRIMARY KEY(canonical_url, content_sha256),
                    UNIQUE(canonical_url, revision)
                );
                CREATE TABLE IF NOT EXISTS research_claims (
                    claim_id TEXT PRIMARY KEY, wording TEXT NOT NULL, status TEXT NOT NULL,
                    confidence TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS research_claim_events (
                    event_id TEXT PRIMARY KEY, claim_id TEXT NOT NULL REFERENCES research_claims(claim_id),
                    status TEXT NOT NULL, confidence TEXT NOT NULL, rationale TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS research_source_assessments (
                    assessment_id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES research_sources(source_id),
                    independence TEXT NOT NULL, proximity TEXT NOT NULL, quality TEXT NOT NULL,
                    limitations TEXT NOT NULL, rationale TEXT NOT NULL, assessment_sha256 TEXT NOT NULL,
                    assessed_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS research_evidence_links (
                    link_id TEXT PRIMARY KEY, claim_id TEXT NOT NULL REFERENCES research_claims(claim_id),
                    source_id TEXT NOT NULL REFERENCES research_sources(source_id), relation TEXT NOT NULL,
                    excerpt TEXT NOT NULL, locator TEXT NOT NULL, rationale TEXT NOT NULL,
                    evidence_sha256 TEXT NOT NULL, created_at TEXT NOT NULL,
                    UNIQUE(claim_id, source_id, relation, locator, excerpt)
                );
                CREATE TABLE IF NOT EXISTS research_checkpoints (
                    run_id TEXT NOT NULL, checkpoint_key TEXT NOT NULL, payload_json TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL, updated_at TEXT NOT NULL,
                    PRIMARY KEY(run_id, checkpoint_key)
                );
                CREATE TRIGGER IF NOT EXISTS research_sources_immutable_update BEFORE UPDATE ON research_sources
                    BEGIN SELECT RAISE(ABORT, 'source snapshots are immutable'); END;
                CREATE TRIGGER IF NOT EXISTS research_sources_immutable_delete BEFORE DELETE ON research_sources
                    BEGIN SELECT RAISE(ABORT, 'source snapshots are immutable'); END;
                CREATE TRIGGER IF NOT EXISTS research_assessments_immutable_update BEFORE UPDATE ON research_source_assessments
                    BEGIN SELECT RAISE(ABORT, 'source assessments are append-only'); END;
                CREATE TRIGGER IF NOT EXISTS research_assessments_immutable_delete BEFORE DELETE ON research_source_assessments
                    BEGIN SELECT RAISE(ABORT, 'source assessments are append-only'); END;
                CREATE TRIGGER IF NOT EXISTS research_claim_events_immutable_update BEFORE UPDATE ON research_claim_events
                    BEGIN SELECT RAISE(ABORT, 'claim events are append-only'); END;
                CREATE TRIGGER IF NOT EXISTS research_claim_events_immutable_delete BEFORE DELETE ON research_claim_events
                    BEGIN SELECT RAISE(ABORT, 'claim events are append-only'); END;
                CREATE TRIGGER IF NOT EXISTS research_links_immutable_update BEFORE UPDATE ON research_evidence_links
                    BEGIN SELECT RAISE(ABORT, 'evidence links are immutable'); END;
                CREATE TRIGGER IF NOT EXISTS research_links_immutable_delete BEFORE DELETE ON research_evidence_links
                    BEGIN SELECT RAISE(ABORT, 'evidence links are immutable'); END;
                CREATE TRIGGER IF NOT EXISTS research_checkpoints_immutable_update BEFORE UPDATE ON research_checkpoints
                    BEGIN SELECT RAISE(ABORT, 'checkpoints are immutable'); END;
                CREATE TRIGGER IF NOT EXISTS research_checkpoints_immutable_delete BEFORE DELETE ON research_checkpoints
                    BEGIN SELECT RAISE(ABORT, 'checkpoints are immutable'); END;
            """)
            # Backfill revision identities for databases created before revision tracking.
            existing_sources = db.execute(
                "SELECT source_id, canonical_url, content_sha256 FROM research_sources ORDER BY retrieved_at, source_id"
            ).fetchall()
            for item in existing_sources:
                known = db.execute(
                    "SELECT 1 FROM research_source_revisions WHERE canonical_url=? AND content_sha256=?",
                    (item["canonical_url"], item["content_sha256"]),
                ).fetchone()
                if known:
                    continue
                revision = db.execute(
                    "SELECT COALESCE(MAX(revision), 0) + 1 FROM research_source_revisions WHERE canonical_url=?",
                    (item["canonical_url"],),
                ).fetchone()[0]
                db.execute(
                    "INSERT INTO research_source_revisions VALUES(?,?,?,?)",
                    (item["canonical_url"], item["content_sha256"], item["source_id"], revision),
                )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self._db, timeout=10, uri=self._uri)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def _prepare_source(self, *, canonical_url: str, content: str, source_type: str = "other",
                        title: str = "", publisher: str = "", published_at: str | None = None,
                        retrieved_at: datetime | str | None = None,
                        metadata: dict[str, Any] | None = None) -> SourceSnapshot:
        url = _url(canonical_url)
        if type(content) is not str or len(content) > 100_000 or any(0xD800 <= ord(c) <= 0xDFFF for c in content):
            raise ResearchEvidenceError("content must be valid Unicode text within 100,000 characters")
        if len(content.encode("utf-8")) > 2_000_000:
            raise ResearchEvidenceError("source snapshot exceeds 2 MB")
        if type(source_type) is not str or source_type not in SOURCE_TYPES:
            raise ResearchEvidenceError("unsupported source_type")
        if metadata is not None and type(metadata) is not dict:
            raise ResearchEvidenceError("metadata must be a JSON object")
        title, publisher = _text(title, "title", 512, empty=True), _text(publisher, "publisher", 512, empty=True)
        metadata_json = _json(metadata or {})
        if len(metadata_json.encode("utf-8")) > 16_384:
            raise ResearchEvidenceError("source metadata exceeds 16 KB")
        retrieved = _timestamp(retrieved_at, "retrieved_at")
        published = _timestamp(published_at, "published_at") if published_at is not None else None
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        return SourceSnapshot(uuid4().hex, url, retrieved, digest, content, source_type,
                              title, publisher, published, metadata_json)

    @staticmethod
    def _insert_source(db: sqlite3.Connection, record: SourceSnapshot) -> None:
        db.execute("INSERT INTO research_sources VALUES(?,?,?,?,?,?,?,?,?,?)", (
            record.source_id, record.canonical_url, record.retrieved_at, record.content_sha256,
            record.content, record.source_type, record.title, record.publisher, record.published_at,
            record.metadata_json,
        ))

    @_serialized
    def add_source(self, *, canonical_url: str, content: str, source_type: str = "other",
                   title: str = "", publisher: str = "", published_at: str | None = None,
                   retrieved_at: datetime | str | None = None,
                   metadata: dict[str, Any] | None = None) -> SourceSnapshot:
        return self.add_sources(({
            "canonical_url": canonical_url,
            "content": content,
            "source_type": source_type,
            "title": title,
            "publisher": publisher,
            "published_at": published_at,
            "retrieved_at": retrieved_at,
            "metadata": metadata,
        },))[0]

    @_serialized
    def add_sources(self, sources: tuple[dict[str, Any], ...]) -> tuple[SourceSnapshot, ...]:
        """Validate and atomically capture a bounded batch, deduplicating exact revisions."""
        if type(sources) is not tuple or not 1 <= len(sources) <= 10:
            raise ResearchEvidenceError("sources must be a tuple containing 1 to 10 records")
        allowed = {"canonical_url", "content", "source_type", "title", "publisher",
                   "published_at", "retrieved_at", "metadata"}
        records = []
        for source in sources:
            if type(source) is not dict or set(source) - allowed or not {"canonical_url", "content"} <= set(source):
                raise ResearchEvidenceError("source batch contains an invalid source mapping")
            records.append(self._prepare_source(**source))
        output: list[SourceSnapshot] = []
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for item in records:
                existing = db.execute(
                    """SELECT s.* FROM research_source_revisions r
                       JOIN research_sources s ON s.source_id=r.source_id
                       WHERE r.canonical_url=? AND r.content_sha256=?""",
                    (item.canonical_url, item.content_sha256),
                ).fetchone()
                if existing is not None:
                    stored = SourceSnapshot(**dict(existing))
                    if hashlib.sha256(stored.content.encode("utf-8")).hexdigest() != stored.content_sha256:
                        raise ResearchEvidenceError("source snapshot digest verification failed")
                    output.append(stored)
                    continue
                revision = db.execute(
                    "SELECT COALESCE(MAX(revision), 0) + 1 FROM research_source_revisions WHERE canonical_url=?",
                    (item.canonical_url,),
                ).fetchone()[0]
                self._insert_source(db, item)
                db.execute(
                    "INSERT INTO research_source_revisions VALUES(?,?,?,?)",
                    (item.canonical_url, item.content_sha256, item.source_id, revision),
                )
                output.append(item)
        return tuple(output)

    @_serialized
    def list_source_revisions(self, canonical_url: str) -> tuple[SourceRevision, ...]:
        url = _url(canonical_url)
        with self._connect() as db:
            rows = db.execute(
                """SELECT r.revision, s.* FROM research_source_revisions r
                   JOIN research_sources s ON s.source_id=r.source_id
                   WHERE r.canonical_url=? ORDER BY r.revision""",
                (url,),
            ).fetchall()
        output = []
        for row in rows:
            item = dict(row)
            revision = item.pop("revision")
            snapshot = SourceSnapshot(**item)
            if hashlib.sha256(snapshot.content.encode("utf-8")).hexdigest() != snapshot.content_sha256:
                raise ResearchEvidenceError("source snapshot digest verification failed")
            output.append(SourceRevision(revision, snapshot))
        return tuple(output)

    @_serialized
    def get_source(self, source_id: str) -> SourceSnapshot | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM research_sources WHERE source_id=?", (_text(source_id, "source_id", 64),)).fetchone()
        if row is None:
            return None
        record = SourceSnapshot(**dict(row))
        if hashlib.sha256(record.content.encode("utf-8")).hexdigest() != record.content_sha256:
            raise ResearchEvidenceError("source snapshot digest verification failed")
        return record

    @_serialized
    def add_claim(self, wording: str, *, status: str = "open", confidence: str = "unresolved",
                  rationale: str = "", created_at: datetime | str | None = None) -> ClaimRecord:
        wording, rationale = _text(wording, "claim wording", 4096), _text(rationale, "rationale", 4096, empty=True)
        if type(status) is not str or status not in STATUSES or type(confidence) is not str or confidence not in CONFIDENCE:
            raise ResearchEvidenceError("unsupported claim status or confidence")
        now, claim_id = _timestamp(created_at, "created_at"), uuid4().hex
        with self._connect() as db:
            db.execute("INSERT INTO research_claims VALUES(?,?,?,?,?,?)", (claim_id, wording, status, confidence, now, now))
            db.execute("INSERT INTO research_claim_events VALUES(?,?,?,?,?,?)", (uuid4().hex, claim_id, status, confidence, rationale, now))
        return ClaimRecord(claim_id, wording, status, confidence, now, now)

    @_serialized
    def update_claim_assessment(self, claim_id: str, *, status: str, confidence: str,
                                rationale: str, updated_at: datetime | str | None = None) -> ClaimRecord:
        claim_id, rationale = _text(claim_id, "claim_id", 64), _text(rationale, "rationale", 4096)
        if type(status) is not str or status not in STATUSES or type(confidence) is not str or confidence not in CONFIDENCE:
            raise ResearchEvidenceError("unsupported claim status or confidence")
        now = _timestamp(updated_at, "updated_at")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT wording,created_at FROM research_claims WHERE claim_id=?", (claim_id,)).fetchone()
            if row is None:
                raise ResearchEvidenceError("claim does not exist")
            db.execute("UPDATE research_claims SET status=?,confidence=?,updated_at=? WHERE claim_id=?", (status, confidence, now, claim_id))
            db.execute("INSERT INTO research_claim_events VALUES(?,?,?,?,?,?)", (uuid4().hex, claim_id, status, confidence, rationale, now))
        return ClaimRecord(claim_id, row["wording"], status, confidence, row["created_at"], now)

    @_serialized
    def assess_source(self, source_id: str, *, independence: str, proximity: str, quality: str,
                      limitations: str = "", rationale: str,
                      assessed_at: datetime | str | None = None) -> SourceAssessment:
        source_id = _text(source_id, "source_id", 64)
        if (type(independence) is not str or independence not in INDEPENDENCE or
            type(proximity) is not str or proximity not in PROXIMITY or
            type(quality) is not str or quality not in QUALITY):
            raise ResearchEvidenceError("unsupported source assessment classification")
        limitations = _text(limitations, "limitations", 4096, empty=True)
        rationale, assessed = _text(rationale, "rationale", 4096), _timestamp(assessed_at, "assessed_at")
        body = {"source_id": source_id, "independence": independence, "proximity": proximity,
                "quality": quality, "limitations": limitations, "rationale": rationale, "assessed_at": assessed}
        digest = hashlib.sha256(_json(body).encode("utf-8")).hexdigest()
        record = SourceAssessment(uuid4().hex, source_id, independence, proximity, quality,
                                  limitations, rationale, digest, assessed)
        with self._connect() as db:
            try:
                db.execute("INSERT INTO research_source_assessments VALUES(?,?,?,?,?,?,?,?,?)", (
                    record.assessment_id, record.source_id, record.independence, record.proximity,
                    record.quality, record.limitations, record.rationale, record.assessment_sha256, record.assessed_at))
            except sqlite3.IntegrityError as exc:
                raise ResearchEvidenceError("source does not exist") from exc
        return record

    @_serialized
    def list_source_assessments(self, source_id: str) -> tuple[SourceAssessment, ...]:
        source_id = _text(source_id, "source_id", 64)
        with self._connect() as db:
            rows = db.execute("SELECT * FROM research_source_assessments WHERE source_id=? ORDER BY assessed_at,assessment_id", (source_id,)).fetchall()
        output = []
        for row in rows:
            item = dict(row)
            body = {k: item[k] for k in ("source_id", "independence", "proximity", "quality", "limitations", "rationale", "assessed_at")}
            if hashlib.sha256(_json(body).encode("utf-8")).hexdigest() != item["assessment_sha256"]:
                raise ResearchEvidenceError("source assessment digest verification failed")
            output.append(SourceAssessment(**item))
        return tuple(output)

    @_serialized
    def link_evidence(self, claim_id: str, source_id: str, *, relation: str, excerpt: str,
                      locator: str = "", rationale: str,
                      created_at: datetime | str | None = None) -> EvidenceLink:
        claim_id, source_id = _text(claim_id, "claim_id", 64), _text(source_id, "source_id", 64)
        if type(relation) is not str or relation not in RELATIONS:
            raise ResearchEvidenceError("relation must be supports, contradicts, or qualifies")
        excerpt, locator = _text(excerpt, "excerpt", 8192), _text(locator, "locator", 1024, empty=True)
        rationale, now = _text(rationale, "rationale", 4096), _timestamp(created_at, "created_at")
        body = {"claim_id": claim_id, "source_id": source_id, "relation": relation,
                "excerpt": excerpt, "locator": locator, "rationale": rationale, "created_at": now}
        digest = hashlib.sha256(_json(body).encode("utf-8")).hexdigest()
        record = EvidenceLink(uuid4().hex, claim_id, source_id, relation, excerpt, locator, rationale, digest, now)
        with self._connect() as db:
            source = db.execute("SELECT content, content_sha256 FROM research_sources WHERE source_id=?", (source_id,)).fetchone()
            if source is not None and hashlib.sha256(source["content"].encode("utf-8")).hexdigest() != source["content_sha256"]:
                raise ResearchEvidenceError("source snapshot digest verification failed")
            if source is None or excerpt not in source["content"]:
                raise ResearchEvidenceError("excerpt must occur exactly in the captured source snapshot")
            try:
                db.execute("INSERT INTO research_evidence_links VALUES(?,?,?,?,?,?,?,?,?)", (
                    record.link_id, record.claim_id, record.source_id, record.relation, record.excerpt,
                    record.locator, record.rationale, record.evidence_sha256, record.created_at))
            except sqlite3.IntegrityError as exc:
                raise ResearchEvidenceError("claim missing or duplicate evidence link") from exc
        return record

    @_serialized
    def list_evidence(self, claim_id: str) -> tuple[EvidenceLink, ...]:
        claim_id = _text(claim_id, "claim_id", 64)
        with self._connect() as db:
            rows = db.execute("SELECT * FROM research_evidence_links WHERE claim_id=? ORDER BY created_at,link_id", (claim_id,)).fetchall()
        output = []
        for row in rows:
            item = dict(row)
            body = {k: item[k] for k in ("claim_id", "source_id", "relation", "excerpt", "locator", "rationale", "created_at")}
            if hashlib.sha256(_json(body).encode("utf-8")).hexdigest() != item["evidence_sha256"]:
                raise ResearchEvidenceError("evidence link digest verification failed")
            output.append(EvidenceLink(**item))
        return tuple(output)

    @_serialized
    def save_checkpoint(self, run_id: str, checkpoint_key: str, payload: dict[str, Any],
                        *, updated_at: datetime | str | None = None) -> ResearchCheckpoint:
        run_id, key = _text(run_id, "run_id", 128), _text(checkpoint_key, "checkpoint_key", 128)
        if type(payload) is not dict:
            raise ResearchEvidenceError("checkpoint payload must be a JSON object")
        encoded = _json(payload)
        if len(encoded.encode("utf-8")) > 65_536:
            raise ResearchEvidenceError("checkpoint exceeds 64 KB")
        digest, now = hashlib.sha256(encoded.encode("utf-8")).hexdigest(), _timestamp(updated_at, "updated_at")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM research_checkpoints WHERE run_id=? AND checkpoint_key=?", (run_id, key)).fetchone()
            if row:
                if hashlib.sha256(row["payload_json"].encode("utf-8")).hexdigest() != row["payload_sha256"]:
                    raise ResearchEvidenceError("checkpoint digest verification failed")
                if row["payload_sha256"] != digest:
                    raise ResearchEvidenceError("checkpoint key already exists with different payload")
                return ResearchCheckpoint(run_id, key, row["payload_json"], row["payload_sha256"], row["updated_at"])
            db.execute("INSERT INTO research_checkpoints VALUES(?,?,?,?,?)", (run_id, key, encoded, digest, now))
        return ResearchCheckpoint(run_id, key, encoded, digest, now)

    @_serialized
    def get_checkpoint(self, run_id: str, checkpoint_key: str) -> ResearchCheckpoint | None:
        run_id, key = _text(run_id, "run_id", 128), _text(checkpoint_key, "checkpoint_key", 128)
        with self._connect() as db:
            row = db.execute("SELECT * FROM research_checkpoints WHERE run_id=? AND checkpoint_key=?", (run_id, key)).fetchone()
        if row is None:
            return None
        if hashlib.sha256(row["payload_json"].encode("utf-8")).hexdigest() != row["payload_sha256"]:
            raise ResearchEvidenceError("checkpoint digest verification failed")
        return ResearchCheckpoint(run_id, key, row["payload_json"], row["payload_sha256"], row["updated_at"])
