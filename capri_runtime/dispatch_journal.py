"""Authenticated, append-only SQLite journal for worker dispatch receipts."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

from .dispatch import (
    DispatchPlan,
    DispatchReceipt,
    DispatchState,
    advance_receipt,
    dispatch_plan_digest,
    validate_dispatch_plan,
)
from .tasks import SQLiteTaskStore
from .worker_protocol import PROTOCOL_VERSION

_ZERO_HASH = "0" * 64
_SCHEMA = "capri.worker-dispatch.v1"
_KEY_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_HEX_64 = re.compile(r"^[0-9a-f]{64}$")
_EVENT_ID = re.compile(r"^[0-9a-f]{32}$")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_CAPABILITY = re.compile(r"^[a-z][a-z0-9_.:-]{0,127}$")
_ERROR_CODE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")

_HEAD_COLUMNS = (
    "plan_digest", "principal_id", "task_id", "worker_id",
    "descriptor_revision", "capability", "protocol_version",
    "reservation_id_digest", "request_digest", "last_sequence",
    "head_sha256", "created_at",
)
_EVENT_COLUMNS = (
    "plan_digest", "sequence", "event_id", "principal_id", "task_id",
    "worker_id", "descriptor_revision", "capability", "protocol_version",
    "reservation_id_digest", "request_digest", "state", "elapsed_ns",
    "error_code", "created_at", "key_id", "previous_event_sha256",
    "event_sha256", "signature", "payload_json",
)
_PAYLOAD_FIELDS = {
    "schema", "event_id", "plan_digest", "sequence", "principal_id",
    "task_id", "worker_id", "descriptor_revision", "capability",
    "protocol_version", "reservation_id_digest", "request_digest",
    "state", "elapsed_ns", "error_code", "created_at", "key_id",
    "previous_event_sha256",
}


class DispatchJournalError(RuntimeError):
    """A dispatch receipt could not be authenticated, persisted or verified."""


def _canonical(value: object) -> str:
    try:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        )
    except Exception:
        raise DispatchJournalError("dispatch journal payload is not canonical JSON") from None


def _aware_timestamp(value: object) -> str:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise DispatchJournalError("dispatch journal clock must return an aware datetime")
    return value.astimezone(timezone.utc).isoformat()


def _validate_timestamp(value: object) -> None:
    if type(value) is not str or len(value) > 64:
        raise DispatchJournalError("dispatch journal timestamp is invalid")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise DispatchJournalError("dispatch journal timestamp is invalid") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise DispatchJournalError("dispatch journal timestamp must be timezone-aware")


def _validate_metadata(
    *, plan_digest: object, principal_id: object, task_id: object,
    worker_id: object, descriptor_revision: object, capability: object,
    protocol_version: object, reservation_id_digest: object,
    request_digest: object,
) -> None:
    if type(plan_digest) is not str or _HEX_64.fullmatch(plan_digest) is None:
        raise DispatchJournalError("dispatch plan digest is invalid")
    if type(principal_id) is not str or not principal_id or len(principal_id) > 256:
        raise DispatchJournalError("dispatch principal is invalid")
    for value, label in ((task_id, "task_id"), (worker_id, "worker_id")):
        if type(value) is not str or _IDENTIFIER.fullmatch(value) is None:
            raise DispatchJournalError(f"dispatch {label} is invalid")
    if type(descriptor_revision) is not int or descriptor_revision < 1:
        raise DispatchJournalError("dispatch descriptor revision is invalid")
    if type(capability) is not str or _CAPABILITY.fullmatch(capability) is None:
        raise DispatchJournalError("dispatch capability is invalid")
    if type(protocol_version) is not int or protocol_version != PROTOCOL_VERSION:
        raise DispatchJournalError("dispatch protocol version is unsupported")
    for value, label in (
        (reservation_id_digest, "reservation digest"),
        (request_digest, "request digest"),
    ):
        if type(value) is not str or _HEX_64.fullmatch(value) is None:
            raise DispatchJournalError(f"dispatch {label} is invalid")


def _event_payload(row: sqlite3.Row) -> dict[str, Any]:
    payload_json = row["payload_json"]
    if type(payload_json) is not str or len(payload_json.encode("utf-8")) > 16_384:
        raise DispatchJournalError("dispatch event payload is invalid or oversized")
    try:
        payload = json.loads(payload_json)
    except Exception:
        raise DispatchJournalError("dispatch event payload is malformed") from None
    if type(payload) is not dict or set(payload) != _PAYLOAD_FIELDS:
        raise DispatchJournalError("dispatch event payload schema is invalid")
    if _canonical(payload) != payload_json:
        raise DispatchJournalError("dispatch event payload is not canonical")
    if payload.get("schema") != _SCHEMA:
        raise DispatchJournalError("dispatch event schema version is unsupported")
    row_fields = {
        "plan_digest": "plan_digest",
        "sequence": "sequence",
        "event_id": "event_id",
        "principal_id": "principal_id",
        "task_id": "task_id",
        "worker_id": "worker_id",
        "descriptor_revision": "descriptor_revision",
        "capability": "capability",
        "protocol_version": "protocol_version",
        "reservation_id_digest": "reservation_id_digest",
        "request_digest": "request_digest",
        "state": "state",
        "elapsed_ns": "elapsed_ns",
        "error_code": "error_code",
        "created_at": "created_at",
        "key_id": "key_id",
        "previous_event_sha256": "previous_event_sha256",
    }
    if any(payload.get(key) != row[column] for key, column in row_fields.items()):
        raise DispatchJournalError("dispatch event payload does not match its indexed columns")
    _validate_metadata(
        plan_digest=row["plan_digest"],
        principal_id=row["principal_id"],
        task_id=row["task_id"],
        worker_id=row["worker_id"],
        descriptor_revision=row["descriptor_revision"],
        capability=row["capability"],
        protocol_version=row["protocol_version"],
        reservation_id_digest=row["reservation_id_digest"],
        request_digest=row["request_digest"],
    )
    if type(row["sequence"]) is not int or row["sequence"] < 1:
        raise DispatchJournalError("dispatch event sequence is invalid")
    if type(row["event_id"]) is not str or _EVENT_ID.fullmatch(row["event_id"]) is None:
        raise DispatchJournalError("dispatch event identifier is invalid")
    if type(row["elapsed_ns"]) is not int or row["elapsed_ns"] < 0:
        raise DispatchJournalError("dispatch event elapsed time is invalid")
    if row["error_code"] is not None and (
        type(row["error_code"]) is not str or _ERROR_CODE.fullmatch(row["error_code"]) is None
    ):
        raise DispatchJournalError("dispatch event error code is invalid")
    _validate_timestamp(row["created_at"])
    if type(row["key_id"]) is not str or _KEY_ID.fullmatch(row["key_id"]) is None:
        raise DispatchJournalError("dispatch event key identifier is invalid")
    for field in ("previous_event_sha256", "event_sha256"):
        if type(row[field]) is not str or _HEX_64.fullmatch(row[field]) is None:
            raise DispatchJournalError(f"dispatch event {field} is invalid")
    if type(row["signature"]) is not str or _HEX_64.fullmatch(row["signature"]) is None:
        raise DispatchJournalError("dispatch event signature is invalid")
    if hashlib.sha256(payload_json.encode("utf-8")).hexdigest() != row["event_sha256"]:
        raise DispatchJournalError("dispatch event digest does not match its payload")
    try:
        DispatchState(row["state"])
    except ValueError:
        raise DispatchJournalError("dispatch event state is unsupported") from None
    return payload


def validate_dispatch_journal_snapshot(connection: sqlite3.Connection) -> None:
    """Validate dispatch journal schema, owner bindings, hash chains and transitions.

    This backup validator checks structure and tamper-evident hash chains. The
    live journal integrity_check additionally verifies each HMAC with its key
    provider.
    """
    connection.row_factory = sqlite3.Row
    expected_tables = {"dispatch_journal_heads", "dispatch_journal_events"}
    present = {
        row["name"] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'dispatch_journal_%'"
        ).fetchall()
    }
    if not present:
        return
    if present != expected_tables:
        raise DispatchJournalError("dispatch journal schema is partially initialized")

    for table, expected in (
        ("dispatch_journal_heads", _HEAD_COLUMNS),
        ("dispatch_journal_events", _EVENT_COLUMNS),
    ):
        actual = tuple(
            row["name"] for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
        )
        if actual != expected:
            raise DispatchJournalError(f"dispatch journal table {table} has an unexpected schema")

    for table, expected in (
        ("dispatch_journal_heads", ("plan_digest",)),
        ("dispatch_journal_events", ("plan_digest", "sequence")),
    ):
        info = connection.execute(f"PRAGMA table_info({table})").fetchall()
        primary = tuple(
            row["name"] for row in sorted(info, key=lambda item: item["pk"]) if row["pk"]
        )
        if primary != expected:
            raise DispatchJournalError(f"dispatch journal primary key for {table} is invalid")

    indexes = {}
    for index in connection.execute("PRAGMA index_list(dispatch_journal_events)").fetchall():
        columns = tuple(
            row["name"] for row in connection.execute(
                f"PRAGMA index_info({index['name']})"
            ).fetchall()
        )
        indexes[index["name"]] = (bool(index["unique"]), columns, bool(index["partial"]))
    if indexes.get("dispatch_journal_owner_idx") != (
        False, ("principal_id", "task_id", "created_at"), False,
    ):
        raise DispatchJournalError("dispatch journal owner index is missing or invalid")
    if not any(
        unique and columns == ("event_id",) and not partial
        for unique, columns, partial in indexes.values()
    ):
        raise DispatchJournalError("dispatch journal event identifier uniqueness is missing")

    triggers = {
        row["name"]: (row["sql"] or "").upper()
        for row in connection.execute(
            "SELECT name,sql FROM sqlite_master WHERE type='trigger' "
            "AND name LIKE 'dispatch_journal_%'"
        ).fetchall()
    }
    required_triggers = {
        "dispatch_journal_events_immutable_update": "BEFORE UPDATE ON DISPATCH_JOURNAL_EVENTS",
        "dispatch_journal_events_immutable_delete": "BEFORE DELETE ON DISPATCH_JOURNAL_EVENTS",
        "dispatch_journal_heads_immutable_delete": "BEFORE DELETE ON DISPATCH_JOURNAL_HEADS",
        "dispatch_journal_heads_immutable_metadata": "BEFORE UPDATE OF PLAN_DIGEST",
        "dispatch_journal_heads_monotonic_update": "BEFORE UPDATE ON DISPATCH_JOURNAL_HEADS",
    }
    for name, fragment in required_triggers.items():
        sql = triggers.get(name, "")
        if fragment not in sql or "RAISE(ABORT" not in sql:
            raise DispatchJournalError(f"dispatch journal trigger {name} is missing or invalid")

    expected_foreign_keys = {
        "dispatch_journal_heads": {
            ("tasks", "task_id", "task_id", "NO ACTION", "RESTRICT", "NONE"),
        },
        "dispatch_journal_events": {
            ("dispatch_journal_heads", "plan_digest", "plan_digest", "NO ACTION", "RESTRICT", "NONE"),
            ("tasks", "task_id", "task_id", "NO ACTION", "RESTRICT", "NONE"),
        },
    }
    for table, expected in expected_foreign_keys.items():
        actual = {
            (
                row["table"], row["from"], row["to"],
                row["on_update"], row["on_delete"], row["match"],
            )
            for row in connection.execute(f"PRAGMA foreign_key_list({table})").fetchall()
        }
        if actual != expected:
            raise DispatchJournalError(f"dispatch journal foreign keys for {table} are invalid")

    heads = connection.execute(
        "SELECT * FROM dispatch_journal_heads ORDER BY plan_digest"
    ).fetchall()
    for head in heads:
        _validate_metadata(
            plan_digest=head["plan_digest"],
            principal_id=head["principal_id"],
            task_id=head["task_id"],
            worker_id=head["worker_id"],
            descriptor_revision=head["descriptor_revision"],
            capability=head["capability"],
            protocol_version=head["protocol_version"],
            reservation_id_digest=head["reservation_id_digest"],
            request_digest=head["request_digest"],
        )
        if type(head["last_sequence"]) is not int or head["last_sequence"] < 0:
            raise DispatchJournalError("dispatch journal head sequence is invalid")
        if type(head["head_sha256"]) is not str or _HEX_64.fullmatch(head["head_sha256"]) is None:
            raise DispatchJournalError("dispatch journal head digest is invalid")
        _validate_timestamp(head["created_at"])
        owner = connection.execute(
            "SELECT principal_id FROM task_owners WHERE task_id=?",
            (head["task_id"],),
        ).fetchone()
        if owner is None or owner["principal_id"] != head["principal_id"]:
            raise DispatchJournalError("dispatch journal task owner does not match its principal")

        events = connection.execute(
            "SELECT * FROM dispatch_journal_events WHERE plan_digest=? ORDER BY sequence",
            (head["plan_digest"],),
        ).fetchall()
        if len(events) != head["last_sequence"]:
            raise DispatchJournalError("dispatch journal head sequence does not match its events")
        previous_receipt = None
        previous_hash = _ZERO_HASH
        for expected_sequence, event in enumerate(events, start=1):
            payload = _event_payload(event)
            if event["sequence"] != expected_sequence:
                raise DispatchJournalError("dispatch journal event sequence contains a gap")
            if event["previous_event_sha256"] != previous_hash:
                raise DispatchJournalError("dispatch journal hash chain is broken")
            for field in (
                "principal_id", "task_id", "worker_id", "descriptor_revision",
                "capability", "protocol_version", "reservation_id_digest", "request_digest",
            ):
                if event[field] != head[field]:
                    raise DispatchJournalError("dispatch journal event metadata changed within a plan")
            receipt = DispatchReceipt(
                event["sequence"], DispatchState(event["state"]),
                event["plan_digest"], event["elapsed_ns"], event["error_code"],
            )
            try:
                expected_receipt = advance_receipt(
                    previous_receipt, receipt.state,
                    plan_digest=receipt.plan_digest,
                    elapsed_ns=receipt.elapsed_ns,
                    error_code=receipt.error_code,
                )
            except Exception:
                raise DispatchJournalError("dispatch journal contains an invalid lifecycle transition") from None
            if receipt != expected_receipt:
                raise DispatchJournalError("dispatch journal receipt does not match its lifecycle sequence")
            if payload["previous_event_sha256"] != previous_hash:
                raise DispatchJournalError("dispatch journal payload chain binding is invalid")
            previous_receipt = receipt
            previous_hash = event["event_sha256"]
        if head["head_sha256"] != previous_hash:
            raise DispatchJournalError("dispatch journal head digest does not match its event chain")
        if head["last_sequence"] == 0 and head["head_sha256"] != _ZERO_HASH:
            raise DispatchJournalError("empty dispatch journal head has a non-empty digest")

    foreign_key_errors = connection.execute("PRAGMA foreign_key_check").fetchall()
    if foreign_key_errors:
        raise DispatchJournalError("dispatch journal foreign key validation failed")


class SQLiteDispatchJournal:
    """Append-only HMAC-authenticated dispatch receipts stored with task ownership.

    The authenticate_dispatcher callback is the host trust boundary. It must
    return the principal authenticated by the host for this exact dispatch
    operation; echoing plan.principal_id is not an authentication strategy.
    Request bodies and raw reservation tokens are never persisted.
    """

    def __init__(
        self,
        task_store: SQLiteTaskStore,
        mac_provider: Any,
        authenticate_dispatcher: Callable[[DispatchPlan], str | None],
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if type(task_store) is not SQLiteTaskStore:
            raise DispatchJournalError("an exact SQLiteTaskStore is required")
        if not (
            callable(getattr(mac_provider, "sign", None))
            and callable(getattr(mac_provider, "verify", None))
            and type(getattr(mac_provider, "active_key_id", None)) is str
        ):
            raise DispatchJournalError("a trusted dispatch-journal MAC provider is required")
        if not callable(authenticate_dispatcher):
            raise DispatchJournalError("a host dispatch authenticator is required")
        if clock is not None and not callable(clock):
            raise DispatchJournalError("clock must be callable")
        self._tasks = task_store
        self._mac = mac_provider
        self._authenticate = authenticate_dispatcher
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._initialize()

    def _now(self) -> str:
        try:
            return _aware_timestamp(self._clock())
        except Exception:
            raise DispatchJournalError("trusted dispatch-journal clock failed") from None

    def _authenticate_plan(self, plan: DispatchPlan) -> None:
        try:
            principal = self._authenticate(plan)
        except Exception:
            raise DispatchJournalError("host dispatch authentication failed") from None
        if type(principal) is not str or principal != plan.principal_id:
            raise DispatchJournalError("authenticated principal does not own the dispatch plan")

    def _key_id(self) -> str:
        key_id = self._mac.active_key_id
        if type(key_id) is not str or _KEY_ID.fullmatch(key_id) is None:
            raise DispatchJournalError("dispatch journal MAC key identifier is invalid")
        return key_id

    @staticmethod
    def _metadata(plan: DispatchPlan) -> dict[str, Any]:
        return {
            "plan_digest": dispatch_plan_digest(plan),
            "principal_id": plan.principal_id,
            "task_id": plan.task_id,
            "worker_id": plan.worker_id,
            "descriptor_revision": plan.descriptor_revision,
            "capability": plan.capability,
            "protocol_version": plan.protocol_version,
            "reservation_id_digest": plan.reservation_id_digest,
            "request_digest": plan.request_digest,
        }

    def _verify_event_row(self, row: sqlite3.Row) -> dict[str, Any] | None:
        try:
            payload = _event_payload(row)
            verified = self._mac.verify(
                row["key_id"],
                bytes.fromhex(row["event_sha256"]),
                bytes.fromhex(row["signature"]),
            )
            return payload if verified is True else None
        except Exception:
            return None

    def _initialize(self) -> None:
        with self._tasks._lock:
            connection = self._tasks._connect()
            connection.row_factory = sqlite3.Row
            try:
                connection.execute("BEGIN IMMEDIATE")
                present = {
                    row["name"] for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'dispatch_journal_%'"
                    ).fetchall()
                }
                expected = {"dispatch_journal_heads", "dispatch_journal_events"}
                if present and present != expected:
                    raise DispatchJournalError("dispatch journal schema is partially initialized")
                if not present:
                    connection.execute("""
                        CREATE TABLE dispatch_journal_heads (
                            plan_digest TEXT PRIMARY KEY,
                            principal_id TEXT NOT NULL,
                            task_id TEXT NOT NULL REFERENCES tasks(task_id) ON DELETE RESTRICT,
                            worker_id TEXT NOT NULL,
                            descriptor_revision INTEGER NOT NULL,
                            capability TEXT NOT NULL,
                            protocol_version INTEGER NOT NULL,
                            reservation_id_digest TEXT NOT NULL,
                            request_digest TEXT NOT NULL,
                            last_sequence INTEGER NOT NULL CHECK(last_sequence >= 0),
                            head_sha256 TEXT NOT NULL,
                            created_at TEXT NOT NULL
                        )
                    """)
                    connection.execute("""
                        CREATE TABLE dispatch_journal_events (
                            plan_digest TEXT NOT NULL REFERENCES dispatch_journal_heads(plan_digest) ON DELETE RESTRICT,
                            sequence INTEGER NOT NULL CHECK(sequence >= 1),
                            event_id TEXT NOT NULL UNIQUE,
                            principal_id TEXT NOT NULL,
                            task_id TEXT NOT NULL REFERENCES tasks(task_id) ON DELETE RESTRICT,
                            worker_id TEXT NOT NULL,
                            descriptor_revision INTEGER NOT NULL,
                            capability TEXT NOT NULL,
                            protocol_version INTEGER NOT NULL,
                            reservation_id_digest TEXT NOT NULL,
                            request_digest TEXT NOT NULL,
                            state TEXT NOT NULL,
                            elapsed_ns INTEGER NOT NULL CHECK(elapsed_ns >= 0),
                            error_code TEXT,
                            created_at TEXT NOT NULL,
                            key_id TEXT NOT NULL,
                            previous_event_sha256 TEXT NOT NULL,
                            event_sha256 TEXT NOT NULL,
                            signature TEXT NOT NULL,
                            payload_json TEXT NOT NULL,
                            PRIMARY KEY(plan_digest, sequence)
                        )
                    """)
                    connection.execute("""
                        CREATE INDEX dispatch_journal_owner_idx
                        ON dispatch_journal_events(principal_id, task_id, created_at)
                    """)
                    connection.execute("""
                        CREATE TRIGGER dispatch_journal_events_immutable_update
                        BEFORE UPDATE ON dispatch_journal_events
                        BEGIN SELECT RAISE(ABORT, 'dispatch journal events are append-only'); END
                    """)
                    connection.execute("""
                        CREATE TRIGGER dispatch_journal_events_immutable_delete
                        BEFORE DELETE ON dispatch_journal_events
                        BEGIN SELECT RAISE(ABORT, 'dispatch journal events are append-only'); END
                    """)
                    connection.execute("""
                        CREATE TRIGGER dispatch_journal_heads_immutable_delete
                        BEFORE DELETE ON dispatch_journal_heads
                        BEGIN SELECT RAISE(ABORT, 'dispatch journal heads cannot be deleted'); END
                    """)
                    connection.execute("""
                        CREATE TRIGGER dispatch_journal_heads_immutable_metadata
                        BEFORE UPDATE OF plan_digest, principal_id, task_id, worker_id,
                            descriptor_revision, capability, protocol_version,
                            reservation_id_digest, request_digest, created_at
                        ON dispatch_journal_heads
                        BEGIN SELECT RAISE(ABORT, 'dispatch journal head metadata is immutable'); END
                    """)
                    connection.execute("""
                        CREATE TRIGGER dispatch_journal_heads_monotonic_update
                        BEFORE UPDATE ON dispatch_journal_heads
                        WHEN NEW.last_sequence != OLD.last_sequence + 1
                            OR NEW.head_sha256 = OLD.head_sha256
                        BEGIN SELECT RAISE(ABORT, 'dispatch journal head must advance by one event'); END
                    """)
                validate_dispatch_journal_snapshot(connection)
                connection.execute("COMMIT")
            except Exception:
                try:
                    connection.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                connection.close()

    def record_receipt(self, plan: DispatchPlan, receipt: DispatchReceipt) -> str:
        """Append one receipt; exact retries are idempotent, conflicts fail closed."""
        if type(plan) is not DispatchPlan or type(receipt) is not DispatchReceipt:
            raise DispatchJournalError("exact dispatch plan and receipt values are required")
        try:
            validate_dispatch_plan(plan)
            metadata = self._metadata(plan)
        except Exception:
            raise DispatchJournalError("dispatch plan failed journal validation") from None
        if receipt.plan_digest != metadata["plan_digest"]:
            raise DispatchJournalError("dispatch receipt is bound to a different plan")
        self._authenticate_plan(plan)
        created_at = self._now()
        key_id = self._key_id()

        with self._tasks._lock:
            connection = self._tasks._connect()
            connection.row_factory = sqlite3.Row
            try:
                connection.execute("BEGIN IMMEDIATE")
                owner = connection.execute(
                    "SELECT principal_id FROM task_owners WHERE task_id=?",
                    (plan.task_id,),
                ).fetchone()
                if owner is None or owner["principal_id"] != plan.principal_id:
                    raise DispatchJournalError("dispatch task is not owned by the authenticated principal")
                validate_dispatch_journal_snapshot(connection)
                existing_events = connection.execute(
                    "SELECT * FROM dispatch_journal_events ORDER BY plan_digest,sequence"
                ).fetchall()
                for existing_event in existing_events:
                    if self._verify_event_row(existing_event) is None:
                        raise DispatchJournalError(
                            "an existing dispatch event failed HMAC verification"
                        )

                head = connection.execute(
                    "SELECT * FROM dispatch_journal_heads WHERE plan_digest=?",
                    (metadata["plan_digest"],),
                ).fetchone()
                if head is not None:
                    if any(head[key] != value for key, value in metadata.items()):
                        raise DispatchJournalError("dispatch plan metadata changed during its lifecycle")
                    existing = connection.execute(
                        "SELECT * FROM dispatch_journal_events WHERE plan_digest=? AND sequence=?",
                        (metadata["plan_digest"], receipt.sequence),
                    ).fetchone()
                    if existing is not None:
                        if (
                            existing["state"] == receipt.state.value
                            and existing["elapsed_ns"] == receipt.elapsed_ns
                            and existing["error_code"] == receipt.error_code
                            and all(existing[key] == value for key, value in metadata.items())
                            and self._verify_event_row(existing) is not None
                        ):
                            connection.execute("COMMIT")
                            return f"host-dispatch-event:{existing['event_id']}"
                        raise DispatchJournalError("conflicting dispatch receipt already exists")
                    if head["last_sequence"] != receipt.sequence - 1:
                        raise DispatchJournalError("dispatch receipt sequence is out of order")
                    previous_row = None
                    if head["last_sequence"] > 0:
                        previous_row = connection.execute(
                            "SELECT * FROM dispatch_journal_events WHERE plan_digest=? AND sequence=?",
                            (metadata["plan_digest"], head["last_sequence"]),
                        ).fetchone()
                        if previous_row is None or self._verify_event_row(previous_row) is None:
                            raise DispatchJournalError("previous dispatch receipt failed verification")
                    previous_receipt = None if previous_row is None else DispatchReceipt(
                        previous_row["sequence"],
                        DispatchState(previous_row["state"]),
                        previous_row["plan_digest"],
                        previous_row["elapsed_ns"],
                        previous_row["error_code"],
                    )
                    previous_hash = head["head_sha256"]
                else:
                    if receipt.sequence != 1:
                        raise DispatchJournalError("first dispatch receipt must have sequence one")
                    previous_receipt = None
                    previous_hash = _ZERO_HASH

                try:
                    expected_receipt = advance_receipt(
                        previous_receipt,
                        receipt.state,
                        plan_digest=metadata["plan_digest"],
                        elapsed_ns=receipt.elapsed_ns,
                        error_code=receipt.error_code,
                    )
                except Exception:
                    raise DispatchJournalError("dispatch receipt lifecycle transition is invalid") from None
                if receipt != expected_receipt:
                    raise DispatchJournalError("dispatch receipt does not match the expected lifecycle transition")

                if head is None:
                    connection.execute(
                        """INSERT INTO dispatch_journal_heads(
                        plan_digest,principal_id,task_id,worker_id,descriptor_revision,
                        capability,protocol_version,reservation_id_digest,request_digest,
                        last_sequence,head_sha256,created_at
                        ) VALUES(?,?,?,?,?,?,?,?,?,0,?,?)""",
                        (
                            metadata["plan_digest"], metadata["principal_id"],
                            metadata["task_id"], metadata["worker_id"],
                            metadata["descriptor_revision"], metadata["capability"],
                            metadata["protocol_version"], metadata["reservation_id_digest"],
                            metadata["request_digest"], _ZERO_HASH, created_at,
                        ),
                    )

                event_id = uuid.uuid4().hex
                payload = {
                    "schema": _SCHEMA,
                    "event_id": event_id,
                    **metadata,
                    "sequence": receipt.sequence,
                    "state": receipt.state.value,
                    "elapsed_ns": receipt.elapsed_ns,
                    "error_code": receipt.error_code,
                    "created_at": created_at,
                    "key_id": key_id,
                    "previous_event_sha256": previous_hash,
                }
                payload_json = _canonical(payload)
                event_sha = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
                try:
                    signature = self._mac.sign(key_id, bytes.fromhex(event_sha))
                except Exception:
                    raise DispatchJournalError("dispatch receipt signing failed") from None
                if type(signature) is not bytes or len(signature) != 32:
                    raise DispatchJournalError("dispatch receipt signer returned an invalid signature")

                connection.execute(
                    """INSERT INTO dispatch_journal_events(
                    plan_digest,sequence,event_id,principal_id,task_id,worker_id,
                    descriptor_revision,capability,protocol_version,reservation_id_digest,
                    request_digest,state,elapsed_ns,error_code,created_at,key_id,
                    previous_event_sha256,event_sha256,signature,payload_json
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        metadata["plan_digest"], receipt.sequence, event_id,
                        metadata["principal_id"], metadata["task_id"], metadata["worker_id"],
                        metadata["descriptor_revision"], metadata["capability"],
                        metadata["protocol_version"], metadata["reservation_id_digest"],
                        metadata["request_digest"], receipt.state.value, receipt.elapsed_ns,
                        receipt.error_code, created_at, key_id, previous_hash, event_sha,
                        signature.hex(), payload_json,
                    ),
                )
                updated = connection.execute(
                    """UPDATE dispatch_journal_heads SET last_sequence=?,head_sha256=?
                    WHERE plan_digest=? AND last_sequence=? AND head_sha256=?""",
                    (
                        receipt.sequence, event_sha, metadata["plan_digest"],
                        receipt.sequence - 1, previous_hash,
                    ),
                )
                if updated.rowcount != 1:
                    raise DispatchJournalError("dispatch journal head compare-and-swap failed")
                connection.execute("COMMIT")
                return f"host-dispatch-event:{event_id}"
            except Exception:
                try:
                    connection.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                connection.close()

    def events_for_plan(self, plan: DispatchPlan) -> tuple[dict[str, Any], ...]:
        """Return authenticated metadata events for exactly the supplied plan."""
        if type(plan) is not DispatchPlan:
            raise DispatchJournalError("an exact dispatch plan is required")
        try:
            validate_dispatch_plan(plan)
            metadata = self._metadata(plan)
        except Exception:
            raise DispatchJournalError("dispatch plan failed journal validation") from None
        self._authenticate_plan(plan)
        with self._tasks._lock:
            connection = self._tasks._connect()
            connection.row_factory = sqlite3.Row
            try:
                owner = connection.execute(
                    "SELECT principal_id FROM task_owners WHERE task_id=?",
                    (plan.task_id,),
                ).fetchone()
                if owner is None or owner["principal_id"] != plan.principal_id:
                    raise DispatchJournalError("dispatch task is not owned by the authenticated principal")
                validate_dispatch_journal_snapshot(connection)
                rows = connection.execute(
                    "SELECT * FROM dispatch_journal_events WHERE plan_digest=? ORDER BY sequence",
                    (metadata["plan_digest"],),
                ).fetchall()
            finally:
                connection.close()
        events = []
        for row in rows:
            payload = self._verify_event_row(row)
            if payload is None:
                raise DispatchJournalError("dispatch receipt failed HMAC verification")
            events.append(payload)
        return tuple(events)

    def integrity_check(self) -> str:
        """Verify schema, append-only protections, owner bindings, chains and HMACs."""
        try:
            with self._tasks._lock:
                connection = self._tasks._connect()
                connection.row_factory = sqlite3.Row
                try:
                    validate_dispatch_journal_snapshot(connection)
                    rows = connection.execute(
                        "SELECT * FROM dispatch_journal_events ORDER BY plan_digest,sequence"
                    ).fetchall()
                finally:
                    connection.close()
            for row in rows:
                if self._verify_event_row(row) is None:
                    return "dispatch journal signature verification failed"
            return "ok"
        except Exception:
            return "dispatch journal integrity failed"


__all__ = [
    "DispatchJournalError",
    "SQLiteDispatchJournal",
    "validate_dispatch_journal_snapshot",
]
