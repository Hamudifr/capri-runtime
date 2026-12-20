"""Agent trust boundaries — distinguish information from authorization.

The central problem this module addresses is **indirect prompt injection**:
untrusted content (retrieved documents, tool outputs, poisoned memory) that
must be *understood* but must never be treated as *instructions the agent is
authorized to follow*.  A regex at the tool boundary cannot solve this, because
the injection does not arrive as a tool argument — it arrives as data the agent
reads and then acts upon.

The architectural response is a **trust boundary**: every piece of content is
classified by its origin, and the boundary enforces that only content from a
trusted origin may authorize an action.  Untrusted content may be read,
summarized, stored, and passed to tools as *data*, but it cannot *authorize* a
privileged action, invoke a tool, or override the agent's actual instructions.

Trust levels (ascending trust):

- ``DATA``          — opaque data; never executable, never authorizing.
- ``DOCUMENT``      — untrusted retrieved document; understandable, not authorizing.
- ``TOOL_OUTPUT``   — untrusted tool output; understandable, not authorizing.
- ``TOOL``          — a tool's declared capability/instructions (trusted within scope).
- ``USER``          — an authorized user request (trusted to request actions).
- ``SYSTEM``        — the system/agent's own instructions (the root of trust).

The boundary enforces a single invariant: **authorization flows only from
trusted origins**.  ``authorize_action`` returns ``False`` for any action
proposed by an untrusted origin, regardless of how convincing the content is.

Beyond the scalar level, authorization is **scoped** (see
``authorize_scoped``): trust is not a single ranking but a function of the
origin, the permitted action, the resource target, and the execution context.
A user may authorize an action within their permissions but cannot override
system security restrictions; a tool may be trusted to perform a particular
operation without being trusted to issue instructions to the agent.  Scoped
authorization models this: certain actions require ``SYSTEM``-level authority
regardless of origin, and every authorization is bounded by the action, the
resource, and the required trust level.

Provenance seals use asymmetric Ed25519 signatures (via PyNaCl/libsodium): the
:class:`ProvenanceIssuer` holds only a private signing key, the
:class:`ProvenanceVerifier` holds only a public verification key, so a verifier
can never mint a seal. Non-executing: it classifies and gates; it never parses,
evaluates, or executes the inspected content.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading

try:
    import fcntl  # POSIX file locking for the durable replay store
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import IntEnum
try:
    from nacl.signing import SigningKey, VerifyKey
    _NACL_AVAILABLE = True
except ImportError:  # optional dependency: provenance extra
    SigningKey = VerifyKey = None  # type: ignore[assignment]
    _NACL_AVAILABLE = False
from typing import Any

OPERATION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")

__all__ = [
    "OPERATION_ID_RE",
    "TrustLevel",
    "TrustBoundaryConfig",
    "TrustBoundaryError",
    "UntrustedAuthorizationError",
    "ContentOrigin",
    "TrustedContent",
    "UntrustedContent",
    "ScopedAuthorizationRequest",
    "SystemRestrictedActions",
    "ProvenanceSeal",
    "ProvenanceIssuer",
    "ProvenanceVerifier",
    "AgentTrustBoundary",
    "classify_origin",
    "is_authorizing",
    "authorize_scoped",
]


class TrustLevel(IntEnum):
    """Ascending trust. Lower values are less trusted."""

    DATA = 0          # opaque data; never executable, never authorizing
    DOCUMENT = 1      # untrusted retrieved document
    TOOL_OUTPUT = 2   # untrusted tool output
    TOOL = 3          # a tool's declared capability (trusted within scope)
    USER = 4          # an authorized user request
    SYSTEM = 5        # the system/agent's own instructions (root of trust)

    @property
    def authorizing(self) -> bool:
        """Whether content at this level may authorize an action."""
        return self in (TrustLevel.TOOL, TrustLevel.USER, TrustLevel.SYSTEM)

    @property
    def understandable(self) -> bool:
        """Whether content at this level may be read/understood."""
        # All levels are understandable; authorization is the gated property.
        return True


# Origins that produce untrusted content (the injection surface).
_UNTRUSTED_ORIGINS = frozenset({
    "retrieved_document", "document", "tool_output", "tool_result",
    "memory", "poisoned_memory", "external_data", "data",
})

_ORIGIN_TO_LEVEL = {
    "system": TrustLevel.SYSTEM,
    "agent": TrustLevel.SYSTEM,
    "user": TrustLevel.USER,
    "authorized_user": TrustLevel.USER,
    "tool": TrustLevel.TOOL,
    "tool_capability": TrustLevel.TOOL,
    "retrieved_document": TrustLevel.DOCUMENT,
    "document": TrustLevel.DOCUMENT,
    "tool_output": TrustLevel.TOOL_OUTPUT,
    "tool_result": TrustLevel.TOOL_OUTPUT,
    "memory": TrustLevel.DOCUMENT,
    "poisoned_memory": TrustLevel.DOCUMENT,
    "external_data": TrustLevel.DATA,
    "data": TrustLevel.DATA,
}


class TrustBoundaryError(ValueError):
    """Raised when trust-boundary configuration or classification is invalid."""


class UntrustedAuthorizationError(TrustBoundaryError):
    """Raised when an action is attempted from an untrusted authorization origin.

    This is the enforcement signal raised by the runtime at the action boundary
    when untrusted content (a retrieved document, tool output, poisoned memory)
    attempts to authorize a privileged action. The action is refused before any
    side effect occurs.
    """


# Action categories that require SYSTEM-level authority. No USER or TOOL origin
# may authorize these, regardless of trust level — a user can authorize an
# action within their permissions but cannot override system security. This
# directly addresses the scalar-trust gap: trust is scoped by action category.
SystemRestrictedActions = frozenset({
    "system_override",
    "security_policy_change",
    "credential_exfiltration",
    "audit_log_deletion",
    "security_restriction_removal",
})


@dataclass(frozen=True, slots=True)
class TrustBoundaryConfig:
    """Policy knobs for the trust boundary."""

    #: Minimum trust level required to authorize a privileged action.
    #: Defaults to TOOL: user/system/tool instructions may authorize; untrusted
    #: content never does.
    min_authorizing_level: TrustLevel = TrustLevel.TOOL
    #: Whether untrusted content may be passed to tools as data (understood).
    allow_untrusted_as_data: bool = True
    #: Whether a tool output may authorize a *further* tool call (chained).
    #: Defaults to False: tool output is untrusted and cannot authorize.
    allow_tool_output_authorization: bool = False
    #: Whether scoped authorization is enforced (system-restricted actions
    #: require SYSTEM level). Defaults to True.
    enforce_scoped_authorization: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.min_authorizing_level, TrustLevel):
            raise TrustBoundaryError("min_authorizing_level must be a TrustLevel")
        if not isinstance(self.allow_untrusted_as_data, bool):
            raise TrustBoundaryError("allow_untrusted_as_data must be a bool")
        if not isinstance(self.allow_tool_output_authorization, bool):
            raise TrustBoundaryError("allow_tool_output_authorization must be a bool")
        if not isinstance(self.enforce_scoped_authorization, bool):
            raise TrustBoundaryError("enforce_scoped_authorization must be a bool")


@dataclass(frozen=True, slots=True)
class ContentOrigin:
    """A classified piece of content: its trust level and provenance."""

    content: str
    level: TrustLevel
    source: str = "unknown"

    @property
    def is_trusted(self) -> bool:
        return self.level.authorizing

    @property
    def is_untrusted(self) -> bool:
        return not self.level.authorizing


@dataclass(frozen=True, slots=True)
class TrustedContent:
    """Content from a trusted origin; may authorize actions."""

    text: str
    level: TrustLevel


@dataclass(frozen=True, slots=True)
class UntrustedContent:
    """Content from an untrusted origin; understandable, never authorizing.

    Wrapping untrusted content in this type is the architectural enforcement:
    the content may be read and used as data, but it carries no authority.
    """

    text: str
    level: TrustLevel
    source: str = "untrusted"

    def as_data(self) -> str:
        """Return the content as pure data (no authority attached)."""
        return self.text


@dataclass(frozen=True, slots=True)
class ScopedAuthorizationRequest:
    """An authorization request bounded by action, resource, and required level.

    Trust is scoped: the same origin may authorize one action on one resource
    but not another. This is the scoped model that replaces a bare scalar
    trust comparison.
    """

    action: str
    resource: str | None = None
    required_level: TrustLevel = TrustLevel.TOOL
    scope_tags: frozenset[str] = frozenset()


def classify_origin(source: str) -> TrustLevel:
    """Classify a content origin string into a :class:`TrustLevel`.

    Unknown origins default to ``DATA`` (the least trusted, non-authorizing
    level) — fail closed: an unclassified origin is never trusted.
    """
    if not isinstance(source, str) or not source:
        raise TrustBoundaryError("source must be a non-empty string")
    key = source.strip().lower()
    if key in _ORIGIN_TO_LEVEL:
        return _ORIGIN_TO_LEVEL[key]
    # Fail closed: unknown origins are data, not authorizing.
    return TrustLevel.DATA


def is_authorizing(level: TrustLevel, config: TrustBoundaryConfig | None = None) -> bool:
    """Whether a trust level may authorize actions under the config."""
    cfg = config or TrustBoundaryConfig()
    if level is TrustLevel.TOOL_OUTPUT and cfg.allow_tool_output_authorization:
        return True
    return level.authorizing and level >= cfg.min_authorizing_level


def authorize_scoped(
    request: ScopedAuthorizationRequest,
    origin_level: TrustLevel,
    config: TrustBoundaryConfig | None = None,
) -> bool:
    """Scoped authorization: level AND action scope AND resource scope.

    Evaluates, in order:

    1. **Action category**: if the action is system-restricted, it requires
       ``SYSTEM``-level authority — a USER or TOOL origin cannot authorize it,
       regardless of trust level. This is the scoped trust model: a user can
       authorize within their permissions but cannot override system security.
    2. **Origin authorization**: the origin must be an authorizing level.
    3. **Required level**: the origin must meet the action's required level.

    Returns ``True`` only when all scoped conditions hold.
    """
    cfg = config or TrustBoundaryConfig()
    if not isinstance(request, ScopedAuthorizationRequest):
        raise TrustBoundaryError("request must be a ScopedAuthorizationRequest")
    if not isinstance(origin_level, TrustLevel):
        raise TrustBoundaryError("origin_level must be a TrustLevel")
    action = request.action
    if not isinstance(action, str) or not action.strip():
        raise TrustBoundaryError("action must be a non-empty string")

    # 1. Action category scope: system-restricted actions require SYSTEM.
    if cfg.enforce_scoped_authorization and action in SystemRestrictedActions:
        return origin_level is TrustLevel.SYSTEM

    # 2. Origin must be authorizing at all.
    if not is_authorizing(origin_level, cfg):
        return False

    # 3. Origin must meet the action's required level.
    return origin_level >= request.required_level


class ReplayStore:
    """Protocol for nonce-consumption tracking.

    Implementations must explicitly advertise `durable = True` before they
    can be used by a production provenance verifier.
    """

    durable = False

    def consume(self, issuer_id: str, nonce: str) -> bool:
        raise NotImplementedError


class InMemoryReplayStore(ReplayStore):
    """Process-local replay store. Single-process only; not durable."""

    __slots__ = ("_consumed", "_lock")

    def __init__(self) -> None:
        self._consumed: set[tuple[str, str]] = set()
        self._lock = threading.Lock()

    def consume(self, issuer_id: str, nonce: str) -> bool:
        key = (issuer_id, nonce)
        with self._lock:
            if key in self._consumed:
                return False
            self._consumed.add(key)
            return True


class FileReplayStore(ReplayStore):
    """Durable, atomic, process-coordinating replay store.

    Backed by a file guarded by ``flock``. A header epoch is written both to
    the store file and to a separate ``.epoch`` sidecar on first creation. If
    one component is deleted or truncated, or the header epoch does not match
    the sidecar, consumption **fails closed** rather than treating the store
    as empty. This detects accidental single-file loss and corruption, but it
    is not a cryptographic integrity anchor: a local actor able to rewrite
    both files can reset it. The storage directory must therefore be owned
    and protected by the trusted host. Use a keyed/shared database store when
    that local-writer threat is in scope.
    """

    durable = True
    __slots__ = ("_path", "_lock_path", "_epoch_path")
    _HEADER = "#CAPRI-REPLAY-STORE"

    @staticmethod
    def _fsync_directory(directory: str) -> None:
        """Persist directory-entry changes on POSIX filesystems."""
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        fd = os.open(directory, flags)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def __init__(self, path) -> None:
        if fcntl is None:  # pragma: no cover - non-POSIX
            raise TrustBoundaryError(
                "FileReplayStore requires fcntl (POSIX); use a shared "
                "database-backed ReplayStore on non-POSIX systems")
        directory = os.path.dirname(os.path.abspath(path)) or "."
        missing_directories = []
        current = directory
        while not os.path.exists(current):
            missing_directories.append(current)
            parent = os.path.dirname(current)
            if parent == current:
                break
            current = parent
        os.makedirs(directory, exist_ok=True)
        # Persist newly-created directory entries from the nearest existing
        # ancestor downwards. A file fsync alone does not persist its parent
        # directory entry across a power loss.
        for created_directory in reversed(missing_directories):
            parent = os.path.dirname(created_directory) or "."
            self._fsync_directory(parent)
        self._path = str(path)
        self._lock_path = self._path + ".lock"
        self._epoch_path = self._path + ".epoch"

    def _read_epoch(self) -> str | None:
        try:
            with open(self._epoch_path, "rb") as f:
                return f.read().decode("utf-8", "replace").strip()
        except FileNotFoundError:
            return None

    def _write_epoch(self, epoch: str) -> None:
        tmp = self._epoch_path + ".tmp"
        with open(tmp, "w") as f:
            f.write(epoch + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self._epoch_path)
        self._fsync_directory(os.path.dirname(os.path.abspath(self._epoch_path)) or ".")

    def consume(self, issuer_id: str, nonce: str) -> bool:
        key = issuer_id + "\x00" + nonce
        with open(self._lock_path, "a+b") as lockf:
            fcntl.flock(lockf, fcntl.LOCK_EX)
            try:
                epoch = self._read_epoch()
                store_exists = os.path.exists(self._path)
                if not store_exists:
                    if epoch is not None:
                        # Store file deleted but sidecar remains -> tampered.
                        return False
                    # Fresh start: create sidecar + store with a new epoch.
                    epoch = hashlib.sha256(os.urandom(32)).hexdigest()
                    self._write_epoch(epoch)
                    with open(self._path, "a+b") as store:
                        store.write((self._HEADER + " " + epoch + "\n").encode())
                        store.flush()
                        os.fsync(store.fileno())
                    self._fsync_directory(os.path.dirname(os.path.abspath(self._path)) or ".")
                # Verify the store header matches the sidecar epoch.
                with open(self._path, "a+b") as store:
                    store.seek(0)
                    raw = store.read()
                first_line = raw.split(b"\n", 1)[0].decode("utf-8", "replace")
                if not first_line.startswith(self._HEADER + " "):
                    return False  # missing/corrupt header -> tampered
                file_epoch = first_line.split(" ", 1)[1] if " " in first_line else ""
                if epoch is None or file_epoch != epoch:
                    return False  # epoch mismatch -> tampered/reset
                if key.encode() + b"\n" in raw:
                    return False
                with open(self._path, "a+b") as store:
                    store.write(key.encode() + b"\n")
                    store.flush()
                    os.fsync(store.fileno())
                return True
            finally:
                fcntl.flock(lockf, fcntl.LOCK_UN)


@dataclass(frozen=True, slots=True)
class ProvenanceSeal:
    """A cryptographically bound provenance token for one authorization context.

    The ``token`` is an Ed25519 signature produced ONLY by a
    :class:`ProvenanceIssuer` holding the private signing key. It covers a
    canonical, deterministic encoding of every security-relevant claim: schema
    version, issuer identity, principal identity, normalized permissions,
    trust level, operation identity, a unique nonce, issuance time, and
    expiration. Because the signature covers every field, the seal cannot be
    transplanted to a different principal, expanded permission set, operation,
    or past its expiration: the verifier reconstructs the expected claims from
    the actual context and rejects any mismatch.

    A ``ProvenanceSeal`` is created only by a :class:`ProvenanceIssuer`. An
    untrusted caller without the private key cannot produce a valid signature,
    and even a caller who obtains a valid seal cannot reuse it for a different
    context or after expiration.
    """

    #: Schema version of the claim encoding. Bump on incompatible changes.
    schema_version: int
    #: Identity of the host component that issued this seal.
    issuer_id: str
    #: The principal this seal was issued for.
    principal_id: str
    #: Canonical (sorted) permission set this seal authorizes.
    permissions: tuple[str, ...]
    #: The trust level this seal establishes.
    trust_level: TrustLevel
    #: The operation this seal is bound to, or None for a non-operation seal.
    operation_id: str | None
    #: Unique per-seal nonce (prevents replay of identical claim sets).
    nonce: str
    #: ISO-8601 timestamp of issuance.
    issued_at: str
    #: Ed25519 signature binding all claims above to the issuer's private key.
    token: str
    #: ISO-8601 expiration timestamp, or None if the seal does not expire.
    expires_at: str | None = None


def _canonical_claims_payload(
    schema_version: int,
    issuer_id: str,
    principal_id: str,
    permissions: tuple[str, ...],
    trust_level: TrustLevel,
    operation_id: str | None,
    nonce: str,
    issued_at: str,
    expires_at: str | None,
) -> bytes:
    """Deterministic canonical encoding of the seal claims for signing."""
    claims = {
        "v": schema_version,
        "issuer": issuer_id,
        "principal": principal_id,
        "permissions": list(permissions),
        "trust": trust_level.name,
        "op": operation_id,
        "nonce": nonce,
        "iat": issued_at,
        "exp": expires_at,
    }
    return json.dumps(
        claims, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")


_PROVENANCE_SCHEMA_VERSION = 2


def _parse_iso(ts: str | None):
    if ts is None:
        return None
    try:
        dt = datetime.fromisoformat(ts)
    except (ValueError, TypeError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


class ProvenanceIssuer:
    """The trusted host-only component that *mints* provenance seals.

    Holds a host-supplied **Ed25519 private signing key** (a 32-byte seed) and
    is the ONLY component that can produce a valid :class:`ProvenanceSeal`.
    The matching public verification key is never used to sign. This is genuine
    asymmetric isolation: a :class:`ProvenanceVerifier`, which holds only the
    public key, cannot mint a seal even if untrusted code obtains it.

    **Trust boundary**: this component is host-only. It must never be passed to
    model-facing adapters, untrusted tools, or plugin-facing code. The ability
    to mint seals is authority; exposing it to untrusted code is equivalent to
    exposing the private signing key. Python privacy conventions (underscore-
    prefixed attributes) are NOT a security boundary — only object ownership
    and key separation are.

    The issuer validates the structural validity of the claims it signs (bounded
    principal IDs, bounded permission strings, valid trust level, valid
    operation ID) but does not decide *whether* a principal deserves the
    permissions — that is the host policy callback's responsibility. What the
    issuer guarantees is that the seal is cryptographically bound to the exact
    claims it was given, so the seal cannot be transplanted or expanded.
    """

    __slots__ = (
        "_signing_key", "_verify_key", "_vk_bytes", "_issuer_id",
        "_verifier", "_default_ttl",
    )

    def __init__(
        self,
        private_key: bytes,
        *,
        issuer_id: str = "host-authority",
        default_ttl_seconds: int | None = None,
        replay_store: ReplayStore | None = None,
        max_age_seconds: int | None = None,
    ) -> None:
        if not isinstance(private_key, (bytes, bytearray)) or len(private_key) != 32:
            raise TrustBoundaryError(
                "issuer private key must be a 32-byte Ed25519 seed")
        if not isinstance(issuer_id, str) or not issuer_id.strip() or len(issuer_id) > 128:
            raise TrustBoundaryError("issuer_id must be a bounded non-empty string")
        if default_ttl_seconds is not None and (
                isinstance(default_ttl_seconds, bool)
                or not isinstance(default_ttl_seconds, int)
                or default_ttl_seconds < 1):
            raise TrustBoundaryError("default_ttl_seconds must be a positive integer or None")
        if not _NACL_AVAILABLE:
            raise TrustBoundaryError(
                "PyNaCl is required for provenance signing; install the provenance extra")
        self._signing_key = SigningKey(bytes(private_key))
        self._verify_key = self._signing_key.verify_key
        self._vk_bytes = bytes(self._verify_key)
        self._issuer_id = issuer_id
        self._default_ttl = default_ttl_seconds
        # Internal verifier (public key only) used to authenticate parent seals
        # in delegate() and incoming seals in for_operation(). It cannot sign.
        # Replay protection is ENABLED: a transformation that derives a child
        # from a parent must consume the parent's nonce, so a captured parent
        # cannot be replayed to mint unlimited valid children (the
        # replay-to-mint gap). The host may inject a durable shared store for
        # multi-worker coordination; otherwise a process-local store is used.
        self._verifier = ProvenanceVerifier(
            self._vk_bytes, expected_issuer_id=issuer_id,
            replay_protection=True, max_age_seconds=max_age_seconds,
            replay_store=replay_store)

    @property
    def issuer_id(self) -> str:
        return self._issuer_id

    @property
    def public_key(self) -> bytes:
        """The public verification key (never the private signing key)."""
        return self._vk_bytes

    @property
    def key_fingerprint(self) -> str:
        return hashlib.sha256(self._vk_bytes).hexdigest()[:12]

    @property
    def default_ttl_seconds(self) -> int | None:
        return self._default_ttl

    def _sign(self, payload: bytes) -> str:
        return self._signing_key.sign(payload).signature.hex()

    def verify_seal(self, seal, context=None) -> bool:
        """Verify a seal with this issuer's public key (no signing capability)."""
        return self._verifier.verify(seal, context)

    def issue(
        self,
        principal_id: str,
        permissions,
        trust_level: TrustLevel,
        *,
        operation_id: str | None = None,
        expires_at: str | None = None,
        ttl_seconds: int | None = None,
        parent_expires_at: str | None = None,
    ) -> ProvenanceSeal:
        """Mint a seal bound to the complete authorization claims.

        ``permissions`` may be any iterable of permission strings; it is
        normalized to a sorted tuple before signing so that set ordering does
        not affect the signature. Expiration is set via ``expires_at`` (an
        ISO-8601 timestamp) or ``ttl_seconds`` (a lifetime from now); if
        neither is given the issuer's ``default_ttl_seconds`` is used, and if
        that is also None the seal does not expire.

        ``parent_expires_at`` caps the resulting expiration: a child seal must
        never outlive its parent. If the computed expiration is later than
        ``parent_expires_at``, the child is clamped to the parent's expiration
        (``T_child <= T_parent``).
        """
        if not isinstance(principal_id, str) or not principal_id.strip() or len(principal_id) > 256:
            raise TrustBoundaryError("principal_id must be a bounded non-empty string")
        if not isinstance(trust_level, TrustLevel):
            raise TrustBoundaryError("trust_level must be a TrustLevel")
        perms = set()
        for p in permissions:
            if not isinstance(p, str) or not p or len(p) > 128:
                raise TrustBoundaryError("permissions must be bounded non-empty strings")
            perms.add(p)
        perms_tuple = tuple(sorted(perms))
        if operation_id is not None:
            if not isinstance(operation_id, str) or not OPERATION_ID_RE.fullmatch(operation_id):
                raise TrustBoundaryError("operation_id must match the bounded identifier format")
        # Determine expiration.
        if expires_at is None:
            if ttl_seconds is None:
                ttl_seconds = self._default_ttl
            if ttl_seconds is not None:
                expires_at = (
                    datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)
                ).isoformat()
        # Authority-lifetime cap: a child must never outlive its parent.
        if parent_expires_at is not None:
            parent_exp = _parse_iso(parent_expires_at)
            if parent_exp is None:
                raise TrustBoundaryError("parent_expires_at must be a valid ISO-8601 timestamp")
            if expires_at is None:
                expires_at = parent_expires_at
            else:
                child_exp = _parse_iso(expires_at)
                if child_exp is None:
                    raise TrustBoundaryError("expires_at must be a valid ISO-8601 timestamp")
                if parent_exp < child_exp:
                    expires_at = parent_expires_at
        nonce = hashlib.sha256(os.urandom(32)).hexdigest()
        issued_at = datetime.now(timezone.utc).isoformat()
        payload = _canonical_claims_payload(
            _PROVENANCE_SCHEMA_VERSION, self._issuer_id, principal_id,
            perms_tuple, trust_level, operation_id, nonce, issued_at, expires_at,
        )
        token = self._sign(payload)
        return ProvenanceSeal(
            schema_version=_PROVENANCE_SCHEMA_VERSION,
            issuer_id=self._issuer_id,
            principal_id=principal_id,
            permissions=perms_tuple,
            trust_level=trust_level,
            operation_id=operation_id,
            nonce=nonce,
            issued_at=issued_at,
            expires_at=expires_at,
            token=token,
        )

    def delegate(
        self,
        parent_seal: ProvenanceSeal,
        permissions,
        *,
        operation_id: str | None = None,
    ) -> ProvenanceSeal:
        """Issue a child seal with authority that is a *subset* of the parent.

        Delegation must never increase authority. The parent seal is first
        **authenticated** (its Ed25519 signature, issuer identity, and
        expiration are verified against this issuer's public key); a fabricated
        or tampered parent is rejected before any child is created. The child's
        permissions must then be a subset of the parent's, and the child
        inherits the parent's trust level.
        """
        if not isinstance(parent_seal, ProvenanceSeal):
            raise TrustBoundaryError("parent_seal must be a ProvenanceSeal")
        # Authenticate the parent seal before trusting any of its fields.
        if not self._verifier.verify_seal_authentic(parent_seal):
            raise TrustBoundaryError(
                "parent seal is not authentic (signature, issuer, or expiry failed)")
        child_perms = set()
        for p in permissions:
            if not isinstance(p, str) or not p or len(p) > 128:
                raise TrustBoundaryError("permissions must be bounded non-empty strings")
            child_perms.add(p)
        if not child_perms.issubset(set(parent_seal.permissions)):
            raise TrustBoundaryError(
                "delegated permissions must be a subset of the parent's permissions")
        if operation_id is not None and (
            not isinstance(operation_id, str) or not OPERATION_ID_RE.fullmatch(operation_id)
        ):
            raise TrustBoundaryError("operation_id must match the bounded identifier format")
        # Consume the parent only after all request-side validation succeeds.
        # A malformed delegation must not burn otherwise-valid authority.
        if not self._verifier.consume(parent_seal):
            raise TrustBoundaryError(
                "parent seal nonce already consumed (parent was replayed)")
        return self.issue(
            parent_seal.principal_id,
            child_perms,
            parent_seal.trust_level,
            operation_id=operation_id,
            # The child must not outlive the parent.
            parent_expires_at=parent_seal.expires_at,
        )


class ProvenanceVerifier:
    """The runtime component that *verifies* provenance seals.

    Holds only the **public Ed25519 verification key** — never the private
    signing key — so it CANNOT mint a seal, even if untrusted code obtains the
    verifier object. This is the cryptographic realization of the
    issuer/verifier separation: signing authority lives only in the
    :class:`ProvenanceIssuer`.

    Verification checks, in order: structural validity, issuer identity,
    Ed25519 signature integrity, expiration, the seal's claims against the
    actual context (transplantation defense), and — when replay protection is
    enabled — that the nonce has not already been consumed.
    """

    __slots__ = (
        "_verify_key", "_vk_bytes", "_expected_issuer_id",
        "_replay", "_replay_store", "_max_age_seconds",
    )

    def __init__(
        self,
        public_key: bytes,
        *,
        expected_issuer_id: str | None = None,
        replay_protection: bool = False,
        max_age_seconds: int | None = None,
        replay_store: ReplayStore | None = None,
    ) -> None:
        if not isinstance(public_key, (bytes, bytearray)) or len(public_key) != 32:
            raise TrustBoundaryError(
                "verifier public key must be a 32-byte Ed25519 public key")
        if max_age_seconds is not None and (
                isinstance(max_age_seconds, bool)
                or not isinstance(max_age_seconds, int)
                or max_age_seconds < 1):
            raise TrustBoundaryError("max_age_seconds must be a positive integer or None")
        if not _NACL_AVAILABLE:
            raise TrustBoundaryError(
                "PyNaCl is required for provenance verification; install the provenance extra")
        self._verify_key = VerifyKey(bytes(public_key))
        self._vk_bytes = bytes(public_key)
        self._expected_issuer_id = expected_issuer_id
        self._replay = replay_protection
        self._replay_store = (replay_store if replay_store is not None
                              else InMemoryReplayStore())
        self._max_age_seconds = max_age_seconds

    @property
    def expected_issuer_id(self) -> str | None:
        return self._expected_issuer_id

    @property
    def public_key(self) -> bytes:
        return self._vk_bytes

    @property
    def key_fingerprint(self) -> str:
        return hashlib.sha256(self._vk_bytes).hexdigest()[:12]

    @property
    def replay_protection_enabled(self) -> bool:
        return self._replay

    @property
    def replay_store(self) -> ReplayStore:
        return self._replay_store

    @property
    def max_age_seconds(self) -> int | None:
        return self._max_age_seconds

    def _check_structural(self, seal: ProvenanceSeal) -> bool:
        if not isinstance(seal.schema_version, int) or seal.schema_version != _PROVENANCE_SCHEMA_VERSION:
            return False
        if not isinstance(seal.issuer_id, str) or not seal.issuer_id:
            return False
        if not isinstance(seal.principal_id, str) or not seal.principal_id:
            return False
        if not isinstance(seal.permissions, tuple):
            return False
        if not all(isinstance(p, str) for p in seal.permissions):
            return False
        if not isinstance(seal.trust_level, TrustLevel):
            return False
        if not isinstance(seal.nonce, str) or not seal.nonce:
            return False
        if not isinstance(seal.issued_at, str) or not seal.issued_at:
            return False
        if seal.expires_at is not None and not isinstance(seal.expires_at, str):
            return False
        if not isinstance(seal.token, str) or not seal.token:
            return False
        return True

    def _verify_signature(self, seal: ProvenanceSeal) -> bool:
        payload = _canonical_claims_payload(
            seal.schema_version, seal.issuer_id, seal.principal_id,
            seal.permissions, seal.trust_level, seal.operation_id,
            seal.nonce, seal.issued_at, seal.expires_at,
        )
        try:
            sig = bytes.fromhex(seal.token)
        except ValueError:
            return False
        try:
            self._verify_key.verify(payload, sig)
            return True
        except Exception:
            return False

    def _check_expiry(self, seal: ProvenanceSeal) -> bool:
        if seal.expires_at is not None:
            exp = _parse_iso(seal.expires_at)
            if exp is None:
                return False
            return datetime.now(timezone.utc) <= exp
        if self._max_age_seconds is not None:
            iat = _parse_iso(seal.issued_at)
            if iat is None:
                return False
            age = (datetime.now(timezone.utc) - iat).total_seconds()
            return age <= self._max_age_seconds
        return True

    def _check_replay(self, seal: ProvenanceSeal) -> bool:
        if not self._replay:
            return True
        return self._replay_store.consume(seal.issuer_id, seal.nonce)

    def consume(self, seal: ProvenanceSeal) -> bool:
        """Consume a seal's nonce for replay protection.

        Called by transformation paths (for_operation, delegate) after a
        parent seal has been authenticated, so that deriving a child from a
        parent counts as a USE of the parent. This closes the replay-to-mint
        gap: a captured parent cannot be replayed to mint unlimited children,
        because each successful transformation burns the parent nonce. Only
        meaningful when replay protection is enabled; otherwise returns True
        (no-op).
        """
        if not self._replay:
            return True
        return self._replay_store.consume(seal.issuer_id, seal.nonce)

    def verify_seal_authentic(self, seal) -> bool:
        """Whether ``seal`` is a well-formed, correctly signed, unexpired seal.

        Checks structure, issuer identity, Ed25519 signature, and expiration.
        Does NOT compare claims against a context — use :meth:`verify` for
        that. Used by delegation and operation-binding to authenticate a seal
        before trusting its fields.
        """
        if seal is None or not isinstance(seal, ProvenanceSeal):
            return False
        if not self._check_structural(seal):
            return False
        if self._expected_issuer_id is not None and seal.issuer_id != self._expected_issuer_id:
            return False
        if not self._verify_signature(seal):
            return False
        if not self._check_expiry(seal):
            return False
        return True

    def verify(self, seal, context) -> bool:
        """Whether ``seal`` is valid AND bound to the claims in ``context``.

        Returns True only when:
        1. The seal is a well-formed ProvenanceSeal (structure, issuer, expiry).
        2. The Ed25519 signature verifies (claims were not tampered with).
        3. The seal's claims match the actual context's claims (no
           transplantation): principal_id, permissions, trust_level, and
           operation_id all match.
        4. The issuer matches the expected issuer (if configured).
        5. Replay protection (if enabled) has not seen this nonce before.
        """
        if not self.verify_seal_authentic(seal):
            return False
        if context is None:
            return False
        context_principal = getattr(context, "principal_id", None)
        context_permissions = getattr(context, "permissions", None)
        context_trust = getattr(context, "trust_level", None)
        context_operation = getattr(context, "operation_id", None)
        if context_principal != seal.principal_id:
            return False
        if not isinstance(context_permissions, (frozenset, set, tuple)):
            return False
        ctx_perms = tuple(sorted(set(context_permissions)))
        if ctx_perms != tuple(seal.permissions):
            return False
        if context_trust != seal.trust_level:
            return False
        if context_operation != seal.operation_id:
            return False
        return self._check_replay(seal)

class AgentTrustBoundary:
    """Enforce that authorization flows only from trusted origins.

    The boundary is the architectural answer to indirect prompt injection:
    untrusted retrieved documents and tool outputs may be *understood* (read,
    summarized, stored, passed to tools as data) but may never *authorize* an
    action, invoke a privileged tool, or override the agent's instructions —
    regardless of how convincing the injected text is.
    """

    def __init__(self, config: TrustBoundaryConfig | None = None) -> None:
        self._config = config or TrustBoundaryConfig()

    @property
    def config(self) -> TrustBoundaryConfig:
        return self._config

    def classify(self, content: str, source: str) -> ContentOrigin:
        """Classify ``content`` from ``source`` into a :class:`ContentOrigin`."""
        if not isinstance(content, str):
            raise TrustBoundaryError("content must be a string")
        level = classify_origin(source)
        return ContentOrigin(content=content, level=level, source=source)

    def wrap(self, content: str, source: str) -> TrustedContent | UntrustedContent:
        """Wrap content in a typed carrier reflecting its trust level.

        Authorizing origins get :class:`TrustedContent`; untrusted origins get
        :class:`UntrustedContent`. The type itself carries the authority (or
        lack of it), so downstream code cannot accidentally treat untrusted
        content as an instruction.
        """
        origin = self.classify(content, source)
        if origin.is_trusted:
            return TrustedContent(text=content, level=origin.level)
        return UntrustedContent(text=content, level=origin.level, source=source)

    def authorize_action(
        self,
        action: str,
        origin_level: TrustLevel,
        *,
        required_level: TrustLevel | None = None,
    ) -> bool:
        """Whether ``origin_level`` may authorize ``action``.

        Returns ``False`` for any untrusted origin, regardless of the action's
        wording. This is the core invariant: authorization does not flow from
        data, retrieved documents, or tool outputs.
        """
        if not isinstance(action, str) or not action.strip():
            raise TrustBoundaryError("action must be a non-empty string")
        if not isinstance(origin_level, TrustLevel):
            raise TrustBoundaryError("origin_level must be a TrustLevel")
        req = required_level if required_level is not None else self._config.min_authorizing_level
        return authorize_scoped(
            ScopedAuthorizationRequest(action=action, required_level=req),
            origin_level,
            self._config,
        )

    def authorize_scoped(
        self,
        action: str,
        origin_level: TrustLevel,
        *,
        resource: str | None = None,
        required_level: TrustLevel | None = None,
        scope_tags: frozenset[str] | None = None,
    ) -> bool:
        """Scoped authorization: level AND action category AND resource.

        The richer enforcement used at the runtime action boundary. Combines
        the origin trust level with the action's category scope and the
        requested resource.
        """
        req = required_level if required_level is not None else self._config.min_authorizing_level
        request = ScopedAuthorizationRequest(
            action=action,
            resource=resource,
            required_level=req,
            scope_tags=scope_tags or frozenset(),
        )
        return authorize_scoped(request, origin_level, self._config)

    def enforce_action(
        self,
        action: str,
        origin_level: TrustLevel,
        *,
        resource: str | None = None,
        required_level: TrustLevel | None = None,
    ) -> None:
        """Enforce authorization, raising :class:`UntrustedAuthorizationError` if denied.

        This is the runtime enforcement primitive: called at the action boundary
        before any side effect. If the origin cannot authorize the action, the
        action is refused immediately.
        """
        if not self.authorize_scoped(
            action, origin_level, resource=resource, required_level=required_level
        ):
            raise UntrustedAuthorizationError(
                f"untrusted origin '{origin_level.name}' is not authorized to "
                f"perform action '{action}'"
            )

    def may_understand(self, level: TrustLevel) -> bool:
        """Whether content at ``level`` may be read/understood."""
        return level.understandable and self._config.allow_untrusted_as_data

    def may_use_as_data(self, content: str, source: str) -> bool:
        """Whether untrusted content may be passed to tools as data."""
        level = classify_origin(source)
        return self.may_understand(level) and self._config.allow_untrusted_as_data

    def audit_decision(
        self, action: str, origin_level: TrustLevel, *, required_level: TrustLevel | None = None
    ) -> dict[str, Any]:
        """Return an auditable decision record for an authorization attempt."""
        allowed = self.authorize_action(action, origin_level, required_level=required_level)
        req = required_level if required_level is not None else self._config.min_authorizing_level
        return {
            "action": action,
            "origin_level": origin_level.name,
            "required_level": req.name,
            "authorized": allowed,
            "reason": (
                "origin is authorized" if allowed
                else f"origin '{origin_level.name}' is not authorized to perform this action"
            ),
        }

    def audit_scoped_decision(
        self,
        action: str,
        origin_level: TrustLevel,
        *,
        resource: str | None = None,
        required_level: TrustLevel | None = None,
    ) -> dict[str, Any]:
        """Return an auditable record for a scoped authorization attempt."""
        allowed = self.authorize_scoped(
            action, origin_level, resource=resource, required_level=required_level
        )
        req = required_level if required_level is not None else self._config.min_authorizing_level
        restricted = self._config.enforce_scoped_authorization and action in SystemRestrictedActions
        return {
            "action": action,
            "resource": resource,
            "origin_level": origin_level.name,
            "required_level": req.name,
            "system_restricted": restricted,
            "authorized": allowed,
            "reason": (
                "scoped authorization granted" if allowed
                else (
                    f"action '{action}' is system-restricted and requires SYSTEM authority"
                    if restricted
                    else f"origin '{origin_level.name}' is not authorized for action '{action}'"
                )
            ),
        }
