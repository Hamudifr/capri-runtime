"""Principal-agent binding and live invocation authorization (CAP-222/CAP-230).

Host-composed, stdlib-only primitives for issue #324 findings 5-7:
- a host-owned registry binding an agent to exactly one principal, with
  scope, expiry, suspension and revocation;
- a live authorizer checked at invocation time (never cached from connect
  time), so revocation/suspension take effect immediately;
- one-shot, bounded, TTL-expiring pending operation bindings that reject
  operation-id collisions atomically and are consumed exactly once;
- a model-facing allowlist guard keeping host-only operations (registration,
  binding, consensus resolution, ratification) out of model tools.

Nothing here reads the environment, opens sockets, or self-authorizes: the
host constructs these objects and supplies verified principal/agent ids.
Model output is never authority. This module does not by itself close #324;
production host composition and adversarial end-to-end evidence remain owed.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

HOST_ONLY_OPERATIONS = frozenset({
    "register_agent", "bind_principal", "revoke_binding", "suspend_agent",
    "resolve_consensus", "ratify_decision", "issue_token",
    "mutate_voter_roster",
})


class BindingError(ValueError):
    """Fail-closed authorization/binding failure."""


@dataclass(frozen=True)
class PrincipalBinding:
    principal_id: str
    agent_id: str
    scopes: frozenset
    expires_at: float
    suspended: bool = False
    revoked: bool = False

    def active(self, now: float) -> bool:
        return not self.revoked and not self.suspended and now < self.expires_at


class PrincipalBindingRegistry:
    """Host-owned binding store. One active binding per agent."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_agent: dict = {}

    def bind(self, principal_id, agent_id, scopes, *, ttl_seconds, now=None):
        if not principal_id or not agent_id:
            raise BindingError("principal_id and agent_id are required")
        if ttl_seconds <= 0:
            raise BindingError("ttl_seconds must be positive")
        now = time.time() if now is None else now
        binding = PrincipalBinding(principal_id, agent_id,
                                   frozenset(scopes), now + ttl_seconds)
        with self._lock:
            existing = self._by_agent.get(agent_id)
            if existing and existing.active(now) and \
                    existing.principal_id != principal_id:
                raise BindingError("agent already bound to another principal")
            self._by_agent[agent_id] = binding
        return binding

    def _mutate(self, agent_id, **changes):
        with self._lock:
            current = self._by_agent.get(agent_id)
            if current is None:
                raise BindingError("no binding for agent")
            updated = PrincipalBinding(
                current.principal_id, current.agent_id, current.scopes,
                current.expires_at,
                suspended=changes.get("suspended", current.suspended),
                revoked=changes.get("revoked", current.revoked))
            self._by_agent[agent_id] = updated
            return updated

    def suspend(self, agent_id):
        return self._mutate(agent_id, suspended=True)

    def revoke(self, agent_id):
        return self._mutate(agent_id, revoked=True)

    def get(self, agent_id):
        with self._lock:
            return self._by_agent.get(agent_id)


class PendingOperationBindings:
    """One-shot bounded operation_id -> agent_id map (#324 finding 6)."""

    def __init__(self, *, max_entries=1024, ttl_seconds=300.0):
        if max_entries <= 0 or ttl_seconds <= 0:
            raise BindingError("bounds must be positive")
        self._max = max_entries
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._pending: dict = {}
        self._consumed: dict = {}  # op_id -> expiry; replay tombstones

    def _purge(self, now):
        expired = [k for k, (_, exp) in self._pending.items() if now >= exp]
        for k in expired:
            del self._pending[k]
        expired = [k for k, exp in self._consumed.items() if now >= exp]
        for k in expired:
            del self._consumed[k]

    def reserve(self, operation_id, agent_id, *, now=None):
        if not operation_id or not agent_id:
            raise BindingError("operation_id and agent_id are required")
        now = time.time() if now is None else now
        with self._lock:
            self._purge(now)
            if operation_id in self._pending:
                raise BindingError("operation_id already pending")
            if operation_id in self._consumed:
                raise BindingError("operation_id already consumed")
            if len(self._pending) + len(self._consumed) >= self._max:
                raise BindingError("pending binding capacity reached")
            self._pending[operation_id] = (agent_id, now + self._ttl)

    def consume(self, operation_id, agent_id, *, now=None):
        now = time.time() if now is None else now
        with self._lock:
            self._purge(now)
            entry = self._pending.get(operation_id)
            if entry is None:
                raise BindingError("no pending binding for operation")
            if entry[0] != agent_id:
                # Do not pop: a forged/mismatched attempt must not burn
                # the legitimate owner's pending operation.
                raise BindingError("operation bound to a different agent")
            del self._pending[operation_id]
            self._consumed[operation_id] = now + self._ttl

    def __len__(self):
        with self._lock:
            return len(self._pending)


@dataclass
class InvocationAuthorizer:
    """Live check at invocation time (CAP-230): binding + scope + allowlist."""

    registry: PrincipalBindingRegistry
    pending: PendingOperationBindings = field(
        default_factory=PendingOperationBindings)

    def _validate(self, *, principal_id, agent_id, operation, now):
        canonical = operation.strip().lower() \
            if isinstance(operation, str) else ""
        if canonical in HOST_ONLY_OPERATIONS:
            raise BindingError("host-only operation is not model-invocable")
        binding = self.registry.get(agent_id)
        if binding is None or not binding.active(now):
            raise BindingError("no active principal binding for agent")
        if binding.principal_id != principal_id:
            raise BindingError("principal does not match binding")
        if operation not in binding.scopes:
            raise BindingError("operation outside binding scope")
        return binding

    def authorize(self, *, principal_id, agent_id, operation,
                  operation_id=None, now=None):
        now = time.time() if now is None else now
        binding = self._validate(principal_id=principal_id,
                                 agent_id=agent_id, operation=operation,
                                 now=now)
        if operation_id is not None:
            self.pending.consume(operation_id, agent_id, now=now)
        return binding

    def authorize_batch(self, *, principal_id, agent_id, operations,
                        operation_id=None, now=None):
        """Validate every operation before consuming the one-shot op.

        A poisoned batch (one valid + one host-only/out-of-scope call)
        executes nothing and does not burn the legitimate pending op.
        """
        now = time.time() if now is None else now
        operations = tuple(operations)
        if not operations:
            raise BindingError("no operations to authorize")
        binding = None
        for operation in operations:
            binding = self._validate(principal_id=principal_id,
                                     agent_id=agent_id,
                                     operation=operation, now=now)
        if operation_id is not None:
            self.pending.consume(operation_id, agent_id, now=now)
        return binding


def assert_model_allowlist(operations) -> None:
    """Fail if a model-facing allowlist contains any host-only operation."""
    leaked = HOST_ONLY_OPERATIONS.intersection(
        op.strip().lower() for op in operations if isinstance(op, str))
    if leaked:
        raise BindingError(
            "host-only operations in model allowlist: " + ",".join(sorted(leaked)))
