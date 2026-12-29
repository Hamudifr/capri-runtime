"""Production host composition: binding + live authorization wired in (#324).

Composes the CAP-222/CAP-230 primitives (principal_binding) into the actual
connect/invocation paths instead of leaving them as standalone objects:

- connect(): authenticate the host credential FIRST (finding 1: no side
  effect before authentication), reject revoked/unregistered tokens via a
  host-supplied revocation check (finding 4), require an active
  principal-agent binding matching the authenticated principal (finding 5),
  then reserve the one-shot pending operation binding (finding 6).
- invoke(): re-authorize live at invocation time for every requested
  operation (never cached from connect), consume the pending operation
  exactly once, only then delegate to HostToolGateway.execute_batch.
- host_only(): registration, token issuance and ratification (findings 1-3)
  run only after the host credential authenticates to a host principal;
  the action callback is never called on failure, so no profile, token or
  signed decision is written by an unauthorized caller.

Arena AgentNetworkHost/SQLiteAgentNetwork distilled onto main adopting this
contract; findings 1-7 acceptance: tests/test_agent_network_324_acceptance.py.
Adversarial e2e: tests/test_host_composition_adversarial.py. Stdlib only,
no environment reads, no sockets, model output is never authority.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .principal_binding import (
    HOST_ONLY_OPERATIONS, BindingError, InvocationAuthorizer,
)


@dataclass(frozen=True)
class HostSession:
    principal_id: str
    agent_id: str
    operation_id: str


class HostComposition:
    """Host-owned wiring of authorizer + gateway. Constructed by the host."""

    def __init__(self, gateway, authorizer: InvocationAuthorizer, *,
                 authenticate: Callable[[Any], str | None],
                 host_principals=frozenset(),
                 token_revoked: Callable[[Any], bool] | None = None):
        if not callable(authenticate):
            raise BindingError("authenticate must be callable")
        if token_revoked is not None and not callable(token_revoked):
            raise BindingError("token_revoked must be callable")
        self._gateway = gateway
        self._authorizer = authorizer
        self._authenticate = authenticate
        self._host_principals = frozenset(host_principals)
        self._token_revoked = token_revoked

    def _principal(self, credential) -> str:
        try:
            principal = self._authenticate(credential)
        except Exception as exc:
            raise BindingError("host credential authentication failed") from exc
        if not principal or not isinstance(principal, str):
            raise BindingError("host credential authentication failed")
        return principal

    def _check_not_revoked(self, credential):
        """Live revocation check: connect, invoke and tool listing."""
        if self._token_revoked is None:
            return
        try:
            revoked = self._token_revoked(credential)
        except Exception as exc:
            raise BindingError("token revocation check failed") from exc
        if revoked is not False:
            raise BindingError("token is revoked or unregistered")

    def connect(self, credential, *, agent_id, operation_id, now=None):
        principal = self._principal(credential)  # authenticate first
        self._check_not_revoked(credential)
        binding = self._authorizer.registry.get(agent_id)
        import time
        now = time.time() if now is None else now
        if binding is None or not binding.active(now):
            raise BindingError("no active principal binding for agent")
        if binding.principal_id != principal:
            raise BindingError("principal does not match binding")
        self._authorizer.pending.reserve(operation_id, agent_id, now=now)
        return HostSession(principal, agent_id, operation_id)

    def invoke(self, session: HostSession, credential, requests, *,
               now=None):
        principal = self._principal(credential)
        self._check_not_revoked(credential)
        if principal != session.principal_id:
            raise BindingError("principal does not match session")
        requests = tuple(requests)
        if not requests:
            raise BindingError("no requests to invoke")
        self._authorizer.authorize_batch(
            principal_id=principal, agent_id=session.agent_id,
            operations=[r.name for r in requests],
            operation_id=session.operation_id, now=now)
        return self._gateway.execute_batch(
            credential, requests, operation_id=session.operation_id)

    def available_tools(self, session: HostSession, credential, *,
                        now=None):
        """List only tools this session may actually invoke.

        Listing is not authority (invoke() re-authorizes live), but it must
        not leak schemas the binding cannot use: the binding must still be
        owned by the session principal (a revoked-then-rebound agent must
        not serve the old session), and gateway results are filtered to
        binding scope with host-only operations removed even if a scope
        mistakenly contains one. Malformed gateway entries fail closed
        (dropped). ``now`` is injectable like connect()/invoke().
        """
        principal = self._principal(credential)
        self._check_not_revoked(credential)
        if principal != session.principal_id:
            raise BindingError("principal does not match session")
        binding = self._authorizer.registry.get(session.agent_id)
        import time
        now = time.time() if now is None else now
        if binding is None or not binding.active(now):
            raise BindingError("no active principal binding for agent")
        if binding.principal_id != principal or \
                binding.agent_id != session.agent_id:
            raise BindingError("principal does not match binding")
        tools = self._gateway.available_tools(
            credential, operation_id=session.operation_id)
        kept = []
        for tool in tools or ():
            name = tool if isinstance(tool, str) else getattr(
                tool, "name", None)
            if not isinstance(name, str) or not name:
                continue
            if name.strip().lower() in HOST_ONLY_OPERATIONS:
                continue
            if name not in binding.scopes:
                continue
            kept.append(tool)
        return tuple(kept)

    def host_only(self, operation, credential, action):
        """Findings 1-3: authenticate + host principal before any write."""
        if operation not in HOST_ONLY_OPERATIONS:
            raise BindingError("operation is not host-only")
        principal = self._principal(credential)
        if principal not in self._host_principals:
            raise BindingError("verified host principal required")
        return action(principal)
