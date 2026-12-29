"""Test/development helpers for trust-provenance-sealed execution contexts.

After the provenance-integrity hardening (Phase 9), trust provenance is bound
to the complete authorization context (principal, permissions, trust level,
operation) by a host-only :class:`ProvenanceIssuer`, and verified at execution
time by a separate :class:`ProvenanceVerifier`. The executor honors a context's
``trust_level`` ONLY when a valid seal is present AND its claims match the
context exactly — a seal cannot be transplanted to a different principal,
permission set, or operation.

These helpers let trusted test fixtures produce properly sealed contexts (via
the issuer) and executors configured with the verifier, mirroring how the real
host runtime configures the two components. They are a development convenience,
NOT a production trust root — the issuer must never be passed to untrusted
code.
"""
from __future__ import annotations

try:
    from nacl.signing import SigningKey
except ImportError:  # PyNaCl optional (provenance extra)
    SigningKey = None

from .tools import ExecutionContext, ToolExecutor
from .trust_boundary import ProvenanceIssuer, ProvenanceVerifier, ReplayStore, TrustLevel

__all__ = ["make_authority", "trusted_context", "trusted_executor"]


def make_authority(
    *,
    issuer_id: str = "test-authority",
    enforce_lifecycle: bool = False,
    replay_store: ReplayStore | None = None,
) -> tuple[ProvenanceIssuer, ProvenanceVerifier]:
    """Create a matched issuer + verifier pair with a process-local Ed25519 keypair.

    The issuer holds the private signing key and mints seals; the verifier holds
    only the public verification key and checks them. The two form one trust
    root (the issuer's public key matches the verifier's). The issuer is
    host-only — never pass it to untrusted code or model-facing adapters.

    By default the pair is a plain test fixture (no default TTL, no replay
    protection). The production lifecycle policy is enforced separately by
    :func:`capri_runtime.tools.validate_provenance_configuration`. Pass
    ``enforce_lifecycle=True`` to obtain a policy-compliant pair (default TTL,
    replay protection, max seal age).
    """
    if SigningKey is None:
        raise RuntimeError("PyNaCl required for provenance test authority (install provenance extra)")
    signing_key = SigningKey.generate()
    private_seed = bytes(signing_key)
    public_key = bytes(signing_key.verify_key)
    if enforce_lifecycle:
        ttl = 3600
        issuer = ProvenanceIssuer(
            private_seed, issuer_id=issuer_id, default_ttl_seconds=ttl)
        verifier = ProvenanceVerifier(
            public_key, expected_issuer_id=issuer_id,
            replay_protection=True, max_age_seconds=ttl,
            replay_store=replay_store)
    else:
        issuer = ProvenanceIssuer(private_seed, issuer_id=issuer_id)
        verifier = ProvenanceVerifier(public_key, expected_issuer_id=issuer_id)
    return issuer, verifier


def trusted_context(
    principal_id: str,
    permissions,
    *,
    issuer: ProvenanceIssuer,
    trust_level: TrustLevel = TrustLevel.USER,
    operation_id: str | None = None,
) -> ExecutionContext:
    """Build a properly sealed (trusted) execution context.

    The trust provenance is established by the trusted ``issuer``, bound to the
    complete authorization claims. This is the only way to produce a context
    the executor will treat as authorizing.
    """
    seal = issuer.issue(principal_id, permissions, trust_level, operation_id=operation_id)
    return ExecutionContext(
        principal_id, frozenset(permissions), operation_id, trust_level, seal
    )


def trusted_executor(registry, audit_sink, *, verifier: ProvenanceVerifier, **kwargs):
    """Build a ToolExecutor configured with the provenance verifier.

    The executor receives the verifier (which can check but not mint seals),
    matching the production separation of issuance and verification.
    """
    return ToolExecutor(registry, audit_sink, provenance_verifier=verifier, **kwargs)
