"""Hash-chained provenance ledger (implements Notion skill S18).

Skill S18 ("Build provenance and artifact trust boundaries", Delivery,
source-backed) prescribes modelling an artifact's provenance — subject,
builder, build definition, external parameters, resolved dependencies — and
defining a consumer verification policy for artifact digest, trusted builder
and expected source/build parameters, testing mismatches before accepting.

This module turns that into a **tamper-evident hash chain**: a
:class:`ProvenanceChain` is an ordered sequence of :class:`ProvenanceStep`
nodes where each step's digest is computed over its payload *and the previous
step's digest*. Changing, reordering, inserting or dropping any step breaks
the chain, so a consumer can verify the entire trace of a claim — from source
adapter through extraction, consolidation, verification and dispatch — with a
single recomputation.

It is the trust boundary that makes the whole Agent Intelligence stack
auditable end-to-end: a swarm result or proof claim can carry its
:class:`ProvenanceChain`, and :func:`verify_chain` confirms the trace is
intact. Deterministic, offline, stdlib-only. It verifies provenance; it does
not grant trust.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from capri_core.validation import contains_surrogate


class ProvenanceError(ValueError):
    """Provenance chain input or verification violates the bounded contract."""


_MAX_STEPS = 256
_MAX_NOTES = 500


def _canonical(value: object) -> str:
    """Serialize a step payload to a deterministic, bounded canonical string."""
    if value is None:
        payload = "null"
    elif isinstance(value, (dict, list, tuple)):
        payload = json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            allow_nan=False,
        )
    else:
        payload = str(value)
    if len(payload) > 4000:
        raise ProvenanceError("step payload is too large")
    if contains_surrogate(payload):
        raise ProvenanceError("step payload contains invalid Unicode")
    return payload


def _text(value: object, field: str, maximum: int, *, empty: bool = False) -> str:
    if type(value) is not str or len(value) > maximum or (
        not empty and not value.strip()
    ):
        raise ProvenanceError(f"{field} is invalid")
    if contains_surrogate(value):
        raise ProvenanceError(f"{field} contains invalid Unicode")
    return value


def step_digest(prev_digest: str, payload: str) -> str:
    """Deterministic digest linking a step to the previous chain link."""
    blob = f"{prev_digest}\n{payload}".encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True, slots=True)
class ProvenanceStep:
    """One link in a provenance chain.

    ``digest`` binds this step's ``step_type``/``actor``/``payload`` to the
    previous step's ``prev_digest``; ``genesis`` marks the first step.
    """

    step_type: str
    actor: str
    payload: object
    digest: str
    prev_digest: str
    genesis: bool
    notes: str = ""

    def __post_init__(self) -> None:
        _text(self.step_type, "step_type", 64)
        _text(self.actor, "actor", 128)
        # payload is serialized via _canonical; validate it eagerly.
        _canonical(self.payload)
        _text(self.digest, "digest", 64)
        _text(self.prev_digest, "prev_digest", 64, empty=True)
        if type(self.genesis) is not bool:
            raise ProvenanceError("genesis must be a boolean")
        _text(self.notes, "notes", _MAX_NOTES, empty=True)


@dataclass(frozen=True, slots=True)
class ProvenanceChain:
    """An ordered, hash-linked provenance trace with a verifiable anchor."""

    steps: tuple[ProvenanceStep, ...]
    anchor_digest: str

    def __post_init__(self) -> None:
        if type(self.steps) is not tuple or not self.steps:
            raise ProvenanceError("chain must have at least one step")
        if len(self.steps) > _MAX_STEPS:
            raise ProvenanceError("chain exceeds the step limit")
        if any(type(s) is not ProvenanceStep for s in self.steps):
            raise ProvenanceError("chain contains an invalid step")
        _text(self.anchor_digest, "anchor_digest", 64)

    @property
    def length(self) -> int:
        return len(self.steps)

    def head_digest(self) -> str:
        """The digest of the final step — the chain's anchor."""
        return self.steps[-1].digest


def build_chain(steps) -> ProvenanceChain:
    """Assemble a provenance chain from ordered step inputs.

    Each input is a mapping with ``step_type``, ``actor`` and ``payload``
    (``notes`` optional). Digests are computed so that every step links to the
    previous one; the first step links to an empty genesis digest.
    """
    if type(steps) is not tuple and type(steps) is not list:
        raise ProvenanceError("steps must be a sequence")
    if len(steps) > _MAX_STEPS:
        raise ProvenanceError("chain exceeds the step limit")
    if not steps:
        raise ProvenanceError("chain requires at least one step")

    built: list[ProvenanceStep] = []
    prev = ""
    for index, item in enumerate(steps):
        if type(item) is not dict:
            raise ProvenanceError("each step must be a mapping")
        step_type = item.get("step_type")
        actor = item.get("actor")
        payload = item.get("payload")
        notes = item.get("notes", "")
        if not isinstance(step_type, str) or not step_type.strip():
            raise ProvenanceError(f"step {index} missing step_type")
        if not isinstance(actor, str) or not actor.strip():
            raise ProvenanceError(f"step {index} missing actor")
        canon = _canonical(payload)
        digest = step_digest(prev, f"{_text(step_type, 'step_type', 64)}\x1f{_text(actor, 'actor', 128)}\x1f{canon}")
        built.append(ProvenanceStep(
            step_type=step_type.strip(),
            actor=actor.strip(),
            payload=payload,
            digest=digest,
            prev_digest=prev,
            genesis=(index == 0),
            notes=notes if isinstance(notes, str) else "",
        ))
        prev = digest
    return ProvenanceChain(tuple(built), prev)


def verify_chain(chain: ProvenanceChain) -> bool:
    """Recompute the chain and confirm every link is intact.

    Returns True only if the chain is well-formed: genesis on the first step,
    each step's digest matches its payload + previous digest, and the anchor
    equals the final step's digest. Any tampering — changed payload, reordered
    or dropped step, wrong digest — returns False.
    """
    if not isinstance(chain, ProvenanceChain):
        raise ProvenanceError("chain must be a ProvenanceChain")
    prev = ""
    for index, step in enumerate(chain.steps):
        if step.genesis != (index == 0):
            return False
        if step.prev_digest != prev:
            return False
        canon = _canonical(step.payload)
        expected = step_digest(
            prev, f"{step.step_type}\x1f{step.actor}\x1f{canon}",
        )
        if step.digest != expected:
            return False
        prev = step.digest
    return prev == chain.anchor_digest


def tamper_check(chain: ProvenanceChain, *, index: int, payload: object) -> bool:
    """Return whether a step at ``index`` would still verify if its payload
    were replaced with ``payload`` (used to test mismatch rejection)."""
    if index < 0 or index >= chain.length:
        raise ProvenanceError("tamper index out of range")
    prev = "" if index == 0 else chain.steps[index - 1].digest
    canon = _canonical(payload)
    expected = step_digest(
        prev, f"{chain.steps[index].step_type}\x1f{chain.steps[index].actor}\x1f{canon}",
    )
    return expected == chain.steps[index].digest
