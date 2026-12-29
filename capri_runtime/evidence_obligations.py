"""Evidence obligations — explicit, fail-closed obligations on verification claims.

The verification stack answers "is this claim supported?" but it does not
make explicit *what evidence is required* to settle a claim, nor *what
evidence basis* may settle it. Verification-and-self-improvement frameworks
(arXiv 2610.10611) and evidence-gated claim admissibility (arXiv 2607.14890,
2611.34132) turn this into an explicit obligation: a claim carries the
obligations that settle it, and a gate admits the claim only when those
obligations are discharged.

An obligation is a triple ``(condition, basis, severity)``:

* ``condition``  — a checkable requirement. For a ``RECORD`` obligation it is
  the key of the evidence the agent recorded; for a ``WORLD`` obligation it
  describes the property of the delivered state that must hold.
* ``basis``      — the evidence basis that may settle it:
  ``RECORD`` (shown by the agent's own recorded evidence / tool calls) or
  ``WORLD`` (established against the delivered state, independently).
* ``severity``   — ``MUST`` (acceptance depends on it) or ``SHOULD``
  (advisory; tracked but does not block acceptance).

**The spoofing resistance is the basis distinction.** A ``WORLD`` obligation
can *never* be discharged by the agent's own record: it needs an independent
``world_check`` against the delivered state. Without one, a ``WORLD``
obligation is unmet (fail-closed). This is exactly the failure mode the
obligation prevents: an agent that promotes its own computation to ground
truth and "verifies" a falsehood. ``RECORD`` obligations, by contrast, are
legitimately settled by the recorded evidence.

**Fail-closed fold**: a verdict that is ``VERIFIED`` but has an unmet
``MUST`` obligation is folded down to ``PARTIAL`` with a problem note. The
gate only constrains - it never inflates a verdict. ``SHOULD`` obligations
and already-negative verdicts (``REFUTED``/``PARTIAL``/``UNVERIFIABLE``)
are left untouched.

Deterministic, offline, stdlib-only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


class EvidenceObligationError(ValueError):
    """Raised for invalid evidence-obligation inputs."""


# Evidence bases that may settle an obligation.
RECORD = "record"
WORLD = "world"
EVIDENCE_BASES = frozenset({RECORD, WORLD})

# Obligation severities.
MUST = "must"
SHOULD = "should"
OBLIGATION_SEVERITIES = frozenset({MUST, SHOULD})

_MAX_CONDITION = 200
_MAX_DESCRIPTION = 400
_MAX_OBLIGATIONS = 32


@dataclass(frozen=True, slots=True)
class EvidenceObligation:
    """One obligation a claim must discharge to be accepted."""

    condition: str
    basis: str
    severity: str = MUST
    description: str = ""

    def __post_init__(self) -> None:
        if type(self.condition) is not str or not self.condition.strip() or len(self.condition) > _MAX_CONDITION:
            raise EvidenceObligationError("condition must be a bounded non-empty string")
        if self.basis not in EVIDENCE_BASES:
            raise EvidenceObligationError("basis must be RECORD or WORLD")
        if self.severity not in OBLIGATION_SEVERITIES:
            raise EvidenceObligationError("severity must be MUST or SHOULD")
        if type(self.description) is not str or len(self.description) > _MAX_DESCRIPTION:
            raise EvidenceObligationError("description must be a bounded string")

    @property
    def is_must(self) -> bool:
        return self.severity == MUST


@dataclass(frozen=True, slots=True)
class ObligationSet:
    """A bounded, validated collection of obligations for a claim."""

    obligations: tuple[EvidenceObligation, ...]

    def __post_init__(self) -> None:
        if type(self.obligations) is not tuple:
            raise EvidenceObligationError("obligations must be a tuple")
        if len(self.obligations) > _MAX_OBLIGATIONS:
            raise EvidenceObligationError("too many obligations")
        for ob in self.obligations:
            if type(ob) is not EvidenceObligation:
                raise EvidenceObligationError("each obligation must be an EvidenceObligation")

    @property
    def empty(self) -> bool:
        return not self.obligations

    @property
    def must(self) -> tuple[EvidenceObligation, ...]:
        return tuple(ob for ob in self.obligations if ob.is_must)

    @property
    def should(self) -> tuple[EvidenceObligation, ...]:
        return tuple(ob for ob in self.obligations if not ob.is_must)


@dataclass(frozen=True, slots=True)
class ObligationDischarge:
    """The discharge outcome for a single obligation."""

    obligation: EvidenceObligation
    discharged: bool
    reason: str

    def __post_init__(self) -> None:
        if type(self.obligation) is not EvidenceObligation:
            raise EvidenceObligationError("obligation must be an EvidenceObligation")
        if not isinstance(self.discharged, bool):
            raise EvidenceObligationError("discharged must be a boolean")
        if type(self.reason) is not str or len(self.reason) > _MAX_DESCRIPTION:
            raise EvidenceObligationError("reason must be a bounded string")


@dataclass(frozen=True, slots=True)
class ObligationReport:
    """The result of checking a claim's obligations."""

    discharges: tuple[ObligationDischarge, ...]
    unmet_must: tuple[EvidenceObligation, ...]
    all_must_discharged: bool

    def __post_init__(self) -> None:
        if type(self.discharges) is not tuple:
            raise EvidenceObligationError("discharges must be a tuple")
        if type(self.unmet_must) is not tuple:
            raise EvidenceObligationError("unmet_must must be a tuple")
        if not isinstance(self.all_must_discharged, bool):
            raise EvidenceObligationError("all_must_discharged must be a boolean")
        for d in self.discharges:
            if type(d) is not ObligationDischarge:
                raise EvidenceObligationError("each discharge must be an ObligationDischarge")
        for ob in self.unmet_must:
            if type(ob) is not EvidenceObligation:
                raise EvidenceObligationError("each unmet must be an EvidenceObligation")

    @property
    def discharged_count(self) -> int:
        return sum(1 for d in self.discharges if d.discharged)


def check_obligations(
    obligations,
    *,
    record_evidence=None,
    world_check: Callable[[EvidenceObligation], bool] | None = None,
) -> ObligationReport:
    """Check a claim's obligations against the available evidence.

    * ``RECORD`` obligations are discharged iff ``record_evidence`` is a
      mapping containing a truthy value under the obligation's condition
      key. The agent's own recorded evidence legitimately settles them.
    * ``WORLD`` obligations are discharged iff ``world_check`` is provided
      AND returns True for the obligation. They can **never** be discharged
      by ``record_evidence`` alone - an independent check against the
      delivered state is required, or the obligation is unmet (fail-closed).

    Returns an :class:`ObligationReport`. ``all_must_discharged`` is True
    iff every ``MUST`` obligation is discharged.
    """
    ob_set = _coerce_obligations(obligations)
    record_evidence = record_evidence or {}
    if not hasattr(record_evidence, "get"):
        raise EvidenceObligationError("record_evidence must be a mapping")
    discharges: list[ObligationDischarge] = []
    for ob in ob_set.obligations:
        if ob.basis == RECORD:
            ok = bool(record_evidence.get(ob.condition))
            reason = "record evidence present" if ok else "record evidence missing"
        else:  # WORLD
            if world_check is None:
                ok = False
                reason = "no world-check supplied; world obligation cannot be settled by record"
            else:
                ok = bool(world_check(ob))
                reason = "world-check confirms" if ok else "world-check refutes"
        discharges.append(ObligationDischarge(obligation=ob, discharged=ok, reason=reason))
    unmet_must = tuple(ob for ob in ob_set.must if not _discharged_for(discharges, ob))
    return ObligationReport(
        discharges=tuple(discharges),
        unmet_must=unmet_must,
        all_must_discharged=not unmet_must,
    )


def _discharged_for(discharges, obligation) -> bool:
    for d in discharges:
        if d.obligation is obligation:
            return d.discharged
    return False


def _coerce_obligations(obligations) -> ObligationSet:
    if isinstance(obligations, ObligationSet):
        return obligations
    if obligations is None:
        return ObligationSet(())
    if isinstance(obligations, EvidenceObligation):
        return ObligationSet((obligations,))
    if isinstance(obligations, (list, tuple)):
        return ObligationSet(tuple(obligations))
    raise EvidenceObligationError(
        "obligations must be an ObligationSet, EvidenceObligation, or sequence")


__all__ = [
    "EvidenceObligationError",
    "EvidenceObligation",
    "ObligationSet",
    "ObligationDischarge",
    "ObligationReport",
    "check_obligations",
    "RECORD",
    "WORLD",
    "EVIDENCE_BASES",
    "MUST",
    "SHOULD",
    "OBLIGATION_SEVERITIES",
]
