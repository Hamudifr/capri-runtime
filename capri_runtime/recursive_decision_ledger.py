"""Recursive decision ledger core (S320).

Deterministic, offline, stdlib-only model of ECC's recursive-decision-ledger
skill: repeated rollouts ("Prime Gauss" style recursive prompting) with an
append-only decision ledger of trials, marks, coherence checks, and promotion
gates. It preserves the useful part (repeated trials, prior memory, fresh
information, explicit marks) and removes the unsafe part (pretending the loop
proves certainty): **recursive confidence never auto-approves a live trading,
deploy, or destructive action**.

The buildable core is the **ledger**: each rollout records candidates with
metric scores, a **coherence mark** against the prior accepted winner, and a
**promotion gate**.

* ``Candidate`` holds an id and metric score.
* ``Rollout`` captures the rollout's candidates, the prior winner's score, the
  three coherence booleans (ensemble / recursive / latest match), and whether
  the live action was **explicitly approved**; its ``promoted`` property is true
  only when the top candidate beats the prior winner, all coherence marks hold,
  and live approval is present.
* ``DecisionLedger`` records rollouts in a bounded FIFO, tracks the **accepted
  winner**, and applies the gate so the winner only advances on a valid
  promotion - otherwise the reason is reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

__all__ = [
    "ACCEPT",
    "WATCH",
    "REJECT",
    "DECAY_WATCH",
    "NEEDS_REPLAY",
    "DECISION_MARKS",
    "Candidate",
    "Rollout",
    "DecisionLedger",
]

# Decision-mark constants carried by the ledger contract.
ACCEPT = "accept"
WATCH = "watch"
REJECT = "reject"
DECAY_WATCH = "decay_watch"
NEEDS_REPLAY = "needs_replay"

DECISION_MARKS = (ACCEPT, WATCH, REJECT, DECAY_WATCH, NEEDS_REPLAY)


@dataclass
class Candidate:
    """One candidate with its metric score."""

    id: str
    score: float


@dataclass
class Rollout:
    """One rollout: candidates, the prior winner's score, and the gate inputs.

    ``top_candidate`` is the highest-scoring candidate (id is the tie-break);
    ``beats_prior`` compares its score to the prior winner's score;
    ``coherence_holds`` is true only when all three coherence marks match; and
    ``promoted`` is true only when the rollout beats the prior winner, coherence
    holds, and the live action was explicitly approved.
    """

    rollout_id: str
    candidates: Tuple[Candidate, ...]
    prior_winner_score: float
    ensemble_match: bool
    recursive_match: bool
    latest_match: bool
    live_approved: bool

    @property
    def top_candidate(self) -> Optional[Candidate]:
        if not self.candidates:
            return None
        return max(self.candidates, key=lambda c: (c.score, c.id))

    @property
    def top_score(self) -> Optional[float]:
        top = self.top_candidate
        return top.score if top is not None else None

    @property
    def beats_prior(self) -> bool:
        return self.top_candidate is not None and self.top_score > self.prior_winner_score

    @property
    def coherence_holds(self) -> bool:
        return self.ensemble_match and self.recursive_match and self.latest_match

    @property
    def promoted(self) -> bool:
        return self.beats_prior and self.coherence_holds and self.live_approved


@dataclass
class DecisionLedger:
    """Append-only, bounded decision ledger that applies the promotion gate."""

    max_rollouts: int = 32
    rollouts: List[Rollout] = field(default_factory=list)
    _winner: Optional[Candidate] = None

    @property
    def winner(self) -> Optional[Candidate]:
        """The current accepted winner, or None before the first valid promotion."""
        return self._winner

    def __len__(self) -> int:
        return len(self.rollouts)

    def _gate_reason(self, rollout: "Rollout") -> str:
        if not rollout.beats_prior:
            return "does not beat the prior winner"
        if not rollout.coherence_holds:
            return "coherence mark failed"
        return "live action not approved"

    def record(self, rollout: Rollout) -> Dict[str, object]:
        """Record a rollout, apply the gate, and advance the winner if promoted.

        Stores an immutable copy of the rollout, evicts the oldest record when
        the FIFO exceeds ``max_rollouts``, and returns the gate result:
        ``{promoted, winner, reason}``. With no winner yet, a coherent,
        approved rollout with a top candidate establishes the baseline winner
        (the no-winner fallback - there is no prior to beat).
        """
        if not isinstance(rollout, Rollout):
            raise TypeError("record expects a Rollout")

        # Immutable view: store a fresh copy of the rollout's inputs.
        view = Rollout(
            rollout_id=rollout.rollout_id,
            candidates=tuple(Candidate(c.id, c.score) for c in rollout.candidates),
            prior_winner_score=rollout.prior_winner_score,
            ensemble_match=rollout.ensemble_match,
            recursive_match=rollout.recursive_match,
            latest_match=rollout.latest_match,
            live_approved=rollout.live_approved,
        )
        self.rollouts.append(view)
        if len(self.rollouts) > self.max_rollouts:
            self.rollouts.pop(0)

        if self._winner is None:
            # No-winner fallback: establish the baseline on coherence + approval.
            if (view.coherence_holds and view.live_approved
                    and view.top_candidate is not None):
                self._winner = view.top_candidate
                return {"promoted": True, "winner": self._winner,
                        "reason": "established baseline winner"}
            return {"promoted": False, "winner": None,
                    "reason": self._gate_reason(view)}

        if view.promoted:
            self._winner = view.top_candidate
            return {"promoted": True, "winner": self._winner,
                    "reason": "promoted"}

        return {"promoted": False, "winner": self._winner,
                "reason": self._gate_reason(view)}
