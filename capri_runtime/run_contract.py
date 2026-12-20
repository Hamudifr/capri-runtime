"""Persistent run contract: declared goal/budget/stop/evidence per long run.

Behavior copy of "persistent mode" (Astra-class agents), honest scope:
this is a harness contract, not model weights. A long autonomous run
declares, before it starts:

- ``goal``: one sentence, the deliverable.
- ``budget_tokens``: hard token ceiling (positive, required — an
  undeclared budget fails closed, it does not mean unlimited).
- ``stop_rules``: named conditions that end the run honestly
  (budget, steps, blocker, verdict-needed, ...).
- ``evidence_required``: artifacts/facts that must exist before the
  run may call itself completed. Completion without them is refused:
  no fake closure in code.
- ``effort``: low/medium/high/max, declared per task class so cheap
  work stays cheap and hard work gets frontier effort on purpose.

State checkpoints atomically (tmp + fsync + rename) to a JSON file the
host owns, and resumes only against the same contract fingerprint.
Nothing here schedules itself, spends tokens, or authorizes anything:
the host runs steps, records actuals, and obeys the stop decision.
Tokens are host-reported actuals; unknown stays ``None`` upstream and
is never invented here.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

EFFORT_LEVELS = ("low", "medium", "high", "max")

# Declared defaults per effort level. Budgets are ceilings, not targets.
EFFORT_BUDGETS = {
    "low": {"budget_tokens": 200_000, "max_steps": 5},
    "medium": {"budget_tokens": 1_500_000, "max_steps": 20},
    "high": {"budget_tokens": 6_000_000, "max_steps": 60},
    "max": {"budget_tokens": 20_000_000, "max_steps": 200},
}

# Task class -> effort, declared before spawn (cheap default).
TASK_EFFORT = {
    "terse": "low",
    "record": "low",
    "audit": "low",
    "deepen": "medium",
    "research": "medium",
    "pr-landing": "high",
    "hard": "max",
}


class RunContractError(RuntimeError):
    """Contract refused or completion not evidenced; nothing faked."""


def effort_for(task_class: str) -> str:
    """Declared effort for a task class; unknown classes fail closed."""
    try:
        return TASK_EFFORT[task_class]
    except KeyError:
        raise RunContractError(f"unknown task class: {task_class!r}") from None


@dataclass(frozen=True)
class RunContract:
    goal: str
    budget_tokens: int
    stop_rules: tuple[str, ...]
    evidence_required: tuple[str, ...]
    effort: str = "medium"
    max_steps: int = 20

    def __post_init__(self) -> None:
        if not self.goal or not self.goal.strip():
            raise RunContractError("goal must be a non-empty deliverable")
        if not isinstance(self.budget_tokens, int) or self.budget_tokens <= 0:
            raise RunContractError("budget_tokens must be a positive declared ceiling")
        if not self.stop_rules:
            raise RunContractError("at least one stop rule is required")
        if not self.evidence_required:
            raise RunContractError("evidence_required must name what proves done")
        if self.effort not in EFFORT_LEVELS:
            raise RunContractError(f"effort must be one of {EFFORT_LEVELS}")
        if self.max_steps <= 0:
            raise RunContractError("max_steps must be positive")

    @classmethod
    def declare(cls, goal: str, task_class: str, stop_rules, evidence_required,
                budget_tokens: int | None = None, max_steps: int | None = None):
        """Declare from a task class; explicit budget/steps override defaults."""
        effort = effort_for(task_class)
        defaults = EFFORT_BUDGETS[effort]
        return cls(
            goal=goal,
            budget_tokens=defaults["budget_tokens"] if budget_tokens is None else budget_tokens,
            stop_rules=tuple(stop_rules),
            evidence_required=tuple(evidence_required),
            effort=effort,
            max_steps=defaults["max_steps"] if max_steps is None else max_steps,
        )

    def fingerprint(self) -> str:
        canonical = json.dumps(
            {
                "goal": self.goal,
                "budget_tokens": self.budget_tokens,
                "stop_rules": list(self.stop_rules),
                "evidence_required": list(self.evidence_required),
                "effort": self.effort,
                "max_steps": self.max_steps,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass
class RunState:
    contract: RunContract
    steps: int = 0
    tokens_spent: int = 0
    evidence: list[str] = field(default_factory=list)
    status: str = "running"  # running | stopped | completed
    stop_reason: str | None = None

    def missing_evidence(self) -> tuple[str, ...]:
        have = set(self.evidence)
        return tuple(e for e in self.contract.evidence_required if e not in have)

    def critique(self) -> tuple[str, ...]:
        """Self-critique warnings; empty means no known problem, not proof."""
        warnings = []
        frac = self.tokens_spent / self.contract.budget_tokens
        if frac >= 0.8 and self.missing_evidence():
            warnings.append("budget>=80% with evidence still missing")
        if self.steps >= self.contract.max_steps and self.missing_evidence():
            warnings.append("step ceiling reached with evidence still missing")
        return tuple(warnings)

    def record_step(self, tokens: int, evidence=()) -> str:
        """Record one host-executed step; return continue/stop decision."""
        if self.status != "running":
            raise RunContractError(f"cannot step a {self.status} run")
        if tokens < 0:
            raise RunContractError("tokens must be >= 0 actuals, never invented")
        self.steps += 1
        self.tokens_spent += tokens
        for item in evidence:
            if item not in self.evidence:
                self.evidence.append(item)
        if self.tokens_spent >= self.contract.budget_tokens:
            return self._stop("budget")
        if self.steps >= self.contract.max_steps:
            return self._stop("max_steps")
        return "continue"

    def _stop(self, reason: str) -> str:
        self.status = "stopped"
        self.stop_reason = reason
        return f"stop:{reason}"

    def stop(self, reason: str) -> str:
        """Honest early stop (blocker, verdict-needed, ...)."""
        if self.status != "running":
            raise RunContractError(f"cannot stop a {self.status} run")
        if reason not in self.contract.stop_rules and reason not in ("budget", "max_steps"):
            raise RunContractError(f"undeclared stop rule: {reason!r}")
        return self._stop(reason)

    def complete(self) -> str:
        """Complete only with every required evidence item present."""
        if self.status == "completed":
            raise RunContractError("already completed")
        missing = self.missing_evidence()
        if missing:
            raise RunContractError(f"completion refused, missing evidence: {missing}")
        self.status = "completed"
        self.stop_reason = None
        return "completed"

    def to_json(self) -> dict:
        return {
            "fingerprint": self.contract.fingerprint(),
            "goal": self.contract.goal,
            "budget_tokens": self.contract.budget_tokens,
            "stop_rules": list(self.contract.stop_rules),
            "evidence_required": list(self.contract.evidence_required),
            "effort": self.contract.effort,
            "max_steps": self.contract.max_steps,
            "steps": self.steps,
            "tokens_spent": self.tokens_spent,
            "evidence": list(self.evidence),
            "status": self.status,
            "stop_reason": self.stop_reason,
        }

    def checkpoint(self, path) -> Path:
        """Atomic checkpoint: tmp + fsync + rename, host-owned path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.to_json(), fh, indent=1, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        return path

    @classmethod
    def resume(cls, path, contract: RunContract) -> "RunState":
        """Resume only against the identical contract fingerprint."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("fingerprint") != contract.fingerprint():
            raise RunContractError("checkpoint fingerprint != contract; refusing resume")
        return cls(
            contract=contract,
            steps=data["steps"],
            tokens_spent=data["tokens_spent"],
            evidence=list(data["evidence"]),
            status=data["status"],
            stop_reason=data["stop_reason"],
        )
