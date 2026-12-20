"""Host composition: record real usage + outcomes for the eval harness.

Nothing records by default and nothing reads the environment. A trusted
host explicitly constructs :class:`EvalRecorder` with a provider usage
journal, an outcomes file path, and its own agent identity, then:

- passes ``recorder.usage_observer`` to ``ToolOrchestrator`` so every
  provider response is journaled with host-bound agent/task attribution;
- wraps each unit of work in ``with recorder.task(task_id, task_type):``
  so the outcome (success/failure, task type, optional estimate) is
  persisted atomically when the task ends.

Fail-closed rules: usage observed outside an active task raises instead
of recording unattributed actuals; a duplicate outcome for a task raises
instead of overwriting history; recording failures propagate to the host
(orchestration already blocks tool execution when its usage observer
raises). Actual tokens come only from the provider journal; estimates
are host-supplied and labeled estimated downstream. Stdlib-only.
"""

from __future__ import annotations

import contextvars
import json
import os
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from .eval_journal import EvalJournalError, load_outcomes_json
from .orchestration import ProviderUsage
from .provider_usage_store import SQLiteProviderUsageJournal

_MAX_ID = 128


class EvalRecordingError(Exception):
    """Eval recording was misconfigured or could not be persisted."""


def _safe_id(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > _MAX_ID
        or value != value.strip()
        or any(ord(ch) < 0x20 for ch in value)
    ):
        raise EvalRecordingError(f"{name} must be a bounded non-empty string")
    return value


def _safe_estimate(value: object) -> Optional[int]:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise EvalRecordingError("tokens_estimated must be a non-negative int or None")
    return value


class EvalRecorder:
    """Explicit host-owned recorder; construction is the opt-in."""

    def __init__(
        self,
        journal: SQLiteProviderUsageJournal,
        outcomes_path: str | Path,
        *,
        agent_id: str,
    ) -> None:
        if type(journal) is not SQLiteProviderUsageJournal:
            raise EvalRecordingError("journal must be a SQLiteProviderUsageJournal")
        self._journal = journal
        self._agent_id = _safe_id(agent_id, "agent_id")
        path = Path(outcomes_path)
        if not path.parent.is_dir():
            raise EvalRecordingError("outcomes parent directory must exist")
        if path.is_symlink():
            raise EvalRecordingError("outcomes path must not be a symlink")
        self._outcomes_path = path
        self._lock = threading.Lock()
        self._active: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
            "capri_eval_active_task", default=None
        )

    @property
    def agent_id(self) -> str:
        return self._agent_id

    def usage_observer(
        self, session_id: str, principal_id: str, usage: ProviderUsage
    ) -> None:
        """ToolOrchestrator usage_observer; requires an active task."""
        task_id = self._active.get()
        if task_id is None:
            raise EvalRecordingError(
                "provider usage observed outside an active eval task; "
                "refusing unattributed recording"
            )
        self._journal.record_usage(
            session_id,
            principal_id,
            usage,
            agent_id=self._agent_id,
            task_id=task_id,
        )

    @contextmanager
    def task(
        self,
        task_id: str,
        task_type: str,
        *,
        tokens_estimated: Optional[int] = None,
        case_id: Optional[str] = None,
    ) -> Iterator[None]:
        """Record the outcome of one unit of work when it ends.

        Success is the absence of an exception. The outcome is written
        even when the body raises; a recording failure then chains onto
        the original error instead of hiding it.
        """
        task_id = _safe_id(task_id, "task_id")
        task_type = _safe_id(task_type, "task_type")
        estimate = _safe_estimate(tokens_estimated)
        case = _safe_id(case_id, "case_id") if case_id is not None else None
        if self._active.get() is not None:
            raise EvalRecordingError("nested eval tasks are not supported")
        token = self._active.set(task_id)
        try:
            yield
        except BaseException:
            self._active.reset(token)
            self.record_outcome(
                task_id, task_type, success=False, tokens_estimated=estimate, case_id=case
            )
            raise
        self._active.reset(token)
        self.record_outcome(
            task_id, task_type, success=True, tokens_estimated=estimate, case_id=case
        )

    def record_outcome(
        self,
        task_id: str,
        task_type: str,
        *,
        success: bool,
        tokens_estimated: Optional[int] = None,
        case_id: Optional[str] = None,
    ) -> None:
        """Persist one outcome atomically; duplicates fail closed."""
        task_id = _safe_id(task_id, "task_id")
        task_type = _safe_id(task_type, "task_type")
        if not isinstance(success, bool):
            raise EvalRecordingError("success must be a bool")
        estimate = _safe_estimate(tokens_estimated)
        outcome: dict[str, object] = {"success": success, "task_type": task_type, "agent_id": self._agent_id}
        if estimate is not None:
            outcome["tokens_estimated"] = estimate
        if case_id is not None:
            outcome["case_id"] = _safe_id(case_id, "case_id")
        with self._lock:
            outcomes: dict[str, dict] = {}
            if self._outcomes_path.is_file():
                try:
                    outcomes = load_outcomes_json(self._outcomes_path)
                except EvalJournalError as exc:
                    raise EvalRecordingError(str(exc)) from None
            if task_id in outcomes:
                raise EvalRecordingError(
                    f"outcome for task {task_id!r} already recorded; "
                    "refusing to overwrite history"
                )
            outcomes[task_id] = outcome
            self._write_outcomes(outcomes)

    def _write_outcomes(self, outcomes: dict[str, dict]) -> None:
        payload = json.dumps(outcomes, indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self._outcomes_path.parent),
            prefix=self._outcomes_path.name + ".",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self._outcomes_path)
        except OSError as exc:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise EvalRecordingError(
                f"outcomes could not be persisted: {exc}"
            ) from None
