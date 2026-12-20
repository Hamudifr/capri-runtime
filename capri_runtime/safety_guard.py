"""Safety guard for destructive operations (S356).

Deterministic, stdlib-only model of ECC's safety-guard skill: guard against
destructive operations with three modes - **Careful** intercepts dangerous
commands (rm -rf, git push --force, DROP TABLE) for confirmation, **Freeze**
locks writes to one directory tree, and **Guard** combines both.

The buildable core is the **detection and scope-enforcement logic**, not the
advisory agent behavior:

* ``classify_command`` scans a shell command against the destructive-pattern
  catalog (rm -rf, git push --force, git reset --hard, DROP TABLE/DATABASE,
  docker system prune, kubectl delete, chmod 777, sudo rm, npm publish, and
  any --no-verify), returning a verdict (SAFE / CAUTION / DESTRUCTIVE) plus
  the matched patterns and a suggested safer alternative;
* ``FreezeScope`` enforces a write-allowed directory tree and ``allows_write``
  answers whether a target path may be written;
* ``guard_verdict`` combines Careful (destructive detection) and Freeze (write
  scope) into the unified Guard-mode decision.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass  # lint deviation from arena blob d4bf2e97: unused `field` import removed for pyflakes contract gate
from typing import List, Tuple

__all__ = [
    "DESTRUCTIVE_PATTERNS",
    "CommandVerdict",
    "classify_command",
    "FreezeScope",
    "guard_verdict",
    "GUARD_SAFE",
    "GUARD_DESTRUCTIVE",
    "GUARD_BLOCKED",
]

GUARD_SAFE = "safe"
GUARD_DESTRUCTIVE = "destructive"
GUARD_BLOCKED = "blocked"

# (label, compiled regex) destructive-command watchlist from the skill.
_DANGEROUS: List[Tuple[str, "re.Pattern[str]"]] = [
    ("rm_rf", re.compile(r"\brm\s+(-[a-zA-Z]*r[a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*r)\b")),
    ("rm_root", re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+(/|~|\.)\s*$")),
    ("git_push_force", re.compile(r"\bgit\s+push\s+(--force(?:-with-lease)?|-f)\b")),
    ("git_reset_hard", re.compile(r"\bgit\s+reset\s+--hard\b")),
    ("git_checkout_dot", re.compile(r"\bgit\s+checkout\s+\.(?=\s|$)")),
    ("drop_table", re.compile(r"\bDROP\s+TABLE\b", re.IGNORECASE)),
    ("drop_database", re.compile(r"\bDROP\s+DATABASE\b", re.IGNORECASE)),
    ("docker_prune", re.compile(r"\bdocker\s+system\s+prune\b")),
    ("kubectl_delete", re.compile(r"\bkubectl\s+delete\b")),
    ("chmod_777", re.compile(r"\bchmod\s+(-[a-zA-Z]*)?777\b")),
    ("sudo_rm", re.compile(r"\bsudo\s+rm\b")),
    ("npm_publish", re.compile(r"\bnpm\s+publish\b")),
    ("no_verify", re.compile(r"--no-verify\b")),
]

DESTRUCTIVE_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = tuple(_DANGEROUS)


@dataclass(frozen=True)
class CommandVerdict:
    """Result of classifying a shell command for destructiveness."""

    command: str
    level: str  # GUARD_SAFE / GUARD_DESTRUCTIVE
    matched: Tuple[str, ...]
    suggestion: str = ""

    @property
    def needs_confirmation(self) -> bool:
        return self.level == GUARD_DESTRUCTIVE


def classify_command(command: str) -> CommandVerdict:
    """Scan a shell command against the destructive-pattern catalog.

    Returns DESTRUCTIVE if any watchlist pattern matches, SAFE otherwise.
    The suggestion names a safer alternative for the highest-severity match.
    """
    matched = tuple(label for label, rx in _DANGEROUS if rx.search(command))
    if matched:
        # Suggest a safer alternative keyed on the first matched pattern.
        suggestions = {
            "rm_rf": "use a targeted rm without -rf, or review the paths first",
            "rm_root": "never rm -rf the root, home, or project dir; delete specific files",
            "git_push_force": "use a normal push, or --force-with-lease only when intentional",
            "git_reset_hard": "use git restore or stash instead of discarding via reset --hard",
            "git_checkout_dot": "use git restore . to discard changes explicitly",
            "drop_table": "drop tables only via a reviewed migration, never ad hoc",
            "drop_database": "drop databases only via a reviewed, backed-up procedure",
            "docker_prune": "prune selectively (docker container prune) instead of system prune",
            "kubectl_delete": "delete kubectl resources only after confirming the target",
            "chmod_777": "use a narrower permission (e.g. 755/644) instead of 777",
            "sudo_rm": "remove as a non-root user where possible; avoid sudo rm",
            "npm_publish": "publish intentionally with a pinned version, not by accident",
            "no_verify": "drop --no-verify so hooks still run",
        }
        return CommandVerdict(
            command=command,
            level=GUARD_DESTRUCTIVE,
            matched=matched,
            suggestion=suggestions.get(matched[0], "review the command and confirm"),
        )
    return CommandVerdict(command=command, level=GUARD_SAFE, matched=())


@dataclass
class FreezeScope:
    """A write-allowed directory tree (Freeze mode scope enforcement)."""

    allowed_root: str

    def allows_write(self, target: str) -> bool:
        """Return True if ``target`` is within the allowed directory tree."""
        root = os.path.abspath(self.allowed_root)
        path = os.path.abspath(target)
        return path == root or path.startswith(root + os.sep)


def guard_verdict(
    command: str = "",
    write_target: str = "",
    freeze: FreezeScope = None,
) -> str:
    """Combine Careful + Freeze into a unified Guard-mode decision.

    Returns one of the ``GUARD_*`` levels:

    * BLOCKED - the write target is outside the frozen scope (Freeze violated);
    * DESTRUCTIVE - the command matches a destructive pattern;
    * SAFE - no destructive command and no scope violation.
    """
    if freeze is not None and write_target and not freeze.allows_write(write_target):
        return GUARD_BLOCKED
    verdict = classify_command(command)
    if verdict.level == GUARD_DESTRUCTIVE:
        return GUARD_DESTRUCTIVE
    return GUARD_SAFE
