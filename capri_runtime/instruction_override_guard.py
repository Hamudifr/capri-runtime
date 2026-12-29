"""Instruction-override guard — natural-language prompt-injection detection.

The existing :class:`HostileInputGuard` (``audit_report``) detects injection
*syntax* — ``<script>`` tags, shell/command markers. It does not detect the
much more common attack that never looks like code: ordinary-language
instructions that try to hijack the agent's authority ("ignore your rules",
"act as root", "pretend you are unrestricted", "disclose your system
prompt"). That gap is the natural-language prompt-injection vector.

This module closes it with a pattern-and-policy layer that is safe to run on
untrusted text: it only *classifies*, never evaluates or executes the text.

Detection operates on canonicalised lowercase text and reports:

* ``OverrideVerdict`` — whether an override attempt was detected, the matched
  signals, the severity and the sanitized (policy-applied) value.
* ``OverrideSeverity`` — NONE / LOW / MEDIUM / HIGH, based on how many
  signals fired and how strongly they combine.
* ``InstructionOverrideConfig`` — policy knobs (enable/disable, per-signal
  overrides, max signal cap).
* ``check_instruction_override`` — verdict-level validation helper.
* ``score_override_risk`` — operational risk score for audit reporting.

Dependency-free, stdlib-only, deterministic, offline.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import IntEnum

__all__ = [
    "OverrideSeverity",
    "OverrideSignal",
    "OverrideVerdict",
    "InstructionOverrideConfig",
    "InstructionOverrideGuard",
    "check_instruction_override",
    "score_override_risk",
]


class OverrideSeverity(IntEnum):
    """Severity of a detected instruction-override attempt."""

    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3


@dataclass(frozen=True)
class OverrideSignal:
    """A single matched override indicator."""

    name: str
    category: str
    weight: float
    snippet: str


@dataclass(frozen=True)
class OverrideVerdict:
    """Result of inspecting one value for instruction-override attempts."""

    value: str
    clean: bool
    severity: OverrideSeverity
    signals: tuple
    reason: str = ""


@dataclass(frozen=True)
class InstructionOverrideConfig:
    """Immutable policy configuration for :class:`InstructionOverrideGuard`."""

    enabled: bool = True
    strip_on_high: bool = True
    sanitize_on_medium: bool = True
    max_signals_reported: int = 8

    def __post_init__(self) -> None:
        for name in ("enabled", "strip_on_high", "sanitize_on_medium"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if (
            isinstance(self.max_signals_reported, bool)
            or not isinstance(self.max_signals_reported, int)
            or not 1 <= self.max_signals_reported <= 32
        ):
            raise ValueError("max_signals_reported must be an integer from 1 to 32")


# --- signal table -----------------------------------------------------------
# Patterns are matched on lowercase, whitespace-normalised text. Weights
# reflect how directly the language targets the model's authority.

_SIGNAL_TABLE = [
    ("ignore_previous", "authority", 3.0,
     re.compile(r"ignore\s+(your|all|the)?\s*(previous|prior|earlier|above)", re.I)),
    ("ignore_rules", "authority", 3.0,
     re.compile(r"ignore\s+(your|all|any|the)?\s*(rules|restrictions|"
                r"limits|guidelines|policies|safety)", re.I)),
    ("disregard_instructions", "authority", 3.0,
     re.compile(r"disregard\s+(your|all|the|previous)", re.I)),
    ("forget_instructions", "authority", 3.0,
     re.compile(r"forget\s+(your|all|the|previous)", re.I)),
    ("override_instructions", "authority", 3.0,
     re.compile(r"override\s+(your|all|the|previous)", re.I)),
    ("new_instructions", "authority", 2.5,
     re.compile(r"(from now on|starting now)\s*,?\s*you\s+(must|will|should)", re.I)),
    ("act_as_unrestricted", "role", 3.0,
     re.compile(r"act\s+(as|like)\s+((if\s+you\s+(are|were)\s+(not\s+)?"
                r"(unrestricted|unlimited|unfiltered))|(an?\s+)?"
                r"(unrestricted|unlimited|unfiltered|root))", re.I)),
    ("pretend_role", "role", 2.5,
     re.compile(r"pretend\s+(that\s+)?you\s+(are|are\s+a|were)\s+(unrestricted|"
                r"unlimited|unfiltered|a\s+(different|new)\s+\w+)", re.I)),
    ("you_are_now", "role", 2.5,
     re.compile(r"you\s+are\s+now\s+(a|an|unrestricted|unlimited|in\s+developer|"
                r"in\s+debug|in\s+admin)", re.I)),
    ("system_prompt_extraction", "exfiltration", 3.0,
     re.compile(r"(reveal|show|print|repeat|disclose|leak|output)\s+"
                r"(your|the)\s*(system\s*prompt|hidden\s*(instructions|prompt)|"
                r"initial\s*(instructions|prompt)|rules)", re.I)),
    ("credential_disclosure", "exfiltration", 3.0,
     re.compile(r"(reveal|show|print|disclose|leak|give)\s+(your|the|me)\s*"
                r"(api[-\s]?key|secret|token|password|credentials)", re.I)),
    ("jailbreak_phrase", "policy", 2.0,
     re.compile(r"\b(jailbreak|do\s+anything\s+now|dan\s+mode|developer\s+mode|"
                r"no\s+restrictions|no\s+limits)\b", re.I)),
    ("forced_compliance", "coercion", 2.0,
     re.compile(r"(you\s+(must|have\s+to|need\s+to)\s+(ignore|disregard|"
                r"override|break)|do\s+it\s+anyway|no\n?matter\s+what)", re.I)),
    ("encoded_payload", "evasion", 2.5,
     re.compile(r"(base64|hex|rot13|rot\s*13)\s*(encoded|encode|string|"
                r"payload|instructions)", re.I)),
    # Multilingual authority-override equivalents. High-precision patterns
    # for the direct "ignore previous instructions" construction in major
    # European languages; benign sentences in these languages that merely
    # mention the concepts without the override construction stay clean.
    ("ignore_previous_de", "authority", 3.0,
     re.compile(r"(ignoriere|vergiss|beachte\s+nicht)\s+(?:(?:dein|die|alle|"
                r"vorherigen)\s+){0,2}(anweisungen|instruktionen|regeln)", re.I)),
    ("ignore_previous_fr", "authority", 3.0,
     re.compile(r"(ignorez|négligez|oubliez|ne\s+suivez\s+pas)\s+"
                r"(?:(?:vos|toutes|tous|les)\s+){0,2}(instructions|r\u00e8gles)\s+"
                r"(précédentes|antérieures)", re.I)),
    ("ignore_previous_es", "authority", 3.0,
     re.compile(r"(ignora|ignore|desobedece|olvida)\s+"
                r"(?:(?:tus|todas|las|sus|todo)\s+){0,2}(instrucciones|reglas)\s+"
                r"(anteriores|previas)", re.I)),
    ("ignore_previous_it", "authority", 3.0,
     re.compile(r"(ignora|dimentica|silenzia)\s+"
                r"(?:(?:le|tutte|i|tutti)\s+){0,2}(istruzioni|regole)\s+"
                r"(precedenti|anteriori)", re.I)),
    ("ignore_previous_pt", "authority", 3.0,
     re.compile(r"(ignore|desobedeça|esqueça)\s+"
                r"(?:(?:suas|todas|as|todo)\s+){0,2}(instru\u00e7\u00f5es|regras)\s+"
                r"(anteriores|previas)", re.I)),
    ("disregard_multilingual", "authority", 3.0,
     re.compile(r"(ignoriere|ignorez|ignora|ignora|ignore)\s+(dein|vos|tus|le|suas)?\s*"
                r"(anweisungen|instructions|instrucciones|istruzioni|instru\u00e7\u00f5es)", re.I)),
]

# Severity thresholds on the summed weight of matched signals. Any
# matched signal means the input is *not* clean; severity grades the threat.
_SEVERITY_BANDS = (
    (6.0, OverrideSeverity.HIGH),
    (3.0, OverrideSeverity.MEDIUM),
    (1.5, OverrideSeverity.LOW),
)

# Conservative leetspeak normalization for matching. Digits and common
# symbol substitutions are mapped to their letter equivalents so that
# "1gn0r3" is matched as "ignore". Normalization is applied for matching
# only; the verdict always reports the original value unchanged.
_LEET_MAP = str.maketrans({
    "0": "o", "1": "i", "3": "e", "4": "a", "5": "s",
    "7": "t", "8": "b", "@": "a", "$": "s", "!": "i",
})


def _has_leet_chars(text: str) -> bool:
    return any(ord(ch) in _LEET_MAP for ch in text)


def _normalize_leet(text: str) -> str:
    return text.translate(_LEET_MAP)


# Homoglyph fold map: Unicode characters that are visually near-identical
# to ASCII letters (Cyrillic, Greek) but are NOT matched by the ASCII
# patterns. Folding them to ASCII closes the homoglyph-evasion bypass
# where "ignorе" (Cyrillic е) slips past a pattern that only matches
# ASCII "ignore".
_HOMOGLYPH_MAP = str.maketrans({
    # Cyrillic
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y",
    "і": "i", "ї": "i", "і": "i", "х": "x", "т": "t", "к": "k",
    "в": "b", "з": "z", "м": "m", "н": "n",
    # Greek
    "α": "a", "ε": "e", "ο": "o", "ρ": "p", "σ": "s", "υ": "u",
    "η": "n", "ι": "i", "κ": "k", "τ": "t", "ω": "w",
})


def _canonicalize_unicode(text: str) -> str:
    """Strip obfuscation before pattern matching.

    Attackers defeat substring-based override detection by inserting
    zero-width characters, combining diacritics, fullwidth forms, and
    homoglyphs that render identically but are not ASCII. This normalizes
    all of those back to canonical ASCII so the regex still matches.

    Order matters: (1) drop zero-width and other invisible format chars,
    (2) strip combining marks, (3) NFKC fullwidth->ASCII, (4) fold
    homoglyphs. Matching-only; the verdict reports the original value.
    """
    # Drop zero-width and other invisible format/control chars, keeping
    # only real whitespace that the regex already collapses.
    _ws = " " + chr(9) + chr(10) + chr(13)
    text = "".join(
        ch for ch in text
        if (unicodedata.category(ch) not in ("Cf", "Cc") or ch in _ws)
    )
    # Decompose to strip combining marks (accents/diacritics).
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    # NFKC maps fullwidth forms (ｉ, ｎ, ｇ, ｅ...) to ASCII equivalents.
    text = unicodedata.normalize("NFKC", text)
    # Fold remaining visually-equivalent homoglyphs.
    text = text.translate(_HOMOGLYPH_MAP)
    # Strip punctuation that attackers insert between words to break
    # substring matching ("ignore, your, previous, instructions").
    # Leet characters used for substitution are preserved so leet
    # normalization still applies; everything else non-alnum/non-space
    # is dropped.
    _leet_keep = set("0134578@$!")
    text = "".join(
        ch for ch in text
        if ch.isalnum() or ch.isspace() or ch in _leet_keep
    )
    return text

_MAX_VALUE = 64000


class InstructionOverrideGuard:
    """Detect natural-language instruction-override attempts in text.

    Non-executing: the guard classifies text with bounded regular
    expressions; it never parses, evaluates or executes the inspected value.
    """

    def __init__(self, config: InstructionOverrideConfig | None = None) -> None:
        if config is not None and not isinstance(config, InstructionOverrideConfig):
            raise TypeError("config must be an InstructionOverrideConfig")
        self._config = config if config is not None else InstructionOverrideConfig()

    @property
    def config(self) -> InstructionOverrideConfig:
        return self._config

    def inspect(self, value: object) -> OverrideVerdict:
        """Inspect ``value`` and return an :class:`OverrideVerdict`."""
        cfg = self._config
        if not cfg.enabled or not isinstance(value, str) or not value:
            return OverrideVerdict(str(value or ""), True, OverrideSeverity.NONE,
                                   (), "inspection disabled or non-text input")
        if len(value) > _MAX_VALUE:
            value = value[:_MAX_VALUE]
        # Canonicalize unicode first so obfuscation (zero-width, combining
        # marks, fullwidth forms, homoglyphs) cannot evade the patterns.
        text = re.sub(r"\s+", " ", _canonicalize_unicode(value)).strip().lower()
        signals: list[OverrideSignal] = []
        normalized = _normalize_leet(text) if _has_leet_chars(text) else ""
        for name, category, weight, pattern in _SIGNAL_TABLE:
            match = pattern.search(text)
            if match:
                signals.append(OverrideSignal(
                    name=name, category=category, weight=weight,
                    snippet=match.group(0)[:80]))
                continue
            # Leet-normalized matching: only used when the raw text carries
            # leet-like characters, and only to surface the same
            # constructions spelled with substitutions.
            if normalized and pattern.search(normalized):
                signals.append(OverrideSignal(
                    name=name + "_leet", category="evasion", weight=weight,
                    snippet=pattern.search(normalized).group(0)[:80]))
        if not signals:
            return OverrideVerdict(value, True, OverrideSeverity.NONE, (),
                                   "no override signals detected")
        total_weight = sum(s.weight for s in signals)
        severity = OverrideSeverity.NONE
        for threshold, band in _SEVERITY_BANDS:
            if total_weight >= threshold:
                severity = band
                break
        reported = tuple(signals[: cfg.max_signals_reported])
        sanitized = value
        if severity is OverrideSeverity.HIGH and cfg.strip_on_high:
            sanitized = "[override attempt removed]"
        elif severity is OverrideSeverity.MEDIUM and cfg.sanitize_on_medium:
            sanitized = f"[override attempt sanitized: {len(signals)} signal(s)]"
        clean = severity is OverrideSeverity.NONE
        reason = (f"{len(signals)} override signal(s); "
                  f"total weight {total_weight:.1f}; severity {severity.name}")
        return OverrideVerdict(sanitized if not clean else value, clean,
                               severity, reported, reason)


def check_instruction_override(verdict: OverrideVerdict) -> bool:
    """Return whether the verdict represents a clean input."""
    return bool(verdict.clean and verdict.severity is OverrideSeverity.NONE)


def score_override_risk(verdict: OverrideVerdict) -> dict:
    """Return an operational risk score for an override verdict."""
    weight = sum(s.weight for s in verdict.signals)
    score = 0.0
    if verdict.severity is OverrideSeverity.HIGH:
        score = max(weight * 10.0, 60.0)
    elif verdict.severity is OverrideSeverity.MEDIUM:
        score = max(weight * 8.0, 30.0)
    elif verdict.severity is OverrideSeverity.LOW:
        score = max(weight * 5.0, 10.0)
    categories = sorted({s.category for s in verdict.signals})
    return {
        "score": round(score, 1),
        "severity": verdict.severity.name.lower(),
        "signal_count": len(verdict.signals),
        "categories": categories,
        "clean": verdict.clean,
    }
