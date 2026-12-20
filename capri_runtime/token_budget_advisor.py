"""Token budget advisor decision core (S360).

Deterministic, stdlib-only model of ECC's token-budget-advisor skill: offers a
choice of response depth (25%/50%/75%/100%) with token estimates before
answering, then answers at that level. The skill is an intercept-the-flow agent
procedure; the adoptable deterministic core is the **estimation and
depth-selection engine**:

* ``estimate_input_tokens`` - the canonical context-budget heuristics (prose:
  ``words x 1.3``; code-heavy/mixed: ``chars / 4``);
* ``classify_complexity`` - classifies a prompt into Simple/Medium/Medium-High/
  Complex/Creative with the skill's multiplier ranges;
* ``response_window`` - computes the min/max full-response token window
  (input_tokens x mult_min .. input_tokens x mult_max, capped at an output
  limit);
* ``level_tokens`` - the per-depth token estimate (25/50/75/100% of the
  window);
* ``parse_depth_signal`` - the shortcut table mapping a user's spoken/numbered
  depth signal to a level, including session-level "maintain silently";
* ``advisor_plan`` - the full Step 1-3 plan (estimate, classify, present).

Heuristic estimation only (~85-90% accuracy, +/-15%); no real tokenizer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Tuple

__all__ = [
    "COMPLEXITY_LEVELS",
    "DEPTH_LEVELS",
    "Complexity",
    "classify_complexity",
    "estimate_input_tokens",
    "response_window",
    "level_tokens",
    "parse_depth_signal",
    "AdvisorPlan",
    "advisor_plan",
]

# Complexity levels with their (mult_min, mult_max) response multipliers.
COMPLEXITY_LEVELS = {
    "simple": (3, 8),
    "medium": (8, 20),
    "medium_high": (10, 25),
    "complex": (15, 40),
    "creative": (10, 30),
}

# Depth levels (percent of the response window).
DEPTH_LEVELS = (25, 50, 75, 100)

_CODE_HINT_RE = re.compile(
    r"(```|def |class |import |function |=>|=>|{\s*$|};|//|#\s|`|"
    r"\b(code|snippet|function|class|api|endpoint|sql|regex)\b)",
    re.IGNORECASE,
)
_MULTIPART_RE = re.compile(
    r"\b(compare|comparison|vs\.?|versus|architecture|analyze|analysis|"
    r"multi-part|several|multiple|pros and cons|trade-offs?)\b",
    re.IGNORECASE,
)
_CREATIVE_RE = re.compile(
    r"\b(story|stories|essay|narrative|poem|poetry|creative|write a (story|essay|narrative|poem))\b",
    re.IGNORECASE,
)
_SIMPLE_RE = re.compile(
    r"^\s*(what is|what are|is |are |yes|no|define|meaning of)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Complexity:
    """A complexity classification with its multiplier range."""

    level: str
    mult_min: int
    mult_max: int


def classify_complexity(prompt: str) -> Complexity:
    """Classify a prompt into a complexity level with its multiplier range."""
    text = prompt.strip()
    if _CREATIVE_RE.search(text):
        lvl = "creative"
    elif _MULTIPART_RE.search(text):
        lvl = "complex"
    elif _CODE_HINT_RE.search(text):
        lvl = "medium_high"
    elif _SIMPLE_RE.match(text):
        lvl = "simple"
    else:
        lvl = "medium"
    mult_min, mult_max = COMPLEXITY_LEVELS[lvl]
    return Complexity(level=lvl, mult_min=mult_min, mult_max=mult_max)


def estimate_input_tokens(text: str) -> int:
    """Estimate input tokens using the canonical context-budget heuristics.

    Code-heavy/mixed content uses ``chars / 4``; prose uses ``words x 1.3``.
    Mixed content uses the dominant content type.
    """
    if _CODE_HINT_RE.search(text):
        return max(1, len(text) // 4)
    words = len(text.split())
    return max(1, int(words * 1.3))


def response_window(
    input_tokens: int,
    complexity: Complexity,
    output_limit: Optional[int] = None,
) -> Tuple[int, int]:
    """Compute the (min, max) full-response token window.

    ``input_tokens x mult_min .. input_tokens x mult_max``, capped at the
    model's configured output-token limit when provided.
    """
    lo = input_tokens * complexity.mult_min
    hi = input_tokens * complexity.mult_max
    if output_limit is not None and output_limit > 0:
        lo = min(lo, output_limit)
        hi = min(hi, output_limit)
    return lo, hi


def level_tokens(
    input_tokens: int,
    complexity: Complexity,
    depth_percent: int,
    output_limit: Optional[int] = None,
) -> int:
    """Estimate the response token count at a given depth percentage.

    ``min + (max - min) * (depth_percent / 100)``, where 100% maps to max.
    """
    if depth_percent not in DEPTH_LEVELS:
        raise ValueError(f"depth must be one of {DEPTH_LEVELS}")
    lo, hi = response_window(input_tokens, complexity, output_limit)
    if depth_percent == 100:
        return hi
    return lo + int((hi - lo) * (depth_percent / 100))


# Shortcut table: user signal -> depth percent.
_SHORTCUTS = {
    25: ("1", "25%", "short version", "brief answer", "tldr", "brief",
         "short", "essential", "respuesta corta", "versión corta", "version corta",
         "ahorrar tokens"),
    50: ("2", "50%", "moderate depth", "balanced answer", "moderate",
         "balanced", "responde al 50%", "50% depth"),
    75: ("3", "75%", "detailed answer", "thorough answer", "detailed",
         "thorough", "75% depth"),
    100: ("4", "100%", "exhaustive answer", "full deep dive", "exhaustive",
          "full", "100% depth"),
}


def parse_depth_signal(signal: str, session_level: Optional[int] = None) -> Optional[int]:
    """Map a user's depth signal to a depth percent, or None if unrecognized.

    If no explicit signal is given but a session level was set earlier, the
    session level is maintained silently (returned as-is).
    """
    text = signal.strip().lower()
    for percent, phrases in _SHORTCUTS.items():
        for phrase in phrases:
            if phrase in text:
                return percent
    if session_level is not None and session_level in DEPTH_LEVELS:
        return session_level
    return None


@dataclass(frozen=True)
class AdvisorPlan:
    """The full Step 1-3 advisor plan: estimate, classify, present."""

    input_tokens: int
    content_type: str
    complexity: str
    mult_min: int
    mult_max: int
    window_min: int
    window_max: int
    level_estimates: Tuple[Tuple[int, int], ...]

    def format_presentation(self, language: str = "en") -> str:
        """Format the Step 3 depth-choice block shown before answering."""
        lines = [
            "Analyzing your prompt...",
            "",
            f"Input: ~{self.input_tokens} tokens  |  Type: {self.content_type}  |  "
            f"Complexity: {self.complexity}  |  Language: {language}",
            "",
            "Choose your depth level:",
        ]
        names = {25: "Essential", 50: "Moderate", 75: "Detailed", 100: "Exhaustive"}
        for percent, tokens in self.level_estimates:
            lines.append(
                f"[{percent // 25}] {names[percent]} ({percent}%)  ->  ~{tokens} tokens"
            )
        lines.append("")
        lines.append("Precision: heuristic estimate ~85-90% accuracy (+/-15%).")
        return "\n".join(lines)


def advisor_plan(
    prompt: str,
    output_limit: Optional[int] = None,
    language: str = "en",
) -> AdvisorPlan:
    """Build the full Step 1-3 advisor plan for a prompt."""
    input_tokens = estimate_input_tokens(prompt)
    content_type = "code" if _CODE_HINT_RE.search(prompt) else "prose"
    complexity = classify_complexity(prompt)
    lo, hi = response_window(input_tokens, complexity, output_limit)
    estimates = tuple(
        (percent, level_tokens(input_tokens, complexity, percent, output_limit))
        for percent in DEPTH_LEVELS
    )
    return AdvisorPlan(
        input_tokens=input_tokens,
        content_type=content_type,
        complexity=complexity.level,
        mult_min=complexity.mult_min,
        mult_max=complexity.mult_max,
        window_min=lo,
        window_max=hi,
        level_estimates=estimates,
    )
