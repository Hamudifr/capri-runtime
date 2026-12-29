"""Sensitive-data redaction for text before logging or transmission.

Grounded in the Notion "AI Capability & Repository Radar" signal "metadata
identity protection" and the "Capability Growth & Benchmarking" emphasis on
verification honesty. Capri logs work to Notion and GitHub and holds audit
reports; before any of that, secrets, credentials and personal data must be
scrubbed so no key material or identity metadata leaks into durable records.

The redactor applies a set of :class:`RedactionRule` patterns to text and
returns the scrubbed text together with a :class:`RedactionReport` describing
what was removed. Rules are deterministic (``re``), stdlib-only, and ordered.

Default rules cover common secret/PII shapes:

- cloud access keys (AWS AKIA/ASIA, GCP, Azure-style)
- generic API keys / tokens assigned to a variable (``api_key=...``)
- bearer tokens and JWTs
- private-key blocks
- password assignments
- US SSNs and credit-card numbers
- email addresses and IPv4 addresses (optional, identity metadata)

A "must-not-appear" guard lets a caller fail closed when a value that must
never be recorded is detected even after redaction.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass


class RedactionError(ValueError):
    """Raised when a redaction rule or report is malformed."""


def _text(value: object, field_name: str, maximum: int, *, empty: bool = False) -> str:
    if not isinstance(value, str):
        raise RedactionError(f"{field_name} must be a string")
    value = value.strip()
    if empty and not value:
        raise RedactionError(f"{field_name} must be non-empty")
    if len(value) > maximum:
        raise RedactionError(f"{field_name} exceeds {maximum} characters")
    return value


@dataclass(frozen=True, slots=True)
class RedactionRule:
    """One redaction rule: a compiled pattern and its replacement label.

    ``label`` is the token substituted in place of a match (for example
    ``"[REDACTED:aws_key]"``) and ``category`` groups matches in the report.
    """

    name: str
    pattern: str
    replacement: str
    category: str = "secret"

    def __post_init__(self) -> None:
        _text(self.name, "name", 64, empty=True)
        _text(self.pattern, "pattern", 400, empty=True)
        _text(self.replacement, "replacement", 64, empty=True)
        _text(self.category, "category", 64, empty=True)
        # Compile now to fail fast on a bad regex.
        try:
            re.compile(self.pattern)
        except re.error as exc:
            raise RedactionError(f"rule {self.name!r} has an invalid regex: {exc}") from exc


@dataclass(frozen=True, slots=True)
class RedactionReport:
    """A summary of what a redaction pass removed.

    ``redactions`` maps each rule name to how many times it fired;
    ``categories`` aggregates those counts by rule category (secret/pii/...)
    so callers can ask whether any PII, for example, was scrubbed.
    """

    redactions: dict[str, int]
    categories: dict[str, int]
    changed: bool

    def __post_init__(self) -> None:
        if type(self.changed) is not bool:
            raise RedactionError("changed must be a boolean")
        if not isinstance(self.redactions, dict) or not isinstance(self.categories, dict):
            raise RedactionError("redactions and categories must be dicts")
        for key, count in self.redactions.items():
            _text(key, "redactions key", 64, empty=True)
            if not isinstance(count, int) or count < 0:
                raise RedactionError("redaction counts must be non-negative integers")
        for key, count in self.categories.items():
            _text(key, "categories key", 64, empty=True)
            if not isinstance(count, int) or count < 0:
                raise RedactionError("category counts must be non-negative integers")

    @property
    def total(self) -> int:
        return sum(self.redactions.values())

    def has(self, category: str) -> bool:
        return self.categories.get(category, 0) > 0


@dataclass(frozen=True, slots=True)
class Redactor:
    """Applies an ordered set of redaction rules to text."""

    rules: tuple[RedactionRule, ...]

    def __post_init__(self) -> None:
        if type(self.rules) is not tuple:
            raise RedactionError("rules must be a tuple")
        rules = tuple(self.rules)
        for rule in rules:
            if type(rule) is not RedactionRule:
                raise RedactionError("each rule must be a RedactionRule")
        object.__setattr__(self, "rules", rules)

    def redact(self, text: str) -> tuple[str, RedactionReport]:
        """Return ``(redacted_text, report)`` after applying every rule.

        Rules are applied in order; each match is replaced with its rule's
        ``replacement`` label. The report counts replacements per rule name and
        sets ``changed`` when any replacement occurred.
        """
        if not isinstance(text, str):
            raise RedactionError("text must be a string")
        redactions: dict[str, int] = {}
        categories: dict[str, int] = {}
        result = text
        for rule in self.rules:
            result, count = re.subn(rule.pattern, rule.replacement, result)
            if count:
                redactions[rule.name] = count
                categories[rule.category] = categories.get(rule.category, 0) + count
        return result, RedactionReport(
            redactions=redactions, categories=categories, changed=bool(redactions),
        )


# --- Default rule set -------------------------------------------------------

_AWS_KEY = r"\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b"
_GCP_KEY = r"\bAIza[0-9A-Za-z_\-]{35}\b"
_AZURE_KEY = r"\b[0-9a-fA-F]{32}\b"  # generic hex token (azure-ish)
_ASSIGNED = r"(?i)\b(api[_-]?key|api[_-]?token|access[_-]?token|auth[_-]?token|" \
            r"secret[_-]?key|client[_-]?secret|password|passwd|pwd|token)\b" \
            r"\s*[:=]\s*[\"']?[A-Za-z0-9_\-./+]{6,}[\"']?"
_BEARER = r"(?i)\bbearer\s+[A-Za-z0-9_\-\.=]{8,}\b"
_JWT = r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b"
_PRIVATE_KEY = r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----" \
               r"[\s\S]*?-----END (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"
_SSN = r"\b\d{3}-\d{2}-\d{4}\b"
_CARD = r"\b(?:\d[ -]?){13,16}\b"
_EMAIL = r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
_IPV4 = r"\b(?:\d{1,3}\.){3}\d{1,3}\b"

DEFAULT_RULES: tuple[RedactionRule, ...] = (
    RedactionRule("aws_key", _AWS_KEY, "[REDACTED:aws_key]", "secret"),
    RedactionRule("gcp_key", _GCP_KEY, "[REDACTED:gcp_key]", "secret"),
    RedactionRule("hex_token", _AZURE_KEY, "[REDACTED:hex_token]", "secret"),
    RedactionRule("assigned_secret", _ASSIGNED, r"\1=[REDACTED:secret]", "secret"),
    RedactionRule("bearer_token", _BEARER, "[REDACTED:bearer]", "secret"),
    RedactionRule("jwt", _JWT, "[REDACTED:jwt]", "secret"),
    RedactionRule("private_key", _PRIVATE_KEY, "[REDACTED:private_key]", "secret"),
    RedactionRule("ssn", _SSN, "[REDACTED:ssn]", "pii"),
    RedactionRule("credit_card", _CARD, "[REDACTED:card]", "pii"),
    RedactionRule("email", _EMAIL, "[REDACTED:email]", "identity"),
    RedactionRule("ipv4", _IPV4, "[REDACTED:ip]", "identity"),
)


def default_redactor() -> Redactor:
    """A redactor with the standard secret/PII rule set."""
    return Redactor(rules=DEFAULT_RULES)


def redact(text: str, rules: Sequence[RedactionRule] = DEFAULT_RULES) -> tuple[str, RedactionReport]:
    """Convenience: redact ``text`` with ``rules`` in one call."""
    return Redactor(rules=tuple(rules)).redact(text)


def assert_no_secret(text: str, must_not_appear: Sequence[str]) -> None:
    """Fail closed if any forbidden literal remains in ``text``.

    Raises :class:`RedactionError` when a value that must never be recorded is
    still present after redaction. Use this to guarantee a secret did not leak.
    """
    for needle in must_not_appear:
        if not isinstance(needle, str) or not needle:
            raise RedactionError("must_not_appear entries must be non-empty strings")
        if needle in text:
            raise RedactionError(
                "forbidden value still present after redaction (not scrubbed)"
            )
