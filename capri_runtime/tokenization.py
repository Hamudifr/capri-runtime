"""Data tokenization (S112): token vaults, format-preserving
protection, masking, and re-identification risk.

A dependency-free reference model of the tokenization layer,
encoded as tested primitives (stdlib only) so it can be trained
against offline.

Covers:
- Tokenization: deterministic tokens mapped in a token vault
- Token vaults: secure mapping storage with access control
- Format-preserving protection: tokens that preserve the format of
  the original data (length, digit pattern)
- Masking: partial display masks for sensitive fields
- Re-identification risk: risk of re-linking tokenized data to
  identities
- Token lifecycle: issue, resolve, revoke, rotate
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass, field

__all__ = [
    "TokenizationError",
    "Token",
    "TokenVault",
    "TokenizationEngine",
    "TokenVerdict",
    "FormatSpec",
    "format_preserving_token",
    "MaskPolicy",
    "mask_value",
    "ReidentificationRisk",
    "evaluate_reidentification",
]


class TokenizationError(Exception):
    """Raised on invalid tokenization inputs."""


@dataclass
class Token:
    """A token representing sensitive data."""

    token: str
    value_hash: str          # hash of the original value
    created_at: float = 0.0


@dataclass
class TokenVault:
    """A secure token vault mapping tokens to value hashes."""

    master_key: str = ""
    mappings: dict[str, str] = field(default_factory=dict)
    revoked: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if not self.master_key:
            raise TokenizationError("vault requires a master key")

    def store(self, token: str, value_hash: str) -> None:
        self.mappings[token] = value_hash

    def resolve(self, token: str, expected_hash: str | None = None
                ) -> bool:
        """Resolve a token; optionally verify against the expected
        value hash."""
        if token in self.revoked or token not in self.mappings:
            return False
        if expected_hash is not None \
                and not hmac.compare_digest(
                    self.mappings[token], expected_hash):
            return False
        return True

    def revoke(self, token: str) -> None:
        self.revoked.add(token)

    def rotate(self, old_token: str, new_token: str) -> None:
        if old_token not in self.mappings:
            raise TokenizationError(f"unknown token: {old_token}")
        self.mappings[new_token] = self.mappings.pop(old_token)
        self.revoked.add(old_token)


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


@dataclass
class TokenizationEngine:
    """A tokenization engine over a vault."""

    vault: TokenVault

    def tokenize(self, value: str, now: float = 0.0) -> Token:
        """Tokenize a value: store the hash and return a fresh token."""
        token = secrets.token_hex(16)
        self.vault.store(token, _hash(value))
        return Token(token, _hash(value), now)

    def detokenize(self, token: str, value: str) -> bool:
        """Verify a token resolves to the given value."""
        return self.vault.resolve(token, _hash(value))


@dataclass
class TokenVerdict:
    """Result of a tokenization verdict."""

    valid: bool
    reason: str


@dataclass
class FormatSpec:
    """A format spec for a token: length and digit pattern."""

    length: int
    pattern: str = "D"      # D = digit, L = letter, X = alphanumeric

    def render(self, seed: str) -> str:
        """Render a deterministic format-preserving token from seed."""
        expanded = seed
        chars: list[str] = []
        index = 0
        while len(chars) < self.length:
            for ch in expanded:
                if len(chars) >= self.length:
                    break
                if self.pattern == "D":
                    chars.append(chr(48 + (ord(ch) % 10)))
                elif self.pattern == "L":
                    chars.append(chr(65 + (ord(ch) % 26)))
                else:
                    chars.append(chr(48 + (ord(ch) % 36)))
            index += 1
            expanded = expanded + hashlib.sha256(
                expanded.encode()).hexdigest()
        return "".join(chars)


def format_preserving_token(value: str, spec: FormatSpec) -> str:
    """Produce a format-preserving token for a value."""
    return spec.render(_hash(value))


@dataclass
class MaskPolicy:
    """A masking policy for a field."""

    name: str
    keep_prefix: int = 0
    keep_suffix: int = 0
    mask_char: str = "*"

    def mask(self, value: str) -> str:
        if not value:
            return value
        keep = self.keep_prefix + self.keep_suffix
        if keep >= len(value):
            return value
        middle = self.mask_char * (len(value) - keep)
        return value[:self.keep_prefix] + middle + value[len(value) - self.keep_suffix:]


def mask_value(value: str, policy: MaskPolicy) -> str:
    """Mask a value with a policy."""
    return policy.mask(value)


@dataclass
class ReidentificationRisk:
    """A re-identification risk assessment."""

    risk: float
    level: str
    factors: list[str] = field(default_factory=list)


def evaluate_reidentification(unique_values: int,
                              dataset_size: int,
                              quasi_identifiers: int = 0) -> ReidentificationRisk:
    """Evaluate re-identification risk.

    Risk grows with the number of quasi-identifiers and the ratio of
    unique values to dataset size (small datasets with unique values
    are easier to re-link).
    """
    factors: list[str] = []
    risk = 0.0
    if dataset_size > 0 and unique_values / dataset_size > 0.8:
        risk += 30.0
        factors.append("high-uniqueness-ratio")
    risk += min(quasi_identifiers * 15.0, 45.0)
    if quasi_identifiers:
        factors.append("quasi-identifiers")
    if dataset_size < 100:
        risk += 20.0
        factors.append("small-dataset")
    risk = min(risk, 100.0)
    if risk >= 70:
        level = "critical"
    elif risk >= 40:
        level = "high"
    elif risk >= 15:
        level = "medium"
    else:
        level = "low"
    return ReidentificationRisk(risk, level, factors)
