"""Shared canonical JSON serialization for Capri integrity modules.

Eight Capri modules each reimplemented the same deterministic JSON serialization
(``json.dumps(..., ensure_ascii=False, sort_keys=True, separators=(",", ":"),
allow_nan=False)``) but with subtle, undocumented divergences — differing return
types (``bytes`` vs ``str``), differing error handling, and — most importantly —
``provenance.py`` serializing scalars via ``str(value)`` so a boolean became
``"True"`` instead of canonical ``"true"``. Such divergence means two modules
hashing the "same" payload could produce different digests, silently breaking
cross-module integrity checks.

This module is the single canonical reference. All Capri integrity modules
(ledger, action capsule, execution evidence, provider usage, worker registry,
strategy evidence, provenance, tools) should serialize through it so that a
value has exactly one canonical form everywhere.

The contract is deliberately explicit:

* Deterministic: keys sorted, compact separators, non-ASCII preserved, NaN/
  Infinity rejected.
* Correct scalars: ``None``/``True``/``False``/numbers/strings serialize via
  ``json.dumps`` (not ``str``), so ``True`` is ``"true"`` everywhere.
* Two return conventions: ``str`` by default, or ``bytes`` via ``as_bytes``.
* A dedicated ``CanonicalJsonError`` for any non-serializable / non-finite /
  surrogate input, so callers can catch one type instead of ``TypeError`` /
  ``ValueError`` / ``UnicodeEncodeError`` varying per module.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .validation import contains_surrogate

__all__ = [
    "CanonicalJsonError",
    "canonical_json",
    "canonical_json_bytes",
    "content_digest",
]


class CanonicalJsonError(ValueError):
    """Raised when a value cannot be canonically serialized as JSON."""


def canonical_json(value: Any, *, as_bytes: bool = False) -> str | bytes:
    """Serialize ``value`` to its deterministic canonical JSON form.

    Returns a ``str``, or ``bytes`` (UTF-8) when ``as_bytes`` is true. Raises
    ``CanonicalJsonError`` for values that are not JSON-serializable, contain
    non-finite numbers (NaN/Infinity), or contain lone surrogates.
    """
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError, UnicodeEncodeError, RecursionError) as exc:
        raise CanonicalJsonError(
            f"value is not canonically JSON-serializable: {exc}"
        ) from None

    if contains_surrogate(encoded):
        raise CanonicalJsonError("canonical JSON contains a lone surrogate")

    if as_bytes:
        return encoded.encode("utf-8", errors="strict")
    return encoded


def canonical_json_bytes(value: Any) -> bytes:
    """Convenience wrapper returning the canonical form as UTF-8 ``bytes``."""
    return canonical_json(value, as_bytes=True)


def content_digest(value: Any) -> str:
    """Return the SHA-256 hex digest of ``value``'s canonical JSON form.

    The single content-addressing primitive for Capri integrity modules: every
    module that hashes a canonical payload (ledger, action capsule, execution
    evidence, ...) should use this so the same value always yields the same
    digest everywhere. Raises ``CanonicalJsonError`` if ``value`` is not
    canonically serializable.
    """
    return hashlib.sha256(canonical_json(value, as_bytes=True)).hexdigest()
