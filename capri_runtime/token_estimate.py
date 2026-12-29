"""Deterministic, conservative token estimation for pre-execution reservation.

This is an estimator, not a tokenizer: it never claims provider-exact counts.
Actuals always come from provider usage telemetry. The estimate is
intentionally conservative (chars/4 ceiling plus per-message overhead) so
budget reservations fail closed rather than under-reserving.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

_MAX_TEXT_CHARS = 16_777_216
_MESSAGE_OVERHEAD_TOKENS = 4


class TokenEstimateError(ValueError):
    """Token estimation input is invalid."""


def estimate_text_tokens(text: str) -> int:
    if type(text) is not str or len(text) > _MAX_TEXT_CHARS:
        raise TokenEstimateError("text must be bounded str")
    if not text:
        return 0
    return -(-len(text) // 4)


def estimate_messages_tokens(messages: Iterable[Mapping[str, Any]]) -> int:
    total = 0
    count = 0
    for message in messages:
        count += 1
        if count > 100_000 or not isinstance(message, Mapping):
            raise TokenEstimateError("messages must be a bounded iterable of mappings")
        content = message.get("content")
        if type(content) is str:
            total += estimate_text_tokens(content)
        elif isinstance(content, Iterable):
            for part in content:
                if isinstance(part, Mapping) and type(part.get("text")) is str:
                    total += estimate_text_tokens(part["text"])
        total += _MESSAGE_OVERHEAD_TOKENS
    return total
