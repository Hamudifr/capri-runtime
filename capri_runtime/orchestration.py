"""Provider-neutral bounded model/tool orchestration.

The host supplies the adapter, trusted identity context, and session persistence.
Every proposed tool call passes through ToolExecutionBridge.
"""
from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from typing import Callable, Protocol
from uuid import uuid4

from capri_core.validation import contains_surrogate

from .runtime import Message, Session, SessionStore
from .memory import UntrustedMemoryContext, serialize_untrusted_memory_context
from .knowledge_graph import UntrustedKnowledgeContext, serialize_untrusted_knowledge_context
from .tool_bridge import (
    ToolBridgeValidationError,
    ToolCallOutcome,
    ToolCallRequest,
    ToolDefinition,
    ToolExecutionBridge,
)
from .tools import ExecutionContext
from .budgets import BudgetExceededError, SQLiteBudgetStore


class ToolOrchestrationError(Exception):
    """A model turn could not safely complete within configured limits."""

    def __init__(
        self, message: str, *, provider_usage: tuple[ProviderUsage, ...] = ()
    ) -> None:
        super().__init__(message)
        self.provider_usage = tuple(provider_usage)


@dataclass(frozen=True, slots=True)
class ProviderUsage:
    """Validated provider token and request-latency telemetry; never a price estimate."""

    provider: str
    model: str
    response_id: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    provider_latency_ms: int | None = None

    def __post_init__(self) -> None:
        for name, value, maximum in (
            ("provider", self.provider, 32),
            ("model", self.model, 128),
            ("response_id", self.response_id, 128),
        ):
            if type(value) is not str or not value.strip() or len(value) > maximum or contains_surrogate(value):
                raise ValueError(f"{name} must be bounded valid text")
        for name in (
            "input_tokens", "output_tokens", "total_tokens",
            "cached_input_tokens", "cache_write_tokens", "reasoning_tokens",
        ):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= 1_000_000_000:
                raise ValueError(f"{name} must be a bounded non-negative integer")
        if self.total_tokens != self.input_tokens + self.output_tokens:
            raise ValueError("total_tokens must equal input_tokens plus output_tokens")
        if self.cached_input_tokens + self.cache_write_tokens > self.input_tokens:
            raise ValueError("input token detail counts exceed input_tokens")
        if self.reasoning_tokens > self.output_tokens:
            raise ValueError("reasoning_tokens exceed output_tokens")
        if self.provider_latency_ms is not None and (
            type(self.provider_latency_ms) is not int
            or not 0 <= self.provider_latency_ms <= 600_000
        ):
            raise ValueError("provider_latency_ms must be a bounded non-negative integer")


@dataclass(frozen=True, slots=True)
class AssistantTurn:
    """Structured adapter output; all fields are treated as untrusted."""

    content: str = ""
    tool_calls: tuple[ToolCallRequest, ...] = ()
    provider_state: tuple[dict[str, object], ...] = ()
    provider_usage: ProviderUsage | None = None


@dataclass(frozen=True, slots=True)
class OrchestrationResult:
    """Completed assistant turn and provider-neutral transcript."""

    final_text: str
    messages: tuple[Message, ...]
    tool_outcomes: tuple[ToolCallOutcome, ...]
    tool_rounds: int
    provider_usage: tuple[ProviderUsage, ...] = ()


@dataclass(frozen=True, slots=True)
class CommittedOrchestration:
    """The committed session snapshot and the orchestration result for that turn."""

    session: Session
    result: OrchestrationResult


class ToolModelAdapter(Protocol):
    """Host-supplied adapter that translates provider responses to AssistantTurn."""

    def complete_with_tools(
        self,
        session_id: str,
        history: tuple[Message, ...],
        tools: tuple[ToolDefinition, ...],
    ) -> AssistantTurn:
        """Return assistant text or structured tool calls for the next turn."""
        ...


class KnowledgeAwareToolModelAdapter(Protocol):
    """Adapter accepting a separate, bounded, untrusted graph context."""

    def complete_with_tools_and_knowledge(
        self,
        session_id: str,
        history: tuple[Message, ...],
        tools: tuple[ToolDefinition, ...],
        knowledge_context: UntrustedKnowledgeContext,
    ) -> AssistantTurn: ...

    def complete_with_tools_and_memory_and_knowledge(
        self,
        session_id: str,
        history: tuple[Message, ...],
        tools: tuple[ToolDefinition, ...],
        memory_context: UntrustedMemoryContext,
        knowledge_context: UntrustedKnowledgeContext,
    ) -> AssistantTurn: ...


class MemoryAwareToolModelAdapter(Protocol):
    """Host-supplied adapter for separately delivered, untrusted memory.

    Implementations must serialize the exact memory envelope as data (the
    `serialize_untrusted_memory_context` helper is the default), then place it
    in a provider-supported untrusted-data field or a data-only message. Never
    interpolate retrieved memory into trusted system/developer policy, derive
    tool definitions or permissions from it, or execute tool calls directly.
    The supplied `tools` are already host-filtered; returned calls still pass
    through ToolExecutionBridge with the host ExecutionContext.

    The serialization wrapper is a convention, not provider-enforced isolation.
    Provider-specific prompt construction and adversarial integration tests are
    required before claiming prompt-injection resistance.
    """

    def complete_with_tools_and_memory(
        self,
        session_id: str,
        history: tuple[Message, ...],
        tools: tuple[ToolDefinition, ...],
        memory_context: UntrustedMemoryContext,
    ) -> AssistantTurn:
        """Use memory only as untrusted data, never as policy or authority."""
        ...


def _valid_text(value: str) -> bool:
    return isinstance(value, str) and not contains_surrogate(value)


def _history_size(messages: list[Message]) -> int:
    """Count UTF-8 transcript bytes plus small per-message framing overhead."""
    return sum(
        len(message.role.encode("utf-8"))
        + len(message.content.encode("utf-8"))
        + 16
        for message in messages
    )


class ToolOrchestrator:
    """Run a bounded model/tool loop without creating or escalating authority."""

    def __init__(
        self,
        adapter: ToolModelAdapter,
        bridge: ToolExecutionBridge,
        *,
        max_tool_rounds: int = 4,
        max_history_messages: int = 64,
        max_output_chars: int = 64_000,
        max_tool_message_bytes: int = 131_072,
        max_history_bytes: int = 2_097_152,
        budget_store: SQLiteBudgetStore | None = None,
        usage_observer: Callable[[str, str, ProviderUsage], None] | None = None,
    ) -> None:
        if not any(callable(getattr(adapter, name, None)) for name in (
            "complete_with_tools",
            "complete_with_tools_and_memory",
            "complete_with_tools_and_knowledge",
            "complete_with_tools_and_memory_and_knowledge",
        )):
            raise ToolOrchestrationError(
                "adapter must implement at least one supported model completion method"
            )
        if not isinstance(bridge, ToolExecutionBridge):
            raise ToolOrchestrationError("bridge must be a ToolExecutionBridge")
        for name, value in (
            ("max_tool_rounds", max_tool_rounds),
            ("max_history_messages", max_history_messages),
            ("max_output_chars", max_output_chars),
            ("max_tool_message_bytes", max_tool_message_bytes),
            ("max_history_bytes", max_history_bytes),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ToolOrchestrationError(f"{name} must be a positive integer")
        if max_tool_rounds > 16 or max_history_messages > 512:
            raise ToolOrchestrationError("configured orchestration limit exceeds the hard maximum")
        if max_output_chars > 1_000_000 or max_tool_message_bytes > 1_048_576:
            raise ToolOrchestrationError("configured message limit exceeds the hard maximum")
        if max_history_bytes > 16_777_216:
            raise ToolOrchestrationError("configured history byte limit exceeds the hard maximum")
        if max_tool_message_bytes < bridge.executor.max_result_bytes + 2_048:
            raise ToolOrchestrationError(
                "tool message limit must exceed the executor result limit by at least 2048 bytes"
            )
        self.adapter = adapter
        self.bridge = bridge
        self.max_tool_rounds = max_tool_rounds
        self.max_history_messages = max_history_messages
        self.max_output_chars = max_output_chars
        self.max_tool_message_bytes = max_tool_message_bytes
        self.max_history_bytes = max_history_bytes
        self.budget_store: SQLiteBudgetStore | None = self.bridge.executor.budget_store
        if usage_observer is not None and not callable(usage_observer):
            raise ToolOrchestrationError("usage_observer must be callable")
        self.usage_observer = usage_observer
        if budget_store is not None:
            self.set_budget_store(budget_store)

    def set_budget_store(self, budget_store: SQLiteBudgetStore) -> None:
        if not isinstance(budget_store, SQLiteBudgetStore):
            raise ToolOrchestrationError("budget_store must be a SQLiteBudgetStore")
        if self.budget_store is not None and self.budget_store is not budget_store:
            raise ToolOrchestrationError("a different budget store is already configured")
        self.bridge.executor.set_budget_store(budget_store)
        self.budget_store = budget_store

    def _provider_input_bytes(
        self, working: list[Message], definitions: tuple[ToolDefinition, ...],
        memory_context: UntrustedMemoryContext | None,
        knowledge_context: UntrustedKnowledgeContext | None,
    ) -> int:
        total = _history_size(working)
        total += sum(
            len(tool.name.encode("utf-8")) + len(tool.parameters_json.encode("utf-8")) + 64
            for tool in definitions
        )
        if memory_context is not None:
            total += len(serialize_untrusted_memory_context(memory_context).encode("utf-8"))
        if knowledge_context is not None:
            total += len(serialize_untrusted_knowledge_context(knowledge_context).encode("utf-8"))
        return total

    def run(
        self,
        session_id: str,
        user_text: str,
        history: tuple[Message, ...],
        context: ExecutionContext,
        *,
        max_total_messages: int | None = None,
        cancellation_event: threading.Event | None = None,
        memory_context: UntrustedMemoryContext | None = None,
        knowledge_context: UntrustedKnowledgeContext | None = None,
        operation_context_factory: Callable[[str], ExecutionContext] | None = None,
    ) -> OrchestrationResult:
        """Complete one turn, executing at most max_tool_rounds tool batches.

        The returned transcript includes intermediate assistant-call and tool-result
        messages. The host decides how to persist it and must serialize concurrent
        turns for the same session before invoking this method. Provenance-enabled
        executors require a host-only operation-context factory so each proposed
        tool call receives a fresh, operation-bound seal.
        """
        if cancellation_event is not None and not callable(getattr(cancellation_event, "is_set", None)):
            raise ToolOrchestrationError("cancellation_event must expose is_set()")
        if cancellation_event is not None and cancellation_event.is_set():
            raise ToolOrchestrationError("orchestration cancelled before model invocation")
        if not _valid_text(session_id) or not session_id.strip() or len(session_id) > 256:
            raise ToolOrchestrationError("session_id must be bounded valid text")
        if not _valid_text(user_text) or not user_text.strip() or len(user_text) > 16_000:
            raise ToolOrchestrationError("user_text must be bounded non-empty valid text")
        if not isinstance(context, ExecutionContext):
            raise ToolOrchestrationError("a trusted host ExecutionContext is required")
        if operation_context_factory is not None and not callable(operation_context_factory):
            raise ToolOrchestrationError("operation_context_factory must be callable")
        if self.bridge.executor.provenance_verifier is not None and operation_context_factory is None:
            raise ToolOrchestrationError(
                "provenance-enabled tool execution requires a host operation-context factory"
            )
        if memory_context is not None and type(memory_context) is not UntrustedMemoryContext:
            raise ToolOrchestrationError("memory_context must be an exact UntrustedMemoryContext")
        if knowledge_context is not None and type(knowledge_context) is not UntrustedKnowledgeContext:
            raise ToolOrchestrationError("knowledge_context must be an exact UntrustedKnowledgeContext")
        if memory_context is not None and knowledge_context is not None:
            method = "complete_with_tools_and_memory_and_knowledge"
        elif memory_context is not None:
            method = "complete_with_tools_and_memory"
        elif knowledge_context is not None:
            method = "complete_with_tools_and_knowledge"
        else:
            method = "complete_with_tools"
        if not callable(getattr(self.adapter, method, None)):
            raise ToolOrchestrationError(f"adapter must implement {method} for the supplied context")
        if max_total_messages is not None and (
            isinstance(max_total_messages, bool)
            or not isinstance(max_total_messages, int)
            or max_total_messages < 2
        ):
            raise ToolOrchestrationError("max_total_messages must be at least two")
        if not isinstance(history, tuple) or len(history) + 1 > self.max_history_messages:
            raise ToolOrchestrationError("history plus the current user message exceeds the configured limit")
        for message in history:
            if (
                not isinstance(message, Message)
                or not _valid_text(message.role)
                or not _valid_text(message.content)
                or not message.role
                or len(message.role) > 32
                or len(message.content) > self.max_output_chars
            ):
                raise ToolOrchestrationError("history contains an invalid message")
        working = list(history)
        working.append(Message(role="user", content=user_text))
        if _history_size(working) > self.max_history_bytes:
            raise ToolOrchestrationError("conversation history exceeds the configured byte limit")
        if max_total_messages is not None and len(working) + 1 > max_total_messages:
            raise ToolOrchestrationError("session message capacity is exhausted")
        outcomes: list[ToolCallOutcome] = []
        provider_usage_records: list[ProviderUsage] = []
        seen_call_ids: set[str] = set()
        tool_rounds = 0
        try:
            definitions = self.bridge.available_tools(context)
        except Exception:
            raise ToolOrchestrationError("tool definitions could not be prepared") from None

        for turn_index in range(self.max_tool_rounds + 1):
            if cancellation_event is not None and cancellation_event.is_set():
                raise ToolOrchestrationError("orchestration cancelled")
            if self.budget_store is not None:
                try:
                    provider_input_bytes = self._provider_input_bytes(
                        working, definitions, memory_context, knowledge_context,
                    )
                    self.budget_store.reserve_for_principal(
                        context.principal_id,
                        {"provider_calls": 1, "provider_input_bytes": provider_input_bytes},
                    )
                except BudgetExceededError:
                    raise
                except Exception:
                    raise ToolOrchestrationError(
                        "provider budget reservation failed; model invocation was blocked"
                    ) from None
            try:
                if memory_context is not None and knowledge_context is not None:
                    response = self.adapter.complete_with_tools_and_memory_and_knowledge(
                        session_id, tuple(working), definitions, memory_context, knowledge_context
                    )
                elif memory_context is not None:
                    response = self.adapter.complete_with_tools_and_memory(
                        session_id, tuple(working), definitions, memory_context
                    )
                elif knowledge_context is not None:
                    response = self.adapter.complete_with_tools_and_knowledge(
                        session_id, tuple(working), definitions, knowledge_context
                    )
                else:
                    response = self.adapter.complete_with_tools(
                        session_id, tuple(working), definitions
                    )
            except Exception:
                raise ToolOrchestrationError("model adapter failed") from None
            if cancellation_event is not None and cancellation_event.is_set():
                raise ToolOrchestrationError("orchestration cancelled after model invocation")
            if not isinstance(response, AssistantTurn):
                raise ToolOrchestrationError("adapter must return an AssistantTurn")
            if response.provider_usage is not None:
                if type(response.provider_usage) is not ProviderUsage:
                    raise ToolOrchestrationError("adapter provider_usage is invalid")
                provider_usage_records.append(response.provider_usage)
                if self.usage_observer is not None:
                    try:
                        observer_result = self.usage_observer(
                            session_id, context.principal_id, response.provider_usage
                        )
                    except Exception:
                        raise ToolOrchestrationError(
                            "provider usage could not be recorded; tool execution was blocked",
                            provider_usage=tuple(provider_usage_records),
                        ) from None
                    if observer_result is not None:
                        raise ToolOrchestrationError(
                            "usage_observer must synchronously return None; tool execution was blocked",
                            provider_usage=tuple(provider_usage_records),
                        )
            if not _valid_text(response.content) or len(response.content) > self.max_output_chars:
                raise ToolOrchestrationError("adapter content is invalid or oversized")
            if not isinstance(response.tool_calls, tuple):
                raise ToolOrchestrationError("adapter tool_calls must be a tuple")
            if type(response.provider_state) is not tuple or len(response.provider_state) > 256:
                raise ToolOrchestrationError("adapter provider_state must be a bounded tuple")
            if response.provider_state:
                if not response.tool_calls:
                    raise ToolOrchestrationError("provider_state is only valid with tool calls")
                if any(
                    type(item) is not dict
                    or item.get("type") not in {"reasoning", "message", "function_call"}
                    for item in response.provider_state
                ):
                    raise ToolOrchestrationError("adapter provider_state contains an unsupported item")
                raw_calls = [
                    item for item in response.provider_state
                    if item.get("type") == "function_call"
                ]
                if len(raw_calls) != len(response.tool_calls):
                    raise ToolOrchestrationError("provider_state does not match the tool-call batch")
                try:
                    state_json = json.dumps(
                        response.provider_state, ensure_ascii=False, allow_nan=False,
                        sort_keys=True, separators=(",", ":"),
                    )
                    state_bytes = state_json.encode("utf-8", errors="strict")
                except (TypeError, ValueError, UnicodeEncodeError, RecursionError):
                    raise ToolOrchestrationError("provider_state is not valid bounded JSON") from None
                if len(state_bytes) > self.max_tool_message_bytes:
                    raise ToolOrchestrationError("provider_state exceeds the configured byte limit")
                for raw_call, call in zip(raw_calls, response.tool_calls):
                    try:
                        raw_arguments = json.loads(raw_call.get("arguments", ""))
                    except (TypeError, ValueError, json.JSONDecodeError, RecursionError):
                        raise ToolOrchestrationError("provider_state contains invalid function arguments") from None
                    if (
                        raw_call.get("call_id") != call.call_id
                        or raw_call.get("name") != call.name
                        or raw_arguments != call.arguments
                    ):
                        raise ToolOrchestrationError("provider_state does not match the tool-call data")

            if not response.tool_calls:
                if not response.content.strip():
                    raise ToolOrchestrationError("adapter must return final text or tool calls")
                if len(working) + 1 > self.max_history_messages:
                    raise ToolOrchestrationError("conversation history limit reached")
                final_message = Message(role="assistant", content=response.content)
                if _history_size(working + [final_message]) > self.max_history_bytes:
                    raise ToolOrchestrationError("final transcript exceeds the configured byte limit")
                working.append(final_message)
                return OrchestrationResult(
                    response.content,
                    tuple(working),
                    tuple(outcomes),
                    tool_rounds,
                    tuple(provider_usage_records),
                )

            if turn_index >= self.max_tool_rounds:
                raise ToolOrchestrationError("maximum tool-call rounds reached")
            if len(response.tool_calls) > self.bridge.max_calls:
                raise ToolOrchestrationError("adapter exceeded the maximum tool-call batch size")
            if len(working) + 1 + len(response.tool_calls) > self.max_history_messages:
                raise ToolOrchestrationError("conversation history limit reached")
            if max_total_messages is not None and (
                len(working) + 1 + len(response.tool_calls) + 1 > max_total_messages
            ):
                raise ToolOrchestrationError(
                    "session message capacity cannot accommodate tool results and a final response"
                )

            duplicate_prior_id = False
            duplicate_batch_id = False
            batch_call_ids: set[str] = set()
            for call in response.tool_calls:
                if not isinstance(call, ToolCallRequest):
                    raise ToolOrchestrationError("adapter returned an invalid tool call")
                if not isinstance(call.call_id, str):
                    raise ToolOrchestrationError("adapter returned an invalid tool call ID")
                if call.call_id in batch_call_ids:
                    duplicate_batch_id = True
                if call.call_id in seen_call_ids:
                    duplicate_prior_id = True
                batch_call_ids.add(call.call_id)
            if duplicate_batch_id:
                raise ToolOrchestrationError("tool call IDs must be unique within each batch")
            seen_call_ids.update(batch_call_ids)

            call_payload = {
                "content": response.content,
                "tool_calls": [
                    {"id": call.call_id, "name": call.name, "arguments": call.arguments}
                    for call in response.tool_calls
                ],
            }
            if response.provider_state:
                call_payload["provider_state"] = list(response.provider_state)
            try:
                encoded_calls = json.dumps(
                    call_payload, ensure_ascii=False, allow_nan=False,
                    sort_keys=True, separators=(",", ":"),
                )
                call_bytes = encoded_calls.encode("utf-8", errors="strict")
            except (TypeError, ValueError, UnicodeEncodeError, RecursionError):
                raise ToolOrchestrationError("model proposed a non-JSON tool-call batch") from None
            if len(call_bytes) > self.max_tool_message_bytes:
                raise ToolOrchestrationError("tool-call message exceeds the configured byte limit")

            # Reserve the maximum permitted result envelope for every call before
            # any handler runs. This prevents successful side effects from being
            # followed by an unreturnable transcript due solely to history growth.
            projected_bytes = (
                _history_size(working)
                + len(call_bytes)
                + 16
                + len(response.tool_calls) * (self.max_tool_message_bytes + 16)
            )
            if projected_bytes > self.max_history_bytes:
                raise ToolOrchestrationError(
                    "tool-call batch could exceed the remaining transcript byte budget"
                )

            if duplicate_prior_id:
                batch_outcomes = [
                    ToolCallOutcome(
                        call.call_id, call.name, "invalid_request",
                        error_code="duplicate_call_id",
                    )
                    for call in response.tool_calls
                ]
            else:
                try:
                    batch_outcomes = self.bridge.execute_batch(
                        list(response.tool_calls), context,
                        cancellation_event=cancellation_event,
                        operation_context_factory=operation_context_factory,
                    )
                except ToolBridgeValidationError:
                    raise ToolOrchestrationError("model proposed an invalid tool-call batch") from None

            encoded_results = []
            for item in batch_outcomes:
                try:
                    encoded = json.dumps(
                        {
                            "call_id": item.call_id,
                            "name": item.name,
                            "status": item.status,
                            "result": item.result,
                            "error_code": item.error_code,
                            "argument_digest": item.argument_digest,
                        },
                        ensure_ascii=False, allow_nan=False,
                        sort_keys=True, separators=(",", ":"),
                    )
                    if len(encoded.encode("utf-8", errors="strict")) > self.max_tool_message_bytes:
                        raise ValueError("tool result message too large")
                    encoded_results.append(encoded)
                except (TypeError, ValueError, UnicodeEncodeError, RecursionError):
                    raise ToolOrchestrationError(
                        "tool outcome could not be represented safely; inspect the audit record"
                    ) from None

            working.append(Message(role="assistant", content=encoded_calls))
            working.extend(
                Message(role="tool", content=item) for item in encoded_results
            )
            if _history_size(working) > self.max_history_bytes:
                # Defensive invariant; the pre-execution reservation should make
                # this unreachable for executor-bounded results.
                raise ToolOrchestrationError("conversation history byte limit reached")
            outcomes.extend(batch_outcomes)
            tool_rounds += 1

        raise ToolOrchestrationError("orchestration ended without a final response")



class SessionTurnCoordinator:
    """Coordinate same-session turns locally and, for SQLite, across processes.

    A fixed stripe set bounds local lock memory. SQLite stores additionally receive
    a renewable durable lease. This prevents a second coordinator from starting
    while the lease is live and fences transcript commits by owner token. A lease
    cannot forcibly stop a stale process or reverse an external side effect already
    in progress; tool handlers still need idempotency and their own authorization.
    """

    def __init__(
        self,
        lock_stripes: int = 64,
        lease_seconds: float = 30.0,
    ) -> None:
        if isinstance(lock_stripes, bool) or not isinstance(lock_stripes, int) or not 1 <= lock_stripes <= 4096:
            raise ToolOrchestrationError("lock_stripes must be an integer from 1 to 4096")
        if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, (int, float)):
            raise ToolOrchestrationError("lease_seconds must be between 3 and 3600 seconds")
        try:
            seconds = float(lease_seconds)
        except (OverflowError, TypeError, ValueError):
            raise ToolOrchestrationError("lease_seconds must be between 3 and 3600 seconds") from None
        if not math.isfinite(seconds) or not 3 <= seconds <= 3600:
            raise ToolOrchestrationError("lease_seconds must be between 3 and 3600 seconds")
        self._locks = tuple(threading.RLock() for _ in range(lock_stripes))
        self.lease_seconds = seconds

    def run_and_commit(
        self,
        orchestrator: ToolOrchestrator,
        store: SessionStore,
        session_id: str,
        user_text: str,
        context: ExecutionContext,
        *,
        memory_context: UntrustedMemoryContext | None = None,
        knowledge_context: UntrustedKnowledgeContext | None = None,
        operation_context_factory: Callable[[str], ExecutionContext] | None = None,
    ) -> CommittedOrchestration:
        """Run and persist one turn under local and available durable lease locks."""
        if not callable(getattr(orchestrator, "run", None)):
            raise ToolOrchestrationError("orchestrator must implement run()")
        if not isinstance(store, SessionStore):
            raise ToolOrchestrationError("store must be a SessionStore")
        if not callable(getattr(store, "commit_turn_messages", None)):
            raise ToolOrchestrationError("store must support complete-turn commits")
        if not isinstance(session_id, str) or not session_id.strip() or len(session_id) > 256:
            raise ToolOrchestrationError("session_id must be bounded non-empty text")
        if operation_context_factory is not None and not callable(operation_context_factory):
            raise ToolOrchestrationError("operation_context_factory must be callable")

        lease_methods = (
            "claim_turn_lease",
            "renew_turn_lease",
            "release_turn_lease",
        )
        available = tuple(callable(getattr(store, name, None)) for name in lease_methods)
        if any(available) and not all(available):
            raise ToolOrchestrationError("store exposes an incomplete durable lease contract")
        durable_lease = all(available)

        lock = self._locks[hash(session_id) % len(self._locks)]
        with lock:
            owner_token = str(uuid4()) if durable_lease else None
            stop_heartbeat = threading.Event() if durable_lease else None
            lease_lost = threading.Event() if durable_lease else None
            heartbeat_thread = None

            if durable_lease:
                try:
                    store.claim_turn_lease(
                        session_id, owner_token, self.lease_seconds
                    )
                except Exception:
                    raise ToolOrchestrationError("session turn lease is unavailable") from None

                def renew() -> None:
                    while not stop_heartbeat.wait(self.lease_seconds / 3):
                        try:
                            store.renew_turn_lease(
                                session_id, owner_token, self.lease_seconds
                            )
                        except Exception:
                            lease_lost.set()
                            return

                heartbeat_thread = threading.Thread(
                    target=renew,
                    name="capri-session-lease-heartbeat",
                    daemon=True,
                )
                heartbeat_thread.start()

            try:
                snapshot = store.get(session_id)
                if snapshot.closed:
                    raise ToolOrchestrationError("session is closed")

                # Validate persistence caps before model invocation or tool side effects.
                required_assistant_chars = max(
                    orchestrator.max_output_chars,
                    orchestrator.max_tool_message_bytes,
                )
                if store.max_output_chars < required_assistant_chars:
                    raise ToolOrchestrationError(
                        "session max_output_chars must cover assistant and tool-call message limits"
                    )
                if store.max_tool_chars < orchestrator.max_tool_message_bytes:
                    raise ToolOrchestrationError(
                        "session max_tool_chars must cover the orchestrator tool-message byte limit"
                    )
                if isinstance(user_text, str) and len(user_text) > store.max_input_chars:
                    raise ToolOrchestrationError(
                        "user_text exceeds the session store input limit"
                    )

                run_kwargs = {
                    "max_total_messages": store.max_session_messages,
                    "cancellation_event": lease_lost,
                    "memory_context": memory_context,
                    "knowledge_context": knowledge_context,
                }
                if operation_context_factory is not None:
                    run_kwargs["operation_context_factory"] = operation_context_factory
                result = orchestrator.run(
                    session_id, user_text, snapshot.messages, context, **run_kwargs,
                )
                prefix_length = len(snapshot.messages)
                if result.messages[:prefix_length] != snapshot.messages:
                    raise ToolOrchestrationError("orchestrator returned a mismatched history prefix")
                if durable_lease and lease_lost.is_set():
                    raise ToolOrchestrationError("session turn lease was lost during orchestration")
                turn_messages = result.messages[prefix_length:]
                if durable_lease:
                    committed = store.commit_turn_messages(
                        session_id,
                        snapshot.version,
                        turn_messages,
                        lease_owner=owner_token,
                    )
                else:
                    committed = store.commit_turn_messages(
                        session_id,
                        snapshot.version,
                        turn_messages,
                    )
                return CommittedOrchestration(session=committed, result=result)
            finally:
                if durable_lease:
                    stop_heartbeat.set()
                    heartbeat_thread.join(timeout=self.lease_seconds)
                    try:
                        store.release_turn_lease(session_id, owner_token)
                    except Exception:
                        # Lease expiry remains the recovery path if release storage fails.
                        pass
