"""Safe composition of Capri memory and knowledge providers into host resolvers.

The bridge is deliberately provider-neutral. Trusted host callbacks select
principal-scoped providers; retrieved records remain untrusted data.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Protocol

from .knowledge_graph import (
    UntrustedKnowledgeContext,
    retrieve_knowledge,
)
from .memory import (
    MemoryConflictError,
    MemoryRecord,
    MemoryValidationError,
    UntrustedMemoryContext,
    _rank_memory_records,
    _validate_expiry,
    build_untrusted_memory_context,
)


class MemorySearchProvider(Protocol):
    """Read-only search surface needed by the model-context builder."""

    def search(
        self,
        query: str,
        *,
        limit: int = 20,
        offset: int = 0,
        scope: str | None = None,
        updated_after: datetime | None = None,
    ) -> tuple[MemoryRecord, ...]: ...


def _timestamp(value: object, field: str) -> float:
    if type(value) is not str:
        raise MemoryValidationError(f"{field} must be a plain timestamp string")
    normalized = _validate_expiry(value)
    if normalized is None:
        raise MemoryValidationError(f"{field} must be a timezone-aware timestamp")
    return datetime.fromisoformat(normalized).timestamp()


def _bounded_query(value: str, maximum: int) -> str:
    """Keep both the opening context and final request within provider limits."""
    if type(value) is not str or not value.strip():
        raise MemoryValidationError("retrieval query must be non-empty plain text")
    if len(value) <= maximum:
        return value
    left = (maximum - 1) // 2
    right = maximum - left - 1
    return value[:left] + " " + value[-right:]


class CompositeMemorySearchProvider:
    """Merge read-only search results from SQLite, Notion, or other providers.

    Each provider returns its own top-k results. The shared Capri scorer ranks
    the merged candidates. Duplicate memory IDs resolve to the newest revision;
    equal-timestamp disagreements fail closed instead of silently choosing a
    provider. Distinct IDs are never deduplicated merely because their titles
    or source URLs happen to match.
    """

    def __init__(self, providers: Sequence[MemorySearchProvider]) -> None:
        if isinstance(providers, (str, bytes)) or not isinstance(providers, Sequence):
            raise MemoryValidationError("providers must be a finite sequence")
        items = tuple(providers)
        if not 1 <= len(items) <= 8:
            raise MemoryValidationError("composite memory requires between one and eight providers")
        if len({id(item) for item in items}) != len(items):
            raise MemoryValidationError("composite memory providers must be unique")
        if any(not callable(getattr(item, "search", None)) for item in items):
            raise MemoryValidationError("every composite memory provider must implement search()")
        self._providers = items

    def search(
        self,
        query: str,
        *,
        limit: int = 20,
        offset: int = 0,
        scope: str | None = None,
        updated_after: datetime | None = None,
    ) -> tuple[MemoryRecord, ...]:
        if type(query) is not str or not query.strip() or len(query) > 500:
            raise MemoryValidationError("query must be non-empty plain text of at most 500 characters")
        if type(limit) is not int or not 1 <= limit <= 20:
            raise MemoryValidationError("limit must be between one and twenty")
        if type(offset) is not int or not 0 <= offset <= 80:
            raise MemoryValidationError("offset must be between zero and 80")
        if scope is not None and (type(scope) is not str or not scope.strip() or len(scope) > 100):
            raise MemoryValidationError("scope must be non-empty plain text of at most 100 characters")
        cutoff = None
        if updated_after is not None:
            if type(updated_after) is not datetime or updated_after.tzinfo is None or updated_after.utcoffset() is None:
                raise MemoryValidationError("updated_after must be a timezone-aware datetime")
            cutoff = updated_after.timestamp()

        # A global top-(limit+offset) item cannot rank below that position in
        # its own provider when every provider uses the same deterministic scorer.
        candidate_limit = limit + offset
        candidates: dict[str, MemoryRecord] = {}
        timestamps: dict[str, float] = {}
        for provider in self._providers:
            filters: dict[str, object] = {}
            if scope is not None:
                filters["scope"] = scope
            if updated_after is not None:
                filters["updated_after"] = updated_after
            try:
                records = provider.search(query, limit=candidate_limit, offset=0, **filters)
            except TypeError:
                raise MemoryValidationError(
                    "composite providers must support limit, offset, scope, and updated_after search arguments"
                ) from None
            if type(records) is not tuple or len(records) > candidate_limit:
                raise MemoryValidationError("composite provider returned an invalid search result")
            for record in records:
                if type(record) is not MemoryRecord:
                    raise MemoryValidationError("composite provider returned an invalid memory record")
                if type(record.memory_id) is not str or not record.memory_id:
                    raise MemoryValidationError("composite provider returned an invalid memory identifier")
                if type(record.status) is not str or type(record.sensitivity) is not str:
                    raise MemoryValidationError("composite provider returned invalid trust metadata")
                if any(type(value) is not str for value in (record.title, record.content, record.scope)):
                    raise MemoryValidationError("composite provider returned invalid searchable text")
                if type(record.tags) is not tuple or any(type(tag) is not str for tag in record.tags):
                    raise MemoryValidationError("composite provider returned invalid tags")
                if scope is not None and record.scope != scope:
                    raise MemoryValidationError("provider returned a record outside the requested scope")
                updated = _timestamp(record.updated_at, "updated_at")
                if cutoff is not None and updated < cutoff:
                    continue
                previous = candidates.get(record.memory_id)
                if previous is None:
                    candidates[record.memory_id] = record
                    timestamps[record.memory_id] = updated
                    continue
                previous_timestamp = timestamps[record.memory_id]
                if updated > previous_timestamp:
                    candidates[record.memory_id] = record
                    timestamps[record.memory_id] = updated
                elif updated == previous_timestamp and record != previous:
                    raise MemoryConflictError(
                        "memory providers disagree about the same record revision"
                    )

        active_records = tuple(
            record for record in candidates.values()
            if record.status == "active" and record.sensitivity == "non_sensitive"
        )
        successors: dict[str, str] = {}
        for record in active_records:
            predecessor = record.supersedes_id
            if predecessor is None:
                continue
            if type(predecessor) is not str or not predecessor or predecessor == record.memory_id:
                raise MemoryValidationError("provider returned an invalid supersession reference")
            existing_successor = successors.get(predecessor)
            if existing_successor is not None and existing_successor != record.memory_id:
                raise MemoryConflictError("providers returned multiple active successors for one memory record")
            successors[predecessor] = record.memory_id
        # A supersession cycle (A supersedes B supersedes A) has no head:
        # surface it as a conflict instead of silently dropping every
        # record in the cycle from current results.
        predecessor_of = {
            record.memory_id: record.supersedes_id
            for record in active_records if record.supersedes_id is not None
        }
        for start in predecessor_of:
            seen: set[str] = set()
            node: str | None = start
            while node is not None and node in predecessor_of:
                if node in seen:
                    raise MemoryConflictError(
                        "providers returned a supersession cycle involving "
                        f"memory record {node}"
                    )
                seen.add(node)
                node = predecessor_of[node]
        superseded_ids = set(successors)
        current_records = tuple(
            record for record in active_records if record.memory_id not in superseded_ids
        )
        ranked = _rank_memory_records(current_records, query)
        return ranked[offset:offset + limit]

ProviderResolver = Callable[[str, str, str], object | None]


class MemoryBridge:
    """Bind principal-scoped memory and graph providers to CapriHostRuntime.

    Resolver callbacks are trusted host code. They receive the authenticated
    principal and owned session ID and must return only providers authorized
    for that principal. A shared, unscoped provider is unsafe in a multi-user
    host. The bridge never accepts provider selection from model output.
    """

    def __init__(
        self,
        *,
        memory_provider_for_principal: ProviderResolver | None = None,
        knowledge_provider_for_principal: ProviderResolver | None = None,
        max_memory_records: int = 12,
        knowledge_max_hops: int = 1,
        include_knowledge_history: bool = False,
    ) -> None:
        if memory_provider_for_principal is not None and not callable(memory_provider_for_principal):
            raise MemoryValidationError("memory provider resolver must be callable")
        if knowledge_provider_for_principal is not None and not callable(knowledge_provider_for_principal):
            raise MemoryValidationError("knowledge provider resolver must be callable")
        if memory_provider_for_principal is None and knowledge_provider_for_principal is None:
            raise MemoryValidationError("at least one trusted provider resolver is required")
        if type(max_memory_records) is not int or not 1 <= max_memory_records <= 20:
            raise MemoryValidationError("max_memory_records must be between one and twenty")
        if type(knowledge_max_hops) is not int or not 0 <= knowledge_max_hops <= 2:
            raise MemoryValidationError("knowledge_max_hops must be between zero and two")
        if type(include_knowledge_history) is not bool:
            raise MemoryValidationError("include_knowledge_history must be a boolean")
        self._memory_provider_for_principal = memory_provider_for_principal
        self._knowledge_provider_for_principal = knowledge_provider_for_principal
        self._max_memory_records = max_memory_records
        self._knowledge_max_hops = knowledge_max_hops
        self._include_knowledge_history = include_knowledge_history

    @staticmethod
    def _validate_host_inputs(principal_id: str, session_id: str, user_text: str) -> None:
        for value, field, maximum in (
            (principal_id, "principal_id", 256),
            (session_id, "session_id", 256),
            (user_text, "user_text", 16_000),
        ):
            if type(value) is not str or not value.strip() or len(value) > maximum:
                raise MemoryValidationError(f"{field} is invalid or exceeds its limit")

    def resolve_memory(
        self, principal_id: str, session_id: str, user_text: str
    ) -> UntrustedMemoryContext | None:
        resolver = self._memory_provider_for_principal
        if resolver is None:
            return None
        self._validate_host_inputs(principal_id, session_id, user_text)
        provider = resolver(principal_id, session_id, user_text)
        if provider is None:
            return None
        if not callable(getattr(provider, "search", None)):
            raise MemoryValidationError("trusted memory resolver returned an invalid provider")
        query = _bounded_query(user_text, 500)
        return build_untrusted_memory_context(
            provider, query, limit=self._max_memory_records
        )

    def resolve_knowledge(
        self, principal_id: str, session_id: str, user_text: str
    ) -> UntrustedKnowledgeContext | None:
        resolver = self._knowledge_provider_for_principal
        if resolver is None:
            return None
        self._validate_host_inputs(principal_id, session_id, user_text)
        provider = resolver(principal_id, session_id, user_text)
        if provider is None:
            return None
        if not callable(getattr(provider, "load_graph", None)):
            raise MemoryValidationError("trusted knowledge resolver returned an invalid provider")
        query = _bounded_query(user_text, 4_000)
        return retrieve_knowledge(
            query,
            provider,
            max_hops=self._knowledge_max_hops,
            include_history=self._include_knowledge_history,
        )

    def host_kwargs(self) -> dict[str, Callable[[str, str, str], object | None]]:
        """Return only the configured callbacks for CapriHostRuntime(**kwargs)."""
        result: dict[str, Callable[[str, str, str], object | None]] = {}
        if self._memory_provider_for_principal is not None:
            result["memory_context_resolver"] = self.resolve_memory
        if self._knowledge_provider_for_principal is not None:
            result["knowledge_context_resolver"] = self.resolve_knowledge
        return result
