"""Tests for the provider-composition bridge and authenticated host handoff."""

import os
import tempfile
import unittest
from datetime import datetime
from uuid import uuid4

from capri_runtime.host_runtime import CapriHostRuntime
from capri_runtime.knowledge_graph import GraphNeuron, InMemoryKnowledgeGraphProvider
from capri_runtime.memory import (
    MemoryConflictError,
    MemoryRecord,
    MemoryValidationError,
)
from capri_runtime.memory_bridge import CompositeMemorySearchProvider, MemoryBridge
from capri_runtime.orchestration import AssistantTurn, ToolOrchestrator
from capri_runtime.sqlite_sessions import SQLiteSessionStore
from capri_runtime.tools import (
    HostAuthorityResolver,
    InMemoryAuditSink,
    ToolExecutor,
    ToolRegistry,
)
from capri_runtime.tool_bridge import ToolExecutionBridge


def make_record(
    memory_id=None,
    *,
    title="Memory bridge",
    content="Shared memory bridge across Capri projects.",
    updated_at="2026-12-01T00:00:00+00:00",
    scope="Capri System",
    source="https://github.com/Hamudifr/Capri/blob/main/docs/RUNTIME.md",
    status="active",
    supersedes_id=None,
):
    return MemoryRecord(
        memory_id=memory_id or str(uuid4()),
        title=title,
        content=content,
        record_type="project_fact",
        scope=scope,
        sensitivity="non_sensitive",
        source=source,
        confidence="verified",
        retention="keep",
        tags=("architecture", "memory"),
        created_at="2026-11-01T00:00:00+00:00",
        updated_at=updated_at,
        status=status,
        supersedes_id=supersedes_id,
    )


class FakeMemoryProvider:
    def __init__(self, records, *, ignore_scope=False):
        self.records = tuple(records)
        self.ignore_scope = ignore_scope
        self.calls = []

    def search(self, query, *, limit=20, offset=0, scope=None, updated_after=None):
        self.calls.append((query, limit, offset, scope, updated_after))
        terms = tuple(term.casefold() for term in query.split())
        found = []
        for record in self.records:
            haystack = " ".join((record.title, record.content, record.scope, *record.tags)).casefold()
            if not all(term in haystack for term in terms):
                continue
            if scope is not None and not self.ignore_scope and record.scope != scope:
                continue
            if updated_after is not None:
                updated = datetime.fromisoformat(record.updated_at.replace("Z", "+00:00"))
                if updated < updated_after:
                    continue
            found.append(record)
        found.sort(key=lambda item: (-datetime.fromisoformat(item.updated_at.replace("Z", "+00:00")).timestamp(), item.memory_id))
        return tuple(found[offset:offset + limit])


class RecordingAdapter:
    def __init__(self):
        self.memory_context = None
        self.knowledge_context = None

    def complete_with_tools_and_memory_and_knowledge(
        self, session_id, history, tools, memory_context, knowledge_context
    ):
        self.memory_context = memory_context
        self.knowledge_context = knowledge_context
        return AssistantTurn(content="bridge context received")


class CompositeMemorySearchProviderTests(unittest.TestCase):
    def test_merges_and_ranks_candidates_from_multiple_providers(self):
        local = make_record(title="Memory bridge architecture", content="Local durable memory")
        notion = make_record(title="Project memory bridge", content="Notion project knowledge")
        composite = CompositeMemorySearchProvider((
            FakeMemoryProvider((local,)),
            FakeMemoryProvider((notion,)),
        ))

        results = composite.search("memory bridge", limit=2)

        self.assertEqual({item.memory_id for item in results}, {local.memory_id, notion.memory_id})
        self.assertEqual(len(results), 2)

    def test_duplicate_id_uses_newest_revision(self):
        memory_id = str(uuid4())
        older = make_record(memory_id, content="Older memory bridge revision", updated_at="2026-11-01T00:00:00+00:00")
        newer = make_record(memory_id, content="Newest memory bridge revision", updated_at="2026-12-01T00:00:00+00:00")
        composite = CompositeMemorySearchProvider((
            FakeMemoryProvider((older,)),
            FakeMemoryProvider((newer,)),
        ))

        results = composite.search("memory bridge", limit=5)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].content, newer.content)

    def test_newer_review_revision_prevents_stale_active_duplicate(self):
        memory_id = str(uuid4())
        active = make_record(memory_id, content="Memory bridge active old copy", updated_at="2026-11-01T00:00:00+00:00")
        review = make_record(memory_id, content="Memory bridge replacement under review", updated_at="2026-12-01T00:00:00+00:00", status="review")
        composite = CompositeMemorySearchProvider((
            FakeMemoryProvider((active,)),
            FakeMemoryProvider((review,)),
        ))

        self.assertEqual(composite.search("memory bridge", limit=5), ())

    def test_active_successor_suppresses_retrieved_predecessor(self):
        old_id = str(uuid4())
        old = make_record(old_id, content="Memory bridge old project note", updated_at="2026-11-01T00:00:00+00:00")
        current = make_record(
            content="Memory bridge corrected project note",
            updated_at="2026-12-01T00:00:00+00:00",
            supersedes_id=old_id,
        )
        composite = CompositeMemorySearchProvider((
            FakeMemoryProvider((old,)),
            FakeMemoryProvider((current,)),
        ))

        results = composite.search("memory bridge", limit=5)

        self.assertEqual(tuple(item.memory_id for item in results), (current.memory_id,))

    def test_multiple_active_successors_fail_closed(self):
        old_id = str(uuid4())
        first = make_record(content="Memory bridge correction one", supersedes_id=old_id)
        second = make_record(content="Memory bridge correction two", supersedes_id=old_id)
        composite = CompositeMemorySearchProvider((
            FakeMemoryProvider((first,)),
            FakeMemoryProvider((second,)),
        ))

        with self.assertRaises(MemoryConflictError):
            composite.search("memory bridge")

    def test_supersession_cycle_fails_closed_not_silently_dropped(self):
        a_id, b_id = str(uuid4()), str(uuid4())
        a = make_record(a_id, content="Memory bridge cycle a", supersedes_id=b_id)
        b = make_record(b_id, content="Memory bridge cycle b", supersedes_id=a_id)
        composite = CompositeMemorySearchProvider((
            FakeMemoryProvider((a, b)),
        ))
        with self.assertRaises(MemoryConflictError):
            composite.search("memory bridge")

    def test_same_revision_conflict_fails_closed(self):
        memory_id = str(uuid4())
        first = make_record(memory_id, content="Memory bridge source A")
        second = make_record(memory_id, content="Memory bridge source B")
        composite = CompositeMemorySearchProvider((
            FakeMemoryProvider((first,)),
            FakeMemoryProvider((second,)),
        ))

        with self.assertRaises(MemoryConflictError):
            composite.search("memory bridge")

    def test_distinct_ids_are_not_deduplicated_by_matching_source(self):
        first = make_record(title="Memory bridge", source="https://example.com/shared")
        second = make_record(title="Memory bridge", source="https://example.com/shared")
        composite = CompositeMemorySearchProvider((
            FakeMemoryProvider((first, second)),
        ))

        self.assertEqual(len(composite.search("memory bridge", limit=5)), 2)

    def test_scope_mismatch_from_provider_is_rejected(self):
        record = make_record(scope="GitHub Repository")
        composite = CompositeMemorySearchProvider((
            FakeMemoryProvider((record,), ignore_scope=True),
        ))

        with self.assertRaises(MemoryValidationError):
            composite.search("memory bridge", scope="Capri System")

    def test_rejects_duplicate_provider_instances(self):
        provider = FakeMemoryProvider(())
        with self.assertRaises(MemoryValidationError):
            CompositeMemorySearchProvider((provider, provider))


class MemoryBridgeTests(unittest.TestCase):
    def setUp(self):
        self.record = make_record()
        self.memory_provider = FakeMemoryProvider((self.record,))
        self.neuron = GraphNeuron(
            neuron_id=str(uuid4()),
            title="Memory bridge",
            notes="Connect durable project memory to authenticated model sessions.",
            kind="Memory",
            layer="Memory",
            evidence_state="Verified",
            confidence=0.95,
            source="https://github.com/Hamudifr/Capri/blob/main/docs/RUNTIME.md",
            tags=("memory", "bridge"),
            created_at="2026-11-01T00:00:00+00:00",
            updated_at="2026-12-01T00:00:00+00:00",
        )
        self.graph_provider = InMemoryKnowledgeGraphProvider((self.neuron,), ())

    def test_resolves_principal_scoped_memory_and_graph_contexts(self):
        calls = []

        def memory_for(principal, session, user_text):
            calls.append(("memory", principal, session, user_text))
            return self.memory_provider if principal == "alice" else None

        def graph_for(principal, session, user_text):
            calls.append(("graph", principal, session, user_text))
            return self.graph_provider if principal == "alice" else None

        bridge = MemoryBridge(
            memory_provider_for_principal=memory_for,
            knowledge_provider_for_principal=graph_for,
        )

        memory = bridge.resolve_memory("alice", "session-1", "memory bridge")
        graph = bridge.resolve_knowledge("alice", "session-1", "memory bridge")

        self.assertEqual(tuple(item.memory_id for item in memory.records), (self.record.memory_id,))
        self.assertEqual(tuple(item.neuron_id for item in graph.neurons), (self.neuron.neuron_id,))
        self.assertEqual(calls[0][:3], ("memory", "alice", "session-1"))
        self.assertEqual(calls[1][:3], ("graph", "alice", "session-1"))

        self.assertIsNone(bridge.resolve_memory("bob", "session-2", "memory bridge"))
        self.assertIsNone(bridge.resolve_knowledge("bob", "session-2", "memory bridge"))

    def test_host_kwargs_expose_only_configured_resolvers(self):
        memory_only = MemoryBridge(memory_provider_for_principal=lambda *_: self.memory_provider)
        self.assertEqual(set(memory_only.host_kwargs()), {"memory_context_resolver"})

        graph_only = MemoryBridge(knowledge_provider_for_principal=lambda *_: self.graph_provider)
        self.assertEqual(set(graph_only.host_kwargs()), {"knowledge_context_resolver"})

    def test_rejects_invalid_provider_resolver_results(self):
        bridge = MemoryBridge(memory_provider_for_principal=lambda *_: object())
        with self.assertRaises(MemoryValidationError):
            bridge.resolve_memory("alice", "session-1", "memory bridge")

        graph_bridge = MemoryBridge(knowledge_provider_for_principal=lambda *_: object())
        with self.assertRaises(MemoryValidationError):
            graph_bridge.resolve_knowledge("alice", "session-1", "memory bridge")

    def test_long_user_input_is_bounded_for_provider_search(self):
        bridge = MemoryBridge(memory_provider_for_principal=lambda *_: self.memory_provider)
        bridge.resolve_memory("alice", "session-1", "memory bridge " + ("context " * 200))
        self.assertLessEqual(len(self.memory_provider.calls[-1][0]), 500)

    def test_host_runtime_delivers_both_contexts_to_model_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            if os.name == "posix":
                os.chmod(directory, 0o700)
            sessions = SQLiteSessionStore(
                os.path.join(directory, "sessions.sqlite3"),
                max_output_chars=131_072,
            )
            adapter = RecordingAdapter()
            executor = ToolExecutor(ToolRegistry(), InMemoryAuditSink())
            orchestrator = ToolOrchestrator(
                adapter,
                ToolExecutionBridge(executor),
            )
            authority = HostAuthorityResolver(
                authenticate=lambda credential: "alice" if credential == "alice-token" else None,
                permissions_for=lambda principal_id: (),
            )
            memory_bridge = MemoryBridge(
                memory_provider_for_principal=lambda principal, session, query: (
                    self.memory_provider if principal == "alice" else None
                ),
                knowledge_provider_for_principal=lambda principal, session, query: (
                    self.graph_provider if principal == "alice" else None
                ),
            )
            host = CapriHostRuntime(
                authority,
                sessions,
                orchestrator,
                security_mode="compatibility",
                **memory_bridge.host_kwargs(),
            )
            session = host.create_session("alice-token")

            result = host.run_turn("alice-token", session.session_id, "memory bridge")

            self.assertEqual(result.result.final_text, "bridge context received")
            self.assertEqual(tuple(item.memory_id for item in adapter.memory_context.records), (self.record.memory_id,))
            self.assertEqual(tuple(item.neuron_id for item in adapter.knowledge_context.neurons), (self.neuron.neuron_id,))


if __name__ == "__main__":
    unittest.main()
