"""Issue #19 sync/conflict rules: single successor, idempotent replay,
composite newest-wins, equal-timestamp and multi-successor fail-closed.
Inventory: docs/MEMORY_SYNC_CONFLICT_INVENTORY.md.
"""

import os
import tempfile
import unittest

from capri_runtime.memory import (
    MemoryConflictError,
    MemoryRecord,
    SQLiteMemoryStore,
)
from capri_runtime.memory_bridge import CompositeMemorySearchProvider


def record(memory_id, content, updated_at, supersedes_id=None, status="active"):
    return MemoryRecord(
        memory_id=memory_id,
        title="Sync conflict",
        content=content,
        record_type="operating_directive",
        scope="capri-runtime",
        sensitivity="non_sensitive",
        source="https://github.com/Hamudifr/Capri/issues/19",
        confidence="verified",
        retention="keep",
        tags=(),
        created_at="2026-12-19T00:00:00+00:00",
        updated_at=updated_at,
        status=status,
        supersedes_id=supersedes_id,
    )


class _Provider:
    def __init__(self, records):
        self._records = tuple(records)

    def search(self, query, *, limit=20, offset=0, scope=None, updated_after=None):
        return self._records[:limit]


class MemorySyncConflict19Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = SQLiteMemoryStore(os.path.join(self.tmp.name, "m.sqlite3"))
        self.original = self.store.create(
            title="Sync conflict",
            content="Original sync content.",
            record_type="operating_directive",
            scope="capri-runtime",
            source="https://github.com/Hamudifr/Capri/issues/19",
            confidence="verified",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_divergent_second_correction_conflicts(self):
        self.store.correct(self.original.memory_id, content="First correction.")
        with self.assertRaises(MemoryConflictError):
            self.store.correct(self.original.memory_id, content="Divergent correction.")

    def test_identical_correction_replay_is_idempotent(self):
        first = self.store.correct(self.original.memory_id, content="Same correction.")
        replay = self.store.correct(self.original.memory_id, content="Same correction.")
        self.assertEqual(replay.memory_id, first.memory_id)

    def test_correcting_archived_head_without_successor_conflicts(self):
        self.store.archive(self.original.memory_id)
        with self.assertRaises(MemoryConflictError):
            self.store.correct(self.original.memory_id, content="Resurrection attempt.")

    def test_composite_newest_revision_wins(self):
        older = record("id-1", "sync older", "2026-12-19T01:00:00+00:00")
        newer = record("id-1", "sync newer", "2026-12-19T02:00:00+00:00")
        composite = CompositeMemorySearchProvider([_Provider([older]), _Provider([newer])])
        hits = composite.search("sync")
        self.assertEqual([h.content for h in hits], ["sync newer"])

    def test_composite_equal_timestamp_disagreement_fails_closed(self):
        left = record("id-1", "sync left", "2026-12-19T01:00:00+00:00")
        right = record("id-1", "sync right", "2026-12-19T01:00:00+00:00")
        composite = CompositeMemorySearchProvider([_Provider([left]), _Provider([right])])
        with self.assertRaises(MemoryConflictError):
            composite.search("sync")

    def test_composite_multiple_active_successors_fail_closed(self):
        first = record("id-2", "sync first", "2026-12-19T02:00:00+00:00",
                       supersedes_id="id-1")
        second = record("id-3", "sync second", "2026-12-19T03:00:00+00:00",
                        supersedes_id="id-1")
        composite = CompositeMemorySearchProvider(
            [_Provider([first]), _Provider([second])]
        )
        with self.assertRaises(MemoryConflictError):
            composite.search("sync")

    def test_composite_superseded_predecessor_excluded(self):
        predecessor = record("id-1", "sync predecessor", "2026-12-19T01:00:00+00:00")
        successor = record("id-2", "sync successor", "2026-12-19T02:00:00+00:00",
                           supersedes_id="id-1")
        composite = CompositeMemorySearchProvider(
            [_Provider([predecessor]), _Provider([successor])]
        )
        hits = composite.search("sync")
        self.assertEqual([h.memory_id for h in hits], ["id-2"])


if __name__ == "__main__":
    unittest.main()
