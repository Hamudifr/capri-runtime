import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from capri_runtime.research_evidence import ResearchEvidenceError, SQLiteResearchEvidenceStore


class ResearchEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = SQLiteResearchEvidenceStore(str(Path(self.temp.name) / "research.sqlite3"))

    def tearDown(self):
        self.temp.cleanup()

    def test_source_snapshot_digest_and_exact_whitespace_are_preserved(self):
        raw = "\n  Primary source passage.\n"
        source = self.store.add_source(
            canonical_url="https://example.org/report", content=raw, source_type="primary",
            title="Report", retrieved_at="2026-12-17T10:00:00+01:00",
        )
        self.assertEqual(self.store.get_source(source.source_id), source)
        self.assertEqual(source.content, raw)
        with sqlite3.connect(self.store._db) as db:
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE research_sources SET content='tampered' WHERE source_id=?", (source.source_id,))
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("DELETE FROM research_sources WHERE source_id=?", (source.source_id,))

    def test_source_revisions_deduplicate_exact_content_and_append_changed_content(self):
        first = self.store.add_source(canonical_url="https://example.org/article", content="version one")
        duplicate = self.store.add_source(canonical_url="https://example.org/article", content="version one")
        second = self.store.add_source(canonical_url="https://example.org/article", content="version two")
        revisions = self.store.list_source_revisions("https://example.org/article")
        self.assertEqual(first.source_id, duplicate.source_id)
        self.assertEqual([item.revision for item in revisions], [1, 2])
        self.assertEqual([item.snapshot.content for item in revisions], ["version one", "version two"])
        self.assertEqual(second.source_id, revisions[1].snapshot.source_id)

    def test_source_revision_batch_deduplication_is_atomic(self):
        records = (
            {"canonical_url": "https://example.org/a", "content": "same"},
            {"canonical_url": "https://example.org/a", "content": "same"},
            {"canonical_url": "https://example.org/a", "content": "changed"},
        )
        result = self.store.add_sources(records)
        self.assertEqual(result[0].source_id, result[1].source_id)
        self.assertEqual([item.revision for item in self.store.list_source_revisions("https://example.org/a")], [1, 2])

    def test_concurrent_duplicate_capture_creates_one_revision(self):
        path = str(Path(self.temp.name) / "concurrent.sqlite3")
        stores = (SQLiteResearchEvidenceStore(path), SQLiteResearchEvidenceStore(path))
        def capture(store):
            return store.add_source(canonical_url="https://example.org/race", content="same bytes")
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(capture, stores))
        self.assertEqual(results[0].source_id, results[1].source_id)
        self.assertEqual(len(self.store.list_source_revisions("https://example.org/race")), 0)
        self.assertEqual(len(stores[0].list_source_revisions("https://example.org/race")), 1)

    def test_concurrent_checkpoint_replay_is_idempotent(self):
        path = str(Path(self.temp.name) / "checkpoint-race.sqlite3")
        stores = (SQLiteResearchEvidenceStore(path), SQLiteResearchEvidenceStore(path))
        def save(store):
            return store.save_checkpoint("parallel-run", "step-1", {"source_ids": ["one"]})
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(save, stores))
        self.assertEqual(results[0], results[1])

    def test_in_memory_store_remains_available_across_operations(self):
        store = SQLiteResearchEvidenceStore()
        source = store.add_source(canonical_url="https://example.org", content="memory-backed")
        self.assertEqual(store.get_source(source.source_id), source)

    def test_dedup_hit_rechecks_stored_digest(self):
        # Corruption/attacker with DB write access drops the trigger and
        # tampers content; a deduplicated re-add must not return it.
        self.store.add_source(canonical_url="https://example.org/a", content="hello")
        with sqlite3.connect(self.store._db) as db:
            db.execute("DROP TRIGGER research_sources_immutable_update")
            db.execute("UPDATE research_sources SET content='tampered'")
        with self.assertRaises(ResearchEvidenceError):
            self.store.add_source(canonical_url="https://example.org/a", content="hello")

    def test_checkpoint_replay_rechecks_stored_digest_and_is_immutable(self):
        self.store.save_checkpoint("run", "k", {"v": "original"})
        with sqlite3.connect(self.store._db) as db:
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE research_checkpoints SET payload_json='x'")
            db.execute("DROP TRIGGER research_checkpoints_immutable_update")
            db.execute(
                "UPDATE research_checkpoints SET payload_json=?",
                ('{"v":"tampered"}',))
        with self.assertRaises(ResearchEvidenceError):
            self.store.save_checkpoint("run", "k", {"v": "original"})

    def test_in_memory_store_concurrent_writers(self):
        # Shared-cache in-memory table locks bypass busy_timeout; the
        # store must serialize instead of leaking OperationalError.
        store = SQLiteResearchEvidenceStore()
        def work(i):
            for j in range(10):
                store.add_source(
                    canonical_url=f"https://example.org/{i}",
                    content=f"content {i} {j}")
                store.save_checkpoint(f"run{i}", f"k{j}", {"i": i, "j": j})
            return store.save_checkpoint("shared", "k", {"v": 1})
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(work, range(8)))
        self.assertTrue(all(r == results[0] for r in results))
        self.assertEqual(len(store.list_source_revisions("https://example.org/3")), 10)

    def test_rejects_non_http_url_and_naive_time(self):
        with self.assertRaises(ResearchEvidenceError):
            self.store.add_source(canonical_url="file:///etc/passwd", content="x")
        with self.assertRaises(ResearchEvidenceError):
            self.store.add_source(canonical_url="https://example.org", content="x", retrieved_at=datetime(2026, 12, 17))

    def test_claim_assessment_preserves_history(self):
        claim = self.store.add_claim("The document supports proposition X.")
        result = self.store.update_claim_assessment(
            claim.claim_id, status="disputed", confidence="plausible", rationale="One source contradicts it.",
        )
        self.assertEqual(result.status, "disputed")
        with sqlite3.connect(self.store._db) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM research_claim_events WHERE claim_id=?", (claim.claim_id,)).fetchone()[0], 2)
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE research_claim_events SET rationale='rewrite' WHERE claim_id=?", (claim.claim_id,))

    def test_supporting_and_contradicting_evidence_are_both_retained(self):
        claim = self.store.add_claim("A claim requiring evaluation.")
        a = self.store.add_source(canonical_url="https://example.org/a", content="Evidence A", source_type="primary")
        b = self.store.add_source(canonical_url="https://example.net/b", content="Evidence B", source_type="secondary")
        self.store.link_evidence(claim.claim_id, a.source_id, relation="supports", excerpt="Evidence A", rationale="Direct statement.")
        self.store.link_evidence(claim.claim_id, b.source_id, relation="contradicts", excerpt="Evidence B", rationale="Incompatible result.")
        self.assertEqual({item.relation for item in self.store.list_evidence(claim.claim_id)}, {"supports", "contradicts"})

    def test_evidence_excerpt_must_exist_in_source_snapshot(self):
        claim = self.store.add_claim("Claim")
        source = self.store.add_source(canonical_url="https://example.org", content="Captured words.")
        with self.assertRaises(ResearchEvidenceError):
            self.store.link_evidence(claim.claim_id, source.source_id, relation="supports", excerpt="Not present", rationale="No matching passage.")

    def test_source_assessments_are_explainable_and_append_only(self):
        source = self.store.add_source(canonical_url="https://example.org", content="A report")
        assessment = self.store.assess_source(
            source.source_id, independence="unclear", proximity="later", quality="moderate",
            limitations="Single-source report.", rationale="No independent replication is identified.",
        )
        self.assertEqual(self.store.list_source_assessments(source.source_id), (assessment,))
        with sqlite3.connect(self.store._db) as db:
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE research_source_assessments SET quality='high' WHERE assessment_id=?", (assessment.assessment_id,))

    def test_checkpoint_replay_is_idempotent_but_payload_drift_fails(self):
        first = self.store.save_checkpoint("run-1", "sources-1", {"source_ids": ["a", "b"]})
        replay = self.store.save_checkpoint("run-1", "sources-1", {"source_ids": ["a", "b"]})
        self.assertEqual(first, replay)
        with self.assertRaises(ResearchEvidenceError):
            self.store.save_checkpoint("run-1", "sources-1", {"source_ids": ["a", "c"]})
        self.assertEqual(self.store.get_checkpoint("run-1", "sources-1"), first)

    def test_duplicate_evidence_link_is_rejected(self):
        claim = self.store.add_claim("Claim")
        source = self.store.add_source(canonical_url="https://example.org", content="Excerpt")
        args = dict(relation="supports", excerpt="Excerpt", locator="p. 2", rationale="Exact passage.")
        self.store.link_evidence(claim.claim_id, source.source_id, **args)
        with self.assertRaises(ResearchEvidenceError):
            self.store.link_evidence(claim.claim_id, source.source_id, **args)


if __name__ == "__main__":
    unittest.main()
