"""Tests for capri_runtime.log_integrity (S113)."""

import unittest

from capri_runtime.log_integrity import (
    ChainVerdict,
    HashChainLog,
    LogEntry,
    LogIntegrityError,
    LogStore,
    MerkleTree,
    RetentionPolicy,
    ReplayVerdict,
    detect_replay,
    verify_chain,
    verify_merkle,
)


class TestHashChain(unittest.TestCase):

    def test_chain_intact(self):
        log = HashChainLog()
        log.append(100.0, "login ok")
        log.append(101.0, "file opened")
        log.append(102.0, "logout")
        verdict: ChainVerdict = verify_chain(log)
        self.assertTrue(verdict.intact)

    def test_tamper_detected(self):
        log = HashChainLog()
        log.append(100.0, "login ok")
        log.append(101.0, "file opened")
        log.entries[1].content = "file DELETED"
        verdict = verify_chain(log)
        self.assertFalse(verdict.intact)
        self.assertEqual(verdict.break_at, 2)

    def test_insert_detected(self):
        log = HashChainLog()
        log.append(100.0, "a")
        log.append(101.0, "b")
        forged = LogEntry(1, 100.5, "a", "fake")
        log.entries.insert(1, forged)
        verdict = verify_chain(log)
        self.assertFalse(verdict.intact)

    def test_empty_log_intact(self):
        verdict = verify_chain(HashChainLog())
        self.assertTrue(verdict.intact)


class TestMerkle(unittest.TestCase):

    def test_tree_root(self):
        hashes = ["a", "b", "c", "d"]
        tree = MerkleTree(hashes)
        self.assertEqual(tree.leaf_count, 4)
        self.assertEqual(len(tree.root_hash), 64)

    def test_verify_matches(self):
        hashes = ["a", "b", "c", "d"]
        tree = MerkleTree(hashes)
        verdict = verify_merkle(tree.root_hash, hashes)
        self.assertTrue(verdict.verified)

    def test_verify_mismatch(self):
        hashes = ["a", "b", "c", "d"]
        tree = MerkleTree(hashes)
        verdict = verify_merkle(tree.root_hash, ["a", "b", "c", "X"])
        self.assertFalse(verdict.verified)
        self.assertEqual(verdict.reason, "root-mismatch")

    def test_empty_tree_rejected(self):
        with self.assertRaises(LogIntegrityError):
            MerkleTree([])


class TestRetention(unittest.TestCase):

    def test_prune_expired(self):
        store = LogStore()
        store.add(LogEntry(1, 100.0, "old"))
        store.add(LogEntry(2, 100.0 + 95 * 86400.0, "new"))
        policy = RetentionPolicy("90d", 90,
                                 now=100.0 + 96 * 86400.0)
        removed = store.prune(policy)
        self.assertEqual(removed, 1)
        self.assertEqual(len(store.entries), 1)
        self.assertEqual(store.entries[0].sequence, 2)


class TestReplay(unittest.TestCase):

    def test_duplicate_sequence(self):
        log = HashChainLog()
        log.append(100.0, "a")
        entries = list(log.entries) + list(log.entries)
        verdict: ReplayVerdict = detect_replay(entries)
        self.assertTrue(verdict.replay)
        self.assertIn("duplicate-sequence", verdict.reason)

    def test_no_replay(self):
        log = HashChainLog()
        log.append(100.0, "a")
        log.append(101.0, "b")
        verdict = detect_replay(list(log.entries))
        self.assertFalse(verdict.replay)
        self.assertEqual(verdict.reason, "no-replay")


if __name__ == "__main__":
    unittest.main()
