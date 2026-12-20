import unittest

from capri_runtime.memory_retrieval import (
    MemoryDoc,
    MemoryIndex,
    MemoryRetrievalError,
)


class MemoryRetrievalTfidfTests(unittest.TestCase):
    def setUp(self):
        self.index = MemoryIndex([
            MemoryDoc("gojo", "Gojo blindfold six eyes domain expansion"),
            MemoryDoc("capri", "Capri agent runtime evidence ledger memory"),
            MemoryDoc("cooking", "pasta tomato basil cooking recipe"),
        ])

    def test_relevant_doc_ranks_first(self):
        hits = self.index.retrieve("six eyes domain")
        self.assertTrue(hits)
        self.assertEqual(hits[0].doc_id, "gojo")
        self.assertGreater(hits[0].score, 0.0)
        self.assertLessEqual(hits[0].score, 1.0)

    def test_no_overlap_returns_empty(self):
        self.assertEqual(self.index.retrieve("quantum chromodynamics"), ())

    def test_stopword_only_query_returns_empty(self):
        self.assertEqual(self.index.retrieve("the and of"), ())

    def test_top_k_bounds_enforced(self):
        with self.assertRaises(MemoryRetrievalError):
            self.index.retrieve("capri", top_k=0)
        with self.assertRaises(MemoryRetrievalError):
            self.index.retrieve("capri", top_k=True)

    def test_add_replace_and_remove(self):
        self.index.add(MemoryDoc("capri", "replaced zebra content"))
        self.assertEqual(self.index.size, 3)
        self.assertEqual(self.index.retrieve("zebra")[0].doc_id, "capri")
        self.assertTrue(self.index.remove("capri"))
        self.assertFalse(self.index.remove("capri"))
        self.assertEqual(self.index.retrieve("zebra"), ())

    def test_invalid_doc_rejected(self):
        with self.assertRaises(MemoryRetrievalError):
            MemoryDoc("", "text")
        with self.assertRaises(MemoryRetrievalError):
            self.index.add("not a doc")


if __name__ == "__main__":
    unittest.main()
