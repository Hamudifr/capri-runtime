"""Tests for capri_runtime.content_hash_cache - path-independent content cache."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from capri_runtime.content_hash_cache import (
    CacheEntry,
    ContentHashCache,
    ContentHashCacheError,
    content_hash,
    extract_with_cache,
    hash_reader,
)


class ContentHashTests(unittest.TestCase):

    def test_deterministic(self) -> None:
        self.assertEqual(content_hash(b"abc"), content_hash(b"abc"))

    def test_str_matches_bytes(self) -> None:
        self.assertEqual(content_hash("hello"), content_hash(b"hello"))

    def test_content_change_changes_hash(self) -> None:
        self.assertNotEqual(content_hash(b"a"), content_hash(b"b"))

    def test_hex_length(self) -> None:
        self.assertEqual(len(content_hash(b"x")), 64)

    def test_invalid_input_rejected(self) -> None:
        with self.assertRaises(ContentHashCacheError):
            content_hash(123)
        with self.assertRaises(ContentHashCacheError):
            content_hash(True)

    def test_hash_reader_streaming(self) -> None:
        data = b"the quick brown fox" * 100
        chunks = iter([data[i:i + 8] for i in range(0, len(data), 8)] + [b""])
        digest = hash_reader(lambda _: next(chunks))
        self.assertEqual(digest, content_hash(data))


class InMemoryCacheTests(unittest.TestCase):

    def test_put_get_hit(self) -> None:
        cache = ContentHashCache()
        h = content_hash(b"doc")
        cache.put_value(h, "/a.txt", "text")
        self.assertEqual(cache.get(h), "text")
        self.assertEqual(cache.hits, 1)
        self.assertEqual(cache.misses, 0)

    def test_miss_on_absent_hash(self) -> None:
        cache = ContentHashCache()
        self.assertIsNone(cache.get(content_hash(b"absent")))
        self.assertEqual(cache.misses, 1)

    def test_path_independent_rename(self) -> None:
        cache = ContentHashCache()
        h = content_hash(b"report")
        cache.put_value(h, "/old/report.pdf", "v")
        self.assertEqual(cache.get(h), "v")  # same content, any path -> hit

    def test_auto_invalidation_on_change(self) -> None:
        cache = ContentHashCache()
        cache.put_value(content_hash(b"v1"), "/f", "v")
        self.assertIsNone(cache.get(content_hash(b"v2")))  # changed -> miss

    def test_size(self) -> None:
        cache = ContentHashCache()
        cache.put_value(content_hash(b"a"), "/a", 1)
        cache.put_value(content_hash(b"b"), "/b", 2)
        self.assertEqual(cache.size, 2)

    def test_clear(self) -> None:
        cache = ContentHashCache()
        h = content_hash(b"a")
        cache.put_value(h, "/a", 1)
        cache.clear()
        self.assertIsNone(cache.get(h))

    def test_invalid_hash_rejected(self) -> None:
        cache = ContentHashCache()
        with self.assertRaises(ContentHashCacheError):
            cache.get("short")
        with self.assertRaises(ContentHashCacheError):
            cache.put_value("bad", "/p", "v")


class FileBackedCacheTests(unittest.TestCase):

    def test_persists_across_instances(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cache = ContentHashCache(cache_dir=d)
            h = content_hash(b"persist")
            cache.put_value(h, "/src.txt", "payload")
            self.assertTrue((Path(d) / f"{h}.json").is_file())
            fresh = ContentHashCache(cache_dir=d)
            self.assertEqual(fresh.get(h), "payload")

    def test_corruption_is_a_miss(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            bad_hash = content_hash(b"corrupt")
            Path(d, f"{bad_hash}.json").write_text("{ not json", encoding="utf-8")
            cache = ContentHashCache(cache_dir=d)
            self.assertIsNone(cache.get(bad_hash))
            self.assertEqual(cache.misses, 1)

    def test_invalid_cache_dir_rejected(self) -> None:
        with self.assertRaises(ContentHashCacheError):
            ContentHashCache(cache_dir=123)


class ServiceLayerTests(unittest.TestCase):

    def test_miss_computes_then_hit(self) -> None:
        cache = ContentHashCache()
        calls = {"n": 0}
        def compute(path):
            calls["n"] += 1
            return f"text of {path}"
        h = content_hash(b"doc")
        v1 = extract_with_cache(compute, "/a.txt", h, cache=cache)
        v2 = extract_with_cache(compute, "/a.txt", h, cache=cache)
        self.assertEqual(v1, v2)
        self.assertEqual(calls["n"], 1)  # second call was a cache hit

    def test_bypass_computes_every_time(self) -> None:
        cache = ContentHashCache()
        calls = {"n": 0}
        def compute(path):
            calls["n"] += 1
            return "fresh"
        h = content_hash(b"fresh")
        extract_with_cache(compute, "/x", h, cache=cache, cache_enabled=False)
        extract_with_cache(compute, "/x", h, cache=cache, cache_enabled=False)
        self.assertEqual(calls["n"], 2)

    def test_invalid_compute_fn_rejected(self) -> None:
        cache = ContentHashCache()
        with self.assertRaises(ContentHashCacheError):
            extract_with_cache("nope", "/x", content_hash(b"x"), cache=cache)


class CacheEntryTests(unittest.TestCase):

    def test_invalid_hash_rejected(self) -> None:
        with self.assertRaises(ContentHashCacheError):
            CacheEntry("short", "/p", "v")

    def test_invalid_source_path_rejected(self) -> None:
        with self.assertRaises(ContentHashCacheError):
            CacheEntry(content_hash(b"x"), "p" * 1025, "v")


if __name__ == "__main__":
    unittest.main()
