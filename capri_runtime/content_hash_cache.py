"""Content-hash file cache - the path-independent, auto-invalidating cache, made deterministic.

ECC's ``content-hash-cache-pattern`` skill caches expensive file-processing
results (PDF parsing, text extraction, image analysis) using a **SHA-256
content hash** as the cache key. Unlike path-based caching, content hashing
survives file moves/renames and auto-invalidates when content changes: a rename
is a cache hit, a content change produces a new key and so a miss. Its
buildable core is that **cache**: the content hash as the key, ``{hash}``
storage for O(1) lookup, a frozen entry, a service-layer wrapper that keeps the
processing function pure, and graceful corruption handling (an invalid entry is
a miss, never a crash).

This module turns that pattern into a deterministic, count-backed cache.
`content_hash` computes the SHA-256 of bytes (with a streaming helper for large
inputs). `CacheEntry` is a frozen record of the hash, source path, and value.
`ContentHashCache` stores entries keyed by content hash - in memory, or
file-backed as ``{hash}.json`` - and reports hits and misses. The service
layer `extract_with_cache` wraps a pure compute function: cache check, then
compute-and-store on a miss, with the compute function never knowing about the
cache.

The point is that caching decisions become deterministic and inspectable: the
key is content identity, a hit/miss is counted, and corruption degrades to a
miss. Deterministic, offline, stdlib-only.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from capri_core.validation import contains_surrogate


class ContentHashCacheError(ValueError):
    """Content-hash cache input violates the bounded contract."""


_HASH_CHUNK_SIZE = 65536  # 64KB chunks for large inputs


def content_hash(data) -> str:
    """SHA-256 hex digest of ``data`` (bytes, or a str encoded as UTF-8)."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    if isinstance(data, bool) or not isinstance(data, (bytes, bytearray)):
        raise ContentHashCacheError("data must be bytes or a str")
    return hashlib.sha256(bytes(data)).hexdigest()


def hash_reader(read_chunk) -> str:
    """SHA-256 hex digest of a stream, fed ``read_chunk`` chunks until empty."""
    if not callable(read_chunk):
        raise ContentHashCacheError("read_chunk must be callable")
    digest = hashlib.sha256()
    while True:
        chunk = read_chunk(_HASH_CHUNK_SIZE)
        if not chunk:
            break
        if isinstance(chunk, str):
            chunk = chunk.encode("utf-8")
        digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class CacheEntry:
    """A frozen cache record: the content hash, source path, and value."""

    file_hash: str
    source_path: str
    value: object

    def __post_init__(self) -> None:
        if not isinstance(self.file_hash, str) or len(self.file_hash) != 64:
            raise ContentHashCacheError("file_hash must be a 64-char SHA-256 hex")
        if contains_surrogate(self.file_hash):
            raise ContentHashCacheError("file_hash contains invalid Unicode")
        if type(self.source_path) is not str or len(self.source_path) > 1024:
            raise ContentHashCacheError("source_path is invalid")


def _serialize(entry: CacheEntry) -> str:
    return json.dumps({"file_hash": entry.file_hash,
                       "source_path": entry.source_path,
                       "value": entry.value}, ensure_ascii=False)


def _deserialize(raw: str):
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("entry is not an object")
    return CacheEntry(data["file_hash"], data["source_path"], data["value"])


class ContentHashCache:
    """A content-hash-keyed cache, in memory or file-backed.

    When ``cache_dir`` is given, each entry is stored as ``{hash}.json`` for
    O(1) lookup with no index file; otherwise entries live in memory. A
    corrupted or invalid stored entry is treated as a miss.
    """

    def __init__(self, cache_dir=None) -> None:
        if cache_dir is not None:
            if isinstance(cache_dir, bool) or not isinstance(cache_dir, (str, Path)):
                raise ContentHashCacheError("cache_dir must be a path or None")
            cache_dir = Path(cache_dir)
            if cache_dir.exists() and not cache_dir.is_dir():
                raise ContentHashCacheError("cache_dir exists and is not a directory")
        self._cache_dir = cache_dir
        self._memory: dict = {}
        self._hits = 0
        self._misses = 0

    @property
    def hits(self) -> int:
        return self._hits

    @property
    def misses(self) -> int:
        return self._misses

    @property
    def size(self) -> int:
        if self._cache_dir is not None:
            return len(self._memory)
        return len(self._memory)

    def get(self, file_hash) -> object | None:
        """Return the cached value for ``file_hash``, or None on a miss."""
        if not isinstance(file_hash, str) or len(file_hash) != 64:
            raise ContentHashCacheError("file_hash must be a 64-char SHA-256 hex")
        entry = self._read(file_hash)
        if entry is None:
            self._misses += 1
            return None
        self._hits += 1
        return entry.value

    def _read(self, file_hash):
        if self._cache_dir is None:
            return self._memory.get(file_hash)
        cache_file = self._cache_dir / f"{file_hash}.json"
        if not cache_file.is_file():
            return None
        try:
            return _deserialize(cache_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, ValueError, KeyError, OSError,
                ContentHashCacheError):
            return None  # Corruption degrades to a miss, never a crash.

    def put(self, entry: CacheEntry) -> None:
        """Store ``entry`` under its content hash."""
        if type(entry) is not CacheEntry:
            raise ContentHashCacheError("entry must be a CacheEntry")
        if self._cache_dir is None:
            self._memory[entry.file_hash] = entry
            return
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        (self._cache_dir / f"{entry.file_hash}.json").write_text(
            _serialize(entry), encoding="utf-8")

    def put_value(self, file_hash, source_path, value) -> CacheEntry:
        """Build and store an entry from a hash, path, and value."""
        if not isinstance(file_hash, str) or len(file_hash) != 64:
            raise ContentHashCacheError("file_hash must be a 64-char SHA-256 hex")
        entry = CacheEntry(file_hash, source_path, value)
        self.put(entry)
        return entry

    def clear(self) -> None:
        self._memory.clear()
        if self._cache_dir is not None and self._cache_dir.is_dir():
            for name in os.listdir(self._cache_dir):
                if name.endswith(".json"):
                    try:
                        (self._cache_dir / name).unlink()
                    except OSError:
                        pass


def extract_with_cache(compute_fn, source_path, file_hash, *,
                       cache: ContentHashCache, cache_enabled: bool = True):
    """Service layer: cache check -> compute -> cache write.

    ``compute_fn`` is a pure function of ``source_path`` that returns a
    JSON-serializable value; it never knows about the cache. On a cache hit the
    cached value is returned; on a miss the value is computed and stored. When
    ``cache_enabled`` is false, the cache is bypassed entirely and the value is
    computed without any cache read or write.
    """
    if not callable(compute_fn):
        raise ContentHashCacheError("compute_fn must be callable")
    if not isinstance(file_hash, str) or len(file_hash) != 64:
        raise ContentHashCacheError("file_hash must be a 64-char SHA-256 hex")
    if not cache_enabled:
        return compute_fn(source_path)
    cached = cache.get(file_hash)
    if cached is not None:
        return cached
    value = compute_fn(source_path)
    cache.put_value(file_hash, source_path, value)
    return value
