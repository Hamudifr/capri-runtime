"""Fast memory retrieval over the knowledge foundation.

This is the retrieval layer for the agent: given a query, it ranks the
durable knowledge extraction/consolidation (principle: docs/principles/fact-extraction-provenance.md)
foundation (facts and graph neurons) by lexical relevance, returning the
most relevant items with a bounded score.

It is a deterministic, offline, stdlib-only **TF-IDF cosine** retriever:

* Tokens are lowercased word tokens (letters/digits), with a small set of
  stopwords removed for signal.
* Each document (a fact's subject+predicate+value, or a neuron's
  title+notes+tags) is scored against the query using term-frequency /
  inverse-document-frequency weighting and cosine similarity.
* Results are bounded and sorted by descending score; ties break on a stable
  document id so ordering is deterministic.

This complements, not replaces, the knowledge graph: the graph stores
structure and provenance; this retrieves the relevant slice of it for a
question. It ranks; it does not assert truth — relevance is not evidence.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from capri_core.validation import contains_surrogate


class MemoryRetrievalError(ValueError):
    """Retrieval input violates the bounded contract."""


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "is",
    "are", "was", "were", "be", "been", "being", "this", "that", "it",
    "as", "at", "by", "with", "from", "has", "have", "had", "not", "no",
})

_MAX_DOCS = 5000
_MAX_QUERY = 500
_MAX_TOKENS_PER_DOC = 2000
_MAX_RESULTS = 50


def _tokenize(text: str) -> tuple[str, ...]:
    if contains_surrogate(text):
        raise MemoryRetrievalError("text contains invalid Unicode")
    tokens = tuple(_TOKEN_RE.findall(text.lower()))
    if len(tokens) > _MAX_TOKENS_PER_DOC:
        tokens = tokens[:_MAX_TOKENS_PER_DOC]
    return tuple(t for t in tokens if t not in _STOPWORDS)


@dataclass(frozen=True, slots=True)
class MemoryDoc:
    """One retrievable knowledge item."""

    doc_id: str
    text: str
    metadata: dict = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if type(self.doc_id) is not str or not self.doc_id.strip() or len(self.doc_id) > 128:
            raise MemoryRetrievalError("doc_id is invalid")
        if type(self.text) is not str or len(self.text) > 8000:
            raise MemoryRetrievalError("text is invalid")
        if contains_surrogate(self.text):
            raise MemoryRetrievalError("text contains invalid Unicode")
        if self.metadata is None:
            object.__setattr__(self, "metadata", {})
        elif type(self.metadata) is not dict:
            raise MemoryRetrievalError("metadata must be a mapping")


@dataclass(frozen=True, slots=True)
class RetrievalHit:
    """A ranked retrieval result."""

    doc_id: str
    score: float
    text: str
    metadata: dict

    def __post_init__(self) -> None:
        if isinstance(self.score, bool) or not isinstance(self.score, (int, float)):
            raise MemoryRetrievalError("score must be a number")
        if not 0.0 <= float(self.score) <= 1.0:
            raise MemoryRetrievalError("score must be between zero and one")


@dataclass(slots=True)
class MemoryIndex:
    """A bounded TF-IDF retrieval index over knowledge documents."""

    _docs: dict[str, MemoryDoc] = None  # type: ignore[assignment]
    _tokens: dict[str, tuple[str, ...]] = None  # type: ignore[assignment]
    _tf: dict[str, dict[str, int]] = None  # type: ignore[assignment]
    _idf: dict[str, float] = None  # type: ignore[assignment]
    _norms: dict[str, float] = None  # type: ignore[assignment]
    _df: dict[str, int] = None  # type: ignore[assignment]
    _n_docs: int = 0

    def __init__(self, docs=()) -> None:
        object.__setattr__(self, "_docs", {})
        object.__setattr__(self, "_tokens", {})
        object.__setattr__(self, "_tf", {})
        object.__setattr__(self, "_idf", {})
        object.__setattr__(self, "_norms", {})
        object.__setattr__(self, "_df", {})
        object.__setattr__(self, "_n_docs", 0)
        for doc in docs:
            self.add(doc)

    def _idf_for(self, token: str) -> float:
        df = self._df.get(token, 0)
        return math.log((self._n_docs + 1) / (df + 1)) + 1.0

    def _norm_of(self, tf: dict[str, int]) -> float:
        norm = math.sqrt(sum((self._idf.get(t, 0.0) ** 2) * (c ** 2)
                             for t, c in tf.items()))
        return norm if norm > 0 else 0.0

    def add(self, doc: MemoryDoc) -> None:
        """Index a single document (idempotent on doc_id)."""
        if type(doc) is not MemoryDoc:
            raise MemoryRetrievalError("doc must be a MemoryDoc")
        if len(self._docs) >= _MAX_DOCS:
            raise MemoryRetrievalError("index reached the document limit")
        if doc.doc_id in self._docs:
            self.remove(doc.doc_id)
        toks = _tokenize(doc.text)
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        self._docs[doc.doc_id] = doc
        self._tokens[doc.doc_id] = toks
        self._tf[doc.doc_id] = tf
        self._n_docs += 1
        # Update document frequency and IDF incrementally for this doc's terms.
        for t in tf:
            self._df[t] = self._df.get(t, 0) + 1
            self._idf[t] = self._idf_for(t)
        self._norms[doc.doc_id] = self._norm_of(tf)

    def remove(self, doc_id: str) -> bool:
        if doc_id not in self._docs:
            return False
        del self._docs[doc_id]
        toks = self._tokens.pop(doc_id, ())
        del self._tf[doc_id]
        self._norms.pop(doc_id, None)
        self._n_docs -= 1
        # Decrement document frequency for this doc's terms and refresh IDF.
        for t in set(toks):
            self._df[t] = self._df.get(t, 1) - 1
            if self._df[t] <= 0:
                self._df.pop(t, None)
                self._idf.pop(t, None)
            else:
                self._idf[t] = self._idf_for(t)
        return True

    @property
    def size(self) -> int:
        return len(self._docs)

    def retrieve(self, query: str, *, top_k: int = 10) -> tuple[RetrievalHit, ...]:
        """Return the top-k documents by cosine relevance to ``query``."""
        if type(query) is not str or len(query) > _MAX_QUERY:
            raise MemoryRetrievalError("query is invalid")
        if type(top_k) is not int or not 1 <= top_k <= _MAX_RESULTS:
            raise MemoryRetrievalError("top_k must be within bounds")
        q_tokens = _tokenize(query)
        if not q_tokens:
            return ()
        q_tf: dict[str, int] = {}
        for t in q_tokens:
            q_tf[t] = q_tf.get(t, 0) + 1
        q_norm = math.sqrt(sum((self._idf.get(t, 0.0) ** 2) * (c ** 2)
                               for t, c in q_tf.items()))
        if q_norm == 0:
            return ()

        hits: list[RetrievalHit] = []
        for doc_id, tf in self._tf.items():
            norm = self._norms.get(doc_id, 0.0)
            if norm == 0:
                continue
            dot = 0.0
            for t, c in q_tf.items():
                if t in tf:
                    dot += self._idf.get(t, 0.0) * c * tf[t]
            score = dot / (q_norm * norm)
            if score > 0:
                doc = self._docs[doc_id]
                hits.append(RetrievalHit(doc_id, score, doc.text, doc.metadata))
        hits.sort(key=lambda h: (-h.score, h.doc_id))
        return tuple(hits[:top_k])

    def from_facts(self, facts) -> "MemoryIndex":
        """Build an index from extracted facts (subject + predicate + value)."""
        for fact in facts:
            doc = MemoryDoc(
                doc_id=getattr(fact, "fact_id", "") or f"fact-{id(fact)}",
                text=f"{fact.subject} {fact.predicate} {fact.value}",
                metadata={"source": fact.source, "confidence": fact.confidence},
            )
            self.add(doc)
        return self

    def from_neurons(self, neurons) -> "MemoryIndex":
        """Build an index from graph neurons (title + notes + tags)."""
        for neuron in neurons:
            tags = " ".join(getattr(neuron, "tags", ()) or ())
            doc = MemoryDoc(
                doc_id=getattr(neuron, "neuron_id", "") or f"neuron-{id(neuron)}",
                text=f"{neuron.title} {neuron.notes} {tags}",
                metadata={"kind": neuron.kind, "layer": neuron.layer},
            )
            self.add(doc)
        return self
