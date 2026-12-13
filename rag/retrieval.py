"""
Hybrid, book-filtered, multimodal retrieval (reference retrieval_experiment.py).

  question ──► follow-up rewrite (deterministic, no LLM)
           ──► dense search (Chroma, filtered by book_id)  ┐
           ──► sparse BM25 search (same books)             ┼► EnsembleRetriever (RRF)
           ──► extra dense search over image/table/page records (so visuals are not crowded out)
           ──► optional cross-encoder rerank
           ──► dedupe, add neighbouring text chunks, enforce a context budget
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field

from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_community.retrievers.bm25 import BM25Retriever
from langchain_core.documents import Document

from config import Settings
from ingestion.records import SourceRecord
from rag.vectorstore import VectorIndex, book_filter

FOLLOW_UP_RE = re.compile(
    r"\b(it|its|this|that|these|those|they|them|their|he|she|his|her|above|previous|"
    r"explain more|tell me more|simpler|how so)\b", re.IGNORECASE)


def rewrite_follow_up(question: str, history: list[dict]) -> str:
    """
    Deterministic follow-up rewrite: if the question is short or uses a pronoun
    and there is a previous user question, search with both together.
    "What does it produce?" after "What is a zorblat?" ->
    "What is a zorblat? What does it produce?"
    """
    previous = [h["content"] for h in history if h.get("role") == "user"]
    if not previous:
        return question
    words = question.split()
    if len(words) <= 6 or FOLLOW_UP_RE.search(question):
        return f"{previous[-1]} {question}"
    return question


def bm25_tokenize(text: str) -> list[str]:
    """Lowercase word tokens so 'Zorblat.' and 'zorblat' match."""
    return re.findall(r"\w+", text.lower())


@dataclass
class RetrievedRecord:
    record: SourceRecord
    rank: int
    via: list[str] = field(default_factory=list)   # "hybrid", "visual", "neighbour"


class HybridRetriever:
    def __init__(self, index: VectorIndex, settings: Settings, reranker=None):
        self.index = index
        self.settings = settings
        self.reranker = reranker          # object with .predict(list[(q, text)]) or None
        self._bm25_cache: dict[tuple, BM25Retriever] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------ BM25 cache
    def _bm25(self, book_ids: list[str]) -> BM25Retriever | None:
        key = (tuple(sorted(book_ids)), self.index.version)
        with self._lock:
            if key not in self._bm25_cache:
                docs = self.index.get_documents(book_filter(book_ids))
                if not docs:
                    return None
                # Drop caches for older index versions.
                self._bm25_cache = {k: v for k, v in self._bm25_cache.items()
                                    if k[1] == self.index.version}
                self._bm25_cache[key] = BM25Retriever.from_documents(
                    docs, k=self.settings.sparse_k, preprocess_func=bm25_tokenize)
            return self._bm25_cache[key]

    # ------------------------------------------------------------- retrieve
    def retrieve(self, query: str, book_ids: list[str]) -> list[RetrievedRecord]:
        if not book_ids or not query.strip():
            return []
        s = self.settings
        where = book_filter(book_ids)

        dense = self.index.store.as_retriever(
            search_type="similarity", search_kwargs={"k": s.dense_k, "filter": where})
        sparse = self._bm25(book_ids)
        if sparse is None:
            return []
        hybrid = EnsembleRetriever(
            retrievers=[dense, sparse], weights=[s.dense_weight, s.sparse_weight],
            id_key="record_id")
        # Same as hybrid.invoke(query), but we keep the two ranked lists so we
        # can make sure each retriever's best hits survive the fusion (RRF can
        # bury a strong keyword-only match under documents found by both).
        dense_docs = dense.invoke(query)
        sparse_docs = sparse.invoke(query)
        fused: list[Document] = hybrid.weighted_reciprocal_rank([dense_docs, sparse_docs])
        must_keep = {d.metadata.get("record_id") for d in dense_docs[:2] + sparse_docs[:2]}

        # Visual evidence is searched separately so long text chunks don't push
        # every figure/table out of the top-k.
        visual = self.index.similarity_search(
            query, k=s.visual_k, where=book_filter(book_ids, ["image", "table", "page"]))

        candidates: list[tuple[Document, str]] = [(d, "hybrid") for d in fused]
        candidates += [(d, "visual") for d in visual]

        # Deduplicate by record_id while keeping the first (best) position.
        seen: dict[str, RetrievedRecord] = {}
        for doc, via in candidates:
            rid = doc.metadata.get("record_id")
            if not rid:
                continue
            if rid in seen:
                seen[rid].via.append(via)
                continue
            # Safety net: never return another book's record, even if a filter failed.
            if doc.metadata.get("book_id") not in book_ids:
                continue
            seen[rid] = RetrievedRecord(SourceRecord.from_document(doc), len(seen), [via])
        results = list(seen.values())

        if self.reranker is not None and results:
            scores = self.reranker.predict([(query, r.record.searchable_text) for r in results])
            results = [r for _, r in sorted(zip(scores, results), key=lambda x: -float(x[0]))]

        # Keep the top fused hits (always including each retriever's top-2)
        # plus the separately searched visual hits.
        hybrid_hits = [r for r in results if "hybrid" in r.via]
        top = hybrid_hits[: s.final_k]
        for r in hybrid_hits[s.final_k:]:
            if r.record.record_id in must_keep:
                top.append(r)
        extras = [r for r in results if "hybrid" not in r.via][: s.visual_k]
        selected = top + extras
        selected = self._add_neighbours(selected, book_ids)
        selected = self._apply_budget(selected)
        for i, r in enumerate(selected):
            r.rank = i
        return selected

    def _add_neighbours(self, selected: list[RetrievedRecord], book_ids: list[str]) -> list[RetrievedRecord]:
        """Add the chunks just before/after the top-2 text hits (nearby context)."""
        have = {r.record.record_id for r in selected}
        additions: list[RetrievedRecord] = []
        for r in [x for x in selected if x.record.content_type == "text"][:2]:
            idx = r.record.chunk_index
            if idx is None:
                continue
            where = {"$and": [{"book_id": r.record.book_id},
                              {"chunk_index": {"$in": [idx - 1, idx + 1]}}]}
            for doc in self.index.get_documents(where):
                rid = doc.metadata.get("record_id")
                if rid not in have and doc.metadata.get("book_id") in book_ids:
                    have.add(rid)
                    additions.append(RetrievedRecord(SourceRecord.from_document(doc), 0, ["neighbour"]))
        return selected + additions

    def _apply_budget(self, selected: list[RetrievedRecord]) -> list[RetrievedRecord]:
        """Stop adding evidence once the character budget is used up."""
        out, used = [], 0
        for r in selected:
            size = len(r.record.searchable_text)
            if out and used + size > self.settings.max_context_chars:
                continue
            out.append(r)
            used += size
        return out


def load_reranker(model_name: str):
    """Optional cross-encoder reranker (needs the local-embeddings extra)."""
    if not model_name:
        return None
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError("RERANKER_MODEL needs: uv sync --extra local-embeddings") from exc
    return CrossEncoder(model_name)
