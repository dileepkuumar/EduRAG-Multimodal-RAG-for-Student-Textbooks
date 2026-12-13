"""
Persistent Chroma index + LangChain record manager (reference rag_document_updates.py, strategy 3).

* Chroma stores vectors + metadata on disk under database/chroma.
* SQLRecordManager remembers which document hashes were indexed for which
  book (`source_id_key="book_id"`). Re-indexing identical content is skipped,
  changed chunks are replaced, and removed chunks are cleaned up.
* Every query is filtered by book_id, so books stay isolated.
"""

from __future__ import annotations

import threading

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_classic.indexes import SQLRecordManager
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.indexing import index

from ingestion.records import SourceRecord


def book_filter(book_ids: list[str], content_types: list[str] | None = None) -> dict:
    """Chroma `where` clause restricting results to the selected books (and types)."""
    clauses: list[dict] = [{"book_id": {"$in": list(book_ids)}}]
    if content_types:
        clauses.append({"content_type": {"$in": list(content_types)}})
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class VectorIndex:
    def __init__(self, persist_dir: str, record_manager_url: str,
                 embeddings: Embeddings, collection_name: str):
        # One PersistentClient per process: Chroma does not like two clients
        # pointing at the same folder.
        self.client = chromadb.PersistentClient(
            path=persist_dir, settings=ChromaSettings(anonymized_telemetry=False))
        self.store = Chroma(
            client=self.client,
            collection_name=collection_name,
            embedding_function=embeddings,
            collection_metadata={"hnsw:space": "cosine"},
        )
        self.record_manager = SQLRecordManager(
            namespace=f"chroma/{collection_name}", db_url=record_manager_url)
        self.record_manager.create_schema()
        self._lock = threading.Lock()
        # Bumped on every change so cached BM25 indexes know they are stale.
        self.version = 0

    # ------------------------------------------------------------------ write
    def index_records(self, records: list[SourceRecord]) -> dict:
        """Add/replace a book's records. Identical content is not re-embedded."""
        docs = [r.to_document() for r in records]
        with self._lock:
            result = index(
                docs,
                self.record_manager,
                self.store,
                cleanup="incremental",      # remove this book's chunks that disappeared
                source_id_key="book_id",
                key_encoder="sha256",
                batch_size=64,              # embeddings are requested in batches
            )
            self.version += 1
        return result

    def delete_book(self, book_id: str) -> int:
        with self._lock:
            keys = self.record_manager.list_keys(group_ids=[book_id])
            if keys:
                self.store.delete(ids=keys)
                self.record_manager.delete_keys(keys)
            # Belt and braces: remove anything else tagged with this book.
            leftover = self.store.get(where={"book_id": book_id}, include=[])["ids"]
            if leftover:
                self.store.delete(ids=leftover)
            self.version += 1
        return len(keys) + len(leftover)

    # ------------------------------------------------------------------- read
    def get_documents(self, where: dict) -> list[Document]:
        data = self.store.get(where=where, include=["documents", "metadatas"])
        return [Document(page_content=text, metadata=meta or {}, id=_id)
                for _id, text, meta in zip(data["ids"], data["documents"], data["metadatas"])]

    def count(self, book_id: str | None = None) -> int:
        if book_id is None:
            return self.store._collection.count()
        return len(self.store.get(where={"book_id": book_id}, include=[])["ids"])

    def similarity_search(self, query: str, k: int, where: dict) -> list[Document]:
        return self.store.similarity_search(query, k=k, filter=where)
