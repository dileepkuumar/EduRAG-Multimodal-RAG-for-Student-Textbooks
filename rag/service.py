"""
EduRAGService: the single object the API (and evaluation script) talks to.

It wires together the registry, the Chroma index, the hybrid retriever, the
vision describer and the answer generator. Models are created lazily, so the
app can start, list books and show clear errors even before credentials are set.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import asdict
from typing import Callable

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from config import Settings, credentials_configured
from ingestion.captioning import VisionDescriber
from ingestion.loader import UploadError, is_valid_book_id, validate_pdf_bytes
from ingestion.pipeline import book_paths, ingest_book
from ingestion.registry import BookInfo, BookRegistry
from rag.generation import build_messages, generate_answer
from rag.models import (
    embedding_namespace, get_base_embeddings, get_model_from_gcp, with_embedding_cache,
)
from rag.retrieval import HybridRetriever, load_reranker, rewrite_follow_up
from rag.tables import compute_for_tables
from rag.vectorstore import VectorIndex

DISCLOSURE = ("Retrieved textbook excerpts and images are sent to the configured "
              "model provider (Google Gemini) to generate answers.")


class LazyEmbeddings(Embeddings):
    """Create the real embedding client on first use (lets the app boot without keys)."""

    def __init__(self, factory: Callable[[], Embeddings]):
        self._factory = factory
        self._impl: Embeddings | None = None

    def _get(self) -> Embeddings:
        if self._impl is None:
            try:
                self._impl = self._factory()
            except Exception as exc:
                raise RuntimeError(
                    "Embedding model unavailable. Check GOOGLE_API_KEY / Vertex settings "
                    f"in .env ({type(exc).__name__}).") from exc
        return self._impl

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._get().embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._get().embed_query(text)


class EduRAGService:
    def __init__(
        self,
        settings: Settings,
        embeddings: Embeddings | None = None,
        chat_llm: BaseChatModel | None = None,
        vision_llm: BaseChatModel | None = None,
        reranker=None,
    ):
        """Pass models explicitly in tests; leave them None to use Gemini from .env."""
        self.settings = settings
        settings.ensure_dirs()
        self.registry = BookRegistry(settings.registry_path)

        namespace = embedding_namespace(settings)
        if embeddings is None:
            embeddings = LazyEmbeddings(
                lambda: with_embedding_cache(get_base_embeddings(settings), settings, namespace))
        # One Chroma collection per embedding model: vectors from different
        # models must never be mixed.
        self.index = VectorIndex(
            str(settings.chroma_dir), settings.record_manager_url, embeddings,
            collection_name=f"edurag_{namespace}")
        if reranker is None and settings.reranker_model:
            reranker = load_reranker(settings.reranker_model)
        self.retriever = HybridRetriever(self.index, settings, reranker=reranker)
        self._chat_llm = chat_llm
        self._vision_llm = vision_llm
        self._recover_interrupted()

    # ------------------------------------------------------------- models
    def chat_llm(self) -> BaseChatModel:
        if self._chat_llm is None:
            if not credentials_configured():
                raise RuntimeError("Gemini credentials are not configured. Copy .env.example "
                                   "to .env and set GOOGLE_API_KEY (or Vertex AI settings).")
            self._chat_llm = get_model_from_gcp(self.settings.chat_model, self.settings)
        return self._chat_llm

    def describer(self) -> VisionDescriber | None:
        if self._vision_llm is None:
            if not credentials_configured():
                return None    # ingestion continues, figures get "description unavailable"
            self._vision_llm = get_model_from_gcp(self.settings.vision_model, self.settings)
        return VisionDescriber(self._vision_llm, self.settings.cache_dir,
                               self.settings.vision_model, self.settings.vision_request_interval)

    def _recover_interrupted(self) -> None:
        """Books still 'processing' after a restart were interrupted; say so."""
        for book in self.registry.list():
            if book.status in ("processing", "queued"):
                self.registry.update(book.book_id, status="failed", stage="failed",
                                     message="Processing was interrupted (server restarted). "
                                             "Use 'Re-process' to try again.")

    # -------------------------------------------------------------- books
    def add_book(self, data: bytes, filename: str, title: str | None = None,
                 subject: str | None = None, grade: str | None = None) -> tuple[BookInfo, bool]:
        """Validate and store an upload. Returns (book, is_duplicate)."""
        s = self.settings
        pdf = validate_pdf_bytes(data, filename, s.max_upload_mb, s.max_pages)
        existing = self.registry.get(pdf.book_id)
        if existing is not None:
            return existing, True        # identical file already uploaded: no re-indexing
        book_dir, _, pdf_path = book_paths(s, pdf.book_id)
        book_dir.mkdir(parents=True, exist_ok=True)
        pdf_path.write_bytes(data)
        book = BookInfo(
            book_id=pdf.book_id, file_hash=pdf.file_hash, filename=pdf.filename,
            title=(title or "").strip()[:120] or pdf.filename.removesuffix(".pdf"),
            subject=(subject or "").strip()[:60] or None,
            grade=(grade or "").strip()[:20] or None,
            page_count=pdf.page_count,
        )
        self.registry.add(book)
        return book, False

    def ingest(self, book_id: str) -> BookInfo | None:
        ingest_book(book_id, self.settings, self.registry, self.index, self.describer())
        return self.registry.get(book_id)

    def delete_book(self, book_id: str) -> bool:
        if not is_valid_book_id(book_id) or self.registry.get(book_id) is None:
            return False
        self.index.delete_book(book_id)
        book_dir, _, _ = book_paths(self.settings, book_id)
        shutil.rmtree(book_dir, ignore_errors=True)
        self.registry.remove(book_id)
        return True

    def list_books(self) -> list[BookInfo]:
        return self.registry.list()

    def get_book(self, book_id: str) -> BookInfo | None:
        return self.registry.get(book_id) if is_valid_book_id(book_id) else None

    # --------------------------------------------------------------- chat
    def chat(self, question: str, book_ids: list[str], history: list[dict] | None = None,
             language: str = "English", simple: bool = False) -> dict:
        history = history or []
        question = question.strip()
        timings: dict[str, float] = {}
        t0 = time.perf_counter()

        if not question:
            return self._reply("Please type a question.", "empty_question")
        books = {b.book_id: b for b in self.registry.list() if b.book_id in set(book_ids)}
        ready = [bid for bid, b in books.items() if b.status == "ready"]
        if not ready:
            return self._reply("Please select at least one textbook that has finished processing.",
                               "no_books")

        # 1. Retrieval (deterministic follow-up rewrite + hybrid search).
        query = rewrite_follow_up(question, history)
        retrieved = self.retriever.retrieve(query, ready)
        timings["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if not retrieved:
            return self._reply("I could not find anything about this in the selected textbook(s).",
                               "insufficient_evidence", query=query, timings=timings)

        # 2. Exact table arithmetic on the ORIGINAL CSVs (no generated code).
        tables = [(r.record.record_id, self.settings.data_dir / r.record.table_path)
                  for r in retrieved if r.record.content_type == "table" and r.record.table_path]
        facts = compute_for_tables(question, tables)

        # 3. Multimodal prompt with the original images, then generation.
        titles = {bid: b.title for bid, b in books.items()}
        messages, source_map, fact_map = build_messages(
            question, retrieved, facts, history, self.settings.data_dir, titles,
            language=language, simple=simple,
            max_images=self.settings.max_images_in_prompt,
            history_turns=self.settings.history_turns)
        t1 = time.perf_counter()
        generated = generate_answer(self.chat_llm(), messages, source_map, fact_map)
        timings["generation_ms"] = round((time.perf_counter() - t1) * 1000, 1)
        timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        citations = [asdict(c) for c in generated.citations]
        for c in citations:
            c["book_title"] = titles.get(c["book_id"], c["filename"])
        return self._reply(
            generated.answer, generated.status, query=query, timings=timings,
            citations=citations,
            visuals=[c for c in citations if c["content_type"] in ("image", "table", "page")],
            computed=[asdict(f) for f in facts],
            invalid_citations=generated.invalid_citations,
            retrieved=[{"record_id": r.record.record_id, "content_type": r.record.content_type,
                        "page_number": r.record.page_number, "book_id": r.record.book_id,
                        "via": r.via} for r in retrieved],
        )

    @staticmethod
    def _reply(answer: str, status: str, **extra) -> dict:
        base = {"answer": answer, "status": status, "citations": [], "visuals": [],
                "computed": [], "invalid_citations": [], "retrieved": [], "query": None,
                "timings": {}, "disclosure": DISCLOSURE}
        base.update(extra)
        return base


__all__ = ["EduRAGService", "UploadError", "DISCLOSURE"]
