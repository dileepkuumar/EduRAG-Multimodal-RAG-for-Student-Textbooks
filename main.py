"""
FastAPI backend for EduRAG.

Endpoints (spec section 9):
  GET    /health                 configuration summary (never shows secrets)
  POST   /books                  upload + index a PDF (processing runs in the background)
  GET    /books                  list books with status
  GET    /books/{book_id}        one book's status, counts, warnings
  POST   /books/{book_id}/reindex  re-run processing (e.g. after a failure)
  DELETE /books/{book_id}        remove index entries and all artifacts
  POST   /chat                   ask a question over selected books
  GET    /artifacts/{book_id}/{kind}/{name}  safe access to page images, figures, tables

Run:  uv run uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import re
from typing import Literal

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from config import credentials_configured, get_settings
from ingestion.loader import UploadError, is_valid_book_id
from ingestion.registry import BookInfo
from rag.service import DISCLOSURE, EduRAGService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("edurag.api")

app = FastAPI(title="EduRAG API", version="0.1.0",
              description="Multimodal RAG over uploaded textbooks (deterministic, non-agentic).")

ARTIFACT_KINDS = {"pages", "figures", "tables"}
ARTIFACT_NAME_RE = re.compile(r"^p\d{4}(?:_(?:fig|table)\d{2})?\.(?:png|jpg|csv)$")

_service: EduRAGService | None = None


def get_service() -> EduRAGService:
    """Single service per process (Chroma needs one client per folder)."""
    global _service
    if _service is None:
        _service = EduRAGService(get_settings())
    return _service


# ------------------------------------------------------------------ schemas
class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    book_ids: list[str] = Field(min_length=1, max_length=20)
    history: list[ChatTurn] = Field(default_factory=list, max_length=40)
    language: Literal["English", "Hindi", "Telugu"] = "English"
    simple: bool = False


class UploadResponse(BaseModel):
    book: BookInfo
    duplicate: bool
    message: str


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health(service: EduRAGService = Depends(get_service)) -> dict:
    s = service.settings
    return {
        "status": "ok",
        "credentials_configured": credentials_configured(),
        "chat_model": s.chat_model,
        "vision_model": s.vision_model,
        "embedding_provider": s.embedding_provider,
        "embedding_model": s.active_embedding_model,
        "reranker": s.reranker_model or None,
        "books": len(service.list_books()),
        "disclosure": DISCLOSURE,
    }


@app.post("/books", response_model=UploadResponse)
async def upload_book(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    title: str | None = Form(None),
    subject: str | None = Form(None),
    grade: str | None = Form(None),
    service: EduRAGService = Depends(get_service),
) -> UploadResponse:
    limit = service.settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)      # never read more than the limit + 1 byte
    try:
        book, duplicate = service.add_book(data, file.filename or "book.pdf", title, subject, grade)
    except UploadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if duplicate and book.status != "failed":
        return UploadResponse(book=book, duplicate=True,
                              message="This exact file was already uploaded; using the existing index.")
    service.registry.update(book.book_id, status="queued", stage="queued", progress=0.0,
                            message="Waiting to be processed")
    background.add_task(service.ingest, book.book_id)   # runs after the response is sent
    return UploadResponse(book=service.get_book(book.book_id), duplicate=duplicate,
                          message="Upload accepted; processing started.")


@app.get("/books", response_model=list[BookInfo])
def list_books(service: EduRAGService = Depends(get_service)) -> list[BookInfo]:
    return service.list_books()


@app.get("/books/{book_id}", response_model=BookInfo)
def get_book(book_id: str, service: EduRAGService = Depends(get_service)) -> BookInfo:
    book = service.get_book(book_id)
    if book is None:
        raise HTTPException(status_code=404, detail="Book not found.")
    return book


@app.post("/books/{book_id}/reindex", response_model=BookInfo)
def reindex_book(book_id: str, background: BackgroundTasks,
                 service: EduRAGService = Depends(get_service)) -> BookInfo:
    book = service.get_book(book_id)
    if book is None:
        raise HTTPException(status_code=404, detail="Book not found.")
    if book.status in ("queued", "processing"):
        raise HTTPException(status_code=409, detail="Book is already being processed.")
    service.registry.update(book_id, status="queued", stage="queued", progress=0.0,
                            message="Waiting to be processed")
    background.add_task(service.ingest, book_id)
    return service.get_book(book_id)


@app.delete("/books/{book_id}")
def delete_book(book_id: str, service: EduRAGService = Depends(get_service)) -> dict:
    book = service.get_book(book_id)
    if book is None:
        raise HTTPException(status_code=404, detail="Book not found.")
    if book.status == "processing":
        raise HTTPException(status_code=409, detail="Wait for processing to finish before deleting.")
    service.delete_book(book_id)
    return {"deleted": book_id}


@app.post("/chat")
def chat(request: ChatRequest, service: EduRAGService = Depends(get_service)) -> dict:
    book_ids = [b for b in request.book_ids if is_valid_book_id(b)]
    if not book_ids:
        raise HTTPException(status_code=400, detail="No valid book IDs given.")
    try:
        return service.chat(
            request.question, book_ids,
            history=[t.model_dump() for t in request.history],
            language=request.language, simple=request.simple)
    except RuntimeError as exc:          # e.g. credentials missing: safe message
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        log.exception("Chat failed")
        raise HTTPException(status_code=502,
                            detail=f"The language model request failed ({type(exc).__name__}). "
                                   "Please try again.") from exc


@app.get("/artifacts/{book_id}/{kind}/{name}")
def get_artifact(book_id: str, kind: str, name: str,
                 service: EduRAGService = Depends(get_service)) -> FileResponse:
    """Serve page images, figure crops and table CSVs without exposing file paths."""
    if not is_valid_book_id(book_id) or kind not in ARTIFACT_KINDS or not ARTIFACT_NAME_RE.match(name):
        raise HTTPException(status_code=404, detail="Artifact not found.")
    root = (service.settings.books_dir / book_id).resolve()
    path = (root / kind / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found.")
    media = {"png": "image/png", "jpg": "image/jpeg", "csv": "text/csv"}[name.rsplit(".", 1)[1]]
    return FileResponse(path, media_type=media)
