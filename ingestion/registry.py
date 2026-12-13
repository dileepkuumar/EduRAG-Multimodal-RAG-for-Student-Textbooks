"""
A tiny JSON "database" of uploaded books and their processing status.

Kept as a single file (data/books.json) so it survives restarts and is easy to
inspect. Writes are atomic (write temp file, then rename) and guarded by a lock
because ingestion runs in a background thread while the API keeps serving.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class BookInfo(BaseModel):
    book_id: str
    file_hash: str
    filename: str
    title: str
    subject: str | None = None
    grade: str | None = None
    page_count: int = 0
    status: str = "queued"           # queued | processing | ready | failed
    stage: str = "queued"            # extracting | describing figures | ocr | indexing | done
    progress: float = 0.0            # 0..1
    message: str = ""
    counts: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    unreadable_pages: list[int] = Field(default_factory=list)
    created_at: str = Field(default_factory=_now)
    updated_at: str = Field(default_factory=_now)


class BookRegistry:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.RLock()
        self._books: dict[str, BookInfo] = {}
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            self._books = {k: BookInfo(**v) for k, v in raw.items()}

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: v.model_dump() for k, v in self._books.items()},
                                  indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    def get(self, book_id: str) -> BookInfo | None:
        with self._lock:
            book = self._books.get(book_id)
            return book.model_copy(deep=True) if book else None

    def list(self) -> list[BookInfo]:
        with self._lock:
            return sorted((b.model_copy(deep=True) for b in self._books.values()),
                          key=lambda b: b.created_at)

    def add(self, book: BookInfo) -> None:
        with self._lock:
            self._books[book.book_id] = book
            self._save()

    def update(self, book_id: str, **changes) -> BookInfo | None:
        with self._lock:
            book = self._books.get(book_id)
            if book is None:
                return None
            for key, value in changes.items():
                setattr(book, key, value)
            book.updated_at = _now()
            self._save()
            return book.model_copy(deep=True)

    def remove(self, book_id: str) -> None:
        with self._lock:
            self._books.pop(book_id, None)
            self._save()
