"""
The source record contract (spec section 5).

Every piece of indexed evidence (text chunk, figure, table or page) becomes one
SourceRecord. It is converted to a LangChain `Document` for Chroma, where all
fields live in metadata so we can filter by book and rebuild citations later.
"""

from __future__ import annotations

import json
from typing import Literal

from langchain_core.documents import Document
from pydantic import BaseModel, Field

ContentType = Literal["text", "image", "table", "page"]


class SourceRecord(BaseModel):
    record_id: str                       # stable: <book_id>-<type>-p<page>-<n>
    book_id: str
    filename: str
    content_type: ContentType
    searchable_text: str                 # what gets embedded and BM25-indexed
    page_number: int                     # 1-based PDF page index
    page_end: int | None = None          # last page for chunks spanning pages
    printed_page_label: str | None = None  # number printed on the page, if known
    chapter: str | None = None
    section: str | None = None
    caption: str | None = None
    bbox: list[float] | None = None      # [x0, y0, x1, y1] in PDF points
    artifact_path: str | None = None     # figure/page image, relative to data_dir
    table_path: str | None = None        # structured CSV, relative to data_dir
    chunk_index: int | None = None       # order of text chunks inside a book
    extra: dict = Field(default_factory=dict)  # e.g. {"caption_status": "failed"}

    def to_document(self) -> Document:
        """Flatten into Chroma-compatible metadata (scalars only, no None)."""
        meta = self.model_dump(exclude={"searchable_text"})
        meta["bbox"] = json.dumps(self.bbox) if self.bbox else None
        meta["extra"] = json.dumps(self.extra) if self.extra else None
        clean = {k: v for k, v in meta.items() if v is not None}
        return Document(page_content=self.searchable_text, metadata=clean)

    @classmethod
    def from_document(cls, doc: Document) -> "SourceRecord":
        meta = dict(doc.metadata)
        if isinstance(meta.get("bbox"), str):
            meta["bbox"] = json.loads(meta["bbox"])
        if isinstance(meta.get("extra"), str):
            meta["extra"] = json.loads(meta["extra"])
        # Fields added by the LangChain indexing API are not part of the contract.
        allowed = set(cls.model_fields)
        meta = {k: v for k, v in meta.items() if k in allowed}
        return cls(searchable_text=doc.page_content, **meta)

    def page_reference(self) -> str:
        """Human readable page reference that separates PDF index and printed label."""
        pages = f"PDF p. {self.page_number}"
        if self.page_end and self.page_end != self.page_number:
            pages = f"PDF pp. {self.page_number}-{self.page_end}"
        if self.printed_page_label:
            pages += f" (printed p. {self.printed_page_label})"
        return pages
