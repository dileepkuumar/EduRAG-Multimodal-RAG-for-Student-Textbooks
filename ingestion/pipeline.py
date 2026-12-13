"""
Ingestion pipeline: PDF -> extraction -> Gemini vision -> records -> Chroma.

Each stage updates the registry so the UI can show progress. Failures of one
figure or one scanned page are recorded as warnings (never silently dropped);
only a failure of the whole stage marks the book as failed.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from config import Settings
from ingestion.captioning import VisionDescriber, VisionResult, parse_ocr_json
from ingestion.chunking import BookMeta, build_text_records, build_visual_records
from ingestion.extraction import extract_book
from ingestion.registry import BookRegistry
from rag.vectorstore import VectorIndex

log = logging.getLogger("edurag.ingestion")


def book_paths(settings: Settings, book_id: str) -> tuple[Path, str, Path]:
    """(book folder, relative prefix used in records, original PDF path)."""
    book_dir = settings.books_dir / book_id
    return book_dir, f"books/{book_id}", book_dir / "original.pdf"


def ingest_book(
    book_id: str,
    settings: Settings,
    registry: BookRegistry,
    index: VectorIndex,
    describer: VisionDescriber | None,
) -> None:
    book = registry.get(book_id)
    if book is None:
        return
    book_dir, rel_prefix, pdf_path = book_paths(settings, book_id)
    update = lambda **kw: registry.update(book_id, **kw)  # noqa: E731

    try:
        # ---------------- 1. Layout extraction (PyMuPDF) ----------------
        update(status="processing", stage="extracting", progress=0.0, message="Reading pages",
               warnings=[], unreadable_pages=[])
        extraction = extract_book(
            pdf_path, book_dir, rel_prefix,
            page_dpi=settings.page_render_dpi,
            figure_dpi=settings.figure_render_dpi,
            max_dim=settings.max_figure_dimension,
            scanned_min_chars=settings.scanned_min_chars,
            progress=lambda done, total: update(progress=0.4 * done / total,
                                                message=f"Extracted page {done}/{total}"),
        )
        warnings = [w for p in extraction.pages for w in p.warnings]

        # ---------------- 2. Figure descriptions (Gemini vision) ----------------
        figures = [(p, f) for p in extraction.pages for f in p.figures]
        scanned = [p for p in extraction.pages if p.is_scanned]
        vision_jobs = max(1, len(figures) + len(scanned))
        done = 0
        descriptions: dict[str, VisionResult] = {}
        update(stage="describing figures", message=f"Describing {len(figures)} figures")
        for page, fig in figures:
            if describer is None:
                descriptions[fig.image_path] = VisionResult(None, "vision model not configured")
            else:
                descriptions[fig.image_path] = describer.describe_figure(
                    settings.data_dir / fig.image_path, fig.caption, page.text,
                    subject=book.subject, grade=book.grade)
            done += 1
            update(progress=0.4 + 0.4 * done / vision_jobs,
                   message=f"Described figure {done}/{len(figures)}")

        # ---------------- 3. OCR for scanned pages ----------------
        ocr_results: dict[int, dict | None] = {}
        if scanned:
            update(stage="ocr", message=f"Reading {len(scanned)} scanned pages")
        for page in scanned:
            if describer is None:
                ocr_results[page.page_number] = {"error": "vision model not configured"}
            else:
                res = describer.ocr_page(settings.data_dir / page.render_path)
                ocr_results[page.page_number] = (
                    parse_ocr_json(res.text) if res.text else {"error": res.error})
            done += 1
            update(progress=0.4 + 0.4 * done / vision_jobs)

        # ---------------- 4. Records + indexing ----------------
        update(stage="indexing", progress=0.85, message="Embedding and indexing")
        meta = BookMeta(book_id=book_id, filename=book.filename,
                        subject=book.subject, grade=book.grade)
        text_records, page_sections = build_text_records(
            extraction, meta, settings.chunk_size_tokens, settings.chunk_overlap_tokens)
        visual_records, unreadable, visual_warnings = build_visual_records(
            extraction, meta, page_sections, descriptions, ocr_results)
        warnings += visual_warnings
        records = text_records + visual_records
        if not records:
            raise RuntimeError("No text, figures, tables or readable pages were found in this PDF.")
        result = index.index_records(records)

        # Manifest: what was indexed, handy for debugging and evaluation.
        (book_dir / "manifest.json").write_text(json.dumps(
            [r.model_dump() for r in records], indent=1, ensure_ascii=False), encoding="utf-8")

        counts = {
            "pages": len(extraction.pages),
            "text_chunks": len(text_records),
            "figures": sum(1 for r in visual_records if r.content_type == "image"),
            "tables": sum(1 for r in visual_records if r.content_type == "table"),
            "scanned_pages": len(scanned),
            "ocr_pages": sum(1 for r in visual_records if r.content_type == "page"),
            "records": len(records),
            "added": result.get("num_added", 0),
            "skipped_existing": result.get("num_skipped", 0),
        }
        update(status="ready", stage="done", progress=1.0, counts=counts,
               warnings=warnings, unreadable_pages=unreadable,
               message=f"Indexed {len(records)} records"
                       + (f" with {len(warnings)} warnings" if warnings else ""))
        log.info("Indexed book %s: %s", book_id, counts)
    except Exception as exc:
        # Short, safe message (no stack traces, paths or keys in the UI).
        log.exception("Ingestion failed for book %s", book_id)
        detail = str(exc)[:300].replace(str(settings.data_dir), "<data>")
        update(status="failed", stage="failed",
               message=f"Processing failed: {type(exc).__name__}: {detail}")
