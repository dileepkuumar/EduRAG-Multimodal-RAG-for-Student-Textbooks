"""
Turn extracted pages into SourceRecords (text chunks, figures, tables, pages).

Text chunking reuses the reference approach (chunk_experiment.py): one long
text per chapter, split with RecursiveCharacterTextSplitter whose FIRST
separator is the section-number regex, so chunks prefer to break at "5.1",
"5.2" ... headings and only fall back to paragraphs and sentences when a
section is too long. We additionally keep page provenance by remembering where
each page starts inside the chapter text.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ingestion.captioning import VisionResult
from ingestion.extraction import BookExtraction, PageData
from ingestion.records import SourceRecord

SECTION_HEADING_RE = re.compile(r"(?m)^(\d+(?:\.\d+){1,2})\s+([A-Z][^\n]{1,90})$")

# Separators, most to least preferred. Note: "\." escapes the dot. In the
# reference file ". " was used with is_separator_regex=True, where "." matches
# ANY character; here we split after sentence-ending punctuation instead.
SEPARATORS = [
    r"\n\n(?=\d+(?:\.\d+)+\s)",   # before a numbered section heading
    r"\n\n",                       # between paragraphs
    r"\n",
    r"(?<=[.?!])\s+",              # between sentences
    r"\s+",
    "",
]


def approx_tokens(text: str) -> int:
    """
    Cheap token estimate (about 4 characters per token for English).
    Avoids downloading a tokenizer; good enough for sizing chunks.
    """
    return max(1, len(text) // 4)


def make_splitter(chunk_size_tokens: int, chunk_overlap_tokens: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        separators=SEPARATORS,
        is_separator_regex=True,
        chunk_size=chunk_size_tokens,
        chunk_overlap=chunk_overlap_tokens,
        length_function=approx_tokens,
        add_start_index=True,   # lets us map each chunk back to its page(s)
    )


@dataclass
class BookMeta:
    book_id: str
    filename: str
    subject: str | None = None
    grade: str | None = None


def assign_chapters(pages: list[PageData]) -> dict[int, str | None]:
    """Carry the most recent chapter title forward to every following page."""
    current, mapping = None, {}
    for page in pages:
        if page.chapter_start:
            current = page.chapter_start
        mapping[page.page_number] = current
    return mapping


def build_text_records(
    extraction: BookExtraction, meta: BookMeta,
    chunk_size_tokens: int, chunk_overlap_tokens: int,
) -> tuple[list[SourceRecord], dict[int, str | None]]:
    """
    Chunk text chapter by chapter (chunks never cross a chapter boundary).
    Returns the records plus a page->section map reused for figures/tables.
    """
    splitter = make_splitter(chunk_size_tokens, chunk_overlap_tokens)
    chapters = assign_chapters(extraction.pages)
    page_sections: dict[int, str | None] = {}
    records: list[SourceRecord] = []

    # Group consecutive pages that belong to the same chapter.
    groups: list[list[PageData]] = []
    for page in extraction.pages:
        if groups and chapters[groups[-1][-1].page_number] == chapters[page.page_number]:
            groups[-1].append(page)
        else:
            groups.append([page])

    last_section: str | None = None
    for group in groups:
        # Build chapter text and remember each page's starting offset.
        text, starts, page_numbers = "", [], []
        for page in group:
            starts.append(len(text))
            page_numbers.append(page.page_number)
            if page.text:
                text += page.text + "\n\n"

        headings = [(m.start(), f"{m.group(1)} {m.group(2).strip()}")
                    for m in SECTION_HEADING_RE.finditer(text)]
        heading_offsets = [h[0] for h in headings]

        def page_at(offset: int) -> int:
            return page_numbers[max(0, bisect.bisect_right(starts, offset) - 1)]

        def section_at(offset: int, tolerance: int = 5) -> str | None:
            # tolerance: a chunk that starts just before a heading belongs to it
            i = bisect.bisect_right(heading_offsets, offset + tolerance) - 1
            return headings[i][1] if i >= 0 else last_section

        # Section active at the end of each page (used for figures/tables).
        for i, (start, number) in enumerate(zip(starts, page_numbers)):
            end = starts[i + 1] if i + 1 < len(starts) else len(text)
            page_sections[number] = section_at(max(start, end - 3), tolerance=0)

        if not text.strip():
            continue
        for doc in splitter.create_documents([text]):
            start = doc.metadata["start_index"]
            end = start + len(doc.page_content) - 1
            first_page, last_page = page_at(start), page_at(end)
            chunk_no = len(records)
            records.append(SourceRecord(
                record_id=f"{meta.book_id}-text-p{first_page:04d}-{chunk_no:04d}",
                book_id=meta.book_id,
                filename=meta.filename,
                content_type="text",
                searchable_text=doc.page_content,
                page_number=first_page,
                page_end=last_page if last_page != first_page else None,
                printed_page_label=_label(extraction, first_page),
                chapter=chapters.get(first_page),
                section=section_at(start),
                chunk_index=chunk_no,
            ))
        if headings:
            last_section = headings[-1][1]
    return records, page_sections


def _label(extraction: BookExtraction, page_number: int) -> str | None:
    return extraction.pages[page_number - 1].printed_label


def build_visual_records(
    extraction: BookExtraction,
    meta: BookMeta,
    page_sections: dict[int, str | None],
    figure_descriptions: dict[str, VisionResult],
    ocr_results: dict[int, dict | None],
) -> tuple[list[SourceRecord], list[int], list[str]]:
    """
    Create image, table and page records.
    Returns (records, unreadable_page_numbers, warnings).
    """
    chapters = assign_chapters(extraction.pages)
    records: list[SourceRecord] = []
    unreadable: list[int] = []
    warnings: list[str] = []

    for page in extraction.pages:
        n = page.page_number
        common = dict(
            book_id=meta.book_id, filename=meta.filename, page_number=n,
            printed_page_label=page.printed_label, chapter=chapters.get(n),
            section=page_sections.get(n),
        )

        # ---- Figures: description (from Gemini) is what gets embedded ----
        for fig in page.figures:
            result = figure_descriptions.get(fig.image_path)
            parts = [f"Figure on page {n}."]
            if fig.caption:
                parts.append(f"Caption: {fig.caption}")
            extra = {"figure_kind": fig.kind}
            if result and result.text:
                parts.append(f"Description: {result.text}")
                extra["caption_status"] = "ok"
            else:
                # Keep the figure searchable by caption/nearby text and say so.
                parts.append(f"Nearby text: {fig.nearby_text[:600]}")
                extra["caption_status"] = "failed"
                warnings.append(f"page {n}: figure {fig.index} description unavailable "
                                f"({(result.error if result else 'not run')}); indexed caption/nearby text only")
            records.append(SourceRecord(
                record_id=f"{meta.book_id}-image-p{n:04d}-{fig.index:02d}",
                content_type="image",
                searchable_text="\n".join(parts),
                caption=fig.caption,
                bbox=fig.bbox,
                artifact_path=fig.image_path,
                extra=extra,
                **common,
            ))

        # ---- Tables: caption + Markdown is embedded, CSV is the original ----
        for tab in page.tables:
            body = tab.markdown if len(tab.markdown) < 8000 else tab.markdown[:8000] + "\n...(truncated)"
            searchable = (
                f"Table on page {n}. Caption: {tab.caption or 'none'}\n"
                f"Columns: {', '.join(tab.columns)}\n{body}"
            )
            records.append(SourceRecord(
                record_id=f"{meta.book_id}-table-p{n:04d}-{tab.index:02d}",
                content_type="table",
                searchable_text=searchable,
                caption=tab.caption,
                bbox=tab.bbox,
                table_path=tab.csv_path,
                artifact_path=page.render_path,   # show the page if the user wants the original look
                extra={"columns": tab.columns, "n_rows": tab.n_rows},
                **common,
            ))

        # ---- Scanned pages: OCR text + visual description from the page image ----
        if page.is_scanned:
            ocr = ocr_results.get(n)
            if not ocr or ocr.get("unreadable") or not (ocr.get("text") or ocr.get("visual_description")):
                unreadable.append(n)
                reason = ocr.get("error") if ocr else "OCR not run"
                warnings.append(f"page {n}: scanned page could not be read ({reason}); page image kept")
                continue
            searchable = f"Scanned page {n} (OCR).\n{ocr['text']}"
            if ocr.get("visual_description"):
                searchable += f"\nVisuals on this page: {ocr['visual_description']}"
            records.append(SourceRecord(
                record_id=f"{meta.book_id}-page-p{n:04d}-01",
                content_type="page",
                searchable_text=searchable,
                artifact_path=page.render_path,
                extra={"ocr": "gemini-vision"},
                **common,
            ))
    return records, unreadable, warnings
