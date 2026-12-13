"""
Layout-aware extraction with PyMuPDF (builds on the reference extract.py).

For every page we produce:
  * cleaned text (header/footer/page-number noise removed, paragraphs kept),
  * the printed page label when it can be detected (separate from the PDF index),
  * a page render (JPEG) used for display and as a fallback for hard layouts,
  * figure crops: embedded images AND vector drawings, merged into regions with
    the reference `merge_rectangles` idea and rendered from the page so that
    labels drawn on top of a figure are kept,
  * tables found by `page.find_tables()`, saved as CSV (structured) + Markdown,
  * a scanned-page flag when there is (almost) no text layer.

Nothing here calls an LLM; captions and OCR happen later in captioning.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd
import pymupdf

# Embedded images of exactly this size are NCERT page-number badges
# (observed in the reference extract.py), not figures.
PAGE_NUMBER_PX_SIZE = 81

FIGURE_CAPTION_RE = re.compile(r"^\s*(fig(?:ure)?\.?\s*\d+(?:\.\d+)*)", re.IGNORECASE)
TABLE_CAPTION_RE = re.compile(r"^\s*(table\s*\d+(?:\.\d+)*)", re.IGNORECASE)
CHAPTER_RE = re.compile(r"(?i)\bchapter\s*[-:]?\s*(\d+)\b")
PAGE_LABEL_RE = re.compile(r"^\s*(\d{1,4}|[ivxlcdm]{1,7})\s*$", re.IGNORECASE)
REPRINT_RE = re.compile(r"^\s*reprint\s+\d{4}-\d{2}\s*$", re.IGNORECASE)


# ----------------------------------------------------------------------------
# Data classes describing what we found on each page
# ----------------------------------------------------------------------------

@dataclass
class FigureData:
    index: int
    bbox: list[float]
    image_path: str            # relative to data_dir
    caption: str | None
    kind: str                  # "embedded", "vector" or "mixed"
    nearby_text: str           # text around the figure, context for captioning


@dataclass
class TableData:
    index: int
    bbox: list[float]
    caption: str | None
    csv_path: str              # relative to data_dir
    markdown: str
    columns: list[str]
    n_rows: int


@dataclass
class PageData:
    page_number: int           # 1-based PDF index
    printed_label: str | None
    text: str
    char_count: int
    render_path: str           # relative to data_dir
    is_scanned: bool = False
    is_blank: bool = False
    chapter_start: str | None = None   # chapter title if a chapter starts here
    figures: list[FigureData] = field(default_factory=list)
    tables: list[TableData] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class BookExtraction:
    pages: list[PageData]
    toc_chapters: dict[int, str]       # page_number -> chapter title from PDF outline
    title: str | None


# ----------------------------------------------------------------------------
# Small geometry helpers
# ----------------------------------------------------------------------------

def merge_rectangles(rects: list[pymupdf.Rect], distance: float = 20) -> list[pymupdf.Rect]:
    """
    Merge nearby rectangles into larger regions (from the reference extract.py).
    Repeats until stable because one merge can make two regions touch.
    """
    merged = [pymupdf.Rect(r) for r in rects]
    changed = True
    while changed:
        changed = False
        result: list[pymupdf.Rect] = []
        for rect in merged:
            for m in result:
                expanded = pymupdf.Rect(m.x0 - distance, m.y0 - distance,
                                        m.x1 + distance, m.y1 + distance)
                if expanded.intersects(rect):
                    m.include_rect(rect)
                    changed = True
                    break
            else:
                result.append(pymupdf.Rect(rect))
        merged = result
    return merged


def _overlap_ratio(inner: pymupdf.Rect, outer: pymupdf.Rect) -> float:
    """Fraction of `inner` that lies inside `outer`."""
    if inner.is_empty or inner.get_area() == 0:
        return 0.0
    inter = pymupdf.Rect(inner) & outer
    return 0.0 if inter.is_empty else inter.get_area() / inner.get_area()


def _unwrap_block(text: str) -> str:
    """Join hard line breaks inside a paragraph and repair hyphenated words."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    out = ""
    for line in lines:
        if out.endswith("-") and line[:1].islower():
            out = out[:-1] + line          # photo-\nsynthesis -> photosynthesis
        else:
            out = f"{out} {line}" if out else line
    return out


def clean_page_text(text: str) -> str:
    """Remove NCERT reprint lines and stray page numbers (reference chunk_experiment.py)."""
    text = re.sub(r"\nReprint \d{4}-\d{2}\n", "\n", f"\n{text}\n")
    text = re.sub(r"\n\d{1,3}\n", "\n", text)
    return text.strip()


def _render(page: pymupdf.Page, clip: pymupdf.Rect | None, dpi: int, max_dim: int) -> pymupdf.Pixmap:
    """Render a page region, lowering the DPI if the image would be too large."""
    area = clip or page.rect
    longest_pt = max(area.width, area.height)
    dpi = int(min(dpi, max_dim * 72 / max(longest_pt, 1)))
    return page.get_pixmap(clip=clip, dpi=max(dpi, 50), alpha=False)


def _is_plain_box(drawings: list[dict], region: pymupdf.Rect) -> bool:
    """
    True if every vector path inside the region is a plain rectangle.
    Coloured banners, heading bars, page frames and text boxes are drawn this
    way; real diagrams, graphs and maps also contain lines or curves.
    """
    inside = [d for d in drawings if _overlap_ratio(pymupdf.Rect(d["rect"]), region) > 0.5]
    if not inside:
        return False
    return all(item[0] in ("re", "qu") for d in inside for item in d["items"])


def _is_flat(page: pymupdf.Page, region: pymupdf.Rect, max_std: float = 6.0) -> bool:
    """
    True if the region renders as (almost) a single colour, e.g. a filled box
    or an empty background image. Checked at low resolution, so it is cheap.
    """
    pix = page.get_pixmap(clip=region, dpi=36, alpha=False, colorspace=pymupdf.csGRAY)
    samples = pix.samples
    if not samples:
        return True
    mean = sum(samples) / len(samples)
    var = sum((v - mean) ** 2 for v in samples) / len(samples)
    return var ** 0.5 < max_std


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Minimal Markdown table writer (keeps headers, units and every cell)."""
    def cell(v) -> str:
        return str(v).replace("|", "\\|").replace("\n", " ").strip()
    header = "| " + " | ".join(cell(c) for c in df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


# ----------------------------------------------------------------------------
# Page-level extraction steps
# ----------------------------------------------------------------------------

def detect_printed_label(page: pymupdf.Page, blocks: list) -> str | None:
    """Prefer the PDF's own page label; otherwise look for a lone number in the margins."""
    label = page.get_label()
    if label:
        return label
    height = page.rect.height
    for b in blocks:
        x0, y0, x1, y1, text = b[:5]
        in_margin = y0 > height * 0.88 or y1 < height * 0.08
        if in_margin and PAGE_LABEL_RE.match(text.strip()):
            return text.strip()
    return None


def detect_chapter_start(page: pymupdf.Page, raw_text: str) -> str | None:
    """Return a chapter title if this page looks like a chapter opening."""
    head = raw_text[:400]
    match = CHAPTER_RE.search(head)
    if not match:
        return None
    number = match.group(1)
    # Title = the largest-font line near the top of the page, if any.
    title = _largest_font_line(page, exclude=match.group(0))
    return f"Chapter {number}: {title}" if title else f"Chapter {number}"


def _largest_font_line(page: pymupdf.Page, exclude: str = "") -> str | None:
    best_size, best_text = 0.0, None
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(s["text"] for s in line["spans"]).strip()
            size = max((s["size"] for s in line["spans"]), default=0)
            if not text or text.lower() == exclude.lower() or PAGE_LABEL_RE.match(text):
                continue
            if size > best_size and 2 < len(text) < 90:
                best_size, best_text = size, text
    return best_text if best_size >= 16 else None


def extract_tables(
    page: pymupdf.Page, page_number: int, blocks: list, out_dir: Path, rel_prefix: str
) -> tuple[list[TableData], list[str]]:
    tables: list[TableData] = []
    warnings: list[str] = []
    try:
        found = page.find_tables().tables
    except Exception as exc:  # find_tables can fail on unusual pages
        return [], [f"page {page_number}: table detection failed ({type(exc).__name__})"]

    for tab in found:
        rows = [[(c or "").strip() for c in row] for row in tab.extract()]
        rows = [r for r in rows if any(r)]
        if len(rows) < 2 or max(len(r) for r in rows) < 2:
            continue
        filled = sum(1 for r in rows for c in r if c) / sum(len(r) for r in rows)
        if filled < 0.5:  # mostly empty grids are layout boxes, not data tables
            continue

        # First row inside the table is the header. Make header names unique.
        header, seen = [], set()
        for i, name in enumerate(rows[0]):
            name = name.replace("\n", " ") or f"column_{i + 1}"
            while name in seen:
                name += "_"
            seen.add(name)
            header.append(name)
        df = pd.DataFrame([r + [""] * (len(header) - len(r)) for r in rows[1:]], columns=header)

        bbox = pymupdf.Rect(tab.bbox)
        caption = None
        if tab.header.external:  # PyMuPDF sometimes takes the caption above as header
            ext = " ".join(n for n in tab.header.names if n)
            if TABLE_CAPTION_RE.match(ext):
                caption = ext
        if caption is None:
            caption = _find_caption(blocks, bbox, TABLE_CAPTION_RE, above=True)

        idx = len(tables) + 1
        name = f"p{page_number:04d}_table{idx:02d}.csv"
        df.to_csv(out_dir / name, index=False)
        tables.append(TableData(
            index=idx,
            bbox=[round(v, 1) for v in bbox],
            caption=caption,
            csv_path=f"{rel_prefix}/tables/{name}",
            markdown=dataframe_to_markdown(df),
            columns=list(df.columns),
            n_rows=len(df),
        ))
    return tables, warnings


def _find_caption(blocks: list, region: pymupdf.Rect, pattern: re.Pattern, above: bool) -> str | None:
    """
    Find a 'Figure x.y' / 'Table x.y' text block next to a region.
    Figures usually have captions below, tables above; `above=True` prefers above.
    """
    best, best_dist = None, 1e9
    for b in blocks:
        rect, text = pymupdf.Rect(b[:4]), _unwrap_block(b[4])
        if not pattern.match(text):
            continue
        if rect.x1 < region.x0 - 60 or rect.x0 > region.x1 + 60:
            continue  # not horizontally aligned with the region
        below_dist = rect.y0 - region.y1
        above_dist = region.y0 - rect.y1
        # Penalise the less likely side so it only wins when clearly closer.
        for dist, penalty in ((below_dist, 20 if above else 0), (above_dist, 0 if above else 20)):
            if -5 <= dist <= 60 and dist + penalty < best_dist:
                best, best_dist = text[:200], dist + penalty
    return best


def extract_figures(
    page: pymupdf.Page,
    page_number: int,
    blocks: list,
    table_rects: list[pymupdf.Rect],
    out_dir: Path,
    rel_prefix: str,
    dpi: int,
    max_dim: int,
) -> list[FigureData]:
    """
    Find figure regions from embedded images and vector drawings, merge them and
    render each region from the page (keeps labels drawn over the figure).
    """
    page_area = page.rect.get_area()
    candidates: list[tuple[pymupdf.Rect, str]] = []

    # 1) Embedded raster images (reference: filter page-number badges/full pages).
    for img in page.get_images(full=True):
        xref, width_px, height_px = img[0], img[2], img[3]
        if width_px == PAGE_NUMBER_PX_SIZE and height_px == PAGE_NUMBER_PX_SIZE:
            continue
        for rect in page.get_image_rects(xref):
            rect = rect & page.rect
            if rect.is_empty or rect.width < 30 or rect.height < 30:
                continue
            if rect.get_area() > 0.85 * page_area:   # page background / scan
                continue
            candidates.append((rect, "embedded"))

    # 2) Vector drawings (reference: ignore objects smaller than 40pt).
    drawings = page.get_drawings()
    for drawing in drawings:
        rect = pymupdf.Rect(drawing["rect"])
        if rect.width < 40 or rect.height < 40:
            continue
        if rect.get_area() > 0.85 * page_area:
            continue
        if any(_overlap_ratio(rect, t) > 0.5 for t in table_rects):
            continue  # table ruling lines are handled by the table extractor
        candidates.append((rect, "vector"))

    if not candidates:
        return []

    regions = merge_rectangles([r for r, _ in candidates])
    figures: list[FigureData] = []
    for region in regions:
        kinds = {k for r, k in candidates if _overlap_ratio(r, region) > 0.9}
        has_image = "embedded" in kinds
        min_side = 80 if has_image else 120
        if region.width < min_side or region.height < min_side:
            continue

        # Text inside the region: short labels belong to the figure, long text
        # means it's a boxed paragraph (activity box), not a diagram.
        inside = [b for b in blocks if _overlap_ratio(pymupdf.Rect(b[:4]), region) > 0.5]
        inside_chars = sum(len(b[4]) for b in inside)
        if not has_image and inside_chars > 350:
            continue
        # Decorative shapes: banners, coloured boxes, frames (only rectangles).
        if not has_image and _is_plain_box(drawings, region):
            continue
        # Anything that renders as one flat colour carries no visual information.
        if _is_flat(page, region):
            continue
        # Grow the region to include labels that stick out of the drawing.
        grown = pymupdf.Rect(region)
        halo = pymupdf.Rect(region.x0 - 15, region.y0 - 15, region.x1 + 15, region.y1 + 15)
        for b in blocks:
            rect = pymupdf.Rect(b[:4])
            if len(b[4].strip()) < 40 and rect.intersects(halo) and not FIGURE_CAPTION_RE.match(b[4]):
                grown.include_rect(rect)

        clip = pymupdf.Rect(grown.x0 - 8, grown.y0 - 8, grown.x1 + 8, grown.y1 + 8) & page.rect
        idx = len(figures) + 1
        name = f"p{page_number:04d}_fig{idx:02d}.png"
        _render(page, clip, dpi, max_dim).save(out_dir / name)

        caption = _find_caption(blocks, grown, FIGURE_CAPTION_RE, above=False)
        nearby = " ".join(
            _unwrap_block(b[4]) for b in blocks
            if abs(pymupdf.Rect(b[:4]).y0 - grown.y0) < 300
        )[:1500]
        figures.append(FigureData(
            index=idx,
            bbox=[round(v, 1) for v in clip],
            image_path=f"{rel_prefix}/figures/{name}",
            caption=caption,
            kind="mixed" if len(kinds) > 1 else (kinds.pop() if kinds else "vector"),
            nearby_text=nearby,
        ))
    return figures


def build_page_text(
    page: pymupdf.Page, blocks: list, table_rects: list[pymupdf.Rect],
    figure_rects: list[pymupdf.Rect], label: str | None,
) -> str:
    """Keep paragraphs (one per block) and drop noise: tables, figure labels, footers."""
    paragraphs = []
    for b in blocks:
        rect, raw = pymupdf.Rect(b[:4]), b[4]
        text = _unwrap_block(raw)
        if not text or REPRINT_RE.match(text):
            continue
        if label and text == label and PAGE_LABEL_RE.match(text):
            continue
        if any(_overlap_ratio(rect, t) > 0.8 for t in table_rects):
            continue  # table content is indexed separately as a structured table
        if len(text) < 40 and any(_overlap_ratio(rect, f) > 0.8 for f in figure_rects):
            continue  # diagram labels are covered by the figure description
        paragraphs.append(text)
    return clean_page_text("\n\n".join(paragraphs))


# ----------------------------------------------------------------------------
# Book-level entry point
# ----------------------------------------------------------------------------

def extract_book(
    pdf_path: Path,
    book_dir: Path,
    rel_prefix: str,
    page_dpi: int = 110,
    figure_dpi: int = 200,
    max_dim: int = 1600,
    scanned_min_chars: int = 40,
    progress: Callable[[int, int], None] | None = None,
) -> BookExtraction:
    """
    Extract every page of a PDF into `book_dir/{pages,figures,tables}`.
    `rel_prefix` (e.g. "books/<id>") is how artifact paths are stored, so the
    absolute location of the data folder never leaks into the index or API.
    """
    for sub in ("pages", "figures", "tables"):
        folder = book_dir / sub
        folder.mkdir(parents=True, exist_ok=True)
        # Re-processing: remove crops/tables from the previous run so files
        # that are no longer detected do not linger.
        for old_file in folder.glob("p*_*.*"):
            old_file.unlink()

    pages: list[PageData] = []
    with pymupdf.open(pdf_path) as doc:
        # Chapters from the PDF outline (full books usually have one).
        toc_chapters: dict[int, str] = {}
        for level, title, page_no in doc.get_toc(simple=True):
            if level == 1 and page_no >= 1:
                toc_chapters.setdefault(page_no, title.strip())
        title = (doc.metadata or {}).get("title") or None

        total = len(doc)
        for page in doc:
            page_number = page.number + 1
            warnings: list[str] = []
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]  # text blocks only
            raw_text = page.get_text("text")
            char_count = len(raw_text.strip())
            has_visuals = bool(page.get_images()) or bool(page.get_drawings())

            is_scanned = char_count < scanned_min_chars and has_visuals
            is_blank = char_count < scanned_min_chars and not has_visuals
            label = detect_printed_label(page, blocks)

            # Page render: used for display, citations and scanned-page OCR.
            render_name = f"p{page_number:04d}.jpg"
            dpi = max(page_dpi, 150) if is_scanned else page_dpi
            _render(page, None, dpi, 2400).save(book_dir / "pages" / render_name, jpg_quality=85)

            tables: list[TableData] = []
            figures: list[FigureData] = []
            text = ""
            if not is_scanned and not is_blank:
                tables, table_warnings = extract_tables(
                    page, page_number, blocks, book_dir / "tables", rel_prefix)
                warnings.extend(table_warnings)
                table_rects = [pymupdf.Rect(t.bbox) for t in tables]
                try:
                    figures = extract_figures(
                        page, page_number, blocks, table_rects,
                        book_dir / "figures", rel_prefix, figure_dpi, max_dim)
                except Exception as exc:
                    warnings.append(f"page {page_number}: figure cropping failed "
                                    f"({type(exc).__name__}); page image kept as fallback")
                text = build_page_text(
                    page, blocks, table_rects, [pymupdf.Rect(f.bbox) for f in figures], label)
            if is_blank:
                warnings.append(f"page {page_number}: blank page (no text or images)")

            pages.append(PageData(
                page_number=page_number,
                printed_label=label,
                text=text,
                char_count=char_count,
                render_path=f"{rel_prefix}/pages/{render_name}",
                is_scanned=is_scanned,
                is_blank=is_blank,
                chapter_start=toc_chapters.get(page_number) or detect_chapter_start(page, raw_text),
                figures=figures,
                tables=tables,
                warnings=warnings,
            ))
            if progress:
                progress(page_number, total)

        # Single-chapter PDFs without a "Chapter N" marker: use the biggest
        # heading on the first page as the chapter title.
        if pages and not any(p.chapter_start for p in pages):
            pages[0].chapter_start = _largest_font_line(doc[0])

    return BookExtraction(pages=pages, toc_chapters=toc_chapters, title=title)
