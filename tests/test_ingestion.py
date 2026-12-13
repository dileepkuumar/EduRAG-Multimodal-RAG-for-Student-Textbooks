"""Unit tests for upload validation, PyMuPDF extraction and chunking (no API needed)."""

from pathlib import Path

import pytest

from ingestion.chunking import BookMeta, approx_tokens, build_text_records, build_visual_records
from ingestion.extraction import extract_book, merge_rectangles
from ingestion.loader import UploadError, is_valid_book_id, sanitize_filename, validate_pdf_bytes
import pymupdf


# ----------------------------- loader -----------------------------

def test_rejects_non_pdf_and_oversize(pdf_dir):
    with pytest.raises(UploadError, match="not a PDF"):
        validate_pdf_bytes(b"hello world", "notes.pdf", max_mb=10, max_pages=100)
    with pytest.raises(UploadError, match="empty"):
        validate_pdf_bytes(b"", "x.pdf", max_mb=10, max_pages=100)
    data = (pdf_dir / "synthetic_science.pdf").read_bytes()
    with pytest.raises(UploadError, match="limit"):
        validate_pdf_bytes(data, "x.pdf", max_mb=0, max_pages=100)
    with pytest.raises(UploadError, match="pages"):
        validate_pdf_bytes(data, "x.pdf", max_mb=10, max_pages=2)


def test_hash_based_book_id_is_stable(pdf_dir):
    data = (pdf_dir / "synthetic_science.pdf").read_bytes()
    a = validate_pdf_bytes(data, "a.pdf", 10, 100)
    b = validate_pdf_bytes(data, "renamed.pdf", 10, 100)
    assert a.book_id == b.book_id and is_valid_book_id(a.book_id)
    assert a.page_count == 4


def test_sanitize_filename_blocks_traversal():
    assert sanitize_filename("../../etc/passwd") == "passwd.pdf"
    assert "/" not in sanitize_filename("a/b\\c<>.pdf")


# ---------------------------- extraction ----------------------------

@pytest.fixture(scope="module")
def extraction(pdf_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("extract")
    return extract_book(pdf_dir / "synthetic_science.pdf", out / "books" / "b1", "books/b1"), out


def test_page_labels_and_chapter(extraction):
    ex, _ = extraction
    labels = [p.printed_label for p in ex.pages]
    assert labels[:3] == ["11", "12", "13"]          # printed labels differ from PDF index 1..3
    assert ex.pages[0].chapter_start == "Chapter 1: Test Plants"
    assert "Reprint" not in ex.pages[0].text


def test_figures_include_vector_diagram_and_raster(extraction):
    ex, out = extraction
    figs = ex.pages[1].figures
    kinds = sorted(f.kind for f in figs)
    assert kinds == ["embedded", "vector"]
    captions = {f.caption for f in figs}
    assert "Figure 1.1 Parts of the test plant" in captions
    for f in figs:
        assert (out / f.image_path).is_file()
    # Diagram labels are not duplicated into page text (they belong to the figure).
    assert "Trevel" not in ex.pages[1].text


def test_table_structure_preserved(extraction):
    ex, out = extraction
    [table] = ex.pages[2].tables
    assert table.columns == ["Plant", "Height (cm)", "Leaves"]
    assert table.n_rows == 3
    assert table.caption == "Table 1.1 Growth of test plants"
    assert "| Beta | 30 | 11 |" in table.markdown
    assert (out / table.csv_path).read_text().startswith("Plant,Height (cm),Leaves")


def test_scanned_page_detected_and_rendered(extraction):
    ex, out = extraction
    page = ex.pages[3]
    assert page.is_scanned and not page.figures
    assert (out / page.render_path).is_file()


def test_merge_rectangles_is_transitive():
    rects = [pymupdf.Rect(0, 0, 10, 10), pymupdf.Rect(100, 0, 110, 10), pymupdf.Rect(25, 0, 90, 10)]
    assert len(merge_rectangles(rects, distance=20)) == 1


# ----------------------------- chunking -----------------------------

def test_text_chunks_keep_page_and_section_provenance(extraction):
    ex, _ = extraction
    records, sections = build_text_records(ex, BookMeta("b1", "s.pdf"), 40, 8)
    assert len(records) >= 4
    zorblat = [r for r in records if "glimmer layer" in r.searchable_text]
    assert zorblat and zorblat[0].page_number == 1 and zorblat[0].printed_page_label == "11"
    assert zorblat[0].section == "1.1 Zorblat Cells"
    assert all(r.chapter == "Chapter 1: Test Plants" for r in records)
    assert all(approx_tokens(r.searchable_text) <= 40 + 5 for r in records)
    assert sections[3] == "1.3 Growth of test plants"
    assert len({r.record_id for r in records}) == len(records)


def test_visual_records_and_unreadable_pages(extraction):
    ex, _ = extraction
    _, sections = build_text_records(ex, BookMeta("b1", "s.pdf"), 800, 120)
    # No vision results: figures fall back to caption text, scanned page is reported.
    records, unreadable, warnings = build_visual_records(ex, BookMeta("b1", "s.pdf"), sections, {}, {})
    types = sorted(r.content_type for r in records)
    assert types == ["image", "image", "table"]
    assert unreadable == [4]
    assert any("scanned page could not be read" in w for w in warnings)
    image = next(r for r in records if r.caption == "Figure 1.1 Parts of the test plant")
    assert image.extra["caption_status"] == "failed" and image.bbox and image.artifact_path
    # Round trip through Chroma metadata format.
    doc = image.to_document()
    assert all(isinstance(v, (str, int, float, bool)) for v in doc.metadata.values())
    from ingestion.records import SourceRecord
    assert SourceRecord.from_document(doc) == image
