"""
Generate small SYNTHETIC test PDFs with PyMuPDF.

These are not NCERT content. They contain invented facts ("zorblat", "quorn
valve", "Velmora") so a test can only pass if the answer really came from the
uploaded file, never from the LLM's general knowledge. Each book exercises one
modality: paragraphs, a vector diagram, a raster image, a ruled table and a
scanned (image-only) page.

Run directly to write the PDFs:  uv run python tests/fixtures/make_pdfs.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

A4 = pymupdf.paper_rect("a4")
LEFT = 60


def _footer(page: pymupdf.Page, label: str) -> None:
    """NCERT-style footer: printed page number plus a 'Reprint' line."""
    page.insert_text((A4.width / 2 - 6, A4.height - 40), label, fontsize=10)
    page.insert_text((LEFT, A4.height - 22), "Reprint 2026-27", fontsize=7)


def _paragraph(page: pymupdf.Page, y: float, text: str, size: float = 11) -> float:
    rect = pymupdf.Rect(LEFT, y, A4.width - LEFT, y + 400)
    page.insert_textbox(rect, text, fontsize=size)
    lines = max(1, int(len(text) * size * 0.5 / rect.width) + 1)
    return y + lines * size * 1.45 + 14


def _photo_png() -> bytes:
    """A simple raster 'photograph': a sun over hills."""
    img = Image.new("RGB", (400, 260), (135, 190, 235))
    draw = ImageDraw.Draw(img)
    draw.ellipse((290, 30, 360, 100), fill=(250, 210, 60))
    draw.polygon([(0, 260), (120, 120), (240, 260)], fill=(60, 140, 70))
    draw.polygon([(160, 260), (300, 140), (400, 260)], fill=(40, 110, 60))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_science_book(path: Path) -> Path:
    doc = pymupdf.open()

    # ---- Page 1: chapter opening + definitions (text-only evidence) ----
    p1 = doc.new_page(width=A4.width, height=A4.height)
    p1.insert_text((LEFT, 80), "CHAPTER 1", fontsize=14)
    p1.insert_text((LEFT, 115), "Test Plants", fontsize=26)
    p1.insert_text((LEFT, 160), "1.1 Zorblat Cells", fontsize=15)
    y = 180
    y = _paragraph(p1, y, (
        "A zorblat is a fictional plant cell that stores blue light during the day "
        "and releases it slowly at night. Zorblats are found only in the upper layer "
        "of the leaf, called the glimmer layer."
    ))
    y = _paragraph(p1, y, (
        "Scientists in this synthetic textbook measure zorblat activity in units called "
        "lumetts. A healthy leaf contains about forty zorblats in every square millimetre."
    ))
    _footer(p1, "11")

    # ---- Page 2: vector diagram + raster image (visual evidence) ----
    p2 = doc.new_page(width=A4.width, height=A4.height)
    p2.insert_text((LEFT, 70), "1.2 Parts of the test plant", fontsize=15)
    _paragraph(p2, 85, "Observe the diagram below carefully and name each part.")
    # Vector diagram drawn with lines and shapes. The label "Trevel" appears ONLY
    # inside the diagram, so a correct answer needs the visual evidence.
    shape = p2.new_shape()
    shape.draw_rect(pymupdf.Rect(150, 150, 450, 420))          # frame
    shape.finish(color=(0, 0, 0), width=1)
    shape.draw_line((300, 400), (300, 230))                     # stem
    shape.draw_line((300, 400), (250, 410))                     # roots
    shape.draw_line((300, 400), (350, 412))
    shape.finish(color=(0.1, 0.5, 0.1), width=4)
    shape.draw_oval(pymupdf.Rect(300, 190, 400, 240))           # leaf
    shape.finish(color=(0, 0.4, 0), fill=(0.4, 0.8, 0.4))
    shape.draw_circle((300, 220), 12)                           # flower bud
    shape.finish(color=(0.6, 0, 0.3), fill=(0.9, 0.4, 0.6))
    shape.commit()
    p2.insert_text((210, 408), "Root", fontsize=10)
    p2.insert_text((310, 320), "Stem", fontsize=10)
    p2.insert_text((405, 215), "Leaf", fontsize=10)
    p2.insert_text((235, 215), "Trevel", fontsize=10)
    p2.insert_text((LEFT, 445), "Figure 1.1 Parts of the test plant", fontsize=10)
    # Embedded raster image.
    p2.insert_image(pymupdf.Rect(150, 480, 450, 675), stream=_photo_png())
    p2.insert_text((LEFT, 695), "Figure 1.2 Test plants growing on a hill", fontsize=10)
    _footer(p2, "12")

    # ---- Page 3: ruled table (table evidence) ----
    p3 = doc.new_page(width=A4.width, height=A4.height)
    p3.insert_text((LEFT, 70), "1.3 Growth of test plants", fontsize=15)
    _paragraph(p3, 85, "The table below records the height of three test plants after four weeks.")
    p3.insert_text((LEFT, 150), "Table 1.1 Growth of test plants", fontsize=10)
    rows = [
        ["Plant", "Height (cm)", "Leaves"],
        ["Alpha", "12", "7"],
        ["Beta", "30", "11"],
        ["Gamma", "18", "9"],
    ]
    x0, y0, col_w, row_h = LEFT, 160, 140, 24
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            p3.insert_text((x0 + c * col_w + 6, y0 + r * row_h + 16), cell, fontsize=10)
    ruler = p3.new_shape()
    for r in range(len(rows) + 1):
        ruler.draw_line((x0, y0 + r * row_h), (x0 + 3 * col_w, y0 + r * row_h))
    for c in range(4):
        ruler.draw_line((x0 + c * col_w, y0), (x0 + c * col_w, y0 + len(rows) * row_h))
    ruler.finish(color=(0, 0, 0), width=0.8)
    ruler.commit()
    _footer(p3, "13")

    # ---- Page 4: scanned page (no text layer, just a picture of text) ----
    scan_src = pymupdf.open()
    sp = scan_src.new_page(width=A4.width, height=A4.height)
    sp.insert_text((LEFT, 90), "1.4 The quorn valve", fontsize=16)
    sp.insert_textbox(
        pymupdf.Rect(LEFT, 110, A4.width - LEFT, 300),
        "The quorn valve is a tiny gate in the stem of a test plant. "
        "It opens at sunrise and closes at sunset to control water flow.",
        fontsize=12,
    )
    pix = sp.get_pixmap(dpi=120)
    p4 = doc.new_page(width=A4.width, height=A4.height)
    p4.insert_image(p4.rect, stream=pix.tobytes("png"))
    scan_src.close()

    doc.set_metadata({"title": "Synthetic Science (test fixture)"})
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    doc.close()
    return path


def make_history_book(path: Path) -> Path:
    """A second, unrelated book used for isolation tests."""
    doc = pymupdf.open()
    p = doc.new_page(width=A4.width, height=A4.height)
    p.insert_text((LEFT, 80), "CHAPTER 3", fontsize=14)
    p.insert_text((LEFT, 115), "The Velmora Kingdom", fontsize=24)
    p.insert_text((LEFT, 160), "3.1 Founding of Velmora", fontsize=15)
    _paragraph(p, 180, (
        "The imaginary kingdom of Velmora was founded in the year 1204 by Queen Ostra. "
        "Its capital city, Brannick, was built beside a river of red clay. "
        "A zorblat festival was held in Brannick every spring."
    ))
    _footer(p, "41")
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    doc.close()
    return path


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("tests/fixtures/output")
    print(make_science_book(out / "synthetic_science.pdf"))
    print(make_history_book(out / "synthetic_history.pdf"))
