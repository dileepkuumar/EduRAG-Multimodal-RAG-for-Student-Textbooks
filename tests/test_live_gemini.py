"""
LIVE integration tests: real Gemini models and real embeddings.

Skipped unless RUN_LIVE_TESTS=1 and credentials are configured in .env.
They cost a few API calls. Run with:
    RUN_LIVE_TESTS=1 uv run pytest -m live -v
"""

import os

import pytest

from config import Settings, credentials_configured

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("RUN_LIVE_TESTS") != "1" or not credentials_configured(),
                       reason="set RUN_LIVE_TESTS=1 and Gemini credentials to run live tests"),
]


@pytest.fixture(scope="module")
def live_service(tmp_path_factory, pdf_dir):
    from rag.service import EduRAGService

    tmp = tmp_path_factory.mktemp("live")
    settings = Settings(data_dir=tmp / "data", database_dir=tmp / "database")
    service = EduRAGService(settings)          # real Gemini + real embeddings
    book, _ = service.add_book((pdf_dir / "synthetic_science.pdf").read_bytes(), "synthetic_science.pdf")
    service.ingest(book.book_id)
    info = service.get_book(book.book_id)
    assert info.status == "ready", info.message
    return service, book.book_id


def test_live_figure_descriptions_and_ocr(live_service):
    service, book_id = live_service
    info = service.get_book(book_id)
    assert info.counts["figures"] == 2
    assert info.counts["ocr_pages"] == 1, info.warnings
    assert not any("description unavailable" in w for w in info.warnings), info.warnings


def test_live_visual_question(live_service):
    service, book_id = live_service
    r = service.chat("In Figure 1.1, which label is on the round bud at the top of the stem?", [book_id])
    assert r["status"] == "answered", r
    assert "trevel" in r["answer"].lower()
    assert any(c["content_type"] == "image" for c in r["citations"])


def test_live_table_and_out_of_scope(live_service):
    service, book_id = live_service
    r = service.chat("Which plant has the highest height?", [book_id])
    assert "beta" in r["answer"].lower()
    r = service.chat("Who painted the Mona Lisa?", [book_id])
    assert r["status"] == "insufficient_evidence"
