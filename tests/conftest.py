"""Shared pytest fixtures: synthetic PDFs, isolated settings and a mocked service."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import Settings  # noqa: E402
from tests.fakes import make_answer_model, make_vision_model  # noqa: E402
from tests.fixtures.make_pdfs import make_history_book, make_science_book  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "live: needs real Gemini credentials (RUN_LIVE_TESTS=1)")


@pytest.fixture(scope="session")
def pdf_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("pdfs")
    make_science_book(out / "synthetic_science.pdf")
    make_history_book(out / "synthetic_history.pdf")
    return out


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Settings pointing at a throw-away data/database folder."""
    s = Settings(
        data_dir=tmp_path / "data",
        database_dir=tmp_path / "database",
        embedding_provider="google",      # not used: tests inject fake embeddings
        chunk_size_tokens=60,             # tiny chunks so the small fixture yields several
        chunk_overlap_tokens=10,
        final_k=6,
    )
    s.ensure_dirs()
    return s


def make_service(settings: Settings):
    from rag.service import EduRAGService

    return EduRAGService(
        settings,
        embeddings=DeterministicFakeEmbedding(size=64),
        chat_llm=make_answer_model(),
        vision_llm=make_vision_model(),
    )


@pytest.fixture
def service(settings):
    return make_service(settings)


@pytest.fixture
def indexed(service, pdf_dir):
    """Service with both synthetic books uploaded and processed."""
    ids = {}
    for name in ("synthetic_science.pdf", "synthetic_history.pdf"):
        book, dup = service.add_book((pdf_dir / name).read_bytes(), name)
        assert not dup
        service.ingest(book.book_id)
        ids[name] = book.book_id
    return service, ids
