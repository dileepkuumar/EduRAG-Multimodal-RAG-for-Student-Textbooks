"""
End-to-end tests of the RAG service with MOCK models (no credentials needed).

Real components: PyMuPDF extraction, chunking, Chroma, SQL record manager,
BM25 + EnsembleRetriever, table computation, prompt building, citation
validation. Mocked: Gemini (tests/fakes.py) and embeddings
(DeterministicFakeEmbedding, so dense search is random and BM25 carries
relevance in these tests).
"""

import json
import subprocess
import sys
from pathlib import Path

from tests.fakes import count_images

ROOT = Path(__file__).resolve().parents[1]


def test_ingestion_status_and_counts(indexed):
    service, ids = indexed
    book = service.get_book(ids["synthetic_science.pdf"])
    assert book.status == "ready", book.message
    assert book.counts["figures"] == 2
    assert book.counts["tables"] == 1
    assert book.counts["ocr_pages"] == 1
    assert book.unreadable_pages == []


def test_text_question_cites_correct_page(indexed):
    service, ids = indexed
    result = service.chat("What is a zorblat?", [ids["synthetic_science.pdf"]])
    assert result["status"] == "answered"
    assert "blue light" in result["answer"]
    cite = result["citations"][0]
    assert cite["content_type"] == "text"
    assert cite["page_number"] == 1 and cite["printed_page_label"] == "11"
    assert cite["chapter"] == "Chapter 1: Test Plants"


def test_visual_question_returns_figure_and_sends_image(indexed):
    service, ids = indexed
    result = service.chat("What is Trevel?", [ids["synthetic_science.pdf"]])
    assert result["status"] == "answered"
    [visual] = [v for v in result["visuals"] if v["content_type"] == "image"]
    assert visual["caption"] == "Figure 1.1 Parts of the test plant"
    assert visual["artifact_url"].startswith("/artifacts/")
    # The actual figure image (not just its caption) was sent to the model.
    last_prompt = service._chat_llm.calls[-1][-1]
    assert count_images(last_prompt) >= 1


def test_table_question_uses_exact_computation(indexed):
    service, ids = indexed
    result = service.chat("Which plant has the highest height?", [ids["synthetic_science.pdf"]])
    [fact] = result["computed"]
    assert fact["row_label"] == "Beta" and fact["value"] == 30
    assert result["citations"][0]["content_type"] == "table"
    assert result["citations"][0]["table_url"].endswith(".csv")
    json.dumps(result)  # response must be JSON serialisable (no numpy types)


def test_scanned_page_is_searchable_via_ocr(indexed):
    service, ids = indexed
    result = service.chat("What does the quorn valve do?", [ids["synthetic_science.pdf"]])
    assert result["status"] == "answered"
    assert result["citations"][0]["content_type"] == "page"
    assert result["citations"][0]["page_number"] == 4


def test_out_of_scope_question_is_declined(indexed):
    service, ids = indexed
    result = service.chat("Who painted the Mona Lisa?", [ids["synthetic_science.pdf"]])
    assert result["status"] == "insufficient_evidence"
    assert result["citations"] == []


def test_book_isolation(indexed):
    service, ids = indexed
    science, history = ids["synthetic_science.pdf"], ids["synthetic_history.pdf"]
    # "zorblat" appears in BOTH books; selecting one must never return the other.
    for selected, other in ((science, history), (history, science)):
        result = service.chat("Tell me about the zorblat", [selected])
        assert result["retrieved"], "expected some evidence"
        assert all(r["book_id"] == selected for r in result["retrieved"])
        assert all(c["book_id"] != other for c in result["citations"])


def test_cross_book_question_can_use_both(indexed):
    service, ids = indexed
    result = service.chat("zorblat festival Brannick", list(ids.values()))
    assert {r["book_id"] for r in result["retrieved"]} == set(ids.values())


def test_reupload_does_not_duplicate(indexed, pdf_dir):
    service, ids = indexed
    science = ids["synthetic_science.pdf"]
    before = service.index.count(science)
    book, duplicate = service.add_book((pdf_dir / "synthetic_science.pdf").read_bytes(), "copy.pdf")
    assert duplicate and book.book_id == science
    # Even forcing a re-index adds nothing new (record manager skips identical chunks).
    service.ingest(science)
    assert service.index.count(science) == before
    assert service.get_book(science).counts["added"] == 0


def test_delete_removes_records_and_files(indexed):
    service, ids = indexed
    history = ids["synthetic_history.pdf"]
    book_dir = service.settings.books_dir / history
    assert book_dir.exists()
    assert service.delete_book(history)
    assert service.index.count(history) == 0
    assert not book_dir.exists()
    assert service.get_book(history) is None


def test_persistence_across_process_restart(indexed):
    """A brand-new Python process sees the indexed book and can retrieve from it."""
    service, ids = indexed
    s = service.settings
    script = f"""
import sys; sys.path.insert(0, {str(ROOT)!r})
from pathlib import Path
from config import Settings
from tests.conftest import make_service
s = Settings(data_dir=Path({str(s.data_dir)!r}), database_dir=Path({str(s.database_dir)!r}),
             chunk_size_tokens=60, chunk_overlap_tokens=10)
svc = make_service(s)
r = svc.chat("What is a zorblat?", [{ids['synthetic_science.pdf']!r}])
print(r["status"], r["citations"][0]["page_number"])
"""
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "answered 1"
