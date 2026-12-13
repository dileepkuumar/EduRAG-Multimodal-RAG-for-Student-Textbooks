"""Unit tests for table computation, follow-up rewriting and citation validation."""

import pandas as pd
import pytest

from ingestion.records import SourceRecord
from rag.generation import NO_EVIDENCE_TOKEN, artifact_url, validate_citations
from rag.retrieval import RetrievedRecord, rewrite_follow_up
from rag.tables import ComputedFact, compute, detect_operation, to_numeric

DF = pd.DataFrame({"State": ["A", "B", "C"], "Area (km²)": ["1,200", "450", "3,050"],
                   "Population (lakh)": ["12.5", "40", "7"]})


@pytest.mark.parametrize("question,op", [
    ("Which state has the largest area?", "max"),
    ("Which has the lowest population?", "min"),
    ("What is the total area?", "sum"),
    ("Find the average population", "mean"),
    ("Arrange the states by area", "sort"),
    ("What is photosynthesis?", None),
])
def test_detect_operation(question, op):
    assert detect_operation(question) == op


def test_numeric_parsing_handles_commas_and_units():
    assert to_numeric(pd.Series(["1,250 km", "12.5%", "n/a"])).tolist()[:2] == [1250.0, 12.5]


def test_compute_max_min_sum_mean_sort():
    assert compute(DF, "Which state has the largest area?", "t1").row_label == "C"
    assert compute(DF, "Which state has the largest area?", "t1").value == 3050
    assert compute(DF, "lowest population", "t1").row_label == "C"
    assert compute(DF, "total area", "t1").value == 4700
    assert compute(DF, "average population", "t1").value == pytest.approx(19.8333, rel=1e-3)
    assert compute(DF, "arrange by area", "t1").value.startswith("C: 3050, A: 1200")


def test_compute_refuses_ambiguous_column():
    # Two numeric columns and no column word in the question: do not guess.
    assert compute(DF, "Which is the highest?", "t1") is None


def test_follow_up_rewrite_is_deterministic():
    history = [{"role": "user", "content": "What is a zorblat?"},
               {"role": "assistant", "content": "A cell [S1]"}]
    assert rewrite_follow_up("What does it store?", history) == "What is a zorblat? What does it store?"
    assert rewrite_follow_up("Explain the process of digestion in human beings in detail please",
                             history).startswith("Explain")
    assert rewrite_follow_up("What does it store?", []) == "What does it store?"


def _rec(i: int, ctype="text", **kw) -> RetrievedRecord:
    return RetrievedRecord(SourceRecord(
        record_id=f"bk-{ctype}-{i}", book_id="0123456789abcdef", filename="b.pdf",
        content_type=ctype, searchable_text=f"text {i}", page_number=i,
        artifact_path=f"books/0123456789abcdef/figures/p{i:04d}_fig01.png" if ctype == "image" else None,
        **kw), rank=i)


def test_invalid_citations_removed_and_valid_ones_resolved():
    sources = {"S1": _rec(1), "S2": _rec(2, "image")}
    out = validate_citations("Leaves are green [S1]. Roots absorb water [S9][S2]. Also [S1, S7].",
                             sources, {})
    assert out.status == "answered"
    assert "[S9]" not in out.answer and "[S7]" not in out.answer
    assert sorted(out.invalid_citations) == ["S7", "S9"]
    assert [c.source_id for c in out.citations] == ["S1", "S2"]
    assert out.citations[1].artifact_url == "/artifacts/0123456789abcdef/figures/p0002_fig01.png"


def test_computed_fact_cites_its_table():
    sources = {"S1": _rec(1), "S2": _rec(3, "table")}
    fact = ComputedFact("bk-table-3", "max", "Height", "Plant", 30, "Beta", "Beta is highest.")
    out = validate_citations("Beta is tallest [C1].", sources, {"C1": fact})
    assert [c.source_id for c in out.citations] == ["S2"]


def test_no_evidence_token():
    out = validate_citations(f"{NO_EVIDENCE_TOKEN} The book does not cover this.", {"S1": _rec(1)}, {})
    assert out.status == "insufficient_evidence" and not out.citations
    assert NO_EVIDENCE_TOKEN not in out.answer


def test_artifact_url_rejects_odd_paths():
    assert artifact_url("/etc/passwd") is None
    assert artifact_url("books/x/../../secret") is None
