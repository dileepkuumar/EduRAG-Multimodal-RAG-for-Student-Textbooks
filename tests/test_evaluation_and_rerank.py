"""The evaluation script and the optional reranker hook, run against mock models."""

import json
from pathlib import Path

from evaluation.evaluate import load_dataset, run_evaluation, write_report
from rag.retrieval import HybridRetriever

DATASET = Path(__file__).resolve().parents[1] / "evaluation" / "dataset.synthetic.json"


def test_evaluation_runs_and_reports_per_type(indexed, tmp_path):
    service, _ = indexed
    report = run_evaluation(service, load_dataset(DATASET), k=5)
    assert report["missing_books"] == []
    summary = report["summary"]
    assert {"text", "image", "table", "scanned", "cross", "out_of_scope", "ALL"} <= set(summary)
    # With mock models these numbers only prove the plumbing works; they are
    # NOT quality results. Real numbers require Gemini (see README).
    assert summary["out_of_scope"]["correct_decline"][0] == 1.0
    md = write_report(report, tmp_path)
    assert "Recall@k" in md.read_text()
    json.dumps(report)


def test_template_questions_with_placeholders_are_skipped():
    template = DATASET.parent / "ncert_life_processes.template.json"
    usable = load_dataset(template)
    assert [q["id"] for q in usable] == []   # every question still has a FILL_ME somewhere


class ReverseReranker:
    """Fake cross-encoder: prefers records mentioning 'Velmora'."""
    def predict(self, pairs):
        return [1.0 if "Velmora" in text else 0.0 for _, text in pairs]


def test_reranker_hook_reorders(indexed):
    service, ids = indexed
    retriever = HybridRetriever(service.index, service.settings, reranker=ReverseReranker())
    results = retriever.retrieve("zorblat festival", list(ids.values()))
    assert "Velmora" in results[0].record.searchable_text
