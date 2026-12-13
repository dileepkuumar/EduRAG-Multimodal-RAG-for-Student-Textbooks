"""
EduRAG evaluation (spec section 11).

Measures, separately for each question type (text / image / table / cross /
scanned / out_of_scope):
  * Retrieval Recall@k   - did any of the top-k retrieved records come from an expected page?
  * Citation accuracy    - share of cited pages that are expected pages
  * Answer correctness   - all `expected_contains` keywords appear in the answer
  * Correct decline      - out_of_scope questions answered with insufficient evidence
  * Latency              - end-to-end chat time
Optional (--deepeval): DeepEval Faithfulness, Answer Relevancy and Contextual
Recall with a Gemini judge, as in the reference evaluation_experiment.py.

The dataset refers to books by FILENAME; upload/process them first (UI or API).
Results are written to evaluation/results/. Nothing is invented: questions
without labels are reported as "not labelled".

Usage:
    uv run python evaluation/evaluate.py --dataset evaluation/dataset.synthetic.json
    uv run python evaluation/evaluate.py --dataset evaluation/my_ncert_eval.json --deepeval
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_dataset(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["questions"] if isinstance(data, dict) else data
    usable = [q for q in items if q.get("question") and "FILL_ME" not in json.dumps(q)]
    skipped = len(items) - len(usable)
    if skipped:
        print(f"Skipping {skipped} question(s) that still contain FILL_ME placeholders.")
    return usable


def evaluate_question(service, item: dict, book_ids: list[str], k: int) -> dict:
    expected_pages = set(item.get("expected_pages") or [])
    query_records = service.retriever.retrieve(item["question"], book_ids)[:k]
    retrieved_pages = [r.record.page_number for r in query_records]

    t0 = time.perf_counter()
    result = service.chat(item["question"], book_ids, history=item.get("history", []))
    latency = (time.perf_counter() - t0) * 1000

    cited_pages = [c["page_number"] for c in result["citations"]]
    row = {
        "id": item.get("id"),
        "type": item.get("type", "text"),
        "question": item["question"],
        "status": result["status"],
        "answer": result["answer"],
        "cited_pages": cited_pages,
        "retrieved_pages_top_k": retrieved_pages,
        "latency_ms": round(latency, 1),
        "contexts": [r.record.searchable_text for r in query_records],
    }
    if item.get("type") == "out_of_scope":
        row["correct_decline"] = result["status"] == "insufficient_evidence"
        return row
    if expected_pages:
        row["recall_at_k"] = float(bool(expected_pages & set(retrieved_pages)))
        if cited_pages:
            row["citation_accuracy"] = sum(p in expected_pages for p in cited_pages) / len(cited_pages)
        else:
            row["citation_accuracy"] = 0.0
    if item.get("expected_contains"):
        answer = result["answer"].lower()
        row["answer_correct"] = all(w.lower() in answer for w in item["expected_contains"])
    return row


def summarise(rows: list[dict]) -> dict:
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    by_type["ALL"] = rows

    def mean(key, group):
        vals = [float(r[key]) for r in group if key in r]
        return (round(statistics.mean(vals), 3), len(vals)) if vals else (None, 0)

    summary = {}
    for t, group in by_type.items():
        summary[t] = {
            "n": len(group),
            "recall_at_k": mean("recall_at_k", group),
            "citation_accuracy": mean("citation_accuracy", group),
            "answer_correct": mean("answer_correct", group),
            "correct_decline": mean("correct_decline", group),
            "faithfulness": mean("faithfulness", group),
            "answer_relevancy": mean("answer_relevancy", group),
            "contextual_recall": mean("contextual_recall", group),
            "median_latency_ms": round(statistics.median(r["latency_ms"] for r in group), 1),
        }
    return summary


def run_deepeval(rows: list[dict], items: dict[str, dict]) -> None:
    """Adds DeepEval scores in place (needs `uv sync --extra eval`)."""
    from deepeval.metrics import AnswerRelevancyMetric, ContextualRecallMetric, FaithfulnessMetric
    from deepeval.models import GeminiModel
    from deepeval.test_case import LLMTestCase

    use_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in {"1", "true", "yes"}
    judge = GeminiModel(
        model=os.getenv("EVAL_JUDGE_MODEL", "gemini-2.5-flash-lite"),
        use_vertexai=use_vertex,
        project=os.getenv("GOOGLE_CLOUD_PROJECT") if use_vertex else None,
        location=os.getenv("GOOGLE_CLOUD_LOCATION") if use_vertex else None,
        api_key=None if use_vertex else (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")),
        temperature=0,
    )
    for row in rows:
        if row["type"] == "out_of_scope" or row["status"] != "answered":
            continue
        case = LLMTestCase(
            input=row["question"], actual_output=row["answer"],
            expected_output=items[row["id"]].get("expected_answer"),
            retrieval_context=row["contexts"])
        metrics = {"faithfulness": FaithfulnessMetric(threshold=0.7, model=judge),
                   "answer_relevancy": AnswerRelevancyMetric(threshold=0.7, model=judge)}
        if case.expected_output:
            metrics["contextual_recall"] = ContextualRecallMetric(threshold=0.7, model=judge)
        for name, metric in metrics.items():
            try:
                metric.measure(case)
                row[name] = metric.score
            except Exception as exc:   # judge failures are reported, not hidden
                row[f"{name}_error"] = f"{type(exc).__name__}: {str(exc)[:120]}"


def run_evaluation(service, dataset: list[dict], k: int = 5, use_deepeval: bool = False) -> dict:
    by_filename: dict[str, list[str]] = defaultdict(list)
    for b in service.list_books():
        if b.status == "ready":
            by_filename[b.filename].append(b.book_id)
    rows, missing = [], set()
    for item in dataset:
        book_ids = [bid for name in item["books"] for bid in by_filename.get(name, [])]
        if not book_ids:
            missing.update(item["books"])
            continue
        rows.append(evaluate_question(service, item, book_ids, k))
    if use_deepeval and rows:
        run_deepeval(rows, {q.get("id"): q for q in dataset})
    return {"k": k, "summary": summarise(rows) if rows else {}, "rows": rows,
            "missing_books": sorted(missing)}


def write_report(report: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out_dir / f"eval-{stamp}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    lines = [f"# EduRAG evaluation ({stamp})", "", f"Recall@k with k={report['k']}", "",
             "| type | n | Recall@k | citation acc. | answer correct | correct decline | faithfulness | relevancy | median latency (ms) |",
             "|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda v: "n/a" if v[0] is None else f"{v[0]} (n={v[1]})"  # noqa: E731
    for t, s in report["summary"].items():
        lines.append(f"| {t} | {s['n']} | {fmt(s['recall_at_k'])} | {fmt(s['citation_accuracy'])} | "
                     f"{fmt(s['answer_correct'])} | {fmt(s['correct_decline'])} | {fmt(s['faithfulness'])} | "
                     f"{fmt(s['answer_relevancy'])} | {s['median_latency_ms']} |")
    if report["missing_books"]:
        lines += ["", f"Books not found (upload them first): {', '.join(report['missing_books'])}"]
    md = out_dir / f"eval-{stamp}.md"
    md.write_text("\n".join(lines) + "\n")
    return md


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--deepeval", action="store_true", help="also run DeepEval metrics (extra API calls)")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()

    from config import get_settings
    from rag.service import EduRAGService

    service = EduRAGService(get_settings())
    report = run_evaluation(service, load_dataset(args.dataset), args.k, args.deepeval)
    path = write_report(report, args.out)
    print(path.read_text())


if __name__ == "__main__":
    main()
