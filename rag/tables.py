"""
Fixed, validated computation path for numerical table questions (spec 6).

We NEVER run code written by the LLM. Instead:
  1. detect a small set of operations from the question with keyword rules
     (max, min, sum, mean, count, sort),
  2. pick the numeric column whose header best matches the question words,
  3. compute the result with Pandas on the original CSV saved at ingestion,
  4. hand the result to the LLM as an extra, citable piece of evidence.
Everything here is deterministic and unit-tested.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

OPERATIONS: dict[str, tuple[str, ...]] = {
    "max": ("highest", "maximum", "largest", "greatest", "most", "tallest", "biggest", "max", "longest"),
    "min": ("lowest", "minimum", "smallest", "least", "fewest", "shortest", "min"),
    "sum": ("total", "sum", "altogether", "combined", "add up"),
    "mean": ("average", "mean"),
    "count": ("how many rows", "how many entries", "number of rows", "count"),
    "sort": ("arrange", "order", "rank", "sort", "ascending", "descending", "compare", "comparison"),
}
STOPWORDS = {"the", "of", "a", "an", "in", "is", "which", "what", "has", "have", "with",
             "table", "and", "to", "for", "by", "on", "are", "was", "were", "does", "do"}


@dataclass
class ComputedFact:
    record_id: str          # the table record the numbers came from
    operation: str
    column: str
    label_column: str | None
    value: float | int | str
    row_label: str | None
    detail: str             # sentence given to the LLM and shown to the user

    def as_prompt_text(self) -> str:
        return f"{self.detail} (computed with Pandas from table {self.record_id})"


def detect_operation(question: str) -> str | None:
    q = f" {question.lower()} "
    for op, words in OPERATIONS.items():
        if any(re.search(rf"\b{re.escape(w)}\b", q) for w in words):
            return op
    return None


def to_numeric(series: pd.Series) -> pd.Series:
    """'1,250 km' -> 1250.0 ; '12.5%' -> 12.5 ; text stays NaN."""
    cleaned = (series.astype(str)
               .str.replace(",", "", regex=False)
               .str.extract(r"(-?\d+(?:\.\d+)?)", expand=False))
    return pd.to_numeric(cleaned, errors="coerce")


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS}


def choose_columns(df: pd.DataFrame, question: str) -> tuple[str | None, str | None]:
    """Return (numeric target column, label column) or (None, None)."""
    numeric = [c for c in df.columns if to_numeric(df[c]).notna().mean() >= 0.6]
    if not numeric:
        return None, None
    q_tokens = _tokens(question)
    scored = sorted(((len(_tokens(str(c)) & q_tokens), c) for c in numeric), reverse=True)
    best_score, best = scored[0]
    if best_score == 0 and len(numeric) > 1:
        return None, None        # ambiguous: don't guess which column was meant
    labels = [c for c in df.columns if c not in numeric]
    return best, (labels[0] if labels else None)


def compute(df: pd.DataFrame, question: str, record_id: str) -> ComputedFact | None:
    op = detect_operation(question)
    if op is None or df.empty:
        return None
    column, label_col = choose_columns(df, question)
    if column is None:
        return None
    values = to_numeric(df[column])
    valid = values.notna()
    if not valid.any():
        return None

    def label(i) -> str | None:
        return str(df.loc[i, label_col]) if label_col else f"row {i + 1}"

    if op in ("max", "min"):
        idx = values[valid].idxmax() if op == "max" else values[valid].idxmin()
        value = values[idx]
        word = "highest" if op == "max" else "lowest"
        detail = f"In column '{column}', the {word} value is {_fmt(value)} ({label(idx)})."
        return ComputedFact(record_id, op, column, label_col, _fmt(value), label(idx), detail)
    if op == "sum":
        value = _fmt(values[valid].sum())
        detail = f"The total of column '{column}' over {int(valid.sum())} rows is {_fmt(value)}."
    elif op == "mean":
        value = _fmt(round(float(values[valid].mean()), 4))
        detail = f"The average of column '{column}' over {int(valid.sum())} rows is {value}."
    elif op == "count":
        value = int(valid.sum())
        detail = f"Column '{column}' has {value} numeric rows."
    else:  # sort / compare
        order = values[valid].sort_values(ascending=False)
        ranking = ", ".join(f"{label(i)}: {_fmt(v)}" for i, v in order.items())
        value = ranking
        detail = f"Rows ordered by '{column}' (high to low): {ranking}."
    return ComputedFact(record_id, op, column, label_col, _fmt(value) if op != "sort" else value, None, detail)


def _fmt(v):
    if hasattr(v, "item"):          # numpy scalar -> plain Python (JSON-safe)
        v = v.item()
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def compute_for_tables(question: str, tables: list[tuple[str, Path]], max_facts: int = 2) -> list[ComputedFact]:
    """Run the computation on each retrieved table (record_id, csv path)."""
    if detect_operation(question) is None:
        return []
    facts: list[ComputedFact] = []
    for record_id, csv_path in tables:
        try:
            df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        except Exception:
            continue
        fact = compute(df, question, record_id)
        if fact:
            facts.append(fact)
        if len(facts) >= max_facts:
            break
    return facts
