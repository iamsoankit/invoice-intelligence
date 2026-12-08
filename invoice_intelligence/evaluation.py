"""Evaluation helpers.

Two evaluators share this module:
  * `load_dataset` / `evaluate`: field accuracy on a private 30–50 document corpus
    (used by evaluate.py and benchmark.py). Inputs are JSON Lines; no scores are fabricated.
  * `load_labeled_cases` / `score_case` / `summarize`: end-to-end audit scoring (risk tier,
    fields, policy citations) on the bundled evals/dataset.jsonl.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from invoice_intelligence.analysis import FIELDS

from .config import PACKAGE_DIR
from .schemas import PipelineResult

DATASET_PATH = PACKAGE_DIR.parent / "evals" / "dataset.jsonl"


# --- Private corpus: per-field accuracy ------------------------------------------------

def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not 30 <= len(rows) <= 50:
        raise ValueError(f"Evaluation set must contain 30–50 documents; found {len(rows)}.")
    ids = set()
    for row in rows:
        if not row.get("doc_id") or row["doc_id"] in ids or not row.get("document_text") or not isinstance(row.get("ground_truth"), dict):
            raise ValueError("Each row needs a unique doc_id, document_text, and ground_truth object.")
        fields = row.get("fields", list(FIELDS))
        if not fields or not set(fields).issubset(FIELDS) or not set(FIELDS).issubset(row["ground_truth"]):
            raise ValueError("Each row must provide ground truth for every schema field; use null when absent.")
        ids.add(row["doc_id"])
    return rows


def _normalize(field: str, value: Any) -> Any:
    if value is None or value == "":
        return None
    if field in {"subtotal", "tax", "total"}:
        try:
            return Decimal(str(value).replace(",", "").replace("$", "")).quantize(Decimal("0.01"))
        except InvalidOperation:
            return str(value).strip().casefold()
    if isinstance(value, str):
        return re.sub(r"\s+", " ", value).strip().casefold()
    return value


def evaluate(rows: list[dict[str, Any]], extract: Callable[[str], dict[str, Any]]) -> dict[str, Any]:
    counts = defaultdict(lambda: {"correct": 0, "evaluated": 0})
    details = []
    for row in rows:
        predicted = extract(row["document_text"])
        fields = row.get("fields", list(FIELDS))
        record = {"doc_id": row["doc_id"], "fields": {}}
        for field_name in fields:
            expected, actual = row["ground_truth"].get(field_name), predicted.get(field_name)
            correct = _normalize(field_name, expected) == _normalize(field_name, actual)
            counts[field_name]["evaluated"] += 1
            counts[field_name]["correct"] += int(correct)
            record["fields"][field_name] = {"expected": expected, "predicted": actual, "correct": correct}
        details.append(record)
    metrics = {key: {**value, "accuracy": value["correct"] / value["evaluated"] if value["evaluated"] else None}
               for key, value in counts.items()}
    total_correct = sum(x["correct"] for x in counts.values())
    total = sum(x["evaluated"] for x in counts.values())
    return {"status": "measured", "document_count": len(rows), "overall_field_accuracy": total_correct / total if total else None,
            "fields": metrics, "documents": details}


# --- Bundled labeled cases: end-to-end audit scoring ------------------------------------

def load_labeled_cases(path: Path = DATASET_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _matches(expected, actual) -> bool:
    if isinstance(expected, float) or isinstance(actual, float):
        try:
            return abs(float(expected) - float(actual)) < 0.01
        except (TypeError, ValueError):
            return False
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip().lower() == actual.strip().lower()
    return expected == actual


@dataclass
class CaseScore:
    id: str
    expected_tier: str
    predicted_tier: str
    field_hits: int
    field_total: int
    policy_tp: int
    policy_fp: int
    policy_fn: int
    latency_ms: float
    tokens: int
    field_misses: list[str] = field(default_factory=list)

    @property
    def tier_correct(self) -> bool:
        return self.expected_tier == self.predicted_tier


def score_case(case: dict, result: PipelineResult) -> CaseScore:
    expected = case["expected"]
    extracted = result.extraction.model_dump()
    misses = [k for k, v in expected["fields"].items() if not _matches(v, extracted.get(k))]
    predicted_ids = {pid for f in result.audit.findings for pid in f.policy_ids}
    expected_ids = set(expected["policy_ids"])
    return CaseScore(
        id=case["id"],
        expected_tier=expected["risk_tier"],
        predicted_tier=result.audit.risk_tier.value,
        field_hits=len(expected["fields"]) - len(misses),
        field_total=len(expected["fields"]),
        policy_tp=len(predicted_ids & expected_ids),
        policy_fp=len(predicted_ids - expected_ids),
        policy_fn=len(expected_ids - predicted_ids),
        latency_ms=result.total_latency_ms,
        tokens=result.total_tokens,
        field_misses=misses,
    )


def summarize(scores: list[CaseScore]) -> dict:
    tp = sum(s.policy_tp for s in scores)
    fp = sum(s.policy_fp for s in scores)
    fn = sum(s.policy_fn for s in scores)
    n = max(len(scores), 1)
    return {
        "cases": len(scores),
        "tier_accuracy": sum(s.tier_correct for s in scores) / n,
        "field_accuracy": sum(s.field_hits for s in scores) / max(sum(s.field_total for s in scores), 1),
        "policy_precision": tp / (tp + fp) if tp + fp else 1.0,
        "policy_recall": tp / (tp + fn) if tp + fn else 1.0,
        "avg_latency_ms": sum(s.latency_ms for s in scores) / n,
        "total_tokens": sum(s.tokens for s in scores),
    }
