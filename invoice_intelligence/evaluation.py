"""Ground-truth evaluation helpers. Inputs are JSON Lines; no scores are fabricated."""
from __future__ import annotations
import json
import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable

from invoice_intelligence.analysis import FIELDS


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
        for field in fields:
            expected, actual = row["ground_truth"].get(field), predicted.get(field)
            correct = _normalize(field, expected) == _normalize(field, actual)
            counts[field]["evaluated"] += 1
            counts[field]["correct"] += int(correct)
            record["fields"][field] = {"expected": expected, "predicted": actual, "correct": correct}
        details.append(record)
    metrics = {key: {**value, "accuracy": value["correct"] / value["evaluated"] if value["evaluated"] else None}
               for key, value in counts.items()}
    total_correct = sum(x["correct"] for x in counts.values())
    total = sum(x["evaluated"] for x in counts.values())
    return {"status": "measured", "document_count": len(rows), "overall_field_accuracy": total_correct / total if total else None,
            "fields": metrics, "documents": details}
