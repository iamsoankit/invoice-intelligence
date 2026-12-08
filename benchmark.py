"""Paired Gemini and Ollama benchmark on one labeled JSONL document set."""
import json
import os
import time
from pathlib import Path

from invoice_intelligence.evaluation import evaluate, load_dataset
from invoice_intelligence.providers import GeminiProvider, OllamaProvider, cost_usd


def _rate(name: str) -> float | None:
    value = os.getenv(name)
    return float(value) if value is not None else None


def run_provider(name, factory, rows):
    started = time.perf_counter()
    try:
        provider = factory()
    except Exception as exc:
        return {"status": "skipped", "reason": str(exc)}
    predictions, latencies, costs, errors = [], [], [], []
    in_rate = _rate(name.upper() + "_INPUT_USD_PER_MILLION_TOKENS")
    out_rate = _rate(name.upper() + "_OUTPUT_USD_PER_MILLION_TOKENS")
    for row in rows:
        tick = time.perf_counter()
        try:
            pred = provider.extract(row["document_text"])
            predictions.append({**row, "_prediction": pred})
            usage = getattr(provider, "last_usage", {})
            if in_rate is not None and out_rate is not None:
                costs.append(cost_usd(usage, in_rate, out_rate))
            latencies.append({"doc_id": row["doc_id"], "latency_ms": (time.perf_counter() - tick) * 1000})
        except Exception as exc:
            errors.append({"doc_id": row["doc_id"], "error": str(exc)})
    quality = None
    if predictions and not errors:
        iterator = iter(x["_prediction"] for x in predictions)
        quality = evaluate(rows, lambda _text: next(iterator))
        quality.pop("documents", None)
    return {"status": "measured" if not errors else "partial", "model": provider.model, "documents_succeeded": len(predictions),
            "documents_failed": len(errors), "mean_latency_ms": sum(x["latency_ms"] for x in latencies) / len(latencies) if latencies else None,
            "per_document_latency_ms": latencies,
            "total_latency_seconds": time.perf_counter() - started,
            "estimated_total_cost_usd": sum(costs) if len(costs) == len(rows) and len(rows) > 0 else None,
            "estimated_cost_per_document_usd": sum(costs) / len(rows) if len(costs) == len(rows) and len(rows) > 0 else None,
            "cost_status": "configured" if len(costs) == len(rows) else "unknown; set per-million-token rates" if name == "gemini" else "local inference cost not configured",
            "quality": quality, "errors": errors}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("--output", default="benchmark-results.json")
    args = parser.parse_args()
    try:
        rows = load_dataset(args.dataset)
    except Exception as exc:
        report = {"status": "blocked", "reason": str(exc), "providers": {}}
    else:
        report = {"status": "completed", "document_count": len(rows), "providers": {
            "gemini": run_provider("gemini", GeminiProvider, rows),
            "ollama": run_provider("ollama", OllamaProvider, rows)}}
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
