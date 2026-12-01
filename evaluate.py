"""Run `python evaluate.py path/to/private_eval.jsonl [gemini|ollama]`."""
import argparse
import json
from pathlib import Path

from invoice_intelligence.evaluation import evaluate, load_dataset
from invoice_intelligence.providers import GeminiProvider, OllamaProvider

parser = argparse.ArgumentParser()
parser.add_argument("dataset")
parser.add_argument("--provider", choices=("gemini", "ollama"), default="gemini")
parser.add_argument("--output", default="evaluation-results.json")
args = parser.parse_args()
rows = load_dataset(args.dataset)
provider = GeminiProvider() if args.provider == "gemini" else OllamaProvider()
report = evaluate(rows, provider.extract)
report.update(provider=args.provider, model=provider.model)
Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "documents"}, indent=2))
