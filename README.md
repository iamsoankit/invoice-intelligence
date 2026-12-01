# Invoice Intelligence ⚡

An invoice extraction and risk review demo with a static web interface and a Python serverless API, designed for Vercel. The workflow separates model extraction from deterministic checks and records each step so results can be inspected and benchmarked. `app.py` remains available as a local Streamlit development interface.

The static interface remains available between visits; API functions start on demand and may have a cold start after inactivity. This avoids Streamlit Community Cloud's sleeping-app screen. The web demo supports Gemini (server-side key) and deterministic demo mode. Ollama/Qwen remains available to the local benchmark runner; a local Ollama server is not reachable from a hosted function by default.

## Current evaluation status

No adjudicated 30–50 invoice corpus or model benchmark is committed. Accuracy, latency, and cost figures are therefore **pending**; this README reports no model scores as measured facts.

| Model | Documents | Per-field accuracy | Mean latency / document | Cost / document | Status |
| --- | ---: | --- | --- | --- | --- |
| Gemini (`GEMINI_MODEL`) | Pending | Pending | Pending | Pending rate configuration and run | Not run: labeled corpus required |
| Ollama (`OLLAMA_MODEL`) | Pending | Pending | Pending | Local cost not configured | Not run: labeled corpus and local model required |

Once a verified corpus is available, keep it outside Git and produce reports with the commands below. Results are run-specific artifacts, not checked-in benchmark claims.

## Workflow and risk controls

1. **Extract:** Gemini or local demo rules return the same invoice JSON schema in the web app; the CLI benchmark supports Gemini and local Ollama/Qwen.
2. **Validate:** Local checks compare subtotal + tax to total (±$0.02), validate ISO dates, find repeated vendor/invoice-number pairs in the current app session, flag vendors outside optional `KNOWN_VENDORS`, and detect payment-instruction change language.
3. **Explain:** Each deterministic flag is shown with severity and evidence. Step logs record status, elapsed milliseconds, field/flag counts, and explanation counts.

Validation rules are review aids, not payment authorization. Duplicate history in the web UI is held in browser `sessionStorage` and sent to the API for checks; the Streamlit UI keeps an in-memory session list. Neither is a persistent ledger. Configure `KNOWN_VENDORS` as a comma-separated baseline to enable the unusual-vendor check.

## Setup

### Vercel

Connect this GitHub repository to a Vercel project with the repository root as the project root. Vercel serves `public/index.html` as the static interface and builds `api/audit.py` as a Python Function. Gemini is disabled by default. To enable public Gemini requests, explicitly set `ENABLE_PUBLIC_GEMINI=true` and `GOOGLE_API_KEY` in Vercel project environment variables; optionally set `GEMINI_MODEL` and `KNOWN_VENDORS`. Because the endpoint is public and does not have a durable per-user rate limiter, only enable this when the provider key has suitable usage limits. No model key is required for demo mode. `.python-version` selects Python 3.12, and `vercel.json` sets the API maximum duration to 60 seconds.

### Local Streamlit interface

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Demo mode uses local rule-based extraction for the bundled examples. Set `GOOGLE_API_KEY` and optionally `GEMINI_MODEL` in the environment for local Gemini mode; never commit keys. For local inference benchmarks, install and start Ollama separately, pull a model such as `qwen2.5:7b`, then set `OLLAMA_MODEL` and optionally `OLLAMA_BASE_URL`.

## Evaluation dataset and accuracy

The JSONL row contract is in [`data/evaluation/schema.json`](data/evaluation/schema.json); dataset preparation guidance is in [`data/evaluation/README.md`](data/evaluation/README.md). The evaluation command requires 30–50 unique documents, compares normalized exact field values, and writes per-field accuracy plus document predictions.

```bash
python evaluate.py /private/path/eval.jsonl --provider gemini --output /private/path/gemini-eval.json
python evaluate.py /private/path/eval.jsonl --provider ollama --output /private/path/ollama-eval.json
```

Null fields are scored as correct only when the ground truth is also null. Monetary values are normalized to cents; strings are case- and whitespace-normalized. Protect input and output files because they may contain invoice information.

## Paired inference benchmark

Run both adapters against the same labeled corpus:

```bash
python benchmark.py /private/path/eval.jsonl --output /private/path/benchmark-results.json
```

The report includes success/failure counts, mean and per-document latency, field accuracy, estimated total cost, and estimated cost per document. Gemini cost is calculated only when both `GEMINI_INPUT_USD_PER_MILLION_TOKENS` and `GEMINI_OUTPUT_USD_PER_MILLION_TOKENS` are set. Ollama cost is unknown unless both corresponding `OLLAMA_*_USD_PER_MILLION_TOKENS` rates are set; local inference is not assumed free. Missing API keys or an unavailable Ollama server are reported as skipped, without stopping the other provider.

## Project layout

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit interface and demo/live orchestration |
| `invoice_intelligence/analysis.py` | Validation rules, risk flags, structured step logs |
| `invoice_intelligence/providers.py` | Gemini and Ollama/Qwen adapters and JSON parsing |
| `invoice_intelligence/evaluation.py` | Dataset validation and exact-match field metrics |
| `evaluate.py`, `benchmark.py` | Reproducible evaluation and paired timing/cost runs |
| `tests/` | Local unit checks; synthetic inputs only |

## Checks

```bash
python -m unittest discover -s tests -v
python -m compileall -q app.py invoice_intelligence evaluate.py benchmark.py
```
