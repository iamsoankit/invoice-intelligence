# Private evaluation corpus

Build a **30–50 document** adjudicated set before claiming accuracy. Keep actual invoice text private and out of Git; use synthetic examples for tests only. Add one UTF-8 JSON object per line to a local `.jsonl` file (ignored by Git). Include all nine schema keys in every `ground_truth`; use explicit `null` when the document does not contain a field. `fields` may narrow which keys are scored.

Each row needs a unique `doc_id`, the exact `document_text`, and a `ground_truth` object with the correct values. Optional `fields` limits scoring to selected schema keys. See [`schema.json`](schema.json). Include varied layouts, currencies, missing fields, date formats, totals, and deliberate anomalies. Have a human verify every label against its source document and retain provenance/labeler notes outside the public repo.

Run `python evaluate.py /path/to/private-eval.jsonl --provider gemini` and repeat with `--provider ollama`. The dataset loader enforces 30–50 rows. Reports include exact-match accuracy per field and document-level predictions; results files may contain invoice data, so keep them private.
