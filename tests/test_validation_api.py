import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from api.audit import process_payload
from invoice_intelligence.analysis import json_to_csv, run_pipeline, validate_invoice
from invoice_intelligence.evaluation import evaluate, load_dataset
from invoice_intelligence.providers import parse_json_object


class PipelineTests(unittest.TestCase):
    def test_amount_mismatch(self):
        flags = validate_invoice({"subtotal": 10, "tax": 1, "total": 20})
        self.assertEqual([x.code for x in flags], ["amount_mismatch"])

    def test_duplicate_and_unusual_vendor(self):
        flags = validate_invoice({"vendor_name": "Acme", "invoice_number": "A-1"}, known_invoices=[{"vendor_name": "ACME", "invoice_number": "a-1"}], known_vendors={"other"})
        self.assertEqual({x.code for x in flags}, {"duplicate_invoice", "unusual_vendor"})

    def test_invalid_date_and_changed_payment_instructions(self):
        flags = validate_invoice({"invoice_date": "yesterday"}, "Our bank details changed; wire funds here")
        self.assertEqual({x.code for x in flags}, {"invalid_date", "payment_instruction_change"})

    def test_pipeline_step_order_and_risk_tier(self):
        result = run_pipeline("", lambda _: {"subtotal": 10, "tax": 1, "total": 20})
        self.assertEqual([x.step for x in result.logs], ["extract", "validate", "explain"])
        self.assertEqual(result.risk_tier, "CRITICAL")
        self.assertEqual(len(result.explanations), 1)

    def test_json_parsing_and_csv(self):
        self.assertEqual(parse_json_object("```json\n{\"a\": 1}\n```"), {"a": 1})
        self.assertIn("vendor", json_to_csv('{"vendor":"Acme"}'))

    def test_field_metrics(self):
        rows = [{"doc_id": "1", "document_text": "doc", "ground_truth": {"vendor_name": "Acme"}}]
        report = evaluate(rows, lambda _: {"vendor_name": "acme"})
        self.assertEqual(report["fields"]["vendor_name"]["accuracy"], 1.0)
        self.assertEqual(report["status"], "measured")

    def test_dataset_size_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "small.jsonl"
            path.write_text('{"doc_id":"synthetic-test","document_text":"test","ground_truth":{}}\n')
            with self.assertRaisesRegex(ValueError, "30–50"):
                load_dataset(path)

    def test_dataset_requires_selected_ground_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unlabeled.jsonl"
            rows = [{"doc_id": str(i), "document_text": "synthetic test", "fields": ["vendor_name"], "ground_truth": {}} for i in range(30)]
            path.write_text("\n".join(json.dumps(row) for row in rows))
            with self.assertRaisesRegex(ValueError, "ground truth"):
                load_dataset(path)

    def test_serverless_handler_demo_and_duplicate_check(self):
        document = "Vendor: Example LLC\nInvoice ID: INV-101\nDate: 2026-08-15\nTotal: $42.00"
        status, first = process_payload({"document_text": document, "mode": "demo"})
        self.assertEqual(status, 200)
        self.assertEqual(first["risk_tier"], "SECURE")
        status, second = process_payload({"document_text": document, "mode": "demo", "known_invoices": [first["invoice"]]})
        self.assertEqual(status, 200)
        self.assertIn("duplicate_invoice", {flag["code"] for flag in second["flags"]})

    def test_public_gemini_is_opt_in(self):
        with patch.dict(os.environ, {}, clear=True):
            status, response = process_payload({"document_text": "test invoice", "mode": "gemini"})
        self.assertEqual(status, 503)
        self.assertIn("disabled", response["error"])


if __name__ == "__main__":
    unittest.main()
