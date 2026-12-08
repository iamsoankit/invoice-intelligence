"""Vercel Python Function for invoice extraction and deterministic risk checks."""
from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from invoice_intelligence.analysis import run_pipeline
from invoice_intelligence.demo import demo_extract
from invoice_intelligence.providers import GeminiProvider

MAX_BODY_BYTES = 100_000


def gemini_enabled() -> bool:
    return os.getenv("ENABLE_PUBLIC_GEMINI", "false").strip().lower() in {"1", "true", "yes"} and bool(os.getenv("GOOGLE_API_KEY"))


def process_payload(payload: Any) -> tuple[int, dict[str, Any]]:
    if not isinstance(payload, dict):
        return 400, {"error": "Request body must be a JSON object."}
    text = payload.get("document_text", "")
    if not isinstance(text, str) or not text.strip():
        return 400, {"error": "Paste invoice text before running the audit."}
    mode = payload.get("mode", "demo")
    if mode not in {"demo", "gemini"}:
        return 400, {"error": "Mode must be demo or gemini."}
    if mode == "gemini" and not gemini_enabled():
        return 503, {"error": "Gemini mode is disabled or not configured for this deployment."}
    prior = payload.get("known_invoices", [])
    if not isinstance(prior, list):
        prior = []
    prior = [{key: row.get(key) for key in ("vendor_name", "invoice_number")} for row in prior[:250] if isinstance(row, dict)]
    vendor_list = {name.strip() for name in os.getenv("KNOWN_VENDORS", "").split(",") if name.strip()} or None
    try:
        if mode == "gemini":
            provider = GeminiProvider()
            extractor = provider.extract
            provider_name = provider.model
        else:
            extractor = demo_extract
            provider_name = "local demo rules"
        result = run_pipeline(text.strip(), extractor, known_invoices=prior, known_vendors=vendor_list)
        response = result.to_dict()
        response["provider"] = provider_name
        return 200, response
    except RuntimeError as exc:
        return 503, {"error": str(exc)}
    except Exception:
        # Never return provider exception payloads; they may include request details.
        return 502, {"error": "The invoice pipeline failed. Check function logs for details."}


class handler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._send_json(200, {"status": "ok", "service": "invoice-intelligence-api", "gemini_enabled": gemini_enabled()})

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid content length."})
            return
        if length <= 0 or length > MAX_BODY_BYTES:
            self._send_json(413 if length > MAX_BODY_BYTES else 400, {"error": "Request must contain an invoice under 100 KB."})
            return
        try:
            payload = json.loads(self.rfile.read(length))
            status, result = process_payload(payload)
            self._send_json(status, result)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json(400, {"error": "Request body must be valid JSON."})
        except Exception:
            # Never return provider exception payloads; they may include request details.
            self._send_json(502, {"error": "The invoice pipeline failed. Check function logs for details."})

    def log_message(self, format: str, *args: Any) -> None:
        # Avoid writing invoice content or request payloads into access logs.
        return
