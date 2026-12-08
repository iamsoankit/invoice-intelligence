"""Small provider adapters shared by the app, evaluation, and benchmark tools."""
from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any

EXTRACTION_INSTRUCTIONS = """Extract invoice fields and return only one JSON object. Use ISO YYYY-MM-DD dates, numeric amounts without currency symbols, and null for absent values. Schema keys: vendor_name, invoice_number, invoice_date, due_date, currency, subtotal, tax, total, payment_terms. Do not infer missing values.\nDOCUMENT:\n"""


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Model response did not contain a JSON object.") from None
        result = json.loads(cleaned[start:end + 1])
    if not isinstance(result, dict):
        raise ValueError("Model response must be a JSON object.")
    return result


class GeminiProvider:
    def __init__(self, model: str | None = None):
        key = os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GOOGLE_API_KEY is not set")
        from google import genai
        self.client = genai.Client(api_key=key)
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        self.last_usage: dict[str, int] = {}

    def extract(self, document: str) -> dict[str, Any]:
        response = self.client.models.generate_content(model=self.model, contents=EXTRACTION_INSTRUCTIONS + document)
        usage = getattr(response, "usage_metadata", None)
        self.last_usage = {"input_tokens": int(getattr(usage, "prompt_token_count", 0) or 0),
                           "output_tokens": int(getattr(usage, "candidates_token_count", 0) or 0)}
        return parse_json_object(response.text or "")


class OllamaProvider:
    def __init__(self, model: str | None = None, base_url: str | None = None, timeout: float = 180):
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout
        self.last_usage: dict[str, int] = {}

    def extract(self, document: str) -> dict[str, Any]:
        body = json.dumps({"model": self.model, "prompt": EXTRACTION_INSTRUCTIONS + document, "stream": False,
                           "format": "json", "options": {"temperature": 0}}).encode()
        request = urllib.request.Request(self.base_url + "/api/generate", data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode())
        except Exception as exc:
            raise RuntimeError(f"Ollama unavailable at {self.base_url}: {exc}") from exc
        self.last_usage = {"input_tokens": int(payload.get("prompt_eval_count", 0)), "output_tokens": int(payload.get("eval_count", 0))}
        return parse_json_object(payload.get("response", ""))


def cost_usd(usage: dict[str, int], input_per_million: float, output_per_million: float) -> float:
    return usage.get("input_tokens", 0) * input_per_million / 1_000_000 + usage.get("output_tokens", 0) * output_per_million / 1_000_000
