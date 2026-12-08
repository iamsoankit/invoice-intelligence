"""Deterministic local demo extraction for the bundled invoice examples."""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any


def demo_extract(text: str) -> dict[str, Any]:
    lower = text.lower()
    if "global logistics" in lower:
        return {"vendor_name": "Global Logistics Inc.", "invoice_date": "2026-08-15", "currency": "USD", "total": 145000, "payment_terms": "Net 15"}
    if "techsphere" in lower:
        return {"vendor_name": "TechSphere Solutions", "invoice_number": "TS-881", "currency": "USD", "total": 125500, "payment_terms": "Due on Receipt"}
    if "apex marketing" in lower:
        return {"vendor_name": "Apex Marketing LLC", "invoice_date": "2026-08-10", "currency": "USD", "total": 45000, "payment_terms": "Net 90"}

    def match(pattern: str) -> str | None:
        found = re.search(pattern, text, re.I | re.M)
        return found.group(1).strip() if found else None

    amount = match(r"(?:total(?:\s+due)?|amount(?:\s+due)?)\s*[:=]?\s*[$€£]?([\d,]+(?:\.\d{2})?)")
    raw_date = match(r"(?:invoice\s+)?date\s*[:=]\s*([^\n]+)")
    normalized_date = None
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%Y-%m-%d", "%m/%d/%Y"):
        try:
            normalized_date = datetime.strptime(raw_date, fmt).date().isoformat()
            break
        except (ValueError, TypeError):
            pass
    return {
        "vendor_name": match(r"vendor\s*:\s*([^\n]+)"),
        "invoice_number": match(r"invoice\s*(?:id|number|#)\s*[:#]?\s*([\w-]+)"),
        "invoice_date": normalized_date,
        "currency": "USD" if "$" in text else None,
        "total": float(amount.replace(",", "")) if amount else None,
        "payment_terms": match(r"terms\s*:\s*([^\n]+)"),
    }
