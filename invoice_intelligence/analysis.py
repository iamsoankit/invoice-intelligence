"""Extraction orchestration, deterministic invoice checks, and audit logs."""
from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

FIELDS = ("vendor_name", "invoice_number", "invoice_date", "due_date", "currency", "subtotal", "tax", "total", "payment_terms")


def extract_risk_tier(analysis_text: str) -> str:
    for tier in ("CRITICAL", "SECURE", "MODERATE"):
        if f"[{tier}]" in analysis_text:
            return tier
    return "MODERATE"


def json_to_csv(json_payload: str) -> str:
    parsed = json.loads(json_payload)
    if not isinstance(parsed, dict):
        raise ValueError("JSON payload must contain an object.")
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=parsed.keys())
    writer.writeheader()
    writer.writerow(parsed)
    return output.getvalue()


@dataclass
class RiskFlag:
    code: str
    severity: str
    message: str
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepLog:
    step: str
    status: str
    duration_ms: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineResult:
    invoice: dict[str, Any]
    flags: list[RiskFlag]
    explanations: list[str]
    risk_tier: str
    logs: list[StepLog]

    def to_dict(self) -> dict[str, Any]:
        return {"invoice": self.invoice, "flags": [asdict(x) for x in self.flags], "explanations": self.explanations,
                "risk_tier": self.risk_tier, "steps": [asdict(x) for x in self.logs]}


def _amount(value: Any) -> Decimal | None:
    if value is None or value == "":
        return None
    try:
        return Decimal(str(value).replace(",", "").replace("$", "").replace("€", "").replace("£", "").strip())
    except InvalidOperation:
        return None


def validate_invoice(invoice: dict[str, Any], raw_text: str = "", known_invoices: list[dict[str, Any]] | None = None,
                     known_vendors: set[str] | None = None, tolerance: Decimal = Decimal("0.02")) -> list[RiskFlag]:
    """Apply explainable local checks; no model-generated verdicts are treated as validation."""
    flags: list[RiskFlag] = []
    subtotal, tax, total = (_amount(invoice.get(k)) for k in ("subtotal", "tax", "total"))
    if subtotal is not None and tax is not None and total is not None and abs(subtotal + tax - total) > tolerance:
        flags.append(RiskFlag("amount_mismatch", "high", "Subtotal plus tax does not match the invoice total.",
                              {"subtotal": str(subtotal), "tax": str(tax), "total": str(total), "expected_total": str(subtotal + tax)}))
    for key in ("invoice_date", "due_date"):
        value = invoice.get(key)
        if value:
            try:
                date.fromisoformat(str(value))
            except ValueError:
                flags.append(RiskFlag("invalid_date", "medium", f"{key.replace('_', ' ').title()} is not ISO YYYY-MM-DD.", {key: value}))
    inv_number = str(invoice.get("invoice_number") or "").strip().casefold()
    vendor = str(invoice.get("vendor_name") or "").strip().casefold()
    if inv_number and any(str(x.get("invoice_number") or "").strip().casefold() == inv_number and
                          str(x.get("vendor_name") or "").strip().casefold() == vendor for x in known_invoices or []):
        flags.append(RiskFlag("duplicate_invoice", "high", "Invoice number already exists for this vendor.",
                              {"vendor_name": invoice.get("vendor_name"), "invoice_number": invoice.get("invoice_number")}))
    if vendor and known_vendors is not None and vendor not in {x.casefold() for x in known_vendors}:
        flags.append(RiskFlag("unusual_vendor", "medium", "Vendor is not present in the configured vendor allowlist.", {"vendor_name": invoice.get("vendor_name")}))
    if raw_text and re.search(r"(?:routing|bank|wire|remittance).{0,50}(?:chang|new|different)", raw_text, re.I | re.S):
        flags.append(RiskFlag("payment_instruction_change", "high", "Document requests a change to payment instructions; verify through a trusted channel."))
    return flags


def run_pipeline(raw_text: str, extract: Callable[[str], dict[str, Any]], *, known_invoices: list[dict[str, Any]] | None = None,
                 known_vendors: set[str] | None = None) -> PipelineResult:
    """Run explicit extract → validate → explain stages and retain per-stage timings."""
    import time
    logs: list[StepLog] = []
    start = time.perf_counter()
    invoice = extract(raw_text)
    if not isinstance(invoice, dict):
        raise ValueError("Extractor must return a JSON object.")
    invoice = {key: invoice.get(key) for key in FIELDS} | {k: v for k, v in invoice.items() if k not in FIELDS}
    logs.append(StepLog("extract", "completed", (time.perf_counter() - start) * 1000, {"field_count": len(invoice)}))
    start = time.perf_counter()
    flags = validate_invoice(invoice, raw_text, known_invoices, known_vendors)
    logs.append(StepLog("validate", "completed", (time.perf_counter() - start) * 1000, {"flag_count": len(flags)}))
    start = time.perf_counter()
    explanations = [f"{flag.severity.upper()}: {flag.message}" for flag in flags] or ["No deterministic risk checks were triggered."]
    logs.append(StepLog("explain", "completed", (time.perf_counter() - start) * 1000, {"explanation_count": len(explanations)}))
    tier = "CRITICAL" if any(x.severity == "high" for x in flags) else "MODERATE" if flags else "SECURE"
    return PipelineResult(invoice, flags, explanations, tier, logs)
