"""Second task: structured extraction from messy invoice text -> strict JSON.

Exists to prove the framework generalizes beyond prose narration: different
output modality (JSON), different checks (field equality + format), different
failure modes (distractor numbers, date reformatting, null handling).

Cases are synthetic invoice emails with deliberate traps: PO numbers and
account numbers that look like invoice numbers, a mid-text unrelated dollar
amount, human-format dates that must be emitted as ISO, and a due date that is
sometimes absent (the model must emit null, not invent one).
"""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from typing import Any

from ..task import Task

VENDORS = [
    "Northwind Logistics", "Acme Industrial Supply", "Blue Harbor Consulting",
    "Cedar Point Media", "Helios Energy Services", "Kestrel Data Systems",
    "Marigold Catering Co", "Quarry Lane Hardware", "Stratus Print Group",
    "Vela Maritime Partners", "Foxglove Analytics", "Ironwood Facilities",
]

TEMPLATES = [
    (
        "From: billing@{vendor_slug}.com\nSubject: Invoice {number}\n\n"
        "Hi team,\n\nPlease find attached invoice {number} from {vendor} for "
        "{total_text}.{due_clause} Reference PO {po} on your records; questions go to "
        "our AR desk (account {account}).\n\nThanks,\nAccounts Receivable"
    ),
    (
        "INVOICE NOTICE\nVendor: {vendor}\nDocument no: {number}\nPO: {po}\n"
        "Customer account: {account}\n\nAmount due: {total_text}.{due_clause} "
        "A late fee of $75.00 applies after the grace period."
    ),
    (
        "Hello,\n\nThis is a reminder that {vendor} issued invoice {number} "
        "for {total_text}.{due_clause} Your account number with us is {account}; "
        "the original purchase order was {po}.\n\nRegards,\n{vendor} Billing"
    ),
]

INSTRUCTION = (
    "Extract the invoice details from the text below. Respond with ONLY a JSON "
    "object with exactly these keys: vendor (string), invoice_number (string), "
    "total (number, no currency symbol), due_date (ISO YYYY-MM-DD string, or null "
    "if no due date is stated). No other text.\n\n"
)


def _human_date(d: date) -> str:
    return f"{d.strftime('%B')} {d.day}, {d.year}"


class InvoiceExtractTask(Task):
    """Messy invoice text in, strict JSON out, with planted distractors."""

    name = "invoice-extract"
    max_output_tokens = 120

    def case(self, seed: int) -> dict[str, Any] | None:
        rng = random.Random(seed)
        vendor = rng.choice(VENDORS)
        number = f"INV-{rng.randrange(10_000, 99_999)}"
        po = f"PO-{rng.randrange(10_000, 99_999)}"  # distractor
        account = f"{rng.randrange(100_000, 999_999)}"  # distractor
        total = round(rng.uniform(80, 95_000), 2)
        total_text = f"${total:,.2f}"

        has_due = rng.random() < 0.8
        due = date(2026, 1, 1) + timedelta(days=rng.randrange(0, 365)) if has_due else None
        due_clause = f" Payment is due by {_human_date(due)}." if due else ""

        template = rng.choice(TEMPLATES)
        text = template.format(
            vendor=vendor,
            vendor_slug=vendor.lower().split()[0],
            number=number,
            po=po,
            account=account,
            total_text=total_text,
            due_clause=due_clause,
        )
        return {
            "text": text,
            "vendor": vendor,
            "invoice_number": number,
            "total": total,
            "due_date": due.isoformat() if due else None,
        }

    def prompt(self, case: dict[str, Any]) -> str:
        return INSTRUCTION + case["text"]

    def checks(self, output: str, case: dict[str, Any]) -> dict[str, bool]:
        try:
            cleaned = output.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.strip("`").removeprefix("json").strip()
            parsed = json.loads(cleaned)
            valid = isinstance(parsed, dict)
        except (json.JSONDecodeError, ValueError):
            parsed, valid = {}, False

        def field(key: str) -> Any:
            return parsed.get(key) if valid else None

        total_ok = False
        if isinstance(field("total"), int | float):
            total_ok = abs(float(field("total")) - case["total"]) < 0.005

        return {
            "valid_json": valid,
            "vendor_correct": field("vendor") == case["vendor"],
            "invoice_number_correct": field("invoice_number") == case["invoice_number"],
            "total_correct": total_ok,
            "due_date_correct": field("due_date") == case["due_date"],
        }
