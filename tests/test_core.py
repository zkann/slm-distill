"""Framework + built-in tasks: registry, gating, aggregation, task logic."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from slm_distill.task import aggregate, load_task, passes_gate
from slm_distill.tasks.finops_summary import FinopsSummaryTask, facts_digest, money
from slm_distill.tasks.invoice_extract import InvoiceExtractTask

# ---- framework --------------------------------------------------------------


def test_registry_resolves_builtins() -> None:
    assert isinstance(load_task("finops-summary"), FinopsSummaryTask)
    assert isinstance(load_task("invoice-extract"), InvoiceExtractTask)
    with pytest.raises(ValueError, match="unknown task"):
        load_task("nope")


def test_load_task_from_file(tmp_path: Path) -> None:
    task_file = tmp_path / "shout.py"
    task_file.write_text(
        "from slm_distill.task import Task\n"
        "class Shout(Task):\n"
        "    name = 'shout'\n"
        "    def case(self, seed):\n"
        "        return {'word': f'w{seed}'}\n"
        "    def prompt(self, case):\n"
        "        return f\"Shout: {case['word']}\"\n"
        "    def checks(self, output, case):\n"
        "        return {'upper': output == case['word'].upper()}\n"
        "TASK = Shout()\n"
    )
    task = load_task(str(task_file))
    assert task.name == "shout"
    assert task.checks("W5", {"word": "w5"}) == {"upper": True}


def test_aggregate_and_gate() -> None:
    good = {"a": True, "b": True}
    bad = {"a": True, "b": False}
    assert passes_gate(good) and not passes_gate(bad)
    agg = aggregate([good, bad])
    assert agg == {"a": 1.0, "b": 0.5, "overall": 0.75, "perfect_rate": 0.5}


# ---- finops-summary task -----------------------------------------------------

finops = FinopsSummaryTask()


def test_finops_cases_deterministic_and_diverse() -> None:
    assert finops.case(7)["total_cost"] == finops.case(7)["total_cost"]
    totals = {round(finops.case(s)["total_cost"]) for s in range(20, 30)}
    assert len(totals) >= 9


def _faithful_summary(case: dict) -> str:
    top = [f for f in case["findings"] if f["estimated_monthly_savings"] > 0][0]
    return (
        f"AWS spend was {money(case['total_cost'])}/month, with "
        f"{money(case['total_estimated_monthly_savings'])}/month "
        f"({case['savings_pct_of_spend'] * 100:.0f}%) recoverable. "
        f"The biggest opportunity is {top['title']} "
        f"({money(top['estimated_monthly_savings'])}/mo)."
    )


def test_finops_faithful_passes_and_wrong_total_fails() -> None:
    case = finops.case(5)
    assert passes_gate(finops.checks(_faithful_summary(case), case))

    wrong = _faithful_summary(case).replace(money(case["total_cost"]), "$999,999")
    checks = finops.checks(wrong, case)
    assert not checks["states_total"]
    assert not checks["no_hallucinated_dollars"]


def test_finops_hallucinated_dollar_fails() -> None:
    case = finops.case(5)
    summary = _faithful_summary(case) + " We also project $123,456 in growth."
    checks = finops.checks(summary, case)
    assert checks["states_total"]
    assert not checks["no_hallucinated_dollars"]


def test_finops_prompt_contains_ground_truth() -> None:
    case = finops.case(3)
    assert money(case["total_cost"]) in facts_digest(case)
    assert finops.prompt(case).endswith(facts_digest(case))


# ---- invoice-extract task ----------------------------------------------------

invoice = InvoiceExtractTask()


def test_invoice_cases_deterministic_with_traps() -> None:
    a, b = invoice.case(11), invoice.case(11)
    assert a == b
    assert "PO-" in a["text"] and a["invoice_number"].startswith("INV-")
    # Some cases must omit the due date (null handling is part of the task).
    dues = [invoice.case(s)["due_date"] for s in range(100, 140)]
    assert any(d is None for d in dues) and any(d is not None for d in dues)


def test_invoice_correct_json_passes() -> None:
    case = invoice.case(11)
    output = json.dumps(
        {
            "vendor": case["vendor"],
            "invoice_number": case["invoice_number"],
            "total": case["total"],
            "due_date": case["due_date"],
        }
    )
    assert passes_gate(invoice.checks(output, case))


def test_invoice_distractor_number_fails() -> None:
    case = invoice.case(11)
    po = case["text"].split("PO-")[1][:5]
    output = json.dumps(
        {
            "vendor": case["vendor"],
            "invoice_number": f"PO-{po}",  # grabbed the distractor
            "total": case["total"],
            "due_date": case["due_date"],
        }
    )
    checks = invoice.checks(output, case)
    assert not checks["invoice_number_correct"]
    assert checks["vendor_correct"]


def test_invoice_invalid_json_fails_all_fields() -> None:
    case = invoice.case(11)
    checks = invoice.checks("The vendor is " + case["vendor"], case)
    assert not checks["valid_json"]
    assert not checks["vendor_correct"]


def test_invoice_fenced_json_is_tolerated() -> None:
    case = invoice.case(11)
    payload = json.dumps(
        {
            "vendor": case["vendor"],
            "invoice_number": case["invoice_number"],
            "total": case["total"],
            "due_date": case["due_date"],
        }
    )
    assert passes_gate(invoice.checks(f"```json\n{payload}\n```", case))
