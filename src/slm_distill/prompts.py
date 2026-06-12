"""Prompt construction: report dict -> the SLM's input, and the teacher prompt.

The student sees a compact facts digest (same information the production
summarizer feeds Claude) and must write the 2-3 sentence executive summary.
Keeping the digest format stable is deliberate: the task is narration with
perfect numeric fidelity, not information retrieval.
"""

from __future__ import annotations

from typing import Any

money = "${:,.0f}".format


def facts_digest(report: dict[str, Any]) -> str:
    """The model-facing fact sheet for one report."""
    lines = [
        f"Billing period: {report['billing_period'][:7]}",
        f"Total spend: {money(report['total_cost'])}/month",
        (
            "Total estimated recoverable: "
            f"{money(report['total_estimated_monthly_savings'])}/month "
            f"({report['savings_pct_of_spend'] * 100:.0f}% of spend, "
            f"{money(report['total_annual_savings'])}/year)"
        ),
        "Opportunities (highest dollar impact first):",
    ]
    for f in report["findings"]:
        if f["estimated_monthly_savings"] > 0:
            lines.append(
                f"- {f['title']}: save {money(f['estimated_monthly_savings'])}/mo "
                f"(confidence {f['confidence'] * 100:.0f}%)"
            )
        else:
            lines.append(f"- {f['title']}: {money(f['monthly_cost'])}/mo affected (governance)")
    return "\n".join(lines)


INSTRUCTION = (
    "You are a FinOps analyst. Using only the facts below, write a 2-3 sentence "
    "executive summary of this AWS cost report. Lead with total spend and total "
    "recoverable dollars. Name the two biggest opportunities. Do not give advice. "
    "Be direct and specific, no filler, no markdown.\n\n"
)


def student_prompt(report: dict[str, Any]) -> str:
    return INSTRUCTION + facts_digest(report)


# The teacher gets the identical prompt: the student is trained to imitate the
# teacher on exactly the input it will see at inference time.
teacher_prompt = student_prompt
