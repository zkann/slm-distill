"""Deterministic numeric-faithfulness evaluation.

The report's correct numbers are known (they come from cost-engine), so the
core quality question, "does the summary state the right figures?", needs no
LLM judge. Five checks per summary:

1. states_total        — the total monthly spend appears
2. states_recoverable  — the recoverable monthly figure appears
3. states_pct_or_annual— the savings share (%) or the annualized figure appears
4. names_top_opportunity — a distinctive keyword of the #1 opportunity appears
5. no_hallucinated_dollars — every dollar amount in the summary is one that
   actually appears in the facts digest (catches invented numbers, the failure
   mode that makes small models unusable for finance text)

The same checker gates the training data: teacher outputs that fail any check
are dropped, so the student never learns from an unfaithful example.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .prompts import facts_digest, money

# Distinctive, hard-to-confuse token per rule for check 4.
RULE_KEYWORDS: dict[str, list[str]] = {
    "ebs-gp2-to-gp3": ["gp3", "gp2"],
    "idle-elastic-ip": ["elastic ip", "idle"],
    "savings-plan-coverage": ["savings plan"],
    "rds-reserved-coverage": ["rds", "reserved"],
    "nat-and-data-transfer": ["nat", "data transfer", "data-transfer"],
    "ebs-snapshot-retention": ["snapshot"],
    "untagged-spend": ["untagged", "tag"],
}

_DOLLAR = re.compile(r"\$\s?([0-9][0-9,]*)(?:\.[0-9]+)?")


@dataclass
class FaithfulnessResult:
    states_total: bool
    states_recoverable: bool
    states_pct_or_annual: bool
    names_top_opportunity: bool
    no_hallucinated_dollars: bool

    @property
    def score(self) -> float:
        checks = [
            self.states_total,
            self.states_recoverable,
            self.states_pct_or_annual,
            self.names_top_opportunity,
            self.no_hallucinated_dollars,
        ]
        return sum(checks) / len(checks)

    @property
    def perfect(self) -> bool:
        return self.score == 1.0


def _amounts_in(text: str) -> set[str]:
    """Normalized dollar amounts (digits only) found in text."""
    return {m.group(1).replace(",", "") for m in _DOLLAR.finditer(text)}


def evaluate_summary(summary: str, report: dict[str, Any]) -> FaithfulnessResult:
    lower = summary.lower()
    total = money(report["total_cost"])
    recoverable = money(report["total_estimated_monthly_savings"])
    annual = money(report["total_annual_savings"])
    pct = f"{report['savings_pct_of_spend'] * 100:.0f}%"

    paying = [f for f in report["findings"] if f["estimated_monthly_savings"] > 0]
    top = paying[0] if paying else (report["findings"][0] if report["findings"] else None)
    if top is None:
        names_top = True  # nothing to name
    else:
        keywords = RULE_KEYWORDS.get(top["rule_id"], [top["title"].lower()[:12]])
        names_top = any(k in lower for k in keywords)

    # Hallucination check: every $ amount in the summary must exist in the
    # facts digest the model was shown.
    allowed = _amounts_in(facts_digest(report))
    found = _amounts_in(summary)

    return FaithfulnessResult(
        states_total=total in summary,
        states_recoverable=recoverable in summary,
        states_pct_or_annual=(pct in summary) or (annual in summary),
        names_top_opportunity=names_top,
        no_hallucinated_dollars=found.issubset(allowed),
    )


def aggregate(results: list[FaithfulnessResult]) -> dict[str, float]:
    """Mean per check + overall, for the eval table."""
    if not results:
        return {}
    n = len(results)
    return {
        "states_total": sum(r.states_total for r in results) / n,
        "states_recoverable": sum(r.states_recoverable for r in results) / n,
        "states_pct_or_annual": sum(r.states_pct_or_annual for r in results) / n,
        "names_top_opportunity": sum(r.names_top_opportunity for r in results) / n,
        "no_hallucinated_dollars": sum(r.no_hallucinated_dollars for r in results) / n,
        "overall": sum(r.score for r in results) / n,
        "perfect_rate": sum(r.perfect for r in results) / n,
    }
