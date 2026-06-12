"""Reference task: narrate a FinOps cost report with perfect numeric fidelity.

This is the task cost-engine sends to Claude in production. Cases are diverse
perturbed synthetic accounts; the ground truth for every check comes from real
cost-engine analysis output, which is the whole trick: the data labels itself.
"""

from __future__ import annotations

import random
import re
from datetime import date
from typing import Any

import polars as pl
from cost_engine import schema as S
from cost_engine.analyze import analyze
from cost_engine.ingest import generate_synthetic_cur
from cost_engine.report import summarize

from ..task import Task

money = "${:,.0f}".format

# Distinctive, hard-to-confuse token per rule for the top-opportunity check.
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

INSTRUCTION = (
    "You are a FinOps analyst. Using only the facts below, write a 2-3 sentence "
    "executive summary of this AWS cost report. Lead with total spend and total "
    "recoverable dollars. Name the two biggest opportunities. Do not give advice. "
    "Be direct and specific, no filler, no markdown.\n\n"
)


def perturbed_report(seed: int) -> dict[str, Any]:
    """One diverse report dict, fully determined by ``seed``."""
    rng = random.Random(seed)
    month = rng.randrange(1, 13)
    year = rng.choice([2025, 2026])
    df = generate_synthetic_cur(period=date(year, month, 1), seed=seed)

    # Rescale each (account, usage_type) group so totals, rankings, severities,
    # and rule outcomes all vary. Sorted before the RNG draws: polars unique()
    # has no order guarantee, and unordered draws would break determinism.
    groups = (
        df.select([S.ACCOUNT_ID, S.USAGE_TYPE])
        .unique()
        .sort([S.ACCOUNT_ID, S.USAGE_TYPE])
        .iter_rows()
    )
    factors = {key: rng.lognormvariate(0.0, 0.9) for key in groups}
    df = df.with_columns(
        pl.struct([S.ACCOUNT_ID, S.USAGE_TYPE])
        .map_elements(
            lambda row: factors.get((row[S.ACCOUNT_ID], row[S.USAGE_TYPE]), 1.0),
            return_dtype=pl.Float64,
        )
        .alias("_factor")
    )
    df = df.with_columns(
        (pl.col(S.UNBLENDED_COST) * pl.col("_factor")).alias(S.UNBLENDED_COST),
        (pl.col(S.USAGE_AMOUNT) * pl.col("_factor")).alias(S.USAGE_AMOUNT),
    ).drop("_factor")

    # Drop a few usage types entirely (services come and go between accounts).
    drop = [ut for ut in sorted(df[S.USAGE_TYPE].unique().to_list()) if rng.random() < 0.25]
    if drop and len(drop) < df[S.USAGE_TYPE].n_unique():
        df = df.filter(~pl.col(S.USAGE_TYPE).is_in(drop))

    # Some accounts don't export tags / regions / pricing terms; this also
    # exercises the data_gaps path and the rules that depend on those columns.
    if rng.random() < 0.30:
        df = df.with_columns(pl.lit(None).cast(pl.Utf8).alias(S.TAG_TEAM))
    if rng.random() < 0.20:
        df = df.with_columns(pl.lit(None).cast(pl.Utf8).alias(S.REGION))
    if rng.random() < 0.15:
        df = df.with_columns(pl.lit(None).cast(pl.Utf8).alias(S.PRICING_TERM))

    report = summarize(analyze(df), use_llm=False)
    return report.model_dump(mode="json")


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


def _amounts_in(text: str) -> set[str]:
    """Normalized dollar amounts (digits only) found in text."""
    return {m.group(1).replace(",", "") for m in _DOLLAR.finditer(text)}


class FinopsSummaryTask(Task):
    """Narrate an AWS cost report; every figure must be exactly right."""

    name = "finops-summary"
    max_output_tokens = 300

    def case(self, seed: int) -> dict[str, Any] | None:
        report = perturbed_report(seed)
        if report["total_cost"] <= 0 or not report["findings"]:
            return None
        return report

    def prompt(self, case: dict[str, Any]) -> str:
        return INSTRUCTION + facts_digest(case)

    def checks(self, output: str, case: dict[str, Any]) -> dict[str, bool]:
        lower = output.lower()
        total = money(case["total_cost"])
        recoverable = money(case["total_estimated_monthly_savings"])
        annual = money(case["total_annual_savings"])
        pct = f"{case['savings_pct_of_spend'] * 100:.0f}%"

        paying = [f for f in case["findings"] if f["estimated_monthly_savings"] > 0]
        top = paying[0] if paying else (case["findings"][0] if case["findings"] else None)
        if top is None:
            names_top = True  # nothing to name
        else:
            keywords = RULE_KEYWORDS.get(top["rule_id"], [top["title"].lower()[:12]])
            names_top = any(k in lower for k in keywords)

        # Hallucination check: every $ amount in the summary must exist in the
        # facts digest the model was shown.
        allowed = _amounts_in(facts_digest(case))
        found = _amounts_in(output)

        return {
            "states_total": total in output,
            "states_recoverable": recoverable in output,
            "states_pct_or_annual": (pct in output) or (annual in output),
            "names_top_opportunity": names_top,
            "no_hallucinated_dollars": found.issubset(allowed),
        }
