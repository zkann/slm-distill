"""Core logic: report diversity, prompt construction, the faithfulness gate."""

from __future__ import annotations

from slm_distill.faithfulness import aggregate, evaluate_summary
from slm_distill.prompts import facts_digest, money, student_prompt
from slm_distill.reports import perturbed_report


def test_perturbed_reports_are_deterministic_and_diverse() -> None:
    a1, a2 = perturbed_report(7), perturbed_report(7)
    assert a1["total_cost"] == a2["total_cost"]  # same seed -> same report

    totals = {round(perturbed_report(s)["total_cost"]) for s in range(20, 30)}
    assert len(totals) >= 9  # different seeds -> genuinely different accounts


def test_perturbation_varies_which_rules_fire() -> None:
    top_rules = {
        perturbed_report(s)["findings"][0]["rule_id"]
        for s in range(40, 70)
        if perturbed_report(s)["findings"]
    }
    assert len(top_rules) >= 2  # the #1 opportunity isn't always the same rule


def test_facts_digest_contains_ground_truth() -> None:
    report = perturbed_report(3)
    digest = facts_digest(report)
    assert money(report["total_cost"]) in digest
    assert money(report["total_estimated_monthly_savings"]) in digest
    assert student_prompt(report).endswith(digest)


def _faithful_summary(report: dict) -> str:
    paying = [f for f in report["findings"] if f["estimated_monthly_savings"] > 0]
    top = paying[0]
    return (
        f"AWS spend was {money(report['total_cost'])}/month, with "
        f"{money(report['total_estimated_monthly_savings'])}/month "
        f"({report['savings_pct_of_spend'] * 100:.0f}%) recoverable. "
        f"The biggest opportunity is {top['title']} "
        f"({money(top['estimated_monthly_savings'])}/mo)."
    )


def test_faithful_summary_scores_perfect() -> None:
    report = perturbed_report(5)
    if not [f for f in report["findings"] if f["estimated_monthly_savings"] > 0]:
        report = perturbed_report(6)
    result = evaluate_summary(_faithful_summary(report), report)
    assert result.perfect, result


def test_wrong_total_fails() -> None:
    report = perturbed_report(5)
    summary = _faithful_summary(report).replace(money(report["total_cost"]), "$999,999")
    result = evaluate_summary(summary, report)
    assert not result.states_total
    assert not result.no_hallucinated_dollars  # $999,999 isn't in the facts


def test_hallucinated_dollar_fails_even_when_required_figures_present() -> None:
    report = perturbed_report(5)
    summary = _faithful_summary(report) + " We also project $123,456 in growth."
    result = evaluate_summary(summary, report)
    assert result.states_total
    assert not result.no_hallucinated_dollars


def test_missing_top_opportunity_fails() -> None:
    report = perturbed_report(5)
    summary = (
        f"AWS spend was {money(report['total_cost'])}/month, with "
        f"{money(report['total_estimated_monthly_savings'])}/month "
        f"({report['savings_pct_of_spend'] * 100:.0f}%) recoverable."
    )
    result = evaluate_summary(summary, report)
    assert not result.names_top_opportunity


def test_aggregate_means() -> None:
    report = perturbed_report(5)
    good = evaluate_summary(_faithful_summary(report), report)
    bad = evaluate_summary("Costs look fine.", report)
    agg = aggregate([good, bad])
    assert agg["perfect_rate"] == 0.5
    assert 0 < agg["overall"] < 1
