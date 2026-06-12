"""Diverse FinOps reports for training data.

cost-engine's synthetic generator is deterministic by design: every seed
produces the same account *shape* (same services, similar totals). Great for
its tests, useless for training data, a model would memorize one report.

This module perturbs the generated CUR before analysis so every example is a
genuinely different account: per-service cost rescaling, dropped services,
missing tag/region/pricing columns (which changes which rules fire and which
data gaps appear), and varying billing months. The analysis itself is real
cost-engine output, which is the point: the ground-truth numbers for the
faithfulness eval come from the report, not from a label file.
"""

from __future__ import annotations

import random
from datetime import date
from typing import Any

import polars as pl
from cost_engine import schema as S
from cost_engine.analyze import analyze
from cost_engine.ingest import generate_synthetic_cur
from cost_engine.report import summarize


def perturbed_report(seed: int) -> dict[str, Any]:
    """One diverse report dict, fully determined by ``seed``."""
    rng = random.Random(seed)
    month = rng.randrange(1, 13)
    year = rng.choice([2025, 2026])
    df = generate_synthetic_cur(period=date(year, month, 1), seed=seed)

    # Rescale each (account, usage_type) group by a lognormal-ish factor so
    # totals, rankings, severities, and rule outcomes all vary. Sorted before
    # the RNG draws: polars unique() has no order guarantee, and unordered
    # draws would make the "deterministic given seed" promise false.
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
