"""Teacher dataset generation: diverse reports -> Claude Haiku -> gated JSONL.

Every candidate example is scored by the deterministic faithfulness checker
before it enters the dataset; anything imperfect is dropped. The student only
ever imitates verified-faithful narration, which is what makes a 0.5B model
trustworthy on this task at all.

Output format (one JSON object per line):
    {"prompt": ..., "response": ..., "report": {...}}  # report = ground truth
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .faithfulness import evaluate_summary
from .prompts import teacher_prompt
from .reports import perturbed_report

TEACHER_MODEL = "claude-haiku-4-5-20251001"
MAX_TOKENS = 300


def _teacher_summary(client: Any, prompt: str) -> str:
    response = client.messages.create(
        model=os.environ.get("SLM_DISTILL_TEACHER_MODEL", TEACHER_MODEL),
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in response.content if b.type == "text").strip()


def generate_example(client: Any, seed: int) -> dict[str, Any] | None:
    """One gated example, or None if the teacher output fails faithfulness."""
    report = perturbed_report(seed)
    if report["total_cost"] <= 0 or not report["findings"]:
        return None
    prompt = teacher_prompt(report)
    summary = _teacher_summary(client, prompt)
    if not evaluate_summary(summary, report).perfect:
        return None
    return {"prompt": prompt, "response": summary, "report": report}


def generate_dataset(
    out_dir: Path,
    n_train: int = 300,
    n_val: int = 40,
    n_test: int = 60,
    start_seed: int = 1000,
    workers: int = 6,
) -> dict[str, int]:
    """Generate gated splits. Seeds are consumed in order; rejects are skipped,
    so splits stay disjoint by construction. Returns counts per split."""
    import anthropic

    client = anthropic.Anthropic()
    target = n_train + n_val + n_test
    examples: list[dict[str, Any]] = []
    seed = start_seed
    rejected = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        while len(examples) < target:
            batch = list(range(seed, seed + workers * 4))
            seed += len(batch)
            for result in pool.map(lambda s: generate_example(client, s), batch):
                if result is None:
                    rejected += 1
                elif len(examples) < target:
                    examples.append(result)

    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": examples[:n_train],
        "val": examples[n_train : n_train + n_val],
        "test": examples[n_train + n_val : target],
    }
    for name, rows in splits.items():
        with open(out_dir / f"{name}.jsonl", "w") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")

    counts = {name: len(rows) for name, rows in splits.items()}
    counts["rejected_by_gate"] = rejected
    return counts


def load_split(path: Path) -> list[dict[str, Any]]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]
