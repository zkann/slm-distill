"""Teacher dataset generation, task-generic: cases -> teacher -> gate -> JSONL.

Every candidate example is scored by the task's deterministic checks before it
enters the dataset; anything imperfect is dropped. The student only imitates
verified-correct teacher output, which is what makes a small model trustworthy
on a narrow task at all.

Output format (one JSON object per line):
    {"prompt": ..., "response": ..., "case": {...}}   # case = ground truth
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .task import Task, passes_gate

TEACHER_MODEL = "claude-haiku-4-5-20251001"


def _teacher_response(client: Any, prompt: str, max_tokens: int) -> str:
    response = client.messages.create(
        model=os.environ.get("SLM_DISTILL_TEACHER_MODEL", TEACHER_MODEL),
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in response.content if b.type == "text").strip()


def generate_example(client: Any, task: Task, seed: int) -> dict[str, Any] | None:
    """One gated example, or None if the case is skipped or the teacher fails."""
    case = task.case(seed)
    if case is None:
        return None
    prompt = task.prompt(case)
    response = _teacher_response(client, prompt, task.max_output_tokens)
    if not passes_gate(task.checks(response, case)):
        return None
    return {"prompt": prompt, "response": response, "case": case}


def generate_dataset(
    task: Task,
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
            for result in pool.map(lambda s: generate_example(client, task, s), batch):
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
