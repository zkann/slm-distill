"""Evaluate base vs fine-tuned vs teacher on the held-out test split.

The teacher column needs no new API calls: the test JSONL's responses *are*
gated teacher outputs, so it scores 100% by construction; it's shown as the
ceiling. Base and tuned generate fresh outputs locally (greedy).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .task import Task, aggregate
from .train import DEFAULT_BASE_MODEL, pick_device

# Cost framing: roughly what 1,000 calls cost via the teacher API vs locally.
# Haiku 4.5 pricing at ~310 input + ~110 output tokens per call.
TEACHER_COST_PER_1K = (310 * 1.00 + 110 * 5.00) / 1_000_000 * 1000


def _generate(
    model: Any, tokenizer: Any, prompts: list[str], device: str, max_new_tokens: int
) -> tuple[list[str], float]:
    import torch

    outputs: list[str] = []
    started = time.time()
    for prompt in prompts:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
        )
        input_ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")[
            "input_ids"
        ].to(device)
        with torch.no_grad():
            generated = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        outputs.append(
            tokenizer.decode(generated[0][input_ids.shape[1] :], skip_special_tokens=True).strip()
        )
    return outputs, time.time() - started


def evaluate_systems(
    task: Task,
    test_rows: list[dict[str, Any]],
    adapter_dir: Path | None,
    base_model: str = DEFAULT_BASE_MODEL,
    limit: int | None = None,
) -> dict[str, dict[str, float]]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = test_rows[:limit] if limit else test_rows
    prompts = [row["prompt"] for row in rows]
    cases = [row["case"] for row in rows]
    device = pick_device()
    max_new = task.max_output_tokens

    results: dict[str, dict[str, float]] = {}

    # Teacher ceiling: the gated responses already in the test split.
    results["teacher (haiku, gated)"] = aggregate(
        [task.checks(r["response"], c) for r, c in zip(rows, cases, strict=True)]
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    base = AutoModelForCausalLM.from_pretrained(base_model).to(device)
    base.eval()
    base_out, base_secs = _generate(base, tokenizer, prompts, device, max_new)
    base_name = f"base ({base_model.split('/')[-1]})"
    results[base_name] = aggregate(
        [task.checks(o, c) for o, c in zip(base_out, cases, strict=True)]
    )
    results[base_name]["secs_per_call"] = base_secs / len(rows)

    if adapter_dir is not None:
        from peft import PeftModel

        tuned = AutoModelForCausalLM.from_pretrained(base_model)
        tuned = PeftModel.from_pretrained(tuned, str(adapter_dir)).to(device)
        tuned.eval()
        tuned_out, tuned_secs = _generate(tuned, tokenizer, prompts, device, max_new)
        results["tuned (base + LoRA)"] = aggregate(
            [task.checks(o, c) for o, c in zip(tuned_out, cases, strict=True)]
        )
        results["tuned (base + LoRA)"]["secs_per_call"] = tuned_secs / len(rows)

    return results
