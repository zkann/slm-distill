"""Evaluate base vs fine-tuned vs teacher on the held-out test split.

The teacher column needs no new API calls: the test JSONL's responses *are*
gated teacher outputs, so its faithfulness is 100% by construction; it's shown
as the ceiling. Base and tuned generate fresh summaries locally (greedy).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .faithfulness import aggregate, evaluate_summary
from .train import DEFAULT_BASE_MODEL, pick_device

# Cost framing: what 1,000 summaries cost via the teacher API vs locally.
# Haiku 4.5 pricing; measured ~310 input + ~110 output tokens per summary.
TEACHER_COST_PER_1K = (310 * 1.00 + 110 * 5.00) / 1_000_000 * 1000


def _generate(
    model: Any, tokenizer: Any, prompts: list[str], device: str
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
                max_new_tokens=220,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        outputs.append(
            tokenizer.decode(generated[0][input_ids.shape[1] :], skip_special_tokens=True).strip()
        )
    return outputs, time.time() - started


def evaluate_systems(
    test_rows: list[dict[str, Any]],
    adapter_dir: Path | None,
    base_model: str = DEFAULT_BASE_MODEL,
    limit: int | None = None,
) -> dict[str, dict[str, float]]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = test_rows[:limit] if limit else test_rows
    prompts = [row["prompt"] for row in rows]
    reports = [row["report"] for row in rows]
    device = pick_device()

    results: dict[str, dict[str, float]] = {}

    # Teacher ceiling: the gated responses already in the test split.
    teacher_scores = [
        evaluate_summary(r["response"], rep) for r, rep in zip(rows, reports, strict=True)
    ]
    results["teacher (haiku, gated)"] = aggregate(teacher_scores)

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    base = AutoModelForCausalLM.from_pretrained(base_model).to(device)
    base.eval()
    base_out, base_secs = _generate(base, tokenizer, prompts, device)
    results[f"base ({base_model.split('/')[-1]})"] = aggregate(
        [evaluate_summary(o, rep) for o, rep in zip(base_out, reports, strict=True)]
    )
    results[f"base ({base_model.split('/')[-1]})"]["secs_per_summary"] = base_secs / len(rows)

    if adapter_dir is not None:
        from peft import PeftModel

        tuned = AutoModelForCausalLM.from_pretrained(base_model)
        tuned = PeftModel.from_pretrained(tuned, str(adapter_dir)).to(device)
        tuned.eval()
        tuned_out, tuned_secs = _generate(tuned, tokenizer, prompts, device)
        results["tuned (base + LoRA)"] = aggregate(
            [evaluate_summary(o, rep) for o, rep in zip(tuned_out, reports, strict=True)]
        )
        results["tuned (base + LoRA)"]["secs_per_summary"] = tuned_secs / len(rows)

    return results
