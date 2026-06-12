# slm-distill

Tool 3 of OpsCenter (see `../CLAUDE.md`). A small framework for distilling a
frontier model's narrow skill into a tiny local model (LoRA on
Qwen2.5-0.5B-Instruct), proven with deterministic evals. Public, MIT.

It exists to make fine-tuning + HuggingFace claimable with a public artifact.
Honest scope: portfolio-grade, no sweeps, no serving, in-distribution tests.

## Architecture

A task = three functions (`task.py` defines the ABC):
- `case(seed)` -> ground-truth payload, deterministic given seed, diverse
- `prompt(case)` -> model input (teacher and student see the same prompt)
- `checks(output, case)` -> named deterministic booleans

The checks gate the training data AND score the eval; `passes_gate` = all
true. Everything else is framework: `dataset.py` (teacher -> gate -> JSONL),
`train.py` (plain transformers Trainer + peft, prompt-masked labels, no TRL
on purpose), `evaluate.py` (base vs tuned vs teacher), `cli.py` (--task on
every command; per-task dirs `data/<task>/`, `out/<task>/`).

Built-in tasks register in `tasks/__init__.py::REGISTRY`; user tasks load by
file path exposing module-level `TASK` (`load_task` in task.py).

- `tasks/finops_summary.py`: prose narration; perturbed cost-engine reports
  (sort before RNG draws — polars unique() is unordered); hallucinated-dollar
  check is the signature metric
- `tasks/invoice_extract.py`: strict-JSON extraction; planted PO/account
  distractors, human->ISO dates, sometimes-null due_date

## Conventions

- Heavy deps in `[train]` extra; core tests run torch-free; CI = light stack
  + lint + gitleaks (cost-engine from GitHub via --no-sources; uv run uses
  --no-project in CI).
- Never train on an ungated example. Committed datasets in `data/<task>/`
  keep train/eval runnable without keys; `out/` is gitignored.
- transformers 5.x: render chat template to text, then tokenize (apply_chat_
  template's tokenize=True return type changed).
