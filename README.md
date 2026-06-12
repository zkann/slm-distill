# slm-distill

A small framework for distilling a frontier model's narrow skill into a tiny
local model, with deterministic evals instead of vibes.

You define a **task** as three functions; the framework handles the rest:

```python
class MyTask(Task):
    name = "my-task"

    def case(self, seed):           # generate a ground-truth payload
        ...
    def prompt(self, case):        # build the model input
        ...
    def checks(self, output, case):  # named deterministic booleans
        ...

TASK = MyTask()
```

```
case(seed) ──▶ prompt ──▶ Claude Haiku (teacher) ──▶ checks gate ──▶ JSONL splits
                                                                        │
                                                          LoRA SFT (Qwen2.5-0.5B, local)
                                                                        │
                                              eval: base vs tuned vs teacher, same checks
```

The checks are load-bearing twice. They **gate the training data** (an example
enters the dataset only if every check passes on the teacher's output) and
they **are the eval** (all systems are scored on the same checks). If a task's
quality can't be checked deterministically, this framework is the wrong tool
for it, and that constraint is a feature: tasks with verifiable ground truth
are exactly where a 0.5B model can be trusted.

## Results, two built-in tasks

**finops-summary** , narrate an AWS cost report (the task
[cost-engine](https://github.com/zkann/cost-engine) sends to Claude in
production); cases are diverse perturbed synthetic accounts whose correct
numbers are known:

| check | teacher (gated) | base Qwen2.5-0.5B | tuned (LoRA) |
|---|---:|---:|---:|
| states_total | 100% | 100% | 100% |
| states_recoverable | 100% | 75% | **100%** |
| states_pct_or_annual | 100% | 98% | **100%** |
| names_top_opportunity | 100% | 100% | 100% |
| no_hallucinated_dollars | 100% | 88% | **100%** |
| **perfect outputs** | 100% | 67% | **100%** |

**invoice-extract** , messy invoice text to strict JSON, with planted traps
(PO/account-number distractors, human-format dates that must become ISO, due
dates that are sometimes absent and must come back as null):

| check | teacher (gated) | base Qwen2.5-0.5B | tuned (LoRA) |
|---|---:|---:|---:|
| valid_json | 100% | 100% | 100% |
| vendor_correct | 100% | 100% | 100% |
| invoice_number_correct | 100% | 100% | 100% |
| total_correct | 100% | 90% | **100%** |
| due_date_correct | 100% | 90% | **100%** |
| **perfect outputs** | 100% | 80% | **100%** |

Raw numbers for both tasks are committed at `data/<task>/eval_results.json`.

Training is ~6-8 minutes per task on an Apple M4 Pro (MPS). A tuned model
costs $0 marginal per call vs ~$0.86 per 1,000 calls through the teacher API.

## Run it

```bash
uv venv && uv pip install -e ".[dev]"
uv run pytest                          # framework + task logic, no GPU or keys

uv run slm-distill tasks               # list built-in tasks

# 1. gated teacher dataset (needs ANTHROPIC_API_KEY; ~$0.30-0.50 per task)
uv run slm-distill gen-data --task finops-summary

# 2. fine-tune locally (needs the [train] extra)
uv pip install -e ".[train]"
uv run slm-distill train --task finops-summary

# 3. the headline table
uv run slm-distill eval --task finops-summary

# 4. try it on a brand-new case
uv run slm-distill infer --task finops-summary --seed 4242
```

Generated datasets for both built-in tasks are committed under `data/`, so
steps 2-3 run without an API key.

## Adding your own task

Write a Python file exposing a module-level `TASK` and point every command at
it: `slm-distill gen-data --task path/to/my_task.py`. The contract:

- `case(seed)` must be **deterministic given the seed** and should produce
  genuinely diverse cases (the finops task perturbs costs, drops services, and
  blanks columns specifically so the model can't memorize one shape).
- `checks(output, case)` should include a **hallucination-shaped check**, not
  just presence checks: the finops task fails any dollar amount that isn't in
  the source facts; the invoice task fails any field that doesn't equal ground
  truth. Catching invented content is what makes a small model deployable.
- Plant **distractors** in the input when the real-world version has them.

## Honest scope

Portfolio-grade. Small models, a few hundred examples per task, no
hyperparameter sweeps, no serving stack, and test cases are in-distribution
(same generator family as training), which is the honest claim a narrow
distillation makes. The demonstrated workflow is the point: synthetic data
with verifiable ground truth, teacher distillation behind a quality gate, LoRA
fine-tuning, and an eval that measures what actually matters per task.

## License

MIT. Built by [Zak Kann](https://zakkann.com). Part of
[OpsCenter](https://github.com/zkann), a suite of applied-AI, automation, and
cloud tools.
