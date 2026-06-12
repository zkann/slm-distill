# slm-distill

Distill a frontier model's narrow skill into a 0.5B local model, and prove the
result with deterministic evals instead of vibes.

The case study: executive-summary narration for FinOps cost reports (the task
[cost-engine](https://github.com/zkann/cost-engine) sends to Claude in
production). The pipeline generates diverse synthetic reports, has Claude Haiku
write gated reference summaries, LoRA-fine-tunes Qwen2.5-0.5B-Instruct to
imitate them, and then measures whether each model states the *correct
numbers*, which is checkable without any LLM judge, because the report's
ground truth is known.

```
cost-engine (perturbed synthetic reports)
      │ facts digest
      ▼
Claude Haiku (teacher) ──▶ faithfulness gate ──▶ train/val/test JSONL
                                                      │
                                                      ▼
                                       LoRA SFT (Qwen2.5-0.5B, local MPS/CUDA)
                                                      │
                                                      ▼
                          eval: base vs tuned vs teacher, 5 deterministic checks
```

## The eval (the point of the repo)

Every summary is scored on five checks against the report it describes:

| Check | Catches |
|---|---|
| states_total | omitted or wrong total spend |
| states_recoverable | omitted or wrong savings figure |
| states_pct_or_annual | missing the share-of-spend framing |
| names_top_opportunity | summarizing without saying what to fix first |
| no_hallucinated_dollars | **any dollar amount not present in the source facts** |

The last one is the metric that matters for finance text: a model that invents
numbers is worse than no model. The same checker **gates the training data**,
so the student never learns from an unfaithful teacher output.

## Results (60 held-out reports, all checks deterministic)

| check | teacher (Haiku, gated) | base Qwen2.5-0.5B | tuned (base + LoRA) |
|---|---:|---:|---:|
| states_total | 100% | 100% | 100% |
| states_recoverable | 100% | 75% | **100%** |
| states_pct_or_annual | 100% | 98% | **100%** |
| names_top_opportunity | 100% | 100% | 100% |
| no_hallucinated_dollars | 100% | 88% | **100%** |
| **perfect summaries** | 100% | 67% | **100%** |

The base model invents dollar amounts in 12% of summaries and drops the
recoverable figure in 25%; after a ~8 minute LoRA run on an M4 Pro (300
examples, 3 epochs), the tuned model is numerically perfect on every held-out
report and costs $0 marginal vs ~$0.86 per 1,000 summaries through the API.
Raw numbers in [`data/eval_results.json`](data/eval_results.json). Caveat:
test reports are in-distribution (same perturbation family as training);
that's the honest claim a narrow distillation makes.

## Run it

```bash
uv venv && uv pip install -e ".[dev]"
uv run pytest                      # core logic, no GPU or keys needed

# 1. generate the gated teacher dataset (needs ANTHROPIC_API_KEY; ~$0.50)
uv run slm-distill gen-data

# 2. fine-tune locally (needs the [train] extra; ~10 min on Apple Silicon)
uv pip install -e ".[train]"
uv run slm-distill train

# 3. the headline table: base vs tuned vs teacher on held-out reports
uv run slm-distill eval

# 4. try it on a brand-new report
uv run slm-distill infer --seed 4242
```

A generated dataset is committed under `data/`, so steps 2-3 run without an
API key.

## Why the data isn't trivial

cost-engine's synthetic account is deterministic, so raw reports would all look
alike and the model would memorize one shape. `reports.py` perturbs each
account before analysis: per-service cost rescaling, dropped services, missing
tag/region/pricing columns (which changes which savings rules fire), and
varying billing periods. Every example is a different account with different
findings, and the eval's ground truth still comes straight from the analysis.

## Honest scope

Portfolio-grade, deliberately narrow. One task, one small model, a few hundred
training examples, no hyperparameter sweeps, no serving stack. The claim being
demonstrated is the workflow: synthetic data with verifiable ground truth,
teacher distillation behind a quality gate, LoRA fine-tuning, and an eval that
measures the thing that actually matters for the task.

## License

MIT. Built by [Zak Kann](https://zakkann.com). Part of
[OpsCenter](https://github.com/zkann), a suite of applied-AI, automation, and
cloud tools.
