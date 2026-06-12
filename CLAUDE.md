# slm-distill

Tool 3 of OpsCenter (see `../CLAUDE.md`). Distills the FinOps report-narration
task from Claude Haiku into Qwen2.5-0.5B-Instruct via LoRA, with deterministic
numeric-faithfulness evals as the headline. Public, single repo, MIT.

It exists to make fine-tuning + HuggingFace claimable with a public artifact
(the fact sheet previously listed both as confirmed-NOT). Honest scope:
portfolio-grade, one narrow task, no sweeps, no serving stack.

## Layout

- `reports.py`: perturbs cost-engine's synthetic CUR (rescale/drop/null columns,
  sorted before RNG draws, polars unique() is unordered) so every example is a
  different account; ground truth comes from real analysis output
- `prompts.py`: facts digest + instruction; teacher and student get identical input
- `faithfulness.py`: the 5 deterministic checks incl. no_hallucinated_dollars;
  gates training data AND scores the eval
- `dataset.py`: Haiku teacher -> gate -> train/val/test JSONL (committed in data/)
- `train.py`: plain transformers Trainer + peft LoRA, prompt-masked labels,
  MPS/CUDA/CPU; no TRL on purpose (API churn, auditability)
- `evaluate.py` / `cli.py`: gen-data / train / eval / infer

## Conventions

- Heavy deps live in the `[train]` extra; core tests run torch-free (CI runs
  only the light stack + lint + gitleaks).
- cost-engine resolves from the sibling checkout locally (`[tool.uv.sources]`)
  and from the public GitHub repo in CI (`--no-sources`).
- The faithfulness gate is load-bearing: never train on an ungated example.
- Committed dataset in `data/` keeps train/eval runnable without an API key;
  `out/` (adapters, checkpoints) is gitignored.
