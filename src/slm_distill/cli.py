"""slm-distill command line.

    slm-distill gen-data        generate the gated teacher dataset (needs ANTHROPIC_API_KEY)
    slm-distill train           LoRA fine-tune the base model (needs [train] extra)
    slm-distill eval            base vs tuned vs teacher on the held-out test split
    slm-distill infer           run the tuned model on a fresh perturbed report
"""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
console = Console()

DATA_DIR = Path("data")
OUT_DIR = Path("out")


@app.command(name="gen-data")
def gen_data(
    n_train: int = typer.Option(300),
    n_val: int = typer.Option(40),
    n_test: int = typer.Option(60),
    out_dir: Path = typer.Option(DATA_DIR),
) -> None:
    """Generate the teacher dataset, every example gated by the faithfulness checker."""
    from .dataset import generate_dataset

    counts = generate_dataset(out_dir, n_train=n_train, n_val=n_val, n_test=n_test)
    console.print(f"[green]wrote {out_dir}/[train|val|test].jsonl[/green] {counts}")


@app.command()
def train(
    data_dir: Path = typer.Option(DATA_DIR),
    out_dir: Path = typer.Option(OUT_DIR),
    epochs: float = typer.Option(3.0),
    lr: float = typer.Option(1e-4),
    max_steps: int = typer.Option(-1, help="Cap steps (smoke tests)."),
) -> None:
    """LoRA fine-tune the base model on the gated dataset."""
    from .dataset import load_split
    from .train import train_lora

    metrics = train_lora(
        load_split(data_dir / "train.jsonl"),
        load_split(data_dir / "val.jsonl"),
        out_dir,
        epochs=epochs,
        lr=lr,
        max_steps=max_steps,
    )
    console.print(f"[green]adapter saved to {out_dir}/adapter[/green] {metrics}")


@app.command(name="eval")
def eval_cmd(
    data_dir: Path = typer.Option(DATA_DIR),
    adapter: Path | None = typer.Option(OUT_DIR / "adapter"),
    limit: int | None = typer.Option(None, help="Evaluate only the first N test rows."),
    out: Path | None = typer.Option(None, help="Also write results JSON here."),
) -> None:
    """Score base vs tuned vs teacher with the deterministic faithfulness checks."""
    from .dataset import load_split
    from .evaluate import TEACHER_COST_PER_1K, evaluate_systems

    adapter_dir = adapter if adapter and adapter.exists() else None
    results = evaluate_systems(load_split(data_dir / "test.jsonl"), adapter_dir, limit=limit)

    table = Table(title="numeric faithfulness on held-out test reports", header_style="bold")
    table.add_column("check")
    for system in results:
        table.add_column(system, justify="right")
    checks = [
        "states_total",
        "states_recoverable",
        "states_pct_or_annual",
        "names_top_opportunity",
        "no_hallucinated_dollars",
        "overall",
        "perfect_rate",
    ]
    for check in checks:
        table.add_row(check, *(f"{results[s].get(check, 0):.0%}" for s in results))
    console.print(table)
    console.print(
        f"[dim]cost for 1,000 summaries: teacher API ~${TEACHER_COST_PER_1K:.2f} · "
        f"local SLM $0 marginal[/dim]"
    )
    if out:
        out.write_text(json.dumps(results, indent=2))
        console.print(f"[green]wrote {out}[/green]")


@app.command()
def infer(
    seed: int = typer.Option(99991, help="Seed for a fresh perturbed report."),
    adapter: Path = typer.Option(OUT_DIR / "adapter"),
) -> None:
    """Generate a summary for a brand-new report with the tuned model."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .evaluate import _generate
    from .faithfulness import evaluate_summary
    from .prompts import student_prompt
    from .reports import perturbed_report
    from .train import DEFAULT_BASE_MODEL, pick_device

    report = perturbed_report(seed)
    prompt = student_prompt(report)
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(DEFAULT_BASE_MODEL)
    model = PeftModel.from_pretrained(model, str(adapter)).to(device)
    model.eval()
    [summary], _ = _generate(model, tokenizer, [prompt], device)
    console.print(f"[bold]report seed {seed}[/bold]\n")
    console.print(summary)
    result = evaluate_summary(summary, report)
    console.print(f"\n[dim]faithfulness: {result.score:.0%} ({result})[/dim]")


if __name__ == "__main__":
    app()
