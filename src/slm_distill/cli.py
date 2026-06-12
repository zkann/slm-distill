"""slm-distill command line.

Every command takes --task: a built-in name (finops-summary, invoice-extract)
or a path to a Python file exposing a module-level TASK object.

    slm-distill tasks                       list built-in tasks
    slm-distill gen-data --task T           gated teacher dataset (needs ANTHROPIC_API_KEY)
    slm-distill train --task T              LoRA fine-tune (needs the [train] extra)
    slm-distill eval --task T               base vs tuned vs teacher, deterministic checks
    slm-distill infer --task T --seed N     run the tuned model on a fresh case

Data lands in data/<task>/, adapters in out/<task>/.
"""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .task import load_task

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
console = Console()

TASK_OPT = typer.Option(
    "finops-summary", "--task", "-t", help="Built-in name or path to a task file."
)


@app.command()
def tasks() -> None:
    """List the built-in tasks."""
    from .tasks import REGISTRY

    for name, factory in sorted(REGISTRY.items()):
        task = factory()
        doc = (task.__doc__ or "").strip().splitlines()[0]
        console.print(f"[bold]{name}[/bold]  {doc}")


@app.command(name="gen-data")
def gen_data(
    task_spec: str = TASK_OPT,
    n_train: int = typer.Option(300),
    n_val: int = typer.Option(40),
    n_test: int = typer.Option(60),
) -> None:
    """Generate the teacher dataset, every example gated by the task's checks."""
    from .dataset import generate_dataset

    task = load_task(task_spec)
    out_dir = Path("data") / task.name
    counts = generate_dataset(task, out_dir, n_train=n_train, n_val=n_val, n_test=n_test)
    console.print(f"[green]wrote {out_dir}/[train|val|test].jsonl[/green] {counts}")


@app.command()
def train(
    task_spec: str = TASK_OPT,
    epochs: float = typer.Option(3.0),
    lr: float = typer.Option(1e-4),
    max_steps: int = typer.Option(-1, help="Cap steps (smoke tests)."),
) -> None:
    """LoRA fine-tune the base model on the task's gated dataset."""
    from .dataset import load_split
    from .train import train_lora

    task = load_task(task_spec)
    data_dir = Path("data") / task.name
    out_dir = Path("out") / task.name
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
    task_spec: str = TASK_OPT,
    limit: int | None = typer.Option(None, help="Evaluate only the first N test rows."),
    out: Path | None = typer.Option(None, help="Also write results JSON here."),
) -> None:
    """Score base vs tuned vs teacher with the task's deterministic checks."""
    from .dataset import load_split
    from .evaluate import TEACHER_COST_PER_1K, evaluate_systems

    task = load_task(task_spec)
    data_dir = Path("data") / task.name
    adapter_dir = Path("out") / task.name / "adapter"
    results = evaluate_systems(
        task,
        load_split(data_dir / "test.jsonl"),
        adapter_dir if adapter_dir.exists() else None,
        limit=limit,
    )

    table = Table(
        title=f"deterministic checks on held-out test cases - {task.name}",
        header_style="bold",
    )
    table.add_column("check")
    for system in results:
        table.add_column(system, justify="right")
    first = next(iter(results.values()))
    for check in [k for k in first if k != "secs_per_call"]:
        table.add_row(check, *(f"{results[s].get(check, 0):.0%}" for s in results))
    console.print(table)
    console.print(
        f"[dim]cost for 1,000 calls: teacher API ~${TEACHER_COST_PER_1K:.2f} · "
        f"local SLM $0 marginal[/dim]"
    )
    if out:
        out.write_text(json.dumps(results, indent=2))
        console.print(f"[green]wrote {out}[/green]")


@app.command()
def infer(
    task_spec: str = TASK_OPT,
    seed: int = typer.Option(99991, help="Seed for a fresh case."),
) -> None:
    """Generate output for a brand-new case with the tuned model."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .evaluate import _generate
    from .train import DEFAULT_BASE_MODEL, pick_device

    task = load_task(task_spec)
    adapter = Path("out") / task.name / "adapter"
    case = task.case(seed)
    if case is None:
        console.print("[red]seed produced no case; try another[/red]")
        raise typer.Exit(1)
    prompt = task.prompt(case)
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(DEFAULT_BASE_MODEL)
    model = PeftModel.from_pretrained(model, str(adapter)).to(device)
    model.eval()
    [output], _ = _generate(model, tokenizer, [prompt], device, task.max_output_tokens)
    console.print(f"[bold]{task.name} · case seed {seed}[/bold]\n")
    console.print(output)
    checks = task.checks(output, case)
    score = sum(checks.values()) / len(checks)
    console.print(f"\n[dim]checks: {score:.0%} {checks}[/dim]")


if __name__ == "__main__":
    app()
