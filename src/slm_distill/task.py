"""The Task abstraction: what you write to distill a new skill.

A task is three functions. Everything else, teacher generation, the quality
gate, splits, LoRA training, and the eval, is the framework:

    case(seed)            -> a ground-truth payload (dict), or None to skip
    prompt(case)          -> the model input string
    checks(output, case)  -> named deterministic booleans

The checks are load-bearing twice: they GATE the training data (an example
enters the dataset only if every check passes on the teacher's output) and
they ARE the eval (base vs tuned vs teacher are scored on the same checks).
If you can't write deterministic checks for a task, this framework is the
wrong tool for it.

Built-in tasks register in ``slm_distill.tasks.REGISTRY``; your own task is a
Python file exposing a module-level ``TASK`` object, loaded with
``--task path/to/my_task.py``.
"""

from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class Task(ABC):
    """One distillable skill. Subclass, implement three methods, done."""

    #: Stable identifier; also names data/<name>/ and out/<name>/.
    name: str
    #: Max output tokens for the teacher and tuned model on this task.
    max_output_tokens: int = 300

    @abstractmethod
    def case(self, seed: int) -> dict[str, Any] | None:
        """Generate one ground-truth payload, fully determined by ``seed``.

        Return None to skip a seed (e.g. a degenerate case). The payload is
        stored verbatim in the dataset and handed back to ``checks``.
        """

    @abstractmethod
    def prompt(self, case: dict[str, Any]) -> str:
        """Build the model input. Teacher and student see the identical prompt."""

    @abstractmethod
    def checks(self, output: str, case: dict[str, Any]) -> dict[str, bool]:
        """Named deterministic checks. Key order is the eval table's row order."""


def passes_gate(checks: dict[str, bool]) -> bool:
    return all(checks.values())


def aggregate(check_dicts: list[dict[str, bool]]) -> dict[str, float]:
    """Per-check pass rates + overall mean + perfect rate, for the eval table."""
    if not check_dicts:
        return {}
    n = len(check_dicts)
    keys = list(check_dicts[0])
    out = {k: sum(d[k] for d in check_dicts) / n for k in keys}
    out["overall"] = sum(sum(d.values()) / len(d) for d in check_dicts) / n
    out["perfect_rate"] = sum(passes_gate(d) for d in check_dicts) / n
    return out


def load_task(spec: str) -> Task:
    """Resolve a task by registry name or by path to a module exposing TASK."""
    from .tasks import REGISTRY

    if spec in REGISTRY:
        return REGISTRY[spec]()

    path = Path(spec)
    if path.exists():
        module_spec = importlib.util.spec_from_file_location(path.stem, path)
        if module_spec is None or module_spec.loader is None:
            raise ValueError(f"cannot load task module from {path}")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        task = getattr(module, "TASK", None)
        if not isinstance(task, Task):
            raise ValueError(f"{path} must expose a module-level TASK (a Task instance)")
        return task

    raise ValueError(f"unknown task {spec!r}; built-ins: {', '.join(sorted(REGISTRY))}")
