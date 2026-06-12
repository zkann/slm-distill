"""Built-in task registry. Your own tasks load by file path; see task.py."""

from __future__ import annotations

from collections.abc import Callable

from ..task import Task
from .finops_summary import FinopsSummaryTask
from .invoice_extract import InvoiceExtractTask

REGISTRY: dict[str, Callable[[], Task]] = {
    "finops-summary": FinopsSummaryTask,
    "invoice-extract": InvoiceExtractTask,
}
