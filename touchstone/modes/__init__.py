"""Shared concurrent production engine for benchmark and factory modes."""

from .engine import EngineOptions, EngineSummary, run_engine
from .report import (
    build_benchmark_report,
    discover_dataset_tasks,
    format_results_markdown,
    load_existing_hashes,
    render_results_table,
    write_bank_index,
    write_benchmark_report,
)
from .solver import TargetEvalOutcome, evaluate_targets, record_model_rates

__all__ = [
    "EngineOptions",
    "EngineSummary",
    "TargetEvalOutcome",
    "build_benchmark_report",
    "discover_dataset_tasks",
    "evaluate_targets",
    "format_results_markdown",
    "load_existing_hashes",
    "record_model_rates",
    "render_results_table",
    "run_engine",
    "write_bank_index",
    "write_benchmark_report",
]
