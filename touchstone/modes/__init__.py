"""Shared concurrent production engine for benchmark and factory modes."""

from .engine import EngineOptions, EngineSummary, run_engine, validate_engine_options
from .pool import SlotPool
from .report import (
    build_benchmark_report,
    discover_dataset_tasks,
    discover_source_tasks,
    format_results_markdown,
    load_existing_hashes,
    render_results_table,
    render_writers_table,
    validate_benchmark_resume,
    write_bank_index,
    write_benchmark_report,
)
from .solver import TargetEvalOutcome, evaluate_targets, record_model_rates

__all__ = [
    "EngineOptions",
    "EngineSummary",
    "SlotPool",
    "TargetEvalOutcome",
    "build_benchmark_report",
    "discover_dataset_tasks",
    "discover_source_tasks",
    "evaluate_targets",
    "format_results_markdown",
    "load_existing_hashes",
    "record_model_rates",
    "render_results_table",
    "render_writers_table",
    "run_engine",
    "validate_benchmark_resume",
    "validate_engine_options",
    "write_bank_index",
    "write_benchmark_report",
]
