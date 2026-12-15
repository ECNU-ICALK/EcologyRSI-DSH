"""Scoring, block bootstrap, promotion gates, probes, diagnostics, multi-task comparison and the bench."""

from .gates import CellVerdict, Decision, compare, objective_interval
from .harness import Bench, Evaluation, StageData
from .probes import (
    BOUNDS_DIAGNOSTIC,
    DiagnosticFn,
    DiagnosticSpec,
    check_bounds,
    diagnostic_specs,
    evaluate_diagnostics,
    evaluate_future_ablation,
    evaluate_stale_future,
    evaluate_strata,
    evaluation_horizon_slices,
    get_diagnostic,
    register_diagnostic,
    run_counterfactual_probe,
    score_derived_series,
)
from .scoring import BlockSums, block_sums, cell_objectives, objective, skill
from .suite import SuiteDecision, TaskPair, TaskVerdict, adjusted_confidence, compare_suite

__all__ = [
    "BOUNDS_DIAGNOSTIC",
    "Bench",
    "BlockSums",
    "CellVerdict",
    "Decision",
    "DiagnosticFn",
    "DiagnosticSpec",
    "Evaluation",
    "StageData",
    "SuiteDecision",
    "TaskPair",
    "TaskVerdict",
    "adjusted_confidence",
    "block_sums",
    "cell_objectives",
    "check_bounds",
    "compare",
    "compare_suite",
    "diagnostic_specs",
    "evaluate_diagnostics",
    "evaluate_future_ablation",
    "evaluate_stale_future",
    "evaluate_strata",
    "evaluation_horizon_slices",
    "get_diagnostic",
    "objective",
    "objective_interval",
    "register_diagnostic",
    "run_counterfactual_probe",
    "score_derived_series",
    "skill",
]
