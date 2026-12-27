"""External baseline benchmark harness for EcologyRSI-DSH (ecogym).

Uses lazy attribute loading so lightweight CLI tools (e.g. ``package_data``,
``colab_dispatch``, ``env_setup``) remain importable in minimal host
environments where ``pandas`` is not installed.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "ALL_DATASETS",
    "ALL_DATASETS_V2",
    "ALL_DATASETS_V2_DISJOINT",
    "ALL_DATASET_TASKS",
    "ALLOWED_STAGE",
    "BUILTIN_METHODS",
    "BUILTIN_REGIMES",
    "DATASET_TASKS",
    "DATASET_TASKS_V2",
    "DATASET_TASKS_V2_DISJOINT",
    "DEFAULT_MAX_DIAGNOSTIC_VIOLATION_RATE",
    "DEFAULT_MIN_ACTIVE_CONTROL_PASS_RATE",
    "DEFAULT_MIN_PROBE_PASS_RATE",
    "DEFAULT_RESULTS_DIR",
    "DEFAULT_RESULTS_DIR_V2",
    "DEFAULT_RESULTS_DIR_V2_DISJOINT",
    "FORBIDDEN_STAGES",
    "GREENHOUSE_DATASETS",
    "GREENHOUSE_DATASETS_V2",
    "LEGACY_V2_MICROCOSM_WARNING",
    "MICROCOSM_DATASETS",
    "MICROCOSM_DATASETS_V2",
    "MICROCOSM_DATASETS_V2_DISJOINT",
    "RESULT_SCHEMA_VERSION",
    "RESULT_SCHEMA_VERSION_V3",
    "SUITES",
    "SUITES_V2",
    "SUITES_V2_DISJOINT",
    "TRACK_BUILTIN",
    "TRACK_EVO",
    "TRACK_FOUNDATION",
    "TRACK_R2_SCRATCH",
    "TRACK_R3_ONLINE",
    "VALID_PROTOCOLS",
    "VALID_REGIMES",
    "VALID_TRACKS",
    "CausalBatch",
    "TaskResult",
    "assert_allowed_stage",
    "assert_dataset_protocol_compatible",
    "assert_valid_protocol",
    "assert_valid_regime",
    "assert_valid_track",
    "clear_accelerator_cache",
    "compute_causal_ewma_diurnal",
    "cuda_compute_capability",
    "dataset_info",
    "dataset_of_task",
    "dataset_tasks",
    "datasets_for_protocol",
    "default_results_dir",
    "default_track_for",
    "detect_hardware",
    "evaluate_builtin",
    "evaluate_dataset",
    "evaluate_gate_feasibility",
    "evaluate_method",
    "get_reference_scores",
    "index_to_unix_steps",
    "is_oom_error",
    "is_v2_dataset",
    "is_v2_protocol",
    "load_result_json",
    "open_bench",
    "paired_task_comparison",
    "perturb_sequence_shape",
    "perturb_tsfm_item",
    "recommended_batch_size",
    "record_skipped_method",
    "resolve_data_root",
    "result_path",
    "run_batched_with_oom_backoff",
    "safe_method_filename",
    "save_result_json",
    "schema_version_for",
    "select_autocast_dtype",
    "select_safe_exog_columns",
    "set_global_seed",
    "split_of_task",
    "steps_to_unix_steps",
    "suite_info",
    "suites_for_protocol",
    "summarize_dataset_results",
    "task_checkpoint_path",
    "task_episode",
    "verify_batch_independence",
]

_CORE_EXPORTS = frozenset(__all__)


def __getattr__(name: str) -> Any:
    if name in _CORE_EXPORTS:
        core = import_module(".core", __name__)
        value = getattr(core, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _CORE_EXPORTS)
