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
    "ALLOWED_STAGE",
    "BUILTIN_METHODS",
    "BUILTIN_REGIMES",
    "DATASET_TASKS",
    "DEFAULT_RESULTS_DIR",
    "FORBIDDEN_STAGES",
    "GREENHOUSE_DATASETS",
    "MICROCOSM_DATASETS",
    "RESULT_SCHEMA_VERSION",
    "SUITES",
    "TRACK_BUILTIN",
    "TRACK_EVO",
    "TRACK_FOUNDATION",
    "TRACK_R2_SCRATCH",
    "TRACK_R3_ONLINE",
    "VALID_REGIMES",
    "VALID_TRACKS",
    "CausalBatch",
    "TaskResult",
    "assert_allowed_stage",
    "assert_valid_regime",
    "assert_valid_track",
    "clear_accelerator_cache",
    "compute_causal_ewma_diurnal",
    "cuda_compute_capability",
    "dataset_of_task",
    "dataset_tasks",
    "default_track_for",
    "detect_hardware",
    "evaluate_builtin",
    "evaluate_dataset",
    "evaluate_method",
    "get_reference_scores",
    "index_to_unix_steps",
    "is_oom_error",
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
    "select_autocast_dtype",
    "select_safe_exog_columns",
    "set_global_seed",
    "split_of_task",
    "steps_to_unix_steps",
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
