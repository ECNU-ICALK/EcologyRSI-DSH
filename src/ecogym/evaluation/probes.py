"""Domain-agnostic evaluation diagnostics, stratification, counterfactual probes, and stress tests.

Provides four composable evaluation tools built strictly over ``Evaluation``, ``StageData``,
``Origins``, and ``SolverContext`` without any domain-specific assumptions:

* ``evaluate_strata``: scores an ``Evaluation`` across boolean/categorical strata (supporting both
  target-time aligned 2D ``(cells, origins)`` masks and 1D ``(origins,)`` masks).
* ``run_counterfactual_probe``: perturbs a single ``future_known`` column on sampled eligible
  origins while holding all past and other future covariates fixed, reporting response quantiles
  and physical sign-compliance rates for both built-in ``SolverSpec`` solvers and streaming
  ``Predictor`` programs.
* ``evaluate_stale_future``: replaces selected known-future roles (default ``("action",)``) with
  yesterday's causal schedule ``x(t + h - season_steps)`` while keeping other known-future roles
  intact, quantifying overall and per-stratum degradation relative to full known-future and a
  past-only baseline.
* ``evaluate_diagnostics`` & ``register_diagnostic``: declarative post-prediction diagnostic
  registry allowing domain packs to attach derived state reconstructions and consistency checks.
"""

from __future__ import annotations

import copy
import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..data.frame import Frame
from ..data.spec import step_numpy_timedelta
from ..protocol.views import LeakageError, Origins
from ..solvers.base import Genome, SolverContext, SolverError, SolverSpec, get_solver
from ..task.spec import Cell, TaskSpec
from .harness import Evaluation, StageData
from .scoring import skill

_EPOCH = np.datetime64("1899-12-30T00:00:00")
_SIGN_EPS = 1e-9
_PAST_MISSING_HINT_THRESHOLD = 0.25
DEFAULT_LOCAL_PROBE_SAMPLE_SIZE = 24

DiagnosticFn = Callable[[Evaluation, Mapping[str, Any], np.ndarray | None], dict[str, Any]]


@dataclass(frozen=True, slots=True)
class DiagnosticSpec:
    """Registered declarative post-prediction diagnostic transform."""

    id: str
    title: str
    compute: DiagnosticFn
    doc: str = ""


_DIAGNOSTICS: dict[str, DiagnosticSpec] = {}


def register_diagnostic(spec: DiagnosticSpec) -> DiagnosticSpec:
    existing = _DIAGNOSTICS.get(spec.id)
    if existing is not None and existing is not spec:
        raise ValueError(f"diagnostic {spec.id!r} is already registered")
    _DIAGNOSTICS[spec.id] = spec
    return spec


def get_diagnostic(diag_id: str) -> DiagnosticSpec:
    try:
        return _DIAGNOSTICS[diag_id]
    except KeyError:
        known = ", ".join(sorted(_DIAGNOSTICS)) or "none"
        raise KeyError(f"unknown diagnostic {diag_id!r}; known: {known}") from None


def diagnostic_specs() -> list[DiagnosticSpec]:
    return [_DIAGNOSTICS[key] for key in sorted(_DIAGNOSTICS)]


def _empty_cell_row(cell: Cell) -> dict[str, Any]:
    nan = float("nan")
    return {
        "cell": cell.key,
        "n": 0,
        "eligible": 0,
        "rmse": nan,
        "baseline_rmse": nan,
        "mae": nan,
        "bias": nan,
        "nrmse": nan,
        "skill": nan,
        "objective": nan,
        "clipped": 0,
    }


def _aggregate_cell_rows(stage: StageData, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    active_weights = [
        float(w) for w, row in zip(stage.weights, rows, strict=True) if int(row["eligible"]) > 0
    ]
    active_objs = [
        float(row["objective"])
        for row in rows
        if int(row["eligible"]) > 0 and math.isfinite(float(row["objective"]))
    ]
    total_w = sum(active_weights)
    if total_w > 0.0 and len(active_objs) == len(active_weights):
        agg_score = sum(
            float(w) * float(row["objective"])
            for w, row in zip(stage.weights, rows, strict=True)
            if int(row["eligible"]) > 0
        ) / total_w
    else:
        agg_score = float("nan")

    rmses = [float(r["rmse"]) for r in rows if math.isfinite(float(r["rmse"]))]
    base_rmses = [float(r["baseline_rmse"]) for r in rows if math.isfinite(float(r["baseline_rmse"]))]
    skills = [float(r["skill"]) for r in rows if math.isfinite(float(r["skill"]))]

    h_sums: dict[int, tuple[float, float]] = {}
    for cell, row, weight in zip(stage.cells, rows, stage.weights, strict=True):
        if int(row["eligible"]) <= 0 or not math.isfinite(float(row["objective"])):
            continue
        tot, tw = h_sums.get(cell.horizon, (0.0, 0.0))
        h_sums[cell.horizon] = (tot + float(weight) * float(row["objective"]), tw + float(weight))

    return {
        "score": float(agg_score),
        "n": int(sum(int(r["n"]) for r in rows)),
        "eligible": int(sum(int(r["eligible"]) for r in rows)),
        "mean_rmse": float(np.mean(rmses)) if rmses else float("nan"),
        "mean_baseline_rmse": float(np.mean(base_rmses)) if base_rmses else float("nan"),
        "mean_skill": float(np.mean(skills)) if skills else float("nan"),
        "horizon_scores": {h: tot / tw for h, (tot, tw) in sorted(h_sums.items()) if tw > 0.0},
        "cells": [dict(r) for r in rows],
    }


def _normalize_strata_masks(
    strata: np.ndarray | Mapping[str, np.ndarray],
    n_cells: int,
    n_origins: int,
    labels: Mapping[Any, str] | None = None,
) -> tuple[dict[str, np.ndarray], int]:
    """Normalize 1D/2D categorical, boolean, or mapping strata into named boolean masks."""

    label_map = dict(labels or {})

    def _validate_shape(arr: np.ndarray, name: str) -> np.ndarray:
        if arr.ndim == 1:
            if arr.shape[0] != n_origins:
                raise ValueError(f"stratum {name!r} has length {arr.shape[0]}, expected {n_origins}")
            return arr
        if arr.ndim == 2:
            if arr.shape != (n_cells, n_origins):
                raise ValueError(f"stratum {name!r} has shape {arr.shape}, expected {(n_cells, n_origins)}")
            return arr
        raise ValueError(f"stratum {name!r} must be 1D or 2D, got {arr.ndim}D")

    if isinstance(strata, Mapping):
        masks: dict[str, np.ndarray] = {}
        for name, raw in strata.items():
            masks[str(name)] = _validate_shape(np.asarray(raw, dtype=bool), str(name))
        return masks, 0

    arr = _validate_shape(np.asarray(strata), "strata")
    if arr.dtype == np.bool_:
        low_name = str(label_map.get(False, label_map.get(0, "routine")))
        high_name = str(label_map.get(True, label_map.get(1, "override")))
        return {low_name: ~arr, high_name: arr}, 0

    if np.issubdtype(arr.dtype, np.number):
        vals = arr.astype(np.float64, copy=False)
        finite = np.isfinite(vals)
        unknown_count = int(np.count_nonzero(~finite))
        uniq = np.unique(vals[finite]) if np.any(finite) else np.array([], dtype=np.float64)
        is_binary = uniq.size > 0 and all(v in (0.0, 1.0) for v in uniq.tolist())
        if is_binary and not label_map:
            return {
                "routine": finite & (vals == 0.0),
                "override": finite & (vals == 1.0),
            }, unknown_count
        if uniq.size == 0 and not label_map:
            return {
                "routine": np.zeros_like(finite, dtype=bool),
                "override": np.zeros_like(finite, dtype=bool),
            }, unknown_count
        masks = {}
        for v in uniq.tolist():
            key_int = int(v) if float(v).is_integer() else v
            if v in label_map:
                name = str(label_map[v])
            elif key_int in label_map:
                name = str(label_map[key_int])
            elif bool(v) in label_map and is_binary:
                name = str(label_map[bool(v)])
            else:
                name = str(key_int)
            masks[name] = finite & (vals == v)
        return masks, unknown_count

    # String / object categorical strata
    flat = arr.reshape(-1)
    cats = sorted({str(v) for v in flat.tolist() if v is not None and str(v) != ""})
    unknown_count = int(sum(1 for v in flat.tolist() if v is None or str(v) == ""))
    masks = {}
    for cat in cats:
        label = str(label_map.get(cat, cat))
        masks[label] = np.asarray(arr == cat, dtype=bool)
    return masks, unknown_count


def _score_stratum_mask(evaluation: Evaluation, mask: np.ndarray) -> dict[str, Any]:
    """Score one boolean mask (1D ``(n_origins,)`` or 2D ``(n_cells, n_origins)``) via ``Evaluation``."""

    stage = evaluation.stage
    if mask.ndim == 1 or (mask.ndim == 2 and mask.shape[0] > 0 and np.all(mask == mask[0:1])):
        m1 = mask if mask.ndim == 1 else mask[0]
        if int(np.count_nonzero(m1)) == 0:
            rows = [_empty_cell_row(cell) for cell in stage.cells]
            summary = _aggregate_cell_rows(stage, rows)
            summary["origins"] = 0
            return summary
        rows = evaluation.cells(subset=m1)
        summary = _aggregate_cell_rows(stage, rows)
        summary["score"] = float(evaluation.score(subset=m1))
        summary["origins"] = int(np.count_nonzero(m1))
        return summary

    # 2D target-time aligned mask: reuse evaluation.cells(subset=row_mask) cached by unique row masks.
    cache: dict[bytes, list[dict[str, Any]]] = {}
    rows = []
    for pos, cell in enumerate(stage.cells):
        row_mask = mask[pos]
        if int(np.count_nonzero(row_mask)) == 0:
            rows.append(_empty_cell_row(cell))
            continue
        key = row_mask.tobytes()
        if key not in cache:
            cache[key] = evaluation.cells(subset=row_mask)
        rows.append(cache[key][pos])
    summary = _aggregate_cell_rows(stage, rows)
    summary["origins"] = int(np.count_nonzero(np.any(mask, axis=0)))
    return summary


def evaluate_strata(
    evaluation: Evaluation,
    strata: np.ndarray | Mapping[str, np.ndarray] | None = None,
    *,
    labels: Mapping[Any, str] | None = None,
) -> dict[str, Any]:
    """Evaluate per-stratum physical RMSE, baseline RMSE, skill, and sample counts.

    Reuses ``Evaluation.score(subset=...)`` and ``Evaluation.cells(subset=...)``. Supports both
    target-time aligned 2D ``(n_cells, n_origins)`` stratum arrays (e.g. ``StageData.strata``
    evaluated at ``t + h``) and 1D ``(n_origins,)`` boolean/categorical masks or dicts of masks.
    """

    stage = evaluation.stage
    overall = _aggregate_cell_rows(stage, evaluation.cells())
    overall["score"] = float(evaluation.score())
    overall["origins"] = int(stage.size)

    raw_strata = strata if strata is not None else stage.strata
    if raw_strata is None:
        return {
            "has_strata": False,
            "unknown_entries": 0,
            "overall": overall,
            "strata": {},
        }

    masks, unknown_entries = _normalize_strata_masks(
        raw_strata,
        len(stage.cells),
        stage.size,
        labels=labels,
    )
    per_stratum: dict[str, dict[str, Any]] = {}
    for name, mask in masks.items():
        per_stratum[name] = _score_stratum_mask(evaluation, mask)
    return {
        "has_strata": True,
        "unknown_entries": int(unknown_entries),
        "overall": overall,
        "strata": per_stratum,
    }


def _known_future_columns_of(origins: Origins, task: TaskSpec) -> tuple[str, ...]:
    """Sorted 1D + 3D known-future columns admissible on ``origins`` for ``task``."""

    allowed = frozenset(task.known_future_roles)
    if not allowed:
        return ()
    targets = frozenset(task.target_names)
    found: list[str] = []
    for name in origins.columns:
        if name in targets:
            continue
        spec = origins.spec(name)
        if spec.role in allowed and spec.role not in ("audit", "outcome"):
            found.append(name)
    for name in origins.vintage_columns:
        if name in targets:
            continue
        spec = origins.spec(name)
        if spec.role in allowed and spec.role not in ("audit", "outcome"):
            found.append(name)
    return tuple(sorted(set(found)))


def _visible_columns_of(origins: Origins, task: TaskSpec) -> tuple[str, ...]:
    """Targets first, then sorted exogenous input columns (never audit/strata)."""

    targets = tuple(task.target_names)
    target_set = frozenset(targets)
    exog = sorted(
        name
        for name in origins.columns
        if name not in target_set and origins.spec(name).role in task.exogenous_roles
    )
    return (*targets, *exog)


def _accepts_future_arg(fn: Any, base_positional: int) -> bool:
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return False
    for param in params:
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "future":
            return True
    pos_count = sum(
        1
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    return pos_count > base_positional


def _steps_to_datetimes(steps: np.ndarray, step: str) -> np.ndarray:
    return _EPOCH + np.asarray(steps, dtype=np.int64) * step_numpy_timedelta(step)


def _predict_streaming_predictor(
    predictor: Any,
    origins: Origins,
    ctx: SolverContext,
) -> dict[str, np.ndarray]:
    """Run an in-process streaming ``Predictor`` (``.forecast`` / ``.forecast_step``) on ``origins``."""

    try:
        import pandas as pd  # type: ignore[import-not-found]
    except ImportError:
        pd = None

    task = ctx.task
    frame = origins._frame
    n_origins = origins.size
    max_h = task.max_horizon
    visible_cols = _visible_columns_of(origins, task)
    future_cols = _known_future_columns_of(origins, task)

    has_forecast = callable(getattr(predictor, "forecast", None))
    has_step = callable(getattr(predictor, "forecast_step", None))
    if not has_forecast and not has_step:
        raise TypeError(
            "predictor must be a (SolverSpec, state) pair, callable, or Predictor with forecast/forecast_step"
        )

    forecast_takes_future = has_forecast and _accepts_future_arg(predictor.forecast, 1)
    step_takes_future = has_step and _accepts_future_arg(predictor.forecast_step, 2)
    use_step = has_step and ((not has_forecast) or (step_takes_future and not forecast_takes_future))
    pass_future = (step_takes_future if use_step else forecast_takes_future) and bool(future_cols)

    # Precompute future tensors via origins.future_known so perturbations and stale overrides apply identically.
    fut_tensor: np.ndarray | None = None
    if pass_future:
        fut_tensor = np.full((n_origins, max_h, len(future_cols)), np.nan, dtype=np.float64)
        for ci, fcol in enumerate(future_cols):
            for h in range(1, max_h + 1):
                fut_tensor[:, h - 1, ci] = origins.future_known(fcol, h)

    out = {cell.key: np.full(n_origins, np.nan, dtype=np.float64) for cell in task.cells}
    if n_origins == 0:
        return out

    col_arrays = [frame.columns[c] for c in visible_cols]
    all_times = frame.time
    all_ep = frame.episode
    hist_mask = origins._history

    def _make_future_arg(origin_step: int, f_mat: np.ndarray) -> Any:
        f_steps = np.arange(origin_step + 1, origin_step + max_h + 1, dtype=np.int64)
        if pd is not None:
            f_idx = pd.DatetimeIndex(_steps_to_datetimes(f_steps, frame.step), name="time")
            return pd.DataFrame(f_mat.copy(), index=f_idx, columns=list(future_cols))
        return {col: f_mat[:, ci].copy() for ci, col in enumerate(future_cols)}

    def _record_raw(raw: Any, origin_idx: int) -> None:
        if not isinstance(raw, Mapping):
            return
        for target in task.target_names:
            seq = raw.get(target)
            if seq is None:
                continue
            vals = list(seq) if isinstance(seq, (list, tuple, np.ndarray)) else []
            for hi, h in enumerate(task.horizons):
                if hi < len(vals):
                    try:
                        fv = float(vals[hi])
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(fv):
                        out[f"{target}@{h}"][origin_idx] = fv

    if use_step:
        use_override_clones = pass_future and (origins._future_override is not None)
        ep_to_indices: dict[int, list[int]] = {}
        for i in range(n_origins):
            ep_to_indices.setdefault(int(origins.episode[i]), []).append(i)

        for ep_i, orig_indices in ep_to_indices.items():
            try:
                runner = copy.deepcopy(predictor)
            except Exception as error:
                raise RuntimeError(
                    f"failed to deepcopy streaming predictor for forecast_step evaluation: {error}"
                ) from error

            max_t_i = max(int(origins.time[idx]) for idx in orig_indices)
            row_to_origins: dict[int, list[int]] = {}
            for idx in orig_indices:
                row_to_origins.setdefault(int(origins._rows[idx]), []).append(idx)

            step_mask = (all_ep == ep_i) & (all_times <= max_t_i) & hist_mask
            for r in row_to_origins:
                step_mask[r] = True
            step_rows = np.flatnonzero(step_mask)
            if step_rows.size > 1:
                step_rows = step_rows[np.argsort(all_times[step_rows], kind="mergesort")]

            base_fut_tensor: np.ndarray | None = None
            if pass_future:
                step_base_origins = Origins(
                    frame,
                    step_rows,
                    stage=origins.stage,
                    history=origins._history,
                    labels=None,
                    future_region=origins._future_region,
                    known_future_roles=origins._known_future_roles,
                    target_names=origins._target_names,
                    strata_column=origins._strata_column,
                    _future_override=None,
                    _fill_cache=origins._fill_cache,
                )
                base_fut_tensor = np.full((step_rows.size, max_h, len(future_cols)), np.nan, dtype=np.float64)
                for ci, fcol in enumerate(future_cols):
                    for h in range(1, max_h + 1):
                        base_fut_tensor[:, h - 1, ci] = step_base_origins.future_known(fcol, h)

            step_dts = _steps_to_datetimes(all_times[step_rows], frame.step) if pd is not None else None
            last_pos = int(step_rows.size) - 1

            for pos, row_idx_np in enumerate(step_rows):
                row_idx = int(row_idx_np)
                t_r = int(all_times[row_idx])
                row_map = {col: float(col_arrays[ci][row_idx]) for ci, col in enumerate(visible_cols)}
                ts_val: Any = pd.Timestamp(step_dts[pos]) if (pd is not None and step_dts is not None) else t_r
                wanting = row_to_origins.get(row_idx)

                if use_override_clones:
                    if wanting:
                        for orig_i in wanting:
                            try:
                                probe_runner = copy.deepcopy(runner)
                            except Exception as error:
                                raise RuntimeError(
                                    f"failed to deepcopy streaming predictor for forecast_step evaluation: {error}"
                                ) from error
                            fut_arg = (
                                _make_future_arg(t_r, fut_tensor[orig_i])
                                if fut_tensor is not None
                                else None
                            )
                            raw = probe_runner.forecast_step(ts_val, row_map, future=fut_arg)
                            _record_raw(raw, orig_i)
                    if pos < last_pos:
                        base_fut_arg = (
                            _make_future_arg(t_r, base_fut_tensor[pos])
                            if base_fut_tensor is not None
                            else None
                        )
                        runner.forecast_step(ts_val, row_map, future=base_fut_arg)
                else:
                    base_fut_arg = (
                        _make_future_arg(t_r, base_fut_tensor[pos])
                        if (pass_future and base_fut_tensor is not None)
                        else None
                    )
                    raw = (
                        runner.forecast_step(ts_val, row_map, future=base_fut_arg)
                        if pass_future
                        else runner.forecast_step(ts_val, row_map)
                    )
                    if wanting:
                        for orig_i in wanting:
                            _record_raw(raw, orig_i)
        return out

    for i in range(n_origins):
        t_i = int(origins.time[i])
        ep_i = int(origins.episode[i])

        future_arg: Any = (
            _make_future_arg(t_i, fut_tensor[i])
            if (pass_future and fut_tensor is not None)
            else None
        )
        sel = (all_ep == ep_i) & (all_times <= t_i) & hist_mask
        sel_times = all_times[sel]
        mat = (
            np.column_stack([arr[sel] for arr in col_arrays])
            if col_arrays
            else np.empty((sel_times.size, 0), dtype=np.float64)
        )
        if pd is not None:
            h_idx = pd.DatetimeIndex(_steps_to_datetimes(sel_times, frame.step), name="time")
            hist_arg: Any = pd.DataFrame(mat.copy(), index=h_idx, columns=list(visible_cols))
        else:
            hist_arg = {col: mat[:, ci].copy() for ci, col in enumerate(visible_cols)}
        raw = predictor.forecast(hist_arg, future=future_arg) if pass_future else predictor.forecast(hist_arg)
        _record_raw(raw, i)
    return out


def _clip_prediction_map(
    raw_map: Mapping[str, Any],
    size: int,
    ctx: SolverContext,
    *,
    clip: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    clipped_out: dict[str, np.ndarray] = {}
    raw_out: dict[str, np.ndarray] = {}
    for cell in ctx.task.cells:
        vals = np.asarray(raw_map.get(cell.key, np.full(size, np.nan)), dtype=np.float64)
        if vals.shape != (size,):
            raise SolverError(
                f"predictor returned shape {vals.shape} for {cell.key}, expected {(size,)}"
            )
        raw_out[cell.key] = vals
        if clip:
            tgt = ctx.task.target(cell.target)
            lo = -np.inf if tgt.lo is None else tgt.lo
            hi = np.inf if tgt.hi is None else tgt.hi
            clipped_out[cell.key] = np.where(np.isfinite(vals), np.clip(vals, lo, hi), np.nan)
        else:
            clipped_out[cell.key] = vals
    return clipped_out, raw_out


def _predict_cells(
    predictor: Any,
    origins: Origins,
    ctx: SolverContext,
    *,
    clip: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Invoke any supported predictor interface and return ``(clipped_preds, raw_preds)``."""

    safe_origins = origins.without_labels() if origins.has_labels else origins

    if isinstance(predictor, tuple) and len(predictor) == 2:
        spec_or_ref, state = predictor
        spec = spec_or_ref if isinstance(spec_or_ref, SolverSpec) else get_solver(str(spec_or_ref))
        raw_map = spec.predict(state, safe_origins, ctx)
    elif callable(predictor):
        raw_map = predictor(safe_origins, ctx)
    elif callable(getattr(predictor, "predict", None)) and not callable(getattr(predictor, "forecast", None)):
        raw_map = predictor.predict(safe_origins, ctx)
    else:
        raw_map = _predict_streaming_predictor(predictor, safe_origins, ctx)

    return _clip_prediction_map(raw_map, safe_origins.size, ctx, clip=clip)


def _predict_cells_many(
    predictor: Any,
    origins_list: Sequence[Origins],
    ctx: SolverContext,
    *,
    clip: bool = True,
) -> list[dict[str, np.ndarray]]:
    """Batch-evaluate multiple ``Origins`` views, using ``predictor.predict_many`` when provided."""

    if not origins_list:
        return []
    if not isinstance(predictor, tuple) and callable(getattr(predictor, "predict_many", None)):
        safe_list = [orig.without_labels() if orig.has_labels else orig for orig in origins_list]
        raw_maps = predictor.predict_many(safe_list, ctx)
        if len(raw_maps) != len(safe_list):
            raise SolverError(
                f"predictor.predict_many returned {len(raw_maps)} maps, expected {len(safe_list)}"
            )
        return [
            _clip_prediction_map(raw_map, safe_orig.size, ctx, clip=clip)[0]
            for raw_map, safe_orig in zip(raw_maps, safe_list, strict=True)
        ]
    return [_predict_cells(predictor, orig, ctx, clip=clip)[0] for orig in origins_list]


def _normalize_clip_key(probe_clip: Any) -> tuple[float | None, float | None] | None:
    if probe_clip is not None and len(probe_clip) == 2:
        lo_c = None if probe_clip[0] is None else float(probe_clip[0])
        hi_c = None if probe_clip[1] is None else float(probe_clip[1])
        return (lo_c, hi_c)
    return None


def _fit_column_coverage(
    fit_origins: Origins,
    column: str,
    task: TaskSpec,
) -> tuple[float, float] | None:
    """Return ``(finite_coverage, finite_std)`` of ``column`` (or its paired past column) on ``fit_origins``."""

    fit_col = task.future_pairings.get(column, column)
    if fit_col not in fit_origins._frame.columns:
        return None
    try:
        vals = fit_origins.past(fit_col, 0)
    except (KeyError, LeakageError):
        return None
    if vals.size == 0:
        return 0.0, 0.0
    fin = vals[np.isfinite(vals)]
    cov = float(fin.size) / float(vals.size)
    std = float(np.std(fin)) if fin.size > 0 else 0.0
    return cov, std


def _deterministic_sample_indices(n: int, sample_size: int | None) -> np.ndarray:
    """Return sorted deterministic nested origin indices via van-der-Corput binary-tree subdivision.

    Guarantees strict prefix nesting ``sample(n, k1) ⊂ sample(n, k2) ⊂ sample(n, n)`` for all
    ``1 <= k1 < k2 <= n`` while spreading every prefix evenly across ``[0, n - 1]``.
    """

    total = int(n)
    if total <= 0:
        return np.empty(0, dtype=np.int64)
    if sample_size is None or sample_size <= 0 or total <= int(sample_size):
        return np.arange(total, dtype=np.int64)
    target = int(sample_size)
    picked = [0]
    if target == 1 or total == 1:
        return np.asarray(picked, dtype=np.int64)
    picked.append(total - 1)
    level: list[tuple[int, int]] = [(0, total - 1)]
    while len(picked) < target and level:
        m = len(level)
        bits = (m - 1).bit_length()
        order = sorted(range(m), key=lambda idx: int(f"{idx:0{bits}b}"[::-1], 2)) if bits > 0 else [0]
        mids: list[int | None] = [None] * m
        for idx in order:
            lo, hi = level[idx]
            if hi - lo <= 1:
                continue
            mid = (lo + hi) // 2
            mids[idx] = mid
            picked.append(mid)
            if len(picked) >= target:
                break
        if len(picked) >= target:
            break
        next_level: list[tuple[int, int]] = []
        for idx, (lo, hi) in enumerate(level):
            mid = mids[idx]
            if mid is not None:
                if mid - lo > 1:
                    next_level.append((lo, mid))
                if hi - mid > 1:
                    next_level.append((mid, hi))
        level = next_level
    return np.sort(np.asarray(picked[:target], dtype=np.int64))


def _make_perturb_fn(
    target_col: str,
    step_delta: float,
    clip_bounds: Any,
    horizons_filter: frozenset[int] | None,
) -> Callable[[str, int, np.ndarray], np.ndarray]:
    def _perturb(col: str, horizon: int, base_vals: np.ndarray) -> np.ndarray:
        if col != target_col:
            return base_vals
        if horizons_filter is not None and horizon not in horizons_filter:
            return base_vals
        out = np.where(np.isfinite(base_vals), base_vals + step_delta, np.nan)
        if clip_bounds is not None and len(clip_bounds) == 2:
            lo_c = -np.inf if clip_bounds[0] is None else float(clip_bounds[0])
            hi_c = np.inf if clip_bounds[1] is None else float(clip_bounds[1])
            out = np.where(np.isfinite(out), np.clip(out, lo_c, hi_c), np.nan)
        return out

    return _perturb


def _segment_constant_stats(origins: Origins, column: str) -> tuple[bool, float]:
    """Return ``(is_constant_within_segments, cross_segment_std)`` for a 1D column."""

    frame = origins._frame
    if column not in frame.columns:
        return False, 0.0
    try:
        p0 = origins.past(column, 0)
        p1 = origins.past(column, 1)
    except (KeyError, LeakageError):
        return False, 0.0
    try:
        f1 = origins.future_known(column, 1)
    except (KeyError, LeakageError):
        f1 = None
    seg = frame.segment_id
    rows = origins._rows
    n_frame = len(frame)
    has_pairs = False
    if f1 is not None:
        m_pf = np.isfinite(p0) & np.isfinite(f1)
        if seg is not None:
            next_rows = rows + 1
            clipped_next = np.clip(next_rows, 0, max(n_frame - 1, 0))
            m_pf &= (next_rows < n_frame) & (seg[rows] >= 0) & (seg[clipped_next] == seg[rows])
        if np.any(m_pf):
            has_pairs = True
            if not bool(np.all(np.abs(f1[m_pf] - p0[m_pf]) <= 1e-12)):
                return False, 0.0
    m_pp = np.isfinite(p0) & np.isfinite(p1)
    if seg is not None:
        prev_rows = rows - 1
        clipped_prev = np.clip(prev_rows, 0, max(n_frame - 1, 0))
        m_pp &= (prev_rows >= 0) & (seg[rows] >= 0) & (seg[clipped_prev] == seg[rows])
    if np.any(m_pp):
        has_pairs = True
        if not bool(np.all(np.abs(p1[m_pp] - p0[m_pp]) <= 1e-12)):
            return False, 0.0
    if not has_pairs:
        return False, 0.0
    fin = p0[np.isfinite(p0)]
    std = float(np.std(fin)) if fin.size >= 2 else 0.0
    return True, std


def _is_episodic_constant_treatment(
    base_origins: Origins,
    column: str,
    fit_origins: Origins | None,
    allowed_h: frozenset[int] | None,
) -> bool:
    """Detect episodic/segment-constant treatment columns (e.g. factorial experimental treatments).

    Such columns are identical across past and future within every segment (``future_known(col, h) == past(col, 0)``
    with zero within-segment variance) while varying across segments/episodes. Perturbing only ``future_known``
    creates an impossible contradictory segment and leaves models reading historical or difference features blind.
    """

    if allowed_h is not None or column not in base_origins._frame.columns:
        return False
    base_const, base_std = _segment_constant_stats(base_origins, column)
    if not base_const:
        return False
    fit_std = 0.0
    if fit_origins is not None:
        fit_const, fit_std = _segment_constant_stats(fit_origins, column)
        if not fit_const:
            return False
    return max(base_std, fit_std) > 1e-8


def _identity_future_override(_col: str, _horizon: int, vals: np.ndarray) -> np.ndarray:
    return vals


def _make_perturbed_frame(
    frame: Frame,
    column: str,
    step_delta: float,
    clip_bounds: Any,
) -> Frame:
    orig_arr = frame.columns[column]
    pert_arr = np.where(np.isfinite(orig_arr), orig_arr + step_delta, np.nan)
    if clip_bounds is not None and len(clip_bounds) == 2:
        lo_c = -np.inf if clip_bounds[0] is None else float(clip_bounds[0])
        hi_c = np.inf if clip_bounds[1] is None else float(clip_bounds[1])
        pert_arr = np.where(np.isfinite(pert_arr), np.clip(pert_arr, lo_c, hi_c), np.nan)
    pert_arr.setflags(write=False)
    return Frame(
        dataset_id=frame.dataset_id,
        step=frame.step,
        time=frame.time,
        episode=frame.episode,
        episode_ids=frame.episode_ids,
        present=frame.present,
        columns={**frame.columns, column: pert_arr},
        specs=frame.specs,
        digest=frame.digest,
        vintages=frame.vintages,
        vintage_specs=frame.vintage_specs,
        segment_id=frame.segment_id,
    )


def probe_history_overrides(origins: Origins, base_frame: Frame) -> dict[str, np.ndarray]:
    """Return perturbed 1D historical column arrays when ``origins`` carries a perturbed ``Frame``.

    Returns an empty dict in O(1) when ``origins._frame is base_frame`` (standard future-only probes).
    Used by sandboxed probe runners so constant-treatment probes apply identical historical overrides
    to in-memory solvers.
    """

    pert_frame = origins._frame
    if pert_frame is base_frame:
        return {}
    overrides: dict[str, np.ndarray] = {}
    for col, arr in pert_frame.columns.items():
        base_arr = base_frame.columns.get(col)
        if base_arr is arr:
            continue
        if base_arr is None or not np.array_equal(arr, base_arr, equal_nan=True):
            overrides[col] = arr
    return overrides


def probe_stage_values(
    origins: Origins,
    stage_times: np.ndarray,
    columns: Sequence[str],
    *,
    base_values: np.ndarray | None = None,
) -> np.ndarray | None:
    """Build a ``(len(stage_times), len(columns))`` historical values override matrix for sandboxed probes.

    Aligns ``origins._frame`` onto ``stage_times`` for the single episode represented by ``origins``.
    When ``base_values`` is supplied, returns ``None`` if every column matches ``base_values``
    (zero-copy fast path for future-only probes) and otherwise returns a perturbed copy of ``base_values``.
    """

    stage_t = np.asarray(stage_times, dtype=np.int64)
    if origins.size == 0 or stage_t.size == 0 or not columns:
        return None
    ep_codes = np.unique(origins.episode)
    if ep_codes.size != 1:
        raise ValueError(f"probe_stage_values expects single-episode origins, got {ep_codes.size} episodes")
    frame = origins._frame
    ep_rows = np.flatnonzero(frame.episode == int(ep_codes[0]))
    ep_times = frame.time[ep_rows]
    pos = np.searchsorted(ep_times, stage_t)
    if (
        pos.size != stage_t.size
        or int(pos.max()) >= ep_times.size
        or not np.array_equal(ep_times[pos], stage_t)
    ):
        raise ValueError("stage_times do not align with origins frame episode timeline")
    aligned_rows = ep_rows[pos]
    if base_values is None:
        return np.column_stack([frame.columns[col][aligned_rows] for col in columns]).astype(np.float64, copy=True)
    base_arr = np.asarray(base_values, dtype=np.float64)
    if base_arr.shape != (stage_t.size, len(columns)):
        raise ValueError(f"base_values shape {base_arr.shape} != expected {(stage_t.size, len(columns))}")
    out: np.ndarray | None = None
    for ci, col in enumerate(columns):
        if col not in frame.columns:
            continue
        col_vals = frame.columns[col][aligned_rows]
        if not np.array_equal(col_vals, base_arr[:, ci], equal_nan=True):
            if out is None:
                out = base_arr.copy()
            out[:, ci] = col_vals
    return out


def _apply_probe_perturbation(
    origins: Origins,
    perturb_fn: Callable[[str, int, np.ndarray], np.ndarray],
    *,
    pert_frame: Frame | None = None,
) -> Origins:
    """Apply a counterfactual perturbation without mutating ``origins`` or its underlying ``Frame``.

    When ``pert_frame`` is provided (episodic constant treatments), both ``past`` and ``future_known``
    read the consistently perturbed column once (with a fresh fill cache and non-None future override
    marker so base-prediction caches never confuse perturbed views with the unperturbed base).
    """

    if pert_frame is None:
        return origins.with_future_override(perturb_fn)
    shifted = Origins(
        pert_frame,
        origins._rows,
        stage=origins.stage,
        history=origins._history,
        labels=origins._labels,
        future_region=origins._future_region,
        known_future_roles=origins._known_future_roles,
        target_names=origins._target_names,
        strata_column=origins._strata_column,
        _future_override=origins._future_override,
        _fill_cache={},
    )
    return shifted.with_future_override(_identity_future_override)


def _probe_condition_mask(origins: Origins, raw_spec: Mapping[str, Any]) -> np.ndarray | None:
    """Evaluate optional ``condition_column`` origin filter (``gt``/``ge``/``lt``/``le``/``eq``)."""

    cond_col = raw_spec.get("condition_column")
    if not cond_col:
        return None
    vals = origins.past(str(cond_col), 0)
    mask = np.isfinite(vals)
    if raw_spec.get("condition_gt") is not None:
        mask &= vals > float(raw_spec["condition_gt"])
    if raw_spec.get("condition_ge") is not None:
        mask &= vals >= float(raw_spec["condition_ge"])
    if raw_spec.get("condition_lt") is not None:
        mask &= vals < float(raw_spec["condition_lt"])
    if raw_spec.get("condition_le") is not None:
        mask &= vals <= float(raw_spec["condition_le"])
    if raw_spec.get("condition_eq") is not None:
        mask &= np.abs(vals - float(raw_spec["condition_eq"])) <= 1e-12
    return mask


def _probe_horizon_valid_mask(
    base_origins: Origins,
    perturbed_origins: Origins,
    column: str,
    horizon: int,
    delta: float,
    *,
    interval_check: bool,
) -> np.ndarray:
    """Origins with finite future target horizon and non-zero applied perturbation."""

    fk_base_h = base_origins.future_known(column, horizon)
    fk_pert_h = perturbed_origins.future_known(column, horizon)
    valid = np.isfinite(fk_base_h) & np.isfinite(fk_pert_h)
    if abs(delta) <= 0.0:
        return valid
    if not interval_check:
        return valid & (np.abs(fk_pert_h - fk_base_h) > 1e-12)
    changed = np.zeros(base_origins.size, dtype=bool)
    for k in range(1, horizon + 1):
        fk_b = base_origins.future_known(column, k)
        fk_p = perturbed_origins.future_known(column, k)
        changed |= np.isfinite(fk_b) & np.isfinite(fk_p) & (np.abs(fk_p - fk_b) > 1e-12)
    return valid & changed


def _sparse_past_diagnostic_hint(
    past_col: str,
    column: str,
    past_missing_share: float | None,
) -> str | None:
    """Return concise factual telemetry when valid probe origins frequently lack ``past(t)``."""

    if past_missing_share is None or past_missing_share < _PAST_MISSING_HINT_THRESHOLD:
        return None
    return (
        f"Sparse past sensor: past({past_col}, t) is NaN on {past_missing_share:.1%} of valid "
        f"probe origins while future_known({column}, t+h) is finite."
    )


def _exogenous_probe_label(origins: Origins, target: str, horizon: int) -> np.ndarray | None:
    """Host-side exogenous ground-truth target ``y(t+h)`` strictly within the stage region."""

    if target not in origins._frame.columns:
        return None
    if origins.has_labels:
        return origins.label(target, horizon)
    region = origins._future_region
    if region is None:
        return None
    return origins._read(origins._column(target), int(horizon), region)


def _evaluate_probe_deltas(
    dy: np.ndarray,
    *,
    expected_sign: int,
    min_compliance: float,
    min_abs_delta: float | None,
    max_abs_delta: float | None,
    eligible_count: int,
    zero_floor_origin_values: np.ndarray | None = None,
    zero_floor_target_values: np.ndarray | None = None,
    zero_floor_value: float = 0.0,
    zero_floor_eps: float = _SIGN_EPS,
) -> dict[str, Any]:
    n = int(dy.size)
    use_zero_floor = zero_floor_origin_values is not None and expected_sign == -1
    if n == 0:
        nan = float("nan")
        empty: dict[str, Any] = {
            "n": 0,
            "eligible": int(eligible_count),
            "mean_delta": nan,
            "median_delta": nan,
            "p10_delta": nan,
            "p90_delta": nan,
            "mean_abs_delta": nan,
            "compliance_rate": nan,
            "strict_sign_rate": nan,
            "non_violating_rate": nan,
            "passed": False,
            "reason": "no_valid_origins",
        }
        if use_zero_floor:
            empty.update({
                "origin_active_n": 0,
                "active_n": 0,
                "active_compliance_rate": nan,
                "active_mean_delta": nan,
                "active_median_delta": nan,
                "zero_floor_n": 0,
                "zero_floor_violations": 0,
                "zero_floor_non_increasing_rate": nan,
            })
        return empty

    mean_d = float(np.mean(dy))
    med_d = float(np.median(dy))
    p10_d = float(np.quantile(dy, 0.10))
    p90_d = float(np.quantile(dy, 0.90))
    mean_abs = float(np.mean(np.abs(dy)))

    if expected_sign == 1:
        strict_mask = dy > _SIGN_EPS
        non_viol_mask = dy >= -_SIGN_EPS
        if min_abs_delta is None:
            ok_mask = strict_mask
        elif min_abs_delta <= 0.0:
            ok_mask = non_viol_mask
        else:
            ok_mask = dy >= float(min_abs_delta)
    elif expected_sign == -1:
        strict_mask = dy < -_SIGN_EPS
        non_viol_mask = dy <= _SIGN_EPS
        if min_abs_delta is None:
            ok_mask = strict_mask
        elif min_abs_delta <= 0.0:
            ok_mask = non_viol_mask
        else:
            ok_mask = dy <= -float(min_abs_delta)
    elif expected_sign == 0:
        cap = float(max_abs_delta) if max_abs_delta is not None else 0.1
        ok_mask = np.abs(dy) <= cap
        strict_mask = ok_mask
        non_viol_mask = ok_mask
    else:
        raise ValueError(f"expected_sign must be -1, 0, or 1, got {expected_sign}")

    if use_zero_floor:
        assert zero_floor_origin_values is not None
        s0 = np.asarray(zero_floor_origin_values, dtype=np.float64)
        if s0.shape != dy.shape:
            raise ValueError(f"zero_floor_origin_values shape {s0.shape} != dy shape {dy.shape}")
        eps = max(float(zero_floor_eps), 0.0)
        floor = float(zero_floor_value)
        s0_valid = np.isfinite(s0)
        origin_floor_mask = s0_valid & (s0 <= floor + eps)
        origin_active_n = int(np.count_nonzero(s0_valid & (~origin_floor_mask)))
        if zero_floor_target_values is not None:
            y_true = np.asarray(zero_floor_target_values, dtype=np.float64)
            if y_true.shape != dy.shape:
                raise ValueError(f"zero_floor_target_values shape {y_true.shape} != dy shape {dy.shape}")
            yt_valid = np.isfinite(y_true)
            target_floor_mask = yt_valid & (y_true <= floor + eps)
        else:
            yt_valid = np.ones(dy.shape, dtype=bool)
            target_floor_mask = np.zeros(dy.shape, dtype=bool)
        floor_mask = origin_floor_mask | target_floor_mask
        active_mask = s0_valid & yt_valid & (~floor_mask)
        active_n = int(np.count_nonzero(active_mask))
        floor_n = int(np.count_nonzero(floor_mask))

        if active_n == 0 and floor_n == 0:
            nan = float("nan")
            return {
                "n": n,
                "eligible": int(eligible_count),
                "mean_delta": mean_d,
                "median_delta": med_d,
                "p10_delta": p10_d,
                "p90_delta": p90_d,
                "mean_abs_delta": mean_abs,
                "compliance_rate": nan,
                "strict_sign_rate": nan,
                "non_violating_rate": float(np.mean(non_viol_mask)),
                "origin_active_n": origin_active_n,
                "active_n": 0,
                "active_compliance_rate": nan,
                "active_mean_delta": nan,
                "active_median_delta": nan,
                "zero_floor_n": 0,
                "zero_floor_violations": 0,
                "zero_floor_non_increasing_rate": nan,
                "passed": False,
                "reason": "no_valid_origins",
            }

        if active_n > 0:
            active_compliance = float(np.mean(ok_mask[active_mask]))
            active_strict = float(np.mean(strict_mask[active_mask]))
            active_mean_d = float(np.mean(dy[active_mask]))
            active_med_d = float(np.median(dy[active_mask]))
            active_passed = active_compliance >= min_compliance
        else:
            active_compliance = float("nan")
            active_strict = float("nan")
            active_mean_d = float("nan")
            active_med_d = float("nan")
            active_passed = True

        if floor_n > 0:
            floor_ok = dy[floor_mask] <= eps
            floor_violations = int(np.count_nonzero(~floor_ok))
            floor_rate = float(np.mean(floor_ok))
            floor_passed = floor_violations == 0
        else:
            floor_violations = 0
            floor_rate = 1.0
            floor_passed = True

        passed = bool(active_passed and floor_passed)
        compliance = active_compliance if active_n > 0 else floor_rate
        if passed:
            reason = "ok"
        elif not floor_passed and not active_passed:
            reason = "zero_floor_violation_and_below_min_compliance"
        elif not floor_passed:
            reason = "zero_floor_violation"
        else:
            reason = "below_min_compliance"

        return {
            "n": n,
            "eligible": int(eligible_count),
            "mean_delta": mean_d,
            "median_delta": med_d,
            "p10_delta": p10_d,
            "p90_delta": p90_d,
            "mean_abs_delta": mean_abs,
            "compliance_rate": compliance,
            "strict_sign_rate": active_strict if active_n > 0 else float(np.mean(strict_mask)),
            "non_violating_rate": float(np.mean(non_viol_mask)),
            "origin_active_n": origin_active_n,
            "active_n": active_n,
            "active_compliance_rate": active_compliance,
            "active_mean_delta": active_mean_d,
            "active_median_delta": active_med_d,
            "zero_floor_n": floor_n,
            "zero_floor_violations": floor_violations,
            "zero_floor_non_increasing_rate": floor_rate,
            "passed": passed,
            "reason": reason,
        }

    compliance = float(np.mean(ok_mask))
    passed = compliance >= min_compliance
    return {
        "n": n,
        "eligible": int(eligible_count),
        "mean_delta": mean_d,
        "median_delta": med_d,
        "p10_delta": p10_d,
        "p90_delta": p90_d,
        "mean_abs_delta": mean_abs,
        "compliance_rate": compliance,
        "strict_sign_rate": float(np.mean(strict_mask)),
        "non_violating_rate": float(np.mean(non_viol_mask)),
        "passed": bool(passed),
        "reason": "ok" if passed else "below_min_compliance",
    }


def run_counterfactual_probe(
    predictor: Any,
    origins: Origins,
    ctx: SolverContext,
    probes: Sequence[Mapping[str, Any]] | None = None,
    *,
    fit_origins: Origins | None = None,
    sample_size: int | None = 64,
    clip_predictions: bool = True,
) -> dict[str, Any]:
    """Run declarative counterfactual monotonicity probes on a fitted solver or streaming predictor.

    Each probe spec in ``probes`` (defaulting to ``ctx.task.probes``) has fields:
    ``name``, ``column``, ``delta``, ``target``, ``expected_sign`` (``+1 | -1 | 0``),
    optional ``horizons``, ``min_compliance`` (default ``0.8``), ``min_abs_delta``,
    ``max_abs_delta`` (for ``expected_sign == 0``), ``clip`` (``[lo, hi]``),
    ``min_fit_coverage``, and ``skip_if_inactive`` (default ``True``).

    Perturbs ``future_known(column, h)`` by ``+delta`` (holding all past and other future
    covariates fixed for time-varying controls; for episodic constant-in-segment treatments where
    ``future_known(col, h) == past(col, 0)`` within every well/segment and ``perturb_mode == "all"``,
    consistently perturbs both the segment's historical and future treatment column in a non-mutating
    view unless ``perturb_history=False`` is explicitly set) and reports response quantiles, physical
    sign compliance rate, and pass/fail verdicts.
    """

    task = ctx.task
    probe_list = tuple(probes) if probes is not None else tuple(task.probes)
    if not probe_list:
        return {
            "probes": [],
            "summary": {
                "total": 0,
                "passed": 0,
                "failed": 0,
                "skipped": 0,
                "all_passed": True,
                "failed_probes": [],
                "active_control_total": 0,
                "active_control_passed": 0,
                "active_control_failed": 0,
                "active_control_pass_rate": None,
                "invariance_total": 0,
                "invariance_passed": 0,
                "invariance_failed": 0,
                "invariance_pass_rate": None,
                "mean_compliance_rate": None,
                "active_control_mean_compliance_rate": None,
                "min_compliance_margin": None,
                "borderline_probes": [],
            },
        }

    labeled_origins = origins if origins.has_labels else None
    base_origins = origins.without_labels() if origins.has_labels else origins
    shared_idx = _deterministic_sample_indices(base_origins.size, sample_size)
    sampled_origins = base_origins.take(shared_idx)

    # Pass 1: validate probes, resolve skips, and group active probes that share the exact same
    # perturbation signature (column, delta, clip, allowed_h) so one forward pass scores all targets.
    planned: list[dict[str, Any]] = []
    pert_groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    pert_frame_cache: dict[tuple[str, float, tuple[float | None, float | None] | None], Frame] = {}
    all_active_picks: list[np.ndarray] = []

    for idx_probe, raw_spec in enumerate(probe_list):
        name = str(raw_spec.get("name") or f"probe_{idx_probe}")
        column = str(raw_spec["column"])
        delta = float(raw_spec["delta"])
        target = str(raw_spec["target"])
        expected_sign = int(raw_spec.get("expected_sign", 0))
        if expected_sign not in (-1, 0, 1):
            raise ValueError(f"probe {name!r}: expected_sign must be -1, 0, or 1, got {expected_sign}")
        probe_horizons = tuple(int(h) for h in (raw_spec.get("horizons") or task.horizons))
        min_compliance = float(raw_spec.get("min_compliance", 0.8))
        raw_min_abs = raw_spec.get("min_abs_delta")
        min_abs_delta = float(raw_min_abs) if raw_min_abs is not None else None
        raw_max_abs = raw_spec.get("max_abs_delta")
        max_abs_delta = float(raw_max_abs) if raw_max_abs is not None else None
        probe_clip = raw_spec.get("clip")
        skip_if_inactive = bool(raw_spec.get("skip_if_inactive", True))
        probe_sample = raw_spec.get("sample_size")
        eff_sample = int(probe_sample) if probe_sample is not None else sample_size
        perturb_mode = str(raw_spec.get("perturb_mode") or "all").strip().lower()
        if perturb_mode not in ("all", "step_1"):
            raise ValueError(f"probe {name!r}: perturb_mode must be 'all' or 'step_1', got {perturb_mode!r}")
        if perturb_mode == "step_1":
            allowed_h: frozenset[int] | None = frozenset({1})
        elif raw_spec.get("perturb_horizons") is not None:
            allowed_h = frozenset(int(h) for h in raw_spec["perturb_horizons"])
        elif not bool(raw_spec.get("perturb_all_horizons", True)):
            allowed_h = frozenset(probe_horizons)
        else:
            allowed_h = None
        interval_check = allowed_h is not None
        cond_col = raw_spec.get("condition_column")
        raw_zf_col = raw_spec.get("zero_floor_origin_col")
        zero_floor_col = str(raw_zf_col).strip() if raw_zf_col else None
        zero_floor_val = float(raw_spec.get("zero_floor_value", 0.0))
        zero_floor_eps = float(raw_spec.get("zero_floor_eps", _SIGN_EPS))

        base_entry: dict[str, Any] = {
            "name": name,
            "column": column,
            "target": target,
            "delta": delta,
            "expected_sign": expected_sign,
            "perturb_mode": perturb_mode,
            "min_compliance": min_compliance,
            "min_abs_delta": min_abs_delta,
            "max_abs_delta": max_abs_delta,
        }
        if cond_col:
            base_entry["condition_column"] = str(cond_col)
        if zero_floor_col:
            base_entry["zero_floor_origin_col"] = zero_floor_col

        if target not in task.target_names:
            planned.append({
                "skipped": {
                    **base_entry,
                    "status": "skipped_unknown_target",
                    "passed": None,
                    "reason": f"target {target!r} not in task targets",
                    "horizons": {},
                    "n_total": 0,
                }
            })
            continue

        # Validate future_known readability of column on base_origins.
        try:
            _ = base_origins.future_known(column, probe_horizons[0])
        except (KeyError, LeakageError) as exc:
            planned.append({
                "skipped": {
                    **base_entry,
                    "status": "skipped_unavailable",
                    "passed": None,
                    "reason": str(exc),
                    "horizons": {},
                    "n_total": 0,
                }
            })
            continue

        # Skip inactive sparse columns if fit coverage falls below threshold.
        if fit_origins is not None and skip_if_inactive:
            fit_stats = _fit_column_coverage(fit_origins, column, task)
            if fit_stats is not None:
                fit_cov, fit_std = fit_stats
                min_fit_cov = float(raw_spec.get("min_fit_coverage", task.min_coverage))
                if fit_cov < min_fit_cov or not math.isfinite(fit_std) or fit_std <= 1e-8:
                    planned.append({
                        "skipped": {
                            **base_entry,
                            "status": "skipped_inactive",
                            "passed": None,
                            "reason": f"fit_coverage={fit_cov:.4f} < {min_fit_cov:.4f} or zero variance",
                            "fit_coverage": fit_cov,
                            "horizons": {},
                            "n_total": 0,
                        }
                    })
                    continue

        # Evaluate optional origin condition filter and zero-floor column readability before sampling.
        try:
            cond_mask = _probe_condition_mask(base_origins, raw_spec)
            if zero_floor_col:
                _ = base_origins.past(zero_floor_col, 0)
        except (KeyError, LeakageError) as exc:
            planned.append({
                "skipped": {
                    **base_entry,
                    "status": "skipped_unavailable",
                    "passed": None,
                    "reason": str(exc),
                    "horizons": {},
                    "n_total": 0,
                }
            })
            continue

        perturb_fn = _make_perturb_fn(column, delta, probe_clip, allowed_h)
        clip_key = _normalize_clip_key(probe_clip)
        raw_pert_hist = raw_spec.get("perturb_history")
        if raw_pert_hist is None:
            perturb_history = _is_episodic_constant_treatment(base_origins, column, fit_origins, allowed_h)
        else:
            perturb_history = bool(raw_pert_hist) and (column in base_origins._frame.columns) and (allowed_h is None)
        base_entry["perturb_history"] = perturb_history
        pert_frame: Frame | None = None
        if perturb_history:
            pf_key = (column, delta, clip_key)
            pert_frame = pert_frame_cache.get(pf_key)
            if pert_frame is None:
                pert_frame = _make_perturbed_frame(base_origins._frame, column, delta, probe_clip)
                pert_frame_cache[pf_key] = pert_frame

        # On sparse-sensor stages (min_history_finite set), prefer origins where the probed
        # target's lag-0 observation is finite when the target is partially observed, so sparse
        # targets do not waste probe samples on offline timestamps.
        target_lag0_mask: np.ndarray | None = None
        if task.protocol.min_history_finite is not None and base_origins.size > 0:
            try:
                lag0_vals = base_origins.past(target, 0)
            except (KeyError, LeakageError):
                lag0_vals = None
            if lag0_vals is not None:
                lag0_fin = np.isfinite(lag0_vals)
                if np.any(lag0_fin) and not bool(np.all(lag0_fin)):
                    target_lag0_mask = lag0_fin

        # Reuse shared sample when unconditional and it already contains perturbable origins;
        # otherwise sample deterministically from condition-matching perturbable origins.
        sampled_pert = _apply_probe_perturbation(sampled_origins, perturb_fn, pert_frame=pert_frame)
        can_reuse_shared = (
            cond_mask is None
            and target_lag0_mask is None
            and eff_sample == sample_size
            and any(
                np.any(
                    _probe_horizon_valid_mask(
                        sampled_origins, sampled_pert, column, h, delta, interval_check=interval_check
                    )
                )
                for h in probe_horizons
            )
        )
        if can_reuse_shared:
            work_idx = shared_idx
            work_origins = sampled_origins
            perturbed_origins = sampled_pert
        else:
            full_pert = _apply_probe_perturbation(base_origins, perturb_fn, pert_frame=pert_frame)
            valid_any = np.zeros(base_origins.size, dtype=bool)
            for h in probe_horizons:
                valid_any |= _probe_horizon_valid_mask(
                    base_origins, full_pert, column, h, delta, interval_check=interval_check
                )
            if cond_mask is not None:
                valid_any &= cond_mask
            if target_lag0_mask is not None and np.any(valid_any & target_lag0_mask):
                valid_any &= target_lag0_mask
            valid_pos = np.flatnonzero(valid_any)
            if valid_pos.size == 0:
                planned.append({
                    "skipped": {
                        **base_entry,
                        "status": "skipped_no_valid_origins",
                        "passed": None,
                        "reason": "no valid perturbable origins matching condition on stage",
                        "horizons": {},
                        "n_total": 0,
                    }
                })
                continue
            work_idx = valid_pos[_deterministic_sample_indices(valid_pos.size, eff_sample)]
            work_origins = base_origins.take(work_idx)
            perturbed_origins = _apply_probe_perturbation(work_origins, perturb_fn, pert_frame=pert_frame)

        pert_key = (column, delta, clip_key, allowed_h, perturb_history)
        grp = pert_groups.get(pert_key)
        if grp is None:
            grp = {"perturb_fn": perturb_fn, "pert_frame": pert_frame, "picks": []}
            pert_groups[pert_key] = grp
        grp["picks"].append(work_idx)
        all_active_picks.append(work_idx)

        planned.append({
            "name": name,
            "column": column,
            "target": target,
            "delta": delta,
            "expected_sign": expected_sign,
            "probe_horizons": probe_horizons,
            "min_compliance": min_compliance,
            "min_abs_delta": min_abs_delta,
            "max_abs_delta": max_abs_delta,
            "interval_check": interval_check,
            "zero_floor_col": zero_floor_col,
            "zero_floor_val": zero_floor_val,
            "zero_floor_eps": zero_floor_eps,
            "base_entry": base_entry,
            "work_idx": work_idx,
            "work_origins": work_origins,
            "perturbed_origins": perturbed_origins,
            "pert_key": pert_key,
        })

    # Pass 2: evaluate unioned base origins once + each unique perturbation group once.
    base_union_idx: np.ndarray = np.empty(0, dtype=np.int64)
    base_union_preds: dict[str, np.ndarray] = {}
    pert_group_idx: dict[tuple[Any, ...], np.ndarray] = {}
    pert_group_preds: dict[tuple[Any, ...], dict[str, np.ndarray]] = {}

    if all_active_picks:
        base_union_idx = np.unique(np.concatenate(all_active_picks))
        eval_origins: list[Origins] = [base_origins.take(base_union_idx)]
        pert_keys_order = list(pert_groups.keys())
        for pkey in pert_keys_order:
            grp = pert_groups[pkey]
            u_idx = np.unique(np.concatenate(grp["picks"]))
            pert_group_idx[pkey] = u_idx
            eval_origins.append(
                _apply_probe_perturbation(
                    base_origins.take(u_idx), grp["perturb_fn"], pert_frame=grp["pert_frame"]
                )
            )

        eval_results = _predict_cells_many(predictor, eval_origins, ctx, clip=clip_predictions)
        base_union_preds = eval_results[0]
        for pkey, preds_map in zip(pert_keys_order, eval_results[1:], strict=True):
            pert_group_preds[pkey] = preds_map

    # Pass 3: score every probe in original order with identical output schema.
    results: list[dict[str, Any]] = []
    passed_count = 0
    failed_count = 0
    skipped_count = 0
    active_control_total = 0
    active_control_passed = 0
    active_control_failed = 0
    invariance_total = 0
    invariance_passed = 0
    invariance_failed = 0
    failed_names: list[str] = []

    for plan in planned:
        if "skipped" in plan:
            skipped_count += 1
            results.append(plan["skipped"])
            continue

        name = plan["name"]
        column = plan["column"]
        target = plan["target"]
        delta = plan["delta"]
        expected_sign = plan["expected_sign"]
        probe_horizons = plan["probe_horizons"]
        min_compliance = plan["min_compliance"]
        min_abs_delta = plan["min_abs_delta"]
        max_abs_delta = plan["max_abs_delta"]
        interval_check = plan["interval_check"]
        zero_floor_col = plan["zero_floor_col"]
        zero_floor_val = plan["zero_floor_val"]
        zero_floor_eps = plan["zero_floor_eps"]
        use_zero_floor = zero_floor_col is not None and expected_sign == -1
        base_entry = plan["base_entry"]
        work_idx = plan["work_idx"]
        work_origins = plan["work_origins"]
        work_label_origins = labeled_origins.take(work_idx) if labeled_origins is not None else work_origins
        perturbed_origins = plan["perturbed_origins"]
        pert_key = plan["pert_key"]

        base_pos = np.searchsorted(base_union_idx, work_idx)
        pert_pos = np.searchsorted(pert_group_idx[pert_key], work_idx)
        base_preds = {k: v[base_pos] for k, v in base_union_preds.items()}
        pert_preds = {k: v[pert_pos] for k, v in pert_group_preds[pert_key].items()}

        zf_lag0 = work_origins.past(zero_floor_col, 0) if use_zero_floor and zero_floor_col else None
        past_col = task.future_pairings.get(column, column)
        past_lag0: np.ndarray | None = None
        if past_col in work_origins._frame.columns:
            try:
                past_lag0 = work_origins.past(past_col, 0)
            except (KeyError, LeakageError):
                past_lag0 = None

        horizon_reports: dict[int, dict[str, Any]] = {}
        all_dy: list[np.ndarray] = []
        all_zf: list[np.ndarray] = []
        all_yt: list[np.ndarray] = []
        all_yt_available = use_zero_floor
        active_verdicts: list[bool] = []
        total_valid_pert = 0
        total_past_missing = 0
        total_exog_active_pert = 0
        eff_zf_eps = max(float(zero_floor_eps), 0.0)
        for h in probe_horizons:
            cell_key = f"{target}@{h}"
            if cell_key not in base_preds:
                continue
            y_base = base_preds[cell_key]
            y_pert = pert_preds[cell_key]
            valid_pert = _probe_horizon_valid_mask(
                work_origins, perturbed_origins, column, h, delta, interval_check=interval_check
            )
            n_valid_pert = int(np.count_nonzero(valid_pert))
            if past_lag0 is not None and n_valid_pert > 0:
                n_past_miss = int(np.count_nonzero(~np.isfinite(past_lag0[valid_pert])))
                h_past_missing_share: float | None = float(n_past_miss) / float(n_valid_pert)
                total_valid_pert += n_valid_pert
                total_past_missing += n_past_miss
            else:
                h_past_missing_share = None
            raw_yt = _exogenous_probe_label(work_label_origins, target, h) if use_zero_floor else None
            if use_zero_floor and raw_yt is None:
                all_yt_available = False
            h_exog_active_n = 0
            if use_zero_floor and zf_lag0 is not None and n_valid_pert > 0:
                s0_p = np.asarray(zf_lag0[valid_pert], dtype=np.float64)
                s0_p_valid = np.isfinite(s0_p)
                origin_floor_p = s0_p_valid & (s0_p <= zero_floor_val + eff_zf_eps)
                if raw_yt is not None:
                    yt_p = np.asarray(raw_yt[valid_pert], dtype=np.float64)
                    yt_p_valid = np.isfinite(yt_p)
                    target_floor_p = yt_p_valid & (yt_p <= zero_floor_val + eff_zf_eps)
                else:
                    yt_p_valid = np.ones(s0_p.shape, dtype=bool)
                    target_floor_p = np.zeros(s0_p.shape, dtype=bool)
                h_exog_active_n = int(np.count_nonzero(s0_p_valid & yt_p_valid & (~(origin_floor_p | target_floor_p))))
                total_exog_active_pert += h_exog_active_n
            valid = valid_pert & np.isfinite(y_base) & np.isfinite(y_pert)
            dy = y_pert[valid] - y_base[valid]
            zf_h = zf_lag0[valid] if zf_lag0 is not None else None
            yt_h = raw_yt[valid] if (use_zero_floor and raw_yt is not None) else None
            h_rep = _evaluate_probe_deltas(
                dy,
                expected_sign=expected_sign,
                min_compliance=min_compliance,
                min_abs_delta=min_abs_delta,
                max_abs_delta=max_abs_delta,
                eligible_count=work_origins.size,
                zero_floor_origin_values=zf_h,
                zero_floor_target_values=yt_h,
                zero_floor_value=zero_floor_val,
                zero_floor_eps=zero_floor_eps,
            )
            if use_zero_floor and h_exog_active_n > 0 and int(h_rep.get("active_n", 0)) == 0:
                h_rep["passed"] = False
                h_rep["compliance_rate"] = 0.0
                h_rep["reason"] = (
                    "zero_floor_violation_and_missing_active_predictions"
                    if int(h_rep.get("zero_floor_violations", 0)) > 0
                    else "missing_active_predictions"
                )
            h_rep["past_missing_share"] = h_past_missing_share
            horizon_reports[h] = h_rep
            if dy.size > 0:
                all_dy.append(dy)
                if zf_h is not None:
                    all_zf.append(zf_h)
                    if yt_h is not None:
                        all_yt.append(yt_h)
                if not (
                    use_zero_floor
                    and int(h_rep.get("active_n", 0)) == 0
                    and int(h_rep.get("zero_floor_n", 0)) == 0
                    and h_exog_active_n == 0
                ):
                    active_verdicts.append(bool(h_rep["passed"]))

        past_missing_share: float | None = (
            float(total_past_missing) / float(total_valid_pert)
            if (past_lag0 is not None and total_valid_pert > 0)
            else None
        )
        sparse_past_hint = _sparse_past_diagnostic_hint(past_col, column, past_missing_share)

        combined_dy = np.concatenate(all_dy) if all_dy else np.empty(0, dtype=np.float64)
        combined_zf = np.concatenate(all_zf) if (zf_lag0 is not None and all_zf) else None
        combined_yt = np.concatenate(all_yt) if (all_yt_available and all_yt) else None
        overall_stats = _evaluate_probe_deltas(
            combined_dy,
            expected_sign=expected_sign,
            min_compliance=min_compliance,
            min_abs_delta=min_abs_delta,
            max_abs_delta=max_abs_delta,
            eligible_count=work_origins.size * len(horizon_reports),
            zero_floor_origin_values=combined_zf,
            zero_floor_target_values=combined_yt,
            zero_floor_value=zero_floor_val,
            zero_floor_eps=zero_floor_eps,
        )
        if not active_verdicts:
            skipped_count += 1
            results.append({
                **base_entry,
                **overall_stats,
                "past_missing_share": past_missing_share,
                **({"diagnostic_hint": sparse_past_hint} if sparse_past_hint is not None else {}),
                "n_total": 0,
                "status": "skipped_no_valid_origins",
                "passed": None,
                "reason": "no valid origins across probed horizons",
                "horizons": horizon_reports,
            })
            continue

        if (
            use_zero_floor
            and total_exog_active_pert == 0
            and int(overall_stats.get("active_n", 0)) == 0
            and int(overall_stats.get("zero_floor_violations", 0)) == 0
        ):
            skipped_count += 1
            results.append({
                **base_entry,
                **overall_stats,
                "past_missing_share": past_missing_share,
                **({"diagnostic_hint": sparse_past_hint} if sparse_past_hint is not None else {}),
                "n_total": int(combined_dy.size),
                "status": "skipped_no_valid_origins",
                "passed": None,
                "reason": "no active origins above zero floor",
                "horizons": horizon_reports,
            })
            continue

        if use_zero_floor and total_exog_active_pert > 0 and int(overall_stats.get("active_n", 0)) == 0:
            overall_stats["passed"] = False
            overall_stats["compliance_rate"] = 0.0
            overall_stats["reason"] = (
                "zero_floor_violation_and_missing_active_predictions"
                if int(overall_stats.get("zero_floor_violations", 0)) > 0
                else "missing_active_predictions"
            )

        bad_h_reasons: dict[str, str] = {}
        if expected_sign == 0:
            probe_passed = all(active_verdicts)
            bad_h = [str(h) for h, rep in sorted(horizon_reports.items()) if rep["n"] > 0 and not rep["passed"]]
            for h_str in bad_h:
                h_rep_b = horizon_reports[int(h_str)]
                bad_h_reasons[h_str] = str(h_rep_b.get("reason") or "below_min_compliance")
        else:
            opp_or_weak_h: list[str] = []
            for h, rep in sorted(horizon_reports.items()):
                if rep["n"] <= 0:
                    continue
                if use_zero_floor:
                    if int(rep.get("zero_floor_violations", 0)) > 0:
                        opp_or_weak_h.append(str(h))
                        bad_h_reasons[str(h)] = str(rep.get("reason") or "zero_floor_violation")
                        continue
                    if rep.get("reason") == "missing_active_predictions":
                        opp_or_weak_h.append(str(h))
                        bad_h_reasons[str(h)] = "missing_active_predictions"
                        continue
                    if int(rep.get("active_n", 0)) == 0:
                        continue
                    h_med = float(rep["active_median_delta"])
                    h_mean = float(rep["active_mean_delta"])
                else:
                    h_med = float(rep["median_delta"])
                    h_mean = float(rep["mean_delta"])
                if (
                    expected_sign * h_med < -_SIGN_EPS
                    or expected_sign * h_mean < -_SIGN_EPS
                    or (
                        not rep["passed"]
                        and (
                            float(rep["compliance_rate"]) <= min(0.5, min_compliance)
                            or expected_sign * h_mean <= _SIGN_EPS
                        )
                    )
                ):
                    opp_or_weak_h.append(str(h))
                    h_r = str(rep.get("reason") or "")
                    bad_h_reasons[str(h)] = h_r if h_r not in ("", "ok") else "below_min_compliance"
            if not bool(overall_stats["passed"]):
                probe_passed = False
            elif expected_sign != 0 and (
                not math.isfinite(float(overall_stats.get("strict_sign_rate", 0.0)))
                or float(overall_stats.get("strict_sign_rate", 0.0)) <= 0.0
            ):
                # Close blind-model loophole: a zero-response predictor (dy == 0 everywhere)
                # must never pass an active directional probe even if min_abs_delta == 0.0.
                probe_passed = False
                overall_stats["passed"] = False
                overall_stats["reason"] = "zero_directional_response"
            else:
                probe_passed = not opp_or_weak_h
            bad_h = (
                opp_or_weak_h
                if opp_or_weak_h
                else [
                    str(h)
                    for h, rep in sorted(horizon_reports.items())
                    if rep["n"] > 0
                    and not rep["passed"]
                    and not (
                        use_zero_floor
                        and int(rep.get("active_n", 0)) == 0
                        and int(rep.get("zero_floor_n", 0)) == 0
                        and rep.get("reason") == "no_valid_origins"
                    )
                ]
            )
            for h_str in bad_h:
                if h_str not in bad_h_reasons:
                    h_r = str(horizon_reports[int(h_str)].get("reason") or "")
                    bad_h_reasons[h_str] = h_r if h_r not in ("", "ok") else "below_min_compliance"

        if probe_passed:
            passed_count += 1
            status = "passed"
            reason = "ok"
            bad_h_reasons = {}
        else:
            failed_count += 1
            failed_names.append(name)
            status = "failed"
            has_zf_viol = use_zero_floor and (
                int(overall_stats.get("zero_floor_violations", 0)) > 0
                or any("zero_floor_violation" in r for r in bad_h_reasons.values())
            )
            if has_zf_viol:
                has_comp_fail = (
                    (not bool(overall_stats["passed"]) and overall_stats.get("reason") != "zero_floor_violation")
                    or any(
                        ("below_min_compliance" in r or "missing_active_predictions" in r)
                        for r in bad_h_reasons.values()
                    )
                )
                base_r = "zero_floor_violation_and_below_min_compliance" if has_comp_fail else "zero_floor_violation"
                reason = f"{base_r}:horizons:{','.join(bad_h)}" if bad_h else base_r
            elif overall_stats.get("reason") == "missing_active_predictions":
                reason = "missing_active_predictions"
            elif bad_h:
                distinct_non_default = {
                    r for r in bad_h_reasons.values() if r not in ("", "ok", "below_min_compliance")
                }
                if distinct_non_default:
                    tagged = ",".join(f"{h_str}({bad_h_reasons[h_str]})" for h_str in bad_h)
                    reason = f"failed_horizons:{tagged}"
                else:
                    reason = "failed_horizons:" + ",".join(bad_h)
            else:
                reason = str(overall_stats.get("reason") or "below_min_compliance")

        if expected_sign != 0:
            active_control_total += 1
            if probe_passed:
                active_control_passed += 1
            else:
                active_control_failed += 1
        else:
            invariance_total += 1
            if probe_passed:
                invariance_passed += 1
            else:
                invariance_failed += 1

        comp_val = float(overall_stats["compliance_rate"])
        is_marginal = probe_passed and (
            (math.isfinite(comp_val) and comp_val < min(1.0, min_compliance + 0.05))
            or any(rep["n"] > 0 and not rep["passed"] for rep in horizon_reports.values())
        )
        hint = sparse_past_hint if ((not probe_passed) or is_marginal) else None

        results.append({
            **base_entry,
            **overall_stats,
            "past_missing_share": past_missing_share,
            **({"diagnostic_hint": hint} if hint is not None else {}),
            **({"failed_horizon_reasons": dict(bad_h_reasons)} if bad_h_reasons else {}),
            "n_total": int(combined_dy.size),
            "status": status,
            "passed": bool(probe_passed),
            "reason": reason,
            "horizons": horizon_reports,
        })

    active_control_pass_rate = (
        None
        if active_control_total == 0
        else round(float(active_control_passed) / float(active_control_total), 4)
    )
    invariance_pass_rate = (
        None
        if invariance_total == 0
        else round(float(invariance_passed) / float(invariance_total), 4)
    )
    margin_summary = summarize_probe_compliance_margins({"probes": results})
    return {
        "probes": results,
        "summary": {
            "total": len(results),
            "passed": passed_count,
            "failed": failed_count,
            "skipped": skipped_count,
            "all_passed": failed_count == 0,
            "failed_probes": failed_names,
            "active_control_total": active_control_total,
            "active_control_passed": active_control_passed,
            "active_control_failed": active_control_failed,
            "active_control_pass_rate": active_control_pass_rate,
            "invariance_total": invariance_total,
            "invariance_passed": invariance_passed,
            "invariance_failed": invariance_failed,
            "invariance_pass_rate": invariance_pass_rate,
            "mean_compliance_rate": margin_summary["mean_compliance_rate"],
            "active_control_mean_compliance_rate": margin_summary["active_control_mean_compliance_rate"],
            "min_compliance_margin": margin_summary["min_margin"],
            "borderline_probes": margin_summary["borderline_probes"],
        },
    }


def _finite_unit_probe_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        return max(0.0, min(1.0, float(value)))
    return None


def _finite_probe_int(value: Any) -> int | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        return int(value)
    return None


def summarize_probe_compliance_margins(
    probe_results: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
    *,
    borderline_hi: float = 0.95,
    borderline_lo: float = 0.80,
    margin_warn: float = 0.05,
    task_groups: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Summarize per-probe continuous compliance rates, pass-threshold margins, and group AC denominators.

    Accepts any of three domain-agnostic shapes:
    1. A single ``run_counterfactual_probe`` report ``{"probes": [...], "summary": {...}}``;
    2. A sequence of individual probe result mappings ``[{...}, ...]``;
    3. A per-task mapping ``{task_id: report_or_summary}`` (optionally paired with ``task_groups``).

    Flags passing probes sitting precariously in ``[borderline_lo, borderline_hi)`` or within
    ``margin_warn`` above ``min_compliance`` as ``borderline_probes`` before they flip across splits,
    and reports exact per-group active-control probe denominators in ``group_active_control_counts``.
    """

    eff_lo = max(0.0, min(1.0, float(borderline_lo)))
    eff_hi = max(eff_lo, min(1.0, float(borderline_hi)))
    eff_warn = max(0.0, float(margin_warn))

    per_probe: list[dict[str, Any]] = []
    borderline_probes: list[dict[str, Any]] = []
    task_ac_counts: dict[str, int] = {}
    group_ac_counts: dict[str, int] = {}
    active_control_total = 0

    def _record_probe_items(
        items: Sequence[Any],
        *,
        task_id: str | None = None,
        group: str = "",
    ) -> int:
        nonlocal active_control_total
        local_ac = 0
        for idx, item in enumerate(items):
            if not isinstance(item, Mapping):
                continue
            status = str(item.get("status") or "").strip().lower()
            if status.startswith("skipped"):
                continue
            raw_passed = item.get("passed")
            if raw_passed is None and "compliance_rate" not in item and "active_compliance_rate" not in item:
                continue
            comp = _finite_unit_probe_float(item.get("compliance_rate"))
            if comp is None:
                comp = _finite_unit_probe_float(item.get("active_compliance_rate"))
            min_comp = _finite_unit_probe_float(item.get("min_compliance"))
            eff_min_comp = 0.8 if min_comp is None else min_comp
            if raw_passed is None:
                passed = bool(comp is not None and comp + _SIGN_EPS >= eff_min_comp)
            else:
                passed = bool(raw_passed)
            raw_sign = _finite_probe_int(item.get("expected_sign"))
            exp_sign = 0 if raw_sign is None else raw_sign
            is_ac = exp_sign != 0
            if is_ac:
                local_ac += 1
                active_control_total += 1
            margin: float | None = round(comp - eff_min_comp, 4) if comp is not None else None
            at_ceiling = bool(passed and comp is not None and comp >= 1.0 - _SIGN_EPS)
            ceiling_saturated = bool(at_ceiling and eff_min_comp >= 1.0 - _SIGN_EPS)
            is_borderline = bool(
                passed
                and comp is not None
                and not at_ceiling
                and (
                    (eff_lo - _SIGN_EPS <= comp < eff_hi - _SIGN_EPS)
                    or (margin is not None and -_SIGN_EPS <= margin < eff_warn - _SIGN_EPS)
                )
            )
            fallback_name = f"{item.get('column', '')}->{item.get('target', '')}".strip("->")
            name = str(item.get("name") or fallback_name or f"probe_{idx}")
            item_grp = group or str(item.get("group") or "").strip()
            entry: dict[str, Any] = {
                "name": name,
                **({"task": task_id} if task_id is not None else {}),
                **({"group": item_grp} if item_grp else {}),
                "expected_sign": exp_sign,
                "is_active_control": is_ac,
                "passed": passed,
                "compliance_rate": round(comp, 4) if comp is not None else None,
                "min_compliance": round(eff_min_comp, 4),
                "margin": margin,
                "borderline": is_borderline,
                "ceiling_saturated": ceiling_saturated,
            }
            per_probe.append(entry)
            if is_borderline:
                borderline_probes.append(entry)
            if is_ac and task_id is None and item_grp:
                group_ac_counts[item_grp] = group_ac_counts.get(item_grp, 0) + 1
        return local_ac

    if isinstance(probe_results, Sequence) and not isinstance(probe_results, (str, bytes)):
        _record_probe_items(probe_results)
    elif isinstance(probe_results, Mapping):
        raw_probes = probe_results.get("probes")
        is_single_report = isinstance(raw_probes, Sequence) and not isinstance(raw_probes, (str, bytes))
        if is_single_report:
            grp = str(probe_results.get("group") or "").strip()
            seen_ac = _record_probe_items(raw_probes, group=grp)
            if seen_ac == 0:
                summary = probe_results.get("summary") if isinstance(probe_results.get("summary"), Mapping) else None
                ac_tot = _finite_probe_int(probe_results.get("active_control_total"))
                if ac_tot is None and summary is not None:
                    ac_tot = _finite_probe_int(summary.get("active_control_total"))
                if ac_tot is not None and ac_tot > 0:
                    active_control_total += ac_tot
                    if grp:
                        group_ac_counts[grp] = group_ac_counts.get(grp, 0) + ac_tot
        else:
            for raw_tid, raw_entry in sorted(probe_results.items(), key=lambda kv: str(kv[0])):
                tid = str(raw_tid)
                if not isinstance(raw_entry, Mapping):
                    continue
                grp = (
                    str(task_groups[tid]).strip()
                    if (task_groups is not None and tid in task_groups)
                    else str(raw_entry.get("group") or "").strip()
                )
                entry_probes = raw_entry.get("probes")
                if entry_probes is None and isinstance(raw_entry.get("summary"), Mapping):
                    entry_probes = raw_entry["summary"].get("probes")
                if isinstance(entry_probes, Sequence) and not isinstance(entry_probes, (str, bytes)):
                    task_ac = _record_probe_items(entry_probes, task_id=tid, group=grp)
                else:
                    summary = raw_entry.get("summary") if isinstance(raw_entry.get("summary"), Mapping) else None
                    ac_tot = _finite_probe_int(raw_entry.get("active_control_total"))
                    if ac_tot is None and summary is not None:
                        ac_tot = _finite_probe_int(summary.get("active_control_total"))
                    task_ac = max(0, ac_tot) if ac_tot is not None else 0
                    active_control_total += task_ac
                if task_ac > 0:
                    task_ac_counts[tid] = task_ac
                    if grp:
                        group_ac_counts[grp] = group_ac_counts.get(grp, 0) + task_ac

    all_comp = [float(p["compliance_rate"]) for p in per_probe if p["compliance_rate"] is not None]
    ac_comp = [
        float(p["compliance_rate"])
        for p in per_probe
        if p["is_active_control"] and p["compliance_rate"] is not None
    ]
    all_margins = [
        float(p["margin"])
        for p in per_probe
        if p["margin"] is not None and not p.get("ceiling_saturated")
    ]
    passing_margins = [
        float(p["margin"])
        for p in per_probe
        if p["passed"] and p["margin"] is not None and not p.get("ceiling_saturated")
    ]
    ac_margins = [
        float(p["margin"])
        for p in per_probe
        if p["is_active_control"] and p["margin"] is not None and not p.get("ceiling_saturated")
    ]
    borderline_probes.sort(
        key=lambda p: (
            0 if p["is_active_control"] else 1,
            float(p["margin"]) if p["margin"] is not None else math.inf,
            float(p["compliance_rate"]) if p["compliance_rate"] is not None else math.inf,
            str(p.get("task") or ""),
            str(p["name"]),
        )
    )
    min_margin_val = round(min(all_margins), 4) if all_margins else None
    min_passing_margin_val = round(min(passing_margins), 4) if passing_margins else None
    return {
        "evaluated": len(per_probe),
        "active_control_count": active_control_total,
        "group_active_control_counts": dict(sorted(group_ac_counts.items())),
        "task_active_control_counts": dict(sorted(task_ac_counts.items())),
        "mean_compliance_rate": round(sum(all_comp) / len(all_comp), 4) if all_comp else None,
        "active_control_mean_compliance_rate": round(sum(ac_comp) / len(ac_comp), 4) if ac_comp else None,
        "min_compliance_rate": round(min(all_comp), 4) if all_comp else None,
        "min_margin": min_margin_val,
        "min_compliance_margin": min_margin_val,
        "min_passing_compliance_margin": min_passing_margin_val,
        "active_control_min_margin": round(min(ac_margins), 4) if ac_margins else None,
        "borderline_count": len(borderline_probes),
        "borderline_probes": borderline_probes,
        "per_probe": per_probe,
    }


def _evaluation_from_predictions(
    stage: StageData,
    clipped_preds: Mapping[str, np.ndarray],
    raw_preds: Mapping[str, np.ndarray],
    *,
    genome: Genome,
) -> Evaluation:
    rows = []
    raw_rows = []
    clipped_counts = []
    for cell in stage.cells:
        raw = raw_preds[cell.key]
        bounded = clipped_preds[cell.key]
        raw_rows.append(raw)
        rows.append(bounded)
        clipped_counts.append(int(np.sum(np.isfinite(raw) & (bounded != raw))))
    return Evaluation(
        genome,
        stage,
        np.stack(rows),
        np.array(clipped_counts, dtype=np.int64),
        raw_predicted=np.stack(raw_rows),
    )


def _compare_cell_lists(
    full_cells: Sequence[Mapping[str, Any]],
    stale_cells: Sequence[Mapping[str, Any]],
    base_cells: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for f_row, s_row, b_row in zip(full_cells, stale_cells, base_cells, strict=True):
        f_rmse = float(f_row["rmse"])
        s_rmse = float(s_row["rmse"])
        b_rmse = float(b_row["rmse"])
        f_skill = float(f_row["skill"])
        s_skill = float(s_row["skill"])
        rmse_inc = s_rmse - f_rmse if (math.isfinite(f_rmse) and math.isfinite(s_rmse)) else float("nan")
        rel_inc = (rmse_inc / f_rmse) if (math.isfinite(rmse_inc) and f_rmse > 1e-12) else float("nan")
        skill_drop = f_skill - s_skill if (math.isfinite(f_skill) and math.isfinite(s_skill)) else float("nan")
        rows.append({
            "cell": f_row["cell"],
            "n": int(f_row["n"]),
            "eligible": int(f_row["eligible"]),
            "full_rmse": f_rmse,
            "stale_rmse": s_rmse,
            "baseline_rmse": b_rmse,
            "rmse_increase": float(rmse_inc),
            "relative_rmse_increase": float(rel_inc),
            "full_skill": f_skill,
            "stale_skill": s_skill,
            "skill_drop": float(skill_drop),
            "baseline_eval_rmse": float(b_row["rmse"]),
            "baseline_eval_skill": float(b_row["skill"]),
        })
    return rows


def evaluate_stale_future(
    predictor: Any,
    stage: StageData,
    ctx: SolverContext,
    *,
    full_evaluation: Evaluation | None = None,
    baseline_evaluation: Evaluation | None = None,
    stale_roles: Sequence[str] = ("action",),
    stale_columns: Sequence[str] | None = None,
    strata: np.ndarray | Mapping[str, np.ndarray] | None = None,
    labels: Mapping[Any, str] | None = None,
    genome: Genome | None = None,
) -> dict[str, Any]:
    """Re-evaluate a solver/predictor with selected known-future roles replaced by yesterday's schedule.

    Replaces ``future_known(col, h)`` for ``stale_roles`` (default ``("action",)``) with
    ``x(t + h - season_steps)`` while keeping other known-future roles intact. Reports
    overall and per-stratum (e.g. ``override`` vs ``routine``) degradation relative to
    full known-future and comparison against a past-only baseline.
    """

    eff_genome = (
        full_evaluation.genome
        if full_evaluation is not None
        else (genome if genome is not None else Genome("probe_predictor@1", {}))
    )
    if full_evaluation is None:
        full_clip, full_raw = _predict_cells(predictor, stage.origins.without_labels(), ctx, clip=True)
        full_eval = _evaluation_from_predictions(stage, full_clip, full_raw, genome=eff_genome)
    else:
        full_eval = full_evaluation

    stale_origins = stage.origins.without_labels().with_stale_future(
        ctx.task.season_steps,
        roles=stale_roles,
        columns=stale_columns,
    )
    stale_clip, stale_raw = _predict_cells(predictor, stale_origins, ctx, clip=True)
    stale_eval = _evaluation_from_predictions(stage, stale_clip, stale_raw, genome=eff_genome)

    if baseline_evaluation is None:
        base_eval = Evaluation(
            Genome("naive_baseline@1", {}),
            stage,
            stage.baseline.copy(),
            np.zeros(len(stage.cells), dtype=np.int64),
        )
    else:
        base_eval = baseline_evaluation

    full_score = float(full_eval.score())
    stale_score = float(stale_eval.score())
    base_score = float(base_eval.score())
    overall_cells = _compare_cell_lists(full_eval.cells(), stale_eval.cells(), base_eval.cells())

    full_strata = evaluate_strata(full_eval, strata=strata, labels=labels)
    stale_strata = evaluate_strata(stale_eval, strata=strata, labels=labels)
    base_strata = evaluate_strata(base_eval, strata=strata, labels=labels)

    strata_summary: dict[str, dict[str, Any]] = {}
    for name, f_st in full_strata["strata"].items():
        s_st = stale_strata["strata"][name]
        b_st = base_strata["strata"][name]
        f_sc = float(f_st["score"])
        s_sc = float(s_st["score"])
        b_sc = float(b_st["score"])
        strata_summary[name] = {
            "origins": int(f_st["origins"]),
            "n": int(f_st["n"]),
            "eligible": int(f_st["eligible"]),
            "full_score": f_sc,
            "stale_score": s_sc,
            "baseline_score": b_sc,
            "score_drop": float(f_sc - s_sc) if (math.isfinite(f_sc) and math.isfinite(s_sc)) else float("nan"),
            "full_vs_baseline": float(f_sc - b_sc) if (math.isfinite(f_sc) and math.isfinite(b_sc)) else float("nan"),
            "stale_vs_baseline": float(s_sc - b_sc) if (math.isfinite(s_sc) and math.isfinite(b_sc)) else float("nan"),
            "cells": _compare_cell_lists(f_st["cells"], s_st["cells"], b_st["cells"]),
        }

    return {
        "stale_roles": list(stale_roles),
        "stale_columns": list(stale_columns) if stale_columns is not None else None,
        "season_steps": int(ctx.task.season_steps),
        "full": {"score": full_score, "cells": full_eval.cells()},
        "stale": {"score": stale_score, "cells": stale_eval.cells()},
        "baseline": {"score": base_score, "cells": base_eval.cells()},
        "degradation": {
            "score_drop": float(full_score - stale_score),
            "cells": overall_cells,
        },
        "vs_baseline": {
            "full_minus_baseline": float(full_score - base_score),
            "stale_minus_baseline": float(stale_score - base_score),
        },
        "has_strata": bool(full_strata["has_strata"]),
        "strata": strata_summary,
    }


def evaluate_future_ablation(
    predictor: Any,
    stage: StageData,
    ctx: SolverContext,
    override: Callable[[str, int, np.ndarray], np.ndarray] | Mapping[str, Any],
    *,
    full_evaluation: Evaluation | None = None,
    baseline_evaluation: Evaluation | None = None,
    strata: np.ndarray | Mapping[str, np.ndarray] | None = None,
    labels: Mapping[Any, str] | None = None,
    genome: Genome | None = None,
    ablation_name: str = "ablated",
) -> dict[str, Any]:
    """Re-evaluate a solver/predictor under a declarative ``Origins.with_future_override`` ablation.

    Reports overall and per-stratum score degradation relative to full known-future and comparison
    against a past-only baseline.
    """

    eff_genome = (
        full_evaluation.genome
        if full_evaluation is not None
        else (genome if genome is not None else Genome("probe_predictor@1", {}))
    )
    if full_evaluation is None:
        full_clip, full_raw = _predict_cells(predictor, stage.origins.without_labels(), ctx, clip=True)
        full_eval = _evaluation_from_predictions(stage, full_clip, full_raw, genome=eff_genome)
    else:
        full_eval = full_evaluation

    ablated_origins = stage.origins.without_labels().with_future_override(override)
    ablated_clip, ablated_raw = _predict_cells(predictor, ablated_origins, ctx, clip=True)
    ablated_eval = _evaluation_from_predictions(stage, ablated_clip, ablated_raw, genome=eff_genome)

    if baseline_evaluation is None:
        base_eval = Evaluation(
            Genome("naive_baseline@1", {}),
            stage,
            stage.baseline.copy(),
            np.zeros(len(stage.cells), dtype=np.int64),
        )
    else:
        base_eval = baseline_evaluation

    full_score = float(full_eval.score())
    ablated_score = float(ablated_eval.score())
    base_score = float(base_eval.score())
    overall_cells = _compare_cell_lists(full_eval.cells(), ablated_eval.cells(), base_eval.cells())

    full_strata = evaluate_strata(full_eval, strata=strata, labels=labels)
    ablated_strata = evaluate_strata(ablated_eval, strata=strata, labels=labels)
    base_strata = evaluate_strata(base_eval, strata=strata, labels=labels)

    strata_summary: dict[str, dict[str, Any]] = {}
    for name, f_st in full_strata["strata"].items():
        a_st = ablated_strata["strata"][name]
        b_st = base_strata["strata"][name]
        f_sc = float(f_st["score"])
        a_sc = float(a_st["score"])
        b_sc = float(b_st["score"])
        strata_summary[name] = {
            "origins": int(f_st["origins"]),
            "n": int(f_st["n"]),
            "eligible": int(f_st["eligible"]),
            "full_score": f_sc,
            "ablated_score": a_sc,
            "baseline_score": b_sc,
            "score_drop": float(f_sc - a_sc) if (math.isfinite(f_sc) and math.isfinite(a_sc)) else float("nan"),
            "full_vs_baseline": float(f_sc - b_sc) if (math.isfinite(f_sc) and math.isfinite(b_sc)) else float("nan"),
            "ablated_vs_baseline": (
                float(a_sc - b_sc) if (math.isfinite(a_sc) and math.isfinite(b_sc)) else float("nan")
            ),
            "cells": _compare_cell_lists(f_st["cells"], a_st["cells"], b_st["cells"]),
        }

    return {
        "ablation": str(ablation_name),
        "full": {"score": full_score, "cells": full_eval.cells()},
        "ablated": {"score": ablated_score, "cells": ablated_eval.cells()},
        "baseline": {"score": base_score, "cells": base_eval.cells()},
        "degradation": {
            "score_drop": float(full_score - ablated_score),
            "cells": overall_cells,
        },
        "vs_baseline": {
            "full_minus_baseline": float(full_score - base_score),
            "ablated_minus_baseline": float(ablated_score - base_score),
        },
        "has_strata": bool(full_strata["has_strata"]),
        "strata": strata_summary,
    }


def evaluation_horizon_slices(
    evaluation: Evaluation,
    *,
    extra_columns: Sequence[str] = (),
    subset: np.ndarray | None = None,
) -> dict[int, dict[str, dict[str, np.ndarray]]]:
    """Slice ``evaluation`` by horizon, exposing clipped/raw predictions, labels, and baselines.

    ``extra_columns`` reads additional non-target observed series at ``t + h`` via
    ``evaluation.stage.origins.label(col, h)`` (for reconstructing and scoring secondary states).
    """

    stage = evaluation.stage
    raw_pred = evaluation.raw_predicted if evaluation.raw_predicted is not None else evaluation.predicted
    horizons = sorted({cell.horizon for cell in stage.cells})
    cell_index = {cell.key: pos for pos, cell in enumerate(stage.cells)}
    targets = list(dict.fromkeys(cell.target for cell in stage.cells))

    out: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    for h in horizons:
        h_positions = [cell_index[f"{t}@{h}"] for t in targets if f"{t}@{h}" in cell_index]
        is_2d_bool = subset is not None and subset.ndim == 2 and subset.dtype == bool
        if subset is None:
            sel: slice | np.ndarray = slice(None)
        elif subset.ndim == 1:
            sel = subset
        elif subset.ndim == 2:
            if is_2d_bool:
                # Union across targets at horizon h preserves exact row alignment for symmetric
                # strata masks while safely supporting asymmetric per-cell masks (e.g. cell_eligible).
                sel = np.any(subset[h_positions], axis=0) if h_positions else np.zeros(subset.shape[1], dtype=bool)
            else:
                sel = subset[h_positions[0]] if h_positions else np.empty(0, dtype=np.int64)
        else:
            raise ValueError(f"subset must be 1D or 2D, got {subset.ndim}D")

        pred_h: dict[str, np.ndarray] = {}
        raw_h: dict[str, np.ndarray] = {}
        obs_h: dict[str, np.ndarray] = {}
        base_h: dict[str, np.ndarray] = {}
        for t in targets:
            pos = cell_index.get(f"{t}@{h}")
            if pos is None:
                continue
            p_arr = evaluation.predicted[pos, sel]
            r_arr = raw_pred[pos, sel]
            o_arr = stage.observed[pos, sel]
            b_arr = stage.baseline[pos, sel]
            if is_2d_bool:
                assert subset is not None
                keep_t = subset[pos, sel]
                if not bool(np.all(keep_t)):
                    p_arr = np.where(keep_t, p_arr, np.nan)
                    r_arr = np.where(keep_t, r_arr, np.nan)
                    o_arr = np.where(keep_t, o_arr, np.nan)
                    b_arr = np.where(keep_t, b_arr, np.nan)
            pred_h[t] = p_arr
            raw_h[t] = r_arr
            obs_h[t] = o_arr
            base_h[t] = b_arr

        for col in extra_columns:
            col_name = str(col)
            if col_name in obs_h:
                continue
            if stage.origins.has_labels and col_name in stage.origins._frame.columns:
                obs_h[col_name] = stage.origins.label(col_name, h)[sel]

        out[h] = {
            "predicted": pred_h,
            "raw_predicted": raw_h,
            "observed": obs_h,
            "baseline": base_h,
        }
    return out


def score_derived_series(
    predicted: np.ndarray,
    observed: np.ndarray,
    *,
    baseline: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute physical RMSE, MAE, bias, and optional skill against ``baseline`` on finite pairs."""

    pred = np.asarray(predicted, dtype=np.float64)
    obs = np.asarray(observed, dtype=np.float64)
    if pred.shape != obs.shape:
        raise ValueError(f"predicted shape {pred.shape} != observed shape {obs.shape}")
    eligible = int(np.count_nonzero(np.isfinite(obs)))
    valid = np.isfinite(pred) & np.isfinite(obs)
    n = int(np.count_nonzero(valid))
    if n == 0:
        nan = float("nan")
        res: dict[str, Any] = {"n": 0, "eligible": eligible, "rmse": nan, "mae": nan, "bias": nan}
        if baseline is not None:
            res["baseline_rmse"] = nan
            res["skill"] = nan
        return res
    err = pred[valid] - obs[valid]
    rmse = float(np.sqrt(np.mean(err ** 2)))
    res = {
        "n": n,
        "eligible": eligible,
        "rmse": rmse,
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
    }
    if baseline is not None:
        base = np.asarray(baseline, dtype=np.float64)
        b_valid = valid & np.isfinite(base)
        if np.any(b_valid):
            b_err = base[b_valid] - obs[b_valid]
            m_err = pred[b_valid] - obs[b_valid]
            b_rmse = float(np.sqrt(np.mean(b_err ** 2)))
            m_rmse = float(np.sqrt(np.mean(m_err ** 2)))
            res["baseline_rmse"] = b_rmse
            res["skill"] = float(skill(np.array(m_rmse), np.array(b_rmse)))
        else:
            res["baseline_rmse"] = float("nan")
            res["skill"] = float("nan")
    return res


def check_bounds(
    values: np.ndarray,
    *,
    lo: float | None = None,
    hi: float | None = None,
) -> dict[str, Any]:
    """Check finite prediction values against optional ``[lo, hi]`` physical bounds."""

    arr = np.asarray(values, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    n = int(fin.size)
    if n == 0:
        nan = float("nan")
        return {
            "n": 0,
            "below_lo_count": 0,
            "above_hi_count": 0,
            "violation_count": 0,
            "violation_rate": nan,
            "min": nan,
            "max": nan,
            "passed": True,
        }
    below = int(np.count_nonzero(fin < float(lo))) if lo is not None else 0
    above = int(np.count_nonzero(fin > float(hi))) if hi is not None else 0
    viol = below + above
    return {
        "n": n,
        "below_lo_count": below,
        "above_hi_count": above,
        "violation_count": viol,
        "violation_rate": float(viol) / float(n),
        "min": float(np.min(fin)),
        "max": float(np.max(fin)),
        "passed": viol == 0,
    }


def _compute_bounds_diagnostic(
    evaluation: Evaluation,
    params: Mapping[str, Any],
    subset: np.ndarray | None,
) -> dict[str, Any]:
    """Generic declarative bound-consistency check on raw & clipped predictions."""

    targets_cfg = params.get("targets") or {}
    if not isinstance(targets_cfg, Mapping):
        raise ValueError("bounds@1 requires a 'targets' mapping of {target_name: [lo, hi]}")
    slices = evaluation_horizon_slices(evaluation, subset=subset)
    per_target: dict[str, dict[str, Any]] = {}
    all_passed = True
    total_n = 0
    total_viol = 0
    for tname, bounds in targets_cfg.items():
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError(f"bounds@1 target {tname!r} bounds must be [lo, hi]")
        lo = None if bounds[0] is None else float(bounds[0])
        hi = None if bounds[1] is None else float(bounds[1])
        by_h: dict[int, dict[str, Any]] = {}
        raw_all: list[np.ndarray] = []
        clip_all: list[np.ndarray] = []
        for h, data in sorted(slices.items()):
            if tname not in data["predicted"]:
                continue
            raw_vals = data["raw_predicted"][tname]
            clip_vals = data["predicted"][tname]
            raw_chk = check_bounds(raw_vals, lo=lo, hi=hi)
            clip_chk = check_bounds(clip_vals, lo=lo, hi=hi)
            by_h[h] = {"raw": raw_chk, "clipped": clip_chk}
            raw_all.append(raw_vals)
            clip_all.append(clip_vals)
            if not raw_chk["passed"]:
                all_passed = False
        agg_raw = check_bounds(np.concatenate(raw_all) if raw_all else np.empty(0), lo=lo, hi=hi)
        agg_clip = check_bounds(np.concatenate(clip_all) if clip_all else np.empty(0), lo=lo, hi=hi)
        total_n += int(agg_raw["n"])
        total_viol += int(agg_raw["violation_count"])
        per_target[str(tname)] = {
            "bounds": [lo, hi],
            "raw": agg_raw,
            "clipped": agg_clip,
            "horizons": by_h,
        }
    if subset is None:
        stage_origins = int(evaluation.stage.size)
    else:
        sub_arr = np.asarray(subset)
        if sub_arr.ndim == 2 and sub_arr.dtype == bool:
            stage_origins = int(np.count_nonzero(np.any(sub_arr, axis=0)))
        elif sub_arr.dtype == bool:
            stage_origins = int(np.count_nonzero(sub_arr))
        else:
            stage_origins = int(sub_arr.size)
    if stage_origins == 0:
        diag_status = "skipped_empty"
        diag_passed = True
    elif total_n == 0:
        diag_status = "missing"
        diag_passed = False
    else:
        diag_status = "ok"
        diag_passed = bool(all_passed)
    return {
        "targets": per_target,
        "stage_origins": stage_origins,
        "n_checked": total_n,
        "diagnostic_status": diag_status,
        "violation_count": total_viol,
        "violation_rate": float(total_viol) / float(total_n) if total_n > 0 else float("nan"),
        "passed": diag_passed,
    }


BOUNDS_DIAGNOSTIC = register_diagnostic(
    DiagnosticSpec(
        id="bounds@1",
        title="Declarative target bound consistency diagnostic",
        doc="Checks pre-clipping and post-clipping predictions against declared [lo, hi] bounds.",
        compute=_compute_bounds_diagnostic,
    )
)


def _normalize_diagnostic_entries(
    specs: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
) -> list[tuple[str, str, dict[str, Any]]]:
    if not specs:
        return []
    entries: list[tuple[str, str, dict[str, Any]]] = []
    if isinstance(specs, Mapping):
        if "transforms" in specs and isinstance(specs["transforms"], (list, tuple)):
            items = specs["transforms"]
        elif "id" in specs:
            items = [specs]
        else:
            for key, val in specs.items():
                if isinstance(val, Mapping) and "id" in val:
                    params = {k: v for k, v in val.items() if k not in ("id", "name")}
                    entries.append((str(val.get("name") or key), str(val["id"]), params))
            return entries
    else:
        items = list(specs)

    for idx, item in enumerate(items):
        if not isinstance(item, Mapping) or "id" not in item:
            raise ValueError(f"diagnostic transform entry #{idx} must be a mapping with an 'id' field")
        diag_id = str(item["id"])
        name = str(item.get("name") or diag_id)
        params = {k: v for k, v in item.items() if k not in ("id", "name")}
        entries.append((name, diag_id, params))
    return entries


def evaluate_diagnostics(
    evaluation: Evaluation,
    specs: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    *,
    subset: np.ndarray | None = None,
) -> dict[str, Any]:
    """Execute registered declarative post-prediction diagnostics against ``evaluation``."""

    entries = _normalize_diagnostic_entries(specs)
    results: dict[str, Any] = {}
    for name, diag_id, params in entries:
        spec = get_diagnostic(diag_id)
        results[name] = {
            "id": diag_id,
            "title": spec.title,
            **spec.compute(evaluation, params, subset),
        }
    return {
        "count": len(results),
        "diagnostics": results,
    }


__all__ = [
    "BOUNDS_DIAGNOSTIC",
    "DEFAULT_LOCAL_PROBE_SAMPLE_SIZE",
    "DiagnosticFn",
    "DiagnosticSpec",
    "check_bounds",
    "diagnostic_specs",
    "evaluate_diagnostics",
    "evaluate_future_ablation",
    "evaluate_stale_future",
    "evaluate_strata",
    "evaluation_horizon_slices",
    "get_diagnostic",
    "probe_history_overrides",
    "probe_stage_values",
    "register_diagnostic",
    "run_counterfactual_probe",
    "score_derived_series",
    "summarize_probe_compliance_margins",
]
