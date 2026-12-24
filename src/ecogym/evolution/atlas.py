"""Zero-LLM deterministic grouped data atlas and Thresholdout dual-fold residual diagnostics.

Everything in this module operates strictly on visible training-task data (``times < model_selection`` start)
and the incumbent template's visible-fold evaluations (``calibration_pre`` and ``calibration_uq``). Sealed stages
(``validation``, ``final_test``), the hidden development stage (``model_selection``), and holdout tasks are never
accessed.

Anti-double-dipping contract (Thresholdout / External Anchor Principle):
- Residual feature probing proposes and ranks candidates *exclusively* on ``calibration_pre``.
- ``calibration_uq`` serves strictly as a bounded 1-bit sign-confirmation gate (never exposing per-timestamp
  ``uq`` residuals, per-task ``uq`` numbers, or ``uq`` correlation magnitudes).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..data.spec import parse_step_seconds, steps_per_day
from ..episodes.judge import PRE_LOCAL_STAGE, calibration_pre_stage, future_columns, visible_columns
from ..episodes.workspace import LOCAL_STAGE, SCORED_STAGE
from ..evaluation.harness import Bench, Evaluation
from ..protocol.views import LeakageError
from ..task.spec import base_id

ATLAS_MAX_LINES = 90
ATLAS_MAX_LINES_CAP = 240
MAX_UQ_QUERIES = 24
MAX_UQ_QUERIES_PER_RUN = 48
MAX_CONFIRMED_SIGNALS = 8
MAX_SIGNALS_PER_CELL = 2
MIN_PROBE_SAMPLES = 20
MIN_ACF_PAIRS = 16
COHEN_D_DRIFT_WARN = 0.40


def atlas_max_lines(n_groups: int) -> int:
    """Dynamic line budget scaled by dataset-group count so 4-6+ domain suites are not truncated at 90 lines."""

    return min(ATLAS_MAX_LINES_CAP, max(ATLAS_MAX_LINES, 30 + 18 * max(1, int(n_groups))))

# Standard scientific / ML uppercase abbreviations that must never be stripped by discovery sanitization.
_SAFE_DISCOVERY_ACRONYMS = frozenset({
    "ACF", "AIC", "AR", "ARX", "ARIMA", "ARIMAX", "BIC", "CNN", "EMA", "EWMA",
    "GBDT", "GRU", "HDA", "IQR", "L1", "L2", "LSTM", "MAE", "MAPE", "MLP", "MSE", "NRMSE",
    "OLS", "PACF", "Q1", "Q2", "Q3", "Q4", "RMSE", "RNN", "SHAP", "STD", "VAR",
})
_YEAR_TOKEN = re.compile(r"\b(?:19|20)\d{2}\b")
_ACRONYM_TOKEN = re.compile(r"\b[A-Z]{3,}\b")


@dataclass(frozen=True, slots=True)
class DataAtlas:
    """Compact deterministic data & dual-fold residual atlas for one evolver session."""

    markdown: str
    discovery_bullets: tuple[str, ...]
    confirmed_signals: tuple[dict[str, Any], ...]
    audit_findings: tuple[str, ...]
    residual_stats: dict[str, Any]
    groups: dict[str, tuple[str, ...]]
    uq_queries_used: int = 0
    uq_queries_budget: int = MAX_UQ_QUERIES_PER_RUN


def discovery_forbidden_terms(tasks: Sequence[Any]) -> list[str]:
    """Identifiers and title-level proper tokens that must never appear in online ``discovery.py`` prompts."""

    terms: set[str] = set()
    for task in tasks:
        tid = str(getattr(task, "id", "") or "").strip()
        ds = str(getattr(task, "dataset", "") or "").strip()
        title = str(getattr(task, "title", "") or "").strip()
        episodes = tuple(str(ep).strip() for ep in (getattr(task, "episodes", ()) or ()) if str(ep).strip())
        exact = {item for item in (tid, base_id(tid) if tid else "", ds, *episodes) if item}
        terms |= exact
        for name in exact:
            for part in re.split(r"[._@:/-]", name):
                if re.search(r"[A-Za-z]", part) and re.search(r"\d", part):
                    terms.add(part)
        if title:
            for yr in _YEAR_TOKEN.findall(title):
                terms.add(yr)
            for acr in _ACRONYM_TOKEN.findall(title):
                if acr not in _SAFE_DISCOVERY_ACRONYMS:
                    terms.add(acr)
    return sorted((t for t in terms if len(t) >= 2), key=lambda s: (-len(s), s))


def sanitize_discovery_text(text: str, tasks: Sequence[Any]) -> str:
    """Strip/redact any training-task identifier, dataset/episode name, or year/acronym leak from discovery text."""

    if not text:
        return ""
    cleaned = text
    for term in discovery_forbidden_terms(tasks):
        left_b = r"(?<![A-Za-z0-9_])" if re.match(r"[A-Za-z0-9_]", term[0]) else ""
        right_b = r"(?![A-Za-z0-9_])" if re.match(r"[A-Za-z0-9_]", term[-1]) else ""
        pattern = re.compile(rf"{left_b}{re.escape(term)}{right_b}", re.IGNORECASE)
        cleaned = pattern.sub("", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _max_nan_gap(arr: np.ndarray) -> int:
    missing = ~np.isfinite(arr)
    if not missing.any():
        return 0
    padded = np.concatenate(([False], missing, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return int(np.max(ends - starts)) if starts.size else 0


def _is_monotone_cumulative(name: str, arr: np.ndarray, *, role: str = "") -> bool:
    if str(role or "").strip().lower() == "calendar":
        return False
    fin = arr[np.isfinite(arr)]
    if fin.size < 12 or (arr.size > 0 and fin.size / arr.size < 0.10):
        return False
    sd = float(np.std(fin))
    if sd <= 1e-9:
        return False
    low = name.lower().strip()
    if low.startswith(("cumulative_", "cum_")):
        return True
    is_periodic_trig = (
        low in (
            "doy_cos", "doy_sin", "tod_cos", "tod_sin", "hour_cos", "hour_sin",
            "dow_cos", "dow_sin", "month_cos", "month_sin", "woy_cos", "woy_sin",
        )
        or low.endswith(("_cos", "_sin"))
        or bool(re.search(r"(?:^|_)(?:cos|sin)(?:_|\d|$)", low))
    )
    if is_periodic_trig and float(np.min(fin)) >= -1.01 and float(np.max(fin)) <= 1.01:
        return False
    if fin.size < 24:
        return False
    diffs = np.diff(fin)
    non_dec = float((diffs >= -1e-9).mean())
    pos = float((diffs > 1e-9).mean())
    net = float(fin[-1] - fin[0])
    return non_dec >= 0.98 and pos >= 0.05 and net > 1.5 * sd


def _cohen_d(fit_arr: np.ndarray, uq_arr: np.ndarray) -> float | None:
    f = fit_arr[np.isfinite(fit_arr)]
    u = uq_arr[np.isfinite(uq_arr)]
    if f.size < 16 or u.size < 16:
        return None
    vf = float(np.var(f))
    vu = float(np.var(u))
    pooled = math.sqrt(0.5 * (vf + vu))
    if pooled <= 1e-9:
        return None
    return float((float(np.mean(u)) - float(np.mean(f))) / pooled)


def _pearson(x: np.ndarray, y: np.ndarray, *, min_n: int = MIN_PROBE_SAMPLES) -> float | None:
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < min_n:
        return None
    xv = x[ok]
    yv = y[ok]
    xm = xv - float(np.mean(xv))
    ym = yv - float(np.mean(yv))
    nx = float(np.dot(xm, xm))
    ny = float(np.dot(ym, ym))
    if nx <= 1e-18 or ny <= 1e-18:
        return None
    val = float(np.dot(xm, ym) / math.sqrt(nx * ny))
    return val if math.isfinite(val) else None


CAUSAL_ACF_DRIFT_THRESHOLD = 0.25  # causal lag-h error autocorrelation corr(e_{t|t-h}, e_{t+h|t}) drift floor


def _causal_lag_acf(
    values: np.ndarray,
    times: np.ndarray,
    lag: int,
    *,
    episodes: Sequence[Any] | np.ndarray | None = None,
) -> float | None:
    """Causal non-overlapping lag-h error autocorrelation ``corr(e_{t|t-h}, e_{t+h|t})``.

    Avoids the artificial MA(h-1) overlap correlation ``(h-1)/h`` that inflates naive lag-1 ACF on h > 1,
    and keys timestamps by ``(episode, time)`` on multi-episode stages so separate episodes never collide.
    """

    lag_i = max(1, int(lag))
    if values.size < MIN_ACF_PAIRS + 1 or times.size != values.size:
        return None
    use_ep = episodes is not None and len(episodes) == values.size
    a_vals: list[float] = []
    b_vals: list[float] = []
    if use_ep:
        assert episodes is not None
        et_to_idx = {(str(episodes[idx]), int(t)): idx for idx, t in enumerate(times)}
        for idx, t in enumerate(times):
            nxt = et_to_idx.get((str(episodes[idx]), int(t) + lag_i))
            if nxt is not None:
                a_vals.append(float(values[idx]))
                b_vals.append(float(values[nxt]))
    else:
        t_to_idx = {int(t): idx for idx, t in enumerate(times)}
        for idx, t in enumerate(times):
            nxt = t_to_idx.get(int(t) + lag_i)
            if nxt is not None:
                a_vals.append(float(values[idx]))
                b_vals.append(float(values[nxt]))
    if len(a_vals) < MIN_ACF_PAIRS:
        return None
    return _pearson(np.asarray(a_vals, dtype=float), np.asarray(b_vals, dtype=float), min_n=MIN_ACF_PAIRS)


def _lag1_acf(values: np.ndarray, times: np.ndarray) -> float | None:
    return _causal_lag_acf(values, times, 1)


def _is_stage_eval(ev: Any, expected_stage: str) -> bool:
    stage = getattr(ev, "stage", None)
    if stage is None or getattr(stage, "name", None) != expected_stage:
        return False
    pred = getattr(ev, "predicted", None)
    obs = getattr(stage, "observed", None)
    base = getattr(stage, "baseline", None)
    times = getattr(stage, "time", None)
    cells = getattr(stage, "cells", None)
    if pred is None or obs is None or base is None or times is None or not cells:
        return False
    pred_arr = np.asarray(pred, dtype=float)
    obs_arr = np.asarray(obs, dtype=float)
    base_arr = np.asarray(base, dtype=float)
    return pred_arr.ndim == 2 and pred_arr.shape == obs_arr.shape and base_arr.shape == obs_arr.shape


def _short_group_label(group_id: str, index: int) -> str:
    return f"G{index + 1}:{group_id}"


def _fmt_gap(steps: int, step_str: str) -> str:
    if steps <= 0:
        return "0"
    try:
        step_sec = parse_step_seconds(step_str)
    except ValueError:
        return f"{steps}步"
    total_sec = steps * step_sec
    if step_sec < 86400 and total_sec >= 86400:
        return f"{total_sec / 86400.0:.1f}d"
    if step_sec < 3600 and total_sec >= 3600:
        return f"{total_sec / 3600.0:.1f}h"
    if step_sec == 3600:
        return f"{steps}h"
    if step_sec == 86400:
        return f"{steps}d"
    if step_sec == 604800:
        return f"{steps}W"
    if step_sec < 60:
        return f"{total_sec}s"
    if step_sec < 3600:
        return f"{total_sec // 60}min"
    return f"{steps}×{step_str}"


def _is_diurnal_cycle(step_str: str, season_steps: int) -> bool:
    """True when ``season_steps`` equals one 24-hour diurnal cycle at sub-daily resolution (``>= 4`` steps/day)."""

    if season_steps < 4 or not str(step_str or "").strip():
        return False
    norm_step = str(step_str).strip()
    try:
        spd = steps_per_day(norm_step)
    except ValueError:
        try:
            spd = steps_per_day(norm_step.lower())
        except ValueError:
            return False
    return spd >= 4.0 and abs(float(season_steps) - spd) < 1e-6


is_diurnal_cycle = _is_diurnal_cycle


def _build_probe_map(
    bench: Bench,
    stage: Any,
    cumulative_cols: set[str],
) -> tuple[dict[tuple[str, str], np.ndarray], dict[tuple[str, str], tuple[str, str]]]:
    """Compute strictly causal origin-known probe arrays for one task and stage."""

    origins = stage.origins
    task = bench.task
    season = int(getattr(task, "season_steps", 24) or 24)
    fill_age = getattr(task, "fill_age", {}) or {}
    vis_cols = visible_columns(bench)
    targets = tuple(task.target_names)
    target_set = set(targets)
    exog_cols = [c for c in vis_cols if c not in target_set and c not in cumulative_cols]

    past_cache: dict[tuple[str, int], np.ndarray] = {}

    def _past(col: str, k: int) -> np.ndarray:
        key = (col, k)
        cached = past_cache.get(key)
        if cached is not None:
            return cached
        age = int(fill_age.get(origins.spec(col).role, 0))
        arr = origins.past_filled(col, k, age) if age > 0 else origins.past(col, k)
        past_cache[key] = arr
        return arr

    probes: dict[tuple[str, str], np.ndarray] = {}
    meta: dict[tuple[str, str], tuple[str, str]] = {}  # (cell_key, probe_name) -> (base_col, kind)

    for cell in stage.cells:
        ckey = cell.key
        tgt = cell.target
        h = int(cell.horizon)
        # 1) Self-target probes
        t0 = _past(tgt, 0)
        probes[(ckey, f"{tgt}(t)")] = t0
        meta[(ckey, f"{tgt}(t)")] = (tgt, "self_level")
        probes[(ckey, f"{tgt}:d1")] = t0 - _past(tgt, 1)
        meta[(ckey, f"{tgt}:d1")] = (tgt, "self_diff1")
        if 0 < h < season:
            probes[(ckey, f"{tgt}:ystep")] = _past(tgt, season - h) - _past(tgt, season)
            meta[(ckey, f"{tgt}:ystep")] = (tgt, "self_ystep")
        if season >= 4:
            probes[(ckey, f"{tgt}:anom_s")] = t0 - _past(tgt, season)
            meta[(ckey, f"{tgt}:anom_s")] = (tgt, "self_anom")

        # 2) Cross-target probes
        for other in targets:
            if other == tgt:
                continue
            o0 = _past(other, 0)
            probes[(ckey, f"{other}(t)")] = o0
            meta[(ckey, f"{other}(t)")] = (other, "cross_level")
            probes[(ckey, f"{other}:d1")] = o0 - _past(other, 1)
            meta[(ckey, f"{other}:d1")] = (other, "cross_diff1")
            if 0 < h < season:
                probes[(ckey, f"{other}:ystep")] = _past(other, season - h) - _past(other, season)
                meta[(ckey, f"{other}:ystep")] = (other, "cross_ystep")

        # 3) Admissible non-cumulative exogenous probes
        for col in exog_cols:
            c0 = _past(col, 0)
            probes[(ckey, f"{col}(t)")] = c0
            meta[(ckey, f"{col}(t)")] = (col, "exog_level")
            probes[(ckey, f"{col}:d1")] = c0 - _past(col, 1)
            meta[(ckey, f"{col}:d1")] = (col, "exog_diff1")
            if 0 < h < season:
                cs = _past(col, season - h)
                probes[(ckey, f"{col}:ystep")] = cs - _past(col, season)
                meta[(ckey, f"{col}:ystep")] = (col, "exog_ystep")
                probes[(ckey, f"{col}:same_phase")] = cs
                meta[(ckey, f"{col}:same_phase")] = (col, "exog_same_phase")

        # 4) Admissible known-future probes (strictly via Origins.future_known on this visible stage)
        fcols = future_columns(bench)
        if fcols:
            pairings = getattr(task, "future_pairings", {}) or {}
            avail_past = set(origins.columns)
            for fcol in fcols:
                try:
                    fk = origins.future_known(fcol, h)
                except (KeyError, LeakageError):
                    continue
                if fcol not in cumulative_cols:
                    probes[(ckey, f"future:{fcol}(t+{h})")] = fk
                    meta[(ckey, f"future:{fcol}(t+{h})")] = (fcol, "future_level")
                past_col = pairings.get(fcol, fcol)
                if past_col in avail_past:
                    p0 = _past(past_col, 0)
                    probes[(ckey, f"future:{fcol}:delta")] = fk - p0
                    meta[(ckey, f"future:{fcol}:delta")] = (fcol, "future_delta")

    return probes, meta


def _signal_implication(kind: str, sign: int, horizon: int) -> str:
    if kind == "future_delta":
        return "已知未来驱动相对当前阶跃 future(t+h)-past(t) 尚未充分吸收"
    if kind == "future_level":
        return "已知未来计划/预报特征 future(t+h) 尚未充分建模"
    if kind == "self_level" and sign < 0 and horizon > 1:
        return "长时距均值回归欠阻尼（极端态偏保守拉回）"
    if kind == "self_level":
        return "目标当前水平残差偏移（检查锚点/缩放权重）"
    if kind == "self_ystep":
        return "缺失昨日同时段步间斜率 x(t+h-S)-x(t-S)"
    if kind == "self_anom":
        return "相对昨日同相位异常值衰减未充分建模"
    if kind == "self_diff1":
        return "近期短期动量/惯性未充分吸收"
    if kind in ("cross_level", "cross_diff1", "cross_ystep"):
        return "跨目标物理耦合信号漏捕"
    if kind == "exog_ystep":
        return "缺失外生驱动昨日同时段阶跃变化"
    if kind == "exog_same_phase":
        return "外生变量昨日同目标相位水平漏捕"
    if kind == "exog_diff1":
        return "外生驱动/动作近期突变响应不足"
    return "外生驱动当前水平未充分吸收"


def _profile_known_future_targets(
    valid_tasks: Sequence[Any],
    bench_map: Mapping[str, Bench],
    task_group: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Compute strictly visible ``calibration_fit`` known-future correlations with target values & changes."""

    # (gid, cell_key, fcol, mode) -> list of r values across tasks in group
    grouped_r: dict[tuple[str, str, str, str], list[float]] = {}
    fcol_role: dict[tuple[str, str], str] = {}
    for task in valid_tasks:
        bench = bench_map[task.id]
        fcols = future_columns(bench)
        if not fcols:
            continue
        gid = task_group[task.id]
        fit_orig = bench.fit_data
        if fit_orig.size < MIN_PROBE_SAMPLES:
            continue
        avail_past = set(fit_orig.columns)
        pairings = getattr(task, "future_pairings", {}) or {}
        past_cache: dict[str, np.ndarray] = {}
        for fcol in fcols:
            spec = bench.frame.specs.get(fcol) or bench.frame.vintage_specs.get(fcol)
            role = spec.role if spec is not None else "future"
            if fcol in bench.frame.vintages:
                role = f"{role}/3D"
            fcol_role[(gid, fcol)] = role
        for cell in task.cells:
            tgt = cell.target
            h = int(cell.horizon)
            try:
                y_fut = fit_orig.label(tgt, h)
                y_cur = past_cache.get(tgt)
                if y_cur is None:
                    y_cur = fit_orig.past(tgt, 0)
                    past_cache[tgt] = y_cur
            except (KeyError, LeakageError):
                continue
            y_chg = y_fut - y_cur
            for fcol in fcols:
                try:
                    fk = fit_orig.future_known(fcol, h)
                except (KeyError, LeakageError):
                    continue
                r_lvl = _pearson(y_fut, fk, min_n=MIN_PROBE_SAMPLES)
                if r_lvl is not None:
                    grouped_r.setdefault((gid, cell.key, fcol, "level"), []).append(r_lvl)
                past_col = pairings.get(fcol, fcol)
                if past_col in avail_past:
                    p0 = past_cache.get(past_col)
                    if p0 is None:
                        try:
                            p0 = fit_orig.past(past_col, 0)
                        except (KeyError, LeakageError):
                            p0 = None
                        if p0 is not None:
                            past_cache[past_col] = p0
                    if p0 is not None:
                        r_del = _pearson(y_chg, fk - p0, min_n=MIN_PROBE_SAMPLES)
                        if r_del is not None:
                            grouped_r.setdefault((gid, cell.key, fcol, "delta"), []).append(r_del)
                else:
                    r_chg = _pearson(y_chg, fk, min_n=MIN_PROBE_SAMPLES)
                    if r_chg is not None:
                        grouped_r.setdefault((gid, cell.key, fcol, "change"), []).append(r_chg)

    rows: list[dict[str, Any]] = []
    # Keep strongest mode per (gid, cell_key, fcol)
    best_per_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for (gid, ckey, fcol, mode), vals in grouped_r.items():
        if not vals:
            continue
        med_r = float(np.median(vals))
        if abs(med_r) < 0.15:
            continue
        sign = 1 if med_r > 0 else -1
        agree = sum(1 for v in vals if v * sign > 0)
        if len(vals) >= 2 and agree < math.ceil(0.65 * len(vals)):
            continue
        item = {
            "group": gid,
            "cell": ckey,
            "column": fcol,
            "role": fcol_role.get((gid, fcol), "future"),
            "mode": mode,
            "fit_med_r": round(med_r, 3),
            "tasks": len(vals),
            "agree": agree,
        }
        dedup = (gid, ckey, fcol)
        prev = best_per_key.get(dedup)
        # Prefer delta/change correlation when comparable so causal step-response signals surface clearly
        item_rank = abs(med_r) + (0.05 if mode == "delta" else 0.0)
        prev_rank = (abs(prev["fit_med_r"]) + (0.05 if prev["mode"] == "delta" else 0.0)) if prev else -1.0
        if prev is None or item_rank > prev_rank:
            best_per_key[dedup] = item
    rows = sorted(
        best_per_key.values(),
        key=lambda x: (-abs(x["fit_med_r"]), x["group"], x["cell"], x["column"]),
    )
    return rows


def _aggregate_fold_residuals(
    evals: Mapping[str, Evaluation],
    season_by_task: Mapping[str, int],
) -> dict[str, Any]:
    """Aggregate-only residual structure: per-horizon skill, causal lag-h ACF(h), phase MSE share, cross-target corr."""

    h_skills: dict[int, list[float]] = {}
    h_acf: dict[int, list[float]] = {}
    phase_mse: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: []}
    cross_corr: dict[tuple[str, str], list[float]] = {}

    for task_id, ev in evals.items():
        stage = ev.stage
        pred = np.asarray(ev.predicted, dtype=float)
        obs = np.asarray(stage.observed, dtype=float)
        base = np.asarray(stage.baseline, dtype=float)
        times = np.asarray(stage.time, dtype=np.int64)
        ep_arr = getattr(stage, "episode", None)
        resid_mat = obs - pred  # y - y_hat
        err_mat = pred - obs
        b_err_mat = base - obs
        season = int(season_by_task.get(task_id, 24) or 24)

        by_h_target: dict[int, dict[str, np.ndarray]] = {}
        for idx, cell in enumerate(stage.cells):
            h = int(cell.horizon)
            r = resid_mat[idx]
            err = err_mat[idx]
            b_err = b_err_mat[idx]
            fin = np.isfinite(err) & np.isfinite(b_err)
            if int(fin.sum()) >= 4:
                rmse = float(np.sqrt(np.mean(err[fin] ** 2)))
                b_rmse = float(np.sqrt(np.mean(b_err[fin] ** 2)))
                denom = max(rmse, b_rmse)
                sk = (b_rmse - rmse) / denom if denom > 1e-12 else 0.0
                h_skills.setdefault(h, []).append(sk)
            acf = _causal_lag_acf(r, times, h, episodes=ep_arr)
            if acf is not None:
                h_acf.setdefault(h, []).append(acf)
            tot_sq = float(np.sum(err[fin] ** 2)) if fin.any() else 0.0
            if season >= 4 and times.size == err.size and tot_sq > 1e-12:
                q_idx = np.clip((((times + h) % season) * 4) // season, 0, 3)
                for q in range(4):
                    q_mask = fin & (q_idx == q)
                    if int(q_mask.sum()) >= 4:
                        phase_mse[q].append(float(np.sum(err[q_mask] ** 2)) / tot_sq)
            by_h_target.setdefault(h, {})[cell.target] = r

        for _h, tmap in by_h_target.items():
            tnames = sorted(tmap)
            for i in range(len(tnames)):
                for j in range(i + 1, len(tnames)):
                    r_xy = _pearson(tmap[tnames[i]], tmap[tnames[j]], min_n=MIN_PROBE_SAMPLES)
                    if r_xy is not None:
                        cross_corr.setdefault((tnames[i], tnames[j]), []).append(r_xy)

    h_acf_med = {h: float(np.median(vals)) for h, vals in sorted(h_acf.items()) if vals}
    return {
        "h_skill_med": {h: float(np.median(vals)) for h, vals in sorted(h_skills.items()) if vals},
        "h_acf_med": h_acf_med,
        "h_acf1_med": dict(h_acf_med),  # backward-compatible alias holding causal ACF(h)
        "phase_mse_share": {q: float(np.mean(vals)) for q, vals in phase_mse.items() if vals},
        "cross_corr_med": {pair: float(np.median(vals)) for pair, vals in sorted(cross_corr.items()) if vals},
    }


def _thresholdout_signal_screen(
    benches: Mapping[str, Bench],
    task_group: Mapping[str, str],
    pre_evals: Mapping[str, Evaluation],
    uq_evals: Mapping[str, Evaluation],
    cumulative_cols: set[str],
    *,
    max_uq_queries: int = MAX_UQ_QUERIES,
) -> tuple[list[dict[str, Any]], int, int]:
    """Thresholdout-style screening: propose & rank exclusively on ``calibration_pre``; 1-bit sign gate on ``uq``.

    Returns ``(confirmed_signals, pre_proposal_count, uq_queries_spent)``. Strictly deterministic (zero random noise).
    """

    if not pre_evals:
        return [], 0, 0

    # Step 1: Collect correlation statistics strictly on calibration_pre
    pre_stats: dict[tuple[str, str], list[tuple[str, str, float]]] = {}
    probe_meta: dict[tuple[str, str], tuple[str, str]] = {}
    for task_id, ev in pre_evals.items():
        bench = benches.get(task_id)
        if bench is None:
            continue
        probes, meta = _build_probe_map(bench, ev.stage, cumulative_cols)
        probe_meta.update(meta)
        resid_by_cell = {
            cell.key: np.asarray(ev.stage.observed[idx], dtype=float) - np.asarray(ev.predicted[idx], dtype=float)
            for idx, cell in enumerate(ev.stage.cells)
        }
        grp = task_group[task_id]
        for key, feat in probes.items():
            ckey = key[0]
            resid = resid_by_cell.get(ckey)
            if resid is None:
                continue
            r_val = _pearson(resid, feat, min_n=MIN_PROBE_SAMPLES)
            if r_val is not None:
                pre_stats.setdefault(key, []).append((task_id, grp, r_val))

    total_groups = len({task_group[tid] for tid in pre_evals if tid in task_group})
    raw_proposals: list[dict[str, Any]] = []
    for (ckey, pname), rows in pre_stats.items():
        n_t = len(rows)
        if n_t == 0:
            continue
        r_vals = [r for _, _, r in rows]
        med_r = float(np.median(r_vals))
        if med_r == 0.0:
            continue
        sign = 1 if med_r > 0 else -1
        agree = sum(1 for r in r_vals if r * sign > 0)
        by_g: dict[str, list[float]] = {}
        for _, g, r in rows:
            by_g.setdefault(g, []).append(r)
        g_meds = {g: float(np.median(vals)) for g, vals in by_g.items()}
        n_g = len(g_meds)
        g_agree = sum(1 for v in g_meds.values() if v * sign > 0)

        if n_g >= 2:
            min_agree = max(2, math.ceil(0.65 * n_t))
            min_g_agree = n_g if n_g == 2 else math.ceil(0.75 * n_g)
            if abs(med_r) < 0.08 or agree < min_agree or g_agree < min_g_agree:
                continue
        elif n_t >= 2:
            min_agree = math.ceil(0.75 * n_t)
            if abs(med_r) < 0.12 or agree < min_agree:
                continue
        else:
            if abs(med_r) < 0.15:
                continue

        base_col, kind = probe_meta.get((ckey, pname), (pname, "exog_level"))
        _, _, h_str = ckey.rpartition("@")
        horizon = int(h_str) if h_str.isdigit() else 0
        raw_proposals.append({
            "cell": ckey,
            "horizon": horizon,
            "probe": pname,
            "base_col": base_col,
            "kind": kind,
            "sign": sign,
            "pre_med_r": round(med_r, 3),
            "pre_agree": agree,
            "pre_tasks": n_t,
            "pre_groups": n_g,
            "total_groups": max(1, total_groups),
            "implication": _signal_implication(kind, sign, horizon),
        })

    # Rank strictly on calibration_pre, deduplicate per (cell, base_col), and balance across horizons
    # so short-horizon probes never starve medium/long-horizon probes out of the bounded Thresholdout budget.
    raw_proposals.sort(
        key=lambda item: (
            item["pre_groups"] >= 2,
            item["pre_agree"] / max(1, item["pre_tasks"]),
            abs(item["pre_med_r"]),
            item["cell"],
            item["probe"],
        ),
        reverse=True,
    )
    by_horizon: dict[int, list[dict[str, Any]]] = {}
    seen_cell_col: set[tuple[str, str]] = set()
    for prop in raw_proposals:
        dedup_key = (prop["cell"], prop["base_col"])
        if dedup_key in seen_cell_col:
            continue
        seen_cell_col.add(dedup_key)
        by_horizon.setdefault(int(prop["horizon"]), []).append(prop)
    query_cap = max(0, min(int(max_uq_queries), MAX_UQ_QUERIES))
    proposals: list[dict[str, Any]] = []
    horizons_order = sorted(by_horizon)
    idx_by_h = {h: 0 for h in horizons_order}
    proposal_cap = query_cap if (uq_evals and query_cap > 0) else (MAX_UQ_QUERIES if not uq_evals else 0)
    while len(proposals) < proposal_cap:
        added_round = False
        for h in horizons_order:
            bucket = by_horizon[h]
            pos = idx_by_h[h]
            if pos < len(bucket):
                proposals.append(bucket[pos])
                idx_by_h[h] = pos + 1
                added_round = True
                if len(proposals) >= proposal_cap:
                    break
        if not added_round:
            break

    if not proposals:
        return [], 0, 0

    if not uq_evals:
        out = [{**p, "uq_confirmed": None} for p in proposals[:5]]
        return out, len(proposals), 0

    # Step 2: Bounded 1-bit sign confirmation on calibration_uq (NEVER emit uq magnitudes!)
    uq_probe_cache: dict[str, tuple[dict[tuple[str, str], np.ndarray], dict[str, np.ndarray]]] = {}
    for task_id, ev in uq_evals.items():
        bench = benches.get(task_id)
        if bench is None:
            continue
        probes, _ = _build_probe_map(bench, ev.stage, cumulative_cols)
        resid_by_cell = {
            cell.key: np.asarray(ev.stage.observed[idx], dtype=float) - np.asarray(ev.predicted[idx], dtype=float)
            for idx, cell in enumerate(ev.stage.cells)
        }
        uq_probe_cache[task_id] = (probes, resid_by_cell)

    total_uq_groups = len({task_group[tid] for tid in uq_probe_cache if tid in task_group})
    confirmed: list[dict[str, Any]] = []
    per_cell_count: dict[str, int] = {}
    uq_queries_spent = 0
    for prop in proposals:
        if per_cell_count.get(prop["cell"], 0) >= MAX_SIGNALS_PER_CELL:
            continue
        uq_queries_spent += 1
        key = (prop["cell"], prop["probe"])
        sign_pre = prop["sign"]
        uq_rows: list[tuple[str, float]] = []
        for task_id, (probes, resid_by_cell) in uq_probe_cache.items():
            feat = probes.get(key)
            resid = resid_by_cell.get(prop["cell"])
            if feat is None or resid is None:
                continue
            r_uq = _pearson(resid, feat, min_n=MIN_PROBE_SAMPLES)
            if r_uq is not None:
                uq_rows.append((task_group[task_id], r_uq))

        # 1-bit decision only — uq_rows values are discarded immediately after the boolean check.
        ok_uq = False
        if uq_rows:
            r_uq_vals = [r for _, r in uq_rows]
            med_uq = float(np.median(r_uq_vals))
            same_sign = med_uq * sign_pre > 0
            agree_uq = sum(1 for r in r_uq_vals if r * sign_pre > 0)
            by_g_uq: dict[str, list[float]] = {}
            for g, r in uq_rows:
                by_g_uq.setdefault(g, []).append(r)
            g_meds_uq = {g: float(np.median(vals)) for g, vals in by_g_uq.items()}
            n_g_uq = len(g_meds_uq)
            g_agree_uq = sum(1 for v in g_meds_uq.values() if v * sign_pre > 0)
            min_uq_tasks = (
                max(2, math.ceil(0.5 * prop["pre_tasks"]))
                if prop["pre_tasks"] >= 2 and len(uq_probe_cache) >= 2
                else 1
            )
            min_uq_groups_present = (
                min(2, total_uq_groups)
                if prop["pre_groups"] >= 2 and total_uq_groups >= 2
                else 1
            )
            min_uq_agree = 1 if len(uq_rows) == 1 else max(2, math.ceil(0.65 * len(uq_rows)))
            min_uq_g = n_g_uq if n_g_uq <= 2 else math.ceil(0.75 * n_g_uq)
            ok_uq = (
                len(uq_rows) >= min_uq_tasks
                and n_g_uq >= min_uq_groups_present
                and same_sign
                and abs(med_uq) >= 0.05
                and agree_uq >= min_uq_agree
                and g_agree_uq >= min_uq_g
            )

        if not ok_uq:
            continue
        per_cell_count[prop["cell"]] = per_cell_count.get(prop["cell"], 0) + 1
        confirmed.append({**prop, "uq_confirmed": True})
        if len(confirmed) >= MAX_CONFIRMED_SIGNALS:
            break

    confirmed.sort(key=lambda item: (item["horizon"], -abs(item["pre_med_r"]), item["cell"]))
    return confirmed, len(proposals), uq_queries_spent


def build_data_atlas(
    tasks: Sequence[Any],
    benches: Mapping[str, Any],
    *,
    incumbent_template: Path | None = None,
    pre_evals: Mapping[str, Any] | None = None,
    local_evals: Mapping[str, Any] | None = None,
    uq_query_budget: int | None = None,
    prior_uq_queries_used: int = 0,
    budget_state: dict[str, int] | None = None,
) -> DataAtlas:
    """Build a compact, strictly deterministic, zero-LLM grouped visible-data atlas and Thresholdout screen.

    Supports both single-episode and multi-episode tasks, enforces a cumulative per-run ``calibration_uq``
    query budget (via ``uq_query_budget`` / ``prior_uq_queries_used`` / shared ``budget_state``), and
    never prints raw uncontracted ``uq`` float values in ``atlas.markdown``.
    """

    total_budget = max(
        0,
        int(
            uq_query_budget
            if uq_query_budget is not None
            else ((budget_state or {}).get("budget", MAX_UQ_QUERIES_PER_RUN))
        ),
    )
    already_used = max(0, int(prior_uq_queries_used), int((budget_state or {}).get("used", 0)))
    remaining_budget = max(0, total_budget - already_used)

    valid_tasks = [
        t for t in tasks
        if isinstance((b := benches.get(getattr(t, "id", None))), Bench) and len(b.task.episodes) >= 1
    ]
    if not valid_tasks:
        return DataAtlas("", (), (), (), {}, {}, uq_queries_used=already_used, uq_queries_budget=total_budget)

    bench_map: dict[str, Bench] = {t.id: benches[t.id] for t in valid_tasks}
    groups_mut: dict[str, list[str]] = {}
    task_group: dict[str, str] = {}
    season_by_task: dict[str, int] = {}
    for task in valid_tasks:
        gid = str(getattr(task, "dataset", "") or base_id(task.id))
        groups_mut.setdefault(gid, []).append(task.id)
        task_group[task.id] = gid
        season_by_task[task.id] = int(getattr(task, "season_steps", 24) or 24)
    groups = {g: tuple(tids) for g, tids in groups_mut.items()}

    # 1) Grouped visible-data profiling (strictly times < SCORED_STAGE start; supports multi-episode tasks)
    task_vis_rows: dict[str, int] = {}
    task_pre_origins: dict[str, int] = {}
    task_uq_origins: dict[str, int] = {}
    task_step: dict[str, str] = {}
    col_stats_by_group: dict[str, dict[str, list[dict[str, Any]]]] = {}
    task_fit_cols: dict[str, dict[str, tuple[float, float]]] = {}
    all_cumulative_cols: set[str] = set()
    col_roles: dict[str, str] = {}

    for task in valid_tasks:
        bench = bench_map[task.id]
        gid = task_group[task.id]
        task_step[task.id] = bench.frame.step
        intervals = bench.partitions.intervals
        ep_slices: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        total_vis = 0
        for ep in bench.task.episodes:
            rows = bench.frame.episode_rows(ep)
            times = bench.frame.time[rows]
            scored_iv = intervals.get(SCORED_STAGE, {}).get(ep)
            fit_iv = intervals.get("calibration_fit", {}).get(ep)
            uq_iv = intervals.get(LOCAL_STAGE, {}).get(ep)
            if scored_iv is not None:
                visible_end = scored_iv[0]
                keep_vis = times < visible_end
            elif uq_iv is not None:
                keep_vis = times < uq_iv[1]
            elif fit_iv is not None:
                keep_vis = times < fit_iv[1]
            else:
                keep_vis = np.zeros(times.shape, dtype=bool)
            fit_mask = (
                (times >= fit_iv[0]) & (times < fit_iv[1]) & keep_vis
                if fit_iv is not None
                else np.zeros(times.shape, dtype=bool)
            )
            uq_mask = (
                (times >= uq_iv[0]) & (times < uq_iv[1]) & keep_vis
                if uq_iv is not None
                else np.zeros(times.shape, dtype=bool)
            )
            total_vis += int(keep_vis.sum())
            ep_slices.append((rows, keep_vis, fit_mask, uq_mask))

        task_vis_rows[task.id] = total_vis
        try:
            pre_stage = calibration_pre_stage(bench)
        except ValueError:
            pre_stage = None
        task_pre_origins[task.id] = int(pre_stage[1].size) if pre_stage is not None else 0
        task_uq_origins[task.id] = int(bench.stage(LOCAL_STAGE).size)

        tset = set(task.target_names)
        fit_map: dict[str, tuple[float, float]] = {}
        for col in visible_columns(bench):
            col_arr = bench.frame.columns[col]
            role = bench.frame.specs[col].role
            vis_parts: list[np.ndarray] = []
            fit_parts: list[np.ndarray] = []
            uq_parts: list[np.ndarray] = []
            gap = 0
            is_cum = False
            for rows, keep_vis, fit_mask, uq_mask in ep_slices:
                full_col = col_arr[rows]
                ep_vis = full_col[keep_vis]
                ep_fit = full_col[fit_mask]
                ep_uq = full_col[uq_mask]
                if ep_vis.size:
                    vis_parts.append(ep_vis)
                    gap = max(gap, _max_nan_gap(ep_vis))
                    if (col not in tset) and _is_monotone_cumulative(col, ep_vis, role=role):
                        is_cum = True
                if ep_fit.size:
                    fit_parts.append(ep_fit)
                if ep_uq.size:
                    uq_parts.append(ep_uq)
            arr_vis = np.concatenate(vis_parts) if vis_parts else np.empty(0, dtype=float)
            arr_fit = np.concatenate(fit_parts) if fit_parts else np.empty(0, dtype=float)
            arr_uq = np.concatenate(uq_parts) if uq_parts else np.empty(0, dtype=float)
            cov_vis = float(np.isfinite(arr_vis).mean()) if arr_vis.size else 0.0
            cov_fit = float(np.isfinite(arr_fit).mean()) if arr_fit.size else 0.0
            fin_fit = arr_fit[np.isfinite(arr_fit)]
            sd_fit = float(np.std(fin_fit)) if fin_fit.size else 0.0
            fit_map[col] = (cov_fit, sd_fit)
            if is_cum:
                all_cumulative_cols.add(col)
            d_val = _cohen_d(arr_fit, arr_uq)
            col_roles[col] = role
            col_stats_by_group.setdefault(gid, {}).setdefault(col, []).append({
                "task": task.id,
                "cov_vis": cov_vis,
                "cov_fit": cov_fit,
                "sd_fit": sd_fit,
                "max_gap": gap,
                "is_cum": is_cum,
                "cohen_d": d_val,
                "role": role,
                "is_target": col in tset,
            })
        task_fit_cols[task.id] = fit_map

    # 2) Data-driven exogenous column risk audit (A_data: purely statistical, independent of template identifiers)
    _ = incumbent_template
    audit_findings: list[str] = []
    has_cumulative_drift = False
    for cum_col in sorted(all_cumulative_cols):
        high_cov = [
            tid for tid in task_fit_cols
            if task_fit_cols[tid].get(cum_col, (0.0, 0.0))[0] >= 0.85
        ]
        if high_cov:
            has_cumulative_drift = True
            ds_vals = [
                row["cohen_d"]
                for gid in groups
                for row in col_stats_by_group.get(gid, {}).get(cum_col, ())
                if row["task"] in high_cov and row["cohen_d"] is not None
            ]
            d_txt = ""
            if ds_vals:
                med_d = float(np.median(ds_vals))
                if abs(med_d) >= 0.80:
                    d_txt = "，fit→uq 存在强分布漂移"
                elif abs(med_d) >= COHEN_D_DRIFT_WARN:
                    d_txt = "，fit→uq 存在显著分布漂移"
            audit_findings.append(
                f"⚠ **单调累计外生列漂移风险**：`{cum_col}` 在 {len(high_cov)}/{len(valid_tasks)} 任务"
                f"覆盖率 ≥85%{d_txt}（直接作为原始特征存在跨期漂移风险，建议过滤或改步间差分）。"
            )
    for gid, tids in groups.items():
        if len(tids) < 2:
            continue
        step_s = task_step[tids[0]]
        for col, rows in sorted(col_stats_by_group.get(gid, {}).items()):
            if rows[0]["is_target"] or col in all_cumulative_cols:
                continue
            covs = [r["cov_fit"] for r in rows]
            min_c, max_c = min(covs), max(covs)
            if (max_c - min_c >= 0.20) or (min_c < 0.85 and max_c >= 0.85):
                high_cnt = sum(1 for c in covs if c >= 0.85)
                max_g = max(r["max_gap"] for r in rows)
                audit_findings.append(
                    f"⚠ **组内覆盖异质导致选列分裂**（{gid}）：`{col}` 仅在 {high_cnt}/{len(tids)} 任务达到高覆盖"
                    f"（fit 有效率 {min_c:.0%}–{max_c:.0%}，最大断档 {_fmt_gap(max_g, step_s)}），"
                    "易在同组不同任务上触发选列不一致或缺失退化。"
                )
                if len(audit_findings) >= 5:
                    break
        if len(audit_findings) >= 5:
            break

    # 3) Dual-fold residual structure profile (strictly validate stage names!)
    valid_pre: dict[str, Evaluation] = {
        tid: ev for tid, ev in (pre_evals or {}).items()
        if tid in bench_map and _is_stage_eval(ev, PRE_LOCAL_STAGE)
    }
    valid_uq: dict[str, Evaluation] = {
        tid: ev for tid, ev in (local_evals or {}).items()
        if tid in bench_map and _is_stage_eval(ev, LOCAL_STAGE)
    }
    pre_agg = _aggregate_fold_residuals(valid_pre, season_by_task) if valid_pre else {}
    uq_agg = _aggregate_fold_residuals(valid_uq, season_by_task) if valid_uq else {}
    kf_target_corrs = _profile_known_future_targets(valid_tasks, bench_map, task_group)
    residual_stats: dict[str, Any] = {"pre": pre_agg, "uq": uq_agg}
    if kf_target_corrs:
        residual_stats["known_future"] = kf_target_corrs

    # 4) Thresholdout dual-fold signal screening (pre proposal + uq 1-bit sign gate, per-run budget cap)
    call_query_cap = min(MAX_UQ_QUERIES, remaining_budget)
    confirmed_signals, pre_proposal_count, uq_queries_spent = _thresholdout_signal_screen(
        bench_map,
        task_group,
        valid_pre,
        valid_uq,
        all_cumulative_cols,
        max_uq_queries=call_query_cap,
    )
    cumulative_uq_used = already_used + uq_queries_spent
    if budget_state is not None:
        budget_state["used"] = cumulative_uq_used
        budget_state["budget"] = total_budget

    # 5) Render compact Markdown (strictly <= dynamic atlas_max_lines(n_groups))
    n_tasks = len(valid_tasks)
    n_groups = len(groups)
    max_lines = atlas_max_lines(n_groups)
    neff_note = (
        f"共 **{n_tasks}** 个训练任务，归属 **{n_groups}** 个独立数据集组（**有效独立样本 `N_eff ≈ {n_groups}`**，"
        "切勿将同组多轨迹/隔间当作独立样本）。"
        if n_groups < n_tasks
        else f"共 **{n_tasks}** 个训练任务（{n_groups} 个独立数据集组）。"
    )
    lines: list[str] = [
        "# 全域可见数据图谱与双折残差体检（零 LLM / 零隐藏期泄漏）",
        "",
        f"- **统计范围**：严格限于可见期（`calibration_fit + calibration_uq`），零访问隐藏期与留出任务。{neff_note}",
        "",
        "## 1. 按组数据规模、覆盖异质性与漂移体检",
        "",
        "| 组 (任务数) | 可见行数 min/med/max | pre/uq 起点中位数 | 显著漂移外生列 (fit→uq \\|d\\|≥0.4) |",
        "|---|---:|---:|---|",
    ]
    for g_idx, (gid, tids) in enumerate(groups.items()):
        v_rows = [task_vis_rows[tid] for tid in tids]
        pre_med = int(np.median([task_pre_origins[tid] for tid in tids]))
        uq_med = int(np.median([task_uq_origins[tid] for tid in tids]))
        drifters: list[tuple[float, str, float]] = []
        for col, rows in col_stats_by_group.get(gid, {}).items():
            if rows[0]["is_target"]:
                continue
            ds = [r["cohen_d"] for r in rows if r["cohen_d"] is not None]
            if ds:
                md = float(np.median(ds))
                if abs(md) >= COHEN_D_DRIFT_WARN:
                    drifters.append((abs(md), col, md))
        drifters.sort(reverse=True)
        drift_txt = (
            "、".join(
                f"`{c}` ({'↑强漂移' if d >= 0.80 else '↓强漂移' if d <= -0.80 else '↑漂移' if d > 0 else '↓漂移'})"
                for _, c, d in drifters[:3]
            )
            or "无显著漂移"
        )
        lines.append(
            f"| `{_short_group_label(gid, g_idx)}` ({len(tids)}) | "
            f"{min(v_rows)}/{int(np.median(v_rows))}/{max(v_rows)} | "
            f"{pre_med}/{uq_med} | {drift_txt} |"
        )

    # Patchy, cumulative, or partially covered columns (top 6 most notable across groups).
    # Uniformly ultra-sparse daily/weekly log columns (<10% coverage across every task in the group) are summarized
    # in one compact count note instead of crowding out actionable anomalies.
    notable_cols: list[tuple[int, float, str, str, str, str, str]] = []
    ultra_sparse_count = 0
    for g_idx, (gid, tids) in enumerate(groups.items()):
        step_s = task_step[tids[0]]
        for col, rows in col_stats_by_group.get(gid, {}).items():
            covs = [r["cov_vis"] for r in rows]
            min_c, med_c, max_c = min(covs), float(np.median(covs)), max(covs)
            max_g = max(r["max_gap"] for r in rows)
            is_cum = any(r["is_cum"] for r in rows)
            patchy = (max_c - min_c >= 0.20) or (min_c < 0.85 and max_c >= 0.85)
            if not is_cum and not patchy and max_c < 0.10 and not rows[0]["is_target"]:
                ultra_sparse_count += 1
                continue
            low_cov = min_c < 0.80 and not rows[0]["is_target"]
            if not (is_cum or patchy or low_cov):
                continue
            tags = []
            priority = 0
            if is_cum:
                tags.append("单调累计(需差分/过滤)")
                priority += 3
            if patchy:
                tags.append("组内断档异质")
                priority += 2
            elif low_cov:
                tags.append("低覆盖")
                priority += 1
            notable_cols.append((
                priority,
                max_c - min_c + (1.0 if is_cum else 0.0),
                f"G{g_idx + 1}",
                col,
                rows[0]["role"],
                f"{min_c:.0%}/{med_c:.0%}/{max_c:.0%}",
                f"{_fmt_gap(max_g, step_s)} | {'、'.join(tags)}",
            ))
    if notable_cols:
        notable_cols.sort(key=lambda x: (-x[0], -x[1], x[3]))
        lines += [
            "",
            "| 组 | 异常/高风险列 | 角色 | 有效率 min/med/max | 最大断档 | 风险标签 |",
            "|---|---|---|---|---:|---|",
        ]
        for _, _, gtag, col, role, cov_s, tail_s in notable_cols[:6]:
            gap_s, _, tag_s = tail_s.partition(" | ")
            lines.append(f"| {gtag} | `{col}` | {role} | {cov_s} | {gap_s} | {tag_s} |")
    if ultra_sparse_count:
        lines.append(f"- 另有 {ultra_sparse_count} 个组·列为低频稀疏日志（全组覆盖率 <10%，已被常规覆盖门槛忽略）。")

    if kf_target_corrs:
        group_tag = {gid: f"G{g_idx + 1}" for g_idx, gid in enumerate(groups)}
        # Balance across groups so every domain with known_future gets represented.
        kf_shown: list[dict[str, Any]] = []
        per_g_kf: dict[str, int] = {}
        kf_cap = min(10, max(4, 2 * n_groups))
        for item in kf_target_corrs:
            g = item["group"]
            if per_g_kf.get(g, 0) >= 2:
                continue
            per_g_kf[g] = per_g_kf.get(g, 0) + 1
            kf_shown.append(item)
            if len(kf_shown) >= kf_cap:
                break
        if kf_shown:
            lines += [
                "",
                "### 已知未来协变量与目标相关（仅 `calibration_fit` 可见期）",
                "",
                "| 组 | 格 | 已知未来列 (角色) | 关联方式 | fit 中位 r | 任务一致 |",
                "|---|---|---|---|---:|---:|",
            ]
            mode_label = {
                "delta": "r(Δy, fut−past)",
                "change": "r(Δy, fut)",
                "level": "r(y, fut)",
            }
            for item in kf_shown:
                lines.append(
                    f"| {group_tag.get(item['group'], item['group'])} | `{item['cell']}` | "
                    f"`{item['column']}` ({item['role']}) | {mode_label.get(item['mode'], item['mode'])} | "
                    f"{item['fit_med_r']:+.3f} | {item['agree']}/{item['tasks']} |"
                )

    lines += ["", "## 2. 在任模板选列审计（A_data）", ""]
    if audit_findings:
        for finding in audit_findings[:5]:
            lines.append(f"- {finding}")
    else:
        lines.append("- 未检测到单调累计列误选或组内选列分裂风险。")

    is_diurnal_cycle = all(_is_diurnal_cycle(task_step[t.id], season_by_task[t.id]) for t in valid_tasks)
    has_resid_struct = any(
        bool(agg.get(k))
        for agg in (pre_agg, uq_agg)
        for k in ("h_skill_med", "h_acf_med", "h_acf1_med", "phase_mse_share", "cross_corr_med")
    )
    lines += ["", "## 3. 双折残差结构画像（相位 MSE 占比 · 因果自相关 · 跨目标耦合）", ""]
    if has_resid_struct:
        horizons_all = sorted(set(pre_agg.get("h_skill_med", {})) | set(uq_agg.get("h_skill_med", {})))
        if horizons_all:
            lines += [
                "| 时距 | pre 中位技能 | pre 因果残差 ACF(h) | uq 门控核验（1-bit 状态，不暴露原始数值） |",
                "|---|---:|---:|---|",
            ]
            pre_acf_map = pre_agg.get("h_acf_med") or pre_agg.get("h_acf1_med") or {}
            uq_acf_map = uq_agg.get("h_acf_med") or uq_agg.get("h_acf1_med") or {}
            for h in horizons_all[:5]:
                ps = pre_agg.get("h_skill_med", {}).get(h)
                us = uq_agg.get("h_skill_med", {}).get(h)
                pa = pre_acf_map.get(h)
                ua = uq_acf_map.get(h)
                fmt = lambda v: f"{v:+.3f}" if v is not None else "–"  # noqa: E731
                uq_bits: list[str] = []
                if us is not None:
                    if ps is not None:
                        uq_bits.append("技能✓一致" if (us >= ps - 0.03 and (us >= 0.0 or ps < 0.0)) else "技能⚠弱化")
                    else:
                        uq_bits.append("技能>0" if us > 0.0 else "技能≤0")
                if ua is not None:
                    uq_bits.append(
                        "ACF⚠持续漂移" if ua > CAUSAL_ACF_DRIFT_THRESHOLD else "ACF✓平稳"
                    )
                uq_status = " / ".join(uq_bits) if uq_bits else "–"
                lines.append(f"| `h={h}` | {fmt(ps)} | {fmt(pa)} | {uq_status} |")
        p_phase = pre_agg.get("phase_mse_share", {})
        u_phase = uq_agg.get("phase_mse_share", {})
        if p_phase or u_phase:
            q_names = (
                {0: "Q1夜间", 1: "Q2上午", 2: "Q3午后", 3: "Q4傍晚"}
                if is_diurnal_cycle
                else {0: "Q1[0,S/4)", 1: "Q2[S/4,S/2)", 2: "Q3[S/2,3S/4)", 3: "Q4[3S/4,S)"}
            )
            dom_src = u_phase if u_phase else p_phase
            dom_q = max(dom_src, key=lambda k: dom_src[k])
            dom_u = max(u_phase, key=lambda k: u_phase[k]) if u_phase else None
            dom_p = max(p_phase, key=lambda k: p_phase[k]) if p_phase else None
            bits = []
            for q in range(4):
                star = "★" if q == dom_q else ""
                if q in p_phase:
                    bits.append(f"{q_names[q]}{star} pre {p_phase[q]:.0%}")
                elif q in u_phase:
                    bits.append(f"{q_names[q]}{star}")
            uq_peak_note = (
                "（uq 同峰确认）"
                if (dom_u is not None and dom_p is not None and dom_u == dom_p)
                else ("（uq 主峰定性确认）" if dom_u is not None else "")
            )
            lines.append(f"- **相位归一化 MSE 占比**（★ 主误差源{uq_peak_note}）：{'；'.join(bits)}。")
        p_cc = pre_agg.get("cross_corr_med", {})
        u_cc = uq_agg.get("cross_corr_med", {})
        coupled: list[str] = []
        for pair in sorted(set(p_cc) | set(u_cc)):
            pv, uv = p_cc.get(pair), u_cc.get(pair)
            if pv is not None and uv is not None and pv * uv > 0 and min(abs(pv), abs(uv)) >= 0.15:
                coupled.append(f"`{pair[0]}↔{pair[1]}` (pre {pv:+.2f}，uq 同号确认)")
            elif pv is not None and uv is None and abs(pv) >= 0.20:
                coupled.append(f"`{pair[0]}↔{pair[1]}` (pre {pv:+.2f})")
        if coupled:
            lines.append(f"- **跨目标同刻残差耦合**：{'；'.join(coupled[:4])}（单目标独立残差漏捕联合动力学）。")
    else:
        lines.append("- （尚无可用的在任模板双折残差统计，已跳过残差结构画像。）")

    lines += ["", "## 4. 双折门控未捕获信号（Thresholdout：pre 提议 + uq 1-bit 同号门控）", ""]
    if not valid_pre:
        lines.append("- （`calibration_pre` 不可用，跳过特征挖掘；严禁单用 `calibration_uq` 扫描原始残差。）")
    elif valid_uq and remaining_budget <= 0:
        lines.append(
            f"- 本次运行 `uq` 门控查询预算已耗尽（{cumulative_uq_used}/{total_budget}），"
            "已停止自适应查询 `calibration_uq`（防止跨代过拟合验证折）。"
        )
    elif not confirmed_signals:
        lines.append(
            f"- `pre` 初筛提议 {pre_proposal_count} 条，经 `uq` 1-bit 同号门控"
            f"（运行预算 {cumulative_uq_used}/{total_budget}）后确认 0 条跨组稳健信号"
            "（已过滤短期窗口伪信号，未暴露 `uq` 原始数值）。"
        )
    else:
        mode_note = (
            f"`pre` 初筛 {pre_proposal_count} 条 → `uq` 1-bit 同号门控"
            f"（运行预算 {cumulative_uq_used}/{total_budget}）确认 **{len(confirmed_signals)}** 条"
            "（仅输出 `pre` 统计与 1-bit 门控状态，物理零暴露 `uq` 原始残差/幅值）："
            if valid_uq
            else f"`pre` 初筛 {pre_proposal_count} 条（无 `uq` 复折，仅作初步线索）："
        )
        lines += [
            mode_note,
            "",
            "| 格 | 因果探针特征 | pre 中位 r(y−ŷ) | pre 任务/组 | 门控 | 建模含义 |",
            "|---|---|---:|---:|---|---|",
        ]
        for sig in confirmed_signals[:MAX_CONFIRMED_SIGNALS]:
            gate_txt = "✓ uq同号" if sig.get("uq_confirmed") is True else "待复折"
            lines.append(
                f"| `{sig['cell']}` | `{sig['probe']}` | {sig['pre_med_r']:+.3f} | "
                f"{sig['pre_agree']}/{sig['pre_tasks']} ({sig['pre_groups']}组) | "
                f"{gate_txt} | {sig['implication']} |"
            )

    # Hard <= dynamic atlas_max_lines(n_groups) guard
    if len(lines) > max_lines:
        lines = [*lines[: max_lines - 1], f"…（图谱已按 {max_lines} 行上限截断）"]
    markdown = "\n".join(lines) + "\n"

    # 6) Strictly sanitized methodological bottleneck bullets for discovery.py
    disc_bullets: list[str] = []
    # Dominant daytime/peak MSE phase
    u_phase = uq_agg.get("phase_mse_share", {})
    p_phase = pre_agg.get("phase_mse_share", {})
    dom_phase_src = u_phase if u_phase else p_phase
    if dom_phase_src:
        dom_q = max(dom_phase_src, key=lambda k: dom_phase_src[k])
        if dom_phase_src[dom_q] >= 0.30:
            phase_desc = (
                {
                    0: "夜间/黎明前低谷相位（Q1）",
                    1: "上午爬坡过渡相位（Q2）",
                    2: "正午/午后峰值相位（Q3）",
                    3: "傍晚入夜过渡相位（Q4）",
                }[dom_q]
                if is_diurnal_cycle
                else f"周期第 {dom_q + 1} 相位象限（Q{dom_q + 1}）"
            )
            phase_pct_txt = (
                f"（pre 归一化 MSE 占比达 {p_phase[dom_q]:.0%}）" if dom_q in p_phase else "（显著能量集中）"
            )
            disc_bullets.append(
                f"误差能量高度集中在{phase_desc}{phase_pct_txt}："
                "优先检索条件异方差/分时段状态门控（regime-switching / phase gating）或非线性驱动耦合残差方法。"
            )
    # Persistent multi-step causal lag-h residual ACF(h) = corr(e_{t|t-h}, e_{t+h|t})
    pre_acf_src = pre_agg.get("h_acf_med") or pre_agg.get("h_acf1_med") or {}
    uq_acf_src = uq_agg.get("h_acf_med") or uq_agg.get("h_acf1_med") or {}
    pre_long_acfs = [v for h, v in pre_acf_src.items() if h > 1 and v > CAUSAL_ACF_DRIFT_THRESHOLD]
    uq_long_acfs = [v for h, v in uq_acf_src.items() if h > 1 and v > CAUSAL_ACF_DRIFT_THRESHOLD]
    if pre_long_acfs or uq_long_acfs:
        acf_txt = (
            f"（pre 中位数最高约 {max(pre_long_acfs):+.2f} > 0.25）"
            if pre_long_acfs
            else "（> 0.25 漂移阈值）"
        )
        disc_bullets.append(
            f"中长预报时距（h > 1）存在显著因果非重叠误差自相关 ACF(h){acf_txt}："
            "优先检索直接多步（direct multi-horizon）状态空间、ARIMAX/误差校正（error-correction）或在线漂移适应方法。"
        )
    # Cross-target residual coupling
    p_cc = pre_agg.get("cross_corr_med", {})
    u_cc = uq_agg.get("cross_corr_med", {})
    has_cross_coupling = any(
        (pv is not None and uv is not None and pv * uv > 0 and min(abs(pv), abs(uv)) >= 0.15)
        or (pv is not None and uv is None and abs(pv) >= 0.20)
        for pair in (set(p_cc) | set(u_cc))
        for pv, uv in [(p_cc.get(pair), u_cc.get(pair))]
    )
    if has_cross_coupling:
        disc_bullets.append(
            "多目标同刻残差呈现跨折稳定的显著相关性（联合状态动力学漏捕）："
            "优先检索多输出联合预测（multi-output / vector autoregressive / cross-target residual coupling）方法。"
        )
    # Confirmed Thresholdout signal families
    sig_kinds = {s["kind"] for s in confirmed_signals}
    if any(s["kind"] == "self_level" and s["sign"] < 0 and s["horizon"] > 1 for s in confirmed_signals):
        disc_bullets.append(
            "长时距残差与当前目标状态呈跨组一致负相关（极端态均值回归欠阻尼）：优先检索带均值回归阻尼"
            "（mean-reverting / Ornstein-Uhlenbeck / horizon-dependent shrinkage）的多步预测结构。"
        )
    if sig_kinds & {"self_ystep", "exog_ystep"}:
        disc_bullets.append(
            "短时距残差对昨日同时段步间跃变（seasonal first-difference / diurnal ramp）存在跨组一致漏捕信号："
            "优先检索融合季节差分斜率特征的轻量线性-树混合残差模型。"
        )
    if sig_kinds & {"future_level", "future_delta"}:
        disc_bullets.append(
            "残差与已知未来控制/预报协变量存在跨折一致未捕获相关："
            "优先检索带已知未来协变量（known-future ARX / step-response delta / covariate-conditioned）多步预测结构。"
        )
    if sig_kinds & {"exog_level", "exog_same_phase", "exog_diff1"}:
        disc_bullets.append(
            "中长时距残差与外生环境/控制变量仍存在跨组一致未捕获相关："
            "优先检索带滞后外生变量选择（ARX / exogenous lag-selected GBDT or regularized linear）方法。"
        )
    has_strong_drift = any(
        abs(float(np.median([r["cohen_d"] for r in rows if r["cohen_d"] is not None]))) >= 0.60
        for gid in groups
        for rows in col_stats_by_group.get(gid, {}).values()
        if not rows[0]["is_target"] and any(r["cohen_d"] is not None for r in rows)
    )
    if has_cumulative_drift:
        disc_bullets.append(
            "存在非平稳/单调累计外生协变量的跨期漂移（covariate shift）："
            "优先检索非平稳协变量差分去趋势与分布漂移鲁棒正则化（non-stationary covariate shift adaptation）方案。"
        )
    elif has_strong_drift:
        disc_bullets.append(
            "外生协变量存在显著的跨期分布漂移（covariate shift）："
            "优先检索分布漂移鲁棒正则化与在线适应（non-stationary covariate shift adaptation）方法。"
        )
    sanitized_bullets = tuple(
        item for item in (sanitize_discovery_text(b, valid_tasks) for b in disc_bullets) if item
    )

    return DataAtlas(
        markdown=markdown,
        discovery_bullets=sanitized_bullets,
        confirmed_signals=tuple(confirmed_signals),
        audit_findings=tuple(audit_findings),
        residual_stats=residual_stats,
        groups=groups,
        uq_queries_used=cumulative_uq_used,
        uq_queries_budget=total_budget,
    )


__all__ = [
    "ATLAS_MAX_LINES",
    "ATLAS_MAX_LINES_CAP",
    "MAX_UQ_QUERIES",
    "MAX_UQ_QUERIES_PER_RUN",
    "DataAtlas",
    "atlas_max_lines",
    "build_data_atlas",
    "discovery_forbidden_terms",
    "is_diurnal_cycle",
    "sanitize_discovery_text",
]
