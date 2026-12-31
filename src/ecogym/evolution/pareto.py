"""Multi-objective Pareto archive, 3-niche island table, and complementary crossover selection.

Single-trunk hill climbing (comparing every candidate solely against one incumbent across
all tasks) collapses onto one model family and orphans non-adopted stepping stones as soon
as a sibling is adopted. This module maintains a stateless run-internal archive projected
onto comparable absolute scores, AST model families, and error correlations, computing:
- cross-generation non-dominated Pareto fronts and complementary crossover pairs;
- a 3-niche island table (Island 0: CMP-weighted stepping stones decaying stagnant clades;
  Island 1: heterogeneous / low-err_corr niche with widened score-drop tolerance;
  Island 2: weakest-horizon / weakest-group specialist);
- domain-agnostic operator schedules, model-family inventories, and structural directives.
"""

from __future__ import annotations

import ast
import json
import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..data.spec import parse_step_seconds
from ..episodes.judge import score_usable
from ..episodes.models import ALL_MODEL_TOOLS
from ..kernel.canonical import finite_float
from .ancestry import resolve_candidate_origin
from .fold import (
    EVAL_SCALE_EPISODE,
    EVAL_SCALE_TEMPLATE,
    SCORED_STATUSES,
    finished_rounds,
    round_episodes,
    round_eval_scale,
)
from .records import is_same_run_reuse

HorizonKey = int | str


def is_disqualified_elite_decision(
    reason: str,
    decision: Mapping[str, Any],
    *,
    passed: bool = False,
) -> bool:
    """Single source of truth for gate-disqualified candidates shared by ``beam.py`` and ``pareto.py``."""

    r = str(reason or "").strip()
    if (
        r.startswith("missing_tasks")
        or r == "pruned_after_replicate_0"
        or r.startswith("probe_gate_failed")
        or r == "probe_failed"
        or r.startswith("diagnostic_")
        or r.startswith("under_replicated_timeout")
    ):
        return True
    return bool(
        not passed
        and (decision.get("probe_passed") is False or decision.get("diagnostic_passed") is False)
    )


def _completed_rounds(view: Mapping[str, Any], *, include_gen0: bool = True) -> list[dict[str, Any]]:
    """Canonical finished rounds via ``fold.finished_rounds`` (tolerating legacy fixtures omitting ``finished``)."""

    raw = [r for r in (view.get("rounds") or ()) if isinstance(r, Mapping)]
    if not raw:
        return []
    normalized = [{**r, "finished": bool(r.get("finished", True))} for r in raw]
    return finished_rounds({"rounds": normalized}, include_gen0=include_gen0)


def _parse_horizon_key(raw: Any) -> HorizonKey | None:
    """Parse a horizon key into an ``int`` (bare numeric step) or canonical ``'<unit>:<h>'`` string."""

    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw > 0 else None
    s = str(raw).strip()
    if not s:
        return None
    if s.isdigit():
        val = int(s)
        return val if val > 0 else None
    if ":" in s:
        unit, _, h_part = s.rpartition(":")
        unit = unit.strip()
        h_part = h_part.strip()
        if unit and h_part.isdigit():
            h_val = int(h_part)
            if h_val > 0:
                return f"{unit}:{h_val}"
    return None


def _horizon_step_count(key: HorizonKey) -> int:
    parsed = _parse_horizon_key(key)
    if isinstance(parsed, int):
        return parsed
    if isinstance(parsed, str) and ":" in parsed:
        _, _, h_part = parsed.rpartition(":")
        if h_part.isdigit():
            return int(h_part)
    return 0


def _horizon_sort_key(key: HorizonKey) -> tuple[int, int, str, int, str]:
    """Unified deterministic sort key for ``int | str`` horizon keys with no mixed-type ``TypeError``."""

    parsed = _parse_horizon_key(key)
    if isinstance(parsed, int):
        return (0, 0, "", parsed, str(parsed))
    if isinstance(parsed, str) and ":" in parsed:
        unit, _, h_part = parsed.rpartition(":")
        try:
            unit_secs = parse_step_seconds(unit)
        except ValueError:
            unit_secs = 10**12
        return (1, unit_secs, unit, int(h_part), parsed)
    s = str(key)
    return (2, 10**12, s, 0, s)

HETERO_DROP_FLOOR = -0.03
SPECIALIST_DROP_FLOOR = -0.025
HETERO_DROP_RATIO = 0.15
SPECIALIST_DROP_RATIO = 0.12
BEHAVIOR_DIST_MIN = 0.015
CLADE_STAGNANT_CHILDREN = 2
CLADE_EVICT_CHILDREN = 3
CLADE_STAGNANT_MIN_GAIN = 0.001
BEHAVIORAL_BASIN_MAX_TASK_DIFF = 0.0015
BEHAVIORAL_BASIN_REGRESS_FLOOR = -0.005
MAX_VERSION_TASK_ROWS = 12
TEMPLATE_TASK_CRASH_THRESHOLD = -0.03  # severe per-task template-direct drop vs incumbent or prior best


def behavior_distance(
    err_corr: float | None = None,
    pred_rms_dist: float | None = None,
) -> float | None:
    """Dimensionless behavioral distance combining error decorrelation ``(1 - err_corr)`` and normalized
    prediction RMS distance (strictly invariant to target affine scaling and internal variable renaming)."""

    ec = finite_float(err_corr)
    rms = finite_float(pred_rms_dist)
    d_corr = max(0.0, min(2.0, 1.0 - ec)) if ec is not None else None
    d_rms = max(0.0, min(2.0, rms)) if rms is not None else None
    if d_corr is not None and d_rms is not None:
        return round(0.5 * d_corr + 0.5 * d_rms, 6)
    if d_corr is not None:
        return round(d_corr, 6)
    if d_rms is not None:
        return round(d_rms, 6)
    return None


def prediction_rms_distance(
    cand_evals: Mapping[str, Any] | None,
    inc_evals: Mapping[str, Any] | None,
) -> float | None:
    """Affine-invariant normalized prediction RMS distance between candidate and incumbent evaluations:
    mean across shared tasks/cells of ``RMS(pred_cand - pred_inc) / max(RMS(obs - pred_inc), std(obs), eps)``."""

    if not cand_evals or not inc_evals:
        return None
    ratios: list[float] = []
    for tid in sorted(set(cand_evals) & set(inc_evals)):
        c_ev = cand_evals[tid]
        i_ev = inc_evals[tid]
        c_pred = getattr(c_ev, "predicted", None)
        i_pred = getattr(i_ev, "predicted", None)
        i_stage = getattr(i_ev, "stage", None)
        obs = getattr(i_stage, "observed", None) if i_stage is not None else None
        if c_pred is None or i_pred is None or obs is None:
            continue
        cp = np.asarray(c_pred, dtype=np.float64)
        ip = np.asarray(i_pred, dtype=np.float64)
        ob = np.asarray(obs, dtype=np.float64)
        if cp.ndim != 2 or cp.shape != ip.shape or cp.shape != ob.shape:
            continue
        for ci in range(cp.shape[0]):
            mask = np.isfinite(cp[ci]) & np.isfinite(ip[ci]) & np.isfinite(ob[ci])
            if int(mask.sum()) < 4:
                continue
            diff_rms = float(np.sqrt(np.mean((cp[ci, mask] - ip[ci, mask]) ** 2)))
            err_rms = float(np.sqrt(np.mean((ob[ci, mask] - ip[ci, mask]) ** 2)))
            obs_sd = float(np.std(ob[ci, mask]))
            denom = max(err_rms, obs_sd)
            if denom <= 1e-12:
                continue
            ratios.append(diff_rms / denom)
    if not ratios:
        return None
    return round(float(sum(ratios) / len(ratios)), 6)


def relative_drop_floor(
    incumbent_score: float | None,
    points: Sequence[ArchivePoint] = (),
    *,
    ratio: float = HETERO_DROP_RATIO,
    default_floor: float = HETERO_DROP_FLOOR,
    max_abs_floor: float = 0.05,
    min_abs_floor: float = 0.002,
) -> float:
    """Scale-adaptive score-drop tolerance proportional to incumbent skill & remaining headroom."""

    inc = finite_float(incumbent_score)
    scale: float | None = None
    if inc is not None and inc > 0.0:
        headroom = max(0.05, 1.0 - inc) if inc < 1.0 else inc
        scale = min(inc, headroom)
    else:
        abs_vals = [v for pt in points if (v := finite_float(pt.abs_score)) is not None]
        if abs_vals:
            ref_abs = max(abs_vals)
            if ref_abs > 1e-6:
                headroom = max(0.05, 1.0 - ref_abs) if ref_abs < 1.0 else ref_abs
                scale = min(ref_abs, headroom)
            elif len(abs_vals) >= 2:
                spread = max(abs_vals) - min(abs_vals)
                if spread > 1e-6:
                    scale = spread
    if scale is None or scale <= 1e-6:
        return float(default_floor)
    return round(-min(max_abs_floor, max(min_abs_floor, float(ratio) * scale)), 6)

_FAMILY_LABELS: dict[str, str] = {
    "linear_ridge": "线性/正则回归 (Ridge/ElasticNet/Huber/OLS)",
    "gbdt": "梯度提升树 (GBDT/HistGBT/LightGBM/XGBoost)",
    "random_forest": "随机森林/极端随机树 (ExtraTrees/RandomForest)",
    "mlp_neural": "多层感知机/神经网络 (MLP/Torch)",
    "kernel_svm": "核方法/支持向量回归 (SVR/KernelRidge/Nystroem)",
    "knn_local": "局部近邻/相似状态检索 (KNN)",
    "pls_factor": "潜因子/多输出降维回归 (PLS/PCA)",
    "state_space": "状态空间/经典时序 (SARIMAX/ETS/Kalman/VAR)",
    "spline_gam": "平滑样条/广义加性基 (Spline/GAM/Poly)",
    "quantile_robust": "分位数/强鲁棒回归 (Quantile/RANSAC/TheilSen)",
    "tsfm_foundation": "开源时序预测基座 (Chronos/TimesFM/TiRex)",
    "tabfm_foundation": "开源表格上下文基座 (TabPFNv2/TabICLv2)",
    "deep_ts": "深度时序网络 (PatchTST/DLinear/iTransformer/TimeXer)",
    "deep_tabular": "深度表格网络 (TabM/RealMLP)",
    "sciml_neural": "科学计算神经动力学模型 (MiRNN/NSM-UDE)",
    "standalone_artifact": "独立训练模型制品 (Standalone Artifact)",
    "custom_model": "自定义因果模型 (fit_custom_model/predict_custom_model)",
}

_FAMILY_TOKENS: tuple[tuple[str, frozenset[str]], ...] = (
    (
        "linear_ridge",
        frozenset({
            "Ridge", "RidgeCV", "Lasso", "LassoCV", "ElasticNet", "ElasticNetCV",
            "HuberRegressor", "BayesianRidge", "SGDRegressor", "LinearRegression",
            "Lars", "LassoLars", "OrthogonalMatchingPursuit", "OLS", "WLS", "GLS",
        }),
    ),
    (
        "gbdt",
        frozenset({
            "HistGradientBoostingRegressor", "GradientBoostingRegressor",
            "LGBMRegressor", "XGBRegressor", "CatBoostRegressor",
            "lightgbm", "xgboost", "catboost",
        }),
    ),
    (
        "random_forest",
        frozenset({
            "ExtraTreesRegressor", "RandomForestRegressor",
            "BaggingRegressor", "DecisionTreeRegressor",
        }),
    ),
    (
        "mlp_neural",
        frozenset({"MLPRegressor", "torch", "nn"}),
    ),
    (
        "kernel_svm",
        frozenset({
            "SVR", "NuSVR", "LinearSVR", "KernelRidge",
            "GaussianProcessRegressor", "Nystroem", "RBFSampler",
        }),
    ),
    (
        "knn_local",
        frozenset({"KNeighborsRegressor", "RadiusNeighborsRegressor"}),
    ),
    (
        "pls_factor",
        frozenset({"PLSRegression", "CCA", "PCA", "TruncatedSVD", "FactorAnalysis"}),
    ),
    (
        "state_space",
        frozenset({
            "ARIMA", "SARIMAX", "ExponentialSmoothing", "SimpleExpSmoothing",
            "Holt", "UnobservedComponents", "VAR", "AutoReg", "statsmodels",
        }),
    ),
    (
        "spline_gam",
        frozenset({
            "SplineTransformer", "BSpline", "UnivariateSpline",
            "LSQUnivariateSpline", "PolynomialFeatures", "CubicSpline",
        }),
    ),
    (
        "quantile_robust",
        frozenset({"QuantileRegressor", "RANSACRegressor", "TheilSenRegressor"}),
    ),
)

_LINALG_SOLVERS = frozenset({"solve", "lstsq", "cho_solve", "pinv"})
_ECOGYM_MODEL_CALLS = frozenset({"forecast_tsfm", "forecast_tsfm_batch", "fit_tabular", "fit_sequence"})
_ECOGYM_ARTIFACT_CALLS = frozenset({"predict_artifact", "load_artifact_tensors"})
_ECOGYM_CUSTOM_MODEL_CALLS = frozenset({"fit_custom_model", "predict_custom_model"})
_MODE_B_RUNTIME_FAMILIES = frozenset({
    "tsfm_foundation",
    "tabfm_foundation",
    "deep_ts",
    "deep_tabular",
    "sciml_neural",
    "standalone_artifact",
    "custom_model",
})
_NON_BLACKLISTABLE_TRANSPORT_TAGS = frozenset({"standalone_artifact"})

_UNKNOWN_CONST = object()
_DICT_MUTATING_METHODS = frozenset({"update", "pop", "popitem", "clear", "setdefault"})
_TERMINATING_STMTS = (ast.Return, ast.Raise, ast.Break, ast.Continue)


def _eval_const_expr(node: ast.AST | None, env: Mapping[str, Any]) -> Any:
    """Evaluate a pure static constant expression (scalars, dicts, tuples, comparisons, bool ops)."""

    if node is None:
        return _UNKNOWN_CONST
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (bool, int, float, str, bytes, type(None))):
            return node.value
        return _UNKNOWN_CONST
    if isinstance(node, ast.Name):
        return env.get(node.id, _UNKNOWN_CONST)
    if isinstance(node, ast.UnaryOp):
        operand = _eval_const_expr(node.operand, env)
        if operand is _UNKNOWN_CONST:
            return _UNKNOWN_CONST
        if isinstance(node.op, ast.Not):
            return not bool(operand)
        if isinstance(node.op, ast.USub) and isinstance(operand, (int, float)) and not isinstance(operand, bool):
            return -operand
        if isinstance(node.op, ast.UAdd) and isinstance(operand, (int, float)) and not isinstance(operand, bool):
            return +operand
        return _UNKNOWN_CONST
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        items: list[Any] = []
        for elt in node.elts:
            val = _eval_const_expr(elt, env)
            if val is _UNKNOWN_CONST:
                return _UNKNOWN_CONST
            items.append(val)
        if isinstance(node, ast.Tuple):
            return tuple(items)
        if isinstance(node, ast.List):
            return items
        try:
            return frozenset(items)
        except TypeError:
            return _UNKNOWN_CONST
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k_node, v_node in zip(node.keys, node.values, strict=True):
            if k_node is None:
                return _UNKNOWN_CONST
            k_val = _eval_const_expr(k_node, env)
            if k_val is _UNKNOWN_CONST:
                return _UNKNOWN_CONST
            v_val = _eval_const_expr(v_node, env)
            try:
                out[k_val] = v_val
            except TypeError:
                return _UNKNOWN_CONST
        return out
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "dict" and not node.args:
            out_kw: dict[str, Any] = {}
            for kw in node.keywords:
                if kw.arg is None:
                    return _UNKNOWN_CONST
                v_val = _eval_const_expr(kw.value, env)
                out_kw[kw.arg] = v_val
            return out_kw
        if (
            isinstance(node.func, ast.Name)
            and node.func.id in ("bool", "int", "float", "str", "len")
            and len(node.args) == 1
            and not node.keywords
        ):
            arg_val = _eval_const_expr(node.args[0], env)
            if arg_val is _UNKNOWN_CONST:
                return _UNKNOWN_CONST
            try:
                if node.func.id == "bool":
                    return bool(arg_val)
                if node.func.id == "int":
                    return int(arg_val)
                if node.func.id == "float":
                    return float(arg_val)
                if node.func.id == "str":
                    return str(arg_val)
                if node.func.id == "len" and isinstance(arg_val, (str, bytes, tuple, list, dict, set, frozenset)):
                    return len(arg_val)
            except (TypeError, ValueError):
                return _UNKNOWN_CONST
            return _UNKNOWN_CONST
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and 1 <= len(node.args) <= 2
            and not node.keywords
        ):
            recv = _eval_const_expr(node.func.value, env)
            if isinstance(recv, dict):
                key_val = _eval_const_expr(node.args[0], env)
                if key_val is _UNKNOWN_CONST:
                    return _UNKNOWN_CONST
                try:
                    found_in_recv = key_val in recv
                except TypeError:
                    return _UNKNOWN_CONST
                if found_in_recv:
                    return recv[key_val]
                if len(node.args) == 2:
                    return _eval_const_expr(node.args[1], env)
                return None
        return _UNKNOWN_CONST
    if isinstance(node, ast.Subscript):
        container = _eval_const_expr(node.value, env)
        key_val = _eval_const_expr(node.slice, env)
        if isinstance(container, dict) and key_val is not _UNKNOWN_CONST:
            try:
                return container.get(key_val, _UNKNOWN_CONST)
            except TypeError:
                return _UNKNOWN_CONST
        if isinstance(container, (tuple, list)) and isinstance(key_val, int) and not isinstance(key_val, bool):
            try:
                return container[key_val]
            except IndexError:
                return _UNKNOWN_CONST
        return _UNKNOWN_CONST
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            last_val: Any = True
            for val_node in node.values:
                val = _eval_const_expr(val_node, env)
                if val is _UNKNOWN_CONST:
                    return _UNKNOWN_CONST
                if not bool(val):
                    return val
                last_val = val
            return last_val
        if isinstance(node.op, ast.Or):
            last_val = False
            for val_node in node.values:
                val = _eval_const_expr(val_node, env)
                if val is _UNKNOWN_CONST:
                    return _UNKNOWN_CONST
                if bool(val):
                    return val
                last_val = val
            return last_val
        return _UNKNOWN_CONST
    if isinstance(node, ast.Compare):
        left = _eval_const_expr(node.left, env)
        if left is _UNKNOWN_CONST:
            return _UNKNOWN_CONST
        cur = left
        for op, comp_node in zip(node.ops, node.comparators, strict=True):
            right = _eval_const_expr(comp_node, env)
            if right is _UNKNOWN_CONST:
                return _UNKNOWN_CONST
            try:
                if isinstance(op, ast.Eq):
                    ok = cur == right
                elif isinstance(op, ast.NotEq):
                    ok = cur != right
                elif isinstance(op, ast.Lt):
                    ok = cur < right
                elif isinstance(op, ast.LtE):
                    ok = cur <= right
                elif isinstance(op, ast.Gt):
                    ok = cur > right
                elif isinstance(op, ast.GtE):
                    ok = cur >= right
                elif isinstance(op, ast.Is):
                    ok = cur is right
                elif isinstance(op, ast.IsNot):
                    ok = cur is not right
                elif isinstance(op, ast.In):
                    ok = cur in right
                elif isinstance(op, ast.NotIn):
                    ok = cur not in right
                else:
                    return _UNKNOWN_CONST
            except TypeError:
                return _UNKNOWN_CONST
            if not ok:
                return False
            cur = right
        return True
    return _UNKNOWN_CONST


def _eval_truthiness(node: ast.AST | None, env: Mapping[str, Any]) -> bool | None:
    """Return ``True``/``False`` when ``node`` is statically truthy/falsy, else ``None``."""

    if node is None:
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        inner = _eval_truthiness(node.operand, env)
        return (not inner) if inner is not None else None
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            all_known_true = True
            for val_node in node.values:
                tv = _eval_truthiness(val_node, env)
                if tv is False:
                    return False
                if tv is None:
                    all_known_true = False
            return True if all_known_true else None
        if isinstance(node.op, ast.Or):
            all_known_false = True
            for val_node in node.values:
                tv = _eval_truthiness(val_node, env)
                if tv is True:
                    return True
                if tv is None:
                    all_known_false = False
            return False if all_known_false else None
    val = _eval_const_expr(node, env)
    if val is _UNKNOWN_CONST:
        return None
    return bool(val)


def _extract_module_constants(tree: ast.Module) -> dict[str, Any]:
    """Extract unambiguous, unmutated module-level scalar/dict constant bindings."""

    top_assign_counts: dict[str, int] = {}
    mutated_names: set[str] = set()
    mutated_keys: dict[str, set[Any]] = {}

    def _mark_target(tgt: ast.AST) -> None:
        if isinstance(tgt, ast.Name):
            mutated_names.add(tgt.id)
        elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
            key_val = _eval_const_expr(tgt.slice, {})
            if key_val is _UNKNOWN_CONST:
                mutated_names.add(tgt.value.id)
            else:
                try:
                    hash(key_val)
                    mutated_keys.setdefault(tgt.value.id, set()).add(key_val)
                except TypeError:
                    mutated_names.add(tgt.value.id)
        elif isinstance(tgt, (ast.Tuple, ast.List)):
            for elt in tgt.elts:
                _mark_target(elt)

    # Identify top-level single assignments vs reassignments/mutations anywhere in module
    top_stmts_set = set(tree.body)
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    top_assign_counts[tgt.id] = top_assign_counts.get(tgt.id, 0) + 1
                else:
                    _mark_target(tgt)
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name):
                top_assign_counts[stmt.target.id] = top_assign_counts.get(stmt.target.id, 0) + 1
            else:
                _mark_target(stmt.target)
        elif isinstance(stmt, ast.AugAssign):
            _mark_target(stmt.target)
        elif isinstance(stmt, ast.Delete):
            for tgt in stmt.targets:
                _mark_target(tgt)

    # Any global declaration, subscript/method mutation of a dict, or nested top-level assignment marks it mutable
    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            mutated_names.update(node.names)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
            _mark_target(node)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _DICT_MUTATING_METHODS
            and isinstance(node.func.value, ast.Name)
        ):
            mutated_names.add(node.func.value.id)

    def _scan_nested_module_writes(stmts: Sequence[ast.stmt]) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if st not in top_stmts_set:
                if isinstance(st, ast.Assign):
                    for tgt in st.targets:
                        _mark_target(tgt)
                elif isinstance(st, (ast.AnnAssign, ast.AugAssign)):
                    _mark_target(st.target)
                elif isinstance(st, ast.Delete):
                    for tgt in st.targets:
                        _mark_target(tgt)
            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(st, attr, None)
                if isinstance(sub, list):
                    _scan_nested_module_writes(sub)
            for handler in getattr(st, "handlers", ()) or ():
                if isinstance(handler, ast.ExceptHandler):
                    _scan_nested_module_writes(handler.body)

    _scan_nested_module_writes(tree.body)
    for name, count in top_assign_counts.items():
        if count > 1:
            mutated_names.add(name)

    const_env: dict[str, Any] = {}
    for stmt in tree.body:
        target: ast.AST | None = None
        value: ast.AST | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            target, value = stmt.target, stmt.value
        if isinstance(target, ast.Name) and target.id not in mutated_names:
            val = _eval_const_expr(value, const_env)
            if val is not _UNKNOWN_CONST:
                if isinstance(val, dict) and target.id in mutated_keys:
                    val = {k: (_UNKNOWN_CONST if k in mutated_keys[target.id] else v) for k, v in val.items()}
                const_env[target.id] = val
    return const_env


def _stmt_terminates(stmts: Sequence[ast.stmt]) -> bool:
    return bool(stmts) and isinstance(stmts[-1], _TERMINATING_STMTS)


def _is_private_name(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _extract_target_names(target: ast.AST, out: set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _extract_target_names(elt, out)
    elif isinstance(target, ast.Starred):
        _extract_target_names(target.value, out)


def _function_local_shadowed_names(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Return parameter and locally bound variable names in ``fn_node`` (excluding ``global`` declarations)."""

    bound: set[str] = set()
    args = fn_node.args
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        bound.add(arg.arg)
    if args.vararg is not None:
        bound.add(args.vararg.arg)
    if args.kwarg is not None:
        bound.add(args.kwarg.arg)

    globals_decl: set[str] = set()

    def _walk_scope(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            return
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, ast.Global):
            globals_decl.update(node.names)
            return
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                _extract_target_names(tgt, bound)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.For, ast.AsyncFor)):
            _extract_target_names(node.target, bound)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    _extract_target_names(item.optional_vars, bound)
        elif isinstance(node, ast.ExceptHandler):
            if node.name:
                bound.add(node.name)
        elif isinstance(node, ast.NamedExpr):
            _extract_target_names(node.target, bound)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name != "*":
                    bound.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.Delete):
            for tgt in node.targets:
                _extract_target_names(tgt, bound)
        elif (
            (hasattr(ast, "MatchAs") and isinstance(node, ast.MatchAs) and node.name)
            or (hasattr(ast, "MatchStar") and isinstance(node, ast.MatchStar) and node.name)
        ):
            bound.add(node.name)
        elif hasattr(ast, "MatchMapping") and isinstance(node, ast.MatchMapping) and node.rest:
            bound.add(node.rest)
        for child in ast.iter_child_nodes(node):
            _walk_scope(child)

    for st in fn_node.body:
        _walk_scope(st)
    bound -= globals_decl
    return bound


def collect_live_ast_modules(
    trees: Sequence[ast.Module],
) -> list[tuple[ast.Module, dict[str, Any], list[ast.AST]]]:
    """Prune statically false ``if``/``IfExp``/``while`` branches and unreachable helper definitions.

    Across all provided module ASTs, evaluates unambiguous module-level scalar/dict constants (such as
    ``CONFIG = {"use_trees": False, "tsfm_model": None}`` or ``TREE_BLEND = 0.0``), skips statically dead
    branches, respects function-scope shadowing of module constants, and performs cross-file fixed-point
    reachability over private helpers (``_helper``) and non-protocol helper methods on Predictor classes
    (classes defining both ``fit`` and ``forecast``).
    """

    const_envs = [_extract_module_constants(tree) for tree in trees]
    live_nodes_per_tree: list[list[ast.AST]] = [[] for _ in trees]
    global_refs: set[str] = set()
    # name -> list of (tree_index, def_node, is_class, enclosing_env)
    deferred: dict[str, list[tuple[int, ast.AST, bool, Mapping[str, Any]]]] = {}

    def _visit_expr_or_node(node: ast.AST, tree_idx: int, env: Mapping[str, Any]) -> None:
        out = live_nodes_per_tree[tree_idx]
        if isinstance(node, ast.If):
            out.append(node)
            _visit_expr_or_node(node.test, tree_idx, env)
            tv = _eval_truthiness(node.test, env)
            if tv is False:
                _visit_stmts(node.orelse, tree_idx, env)
            elif tv is True:
                _visit_stmts(node.body, tree_idx, env)
            else:
                _visit_stmts(node.body, tree_idx, env)
                _visit_stmts(node.orelse, tree_idx, env)
            return
        if isinstance(node, ast.IfExp):
            out.append(node)
            _visit_expr_or_node(node.test, tree_idx, env)
            tv = _eval_truthiness(node.test, env)
            if tv is False:
                _visit_expr_or_node(node.orelse, tree_idx, env)
            elif tv is True:
                _visit_expr_or_node(node.body, tree_idx, env)
            else:
                _visit_expr_or_node(node.body, tree_idx, env)
                _visit_expr_or_node(node.orelse, tree_idx, env)
            return
        if isinstance(node, ast.While):
            out.append(node)
            _visit_expr_or_node(node.test, tree_idx, env)
            tv = _eval_truthiness(node.test, env)
            if tv is False:
                _visit_stmts(node.orelse, tree_idx, env)
            else:
                _visit_stmts(node.body, tree_idx, env)
                _visit_stmts(node.orelse, tree_idx, env)
            return
        if isinstance(node, ast.BoolOp):
            out.append(node)
            for val in node.values:
                _visit_expr_or_node(val, tree_idx, env)
                tv = _eval_truthiness(val, env)
                if isinstance(node.op, ast.And) and tv is False:
                    break
                if isinstance(node.op, ast.Or) and tv is True:
                    break
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Nested inner functions inside live code are walked immediately with scoped env
            out.append(node)
            for dec in node.decorator_list:
                _visit_expr_or_node(dec, tree_idx, env)
            for dft in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)):
                _visit_expr_or_node(dft, tree_idx, env)
            shadowed = _function_local_shadowed_names(node)
            body_env = {k: v for k, v in env.items() if k not in shadowed} if shadowed else env
            _visit_stmts(node.body, tree_idx, body_env)
            return
        if isinstance(node, ast.Lambda):
            out.append(node)
            for dft in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)):
                _visit_expr_or_node(dft, tree_idx, env)
            lam_params: set[str] = {
                arg.arg for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            }
            if node.args.vararg is not None:
                lam_params.add(node.args.vararg.arg)
            if node.args.kwarg is not None:
                lam_params.add(node.args.kwarg.arg)
            body_env = {k: v for k, v in env.items() if k not in lam_params} if lam_params else env
            _visit_expr_or_node(node.body, tree_idx, body_env)
            return
        if isinstance(node, ast.ClassDef):
            _visit_class_def(node, tree_idx, env)
            return
        out.append(node)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            global_refs.add(node.id)
        elif isinstance(node, ast.Attribute):
            global_refs.add(node.attr)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("getattr", "hasattr")
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            global_refs.add(node.args[1].value)
        for child in ast.iter_child_nodes(node):
            _visit_expr_or_node(child, tree_idx, env)

    def _visit_stmts(stmts: Sequence[ast.stmt], tree_idx: int, env: Mapping[str, Any]) -> None:
        for st in stmts:
            if isinstance(st, ast.If):
                tv = _eval_truthiness(st.test, env)
                _visit_expr_or_node(st, tree_idx, env)
                if tv is True and _stmt_terminates(st.body):
                    break
                if tv is False and _stmt_terminates(st.orelse):
                    break
                continue
            _visit_expr_or_node(st, tree_idx, env)
            if isinstance(st, _TERMINATING_STMTS):
                break

    def _visit_class_def(cls_node: ast.ClassDef, tree_idx: int, env: Mapping[str, Any]) -> None:
        out = live_nodes_per_tree[tree_idx]
        out.append(cls_node)
        for dec in cls_node.decorator_list:
            _visit_expr_or_node(dec, tree_idx, env)
        for base in cls_node.bases:
            _visit_expr_or_node(base, tree_idx, env)
        for kw in cls_node.keywords:
            _visit_expr_or_node(kw.value, tree_idx, env)
        method_names = {
            st.name for st in cls_node.body if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        is_predictor_cls = "fit" in method_names and "forecast" in method_names
        for st in cls_node.body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                is_dunder = st.name.startswith("__") and st.name.endswith("__")
                is_root = (
                    (st.name in ("__init__", "fit", "forecast") or is_dunder)
                    if is_predictor_cls
                    else not _is_private_name(st.name)
                )
                if is_root:
                    _visit_expr_or_node(st, tree_idx, env)
                else:
                    deferred.setdefault(st.name, []).append((tree_idx, st, False, env))
            elif isinstance(st, ast.ClassDef) and _is_private_name(st.name):
                deferred.setdefault(st.name, []).append((tree_idx, st, True, env))
            else:
                _visit_expr_or_node(st, tree_idx, env)

    # Seed pass: module top-level statements + public/protocol roots
    for tree_idx, tree in enumerate(trees):
        mod_env = const_envs[tree_idx]
        live_nodes_per_tree[tree_idx].append(tree)
        for st in tree.body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_private_name(st.name):
                deferred.setdefault(st.name, []).append((tree_idx, st, False, mod_env))
            elif isinstance(st, ast.ClassDef) and _is_private_name(st.name):
                deferred.setdefault(st.name, []).append((tree_idx, st, True, mod_env))
            elif isinstance(st, ast.ClassDef):
                _visit_class_def(st, tree_idx, mod_env)
            elif isinstance(st, ast.If):
                tv = _eval_truthiness(st.test, mod_env)
                _visit_expr_or_node(st, tree_idx, mod_env)
                if tv is True and _stmt_terminates(st.body):
                    break
                if tv is False and _stmt_terminates(st.orelse):
                    break
            else:
                _visit_expr_or_node(st, tree_idx, mod_env)

    # Fixed-point reachability over deferred private/helper functions, methods, and classes
    changed = True
    while changed:
        changed = False
        for ref_name in list(global_refs):
            pending = deferred.pop(ref_name, None)
            if not pending:
                continue
            changed = True
            for tree_idx, def_node, is_cls, def_env in pending:
                if is_cls and isinstance(def_node, ast.ClassDef):
                    _visit_class_def(def_node, tree_idx, def_env)
                else:
                    _visit_expr_or_node(def_node, tree_idx, def_env)

    return [
        (tree, const_envs[idx], live_nodes_per_tree[idx])
        for idx, tree in enumerate(trees)
    ]


def collect_live_template_py_files(
    template_dir: Path | None,
    *,
    max_bytes: int = 300_000,
) -> list[tuple[Path, ast.Module]]:
    """Parse non-``ecotk`` ``template/*.py`` and transitively follow live AST imports into non-``backtest.py``
    ``template/ecotk/*.py`` helper modules.

    Barrel ``ecotk/__init__.py`` re-exports are expanded selectively for the imported symbol names so
    ``from ecotk import lag`` pulls in ``ecotk/features.py`` without dragging in unused ``ecotk/models.py``.
    """

    if template_dir is None or not template_dir.is_dir():
        return []
    scan_dir = (template_dir / "template") if (template_dir / "template").is_dir() else template_dir
    root_files = sorted(
        p for p in scan_dir.rglob("*.py")
        if p.is_file() and not p.is_symlink() and "ecotk" not in p.relative_to(scan_dir).parts
    )
    if not root_files:
        return []

    def _parse(path: Path) -> ast.Module | None:
        try:
            src = path.read_text(encoding="utf-8", errors="replace")[:max_bytes]
            return ast.parse(src, filename=path.name)
        except (OSError, SyntaxError):
            return None

    def _resolve_ecotk(parts: tuple[str, ...]) -> Path | None:
        if not parts or parts[0] != "ecotk":
            return None
        if parts == ("ecotk", "backtest"):
            return None
        cand_py = scan_dir.joinpath(*parts[:-1], f"{parts[-1]}.py")
        if cand_py.is_file() and not cand_py.is_symlink():
            try:
                if cand_py.relative_to(scan_dir) != Path("ecotk/backtest.py"):
                    return cand_py
            except ValueError:
                return None
        cand_pkg = scan_dir.joinpath(*parts, "__init__.py")
        if cand_pkg.is_file() and not cand_pkg.is_symlink():
            return cand_pkg
        return None

    def _defines_any_symbol(tree: ast.Module, syms: set[str]) -> bool:
        for st in tree.body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and st.name in syms:
                return True
            if isinstance(st, ast.Assign):
                names: set[str] = set()
                for tgt in st.targets:
                    _extract_target_names(tgt, names)
                if names & syms:
                    return True
            elif isinstance(st, ast.AnnAssign):
                names = set()
                _extract_target_names(st.target, names)
                if names & syms:
                    return True
        return False

    parsed_by_path: dict[Path, ast.Module] = {}
    for p in root_files:
        tree = _parse(p)
        if tree is not None:
            parsed_by_path[p] = tree

    # For ecotk/**/__init__.py: None = full/wildcard import; set[str] = specific requested symbols.
    init_requests: dict[Path, set[str] | None] = {}
    explicit_files: set[Path] = set(parsed_by_path)

    for _ in range(32):
        ordered_paths = sorted(parsed_by_path)
        live_results = collect_live_ast_modules([parsed_by_path[p] for p in ordered_paths])
        changed = False

        def _mark_target(target: Path, *, req_sym: str | None = None, wildcard: bool = False) -> None:
            nonlocal changed
            if target.name == "__init__.py" and "ecotk" in target.relative_to(scan_dir).parts:
                if wildcard:
                    if target not in init_requests or init_requests[target] is not None:
                        init_requests[target] = None
                        changed = True
                elif req_sym is not None:
                    cur = init_requests.get(target)
                    if target not in init_requests:
                        init_requests[target] = {req_sym}
                        changed = True
                    elif cur is not None and req_sym not in cur:
                        cur.add(req_sym)
                        changed = True
            else:
                explicit_files.add(target)
            if target not in parsed_by_path:
                parsed = _parse(target)
                if parsed is not None:
                    parsed_by_path[target] = parsed
                    changed = True

        for path, (_tree, _env, live_nodes) in zip(ordered_paths, live_results, strict=True):
            rel = path.relative_to(scan_dir)
            pkg_parts = rel.parts[:-1]
            is_selective_init = (
                path.name == "__init__.py"
                and "ecotk" in rel.parts
                and path in init_requests
                and init_requests[path] is not None
            )
            allowed_syms = init_requests.get(path) if is_selective_init else None

            for node in live_nodes:
                if isinstance(node, ast.Import):
                    if allowed_syms is not None:
                        matched = any((al.asname or al.name.split(".")[0]) in allowed_syms for al in node.names)
                        if not matched:
                            continue
                    for alias in node.names:
                        mod_parts = tuple(part for part in alias.name.split(".") if part)
                        if not mod_parts or mod_parts[0] != "ecotk":
                            continue
                        target = _resolve_ecotk(mod_parts)
                        if target is not None:
                            _mark_target(target, wildcard=True)
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0:
                        mod_parts = tuple(part for part in (node.module or "").split(".") if part)
                    else:
                        up = node.level - 1
                        if up > len(pkg_parts):
                            continue
                        base = pkg_parts[: len(pkg_parts) - up]
                        tail = tuple(part for part in (node.module or "").split(".") if part)
                        mod_parts = (*base, *tail)
                    if not mod_parts or mod_parts[0] != "ecotk":
                        continue
                    if allowed_syms is not None:
                        matched_aliases = [
                            al for al in node.names
                            if al.name == "*" or (al.asname or al.name) in allowed_syms
                        ]
                        if not matched_aliases:
                            continue
                    else:
                        matched_aliases = list(node.names)
                    for alias in matched_aliases:
                        if alias.name == "*":
                            target = _resolve_ecotk(mod_parts)
                            if target is not None:
                                _mark_target(target, wildcard=True)
                            continue
                        sub_target = _resolve_ecotk((*mod_parts, alias.name))
                        if sub_target is not None:
                            _mark_target(sub_target, wildcard=True)
                        else:
                            mod_target = _resolve_ecotk(mod_parts)
                            if mod_target is not None:
                                _mark_target(mod_target, req_sym=alias.name)
        if not changed:
            break

    result: list[tuple[Path, ast.Module]] = []
    for path in sorted(parsed_by_path):
        tree = parsed_by_path[path]
        if path in explicit_files:
            result.append((path, tree))
            continue
        if path in init_requests:
            reqs = init_requests[path]
            if reqs is None or _defines_any_symbol(tree, reqs):
                result.append((path, tree))
    return result


def filter_families_by_runtime_telemetry(
    families: Iterable[str],
    reports: Mapping[str, Mapping[str, Any]] | None,
) -> frozenset[str]:
    """Strip Mode B foundation/artifact families when executed judge telemetry proves zero tool calls."""

    base = frozenset(str(f) for f in families if f)
    if not base or not isinstance(reports, Mapping) or not reports:
        return base
    if "status" in reports and isinstance(reports.get("status"), str):
        rep_items: list[Mapping[str, Any]] = [reports]
        if isinstance(reports.get("tasks"), Mapping):
            task_items = [item for item in reports["tasks"].values() if isinstance(item, Mapping)]
            if any(
                any(k in rep for k in ("model_tool_seconds", "model_cache_hits", "model_cache_misses"))
                for rep in task_items
            ):
                rep_items = task_items
    elif isinstance(reports.get("tasks"), Mapping):
        rep_items = [item for item in reports["tasks"].values() if isinstance(item, Mapping)]
    else:
        rep_items = [item for item in reports.values() if isinstance(item, Mapping)]
    ok_with_telemetry = [
        rep
        for rep in rep_items
        if rep.get("status") == "ok"
        and any(k in rep for k in ("model_tool_seconds", "model_cache_hits", "model_cache_misses"))
    ]
    if not ok_with_telemetry:
        return base
    total_sec = sum(finite_float(rep.get("model_tool_seconds")) or 0.0 for rep in ok_with_telemetry)
    total_hits = sum(int(rep.get("model_cache_hits") or 0) for rep in ok_with_telemetry)
    total_misses = sum(int(rep.get("model_cache_misses") or 0) for rep in ok_with_telemetry)
    if total_sec <= 0.0 and total_hits == 0 and total_misses == 0:
        return base - _MODE_B_RUNTIME_FAMILIES
    return base


def format_families(families: Iterable[str]) -> str:
    """Compact human-readable family list."""

    ordered = sorted({str(f) for f in families if f})
    if not ordered:
        return "naive_only"
    return " + ".join(ordered)


def resolve_live_ecogym_model_calls(
    live_nodes: Sequence[ast.AST],
    const_env: Mapping[str, Any],
    *,
    em_aliases: set[str],
    em_direct_fns: Mapping[str, str],
    str_name_vals: Mapping[str, set[str]],
    str_attr_vals: Mapping[str, set[str]],
) -> tuple[bool, list[tuple[str, set[str]]]]:
    """Resolve reachable ``ecogym_models`` calls on ``live_nodes``, filtering statically falsy model IDs.

    Returns ``(had_em_call, active_calls)`` where each item in ``active_calls`` is ``(fn_name, resolved_ids)``.
    """

    had_em_call = False
    active: list[tuple[str, set[str]]] = []
    for node in live_nodes:
        if not isinstance(node, ast.Call):
            continue
        fn_name: str | None = None
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in em_aliases
        ):
            fn_name = node.func.attr
        elif isinstance(node.func, ast.Name) and node.func.id in em_direct_fns:
            fn_name = em_direct_fns[node.func.id]
        if fn_name is None:
            continue
        had_em_call = True
        if fn_name in _ECOGYM_MODEL_CALLS or fn_name in _ECOGYM_ARTIFACT_CALLS:
            kw_names = (
                ("model_id", "trainer_id")
                if fn_name in _ECOGYM_MODEL_CALLS
                else ("digest", "artifact", "artifact_id", "alias")
            )
            arg_nodes = [
                *node.args[:1],
                *(kw.value for kw in node.keywords if kw.arg in kw_names),
            ]
            all_falsy = bool(arg_nodes)
            resolved_ids: set[str] = set()
            for arg_node in arg_nodes:
                cval = _eval_const_expr(arg_node, const_env)
                if cval is not _UNKNOWN_CONST:
                    if isinstance(cval, str) and cval.strip():
                        resolved_ids.add(cval.strip())
                        all_falsy = False
                    elif cval is not None and cval is not False and cval != "":
                        all_falsy = False
                else:
                    all_falsy = False
                    if isinstance(arg_node, ast.Name):
                        resolved_ids.update(str_name_vals.get(arg_node.id, ()))
                    elif isinstance(arg_node, ast.Attribute):
                        resolved_ids.update(str_attr_vals.get(arg_node.attr, ()))
            if all_falsy:
                # e.g. forecast_tsfm(CONFIG["tsfm_model"], ...) where CONFIG["tsfm_model"] is None or ""
                continue
            active.append((fn_name, resolved_ids))
        else:
            active.append((fn_name, set()))
    return had_em_call, active


def _normalize_artifact_family(raw_val: Any) -> str | None:
    if not isinstance(raw_val, str):
        return None
    text = raw_val.strip()
    if not text:
        return None
    spec = ALL_MODEL_TOOLS.get(text)
    if spec is not None:
        return spec.family
    return text


def _build_artifact_family_lookup(
    artifact_family_map: Mapping[str, str] | None,
) -> dict[str, str]:
    lookup: dict[str, str] = {}
    if not isinstance(artifact_family_map, Mapping):
        return lookup
    for raw_key, raw_val in artifact_family_map.items():
        if not isinstance(raw_key, str):
            continue
        k = raw_key.strip().lower()
        fam = _normalize_artifact_family(raw_val)
        if k and fam:
            lookup[k] = fam
    return lookup


def _resolve_artifact_family(
    ref: str,
    *,
    lookup: Mapping[str, str],
    alias_to_digest: Mapping[str, str] | None = None,
) -> str | None:
    key = ref.strip().lower()
    if not key or not lookup:
        return None
    candidates = [key]
    if alias_to_digest:
        mapped = alias_to_digest.get(key)
        if mapped:
            candidates.insert(0, mapped)
    for cand in candidates:
        if cand in lookup:
            return lookup[cand]
    for cand in candidates:
        if len(cand) >= 8:
            matches = {
                fam
                for dig_key, fam in lookup.items()
                if dig_key.startswith(cand) or cand.startswith(dig_key)
            }
            if len(matches) == 1:
                return next(iter(matches))
    return None


def _inspect_manifest_families(
    template_dir: Path,
    *,
    artifact_family_lookup: Mapping[str, str] | None = None,
) -> tuple[set[str], set[str], dict[str, str]]:
    """Extract canonical model families from ``template/model_tools.json`` plus artifact resolution maps.

    Returns ``(all_manifest_families, resolved_artifact_families, alias_to_digest_lower)``.
    """

    scan_dir = (template_dir / "template") if (template_dir / "template").is_dir() else template_dir
    manifest_path = scan_dir / "model_tools.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return set(), set(), {}
    try:
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set(), set(), {}
    if not isinstance(loaded, dict):
        return set(), set(), {}
    fams: set[str] = set()
    resolved_art_fams: set[str] = set()
    alias_to_digest: dict[str, str] = {}
    lookup = artifact_family_lookup or {}
    for section in ("pretrained", "trainers"):
        for item in loaded.get(section) or ():
            if isinstance(item, dict) and isinstance(item.get("model_id"), str):
                spec = ALL_MODEL_TOOLS.get(item["model_id"])
                if spec is not None:
                    fams.add(spec.family)
    for item in loaded.get("artifacts") or ():
        if not isinstance(item, dict):
            continue
        raw_dig = item.get("digest")
        dig = raw_dig.strip() if isinstance(raw_dig, str) else ""
        if not dig:
            continue
        raw_alias = item.get("alias")
        alias = raw_alias.strip() if isinstance(raw_alias, str) else ""
        if alias:
            alias_to_digest[alias.lower()] = dig.lower()
        resolved = _resolve_artifact_family(dig, lookup=lookup, alias_to_digest=alias_to_digest)
        if not resolved and alias:
            resolved = _resolve_artifact_family(alias, lookup=lookup, alias_to_digest=alias_to_digest)
        if not resolved:
            resolved = _normalize_artifact_family(item.get("family")) or _normalize_artifact_family(
                item.get("trainer")
            )
        if resolved and resolved not in _NON_BLACKLISTABLE_TRANSPORT_TAGS:
            fams.add(resolved)
            resolved_art_fams.add(resolved)
        else:
            fams.add("standalone_artifact")
    return fams, resolved_art_fams, alias_to_digest


def _manifest_only_families(
    template_dir: Path,
    *,
    artifact_family_map: Mapping[str, str] | None = None,
) -> set[str]:
    """Extract canonical model families declared in ``template/model_tools.json`` (without scanning dead .py code)."""

    lookup = _build_artifact_family_lookup(artifact_family_map)
    fams, _resolved_art, _alias_map = _inspect_manifest_families(
        template_dir, artifact_family_lookup=lookup
    )
    return fams


def extract_model_families(
    template_dir: Path | None,
    *,
    require_used: bool = False,
    runtime_reports: Mapping[str, Mapping[str, Any]] | None = None,
    artifact_family_map: Mapping[str, str] | None = None,
) -> frozenset[str]:
    """Static AST + ``template/model_tools.json`` extraction of canonical ML/time-series model families.

    Accepts either a ``template/`` directory or a harness root containing ``template/``.
    Prunes statically false constant branches (e.g. ``if CONFIG["use_trees"]:`` when ``False``,
    ``if TREE_BLEND > 0:`` when ``0.0``, ``if CONFIG["tsfm_model"]:`` when ``None``) and unreachable
    private/helper definitions. When ``require_used=True``, imported module/symbol tokens and
    ``template/model_tools.json`` entries are only counted if actively used in live code. When
    ``runtime_reports`` are provided with zero Mode B judge telemetry, Mode B foundation/artifact
    families are stripped. When ``artifact_family_map`` maps artifact digests to their actual trainer
    family (e.g. ``deep_ts`` / ``deep_tabular`` / ``sciml_neural`` / ``custom_model``), artifact
    references resolve to those concrete families instead of collapsing into generic
    ``standalone_artifact``.
    """

    if template_dir is None or not template_dir.is_dir():
        return frozenset()

    families: set[str] = set()
    artifact_lookup = _build_artifact_family_lookup(artifact_family_map)
    manifest_families, manifest_resolved_art_fams, manifest_alias_to_digest = _inspect_manifest_families(
        template_dir, artifact_family_lookup=artifact_lookup
    )
    if not require_used:
        families.update(manifest_families)

    parsed_trees: list[ast.Module] = [tree for _path, tree in collect_live_template_py_files(template_dir)]

    seen_tokens: set[str] = set()
    has_linalg_solve = False
    uses_ecogym_models = False
    all_em_fns = _ECOGYM_MODEL_CALLS | _ECOGYM_ARTIFACT_CALLS | _ECOGYM_CUSTOM_MODEL_CALLS | {
        "list_available",
        "predict_tabular",
        "predict_tabular_batch",
        "predict_sequence",
    }

    for _tree, const_env, live_nodes in collect_live_ast_modules(parsed_trees):
        file_imports: list[tuple[str, set[str]]] = []
        loaded_names: set[str] = set()
        em_aliases: set[str] = {"ecogym_models"}
        em_direct_fns: dict[str, str] = {}
        em_bound_names: set[str] = set()
        str_name_vals: dict[str, set[str]] = {}
        str_attr_vals: dict[str, set[str]] = {}

        def _record_str_target(
            target: ast.AST,
            value: ast.AST | None,
            names: dict[str, set[str]] = str_name_vals,
            attrs: dict[str, set[str]] = str_attr_vals,
        ) -> None:
            if not (isinstance(value, ast.Constant) and isinstance(value.value, str)):
                return
            text = value.value.strip()
            if not text:
                return
            if isinstance(target, ast.Name):
                names.setdefault(target.id, set()).add(text)
            elif isinstance(target, ast.Attribute):
                attrs.setdefault(target.attr, set()).add(text)

        # Pass 1: collect imports, loaded names, attribute tokens, and string-constant bindings on LIVE nodes
        for node in live_nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    bound = alias.asname or top
                    if top == "ecogym_models":
                        em_aliases.add(bound)
                        em_bound_names.add(bound)
                    if require_used:
                        file_imports.append((bound, {top}))
                    else:
                        seen_tokens.add(top)
            elif isinstance(node, ast.ImportFrom):
                mod_top = node.module.split(".")[0] if node.module else ""
                if not require_used and mod_top:
                    seen_tokens.add(mod_top)
                for alias in node.names:
                    if mod_top == "ecogym_models":
                        if alias.name == "*":
                            for fn in all_em_fns:
                                em_direct_fns[fn] = fn
                                em_bound_names.add(fn)
                        else:
                            bound_em = alias.asname or alias.name
                            em_direct_fns[bound_em] = alias.name
                            em_bound_names.add(bound_em)
                    if require_used:
                        if alias.name != "*":
                            bound = alias.asname or alias.name
                            toks = {alias.name}
                            if mod_top:
                                toks.add(mod_top)
                            file_imports.append((bound, toks))
                    else:
                        seen_tokens.add(alias.name)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    _record_str_target(tgt, node.value)
            elif isinstance(node, ast.AnnAssign):
                _record_str_target(node.target, node.value)
            elif isinstance(node, ast.Name):
                if not require_used or isinstance(node.ctx, ast.Load):
                    seen_tokens.add(node.id)
                    loaded_names.add(node.id)
            elif isinstance(node, ast.Attribute):
                seen_tokens.add(node.attr)
                if node.attr in _LINALG_SOLVERS and (
                    (isinstance(node.value, ast.Attribute) and node.value.attr == "linalg")
                    or (isinstance(node.value, ast.Name) and node.value.id == "linalg")
                ):
                    has_linalg_solve = True

        # Pass 2: resolve ecogym_models calls using complete import & constant tables (including Subscript)
        had_em_call, active_em_calls = resolve_live_ecogym_model_calls(
            live_nodes,
            const_env,
            em_aliases=em_aliases,
            em_direct_fns=em_direct_fns,
            str_name_vals=str_name_vals,
            str_attr_vals=str_attr_vals,
        )
        had_active_em_call = False
        for fn_name, resolved_vals in active_em_calls:
            if fn_name in _ECOGYM_ARTIFACT_CALLS:
                had_active_em_call = True
                uses_ecogym_models = True
                matched_art_fam = False
                for cand_ref in resolved_vals:
                    resolved_fam = _resolve_artifact_family(
                        cand_ref,
                        lookup=artifact_lookup,
                        alias_to_digest=manifest_alias_to_digest,
                    )
                    if resolved_fam and resolved_fam not in _NON_BLACKLISTABLE_TRANSPORT_TAGS:
                        families.add(resolved_fam)
                        matched_art_fam = True
                if not matched_art_fam:
                    if manifest_resolved_art_fams:
                        families.update(manifest_resolved_art_fams)
                    else:
                        families.add("standalone_artifact")
            elif fn_name in _ECOGYM_CUSTOM_MODEL_CALLS:
                had_active_em_call = True
                uses_ecogym_models = True
                families.add("custom_model")
            elif fn_name in _ECOGYM_MODEL_CALLS:
                matched_spec = False
                for candidate_id in resolved_vals:
                    spec = ALL_MODEL_TOOLS.get(candidate_id)
                    if spec is not None:
                        families.add(spec.family)
                        matched_spec = True
                had_active_em_call = True
                uses_ecogym_models = True
                if not matched_spec:
                    if fn_name in ("forecast_tsfm", "forecast_tsfm_batch"):
                        families.add("tsfm_foundation")
                    elif fn_name == "fit_sequence":
                        families.add("deep_ts")
            elif fn_name in ("predict_tabular", "predict_tabular_batch", "predict_sequence"):
                had_active_em_call = True
                uses_ecogym_models = True

        if require_used:
            if (em_bound_names & loaded_names) and (had_active_em_call or not had_em_call):
                uses_ecogym_models = True
            for bound, toks in file_imports:
                if bound in loaded_names:
                    seen_tokens.update(toks)

    if require_used and uses_ecogym_models:
        families.update(manifest_families)

    for fam_id, tokens in _FAMILY_TOKENS:
        if seen_tokens & tokens:
            families.add(fam_id)
    if has_linalg_solve:
        families.add("linear_ridge")
    return filter_families_by_runtime_telemetry(families, runtime_reports)


def installed_ml_packages(runtime: Any = None) -> frozenset[str]:
    """Detect installed scientific/ML packages inside the sandbox runtime (falls back to standard sandbox stack)."""

    roots = getattr(runtime, "python_roots", None)
    found: set[str] = set()
    if roots:
        for root in roots:
            try:
                root_path = Path(root)
                for pattern in (
                    "lib/python*/site-packages/*.dist-info",
                    "lib/python*/dist-packages/*.dist-info",
                    "local/lib/python*/dist-packages/*.dist-info",
                ):
                    for dist in root_path.glob(pattern):
                        pkg = dist.name.split("-", 1)[0].lower().replace("_", "-")
                        if pkg:
                            found.add(pkg)
            except OSError:
                continue
    if found:
        return frozenset(found)
    return frozenset({"numpy", "pandas", "scipy", "scikit-learn", "statsmodels"})


def unused_ml_families(
    used_families: Iterable[str],
    *,
    runtime: Any = None,
    model_context: Any = None,
) -> list[str]:
    """Return concrete installed-but-unused heterogeneous ML model families available in the sandbox."""

    used = {str(f) for f in used_families if f}
    pkgs = installed_ml_packages(runtime)
    has_sklearn = "scikit-learn" in pkgs or "sklearn" in pkgs
    has_statsmodels = "statsmodels" in pkgs
    has_scipy = "scipy" in pkgs

    hints: list[str] = []
    if model_context is not None and getattr(model_context, "enabled", False):
        by_fam: dict[str, list[str]] = {}
        for mid, spec in ALL_MODEL_TOOLS.items():
            if model_context.is_model_allowed(mid):
                by_fam.setdefault(spec.family, []).append(mid)
        mode_b_descriptions = (
            ("tsfm_foundation", "Mode B 开源时序基座 TSFM，可用 `probe_pretrained_model` 探测并与经典残差因果融合"),
            (
                "tabfm_foundation",
                "Mode B 开源表格上下文基座 TabFM（`tabpfn_v2` / `tabicl_v2`），"
                "原生支持缺失值，短轨迹/多工况面板任务首选",
            ),
            ("deep_ts", "Mode B 深度时序架构，可通过 `ecogym_models.fit_sequence` 或独立制品训练"),
            ("deep_tabular", "Mode B 现代深度表格模型，适合与树/线性模型异构融合"),
            ("sciml_neural", "Mode B 连续时间/掩码神经动力学模型，误差结构与静态回归显著正交"),
        )
        for fam_id, desc in mode_b_descriptions:
            mids = by_fam.get(fam_id)
            if mids and fam_id not in used:
                names = " / ".join(f"`{m}`" for m in mids[:4])
                hints.append(f"{names}（{desc}）")
        if getattr(getattr(model_context, "config", None), "model_training_enabled", False):
            trainable_fams = {
                fam_id
                for fam_id in ("deep_ts", "deep_tabular", "sciml_neural")
                if by_fam.get(fam_id)
            }
            all_trainable_covered = (
                bool(trainable_fams)
                and trainable_fams.issubset(used)
                and "custom_model" in used
            )
            if not all_trainable_covered:
                hints.append(
                    "`train_standalone_model` + `ecogym_models.predict_artifact`"
                    "（Mode B 领域无关独立模型制品，严格基于 `calibration_fit_prefix` 训练）"
                )
    if "random_forest" not in used and has_sklearn:
        hints.append(
            "`ExtraTreesRegressor` / `RandomForestRegressor`"
            "（`sklearn.ensemble`，并行随机树，误差与 GBDT/线性显著解耦）"
        )
    if "gbdt" not in used:
        extras = [name for name in ("lightgbm", "xgboost", "catboost") if name in pkgs]
        if has_sklearn or extras:
            names = [*(["`HistGradientBoostingRegressor`"] if has_sklearn else []), *(f"`{e}`" for e in extras)]
            hints.append(f"{' / '.join(names)}（非线性梯度提升残差树）")
    elif any(name in pkgs for name in ("lightgbm", "xgboost", "catboost")):
        extras = [f"`{name}`" for name in ("lightgbm", "xgboost", "catboost") if name in pkgs]
        hints.append(f"{' / '.join(extras)}（替代树实现/正则化叶分裂）")
    if "mlp_neural" not in used and (has_sklearn or "torch" in pkgs):
        extra_torch = " / `torch.nn`" if "torch" in pkgs else ""
        hints.append(f"`MLPRegressor`（`sklearn.neural_network`{extra_torch}，平滑非线性残差网络，避免轴对齐阶跃外推）")
    if "kernel_svm" not in used and has_sklearn:
        hints.append("`SVR` / `KernelRidge` / `Nystroem + Ridge`（核平滑非线性映射，适合小样本稳健泛化）")
    if "knn_local" not in used and has_sklearn:
        hints.append("`KNeighborsRegressor`（`sklearn.neighbors`，基于相似历史状态的非参数局部类比）")
    if "pls_factor" not in used and has_sklearn:
        hints.append("`PLSRegression`（`sklearn.cross_decomposition`，多目标联合潜因子投影）")
    if "state_space" not in used and has_statsmodels:
        hints.append(
            "`ExponentialSmoothing` / `UnobservedComponents` / `VAR`"
            "（`statsmodels`，状态空间与多变量自回归误差校正）"
        )
    if "spline_gam" not in used and (has_sklearn or has_scipy):
        hints.append("`SplineTransformer` / `BSpline`（分段平滑样条基 + 正则线性模型）")
    if "quantile_robust" not in used and has_sklearn:
        hints.append("`QuantileRegressor` / `RANSACRegressor` / `TheilSenRegressor`（抗极端跳变离群值的鲁棒损失回归）")
    if "linear_ridge" not in used and (has_sklearn or has_scipy):
        hints.append("`Ridge` / `ElasticNet` / `scipy.optimize.nnls`（正则化线性模型与因果 OOF 凸堆叠）")
    return hints


@dataclass(frozen=True, slots=True)
class ArchivePoint:
    """One compared archived candidate projected into multi-objective behavior space."""

    label: str
    digest: str
    delta: float
    win_share: float
    horizons: dict[HorizonKey, float]
    groups: dict[str, float]
    status: str
    parent: str
    tasks: dict[str, float] = field(default_factory=dict)
    abs_score: float | None = None
    abs_tasks: dict[str, float] = field(default_factory=dict)
    abs_horizons: dict[HorizonKey, float] = field(default_factory=dict)
    abs_groups: dict[str, float] = field(default_factory=dict)
    effective_delta: float | None = None
    families: frozenset[str] = field(default_factory=frozenset)
    err_corr: float | None = None
    pred_rms_dist: float | None = None
    generation: int = 0
    tpl_score: float | None = None
    tpl_tasks: dict[str, float] = field(default_factory=dict)
    tpl_crashes: dict[str, float] = field(default_factory=dict)
    base: str = ""


def extract_template_direct_scores(
    view: Mapping[str, Any],
    *,
    records: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, float]]:
    """Extract all-generation template-direct hidden task scores ``{digest: {task_id: score}}``.

    Combines (in priority order):
    1) ``template_attribution`` fixed-template replays across rounds and ``relay_stages``,
    2) deterministic ``fast_track`` template evaluations,
    3) unmodified ``scored_start`` episodes (from ``records`` or inline entries),
    4) explicit inline ``template_scores`` maps on candidate dicts (for fixtures).
    """

    found: dict[str, dict[str, float]] = {}
    fallback_fast: dict[str, dict[str, float]] = {}
    fallback_start: dict[str, dict[str, float]] = {}
    fallback_inline: dict[str, dict[str, float]] = {}

    def _collect_attr(attr: Any) -> None:
        if not isinstance(attr, Mapping):
            return
        for arm in (attr.get("arms") or {}).values():
            if not isinstance(arm, Mapping):
                continue
            h_dig = str(arm.get("harness") or "")
            if not h_dig:
                continue
            for tid, row in (arm.get("tasks") or {}).items():
                if not isinstance(row, Mapping):
                    continue
                tpl = row.get("template") if isinstance(row.get("template"), Mapping) else {}
                if tpl.get("status") != "ok":
                    continue
                sc = finite_float(tpl.get("score"))
                if sc is not None:
                    found.setdefault(h_dig, {})[str(tid)] = sc

    for round_ in _completed_rounds(view):
        _collect_attr(round_.get("template_attribution"))
        for st in round_.get("relay_stages") or ():
            if not isinstance(st, Mapping):
                continue
            _collect_attr(st.get("template_attribution"))
            for cand in st.get("candidates") or ():
                if not isinstance(cand, Mapping):
                    continue
                c_dig = str(cand.get("digest") or "")
                t_map = cand.get("template_scores")
                if c_dig and isinstance(t_map, Mapping):
                    for tid, raw in t_map.items():
                        if (sc := finite_float(raw)) is not None:
                            fallback_inline.setdefault(c_dig, {})[str(tid)] = sc
        for cand in round_.get("candidates") or ():
            if not isinstance(cand, Mapping):
                continue
            c_dig = str(cand.get("digest") or "")
            t_map = cand.get("template_scores")
            if c_dig and isinstance(t_map, Mapping):
                for tid, raw in t_map.items():
                    if (sc := finite_float(raw)) is not None:
                        fallback_inline.setdefault(c_dig, {})[str(tid)] = sc
        for item in round_episodes(round_):
            if not isinstance(item, Mapping):
                continue
            if item.get("status") not in SCORED_STATUSES:
                continue
            if not score_usable(item.get("score_status"), item.get("score_rejudged")):
                continue
            h_dig = str(item.get("harness") or "")
            tid = str(item.get("task") or "")
            sc = finite_float(item.get("score"))
            if not h_dig or not tid:
                continue
            if item.get("fast_track") and sc is not None:
                fallback_fast.setdefault(h_dig, {})[tid] = sc
            elif item.get("scored_start") and sc is not None:
                fallback_start.setdefault(h_dig, {}).setdefault(tid, sc)

    for rec in (records or {}).values():
        if not isinstance(rec, Mapping):
            continue
        scored = rec.get("scored") if isinstance(rec.get("scored"), Mapping) else {}
        if not scored.get("start"):
            continue
        if not score_usable(scored.get("status"), scored.get("rejudged")):
            continue
        h_dig = str((rec.get("harness") or {}).get("digest") or "")
        tid = str(rec.get("task_id") or "")
        sc = finite_float(scored.get("score"))
        if h_dig and tid and sc is not None:
            fallback_start.setdefault(h_dig, {}).setdefault(tid, sc)

    for src in (fallback_fast, fallback_start, fallback_inline):
        for h_dig, tmap in src.items():
            dest = found.setdefault(h_dig, {})
            for tid, sc in tmap.items():
                dest.setdefault(tid, sc)
    return found


def detect_template_task_crashes(
    view: Mapping[str, Any],
    *,
    tpl_scores: Mapping[str, Mapping[str, float]] | None = None,
    records: Mapping[str, Mapping[str, Any]] | None = None,
    threshold: float = TEMPLATE_TASK_CRASH_THRESHOLD,
) -> dict[str, dict[str, float]]:
    """Detect candidates with severe per-task template crashes (``tpl_task_delta < -0.03``)
    relative to either their round's incumbent template or strictly-earlier prior best templates.

    Returns ``{candidate_digest: {task_id: worst_tpl_delta}}``.
    """

    scores_map: Mapping[str, Mapping[str, float]] = (
        tpl_scores if tpl_scores is not None else extract_template_direct_scores(view, records=records)
    )
    if not scores_map:
        return {}

    seed_info = view.get("seed") if isinstance(view.get("seed"), Mapping) else {}
    seed_digest = str(seed_info.get("digest") or "")
    running_best: dict[str, float] = {}
    if seed_digest and seed_digest in scores_map:
        for tid, sc in scores_map[seed_digest].items():
            if (fv := finite_float(sc)) is not None:
                running_best[str(tid)] = fv

    crashes: dict[str, dict[str, float]] = {}
    ordered_rounds = _completed_rounds(view)
    for round_ in ordered_rounds:
        gen = int(round_.get("generation") or 0)
        r_inc = str(round_.get("incumbent") or seed_digest or "")
        r_inc_tpl = scores_map.get(r_inc) or {}
        if gen == 0:
            for tid, sc in r_inc_tpl.items():
                if (fv := finite_float(sc)) is not None:
                    prev = running_best.get(str(tid))
                    if prev is None or fv > prev:
                        running_best[str(tid)] = fv
            continue

        prior_best = dict(running_best)
        for tid, sc in r_inc_tpl.items():
            if (fv := finite_float(sc)) is not None:
                prev = prior_best.get(str(tid))
                if prev is None or fv > prev:
                    prior_best[str(tid)] = fv
                prev_rb = running_best.get(str(tid))
                if prev_rb is None or fv > prev_rb:
                    running_best[str(tid)] = fv

        tattr = round_.get("template_attribution") if isinstance(round_.get("template_attribution"), Mapping) else {}
        comps = tattr.get("comparisons") if isinstance(tattr.get("comparisons"), Mapping) else {}

        round_cands: list[tuple[str, str]] = []
        seen_digs: set[str] = set()
        for cand in round_.get("candidates") or ():
            if not isinstance(cand, Mapping):
                continue
            dig = str(cand.get("digest") or "")
            cname = str(cand.get("name") or "")
            if dig and dig not in seen_digs:
                seen_digs.add(dig)
                round_cands.append((dig, cname))
        for st in round_.get("relay_stages") or ():
            if not isinstance(st, Mapping):
                continue
            for cand in st.get("candidates") or ():
                if not isinstance(cand, Mapping) or cand.get("carried_leader"):
                    continue
                dig = str(cand.get("digest") or "")
                cname = str(cand.get("name") or "")
                if dig and dig not in seen_digs:
                    seen_digs.add(dig)
                    round_cands.append((dig, cname))

        round_new_scores: list[tuple[str, Mapping[str, float]]] = []
        for c_dig, cname in round_cands:
            if not c_dig or c_dig == r_inc:
                continue
            c_tpl = scores_map.get(c_dig) or {}
            if c_tpl:
                round_new_scores.append((c_dig, c_tpl))
            comp_tasks = (
                (comps.get(cname) or {}).get("tasks")
                if (cname and isinstance(comps.get(cname), Mapping))
                else None
            )
            all_tids = set(c_tpl) | (set(comp_tasks) if isinstance(comp_tasks, Mapping) else set())
            for tid in all_tids:
                tid_s = str(tid)
                deltas: list[float] = []
                c_sc = finite_float(c_tpl.get(tid_s))
                if c_sc is not None:
                    if tid_s in r_inc_tpl and (i_sc := finite_float(r_inc_tpl[tid_s])) is not None:
                        deltas.append(c_sc - i_sc)
                    if tid_s in prior_best:
                        deltas.append(c_sc - prior_best[tid_s])
                if isinstance(comp_tasks, Mapping) and isinstance(comp_tasks.get(tid_s), Mapping):
                    tg = finite_float(comp_tasks[tid_s].get("template_gain"))
                    if tg is not None:
                        deltas.append(tg)
                if deltas:
                    worst = min(deltas)
                    if worst < threshold:
                        prev_c = crashes.setdefault(c_dig, {}).get(tid_s)
                        if prev_c is None or worst < prev_c:
                            crashes[c_dig][tid_s] = round(worst, 6)

        for c_dig, c_tpl in round_new_scores:
            if c_dig in crashes:
                continue
            for tid, sc in c_tpl.items():
                if (fv := finite_float(sc)) is not None:
                    prev = running_best.get(str(tid))
                    if prev is None or fv > prev:
                        running_best[str(tid)] = fv

    return crashes


def _prior_best_tpl_by_gen(
    points: Sequence[ArchivePoint],
    *,
    inc_tpl_tasks: Mapping[str, float] | None = None,
    threshold: float = TEMPLATE_TASK_CRASH_THRESHOLD,
) -> dict[int, dict[str, float]]:
    """Chronological strictly-earlier best healthy template-direct task score per generation."""

    del inc_tpl_tasks  # never seed with current/future incumbent scores (retroactively crashes earlier gens)
    running: dict[str, float] = {}
    by_gen: dict[int, list[ArchivePoint]] = {}
    for pt in points:
        by_gen.setdefault(int(pt.generation or 0), []).append(pt)
    snap_by_gen: dict[int, dict[str, float]] = {}
    for gen in sorted(by_gen):
        prior_snap = dict(running)
        snap_by_gen[gen] = prior_snap
        for pt in by_gen[gen]:
            if _point_template_crashes(
                pt,
                inc_tpl_tasks=None,
                prior_best_tpl=prior_snap,
                check_current_incumbent=False,
                threshold=threshold,
            ):
                continue
            for tid, sc in (pt.tpl_tasks or {}).items():
                if (fv := finite_float(sc)) is not None:
                    prev = running.get(str(tid))
                    if prev is None or fv > prev:
                        running[str(tid)] = fv
    return snap_by_gen


def _point_template_crashes(
    pt: ArchivePoint,
    *,
    inc_tpl_tasks: Mapping[str, float] | None = None,
    prior_best_tpl: Mapping[str, float] | None = None,
    incumbent_digest: str = "",
    check_current_incumbent: bool = True,
    threshold: float = TEMPLATE_TASK_CRASH_THRESHOLD,
) -> dict[str, float]:
    """Return per-task severe template crash deltas (``< -0.03``) for ``pt``."""

    if incumbent_digest and pt.digest == incumbent_digest:
        return {}
    crashes: dict[str, float] = {
        str(tid): float(d)
        for tid, d in (pt.tpl_crashes or {}).items()
        if (fv := finite_float(d)) is not None and fv < threshold
    }
    if pt.tpl_tasks:
        inc_map = inc_tpl_tasks if check_current_incumbent else None
        for tid, raw_sc in pt.tpl_tasks.items():
            sc = finite_float(raw_sc)
            if sc is None:
                continue
            tid_s = str(tid)
            deltas: list[float] = []
            if inc_map and tid_s in inc_map and (i_sc := finite_float(inc_map[tid_s])) is not None:
                deltas.append(sc - i_sc)
            if prior_best_tpl and tid_s in prior_best_tpl and (p_sc := finite_float(prior_best_tpl[tid_s])) is not None:
                deltas.append(sc - p_sc)
            if deltas:
                worst = min(deltas)
                if worst < threshold:
                    prev = crashes.get(tid_s)
                    if prev is None or worst < prev:
                        crashes[tid_s] = round(worst, 6)
    return crashes


def extract_absolute_scores(
    view: Mapping[str, Any],
    *,
    task_groups: Mapping[str, str] | None = None,
    task_steps: Mapping[str, str] | None = None,
    scale: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract scale-pure per-version absolute task, horizon, and group scores from a folded run view.

    Strictly partitions ``template_direct`` (fast-track / fixed-template replay) and ``agent_episode``
    (full inner-loop agent episodes) scores, horizons, and fixed-point delta reconstructions into
    ``by_scale`` so cross-scale arithmetic never dilutes or fabricates gains. Top-level ``score``,
    ``tasks``, ``horizons``, and ``groups`` are populated strictly from ``scale`` (defaulting to the
    incumbent's latest completed round scale when ``scale=None``).
    """

    scales = (EVAL_SCALE_TEMPLATE, EVAL_SCALE_EPISODE)
    task_vals_by_scale: dict[str, dict[str, dict[str, list[float]]]] = {sc: {} for sc in scales}
    horizon_task_vals_by_scale: dict[str, dict[str, dict[str, dict[HorizonKey, list[float]]]]] = {
        sc: {} for sc in scales
    }
    horizon_deltas_by_scale: dict[str, list[tuple[str, str, dict[HorizonKey, float]]]] = {
        sc: [] for sc in scales
    }

    completed = _completed_rounds(view)
    step_by_task: dict[str, str] = {}
    suite_meta = view.get("suite")
    if isinstance(suite_meta, Mapping) and isinstance(suite_meta.get("task_steps"), Mapping):
        for tid, raw_step in suite_meta["task_steps"].items():
            st = str(raw_step or "").strip()
            if tid and st:
                step_by_task[str(tid)] = st
    if task_steps:
        for tid, raw_step in task_steps.items():
            st = str(raw_step or "").strip()
            if tid and st:
                step_by_task[str(tid)] = st

    has_prefixed_keys = False
    for round_ in completed:
        for cand in round_.get("candidates") or ():
            dec = cand.get("decision") or {}
            if isinstance(dec, Mapping):
                for item in dec.get("tasks") or ():
                    if isinstance(item, Mapping) and item.get("task") and item.get("step"):
                        tid_s = str(item["task"])
                        st = str(item["step"]).strip()
                        if st and tid_s not in step_by_task:
                            step_by_task[tid_s] = st
                h_map_scan = dec.get("horizons") or {}
                if isinstance(h_map_scan, Mapping) and any(":" in str(k) for k in h_map_scan):
                    has_prefixed_keys = True
        for ep in round_episodes(round_):
            tid_s = str(ep.get("task") or "")
            st = str(ep.get("step") or "").strip()
            if tid_s and st and tid_s not in step_by_task:
                step_by_task[tid_s] = st
            ep_h_scan = ep.get("horizons") or {}
            if isinstance(ep_h_scan, Mapping) and any(":" in str(k) for k in ep_h_scan):
                has_prefixed_keys = True
        attr_scan = round_.get("template_attribution") or {}
        for arm in (attr_scan.get("arms") or {}).values():
            if not isinstance(arm, Mapping):
                continue
            for tid_s, row in (arm.get("tasks") or {}).items():
                if not isinstance(row, Mapping):
                    continue
                st = str(row.get("step") or "").strip()
                if tid_s and st and str(tid_s) not in step_by_task:
                    step_by_task[str(tid_s)] = st
                for hm in (row.get("episode_horizons") or {}, (row.get("template") or {}).get("horizons") or {}):
                    if isinstance(hm, Mapping) and any(":" in str(k) for k in hm):
                        has_prefixed_keys = True

    distinct_steps = {st for st in step_by_task.values() if st}
    multi_unit = len(distinct_steps) > 1 or has_prefixed_keys

    def _add_task(sc_name: str, h_dig: str, tid: str, val: Any) -> None:
        fv = finite_float(val)
        if h_dig and tid and fv is not None:
            task_vals_by_scale[sc_name].setdefault(h_dig, {}).setdefault(tid, []).append(fv)

    def _resolve_h_key(h_key: Any, *, task_id: str = "", step_hint: str = "") -> HorizonKey | None:
        pk = _parse_horizon_key(h_key)
        if pk is None:
            return None
        if isinstance(pk, int) and multi_unit:
            unit = step_hint.strip() or step_by_task.get(task_id, "")
            if unit:
                return f"{unit}:{pk}"
            if len(distinct_steps) > 1:
                return f"step:{pk}"
        return pk

    def _add_horizon(
        target_map: dict[str, dict[str, dict[HorizonKey, list[float]]]],
        h_dig: str,
        h_key: Any,
        val: Any,
        *,
        task_id: str = "",
        step_hint: str = "",
        replace: bool = False,
    ) -> bool:
        fv = finite_float(val)
        pk = _resolve_h_key(h_key, task_id=task_id, step_hint=step_hint)
        if h_dig and pk is not None and fv is not None:
            t_bucket = target_map.setdefault(h_dig, {}).setdefault(task_id or "__all__", {})
            if replace:
                t_bucket[pk] = [fv]
            else:
                t_bucket.setdefault(pk, []).append(fv)
            return True
        return False

    # Cross-round deduplication by episode ID so replayed/reused episodes never inflate counts or skew means
    seen_ep_ids: set[str] = set()

    for round_ in completed:
        inc_dig = str(round_.get("incumbent") or "")
        round_reused_inc = bool(round_.get("incumbent_reused"))
        r_scale = round_eval_scale(round_)
        all_round_eps = round_episodes(round_)

        # Classify (scale, harness, task) pairs whose episodes in this round are strictly reused duplicates
        reused_ep_pairs: set[tuple[str, str, str]] = set()
        fresh_ep_pairs: set[tuple[str, str, str]] = set()
        for ep in all_round_eps:
            if ep.get("status") not in SCORED_STATUSES:
                continue
            if not score_usable(ep.get("score_status"), ep.get("score_rejudged")):
                continue
            h_dig = str(ep.get("harness") or "")
            tid = str(ep.get("task") or "")
            if not h_dig or not tid:
                continue
            ep_sc = EVAL_SCALE_TEMPLATE if bool(ep.get("fast_track")) else EVAL_SCALE_EPISODE
            ep_id = str(ep.get("episode") or "").strip()
            if is_same_run_reuse(ep) or (ep_id and ep_id in seen_ep_ids):
                reused_ep_pairs.add((ep_sc, h_dig, tid))
            else:
                fresh_ep_pairs.add((ep_sc, h_dig, tid))
        only_reused_pairs = reused_ep_pairs - fresh_ep_pairs

        # 1) Authoritative paired task means from suite decisions (strictly partitioned by eval_scale)
        round_dec_tasks: dict[tuple[str, str, str], list[float]] = {}
        round_inc_pooled: set[tuple[str, str, str]] = set()
        for cand in round_.get("candidates") or ():
            c_dig = str(cand.get("digest") or "")
            dec = cand.get("decision") or {}
            if not isinstance(dec, Mapping):
                continue
            c_scale = (
                EVAL_SCALE_TEMPLATE
                if (r_scale == EVAL_SCALE_TEMPLATE or bool(cand.get("fast_track")))
                else EVAL_SCALE_EPISODE
            )
            c_parent = str(cand.get("parent") or inc_dig)
            raw_pool_n = dec.get("incumbent_pool_count")
            raw_round_n = dec.get("incumbent_round_count")
            is_cumulative_pool = (
                isinstance(raw_pool_n, int)
                and not isinstance(raw_pool_n, bool)
                and isinstance(raw_round_n, int)
                and not isinstance(raw_round_n, bool)
                and raw_pool_n > raw_round_n
            )
            for item in dec.get("tasks") or ():
                if not isinstance(item, Mapping) or not item.get("task"):
                    continue
                tid = str(item["task"])
                if (
                    "candidate" in item
                    and c_dig
                    and (cv := finite_float(item.get("candidate"))) is not None
                    and not (
                        (c_scale, c_dig, tid) in only_reused_pairs
                        and tid in task_vals_by_scale[c_scale].get(c_dig, {})
                    )
                ):
                    round_dec_tasks.setdefault((c_scale, c_dig, tid), []).append(cv)
                if "incumbent" in item and c_parent and (iv := finite_float(item.get("incumbent"))) is not None:
                    inc_already_seen = tid in task_vals_by_scale[c_scale].get(c_parent, {})
                    inc_is_reused = (c_scale, c_parent, tid) in only_reused_pairs or (
                        round_reused_inc
                        and c_parent == inc_dig
                        and (c_scale, c_parent, tid) not in fresh_ep_pairs
                    )
                    if is_cumulative_pool:
                        round_dec_tasks.setdefault((c_scale, c_parent, tid), []).append(iv)
                        round_inc_pooled.add((c_scale, c_parent, tid))
                    elif not (inc_already_seen and inc_is_reused):
                        round_dec_tasks.setdefault((c_scale, c_parent, tid), []).append(iv)
            h_map = dec.get("horizons") or {}
            if c_dig and c_parent and isinstance(h_map, Mapping):
                parsed = {
                    hk: v
                    for k, raw in h_map.items()
                    if (hk := _parse_horizon_key(k)) is not None and (v := finite_float(raw)) is not None
                }
                if parsed:
                    horizon_deltas_by_scale[c_scale].append((c_parent, c_dig, parsed))
        for (sc_name, h_dig, tid), vals in round_dec_tasks.items():
            round_mean = float(sum(vals) / len(vals))
            if (sc_name, h_dig, tid) in round_inc_pooled:
                task_vals_by_scale[sc_name].setdefault(h_dig, {})[tid] = [round_mean]
            else:
                _add_task(sc_name, h_dig, tid, round_mean)

        # 2) Deduplicated usable episodes, routed strictly to their own eval_scale bucket
        round_ep_tasks: dict[tuple[str, str, str], list[float]] = {}
        round_ep_horizon_pairs: set[tuple[str, str, str]] = set()
        for ep in all_round_eps:
            if is_same_run_reuse(ep):
                continue
            if ep.get("status") not in SCORED_STATUSES:
                continue
            if not score_usable(ep.get("score_status"), ep.get("score_rejudged")):
                continue
            ep_id = str(ep.get("episode") or "").strip()
            if ep_id:
                if ep_id in seen_ep_ids:
                    continue
                seen_ep_ids.add(ep_id)
            ep_sc = EVAL_SCALE_TEMPLATE if bool(ep.get("fast_track")) else EVAL_SCALE_EPISODE
            h_dig = str(ep.get("harness") or "")
            tid = str(ep.get("task") or "")
            if h_dig and tid and (sv := finite_float(ep.get("score"))) is not None:
                round_ep_tasks.setdefault((ep_sc, h_dig, tid), []).append(sv)
            ep_step = str(ep.get("step") or "").strip()
            ep_h_map = ep.get("horizons") or {}
            ep_added_h = False
            h_dest = horizon_task_vals_by_scale[ep_sc]
            if isinstance(ep_h_map, Mapping) and ep_h_map:
                for h_key, hv in ep_h_map.items():
                    if _add_horizon(h_dest, h_dig, h_key, hv, task_id=tid, step_hint=ep_step):
                        ep_added_h = True
            else:
                per_ep_h: dict[HorizonKey, list[float]] = {}
                for cell in ep.get("cells") or ():
                    if isinstance(cell, Mapping):
                        _, sep, h_str = str(cell.get("cell") or "").rpartition("@")
                        hk = _resolve_h_key(h_str, task_id=tid, step_hint=ep_step) if sep else None
                        if hk is not None:
                            raw_val = cell.get("objective", cell.get("skill"))
                            if (cv := finite_float(raw_val)) is not None:
                                per_ep_h.setdefault(hk, []).append(cv)
                for hk, h_list in per_ep_h.items():
                    if _add_horizon(
                        h_dest, h_dig, hk, float(sum(h_list) / len(h_list)), task_id=tid, step_hint=ep_step
                    ):
                        ep_added_h = True
            if ep_added_h and h_dig and tid:
                round_ep_horizon_pairs.add((ep_sc, h_dig, tid))
        for (sc_name, h_dig, tid), vals in round_ep_tasks.items():
            if (sc_name, h_dig, tid) not in round_dec_tasks:
                _add_task(sc_name, h_dig, tid, float(sum(vals) / len(vals)))

        # 3) Template attribution arms: episode_mean/episode_horizons -> agent_episode; template -> template_direct
        attr = round_.get("template_attribution") or {}
        for arm in (attr.get("arms") or {}).values():
            if not isinstance(arm, Mapping):
                continue
            a_dig = str(arm.get("harness") or "")
            if not a_dig:
                continue
            for tid, row in (arm.get("tasks") or {}).items():
                if not isinstance(row, Mapping):
                    continue
                tid_s = str(tid)
                row_step = str(row.get("step") or "").strip()
                arm_reused = (EVAL_SCALE_EPISODE, a_dig, tid_s) in only_reused_pairs or (
                    round_reused_inc
                    and a_dig == inc_dig
                    and (EVAL_SCALE_EPISODE, a_dig, tid_s) not in fresh_ep_pairs
                )
                arm_pooled = (EVAL_SCALE_EPISODE, a_dig, tid_s) in round_inc_pooled
                if tid_s not in task_vals_by_scale[EVAL_SCALE_EPISODE].get(a_dig, {}):
                    _add_task(EVAL_SCALE_EPISODE, a_dig, tid_s, row.get("episode_mean"))
                if not (
                    not arm_pooled
                    and arm_reused
                    and horizon_task_vals_by_scale[EVAL_SCALE_EPISODE].get(a_dig, {}).get(tid_s)
                ) and not (not arm_pooled and (EVAL_SCALE_EPISODE, a_dig, tid_s) in round_ep_horizon_pairs):
                    ep_h = row.get("episode_horizons") or {}
                    for h_k, hv in ep_h.items():
                        _add_horizon(
                            horizon_task_vals_by_scale[EVAL_SCALE_EPISODE],
                            a_dig,
                            h_k,
                            hv,
                            task_id=tid_s,
                            step_hint=row_step,
                            replace=arm_pooled,
                        )
                tpl_obj = row.get("template") if isinstance(row.get("template"), Mapping) else {}
                tpl_existing = task_vals_by_scale[EVAL_SCALE_TEMPLATE].get(a_dig, {})
                if tpl_obj.get("status") == "ok" and tid_s not in tpl_existing:
                    _add_task(EVAL_SCALE_TEMPLATE, a_dig, tid_s, tpl_obj.get("score"))
                tpl_h = tpl_obj.get("horizons") or {}
                for h_k, hv in tpl_h.items():
                    _add_horizon(
                        horizon_task_vals_by_scale[EVAL_SCALE_TEMPLATE],
                        a_dig,
                        h_k,
                        hv,
                        task_id=tid_s,
                        step_hint=row_step,
                    )

    tpl_scores_by_digest = extract_template_direct_scores(view)
    tpl_crashes_by_digest = detect_template_task_crashes(view, tpl_scores=tpl_scores_by_digest)
    for h_dig, tmap in tpl_scores_by_digest.items():
        for tid_s, tsc in tmap.items():
            if tid_s not in task_vals_by_scale[EVAL_SCALE_TEMPLATE].get(h_dig, {}):
                _add_task(EVAL_SCALE_TEMPLATE, h_dig, tid_s, tsc)

    def _collapse_horizon_map(
        src: Mapping[str, Mapping[str, Mapping[HorizonKey, Sequence[float]]]],
    ) -> dict[str, dict[HorizonKey, float]]:
        out_h: dict[str, dict[HorizonKey, float]] = {}
        for dig, by_task in src.items():
            per_h: dict[HorizonKey, list[float]] = {}
            for _tid, hmap in by_task.items():
                for hk, vals in hmap.items():
                    if vals:
                        per_h.setdefault(hk, []).extend(vals)
            if per_h:
                out_h[dig] = {
                    h: float(sum(vals) / len(vals))
                    for h, vals in sorted(per_h.items(), key=lambda kv: _horizon_sort_key(kv[0]))
                    if vals
                }
        return out_h

    resolved_h_by_scale: dict[str, dict[str, dict[HorizonKey, float]]] = {}
    for sc_name in scales:
        resolved_h = _collapse_horizon_map(horizon_task_vals_by_scale[sc_name])
        deltas_sc = horizon_deltas_by_scale[sc_name]
        max_passes = max(3, len(deltas_sc) + 1)
        for _pass in range(max_passes):
            changed = False
            for parent_dig, child_dig, d_map in deltas_sc:
                p_h = resolved_h.get(parent_dig)
                if not p_h:
                    continue
                c_h = resolved_h.setdefault(child_dig, {})
                for h, delta_v in d_map.items():
                    if h not in c_h and h in p_h:
                        c_h[h] = p_h[h] + delta_v
                        changed = True
            if not changed:
                break
        resolved_h_by_scale[sc_name] = resolved_h

    def _build_scale_entry(sc_name: str, dig: str) -> dict[str, Any]:
        t_means = {
            tid: float(sum(vals) / len(vals))
            for tid, vals in sorted(task_vals_by_scale[sc_name].get(dig, {}).items())
            if vals
        }
        g_vals: dict[str, list[float]] = {}
        if task_groups:
            for tid, val in t_means.items():
                grp = task_groups.get(tid)
                if grp:
                    g_vals.setdefault(grp, []).append(val)
        g_means = {g: float(sum(vs) / len(vs)) for g, vs in sorted(g_vals.items()) if vs}
        mean_score = float(sum(t_means.values()) / len(t_means)) if t_means else None
        return {
            "score": mean_score,
            "tasks": t_means,
            "horizons": dict(resolved_h_by_scale[sc_name].get(dig, {})),
            "groups": g_means,
        }

    # Resolve the active scale for top-level projection (explicit scale, or incumbent's latest scale).
    if scale in scales:
        active_scale = str(scale)
    else:
        view_inc = str(view.get("incumbent") or "")
        preferred_scale: str | None = None
        for round_ in reversed(completed):
            r_sc = round_eval_scale(round_)
            if not view_inc:
                preferred_scale = r_sc
                break
            r_digs = {
                str(round_.get("incumbent") or ""),
                str(round_.get("incumbent_after") or ""),
                *(str(c.get("digest") or "") for c in (round_.get("candidates") or ()) if isinstance(c, Mapping)),
                *(str(e.get("harness") or "") for e in round_episodes(round_) if isinstance(e, Mapping)),
            }
            if view_inc in r_digs:
                preferred_scale = r_sc
                break
        if preferred_scale is None and completed:
            preferred_scale = round_eval_scale(completed[-1])
        if preferred_scale is None:
            preferred_scale = EVAL_SCALE_EPISODE
        other_scale = EVAL_SCALE_TEMPLATE if preferred_scale == EVAL_SCALE_EPISODE else EVAL_SCALE_EPISODE
        if view_inc:
            inc_has_pref = bool(
                task_vals_by_scale[preferred_scale].get(view_inc)
                or resolved_h_by_scale[preferred_scale].get(view_inc)
            )
            inc_has_other = bool(
                task_vals_by_scale[other_scale].get(view_inc)
                or resolved_h_by_scale[other_scale].get(view_inc)
            )
            active_scale = preferred_scale if (inc_has_pref or not inc_has_other) else other_scale
        else:
            has_pref = bool(task_vals_by_scale[preferred_scale] or resolved_h_by_scale[preferred_scale])
            has_other = bool(task_vals_by_scale[other_scale] or resolved_h_by_scale[other_scale])
            active_scale = preferred_scale if (has_pref or not has_other) else other_scale

    out: dict[str, dict[str, Any]] = {}
    all_digs = (
        set(task_vals_by_scale[EVAL_SCALE_TEMPLATE])
        | set(task_vals_by_scale[EVAL_SCALE_EPISODE])
        | set(resolved_h_by_scale[EVAL_SCALE_TEMPLATE])
        | set(resolved_h_by_scale[EVAL_SCALE_EPISODE])
        | set(tpl_scores_by_digest)
    )
    for dig in all_digs:
        by_scale = {sc_name: _build_scale_entry(sc_name, dig) for sc_name in scales}
        primary = by_scale[active_scale]
        tpl_t = dict(sorted(tpl_scores_by_digest.get(dig, {}).items()))
        tpl_mean = float(sum(tpl_t.values()) / len(tpl_t)) if tpl_t else None
        tpl_cr = dict(sorted(tpl_crashes_by_digest.get(dig, {}).items()))
        out[dig] = {
            "score": primary["score"],
            "tasks": dict(primary["tasks"]),
            "horizons": dict(primary["horizons"]),
            "groups": dict(primary["groups"]),
            "eval_scale": active_scale,
            "by_scale": by_scale,
            **({"template_score": tpl_mean, "template_tasks": tpl_t} if tpl_t else {}),
            **({"template_crashes": tpl_cr} if tpl_cr else {}),
        }
    return out


def _template_added_lines_pareto(changes: Sequence[Mapping[str, Any]] | None) -> set[str]:
    """Extract normalized added ``template/`` code lines for manual-copy lineage inference in ``clade_progress``."""

    lines: set[str] = set()
    for item in changes or ():
        if not isinstance(item, Mapping):
            continue
        path = str(item.get("path") or "")
        if not path.startswith("template/"):
            continue
        patch = str(item.get("patch") or "")
        for raw in patch.splitlines():
            if raw.startswith("+") and not raw.startswith("+++"):
                stripped = raw[1:].strip()
                if stripped and not stripped.startswith("#"):
                    lines.add(f"{path}:{stripped}")
    return lines


def clade_progress(
    view: Mapping[str, Any],
    prior: Sequence[Mapping[str, Any]] = (),
    *,
    abs_by_digest: Mapping[str, Mapping[str, Any]] | None = None,
    inferred_parents: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute clade-level descendant count and best descendant gain for CMP-style stagnant-clade decay.

    Deduplicates promoted relay candidates against final round decisions and measures true incremental
    descendant gain over the clade origin whenever absolute task/overall scores exist (so stale
    ``+0.12 vs seed`` deltas never mask subsequent stagnation against a stronger incumbent).
    A clade whose descendants spawned ``>= CLADE_STAGNANT_CHILDREN`` (2) compared children while none
    exceeded ``CLADE_STAGNANT_MIN_GAIN`` (+0.001) is flagged ``stagnant=True`` so sampling decays away
    from exhausted lineages.
    """

    abs_map: dict[str, Mapping[str, Any]] = dict(abs_by_digest) if abs_by_digest is not None else {}
    if abs_by_digest is None:
        for other in (view, *prior):
            for dig, entry in extract_absolute_scores(other).items():
                abs_map.setdefault(dig, entry)

    def _abs_shared_diff(cand_dig: str, ref_dig: str) -> float | None:
        if not cand_dig or not ref_dig or cand_dig not in abs_map or ref_dig not in abs_map:
            return None
        c_entry = abs_map[cand_dig]
        r_entry = abs_map[ref_dig]
        c_by_sc = c_entry.get("by_scale") if isinstance(c_entry.get("by_scale"), Mapping) else None
        r_by_sc = r_entry.get("by_scale") if isinstance(r_entry.get("by_scale"), Mapping) else None
        if c_by_sc is not None and r_by_sc is not None:
            pref = str(c_entry.get("eval_scale") or "")
            scale_order = [
                sc for sc in (pref, EVAL_SCALE_TEMPLATE, EVAL_SCALE_EPISODE)
                if sc in (EVAL_SCALE_TEMPLATE, EVAL_SCALE_EPISODE)
            ]
            for sc_name in dict.fromkeys(scale_order):
                c_sc = c_by_sc.get(sc_name) if isinstance(c_by_sc.get(sc_name), Mapping) else {}
                r_sc = r_by_sc.get(sc_name) if isinstance(r_by_sc.get(sc_name), Mapping) else {}
                c_tasks = c_sc.get("tasks") or {}
                r_tasks = r_sc.get("tasks") or {}
                shared = sorted(set(r_tasks) & set(c_tasks))
                if shared:
                    return float(sum(c_tasks[t] - r_tasks[t] for t in shared) / len(shared))
                if r_tasks and c_tasks:
                    continue
                r_score = finite_float(r_sc.get("score"))
                c_score = finite_float(c_sc.get("score"))
                if r_score is not None and c_score is not None:
                    return float(c_score - r_score)
            return None
        r_tasks = r_entry.get("tasks") or {}
        c_tasks = c_entry.get("tasks") or {}
        shared = sorted(set(r_tasks) & set(c_tasks))
        if shared:
            return float(sum(c_tasks[t] - r_tasks[t] for t in shared) / len(shared))
        if r_tasks and c_tasks:
            return None
        r_score = finite_float(r_entry.get("score"))
        c_score = finite_float(c_entry.get("score"))
        if r_score is not None and c_score is not None:
            return float(c_score - r_score)
        return None

    def _incremental_gain(origin: str, child: str, raw_delta: float) -> float | None:
        if origin and child and origin in abs_map and child in abs_map:
            return _abs_shared_diff(child, origin)
        return raw_delta

    view_inc = str(view.get("incumbent") or "")
    adopted_digests: set[str] = {view_inc} if view_inc else set()
    trunk_digests: set[str] = {view_inc} if view_inc else set()
    adopted_gen_by_digest: dict[str, int] = {}
    for other in (*prior, view):
        seed_info = other.get("seed") if isinstance(other.get("seed"), Mapping) else {}
        s_dig = str(seed_info.get("digest") or "")
        if s_dig:
            trunk_digests.add(s_dig)
        o_inc = str(other.get("incumbent") or "")
        if o_inc:
            trunk_digests.add(o_inc)
        for round_ in _completed_rounds(other):
            r_gen = int(round_.get("generation") or 0)
            r_inc = str(round_.get("incumbent") or "")
            if r_inc:
                trunk_digests.add(r_inc)
            if round_.get("outcome") == "adopted" and round_.get("incumbent_after"):
                inc_after = str(round_["incumbent_after"])
                adopted_digests.add(inc_after)
                trunk_digests.add(inc_after)
                adopted_gen_by_digest.setdefault(inc_after, r_gen)
            adopted_name = round_.get("adopted")
            for cand in round_.get("candidates") or ():
                if not isinstance(cand, Mapping):
                    continue
                c_dig = str(cand.get("digest") or "")
                dec = cand.get("decision") or {}
                if c_dig and (
                    cand.get("status") == "adopted"
                    or bool(dec.get("adopted"))
                    or (adopted_name and cand.get("name") == adopted_name)
                ):
                    adopted_digests.add(c_dig)
                    trunk_digests.add(c_dig)
                    adopted_gen_by_digest.setdefault(c_dig, r_gen)

    parent_of: dict[str, str] = {}
    edge_gain_by_pair: dict[tuple[str, str], float] = {}
    # (origin_digest, child_digest, gain, beats_inc, is_adopted, child_abs_score)
    records: list[tuple[str, str, float, bool, bool, float | None]] = []
    seen_edges: set[tuple[str, str]] = set()

    def _record_edge(
        origin: str,
        child: str,
        delta: float,
        cand_parent: str,
        cur_inc: str,
        round_inc: str,
        child_adopted: bool = False,
    ) -> None:
        edge = (origin, child) if child else None
        if edge is not None:
            if edge in seen_edges:
                return
            seen_edges.add(edge)
        gain = _incremental_gain(origin, child, delta)
        if gain is None:
            return
        # Without absolute scores, avoid crediting stale cross-incumbent vs-seed deltas
        if (
            gain == delta
            and cur_inc
            and cand_parent
            and cand_parent != cur_inc
            and origin != cand_parent
        ):
            return
        is_adopted = bool(child_adopted or (child and child in adopted_digests))
        if is_adopted:
            beats_inc = True
        else:
            vs_inc = _abs_shared_diff(child, view_inc) if (child and view_inc) else None
            if vs_inc is not None:
                beats_inc = vs_inc > 0.0
            elif not view_inc or round_inc == view_inc:
                beats_inc = delta > 0.0
            else:
                beats_inc = False
        child_score = finite_float((abs_map.get(child) or {}).get("score")) if child else None
        if child and origin:
            edge_gain_by_pair[(origin, child)] = gain
        records.append((origin, child, gain, beats_inc, is_adopted, child_score))

    # (gen, digest, template_added_lines) of earlier unadopted candidates for base=None manual-copy inference
    prior_unadopted_lines: list[tuple[int, str, set[str]]] = []
    seen_prior_digests: set[str] = set()
    ext_inferred = {
        str(k): str(v) for k, v in (inferred_parents or {}).items() if str(k).strip() and str(v).strip()
    }

    def _infer_manual_copy_parent(
        *,
        child: str,
        gen: int,
        round_inc: str,
        cand_lines: set[str],
    ) -> str:
        if len(cand_lines) < 15:
            return ""
        inc_adopted_gen = adopted_gen_by_digest.get(round_inc, 0)
        best_match: tuple[tuple[float, float, int], str] | None = None
        for prev_gen, prev_dig, prev_lines in prior_unadopted_lines:
            if prev_gen >= gen or not prev_dig or prev_dig in (child, round_inc):
                continue
            if inc_adopted_gen > 0 and prev_gen <= inc_adopted_gen:
                continue
            if len(prev_lines) < 15:
                continue
            shared = len(cand_lines & prev_lines)
            if shared < 12:
                continue
            containment = shared / len(prev_lines)
            union = len(cand_lines | prev_lines)
            jaccard = (shared / union) if union > 0 else 0.0
            if containment >= 0.65 and (jaccard >= 0.40 or containment >= 0.75):
                rank = (containment, jaccard, prev_gen)
                if best_match is None or rank > best_match[0]:
                    best_match = (rank, prev_dig)
        return best_match[1] if best_match is not None else ""

    def _resolve_origin(cand: Mapping[str, Any], round_inc: str, *, gen: int) -> tuple[str, set[str]]:
        origin, origin_src = resolve_candidate_origin(cand, round_incumbent=round_inc)
        child = str(cand.get("digest") or "")
        cand_lines = _template_added_lines_pareto(cand.get("changes"))
        if origin_src in ("parent", "incumbent") and origin in trunk_digests and child and child not in trunk_digests:
            ext_p = ext_inferred.get(child, "")
            if ext_p and ext_p != child and ext_p not in trunk_digests:
                origin = ext_p
            else:
                inferred_p = _infer_manual_copy_parent(
                    child=child,
                    gen=gen,
                    round_inc=round_inc,
                    cand_lines=cand_lines,
                )
                if inferred_p:
                    origin = inferred_p
        return origin, cand_lines

    for other in (*prior, view):
        cur_inc = str(other.get("incumbent") or "")
        for round_ in _completed_rounds(other):
            r_gen = int(round_.get("generation") or 0)
            round_inc = str(round_.get("incumbent") or "")
            adopted_name = round_.get("adopted")
            # Prefer authoritative final round decisions over intermediate relay stage records
            round_new_unadopted: list[tuple[int, str, set[str]]] = []
            for cand in round_.get("candidates") or ():
                origin, cand_lines = _resolve_origin(cand, round_inc, gen=r_gen)
                child = str(cand.get("digest") or "")
                if child and origin and child != origin:
                    parent_of.setdefault(child, origin)
                dec = cand.get("decision") or {}
                delta = finite_float(dec.get("delta"))
                if origin and delta is not None and not cand.get("missing"):
                    cand_parent = str(cand.get("parent") or round_inc)
                    c_adopted = bool(
                        cand.get("status") == "adopted"
                        or dec.get("adopted")
                        or (adopted_name and cand.get("name") == adopted_name)
                    )
                    _record_edge(origin, child, delta, cand_parent, cur_inc, round_inc, c_adopted)
                if (
                    child
                    and child not in trunk_digests
                    and child not in seen_prior_digests
                    and len(cand_lines) >= 15
                ):
                    round_new_unadopted.append((r_gen, child, cand_lines))
                    seen_prior_digests.add(child)
            for stage in round_.get("relay_stages") or ():
                rankings = {str(r.get("name") or ""): r for r in (stage.get("ranking") or ()) if isinstance(r, Mapping)}
                for cand in stage.get("candidates") or ():
                    if cand.get("carried_leader"):
                        continue
                    origin, cand_lines = _resolve_origin(cand, round_inc, gen=r_gen)
                    child = str(cand.get("digest") or "")
                    if child and origin and child != origin:
                        parent_of.setdefault(child, origin)
                    rk = rankings.get(str(cand.get("name") or "")) or {}
                    delta = finite_float(rk.get("mean_delta"))
                    if origin and delta is not None:
                        cand_parent = str(cand.get("parent") or round_inc)
                        _record_edge(origin, child, delta, cand_parent, cur_inc, round_inc, False)
                    if (
                        child
                        and child not in trunk_digests
                        and child not in seen_prior_digests
                        and len(cand_lines) >= 15
                    ):
                        round_new_unadopted.append((r_gen, child, cand_lines))
                        seen_prior_digests.add(child)
            prior_unadopted_lines.extend(round_new_unadopted)

    buckets: dict[str, list[float]] = {}
    beats_buckets: dict[str, list[bool]] = {}
    adopted_buckets: dict[str, list[bool]] = {}
    score_buckets: dict[str, list[float | None]] = {}
    desc_buckets: dict[str, set[str]] = {}
    for origin, child, delta, beats_inc, is_adopted, child_score in records:
        seen: set[str] = set()
        cur = origin
        depth = 0
        while cur and cur not in seen and depth < 12:
            seen.add(cur)
            anc_gain = delta if depth == 0 else (_incremental_gain(cur, child, delta) if child else delta)
            if anc_gain is None:
                anc_gain = delta
            buckets.setdefault(cur, []).append(anc_gain)
            beats_buckets.setdefault(cur, []).append(beats_inc)
            adopted_buckets.setdefault(cur, []).append(is_adopted)
            score_buckets.setdefault(cur, []).append(child_score)
            if child and child != cur:
                desc_buckets.setdefault(cur, set()).add(child)
            cur = parent_of.get(cur, "")
            depth += 1

    stats: dict[str, dict[str, Any]] = {}
    for dig, gains in buckets.items():
        count = len(gains)
        max_gain = max(gains) if gains else -math.inf
        pos = sum(1 for g in gains if g >= CLADE_STAGNANT_MIN_GAIN)
        neg = sum(1 for g in gains if g < 0.0)
        beats_flags = beats_buckets.get(dig) or []
        adopted_flags = adopted_buckets.get(dig) or []
        inc_beating = sum(1 for b in beats_flags if b)
        adopted_cnt = sum(1 for a in adopted_flags if a)
        orig_vs_inc = _abs_shared_diff(dig, view_inc) if (view_inc and dig != view_inc) else None
        sub_incumbent = bool(orig_vs_inc is not None and orig_vs_inc < 0.0)
        c_scores = score_buckets.get(dig) or []
        latest_failed = False
        if count >= 2:
            if len(c_scores) == count and all(s is not None for s in c_scores):
                finite_scores = [float(s) for s in c_scores if s is not None]
                latest_failed = finite_scores[-1] <= max(finite_scores[:-1])
            else:
                latest_failed = gains[-1] <= max(gains[:-1])
        base_stagnant = count >= CLADE_STAGNANT_CHILDREN and max_gain < CLADE_STAGNANT_MIN_GAIN
        hole_stagnant = bool(
            sub_incumbent
            and count >= CLADE_STAGNANT_CHILDREN
            and (inc_beating == 0 or latest_failed)
        )
        stagnant = base_stagnant or hole_stagnant
        stats[dig] = {
            "children": count,
            "max_gain": round(max_gain, 6) if math.isfinite(max_gain) else None,
            "positive": pos,
            "negative": neg,
            "incumbent_beating": inc_beating,
            "adopted_descendants": adopted_cnt,
            "sub_incumbent": sub_incumbent,
            "latest_failed_to_improve": latest_failed,
            "descendants": sorted(desc_buckets.get(dig) or ()),
            "stagnant": stagnant,
            "exhausted": stagnant,
        }

    # Part 1: Downward propagation of clade exhaustion across unadopted subtrees so leaf nodes
    # inside a stagnant unadopted plateau (e.g. g7a -> g8b -> g9b) cannot escape with children=0.
    unadopted_children_of: dict[str, list[str]] = {}
    for child_dig, par_dig in parent_of.items():
        if child_dig and par_dig and child_dig != par_dig and child_dig not in trunk_digests:
            unadopted_children_of.setdefault(par_dig, []).append(child_dig)

    stagnant_unadopted_roots = [
        dig for dig, st in stats.items()
        if st.get("stagnant") and dig not in trunk_digests
    ]
    for root_dig in stagnant_unadopted_roots:
        root_st = stats[root_dig]
        root_max_gain = finite_float(root_st.get("max_gain"))
        root_base_stagnant = bool(
            int(root_st.get("children") or 0) >= CLADE_STAGNANT_CHILDREN
            and (root_max_gain is None or root_max_gain < CLADE_STAGNANT_MIN_GAIN)
        )
        queue = list(unadopted_children_of.get(root_dig, ()))
        visited_down: set[str] = {root_dig}
        while queue:
            cur_d = queue.pop(0)
            if not cur_d or cur_d in visited_down or cur_d in trunk_digests:
                continue
            visited_down.add(cur_d)
            cur_st = stats.get(cur_d)
            # If the root was only hole-stagnant (some descendant actually gained >= CLADE_STAGNANT_MIN_GAIN
            # over the root), preserve a child that genuinely beat the root by >= CLADE_STAGNANT_MIN_GAIN
            # and has not itself failed to make progress on its own children.
            if not root_base_stagnant:
                gain_vs_root = _abs_shared_diff(cur_d, root_dig)
                if gain_vs_root is None:
                    gain_vs_root = edge_gain_by_pair.get((root_dig, cur_d))
                cur_own_children = int((cur_st or {}).get("children") or 0)
                cur_own_max = finite_float((cur_st or {}).get("max_gain"))
                cur_own_stalled = cur_own_children >= 1 and (
                    cur_own_max is None or cur_own_max < CLADE_STAGNANT_MIN_GAIN
                )
                if gain_vs_root is not None and gain_vs_root >= CLADE_STAGNANT_MIN_GAIN and not cur_own_stalled:
                    continue
            if cur_st is None:
                stats[cur_d] = {
                    "children": 0,
                    "max_gain": None,
                    "positive": 0,
                    "negative": 0,
                    "incumbent_beating": 0,
                    "adopted_descendants": 0,
                    "sub_incumbent": bool(
                        (dv := (_abs_shared_diff(cur_d, view_inc) if view_inc else None)) is not None and dv < 0.0
                    ),
                    "latest_failed_to_improve": False,
                    "descendants": [],
                    "stagnant": True,
                    "exhausted": True,
                    "stagnant_ancestor": root_dig,
                }
            else:
                cur_st["stagnant"] = True
                cur_st["exhausted"] = True
                cur_st.setdefault("stagnant_ancestor", root_dig)
            queue.extend(unadopted_children_of.get(cur_d, ()))

    # Part 2: Zero-marginal-gain child exclusion: an unadopted child of an unadopted parent whose
    # marginal gain vs its direct parent is < CLADE_STAGNANT_MIN_GAIN (0.001) cannot reset children=0
    # and replace its parent as a fresh stepping-stone (unless it already produced an incumbent-beating
    # or adopted descendant).
    for child_dig, par_dig in parent_of.items():
        if (
            not child_dig
            or not par_dig
            or child_dig == par_dig
            or child_dig in trunk_digests
            or par_dig in trunk_digests
        ):
            continue
        marginal = _abs_shared_diff(child_dig, par_dig)
        if marginal is not None and marginal < CLADE_STAGNANT_MIN_GAIN:
            cur_st = stats.get(child_dig)
            if cur_st is None:
                stats[child_dig] = {
                    "children": 0,
                    "max_gain": None,
                    "positive": 0,
                    "negative": 0,
                    "incumbent_beating": 0,
                    "adopted_descendants": 0,
                    "sub_incumbent": bool(
                        (dv := (_abs_shared_diff(child_dig, view_inc) if view_inc else None)) is not None and dv < 0.0
                    ),
                    "latest_failed_to_improve": False,
                    "descendants": [],
                    "stagnant": False,
                    "exhausted": True,
                    "zero_marginal_gain_child": True,
                    "parent_digest": par_dig,
                    "marginal_gain_vs_parent": round(marginal, 6),
                }
            else:
                cur_max_g = finite_float(cur_st.get("max_gain"))
                broke_through = bool(
                    cur_st.get("adopted_descendants", 0) > 0
                    or (
                        cur_st.get("incumbent_beating", 0) > 0
                        and cur_max_g is not None
                        and cur_max_g >= CLADE_STAGNANT_MIN_GAIN
                    )
                )
                if not broke_through:
                    cur_st["exhausted"] = True
                    cur_st["zero_marginal_gain_child"] = True
                    cur_st["parent_digest"] = par_dig
                    cur_st["marginal_gain_vs_parent"] = round(marginal, 6)

    return stats


def _generation_from_label(label: str, candidate: Mapping[str, Any]) -> int:
    gen = candidate.get("generation")
    if isinstance(gen, int) and gen >= 0:
        return gen
    tail = label.rsplit("-", 1)[-1]
    if tail.startswith("g"):
        digits = ""
        for ch in tail[1:]:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits:
            return int(digits)
    return 0


def extract_points(
    by_label: Mapping[str, dict[str, Any]],
    digests: Mapping[str, str],
    *,
    parent: str | None = None,
    cross_generation: bool = False,
    incumbent_abs: Mapping[str, Any] | None = None,
    abs_by_digest: Mapping[str, Mapping[str, Any]] | None = None,
    families_by_digest: Mapping[str, frozenset[str]] | None = None,
    err_corr_by_digest: Mapping[str, float] | None = None,
    pred_rms_dist_by_digest: Mapping[str, float] | None = None,
    task_groups: Mapping[str, str] | None = None,
) -> list[ArchivePoint]:
    """Build multi-objective points for archived versions that have a complete suite decision.

    When ``parent`` is given and ``cross_generation`` is False, restricts strictly to candidates
    compared against that exact parent baseline.

    When ``cross_generation`` is True, earlier-generation candidates are retained WITHOUT orphaning
    whenever comparable absolute task/overall scores exist relative to ``incumbent_abs``, re-anchoring
    their deltas onto the current incumbent's coordinate frame so stale deltas vs weak earlier
    incumbents never falsely dominate recent candidates.
    """

    inc_abs_tasks: dict[str, float] = {
        str(k): v
        for k, raw in ((incumbent_abs or {}).get("tasks") or {}).items()
        if (v := finite_float(raw)) is not None
    }
    inc_abs_horizons: dict[HorizonKey, float] = {
        hk: v
        for k, raw in ((incumbent_abs or {}).get("horizons") or {}).items()
        if (hk := _parse_horizon_key(k)) is not None and (v := finite_float(raw)) is not None
    }
    inc_abs_groups: dict[str, float] = {
        str(k): v
        for k, raw in ((incumbent_abs or {}).get("groups") or {}).items()
        if (v := finite_float(raw)) is not None
    }
    inc_abs_score = finite_float((incumbent_abs or {}).get("score"))
    inc_abs_tpl_tasks: dict[str, float] = {
        str(k): v
        for k, raw in ((incumbent_abs or {}).get("template_tasks") or {}).items()
        if (v := finite_float(raw)) is not None
    }

    points: list[ArchivePoint] = []
    for label, digest_id in digests.items():
        candidate = by_label.get(label)
        if not isinstance(candidate, dict):
            continue
        cand_parent = str(candidate.get("parent") or "")
        decision = candidate.get("decision")
        if not isinstance(decision, dict) or candidate.get("missing"):
            continue
        dec_reason = str(decision.get("reason") or "").strip()
        cand_passed = bool(decision.get("adopted")) or candidate.get("status") in ("adopted", "passed")
        if is_disqualified_elite_decision(dec_reason, decision, passed=cand_passed):
            continue
        raw_delta = finite_float(decision.get("delta"))
        if raw_delta is None:
            continue

        # Collect absolute scores from abs_by_digest (scale-pure when eval_scale/by_scale exist)
        # and/or decision["tasks"] candidate fields (only when decision scale matches inc_scale).
        cand_abs_entry = (abs_by_digest or {}).get(digest_id) or {}
        inc_scale = str((incumbent_abs or {}).get("eval_scale") or "").strip()
        cand_by_scale = (
            cand_abs_entry.get("by_scale")
            if isinstance(cand_abs_entry.get("by_scale"), Mapping)
            else None
        )
        scale_mismatch_only = False
        sc_view_map: Mapping[str, Any] = {}
        other_view_map: Mapping[str, Any] = {}
        if inc_scale in (EVAL_SCALE_TEMPLATE, EVAL_SCALE_EPISODE) and cand_by_scale is not None:
            sc_view_map = cand_by_scale.get(inc_scale) if isinstance(cand_by_scale.get(inc_scale), Mapping) else {}
            other_sc = EVAL_SCALE_TEMPLATE if inc_scale == EVAL_SCALE_EPISODE else EVAL_SCALE_EPISODE
            other_view_map = cand_by_scale.get(other_sc) if isinstance(cand_by_scale.get(other_sc), Mapping) else {}
            if not (sc_view_map.get("tasks") or sc_view_map.get("score") is not None) and (
                other_view_map.get("tasks") or other_view_map.get("score") is not None
            ):
                scale_mismatch_only = True
            active_abs_view: Mapping[str, Any] = sc_view_map
        else:
            active_abs_view = cand_abs_entry

        if scale_mismatch_only:
            continue

        raw_cand_scale = str(candidate.get("eval_scale") or decision.get("eval_scale") or "").strip()
        if raw_cand_scale not in (EVAL_SCALE_TEMPLATE, EVAL_SCALE_EPISODE):
            if candidate.get("fast_track") is True or decision.get("fast_track") is True:
                raw_cand_scale = EVAL_SCALE_TEMPLATE
            elif candidate.get("fast_track") is False or decision.get("fast_track") is False:
                raw_cand_scale = EVAL_SCALE_EPISODE
            else:
                raw_cand_scale = ""
        tasks_list = decision.get("tasks") or []
        has_ambiguous_dual_scale = bool(
            not raw_cand_scale
            and inc_scale == EVAL_SCALE_TEMPLATE
            and cand_by_scale is not None
            and (sc_view_map.get("tasks") or sc_view_map.get("score") is not None)
            and (other_view_map.get("tasks") or other_view_map.get("score") is not None)
        )
        decision_scale_mismatch = bool(
            (
                inc_scale in (EVAL_SCALE_TEMPLATE, EVAL_SCALE_EPISODE)
                and raw_cand_scale in (EVAL_SCALE_TEMPLATE, EVAL_SCALE_EPISODE)
                and raw_cand_scale != inc_scale
            )
            or has_ambiguous_dual_scale
        )

        same_parent = (parent is None or cand_parent == parent) and not decision_scale_mismatch
        abs_tasks: dict[str, float] = {
            str(k): v
            for k, raw in (active_abs_view.get("tasks") or {}).items()
            if (v := finite_float(raw)) is not None
        }
        if not decision_scale_mismatch:
            for item in tasks_list:
                if isinstance(item, Mapping) and item.get("task"):
                    tid = str(item["task"])
                    if tid not in abs_tasks and (cv := finite_float(item.get("candidate"))) is not None:
                        abs_tasks[tid] = cv
        abs_horizons: dict[HorizonKey, float] = {
            hk: v
            for k, raw in (active_abs_view.get("horizons") or {}).items()
            if (hk := _parse_horizon_key(k)) is not None and (v := finite_float(raw)) is not None
        }
        abs_groups: dict[str, float] = {
            str(k): v
            for k, raw in (active_abs_view.get("groups") or {}).items()
            if (v := finite_float(raw)) is not None
        }
        if not abs_groups and abs_tasks and task_groups:
            g_tmp: dict[str, list[float]] = {}
            for tid, val in abs_tasks.items():
                grp = task_groups.get(tid)
                if grp:
                    g_tmp.setdefault(grp, []).append(val)
            abs_groups = {g: float(sum(vs) / len(vs)) for g, vs in sorted(g_tmp.items()) if vs}
        abs_score = finite_float(active_abs_view.get("score"))
        if abs_score is None and abs_tasks:
            abs_score = float(sum(abs_tasks.values()) / len(abs_tasks))

        if not same_parent:
            if not cross_generation or scale_mismatch_only:
                continue
            shared_tasks = sorted(set(abs_tasks) & set(inc_abs_tasks))
            if shared_tasks:
                task_map = {t: abs_tasks[t] - inc_abs_tasks[t] for t in shared_tasks}
                eff_delta = float(sum(task_map.values()) / len(task_map))
                win_share = sum(1 for v in task_map.values() if v > 0.0) / len(task_map)
            elif abs_tasks and inc_abs_tasks:
                # Both candidate and incumbent have explicit task maps with zero overlap:
                # subtracting aggregate scores across disjoint tasks would invent pseudo-gain.
                continue
            elif abs_score is not None and inc_abs_score is not None:
                task_map = {}
                eff_delta = abs_score - inc_abs_score
                win_share = 1.0 if eff_delta > 0.0 else 0.0
            else:
                # Without comparable absolute scores, refuse stale cross-parent deltas so old weak
                # incumbents never poison stepping-stone selection.
                continue
            horizons = {
                h: abs_horizons[h] - inc_abs_horizons[h]
                for h in sorted(set(abs_horizons) & set(inc_abs_horizons), key=_horizon_sort_key)
            }
            groups = {
                g: abs_groups[g] - inc_abs_groups[g]
                for g in sorted(set(abs_groups) & set(inc_abs_groups))
            }
            delta = eff_delta
        else:
            better = sum(1 for item in tasks_list if (finite_float(item.get("delta")) or 0.0) > 0.0)
            win_share = better / len(tasks_list) if tasks_list else 0.0
            task_map = {}
            for item in tasks_list:
                if (
                    isinstance(item, Mapping)
                    and item.get("task")
                    and (t_val := finite_float(item.get("delta"))) is not None
                ):
                    task_map[str(item["task"])] = t_val
            horizons = {}
            for key, value in (decision.get("horizons") or {}).items():
                if (hk := _parse_horizon_key(key)) is not None and (val := finite_float(value)) is not None:
                    horizons[hk] = val
            groups = {}
            for key, entry in (decision.get("groups") or {}).items():
                raw_g = entry.get("delta") if isinstance(entry, dict) else entry
                if (val := finite_float(raw_g)) is not None:
                    groups[str(key)] = val
            if not groups and task_map and task_groups:
                g_tmp_d: dict[str, list[float]] = {}
                for tid, val in task_map.items():
                    grp = task_groups.get(tid)
                    if grp:
                        g_tmp_d.setdefault(grp, []).append(val)
                groups = {g: float(sum(vs) / len(vs)) for g, vs in sorted(g_tmp_d.items()) if vs}
            delta = raw_delta
            eff_delta = raw_delta

        fams = (families_by_digest or {}).get(digest_id, frozenset())
        ec = (err_corr_by_digest or {}).get(digest_id)
        rms_d = (pred_rms_dist_by_digest or {}).get(digest_id)
        if rms_d is None and isinstance(candidate.get("smoke"), Mapping):
            rms_d = finite_float(candidate["smoke"].get("pred_rms_dist"))
        if rms_d is None:
            rms_d = finite_float(candidate.get("pred_rms_dist"))
        tpl_tasks: dict[str, float] = {
            str(k): v
            for k, raw in (cand_abs_entry.get("template_tasks") or {}).items()
            if (v := finite_float(raw)) is not None
        }
        if not tpl_tasks and isinstance(candidate.get("template_scores"), Mapping):
            tpl_tasks = {
                str(k): v
                for k, raw in candidate["template_scores"].items()
                if (v := finite_float(raw)) is not None
            }
        tpl_score = finite_float(cand_abs_entry.get("template_score"))
        if tpl_score is None and tpl_tasks:
            tpl_score = float(sum(tpl_tasks.values()) / len(tpl_tasks))
        tpl_crashes: dict[str, float] = {
            str(k): v
            for k, raw in (cand_abs_entry.get("template_crashes") or {}).items()
            if (v := finite_float(raw)) is not None and v < TEMPLATE_TASK_CRASH_THRESHOLD
        }
        if not tpl_crashes and same_parent and tpl_tasks and inc_abs_tpl_tasks:
            for tid, sc in tpl_tasks.items():
                if tid in inc_abs_tpl_tasks and (sc - inc_abs_tpl_tasks[tid]) < TEMPLATE_TASK_CRASH_THRESHOLD:
                    tpl_crashes[tid] = round(sc - inc_abs_tpl_tasks[tid], 6)
        base_obj = candidate.get("base") if isinstance(candidate.get("base"), Mapping) else {}
        cand_base = str(base_obj.get("digest") or "")
        points.append(
            ArchivePoint(
                label=label,
                digest=digest_id,
                delta=delta,
                win_share=win_share,
                horizons=horizons,
                groups=groups,
                status=str(candidate.get("status") or ""),
                parent=cand_parent,
                tasks=task_map,
                abs_score=abs_score,
                abs_tasks=abs_tasks,
                abs_horizons=abs_horizons,
                abs_groups=abs_groups,
                effective_delta=eff_delta,
                families=frozenset(fams),
                err_corr=float(ec) if ec is not None and math.isfinite(ec) else None,
                pred_rms_dist=float(rms_d) if rms_d is not None and math.isfinite(rms_d) else None,
                generation=_generation_from_label(label, candidate),
                tpl_score=tpl_score,
                tpl_tasks=tpl_tasks,
                tpl_crashes=tpl_crashes,
                base=cand_base,
            )
        )
    return points


def _effective_delta(point: ArchivePoint) -> float:
    return point.effective_delta if point.effective_delta is not None else point.delta


def _finite_obj(value: Any) -> float:
    fv = finite_float(value)
    return fv if fv is not None else -math.inf


def _objectives(point: ArchivePoint, horizons: Sequence[HorizonKey], groups: Sequence[str]) -> tuple[float, ...]:
    vals = [_finite_obj(_effective_delta(point)), _finite_obj(point.win_share)]
    vals.extend(_finite_obj(point.horizons.get(h)) if h in point.horizons else -math.inf for h in horizons)
    vals.extend(_finite_obj(point.groups.get(g)) if g in point.groups else -math.inf for g in groups)
    return tuple(vals)


def pareto_front(points: Sequence[ArchivePoint]) -> list[ArchivePoint]:
    """Return the non-dominated subset across overall gain, win-rate, per-horizon, and per-group gains."""

    valid = [
        pt for pt in points
        if finite_float(_effective_delta(pt)) is not None and finite_float(pt.win_share) is not None
    ]
    if len(valid) <= 1:
        return valid
    horizons = sorted({h for pt in valid for h in pt.horizons}, key=_horizon_sort_key)
    groups = sorted({g for pt in valid for g in pt.groups})
    vectors = [_objectives(pt, horizons, groups) for pt in valid]
    front: list[ArchivePoint] = []
    for idx, vec_a in enumerate(vectors):
        dominated = False
        for jdx, vec_b in enumerate(vectors):
            if idx == jdx:
                continue
            if all(b >= a for a, b in zip(vec_a, vec_b, strict=True)) and any(
                b > a for a, b in zip(vec_a, vec_b, strict=True)
            ):
                dominated = True
                break
        if not dominated:
            front.append(valid[idx])
    front.sort(key=lambda pt: (-_effective_delta(pt), -pt.win_share, pt.label))
    return front


def niche_leaders(points: Sequence[ArchivePoint]) -> dict[str, ArchivePoint]:
    """MAP-Elites style specialist leaders: best overall, best per horizon, and best per task group."""

    leaders: dict[str, ArchivePoint] = {}
    finite_pts = [pt for pt in points if math.isfinite(_effective_delta(pt))]
    if not finite_pts:
        return leaders
    leaders["overall"] = max(
        finite_pts,
        key=lambda pt: (_effective_delta(pt), pt.win_share if math.isfinite(pt.win_share) else -1.0),
    )
    for h in sorted({h for pt in finite_pts for h in pt.horizons}, key=_horizon_sort_key):
        eligible = [pt for pt in finite_pts if h in pt.horizons and math.isfinite(pt.horizons[h])]
        if eligible:
            leaders[f"h={h}"] = max(eligible, key=lambda pt: (pt.horizons[h], _effective_delta(pt)))
    for g in sorted({g for pt in finite_pts for g in pt.groups}):
        eligible = [pt for pt in finite_pts if g in pt.groups and math.isfinite(pt.groups[g])]
        if eligible:
            leaders[f"group:{g}"] = max(eligible, key=lambda pt: (pt.groups[g], _effective_delta(pt)))
    return leaders


def crossover_pairs(
    points: Sequence[ArchivePoint],
    *,
    max_pairs: int = 3,
    min_niche_advantage: float = 0.001,
    max_overall_drop: float = -0.015,
    incumbent_abs: Mapping[str, Any] | None = None,
    incumbent_digest: str | None = None,
    ancestor_digests: Collection[str] | None = None,
    tried_pairs: Collection[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Suggest complementary parent pairs whose strengths lie on different horizons, groups, or tasks.

    Cross-generation pairs (different ``parent``) are allowed whenever both points carry comparable
    absolute scores (``abs_score is not None``) and comparable absolute breakdowns, and blocked when
    absolute breakdowns are absent. Candidates with severe per-task template crashes
    (``tpl_task_delta < -0.03``), the current incumbent, and direct ancestor incumbents are
    disqualified. When ``incumbent_abs`` carries horizon/group/task baselines, each claimed niche
    win must genuinely exceed ``incumbent_abs`` and synergy is scored by above-incumbent excess
    (preventing stale sub-incumbent holes from fabricating crossover synergy). Already-tried pairs
    in ``tried_pairs`` are excluded.
    """

    excluded_digests: set[str] = set()
    if incumbent_digest and str(incumbent_digest).strip():
        excluded_digests.add(str(incumbent_digest).strip())
    for anc in ancestor_digests or ():
        if anc and str(anc).strip():
            excluded_digests.add(str(anc).strip())

    tried_set: set[frozenset[str]] = set()
    for pair in tried_pairs or ():
        if isinstance(pair, (tuple, list)) and len(pair) == 2:
            x, y = str(pair[0] or "").strip(), str(pair[1] or "").strip()
            if x and y and x != y:
                tried_set.add(frozenset((x, y)))

    inc_tpl_tasks: dict[str, float] = {
        str(k): v
        for k, raw in ((incumbent_abs or {}).get("template_tasks") or {}).items()
        if (v := finite_float(raw)) is not None
    }
    inc_h: dict[HorizonKey, float] = {
        hk: v
        for k, raw in ((incumbent_abs or {}).get("horizons") or {}).items()
        if (hk := _parse_horizon_key(k)) is not None and (v := finite_float(raw)) is not None
    }
    inc_g: dict[str, float] = {
        str(k): v
        for k, raw in ((incumbent_abs or {}).get("groups") or {}).items()
        if (v := finite_float(raw)) is not None
    }
    inc_t: dict[str, float] = {
        str(k): v
        for k, raw in ((incumbent_abs or {}).get("tasks") or {}).items()
        if (v := finite_float(raw)) is not None
    }

    prior_tpl_by_gen = _prior_best_tpl_by_gen(points, inc_tpl_tasks=inc_tpl_tasks)
    viable = [
        pt
        for pt in points
        if pt.digest not in excluded_digests
        and math.isfinite(_effective_delta(pt))
        and _effective_delta(pt) > max_overall_drop
        and not _point_template_crashes(
            pt,
            inc_tpl_tasks=inc_tpl_tasks,
            prior_best_tpl=prior_tpl_by_gen.get(int(pt.generation or 0)),
        )
    ]
    if len(viable) < 2:
        return []
    horizons = sorted({h for pt in viable for h in pt.horizons}, key=_horizon_sort_key)
    groups = sorted({g for pt in viable for g in pt.groups})
    tasks = sorted({t for pt in viable for t in pt.tasks})
    scored: list[tuple[float, dict[str, Any]]] = []
    for i in range(len(viable)):
        for j in range(i + 1, len(viable)):
            a, b = viable[i], viable[j]
            if a.digest == b.digest:
                continue
            if (
                (a.parent and a.parent == b.digest)
                or (b.parent and b.parent == a.digest)
                or (a.base and a.base == b.digest)
                or (b.base and b.base == a.digest)
            ):
                continue
            if (
                frozenset((a.digest, b.digest)) in tried_set
                or frozenset((a.label, b.label)) in tried_set
            ):
                continue
            cross_parent = bool(a.parent and b.parent and a.parent != b.parent)
            if cross_parent and (a.abs_score is None or b.abs_score is None):
                continue
            # Each entry: (niche_label, head_to_head_diff, excess_over_incumbent_or_None)
            a_wins: list[tuple[str, float, float | None]] = []
            b_wins: list[tuple[str, float, float | None]] = []

            # For cross-parent pairs, strictly compare on absolute breakdowns (never fall back to
            # incomparable relative deltas anchored against different parents).
            if cross_parent:
                h_a, h_b = a.abs_horizons, b.abs_horizons
                g_a, g_b = a.abs_groups, b.abs_groups
                t_a, t_b = a.abs_tasks, b.abs_tasks
                h_keys = sorted(set(h_a) & set(h_b), key=_horizon_sort_key)
                g_keys = sorted(set(g_a) & set(g_b))
                t_keys = sorted(set(t_a) & set(t_b))
            else:
                h_a, h_b = a.horizons, b.horizons
                g_a, g_b = a.groups, b.groups
                t_a, t_b = a.tasks, b.tasks
                h_keys = horizons
                g_keys = groups
                t_keys = tasks

            def _over_inc(
                val_in_cmp: float,
                abs_map_pt: Mapping[Any, float],
                inc_map: Mapping[Any, float],
                key: Any,
                is_cross: bool,
            ) -> float | None:
                if key not in inc_map:
                    return None
                if is_cross:
                    return val_in_cmp - inc_map[key]
                if key in abs_map_pt and math.isfinite(abs_map_pt[key]):
                    return abs_map_pt[key] - inc_map[key]
                return val_in_cmp

            for h in h_keys:
                if h in h_a and h in h_b and math.isfinite(h_a[h]) and math.isfinite(h_b[h]):
                    diff = h_a[h] - h_b[h]
                    if diff >= min_niche_advantage:
                        over = _over_inc(h_a[h], a.abs_horizons, inc_h, h, cross_parent)
                        if over is None or over >= min_niche_advantage:
                            a_wins.append((f"h={h}", diff, over))
                    elif -diff >= min_niche_advantage:
                        over = _over_inc(h_b[h], b.abs_horizons, inc_h, h, cross_parent)
                        if over is None or over >= min_niche_advantage:
                            b_wins.append((f"h={h}", -diff, over))
            for g in g_keys:
                if g in g_a and g in g_b and math.isfinite(g_a[g]) and math.isfinite(g_b[g]):
                    diff = g_a[g] - g_b[g]
                    if diff >= min_niche_advantage:
                        over = _over_inc(g_a[g], a.abs_groups, inc_g, g, cross_parent)
                        if over is None or over >= min_niche_advantage:
                            a_wins.append((f"组 {g}", diff, over))
                    elif -diff >= min_niche_advantage:
                        over = _over_inc(g_b[g], b.abs_groups, inc_g, g, cross_parent)
                        if over is None or over >= min_niche_advantage:
                            b_wins.append((f"组 {g}", -diff, over))
            if not (a_wins and b_wins):
                t_a_wins: list[tuple[str, float, float | None]] = []
                t_b_wins: list[tuple[str, float, float | None]] = []
                task_thresh = max(0.0015, 1.5 * min_niche_advantage)
                for t in t_keys:
                    if t in t_a and t in t_b and math.isfinite(t_a[t]) and math.isfinite(t_b[t]):
                        diff = t_a[t] - t_b[t]
                        if diff >= task_thresh:
                            over = _over_inc(t_a[t], a.abs_tasks, inc_t, t, cross_parent)
                            if over is None or over >= min_niche_advantage:
                                t_a_wins.append((f"任务 {t}", diff, over))
                        elif -diff >= task_thresh:
                            over = _over_inc(t_b[t], b.abs_tasks, inc_t, t, cross_parent)
                            if over is None or over >= min_niche_advantage:
                                t_b_wins.append((f"任务 {t}", -diff, over))
                if t_a_wins and t_b_wins:
                    a_wins, b_wins = t_a_wins, t_b_wins
            if a_wins and b_wins:
                best_a = max(a_wins, key=lambda item: (item[2] if item[2] is not None else item[1], item[1]))
                best_b = max(b_wins, key=lambda item: (item[2] if item[2] is not None else item[1], item[1]))
                a_syn = best_a[2] if best_a[2] is not None else best_a[1]
                b_syn = best_b[2] if best_b[2] is not None else best_b[1]
                fam_bonus = 0.002 if (a.families and b.families and a.families != b.families) else 0.0
                synergy = min(a_syn, b_syn) + 0.25 * (_effective_delta(a) + _effective_delta(b)) + fam_bonus
                scored.append((
                    synergy,
                    {
                        "a": a.label,
                        "b": b.label,
                        "a_digest": a.digest,
                        "b_digest": b.digest,
                        "a_strength": f"{best_a[0]}（+{a_syn:.4f}）",
                        "b_strength": f"{best_b[0]}（+{b_syn:.4f}）",
                        "synergy": round(synergy, 4),
                        "cross_generation": cross_parent,
                        "distinct_families": bool(a.families and b.families and a.families != b.families),
                    },
                ))
    scored.sort(key=lambda item: (-item[0], item[1]["a"], item[1]["b"]))
    return [item for _, item in scored[:max_pairs]]


def dgm_parent_weights(
    points: Sequence[ArchivePoint],
    children_counts: Mapping[str, int] | None = None,
    *,
    base_weight: float = 0.02,
    clade_stats: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Darwin-Godel decaying exploration weights: ``quality / (1 + children)``,
    optionally weighted by CMP clade progress.

    When ``clade_stats`` is provided, stagnant clades (whose descendants had ``< 0.001`` gain over ``>= 2``
    children) are decayed strongly while clades showing genuine descendant progress are rewarded.
    """

    valid_points = [pt for pt in points if math.isfinite(_effective_delta(pt))]
    if not valid_points:
        return []
    counts = children_counts or {}
    floor = min(0.0, min(_effective_delta(pt) for pt in valid_points))
    raw: list[tuple[ArchivePoint, int, float, bool]] = []
    for pt in valid_points:
        children = max(0, int(counts.get(pt.digest, 0)))
        eff_d = _effective_delta(pt)
        quality = max(base_weight, (eff_d - floor) + base_weight)
        stagnant_clade = False
        cmp_mult = 1.0
        if clade_stats and pt.digest in clade_stats:
            st = clade_stats[pt.digest]
            clade_n = max(children, int(st.get("children") or 0))
            max_g = finite_float(st.get("max_gain"))
            if st.get("stagnant") or st.get("exhausted") or st.get("zero_marginal_gain_child"):
                stagnant_clade = True
                cmp_mult = 0.25 / (1.0 + max(0, clade_n - CLADE_STAGNANT_CHILDREN))
            elif max_g is not None and max_g >= CLADE_STAGNANT_MIN_GAIN:
                cmp_mult = 1.0 + min(0.75, max_g / 0.01)
        weight = (quality * cmp_mult) / (1.0 + children)
        raw.append((pt, children, weight, stagnant_clade))
    total = sum(w for _, _, w, _ in raw) or 1.0
    ranked = [
        {
            "label": pt.label,
            "digest": pt.digest,
            "delta": round(_effective_delta(pt), 6),
            "win_share": round(pt.win_share, 4) if math.isfinite(pt.win_share) else 0.0,
            "children": children,
            "stagnant_clade": stagnant_clade,
            "weight": round(weight, 6),
            "share": round(weight / total, 4),
        }
        for pt, children, weight, stagnant_clade in raw
    ]
    ranked.sort(key=lambda item: (-item["weight"], -item["delta"], item["label"]))
    return ranked


def _clade_exhaustion(
    digest: str,
    counts: Mapping[str, int],
    clade_stats: Mapping[str, Mapping[str, Any]] | None,
    *,
    eff_delta: float | None = None,
) -> tuple[int, bool, bool]:
    """Return ``(children, stagnant_clade, exhausted)`` for island/stepping-stone eviction.

    Productive clades (with ``positive > 0`` or ``max_gain >= CLADE_STAGNANT_MIN_GAIN`` and not
    flagged ``stagnant``) are retained even when ``children >= 2``. However, sub-incumbent
    hole-climbing clades (``eff_delta < 0`` with ``children >= 2`` and zero incumbent-beating/adopted
    descendants, or whose latest child failed to improve over its best prior child) are marked both
    ``stagnant`` and ``exhausted`` so degraded parents cannot live forever by spawning slightly less
    bad sub-incumbent children.
    """

    children = max(0, int(counts.get(digest, 0)))
    st = (clade_stats.get(digest) or {}) if clade_stats else {}
    clade_children = max(children, int(st.get("children") or 0))
    clade_positive = int(st.get("positive") or 0)
    clade_max_gain = finite_float(st.get("max_gain"))
    is_sub_incumbent = bool(
        (eff_delta is not None and math.isfinite(eff_delta) and eff_delta < 0.0)
        or st.get("sub_incumbent")
    )
    has_inc_key = "incumbent_beating" in st
    inc_beating = int(st.get("incumbent_beating") or 0) if has_inc_key else None
    adopted_desc = int(st.get("adopted_descendants") or 0) if "adopted_descendants" in st else 0
    latest_failed = bool(st.get("latest_failed_to_improve", False))
    if has_inc_key:
        zero_inc_beating = inc_beating == 0 and adopted_desc == 0
    elif is_sub_incumbent and eff_delta is not None and clade_max_gain is not None:
        zero_inc_beating = (eff_delta + clade_max_gain) <= 0.0
    else:
        zero_inc_beating = False
    hole_climbing_exhausted = bool(
        is_sub_incumbent
        and clade_children >= CLADE_STAGNANT_CHILDREN
        and (zero_inc_beating or latest_failed)
    )
    zero_marginal_child = bool(st.get("zero_marginal_gain_child"))
    productive_clade = bool(
        st
        and not st.get("stagnant")
        and not st.get("exhausted")
        and not zero_marginal_child
        and not hole_climbing_exhausted
        and (
            clade_positive > 0
            or (clade_max_gain is not None and clade_max_gain >= CLADE_STAGNANT_MIN_GAIN)
        )
    )
    stagnant_clade = (
        bool(st.get("stagnant"))
        or hole_climbing_exhausted
        or (
            bool(st)
            and clade_children >= CLADE_EVICT_CHILDREN
            and clade_positive == 0
            and (clade_max_gain is None or clade_max_gain < CLADE_STAGNANT_MIN_GAIN)
        )
    )
    exhausted = bool(
        stagnant_clade
        or zero_marginal_child
        or bool(st.get("exhausted"))
        or (children >= 2 and not productive_clade)
    )
    return children, stagnant_clade, exhausted


def _behavioral_basin_stats(
    points: Sequence[ArchivePoint],
    counts: Mapping[str, int],
    clade_stats: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Cluster unadopted points whose per-task delta vectors agree within
    ``BEHAVIORAL_BASIN_MAX_TASK_DIFF`` (0.0015) and share a regressing task
    (``< BEHAVIORAL_BASIN_REGRESS_FLOOR`` = -0.005) into a shared attempt count.

    Closes the ``base=None`` manual-copy lineage-laundering loophole (e.g. Run 3 ``g8a``):
    manual copies landing in the exact same regressing task-delta basin share one attempt pool
    and inherit exhaustion once the basin has ``>= CLADE_STAGNANT_CHILDREN`` non-improving attempts
    or contains an already-stagnant/exhausted member.
    """

    candidates = [
        pt for pt in points
        if pt.status != "adopted"
        and pt.digest
        and len(pt.tasks) >= 2
        and all(math.isfinite(v) for v in pt.tasks.values())
    ]
    n = len(candidates)
    if n < 2:
        return {}

    uf = list(range(n))

    def _find(x: int) -> int:
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            uf[ry] = rx

    for i in range(n):
        ti = candidates[i].tasks
        for j in range(i + 1, n):
            tj = candidates[j].tasks
            shared = [t for t in ti if t in tj]
            if len(shared) < 2:
                continue
            if not any(
                ti[t] < BEHAVIORAL_BASIN_REGRESS_FLOOR and tj[t] < BEHAVIORAL_BASIN_REGRESS_FLOOR
                for t in shared
            ):
                continue
            if max(abs(ti[t] - tj[t]) for t in shared) < BEHAVIORAL_BASIN_MAX_TASK_DIFF:
                _union(i, j)

    clusters: dict[int, list[ArchivePoint]] = {}
    for idx, pt in enumerate(candidates):
        clusters.setdefault(_find(idx), []).append(pt)

    out: dict[str, dict[str, Any]] = {}
    for members in clusters.values():
        if len(members) < 2:
            continue
        ordered = sorted(members, key=lambda p: (p.generation, p.label, p.digest))
        earliest = ordered[0]
        earliest_d = _effective_delta(earliest)
        later_gains = [
            _effective_delta(p) - earliest_d
            for p in ordered[1:]
            if math.isfinite(_effective_delta(p)) and math.isfinite(earliest_d)
        ]
        max_gain = max(later_gains) if later_gains else 0.0
        sum_counts = sum(max(0, int(counts.get(p.digest, 0))) for p in ordered)
        max_clade_ch = max(
            (int(((clade_stats or {}).get(p.digest) or {}).get("children") or 0) for p in ordered),
            default=0,
        )
        shared_attempts = max(len(ordered) - 1, sum_counts, max_clade_ch)
        any_stagnant = any(
            bool(((clade_stats or {}).get(p.digest) or {}).get("stagnant"))
            for p in ordered
        )
        basin_exhausted = bool(
            any_stagnant
            or (shared_attempts >= CLADE_STAGNANT_CHILDREN and max_gain < CLADE_STAGNANT_MIN_GAIN)
        )
        info = {
            "members": [p.digest for p in ordered],
            "size": len(ordered),
            "attempts": shared_attempts,
            "max_gain": round(max_gain, 6),
            "exhausted": basin_exhausted,
        }
        for p in ordered:
            out[p.digest] = dict(info)
    return out


def select_stepping_stone_parent(
    points: Sequence[ArchivePoint],
    children_counts: Mapping[str, int] | None = None,
    *,
    min_delta: float = -0.0015,
    min_win_share: float = 0.5,
    clade_stats: Mapping[str, Mapping[str, Any]] | None = None,
    incumbent_abs: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Pick the highest-priority non-stagnant, non-crashed stepping-stone parent for exploration slot initialization."""

    counts = children_counts or {}
    basin_stats = _behavioral_basin_stats(points, counts, clade_stats)
    eff_counts: dict[str, int] = dict(counts)
    for dig, b_info in basin_stats.items():
        eff_counts[dig] = max(int(eff_counts.get(dig, 0)), int(b_info.get("attempts") or 0))
    inc_tpl_tasks: dict[str, float] = {
        str(k): v
        for k, raw in ((incumbent_abs or {}).get("template_tasks") or {}).items()
        if (v := finite_float(raw)) is not None
    }
    prior_tpl_by_gen = _prior_best_tpl_by_gen(points, inc_tpl_tasks=inc_tpl_tasks)
    eligible: list[ArchivePoint] = []
    for pt in points:
        eff_d = _effective_delta(pt)
        if not math.isfinite(eff_d) or not math.isfinite(pt.win_share):
            continue
        if eff_d < min_delta or pt.win_share < min_win_share:
            continue
        if _point_template_crashes(
            pt,
            inc_tpl_tasks=inc_tpl_tasks,
            prior_best_tpl=prior_tpl_by_gen.get(int(pt.generation or 0)),
        ):
            continue
        b_info = basin_stats.get(pt.digest)
        if b_info and b_info.get("exhausted"):
            continue
        st = (clade_stats or {}).get(pt.digest) or {}
        if st.get("zero_marginal_gain_child"):
            continue
        children, stagnant_clade, _ = _clade_exhaustion(pt.digest, eff_counts, clade_stats, eff_delta=eff_d)
        if stagnant_clade:
            continue
        if (
            children >= CLADE_EVICT_CHILDREN
            and clade_stats
            and int(st.get("positive") or 0) == 0
        ):
            continue
        eligible.append(pt)
    if not eligible:
        return None
    unexhausted = [
        pt for pt in eligible
        if not _clade_exhaustion(pt.digest, eff_counts, clade_stats, eff_delta=_effective_delta(pt))[2]
    ]
    pool = unexhausted or eligible
    positive = [pt for pt in pool if _effective_delta(pt) > 0.0]
    ranked = dgm_parent_weights(positive or pool, eff_counts, clade_stats=clade_stats)
    return ranked[0] if ranked else None


def build_island_table(
    points: Sequence[ArchivePoint],
    *,
    incumbent_digest: str = "",
    incumbent_families: Iterable[str] = (),
    incumbent_abs: Mapping[str, Any] | None = None,
    children_counts: Mapping[str, int] | None = None,
    clade_stats: Mapping[str, Mapping[str, Any]] | None = None,
    hetero_drop_floor: float | None = None,
    specialist_drop_floor: float | None = None,
) -> dict[str, Any]:
    """Build a stateless run-internal 3-niche island table from comparable archived points.

    - ``island_0`` (Exploit / Stepping-Stone): CMP-weighted stepping stones decaying stagnant clades.
    - ``island_1`` (Heterogeneous Paradigm): behaviorally distant niche (ranked by ``behavior_distance``
      combining ``1 - err_corr`` and normalized prediction RMS distance) with scale-adaptive drop tolerance;
      retains productive clades while evicting genuinely stagnant / zero-progress clades and disqualifying
      candidates with severe per-task template crashes (``tpl_task_delta < -0.03``).
    - ``island_2`` (Specialist): strongest non-stagnant, non-crashed specialist on the incumbent's weakest
      horizon or group.
    """

    counts = children_counts or {}
    inc_fams = frozenset(incumbent_families)
    pool = [pt for pt in points if pt.digest != incumbent_digest and math.isfinite(_effective_delta(pt))]
    basin_stats = _behavioral_basin_stats(pool, counts, clade_stats)
    eff_counts: dict[str, int] = dict(counts)
    for dig, b_info in basin_stats.items():
        eff_counts[dig] = max(int(eff_counts.get(dig, 0)), int(b_info.get("attempts") or 0))
    inc_score = finite_float((incumbent_abs or {}).get("score"))
    inc_tpl_tasks: dict[str, float] = {
        str(k): v
        for k, raw in ((incumbent_abs or {}).get("template_tasks") or {}).items()
        if (v := finite_float(raw)) is not None
    }
    prior_tpl_by_gen = _prior_best_tpl_by_gen(points, inc_tpl_tasks=inc_tpl_tasks)
    crashed_by_digest: dict[str, dict[str, float]] = {}
    for pt in pool:
        cr = _point_template_crashes(
            pt,
            inc_tpl_tasks=inc_tpl_tasks,
            prior_best_tpl=prior_tpl_by_gen.get(int(pt.generation or 0)),
            incumbent_digest=incumbent_digest,
        )
        if cr:
            crashed_by_digest[pt.digest] = cr

    eff_hetero_floor = (
        float(hetero_drop_floor)
        if hetero_drop_floor is not None
        else relative_drop_floor(
            inc_score, pool, ratio=HETERO_DROP_RATIO, default_floor=HETERO_DROP_FLOOR, max_abs_floor=0.05
        )
    )
    eff_specialist_floor = (
        float(specialist_drop_floor)
        if specialist_drop_floor is not None
        else relative_drop_floor(
            inc_score, pool, ratio=SPECIALIST_DROP_RATIO, default_floor=SPECIALIST_DROP_FLOOR, max_abs_floor=0.04
        )
    )

    # Suppress any parent ``pt`` in ``pool`` when a non-crashed descendant in ``pool`` strictly dominates
    # ``pt``'s absolute score (or effective delta when ``abs_score`` is absent), preventing degraded parents
    # like Run #3 ``g8b`` from being re-seeded ahead of strictly stronger descendants like ``g9b``.
    direct_children_in_pool: dict[str, set[str]] = {}
    for pt in pool:
        if pt.parent and pt.parent != pt.digest:
            direct_children_in_pool.setdefault(pt.parent, set()).add(pt.digest)
        if pt.base and pt.base != pt.digest:
            direct_children_in_pool.setdefault(pt.base, set()).add(pt.digest)
    pool_by_digest: dict[str, ArchivePoint] = {pt.digest: pt for pt in pool}

    def _descendants_in_pool(root_dig: str) -> set[str]:
        found: set[str] = set()
        stack: list[str] = list(direct_children_in_pool.get(root_dig, ()))
        if clade_stats and isinstance(clade_stats.get(root_dig), Mapping):
            stack.extend(str(d) for d in (clade_stats[root_dig].get("descendants") or ()) if d)
        while stack:
            cur = stack.pop()
            if not cur or cur == root_dig or cur in found:
                continue
            found.add(cur)
            for nxt in direct_children_in_pool.get(cur, ()):
                if nxt not in found:
                    stack.append(nxt)
            if clade_stats and isinstance(clade_stats.get(cur), Mapping):
                for nxt in clade_stats[cur].get("descendants") or ():
                    nxt_s = str(nxt)
                    if nxt_s and nxt_s not in found:
                        stack.append(nxt_s)
        return found

    dominated_parents: set[str] = set()
    for pt in pool:
        pt_eff = _effective_delta(pt)
        for desc_dig in _descendants_in_pool(pt.digest):
            desc = pool_by_digest.get(desc_dig)
            if desc is None or desc.digest in crashed_by_digest:
                continue
            desc_st = (clade_stats or {}).get(desc.digest) or {}
            if desc_st.get("zero_marginal_gain_child"):
                continue
            if desc.abs_score is not None and pt.abs_score is not None:
                if desc.abs_score > pt.abs_score + 1e-9:
                    dominated_parents.add(pt.digest)
                    break
            elif _effective_delta(desc) > pt_eff + 1e-9:
                dominated_parents.add(pt.digest)
                break

    # Island 0: CMP-weighted stepping stones (evict stagnant clades, exhausted basins, and severe template crashes)
    i0_floor = max(eff_specialist_floor, -0.005)
    i0_eligible = [
        pt
        for pt in pool
        if _effective_delta(pt) >= i0_floor
        and pt.digest not in crashed_by_digest
        and pt.digest not in dominated_parents
        and not (basin_stats.get(pt.digest) or {}).get("exhausted")
        and not ((clade_stats or {}).get(pt.digest) or {}).get("zero_marginal_gain_child")
    ]
    i0_ranked = dgm_parent_weights(i0_eligible, eff_counts, clade_stats=clade_stats)
    i0_leader = next(
        (
            item
            for item in i0_ranked
            if not _clade_exhaustion(
                str(item["digest"]),
                eff_counts,
                clade_stats,
                eff_delta=finite_float(item.get("delta")),
            )[1]
        ),
        None,
    )

    # Island 1: Behaviorally diverse / heterogeneous paradigm niche (scale-adaptive drop floor)
    # Productive clades are retained; stagnant/zero-progress/hole-climbing clades and dominated parents are
    # evicted, severe template crashes (tpl_task_delta < -0.03) are disqualified, and score degradation
    # carries an explicit penalty so noisier degraded candidates cannot outrank higher-scoring peers purely
    # by lowering err_corr.
    i1_candidates: list[tuple[tuple[float, int, float, str], dict[str, Any]]] = []
    i1_evicted: list[str] = []
    i1_disqualified_crash: list[str] = []
    for pt in pool:
        eff_d = _effective_delta(pt)
        if eff_d < eff_hetero_floor:
            continue
        b_dist = behavior_distance(pt.err_corr, pt.pred_rms_dist)
        has_new_family = bool(pt.families - inc_fams) and (pt.err_corr is None or pt.err_corr < 0.992)
        corr_distinct = pt.err_corr is None or pt.err_corr <= 1.0 - BEHAVIOR_DIST_MIN + 1e-9
        rms_large_shift = pt.pred_rms_dist is not None and pt.pred_rms_dist >= 0.25
        behaviorally_distinct = (
            b_dist is not None
            and b_dist >= BEHAVIOR_DIST_MIN
            and (corr_distinct or rms_large_shift)
        )
        if not (behaviorally_distinct or has_new_family):
            continue
        if pt.digest in crashed_by_digest:
            i1_disqualified_crash.append(pt.label)
            continue
        if pt.digest in dominated_parents:
            i1_evicted.append(pt.label)
            continue
        children, stagnant_clade, exhausted = _clade_exhaustion(
            pt.digest, eff_counts, clade_stats, eff_delta=eff_d
        )
        if exhausted or (basin_stats.get(pt.digest) or {}).get("exhausted"):
            i1_evicted.append(pt.label)
            continue
        # Prioritize genuine behavioral distance while penalizing score drops (prevents noisy degraded
        # candidates with lower abs_score from outranking stronger peers purely via lower err_corr).
        eff_dist = b_dist if b_dist is not None else (0.10 if has_new_family else 0.0)
        score_drop_penalty = 5.0 * max(0.0, -eff_d) - 2.0 * max(0.0, eff_d)
        novelty_rank = (
            -eff_dist
            - (0.02 if has_new_family else 0.0)
            + 0.02 * min(children, 5)
            + score_drop_penalty
        )
        reason_bits = []
        if pt.err_corr is not None:
            reason_bits.append(f"err_corr={pt.err_corr:.3f}")
        if pt.pred_rms_dist is not None:
            reason_bits.append(f"rms_dist={pt.pred_rms_dist:.3f}")
        if b_dist is not None:
            reason_bits.append(f"behav_dist={b_dist:.3f}")
        if has_new_family:
            reason_bits.append(f"异构族 {format_families(pt.families)}")
        entry = {
            "label": pt.label,
            "digest": pt.digest,
            "delta": round(eff_d, 4),
            "abs_score": round(pt.abs_score, 4) if pt.abs_score is not None else None,
            "err_corr": round(pt.err_corr, 4) if pt.err_corr is not None else None,
            **({"pred_rms_dist": round(pt.pred_rms_dist, 4)} if pt.pred_rms_dist is not None else {}),
            **({"behavior_dist": round(b_dist, 4)} if b_dist is not None else {}),
            "families": sorted(pt.families),
            "children": children,
            "stagnant_clade": stagnant_clade,
            "reason": "，".join(reason_bits),
        }
        i1_candidates.append(((novelty_rank, children, -eff_d, pt.label), entry))
    i1_candidates.sort(key=lambda item: item[0])
    i1_members = [entry for _, entry in i1_candidates[:4]]
    i1_leader = i1_members[0] if i1_members else None

    # Island 2: Weakest-horizon / weakest-group specialist
    inc_h: dict[HorizonKey, float] = {
        hk: v
        for k, raw in ((incumbent_abs or {}).get("horizons") or {}).items()
        if (hk := _parse_horizon_key(k)) is not None and (v := finite_float(raw)) is not None
    }
    inc_g: dict[str, float] = {
        str(k): v
        for k, raw in ((incumbent_abs or {}).get("groups") or {}).items()
        if (v := finite_float(raw)) is not None
    }
    all_h = sorted({h for pt in pool for h in pt.horizons}, key=_horizon_sort_key)
    all_g = sorted({g for pt in pool for g in pt.groups})
    weakest_h = (
        min(inc_h, key=lambda h: (inc_h[h], _horizon_sort_key(h)))
        if inc_h
        else (all_h[-1] if all_h else None)
    )
    weakest_g = min(inc_g, key=inc_g.__getitem__) if inc_g else (all_g[0] if all_g else None)

    i2_candidates: list[tuple[tuple[int, float, int, float, str], dict[str, Any]]] = []
    i2_evicted: list[str] = []
    i2_disqualified_crash: list[str] = []
    for pt in pool:
        eff_d = _effective_delta(pt)
        if not math.isfinite(eff_d) or eff_d < eff_specialist_floor:
            continue
        children, stagnant_clade, exhausted = _clade_exhaustion(
            pt.digest, eff_counts, clade_stats, eff_delta=eff_d
        )
        if (basin_stats.get(pt.digest) or {}).get("exhausted"):
            exhausted = True
        best_gain = -math.inf
        niche_desc = ""
        is_fallback = 0
        if (
            weakest_h is not None
            and weakest_h in pt.horizons
            and math.isfinite(pt.horizons[weakest_h])
            and pt.horizons[weakest_h] > 0.0005
        ):
            best_gain = pt.horizons[weakest_h]
            niche_desc = f"最弱时距 h={weakest_h} ({best_gain:+.4f})"
        if (
            weakest_g is not None
            and weakest_g in pt.groups
            and math.isfinite(pt.groups[weakest_g])
            and pt.groups[weakest_g] > max(0.0005, best_gain)
        ):
            best_gain = pt.groups[weakest_g]
            niche_desc = f"最弱组 {weakest_g} ({best_gain:+.4f})"
        if not niche_desc:
            is_fallback = 1
            # Fallback: strongest positive gain on any horizon or group
            for h, hv in pt.horizons.items():
                if math.isfinite(hv) and hv > max(0.001, best_gain):
                    best_gain = hv
                    niche_desc = f"专长时距 h={h} ({hv:+.4f})"
            for g, gv in pt.groups.items():
                if math.isfinite(gv) and gv > max(0.001, best_gain):
                    best_gain = gv
                    niche_desc = f"专长组 {g} ({gv:+.4f})"
        if niche_desc:
            if pt.digest in crashed_by_digest:
                i2_disqualified_crash.append(pt.label)
                continue
            if exhausted or pt.digest in dominated_parents:
                i2_evicted.append(pt.label)
                continue
            entry = {
                "label": pt.label,
                "digest": pt.digest,
                "delta": round(eff_d, 4),
                "children": children,
                "stagnant_clade": stagnant_clade,
                "niche": niche_desc,
                "niche_gain": round(best_gain, 4),
            }
            i2_candidates.append(((is_fallback, -best_gain, children, -eff_d, pt.label), entry))
    i2_candidates.sort(key=lambda item: item[0])
    i2_members = [entry for _, entry in i2_candidates[:4]]
    # Prefer an unexhausted Island 2 leader distinct from Island 1's leader when multiple specialists exist
    i1_dig = i1_leader["digest"] if i1_leader else None
    i2_leader = (
        next((m for m in i2_members if m["digest"] != i1_dig), None)
        or (i2_members[0] if i2_members else None)
    )

    return {
        "island_0": {"name": "主干踏脚石岛 (CMP 衰减)", "leader": i0_leader, "members": i0_ranked[:4]},
        "island_1": {
            "name": f"异构正交范式岛 (行为距离优先, Δ≥{eff_hetero_floor:+.4f})",
            "drop_floor": eff_hetero_floor,
            "leader": i1_leader,
            "members": i1_members,
            **({"evicted": i1_evicted} if i1_evicted else {}),
            **({"disqualified_template_crash": i1_disqualified_crash} if i1_disqualified_crash else {}),
        },
        "island_2": {
            "name": "最弱时距/分组专长岛",
            "drop_floor": eff_specialist_floor,
            "weakest_horizon": weakest_h,
            "weakest_group": weakest_g,
            "leader": i2_leader,
            "members": i2_members,
            **({"evicted": i2_evicted} if i2_evicted else {}),
            **({"disqualified_template_crash": i2_disqualified_crash} if i2_disqualified_crash else {}),
        },
    }


def build_structural_directives(
    struct_warnings: Sequence[str] = (),
    *,
    max_local_seconds: float = 0.0,
    atlas: Any = None,
) -> list[str]:
    """Generate domain-agnostic runtime black-box remediation and Data-Atlas structural directives."""

    directives: list[str] = []
    clean_warns = [str(w).strip() for w in struct_warnings if str(w).strip()]
    has_o_t2 = any(("O(T²" in w or "O(T^2)" in w) for w in clean_warns)
    has_unbatched_tabular = any("表格推理未批量化" in w for w in clean_warns)
    has_tsfm_dropoff = any(("TSFM 预热后中断" in w or "tsfm_dropoff" in w) for w in clean_warns)
    has_unused_future = any(("已知未来特征未使用" in w or "已知未来协变量未生效" in w) for w in clean_warns)
    other_warns = [
        w for w in clean_warns
        if not (
            "O(T²" in w
            or "O(T^2)" in w
            or "表格推理未批量化" in w
            or "TSFM 预热后中断" in w
            or "tsfm_dropoff" in w
            or "已知未来特征未使用" in w
            or "已知未来协变量未生效" in w
        )
    ]
    is_slow = has_o_t2 or max_local_seconds > 20.0

    if is_slow:
        speed_note = (
            f"（当前单任务本地耗时 {max_local_seconds:.1f}s > 20s）"
            if max_local_seconds > 20.0
            else "（实测存在 O(T²) 推理复杂度）"
        )
        directives.append(
            f"**推理提速与 O(1) 尾部切片算子**{speed_note}：单步 `forecast()` 仅截取最大滞后所需的尾部窗口"
            "并降低不必要的在线重拟合频率，将单任务本地耗时压至 < 5s，"
            "以释放每代 3–5 轮 `screen_templates` 快速原型与堆叠试错空间。"
        )
    if has_unbatched_tabular:
        directives.append(
            "**表格推理批量化算子**（运行期黑盒遥测检出单步多次零散调用表格模型）："
            "请将同句柄多目标/多时距特征合并为单次批量矩阵调用 `predict_tabular`，"
            "多句柄场景改用 `predict_tabular_batch` 合并往返开销。"
        )
    if has_tsfm_dropoff:
        directives.append(
            "**解除 TSFM 预热熔断算子**（运行期检出第 1 步预热后后续起点 TSFM 调用骤降为 0）："
            "请移除把首步冷启动/编译耗时计入熔断阈值的延迟熔断逻辑，仅保留异常回退。"
        )
    if has_unused_future:
        directives.append(
            "**已知未来协变量有效消费算子**（黑盒联合扰动检出 `max|Δy| = 0`）："
            "请核查 `fit(history, future=...)` 与 `forecast(history, future=...)` 是否正确接入并消费"
            "`spec['known_future_columns']` 与 `spec['future_pairings']`，避免未来已知信号被静默丢弃。"
        )
    if other_warns:
        summary_txt = "；".join(w[:120] for w in other_warns[:2])
        directives.append(
            f"**运行期黑盒诊断整改与直接残差 OOF 堆叠算子**（检出告警：{summary_txt}）："
            "请优先消除上述运行期/结构告警，让新特征与异构基学习器直接拟合 `(y − baseline)` 残差，"
            "并在 `calibration_fit` 内部按时间前推折（OOF）用非负凸约束（如 `scipy.optimize.nnls`）估计融合权重。"
        )

    if atlas is not None:
        rstats = getattr(atlas, "residual_stats", None) or {}
        pre_agg = rstats.get("pre") or {}
        uq_agg = rstats.get("uq") or {}
        h_acf = (
            pre_agg.get("h_acf_med")
            or pre_agg.get("h_acf1_med")
            or uq_agg.get("h_acf_med")
            or uq_agg.get("h_acf1_med")
            or {}
        )
        long_acfs = [
            (hk, float(v))
            for h, v in h_acf.items()
            if (hk := _parse_horizon_key(h)) is not None
            and _horizon_step_count(hk) > 1
            and isinstance(v, (int, float))
            and not isinstance(v, bool)
            and v > 0.25
        ]
        if long_acfs:
            top_h, top_v = max(long_acfs, key=lambda kv: kv[1])
            directives.append(
                f"**长时距 AR(1) 残差误差校正**（`data_atlas.md` 显示 `h={top_h}` 因果残差 ACF(h)≈{top_v:+.2f}）："
                "利用起点已揭晓的因果历史预测误差 `e(t−h) = y(t) − ŷ(t|t−h)` 引入有界阻尼 AR(1) 误差校正项，"
                "消除慢漂移持续偏差。"
            )
        confirmed = getattr(atlas, "confirmed_signals", ()) or ()
        if any(
            sig.get("kind") == "self_level"
            and float(sig.get("pre_med_r") or 0.0) < 0.0
            and int(sig.get("horizon") or 1) > 1
            for sig in confirmed
        ):
            directives.append(
                "**长时距状态均值回归阻尼**（`data_atlas.md` 门控确认 `self_level` 负相关）："
                "当当前状态偏离近期稳态水平较大时，在中长时距引入向稳态/季节廓线的阻尼回归项"
                "（state mean-reversion damping），抑制极端态外推过冲。"
            )
        phase_mse = pre_agg.get("phase_mse_share") or uq_agg.get("phase_mse_share") or {}
        valid_phase = {
            int(q): float(v)
            for q, v in phase_mse.items()
            if str(q).isdigit() and isinstance(v, (int, float))
        }
        if valid_phase and max(valid_phase.values()) >= 0.35:
            dom_q = max(valid_phase, key=valid_phase.__getitem__)
            directives.append(
                f"**相位/活跃度状态门控（Regime Gating）**"
                f"（`data_atlas.md` 显示相位 Q{dom_q + 1} 占总 MSE {valid_phase[dom_q]:.0%}）："
                "依据因果可观测相位或变化率将平稳期与跃变期解耦建模（分段模型或软门控混合），"
                "避免平稳期样本稀释跃变期梯度。"
            )
        audit_findings = getattr(atlas, "audit_findings", ()) or ()
        if any("单调累计" in item for item in audit_findings):
            directives.append(
                "**单调累计列差分/剔除**（`data_atlas.md` 选列审计告警）："
                "在特征选择阶段显式检测并剔除单调累计计数列，或严格取一阶差分（步间增量）后再输入模型，消除跨时间段水平漂移。"
            )
    return directives


def operator_schedule_section(
    names: Sequence[str],
    *,
    points: Sequence[ArchivePoint] = (),
    children_counts: Mapping[str, int] | None = None,
    pairs: Sequence[Mapping[str, Any]] = (),
    seeded_bases: Mapping[str, str] | None = None,
    has_crossover_brief: bool = False,
    generation: int = 0,
    is_seed_start: bool = False,
    islands: Mapping[str, Any] | None = None,
    clade_stats: Mapping[str, Mapping[str, Any]] | None = None,
    clean_slate_slots: Iterable[str] = (),
    incumbent_families: Iterable[str] = (),
    used_families: Iterable[str] = (),
    saturated_families: Iterable[str] = (),
    unused_ml_hints: Sequence[str] = (),
    structural_directives: Sequence[str] = (),
    fast_track_active: bool = False,
    mode_b: bool = False,
    mode_b_training: bool | None = None,
    mode_b_pretrained: bool | None = None,
    model_artifact_count: int | None = None,
    stagnant_rounds: int = 0,
    unused_acquired: Sequence[str] | None = None,
    untouched_gpu_families: Sequence[str] | None = None,
    playbook_dead_ends: Iterable[str] = (),
    incumbent_predictor_lines: int = 0,
    incumbent_module_count: int = 0,
    monolith_growing: bool = False,
) -> str:
    """Explicit orthogonal mutation roles across parallel candidate slots in one generation."""

    if not names:
        return ""
    lines: list[str] = []
    pred_l = max(0, int(incumbent_predictor_lines or 0))
    mod_cnt = max(0, int(incumbent_module_count or 0))
    need_modular_slot = bool(
        (pred_l >= 500 and mod_cnt == 0)
        or (pred_l >= 800 and (int(stagnant_rounds or 0) >= 1 or monolith_growing))
    )
    modular_charter_body = (
        f"当前在任 `template/predictor.py` 已达 {pred_l} 行（`modules/` {mod_cnt} 个）："
        '请调用 `scaffold_module(..., scope="predictor")` 封装至少 1 个可跨任务复用的通用确定性原语至 '
        "`modules/<id>/`（含 `contract_test.py` 并由 `template/predictor.py` 经 `harness_modules` 导入调用），"
        "在压降单文件复杂度的同时推进建模性能改进；`scope=\"predictor\"` **保留快速通道（fast-track）资格**，"
        "精简 `>= 15%`（或抽离 `>= 100` 行）可触发 `pareto_modularize`，"
        "`improved` 主指标接近打平（`|Δ差| <= 0.001`）时优先采纳含已验活跃 `modules/` 的候选。"
    )
    eff_mode_b_training = bool(mode_b) if mode_b_training is None else bool(mode_b_training)
    eff_mode_b_pretrained = bool(mode_b) if mode_b_pretrained is None else bool(mode_b_pretrained)
    mode_b_enabled = bool(mode_b or eff_mode_b_training or eff_mode_b_pretrained)
    sat_fams = sorted({
        str(f)
        for f in (*saturated_families, *playbook_dead_ends)
        if f and str(f) not in _NON_BLACKLISTABLE_TRANSPORT_TAGS
    })
    if eff_mode_b_pretrained:
        mode_b_slot_desc = (
            "先调用 `list_model_tools()` 查清就绪 GPU/CPU 模型与训练器速度档位（`speed_tier`），"
            "按数据形态**自主决策工具路线**（绝不强行炼丹）："
            "① **长连续时序任务**（百步以上连续序列）：优先用 `probe_pretrained_model` 探测 "
            "`chronos3_cov`（默认 `max_covariates=32`，超时可降载）/ `chronos3_univar` / `timesfm25` "
            "并结合在线因果残差校准；"
            "② **短轨迹/分段面板任务**（每段步数较短或含分段间隔）：TSFM 表现偏弱属预期物理规律，"
            "**切勿因此放弃 Mode B**——应优先用 `probe_pretrained_model('tabpfn_v2')` 与 "
            "`probe_pretrained_model('tabicl_v2')`（保留原生 NaN + 批量推理）以及 `ecogym_models.fit_tabular`"
            "（`tabpfn_v2` / `tabicl_v2` / `catboost` / `realmlp` / `tabm`）；"
            + (
                "③ 仅当经典/预训练/按任务现训工具仍留有跨任务结构性缺口时，再自主调用 `train_standalone_model`"
                "（内置或自定义 `.py` 训练脚本；迭代旧制品时先读 `evidence/model_artifacts.md` 与 `evidence/trainers/`"
                " 并传 `parent_artifact_digest` + `optimization_note`），叠加严格因果分段块 OOF 门控与本地残差融合；"
                "集成任何制品前须用 `screen_templates` 与无制品基线消融，未增益则从 `template/model_tools.json` 移除；"
                if eff_mode_b_training
                else "并叠加严格因果分段块 OOF 门控与本地残差融合防止负迁移；"
            )
            + "务必正确写入 `template/model_tools.json` 与 `import ecogym_models`。"
        )
    else:
        mode_b_slot_desc = (
            "先调用 `list_model_tools()` 查清就绪 GPU/CPU 训练器速度档位（`speed_tier`）与已获取资源，"
            "按数据形态**自主决策建模路线**（绝不强行炼丹）："
            "① 优先结合内置 GPU 独占训练器（`ecogym_models.fit_sequence` / `ecogym_models.fit_tabular`："
            "`dlinear_revin` / `patchtst_revin` / `tabm` / `realmlp` / `mirnn_masked`）与单任务 `fit_custom_model`；"
            "② 跨任务结构性缺口可调用 `train_standalone_model`"
            "（内置训练器或自定义 `.py` 训练脚本，迭代旧制品时读 `evidence/model_artifacts.md` 与 `evidence/trainers/` "
            "并传 `parent_artifact_digest` + `optimization_note`），叠加严格因果分段块 OOF 门控与本地残差融合；"
            "集成任何制品前须用 `screen_templates` 与无制品基线消融，未增益则从 `template/model_tools.json` 移除；"
            "务必正确写入 `template/model_tools.json` 与 `import ecogym_models`。"
        )
    if len(names) >= 2:
        clean_slate = set(clean_slate_slots)
        dgm_pool = (
            [pt for pt in points if _effective_delta(pt) >= -0.012]
            if fast_track_active
            else points
        )
        dgm = dgm_parent_weights(dgm_pool, children_counts, clade_stats=clade_stats)
        unexplored = next((item for item in dgm if item["children"] == 0 and not item.get("stagnant_clade")),
                          dgm[0] if dgm else None)
        top_pair = pairs[0] if pairs else None
        seeded_b = (seeded_bases or {}).get(names[1])
        brief_ref = (
            "（互补版本相对在任的完整代码 Diff 与误差相关性/50-50 融合收益已生成于"
            " `evidence/crossover_brief.md`，可直接对照合并）"
            if has_crossover_brief
            else ""
        )
        lines += ["", "### 本代多候选正交分工建议（Operator Schedule）", ""]

        if generation == 1 and is_seed_start:
            lines.append(
                f"- **候选 `{names[0]}`（范式 A：可解释正则化线性 / 状态空间基线）**："
                "从 `seed` 出发构建简洁高速的直接多步（direct multi-horizon）线性/样条/ARX 或状态空间残差模型"
                "（如 `Ridge` / `HuberRegressor` + `SplineTransformer` / 跨目标因果滞后 + O(1) 尾部推理），"
                "建立稳健、低方差的第一条进化谱系。"
            )
            if mode_b_enabled and len(names) == 2:
                lines.append(
                    f"- **候选 `{names[1]}`（范式 B：Mode B 预测模型工具 / 领域模型探索槽）**："
                    f"刻意与候选 `{names[0]}` 形成强异构盆地（`err_corr < 0.95`）：{mode_b_slot_desc}"
                )
            else:
                lines.append(
                    f"- **候选 `{names[1]}`（范式 B：异构非线性树 / 神经网络 / 状态门控路线）**："
                    "刻意与候选 `a` 采用**不同模型族与误差结构**（如 `ExtraTreesRegressor` / "
                    "`HistGradientBoostingRegressor` / `MLPRegressor` / 分相位状态门控非参数残差），"
                    "确保第 1 代即产出 `err_corr < 0.95` 的两条独立盆地供后续岛屿交叉。"
                )
        else:
            lines.append(
                f"- **候选 `{names[0]}`（定向开发 / Exploit）**：基于当前起点，先对 `evidence/triage.md` "
                "与 `evidence/data_atlas.md` 暴露的跨任务共性瓶颈做**根因归因**（禁止针对单任务/单列/固定时距打补丁），"
                "抽取可跨未见任务泛化的通用机制或封装为 Mode A 代码能力模块（`modules/`），"
                "严格保留在任版本已验证有效的核心机制。"
            )
            if names[1] in clean_slate:
                sat_txt = "、".join(f"`{f}`" for f in sat_fams) or "在任同类模型族"
                lines.append(
                    f"- **候选 `{names[1]}`（Clean-Slate 岛屿重置 / 强制范式跃迁）**："
                    "近期或全部已比较候选均坍缩至高误差相关盆地（`err_corr > 0.985`），"
                    f"宿主已将 `candidates/{names[1]}/template/` 重置为最小 `seed` 模板"
                    "（并保留改进后的 `instructions.md`、`ecotk/backtest.py` 与规则层）。"
                    f"**饱和模型族禁令**：禁止仅复现或微调 {sat_txt}；请从零构建全新异构模型族或特征范式，"
                    '并通过 `screen_templates(scope="fast")` 检验其与在任模板的误差相关性'
                    "（参考指标 `err_corr < 0.992`，非阻塞软提醒）及严格样本外因果凸融合增益 `blend_uq_gain`。"
                )
            elif seeded_b:
                island_tag = ""
                if islands:
                    i1_items = [
                        m
                        for m in (
                            (islands.get("island_1") or {}).get("leader"),
                            *((islands.get("island_1") or {}).get("members") or ()),
                        )
                        if isinstance(m, Mapping)
                    ]
                    i2_items = [
                        m
                        for m in (
                            (islands.get("island_2") or {}).get("leader"),
                            *((islands.get("island_2") or {}).get("members") or ()),
                        )
                        if isinstance(m, Mapping)
                    ]
                    i1 = next((m for m in i1_items if m.get("label") == seeded_b), None)
                    i2 = next((m for m in i2_items if m.get("label") == seeded_b), None)
                    if i1:
                        island_tag = f"（来自 Island 1 异构正交岛：{i1.get('reason', '')}）"
                    elif i2:
                        island_tag = f"（来自 Island 2 专长岛：{i2.get('niche', '')}）"
                prefix = f"宿主已将 `candidates/{names[1]}/` 直接初始化为踏脚石 `{seeded_b}`{island_tag} 的基础版本："
                if top_pair:
                    explore_hint = (
                        f"{prefix}请在此基础上吸收帕累托互补搭档 `{top_pair['a']}`（强于 {top_pair['a_strength']}）× "
                        f"`{top_pair['b']}`（强于 {top_pair['b_strength']}）的正交结构{brief_ref}，"
                        "切勿原样未改直接提交。"
                    )
                else:
                    explore_hint = (
                        f"{prefix}请在其正增益机制之上叠加新的正交因果特征（如跨目标耦合/状态门控/周期相位）或异构模型族{brief_ref}，"
                        "切勿原样未改直接提交。"
                    )
                lines.append(f"- **候选 `{names[1]}`（结构探索 / Explore or Crossover）**：{explore_hint}")
            elif top_pair:
                explore_hint = (
                    f"优先尝试帕累托交叉重组 `{top_pair['a']}`（强于 {top_pair['a_strength']}）× "
                    f"`{top_pair['b']}`（强于 {top_pair['b_strength']}），抽取两者互补结构合并{brief_ref}。"
                )
                lines.append(f"- **候选 `{names[1]}`（结构探索 / Explore or Crossover）**：{explore_hint}")
            elif unexplored:
                explore_hint = (
                    f"优先从高权未充分探索的踏脚石 `{unexplored['label']}`（Δ {unexplored['delta']:+.4f}，"
                    f"衍生 {unexplored['children']} 次）出发（`reset_candidate`），"
                    f"尝试不同模型族、分时距架构或特征范式{brief_ref}。"
                )
                lines.append(f"- **候选 `{names[1]}`（结构探索 / Explore or Crossover）**：{explore_hint}")
            else:
                explore_hint = (
                    "尝试与第一个候选明显不同的结构性方案（不同模型族、跨目标耦合建模或新特征来源），"
                    "避免只改同类超参。"
                )
                lines.append(f"- **候选 `{names[1]}`（结构探索 / Explore or Crossover）**：{explore_hint}")
            if need_modular_slot:
                lines.append(
                    f"- **候选 `{names[1]}` 专项任务书（`modular_capability` · Mode A 模块化与建模协同）**："
                    f"{modular_charter_body}"
                )

        for extra_idx, extra in enumerate(names[2:]):
            if fast_track_active:
                lines.append(
                    f"- **候选 `{extra}`（纯模板与 `scope=\"predictor\"` 模块正交探索 / Template-Only Explore）**："
                    "当前代已满足快速通道条件，请优先仅修改 `template/` 与 `scope=\"predictor\"` `modules/<id>/`"
                    "（或仅配套 ≤ 40 行 `memory/lessons.md` / ≤ 15 行 `instructions.md` "
                    "的轻量经验更新以保留快速通道；若需实质改动工作流/技能/钩子层，宿主将自动转入配对内循环评测），"
                    "探索与前序候选不同模型族、外生驱动选择或分时距集成结构。"
                )
            elif generation == 1 and is_seed_start:
                if mode_b_enabled and extra_idx == 0:
                    mode_b_slot_verb = (
                        "验证开源预训练模型与/或独立领域模型制品"
                        if eff_mode_b_pretrained
                        else "验证内置 GPU 训练器、自定义架构或独立领域模型制品"
                    )
                    lines.append(
                        f"- **候选 `{extra}`（范式 C：Mode B 预测模型工具 / 领域模型探索槽）**："
                        f"本代开启了 Mode B，请务必预留本槽位专项{mode_b_slot_verb}，"
                        f"切勿将全部 3 个 Gen-1 槽位锁死在纯 sklearn 上：{mode_b_slot_desc}"
                    )
                else:
                    lines.append(
                        f"- **候选 `{extra}`（范式 C：异构混合集成与外生驱动 / Hybrid & Exogenous）**："
                        "在 `seed` 朴素起点上**切勿保留 0 分模板只做文档护栏**；请直接构建强模板"
                        "（如正则化岭回归 + 梯度提升树混合、多周期同相位廓线锚 + 外生特征选择 + 周期在线重拟合），"
                        "与前序候选形成多路强基座竞争。"
                    )
            elif extra_idx == 0:
                lines.append(
                    f"- **候选 `{extra}`（精简消融或护栏加固 / Ablation & Guardrail）**：仅当 `evidence/triage.md` "
                    "或 `evidence/modules.md` 存在明显漏提交、过拟合缺口或零激活技能/模块冗余时，"
                    "封装可复用 `modules/` 审计/诊断规则或退役无效组件；否则同样用于正交模板模型探索。"
                )
            else:
                lines.append(
                    f"- **候选 `{extra}`（补充正交模型探索 / Orthogonal Model Explore）**：探索与前序候选不同模型族"
                    "、跨目标耦合或外生驱动架构，避免把多个槽位浪费在无模板改动的文案微调上。"
                )
    elif need_modular_slot and not (generation == 1 and is_seed_start):
        lines += [
            "",
            "### 本代单槽模块化与建模协同任务书（`modular_capability`）",
            "",
            f"- **候选 `{names[0]}`（`modular_capability` · Mode A 模块化与建模协同）**：{modular_charter_body}",
        ]

    # AST Model-Family Inventory + Saturated-Family Blacklist + Unused Installed ML Libraries
    inc_fams = sorted({str(f) for f in incumbent_families if f})
    all_used = sorted({str(f) for f in used_families if f} | set(inc_fams))
    untouched_gpu = [str(f).strip() for f in (untouched_gpu_families or ()) if str(f).strip()]
    unused_acq = [str(r).strip() for r in (unused_acquired or ()) if str(r).strip()]
    mode_b_unexplored = mode_b_enabled and not (set(all_used) & _MODE_B_RUNTIME_FAMILIES)
    need_standalone_ablation = (
        eff_mode_b_training
        and model_artifact_count == 0
        and (generation >= 2 or stagnant_rounds >= 1)
    )
    need_stagnation_gpu_nudge = bool(
        eff_mode_b_training
        and stagnant_rounds >= 1
        and (untouched_gpu or unused_acq)
    )
    need_unused_acquired_reminder = bool(
        eff_mode_b_training
        and unused_acq
        and not need_stagnation_gpu_nudge
    )
    need_incumbent_mode_b_reminder = bool(
        eff_mode_b_training
        and generation >= 3
        and not (set(inc_fams) & _MODE_B_RUNTIME_FAMILIES)
    )
    if (
        inc_fams
        or sat_fams
        or unused_ml_hints
        or mode_b_unexplored
        or need_standalone_ablation
        or need_stagnation_gpu_nudge
        or need_unused_acquired_reminder
        or need_incumbent_mode_b_reminder
    ):
        lines += ["", "### 模型族盘点与异构探索提示（AST 自动识别）", ""]
        lines.append(
            f"- **在任模板模型族**：`{format_families(inc_fams)}`；"
            f"**本次运行已试模型族**：`{format_families(all_used)}`。"
        )
        if mode_b_unexplored and not (generation == 1 and is_seed_start and len(names) >= 2):
            target_slot = names[-1] if len(names) >= 2 else names[0]
            lines.append(
                f"- **Mode B 尚未激活提醒**：本运行已开启 Mode B 模型工具，但截至目前尚未出现任何使用 "
                f"`ecogym_models` 的候选模板；建议至少在候选 `{target_slot}` 上验证 Mode B 路线：{mode_b_slot_desc}"
            )
        if need_incumbent_mode_b_reminder:
            inc_mb_slot = names[-1] if len(names) >= 2 else names[0]
            lines.append(
                f"- **在任版本尚未集成 Mode B 模型/制品提醒（第 {generation} 代）**："
                "当前在任模板本身仍未使用任何 Mode B 模型或独立训练制品（0 个 Mode B 模型族）；"
                f"建议在探索槽位 `{inc_mb_slot}` 针对 `evidence/triage.md` 排名前列的瓶颈任务开展定向 Mode B "
                "消融（如 `train_standalone_model` / `fit_sequence` / `fit_tabular` / `fit_custom_model`），"
                "并用 `screen_templates` 与当前在任模板严格成对对比，仅在取得真实净增益时保留。"
            )
        if need_standalone_ablation:
            ablation_slot = names[-1] if len(names) >= 2 else names[0]
            lines.append(
                f"- **第 {generation} 代独立制品轻量消融建议（`artifacts == 0`）**："
                "截至目前本运行尚未产生任何独立训练模型制品，建议在候选 "
                f"`{ablation_slot}`（1 个探索槽位）执行 **1 次快速跨任务独立制品消融**：先通过 `list_model_tools()` "
                "查看各内置训练器的 `speed_tier`，优先选用轻量高速训练器（`dlinear_revin` / `lightgbm` / `tabm`，"
                "`eval_scope='fast'`，约 20–120s）调用 `train_standalone_model`，让真实样本外实证写入 "
                "`evidence/model_artifacts.md`；随后在 `variants/` 中用 `screen_templates` 与无制品基线成对消融，"
                "有稳定净增益则保留，无增益则果断移除。"
            )
        if need_unused_acquired_reminder:
            acq_slot = names[-1] if len(names) >= 2 else names[0]
            acq_desc = "、".join(f"`{r}`" for r in unused_acq)
            lines.append(
                f"- **已获取但尚未使用的外部资源提醒（{len(unused_acq)} 项）**：{acq_desc} 已安装/下载，"
                f"但尚未在任何活跃候选模板中消融验证；请在探索槽位 `{acq_slot}` 中用 `screen_templates` "
                "与无该资源基线做严格成对消融（有净增益则保留、无增益则放弃），或停止继续获取更多未使用的外部包与权重。"
            )
        if need_stagnation_gpu_nudge:
            nudge_slot = names[-1] if len(names) >= 2 else names[0]
            nudge_bits: list[str] = []
            if untouched_gpu:
                gpu_desc = "、".join(
                    f"`{f}`（{_FAMILY_LABELS[f]}）" if f in _FAMILY_LABELS else f"`{f}`"
                    for f in untouched_gpu
                )
                nudge_bits.append(f"尚未尝试的就绪 GPU 模型族：{gpu_desc}")
            if unused_acq:
                acq_desc = "、".join(f"`{r}`" for r in unused_acq)
                nudge_bits.append(f"已获取但尚未使用的资源：{acq_desc}")
            lines.append(
                f"- **停滞破局 GPU / 已获取资源探索建议（连续停滞 {stagnant_rounds} 代）**："
                + "；".join(nudge_bits)
                + f"。建议优先在探索槽位 `{nudge_slot}` 中落地验证上述正交路线"
                "（`train_standalone_model` / `fit_sequence` / `fit_tabular` / `fit_custom_model`），"
                "并用 `screen_templates` 与无制品基线成对消融（无增益则放弃，勿继续获取更多未使用外部资源），"
                "避免继续在已饱和 CPU 模型族上原地微调。"
            )
        if sat_fams:
            sat_desc = "、".join(f"`{f}`（{_FAMILY_LABELS.get(f, f)}）" for f in sat_fams)
            slot_hint = f"探索槽位（`{names[1]}`）" if len(names) >= 2 else f"当前槽位（`{names[0]}`）"
            lines.append(
                f"- **饱和模型族黑名单**：{sat_desc} 已在多轮未通过采纳门槛；{slot_hint}"
                "请优先跳出上述模型族，或将新异构学习器作为独立残差成员与在任模型做因果 OOF 凸融合。"
            )
        if unused_ml_hints:
            mode_b_hints = [h for h in unused_ml_hints if "Mode B" in h]
            mode_a_hints = [h for h in unused_ml_hints if "Mode B" not in h]
            if mode_b_hints:
                lines.append(
                    "- **尚未尝试的 Mode B 模型工具 / 独立制品族（全量保留，不截断）**："
                    + "；".join(mode_b_hints)
                    + "。"
                )
            if mode_a_hints:
                lines.append(
                    "- **当前沙箱已安装但尚未尝试的异构 ML 族**："
                    + "；".join(mode_a_hints[:5])
                    + "。"
                )

    if structural_directives:
        lines += ["", "### 结构化算子指令（匹配模板体检与 `data_atlas.md`）", ""]
        for item in structural_directives:
            lines.append(f"- {item}")

    return ("\n".join(lines) + "\n") if lines else ""


def render_version_task_matrix(
    points: Sequence[ArchivePoint],
    *,
    incumbent_digest: str = "",
    incumbent_abs: Mapping[str, Any] | None = None,
    digests: Mapping[str, str] | None = None,
    by_label: Mapping[str, Mapping[str, Any]] | None = None,
    max_rows: int = MAX_VERSION_TASK_ROWS,
) -> str:
    """Render compact, bounded, deterministic Episode AND Template-Direct ``Version x Task`` hidden score
    leaderboards for ``archive/README.md``.

    - Disqualifies candidates with severe per-task template crashes (``tpl_task_delta < -0.03``) from
      being crowned as ``★`` record-holders.
    - Renders an all-generation Template-Direct ``Version x Task`` table alongside the Episode table
      whenever template-direct hidden scores are available, explicitly surfacing scissors divergences
      where episode rewrites masked a severe template crash.
    """

    inc_tasks: dict[str, float] = {
        str(k): v
        for k, raw in ((incumbent_abs or {}).get("tasks") or {}).items()
        if (v := finite_float(raw)) is not None
    }
    inc_tpl_tasks: dict[str, float] = {
        str(k): v
        for k, raw in ((incumbent_abs or {}).get("template_tasks") or {}).items()
        if (v := finite_float(raw)) is not None
    }
    if not inc_tasks and by_label:
        # Fallback when incumbent_abs was not supplied: infer incumbent per-task scores from same-parent decisions
        for pt in sorted(points, key=lambda p: (p.generation, p.label), reverse=True):
            if incumbent_digest and pt.parent and pt.parent != incumbent_digest:
                continue
            cand = by_label.get(pt.label) or {}
            dec = cand.get("decision") if isinstance(cand.get("decision"), Mapping) else {}
            for item in (dec.get("tasks") or ()):
                if isinstance(item, Mapping) and item.get("task"):
                    tid = str(item["task"])
                    if tid not in inc_tasks and (iv := finite_float(item.get("incumbent"))) is not None:
                        inc_tasks[tid] = iv
            if inc_tasks:
                break

    prior_tpl_by_gen = _prior_best_tpl_by_gen(points, inc_tpl_tasks=inc_tpl_tasks)

    cand_by_digest: dict[str, dict[str, Any]] = {}
    tpl_cand_by_digest: dict[str, dict[str, Any]] = {}
    for pt in points:
        if incumbent_digest and pt.digest == incumbent_digest:
            continue
        same_inc_parent = not incumbent_digest or not pt.parent or pt.parent == incumbent_digest
        cr = _point_template_crashes(
            pt,
            inc_tpl_tasks=inc_tpl_tasks if same_inc_parent else None,
            prior_best_tpl=prior_tpl_by_gen.get(int(pt.generation or 0)),
            incumbent_digest=incumbent_digest,
        )
        key = pt.digest or f"label:{pt.label}"
        if pt.abs_tasks:
            prev = cand_by_digest.get(key)
            if prev is None or (pt.generation, pt.label) < (prev["generation"], prev["label"]):
                cand_by_digest[key] = {
                    "label": pt.label,
                    "digest": pt.digest,
                    "generation": pt.generation,
                    "is_incumbent": False,
                    "tasks": dict(pt.abs_tasks),
                    "tpl_crashes": dict(cr),
                }
            else:
                prev["tasks"].update(pt.abs_tasks)
                prev["tpl_crashes"].update(cr)
        if pt.tpl_tasks:
            prev_t = tpl_cand_by_digest.get(key)
            if prev_t is None or (pt.generation, pt.label) < (prev_t["generation"], prev_t["label"]):
                tpl_cand_by_digest[key] = {
                    "label": pt.label,
                    "digest": pt.digest,
                    "generation": pt.generation,
                    "is_incumbent": False,
                    "tasks": dict(pt.tpl_tasks),
                    "ep_tasks": dict(pt.abs_tasks),
                    "tpl_crashes": dict(cr),
                }
            else:
                prev_t["tasks"].update(pt.tpl_tasks)
                prev_t["ep_tasks"].update(pt.abs_tasks)
                prev_t["tpl_crashes"].update(cr)

    inc_label = ""
    if incumbent_digest and digests:
        inc_label = next((lbl for lbl, dig in digests.items() if dig == incumbent_digest), "")
    if not inc_label:
        inc_label = incumbent_digest[:12] if incumbent_digest else "incumbent"

    def _select_bounded_rows(
        rows: list[dict[str, Any]],
        all_t: list[str],
        recs: Mapping[str, Mapping[str, Any]],
    ) -> tuple[list[dict[str, Any]], int]:
        def _mean_v(r: Mapping[str, Any]) -> float:
            vals = [r["tasks"][t] for t in all_t if t in r["tasks"]]
            return float(sum(vals) / len(vals)) if vals else -1e9

        rec_digs = {str(info["digest"]) for info in recs.values() if info.get("digest")}
        rec_lbls = {str(info["label"]) for info in recs.values() if info.get("label")}
        selected = list(rows)
        omitted = 0
        if len(rows) > max_rows:
            must_keep = [
                r for r in rows
                if (r.get("digest") and r["digest"] in rec_digs) or r["label"] in rec_lbls
            ]
            keep_ids = {id(r) for r in must_keep}
            remaining = [r for r in rows if id(r) not in keep_ids]
            by_mean = sorted(remaining, key=lambda r: (-_mean_v(r), -r["generation"], r["label"]))
            for r in by_mean[:3]:
                if len(must_keep) >= max_rows:
                    break
                must_keep.append(r)
                keep_ids.add(id(r))
            by_recent = sorted(
                (r for r in remaining if id(r) not in keep_ids),
                key=lambda r: (-r["generation"], r["label"]),
            )
            for r in by_recent:
                if len(must_keep) >= max_rows:
                    break
                must_keep.append(r)
                keep_ids.add(id(r))
            selected = must_keep
            omitted = len(rows) - len(selected)
        selected.sort(key=lambda r: (r["generation"], r["label"]))
        return selected, omitted

    def _compute_records(all_r: list[dict[str, Any]], all_t: list[str]) -> dict[str, dict[str, Any]]:
        recs: dict[str, dict[str, Any]] = {}
        for tid in all_t:
            contenders = [r for r in all_r if tid in r["tasks"]]
            if not contenders:
                continue
            healthy = [r for r in contenders if r["is_incumbent"] or not r.get("tpl_crashes")]
            pool_c = healthy or contenders
            best = max(
                pool_c,
                key=lambda r: (
                    round(r["tasks"][tid], 6),
                    not r["is_incumbent"],
                    float(sum(r["tasks"].values()) / len(r["tasks"])) if r["tasks"] else -1e9,
                    -r["generation"],
                ),
            )
            recs[tid] = {
                "label": best["label"],
                "digest": best["digest"],
                "score": best["tasks"][tid],
            }
        return recs

    sections: list[str] = []

    # 1) Episode Version x Task Leaderboard
    cand_rows = list(cand_by_digest.values())
    if cand_rows and (inc_tasks or len(cand_rows) >= 2):
        inc_row: dict[str, Any] | None = (
            {
                "label": inc_label,
                "digest": incumbent_digest,
                "generation": 0,
                "is_incumbent": True,
                "tasks": inc_tasks,
                "tpl_crashes": {},
            }
            if inc_tasks
            else None
        )
        all_rows = ([inc_row] if inc_row is not None else []) + cand_rows
        all_tasks = sorted({tid for row in all_rows for tid in row["tasks"]})
        if all_tasks:
            task_records = _compute_records(all_rows, all_tasks)
            selected, omitted = _select_bounded_rows(cand_rows, all_tasks, task_records)
            display_rows = ([inc_row] if inc_row is not None else []) + selected

            lines = [
                "",
                "## 版本 × 任务隐藏期绝对成绩榜（★ = 该任务历史最高纪录）",
                "",
                "| 版本 | " + " | ".join(f"`{tid}`" for tid in all_tasks) + " | 平均 |",
                "|---|" + "---:|" * (len(all_tasks) + 1),
            ]
            any_disq = False
            for row in display_rows:
                is_crashed = bool(row.get("tpl_crashes")) and not row["is_incumbent"]
                if is_crashed:
                    any_disq = True
                lbl_txt = (
                    f"在任 (`{row['label']}`)"
                    if row["is_incumbent"]
                    else (f"`{row['label']}` ⚠" if is_crashed else f"`{row['label']}`")
                )
                cells_txt: list[str] = []
                present: list[float] = []
                for tid in all_tasks:
                    val = row["tasks"].get(tid)
                    if val is None:
                        cells_txt.append("–")
                        continue
                    present.append(val)
                    rec_info = task_records.get(tid) or {}
                    best_sc = rec_info.get("score")
                    is_best = (
                        not is_crashed
                        and best_sc is not None
                        and abs(val - best_sc) <= 1e-6
                        and (not rec_info.get("label") or rec_info["label"] == row["label"])
                    )
                    cells_txt.append(f"**{val:+.4f} ★**" if is_best else f"{val:+.4f}")
                mean_str = f"{(sum(present) / len(present)):+.4f}" if present else "–"
                lines.append(f"| {lbl_txt} | " + " | ".join(cells_txt) + f" | {mean_str} |")

            rec_bits = [
                f"`{tid}` → `{task_records[tid]['label']}` ({task_records[tid]['score']:+.4f})"
                for tid in all_tasks
                if tid in task_records
            ]
            if rec_bits:
                lines.append("")
                lines.append("- **各任务历史纪录（Record-Holders）**：" + "；".join(rec_bits))
            if any_disq:
                lines.append(
                    "- 注：标 `⚠` 版本存在单任务模板直评崩塌（`tpl_task_delta < -0.03`），"
                    "已取消 `★` 纪录资格与交叉父本资格。"
                )
            if omitted > 0:
                lines.append(
                    "- 注：已保留在任、全部任务纪录保持者、总分前列与近期版本"
                    f"（展示 {len(selected)}/{len(cand_rows)} 个候选）。"
                )
            sections.append("\n".join(lines) + "\n")

    # 2) All-Generation Template-Direct Version x Task Hidden Leaderboard
    tpl_cand_rows = list(tpl_cand_by_digest.values())
    if tpl_cand_rows and (inc_tpl_tasks or len(tpl_cand_rows) >= 2):
        tpl_inc_row: dict[str, Any] | None = (
            {
                "label": inc_label,
                "digest": incumbent_digest,
                "generation": 0,
                "is_incumbent": True,
                "tasks": inc_tpl_tasks,
                "ep_tasks": inc_tasks,
                "tpl_crashes": {},
            }
            if inc_tpl_tasks
            else None
        )
        all_tpl_rows = ([tpl_inc_row] if tpl_inc_row is not None else []) + tpl_cand_rows
        all_tpl_tasks = sorted({tid for row in all_tpl_rows for tid in row["tasks"]})
        if all_tpl_tasks:
            tpl_records = _compute_records(all_tpl_rows, all_tpl_tasks)
            sel_tpl, omitted_tpl = _select_bounded_rows(tpl_cand_rows, all_tpl_tasks, tpl_records)
            disp_tpl = ([tpl_inc_row] if tpl_inc_row is not None else []) + sel_tpl

            t_lines = [
                "",
                "## 版本 × 任务模板直评隐藏期绝对成绩榜（Template-Direct，★ = 无崩塌历史最高纪录）",
                "",
                "| 版本 | " + " | ".join(f"`{tid}`" for tid in all_tpl_tasks) + " | 模板均分 | EP−TPL |",
                "|---|" + "---:|" * (len(all_tpl_tasks) + 2),
            ]
            masked_crashes: list[str] = []
            for row in disp_tpl:
                row_crashes: Mapping[str, float] = row.get("tpl_crashes") or {}
                is_crashed = bool(row_crashes) and not row["is_incumbent"]
                lbl_txt = (
                    f"在任 (`{row['label']}`)"
                    if row["is_incumbent"]
                    else (f"`{row['label']}` ⚠" if is_crashed else f"`{row['label']}`")
                )
                cells_txt = []
                tpl_vals: list[float] = []
                ep_diffs: list[float] = []
                ep_map: Mapping[str, float] = row.get("ep_tasks") or {}
                for tid in all_tpl_tasks:
                    val = row["tasks"].get(tid)
                    if val is None:
                        cells_txt.append("–")
                        continue
                    tpl_vals.append(val)
                    ep_v = ep_map.get(tid)
                    if ep_v is not None:
                        ep_diffs.append(ep_v - val)
                        if tid in row_crashes and (ep_v - val) >= 0.03:
                            masked_crashes.append(
                                f"`{row['label']}` @ `{tid}`：TPL {val:+.4f}（Δ {row_crashes[tid]:+.4f}）"
                                f" vs EP {ep_v:+.4f}（EP−TPL {ep_v - val:+.4f}，回合重写掩盖模板崩塌）"
                            )
                    rec_info = tpl_records.get(tid) or {}
                    best_sc = rec_info.get("score")
                    if tid in row_crashes and not row["is_incumbent"]:
                        cells_txt.append(f"{val:+.4f} ⚠")
                    elif (
                        not is_crashed
                        and best_sc is not None
                        and abs(val - best_sc) <= 1e-6
                        and (not rec_info.get("label") or rec_info["label"] == row["label"])
                    ):
                        cells_txt.append(f"**{val:+.4f} ★**")
                    else:
                        cells_txt.append(f"{val:+.4f}")
                t_mean = f"{(sum(tpl_vals) / len(tpl_vals)):+.4f}" if tpl_vals else "–"
                eot_str = f"{(sum(ep_diffs) / len(ep_diffs)):+.4f}" if ep_diffs else "–"
                t_lines.append(f"| {lbl_txt} | " + " | ".join(cells_txt) + f" | {t_mean} | {eot_str} |")

            t_rec_bits = [
                f"`{tid}` → `{tpl_records[tid]['label']}` ({tpl_records[tid]['score']:+.4f})"
                for tid in all_tpl_tasks
                if tid in tpl_records
            ]
            if t_rec_bits:
                t_lines.append("")
                t_lines.append(
                    "- **模板直评各任务历史纪录（Template Record-Holders，已剔除含单任务崩塌 <-0.03 版本）**："
                    + "；".join(t_rec_bits)
                )
            if masked_crashes:
                t_lines.append(
                    "- **⚠ 剪刀差警告（回合重写掩盖模板崩塌）**：" + "；".join(masked_crashes[:6])
                )
            if omitted_tpl > 0:
                t_lines.append(
                    "- 注：模板直评榜已保留在任、全部无崩塌纪录保持者、总分前列与近期版本"
                    f"（展示 {len(sel_tpl)}/{len(tpl_cand_rows)} 个候选）。"
                )
            sections.append("\n".join(t_lines) + "\n")

    return "".join(sections)


def render_pareto_section(
    by_label: Mapping[str, dict[str, Any]],
    digests: Mapping[str, str],
    *,
    children_counts: Mapping[str, int] | None = None,
    parent: str | None = None,
    cross_generation: bool = False,
    incumbent_abs: Mapping[str, Any] | None = None,
    abs_by_digest: Mapping[str, Mapping[str, Any]] | None = None,
    families_by_digest: Mapping[str, frozenset[str]] | None = None,
    err_corr_by_digest: Mapping[str, float] | None = None,
    pred_rms_dist_by_digest: Mapping[str, float] | None = None,
    task_groups: Mapping[str, str] | None = None,
    clade_stats: Mapping[str, Mapping[str, Any]] | None = None,
    islands: Mapping[str, Any] | None = None,
    ancestor_digests: Collection[str] | None = None,
    tried_pairs: Collection[tuple[str, str]] | None = None,
) -> str:
    """Markdown section for Version x Task leaderboard, multi-objective Pareto frontier, 3-niche islands,
    stepping stones, and crossover pairs."""

    points = extract_points(
        by_label,
        digests,
        parent=parent,
        cross_generation=cross_generation,
        incumbent_abs=incumbent_abs,
        abs_by_digest=abs_by_digest,
        families_by_digest=families_by_digest,
        err_corr_by_digest=err_corr_by_digest,
        pred_rms_dist_by_digest=pred_rms_dist_by_digest,
        task_groups=task_groups,
    )
    matrix_md = render_version_task_matrix(
        points,
        incumbent_digest=parent or "",
        incumbent_abs=incumbent_abs,
        digests=digests,
        by_label=by_label,
    )
    if len(points) < 2:
        return matrix_md
    eff_ancestors: set[str] = {str(a).strip() for a in (ancestor_digests or ()) if a and str(a).strip()}
    if ancestor_digests is None and parent:
        parent_by_dig: dict[str, str] = {}
        for lbl, dig in digests.items():
            cand = by_label.get(lbl)
            if isinstance(cand, Mapping):
                p_dig = str(cand.get("parent") or "").strip()
                if dig and p_dig and p_dig != dig:
                    parent_by_dig.setdefault(dig, p_dig)
                if p_dig and p_dig != parent:
                    eff_ancestors.add(p_dig)
        cur_anc = parent_by_dig.get(parent, "")
        seen_anc: set[str] = {parent}
        while cur_anc and cur_anc not in seen_anc:
            seen_anc.add(cur_anc)
            eff_ancestors.add(cur_anc)
            cur_anc = parent_by_dig.get(cur_anc, "")
    front = pareto_front(points)
    leaders = niche_leaders(points)
    pairs = crossover_pairs(
        points,
        incumbent_abs=incumbent_abs,
        incumbent_digest=parent or None,
        ancestor_digests=eff_ancestors or None,
        tried_pairs=tried_pairs,
    )
    dgm = dgm_parent_weights(points, children_counts, clade_stats=clade_stats)
    lines = ["", "## 多目标帕累托前沿与三岛屿生态位（MAP-Elites / DGM-CMP / Crossover）", ""]
    front_bits = []
    for pt in front[:8]:
        extra_bits = []
        if pt.abs_score is not None:
            extra_bits.append(f"绝对均分 {pt.abs_score:+.4f}")
        if pt.err_corr is not None:
            extra_bits.append(f"err_corr={pt.err_corr:.3f}")
        if pt.pred_rms_dist is not None:
            extra_bits.append(f"rms_dist={pt.pred_rms_dist:.3f}")
        if pt.families:
            extra_bits.append(format_families(pt.families))
        tail = f"，{'，'.join(extra_bits)}" if extra_bits else ""
        front_bits.append(f"`{pt.label}`（Δ {_effective_delta(pt):+.4f}，胜率 {pt.win_share:.0%}{tail}）")
    lines.append(f"- **非支配帕累托前沿**：{'、'.join(front_bits)}")
    if dgm:
        dgm_text = "、".join(
            f"`{item['label']}`（权重 {item['share']:.0%}，Δ {item['delta']:+.4f}，衍生 {item['children']} 次"
            + ("，停滞支系已衰减" if item.get("stagnant_clade") else "")
            + "）"
            for item in dgm[:5]
        )
        lines.append(f"- **DGM 踏脚石父本推荐（`quality / (1 + children)` 衰减探索权）**：{dgm_text}")
    if islands:
        i0 = (islands.get("island_0") or {}).get("leader")
        i1 = (islands.get("island_1") or {}).get("leader")
        i2 = (islands.get("island_2") or {}).get("leader")
        i1_floor = finite_float((islands.get("island_1") or {}).get("drop_floor"))
        i1_floor_val = i1_floor if i1_floor is not None else HETERO_DROP_FLOOR
        if any((i0, i1, i2)):
            lines.append("- **运行内三岛屿领跑者（Stateless 3-Niche Islands）**：")
            if i0:
                lines.append(
                    f"  - Island 0（主干踏脚石）：`{i0['label']}`（Δ {i0['delta']:+.4f}，衍生 {i0['children']} 次）"
                )
            if i1:
                lines.append(
                    f"  - Island 1（异构正交范式，容忍 Δ≥{i1_floor_val:+.4f}）："
                    f"`{i1['label']}`（Δ {i1['delta']:+.4f}，{i1['reason']}）"
                )
            if i2:
                lines.append(
                    f"  - Island 2（最弱时距/分组专长）：`{i2['label']}`（Δ {i2['delta']:+.4f}，{i2['niche']}）"
                )
    leader_bits = []
    for niche, pt in leaders.items():
        if niche == "overall":
            leader_bits.append(f"综合最优 `{pt.label}`（{_effective_delta(pt):+.4f}）")
        elif niche.startswith("h="):
            h_raw = niche[2:]
            h_key = _parse_horizon_key(h_raw)
            h_val = pt.horizons.get(h_key) if h_key is not None else None
            if h_val is None:
                h_val = pt.horizons.get(h_raw)
            if h_val is not None:
                leader_bits.append(f"{niche} 最优 `{pt.label}`（{h_val:+.4f}）")
        elif niche.startswith("group:"):
            g = niche[6:]
            leader_bits.append(f"组 `{g}` 最优 `{pt.label}`（{pt.groups[g]:+.4f}）")
    if leader_bits:
        lines.append("- **分维度专长领跑者**：" + "；".join(leader_bits))
    if pairs:
        lines.append("- **推荐交叉重组父本对（Crossover）**（在不同时距或任务组上互补，可抽取各自有效结构合并）：")
        for pair in pairs:
            tag = " [跨代]" if pair.get("cross_generation") else ""
            lines.append(
                f"  - `{pair['a']}`（强于 {pair['a_strength']}） × `{pair['b']}`（强于 {pair['b_strength']}）{tag}"
            )
    return matrix_md + "\n".join(lines) + "\n"


__all__ = [
    "BEHAVIORAL_BASIN_MAX_TASK_DIFF",
    "BEHAVIORAL_BASIN_REGRESS_FLOOR",
    "BEHAVIOR_DIST_MIN",
    "CLADE_EVICT_CHILDREN",
    "CLADE_STAGNANT_CHILDREN",
    "CLADE_STAGNANT_MIN_GAIN",
    "HETERO_DROP_FLOOR",
    "HETERO_DROP_RATIO",
    "MAX_VERSION_TASK_ROWS",
    "SPECIALIST_DROP_FLOOR",
    "SPECIALIST_DROP_RATIO",
    "TEMPLATE_TASK_CRASH_THRESHOLD",
    "ArchivePoint",
    "behavior_distance",
    "build_island_table",
    "build_structural_directives",
    "clade_progress",
    "collect_live_ast_modules",
    "crossover_pairs",
    "detect_template_task_crashes",
    "dgm_parent_weights",
    "extract_absolute_scores",
    "extract_model_families",
    "extract_points",
    "extract_template_direct_scores",
    "filter_families_by_runtime_telemetry",
    "format_families",
    "installed_ml_packages",
    "niche_leaders",
    "operator_schedule_section",
    "pareto_front",
    "prediction_rms_distance",
    "relative_drop_floor",
    "render_pareto_section",
    "render_version_task_matrix",
    "select_stepping_stone_parent",
    "unused_ml_families",
]
