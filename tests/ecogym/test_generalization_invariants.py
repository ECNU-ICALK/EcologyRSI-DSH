"""Generalization Invariants CI Gate (P2-6).

Enforces the five domain- and scale-generalization invariants using fast synthetic
in-memory datasets (zero external files; runs cleanly with or without optional torch/pandas):

1. Strict Affine & Zero-Crossing Invariance (`y' = 1000*y + 5000`, `1e-4*y`, zero-crossing,
   no `y <= 0 => clamp 0` hacks, and no non-affine `RevIN + 0.05` floor).
2. Arbitrary Time-Step End-to-End (`"5min"`, `"15min"`, `"6h"`, `"1W"` across step parsing,
   `TableSpec`/`DatasetSpec`, `Frame`, `Bench`, `timestamps`, `boundaries`, `probes`, and `atlas`).
3. Score Scale & SNR Independence (low ~0.06 vs high ~0.85 skill ceilings x high vs low block SE
   across `walk_forward_selection`, `_auto_fast_track_status`, and `_follow_up` early stopping).
4. Suite Size & Confidence Continuity (`N in (2, 4, 8, 9, 12, 20)` x `conf in (0.90, 0.95)` for
   one-sided `compare_suite` tails, Pareto day-block noise rejection, and smooth `effective_relay_finalists`).
5. Identifier Obfuscation Invariance (random AST renaming of internal identifiers yields 100%
   identical predictions, runtime diagnostics, warnings, atlas findings, and gate verdicts).
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import math
import random
import re
import sys
import tempfile
import types
import unittest
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

import ecogym.solvers  # noqa: F401  (registers recipe_ridge@1)
from ecogym.data import spec as data_spec
from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec, TableSpec, load_dataset_spec
from ecogym.episodes import judge as judge_mod
from ecogym.episodes import runner as runner_mod
from ecogym.episodes import tools as tools_mod
from ecogym.episodes import workspace as workspace_mod
from ecogym.episodes.models import worker_main
from ecogym.episodes.models.catalog import MODEL_CATALOG
from ecogym.evaluation import compare, objective_interval
from ecogym.evaluation import probes as probes_mod
from ecogym.evaluation.bootstrap import moving_counts
from ecogym.evaluation.harness import Bench, Evaluation, StageData
from ecogym.evaluation.scoring import objective
from ecogym.evaluation.suite import (
    TaskPair,
    compare_suite,
    signed_rank_critical,
    signed_rank_interval,
    t_quantile,
)
from ecogym.evolution import atlas as atlas_mod
from ecogym.evolution import evolver as evolver_mod
from ecogym.evolution import loop as loop_mod
from ecogym.evolution.relay import effective_relay_finalists
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell, GateSpec, ProtocolSpec, Target, TaskSpec
from ecogym.task.suite import SuiteGates

try:
    import torch  # type: ignore[import-not-found]

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

_RECIPE_PARAMS: dict[str, Any] = {
    "solver": "recipe_ridge@1",
    "params": {
        "terms": [
            {"op": "target_lag", "k": 0},
            {"op": "target_lag", "k": 1},
            {"op": "seasonal_reference", "period": 24},
            {"op": "exogenous", "col": "u", "lag": 0},
        ],
        "alpha": 1.0,
        "scale": 1.0,
    },
}
_PERSISTENCE_PARAMS: dict[str, Any] = {
    "solver": "recipe_ridge@1",
    "params": {"terms": [{"op": "target_lag", "k": 0}], "scale": 0.0},
}


# ---------------------------------------------------------------------------
# Shared synthetic builders (pure NumPy, zero external files or pandas needed)
# ---------------------------------------------------------------------------


class _MiniIloc:
    def __init__(self, frame: _MiniFrame) -> None:
        self._frame = frame

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, slice):
            return _MiniFrame(self._frame._data[item], self._frame.columns)
        return self._frame._data[item]


class _MiniFrame:
    """Minimal DataFrame-compatible view for running Predictor code without pandas."""

    def __init__(self, data: np.ndarray, columns: Sequence[str]) -> None:
        self._data = np.asarray(data, dtype=np.float64)
        self.columns = list(columns)
        self._col_idx = {c: i for i, c in enumerate(self.columns)}
        self.iloc = _MiniIloc(self)

    def __len__(self) -> int:
        return int(self._data.shape[0])

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self._data.shape[0]), int(self._data.shape[1]))

    @property
    def values(self) -> np.ndarray:
        return self._data

    def to_numpy(self, dtype: Any = np.float64, copy: bool = False) -> np.ndarray:
        arr = self._data.astype(dtype, copy=copy)
        return arr.copy() if copy else arr

    def __getitem__(self, key: str) -> np.ndarray:
        return self._data[:, self._col_idx[key]]

    def __contains__(self, key: object) -> bool:
        return key in self._col_idx


def _make_coupled_series(
    n_steps: int,
    *,
    season: int = 24,
    seed: int = 7,
    scale: float = 1.0,
    offset: float = 0.0,
    gap_slice: slice | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate `(times, u_action, y_target)` with positive known-future coupling `u -> y`."""

    rng = np.random.default_rng(seed)
    times = np.arange(10_000, 10_000 + n_steps, dtype=np.int64)
    phase = 2.0 * np.pi * (times % season) / float(season)
    u = 2.0 + 1.5 * np.sin(phase) + rng.normal(0.0, 0.4, size=n_steps)
    drift = np.zeros(n_steps, dtype=np.float64)
    shocks = rng.normal(0.0, 0.25, size=n_steps)
    for i in range(1, n_steps):
        drift[i] = 0.90 * drift[i - 1] + shocks[i]
    # y(t) responds linearly and positively to u(t), so future u(t+h) drives y(t+h).
    y_raw = 25.0 + 3.5 * np.sin(phase - 0.4) + 1.8 * u + drift + rng.normal(0.0, 0.15, size=n_steps)
    y = scale * y_raw + offset
    if gap_slice is not None:
        y[gap_slice] = np.nan
        u[gap_slice] = np.nan
    return times, u, y


def _make_coupled_bench(
    *,
    step: str = "1h",
    n_steps: int = 60 * 24,
    season: int = 24,
    block_steps: int = 24,
    horizons: tuple[int, ...] = (1, 6),
    history_steps: int = 30,
    scale: float = 1.0,
    offset: float = 0.0,
    seed: int = 7,
    gap_slice: slice | None = None,
) -> Bench:
    times, u, y = _make_coupled_series(
        n_steps,
        season=season,
        seed=seed,
        scale=scale,
        offset=offset,
        gap_slice=gap_slice,
    )
    specs = {
        "y": ColumnSpec("y", "target", "u"),
        "u": ColumnSpec("u", "action", "u"),
    }
    frame = Frame.build(f"synth_{step}", step, [("A", times, {"y": y, "u": u})], specs)
    task = TaskSpec(
        id=f"synth.{step}@1",
        title=f"synthetic {step}",
        dataset=f"synth_{step}",
        episodes=("A",),
        targets=(Target("y", 1.0, lo=None, hi=None),),
        horizons=horizons,
        history_steps=history_steps,
        history_scope="partition",
        exogenous_roles=("action",),
        known_future_roles=("action",),
        fill_age={"action": max(2, block_steps // 2)},
        min_coverage=0.2,
        block_steps=block_steps,
        season_steps=season,
        periods=(season,),
        baselines=("persistence", "seasonal"),
        tie_tolerance=1e-12,
        protocol=ProtocolSpec(
            embargo=max(2, block_steps // 2),
            min_fit_origins=8,
            min_fit_blocks=3,
            min_uq_rows=8,
            min_uq_blocks=2,
        ),
        gates=GateSpec(resamples=300),
        probes=(
            {
                "name": "u_raises_y",
                "column": "u",
                "target": "y",
                "delta": 1.0,
                "expected_sign": 1,
                "min_compliance": 0.8,
            },
        ),
    )
    return Bench(task, frame, optimization=["A"])


class _AffineLinearFuturePredictor:
    """Affine-equivariant causal predictor using known-future `u(t+h) - u(t)` via OLS."""

    def __init__(self, horizons: Sequence[int]) -> None:
        self.horizons = tuple(int(h) for h in horizons)
        self.coef: dict[int, tuple[float, float]] = {}

    def fit_from_origins(self, origins: Any) -> None:
        y0 = origins.past("y", 0)
        u0 = origins.past("u", 0)
        for h in self.horizons:
            yh = origins.label("y", h)
            uh = origins.future_known("u", h)
            dy = yh - y0
            du = uh - u0
            ok = np.isfinite(dy) & np.isfinite(du)
            x = du[ok]
            t = dy[ok]
            xm = float(np.mean(x))
            tm = float(np.mean(t))
            var = float(np.mean((x - xm) ** 2))
            slope = float(np.mean((x - xm) * (t - tm)) / var) if var > 1e-12 else 0.0
            intercept = tm - slope * xm
            self.coef[h] = (intercept, slope)

    def forecast(self, history: Any, future: Any = None) -> dict[str, list[float]]:
        y_hist = np.asarray(history["y"], dtype=np.float64)
        u_hist = np.asarray(history["u"], dtype=np.float64)
        y_fin = y_hist[np.isfinite(y_hist)]
        u_fin = u_hist[np.isfinite(u_hist)]
        y0 = float(y_fin[-1]) if y_fin.size else 0.0
        u0 = float(u_fin[-1]) if u_fin.size else 0.0
        u_fut = (
            np.asarray(future["u"], dtype=np.float64)
            if (future is not None and "u" in future)
            else np.empty(0, dtype=np.float64)
        )
        preds: list[float] = []
        for h in self.horizons:
            intercept, slope = self.coef.get(h, (0.0, 0.0))
            uh = float(u_fut[h - 1]) if (h - 1 < u_fut.size and np.isfinite(u_fut[h - 1])) else u0
            preds.append(y0 + intercept + slope * (uh - u0))
        return {"y": preds}


def _make_block_eval(
    block_errs: Sequence[float],
    block_base: Sequence[float] | float = 1.0,
    *,
    stage_name: str = "calibration_uq",
    rows_per_block: int = 8,
    step: str = "1h",
) -> Evaluation:
    """Build a synthetic `Evaluation` with exact per-block method & baseline errors."""

    n_blocks = len(block_errs)
    n = n_blocks * rows_per_block
    blocks = np.repeat(np.arange(n_blocks, dtype=np.int64), rows_per_block)
    times = np.arange(n, dtype=np.int64)
    observed = np.zeros((1, n), dtype=np.float64)
    if isinstance(block_base, (int, float)):
        base_vec = np.full(n_blocks, float(block_base), dtype=np.float64)
    else:
        base_vec = np.asarray(block_base, dtype=np.float64)
    baseline = np.repeat(base_vec, rows_per_block)[None, :]
    pred = np.repeat(np.asarray(block_errs, dtype=np.float64), rows_per_block)[None, :]
    origins = SimpleNamespace(size=n, time=times, _frame=SimpleNamespace(step=step))
    stage = StageData(
        name=stage_name,
        origins=origins,  # type: ignore[arg-type]
        cells=(Cell("y", 1),),
        observed=observed,
        baseline=baseline,
        blocks=blocks,
        scales=np.array([1.0], dtype=np.float64),
        weights=np.array([1.0], dtype=np.float64),
    )
    return Evaluation(Genome("synthetic", {}), stage, pred, np.zeros(1, dtype=np.int64))


def _parse_gap_duration_seconds(gap_txt: str, *, step_seconds: int) -> float | None:
    """Parse a human-readable gap label (e.g. '2.0d', '48h', '14d', '2W', '8×6h') into seconds."""

    s = gap_txt.strip()
    m_mul = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*[×*x]\s*([0-9]+)\s*(s|sec|min|m|h|d|w)", s, re.IGNORECASE)
    unit_sec = {"s": 1.0, "sec": 1.0, "m": 60.0, "min": 60.0, "h": 3600.0, "d": 86400.0, "w": 604800.0}
    if m_mul:
        return float(m_mul.group(1)) * float(m_mul.group(2)) * unit_sec[m_mul.group(3).lower()]
    m_unit = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(s|sec|min|m|h|d|w)", s, re.IGNORECASE)
    if m_unit:
        return float(m_unit.group(1)) * unit_sec[m_unit.group(2).lower()]
    m_steps = re.fullmatch(r"([0-9]+)\s*(?:步|steps?)", s, re.IGNORECASE)
    if m_steps:
        return float(m_steps.group(1)) * float(step_seconds)
    return None


def _paired_moving_se(cand: Evaluation, start: Evaluation, *, block_len: int = 3, resamples: int = 400) -> float:
    cs, ss = cand.sums(), start.sums()
    counts = moving_counts(cs.blocks, block_len, resamples, "invariant-se-seed")
    assert counts is not None
    diff = objective(cs.total(counts), cand.stage.weights) - objective(ss.total(counts), start.stage.weights)
    return float(np.std(diff, ddof=1))


# ---------------------------------------------------------------------------
# Invariant 1 — Strict Affine & Zero-Crossing Invariance
# ---------------------------------------------------------------------------


class Invariant1AffineZeroCrossingTests(unittest.TestCase):
    """Target affine rescaling & zero-crossing shifts must leave normalized metrics/probes/gates invariant."""

    def test_affine_and_zero_crossing_invariance_end_to_end(self) -> None:
        _, _, base_y = _make_coupled_series(60 * 24, seed=11)
        mean_y = float(np.mean(base_y))
        transforms: list[tuple[str, float, float]] = [
            ("base", 1.0, 0.0),
            ("large_scale_shift", 1000.0, 5000.0),
            ("tiny_scale", 1e-4, 0.0),
            ("zero_crossing", 1.0, -mean_y),
        ]

        results: dict[str, dict[str, Any]] = {}
        for label, a, b in transforms:
            bench = _make_coupled_bench(scale=a, offset=b, seed=11)
            y_vals = bench.frame.columns["y"]
            if label == "zero_crossing":
                self.assertLess(float(np.nanmin(y_vals)), 0.0)
                self.assertGreater(float(np.nanmax(y_vals)), 0.0)

            cand_eval = bench.evaluate(bench.genome(_RECIPE_PARAMS), "model_selection")
            base_eval = bench.evaluate(bench.genome(_PERSISTENCE_PARAMS), "model_selection")
            all_idx = np.arange(cand_eval.stage.size)
            gate_dec = compare(cand_eval, base_eval, all_idx, bench.task.gates, "inv1-seed")

            lin_pred = _AffineLinearFuturePredictor(bench.task.horizons)
            lin_pred.fit_from_origins(bench.fit_data)
            probe_rep = bench.run_counterfactual_probe(lin_pred, "calibration_uq", sample_size=24)

            suite_pairs = [TaskPair(f"t{i}", (cand_eval,), (base_eval,)) for i in range(8)]
            suite_dec = compare_suite(suite_pairs, SuiteGates(test="signed_rank"), "inv1-suite", deterministic=True)

            results[label] = {
                "a": a,
                "b": b,
                "norm_pred": (cand_eval.predicted - b) / a,
                "score": cand_eval.score(),
                "cells": {row["cell"]: row for row in cand_eval.cells()},
                "gate": gate_dec,
                "probe": probe_rep,
                "suite": suite_dec,
            }

        ref = results["base"]
        ref_probe = ref["probe"]["probes"][0]
        self.assertTrue(ref["probe"]["summary"]["all_passed"], f"base probe should pass: {ref['probe']}")
        self.assertTrue(ref["gate"].promoted, f"base recipe should beat persistence: {ref['gate']}")
        self.assertTrue(ref["suite"].adopted)

        for label in ("large_scale_shift", "tiny_scale", "zero_crossing"):
            cur = results[label]
            a = float(cur["a"])
            with self.subTest(transform=label):
                np.testing.assert_allclose(
                    cur["norm_pred"],
                    ref["norm_pred"],
                    rtol=1e-5,
                    atol=1e-5,
                    err_msg=f"{label}: normalized predictions diverged under affine transform",
                )
                self.assertAlmostEqual(cur["score"], ref["score"], delta=1e-5)
                for ckey, ref_cell in ref["cells"].items():
                    cur_cell = cur["cells"][ckey]
                    self.assertAlmostEqual(cur_cell["skill"], ref_cell["skill"], delta=1e-5)
                    self.assertAlmostEqual(cur_cell["objective"], ref_cell["objective"], delta=1e-5)
                    self.assertAlmostEqual(cur_cell["nrmse"], ref_cell["nrmse"], delta=1e-5)
                self.assertEqual(cur["gate"].promoted, ref["gate"].promoted)
                self.assertEqual(cur["gate"].reason, ref["gate"].reason)
                self.assertAlmostEqual(cur["gate"].delta, ref["gate"].delta, delta=1e-5)
                self.assertAlmostEqual(cur["gate"].interval[0], ref["gate"].interval[0], delta=1e-5)
                self.assertAlmostEqual(cur["gate"].interval[1], ref["gate"].interval[1], delta=1e-5)
                self.assertEqual(cur["suite"].adopted, ref["suite"].adopted)
                self.assertEqual(cur["suite"].reason, ref["suite"].reason)
                self.assertAlmostEqual(cur["suite"].delta, ref["suite"].delta, delta=1e-5)

                cur_probe = cur["probe"]["probes"][0]
                self.assertEqual(cur["probe"]["summary"]["all_passed"], ref["probe"]["summary"]["all_passed"])
                self.assertEqual(cur_probe["passed"], ref_probe["passed"])
                self.assertAlmostEqual(cur_probe["compliance_rate"], ref_probe["compliance_rate"], delta=1e-5)
                self.assertAlmostEqual(
                    cur_probe["median_delta"] / a,
                    ref_probe["median_delta"],
                    delta=1e-5,
                )

    def test_zero_start_dynamics_not_clamped_in_worker_and_probe_template(self) -> None:
        # 1) worker_main must not ship or apply the hardcoded structural-zero clamp hack.
        with self.subTest(component="worker_main"):
            self.assertFalse(
                hasattr(worker_main, "_structural_zero_clamp_mask"),
                "worker_main still exposes _structural_zero_clamp_mask (y <= 0 => clamp 0 hack)",
            )
            # Trajectory starting at 0.0 (e.g. drought inflow = 0) then rising smoothly to positive values.
            t_len = 48
            y_traj = np.zeros(t_len, dtype=np.float64)
            y_traj[12:] = np.linspace(0.5, 4.0, t_len - 12)
            ex_traj = np.zeros(t_len, dtype=np.float64)
            ex_traj[10:] = 1.0
            hist = np.column_stack([y_traj, ex_traj])
            ds = worker_main._prepare_torch_sequence_dataset(
                hist,
                n_targets=1,
                horizons=[1, 2],
                config={"lookback": 6},
            )
            if "zm" in ds:
                self.assertTrue(
                    bool(np.all(np.asarray(ds["zm"]) == 1.0)),
                    "zero-starting trajectory windows were zero-clamped in sequence dataset builder",
                )

        # 2) Pretrained tabular probe template must not short-circuit y <= 0 to 0.0 when bounds_lo >= 0.
        with self.subTest(component="evolver_probe_template"):
            tab_model = next(
                (mid for mid, mspec in MODEL_CATALOG.items() if mspec.interface != "tsfm"),
                None,
            )
            self.assertIsNotNone(tab_model, "expected at least one tabular model in MODEL_CATALOG")
            assert tab_model is not None

            with tempfile.TemporaryDirectory() as tmp:
                tpl_dir = Path(tmp) / "tpl"
                evolver_mod.EvolverTools._render_pretrained_probe_template(tpl_dir, tab_model, {})

                stub_models = types.ModuleType("ecogym_models")
                stub_models.fit_tabular = lambda model_id, X, y, **kw: "h0"  # type: ignore[attr-defined]
                stub_models.predict_tabular = (  # type: ignore[attr-defined]
                    lambda handle, X: np.full((np.asarray(X).shape[0],), 0.5, dtype=np.float64)
                )
                prev_mod = sys.modules.get("ecogym_models")
                sys.modules["ecogym_models"] = stub_models
                try:
                    spec_loader = importlib.util.spec_from_file_location("_inv1_probe_tpl", tpl_dir / "predictor.py")
                    assert spec_loader is not None and spec_loader.loader is not None
                    mod = importlib.util.module_from_spec(spec_loader)
                    spec_loader.loader.exec_module(mod)

                    pred_spec = {
                        "targets": ["y"],
                        "horizons": [1, 2],
                        "step": "1d",
                        "season_steps": 7,
                        "bounds": {"y": [0.0, None]},
                    }
                    predictor = mod.Predictor(pred_spec)
                    # Fit on series containing both zeros and positive regrowth; forecast at a y == 0.0 origin.
                    fit_y = np.concatenate([np.zeros(10), np.linspace(0.5, 3.0, 20), np.zeros(10)])
                    fit_df = _MiniFrame(fit_y[:, None], ["y"])
                    predictor.fit(fit_df)
                    out = predictor.forecast(fit_df)
                    self.assertIn("y", out)
                    self.assertGreater(
                        float(out["y"][0]),
                        0.0,
                        "tabular probe template clamped y <= 0 origin to 0.0 instead of querying the fitted model",
                    )
                finally:
                    if prev_mod is None:
                        sys.modules.pop("ecogym_models", None)
                    else:
                        sys.modules["ecogym_models"] = prev_mod

    def test_revin_and_future_net_no_non_affine_additive_scale_floor(self) -> None:
        """Runs even without torch: catches non-affine `0.05 * |mean| + 0.05` scale floors in worker_main."""

        src = Path(worker_main.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        bad_patterns = (
            re.compile(r"0\.05\s*\*\s*mean\.abs\(\)\s*\+\s*0\.05"),
            re.compile(r"0\.05\s*\*\s*y_h\.abs\(\)\.mean\([^)]*\)\s*\+\s*0\.05"),
        )
        violations: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in (
                "_build_torch_sequence_net",
                "_wrap_torch_future_net",
            ):
                seg = ast.get_source_segment(src, node) or ""
                for rx in bad_patterns:
                    if rx.search(seg):
                        violations.append(f"{node.name}: matched non-affine floor `{rx.pattern}`")
        self.assertEqual(
            violations,
            [],
            "Non-affine additive scale floor found in worker_main torch nets:\n  " + "\n  ".join(violations),
        )

    @unittest.skipUnless(_HAS_TORCH, "optional torch not installed in .venv")
    def test_revin_and_future_net_affine_invariance_torch(self) -> None:
        assert torch is not None
        torch.manual_seed(0)

        def _build_net(predict_residuals: bool, train_std: np.ndarray) -> Any:
            cfg: dict[str, Any] = {
                "predict_residuals": predict_residuals,
                "kernel_size": 5,
                "train_target_std": train_std.tolist(),
            }
            sig = inspect.signature(worker_main._build_torch_sequence_net)
            kw: dict[str, Any] = {"horizons": [1, 2, 3]}
            if "train_target_std" in sig.parameters:
                kw["train_target_std"] = train_std
            net = worker_main._build_torch_sequence_net("dlinear_revin", 16, 2, 0, 3, cfg, **kw).double()
            revin = getattr(net, "revin", None)
            if revin is not None and hasattr(revin, "train_target_std"):
                with torch.no_grad():
                    buf = revin.train_target_std
                    buf.copy_(torch.as_tensor(train_std, dtype=buf.dtype, device=buf.device).reshape(buf.shape))
            return net

        base_std = np.array([2.0, 0.5], dtype=np.float64)
        # Include one normal varying sample and one strictly constant sample (std == 0, triggering floor!).
        # Evaluate in float64 so large-shift cancellation (b=5000.0 -> 1 ULP ~4.9e-4 in float32) does not
        # obscure true mathematical affine invariance of RevIN.normalize/denormalize.
        rng = np.random.default_rng(42)
        y_var = rng.normal(loc=10.0, scale=2.0, size=(1, 16, 2)).astype(np.float64)
        y_const = np.full((1, 16, 2), 10.0, dtype=np.float64)
        y_base = torch.tensor(np.concatenate([y_var, y_const], axis=0), dtype=torch.float64)
        latent_out = torch.tensor(rng.normal(size=(2, 3, 2)).astype(np.float64), dtype=torch.float64)

        for residual_mode in (True, False):
            net_ref = _build_net(residual_mode, base_std)
            net_ref.eval()
            with torch.no_grad():
                _, mean0, std0 = net_ref.revin.normalize(y_base)
                den0 = net_ref.revin.denormalize(latent_out, mean0, std0)

            for label, a, b in (
                ("pure_shift", 1.0, 5000.0),
                ("large_scale_shift", 1000.0, 5000.0),
                ("tiny_scale", 1e-4, 0.0),
                ("zero_crossing", 1.0, -10.0),
            ):
                net_t = _build_net(residual_mode, base_std * a)
                net_t.eval()
                with torch.no_grad():
                    # Pass exact affine-transformed mean and std so normalize eps does not mask denormalize bugs.
                    den_t = net_t.revin.denormalize(latent_out, mean0 * a + b, std0 * a)
                    recovered = (den_t / a) if residual_mode else ((den_t - b) / a)
                np.testing.assert_allclose(
                    recovered.cpu().numpy(),
                    den0.cpu().numpy(),
                    rtol=1e-9,
                    atol=1e-9,
                    err_msg=f"RevIN.denormalize violated affine invariance (residual={residual_mode}, {label})",
                )


# ---------------------------------------------------------------------------
# Invariant 2 — Arbitrary Time-Step End-to-End
# ---------------------------------------------------------------------------


class Invariant2ArbitraryTimeStepTests(unittest.TestCase):
    """Steps 5min, 15min, 6h, 1W must flow end-to-end with zero 1h/1d fallback distortion."""

    STEP_CASES: tuple[tuple[str, int, int, int], ...] = (
        # (step, expected_seconds, season_steps, block_steps)
        ("5min", 300, 12, 12),
        ("15min", 900, 12, 12),
        ("6h", 21_600, 4, 4),
        ("1W", 604_800, 4, 4),
    )

    def test_step_parsers_and_dataset_spec_accept_arbitrary_steps(self) -> None:
        parse_step_seconds = getattr(data_spec, "parse_step_seconds", None)
        steps_per_day = getattr(data_spec, "steps_per_day", None)
        step_numpy_timedelta = getattr(data_spec, "step_numpy_timedelta", None)
        step_timedelta_str = getattr(data_spec, "step_timedelta_str", None)
        self.assertIsNotNone(parse_step_seconds, "ecogym.data.spec.parse_step_seconds is not exported")
        self.assertIsNotNone(steps_per_day, "ecogym.data.spec.steps_per_day is not exported")
        self.assertIsNotNone(step_numpy_timedelta, "ecogym.data.spec.step_numpy_timedelta is not exported")
        self.assertIsNotNone(step_timedelta_str, "ecogym.data.spec.step_timedelta_str is not exported")
        assert callable(parse_step_seconds)
        assert callable(steps_per_day)
        assert callable(step_numpy_timedelta)
        assert callable(step_timedelta_str)

        for bad in ("", "0h", "-5min", "nonsense"):
            with self.subTest(bad_step=bad), self.assertRaises(ValueError):
                parse_step_seconds(bad)

        with tempfile.TemporaryDirectory() as tmp:
            for step, expected_sec, _, _ in self.STEP_CASES:
                with self.subTest(step=step):
                    self.assertEqual(parse_step_seconds(step), expected_sec)
                    self.assertAlmostEqual(steps_per_day(step), 86400.0 / expected_sec, places=9)
                    self.assertEqual(step_numpy_timedelta(step), np.timedelta64(expected_sec, "s"))
                    self.assertTrue(bool(step_timedelta_str(step)))

                    toml_path = Path(tmp) / f"ds_{step}.toml"
                    toml_path.write_text(
                        f'id = "synth_{step}"\n'
                        f'title = "Synthetic {step}"\n'
                        f'path = "data"\n'
                        f'loader = "synthetic"\n'
                        f'step = "{step}"\n'
                        f'episodes = "ep"\n\n'
                        f'[[columns]]\nname = "y"\nrole = "target"\nunit = "u"\n\n'
                        f'[[columns]]\nname = "u"\nrole = "action"\nunit = "u"\n\n'
                        f'[[tables]]\nfile = "obs.csv"\ncolumns = ["y", "u"]\ntime = ["time"]\n',
                        encoding="utf-8",
                    )
                    loaded = load_dataset_spec(toml_path)
                    self.assertEqual(loaded.step, step)
                    self.assertEqual(len(loaded.tables), 1)
                    self.assertIsInstance(loaded.tables[0], TableSpec)
                    self.assertAlmostEqual(float(loaded.steps_per_day), 86400.0 / expected_sec, places=9)

    def test_arbitrary_steps_end_to_end_frame_bench_timestamps_probes_atlas(self) -> None:
        step_grid = np.array([100, 101, 102, 103], dtype=np.int64)
        recipe = {
            "solver": "recipe_ridge@1",
            "params": {
                "terms": [
                    {"op": "target_lag", "k": 0},
                    {"op": "exogenous", "col": "u", "lag": 0},
                ],
                "alpha": 1.0,
                "scale": 1.0,
            },
        }
        for step, expected_sec, season, block_steps in self.STEP_CASES:
            expected_dt = np.timedelta64(expected_sec, "s")
            # 1) Frame & Bench with realistic gap in visible history
            bench = _make_coupled_bench(
                step=step,
                n_steps=max(480, 40 * block_steps),
                season=season,
                block_steps=block_steps,
                horizons=(1, 2),
                history_steps=max(8, season + 2),
                seed=19,
                gap_slice=slice(40, 44),
            )
            self.assertEqual(bench.frame.step, step)
            uq_eval = bench.evaluate(bench.genome(recipe), "calibration_uq")
            ms_eval = bench.evaluate(bench.genome(recipe), "model_selection")
            self.assertTrue(math.isfinite(uq_eval.score()))
            self.assertTrue(math.isfinite(ms_eval.score()))

            # 2) judge.timestamps & judge.iso must preserve exact step spacing (zero 1h/1d fallback)
            with self.subTest(step=step, component="judge_timestamps"):
                ts = judge_mod.timestamps(step_grid, step)
                diffs = np.diff(ts).astype("timedelta64[s]")
                self.assertTrue(
                    bool(np.all(diffs == expected_dt)),
                    f"judge.timestamps({step!r}) produced diffs {diffs}, expected {expected_dt}",
                )
                iso_vals = judge_mod.iso(step_grid[:2], step)
                self.assertEqual(len(iso_vals), 2)
                self.assertNotEqual(iso_vals[0], iso_vals[1])

            # 3) workspace.boundaries must compute scored_days from true step length
            with self.subTest(step=step, component="workspace_boundaries"):
                bounds = workspace_mod.boundaries(bench)
                ep = bench.task.episodes[0]
                s_start, s_end = bench.partitions.intervals[workspace_mod.SCORED_STAGE][ep]
                expected_days = round((s_end - s_start) / (86400.0 / expected_sec), 1)
                self.assertAlmostEqual(
                    float(bounds["scored_days"]),
                    expected_days,
                    delta=0.11,
                    msg=f"workspace.boundaries({step!r}) scored_days={bounds['scored_days']}, expected {expected_days}",
                )

            # 4) probes._steps_to_datetimes & run_counterfactual_probe must preserve exact step spacing
            with self.subTest(step=step, component="probes"):
                probe_ts = probes_mod._steps_to_datetimes(step_grid, step)
                probe_diffs = np.diff(probe_ts).astype("timedelta64[s]")
                self.assertTrue(
                    bool(np.all(probe_diffs == expected_dt)),
                    f"probes._steps_to_datetimes({step!r}) produced diffs {probe_diffs}, expected {expected_dt}",
                )
                lin_pred = _AffineLinearFuturePredictor(bench.task.horizons)
                lin_pred.fit_from_origins(bench.fit_data)
                probe_rep = bench.run_counterfactual_probe(lin_pred, "calibration_uq", sample_size=16)
                self.assertTrue(
                    probe_rep["summary"]["all_passed"],
                    f"counterfactual probe failed for {step}: {probe_rep}",
                )

            # 5) atlas must run cleanly and format gaps without prefix-stripping / 1h-1d corruption
            with self.subTest(step=step, component="atlas"):
                atlas = atlas_mod.build_data_atlas(
                    [bench.task],
                    {bench.task.id: bench},
                    local_evals={bench.task.id: uq_eval},
                )
                self.assertTrue(bool(atlas.markdown.strip()))
                # Check gap formatting for a 2-day gap (or 2-week gap for 1W) without representation brittleness
                two_day_steps = max(2, round(2.0 * 86400.0 / expected_sec))
                gap_txt = atlas_mod._fmt_gap(two_day_steps, step)
                parsed_sec = _parse_gap_duration_seconds(gap_txt, step_seconds=expected_sec)
                expected_gap_sec = float(two_day_steps * expected_sec)
                self.assertIsNotNone(
                    parsed_sec,
                    f"atlas._fmt_gap({two_day_steps}, {step!r}) returned unparseable label {gap_txt!r}",
                )
                assert parsed_sec is not None
                self.assertAlmostEqual(
                    parsed_sec,
                    expected_gap_sec,
                    delta=0.05 * expected_gap_sec,
                    msg=(
                        f"atlas._fmt_gap({two_day_steps}, {step!r}) = {gap_txt!r} "
                        f"implies {parsed_sec:.0f}s, expected {expected_gap_sec:.0f}s"
                    ),
                )


# ---------------------------------------------------------------------------
# Invariant 3 — Score Scale & SNR Independence
# ---------------------------------------------------------------------------


class Invariant3ScoreScaleSNRTests(unittest.TestCase):
    """Selection, fast-track, and early-stop must adapt to paired SE, not static score cliffs."""

    def test_walk_forward_selection_snr_and_scale_independence(self) -> None:
        # 1) High-SNR real gain (+0.014, SE ~ 1e-4, z > 100) at BOTH low (~0.06) and high (~0.85) ceilings:
        #    must PASS (not locked out by static 0.02 margin!).
        for label, base_err, cand_err in (
            ("low_ceiling_high_snr", 0.94, 0.926),  # start ~ 0.060, cand ~ 0.074 (+0.014)
            ("high_ceiling_high_snr", 0.15, 0.136),  # start ~ 0.850, cand ~ 0.864 (+0.014)
        ):
            with self.subTest(case=label):
                start_ev = _make_block_eval([base_err] * 18)
                cand_ev = _make_block_eval([cand_err + 0.0003 * ((-1) ** i) for i in range(18)])
                se_uq = _paired_moving_se(cand_ev, start_ev)
                delta = cand_ev.score() - start_ev.score()
                self.assertGreater(delta / max(se_uq, 1e-9), 25.0)
                sel = tools_mod.walk_forward_selection(
                    cand_ev, start_ev, candidate_pre=cand_ev, start_pre=start_ev
                )
                self.assertTrue(
                    sel["passed"],
                    f"{label} (start={start_ev.score():.3f}, delta={delta:+.4f}, se={se_uq:.4f}) "
                    f"was wrongly locked out: {sel.get('reason')}",
                )

        # 2) Low-SNR pure noise (delta ~ +0.022, z_wf <= 0.35, identical across all 3 sub-windows)
        #    at BOTH low (~0.06) and high (~0.85) ceilings: must REJECT (must not admit noise!).
        low_ceil_start = _make_block_eval([0.94] * 18)
        low_ceil_noise = _make_block_eval([0.35, 0.35, 0.35, 1.249, 1.249, 1.249] * 3)

        b15 = [0.05, 0.05, 0.05, 0.05, 5.0] * 3
        high_ceil_start = _make_block_eval([0.15 * b for b in b15], b15)
        high_ceil_noise = _make_block_eval([0.32, 0.32, 0.32, 0.32, 0.01] * 3, b15)

        for label, start_ev, cand_ev in (
            ("low_ceiling_low_snr_noise", low_ceil_start, low_ceil_noise),
            ("high_ceiling_low_snr_noise", high_ceil_start, high_ceil_noise),
        ):
            with self.subTest(case=label):
                se_uq = _paired_moving_se(cand_ev, start_ev)
                se_wf = se_uq / math.sqrt(2.0)
                delta = cand_ev.score() - start_ev.score()
                self.assertGreater(delta, 0.02)
                self.assertLess(delta / se_wf, 0.35)
                sel = tools_mod.walk_forward_selection(
                    cand_ev, start_ev, candidate_pre=cand_ev, start_pre=start_ev
                )
                self.assertFalse(
                    sel["passed"],
                    f"{label} (start={start_ev.score():.3f}, delta={delta:+.4f}, se_wf={se_wf:.4f}, "
                    f"z_wf={delta / se_wf:.2f}) wrongly admitted pure noise: {sel}",
                )

    def test_auto_fast_track_voi_independent_of_score_ceiling_and_sensitive_to_snr(self) -> None:
        def _make_view(tpl_score: float, over_gains: Sequence[float], keep_flags: Sequence[bool]) -> dict[str, Any]:
            episodes = [
                {
                    "role": "incumbent",
                    "harness": "h_inc",
                    "task": f"t{i}",
                    "status": "finished",
                    "score_status": "ok",
                    "predictions": f"pred_{i}.npz",
                    "score": tpl_score + g,
                    "scored_start": kept,
                    "fast_track": False,
                }
                for i, (g, kept) in enumerate(zip(over_gains, keep_flags, strict=True))
            ]
            tasks_attr = {
                f"t{i}": {
                    "template": {"status": "ok", "score": tpl_score},
                    "episode_mean": tpl_score + g,
                    "episode_over_template": g,
                }
                for i, g in enumerate(over_gains)
            }
            return {
                "incumbent": "h_inc",
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "incumbent_after": "h_inc",
                        "episodes": episodes,
                        "template_attribution": {
                            "arms": {"incumbent": {"harness": "h_inc", "tasks": tasks_attr}}
                        },
                    }
                ],
            }

        # 6/8 = 75% template retention (between old SATURATED_KEEP=0.65 and KEEP=0.85)
        keep_75 = [True, True, True, True, True, True, False, False]
        tight_zero = [0.0002, -0.0001, 0.0003, 0.0000, -0.0002, 0.0001, 0.0002, 0.0001]
        # Mean = +0.0020 (below old GAIN_CAP=0.0025!), but wide variance -> high VOI UCB >> 0.005!
        noisy_high_voi = [0.035, -0.025, 0.030, -0.022, 0.028, -0.024, 0.025, -0.031]

        # 1) Saturated high-SNR suites MUST fast-track regardless of skill ceiling (0.06 vs 0.85)
        for label, ceiling in (("low_ceiling_0.06_saturated", 0.06), ("high_ceiling_0.85_saturated", 0.85)):
            with self.subTest(case=label):
                eligible, why = loop_mod._auto_fast_track_status(_make_view(ceiling, tight_zero, keep_75))
                self.assertTrue(eligible, f"{label}: saturated low-UCB suite should fast-track (got why={why!r})")

        # 2) High-VOI noisy suites MUST NOT fast-track (even when mean <= 0.0025 and ceiling = 0.85!)
        for label, ceiling in (("low_ceiling_0.06_high_voi", 0.06), ("high_ceiling_0.85_high_voi", 0.85)):
            with self.subTest(case=label):
                eligible, why = loop_mod._auto_fast_track_status(_make_view(ceiling, noisy_high_voi, keep_75))
                self.assertFalse(
                    eligible,
                    f"{label}: high-VOI noisy suite (UCB >> min_delta) was wrongly fast-tracked: {why!r}",
                )

    def test_follow_up_early_stop_tracks_paired_se_across_ceilings(self) -> None:
        gates = GateSpec(resamples=300)

        def _make_tools(
            start_ev: Evaluation,
            cand_ev: Evaluation,
            unique_scores: list[float],
        ) -> SimpleNamespace:
            sel = tools_mod.walk_forward_selection(
                cand_ev, start_ev, candidate_pre=cand_ev, start_pre=start_ev
            )
            start_iv = list(objective_interval(start_ev, None, gates, "s0"))
            cand_iv = list(objective_interval(cand_ev, None, gates, "s1"))
            sub = {
                "submission": "s1",
                "local": {"score": cand_ev.score(), "interval": cand_iv},
                "local_selection": sel,
                "evaluation": cand_ev,
            }
            start_info = {
                "healthy": True,
                "local": {"score": start_ev.score(), "interval": start_iv},
                "evaluation": start_ev,
                "pre_evaluation": start_ev,
            }
            return SimpleNamespace(
                start=start_info,
                evaluations=len(unique_scores),
                fresh_evaluations=len(unique_scores),
                submissions=[sub],
                best_local=lambda: sub,
                final=lambda: sub,
                scored_text=lambda: "提交 #1",
                selection_policy="walk_forward/1",
                best_submission=lambda: sub,
                best_evaluation=lambda: sub,
                final_submission=lambda: sub,
                _unique_eval_scores=[(f"d{i}", s) for i, s in enumerate(unique_scores)],
                budget_left=lambda: (20, 20),
                time_left_s=lambda: 600.0,
            )

        # 1) High-SNR continuing real gain (+0.004, SE ~ 1e-4, z > 30) at BOTH 0.06 and 0.85 ceilings:
        #    must CONTINUE (must not early-stop at old static 0.005 or start >= 0.15 cliff).
        for label, base_err, cand_err in (
            ("low_ceiling_high_snr_continue", 0.94, 0.926),
            ("high_ceiling_high_snr_continue", 0.15, 0.136),
        ):
            with self.subTest(case=label):
                start_ev = _make_block_eval([base_err] * 18)
                cand_ev = _make_block_eval([cand_err + 0.0002 * ((-1) ** i) for i in range(18)])
                s_best = cand_ev.score()
                # Last 2 unique evals gain +0.004 over prior best (< old static 0.005, >> SE ~ 1e-4)
                tools = _make_tools(start_ev, cand_ev, [s_best - 0.008, s_best - 0.004, s_best - 0.002, s_best])
                ask = runner_mod._follow_up(tools, deadline=1e12, minutes=30.0)  # type: ignore[arg-type]
                self.assertIsNotNone(
                    ask(1, "progress"),
                    f"{label}: high-SNR continuing gain (+0.004, z > 30) was prematurely stopped",
                )

        # 2) Low-SNR noise wiggle (+0.006, SE >= 0.10, z <= 0.06) at BOTH 0.06 and 0.85 ceilings:
        #    must STOP (must not chase noise just because +0.006 >= old 0.005).
        low_s = _make_block_eval([0.94] * 18)
        low_c = _make_block_eval([0.35, 0.35, 0.35, 1.249, 1.249, 1.249] * 3)
        b15 = [0.05, 0.05, 0.05, 0.05, 5.0] * 3
        hi_s = _make_block_eval([0.15 * b for b in b15], b15)
        hi_c = _make_block_eval([0.32, 0.32, 0.32, 0.32, 0.01] * 3, b15)

        for label, start_ev, cand_ev in (
            ("low_ceiling_low_snr_stop", low_s, low_c),
            ("high_ceiling_low_snr_stop", hi_s, hi_c),
        ):
            with self.subTest(case=label):
                s_best = cand_ev.score()
                tools = _make_tools(start_ev, cand_ev, [s_best - 0.012, s_best - 0.006, s_best])
                ask = runner_mod._follow_up(tools, deadline=1e12, minutes=30.0)  # type: ignore[arg-type]
                self.assertIsNone(
                    ask(1, "progress"),
                    f"{label}: low-SNR noise wiggle (+0.006 << SE) should trigger early stop",
                )


# ---------------------------------------------------------------------------
# Invariant 4 — Suite Size & Confidence Continuity
# ---------------------------------------------------------------------------


class Invariant4SuiteSizeConfidenceContinuityTests(unittest.TestCase):
    """Consistent one-sided tails across N/conf, Pareto noise rejection, and smooth relay finalists."""

    SUITE_SIZES = (2, 4, 8, 9, 12, 20)
    CONFIDENCES = (0.90, 0.95)

    def test_compare_suite_consistent_one_sided_tail_across_sizes_and_confidences(self) -> None:
        # 1) tasks_t & tasks_signed_rank across N in (4, 8, 9, 12, 20) and conf in (0.90, 0.95)
        base_ev = _make_block_eval([0.80] * 12, stage_name="model_selection")
        for n in (4, 8, 9, 12, 20):
            # Distinct positive task gains with non-zero spread so t-interval width is non-trivial.
            gains_target = [0.02 + 0.004 * (i % 5) for i in range(n)]
            pairs = [
                TaskPair(
                    f"task-{i}",
                    (_make_block_eval([0.80 - g] * 12, stage_name="model_selection"),),
                    (base_ev,),
                )
                for i, g in enumerate(gains_target)
            ]
            gains_arr = np.array(gains_target, dtype=np.float64)
            mean_g = float(gains_arr.mean())
            se_g = float(gains_arr.std(ddof=1)) / math.sqrt(n)

            for conf in self.CONFIDENCES:
                with self.subTest(N=n, conf=conf, test="t"):
                    dec_t = compare_suite(pairs, SuiteGates(confidence=conf, test="t"), "inv4-t")
                    self.assertEqual(dec_t.basis, "tasks_t")
                    expected_low = mean_g - t_quantile(conf, n - 1) * se_g
                    self.assertAlmostEqual(
                        dec_t.interval[0],
                        expected_low,
                        places=9,
                        msg=f"tasks_t (N={n}, conf={conf}) must use one-sided tail={1.0 - conf:.2f}",
                    )
                    self.assertGreaterEqual(dec_t.interval[1], dec_t.delta)

                with self.subTest(N=n, conf=conf, test="signed_rank"):
                    dec_sr = compare_suite(pairs, SuiteGates(confidence=conf, test="signed_rank"), "inv4-sr")
                    one_sided_tail = 1.0 - conf
                    if signed_rank_critical(n, one_sided_tail) >= 0:
                        self.assertEqual(dec_sr.basis, "tasks_signed_rank")
                        exp_lo, exp_hi = signed_rank_interval(gains_arr, one_sided_tail)
                        self.assertAlmostEqual(dec_sr.interval[0], exp_lo, places=12)
                        self.assertAlmostEqual(dec_sr.interval[1], exp_hi, places=12)
                    else:
                        # E.g. N=4 at conf=0.95 falls back to one-sided tasks_t
                        self.assertEqual(dec_sr.basis, "tasks_t")
                        expected_low = mean_g - t_quantile(conf, n - 1) * se_g
                        self.assertAlmostEqual(
                            dec_sr.interval[0],
                            expected_low,
                            places=9,
                            msg=f"signed_rank->tasks_t fallback (N={n}, conf={conf}) must use one-sided tail",
                        )

        # 2) N = 2 bootstrap basis must also use one-sided tail = 1 - conf (not two-sided (1 - conf)/2)
        s_b = _make_block_eval([0.80] * 20, stage_name="model_selection")
        for conf, e_bad in ((0.95, 1.05), (0.90, 1.08)):
            with self.subTest(N=2, conf=conf, basis="bootstrap"):
                # Calibrated so one-sided lower tail (5% at 0.95; 10% at 0.90) > 0,
                # while two-sided lower tail (2.5% at 0.95; 5% at 0.90) < 0.
                c_b = _make_block_eval([0.72] * 18 + [e_bad] * 2, stage_name="model_selection")
                pairs2 = [TaskPair("t0", (c_b,), (s_b,)), TaskPair("t1", (c_b,), (s_b,))]
                dec2 = compare_suite(pairs2, SuiteGates(confidence=conf, resamples=6000), "seed")
                self.assertEqual(dec2.basis, "bootstrap")
                self.assertGreater(
                    dec2.interval[0],
                    0.0,
                    f"bootstrap (N=2, conf={conf}) interval[0]={dec2.interval[0]:+.4f} <= 0 (two-sided tail?)",
                )
                self.assertTrue(dec2.adopted)

    def test_deterministic_pareto_improvement_rejects_single_task_day_block_noise(self) -> None:
        base_ev = _make_block_eval([0.80] * 20, stage_name="model_selection")
        unchanged = [TaskPair(f"t{i}", (base_ev,), (base_ev,)) for i in range(1, 8)]
        gates = SuiteGates(test="signed_rank", min_delta=0.005)

        # Pure noise on Task 0: positive overall delta (+0.053 -> suite +0.0067 > 0.005),
        # suite signed-rank interval[0] == 0, AND Task 0's own day-block CI crosses 0!
        noisy_ev = _make_block_eval([0.35] * 12 + [1.10] * 8, stage_name="model_selection")
        noise_pairs = [TaskPair("t0", (noisy_ev,), (base_ev,)), *unchanged]
        noise_dec = compare_suite(noise_pairs, gates, "inv4-pareto", deterministic=True)
        self.assertGreater(noise_dec.delta, gates.min_delta)
        self.assertLessEqual(noise_dec.interval[0], 0.0)
        self.assertLessEqual(noise_dec.tasks[0].interval[0], 0.0)
        self.assertFalse(
            noise_dec.adopted,
            f"deterministic pareto_improvement wrongly adopted single-task day-block noise: {noise_dec}",
        )

        # Genuine consistent fix on Task 0 (day-block CI strictly > 0) still adopts via pareto_improvement!
        fixed_ev = _make_block_eval([0.65] * 20, stage_name="model_selection")
        fixed_pairs = [TaskPair("t0", (fixed_ev,), (base_ev,)), *unchanged]
        fixed_dec = compare_suite(fixed_pairs, gates, "inv4-pareto", deterministic=True)
        self.assertGreater(fixed_dec.tasks[0].interval[0], 0.0)
        self.assertTrue(fixed_dec.adopted, f"legitimate single-task Pareto fix rejected: {fixed_dec}")
        self.assertEqual(fixed_dec.reason, "pareto_improvement")

    def test_effective_relay_finalists_smooth_rank_sum_power_no_n8_cliff(self) -> None:
        for conf in self.CONFIDENCES:
            prev_active: int | None = None
            for n in self.SUITE_SIZES:
                c_best = signed_rank_critical(n, 1.0 - conf)
                for req in (1, 2, 4):
                    got = effective_relay_finalists(req, tasks=n, test="signed_rank", confidence=conf)
                    if req <= 1 or n < 3 or c_best < 0:
                        expected = req
                    else:
                        target_c = math.ceil(n / 2)
                        expected = 1
                        for k in range(req, 0, -1):
                            if signed_rank_critical(n, (1.0 - conf) / k) >= target_c:
                                expected = k
                                break
                    with self.subTest(N=n, conf=conf, requested=req):
                        self.assertEqual(
                            got,
                            expected,
                            f"effective_relay_finalists(req={req}, N={n}, conf={conf})={got}, expected {expected}",
                        )
                if n >= 8:
                    k_at_4 = effective_relay_finalists(4, tasks=n, test="signed_rank", confidence=conf)
                    if prev_active is not None:
                        self.assertGreaterEqual(k_at_4, prev_active)
                    prev_active = k_at_4

        # Explicitly guard against the old hardcoded `if tasks <= 8: return 1` cliff:
        self.assertGreaterEqual(
            effective_relay_finalists(4, tasks=8, test="signed_rank", confidence=0.90),
            2,
            "N=8 @ conf=0.90 hit a tasks <= 8 cliff instead of smooth signed_rank_critical >= ceil(N/2)",
        )
        self.assertEqual(effective_relay_finalists(4, tasks=8, test="signed_rank", confidence=0.95), 1)
        self.assertEqual(effective_relay_finalists(4, tasks=9, test="signed_rank", confidence=0.95), 2)


# ---------------------------------------------------------------------------
# Invariant 5 — Identifier Obfuscation Invariance
# ---------------------------------------------------------------------------


_TRIGGER_BAIT_PREDICTOR = '''\
from __future__ import annotations
import numpy as np

PROFILE_SHRINK = 0.2
DIRECT_W = 0.5
EXOG_HINTS = ("u",)


def _pick_exog(cols, targets):
    return [c for c in cols if c not in targets]


def _build(hist, targets):
    tail = hist.iloc[-4:] if hasattr(hist, "iloc") else hist
    arr = np.asarray(tail["u"], dtype=np.float64)
    return float(arr[-1]) if arr.size else 0.0


class Predictor:
    def __init__(self, spec):
        self.spec = spec
        self.targets = list(spec.get("targets") or [])
        self.horizons = [int(h) for h in (spec.get("horizons") or [1])]
        self.slope = {}

    def fit(self, history, future=None):
        cols = list(history.columns) if hasattr(history, "columns") else list(history.keys())
        exog_cols = _pick_exog(cols, self.targets)
        u_col = exog_cols[0] if exog_cols else EXOG_HINTS[0]
        u_vals = np.asarray(history[u_col], dtype=np.float64)
        for tgt in self.targets:
            y_vals = np.asarray(history[tgt], dtype=np.float64)
            ok = np.isfinite(y_vals) & np.isfinite(u_vals)
            if int(np.sum(ok)) >= 4:
                x = u_vals[ok] - float(np.mean(u_vals[ok]))
                y = y_vals[ok] - float(np.mean(y_vals[ok]))
                denom = float(np.dot(x, x))
                self.slope[tgt] = float(np.dot(x, y) / denom) if denom > 1e-12 else 0.0
            else:
                self.slope[tgt] = 0.0

    def forecast(self, history, future=None):
        pairings = dict(self.spec.get("future_pairings") or {})
        mapped_past = {}
        for past_col, fut_col in pairings.items():
            mapped_past[past_col] = fut_col
        _unused = pairings.get(self.targets[0]) if self.targets else None
        runpos = min(len(history["u"]), 2)
        _scaled = float(np.clip(runpos, 0, 2)) * 0.0
        _feat = _build(history, self.targets)
        fut_df = future
        hist_df = history
        u_now = float(np.asarray(hist_df["u"], dtype=np.float64)[-1])
        out = {}
        for tgt in self.targets:
            y_arr = np.asarray(hist_df[tgt], dtype=np.float64)
            y_now = float(y_arr[-1])
            beta = self.slope.get(tgt, 0.0) * (PROFILE_SHRINK + (1.0 - PROFILE_SHRINK) * (2.0 * DIRECT_W))
            preds = []
            for h in self.horizons:
                if fut_df is not None and "u" in fut_df:
                    du = float(np.asarray(fut_df["u"], dtype=np.float64)[h - 1]) - u_now
                else:
                    du = 0.0
                preds.append(y_now + beta * du + _scaled + 0.0 * _feat)
            out[tgt] = preds
        return out
'''


class _IdentifierObfuscator(ast.NodeTransformer):
    """Deterministically renames all chosen internal variable & function identifiers in an AST."""

    def __init__(self, mapping: Mapping[str, str]) -> None:
        self._map = dict(mapping)

    def _sub(self, name: str) -> str:
        return self._map.get(name, name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = self._sub(node.name)
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            arg.arg = self._sub(arg.arg)
        if node.args.vararg is not None:
            node.args.vararg.arg = self._sub(node.args.vararg.arg)
        if node.args.kwarg is not None:
            node.args.kwarg.arg = self._sub(node.args.kwarg.arg)
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._sub(node.id)
        return node


def _obfuscate_predictor_source(src: str, *, seed: int = 2026) -> tuple[str, dict[str, str]]:
    internal_names = [
        "PROFILE_SHRINK",
        "DIRECT_W",
        "EXOG_HINTS",
        "_pick_exog",
        "_build",
        "pairings",
        "mapped_past",
        "past_col",
        "fut_col",
        "runpos",
        "_scaled",
        "_feat",
        "fut_df",
        "hist_df",
        "exog_cols",
        "u_col",
        "u_vals",
        "y_vals",
        "u_now",
        "y_now",
        "beta",
        "preds",
        "du",
    ]
    rng = random.Random(seed)
    mapping = {name: f"_obf_{rng.randrange(10**7, 10**8):x}" for name in internal_names}
    tree = ast.parse(src)
    obf_tree = _IdentifierObfuscator(mapping).visit(tree)
    ast.fix_missing_locations(obf_tree)
    return ast.unparse(obf_tree) + "\n", mapping


def _load_predictor_from_path(path: Path, mod_name: str, spec: dict[str, Any]) -> Any:
    loader = importlib.util.spec_from_file_location(mod_name, path)
    assert loader is not None and loader.loader is not None
    mod = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(mod)
    return mod.Predictor(spec)


def _evaluate_inprocess_predictor(bench: Bench, predictor: Any, stage_name: str) -> Evaluation:
    stage = bench.stage(stage_name)
    fit_origins = bench.fit_data_before(stage_name)
    frame = bench.frame
    ep = bench.task.episodes[0]
    ep_rows = frame.episode_rows(ep)
    fit_mask = np.zeros(len(frame), dtype=bool)
    fit_mask[fit_origins._rows] = True
    hist_slice = fit_mask[ep_rows]
    cols = judge_mod.visible_columns(bench)
    fit_mat = np.column_stack([frame.columns[c][ep_rows][hist_slice] for c in cols])
    predictor.fit(_MiniFrame(fit_mat, cols))
    clipped_map, raw_map = probes_mod._predict_cells(predictor, stage.origins.without_labels(), bench.context)
    pred_arr = np.stack([clipped_map[cell.key] for cell in stage.cells])
    raw_arr = np.stack([raw_map[cell.key] for cell in stage.cells])
    clipped_counts = np.array(
        [int(np.sum(np.isfinite(raw_arr[i]) & (raw_arr[i] != pred_arr[i]))) for i in range(len(stage.cells))],
        dtype=np.int64,
    )
    return Evaluation(Genome("inprocess_predictor", {}), stage, pred_arr, clipped_counts, raw_predicted=raw_arr)


class Invariant5IdentifierObfuscationTests(unittest.TestCase):
    """Renaming internal variables/functions must yield 100% identical diagnostics, warnings, and verdicts."""

    def test_random_identifier_obfuscation_preserves_diagnostics_warnings_and_verdicts(self) -> None:
        src_orig = _TRIGGER_BAIT_PREDICTOR
        src_obf, rename_map = _obfuscate_predictor_source(src_orig, seed=2026)

        # Verify obfuscation actually removed every trigger-bait internal identifier from Module B.
        for orig_id in ("PROFILE_SHRINK", "DIRECT_W", "EXOG_HINTS", "_pick_exog", "_build", "runpos", "past_col"):
            self.assertIn(orig_id, src_orig)
            self.assertNotIn(orig_id, src_obf)
            self.assertIn(rename_map[orig_id], src_obf)

        # Build a 2-target + known-future synthetic bench so cross-target & future diagnostics both exercise.
        times, u, y1 = _make_coupled_series(45 * 24, seed=31)
        _, _, y2 = _make_coupled_series(45 * 24, seed=32, scale=0.7, offset=5.0)
        specs = {
            "y1": ColumnSpec("y1", "target", "u"),
            "y2": ColumnSpec("y2", "target", "u"),
            "u": ColumnSpec("u", "action", "u"),
        }
        frame = Frame.build("synth_obf", "1h", [("A", times, {"y1": y1, "y2": y2, "u": u})], specs)
        task = TaskSpec(
            id="synth.obf@1",
            title="synthetic obfuscation invariance",
            dataset="synth_obf",
            episodes=("A",),
            targets=(Target("y1", 0.5), Target("y2", 0.5)),
            horizons=(1, 6),
            history_steps=30,
            history_scope="partition",
            exogenous_roles=("action",),
            known_future_roles=("action",),
            fill_age={"action": 6},
            min_coverage=0.2,
            block_steps=24,
            season_steps=24,
            periods=(24,),
            baselines=("persistence", "seasonal"),
            tie_tolerance=1e-12,
            protocol=ProtocolSpec(min_fit_origins=10, min_fit_blocks=3, min_uq_rows=10, min_uq_blocks=2),
            gates=GateSpec(resamples=200),
            probes=(
                {
                    "name": "u_raises_y1",
                    "column": "u",
                    "target": "y1",
                    "delta": 1.0,
                    "expected_sign": 1,
                    "min_compliance": 0.8,
                },
            ),
        )
        bench = Bench(task, frame, optimization=["A"])
        pspec = judge_mod.predictor_spec(bench)
        naive_uq = bench.evaluate(bench.genome(_PERSISTENCE_PARAMS), "calibration_uq")
        naive_ms = bench.evaluate(bench.genome(_PERSISTENCE_PARAMS), "model_selection")

        with tempfile.TemporaryDirectory() as tmp:
            dir_a = Path(tmp) / "orig"
            dir_b = Path(tmp) / "obf"
            dir_a.mkdir()
            dir_b.mkdir()
            path_a = dir_a / "predictor.py"
            path_b = dir_b / "predictor.py"
            path_a.write_text(src_orig, encoding="utf-8")
            path_b.write_text(src_obf, encoding="utf-8")

            pred_a = _load_predictor_from_path(path_a, "_inv5_pred_orig", pspec)
            pred_b = _load_predictor_from_path(path_b, "_inv5_pred_obf", pspec)

            eval_uq_a = _evaluate_inprocess_predictor(bench, pred_a, "calibration_uq")
            eval_uq_b = _evaluate_inprocess_predictor(bench, pred_b, "calibration_uq")
            eval_ms_a = _evaluate_inprocess_predictor(bench, pred_a, "model_selection")
            eval_ms_b = _evaluate_inprocess_predictor(bench, pred_b, "model_selection")

            # 1) Runtime predictions, scores, probes, and gate verdicts must be 100% identical
            np.testing.assert_array_equal(eval_uq_a.predicted, eval_uq_b.predicted)
            np.testing.assert_array_equal(eval_ms_a.predicted, eval_ms_b.predicted)
            self.assertEqual(eval_uq_a.score(), eval_uq_b.score())
            self.assertEqual(eval_ms_a.score(), eval_ms_b.score())

            probe_a = bench.run_counterfactual_probe(pred_a, "calibration_uq", sample_size=16)
            probe_b = bench.run_counterfactual_probe(pred_b, "calibration_uq", sample_size=16)
            self.assertEqual(probe_a["summary"]["all_passed"], probe_b["summary"]["all_passed"])
            self.assertEqual(probe_a["probes"][0]["compliance_rate"], probe_b["probes"][0]["compliance_rate"])
            self.assertEqual(probe_a["probes"][0]["median_delta"], probe_b["probes"][0]["median_delta"])

            sel_a = tools_mod.walk_forward_selection(eval_uq_a, naive_uq, pre_available=False)
            sel_b = tools_mod.walk_forward_selection(eval_uq_b, naive_uq, pre_available=False)
            self.assertEqual(sel_a["passed"], sel_b["passed"])
            self.assertEqual(sel_a["reason"], sel_b["reason"])
            self.assertEqual(sel_a["delta"], sel_b["delta"])

            all_idx = np.arange(eval_ms_a.stage.size)
            gate_a = compare(eval_ms_a, naive_ms, all_idx, bench.task.gates, "inv5-gate")
            gate_b = compare(eval_ms_b, naive_ms, all_idx, bench.task.gates, "inv5-gate")
            self.assertEqual(gate_a, gate_b)

            # 2) Submission audit warnings must be 100% invariant to identifier renaming
            summary_a = {
                "status": "ok",
                "score": round(eval_uq_a.score(), 4),
                "cells": {c["cell"]: {"skill": c["skill"]} for c in eval_uq_a.cells()},
            }
            summary_b = {
                "status": "ok",
                "score": round(eval_uq_b.score(), 4),
                "cells": {c["cell"]: {"skill": c["skill"]} for c in eval_uq_b.cells()},
            }
            audit_a = tools_mod.builtin_submission_audit(
                summary_a, sel_a, program=dir_a, files={"predictor.py": src_orig}
            )
            audit_b = tools_mod.builtin_submission_audit(
                summary_b, sel_b, program=dir_b, files={"predictor.py": src_obf}
            )
            self.assertEqual(
                audit_a,
                audit_b,
                f"builtin_submission_audit depended on variable names:\nA={audit_a}\nB={audit_b}",
            )

            # 3) Atlas column audit / markdown must be 100% invariant to identifier renaming
            with self.subTest(check="atlas"):
                atlas_a = atlas_mod.build_data_atlas(
                    [task], {task.id: bench}, incumbent_template=dir_a, local_evals={task.id: eval_uq_a}
                )
                atlas_b = atlas_mod.build_data_atlas(
                    [task], {task.id: bench}, incumbent_template=dir_b, local_evals={task.id: eval_uq_b}
                )
                self.assertEqual(
                    atlas_a.audit_findings,
                    atlas_b.audit_findings,
                    f"atlas.audit_findings depended on identifier names:\n"
                    f"A={atlas_a.audit_findings}\nB={atlas_b.audit_findings}",
                )
                self.assertEqual(atlas_a.markdown, atlas_b.markdown)

            # 4) Any remaining template-diagnostic helpers must not inspect internal variable/function names
            struct_warn = getattr(tools_mod, "template_structure_warnings", None)
            if callable(struct_warn):
                with self.subTest(check="template_structure_warnings"):
                    w_a = struct_warn(dir_a, target_count=2)
                    w_b = struct_warn(dir_b, target_count=2)
                    self.assertEqual(
                        w_a,
                        w_b,
                        f"template_structure_warnings depended on identifier names:\nA={w_a}\nB={w_b}",
                    )

            feat_warn = getattr(evolver_mod, "_template_feature_bug_warnings", None)
            if callable(feat_warn):
                with self.subTest(check="_template_feature_bug_warnings"):
                    fw_a = feat_warn(dir_a)
                    fw_b = feat_warn(dir_b)
                    self.assertEqual(
                        fw_a,
                        fw_b,
                        f"_template_feature_bug_warnings depended on identifier names:\nA={fw_a}\nB={fw_b}",
                    )

            ast_warn = getattr(evolver_mod, "_template_ast_guardrail_warnings", None)
            if callable(ast_warn):
                with self.subTest(check="_template_ast_guardrail_warnings"):
                    aw_a = ast_warn(dir_a)
                    aw_b = ast_warn(dir_b)
                    self.assertEqual(
                        aw_a,
                        aw_b,
                        f"_template_ast_guardrail_warnings depended on identifier names:\nA={aw_a}\nB={aw_b}",
                    )


if __name__ == "__main__":
    unittest.main()
