"""V36 WS-2 comprehensive tests: pooled GBDT universal_sign compilation & truthful CompiledPolicyProof,
asymmetric multi-target union retention (tabular one-hot & sequence NaN-masked union), and short-panel
segment-length feasibility guard.

Domain-agnostic by construction: uses purely synthetic column/target names (`y0..y4`, `act`, `env0`).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import cache as cache_mod
from ecogym.episodes.models import policy_contract as pc
from ecogym.episodes.models import sequence_features as sf
from ecogym.episodes.models import tabular_features as tf
from ecogym.episodes.models import worker_main as wm


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _make_asymmetric_pair_prefix_items(
    *,
    n_rows: int = 96,
    horizons: tuple[int, ...] = (1, 2, 3),
    seed: int = 17,
    include_second_action: bool = False,
) -> list[dict[str, Any]]:
    """Build an asymmetric 5-target + 4-target synthetic suite (domain-agnostic)."""

    rng = np.random.default_rng(seed)
    max_h = max(horizons)
    t = np.arange(n_rows, dtype=np.float64)

    def _build_one(task_id: str, targets: list[str], t_seed: int) -> dict[str, Any]:
        r = np.random.default_rng(t_seed)
        env0 = 10.0 + 3.0 * np.sin(2.0 * np.pi * t / 24.0) + r.normal(0.0, 0.2, n_rows)
        act = (r.random(n_rows) < 0.3).astype(np.float64)
        act_mask = r.normal(0.0, 1.0, n_rows)
        y_cols: list[np.ndarray] = []
        for ti, _tn in enumerate(targets):
            y = np.zeros(n_rows, dtype=np.float64)
            y[0] = 2.5 + 0.6 * ti
            for i in range(1, n_rows):
                y[i] = float(
                    np.clip(
                        0.75 * y[i - 1]
                        + 0.25 * (2.5 + 0.6 * ti)
                        + 0.04 * (env0[i] - 10.0)
                        - (0.55 + 0.05 * ti) * act[i]
                        + r.normal(0.0, 0.05),
                        0.0,
                        12.0,
                    )
                )
            y_cols.append(y)

        if include_second_action:
            cols = [*targets, "env0", "act", "act_mask"]
            fcols = ["env0", "act", "act_mask"]
            vals = np.column_stack([*y_cols, env0, act, act_mask])
            fut_raw = np.column_stack([env0, act, act_mask])
        else:
            cols = [*targets, "env0", "act"]
            fcols = ["env0", "act"]
            vals = np.column_stack([*y_cols, env0, act])
            fut_raw = np.column_stack([env0, act])

        fit_fut = np.zeros((n_rows, max_h, len(fcols)), dtype=np.float64)
        for i in range(n_rows):
            for k in range(max_h):
                fit_fut[i, k, :] = fut_raw[min(n_rows - 1, i + 1 + k), :]

        col_specs = [
            {"name": tn, "role": "target"} for tn in targets
        ] + [
            {"name": "env0", "role": "environment"},
            {"name": "act", "role": "action"},
            *([{"name": "act_mask", "role": "action"}] if include_second_action else []),
        ]
        fut_specs = [
            {"name": "env0", "role": "environment"},
            {"name": "act", "role": "action"},
            *([{"name": "act_mask", "role": "action"}] if include_second_action else []),
        ]
        spec = {
            "task": task_id,
            "step": "1d",
            "targets": list(targets),
            "horizons": list(horizons),
            "season_steps": 1,
            "bounds": {tn: [0.0, 12.0] for tn in targets},
            "columns": col_specs,
            "known_future_columns": list(fcols),
            "known_future_specs": fut_specs,
        }
        return {
            "task_id": task_id,
            "values": vals,
            "columns": cols,
            "fit_future": fit_fut,
            "future_columns": fcols,
            "spec": spec,
            "step": "1d",
        }

    del rng
    return [
        _build_one("task_five", ["y0", "y1", "y2", "y3", "y4"], seed + 1),
        _build_one("task_four", ["y0", "y1", "y2", "y3"], seed + 2),
    ]


def _make_segmented_panel_item(
    task_id: str,
    *,
    n_segments: int,
    segment_len: int,
    barrier_len: int = 3,
    with_explicit_segment_id: bool = True,
    horizons: tuple[int, ...] = (1, 2, 3),
    seed: int = 41,
) -> dict[str, Any]:
    """Build a synthetic segmented panel with repeated short episodes separated by NaN barriers."""

    rng = np.random.default_rng(seed)
    slot = segment_len + barrier_len
    total = n_segments * slot
    vals = np.full((total, 3), np.nan, dtype=np.float64)
    seg_id = np.full(total, -1, dtype=np.int64)
    for w in range(n_segments):
        r0 = w * slot
        r1 = r0 + segment_len
        seg_id[r0:r1] = w
        vals[r0:r1, 0] = 2.0 + 0.1 * np.arange(segment_len) + rng.normal(0.0, 0.05, segment_len)
        vals[r0:r1, 1] = 4.0 - 0.05 * np.arange(segment_len) + rng.normal(0.0, 0.05, segment_len)
        vals[r0:r1, 2] = rng.normal(0.0, 1.0, segment_len)
    item: dict[str, Any] = {
        "task_id": task_id,
        "values": vals,
        "columns": ["y0", "y1", "env0"],
        "spec": {
            "task": task_id,
            "step": "1d",
            "targets": ["y0", "y1"],
            "horizons": list(horizons),
            "season_steps": 1,
        },
        "step": "1d",
    }
    if with_explicit_segment_id:
        item["segment_id"] = seg_id
    return item


def _make_monotone_stub_gbdt_modules(
    recorded: list[dict[str, Any]],
) -> dict[str, types.ModuleType]:
    """Create pure-NumPy monotone-respecting stub modules for lightgbm, xgboost, and catboost."""

    class _MonotoneLinearCore:
        def __init__(self, monotone_constraints: Any = None, **kwargs: Any) -> None:
            self.monotone_constraints = monotone_constraints
            self.kwargs = dict(kwargs)
            self.coef_: np.ndarray = np.zeros(0, dtype=np.float64)
            self.intercept_: float = 0.0
            self.best_iteration_ = 0
            self.best_iteration = 0

        def get_best_iteration(self) -> int:
            return 0

        def fit(self, x: np.ndarray, y: np.ndarray, **_kw: Any) -> _MonotoneLinearCore:
            x2 = np.asarray(x, dtype=np.float64)
            y1 = np.asarray(y, dtype=np.float64).reshape(-1)
            f = x2.shape[1]
            # Fit ridge and project strictly onto requested monotone_constraints signs
            xa = np.hstack([x2, np.ones((x2.shape[0], 1), dtype=np.float64)])
            reg = np.eye(f + 1, dtype=np.float64) * 1.0
            reg[-1, -1] = 1e-8
            wb = np.linalg.solve(xa.T @ xa + reg, xa.T @ y1)
            w = wb[:f].copy()
            b = float(wb[f])
            if self.monotone_constraints is not None:
                mc = [int(v) for v in self.monotone_constraints]
                for j, s in enumerate(mc):
                    if j < f:
                        if s > 0:
                            w[j] = max(0.05, float(w[j]))
                        elif s < 0:
                            w[j] = min(-0.05, float(w[j]))
                b = float(np.mean(y1 - x2 @ w))
            self.coef_ = w
            self.intercept_ = b
            return self

        def predict(self, x: np.ndarray) -> np.ndarray:
            x2 = np.asarray(x, dtype=np.float64)
            return x2 @ self.coef_ + self.intercept_

        def _save_json(self, path: str) -> None:
            Path(path).write_text(
                json.dumps({"coef": self.coef_.tolist(), "intercept": float(self.intercept_)}),
                encoding="utf-8",
            )

        def _load_json(self, path: str) -> None:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            self.coef_ = np.asarray(data["coef"], dtype=np.float64)
            self.intercept_ = float(data["intercept"])

    # LightGBM stub
    lgb_mod = types.ModuleType("lightgbm")

    class _LGBBooster:
        def __init__(self, *, core: _MonotoneLinearCore | None = None, model_file: str | None = None) -> None:
            self._core = core or _MonotoneLinearCore()
            if model_file is not None:
                self._core._load_json(model_file)

        def save_model(self, path: str) -> None:
            self._core._save_json(path)

        def predict(self, x: np.ndarray) -> np.ndarray:
            return self._core.predict(x)

    class _LGBMRegressor(_MonotoneLinearCore):
        def __init__(self, monotone_constraints: Any = None, **kwargs: Any) -> None:
            super().__init__(monotone_constraints=monotone_constraints, **kwargs)
            recorded.append({"trainer": "lightgbm", "monotone_constraints": monotone_constraints})

        def fit(self, x: np.ndarray, y: np.ndarray, **kw: Any) -> _LGBMRegressor:
            super().fit(x, y, **kw)
            self.booster_ = _LGBBooster(core=self)
            return self

    lgb_mod.LGBMRegressor = _LGBMRegressor  # type: ignore[attr-defined]
    lgb_mod.Booster = _LGBBooster  # type: ignore[attr-defined]
    lgb_mod.early_stopping = lambda *_a, **_kw: None  # type: ignore[attr-defined]

    # XGBoost stub
    xgb_mod = types.ModuleType("xgboost")

    class _XGBRegressor(_MonotoneLinearCore):
        def __init__(self, monotone_constraints: Any = None, **kwargs: Any) -> None:
            super().__init__(monotone_constraints=monotone_constraints, **kwargs)
            recorded.append({"trainer": "xgboost", "monotone_constraints": monotone_constraints})

        def save_model(self, path: str) -> None:
            self._save_json(path)

        def load_model(self, path: str) -> None:
            self._load_json(path)

    xgb_mod.XGBRegressor = _XGBRegressor  # type: ignore[attr-defined]

    # CatBoost stub
    cb_mod = types.ModuleType("catboost")

    class _CatBoostRegressor(_MonotoneLinearCore):
        def __init__(self, monotone_constraints: Any = None, **kwargs: Any) -> None:
            super().__init__(monotone_constraints=monotone_constraints, **kwargs)
            recorded.append({"trainer": "catboost", "monotone_constraints": monotone_constraints})

        def save_model(self, path: str, format: str = "cbm") -> None:
            del format
            self._save_json(path)

        def load_model(self, path: str, format: str = "cbm") -> None:
            del format
            self._load_json(path)

    cb_mod.CatBoostRegressor = _CatBoostRegressor  # type: ignore[attr-defined]

    return {"lightgbm": lgb_mod, "xgboost": xgb_mod, "catboost": cb_mod}


class TestV36PooledMultiTargetGBDTUniversalSign(unittest.TestCase):
    """Repro-3A: Pooled multi-target GBDT universal_sign compilation & truthful CompiledPolicyProof."""

    def test_pooled_gbdt_uniform_wildcard_compiles_universal_sign_and_certifies_true(self) -> None:
        items = _make_asymmetric_pair_prefix_items(n_rows=80, seed=101)
        pol = {"*": {"act": "negative"}}
        x_tr, y_tr, fschema = tf.build_tabular_train_dataset(items, action_policy=pol)

        self.assertEqual(fschema["target_onehot_names"], ["y0", "y1", "y2", "y3", "y4"])
        self.assertEqual(len(fschema["target_onehot_indices"]), 5)
        self.assertEqual(set(fschema["per_target_monotone_signs"].keys()), {"y0", "y1", "y2", "y3", "y4"})
        act_cols = sorted(int(k) for k in fschema["per_target_monotone_signs"]["y0"])
        self.assertEqual(len(act_cols), 3)
        for tn in ("y0", "y1", "y2", "y3", "y4"):
            self.assertEqual(fschema["per_target_monotone_signs"][tn], {str(c): -1 for c in act_cols})

        req_cfg: dict[str, Any] = {
            "action_policy": pol,
            "target_onehot_names": list(fschema["target_onehot_names"]),
            "target_onehot_indices": list(fschema["target_onehot_indices"]),
            "per_target_monotone_signs": dict(fschema["per_target_monotone_signs"]),
            "trained_targets": list(fschema["trained_targets"]),
            "early_stopping": False,
        }

        # 1) Pure-NumPy builtin_ridge_mlp end-to-end: compiles universal_sign + genuine monotone predictions
        with tempfile.TemporaryDirectory() as tmp:
            res_rm = wm._save_standalone_artifact(
                "builtin_ridge_mlp",
                "tabular_regressor",
                {"X_train": x_tr, "y_train": y_tr},
                Path(tmp) / "pooled_rm",
                device="cpu",
                config=req_cfg,
                seed=7,
            )
            self.assertIs(res_rm["action_policy_enforced"], True, res_rm)
            proof_rm = res_rm["compiled_policy_proof"]
            self.assertIs(proof_rm["enforced"], True, proof_rm)
            self.assertIs(proof_rm["signed_policy_compiled"], True, proof_rm)
            self.assertEqual(proof_rm["mechanism"], "monotone_constraints")
            self.assertEqual(proof_rm["compiled_monotone_targets"], ["y0", "y1", "y2", "y3", "y4"])

            manifest_rm = {
                "kind": "tabular_regressor",
                "trainer": "builtin_ridge_mlp",
                "config": res_rm["config"],
                "feature_schema": fschema,
            }
            it5 = items[0]
            base_fut = it5["fit_future"][60].copy()
            pert_fut = base_fut.copy()
            pert_fut[:, 1] += 5.0  # increase `act`
            p0, m0 = wm._predict_from_artifact(
                Path(res_rm["weights_path"]),
                manifest_rm,
                {"history_tail": it5["values"][:61], "future": base_fut},
                device="cpu",
                spec=it5["spec"],
                history_columns=it5["columns"],
                future_columns=it5["future_columns"],
            )
            p1, _ = wm._predict_from_artifact(
                Path(res_rm["weights_path"]),
                manifest_rm,
                {"history_tail": it5["values"][:61], "future": pert_fut},
                device="cpu",
                spec=it5["spec"],
                history_columns=it5["columns"],
                future_columns=it5["future_columns"],
            )
            self.assertEqual(m0["targets"], ["y0", "y1", "y2", "y3", "y4"])
            # Genuine non-increasing predictions across all 5 targets (including asymmetric y4!)
            self.assertLessEqual(float(np.max(p1["forecasts"] - p0["forecasts"])), 1e-9)

        # 2) Pooled GBDTs (lightgbm, xgboost, catboost) via monotone stub modules + real libs if installed
        recorded: list[dict[str, Any]] = []
        stubs = _make_monotone_stub_gbdt_modules(recorded)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, stubs):
            for tr in ("lightgbm", "xgboost", "catboost"):
                with self.subTest(trainer=tr, mode="stub"):
                    recorded.clear()
                    wm._ARTIFACT_MODEL_LRU.clear()
                    res_g = wm._save_standalone_artifact(
                        tr,
                        "tabular_regressor",
                        {"X_train": x_tr, "y_train": y_tr},
                        Path(tmp) / f"stub_{tr}",
                        device="cpu",
                        config=req_cfg,
                        seed=11,
                    )
                    self.assertIs(res_g["action_policy_enforced"], True, res_g)
                    proof_g = res_g["compiled_policy_proof"]
                    self.assertIs(proof_g["enforced"], True, proof_g)
                    self.assertIs(proof_g["signed_policy_compiled"], True, proof_g)
                    self.assertEqual(proof_g["mechanism"], "monotone_constraints")
                    self.assertEqual(proof_g["compiled_monotone_targets"], ["y0", "y1", "y2", "y3", "y4"])
                    self.assertEqual(proof_g["reasons"], [])
                    # Verify exact monotone_constraints passed to estimator constructor
                    self.assertTrue(recorded)
                    mc = recorded[0]["monotone_constraints"]
                    if tr == "xgboost":
                        self.assertIsInstance(mc, tuple)
                    else:
                        self.assertIsInstance(mc, list)
                    self.assertEqual(len(mc), x_tr.shape[1])
                    for j in range(x_tr.shape[1]):
                        self.assertEqual(mc[j], -1 if j in act_cols else 0)

                    # Round-trip load + serve monotone verification on all 5 targets
                    man_g = {
                        "kind": "tabular_regressor",
                        "trainer": tr,
                        "config": res_g["config"],
                        "feature_schema": fschema,
                    }
                    it5 = items[0]
                    base_f = it5["fit_future"][60].copy()
                    pert_f = base_f.copy()
                    pert_f[:, 1] += 5.0
                    g0, _ = wm._predict_from_artifact(
                        Path(res_g["weights_path"]),
                        man_g,
                        {"history_tail": it5["values"][:61], "future": base_f},
                        device="cpu",
                        spec=it5["spec"],
                        history_columns=it5["columns"],
                        future_columns=it5["future_columns"],
                    )
                    g1, _ = wm._predict_from_artifact(
                        Path(res_g["weights_path"]),
                        man_g,
                        {"history_tail": it5["values"][:61], "future": pert_f},
                        device="cpu",
                        spec=it5["spec"],
                        history_columns=it5["columns"],
                        future_columns=it5["future_columns"],
                    )
                    self.assertLessEqual(float(np.max(g1["forecasts"] - g0["forecasts"])), -1e-6)

        # 3) Real installed GBDTs (runs automatically on GPU/Colab or dev envs with GBDT packages)
        for tr in ("lightgbm", "xgboost", "catboost"):
            if not _has_module(tr):
                continue
            with self.subTest(trainer=tr, mode="real"), tempfile.TemporaryDirectory() as tmp:
                res_real = wm._save_standalone_artifact(
                    tr,
                    "tabular_regressor",
                    {"X_train": x_tr, "y_train": y_tr},
                    Path(tmp) / f"real_{tr}",
                    device="cpu",
                    config=req_cfg,
                    seed=13,
                )
                self.assertIs(res_real["action_policy_enforced"], True, res_real)
                self.assertIs(res_real["compiled_policy_proof"]["enforced"], True)

    def test_pooled_gbdt_universal_sign_and_mask_remaps_after_kept_cols_drop(self) -> None:
        items = _make_asymmetric_pair_prefix_items(n_rows=80, seed=107, include_second_action=True)
        pol = {"*": {"act": "negative", "act_mask": "masked"}}
        x_tr, y_tr, fschema = tf.build_tabular_train_dataset(items, action_policy=pol)

        mask_cols = sorted(int(c) for c in fschema["per_target_masked_indices"]["y0"])
        sign_cols = sorted(int(c) for c in fschema["per_target_monotone_signs"]["y0"])
        self.assertEqual(len(mask_cols), 3)
        self.assertEqual(len(sign_cols), 3)
        self.assertTrue(set(mask_cols).isdisjoint(sign_cols))

        req_cfg: dict[str, Any] = {
            "action_policy": pol,
            "target_onehot_names": list(fschema["target_onehot_names"]),
            "target_onehot_indices": list(fschema["target_onehot_indices"]),
            "per_target_masked_indices": dict(fschema["per_target_masked_indices"]),
            "per_target_monotone_signs": dict(fschema["per_target_monotone_signs"]),
            "trained_targets": list(fschema["trained_targets"]),
            "early_stopping": False,
        }
        recorded: list[dict[str, Any]] = []
        stubs = _make_monotone_stub_gbdt_modules(recorded)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, stubs):
            for tr in ("builtin_ridge_mlp", "xgboost", "lightgbm"):
                with self.subTest(trainer=tr):
                    recorded.clear()
                    wm._ARTIFACT_MODEL_LRU.clear()
                    res = wm._save_standalone_artifact(
                        tr,
                        "tabular_regressor",
                        {"X_train": x_tr, "y_train": y_tr},
                        Path(tmp) / f"combo_{tr}",
                        device="cpu",
                        config=req_cfg,
                        seed=19,
                    )
                    proof = res["compiled_policy_proof"]
                    self.assertIs(res["action_policy_enforced"], True, proof)
                    self.assertIs(proof["enforced"], True, proof)
                    self.assertEqual(proof["mechanism"], "column_drop_and_monotone")
                    self.assertEqual(proof["kept_cols_dropped_count"], len(mask_cols))
                    self.assertIs(proof["masked_policy_compiled"], True)
                    self.assertIs(proof["signed_policy_compiled"], True)
                    kept_0 = res["config"]["kept_cols"][0]
                    self.assertTrue(set(mask_cols).isdisjoint(kept_0))
                    if tr != "builtin_ridge_mlp":
                        mc = recorded[0]["monotone_constraints"]
                        self.assertEqual(len(mc), len(kept_0))
                        for pos, orig_j in enumerate(kept_0):
                            self.assertEqual(mc[pos], -1 if orig_j in sign_cols else 0)

                    # Serve-time counterfactual check: act_mask -> exact 0 delta, act -> non-increasing
                    man = {
                        "kind": "tabular_regressor",
                        "trainer": tr,
                        "config": res["config"],
                        "feature_schema": fschema,
                    }
                    it5 = items[0]
                    base_f = it5["fit_future"][60].copy()
                    pert_mask = base_f.copy()
                    pert_mask[:, 2] += 100.0  # act_mask
                    pert_neg = base_f.copy()
                    pert_neg[:, 1] += 5.0  # act
                    p0, _ = wm._predict_from_artifact(
                        Path(res["weights_path"]),
                        man,
                        {"history_tail": it5["values"][:61], "future": base_f},
                        device="cpu",
                        spec=it5["spec"],
                        history_columns=it5["columns"],
                        future_columns=it5["future_columns"],
                    )
                    pm, _ = wm._predict_from_artifact(
                        Path(res["weights_path"]),
                        man,
                        {"history_tail": it5["values"][:61], "future": pert_mask},
                        device="cpu",
                        spec=it5["spec"],
                        history_columns=it5["columns"],
                        future_columns=it5["future_columns"],
                    )
                    pn, _ = wm._predict_from_artifact(
                        Path(res["weights_path"]),
                        man,
                        {"history_tail": it5["values"][:61], "future": pert_neg},
                        device="cpu",
                        spec=it5["spec"],
                        history_columns=it5["columns"],
                        future_columns=it5["future_columns"],
                    )
                    self.assertEqual(float(np.max(np.abs(pm["forecasts"] - p0["forecasts"]))), 0.0)
                    self.assertLessEqual(float(np.max(pn["forecasts"] - p0["forecasts"])), 1e-9)

    def test_pooled_gbdt_conflicting_and_asymmetric_signs_stay_fail_closed(self) -> None:
        rng = np.random.default_rng(29)
        n = 64
        x_base = rng.normal(size=(n, 3))
        oh = np.eye(2, dtype=np.float64)[np.arange(n) % 2]
        x = np.hstack([x_base, oh])
        y = 0.5 * x[:, 0] - 0.3 * x[:, 1] + 0.1 * rng.normal(size=n)

        recorded: list[dict[str, Any]] = []
        stubs = _make_monotone_stub_gbdt_modules(recorded)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, stubs):
            # Case A: Conflicting signs (+1 on y0 vs -1 on y1) -> column stays 0, enforced=False
            req_conflict = {
                "action_policy": {"y0": {"act": "positive"}, "y1": {"act": "negative"}},
                "target_onehot_names": ["y0", "y1"],
                "target_onehot_indices": [3, 4],
                "per_target_monotone_signs": {"y0": {"1": 1}, "y1": {"1": -1}},
                "early_stopping": False,
            }
            for tr in ("xgboost", "lightgbm", "catboost", "builtin_ridge_mlp"):
                recorded.clear()
                res_c = wm._save_standalone_artifact(
                    tr,
                    "tabular_regressor",
                    {"X_train": x, "y_train": y},
                    Path(tmp) / f"conflict_{tr}",
                    device="cpu",
                    config=req_conflict,
                    seed=3,
                )
                proof_c = res_c["compiled_policy_proof"]
                self.assertIs(res_c["action_policy_enforced"], False, proof_c)
                self.assertIs(proof_c["enforced"], False, proof_c)
                self.assertIs(proof_c["signed_policy_compiled"], False)
                self.assertIn("pooled_multi_target_gbdt_asymmetric_sign", proof_c["reasons"])
                if tr != "builtin_ridge_mlp":
                    self.assertIsNone(recorded[0]["monotone_constraints"])

            # Case B: Partially unconstrained asymmetric (y0=-1, y1=free) -> column stays 0, enforced=False
            req_partial = {
                "action_policy": {"y0": {"act": "negative"}},
                "target_onehot_names": ["y0", "y1"],
                "target_onehot_indices": [3, 4],
                "per_target_monotone_signs": {"y0": {"1": -1}},
                "early_stopping": False,
            }
            recorded.clear()
            res_p = wm._save_standalone_artifact(
                "xgboost",
                "tabular_regressor",
                {"X_train": x, "y_train": y},
                Path(tmp) / "partial_free",
                device="cpu",
                config=req_partial,
                seed=5,
            )
            self.assertIs(res_p["action_policy_enforced"], False)
            self.assertIn("pooled_multi_target_gbdt_asymmetric_sign", res_p["compiled_policy_proof"]["reasons"])
            self.assertIsNone(recorded[0]["monotone_constraints"])

            # Case C: Unmasked target y0=-1, remaining target y1=masked on col 1 ->
            # universal_sign compiles -1 (signed_policy_compiled=True), while y1's mask cannot be
            # globally dropped in a single GBDT (masked_policy_compiled=False -> enforced=False!).
            req_masked_plus_sign = {
                "action_policy": {"y0": {"act": "negative"}, "y1": {"act": "masked"}},
                "target_onehot_names": ["y0", "y1"],
                "target_onehot_indices": [3, 4],
                "per_target_monotone_signs": {"y0": {"1": -1}},
                "per_target_masked_indices": {"y1": [1]},
                "early_stopping": False,
            }
            recorded.clear()
            res_ms = wm._save_standalone_artifact(
                "xgboost",
                "tabular_regressor",
                {"X_train": x, "y_train": y},
                Path(tmp) / "masked_plus_sign",
                device="cpu",
                config=req_masked_plus_sign,
                seed=7,
            )
            self.assertEqual(recorded[0]["monotone_constraints"], (0, -1, 0, 0, 0))
            proof_ms = res_ms["compiled_policy_proof"]
            self.assertIs(proof_ms["signed_policy_compiled"], True, proof_ms)
            self.assertIs(proof_ms["masked_policy_compiled"], False, proof_ms)
            self.assertIs(proof_ms["enforced"], False, proof_ms)
            self.assertIn("pooled_multi_target_gbdt_unmasked", proof_ms["reasons"])

        # Case D: Tampered/wrong sign (+1 when -1 requested) or missing per_target_monotone_signs fails closed
        req_uniform = {
            "action_policy": {"*": {"act": "negative"}},
            "target_onehot_names": ["y0", "y1"],
            "target_onehot_indices": [3, 4],
            "per_target_monotone_signs": {"y0": {"1": -1}, "y1": {"1": -1}},
        }
        wrong_sign_proof = pc.build_tabular_policy_proof(
            req_uniform,
            trainer="xgboost",
            entry_obj={"kind": "xgboost", "monotone_constraints": [[0, 1, 0, 0, 0]]},
            n_input_features=5,
        )
        self.assertIs(wrong_sign_proof.enforced, False)
        self.assertIn("pooled_multi_target_gbdt_unsigned", wrong_sign_proof.reasons)

        req_no_signs_map = {
            "action_policy": {"*": {"act": "negative"}},
            "target_onehot_names": ["y0", "y1"],
            "target_onehot_indices": [3, 4],
        }
        no_map_proof = pc.build_tabular_policy_proof(
            req_no_signs_map,
            trainer="xgboost",
            entry_obj={"kind": "xgboost", "monotone_constraints": [[0, -1, 0, 0, 0]]},
            n_input_features=5,
        )
        self.assertIs(no_map_proof.enforced, False)
        self.assertIn("pooled_multi_target_gbdt_unsigned", no_map_proof.reasons)

    def test_tabm_bypasses_universal_sign_collapse_and_live_broker_certifies_uniform_pooled_model(self) -> None:
        # 1) Native TabM/RealMLP retain full per-target monotone heads without universal collapsing/double-firing
        rng = np.random.default_rng(53)
        n = 48
        x_base = rng.normal(size=(n, 3))
        oh = np.eye(2, dtype=np.float64)[np.arange(n) % 2]
        x = np.hstack([x_base, oh])
        y = rng.normal(size=n)
        captured_tabm_cfg: list[dict[str, Any]] = []

        def _fake_fit_tabm(_x: Any, _y: Any, *, config: Any, **_kw: Any) -> dict[str, Any]:
            captured_tabm_cfg.append(dict(config))
            return {"kind": "pytorch_tabm", "device": "cpu", "metrics": {}}

        mixed_cfg = {
            "action_policy": {
                "*": {"act0": "negative"},
                "y0": {"act1": "positive"},
                "y1": {"act1": "negative"},
            },
            "target_onehot_names": ["y0", "y1"],
            "target_onehot_indices": [3, 4],
            "per_target_monotone_signs": {"y0": {"0": -1, "1": 1}, "y1": {"0": -1, "1": -1}},
        }
        with mock.patch.object(wm, "_fit_pytorch_tabm", side_effect=_fake_fit_tabm):
            wm._fit_tabular_estimator("tabm", x, y, device="cpu", config=mixed_cfg, seed=0)
        self.assertEqual(len(captured_tabm_cfg), 1)
        self.assertNotIn("monotone_signs", captured_tabm_cfg[0])
        self.assertEqual(captured_tabm_cfg[0]["per_target_monotone_signs"], mixed_cfg["per_target_monotone_signs"])

        # 2) Live ModelBroker round-trip on asymmetric 5/4-target suite:
        #    uniform wildcard -> enforced=True & admitted to safe list; conflicting -> enforced=False & blocked!
        items = _make_asymmetric_pair_prefix_items(n_rows=72, seed=131)
        pol_ok = {"*": {"act": "negative"}}
        x_ok, y_ok, fs_ok = tf.build_tabular_train_dataset(items, action_policy=pol_ok)

        pol_bad = {"y0": {"act": "positive"}, "y1": {"act": "negative"}}
        x_bad, y_bad, fs_bad = tf.build_tabular_train_dataset(items, action_policy=pol_bad)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = artifacts_mod.ArtifactStore(root / "arts")
            cache = cache_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=cache,
                artifacts=arts,
                python_executable=sys.executable,
            )
            try:
                man_ok = broker.train_standalone(
                    name="pooled_uniform_ok",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data={"X_train": x_ok, "y_train": y_ok},
                    feature_schema=fs_ok,
                    action_policy=pol_ok,
                    train_tasks=["task_five", "task_four"],
                    seed=0,
                    device="cpu",
                )
                self.assertIs(man_ok["action_policy_enforced"], True, man_ok)
                self.assertIs(man_ok["compiled_policy_proof"]["enforced"], True)
                self.assertEqual(
                    man_ok["compiled_policy_proof"]["compiled_monotone_targets"],
                    ["y0", "y1", "y2", "y3", "y4"],
                )

                man_bad = broker.train_standalone(
                    name="pooled_conflict_bad",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data={"X_train": x_bad, "y_train": y_bad},
                    feature_schema=fs_bad,
                    action_policy=pol_bad,
                    train_tasks=["task_five", "task_four"],
                    seed=0,
                    device="cpu",
                )
                self.assertIs(man_bad["action_policy_enforced"], False, man_bad)
                self.assertIs(man_bad["compiled_policy_proof"]["enforced"], False)
                self.assertIn(
                    "pooled_multi_target_gbdt_asymmetric_sign",
                    man_bad["compiled_policy_proof"]["reasons"],
                )

                safe_list = broker._list_compliant_artifacts(arts, None, include_unsafe=False)
                self.assertEqual([a["digest"] for a in safe_list], [man_ok["digest"]])
            finally:
                broker.close()


class TestV36AsymmetricTargetUnionRetention(unittest.TestCase):
    """Repro-3B: Asymmetric 5/4-target union one-hot (tabular) and union NaN-masked training (sequence)."""

    def test_tabular_asymmetric_5_and_4_target_union_onehot_and_serve_parity(self) -> None:
        items = _make_asymmetric_pair_prefix_items(n_rows=72, seed=211)
        x_tr, _y_tr, schema = tf.build_tabular_train_dataset(items, action_policy={"*": {"act": "negative"}})

        self.assertEqual(schema["shared_targets"], ["y0", "y1", "y2", "y3"])
        self.assertEqual(schema["trained_targets"], ["y0", "y1", "y2", "y3", "y4"])
        self.assertEqual(schema["target_onehot_names"], ["y0", "y1", "y2", "y3", "y4"])
        oh_idx = schema["target_onehot_indices"]
        self.assertEqual(len(oh_idx), 5)

        # Every training row has an exact 1-hot vector (ZERO all-zero [0,0,0,0] asymmetric target rows!)
        oh_mat = x_tr[:, oh_idx]
        np.testing.assert_allclose(np.sum(oh_mat, axis=1), np.ones(x_tr.shape[0]), atol=1e-12)
        # Asymmetric 5th target y4 has dedicated non-zero rows in slot 4
        self.assertGreater(int(np.sum(oh_mat[:, 4] > 0.5)), 20)

        # Serve-time featurization on task_five gives y4 exact [0, 0, 0, 0, 1] and bit-for-bit parity!
        it5, it4 = items[0], items[1]
        x5, meta5, _ = tf.featurize_tabular_inference(
            it5["values"][:51],
            future=it5["fit_future"][50],
            spec=it5["spec"],
            feature_schema=schema,
            history_columns=it5["columns"],
            future_columns=it5["future_columns"],
        )
        self.assertEqual(x5.shape[1], schema["feature_dim"])
        y4_rows = [i for i, m in enumerate(meta5) if m["target"] == "y4"]
        self.assertEqual(len(y4_rows), 3)
        for r_i in y4_rows:
            np.testing.assert_allclose(x5[r_i, oh_idx], [0.0, 0.0, 0.0, 0.0, 1.0], atol=1e-12)

        # Serve-time featurization on task_four matches exact feature_dim and 1-hot slots 0..3
        x4, meta4, _ = tf.featurize_tabular_inference(
            it4["values"][:51],
            future=it4["fit_future"][50],
            spec=it4["spec"],
            feature_schema=schema,
            history_columns=it4["columns"],
            future_columns=it4["future_columns"],
        )
        self.assertEqual(x4.shape[1], schema["feature_dim"])
        self.assertEqual(sorted({m["target"] for m in meta4}), ["y0", "y1", "y2", "y3"])
        np.testing.assert_allclose(np.sum(x4[:, oh_idx], axis=1), np.ones(x4.shape[0]), atol=1e-12)
        np.testing.assert_allclose(x4[:, oh_idx[4]], np.zeros(x4.shape[0]), atol=1e-12)

    def test_tabular_disjoint_cross_domain_stays_column_agnostic_without_explicit_target_policy(self) -> None:
        rng = np.random.default_rng(223)
        n = 48

        def _mk_disjoint(task_id: str, t_name: str, seed_off: int) -> dict[str, Any]:
            r = np.random.default_rng(223 + seed_off)
            vals = r.normal(size=(n, 3))
            fut = r.normal(size=(n, 2, 2))
            return {
                "task_id": task_id,
                "values": vals,
                "columns": [t_name, f"env_{seed_off}", f"act_{seed_off}"],
                "fit_future": fut,
                "future_columns": [f"env_{seed_off}", f"act_{seed_off}"],
                "spec": {
                    "task": task_id,
                    "step": "1d",
                    "targets": [t_name],
                    "horizons": [1, 2],
                    "season_steps": 1,
                    "columns": [
                        {"name": t_name, "role": "target"},
                        {"name": f"env_{seed_off}", "role": "environment"},
                        {"name": f"act_{seed_off}", "role": "action"},
                    ],
                    "known_future_columns": [f"env_{seed_off}", f"act_{seed_off}"],
                    "known_future_specs": [
                        {"name": f"env_{seed_off}", "role": "environment"},
                        {"name": f"act_{seed_off}", "role": "action"},
                    ],
                },
            }

        del rng
        disjoint_items = [_mk_disjoint("dom_a", "ya", 1), _mk_disjoint("dom_b", "yb", 2)]
        # No shared targets and no explicit per-target policy -> stays strictly column-agnostic (no target one-hot)
        _x_ag, _y_ag, sch_ag = tf.build_tabular_train_dataset(disjoint_items)
        self.assertNotIn("target_onehot_names", sch_ag)
        self.assertNotIn("target_onehot_indices", sch_ag)
        self.assertEqual(sch_ag["trained_targets"], ["ya", "yb"])

        # Wildcard-only policy on disjoint tasks also stays column-agnostic (no train-only target IDs)
        _x_wc, _y_wc, sch_wc = tf.build_tabular_train_dataset(
            disjoint_items, action_policy={"*": {"act_1": "negative"}}
        )
        self.assertNotIn("target_onehot_names", sch_wc)

        # Explicit per-target policy on disjoint tasks enables union target one-hot so per-target heads align
        _x_pt, _y_pt, sch_pt = tf.build_tabular_train_dataset(
            disjoint_items, action_policy={"ya": {"act_1": "negative"}, "yb": {"act_2": "masked"}}
        )
        self.assertEqual(sch_pt["target_onehot_names"], ["ya", "yb"])
        self.assertEqual(len(sch_pt["target_onehot_indices"]), 2)

    def test_sequence_asymmetric_5_and_4_target_union_nan_masked_loss_and_inference(self) -> None:
        items = _make_asymmetric_pair_prefix_items(n_rows=100, seed=307)
        pol = {"*": {"act": "negative"}}
        payload, used_ci, schema = sf.build_sequence_train_payload(items, action_policy=pol)

        self.assertFalse(used_ci)
        self.assertEqual(schema["shared_targets"], ["y0", "y1", "y2", "y3"])
        self.assertEqual(schema["trained_targets"], ["y0", "y1", "y2", "y3", "y4"])
        self.assertEqual(payload["spec"]["targets"], ["y0", "y1", "y2", "y3", "y4"])
        self.assertTrue(schema["sequence_action_policy_compilable"])
        mono = schema["sequence_action_monotonicity"]
        self.assertEqual(len(mono[0]), 5)

        t5_vals = payload["tasks"]["task_five"]["values"]
        t4_vals = payload["tasks"]["task_four"]["values"]
        self.assertEqual(t5_vals.shape[1], t4_vals.shape[1])
        self.assertTrue(np.all(np.isfinite(t5_vals[:, 4])))
        self.assertTrue(np.all(np.isnan(t4_vals[:, 4])))

        # Verify pure-NumPy torch sequence dataset builder produces finite inputs & exact NaN target mask `ym`
        ds = wm._prepare_torch_sequence_dataset(
            t5_vals,
            n_targets=5,
            horizons=[1, 2, 3],
            config={"lookback": 8},
            extra_histories=[t4_vals],
            future=payload["tasks"]["task_five"]["fit_future"],
            extra_futures=[payload["tasks"]["task_four"]["fit_future"]],
            future_columns=payload["spec"]["known_future_columns"],
            future_specs=payload["spec"]["known_future_specs"],
            targets=payload["spec"]["targets"],
        )
        self.assertTrue(np.all(np.isfinite(ds["yw"])))
        self.assertTrue(np.all(np.isfinite(ds["ew"])))
        self.assertTrue(np.all(np.isfinite(ds["fw"])))
        self.assertTrue(np.all(np.isfinite(ds["sw"])))
        s0, e0 = ds["hist_slices"][0]
        s1, e1 = ds["hist_slices"][1]
        # task_five has finite mask=1.0 on y4; task_four has mask=0.0 on y4 (zero gradient on missing target!)
        self.assertEqual(float(np.min(ds["ym"][s0:e0, :, 4])), 1.0)
        self.assertEqual(float(np.max(ds["ym"][s1:e1, :, 4])), 0.0)
        self.assertEqual(float(np.min(ds["ym"][s1:e1, :, :4])), 1.0)

        # End-to-end save + serve on BOTH 5-target task_five and 4-target task_four
        train_arrays = {
            "history_0": t5_vals,
            "history_1": t4_vals,
            "future_0": payload["tasks"]["task_five"]["fit_future"],
            "future_1": payload["tasks"]["task_four"]["fit_future"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            res = wm._save_standalone_artifact(
                "builtin_ridge_mlp",
                "sequence_forecaster",
                train_arrays,
                Path(tmp) / "seq_union",
                device="cpu",
                config={
                    "lookback": 8,
                    "action_policy": pol,
                    "trained_targets": list(schema["trained_targets"]),
                },
                seed=11,
                spec=payload["spec"],
            )
            self.assertIs(res["action_policy_enforced"], True, res)
            self.assertEqual(res["config"]["targets"], ["y0", "y1", "y2", "y3", "y4"])
            manifest = {
                "kind": "sequence_forecaster",
                "trainer": "builtin_ridge_mlp",
                "config": res["config"],
                "feature_schema": schema,
            }
            loaded = wm._load_artifact_model_cached(Path(res["weights_path"]), manifest, "cpu")
            # Pooled col_med for y4 must match task_five's finite median (not biased toward 0 by NaN padding)
            expected_y4_med = float(np.nanmedian(t5_vals[:, 4]))
            self.assertAlmostEqual(float(loaded["model"].col_med[4]), expected_y4_med, places=6)

            it5, it4 = items[0], items[1]
            f5_base = it5["fit_future"][70].copy()
            f5_pert = f5_base.copy()
            f5_pert[:, 1] += 4.0
            out5_a, meta5 = wm._predict_from_artifact(
                Path(res["weights_path"]),
                manifest,
                {"history_tail": it5["values"][:71], "future": f5_base},
                device="cpu",
                spec=it5["spec"],
                history_columns=it5["columns"],
                future_columns=it5["future_columns"],
            )
            out5_b, _ = wm._predict_from_artifact(
                Path(res["weights_path"]),
                manifest,
                {"history_tail": it5["values"][:71], "future": f5_pert},
                device="cpu",
                spec=it5["spec"],
                history_columns=it5["columns"],
                future_columns=it5["future_columns"],
            )
            self.assertEqual(meta5["targets"], ["y0", "y1", "y2", "y3", "y4"])
            self.assertEqual(out5_a["forecasts"].shape, (5, 3))
            self.assertTrue(np.all(np.isfinite(out5_a["forecasts"])))
            # y4 forecast stays in task_five's physical scale (> 2.0) and respects negative act monotonicity
            self.assertGreater(float(np.mean(out5_a["forecasts"][4])), 2.0)
            self.assertLessEqual(float(np.max(out5_b["forecasts"] - out5_a["forecasts"])), 1e-9)

            # Task four (missing y4 column) serves cleanly and returns only its 4 requested targets
            out4, meta4 = wm._predict_from_artifact(
                Path(res["weights_path"]),
                manifest,
                {"history_tail": it4["values"][:71], "future": it4["fit_future"][70]},
                device="cpu",
                spec=it4["spec"],
                history_columns=it4["columns"],
                future_columns=it4["future_columns"],
            )
            self.assertEqual(meta4["targets"], ["y0", "y1", "y2", "y3"])
            self.assertEqual(out4["forecasts"].shape, (4, 3))
            self.assertTrue(np.all(np.isfinite(out4["forecasts"])))


class TestV36ShortPanelSequenceFeasibilityGuard(unittest.TestCase):
    """Repro-4: Short-panel segment-length feasibility guard clamping & fail-fast rejection."""

    def test_check_sequence_panel_feasibility_rejects_short_12day_and_ultra_short_panels(self) -> None:
        # 1) 10 segments x 12 days -> clamped lookback=7, usable_windows=30 < 64 -> infeasible!
        for with_seg in (True, False):
            with self.subTest(with_explicit_segment_id=with_seg):
                it_short = _make_segmented_panel_item(
                    "short_12d",
                    n_segments=10,
                    segment_len=12,
                    barrier_len=3,
                    with_explicit_segment_id=with_seg,
                    horizons=(1, 2, 3),
                )
                diag = sf.check_sequence_panel_feasibility([it_short], lookback=24, horizons=(1, 2, 3))
                self.assertEqual(
                    set(diag.keys()),
                    {
                        "feasible",
                        "effective_lookback",
                        "median_segment_len",
                        "p90_segment_len",
                        "usable_windows",
                        "reason",
                    },
                )
                self.assertIs(diag["feasible"], False)
                self.assertEqual(diag["reason"], "short_segmented_panel")
                self.assertEqual(diag["median_segment_len"], 12.0)
                self.assertEqual(diag["p90_segment_len"], 12.0)
                self.assertEqual(diag["effective_lookback"], 7)
                self.assertEqual(diag["usable_windows"], 30)

        # 2) Ultra-short 5-day panel even with 100 segments -> floor(0.65 * 5) = 3 < 4 -> infeasible!
        it_ultra = _make_segmented_panel_item(
            "ultra_short_5d",
            n_segments=100,
            segment_len=5,
            barrier_len=2,
            horizons=(1, 2),
        )
        diag_u = sf.check_sequence_panel_feasibility([it_ultra], lookback=12, horizons=(1, 2))
        self.assertIs(diag_u["feasible"], False)
        self.assertLess(diag_u["effective_lookback"], 4)
        self.assertEqual(diag_u["reason"], "short_segmented_panel")

        # 3) Empty input -> fail closed
        diag_empty = sf.check_sequence_panel_feasibility([], lookback=12, horizons=(1, 2))
        self.assertIs(diag_empty["feasible"], False)
        self.assertEqual(diag_empty["usable_windows"], 0)
        self.assertEqual(diag_empty["reason"], "short_segmented_panel")

    def test_check_sequence_panel_feasibility_clamps_short_panel_when_windows_sufficient(self) -> None:
        # 30 segments x 12 days -> clamped lookback=7 (>=4), usable_windows=90 (>=64) -> feasible + clamped!
        it_many = _make_segmented_panel_item(
            "many_12d",
            n_segments=30,
            segment_len=12,
            barrier_len=3,
            horizons=(1, 2, 3),
        )
        diag = sf.check_sequence_panel_feasibility([it_many], lookback=24, horizons=(1, 2, 3))
        self.assertIs(diag["feasible"], True)
        self.assertEqual(diag["effective_lookback"], 7)
        self.assertEqual(diag["median_segment_len"], 12.0)
        self.assertEqual(diag["p90_segment_len"], 12.0)
        self.assertEqual(diag["usable_windows"], 90)
        self.assertEqual(diag["reason"], "clamped_lookback")

    def test_check_sequence_panel_feasibility_passes_long_continuous_series_unclamped(self) -> None:
        rng = np.random.default_rng(77)
        vals = rng.normal(size=(200, 3))
        # Isolated single-step NaNs must NOT shatter a continuous series into short segments!
        vals[10, :2] = np.nan
        vals[75, :2] = np.nan
        item = {
            "task_id": "long_cont",
            "values": vals,
            "columns": ["y0", "y1", "env0"],
            "spec": {"task": "long_cont", "targets": ["y0", "y1"], "horizons": [1, 6, 24]},
        }
        diag = sf.check_sequence_panel_feasibility([item], lookback=24, horizons=(1, 6, 24))
        self.assertIs(diag["feasible"], True)
        self.assertEqual(diag["effective_lookback"], 24)
        self.assertEqual(diag["median_segment_len"], 200.0)
        self.assertEqual(diag["p90_segment_len"], 200.0)
        self.assertEqual(diag["usable_windows"], 200 - 24 - 24 + 1)
        self.assertEqual(diag["reason"], "ok")

        # Single unclamped 60-step continuous series (lb=12, h=[1,2,3], usable_windows=46) -> feasible!
        item_60 = {
            "task_id": "cont_60",
            "values": rng.normal(size=(60, 3)),
            "columns": ["y0", "y1", "env0"],
            "spec": {"task": "cont_60", "targets": ["y0", "y1"], "horizons": [1, 2, 3]},
        }
        diag_60 = sf.check_sequence_panel_feasibility([item_60], lookback=12, horizons=(1, 2, 3))
        self.assertIs(diag_60["feasible"], True)
        self.assertEqual(diag_60["effective_lookback"], 12)
        self.assertEqual(diag_60["median_segment_len"], 60.0)
        self.assertEqual(diag_60["p90_segment_len"], 60.0)
        self.assertEqual(diag_60["usable_windows"], 46)
        self.assertEqual(diag_60["reason"], "ok")

        # Single continuous series TOO SHORT to avoid clamping (12-step, lb=24 -> clamped lb=7, usable_windows=3 < 64)
        # MUST still fail closed!
        item_12_single = {
            "task_id": "cont_12",
            "values": rng.normal(size=(12, 3)),
            "columns": ["y0", "y1", "env0"],
            "spec": {"task": "cont_12", "targets": ["y0", "y1"], "horizons": [1, 2, 3]},
        }
        diag_12s = sf.check_sequence_panel_feasibility([item_12_single], lookback=24, horizons=(1, 2, 3))
        self.assertIs(diag_12s["feasible"], False)
        self.assertEqual(diag_12s["reason"], "short_segmented_panel")

    def test_worker_sequence_training_fails_fast_and_clamps_short_segmented_panels(self) -> None:
        it_short = _make_segmented_panel_item(
            "short_12d",
            n_segments=10,
            segment_len=12,
            barrier_len=3,
            horizons=(1, 2, 3),
        )
        # Neural sequence trainers MUST fail fast with structured 'short_segmented_panel' before GPU epochs!
        for tr in ("patchtst_revin", "dlinear_revin", "itransformer_revin", "mirnn_masked", "nsm_ude_pulse"):
            with self.subTest(trainer=tr), self.assertRaises(ValueError) as ctx:
                wm._fit_sequence_estimator(
                    tr,
                    it_short["values"],
                    it_short["spec"],
                    device="cpu",
                    config={"lookback": 24, "epochs": 5},
                    seed=0,
                    segment_id=it_short["segment_id"],
                )
            msg = str(ctx.exception)
            self.assertIn("short_segmented_panel", msg)
            self.assertIn("p90_segment_len=12.0", msg)
            self.assertIn("usable_windows=30", msg)

        # builtin_ridge_mlp also enforces when enforce_panel_feasibility=True
        with self.assertRaises(ValueError) as ctx_b:
            wm._fit_sequence_estimator(
                "builtin_ridge_mlp",
                it_short["values"],
                it_short["spec"],
                device="cpu",
                config={"lookback": 24, "enforce_panel_feasibility": True},
                seed=0,
                segment_id=it_short["segment_id"],
            )
        self.assertIn("short_segmented_panel", str(ctx_b.exception))

        # 30-segment 12-day panel (usable_windows=90 >= 64) clamps lookback from 24 -> 7 cleanly!
        it_many = _make_segmented_panel_item(
            "many_12d",
            n_segments=30,
            segment_len=12,
            barrier_len=3,
            horizons=(1, 2, 3),
        )
        entry = wm._fit_sequence_estimator(
            "builtin_ridge_mlp",
            it_many["values"],
            it_many["spec"],
            device="cpu",
            config={"lookback": 24},
            seed=0,
            segment_id=it_many["segment_id"],
        )
        self.assertEqual(entry["model"].lookback, 7)
        self.assertEqual(entry["metrics"]["lookback_clamped"], 1.0)
        self.assertEqual(entry["metrics"]["p90_segment_len"], 12.0)
        self.assertEqual(entry["metrics"]["usable_windows"], 90.0)


if __name__ == "__main__":
    unittest.main()
