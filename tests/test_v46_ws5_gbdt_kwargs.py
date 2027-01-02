"""V46 WS-5 regression tests for RC-13 (NEW-ZHI-1): EcoGym metadata kwargs isolation for third-party estimators.

Root cause reproduced & verified:
In live run ``v45_d06a941_mc2_mode_b_gpu_c8_pjlab #971``, calling
``train_standalone_model(trainer="lightgbm", config={"action_policy": ...})`` crashed with::

    TypeError: Unknown type of parameter:action_policy, got:dict

because ``evolver.py`` and ``broker.py`` inject 17+ EcoGym control/schema/policy keys into
``config``, ``worker_main.py`` previously stripped only 3 keys, and ``_filter_init_kwargs``
returned ``dict(desired)`` unfiltered whenever an estimator's ``__init__`` declared ``**kwargs``
(which both ``LGBMRegressor`` and ``XGBRegressor`` do).
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from scripts.build_colab_release import validate_core_purity

from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import cache as cache_mod
from ecogym.episodes.models import tabular_features as tf_mod
from ecogym.episodes.models import worker_main as wm

REPO_ROOT = Path(__file__).resolve().parents[1]

# Legitimate scalar / vector parameter names accepted by each realistic stub estimator.
_LGBM_ALLOWED_KEYS: frozenset[str] = frozenset({
    "boosting_type",
    "num_leaves",
    "max_depth",
    "learning_rate",
    "n_estimators",
    "subsample_for_bin",
    "objective",
    "class_weight",
    "min_split_gain",
    "min_child_weight",
    "min_child_samples",
    "subsample",
    "subsample_freq",
    "colsample_bytree",
    "reg_alpha",
    "reg_lambda",
    "random_state",
    "n_jobs",
    "importance_type",
    "verbosity",
    "verbose",
    "monotone_constraints",
    "monotone_constraints_method",
    "monotone_penalty",
    "interaction_constraints",
    "extra_trees",
    "max_bin",
    "path_smooth",
    "device",
    "device_type",
    "force_col_wise",
    "categorical_feature",
})

_XGB_ALLOWED_KEYS: frozenset[str] = frozenset({
    "objective",
    "n_estimators",
    "learning_rate",
    "max_depth",
    "max_leaves",
    "max_bin",
    "min_child_weight",
    "subsample",
    "colsample_bytree",
    "reg_alpha",
    "reg_lambda",
    "gamma",
    "random_state",
    "n_jobs",
    "verbosity",
    "early_stopping_rounds",
    "tree_method",
    "device",
    "monotone_constraints",
    "interaction_constraints",
    "eval_metric",
    "feature_weights",
    "feature_types",
})

_CATBOOST_ALLOWED_KEYS: frozenset[str] = frozenset({
    "iterations",
    "learning_rate",
    "depth",
    "l2_leaf_reg",
    "random_seed",
    "random_state",
    "verbose",
    "thread_count",
    "loss_function",
    "eval_metric",
    "monotone_constraints",
    "cat_features",
    "subsample",
    "rsm",
})


def _emulate_lgbm_param_dict_to_str(params: dict[str, Any]) -> None:
    """Emulate LightGBM's C++ ``param_dict_to_str`` type validation on all parameter values."""

    for k, v in params.items():
        if v is None or isinstance(v, (bool, int, float, str, np.bool_, np.integer, np.floating)):
            continue
        if isinstance(v, (list, tuple)):
            for item in v:
                if not isinstance(item, (bool, int, float, str, np.bool_, np.integer, np.floating)):
                    raise TypeError(f"Unknown type of parameter:{k}, got:{type(item).__name__}")
            continue
        raise TypeError(f"Unknown type of parameter:{k}, got:{type(v).__name__}")


def _make_monotone_linear_weights(
    x: np.ndarray,
    y: np.ndarray,
    monotone_constraints: Any,
) -> tuple[np.ndarray, float]:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    n_f = int(x_arr.shape[1])
    x_aug = np.column_stack([x_arr, np.ones(x_arr.shape[0], dtype=np.float64)])
    reg = np.eye(n_f + 1, dtype=np.float64) * 1e-3
    reg[-1, -1] = 0.0
    sol = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y_arr)
    w = sol[:n_f].copy()
    b = float(sol[n_f])
    if monotone_constraints is not None:
        mc = [int(c) for c in monotone_constraints]
        for j in range(min(n_f, len(mc))):
            if mc[j] > 0:
                w[j] = max(abs(w[j]), 0.15)
            elif mc[j] < 0:
                w[j] = -max(abs(w[j]), 0.15)
    return w, b


def _make_strict_gbdt_stubs(
    recorded: list[dict[str, Any]],
) -> dict[str, types.ModuleType]:
    """Build realistic ``**kwargs``-accepting LightGBM/XGBoost/CatBoost stubs that crash on EcoGym meta keys."""

    def _save_json(path: str, w: np.ndarray, b: float) -> None:
        Path(path).write_text(json.dumps({"w": w.tolist(), "b": b}), encoding="utf-8")

    def _load_json(path: str) -> tuple[np.ndarray, float]:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return np.asarray(d["w"], dtype=np.float64), float(d["b"])

    class _LGBBooster:
        def __init__(
            self,
            *,
            model_file: str | None = None,
            w: np.ndarray | None = None,
            b: float = 0.0,
        ) -> None:
            if model_file is not None:
                self._w, self._b = _load_json(model_file)
            else:
                self._w = np.zeros(1, dtype=np.float64) if w is None else w.copy()
                self._b = float(b)

        def save_model(self, path: str) -> None:
            _save_json(path, self._w, self._b)

        def predict(self, x: np.ndarray) -> np.ndarray:
            x_arr = np.asarray(x, dtype=np.float64)
            return x_arr @ self._w + self._b

    class _RealisticLGBMRegressor:
        """Matches real ``lightgbm.LGBMRegressor.__init__(..., **kwargs)`` + C++ param validation."""

        def __init__(
            self,
            *,
            boosting_type: str = "gbdt",
            num_leaves: int = 31,
            max_depth: int = -1,
            learning_rate: float = 0.1,
            n_estimators: int = 100,
            subsample_for_bin: int = 200000,
            objective: Any = None,
            class_weight: Any = None,
            min_split_gain: float = 0.0,
            min_child_weight: float = 1e-3,
            min_child_samples: int = 20,
            subsample: float = 1.0,
            subsample_freq: int = 0,
            colsample_bytree: float = 1.0,
            reg_alpha: float = 0.0,
            reg_lambda: float = 0.0,
            random_state: Any = None,
            n_jobs: Any = None,
            importance_type: str = "split",
            **kwargs: Any,
        ) -> None:
            self._explicit = {
                "boosting_type": boosting_type,
                "num_leaves": num_leaves,
                "max_depth": max_depth,
                "learning_rate": learning_rate,
                "n_estimators": n_estimators,
                "subsample_for_bin": subsample_for_bin,
                "objective": objective,
                "class_weight": class_weight,
                "min_split_gain": min_split_gain,
                "min_child_weight": min_child_weight,
                "min_child_samples": min_child_samples,
                "subsample": subsample,
                "subsample_freq": subsample_freq,
                "colsample_bytree": colsample_bytree,
                "reg_alpha": reg_alpha,
                "reg_lambda": reg_lambda,
                "random_state": random_state,
                "n_jobs": n_jobs,
                "importance_type": importance_type,
            }
            self._other_params = dict(kwargs)
            self._all_params = {**self._explicit, **self._other_params}
            self.best_iteration_ = 0
            self._w = np.zeros(1, dtype=np.float64)
            self._b = 0.0
            self.booster_: _LGBBooster | None = None

        def fit(self, x: np.ndarray, y: np.ndarray, **fit_kw: Any) -> _RealisticLGBMRegressor:
            # 1) Exact real LightGBM C++ param_dict_to_str type check (reproduces #971 verbatim!)
            _emulate_lgbm_param_dict_to_str(self._other_params)
            # 2) Strict rejection of ANY unexpected EcoGym metadata key (even scalar ones!)
            unexpected = sorted(set(self._other_params) - _LGBM_ALLOWED_KEYS)
            if unexpected:
                bad_k = unexpected[0]
                bad_v = self._other_params[bad_k]
                raise TypeError(f"Unknown type of parameter:{bad_k}, got:{type(bad_v).__name__}")
            is_probe = bool(fit_kw.get("eval_set"))
            recorded.append({
                "trainer": "lightgbm",
                "is_probe": is_probe,
                "params": dict(self._all_params),
                "other_params": dict(self._other_params),
            })
            self._w, self._b = _make_monotone_linear_weights(
                x, y, self._other_params.get("monotone_constraints")
            )
            if is_probe:
                self.best_iteration_ = 20
            self.booster_ = _LGBBooster(w=self._w, b=self._b)
            return self

        def predict(self, x: np.ndarray) -> np.ndarray:
            return np.asarray(x, dtype=np.float64) @ self._w + self._b

    class _RealisticXGBModel:
        def __init__(
            self,
            max_depth: int | None = None,
            learning_rate: float | None = None,
            n_estimators: int | None = None,
            verbosity: int | None = None,
            objective: Any = None,
            monotone_constraints: Any = None,
            early_stopping_rounds: int | None = None,
            **kwargs: Any,
        ) -> None:
            self._params = {
                "max_depth": max_depth,
                "learning_rate": learning_rate,
                "n_estimators": n_estimators,
                "verbosity": verbosity,
                "objective": objective,
                "monotone_constraints": monotone_constraints,
                "early_stopping_rounds": early_stopping_rounds,
                **kwargs,
            }
            self._extra_kwargs = dict(kwargs)
            self.best_iteration: int | None = None
            self._w = np.zeros(1, dtype=np.float64)
            self._b = 0.0

        def fit(self, x: np.ndarray, y: np.ndarray, **fit_kw: Any) -> _RealisticXGBModel:
            _emulate_lgbm_param_dict_to_str(self._extra_kwargs)
            unexpected = sorted(set(self._params) - _XGB_ALLOWED_KEYS)
            if unexpected:
                bad_k = unexpected[0]
                bad_v = self._params[bad_k]
                raise TypeError(f"Unknown type of parameter:{bad_k}, got:{type(bad_v).__name__}")
            is_probe = bool(fit_kw.get("eval_set"))
            recorded.append({
                "trainer": "xgboost",
                "is_probe": is_probe,
                "params": dict(self._params),
                "other_params": dict(self._extra_kwargs),
            })
            self._w, self._b = _make_monotone_linear_weights(x, y, self._params.get("monotone_constraints"))
            if is_probe:
                self.best_iteration = 19  # 0-indexed -> best_it = 20
            return self

        def predict(self, x: np.ndarray) -> np.ndarray:
            return np.asarray(x, dtype=np.float64) @ self._w + self._b

        def save_model(self, path: str) -> None:
            _save_json(path, self._w, self._b)

        def load_model(self, path: str) -> None:
            self._w, self._b = _load_json(path)

    class _RealisticXGBRegressor(_RealisticXGBModel):
        """Matches real ``xgboost>=2.0`` subclass signature ``(*, objective=..., **kwargs)``."""

        def __init__(self, *, objective: Any = "reg:squarederror", **kwargs: Any) -> None:
            super().__init__(objective=objective, **kwargs)

    class _RealisticCatBoostRegressor:
        """``**kwargs``-accepting strict CatBoost stub rejecting any unexpected parameter."""

        def __init__(self, **kwargs: Any) -> None:
            self._params = dict(kwargs)
            self._best_it: int | None = None
            self._w = np.zeros(1, dtype=np.float64)
            self._b = 0.0

        def fit(self, x: np.ndarray, y: np.ndarray, **fit_kw: Any) -> _RealisticCatBoostRegressor:
            _emulate_lgbm_param_dict_to_str(self._params)
            unexpected = sorted(set(self._params) - _CATBOOST_ALLOWED_KEYS)
            if unexpected:
                bad_k = unexpected[0]
                bad_v = self._params[bad_k]
                raise TypeError(f"Unknown type of parameter:{bad_k}, got:{type(bad_v).__name__}")
            is_probe = fit_kw.get("eval_set") is not None
            recorded.append({
                "trainer": "catboost",
                "is_probe": is_probe,
                "params": dict(self._params),
                "other_params": dict(self._params),
            })
            self._w, self._b = _make_monotone_linear_weights(x, y, self._params.get("monotone_constraints"))
            if is_probe:
                self._best_it = 19
            return self

        def get_best_iteration(self) -> int | None:
            return self._best_it

        def predict(self, x: np.ndarray) -> np.ndarray:
            return np.asarray(x, dtype=np.float64) @ self._w + self._b

        def save_model(self, path: str, format: str = "cbm") -> None:
            del format
            _save_json(path, self._w, self._b)

        def load_model(self, path: str, format: str = "cbm") -> None:
            del format
            self._w, self._b = _load_json(path)

    lgb_mod = types.ModuleType("lightgbm")
    lgb_mod.LGBMRegressor = _RealisticLGBMRegressor  # type: ignore[attr-defined]
    lgb_mod.Booster = _LGBBooster  # type: ignore[attr-defined]
    lgb_mod.early_stopping = lambda n, verbose=False: ("early_stopping", n, verbose)  # type: ignore[attr-defined]

    xgb_mod = types.ModuleType("xgboost")
    xgb_mod.XGBRegressor = _RealisticXGBRegressor  # type: ignore[attr-defined]

    cb_mod = types.ModuleType("catboost")
    cb_mod.CatBoostRegressor = _RealisticCatBoostRegressor  # type: ignore[attr-defined]

    return {"lightgbm": lgb_mod, "xgboost": xgb_mod, "catboost": cb_mod}


def _make_synthetic_prefix_items(n_rows: int = 96, seed: int = 42) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    items: list[dict[str, Any]] = []
    for t_idx, tid in enumerate(("task_alpha", "task_beta")):
        t = np.arange(n_rows, dtype=np.float64)
        act = rng.uniform(0.0, 1.0, size=n_rows)
        env = np.sin(2.0 * np.pi * t / 24.0)
        y0 = 10.0 - 2.0 * act + 0.8 * env + 0.05 * rng.normal(size=n_rows) + float(t_idx)
        y1 = 5.0 - 1.5 * act - 0.4 * env + 0.05 * rng.normal(size=n_rows)
        values = np.column_stack([y0, y1, act, env])
        # Build known-future array (T, max_h=2, 2) for [act, env]
        fut = np.zeros((n_rows, 2, 2), dtype=np.float64)
        for h_i in range(2):
            fut[:, h_i, 0] = np.roll(act, -(h_i + 1))
            fut[:, h_i, 1] = np.roll(env, -(h_i + 1))
        items.append({
            "task_id": tid,
            "stage": "calibration_fit_prefix",
            "values": values,
            "columns": ["y0", "y1", "act0", "env0"],
            "fit_future": fut,
            "future_columns": ["act0", "env0"],
            "segment_id": np.zeros(n_rows, dtype=np.int64),
            "spec": {
                "targets": ["y0", "y1"],
                "horizons": [1, 2],
                "step": "1h",
                "season_steps": 24,
                "columns": [
                    {"name": "y0", "role": "target"},
                    {"name": "y1", "role": "target"},
                    {"name": "act0", "role": "action"},
                    {"name": "env0", "role": "environment"},
                ],
                "known_future_columns": ["act0", "env0"],
                "known_future_specs": [
                    {"name": "act0", "role": "action"},
                    {"name": "env0", "role": "environment"},
                ],
            },
        })
    return items


class TestV46WS5GBDTKwargsIsolation(unittest.TestCase):
    """Comprehensive tests for RC-13 (NEW-ZHI-1) EcoGym metadata stripping & hardened kwargs filtering."""

    def test_01_reproduces_exact_971_crash_without_filter_and_passes_with_fix(self) -> None:
        recorded: list[dict[str, Any]] = []
        stubs = _make_strict_gbdt_stubs(recorded)
        lgb_cls = stubs["lightgbm"].LGBMRegressor
        xgb_cls = stubs["xgboost"].XGBRegressor

        rng = np.random.default_rng(7)
        x = rng.normal(size=(120, 4))
        y = 1.5 * x[:, 0] - 2.0 * x[:, 1] + 0.1 * rng.normal(size=120)

        # Exact #971 live payload: action_policy dict + control_blind + RC-8 auto_action_monotonicity
        crash_cfg: dict[str, Any] = {
            "action_policy": {"*": {"ctrl_event": "negative"}},
            "control_blind": False,
            "auto_action_monotonicity": True,
            "split_indices": {"train": [0, 1, 2], "val": [3, 4]},
            "spec": {"targets": ["y0"], "horizons": [1]},
        }

        # 1) Without EcoGym filtering (reproducing pre-fix VAR_KEYWORD passthrough), BOTH LGBM & XGB crash!
        with self.assertRaises(TypeError) as ctx_lgb:
            lgb_cls(**crash_cfg).fit(x, y)
        self.assertEqual(str(ctx_lgb.exception), "Unknown type of parameter:action_policy, got:dict")

        with self.assertRaises(TypeError) as ctx_xgb:
            xgb_cls(**crash_cfg).fit(x, y)
        self.assertEqual(str(ctx_xgb.exception), "Unknown type of parameter:action_policy, got:dict")

        # 2) With RC-13 fix, both _fit_tabular_estimator and _save_standalone_artifact succeed cleanly!
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, stubs):
            for trainer in ("lightgbm", "xgboost", "catboost"):
                recorded.clear()
                res = wm._save_standalone_artifact(
                    trainer,
                    "tabular_regressor",
                    {"X_train": x, "y_train": y},
                    Path(tmp) / f"repro_{trainer}",
                    device="cpu",
                    config=crash_cfg,
                    seed=11,
                )
                self.assertEqual(res["backend"], trainer)
                # Both probe_fit (early stopping) and final fit ran cleanly with ZERO leaked meta keys!
                self.assertEqual(len(recorded), 2, f"expected probe + final fit for {trainer}, got {recorded}")
                self.assertTrue(recorded[0]["is_probe"])
                self.assertFalse(recorded[1]["is_probe"])
                for rec in recorded:
                    for forbidden in (
                        "action_policy",
                        "control_blind",
                        "auto_action_monotonicity",
                        "split_indices",
                        "spec",
                    ):
                        self.assertNotIn(forbidden, rec["params"])
                # Early-stopping probe wasn't silently swallowed -> n_estimators/iterations tightened to 22!
                iter_key = "iterations" if trainer == "catboost" else "n_estimators"
                self.assertEqual(recorded[1]["params"][iter_key], 22)
                # Original EcoGym config keys remain preserved on returned manifest config for provenance
                self.assertEqual(res["config"]["action_policy"], crash_cfg["action_policy"])
                self.assertIs(res["config"]["auto_action_monotonicity"], True)
                self.assertIs(res["config"]["control_blind"], False)

    def test_02_full_evolver_broker_meta_key_matrix_preserves_monotonicity_and_valid_gbdt_kwargs(self) -> None:
        items = _make_synthetic_prefix_items(n_rows=96, seed=19)
        pol = {"*": {"act0": "negative"}}
        x_tr, y_tr, fschema = tf_mod.build_tabular_train_dataset(items, action_policy=pol)
        act_cols = sorted(int(k) for k in fschema["per_target_monotone_signs"]["y0"])
        self.assertGreater(len(act_cols), 0)

        # Every EcoGym metadata/control/schema/orchestration key injected by evolver.py + broker.py + worker_main.py
        full_ecogym_cfg: dict[str, Any] = {
            "action_policy": pol,
            "control_mask": {},
            "auto_action_monotonicity": True,
            "control_blind": False,
            "control_blind_omitted_future": False,
            "action_policy_enforced": True,
            "compiled_policy_proof": {"enforced": True},
            "target_onehot_names": list(fschema["target_onehot_names"]),
            "target_onehot_indices": list(fschema["target_onehot_indices"]),
            "shared_targets": list(fschema["shared_targets"]),
            "trained_targets": list(fschema["trained_targets"]),
            "slot_future_names": ["act0", "env0"],
            "future_channel_metadata": [{"name": "act0", "role": "action"}],
            "sequence_action_monotonicity": [[-1, 0]],
            "sequence_action_policy_compilable": True,
            "per_target_masked_indices": {},
            "per_target_monotone_signs": dict(fschema["per_target_monotone_signs"]),
            "regime_step": "1h",
            "regime_keys": ["1h:h1_2"],
            "regime_summary": [{"regime_key": "1h:h1_2", "step": "1h", "horizons": [1, 2]}],
            "heterogeneous_regimes": False,
            "series_slices": list(fschema["series_slices"]),
            "split_indices": {"train": [0, 1], "val": [2, 3]},
            "spec": dict(items[0]["spec"]),
            "feature_schema": dict(fschema),
            "early_stopping": True,
            "embargo": 2,
            "val_fraction": 0.2,
            "max_seconds": 45.0,
            "time_budget_seconds": 45.0,
            "refit_full": True,
            "use_cosine_lr": True,
            "seed": 5,
            "epochs": 40,
            "k_ensemble": 4,
            "hidden_dim": 64,
            "n_blocks": 2,
            "patience": 8,
            "lr": 1e-3,
            "weight_decay": 1e-3,
            "unknown_future_dict": {"nested": [1, 2, 3]},
            "unknown_future_list": [{"a": 1}],
            # Legitimate GBDT hyperparameters that MUST pass through cleanly!
            "learning_rate": 0.07,
        }

        per_trainer_extra: dict[str, dict[str, Any]] = {
            "lightgbm": {"n_estimators": 80, "num_leaves": 11, "reg_lambda": 4.0, "extra_trees": True},
            "xgboost": {"n_estimators": 80, "max_depth": 3, "gamma": 0.2, "tree_method": "hist"},
            "catboost": {"iterations": 80, "depth": 4, "l2_leaf_reg": 6.5},
        }

        recorded: list[dict[str, Any]] = []
        stubs = _make_strict_gbdt_stubs(recorded)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, stubs):
            for trainer, extra_kw in per_trainer_extra.items():
                recorded.clear()
                wm._ARTIFACT_MODEL_LRU.clear()
                cfg_in = {**full_ecogym_cfg, **extra_kw}
                cfg_snapshot = dict(cfg_in)
                res = wm._save_standalone_artifact(
                    trainer,
                    "tabular_regressor",
                    {"X_train": x_tr, "y_train": y_tr},
                    Path(tmp) / f"full_{trainer}",
                    device="cpu",
                    config=cfg_in,
                    seed=5,
                )
                # Caller config must never be mutated
                self.assertEqual(set(cfg_in.keys()), set(cfg_snapshot.keys()))
                # Truthful CompiledPolicyProof certification intact
                self.assertIs(res["action_policy_enforced"], True, res)
                self.assertIs(res["compiled_policy_proof"]["enforced"], True, res)
                self.assertEqual(res["compiled_policy_proof"]["mechanism"], "monotone_constraints")
                # Probe + final fit both succeeded without leaking ANY EcoGym metadata key
                self.assertEqual(len(recorded), 2)
                final_params = recorded[1]["params"]
                for mk in wm._ECOGYM_NON_PYTABKIT_STRIP_KEYS:
                    self.assertNotIn(mk, final_params, f"{trainer} leaked meta key {mk!r}")
                self.assertNotIn("unknown_future_dict", final_params)
                self.assertNotIn("unknown_future_list", final_params)
                # Legitimate GBDT kwargs & compiled monotone_constraints preserved!
                self.assertAlmostEqual(float(final_params["learning_rate"]), 0.07)
                if trainer == "lightgbm":
                    self.assertEqual(final_params["num_leaves"], 11)
                    self.assertAlmostEqual(float(final_params["reg_lambda"]), 4.0)
                    self.assertIs(final_params["extra_trees"], True)
                    self.assertIsInstance(final_params["monotone_constraints"], list)
                elif trainer == "xgboost":
                    self.assertEqual(final_params["max_depth"], 3)
                    self.assertAlmostEqual(float(final_params["gamma"]), 0.2)
                    self.assertEqual(final_params["tree_method"], "hist")
                    self.assertIsInstance(final_params["monotone_constraints"], tuple)
                else:
                    self.assertEqual(final_params["depth"], 4)
                    self.assertAlmostEqual(float(final_params["l2_leaf_reg"]), 6.5)
                    self.assertIsInstance(final_params["monotone_constraints"], list)

                mc = final_params["monotone_constraints"]
                self.assertEqual(len(mc), x_tr.shape[1])
                for j in range(x_tr.shape[1]):
                    self.assertEqual(mc[j], -1 if j in act_cols else 0)

                # Round-trip artifact inference strictly obeys negative action monotonicity
                manifest = {
                    "kind": "tabular_regressor",
                    "trainer": trainer,
                    "config": res["config"],
                    "feature_schema": fschema,
                }
                it0 = items[0]
                base_fut = it0["fit_future"][60].copy()
                pert_fut = base_fut.copy()
                pert_fut[:, 0] += 3.0  # increase act0
                p0, _ = wm._predict_from_artifact(
                    Path(res["weights_path"]),
                    manifest,
                    {"history_tail": it0["values"][:61], "future": base_fut},
                    device="cpu",
                    spec=it0["spec"],
                    history_columns=it0["columns"],
                    future_columns=it0["future_columns"],
                )
                p1, _ = wm._predict_from_artifact(
                    Path(res["weights_path"]),
                    manifest,
                    {"history_tail": it0["values"][:61], "future": pert_fut},
                    device="cpu",
                    spec=it0["spec"],
                    history_columns=it0["columns"],
                    future_columns=it0["future_columns"],
                )
                self.assertLessEqual(float(np.max(p1["forecasts"] - p0["forecasts"])), -1e-6)

    def test_03_rc8_auto_action_monotonicity_via_broker_train_standalone_end_to_end(self) -> None:
        """Exercise real broker.py:9116-9146 metadata injection -> worker_main -> ArtifactStore."""

        items = _make_synthetic_prefix_items(n_rows=84, seed=23)
        pol = {"*": {"act0": "negative"}}
        x_tr, y_tr, fschema = tf_mod.build_tabular_train_dataset(items, action_policy=pol)
        recorded: list[dict[str, Any]] = []
        stubs = _make_strict_gbdt_stubs(recorded)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, stubs):
            root = Path(tmp)
            cache = cache_mod.ModelCache(root / "cache")
            art_store = artifacts_mod.ArtifactStore(root / "artifacts")
            broker = broker_mod.ModelBroker(
                cache=cache,
                artifacts=art_store,
                device="cpu",
            )

            def _inproc_worker_call(
                op: str,
                payload: dict[str, Any],
                in_arrays: dict[str, np.ndarray],
                **_kw: Any,
            ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
                self.assertEqual(op, "train_standalone")
                res = wm._save_standalone_artifact(
                    str(payload["trainer"]),
                    str(payload.get("kind") or "tabular_regressor"),
                    in_arrays,
                    Path(payload["output_dir"]),
                    device="cpu",
                    config=payload.get("config") or {},
                    seed=int(payload.get("seed", 0)),
                    spec=payload.get("spec"),
                    series_slices=payload.get("series_slices"),
                )
                return res, {}

            with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_inproc_worker_call):
                for trainer in ("lightgbm", "xgboost"):
                    recorded.clear()
                    man = broker.train_standalone(
                        name=f"rc8_{trainer}_v1",
                        kind="tabular_regressor",
                        trainer=trainer,
                        train_data={"X_train": x_tr, "y_train": y_tr, "spec": items[0]["spec"]},
                        feature_schema=fschema,
                        config={
                            "auto_action_monotonicity": True,
                            "val_fraction": 0.2,
                            "max_seconds": 30.0,
                            "seed": 3,
                            "n_estimators": 50,
                        },
                        control_blind=False,
                        action_policy=pol,
                        train_tasks=["task_alpha", "task_beta"],
                        seed=3,
                        device="cpu",
                    )
                    self.assertIs(man["action_policy_enforced"], True, man)
                    self.assertIs(man["compiled_policy_proof"]["enforced"], True, man)
                    self.assertEqual(man["config"]["action_policy"], pol)
                    self.assertIs(man["config"]["auto_action_monotonicity"], True)
                    self.assertEqual(len(recorded), 2)
                    for rec in recorded:
                        self.assertNotIn("action_policy", rec["params"])
                        self.assertNotIn("auto_action_monotonicity", rec["params"])
                        self.assertNotIn("control_blind", rec["params"])
                        self.assertNotIn("per_target_monotone_signs", rec["params"])
                        self.assertNotIn("target_onehot_names", rec["params"])
                        self.assertNotIn("trained_targets", rec["params"])
                        self.assertIn("monotone_constraints", rec["params"])

    def test_04_filter_init_kwargs_hardening_var_keyword_mro_and_non_scalar_guard(self) -> None:
        class _BaseWithExplicit:
            def __init__(self, explicit_cfg: Any = None, max_depth: int = 4, **kwargs: Any) -> None:
                del explicit_cfg, max_depth, kwargs

        class _SubVarKw(_BaseWithExplicit):
            def __init__(self, *, objective: Any = "mse", **kwargs: Any) -> None:
                super().__init__(**kwargs)
                del objective

        class _StrictNoVarKw:
            def __init__(self, n_estimators: int = 100, monotone_constraints: Any = None) -> None:
                del n_estimators, monotone_constraints

        class _FactoryNoCustomInit:
            @classmethod
            def create(cls, version: str, **kwargs: Any) -> Any:
                return version, kwargs

        custom_obj = object()
        custom_fn = lambda y_true, y_pred: (y_true, y_pred)  # noqa: E731
        desired: dict[str, Any] = {
            # Explicit named params on subclass & MRO parent (including non-scalar!)
            "objective": custom_fn,
            "explicit_cfg": {"allowed_explicit": True},
            "max_depth": 6,
            # Scalar kwargs passed via **kwargs
            "n_estimators": 120,
            "extra_trees": True,
            "gamma": 0.1,
            "device": "cpu",
            "none_val": None,
            # EcoGym reserved metadata keys (both non-scalar AND scalar!)
            "action_policy": {"*": {"u": "negative"}},
            "auto_action_monotonicity": True,
            "control_blind": False,
            "regime_step": "1d",
            "split_indices": [0, 1, 2],
            "spec": {"targets": ["y0"]},
            "seed": 7,
            # Unexpected non-scalar values under unknown keys
            "unexpected_dict": {"k": "v"},
            "unexpected_nested_list": [{"x": 1}],
            "unexpected_list": [1, 2, 3],
            "unexpected_set": {1, 2},
            "unexpected_array": np.array([1.0, 2.0]),
            "unexpected_obj": custom_obj,
            # Allowlisted non-scalar estimator kwargs
            "monotone_constraints": (-1, 0, 1),
            "interaction_constraints": [[0, 1], [2]],
            "hidden_sizes": [128, 128],
            "cat_features": [0, 2],
            "eval_metric": ["rmse", "mae"],
        }

        # 1) Subclass with **kwargs + MRO parent explicit params
        out_sub = wm._filter_init_kwargs(_SubVarKw, desired)
        self.assertIs(out_sub["objective"], custom_fn)
        self.assertEqual(out_sub["explicit_cfg"], {"allowed_explicit": True})
        self.assertEqual(out_sub["max_depth"], 6)
        self.assertEqual(out_sub["n_estimators"], 120)
        self.assertIs(out_sub["extra_trees"], True)
        self.assertIsNone(out_sub["none_val"])
        self.assertEqual(out_sub["monotone_constraints"], (-1, 0, 1))
        self.assertEqual(out_sub["interaction_constraints"], [[0, 1], [2]])
        self.assertEqual(out_sub["hidden_sizes"], [128, 128])
        self.assertEqual(out_sub["cat_features"], [0, 2])
        self.assertEqual(out_sub["eval_metric"], ["rmse", "mae"])
        for dropped in (
            "action_policy",
            "auto_action_monotonicity",
            "control_blind",
            "regime_step",
            "split_indices",
            "spec",
            "seed",
            "unexpected_dict",
            "unexpected_nested_list",
            "unexpected_list",
            "unexpected_set",
            "unexpected_array",
            "unexpected_obj",
        ):
            self.assertNotIn(dropped, out_sub, f"{dropped!r} must be filtered out")

        # 2) Malformed non-scalar values under allowlisted keys are ALSO rejected!
        malformed_out = wm._filter_init_kwargs(
            _SubVarKw,
            {
                "monotone_constraints": {"*": {"u": "negative"}},  # nested dict, NOT flat str->int!
                "hidden_sizes": [True, False],  # bools rejected
                "interaction_constraints": [{"bad": 1}],  # dicts rejected
                "cat_features": [{"bad": 1}],  # nested dict rejected
            },
        )
        self.assertEqual(malformed_out, {})

        # Flat str->int monotone_constraints dict (XGBoost/CatBoost feature-named) is accepted
        flat_mc = wm._filter_init_kwargs(_SubVarKw, {"monotone_constraints": {"f0": -1, "f1": 1}})
        self.assertEqual(flat_mc, {"monotone_constraints": {"f0": -1, "f1": 1}})

        # 3) Strict class without **kwargs
        out_strict = wm._filter_init_kwargs(_StrictNoVarKw, desired)
        self.assertEqual(set(out_strict.keys()), {"n_estimators", "monotone_constraints"})

        # 4) Factory with **kwargs whose cls.__init__ is object.__init__ still strips meta & non-scalars!
        out_fac = wm._filter_factory_kwargs(_FactoryNoCustomInit.create, _FactoryNoCustomInit, desired)
        self.assertNotIn("action_policy", out_fac)
        self.assertNotIn("auto_action_monotonicity", out_fac)
        self.assertNotIn("unexpected_dict", out_fac)
        self.assertNotIn("unexpected_obj", out_fac)
        self.assertEqual(out_fac["n_estimators"], 120)
        self.assertEqual(out_fac["monotone_constraints"], (-1, 0, 1))

        # 5) Uninspectable callable fallback (inspect.signature raises ValueError) still enforces guards!
        with mock.patch("inspect.signature", side_effect=ValueError("no signature")):
            out_fb = wm._filter_callable_kwargs(lambda **kw: kw, desired)
        self.assertNotIn("action_policy", out_fb)
        self.assertNotIn("auto_action_monotonicity", out_fb)
        self.assertNotIn("unexpected_dict", out_fb)
        self.assertNotIn("unexpected_obj", out_fb)
        self.assertEqual(out_fb["n_estimators"], 120)
        self.assertEqual(out_fb["monotone_constraints"], (-1, 0, 1))

    def test_05_pytabkit_tabicl_tabpfn_and_builtin_ridge_mlp_strip_meta_and_preserve_policy(self) -> None:
        rng = np.random.default_rng(31)
        x = rng.normal(size=(80, 5))
        y = 1.2 * x[:, 0] - 0.9 * x[:, 1] + 0.1 * rng.normal(size=80)

        meta_polluted_cfg: dict[str, Any] = {
            "action_policy": {"*": {"u": "negative"}},
            "auto_action_monotonicity": True,
            "control_blind": True,
            "control_blind_omitted_future": True,
            "action_policy_enforced": True,
            "compiled_policy_proof": {"enforced": True},
            "regime_step": "1d",
            "regime_keys": ["1d:h1"],
            "regime_summary": [{"regime_key": "1d:h1"}],
            "heterogeneous_regimes": False,
            "trained_targets": ["y0"],
            "slot_future_names": ["u"],
            "future_channel_metadata": [{"name": "u", "role": "action"}],
            "sequence_action_monotonicity": [[-1]],
            "sequence_action_policy_compilable": True,
            "split_indices": {"train": [0, 1]},
            "spec": {"targets": ["y0"]},
            "seed": 9,
            "unknown_meta_dict": {"bad": 1},
        }

        # (a) Strict **kwargs PyTabKit RealMLP & TabM: strips all EcoGym meta keys, keeps translated + val_fraction
        allowed_realmlp = {
            "device", "verbosity", "random_state", "n_threads", "n_epochs",
            "max_time", "lr", "wd", "hidden_sizes", "batch_size", "val_fraction",
        }
        allowed_tabm = {
            "device", "verbosity", "random_state", "n_threads", "n_epochs",
            "max_time", "lr", "weight_decay", "d_block", "n_blocks", "tabm_k",
            "batch_size", "patience", "val_fraction",
        }
        seen_ptk: list[tuple[str, dict[str, Any]]] = []

        def _make_ptk_reg(name: str, allowed: set[str]) -> type:
            class _StrictPTK:
                def __init__(self, **kwargs: Any) -> None:
                    bad = sorted(set(kwargs) - allowed)
                    if bad:
                        raise TypeError(f"Unknown type of parameter:{bad[0]}, got:{type(kwargs[bad[0]]).__name__}")
                    seen_ptk.append((name, dict(kwargs)))
                    self._w = np.zeros(1, dtype=np.float64)

                def fit(self, x_f: np.ndarray, y_f: np.ndarray) -> _StrictPTK:
                    self._w = np.linalg.lstsq(x_f, y_f, rcond=None)[0]
                    return self

                def predict(self, x_p: np.ndarray) -> np.ndarray:
                    return x_p @ self._w

            return _StrictPTK

        fake_ptk = types.ModuleType("pytabkit")
        fake_ptk.RealMLP_TD_Regressor = _make_ptk_reg("realmlp", allowed_realmlp)  # type: ignore[attr-defined]
        fake_ptk.TabM_D_Regressor = _make_ptk_reg("tabm", allowed_tabm)  # type: ignore[attr-defined]

        ptk_cfg = {
            **meta_polluted_cfg,
            "epochs": 20,
            "max_seconds": 15.0,
            "hidden_dim": 64,
            "n_blocks": 2,
            "k_ensemble": 4,
            "patience": 7,
            "val_fraction": 0.2,
        }
        with mock.patch.dict(sys.modules, {"pytabkit": fake_ptk}):
            e_rm = wm._fit_tabular_estimator("realmlp", x, y, device="cpu", config=ptk_cfg, seed=0)
            e_tm = wm._fit_tabular_estimator("tabm", x, y, device="cpu", config=ptk_cfg, seed=0)
        self.assertEqual(e_rm["backend"], "pytabkit_realmlp:cpu")
        self.assertEqual(e_tm["backend"], "pytabkit_tabm:cpu")
        rm_kw = dict(seen_ptk)[("realmlp")]
        tm_kw = dict(seen_ptk)[("tabm")]
        self.assertEqual(rm_kw["hidden_sizes"], [64, 64])
        self.assertEqual(rm_kw["val_fraction"], 0.2)
        self.assertNotIn("patience", rm_kw)
        self.assertEqual(tm_kw["d_block"], 64)
        self.assertEqual(tm_kw["tabm_k"], 4)
        self.assertEqual(tm_kw["patience"], 7)
        self.assertEqual(tm_kw["val_fraction"], 0.2)

        # (b) TabM WITH per-target structural policy still routes to native _fit_pytorch_tabm with policy intact!
        captured_native_cfg: list[dict[str, Any]] = []

        def _fake_fit_pytorch_tabm(
            _x: np.ndarray,
            _y: np.ndarray,
            *,
            device: str,
            seed: int,
            config: dict[str, Any],
            **_kw: Any,
        ) -> dict[str, Any]:
            del seed
            captured_native_cfg.append(dict(config))
            return {"kind": "pytorch_tabm", "device": device, "metrics": {}}

        structural_cfg = {
            **meta_polluted_cfg,
            "target_onehot_names": ["y0", "y1"],
            "target_onehot_indices": [3, 4],
            "per_target_monotone_signs": {"y0": {"1": -1}, "y1": {"1": 1}},
        }
        with (
            mock.patch.dict(sys.modules, {"pytabkit": fake_ptk}),
            mock.patch.object(wm, "_fit_pytorch_tabm", side_effect=_fake_fit_pytorch_tabm),
        ):
            wm._fit_tabular_estimator("tabm", x, y, device="cpu", config=structural_cfg, seed=0)
        self.assertEqual(len(captured_native_cfg), 1)
        self.assertEqual(
            captured_native_cfg[0]["per_target_monotone_signs"],
            structural_cfg["per_target_monotone_signs"],
        )
        self.assertEqual(captured_native_cfg[0]["target_onehot_indices"], [3, 4])

        # (c) **kwargs-accepting TabICLRegressor & TabPFNRegressor receive ZERO EcoGym meta keys!
        tabicl_allowed = {"device", "random_state", "verbose", "kv_cache", "n_estimators"}
        tabpfn_allowed = {"device", "random_state", "ignore_pretraining_limits", "fit_mode", "n_estimators"}

        class _StrictTabICL:
            def __init__(self, **kwargs: Any) -> None:
                bad = sorted(set(kwargs) - tabicl_allowed)
                if bad:
                    raise TypeError(f"Unknown type of parameter:{bad[0]}, got:{type(kwargs[bad[0]]).__name__}")
                self._m = 0.0

            def fit(self, _x: np.ndarray, y_f: np.ndarray) -> _StrictTabICL:
                self._m = float(np.mean(y_f))
                return self

            def predict(self, x_p: np.ndarray) -> np.ndarray:
                return np.full(x_p.shape[0], self._m, dtype=np.float32)

        class _StrictTabPFN:
            def __init__(self, **kwargs: Any) -> None:
                bad = sorted(set(kwargs) - tabpfn_allowed)
                if bad:
                    raise TypeError(f"Unknown type of parameter:{bad[0]}, got:{type(kwargs[bad[0]]).__name__}")
                self._m = 0.0

            @classmethod
            def create_default_for_version(cls, _version: Any, **kwargs: Any) -> _StrictTabPFN:
                return cls(**kwargs)

            def fit(self, _x: np.ndarray, y_f: np.ndarray) -> _StrictTabPFN:
                self._m = float(np.mean(y_f))
                return self

            def predict(self, x_p: np.ndarray) -> np.ndarray:
                return np.full(x_p.shape[0], self._m, dtype=np.float32)

        fake_tabicl = types.SimpleNamespace(TabICLRegressor=_StrictTabICL)
        fake_tabpfn = types.SimpleNamespace(
            TabPFNRegressor=_StrictTabPFN,
            ModelVersion=types.SimpleNamespace(V2="v2"),
        )
        fake_tabpfn_const = types.SimpleNamespace(ModelVersion=types.SimpleNamespace(V2="v2"))
        with mock.patch.dict(
            sys.modules,
            {"tabicl": fake_tabicl, "tabpfn": fake_tabpfn, "tabpfn.constants": fake_tabpfn_const},
        ):
            e_icl = wm._fit_tabular_estimator(
                "tabicl_v2", x, y, device="cpu", config={**meta_polluted_cfg, "n_estimators": 4}, seed=0
            )
            e_pfn = wm._fit_tabular_estimator(
                "tabpfn_v2", x, y, device="cpu", config={**meta_polluted_cfg, "n_estimators": 4}, seed=0
            )
        self.assertEqual(e_icl["kind"], "sk_multi")
        self.assertEqual(e_pfn["kind"], "sk_multi")

        # (d) builtin_ridge_mlp compiles monotone constraints from polluted EcoGym config cleanly
        e_brm = wm._fit_tabular_estimator(
            "builtin_ridge_mlp",
            x,
            y,
            device="cpu",
            config={
                **meta_polluted_cfg,
                "control_blind": False,
                "per_target_monotone_signs": {"y0": {"1": -1}},
                "steps": 25,
            },
            seed=0,
        )
        self.assertEqual(e_brm["kind"], "builtin_ridge_mlp")
        self.assertEqual(e_brm["monotone_constraints"], [[0, -1, 0, 0, 0]])
        x_lo = np.zeros((2, 5), dtype=np.float64)
        x_hi = x_lo.copy()
        x_hi[:, 1] = 4.0
        self.assertLessEqual(
            float(np.max(wm._predict_tabular_entry(e_brm, x_hi) - wm._predict_tabular_entry(e_brm, x_lo))),
            1e-9,
        )

    def test_06_broker_threaded_meta_keys_covered_by_canonical_strip_sets_and_core_purity(self) -> None:
        """Static drift guard: every key broker.py threads into eff_config MUST be in canonical strip sets."""

        broker_src = (REPO_ROOT / "src/ecogym/episodes/models/broker.py").read_text(encoding="utf-8")
        tree = ast.parse(broker_src)
        threaded_keys: set[str] = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.For)
                and isinstance(node.target, ast.Name)
                and node.target.id == "_pk"
                and isinstance(node.iter, ast.Tuple)
            ):
                for elt in node.iter.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        threaded_keys.add(elt.value)

        self.assertGreaterEqual(len(threaded_keys), 16, f"failed to locate broker _pk tuple: {threaded_keys}")
        self.assertEqual(threaded_keys - wm._ECOGYM_TABULAR_META_KEYS, set())
        self.assertEqual(threaded_keys - wm._PYTABKIT_STRIP_KEYS, set())
        self.assertEqual(threaded_keys - wm._ECOGYM_NON_PYTABKIT_STRIP_KEYS, set())

        # Also verify zero core-purity violations across the entire repository
        self.assertEqual(validate_core_purity(REPO_ROOT), [])


if __name__ == "__main__":
    unittest.main()
