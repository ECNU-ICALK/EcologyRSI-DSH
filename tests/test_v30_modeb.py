"""Comprehensive tests for V30 Pillar 4 (Mode B):
1. Sparse-safe masked multivariate sequence training (NumPy dataset, PyTorch dlinear_revin /
   timexer_revin, and BuiltinSequenceModel — zero joint-target blackout on 80%/100%-NaN targets).
2. Honest all-target tabular policy enforcement (_compute_tabular_policy_enforced: no masked-only
   tautology, multi-target signed rules require ALL signed targets compiled).
3. Safe-by-default artifact discovery (_list_compliant_artifacts & list_available: quality/safety
   metadata attachment, exclusion of probe-failed / unenforced-policy artifacts by default,
   legacy backward compatibility, and include_unsafe=True escape hatch).
4. Multi-chunk sandbox_py prefix-OOF batching over >1,000 rows in judge fit() mode (bounded 512-row
   causal chunks with collision-free per-chunk (chunk_start, chunk_end) LRU caching).
5. LOCKED Contract in ecotk/models.py: select_skill_blend_weights (exact scoring.skill parity &
   1000x/0.001x scale invariance) and calibrate_artifact_residuals (strictly positive scale,
   exact clamped-scale shift refit, and counterfactual action-probe sign invariance).
"""

from __future__ import annotations

import importlib.util
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import cache as cache_mod
from ecogym.episodes.models import client_shim as shim_mod
from ecogym.episodes.models import config as config_mod
from ecogym.episodes.models import sequence_features as sf
from ecogym.episodes.models import worker_main as wm
from ecogym.evaluation import scoring as scoring_mod

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ECOTK_MODELS_PATH = _REPO_ROOT / "src/ecogym/harness/seed/template/ecotk/models.py"


def _find_torch_python() -> Path | None:
    candidates: list[Path] = []
    env_py = os.environ.get("ECOGYM_TEST_TORCH_PYTHON", "").strip()
    if env_py:
        candidates.append(Path(env_py).expanduser())
    candidates.append(Path.home() / "anaconda" / "envs" / "py310" / "bin" / "python")
    candidates.append(Path(sys.executable))
    for cand in candidates:
        try:
            if not cand.is_file():
                continue
        except OSError:
            continue
        if cand == Path(sys.executable):
            try:
                import torch  # type: ignore[import-not-found]  # noqa: F401

                return cand
            except Exception:
                continue
        return cand
    return None


def _load_ecotk_models(module_name: str = "_test_v30_ecotk_models") -> Any:
    spec = importlib.util.spec_from_file_location(module_name, str(_ECOTK_MODELS_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_installed_shim(ws_dir: Path, module_name: str) -> Any:
    shim_path = shim_mod.install_pyshim(ws_dir)
    spec = importlib.util.spec_from_file_location(module_name, str(shim_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_sparse_3target_series(
    *,
    n_rows: int = 140,
    target2_nan_frac: float = 0.80,
    seed: int = 17,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a domain-agnostic 3-target multivariate panel where target_2 is heavily sparse."""

    rng = np.random.default_rng(seed)
    horizons = [1, 3, 7]
    max_h = max(horizons)
    total = n_rows + max_h
    t = np.arange(total, dtype=np.float64)

    drv_a = 15.0 + 5.0 * np.sin(2.0 * math.pi * t / 30.0) + rng.normal(0.0, 0.5, size=total)
    drv_b = 2.0 + 1.0 * np.cos(2.0 * math.pi * t / 19.0) + rng.normal(0.0, 0.2, size=total)
    act_c = np.sin(2.0 * math.pi * t / 11.0) + rng.normal(0.0, 0.15, size=total)

    y0 = np.zeros(total, dtype=np.float64)
    y1 = np.zeros(total, dtype=np.float64)
    y2 = np.zeros(total, dtype=np.float64)
    y0[0], y1[0], y2[0] = 15.0, 8.0, 3.0
    for i in range(1, total):
        y0[i] = 0.60 * y0[i - 1] + 0.40 * drv_a[i] + 0.8 * act_c[i] + rng.normal(0.0, 0.12)
        y1[i] = 0.65 * y1[i - 1] - 0.15 * drv_a[i] + 0.6 * drv_b[i] + rng.normal(0.0, 0.08)
        y2[i] = 0.55 * y2[i - 1] + 0.25 * drv_b[i] + 0.5 * act_c[i] + rng.normal(0.0, 0.10)

    y2_sparse = y2[:n_rows].copy()
    if target2_nan_frac >= 1.0:
        y2_sparse[:] = np.nan
    elif target2_nan_frac > 0.0:
        keep_mask = rng.random(n_rows) >= target2_nan_frac
        if not np.any(keep_mask):
            keep_mask[::5] = True
        y2_sparse[~keep_mask] = np.nan

    cols = ["target_0", "target_1", "target_2", "drv_a", "drv_b", "act_c"]
    fut_cols = ["drv_a", "drv_b", "act_c"]
    vals = np.column_stack([y0[:n_rows], y1[:n_rows], y2_sparse, drv_a[:n_rows], drv_b[:n_rows], act_c[:n_rows]])
    fut_3d = np.zeros((n_rows, max_h, len(fut_cols)), dtype=np.float64)
    for r in range(n_rows):
        for k in range(max_h):
            fut_3d[r, k, 0] = drv_a[r + 1 + k]
            fut_3d[r, k, 1] = drv_b[r + 1 + k]
            fut_3d[r, k, 2] = act_c[r + 1 + k]

    spec: dict[str, Any] = {
        "task": "synth.sparse3@1",
        "step": "1d",
        "targets": ["target_0", "target_1", "target_2"],
        "horizons": horizons,
        "season_steps": 1,
        "columns": [
            {"name": "target_0", "role": "target"},
            {"name": "target_1", "role": "target"},
            {"name": "target_2", "role": "target"},
            {"name": "drv_a", "role": "environment"},
            {"name": "drv_b", "role": "environment"},
            {"name": "act_c", "role": "action"},
        ],
        "known_future_columns": list(fut_cols),
        "known_future_specs": [
            {"name": "drv_a", "role": "environment"},
            {"name": "drv_b", "role": "environment"},
            {"name": "act_c", "role": "action"},
        ],
        "future_pairings": {c: c for c in fut_cols},
    }
    item = {
        "task_id": "synth.sparse3@1",
        "stage": "calibration_fit_prefix",
        "step": "1d",
        "columns": cols,
        "values": vals,
        "future_columns": fut_cols,
        "fit_future": fut_3d,
        "spec": spec,
    }
    return item, spec


class TestV30SparseMaskedMultivariateTraining(unittest.TestCase):
    """Pillar 4.1: Sparse-safe masked multivariate sequence training (zero blackout)."""

    def test_prepare_torch_sequence_dataset_sparse_3target_80pct_and_100pct_nan(self) -> None:
        item80, spec = _make_sparse_3target_series(n_rows=140, target2_nan_frac=0.80, seed=101)
        hist80 = item80["values"]
        fut80 = item80["fit_future"]
        horizons = spec["horizons"]
        lookback = 12

        ds = wm._prepare_torch_sequence_dataset(
            hist80,
            n_targets=3,
            horizons=horizons,
            config={"lookback": lookback},
            future=fut80,
            future_columns=item80["future_columns"],
            future_specs=spec["known_future_specs"],
            targets=spec["targets"],
            val_split_for_norm=True,
        )
        # Full causal windows admitted for healthy targets 0 & 1 (140 - 7 - 11 = 122), NOT blacked out!
        expected_windows = 140 - max(horizons) - (lookback - 1)
        self.assertEqual(int(ds["yw"].shape[0]), expected_windows)
        self.assertIn("ym", ds)
        ym = ds["ym"]
        self.assertEqual(ym.dtype, np.float32)
        self.assertEqual(ym.shape, (expected_windows, len(horizons), 3))
        # Healthy targets 0 & 1 have mask == 1.0 everywhere; sparse target 2 has partial mask in (0, 0.5).
        np.testing.assert_array_equal(ym[:, :, 0], 1.0)
        np.testing.assert_array_equal(ym[:, :, 1], 1.0)
        t2_rate = float(np.mean(ym[:, :, 2]))
        self.assertGreater(t2_rate, 0.05)
        self.assertLess(t2_rate, 0.45)
        # Per-(horizon, target) loss scale is strictly finite & positive everywhere.
        self.assertTrue(np.all(np.isfinite(ds["sw"])))
        self.assertTrue(np.all(ds["sw"] > 0.0))

        # Extreme 100%-NaN target_2: zero blackout AND fallback scale == 1.0 for target_2!
        item100, _ = _make_sparse_3target_series(n_rows=140, target2_nan_frac=1.0, seed=102)
        ds100 = wm._prepare_torch_sequence_dataset(
            item100["values"],
            n_targets=3,
            horizons=horizons,
            config={"lookback": lookback},
            future=item100["fit_future"],
            future_columns=item100["future_columns"],
            future_specs=spec["known_future_specs"],
            targets=spec["targets"],
            val_split_for_norm=True,
        )
        self.assertEqual(int(ds100["yw"].shape[0]), expected_windows)
        np.testing.assert_array_equal(ds100["ym"][:, :, 0], 1.0)
        np.testing.assert_array_equal(ds100["ym"][:, :, 1], 1.0)
        np.testing.assert_array_equal(ds100["ym"][:, :, 2], 0.0)
        self.assertTrue(np.all(np.isfinite(ds100["sw"])))
        np.testing.assert_allclose(ds100["sw"][:, :, 2], 1.0)

    def test_builtin_sequence_model_sparse_3target_with_and_without_monotonicity(self) -> None:
        for nan_frac in (0.80, 1.0):
            with self.subTest(target2_nan_frac=nan_frac):
                item, spec = _make_sparse_3target_series(n_rows=130, target2_nan_frac=nan_frac, seed=103)
                hist = item["values"]
                fut = item["fit_future"]
                horizons = spec["horizons"]
                expected_windows = 130 - max(horizons) - (12 - 1)

                # (a) Unconstrained BuiltinSequenceModel
                m_free = wm.BuiltinSequenceModel(spec["targets"], horizons, lookback=12, seed=0)
                met_free = m_free.fit(
                    hist,
                    future=fut,
                    future_columns=item["future_columns"],
                    future_specs=spec["known_future_specs"],
                )
                self.assertEqual(int(met_free["n_windows"]), expected_windows)
                self.assertTrue(math.isfinite(float(met_free["train_rmse"])))
                pred_free = m_free.predict(hist[-24:], future=fut[-1], future_columns=item["future_columns"])
                self.assertEqual(pred_free.shape, (3, 3))
                self.assertTrue(np.all(np.isfinite(pred_free)))

                # SafeTensors round-trip parity
                reloaded_free = wm.BuiltinSequenceModel.from_tensors(
                    m_free.to_tensors(),
                    targets=spec["targets"],
                    future_columns=m_free.future_columns,
                )
                pred_free2 = reloaded_free.predict(hist[-24:], future=fut[-1], future_columns=item["future_columns"])
                np.testing.assert_allclose(pred_free2, pred_free, atol=1e-12)

                # (b) Constrained BuiltinSequenceModel with action_monotonicity
                # fut_cols = [drv_a, drv_b, act_c]; act_c -> target_0 (+1), target_1 (0 neutral), target_2 (+1)
                mono = [
                    [None, None, None],
                    [None, None, None],
                    [1, 0, 1],
                ]
                m_mono = wm.BuiltinSequenceModel(spec["targets"], horizons, lookback=12, seed=1)
                met_mono = m_mono.fit(
                    hist,
                    future=fut,
                    future_columns=item["future_columns"],
                    future_specs=spec["known_future_specs"],
                    action_monotonicity=mono,
                )
                self.assertEqual(int(met_mono["n_windows"]), expected_windows)
                self.assertTrue(math.isfinite(float(met_mono["train_rmse"])))
                f0 = fut[-1].copy()
                f_up = f0.copy()
                f_up[:, 2] += 5.0
                p0 = m_mono.predict(hist[-24:], future=f0, future_columns=item["future_columns"])
                p_up = m_mono.predict(hist[-24:], future=f_up, future_columns=item["future_columns"])
                self.assertTrue(np.all(np.isfinite(p0)))
                self.assertTrue(np.all(np.isfinite(p_up)))
                # Exact 0.0 neutrality on target_1 and non-decreasing on target_0!
                np.testing.assert_array_equal(p0[1], p_up[1])
                self.assertTrue(np.all(p_up[0] - p0[0] >= -1e-9))

                reloaded_mono = wm.BuiltinSequenceModel.from_tensors(
                    m_mono.to_tensors(),
                    targets=spec["targets"],
                    future_columns=m_mono.future_columns,
                )
                np.testing.assert_allclose(
                    reloaded_mono.predict(hist[-24:], future=f0, future_columns=item["future_columns"]),
                    p0,
                    atol=1e-12,
                )

    def test_torch_multivariate_trainers_sparse_3target_masked_loss_no_blackout(self) -> None:
        torch_py = _find_torch_python()
        if torch_py is None:
            self.skipTest("PyTorch python environment unavailable")

        item80, spec = _make_sparse_3target_series(n_rows=140, target2_nan_frac=0.80, seed=109)
        item100, _ = _make_sparse_3target_series(n_rows=140, target2_nan_frac=1.0, seed=110)
        payload80, ci80, schema80 = sf.build_sequence_train_payload([item80])
        self.assertFalse(ci80)  # auto_multi=True!
        payload100, ci100, schema100 = sf.build_sequence_train_payload([item100])
        self.assertFalse(ci100)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = artifacts_mod.ArtifactStore(root / "arts")
            cache = cache_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(
                device="cpu", cache=cache, artifacts=arts, python_executable=torch_py
            )
            try:
                for trainer_id in ("dlinear_revin", "timexer_revin"):
                    with self.subTest(trainer=trainer_id):
                        art = broker.train_standalone(
                            name=f"sparse80_{trainer_id}",
                            kind="sequence_forecaster",
                            trainer=trainer_id,
                            train_data=payload80,
                            feature_schema=schema80,
                            config={
                                "lookback": 12,
                                "epochs": 10,
                                "patience": 4,
                                "early_stopping": True,
                                "refit_full": True,
                            },
                            train_tasks=["synth.sparse3@1"],
                            seed=0,
                        )
                        metrics = art["metrics"]
                        # Zero joint-target blackout: full 122 windows preserved!
                        self.assertEqual(int(metrics["n_windows"]), 122)
                        self.assertTrue(math.isfinite(float(metrics["train_mse"])))
                        self.assertTrue(math.isfinite(float(metrics["val_norm_mse"])))
                        fc, _ = broker.predict_artifact(
                            art["digest"],
                            item80["values"][-32:],
                            future=item80["fit_future"][-1],
                            spec=spec,
                            columns=item80["columns"],
                            future_columns=item80["future_columns"],
                        )
                        for tname in spec["targets"]:
                            self.assertEqual(len(fc[tname]), 3)
                            self.assertTrue(all(math.isfinite(v) for v in fc[tname]))

                # Also verify 100%-NaN target_2 trains cleanly on dlinear_revin without NaN loss!
                art100 = broker.train_standalone(
                    name="sparse100_dlinear",
                    kind="sequence_forecaster",
                    trainer="dlinear_revin",
                    train_data=payload100,
                    feature_schema=schema100,
                    config={"lookback": 12, "epochs": 8, "patience": 4, "early_stopping": True},
                    train_tasks=["synth.sparse3@1"],
                    seed=0,
                )
                self.assertEqual(int(art100["metrics"]["n_windows"]), 122)
                self.assertTrue(math.isfinite(float(art100["metrics"]["train_mse"])))
                self.assertTrue(math.isfinite(float(art100["metrics"]["val_norm_mse"])))
                fc100, _ = broker.predict_artifact(
                    art100["digest"],
                    item100["values"][-32:],
                    future=item100["fit_future"][-1],
                    spec=spec,
                    columns=item100["columns"],
                    future_columns=item100["future_columns"],
                )
                for tname in spec["targets"]:
                    self.assertTrue(all(math.isfinite(v) for v in fc100[tname]))
            finally:
                broker.close()


class TestV30HonestTabularPolicyEnforcement(unittest.TestCase):
    """Pillar 4.2: Honest _compute_tabular_policy_enforced (no tautology, all-target signed)."""

    def test_masked_only_policy_is_never_tautological(self) -> None:
        masked_pol = {"t0": {"u0": "masked"}}
        ctrl_mask = {"t0": ["u1"]}

        # Uncompiled masked policy / control_mask MUST return False (old tautology deleted)!
        self.assertFalse(
            wm._compute_tabular_policy_enforced(
                {"action_policy": masked_pol}, {}, {}, n_input_features=4
            )
        )
        self.assertFalse(
            wm._compute_tabular_policy_enforced(
                {"control_mask": ctrl_mask}, {}, {}, n_input_features=4
            )
        )
        # kept_cols that did NOT actually drop any feature is NOT a compiled mask!
        self.assertFalse(
            wm._compute_tabular_policy_enforced(
                {"action_policy": masked_pol},
                {"kept_cols": [[0, 1, 2, 3]]},
                {},
                n_input_features=4,
            )
        )
        # All-ones input_mask masks nothing -> False!
        self.assertFalse(
            wm._compute_tabular_policy_enforced(
                {"action_policy": masked_pol},
                {"arch_cfg": {"input_mask": [1.0, 1.0, 1.0, 1.0]}},
                {"per_target_action_mask_applied": 1.0},
                n_input_features=4,
            )
        )

        # Uncompiled caller-only per_target_masked_indices (empty saved_cfg_in / entry_obj) MUST return False!
        self.assertFalse(
            wm._compute_tabular_policy_enforced(
                {"action_policy": masked_pol, "per_target_masked_indices": {"t0": [2]}},
                {},
                {},
                n_input_features=4,
            )
        )

        # Verified compiled masks MUST return True!
        self.assertTrue(
            wm._compute_tabular_policy_enforced(
                {"action_policy": masked_pol},
                {"per_target_masked_indices": {"t0": [2]}},
                {},
                n_input_features=4,
            )
        )
        self.assertTrue(
            wm._compute_tabular_policy_enforced(
                {"action_policy": masked_pol},
                {"kept_cols": [[0, 1, 3]]},
                {},
                n_input_features=4,
            )
        )
        self.assertTrue(
            wm._compute_tabular_policy_enforced(
                {"action_policy": masked_pol},
                {"arch_cfg": {"input_mask": [1.0, 1.0, 0.0, 1.0]}},
                {},
                n_input_features=4,
            )
        )
        self.assertTrue(
            wm._compute_tabular_policy_enforced(
                {"action_policy": masked_pol},
                {},
                {},
                is_constant=True,
                n_input_features=4,
            )
        )

        # Multi-target explicit masked rules require every masked target compiled in per_target_masked_indices.
        two_masked = {"t0": {"u0": "masked"}, "t1": {"u1": "masked"}}
        self.assertFalse(
            wm._compute_tabular_policy_enforced(
                {"action_policy": two_masked},
                {"per_target_masked_indices": {"t0": [2]}},
                {},
                n_input_features=4,
            )
        )
        self.assertTrue(
            wm._compute_tabular_policy_enforced(
                {"action_policy": two_masked},
                {"per_target_masked_indices": {"t0": [2], "t1": [3]}},
                {},
                n_input_features=4,
            )
        )

    def test_multi_target_signed_policy_requires_all_signed_targets(self) -> None:
        two_signed = {
            "t0": {"u0": "positive"},
            "t2": {"u1": "negative"},
        }
        base_cfg = {
            "action_policy": two_signed,
            "target_onehot_names": ["t0", "t1", "t2"],
        }

        # (a) TabM per_target_monotone_signs: partial compilation (only t0, t2 is all zeros) -> False!
        self.assertFalse(
            wm._compute_tabular_policy_enforced(
                base_cfg,
                {
                    "arch_cfg": {
                        "per_target_monotone_signs": [
                            [1.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0],
                        ]
                    }
                },
                {"action_monotonicity_applied": 1.0},
                n_input_features=3,
            )
        )
        # All signed targets compiled (t0 and t2 non-zero; unconstrained t1 stays 0) -> True!
        self.assertTrue(
            wm._compute_tabular_policy_enforced(
                base_cfg,
                {
                    "arch_cfg": {
                        "per_target_monotone_signs": [
                            [1.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0],
                            [0.0, -1.0, 0.0],
                        ]
                    }
                },
                {"action_monotonicity_applied": 1.0},
                n_input_features=3,
            )
        )

        # (b) Multi-output monotone_constraints (GBDT / builtin_ridge_mlp):
        #     scalar action_monotonicity_applied=1.0 must NOT mask an unenforced second target!
        two_out_cfg = {"action_policy": two_signed, "trained_targets": ["t0", "t2"]}
        self.assertFalse(
            wm._compute_tabular_policy_enforced(
                two_out_cfg,
                {},
                {"action_monotonicity_applied": 1.0},
                entry_obj={"monotone_constraints": [[1, 0, 0], [0, 0, 0]]},
                n_input_features=3,
            )
        )
        self.assertTrue(
            wm._compute_tabular_policy_enforced(
                two_out_cfg,
                {},
                {"action_monotonicity_applied": 1.0},
                entry_obj={"monotone_constraints": [[1, 0, 0], [0, -1, 0]]},
                n_input_features=3,
            )
        )

        # (c) Combined signed + masked policy requires BOTH verified mask AND all signed targets!
        combo_pol = {
            "t0": {"u0": "positive", "u1": "masked"},
            "t1": {"u1": "positive", "u0": "masked"},
        }
        combo_cfg = {"action_policy": combo_pol, "target_onehot_names": ["t0", "t1"]}
        # Missing mask -> False
        self.assertFalse(
            wm._compute_tabular_policy_enforced(
                combo_cfg,
                {"arch_cfg": {"per_target_monotone_signs": [[1.0, 0.0], [0.0, 1.0]]}},
                {"action_monotonicity_applied": 1.0},
                n_input_features=2,
            )
        )
        # Mask compiled, only 1 of 2 signed targets -> False
        self.assertFalse(
            wm._compute_tabular_policy_enforced(
                {**combo_cfg, "per_target_masked_indices": {"t0": [1], "t1": [0]}},
                {
                    "arch_cfg": {
                        "per_target_input_masks": [[1.0, 0.0], [0.0, 1.0]],
                        "per_target_monotone_signs": [[1.0, 0.0], [0.0, 0.0]],
                    }
                },
                {"action_monotonicity_applied": 1.0},
                n_input_features=2,
            )
        )
        # Both mask AND all signed targets compiled -> True
        self.assertTrue(
            wm._compute_tabular_policy_enforced(
                {**combo_cfg, "per_target_masked_indices": {"t0": [1], "t1": [0]}},
                {
                    "arch_cfg": {
                        "per_target_input_masks": [[1.0, 0.0], [0.0, 1.0]],
                        "per_target_monotone_signs": [[1.0, 0.0], [0.0, 1.0]],
                    }
                },
                {"action_monotonicity_applied": 1.0},
                n_input_features=2,
            )
        )

    def test_end_to_end_builtin_ridge_mlp_partial_vs_full_multitarget_enforcement(self) -> None:
        rng = np.random.default_rng(77)
        x = rng.normal(size=(50, 3))
        y = np.column_stack([2.0 * x[:, 0] + 0.1 * rng.normal(size=50), -1.5 * x[:, 1] + 0.1 * rng.normal(size=50)])
        pol = {"t0": {"u0": "positive"}, "t1": {"u1": "negative"}}

        with tempfile.TemporaryDirectory() as tmp:
            # Partial action_monotonicity: only t0 constrained, t1 left None -> MUST stamp False!
            res_partial = wm._save_standalone_artifact(
                "builtin_ridge_mlp",
                "tabular_regressor",
                {"X_train": x, "y_train": y},
                Path(tmp) / "partial",
                config={
                    "action_policy": pol,
                    "trained_targets": ["t0", "t1"],
                    "action_monotonicity": [[1, None], [None, None], [None, None]],
                },
                seed=0,
                device="cpu",
            )
            self.assertIs(res_partial["action_policy_enforced"], False)

            # Full action_monotonicity: both t0 and t1 constrained -> MUST stamp True!
            res_full = wm._save_standalone_artifact(
                "builtin_ridge_mlp",
                "tabular_regressor",
                {"X_train": x, "y_train": y},
                Path(tmp) / "full",
                config={
                    "action_policy": pol,
                    "trained_targets": ["t0", "t1"],
                    "action_monotonicity": [[1, None], [None, -1], [None, None]],
                },
                seed=0,
                device="cpu",
            )
            self.assertIs(res_full["action_policy_enforced"], True)


class TestV30SafeArtifactDiscovery(unittest.TestCase):
    """Pillar 4.3: Safe-by-default _list_compliant_artifacts & list_available metadata."""

    def test_safe_filtering_metadata_and_include_unsafe_escape_hatch(self) -> None:
        w = {"scale": np.array([1.0], dtype=np.float64)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = artifacts_mod.ArtifactStore(root / "arts")
            cache = cache_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(
                device="cpu", cache=cache, artifacts=arts, python_executable=sys.executable
            )
            try:
                # 1. Safe evaluated artifact with full quality metrics
                art_safe = arts.save(
                    name="safe_checked",
                    kind="sequence_forecaster",
                    trainer="dlinear_revin",
                    weights=w,
                    train_tasks=["t1"],
                    config={"action_policy": {"y": {"u": "positive"}}, "action_policy_enforced": True},
                    metrics={
                        "probe_pass_rate": 0.92,
                        "probe_passed": True,
                        "action_policy_enforced": True,
                        "has_action_policy": True,
                        "calibration_uq_mean": 0.145,
                        "blend_uq_gain": 0.032,
                        "blend_w": 0.25,
                    },
                )
                # 2. Legacy artifact lacking probe/policy fields -> backward-compatible safe!
                art_legacy = arts.save(
                    name="legacy_unknown",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    weights=w,
                    train_tasks=["t1"],
                )
                # 3. Probe-failed artifact (mirrors GH1 efe37a80: probe=0.40) -> UNSAFE!
                art_bad_probe = arts.save(
                    name="bad_probe_artifact",
                    kind="sequence_forecaster",
                    trainer="dlinear_revin",
                    weights=w,
                    train_tasks=["t1"],
                    metrics={
                        "probe_pass_rate": 0.40,
                        "probe_passed": False,
                        "calibration_uq_mean": 0.18,
                        "blend_uq_gain": -0.0101,
                    },
                )
                # 4. Policy-unenforced artifact (has_action_policy & action_policy_enforced=False) -> UNSAFE!
                art_bad_policy = arts.save(
                    name="unenforced_policy_artifact",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    weights=w,
                    train_tasks=["t1"],
                    config={"action_policy": {"y": {"u": "positive"}}, "action_policy_enforced": False},
                    metrics={"action_policy_enforced": False, "has_action_policy": True},
                )
                # 5. Enforced policy artifact without probe metrics yet -> SAFE!
                art_enf_noprobes = arts.save(
                    name="enforced_no_probes",
                    kind="sequence_forecaster",
                    trainer="builtin_ridge_mlp",
                    weights=w,
                    train_tasks=["t1"],
                    config={"action_policy": {"y": {"u": "positive"}}, "action_policy_enforced": True},
                    metrics={"action_policy_enforced": True, "has_action_policy": True},
                )

                ctx = config_mod.ModelToolsContext.from_config(
                    config_mod.ModelToolsConfig(model_tools_enabled=True),
                    cache=cache,
                    artifacts=arts,
                    broker=broker,
                )

                # Default (include_unsafe=False): omits probe-failed & unenforced-policy artifacts!
                safe_list = broker._list_compliant_artifacts(arts, ctx)
                safe_by_name = {item["name"]: item for item in safe_list}
                self.assertEqual(
                    set(safe_by_name.keys()),
                    {"safe_checked", "legacy_unknown", "enforced_no_probes"},
                )
                self.assertNotIn("bad_probe_artifact", safe_by_name)
                self.assertNotIn("unenforced_policy_artifact", safe_by_name)

                sc = safe_by_name["safe_checked"]
                self.assertEqual(sc["digest"], art_safe["digest"])
                self.assertAlmostEqual(sc["probe_pass_rate"], 0.92)
                self.assertIs(sc["probe_passed"], True)
                self.assertIs(sc["action_policy_enforced"], True)
                self.assertAlmostEqual(sc["standalone_uq_mean"], 0.145)
                self.assertAlmostEqual(sc["blend_uq_gain"], 0.032)
                self.assertAlmostEqual(sc["blend_w_hint"], 0.25)
                self.assertIs(sc["safe_for_inference"], True)

                lg = safe_by_name["legacy_unknown"]
                self.assertEqual(lg["digest"], art_legacy["digest"])
                self.assertIsNone(lg["probe_pass_rate"])
                self.assertIsNone(lg["probe_passed"])
                self.assertIsNone(lg["action_policy_enforced"])
                self.assertIsNone(lg["standalone_uq_mean"])
                self.assertIsNone(lg["blend_uq_gain"])
                self.assertIsNone(lg["blend_w_hint"])
                self.assertIs(lg["safe_for_inference"], True)

                self.assertEqual(safe_by_name["enforced_no_probes"]["digest"], art_enf_noprobes["digest"])

                # include_unsafe=True returns ALL 5 with accurate safe_for_inference flags!
                all_list = broker._list_compliant_artifacts(arts, ctx, include_unsafe=True)
                all_by_name = {item["name"]: item for item in all_list}
                self.assertEqual(len(all_by_name), 5)
                self.assertIs(all_by_name["bad_probe_artifact"]["safe_for_inference"], False)
                self.assertEqual(all_by_name["bad_probe_artifact"]["digest"], art_bad_probe["digest"])
                self.assertAlmostEqual(all_by_name["bad_probe_artifact"]["probe_pass_rate"], 0.40)
                self.assertIs(all_by_name["unenforced_policy_artifact"]["safe_for_inference"], False)
                self.assertEqual(all_by_name["unenforced_policy_artifact"]["digest"], art_bad_policy["digest"])

                # Verify end-to-end through client_shim.list_available() via HTTP broker!
                sess = broker.register_http_session(context=ctx)
                shim_inst = _load_installed_shim(root / "ws_list", "_test_v30_shim_list")
                with mock.patch.dict(
                    os.environ,
                    {
                        broker_mod.BROKER_URL_ENV: sess["url"],
                        broker_mod.BROKER_TOKEN_ENV: sess["token"],
                        shim_mod.JUDGE_RPC_ENV: "0",
                    },
                    clear=False,
                ):
                    avail_default = shim_inst.list_available()
                    names_default = {a["name"] for a in avail_default["artifacts"]}
                    self.assertEqual(names_default, {"safe_checked", "legacy_unknown", "enforced_no_probes"})

                    avail_all = shim_inst.list_available(include_unsafe=True)
                    names_all = {a["name"] for a in avail_all["artifacts"]}
                    self.assertEqual(len(names_all), 5)
                    self.assertIn("bad_probe_artifact", names_all)
                    self.assertIn("unenforced_policy_artifact", names_all)
            finally:
                broker.close()


class TestV30MultiChunkSandboxPyPrefixOOF(unittest.TestCase):
    """Pillar 4.4: Multi-chunk sandbox_py prefix-OOF batching over >1,000 rows with zero collisions."""

    def test_sandbox_py_fit_loop_over_1400_rows_uses_3_batched_chunks_zero_collision(self) -> None:
        rng = np.random.default_rng(301)
        n_fit = 1400
        n_stage = 8
        cols = ["y", "u_act"]
        fcols = ["u_act"]
        fit_vals = np.column_stack([
            np.linspace(10.0, 30.0, n_fit) + rng.normal(0.0, 0.25, size=n_fit),
            rng.normal(0.0, 1.0, size=n_fit),
        ])
        stg_vals = np.column_stack([
            np.linspace(30.5, 32.0, n_stage),
            rng.normal(0.0, 1.0, size=n_stage),
        ])
        fit_fut = rng.normal(0.0, 1.0, size=(n_fit, 2, 1))
        spec = {
            "task": "sb_multichunk_demo",
            "step": "1h",
            "targets": ["y"],
            "horizons": [1, 2],
            "season_steps": 1,
            "columns": [
                {"name": "y", "role": "target"},
                {"name": "u_act", "role": "action"},
            ],
            "known_future_columns": ["u_act"],
            "known_future_specs": [{"name": "u_act", "role": "action"}],
            "bounds": {"y": [0.0, 100.0]},
        }

        model_def_src = """
import numpy as np

def predict(weights_path, arrays, manifest, spec):
    hist = np.asarray(arrays["history_tail"], dtype=np.float64)
    fut = arrays.get("future")
    last_y = float(hist[-1, 0])
    mean_y = float(np.mean(hist[:, 0]))
    f0 = float(fut[0, 0]) if (fut is not None and fut.size >= 1) else 0.0
    f1 = float(fut[1, 0]) if (fut is not None and fut.size >= 2) else f0
    return {"y": [0.75 * last_y + 0.25 * mean_y + 0.4 * f0, 0.65 * last_y + 0.35 * mean_y + 0.7 * f1]}

def predict_batch(weights_path, items, manifest, spec):
    return [predict(weights_path, it, manifest, spec) for it in items]
"""

        def _expected_at(pos: int, fut_2d: np.ndarray) -> list[float]:
            h_sl = fit_vals[: pos + 1, 0]
            last_y = float(h_sl[-1])
            mean_y = float(np.mean(h_sl))
            f0 = float(fut_2d[0, 0])
            f1 = float(fut_2d[1, 0])
            return [0.75 * last_y + 0.25 * mean_y + 0.4 * f0, 0.65 * last_y + 0.35 * mean_y + 0.7 * f1]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = artifacts_mod.ArtifactStore(root / "arts")
            cache = cache_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(
                device="cpu", cache=cache, artifacts=arts, python_executable=sys.executable
            )
            try:
                art = arts.save(
                    name="sb_multichunk",
                    kind="sequence_forecaster",
                    trainer="custom:sb_mc.py",
                    weights={"scale": np.array([1.0], dtype=np.float64)},
                    weights_filename="weights.safetensors",
                    model_def=model_def_src,
                    inference_track="sandbox_py",
                    config={"targets": ["y"], "horizons": [1, 2]},
                    train_tasks=["sb_multichunk_demo"],
                    feature_schema={},
                )
                dig = art["digest"]
                ipc_dir = root / "ipc_mc"
                ipc_dir.mkdir(parents=True, exist_ok=True)
                shim_judge = _load_installed_shim(root / "ws_mc", "_test_v30_jshim_mc")
                shim_judge._clear_stage_dense_cache()

                rpc_count = 0
                observed_bundles: list[dict[str, Any]] = []

                class _ChunkJudgeRpc:
                    def call(self, method: str, wire_payload: dict[str, Any]) -> dict[str, Any]:
                        nonlocal rpc_count
                        rpc_count += 1
                        resp = broker.handle_judge_call(
                            method,
                            wire_payload,
                            session_id="fit_mc_sess",
                            ipc_dir=ipc_dir,
                            stage="calibration_uq",
                            columns=cols,
                            fit_time=np.arange(n_fit, dtype=np.int64),
                            fit_values=fit_vals,
                            stage_time=np.arange(n_fit, n_fit + n_stage, dtype=np.int64),
                            stage_values=stg_vals,
                            step="1h",
                            spec=spec,
                            position=None,  # fit()-time OOF loop!
                            fit_future=fit_fut,
                            future_columns=fcols,
                        )
                        sc_meta = (resp.get("result") or {}).get("stage_dense_cache")
                        if isinstance(sc_meta, dict):
                            observed_bundles.append(dict(sc_meta))
                        return resp

                # Sequential fit() loop over 1,300 origins (pos_fit = 50..1349):
                # Must split into EXACTLY 3 bounded 512-row causal chunks:
                #   chunk 0: [50, 562), chunk 1: [562, 1074), chunk 2: [1074, 1400)
                origins = list(range(50, 1350))
                with (
                    mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": _ChunkJudgeRpc()}),
                    mock.patch.dict(
                        os.environ,
                        {shim_mod.JUDGE_RPC_ENV: "1", shim_mod.JUDGE_IPC_DIR_ENV: str(ipc_dir)},
                        clear=False,
                    ),
                ):
                    preds: dict[int, list[float]] = {}
                    for o in origins:
                        fc = shim_judge.predict_artifact(
                            dig,
                            fit_vals[: o + 1],
                            future=fit_fut[o],
                            history_columns=cols,
                            future_columns=fcols,
                            spec=spec,
                        )
                        preds[o] = fc["y"]

                    self.assertEqual(rpc_count, 3)
                    self.assertEqual(len(observed_bundles), 3)
                    chunk_ranges = [(b["chunk_start"], b["chunk_end"]) for b in observed_bundles]
                    self.assertEqual(chunk_ranges, [(50, 562), (562, 1074), (1074, 1400)])
                    self.assertEqual(len({b["cache_key"] for b in observed_bundles}), 3)

                    stats = shim_judge._stage_dense_cache_stats()
                    self.assertEqual(stats["tables_loaded"], 3)
                    self.assertEqual(stats["hits"], len(origins) - 3)
                    self.assertEqual(len(shim_judge._STAGE_DENSE_CACHE), 3)

                    # Exact numerical parity across all 3 chunks!
                    for sample_o in (50, 123, 561, 562, 800, 1073, 1074, 1200, 1349):
                        np.testing.assert_allclose(
                            preds[sample_o],
                            _expected_at(sample_o, fit_fut[sample_o]),
                            atol=1e-12,
                        )

                    # Re-reading from chunk 0 AFTER chunk 2 loaded: ZERO additional RPCs (zero eviction/collision)!
                    fc_rehit = shim_judge.predict_artifact(
                        dig,
                        fit_vals[: 60 + 1],
                        future=fit_fut[60],
                        history_columns=cols,
                        future_columns=fcols,
                        spec=spec,
                    )
                    self.assertEqual(rpc_count, 3)
                    np.testing.assert_allclose(fc_rehit["y"], _expected_at(60, fit_fut[60]), atol=1e-12)

                    # Counterfactual perturbed future cleanly misses cache & runs fresh RPC!
                    pert_fut = fit_fut[60] + 10.0
                    fc_pert = shim_judge.predict_artifact(
                        dig,
                        fit_vals[: 60 + 1],
                        future=pert_fut,
                        history_columns=cols,
                        future_columns=fcols,
                        spec=spec,
                    )
                    self.assertEqual(rpc_count, 4)
                    np.testing.assert_allclose(fc_pert["y"], _expected_at(60, pert_fut), atol=1e-12)
            finally:
                broker.close()


class TestV30EcotkSkillBlendAndResidualCalibration(unittest.TestCase):
    """Pillar 4.5 (LOCKED Contract): ecotk.models skill-aligned blending & probe-safe calibration."""

    def test_ecotk_models_is_standalone_pure_numpy_and_preserves_ridge(self) -> None:
        # Subprocess import check: ecotk/models.py must NEVER import ecogym!
        probe = (
            "import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('ecotk_models', {str(_ECOTK_MODELS_PATH)!r})\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "assert 'ecogym' not in sys.modules, 'ecotk.models must never import ecogym'\n"
            "for name in ('Ridge', 'select_skill_blend_weights', 'calibrate_artifact_residuals'):\n"
            "    assert hasattr(mod, name), f'missing {name}'\n"
        )
        proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

        em = _load_ecotk_models()
        rng = np.random.default_rng(19)
        x = rng.normal(size=(40, 3))
        x[3, 1] = np.nan
        x[:, 2] = 5.0  # constant column
        y = 1.5 + 2.0 * x[:, 0] + rng.normal(0.0, 0.05, size=40)
        mdl = em.Ridge(alpha=0.1).fit(x, y)
        pred = mdl.predict(x)
        self.assertTrue(np.all(np.isfinite(pred)))
        self.assertEqual(float(mdl.coef[2]), 0.0)
        self.assertLess(float(np.sqrt(np.mean((pred - y) ** 2))), 0.1)

    def test_select_skill_blend_weights_exact_scoring_parity_and_scale_invariance(self) -> None:
        em = _load_ecotk_models()

        # 1) Exact parity between ecotk._ecogym_skill and ecogym.evaluation.scoring.skill
        rng = np.random.default_rng(404)
        m_rmses = np.concatenate([rng.uniform(1e-6, 1e4, size=60), np.array([0.0, 1e-15, np.inf])])
        b_rmses = np.concatenate([rng.uniform(1e-6, 1e4, size=60), np.array([0.0, 1e-15, 1.0])])
        ref_skills = scoring_mod.skill(m_rmses, b_rmses)
        for mr, br, ref_s in zip(m_rmses.tolist(), b_rmses.tolist(), ref_skills.tolist(), strict=True):
            got_s = em._ecogym_skill(mr, br)
            self.assertAlmostEqual(got_s, float(ref_s), places=12)

        # 2) Complementary orthogonal artifact vs hurting artifact + exact 1000x / 0.001x scale invariance!
        n = 120
        y = rng.normal(0.0, 1.0, size=n)
        bl = np.zeros(n, dtype=np.float64)
        e_base = rng.normal(0.0, 0.65, size=n)
        e_art = -0.35 * e_base + rng.normal(0.0, 0.70, size=n)
        base_good = y + e_base
        art_good = y + e_art
        art_bad = base_good + 1.5 * e_base + 1.2  # strictly correlated & biased worse than base_good

        # Inject sparse NaNs in cell ("t_sparse", 3)
        y_sp = y.copy()
        y_sp[:80] = np.nan

        y_map = {
            ("t_good", 1): y,
            ("t_bad", 1): y,
            ("t_sparse", 3): y_sp,
            ("t_allnan", 7): np.full(n, np.nan),
        }
        b_map = {k: base_good for k in y_map}
        a_map = {
            ("t_good", 1): art_good,
            ("t_bad", 1): art_bad,
            ("t_sparse", 3): art_good,
            ("t_allnan", 7): art_good,
        }
        bl_map = {k: bl for k in y_map}

        w_ref = em.select_skill_blend_weights(y_map, b_map, a_map, bl_map)
        self.assertGreater(w_ref[("t_good", 1)], 0.0)
        self.assertEqual(w_ref[("t_bad", 1)], 0.0)
        self.assertGreater(w_ref[("t_sparse", 3)], 0.0)
        self.assertEqual(w_ref[("t_allnan", 7)], 0.0)

        # Verify selected weight matches brute-force scoring.skill maximization!
        grid = (0.0, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5)
        rmse_bl = float(np.sqrt(np.mean((y - bl) ** 2)))
        best_ref_w, best_ref_obj = 0.0, -1e9
        for w in grid:
            pw = (1.0 - w) * base_good + w * art_good
            rw = float(np.sqrt(np.mean((y - pw) ** 2)))
            obj = float(scoring_mod.skill(np.array([rw]), np.array([rmse_bl]))[0]) - 0.02 * (w * w)
            if obj > best_ref_obj:
                best_ref_obj = obj
                best_ref_w = w
        self.assertEqual(w_ref[("t_good", 1)], best_ref_w)

        # Exact 1000x and 0.001x scale invariance!
        for factor in (1000.0, 0.001):
            y_sc = {k: v * factor for k, v in y_map.items()}
            b_sc = {k: v * factor for k, v in b_map.items()}
            a_sc = {k: v * factor for k, v in a_map.items()}
            bl_sc = {k: v * factor for k, v in bl_map.items()}
            w_sc = em.select_skill_blend_weights(y_sc, b_sc, a_sc, bl_sc)
            self.assertEqual(w_sc, w_ref, f"scale invariance violated at factor={factor}")

        # Nested mapping {target: {horizon: arr}} produces identical results!
        w_nested = em.select_skill_blend_weights(
            {"t_good": {1: y}},
            {"t_good": {1: base_good}},
            {"t_good": {1: art_good}},
            {"t_good": {1: bl}},
        )
        self.assertEqual(w_nested[("t_good", 1)], w_ref[("t_good", 1)])

    def test_calibrate_artifact_residuals_positive_scale_probe_invariance_and_clamped_shift(self) -> None:
        em = _load_ecotk_models()
        rng = np.random.default_rng(505)
        n = 150
        bl = np.linspace(10.0, 20.0, n)
        r_art = rng.normal(0.0, 1.2, size=n)
        art = bl + r_art

        # 1) Adversarial negatively-correlated residual tail (r_y = -4.0 * r_art + bias + noise)
        r_y_adv = -4.0 * r_art + 2.5 + rng.normal(0.0, 0.2, size=n)
        y_adv = bl + r_y_adv

        # 2) Over-amplified residual tail (r_y = 3.0 * r_art - 1.0) -> clamps to scale_max
        r_y_hi = 3.0 * r_art - 1.0 + rng.normal(0.0, 0.1, size=n)
        y_hi = bl + r_y_hi

        # 3) Well-behaved damped residual (r_y = 0.7 * r_art + 0.5) -> interior scale in (0.25, 1.50)
        r_y_mid = 0.7 * r_art + 0.5 + rng.normal(0.0, 0.1, size=n)
        y_mid = bl + r_y_mid

        # 4) Sparse NaNs & all-NaN cell
        y_mid_nan = y_mid.copy()
        y_mid_nan[::2] = np.nan
        y_allnan = np.full(n, np.nan)

        alpha = 10.0
        s_min, s_max = 0.25, 1.50
        cal = em.calibrate_artifact_residuals(
            {
                ("t_adv", 1): y_adv,
                ("t_hi", 1): y_hi,
                ("t_mid", 1): y_mid,
                ("t_nan", 3): y_mid_nan,
                ("t_empty", 7): y_allnan,
            },
            {
                ("t_adv", 1): art,
                ("t_hi", 1): art,
                ("t_mid", 1): art,
                ("t_nan", 3): art,
                ("t_empty", 7): art,
            },
            {
                ("t_adv", 1): bl,
                ("t_hi", 1): bl,
                ("t_mid", 1): bl,
                ("t_nan", 3): bl,
                ("t_empty", 7): bl,
            },
            alpha=alpha,
            scale_min=s_min,
            scale_max=s_max,
        )

        # Strictly positive clamped scale on adversarial negative correlation!
        sc_adv, sh_adv = cal[("t_adv", 1)]
        self.assertEqual(sc_adv, s_min)
        self.assertGreater(sc_adv, 0.0)
        expected_sh_adv = float(np.sum(r_y_adv - sc_adv * r_art) / (n + alpha))
        self.assertAlmostEqual(sh_adv, expected_sh_adv, places=12)

        # Counterfactual action-probe sign invariance: positive delta in art MUST stay strictly positive!
        bl0 = 15.0
        art_u0, art_u1 = 16.0, 18.5  # counterfactual action raises artifact prediction by +2.5
        cal_u0 = bl0 + sc_adv * (art_u0 - bl0) + sh_adv
        cal_u1 = bl0 + sc_adv * (art_u1 - bl0) + sh_adv
        self.assertGreater(cal_u1 - cal_u0, 0.0)
        self.assertAlmostEqual(cal_u1 - cal_u0, sc_adv * (art_u1 - art_u0), places=12)

        # Clamped to scale_max on 3x residual & exact shift refit at scale_max!
        sc_hi, sh_hi = cal[("t_hi", 1)]
        self.assertEqual(sc_hi, s_max)
        expected_sh_hi = float(np.sum(r_y_hi - sc_hi * r_art) / (n + alpha))
        self.assertAlmostEqual(sh_hi, expected_sh_hi, places=12)

        # Interior scale on damped signal & exact shift refit!
        sc_mid, sh_mid = cal[("t_mid", 1)]
        self.assertGreater(sc_mid, 0.55)
        self.assertLess(sc_mid, 0.85)
        expected_sh_mid = float(np.sum(r_y_mid - sc_mid * r_art) / (n + alpha))
        self.assertAlmostEqual(sh_mid, expected_sh_mid, places=12)

        # Sparse NaN & empty cells handled cleanly (empty -> exact identity (1.0, 0.0))!
        sc_nan, sh_nan = cal[("t_nan", 3)]
        self.assertTrue(s_min <= sc_nan <= s_max)
        self.assertTrue(math.isfinite(sh_nan))
        self.assertEqual(cal[("t_empty", 7)], (1.0, 0.0))

        # Scale invariance/equivariance under 1000x and 0.001x target rescaling!
        for factor in (1000.0, 0.001):
            cal_f = em.calibrate_artifact_residuals(
                {("t_mid", 1): y_mid * factor},
                {("t_mid", 1): art * factor},
                {("t_mid", 1): bl * factor},
                alpha=alpha,
                scale_min=s_min,
                scale_max=s_max,
            )
            sc_f, sh_f = cal_f[("t_mid", 1)]
            self.assertAlmostEqual(sc_f, sc_mid, places=10)
            self.assertAlmostEqual(sh_f, sh_mid * factor, places=8)

        # Large alpha shrinks smoothly toward identity (1.0, 0.0)!
        cal_shrink = em.calibrate_artifact_residuals(
            {("t_adv", 1): y_adv},
            {("t_adv", 1): art},
            {("t_adv", 1): bl},
            alpha=1e7,
            scale_min=s_min,
            scale_max=s_max,
        )
        sc_shr, sh_shr = cal_shrink[("t_adv", 1)]
        self.assertAlmostEqual(sc_shr, 1.0, places=3)
        self.assertAlmostEqual(sh_shr, 0.0, places=3)

        # Non-positive scale_min is strictly forbidden!
        with self.assertRaises(ValueError):
            em.calibrate_artifact_residuals(
                {("t_mid", 1): y_mid},
                {("t_mid", 1): art},
                {("t_mid", 1): bl},
                scale_min=0.0,
            )


if __name__ == "__main__":
    unittest.main()
