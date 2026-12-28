"""V35 WS-5 comprehensive regression & contract tests: Mode B CompiledPolicyProof, neural/causality/acquire SSoT,
durable verify_failed & RunWriterLease CAS in Service/fold, and Colab release pipeline.
"""

from __future__ import annotations

import copy
import importlib.util
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes.models import acquire as acq
from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import cache as cache_mod
from ecogym.episodes.models import catalog as catalog_mod
from ecogym.episodes.models import client_shim as client_shim_mod
from ecogym.episodes.models import policy_contract as pc
from ecogym.episodes.models import sequence_features as sf
from ecogym.episodes.models import tabular_features as tf
from ecogym.episodes.models import worker_main as wm
from ecogym.evolution import fold as evo_fold
from ecogym.evolution.loop import EvolveConfig
from ecogym.kernel.ledger import Ledger
from ecogym.service import Service

REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASE_SCRIPT_PATH = REPO_ROOT / "scripts" / "build_colab_release.py"


def _load_release_module():
    spec = importlib.util.spec_from_file_location("_test_v35_build_colab_release", RELEASE_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


class TestV35C4CompiledPolicyProof(unittest.TestCase):
    """C4: CompiledPolicyProof is strictly disjoint from TrainRequest/config; unmasked pooled GBDT -> False."""

    def test_unmasked_pooled_multitarget_gbdt_and_builtin_emit_false_proof(self) -> None:
        rng = np.random.default_rng(7)
        n = 64
        x_base = rng.normal(size=(n, 3))
        # Pooled multi-target dataset: 2 one-hot target columns at indices [3, 4], single scalar y
        t_idx = np.arange(n) % 2
        oh = np.eye(2, dtype=np.float64)[t_idx]
        x = np.hstack([x_base, oh])
        y = 0.7 * x[:, 0] - 0.4 * x[:, 1] + 0.3 * x[:, 2] + 0.1 * rng.normal(size=n)

        # Request config mimics broker.py:5916-5931 copying per_target_masked_indices from feature_schema
        req_cfg: dict[str, Any] = {
            "action_policy": {"y0": {"u0": "masked"}, "y1": {"u1": "masked"}},
            "target_onehot_names": ["y0", "y1"],
            "target_onehot_indices": [3, 4],
            "per_target_masked_indices": {"y0": [1], "y1": [2]},
            "per_target_input_masks": [[1.0, 0.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0, 1.0]],
        }

        # 1) Echoed request keys in saved_cfg_in MUST NEVER certify enforcement in _compute_tabular_policy_enforced!
        self.assertFalse(
            wm._compute_tabular_policy_enforced(
                req_cfg,
                dict(req_cfg),
                {},
                n_input_features=5,
            )
        )

        # 2) Live pooled multi-target builtin_ridge_mlp & (if installed) lightgbm/xgboost/catboost
        trainers_to_check = ["builtin_ridge_mlp"]
        for g_name in ("lightgbm", "xgboost", "catboost"):
            if _has_module(g_name):
                trainers_to_check.append(g_name)

        with tempfile.TemporaryDirectory() as tmp:
            for tr in trainers_to_check:
                with self.subTest(trainer=tr):
                    out_dir = Path(tmp) / f"pooled_{tr}"
                    res = wm._save_standalone_artifact(
                        tr,
                        "tabular_regressor",
                        {"X_train": x, "y_train": y},
                        out_dir,
                        device="cpu",
                        config=req_cfg,
                        seed=11,
                    )
                    self.assertIs(res["action_policy_enforced"], False, res)
                    self.assertIs(res["config"]["action_policy_enforced"], False, res)
                    self.assertIs(res["metrics"]["action_policy_enforced"], False, res)
                    # CompiledPolicyProof is persisted separately from request config
                    self.assertNotIn("compiled_policy_proof", res["config"])
                    proof = res.get("compiled_policy_proof")
                    self.assertIsInstance(proof, dict)
                    self.assertIs(proof["enforced"], False, proof)
                    self.assertIs(proof["masked_policy_requested"], True)
                    self.assertIs(proof["masked_policy_compiled"], False)
                    self.assertEqual(res["metrics"]["compiled_policy_proof"], proof)
                    self.assertTrue(proof["reasons"])

    def test_live_broker_train_standalone_pooled_gbdt_persists_false_proof_and_blocks_safe_list(self) -> None:
        rng = np.random.default_rng(19)
        n = 60
        cols = ["y0", "y1", "env0", "u0", "u1"]
        fcols = ["env0", "u0", "u1"]
        vals = rng.normal(size=(n, len(cols)))
        fut = rng.normal(size=(n, 2, len(fcols)))
        spec = {
            "task": "t_pooled",
            "step": "1h",
            "targets": ["y0", "y1"],
            "horizons": [1, 2],
            "season_steps": 24,
            "columns": [
                {"name": "y0", "role": "target"},
                {"name": "y1", "role": "target"},
                {"name": "env0", "role": "environment"},
                {"name": "u0", "role": "action"},
                {"name": "u1", "role": "action"},
            ],
            "known_future_columns": list(fcols),
            "known_future_specs": [
                {"name": "env0", "role": "environment"},
                {"name": "u0", "role": "action"},
                {"name": "u1", "role": "action"},
            ],
        }
        item = {
            "task_id": "t_pooled",
            "values": vals,
            "columns": cols,
            "fit_future": fut,
            "future_columns": fcols,
            "spec": spec,
        }
        pol = {"y0": {"u0": "masked"}, "y1": {"u1": "masked"}}
        x_tr, y_tr, fschema = tf.build_tabular_train_dataset([item], action_policy=pol)
        self.assertIn("per_target_masked_indices", fschema)
        self.assertGreaterEqual(len(fschema.get("target_onehot_indices") or ()), 2)

        trainer = "lightgbm" if _has_module("lightgbm") else "builtin_ridge_mlp"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = artifacts_mod.ArtifactStore(root / "arts")
            cache = cache_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(device="cpu", cache=cache, artifacts=arts)
            try:
                manifest = broker.train_standalone(
                    name="pooled_unmasked",
                    kind="tabular_regressor",
                    trainer=trainer,
                    train_data={"X_train": x_tr, "y_train": y_tr},
                    feature_schema=fschema,
                    action_policy=pol,
                    train_tasks=["t_pooled"],
                    seed=0,
                    device="cpu",
                )
                self.assertIs(manifest["action_policy_enforced"], False, manifest)
                proof = manifest.get("compiled_policy_proof")
                self.assertIsInstance(proof, dict)
                self.assertIs(proof["enforced"], False)
                self.assertNotIn("compiled_policy_proof", manifest["config"])
                self.assertEqual(manifest["metrics"]["compiled_policy_proof"], proof)

                # Safe listing MUST exclude this unenforced pooled model!
                safe_list = broker._list_compliant_artifacts(arts, None, include_unsafe=False)
                self.assertEqual([a["digest"] for a in safe_list], [])
                all_list = broker._list_compliant_artifacts(arts, None, include_unsafe=True)
                self.assertEqual(len(all_list), 1)
                self.assertIs(all_list[0]["action_policy_enforced"], False)
                self.assertIs(all_list[0]["compiled_policy_proof"]["enforced"], False)
                self.assertIs(all_list[0]["safe_for_inference"], False)
            finally:
                broker.close()

    def test_single_target_compiled_kept_cols_emits_true_proof(self) -> None:
        rng = np.random.default_rng(23)
        x = rng.normal(size=(60, 4))
        y = 1.5 * x[:, 0] - 0.5 * x[:, 1] + 0.1 * rng.normal(size=60)
        req_cfg = {
            "action_policy": {"y0": {"u0": "masked"}},
            "trained_targets": ["y0"],
            "per_target_masked_indices": {"y0": [2]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            res = wm._save_standalone_artifact(
                "builtin_ridge_mlp",
                "tabular_regressor",
                {"X_train": x, "y_train": y},
                Path(tmp) / "single_masked",
                device="cpu",
                config=req_cfg,
                seed=3,
            )
            self.assertIs(res["action_policy_enforced"], True, res)
            proof = res["compiled_policy_proof"]
            self.assertIs(proof["enforced"], True)
            self.assertEqual(proof["mechanism"], "column_drop")
            self.assertEqual(proof["kept_cols_dropped_count"], 1)

    def test_partial_global_and_unknown_n_features_masks_never_overcertify(self) -> None:
        # (a) Multi-output partial kept_cols: T1 dropped 1 col, T2 dropped 0 cols -> MUST be False!
        req_a = {
            "action_policy": {"T1": {"a1": "masked"}, "T2": {"a2": "masked"}},
            "trained_targets": ["T1", "T2"],
        }
        entry_a = {"kind": "sk_multi", "kept_cols": [[0, 1], [0, 1, 2]]}
        proof_a = pc.build_tabular_policy_proof(req_a, trainer="lightgbm", entry_obj=entry_a, n_input_features=3)
        self.assertIs(proof_a.enforced, False)
        self.assertEqual(proof_a.compiled_masked_targets, ("T1",))
        self.assertFalse(
            wm._compute_tabular_policy_enforced(req_a, {"kept_cols": [[0, 1], [0, 1, 2]]}, {}, n_input_features=3)
        )

        # (b) Pooled one-hot non-TabM partial global drop (end-to-end _save_standalone_artifact):
        # col 0 dropped globally via input_mask=[0,1,1,1,1], leaving T1 col 1 and T2 col 2 LIVE -> MUST be False!
        rng = np.random.default_rng(31)
        x_b = rng.normal(size=(60, 5))
        x_b[:, 3] = (np.arange(60) % 2 == 0).astype(float)
        x_b[:, 4] = (np.arange(60) % 2 == 1).astype(float)
        y_b = rng.normal(size=60)
        req_b = {
            "target_onehot_names": ["T1", "T2"],
            "target_onehot_indices": [3, 4],
            "action_policy": {"*": {"a0": "masked"}, "T1": {"a1": "masked"}, "T2": {"a2": "masked"}},
            "per_target_masked_indices": {"T1": [0, 1], "T2": [0, 2]},
            "input_mask": [0.0, 1.0, 1.0, 1.0, 1.0],
        }
        with tempfile.TemporaryDirectory() as tmp:
            res_b = wm._save_standalone_artifact(
                "builtin_ridge_mlp",
                "tabular_regressor",
                {"X_train": x_b, "y_train": y_b},
                Path(tmp) / "pooled_partial_global",
                device="cpu",
                config=req_b,
                seed=5,
            )
            self.assertIs(res_b["action_policy_enforced"], False, res_b)
            self.assertIs(res_b["compiled_policy_proof"]["enforced"], False, res_b)
            self.assertEqual(res_b["compiled_policy_proof"]["compiled_masked_targets"], [])

        # (c) n_input_features=None with 0-drop kept_cols -> MUST fail closed!
        req_c = {"action_policy": {"T1": {"a1": "masked"}}, "trained_targets": ["T1"]}
        proof_c = pc.build_tabular_policy_proof(
            req_c, trainer="lightgbm", entry_obj={"kind": "lightgbm", "kept_cols": [[0, 1, 2]]}, n_input_features=None
        )
        self.assertIs(proof_c.enforced, False)
        self.assertFalse(
            wm._compute_tabular_policy_enforced(req_c, {"kept_cols": [[0, 1, 2]]}, {}, n_input_features=None)
        )

        # (d1) Partial pytorch_tabm_multi col_archs: only T1 has zero mask, T2 is all ones -> MUST be False!
        entry_d1 = {
            "kind": "pytorch_tabm_multi",
            "models": [
                {"arch_cfg": {"input_mask": [0.0, 1.0, 1.0]}},
                {"arch_cfg": {"input_mask": [1.0, 1.0, 1.0]}},
            ],
        }
        proof_d1 = pc.build_tabular_policy_proof(req_a, trainer="tabm", entry_obj=entry_d1, n_input_features=3)
        self.assertIs(proof_d1.enforced, False)
        self.assertEqual(proof_d1.compiled_masked_targets, ("T1",))
        self.assertFalse(
            wm._compute_tabular_policy_enforced(
                req_a,
                {"col_arch_cfgs": [{"input_mask": [0.0, 1.0, 1.0]}, {"input_mask": [1.0, 1.0, 1.0]}]},
                {},
                n_input_features=3,
            )
        )

        # (d2) Wildcard "*" per_target_input_masks where row 1 has no zeros -> MUST be False!
        req_d2 = {"action_policy": {"*": {"a1": "masked"}}, "target_onehot_names": ["T1", "T2"]}
        entry_d2 = {
            "kind": "pytorch_tabm",
            "arch_cfg": {"per_target_input_masks": [[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]]},
        }
        proof_d2 = pc.build_tabular_policy_proof(req_d2, trainer="tabm", entry_obj=entry_d2, n_input_features=3)
        self.assertIs(proof_d2.enforced, False)
        self.assertEqual(proof_d2.compiled_masked_targets, ("T1",))
        self.assertFalse(
            wm._compute_tabular_policy_enforced(
                req_d2,
                {"arch_cfg": {"per_target_input_masks": [[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]]}},
                {},
                n_input_features=3,
            )
        )


class TestV35ProbeAutoInferenceRemoved(unittest.TestCase):
    """RC-2.3: spec['probes'] auto-inference is strictly deleted; only explicit action_policy is honored."""

    def test_sequence_and_tabular_ignore_spec_probes_completely(self) -> None:
        spec_with_probes = {
            "task": "synth",
            "step": "1d",
            "targets": ["y0", "y1"],
            "horizons": [1, 2],
            "columns": [
                {"name": "y0", "role": "target"},
                {"name": "y1", "role": "target"},
                {"name": "u0", "role": "action"},
                {"name": "u1", "role": "action"},
            ],
            "known_future_columns": ["u0", "u1"],
            "known_future_specs": [
                {"name": "u0", "role": "action"},
                {"name": "u1", "role": "action"},
            ],
            "probes": [
                {"name": "p0", "target": "y0", "column": "u0", "expected_sign": 1},
                {"name": "p1", "target": "y0", "column": "u1", "expected_sign": 0},
                {"name": "p2", "target": "y1", "column": "u0", "expected_sign": -1},
            ],
        }
        pol_seq, mask_seq = sf.infer_sequence_sign_policy_from_specs([spec_with_probes])
        self.assertEqual(pol_seq, {})
        self.assertEqual(mask_seq, {})

        pol_tab, mask_tab = tf.infer_action_policy_from_specs([spec_with_probes])
        self.assertEqual(pol_tab, {})
        self.assertEqual(mask_tab, {})

        # Explicit agent-authored action_policy STILL works cleanly.
        spec_explicit = {**spec_with_probes, "action_policy": {"y0": {"u0": "positive", "u1": "masked"}}}
        pol_s2, _ = sf.infer_sequence_sign_policy_from_specs([spec_explicit])
        pol_t2, _ = tf.infer_action_policy_from_specs([spec_explicit])
        self.assertEqual(pol_s2, {"y0": {"u0": "positive", "u1": "masked"}})
        self.assertEqual(pol_t2, {"y0": {"u0": "positive", "u1": "masked"}})


class TestV35H13TabMNetMonotoneWeightDecayAndNoDoubleFire(unittest.TestCase):
    """H13 & M9: TabMNet excludes monotone weights from AdamW decay and prevents dual-head double-firing."""

    def test_remap_tabm_policy_config_remaps_all_feature_indexed_fields(self) -> None:
        cfg = {
            "input_mask": [1.0, 0.0, 1.0, 1.0, 1.0],
            "action_feature_indices": [0, 1, 2],
            "monotone_signs": [1, 0, -1, 0, 0],
            "target_onehot_indices": [3, 4],
            "per_target_input_masks": [[1, 0, 1, 1, 1], [1, 0, 0, 1, 1]],
            "per_target_masked_indices": {"y0": [1], "y1": [1, 2]},
            "per_target_monotone_signs": {"y0": {"0": 1.0, "1": -1.0}, "y1": {"2": -1.0}},
        }
        remapped = wm._remap_tabm_policy_config_for_kept_cols(cfg, [0, 2, 3, 4], 5)
        self.assertEqual(remapped["input_mask"], [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(remapped["action_feature_indices"], [0, 1])
        self.assertEqual(remapped["monotone_signs"], [1, -1, 0, 0])
        self.assertEqual(remapped["target_onehot_indices"], [2, 3])
        self.assertEqual(remapped["per_target_masked_indices"], {"y0": [], "y1": [1]})
        self.assertEqual(remapped["per_target_monotone_signs"], {"y0": {"0": 1.0}, "y1": {"1": -1.0}})

    @unittest.skipUnless(_has_module("torch"), "requires torch")
    def test_tabm_monotone_weight_decay_does_not_inflate_softplus_and_no_double_fire(self) -> None:
        import torch

        rng = np.random.default_rng(42)
        n = 80
        x = rng.normal(size=(n, 4)).astype(np.float64)
        # Zero-signal target: old AdamW weight_decay on raw w=-2.0 inflated softplus(w) 5.5x toward 0.693!
        y = np.zeros(n, dtype=np.float64)
        entry = wm._fit_pytorch_tabm(
            x,
            y,
            device="cpu",
            seed=7,
            config={
                "epochs": 40,
                "lr": 0.05,
                "weight_decay": 0.1,
                "early_stopping": False,
                "monotone_signs": [1, 0, 0, 0],
            },
        )
        net = entry["net"]
        with torch.no_grad():
            eff_w = float(torch.nn.functional.softplus(net.mono_linear.weight[0, 0]).item())
        init_sp = float(np.log1p(np.exp(-2.0)))  # ~0.1269
        # With weight_decay=0.0 on raw w + L2 on softplus(w), eff_w MUST shrink (not inflate toward 0.693)!
        self.assertLessEqual(eff_w, init_sp + 0.03, f"Monotone head inflated under AdamW weight_decay: {eff_w}")

        # Same check for per-target pt_mono_weight
        oh = np.eye(2, dtype=np.float64)[np.arange(n) % 2]
        x_pt = np.hstack([x[:, :2], oh])
        entry_pt = wm._fit_pytorch_tabm(
            x_pt,
            y,
            device="cpu",
            seed=9,
            config={
                "epochs": 40,
                "lr": 0.05,
                "weight_decay": 0.1,
                "early_stopping": False,
                "target_onehot_indices": [2, 3],
                "target_onehot_names": ["t0", "t1"],
                "per_target_monotone_signs": {"t0": {"0": 1.0}, "t1": {"1": -1.0}},
            },
        )
        net_pt = entry_pt["net"]
        with torch.no_grad():
            eff_pt_0 = float(torch.nn.functional.softplus(net_pt.pt_mono_weight[0, 0]).item())
            eff_pt_1 = float(torch.nn.functional.softplus(net_pt.pt_mono_weight[1, 1]).item())
        self.assertLessEqual(eff_pt_0, init_sp + 0.03, f"pt_mono_weight[0,0] inflated: {eff_pt_0}")
        self.assertLessEqual(eff_pt_1, init_sp + 0.03, f"pt_mono_weight[1,1] inflated: {eff_pt_1}")

        # M9: Overlapping global monotone_signs and per_target_monotone_signs MUST NOT double-fire!
        net_overlap = wm._build_pytorch_tabm_net(
            in_features=4,
            out_dim=1,
            monotone_signs=[1, 0, 0, 0],
            target_onehot_indices=[2, 3],
            per_target_input_masks=[[1, 1, 1, 1], [1, 1, 1, 1]],
            per_target_monotone_signs=[[1, 0, 0, 0], [1, 0, 0, 0]],
        )
        self.assertTrue(net_overlap._has_monotone)
        self.assertFalse(net_overlap._has_pt_monotone)


class TestV35H14TimesFM25CausalityAndPolicy(unittest.TestCase):
    """H14: timesfm25 XReg strict per-origin causality, string mask fix, control_blind weather & fallback guard."""

    def test_timesfm25_batch_size_1_equals_batched_per_origin_causality(self) -> None:
        calls: list[tuple[str, list[str]]] = []

        class _FakeTimesFM:
            def forecast(self, horizon: int, inputs: list[np.ndarray]) -> tuple[np.ndarray, None]:
                calls.append(("univar", []))
                out = np.array([[float(np.mean(a)) + h for h in range(1, horizon + 1)] for a in inputs])
                return out, None

            def forecast_with_covariates(
                self,
                inputs: list[np.ndarray],
                dynamic_numerical_covariates: dict[str, list[np.ndarray]],
                horizon: int = 2,
                **_kw: Any,
            ) -> tuple[np.ndarray, None]:
                keys = sorted(dynamic_numerical_covariates.keys())
                calls.append(("xreg", keys))
                outs = []
                for idx, a in enumerate(inputs):
                    cov_shift = sum(float(np.mean(dynamic_numerical_covariates[k][idx])) for k in keys)
                    # Add explicit +10.0 marker whenever xreg runs so leakage from origin 1 -> origin 0 is unmistakable
                    outs.append([float(np.mean(a)) + 10.0 + cov_shift + h for h in range(1, horizon + 1)])
                return np.asarray(outs, dtype=np.float64), None

        spec = {
            "targets": ["y0"],
            "horizons": [1, 2],
            "columns": [
                {"name": "y0", "role": "target"},
                {"name": "weather", "role": "environment"},
            ],
            "known_future_columns": ["weather"],
            "known_future_specs": [{"name": "weather", "role": "environment"}],
        }
        # Origin 0 has CONSTANT covariate (std==0); Origin 1 has VARYING covariate (std>0)
        win = np.zeros((2, 12, 2), dtype=np.float64)
        win[0, :, 0] = 5.0
        win[0, :, 1] = 3.0  # constant past
        win[1, :, 0] = 5.0
        win[1, :, 1] = np.linspace(0.0, 10.0, 12)  # varying past

        fut = np.zeros((2, 2, 1), dtype=np.float64)
        fut[0, :, 0] = 3.0  # constant future -> origin 0 full_cov has std == 0!
        fut[1, :, 0] = [11.0, 12.0]  # varying future -> origin 1 full_cov has std > 0!
        f2p = np.array([1], dtype=np.int64)

        with mock.patch.object(wm, "_load_timesfm", return_value=_FakeTimesFM()):
            pred_single, _ = wm._run_tsfm_batch(
                "timesfm25", win[:1], spec, device="cpu", params={"batch_size": 4},
                future_covariates=fut[:1], future_to_past_col_map=f2p,
            )
            pred_batch, ginfo_batch = wm._run_tsfm_batch(
                "timesfm25", win, spec, device="cpu", params={"batch_size": 4},
                future_covariates=fut, future_to_past_col_map=f2p,
            )

        # Strict causal origin independence: origin 0 MUST match batch-size-1 exactly (not polluted by origin 1!)
        np.testing.assert_allclose(pred_batch[0], pred_single[0], atol=1e-12)
        self.assertTrue(ginfo_batch.get("xreg_used"))
        # Origin 1 DID use xreg (+10 marker), origin 0 did NOT
        self.assertGreater(float(pred_batch[1, 0, 0] - pred_batch[0, 0, 0]), 8.0)

    def test_timesfm25_string_mask_control_blind_weather_and_fallback_zero_guard(self) -> None:
        seen_keys: list[list[str]] = []

        class _FakeTimesFM:
            def __init__(self, fail_xreg: bool = False) -> None:
                self.fail_xreg = fail_xreg

            def forecast(self, horizon: int, inputs: list[np.ndarray]) -> tuple[np.ndarray, None]:
                return np.full((len(inputs), horizon), 1.5, dtype=np.float64), None

            def forecast_with_covariates(
                self,
                inputs: list[np.ndarray],
                dynamic_numerical_covariates: dict[str, list[np.ndarray]],
                horizon: int = 2,
                **_kw: Any,
            ) -> tuple[np.ndarray, None]:
                if self.fail_xreg:
                    raise RuntimeError("xreg boom")
                seen_keys.append(sorted(dynamic_numerical_covariates.keys()))
                return np.full((len(inputs), horizon), 2.5, dtype=np.float64), None

        spec = {
            "targets": ["y0"],
            "horizons": [1, 2],
            "columns": [
                {"name": "y0", "role": "target"},
                {"name": "h", "role": "environment"},
                {"name": "heating", "role": "action"},
            ],
            "known_future_columns": ["h", "heating"],
            "known_future_specs": [
                {"name": "h", "role": "environment"},
                {"name": "heating", "role": "action"},
            ],
        }
        win = np.zeros((1, 12, 3), dtype=np.float64)
        win[0, :, 1] = np.linspace(0.0, 5.0, 12)
        win[0, :, 2] = np.linspace(0.0, 3.0, 12)
        fut = np.array([[[6.0, 4.0], [7.0, 5.0]]], dtype=np.float64)
        f2p = np.array([1, 2], dtype=np.int64)

        # 1) String mask_future_columns="heating" masks ONLY "heating", NOT char "h"!
        seen_keys.clear()
        with mock.patch.object(wm, "_load_timesfm", return_value=_FakeTimesFM()):
            wm._run_tsfm_batch(
                "timesfm25", win, spec, device="cpu",
                params={"mask_future_columns": "heating", "batch_size": 2},
                future_covariates=fut, future_to_past_col_map=f2p,
            )
        self.assertEqual(seen_keys, [["cov_0_h"]])

        # 2) control_blind=True keeps safe environment covariate "h" while masking action "heating" & unnamed fut!
        seen_keys.clear()
        fut_extra = np.concatenate([fut, np.full((1, 2, 1), 9.0)], axis=2)  # 3rd channel unnamed
        with mock.patch.object(wm, "_load_timesfm", return_value=_FakeTimesFM()):
            wm._run_tsfm_batch(
                "timesfm25", win, spec, device="cpu",
                params={"control_blind": True, "batch_size": 2},
                future_covariates=fut_extra, future_to_past_col_map=np.array([1, 2, -1], dtype=np.int64),
            )
        self.assertEqual(seen_keys, [["cov_0_h"]])

        # 3) Univariate fallback on xreg error passes future_covariates=None to _apply_tsfm_nonneg_zero_guard!
        guard_calls: list[Any] = []
        orig_guard = wm._apply_tsfm_nonneg_zero_guard

        def _spy_guard(*args: Any, **kwargs: Any) -> None:
            guard_calls.append(kwargs.get("future_covariates"))
            return orig_guard(*args, **kwargs)

        with (
            mock.patch.object(wm, "_load_timesfm", return_value=_FakeTimesFM(fail_xreg=True)),
            mock.patch.object(wm, "_apply_tsfm_nonneg_zero_guard", side_effect=_spy_guard),
        ):
            _, ginfo_fb = wm._run_tsfm_batch(
                "timesfm25", win, spec, device="cpu", params={"batch_size": 2},
                future_covariates=fut, future_to_past_col_map=f2p,
            )
        self.assertFalse(ginfo_fb.get("xreg_used"))
        self.assertEqual(guard_calls, [None])


class TestV35M8M9FanOutVramAndSSoT(unittest.TestCase):
    """M8 & M9: Built-in seq name-mapped control_mask fan-out, ONNX u_fut, VRAM offload, regime SSoT."""

    def test_regime_helpers_are_single_ssot_imports(self) -> None:
        self.assertIs(wm.parse_step_seconds, sf.parse_step_seconds)
        self.assertIs(wm.canonical_regime_key, sf.canonical_regime_key)

    def test_builtin_seq_control_mask_fanout_name_maps_and_fails_closed(self) -> None:
        rng = np.random.default_rng(31)
        hist = rng.normal(size=(48, 2))
        fut = rng.normal(size=(48, 2, 2))
        spec_train = {
            "targets": ["y0", "y1"],
            "horizons": [1, 2],
            "columns": [
                {"name": "y0", "role": "target"},
                {"name": "y1", "role": "target"},
                {"name": "u0", "role": "action"},
                {"name": "u1", "role": "action"},
            ],
            "known_future_columns": ["u0", "u1"],
            "known_future_specs": [
                {"name": "u0", "role": "action"},
                {"name": "u1", "role": "action"},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "bseq"
            res = wm._save_standalone_artifact(
                "builtin_ridge_mlp",
                "sequence_multivariate",
                {"history": hist, "future": fut},
                out_dir,
                device="cpu",
                config={"lookback": 8},
                seed=5,
                spec=spec_train,
            )
            manifest = {
                "kind": "sequence_multivariate",
                "trainer": "builtin_ridge_mlp",
                "config": res["config"],
                "feature_schema": {},
            }
            wpath = Path(res["weights_path"])
            # Request targets in REVERSED order with control_mask allowing only u0 for y0 and only u1 for y1
            spec_req = {**spec_train, "targets": ["y1", "y0"]}
            base_f = np.ones((2, 2), dtype=np.float64)
            pert_u0 = base_f.copy()
            pert_u0[:, 0] += 5.0
            pert_u1 = base_f.copy()
            pert_u1[:, 1] += 5.0
            cm = {"y0": ["u0"], "y1": ["u1"]}

            a0, m0 = wm._predict_from_artifact(
                wpath, manifest, {"history_tail": hist[-12:], "future": base_f},
                device="cpu", spec=spec_req, future_columns=["u0", "u1"], control_mask=cm,
            )
            a_u0, _ = wm._predict_from_artifact(
                wpath, manifest, {"history_tail": hist[-12:], "future": pert_u0},
                device="cpu", spec=spec_req, future_columns=["u0", "u1"], control_mask=cm,
            )
            a_u1, _ = wm._predict_from_artifact(
                wpath, manifest, {"history_tail": hist[-12:], "future": pert_u1},
                device="cpu", spec=spec_req, future_columns=["u0", "u1"], control_mask=cm,
            )
            self.assertEqual(m0["targets"], ["y1", "y0"])
            # y1 (index 0) must be invariant to u0; y0 (index 1) must be invariant to u1!
            np.testing.assert_allclose(a0["forecasts"][0], a_u0["forecasts"][0], atol=1e-12)
            np.testing.assert_allclose(a0["forecasts"][1], a_u1["forecasts"][1], atol=1e-12)

            # Fail-closed when future_columns missing and control_mask has non-empty allowed list
            spec_nofcols = {"targets": ["y0", "y1"], "horizons": [1, 2]}
            with self.assertRaises(ValueError):
                wm._predict_from_artifact(
                    wpath, manifest, {"history_tail": hist[-12:], "future": base_f},
                    device="cpu", spec=spec_nofcols, future_columns=None, control_mask=cm,
                )

    def test_onnx_control_mask_handles_non_hardcoded_future_input_name_u_fut(self) -> None:
        seen_feeds: list[dict[str, np.ndarray]] = []

        class _FakeSession:
            def run(self, _outs: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
                seen_feeds.append({k: np.asarray(v).copy() for k, v in feed.items()})
                u_f = feed["u_fut"]
                # Return (1, 2, 2): target 0 depends on u0, target 1 depends on u1
                out = np.zeros((1, 2, 2), dtype=np.float32)
                out[0, 0, :] = u_f[0, :, 0]
                out[0, 1, :] = u_f[0, :, 1]
                return [out]

        fake_loaded = {
            "kind": "onnx",
            "session": _FakeSession(),
            "inputs": [
                ("history", "tensor(float)", [1, 8, 2]),
                ("u_fut", "tensor(float)", [1, 2, 2]),
            ],
            "output_kind": "forecasts",
            "output_layout": "targets_first",
            "manifest_kind": "sequence_onnx",
            "trained_targets": ["y0", "y1"],
            "trained_horizons": [1, 2],
            "device_used": "cpu",
        }
        spec = {
            "targets": ["y0", "y1"],
            "horizons": [1, 2],
            "known_future_columns": ["u0", "u1"],
            "known_future_specs": [{"name": "u0", "role": "action"}, {"name": "u1", "role": "action"}],
        }
        arrays = {
            "history": np.ones((8, 2), dtype=np.float32) * 2.0,
            "u_fut": np.array([[3.0, 7.0], [4.0, 8.0]], dtype=np.float32),
        }
        with mock.patch.object(wm, "_load_artifact_model_cached", return_value=fake_loaded):
            out, _ = wm._predict_from_artifact(
                Path("/tmp/fake.onnx"),
                {"kind": "sequence_onnx", "config": {}, "feature_schema": {}},
                arrays,
                device="cpu",
                spec=spec,
                future_columns=["u0", "u1"],
                control_mask={"y0": ["u0"], "y1": []},
            )
        # Fan-out masked non-hardcoded u_fut separately per target group
        self.assertEqual(len(seen_feeds), 2)
        np.testing.assert_allclose(seen_feeds[0]["u_fut"][0], [[3.0, 0.0], [4.0, 0.0]], atol=1e-6)
        np.testing.assert_allclose(seen_feeds[1]["u_fut"][0], [[0.0, 0.0], [0.0, 0.0]], atol=1e-6)
        # y0 keeps u0=[3, 4], y1 masked -> [0, 0]
        np.testing.assert_allclose(out["forecasts"][0], [3.0, 4.0], atol=1e-6)
        np.testing.assert_allclose(out["forecasts"][1], [0.0, 0.0], atol=1e-6)

    def test_release_model_cache_offloads_gpu_sessions_and_fit_calls_eviction(self) -> None:
        moved_to: list[str] = []

        class _FakeNet:
            def to(self, target: str) -> _FakeNet:
                moved_to.append(target)
                return self

        wm._SESSIONS["test_sid"] = {"h1": {"kind": "pytorch_tabm", "net": _FakeNet(), "device": "cuda"}}
        try:
            wm._release_model_cache()
            self.assertEqual(moved_to, ["cpu"])
            self.assertEqual(wm._SESSIONS["test_sid"]["h1"]["device"], "cpu")
        finally:
            wm._SESSIONS.pop("test_sid", None)


class TestV35H15M7ClientShimAcquireCatalogSSoT(unittest.TestCase):
    """H15 & M7: client_shim revision_aliases, unified capability probes, dynamic packages, reconcile non-collision."""

    def test_client_shim_acquired_model_path_case_insensitive_and_revision_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_dir = root / "acquired_models"
            snap_dir = acq_dir / "amazon__chronos-2"
            snap_dir.mkdir(parents=True)
            (snap_dir / "model.safetensors").write_bytes(b"fake")

            shim_src = client_shim_mod.generate_client_shim_source()
            shim_path = root / "ecogym_models.py"
            shim_path.write_text(shim_src, encoding="utf-8")

            spec = importlib.util.spec_from_file_location("_test_v35_ecogym_models_shim", shim_path)
            assert spec is not None and spec.loader is not None
            shim_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(shim_mod)

            fake_state = {
                "acquired_models_dir": str(acq_dir),
                "models": [
                    {
                        "repo_id": "Amazon/Chronos-2",
                        "revision": "main",
                        "resolved_revision": "abcdef123456",
                        "requested_revision": "",
                        "revision_aliases": ["v1.0", "main", "abcdef123456"],
                        "rel_path": "amazon__chronos-2",
                        "local_path": str(snap_dir),
                    }
                ],
                "packages": [],
            }
            with mock.patch.object(shim_mod, "_fetch_acquired_state", return_value=fake_state):
                p_alias = shim_mod.acquired_model_path("amazon/chronos-2", revision="v1.0")
                p_case = shim_mod.acquired_model_path("AMAZON/CHRONOS-2")
                self.assertEqual(Path(p_alias).resolve(), snap_dir.resolve())
                self.assertEqual(Path(p_case).resolve(), snap_dir.resolve())
                with self.assertRaises(shim_mod.ModelToolError):
                    shim_mod.acquired_model_path("amazon/chronos-2", revision="v9.9-missing")

    def test_unified_capability_probes_chronos3_tirex2_tabicl_tabpfn_and_dynamic_packages(self) -> None:
        # 1) acquire._SANDBOX_WORKER_PACKAGES derives catalog adapters dynamically (incl. neuralforecast)
        cat_pkgs = catalog_mod.sandbox_worker_packages_from_catalog()
        for k in cat_pkgs:
            self.assertIn(k, acq._SANDBOX_WORKER_PACKAGES)

        # 2) Dead CWD-walking _check_companion_framework_warning is deleted
        self.assertFalse(hasattr(acq, "_check_companion_framework_warning"))

        with tempfile.TemporaryDirectory() as tmp:
            acq_root = Path(tmp) / "acquired"
            for slug in (
                "amazon__chronos-3-small",
                "nx-ai__tirex-2",
                "jingang__tabicl",
                "prior-labs__tabpfn_2_5",
            ):
                d = acq_root / slug
                d.mkdir(parents=True)
                (d / "model.safetensors").write_bytes(b"ok")

            # Chronos-3 with chronos-forecasting 2.2.2 -> MUST fail in BOTH acquire and worker_main!
            fake_ch_old = types.SimpleNamespace(BaseChronosPipeline=object, __version__="2.2.2")
            fake_ch_new = types.SimpleNamespace(BaseChronosPipeline=object, __version__="3.0.1")
            with (
                mock.patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root)}),
                mock.patch.dict(sys.modules, {"chronos": fake_ch_old}),
            ):
                p_acq_old = acq.probe_acquired_weights_contract(
                    "amazon/chronos-3-small", acq_root / "amazon__chronos-3-small", model_python=None
                )
                p_wm_old = wm._handle_request(
                    {"op": "probe_acquired_weights", "repo_id": "amazon/chronos-3-small"}, "cpu"
                )
            self.assertFalse(p_acq_old["invocable_now"])
            self.assertFalse(p_acq_old["version_compatible"])
            self.assertFalse(p_wm_old["ok"])
            self.assertFalse(p_wm_old["version_compatible"])

            with (
                mock.patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root)}),
                mock.patch.dict(sys.modules, {"chronos": fake_ch_new}),
            ):
                p_acq_new = acq.probe_acquired_weights_contract(
                    "amazon/chronos-3-small", acq_root / "amazon__chronos-3-small", model_python=None
                )
                p_wm_new = wm._handle_request(
                    {"op": "probe_acquired_weights", "repo_id": "amazon/chronos-3-small"}, "cpu"
                )
            self.assertTrue(p_acq_new["invocable_now"])
            self.assertTrue(p_wm_new["ok"])

            # TiRex-2 on sm_75 (T4) -> MUST fail in BOTH acquire and worker_main!
            fake_tx = types.SimpleNamespace(load_model=lambda *a, **k: None, TimeseriesType=object)
            fake_torch_t4 = types.SimpleNamespace(
                cuda=types.SimpleNamespace(is_available=lambda: True, get_device_capability=lambda _i: (7, 5))
            )
            with (
                mock.patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root)}),
                mock.patch.dict(sys.modules, {"tirex2": fake_tx, "torch": fake_torch_t4}),
            ):
                p_tx_acq = acq.probe_acquired_weights_contract(
                    "nx-ai/tirex-2", acq_root / "nx-ai__tirex-2", model_python=None
                )
                p_tx_wm = wm._handle_request(
                    {"op": "probe_acquired_weights", "repo_id": "nx-ai/tirex-2"}, "cuda"
                )
            self.assertTrue(p_tx_acq["cuda_available"])  # no-model_python fallback detected CUDA!
            self.assertFalse(p_tx_acq["device_compatible"])
            self.assertFalse(p_tx_acq["invocable_now"])
            self.assertFalse(p_tx_wm["device_compatible"])
            self.assertFalse(p_tx_wm["ok"])

            # TabICL & TabPFN parity in worker_main probe_acquired_weights!
            fake_tabicl = types.SimpleNamespace(TabICLRegressor=object)
            fake_tabpfn = types.SimpleNamespace(TabPFNRegressor=object)
            with (
                mock.patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root)}),
                mock.patch.dict(sys.modules, {"tabicl": fake_tabicl, "tabpfn": fake_tabpfn}),
            ):
                p_ticl = wm._handle_request(
                    {"op": "probe_acquired_weights", "repo_id": "jingang/tabicl"}, "cpu"
                )
                p_tpfn = wm._handle_request(
                    {"op": "probe_acquired_weights", "repo_id": "prior-labs/tabpfn_2_5"}, "cpu"
                )
            self.assertTrue(p_ticl["ok"], p_ticl)
            self.assertEqual(p_ticl["bridge_kind"], "builtin_pretrained")
            self.assertEqual(p_ticl["loader_symbol"], "TabICLRegressor")
            self.assertTrue(p_tpfn["ok"], p_tpfn)
            self.assertEqual(p_tpfn["bridge_kind"], "builtin_pretrained")
            self.assertEqual(p_tpfn["loader_symbol"], "TabPFNRegressor")

    def test_reconcile_models_map_does_not_silently_overwrite_distinct_groups_and_invalidates_pip_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "acq"
            root.mkdir()
            reg = acq.AcquiredResourceRegistry(root)
            d1 = root / "org__repo_full"
            d2 = root / "org__repo_sub"
            d1.mkdir()
            d2.mkdir()
            (d1 / "model.safetensors").write_bytes(b"a")
            (d2 / "model.safetensors").write_bytes(b"b")
            # Two distinct groups (different allow_patterns) BOTH carrying requested_revision=""!
            raw_models = {
                "org/repo": {
                    "repo_id": "org/repo",
                    "requested_revision": "",
                    "resolved_revision": "sha111",
                    "rel_path": "org__repo_full",
                    "local_path": str(d1),
                },
                "org/repo@sub": {
                    "repo_id": "org/repo",
                    "requested_revision": "",
                    "resolved_revision": "sha111",
                    "allow_patterns": ["*.safetensors"],
                    "rel_path": "org__repo_sub",
                    "local_path": str(d2),
                },
            }
            reconciled = reg._reconcile_models_map(raw_models)
            self.assertEqual(len(reconciled), 2, f"Collision overwrote a distinct group: {reconciled}")
            self.assertIn("org/repo", reconciled)

            # Failed verify_import invalidates capability cache!
            fake_venv = Path(tmp) / "venv"
            (fake_venv / "bin").mkdir(parents=True)
            fake_py = fake_venv / "bin" / "python"
            fake_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(fake_py, 0o755)

            with (
                mock.patch.object(
                    acq,
                    "_run_subprocess_bounded",
                    return_value=(subprocess.CompletedProcess(["pip"], 0, "ok", ""), False, False),
                ),
                mock.patch.object(acq, "_probe_dist_versions", return_value={"brokenpkg": "1.0.0"}),
                mock.patch.object(
                    acq,
                    "smoke_check_installed_packages",
                    return_value={"status": "failed", "failed": ["brokenpkg"], "error": "ImportError: bad"},
                ),
                mock.patch("ecogym.episodes.models.catalog.invalidate_capability_cache") as m_inv,
                mock.patch("ecogym.episodes.models.broker.recycle_global_broker_workers") as m_rec,
            ):
                res = acq.install_model_package(
                    ["brokenpkg==1.0.0"], model_python=fake_py, protect_torch=False, root=root
                )
            self.assertFalse(res["ok"])
            self.assertGreaterEqual(m_inv.call_count, 1)
            self.assertGreaterEqual(m_rec.call_count, 1)

            # Per-package fallback failed verify_import MUST also remove pre-existing stale registry record!
            reg.record_package(
                "flakypkg",
                spec="flakypkg==1.0.0",
                version="1.0.0",
                reason="seed prior record",
                model_python=fake_py,
            )
            self.assertTrue(any(p["name"] == "flakypkg" for p in reg.list_packages()))

            call_idx = {"n": 0}

            def _fake_subproc(*_a: Any, **_k: Any) -> tuple[subprocess.CompletedProcess[str], bool, bool]:
                call_idx["n"] += 1
                if call_idx["n"] == 1:
                    # Batch install fails -> triggers per-package fallback!
                    return subprocess.CompletedProcess(["pip"], 1, "", "conflict"), False, False
                return subprocess.CompletedProcess(["pip"], 0, "ok", ""), False, False

            with (
                mock.patch.object(acq, "_run_subprocess_bounded", side_effect=_fake_subproc),
                mock.patch.object(acq, "_probe_dist_versions", return_value={"flakypkg": "2.0.0"}),
                mock.patch.object(
                    acq,
                    "smoke_check_installed_packages",
                    return_value={"status": "failed", "failed": ["flakypkg"], "error": "ImportError: broken"},
                ),
                mock.patch("ecogym.episodes.models.catalog.invalidate_capability_cache") as m_inv2,
                mock.patch("ecogym.episodes.models.broker.recycle_global_broker_workers") as m_rec2,
            ):
                res_fb = acq.install_model_package(
                    ["flakypkg==2.0.0", "otherpkg==1.0.0"],
                    model_python=fake_py,
                    protect_torch=False,
                    root=root,
                )
            self.assertFalse(res_fb["ok"])
            self.assertFalse(any(p["name"] == "flakypkg" for p in reg.list_packages()))
            self.assertGreaterEqual(m_inv2.call_count, 1)
            self.assertGreaterEqual(m_rec2.call_count, 1)


class TestV35H16M10ServiceDurabilityLeaseAndColab(unittest.TestCase):
    """H16 & M10: Durable verify_failed across Service restart, RunWriterLease CAS, seed-only resumable, Colab SSoT."""

    def _seed_finished_run(self, ledger_path: Path, run_id: str = "evo:v35_dur") -> None:
        with Ledger(ledger_path) as ledger:
            ledger.append(
                run_id,
                "evolve_started",
                {
                    "label": "v35 durable test",
                    "suite": {"id": "demo.suite@1", "title": "Demo", "train_tasks": 2, "holdout_tasks": 2},
                    "seed": {"digest": "a" * 64, "name": "seed"},
                    "config": EvolveConfig(suite="demo.suite@1", generations=2, concurrency=4).to_dict(),
                },
            )
            ledger.append(run_id, "evolve_finished", {"incumbent": "a" * 64, "ended_early": False})

    def test_durable_verify_failed_leakage_error_survives_fresh_service_restart(self) -> None:
        class LeakageError(RuntimeError):
            pass

        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            run_id = "evo:v35_leak"
            self._seed_finished_run(ledger_path, run_id)

            svc1 = Service(ledger_path)
            try:
                with mock.patch(
                    "ecogym.evolution.verify_holdout",
                    side_effect=LeakageError("simulated holdout split overlap"),
                ):
                    svc1.verify_evolution(run_id, {"kind": "holdout", "force": True})
                    t = svc1._verifying.get(run_id)
                    if t is not None:
                        t.join(timeout=5.0)
            finally:
                svc1.close(timeout=2.0)

            # Brand-new Service simulating fresh VM preemption restart (empty RAM self._errors!)
            svc2 = Service(ledger_path)
            try:
                self.assertEqual(svc2._errors, {})
                evos = svc2.evolutions()
                self.assertEqual(len(evos), 1)
                row = evos[0]
                self.assertEqual(row["run_id"], run_id)
                self.assertTrue(str(row.get("error") or "").startswith("verification failed: LeakageError:"), row)
                self.assertEqual(row.get("verify_error_type"), "LeakageError")
                self.assertEqual(row["verified"]["failures"]["holdout"]["error_type"], "LeakageError")

                detail = svc2.evolution(run_id)
                self.assertTrue(str(detail.get("error") or "").startswith("verification failed: LeakageError:"))
                self.assertEqual(detail["verification"]["failures"]["holdout"]["error_type"], "LeakageError")

                # Subsequent complete holdout_verified clears the durable holdout failure!
                with Ledger(ledger_path) as ledger:
                    ledger.append(
                        run_id,
                        "holdout_verified",
                        {"complete": True, "means": {"seed": 0.1}, "versions": {"seed": {"digest": "a" * 64}}},
                    )
                evos_after = svc2.evolutions()
                self.assertIsNone(evos_after[0].get("error"))
                self.assertNotIn("failures", evos_after[0]["verified"])
            finally:
                svc2.close(timeout=2.0)

    def test_service_close_uses_writer_lease_cas_and_never_overwrites_terminal_user_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            run_id = "evo:v35_close_cas"
            with Ledger(ledger_path) as ledger:
                ledger.append(
                    run_id,
                    "evolve_started",
                    {
                        "label": "close race test",
                        "suite": {"id": "demo.suite@1", "title": "Demo", "train_tasks": 2, "holdout_tasks": 1},
                        "seed": {"digest": "b" * 64, "name": "seed"},
                        "config": EvolveConfig(
                            suite="demo.suite@1", generations=2, auto_resume=True
                        ).to_dict(),
                    },
                )
                # Worker thread already wrote terminal user stop right before close() timeout!
                ledger.append(
                    run_id,
                    "evolve_failed",
                    {"error": "stopped by user", "stopped": True, "reason": "user"},
                )

            release_thread = threading.Event()

            def _hung() -> None:
                release_thread.wait(timeout=5.0)

            svc = Service(ledger_path)
            t = threading.Thread(target=_hung, daemon=True)
            t.start()
            try:
                fake_evo = types.SimpleNamespace(stop_reason=None, cancel=threading.Event())
                svc._threads[run_id] = t
                svc._evolutions[run_id] = fake_evo  # type: ignore[assignment]
                svc._stops[run_id] = threading.Event()
                # close() times out while thread is still alive (busy)
                svc.close(timeout=0.05)

                with Ledger(ledger_path) as ledger:
                    view = evo_fold(ledger.events(run_id))
                # Terminal stop_reason="user" MUST be preserved (NEVER overwritten to "shutdown")!
                self.assertEqual(view["status"], "stopped")
                self.assertEqual(view["stop_reason"], "user")
                self.assertIsNone(svc.resumable(view))
            finally:
                release_thread.set()
                t.join(timeout=2.0)

    def test_service_resumable_uses_one_arm_reserve_on_seed_only_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = Service(Path(tmp) / "ledger.sqlite3")
            try:
                cfg = EvolveConfig(
                    suite="demo.suite@1",
                    generations=3,
                    concurrency=4,
                    auto_resume=True,
                    deadline_unix=time.time() + 10000.0,
                )
                base_view: dict[str, Any] = {
                    "run_id": "evo:seed_only",
                    "status": "stopped",
                    "stop_reason": "shutdown",
                    "config": cfg.to_dict(),
                    "suite": {"id": "demo.suite@1", "train_tasks": 2, "holdout_tasks": 2},
                    "seed": {"digest": "a" * 64},
                    "incumbent": "a" * 64,
                    "adoptions": [],
                    "rounds": [{"generation": 0, "finished": True}, {"generation": 1, "finished": True}],
                    "resumes": [],
                }
                seen_flags: list[bool] = []

                def _spy_reserve(_cfg: Any, _view: Any, *, assume_two_arms: bool = False) -> float:
                    seen_flags.append(bool(assume_two_arms))
                    return 60.0

                with mock.patch(
                    "ecogym.evolution.loop.compute_holdout_verify_reserve_seconds",
                    side_effect=_spy_reserve,
                ):
                    self.assertEqual(svc.resumable(base_view), "shutdown")
                    adopted_view = {**copy.deepcopy(base_view), "incumbent": "c" * 64}
                    self.assertEqual(svc.resumable(adopted_view), "shutdown")
                # Seed-only Gen 1+ -> assume_two_arms=False; adopted incumbent -> assume_two_arms=True!
                self.assertEqual(seen_flags, [False, True])
            finally:
                svc.close(timeout=2.0)

    def test_replay_version_satisfies_spec_and_colab_release_ssot(self) -> None:
        # replay_code version upgrade checks
        self.assertFalse(pc.version_satisfies_spec("2.2.2", "chronos-forecasting>=3.0"))
        self.assertTrue(pc.version_satisfies_spec("3.0.1", "chronos-forecasting>=3.0"))
        self.assertFalse(pc.version_satisfies_spec("1.5.0", "pytabkit>=1.6"))
        self.assertTrue(pc.version_satisfies_spec("1.6.2", "pytabkit>=1.6"))
        self.assertFalse(pc.version_satisfies_spec("1.4.0", "pytabkit", recorded_version="1.6.0"))
        self.assertTrue(pc.version_satisfies_spec("1.6.0", "pytabkit", recorded_version="1.6.0"))

        # build_colab_release.py SSoT checks
        import dataclasses

        rel = _load_release_module()
        self.assertEqual(rel.DEFAULT_RELEASE, "v38")
        expected_bsteps = max(
            2,
            int(next(f.default for f in dataclasses.fields(EvolveConfig) if f.name == "bootstrap_max_steps")),
        )
        self.assertEqual(rel.DEFAULT_COLAB_BOOTSTRAP_MAX_STEPS, expected_bsteps)
        self.assertEqual(rel.validate_core_purity(REPO_ROOT), [])
        self.assertEqual(rel.validate_colab_contracts(REPO_ROOT / rel.MODE_A_TEMPLATE, is_mode_b=False), [])
        self.assertEqual(rel.validate_colab_contracts(REPO_ROOT / rel.MODE_B_TEMPLATE, is_mode_b=True), [])
        self.assertEqual(rel.validate_notebook_ast(REPO_ROOT / rel.MODE_B_TEMPLATE), [])

        # Execute the embedded Cell 2 ABI probe script live and assert rc == 0 + valid JSON output!
        import ast
        import json

        nb_b = json.loads((REPO_ROOT / rel.MODE_B_TEMPLATE).read_text(encoding="utf-8"))
        cell2_src = "".join(nb_b["cells"][2]["source"])
        tree = ast.parse(cell2_src)
        probe_snippets: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.List) and len(node.elts) >= 3:
                for pos in range(1, len(node.elts) - 1):
                    f_el, c_el = node.elts[pos], node.elts[pos + 1]
                    if (
                        isinstance(f_el, ast.Constant)
                        and f_el.value == "-c"
                        and isinstance(c_el, ast.Constant)
                        and isinstance(c_el.value, str)
                        and "importlib.metadata" in c_el.value
                    ):
                        probe_snippets.append(c_el.value)
        self.assertEqual(len(probe_snippets), 1, "Expected exactly 1 Cell 2 ABI probe snippet")
        probe_res = subprocess.run(
            [sys.executable, "-c", probe_snippets[0]],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        self.assertEqual(probe_res.returncode, 0, probe_res.stderr)
        parsed_vers = json.loads(probe_res.stdout.strip().splitlines()[-1])
        self.assertIsInstance(parsed_vers, dict)
        self.assertIn("numpy", parsed_vers)

    def test_summary_and_client_js_list_view_honor_auto_verify_on_finish(self) -> None:
        from ecogym.evolution.fold import summary as evo_summary

        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            with Ledger(ledger_path) as ledger:
                ledger.append(
                    "evo:av_off",
                    "evolve_started",
                    {
                        "label": "no auto verify",
                        "suite": {"id": "demo.suite@1", "title": "Demo", "train_tasks": 1, "holdout_tasks": 1},
                        "seed": {"digest": "a" * 64, "name": "seed"},
                        "config": EvolveConfig(
                            suite="demo.suite@1", generations=1, auto_verify_on_finish=False
                        ).to_dict(),
                    },
                )
                ledger.append("evo:av_off", "evolve_finished", {"incumbent": "a" * 64, "ended_early": False})
                sum_off = evo_summary(evo_fold(ledger.events("evo:av_off")))
            self.assertIs(sum_off["auto_verify_on_finish"], False)

        # Verify client.js EvolutionList suppresses "验证中" when auto_verify_on_finish === false
        # and keeps "验证中" when auto_verify_on_finish === true or omitted.
        import json
        import shutil

        node = shutil.which("node")
        if node is None:
            self.skipTest("node binary required")
        client_js = (REPO_ROOT / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js").resolve()
        harness = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[1], "utf8");
const Fragment = Symbol("Fragment");
const h = (type, props, ...children) => ({
  type, props: props || {},
  children: children.flat(Infinity).filter((c) => c != null && c !== false),
});
let mockRuns = [];
const React = {
  Fragment,
  Component: class {},
  createElement: h,
  useState: (v) => [typeof v === "function" ? v() : v, () => {}],
  useEffect: () => {},
  useCallback: (fn) => fn,
  useMemo: (fn) => fn(),
  useRef: (v) => ({ current: v }),
};
let loadedDef = null;
const ls = { getItem: () => null, setItem: () => {}, removeItem: () => {} };
const sandbox = {
  window: {
    __ModuleLoader__: { load: (def) => { loadedDef = def; } },
    location: { search: "", pathname: "/", origin: "http://127.0.0.1:8765" },
    history: { pushState: () => {}, replaceState: () => {} },
    addEventListener: () => {}, removeEventListener: () => {}, localStorage: ls,
  },
  document: {
    hidden: false,
    createElement: () => ({ style: {}, dataset: {}, setAttribute: () => {}, appendChild: () => {}, textContent: "" }),
    head: { appendChild: () => {}, append: () => {} },
    getElementById: () => null, querySelector: () => null, title: "",
    addEventListener: () => {}, removeEventListener: () => {},
  },
  localStorage: ls, URL, URLSearchParams,
  fetch: async () => ({
    ok: true, status: 200, headers: { get: () => "application/json" },
    json: async () => ({}), text: async () => "{}",
  }),
  console, setTimeout, clearTimeout, setInterval: () => 0, clearInterval: () => {},
  Date, Math, Number, String, Boolean, Object, Array, Set, Map, JSON, RegExp, Promise, Error, Intl, Symbol,
  __getMockRuns: () => mockRuns,
};
sandbox.globalThis = sandbox;
sandbox.self = sandbox.window;
let instr = src.replace(
  "function useResource(path, { interval = 0, enabled = true } = {}) {",
  "function useResource(path, { interval = 0, enabled = true } = {}) {\n"
    + "if (path === Api.evolutions) return { data: __getMockRuns(), error: null, reload: () => {} };"
);
instr = instr.replace(
  "return module.exports;",
  "exports.__test = { EvolutionList }; return module.exports;"
);
vm.runInNewContext(instr, sandbox);
const { EvolutionList } = loadedDef.factory((id) => (id === "react" ? React : {})).__test;
const expand = (node) => {
  if (node == null || typeof node === "boolean") return null;
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(expand).filter((x) => x !== null);
  if (typeof node.type === "function") return expand(node.type({ ...(node.props || {}), children: node.children }));
  return {
    type: typeof node.type === "symbol" ? "Fragment" : node.type,
    props: node.props || {},
    children: (node.children || []).map(expand).filter((x) => x !== null),
  };
};
const renderText = (node) => {
  if (node == null) return "";
  if (typeof node === "string") return node;
  if (Array.isArray(node)) return node.map(renderText).join(" ");
  return (node.children || []).map(renderText).join(" ");
};
const checkRun = (av) => {
  const row = {
    run_id: "evo:list_av", status: "finished", active: true, verifying: false,
    suite: { id: "demo.suite@1" }, verified: {},
  };
  if (av !== undefined) row.auto_verify_on_finish = av;
  mockRuns = [row];
  return renderText(expand(EvolutionList({ go: () => {} }))).includes("验证中");
};
process.stdout.write(JSON.stringify({ off: checkRun(false), on: checkRun(true), omitted: checkRun(undefined) }));
"""
        proc = subprocess.run([node, "-e", harness, str(client_js)], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout)
        self.assertFalse(out["off"], out)
        self.assertTrue(out["on"], out)
        self.assertTrue(out["omitted"], out)


if __name__ == "__main__":
    unittest.main()
