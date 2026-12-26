"""V27 Wave-1 regression & unit tests for the Mode B model/IPC/restore stack.

Covers all 5 structural fixes:
1. Per-target causal action policy / control_mask (exact zero Jacobian for masked pairs,
   preserved active causal gradients, cross-domain target identity, control_blind backward compat).
2. TimesFM 2.5 XReg covariate path + policy masking + univariate fallback + non-negative all-zero
   uninoculated series drift guard, plus Chronos-Bolt catalog registration & inference.
3. Stage-dense suffix acceptance (sub_len >= required_lookback), first-class mask_future_columns /
   control_mask wire parameters, probe-position batching, and explicit stage_dense_miss_reason counters.
4. Sandbox-side O(1) in-process stage dense prefetch cache in client_shim (O(N) -> O(1) RPCs,
   counterfactual collision immunity, single-origin backward compat) + dangling local_path guard.
5. Mode B Colab notebook Cell 3 vm-restore JSON validity & requested_revision preservation.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes.models import acquire as acquire_mod
from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import cache as cache_mod
from ecogym.episodes.models import catalog as catalog_mod
from ecogym.episodes.models import client_shim as shim_mod
from ecogym.episodes.models import config as config_mod
from ecogym.episodes.models import tabular_features as tab_feat
from ecogym.episodes.models import worker_main as worker_mod

_REPO_ROOT = Path(__file__).resolve().parents[1]
_NOTEBOOK_PATH = _REPO_ROOT / "colab" / "EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb"
_WORKER_MAIN_PATH = _REPO_ROOT / "src" / "ecogym" / "episodes" / "models" / "worker_main.py"


def _load_installed_shim(ws_root: Path, mod_name: str) -> Any:
    shim_path = shim_mod.install_pyshim(ws_root)
    spec = importlib.util.spec_from_file_location(mod_name, str(shim_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _find_torch_python() -> Path | None:
    candidates: list[Path] = []
    env_py = os.environ.get("ECOGYM_MODEL_PYTHON", "").strip()
    if env_py:
        p = Path(env_py).expanduser()
        if p.is_file():
            candidates.append(p)
    resolved = catalog_mod.resolve_model_python()
    if resolved is not None and resolved.is_file() and resolved not in candidates:
        candidates.append(resolved)
    cur = Path(sys.executable)
    if cur.is_file() and cur not in candidates:
        candidates.append(cur)
    for py in candidates:
        try:
            proc = subprocess.run(
                [str(py), "-c", "import numpy, torch; assert hasattr(torch, 'nn')"],
                capture_output=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0:
                return py
        except Exception:
            continue
    return None


def _make_greenhouse_prefix_item(
    task_id: str = "gh_demo",
    n_rows: int = 120,
    seed: int = 7,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    """Synthetic multi-target task with confounded co2->temp correlation in historical data."""

    rng = np.random.default_rng(seed)
    t = np.arange(n_rows, dtype=np.float64)
    env_rad = 200.0 + 150.0 * np.sin(2.0 * np.pi * t / 24.0)
    u_heat = 20.0 + 3.0 * np.cos(2.0 * np.pi * t / 24.0) + rng.normal(0.0, 0.8, size=n_rows)
    u_vent = 25.0 + 2.0 * np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0.0, 0.5, size=n_rows)
    # Intentionally correlate u_co2 with u_heat in training data to create observational confounding!
    u_co2 = 600.0 + 40.0 * (u_heat - 20.0) + rng.normal(0.0, 50.0, size=n_rows)

    air_temp = np.zeros(n_rows, dtype=np.float64)
    vpd = np.zeros(n_rows, dtype=np.float64)
    co2 = np.zeros(n_rows, dtype=np.float64)
    air_temp[0], vpd[0], co2[0] = 21.0, 0.8, 650.0
    for i in range(1, n_rows):
        air_temp[i] = (
            0.7 * air_temp[i - 1]
            + 0.25 * u_heat[i]
            + 0.05 * u_vent[i]
            + 0.002 * env_rad[i]
            + rng.normal(0.0, 0.1)
        )
        vpd[i] = max(0.05, 0.75 * vpd[i - 1] + 0.04 * (u_heat[i] - 20.0) + 0.2 + rng.normal(0.0, 0.02))
        co2[i] = max(350.0, 0.65 * co2[i - 1] + 0.35 * u_co2[i] + rng.normal(0.0, 8.0))

    cols = [
        "air_temperature",
        "vpd_kpa",
        "co2_concentration",
        "heating_setpoint",
        "ventilation_setpoint",
        "co2_setpoint_effective",
        "outside_radiation",
    ]
    vals = np.column_stack([air_temp, vpd, co2, u_heat, u_vent, u_co2, env_rad])
    fcols = [
        "heating_setpoint",
        "ventilation_setpoint",
        "co2_setpoint_effective",
        "outside_radiation",
    ]
    max_h = 3
    fit_fut = np.zeros((n_rows, max_h, len(fcols)), dtype=np.float64)
    for i in range(n_rows):
        for h_i in range(max_h):
            src = min(n_rows - 1, i + h_i + 1)
            fit_fut[i, h_i, 0] = u_heat[src]
            fit_fut[i, h_i, 1] = u_vent[src]
            fit_fut[i, h_i, 2] = u_co2[src]
            fit_fut[i, h_i, 3] = env_rad[src]

    spec: dict[str, Any] = {
        "task": task_id,
        "targets": ["air_temperature", "vpd_kpa", "co2_concentration"],
        "horizons": [1, 3],
        "season_steps": 24,
        "bounds": {
            "air_temperature": [0.0, 50.0],
            "vpd_kpa": [0.0, 10.0],
            "co2_concentration": [200.0, 5000.0],
        },
        "columns": [
            {"name": "air_temperature", "role": "target"},
            {"name": "vpd_kpa", "role": "target"},
            {"name": "co2_concentration", "role": "target"},
            {"name": "heating_setpoint", "role": "action"},
            {"name": "ventilation_setpoint", "role": "action"},
            {"name": "co2_setpoint_effective", "role": "action"},
            {"name": "outside_radiation", "role": "environment"},
        ],
        "known_future_columns": fcols,
        "known_future_specs": [
            {"name": "heating_setpoint", "role": "action"},
            {"name": "ventilation_setpoint", "role": "action"},
            {"name": "co2_setpoint_effective", "role": "action"},
            {"name": "outside_radiation", "role": "environment"},
        ],
        "future_pairings": {c: c for c in fcols},
    }
    item = {
        "task_id": task_id,
        "columns": cols,
        "values": vals,
        "future_columns": fcols,
        "fit_future": fit_fut,
        "spec": spec,
    }
    return item, spec, vals, fit_fut


class V27ModeBStackTests(unittest.TestCase):
    """Comprehensive verification for V27 Wave-1 Mode B architecture fixes."""

    # ------------------------------------------------------------------
    # Fix 1: Structural per-target causal action mask & target identity
    # ------------------------------------------------------------------
    def test_01_per_target_action_policy_exact_zero_jacobian_and_active_gradients(self) -> None:
        item, spec, vals, fit_fut = _make_greenhouse_prefix_item(n_rows=100, seed=11)
        policy = {
            "air_temperature": {
                "heating_setpoint": "positive",
                "ventilation_setpoint": "positive",
                "co2_setpoint_effective": "masked",
            },
            "vpd_kpa": {
                "heating_setpoint": "positive",
                "co2_setpoint_effective": "masked",
            },
            "co2_concentration": {
                "co2_setpoint_effective": "positive",
                "heating_setpoint": "masked",
                "ventilation_setpoint": "masked",
            },
        }
        x_tr, y_tr, schema = tab_feat.build_tabular_train_dataset([item], action_policy=policy)
        self.assertEqual(schema["action_policy"]["air_temperature"]["co2_setpoint_effective"], "masked")
        self.assertEqual(schema["target_onehot_names"], ["air_temperature", "vpd_kpa", "co2_concentration"])
        self.assertEqual(len(schema["target_onehot_indices"]), 3)
        self.assertIn("air_temperature", schema["per_target_masked_indices"])
        self.assertIn("co2_concentration", schema["per_target_masked_indices"])
        self.assertIn("air_temperature", schema["per_target_monotone_signs"])
        self.assertIn("co2_concentration", schema["per_target_monotone_signs"])

        # Feature-level exact zero Jacobian check
        hist_tail = vals[-40:]
        fut_base = fit_fut[-1].copy()
        fut_co2_pert = fut_base.copy()
        fut_co2_pert[:, 2] += 500.0  # perturb co2_setpoint_effective
        fut_heat_pert = fut_base.copy()
        fut_heat_pert[:, 0] += 8.0  # perturb heating_setpoint

        x_base, meta_b, _ = tab_feat.featurize_tabular_inference(
            hist_tail, future=fut_base, spec=spec, feature_schema=schema,
            history_columns=item["columns"], future_columns=item["future_columns"],
        )
        x_co2, _, _ = tab_feat.featurize_tabular_inference(
            hist_tail, future=fut_co2_pert, spec=spec, feature_schema=schema,
            history_columns=item["columns"], future_columns=item["future_columns"],
        )
        x_heat, _, _ = tab_feat.featurize_tabular_inference(
            hist_tail, future=fut_heat_pert, spec=spec, feature_schema=schema,
            history_columns=item["columns"], future_columns=item["future_columns"],
        )
        for idx_r, m in enumerate(meta_b):
            if m["target"] in ("air_temperature", "vpd_kpa"):
                np.testing.assert_array_equal(x_base[idx_r], x_co2[idx_r])
                self.assertGreater(float(np.max(np.abs(x_heat[idx_r] - x_base[idx_r]))), 0.0)
            else:
                np.testing.assert_array_equal(x_base[idx_r], x_heat[idx_r])
                self.assertGreater(float(np.max(np.abs(x_co2[idx_r] - x_base[idx_r]))), 0.0)

        # End-to-end trained standalone model artifact Jacobian check (exact 0.0 for masked pairs!)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=cache_mod.ModelCache(root / "cache"),
                artifacts=artifacts_mod.ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                art = broker.train_standalone(
                    name="gh_policy_ridge",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data={"X_train": x_tr, "y_train": y_tr},
                    feature_schema=schema,
                    action_policy=policy,
                    train_tasks=["gh_demo"],
                    seed=0,
                )
                fc_base, _ = broker.predict_artifact(
                    art["digest"], hist_tail, future=fut_base, spec=spec,
                    columns=item["columns"], future_columns=item["future_columns"],
                )
                fc_co2, _ = broker.predict_artifact(
                    art["digest"], hist_tail, future=fut_co2_pert, spec=spec,
                    columns=item["columns"], future_columns=item["future_columns"],
                )
                fc_heat, _ = broker.predict_artifact(
                    art["digest"], hist_tail, future=fut_heat_pert, spec=spec,
                    columns=item["columns"], future_columns=item["future_columns"],
                )
                # Exact zero Jacobian for neutral/masked pairs!
                np.testing.assert_array_equal(fc_base["air_temperature"], fc_co2["air_temperature"])
                np.testing.assert_array_equal(fc_base["vpd_kpa"], fc_co2["vpd_kpa"])
                np.testing.assert_array_equal(fc_base["co2_concentration"], fc_heat["co2_concentration"])
                # Active causal channels stay live!
                d_temp = np.abs(np.asarray(fc_heat["air_temperature"]) - np.asarray(fc_base["air_temperature"]))
                d_co2 = np.abs(np.asarray(fc_co2["co2_concentration"]) - np.asarray(fc_base["co2_concentration"]))
                self.assertGreater(float(np.max(d_temp)), 1e-6)
                self.assertGreater(float(np.max(d_co2)), 1e-6)
            finally:
                broker.close()

        # control_mask dict form & auto-inferred neutral probes & control_blind backward compat
        cmask = {
            "air_temperature": ["heating_setpoint", "ventilation_setpoint"],
            "vpd_kpa": ["heating_setpoint"],
            "co2_concentration": ["co2_setpoint_effective"],
        }
        _, _, schema_cm = tab_feat.build_tabular_train_dataset([item], control_mask=cmask)
        x_cm0, meta_cm, _ = tab_feat.featurize_tabular_inference(
            hist_tail, future=fut_base, spec=spec, feature_schema=schema_cm,
            history_columns=item["columns"], future_columns=item["future_columns"],
        )
        x_cm1, _, _ = tab_feat.featurize_tabular_inference(
            hist_tail, future=fut_co2_pert, spec=spec, feature_schema=schema_cm,
            history_columns=item["columns"], future_columns=item["future_columns"],
        )
        for idx_r, m in enumerate(meta_cm):
            if m["target"] in ("air_temperature", "vpd_kpa"):
                np.testing.assert_array_equal(x_cm0[idx_r], x_cm1[idx_r])
            else:
                self.assertGreater(float(np.max(np.abs(x_cm1[idx_r] - x_cm0[idx_r]))), 0.0)

        # V35 RC-2.3: spec["probes"] auto-inference is strictly retired; masking requires explicit action_policy
        spec_with_probe = {
            **spec,
            "probes": [
                {
                    "name": "co2_to_temp_neutral",
                    "column": "co2_setpoint_effective",
                    "target": "air_temperature",
                    "expected_sign": 0,
                },
            ],
        }
        item_probe = {**item, "spec": spec_with_probe}
        _, _, schema_no_auto = tab_feat.build_tabular_train_dataset([item_probe])
        self.assertNotIn("action_policy", schema_no_auto)
        _, _, schema_explicit = tab_feat.build_tabular_train_dataset(
            [item_probe],
            action_policy={"air_temperature": {"co2_setpoint_effective": "masked"}},
        )
        self.assertEqual(schema_explicit["action_policy"]["air_temperature"]["co2_setpoint_effective"], "masked")

        # Backward compatibility: control_blind=True keeps action_future_slots == 0
        _, _, schema_cb = tab_feat.build_tabular_train_dataset([item], feature_schema={"control_blind": True})
        self.assertTrue(schema_cb.get("control_blind"))
        self.assertEqual(schema_cb["action_future_slots"], 0)

    def test_01b_cross_domain_target_identity_and_tabm_policy_spec(self) -> None:
        item_gh, spec_gh, vals_gh, fut_gh = _make_greenhouse_prefix_item(task_id="gh1", n_rows=80, seed=1)
        rng = np.random.default_rng(2)
        n_mc = 60
        mc_vals = np.column_stack([
            np.abs(rng.normal(0.5, 0.1, size=n_mc)),
            rng.integers(0, 2, size=n_mc).astype(np.float64),
        ])
        mc_fut = np.zeros((n_mc, 3, 1), dtype=np.float64)
        mc_fut[:, :, 0] = rng.integers(0, 2, size=(n_mc, 3))
        spec_mc = {
            "task": "mc1",
            "targets": ["od_chla"],
            "horizons": [1, 3],
            "season_steps": 1,
            "columns": [
                {"name": "od_chla", "role": "target"},
                {"name": "dilution_event", "role": "action"},
            ],
            "known_future_columns": ["dilution_event"],
            "known_future_specs": [{"name": "dilution_event", "role": "action"}],
            "future_pairings": {"dilution_event": "dilution_event"},
        }
        item_mc = {
            "task_id": "mc1",
            "columns": ["od_chla", "dilution_event"],
            "values": mc_vals,
            "future_columns": ["dilution_event"],
            "fit_future": mc_fut,
            "spec": spec_mc,
        }
        policy = {"air_temperature": {"co2_setpoint_effective": "masked", "heating_setpoint": "positive"}}
        x_cd, _, schema_cd = tab_feat.build_tabular_train_dataset([item_gh, item_mc], action_policy=policy)
        # Disjoint targets -> shared_targets omitted, but target_onehot_names preserves all 4 target identities!
        self.assertNotIn("shared_targets", schema_cd)
        self.assertEqual(
            schema_cd["target_onehot_names"],
            ["air_temperature", "vpd_kpa", "co2_concentration", "od_chla"],
        )
        oh_idx = schema_cd["target_onehot_indices"]
        self.assertEqual(len(oh_idx), 4)
        # Every training row must have exactly one active target one-hot bit.
        np.testing.assert_allclose(x_cd[:, oh_idx].sum(axis=1), 1.0)

        # Serve-time featurization on both domains matches feature_dim and encodes correct target identity
        x_s_gh, m_s_gh, _ = tab_feat.featurize_tabular_inference(
            vals_gh[-30:], future=fut_gh[-1], spec=spec_gh, feature_schema=schema_cd,
            history_columns=item_gh["columns"], future_columns=item_gh["future_columns"],
        )
        x_s_mc, m_s_mc, _ = tab_feat.featurize_tabular_inference(
            mc_vals[-20:], future=mc_fut[-1], spec=spec_mc, feature_schema=schema_cd,
            history_columns=item_mc["columns"], future_columns=item_mc["future_columns"],
        )
        self.assertEqual(x_s_gh.shape[1], schema_cd["feature_dim"])
        self.assertEqual(x_s_mc.shape[1], schema_cd["feature_dim"])
        self.assertEqual(m_s_gh[0]["target"], "air_temperature")
        np.testing.assert_array_equal(x_s_gh[0, oh_idx], [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(m_s_mc[0]["target"], "od_chla")
        np.testing.assert_array_equal(x_s_mc[0, oh_idx], [0.0, 0.0, 0.0, 1.0])

        # Verify worker_main._resolve_tabm_policy_spec maps schema cleanly to (T, D) masks & monotone signs
        pspec = worker_mod._resolve_tabm_policy_spec(schema_cd["feature_dim"], schema_cd)
        self.assertEqual(pspec["target_onehot_indices"], oh_idx)
        pt_masks = pspec["per_target_input_masks"]
        pt_signs = pspec["per_target_monotone_signs"]
        self.assertEqual(pt_masks.shape, (4, schema_cd["feature_dim"]))
        self.assertEqual(pt_signs.shape, (4, schema_cd["feature_dim"]))
        for cj in schema_cd["per_target_masked_indices"]["air_temperature"]:
            self.assertEqual(float(pt_masks[0, cj]), 0.0)
            self.assertEqual(float(pt_masks[2, cj]), 1.0)  # co2_concentration NOT masked!
        for k_cj, s_val in schema_cd["per_target_monotone_signs"]["air_temperature"].items():
            self.assertEqual(float(pt_signs[0, int(k_cj)]), float(s_val))
            self.assertEqual(float(pt_signs[3, int(k_cj)]), 0.0)

        # If real PyTorch is available, verify exact autograd zero Jacobian & signed gradient in TabMNet!
        torch_py = _find_torch_python()
        if torch_py is not None:
            script = (
                "import importlib.util, sys, numpy as np, torch\n"
                f"_sp = importlib.util.spec_from_file_location('_v27_wm', {str(_WORKER_MAIN_PATH)!r})\n"
                "wm = importlib.util.module_from_spec(_sp)\n"
                "sys.modules['_v27_wm'] = wm\n"
                "_sp.loader.exec_module(wm)\n"
                "torch.manual_seed(0)\n"
                "d_in = 6\n"
                "# col 0,1 = target one-hot; col 2 = act_heat; col 3 = act_co2; col 4,5 = env\n"
                "pt_masks = np.array([[1,1,1,0,1,1], [1,1,0,1,1,1]], dtype=np.float32)\n"
                "pt_signs = np.array([[0,0,1,0,0,0], [0,0,0,-1,0,0]], dtype=np.float32)\n"
                "net = wm._build_pytorch_tabm_net(d_in, 1, k_ensemble=4, hidden_dim=16, n_blocks=1, "
                "target_onehot_indices=[0,1], per_target_input_masks=pt_masks, per_target_monotone_signs=pt_signs)\n"
                "net.eval()\n"
                "x = torch.tensor(\n"
                "    [[1.0, 0.0, 0.5, 2.0, 0.3, -0.2], [0.0, 1.0, 0.5, 2.0, 0.3, -0.2]],\n"
                "    requires_grad=True,\n"
                ")\n"
                "y = net(x).mean(dim=1).squeeze(-1)\n"
                "g0 = torch.autograd.grad(y[0], x, retain_graph=True)[0][0]\n"
                "g1 = torch.autograd.grad(y[1], x)[0][1]\n"
                "assert float(g0[3].item()) == 0.0, f'masked col 3 leaked into target 0: {g0[3]}'\n"
                "assert float(g0[2].item()) > 0.0, f'positive col 2 not >0 for target 0: {g0[2]}'\n"
                "assert float(g1[2].item()) == 0.0, f'masked col 2 leaked into target 1: {g1[2]}'\n"
                "assert float(g1[3].item()) < 0.0, f'negative col 3 not <0 for target 1: {g1[3]}'\n"
                "print('TORCH_TABM_JACOBIAN_OK')\n"
            )
            proc = subprocess.run(
                [str(torch_py), "-c", script], capture_output=True, text=True, timeout=60, check=False
            )
            self.assertEqual(proc.returncode, 0, f"torch check failed: {proc.stderr}\n{proc.stdout}")
            self.assertIn("TORCH_TABM_JACOBIAN_OK", proc.stdout)

    # ------------------------------------------------------------------
    # Fixes 3 & 4a: stage_dense suffix/mask/probe batching, miss_reason,
    # and client_shim O(1) sandbox prefetch cache
    # ------------------------------------------------------------------
    def test_02_stage_dense_suffix_mask_probe_diagnostics_and_shim_o1_cache(self) -> None:
        item, spec, vals, fit_fut = _make_greenhouse_prefix_item(n_rows=140, seed=21)
        fit_n = 100
        fit_vals = vals[:fit_n]
        stg_vals = vals[fit_n:]
        stg_fut = fit_fut[fit_n:]
        n_stage = stg_vals.shape[0]
        fit_time = np.arange(fit_n, dtype=np.int64)
        stg_time = np.arange(fit_n, fit_n + n_stage, dtype=np.int64)
        cols = item["columns"]
        fcols = item["future_columns"]

        train_item = {
            **item,
            "values": fit_vals,
            "fit_future": fit_fut[:fit_n],
        }
        x_tr, y_tr, schema = tab_feat.build_tabular_train_dataset([train_item])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipc_dir = root / "ipc"
            ipc_dir.mkdir(parents=True)
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=cache_mod.ModelCache(root / "cache"),
                artifacts=artifacts_mod.ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                art = broker.train_standalone(
                    name="gh_dense_test",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data={"X_train": x_tr, "y_train": y_tr},
                    feature_schema=schema,
                    train_tasks=["gh_demo"],
                    seed=0,
                )
                digest = art["digest"]

                worker_calls: list[dict[str, Any]] = []
                orig_worker_call = broker._worker_call_with_arrays

                def _counting_worker_call(op: str, payload: Any, *args: Any, **kwargs: Any) -> Any:
                    worker_calls.append({"op": op, "mode": payload.get("mode") if isinstance(payload, dict) else None})
                    return orig_worker_call(op, payload, *args, **kwargs)

                def _inline(arr: np.ndarray) -> dict[str, Any]:
                    return {"data": arr.tolist(), "shape": list(arr.shape), "dtype": "float64"}

                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_counting_worker_call):
                    # (a) Verified suffix hit: sub_len=32 >= req_lb (25) < max_tail (140)
                    full_hist = np.vstack([fit_vals, stg_vals])
                    for pos in (0, 5, 15):
                        avail = fit_n + pos + 1
                        sub_h = full_hist[avail - 32 : avail]
                        resp = broker.handle_judge_call(
                            "predict_artifact",
                            {
                                "digest": digest,
                                "spec": spec,
                                "history_columns": cols,
                                "future_columns": fcols,
                                "arrays_inline": {
                                    "history_tail": _inline(sub_h),
                                    "future": _inline(stg_fut[pos]),
                                },
                            },
                            session_id="s1",
                            ipc_dir=ipc_dir,
                            stage="val",
                            columns=cols,
                            fit_time=fit_time,
                            fit_values=fit_vals,
                            stage_time=stg_time,
                            stage_values=stg_vals,
                            step="1h",
                            spec=spec,
                            position=pos,
                            stage_future=stg_fut,
                            future_columns=fcols,
                        )
                        self.assertTrue(resp["ok"], resp)
                        self.assertTrue(resp.get("stage_dense_hit"), resp)
                        self.assertEqual(resp.get("stage_dense_mode"), "stage")
                        # Exact match against single-origin unbatched predict_artifact
                        direct_fc, _ = broker.predict_artifact(
                            digest, sub_h, future=stg_fut[pos], spec=spec, columns=cols, future_columns=fcols
                        )
                        for t in spec["targets"]:
                            np.testing.assert_allclose(resp["result"]["forecasts"][t], direct_fc[t], atol=1e-9)
                    # Only ONE stage_dense worker call across all 3 origins!
                    dense_calls_a = [c for c in worker_calls if c["mode"] == "stage_dense"]
                    self.assertEqual(len(dense_calls_a), 1)

                    # (b) First-class mask_future_columns & control_mask hit stage_dense cleanly
                    pos_m = 8
                    sub_hm = full_hist[fit_n + pos_m + 1 - 32 : fit_n + pos_m + 1]
                    resp_masked = broker.handle_judge_call(
                        "predict_artifact",
                        {
                            "digest": digest,
                            "spec": spec,
                            "history_columns": cols,
                            "future_columns": fcols,
                            "mask_future_columns": ["co2_setpoint_effective"],
                            "arrays_inline": {
                                "history_tail": _inline(sub_hm),
                                "future": _inline(stg_fut[pos_m]),
                            },
                        },
                        session_id="s1",
                        ipc_dir=ipc_dir,
                        stage="val",
                        columns=cols,
                        fit_time=fit_time,
                        fit_values=fit_vals,
                        stage_time=stg_time,
                        stage_values=stg_vals,
                        step="1h",
                        spec=spec,
                        position=pos_m,
                        stage_future=stg_fut,
                        future_columns=fcols,
                    )
                    self.assertTrue(resp_masked["ok"] and resp_masked.get("stage_dense_hit"))
                    direct_masked, _ = broker.predict_artifact(
                        digest, sub_hm, future=stg_fut[pos_m], spec=spec, columns=cols, future_columns=fcols,
                        mask_future_columns=["co2_setpoint_effective"],
                    )
                    for t in spec["targets"]:
                        np.testing.assert_allclose(resp_masked["result"]["forecasts"][t], direct_masked[t], atol=1e-9)

                    # (c) Probe-batched stage_dense: 4 probe positions evaluated in ONE batched worker call!
                    probe_fut = stg_fut.copy()
                    probe_fut[:, :, 0] += 6.0  # counterfactual heating +6
                    probe_pos = np.array([2, 6, 10, 14], dtype=np.int64)
                    worker_calls.clear()
                    for p in probe_pos.tolist():
                        sub_hp = full_hist[fit_n + p + 1 - 32 : fit_n + p + 1]
                        resp_p = broker.handle_judge_call(
                            "predict_artifact",
                            {
                                "digest": digest,
                                "spec": spec,
                                "history_columns": cols,
                                "future_columns": fcols,
                                "arrays_inline": {
                                    "history_tail": _inline(sub_hp),
                                    "future": _inline(probe_fut[p]),
                                },
                            },
                            session_id="s1",
                            ipc_dir=ipc_dir,
                            stage="val",
                            columns=cols,
                            fit_time=fit_time,
                            fit_values=fit_vals,
                            stage_time=stg_time,
                            stage_values=stg_vals,
                            step="1h",
                            spec=spec,
                            position=p,
                            stage_future=probe_fut,
                            future_columns=fcols,
                            probe_positions=probe_pos,
                        )
                        self.assertTrue(resp_p["ok"] and resp_p.get("stage_dense_hit"))
                        self.assertEqual(resp_p.get("stage_dense_mode"), "probe")
                        direct_p, _ = broker.predict_artifact(
                            digest, sub_hp, future=probe_fut[p], spec=spec, columns=cols, future_columns=fcols
                        )
                        for t in spec["targets"]:
                            np.testing.assert_allclose(resp_p["result"]["forecasts"][t], direct_p[t], atol=1e-9)
                    self.assertEqual(len([c for c in worker_calls if c["mode"] == "stage_dense"]), 1)

                    # (d) Explicit stage_dense_miss_reason counters (never silent!)
                    mutated_fut = stg_fut[4].copy()
                    mutated_fut[:, 2] = 0.0
                    sub_h4 = full_hist[fit_n + 5 - 32 : fit_n + 5]
                    resp_fmod = broker.handle_judge_call(
                        "predict_artifact",
                        {
                            "digest": digest,
                            "spec": spec,
                            "history_columns": cols,
                            "future_columns": fcols,
                            "arrays_inline": {
                                "history_tail": _inline(sub_h4),
                                "future": _inline(mutated_fut),
                            },
                        },
                        session_id="s1", ipc_dir=ipc_dir, stage="val", columns=cols,
                        fit_time=fit_time, fit_values=fit_vals, stage_time=stg_time, stage_values=stg_vals,
                        step="1h", spec=spec, position=4, stage_future=stg_fut, future_columns=fcols,
                    )
                    self.assertTrue(resp_fmod["ok"])
                    self.assertEqual(resp_fmod.get("stage_dense_miss_reason"), "future_modified")

                    mutated_hist = sub_h4.copy()
                    mutated_hist[-1, 0] += 99.0
                    resp_hmod = broker.handle_judge_call(
                        "predict_artifact",
                        {
                            "digest": digest,
                            "spec": spec,
                            "history_columns": cols,
                            "future_columns": fcols,
                            "arrays_inline": {
                                "history_tail": _inline(mutated_hist),
                                "future": _inline(stg_fut[4]),
                            },
                        },
                        session_id="s1", ipc_dir=ipc_dir, stage="val", columns=cols,
                        fit_time=fit_time, fit_values=fit_vals, stage_time=stg_time, stage_values=stg_vals,
                        step="1h", spec=spec, position=4, stage_future=stg_fut, future_columns=fcols,
                    )
                    self.assertTrue(resp_hmod["ok"])
                    self.assertEqual(resp_hmod.get("stage_dense_miss_reason"), "history_modified")

                    short_h = full_hist[fit_n + 5 - 10 : fit_n + 5]  # < req_lb=25
                    resp_short = broker.handle_judge_call(
                        "predict_artifact",
                        {
                            "digest": digest,
                            "spec": spec,
                            "history_columns": cols,
                            "future_columns": fcols,
                            "arrays_inline": {
                                "history_tail": _inline(short_h),
                                "future": _inline(stg_fut[4]),
                            },
                        },
                        session_id="s1", ipc_dir=ipc_dir, stage="val", columns=cols,
                        fit_time=fit_time, fit_values=fit_vals, stage_time=stg_time, stage_values=stg_vals,
                        step="1h", spec=spec, position=4, stage_future=stg_fut, future_columns=fcols,
                    )
                    self.assertTrue(resp_short["ok"])
                    self.assertEqual(resp_short.get("stage_dense_miss_reason"), "history_shorter_than_lookback")

                    diag = broker.stage_dense_diagnostics()
                    self.assertGreaterEqual(diag["hits"], 8)
                    self.assertEqual(diag["probe_hits"], 4)
                    self.assertEqual(diag["miss_reasons"].get("future_modified"), 1)
                    self.assertEqual(diag["miss_reasons"].get("history_modified"), 1)
                    self.assertEqual(diag["miss_reasons"].get("history_shorter_than_lookback"), 1)

                # (e) Sandbox-side in-process client_shim O(1) stage dense prefetch cache!
                shim = _load_installed_shim(root / "shim_ws", "_test_v27_shim_o1")
                shim._clear_stage_dense_cache()
                rpc_state: dict[str, Any] = {
                    "pos": 0,
                    "stage_future": stg_fut,
                    "probe_positions": None,
                    "rpc_calls": 0,
                }

                class _FakeJudgeRpc:
                    def call(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
                        rpc_state["rpc_calls"] += 1
                        return broker.handle_judge_call(
                            method,
                            payload,
                            session_id="s_o1",
                            ipc_dir=ipc_dir,
                            stage="val",
                            columns=cols,
                            fit_time=fit_time,
                            fit_values=fit_vals,
                            stage_time=stg_time,
                            stage_values=stg_vals,
                            step="1h",
                            spec=spec,
                            position=rpc_state["pos"],
                            stage_future=rpc_state["stage_future"],
                            future_columns=fcols,
                            probe_positions=rpc_state["probe_positions"],
                        )

                fake_rpc = _FakeJudgeRpc()
                env_judge = {
                    shim_mod.JUDGE_RPC_ENV: "1",
                    shim_mod.JUDGE_IPC_DIR_ENV: str(ipc_dir),
                }
                with (
                    mock.patch.dict(os.environ, env_judge, clear=False),
                    mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": fake_rpc}),
                ):
                    # Stream all 40 stage origins: ONLY 1 RPC call total (O(N) -> O(1))!
                    base_preds_o1: list[dict[str, list[float]]] = []
                    for pos in range(n_stage):
                        rpc_state["pos"] = pos
                        avail = fit_n + pos + 1
                        sub_h = full_hist[avail - 32 : avail]
                        fc_i = shim.predict_artifact(
                            digest,
                            sub_h,
                            future=stg_fut[pos],
                            history_columns=cols,
                            future_columns=fcols,
                            spec=spec,
                        )
                        base_preds_o1.append(fc_i)
                    self.assertEqual(rpc_state["rpc_calls"], 1)
                    stats_after_base = shim._stage_dense_cache_stats()
                    self.assertEqual(stats_after_base["misses"], 1)
                    self.assertEqual(stats_after_base["hits"], n_stage - 1)
                    self.assertEqual(stats_after_base["tables_loaded"], 1)

                    # Spot-check exact parity against broker direct calls
                    for check_p in (0, 12, n_stage - 1):
                        sub_chk = full_hist[fit_n + check_p + 1 - 32 : fit_n + check_p + 1]
                        exp_fc, _ = broker.predict_artifact(
                            digest, sub_chk, future=stg_fut[check_p], spec=spec, columns=cols, future_columns=fcols
                        )
                        for t in spec["targets"]:
                            np.testing.assert_allclose(base_preds_o1[check_p][t], exp_fc[t], atol=1e-9)

                    # Counterfactual probe with DIFFERENT future MUST NOT collide with base cache!
                    cf_fut = stg_fut.copy()
                    cf_fut[:, :, 0] += 12.0
                    cf_positions = np.array([3, 11, 22, 35], dtype=np.int64)
                    rpc_state["stage_future"] = cf_fut
                    rpc_state["probe_positions"] = cf_positions
                    for p in cf_positions.tolist():
                        rpc_state["pos"] = p
                        sub_h = full_hist[fit_n + p + 1 - 32 : fit_n + p + 1]
                        fc_cf = shim.predict_artifact(
                            digest,
                            sub_h,
                            future=cf_fut[p],
                            history_columns=cols,
                            future_columns=fcols,
                            spec=spec,
                        )
                        exp_cf, _ = broker.predict_artifact(
                            digest, sub_h, future=cf_fut[p], spec=spec, columns=cols, future_columns=fcols
                        )
                        for t in spec["targets"]:
                            np.testing.assert_allclose(fc_cf[t], exp_cf[t], atol=1e-9)
                    # Exactly 1 additional RPC for the entire 4-origin counterfactual probe batch!
                    self.assertEqual(rpc_state["rpc_calls"], 2)

                    # mask_future_columns & control_mask get separate stage_dense cache tables (no collision!)
                    rpc_state["stage_future"] = stg_fut
                    rpc_state["probe_positions"] = None
                    for pos in (0, 5, 10):
                        rpc_state["pos"] = pos
                        sub_h = full_hist[fit_n + pos + 1 - 32 : fit_n + pos + 1]
                        fc_m = shim.predict_artifact(
                            digest,
                            sub_h,
                            future=stg_fut[pos],
                            history_columns=cols,
                            future_columns=fcols,
                            spec=spec,
                            mask_future_columns=["co2_setpoint_effective"],
                        )
                        exp_m, _ = broker.predict_artifact(
                            digest,
                            sub_h,
                            future=stg_fut[pos],
                            spec=spec,
                            columns=cols,
                            future_columns=fcols,
                            mask_future_columns=["co2_setpoint_effective"],
                        )
                        for t in spec["targets"]:
                            np.testing.assert_allclose(fc_m[t], exp_m[t], atol=1e-9)
                    # Only 1 additional RPC for all 3 masked origins!
                    self.assertEqual(rpc_state["rpc_calls"], 3)

                    cmask_call = {
                        "air_temperature": ["heating_setpoint", "ventilation_setpoint"],
                        "vpd_kpa": ["heating_setpoint"],
                        "co2_concentration": ["co2_setpoint_effective"],
                    }
                    for pos in (1, 7):
                        rpc_state["pos"] = pos
                        sub_h = full_hist[fit_n + pos + 1 - 32 : fit_n + pos + 1]
                        fc_cm = shim.predict_artifact(
                            digest,
                            sub_h,
                            future=stg_fut[pos],
                            history_columns=cols,
                            future_columns=fcols,
                            spec=spec,
                            control_mask=cmask_call,
                        )
                        exp_cm, _ = broker.predict_artifact(
                            digest,
                            sub_h,
                            future=stg_fut[pos],
                            spec=spec,
                            columns=cols,
                            future_columns=fcols,
                            control_mask=cmask_call,
                        )
                        for t in spec["targets"]:
                            np.testing.assert_allclose(fc_cm[t], exp_cm[t], atol=1e-9)
                    self.assertEqual(rpc_state["rpc_calls"], 4)

                    # Backward compatibility when broker returns single-origin response without stage_dense_cache
                    shim._clear_stage_dense_cache()

                    class _SingleOriginRpc:
                        def __init__(self) -> None:
                            self.calls = 0

                        def call(self, _method: str, _payload: dict[str, Any]) -> dict[str, Any]:
                            self.calls += 1
                            return {
                                "ok": True,
                                "result": {
                                    "output_kind": "forecasts",
                                    "forecasts": {"air_temperature": [21.5, 22.0]},
                                },
                                "error": None,
                            }

                    so_rpc = _SingleOriginRpc()
                    with mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": so_rpc}):
                        r1 = shim.predict_artifact(
                            digest, full_hist[:32], future=stg_fut[0],
                            history_columns=cols, future_columns=fcols, spec=spec,
                        )
                        r2 = shim.predict_artifact(
                            digest, full_hist[:32], future=stg_fut[0],
                            history_columns=cols, future_columns=fcols, spec=spec,
                        )
                    self.assertEqual(so_rpc.calls, 2)
                    self.assertEqual(r1["air_temperature"], [21.5, 22.0])
                    self.assertEqual(r2["air_temperature"], [21.5, 22.0])
            finally:
                broker.close()

    # ------------------------------------------------------------------
    # Fix 4b: client_shim dangling local_path guard (real cd1_mode_b bug)
    # ------------------------------------------------------------------
    def test_03_client_shim_dangling_local_path_fallback_and_symlink_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_dir = root / "acquired_models"
            acq_dir.mkdir(parents=True)
            # Recreate exact cd1_mode_b broken registry: unpinned key points to non-existent dir,
            # while duplicate @sha key points to the real weights directory on disk.
            real_dir = acq_dir / "google__timesfm-2.5-200m-pytorch@1d952420fba87f3c_c9946ea35a"
            real_dir.mkdir(parents=True)
            (real_dir / "model.safetensors").write_bytes(b"WEIGHTS")
            dangling_dir = acq_dir / "google__timesfm-2.5-200m-pytorch"
            self.assertFalse(dangling_dir.exists())

            outside_dir = root / "outside_target"
            outside_dir.mkdir(parents=True)
            sym_dir = acq_dir / "org__sym-model"
            sym_dir.symlink_to(outside_dir)

            reg_payload = {
                "schema": "ecogym.acquired-resources/1",
                "models": {
                    "google/timesfm-2.5-200m-pytorch": {
                        "repo_id": "google/timesfm-2.5-200m-pytorch",
                        "requested_revision": "",
                        "resolved_revision": "1d952420fba87f3c6dee4f240de0f1a0fbc790e3",
                        "revision": "1d952420fba87f3c6dee4f240de0f1a0fbc790e3",
                        "local_path": str(dangling_dir),
                    },
                    "google/timesfm-2.5-200m-pytorch@1d952420fba87f3c6dee4f240de0f1a0fbc790e3": {
                        "repo_id": "google/timesfm-2.5-200m-pytorch",
                        "requested_revision": "1d952420fba87f3c6dee4f240de0f1a0fbc790e3",
                        "resolved_revision": "1d952420fba87f3c6dee4f240de0f1a0fbc790e3",
                        "revision": "1d952420fba87f3c6dee4f240de0f1a0fbc790e3",
                        "local_path": str(real_dir),
                        "rel_path": real_dir.name,
                    },
                    "org/dangling-only": {
                        "repo_id": "org/dangling-only",
                        "requested_revision": "",
                        "local_path": str(acq_dir / "org__dangling-only"),
                    },
                    "org/sym-model": {
                        "repo_id": "org/sym-model",
                        "requested_revision": "",
                        "local_path": str(sym_dir),
                    },
                },
                "packages": {},
            }
            (acq_dir / "registry.json").write_text(json.dumps(reg_payload), encoding="utf-8")

            shim = _load_installed_shim(root / "ws", "_test_v27_shim_dangling")
            env = {
                "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir),
                shim_mod.JUDGE_RPC_ENV: "0",
                broker_mod.BROKER_URL_ENV: "",
                broker_mod.BROKER_TOKEN_ENV: "",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                # Must skip dangling unpinned entry and return the existing @sha entry!
                resolved = shim.acquired_model_path("google/timesfm-2.5-200m-pytorch")
                self.assertEqual(Path(resolved).resolve(), real_dir.resolve())
                self.assertTrue(Path(resolved).is_dir())

                # Dangling-only repo must raise ModelToolError (never return a non-existent path!)
                with self.assertRaises(shim.ModelToolError):
                    shim.acquired_model_path("org/dangling-only")

                # Symlinked local_path must be rejected!
                with self.assertRaises(shim.ModelToolError):
                    shim.acquired_model_path("org/sym-model")

    # ------------------------------------------------------------------
    # Fix 2: Chronos-Bolt catalog & worker + TimesFM 2.5 XReg + zero guard
    # ------------------------------------------------------------------
    def test_04_chronos_bolt_catalog_and_timesfm_xreg_with_zero_guard(self) -> None:
        # 4a. Chronos-Bolt catalog registration & dynamic acquisition unlock
        self.assertIn("chronos_bolt", catalog_mod.MODEL_CATALOG)
        self.assertEqual(catalog_mod.MODEL_CATALOG["chronos_bolt"].repo_id, "amazon/chronos-bolt-small")
        self.assertEqual(catalog_mod.catalog_ids_for_repo("amazon/chronos-bolt-small"), ("chronos_bolt",))
        self.assertEqual(catalog_mod.catalog_ids_for_repo("amazon/chronos-bolt-base"), ("chronos_bolt_base",))

        with tempfile.TemporaryDirectory() as tmp:
            acq_dir = Path(tmp) / "acq"
            bolt_dir = acq_dir / "amazon__chronos-bolt-small"
            bolt_dir.mkdir(parents=True)
            (bolt_dir / "model.safetensors").write_bytes(b"BOLT")
            reg = acquire_mod.AcquiredResourceRegistry(acq_dir)
            reg.record_model(
                "amazon/chronos-bolt-small",
                local_path=bolt_dir,
                resolved_revision="a910a045",
                files_count=1,
                size_bytes=4,
            )
            with mock.patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir)}, clear=False):
                cfg = config_mod.ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    model_acquire_enabled=True,
                )
                ctx = config_mod.ModelToolsContext.from_config(cfg)
                assert ctx is not None
                self.assertTrue(ctx.is_acquired_model("chronos_bolt"))
                self.assertTrue(ctx.is_model_allowed("chronos_bolt"))
                self.assertIn("chronos_bolt", ctx.allowed_models)

        # 4b. Chronos-Bolt worker execution (both context= and inputs= signatures + zero guard)
        seen_bolt_repos: list[str] = []

        class _FakeBoltPipe:
            def predict_quantiles(
                self, context: Any, prediction_length: int, quantile_levels: list[float]
            ) -> tuple[np.ndarray, np.ndarray]:
                arr = np.asarray(context, dtype=np.float64)
                if arr.ndim == 1:
                    arr = arr[None, :]
                last_vals = arr[:, -1:]
                # Intentionally emit small drift +0.15 even for all-zero series to verify zero guard!
                mean_fc = np.repeat(last_vals + 0.15, prediction_length, axis=1)
                return mean_fc[:, :, None], mean_fc

        def _fake_load_chronos(repo_id: str, _device: str) -> Any:
            seen_bolt_repos.append(repo_id)
            return _FakeBoltPipe()

        win_bolt = np.zeros((2, 16, 2), dtype=np.float64)
        win_bolt[0, :, 0] = np.linspace(10.0, 20.0, 16)
        win_bolt[1, :, 0] = 0.0  # all-zero uninoculated series!
        win_bolt[:, :, 1] = 1.0
        spec_bolt = {
            "targets": ["od_chla"],
            "horizons": [1, 2],
            "bounds": {"od_chla": [0.0, 100.0]},
        }
        with mock.patch.object(worker_mod, "_load_chronos", side_effect=_fake_load_chronos):
            fc_bolt, g_bolt = worker_mod._run_tsfm_batch(
                "chronos_bolt", win_bolt, spec_bolt, device="cpu", params={"batch_size": 4}
            )
        self.assertEqual(seen_bolt_repos, ["amazon/chronos-bolt-small"])
        self.assertEqual(fc_bolt.shape, (2, 1, 2))
        np.testing.assert_allclose(fc_bolt[0, 0], [20.15, 20.15], atol=1e-6)
        # All-zero uninoculated non-negative series pinned to exact 0.0!
        np.testing.assert_array_equal(fc_bolt[1, 0], [0.0, 0.0])
        self.assertEqual(g_bolt["device_used"], "cpu")

        # 4c. TimesFM 2.5 XReg covariate path, action_policy masking, fallback, & zero guard
        xreg_calls: list[dict[str, Any]] = []
        univar_calls: list[int] = []

        class _FakeTimesFM:
            def __init__(self, fail_xreg: bool = False) -> None:
                self.fail_xreg = fail_xreg

            def forecast(self, horizon: int, inputs: list[np.ndarray]) -> tuple[np.ndarray, None]:
                univar_calls.append(len(inputs))
                out = np.stack([np.full(horizon, float(a[-1]) + 0.25, dtype=np.float64) for a in inputs], axis=0)
                return out, None

            def forecast_with_covariates(
                self,
                inputs: list[np.ndarray],
                dynamic_numerical_covariates: dict[str, list[np.ndarray]],
                horizon: int = 2,
                xreg_mode: str = "xreg + timesfm",
                ridge: float = 1.0,
            ) -> tuple[np.ndarray, None]:
                if self.fail_xreg:
                    raise ImportError("xreg optional dependency unavailable")
                xreg_calls.append({
                    "keys": sorted(dynamic_numerical_covariates.keys()),
                    "lens": [len(v[0]) for v in dynamic_numerical_covariates.values()],
                    "xreg_mode": xreg_mode,
                })
                out = np.zeros((len(inputs), horizon), dtype=np.float64)
                for i, arr in enumerate(inputs):
                    base = float(arr[-1])
                    cov_shift = sum(
                        0.1 * float(dynamic_numerical_covariates[k][i][-1])
                        for k in sorted(dynamic_numerical_covariates)
                    )
                    out[i, :] = base + cov_shift + 0.1
                return out, None

        n_it, seq_l, max_h = 2, 16, 2
        # Cols: [air_temperature, co2_concentration, heating_setpoint, co2_setpoint_effective]
        win_tfm = np.zeros((n_it, seq_l, 4), dtype=np.float64)
        win_tfm[0, :, 0] = np.linspace(19.0, 21.0, seq_l)
        win_tfm[1, :, 0] = 0.0  # all-zero non-negative check!
        win_tfm[:, :, 1] = np.linspace(500.0, 600.0, seq_l)
        win_tfm[:, :, 2] = np.linspace(18.0, 22.0, seq_l)
        win_tfm[:, :, 3] = np.linspace(400.0, 800.0, seq_l)
        fut_base = np.zeros((n_it, max_h, 2), dtype=np.float64)
        fut_base[:, :, 0] = 24.0  # heating_setpoint
        fut_base[:, :, 1] = 700.0  # co2_setpoint_effective
        fut_co2_up = fut_base.copy()
        fut_co2_up[:, :, 1] += 500.0

        spec_tfm = {
            "targets": ["air_temperature", "co2_concentration"],
            "horizons": [1, 2],
            "bounds": {"air_temperature": [0.0, 50.0], "co2_concentration": [0.0, 5000.0]},
            "known_future_columns": ["heating_setpoint", "co2_setpoint_effective"],
            "known_future_specs": [
                {"name": "heating_setpoint", "role": "action"},
                {"name": "co2_setpoint_effective", "role": "action"},
            ],
        }
        policy_tfm = {
            "air_temperature": {"heating_setpoint": "positive", "co2_setpoint_effective": "masked"},
            "co2_concentration": {"co2_setpoint_effective": "positive", "heating_setpoint": "masked"},
        }
        f2p = np.array([2, 3], dtype=np.int32)

        tfm_params = {
            "batch_size": 4,
            "action_policy": policy_tfm,
            "future_columns": ["heating_setpoint", "co2_setpoint_effective"],
        }
        with mock.patch.object(worker_mod, "_load_timesfm", return_value=_FakeTimesFM(fail_xreg=False)):
            fc_t0, g_t0 = worker_mod._run_tsfm_batch(
                "timesfm25", win_tfm, spec_tfm, device="cpu",
                params=tfm_params, future_covariates=fut_base, future_to_past_col_map=f2p,
            )
            fc_t1, _ = worker_mod._run_tsfm_batch(
                "timesfm25", win_tfm, spec_tfm, device="cpu",
                params=tfm_params, future_covariates=fut_co2_up, future_to_past_col_map=f2p,
            )
        self.assertTrue(g_t0.get("xreg_used"))
        self.assertTrue(all(length == seq_l + max_h for c in xreg_calls for length in c["lens"]))
        # Exact zero sensitivity of air_temperature to masked co2_setpoint_effective!
        np.testing.assert_array_equal(fc_t0[:, 0, :], fc_t1[:, 0, :])
        # Active co2_concentration responds to co2_setpoint_effective!
        self.assertGreater(float(np.min(fc_t1[:, 1, :] - fc_t0[:, 1, :])), 10.0)
        # Non-negative all-zero series pinned to exact 0.0!
        np.testing.assert_array_equal(fc_t0[1, 0, :], [0.0, 0.0])

        # control_blind=True skips XReg and runs pure univariate
        xreg_calls.clear()
        univar_calls.clear()
        with mock.patch.object(worker_mod, "_load_timesfm", return_value=_FakeTimesFM(fail_xreg=False)):
            fc_cb, g_cb = worker_mod._run_tsfm_batch(
                "timesfm25", win_tfm, spec_tfm, device="cpu",
                params={"batch_size": 4, "control_blind": True},
                future_covariates=fut_base, future_to_past_col_map=f2p,
            )
        self.assertEqual(len(xreg_calls), 0)
        self.assertGreater(len(univar_calls), 0)
        self.assertFalse(g_cb.get("xreg_used", False))
        np.testing.assert_array_equal(fc_cb[1, 0, :], [0.0, 0.0])

        # XReg dependency error falls back cleanly to univariate with diagnostic reason
        univar_calls.clear()
        with mock.patch.object(worker_mod, "_load_timesfm", return_value=_FakeTimesFM(fail_xreg=True)):
            fc_fb, g_fb = worker_mod._run_tsfm_batch(
                "timesfm25", win_tfm, spec_tfm, device="cpu",
                params={"batch_size": 4},
                future_covariates=fut_base, future_to_past_col_map=f2p,
            )
        self.assertIn("ImportError", str(g_fb.get("xreg_fallback_reason") or ""))
        self.assertGreater(len(univar_calls), 0)
        self.assertTrue(np.all(np.isfinite(fc_fb)))

        # Signed target (lower_bound < 0) with all-zero history is NOT falsely zero-clamped
        spec_signed = {
            "targets": ["signed_flux"],
            "horizons": [1, 2],
            "bounds": {"signed_flux": [-10.0, 10.0]},
        }
        win_signed = np.zeros((1, 12, 1), dtype=np.float64)
        with mock.patch.object(worker_mod, "_load_timesfm", return_value=_FakeTimesFM(fail_xreg=False)):
            fc_signed, _ = worker_mod._run_tsfm_batch("timesfm25", win_signed, spec_signed, device="cpu", params={})
        np.testing.assert_allclose(fc_signed[0, 0], [0.25, 0.25], atol=1e-6)

    # ------------------------------------------------------------------
    # Fix 5: Mode B Colab notebook vm-restore JSON & replay logic
    # ------------------------------------------------------------------
    def test_05_colab_notebook_vm_restore_json_and_requested_revision_replay(self) -> None:
        raw_text = _NOTEBOOK_PATH.read_text(encoding="utf-8")
        nb = json.loads(raw_text)
        self.assertIsInstance(nb, dict)
        self.assertIn("cells", nb)
        self.assertGreaterEqual(len(nb["cells"]), 3)

        # Locate the Cell 3 replay_code snippet
        cell_src = ""
        for cell in nb["cells"]:
            joined = "".join(cell.get("source") or [])
            if "ACQUIRED_REPLAY_SUMMARY" in joined:
                cell_src = joined
                break
        self.assertTrue(cell_src, "vm-restore replay_code block not found in Mode B notebook")

        match = re.search(r"replay_code\s*=\s*r'''(.*?)'''", cell_src, flags=re.DOTALL)
        self.assertIsNotNone(match, "failed to extract replay_code triple-quoted block")
        assert match is not None
        replay_code = match.group(1)
        # Extracted Python must be syntactically valid
        ast.parse(replay_code)
        # Must NOT contain the broken `if resolved_rev: req_rev = resolved_rev` overwrite
        self.assertNotIn("if resolved_rev:\n        req_rev = resolved_rev", replay_code)

        # Execute the exact extracted replay_code against a realistic cd1_mode_b registry!
        with tempfile.TemporaryDirectory() as tmp:
            acq_dir = Path(tmp) / "acquired_models"
            acq_dir.mkdir(parents=True)
            already_dir = acq_dir / "amazon__chronos-bolt-small"
            already_dir.mkdir(parents=True)
            (already_dir / "model.safetensors").write_bytes(b"BOLT_WEIGHTS")
            (already_dir / ".ecogym_download_meta.json").write_text(
                json.dumps({"resolved_revision": "a910a04544e1ca518777f0ebc30f0ca2a0ea08bb"}),
                encoding="utf-8",
            )
            reg_data = {
                "schema": "ecogym.acquired-resources/1",
                "packages": {},
                "models": {
                    # Unpinned entry missing on fresh VM -> MUST replay with revision=None!
                    "google/timesfm-2.5-200m-pytorch": {
                        "repo_id": "google/timesfm-2.5-200m-pytorch",
                        "requested_revision": "",
                        "resolved_revision": "1d952420fba87f3c6dee4f240de0f1a0fbc790e3",
                        "revision": "1d952420fba87f3c6dee4f240de0f1a0fbc790e3",
                        "local_path": str(acq_dir / "google__timesfm-2.5-200m-pytorch"),
                        "reason": "Pre-download TimesFM",
                    },
                    # Legacy broken vm-restore duplicate @sha -> MUST be skipped!
                    "google/timesfm-2.5-200m-pytorch@1d952420fba87f3c6dee4f240de0f1a0fbc790e3": {
                        "repo_id": "google/timesfm-2.5-200m-pytorch",
                        "requested_revision": "1d952420fba87f3c6dee4f240de0f1a0fbc790e3",
                        "resolved_revision": "1d952420fba87f3c6dee4f240de0f1a0fbc790e3",
                        "revision": "1d952420fba87f3c6dee4f240de0f1a0fbc790e3",
                        "local_path": str(acq_dir / "google__timesfm-2.5-200m-pytorch@1d952420fba87f3c_c9946ea35a"),
                        "reason": "vm-restore: Pre-download TimesFM",
                    },
                    # Already present on disk (via rel_path even if local_path relocated) -> skipped!
                    "amazon/chronos-bolt-small": {
                        "repo_id": "amazon/chronos-bolt-small",
                        "requested_revision": "",
                        "resolved_revision": "a910a04544e1ca518777f0ebc30f0ca2a0ea08bb",
                        "local_path": "/old/vm/path/amazon__chronos-bolt-small",
                        "rel_path": "amazon__chronos-bolt-small",
                        "reason": "Bolt weights",
                    },
                    # Explicitly user-pinned revision -> MUST replay with revision="v2.1"!
                    "org/pinned-model@v2.1": {
                        "repo_id": "org/pinned-model",
                        "requested_revision": "v2.1",
                        "resolved_revision": "deadbeef1234",
                        "local_path": str(acq_dir / "org__pinned-model@v2.1"),
                        "reason": "Pinned version",
                    },
                },
            }
            (acq_dir / "registry.json").write_text(json.dumps(reg_data), encoding="utf-8")

            recorded_downloads: list[tuple[str, str | None]] = []

            def _fake_download(repo_id: str, *, revision: str | None = None, root: Path, **_kw: Any) -> dict[str, Any]:
                recorded_downloads.append((repo_id, revision))
                tdir = root / acquire_mod._target_dir_name(repo_id, revision)
                tdir.mkdir(parents=True, exist_ok=True)
                (tdir / "model.safetensors").write_bytes(b"OK")
                reg = acquire_mod.AcquiredResourceRegistry(root)
                res_sha = "1d952420fba87f3c6dee4f240de0f1a0fbc790e3" if "timesfm" in repo_id else "deadbeef1234"
                reg.record_model(
                    repo_id,
                    local_path=tdir,
                    revision=revision,
                    resolved_revision=res_sha,
                    files_count=1,
                    size_bytes=2,
                )
                return {"ok": True, "resolved_revision": res_sha}

            env_rep = {
                "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir),
                "ECOGYM_MODEL_RUNTIME_PYTHON": sys.executable,
            }
            with (
                mock.patch.dict(os.environ, env_rep, clear=False),
                mock.patch.object(acquire_mod, "download_model_weights", side_effect=_fake_download),
            ):
                ns: dict[str, Any] = {}
                exec(compile(replay_code, "vm_restore_cell3.py", "exec"), ns)

            # Exactly 2 downloads: unpinned timesfm (revision=None) + pinned org/pinned-model (revision="v2.1").
            self.assertEqual(
                recorded_downloads,
                [
                    ("google/timesfm-2.5-200m-pytorch", None),
                    ("org/pinned-model", "v2.1"),
                ],
            )
            self.assertTrue((acq_dir / "google__timesfm-2.5-200m-pytorch").is_dir())
            # Zero NEW duplicate @sha keys created for timesfm!
            snap = acquire_mod.AcquiredResourceRegistry(acq_dir).snapshot()
            self.assertEqual(snap["models"]["google/timesfm-2.5-200m-pytorch"]["requested_revision"], "")
            self.assertEqual(
                Path(snap["models"]["google/timesfm-2.5-200m-pytorch"]["local_path"]).resolve(),
                (acq_dir / "google__timesfm-2.5-200m-pytorch").resolve(),
            )


if __name__ == "__main__":
    unittest.main()
