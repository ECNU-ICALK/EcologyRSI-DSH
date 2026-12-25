"""V27 cross-workstream integration tests (Seams A, B, C, D) and 4-run V26 offline ledger replays.

Covers every cross-workstream boundary introduced across V27 Wave-1 commits:
- **Seam A** (`evolver.py` <-> `tabular_features.py` / `worker_main.py` / `broker.py` / `client_shim.py`):
  1. `EvolverTools.train_standalone_model` accepts, validates, canonicalizes (in dedup keys + ArtifactStore
     fallback), and forwards optional `action_policy` / `control_mask` through `_prepare_standalone_train_data`
     -> `tabular_features.build_tabular_train_dataset` -> `broker.train_standalone`, enforcing exact zero
     Jacobian (`d y_hat / d u_masked == 0`) in `TabMNet`.
  2. `EvolverTools._render_pretrained_probe_template` (`future=future`, active `segment_id` tail slicing,
     non-negative all-zero well preservation) integrates seamlessly with rendered `client_shim.forecast_tsfm`
     and `broker.handle_judge_call` across judge fast dense/probe warmup, modified-future causal fallback,
     and HTTP/array mode (threading `future_columns` for TimesFM XReg), plus `chronos_bolt` dynamic unlock.
- **Seam B** (`loop.py` <-> `lifecycle.py` / `runner.py` / `agent.py` / `gateway.py` / `discovery.py` / `evolver.py`):
  1. `Evolution._watch()` -> `ServiceGate` / `ModelHealth` attaches to production episode & evolver gateways
     both explicitly (`service_gate=gate` through `run_episode` / `run_evolver` / `discover_methods`) and via
     zero-upward-import `get_model_health(model_ref)` fallback.
  2. `loop.py` `_episode_health_fields` / `_is_high_extension_relay_outlier` consume V27 split telemetry
     (`hard_stall_compensated_seconds`, `slow_wait_compensated_seconds`, `ttfb_excess_seconds`,
     `stream_pause_seconds`, `asleep_seconds`) without misclassifying hard-stall outage compensation as a
     slow-wait relay outlier.
- **Seam C** (`loop.py` <-> `evolver.py` split measurement & probe scope):
  `loop.py` splits `orchestration_digest` away from `measurement` / `base_measurement` (zero `st_mtime_ns`)
  and passes active `measurement` / `base_measurement` explicitly into `run_evolver` ->
  `_observed_incumbent_episode_probe_rate` (isolating stale measurements even before `round_planned` is logged,
  while preserving continuity across orchestration-only edits and non-model-tools `base_measurement`).
- **Seam D** (`acquire.py` `get_model()` + `client_shim.py` `acquired_model_path`):
  Hardened `AcquiredResourceRegistry.get_model()` prefers verified existing on-disk directories over dangling
  non-existent `local_path` entries when duplicate `@sha` entries exist, while preserving metadata-only fallback.
- **Combined 4-Run V26 Ledger Replays** (`cd1_mode_a`, `cd1_mode_b`, `gh1_mode_a`, `gh1_mode_b`):
  Verifies all 4 live V26 audit ledgers end-to-end across `relay`, `gates`, `experience`, `playbook`,
  `evolver`, `loop`, `runner`, and `acquire`/`client_shim`.
"""

from __future__ import annotations

import inspect
import json
import os
import tempfile
import threading
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes import agent as agent_mod
from ecogym.episodes import runner as runner_mod
from ecogym.episodes.gateway import Gateway, get_model_health, unregister_model_health
from ecogym.episodes.judge import Limits
from ecogym.episodes.models import acquire as acquire_mod
from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import cache as cache_mod
from ecogym.episodes.models import catalog as catalog_mod
from ecogym.episodes.models import client_shim as client_shim_mod
from ecogym.episodes.models import config as model_config_mod
from ecogym.episodes.models import tabular_features as tf_mod
from ecogym.episodes.models import worker_main as worker_mod
from ecogym.episodes.runner import EpisodeConfig, _provider_starved
from ecogym.evaluation.gates import extract_active_control_info
from ecogym.evolution import discovery as discovery_mod
from ecogym.evolution import evolver as evolver_mod
from ecogym.evolution import experience as experience_mod
from ecogym.evolution import playbook as playbook_mod
from ecogym.evolution import relay as relay_mod
from ecogym.evolution.evolver import (
    EvolverSettings,
    EvolverTools,
    ToolError,
    _compute_local_to_holdout_shrinkage,
    _effective_pretrained_enabled,
    _observed_incumbent_episode_probe_rate,
    _template_monolith_check,
    run_evolver,
)
from ecogym.evolution.fold import fold
from ecogym.evolution.lifecycle import ServiceGate, model_key
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    Snapshot,
    State,
    _auto_fast_track_status,
    _episode_health_fields,
    _is_high_extension_relay_outlier,
)
from ecogym.harness import Harness, resolve, seed, store
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.task.spec import Target
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_task

_DEFAULT_V26_AUDIT_ROOT = Path(
    "/Users/jiezhou/.gemini/antigravity/brain/2b60f15a-9d35-4472-a6ff-293f2f96dd74/scratch/v26_audit"
)


def _v26_audit_root() -> Path | None:
    env_override = os.environ.get("ECOGYM_V26_AUDIT_DIR", "").strip()
    cand = Path(env_override).expanduser() if env_override else _DEFAULT_V26_AUDIT_ROOT
    return cand if cand.is_dir() else None


def _load_rendered_shim(module_name: str = "_test_v27_integ_shim") -> types.ModuleType:
    src = client_shim_mod.generate_client_shim_source()
    mod = types.ModuleType(module_name)
    exec(compile(src, f"{module_name}.py", "exec"), mod.__dict__)
    return mod


def _make_dual_target_action_bench(task_id: str = "integ.dual@1", *, days: int = 35, seed_val: int = 19):
    rng = np.random.default_rng(seed_val)
    n = days * 24
    hours = np.arange(1_000_000, 1_000_000 + n, dtype=np.int64)
    t_idx = np.arange(n, dtype=np.float64)
    u_heat = np.sin(2.0 * np.pi * t_idx / 24.0) + 0.3 * rng.normal(size=n)
    u_co2 = np.cos(2.0 * np.pi * t_idx / 12.0) + 0.3 * rng.normal(size=n)
    w_env = np.sin(2.0 * np.pi * t_idx / 48.0)
    y_temp = 20.0 + 1.5 * u_heat + 0.4 * w_env + 0.1 * rng.normal(size=n)
    y_co2 = 400.0 + 30.0 * u_co2 + 2.0 * w_env + 0.5 * rng.normal(size=n)
    specs = {
        "y_temp": ColumnSpec("y_temp", "state", "C"),
        "y_co2": ColumnSpec("y_co2", "state", "ppm"),
        "u_heat": ColumnSpec("u_heat", "action", "C"),
        "u_co2": ColumnSpec("u_co2", "action", "ppm"),
        "w_env": ColumnSpec("w_env", "environment", "u"),
    }
    frame = Frame.build(
        "dual_ds",
        "1h",
        [("A", hours, {"y_temp": y_temp, "y_co2": y_co2, "u_heat": u_heat, "u_co2": u_co2, "w_env": w_env})],
        specs,
    )
    task = synthetic_task(
        id=task_id,
        dataset="dual_ds",
        targets=(Target("y_temp", 1.0, (0.0, 50.0)), Target("y_co2", 1.0, (0.0, 2000.0))),
        known_future_roles=("action", "environment"),
        probes=(
            {"name": "heat_to_temp_pos", "column": "u_heat", "delta": 2.0, "target": "y_temp", "expected_sign": 1},
            {"name": "co2_to_temp_neutral", "column": "u_co2", "delta": 50.0, "target": "y_temp", "expected_sign": 0},
            {"name": "co2_to_co2_pos", "column": "u_co2", "delta": 50.0, "target": "y_co2", "expected_sign": 1},
            {"name": "heat_to_co2_neutral", "column": "u_heat", "delta": 2.0, "target": "y_co2", "expected_sign": 0},
        ),
    )
    return synthetic_bench(task=task, frame=frame)


def _make_evolver_tools(
    root: Path,
    *,
    benches: list[Any],
    model_context: Any | None = None,
    incumbent: Harness | None = None,
) -> EvolverTools:
    inc = incumbent or resolve("seed")
    return EvolverTools(
        root=root,
        incumbent=inc,
        names=("a",),
        tag="integ",
        smoke=benches[0],
        others=benches[1:],
        runtime=None,  # type: ignore[arg-type]
        limits=Limits(),
        forbidden=(),
        deadline=clock.now() + 600.0,
        usage=dict,
        event=lambda _k, _b: None,
        generation=1,
        model_context=model_context,
    )


class TestSeamAModeBEndToEnd(unittest.TestCase):
    """Seam A: evolver.py <-> tabular_features.py / worker_main.py / broker.py / client_shim.py."""

    def test_train_standalone_forwards_action_policy_control_mask_dedup_and_zero_jacobian(self) -> None:
        bench = _make_dual_target_action_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = artifacts_mod.ArtifactStore(root / "arts")
            seen_calls: list[dict[str, Any]] = []

            class _RecordingBroker:
                def train_standalone(self, **kwargs: Any) -> dict[str, Any]:
                    seen_calls.append(dict(kwargs))
                    w_path = root / f"w_{len(seen_calls)}.npz"
                    np.savez(w_path, w=np.array([float(len(seen_calls))], dtype=np.float32))
                    mf = art_store.save(
                        name=kwargs["name"],
                        kind=kwargs["kind"],
                        trainer=kwargs["trainer"],
                        weights=w_path,
                        weights_filename="weights.npz",
                        config=kwargs["config"],
                        train_tasks=kwargs["train_tasks"],
                        max_stage=kwargs["max_stage"],
                        feature_schema=kwargs["feature_schema"],
                        metrics={"device_used": "cpu"},
                    )
                    return {"artifact_digest": mf["digest"], "manifest": mf}

            ctx = model_config_mod.ModelToolsContext.from_config(
                model_config_mod.ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("tabm",),
                    model_max_trains_per_gen=6,
                ),
                run_id="evo:seam_a",
                generation=1,
                artifacts=art_store,
                broker=_RecordingBroker(),
            )
            tools = _make_evolver_tools(root / "w", benches=[bench], model_context=ctx)

            # Invalid action_policy mode must fail fast with ToolError
            with self.assertRaises(ToolError):
                tools.train_standalone_model(
                    "bad_pol_v1",
                    "tabular_regressor",
                    "tabm",
                    action_policy={"y_temp": {"u_co2": "bogus_mode"}},
                )

            policy = {
                "y_temp": {"u_heat": "positive", "u_co2": "masked"},
                "y_co2": {"u_co2": "positive", "u_heat": "masked"},
            }
            ctrl_mask = {"y_temp": ["u_heat"], "y_co2": ["u_co2"]}

            with mock.patch.object(
                tools, "_evaluate_probe_template", return_value={"status": "ok", "mean": 0.15}
            ):
                # 1) Explicit top-level action_policy + control_mask forwarded to tabular_features & broker
                r1 = tools.train_standalone_model(
                    "tabm_pol_v1",
                    "tabular_regressor",
                    "tabm",
                    action_policy=policy,
                    control_mask=ctrl_mask,
                    config={"epochs": 4, "seed": 7},
                )
                # 2) Equivalent call with omitted/reordered control_mask list via config -> DEDUP HIT (1 call!)
                r2 = tools.train_standalone_model(
                    "tabm_pol_v2_dup",
                    "tabular_regressor",
                    "tabm",
                    config={
                        "n_epochs": 4,
                        "seed": 7,
                        "action_policy": policy,
                        "control_mask": {"y_co2": ["u_co2"], "y_temp": ["u_heat"]},
                    },
                )
                # 3) Different control_mask -> MUST NOT collide in dedup cache or ArtifactStore fallback!
                r3 = tools.train_standalone_model(
                    "tabm_pol_v3_diff",
                    "tabular_regressor",
                    "tabm",
                    action_policy=policy,
                    control_mask={"y_temp": ["u_heat", "u_co2"], "y_co2": ["u_co2"]},
                    config={"epochs": 4, "seed": 7},
                )

            self.assertTrue(r1["ok"])
            self.assertTrue(r2["ok"])
            self.assertEqual(r1["artifact_digest"], r2["artifact_digest"])
            self.assertTrue(r3["ok"])
            self.assertNotEqual(r1["artifact_digest"], r3["artifact_digest"])
            self.assertEqual(len(seen_calls), 2, f"expected 2 unique trains (1 dedup hit), got {len(seen_calls)}")

            call0 = seen_calls[0]
            self.assertEqual(call0["action_policy"], policy)
            self.assertEqual(call0["control_mask"], ctrl_mask)
            fschema0 = call0["feature_schema"]
            self.assertEqual(fschema0["action_policy"], policy)
            self.assertEqual(fschema0["control_mask"], ctrl_mask)
            self.assertTrue(fschema0.get("per_target_masked_indices"))
            self.assertTrue(fschema0.get("per_target_monotone_signs"))
            self.assertTrue(fschema0.get("target_onehot_names"))

            # Verify exact pre-embedding hard-zeroing on neutral (y_temp, u_co2) across tabular_features
            # (guarantees exact zero Jacobian d y_hat / d u_co2 == 0 for ANY model incl. TabMNet!)
            x_tr = call0["train_data"]["X_train"]
            y_tr = call0["train_data"]["y_train"]
            self.assertGreater(x_tr.shape[0], 20)
            spec = evolver_mod.calibration_fit_prefix_data(bench)["spec"]
            hist_vals = np.asarray(evolver_mod.calibration_fit_prefix_data(bench)["values"][-48:], dtype=np.float64)
            cols = [c["name"] for c in spec["columns"]]
            fcols = list(spec["known_future_columns"])
            base_fut = np.zeros((max(spec["horizons"]), len(fcols)), dtype=np.float64)
            pert_fut = base_fut.copy()
            pert_fut[:, fcols.index("u_co2")] += 500.0  # massive neutral perturbation for y_temp!

            x_base = tf_mod.featurize_tabular_inference(
                hist_vals,
                base_fut,
                spec,
                fschema0,
                history_columns=cols,
                future_columns=fcols,
                action_policy=policy,
                control_mask=ctrl_mask,
            )[0]
            x_pert = tf_mod.featurize_tabular_inference(
                hist_vals,
                pert_fut,
                spec,
                fschema0,
                history_columns=cols,
                future_columns=fcols,
                action_policy=policy,
                control_mask=ctrl_mask,
            )[0]
            n_h = len(spec["horizons"])
            # Neutral target y_temp rows MUST be bit-for-bit identical under massive u_co2 perturbation!
            np.testing.assert_allclose(x_base[:n_h], x_pert[:n_h], atol=0.0, rtol=0.0)
            # Active target y_co2 rows MUST genuinely respond to u_co2 perturbation!
            self.assertGreater(float(np.max(np.abs(x_pert[n_h : 2 * n_h] - x_base[n_h : 2 * n_h]))), 1.0)
            # When torch is installed, also verify TabMNet end-to-end exact zero Jacobian!
            try:
                import torch
            except ImportError:
                torch = None
            if torch is not None:
                model_cfg = {
                    "epochs": 2,
                    "hidden_dim": 16,
                    "n_layers": 1,
                    "k_ensemble": 2,
                    "batch_size": 32,
                    "per_target_masked_indices": fschema0["per_target_masked_indices"],
                    "per_target_monotone_signs": fschema0["per_target_monotone_signs"],
                    "target_onehot_indices": fschema0["target_onehot_indices"],
                    "target_onehot_names": fschema0["target_onehot_names"],
                }
                fit_res = worker_mod._fit_pytorch_tabm(
                    x_tr[:128], y_tr[:128], config=model_cfg, seed=7, device="cpu"
                )
                net = worker_mod._build_pytorch_tabm_net(fit_res["arch_cfg"])
                net.load_state_dict({k: torch.as_tensor(v) for k, v in fit_res["state_dict"].items()})
                net.eval()
                with torch.no_grad():
                    p_base = net(torch.as_tensor(x_base, dtype=torch.float32)).numpy()
                    p_pert = net(torch.as_tensor(x_pert, dtype=torch.float32)).numpy()
                np.testing.assert_allclose(p_base[:n_h], p_pert[:n_h], atol=0.0, rtol=0.0)

    def test_pretrained_probe_template_matches_client_shim_and_broker_forecast_tsfm_seam(self) -> None:
        shim = _load_rendered_shim("_test_v27_integ_shim_tsfm")
        sig_params = inspect.signature(shim.forecast_tsfm).parameters
        self.assertIn("future", sig_params)

        # 1) Verify rendered probe template executes cleanly with real shim, passing future=future,
        #    slicing active segment_id, and pinning all-zero non-negative wells to exact 0.0.
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = Path(tmp) / "tpl"
            EvolverTools._render_pretrained_probe_template(tpl_dir, "timesfm25", {"context_length": 64})
            pred_src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")

            dispatched: list[tuple[str, dict[str, Any], dict[str, np.ndarray] | None]] = []

            def _fake_dispatch(method: str, payload: dict[str, Any], arrays: dict[str, np.ndarray] | None = None):
                dispatched.append((method, dict(payload), dict(arrays or {})))
                return {"forecasts": {"y_live": [12.5, 13.0], "y_zero": [0.42, 0.31]}}, {}

            shim._dispatch = _fake_dispatch  # type: ignore[attr-defined]
            spec = {
                "targets": ["y_live", "y_zero"],
                "horizons": [1, 2],
                "columns": [
                    {"name": "y_live", "role": "target"},
                    {"name": "y_zero", "role": "target"},
                    {"name": "u_act", "role": "action"},
                ],
                "known_future_columns": ["u_act"],
                "bounds": {"y_live": [0.0, 100.0], "y_zero": [0.0, 100.0]},
            }
            hist = {
                "columns": ["y_live", "y_zero", "u_act"],
                "values": np.array(
                    [
                        [99.0, 99.0, 1.0],  # old segment 0 -> must be sliced out in non-judge mode
                        [10.0, 0.0, 2.0],   # active segment 1 (y_zero identically 0.0!)
                        [11.0, 0.0, 3.0],
                    ],
                    dtype=np.float64,
                ),
                "segment_id": np.array([0, 1, 1], dtype=np.int64),
            }
            fut_map = {"u_act": np.array([4.0, 5.0], dtype=np.float64)}

            ns: dict[str, Any] = {}
            with mock.patch.dict("sys.modules", {"ecogym_models": shim}):
                exec(compile(pred_src, str(tpl_dir / "predictor.py"), "exec"), ns)
                pred = ns["Predictor"](spec)
                # Non-judge (array/HTTP) mode: passes future=fut_map -> future_covariates + future_columns!
                out_arr = pred.forecast(hist, future=fut_map)
                self.assertEqual(out_arr["y_live"], [12.5, 13.0])
                self.assertEqual(out_arr["y_zero"], [0.0, 0.0])  # all-zero non-negative well preserved!
                self.assertEqual(len(dispatched), 1)
                m0, p0, a0 = dispatched[0]
                self.assertEqual(m0, "forecast_tsfm")
                self.assertEqual(p0["source"], "array")
                self.assertEqual(p0["params"].get("future_columns"), ["u_act"])
                self.assertEqual(a0["history"].shape[0], 2)  # active segment tail only!
                np.testing.assert_allclose(a0["future_covariates"], [[4.0], [5.0]])

                # Judge mode with raw_history=True: sends source="raw_history" + future_covariates!
                with mock.patch.object(shim, "_is_judge_mode", return_value=True):
                    out_j = pred.forecast(hist, future=fut_map)
                self.assertEqual(out_j["y_zero"], [0.0, 0.0])
                self.assertEqual(len(dispatched), 2)
                _, p1, a1 = dispatched[1]
                self.assertEqual(p1["source"], "raw_history")
                self.assertEqual(p1["params"].get("future_columns"), ["u_act"])
                np.testing.assert_allclose(a1["future_covariates"], [[4.0], [5.0]])

        # 2) Broker handle_judge_call: unmodified raw future hits warmup_stage_tsfm;
        #    modified future cleanly falls back to single-origin forecast_tsfm with modified future_covariates!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=cache_mod.ModelCache(root / "cache"),
                artifacts=artifacts_mod.ArtifactStore(root / "arts"),
            )
            ipc_dir = root / "ipc"
            ipc_dir.mkdir()
            fit_vals = np.array([[10.0, 1.0], [11.0, 2.0]], dtype=np.float64)
            stg_vals = np.array([[12.0, 3.0], [13.0, 4.0]], dtype=np.float64)
            stg_fut = np.array([[[5.0], [6.0]], [[7.0], [8.0]]], dtype=np.float64)
            b_spec = {
                "targets": ["y_live"],
                "horizons": [1, 2],
                "known_future_columns": ["u_act"],
            }
            ctx_allow = SimpleNamespace(
                enabled=True,
                config=SimpleNamespace(model_device="cpu"),
                cache=None,
                artifacts=None,
                is_model_allowed=lambda *_a, **_kw: True,
                allowed_train_tasks=(),
                forbidden_tasks=(),
            )
            warmup_hits: list[int] = []
            single_hits: list[np.ndarray] = []

            def _fake_warmup(*_a: Any, **_kw: Any) -> dict[str, Any]:
                warmup_hits.append(1)
                return {
                    "forecasts": np.array([[[20.0, 21.0]], [[22.0, 23.0]]], dtype=np.float64),
                    "cache_hit": True,
                    "device_used": "cpu",
                }

            def _fake_single(*_a: Any, future_covariates: Any = None, **_kw: Any):
                single_hits.append(np.asarray(future_covariates, dtype=np.float64).copy())
                return {"y_live": [99.0, 100.0]}, False

            with (
                mock.patch.object(broker, "warmup_stage_tsfm", side_effect=_fake_warmup),
                mock.patch.object(broker, "forecast_tsfm", side_effect=_fake_single),
            ):
                # Unmodified future matching stage_future[1] -> fast warmup_stage_tsfm!
                np.savez(ipc_dir / "req_raw.npz", future_covariates=stg_fut[1])
                res_raw = broker.handle_judge_call(
                    "forecast_tsfm",
                    {
                        "model_id": "timesfm25",
                        "source": "raw_history",
                        "params": {"future_columns": ["u_act"]},
                        "ipc_file": "req_raw.npz",
                    },
                    session_id="s1",
                    ipc_dir=ipc_dir,
                    stage="calibration_uq",
                    columns=["y_live", "u_act"],
                    fit_time=np.array([0, 1]),
                    fit_values=fit_vals,
                    stage_time=np.array([2, 3]),
                    stage_values=stg_vals,
                    step="1h",
                    spec=b_spec,
                    position=1,
                    context=ctx_allow,
                    stage_future=stg_fut,
                    future_columns=("u_act",),
                )
                self.assertTrue(res_raw["ok"], res_raw)
                self.assertEqual(res_raw["result"]["forecasts"]["y_live"], [22.0, 23.0])
                self.assertEqual(len(warmup_hits), 1)
                self.assertEqual(len(single_hits), 0)

                # Modified future (template deliberately altered u_act) -> single-origin causal fallback!
                mod_fut = np.array([[0.0], [0.0]], dtype=np.float64)
                np.savez(ipc_dir / "req_mod.npz", future_covariates=mod_fut)
                res_mod = broker.handle_judge_call(
                    "forecast_tsfm",
                    {
                        "model_id": "timesfm25",
                        "source": "raw_history",
                        "params": {"future_columns": ["u_act"]},
                        "ipc_file": "req_mod.npz",
                    },
                    session_id="s1",
                    ipc_dir=ipc_dir,
                    stage="calibration_uq",
                    columns=["y_live", "u_act"],
                    fit_time=np.array([0, 1]),
                    fit_values=fit_vals,
                    stage_time=np.array([2, 3]),
                    stage_values=stg_vals,
                    step="1h",
                    spec=b_spec,
                    position=1,
                    context=ctx_allow,
                    stage_future=stg_fut,
                    future_columns=("u_act",),
                )
                self.assertTrue(res_mod["ok"], res_mod)
                self.assertEqual(res_mod["result"]["forecasts"]["y_live"], [99.0, 100.0])
                self.assertEqual(len(single_hits), 1)
                np.testing.assert_allclose(single_hits[0], mod_fut)

        # 3) Chronos-Bolt is in MODEL_CATALOG and unlocks via _effective_pretrained_enabled when acquired!
        self.assertIn("chronos_bolt", catalog_mod.MODEL_CATALOG)
        self.assertEqual(catalog_mod.MODEL_CATALOG["chronos_bolt"].repo_id, "amazon/chronos-bolt-small")
        fake_ctx = SimpleNamespace(
            enabled=True,
            config=SimpleNamespace(model_pretrained_enabled=False),
            is_model_allowed=lambda mid, category="pretrained": (category == "pretrained" and mid == "chronos_bolt"),
        )
        self.assertTrue(_effective_pretrained_enabled(fake_ctx))


class TestSeamBTransportOutageAndLoopTelemetry(unittest.TestCase):
    """Seam B: loop.py <-> lifecycle.py / runner.py / agent.py / gateway.py / discovery.py / evolver.py."""

    def test_service_gate_and_model_health_wired_in_production_episode_and_evolver(self) -> None:
        test_model = "deepseek-chat"
        canon = model_key(test_model) or test_model
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                bench = synthetic_bench()
                suite = SimpleNamespace(
                    id="s_gate",
                    title="s_gate",
                    train=[bench.task.id],
                    holdout=[],
                    digest="sg",
                    gates=SuiteGates(),
                    tasks=lambda _: [bench.task],
                )
                cfg = EvolveConfig(
                    suite="s_gate",
                    harness="seed",
                    model=test_model,
                    evolver_model=test_model,
                    outage_minutes=10.0,
                    retries=0,
                )
                with mock.patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                    evo = Evolution(cfg, root / "ledger.sqlite3")
                evo.benches = {bench.task.id: bench}
                h_seed = store(Harness.load(seed().root))
                view = {"seed": {"digest": h_seed.digest}, "incumbent": h_seed.digest, "rounds": []}
                evo._watch("evo:gate_test", view)

                gate = evo._gate(test_model)
                self.assertIsInstance(gate, ServiceGate)
                # Shared ModelHealth hook is auto-registered in gateway registry for zero-upward-import fallback!
                hook = get_model_health(canon)
                self.assertIsNotNone(hook)
                self.assertIs(hook, gate._health)

                # 1) Evolution._episode explicitly threads service_gate=gate into run_episode!
                captured_ep_kw: list[dict[str, Any]] = []

                def _fake_run_episode(_cfg: EpisodeConfig, _lp: Path, **kw: Any) -> dict[str, Any]:
                    captured_ep_kw.append(dict(kw))
                    return {
                        "episode": "ep:g1",
                        "status": "finished",
                        "score": 0.12,
                        "predictions": "p.npz",
                        "scored": {"status": "ok", "score": 0.12},
                        "tokens": 100,
                        "metered_tokens": 80,
                        "seconds": 5.0,
                        "hard_stall_compensated_seconds": 20.0,
                        "slow_wait_compensated_seconds": 0.0,
                        "asleep_seconds": 30.0,
                    }

                with mock.patch("ecogym.evolution.loop.run_episode", side_effect=_fake_run_episode):
                    entry = evo._episode(
                        "evo:gate_test",
                        0,
                        h_seed,
                        "incumbent",
                        None,
                        bench.task,
                        0,
                        Snapshot(until=0, guidance={bench.task.id: None}),
                        "plan1",
                        1,
                    )
                self.assertEqual(len(captured_ep_kw), 1)
                self.assertIs(captured_ep_kw[0].get("service_gate"), gate)
                # Split telemetry fields persisted onto round episode entry
                self.assertEqual(entry.get("hard_stall_compensated_seconds"), 20.0)
                self.assertEqual(entry.get("asleep_seconds"), 30.0)

                # 2) runner._run_episode forwards service_gate into make_gateway!
                gw_seen: list[Any] = []

                class _StopAfterGateway(RuntimeError):
                    pass

                def _spy_make_gateway(*_a: Any, **kw: Any) -> Any:
                    gw_seen.append(kw.get("service_gate"))
                    raise _StopAfterGateway("stop_early")

                ep_cfg = EpisodeConfig(task=bench.task.id, harness=h_seed.digest, model=test_model)
                with (
                    mock.patch.object(
                        runner_mod,
                        "discover_runtime",
                        return_value=SimpleNamespace(dsh=Path("/bin/true"), node_root=Path("/tmp")),
                    ),
                    mock.patch.object(runner_mod, "make_gateway", side_effect=_spy_make_gateway),
                    self.assertRaises(_StopAfterGateway),
                ):
                    runner_mod.run_episode(ep_cfg, root / "ledger.sqlite3", bench=bench, service_gate=gate)
                self.assertEqual(len(gw_seen), 1)
                self.assertIs(gw_seen[0], gate)

                # 3) Direct make_gateway with service_gate=None STILL resolves shared ModelHealth via model_ref!
                with mock.patch.object(agent_mod, "resolve_secret", return_value="sk-test-dummy"):
                    gw_attached = agent_mod.make_gateway(
                        root / "traj1", tokens=1000, deadline=clock.now() + 60.0, model=test_model, service_gate=gate
                    )
                    gw_fallback = agent_mod.make_gateway(
                        root / "traj2", tokens=1000, deadline=clock.now() + 60.0, model=test_model
                    )
                try:
                    self.assertIs(gw_attached._resolve_health_hook(), gate)
                    self.assertIs(gw_fallback._resolve_health_hook(), gate._health)
                finally:
                    gw_attached.close()
                    gw_fallback.close()

                # 4) discovery.discover_methods forwards service_gate into make_gateway_fn!
                disc_gw_seen: list[Any] = []

                def _spy_disc_gw(_traj: Path, **kw: Any) -> Any:
                    disc_gw_seen.append(kw.get("service_gate"))
                    raise _StopAfterGateway("stop_disc")

                with self.assertRaises(_StopAfterGateway):
                    discovery_mod.discover_methods(
                        root=root / "disc",
                        trajectory=root / "disc_traj",
                        runtime=SimpleNamespace(dsh=Path("/bin/true"), node_root=Path("/tmp")),  # type: ignore[arg-type]
                        settings=EvolverSettings(minutes=5.0, tokens=1000, model=test_model),
                        tasks=[bench.task],
                        benches={bench.task.id: bench},
                        limits=Limits(),
                        started=clock.now(),
                        cancel=None,
                        observe_search=lambda _c: None,
                        make_gateway_fn=_spy_disc_gw,
                        run_agent_fn=lambda *_a, **_kw: None,  # type: ignore[return-value]
                        service_gate=gate,
                    )
                self.assertEqual(len(disc_gw_seen), 1)
                self.assertIs(disc_gw_seen[0], gate)
        finally:
            unregister_model_health(canon)

    def test_loop_episode_health_fields_and_relay_outlier_split_telemetry(self) -> None:
        # 1) Pure hard-stall outage compensation (hard=300s, slow=0s, ext=300s, asleep=45s) MUST NOT
        #    trigger _is_high_extension_relay_outlier!
        hard_outage_src = {
            "lost_seconds": 300.0,
            "stalled_seconds": 300.0,
            "extended_seconds": 300.0,
            "hard_stall_compensated_seconds": 300.0,
            "slow_wait_compensated_seconds": 0.0,
            "ttfb_excess_seconds": 0.0,
            "stream_pause_seconds": 0.0,
            "asleep_seconds": 45.0,
            "exit_code": 0,
            "local_evaluations": 2,
            "submissions": 1,
        }
        hf_hard = _episode_health_fields(hard_outage_src, budget_seconds=480.0)
        self.assertEqual(hf_hard["uncompensated_lost_seconds"], 0.0)
        self.assertEqual(hf_hard["hard_stall_compensated_seconds"], 300.0)
        self.assertEqual(hf_hard["slow_wait_compensated_seconds"], 0.0)
        self.assertEqual(hf_hard["asleep_seconds"], 45.0)
        self.assertFalse(_is_high_extension_relay_outlier(hf_hard))

        # 2) High slow-wait extension (slow=220s > 40% of 480s, ttfb=180s, pause=90s) IS flagged as outlier!
        slow_ext_src = {
            "lost_seconds": 0.0,
            "stalled_seconds": 0.0,
            "extended_seconds": 220.0,
            "hard_stall_compensated_seconds": 0.0,
            "slow_wait_compensated_seconds": 220.0,
            "ttfb_excess_seconds": 180.0,
            "stream_pause_seconds": 90.0,
            "exit_code": 0,
            "local_evaluations": 2,
            "submissions": 1,
        }
        hf_slow = _episode_health_fields(slow_ext_src, budget_seconds=480.0)
        self.assertEqual(hf_slow["slow_wait_compensated_seconds"], 220.0)
        self.assertEqual(hf_slow["ttfb_excess_seconds"], 180.0)
        self.assertEqual(hf_slow["stream_pause_seconds"], 90.0)
        self.assertTrue(_is_high_extension_relay_outlier(hf_slow))

        # 3) Mixed outage + slow-wait: uncompensated_lost_seconds strictly uses hard_stall_compensated (NOT slow_comp)
        mixed_src = {
            "lost_seconds": 900.0,
            "stalled_seconds": 900.0,
            "extended_seconds": 340.0,
            "hard_stall_compensated_seconds": 100.0,
            "slow_wait_compensated_seconds": 240.0,
            "exit_code": 1,
            "local_evaluations": 1,
            "submissions": 0,
        }
        hf_mixed = _episode_health_fields(mixed_src, budget_seconds=1800.0)
        self.assertEqual(hf_mixed["uncompensated_lost_seconds"], 800.0)

        # 4) Bare object.__new__(Gateway) stays crash-free on V27 compensation properties
        gw_bare = object.__new__(Gateway)
        gw_bare._lock = threading.Lock()
        gw_bare._outcomes = [(0.0, False), (10.0, True)]
        gw_bare._stalled_spans = []
        gw_bare._queued_spans = []
        gw_bare.answered = 1
        gw_bare.stall_compensation_cap = 20.0
        self.assertAlmostEqual(gw_bare.compensated_seconds(until=15.0, include_ongoing=True), 10.0, places=6)
        self.assertAlmostEqual(gw_bare.outage_pause_seconds(until=15.0, include_ongoing=True), 0.0, places=6)


class TestSeamCMeasurementAndProbeScope(unittest.TestCase):
    """Seam C: loop.py split measurement/orchestration digest <-> evolver.py active probe scoping."""

    def test_loop_measurement_has_no_mtime_and_threads_active_measurement_into_evolver(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            suite = SimpleNamespace(
                id="s_meas",
                title="s_meas",
                train=[bench.task.id],
                holdout=[],
                digest="sm",
                gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.90),
                tasks=lambda _: [bench.task],
            )
            cfg = EvolveConfig(suite="s_meas", harness="seed", model="deepseek/deepseek-chat", retries=0)
            with mock.patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")
            evo.benches = {bench.task.id: bench}

            # 1) _measurement_payload must contain zero st_mtime_ns / mtime keys and exclude orchestration files
            payload = evo._measurement_payload(include_model_runtime=False)
            serialized = json.dumps(payload, sort_keys=True)
            self.assertNotIn("mtime", serialized)
            src_keys = set((payload.get("sources") or {}).keys())
            self.assertFalse(any("evolution/loop.py" in k or "evolution/evolver.py" in k for k in src_keys))

            # 2) _observed_incumbent_episode_probe_rate strictly scopes to explicit active measurement
            inc_dig = "inc_dig_v27"
            h_seed = store(Harness.load(seed().root))
            view_mixed = {
                "run_id": "evo:meas_test",
                "seed": {"digest": h_seed.digest, "name": "seed"},
                "incumbent": h_seed.digest,
                "config": {},
                "suite": {"train": [bench.task.id]},
                "notes": [],
                "adoptions": [],
                "rounds": [
                    {
                        "generation": 0,
                        "finished": True,
                        "incumbent": inc_dig,
                        "candidates": [],
                        "measurement": "old_v25_meas",
                        "base_measurement": "old_v25_base",
                        "orchestration_digest": "orch_v25",
                        "episodes": [
                            {
                                "episode": "ep:old1",
                                "role": "incumbent",
                                "harness": inc_dig,
                                "task": bench.task.id,
                                "probes": {"probe_status": "ok", "probe_pass_rate": 0.60},
                            }
                        ],
                    },
                    {
                        "generation": 1,
                        "finished": True,
                        "incumbent": inc_dig,
                        "candidates": [],
                        "measurement": "new_v27_meas",
                        "base_measurement": "new_v27_base",
                        "orchestration_digest": "orch_v27_a",
                        "episodes": [
                            {
                                "episode": "ep:new1",
                                "role": "incumbent",
                                "harness": inc_dig,
                                "task": bench.task.id,
                                "probes": {"probe_status": "ok", "probe_pass_rate": 0.94},
                            }
                        ],
                    },
                ],
            }
            # Matching active measurement (even if orchestration_digest changes later) returns 0.94 (not mixed 0.77!)
            self.assertEqual(
                _observed_incumbent_episode_probe_rate(
                    view_mixed, inc_dig, measurement="new_v27_meas", base_measurement="new_v27_base"
                ),
                0.94,
            )
            # Brand-new measurement before round_planned is written -> returns None (does NOT leak old_v25 or new_v27!)
            self.assertIsNone(
                _observed_incumbent_episode_probe_rate(
                    view_mixed, inc_dig, measurement="brand_new_v28_meas", base_measurement="brand_new_v28_base"
                )
            )
            # Same base_measurement with different Mode-B full measurement -> matches for non-model-tools incumbent
            self.assertEqual(
                _observed_incumbent_episode_probe_rate(
                    view_mixed, inc_dig, measurement="new_v27_modeb_alt", base_measurement="new_v27_base"
                ),
                0.94,
            )

            # 3) Evolution._propose explicitly passes active measurement & base_measurement to run_evolver!
            seen_ev_kw: list[dict[str, Any]] = []

            def _fake_run_evolver(**kw: Any) -> dict[str, Any]:
                seen_ev_kw.append(dict(kw))
                return {
                    "session": {"status": "finished", "seconds": 1.0, "stalled_seconds": 0.0},
                    "candidates": [],
                    "warnings": [],
                }

            with (
                mock.patch("ecogym.evolution.loop.run_evolver", side_effect=_fake_run_evolver),
                mock.patch("ecogym.episodes.expert.guidance", return_value=[]),
                mock.patch.object(evo, "_log"),
                mock.patch.object(evo, "_sync_writer_lease"),
            ):
                evo._propose(
                    "evo:meas_test",
                    1,
                    h_seed,
                    {"seed": {"digest": h_seed.digest}, "incumbent": h_seed.digest, "rounds": []},
                    State(generation=1, incumbent=h_seed.digest, tried=set(), frontier=()),
                    Snapshot(until=0, guidance={bench.task.id: None}),
                )
            self.assertEqual(len(seen_ev_kw), 1)
            self.assertEqual(seen_ev_kw[0].get("measurement"), evo._measurement())
            self.assertEqual(seen_ev_kw[0].get("base_measurement"), evo._base_measurement())

            # 4) Verify run_evolver forwards measurement/base_measurement into _observed_incumbent_episode_probe_rate
            probe_rate_calls: list[tuple[str | None, str | None]] = []
            orig_obs = evolver_mod._observed_incumbent_episode_probe_rate

            def _spy_obs(v: Any, d: str, *, measurement: str | None = None, base_measurement: str | None = None):
                probe_rate_calls.append((measurement, base_measurement))
                return orig_obs(v, d, measurement=measurement, base_measurement=base_measurement)

            with (
                mock.patch.object(evolver_mod, "_observed_incumbent_episode_probe_rate", side_effect=_spy_obs),
                mock.patch.object(evolver_mod, "discover_runtime", return_value=SimpleNamespace(python_roots=())),
                mock.patch.object(
                    evolver_mod,
                    "make_gateway",
                    return_value=SimpleNamespace(
                        has_deepseek=False,
                        has_free_search=False,
                        has_search=False,
                        search_enabled=False,
                        deadline=clock.now() + 600,
                        token_budget=10000,
                        on_call=None,
                        tool_call_timeout_ms=600000,
                        usage=lambda: {},
                        effective_deadline=lambda *_a, **_kw: clock.now() + 600,
                    ),
                ),
                mock.patch.object(
                    evolver_mod,
                    "run_agent",
                    return_value=SimpleNamespace(
                        status="finished",
                        activity={},
                        to_dict=lambda: {"status": "finished", "seconds": 1.0},
                    ),
                ),
                mock.patch.object(evolver_mod, "_warm_incumbent_evals", return_value=({}, {}, False)),
            ):
                run_evolver(
                    run_id="evo:meas_test",
                    generation=2,
                    incumbent=h_seed,
                    suite=suite,
                    tasks=[bench.task],
                    benches={bench.task.id: bench},
                    view=view_mixed,
                    ledger_path=root / "ledger.sqlite3",
                    settings=EvolverSettings(minutes=5.0, tokens=10000, candidates=1),
                    repeats=1,
                    episode_minutes=5.0,
                    episode_tokens=10000,
                    model=None,
                    limits=Limits(),
                    measurement="brand_new_v28_meas",
                    base_measurement="brand_new_v28_base",
                )
            self.assertEqual(probe_rate_calls, [("brand_new_v28_meas", "brand_new_v28_base")])


class TestSeamDAcquireGetModelHardening(unittest.TestCase):
    """Seam D: acquire.py get_model() + client_shim acquired_model_path prefer existing on-disk dirs."""

    def test_get_model_and_client_shim_skip_dangling_entry_for_existing_sha_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            acq_root = Path(tmp) / "acquired_models"
            acq_root.mkdir(parents=True)
            real_sha_dir = acq_root / "google__timesfm-2.5-200m-pytorch@1d952420fba87f3c"
            real_sha_dir.mkdir(parents=True)
            (real_sha_dir / "model.safetensors").write_bytes(b"WEIGHTS_OK")

            reg_payload = {
                "schema": acquire_mod.ACQUIRED_REGISTRY_SCHEMA,
                "updated_at": "2026-12-24T00:00:00Z",
                "packages": {},
                "models": {
                    # Unpinned default key points to DANGLING missing directory!
                    "google/timesfm-2.5-200m-pytorch": {
                        "repo_id": "google/timesfm-2.5-200m-pytorch",
                        "requested_revision": "",
                        "revision": "1d952420fba87f3c",
                        "resolved_revision": "1d952420fba87f3c",
                        "local_path": str(acq_root / "google__timesfm-2.5-200m-pytorch"),
                        "rel_path": "google__timesfm-2.5-200m-pytorch",
                    },
                    # Duplicate @sha key actually exists on disk!
                    "google/timesfm-2.5-200m-pytorch@1d952420fba87f3c": {
                        "repo_id": "google/timesfm-2.5-200m-pytorch",
                        "requested_revision": "1d952420fba87f3c",
                        "revision": "1d952420fba87f3c",
                        "resolved_revision": "1d952420fba87f3c",
                        "local_path": str(real_sha_dir),
                        "rel_path": real_sha_dir.name,
                    },
                    # Metadata-only entry with no on-disk dir anywhere (backward compatibility check)
                    "org/metadata-only": {
                        "repo_id": "org/metadata-only",
                        "requested_revision": "",
                        "revision": "main",
                        "resolved_revision": "abc123",
                        "local_path": str(acq_root / "org__metadata-only"),
                        "rel_path": "org__metadata-only",
                    },
                },
            }
            (acq_root / "registry.json").write_text(json.dumps(reg_payload), encoding="utf-8")

            reg = acquire_mod.AcquiredResourceRegistry(acq_root)
            picked = reg.get_model("google/timesfm-2.5-200m-pytorch")
            self.assertIsNotNone(picked)
            assert picked is not None
            self.assertEqual(Path(picked["local_path"]).resolve(), real_sha_dir.resolve())

            # Metadata-only fallback still returns the entry when no directory exists on disk
            meta_only = reg.get_model("org/metadata-only")
            self.assertIsNotNone(meta_only)
            assert meta_only is not None
            self.assertEqual(meta_only["repo_id"], "org/metadata-only")

            # Client shim acquired_model_path also resolves to the existing on-disk directory
            shim = _load_rendered_shim("_test_v27_integ_shim_acq")
            with mock.patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root)}):
                resolved = shim.acquired_model_path("google/timesfm-2.5-200m-pytorch")
            self.assertEqual(Path(resolved).resolve(), real_sha_dir.resolve())

            # Once the unpinned default directory ALSO exists on disk, default key is preferred again!
            default_dir = acq_root / "google__timesfm-2.5-200m-pytorch"
            default_dir.mkdir(parents=True)
            (default_dir / "model.safetensors").write_bytes(b"DEFAULT_OK")
            picked_default = reg.get_model("google/timesfm-2.5-200m-pytorch")
            self.assertIsNotNone(picked_default)
            assert picked_default is not None
            self.assertEqual(Path(picked_default["local_path"]).resolve(), default_dir.resolve())


class TestCombinedFourRunV26LedgerReplays(unittest.TestCase):
    """Combined offline read-only replay gate across all 4 live V26 audit ledgers."""

    def test_combined_four_run_v26_audit_replays(self) -> None:
        audit_root = _v26_audit_root()
        if audit_root is None:
            self.skipTest("V26 audit ledgers not available (set ECOGYM_V26_AUDIT_DIR to run)")

        # ---- 1. cd1_mode_a: active-measurement probe scope + hidden-vs-smoke relay ranking ----
        cd1_a_ledger = audit_root / "cd1_mode_a" / "ledger.sqlite3"
        self.assertTrue(cd1_a_ledger.is_file(), f"missing {cd1_a_ledger}")
        with Ledger(cd1_a_ledger) as led:
            rid_a = sorted({ev.run_id for ev in led.events(kind="evolve_started")})[0]
            view_a = fold(led.events(rid_a))
        inc_a_seed = view_a["seed"]["digest"]
        obs_pr_a = _observed_incumbent_episode_probe_rate(view_a, inc_a_seed)
        self.assertIsNotNone(obs_pr_a)
        assert obs_pr_a is not None
        # Strictly V26 pool (>= 0.90), zero dilution from V25 rounds (~0.8597)!
        self.assertGreaterEqual(obs_pr_a, 0.90)

        # G7 winner 705e0020 stays feasible & #1 under V27 hidden-vs-smoke separation
        g7_rounds = [r for r in view_a["rounds"] if r["generation"] == 7 and r.get("finished")]
        self.assertTrue(g7_rounds)
        g7_stages = g7_rounds[-1].get("relay_stages") or []
        finalists_g7 = relay_mod.select_finalists(
            g7_stages,
            limit=1,
            required_probe_pass_rate=0.90,
        )
        self.assertEqual(len(finalists_g7), 1)
        self.assertTrue(str(finalists_g7[0]["digest"]).startswith("705e0020"))
        self.assertTrue(finalists_g7[0].get("feasible"))

        # ---- 2. cd1_mode_b: ceteris-paribus no sign-flip + VOI fast-track + registry + LOC cap ----
        cd1_b_ledger = audit_root / "cd1_mode_b" / "ledger.sqlite3"
        self.assertTrue(cd1_b_ledger.is_file(), f"missing {cd1_b_ledger}")
        with Ledger(cd1_b_ledger) as led:
            rid_b = sorted({ev.run_id for ev in led.events(kind="evolve_started")})[0]
            view_b = fold(led.events(rid_b))
        art_b = experience_mod.build_experience_artifacts(view_b)
        g8a_recs = [
            r
            for r in (art_b.get("attribution_records") or ())
            if r.get("generation") == 8 and r.get("label") == "g8a"
        ]
        self.assertTrue(g8a_recs)
        g8a = g8a_recs[-1]
        self.assertEqual(g8a.get("base_hidden_scale"), "template")
        b_groups = g8a.get("base_groups") or {}
        for k_mc in ("b2.control@1", "microcosm_algae_b2_2026_v2"):
            if k_mc in b_groups:
                self.assertGreaterEqual(float(b_groups[k_mc]), -1e-6)

        ft_b, _ft_b_reason = _auto_fast_track_status(view_b, min_delta=0.005, task_cap=0.05)
        self.assertTrue(ft_b, f"cd1_mode_b should unlock auto_fast_track under V27 VOI: {_ft_b_reason}")

        # Verify actual cd1_mode_b/acquired_registry.json duplicate @sha recovery under Seam D
        cd1_b_reg_file = audit_root / "cd1_mode_b" / "acquired_registry.json"
        if cd1_b_reg_file.is_file():
            raw_reg = json.loads(cd1_b_reg_file.read_text(encoding="utf-8"))
            with tempfile.TemporaryDirectory() as tmp:
                acq_tmp = Path(tmp) / "acq"
                acq_tmp.mkdir()
                sha_key = "google/timesfm-2.5-200m-pytorch@1d952420fba87f3c6dee4f240de0f1a0fbc790e3"
                sha_entry = raw_reg["models"][sha_key]
                sha_dir = acq_tmp / Path(sha_entry["local_path"]).name
                sha_dir.mkdir(parents=True)
                (sha_dir / "model.safetensors").write_bytes(b"OK")
                sha_entry_copy = dict(sha_entry, local_path=str(sha_dir), rel_path=sha_dir.name)
                unpinned_copy = dict(
                    raw_reg["models"]["google/timesfm-2.5-200m-pytorch"],
                    local_path=str(acq_tmp / "missing_timesfm_dir"),
                    rel_path="missing_timesfm_dir",
                )
                (acq_tmp / "registry.json").write_text(
                    json.dumps(
                        {
                            "schema": acquire_mod.ACQUIRED_REGISTRY_SCHEMA,
                            "packages": {},
                            "models": {
                                "google/timesfm-2.5-200m-pytorch": unpinned_copy,
                                sha_key: sha_entry_copy,
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                picked_cd1 = acquire_mod.AcquiredResourceRegistry(acq_tmp).get_model("google/timesfm-2.5-200m-pytorch")
                self.assertIsNotNone(picked_cd1)
                assert picked_cd1 is not None
                self.assertEqual(Path(picked_cd1["local_path"]).resolve(), sha_dir.resolve())

        # Verify universal template/**/*.py cap catches cd1_mode_b's 1,201L ecotk/worldmodel.py if present
        cd1_b_harnesses = audit_root / "cd1_mode_b" / "harnesses"
        if cd1_b_harnesses.is_dir():
            wm_files = list(cd1_b_harnesses.glob("*/template/ecotk/worldmodel.py"))
            big_wm = [p for p in wm_files if len(p.read_text(encoding="utf-8").splitlines()) > 850]
            if big_wm:
                mono_err, _mono_warn = _template_monolith_check(big_wm[0].parents[2])
                self.assertTrue(mono_err, f"expected V27 universal LOC cap to block {big_wm[0]}")

        # ---- 3. gh1_mode_a: active-control extraction recovers 100% of Gen 1 probes (was null in V26!) ----
        gh1_a_ledger = audit_root / "gh1_mode_a" / "ledger.sqlite3"
        self.assertTrue(gh1_a_ledger.is_file(), f"missing {gh1_a_ledger}")
        with Ledger(gh1_a_ledger) as led:
            rid_ga = sorted({ev.run_id for ev in led.events(kind="evolve_started")})[0]
            view_ga = fold(led.events(rid_ga))
        g1_ga = [r for r in view_ga["rounds"] if r["generation"] == 1 and r.get("finished")]
        self.assertTrue(g1_ga)
        g1_cand_eps = [e for e in (g1_ga[-1].get("episodes") or ()) if e.get("role") == "candidate"]
        self.assertGreater(len(g1_cand_eps), 0)
        by_task_ga: dict[str, list[dict[str, Any]]] = {}
        for ep in g1_cand_eps:
            by_task_ga.setdefault(str(ep["task"]), []).append(ep)
        evo_ga = object.__new__(Evolution)
        evo_ga.suite = SimpleNamespace(
            gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.90)
        )
        evo_ga.benches = {tid: SimpleNamespace(task=SimpleNamespace(id=tid)) for tid in by_task_ga}
        for tid, t_eps in by_task_ga.items():
            # Verify V27 extract_active_control_info & Evolution._task_pair_v2_metadata recover non-null
            # active_control_pass_rate & active_control_total from gh1_mode_a Gen 1 episodes!
            for ep in t_eps:
                _p_ac, t_ac, r_ac = extract_active_control_info(ep.get("probes"))
                self.assertIsNotNone(r_ac, f"gh1_mode_a {tid} active_control_pass_rate missing")
                self.assertIsNotNone(t_ac)
                assert t_ac is not None
                self.assertGreater(t_ac, 0)
            fake_task = SimpleNamespace(id=tid, probes=({"name": "p1"},), diagnostics=())
            dummy_evals = [SimpleNamespace(raw_predicted=np.zeros((1, 1)), clipped=np.zeros((1, 1))) for _ in t_eps]
            meta_ga = evo_ga._task_pair_v2_metadata(
                fake_task,  # type: ignore[arg-type]
                t_eps,
                dummy_evals,  # type: ignore[arg-type]
                None,
                run_id=rid_ga,
                generation=1,
            )
            self.assertIsNotNone(meta_ga.get("active_control_pass_rate"))
            self.assertGreater(int(meta_ga.get("active_control_total") or 0), 0)

        # ---- 4. gh1_mode_b: SSL outage catch + micro-step noise shutdown + VOI + shrinkage alert ----
        gh1_b_ledger = audit_root / "gh1_mode_b" / "ledger.sqlite3"
        self.assertTrue(gh1_b_ledger.is_file(), f"missing {gh1_b_ledger}")
        with Ledger(gh1_b_ledger) as led:
            rid_gb = sorted({ev.run_id for ev in led.events(kind="evolve_started")})[0]
            view_gb = fold(led.events(rid_gb))
            # Check both escaped Gen 2 Stage 1 Tomato SSL-outage crashed episodes are caught by V27 _provider_starved!
            for ep_id in ("ep:be66dd856772", "ep:003b875221aa"):
                ep_evs = led.events(ep_id)
                fin_evs = [ev.body for ev in ep_evs if ev.kind == "episode_finished"]
                self.assertTrue(fin_evs, f"missing episode_finished for {ep_id}")
                fin = fin_evs[-1]
                sess_like = SimpleNamespace(
                    status=fin.get("status", "crashed"),
                    lost_seconds=float(fin.get("lost_seconds") or 0.0),
                    stalled_seconds=float(fin.get("stalled_seconds") or 0.0),
                    extended_seconds=float(fin.get("extended_seconds") or 0.0),
                    excess_slow_wait_seconds=float(fin.get("excess_slow_wait_seconds") or 0.0),
                    failed_calls=int(fin.get("failed_calls") or 0),
                    answered_calls=int(fin.get("answered_calls") or 0),
                    upstream_error=fin.get("upstream_error") or "",
                )
                tools_like = SimpleNamespace(
                    evaluations=int(fin.get("local_evaluations") or 0),
                    submissions=[],
                    final=lambda: None,
                    kept_start=None,
                )
                note = _provider_starved(sess_like, tools_like, 1800.0)
                self.assertIsNotNone(note, f"{ep_id} MUST be classified infra_failed under V27 _provider_starved")

        # Experience + Playbook hygiene on gh1_mode_b: G4b/G5a/G6a noise -> INCONCLUSIVE_NOISE, no dup ops
        art_gb = experience_mod.build_experience_artifacts(view_gb)
        recs_gb = art_gb.get("attribution_records") or []
        by_gen_label = {(r.get("generation"), r.get("label")): r for r in recs_gb}
        for key_gl in ((4, "g4b"), (5, "g5a"), (6, "g6a")):
            if key_gl in by_gen_label:
                self.assertEqual(
                    by_gen_label[key_gl].get("verdict"),
                    experience_mod.VERDICT_INCONCLUSIVE_NOISE,
                    f"gh1_mode_b {key_gl} should be INCONCLUSIVE_NOISE under V27",
                )
        # Shrinkage alert fires (> 50% local->holdout shrinkage)
        shrink_gb = _compute_local_to_holdout_shrinkage(recs_gb)
        self.assertIsNotNone(shrink_gb)
        assert shrink_gb is not None
        self.assertGreater(float(shrink_gb["shrinkage_ratio"]), 0.50)

        # VOI fast-track unlocks cleanly on gh1_mode_b Gen 1 view slice
        view_gb_g1 = dict(view_gb, rounds=[r for r in view_gb["rounds"] if r["generation"] <= 1])
        ft_gb1, _ft_gb1_reason = _auto_fast_track_status(view_gb_g1, min_delta=0.005, task_cap=0.05)
        self.assertTrue(ft_gb1, f"gh1_mode_b Gen 1 should unlock auto_fast_track: {_ft_gb1_reason}")

        # Playbook curation emits zero simultaneous MARK_ABSORBED + SUPPORT on the same mechanism in one round
        curated_g4 = playbook_mod.curate_round_deltas(view_gb, generation=4) or {}
        ops_by_id: dict[str, set[str]] = {}
        for op in curated_g4.get("ops") or ():
            ops_by_id.setdefault(str(op.get("id") or ""), set()).add(str(op.get("op") or ""))
        for mid, kinds in ops_by_id.items():
            self.assertFalse(
                {"MARK_ABSORBED", "SUPPORT"}.issubset(kinds),
                f"duplicate MARK_ABSORBED+SUPPORT emitted for {mid}: {kinds}",
            )


class TestV27CriticRegressionFixes(unittest.TestCase):
    """Focused regression tests for all 5 bugs caught by adversarial critic review (#110)."""

    def test_01_tsfm_warmup_overwrites_stale_future_columns_after_keep_ch_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=cache_mod.ModelCache(root / "cache"),
                artifacts=artifacts_mod.ArtifactStore(root / "arts"),
            )
            # dead_env is all-NaN in fit -> dropped by _live_future_channel_indices (keep_ch = [1, 2])
            columns = ["y_temp", "dead_env", "u_heat", "u_co2"]
            fit_vals = np.column_stack([
                np.linspace(20.0, 22.0, 12),
                np.full(12, np.nan),
                np.linspace(1.0, 2.0, 12),
                np.linspace(400.0, 420.0, 12),
            ])
            stg_vals = np.column_stack([
                np.linspace(22.0, 23.0, 4),
                np.full(4, np.nan),
                np.linspace(2.0, 3.0, 4),
                np.linspace(420.0, 430.0, 4),
            ])
            stg_fut = np.ones((4, 2, 3), dtype=np.float64)
            fcols = ("dead_env", "u_heat", "u_co2")
            spec = {
                "targets": ["y_temp"],
                "horizons": [1, 2],
                "columns": [
                    {"name": "y_temp", "role": "target"},
                    {"name": "dead_env", "role": "environment"},
                    {"name": "u_heat", "role": "action"},
                    {"name": "u_co2", "role": "action"},
                ],
                "known_future_columns": list(fcols),
                "probes": [
                    {"name": "co2_neutral", "column": "u_co2", "target": "y_temp", "expected_sign": 0},
                ],
            }
            seen_worker: list[tuple[list[str], int]] = []

            def _fake_worker(_op: str, payload: dict[str, Any], in_arrays: dict[str, np.ndarray], **_kw: Any):
                fc = list((payload.get("params") or {}).get("future_columns") or ())
                n_ch = int(in_arrays["future_covariates"].shape[2])
                seen_worker.append((fc, n_ch))
                n_win = int(in_arrays["batch_windows"].shape[0])
                return {"device_used": "cpu"}, {"forecasts": np.zeros((n_win, 1, 2), dtype=np.float64)}

            # Caller supplies all 3 future_columns in params (exact client_shim behavior!)
            caller_params = {"future_columns": list(fcols)}
            with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker):
                broker.warmup_stage_tsfm(
                    "timesfm25",
                    stage="calibration_uq",
                    columns=columns,
                    fit_time=np.arange(12),
                    fit_values=fit_vals,
                    stage_time=np.arange(12, 16),
                    stage_values=stg_vals,
                    step="1h",
                    spec=spec,
                    stage_future=stg_fut,
                    future_columns=fcols,
                    context_length=8,
                    params=caller_params,
                )
                broker.warmup_probe_tsfm(
                    "timesfm25",
                    stage="calibration_uq",
                    columns=columns,
                    fit_time=np.arange(12),
                    fit_values=fit_vals,
                    stage_time=np.arange(12, 16),
                    stage_values=stg_vals,
                    step="1h",
                    spec=spec,
                    probe_positions=np.array([0, 2], dtype=np.int64),
                    stage_future=stg_fut + 0.5,
                    future_columns=fcols,
                    context_length=8,
                    params=caller_params,
                )
            self.assertEqual(len(seen_worker), 2)
            for fc_seen, n_ch_seen in seen_worker:
                self.assertEqual(n_ch_seen, 2)
                self.assertEqual(fc_seen, ["u_heat", "u_co2"])

    def test_02_judge_forecast_tsfm_subset_and_reordered_future_no_crash_and_exact_pairing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=cache_mod.ModelCache(root / "cache"),
                artifacts=artifacts_mod.ArtifactStore(root / "arts"),
            )
            ipc_dir = root / "ipc"
            ipc_dir.mkdir()
            columns = ["y_temp", "dead_env", "u_heat", "u_co2"]
            fit_vals = np.ones((6, 4), dtype=np.float64)
            stg_vals = np.ones((3, 4), dtype=np.float64)
            stg_fut = np.ones((3, 2, 3), dtype=np.float64)
            stage_fcols = ("dead_env", "u_heat", "u_co2")
            stage_f2p = np.array([1, 2, 3], dtype=np.int32)
            spec = {
                "targets": ["y_temp"],
                "horizons": [1, 2],
                "known_future_columns": list(stage_fcols),
            }
            ctx_allow = SimpleNamespace(
                enabled=True,
                config=SimpleNamespace(model_device="cpu"),
                cache=None,
                artifacts=None,
                is_model_allowed=lambda *_a, **_kw: True,
                allowed_train_tasks=(),
                forbidden_tasks=(),
            )
            seen_f2p: list[list[int]] = []

            def _fake_single(
                *_a: Any,
                future_covariates: Any = None,
                future_to_past_col_map: Any = None,
                **_kw: Any,
            ):
                self.assertEqual(np.asarray(future_covariates).shape, (2, 2))
                seen_f2p.append([int(x) for x in future_to_past_col_map])
                return {"y_temp": [1.0, 2.0]}, False

            # Subset + reordered 2-column future: ["u_co2", "u_heat"] -> past indices MUST be [3, 2]!
            sub_fut = np.array([[10.0, 20.0], [11.0, 21.0]], dtype=np.float64)
            with mock.patch.object(broker, "forecast_tsfm", side_effect=_fake_single):
                for pos, fname in ((-1, "req_fit.npz"), (1, "req_mod.npz")):
                    np.savez(ipc_dir / fname, future_covariates=sub_fut)
                    res = broker.handle_judge_call(
                        "forecast_tsfm",
                        {
                            "model_id": "timesfm25",
                            "source": "raw_history",
                            "params": {"future_columns": ["u_co2", "u_heat"]},
                            "ipc_file": fname,
                        },
                        session_id="s_sub",
                        ipc_dir=ipc_dir,
                        stage="calibration_uq",
                        columns=columns,
                        fit_time=np.arange(6),
                        fit_values=fit_vals,
                        stage_time=np.arange(6, 9),
                        stage_values=stg_vals,
                        step="1h",
                        spec=spec,
                        position=pos,
                        context=ctx_allow,
                        stage_future=stg_fut,
                        future_columns=stage_fcols,
                        future_to_past_col_map=stage_f2p,
                    )
                    self.assertTrue(res["ok"], res)
            self.assertEqual(seen_f2p, [[3, 2], [3, 2]])

    def test_03_stage_dense_exact_tail_fp_len_and_tabular_trailing_nan_lookback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = artifacts_mod.ArtifactStore(root / "arts")
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=cache_mod.ModelCache(root / "cache"),
                artifacts=arts,
            )
            ipc_dir = root / "ipc"
            ipc_dir.mkdir()
            ctx_allow = SimpleNamespace(
                enabled=True,
                config=SimpleNamespace(model_device="cpu"),
                cache=None,
                artifacts=arts,
                is_model_allowed=lambda *_a, **_kw: True,
                allowed_train_tasks=(),
                forbidden_tasks=(),
            )
            # --- (3a) Sequence artifact with per_series_standardized=True: fp_len MUST equal max_tail (not req_lb!) ---
            w_seq = root / "w_seq.npz"
            np.savez(w_seq, w=np.array([1.0], dtype=np.float32))
            seq_mf = arts.save(
                name="seq_pstd",
                kind="sequence_forecaster",
                trainer="dlinear_revin",
                weights=w_seq,
                weights_filename="weights.npz",
                config={"lookback": 24, "per_series_standardized": True},
                feature_schema={
                    "sequence_feature_version": 1,
                    "lookback": 24,
                    "shared_targets": ["y"],
                },
                train_tasks=["t1"],
                max_stage="calibration_fit_prefix",
            )
            n_fit, n_stg = 600, 10
            fit_v = np.arange(n_fit, dtype=np.float64)[:, None]
            stg_v = np.arange(n_fit, n_fit + n_stg, dtype=np.float64)[:, None]
            seq_spec = {"targets": ["y"], "horizons": [1], "season_steps": 1}
            full_hist_pos5 = np.vstack([fit_v, stg_v[:6]])
            exp_max_tail = broker._artifact_stage_max_tail(seq_mf, seq_spec, n_fit + n_stg)
            self.assertGreater(exp_max_tail, 100)

            with mock.patch.object(
                broker,
                "warmup_artifact_stage",
                return_value={
                    "forecasts": np.zeros((n_stg, 1, 1), dtype=np.float64),
                    "targets": ["y"],
                    "horizons": [1],
                    "cache_hit": True,
                    "stage_key": "sk_pstd",
                    "device_used": "cpu",
                },
            ):
                hit, miss_r = broker._try_stage_batched_judge_artifact(
                    {"digest": seq_mf["digest"], "accept_stage_cache": True},
                    {"history_tail": full_hist_pos5[-exp_max_tail:]},
                    stage="calibration_uq",
                    columns=["y"],
                    fit_values=fit_v,
                    stage_values=stg_v,
                    spec=seq_spec,
                    position=5,
                    stage_future=None,
                    future_columns=(),
                    fit_segment_id=None,
                    stage_segment_id=None,
                    probe_positions=None,
                    ipc_path=ipc_dir,
                    context=ctx_allow,
                    timeout=30.0,
                    cancel=None,
                )
            self.assertIsNone(miss_r)
            self.assertIsNotNone(hit)
            assert hit is not None
            scache = hit["stage_dense_cache"]
            self.assertIsNotNone(scache)
            self.assertEqual(scache["fp_len"], exp_max_tail)

            # --- (3b) Tabular artifact with 5 trailing NaNs on target + segment_id ---
            w_tab = root / "w_tab.npz"
            np.savez(w_tab, w=np.array([1.0], dtype=np.float32))
            tab_mf = arts.save(
                name="tab_nan",
                kind="tabular_regressor",
                trainer="tabm",
                weights=w_tab,
                weights_filename="weights.npz",
                config={},
                feature_schema={
                    "tabular_feature_version": 2,
                    "feature_dim": 12,
                    "shared_targets": ["y"],
                    "exog_col_stats": {"x": [0.0, 1.0]},
                },
                train_tasks=["t1"],
                max_stage="calibration_fit_prefix",
            )
            tab_spec = {"targets": ["y"], "horizons": [1], "season_steps": 24}
            req_lb_tab = broker._artifact_stage_required_lookback(tab_mf, tab_spec)  # 25
            self.assertEqual(req_lb_tab, 25)
            n_f2, n_s2 = 80, 10
            fit_t = np.linspace(1.0, 80.0, n_f2)[:, None]
            stg_t = np.linspace(81.0, 90.0, n_s2)[:, None]
            # Put 5 trailing NaNs right up to pos=7 in the same segment!
            stg_t[3:8, 0] = np.nan
            fit_seg = np.ones(n_f2, dtype=np.int64)
            stg_seg = np.ones(n_s2, dtype=np.int64)
            hist_p7 = np.vstack([fit_t, stg_t[:8]])
            seg_p7 = np.concatenate([fit_seg, stg_seg[:8]])

            # Submitting only req_lb=25 rows MUST miss with history_shorter_than_lookback (needs 25 + 5 = 30)!
            hit_short, miss_short = broker._try_stage_batched_judge_artifact(
                {"digest": tab_mf["digest"], "accept_stage_cache": True},
                {"history_tail": hist_p7[-25:], "segment_id": seg_p7[-25:]},
                stage="calibration_uq",
                columns=["y"],
                fit_values=fit_t,
                stage_values=stg_t,
                spec=tab_spec,
                position=7,
                stage_future=None,
                future_columns=(),
                fit_segment_id=fit_seg,
                stage_segment_id=stg_seg,
                probe_positions=None,
                ipc_path=ipc_dir,
                context=ctx_allow,
                timeout=30.0,
                cancel=None,
            )
            self.assertIsNone(hit_short)
            self.assertEqual(miss_short, "history_shorter_than_lookback")

            # Submitting 35 rows (>= 30) MUST hit and set stage_dense_cache fp_len >= 30!
            with mock.patch.object(
                broker,
                "warmup_artifact_stage",
                return_value={
                    "forecasts": np.zeros((n_s2, 1, 1), dtype=np.float64),
                    "targets": ["y"],
                    "horizons": [1],
                    "cache_hit": True,
                    "stage_key": "sk_tab_nan",
                    "device_used": "cpu",
                },
            ):
                hit_ok, miss_ok = broker._try_stage_batched_judge_artifact(
                    {"digest": tab_mf["digest"], "accept_stage_cache": True},
                    {"history_tail": hist_p7[-35:], "segment_id": seg_p7[-35:]},
                    stage="calibration_uq",
                    columns=["y"],
                    fit_values=fit_t,
                    stage_values=stg_t,
                    spec=tab_spec,
                    position=7,
                    stage_future=None,
                    future_columns=(),
                    fit_segment_id=fit_seg,
                    stage_segment_id=stg_seg,
                    probe_positions=None,
                    ipc_path=ipc_dir,
                    context=ctx_allow,
                    timeout=30.0,
                    cancel=None,
                )
            self.assertIsNone(miss_ok)
            self.assertIsNotNone(hit_ok)
            assert hit_ok is not None
            self.assertGreaterEqual(hit_ok["stage_dense_cache"]["fp_len"], 30)

    def test_04_train_standalone_dedup_key_and_post_train_artifact_store_restart_fallback(self) -> None:
        bench = _make_dual_target_action_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = artifacts_mod.ArtifactStore(root / "arts")
            train_calls: list[str] = []

            class _PostTrainDerivedBroker:
                def train_standalone(self, **kwargs: Any) -> dict[str, Any]:
                    train_calls.append(str(kwargs["name"]))
                    w_path = root / f"w_{len(train_calls)}.npz"
                    np.savez(w_path, w=np.array([1.0], dtype=np.float32))
                    # Simulate broker.train_standalone injecting post-training derived keys into config & schema!
                    fschema_saved = dict(kwargs["feature_schema"])
                    cfg_saved = dict(kwargs["config"])
                    for dk in (
                        "target_onehot_names",
                        "target_onehot_indices",
                        "shared_targets",
                        "per_target_masked_indices",
                        "per_target_monotone_signs",
                        "action_policy",
                    ):
                        if dk in fschema_saved:
                            cfg_saved[dk] = fschema_saved[dk]
                    mf = art_store.save(
                        name=kwargs["name"],
                        kind=kwargs["kind"],
                        trainer=kwargs["trainer"],
                        weights=w_path,
                        weights_filename="weights.npz",
                        config=cfg_saved,
                        train_tasks=kwargs["train_tasks"],
                        max_stage=kwargs["max_stage"],
                        feature_schema=fschema_saved,
                        metrics={"device_used": "cpu"},
                    )
                    return {"artifact_digest": mf["digest"], "manifest": mf}

            ctx = model_config_mod.ModelToolsContext.from_config(
                model_config_mod.ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("tabm",),
                    model_max_trains_per_gen=6,
                ),
                run_id="evo:dedup_restart",
                generation=1,
                artifacts=art_store,
                broker=_PostTrainDerivedBroker(),
            )
            tools = _make_evolver_tools(root / "w", benches=[bench], model_context=ctx)

            # (4a) V30 preserves omitted channel_independent as None (synced with sequence_features auto_multi),
            #      distinct from explicit True, while stripping post-training derived keys cleanly!
            fs_none = evolver_mod._canonical_standalone_feature_schema(None, control_blind=False)
            fs_expl = evolver_mod._canonical_standalone_feature_schema(
                {"channel_independent": True}, control_blind=False
            )
            self.assertIsNone(fs_none["channel_independent"])
            self.assertIs(fs_expl["channel_independent"], True)
            # Post-training derived keys stripped cleanly
            fs_post = evolver_mod._canonical_standalone_feature_schema(
                {
                    "channel_independent": True,
                    "role_semantic_exog": True,
                    "shared_targets": ["y_temp", "y_co2"],
                    "shared_exog": ["w_env"],
                },
                control_blind=False,
            )
            self.assertEqual(fs_expl, fs_post)

            with mock.patch.object(
                tools, "_evaluate_probe_template", return_value={"status": "ok", "mean": 0.14}
            ):
                # Call 1: omitted feature_schema & omitted action_policy (spec infers neutral masks!)
                r1 = tools.train_standalone_model("branch_a", "tabular_regressor", "tabm", config={"epochs": 3})
                # Call 2: explicit {"channel_independent": True} in-memory -> exact dedup hit!
                r2 = tools.train_standalone_model(
                    "branch_b",
                    "tabular_regressor",
                    "tabm",
                    feature_schema={"channel_independent": True},
                    config={"n_epochs": 3},
                )
                # (4b) Clear in-memory cache (simulating process restart!) -> MUST STILL hit ArtifactStore fallback!
                with evolver_mod._STANDALONE_TRAIN_DEDUP_LOCK:
                    evolver_mod._STANDALONE_TRAIN_CACHE.clear()
                r3 = tools.train_standalone_model(
                    "branch_c_after_restart",
                    "tabular_regressor",
                    "tabm",
                    feature_schema={"channel_independent": True},
                    config={"epochs": 3},
                )
            self.assertEqual(r1["artifact_digest"], r2["artifact_digest"])
            self.assertEqual(r1["artifact_digest"], r3["artifact_digest"])
            self.assertEqual(train_calls, ["branch_a"])

    def test_05_playbook_engineering_ops_tag_o1_and_jit_regex(self) -> None:
        self.assertTrue(playbook_mod.is_engineering_ops_tag("o1_rolling_mean"))
        self.assertTrue(playbook_mod.is_engineering_ops_tag("o1_future_tail_slice"))
        self.assertTrue(playbook_mod.is_engineering_ops_tag("jit_compiled_kernel"))
        self.assertTrue(playbook_mod.is_engineering_ops_tag("numba_jit"))
        self.assertTrue(playbook_mod.is_engineering_ops_tag("vectorized_feature_cache"))
        self.assertFalse(playbook_mod.is_engineering_ops_tag("proto1_model"))
        self.assertFalse(playbook_mod.is_engineering_ops_tag("mojito_blend"))
        self.assertFalse(playbook_mod.is_engineering_ops_tag("nonlinear_model_family"))


if __name__ == "__main__":
    unittest.main()
