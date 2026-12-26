"""Regression tests for V16 live evolution audit fixes, optimizations, and safe deduplication.

Covers:
1. Built-in GPU trainer ``device_used`` propagation across worker -> broker (miss & cache hit) -> evolver.
2. Sequence trainer exogenous covariates (DLinearNet / PatchTSTNet), multi-series aligned futures
   (``future_0``, ``future_1``, ...), and unpooled multi-slot action channels in ``_role_future_series`` /
   ``_render_artifact_probe_template``.
3. Per-history ``episodic_wells`` detection so episodic panels never crush continuous-domain lookback
   from 24 to 4, plus inference-time episodic boundary slicing.
4. Episode ``_follow_up`` early-exit / diminishing-returns guard at ``n >= 1`` and ``skills/`` reference
   in runner prompt + seed instructions.
5. Counterfactual probe quantization resilience (aggregate compliance + no opposite-sign horizon for
   directional probes while keeping strict per-horizon invariance), ``step_1`` path & Mode B guidance,
   ``check_candidate`` probe-gate warning, and inner-loop ``walk_forward`` probe non-regression guard.
6. Key refactored Tier-2 utilities (``projected_ridge`` max_iter parity, ``drain_stream_bounded``,
   ``reuse_base_predictions``, ``build_probe_scenario``).
"""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.domains._control_utils import projected_ridge
from ecogym.episodes import runner as runner_mod
from ecogym.episodes.judge import Limits
from ecogym.episodes.models import worker_main as wm
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.episodes.models.broker import ModelBroker, drain_stream_bounded
from ecogym.episodes.models.cache import ModelCache
from ecogym.episodes.tools import (
    WALK_FORWARD_PROBE_DROP_CAP,
    WALK_FORWARD_PROBE_WARN_DROP,
    apply_probe_non_regression_guard,
    build_probe_scenario,
    reuse_base_predictions,
    walk_forward_selection,
)
from ecogym.episodes.workspace import task_brief
from ecogym.evaluation.harness import Bench, Evaluation
from ecogym.evaluation.probes import run_counterfactual_probe
from ecogym.evolution.evolver import (
    MAX_ACTION_FUTURE_SLOTS,
    EvolverTools,
    _role_future_series,
)
from ecogym.protocol.views import Origins
from ecogym.solvers.base import SolverContext
from ecogym.task.spec import Cell, GateSpec, ProtocolSpec, Target, TaskSpec
from ecogym.task.suite import SuiteGates

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def _make_dummy_eval(
    score_val: float,
    *,
    stage_name: str = "model_selection",
    cell_scores: dict[str, float] | None = None,
    raw_predicted: np.ndarray | None = None,
    time_arr: np.ndarray | None = None,
    stage: Any | None = None,
) -> Evaluation:
    if time_arr is None:
        time_arr = np.arange(36, dtype=np.int64)
    cells = (Cell("y", 1), Cell("y", 6))
    if stage is None:
        blocks = np.repeat(np.arange(12, dtype=np.int64), max(1, time_arr.size // 12))[: time_arr.size]
        stage = SimpleNamespace(
            name=stage_name,
            time=time_arr,
            size=int(time_arr.size),
            cells=cells,
            blocks=blocks,
            task_id="t1",
        )
    scores = cell_scores or {"y@1": score_val, "y@6": score_val}
    pred = np.ones((len(cells), stage.size), dtype=np.float64) * score_val
    return SimpleNamespace(
        stage=stage,
        predicted=pred,
        raw_predicted=raw_predicted if raw_predicted is not None else pred,
        score=lambda mask=None: float(score_val),
        cell_scores=lambda: dict(scores),
        horizon_scores=lambda: {1: float(score_val), 6: float(score_val)},
        cell_coverage=lambda: {k: 1.0 for k in scores},
        per_cell={k: SimpleNamespace(skill=v, coverage=1.0, finite=stage.size) for k, v in scores.items()},
    )  # type: ignore[return-value]


class TestDeviceUsedPropagation(unittest.TestCase):
    """A.1: Built-in trainers must never be mislabeled as cpu when trained on GPU."""

    def test_save_standalone_artifact_records_device_used_in_payload_and_metrics(self) -> None:
        rng = np.random.default_rng(7)
        t_len = 80
        hist = np.column_stack([np.sin(np.linspace(0, 8, t_len)) + 0.05 * rng.normal(size=t_len)])
        with tempfile.TemporaryDirectory() as tmp:
            out_seq = Path(tmp) / "seq"
            out_seq.mkdir()
            res_seq = wm._save_standalone_artifact(
                "builtin_ridge_mlp",
                "sequence_nn",
                {"history": hist},
                out_seq,
                config={"lookback": 8},
                seed=0,
                device="cpu",
                spec={"targets": ["y"], "horizons": [1, 3]},
            )
            self.assertEqual(res_seq["device_used"], "cpu")
            self.assertEqual(res_seq["metrics"]["device_used"], "cpu")

            out_tab = Path(tmp) / "tab"
            out_tab.mkdir()
            x_tr = rng.normal(size=(60, 4))
            y_tr = x_tr[:, 0] * 0.5 + 0.1 * rng.normal(size=60)
            res_tab = wm._save_standalone_artifact(
                "builtin_ridge_mlp",
                "tabular",
                {"X_train": x_tr, "y_train": y_tr},
                out_tab,
                config={},
                seed=0,
                device="cpu",
                spec=None,
            )
            self.assertEqual(res_tab["device_used"], "cpu")
            self.assertEqual(res_tab["metrics"]["device_used"], "cpu")

    def test_broker_train_standalone_propagates_cuda_on_miss_cache_hit_and_backend_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = ModelCache(root / "cache")
            store = ArtifactStore(root / "artifacts")
            broker = ModelBroker(
                cache=cache,
                artifacts=store,
                python_executable=Path(sys.executable),
                device="auto",
            )
            x_tr = np.ones((20, 3), dtype=np.float64)
            y_tr = np.ones((20,), dtype=np.float64)

            def _fake_worker_cuda(op, payload, in_arrays, **kwargs):
                out_dir = Path(payload["output_dir"])
                wpath = out_dir / "weights.safetensors"
                wm._save_safetensors(wpath, {"w": np.ones((2,), dtype=np.float32)})
                return (
                    {
                        "weights_path": str(wpath),
                        "weights_filename": "weights.safetensors",
                        "config": {"lookback": 12},
                        "metrics": {"train_mse": 0.12, "device_used": "cuda"},
                        "backend": "dlinear_revin:cuda",
                        "device_used": "cuda",
                    },
                    {},
                )

            with patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker_cuda) as mock_call:
                m1 = broker.train_standalone(
                    trainer="dlinear_revin",
                    kind="sequence_nn",
                    train_data={"X_train": x_tr, "y_train": y_tr},
                    name="dlin_gpu",
                    train_tasks=["t1"],
                    device="cuda",
                )
                self.assertEqual(m1["device_used"], "cuda")
                self.assertEqual(m1["metrics"]["device_used"], "cuda")
                self.assertEqual(mock_call.call_count, 1)

                # Cache hit must preserve device_used="cuda" without invoking worker again.
                m2 = broker.train_standalone(
                    trainer="dlinear_revin",
                    kind="sequence_nn",
                    train_data={"X_train": x_tr, "y_train": y_tr},
                    name="dlin_gpu_hit",
                    train_tasks=["t1"],
                    device="cuda",
                )
                self.assertEqual(m2["device_used"], "cuda")
                self.assertEqual(m2["metrics"]["device_used"], "cuda")
                self.assertEqual(mock_call.call_count, 1)

            # Fallback parsing backend="patchtst_revin:cuda" when worker omits explicit device_used,
            # plus canonicalization of "cuda:0" inside worker metrics -> "cuda".
            def _fake_worker_backend_only(op, payload, in_arrays, **kwargs):
                out_dir = Path(payload["output_dir"])
                wpath = out_dir / "weights.safetensors"
                wm._save_safetensors(wpath, {"w": np.ones((2,), dtype=np.float32)})
                return (
                    {
                        "weights_path": str(wpath),
                        "weights_filename": "weights.safetensors",
                        "config": {},
                        "metrics": {"train_mse": 0.09, "device_used": "cuda:0"},
                        "backend": "patchtst_revin:cuda",
                    },
                    {},
                )

            with patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker_backend_only):
                m3 = broker.train_standalone(
                    trainer="patchtst_revin",
                    kind="sequence_nn",
                    train_data={"X_train": x_tr * 2.0, "y_train": y_tr},
                    name="patch_gpu_backend_fallback",
                    train_tasks=["t1"],
                    device="auto",
                )
                self.assertEqual(m3["device_used"], "cuda")
                self.assertEqual(m3["metrics"]["device_used"], "cuda")

    def test_evolver_device_resolution_prefers_backend_suffix_over_auto(self) -> None:
        from ecogym.evolution.evolver import _normalize_device_used

        # Mirrors evolver.py resolution when model_device="auto" or backend has no colon (e.g. "numpy").
        self.assertEqual(_normalize_device_used("auto"), "")
        self.assertEqual(_normalize_device_used("cuda:0"), "cuda")
        self.assertEqual(_normalize_device_used("mps:0"), "mps")
        manifest = {"metrics": {}, "backend": "dlinear_revin:cuda"}
        backend_str = str(manifest.get("backend") or "")
        backend_dev = backend_str.split(":")[-1] if ":" in backend_str else ""
        resolved = _normalize_device_used(
            manifest.get("device_used")
            or (manifest.get("metrics") or {}).get("device_used")
            or backend_dev
            or "auto"
        ) or "cpu"
        self.assertEqual(resolved, "cuda")

        # Backend without ':' must NOT resolve to backend name; falls back to "cpu".
        manifest_nocolon = {"metrics": {}, "backend": "numpy_seq_ridge_mlp"}
        b2 = str(manifest_nocolon.get("backend") or "")
        b2_dev = b2.split(":")[-1] if ":" in b2 else ""
        resolved2 = _normalize_device_used(b2_dev or "auto") or "cpu"
        self.assertEqual(resolved2, "cpu")


class TestSequenceCovariatesMultiFutureAndActionSlots(unittest.TestCase):
    """A.2: Sequence trainers keep covariates, aligned multi-series futures, and unpooled controls."""

    def test_dlinear_and_patchtst_source_retain_exog_projection_not_del_ex_h(self) -> None:
        src = Path(wm.__file__).read_text(encoding="utf-8")
        self.assertNotIn("del ex_h", src)
        self.assertIn("self.exog_proj", src)
        self.assertIn("self.exog_scale", src)

    @unittest.skipUnless(_HAS_TORCH, "PyTorch is not installed in host venv")
    def test_dlinear_and_patchtst_use_exog_covariates_and_load_legacy_checkpoints(self) -> None:
        import torch  # type: ignore[import-not-found]

        torch.manual_seed(0)
        for arch in ("dlinear_revin", "patchtst_revin"):
            net = wm._build_torch_sequence_net(arch, seq_len=16, n_targets=1, n_exog=3, n_horizons=2, cfg={})
            self.assertTrue(hasattr(net, "exog_proj"))
            y_h = torch.randn(4, 16, 1)
            ex_a = torch.zeros(4, 16, 3)
            ex_b = torch.ones(4, 16, 3) * 3.0

            # With non-zero exog_scale + exog_proj parameters, output must respond to ex_h (both Linear & Sequential).
            with torch.no_grad():
                net.exog_scale.fill_(0.5)
                for p in net.exog_proj.parameters():
                    p.fill_(0.25)
                out_a = net(y_h, ex_a)
                out_b = net(y_h, ex_b)
            self.assertFalse(torch.allclose(out_a, out_b, atol=1e-6), f"{arch} ignored ex_h")

            # Backward-compatible loading for legacy checkpoint saved without exog_proj/exog_scale.
            legacy_tensors = {
                f"state.{k}": v.detach().cpu().numpy()
                for k, v in net.state_dict().items()
                if not k.startswith("exog_proj.") and k != "exog_scale"
            }
            fresh = wm._build_torch_sequence_net(arch, seq_len=16, n_targets=1, n_exog=3, n_horizons=2, cfg={})
            wm._load_torch_state_dict(fresh, legacy_tensors)
            self.assertEqual(float(fresh.exog_scale.item()), 0.0)
            for p in fresh.exog_proj.parameters():
                self.assertTrue(torch.all(p == 0.0))
            with torch.no_grad():
                self.assertTrue(torch.allclose(fresh(y_h, ex_a), fresh(y_h, ex_b), atol=1e-6))

            # Wrapped future-conditioned legacy checkpoint also loads cleanly (base.exog_proj.* / base.exog_scale).
            wrapped = wm._wrap_torch_future_net(net, n_targets=1, n_fut=2, cfg={})
            legacy_wrapped = {
                f"state.{k}": v.detach().cpu().numpy()
                for k, v in wrapped.state_dict().items()
                if not k.startswith("base.exog_proj.") and k != "base.exog_scale"
            }
            fresh_wrapped = wm._wrap_torch_future_net(
                wm._build_torch_sequence_net(arch, seq_len=16, n_targets=1, n_exog=3, n_horizons=2, cfg={}),
                n_targets=1,
                n_fut=2,
                cfg={},
            )
            wm._load_torch_state_dict(fresh_wrapped, legacy_wrapped)
            self.assertEqual(float(fresh_wrapped.base.exog_scale.item()), 0.0)

            # 0-exog checkpoint has no exog_proj attribute (exact parity).
            net0 = wm._build_torch_sequence_net(arch, seq_len=16, n_targets=1, n_exog=0, n_horizons=2, cfg={})
            self.assertFalse(hasattr(net0, "exog_proj"))

        # End-to-end save + load + predict round-trip with multi-series futures & mixed continuous+episodic pool.
        rng = np.random.default_rng(19)
        t_cont = np.cumsum(0.05 * rng.normal(size=90))
        ex_cont = rng.normal(size=(90, 2))
        f_cont = rng.normal(size=(90, 2))
        t_cont[1:] += 1.5 * ex_cont[:-1, 0] + 2.0 * f_cont[:-1, 0]
        h_cont = np.column_stack([t_cont, ex_cont])
        ep_blocks, ep_fblocks = [], []
        for w in range(5):
            ep_blocks.append(np.column_stack([np.linspace(10.0 * w, 10.0 * w + 1.0, 10), rng.normal(size=(10, 2))]))
            ep_fblocks.append(rng.normal(size=(10, 2)))
            if w < 4:
                ep_blocks.append(np.full((3, 3), np.nan))
                ep_fblocks.append(np.full((3, 2), np.nan))
        h_ep = np.vstack(ep_blocks)
        f_ep = np.vstack(ep_fblocks)
        with tempfile.TemporaryDirectory() as tmp:
            res = wm._save_standalone_artifact(
                "dlinear_revin",
                "sequence_nn",
                {"history_0": h_cont, "history_1": h_ep, "future_0": f_cont, "future_1": f_ep},
                Path(tmp),
                device="cpu",
                config={"epochs": 3, "batch_size": 16},
                seed=0,
                spec={"targets": ["y"], "horizons": [1, 2], "known_future_columns": ["u0", "u1"]},
            )
            self.assertEqual(res["device_used"], "cpu")
            self.assertEqual(res["config"]["lookback"], 24)
            self.assertEqual(res["config"]["n_exog"], 2)
            self.assertEqual(res["config"]["n_fut"], 2)
            self.assertEqual(res["config"]["future_columns"], ["u0", "u1"])
            self.assertNotIn("episodic_wells", res["config"])
            manifest = {
                "digest": "b" * 64,
                "trainer": "dlinear_revin",
                "kind": "sequence_nn",
                "weights_file": res["weights_filename"],
                "config": res["config"],
            }
            p_lo, _ = wm._predict_from_artifact(
                Path(res["weights_path"]),
                manifest,
                {"history_tail": h_cont[-30:], "future": np.zeros((2, 2))},
                device="cpu",
                spec={"targets": ["y"], "horizons": [1, 2], "known_future_columns": ["u0", "u1"]},
            )
            p_hi, _ = wm._predict_from_artifact(
                Path(res["weights_path"]),
                manifest,
                {"history_tail": h_cont[-30:], "future": np.ones((2, 2)) * 5.0},
                device="cpu",
                spec={"targets": ["y"], "horizons": [1, 2], "known_future_columns": ["u0", "u1"]},
            )
            self.assertTrue(np.all(np.isfinite(p_lo["forecasts"])))
            self.assertFalse(np.allclose(p_lo["forecasts"], p_hi["forecasts"], atol=1e-6))

    def test_multi_series_aligned_futures_propagate_through_dataset_builtin_and_broker(self) -> None:
        rng = np.random.default_rng(11)
        h0 = np.column_stack([np.cumsum(0.05 * rng.normal(size=70))])
        h1 = np.column_stack([np.cumsum(0.05 * rng.normal(size=65))])
        # Target strongly coupled to future_0 / future_1 column 0
        f0 = rng.normal(size=(70, 2))
        f1 = rng.normal(size=(65, 2))
        h0[1:, 0] += 2.0 * f0[:-1, 0]
        h1[1:, 0] += 2.0 * f1[:-1, 0]

        # 1) Pure-NumPy torch sequence dataset builder keeps multi-series futures (n_fut=2).
        ds = wm._prepare_torch_sequence_dataset(
            h0,
            n_targets=1,
            horizons=[1, 2],
            config={"lookback": 8},
            extra_histories=[h1],
            future=f0,
            extra_futures=[f1],
            future_columns=["u0", "u1"],
        )
        self.assertEqual(ds["n_fut"], 2)
        self.assertEqual(ds["fw"].shape[1:], (2, 2))
        self.assertEqual(ds["future_columns"], ["u0", "u1"])

        # Mismatched future column widths safely fall back to n_fut == 0 without crashing.
        ds_bad = wm._prepare_torch_sequence_dataset(
            h0,
            n_targets=1,
            horizons=[1, 2],
            config={"lookback": 8},
            extra_histories=[h1],
            future=f0,
            extra_futures=[f1[:, :1]],
            future_columns=["u0", "u1"],
        )
        self.assertEqual(ds_bad["n_fut"], 0)

        # 2) BuiltinSequenceModel + _save_standalone_artifact via future_0/future_1 responds to future!
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            res = wm._save_standalone_artifact(
                "builtin_ridge_mlp",
                "sequence_nn",
                {"history_0": h0, "history_1": h1, "future_0": f0, "future_1": f1},
                out_dir,
                config={"lookback": 8},
                seed=0,
                device="cpu",
                spec={"targets": ["y"], "horizons": [1, 2], "known_future_columns": ["u0", "u1"]},
            )
            self.assertEqual(res["config"]["future_columns"], ["u0", "u1"])
            tensors, _ = wm._load_safetensors(Path(res["weights_path"]))
            mdl = wm.BuiltinSequenceModel.from_tensors(tensors, ["y"], ["u0", "u1"])
            self.assertEqual(mdl.n_fut, 2)
            p_low = mdl.predict(h0[-12:], future=np.array([[-3.0, 0.0], [-3.0, 0.0]]))
            p_high = mdl.predict(h0[-12:], future=np.array([[3.0, 0.0], [3.0, 0.0]]))
            self.assertFalse(np.allclose(p_low, p_high, atol=1e-4))

        # 3) Broker packs `futures` and `tasks` into `future_0`, `future_1` for worker.
        captured_arrays: list[dict[str, np.ndarray]] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "artifacts"),
                python_executable=Path(sys.executable),
            )

            def _capture_worker(op, payload, in_arrays, **kwargs):
                captured_arrays.append(dict(in_arrays))
                out_dir = Path(payload["output_dir"])
                wpath = out_dir / "weights.safetensors"
                wm._save_safetensors(wpath, {"w": np.ones((2,), dtype=np.float32)})
                return (
                    {
                        "weights_path": str(wpath),
                        "weights_filename": "weights.safetensors",
                        "config": {"n_fut": 2},
                        "metrics": {"device_used": "cpu"},
                        "backend": "dlinear_revin:cpu",
                        "device_used": "cpu",
                    },
                    {},
                )

            with patch.object(broker, "_worker_call_with_arrays", side_effect=_capture_worker):
                broker.train_standalone(
                    trainer="dlinear_revin",
                    kind="sequence_nn",
                    train_data={
                        "histories": [h0, h1],
                        "futures": [f0, f1],
                        "spec": {"targets": ["y"], "horizons": [1, 2]},
                    },
                    name="multi_fut_list",
                    train_tasks=["t0", "t1"],
                )
                broker.train_standalone(
                    trainer="dlinear_revin",
                    kind="sequence_nn",
                    train_data={
                        "tasks": {
                            "a": {"values": h0, "fit_future": f0, "spec": {"targets": ["y"], "horizons": [1, 2]}},
                            "b": {"values": h1, "future": f1, "spec": {"targets": ["y"], "horizons": [1, 2]}},
                        }
                    },
                    name="multi_fut_tasks",
                    train_tasks=["a", "b"],
                    seed=1,
                )
        self.assertEqual(len(captured_arrays), 2)
        for arr_dict in captured_arrays:
            self.assertIn("future_0", arr_dict)
            self.assertIn("future_1", arr_dict)

    def test_role_future_series_and_template_preserve_opposite_sign_controls(self) -> None:
        t_len = 20
        vals = np.zeros((t_len, 3), dtype=np.float64)
        # Future tensor: (T, H=2, C=2): control 0 = +2.0, control 1 = -2.0 (equal & opposite!)
        fit_future = np.zeros((t_len, 2, 2), dtype=np.float64)
        fit_future[:, :, 0] = 2.0
        fit_future[:, :, 1] = -2.0
        fut_buckets = {
            "action": [(0, 1, 0.0, 1.0), (1, 2, 0.0, 1.0)],
            "environment": [],
            "state": [],
            "other": [],
        }
        # Default action_slots=None infers 2 distinct slots -> (2 + 3) * 3 = 15 columns, ZERO cancellation!
        mat = _role_future_series(vals, fit_future, fut_buckets)
        self.assertEqual(mat.shape, (t_len, (2 + 3) * 3))
        self.assertTrue(np.allclose(mat[:, 0:3], 2.0))
        self.assertTrue(np.allclose(mat[:, 3:6], -2.0))

        # Single action control stays 12 columns wide (backward compatible).
        fut_single = {"action": [(0, 1, 0.0, 1.0)], "environment": [], "state": [], "other": []}
        mat_single = _role_future_series(vals, fit_future[:, :, :1], fut_single)
        self.assertEqual(mat_single.shape, (t_len, 12))

        # Cap at MAX_ACTION_FUTURE_SLOTS when > 6 action controls exist AND preserve overflow controls in final slot!
        n_many = MAX_ACTION_FUTURE_SLOTS + 4
        many_act = [(i, None, 0.0, 1.0) for i in range(n_many)]
        many_fut = np.zeros((t_len, 2, n_many), dtype=np.float64)
        many_fut[:, :, 0] = 2.0
        many_fut[:, :, MAX_ACTION_FUTURE_SLOTS + 2] = -5.0  # overflow control beyond index 5
        mat_cap = _role_future_series(
            vals,
            many_fut,
            {"action": many_act, "environment": [], "state": [], "other": []},
        )
        self.assertEqual(mat_cap.shape, (t_len, (MAX_ACTION_FUTURE_SLOTS + 3) * 3))
        # Slot 0 stays dedicated to control 0 (+2.0); final action slot pools overflow (-5.0 / 5 = -1.0).
        self.assertTrue(np.allclose(mat_cap[:, 0:3], 2.0))
        overflow_base = (MAX_ACTION_FUTURE_SLOTS - 1) * 3
        self.assertTrue(np.allclose(mat_cap[:, overflow_base : overflow_base + 3], -1.0))

        # Rendered sequence probe template matches width & preserves opposite-sign controls at forecast time.
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "tpl"
            EvolverTools._render_artifact_probe_template(
                tdir,
                "a" * 64,
                "sequence_nn",
                "seq_multi_act",
                is_sequence=True,
                channel_independent=True,
                feature_schema={
                    "role_semantic_exog": True,
                    "role_semantic_future": True,
                    "action_future_slots": 2,
                },
            )
            pred_src = (tdir / "predictor.py").read_text(encoding="utf-8")
            ast.parse(pred_src)
            captured_tail: list[np.ndarray] = []

            fake_mod = SimpleNamespace(
                predict_artifact=lambda digest, arrays, spec=None: (
                    captured_tail.append(np.asarray(arrays["history_tail"], dtype=np.float64))
                    or {"y": [1.0, 1.0]}
                )
            )
            ns: dict[str, object] = {}
            with patch.dict(sys.modules, {"ecogym_models": fake_mod}):
                exec(compile(pred_src, str(tdir / "predictor.py"), "exec"), ns)
                spec = {
                    "targets": ["y"],
                    "horizons": [1, 2],
                    "columns": [
                        {"name": "y", "role": "target"},
                        {"name": "u_heat", "role": "action"},
                        {"name": "u_vent", "role": "action"},
                    ],
                    "known_future_columns": ["u_heat", "u_vent"],
                    "known_future_specs": [
                        {"name": "u_heat", "role": "action"},
                        {"name": "u_vent", "role": "action"},
                    ],
                    "future_pairings": {"u_heat": "u_heat", "u_vent": "u_vent"},
                }
                class _Col:
                    def __init__(self, arr: np.ndarray) -> None:
                        self._arr = np.asarray(arr, dtype=np.float64)
                        self.iloc = self._arr

                    def to_numpy(self, dtype=np.float64, copy: bool = False) -> np.ndarray:
                        return np.array(self._arr, dtype=dtype, copy=copy)

                class _MiniFrame:
                    def __init__(self, data: dict[str, np.ndarray], index: list[int]) -> None:
                        self._data = {k: _Col(v) for k, v in data.items()}
                        self.columns = list(data.keys())
                        self.index = list(index)

                    def __len__(self) -> int:
                        return len(self.index)

                    def __getitem__(self, key: str) -> _Col:
                        return self._data[key]

                hist_df = _MiniFrame(
                    {
                        "y": np.linspace(1.0, 2.0, 10),
                        "u_heat": np.linspace(-1.0, 1.0, 10),
                        "u_vent": np.linspace(1.0, -1.0, 10),
                    },
                    index=list(range(10)),
                )
                pred_cls = ns["Predictor"]
                p = pred_cls(spec)  # type: ignore[operator]
                p.fit(hist_df, future={"u_heat": np.zeros((10, 2)), "u_vent": np.zeros((10, 2))})
                step_fut = _MiniFrame({"u_heat": np.array([3.0, 3.0]), "u_vent": np.array([-3.0, -3.0])}, [0, 1])
                p.forecast(hist_df, future=step_fut)

            self.assertEqual(len(captured_tail), 1)
            # 1 target + 4 role_exog + (2 action + 3 other roles)*3 future = 20 columns!
            self.assertEqual(captured_tail[0].shape, (10, 20))
            last_row_fut = captured_tail[0][-1, 5:]
            # Slot 0 (u_heat increased from 1.0 -> 3.0) positive; Slot 1 (u_vent decreased -1.0 -> -3.0) negative!
            self.assertGreater(float(last_row_fut[0]), 1.0)
            self.assertLess(float(last_row_fut[3]), -1.0)

        # Overflow (> action_future_slots) in rendered template pools extra controls into the final action slot.
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "tpl_ovf"
            EvolverTools._render_artifact_probe_template(
                tdir,
                "c" * 64,
                "sequence_nn",
                "seq_ovf_act",
                is_sequence=True,
                channel_independent=True,
                feature_schema={
                    "role_semantic_exog": True,
                    "role_semantic_future": True,
                    "action_future_slots": 2,
                },
            )
            pred_src = (tdir / "predictor.py").read_text(encoding="utf-8")
            ast.parse(pred_src)
            ovf_tail: list[np.ndarray] = []
            fake_mod = SimpleNamespace(
                predict_artifact=lambda digest, arrays, spec=None: (
                    ovf_tail.append(np.asarray(arrays["history_tail"], dtype=np.float64)) or {"y": [1.0, 1.0]}
                )
            )
            ns2: dict[str, object] = {}
            with patch.dict(sys.modules, {"ecogym_models": fake_mod}):
                exec(compile(pred_src, str(tdir / "predictor.py"), "exec"), ns2)
                spec3 = {
                    "targets": ["y"],
                    "horizons": [1, 2],
                    "columns": [
                        {"name": "y", "role": "target"},
                        {"name": "u0", "role": "action"},
                        {"name": "u1", "role": "action"},
                        {"name": "u2", "role": "action"},
                    ],
                    "known_future_columns": ["u0", "u1", "u2"],
                    "known_future_specs": [
                        {"name": "u0", "role": "action"},
                        {"name": "u1", "role": "action"},
                        {"name": "u2", "role": "action"},
                    ],
                    "future_pairings": {"u0": "u0", "u1": "u1", "u2": "u2"},
                }
                hist_df3 = _MiniFrame(
                    {
                        "y": np.linspace(1.0, 2.0, 10),
                        "u0": np.linspace(-1.0, 1.0, 10),
                        "u1": np.linspace(-1.0, 1.0, 10),
                        "u2": np.linspace(-1.0, 1.0, 10),
                    },
                    index=list(range(10)),
                )
                p3 = ns2["Predictor"](spec3)  # type: ignore[operator]
                p3.fit(
                    hist_df3,
                    future={"u0": np.zeros((10, 2)), "u1": np.zeros((10, 2)), "u2": np.zeros((10, 2))},
                )
                # Perturb ONLY overflow control u2 (+5.0) while u0, u1 stay at current value (1.0): slot 1 must respond!
                step_fut3 = _MiniFrame(
                    {"u0": np.array([1.0, 1.0]), "u1": np.array([1.0, 1.0]), "u2": np.array([5.0, 5.0])},
                    [0, 1],
                )
                p3.forecast(hist_df3, future=step_fut3)
            self.assertEqual(len(ovf_tail), 1)
            self.assertEqual(ovf_tail[0].shape, (10, 20))
            ovf_fut = ovf_tail[0][-1, 5:]
            self.assertAlmostEqual(float(ovf_fut[0]), 0.0, places=5)
            self.assertGreater(float(ovf_fut[3]), 1.0)


class TestPerHistoryEpisodicWellsDetection(unittest.TestCase):
    """A.3: Episodic wells must be detected per history so continuous lookback=24 is preserved."""

    @staticmethod
    def _make_episodic_panel(n_wells: int = 8, well_len: int = 12, gap_len: int = 3) -> np.ndarray:
        chunks = []
        for w in range(n_wells):
            # Each well has a distinct baseline offset so cross-well leakage is immediately detectable.
            base = float((w + 1) * 100.0)
            seg = np.column_stack(
                [base + np.arange(well_len, dtype=np.float64), np.full(well_len, w, dtype=np.float64)]
            )
            chunks.append(seg)
            if w < n_wells - 1:
                chunks.append(np.full((gap_len, 2), np.nan, dtype=np.float64))
        return np.vstack(chunks)

    def test_mixed_continuous_and_episodic_pool_preserves_lookback_24_and_prevents_leakage(self) -> None:
        cont = np.column_stack([np.sin(np.linspace(0, 20, 200)), np.cos(np.linspace(0, 20, 200))])
        cont_seg = np.zeros(200, dtype=np.int64)
        episodic = self._make_episodic_panel(n_wells=8, well_len=12, gap_len=3)
        ep_seg = np.full(episodic.shape[0], -1, dtype=np.int64)
        pos = 0
        for w in range(8):
            ep_seg[pos : pos + 12] = w
            pos += 12 + (3 if w < 7 else 0)

        # Verify explicit segment_id run extraction
        runs_cont = wm._extract_segment_runs(cont, n_targets=1, segment_id=cont_seg)
        runs_ep = wm._extract_segment_runs(episodic, n_targets=1, segment_id=ep_seg)
        self.assertEqual(runs_cont, [(0, 199)])
        self.assertEqual(len(runs_ep), 8)
        self.assertTrue(all(e - s + 1 == 12 for s, e in runs_ep))

        # Mixed pool: continuous series preserves lookback=24 while episodic series uses explicit segment_id!
        ds_mixed = wm._prepare_torch_sequence_dataset(
            cont,
            n_targets=1,
            horizons=[1, 3],
            config={},  # default lookback=24
            extra_histories=[episodic],
            segment_id=cont_seg,
            extra_segment_ids=[ep_seg],
        )
        self.assertEqual(ds_mixed["eff_lb"], 24)

        # Every episodic window extracted from `episodic` must stay within ONE well's 100-unit band (zero leakage).
        ep_start, ep_end = ds_mixed["hist_slices"][1]
        ep_yw = ds_mixed["yw"][ep_start:ep_end, :, 0]
        self.assertGreater(ep_yw.shape[0], 10)
        self.assertLess(float(np.max(ep_yw.max(axis=1) - ep_yw.min(axis=1))), 20.0)

        # Pure episodic pool with 12-step segments and max_h=3 auto-clamps lookback to <= 9 (well_len - max_h)
        # with zero cross-well leakage.
        ds_pure_ep = wm._prepare_torch_sequence_dataset(
            episodic,
            n_targets=1,
            horizons=[1, 3],
            config={},
            segment_id=ep_seg,
        )
        self.assertLessEqual(ds_pure_ep["eff_lb"], 9)
        self.assertGreater(ds_pure_ep["yw"].shape[0], 0)
        pure_yw = ds_pure_ep["yw"][:, :, 0]
        self.assertLess(float(np.max(pure_yw.max(axis=1) - pure_yw.min(axis=1))), 20.0)

    def test_inference_slicing_preserves_continuous_dropouts_but_cuts_episodic_barriers(self) -> None:
        # Continuous 120-row history with explicit single segment_id=0 and a brief 2-step sensor dropout at 105..106.
        cont_tail = np.arange(120, dtype=np.float64)[:, None]
        cont_tail[105:107, 0] = np.nan
        sliced_cont = wm._slice_segment_history_tail(
            cont_tail, n_targets=1, segment_id=np.zeros(120, dtype=np.int64)
        )
        # Must NOT cut at row 107 (preserves full 120 rows so last 24 rows are intact).
        self.assertEqual(sliced_cont.shape[0], 120)

        # Continuous 200-row history with an old 3-step outage (40..42) and a recent 2-step dropout (185..186).
        cont_outage = np.arange(200, dtype=np.float64)[:, None]
        cont_outage[40:43, 0] = np.nan
        cont_outage[185:187, 0] = np.nan
        sliced_outage = wm._slice_segment_history_tail(
            cont_outage, n_targets=1, segment_id=np.zeros(200, dtype=np.int64)
        )
        self.assertEqual(sliced_outage.shape[0], 200)

        # Short 24-row continuous tail with a single 2-step sensor dropout in the middle must NOT be sliced either.
        short_cont = np.arange(24, dtype=np.float64)[:, None]
        short_cont[11:13, 0] = np.nan
        sliced_short = wm._slice_segment_history_tail(
            short_cont, n_targets=1, segment_id=np.zeros(24, dtype=np.int64)
        )
        self.assertEqual(sliced_short.shape[0], 24)

        # Episodic history tail ending in a 5-step well after a 3-step NaN barrier (explicit segment_id).
        ep_tail = self._make_episodic_panel(n_wells=3, well_len=12, gap_len=3)[:, :1]
        ep_seg = np.full(ep_tail.shape[0], -1, dtype=np.int64)
        pos = 0
        for w in range(3):
            ep_seg[pos : pos + 12] = w
            pos += 12 + (3 if w < 2 else 0)
        ep_tail = ep_tail[:-7]  # leave only 5 steps of well #3 at the tail
        ep_seg = ep_seg[:-7]
        sliced_ep = wm._slice_segment_history_tail(ep_tail, n_targets=1, segment_id=ep_seg)
        # Must slice strictly to the 5 rows of well #3 (all >= 300.0, zero leakage from well #2 at ~200.0).
        self.assertEqual(sliced_ep.shape[0], 5)
        self.assertGreaterEqual(float(np.nanmin(sliced_ep)), 300.0)


class TestFollowUpEarlyExitAndSkillsReference(unittest.TestCase):
    """A.4: Diminishing-returns early exit at n >= 1 and mounted skills/ references."""

    def _make_tools_stub(
        self,
        *,
        final_score: float | None,
        unique_scores: list[float],
        start_score: float | None = None,
    ) -> SimpleNamespace:
        sub = {"submission": "s1", "local": {"score": final_score}} if final_score is not None else None
        start = {"healthy": True, "local": {"score": start_score}} if start_score is not None else None
        return SimpleNamespace(
            start=start,
            evaluations=len(unique_scores),
            fresh_evaluations=len(unique_scores),
            submissions=[sub] if sub is not None else [],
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

    def test_follow_up_stops_at_n1_on_diminishing_returns_or_strong_start(self) -> None:
        # 1) Last 2 unique evals gained < 0.005 -> stops immediately at n == 1!
        tools_flat = self._make_tools_stub(final_score=0.102, unique_scores=[0.100, 0.102], start_score=0.05)
        ask_flat = runner_mod._follow_up(tools_flat, deadline=1e12, minutes=30.0)  # type: ignore[arg-type]
        self.assertIsNone(ask_flat(1, "done"))

        # 4 evals where last 2 failed to beat prior best by >= 0.005 -> stops at n == 1.
        tools_plateau = self._make_tools_stub(
            final_score=0.253, unique_scores=[0.10, 0.25, 0.251, 0.253], start_score=0.05
        )
        ask_plateau = runner_mod._follow_up(tools_plateau, deadline=1e12, minutes=30.0)  # type: ignore[arg-type]
        self.assertIsNone(ask_plateau(1, "done"))

        # 2) Strong starting template (>= 0.15) beaten without recent gains -> stops at n == 1.
        tools_strong = self._make_tools_stub(final_score=0.22, unique_scores=[0.22], start_score=0.18)
        ask_strong = runner_mod._follow_up(tools_strong, deadline=1e12, minutes=30.0)  # type: ignore[arg-type]
        self.assertIsNone(ask_strong(1, "done"))

        # 3) Active recent gain >= 0.005 -> continues at n == 1!
        tools_gain = self._make_tools_stub(final_score=0.18, unique_scores=[0.10, 0.18], start_score=0.05)
        ask_gain = runner_mod._follow_up(tools_gain, deadline=1e12, minutes=30.0)  # type: ignore[arg-type]
        self.assertIsNotNone(ask_gain(1, "done"))

        # 4) No final submission yet -> continues even with flat evals!
        tools_nosub = self._make_tools_stub(final_score=None, unique_scores=[0.10, 0.101], start_score=0.20)
        ask_nosub = runner_mod._follow_up(tools_nosub, deadline=1e12, minutes=30.0)  # type: ignore[arg-type]
        self.assertIsNotNone(ask_nosub(1, "done"))

        # 5) Walk-forward scale parity: start_uq=0.30, start_wf=0.20, cand_wf=0.26 (wf_delta=+0.06 >= 0) -> stops!
        tools_wf_beat = self._make_tools_stub(final_score=0.36, unique_scores=[0.26], start_score=0.30)
        tools_wf_beat.submissions[0]["local_selection"] = {
            "walk_forward_score": 0.26,
            "walk_forward_delta": 0.06,
        }
        ask_wf_beat = runner_mod._follow_up(tools_wf_beat, deadline=1e12, minutes=30.0)  # type: ignore[arg-type]
        self.assertIsNone(ask_wf_beat(1, "done"))

        # Walk-forward regression: start_uq=0.16, start_wf=0.23, cand_wf=0.18 (wf_delta=-0.05) -> keeps going!
        tools_wf_loss = self._make_tools_stub(final_score=0.18, unique_scores=[0.18], start_score=0.16)
        tools_wf_loss.submissions[0]["local_selection"] = {
            "walk_forward_score": 0.18,
            "walk_forward_delta": -0.05,
        }
        ask_wf_loss = runner_mod._follow_up(tools_wf_loss, deadline=1e12, minutes=30.0)  # type: ignore[arg-type]
        self.assertIsNotNone(ask_wf_loss(1, "done"))

    def test_runner_prompt_and_seed_instructions_reference_mounted_skills(self) -> None:
        self.assertIn("skills/", runner_mod.PROMPT)
        self.assertIn("skill", runner_mod.PROMPT)
        seed_md = (
            Path(__file__).resolve().parents[2] / "src/ecogym/harness/seed/instructions.md"
        ).read_text(encoding="utf-8")
        self.assertIn("skills/", seed_md)
        self.assertIn("skill", seed_md)


class TestProbeQuantizationStep1GuidanceAndGateAlignment(unittest.TestCase):
    """A.5: Probe quantization resilience, step_1/Mode-B docs, and inner/outer gate alignment."""

    @staticmethod
    def _make_probe_env(horizons: tuple[int, ...] = (1, 2, 3)) -> tuple[TaskSpec, Frame, Origins, SolverContext]:
        n = 480
        time = np.arange(n, dtype=np.int64)
        vals = {
            "y": np.linspace(10.0, 20.0, n, dtype=np.float64),
            "u": np.sin(np.linspace(0.0, 12.0, n)).astype(np.float64),
        }
        specs = {
            "y": ColumnSpec(name="y", role="target", unit="unit", label="Target Y"),
            "u": ColumnSpec(name="u", role="action", unit="unit", label="Control U"),
        }
        frame = Frame.build("probe_test_ds@1", "1h", [("ep0", time, vals)], specs)
        task = TaskSpec(
            id="probe_test_task@1",
            title="Synthetic Probe Test",
            dataset="probe_test_ds@1",
            episodes=("ep0",),
            targets=(Target("y", 1.0),),
            horizons=horizons,
            history_steps=24,
            history_scope="episode",
            exogenous_roles=("action",),
            fill_age={"y": 2, "u": 2},
            min_coverage=0.1,
            block_steps=12,
            season_steps=24,
            periods=(24,),
            baselines=("persistence",),
            tie_tolerance=1e-4,
            protocol=ProtocolSpec(
                train_fraction=0.5,
                feedback_fraction=0.5,
                development_fraction=0.25,
                feedback_gap=1,
                embargo=4,
                min_fit_origins=20,
                min_fit_blocks=2,
                min_uq_rows=10,
                min_uq_blocks=2,
            ),
            gates=GateSpec(),
            known_future_roles=("action",),
            future_pairings={"u": "u"},
        )
        mask_all = np.ones(n, dtype=bool)
        origins = Origins(
            frame,
            np.arange(40, 48, dtype=np.int64),  # n=8 origins (mirrors small-sample probe quantization)
            stage="model_selection",
            history=mask_all,
            labels=mask_all,
            future_region=mask_all,
            known_future_roles=("action",),
            target_names=("y",),
        )
        ctx = SolverContext(task=task, baselines=None)  # type: ignore[arg-type]
        return task, frame, origins, ctx

    def test_directional_probe_allows_single_small_horizon_quantization_but_rejects_opposite_or_dead(self) -> None:
        _, _, origins, ctx = self._make_probe_env(horizons=(1, 2, 3))
        probe = {
            "name": "positive_control_response",
            "column": "u",
            "delta": 1.0,
            "target": "y",
            "expected_sign": 1,
            "horizons": (1, 2, 3),
            "min_compliance": 0.80,
            "perturb_history": False,
        }

        class _FnPredictor:
            def __init__(self, fn):
                self._fn = fn

            def predict(self, orig: Origins, c: SolverContext) -> dict[str, np.ndarray]:
                return self._fn(orig, c)

        # Case 1: h=1 has 6/8 (75% < 80%), h=2 has 8/8 (100%), h=3 has 8/8 (100%) -> aggregate 22/24 = 91.7% >= 80%,
        # every horizon has positive median & mean -> MUST PASS!
        def _pred_quantized(orig: Origins, _ctx: SolverContext) -> dict[str, np.ndarray]:
            u1 = orig.future_known("u", 1)
            eff_h1 = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]) * u1
            return {"y@1": eff_h1, "y@2": 1.0 * u1, "y@3": 1.0 * u1}

        rep_pass = run_counterfactual_probe(_FnPredictor(_pred_quantized), origins, ctx, [probe], sample_size=None)
        self.assertEqual(rep_pass["summary"]["passed"], 1)
        self.assertEqual(rep_pass["probes"][0]["status"], "passed")

        # Case 2: h=1 has opposite sign (0/8 positive, -1.0 delta) even though h=2,3 are 8/8 -> MUST FAIL!
        def _pred_opposite(orig: Origins, _ctx: SolverContext) -> dict[str, np.ndarray]:
            u1 = orig.future_known("u", 1)
            return {"y@1": -1.0 * u1, "y@2": 1.0 * u1, "y@3": 1.0 * u1}

        rep_opp = run_counterfactual_probe(_FnPredictor(_pred_opposite), origins, ctx, [probe], sample_size=None)
        self.assertEqual(rep_opp["summary"]["passed"], 0)
        self.assertIn("1", rep_opp["probes"][0]["reason"])

        # Case 3: h=1 is completely dead (0/8 response) even with h=2,3 at 8/8 -> MUST FAIL!
        def _pred_dead_h1(orig: Origins, _ctx: SolverContext) -> dict[str, np.ndarray]:
            u1 = orig.future_known("u", 1)
            return {"y@1": np.zeros_like(u1), "y@2": 1.0 * u1, "y@3": 1.0 * u1}

        rep_dead = run_counterfactual_probe(_FnPredictor(_pred_dead_h1), origins, ctx, [probe], sample_size=None)
        self.assertEqual(rep_dead["summary"]["passed"], 0)
        self.assertIn("1", rep_dead["probes"][0]["reason"])

        # Case 4: h=1 is 50/50 split (4 positive, 4 negative -> mean=0, median=0, compliance=0.50) while h=2,3 are 8/8
        # (aggregate 20/24 = 83.3% >= 80%) -> MUST FAIL (half of h=1 moved in opposite direction)!
        def _pred_split_h1(orig: Origins, _ctx: SolverContext) -> dict[str, np.ndarray]:
            u1 = orig.future_known("u", 1)
            split = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]) * u1
            return {"y@1": split, "y@2": 1.0 * u1, "y@3": 1.0 * u1}

        rep_split = run_counterfactual_probe(_FnPredictor(_pred_split_h1), origins, ctx, [probe], sample_size=None)
        self.assertEqual(rep_split["summary"]["passed"], 0)
        self.assertIn("1", rep_split["probes"][0]["reason"])

    def test_invariance_probe_preserves_strict_per_horizon_all_check(self) -> None:
        _, _, origins, ctx = self._make_probe_env(horizons=(1, 2, 3))
        inv_probe = {
            "name": "neutral_control_invariance",
            "column": "u",
            "delta": 1.0,
            "target": "y",
            "expected_sign": 0,
            "horizons": (1, 2, 3),
            "min_compliance": 0.80,
            "max_abs_delta": 0.05,
            "perturb_history": False,
        }

        class _FnPredictor:
            def __init__(self, fn):
                self._fn = fn

            def predict(self, orig: Origins, c: SolverContext) -> dict[str, np.ndarray]:
                return self._fn(orig, c)

        # h=1 fails invariance (6/8 = 75% < 80%), while h=2,3 are 8/8 -> aggregate 22/24 = 91.7%,
        # but expected_sign == 0 MUST keep strict per-horizon all() -> MUST FAIL!
        def _pred_inv_leak_h1(orig: Origins, _ctx: SolverContext) -> dict[str, np.ndarray]:
            u1 = orig.future_known("u", 1)
            leak = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 10.0]) * u1
            return {"y@1": leak, "y@2": np.zeros_like(u1), "y@3": np.zeros_like(u1)}

        rep_inv = run_counterfactual_probe(_FnPredictor(_pred_inv_leak_h1), origins, ctx, [inv_probe], sample_size=None)
        self.assertEqual(rep_inv["summary"]["passed"], 0)
        self.assertEqual(rep_inv["probes"][0]["status"], "failed")

    def test_task_brief_and_evolver_docs_contain_step1_and_mode_b_guidance(self) -> None:
        task, frame, _, _ = self._make_probe_env(horizons=(1, 2, 3))
        bench = Bench(task, frame, optimization=("ep0",))
        with patch("ecogym.episodes.workspace.reference_scores", return_value={"persistence": 0.0}):
            brief_txt = task_brief(
                bench,
                {"scored_days": 10},
                minutes=10.0,
                tokens=100_000,
                deadline=1e12,
                limits=Limits(),
            )
        self.assertIn("step_1", brief_txt)
        self.assertIn("1..h", brief_txt)

        evolver_md = (Path(__file__).resolve().parents[2] / "src/ecogym/evolution/evolver.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("1..h", evolver_md)
        self.assertIn("残差", evolver_md)
        self.assertIn("fit_custom_model", evolver_md)

        evolver_py = (Path(__file__).resolve().parents[2] / "src/ecogym/evolution/evolver.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("blend_uq_gain", evolver_py)
        self.assertIn("screen_templates", evolver_py)

    def test_walk_forward_probe_non_regression_guard_and_check_candidate_warning(self) -> None:
        start = _make_dummy_eval(0.25, stage_name="calibration_uq")
        cand = _make_dummy_eval(0.30, stage_name="calibration_uq", stage=start.stage)
        start_pre = _make_dummy_eval(0.24, stage_name="calibration_pre")
        cand_pre = _make_dummy_eval(0.28, stage_name="calibration_pre", stage=start_pre.stage)

        # 1) Sharp probe drop (> 0.15) with require_probes=True blocks submission!
        wf_blocked = walk_forward_selection(
            cand,
            start,
            candidate_pre=cand_pre,
            start_pre=start_pre,
            pre_available=True,
            candidate_probes={"pass_rate": 0.65, "passed": 13, "total": 20},
            start_probes={"pass_rate": 0.85, "passed": 17, "total": 20},
            require_probes=True,
        )
        self.assertFalse(wf_blocked["passed"])
        self.assertEqual(wf_blocked["reason"], "probe_regression_above_cap")
        self.assertGreater(-wf_blocked["probe_delta"], WALK_FORWARD_PROBE_DROP_CAP)
        self.assertIn("probe_warning", wf_blocked)

        # 2) Moderate probe drop (> 0.05, <= 0.15) warns without blocking in calibrated mode.
        wf_warn = walk_forward_selection(
            cand,
            start,
            candidate_pre=cand_pre,
            start_pre=start_pre,
            pre_available=True,
            candidate_probes={"pass_rate": 0.78, "passed": 15, "total": 20},
            start_probes={"pass_rate": 0.85, "passed": 17, "total": 20},
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertTrue(wf_warn["passed"])
        self.assertGreater(-wf_warn["probe_delta"], WALK_FORWARD_PROBE_WARN_DROP)
        self.assertIn("probe_warning", wf_warn)

        # 3) Sharp drop with require_probes=False warns without blocking.
        guarded, warn_msg = apply_probe_non_regression_guard(
            {"passed": True, "reason": "passed"},
            {"pass_rate": 0.50, "passed": 5, "total": 10},
            {"pass_rate": 0.80, "passed": 8, "total": 10},
            require_probes=False,
        )
        self.assertTrue(guarded["passed"])
        self.assertIsNotNone(warn_msg)

        # 4) Runtime test of check_candidate emitting < min_probe_pass_rate warning when 0.50 <= cand_r < 0.70.
        from dataclasses import replace as _dc_replace

        from ecogym.episodes.judge import Run, report_of
        from ecogym.episodes.tools import WALK_FORWARD_SELECTION
        from ecogym.harness import Harness, behavior_digest, store
        from ecogym.solvers.base import Genome

        gate = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        base_task, frame, _, _ = self._make_probe_env(horizons=(1, 2))
        probe_task = _dc_replace(
            base_task,
            probes=(
                {
                    "name": "p1",
                    "column": "u",
                    "delta": 1.0,
                    "target": "y",
                    "expected_sign": 1,
                    "horizons": (1, 2),
                },
            ),
        )
        bench = Bench(probe_task, frame, optimization=("ep0",))

        def _fake_judge(b, program, stage, rt, *args, **kwargs):
            stg = b.stage(stage)
            src_txt = (Path(program) / "predictor.py").read_text(encoding="utf-8")
            scale = 0.35 if "def feat" in src_txt else 0.25
            pred = stg.baseline + scale * (stg.observed - stg.baseline)
            ev = Evaluation(Genome(f"g{scale}"), stg, pred, np.zeros(len(stg.cells), dtype=int))
            return report_of(b, ev, Run(np.empty(0), "ok", [], 0.01, 0.02, "")), ev

        from ecogym.evaluation.suite import summarize_probes

        fake_probe_summary = summarize_probes({
            "probes": [
                *[{"name": f"ok_{i}", "status": "passed", "passed": True} for i in range(6)],
                *[{"name": f"bad_{i}", "status": "failed", "passed": False} for i in range(4)],
            ],
            "summary": {
                "passed": 6,
                "failed": 4,
                "skipped": 0,
                "total": 10,
                "all_passed": False,
                "failed_probes": ["bad_0", "bad_1", "bad_2", "bad_3"],
            },
        })

        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"ECOGYM_HOME": str(Path(tmp) / "home")}):
            root = Path(tmp)
            inc_dir = root / "inc"
            (inc_dir / "template").mkdir(parents=True)
            (inc_dir / "harness.toml").write_text('name = "inc"\nsummary = "incumbent summary"\n', encoding="utf-8")
            (inc_dir / "instructions.md").write_text("# Inc\n", encoding="utf-8")
            (inc_dir / "template" / "predictor.py").write_text(
                "class Predictor:\n    def __init__(self, spec): self.spec = spec\n", encoding="utf-8"
            )
            inc = store(Harness.load(inc_dir))
            ws = root / "sess"
            (ws / "work" / "candidates" / "a" / "template").mkdir(parents=True)
            (ws / "work" / "proposals").mkdir(parents=True)
            (ws / "work" / "candidates" / "a" / "harness.toml").write_text(
                'name = "cand_a"\nsummary = "improved future control path features"\n', encoding="utf-8"
            )
            (ws / "work" / "candidates" / "a" / "instructions.md").write_text("# Inc\n", encoding="utf-8")
            (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                "def feat(x): return x + 1\nclass Predictor:\n    def __init__(self, spec): self.spec = spec\n",
                encoding="utf-8",
            )
            ev_tools = EvolverTools(
                root=ws,
                incumbent=inc,
                names=("a",),
                tag="rev",
                smoke=bench,
                runtime=object(),  # type: ignore[arg-type]
                limits=Limits(),
                forbidden=(),
                deadline=1e12,
                usage=dict,
                event=lambda *_: None,
                generation=1,
                known={behavior_digest(inc): "在任版本"},
                local_selection=WALK_FORWARD_SELECTION,
                suite_gates=gate,
            )
            with (
                patch("ecogym.evolution.evolver.judge_program", side_effect=_fake_judge),
                patch(
                    "ecogym.evolution.evolver.run_program_counterfactual_probes",
                    return_value=dict(fake_probe_summary),
                ),
            ):
                chk = ev_tools.check_candidate("a")
            self.assertTrue(chk["ok"], f"unexpected problems: {chk.get('problems')}")
            self.assertTrue(
                any("min_probe_pass_rate=70.0%" in w and "60.0%" in w for w in chk["warnings"]),
                f"expected min_probe_pass_rate warning in {chk['warnings']}",
            )

        # 5) Verify EpisodeConfig defaults require_probes=False and supports True propagation.
        cfg_default = runner_mod.EpisodeConfig(task="t1", model="m", minutes=5.0, tokens=1000)
        self.assertFalse(cfg_default.require_probes)
        cfg_req = runner_mod.EpisodeConfig(task="t1", model="m", minutes=5.0, tokens=1000, require_probes=True)
        self.assertTrue(cfg_req.require_probes)


class TestRefactoredTier2Utilities(unittest.TestCase):
    """Sanity & edge-case checks for consolidated Tier-2 helpers."""

    def test_projected_ridge_respects_bounds_and_max_iter(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.normal(size=(80, 3))
        y = 1.5 * x[:, 0] - 2.0 * x[:, 1] + 0.3 * x[:, 2] + 0.05 * rng.normal(size=80)
        lower = np.array([0.0, -np.inf, 0.0], dtype=np.float64)
        upper = np.array([np.inf, 0.0, 0.2], dtype=np.float64)
        _, w200 = projected_ridge(x, y, alpha=1.0, lower=lower, upper=upper, max_iter=200)
        _, w250 = projected_ridge(x, y, alpha=1.0, lower=lower, upper=upper, max_iter=250)
        self.assertGreaterEqual(w200[0], 0.0)
        self.assertLessEqual(w200[1], 0.0)
        self.assertGreaterEqual(w200[2], 0.0)
        self.assertLessEqual(w200[2], 0.2 + 1e-12)
        self.assertTrue(np.allclose(w200, w250, atol=1e-4))

    def test_drain_stream_bounded_caps_bytes_without_truncating_eof(self) -> None:
        buf = io.BytesIO(b"A" * 500 + b"B" * 500)
        sink: list[bytes] = []
        drain_stream_bounded(buf, sink, limit_bytes=120)
        self.assertEqual(len(b"".join(sink)), 120)
        self.assertTrue(buf.closed)

    def test_reuse_base_predictions_and_build_probe_scenario(self) -> None:
        times = np.array([10, 20, 30, 40, 50], dtype=np.int64)
        ev = _make_dummy_eval(0.5, stage_name="model_selection", time_arr=times)
        safe_orig = SimpleNamespace(
            size=2,
            time=np.array([20, 40], dtype=np.int64),
            _future_override=None,
            future_known=lambda col, h: np.array([float(h), float(h) + 10.0]),
        )
        reused = reuse_base_predictions(safe_orig, ev, "model_selection")
        self.assertIsNotNone(reused)
        assert reused is not None
        self.assertEqual(reused["y@1"].shape, (2,))

        # Perturbed origins must NOT reuse base predictions.
        pert_orig = SimpleNamespace(
            size=2,
            time=np.array([20, 40], dtype=np.int64),
            _future_override={"u": np.ones((2, 2))},
            future_known=lambda col, h: np.array([float(h), float(h) + 10.0]),
        )
        self.assertIsNone(reuse_base_predictions(pert_orig, ev, "model_selection"))

        base_stream = SimpleNamespace(
            time=times,
            future_columns=("u",),
            stage_future=np.zeros((5, 2, 1), dtype=np.float64),
        )
        scen = build_probe_scenario(pert_orig, base_stream, stage="model_selection", max_h=2)
        self.assertTrue(np.array_equal(scen.ask, np.array([1, 3])))
        assert scen.stage_future is not None
        self.assertEqual(float(scen.stage_future[1, 0, 0]), 1.0)
        self.assertEqual(float(scen.stage_future[3, 1, 0]), 12.0)

    def test_evolver_check_candidate_warning_message_format(self) -> None:
        # Ensure JSON serialization of probe warning payload stays clean & ASCII/UTF-8 safe.
        payload, warn_msg = apply_probe_non_regression_guard(
            {"passed": True, "reason": "passed"},
            {"pass_rate": 0.60, "passed": 6, "total": 10},
            {"pass_rate": 0.90, "passed": 9, "total": 10},
            require_probes=True,
        )
        encoded = json.dumps({"selection": payload, "warning": warn_msg}, ensure_ascii=False)
        self.assertIn("probe_regression_above_cap", encoded)

    def test_bubblewrap_confine_custom_trainer_delegates_cleanly_without_artifact_dir(self) -> None:
        from ecogym.episodes import sandbox as sb

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_dir = root / "work"
            work_dir.mkdir()
            art_dir = root / "art"
            art_dir.mkdir()
            prof_custom = root / "custom.bwrap"
            prof_infer = root / "infer.bwrap"
            fake_rt = SimpleNamespace(python_roots=[root], model_python_roots=[])
            backend = sb.BubblewrapBackend()
            with (
                patch.object(sb.BubblewrapBackend, "available", return_value=True),
                patch.object(sb, "_safe_acquired_models_dir", return_value=None),
                patch.object(sb, "nvidia_devices_accessible", return_value=True),
                patch.object(sb, "_nvidia_device_nodes", return_value=[Path("/dev/nvidia0")]),
            ):
                cmd_custom = backend.confine_custom_trainer(
                    work_dir, fake_rt, prof_custom, ["python3", "train.py"], allow_gpu=True  # type: ignore[arg-type]
                )
                cmd_infer = backend.confine_model_inference(
                    work_dir, art_dir, fake_rt, prof_infer, ["python3", "train.py"], allow_gpu=True  # type: ignore[arg-type]
                )
            self.assertIn("--unshare-net", cmd_custom)
            self.assertIn("/dev/nvidia0", cmd_custom)
            self.assertNotIn(str(art_dir.resolve()), cmd_custom)
            self.assertIn(str(art_dir.resolve()), cmd_infer)

    def test_episode_tools_start_local_probes_does_not_cache_low_budget_skip(self) -> None:
        import threading

        from ecogym.episodes.tools import EpisodeTools

        et = object.__new__(EpisodeTools)
        et._lock = threading.Lock()
        et._local_probe_cache = {}
        et.start = {"healthy": True, "digest": "s" * 64, "program": "/tmp/p", "local": {"status": "ok"}}
        et._run_local_probes = lambda *a, **kw: {"status": "skipped_low_budget", "evaluated": 0, "pass_rate": None}
        out = et._start_local_probes()
        self.assertEqual(out["status"], "skipped_low_budget")
        self.assertNotIn("probes", et.start)
        self.assertNotIn("s" * 64, et._local_probe_cache)


if __name__ == "__main__":
    unittest.main()
