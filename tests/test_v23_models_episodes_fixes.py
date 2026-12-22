"""V23 regression tests for Mode B model-runtime and episode-runtime fixes (#245, #246, #247).

Covers:
1. (#246 B1) `client_shim._to_future_array_with_cols` 3D `dict[col, ndarray(N, max_h)]` stacking
   and `worker_main._fit_sequence_estimator` actionable `ValueError` on mismatched `future`.
2. (#246 B2) `workspace.py` `train_standalone_model(trainer_or_script=...)` alignment,
   `artifacts.validate_model_tools_manifest` actionable schema hints for bare strings / `"trainer_id"`,
   and `artifacts` trainer-specific family tag preservation alongside / instead of `"standalone_artifact"`.
3. (#246 B3) `gateway._ToolLoopBreaker` `workdir`/`cwd` signature inclusion and Rule 0 skip when
   the agent's new reply changes its next tool call away from the failing action.
4. (#245 P2 #4 & #5) `tools.submit()` clearing `self.kept_start` on `replaces=True`,
   `runner.py` gating `kept_start` on `scored.get("start")`, and `instruction_warnings` flagging
   hardcoded CN/EN numeric submission-gain thresholds stricter than adaptive `walk_forward/1`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes import gateway as gateway_mod
from ecogym.episodes import runner as runner_mod
from ecogym.episodes import tools as tools_mod
from ecogym.episodes import workspace as workspace_mod
from ecogym.episodes.agent import Session
from ecogym.episodes.gateway import Gateway, _ToolLoopBreaker
from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import client_shim as client_shim_mod
from ecogym.episodes.models import worker_main as worker_main_mod
from ecogym.episodes.models.artifacts import (
    MAX_STAGE_STANDALONE,
    MODEL_TOOLS_MANIFEST_SCHEMA,
    ArtifactStore,
    extract_model_tools_families,
    resolve_artifact_family,
    scan_harness_model_tools,
    validate_model_tools_manifest,
)
from ecogym.episodes.models.broker import ModelBroker
from ecogym.episodes.models.cache import ModelCache
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import (
    SINGLE_WINDOW_SELECTION,
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    instruction_warnings,
)
from ecogym.harness import seed
from ecogym.kernel.ledger import Ledger
from tests.ecogym.helpers import synthetic_bench


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


_PY310_TORCH_EXE = Path(
    os.environ.get("ECOGYM_TEST_TORCH_PYTHON")
    or (Path.home() / "anaconda" / "envs" / "py310" / "bin" / "python")
)
_MODELS_DIR = Path(worker_main_mod.__file__).resolve().parent


class _MiniFrame:
    """Zero-dependency DataFrame duck-type exercising client_shim's table path."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._cols = list(data.keys())
        self._data = {k: np.asarray(v, dtype=np.float64) for k, v in data.items()}
        self.columns = list(self._cols)

    def __len__(self) -> int:
        if not self._cols:
            return 0
        return int(self._data[self._cols[0]].shape[0])

    def __getitem__(self, cols: list[str]) -> _MiniFrame:
        return _MiniFrame({c: self._data[c] for c in cols})

    def tail(self, n: int) -> _MiniFrame:
        return _MiniFrame({c: self._data[c][-n:] for c in self._cols})

    def to_numpy(self, dtype: Any = np.float64, copy: bool = False) -> np.ndarray:
        if not self._cols:
            return np.zeros((0, 0), dtype=dtype)
        mat = np.column_stack([self._data[c] for c in self._cols])
        return np.asarray(mat, dtype=dtype).copy() if copy else np.asarray(mat, dtype=dtype)


def _load_shim_module() -> types.ModuleType:
    mod = types.ModuleType("ecogym_models_v23_test")
    exec(compile(client_shim_mod.generate_client_shim_source(), "ecogym_models.py", "exec"), mod.__dict__)
    return mod


def _bash_reply(cmd: str, *, workdir: str | None = None, cwd: str | None = None, call_id: str = "c1") -> dict[str, Any]:
    args: dict[str, Any] = {"command": cmd}
    if workdir is not None:
        args["workdir"] = workdir
    if cwd is not None:
        args["cwd"] = cwd
    return {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps(args)},
                }
            ],
        },
        "finish_reason": "tool_calls",
    }


def _bash_error_request(
    cmd: str,
    err_text: str,
    *,
    workdir: str | None = None,
    cwd: str | None = None,
    call_id: str = "c1",
) -> dict[str, Any]:
    args: dict[str, Any] = {"command": cmd}
    if workdir is not None:
        args["workdir"] = workdir
    if cwd is not None:
        args["cwd"] = cwd
    return {
        "messages": [
            {"role": "user", "content": "run experiment"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "bash", "arguments": json.dumps(args)},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "content": err_text},
        ]
    }


class TestV23B1SequenceFutureCovariates(unittest.TestCase):
    """#246 B1: 3D `dict[col, ndarray(N, max_h)]` preservation and strict shape validation."""

    def test_to_future_array_with_cols_stacks_2d_mapping_into_3d(self) -> None:
        shim = _load_shim_module()
        n_rows, max_h = 25, 6
        u1 = np.arange(n_rows * max_h, dtype=np.float64).reshape(n_rows, max_h)
        u2 = -2.0 * u1 + 5.0
        fit_future = {
            "heat_sp": u1,
            "vent_sp": u2,
            "meta_label": np.array([["ignored"] * max_h] * n_rows),
            "segment_id": np.zeros((n_rows, max_h), dtype=np.int64),
        }

        arr, cols = shim._to_future_array_with_cols(fit_future)
        self.assertEqual(arr.shape, (n_rows, max_h, 2))
        self.assertEqual(cols, ["heat_sp", "vent_sp"])
        np.testing.assert_allclose(arr[:, :, 0], u1)
        np.testing.assert_allclose(arr[:, :, 1], u2)

        # Requested column ordering is preserved cleanly.
        arr_rev, cols_rev = shim._to_future_array_with_cols(fit_future, requested_columns=["vent_sp", "heat_sp"])
        self.assertEqual(arr_rev.shape, (n_rows, max_h, 2))
        self.assertEqual(cols_rev, ["vent_sp", "heat_sp"])
        np.testing.assert_allclose(arr_rev[:, :, 0], u2)
        np.testing.assert_allclose(arr_rev[:, :, 1], u1)

        # 1D per-origin forecast future dict still yields 2D (H, C_fut).
        pred_fut_dict = {"heat_sp": [1.0, 2.0, 3.0], "vent_sp": [4.0, 5.0, 6.0]}
        arr_1d, cols_1d = shim._to_future_array_with_cols(pred_fut_dict)
        self.assertEqual(arr_1d.shape, (3, 2))
        self.assertEqual(cols_1d, ["heat_sp", "vent_sp"])

        # Mismatched 2D shapes or mixed ranks raise a clear ValueError.
        with self.assertRaisesRegex(ValueError, "identical"):
            shim._to_future_array_with_cols({"a": np.zeros((10, 3)), "b": np.zeros((10, 4))})
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            shim._to_future_array_with_cols({"a": np.zeros((10, 3)), "b": np.zeros((10,))})

    def test_fit_sequence_and_predict_sequence_end_to_end_with_3d_fit_future_dict(self) -> None:
        """Real shim + broker fit_sequence/predict_sequence with Predictor.fit's dict[col, (N, max_h)]."""
        rng = np.random.default_rng(7)
        t_len = 90
        horizons = [1, 3]
        max_h = 3

        # Build causal synthetic process strongly driven by known future controls u_heat, u_cool.
        u_heat = rng.uniform(-2.0, 2.0, size=t_len + max_h)
        u_cool = rng.uniform(-2.0, 2.0, size=t_len + max_h)
        y = np.zeros(t_len + max_h, dtype=np.float64)
        y[0] = 18.0
        for t in range(1, t_len + max_h):
            y[t] = 0.4 * y[t - 1] + 10.0 + 4.0 * u_heat[t] - 1.5 * u_cool[t]

        hist_df = _MiniFrame({
            "air_temp": y[:t_len],
            "heat_sp": u_heat[:t_len],
            "cool_sp": u_cool[:t_len],
        })
        # Exact Predictor.fit future dict format: {col: ndarray(N, max_h)} with NaN past boundary.
        fut_heat = np.full((t_len, max_h), np.nan, dtype=np.float64)
        fut_cool = np.full((t_len, max_h), np.nan, dtype=np.float64)
        for i in range(t_len):
            for step_idx in range(max_h):
                tgt_i = i + step_idx + 1
                if tgt_i < t_len:
                    fut_heat[i, step_idx] = u_heat[tgt_i]
                    fut_cool[i, step_idx] = u_cool[tgt_i]
        fit_future_dict = {"heat_sp": fut_heat, "cool_sp": fut_cool}
        spec = {
            "targets": ["air_temp"],
            "horizons": horizons,
            "known_future_columns": ["heat_sp", "cool_sp"],
        }

        # Direct worker_main check proving n_fut == 2 (NOT silently 0!).
        stacked_3d = np.stack([fut_heat, fut_cool], axis=-1)
        direct_entry = worker_main_mod._fit_sequence_estimator(
            "builtin_ridge_mlp",
            hist_df.to_numpy(dtype=np.float64),
            spec,
            device="cpu",
            config={"lookback": 6},
            seed=0,
            future=stacked_3d,
            future_columns=["heat_sp", "cool_sp"],
        )
        self.assertEqual(direct_entry["model"].n_fut, 2)
        self.assertEqual(direct_entry["model"].future_columns, ["heat_sp", "cool_sp"])

        # Full end-to-end client_shim -> Judge RPC -> ModelBroker -> worker_main.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                shim = _load_shim_module()
                ipc_dir = root / "seq_ipc"
                ipc_dir.mkdir()
                ctx = ModelToolsContext.from_config(
                    ModelToolsConfig(model_tools_enabled=True, model_device="cpu"),
                    cache=broker.cache,
                    artifacts=broker.artifacts,
                    broker=broker,
                )

                class _SeqRpc:
                    @staticmethod
                    def call(method: str, payload: dict[str, Any]) -> dict[str, Any]:
                        return broker.handle_judge_call(
                            method,
                            payload,
                            session_id="s_v23_b1",
                            ipc_dir=ipc_dir,
                            stage="calibration_uq",
                            columns=list(hist_df.columns),
                            fit_time=np.arange(t_len, dtype=np.int64),
                            fit_values=hist_df.to_numpy(dtype=np.float64),
                            stage_time=np.arange(t_len, t_len + 2, dtype=np.int64),
                            stage_values=hist_df.to_numpy(dtype=np.float64)[-2:],
                            step="1h",
                            spec=spec,
                            position=0,
                            context=ctx,
                        )

                with (
                    mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": _SeqRpc}),
                    mock.patch.dict(
                        os.environ,
                        {"ECOGYM_JUDGE_MODEL_RPC": "1", "ECOGYM_JUDGE_IPC_DIR": str(ipc_dir)},
                        clear=False,
                    ),
                ):
                    handle = shim.fit_sequence(
                        "builtin_ridge_mlp",
                        hist_df,
                        spec,
                        future=fit_future_dict,
                        config={"lookback": 6},
                        seed=0,
                    )
                    tail_df = hist_df.tail(6)
                    pred_low = shim.predict_sequence(
                        handle,
                        tail_df,
                        future=_MiniFrame({"heat_sp": [-2.0, -2.0, -2.0], "cool_sp": [0.0, 0.0, 0.0]}),
                        spec=spec,
                    )
                    pred_high = shim.predict_sequence(
                        handle,
                        tail_df,
                        future=_MiniFrame({"heat_sp": [2.0, 2.0, 2.0], "cool_sp": [0.0, 0.0, 0.0]}),
                        spec=spec,
                    )
                    # Strong counterfactual sensitivity proves future covariates were NOT dropped!
                    self.assertGreater(pred_high["air_temp"][0], pred_low["air_temp"][0] + 5.0)
                    self.assertGreater(pred_high["air_temp"][1], pred_low["air_temp"][1] + 5.0)

                    # Reordered future columns at predict time yield identical forecasts.
                    pred_reordered = shim.predict_sequence(
                        handle,
                        tail_df,
                        future=_MiniFrame({"cool_sp": [0.0, 0.0, 0.0], "heat_sp": [2.0, 2.0, 2.0]}),
                        spec=spec,
                    )
                    np.testing.assert_allclose(pred_reordered["air_temp"], pred_high["air_temp"], atol=1e-6)
            finally:
                broker.close()

    def test_fit_sequence_raises_actionable_value_error_on_mismatched_future_shape(self) -> None:
        hist = np.random.default_rng(1).normal(size=(60, 3))
        spec = {"targets": ["y"], "horizons": [1, 6, 24]}

        # 2D (max_h, C_fut) single-origin DataFrame/array (exact Run #2 G4 S2 B2 bug!)
        bad_2d = np.ones((24, 2), dtype=np.float64)
        for trainer in ("builtin_ridge_mlp", "dlinear_revin"):
            with self.assertRaises(ValueError) as ctx:
                worker_main_mod._fit_sequence_estimator(
                    trainer,
                    hist,
                    spec,
                    device="cpu",
                    config={"lookback": 8},
                    seed=0,
                    future=bad_2d,
                    future_columns=["u1", "u2"],
                )
            msg = str(ctx.exception)
            self.assertIn("24", msg)
            self.assertIn("60", msg)
            self.assertIn("leading dimension", msg.lower())

        # Mismatched 3D (M, max_h, C_fut)
        with self.assertRaisesRegex(ValueError, "leading dimension"):
            worker_main_mod._fit_sequence_estimator(
                "builtin_ridge_mlp",
                hist,
                spec,
                device="cpu",
                config={"lookback": 8},
                seed=0,
                future=np.ones((12, 24, 2), dtype=np.float64),
            )

        # Mismatched 1D (M,)
        with self.assertRaisesRegex(ValueError, "leading dimension"):
            worker_main_mod._fit_sequence_estimator(
                "builtin_ridge_mlp",
                hist,
                spec,
                device="cpu",
                config={"lookback": 8},
                seed=0,
                future=np.ones((24,), dtype=np.float64),
            )

        # Empty feature channel (N, 0)
        with self.assertRaisesRegex(ValueError, "empty"):
            worker_main_mod._fit_sequence_estimator(
                "builtin_ridge_mlp",
                hist,
                spec,
                device="cpu",
                config={"lookback": 8},
                seed=0,
                future=np.zeros((60, 0), dtype=np.float64),
            )

        # Mismatched extra_futures[0] against extra_histories[0]
        hist2 = np.random.default_rng(2).normal(size=(50, 3))
        with self.assertRaisesRegex(ValueError, "leading dimension"):
            worker_main_mod._fit_sequence_estimator(
                "builtin_ridge_mlp",
                hist,
                spec,
                device="cpu",
                config={"lookback": 8},
                seed=0,
                extra_histories=[hist2],
                future=np.ones((60, 2), dtype=np.float64),
                extra_futures=[np.ones((10, 2), dtype=np.float64)],
            )

        # Intentional None gap in extra_futures remains valid (multi-series with future-less task).
        aligned = worker_main_mod._align_series_futures(
            [hist, hist2],
            np.ones((60, 2), dtype=np.float64),
            [None],
        )
        self.assertIsNotNone(aligned[0])
        self.assertIsNone(aligned[1])

    @unittest.skipUnless(_safe_is_file(_PY310_TORCH_EXE), "requires py310 PyTorch environment")
    def test_py310_torch_dlinear_3d_future_and_mismatch_error(self) -> None:
        script = textwrap.dedent(
            f"""
            import sys
            import numpy as np

            sys.path.insert(0, {str(_MODELS_DIR)!r})
            import worker_main as wm

            rng = np.random.default_rng(11)
            n_rows, max_h = 80, 3
            u1 = rng.uniform(-2.0, 2.0, size=n_rows + max_h)
            u2 = rng.uniform(-2.0, 2.0, size=n_rows + max_h)
            y = np.zeros(n_rows + max_h, dtype=np.float64)
            y[0] = 10.0
            for t in range(1, n_rows + max_h):
                y[t] = 0.5 * y[t - 1] + 5.0 + 3.5 * u1[t] - 1.0 * u2[t]
            hist = np.column_stack([y[:n_rows], u1[:n_rows], u2[:n_rows]])
            fut_3d = np.full((n_rows, max_h, 2), np.nan, dtype=np.float64)
            for i in range(n_rows):
                for s in range(max_h):
                    if i + s + 1 < n_rows:
                        fut_3d[i, s, 0] = u1[i + s + 1]
                        fut_3d[i, s, 1] = u2[i + s + 1]
            spec = {{"targets": ["y"], "horizons": [1, 3], "known_future_columns": ["u1", "u2"]}}
            entry = wm._fit_sequence_estimator(
                "dlinear_revin",
                hist,
                spec,
                device="cpu",
                config={{"lookback": 8, "epochs": 40, "lr": 0.03}},
                seed=0,
                future=fut_3d,
                future_columns=["u1", "u2"],
            )
            assert entry["n_fut"] == 2, f"expected n_fut==2, got {{entry['n_fut']}}"
            p_lo = wm._predict_sequence_entry(
                entry, hist[-8:], future=np.array([[-2.0, 0.0]] * 3), future_columns=["u1", "u2"]
            )
            p_hi = wm._predict_sequence_entry(
                entry, hist[-8:], future=np.array([[2.0, 0.0]] * 3), future_columns=["u1", "u2"]
            )
            assert float(p_hi[0, 0] - p_lo[0, 0]) > 1.0, f"expected future lift, got {{p_lo}} vs {{p_hi}}"
            try:
                wm._fit_sequence_estimator(
                    "dlinear_revin", hist, spec, device="cpu", config={{"lookback": 8}}, seed=0,
                    future=np.ones((3, 2)),
                )
                raise AssertionError("expected ValueError on mismatched (max_h, C) future")
            except ValueError as exc:
                assert "leading dimension" in str(exc).lower(), str(exc)
            print("PY310_TORCH_B1_OK")
            """
        )
        clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        proc = subprocess.run(
            [str(_PY310_TORCH_EXE), "-c", script],
            capture_output=True,
            text=True,
            env=clean_env,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        self.assertIn("PY310_TORCH_B1_OK", proc.stdout)


class TestV23B2WorkspaceAndArtifacts(unittest.TestCase):
    """#246 B2: workspace signature alignment, manifest schema hints, and trainer-specific artifact families."""

    def test_workspace_uses_trainer_or_script_and_no_stale_script_or_trainer_kw(self) -> None:
        ws_src = Path(workspace_mod.__file__).read_text(encoding="utf-8")
        self.assertNotIn("train_standalone_model(script=", ws_src)
        self.assertNotIn("train_standalone_model(trainer=", ws_src)
        self.assertIn("train_standalone_model(trainer_or_script=", ws_src)

        # Render _model_tools_section with autonomous Mode B + acquired weights to exercise both lines.
        fake_ctx = types.SimpleNamespace(
            enabled=True,
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
                model_device="cpu",
            ),
            allowed_models=("dlinear_revin", "tabm"),
        )
        fake_acq = (
            "/tmp/acquired",
            [{"repo_id": "NX-AI/TiRex-2", "resolved_revision": "abcdef123456", "size_mb": 315.0}],
            [{"name": "neuralforecast", "version": "3.4.1"}],
        )
        with (
            mock.patch.object(workspace_mod, "_acquired_resources_summary", return_value=fake_acq),
            mock.patch(
                "ecogym.episodes.models.catalog.probe_capabilities",
                return_value={"hardware": {}, "models": {}},
            ),
        ):
            brief = workspace_mod._model_tools_section(fake_ctx)
        self.assertNotIn("train_standalone_model(script=", brief)
        self.assertNotIn("train_standalone_model(trainer=", brief)
        self.assertGreaterEqual(brief.count("train_standalone_model(trainer_or_script=...)"), 2)

    def test_validate_model_tools_manifest_emits_actionable_schema_for_bare_string_and_trainer_id(self) -> None:
        # 1. Bare string in trainers (exact Run #2 discovery.py trap)
        probs_bare = validate_model_tools_manifest({
            "schema": MODEL_TOOLS_MANIFEST_SCHEMA,
            "trainers": ["dlinear_revin"],
        })
        self.assertEqual(len(probs_bare), 1)
        self.assertIn("trainers entry must be an object", probs_bare[0])
        self.assertIn('"alias": "..."', probs_bare[0])
        self.assertIn('"model_id": "dlinear_revin"', probs_bare[0])

        # 2. Object using `"trainer_id"` instead of `"model_id"` (exact Run #2 G4 S2 B2 failure!)
        probs_tid = validate_model_tools_manifest({
            "schema": MODEL_TOOLS_MANIFEST_SCHEMA,
            "trainers": [{"alias": "seq_dl", "trainer_id": "dlinear_revin"}],
        })
        self.assertEqual(len(probs_tid), 1)
        self.assertIn("invalid trainer model_id", probs_tid[0])
        self.assertIn('use key "model_id" instead of "trainer_id"', probs_tid[0])
        self.assertIn('"alias": "..."', probs_tid[0])
        self.assertIn('"model_id": "dlinear_revin"', probs_tid[0])

        # 3. Bare strings in pretrained / artifacts also include object schema hints
        probs_other = validate_model_tools_manifest({
            "schema": MODEL_TOOLS_MANIFEST_SCHEMA,
            "pretrained": ["chronos3_cov"],
            "artifacts": ["abcdef012345"],
        })
        self.assertTrue(any('"alias": "..."' in p and '"model_id": "chronos3_cov"' in p for p in probs_other))
        self.assertTrue(any('"alias": "..."' in p and '"digest": "abcdef012345"' in p for p in probs_other))

        # 4. Correct object schema passes cleanly
        self.assertEqual(
            validate_model_tools_manifest({
                "schema": MODEL_TOOLS_MANIFEST_SCHEMA,
                "trainers": [{"alias": "seq_dl", "model_id": "dlinear_revin"}],
            }),
            [],
        )

    def test_artifact_trainer_family_resolution_and_preservation(self) -> None:
        self.assertEqual(resolve_artifact_family({"trainer": "dlinear_revin"}), "deep_ts")
        self.assertEqual(resolve_artifact_family({"trainer": "timexer_revin"}), "deep_ts")
        self.assertEqual(resolve_artifact_family({"trainer": "tabm"}), "deep_tabular")
        self.assertEqual(resolve_artifact_family({"trainer": "nsm_ude_pulse"}), "sciml_neural")
        self.assertEqual(
            resolve_artifact_family({"trainer": "custom_ode", "model_def_file": "model_def.py"}),
            "custom_model",
        )
        self.assertEqual(
            resolve_artifact_family({"trainer": "hf_wrap", "acquired_models": [{"repo_id": "NX-AI/TiRex-2"}]}),
            "custom_model",
        )

        # Direct _families_from_ids preserves trainer-specific families cleanly with or without standalone_artifact.
        self.assertEqual(
            artifacts_mod._families_from_ids([], True, artifact_families=["deep_ts"]),
            {"deep_ts", "standalone_artifact"},
        )
        self.assertEqual(
            artifacts_mod._families_from_ids(
                [], True, artifact_families=["deep_ts"], include_generic_artifact_tag=False
            ),
            {"deep_ts"},
        )
        # Unresolved artifact still falls back to standalone_artifact so it is never silently lost.
        self.assertEqual(
            artifacts_mod._families_from_ids([], True, artifact_families=[], include_generic_artifact_tag=False),
            {"standalone_artifact"},
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = ArtifactStore(root / "arts")
            art_seq = store.save(
                name="seq_dl",
                kind="sequence_forecaster",
                trainer="dlinear_revin",
                weights={"w": np.ones((2, 2), dtype=np.float64)},
                train_tasks=["t1"],
                max_stage=MAX_STAGE_STANDALONE,
            )
            art_tab = store.save(
                name="tab_m",
                kind="tabular_regressor",
                trainer="tabm",
                weights={"w": np.ones((2, 2), dtype=np.float64)},
                train_tasks=["t1"],
                max_stage=MAX_STAGE_STANDALONE,
            )
            self.assertEqual(resolve_artifact_family(art_seq["digest"], store=store), "deep_ts")
            self.assertEqual(resolve_artifact_family(art_tab["digest"], store=store), "deep_tabular")

            tpl = root / "harness" / "template"
            tpl.mkdir(parents=True)
            (tpl / "model_tools.json").write_text(
                json.dumps({
                    "schema": MODEL_TOOLS_MANIFEST_SCHEMA,
                    "artifacts": [
                        {"alias": "a_seq", "digest": art_seq["digest"]},
                        {"alias": "a_tab", "digest": art_tab["digest"]},
                    ],
                }),
                encoding="utf-8",
            )
            (tpl / "predictor.py").write_text(
                f"import ecogym_models\nDIG = {art_seq['digest']!r}\n",
                encoding="utf-8",
            )

            # Explicit store / resolve_artifacts preserves trainer-specific families cleanly.
            scan = scan_harness_model_tools(tpl.parent, store=store)
            self.assertEqual(scan["artifact_families"], ["deep_tabular", "deep_ts"])
            self.assertEqual(set(scan["families"]), {"deep_ts", "deep_tabular", "standalone_artifact"})

            # Without generic tag, returns only trainer-specific families.
            self.assertEqual(
                extract_model_tools_families(tpl.parent, store=store, include_generic_artifact_tag=False),
                {"deep_ts", "deep_tabular"},
            )

            # Inline artifact trainer metadata is picked up even without passing store.
            (tpl / "model_tools.json").write_text(
                json.dumps({
                    "schema": MODEL_TOOLS_MANIFEST_SCHEMA,
                    "artifacts": [
                        {"alias": "a_seq", "digest": art_seq["digest"], "trainer": "dlinear_revin"},
                    ],
                }),
                encoding="utf-8",
            )
            self.assertEqual(
                extract_model_tools_families(tpl.parent),
                {"deep_ts", "standalone_artifact"},
            )


class TestV23B3GatewayLoopBreakerWorkdir(unittest.TestCase):
    """#246 B3: `_ToolLoopBreaker` preserves `workdir`/`cwd` and skips Rule 0 when reply changes action."""

    def test_fixing_bash_workdir_after_three_failures_does_not_abort(self) -> None:
        breaker = _ToolLoopBreaker(error_repeat_threshold=3)
        cmd = "python3 exp_ablation.py"
        err = "python3: can't open file '/workspace/exp_ablation.py': [Errno 2] No such file or directory"
        fail_req = _bash_error_request(cmd, err)

        # Turns 43 & 44 repeat the failing call (streak 1 & 2, below threshold 3).
        self.assertIsNone(breaker.observe(_bash_reply(cmd), request=fail_req, now=10.0))
        self.assertIsNone(breaker.observe(_bash_reply(cmd), request=fail_req, now=20.0))

        # Turn 45 receives the 3rd failure outcome, but reply fixes `workdir` -> MUST NOT abort!
        fixed_reply = _bash_reply(cmd, workdir="/workspace/work/notes")
        self.assertIsNone(breaker.observe(fixed_reply, request=fail_req, now=30.0))

        # Verify distinct signatures for workdir and cwd vs no workdir.
        sig_plain = _ToolLoopBreaker._exact_action_sig("bash", json.dumps({"command": cmd}))
        sig_wd = _ToolLoopBreaker._exact_action_sig(
            "bash", json.dumps({"command": cmd, "workdir": "/workspace/work/notes"})
        )
        sig_cwd = _ToolLoopBreaker._exact_action_sig(
            "bash", json.dumps({"command": cmd, "cwd": "/workspace/work/notes"})
        )
        self.assertNotEqual(sig_plain, sig_wd)
        self.assertEqual(sig_wd, sig_cwd)

    def test_unchanged_repeated_failing_call_still_aborts_at_threshold(self) -> None:
        breaker = _ToolLoopBreaker(error_repeat_threshold=3)
        cmd = "python3 exp_ablation.py"
        err = "FileNotFoundError: missing.csv"
        fail_req = _bash_error_request(cmd, err, workdir="/bad/dir")
        same_reply = _bash_reply(cmd, workdir="/bad/dir")

        self.assertIsNone(breaker.observe(same_reply, request=fail_req, now=10.0))
        self.assertIsNone(breaker.observe(same_reply, request=fail_req, now=20.0))
        hit = breaker.observe(same_reply, request=fail_req, now=30.0)
        self.assertIsNotNone(hit)
        self.assertIn("action-error", str(hit).lower())

    def test_distinct_workdirs_and_polling_with_workdir_behave_correctly(self) -> None:
        # Changing workdir across consecutive failures keeps streak at 1 each time.
        breaker = _ToolLoopBreaker(error_repeat_threshold=3)
        cmd = "python3 run.py"
        for idx, wd in enumerate(("/dir1", "/dir2", "/dir3", "/dir4")):
            req = _bash_error_request(cmd, "FileNotFoundError: run.py", workdir=wd)
            rep = _bash_reply(cmd, workdir=wd)
            self.assertIsNone(breaker.observe(rep, request=req, now=float(idx * 10)))

        # Polling bash WITH workdir is still caught as polling!
        poll_breaker = _ToolLoopBreaker(noop_threshold=3)
        self.assertIsNone(poll_breaker.observe(_bash_reply("sleep 30", workdir="/a"), now=0.0))
        self.assertIsNone(poll_breaker.observe(_bash_reply("sleep 45", workdir="/b"), now=30.0))
        hit = poll_breaker.observe(_bash_reply("sleep 60", workdir="/c"), now=75.0)
        self.assertIsNotNone(hit)
        self.assertIn("polling", str(hit).lower())
        self.assertTrue(gateway_mod._is_polling_bash("sleep 30"))


class TestV23P2KeptStartAndInstructionWarnings(unittest.TestCase):
    """#245 P2 #4 & #5: `kept_start` reset/gating and hardcoded gain threshold warnings."""

    def test_submit_clears_kept_start_only_when_replaces_is_true(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "submission").mkdir()
            (root / "submission" / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")

            tools = EpisodeTools.__new__(EpisodeTools)
            tools._lock = tools_mod.threading.RLock()
            tools._closed = False
            tools.root = root
            tools.deadline = float("inf")
            tools.minutes = 30.0
            tools.evaluations = 2
            tools.submissions = []
            tools.notes = []
            tools.questions = []
            tools.start = {"healthy": True, "local": {"score": 0.25, "status": "ok"}, "program": str(root / "start")}
            tools.kept_start = None
            tools.selection_policy = WALK_FORWARD_SELECTION
            tools.require_probes = False
            tools.grace_seconds = 0.0
            tools._inline_probe_results = {}
            tools._local_probe_cache = {}
            tools._local_cache = {}
            tools.event = lambda *_a, **_kw: None
            tools._open = lambda: None
            tools._minutes_left = lambda: 20.0
            tools._start_local_score = lambda: 0.25
            tools._has_nontrivial_start = lambda: True
            tools._keep_start_zero_eval_floor = lambda: 0.10
            tools._audit_submission = lambda *_a, **_kw: ([], None)
            tools._pacing_notice = lambda: None
            tools._wrap_up_notice = lambda: None
            tools._apply_local_probe_guard = lambda sel, _p, **_kw: (sel, None)
            tools.scored_text = lambda: "test"
            tools._record = lambda target_list, rec: target_list.append(rec)

            # Step 1: Agent calls keep_start -> kept_start becomes set.
            ks = tools.keep_start("strong start, checked baselines")
            self.assertTrue(ks["kept_start"])
            self.assertIsNotNone(tools.kept_start)

            # Step 2: Non-replacing submit -> kept_start stays set.
            def _run_fail(_kind: str):
                return (
                    0,
                    "a" * 64,
                    root / "submission",
                    {"score": 0.251, "status": "ok", "coverage": 1.0},
                    True,
                    {"passed": False, "delta": 0.001, "reason": "below_margin"},
                )

            tools._run_local = _run_fail
            tools.replaces_start = lambda rec: bool(rec["local_selection"].get("passed"))
            res_fail = tools.submit("minor tweak")
            self.assertFalse(res_fail["replaces_start"])
            self.assertIsNotNone(tools.kept_start)

            # Step 3: Replacing submit -> kept_start is cleared to None!
            def _run_pass(_kind: str):
                return (
                    1,
                    "b" * 64,
                    root / "submission",
                    {"score": 0.3159, "status": "ok", "coverage": 1.0},
                    True,
                    {
                        "passed": True,
                        "delta": 0.0659,
                        "walk_forward_delta": 0.05,
                        "candidate_score": 0.3159,
                        "walk_forward_score": 0.30,
                    },
                )

            tools._run_local = _run_pass
            res_pass = tools.submit("strong improvement")
            self.assertTrue(res_pass["replaces_start"])
            self.assertIsNone(tools.kept_start)

    def test_runner_gates_kept_start_on_scored_start(self) -> None:
        bench = synthetic_bench()
        stage = bench.stage(runner_mod.SCORED_STAGE)

        def _fake_judge(_bench: Any, _prog: Path, _stage_name: str, _rt: Any, **_kw: Any):
            ev = runner_mod.missing(stage)
            n_o = int(stage.time.size)
            rep = {
                "stage": runner_mod.SCORED_STAGE,
                "judge_protocol": "causal_stream/3",
                "status": "ok",
                "origins": n_o,
                "score": 0.3159,
                "interval": 0.01,
                "coverage": 1.0,
                "cells": {"t@1": {"n": n_o, "coverage": 1.0, "skill": 0.3159, "objective": "rmse"}},
                "fit_seconds": 0.1,
                "seconds": 0.2,
                "errors": [],
            }
            return rep, ev

        with tempfile.TemporaryDirectory() as home:
            runtime = Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=Path(home),
                dsh=Path(home) / "dsh",
            )
            ledger_path = Path(home) / "ledger.sqlite3"
            start_prog = Path(home) / "start_prog"
            start_prog.mkdir()
            (start_prog / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            start_info = {
                "healthy": True,
                "digest": "0" * 64,
                "program": str(start_prog),
                "local": {"status": "ok", "score": 0.25, "coverage": 1.0, "cells": {}},
                "report": {"status": "ok", "score": 0.25, "coverage": 1.0, "cells": {}},
                "start": True,
            }

            def _run_case(*, replaced_by_ratchet: bool) -> dict[str, Any]:
                gw = Gateway(key=None, token="tok", log_path=Path(home) / f"calls_{replaced_by_ratchet}.jsonl")
                orig_cls = runner_mod.EpisodeTools
                captured_tools: list[EpisodeTools] = []

                def _make_tools(*a: Any, **kw: Any) -> EpisodeTools:
                    t = orig_cls(*a, **kw)
                    captured_tools.append(t)
                    return t

                def _fake_agent(**kwargs: Any) -> Session:
                    kwargs["on_start"]({"dsh": "test", "profile": ""})
                    t = captured_tools[-1]
                    # Simulate earlier keep_start() still lingering on tools when closing/ratcheting.
                    t.kept_start = {"reason": "early keep_start", "at": 1.0, "start_score": 0.25}
                    if replaced_by_ratchet:
                        t.final = lambda: {
                            "n": 0,
                            "digest": "1" * 64,
                            "program": str(start_prog),
                            "auto": True,
                            "auto_ratchet": True,
                            "start": False,
                        }
                    kwargs["on_close"]()
                    return Session(
                        status="finished", exit_code=0, killed=False, seconds=1.0, tokens=10, metered_tokens=10,
                        llm_calls=1, answered_calls=1, failed_calls=0, refused_calls=0, final_text="done",
                        trajectory={"dir": str(kwargs["trajectory"]), "files": {"workspace.tar.gz": "abc"}},
                        activity={},
                    )

                with (
                    mock.patch.dict(os.environ, {"ECOGYM_HOME": home, "ECOGYM_SCRATCH": str(Path(home) / "scratch")}),
                    mock.patch.object(runner_mod, "discover_runtime", return_value=runtime),
                    mock.patch.object(runner_mod, "make_gateway", return_value=gw),
                    mock.patch.object(runner_mod, "starting_program", return_value=start_info),
                    mock.patch.object(runner_mod, "EpisodeTools", side_effect=_make_tools),
                    mock.patch.object(runner_mod, "run_agent", side_effect=_fake_agent),
                    mock.patch.object(runner_mod, "judge_steady", side_effect=_fake_judge),
                ):
                    return runner_mod.run_episode(
                        runner_mod.EpisodeConfig(task=bench.task.id, minutes=1, tokens=1000),
                        ledger_path,
                        bench=bench,
                    )

            # Case 1: Replaced by non-start candidate (scored["start"] == False) -> kept_start MUST be False!
            res_replaced = _run_case(replaced_by_ratchet=True)
            self.assertFalse(res_replaced["scored"]["start"])
            self.assertFalse(res_replaced["kept_start"])
            with Ledger(ledger_path) as db:
                fin_ev = [e for e in db.events(res_replaced["episode"]) if e.kind == "episode_finished"][-1]
            self.assertFalse(fin_ev.body["kept_start"])

            # Case 2: Actually scored start (scored["start"] == True) with kept_start set -> kept_start is True!
            res_kept = _run_case(replaced_by_ratchet=False)
            self.assertTrue(res_kept["scored"]["start"])
            self.assertTrue(res_kept["kept_start"])
            with Ledger(ledger_path) as db:
                fin_ev2 = [e for e in db.events(res_kept["episode"]) if e.kind == "episode_finished"][-1]
            self.assertTrue(fin_ev2.body["kept_start"])

    def test_instruction_warnings_flags_hardcoded_cn_and_en_gain_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Seed harness remains completely clean.
            self.assertEqual(instruction_warnings(seed().root, local_selection=WALK_FORWARD_SELECTION), [])

            def _warn_for(text: str, *, policy: str = WALK_FORWARD_SELECTION) -> list[str]:
                hdir = root / f"h_{abs(hash((text, policy)))}"
                hdir.mkdir(exist_ok=True)
                (hdir / "instructions.md").write_text(text, encoding="utf-8")
                return instruction_warnings(hdir, local_selection=policy)

            # Positive cases (must warn under walk_forward/1):
            must_warn = [
                "双折平均增益 < 0.02 的改动不要提交。\n",
                "规则：只有双折平均增益 >= 0.025 才调用 `submit` 提交。\n",
                "未达到 +0.02 增益的改动跳过 submit。\n",
                "不要提交本地提升不足 0.02 的改动。\n",
                "Do not submit unless walk-forward mean gain >= 0.02.\n",
                "Only submit changes with local gain > +0.03.\n",
                "Submit only when improvement is at least 0.025.\n",
            ]
            for prose in must_warn:
                warns = _warn_for(prose)
                self.assertTrue(
                    any("walk_forward/1" in w and "local_selection.passed" in w for w in warns),
                    msg=f"Expected hardcoded-threshold warning for {prose!r}, got {warns}",
                )

            # Under legacy single_window/1 (where +0.02 IS the rule), do NOT flag.
            self.assertEqual(
                _warn_for("双折平均增益 < 0.02 的改动不要提交。\n", policy=SINGLE_WINDOW_SELECTION),
                [],
            )

            # Negative cases (must NOT false-positive):
            must_not_warn = [
                "每次改动经 evaluate_local 显示 local_selection.passed == true 时立即调用 submit。\n",
                "两折平均增益须达到 max(0.005, SE_wf_paired × 0.85)（约 0.012~0.015）即可提交。\n",
                "切勿硬编码 +0.02 门槛不要提交，请以 local_selection.passed 为准。\n",
                "Do not hardcode a 0.02 submission threshold; rely on local_selection.passed.\n",
                "单窗退化 > 0.025 时不要提交，避免过拟合。\n",
                "If probe pass rate < 0.70, do not submit.\n",
            ]
            for prose in must_not_warn:
                warns = _warn_for(prose)
                self.assertEqual(warns, [], msg=f"Unexpected warning for {prose!r}: {warns}")


if __name__ == "__main__":
    unittest.main()
