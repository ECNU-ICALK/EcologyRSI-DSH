"""Comprehensive tests for V22 Mode B built-in sequence predict_artifact, judge RPC telemetry, and diagnostic breakdown.

Covers:
1. [P0 Bug #1] Shared ``sequence_features.py`` + unified ``predict_artifact`` for built-in sequence artifacts:
   - Exact Run #4 ``timexer_revin`` manifest shape (``channel_independent=True, role_semantic_future=True,
     future_tensor_mode="horizon_3d", n_targets=1, n_exog=28, n_fut=8, targets=["y"]``) with real PyTorch
     forward pass through ``worker_main`` + ``broker`` raw DataFrame/dict/records/ndarray/3D ``predict_artifact``.
   - Multi-target completeness (all 5 microcosm targets returned, distinct per target, zero ``ValueError``).
   - Physical post-processing (``pre_clip_zero_inoculation`` strictly respecting 3-day NaN panel barriers and
     explicit ``segment_id``, plus ``spec["bounds"]`` clipping).
   - Legacy Run #4 manifest compatibility (no saved ``future_col_stats`` / ``exog_col_stats``).
   - Missing/extra columns gracefully imputed via manifest ``col_med`` / neutral zeros.
   - Non-``channel_independent`` (multivariate) + ``role_semantic_exog`` + ``shared_exog`` + ``control_blind``
     + pre-built numeric matrix backward-compatibility paths + standalone worker import without ``ecogym``.
   - Host-side ``evolver.py`` training delegation + probe template physical post-processing.
2. [P1 Bug #2] ``judge.py`` model-tool RPC error telemetry + ``evolver.py`` surfacing:
   - Defensive ``try/except`` in predictor cannot silently hide broken ``ecogym_models`` RPCs.
   - Exact ``model_tool_error_count``, deduplicated bounded ``model_tool_errors`` (max 5), and
     ``last_model_tool_error`` in judge reports, ``_screen_result``, and ``check_candidate``.
3. [Bug #3 Consumer] ``evolver.py`` ``by_check`` diagnostic breakdown formatting:
   - ``_aggregate_diagnostic_summaries`` merges ``by_check`` across tasks accurately and tolerates legacy summaries.
   - ``check_candidate`` & ``screen_templates`` surface exact sub-check rates (``pre_clip_zero_inoculation`` vs
     ``pre_clip_bounds``) with targeted NaN-barrier / clipping hints.
"""

from __future__ import annotations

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

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_MODELS_DIR = _SRC_DIR / "ecogym" / "episodes" / "models"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ecogym.episodes import judge as judge_mod  # noqa: E402
from ecogym.episodes.models import broker as broker_mod  # noqa: E402
from ecogym.episodes.models import sequence_features as sf  # noqa: E402
from ecogym.episodes.models import worker_main  # noqa: E402
from ecogym.episodes.models.artifacts import ArtifactStore  # noqa: E402
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext  # noqa: E402
from ecogym.episodes.sandbox import discover_runtime  # noqa: E402
from ecogym.evolution import evolver as evolver_mod  # noqa: E402
from ecogym.harness import seed as seed_harness  # noqa: E402
from ecogym.kernel import clock  # noqa: E402
from ecogym.task.suite import SuiteGates  # noqa: E402
from tests.ecogym.helpers import synthetic_bench  # noqa: E402


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


_PY310_TORCH_EXE = Path(
    os.environ.get("ECOGYM_TEST_TORCH_PYTHON")
    or (Path.home() / "anaconda" / "envs" / "py310" / "bin" / "python")
)

RUN4_TARGETS: tuple[str, ...] = (
    "log_synwsp",
    "log_chlre",
    "log_chlvu",
    "log_scesp",
    "log_total",
)

RUN4_SHARED_EXOG: tuple[str, ...] = (
    "culture_day",
    "dilution_event",
    "inoc_chlre_frac",
    "inoc_chlvu_frac",
    "inoc_scesp_frac",
    "inoc_synwsp_frac",
    "light_blue",
    "light_red",
    "light_red_blue",
    "light_white",
    "log_total_density",
    "nd_filter_level",
    "nitrogen_wc_pct",
    "phosphorus_wc_pct",
    "richness",
    "temperature_c",
)

RUN4_FUTURE_COLS: tuple[str, ...] = (
    "dilution_event",
    "light_blue",
    "light_red",
    "light_red_blue",
    "light_white",
    "nd_filter_level",
    "temperature_c",
)


class _MiniDataFrame:
    """Minimal pandas-compatible DataFrame stub supporting ``.attrs``, ``.columns``, and ``.to_numpy``."""

    def __init__(self, data: dict[str, Any], *, attrs: dict[str, Any] | None = None) -> None:
        self._data: dict[str, list[Any]] = {str(k): list(v) for k, v in data.items()}
        self.columns = list(self._data.keys())
        self.attrs: dict[str, Any] = dict(attrs or {})

    def __len__(self) -> int:
        if not self.columns:
            return 0
        return len(self._data[self.columns[0]])

    def __getitem__(self, cols: Any) -> Any:
        if isinstance(cols, (list, tuple)):
            return _MiniDataFrame({c: self._data[c] for c in cols}, attrs=self.attrs)
        return np.asarray(self._data[cols])

    def select_dtypes(self, include: Any = None) -> _MiniDataFrame:
        keep: dict[str, list[Any]] = {}
        for col, vals in self._data.items():
            if not vals or all(isinstance(v, (int, float, bool, np.number, np.bool_)) for v in vals):
                keep[col] = vals
        return _MiniDataFrame(keep, attrs=self.attrs)

    def to_numpy(self, dtype: Any = None, copy: bool = False) -> np.ndarray:
        cols = [np.asarray(self._data[c], dtype=dtype) for c in self.columns]
        arr = np.column_stack(cols)
        return arr.copy() if copy else arr


def _make_run4_microcosm_prefix_item(
    task_id: str = "microcosm.b1.control@2",
    *,
    n_wells: int = 8,
    well_days: int = 12,
    barrier_days: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a realistic Run #4 microcosm panel prefix item with 5 targets, 16 exog, 7 known futures, and 3-day NaNs."""

    rng = np.random.default_rng(seed)
    cols = [*RUN4_TARGETS, *RUN4_SHARED_EXOG]
    horizons = [1, 2, 3]
    max_h = 3
    slot_len = well_days + barrier_days
    total_rows = n_wells * slot_len

    vals = np.full((total_rows, len(cols)), np.nan, dtype=np.float64)
    seg_id = np.full(total_rows, -1, dtype=np.int64)
    col_idx = {c: i for i, c in enumerate(cols)}

    for w in range(n_wells):
        r0 = w * slot_len
        r1 = r0 + well_days
        seg_id[r0:r1] = w
        vals[r0:r1, col_idx["culture_day"]] = np.arange(1, well_days + 1, dtype=np.float64)
        dil = np.zeros(well_days, dtype=np.float64)
        dil[6] = 1.0  # Day 7 dilution event
        vals[r0:r1, col_idx["dilution_event"]] = dil
        vals[r0:r1, col_idx["temperature_c"]] = 20.0 + 3.0 * (w % 3) + rng.normal(0.0, 0.2, size=well_days)
        vals[r0:r1, col_idx["light_white"]] = 1.0 if (w % 2 == 0) else 0.0
        vals[r0:r1, col_idx["light_blue"]] = 1.0 if (w % 4 == 1) else 0.0
        vals[r0:r1, col_idx["light_red"]] = 1.0 if (w % 4 == 3) else 0.0
        vals[r0:r1, col_idx["light_red_blue"]] = 0.0
        vals[r0:r1, col_idx["nd_filter_level"]] = float(w % 3)
        vals[r0:r1, col_idx["nitrogen_wc_pct"]] = 50.0 + 10.0 * (w % 2)
        vals[r0:r1, col_idx["phosphorus_wc_pct"]] = 30.0 + 5.0 * (w % 3)
        vals[r0:r1, col_idx["richness"]] = 4.0 if (w % 2 == 0) else 3.0

        # Inoculate targets: make target 1 uninoculated on odd wells, distinct trajectories across targets
        inoc_flags = [1.0, 0.0 if (w % 2 == 1) else 1.0, 1.0, 0.0 if (w % 3 == 2) else 1.0, 1.0]
        vals[r0:r1, col_idx["inoc_synwsp_frac"]] = 0.25 * inoc_flags[0]
        vals[r0:r1, col_idx["inoc_chlre_frac"]] = 0.25 * inoc_flags[1]
        vals[r0:r1, col_idx["inoc_chlvu_frac"]] = 0.25 * inoc_flags[2]
        vals[r0:r1, col_idx["inoc_scesp_frac"]] = 0.25 * inoc_flags[3]

        tot_acc = np.zeros(well_days, dtype=np.float64)
        for ti, tname in enumerate(RUN4_TARGETS[:4]):
            if inoc_flags[ti] <= 0.0:
                vals[r0:r1, col_idx[tname]] = 0.0
                continue
            y = np.zeros(well_days, dtype=np.float64)
            y[0] = 2.0 + 0.6 * ti + rng.normal(0.0, 0.1)
            for d in range(1, well_days):
                growth = 0.35 + 0.05 * ti - 0.9 * dil[d]
                y[d] = float(np.clip(y[d - 1] + growth + rng.normal(0.0, 0.05), 0.1, 10.0))
            vals[r0:r1, col_idx[tname]] = y
            tot_acc += y
        vals[r0:r1, col_idx["log_total"]] = np.clip(tot_acc / 3.0 + 1.0, 0.2, 11.5)
        vals[r0:r1, col_idx["log_total_density"]] = vals[r0:r1, col_idx["log_total"]]

    fit_fut = np.full((total_rows, max_h, len(RUN4_FUTURE_COLS)), np.nan, dtype=np.float64)
    for w in range(n_wells):
        r0 = w * slot_len
        r1 = r0 + well_days
        for r in range(r0, r1):
            for k in range(max_h):
                if r + 1 + k < r1:
                    for fi, fc in enumerate(RUN4_FUTURE_COLS):
                        fit_fut[r, k, fi] = vals[r + 1 + k, col_idx[fc]]

    col_specs = [
        {
            "name": c,
            "role": (
                "target"
                if c in RUN4_TARGETS
                else "action"
                if c == "dilution_event"
                else "environment"
                if c in RUN4_FUTURE_COLS
                else "state"
            ),
        }
        for c in cols
    ]
    fut_specs = [
        {"name": fc, "role": "action" if fc == "dilution_event" else "environment"}
        for fc in RUN4_FUTURE_COLS
    ]
    spec: dict[str, Any] = {
        "task": task_id,
        "step": "1d",
        "targets": list(RUN4_TARGETS),
        "horizons": horizons,
        "season_steps": 1,
        "bounds": {t: [0.0, 12.0] for t in RUN4_TARGETS},
        "columns": col_specs,
        "known_future_columns": list(RUN4_FUTURE_COLS),
        "known_future_specs": fut_specs,
    }
    return {
        "task_id": task_id,
        "stage": "calibration_fit_prefix",
        "step": "1d",
        "columns": cols,
        "values": vals,
        "spec": spec,
        "future_columns": list(RUN4_FUTURE_COLS),
        "fit_future": fit_fut,
        "segment_id": seg_id,
    }


def _make_simple_bench() -> Any:
    from tests.ecogym.helpers import synthetic_frame, synthetic_task

    frame = synthetic_frame(days=60, seed=7)
    task = synthetic_task(horizons=(1, 2))
    return synthetic_bench(task=task, frame=frame)


class SequencePredictArtifactTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Shared sequence_features.py train/serve parity & Run #4 exact shape
    # ------------------------------------------------------------------
    def test_01_run4_timexer_shape_and_evolver_delegation(self) -> None:
        it1 = _make_run4_microcosm_prefix_item("microcosm.b1.control@2", seed=11)
        it2 = _make_run4_microcosm_prefix_item("microcosm.b2.control@2", seed=22)

        # Explicit channel_independent=True preserves CI layout (V29 auto-selects multivariate when omitted)
        payload, ci, schema = sf.build_sequence_train_payload(
            [it1, it2], feature_schema={"channel_independent": True}
        )
        self.assertTrue(ci)
        self.assertTrue(schema["channel_independent"])
        self.assertTrue(schema["role_semantic_future"])
        self.assertEqual(schema["future_tensor_mode"], "horizon_3d")
        self.assertEqual(schema["action_future_slots"], 1)
        self.assertEqual(schema["env_future_slots"], 6)
        self.assertEqual(schema["shared_exog"], list(RUN4_SHARED_EXOG))
        # V29 per-column env slots: 1 target + 16 shared_exog + (1 action + 6 env + 2 other)*3 = 44
        self.assertEqual(schema["expected_input_cols"], 44)
        # 9 future slots (1 action + 6 env + 2 other) * 2 (step + path) = 18
        self.assertEqual(len(schema["future_columns"]), 18)
        self.assertEqual(schema["trained_max_horizon"], 3)
        self.assertEqual(payload["spec"]["targets"], ["y"])
        # 2 tasks * 5 targets = 10 channel-independent histories, each width 44
        self.assertEqual(len(payload["histories"]), 10)
        self.assertEqual(payload["histories"][0].shape[1], 44)
        self.assertEqual(payload["futures"][0].shape[2], 18)

        # Verify evolver._prepare_standalone_train_data produces identical payload & schema
        ev_payload, ev_ci, ev_schema = evolver_mod.EvolverTools._prepare_standalone_train_data(
            [it1, it2], is_sequence=True, feature_schema={"channel_independent": True}
        )
        self.assertEqual(ev_ci, ci)
        self.assertEqual(ev_schema["expected_input_cols"], 44)
        self.assertEqual(len(ev_payload["histories"]), 10)
        np.testing.assert_allclose(ev_payload["histories"][0], payload["histories"][0], equal_nan=True)
        np.testing.assert_allclose(ev_payload["futures"][0], payload["futures"][0], equal_nan=True)

    @unittest.skipUnless(
        _safe_is_file(_PY310_TORCH_EXE),
        "requires py310 PyTorch environment for real timexer_revin forward pass",
    )
    def test_02_real_pytorch_run4_timexer_broker_raw_inputs_and_physical_postprocess(self) -> None:
        """Exact Run #4 timexer_revin (1 target, 28 exog, 8 fut) via broker + worker_main with real PyTorch."""

        it1 = _make_run4_microcosm_prefix_item("microcosm.b1.control@2", n_wells=6, seed=101)
        it2 = _make_run4_microcosm_prefix_item("microcosm.b2.control@2", n_wells=6, seed=202)
        payload, ci, fschema = sf.build_sequence_train_payload(
            [it1, it2], feature_schema={"channel_independent": True}
        )
        self.assertTrue(ci)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = ArtifactStore(root / "arts")
            cache = broker_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(
                device="cpu", cache=cache, artifacts=store, python_executable=_PY310_TORCH_EXE
            )
            try:
                art = broker.train_standalone(
                    name="run4_timexer_exact",
                    kind="sequence_forecaster",
                    trainer="timexer_revin",
                    train_data=payload,
                    feature_schema=fschema,
                    config={"lookback": 9, "epochs": 3, "patience": 2, "d_model": 32, "n_heads": 2},
                    train_tasks=["microcosm.b1.control@2", "microcosm.b2.control@2"],
                    seed=0,
                )
                cfg = art["config"]
                self.assertEqual(cfg["n_targets"], 1)
                self.assertEqual(cfg["n_exog"], 43)
                self.assertEqual(cfg["n_fut"], 18)
                self.assertEqual(cfg["targets"], ["y"])
                self.assertEqual(cfg["horizons"], [1, 2, 3])
                digest = art["digest"]

                # Construct an evaluation history with 2 wells separated by a 3-day NaN barrier:
                # Well 0: ALL targets inoculated (> 2.0)
                # 3-day NaN barrier (rows 12..14)
                # Well 1 (active tail, rows 15..22):
                #   - log_chlre is UNINOCULATED (0.0 across entire Well 1!) -> MUST predict exact [0.0, 0.0, 0.0]
                #   - log_scesp started inoculated (2.5) and dropped to 0.0 on the final day -> NOT constant-zero!
                #   - log_synwsp, log_chlvu, log_total are active positive densities
                cols = it1["columns"]
                c_idx = {c: i for i, c in enumerate(cols)}
                spec = dict(it1["spec"])
                hist_2d = it1["values"][:23].copy()
                seg_2d = it1["segment_id"][:23].copy()
                # Well 0 (0..11): force all targets strongly positive (> 2.5)
                for ti, tname in enumerate(RUN4_TARGETS):
                    hist_2d[:12, c_idx[tname]] = 3.0 + 0.5 * ti
                # 3-day NaN barrier (12..14)
                hist_2d[12:15, :] = np.nan
                seg_2d[12:15] = -1
                # Well 1 (15..22):
                hist_2d[15:23, c_idx["log_synwsp"]] = np.linspace(3.5, 4.8, 8)
                hist_2d[15:23, c_idx["log_chlre"]] = 0.0  # Uninoculated well -> exact zero!
                hist_2d[15:23, c_idx["log_chlvu"]] = np.linspace(2.2, 3.1, 8)
                hist_2d[15:23, c_idx["log_scesp"]] = [2.5, 2.1, 1.8, 1.4, 1.0, 0.6, 0.2, 0.0]  # Decaying, NOT zero
                hist_2d[15:23, c_idx["log_total"]] = np.linspace(4.0, 5.2, 8)
                hist_2d[15:23, c_idx["dilution_event"]] = 0.0
                seg_2d[15:23] = 1

                fut_no_dil = np.zeros((3, len(RUN4_FUTURE_COLS)), dtype=np.float64)
                fut_no_dil[:, 6] = 22.0  # temperature_c
                fut_with_dil = fut_no_dil.copy()
                fut_with_dil[:, 0] = 1.0  # dilution_event = 1 across h=1..3

                # 1) Raw DataFrame (with embedded attrs["segment_id"]) + future DataFrame + spec
                df_hist = _MiniDataFrame({c: hist_2d[:, i] for i, c in enumerate(cols)}, attrs={"segment_id": seg_2d})
                df_fut = _MiniDataFrame({fc: fut_no_dil[:, i] for i, fc in enumerate(RUN4_FUTURE_COLS)})
                fc_df, _ = broker.predict_artifact(digest, df_hist, future=df_fut, spec=spec)
                self.assertIsInstance(fc_df, dict)
                self.assertEqual(set(fc_df.keys()), set(RUN4_TARGETS))
                for tname in RUN4_TARGETS:
                    self.assertEqual(len(fc_df[tname]), 3)
                    self.assertTrue(all(math.isfinite(v) and 0.0 <= v <= 12.0 for v in fc_df[tname]))
                # Constant-zero preservation on Well 1 log_chlre (despite Well 0 = 3.5 before 3-day NaN barrier!)
                self.assertEqual(fc_df["log_chlre"], [0.0, 0.0, 0.0])
                # Distinct targets receive distinct forecasts (NOT target-0-only!)
                self.assertGreater(abs(fc_df["log_synwsp"][0] - fc_df["log_chlvu"][0]), 1e-3)

                # 2) Without explicit segment_id -> 3-day NaN barrier ALONE must still protect log_chlre == 0.0!
                df_hist_noseg = _MiniDataFrame({c: hist_2d[:, i] for i, c in enumerate(cols)})
                fc_noseg, _ = broker.predict_artifact(digest, df_hist_noseg, future=df_fut, spec=spec)
                self.assertEqual(fc_noseg["log_chlre"], [0.0, 0.0, 0.0])
                for tname in RUN4_TARGETS:
                    np.testing.assert_allclose(fc_noseg[tname], fc_df[tname], rtol=1e-6, atol=1e-6)

                # 3) Column dict + dict future
                col_dict = {c: hist_2d[:, i].tolist() for i, c in enumerate(cols)}
                fut_dict = {fc: fut_no_dil[:, i].tolist() for i, fc in enumerate(RUN4_FUTURE_COLS)}
                fc_dict, _ = broker.predict_artifact(digest, col_dict, future=fut_dict, spec=spec)
                for tname in RUN4_TARGETS:
                    np.testing.assert_allclose(fc_dict[tname], fc_df[tname], rtol=1e-6, atol=1e-6)

                # 4) List of record dicts + record future
                records = [{c: float(hist_2d[r, i]) for i, c in enumerate(cols)} for r in range(hist_2d.shape[0])]
                fut_records = [
                    {fc: float(fut_no_dil[k, i]) for i, fc in enumerate(RUN4_FUTURE_COLS)} for k in range(3)
                ]
                fc_rec, _ = broker.predict_artifact(digest, records, future=fut_records, spec=spec)
                for tname in RUN4_TARGETS:
                    np.testing.assert_allclose(fc_rec[tname], fc_df[tname], rtol=1e-6, atol=1e-6)

                # 5) Raw 2D ndarray (21 cols != 29) + ndarray future + spec
                fc_arr, _ = broker.predict_artifact(digest, hist_2d, future=fut_no_dil, spec=spec)
                for tname in RUN4_TARGETS:
                    np.testing.assert_allclose(fc_arr[tname], fc_df[tname], rtol=1e-6, atol=1e-6)

                # 6) Explicit payload dict with DataFrame + future DataFrame + tight bounds clipping
                tight_spec = {**spec, "bounds": {t: [0.0, 3.0] for t in RUN4_TARGETS}}
                fc_tight, _ = broker.predict_artifact(
                    digest, {"history_tail": df_hist, "future": df_fut}, spec=tight_spec
                )
                self.assertEqual(fc_tight["log_chlre"], [0.0, 0.0, 0.0])
                for tname in RUN4_TARGETS:
                    self.assertTrue(all(0.0 <= v <= 3.0 + 1e-12 for v in fc_tight[tname]))

                # 7) Missing & extra exogenous/future columns gracefully imputed (zero crash)
                partial_cols = [c for c in cols if c not in ("nitrogen_wc_pct", "phosphorus_wc_pct")]
                partial_df = _MiniDataFrame({
                    **{c: hist_2d[:, c_idx[c]] for c in partial_cols},
                    "extra_unknown_sensor": np.ones(hist_2d.shape[0]),
                })
                partial_fut = _MiniDataFrame({
                    "dilution_event": fut_with_dil[:, 0],
                    "extra_future_col": np.zeros(3),
                })
                fc_partial, _ = broker.predict_artifact(digest, partial_df, future=partial_fut, spec=spec)
                self.assertEqual(set(fc_partial.keys()), set(RUN4_TARGETS))
                self.assertEqual(fc_partial["log_chlre"], [0.0, 0.0, 0.0])

                # 7b) future=None and spec=None graceful handling (zero crash)
                fc_nofut, _ = broker.predict_artifact(digest, df_hist, future=None, spec=spec)
                self.assertEqual(set(fc_nofut.keys()), set(RUN4_TARGETS))
                self.assertEqual(fc_nofut["log_chlre"], [0.0, 0.0, 0.0])
                fc_nospec, _ = broker.predict_artifact(digest, df_hist, future=df_fut, spec=None)
                self.assertEqual(set(fc_nospec.keys()), set(RUN4_TARGETS))

                # 8) 3D batched histories (N=2, T=23, C=21) -> (2, 3, 5) with per-origin zero-well handling
                hist_b1 = hist_2d.copy()
                hist_b1[15:23, c_idx["log_chlre"]] = 4.0  # Origin 1 has inoculated log_chlre!
                hist_3d = np.stack([hist_2d, hist_b1], axis=0)
                fut_3d = np.stack([fut_no_dil, fut_with_dil], axis=0)
                pred_3d, _ = broker.predict_artifact(
                    digest,
                    {"history_tail": hist_3d, "future": fut_3d},
                    columns=cols,
                    future_columns=list(RUN4_FUTURE_COLS),
                    spec=spec,
                )
                self.assertEqual(pred_3d.shape, (2, 3, 5))
                np.testing.assert_array_equal(pred_3d[0, :, 1], [0.0, 0.0, 0.0])
                self.assertGreater(float(pred_3d[1, 0, 1]), 0.5)

                # 9) Backward compatibility: pre-built 44-col matrix + 18-col future with targets=["y"]
                prep_ref = sf.featurize_sequence_inference(
                    hist_2d,
                    future=fut_no_dil,
                    spec=spec,
                    feature_schema=fschema,
                    history_columns=cols,
                    future_columns=list(RUN4_FUTURE_COLS),
                    segment_id=seg_2d,
                    trained_targets=["y"],
                    trained_horizons=[1, 2, 3],
                    expected_input_cols=44,
                    expected_n_fut=18,
                    lookback=9,
                )
                prebuilt_mat = prep_ref["model_histories"][0][0]
                prebuilt_fut = prep_ref["model_futures"][0]
                self.assertEqual(prebuilt_mat.shape[1], 44)
                self.assertEqual(prebuilt_fut.shape, (3, 18))
                fc_prebuilt, _ = broker.predict_artifact(
                    digest,
                    {"history_tail": prebuilt_mat, "future": prebuilt_fut, "segment_id": prep_ref["model_segments"][0]},
                    spec={"targets": ["y"], "horizons": [1, 2, 3], "bounds": {"y": [0.0, 12.0]}},
                )
                self.assertEqual(list(fc_prebuilt.keys()), ["y"])
                np.testing.assert_allclose(fc_prebuilt["y"], fc_df["log_synwsp"], rtol=1e-6, atol=1e-6)

                # 10) Legacy Run #4 manifest (NO saved future_col_stats / exog_col_stats / sequence_feature_version)
                legacy_manifest = dict(art)
                legacy_fs = {
                    k: v
                    for k, v in dict(art["feature_schema"]).items()
                    if k
                    not in (
                        "sequence_feature_version",
                        "trained_targets",
                        "trained_horizons",
                        "expected_input_cols",
                        "exog_col_stats",
                        "exog_col_stats_by_task",
                        "future_col_stats",
                        "future_col_stats_by_task",
                    )
                }
                legacy_manifest["feature_schema"] = legacy_fs
                # Verify worker_main._predict_from_artifact handles exact legacy Run #4 manifest shape via py310
                legacy_art = broker.train_standalone(
                    name="run4_legacy_schema",
                    kind="sequence_forecaster",
                    trainer="timexer_revin",
                    train_data=payload,
                    feature_schema=legacy_fs,
                    config={"lookback": 9, "epochs": 2, "patience": 2, "d_model": 32, "n_heads": 2},
                    train_tasks=["microcosm.b1.control@2", "microcosm.b2.control@2"],
                    seed=1,
                )
                fc_leg, _ = broker.predict_artifact(legacy_art["digest"], df_hist, future=df_fut, spec=spec)
                self.assertEqual(set(fc_leg.keys()), set(RUN4_TARGETS))
                self.assertEqual(fc_leg["log_chlre"], [0.0, 0.0, 0.0])
            finally:
                broker.close()

    # ------------------------------------------------------------------
    # 2. Multivariate, role_semantic_exog, control_blind, prebuilt & guard tests
    # ------------------------------------------------------------------
    def test_03_multivariate_shared_exog_and_role_semantic_exog_builtin_seq(self) -> None:
        """Non-channel_independent multivariate + role_semantic_exog + control_blind + prebuilt compat."""

        it1 = _make_run4_microcosm_prefix_item("mc.m1@2", n_wells=5, seed=31)
        it2 = _make_run4_microcosm_prefix_item("mc.m2@2", n_wells=5, seed=32)

        # A) Multivariate (channel_independent=False) with shared_targets + shared_exog + shared_future_columns
        mv_payload, mv_ci, mv_schema = sf.build_sequence_train_payload(
            [it1, it2], feature_schema={"channel_independent": False}
        )
        self.assertFalse(mv_ci)
        self.assertEqual(mv_schema["shared_targets"], list(RUN4_TARGETS))
        self.assertEqual(mv_schema["shared_exog"], list(RUN4_SHARED_EXOG))
        self.assertEqual(mv_schema["shared_future_columns"], list(RUN4_FUTURE_COLS))
        self.assertEqual(mv_schema["expected_input_cols"], 21)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Force CPU builtin_seq (works even in non-torch ecologyrsi host env)
            train_arrays = {
                "history_0": mv_payload["tasks"]["mc.m1@2"]["values"],
                "history_1": mv_payload["tasks"]["mc.m2@2"]["values"],
                "future_0": mv_payload["tasks"]["mc.m1@2"]["fit_future"],
                "future_1": mv_payload["tasks"]["mc.m2@2"]["fit_future"],
                "segment_id_0": mv_payload["tasks"]["mc.m1@2"]["segment_id"],
                "segment_id_1": mv_payload["tasks"]["mc.m2@2"]["segment_id"],
            }
            saved = worker_main._save_standalone_artifact(
                "builtin_ridge_mlp",
                "sequence_forecaster",
                train_arrays,
                root / "mv_art",
                device="cpu",
                config={"lookback": 8},
                seed=0,
                spec=mv_payload["spec"],
            )
            manifest = {
                "kind": "sequence_forecaster",
                "trainer": "builtin_ridge_mlp",
                "config": saved["config"],
                "feature_schema": mv_schema,
            }
            # Shuffled columns + extra column + zero well on target 1
            cols = list(it1["columns"])
            c_idx = {c: i for i, c in enumerate(cols)}
            shuf_cols = list(reversed(cols))
            hist_raw = it1["values"][:23].copy()
            hist_raw[:12, c_idx["log_chlre"]] = 4.0
            hist_raw[12:15, :] = np.nan
            hist_raw[15:23, c_idx["log_chlre"]] = 0.0
            shuf_mat = np.column_stack([hist_raw[:, c_idx[c]] for c in shuf_cols])
            fut_mat = it1["fit_future"][18].copy()

            out_a, meta_a = worker_main._predict_from_artifact(
                Path(saved["weights_path"]),
                manifest,
                {"history_tail": shuf_mat, "future": fut_mat, "segment_id": it1["segment_id"][:23]},
                device="cpu",
                spec=it1["spec"],
                history_columns=shuf_cols,
                future_columns=list(RUN4_FUTURE_COLS),
            )
            self.assertEqual(meta_a["output_kind"], "forecasts")
            self.assertEqual(meta_a["targets"], list(RUN4_TARGETS))
            self.assertEqual(out_a["forecasts"].shape, (5, 3))
            np.testing.assert_array_equal(out_a["forecasts"][1], [0.0, 0.0, 0.0])

            # Backward-compat: pre-built aligned 21-col ndarray without history_columns
            out_pre, meta_pre = worker_main._predict_from_artifact(
                Path(saved["weights_path"]),
                manifest,
                {"history_tail": hist_raw, "future": fut_mat, "segment_id": it1["segment_id"][:23]},
                device="cpu",
                spec=it1["spec"],
            )
            self.assertEqual(meta_pre["output_kind"], "forecasts")
            np.testing.assert_allclose(out_pre["forecasts"], out_a["forecasts"], rtol=1e-10, atol=1e-10)

            # B) Cross-domain role_semantic_exog + role_semantic_future + control_blind=True
            cb_payload, cb_ci, cb_schema = sf.build_sequence_train_payload(
                [it1],
                feature_schema={"channel_independent": True, "role_semantic_exog": True, "control_blind": True},
            )
            self.assertTrue(cb_ci)
            self.assertTrue(cb_schema["role_semantic_exog"])
            self.assertTrue(cb_schema["role_semantic_future"])
            self.assertTrue(cb_schema["control_blind"])
            # V29: 1 target + 4 role_exog + 8 non-action future slots * 3 summaries (action stripped) = 29
            self.assertEqual(cb_schema["expected_input_cols"], 29)
            cb_arrays: dict[str, np.ndarray] = {}
            for i, h_i in enumerate(cb_payload["histories"]):
                cb_arrays[f"history_{i}"] = h_i
                cb_arrays[f"future_{i}"] = cb_payload["futures"][i]
                cb_arrays[f"segment_id_{i}"] = cb_payload["segment_ids"][i]
            saved_cb = worker_main._save_standalone_artifact(
                "builtin_ridge_mlp",
                "sequence_forecaster",
                cb_arrays,
                root / "cb_art",
                device="cpu",
                config={"lookback": 8, "control_blind": True},
                seed=0,
                spec=cb_payload["spec"],
            )
            cb_manifest = {
                "kind": "sequence_forecaster",
                "trainer": "builtin_ridge_mlp",
                "config": saved_cb["config"],
                "feature_schema": cb_schema,
            }
            fut_a = np.zeros((3, len(RUN4_FUTURE_COLS)), dtype=np.float64)
            fut_a[:, 6] = 22.0
            fut_b = fut_a.copy()
            fut_b[:, 0] = 1.0  # Perturb action column dilution_event
            out_cb_a, _ = worker_main._predict_from_artifact(
                Path(saved_cb["weights_path"]),
                cb_manifest,
                {"history_tail": hist_raw, "future": fut_a, "segment_id": it1["segment_id"][:23]},
                device="cpu",
                spec=it1["spec"],
                history_columns=cols,
                future_columns=list(RUN4_FUTURE_COLS),
            )
            out_cb_b, _ = worker_main._predict_from_artifact(
                Path(saved_cb["weights_path"]),
                cb_manifest,
                {"history_tail": hist_raw, "future": fut_b, "segment_id": it1["segment_id"][:23]},
                device="cpu",
                spec=it1["spec"],
                history_columns=cols,
                future_columns=list(RUN4_FUTURE_COLS),
            )
            # Exact control_blind invariance when future action changes!
            np.testing.assert_allclose(out_cb_a["forecasts"], out_cb_b["forecasts"], rtol=0.0, atol=1e-12)

    def test_04_select_artifact_forecasts_guard_and_standalone_worker_import(self) -> None:
        # Guard: single-target ["y"] output must NEVER silently map to target 0 of 5 requested targets
        with self.assertRaises(ValueError):
            worker_main._select_artifact_forecasts(
                np.array([[1.0, 2.0, 3.0]]),
                ["y"],
                [1, 2, 3],
                {"targets": list(RUN4_TARGETS), "horizons": [1, 2, 3]},
            )

        # Standalone import without ecogym package on PYTHONPATH (isolated model-python venv)
        cmd = [
            sys.executable,
            "-c",
            "import sys; sys.path = [p for p in sys.path if 'src' not in p]; "
            f"sys.path.insert(0, {str(_MODELS_DIR)!r}); "
            "import sequence_features, worker_main; "
            "assert sequence_features.SEQUENCE_FEATURE_VERSION >= 1; "
            "assert hasattr(worker_main, '_run_builtin_sequence_artifact')",
        ]
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        self.assertEqual(proc.returncode, 0, f"standalone worker import failed: {proc.stderr}")

    def test_05_host_probe_template_uses_direct_predict_artifact_and_postprocess(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Channel-independent sequence probe template
            ci_dir = root / "ci_tpl"
            evolver_mod.EvolverTools._render_artifact_probe_template(
                ci_dir,
                "a" * 64,
                "sequence_forecaster",
                "timexer",
                is_sequence=True,
                channel_independent=True,
                feature_schema={
                    "channel_independent": True,
                    "shared_exog": list(RUN4_SHARED_EXOG),
                    "role_semantic_future": True,
                    "future_tensor_mode": "horizon_3d",
                },
            )
            ci_code = (ci_dir / "predictor.py").read_text(encoding="utf-8")
            self.assertIn("ecogym_models.predict_artifact(", ci_code)
            self.assertIn("_apply_physical_postprocess(", ci_code)
            self.assertIn("nan_run >= 2", ci_code)

            # Multivariate sequence probe template
            mv_dir = root / "mv_tpl"
            evolver_mod.EvolverTools._render_artifact_probe_template(
                mv_dir,
                "b" * 64,
                "sequence_forecaster",
                "dlinear",
                is_sequence=True,
                channel_independent=False,
                feature_schema={
                    "channel_independent": False,
                    "shared_targets": list(RUN4_TARGETS),
                    "shared_exog": list(RUN4_SHARED_EXOG),
                },
            )
            mv_code = (mv_dir / "predictor.py").read_text(encoding="utf-8")
            self.assertIn("ecogym_models.predict_artifact(", mv_code)
            self.assertIn("_apply_physical_postprocess(", mv_code)
            self.assertIn("nan_run >= 2", mv_code)

            # Behavioral check: V22 sequence_feature_version=1 uses direct raw-DataFrame path
            # in 1 RPC call and latches _direct_mode=False when direct fails on origin 0.
            import types

            v22_dir = root / "ci_v22"
            evolver_mod.EvolverTools._render_artifact_probe_template(
                v22_dir,
                "c" * 64,
                "sequence_forecaster",
                "timexer_v22",
                is_sequence=True,
                channel_independent=True,
                feature_schema={
                    "sequence_feature_version": 1,
                    "channel_independent": True,
                },
            )
            v22_src = (v22_dir / "predictor.py").read_text(encoding="utf-8")
            class _SeriesCol:
                def __init__(self, vals: Any) -> None:
                    self._arr = np.asarray(vals, dtype=np.float64)

                def to_numpy(self, dtype: Any = None, copy: bool = False) -> np.ndarray:
                    out = np.asarray(self._arr, dtype=dtype)
                    return out.copy() if copy else out

            class _FrameWithSeries(_MiniDataFrame):
                def __getitem__(self, cols: Any) -> Any:
                    if isinstance(cols, (list, tuple)):
                        return _FrameWithSeries({c: self._data[c] for c in cols}, attrs=self.attrs)
                    return _SeriesCol(self._data[cols])

            df = _FrameWithSeries({"y": [1.0, 2.0, 3.0], "x": [0.5, 0.6, 0.7]})
            spec_1 = {"targets": ["y"], "horizons": [1, 2], "bounds": {"y": [0.0, 10.0]}}

            direct_calls: list[Any] = []
            stub_ok = types.ModuleType("ecogym_models")
            stub_ok.predict_artifact = lambda _d, payload, **_kw: (  # type: ignore[attr-defined]
                direct_calls.append(payload) or {"y": [-1.0, 5.0]}
            )
            ns_ok: dict[str, Any] = {}
            with mock.patch.dict(sys.modules, {"ecogym_models": stub_ok}):
                exec(compile(v22_src, "predictor.py", "exec"), ns_ok)
                pred_ok = ns_ok["Predictor"](spec_1)
                out_ok = pred_ok.forecast(df)
            self.assertEqual(len(direct_calls), 1)
            self.assertIs(direct_calls[0], df)
            self.assertEqual(out_ok["y"], [0.0, 5.0])  # bounds post-process clipped -1.0 -> 0.0

            # When direct fails on call 0, _direct_mode latches False so call 1 does not retry direct
            fb_calls: list[Any] = []

            def _fail_direct(_d: str, payload: Any, **_kw: Any) -> dict[str, list[float]]:
                fb_calls.append(payload)
                if not isinstance(payload, dict):
                    raise TypeError("legacy stub rejects raw DataFrame")
                return {"y": [3.0, 4.0]}

            stub_fb = types.ModuleType("ecogym_models")
            stub_fb.predict_artifact = _fail_direct  # type: ignore[attr-defined]
            ns_fb: dict[str, Any] = {}
            with mock.patch.dict(sys.modules, {"ecogym_models": stub_fb}):
                exec(compile(v22_src, "predictor.py", "exec"), ns_fb)
                pred_fb = ns_fb["Predictor"](spec_1)
                pred_fb.forecast(df)
                pred_fb.forecast(df)
            # Call 0: 1 failed direct + 1 fallback; Call 1: 0 direct + 1 fallback => 3 total (not 4)
            self.assertEqual(len(fb_calls), 3)
            self.assertIs(fb_calls[0], df)
            self.assertIsInstance(fb_calls[1], dict)
            self.assertIsInstance(fb_calls[2], dict)

    # ------------------------------------------------------------------
    # 3. [P1 Bug #2] judge.py model_tool RPC error telemetry + evolver surfacing
    # ------------------------------------------------------------------
    def test_06_judge_records_swallowed_model_tool_rpc_errors_and_evolver_surfaces(self) -> None:
        """Even when candidate catches all exceptions via try/except, judge + evolver surface RPC errors."""

        bench = _make_simple_bench()

        class _FailingBroker:
            def __init__(self) -> None:
                self.calls = 0

            def handle_judge_call(self, method: str, payload: Any, **kwargs: Any) -> dict[str, Any]:
                self.calls += 1
                idx = self.calls
                # Emit 7 distinct error messages plus repeats to verify deduplication and max-5 capping
                err_id = min(idx, 7) if idx <= 8 else 1
                return {
                    "ok": False,
                    "result": None,
                    "error": f"ValueError: history_tail has 20 columns, expected 29 (case #{err_id})",
                    "cache_hit": None,
                }

            def close_session(self, session_id: str) -> None:
                return None

        fake_broker = _FailingBroker()
        ctx = ModelToolsContext.from_config(
            ModelToolsConfig(model_tools_enabled=True, model_training_enabled=True),
            broker=fake_broker,
        )

        with tempfile.TemporaryDirectory() as tmp:
            prog_dir = Path(tmp) / "prog"
            prog_dir.mkdir()
            (prog_dir / "predictor.py").write_text(
                "import ecogym_models\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "    def fit(self, history, future=None):\n"
                "        return None\n"
                "    def forecast(self, history, future=None):\n"
                "        try:\n"
                "            ecogym_models.predict_artifact('deadbeef' * 8, history, spec=self.spec)\n"
                "        except Exception:\n"
                "            pass\n"
                "        return {\n"
                "            t: [float(history[t].iloc[-1])] * len(self.spec['horizons'])\n"
                "            for t in self.spec['targets']\n"
                "        }\n",
                encoding="utf-8",
            )
            runtime = discover_runtime()
            report, _eval = judge_mod.judge_program(
                bench,
                prog_dir,
                "calibration_uq",
                runtime,
                limits=judge_mod.Limits(fit_seconds=30.0, forecast_seconds=10.0, total_seconds=60.0),
                model_context=ctx,
                check_runtime_diagnostics=False,
            )

        # Predictor caught every exception -> status is ok and Python errors is empty
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["errors"], [])
        # Judge telemetry MUST still record exact count, bounded deduplicated list (<= 5), and last error!
        self.assertGreaterEqual(report["model_tool_error_count"], fake_broker.calls)
        self.assertGreater(report["model_tool_error_count"], 5)
        self.assertLessEqual(len(report["model_tool_errors"]), judge_mod.MAX_MODEL_TOOL_ERRORS)
        self.assertTrue(
            any("predict_artifact: ValueError: history_tail has 20 columns, expected 29" in e
                for e in report["model_tool_errors"])
        )
        self.assertIn("predict_artifact: ValueError:", report["last_model_tool_error"])

        # Evolver _screen_result surfaces RPC error count, list, and explicit warning even on status="ok"!
        screen_item = evolver_mod.EvolverTools._screen_result(
            "g3b_broken_bridge",
            {bench.task.id: report},
            {bench.task.id: {"status": "ok", "score": 0.0, "horizons": {1: 0.0, 2: 0.0}}},
        )
        self.assertEqual(screen_item["status"], "ok")
        self.assertEqual(screen_item["model_tool_error_count"], report["model_tool_error_count"])
        self.assertTrue(screen_item["model_tool_errors"])
        self.assertIn("model_tool_error_warning", screen_item)
        self.assertIn("history_tail has 20 columns, expected 29", screen_item["model_tool_error_warning"])

        # Healthy report with 0 RPC errors omits model_tool_errors cleanly
        ok_run = judge_mod.Run(
            predicted=np.zeros((2, 2, 1), dtype=np.float64),
            status="ok",
            errors=[],
            fit_seconds=0.1,
            seconds=0.2,
            stderr="",
        )
        ok_rep = judge_mod.report_of(bench, _eval, ok_run)
        self.assertEqual(ok_rep["model_tool_error_count"], 0)
        self.assertNotIn("model_tool_errors", ok_rep)
        self.assertNotIn("last_model_tool_error", ok_rep)

    # ------------------------------------------------------------------
    # 4. [Bug #3 Consumer] evolver.py by_check diagnostic aggregation & gate formatting
    # ------------------------------------------------------------------
    def test_07_evolver_diagnostic_by_check_aggregation_and_gate_hints(self) -> None:
        by_task = {
            "microcosm.b1.control@2": {
                "count": 1,
                "passed": False,
                "violation_rate": 0.1956,
                "by_check": {
                    "pre_clip_zero_inoculation": {
                        "violations": 18,
                        "total": 92,
                        "violation_rate": 0.195652,
                        "tasks": ["microcosm.b1.control@2"],
                    },
                    "pre_clip_bounds": {
                        "violations": 0,
                        "total": 400,
                        "violation_rate": 0.0,
                        "tasks": [],
                    },
                },
            },
            "microcosm.b2.control@2": {
                "count": 1,
                "passed": False,
                "violation_rate": 0.10,
                "by_check": {
                    "pre_clip_zero_inoculation": {
                        "violations": 8,
                        "total": 80,
                        "violation_rate": 0.10,
                        "tasks": ["microcosm.b2.control@2"],
                    },
                    "pre_clip_bounds": {
                        "violations": 0,
                        "total": 400,
                        "violation_rate": 0.0,
                        "tasks": [],
                    },
                },
            },
        }
        agg = evolver_mod._aggregate_diagnostic_summaries(by_task)
        assert agg is not None
        self.assertIn("by_check", agg)
        check_keys = list(agg["by_check"].keys())
        # Sorted descending by violation_rate
        self.assertEqual(check_keys, ["pre_clip_zero_inoculation", "pre_clip_bounds"])
        zi = agg["by_check"]["pre_clip_zero_inoculation"]
        self.assertEqual(zi["violations"], 26)
        self.assertEqual(zi["total"], 172)
        self.assertAlmostEqual(zi["violation_rate"], 26.0 / 172.0, places=5)
        self.assertEqual(zi["tasks"], ["microcosm.b1.control@2", "microcosm.b2.control@2"])
        self.assertEqual(agg["by_check"]["pre_clip_bounds"]["violations"], 0)

        clause, hint, tag = evolver_mod._format_diagnostic_by_check(agg)
        self.assertIn("pre_clip_zero_inoculation=15.1%", clause)
        self.assertIn("pre_clip_bounds=0.0%", clause)
        self.assertIn("pre_clip_zero_inoculation", hint)
        self.assertIn("NaN", hint)
        self.assertIn("values[np.isfinite(values)]", hint)
        self.assertNotIn("pre_clip_bounds", hint)
        self.assertIn("pre_clip_zero_inoculation", tag)

        # Bounds-only failure -> targeted clipping hint (no zero-inoculation confusion)
        bounds_agg = {
            "tasks": 1,
            "passed": False,
            "max_violation_rate": 0.125,
            "by_check": {
                "pre_clip_bounds": {"violations": 5, "total": 40, "violation_rate": 0.125, "tasks": ["t1"]},
                "pre_clip_zero_inoculation": {"violations": 0, "total": 40, "violation_rate": 0.0, "tasks": []},
            },
        }
        b_clause, b_hint, _ = evolver_mod._format_diagnostic_by_check(bounds_agg)
        self.assertIn("pre_clip_bounds=12.5%", b_clause)
        self.assertIn("spec['bounds']", b_hint)
        self.assertNotIn("zero_inoculation", b_hint)

        # Legacy summary without by_check -> safe graceful fallback
        legacy_agg = evolver_mod._aggregate_diagnostic_summaries(
            {"t1": {"count": 1, "passed": False, "violation_rate": 0.25}}
        )
        assert legacy_agg is not None
        self.assertNotIn("by_check", legacy_agg)
        l_clause, l_hint, l_tag = evolver_mod._format_diagnostic_by_check(legacy_agg)
        self.assertEqual(l_clause, "")
        self.assertEqual(l_tag, "")
        self.assertTrue(len(l_hint) > 0)

    def test_08_check_candidate_surfaces_model_tool_errors_and_by_check_diagnostics(self) -> None:
        """End-to-end EvolverTools.check_candidate surfaces both Bug #2 RPC errors and Bug #3 by_check breakdown."""

        bench = _make_simple_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = seed_harness()
            (root / "work" / "candidates").mkdir(parents=True, exist_ok=True)
            (root / "work" / "proposals").mkdir(parents=True, exist_ok=True)
            (root / "work" / "variants").mkdir(parents=True, exist_ok=True)
            evolver_mod.copy_tree(inc.root, root / "work" / "candidates" / "a")
            # Modify template slightly so template_changed is True
            tpl_pred = root / "work" / "candidates" / "a" / "template" / "predictor.py"
            tpl_pred.write_text(tpl_pred.read_text(encoding="utf-8") + "\n# minor probe edit\n", encoding="utf-8")
            (root / "work" / "proposals" / "a.md").write_text(
                "# Proposal a\n\n## Hypothesis\nTest diagnostic and RPC telemetry surfacing.\n",
                encoding="utf-8",
            )
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(model_tools_enabled=True, model_training_enabled=True),
                artifacts=ArtifactStore(root / "arts"),
            )
            tools = evolver_mod.EvolverTools(
                root=root,
                incumbent=inc,
                names=("a",),
                tag="v22seqtest",
                smoke=bench,
                others=[],
                runtime=discover_runtime(),
                limits=judge_mod.Limits(fit_seconds=20.0, forecast_seconds=5.0, total_seconds=40.0),
                forbidden=(),
                deadline=clock.now() + 3600.0,
                usage=dict,
                event=lambda *_: None,
                generation=2,
                workers=2,
                suite_gates=SuiteGates(max_diagnostic_violation_rate=0.05),
                model_context=ctx,
            )
            fake_report = {
                "stage": "calibration_uq",
                "status": "ok",
                "score": 0.12,
                "coverage": 1.0,
                "fit_seconds": 0.1,
                "seconds": 0.5,
                "python_seconds": 0.2,
                "model_tool_seconds": 0.3,
                "model_cache_hits": 0,
                "model_cache_misses": 0,
                "model_tool_error_count": 12,
                "model_tool_errors": ["predict_artifact: ValueError: history_tail has 20 columns, expected 29"],
                "last_model_tool_error": "predict_artifact: ValueError: history_tail has 20 columns, expected 29",
                "errors": [],
                "stderr": "",
                "cells": [{"cell": "y0@1", "skill": 0.12}],
                "diagnostics": {
                    "count": 1,
                    "passed": False,
                    "violation_rate": 0.1956,
                    "diagnostic_status": "ok",
                    "by_check": {
                        "pre_clip_zero_inoculation": {
                            "violations": 18,
                            "total": 92,
                            "violation_rate": 0.195652,
                            "tasks": [bench.task.id],
                        },
                        "pre_clip_bounds": {
                            "violations": 0,
                            "total": 400,
                            "violation_rate": 0.0,
                            "tasks": [],
                        },
                    },
                },
            }
            fake_ref = {
                bench.task.id: {
                    "status": "ok",
                    "score": 0.0,
                    "coverage": 1.0,
                    "horizons": {1: 0.0, 2: 0.0},
                    "diagnostics": {"count": 1, "passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"},
                }
            }
            with (
                mock.patch.object(tools, "_judge_template", return_value={bench.task.id: fake_report}),
                mock.patch.object(tools, "incumbent_smoke", return_value=fake_ref),
                mock.patch.object(tools, "model_problem", return_value=""),
            ):
                chk = tools.check_candidate("a")

            self.assertFalse(chk["ok"])
            self.assertEqual(chk["smoke"]["model_tool_error_count"], 12)
            self.assertIn(
                "predict_artifact: ValueError: history_tail has 20 columns, expected 29",
                chk["smoke"]["model_tool_errors"],
            )
            self.assertTrue(
                any("模型工具 RPC 错误警告" in w and "12 次" in w for w in chk.get("warnings") or ()),
                f"expected RPC error warning in {chk.get('warnings')}",
            )
            diag_probs = [p for p in (chk.get("problems") or ()) if "pre_clip_zero_inoculation=19.6%" in p]
            self.assertTrue(diag_probs, f"expected by_check breakdown in problems: {chk.get('problems')}")
            self.assertIn("pre_clip_bounds=0.0%", diag_probs[0])
            self.assertIn("NaN", diag_probs[0])

    @unittest.skipUnless(
        _safe_is_file(_PY310_TORCH_EXE),
        "requires py310 PyTorch environment for full judge_program -> client_shim -> broker -> worker round-trip",
    )
    def test_09_end_to_end_sandboxed_predictor_calls_direct_timexer_predict_artifact(self) -> None:
        """Sandboxed predictor calls ecogym_models.predict_artifact(digest, history, future=..., spec=spec) live."""

        bench = _make_simple_bench()
        prefix = judge_mod.calibration_fit_prefix_data(bench)
        payload, ci, fschema = sf.build_sequence_train_payload([prefix])
        self.assertTrue(ci)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = ArtifactStore(root / "arts")
            cache = broker_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(
                device="cpu", cache=cache, artifacts=store, python_executable=_PY310_TORCH_EXE
            )
            try:
                art = broker.train_standalone(
                    name="e2e_timexer",
                    kind="sequence_forecaster",
                    trainer="timexer_revin",
                    train_data=payload,
                    feature_schema=fschema,
                    config={"lookback": 8, "epochs": 2, "patience": 2, "d_model": 32, "n_heads": 2},
                    train_tasks=[bench.task.id],
                    seed=0,
                )
                digest = art["digest"]
                ctx = ModelToolsContext.from_config(
                    ModelToolsConfig(model_tools_enabled=True, model_training_enabled=True),
                    artifacts=store,
                    broker=broker,
                )
                prog_dir = root / "prog_e2e"
                prog_dir.mkdir()
                (prog_dir / "predictor.py").write_text(
                    "import ecogym_models\n"
                    f"DIGEST = {digest!r}\n"
                    "class Predictor:\n"
                    "    def __init__(self, spec):\n"
                    "        self.spec = spec\n"
                    "    def fit(self, history, future=None):\n"
                    "        return None\n"
                    "    def forecast(self, history, future=None):\n"
                    "        return ecogym_models.predict_artifact(DIGEST, history, future=future, spec=self.spec)\n",
                    encoding="utf-8",
                )
                report, _ev = judge_mod.judge_program(
                    bench,
                    prog_dir,
                    "calibration_uq",
                    discover_runtime(),
                    limits=judge_mod.Limits(fit_seconds=30.0, forecast_seconds=15.0, total_seconds=90.0),
                    model_context=ctx,
                    check_runtime_diagnostics=False,
                )
                self.assertEqual(report["status"], "ok", f"unexpected report: {report}")
                self.assertEqual(report["coverage"], 1.0)
                self.assertEqual(report["errors"], [])
                self.assertEqual(report["model_tool_error_count"], 0)
                self.assertNotIn("model_tool_errors", report)
                self.assertGreater(report["model_cache_misses"] + report["model_cache_hits"], 0)
            finally:
                broker.close()

    def test_10_partitioned_sequence_artifact_raw_dataframe_dispatch(self) -> None:
        """Partitioned built-in sequence artifact (mixed step & horizon grids) routes by spec before featurizing."""

        it_daily = _make_run4_microcosm_prefix_item("mc.daily@2", n_wells=5, seed=51)
        it_hourly = _make_run4_microcosm_prefix_item("gh.hourly@1", n_wells=5, seed=52)
        it_hourly["step"] = "1h"
        it_hourly["spec"] = {**it_hourly["spec"], "step": "1h", "horizons": [1, 2], "season_steps": 1}

        payload, ci, fschema = sf.build_sequence_train_payload(
            [it_daily, it_hourly], feature_schema={"channel_independent": True}
        )
        self.assertTrue(ci)
        train_arrays: dict[str, np.ndarray] = {}
        for i, h_i in enumerate(payload["histories"]):
            train_arrays[f"history_{i}"] = h_i
            train_arrays[f"future_{i}"] = payload["futures"][i]
            train_arrays[f"segment_id_{i}"] = payload["segment_ids"][i]

        with tempfile.TemporaryDirectory() as tmp:
            saved = worker_main._save_standalone_artifact(
                "builtin_ridge_mlp",
                "sequence_forecaster",
                train_arrays,
                Path(tmp) / "part_art",
                device="cpu",
                config={"lookback": 8},
                seed=0,
                spec=payload["spec"],
            )
            self.assertTrue(saved["config"].get("partitioned"))
            manifest = {
                "kind": "sequence_forecaster",
                "trainer": "builtin_ridge_mlp",
                "config": saved["config"],
                "feature_schema": fschema,
            }
            cols = it_daily["columns"]
            hist_d = it_daily["values"][:23].copy()
            hist_d[15:23, 1] = 0.0  # uninoculated log_chlre on active well
            fut_d = it_daily["fit_future"][18].copy()

            out_d, meta_d = worker_main._predict_from_artifact(
                Path(saved["weights_path"]),
                manifest,
                {"history_tail": hist_d, "future": fut_d, "segment_id": it_daily["segment_id"][:23]},
                device="cpu",
                spec=it_daily["spec"],
                history_columns=cols,
                future_columns=list(RUN4_FUTURE_COLS),
            )
            self.assertEqual(meta_d["horizons"], [1, 2, 3])
            self.assertEqual(meta_d["targets"], list(RUN4_TARGETS))
            self.assertEqual(out_d["forecasts"].shape, (5, 3))
            np.testing.assert_array_equal(out_d["forecasts"][1], [0.0, 0.0, 0.0])

            out_h, meta_h = worker_main._predict_from_artifact(
                Path(saved["weights_path"]),
                manifest,
                {"history_tail": hist_d, "future": fut_d[:2], "segment_id": it_daily["segment_id"][:23]},
                device="cpu",
                spec=it_hourly["spec"],
                history_columns=cols,
                future_columns=list(RUN4_FUTURE_COLS),
            )
            self.assertEqual(meta_h["horizons"], [1, 2])
            self.assertEqual(meta_h["targets"], list(RUN4_TARGETS))
            self.assertEqual(out_h["forecasts"].shape, (5, 2))
            np.testing.assert_array_equal(out_h["forecasts"][1], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
