"""Generalization unit tests for outer-loop evolution modules (P0+P1+P2).

Covers:
- TabFM probe template zero-gate removal & known-future covariate wiring (`evolver.py`)
- Structured MCP tools `search_hf_hub` & `search_pypi` on `EvolverTools` & discovery (`evolver.py`)
- Unified single-source-of-truth probe gating via `evaluate_probe_gate` (`evolver.py`)
- Unbiased out-of-sample `blend_uq_gain` ranking/gating (`evolver.py`, `experience.py`)
- General step parsing, dynamic context/lags, explicit `segment_id`, and `canonical_role` (`evolver.py`, `atlas.py`)
- Black-box runtime future-sensitivity check & identifier obfuscation invariance (`evolver.py`)
- VOI paired-UCB auto-fast-track & consistent zero-progress timeout retries (`loop.py`)
- Objective structured experiment ledger & retired keyword regexes (`experience.py`, `evidence.py`)
- Affine-invariant behavioral distance & scale-adaptive drop floors (`pareto.py`)
- Zero domain / historical-template leak guard across all 7 owned evolution files
"""

from __future__ import annotations

import importlib.util
import itertools
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes import search as episodes_search
from ecogym.episodes.agent import Session
from ecogym.episodes.judge import Limits, Run
from ecogym.episodes.workspace import LOCAL_STAGE
from ecogym.evaluation.harness import Bench, Evaluation, StageData
from ecogym.evaluation.suite import SuiteGates
from ecogym.evolution.atlas import (
    _SAFE_DISCOVERY_ACRONYMS,
    _fmt_gap,
    _is_diurnal_cycle,
    build_data_atlas,
    discovery_forbidden_terms,
)
from ecogym.evolution.evidence import _STATIC_WARN_MECHANISMS, _format_training_diagnostics
from ecogym.evolution.evolver import (
    FAST_SCREEN_PROBE_SAMPLE_SIZE,
    EvolverSettings,
    EvolverTools,
    _canonical_role_bucket,
    _discover_methods,
    _discovery_bottleneck_hint,
    _dynamic_context_length,
    _dynamic_lag_offsets,
    _is_transient_probe_summary,
    canonical_role,
    probe_future_sensitivity_warnings,
    template_warnings,
)
from ecogym.evolution.experience import (
    MECHANISM_LABELS,
    MECHANISM_TAXONOMY,
    MECHANISM_TO_DIM,
    build_attribution_records,
    build_experience_playbook,
    extract_change_profile,
    render_attribution_ledger,
    render_trial_journal,
)
from ecogym.evolution.loop import (
    AUTO_FAST_TRACK_FALLBACK_KEEP,
    AUTO_FAST_TRACK_MIN_KEEP,
    Evolution,
    EvolveConfig,
    Snapshot,
    _auto_fast_track_status,
    _recent_template_attribution_voi,
)
from ecogym.evolution.pareto import (
    ArchivePoint,
    behavior_distance,
    build_island_table,
    build_structural_directives,
    prediction_rms_distance,
    relative_drop_floor,
)
from ecogym.harness import resolve
from ecogym.kernel import clock
from ecogym.task.spec import Cell, GateSpec, ProtocolSpec, Target, TaskSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
EVOLUTION_DIR = REPO_ROOT / "src" / "ecogym" / "evolution"


class _MiniSeries:
    def __init__(self, values: np.ndarray) -> None:
        self._arr = np.asarray(values, dtype=np.float64)

    def to_numpy(self, dtype=np.float64, copy: bool = False) -> np.ndarray:
        return np.array(self._arr, dtype=dtype, copy=copy)


class _MiniDatetimeIndex:
    def __init__(self, start_iso: str, periods: int, step_seconds: int) -> None:
        base = np.datetime64(start_iso, "s")
        self._arr = base + np.arange(periods, dtype=np.int64) * np.timedelta64(step_seconds, "s")
        self.dtype = self._arr.dtype
        self.tz = None

    def to_numpy(self, dtype="datetime64[s]") -> np.ndarray:
        return self._arr.astype(dtype)


class _MiniIloc:
    def __init__(self, frame: _MiniFrame) -> None:
        self._frame = frame

    def __getitem__(self, slc):
        new_cols = {k: v[slc] for k, v in self._frame._data.items()}
        new_idx = None
        if self._frame.index is not None:
            sub = self._frame.index._arr[slc]
            new_idx = SimpleNamespace(
                dtype=sub.dtype,
                tz=None,
                to_numpy=lambda dtype="datetime64[s]", _s=sub: _s.astype(dtype),
            )
        return _MiniFrame(new_cols, index=new_idx)


class _MiniFrame:
    """Zero-dependency pandas-compatible DataFrame stand-in for host unit tests."""

    def __init__(self, data: dict[str, np.ndarray | list[float]], index=None) -> None:
        self._data = {k: np.asarray(v, dtype=np.float64).copy() for k, v in data.items()}
        self.columns = list(self._data.keys())
        self.index = index
        self.iloc = _MiniIloc(self)

    def __len__(self) -> int:
        if not self._data:
            return 0
        return int(next(iter(self._data.values())).shape[0])

    def __getitem__(self, col: str) -> _MiniSeries:
        return _MiniSeries(self._data[col])

    def to_numpy(self, dtype=np.float64, copy: bool = False) -> np.ndarray:
        if not self._data:
            return np.empty((0, 0), dtype=dtype)
        mat = np.column_stack([self._data[c] for c in self.columns])
        return np.array(mat, dtype=dtype, copy=copy)


def _synthetic_v2_bench(
    *,
    task_id: str = "synth.g1.ctrl@1",
    step: str = "1h",
    season_steps: int = 24,
    n_rows: int = 600,
    horizons: tuple[int, ...] = (1, 3),
    seed: int = 7,
) -> Bench:
    rng = np.random.default_rng(seed)
    t = np.arange(1_000_000, 1_000_000 + n_rows, dtype=np.int64)
    ctrl = rng.normal(0.0, 1.0, n_rows)
    y = 10.0 + 0.5 * np.sin(2.0 * np.pi * t / max(2, season_steps)) + 0.4 * ctrl + rng.normal(0.0, 0.2, n_rows)
    specs = {
        "y": ColumnSpec(name="y", role="state", unit="u"),
        "u_ctrl": ColumnSpec(name="u_ctrl", role="action", unit="u"),
    }
    ds_name = task_id.split(".")[1] if "." in task_id else "synth_ds"
    # Note: pre-merge Frame.build validates step in STEPS; if step is non-legacy, build then tag step cleanly
    try:
        frame = Frame.build(ds_name, step, [("ep1", t, {"y": y, "u_ctrl": ctrl})], specs)
    except ValueError:
        base_f = Frame.build(ds_name, "1h", [("ep1", t, {"y": y, "u_ctrl": ctrl})], specs)
        frame = Frame(
            dataset=base_f.dataset,
            step=step,
            time=base_f.time,
            episode=base_f.episode,
            episode_ids=base_f.episode_ids,
            columns=base_f.columns,
            specs=base_f.specs,
            digest=base_f.digest,
        )
    task = TaskSpec(
        id=task_id,
        title="Synthetic control benchmark",
        dataset=ds_name,
        episodes=("ep1",),
        targets=(Target(name="y", weight=1.0),),
        horizons=horizons,
        history_steps=max(8, min(24, season_steps)),
        history_scope="partition",
        exogenous_roles=("action",),
        known_future_roles=("action",),
        fill_age={"action": 2},
        min_coverage=0.2,
        block_steps=max(4, min(24, season_steps)),
        season_steps=season_steps,
        periods=(season_steps,) if season_steps > 1 else (),
        baselines=("persistence",),
        tie_tolerance=1e-12,
        protocol=ProtocolSpec(min_fit_origins=10, min_fit_blocks=3, min_uq_rows=10, min_uq_blocks=2),
        gates=GateSpec(resamples=50),
    )
    return Bench(task, frame, optimization=["ep1"])


def _make_mock_eval(
    predicted: np.ndarray,
    observed: np.ndarray,
    *,
    baseline: np.ndarray | None = None,
    stage_name: str = LOCAL_STAGE,
) -> Evaluation:
    base = np.zeros_like(observed) if baseline is None else baseline
    n_cells, n_orig = observed.shape
    cells = tuple(Cell(target="y", horizon=i + 1) for i in range(n_cells))
    origins = SimpleNamespace(size=n_orig, time=np.arange(n_orig, dtype=np.int64))
    stage = StageData(
        name=stage_name,
        origins=origins,  # type: ignore[arg-type]
        cells=cells,
        observed=observed.astype(np.float64),
        baseline=base.astype(np.float64),
        blocks=np.arange(n_orig, dtype=np.int64),
        scales=np.ones(n_cells, dtype=np.float64),
        weights=np.ones(n_cells, dtype=np.float64) / max(1, n_cells),
    )
    return Evaluation(
        genome=SimpleNamespace(id="mock"),  # type: ignore[arg-type]
        stage=stage,
        predicted=predicted.astype(np.float64),
        clipped=np.zeros(n_cells, dtype=np.int64),
    )


class TestEvolverPretrainedProbeAndFutureWiring(unittest.TestCase):
    def test_tabfm_probe_removes_zero_gate_and_wires_future_into_fit_and_forecast(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = Path(tmp) / "probe_tabfm"
            EvolverTools._render_pretrained_probe_template(tpl_dir, "tabpfn_v2", {})
            src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")

            # No extinct-species zero-gating or microcosm comments
            self.assertNotIn("extinct", src.lower())
            self.assertNotIn("zero-gated", src.lower())
            self.assertNotIn("periodic dilution", src.lower())
            self.assertIn("def fit(self, history, future=None):", src)
            self.assertIn("def forecast(self, history, future=None):", src)

            # Execute generated Predictor with a mock ecogym_models module
            fitted_calls: list[tuple[np.ndarray, np.ndarray]] = []
            pred_calls: list[np.ndarray] = []

            fake_em = types.ModuleType("ecogym_models")

            def _fit_tabular(model_id, X, y, config=None, seed=0):
                _ = (model_id, config, seed)
                fitted_calls.append((np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)))
                # Simple linear slope on the last feature column (a known-future feature)
                return {"last_col_w": 0.5}

            def _predict_tabular(handle, X):
                arr = np.asarray(X, dtype=np.float64)
                pred_calls.append(arr)
                return handle["last_col_w"] * np.nan_to_num(arr[:, -1], nan=0.0) + 0.25

            fake_em.fit_tabular = _fit_tabular  # type: ignore[attr-defined]
            fake_em.predict_tabular = _predict_tabular  # type: ignore[attr-defined]

            mod_spec = importlib.util.spec_from_file_location("gen_tabfm_probe", tpl_dir / "predictor.py")
            assert mod_spec is not None and mod_spec.loader is not None
            mod = importlib.util.module_from_spec(mod_spec)
            with patch.dict(sys.modules, {"ecogym_models": fake_em}):
                mod_spec.loader.exec_module(mod)

                n_rows = 40
                spec = {
                    "targets": ["y"],
                    "horizons": [1, 2],
                    "season_steps": 8,
                    "bounds": {"y": [0.0, None]},
                    "known_future_columns": ["u_ctrl"],
                    "future_pairings": {"u_ctrl": "u_ctrl"},
                }
                rng = np.random.default_rng(11)
                y_vals = np.linspace(0.0, 5.0, n_rows)
                # Include a zero-start row at the end to prove zero-start is NOT clamped to 0.0
                y_vals[-1] = 0.0
                hist = _MiniFrame({
                    "y": y_vals,
                    "u_ctrl": rng.normal(0.0, 1.0, n_rows),
                })
                fit_future = {"u_ctrl": rng.normal(0.0, 1.0, (n_rows, 2))}

                predictor = mod.Predictor(spec)
                predictor.fit(hist, future=fit_future)
                self.assertEqual(len(fitted_calls), 1)
                self.assertEqual(predictor.future_cols, ["u_ctrl"])

                fut_low = _MiniFrame({"u_ctrl": [0.0, 0.0]})
                fut_high = _MiniFrame({"u_ctrl": [4.0, 4.0]})
                out_low = predictor.forecast(hist, future=fut_low)
                out_high = predictor.forecast(hist, future=fut_high)

                # Zero-start row was NOT zero-clamped (predicted non-zero delta!)
                self.assertGreater(out_high["y"][0], 0.0)
                # Perturbing known-future covariates changes predictions
                self.assertNotAlmostEqual(out_low["y"][0], out_high["y"][0], places=6)


class TestStructuredRegistrySearchTools(unittest.TestCase):
    def _make_tools(self, root: Path, *, web_search: bool = False, acquire: bool = False) -> EvolverTools:
        bench = _synthetic_v2_bench()
        inc = resolve("seed")
        mctx = (
            SimpleNamespace(
                enabled=True,
                config=SimpleNamespace(
                    model_pretrained_enabled=False,
                    model_training_enabled=False,
                    model_acquire_enabled=acquire,
                ),
            )
            if acquire
            else None
        )
        return EvolverTools(
            root=root,
            incumbent=inc,
            names=("a",),
            tag="t",
            smoke=bench,
            runtime=None,  # type: ignore[arg-type]
            limits=Limits(),
            forbidden=(),
            deadline=clock.now() + 300,
            usage=dict,
            event=lambda _k, _b: None,
            generation=1,
            model_context=mctx,
            model_acquire_enabled=acquire if acquire else None,
            web_search=web_search,
        )

    def test_catalog_exposes_structured_hf_and_pypi_tools_when_enabled_and_delegates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t_off = self._make_tools(root / "off", web_search=False, acquire=False)
            names_off = {t.name for t in t_off.catalog()}
            self.assertNotIn("search_hf_hub", names_off)
            self.assertNotIn("search_pypi", names_off)

            t_ws = self._make_tools(root / "ws", web_search=True, acquire=False)
            cat_ws = {t.name: t for t in t_ws.catalog()}
            self.assertIn("search_hf_hub", cat_ws)
            self.assertIn("search_pypi", cat_ws)

            t_acq = self._make_tools(root / "acq", web_search=False, acquire=True)
            cat_acq = {t.name: t for t in t_acq.catalog()}
            self.assertIn("search_hf_hub", cat_acq)
            self.assertIn("search_pypi", cat_acq)

            # Descriptions must not hardcode specific model names or domain vocab
            for tname in ("search_hf_hub", "search_pypi"):
                desc = cat_acq[tname].description.lower()
                for forbidden_word in ("chronos", "timesfm", "tabpfn", "greenhouse", "microcosm"):
                    self.assertNotIn(forbidden_word, desc)

            fake_hf = Mock(return_value=[
                episodes_search.SearchResult(
                    url="https://huggingface.co/org/demo-model",
                    title="org/demo-model",
                    snippet="downloads=100",
                    backend="huggingface",
                )
            ])
            fake_pypi = Mock(return_value=[
                episodes_search.SearchResult(
                    url="https://pypi.org/project/demo-pkg/",
                    title="demo-pkg 1.2.3",
                    snippet="Demo package",
                    backend="pypi",
                )
            ])
            with (
                patch.object(episodes_search, "search_hf_hub", fake_hf, create=True),
                patch.object(episodes_search, "search_pypi", fake_pypi, create=True),
            ):
                hf_res = cat_acq["search_hf_hub"].handler(
                    query="time series", pipeline_tag="time-series-forecasting", limit=3
                )
                pypi_res = cat_acq["search_pypi"].handler(package_name="demo-pkg", limit=2)

            fake_hf.assert_called_once_with(
                query="time series",
                pipeline_tag="time-series-forecasting",
                repo_id="",
                limit=3,
                timeout=10.0,
                proxy=None,
            )
            fake_pypi.assert_called_once_with(
                package_name="demo-pkg",
                query="",
                limit=2,
                timeout=10.0,
                proxy=None,
            )
            self.assertEqual(hf_res["count"], 1)
            self.assertEqual(hf_res["results"][0]["url"], "https://huggingface.co/org/demo-model")
            self.assertEqual(pypi_res["count"], 1)
            self.assertEqual(pypi_res["results"][0]["title"], "demo-pkg 1.2.3")

    def test_discovery_attaches_hf_and_pypi_tools_when_mode_b_acquire_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            traj = root / "traj"
            traj.mkdir()
            bench = _synthetic_v2_bench()
            seen_tools: list[set[str]] = []

            def fake_agent(**kwargs):
                seen_tools.append({t.name for t in kwargs["tools"]})
                return Session("finished", 0, False, 1, 10, 10, 0, 0, 0, 0, "done", {}, {})

            mctx = SimpleNamespace(
                enabled=True,
                config=SimpleNamespace(
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    model_acquire_enabled=True,
                ),
            )
            with (
                patch("ecogym.evolution.evolver.make_gateway", return_value=Mock()),
                patch("ecogym.evolution.evolver.run_agent", side_effect=fake_agent),
            ):
                _discover_methods(
                    root=root / "disc_mb",
                    trajectory=traj,
                    runtime=None,  # type: ignore[arg-type]
                    settings=EvolverSettings(minutes=4, tokens=400),
                    tasks=[bench.task],
                    benches={bench.task.id: bench},
                    limits=Limits(),
                    started=clock.now(),
                    cancel=None,
                    observe_search=Mock(),
                    model_context=mctx,
                )
            self.assertEqual(len(seen_tools), 1)
            self.assertTrue({"record_discovery", "search_hf_hub", "search_pypi"}.issubset(seen_tools[0]))


class TestUnifiedProbeGatingAndUnbiasedBlend(unittest.TestCase):
    def test_naive_probe_floor_removed_and_evaluate_probe_gate_is_single_source_of_truth(self) -> None:
        self.assertFalse(hasattr(EvolverTools, "_naive_incumbent_probe_floor"))
        self.assertEqual(FAST_SCREEN_PROBE_SAMPLE_SIZE, 16)
        self.assertTrue(
            _is_transient_probe_summary(
                {"probe_status": "error", "failed_probes": ["probe_budget_expired"]}
            )
        )
        self.assertFalse(_is_transient_probe_summary({"probe_status": "ok", "probe_pass_rate": 0.9}))

        # Verify screen_templates uses suite_gates directly without ad-hoc +/- 0.05 overrides
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = _synthetic_v2_bench()
            inc = resolve("seed")
            gates = SuiteGates(
                min_delta=0.005,
                confidence=0.95,
                task_cap=0.05,
                require_probes=True,
                min_probe_pass_rate=0.80,
                probe_regression_tol=0.02,
            )
            tools = EvolverTools(
                root=root,
                incumbent=inc,
                names=("a",),
                tag="t",
                smoke=bench,
                runtime=None,  # type: ignore[arg-type]
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 300,
                usage=dict,
                event=lambda _k, _b: None,
                generation=1,
                suite_gates=gates,
                incumbent_episode_probe_rate=0.95,
            )
            vdir = tools.work / "variants" / "v1"
            vdir.mkdir(parents=True)
            (vdir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")

            # V31 Pillar 1: On naive seed (score=0.0), screen uses floor-only minus SCREEN_PROBE_JITTER_TOL (0.10):
            # required_screen = max(0.50, 0.80 - 0.10) = 0.70, so 0.78 passes screen without false blocking!
            ref_report_naive = {
                bench.task.id: {
                    "status": "ok",
                    "score": 0.0,
                    "coverage": 1.0,
                    "cells": [],
                    "probes": {"probe_status": "ok", "probe_pass_rate": 0.85, "probe_passed": False},
                }
            }
            cand_report_78 = {
                bench.task.id: {
                    "status": "ok",
                    "score": 0.05,
                    "coverage": 1.0,
                    "cells": [],
                    "probes": {
                        "probe_status": "failed",
                        "probe_pass_rate": 0.78,
                        "probe_passed": False,
                        "failed_probes": ["ctrl_sign"],
                    },
                }
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=ref_report_naive),
                patch.object(tools, "_judge_template", return_value=cand_report_78),
                patch.object(tools, "_judge_template_pre", return_value={}),
            ):
                out_naive = tools.screen_templates(["v1"], scope="fast")
            self.assertNotIn("probe_warning", out_naive["variants"][0])

            # On a non-naive incumbent (score=0.25, probe=0.85), evaluate_probe_gate applies non-regression
            # minus SCREEN_PROBE_JITTER_TOL=0.10: max(0.80, 0.85 - 0.02) - 0.10 = 73.0%!
            ref_report_strong = {
                bench.task.id: {
                    "status": "ok",
                    "score": 0.25,
                    "coverage": 1.0,
                    "cells": [],
                    "probes": {"probe_status": "ok", "probe_pass_rate": 0.85, "probe_passed": True},
                }
            }
            cand_report_70 = {
                bench.task.id: {
                    "status": "ok",
                    "score": 0.28,
                    "coverage": 1.0,
                    "cells": [],
                    "probes": {
                        "probe_status": "failed",
                        "probe_pass_rate": 0.70,
                        "probe_passed": False,
                        "failed_probes": ["ctrl_sign"],
                    },
                }
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=ref_report_strong),
                patch.object(tools, "_judge_template", return_value=cand_report_70),
                patch.object(tools, "_judge_template_pre", return_value={}),
            ):
                out = tools.screen_templates(["v1"], scope="fast")
            v1 = out["variants"][0]
            self.assertIn("probe_warning", v1)
            # Required screen floor = exact evaluate_probe_gate value (83.0%) - SCREEN_PROBE_JITTER_TOL (10.0%) = 73.0%
            self.assertIn("73.0%", v1["probe_warning"])

    def test_causal_blend_uses_pure_oos_blend_uq_gain_without_insample_pre_bias(self) -> None:
        obs = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]], dtype=np.float64)
        base = np.zeros_like(obs)
        # On calibration_pre: candidate is perfect (huge in-sample blend_pre_gain)
        inc_pre = _make_mock_eval(obs - 1.0, obs, baseline=base)
        cand_pre = _make_mock_eval(obs.copy(), obs, baseline=base)
        # On calibration_uq: candidate is TERRIBLE (strongly negative OOS blend_uq_gain)
        inc_uq = _make_mock_eval(obs - 0.5, obs, baseline=base)
        cand_uq = _make_mock_eval(obs - 3.0, obs, baseline=base)

        with tempfile.TemporaryDirectory() as tmp:
            bench = _synthetic_v2_bench()
            tools = EvolverTools(
                root=Path(tmp),
                incumbent=resolve("seed"),
                names=("a",),
                tag="t",
                smoke=bench,
                runtime=None,  # type: ignore[arg-type]
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 300,
                usage=dict,
                event=lambda _k, _b: None,
                generation=1,
            )
            inc_dig = tools._incumbent_template_digest()

            def _fake_cached(stage, dig, _benches, **_kw):
                if stage == LOCAL_STAGE:
                    return {bench.task.id: inc_uq if dig == inc_dig else cand_uq}
                return {bench.task.id: inc_pre if dig == inc_dig else cand_pre}

            with patch.object(tools, "_get_cached_evals", side_effect=_fake_cached):
                blend = tools._compute_causal_blend("cand_dig", active_benches=[bench], pre_benches=[bench])
        # V27 starvation guard caps w <= 0.20 when inc_uq - inc_pre >= 0.10 while still surfacing the full curve
        self.assertTrue(blend.get("blend_pre_starvation_guarded"))
        self.assertGreater(blend["blend_pre_gain"], 0.04)
        self.assertTrue(
            any(row["w"] >= 0.5 and row["pre_gain"] > 0.1 for row in (blend.get("blend_weight_curve") or ()))
        )
        self.assertLess(blend["blend_uq_gain"], -0.1)
        # blend_wf_gain MUST equal pure OOS blend_uq_gain (no 0.5 * (pre + uq) bias!)
        self.assertEqual(blend["blend_wf_gain"], blend["blend_uq_gain"])

        # _screen_sort_key ranks strictly by pure OOS blend_uq_gain, NOT biased blend_pre_gain
        overfit_item = {
            "name": "v_overfit",
            "gain": -0.01,
            "walk_forward_gain": -0.01,
            "blend_pre_gain": 0.20,
            "blend_uq_gain": -0.02,
            "blend_wf_gain": 0.09,  # legacy biased value must be ignored when blend_uq_gain exists
        }
        genuine_item = {
            "name": "v_genuine",
            "gain": -0.005,
            "walk_forward_gain": -0.005,
            "blend_pre_gain": 0.01,
            "blend_uq_gain": 0.015,
            "blend_wf_gain": 0.015,
        }
        ranked = sorted([overfit_item, genuine_item], key=EvolverTools._screen_sort_key)
        self.assertEqual(ranked[0]["name"], "v_genuine")


class TestGeneralStepLagRoleSegmentElimination(unittest.TestCase):
    def test_custom_artifact_template_parses_arbitrary_steps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = Path(tmp) / "custom_t2"
            EvolverTools._render_custom_artifact_probe_template(
                tpl_dir,
                artifact_digest="a" * 64,
                kind="custom_model",
                alias="custom_t2",
                context_length=32,
                include_values_alias=True,
            )
            src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
            self.assertNotIn("{'1h': 3600, '1d': 86400}", src)

            fake_em = types.ModuleType("ecogym_models")
            seen_payloads: list[dict] = []

            def _predict_artifact(digest, payload, **kwargs):
                _ = (digest, kwargs)
                seen_payloads.append(payload)
                return np.zeros((1, 2), dtype=np.float64)

            fake_em.predict_artifact = _predict_artifact  # type: ignore[attr-defined]
            mod_spec = importlib.util.spec_from_file_location("gen_t2_step", tpl_dir / "predictor.py")
            assert mod_spec is not None and mod_spec.loader is not None
            mod = importlib.util.module_from_spec(mod_spec)
            with patch.dict(sys.modules, {"ecogym_models": fake_em}):
                mod_spec.loader.exec_module(mod)
                self.assertEqual(mod._parse_step_seconds("30s"), 30)
                self.assertEqual(mod._parse_step_seconds("5min"), 300)
                self.assertEqual(mod._parse_step_seconds("15min"), 900)
                self.assertEqual(mod._parse_step_seconds("6h"), 21600)
                self.assertEqual(mod._parse_step_seconds("1W"), 604800)

                # Verify 15min DatetimeIndex produces consecutive integer step coordinates (diff == 1)
                idx = _MiniDatetimeIndex("2024-01-01T00:00", periods=10, step_seconds=900)
                hist = _MiniFrame({"y": np.arange(10, dtype=float)}, index=idx)
                pred = mod.Predictor({"targets": ["y"], "horizons": [1, 2], "step": "15min"})
                pred.forecast(hist)
                self.assertEqual(len(seen_payloads), 1)
                self.assertTrue(np.all(np.diff(seen_payloads[0]["time"]) == 1))

    def test_dynamic_context_length_and_lags_scale_with_season_and_horizons(self) -> None:
        self.assertEqual(_dynamic_context_length({"season_steps": 1, "horizons": [1, 4]}), 16)
        self.assertEqual(_dynamic_context_length({"season_steps": 24, "horizons": [1, 6, 24]}), 96)
        self.assertEqual(_dynamic_context_length({"season_steps": 96, "horizons": [1, 12, 24]}), 288)
        self.assertEqual(_dynamic_context_length({"season_steps": 1000, "horizons": [1]}), 512)

        lags_short = _dynamic_lag_offsets(1, 4)
        lags_daily = _dynamic_lag_offsets(7, 3)
        lags_15m = _dynamic_lag_offsets(96, 12)
        for lags in (lags_short, lags_daily, lags_15m):
            self.assertEqual(len(lags), 4)
            self.assertEqual(lags[0], 1)
            self.assertTrue(all(a < b for a, b in itertools.pairwise(lags)))
        self.assertLess(lags_short[-1], lags_daily[-1])
        self.assertLess(lags_daily[-1], lags_15m[-1])

    def test_explicit_segment_id_blocks_cross_segment_bleed_without_nan_gaps(self) -> None:
        # Two adjacent finite segments (NO NaNs between them!) separated only by segment_id
        series = np.array([100.0, 100.0, 100.0, 100.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        seg_id = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)

        fin, segs = EvolverTools._segment_ids_or_runs(series, seg_id)
        self.assertTrue(fin.all())
        self.assertNotEqual(int(segs[3]), int(segs[4]))

        # Feature at idx=5 (seg 1) MUST NOT see 100.0 from seg 0!
        built_with_seg = EvolverTools._channel_lag_features(
            series, 5, horizon=1, season_steps=1, max_horizon=2, segment_id=seg_id
        )
        assert built_with_seg is not None
        feat_seg, anchor_seg, _ = built_with_seg
        self.assertAlmostEqual(anchor_seg, 2.0)
        # If seg 0 bled in, (last - lag_2) would be huge negative; with segment_id, lag_2 falls back to `last` -> 0.0
        self.assertAlmostEqual(float(feat_seg[2]), 0.0, places=6)

        # Negative segment_id (-1) acts as an explicit gap barrier (matches Frame.segment_id contract)
        series_neg = np.array([50.0, 50.0, 50.0, 999.0, 2.0, 3.0], dtype=np.float64)
        seg_neg = np.array([0, 0, 0, -1, 0, 0], dtype=np.int64)
        built_neg = EvolverTools._channel_lag_features(
            series_neg, 5, horizon=1, season_steps=1, max_horizon=2, segment_id=seg_neg
        )
        assert built_neg is not None
        feat_neg, anchor_neg, _ = built_neg
        self.assertAlmostEqual(anchor_neg, 3.0)
        # lag_2 at idx=5 crosses idx=3 (seg_id=-1) and falls back to anchor (delta == 0.0), never seeing 999/50
        self.assertAlmostEqual(float(feat_neg[2]), 0.0, places=6)

        # Fallback when segment_id is absent: splits on multi-step (>=2) NaN gaps while tolerating 1-step dropouts
        series_nan = np.array([10.0, 11.0, np.nan, np.nan, 20.0, 21.0], dtype=np.float64)
        _, fallback_segs = EvolverTools._segment_ids_or_runs(series_nan, None)
        self.assertEqual(int(fallback_segs[0]), int(fallback_segs[1]))
        self.assertNotEqual(int(fallback_segs[1]), int(fallback_segs[4]))
        self.assertEqual(int(fallback_segs[4]), int(fallback_segs[5]))

    def test_canonical_role_bucket_and_domain_neutral_discovery_hint(self) -> None:
        self.assertEqual(_canonical_role_bucket("action"), "action")
        self.assertEqual(_canonical_role_bucket("control_setpoint"), "action")
        self.assertEqual(_canonical_role_bucket("weather_forecast"), "environment")
        self.assertEqual(_canonical_role_bucket("outside_forcing"), "environment")
        self.assertEqual(canonical_role("input"), "environment")
        self.assertEqual(canonical_role("outcome"), "audit")
        self.assertEqual(_canonical_role_bucket("input"), "environment")
        self.assertEqual(_canonical_role_bucket("system_state"), "state")
        self.assertEqual(_canonical_role_bucket("outcome"), "other")
        self.assertEqual(_canonical_role_bucket("unknown_misc"), "other")

        hint = _discovery_bottleneck_hint(2, {"rounds": []}, [], atlas_bullets=())
        self.assertTrue(hint)
        self.assertNotIn("日变化爬坡", hint)
        self.assertNotIn("晨昏切换", hint)


class TestBlackBoxFutureSensitivityAndObfuscationInvariance(unittest.TestCase):
    def test_black_box_future_perturbation_detects_unused_future_and_is_obfuscation_invariant(self) -> None:
        bench = _synthetic_v2_bench(n_rows=600, horizons=(1, 2))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tpl_a = root / "tpl_a"
            tpl_b = root / "tpl_b_obfuscated"
            tpl_a.mkdir()
            tpl_b.mkdir()

            # Two functionally identical predictors with completely different internal variable names
            (tpl_a / "predictor.py").write_text(
                "def _helper(run_pos, future_pairings):\n"
                "    for past_c, fut_c in future_pairings.items():\n"
                "        _ = future_pairings.get(past_c)\n"
                "    return min(run_pos, 1.0)\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): pass\n"
                "    def forecast(self, history, future=None): return {'y': [0.0, 0.0]}\n",
                encoding="utf-8",
            )
            (tpl_b / "predictor.py").write_text(
                "def _z99(x1, x2):\n"
                "    for a, b in x2.items():\n"
                "        _ = x2.get(a)\n"
                "    return min(x1, 1.0)\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): pass\n"
                "    def forecast(self, history, future=None): return {'y': [0.0, 0.0]}\n",
                encoding="utf-8",
            )

            # 1) Identifier obfuscation invariance on template_warnings
            rep = {
                bench.task.id: {
                    "status": "ok",
                    "score": 0.1,
                    "coverage": 1.0,
                    "seconds": 1.0,
                    "cells": [{"skill": 0.1}],
                }
            }
            ref = {bench.task.id: {"status": "ok", "score": 0.0, "coverage": 1.0, "cells": [{"skill": 0.0}]}}
            w_a = template_warnings(rep, ref, main=bench.task.id, template_dir=tpl_a)
            w_b = template_warnings(rep, ref, main=bench.task.id, template_dir=tpl_b)
            self.assertEqual(w_a, w_b)

            # 2) Black-box joint future perturbation detects unused `future` (max|Δy| == 0)
            def _fake_run_unused(program_dir, stream, spec, runtime, **kwargs):
                _ = (program_dir, spec, runtime, kwargs)
                # Ignores stream.stage_future completely -> returns constant zeros
                return Run(
                    status="ok",
                    predicted=np.zeros((1, 2, len(stream.ask)), dtype=np.float64),
                    fit_seconds=0.01,
                    seconds=0.02,
                    errors=[],
                    stderr="",
                )

            with patch("ecogym.evolution.evolver.run_predictor", side_effect=_fake_run_unused):
                w_unused_a = probe_future_sensitivity_warnings([bench], tpl_a, LOCAL_STAGE, None)  # type: ignore[arg-type]
                w_unused_b = probe_future_sensitivity_warnings([bench], tpl_b, LOCAL_STAGE, None)  # type: ignore[arg-type]
            self.assertEqual(len(w_unused_a), 1)
            self.assertIn("max|Δy|=0", w_unused_a[0])
            self.assertEqual(w_unused_a, w_unused_b)

            # 3) Black-box probe stays silent when predictor genuinely consumes `future`
            def _fake_run_sensitive(program_dir, stream, spec, runtime, **kwargs):
                _ = (program_dir, spec, runtime, kwargs)
                # Uses stream.stage_future directly
                sf = stream.stage_future
                assert sf is not None
                vals = np.zeros((1, 2, len(stream.ask)), dtype=np.float64)
                for i, pos in enumerate(stream.ask):
                    vals[0, 0, i] = float(sf[pos, 0, 0])
                    vals[0, 1, i] = float(sf[pos, 1, 0])
                return Run(status="ok", predicted=vals, fit_seconds=0.01, seconds=0.02, errors=[], stderr="")

            with patch("ecogym.evolution.evolver.run_predictor", side_effect=_fake_run_sensitive):
                w_sens = probe_future_sensitivity_warnings([bench], tpl_a, LOCAL_STAGE, None)  # type: ignore[arg-type]
            self.assertEqual(w_sens, [])

    def test_check_candidate_wires_self_limits_into_probe_future_sensitivity(self) -> None:
        bench = _synthetic_v2_bench(n_rows=600, horizons=(1, 2))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = resolve("seed")
            lim = Limits(fit_seconds=42.0)
            tools = EvolverTools(
                root=root,
                incumbent=inc,
                names=("a",),
                tag="t",
                smoke=bench,
                runtime=None,  # type: ignore[arg-type]
                limits=lim,
                forbidden=(),
                deadline=clock.now() + 300,
                usage=dict,
                event=lambda _k, _b: None,
                generation=1,
            )
            cand_dir = tools.work / "candidates" / "a"
            (cand_dir / "template").mkdir(parents=True, exist_ok=True)
            (tools.work / "proposals").mkdir(parents=True, exist_ok=True)
            (cand_dir / "harness.toml").write_text(
                'name = "cand_a"\nsummary = "test future sensitivity wiring"\n', encoding="utf-8"
            )
            (cand_dir / "instructions.md").write_text("# Test\n", encoding="utf-8")
            (cand_dir / "template" / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): pass\n"
                "    def forecast(self, history, future=None): return {'y': [1.0, 1.0]}\n",
                encoding="utf-8",
            )
            (tools.work / "proposals" / "a.md").write_text("test proposal\n", encoding="utf-8")
            obs = np.ones((2, 4), dtype=np.float64)
            cand_eval = _make_mock_eval(obs + 0.1, obs)
            inc_report = {
                bench.task.id: {
                    "status": "ok",
                    "score": 0.0,
                    "coverage": 1.0,
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                    "stderr": "",
                    "cells": [{"cell": "y@1", "skill": 0.0}],
                }
            }
            cand_report = {
                bench.task.id: {
                    "status": "ok",
                    "score": 0.1,
                    "coverage": 1.0,
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                    "stderr": "",
                    "cells": [{"cell": "y@1", "skill": 0.1}],
                }
            }
            seen_limits: list[Limits] = []

            def _fake_probe(benches, tpl_dir, stage, runtime, *, limits=None, **kwargs):
                _ = (benches, tpl_dir, stage, runtime, kwargs)
                assert limits is not None
                seen_limits.append(limits)
                return ["blackbox future unused sentinel"]

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_report),
                patch.object(tools, "_judge_template", return_value=cand_report),
                patch.object(tools, "_get_cached_evals", return_value={bench.task.id: cand_eval}),
                patch("ecogym.evolution.evolver.probe_future_sensitivity_warnings", side_effect=_fake_probe),
            ):
                res = tools.check_candidate("a")
            self.assertEqual(seen_limits, [lim])
            self.assertIn("blackbox future unused sentinel", res["warnings"])

    def test_probe_future_sensitivity_keeps_unsliced_stage_future_shape_for_scenarios(self) -> None:
        bench = _synthetic_v2_bench(n_rows=600, horizons=(1, 6))
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = Path(tmp) / "tpl"
            tpl_dir.mkdir()
            (tpl_dir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")

            seen_shapes: list[tuple[int, int, tuple[int, ...], tuple[int, ...]]] = []

            def _fake_scenarios(program_dir, base_stream, scenarios, spec, runtime, **kwargs):
                _ = (program_dir, spec, runtime, kwargs)
                out_runs = []
                for sc in scenarios:
                    assert sc.stage_future is not None
                    seen_shapes.append((
                        int(sc.ask.max()) + 1,
                        int(base_stream.time.size),
                        tuple(sc.stage_future.shape),
                        tuple(base_stream.stage_future.shape),
                    ))
                    out_runs.append(
                        Run(
                            status="ok",
                            predicted=np.zeros((1, 2, len(sc.ask)), dtype=np.float64),
                            fit_seconds=0.01,
                            seconds=0.02,
                            errors=[],
                            stderr="",
                        )
                    )
                return out_runs

            # 1) Without evals_map ([sc_base, sc_pert])
            with patch("ecogym.evolution.evolver.run_predictor_scenarios", side_effect=_fake_scenarios):
                warns = probe_future_sensitivity_warnings(
                    [bench], tpl_dir, LOCAL_STAGE, None, max_origins=2  # type: ignore[arg-type]
                )
            self.assertEqual(len(warns), 1)
            self.assertEqual(len(seen_shapes), 2)
            for end_pos, full_t, sc_shape, base_shape in seen_shapes:
                self.assertLess(end_pos, full_t)
                self.assertEqual(sc_shape, base_shape)
                self.assertEqual(sc_shape[0], full_t)

            # 2) With matching evals_map ([sc_pert] only)
            from ecogym.episodes.judge import stage_stream

            _base_stream, stage_data = stage_stream(bench, LOCAL_STAGE)
            fake_ev = Evaluation(
                genome=SimpleNamespace(id="mock"),  # type: ignore[arg-type]
                stage=stage_data,
                predicted=np.zeros_like(stage_data.observed),
                clipped=np.zeros(len(stage_data.cells), dtype=np.int64),
            )
            seen_shapes.clear()
            with patch("ecogym.evolution.evolver.run_predictor_scenarios", side_effect=_fake_scenarios):
                warns_ev = probe_future_sensitivity_warnings(
                    [bench],
                    tpl_dir,
                    LOCAL_STAGE,
                    None,  # type: ignore[arg-type]
                    evals_map={bench.task.id: fake_ev},
                    max_origins=2,
                )
            self.assertEqual(len(warns_ev), 1)
            self.assertEqual(len(seen_shapes), 1)
            end_pos, full_t, sc_shape, base_shape = seen_shapes[0]
            self.assertLess(end_pos, full_t)
            self.assertEqual(sc_shape, base_shape)
            self.assertEqual(sc_shape[0], full_t)

    def test_check_candidate_reuses_inline_future_sensitivity_without_redundant_fit(self) -> None:
        b1 = _synthetic_v2_bench(task_id="synth.g1.ctrl1@1", n_rows=600, horizons=(1, 2), seed=7)
        b2 = _synthetic_v2_bench(task_id="synth.g2.ctrl2@1", n_rows=600, horizons=(1, 2), seed=13)
        obs = np.ones((2, 4), dtype=np.float64)
        ev1 = _make_mock_eval(obs + 0.1, obs)
        ev2 = _make_mock_eval(obs + 0.2, obs)

        def _base_rep(score: float, fsens: dict | None = None) -> dict:
            rep: dict = {
                "status": "ok",
                "score": score,
                "coverage": 1.0,
                "fit_seconds": 0.1,
                "seconds": 0.2,
                "errors": [],
                "stderr": "",
                "cells": [{"cell": "y@1", "skill": score}],
            }
            if fsens is not None:
                rep["future_sensitivity"] = fsens
            return rep

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = resolve("seed")
            tools = EvolverTools(
                root=root,
                incumbent=inc,
                names=("a",),
                tag="t",
                smoke=b1,
                others=(b2,),
                runtime=None,  # type: ignore[arg-type]
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 300,
                usage=dict,
                event=lambda _k, _b: None,
                generation=1,
            )
            cand_dir = tools.work / "candidates" / "a"
            (cand_dir / "template").mkdir(parents=True, exist_ok=True)
            (tools.work / "proposals").mkdir(parents=True, exist_ok=True)
            (cand_dir / "harness.toml").write_text(
                'name = "cand_a"\nsummary = "test inline future sensitivity reuse"\n', encoding="utf-8"
            )
            (cand_dir / "instructions.md").write_text("# Test\n", encoding="utf-8")
            (cand_dir / "template" / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): pass\n"
                "    def forecast(self, history, future=None): return {'y': [1.0, 1.0]}\n",
                encoding="utf-8",
            )
            (tools.work / "proposals" / "a.md").write_text("test proposal\n", encoding="utf-8")

            inc_rep = {b1.task.id: _base_rep(0.0), b2.task.id: _base_rep(0.0)}

            # A) Both tasks checked inline, b1 ignored future -> emits warning, NEVER calls fallback probe
            cand_rep_ignored = {
                b1.task.id: _base_rep(0.1, {"checked": True, "future_ignored": True, "max_diff": 0.0}),
                b2.task.id: _base_rep(0.1, {"checked": True, "future_ignored": False, "max_diff": 0.5}),
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep_ignored),
                patch.object(tools, "_get_cached_evals", return_value={b1.task.id: ev1, b2.task.id: ev2}),
                patch("ecogym.evolution.evolver.probe_future_sensitivity_warnings") as mock_probe,
            ):
                res_a = tools.check_candidate("a")
            mock_probe.assert_not_called()
            self.assertTrue(any("max|Δy|=0" in w and b1.task.id in w for w in res_a["warnings"]))

            # B) Both tasks checked inline and sensitive -> no warning, NEVER calls fallback probe
            cand_rep_ok = {
                b1.task.id: _base_rep(0.1, {"checked": True, "future_ignored": False, "max_diff": 0.3}),
                b2.task.id: _base_rep(0.1, {"checked": True, "future_ignored": False, "max_diff": 0.4}),
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep_ok),
                patch.object(tools, "_get_cached_evals", return_value={b1.task.id: ev1, b2.task.id: ev2}),
                patch("ecogym.evolution.evolver.probe_future_sensitivity_warnings") as mock_probe,
            ):
                res_b = tools.check_candidate("a")
            mock_probe.assert_not_called()
            self.assertFalse(any("max|Δy|=0" in w for w in res_b["warnings"]))

            # C) Partial inline coverage: b1 checked inline, b2 missing -> fallback probe ONLY runs on [b2]
            cand_rep_partial = {
                b1.task.id: _base_rep(0.1, {"checked": True, "future_ignored": False, "max_diff": 0.3}),
                b2.task.id: _base_rep(0.1),
            }
            seen_benches: list[list[str]] = []

            def _capture_fallback(benches, *args, **kwargs):
                _ = (args, kwargs)
                seen_benches.append([b.task.id for b in benches])
                return []

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep_partial),
                patch.object(tools, "_get_cached_evals", return_value={b1.task.id: ev1, b2.task.id: ev2}),
                patch(
                    "ecogym.evolution.evolver.probe_future_sensitivity_warnings",
                    side_effect=_capture_fallback,
                ),
            ):
                tools.check_candidate("a")
            self.assertEqual(seen_benches, [[b2.task.id]])


class TestLoopVOIFastTrackAndTimeoutRetries(unittest.TestCase):
    @staticmethod
    def _agent_round(
        gen: int,
        inc: str,
        *,
        kept: int,
        total: int,
        tpl_score: float,
        per_task_overs: list[float],
    ) -> dict:
        n_tasks = len(per_task_overs)
        eps = [
            {
                "role": "incumbent",
                "harness": inc,
                "task": f"t{i % n_tasks}",
                "status": "finished",
                "score": tpl_score + per_task_overs[i % n_tasks],
                "scored_start": i < kept,
                "fast_track": False,
                "predictions": f"p{i}.npz",
                "score_status": "ok",
            }
            for i in range(total)
        ]
        tattr = {
            "arms": {
                "incumbent": {
                    "harness": inc,
                    "tasks": {
                        f"t{i}": {
                            "template": {"status": "ok", "score": tpl_score},
                            "episode_over_template": ov,
                        }
                        for i, ov in enumerate(per_task_overs)
                    },
                }
            }
        }
        return {
            "generation": gen,
            "finished": True,
            "incumbent": inc,
            "incumbent_after": inc,
            "episodes": eps,
            "template_attribution": tattr,
        }

    def test_voi_fast_track_is_scale_independent_and_respects_paired_ucb(self) -> None:
        # 1) Low-ceiling suite (tpl=0.06 < old 0.15 cap!) with tiny gains and high keep rate -> enters fast-track!
        low_ceiling_view = {
            "incumbent": "inc_low",
            "rounds": [
                self._agent_round(
                    2,
                    "inc_low",
                    kept=6,
                    total=8,
                    tpl_score=0.06,
                    per_task_overs=[0.0005, -0.0005, 0.0002, 0.0001],
                )
            ],
        }
        voi = _recent_template_attribution_voi(low_ceiling_view)
        assert voi is not None
        self.assertLess(voi["ucb"], 0.005)
        ok_low, note_low = _auto_fast_track_status(low_ceiling_view, min_delta=0.005)
        self.assertTrue(ok_low, note_low)
        self.assertIn("UCB", note_low)

        # 2) High-variance / real-upside suite (mean_over >= min_delta, paired UCB >= min_delta) -> stays in agent mode!
        high_upside_view = {
            "incumbent": "inc_up",
            "rounds": [
                self._agent_round(
                    2,
                    "inc_up",
                    kept=14,
                    total=16,
                    tpl_score=0.45,
                    per_task_overs=[0.0, 0.0, 0.0, 0.0, 0.0, 0.010, 0.015, 0.020],
                )
            ],
        }
        voi_up = _recent_template_attribution_voi(high_upside_view)
        assert voi_up is not None
        self.assertGreaterEqual(voi_up["ucb"], 0.005)
        self.assertFalse(_auto_fast_track_status(high_upside_view, min_delta=0.005)[0])

        # 3) V21 VOI saturation triggers fast-track even at low keep rate (< 60%) when agents consistently lose
        #    to the template (no positive upside), while positive-upside low-keep stays in agent mode.
        low_keep_view = {
            "incumbent": "inc_lk",
            "rounds": [
                self._agent_round(
                    2,
                    "inc_lk",
                    kept=3,
                    total=8,
                    tpl_score=0.40,
                    per_task_overs=[-0.001, -0.002, 0.0, -0.001],
                )
            ],
        }
        self.assertLess(3 / 8, AUTO_FAST_TRACK_MIN_KEEP)
        self.assertTrue(_auto_fast_track_status(low_keep_view, min_delta=0.005)[0])

        low_keep_upside_view = {
            "incumbent": "inc_lk_up",
            "rounds": [
                self._agent_round(
                    2,
                    "inc_lk_up",
                    kept=3,
                    total=8,
                    tpl_score=0.40,
                    per_task_overs=[0.015, 0.020, 0.012, 0.018],
                )
            ],
        }
        self.assertFalse(_auto_fast_track_status(low_keep_upside_view, min_delta=0.005)[0])

        # 4) Missing template_attribution falls back cleanly to AUTO_FAST_TRACK_FALLBACK_KEEP
        no_attr_round = self._agent_round(2, "inc_fb", kept=14, total=16, tpl_score=0.20, per_task_overs=[0.0] * 4)
        no_attr_round.pop("template_attribution")
        self.assertGreaterEqual(14 / 16, AUTO_FAST_TRACK_FALLBACK_KEEP)
        self.assertTrue(_auto_fast_track_status({"incumbent": "inc_fb", "rounds": [no_attr_round]})[0])

        # 5) Evolution._auto_fast_track_state forwards suite.gates.min_delta
        evo = Evolution.__new__(Evolution)
        evo.config = EvolveConfig(suite="s", generations=5, minutes=30.0, auto_fast_track=True)
        evo.suite = SimpleNamespace(gates=SimpleNamespace(min_delta=0.0001))  # tiny min_delta -> UCB > min_delta
        self.assertFalse(evo._auto_fast_track_state(low_ceiling_view)[0])
        evo.suite = SimpleNamespace(gates=SimpleNamespace(min_delta=0.005))
        self.assertTrue(evo._auto_fast_track_state(low_ceiling_view)[0])

    def test_zero_eval_timeout_and_token_budget_refused_retry_even_with_positive_template_score(self) -> None:
        bench = _synthetic_v2_bench()
        harness = SimpleNamespace(
            digest="cand_strong",
            name="g2a",
            agent=SimpleNamespace(model=None, reasoning_effort="high"),
        )
        suite = SimpleNamespace(
            id="synth_suite",
            train=[bench.task.id],
            digest="suite_dig",
            gates=SimpleNamespace(test="t", confidence=0.95, min_delta=0.005),
            tasks=lambda _: [bench.task],
        )
        for mode_label, extra_flags in (
            ("zero_eval_timeout", {"status": "timeout", "exit_code": 1, "token_budget_refused": False}),
            ("token_budget_refused", {"status": "finished", "exit_code": 0, "token_budget_refused": True}),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                    evo = Evolution(
                        EvolveConfig(suite="synth_suite", repeats=1, retries=2, concurrency=1),
                        Path(tmp) / "ledger.sqlite3",
                    )
                evo.benches[bench.task.id] = bench

                attempts: list[tuple[int, str | None]] = []

                def fake_run(config, *args, _extra=extra_flags, _attempts=attempts, _lbl=mode_label, **kwargs):
                    _ = (args, kwargs)
                    _attempts.append((config.context["attempt"], config.reasoning_effort))
                    if len(_attempts) == 1:
                        return {
                            "episode": f"ep:{_lbl}:0",
                            "score": 0.25,  # positive template score (score_nonpositive is False!)
                            "predictions": None,
                            "scored": {"start": True, "auto_workspace_ratchet": False, "auto_ratchet": False},
                            "local_evaluations": 0,
                            "submissions": 0,
                            "tool_loop_aborted": False,
                            "tokens": 1000,
                            "metered_tokens": 500,
                            "seconds": 60.0,
                            **_extra,
                        }
                    return {
                        "episode": f"ep:{_lbl}:1",
                        "status": "finished",
                        "exit_code": 0,
                        "score": 0.29,
                        "predictions": None,
                        "scored": {"start": False, "auto_workspace_ratchet": False, "auto_ratchet": False},
                        "local_evaluations": 2,
                        "submissions": 1,
                        "tool_loop_aborted": False,
                        "token_budget_refused": False,
                        "tokens": 900,
                        "metered_tokens": 400,
                        "seconds": 50.0,
                    }

                with (
                    patch("ecogym.evolution.loop.run_episode", side_effect=fake_run),
                    patch.object(evo, "_gate", return_value=None),
                ):
                    entry = evo._episode(
                        "evo:test", 1, harness, "candidate", "a", bench.task, 0,
                        Snapshot(0, {bench.task.id: None}), "plan", 0,
                    )
                self.assertEqual(len(attempts), 2, f"{mode_label} should receive 1 downshifted retry")
                self.assertEqual(attempts[1][1], "low")
                self.assertEqual(entry["degenerate_reruns"], 1)
                self.assertAlmostEqual(entry["score"], 0.29)

        # Non-zero local evaluations or active ratchet must NOT retry
        with tempfile.TemporaryDirectory() as tmp:
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(
                    EvolveConfig(suite="synth_suite", repeats=1, retries=2, concurrency=1),
                    Path(tmp) / "ledger.sqlite3",
                )
            evo.benches[bench.task.id] = bench
            calls: list[int] = []

            # Under V30 closed retry<->reuse partition (Pillar 1.1):
            # - Timeout with scored.start=True & accepted_submissions=0 retries (zero dead zone!).
            # - Timeout with an accepted submission (scored.start=False) or kept_start=True does NOT retry!
            def fake_accepted_timeout(config, *args, **kwargs):
                _ = (args, kwargs)
                calls.append(config.context["attempt"])
                return {
                    "episode": "ep:accepted_to",
                    "status": "timeout",
                    "exit_code": 1,
                    "score": 0.25,
                    "predictions": None,
                    "scored": {"start": False, "auto_workspace_ratchet": False, "auto_ratchet": False},
                    "local_evaluations": 1,
                    "submissions": 1,
                    "accepted_submissions": 1,
                    "tool_loop_aborted": False,
                    "token_budget_refused": False,
                    "tokens": 1000,
                    "metered_tokens": 500,
                    "seconds": 60.0,
                }

            with (
                patch("ecogym.evolution.loop.run_episode", side_effect=fake_accepted_timeout),
                patch.object(evo, "_gate", return_value=None),
            ):
                entry_no = evo._episode(
                    "evo:test", 1, harness, "candidate", "a", bench.task, 0,
                    Snapshot(0, {bench.task.id: None}), "plan", 0,
                )
            self.assertEqual(calls, [0])
            self.assertNotIn("degenerate_reruns", entry_no)


class TestAtlasExperienceEvidenceParetoGeneralization(unittest.TestCase):
    def test_atlas_removes_domain_acronyms_and_generalizes_arbitrary_steps(self) -> None:
        for acr in ("PAR", "RH", "VPD"):
            self.assertNotIn(acr, _SAFE_DISCOVERY_ACRONYMS)
        task_with_acronyms = SimpleNamespace(
            id="dom.x1.y@1",
            dataset="dom_ds",
            title="Hourly PAR and VPD with RH telemetry",
            episodes=(),
        )
        forb = discovery_forbidden_terms([task_with_acronyms])
        self.assertIn("PAR", forb)
        self.assertIn("VPD", forb)

        self.assertEqual(_fmt_gap(96, "15min"), "1.0d")
        self.assertEqual(_fmt_gap(8, "15min"), "2.0h")
        self.assertEqual(_fmt_gap(8, "6h"), "2.0d")
        self.assertEqual(_fmt_gap(3, "1W"), "3W")
        self.assertTrue(_is_diurnal_cycle("15min", 96))
        self.assertTrue(_is_diurnal_cycle("6h", 4))
        self.assertFalse(_is_diurnal_cycle("1W", 52))

        # End-to-end build_data_atlas on synthetic 15min task (no 1h/1d assumption)
        b15 = _synthetic_v2_bench(task_id="synth.g1.fast15@1", step="15min", season_steps=96, n_rows=960)
        atlas = build_data_atlas([b15.task], {b15.task.id: b15})
        self.assertTrue(atlas.markdown)
        self.assertIn("G1:g1", atlas.markdown)

    def test_experience_retires_keyword_regexes_and_emits_objective_ledger_with_legacy_replay(self) -> None:
        self.assertEqual(MECHANISM_TAXONOMY, ())
        # Backward-compatible label/dim lookups still cover legacy ledger tags
        self.assertIn("online_ema_bias", MECHANISM_LABELS)
        self.assertIn("gbdt", MECHANISM_TO_DIM)

        # Objective change profile records changed_files + live model families (no keyword regex guesses)
        prof = extract_change_profile(
            [{
                "path": "template/predictor.py",
                "patch": (
                    "+from sklearn.ensemble import HistGradientBoostingRegressor\n"
                    "+m = HistGradientBoostingRegressor()\n"
                ),
            }],
            summary="prose mentions random keywords only",
        )
        self.assertEqual(prof["changed_files"], ["template/predictor.py"])
        self.assertEqual(prof["model_families"], ["gbdt"])
        self.assertIn("gbdt", prof["mechanism_tags"])

        # Structured objective attribution record + backward-compatible replay of legacy view
        view = {
            "run_id": "evo:obj",
            "seed": {"digest": "s0", "name": "seed"},
            "incumbent": "s0",
            "screens": [{
                "generation": 1,
                "scope": "full",
                "variants": [{
                    "name": "v_ortho",
                    "status": "ok",
                    "gain": -0.001,
                    "walk_forward_gain": 0.001,
                    "err_corr": 0.85,
                    "blend_w": 0.3,
                    "blend_pre_gain": 0.08,
                    "blend_uq_gain": 0.006,
                    "blend_wf_gain": 0.006,
                }],
            }],
            "rounds": [{
                "generation": 1,
                "incumbent": "s0",
                "finished": True,
                "candidates": [{
                    "name": "a",
                    "digest": "d1",
                    "parent": "s0",
                    "status": "rejected",
                    "summary": "GBDT residual model",
                    "proposal": "---\nmechanism_tags: [online_ema_bias]\n---\nBody text.",
                    "changes": [{
                        "path": "template/predictor.py",
                        "patch": "+from sklearn.ensemble import HistGradientBoostingRegressor\n",
                    }],
                    "smoke": {
                        "score": 0.22,
                        "incumbent_score": 0.20,
                        "probes": {"pass_rate": 0.90, "passed": True},
                    },
                    "decision": {
                        "adopted": False,
                        "delta": -0.010,
                        "interval": [-0.02, 0.0],
                        "reason": "negative",
                        "probe_pass_rate": 0.90,
                        "incumbent_probe_pass_rate": 0.85,
                        "probe_gate_passed": True,
                        "horizons": {"1": -0.005, "6": -0.015},
                        "tasks": [{"task": "t1", "delta": -0.010, "candidate": 0.19, "incumbent": 0.20}],
                    },
                }],
            }],
        }
        records = build_attribution_records(view)
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec["changed_files"], ["template/predictor.py"])
        self.assertEqual(rec["model_families"], ["gbdt"])
        self.assertAlmostEqual(rec["probe_pass_rate"], 0.90)
        self.assertAlmostEqual(rec["probe_delta"], 0.05)
        self.assertEqual(rec["probe_status"], "passed")
        self.assertEqual(rec["local_hidden_consistency"], "local_to_hidden_reversal")

        # Ledger rendering, trial journal, and legacy playbook replay all succeed without crashing
        ledger_md = render_attribution_ledger(records)
        self.assertIn("predictor.py", ledger_md)
        self.assertIn("local_to_hidden_reversal", ledger_md)
        journal_md = render_trial_journal(view, records)
        self.assertIn("blend uq Δ", journal_md)
        self.assertIn("+0.0060", journal_md)
        pb = build_experience_playbook(view)
        self.assertTrue(isinstance(pb, dict) and "entries" in pb)

    def test_pareto_behavior_distance_affine_invariance_and_scale_adaptive_floors(self) -> None:
        obs = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]], dtype=np.float64)
        inc_p = obs - np.array([[0.3, -0.4, 0.2, -0.1, 0.5, -0.2, 0.1, -0.3]])
        cand_p = obs - np.array([[0.1, 0.3, -0.4, 0.2, -0.3, 0.4, -0.2, 0.1]])

        d_raw = prediction_rms_distance({"t1": _make_mock_eval(cand_p, obs)}, {"t1": _make_mock_eval(inc_p, obs)})
        # Affine transform y' = 1000*y + 5000 MUST preserve prediction_rms_distance identically!
        d_aff = prediction_rms_distance(
            {"t1": _make_mock_eval(1000.0 * cand_p + 5000.0, 1000.0 * obs + 5000.0)},
            {"t1": _make_mock_eval(1000.0 * inc_p + 5000.0, 1000.0 * obs + 5000.0)},
        )
        assert d_raw is not None and d_aff is not None
        self.assertAlmostEqual(d_raw, d_aff, places=5)
        self.assertGreater(d_raw, 0.1)

        # Behavior distance favors lower err_corr and higher prediction RMS distance
        bd_close = behavior_distance(0.99, 0.02)
        bd_far = behavior_distance(0.75, 0.60)
        assert bd_close is not None and bd_far is not None
        self.assertGreater(bd_far, bd_close)

        # Scale-adaptive drop floors adapt smoothly across low/mid/high skill ceilings
        f_low = relative_drop_floor(0.06)
        f_mid = relative_drop_floor(0.25)
        f_high = relative_drop_floor(0.85)
        self.assertGreater(f_low, f_mid)  # tighter tolerance on low-ceiling suite (-0.0072 > -0.03)
        self.assertGreater(f_high, f_mid)  # tighter tolerance when headroom is narrow (-0.018 > -0.03)

        # Island 1 ranks by behavioral distance over family label alone
        pts = [
            ArchivePoint(
                label="g1a", digest="da", delta=-0.004, win_share=0.5, horizons={1: -0.004}, groups={},
                status="rejected", parent="inc", families=frozenset({"gbdt"}), err_corr=0.98, pred_rms_dist=0.05,
            ),
            ArchivePoint(
                label="g1b", digest="db", delta=-0.005, win_share=0.5, horizons={1: -0.005}, groups={},
                status="rejected", parent="inc", families=frozenset({"linear_ridge"}),
                err_corr=0.80, pred_rms_dist=0.65,
            ),
        ]
        islands = build_island_table(
            pts, incumbent_digest="inc", incumbent_families=("linear_ridge",), incumbent_abs={"score": 0.25}
        )
        self.assertEqual(islands["island_1"]["leader"]["label"], "g1b")
        self.assertIn("behavior_dist", islands["island_1"]["leader"])

        # No PROFILE_SHRINK / DIRECT_W leak in directives or evidence diagnostics
        dirs = build_structural_directives(["结构衰减提醒: test"])
        self.assertTrue(dirs)
        self.assertNotIn("PROFILE_SHRINK", dirs[0])
        self.assertNotIn("DIRECT_W", dirs[0])

        diag_lines = _format_training_diagnostics({"walk_forward_gain": 0.02, "blend_uq_gain": 0.03})
        self.assertTrue(any("blend_uq=+0.0300" in ln for ln in diag_lines))
        for _, _, pat in _STATIC_WARN_MECHANISMS:
            self.assertNotIn("vpd", pat.pattern.lower())
            self.assertNotIn("profile_shrink", pat.pattern.lower())

    def test_zero_domain_or_historical_template_leaks_across_owned_evolution_files(self) -> None:
        owned = (
            "evolver.py",
            "evolver.md",
            "loop.py",
            "atlas.py",
            "experience.py",
            "evidence.py",
            "pareto.py",
        )
        forbidden_leaks = (
            "vpd", "dewpoint", "vapor_pressure", "n_uninoculated",
            "extinct species", "zero-gated extinct", "日变化爬坡", "晨昏切换",
            "profile_shrink", "_pick_exog", "exog_hints", "_simulate_hint_selector", "runpos",
            "direct_w", "w_direct", "结构零门控", "periodic dilution",
        )
        violations: list[str] = []
        for fname in owned:
            text = (EVOLUTION_DIR / fname).read_text(encoding="utf-8").lower()
            for term in forbidden_leaks:
                if term in text:
                    violations.append(f"{fname}: {term}")
        self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main()
