"""V25 unit tests for episodes & models fixes.

Covers all 4 V25 tasks:
1. Task 1 [P1] `EpisodeTools._select_best_passing` Auto-Ratchet & timeout-workspace ratchet
   under `SINGLE_WINDOW_SELECTION`:
   - `evaluate_local()` auto-ratchet and `runner.py` timeout-workspace ratchet pass
     `prefer_last_single_window=False` so a worse later passing eval (+0.05) NEVER overwrites
     a better earlier passing eval (+0.45), while a strictly better eval (+0.60) DOES upgrade.
   - Preserves `final()`'s exact `SINGLE_WINDOW_SELECTION` latest-passing behavior and V24
     probe-compliance preference under `WALK_FORWARD_SELECTION`.
2. Task 2 [P1] Cross-task tabular early-stopping per-series tail split + per-series `h`-step embargo:
   - `tabular_features.build_tabular_train_dataset` tracks & returns per-`(task, target, horizon)`
     `series_slices` inside `resolved_schema` (keeping the exact 3-tuple return signature).
   - `worker_main._per_series_embargo_split` validates across ALL 4 tasks with zero causal/embargo
     leakage within any series, remaps cleanly across non-finite `y` rows, and falls back to flat
     causal tail split when `series_slices` is absent.
   - Threaded cleanly through `broker.train_standalone`, `_save_standalone_artifact`,
     `_fit_pytorch_tabm`, `realmlp` fallback, and `_fit_gbdt_columns` / `_embargo_val_split`.
3. Task 3 [P2] Harden `_dir_has_model_files` against broken/escaping symlinks & config-only
   shadowing + `[acquired_source, repo_id]` HF Hub fallback in `_load_chronos` & `_load_timesfm`:
   - `catalog.py` (including `_PROBE_SNIPPET`) and `worker_main.py` reject config-only dirs,
     zero-byte weights, broken symlinks, escaping symlinks, and symlinked subdirectories, and
     accept real regular non-empty weight files.
   - `_load_chronos` and `_load_timesfm` fall back cleanly to `repo_id` if loading from a local
     acquired snapshot fails (matching `_load_tirex2`).
4. Task 4 [P2] Propagate `device_used` on `predict_artifact` through `worker_main.py` ->
   `broker.py` -> `judge.py` -> `tools.py` / `runner.py`:
   - `worker_main._predict_from_artifact` returns `"device"` & `"device_used"`.
   - `broker.predict_artifact` & `handle_judge_call` propagate `"device"` & `"device_used"` on
     both cache miss and LRU cache hit (resident worker & `sandbox_py`), keeping the 2-tuple
     `(out, hit)` return signature intact.
   - `_JudgeSession` -> `Run` -> `report_of` emits `"model_tool_device_used": str | None` and
     `"model_tool_devices_used": list[str]` (sorted unique, `"cuda"` preferred), surfaced cleanly
     in `tools._summary` and `runner.py` (`scored`, `finished`, `stats`, and ledger events).
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes import judge as judge_mod
from ecogym.episodes import runner as runner_mod
from ecogym.episodes import tools as tools_mod
from ecogym.episodes.agent import Session
from ecogym.episodes.gateway import Gateway
from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import cache as cache_mod
from ecogym.episodes.models import catalog as catalog_mod
from ecogym.episodes.models import tabular_features as tf_mod
from ecogym.episodes.models import worker_main as worker_main_mod
from ecogym.episodes.runner import EpisodeConfig, run_episode
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import (
    SINGLE_WINDOW_SELECTION,
    EpisodeTools,
)
from ecogym.kernel.ledger import Ledger
from tests.ecogym.helpers import synthetic_bench


def _make_tools(
    root: Path,
    *,
    selection_policy: str = SINGLE_WINDOW_SELECTION,
    require_probes: bool = False,
    min_probe_pass_rate: float | None = None,
    start: dict[str, Any] | None = None,
) -> EpisodeTools:
    bench = synthetic_bench()
    (root / "work" / "submission").mkdir(parents=True, exist_ok=True)
    return EpisodeTools(
        bench=bench,
        root=root,
        runtime=None,
        limits=EpisodeConfig(task="synthetic").limits,
        deadline=time.monotonic() + 3600.0,
        usage=lambda: {},
        event=lambda _k, _b: None,
        start=start,
        programs=root / "programs",
        selection_policy=selection_policy,
        require_probes=require_probes,
        min_probe_pass_rate=min_probe_pass_rate,
    )


def _make_eval_item(
    n: int,
    score: float,
    *,
    policy: str = SINGLE_WINDOW_SELECTION,
    passed: bool = True,
    probe_pr: float | None = None,
    auto_ratchet: bool = True,
) -> dict[str, Any]:
    sel: dict[str, Any] = {
        "policy": policy,
        "passed": passed,
        "reason": "passed" if passed else "below_margin",
        "candidate_score": score,
        "walk_forward_score": score,
    }
    if probe_pr is not None:
        sel["probe_pass_rate"] = probe_pr
    rec: dict[str, Any] = {
        "n": n,
        "digest": f"dig_{n}",
        "program": f"/tmp/prog_{n}",
        "accepted": True,
        "auto_ratchet": auto_ratchet,
        "local": {"score": score, "status": "ok"},
        "local_selection": sel,
    }
    if probe_pr is not None:
        rec["probes"] = {
            "status": "passed" if probe_pr >= 1.0 - 1e-9 else "failed",
            "evaluated": 7,
            "passed": round(probe_pr * 7),
            "pass_rate": probe_pr,
            "all_passed": probe_pr >= 1.0 - 1e-9,
        }
    return rec


def _make_multitask_prefix_items(n_tasks: int = 4, n_steps: int = 120) -> list[dict[str, Any]]:
    rng = np.random.default_rng(42)
    items: list[dict[str, Any]] = []
    for t_idx in range(n_tasks):
        tid = f"task_{t_idx}"
        # Distinct target regimes per task (reproducing B2_OOD_A distribution shift in Task #4)
        base_shift = float(t_idx) * 25.0
        t_grid = np.arange(n_steps, dtype=np.float64)
        y1 = base_shift + np.sin(0.15 * t_grid + t_idx) + 0.05 * rng.normal(size=n_steps)
        y2 = base_shift + 2.0 * np.cos(0.10 * t_grid + t_idx) + 0.05 * rng.normal(size=n_steps)
        ex = np.sin(0.08 * t_grid) + 0.1 * rng.normal(size=n_steps)
        vals = np.column_stack([y1, y2, ex])
        items.append({
            "task_id": tid,
            "columns": ["y1", "y2", "env_temp"],
            "values": vals,
            "spec": {
                "task": tid,
                "targets": ["y1", "y2"],
                "horizons": [1, 6, 12],
                "step": "1h",
                "columns": [
                    {"name": "y1", "role": "target"},
                    {"name": "y2", "role": "target"},
                    {"name": "env_temp", "role": "environment"},
                ],
            },
        })
    return items


class TestV25Task1SingleWindowRatchetSelection(unittest.TestCase):
    """Task 1 [P1]: Auto-ratchet & timeout-workspace ratchet must never regress under SINGLE_WINDOW_SELECTION."""

    def test_select_best_passing_for_ratchet_never_regresses_under_single_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(
                Path(tmp),
                selection_policy=SINGLE_WINDOW_SELECTION,
                require_probes=False,
                start={"healthy": True, "local": {"score": 0.0}},
            )
            e_good = _make_eval_item(1, 0.45, policy=SINGLE_WINDOW_SELECTION)
            e_worse = _make_eval_item(2, 0.05, policy=SINGLE_WINDOW_SELECTION)
            e_best = _make_eval_item(3, 0.58, policy=SINGLE_WINDOW_SELECTION)

            # Default prefer_last_single_window=True preserves final()'s SINGLE_WINDOW latest-passing contract
            tools.submissions.extend([e_good, e_worse])
            self.assertIs(tools.final(), e_worse)
            self.assertIs(tools._select_best_passing([e_good, e_worse]), e_worse)

            # Ratchet mode (prefer_last_single_window=False) keeps +0.45 and never regresses to +0.05
            self.assertIs(
                tools._select_best_passing([e_good, e_worse], prefer_last_single_window=False),
                e_good,
            )
            # And upgrades cleanly when a strictly better candidate (+0.58) arrives
            self.assertIs(
                tools._select_best_passing([e_good, e_best], prefer_last_single_window=False),
                e_best,
            )

    def test_evaluate_local_auto_ratchet_keeps_best_score_under_single_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(
                root,
                selection_policy=SINGLE_WINDOW_SELECTION,
                require_probes=False,
                start={"healthy": True, "local": {"score": 0.0}},
            )
            base_sum = {
                "status": "ok",
                "interval": [0.0, 0.5],
                "coverage": 1.0,
                "cells": {},
                "fit_seconds": 0.1,
                "seconds": 0.2,
                "errors": [],
                "stderr_tail": "",
            }
            evals_seq = [
                (
                    1,
                    "dig1",
                    root / "work" / "submission",
                    {**base_sum, "score": 0.45},
                    True,
                    {"policy": SINGLE_WINDOW_SELECTION, "passed": True, "reason": "passed", "candidate_score": 0.45},
                    None,
                ),
                (
                    2,
                    "dig2",
                    root / "work" / "submission",
                    {**base_sum, "score": 0.05},
                    True,
                    {"policy": SINGLE_WINDOW_SELECTION, "passed": True, "reason": "passed", "candidate_score": 0.05},
                    None,
                ),
                (
                    3,
                    "dig3",
                    root / "work" / "submission",
                    {**base_sum, "score": 0.62},
                    True,
                    {"policy": SINGLE_WINDOW_SELECTION, "passed": True, "reason": "passed", "candidate_score": 0.62},
                    None,
                ),
            ]
            with (
                mock.patch.object(tools, "_run_local_with_eval", side_effect=evals_seq),
                mock.patch.object(tools, "_run_local_probes", return_value=None),
                mock.patch.object(tools, "_apply_local_probe_guard", side_effect=lambda s, _p, **_k: (s, None)),
                mock.patch.object(tools, "_audit_submission", return_value=([], None)),
            ):
                tools.evaluate_local()
                self.assertAlmostEqual(tools.best_passing_eval()["local"]["score"], 0.45)  # type: ignore[index]
                # Worse later passing eval (+0.05) MUST NOT overwrite +0.45!
                tools.evaluate_local()
                best_after_worse = tools.best_passing_eval()
                self.assertIsNotNone(best_after_worse)
                self.assertEqual(best_after_worse["n"], 1)  # type: ignore[index]
                self.assertAlmostEqual(best_after_worse["local"]["score"], 0.45)  # type: ignore[index]
                # Better passing eval (+0.62) DOES upgrade!
                tools.evaluate_local()
                best_after_better = tools.best_passing_eval()
                self.assertIsNotNone(best_after_better)
                self.assertEqual(best_after_better["n"], 3)  # type: ignore[index]
                self.assertAlmostEqual(best_after_better["local"]["score"], 0.62)  # type: ignore[index]

    def test_single_window_ratchet_respects_probe_compliance_without_large_regression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(
                Path(tmp),
                selection_policy=SINGLE_WINDOW_SELECTION,
                require_probes=True,
                min_probe_pass_rate=0.50,
                start={"healthy": True, "local": {"score": 0.0}},
            )
            e_high_uncal = _make_eval_item(1, 0.45, probe_pr=0.5714)
            e_cal_close = _make_eval_item(2, 0.44, probe_pr=1.0)
            e_cal_much_worse = _make_eval_item(3, 0.05, probe_pr=1.0)

            # Calibrated within PROBE_REPAIR_SKILL_TOL (0.01 <= 0.015) beats non-calibrated
            self.assertIs(
                tools._select_best_passing([e_high_uncal, e_cal_close], prefer_last_single_window=False),
                e_cal_close,
            )
            # Much worse (+0.05 vs +0.45) NEVER overwrites +0.45 even if calibrated
            self.assertIs(
                tools._select_best_passing([e_high_uncal, e_cal_much_worse], prefer_last_single_window=False),
                e_high_uncal,
            )

    def test_runner_timeout_workspace_ratchet_never_regresses_under_single_window(self) -> None:
        bench = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ledger_path = tmp_path / "ledger.sqlite"
            fake_runtime = Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=tmp_path / "node",
                dsh=tmp_path / "dsh",
            )
            fake_runtime.dsh.write_text("#!/bin/sh\n", encoding="utf-8")

            def _run_case(ws_score: float) -> tuple[dict[str, Any], list[Path]]:
                judged_programs: list[Path] = []
                fake_gw = Gateway(key="sk-test", token="tok", log_path=tmp_path / f"gw_{ws_score}.jsonl")

                def _fake_run_agent(*, root: Path, on_start: Any, on_close: Any, tools: Any, **_kw: Any) -> Session:
                    on_start({"dsh": "0.0.1", "profile": "test"})
                    # Simulate earlier passing auto-ratchet eval (+0.45)
                    best_dir = root / "programs" / "eval_best"
                    best_dir.mkdir(parents=True, exist_ok=True)
                    (best_dir / "predictor.py").write_text("# best 0.45\n", encoding="utf-8")
                    # Edit workspace so pending_workspace is snapshotted at close_tools()
                    (root / "work" / "submission" / "predictor.py").write_text(
                        f"# workspace {ws_score}\nclass Predictor:\n"
                        "    def fit(self, h, s, f=None): pass\n"
                        "    def forecast(self, h, s, f=None): return {}\n",
                        encoding="utf-8",
                    )
                    on_close()
                    return Session(
                        status="timeout",
                        exit_code=-9,
                        killed=True,
                        seconds=600.0,
                        tokens=1000,
                        metered_tokens=500,
                        llm_calls=3,
                        answered_calls=3,
                        failed_calls=0,
                        refused_calls=0,
                        final_text="",
                        trajectory={"dir": str(tmp_path / "traj"), "files": {"workspace.tar.gz": "ok"}},
                        activity={},
                    )

                def _fake_starting_program(
                    _bench: Any, root: Path, _runtime: Any, _limits: Any, *, programs: Path, **_kw: Any
                ) -> dict[str, Any]:
                    start_dir = programs / "start"
                    start_dir.mkdir(parents=True, exist_ok=True)
                    start_dig = tools_mod.snapshot(root / "work" / "submission", start_dir)
                    return {
                        "digest": start_dig,
                        "healthy": True,
                        "program": str(start_dir),
                        "local": {"score": 0.0, "status": "ok"},
                        "report": {"stage": "calibration_uq", "score": 0.0, "status": "ok"},
                        "start": True,
                    }

                def _fake_best_passing(self_tools: EpisodeTools) -> dict[str, Any]:
                    best_dir = self_tools.programs / "eval_best"
                    best_dir.mkdir(parents=True, exist_ok=True)
                    return {
                        "n": 1,
                        "digest": "dig_best_045",
                        "program": str(best_dir),
                        "auto_ratchet": True,
                        "local": {"score": 0.45, "status": "ok"},
                        "local_selection": {
                            "policy": SINGLE_WINDOW_SELECTION,
                            "passed": True,
                            "reason": "passed",
                            "candidate_score": 0.45,
                        },
                    }

                def _fake_ws_eval(
                    _self_tools: EpisodeTools, ws_dir: Path, ws_digest: str, **_kw: Any
                ) -> dict[str, Any]:
                    return {
                        "n": 2,
                        "digest": ws_digest,
                        "program": str(ws_dir),
                        "auto_ratchet": True,
                        "auto_workspace_ratchet": True,
                        "local": {"score": ws_score, "status": "ok"},
                        "local_selection": {
                            "policy": SINGLE_WINDOW_SELECTION,
                            "passed": True,
                            "reason": "passed",
                            "candidate_score": ws_score,
                        },
                    }

                def _fake_judge_steady(_bench: Any, prog: Path, *_a: Any, **_kw: Any) -> tuple[dict[str, Any], object]:
                    judged_programs.append(prog)
                    return (
                        {
                            "stage": "model_selection",
                            "judge_protocol": "causal_stream/2",
                            "status": "ok",
                            "origins": 10,
                            "score": 0.45 if prog.name == "eval_best" else ws_score,
                            "interval": [0.0, 0.5],
                            "coverage": 1.0,
                            "cells": {},
                            "fit_seconds": 0.1,
                            "seconds": 0.2,
                            "errors": [],
                            "model_tool_device_used": None,
                            "model_tool_devices_used": [],
                        },
                        object(),
                    )

                with (
                    mock.patch.dict(os.environ, {"ECOGYM_HOME": str(tmp_path / "home")}, clear=False),
                    mock.patch.object(runner_mod, "discover_runtime", return_value=fake_runtime),
                    mock.patch.object(runner_mod, "make_gateway", return_value=fake_gw),
                    mock.patch.object(runner_mod, "starting_program", side_effect=_fake_starting_program),
                    mock.patch.object(runner_mod, "export_visible", return_value={"rows": 100, "boundaries": {}}),
                    mock.patch.object(runner_mod, "task_brief", return_value="# TASK"),
                    mock.patch.object(runner_mod, "provision_start_backup", return_value=None),
                    mock.patch.object(runner_mod, "run_agent", side_effect=_fake_run_agent),
                    mock.patch.object(runner_mod, "judge_steady", side_effect=_fake_judge_steady),
                    mock.patch.object(runner_mod, "reference_scores", return_value={}),
                    mock.patch.object(runner_mod, "save_predictions", return_value=tmp_path / "scored.npz"),
                    mock.patch.object(runner_mod, "file_digest", return_value="pred-digest"),
                    mock.patch.object(EpisodeTools, "best_passing_eval", _fake_best_passing),
                    mock.patch.object(EpisodeTools, "evaluate_ratchet_snapshot", _fake_ws_eval),
                ):
                    (tmp_path / "scored.npz").write_bytes(b"npz")
                    res = run_episode(
                        EpisodeConfig(task="synthetic", minutes=10.0, local_selection=SINGLE_WINDOW_SELECTION),
                        ledger_path,
                        bench=bench,
                    )
                return res, judged_programs

            # Worse workspace snapshot (+0.05) MUST NOT overwrite earlier +0.45 auto-ratchet!
            res_worse, judged_worse = _run_case(0.05)
            self.assertEqual(res_worse["scored"]["digest"], "dig_best_045")
            self.assertTrue(res_worse["scored"]["auto_ratchet"])
            self.assertFalse(res_worse["scored"]["auto_workspace_ratchet"])
            self.assertEqual(judged_worse[-1].name, "eval_best")

            # Better workspace snapshot (+0.60) DOES upgrade over +0.45!
            res_better, judged_better = _run_case(0.60)
            self.assertNotEqual(res_better["scored"]["digest"], "dig_best_045")
            self.assertTrue(res_better["scored"]["auto_workspace_ratchet"])
            self.assertEqual(judged_better[-1].name, "program")


class TestV25Task2PerSeriesTabularEarlyStopping(unittest.TestCase):
    """Task 2 [P1]: Per-series causal validation + h-step embargo across multi-task tabular datasets."""

    def test_build_tabular_train_dataset_emits_contiguous_series_slices_and_per_series_split_covers_all_tasks(
        self,
    ) -> None:
        items = _make_multitask_prefix_items(n_tasks=4, n_steps=120)
        x_mat, y_vec, schema = tf_mod.build_tabular_train_dataset(items)

        # 3-tuple return compatibility + series_slices recorded in resolved_schema
        self.assertEqual(x_mat.shape[0], y_vec.shape[0])
        self.assertIn("series_slices", schema)
        slices = schema["series_slices"]
        # 4 tasks * 2 targets * 3 horizons = 24 per-series slices
        self.assertEqual(len(slices), 4 * 2 * 3)

        # Verify contiguous partition of [0, n_rows)
        cursor = 0
        for s, e, h in slices:
            self.assertEqual(s, cursor)
            self.assertGreater(e, s)
            self.assertIn(h, (1, 6, 12))
            cursor = e
        self.assertEqual(cursor, int(x_mat.shape[0]))

        # Compute per-task row intervals (6 slices per task: 2 targets * 3 horizons)
        task_ranges = [
            (slices[t * 6][0], slices[t * 6 + 5][1])
            for t in range(4)
        ]

        split = worker_main_mod._per_series_embargo_split(
            int(x_mat.shape[0]),
            series_slices=slices,
            val_frac=0.15,
        )
        self.assertIsNotNone(split)
        assert split is not None
        tr_idx, va_idx = split
        tr_set = set(tr_idx.tolist())
        va_set = set(va_idx.tolist())

        # Strictly disjoint train and val
        self.assertEqual(len(tr_set & va_set), 0)

        # Val contains rows from ALL 4 tasks (fixing the 100% Task-#4-only flat tail bug!)
        for t_idx, (t_start, t_end) in enumerate(task_ranges):
            va_in_task = [i for i in va_idx.tolist() if t_start <= i < t_end]
            tr_in_task = [i for i in tr_idx.tolist() if t_start <= i < t_end]
            self.assertGreater(len(va_in_task), 0, f"Task {t_idx} missing from validation split!")
            self.assertGreater(len(tr_in_task), 0, f"Task {t_idx} missing from training split!")

        # Zero causal/embargo leakage inside EVERY (task, target, horizon) slice!
        for s, e, h in slices:
            tr_s = [i for i in tr_idx.tolist() if s <= i < e]
            va_s = [i for i in va_idx.tolist() if s <= i < e]
            self.assertGreater(len(tr_s), 0)
            self.assertGreater(len(va_s), 0)
            # Every train index strictly precedes every val index with >= h full skipped embargo rows
            self.assertLess(max(tr_s), min(va_s))
            skipped = min(va_s) - max(tr_s) - 1
            self.assertGreaterEqual(skipped, h, f"embargo gap {skipped} < horizon h={h} on slice [{s},{e})")

    def test_per_series_embargo_split_short_series_and_nan_remap_and_flat_fallback(self) -> None:
        # Short series (len=10, h=12) cannot satisfy causal embargo -> stays in train (0 val rows, 0 leakage)
        slices = [(0, 100, 6), (100, 110, 12), (110, 210, 1)]
        split = worker_main_mod._per_series_embargo_split(210, series_slices=slices, val_frac=0.15)
        self.assertIsNotNone(split)
        assert split is not None
        tr_idx, va_idx = split
        va_short = [i for i in va_idx.tolist() if 100 <= i < 110]
        tr_short = [i for i in tr_idx.tolist() if 100 <= i < 110]
        self.assertEqual(va_short, [])
        self.assertEqual(tr_short, list(range(100, 110)))

        # Non-finite y rows remap slice boundaries accurately
        y = np.ones(100, dtype=np.float64)
        y[[5, 10, 60]] = np.nan
        remapped = worker_main_mod._align_series_slices_to_y([(0, 50, 1), (50, 100, 6)], y)
        self.assertEqual(remapped, [(0, 48, 1), (48, 97, 6)])

        # Flat fallback when series_slices is None/empty preserves legacy single-series behavior
        flat_split = worker_main_mod._per_series_embargo_split(
            200,
            series_slices=None,
            val_frac=0.15,
            default_flat_embargo=10,
        )
        self.assertIsNotNone(flat_split)
        assert flat_split is not None
        f_tr, f_va = flat_split
        self.assertEqual(f_tr.tolist(), list(range(0, 160)))
        self.assertEqual(f_va.tolist(), list(range(170, 200)))

    def test_fit_pytorch_tabm_and_realmlp_fallback_use_per_series_split_with_all_tasks_in_train_and_val(
        self,
    ) -> None:
        # Build 4 tasks of 100 rows each where feature col 0 encodes task_id in {0, 1, 2, 3}
        # and Task 3 (last 100 rows) has a +1000 shift — under flat 15% tail split, val would be 100% task 3!
        n_per_task = 100
        series_slices = [
            (0, 100, 1),
            (100, 200, 4),
            (200, 300, 6),
            (300, 400, 12),
        ]
        rng = np.random.default_rng(7)
        xs = []
        ys = []
        for t_idx in range(4):
            x_t = rng.normal(0.0, 1.0, size=(n_per_task, 4))
            x_t[:, 0] = float(t_idx)  # exact task tag in col 0
            y_t = 0.5 * x_t[:, 1] - 0.3 * x_t[:, 2] + 0.05 * rng.normal(size=n_per_task)
            if t_idx == 3:
                x_t[:, 3] += 1000.0
            xs.append(x_t)
            ys.append(y_t)
        x_all = np.vstack(xs)
        y_all = np.concatenate(ys)

        seen_train_tensors: list[np.ndarray] = []
        seen_val_tensors: list[np.ndarray] = []

        class _FakeTensor:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = np.asarray(arr, dtype=np.float32)
                self.shape = self._arr.shape

            def __getitem__(self, idx: Any) -> _FakeTensor:
                if isinstance(idx, _FakeTensor):
                    return _FakeTensor(self._arr[idx._arr.astype(np.int64)])
                return _FakeTensor(self._arr[idx])

            def unsqueeze(self, axis: int) -> _FakeTensor:
                return _FakeTensor(np.expand_dims(self._arr, axis=axis))

            def expand_as(self, other: _FakeTensor) -> _FakeTensor:
                return _FakeTensor(np.broadcast_to(self._arr, other.shape).copy())

            def mean(self, dim: int | None = None) -> _FakeTensor:
                return _FakeTensor(np.mean(self._arr, axis=dim))

            def item(self) -> float:
                return float(np.mean(self._arr))

            def detach(self) -> _FakeTensor:
                return self

            def cpu(self) -> _FakeTensor:
                return self

            def clone(self) -> _FakeTensor:
                return _FakeTensor(self._arr.copy())

            def to(self, _dev: Any) -> _FakeTensor:
                return self

            def numpy(self) -> np.ndarray:
                return self._arr.copy()

            def backward(self) -> None:
                return None

            def __add__(self, other: Any) -> _FakeTensor:
                o = other._arr if isinstance(other, _FakeTensor) else other
                return _FakeTensor(self._arr + o)

            def __truediv__(self, other: Any) -> _FakeTensor:
                o = other._arr if isinstance(other, _FakeTensor) else other
                return _FakeTensor(self._arr / o)

            def __mul__(self, other: Any) -> _FakeTensor:
                o = other._arr if isinstance(other, _FakeTensor) else other
                return _FakeTensor(self._arr * o)

        class _FakeNet:
            def __init__(self) -> None:
                self._w = _FakeTensor(np.ones((2,), dtype=np.float32))

            def to(self, _dev: Any) -> _FakeNet:
                return self

            def parameters(self) -> list[Any]:
                return [self._w]

            def train(self) -> None:
                return None

            def eval(self) -> None:
                return None

            def state_dict(self) -> dict[str, _FakeTensor]:
                return {"w": self._w}

            def load_state_dict(self, sd: dict[str, _FakeTensor]) -> None:
                self._w = sd["w"]

            def __call__(self, x_t: _FakeTensor) -> _FakeTensor:
                return _FakeTensor(np.zeros((x_t.shape[0], 2, 1), dtype=np.float32))

        class _FakeOpt:
            def __init__(self, _params: Any, **_kw: Any) -> None:
                self.param_groups = [{"lr": 1e-3}]

            def zero_grad(self, **_kw: Any) -> None:
                return None

            def step(self) -> None:
                return None

        def _fake_tensor(arr: np.ndarray, **_kw: Any) -> _FakeTensor:
            np_arr = np.asarray(arr, dtype=np.float32)
            # Capture Phase-1 xt (4 cols) and xv (4 cols)
            if np_arr.ndim == 2 and np_arr.shape[1] == 4:
                if np_arr.shape[0] > 100:
                    seen_train_tensors.append(np_arr.copy())
                else:
                    seen_val_tensors.append(np_arr.copy())
            return _FakeTensor(np_arr)

        class _NoGrad:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *_a: Any) -> None:
                return None

        fake_nn = types.SimpleNamespace(
            SmoothL1Loss=lambda beta=0.5: (lambda _a, _b: _FakeTensor(np.array(0.25, dtype=np.float32))),
            utils=types.SimpleNamespace(clip_grad_norm_=lambda _p, _m: None),
        )
        fake_torch = types.SimpleNamespace(
            float32="f32",
            device=lambda d: types.SimpleNamespace(type=str(d)),
            tensor=_fake_tensor,
            randperm=lambda n, device=None: _FakeTensor(np.arange(n, dtype=np.int64)),
            no_grad=lambda: _NoGrad(),
            optim=types.SimpleNamespace(AdamW=_FakeOpt),
            nn=fake_nn,
            manual_seed=lambda _s: None,
            cuda=types.SimpleNamespace(is_available=lambda: False),
        )

        with (
            mock.patch.dict(sys.modules, {"torch": fake_torch, "torch.nn": fake_nn, "pytabkit": None}),
            mock.patch.object(worker_main_mod, "_build_pytorch_tabm_net", return_value=_FakeNet()),
        ):
            entry = worker_main_mod._fit_pytorch_tabm(
                x_all,
                y_all,
                device="cpu",
                seed=0,
                config={"epochs": 4, "patience": 4, "refit_full": False},
                series_slices=series_slices,
            )
            # Also verify realmlp fallback threads series_slices through _fit_tabular_estimator cleanly
            fb_entry = worker_main_mod._fit_tabular_estimator(
                "realmlp",
                x_all,
                y_all,
                device="cpu",
                config={"epochs": 4, "patience": 4, "refit_full": False},
                seed=0,
                series_slices=series_slices,
            )

        # Expected split counts: 4 series of 100 with val_n=15 each -> n_val=60;
        # embargo sums = 1 + 4 + 6 + 12 = 23 -> n_train = 400 - 60 - 23 = 317!
        self.assertEqual(int(entry["metrics"]["n_val"]), 60)
        self.assertEqual(int(entry["metrics"]["n_train"]), 317)
        self.assertEqual(int(fb_entry["metrics"]["n_val"]), 60)
        self.assertEqual(int(fb_entry["metrics"]["n_train"]), 317)

        # Reconstruct unscaled task IDs in Phase-1 val tensor: ALL 4 distinct task tags appear!
        val_col0_scaled = seen_val_tensors[0][:, 0]
        unscaled_val_tasks = np.round(val_col0_scaled * entry["std"][0] + entry["mean"][0]).astype(int)
        self.assertEqual(set(unscaled_val_tasks.tolist()), {0, 1, 2, 3})
        for t_idx in range(4):
            self.assertEqual(int(np.sum(unscaled_val_tasks == t_idx)), 15)

    def test_fit_gbdt_columns_embargo_val_split_uses_series_slices_and_strips_kwarg(self) -> None:
        series_slices = [(0, 100, 1), (100, 200, 6), (200, 300, 12), (300, 400, 24)]
        rng = np.random.default_rng(11)
        x_all = rng.normal(size=(400, 3))
        for t_idx in range(4):
            x_all[t_idx * 100 : (t_idx + 1) * 100, 0] = float(t_idx)
        y_all = 0.7 * x_all[:, 1] + 0.1 * rng.normal(size=400)

        captured_init_kwargs: list[dict[str, Any]] = []
        captured_probe_eval_tasks: list[set[int]] = []
        captured_probe_sizes: list[tuple[int, int]] = []

        class _FakeLGBMRegressor:
            def __init__(self, **kw: Any) -> None:
                captured_init_kwargs.append(dict(kw))
                self.best_iteration_ = 25

            def fit(self, x_tr: np.ndarray, _y_tr: np.ndarray, **kw: Any) -> _FakeLGBMRegressor:
                eval_set = kw.get("eval_set")
                if eval_set:
                    x_va = eval_set[0][0]
                    captured_probe_sizes.append((int(x_tr.shape[0]), int(x_va.shape[0])))
                    captured_probe_eval_tasks.append(set(np.round(x_va[:, 0]).astype(int).tolist()))
                return self

        fake_lgb = types.SimpleNamespace(
            LGBMRegressor=_FakeLGBMRegressor,
            early_stopping=lambda _n, verbose=False: ("es", _n, verbose),
        )
        with mock.patch.dict(sys.modules, {"lightgbm": fake_lgb}):
            res = worker_main_mod._fit_tabular_estimator(
                "lightgbm",
                x_all,
                y_all,
                device="cpu",
                config={"n_estimators": 100, "series_slices": series_slices},
                seed=0,
            )

        self.assertEqual(res["kind"], "lightgbm")
        # series_slices MUST be stripped before reaching LGBMRegressor.__init__
        for kw in captured_init_kwargs:
            self.assertNotIn("series_slices", kw)
        # Early-stopping probe eval_set MUST contain rows from ALL 4 tasks!
        self.assertEqual(len(captured_probe_eval_tasks), 1)
        self.assertEqual(captured_probe_eval_tasks[0], {0, 1, 2, 3})
        # Embargo sums = 1 + 6 + 12 + 24 = 43, val = 15 * 4 = 60 -> train = 400 - 60 - 43 = 297
        self.assertEqual(captured_probe_sizes[0], (297, 60))

    def test_broker_train_standalone_forwards_series_slices_from_feature_schema(self) -> None:
        items = _make_multitask_prefix_items(n_tasks=2, n_steps=60)
        x_mat, y_vec, fschema = tf_mod.build_tabular_train_dataset(items)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=cache_mod.ModelCache(root / "cache"),
                artifacts=artifacts_mod.ArtifactStore(root / "artifacts"),
            )
            captured_payloads: list[dict[str, Any]] = []

            def _fake_worker_call(
                op: str, meta: dict[str, Any], _arrays: Any, **_kw: Any
            ) -> tuple[dict[str, Any], dict[str, Any]]:
                captured_payloads.append({"op": op, **meta})
                out_dir = Path(meta["output_dir"])
                wpath = out_dir / "weights.safetensors"
                worker_main_mod._save_safetensors(
                    wpath,
                    {"constant_values": np.array([0.0], dtype=np.float64), "was_1d": np.array([1], dtype=np.int64)},
                    metadata={"trainer": "tabm", "kind": "constant_tabular"},
                )
                return (
                    {
                        "weights_path": str(wpath),
                        "weights_filename": wpath.name,
                        "config": dict(meta.get("config") or {}),
                        "metrics": {"device_used": "cpu"},
                        "backend": "pytorch_tabm:cpu",
                        "device_used": "cpu",
                    },
                    {},
                )

            try:
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker_call):
                    broker.train_standalone(
                        name="tabm_test",
                        kind="tabular_regressor",
                        trainer="tabm",
                        train_data={"X_train": x_mat, "y_train": y_vec},
                        feature_schema=fschema,
                        config={"epochs": 4},
                        train_tasks=["task_0", "task_1"],
                    )
            finally:
                broker.close()

            self.assertEqual(len(captured_payloads), 1)
            self.assertEqual(captured_payloads[0]["op"], "train_standalone")
            self.assertEqual(captured_payloads[0]["series_slices"], fschema["series_slices"])


class TestV25Task3HardenDirHasModelFilesAndHubFallback(unittest.TestCase):
    """Task 3 [P2]: Reject broken/escaping symlinks & config-only dirs; add HF Hub fallback to Chronos & TimesFM."""

    def test_dir_has_model_files_rejects_config_only_and_symlinks_across_catalog_probe_and_worker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "outside"
            outside.mkdir()
            outside_weights = outside / "model.safetensors"
            outside_weights.write_bytes(b"real-outside-weights")

            # (a) Config-only dir (config.json + index json, 0 weight files) -> MUST be False!
            cfg_only = root / "cfg_only"
            cfg_only.mkdir()
            (cfg_only / "config.json").write_text('{"model_type": "chronos"}', encoding="utf-8")
            (cfg_only / "model.safetensors.index.json").write_text('{"weight_map": {}}', encoding="utf-8")

            # (b) Broken symlink with weight suffix -> MUST be False!
            broken_lnk = root / "broken_lnk"
            broken_lnk.mkdir()
            (broken_lnk / "model.safetensors").symlink_to(root / "does_not_exist.safetensors")

            # (c) Escaping symlink pointing to valid external weight file -> MUST be False!
            escape_lnk = root / "escape_lnk"
            escape_lnk.mkdir()
            (escape_lnk / "model.safetensors").symlink_to(outside_weights)

            # (d) Symlinked subdirectory pointing outside -> MUST be False!
            sub_lnk = root / "sub_lnk"
            sub_lnk.mkdir()
            (sub_lnk / "weights_dir").symlink_to(outside)

            # (e) Zero-byte regular weight file -> MUST be False!
            empty_wt = root / "empty_wt"
            empty_wt.mkdir()
            (empty_wt / "model.safetensors").write_bytes(b"")

            # (f) Real regular non-empty weight files across supported weight extensions -> True!
            real_dirs: list[Path] = []
            for ext in (".safetensors", ".bin", ".pt", ".ckpt", ".onnx", ".gguf", ".npz", ".joblib", ".pkl"):
                d = root / f"real_{ext.lstrip('.')}"
                d.mkdir()
                (d / f"weights{ext}").write_bytes(b"payload")
                real_dirs.append(d)

            for bad_dir in (cfg_only, broken_lnk, escape_lnk, sub_lnk, empty_wt):
                self.assertFalse(catalog_mod._dir_has_model_files(bad_dir), f"catalog accepted {bad_dir.name}")
                self.assertFalse(worker_main_mod._dir_has_model_files(bad_dir), f"worker accepted {bad_dir.name}")

            for good_dir in real_dirs:
                self.assertTrue(catalog_mod._dir_has_model_files(good_dir), f"catalog rejected {good_dir.name}")
                self.assertTrue(worker_main_mod._dir_has_model_files(good_dir), f"worker rejected {good_dir.name}")

            # Verify catalog._PROBE_SNIPPET subprocess also rejects config-only & escaping symlinks!
            acq_root = root / "acquired_models"
            acq_root.mkdir()
            (acq_root / "amazon__chronos-2").mkdir()
            (acq_root / "amazon__chronos-2" / "config.json").write_text("{}", encoding="utf-8")
            (acq_root / "google__timesfm-2.5-200m-pytorch").mkdir()
            (acq_root / "google__timesfm-2.5-200m-pytorch" / "model.safetensors").symlink_to(outside_weights)
            (acq_root / "NX-AI__TiRex-2").mkdir()
            (acq_root / "NX-AI__TiRex-2" / "model.ckpt").write_bytes(b"real-ckpt")

            hf_hub = root / "empty_hf_hub"
            hf_hub.mkdir()
            repos = ["amazon/chronos-2", "google/timesfm-2.5-200m-pytorch", "NX-AI/TiRex-2"]
            env = {
                **os.environ,
                "HF_HUB_CACHE": str(hf_hub),
                "HF_HOME": str(root / "hf_home"),
                "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root),
            }
            proc = subprocess.run(
                [sys.executable, "-c", catalog_mod._PROBE_SNIPPET, json.dumps(repos), str(acq_root)],
                capture_output=True,
                text=True,
                env=env,
                timeout=20,
                check=True,
            )
            parsed = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertFalse(parsed["cached_repos"]["amazon/chronos-2"])
            self.assertFalse(parsed["cached_repos"]["google/timesfm-2.5-200m-pytorch"])
            self.assertTrue(parsed["cached_repos"]["NX-AI/TiRex-2"])

            # Verify worker_main._resolve_acquired_hf_source does NOT let config-only or symlink dirs shadow HF Hub!
            with mock.patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root)}, clear=False):
                self.assertEqual(
                    worker_main_mod._resolve_acquired_hf_source("amazon/chronos-2"),
                    "amazon/chronos-2",
                )
                self.assertEqual(
                    worker_main_mod._resolve_acquired_hf_source("google/timesfm-2.5-200m-pytorch"),
                    "google/timesfm-2.5-200m-pytorch",
                )
                self.assertEqual(
                    worker_main_mod._resolve_acquired_hf_source("NX-AI/TiRex-2"),
                    str((acq_root / "NX-AI__TiRex-2").resolve()),
                )

    def test_load_chronos_and_load_timesfm_fallback_to_repo_id_when_acquired_dir_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            acq_root = Path(tmp) / "acquired_models"
            ch_dir = acq_root / "amazon__chronos-2"
            ch_dir.mkdir(parents=True)
            (ch_dir / "model.safetensors").write_bytes(b"corrupt-partial")
            tf_dir = acq_root / "google__timesfm-2.5-200m-pytorch"
            tf_dir.mkdir(parents=True)
            (tf_dir / "model.safetensors").write_bytes(b"corrupt-partial")

            ch_attempts: list[str] = []
            tf_attempts: list[str] = []

            class _FakeChronosPipe:
                @classmethod
                def from_pretrained(cls, src: str, **_kw: Any) -> _FakeChronosPipe:
                    ch_attempts.append(src)
                    if src == str(ch_dir.resolve()):
                        raise OSError("missing config.json in partial acquired dir")
                    return cls()

            class _FakeTimesFM:
                @classmethod
                def from_pretrained(cls, src: str, **_kw: Any) -> _FakeTimesFM:
                    tf_attempts.append(src)
                    if src == str(tf_dir.resolve()):
                        raise RuntimeError("corrupt safetensors header")
                    return cls()

                def compile(self, _cfg: Any) -> None:
                    return None

            class _FakeForecastConfig:
                def __init__(self, **_kw: Any) -> None:
                    pass

            fake_torch = types.SimpleNamespace(
                bfloat16="bf16",
                float32="f32",
                cuda=types.SimpleNamespace(is_bf16_supported=lambda: False, is_available=lambda: False),
                set_float32_matmul_precision=lambda _m: None,
            )
            fake_chronos = types.SimpleNamespace(BaseChronosPipeline=_FakeChronosPipe)
            fake_timesfm = types.SimpleNamespace(
                TimesFM_2p5_200M_torch=_FakeTimesFM,
                ForecastConfig=_FakeForecastConfig,
            )

            old_cache = dict(worker_main_mod._MODEL_CACHE)
            old_fb = dict(worker_main_mod._MODEL_HF_FALLBACK_INFO)
            worker_main_mod._MODEL_CACHE.clear()
            worker_main_mod._MODEL_HF_FALLBACK_INFO.clear()
            try:
                with (
                    mock.patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root)}, clear=False),
                    mock.patch.dict(
                        sys.modules,
                        {"torch": fake_torch, "chronos": fake_chronos, "timesfm": fake_timesfm},
                    ),
                ):
                    pipe = worker_main_mod._load_chronos("amazon/chronos-2", "cpu")
                    model = worker_main_mod._load_timesfm("cpu")
            finally:
                worker_main_mod._MODEL_CACHE.clear()
                worker_main_mod._MODEL_CACHE.update(old_cache)
                worker_main_mod._MODEL_HF_FALLBACK_INFO.clear()
                worker_main_mod._MODEL_HF_FALLBACK_INFO.update(old_fb)

            self.assertIsInstance(pipe, _FakeChronosPipe)
            self.assertIsInstance(model, _FakeTimesFM)
            self.assertEqual(ch_attempts, [str(ch_dir.resolve()), "amazon/chronos-2"])
            self.assertEqual(tf_attempts, [str(tf_dir.resolve()), "google/timesfm-2.5-200m-pytorch"])

    def test_worker_main_keeps_zero_unconditional_ecogym_imports(self) -> None:
        src_path = Path(worker_main_mod.__file__).resolve()
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("ecogym"), f"top-level ecogym import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod_name = node.module or ""
                self.assertFalse(mod_name.startswith("ecogym"), f"top-level ecogym import: {mod_name}")


class TestV25Task4PredictArtifactDeviceUsedPropagation(unittest.TestCase):
    """Task 4 [P2]: Propagate device_used on predict_artifact through broker -> judge -> runner."""

    def test_broker_predict_artifact_and_handle_judge_call_propagate_device_on_miss_and_lru_hit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = cache_mod.ModelCache(root / "cache")
            store = artifacts_mod.ArtifactStore(root / "artifacts")
            broker = broker_mod.ModelBroker(device="cuda", cache=cache, artifacts=store)

            # Save a standalone PyTorch-style safetensors artifact
            wpath = root / "weights.safetensors"
            worker_main_mod._save_safetensors(
                wpath,
                {"constant_values": np.array([1.25], dtype=np.float64), "was_1d": np.array([1], dtype=np.int64)},
                metadata={"trainer": "tabm", "kind": "constant_tabular"},
            )
            mf = store.save(
                name="gpu_tabm_art",
                kind="tabular_regressor",
                trainer="tabm",
                weights=wpath,
                weights_filename="weights.safetensors",
                config={},
                train_tasks=["synthetic"],
                device_used="cuda",
            )
            x_test = np.ones((3, 4), dtype=np.float64)

            def _fake_worker_predict(
                op: str, _meta: dict[str, Any], _arrays: Any, **_kw: Any
            ) -> tuple[dict[str, Any], dict[str, Any]]:
                self.assertEqual(op, "predict_artifact")
                return (
                    {"output_kind": "array", "device": "cuda", "device_used": "cuda"},
                    {"predictions": np.array([1.25, 1.25, 1.25], dtype=np.float64)},
                )

            spec_call = {"targets": ["y"], "horizons": [1]}
            try:
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker_predict) as m_call:
                    # 1) Direct broker.predict_artifact keeps 2-tuple (out, hit) + populates meta_out on miss & hit
                    meta_miss: dict[str, Any] = {}
                    out1, hit1 = broker.predict_artifact(
                        mf["digest"], {"X_test": x_test}, spec=spec_call, meta_out=meta_miss
                    )
                    self.assertFalse(hit1)
                    self.assertEqual(out1.shape, (3,))
                    self.assertEqual(meta_miss.get("device"), "cuda")
                    self.assertEqual(meta_miss.get("device_used"), "cuda")

                    meta_hit: dict[str, Any] = {}
                    out2, hit2 = broker.predict_artifact(
                        mf["digest"], {"X_test": x_test}, spec=spec_call, meta_out=meta_hit
                    )
                    self.assertTrue(hit2)
                    self.assertEqual(out2.shape, (3,))
                    self.assertEqual(meta_hit.get("device"), "cuda")
                    self.assertEqual(meta_hit.get("device_used"), "cuda")
                    self.assertEqual(m_call.call_count, 1)

                    # 2) handle_judge_call returns device & device_used on BOTH LRU hit and fresh miss!
                    ipc_dir = root / "judge_ipc"
                    ipc_dir.mkdir()
                    req_npz = ipc_dir / "req1.npz"
                    np.savez(req_npz, X_test=x_test)
                    resp_hit = broker.handle_judge_call(
                        "predict_artifact",
                        {"digest": mf["digest"], "ipc_file": "req1.npz"},
                        session_id="s1",
                        ipc_dir=ipc_dir,
                        stage="calibration_uq",
                        columns=["y"],
                        fit_time=np.arange(10),
                        fit_values=np.zeros((10, 1)),
                        stage_time=np.arange(10, 15),
                        stage_values=np.zeros((5, 1)),
                        step="1h",
                        spec=spec_call,
                        position=0,
                    )
                    self.assertTrue(resp_hit["ok"], resp_hit)
                    self.assertTrue(resp_hit["cache_hit"])
                    self.assertEqual(resp_hit["device"], "cuda")
                    self.assertEqual(resp_hit["device_used"], "cuda")

                    # Fresh miss via handle_judge_call
                    req_npz2 = ipc_dir / "req2.npz"
                    np.savez(req_npz2, X_test=x_test * 2.0)
                    resp_miss = broker.handle_judge_call(
                        "predict_artifact",
                        {"digest": mf["digest"], "ipc_file": "req2.npz"},
                        session_id="s1",
                        ipc_dir=ipc_dir,
                        stage="calibration_uq",
                        columns=["y"],
                        fit_time=np.arange(10),
                        fit_values=np.zeros((10, 1)),
                        stage_time=np.arange(10, 15),
                        stage_values=np.zeros((5, 1)),
                        step="1h",
                        spec=spec_call,
                        position=1,
                    )
                    self.assertTrue(resp_miss["ok"], resp_miss)
                    self.assertFalse(resp_miss["cache_hit"])
                    self.assertEqual(resp_miss["device"], "cuda")
                    self.assertEqual(resp_miss["device_used"], "cuda")
                    self.assertEqual(m_call.call_count, 2)
            finally:
                broker.close()

    def test_worker_main_predict_from_artifact_emits_device_used(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wpath = Path(tmp) / "weights.safetensors"
            worker_main_mod._save_safetensors(
                wpath,
                {"constant_values": np.array([2.5], dtype=np.float64), "was_1d": np.array([1], dtype=np.int64)},
                metadata={"trainer": "builtin_ridge_mlp", "kind": "constant_tabular"},
            )
            out_arrays, meta = worker_main_mod._predict_from_artifact(
                wpath,
                {"trainer": "builtin_ridge_mlp", "kind": "tabular_regressor", "config": {}},
                {"X_test": np.ones((2, 3), dtype=np.float64)},
                device="cpu",
            )
            self.assertEqual(out_arrays["predictions"].shape, (2,))
            self.assertEqual(meta["device"], "cpu")
            self.assertEqual(meta["device_used"], "cpu")

    def test_judge_session_and_report_of_propagate_model_tool_device_used_contract(self) -> None:
        # 1) _await_predictor_reply records devices from broker responses into session.model_tool_devices_used
        with tempfile.TemporaryDirectory() as tmp:
            ipc_dir = Path(tmp) / "ipc"
            ipc_dir.mkdir()
            sent_wires: list[dict[str, Any]] = []
            incoming = iter([
                {"op": "tool_call", "call_id": "c1", "method": "predict_artifact", "payload": {}},
                {"op": "tool_call", "call_id": "c2", "method": "predict_artifact", "payload": {}},
                {"op": "forecast", "values": {"y": [1.0]}},
            ])

            class _FakeProg:
                def reply(self, _timeout: float, _cancel: Any) -> dict[str, Any] | None:
                    return next(incoming, None)

                def send(self, obj: dict[str, Any]) -> bool:
                    sent_wires.append(obj)
                    return True

            fake_session = types.SimpleNamespace(
                stop_if_cancelled=lambda: None,
                deadline=time.monotonic() + 60.0,
                program=_FakeProg(),
                models_active=True,
                ipc_dir=ipc_dir,
                expected_ipc_dir=ipc_dir.resolve(),
                session_id="sess-1",
                broker=object(),
                model_context=object(),
                stream=types.SimpleNamespace(stage="calibration_uq"),
                step="1h",
                spec={"targets": ["y"], "horizons": [1]},
                cancel=None,
                tool_call_limit=30.0,
                warmup_call_limit=60.0,
                max_tool_extension=60.0,
                tool_extension_used=0.0,
                limit=[time.monotonic() + 60.0],
                model_tool_seconds=0.0,
                slot_wait_seconds=0.0,
                model_cache_hits=0,
                model_cache_misses=0,
                model_tool_error_count=0,
                model_tool_errors=[],
                last_model_tool_error=None,
                model_tool_devices_used=set(),
                collect_stage_telemetry=False,
            )

            call_responses = iter([
                {
                    "ok": True,
                    "result": {"output_kind": "array"},
                    "cache_hit": False,
                    "device": "cpu",
                    "device_used": "cpu",
                },
                {
                    "ok": True,
                    "result": {"output_kind": "forecasts", "forecasts": {"y": [1.0]}},
                    "cache_hit": True,
                    "device": "cuda:0",
                    "device_used": "cuda:0",
                },
            ])
            with mock.patch.object(
                judge_mod, "_execute_judge_tool_call", side_effect=lambda **_kw: next(call_responses)
            ):
                final_msg = judge_mod._await_predictor_reply(fake_session, 10.0, 0)  # type: ignore[arg-type]

            self.assertEqual(final_msg, {"op": "forecast", "values": {"y": [1.0]}})
            self.assertEqual(fake_session.model_cache_hits, 1)
            self.assertEqual(fake_session.model_cache_misses, 1)
            self.assertEqual(fake_session.model_tool_devices_used, {"cpu", "cuda"})

        # 2) report_of emits exact cross-branch contract: model_tool_device_used & model_tool_devices_used
        bench = synthetic_bench()
        stage_data = bench.stage("calibration_uq")
        ev = judge_mod.missing(stage_data)

        rep_none = judge_mod.report_of(bench, ev, None)
        self.assertIsNone(rep_none["model_tool_device_used"])
        self.assertEqual(rep_none["model_tool_devices_used"], [])

        run_cpu_cuda = judge_mod.Run(
            predicted=np.zeros((len(bench.task.target_names), len(bench.task.horizons), stage_data.size)),
            status="ok",
            errors=[],
            fit_seconds=0.1,
            seconds=1.2,
            stderr="",
            model_tool_seconds=0.8,
            model_tool_device_used="cuda",
            model_tool_devices_used=["cpu", "cuda"],
        )
        rep_cuda = judge_mod.report_of(bench, ev, run_cpu_cuda)
        self.assertEqual(rep_cuda["model_tool_device_used"], "cuda")
        self.assertEqual(rep_cuda["model_tool_devices_used"], ["cpu", "cuda"])

        # tools._summary preserves both keys cleanly
        summary = tools_mod._summary(rep_cuda)
        self.assertEqual(summary["model_tool_device_used"], "cuda")
        self.assertEqual(summary["model_tool_devices_used"], ["cpu", "cuda"])

        # CPU-only run -> "cpu", ["cpu"]
        run_cpu = judge_mod.Run(
            predicted=np.zeros((len(bench.task.target_names), len(bench.task.horizons), stage_data.size)),
            status="ok",
            errors=[],
            fit_seconds=0.1,
            seconds=0.5,
            stderr="",
            model_tool_seconds=0.2,
            model_tool_devices_used=["cpu"],
        )
        rep_cpu = judge_mod.report_of(bench, ev, run_cpu)
        self.assertEqual(rep_cpu["model_tool_device_used"], "cpu")
        self.assertEqual(rep_cpu["model_tool_devices_used"], ["cpu"])

    def test_runner_surfaces_model_tool_device_used_in_scored_finished_stats_and_ledger(self) -> None:
        bench = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ledger_path = tmp_path / "ledger.sqlite"
            fake_runtime = Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=tmp_path / "node",
                dsh=tmp_path / "dsh",
            )
            fake_runtime.dsh.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_gw = Gateway(key="sk-test", token="tok", log_path=tmp_path / "gw.jsonl")

            def _fake_run_agent(*, root: Path, on_start: Any, on_close: Any, **_kw: Any) -> Session:
                on_start({"dsh": "0.0.1", "profile": "test"})
                on_close()
                return Session(
                    status="finished",
                    exit_code=0,
                    killed=False,
                    seconds=25.0,
                    tokens=500,
                    metered_tokens=200,
                    llm_calls=2,
                    answered_calls=2,
                    failed_calls=0,
                    refused_calls=0,
                    final_text="done",
                    trajectory={"dir": str(tmp_path / "traj"), "files": {"workspace.tar.gz": "ok"}},
                    activity={},
                )

            def _fake_starting_program(
                _bench: Any, root: Path, _runtime: Any, _limits: Any, *, programs: Path, **_kw: Any
            ) -> dict[str, Any]:
                start_dir = programs / "start"
                start_dir.mkdir(parents=True, exist_ok=True)
                start_dig = tools_mod.snapshot(root / "work" / "submission", start_dir)
                return {
                    "digest": start_dig,
                    "healthy": True,
                    "program": str(start_dir),
                    "local": {"score": 0.1, "status": "ok"},
                    "report": {"stage": "calibration_uq", "score": 0.1, "status": "ok"},
                    "start": True,
                }

            fake_scored_report = {
                "stage": "model_selection",
                "judge_protocol": "causal_stream/3",
                "status": "ok",
                "origins": 10,
                "score": 0.25,
                "interval": [0.1, 0.4],
                "coverage": 1.0,
                "cells": {},
                "fit_seconds": 0.2,
                "seconds": 3.5,
                "python_seconds": 0.5,
                "model_tool_seconds": 3.0,
                "model_cache_hits": 2,
                "model_cache_misses": 1,
                "model_tool_error_count": 0,
                "model_tool_device_used": "cuda",
                "model_tool_devices_used": ["cpu", "cuda"],
                "errors": [],
            }

            with (
                mock.patch.dict(os.environ, {"ECOGYM_HOME": str(tmp_path / "home")}, clear=False),
                mock.patch.object(runner_mod, "discover_runtime", return_value=fake_runtime),
                mock.patch.object(runner_mod, "make_gateway", return_value=fake_gw),
                mock.patch.object(runner_mod, "starting_program", side_effect=_fake_starting_program),
                mock.patch.object(runner_mod, "export_visible", return_value={"rows": 100, "boundaries": {}}),
                mock.patch.object(runner_mod, "task_brief", return_value="# TASK"),
                mock.patch.object(runner_mod, "provision_start_backup", return_value=None),
                mock.patch.object(runner_mod, "run_agent", side_effect=_fake_run_agent),
                mock.patch.object(runner_mod, "judge_steady", return_value=(dict(fake_scored_report), object())),
                mock.patch.object(runner_mod, "reference_scores", return_value={}),
                mock.patch.object(runner_mod, "save_predictions", return_value=tmp_path / "scored.npz"),
                mock.patch.object(runner_mod, "file_digest", return_value="pred-digest"),
            ):
                (tmp_path / "scored.npz").write_bytes(b"npz")
                res = run_episode(EpisodeConfig(task="synthetic", minutes=10.0), ledger_path, bench=bench)

            # Check return payload: scored, top-level, and stats
            self.assertEqual(res["scored"]["model_tool_device_used"], "cuda")
            self.assertEqual(res["scored"]["model_tool_devices_used"], ["cpu", "cuda"])
            self.assertEqual(res["model_tool_device_used"], "cuda")
            self.assertEqual(res["model_tool_devices_used"], ["cpu", "cuda"])
            self.assertEqual(res["stats"]["model_tool_device_used"], "cuda")
            self.assertEqual(res["stats"]["model_tool_devices_used"], ["cpu", "cuda"])

            # Check persisted ledger events carry exact same contract
            with Ledger(ledger_path) as ledger:
                scored_ev = next(e.body for e in ledger.events(res["episode"]) if e.kind == "episode_scored")
                fin_ev = next(e.body for e in ledger.events(res["episode"]) if e.kind == "episode_finished")
                self.assertEqual(scored_ev["model_tool_device_used"], "cuda")
                self.assertEqual(scored_ev["model_tool_devices_used"], ["cpu", "cuda"])
                self.assertEqual(fin_ev["model_tool_device_used"], "cuda")
                self.assertEqual(fin_ev["model_tool_devices_used"], ["cpu", "cuda"])
                self.assertEqual(fin_ev["stats"]["model_tool_device_used"], "cuda")
                self.assertEqual(fin_ev["stats"]["model_tool_devices_used"], ["cpu", "cuda"])


if __name__ == "__main__":
    unittest.main()
