"""V19 whole-repo audit regression tests for src/ecogym/evolution/evolver.py (all 8 bugs)."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes.agent import Cancelled
from ecogym.episodes.judge import Limits
from ecogym.episodes.models import ArtifactStore, ModelToolsConfig, ModelToolsContext
from ecogym.episodes.sandbox import discover_runtime
from ecogym.evaluation.harness import Bench
from ecogym.evolution import evolver
from ecogym.evolution.evolver import (
    EvolverSettings,
    EvolverTools,
    _seed_stepping_stone_slot,
    _transplant_template,
    copy_tree,
    probe_future_sensitivity_warnings,
    run_evolver,
)
from ecogym.evolution.fold import fold
from ecogym.harness import Harness, normalize
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.task.spec import Target
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


class _FakeCol:
    def __init__(self, vals: np.ndarray) -> None:
        self._arr = np.asarray(vals, dtype=np.float64)

    def to_numpy(self, dtype=None, copy: bool = False) -> np.ndarray:
        out = np.asarray(self._arr, dtype=dtype if dtype is not None else np.float64)
        return out.copy() if copy else out

    @property
    def iloc(self):
        return self._arr

    def __len__(self) -> int:
        return int(self._arr.shape[0])


class _FakeIloc:
    def __init__(self, df: _FakeFrame) -> None:
        self._df = df

    def __getitem__(self, sl):
        if isinstance(sl, slice):
            return _FakeFrame(
                {c: self._df._data[c][sl] for c in self._df.columns},
                index=self._df.index[sl],
            )
        raise TypeError("slice only")


class _FakeFrame:
    """Minimal pandas-free DataFrame shim matching Predictor.fit/forecast contracts."""

    def __init__(self, cols: dict[str, list | np.ndarray], *, index: np.ndarray | None = None) -> None:
        self.columns = list(cols.keys())
        self._data = {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}
        n = len(next(iter(self._data.values()))) if self._data else 0
        self.index = np.arange(n, dtype=np.int64) if index is None else np.asarray(index, dtype=np.int64)
        self.attrs: dict = {}

    @property
    def iloc(self) -> _FakeIloc:
        return _FakeIloc(self)

    def __len__(self) -> int:
        return int(self.index.shape[0])

    def __getitem__(self, key: str) -> _FakeCol:
        return _FakeCol(self._data[key])

    def __setitem__(self, key: str, val) -> None:
        if np.ndim(val) == 0:
            self._data[key] = np.full(len(self), float(val), dtype=np.float64)
        else:
            self._data[key] = np.asarray(val, dtype=np.float64)

    def copy(self) -> _FakeFrame:
        return _FakeFrame({c: self._data[c].copy() for c in self.columns}, index=self.index.copy())

    def to_numpy(self, dtype=None, copy: bool = False) -> np.ndarray:
        mat = np.column_stack([self._data[c] for c in self.columns]) if self.columns else np.zeros((0, 0))
        out = np.asarray(mat, dtype=dtype if dtype is not None else np.float64)
        return out.copy() if copy else out


def _make_harness(
    root: Path,
    *,
    name: str = "h0",
    summary: str | None = None,
    instructions: str = "# Instructions\nSolve cleanly.\n",
    model: str = "deepseek-v4-flash",
    reasoning_effort: str = "low",
    web_search: bool = False,
    subagent_depth: int = 0,
    parallel_tool_calls: int = 4,
    predictor_code: str | None = None,
    backtest_code: str | None = None,
    ecotk_init: str | None = None,
    lessons: str | None = None,
) -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    eff_summary = summary if summary is not None else f"base {name}"
    (root / "harness.toml").write_text(
        f'name = "{name}"\n'
        f'summary = "{eff_summary}"\n'
        "[agent]\n"
        f'model = "{model}"\n'
        f'reasoning_effort = "{reasoning_effort}"\n'
        f"web_search = {'true' if web_search else 'false'}\n"
        f"subagent_depth = {subagent_depth}\n"
        f"parallel_tool_calls = {parallel_tool_calls}\n",
        encoding="utf-8",
    )
    (root / "instructions.md").write_text(instructions, encoding="utf-8")
    if lessons is not None:
        mem = root / "memory"
        mem.mkdir(parents=True, exist_ok=True)
        (mem / "lessons.md").write_text(lessons, encoding="utf-8")
    tpl = root / "template"
    tpl.mkdir(parents=True, exist_ok=True)
    code = predictor_code or (
        "import numpy as np\n"
        "BIAS = 0.0\n"
        "class Predictor:\n"
        "    def __init__(self, spec):\n"
        "        self.spec = spec\n"
        "    def fit(self, history, future=None):\n"
        "        return None\n"
        "    def forecast(self, history, future=None):\n"
        "        out = {}\n"
        "        for t in self.spec['targets']:\n"
        "            s = history[t].to_numpy(dtype=float)\n"
        "            v = float(s[-1]) if s.size and np.isfinite(s[-1]) else 0.0\n"
        "            out[t] = [v + BIAS for _ in self.spec['horizons']]\n"
        "        return out\n"
    )
    (tpl / "predictor.py").write_text(code, encoding="utf-8")
    if backtest_code is not None or ecotk_init is not None:
        ecotk_dir = tpl / "ecotk"
        ecotk_dir.mkdir(parents=True, exist_ok=True)
        if ecotk_init is not None:
            (ecotk_dir / "__init__.py").write_text(ecotk_init, encoding="utf-8")
        if backtest_code is not None:
            (ecotk_dir / "backtest.py").write_text(backtest_code, encoding="utf-8")
    return normalize(root, name=name, parent="", author="test")


def _dual_future_bench(task_id: str = "v19.ctrl@1", *, days: int = 24, seed_val: int = 19) -> Bench:
    rng = np.random.default_rng(seed_val)
    n_rows = days * 24
    hours = np.arange(1_000_000, 1_000_000 + n_rows, dtype=np.int64)
    exog = np.sin(2.0 * np.pi * (hours % 24) / 24.0) + 0.1 * rng.normal(size=n_rows)
    act = (rng.random(n_rows) < 0.25).astype(np.float64)
    y = 10.0 + 0.8 * exog - 1.5 * act + 0.2 * rng.normal(size=n_rows)
    specs = {
        "y": ColumnSpec("y", "state", "u"),
        "exog_temp": ColumnSpec("exog_temp", "environment", "u"),
        "act_dil": ColumnSpec("act_dil", "action", "u"),
    }
    frame = Frame.build("v19_ctrl_ds", "1h", [("A", hours, {"y": y, "exog_temp": exog, "act_dil": act})], specs)
    task = synthetic_task(
        id=task_id,
        dataset="v19_ctrl_ds",
        targets=(Target("y", 1.0),),
        horizons=(1, 3),
        exogenous_roles=("environment", "action"),
        known_future_roles=("environment", "action"),
    )
    return synthetic_bench(task=task, frame=frame)


def _make_tools(
    root: Path,
    *,
    benches: list[Bench],
    incumbent: Harness | None = None,
    names: tuple[str, ...] = ("a",),
    pinned: bool = False,
    force_template_only: bool = False,
    stagnant_rounds: int = 0,
    archived: dict[str, Harness] | None = None,
    model_context: ModelToolsContext | None = None,
    events_log: list | None = None,
    dead_ends_list=(),
) -> EvolverTools:
    inc = incumbent if incumbent is not None else _make_harness(root / "incumbent_src", name="inc")
    (root / "work" / "candidates").mkdir(parents=True, exist_ok=True)
    (root / "work" / "proposals").mkdir(parents=True, exist_ok=True)
    (root / "work" / "variants").mkdir(parents=True, exist_ok=True)
    (root / "work" / "evidence").mkdir(parents=True, exist_ok=True)
    for nm in names:
        cdir = root / "work" / "candidates" / nm
        if not cdir.exists():
            copy_tree(inc.root, cdir)
    rt = discover_runtime()
    return EvolverTools(
        root=root,
        incumbent=inc,
        names=names,
        tag="v19test",
        smoke=benches[0],
        others=benches[1:],
        runtime=rt,
        limits=Limits(),
        forbidden=(),
        deadline=clock.now() + 3600.0,
        usage=dict,
        event=(lambda k, b: events_log.append((k, b))) if events_log is not None else (lambda *_: None),
        generation=2,
        workers=2,
        pinned=pinned,
        force_template_only=force_template_only,
        stagnant_rounds=stagnant_rounds,
        dead_ends=dead_ends_list,
        archived=archived,
        model_context=model_context,
    )


class TestBug1TabularSeasonalFeatureGuard(unittest.TestCase):
    """Bug 1 [P1]: Tabular standalone artifact must not emit 13 features when HAS_SEASONAL_FEATURES=False."""

    def test_non_seasonal_tabular_artifact_handles_seasonal_holdout_without_dim_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = Path(tmp) / "tpl_non_seasonal"
            EvolverTools._render_artifact_probe_template(
                tpl_dir,
                "a" * 64,
                "tabular_regressor",
                "art_non_seasonal",
                is_sequence=False,
                feature_schema={},
            )
            seen_widths: list[int] = []

            def fake_predict(_dig, payload, *, spec=None):
                del _dig, spec
                x = np.asarray(payload["X_test"], dtype=np.float64)
                seen_widths.append(int(x.shape[1]))
                if x.shape[1] != 9:
                    raise ValueError(f"feature dimension mismatch: expected 9, got {x.shape[1]}")
                return np.zeros(x.shape[0], dtype=np.float64)

            ns: dict = {}
            with patch.dict(sys.modules, {"ecogym_models": SimpleNamespace(predict_artifact=fake_predict)}):
                exec(compile((tpl_dir / "predictor.py").read_text(encoding="utf-8"), "predictor.py", "exec"), ns)

            self.assertFalse(ns["HAS_SEASONAL_FEATURES"])
            self.assertEqual(ns["_task_season_cfg"]({"season_steps": 24, "task": "holdout.seasonal@1"}), (1, ()))

            # Direct _feat guard check even if task_s > 1 is passed explicitly.
            series = np.linspace(1.0, 50.0, 60, dtype=np.float64)
            feat, anchor, _scale = ns["_feat"](series, horizon=1, t_name="y", task_s=24, task_sh=(1,), max_h=3)
            self.assertEqual(feat.shape, (9,))
            self.assertAlmostEqual(anchor, float(series[-1]))

            # End-to-end Predictor.forecast on a seasonal holdout task (season_steps=24).
            holdout_spec = {"task": "holdout.seasonal@1", "targets": ["y"], "horizons": [1, 3, 6], "season_steps": 24}
            hist = _FakeFrame({"y": series})
            pred = ns["Predictor"](holdout_spec)
            pred.fit(hist)
            out = pred.forecast(hist)
            self.assertEqual(len(out["y"]), 3)
            self.assertEqual(seen_widths, [9])

            # All-NaN fallback also produces width 9.
            hist_nan = _FakeFrame({"y": np.full(10, np.nan, dtype=np.float64)})
            out_nan = pred.forecast(hist_nan)
            self.assertEqual(len(out_nan["y"]), 3)
            self.assertEqual(seen_widths, [9, 9])

    def test_seasonal_tabular_artifact_still_emits_13_features(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = Path(tmp) / "tpl_seasonal"
            EvolverTools._render_artifact_probe_template(
                tpl_dir,
                "b" * 64,
                "tabular_regressor",
                "art_seasonal",
                is_sequence=False,
                feature_schema={
                    "has_seasonal_features": True,
                    "season_steps": 24,
                    "seasonal_horizons": [1],
                },
            )
            seen_widths: list[int] = []

            def fake_predict(_dig, payload, *, spec=None):
                del _dig, spec
                x = np.asarray(payload["X_test"], dtype=np.float64)
                seen_widths.append(int(x.shape[1]))
                return np.zeros(x.shape[0], dtype=np.float64)

            ns: dict = {}
            with patch.dict(sys.modules, {"ecogym_models": SimpleNamespace(predict_artifact=fake_predict)}):
                exec(compile((tpl_dir / "predictor.py").read_text(encoding="utf-8"), "predictor.py", "exec"), ns)

            self.assertTrue(ns["HAS_SEASONAL_FEATURES"])
            self.assertEqual(ns["_task_season_cfg"]({"season_steps": 24}), (24, (1,)))
            self.assertEqual(ns["_task_season_cfg"]({"season_steps": 1}), (1, ()))

            hist = _FakeFrame({"y": np.linspace(1.0, 50.0, 60, dtype=np.float64)})
            for s_steps in (24, 1):
                spec_s = {"task": f"t_{s_steps}", "targets": ["y"], "horizons": [1, 3], "season_steps": s_steps}
                pred = ns["Predictor"](spec_s)
                pred.fit(hist)
                out = pred.forecast(hist)
                self.assertEqual(len(out["y"]), 2)
            self.assertEqual(seen_widths, [13, 13])


class TestBug2SteppingStonePreserveIncumbentShell(unittest.TestCase):
    """Bug 2 [P1]: Stepping-stone seeding preserves incumbent shell under fast_track / force_template_only."""

    def test_seed_stepping_stone_slot_preserve_incumbent_shell_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(
                root / "inc",
                name="inc",
                instructions="# Incumbent Clean Instructions\nFollow incumbent workflow.\n",
                lessons="# Incumbent lessons\nKeep these lessons.\n",
                reasoning_effort="high",
                predictor_code=(
                    "class Predictor:\n"
                    "    def __init__(self, spec): self.spec = spec\n"
                    "    def fit(self, history, future=None): return None\n"
                    "    def forecast(self, history, future=None):\n"
                    "        return {t: [1.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n"
                ),
            )
            stone = _make_harness(
                root / "stone",
                name="stone",
                instructions="# Stale Archive Instructions\nOld workflow text.\n",
                lessons="# Stale archive lessons\nOld lessons.\n",
                reasoning_effort="low",
                predictor_code=(
                    "class Predictor:\n"
                    "    def __init__(self, spec): self.spec = spec\n"
                    "    def fit(self, history, future=None): return None\n"
                    "    def forecast(self, history, future=None):\n"
                    "        return {t: [2.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n"
                ),
            )

            # Default behavior (preserve_incumbent_shell=False): equal warning count -> full fork of stone.
            tgt_full = root / "tgt_full"
            scope_full, upg_full = _seed_stepping_stone_slot(inc, stone, tgt_full)
            self.assertEqual((scope_full, upg_full), ("full", False))
            self.assertIn("Old workflow text", (tgt_full / "instructions.md").read_text(encoding="utf-8"))

            # With preserve_incumbent_shell=True: transplants template/ only and preserves incumbent shell.
            tgt_tpl = root / "tgt_tpl"
            scope_tpl, _upg_tpl = _seed_stepping_stone_slot(inc, stone, tgt_tpl, preserve_incumbent_shell=True)
            self.assertEqual(scope_tpl, "template")
            self.assertEqual(
                (tgt_tpl / "instructions.md").read_text(encoding="utf-8"),
                (inc.root / "instructions.md").read_text(encoding="utf-8"),
            )
            self.assertEqual(
                (tgt_tpl / "memory" / "lessons.md").read_text(encoding="utf-8"),
                (inc.root / "memory" / "lessons.md").read_text(encoding="utf-8"),
            )
            self.assertIn("2.0", (tgt_tpl / "template" / "predictor.py").read_text(encoding="utf-8"))
            loaded = Harness.load(tgt_tpl)
            self.assertEqual(loaded.agent, inc.agent)

    def test_run_evolver_stagnant_stepping_stone_preserves_shell_for_force_template_only_and_fast_track(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=24, seed=5))
        for mode_kwargs in (
            {"force_template_only": True, "fast_track_note": ""},
            {"force_template_only": False, "fast_track_note": "快速通道已启用"},
        ):
            with self.subTest(mode_kwargs=mode_kwargs):
                self._assert_stagnant_stepping_stone_mode(bench, **mode_kwargs)

    def _assert_stagnant_stepping_stone_mode(
        self, bench: Bench, *, force_template_only: bool, fast_track_note: str
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(
                root / "inc",
                name="inc",
                instructions="# Incumbent Shell\nIncumbent instructions only.\n",
                reasoning_effort="high",
            )
            stone = _make_harness(
                root / "stone",
                name="stone",
                instructions="# Archived Shell\nDifferent archived instructions.\n",
                reasoning_effort="low",
                predictor_code=(
                    "import numpy as np\n"
                    "STONE_ALPHA = 0.25\n"
                    "class Predictor:\n"
                    "    def __init__(self, spec): self.spec = spec\n"
                    "    def fit(self, history, future=None): return None\n"
                    "    def forecast(self, history, future=None):\n"
                    "        out = {}\n"
                    "        for t in self.spec['targets']:\n"
                    "            s = history[t].to_numpy(dtype=float)\n"
                    "            v = float(s[-1]) if s.size and np.isfinite(s[-1]) else 0.0\n"
                    "            out[t] = [v + STONE_ALPHA for _ in self.spec['horizons']]\n"
                    "        return out\n"
                ),
            )
            ledger_path = root / "ledger.sqlite3"
            with Ledger(ledger_path) as db:
                db.append("evo:stag", "evolve_started", {
                    "suite": {"id": "demo", "train": [bench.task.id], "holdout_tasks": 0},
                    "config": {},
                    "seed": {"digest": inc.digest, "name": inc.name, "summary": inc.summary},
                })
                db.append("evo:stag", "round_started", {"generation": 1, "incumbent": inc.digest})
                db.append("evo:stag", "candidate_proposed", {
                    "generation": 1,
                    "name": "a",
                    "digest": stone.digest,
                    "summary": stone.summary,
                    "parent": inc.digest,
                })
                db.append("evo:stag", "candidate_compared", {
                    "generation": 1,
                    "name": "a",
                    "decision": {
                        "adopted": False,
                        "delta": 0.004,
                        "mean_delta": 0.004,
                        "interval": [-0.002, 0.010],
                        "reason": "interval crosses zero",
                        "reasons": [],
                        "deltas": {bench.task.id: 0.004},
                        "tasks": [{"task": bench.task.id, "delta": 0.004, "candidate": 0.204, "incumbent": 0.200}],
                    },
                })
                db.append("evo:stag", "round_finished", {
                    "generation": 1,
                    "adopted": None,
                    "outcome": "not_adopted",
                    "incumbent": inc.digest,
                })
                view = fold(db.events("evo:stag"))

            observed: dict[str, object] = {}

            def fake_agent(*, root: Path, prompt: str, tools, on_close=None, **_kw):
                del prompt, tools
                cand_b = root / "work" / "candidates" / "b"
                observed["b_instructions"] = (cand_b / "instructions.md").read_text(encoding="utf-8")
                observed["b_predictor_before"] = (cand_b / "template" / "predictor.py").read_text(encoding="utf-8")
                observed["b_agent"] = Harness.load(cand_b).agent
                # Simulate evolver editing ONLY candidates/b/template/predictor.py and summary.
                (cand_b / "template" / "predictor.py").write_text(
                    str(observed["b_predictor_before"]).replace("STONE_ALPHA = 0.25", "STONE_ALPHA = 0.35"),
                    encoding="utf-8",
                )
                ht = cand_b / "harness.toml"
                ht.write_text(
                    ht.read_text(encoding="utf-8").replace('summary = "base inc"', 'summary = "tuned stone"'),
                    encoding="utf-8",
                )
                if callable(on_close):
                    on_close()
                return SimpleNamespace(
                    status="finished",
                    activity={"tool_calls": {}},
                    to_dict=lambda: {"status": "finished", "tokens": 10},
                )

            fake_gw = SimpleNamespace(
                deadline=clock.now() + 300.0,
                token_budget=10_000,
                has_deepseek=False,
                usage=lambda: {},
                on_call=None,
                close=lambda: None,
            )
            fake_rt = SimpleNamespace(
                python=Path(sys.executable),
                python_roots=(),
                model_python=Path(sys.executable),
                model_python_roots=(),
                dsh=Path("/bin/true"),
                node_root=Path("/tmp"),
            )
            fake_suite = SimpleNamespace(
                id="demo",
                title="Demo",
                train=(bench.task.id,),
                holdout=(),
                gates=SuiteGates(),
                digest="sd1",
                tasks=lambda _side="train": [bench.task],
            )

            ok_report_inc = {
                bench.task.id: {
                    "status": "ok", "coverage": 1.0, "score": 0.20, "cells": [],
                    "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "", "forecast_digest": "fd_inc",
                }
            }
            ok_report_b = {
                bench.task.id: {
                    "status": "ok", "coverage": 1.0, "score": 0.25, "cells": [],
                    "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "", "forecast_digest": "fd_b",
                }
            }
            ok_report_stone = {
                bench.task.id: {
                    "status": "ok", "coverage": 1.0, "score": 0.195, "cells": [],
                    "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "", "forecast_digest": "fd_stone",
                }
            }

            def fake_judge_template(self_tools, template, folder, benches=None, **_kw):
                del self_tools, folder, benches
                txt = (Path(template) / "predictor.py").read_text(encoding="utf-8")
                if "STONE_ALPHA = 0.35" in txt:
                    return ok_report_b
                if "STONE_ALPHA = 0.25" in txt:
                    return ok_report_stone
                return ok_report_inc

            env_patch = {"ECOGYM_HOME": str(root / "home"), "ECOGYM_SCRATCH": str(root / "scratch")}
            with (
                patch.dict(os.environ, env_patch),
                patch.object(evolver, "discover_runtime", return_value=fake_rt),
                patch.object(evolver, "make_gateway", return_value=fake_gw),
                patch.object(evolver, "run_agent", side_effect=fake_agent),
                patch.object(evolver, "check_workers", return_value=1),
                patch.object(evolver, "archive_versions", return_value={"g1a": stone}),
                patch.object(evolver.EvolverTools, "_judge_template", fake_judge_template),
                patch.object(evolver, "probe_future_sensitivity_warnings", return_value=[]),
            ):
                out = run_evolver(
                    run_id="evo:stag",
                    generation=2,
                    incumbent=inc,
                    suite=fake_suite,
                    tasks=[bench.task],
                    benches={bench.task.id: bench},
                    limits=Limits(),
                    ledger_path=ledger_path,
                    view=view,
                    repeats=1,
                    episode_minutes=5.0,
                    episode_tokens=10_000,
                    model=None,
                    settings=EvolverSettings(model="deepseek/test", minutes=5, tokens=10_000, candidates=2),
                    force_template_only=force_template_only,
                    fast_track_note=fast_track_note,
                )

            self.assertIn("Incumbent instructions only.", str(observed["b_instructions"]))
            self.assertIn("STONE_ALPHA = 0.25", str(observed["b_predictor_before"]))
            self.assertEqual(observed["b_agent"], inc.agent)
            b_entries = [c for c in out["candidates"] if c.get("name") == "b"]
            self.assertEqual(len(b_entries), 1, f"expected candidate b to pass collect, got: {out['candidates']}")
            self.assertTrue(b_entries[0]["template_only"])


class TestBug3EffectiveAgentChangedInNonTemplateChanged(unittest.TestCase):
    """Bug 3 [P1]: non_template_changed accounts for all active AgentSpec fields (excluding model when pinned)."""

    def _set_agent_field(self, cand_dir: Path, old: str, new: str) -> None:
        ht = cand_dir / "harness.toml"
        text = ht.read_text(encoding="utf-8")
        self.assertIn(old, text)
        ht.write_text(text.replace(old, new), encoding="utf-8")

    def test_agent_option_edit_with_prediction_neutral_template_not_rejected_as_duplicate(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=24, seed=7))
        for field_change in (
            ('reasoning_effort = "low"', 'reasoning_effort = "high"'),
            ("web_search = false", "web_search = true"),
            ("subagent_depth = 0", "subagent_depth = 2"),
            ("parallel_tool_calls = 4", "parallel_tool_calls = 8"),
        ):
            with self.subTest(field_change=field_change), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                inc = _make_harness(root / "inc", name="inc")
                tools = _make_tools(root, benches=[bench], incumbent=inc, names=("a",), pinned=True)
                cand_a = root / "work" / "candidates" / "a"
                self._set_agent_field(cand_a, *field_change)
                # Prediction-neutral template edit -> identical forecast_digest to incumbent.
                pred = cand_a / "template" / "predictor.py"
                pred.write_text(pred.read_text(encoding="utf-8") + "\n# neutral comment\n", encoding="utf-8")

                same_rep = {
                    bench.task.id: {
                        "status": "ok", "coverage": 1.0, "score": 0.30, "cells": [],
                        "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "", "forecast_digest": "fd_same",
                    }
                }
                with (
                    patch.object(tools, "_judge_template", return_value=same_rep),
                    patch.object(tools, "incumbent_smoke", return_value=same_rep),
                    patch.object(evolver, "probe_future_sensitivity_warnings", return_value=[]),
                ):
                    res = tools.check_candidate("a")
                self.assertEqual(res["status"], "proposed", f"unexpected problems: {res.get('problems')}")
                self.assertFalse(res["template_only"])
                self.assertFalse(res["scalar_only"])
                self.assertNotIn("a", tools._template_sigs)
                self.assertNotIn("a", tools._template_digests)
                self.assertNotIn("a", tools._template_means)

    def test_agent_option_only_edit_triggers_cold_start_prose_only_gate(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=24, seed=8))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="inc")
            tools = _make_tools(root, benches=[bench], incumbent=inc, names=("a",), pinned=True)
            cand_a = root / "work" / "candidates" / "a"
            self._set_agent_field(cand_a, 'reasoning_effort = "low"', 'reasoning_effort = "high"')

            naive_rep = {
                bench.task.id: {"status": "ok", "coverage": 1.0, "score": 0.01, "forecast_digest": "fd_naive"}
            }
            with patch.object(tools, "incumbent_smoke", return_value=naive_rep):
                res = tools.check_candidate("a")
            self.assertEqual(res["status"], "invalid")
            self.assertTrue(res.get("cold_start_prose_only"))
            self.assertTrue(any("冷启动纯文稿拦截" in p for p in res["problems"]))

    def test_agent_option_plus_scalar_template_edit_is_not_scalar_only_or_registered_as_template_only(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=24, seed=9))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="inc")
            tools = _make_tools(root, benches=[bench], incumbent=inc, names=("a",), pinned=True)
            cand_a = root / "work" / "candidates" / "a"
            self._set_agent_field(cand_a, 'reasoning_effort = "low"', 'reasoning_effort = "high"')
            pred = cand_a / "template" / "predictor.py"
            pred.write_text(pred.read_text(encoding="utf-8").replace("BIAS = 0.0", "BIAS = 0.05"), encoding="utf-8")

            inc_rep = {
                bench.task.id: {
                    "status": "ok", "coverage": 1.0, "score": 0.30, "cells": [],
                    "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "", "forecast_digest": "fd_inc",
                }
            }
            cand_rep = {
                bench.task.id: {
                    "status": "ok", "coverage": 1.0, "score": 0.35, "cells": [],
                    "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "", "forecast_digest": "fd_cand",
                }
            }
            with (
                patch.object(tools, "_judge_template", return_value=cand_rep),
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(evolver, "probe_future_sensitivity_warnings", return_value=[]),
            ):
                res = tools.check_candidate("a")
            self.assertEqual(res["status"], "proposed", f"unexpected problems: {res.get('problems')}")
            self.assertFalse(res["scalar_only"])
            self.assertFalse(res["template_only"])
            self.assertNotIn("a", tools._template_sigs)
            self.assertNotIn("a", tools._template_digests)
            self.assertNotIn("a", tools._template_means)

    def test_pinned_model_only_change_remains_excluded_from_effective_agent_changed(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=24, seed=10))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="inc")
            tools = _make_tools(root, benches=[bench], incumbent=inc, names=("a",), pinned=True)
            cand_a = root / "work" / "candidates" / "a"
            self._set_agent_field(cand_a, 'model = "deepseek-v4-flash"', 'model = "deepseek-v4-pro"')
            pred = cand_a / "template" / "predictor.py"
            pred.write_text(pred.read_text(encoding="utf-8") + "\n# neutral\n", encoding="utf-8")

            same_rep = {
                bench.task.id: {
                    "status": "ok", "coverage": 1.0, "score": 0.30, "cells": [],
                    "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "", "forecast_digest": "fd_same",
                }
            }
            with (
                patch.object(tools, "_judge_template", return_value=same_rep),
                patch.object(tools, "incumbent_smoke", return_value=same_rep),
                patch.object(evolver, "probe_future_sensitivity_warnings", return_value=[]),
            ):
                res = tools.check_candidate("a")
            self.assertEqual(res["status"], "duplicate")

    def test_unpinned_model_and_agent_option_changes_in_effective_agent_changed(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=24, seed=11))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="inc")
            tools = _make_tools(root, benches=[bench], incumbent=inc, names=("a", "b"), pinned=False)
            cand_a = root / "work" / "candidates" / "a"
            cand_b = root / "work" / "candidates" / "b"
            self._set_agent_field(cand_a, 'model = "deepseek-v4-flash"', 'model = "deepseek-v4-pro"')
            self._set_agent_field(cand_b, 'reasoning_effort = "low"', 'reasoning_effort = "high"')

            naive_rep = {
                bench.task.id: {
                    "status": "ok", "coverage": 1.0, "score": 0.01, "cells": [],
                    "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "", "forecast_digest": "fd_naive",
                }
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=naive_rep),
                patch.object(tools, "model_problem", return_value=None),
            ):
                res_a = tools.check_candidate("a")
                res_b = tools.check_candidate("b")
            # Unpinned model switch is allowed on cold-start (not blocked by cold-start prose-only gate).
            self.assertEqual(res_a["status"], "proposed", f"unexpected problems: {res_a.get('problems')}")
            # Unpinned non-model agent option edit without template change hits cold-start prose-only gate.
            self.assertEqual(res_b["status"], "invalid")
            self.assertTrue(res_b.get("cold_start_prose_only"))


class TestBug4CancelledPropagation(unittest.TestCase):
    """Bug 4 [P1]: All 7 broad except Exception sites must re-raise Cancelled."""

    def test_train_standalone_model_reraises_cancelled_without_corrupting_manifest_or_md(self) -> None:
        bench = _dual_future_bench(task_id="v19.cancel@1", days=24, seed_val=21)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "arts")
            events: list = []

            saved_digests: list[str] = []

            class _FakeBroker:
                def train_standalone(self, **kwargs):
                    w_path = root / "w_cancel.npz"
                    np.savez(w_path, w=np.zeros((1,), dtype=np.float32))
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
                    saved_digests.append(mf["digest"])
                    return {"artifact_digest": mf["digest"], "manifest": mf}

            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("patchtst_revin",),
                    model_max_trains_per_gen=5,
                ),
                run_id="evo:cancel",
                generation=1,
                artifacts=art_store,
                broker=_FakeBroker(),
            )
            tools = _make_tools(root / "w", benches=[bench], model_context=ctx, events_log=events)
            with (
                patch.object(tools, "_evaluate_probe_template", side_effect=Cancelled("cancelled during eval")),
                self.assertRaises(Cancelled),
            ):
                tools.train_standalone_model("cancel_art_v1", "sequence_forecaster", "patchtst_revin")

            # Manifest must NOT have status="eval_unavailable".
            self.assertEqual(len(saved_digests), 1)
            mf_after = art_store.get(saved_digests[0])
            self.assertIsNotNone(mf_after)
            metrics = (mf_after or {}).get("metrics") or {}
            self.assertNotEqual(metrics.get("status"), "eval_unavailable")
            self.assertNotEqual(metrics.get("probe_status"), "eval_unavailable")
            # No evolver_model_trained event and no model_artifacts.md entry.
            self.assertFalse(any(k == "evolver_model_trained" for k, _ in events))
            self.assertFalse((root / "w" / "work" / "evidence" / "model_artifacts.md").exists())

    def test_probe_future_sensitivity_warnings_reraises_cancelled(self) -> None:
        bench = _dual_future_bench(task_id="v19.fsens@1", days=45, seed_val=22)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="inc")
            rt = discover_runtime()
            with (
                patch.object(evolver, "run_predictor_scenarios", side_effect=Cancelled("probe cancelled")),
                self.assertRaises(Cancelled),
            ):
                probe_future_sensitivity_warnings(
                    [bench],
                    inc.root / "template",
                    "calibration_uq",
                    rt,
                    limits=Limits(),
                )

    def test_gate_helpers_and_inspect_cold_start_reraise_cancelled(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=24, seed=23))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="inc")
            arch = _make_harness(root / "arch", name="arch", summary="arch summary")
            tools = _make_tools(
                root,
                benches=[bench],
                incumbent=inc,
                names=("a", "b"),
                archived={"g1a": arch},
            )

            # 1) _dead_end_soft_exempt_reason (line 4045)
            mine_tpl = {f"template/predictor.py:line_{i}" for i in range(25)}
            dead_item = {"label": "g1x", "digest": "dead_dig", "lines": {"template/predictor.py:old_line"}}
            with (
                patch.object(tools, "incumbent_smoke", side_effect=Cancelled("dead_end cancel")),
                self.assertRaises(Cancelled),
            ):
                tools._dead_end_soft_exempt_reason("a", dead_item, mine_tpl, template_changed=True)

            # 2) _cold_start_template_relaxation asymmetric base (line 4763)
            tools._checked_template_digests = {"a": "dig_a", "b": "dig_b"}
            tools._checked_template_sigs = {"a": ("sig_a",), "b": ("sig_b",)}
            fake_evals = {bench.task.id: SimpleNamespace(score=lambda: 0.20)}
            tpl_edits = {
                "a": ({"template/predictor.py:a"}, {"template/predictor.py:a"}),
                "b": ({"template/predictor.py:b"}, {"template/predictor.py:b"}),
            }
            tools.bases["a"] = "g1a"
            tools.bases.pop("b", None)
            with (
                patch.object(tools, "_get_cached_evals", return_value=fake_evals),
                patch.object(evolver, "multi_task_error_correlation", return_value=0.5),
                patch.object(tools, "incumbent_smoke", side_effect=Cancelled("cold_start asym cancel")),
                self.assertRaises(Cancelled),
            ):
                tools._cold_start_template_relaxation("a", "b", edits=tpl_edits, use_collected=True)

            # 3) _cold_start_template_relaxation archived base (line 4780)
            tools.bases["a"] = "g1a"
            tools.bases["b"] = "g1a"
            with (
                patch.object(tools, "_get_cached_evals", return_value=fake_evals),
                patch.object(evolver, "multi_task_error_correlation", return_value=0.5),
                patch.object(tools, "_archive_smoke", side_effect=Cancelled("cold_start arch cancel")),
                self.assertRaises(Cancelled),
            ):
                tools._cold_start_template_relaxation("a", "b", edits=tpl_edits, use_collected=True)

            # 4) _cold_start_template_relaxation incumbent base (line 4789)
            tools.bases.clear()
            with (
                patch.object(tools, "_get_cached_evals", return_value=fake_evals),
                patch.object(evolver, "multi_task_error_correlation", return_value=0.5),
                patch.object(tools, "incumbent_smoke", side_effect=Cancelled("cold_start inc cancel")),
                self.assertRaises(Cancelled),
            ):
                tools._cold_start_template_relaxation("a", "b", edits=tpl_edits, use_collected=True)

            # 5) _inspect cold-start prose-only check (line 5784)
            cand_a = root / "work" / "candidates" / "a"
            (cand_a / "instructions.md").write_text("# Updated prose only\n", encoding="utf-8")
            with (
                patch.object(tools, "incumbent_smoke", side_effect=Cancelled("inspect cold_start cancel")),
                self.assertRaises(Cancelled),
            ):
                tools.check_candidate("a")


class TestBug5ProbeTaskDiagnostics(unittest.TestCase):
    """Bug 5 [P2]: _evaluate_probe_template builds real task_diagnostics from uq_reports and passes through."""

    def test_evaluate_probe_template_populates_task_diagnostics_only_for_failed_tasks(self) -> None:
        b_ok = synthetic_bench(
            task=synthetic_task(id="v19.ok@1", dataset="synthetic", targets=(Target("y", 1.0),), horizons=(1, 3)),
            frame=synthetic_frame(days=24, seed=31),
        )
        b_fail = synthetic_bench(
            task=synthetic_task(id="v19.fail@1", dataset="synthetic", targets=(Target("y", 1.0),), horizons=(1, 3)),
            frame=synthetic_frame(days=24, seed=32),
        )
        b_cov = synthetic_bench(
            task=synthetic_task(id="v19.lowcov@1", dataset="synthetic", targets=(Target("y", 1.0),), horizons=(1, 3)),
            frame=synthetic_frame(days=24, seed=33),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[b_ok, b_fail, b_cov])
            long_stderr = ("A" * 200) + ("Z" * 600)
            uq_reports = {
                b_ok.task.id: {
                    "status": "ok",
                    "coverage": 1.0,
                    "score": 0.42,
                    "errors": [],
                    "stderr": "",
                },
                b_fail.task.id: {
                    "status": "error",
                    "coverage": 0.0,
                    "score": None,
                    "errors": ["e1", "e2", "e3", "e4"],
                    "stderr": long_stderr,
                },
                b_cov.task.id: {
                    "status": "ok",
                    "coverage": 0.5,
                    "score": 0.10,
                    "errors": ["partial_err"],
                    "stderr": "halfway crash",
                },
            }
            ref_reports = {
                tid: {"status": "ok", "coverage": 1.0, "score": 0.30}
                for tid in (b_ok.task.id, b_fail.task.id, b_cov.task.id)
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=ref_reports),
                patch.object(tools, "_judge_template", return_value=uq_reports),
            ):
                res = tools._evaluate_probe_template(
                    tools.incumbent.root / "template",
                    label="artifact:diag_test",
                    scope="full",
                )
            self.assertEqual(res["status"], "failed")
            self.assertIn("task_diagnostics", res)
            diag = res["task_diagnostics"]
            self.assertNotIn(b_ok.task.id, diag)
            self.assertEqual(set(diag.keys()), {b_fail.task.id, b_cov.task.id})
            self.assertEqual(diag[b_fail.task.id]["status"], "error")
            self.assertEqual(diag[b_fail.task.id]["coverage"], 0.0)
            self.assertEqual(diag[b_fail.task.id]["errors"], ["e1", "e2", "e3"])
            self.assertEqual(diag[b_fail.task.id]["stderr_tail"], "Z" * 600)
            self.assertEqual(diag[b_cov.task.id]["status"], "ok")
            self.assertEqual(diag[b_cov.task.id]["coverage"], 0.5)
            self.assertEqual(diag[b_cov.task.id]["errors"], ["partial_err"])
            self.assertEqual(diag[b_cov.task.id]["stderr_tail"], "halfway crash")

    def test_train_standalone_model_passes_through_task_diagnostics_without_none_map(self) -> None:
        b_ok = _dual_future_bench(task_id="v19.td_ok@1", days=24, seed_val=34)
        b_fail = _dual_future_bench(task_id="v19.td_fail@1", days=24, seed_val=35)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "arts")

            class _FakeBroker:
                def train_standalone(self, **kwargs):
                    w_path = root / "w_td.npz"
                    np.savez(w_path, w=np.zeros((1,), dtype=np.float32))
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

            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("patchtst_revin",),
                    model_max_trains_per_gen=5,
                ),
                run_id="evo:td",
                generation=1,
                artifacts=art_store,
                broker=_FakeBroker(),
            )
            tools = _make_tools(root / "w", benches=[b_ok, b_fail], model_context=ctx)
            uq_reports = {
                b_ok.task.id: {"status": "ok", "coverage": 1.0, "score": 0.35, "errors": [], "stderr": ""},
                b_fail.task.id: {
                    "status": "error",
                    "coverage": 0.0,
                    "score": None,
                    "errors": ["ValueError: bad shape"],
                    "stderr": "Traceback: bad shape",
                },
            }
            ref_reports = {
                b_ok.task.id: {"status": "ok", "coverage": 1.0, "score": 0.30},
                b_fail.task.id: {"status": "ok", "coverage": 1.0, "score": 0.30},
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=ref_reports),
                patch.object(tools, "_judge_template", return_value=uq_reports),
            ):
                out = tools.train_standalone_model("td_art_v1", "sequence_forecaster", "patchtst_revin")

            ev = out["evaluation"]
            self.assertEqual(ev["status"], "failed")
            self.assertEqual(set(ev["task_diagnostics"].keys()), {b_fail.task.id})
            self.assertEqual(ev["task_diagnostics"][b_fail.task.id]["errors"], ["ValueError: bad shape"])
            self.assertEqual(ev["task_diagnostics"][b_fail.task.id]["stderr_tail"], "Traceback: bad shape")
            self.assertNotIn(b_ok.task.id, ev["task_diagnostics"])


class TestBug6CustomArtifactProbeDictFutureAndNanMasking(unittest.TestCase):
    """Bug 6 [P2]: _render_custom_artifact_probe_template handles dict future and preserves NaN under CONTROL_BLIND."""

    def _load_custom_predictor(self, tpl_dir: Path, *, control_blind: bool, capture: list) -> type:
        EvolverTools._render_custom_artifact_probe_template(
            tpl_dir,
            "c" * 64,
            "custom_ode",
            "art_custom",
            context_length=8,
            control_blind=control_blind,
        )

        def fake_predict(_dig, payload, *, future=None, spec=None):
            del _dig, spec
            capture.append((dict(payload), future))
            return {"y": [1.0, 2.0, 3.0]}

        ns: dict = {}
        with patch.dict(sys.modules, {"ecogym_models": SimpleNamespace(predict_artifact=fake_predict)}):
            exec(compile((tpl_dir / "predictor.py").read_text(encoding="utf-8"), "predictor.py", "exec"), ns)
        return ns["Predictor"]

    def test_dict_future_aligned_to_known_future_columns_and_preserves_nan_under_control_blind(self) -> None:
        spec = {
            "targets": ["y"],
            "horizons": [1, 2, 3],
            "columns": [
                {"name": "y", "role": "state"},
                {"name": "u_act", "role": "action"},
                {"name": "e_env", "role": "environment"},
            ],
            "known_future_columns": ["u_act", "e_env"],
            "known_future_specs": [
                {"name": "u_act", "role": "action"},
                {"name": "e_env", "role": "environment"},
            ],
        }
        hist = _FakeFrame({"y": [1.0, 2.0, 3.0, 4.0], "u_act": [0.1, 0.2, 0.3, 0.4], "e_env": [5.0, 6.0, 7.0, 8.0]})

        with tempfile.TemporaryDirectory() as tmp:
            # 1) control_blind=False with dict future in REVERSED key order and containing NaN.
            cap_open: list = []
            pred_open = self._load_custom_predictor(Path(tmp) / "open", control_blind=False, capture=cap_open)(spec)
            fut_dict = {
                "e_env": np.array([10.0, 20.0, 30.0]),
                "u_act": np.array([1.5, np.nan, 2.5]),
            }
            out_open = pred_open.forecast(hist, future=fut_dict)
            self.assertEqual(out_open["y"], [1.0, 2.0, 3.0])
            arr_open = cap_open[0][0]["future"]
            self.assertEqual(arr_open.shape, (3, 2))
            self.assertEqual(arr_open.dtype, np.float64)
            # Column 0 must be u_act, column 1 must be e_env (aligned to known_future_columns).
            self.assertAlmostEqual(arr_open[0, 0], 1.5)
            self.assertTrue(np.isnan(arr_open[1, 0]))
            self.assertAlmostEqual(arr_open[2, 0], 2.5)
            np.testing.assert_allclose(arr_open[:, 1], [10.0, 20.0, 30.0])

            # 2) control_blind=True with dict future -> masks ONLY finite action cells, preserves NaN!
            cap_blind: list = []
            pred_blind = self._load_custom_predictor(Path(tmp) / "blind", control_blind=True, capture=cap_blind)(spec)
            fut_dict_orig_u = fut_dict["u_act"].copy()
            pred_blind.forecast(hist, future=fut_dict)
            arr_blind, eff_fut_blind = cap_blind[0][0]["future"], cap_blind[0][1]
            self.assertEqual(arr_blind.shape, (3, 2))
            self.assertEqual(arr_blind[0, 0], 0.0)
            self.assertTrue(np.isnan(arr_blind[1, 0]), "CONTROL_BLIND must preserve NaN in payload['future']")
            self.assertEqual(arr_blind[2, 0], 0.0)
            np.testing.assert_allclose(arr_blind[:, 1], [10.0, 20.0, 30.0])
            self.assertIsInstance(eff_fut_blind, dict)
            self.assertEqual(eff_fut_blind["u_act"][0], 0.0)
            self.assertTrue(np.isnan(eff_fut_blind["u_act"][1]), "CONTROL_BLIND must preserve NaN in eff_future dict")
            self.assertEqual(eff_fut_blind["u_act"][2], 0.0)
            np.testing.assert_allclose(eff_fut_blind["e_env"], [10.0, 20.0, 30.0])
            # Caller's dict was not mutated.
            np.testing.assert_equal(fut_dict["u_act"], fut_dict_orig_u)

            # 3) control_blind=True with DataFrame (_FakeFrame) and ndarray -> also preserves NaN!
            fut_df = _FakeFrame({"u_act": [1.5, np.nan, 2.5], "e_env": [10.0, 20.0, 30.0]})
            pred_blind.forecast(hist, future=fut_df)
            arr_df, eff_df = cap_blind[1][0]["future"], cap_blind[1][1]
            self.assertEqual(arr_df[0, 0], 0.0)
            self.assertTrue(np.isnan(arr_df[1, 0]))
            self.assertEqual(arr_df[2, 0], 0.0)
            eff_df_u = eff_df["u_act"].to_numpy(dtype=np.float64)
            self.assertEqual(eff_df_u[0], 0.0)
            self.assertTrue(np.isnan(eff_df_u[1]), "CONTROL_BLIND must preserve NaN in DataFrame eff_future")
            self.assertEqual(eff_df_u[2], 0.0)
            # Caller's DataFrame was not mutated.
            self.assertAlmostEqual(fut_df["u_act"].to_numpy()[0], 1.5)

            fut_nd = np.array([[1.5, 10.0], [np.nan, 20.0], [2.5, 30.0]], dtype=np.float64)
            pred_blind.forecast(hist, future=fut_nd)
            arr_nd, eff_nd = cap_blind[2][0]["future"], cap_blind[2][1]
            self.assertEqual(arr_nd[0, 0], 0.0)
            self.assertTrue(np.isnan(arr_nd[1, 0]))
            self.assertEqual(arr_nd[2, 0], 0.0)
            self.assertTrue(np.isnan(eff_nd[1, 0]))
            self.assertAlmostEqual(fut_nd[0, 0], 1.5)


class TestBug7TransplantPreserveIncumbentBacktestWhenSourceLacksIt(unittest.TestCase):
    """Bug 7 [P2]: _transplant_template(..., preserve_incumbent_backtest=True) copies backtest.py + __init__.py."""

    def test_transplant_preserves_backtest_and_ecotk_init_when_source_lacks_ecotk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bt_code = "def backtest(local_fit_end=None):\n    return local_fit_end\n"
            init_code = '"""ecotk package init."""\n__all__ = ["backtest"]\n'
            inc = _make_harness(
                root / "inc",
                name="inc",
                backtest_code=bt_code,
                ecotk_init=init_code,
            )
            src_minimal = _make_harness(
                root / "minimal_seed",
                name="seed_min",
                predictor_code="# minimal seed predictor\n",
            )
            self.assertFalse((src_minimal.root / "template" / "ecotk").exists())

            # With preserve_incumbent_backtest=True: copies both backtest.py and ecotk/__init__.py.
            tgt_preserve = root / "tgt_preserve"
            upgraded = _transplant_template(inc, src_minimal, tgt_preserve, preserve_incumbent_backtest=True)
            self.assertTrue(upgraded)
            self.assertEqual(
                (tgt_preserve / "template" / "predictor.py").read_text(encoding="utf-8"),
                "# minimal seed predictor\n",
            )
            self.assertEqual(
                (tgt_preserve / "template" / "ecotk" / "backtest.py").read_text(encoding="utf-8"),
                bt_code,
            )
            self.assertEqual(
                (tgt_preserve / "template" / "ecotk" / "__init__.py").read_text(encoding="utf-8"),
                init_code,
            )

            # With preserve_incumbent_backtest=False: does NOT inject backtest.py into source lacking it.
            tgt_default = root / "tgt_default"
            upgraded_default = _transplant_template(inc, src_minimal, tgt_default, preserve_incumbent_backtest=False)
            self.assertFalse(upgraded_default)
            self.assertFalse((tgt_default / "template" / "ecotk" / "backtest.py").exists())


class TestBug8ConcurrentModelArtifactsMdAtomicWrite(unittest.TestCase):
    """Bug 8 [P2]: Concurrent train_standalone_model calls safely update evidence/model_artifacts.md."""

    def test_parallel_train_standalone_model_preserves_all_entries_and_uses_lock_and_atomic_replace(self) -> None:
        bench = _dual_future_bench(task_id="v19.race@1", days=24, seed_val=41)
        n_workers = 8
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "arts")
            counter_lock = threading.Lock()
            seq = [0]

            class _FakeBroker:
                def train_standalone(self, **kwargs):
                    with counter_lock:
                        seq[0] += 1
                        idx = seq[0]
                    w_path = root / f"w_{idx}.npz"
                    np.savez(w_path, w=np.full((1,), float(idx), dtype=np.float32))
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

            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("patchtst_revin",),
                    model_max_trains_per_gen=n_workers + 2,
                ),
                run_id="evo:race",
                generation=1,
                artifacts=art_store,
                broker=_FakeBroker(),
            )
            tools = _make_tools(root / "w", benches=[bench], model_context=ctx)

            # Spy on os.replace to verify atomic replace and that _acquire_md_lock is held during write.
            real_replace = os.replace
            replace_calls: list[tuple[str, str, bool]] = []
            barrier = threading.Barrier(n_workers)

            def spy_replace(src, dst):
                if str(dst).endswith("model_artifacts.md"):
                    replace_calls.append((str(src), str(dst), tools._acquire_md_lock.locked()))
                return real_replace(src, dst)

            def synced_eval(*_args, **_kwargs):
                return {"status": "ok", "mean": 0.25, "blend_w": 0.30, "blend_uq_gain": 0.0123}

            errors: list[BaseException] = []

            def worker(idx: int) -> None:
                try:
                    barrier.wait(timeout=10.0)
                    tools.train_standalone_model(
                        f"concurrent_art_{idx}",
                        "sequence_forecaster",
                        "patchtst_revin",
                        config={"seed": idx},
                    )
                except BaseException as exc:  # pragma: no cover - surfaced in assertion below
                    errors.append(exc)

            with (
                patch.object(tools, "_evaluate_probe_template", side_effect=synced_eval),
                patch.object(evolver.os, "replace", side_effect=spy_replace),
            ):
                threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_workers)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=30.0)
                    self.assertFalse(t.is_alive())

            self.assertEqual(errors, [])
            art_md = root / "w" / "work" / "evidence" / "model_artifacts.md"
            self.assertTrue(art_md.is_file())
            text = art_md.read_text(encoding="utf-8")
            self.assertEqual(text.count("## 本代新增独立模型制品"), 1)
            for i in range(n_workers):
                self.assertIn(f"`concurrent_art_{i}`", text)
            self.assertEqual(len(replace_calls), n_workers)
            self.assertTrue(all(locked for _, _, locked in replace_calls))
            # No leftover temp files.
            leftovers = list((root / "w" / "work" / "evidence").glob(".model_artifacts.*.tmp"))
            self.assertEqual(leftovers, [])


if __name__ == "__main__":
    unittest.main()
