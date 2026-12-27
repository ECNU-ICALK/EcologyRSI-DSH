"""Comprehensive v17 tests for evolver, relay, discovery, and Mode B fixes."""

from __future__ import annotations

import gzip
import inspect
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes.agent import Cancelled, Session
from ecogym.episodes.judge import Limits, calibration_fit_prefix_data, predictor_spec
from ecogym.episodes.mcp import ToolError
from ecogym.episodes.models import ArtifactStore, ModelToolsConfig, ModelToolsContext
from ecogym.episodes.sandbox import discover_runtime
from ecogym.evolution import evolver
from ecogym.evolution.discovery import AUTONOMOUS_MODE_B_DISCOVERY_PROMPT, method_guidance
from ecogym.evolution.evidence import model_artifacts_summary
from ecogym.evolution.evolver import (
    ANCHORING_BREAKOUT_MARGIN,
    COLLECT_INSPECT_TIMEOUT_SECONDS,
    COLLECT_INSPECT_TIMEOUT_SECONDS_MODELS,
    SCREEN_VARIANT_TIMEOUT_FAST_SECONDS,
    SCREEN_VARIANT_TIMEOUT_FAST_SECONDS_MODELS,
    SCREEN_VARIANT_TIMEOUT_FULL_SECONDS,
    SCREEN_VARIANT_TIMEOUT_FULL_SECONDS_MODELS,
    EvolverSettings,
    EvolverTools,
    _build_convex_blend_probe_template,
    _discover_methods,
    _render_bootstrap_frontier_md,
    _smoke_check_installed_packages,
    brief,
    dead_ends,
    run_evolver,
)
from ecogym.evolution.fold import fold
from ecogym.evolution.relay import select_finalists
from ecogym.harness import Harness, normalize, resolve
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


def _make_harness(root: Path, *, name: str = "h0", predictor_code: str | None = None) -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "base {name}"\n'
        '[agent]\nmodel = "deepseek-v4-flash"\nreasoning_effort = "low"\nweb_search = false\n'
        "subagent_depth = 0\nparallel_tool_calls = 4\n",
        encoding="utf-8",
    )
    (root / "instructions.md").write_text("# Instructions\nSolve cleanly.\n", encoding="utf-8")
    tpl = root / "template"
    tpl.mkdir(parents=True, exist_ok=True)
    code = predictor_code or (
        "import numpy as np\n"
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
        "            out[t] = [v for _ in self.spec['horizons']]\n"
        "        return out\n"
    )
    (tpl / "predictor.py").write_text(code, encoding="utf-8")
    return normalize(root, name=name, parent="", author="test")


def _make_tools(
    root: Path,
    *,
    benches: list,
    incumbent: Harness | None = None,
    names: tuple[str, ...] = ("a",),
    model_context: ModelToolsContext | None = None,
    model_acquire_enabled: bool | None = None,
    events_log: list | None = None,
    agent_local_baseline: dict[str, float] | None = None,
    bootstrap_mode: bool = False,
    bootstrap_frontier: tuple = (),
    force_template_only: bool = False,
    bootstrap_probe_floor: float | None = None,
    suite_gates: SuiteGates | None = None,
    dead_ends_list: list | None = None,
    stagnant_rounds: int = 0,
) -> EvolverTools:
    inc = incumbent or _make_harness(root / "inc_src", name="seed")
    work = root / "work"
    (work / "candidates").mkdir(parents=True, exist_ok=True)
    (work / "proposals").mkdir(parents=True, exist_ok=True)
    (work / "variants").mkdir(parents=True, exist_ok=True)
    (work / "evidence").mkdir(parents=True, exist_ok=True)
    for cname in names:
        cdir = work / "candidates" / cname
        cdir.mkdir(parents=True, exist_ok=True)
        for p in inc.root.rglob("*"):
            rel = p.relative_to(inc.root)
            dst = cdir / rel
            if p.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(p.read_bytes())
        (work / "proposals" / f"{cname}.md").write_text(
            "# Proposal\n\n## Change\nUpdate predictor model cleanly for cross-task generalization.\n",
            encoding="utf-8",
        )
    rt = discover_runtime()

    def _ev(kind: str, body: dict) -> None:
        if events_log is not None:
            events_log.append((kind, body))

    return EvolverTools(
        root=root,
        incumbent=inc,
        names=names,
        tag="v17",
        smoke=benches[0],
        others=benches[1:],
        runtime=rt,
        limits=Limits(fit_seconds=15.0, forecast_seconds=5.0, total_seconds=30.0),
        forbidden=(),
        deadline=clock.now() + 600.0,
        usage=lambda: {},
        event=_ev,
        generation=1,
        cancel=threading.Event(),
        pinned=False,
        archived={},
        known={},
        workers=2,
        stagnant_rounds=stagnant_rounds,
        dead_ends=dead_ends_list or [],
        model_context=model_context,
        model_acquire_enabled=model_acquire_enabled,
        suite_gates=suite_gates,
        agent_local_baseline=agent_local_baseline,
        bootstrap_mode=bootstrap_mode,
        bootstrap_frontier=bootstrap_frontier,
        force_template_only=force_template_only,
        bootstrap_probe_floor=bootstrap_probe_floor,
    )


def _dual_future_bench(
    *,
    task_id: str = "syn_dual@1",
    days: int = 30,
    seed: int = 11,
    with_probes: bool = True,
    with_segment_id: bool = True,
):
    """Build a synthetic bench with both action-role ('u_ctrl') and environment-role ('w_env') future columns."""

    rng = np.random.default_rng(seed)
    n = days * 24
    hours = np.arange(1_000_000, 1_000_000 + n, dtype=np.int64)
    phase = 2.0 * np.pi * (hours % 24) / 24.0
    w_env = np.sin(phase) + 0.2 * rng.normal(size=n)
    u_ctrl = np.cos(2.0 * phase) + 0.3 * rng.normal(size=n)
    y = np.zeros(n, dtype=np.float64)
    y[0] = 10.0
    for i in range(1, n):
        y[i] = 0.7 * y[i - 1] + 0.3 * (10.0 + 1.5 * w_env[i] + 0.8 * u_ctrl[i]) + 0.1 * rng.normal()
    specs = {
        "y": ColumnSpec("y", "state", "u"),
        "w_env": ColumnSpec("w_env", "environment", "u"),
        "u_ctrl": ColumnSpec("u_ctrl", "action", "u"),
    }
    frame = Frame.build("syn_dual", "1h", [("A", hours, {"y": y, "w_env": w_env, "u_ctrl": u_ctrl})], specs)
    if with_segment_id:
        seg = np.where(np.arange(frame.time.shape[0]) < n // 2, 0, 1).astype(np.int64)
        frame = replace(frame, segment_id=seg)
    probes = (
        ({"name": "u_ctrl_pos", "column": "u_ctrl", "delta": 2.0, "target": "y", "expected_sign": 1},)
        if with_probes
        else ()
    )
    diagnostics = ({"name": "y_range", "kind": "range", "target": "y", "min": -50.0, "max": 50.0},)
    task = synthetic_task(
        id=task_id,
        dataset=f"ds_{task_id.split('@')[0]}",
        targets=(Target("y", 1.0),),
        horizons=(1, 3),
        exogenous_roles=("environment", "action"),
        known_future_roles=("environment", "action"),
        probes=probes,
        diagnostics=diagnostics,
    )
    return synthetic_bench(task=task, frame=frame)


class TestBug1CollectAndScreenTimeouts(unittest.TestCase):
    def test_collect_deadline_cancel_aborts_hang_and_falls_back_to_validated_snapshot(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=20, seed=1))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[bench], names=("a",))

            # Seed a healthy validated snapshot for candidate 'a'
            val_dir = root / "validated" / "a"
            val_dir.mkdir(parents=True, exist_ok=True)
            for p in (tools.work / "candidates" / "a").rglob("*"):
                rel = p.relative_to(tools.work / "candidates" / "a")
                dst = val_dir / rel
                if p.is_dir():
                    dst.mkdir(parents=True, exist_ok=True)
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(p.read_bytes())
            tools._validated.add("a")

            staging_ok = root / "staging_ok"
            _make_harness(staging_ok, name="cand_a_ok")
            calls: list[int] = []

            def fake_inspect(name: str):
                calls.append(len(calls) + 1)
                if len(calls) == 1:
                    while not tools._judge_cancel.is_set():
                        time.sleep(0.02)
                    raise Cancelled("deadline reached")
                return {
                    "name": name,
                    "ok": True,
                    "status": "valid",
                    "summary": "restored healthy",
                    "digest": "d" * 64,
                    "changes": [{"path": "template/predictor.py", "patch": "+# ok"}],
                    "problems": [],
                    "warnings": [],
                }, staging_ok

            t0 = time.monotonic()
            with (
                patch.object(evolver, "COLLECT_INSPECT_TIMEOUT_SECONDS", 0.25),
                patch.object(tools, "inspect", side_effect=fake_inspect),
                patch.object(evolver, "store", side_effect=lambda h: h),
            ):
                found = tools.collect()
            elapsed = time.monotonic() - t0

            self.assertLess(elapsed, 3.0)
            self.assertEqual(len(calls), 2)
            self.assertEqual(len(found), 1)
            self.assertTrue(found[0]["ok"])
            self.assertTrue(found[0]["restored_snapshot"])
            self.assertIs(tools._judge_cancel, tools.cancel)

            # Without a validated snapshot, timeout returns clean collect_timed_out=True without raising
            tools._validated.clear()
            calls.clear()
            with (
                patch.object(evolver, "COLLECT_INSPECT_TIMEOUT_SECONDS", 0.2),
                patch.object(tools, "inspect", side_effect=fake_inspect),
            ):
                found2 = tools.collect()
            self.assertFalse(found2[0]["ok"])
            self.assertTrue(found2[0]["collect_timed_out"])
            self.assertEqual(len(calls), 1)

    def test_screen_templates_graded_timeouts_and_isolation(self) -> None:
        self.assertEqual(COLLECT_INSPECT_TIMEOUT_SECONDS, 240.0)
        self.assertEqual(COLLECT_INSPECT_TIMEOUT_SECONDS_MODELS, 360.0)
        self.assertEqual(SCREEN_VARIANT_TIMEOUT_FAST_SECONDS, 180.0)
        self.assertEqual(SCREEN_VARIANT_TIMEOUT_FAST_SECONDS_MODELS, 300.0)
        self.assertEqual(SCREEN_VARIANT_TIMEOUT_FULL_SECONDS, 300.0)
        self.assertEqual(SCREEN_VARIANT_TIMEOUT_FULL_SECONDS_MODELS, 480.0)

        bench = synthetic_bench(frame=synthetic_frame(days=20, seed=2))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[bench])

            for vname, tag in (("slow_var", "slow"), ("fast_var", "fast")):
                vdir = tools.work / "variants" / vname
                vdir.mkdir(parents=True, exist_ok=True)
                (vdir / "predictor.py").write_text(f"# {tag}\nclass Predictor: pass\n", encoding="utf-8")

            seen_caps: list[float | None] = []

            def fake_judge_template(
                template, folder, benches=None, cancel_override=None, budget_event=None, total_seconds_cap=None, **_kw
            ):
                del folder, budget_event
                seen_caps.append(total_seconds_cap)
                src = (Path(template) / "predictor.py").read_text(encoding="utf-8")
                tid = (benches or [bench])[0].task.id
                if "# slow" in src:
                    while cancel_override is not None and not cancel_override.is_set():
                        time.sleep(0.02)
                    raise Cancelled("variant timeout")
                return {tid: {"status": "ok", "score": 0.32, "coverage": 1.0, "seconds": 0.1}}

            ref = {bench.task.id: {"status": "ok", "score": 0.10, "coverage": 1.0}}
            with (
                patch.object(evolver, "SCREEN_VARIANT_TIMEOUT_FAST_SECONDS", 0.25),
                patch.object(tools, "incumbent_smoke", return_value=ref),
                patch.object(tools, "_judge_template", side_effect=fake_judge_template),
                patch.object(tools, "_get_cached_evals", return_value=None),
            ):
                out = tools.screen_templates(["slow_var", "fast_var"], scope="fast")

            by_name = {r["name"]: r for r in out["variants"]}
            self.assertTrue(by_name["slow_var"]["timed_out"])
            self.assertEqual(by_name["slow_var"]["status"], "failed")
            self.assertEqual(by_name["fast_var"]["status"], "ok")
            self.assertAlmostEqual(by_name["fast_var"]["mean"], 0.32, places=4)
            self.assertEqual(len(tools._variant_seconds), 1)
            self.assertTrue(all(c is not None and c <= 0.25 + 1e-6 for c in seen_caps))

            # Verify Mode B full scope gets 480s timeout cap on a full Mode B stage budget (37.5m = 2250s),
            # while short 600s budgets remain proportionally bounded by V36's 0.25 * budget rule.
            ctx = ModelToolsContext(
                config=ModelToolsConfig(model_tools_enabled=True, model_pretrained_enabled=False),
                allowed_models=("builtin_ridge_mlp",),
            )
            tools_b = _make_tools(root / "mb", benches=[bench], model_context=ctx)
            tools_b.deadline = clock.now() + 2250.0
            tools_b.stage_budget_seconds = 2250.0
            vdir_b = tools_b.work / "variants" / "ok_full"
            vdir_b.mkdir(parents=True, exist_ok=True)
            (vdir_b / "predictor.py").write_text("# fast\nclass Predictor: pass\n", encoding="utf-8")
            seen_mb_caps: list[float | None] = []
            def _mb_judge(_t, _f, benches=None, total_seconds_cap=None, **_kw):
                seen_mb_caps.append(total_seconds_cap)
                tid_b = (benches or [bench])[0].task.id
                return {tid_b: {"status": "ok", "score": 0.25, "coverage": 1.0, "seconds": 0.1}}

            with (
                patch.object(tools_b, "incumbent_smoke", return_value=ref),
                patch.object(tools_b, "_judge_template", side_effect=_mb_judge),
                patch.object(tools_b, "_get_cached_evals", return_value=None),
            ):
                tools_b.screen_templates(["ok_full"], scope="full")
            self.assertTrue(seen_mb_caps and seen_mb_caps[0] is not None and seen_mb_caps[0] >= 400.0)


class TestBug6CustomTrainerSegmentId(unittest.TestCase):
    def test_custom_trainer_writes_segment_id_and_manifest_flag(self) -> None:
        bench_with_seg = _dual_future_bench(
            task_id="seg_yes@1", days=20, seed=3, with_probes=False, with_segment_id=True
        )
        bench_no_seg = _dual_future_bench(
            task_id="seg_no@1", days=20, seed=4, with_probes=False, with_segment_id=False
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "arts")
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("builtin_ridge_mlp",),
                ),
                run_id="evo:bug6",
                generation=1,
                artifacts=art_store,
            )
            tools = _make_tools(root, benches=[bench_with_seg, bench_no_seg], model_context=ctx)
            script = tools.work / "check_seg.py"
            script.write_text(
                "import argparse, json, pathlib, numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir'); ap.add_argument('--output-dir'); ap.add_argument('--config')\n"
                "args = ap.parse_args()\n"
                "dd, od = pathlib.Path(args.data_dir), pathlib.Path(args.output_dir)\n"
                "mf = json.loads((dd / 'manifest.json').read_text())\n"
                "t0, t1 = mf['tasks'][0], mf['tasks'][1]\n"
                "assert t0['has_segment_id'] is True, t0\n"
                "assert t1['has_segment_id'] is False, t1\n"
                "d0 = np.load(dd / t0['npz'], allow_pickle=False)\n"
                "d1 = np.load(dd / t1['npz'], allow_pickle=False)\n"
                "assert 'segment_id' in d0, list(d0.keys())\n"
                "assert d0['segment_id'].dtype == np.int64, d0['segment_id'].dtype\n"
                "assert d0['segment_id'].shape[0] == d0['values'].shape[0]\n"
                "assert 'segment_id' not in d1, list(d1.keys())\n"
                "np.savez(od / 'weights.npz', w=np.array([1.0], dtype=np.float32))\n"
                "(od / 'metrics.json').write_text(json.dumps({'device_used': 'cpu'}))\n",
                encoding="utf-8",
            )
            res = tools.train_standalone_model("seg_check_v1", "custom_neural", "check_seg.py")
            self.assertTrue(res["ok"])


class TestP02AnchoringRiskAndGroupDRO(unittest.TestCase):
    def test_agent_local_baseline_emits_anchoring_risk_and_cold_start_group_dro_ranking(self) -> None:
        b1 = synthetic_bench(
            task=synthetic_task(id="g1.t1@1", dataset="grp_a"), frame=synthetic_frame(days=20, seed=5)
        )
        b2 = synthetic_bench(
            task=synthetic_task(id="g2.t2@1", dataset="grp_b"), frame=synthetic_frame(days=20, seed=6)
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = {"g1.t1@1": 0.40, "g2.t2@1": 0.25}
            tools = _make_tools(root, benches=[b1, b2], agent_local_baseline=baseline)

            ref = {
                "g1.t1@1": {"status": "ok", "score": 0.0, "coverage": 1.0},
                "g2.t2@1": {"status": "ok", "score": 0.0, "coverage": 1.0},
            }
            reports_valley = {
                "g1.t1@1": {"status": "ok", "score": 0.52, "coverage": 1.0},  # gap = +0.12
                "g2.t2@1": {"status": "ok", "score": 0.17, "coverage": 1.0},  # gap = -0.08 -> anchoring risk!
            }
            reports_balanced = {
                "g1.t1@1": {"status": "ok", "score": 0.42, "coverage": 1.0},  # gap = +0.02
                "g2.t2@1": {"status": "ok", "score": 0.25, "coverage": 1.0},  # gap = 0.00 -> no risk
            }
            t_groups = {"g1.t1@1": "grp_a", "g2.t2@1": "grp_b"}
            res_valley = tools._screen_result(
                "valley", reports_valley, ref, task_groups=t_groups, agent_local_baseline=baseline
            )
            res_bal = tools._screen_result(
                "balanced", reports_balanced, ref, task_groups=t_groups, agent_local_baseline=baseline
            )

            self.assertAlmostEqual(res_valley["tasks"]["g2.t2@1"]["agent_local_ref"], 0.25, places=4)
            self.assertAlmostEqual(res_valley["tasks"]["g2.t2@1"]["gap_vs_agent_local"], -0.08, places=4)
            self.assertIn("anchoring_risk_warning", res_valley)
            expected_target = f"{0.25 + ANCHORING_BREAKOUT_MARGIN:.4f}"
            self.assertIn(expected_target, res_valley["anchoring_risk_warning"])
            self.assertNotIn("anchoring_risk_warning", res_bal)

            # Cold-start Group-DRO: mean(gap) - 0.5 * max(0, -min_group_gap)
            self.assertAlmostEqual(res_valley["group_dro_score"], -0.02, places=4)
            self.assertAlmostEqual(res_bal["group_dro_score"], 0.01, places=4)
            ranked = sorted([res_valley, res_bal], key=lambda it: tools._screen_sort_key(it, cold_start=True))
            self.assertEqual(ranked[0]["name"], "balanced")
            self.assertEqual(ranked[1]["name"], "valley")

    def test_evolver_md_has_oof_blend_guidance(self) -> None:
        # V31 Pillar 4: evolver.md deleted V17 anchoring_risk_warning prescription while keeping
        # concise paired ablation & ecotk.models guidance (anchoring_risk_warning remains in EVOLVE.md brief()).
        md_path = Path(evolver.__file__).with_name("evolver.md")
        md = md_path.read_text(encoding="utf-8")
        self.assertIn("screen_templates", md)
        self.assertIn("ecotk.models", md)
        self.assertLessEqual(len(md), 4200)


class TestP01BootstrapAndForceTemplateOnly(unittest.TestCase):
    def test_run_evolver_shared_interface_contract(self) -> None:
        sig = inspect.signature(run_evolver)
        expected = {
            "agent_local_baseline": None,
            "bootstrap_mode": False,
            "bootstrap_frontier": (),
            "force_template_only": False,
            "bootstrap_probe_floor": None,
        }
        for pname, default_val in expected.items():
            self.assertIn(pname, sig.parameters, f"run_evolver missing shared kwarg {pname!r}")
            self.assertEqual(sig.parameters[pname].default, default_val)

    def test_force_template_only_rejects_shell_edits_and_allows_template_only(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=20, seed=7))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[bench], force_template_only=True)

            b_txt = brief(
                generation=1,
                suite=SimpleNamespace(gates=SuiteGates()),
                tasks=[bench.task],
                benches={bench.task.id: bench},
                names=("a",),
                repeats=1,
                episode_minutes=5.0,
                episode_tokens=10_000,
                model=None,
                incumbent=tools.incumbent,
                limits=Limits(),
                forbidden=(),
                minutes=10.0,
                tokens=100_000,
                deadline=clock.now() + 600.0,
                force_template_only=True,
                bootstrap_mode=True,
                bootstrap_frontier=(
                    {"label": "boot_1", "score": 0.18, "probe_pass_rate": 0.72, "summary": "ridge"},
                ),
                bootstrap_probe_floor=0.60,
            )
            self.assertIn("force_template_only=True", b_txt)
            self.assertIn("bootstrap_mode=True", b_txt)
            self.assertIn("boot_1", b_txt)

            cand_dir = tools.work / "candidates" / "a"
            (cand_dir / "instructions.md").write_text("# Instructions\nExtra shell edit.\n", encoding="utf-8")
            (cand_dir / "harness.toml").write_text(
                (cand_dir / "harness.toml").read_text(encoding="utf-8").replace("base seed", "edited shell"),
                encoding="utf-8",
            )
            ok_rep = {
                bench.task.id: {
                    "status": "ok",
                    "score": 0.15,
                    "coverage": 1.0,
                    "fit_seconds": 0.05,
                    "seconds": 0.10,
                    "errors": [],
                    "stderr": "",
                    "cells": [{"cell": "y@1", "skill": 0.15}],
                }
            }
            ref_rep = {bench.task.id: {"status": "ok", "score": 0.0, "coverage": 1.0}}
            with (
                patch.object(tools, "_judge_template", return_value=ok_rep),
                patch.object(tools, "incumbent_smoke", return_value=ref_rep),
            ):
                chk_bad = tools.check_candidate("a")
            self.assertFalse(chk_bad["ok"])
            self.assertTrue(any("force_template_only" in p for p in chk_bad["problems"]), chk_bad["problems"])

            # Revert instructions.md and modify ONLY template/predictor.py -> MUST pass!
            (cand_dir / "instructions.md").write_text(
                (tools.incumbent.root / "instructions.md").read_text(encoding="utf-8"), encoding="utf-8"
            )
            pred_path = cand_dir / "template" / "predictor.py"
            pred_path.write_text(pred_path.read_text(encoding="utf-8") + "\n# pure template change\n", encoding="utf-8")
            with (
                patch.object(tools, "_judge_template", return_value=ok_rep),
                patch.object(tools, "incumbent_smoke", return_value=ref_rep),
            ):
                chk_ok = tools.check_candidate("a")
            self.assertTrue(chk_ok["ok"], chk_ok["problems"])
            self.assertTrue(chk_ok["template_only"])

    def test_bootstrap_probe_floor_and_run_evolver_frontier_artifacts(self) -> None:
        bench = _dual_future_bench(task_id="boot_p@1", days=20, seed=8, with_probes=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70)
            tools = _make_tools(root, benches=[bench], bootstrap_mode=True, suite_gates=gates)
            self.assertAlmostEqual(tools._effective_bootstrap_probe_floor(), 0.60, places=4)

            cand_65 = {
                bench.task.id: {
                    "total": 20, "evaluated": 20, "passed_count": 13, "failed_count": 7,
                    "skipped_count": 0, "probe_passed": False, "probe_pass_rate": 0.65, "probe_status": "ok",
                }
            }
            gate_65 = tools._evaluate_screen_probe_gate(cand_65, ref_probes={}, ref_reports={})
            self.assertTrue(gate_65.passed)

            cand_50 = {
                bench.task.id: {
                    "total": 20, "evaluated": 20, "passed_count": 10, "failed_count": 10,
                    "skipped_count": 0, "probe_passed": False, "probe_pass_rate": 0.50, "probe_status": "ok",
                }
            }
            gate_50 = tools._evaluate_screen_probe_gate(cand_50, ref_probes={}, ref_reports={})
            self.assertFalse(gate_50.passed)

            cand_err = {
                bench.task.id: {
                    "total": 20, "evaluated": 20, "passed_count": 0, "failed_count": 20,
                    "skipped_count": 0, "probe_passed": False, "probe_pass_rate": 0.0, "probe_status": "error",
                }
            }
            gate_err = tools._evaluate_screen_probe_gate(cand_err, ref_probes={}, ref_reports={})
            self.assertFalse(gate_err.passed)

            # Verify run_evolver writes evidence/bootstrap_frontier.md and archive/README.md
            ledger_path = root / "ledger.sqlite3"
            h_seed = resolve("seed")
            with Ledger(ledger_path) as db:
                db.append("evo:boot", "evolve_started", {
                    "suite": {"id": "demo", "train": [bench.task.id], "holdout_tasks": 0},
                    "config": {},
                    "seed": {"digest": h_seed.digest, "name": h_seed.name, "summary": h_seed.summary},
                })
                db.append("evo:boot", "round_started", {"generation": 1, "incumbent": h_seed.digest})
                view = fold(db.events("evo:boot"))

            seen_files: dict[str, str] = {}

            def fake_agent(*, root: Path, prompt: str, tools, on_close=None, **_kw):
                del prompt, tools
                bf = root / "work" / "evidence" / "bootstrap_frontier.md"
                ar = root / "work" / "archive" / "README.md"
                seen_files["frontier_md"] = bf.read_text(encoding="utf-8") if bf.is_file() else ""
                seen_files["archive_md"] = ar.read_text(encoding="utf-8") if ar.is_file() else ""
                seen_files["evolve_md"] = (root / "work" / "EVOLVE.md").read_text(encoding="utf-8")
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
                gates=gates,
                digest="sd1",
                tasks=lambda _side="train": [bench.task],
            )
            with (
                patch.dict(os.environ, {"ECOGYM_HOME": str(root / "home"), "ECOGYM_SCRATCH": str(root / "scratch")}),
                patch.object(evolver, "discover_runtime", return_value=fake_rt),
                patch.object(evolver, "make_gateway", return_value=fake_gw),
                patch.object(evolver, "run_agent", side_effect=fake_agent),
                patch.object(evolver, "check_workers", return_value=1),
                patch.object(evolver.EvolverTools, "collect", return_value=[]),
            ):
                run_evolver(
                    run_id="evo:boot",
                    generation=1,
                    incumbent=h_seed,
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
                    settings=EvolverSettings(model="deepseek/test", minutes=5, tokens=10_000, candidates=1),
                    bootstrap_mode=True,
                    bootstrap_frontier=(
                        {"label": "front_a", "score": 0.21, "probe_pass_rate": 0.68, "summary": "ridge+ar"},
                    ),
                    force_template_only=True,
                    bootstrap_probe_floor=0.60,
                    agent_local_baseline={bench.task.id: 0.30},
                )
            self.assertIn("front_a", seen_files["frontier_md"])
            self.assertIn("front_a", seen_files["archive_md"])
            self.assertIn("force_template_only=True", seen_files["evolve_md"])
            self.assertIn("agent_local_baseline", seen_files["evolve_md"])

            # Regression (#31 item 3): _render_bootstrap_frontier_md renders loop.py's delta_vs_seed_tpl &
            # diagnostic_violations mapping cleanly.
            loop_frontier_md = _render_bootstrap_frontier_md([
                {
                    "label": "b_step1_a",
                    "digest": "abcdef1234567890",
                    "step": 1,
                    "det_score": 0.2345,
                    "delta_vs_seed_tpl": 0.1845,
                    "probe_pass_rate": 0.75,
                    "diagnostic_violations": {"t1": 0.02, "t2": 0.065},
                    "summary": "step 1 frontier",
                }
            ])
            self.assertIn("det_score=+0.2345", loop_frontier_md)
            self.assertIn("Δ=+0.1845", loop_frontier_md)
            self.assertIn("probe=75.0%", loop_frontier_md)
            self.assertIn("viol=6.50%", loop_frontier_md)


class TestP1DeadEndRepairAndRelayEBShrinkage(unittest.TestCase):
    def test_dead_ends_persists_metrics_and_downgrades_on_targeted_repair(self) -> None:
        view = {
            "run_id": "evo:r1",
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "dead1234" + "0" * 56,
                            "status": "not_adopted",
                            "changes": [
                                {
                                    "path": "template/predictor.py",
                                    "patch": "+# line1\n+# line2\n+# line3\n+# line4\n+# line5\n",
                                }
                            ],
                            "smoke": {
                                "probes": {"pass_rate": 0.55},
                                "diagnostics": {"max_violation_rate": 0.12},
                                "tasks": {
                                    "g1.t1@1": {"score": 0.10},
                                    "g2.t2@1": {"score": 0.02},
                                },
                            },
                            "decision": {
                                "adopted": False,
                                "delta": -0.01,
                                "probe_pass_rate": 0.55,
                                "diagnostic_violations": {"g2.t2@1": 0.12},
                            },
                        }
                    ],
                }
            ],
        }
        items = dead_ends([view], 0.005, current="evo:r1", task_groups={"g1.t1@1": "g1", "g2.t2@1": "g2"})
        self.assertEqual(len(items), 1)
        de = items[0]
        self.assertAlmostEqual(de["probe_pass_rate"], 0.55, places=4)
        self.assertAlmostEqual(de["max_violation_rate"], 0.12, places=4)
        self.assertAlmostEqual(de["min_group_local"], 0.02, places=4)

        bench = synthetic_bench(frame=synthetic_frame(days=20, seed=9))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gates = SuiteGates(max_diagnostic_violation_rate=0.05)
            tools = _make_tools(
                root, benches=[bench], suite_gates=gates, dead_ends_list=items, stagnant_rounds=1
            )

            mine = set(items[0]["lines"])
            # V31 Pillar 2: raw line-overlap dead_end_problems is demoted to dead_end_warnings
            # (while functional clones are hard-blocked by _rejected_prediction_twin_problem).
            probs_no_rep = tools.dead_end_problems(
                "a",
                mine=mine,
                cand_probe_pass_rate=0.56,
                cand_max_violation_rate=0.11,
                cand_min_group_local=0.03,
            )
            self.assertEqual(probs_no_rep, [])
            warns_no_rep = tools.dead_end_warnings(
                "a",
                mine=mine,
                cand_probe_pass_rate=0.56,
                cand_max_violation_rate=0.11,
                cand_min_group_local=0.03,
            )
            self.assertTrue(warns_no_rep)

            # Targeted probe repair (+0.05) -> downgraded to soft warning!
            probs_p = tools.dead_end_problems("a", mine=mine, cand_probe_pass_rate=0.61)
            warns_p = tools.dead_end_warnings("a", mine=mine, cand_probe_pass_rate=0.61)
            self.assertFalse(probs_p)
            self.assertTrue(warns_p)

            # Targeted violation clearance (0.12 > 0.05 -> 0.02 <= 0.05) -> downgraded to soft warning!
            probs_v = tools.dead_end_problems("a", mine=mine, cand_max_violation_rate=0.02)
            warns_v = tools.dead_end_warnings("a", mine=mine, cand_max_violation_rate=0.02)
            self.assertFalse(probs_v)
            self.assertTrue(warns_v)

            # Targeted worst-group breakout (+0.03: 0.02 -> 0.06) -> downgraded to soft warning!
            probs_g = tools.dead_end_problems("a", mine=mine, cand_min_group_local=0.06)
            warns_g = tools.dead_end_warnings("a", mine=mine, cand_min_group_local=0.06)
            self.assertFalse(probs_g)
            self.assertTrue(warns_g)

            # End-to-end check_candidate(): dead_end_problems runs AFTER _judge_template and honors probe repair!
            cand_dir = tools.work / "candidates" / "a"
            (cand_dir / "harness.toml").write_text(
                (cand_dir / "harness.toml").read_text(encoding="utf-8").replace("base seed", "repaired dead end"),
                encoding="utf-8",
            )
            pred_path = cand_dir / "template" / "predictor.py"
            pred_path.write_text(
                pred_path.read_text(encoding="utf-8")
                + "\n# line1\n# line2\n# line3\n# line4\n# line5\n",
                encoding="utf-8",
            )
            ref_rep = {bench.task.id: {"status": "ok", "score": 0.0, "coverage": 1.0}}
            rep_no_repair = {
                bench.task.id: {
                    "status": "ok", "score": 0.02, "coverage": 1.0,
                    "fit_seconds": 0.05, "seconds": 0.10, "errors": [], "stderr": "",
                    "cells": [{"cell": "y@1", "skill": 0.02}],
                    "probes": {
                        "total": 10, "evaluated": 10, "passed_count": 5, "failed_count": 5,
                        "skipped_count": 0, "probe_passed": False, "probe_pass_rate": 0.55, "probe_status": "ok",
                    },
                }
            }
            rep_repaired = {
                bench.task.id: {
                    "status": "ok", "score": 0.02, "coverage": 1.0,
                    "fit_seconds": 0.05, "seconds": 0.10, "errors": [], "stderr": "",
                    "cells": [{"cell": "y@1", "skill": 0.02}],
                    "probes": {
                        "total": 10, "evaluated": 10, "passed_count": 7, "failed_count": 3,
                        "skipped_count": 0, "probe_passed": True, "probe_pass_rate": 0.70, "probe_status": "ok",
                    },
                }
            }
            with (
                patch.object(tools, "_judge_template", return_value=rep_no_repair),
                patch.object(tools, "incumbent_smoke", return_value=ref_rep),
            ):
                chk_warned = tools.check_candidate("a")
            # V31 Pillar 2: raw line-overlap dead_end is demoted to soft warning (not hard block)
            self.assertTrue(chk_warned["ok"], chk_warned["problems"])
            self.assertTrue(
                any("g1a" in w and "没有采纳" in w for w in chk_warned["warnings"]),
                chk_warned["warnings"],
            )

            with (
                patch.object(tools, "_judge_template", return_value=rep_repaired),
                patch.object(tools, "incumbent_smoke", return_value=ref_rep),
            ):
                chk_allowed = tools.check_candidate("a")
            self.assertTrue(chk_allowed["ok"], chk_allowed["problems"])
            self.assertTrue(
                any("定向修复" in w and "降级为软提醒" in w for w in chk_allowed["warnings"]),
                chk_allowed["warnings"],
            )

    def test_relay_single_s1_carried_leader_eb_shrinkage_preserves_clean_runner_up(self) -> None:
        stages = [
            {
                "stage": 1,
                "finished": True,
                "tasks": ["t1", "t2", "t3"],
                "candidates": [
                    {"name": "a", "digest": "da" + "0" * 62, "status": "valid", "template_only": True},
                    {"name": "b", "digest": "db" + "0" * 62, "status": "valid", "template_only": True},
                    {"name": "c", "digest": "dc" + "0" * 62, "status": "valid", "template_only": True},
                ],
                "ranking": [
                    {
                        "name": "a", "digest": "da" + "0" * 62, "mean_delta": 0.030,
                        "beats_incumbent": True, "paired": 3, "better": 3,
                        "task_deltas": [
                            {"task": "t1", "delta": 0.030, "norm_delta": 0.030},
                            {"task": "t2", "delta": 0.030, "norm_delta": 0.030},
                            {"task": "t3", "delta": 0.030, "norm_delta": 0.030},
                        ],
                    },
                    {
                        "name": "b", "digest": "db" + "0" * 62, "mean_delta": 0.025,
                        "beats_incumbent": True, "paired": 3, "better": 3,
                        "task_deltas": [
                            {"task": "t1", "delta": 0.025, "norm_delta": 0.025},
                            {"task": "t2", "delta": 0.025, "norm_delta": 0.025},
                            {"task": "t3", "delta": 0.025, "norm_delta": 0.025},
                        ],
                    },
                    {
                        "name": "c", "digest": "dc" + "0" * 62, "mean_delta": 0.015,
                        "beats_incumbent": True, "paired": 3, "better": 2,
                        "task_deltas": [
                            {"task": "t1", "delta": 0.060, "norm_delta": 0.060},
                            {"task": "t2", "delta": 0.055, "norm_delta": 0.055},
                            {"task": "t3", "delta": -0.070, "norm_delta": -0.070},
                        ],
                    },
                ],
            },
            {
                "stage": 2,
                "finished": True,
                "tasks": ["t4", "t5", "t6"],
                "candidates": [
                    {
                        "name": "a", "digest": "da" + "0" * 62, "status": "valid",
                        "template_only": True, "carried_leader": True,
                    },
                    {"name": "d", "digest": "dd" + "0" * 62, "status": "valid", "template_only": True},
                ],
                "ranking": [
                    {
                        "name": "a", "digest": "da" + "0" * 62, "mean_delta": -0.040,
                        "beats_incumbent": False, "paired": 3, "better": 0,
                        "task_deltas": [
                            {"task": "t4", "delta": -0.040, "norm_delta": -0.040},
                            {"task": "t5", "delta": -0.040, "norm_delta": -0.040},
                            {"task": "t6", "delta": -0.040, "norm_delta": -0.040},
                        ],
                    },
                    {
                        "name": "d", "digest": "dd" + "0" * 62, "mean_delta": -0.010,
                        "beats_incumbent": False, "paired": 3, "better": 0,
                        "task_deltas": [
                            {"task": "t4", "delta": -0.010, "norm_delta": -0.010},
                            {"task": "t5", "delta": -0.010, "norm_delta": -0.010},
                            {"task": "t6", "delta": -0.010, "norm_delta": -0.010},
                        ],
                    },
                ],
            },
        ]
        ranked = select_finalists(stages, limit=3)
        selected_digests = [r["digest"] for r in ranked]
        # Clean S1 runner-up cand_b survives (EB shrinkage prevents negative regression from killing it)
        self.assertIn("db" + "0" * 62, selected_digests)
        # Tail-crash S1 cand_c (severe -0.070 crash -> robust_norm_delta <= 0) is still filtered out!
        self.assertNotIn("dc" + "0" * 62, selected_digests)


class TestP2ControlBlindBlendGatesDryRunAndDiscoveryAcquire(unittest.TestCase):
    def test_control_blind_exact_zero_action_sensitivity_for_tabular_sequence_and_custom(self) -> None:
        bench = _dual_future_bench(task_id="cb_test@1", days=20, seed=12, with_probes=True)
        prefix = [calibration_fit_prefix_data(bench)]
        spec = predictor_spec(bench)
        n_hist = 120
        hist = _FakeFrame(
            {c: bench.frame.columns[c][:n_hist] for c in ("y", "w_env", "u_ctrl")},
            index=bench.frame.time[:n_hist],
        )
        fut_base = _FakeFrame({"w_env": [0.5, 0.6, 0.7], "u_ctrl": [0.2, 0.3, 0.4]})
        fut_act_pert = _FakeFrame({"w_env": [0.5, 0.6, 0.7], "u_ctrl": [100.2, 100.3, 100.4]})
        fut_env_pert = _FakeFrame({"w_env": [5.5, 5.6, 5.7], "u_ctrl": [0.2, 0.3, 0.4]})

        # 1) Tabular CI with control_blind=True vs control_blind=False
        payload_cb, ci_cb, schema_cb = EvolverTools._prepare_standalone_train_data(
            prefix, is_sequence=False, feature_schema={"control_blind": True}
        )
        payload_open, _, schema_open = EvolverTools._prepare_standalone_train_data(
            prefix, is_sequence=False, feature_schema={"control_blind": False}
        )
        self.assertTrue(ci_cb)
        self.assertTrue(schema_cb["control_blind"])
        # V2 tabular_features omits action future slots structurally under control_blind=True (0 slots vs 1 open)
        self.assertEqual(schema_cb["action_future_slots"], 0)
        self.assertEqual((schema_cb.get("role_future_slots") or {}).get("action"), 0)
        self.assertEqual(schema_open["action_future_slots"], 1)
        self.assertFalse(schema_open.get("control_blind", False))
        self.assertEqual(payload_cb["X_train"].shape[0], payload_open["X_train"].shape[0])

        # 2) Sequence CI with control_blind=True
        payload_seq_cb, seq_ci, schema_seq_cb = EvolverTools._prepare_standalone_train_data(
            prefix, is_sequence=True, feature_schema={"control_blind": True}
        )
        self.assertTrue(seq_ci)
        self.assertTrue(schema_seq_cb["control_blind"])
        # Action future slot channels (indices 0, 1 of 3D future tensor) are identically 0.0
        fut_3d = payload_seq_cb["futures"][0]
        self.assertTrue(np.all(fut_3d[:, :, :2] == 0.0))

        with tempfile.TemporaryDirectory() as tmp:
            # Tabular CI inference check
            tpl_cb = Path(tmp) / "tpl_cb"
            EvolverTools._render_artifact_probe_template(
                tpl_cb, "a" * 64, "tabular_regressor", "art_cb",
                is_sequence=False, channel_independent=True, feature_schema=schema_cb,
            )
            fake_tab_mod = SimpleNamespace(
                predict_artifact=lambda _dig, req: np.sum(np.asarray(req["X_test"], dtype=np.float64), axis=1)
            )
            ns: dict = {}
            with patch.dict(sys.modules, {"ecogym_models": fake_tab_mod}):
                exec(compile((tpl_cb / "predictor.py").read_text(encoding="utf-8"), "predictor.py", "exec"), ns)
            pred = ns["Predictor"](spec)
            pred.fit(hist)
            self.assertEqual(pred.forecast(hist, future=fut_base)["y"], pred.forecast(hist, future=fut_act_pert)["y"])
            self.assertNotEqual(
                pred.forecast(hist, future=fut_base)["y"], pred.forecast(hist, future=fut_env_pert)["y"]
            )

            # Sequence CI inference check
            tpl_seq = Path(tmp) / "tpl_seq"
            EvolverTools._render_artifact_probe_template(
                tpl_seq, "c" * 64, "sequence_forecaster", "art_seq",
                is_sequence=True, channel_independent=True, feature_schema=schema_seq_cb,
            )
            fake_seq_mod = SimpleNamespace(
                predict_artifact=lambda _dig, req, spec=None: {
                    "y": [
                        float(np.sum(req["future"]) + np.sum(req["history_tail"][-1]))
                        for _ in (spec or {}).get("horizons", [1, 3])
                    ]
                }
            )
            ns_s: dict = {}
            with patch.dict(sys.modules, {"ecogym_models": fake_seq_mod}):
                exec(compile((tpl_seq / "predictor.py").read_text(encoding="utf-8"), "predictor.py", "exec"), ns_s)
            spred = ns_s["Predictor"](spec)
            spred.fit(hist)
            self.assertEqual(
                spred.forecast(hist, future=fut_base)["y"], spred.forecast(hist, future=fut_act_pert)["y"]
            )
            self.assertNotEqual(
                spred.forecast(hist, future=fut_base)["y"], spred.forecast(hist, future=fut_env_pert)["y"]
            )

            # Custom Track-2 probe template inference check
            tpl_cust = Path(tmp) / "tpl_cust"
            EvolverTools._render_custom_artifact_probe_template(
                tpl_cust, "b" * 64, "custom_ode", "art_c", context_length=16, control_blind=True
            )
            seen_futs: list[np.ndarray] = []

            def fake_cust_pred(_dig, payload, *, future=None, spec=None):
                del _dig, future, spec
                f_arr = np.asarray(payload["future"], dtype=np.float64)
                seen_futs.append(f_arr.copy())
                return {"y": [float(np.sum(f_arr)), float(np.mean(f_arr))]}

            ns_c: dict = {}
            with patch.dict(sys.modules, {"ecogym_models": SimpleNamespace(predict_artifact=fake_cust_pred)}):
                exec(compile((tpl_cust / "predictor.py").read_text(encoding="utf-8"), "predictor.py", "exec"), ns_c)
            cpred = ns_c["Predictor"](spec)
            cb1 = cpred.forecast(hist, future=fut_base)
            cb2 = cpred.forecast(hist, future=fut_act_pert)
            cb3 = cpred.forecast(hist, future=fut_env_pert)
            self.assertEqual(cb1["y"], cb2["y"])
            self.assertNotEqual(cb1["y"], cb3["y"])
            self.assertTrue(np.all(seen_futs[1][:, 1] == 0.0))

    def test_builtin_trainer_forwards_control_blind_in_config_and_honors_explicit_multivariate_override(self) -> None:
        bench = _dual_future_bench(task_id="cb_broker@1", days=20, seed=19, with_probes=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "arts")
            seen_calls: list[dict] = []

            class _FakeBroker:
                def train_standalone(self, **kwargs):
                    seen_calls.append(dict(kwargs))
                    w_path = root / f"w_{len(seen_calls)}.npz"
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
                    enabled_models=("patchtst_revin", "dlinear_revin"),
                    model_max_trains_per_gen=5,
                ),
                run_id="evo:cb_cfg",
                generation=1,
                artifacts=art_store,
                broker=_FakeBroker(),
            )
            tools = _make_tools(root / "w", benches=[bench], model_context=ctx)
            with patch.object(
                tools, "_evaluate_probe_template", return_value={"status": "ok", "mean": 0.10}
            ):
                # 1) Default CI call -> config["control_blind"] == True forwarded to broker.train_standalone
                r1 = tools.train_standalone_model("ci_default_v1", "sequence_forecaster", "patchtst_revin")
                # 2) Explicit control_blind=True with channel_independent=False -> honored (not silently forced False)
                r2 = tools.train_standalone_model(
                    "multi_cb_v1",
                    "sequence_forecaster",
                    "patchtst_revin",
                    feature_schema={"channel_independent": False},
                    control_blind=True,
                )
                # 3) Default multivariate (control_blind=None, channel_independent=False) -> False
                r3 = tools.train_standalone_model(
                    "multi_open_v1",
                    "sequence_forecaster",
                    "patchtst_revin",
                    feature_schema={"channel_independent": False},
                )
            self.assertTrue(r1["control_blind"])
            self.assertTrue(seen_calls[0]["config"]["control_blind"])
            self.assertTrue(seen_calls[0]["feature_schema"]["control_blind"])

            self.assertTrue(r2["control_blind"])
            self.assertTrue(seen_calls[1]["config"]["control_blind"])
            self.assertTrue(seen_calls[1]["feature_schema"]["control_blind"])
            # Multivariate shared_future_columns excluded action-role column 'u_ctrl', keeping 'w_env'
            self.assertEqual(seen_calls[1]["feature_schema"].get("shared_future_columns"), ["w_env"])

            self.assertFalse(r3["control_blind"])
            self.assertFalse(seen_calls[2]["config"]["control_blind"])
            self.assertEqual(
                set(seen_calls[2]["feature_schema"].get("shared_future_columns") or ()), {"w_env", "u_ctrl"}
            )

    def test_convex_blend_probe_template_and_train_standalone_blend_gates(self) -> None:
        bench = _dual_future_bench(task_id="blend_g@1", days=30, seed=14, with_probes=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Directly verify _build_convex_blend_probe_template merges manifests, preserves lazy sibling imports
            #    in incumbent template during fit()/forecast() (#31 item 2), and computes (1-w)*inc + w*art
            inc_tpl = root / "inc_tpl"
            art_tpl = root / "art_tpl"
            inc_tpl.mkdir()
            art_tpl.mkdir()
            (inc_tpl / "lazy_inc_helper_v17.py").write_text(
                "def offset_val(u): return 10.0 + float(u)\n", encoding="utf-8"
            )
            (inc_tpl / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec; self._helper = None\n"
                "    def fit(self, history, future=None):\n"
                "        import lazy_inc_helper_v17\n"
                "        self._helper = lazy_inc_helper_v17\n"
                "    def forecast(self, history, future=None):\n"
                "        if self._helper is None:\n"
                "            import lazy_inc_helper_v17\n"
                "            self._helper = lazy_inc_helper_v17\n"
                "        u = float(future['u_ctrl'].to_numpy()[0]) if future is not None else 0.0\n"
                "        v = self._helper.offset_val(u)\n"
                "        return {t: [v for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            (art_tpl / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): pass\n"
                "    def forecast(self, history, future=None):\n"
                "        return {t: [20.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            (art_tpl / "model_tools.json").write_text(
                json.dumps({"schema": "ecogym.model-tools/1", "artifacts": [{"alias": "a1", "digest": "d" * 64}]}),
                encoding="utf-8",
            )
            blend_dir = root / "blend_tpl"
            _build_convex_blend_probe_template(blend_dir, inc_tpl, art_tpl, 0.4)
            merged_mf = json.loads((blend_dir / "model_tools.json").read_text(encoding="utf-8"))
            self.assertEqual(len(merged_mf["artifacts"]), 1)
            b_ns: dict = {"__file__": str(blend_dir / "predictor.py")}
            exec(compile((blend_dir / "predictor.py").read_text(encoding="utf-8"), "predictor.py", "exec"), b_ns)
            bp = b_ns["Predictor"]({"targets": ["y"], "horizons": [1, 3]})
            bp.fit(_FakeFrame({"y": [1.0]}))
            b_out0 = bp.forecast(_FakeFrame({"y": [1.0]}), future=_FakeFrame({"u_ctrl": [0.0, 0.0]}))
            b_out2 = bp.forecast(_FakeFrame({"y": [1.0]}), future=_FakeFrame({"u_ctrl": [2.0, 2.0]}))
            # (1 - 0.4) * 10 + 0.4 * 20 = 14.0; with u_ctrl=+2 -> 0.6 * 12 + 0.4 * 20 = 15.2 (strictly positive!)
            self.assertAlmostEqual(b_out0["y"][0], 14.0, places=6)
            self.assertAlmostEqual(b_out2["y"][0], 15.2, places=6)
            sys.modules.pop("lazy_inc_helper_v17", None)
            inc_str = str(blend_dir / "_inc_tpl")
            if inc_str in sys.path:
                sys.path.remove(inc_str)

            # 2) Verify train_standalone_model exposes blend_probe_pass_rate & blend_diagnostic_violation_rate
            art_store = ArtifactStore(root / "arts")
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("builtin_ridge_mlp",),
                    model_max_trains_per_gen=3,
                ),
                run_id="evo:blend_g",
                generation=1,
                artifacts=art_store,
            )
            events_log: list[tuple[str, dict]] = []
            tools = _make_tools(root / "w", benches=[bench], model_context=ctx, events_log=events_log)

            script = tools.work / "train_blend.py"
            script.write_text(
                "import argparse, json, pathlib, numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir'); ap.add_argument('--output-dir'); ap.add_argument('--config')\n"
                "args = ap.parse_args()\n"
                "od = pathlib.Path(args.output_dir)\n"
                "cfg = json.loads(pathlib.Path(args.config).read_text())\n"
                "assert cfg['control_blind'] is True, cfg\n"
                "np.savez(od / 'weights.npz', w=np.array([1.0], dtype=np.float32))\n"
                "(od / 'model_def.py').write_text(\n"
                "    'import numpy as np\\n'\n"
                "    'def predict(weights_path, arrays, manifest, spec):\\n'\n"
                "    '    v = float(np.nanmean(arrays[\"values\"]))\\n'\n"
                "    '    hs = [v + 0.1 * i for i, _ in enumerate(spec[\"horizons\"])]\\n'\n"
                "    '    return {t: hs for t in spec[\"targets\"]}\\n'\n"
                ")\n"
                "(od / 'metrics.json').write_text(json.dumps({'device_used': 'cpu', 'train_loss': 0.1}))\n",
                encoding="utf-8",
            )

            seen_eval_kw: list[dict] = []

            def fake_eval_probe(_tpl_dir, *, label, scope, run_probes=None, evaluate_blend_gates=False, **_kw):
                del label
                seen_eval_kw.append({"run_probes": run_probes, "evaluate_blend_gates": evaluate_blend_gates})
                return {
                    "status": "ok",
                    "mean": 0.24,
                    "gain": 0.03,
                    "pre_mean": 0.20,
                    "pre_gain": 0.02,
                    "walk_forward_gain": 0.025,
                    "err_corr": 0.72,
                    "blend_w": 0.35,
                    "blend_pre_gain": 0.032,
                    "blend_uq_gain": 0.041,
                    "blend_wf_gain": 0.041,
                    "blend_probe_pass_rate": 0.875,
                    "blend_diagnostic_violation_rate": 0.0125,
                    "probes": {"tasks": 1, "evaluated_tasks": 1, "passed": True, "pass_rate": 0.80},
                    "scope": scope,
                    "tasks_evaluated": [bench.task.id],
                }

            with patch.object(tools, "_evaluate_probe_template", side_effect=fake_eval_probe):
                res = tools.train_standalone_model("blend_art_v1", "custom_ode", "train_blend.py", control_blind=True)

            self.assertTrue(res["ok"])
            self.assertTrue(res["control_blind"])
            self.assertAlmostEqual(res["blend_probe_pass_rate"], 0.875, places=4)
            self.assertAlmostEqual(res["blend_diagnostic_violation_rate"], 0.0125, places=6)
            self.assertTrue(seen_eval_kw[0]["evaluate_blend_gates"])

            in_session_md = (tools.work / "evidence" / "model_artifacts.md").read_text(encoding="utf-8")
            self.assertIn("blend_probe_pass_rate=`0.8750`", in_session_md)
            self.assertIn("blend_diagnostic_violation_rate=`0.012500`", in_session_md)
            self.assertIn("control_blind=`true`", in_session_md)

            ev_kind, ev_body = events_log[0]
            self.assertEqual(ev_kind, "evolver_model_trained")
            self.assertEqual(ev_body["metrics"]["blend_probe_pass_rate"], 0.875)
            self.assertEqual(ev_body["metrics"]["blend_diagnostic_violation_rate"], 0.0125)
            ledger_path = root / "ledger.sqlite3"
            with Ledger(ledger_path) as db:
                db.append("evo:blend_g", "evolve_started", {
                    "seed": {"digest": "s0", "name": "seed"},
                    "suite": {"id": "demo", "train": [bench.task.id]},
                    "config": {"model_tools_enabled": True},
                })
                db.append("evo:blend_g", "round_started", {"generation": 1, "incumbent": "s0"})
                db.append("evo:blend_g", ev_kind, ev_body)
                view = fold(db.events("evo:blend_g"))
            next_md = model_artifacts_summary(view)
            self.assertIn("blend_probe_pass_rate=0.875", next_md)
            self.assertIn("blend_diagnostic_violation_rate=0.0125", next_md)

    def test_track2_sandbox_py_contract_dry_run_diagnostics_and_budget_refund(self) -> None:
        bench = _dual_future_bench(task_id="dry_t2@1", days=20, seed=15, with_probes=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "arts")
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("builtin_ridge_mlp",),
                    model_max_trains_per_gen=5,
                ),
                run_id="evo:dry",
                generation=1,
                artifacts=art_store,
            )
            tools = _make_tools(root, benches=[bench], model_context=ctx)

            def _write_trainer(fname: str, model_def_code: str) -> None:
                (tools.work / fname).write_text(
                    "import argparse, json, pathlib, numpy as np\n"
                    "ap = argparse.ArgumentParser()\n"
                    "ap.add_argument('--data-dir'); ap.add_argument('--output-dir'); ap.add_argument('--config')\n"
                    "args = ap.parse_args()\n"
                    "od = pathlib.Path(args.output_dir)\n"
                    "np.savez(od / 'weights.npz', w=np.array([1.0], dtype=np.float32))\n"
                    f"(od / 'model_def.py').write_text({model_def_code!r}, encoding='utf-8')\n"
                    "(od / 'metrics.json').write_text(json.dumps({'device_used': 'cpu'}))\n",
                    encoding="utf-8",
                )

            before = ctx.train_budget_remaining

            _write_trainer(
                "train_exc.py",
                "def predict(weights_path, arrays, manifest, spec):\n    return 1 / 0\n",
            )
            with self.assertRaises(ToolError) as cm_exc:
                tools.train_standalone_model("bad_exc_v1", "custom_ode", "train_exc.py")
            self.assertIn("ZeroDivisionError", str(cm_exc.exception))
            self.assertIn("Traceback", str(cm_exc.exception))
            self.assertEqual(ctx.train_budget_remaining, before)

            _write_trainer(
                "train_shape.py",
                "import numpy as np\n"
                "def predict(weights_path, arrays, manifest, spec):\n"
                "    return np.zeros((5, 7), dtype=np.float64)\n",
            )
            with self.assertRaises(ToolError) as cm_sh:
                tools.train_standalone_model("bad_shape_v1", "custom_ode", "train_shape.py")
            self.assertIn("shape_mismatch", str(cm_sh.exception))
            self.assertIn("(5, 7)", str(cm_sh.exception))
            self.assertEqual(ctx.train_budget_remaining, before)

            _write_trainer(
                "train_nan.py",
                "def predict(weights_path, arrays, manifest, spec):\n"
                "    return {t: [1.0, float('nan')] for t in spec['targets']}\n",
            )
            with self.assertRaises(ToolError) as cm_nan:
                tools.train_standalone_model("bad_nan_v1", "custom_ode", "train_nan.py")
            self.assertIn("non_finite_output", str(cm_nan.exception))
            self.assertIn("NaN/Inf", str(cm_nan.exception))
            self.assertEqual(ctx.train_budget_remaining, before)
            self.assertEqual(len(art_store.list()), 0)

            _write_trainer(
                "train_ok.py",
                "import numpy as np\n"
                "def predict(weights_path, arrays, manifest, spec):\n"
                "    v = float(np.nanmean(arrays['values']))\n"
                "    f = float(np.nanmean(arrays['future'])) if 'future' in arrays else 0.0\n"
                "    hs = [v + 0.5 * f + 0.1 * i for i, _ in enumerate(spec['horizons'])]\n"
                "    return {t: hs for t in spec['targets']}\n",
            )
            with patch.object(
                tools, "_evaluate_probe_template", return_value={"status": "ok", "mean": 0.12}
            ):
                ok_res = tools.train_standalone_model("good_t2_v1", "custom_ode", "train_ok.py")
            self.assertTrue(ok_res["ok"])
            self.assertTrue(ok_res["contract_dry_run"]["ok"])
            self.assertEqual(ctx.train_budget_remaining, before - 1)

    def test_discover_methods_attaches_acquire_tools_with_smoke_check_and_gating(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=20, seed=16))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            traj = root / "traj"
            traj.mkdir()
            url = "https://arxiv.org/abs/2501.00001"
            body = {"content": [
                {"type": "web_search_tool_result", "content": [
                    {"type": "web_search_result", "url": url, "title": "Open Seq Model"},
                ]},
            ]}
            with gzip.open(traj / "llm_calls.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "path": "/anthropic/v1/messages",
                    "status": 200,
                    "request": {"messages": [{"content": [{"text": "Perform a web search for the query: open seq"}]}]},
                    "response": json.dumps(body),
                }) + "\n")

            fake_acq = types.ModuleType("ecogym.episodes.models.acquire")

            def fake_install(pkgs, *, model_python, reason="", cancel=None):
                del model_python, reason, cancel
                for p in pkgs:
                    if p.startswith("-"):
                        raise ValueError(f"invalid package spec: {p}")
                return {"ok": True, "packages": list(pkgs), "installed_versions": {p: "1.0.0" for p in pkgs}}

            def fake_download(
                repo_id,
                *,
                revision=None,
                allow_patterns=None,
                ignore_patterns=None,
                reason="",
                model_python=None,
                cancel=None,
            ):
                del allow_patterns, ignore_patterns, reason, model_python, cancel
                if "/" not in repo_id or ".." in repo_id:
                    raise ValueError(f"invalid repo_id: {repo_id}")
                return {
                    "ok": True,
                    "repo_id": repo_id,
                    "revision": revision or "main",
                    "resolved_revision": "abc123",
                    "local_path": str(root / "acq" / repo_id.replace("/", "__")),
                    "size_bytes": 2 * 1024 * 1024,
                    "files_count": 3,
                }

            fake_acq.install_model_package = fake_install
            fake_acq.download_model_weights = fake_download

            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                ),
                allowed_models=("builtin_ridge_mlp",),
            )
            rt = SimpleNamespace(
                python=Path(sys.executable),
                model_python=Path(sys.executable),
                dsh=Path("/bin/true"),
            )
            events_log: list[tuple[str, dict]] = []
            seen_enabled: dict = {}

            def fake_agent_on(**kwargs):
                tools_map = {t.name: t for t in kwargs["tools"]}
                seen_enabled["tool_names"] = set(tools_map.keys())
                try:
                    tools_map["install_model_package"].handler(packages=["--index-url=http://bad.invalid"])
                    seen_enabled["rejected_flag"] = False
                except ToolError:
                    seen_enabled["rejected_flag"] = True
                pkg_out = tools_map["install_model_package"].handler(
                    packages=["json"], reason="smoke test import"
                )
                seen_enabled["pkg_out"] = pkg_out
                wt_out = tools_map["download_model_weights"].handler(
                    repo_id="open-org/cov-model", revision="v1", reason="discovery pre-download"
                )
                seen_enabled["wt_out"] = wt_out
                return Session("finished", 0, False, 1, 10, 10, 1, 1, 0, 0, "done", {}, {"web_queries": []})

            with (
                patch.object(evolver, "_import_acquire_module", return_value=fake_acq),
                patch.object(evolver, "make_gateway", return_value=Mock()),
                patch.object(evolver, "run_agent", side_effect=fake_agent_on),
                patch("ecogym.episodes.models.catalog.invalidate_capability_cache"),
            ):
                handoff, _ = _discover_methods(
                    root=root / "disc_on",
                    trajectory=traj,
                    runtime=rt,
                    settings=EvolverSettings(minutes=4, tokens=400),
                    tasks=[bench.task],
                    benches={bench.task.id: bench},
                    limits=Limits(),
                    started=clock.now(),
                    cancel=None,
                    observe_search=Mock(),
                    model_context=ctx,
                    event=lambda k, b: events_log.append((k, b)),
                    generation=1,
                    model_acquire_enabled=True,
                )

            self.assertIn("install_model_package", seen_enabled["tool_names"])
            self.assertIn("download_model_weights", seen_enabled["tool_names"])
            self.assertTrue(seen_enabled["rejected_flag"])
            self.assertTrue(seen_enabled["pkg_out"]["ok"])
            self.assertTrue(seen_enabled["pkg_out"]["import_smoke"]["passed"])
            self.assertTrue(seen_enabled["wt_out"]["ok"])
            self.assertEqual(len(events_log), 2)
            self.assertEqual(len(handoff.get("acquired_resources") or ()), 2)

            mg = method_guidance(
                "autonomous",
                generation=1,
                registry=None,
                search=True,
                view={"rounds": []},
                discovery=handoff,
                mode_b_training=True,
                mode_b_acquire=True,
            )
            self.assertIn("acquired_resources", mg)
            self.assertIn("open-org/cov-model", mg)
            self.assertIn("install_model_package", AUTONOMOUS_MODE_B_DISCOVERY_PROMPT)

            bad_smoke = _smoke_check_installed_packages(Path(sys.executable), ["nonexistent_pkg_xyz_99999"])
            self.assertFalse(bad_smoke["passed"])
            self.assertIn("nonexistent_pkg_xyz_99999", bad_smoke["failed"])

            seen_off: dict = {}

            def fake_agent_off(**kwargs):
                seen_off["tool_names"] = {t.name for t in kwargs["tools"]}
                return Session("finished", 0, False, 1, 10, 10, 1, 1, 0, 0, "done", {}, {"web_queries": []})

            with (
                patch.object(evolver, "make_gateway", return_value=Mock()),
                patch.object(evolver, "run_agent", side_effect=fake_agent_off),
            ):
                _discover_methods(
                    root=root / "disc_off",
                    trajectory=traj,
                    runtime=rt,
                    settings=EvolverSettings(minutes=4, tokens=400),
                    tasks=[bench.task],
                    benches={bench.task.id: bench},
                    limits=Limits(),
                    started=clock.now(),
                    cancel=None,
                    observe_search=Mock(),
                    model_context=ctx,
                    model_acquire_enabled=False,
                )
            self.assertNotIn("install_model_package", seen_off["tool_names"])
            self.assertNotIn("download_model_weights", seen_off["tool_names"])


if __name__ == "__main__":
    unittest.main()
