"""Unit tests for Stage 0 bug fixes and Stage 1 zero-LLM grouped Data Atlas & Thresholdout gating."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes.agent import Cancelled, Session
from ecogym.episodes.judge import PRE_LOCAL_STAGE, Limits, Run, calibration_pre_stage, report_of
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import submission_digest_of, template_structure_warnings
from ecogym.episodes.workspace import LOCAL_STAGE, SCORED_STAGE
from ecogym.evaluation.harness import Bench, Evaluation, StageData
from ecogym.evolution.atlas import (
    ATLAS_MAX_LINES,
    build_data_atlas,
    discovery_forbidden_terms,
    sanitize_discovery_text,
)
from ecogym.evolution.discovery import discover_methods, discovery_follow_up
from ecogym.evolution.evidence import render_local_residual_profile, triage, write_evidence
from ecogym.evolution.evolver import (
    MAX_SHARED_EVALS,
    EvolverSettings,
    EvolverTools,
    _discovery_bottleneck_hint,
    _warm_incumbent_evals,
    brief,
    run_evolver,
    smoke_cache_key,
    template_digest,
)
from ecogym.evolution.loop import Evolution, EvolveConfig
from ecogym.harness import Harness, store
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.solvers import Genome
from ecogym.task.spec import GateSpec, ProtocolSpec, Target, TaskSpec
from ecogym.task.suite import SuiteGates

from .helpers import synthetic_bench, synthetic_task


def _make_harness(root: Path, *, name: str = "h", predictor: str = "X = 1\nclass Predictor:\n    pass\n") -> Harness:
    (root / "template" / "ecotk").mkdir(parents=True, exist_ok=True)
    (root / "memory").mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "test harness"\n\n[agent]\nmodel = "deepseek-v4-flash"\n',
        encoding="utf-8",
    )
    (root / "instructions.md").write_text("Use walk_forward/1 multi-window validation.\n", encoding="utf-8")
    (root / "memory" / "lessons.md").write_text("- Keep features causal.\n", encoding="utf-8")
    (root / "template" / "predictor.py").write_text(predictor, encoding="utf-8")
    (root / "template" / "ecotk" / "backtest.py").write_text(
        "def windows(df, spec):\n    _ = spec.get('local_fit_end')\n    return []\n",
        encoding="utf-8",
    )
    return Harness.load(root)


def _mock_gateway() -> SimpleNamespace:
    return SimpleNamespace(has_deepseek=True, on_call=None, usage=dict, token_budget=100_000, deadline=0.0)


def _multi_group_fixture(*, perturb_hidden: bool = False) -> tuple[list[TaskSpec], dict[str, Bench]]:
    """Build 2 dataset groups x 2 episodes = 4 tasks with patchy setpoint, cumulative drift, and multi-target data."""

    days = 80
    n_rows = days * 24
    hours = np.arange(1_000_000, 1_000_000 + n_rows, dtype=np.int64)
    phase = 2.0 * np.pi * (hours % 24) / 24.0
    specs = {
        "temp": ColumnSpec("temp", "environment", "degC"),
        "humid": ColumnSpec("humid", "environment", "percent"),
        "outside_radiation": ColumnSpec("outside_radiation", "weather", "W/m2"),
        "outside_wind_speed": ColumnSpec("outside_wind_speed", "weather", "m/s"),
        "ventilation_setpoint": ColumnSpec("ventilation_setpoint", "action", "degC"),
        "cumulative_irrigation": ColumnSpec("cumulative_irrigation", "action", "L"),
        "spurious_driver": ColumnSpec("spurious_driver", "weather", "u"),
        "uq_only_driver": ColumnSpec("uq_only_driver", "weather", "u"),
    }

    tasks: list[TaskSpec] = []
    benches: dict[str, Bench] = {}
    for g_idx, (ds_id, ep_pair) in enumerate((
        ("climate_season2018", ("TeamAlpha", "TeamBeta")),
        ("climate_season2019", ("TeamGamma", "TeamDelta")),
    )):
        rng = np.random.default_rng(100 + g_idx)
        rad = np.maximum(0.0, 200.0 * np.sin(phase - np.pi / 2.0)) * (1.0 + 0.0005 * np.arange(n_rows))
        wind = 3.0 + 1.5 * rng.normal(size=n_rows)
        spurious = rng.normal(size=n_rows)
        uq_only = np.zeros(n_rows, dtype=float)
        # Active only after calibration_fit (zero variance on pre, strong signal on uq -> must NEVER be proposed!).
        uq_only[int(0.42 * n_rows) :] = rng.normal(size=n_rows - int(0.42 * n_rows))

        episodes = []
        for e_idx, ep_name in enumerate(ep_pair):
            erng = np.random.default_rng(200 + g_idx * 10 + e_idx)
            temp = 20.0 + 4.0 * np.sin(phase - 0.5) + 0.01 * rad + erng.normal(0.0, 0.4, n_rows)
            humid = 70.0 - 10.0 * np.sin(phase - 0.5) + erng.normal(0.0, 1.5, n_rows)
            vent = 22.0 + 0.5 * np.sin(phase) + erng.normal(0.0, 0.2, n_rows)
            # Make ventilation_setpoint patchy in group 2 (TeamDelta missing 85% of rows -> drops below 90%!)
            if g_idx == 1 and e_idx == 1:
                vent[: int(0.85 * n_rows)] = np.nan
            cum_irr = np.cumsum(np.maximum(0.0, 0.5 + 0.2 * np.sin(phase)))
            if perturb_hidden:
                # Corrupt rows in the second half (hidden/sealed stages) to prove atlas ignores them completely.
                hidden_start = int(0.60 * n_rows)
                temp[hidden_start:] += 999.0
                humid[hidden_start:] -= 999.0
                rad[hidden_start:] += 5000.0
                wind[hidden_start:] += 500.0
            episodes.append((
                ep_name,
                hours,
                {
                    "temp": temp,
                    "humid": humid,
                    "outside_radiation": rad.copy(),
                    "outside_wind_speed": wind.copy(),
                    "ventilation_setpoint": vent,
                    "cumulative_irrigation": cum_irr,
                    "spurious_driver": spurious.copy(),
                    "uq_only_driver": uq_only.copy(),
                },
            ))
        frame = Frame.build(ds_id, "1h", episodes, specs)
        for ep_name in ep_pair:
            tid = f"ecology.{ds_id}.indoor@1:{ep_name}"
            task = TaskSpec(
                id=tid,
                title=f"AGC 2019 Benchmark, team {ep_name}: indoor climate",
                dataset=ds_id,
                episodes=(ep_name,),
                targets=(Target("temp", 0.5), Target("humid", 0.5)),
                horizons=(1, 6, 24),
                history_steps=30,
                history_scope="partition",
                exogenous_roles=("weather", "action"),
                fill_age={"weather": 6, "action": 6},
                min_coverage=0.2,
                block_steps=24,
                season_steps=24,
                periods=(24,),
                baselines=("persistence", "seasonal"),
                tie_tolerance=1e-12,
                protocol=ProtocolSpec(min_fit_origins=10, min_fit_blocks=3, min_uq_rows=10, min_uq_blocks=2),
                gates=GateSpec(resamples=200),
            )
            tasks.append(task)
            benches[tid] = Bench(task, frame, optimization=list(frame.episode_ids))
    return tasks, benches


class Stage0AndStage1Tests(unittest.TestCase):
    def test_stage0_discovery_sanitizes_task_title_and_follow_up_recovers_swallowed_calls(self) -> None:
        cur_year = time.gmtime().tm_year
        task = SimpleNamespace(
            id="ecology.site2018.climate@1:TeamAiCU",
            title=f"AGC {cur_year} competition, team TeamAiCU: hourly indoor climate",
            dataset="agc_season_2018",
            episodes=("TeamAiCU",),
            targets=(SimpleNamespace(name="air_temp"), SimpleNamespace(name="rel_humid")),
            horizons=(1, 6, 24),
            season_steps=24,
            history_steps=48,
            history_scope="partition",
            exogenous_roles=("weather", "action"),
        )
        bench = SimpleNamespace(frame=SimpleNamespace(step="1h"))
        captured: dict[str, object] = {}

        def fake_run_agent(**kwargs):
            captured["agent"] = kwargs["agent"]
            captured["follow_up"] = kwargs["follow_up"]
            captured["profile"] = (kwargs["root"] / "work" / "TASK_PROFILE.md").read_text(encoding="utf-8")
            return Session("finished", 0, False, 5.0, 200, 150, 1, 1, 0, 0, "", {}, {})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            traj = root / "traj"
            traj.mkdir()
            discover_methods(
                root=root / "disc",
                trajectory=traj,
                runtime=None,  # type: ignore[arg-type]
                settings=EvolverSettings(minutes=10.0, tokens=100_000),
                tasks=[task],
                benches={task.id: bench},  # type: ignore[arg-type]
                limits=Limits(),
                started=clock.now(),
                cancel=None,
                observe_search=lambda *_: None,
                make_gateway_fn=lambda *_, **__: _mock_gateway(),
                run_agent_fn=fake_run_agent,
                bottleneck_hint="TeamAiCU AGC site2018 direct multi-horizon residual lag-1 autocorrelation.",
            )

        profile = str(captured["profile"])
        # Zero task.title, dataset, episode, acronym, or task.id leaks!
        for leaked in ("TeamAiCU", "AGC", "site2018", "agc_season_2018", task.id, "competition"):
            self.assertNotIn(leaked.lower(), profile.lower(), msg=f"Leaked {leaked!r} in TASK_PROFILE.md")
        # Generic protocol & host's publication year window remain intact!
        self.assertIn(f"{cur_year - 2}–{cur_year}", profile)
        self.assertIn("direct multi-horizon", profile)
        self.assertIn('"domain": "ecology"', profile)
        self.assertIn('"task_count": 1', profile)
        self.assertEqual(captured["agent"].parallel_tool_calls, 1)  # type: ignore[union-attr]

        # Test discovery_follow_up recovery logic for swallowed tool calls & single-lane completion.
        records: list[dict] = []
        lock = threading.Lock()
        ask = discovery_follow_up(deadline=clock.now() + 180.0, minutes=3.0, records=records, lock=lock)
        prompt_empty = ask(1, "")
        self.assertIsNotNone(prompt_empty)
        assert prompt_empty is not None
        self.assertIn("每次只发起 1 个工具调用", prompt_empty)
        self.assertIn("TASK_PROFILE.md", prompt_empty)
        # At most 1 follow-up continuation.
        self.assertIsNone(ask(2, ""))
        # With 1 lane recorded and >35% time left, asks for the missing complementary lane and names recorded method.
        records.append({"lane": "competitive", "method": "PatchTST", "family": "transformer", "source": "https://example.test/a"})
        prompt_one = ask(1, "")
        self.assertIsNotNone(prompt_one)
        assert prompt_one is not None
        self.assertIn("practical", prompt_one)
        self.assertIn("TASK_PROFILE.md", prompt_one)
        self.assertIn("PatchTST", prompt_one)
        # Once both lanes are present, stops immediately.
        records.append({"lane": "practical", "method": "RidgeARX", "family": "linear", "source": "https://example.test/b"})
        self.assertIsNone(ask(1, ""))
        # When remaining budget is too low, returns None.
        ask_low = discovery_follow_up(deadline=clock.now() + 5.0, minutes=3.0, records=[], lock=lock)
        self.assertIsNone(ask_low(1, ""))

        # Adversarial task where dataset/episode collide with JSON keys/numbers ('step', '24'):
        # TASK_PROFILE.md JSON must remain 100% valid & properly indented!
        adv_task = SimpleNamespace(
            id="ecology.site99.t@1:24",
            title="Demo 2024",
            dataset="step",
            episodes=("24",),
            targets=(SimpleNamespace(name="temp"),),
            horizons=(1, 24),
            season_steps=24,
            history_steps=48,
            history_scope="partition",
            exogenous_roles=("weather",),
        )
        adv_captured: dict[str, str] = {}

        def fake_adv_agent(**kwargs):
            adv_captured["profile"] = (kwargs["root"] / "work" / "TASK_PROFILE.md").read_text(encoding="utf-8")
            return Session("finished", 0, False, 1.0, 50, 40, 1, 1, 0, 0, "", {}, {})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            traj = root / "traj"
            traj.mkdir()
            discover_methods(
                root=root / "disc",
                trajectory=traj,
                runtime=None,  # type: ignore[arg-type]
                settings=EvolverSettings(minutes=10.0, tokens=100_000),
                tasks=[adv_task],
                benches={adv_task.id: bench},  # type: ignore[arg-type]
                limits=Limits(),
                started=clock.now(),
                cancel=None,
                observe_search=lambda *_: None,
                make_gateway_fn=lambda *_, **__: _mock_gateway(),
                run_agent_fn=fake_adv_agent,
            )
        adv_md = adv_captured["profile"]
        json_block = adv_md.split("\n\n", 2)[1]
        parsed_prof = json.loads(json_block)
        self.assertEqual(parsed_prof[0]["horizons_in_steps"], [1, 24])
        self.assertEqual(parsed_prof[0]["season_steps"], 24)
        self.assertEqual(parsed_prof[0]["step"], "1h")
        self.assertIn('\n  {\n    "domain":', json_block)

    def test_stage0_o_t2_false_positive_fixed_while_real_o_t2_still_caught(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1) Tail-bounded last_only=True with internal slice(n - w, n) -> ZERO O(T²) false positive!
            tpl_ok = root / "ok_last_only"
            tpl_ok.mkdir()
            (tpl_ok / "model_residual.py").write_text(
                "class Model:\n"
                "    def _build(self, hist, last_only=False):\n"
                "        n = len(hist)\n"
                "        if last_only:\n"
                "            w = min(n, 168)\n"
                "            sl = slice(n - w, n)\n"
                "            hist = hist[sl]\n"
                "        return hist.to_numpy()\n"
                "    def _one(self, hist):\n"
                "        feats = self._build(hist, last_only=True)\n"
                "        return feats[-1:]\n",
                encoding="utf-8",
            )
            self.assertFalse(any("O(T²)" in w for w in template_structure_warnings(tpl_ok)))

            # 2) Direct .tail(...) slicing inside _one -> ZERO O(T²) false positive!
            tpl_tail = root / "ok_tail"
            tpl_tail.mkdir()
            (tpl_tail / "predictor.py").write_text(
                "class Model:\n"
                "    def _build(self, hist):\n"
                "        return hist.to_numpy()\n"
                "    def _one(self, hist):\n"
                "        return self._build(hist.tail(200))[-1:]\n",
                encoding="utf-8",
            )
            self.assertFalse(any("O(T²)" in w for w in template_structure_warnings(tpl_tail)))

            # 3) Fake last_only=True where _build never slices -> STILL caught!
            tpl_fake = root / "fake_last_only"
            tpl_fake.mkdir()
            (tpl_fake / "predictor.py").write_text(
                "class Model:\n"
                "    def _build(self, hist, last_only=False):\n"
                "        return hist.to_numpy()\n"
                "    def _one(self, hist):\n"
                "        return self._build(hist, last_only=True)[-1:]\n",
                encoding="utf-8",
            )
            self.assertTrue(any("O(T²)" in w for w in template_structure_warnings(tpl_fake)))

            # 4) Explicitly last_only=False -> STILL caught!
            tpl_false = root / "false_kw"
            tpl_false.mkdir()
            (tpl_false / "predictor.py").write_text(
                "class Model:\n"
                "    def _build(self, hist, last_only=False):\n"
                "        if last_only:\n"
                "            hist = hist[slice(len(hist) - 10, len(hist))]\n"
                "        return hist.to_numpy()\n"
                "    def _one(self, hist):\n"
                "        return self._build(hist, last_only=False)[-1:]\n",
                encoding="utf-8",
            )
            self.assertTrue(any("O(T²)" in w for w in template_structure_warnings(tpl_false)))

            # 5) Single-row hist['y'].iloc[-1] lookup + full _build(hist) -> STILL caught!
            tpl_iloc1 = root / "iloc_minus1"
            tpl_iloc1.mkdir()
            (tpl_iloc1 / "predictor.py").write_text(
                "class Model:\n"
                "    def _build(self, hist):\n"
                "        return hist.to_numpy()\n"
                "    def _one(self, hist):\n"
                "        cur = hist['y'].iloc[-1]\n"
                "        return self._build(hist)[-1:] + cur\n",
                encoding="utf-8",
            )
            self.assertTrue(any("O(T²)" in w for w in template_structure_warnings(tpl_iloc1)))

            # 6) Fake last_only=True where _build only does forward lag slice a[1 + 1:] or slice(0, 10) -> STILL caught!
            tpl_add = root / "fake_add_slice"
            tpl_add.mkdir()
            (tpl_add / "predictor.py").write_text(
                "class Model:\n"
                "    def _build(self, hist, last_only=False):\n"
                "        a = hist.to_numpy()\n"
                "        _ = slice(0, 10)\n"
                "        return a[1 + 1:]\n"
                "    def _one(self, hist):\n"
                "        return self._build(hist, last_only=True)[-1:]\n",
                encoding="utf-8",
            )
            self.assertTrue(any("O(T²)" in w for w in template_structure_warnings(tpl_add)))

            # 7) Positional tail-mode arg self._build(hist, True) with real tail slice -> ZERO false positive!
            tpl_pos = root / "ok_pos_tail"
            tpl_pos.mkdir()
            (tpl_pos / "predictor.py").write_text(
                "class Model:\n"
                "    def _build(self, hist, last_only=False):\n"
                "        if last_only:\n"
                "            hist = hist.iloc[-168:]\n"
                "        return hist.to_numpy()\n"
                "    def _one(self, hist):\n"
                "        return self._build(hist, True)[-1:]\n",
                encoding="utf-8",
            )
            self.assertFalse(any("O(T²)" in w for w in template_structure_warnings(tpl_pos)))

    def test_stage0_fast_track_persists_horizons_and_triage_displays_incumbent_horizons(self) -> None:
        bench = synthetic_bench(task=synthetic_task(horizons=(1, 6, 24)))
        stg = bench.stage(SCORED_STAGE)
        pred = stg.observed + 0.75 * (stg.baseline - stg.observed)
        ev = Evaluation(Genome("g"), stg, pred, np.zeros(len(stg.cells), dtype=int))
        rep = report_of(bench, ev, Run(np.empty(0), "ok", [], 0.01, 0.05, ""))

        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"ECOGYM_HOME": str(Path(tmp) / "home")}):
            root = Path(tmp)
            inc = store(_make_harness(root / "inc", name="inc"))
            suite = SimpleNamespace(
                id="smoke",
                train=(bench.task.id,),
                holdout=(),
                digest="sd",
                gates=SuiteGates(min_delta=0.005, confidence=0.90, task_cap=0.03, test="t"),
                tasks=lambda kind: [bench.task] if kind == "train" else [],
            )
            cfg = EvolveConfig(suite="smoke", generations=2, repeats=1, concurrency=1, template_fast_track=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")
            evo.benches = {bench.task.id: bench}
            snapshot = SimpleNamespace(guidance={bench.task.id: ""})
            with (
                patch("ecogym.evolution.loop.discover_runtime", return_value=object()),
                patch("ecogym.evolution.loop.judge_steady", return_value=(rep, ev)),
            ):
                entries = evo._fast_track_templates(
                    "evo:ft", 2, [(inc, "incumbent", None)], snapshot, "plan1234", notify=False
                )
            self.assertEqual(len(entries), 1)
            entry = entries[0]
            self.assertIn("horizons", entry)
            self.assertEqual(set(entry["horizons"].keys()), {"1", "6", "24"})
            self.assertIn("cells", entry)
            self.assertEqual(len(entry["cells"]), 3)
            # Strictly zero signed bias leaked into fast-track entry!
            self.assertTrue(all("bias" not in c for c in entry["cells"]))

            # Triage displays incumbent per-horizon scores from fast-track entries (no more '–'!)
            # AND preserves slow-template runtime warnings when fast-track seconds >= 150s.
            slow_entry = {**entry, "seconds": 180.0}
            view_ft = {
                "incumbent": inc.digest,
                "config": {},
                "rounds": [{"generation": 2, "finished": True, "episodes": [slow_entry], "candidates": []}],
            }
            triage_md = triage(view_ft, {}, {inc.digest: "g1a"})
            self.assertIn("分时距隐藏期瓶颈", triage_md)
            self.assertIn("在任模板评测耗时告警", triage_md)
            for h in ("1", "6", "24"):
                row = next((ln for ln in triage_md.splitlines() if f"| `h={h}` |" in ln), "")
                self.assertTrue(row, msg=f"Missing h={h} row in:\n{triage_md}")
                inc_col = row.split("|")[2].strip()
                self.assertNotEqual(inc_col, "–")

            # Legacy fast-track entries without cells/horizons remain 100% backward compatible.
            legacy_entry = {k: v for k, v in entry.items() if k not in ("cells", "horizons")}
            legacy_view = {
                "incumbent": inc.digest,
                "config": {},
                "rounds": [{"generation": 2, "finished": True, "episodes": [legacy_entry], "candidates": []}],
            }
            self.assertIn("病灶分诊", triage(legacy_view, {}, {inc.digest: "g1a"}))

    def test_stage0_phase_mse_share_flags_dominant_mse_quadrant_not_low_variance_night(self) -> None:
        bench = synthetic_bench(task=synthetic_task(horizons=(1,)))
        stg = bench.stage(LOCAL_STAGE)
        hours_target = (stg.time + 1) % 24
        q_idx = (hours_target * 4) // 24
        # Engineer synthetic errors:
        # - Q1 (night): tiny baseline error (0.5) & modest model error (0.48) -> LOW skill (~0.04) but tiny MSE share!
        # - Q3 (afternoon): huge baseline error (10.0) & model error (7.0) -> HIGHER skill (0.30) but DOMINANT MSE!
        base_err = np.where(q_idx == 2, 10.0, np.where(q_idx == 0, 0.5, 2.0))
        mod_err = np.where(q_idx == 2, 7.0, np.where(q_idx == 0, 0.48, 1.4))
        obs = stg.observed.copy()
        fake_stg = StageData(
            LOCAL_STAGE, stg.origins, stg.cells, obs, obs + base_err[None, :], stg.blocks, stg.scales, stg.weights
        )
        ev = Evaluation(Genome("g"), fake_stg, obs + mod_err[None, :], np.zeros(len(stg.cells), dtype=int))

        lines = render_local_residual_profile({bench.task.id: ev}, {bench.task.id: 24})
        joined = "\n".join(lines)
        q1_line = next(ln for ln in lines if "Q1 夜间" in ln)
        q3_line = next(ln for ln in lines if "Q3 正午" in ln)
        # Q3 MUST be flagged as dominant MSE source; Q1 MUST NOT be misflagged as weakest bottleneck!
        self.assertIn("主误差来源", q3_line)
        self.assertNotIn("主误差来源", q1_line)
        self.assertIn("低方差时段", q1_line)
        # Causal transition table preserves compatibility and reports causal |Δy_t| MSE share.
        self.assertIn("剧烈跃迁段技能", joined)
        self.assertIn("跃迁段 MSE 占比", joined)

    def test_stage0_shared_evals_reuse_zero_extra_judge_and_eviction_cap(self) -> None:
        bench = synthetic_bench()
        loc_stg = bench.stage(LOCAL_STAGE)
        pre_built = calibration_pre_stage(bench)
        assert pre_built is not None
        _, pre_stg = pre_built
        loc_ev = Evaluation(Genome("g"), loc_stg, loc_stg.baseline.copy(), np.zeros(len(loc_stg.cells), dtype=int))
        pre_ev = Evaluation(Genome("g"), pre_stg, pre_stg.baseline.copy(), np.zeros(len(pre_stg.cells), dtype=int))
        loc_rep = report_of(bench, loc_ev, Run(np.empty(0), "ok", [], 0.01, 0.02, ""))
        pre_rep = report_of(bench, pre_ev, Run(np.empty(0), "ok", [], 0.01, 0.02, ""))

        def fake_judge(b, program_dir, stage_name, runtime, **kwargs):
            del b, program_dir, runtime, kwargs
            return (pre_rep, pre_ev) if stage_name == PRE_LOCAL_STAGE else (loc_rep, loc_ev)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="inc")
            ws = root / "sess"
            (ws / "work" / "candidates" / "a").mkdir(parents=True)
            shared_j: dict = {}
            # Pre-fill shared_evals to MAX_SHARED_EVALS to verify eviction cap!
            shared_e: dict = {("dummy", i): {} for i in range(MAX_SHARED_EVALS)}
            tools = EvolverTools(
                root=ws, incumbent=inc, names=("a",), tag="t", smoke=bench, runtime=object(),  # type: ignore[arg-type]
                limits=Limits(), forbidden=(), deadline=clock.now() + 600, usage=dict,
                event=lambda *_: None, generation=1, shared_judged=shared_j, shared_evals=shared_e,
            )
            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge) as mock_j:
                tools._judge_template(inc.root / "template", ws / "c_loc")
                tools._judge_template_pre(inc.root / "template", ws / "c_pre")
                self.assertEqual(mock_j.call_count, 2)
            self.assertEqual(len(shared_e), MAX_SHARED_EVALS)

            # Evolution._incumbent_fold_evals recovers BOTH folds from _template_eval_cache with empty StartCache!
            suite = SimpleNamespace(
                id="smoke", train=(bench.task.id,), holdout=(), digest="sd",
                gates=SuiteGates(min_delta=0.005, confidence=0.90, task_cap=0.03, test="t"),
                tasks=lambda kind: [bench.task] if kind == "train" else [],
            )
            cfg = EvolveConfig(suite="smoke", generations=2, repeats=1, concurrency=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")
            evo.benches = {bench.task.id: bench}
            evo._template_eval_cache.update(shared_e)
            got_loc, got_pre = evo._incumbent_fold_evals(inc)
            self.assertIn(bench.task.id, got_loc)
            self.assertIn(bench.task.id, got_pre)
            self.assertIs(got_loc[bench.task.id], loc_ev)
            self.assertIs(got_pre[bench.task.id], pre_ev)

            # Cold _warm_incumbent_evals on real Runtime warms once and pre-populates shared_judged & shared_evals!
            cold_j: dict = {}
            cold_e: dict = {}
            real_rt = Runtime(python=Path("/usr/bin/python3"), python_roots=(), node_root=None, dsh=None)
            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge) as mock_j2:
                w_loc, w_pre, warmed = _warm_incumbent_evals(
                    incumbent=inc, tasks=[bench.task], benches={bench.task.id: bench},
                    runtime=real_rt, limits=Limits(), workers=2, cancel=None,
                    shared_judged=cold_j, shared_evals=cold_e, local_evals=None, pre_evals=None,
                )
                self.assertTrue(warmed)
                self.assertEqual(mock_j2.call_count, 2)
                self.assertIn(bench.task.id, w_loc)
                self.assertIn(bench.task.id, w_pre)
                # Subsequent EvolverTools incumbent_smoke & incumbent_pre_smoke hit cache with ZERO judge calls!
                tools2 = EvolverTools(
                    root=root / "sess2", incumbent=inc, names=("a",), tag="t", smoke=bench, runtime=real_rt,
                    limits=Limits(), forbidden=(), deadline=clock.now() + 600, usage=dict,
                    event=lambda *_: None, generation=1, shared_judged=cold_j, shared_evals=cold_e,
                )
                self.assertEqual(tools2.incumbent_smoke()[bench.task.id]["status"], "ok")
                self.assertEqual(tools2.incumbent_pre_smoke()[bench.task.id]["status"], "ok")
                self.assertEqual(mock_j2.call_count, 2)

            # Also verify StartCache pre-seeding works for BOTH local & pre folds (including _template_smoke_cache
            # so incumbent_pre_smoke hits cache with ZERO duplicate judge_program calls!).
            prog_dig = submission_digest_of(inc.root / "template")
            assert prog_dig is not None
            evo._template_eval_cache.clear()
            evo._template_smoke_cache.clear()
            evo._start_cache.get_or_judge(bench, prog_dig, cfg.limits, lambda: (loc_rep, loc_ev))
            evo._start_cache.set_pre(bench, prog_dig, cfg.limits, pre_ev)
            s_loc, s_pre = evo._incumbent_fold_evals(inc)
            self.assertIs(s_loc[bench.task.id], loc_ev)
            self.assertIs(s_pre[bench.task.id], pre_ev)
            pre_key = smoke_cache_key(
                PRE_LOCAL_STAGE, template_digest(inc.root / "template"), (bench.digest,), cfg.limits
            )
            self.assertIn(pre_key, evo._template_eval_cache)
            self.assertIn(pre_key, evo._template_smoke_cache)
            tools3 = EvolverTools(
                root=root / "sess3", incumbent=inc, names=("a",), tag="t", smoke=bench, runtime=real_rt,
                limits=cfg.limits, forbidden=(), deadline=clock.now() + 600, usage=dict,
                event=lambda *_: None, generation=2,
                shared_judged=evo._template_smoke_cache, shared_evals=evo._template_eval_cache,
            )
            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge) as mock_j3:
                self.assertEqual(tools3.incumbent_smoke()[bench.task.id]["status"], "ok")
                self.assertEqual(tools3.incumbent_pre_smoke()[bench.task.id]["status"], "ok")
                self.assertEqual(mock_j3.call_count, 0)

            # Pre-set cancel event stops _warm_incumbent_evals immediately without invoking judge_program!
            ev_cancel = threading.Event()
            ev_cancel.set()
            with (
                patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge) as mock_jc,
                self.assertRaises(Cancelled),
            ):
                _warm_incumbent_evals(
                    incumbent=inc, tasks=[bench.task], benches={bench.task.id: bench},
                    runtime=real_rt, limits=Limits(), workers=2, cancel=ev_cancel,
                    shared_judged={}, shared_evals={}, local_evals=None, pre_evals=None,
                )
            self.assertEqual(mock_jc.call_count, 0)

    def test_stage1_data_atlas_grouped_stats_audit_thresholdout_and_zero_leakage(self) -> None:
        tasks, benches = _multi_group_fixture(perturb_hidden=False)
        tasks_p, benches_p = _multi_group_fixture(perturb_hidden=True)

        # Build synthetic pre_evals and local_evals with planted signals:
        # 1) Genuine dual-fold signal: outside_wind_speed(t) positively correlates with resid (y - y_hat) on temp@6
        #    in BOTH pre and uq across BOTH groups!
        # 2) Spurious pre-only signal: spurious_driver(t) correlates + on pre, - on uq -> MUST be rejected!
        # 3) UQ-only signal: uq_only_driver(t) has 0 corr on pre, huge corr on uq -> MUST NEVER be proposed!
        # 4) Cross-target residual coupling: temp and humid share a common residual shock on both folds!
        pre_evals: dict[str, Evaluation] = {}
        uq_evals: dict[str, Evaluation] = {}
        for tid_idx, (tid, bench) in enumerate(benches.items()):
            rng = np.random.default_rng(1000 + tid_idx)
            for stage_name, out_map in ((PRE_LOCAL_STAGE, pre_evals), (LOCAL_STAGE, uq_evals)):
                if stage_name == PRE_LOCAL_STAGE:
                    built = calibration_pre_stage(bench)
                    assert built is not None
                    stg = built[1]
                else:
                    stg = bench.stage(LOCAL_STAGE)
                origins = stg.origins
                wind = origins.past("outside_wind_speed", 0)
                spur = origins.past("spurious_driver", 0)
                uq_d = origins.past("uq_only_driver", 0)
                shared_shock = rng.normal(0.0, 1.0, stg.size)
                # Make Q3 afternoon carry high error energy
                pred = stg.observed.copy()
                for c_idx, cell in enumerate(stg.cells):
                    q_mask = (((stg.time + cell.horizon) % 24) * 4) // 24 == 2
                    noise = rng.normal(0.0, 0.3, stg.size) + np.where(q_mask, rng.normal(0.0, 1.2, stg.size), 0.0)
                    # Add AR(1) persistence in residuals for h > 1
                    if cell.horizon > 1:
                        ar = np.zeros(stg.size)
                        for k in range(1, stg.size):
                            ar[k] = 0.80 * ar[k - 1] + rng.normal(0.0, 0.4)
                        noise = noise + ar
                    # Desired resid = obs - pred => pred = obs - resid
                    resid = noise + 1.2 * shared_shock
                    if cell.key == "temp@6":
                        resid = resid + 1.5 * wind
                        extra = 1.8 * spur if stage_name == PRE_LOCAL_STAGE else (-1.8 * spur + 4.0 * uq_d)
                        resid = resid + extra
                    pred[c_idx] = stg.observed[c_idx] - resid
                out_map[tid] = Evaluation(Genome("g"), stg, pred, np.zeros(len(stg.cells), dtype=int))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc_tpl = root / "inc_tpl"
            inc_tpl.mkdir()
            (inc_tpl / "model_residual.py").write_text(
                "class ModelResidual:\n"
                "    MAX_EXOG = 3\n"
                "    EXOG_HINTS = ('radiation', 'wind', 'vent', 'irrigation')\n"
                "    def _pick_exog(self, hist):\n"
                "        picked = []\n"
                "        for name in hist.columns:\n"
                "            if name in self.targets:\n"
                "                continue\n"
                "            if len(hist[name]) == 0 or hist[name].notna().mean() < 0.9:\n"
                "                continue\n"
                "            picked.append(name)\n"
                "        return picked[:self.MAX_EXOG]\n",
                encoding="utf-8",
            )

            atlas = build_data_atlas(
                tasks, benches, incumbent_template=inc_tpl, pre_evals=pre_evals, local_evals=uq_evals
            )
            # 1) Line count strictly <= ATLAS_MAX_LINES (90)
            self.assertLessEqual(len(atlas.markdown.splitlines()), ATLAS_MAX_LINES)
            # 2) Effective independent sample size N_eff ≈ 2 reported
            self.assertIn("N_eff ≈ 2", atlas.markdown)
            # 3) Incumbent A_data audit catches cumulative_irrigation leaking in AND patchy ventilation_setpoint!
            joined_audit = "\n".join(atlas.audit_findings)
            self.assertIn("cumulative_irrigation", joined_audit)
            self.assertIn("ventilation_setpoint", joined_audit)
            self.assertIn("跨目标特征盲区", joined_audit)
            # 4) Thresholdout gating: confirms wind on temp@6, rejects spurious_driver, NEVER discovers uq_only_driver!
            confirmed_pairs = {(s["cell"], s["base_col"]) for s in atlas.confirmed_signals}
            self.assertIn(("temp@6", "outside_wind_speed"), confirmed_pairs)
            self.assertNotIn(("temp@6", "spurious_driver"), confirmed_pairs)
            self.assertNotIn(("temp@6", "uq_only_driver"), confirmed_pairs)
            self.assertNotIn("uq_only_driver", atlas.markdown)
            # Strictly 1-bit uq confirmation: NO uq correlation floats in confirmed_signals!
            for sig in atlas.confirmed_signals:
                self.assertIs(sig["uq_confirmed"], True)
                self.assertFalse(any("uq" in k and k != "uq_confirmed" for k in sig))
            # 5) Residual structure detects Q3 dominant MSE, high ACF(1), and cross-target coupling!
            self.assertIn("Q3午后★", atlas.markdown)
            self.assertIn("跨目标同刻残差耦合", atlas.markdown)
            # 6) Discovery bullets are non-empty, empirically grounded, and 100% free of forbidden task identifiers!
            self.assertTrue(atlas.discovery_bullets)
            hint = _discovery_bottleneck_hint(1, {"rounds": []}, tasks, atlas_bullets=atlas.discovery_bullets)
            self.assertTrue(hint)
            for term in discovery_forbidden_terms(tasks):
                self.assertNotIn(term.lower(), hint.lower(), msg=f"Forbidden term {term!r} leaked in hint")
            # 7) Physical zero hidden-stage access: corrupting hidden/sealed rows changes 0 bytes of visible atlas!
            atlas_p = build_data_atlas(tasks_p, benches_p, incumbent_template=inc_tpl)
            atlas_clean = build_data_atlas(tasks, benches, incumbent_template=inc_tpl)
            self.assertEqual(atlas_p.markdown, atlas_clean.markdown)
            # 8) Missing pre_evals NEVER falls back to mining features on calibration_uq alone!
            atlas_no_pre = build_data_atlas(
                tasks, benches, incumbent_template=inc_tpl, pre_evals=None, local_evals=uq_evals
            )
            self.assertEqual(atlas_no_pre.confirmed_signals, ())
            self.assertIn("严禁单用 `calibration_uq`", atlas_no_pre.markdown)
            # 9) Non-visible stage evaluations passed into pre_evals/local_evals are strictly ignored!
            tid0 = tasks[0].id
            hid_stg = benches[tid0].stage(SCORED_STAGE)
            hid_ev = Evaluation(Genome("g"), hid_stg, hid_stg.baseline.copy(), np.zeros(len(hid_stg.cells), dtype=int))
            val_stg = StageData(
                "validation", hid_stg.origins, hid_stg.cells, hid_stg.observed, hid_stg.baseline,
                hid_stg.blocks, hid_stg.scales, hid_stg.weights,
            )
            val_ev = Evaluation(Genome("g"), val_stg, hid_stg.baseline.copy(), np.zeros(len(hid_stg.cells), dtype=int))
            atlas_bad = build_data_atlas(
                tasks, benches, pre_evals={tid0: hid_ev}, local_evals={tid0: val_ev}
            )
            self.assertEqual(atlas_bad.residual_stats, {"pre": {}, "uq": {}})
            self.assertEqual(atlas_bad.confirmed_signals, ())

            # 10) write_evidence writes evidence/data_atlas.md and brief() references it when has_data_atlas=True.
            ledger_path = root / "ev_ledger.sqlite3"
            with Ledger(ledger_path) as ledger:
                view = {"run_id": "evo:a", "incumbent": "h0", "seed": {"digest": "h0", "name": "seed"},
                        "suite": {"id": "s", "train": [tid0]}, "config": {}, "rounds": [], "adoptions": []}
                meta = write_evidence(
                    root / "ev_out", ledger=ledger, view=view, tasks=[tid0], names={"h0": "seed"},
                    data_atlas_md=atlas.markdown,
                )
            self.assertTrue(meta["data_atlas"])
            self.assertEqual((root / "ev_out" / "data_atlas.md").read_text(encoding="utf-8"), atlas.markdown)
            suite_stub = SimpleNamespace(gates=SuiteGates(min_delta=0.005, confidence=0.90, task_cap=0.03, test="t"))
            inc_h = _make_harness(root / "inc_b", name="inc_b")
            b_text = brief(
                generation=1, suite=suite_stub, tasks=[tasks[0]], benches={tid0: benches[tid0]},  # type: ignore[arg-type]
                names=("a",), repeats=1, episode_minutes=5.0, episode_tokens=100_000, model=None,
                incumbent=inc_h, limits=Limits(), forbidden=(), minutes=10.0, tokens=100_000,
                deadline=clock.now() + 600, has_data_atlas=True,
            )
            self.assertIn("data_atlas.md", b_text)

    def test_sanitize_discovery_text_and_empty_atlas_edge_cases(self) -> None:
        # Empty / mocked None benches degrade gracefully to empty DataAtlas.
        empty = build_data_atlas([SimpleNamespace(id="t1")], {"t1": None})
        self.assertEqual(empty.markdown, "")
        self.assertEqual(empty.discovery_bullets, ())
        self.assertEqual(empty.confirmed_signals, ())
        # Standard scientific acronyms (MSE, ACF, GBDT, ARX, VPD) survive sanitization while task acronyms are stripped,
        # and hyphenated/underscored identifiers do not corrupt unrelated superstrings.
        t = SimpleNamespace(
            id="ecology.agc2019.indoor@1:DeepGreens",
            title="AGC 2019 indoor benchmark by DeepGreens",
            dataset="agc_indoor_2019",
            episodes=("DeepGreens", "ep-1", "site_a"),
        )
        raw = (
            "AGC 2019 DeepGreens agc2019 ep-1 site_a: "
            "keep deep-10 composite_a MSE ACF GBDT ARX VPD direct multi-horizon"
        )
        cleaned = sanitize_discovery_text(raw, [t])
        self.assertEqual(cleaned, ": keep deep-10 composite_a MSE ACF GBDT ARX VPD direct multi-horizon")

    def test_stage1_regression_guarded_audit_multigroup_uq_gate_and_quantized_daily_edge_cases(self) -> None:
        # 1) Guarded template (_pick_exog filtering cumulative_* + nested self.targets loop) triggers ZERO false alarms!
        tasks, benches = _multi_group_fixture(perturb_hidden=False)
        with tempfile.TemporaryDirectory() as tmp:
            tpl = Path(tmp) / "fixed_tpl"
            tpl.mkdir()
            (tpl / "model_residual.py").write_text(
                "class ModelResidual:\n"
                "    MAX_EXOG = 3\n"
                "    EXOG_HINTS = ('radiation', 'wind', 'vent', 'irrigation')\n"
                "    def _pick_exog(self, hist):\n"
                "        picked = []\n"
                "        for name in hist.columns:\n"
                "            if name in self.targets or name.startswith(('cumulative_', 'cum_')):\n"
                "                continue\n"
                "            if hist[name].notna().mean() < 0.9:\n"
                "                continue\n"
                "            picked.append(name)\n"
                "        return picked[:self.MAX_EXOG]\n"
                "    def _build(self, hist):\n"
                "        for t in self.targets:\n"
                "            others = [o for o in self.targets if o != t]\n"
                "        return others\n",
                encoding="utf-8",
            )
            atlas_fixed = build_data_atlas(tasks, benches, incumbent_template=tpl)
            audit_joined = "\n".join(atlas_fixed.audit_findings)
            self.assertNotIn("cumulative_irrigation", audit_joined)
            self.assertNotIn("跨目标特征盲区", audit_joined)

        # 2) Multi-group pre signal MUST NOT pass 1-bit uq gate when 3 of 4 tasks (entire 2nd group) are missing on uq!
        pre_evals: dict[str, Evaluation] = {}
        uq_evals: dict[str, Evaluation] = {}
        for idx, (tid, b) in enumerate(benches.items()):
            rng = np.random.default_rng(10 + idx)
            built = calibration_pre_stage(b)
            assert built is not None
            pstg = built[1]
            ustg = b.stage(LOCAL_STAGE)
            p_pred = pstg.observed.copy()
            p_wind = pstg.origins.past("outside_wind_speed", 0)
            for c_i, cell in enumerate(pstg.cells):
                r = rng.normal(0, 0.2, pstg.size) + (2.0 * p_wind if cell.key == "temp@6" else 0.0)
                p_pred[c_i] = pstg.observed[c_i] - r
            pre_evals[tid] = Evaluation(Genome("g"), pstg, p_pred, np.zeros(len(pstg.cells), dtype=int))
            u_pred = ustg.observed.copy()
            u_wind = ustg.origins.past("outside_wind_speed", 0)
            for c_i, cell in enumerate(ustg.cells):
                if cell.key == "temp@6":
                    u_pred[c_i] = (
                        ustg.observed[c_i] - (2.0 * u_wind + rng.normal(0, 0.2, ustg.size))
                        if idx == 0
                        else np.nan
                    )
            uq_evals[tid] = Evaluation(Genome("g"), ustg, u_pred, np.zeros(len(ustg.cells), dtype=int))
        atlas_1grp = build_data_atlas(tasks, benches, pre_evals=pre_evals, local_evals=uq_evals)
        self.assertFalse(any(s["cell"] == "temp@6" for s in atlas_1grp.confirmed_signals))

        # 3) Daily quantized target (step='1d', season_steps=7, >75% zero diffs) & constant cumulative_ column:
        #    - constant cumulative_const NOT flagged as monotone cumulative
        #    - cycle-neutral phase labels (NOT diurnal Q1夜间/Q3午后)
        #    - causal jump split uses >0 vs ==0 (never emitting 100.0% MSE share with '–' steady skill)
        #    - empty residual stats renders fallback message rather than blank Section 3
        n_rows = 800
        days = np.arange(20000, 20000 + n_rows, dtype=np.int64)
        rng = np.random.default_rng(42)
        specs = {
            "y": ColumnSpec("y", "environment", "u"),
            "cumulative_const": ColumnSpec("cumulative_const", "weather", "mm"),
        }
        y = np.zeros(n_rows)
        y[::10] = rng.uniform(1.0, 5.0, size=n_rows // 10)
        frame = Frame.build("daily_site", "1d", [("ep1", days, {"y": y, "cumulative_const": np.zeros(n_rows)})], specs)
        dtask = TaskSpec(
            id="eco.daily.test@1:ep1", title="Daily Site", dataset="daily_site", episodes=("ep1",),
            targets=(Target("y", 1.0),), horizons=(1, 3), history_steps=14, history_scope="partition",
            exogenous_roles=("weather",), fill_age={"weather": 2}, min_coverage=0.2,
            block_steps=7, season_steps=7, periods=(7,), baselines=("persistence",),
            tie_tolerance=1e-12,
            protocol=ProtocolSpec(min_fit_origins=10, min_fit_blocks=3, min_uq_rows=10, min_uq_blocks=2),
            gates=GateSpec(resamples=100),
        )
        dbench = Bench(dtask, frame, optimization=["ep1"])
        dstg = dbench.stage(LOCAL_STAGE)
        dev = Evaluation(
            Genome("g"), dstg, dstg.observed + rng.normal(0, 0.5, dstg.observed.shape),
            np.zeros(len(dstg.cells), dtype=int),
        )
        prof_lines = render_local_residual_profile({dtask.id: dev}, {dtask.id: 7})
        prof_md = "\n".join(prof_lines)
        self.assertNotIn("Q1 夜间", prof_md)
        self.assertIn("Q1 周期第1象限", prof_md)
        for ln in prof_lines:
            if "| `h=" in ln:
                self.assertNotIn("100.0%", ln)
        datlas = build_data_atlas([dtask], {dtask.id: dbench}, local_evals={dtask.id: dev})
        self.assertNotIn("cumulative_const", datlas.markdown)
        self.assertNotIn("Q1夜间", datlas.markdown)
        # Empty stage evaluation produces explicit Section 3 fallback (never blank section).
        empty_stg = StageData(
            LOCAL_STAGE, dstg.origins, dstg.cells, np.empty((len(dstg.cells), 0)),
            np.empty((len(dstg.cells), 0)), dstg.blocks[:0], dstg.scales, dstg.weights,
        )
        empty_ev = Evaluation(
            Genome("g"), empty_stg, np.empty((len(dstg.cells), 0)), np.zeros(len(dstg.cells), dtype=int)
        )
        datlas_empty = build_data_atlas([dtask], {dtask.id: dbench}, local_evals={dtask.id: empty_ev})
        self.assertIn("尚无可用的在任模板双折残差统计", datlas_empty.markdown)

    def test_stage1_run_evolver_end_to_end_wires_data_atlas_and_sanitized_discovery_on_gen1(self) -> None:
        tasks, benches = _multi_group_fixture(perturb_hidden=False)
        pre_evals: dict[str, Evaluation] = {}
        uq_evals: dict[str, Evaluation] = {}
        for tid_idx, (tid, bench) in enumerate(benches.items()):
            rng = np.random.default_rng(2000 + tid_idx)
            built = calibration_pre_stage(bench)
            assert built is not None
            for stg, out_map in ((built[1], pre_evals), (bench.stage(LOCAL_STAGE), uq_evals)):
                wind = stg.origins.past("outside_wind_speed", 0)
                pred = stg.observed.copy()
                for c_idx, cell in enumerate(stg.cells):
                    resid = rng.normal(0.0, 0.3, stg.size)
                    if cell.key == "temp@6":
                        resid = resid + 1.5 * wind
                    pred[c_idx] = stg.observed[c_idx] - resid
                out_map[tid] = Evaluation(Genome("g"), stg, pred, np.zeros(len(stg.cells), dtype=int))

        captured: dict[str, str] = {}

        def fake_discover(**kwargs):
            captured["bottleneck_hint"] = str(kwargs.get("bottleneck_hint") or "")
            s = Session("finished", 0, False, 1.0, 100, 80, 1, 1, 0, 0, "", {}, {})
            return {"status": "no_matched_sources", "records": [], "search_leads": [], "session": s.to_dict()}, s

        def fake_builder(**kwargs):
            work = kwargs["root"] / "work"
            captured["evolve_md"] = (work / "EVOLVE.md").read_text(encoding="utf-8")
            captured["atlas_md"] = (work / "evidence" / "data_atlas.md").read_text(encoding="utf-8")
            return Session("finished", 0, False, 2.0, 200, 150, 1, 1, 0, 0, "done", {}, {})

        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"ECOGYM_HOME": str(Path(tmp) / "home")}):
            root = Path(tmp)
            inc = store(_make_harness(root / "inc", name="inc"))
            ledger_path = root / "ledger.sqlite3"
            suite = SimpleNamespace(
                id="smoke",
                train=tuple(t.id for t in tasks),
                holdout=(),
                digest="sd",
                gates=SuiteGates(min_delta=0.005, confidence=0.90, task_cap=0.03, test="signed_rank"),
            )
            view = {
                "run_id": "evo:e2e1",
                "incumbent": inc.digest,
                "seed": {"digest": inc.digest, "name": "inc"},
                "suite": {"id": "smoke", "train": [t.id for t in tasks]},
                "config": {"method_research": "autonomous"},
                "rounds": [],
                "adoptions": [],
            }
            with (
                patch("ecogym.evolution.evolver.discover_runtime", return_value=object()),
                patch("ecogym.evolution.evolver.make_gateway", return_value=_mock_gateway()),
                patch("ecogym.evolution.evolver._discover_methods", side_effect=fake_discover),
                patch("ecogym.evolution.evolver.run_agent", side_effect=fake_builder),
            ):
                run_evolver(
                    run_id="evo:e2e1",
                    generation=1,
                    incumbent=inc,
                    suite=suite,  # type: ignore[arg-type]
                    tasks=tasks,
                    benches=benches,
                    view=view,
                    ledger_path=ledger_path,
                    settings=EvolverSettings(minutes=10.0, tokens=100_000, candidates=2),
                    repeats=1,
                    episode_minutes=5.0,
                    episode_tokens=10_000,
                    model=None,
                    limits=Limits(),
                    method_research="autonomous",
                    local_evals=uq_evals,
                    pre_evals=pre_evals,
                )

        self.assertIn("data_atlas.md", captured["evolve_md"])
        self.assertIn("N_eff ≈ 2", captured["atlas_md"])
        self.assertIn("outside_wind_speed", captured["atlas_md"])
        self.assertLessEqual(len(captured["atlas_md"].splitlines()), ATLAS_MAX_LINES)
        self.assertTrue(captured["bottleneck_hint"])
        for term in discovery_forbidden_terms(tasks):
            self.assertNotIn(term.lower(), captured["bottleneck_hint"].lower())

    def test_independent_seed_default_isolates_prior_runs(self) -> None:
        from ecogym.evolution.loop import EvolveConfig

        cfg = EvolveConfig(suite="smoke")
        self.assertEqual(cfg.harness, "seed")
        self.assertFalse(cfg.use_prior_runs)
        omitted = EvolveConfig.from_dict({"suite": "smoke", "harness": "latest"})
        self.assertFalse(omitted.use_prior_runs)
        opted_in = EvolveConfig.from_dict({"suite": "smoke", "use_prior_runs": True})
        self.assertTrue(opted_in.use_prior_runs)
        explicit = EvolveConfig.from_dict(cfg.to_dict())
        self.assertEqual(explicit.harness, "seed")
        self.assertFalse(explicit.use_prior_runs)

        tasks, benches = _multi_group_fixture(perturb_hidden=False)
        pre_evals: dict[str, Evaluation] = {}
        uq_evals: dict[str, Evaluation] = {}
        for tid, bench in benches.items():
            built = calibration_pre_stage(bench)
            assert built is not None
            for stg, out_map in ((built[1], pre_evals), (bench.stage(LOCAL_STAGE), uq_evals)):
                out_map[tid] = Evaluation(Genome("g"), stg, stg.observed - 0.05, np.zeros(len(stg.cells), dtype=int))

        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"ECOGYM_HOME": str(Path(tmp) / "home")}):
            root = Path(tmp)
            inc = store(_make_harness(root / "seed_h", name="seed"))
            prior_h = store(_make_harness(root / "prior_h", name="prior"))
            ledger_path = root / "ledger.sqlite3"
            with Ledger(ledger_path) as ledger:
                ledger.append("evo:prev", "evolve_started", {
                    "suite": {"id": "smoke", "train": [t.id for t in tasks]},
                    "config": {"method_research": "internal", "model": None, "minutes": 5.0, "tokens": 10_000},
                    "seed": {"digest": inc.digest, "name": "seed", "behavior": "b_seed"},
                })
                ledger.append("evo:prev", "round_started", {"generation": 1, "incumbent": inc.digest})
                ledger.append("evo:prev", "candidate_proposed", {
                    "generation": 1, "name": "a", "digest": prior_h.digest, "behavior": "b_prior_a",
                    "summary": "prior run winning template", "parent": inc.digest,
                })
                ledger.append("evo:prev", "candidate_compared", {
                    "generation": 1, "name": "a", "digest": prior_h.digest,
                    "decision": {"adopted": True, "delta": 0.05, "interval": [0.02, 0.08],
                                 "reason": "adopted", "tasks": []},
                })
                ledger.append("evo:prev", "harness_adopted", {
                    "generation": 1, "name": "a", "digest": prior_h.digest, "delta": 0.05,
                })
                ledger.append("evo:prev", "evolver_note", {
                    "generation": 1, "kind": "lesson", "text": "SECRET_PRIOR_LESSON",
                })
                ledger.append("evo:prev", "round_finished", {
                    "generation": 1, "outcome": "adopted", "incumbent": prior_h.digest,
                })

            suite = SimpleNamespace(
                id="smoke",
                train=tuple(t.id for t in tasks),
                holdout=(),
                digest="sd",
                gates=SuiteGates(min_delta=0.005, confidence=0.90, task_cap=0.03, test="signed_rank"),
            )
            view = {
                "run_id": "evo:fresh",
                "incumbent": inc.digest,
                "seed": {"digest": inc.digest, "name": "seed", "behavior": "b_seed"},
                "suite": {"id": "smoke", "train": [t.id for t in tasks]},
                "config": {"method_research": "internal", "model": None, "minutes": 5.0, "tokens": 10_000,
                           "use_prior_runs": False},
                "rounds": [],
                "adoptions": [],
            }

            from ecogym.evolution.evolver import EvolverTools as RealEvolverTools

            def run_once(use_prior: bool) -> dict[str, object]:
                obs: dict[str, object] = {}

                def spy_tools(*args, **kwargs):
                    obs["known"] = dict(kwargs.get("known") or {})
                    return RealEvolverTools(*args, **kwargs)

                def fake_builder(*, root: Path, **_kw) -> Session:
                    work = root / "work"
                    obs["has_prior_md"] = (work / "evidence" / "prior_runs.md").exists()
                    obs["prior_md"] = (
                        (work / "evidence" / "prior_runs.md").read_text(encoding="utf-8")
                        if obs["has_prior_md"] else ""
                    )
                    obs["archive_entries"] = (
                        sorted(p.name for p in (work / "archive").iterdir())
                        if (work / "archive").exists() else []
                    )
                    return Session("finished", 0, False, 1.0, 100, 100, 1, 1, 0, 0, "", {}, {})

                with (
                    patch("ecogym.evolution.evolver.discover_runtime", return_value=object()),
                    patch("ecogym.evolution.evolver.make_gateway", return_value=_mock_gateway()),
                    patch("ecogym.evolution.evolver.EvolverTools", side_effect=spy_tools),
                    patch("ecogym.evolution.evolver.run_agent", side_effect=fake_builder),
                ):
                    run_evolver(
                        run_id="evo:fresh",
                        generation=1,
                        incumbent=inc,
                        suite=suite,  # type: ignore[arg-type]
                        tasks=tasks,
                        benches=benches,
                        view=view,
                        ledger_path=ledger_path,
                        settings=EvolverSettings(minutes=10.0, tokens=100_000, candidates=1),
                        repeats=1,
                        episode_minutes=5.0,
                        episode_tokens=10_000,
                        model=None,
                        limits=Limits(),
                        method_research="internal",
                        allow_discovery=False,
                        local_evals=uq_evals,
                        pre_evals=pre_evals,
                        use_prior_runs=use_prior,
                    )
                return obs

            isolated = run_once(False)
            self.assertFalse(isolated["has_prior_md"])
            self.assertEqual(isolated["archive_entries"], [])
            self.assertNotIn("b_prior_a", isolated["known"])

            coupled = run_once(True)
            self.assertTrue(coupled["has_prior_md"])
            self.assertIn("SECRET_PRIOR_LESSON", coupled["prior_md"])
            self.assertTrue(any("prev" in name for name in coupled["archive_entries"]))
            self.assertIn("b_prior_a", coupled["known"])


if __name__ == "__main__":
    unittest.main()
