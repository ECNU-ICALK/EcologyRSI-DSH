"""Unit tests for the evolutionary plateau & stagnation optimizations (P0-P2)."""

from __future__ import annotations

import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ecogym.episodes.agent import Session
from ecogym.episodes.judge import Limits
from ecogym.episodes.tools import (
    WALK_FORWARD_SELECTION,
    submission_digest_of,
    template_structure_warnings,
)
from ecogym.episodes.workspace import LOCAL_STAGE, SCORED_STAGE
from ecogym.evaluation.harness import Evaluation, StageData
from ecogym.evaluation.suite import TaskPair, adjusted_confidence, compare_suite
from ecogym.evolution.discovery import discover_methods
from ecogym.evolution.evidence import render_local_residual_profile, write_evidence
from ecogym.evolution.evolver import (
    MAX_SHARED_JUDGED,
    EvolverSettings,
    EvolverTools,
    _combined_by_label,
    _discovery_bottleneck_hint,
    _forecast_digest,
    _seed_stepping_stone_slot,
    archive_readme,
    classify_mechanisms,
    dead_ends,
    forbidden_terms,
    render_crossover_brief,
    saturated_mechanisms,
    smoke_cache_key,
    template_digest,
    template_warnings,
)
from ecogym.evolution.lifecycle import run_models
from ecogym.evolution.loop import Evolution, EvolveConfig, _all_scored_on_fixed_start
from ecogym.evolution.pareto import crossover_pairs, extract_points, select_stepping_stone_parent
from ecogym.harness import Harness, store
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.solvers import Genome
from ecogym.task.suite import SuiteGates

from .helpers import synthetic_bench, synthetic_task


def _make_harness(
    root: Path,
    *,
    name: str = "h",
    summary: str = "test harness",
    instructions: str = "Use walk_forward/1 multi-window validation before submitting.\n",
    lessons: str = "- Keep feature transformations causal.\n",
    predictor: str = "SCALE = 1.0\nclass Predictor:\n    pass\n",
    extra_files: dict[str, str] | None = None,
    backtest: str = "def windows(df, spec):\n    end = spec.get('local_fit_end')\n    return []\n",
) -> Harness:
    (root / "template" / "ecotk").mkdir(parents=True, exist_ok=True)
    (root / "memory").mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "{summary}"\n\n[agent]\nmodel = "deepseek-v4-flash"\n',
        encoding="utf-8",
    )
    (root / "instructions.md").write_text(instructions, encoding="utf-8")
    (root / "memory" / "lessons.md").write_text(lessons, encoding="utf-8")
    (root / "template" / "predictor.py").write_text(predictor, encoding="utf-8")
    (root / "template" / "ecotk" / "backtest.py").write_text(backtest, encoding="utf-8")
    for rel, content in (extra_files or {}).items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return Harness.load(root)


class PlateauOptimizationsTests(unittest.TestCase):
    def test_template_structure_and_slow_runtime_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpl_bad = Path(tmp) / "bad_tpl"
            tpl_bad.mkdir()
            (tpl_bad / "predictor.py").write_text("from model_residual import Model\n", encoding="utf-8")
            (tpl_bad / "model_residual.py").write_text(
                "PROFILE_SHRINK = 0.15\n"
                "DIRECT_W = {1: 0.70, 6: 0.15, 24: 0.10}\n"
                "class Model:\n"
                "    def _pick_exog(self, df):\n"
                "        for name in df.columns:\n"
                "            if name in self.targets:\n"
                "                continue\n"
                "        return []\n"
                "    def _build(self, df):\n"
                "        return df.to_numpy()\n"
                "    def _one(self, hist):\n"
                "        feat = self._build(hist)[-1:]\n"
                "        return feat\n",
                encoding="utf-8",
            )
            warns = template_structure_warnings(tpl_bad, target_count=3)
            joined = "\n".join(warns)
            self.assertIn("O(T²)", joined)
            self.assertIn("结构衰减提醒", joined)
            self.assertIn("跨目标", joined)

            # Tail-sliced O(1) inference with healthy weights produces zero false-positive warnings.
            tpl_good = Path(tmp) / "good_tpl"
            tpl_good.mkdir()
            (tpl_good / "predictor.py").write_text(
                "PROFILE_SHRINK = 0.55\n"
                "DIRECT_W = {1: 0.75, 6: 0.50, 24: 0.45}\n"
                "class Model:\n"
                "    def _build(self, df):\n"
                "        return df.to_numpy()\n"
                "    def _one(self, hist):\n"
                "        tail = hist.iloc[-168:]\n"
                "        return self._build(tail)[-1:]\n",
                encoding="utf-8",
            )
            self.assertEqual(template_structure_warnings(tpl_good, target_count=3), [])

            reports = {
                "t1": {
                    "status": "ok",
                    "coverage": 1.0,
                    "score": 0.225,
                    "seconds": 48.2,
                    "cells": [{"cell": "y@1", "skill": 0.225}],
                }
            }
            ref = {"t1": {"status": "ok", "score": 0.224}}
            tw = template_warnings(reports, ref, main="t1", predictor_changed=True, template_dir=tpl_good)
            self.assertTrue(any("耗时偏长" in w and "48.2s" in w for w in tw))

    def test_plateau_pareto_gate_and_fixed_start_determinism(self) -> None:
        # Build 8 synthetic tasks where candidate beats incumbent on 7 tasks (+0.0018) and has -0.0009 noise on 1 task.
        pairs: list[TaskPair] = []
        deltas = [0.0018, 0.0017, 0.0019, 0.0016, 0.0020, 0.0015, 0.0018, -0.0009]
        for idx, d in enumerate(deltas):
            bench = synthetic_bench(task=synthetic_task(id=f"synthetic.t{idx}@1"))
            stg = bench.stage(SCORED_STAGE)
            base_err = np.abs(stg.baseline - stg.observed)
            inc_pred = stg.observed + 0.80 * (stg.baseline - stg.observed)
            cand_factor = 0.80 - d
            cand_pred = stg.observed + cand_factor * (stg.baseline - stg.observed)
            self.assertTrue(np.all(np.isfinite(base_err)))
            inc_ev = Evaluation(Genome("naive", {}), stg, inc_pred, np.zeros(len(stg.cells), dtype=int))
            cand_ev = Evaluation(Genome("naive", {}), stg, cand_pred, np.zeros(len(stg.cells), dtype=int))
            pairs.append(TaskPair(bench.task.id, (cand_ev,), (inc_ev,)))

        gates = SuiteGates(min_delta=0.005, confidence=0.90, task_cap=0.03, test="signed_rank")
        conf = adjusted_confidence(gates.confidence, 2)
        res = compare_suite(pairs, gates, {"run": "r", "generation": 1, "candidate": "a"},
                            confidence=conf, deterministic=True)
        self.assertTrue(res.adopted, msg=f"Expected plateau Pareto adoption, got {res}")
        self.assertEqual(res.reason, "pareto_improvement")
        self.assertGreater(res.interval[0], 0.0)

        # Verify a genuine single-task regression (-0.004 > PLATEAU_TASK_TOLERANCE=0.002) is still rejected.
        bad_bench = synthetic_bench(task=synthetic_task(id="synthetic.t7@1"))
        bad_stg = bad_bench.stage(SCORED_STAGE)
        inc_p = bad_stg.observed + 0.80 * (bad_stg.baseline - bad_stg.observed)
        bad_p = bad_stg.observed + 0.825 * (bad_stg.baseline - bad_stg.observed)
        pairs[-1] = TaskPair(
            bad_bench.task.id,
            (Evaluation(Genome("naive", {}), bad_stg, bad_p, np.zeros(len(bad_stg.cells), dtype=int)),),
            (Evaluation(Genome("naive", {}), bad_stg, inc_p, np.zeros(len(bad_stg.cells), dtype=int)),),
        )
        res_bad = compare_suite(pairs, gates, {"run": "r", "generation": 1, "candidate": "a"},
                                confidence=conf, deterministic=True)
        self.assertFalse(res_bad.adopted)

        # Verify _all_scored_on_fixed_start grants deterministic=True when agent episodes all kept start templates.
        entries = [
            {
                "role": "incumbent", "candidate": None, "task": "t1", "replicate": 0,
                "status": "finished", "predictions": "p1", "score": 0.22, "score_status": "ok",
                "scored_start": True, "program_digest": "dig_inc",
            },
            {
                "role": "candidate", "candidate": "a", "task": "t1", "replicate": 0,
                "status": "finished", "predictions": "p2", "score": 0.223, "score_status": "ok",
                "scored_start": True, "program_digest": "dig_cand",
            },
        ]
        t1_list = [synthetic_task(id="t1")]
        self.assertTrue(_all_scored_on_fixed_start(entries, "a", t1_list))
        entries[1]["scored_start"] = False
        self.assertFalse(_all_scored_on_fixed_start(entries, "a", t1_list))

    def test_fast_track_regime_and_start_cache_preseeding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            bench = synthetic_bench()
            inc = _make_harness(root / "inc")
            cfg = EvolveConfig(
                suite="smoke",
                generations=4,
                candidates=2,
                evolver_minutes=40.0,
                relay_stages=2,
                auto_fast_track=True,
            )
            with patch("ecogym.evolution.loop.suite_spec") as mock_suite:
                mock_suite.return_value = SimpleNamespace_suite(bench.task)
                evo = Evolution(cfg, ledger_path)
                evo.benches = {bench.task.id: bench}

                view_high_keep = {
                    "rounds": [
                        {
                            "generation": 1,
                            "finished": True,
                            "episodes": [
                                {
                                    "status": "finished", "predictions": "p", "score": 0.2,
                                    "score_status": "ok", "scored_start": True, "fast_track": False,
                                }
                                for _ in range(10)
                            ],
                        }
                    ]
                }
                # High keep-rate enters fast-track regime (collapsing mini-batch relay), while final gen _fast_track
                # still requires agent verification when adopting.
                self.assertTrue(evo._fast_track_regime(2, view_high_keep))
                self.assertTrue(evo._fast_track_regime(4, view_high_keep))
                self.assertFalse(evo._fast_track_regime(2, {"rounds": []}))
                self.assertTrue(evo._fast_track(2, [{"template_only": True}], view_high_keep))
                self.assertFalse(evo._fast_track(4, [{"template_only": True}], view_high_keep))

                # Pre-populate StartCache for incumbent's template and verify _incumbent_fold_evals seeds smoke cache.
                stg = bench.stage(LOCAL_STAGE)
                ev = Evaluation(Genome("naive", {}), stg, stg.baseline.copy(), np.zeros(len(stg.cells), dtype=int))
                prog_dig = submission_digest_of(inc.root / "template")
                assert prog_dig is not None
                rep = {
                    "status": "ok", "score": 0.0, "interval": [0.0, 0.0], "coverage": 1.0,
                    "origins": stg.size, "cells": [], "fit_seconds": 0.1, "seconds": 0.2,
                    "errors": [], "stderr": "",
                }
                evo._start_cache.get_or_judge(bench, prog_dig, cfg.limits, lambda: (rep, ev))

                local_map, _pre_map = evo._incumbent_fold_evals(inc)
                self.assertIn(bench.task.id, local_map)
                shared_key = smoke_cache_key(
                    LOCAL_STAGE, template_digest(inc.root / "template"), (bench.digest,), cfg.limits
                )
                self.assertIn(shared_key, evo._template_smoke_cache)
                self.assertEqual(
                    evo._template_smoke_cache[shared_key][bench.task.id]["forecast_digest"],
                    _forecast_digest(ev),
                )

                # EvolverTools with shared_judged hits cache without invoking judge_program!
                tools = EvolverTools(
                    root=root / "session",
                    incumbent=inc,
                    names=("a",),
                    tag="t",
                    smoke=bench,
                    runtime=None,  # type: ignore[arg-type]
                    limits=cfg.limits,
                    forbidden=(),
                    deadline=clock.now() + 600,
                    usage=dict,
                    event=lambda *_: None,
                    generation=2,
                    shared_judged=evo._template_smoke_cache,
                )
                with patch("ecogym.evolution.evolver.judge_program") as mock_judge:
                    smoke_res = tools.incumbent_smoke()
                    mock_judge.assert_not_called()
                self.assertEqual(smoke_res[bench.task.id]["status"], "ok")

    def test_stepping_stone_seeding_crossover_brief_and_relay_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict("os.environ", {"ECOGYM_HOME": str(root / "home")}):
                inc = store(
                    _make_harness(
                        root / "inc",
                        name="inc",
                        instructions="Follow walk_forward/1 multi-window validation.\n",
                        predictor="ALPHA = 0.5\nclass Predictor:\n    pass\n",
                    )
                )
                stone_a = store(
                    _make_harness(
                        root / "sa",
                        name="sa",
                        summary="Short-horizon VPD feature",
                        # Legacy toxic instruction mentioning single_window without walk_forward:
                        instructions="Only check single calibration_uq score >= start + 0.005.\n",
                        predictor="ALPHA = 0.5\nVPD_LAG = True\nclass Predictor:\n    pass\n",
                        backtest="def windows(df, spec):\n    return []\n",
                    )
                )
                stone_b = store(
                    _make_harness(
                        root / "sb",
                        name="sb",
                        summary="Long-horizon radiation state",
                        predictor="ALPHA = 0.5\nRAD_STATE = True\nclass Predictor:\n    pass\n",
                    )
                )

                view = {
                    "run_id": "evo:cur123",
                    "seed": {"digest": inc.digest},
                    "rounds": [
                        {
                            "generation": 1,
                            "finished": True,
                            "incumbent": inc.digest,
                            "candidates": [
                                {
                                    "name": "a",
                                    "digest": stone_a.digest,
                                    "parent": inc.digest,
                                    "status": "proposed",
                                    "decision": {
                                        "adopted": False,
                                        "reason": "gain_below_min_delta",
                                        "delta": 0.0014,
                                        "tasks": [{"task": "t1", "delta": 0.0028}, {"task": "t2", "delta": 0.0}],
                                        "horizons": {"1": 0.0030, "24": 0.0002},
                                        "groups": {"g1": 0.0028, "g2": 0.0},
                                    },
                                }
                            ],
                            "relay_stages": [
                                {
                                    "stage": 1,
                                    "candidates": [
                                        {
                                            "name": "r1b",
                                            "label": "g1r1b",
                                            "digest": stone_b.digest,
                                            "summary": stone_b.summary,
                                        }
                                    ],
                                    "ranking": [
                                        {
                                            "name": "r1b",
                                            "mean_delta": 0.0016,
                                            "task_deltas": [
                                                {"task": "t1", "delta": 0.0001},
                                                {"task": "t2", "delta": 0.0031},
                                            ],
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                }
                by_lbl = _combined_by_label(view)
                self.assertIn("g1a", by_lbl)
                self.assertIn("g1r1b", by_lbl)
                archived = {"g1a": stone_a, "g1r1b": stone_b}
                pts = extract_points(by_lbl, {k: v.digest for k, v in archived.items()}, parent=inc.digest)
                self.assertEqual(len(pts), 2)
                pairs = crossover_pairs(pts)
                self.assertTrue(len(pairs) >= 1)
                top_stone = select_stepping_stone_parent(pts, {})
                self.assertIsNotNone(top_stone)

                # Seed candidate slot from stone_a: template comes from stone_a, clean instructions & backtest stay!
                slot_dir = root / "cand_b"
                _seed_stepping_stone_slot(inc, stone_a, slot_dir, local_selection=WALK_FORWARD_SELECTION)
                self.assertIn("VPD_LAG = True", (slot_dir / "template" / "predictor.py").read_text("utf-8"))
                self.assertIn("walk_forward/1", (slot_dir / "instructions.md").read_text("utf-8"))
                self.assertIn(
                    "local_fit_end", (slot_dir / "template" / "ecotk" / "backtest.py").read_text("utf-8")
                )

                brief_md = render_crossover_brief(inc, archived, pairs, pts)
                self.assertIn("帕累托互补父本交叉参考", brief_md)
                self.assertIn("VPD_LAG", brief_md)
                self.assertIn("RAD_STATE", brief_md)

    def test_local_residual_profile_zero_leakage_and_prior_innovations(self) -> None:
        bench = synthetic_bench()
        loc_stg = bench.stage(LOCAL_STAGE)
        pred = loc_stg.observed + 0.7 * (loc_stg.baseline - loc_stg.observed)
        loc_ev = Evaluation(Genome("naive", {}), loc_stg, pred, np.zeros(len(loc_stg.cells), dtype=int))

        # LOCAL_STAGE evaluation renders diurnal Q1-Q4 and transition vs steady tables.
        lines = render_local_residual_profile({bench.task.id: loc_ev}, {bench.task.id: 24})
        joined = "\n".join(lines)
        self.assertIn("在任模板本地检验期残差物理工况画像", joined)
        self.assertIn("剧烈跃迁段技能", joined)

        # Non-LOCAL_STAGE (e.g. SCORED_STAGE or validation) MUST be strictly ignored for zero leakage!
        hid_stg = bench.stage(SCORED_STAGE)
        fake_val_stg = StageData(
            "validation", hid_stg.origins, hid_stg.cells, hid_stg.observed,
            hid_stg.baseline, hid_stg.blocks, hid_stg.scales, hid_stg.weights,
        )
        hid_ev = Evaluation(Genome("naive", {}), hid_stg, hid_stg.baseline, np.zeros(len(hid_stg.cells), dtype=int))
        val_ev = Evaluation(
            Genome("naive", {}), fake_val_stg, hid_stg.baseline, np.zeros(len(hid_stg.cells), dtype=int)
        )
        self.assertEqual(render_local_residual_profile({bench.task.id: hid_ev}, {bench.task.id: 24}), [])
        self.assertEqual(render_local_residual_profile({bench.task.id: val_ev}, {bench.task.id: 24}), [])

        # Prior run innovation harvesting when current fast-track run has 0 episodes of its own.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            prior_traj = root / "traj_ep1"
            prior_traj.mkdir()
            with tarfile.open(prior_traj / "workspace.tar.gz", mode="w:gz") as tar:
                for arc_name, body in (
                    ("submissions/start/program/predictor.py", b"X = 1\n"),
                    ("evals/001/program/predictor.py", b"X = 1\nCOUPLED_FLUX = True\n"),
                ):
                    info = tarfile.TarInfo(name=arc_name)
                    info.size = len(body)
                    tar.addfile(info, io.BytesIO(body))
            (prior_traj / "calls.jsonl").write_text("", encoding="utf-8")

            with Ledger(ledger_path) as ledger:
                ledger.append(
                    "ep:prior_s1",
                    "episode_started",
                    {
                        "task_id": "t1",
                        "harness": {"digest": "h0", "name": "seed"},
                        "model": "m",
                        "minutes": 10,
                        "tokens": 1000,
                        "replace_margin": 0.02,
                        "start": {"digest": "dig_start", "local": {"score": 0.220}},
                    },
                )
                ledger.append(
                    "ep:prior_s1",
                    "episode_evaluated",
                    {
                        "n": 1,
                        "digest": "dig_coupled",
                        "note": "Cross-target flux coupling",
                        "local": {"status": "ok", "score": 0.2242, "coverage": 1.0, "cells": {}},
                        "local_selection": {
                            "passed": False,
                            "delta": 0.0042,
                            "effective_margin": 0.012,
                            "reason": "overall_gain_below_margin",
                            "windows": [{"delta": 0.0040}, {"delta": 0.0044}, {"delta": 0.0041}],
                            "pre_delta": 0.0035,
                        },
                    },
                )
                ledger.append(
                    "ep:prior_s1",
                    "episode_scored",
                    {
                        "stage": "model_selection",
                        "status": "ok",
                        "score": 0.220,
                        "coverage": 1.0,
                        "origins": 10,
                        "interval": [0.21, 0.23],
                        "start": True,
                        "auto": False,
                        "n": None,
                        "digest": "dig_start",
                        "cells": [],
                        "references": {},
                    },
                )
                ledger.append(
                    "ep:prior_s1",
                    "episode_finished",
                    {
                        "status": "finished",
                        "seconds": 30.0,
                        "tokens": 1000,
                        "metered_tokens": 500,
                        "llm_calls": 4,
                        "failed_calls": 0,
                        "trajectory": {"dir": str(prior_traj)},
                        "final_text": "done",
                    },
                )
                prior_view = {
                    "run_id": "evo:prior1",
                    "incumbent": "h0",
                    "seed": {"digest": "h0", "name": "seed"},
                    "suite": {"id": "s", "train": ["t1"]},
                    "notes": [],
                    "rounds": [
                        {
                            "generation": 0,
                            "finished": True,
                            "incumbent": "h0",
                            "candidates": [],
                            "notes": [],
                            "episodes": [
                                {
                                    "episode": "ep:prior_s1",
                                    "task": "t1",
                                    "harness": "h0",
                                    "role": "incumbent",
                                    "replicate": 0,
                                    "status": "finished",
                                    "score": 0.220,
                                }
                            ],
                        }
                    ],
                }

                cur_view = {
                    "run_id": "evo:cur2",
                    "config": {"method_research": "autonomous"},
                    "suite": {"id": "s", "train": ["t1"]},
                    "seed": {"digest": "h0", "name": "seed"},
                    "incumbent": "h0",
                    "adoptions": [],
                    "rounds": [],
                }
                ev_dir = root / "evidence"
                meta = write_evidence(
                    ev_dir, ledger=ledger, view=cur_view, tasks=["t1"], names={"h0": "seed"}, prior=[prior_view]
                )
            self.assertEqual(meta["innovations"], 1)
            inno_text = (ev_dir / "innovations.md").read_text("utf-8")
            self.assertIn("COUPLED_FLUX", inno_text)

    def test_concept_dead_end_saturation_and_sanitized_discovery_hint(self) -> None:
        self.assertIn("online_ema_bias", classify_mechanisms(["template/predictor.py:ema_bias = 0.2"]))
        prior_view = {
            "run_id": "evo:old999",
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "candidates": [
                        {
                            "name": "a",
                            "summary": "Online EMA bias correction",
                            "changes": [{"path": "template/predictor.py", "patch": "+ema_bias = 0.15 * err\n"}],
                            "decision": {"adopted": False, "delta": -0.001, "reason": "interval_crosses_zero"},
                        },
                        {
                            "name": "b",
                            "summary": "Kalman online drift tracker",
                            "changes": [{"path": "template/model.py", "patch": "+kalman_bias = 0.08 * resid\n"}],
                            "decision": {"adopted": False, "delta": 0.0002, "reason": "gain_below_min_delta"},
                        },
                    ],
                }
            ],
        }
        failed = dead_ends([prior_view], 0.005, current="evo:cur")
        sat = saturated_mechanisms(failed)
        self.assertIn("online_ema_bias", sat)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            inc = _make_harness(root / "inc")
            tools = EvolverTools(
                root=root / "sess",
                incumbent=inc,
                names=("a",),
                tag="t",
                smoke=bench,
                runtime=None,  # type: ignore[arg-type]
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600,
                usage=dict,
                event=lambda *_: None,
                generation=2,
                dead_ends=failed,
            )
            # Zero line-level overlap with prior candidates, yet same saturated mechanism cluster:
            tools._edits["a"] = (
                {"template/predictor.py:ewma_state = 0.25 * last_error"},
                {"template/predictor.py:ewma_state = 0.25 * last_error"},
            )
            d_warns = tools.dead_end_warnings("a")
            self.assertTrue(any("机制饱和预警" in w and "EMA" in w for w in d_warns))

        # Discovery bottleneck hint: empty on Gen 1, populated and 100% free of forbidden task identifiers on Gen 3!
        t_spec = synthetic_task(id="greenhouse.site2020.climate@1")
        forb = [term for term in forbidden_terms([t_spec]) if len(term) >= 3]
        self.assertEqual(_discovery_bottleneck_hint(1, {"rounds": []}, [t_spec]), "")
        stagnant_view = {
            "run_id": "evo:cur",
            "rounds": [{"generation": 1, "finished": True, "outcome": "kept", "candidates": []}],
        }
        hint = _discovery_bottleneck_hint(2, stagnant_view, [t_spec])
        self.assertIn("direct multi-horizon", hint)
        for term in forb:
            self.assertNotIn(term.lower(), hint.lower())
        with tempfile.TemporaryDirectory() as d_tmp:
            d_root = Path(d_tmp) / "disc"
            d_traj = Path(d_tmp) / "traj"
            d_traj.mkdir()
            captured_profile: list[str] = []

            def fake_run_agent(**kwargs):
                captured_profile.append((kwargs["root"] / "work" / "TASK_PROFILE.md").read_text("utf-8"))
                return Session("finished", 0, False, 1.0, 10, 10, 1, 1, 0, 0, "", {}, {})

            discover_methods(
                root=d_root,
                trajectory=d_traj,
                runtime=None,  # type: ignore[arg-type]
                settings=EvolverSettings(minutes=10.0, tokens=100_000),
                tasks=[t_spec],
                benches={t_spec.id: synthetic_bench(task=t_spec)},
                limits=Limits(),
                started=clock.now(),
                cancel=None,
                observe_search=lambda *_: None,
                make_gateway_fn=lambda *_, **__: _mock_gw(),
                run_agent_fn=fake_run_agent,
                bottleneck_hint=hint,
            )
            self.assertEqual(len(captured_profile), 1)
            self.assertIn("当前模型族瓶颈与检索重点", captured_profile[0])
            self.assertIn("direct multi-horizon", captured_profile[0])

    def test_proposer_model_rotation_and_lifecycle_models(self) -> None:
        cfg = EvolveConfig(
            suite="smoke",
            evolver_model="deepseek-v4-pro",
            evolver_models="deepseek-reasoner, deepseek-v4-flash",
        )
        self.assertEqual(cfg.evolver_models, ("deepseek-reasoner", "deepseek-v4-flash"))
        restored = EvolveConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
        self.assertEqual(restored.evolver_models, ("deepseek-reasoner", "deepseek-v4-flash"))

        with tempfile.TemporaryDirectory() as tmp, patch("ecogym.evolution.loop.suite_spec") as mock_suite:
            bench = synthetic_bench()
            mock_suite.return_value = SimpleNamespace_suite(bench.task)
            evo = Evolution(restored, Path(tmp) / "ledger.sqlite3")
            self.assertEqual(evo._evolver_model_for(1), "deepseek-v4-pro")
            self.assertEqual(evo._evolver_model_for(2), "deepseek-reasoner")
            self.assertEqual(evo._evolver_model_for(3), "deepseek-v4-flash")
            self.assertEqual(evo._evolver_model_for(4), "deepseek-v4-pro")
            self.assertEqual(evo._evolver_model_for(1, relay_stage=2), "deepseek-reasoner")

        models = run_models(restored, "nonexistent_seed_ref")
        self.assertEqual(len(models), 3)

    def test_review_fixes_scope_template_overlap_summary_forbidden_and_untouched_seeded(self) -> None:
        """Regression tests for code-review fixes:
        1) Two orthogonal candidates reset via scope='template' share no false overlap from incumbent prose/backtest.
        2) Stale incumbent summary is detected on scope='template' hybrids, auto-synthesized while rejecting
           forbidden terms, and clears the stale-summary warning once fixed.
        3) Untouched host-seeded stepping-stone slot is rejected as unchanged (no ghost submission).
        4) Stale validated/<name>.proposal.md is removed when a later passing check has a short proposal.
        """

        from ecogym.episodes.judge import Run, report_of
        from ecogym.harness import behavior_digest

        bench = synthetic_bench()
        stg = bench.stage(LOCAL_STAGE)

        def fake_judge(b, program_dir, stage_name, runtime, **kwargs):
            del stage_name, runtime, kwargs
            src = (Path(program_dir) / "predictor.py").read_text(encoding="utf-8")
            scale = 0.7 if "FEAT_X" in src else (0.6 if "FEAT_Y" in src else (0.4 if "OLD_TPL" in src else 0.1))
            pred = stg.baseline + scale * (stg.observed - stg.baseline)
            ev = Evaluation(Genome(f"s{scale}"), stg, pred, np.zeros(len(stg.cells), dtype=int))
            return report_of(b, ev, Run(np.empty(0), "ok", [], 0.01, 0.02, "")), ev

        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"ECOGYM_HOME": str(Path(tmp) / "home")}):
            root = Path(tmp)
            inc = store(
                _make_harness(
                    root / "inc",
                    name="inc",
                    summary="incumbent clean summary",
                    instructions="\n".join(f"Clean walk_forward/1 rule line {i}." for i in range(40)) + "\n",
                    lessons="\n".join(f"- Clean causal lesson {i}." for i in range(40)) + "\n",
                    predictor="SCALE = 0.1\nclass Predictor:\n    pass\n",
                    backtest="\n".join([
                        "def windows(df, spec):",
                        "    end = spec.get('local_fit_end')",
                        *[f"    v_{i} = {i}" for i in range(30)],
                        "    return []",
                    ]) + "\n",
                )
            )
            legacy_arch = store(
                _make_harness(
                    root / "legacy",
                    name="legacy",
                    summary="old archive summary",
                    instructions="Legacy rule.\n",
                    lessons="- Legacy lesson.\n",
                    predictor="OLD_TPL = True\nclass Predictor:\n    pass\n",
                    backtest="def windows(df, spec):\n    return []\n",
                )
            )
            ws = root / "sess"
            for cname in ("a", "b"):
                (ws / "work" / "candidates" / cname).mkdir(parents=True, exist_ok=True)
            (ws / "work" / "proposals").mkdir(parents=True, exist_ok=True)
            tools = EvolverTools(
                root=ws, incumbent=inc, names=("a", "b"), tag="rev", smoke=bench,
                runtime=object(), limits=Limits(), forbidden=("SecretSite",),
                deadline=clock.now() + 600, usage=dict, event=lambda *_: None,
                generation=3, archived={"old-g1a": legacy_arch},
                known={behavior_digest(inc): "在任版本", behavior_digest(legacy_arch): "old-g1a"},
                local_selection=WALK_FORWARD_SELECTION,
            )

            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                # 1) Both a and b use scope='template' from legacy_arch and add orthogonal features X vs Y.
                tools.reset_candidate("a", "old-g1a", scope="template")
                tools.reset_candidate("b", "old-g1a", scope="template")
                (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                    "OLD_TPL = True\nFEAT_X = 1\ndef fx(v):\n    return v + FEAT_X\nclass Predictor:\n    pass\n",
                    encoding="utf-8",
                )
                (ws / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                    "OLD_TPL = True\nFEAT_Y = 2\ndef fy(v):\n    return v * FEAT_Y\nclass Predictor:\n    pass\n",
                    encoding="utf-8",
                )
                # Proposal for a contains a forbidden term in the first bullet -> auto_summary must NOT inject it!
                (ws / "work" / "proposals" / "a.md").write_text(
                    "# 候选 a\n\n## 改了什么\n- 针对 SecretSite 优化了特征 X。\n"
                    "- 引入跨目标物理耦合特征以提升长时距泛化能力。\n\n## 依据\n" + "跨任务稳定提升。" * 10,
                    encoding="utf-8",
                )
                (ws / "work" / "proposals" / "b.md").write_text(
                    "# 候选 b\n\n## 改了什么\n引入分时距状态门控结构改进昼夜过渡残差。\n\n## 依据\n"
                    + "多折一致提升。" * 10,
                    encoding="utf-8",
                )
                chk_a = tools.check_candidate("a")
                chk_b = tools.check_candidate("b")
                self.assertTrue(chk_a["ok"], msg=chk_a)
                self.assertTrue(chk_b["ok"], msg=chk_b)
                # Stale incumbent summary warning must fire even on scope='template' reset!
                self.assertTrue(any("summary" in w for w in chk_a["warnings"]))

                # Check stale validated/b.proposal.md cleanup when proposal is shortened before a 2nd passing check.
                prop_snap_b = ws / "validated" / "b.proposal.md"
                self.assertTrue(prop_snap_b.is_file())
                (ws / "work" / "proposals" / "b.md").write_text("# 候选 b\n", encoding="utf-8")
                chk_b2 = tools.check_candidate("b")
                self.assertTrue(chk_b2["ok"])
                self.assertFalse(prop_snap_b.exists())

                collected = {item["name"]: item for item in tools.collect()}
                self.assertTrue(collected["a"]["ok"])
                self.assertTrue(collected["b"]["ok"])
                self.assertTrue(collected["a"].get("auto_summary"))
                self.assertNotIn("SecretSite", collected["a"]["summary"])
                self.assertIn("跨目标物理耦合特征", collected["a"]["summary"])
                self.assertFalse(any("summary 仍与起点版本相同" in w for w in collected["a"]["warnings"]))

                # 3) Untouched host-seeded stepping-stone hybrid slot must be rejected as unchanged!
                scope, upgraded = _seed_stepping_stone_slot(
                    inc, legacy_arch, ws / "work" / "candidates" / "b", local_selection=WALK_FORWARD_SELECTION
                )
                self.assertEqual(scope, "template")
                self.assertTrue(upgraded)
                tools.bases["b"] = "old-g1a"
                tools._base_scopes["b"] = scope
                tools._upgraded_backtests.add("b")
                tools._seeded_behaviors["b"] = behavior_digest(Harness.load(ws / "work" / "candidates" / "b"))
                untouched, _ = tools.inspect("b")
                self.assertFalse(untouched["ok"])
                self.assertEqual(untouched["status"], "unchanged")

    def test_review_fixes_fs_digest_tar_traversal_triage_empty_and_ast_warnings(self) -> None:
        """Regression tests for:
        1) submission_digest_of matches snapshot() with dot-dirs (.ruff_cache) and rejects symlinks/hardlinks.
        2) trajectory._members blocks '..' and absolute path traversal.
        3) triage() renders local residual profile even when scored_items is empty and ignores mismatched shapes.
        4) template_structure_warnings handles multi-class methods and AnnAssign constants.
        """

        import os

        from ecogym.episodes.tools import snapshot
        from ecogym.episodes.trajectory import _members
        from ecogym.evolution.evidence import triage

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "prog"
            (src / ".ruff_cache").mkdir(parents=True)
            (src / ".ruff_cache" / "cached.json").write_text("{}", encoding="utf-8")
            (src / "predictor.py").write_text("X = 1\n", encoding="utf-8")
            snap_out = root / "snap"
            self.assertEqual(submission_digest_of(src), snapshot(src, snap_out))

            # Symlink subdirectory must return None (matching snapshot rejection).
            other_dir = root / "outside"
            other_dir.mkdir()
            (src / "linked").symlink_to(other_dir)
            self.assertIsNone(submission_digest_of(src))
            (src / "linked").unlink()

            # Hardlink file must return None (matching snapshot rejection).
            os.link(src / "predictor.py", root / "hardlink.py")
            self.assertIsNone(submission_digest_of(src))
            (root / "hardlink.py").unlink()

            # Tar traversal rejection in _members
            tar_path = root / "bad.tar.gz"
            with tarfile.open(tar_path, mode="w:gz") as tar:
                for arc_name, body in (
                    ("evals/001/program/../../escape.py", b"EVIL = 1\n"),
                    ("evals/001/program//abs.py", b"EVIL = 2\n"),
                    ("evals/001/program/predictor.py", b"SAFE = 1\n"),
                ):
                    info = tarfile.TarInfo(name=arc_name)
                    info.size = len(body)
                    tar.addfile(info, io.BytesIO(body))
            with tarfile.open(tar_path) as tar:
                extracted = _members(tar, "evals/001/program/", 100_000)
            self.assertEqual(list(extracted.keys()), ["predictor.py"])

            # triage() renders local residual profile even with 0 agent episodes, and ignores mismatched shapes.
            bench = synthetic_bench()
            loc_stg = bench.stage(LOCAL_STAGE)
            loc_ev = Evaluation(
                Genome("naive", {}), loc_stg, loc_stg.observed + 0.5 * (loc_stg.baseline - loc_stg.observed),
                np.zeros(len(loc_stg.cells), dtype=int),
            )
            bad_ev = Evaluation(
                Genome("bad", {}), loc_stg, np.zeros((1, 2)), np.zeros(len(loc_stg.cells), dtype=int),
            )
            empty_view = {"incumbent": "h0", "config": {}, "rounds": []}
            triage_md = triage(
                empty_view, {}, {}, local_evals={bench.task.id: loc_ev, "bad": bad_ev},
                season_by_task={bench.task.id: 24},
            )
            self.assertIn("在任模板本地检验期残差物理工况画像", triage_md)

            # template_structure_warnings detects AnnAssign and multi-class _one shadowing.
            tpl = root / "tpl_multi"
            tpl.mkdir()
            (tpl / "predictor.py").write_text(
                "PROFILE_SHRINK: float = 0.15\n"
                "DIRECT_W: dict[int, float] = {1: 0.7, 6: 0.2}\n"
                "class SlowModel:\n"
                "    def _build(self, df):\n"
                "        return df.to_numpy()\n"
                "    def _one(self, hist):\n"
                "        return self._build(hist)[-1:]\n"
                "class FastHelper:\n"
                "    def _one(self, hist):\n"
                "        return hist.iloc[-1:]\n",
                encoding="utf-8",
            )
            warns = "\n".join(template_structure_warnings(tpl, target_count=2))
            self.assertIn("O(T²)", warns)
            self.assertIn("结构衰减提醒", warns)

    def test_review_fixes_cross_parent_no_poisoning_and_probe_cleanup(self) -> None:
        """End-to-end checks:
        1) run_evolver never lets a cross-parent older archive (+0.035 vs old weak incumbent) poison
           stepping-stone slot seeding over a current-incumbent stepping stone (+0.0012), and keeps
           the pre-filled proposal skeleton strictly below PROPOSAL_MIN.
        2) A passing final-generation fast-track probe cleans up its temporary trajectory dir &
           _evaluations entries and emits zero spurious fast-track episode notifications.
        """

        from ecogym.episodes.judge import Run, report_of
        from ecogym.evolution.evolver import PROPOSAL_MIN, _proposal_body_text, run_evolver

        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"ECOGYM_HOME": str(Path(tmp) / "home")}):
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            bench = synthetic_bench()
            suite = SimpleNamespace_suite(bench.task)
            inc_old = store(_make_harness(root / "inc_old", name="old", predictor="V = 0.0\nclass Predictor: pass\n"))
            inc_now = store(_make_harness(root / "inc_now", name="now", predictor="V = 0.5\nclass Predictor: pass\n"))
            g1b = store(_make_harness(
                root / "g1b", name="g1b", predictor="V = 0.2\nOLD_STONE = 1\nclass Predictor: pass\n"
            ))
            g3a = store(_make_harness(
                root / "g3a", name="g3a", predictor="V = 0.6\nOWN_STONE = 1\nclass Predictor: pass\n"
            ))

            view = {
                "run_id": "evo:poison",
                "seed": {"digest": inc_old.digest, "name": "seed"},
                "incumbent": inc_now.digest,
                "suite": {"id": suite.id, "train": [bench.task.id]},
                "config": {"method_research": "internal"},
                "adoptions": [{"generation": 2, "name": "a", "digest": inc_now.digest, "delta": 0.05}],
                "rounds": [
                    {
                        "generation": 1, "finished": True, "incumbent": inc_old.digest, "outcome": "kept",
                        "episodes": [], "notes": [],
                        "candidates": [{
                            "name": "b", "digest": g1b.digest, "parent": inc_old.digest, "status": "proposed",
                            "decision": {
                                "adopted": False, "reason": "interval_crosses_zero", "delta": 0.035,
                                "interval": [-0.01, 0.08],
                                "tasks": [{"task": bench.task.id, "delta": 0.035}],
                            },
                        }],
                    },
                    {
                        "generation": 3, "finished": True, "incumbent": inc_now.digest, "outcome": "kept",
                        "episodes": [], "notes": [],
                        "candidates": [{
                            "name": "a", "digest": g3a.digest, "parent": inc_now.digest, "status": "proposed",
                            "decision": {
                                "adopted": False, "reason": "below_practical_delta", "delta": 0.0012,
                                "interval": [0.0005, 0.002],
                                "tasks": [{"task": bench.task.id, "delta": 0.0012}],
                            },
                        }],
                    },
                ],
            }
            seen_b: dict[str, str] = {}

            def fake_run_agent(**kwargs):
                work = kwargs["root"] / "work"
                seen_b["predictor"] = (work / "candidates" / "b" / "template" / "predictor.py").read_text("utf-8")
                seen_b["proposal"] = (work / "proposals" / "b.md").read_text("utf-8").strip()
                seen_b["evolve_md"] = (work / "EVOLVE.md").read_text("utf-8")
                return Session("finished", 0, False, 1.0, 10, 10, 1, 1, 0, 0, "", {}, {})

            gw = _mock_gw()
            gw.token_budget = 100_000
            gw.has_deepseek = False
            with (
                patch("ecogym.evolution.evolver.discover_runtime", return_value=object()),
                patch("ecogym.evolution.evolver.make_gateway", return_value=gw),
                patch("ecogym.evolution.evolver.run_agent", side_effect=fake_run_agent),
            ):
                outcome = run_evolver(
                    run_id="evo:poison", generation=4, incumbent=inc_now, suite=suite, tasks=[bench.task],
                    benches={bench.task.id: bench}, view=view, ledger_path=ledger_path,
                    settings=EvolverSettings(minutes=10.0, tokens=100_000, candidates=2),
                    repeats=1, episode_minutes=5.0, episode_tokens=10_000, model=None, limits=Limits(),
                    method_research="internal", allow_discovery=False,
                )
            self.assertIn("OWN_STONE", seen_b["predictor"])
            self.assertNotIn("OLD_STONE", seen_b["predictor"])
            self.assertLess(len(_proposal_body_text(seen_b["proposal"])), PROPOSAL_MIN)
            self.assertIn("已预置为踏脚石 `g3a`", seen_b["evolve_md"])
            # Untouched host-seeded slot b must NOT be accepted as a ghost candidate!
            cand_b = next(c for c in outcome["candidates"] if c["name"] == "b")
            self.assertFalse(cand_b["ok"])
            self.assertEqual(cand_b["status"], "unchanged")

            # 2) Passing final-gen probe cleans up fast-track artifacts, _evaluations, and emits zero probe notifies.
            better = store(_make_harness(root / "better", name="better", predictor="V = 1.0\nclass Predictor: pass\n"))
            cfg = EvolveConfig(suite=suite.id, generations=2, repeats=1, concurrency=1, auto_fast_track=True)
            notified: list[tuple[str, dict]] = []
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, ledger_path, on_event=lambda kind, body: notified.append((kind, body)))
            evo.benches = {bench.task.id: bench}
            with Ledger(ledger_path) as ledger:
                ledger.append("evo:probe", "evolve_started", {
                    "seed": {"digest": inc_now.digest}, "suite": {"digest": suite.digest}, "config": cfg.to_dict(),
                })
                ep_prev = "ep:prev0"
                ledger.append(ep_prev, "episode_started", {
                    "task_id": bench.task.id, "harness": {"digest": inc_now.digest}, "model": "m",
                    "context": {"evolution": "evo:probe", "generation": 1, "role": "incumbent", "replicate": 0},
                })
                ledger.append(ep_prev, "episode_scored", {
                    "stage": "model_selection", "status": "ok", "score": 0.5, "start": True,
                    "digest": "p0", "predictions": "scored.npz", "predictions_digest": "pd",
                })
                ledger.append(ep_prev, "episode_finished", {"status": "finished", "score": 0.5})
                r1_eps = [{
                    "episode": ep_prev, "task": bench.task.id, "harness": inc_now.digest, "role": "incumbent",
                    "replicate": 0, "status": "finished", "score": 0.5, "scored_start": True,
                    "score_status": "ok", "predictions": "scored.npz",
                } for _ in range(8)]
                ledger.append("evo:probe", "round_started", {"generation": 1, "incumbent": inc_now.digest})
                ledger.append("evo:probe", "episodes_finished", {"generation": 1, "episodes": r1_eps})
                ledger.append("evo:probe", "round_finished", {
                    "generation": 1, "incumbent": inc_now.digest, "outcome": "adopted",
                })

            def fake_judge_scored(b, program_dir, stage_name, runtime, **kwargs):
                del stage_name, runtime, kwargs
                stg = b.stage(SCORED_STAGE)
                txt = (Path(program_dir) / "predictor.py").read_text("utf-8")
                frac = 1.0 if "V = 1.0" in txt else 0.5
                ev = Evaluation(
                    Genome(f"f{frac}"), stg, stg.baseline + frac * (stg.observed - stg.baseline),
                    np.zeros(len(stg.cells), dtype=int),
                )
                return report_of(b, ev, Run(np.empty(0), "ok", [], 0.01, 0.02, "")), ev

            def fake_episodes(run_id, generation, jobs, snapshot, plan_id):
                del run_id, generation, snapshot, plan_id
                stg = bench.stage(SCORED_STAGE)
                out = []
                for h_obj, role, cname in jobs:
                    frac = 1.0 if role == "candidate" else 0.5
                    ev = Evaluation(
                        Genome(role), stg, stg.baseline + frac * (stg.observed - stg.baseline),
                        np.zeros(len(stg.cells), dtype=int),
                    )
                    ep_id = f"ep:agent:{role}"
                    evo._evaluations[ep_id] = ev
                    out.append({
                        "episode": ep_id, "task": bench.task.id, "harness": h_obj.digest, "role": role,
                        "candidate": cname, "replicate": 0, "status": "finished",
                        "score": ev.score(), "score_status": "ok", "predictions": "scored.npz",
                    })
                return out

            with (
                patch("ecogym.evolution.loop.discover_runtime", return_value=object()),
                patch("ecogym.evolution.loop.judge_program", side_effect=fake_judge_scored),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(
                    evo, "_propose",
                    return_value=[{"name": "a", "digest": better.digest, "harness": better, "template_only": True}],
                ),
                patch.object(evo, "_episodes", side_effect=fake_episodes),
                patch.object(evo, "_record_template_attribution"),
            ):
                v = evo.view("evo:probe")
                evo._round("evo:probe", v, evo.state(v))

            self.assertFalse(any(k == "episode" and b.get("fast_track") for k, b in notified))
            self.assertFalse(any(k.startswith("fast:") for k in evo._evaluations))
            traj_dir = Path(tmp) / "home" / "trajectories"
            self.assertEqual(list(traj_dir.glob("fast-*")), [])

    def test_review2_concurrent_check_reset_snapshot_and_twin_recheck(self) -> None:
        """Regression tests for concurrency & state consistency in EvolverTools:
        1) check_candidate snapshots validated staging (not live mutated work dir), so concurrent breakage recovers.
        2) Concurrent reset_candidate invalidates an in-flight check_candidate via reset epoch.
        3) Rejecting candidate b as twin of a clears b's stale check/sig so re-checking a still passes.
        """

        import threading

        from ecogym.episodes.judge import Run, report_of
        from ecogym.harness import behavior_digest

        bench = synthetic_bench()
        stg = bench.stage(LOCAL_STAGE)

        def make_judge(delay: dict | None = None):
            def fake_judge(b, program_dir, stage_name, runtime, **kwargs):
                del stage_name, runtime, kwargs
                if delay and delay["on"]:
                    delay["entered"].set()
                    delay["release"].wait(timeout=5.0)
                src = (Path(program_dir) / "predictor.py").read_text("utf-8")
                scale = 0.7 if "GOOD_A" in src else 0.1
                pred = stg.baseline + scale * (stg.observed - stg.baseline)
                ev = Evaluation(Genome(f"s{scale}"), stg, pred, np.zeros(len(stg.cells), dtype=int))
                return report_of(b, ev, Run(np.empty(0), "ok", [], 0.01, 0.02, "")), ev
            return fake_judge

        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"ECOGYM_HOME": str(Path(tmp) / "home")}):
            root = Path(tmp)
            inc = store(_make_harness(root / "inc", name="inc", predictor="SCALE = 0.1\nclass Predictor: pass\n"))
            ws = root / "sess"
            for c in ("a", "b"):
                (ws / "work" / "candidates" / c).mkdir(parents=True, exist_ok=True)
            (ws / "work" / "proposals").mkdir(parents=True, exist_ok=True)
            tools = EvolverTools(
                root=ws, incumbent=inc, names=("a", "b"), tag="r2", smoke=bench, runtime=object(),
                limits=Limits(), forbidden=(), deadline=clock.now() + 600, usage=dict, event=lambda *_: None,
                generation=2, known={behavior_digest(inc): "在任版本"}, local_selection=WALK_FORWARD_SELECTION,
            )
            tools.reset_candidate("a", "incumbent")
            tools.reset_candidate("b", "incumbent")
            (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                "GOOD_A = True\ndef fa(): return 1\nclass Predictor: pass\n", encoding="utf-8"
            )
            delay = {"on": True, "entered": threading.Event(), "release": threading.Event()}
            holder: dict = {}

            def worker1() -> None:
                with patch("ecogym.evolution.evolver.judge_program", side_effect=make_judge(delay)):
                    holder["chk"] = tools.check_candidate("a")

            t1 = threading.Thread(target=worker1)
            t1.start()
            self.assertTrue(delay["entered"].wait(timeout=5.0))
            (ws / "work" / "candidates" / "a" / "harness.toml").write_text("BROKEN = [\n", encoding="utf-8")
            delay["release"].set()
            t1.join(timeout=5.0)
            self.assertTrue(holder["chk"]["ok"])
            self.assertNotIn("BROKEN", (ws / "validated" / "a" / "harness.toml").read_text("utf-8"))
            with patch("ecogym.evolution.evolver.judge_program", side_effect=make_judge()):
                collected = {c["name"]: c for c in tools.collect()}
            self.assertTrue(collected["a"]["ok"])
            self.assertTrue(collected["a"].get("restored_snapshot"))

            # 2) Concurrent reset_candidate invalidates in-flight check_candidate.
            tools.closing.clear()
            tools.reset_candidate("a", "incumbent")
            (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                "GOOD_A = True\ndef fa2(): return 2\nclass Predictor: pass\n", encoding="utf-8"
            )
            delay2 = {"on": True, "entered": threading.Event(), "release": threading.Event()}

            def worker2() -> None:
                with patch("ecogym.evolution.evolver.judge_program", side_effect=make_judge(delay2)):
                    tools.check_candidate("a")

            t2 = threading.Thread(target=worker2)
            t2.start()
            self.assertTrue(delay2["entered"].wait(timeout=5.0))
            tools.reset_candidate("a", "incumbent")
            delay2["release"].set()
            t2.join(timeout=5.0)
            self.assertNotIn("a", tools._validated)
            self.assertFalse((ws / "validated" / "a").exists())
            self.assertNotIn("a", tools.checks)
            self.assertNotIn("a", tools._template_sigs)

            # 3) Twin rejection on b must not poison subsequent re-check of a.
            tools.reset_candidate("a", "incumbent")
            tools.reset_candidate("b", "incumbent")
            (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                "GOOD_A = True\ndef fa3(): return 3\nclass Predictor: pass\n", encoding="utf-8"
            )
            (ws / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                "GOOD_A = True\ndef fb3(): return 4\nclass Predictor: pass\n", encoding="utf-8"
            )
            with patch("ecogym.evolution.evolver.judge_program", side_effect=make_judge()):
                ca1 = tools.check_candidate("a")
                cb1 = tools.check_candidate("b")
                ca2 = tools.check_candidate("a")
            self.assertTrue(ca1["ok"])
            self.assertFalse(cb1["ok"])
            self.assertEqual(cb1["status"], "duplicate")
            self.assertTrue(ca2["ok"], msg=ca2)

    def test_review2_upgraded_backtest_scalar_placeholder_summary_and_dup_rollback(self) -> None:
        """Regression tests for:
        1) scope='template' with upgraded backtest.py still enforces scalar_only stagnation guard & preserves extra
           ecotk helper modules; missing template/ raises ToolError.
        2) Stale summary + unwritten placeholder proposal triggers auto_summary fallback and refreshes proposal.
        3) Late func_duplicate after a passing check_candidate rolls back to validated snapshot in collect().
        """

        from ecogym.episodes.judge import Run, report_of
        from ecogym.episodes.mcp import ToolError
        from ecogym.harness import behavior_digest

        bench = synthetic_bench()
        stg = bench.stage(LOCAL_STAGE)

        def fake_judge(b, program_dir, stage_name, runtime, **kwargs):
            del stage_name, runtime, kwargs
            src = (Path(program_dir) / "predictor.py").read_text("utf-8")
            scale = 0.7 if "0.25" in src or "GOOD" in src else (0.5 if "0.35" in src else 0.1)
            pred = stg.baseline + scale * (stg.observed - stg.baseline)
            ev = Evaluation(Genome(f"s{scale}"), stg, pred, np.zeros(len(stg.cells), dtype=int))
            return report_of(b, ev, Run(np.empty(0), "ok", [], 0.01, 0.02, "")), ev

        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"ECOGYM_HOME": str(Path(tmp) / "home")}):
            root = Path(tmp)
            inc = store(_make_harness(
                root / "inc", name="inc", summary="基于多窗口岭回归与夜间辐射门控的温室基线模型",
                predictor="SCALE = 0.1\nclass Predictor: pass\n",
                backtest="def windows(df, spec):\n    end = spec.get('local_fit_end')\n    return []\n",
            ))
            old_arch = store(_make_harness(
                root / "old", name="old", summary="old archive summary",
                instructions="Legacy rule.\n",
                predictor="SCALE = 0.2\nclass Predictor: pass\n",
                backtest="def windows(df, spec):\n    return []\n",
                extra_files={"template/ecotk/custom_helper.py": "HELPER_OK = True\n"},
            ))
            no_tpl_dir = root / "no_tpl"
            no_tpl_arch = _make_harness(no_tpl_dir, name="notpl")
            import shutil
            shutil.rmtree(no_tpl_dir / "template")

            ws = root / "sess"
            for c in ("a", "b"):
                (ws / "work" / "candidates" / c).mkdir(parents=True, exist_ok=True)
            (ws / "work" / "proposals").mkdir(parents=True, exist_ok=True)
            tools = EvolverTools(
                root=ws, incumbent=inc, names=("a", "b"), tag="r2", smoke=bench, runtime=object(),
                limits=Limits(), forbidden=(), deadline=clock.now() + 600, usage=dict, event=lambda *_: None,
                generation=3, archived={"old-g1a": old_arch, "no-tpl": no_tpl_arch},
                known={behavior_digest(inc): "在任版本"}, stagnant_rounds=2, local_selection=WALK_FORWARD_SELECTION,
            )

            with self.assertRaises(ToolError):
                tools.reset_candidate("a", "no-tpl", scope="template")

            res_a = tools.reset_candidate("a", "old-g1a", scope="template")
            tools.reset_candidate("b", "old-g1a", scope="template")
            self.assertTrue(res_a.get("upgraded_backtest"))
            self.assertTrue((ws / "work" / "candidates" / "a" / "template" / "ecotk" / "custom_helper.py").is_file())

            # Pure scalar tweaks on upgraded-backtest scope='template' hybrids must still be caught!
            (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                "SCALE = 0.25\nclass Predictor: pass\n", encoding="utf-8"
            )
            (ws / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                "SCALE = 0.35\nclass Predictor: pass\n", encoding="utf-8"
            )
            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                sa = tools.check_candidate("a")
                sb = tools.check_candidate("b")
            self.assertTrue(sa["scalar_only"])
            self.assertTrue(sb["scalar_only"])
            self.assertTrue(sa["ok"])
            self.assertFalse(sb["ok"])

            # Placeholder proposal + stale summary -> auto_summary falls back to modified paths & refreshes proposal!
            tools.reset_candidate("a", "incumbent")
            tools.reset_candidate("b", "incumbent")
            (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                "GOOD = True\ndef fx(): return 1\nclass Predictor: pass\n", encoding="utf-8"
            )
            (ws / "work" / "proposals" / "a.md").write_text("# 候选 a\n", encoding="utf-8")
            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                chk_good = tools.check_candidate("a")
                self.assertTrue(chk_good["ok"])
                # Late refactor silently falls back to incumbent's predictions -> func_duplicate -> rollback!
                (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                    "BROKEN_FALLBACK = True\ndef fx(): return 1\nclass Predictor: pass\n", encoding="utf-8"
                )
                collected = {c["name"]: c for c in tools.collect()}
            self.assertTrue(collected["a"]["ok"])
            self.assertTrue(collected["a"].get("restored_snapshot"))
            self.assertTrue(collected["a"].get("auto_summary"))
            self.assertIn("template/predictor.py", collected["a"]["summary"])
            self.assertNotEqual(collected["a"]["summary"], inc.summary)
            self.assertIn(collected["a"]["summary"], collected["a"]["proposal"])

    def test_review2_crossover_brief_relay_badge_cache_cap_probe_cancel_and_gateway(self) -> None:
        """Regression tests for:
        1) render_crossover_brief returns empty string if fewer than 2 parents have template/ diffs.
        2) archive_readme does not stamp full-suite star badge on partial-batch relay_screened candidates.
        3) shared_judged enforces MAX_SHARED_JUDGED eviction cap and differentiates Limits.
        4) Cancelled final-gen fast-track probe cleans up fast-* dirs and _evaluations.
        5) Gateway enforces stream_call_timeout independently of call_timeout.
        """

        import http.server
        import socketserver
        import threading
        import time
        import urllib.request

        from ecogym.episodes.agent import Cancelled
        from ecogym.episodes.gateway import Gateway
        from ecogym.episodes.judge import Run, report_of

        bench = synthetic_bench()
        stg = bench.stage(LOCAL_STAGE)

        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"ECOGYM_HOME": str(Path(tmp) / "home")}):
            root = Path(tmp)
            inc = store(_make_harness(root / "inc", name="inc", predictor="V = 1\nclass Predictor: pass\n"))
            tpl_diff_h = store(_make_harness(root / "h1", name="h1", predictor="V = 2\nclass Predictor: pass\n"))
            prose_only_h = store(_make_harness(
                root / "h2", name="h2", instructions="Updated walk_forward/1 instructions only.\n",
                predictor="V = 1\nclass Predictor: pass\n",
            ))

            # 1) Only 1 parent has template/ diff -> render_crossover_brief returns ""
            pairs = [{"a": "g1a", "b": "g1b", "a_strength": "h=1 (+0.01)", "b_strength": "h=24 (+0.01)"}]
            self.assertEqual(render_crossover_brief(inc, {"g1a": tpl_diff_h, "g1b": prose_only_h}, pairs, []), "")

            # 2) archive_readme must not stamp ★ on relay_screened mini-batch candidate
            view_relay = {
                "run_id": "evo:r1", "suite": {"train": ["t1", "t2", "t3", "t4"]},
                "rounds": [{
                    "generation": 1, "finished": True, "incumbent": inc.digest, "candidates": [],
                    "relay_stages": [{
                        "stage": 1,
                        "candidates": [{"name": "r1a", "label": "g1r1a", "digest": tpl_diff_h.digest}],
                        "ranking": [{
                            "name": "r1a", "mean_delta": 0.01,
                            "task_deltas": [{"task": "t1", "delta": 0.01}, {"task": "t2", "delta": 0.01}],
                        }],
                    }],
                }],
            }
            readme = archive_readme(view_relay, {"g1r1a": tpl_diff_h}, incumbent=inc.digest)
            row_line = next((ln for ln in readme.splitlines() if "`g1r1a/`" in ln), "")
            self.assertTrue(row_line)
            self.assertNotIn("★", row_line)

            # 3) shared_judged eviction cap & Limits key separation
            shared: dict = {("dummy", i): {} for i in range(MAX_SHARED_JUDGED)}
            ws = root / "sess_cache"
            (ws / "work" / "candidates" / "a").mkdir(parents=True)
            tools_a = EvolverTools(
                root=ws, incumbent=inc, names=("a",), tag="c", smoke=bench, runtime=object(),
                limits=Limits(fit_seconds=60.0), forbidden=(), deadline=clock.now() + 600,
                usage=dict, event=lambda *_: None, generation=1, shared_judged=shared,
            )
            tools_b = EvolverTools(
                root=ws, incumbent=inc, names=("a",), tag="c", smoke=bench, runtime=object(),
                limits=Limits(fit_seconds=120.0), forbidden=(), deadline=clock.now() + 600,
                usage=dict, event=lambda *_: None, generation=1, shared_judged=shared,
            )
            ev = Evaluation(Genome("g"), stg, stg.baseline.copy(), np.zeros(len(stg.cells), dtype=int))
            rep = report_of(bench, ev, Run(np.empty(0), "ok", [], 0.01, 0.02, ""))
            with patch("ecogym.evolution.evolver.judge_program", return_value=(rep, ev)) as mock_j:
                tools_a._judge_template(inc.root / "template", ws / "c1")
                self.assertEqual(mock_j.call_count, 1)
                self.assertEqual(len(shared), MAX_SHARED_JUDGED)
                # Different Limits must miss cache and re-judge!
                tools_b._judge_template(inc.root / "template", ws / "c2")
                self.assertEqual(mock_j.call_count, 2)
                self.assertEqual(len(shared), MAX_SHARED_JUDGED)

            # 4) Cancelled final-gen fast-track probe cleans up fast-* dir & _evaluations
            suite = SimpleNamespace_suite(bench.task)
            ledger_path = root / "cancel_probe.sqlite3"
            cfg = EvolveConfig(suite=suite.id, generations=2, repeats=1, concurrency=1, auto_fast_track=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, ledger_path)
            evo.benches = {bench.task.id: bench}
            with Ledger(ledger_path) as ledger:
                ledger.append("evo:cp", "evolve_started", {
                    "seed": {"digest": inc.digest}, "suite": {"digest": suite.digest}, "config": cfg.to_dict(),
                })
                r1_eps = [{
                    "episode": "ep:p0", "task": bench.task.id, "harness": inc.digest, "role": "incumbent",
                    "replicate": 0, "status": "finished", "score": 0.5, "scored_start": True,
                    "score_status": "ok", "predictions": "scored.npz",
                } for _ in range(8)]
                ledger.append("evo:cp", "round_started", {"generation": 1, "incumbent": inc.digest})
                ledger.append("evo:cp", "episodes_finished", {"generation": 1, "episodes": r1_eps})
                ledger.append("evo:cp", "round_finished", {
                    "generation": 1, "incumbent": inc.digest, "outcome": "kept",
                })

            calls = {"n": 0}

            def cancelling_judge(b, program_dir, stage_name, runtime, **kwargs):
                del program_dir, stage_name, runtime, kwargs
                calls["n"] += 1
                if calls["n"] >= 2:
                    raise Cancelled("stopped mid-probe")
                s = b.stage(SCORED_STAGE)
                e = Evaluation(Genome("g"), s, s.baseline.copy(), np.zeros(len(s.cells), dtype=int))
                return report_of(b, e, Run(np.empty(0), "ok", [], 0.01, 0.02, "")), e

            with (
                patch("ecogym.evolution.loop.discover_runtime", return_value=object()),
                patch("ecogym.evolution.loop.judge_program", side_effect=cancelling_judge),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(
                    evo,
                    "_propose",
                    return_value=[
                        {"name": "a", "digest": tpl_diff_h.digest, "harness": tpl_diff_h, "template_only": True}
                    ],
                ),
            ):
                v = evo.view("evo:cp")
                with self.assertRaises(Cancelled):
                    evo._round("evo:cp", v, evo.state(v))
            self.assertFalse(any(k.startswith("fast:") for k in evo._evaluations))
            self.assertEqual(list((root / "home" / "trajectories").glob("fast-*")), [])

            # 5) Gateway enforces stream_call_timeout independently of call_timeout
            class SlowSSE(http.server.BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def do_POST(self) -> None:
                    self.close_connection = True
                    chunks = [f'data: {{"i":{i},"p":"{"x" * 100}"}}\n\n'.encode() for i in range(8)]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(sum(len(c) for c in chunks)))
                    self.end_headers()
                    for c in chunks:
                        try:
                            self.wfile.write(c)
                            self.wfile.flush()
                        except OSError:
                            break
                        time.sleep(0.08)

                def log_message(self, *_args: object) -> None:
                    return

            srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), SlowSSE)
            srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
            srv_thread.start()
            try:
                log_path = root / "gw_calls.jsonl"
                gw = Gateway(
                    key=None, token="tok", log_path=log_path,
                    routes={"fake": (f"http://127.0.0.1:{srv.server_address[1]}", "k", {})},
                    call_timeout=180.0, stream_call_timeout=0.20,
                )
                gw.start()
                try:
                    req = urllib.request.Request(
                        f"{gw.route_url('fake')}/chat/completions",
                        data=b'{"model":"m","stream":true}',
                        headers={"Authorization": "Bearer tok", "Content-Type": "application/json"},
                    )
                    aborted = False
                    try:
                        with urllib.request.urlopen(req, timeout=5) as resp:
                            resp.read()
                    except Exception:
                        aborted = True
                    self.assertTrue(aborted, "Expected Gateway to abort SSE exceeding stream_call_timeout")
                finally:
                    gw.close()
                rec_lines = log_path.read_text("utf-8").splitlines()
                self.assertTrue(any("single streaming LLM call exceeded" in ln for ln in rec_lines))
            finally:
                srv.shutdown()
                srv.server_close()

    def test_review2_service_resume_stopped_with_evolver_models_ring(self) -> None:
        """Service.resume_stopped waits until every model in evolver_models answers, then resumes cleanly."""

        from ecogym.service import Service

        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"ECOGYM_HOME": str(Path(tmp) / "home")}):
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            inc = store(_make_harness(root / "inc", name="inc"))
            cfg = EvolveConfig(
                suite="smoke",
                generations=3,
                model="deepseek-v4-flash",
                evolver_model="deepseek-v4-pro",
                evolver_models=("deepseek-reasoner",),
                auto_resume=True,
            )
            with Ledger(ledger_path) as ledger:
                ledger.append("evo:ring1", "evolve_started", {
                    "label": "ring-test",
                    "config": cfg.to_dict(),
                    "suite": {"id": "smoke", "title": "Smoke", "digest": "d", "train": ["t1"], "holdout_tasks": 0},
                    "seed": {"digest": inc.digest, "name": "inc", "summary": "inc"},
                })
                ledger.append("evo:ring1", "evolve_failed", {
                    "error": "ServiceDown: ring model outage", "reason": "service_down",
                })

            svc = Service(ledger_path)
            try:
                # 1) Secondary rotation model still down -> waits for it and does NOT resume yet!
                def answers_down(ref: str):
                    if "deepseek-reasoner" in ref:
                        return ("down", "503")
                    return ("ok", "")

                with patch("ecogym.episodes.providers.answers", side_effect=answers_down):
                    res1 = svc.resume_stopped(dry=True)
                self.assertEqual(len(res1), 1)
                self.assertFalse(res1[0]["resumed"])
                self.assertTrue(any("deepseek-reasoner" in m for m in res1[0].get("waiting_for", [])))

                # 2) All models recover -> dry=False triggers _resume cleanly!
                with (
                    patch("ecogym.episodes.providers.answers", return_value=("ok", "")),
                    patch.object(svc, "_resume") as mock_resume,
                ):
                    res2 = svc.resume_stopped(dry=False)
                self.assertEqual(len(res2), 1)
                self.assertTrue(res2[0]["resumed"])
                mock_resume.assert_called_once()
            finally:
                svc.close()

    def test_review3_evolver_session_model_logging_and_finite_helpers(self) -> None:
        """End-to-end tests for:
        1) process.evolver_session surfaces session['model'] (standard round, relay stage, and legacy None).
        2) Evolution._run_evolver_session records 'model' on evolver_finished across interrupted, AgentCrashed,
           unexpected Exception, and early-abort/infra_failed rerun paths (with and without relay_stage).
        3) kernel.canonical.finite_float / is_finite reject booleans, NaN, inf, strings, and accept numpy scalars.
        """

        from ecogym.episodes.agent import AgentCrashed, Cancelled
        from ecogym.evolution.lifecycle import HostFailure
        from ecogym.evolution.loop import Snapshot
        from ecogym.evolution.process import evolver_session
        from ecogym.kernel.canonical import finite_float, is_finite

        # 1) finite_float / is_finite edge cases
        self.assertEqual(finite_float(3), 3.0)
        self.assertEqual(finite_float(np.float32(1.25)), 1.25)
        self.assertEqual(finite_float(np.int64(7)), 7.0)
        self.assertEqual(finite_float(0.123456, 4), 0.1235)
        for bad in (True, False, np.bool_(True), None, "1.0", float("nan"), float("inf"), float("-inf")):
            self.assertIsNone(finite_float(bad), msg=f"expected None for {bad!r}")
            self.assertFalse(is_finite(bad), msg=f"expected False for {bad!r}")

        # 2) process.evolver_session returns session["model"] for standard, relay stage, and legacy None
        view = {
            "run_id": "evo:m1",
            "rounds": [
                {
                    "generation": 1,
                    "incumbent": "aaaa11112222",
                    "started_at": "2026-12-03T00:00:00Z",
                    "notes": [],
                    "candidates": [],
                    "evolver": {
                        "status": "finished",
                        "model": "deepseek-reasoner",
                        "seconds": 42.0,
                        "tokens": 12000,
                        "llm_calls": 5,
                    },
                    "relay_stages": [
                        {
                            "stage": 2,
                            "total_stages": 2,
                            "tasks": ["t1"],
                            "candidates": [],
                            "evolver": {
                                "status": "finished",
                                "model": "anthropic/claude-sonnet",
                                "seconds": 30.0,
                                "tokens": 9000,
                                "llm_calls": 4,
                            },
                        }
                    ],
                },
                {
                    "generation": 2,
                    "incumbent": "aaaa11112222",
                    "started_at": "2026-12-03T01:00:00Z",
                    "notes": [],
                    "candidates": [],
                    "evolver": {
                        "status": "finished",
                        "seconds": 25.0,
                        "tokens": 5000,
                        "llm_calls": 2,
                    },
                },
            ],
        }
        sess1 = evolver_session(view, 1, steps=False)
        assert sess1 is not None
        self.assertEqual(sess1["session"]["model"], "deepseek-reasoner")
        sess1_s2 = evolver_session(view, 1, steps=False, stage=2)
        assert sess1_s2 is not None
        self.assertEqual(sess1_s2["session"]["model"], "anthropic/claude-sonnet")
        sess2_legacy = evolver_session(view, 2, steps=False)
        assert sess2_legacy is not None
        self.assertIsNone(sess2_legacy["session"]["model"])

        # 3) _run_evolver_session logs "model" consistently on interrupted / error / crash / rerun events
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            bench = synthetic_bench()
            suite = SimpleNamespace_suite(bench.task)
            inc = _make_harness(root / "inc", name="inc")
            cfg = EvolveConfig(
                suite=suite.id, generations=3, repeats=1, concurrency=1,
                evolver_model="deepseek-v4-pro", evolver_models=("deepseek-reasoner",),
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, ledger_path)
            evo.benches = {bench.task.id: bench}
            snap = Snapshot(until=0, guidance={bench.task.id: None})
            base_view = {"run_id": "evo:logm", "seed": {"digest": inc.digest}, "rounds": []}
            settings = EvolverSettings(minutes=10.0, tokens=100_000, model="deepseek-reasoner", candidates=1)

            # a) Interrupted with attached Session
            cancel_err = Cancelled("user stop")
            cancel_err.session = Session("interrupted", 0, False, 5.0, 100, 100, 1, 1, 0, 0, "", {}, {})
            with patch("ecogym.evolution.loop.run_evolver", side_effect=cancel_err), self.assertRaises(Cancelled):
                evo._run_evolver_session("evo:logm", 1, inc, base_view, snap, settings=settings, relay_stage=2)

            # b) AgentCrashed twice -> logs rerun=True then HostFailure
            crash_sess = Session("error", 1, False, 2.0, 0, 0, 0, 0, 0, 0, "", {}, {})
            crash_err = AgentCrashed("boom", session=crash_sess)
            with patch("ecogym.evolution.loop.run_evolver", side_effect=crash_err), self.assertRaises(HostFailure):
                evo._run_evolver_session("evo:logm", 2, inc, base_view, snap, settings=settings)

            # c) Generic RuntimeError
            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=RuntimeError("unexpected")),
                self.assertRaises(RuntimeError),
            ):
                evo._run_evolver_session("evo:logm", 3, inc, base_view, snap, settings=settings)

            # d) Early abort rerun -> then clean outcome
            early_out = {
                "session": {
                    "status": "finished", "seconds": 12.0, "tokens": 500, "metered_tokens": 500,
                    "llm_calls": 1, "answered_calls": 0, "failed_calls": 1, "upstream_error": "503",
                    "stalled_seconds": 0.0, "final_text": "",
                },
                "candidates": [],
            }
            good_out = {
                "session": {
                    "status": "finished", "seconds": 30.0, "tokens": 2000, "metered_tokens": 2000,
                    "llm_calls": 3, "answered_calls": 3, "failed_calls": 0, "stalled_seconds": 0.0,
                    "final_text": "ok",
                },
                "candidates": [{"name": "a", "status": "proposed"}],
            }
            with patch("ecogym.evolution.loop.run_evolver", side_effect=[early_out, good_out]):
                got = evo._run_evolver_session("evo:logm", 4, inc, base_view, snap, settings=settings)
            self.assertEqual(got, good_out)

            with Ledger(ledger_path) as ledger:
                ev_logs = [e.body for e in ledger.events("evo:logm") if e.kind == "evolver_finished"]
            # 1 interrupted + 2 AgentCrashed + 1 RuntimeError + 1 early_abort rerun = 5 logged events
            self.assertEqual(len(ev_logs), 5)
            for item in ev_logs:
                self.assertEqual(item.get("model"), "deepseek-reasoner", msg=item)
            self.assertEqual(ev_logs[0].get("status"), "interrupted")
            self.assertEqual(ev_logs[0].get("relay_stage"), 2)
            self.assertTrue(ev_logs[1].get("rerun"))
            self.assertTrue(ev_logs[4].get("rerun"))

    def test_review2_client_js_runtime_schema_verdict_and_config_card(self) -> None:
        """Execute client.js in Node.js VM to verify runFacts, verdict, ConfigCard, NewEvolutionForm (SAVED_SCHEMA=2
        & evolver_models), EvolverPage (session.model), and EvolverStep."""

        import shutil
        import subprocess

        node = shutil.which("node")
        if not node:
            self.skipTest("node not available on PATH")
        client_js = Path(__file__).resolve().parents[2] / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"
        script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const src = fs.readFileSync(process.argv[1], "utf8");
const storage = new Map();
const localStorage = {
  getItem: (k) => (storage.has(k) ? storage.get(k) : null),
  setItem: (k, v) => storage.set(k, String(v)),
  removeItem: (k) => storage.delete(k),
};
let stateIdx = 0, states = [], refIdx = 0, refs = [], runEffects = false, pendingEffects = [];
const resetHooks = () => { stateIdx = 0; states = []; refIdx = 0; refs = []; pendingEffects = []; };
const rerenderReset = () => { stateIdx = 0; refIdx = 0; pendingEffects = []; };
const React = {
  Fragment: Symbol("Fragment"), Component: class {},
  createElement: (type, props, ...children) => ({ type, props: props || {}, children: children.flat() }),
  useState: (init) => {
    const idx = stateIdx++;
    if (!(idx in states)) states[idx] = typeof init === "function" ? init() : init;
    return [states[idx], (v) => { states[idx] = typeof v === "function" ? v(states[idx]) : v; }];
  },
  useEffect: (fn) => { if (runEffects) pendingEffects.push(fn); },
  useMemo: (fn) => fn(),
  useRef: (v) => {
    const idx = refIdx++;
    if (!(idx in refs)) refs[idx] = { current: v };
    return refs[idx];
  },
  useCallback: (fn) => fn,
};
const apiCalls = [];
let mockFetchHandler = null;
let loadedDef = null;
const sandbox = {
  window: {
    __ModuleLoader__: { load: (def) => { loadedDef = def; } },
    location: { search: "", pathname: "/", origin: "http://127.0.0.1:8765" },
    history: { pushState: () => {}, replaceState: () => {} },
    addEventListener: () => {}, removeEventListener: () => {}, localStorage,
  },
  document: {
    hidden: false,
    createElement: () => ({ style: {}, dataset: {}, setAttribute: () => {}, appendChild: () => {}, textContent: "" }),
    head: { appendChild: () => {}, append: () => {} },
    getElementById: () => null, querySelector: () => null, title: "",
    addEventListener: () => {}, removeEventListener: () => {},
  },
  localStorage, URLSearchParams,
  fetch: async (url, opts) => {
    apiCalls.push({ url, opts });
    if (mockFetchHandler) return mockFetchHandler(url, opts);
    return {
      ok: true, status: 201,
      headers: { get: () => "application/json" },
      json: async () => ({ run_id: "evo:t" }),
      text: async () => "{\"run_id\":\"evo:t\"}",
    };
  },
  console, setTimeout, clearTimeout, setInterval, clearInterval,
  Date, Math, Number, String, Boolean, Object, Array, Set, Map, JSON, RegExp, Promise, Error, Intl, Symbol,
};
sandbox.globalThis = sandbox; sandbox.self = sandbox.window;
const instrumented = src.replace(
  "return module.exports;",
  "exports.__test = { runFacts, verdict, ConfigCard, NewEvolutionForm, "
    + "EvolverPage, EvolverStep, RelayStagesStep, SAVED }; return module.exports;"
);
vm.runInNewContext(instrumented, sandbox);
const exp = loadedDef.factory((id) => (id === "react" ? React : {})).__test;
const renderText = (node) => {
  if (node == null || typeof node === "boolean") return "";
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(renderText).join("");
  if (typeof node.type === "function") return renderText(node.type({ ...node.props, children: node.children }));
  return (node.children || []).map(renderText).join("");
};
const findNode = (node, pred) => {
  if (!node || typeof node !== "object") return null;
  if (Array.isArray(node)) {
    for (const item of node) { const hit = findNode(item, pred); if (hit) return hit; }
    return null;
  }
  if (pred(node)) return node;
  return findNode(node.children || [], pred);
};

(async () => {
  const facts = exp.runFacts({
    status: "finished", started_at: "2026-12-03T00:00:00Z", finished_at: "2026-12-03T05:00:00Z",
    config: { generations: 3 }, adoptions: [{}], result: { seconds: 3600, wall_seconds: 18000 },
    spent: { tokens: 1200000, episodes: { attempts: 12 }, verification: { attempts: 0 } },
    rounds: [
      { generation: 0, finished: true, episodes: [{ episode: "ep:1", status: "finished", fast_track: false }] },
      { generation: 1, finished: true, episodes: [{ episode: "fast:1", status: "finished", fast_track: true }] },
    ],
  }).join(" | ");
  assert(facts.includes("1 个回合进入比较"), facts);
  assert(facts.includes("另 1 次模板直评"), facts);
  assert(facts.includes("含中断挂起总跨度"), facts);

  const vAbove = renderText(exp.verdict(
    { adopted: true, reason: "pareto_improvement", delta: 0.008, interval: [-0.001, 0.015], tasks: [{ delta: 0.01 }] },
    { min_delta: 0.005 }
  ));
  assert(vAbove.includes("0.0005") && vAbove.includes("包含 0 也采纳"), vAbove);

  const vBelow = renderText(exp.verdict(
    { adopted: true, reason: "pareto_improvement", delta: 0.002, interval: [0.0005, 0.004], tasks: [{ delta: 0.002 }] },
    { min_delta: 0.005 }
  ));
  assert(vBelow.includes("0.002") && vBelow.includes("平台期严格帕累托改进"), vBelow);

  const cfgTxt = renderText(exp.ConfigCard({
    view: {
      config: {
        generations: 4, candidates: 2, repeats: 2, minutes: 10, tokens: 3000000,
        model: "deepseek-v4-flash", evolver_model: "deepseek-v4-pro",
        evolver_models: ["deepseek-reasoner", "anthropic/claude-sonnet"],
        evolver_minutes: 30, evolver_tokens: 4000000, concurrency: 4, retries: 1,
        method_research: "autonomous", local_selection: "walk_forward/1",
      },
      seed: { digest: "abcdef1234567890", name: "seed" },
      suite: { id: "s1", title: "S1", train: ["t1"] },
    },
  }));
  assert(cfgTxt.includes("轮换：deepseek-reasoner、anthropic/claude-sonnet"), cfgTxt);

  const catalog = {
    suites: [{
      id: "greenhouse.wide.climate@2", title: "GH", train: ["t1", "t2"], holdout_tasks: 1,
      repeats: 2, recommended: true, gates: { min_delta: 0.005, confidence: 0.9, task_cap: 0.03 },
    }],
    evolve_defaults: {
      harness: "seed", generations: 3, candidates: 1, repeats: 2, minutes: 45, tokens: 5000000,
      model: null, evolver_minutes: 60, evolver_tokens: 6000000, evolver_model: "deepseek-v4-pro",
      evolver_models: [], concurrency: 4, retries: 1, outage_minutes: 120, auto_resume: true,
      check_adoptions: false, method_research: "autonomous", local_selection: "walk_forward/1",
      template_fast_track: false, auto_fast_track: true, early_prune: false, use_prior_runs: false,
      relay_stages: 1, relay_batch: 0, relay_candidates: 0,
      connect_timeout: 30, upstream_timeout: 180, stream_timeout: 180, call_timeout: 300,
      stream_call_timeout: 1200, wrap_up_grace: 180, stall_compensation_seconds: 900,
      fit_seconds: 600, forecast_seconds: 60, total_seconds: 1800,
    },
    models: { providers: [] },
  };
  localStorage.setItem(exp.SAVED, JSON.stringify({
    _schema: 2, harness: "latest", use_prior_runs: true, local_selection: "single_window/1", generations: 5,
    minutes: 10, evolver_minutes: 20, tokens: 3000000, evolver_tokens: 4000000,
  }));
  resetHooks();
  let tree = exp.NewEvolutionForm({ go: () => {}, catalog });
  const formVals = states.find((s) => s && typeof s === "object" && "harness" in s);
  assert.strictEqual(formVals.harness, "seed");
  assert.strictEqual(formVals.use_prior_runs, false);
  assert.strictEqual(formVals.local_selection, "walk_forward/1");
  assert.strictEqual(formVals.generations, 3);
  assert.strictEqual(formVals.minutes, 45);
  assert.strictEqual(formVals.evolver_minutes, 60);
  assert.strictEqual(formVals.stream_timeout, 180);
  assert.strictEqual(formVals.fit_seconds, 600);
  assert.strictEqual(formVals.tokens, 5000000);
  assert.strictEqual(formVals.evolver_tokens, 6000000);
  assert.strictEqual(formVals.evolver_models, "");
  await tree.props.onSubmit({ preventDefault: () => {} });
  const sent0 = JSON.parse(apiCalls[0].opts.body);
  assert.strictEqual(sent0.harness, "seed");
  assert.strictEqual(sent0.use_prior_runs, false);
  assert.strictEqual(sent0.minutes, 45);
  assert.strictEqual(sent0.evolver_minutes, 60);
  assert.strictEqual(sent0.stream_timeout, 180);
  assert.strictEqual(sent0.fit_seconds, 600);
  assert.strictEqual(sent0.evolver_models, undefined);
  const stored0 = JSON.parse(localStorage.getItem(exp.SAVED));
  assert.strictEqual(stored0._schema, 6);

  // Fill evolver_models (ASCII + Chinese comma + whitespace), submit, verify payload & localStorage persistence.
  resetHooks();
  tree = exp.NewEvolutionForm({ go: () => {}, catalog });
  const ringInput = findNode(tree, (n) => n.type === "input" && n.props?.name === "evolver_models");
  assert(ringInput, "Expected evolver_models input in NewEvolutionForm");
  ringInput.props.onChange({ target: { value: " deepseek-reasoner ， anthropic/claude-sonnet , " } });
  rerenderReset();
  tree = exp.NewEvolutionForm({ go: () => {}, catalog });
  await tree.props.onSubmit({ preventDefault: () => {} });
  const sent1 = JSON.parse(apiCalls[1].opts.body);
  assert.deepStrictEqual(sent1.evolver_models, ["deepseek-reasoner", "anthropic/claude-sonnet"]);
  const stored1 = JSON.parse(localStorage.getItem(exp.SAVED));
  assert.strictEqual(stored1._schema, 6);
  assert.deepStrictEqual(stored1.evolver_models, ["deepseek-reasoner", "anthropic/claude-sonnet"]);

  // Reloading NewEvolutionForm restores evolver_models into comma-separated input string; clearing omits it.
  resetHooks();
  tree = exp.NewEvolutionForm({ go: () => {}, catalog });
  const restoredInput = findNode(tree, (n) => n.type === "input" && n.props?.name === "evolver_models");
  assert.strictEqual(restoredInput.props.value, "deepseek-reasoner, anthropic/claude-sonnet");
  restoredInput.props.onChange({ target: { value: "   " } });
  rerenderReset();
  tree = exp.NewEvolutionForm({ go: () => {}, catalog });
  await tree.props.onSubmit({ preventDefault: () => {} });
  const sent2 = JSON.parse(apiCalls[2].opts.body);
  assert.strictEqual(sent2.evolver_models, undefined);
  assert.strictEqual(JSON.parse(localStorage.getItem(exp.SAVED)).evolver_models, undefined);

  // EvolverPage renders session.model when present and omits it cleanly on legacy sessions (model: null).
  const makeSessionPayload = (modelVal) => ({
    run_id: "evo:t", generation: 2, incumbent: "abcdef1234567890", started_at: "2026-12-03T00:00:00Z",
    session: { status: "finished", model: modelVal, seconds: 42, tokens: 12000, llm_calls: 5 },
    turns: 3, reads: [], timeline: [], candidates: [], final_text: "", notes: [], threads: [],
  });
  for (const [modelVal, expectShown] of [["deepseek-reasoner", true], [null, false]]) {
    mockFetchHandler = async () => ({
      ok: true, status: 200,
      headers: { get: () => "application/json" },
      text: async () => JSON.stringify(makeSessionPayload(modelVal)),
    });
    resetHooks();
    runEffects = true;
    exp.EvolverPage({ id: "evo:t|2", go: () => {}, catalog });
    const cleanups = pendingEffects.map((fn) => fn());
    await new Promise((r) => setTimeout(r, 0));
    runEffects = false;
    rerenderReset();
    const pageTree = exp.EvolverPage({ id: "evo:t|2", go: () => {}, catalog });
    const pageText = renderText(pageTree);
    for (const c of cleanups) { if (typeof c === "function") c(); }
    if (expectShown) {
      assert(pageText.includes("模型deepseek-reasoner"), pageText);
    } else {
      assert(!pageText.includes("模型null") && !pageText.includes("模型undefined"), pageText);
    }
  }

  // EvolverStep shows rotated evolver.model on the run page.
  resetHooks();
  const stepText = renderText(exp.EvolverStep({
    view: { run_id: "evo:t", active: false },
    round: {
      generation: 2, finished: true, notes: [],
      evolver: { status: "finished", model: "deepseek-reasoner", seconds: 60, tokens: 8000, llm_calls: 4 },
    },
    go: () => {},
  }));
  assert(stepText.includes("deepseek-reasoner"), stepText);

  // RelayStagesStep shows rotated st.evolver.model and omits it cleanly when absent.
  resetHooks();
  const relayText = renderText(exp.RelayStagesStep({
    view: { run_id: "evo:t" },
    round: {
      generation: 2, incumbent: "abcdef1234567890",
      relay_stages: [
        {
          stage: 1, total_stages: 2, tasks: ["t1"], finished: true,
          evolver: { model: "deepseek-reasoner" }, ranking: [],
        },
        { stage: 2, total_stages: 2, tasks: ["t2"], finished: true, evolver: {}, ranking: [] },
      ],
    },
    index: 0, catalog, go: () => {}, back: {},
  }));
  assert(relayText.includes("评审模型：deepseek-reasoner"), relayText);
  assert(!relayText.includes("评审模型：undefined") && !relayText.includes("评审模型：null"), relayText);

  // runFacts fallback (without view.spent) must NOT double-count round.evolver on top of round.relay_evolvers.
  const s1 = { status: "finished", relay_stage: 1, tokens: 100000 };
  const s2 = { status: "finished", relay_stage: 2, tokens: 200000 };
  const relayFacts = exp.runFacts({
    status: "finished", started_at: "2026-12-03T00:00:00Z", finished_at: "2026-12-03T01:00:00Z",
    config: { generations: 1 }, adoptions: [],
    rounds: [{
      generation: 1, finished: true, episodes: [],
      relay_stages: [{ stage: 1, evolver: s1, episodes: [] }, { stage: 2, evolver: s2, episodes: [] }],
      relay_evolvers: [s1, s2], evolver: { ...s2 },
    }],
  }).join(" | ");
  assert(relayFacts.includes("300K token"), relayFacts);
  assert(!relayFacts.includes("500K token"), relayFacts);

  // resetDefaults preserves evolver_models alongside model/evolver_model, and submit handles stale defaults lacking it.
  mockFetchHandler = null;
  const staleCatalog = {
    ...catalog,
    evolve_defaults: Object.fromEntries(
      Object.entries(catalog.evolve_defaults).filter(([k]) => k !== "evolver_models")
    ),
  };
  localStorage.removeItem(exp.SAVED);
  resetHooks();
  tree = exp.NewEvolutionForm({ go: () => {}, catalog: staleCatalog });
  const staleRing = findNode(tree, (n) => n.type === "input" && n.props?.name === "evolver_models");
  staleRing.props.onChange({ target: { value: "deepseek-reasoner，deepseek-reasoner, anthropic/claude-sonnet" } });
  rerenderReset();
  tree = exp.NewEvolutionForm({ go: () => {}, catalog: staleCatalog });
  const resetBtn = findNode(tree, (n) => n.props?.onClick && renderText(n).includes("恢复推荐默认"));
  assert(resetBtn, "Expected 恢复推荐默认 button");
  resetBtn.props.onClick();
  rerenderReset();
  tree = exp.NewEvolutionForm({ go: () => {}, catalog: staleCatalog });
  const afterReset = findNode(tree, (n) => n.type === "input" && n.props?.name === "evolver_models");
  assert.strictEqual(afterReset.props.value, "deepseek-reasoner，deepseek-reasoner, anthropic/claude-sonnet");
  await tree.props.onSubmit({ preventDefault: () => {} });
  const sent3 = JSON.parse(apiCalls[apiCalls.length - 1].opts.body);
  assert.deepStrictEqual(sent3.evolver_models, ["deepseek-reasoner", "anthropic/claude-sonnet"]);
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
        proc = subprocess.run([node, "-e", script, str(client_js)], capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")

    def test_review4_evidence_relay_ranking_fold_dedup_and_scalar_collect(self) -> None:
        """Regression tests for:
        1) evidence.archive() & prior_runs() display real relay ranking keys (mean_delta / mean_score) accurately.
        2) evidence.write_evidence(..., prior=None) invokes related_runs only once (no duplicate full-ledger scan).
        3) fold.evolver_sessions() avoids double-counting relay_evolvers[-1] even after JSON round-trip.
        4) EvolverTools.collect() does not falsely reject a valid scalar_only candidate c when an earlier
           scalar_only candidate b is eliminated as a duplicate of structural candidate a.
        5) parse_model_ring / EvolveConfig splits Chinese commas, deduplicates, and rejects non-str / bytes items.
        """

        from ecogym.episodes.judge import Run, report_of
        from ecogym.evolution.evidence import archive, prior_runs
        from ecogym.evolution.fold import evolver_sessions
        from ecogym.evolution.loop import parse_model_ring
        from ecogym.evolution.relay import rank_stage_candidates
        from ecogym.harness import behavior_digest

        # 1) Real relay ranking keys (mean_delta, mean_score) in archive() and prior_runs()
        t1 = synthetic_task(id="t1")
        cands = [{"name": "r1a", "label": "g1r1a", "digest": "aaaa11112222", "summary": "try cross-target"}]
        entries = [
            {"role": "incumbent", "task": "t1", "status": "finished", "score": 0.20, "score_status": "ok"},
            {"role": "candidate", "candidate": "r1a", "task": "t1", "status": "finished", "score": 0.215,
             "score_status": "ok"},
        ]
        ranked = rank_stage_candidates(cands, entries, [t1])
        relay_view = {
            "run_id": "evo:rel1", "status": "finished", "started_at": "2026-12-03T00:00:00Z",
            "suite": {"id": "s", "train": ["t1"]}, "seed": {"digest": "000011112222", "name": "seed"},
            "adoptions": [], "notes": [],
            "rounds": [{
                "generation": 1, "incumbent": "000011112222", "finished": True, "candidates": [], "notes": [],
                "relay_stages": [{"stage": 1, "candidates": cands, "ranking": ranked}],
                "relay_evolvers": [
                    {"status": "finished", "relay_stage": 1, "tokens": 1000},
                    {"status": "finished", "relay_stage": 2, "tokens": 2000},
                ],
                "evolver": {"status": "finished", "relay_stage": 2, "tokens": 2000},
            }],
        }
        arch_md = archive(relay_view)
        self.assertIn("+0.0150", arch_md)
        self.assertIn("+0.2150", arch_md)
        prior_md = prior_runs(None, {"run_id": "evo:other", "suite": {"train": ["t1"]}}, runs=[relay_view])  # type: ignore[arg-type]
        self.assertIn("+0.0150", prior_md)

        # 2) fold.evolver_sessions() handles JSON-roundtripped views without double-counting relay_evolvers[-1]
        roundtripped = json.loads(json.dumps(relay_view))
        self.assertEqual(len(evolver_sessions(roundtripped)), 2)

        # 3) write_evidence(..., prior=None) calls related_runs only once
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with Ledger(root / "l.sqlite3") as ledger:
                cur_view = {
                    "run_id": "evo:cur", "config": {"method_research": "internal"},
                    "suite": {"id": "s", "train": ["t1"]}, "seed": {"digest": "h0", "name": "seed"},
                    "incumbent": "h0", "adoptions": [], "rounds": [],
                }
                with patch("ecogym.evolution.evidence.related_runs", return_value=[]) as mock_rel:
                    write_evidence(root / "ev", ledger=ledger, view=cur_view, tasks=["t1"], names={"h0": "seed"})
                self.assertEqual(mock_rel.call_count, 1)

        # 4) parse_model_ring / EvolveConfig strict parsing & Chinese comma parity
        self.assertEqual(
            parse_model_ring("deepseek-reasoner，deepseek-reasoner, deepseek-v4-flash , "),
            ("deepseek-reasoner", "deepseek-v4-flash"),
        )
        cfg_zh = EvolveConfig(suite="smoke", evolver_models="deepseek-reasoner，deepseek-v4-flash")
        self.assertEqual(cfg_zh.evolver_models, ("deepseek-reasoner", "deepseek-v4-flash"))
        for bad in ([None], [123], [True], b"abc", {"a": 1}):
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad!r}"):
                EvolveConfig(suite="smoke", evolver_models=bad)  # type: ignore[arg-type]

        # 5) EvolverTools.collect() does not falsely kill scalar_only c when scalar_only b is eliminated as duplicate
        bench = synthetic_bench()
        stg = bench.stage(LOCAL_STAGE)

        def fake_judge(b, program_dir, stage_name, runtime, **kwargs):
            del stage_name, runtime, kwargs
            src = (Path(program_dir) / "predictor.py").read_text("utf-8")
            scale = 0.7 if "0.35" in src else (0.6 if ("STRUCT_A" in src or "0.25" in src) else 0.1)
            pred = stg.baseline + scale * (stg.observed - stg.baseline)
            ev = Evaluation(Genome(f"s{scale}"), stg, pred, np.zeros(len(stg.cells), dtype=int))
            return report_of(b, ev, Run(np.empty(0), "ok", [], 0.01, 0.02, "")), ev

        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"ECOGYM_HOME": str(Path(tmp) / "home")}):
            root = Path(tmp)
            inc = store(_make_harness(root / "inc", name="inc", predictor="SCALE = 0.1\nclass Predictor: pass\n"))
            ws = root / "sess"
            for cname in ("a", "b", "c"):
                (ws / "work" / "candidates" / cname).mkdir(parents=True)
            (ws / "work" / "proposals").mkdir(parents=True)
            tools = EvolverTools(
                root=ws, incumbent=inc, names=("a", "b", "c"), tag="r4", smoke=bench, runtime=object(),
                limits=Limits(), forbidden=(), deadline=clock.now() + 600, usage=dict, event=lambda *_: None,
                generation=3, known={behavior_digest(inc): "在任版本"}, stagnant_rounds=2,
                local_selection=WALK_FORWARD_SELECTION,
            )
            for cname in ("a", "b", "c"):
                tools.reset_candidate(cname, "incumbent")
            (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                "SCALE = 0.1\nSTRUCT_A = True\ndef extra(): return 1\nclass Predictor: pass\n", encoding="utf-8"
            )
            (ws / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                "SCALE = 0.25\nclass Predictor: pass\n", encoding="utf-8"
            )
            (ws / "work" / "candidates" / "c" / "template" / "predictor.py").write_text(
                "SCALE = 0.35\nclass Predictor: pass\n", encoding="utf-8"
            )
            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                collected = {r["name"]: r for r in tools.collect()}
            self.assertTrue(collected["a"]["ok"], msg=collected["a"])
            self.assertFalse(collected["b"]["ok"])
            self.assertEqual(collected["b"]["status"], "duplicate")
            self.assertTrue(collected["c"]["ok"], msg=collected["c"])

    def test_review4_http_service_evolver_models_and_session_model_roundtrip(self) -> None:
        """Real local ThreadingHTTPServer integration test for POST /api/evolutions (evolver_models valid & 400
        rejection) and GET /api/evolutions/{run}/evolver/{gen} (session.model)."""

        import threading
        import urllib.error
        import urllib.request

        from ecogym.service import Service, make_server

        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"ECOGYM_HOME": str(Path(tmp) / "home")}):
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            bench = synthetic_bench()
            suite = SimpleNamespace_suite(bench.task)
            inc = store(_make_harness(root / "inc", name="inc"))
            svc = Service(ledger_path)
            server = make_server(svc, "127.0.0.1", 0)
            base_url = f"http://127.0.0.1:{server.server_address[1]}"
            srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
            srv_thread.start()

            def http_call(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
                data = json.dumps(body).encode("utf-8") if body is not None else None
                headers = {"X-Ecogym": "1", "Content-Type": "application/json"} if body is not None else {}
                req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
                try:
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as err:
                    return err.code, json.loads(err.read().decode("utf-8"))

            try:
                status, cat = http_call("GET", "/api/catalog")
                self.assertEqual(status, 200)
                self.assertEqual(cat["evolve_defaults"]["evolver_models"], [])

                with (
                    patch("ecogym.task.suite.suite_spec", return_value=suite),
                    patch("ecogym.evolution.loop.suite_spec", return_value=suite),
                    patch("ecogym.evolution.loop.resolve", return_value=inc),
                    patch("ecogym.episodes.providers.check", side_effect=lambda ref: ref),
                    patch("ecogym.episodes.providers.probe", return_value="ok"),
                    patch.object(svc, "_launch"),
                ):
                    # Invalid evolver_models entries must return HTTP 400 and leave ledger untouched.
                    for bad_ring in ([None], [123], {"a": 1}):
                        code, payload = http_call("POST", "/api/evolutions", {
                            "suite": suite.id, "harness": inc.digest, "evolver_models": bad_ring,
                        })
                        self.assertEqual(code, 400, msg=f"bad_ring={bad_ring!r}, payload={payload}")

                    # Unknown provider fails providers.check with HTTP 400.
                    from ecogym.episodes.providers import ModelError
                    with patch("ecogym.episodes.providers.check", side_effect=ModelError("unknown provider")):
                        code, payload = http_call("POST", "/api/evolutions", {
                            "suite": suite.id, "harness": inc.digest, "evolver_models": ["no_such/m"],
                        })
                        self.assertEqual(code, 400, msg=payload)

                    with Ledger(ledger_path) as ledger:
                        self.assertEqual(ledger.runs(first="evolve_started"), [])

                    # Valid array + Chinese comma string + whitespace list all succeed with HTTP 201.
                    c1, r1 = http_call("POST", "/api/evolutions", {
                        "suite": suite.id, "harness": inc.digest, "evolver_model": "deepseek-v4-pro",
                        "evolver_models": ["deepseek-reasoner", "deepseek-reasoner", "deepseek-v4-flash"],
                    })
                    self.assertEqual(c1, 201, msg=r1)
                    c2, r2 = http_call("POST", "/api/evolutions", {
                        "suite": suite.id, "harness": inc.digest, "evolver_model": "deepseek-v4-pro",
                        "evolver_models": "deepseek-reasoner，deepseek-v4-flash",
                    })
                    self.assertEqual(c2, 201, msg=r2)
                    c3, r3 = http_call("POST", "/api/evolutions", {
                        "suite": suite.id, "harness": inc.digest, "evolver_model": "deepseek-v4-pro",
                        "evolver_models": ["  ", ""],
                    })
                    self.assertEqual(c3, 201, msg=r3)

                # Verify persisted config & GET /api/evolutions/{run}/evolver/{gen} (standard, relay stage, legacy)
                _, view1 = http_call("GET", f"/api/evolutions/{r1['run_id']}")
                self.assertEqual(view1["config"]["evolver_models"], ["deepseek-reasoner", "deepseek-v4-flash"])
                _, view2 = http_call("GET", f"/api/evolutions/{r2['run_id']}")
                self.assertEqual(view2["config"]["evolver_models"], ["deepseek-reasoner", "deepseek-v4-flash"])
                _, view3 = http_call("GET", f"/api/evolutions/{r3['run_id']}")
                self.assertEqual(view3["config"]["evolver_models"], [])

                with Ledger(ledger_path) as ledger:
                    ledger.append(r1["run_id"], "round_started", {"generation": 1, "incumbent": inc.digest})
                    ledger.append(r1["run_id"], "evolver_finished", {
                        "generation": 1, "relay_stage": 2, "model": "deepseek-reasoner",
                        "status": "finished", "seconds": 15.0, "tokens": 3000, "llm_calls": 2, "candidates": [],
                    })
                    ledger.append(r1["run_id"], "round_finished", {
                        "generation": 1, "incumbent": inc.digest, "outcome": "kept",
                    })
                    ledger.append(r1["run_id"], "round_started", {"generation": 2, "incumbent": inc.digest})
                    ledger.append(r1["run_id"], "evolver_finished", {
                        "generation": 2, "status": "finished", "seconds": 10.0, "tokens": 1000, "llm_calls": 1,
                        "candidates": [],
                    })
                    ledger.append(r1["run_id"], "round_finished", {
                        "generation": 2, "incumbent": inc.digest, "outcome": "kept",
                    })

                sc1, sess_s2 = http_call("GET", f"/api/evolutions/{r1['run_id']}/evolver/1?steps=0&stage=2")
                self.assertEqual(sc1, 200, msg=sess_s2)
                self.assertEqual(sess_s2["session"]["model"], "deepseek-reasoner")
                sc2, sess_legacy = http_call("GET", f"/api/evolutions/{r1['run_id']}/evolver/2?steps=0")
                self.assertEqual(sc2, 200, msg=sess_legacy)
                self.assertIsNone(sess_legacy["session"]["model"])
            finally:
                server.shutdown()
                server.server_close()
                svc.close()


def _mock_gw():
    from types import SimpleNamespace

    return SimpleNamespace(on_call=None, usage=dict)


def SimpleNamespace_suite(task):
    from types import SimpleNamespace

    return SimpleNamespace(
        id="smoke",
        title="Smoke",
        digest="s_dig",
        train=(task.id,),
        holdout=(),
        repeats=2,
        gates=SuiteGates(min_delta=0.005, confidence=0.90, task_cap=0.03, test="t"),
        tasks=lambda split: [task] if split == "train" else [],
    )


if __name__ == "__main__":
    unittest.main()
