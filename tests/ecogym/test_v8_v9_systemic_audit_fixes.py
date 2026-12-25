"""Regression tests for systemic evolution fixes from V8/V9 Colab runs (especially evo:de3b6808d394)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.judge import Limits
from ecogym.evaluation.harness import Evaluation, Genome
from ecogym.evolution.evolver import (
    PARADIGM_SWITCH_BREAKTHROUGH_GAIN,
    PARADIGM_SWITCH_MAX_ERR_CORR,
    EvolverTools,
    _dead_horizons,
    template_warnings,
)
from ecogym.evolution.experience import (
    VERDICT_CONFIRMED_MICRO_STEP,
    VERDICT_CONFIRMED_REGRESSION,
    VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
    VERDICT_TRADE_OFF_SPECIALIST,
    build_experience_artifacts,
    curate_round_deltas,
)
from ecogym.evolution.loop import (
    INCUMBENT_REUSE_MAX_AGE_ROUNDS,
    STOCHASTIC_INCUMBENT_REUSE_MAX_AGE,
    Evolution,
    EvolveConfig,
)
from ecogym.evolution.relay import (
    pick_stage_elites,
    pick_stage_leader,
    render_relay_brief,
    select_finalists,
)
from ecogym.harness import seed
from ecogym.kernel import clock

from .helpers import synthetic_bench, synthetic_frame, synthetic_task


def _fake_harness(name: str, digest: str) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        digest=digest,
        summary=f"summary {name}",
        agent=SimpleNamespace(model="deepseek-chat"),
        root=Path("/tmp"),
    )


class V8V9SystemicAuditFixesTests(unittest.TestCase):
    def test_select_finalists_drops_unverified_neg_calibrated_runner_up_replay_de3b_gen3(self) -> None:
        # Exact replay of evo:de3b6808d394 Gen 3:
        # Stage 1: g3r1d (+0.0340) and g3r1a (+0.0240) both cleared beats_incumbent on the easier subset.
        # Stage 2: carried g3r1d dropped to -0.0431, while g3r2a won Stage 2 head-to-head (+0.0187).
        # Unverified Stage-1 g3r1a has calibrated_delta = -0.0704 <= 0 -> MUST NOT steal Finalist #2 and
        # halve Bonferroni power on N=8 signed-rank once Stage-2 champion g3r2a (cal=+0.0066) is chosen!
        stages = [
            {
                "stage": 1,
                "candidates": [
                    {"name": "r1d", "label": "g3r1d", "digest": "d_r1d", "behavior": "b_r1d"},
                    {"name": "r1a", "label": "g3r1a", "digest": "d_r1a", "behavior": "b_r1a"},
                ],
                "ranking": [
                    {
                        "name": "r1d", "label": "g3r1d", "digest": "d_r1d", "beats_incumbent": True,
                        "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.034019, "win_rate": 0.75,
                        "task_deltas": [
                            {"task": "t0", "incumbent": 0.1159, "delta": 0.0702},
                            {"task": "t1", "incumbent": 0.1760, "delta": 0.0476},
                            {"task": "t2", "incumbent": 0.1216, "delta": 0.0226},
                            {"task": "t3", "incumbent": 0.1471, "delta": -0.0043},
                        ],
                    },
                    {
                        "name": "r1a", "label": "g3r1a", "digest": "d_r1a", "beats_incumbent": True,
                        "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.024019, "win_rate": 0.75,
                        "task_deltas": [
                            {"task": "t0", "incumbent": 0.1159, "delta": 0.0638},
                            {"task": "t1", "incumbent": 0.1760, "delta": 0.0343},
                            {"task": "t2", "incumbent": 0.1216, "delta": -0.0087},
                            {"task": "t3", "incumbent": 0.1471, "delta": 0.0067},
                        ],
                    },
                ],
            },
            {
                "stage": 2,
                "candidates": [
                    {"name": "r2a", "label": "g3r2a", "digest": "d_r2a", "behavior": "b_r2a"},
                    {"name": "r2_lead", "label": "g3r1d", "digest": "d_r1d", "behavior": "b_r1d",
                     "carried_leader": True},
                ],
                "ranking": [
                    {
                        "name": "r2a", "label": "g3r2a", "digest": "d_r2a", "beats_incumbent": True,
                        "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.018674, "win_rate": 0.75,
                        "task_deltas": [
                            {"task": "t4", "incumbent": 0.1190, "delta": 0.0322},
                            {"task": "t5", "incumbent": 0.1411, "delta": 0.0155},
                            {"task": "t6", "incumbent": 0.1498, "delta": -0.0141},
                            {"task": "t7", "incumbent": 0.1701, "delta": 0.0411},
                        ],
                    },
                    {
                        "name": "r2_lead", "label": "g3r1d", "digest": "d_r1d", "beats_incumbent": False,
                        "paired": 4, "better": 2, "total_tasks": 4, "mean_delta": -0.043144, "win_rate": 0.50,
                        "task_deltas": [
                            {"task": "t4", "incumbent": 0.1190, "delta": -0.1019},
                            {"task": "t5", "incumbent": 0.1411, "delta": -0.0716},
                            {"task": "t6", "incumbent": 0.1498, "delta": 0.0001},
                            {"task": "t7", "incumbent": 0.1701, "delta": 0.0009},
                        ],
                    },
                ],
            },
        ]
        chosen = select_finalists(stages, limit=2)
        self.assertEqual([c["digest"] for c in chosen], ["d_r2a"])
        self.assertTrue(chosen[0]["relay_origin"]["h2h_champion"])
        self.assertGreater(chosen[0]["relay_origin"]["calibrated_delta"], 0.0)

        # Positive-calibrated earlier-stage runner-up still survives when anchor stayed positive
        stages_good_anchor = [
            stages[0],
            {
                "stage": 2,
                "candidates": stages[1]["candidates"],
                "ranking": [
                    stages[1]["ranking"][0],
                    {
                        "name": "r2_lead", "label": "g3r1d", "digest": "d_r1d", "beats_incumbent": True,
                        "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.020, "win_rate": 0.75,
                        "task_deltas": [
                            {"task": "t4", "incumbent": 0.1190, "delta": 0.025},
                            {"task": "t5", "incumbent": 0.1411, "delta": 0.025},
                            {"task": "t6", "incumbent": 0.1498, "delta": 0.035},
                            {"task": "t7", "incumbent": 0.1701, "delta": -0.005},
                        ],
                    },
                ],
            },
        ]
        chosen_pos = select_finalists(stages_good_anchor, limit=3)
        self.assertIn("d_r1a", [c["digest"] for c in chosen_pos])

    def test_relay_stepping_stone_advances_intermediate_stage_without_relaxing_final_gate(self) -> None:
        # Exact replay of evo:de3b6808d394 Gen 1 Stage 1 & Gen 2 Stage 1
        g1_ranked = [
            {"name": "r1d", "label": "g1r1d", "digest": "d_r1d", "behavior": "b_r1d",
             "beats_incumbent": False, "paired": 4, "better": 2, "total_tasks": 4,
             "mean_delta": -0.000707, "hl_delta": -0.000707, "robust_delta": -0.01997,
             "min_delta": -0.019762, "win_rate": 0.5},
            {"name": "r1c", "label": "g1r1c", "digest": "d_r1c", "behavior": "b_r1c",
             "beats_incumbent": False, "paired": 4, "better": 2, "total_tasks": 4,
             "mean_delta": 0.002341, "hl_delta": 0.002341, "robust_delta": -0.025211,
             "min_delta": -0.028052, "win_rate": 0.5},
            {"name": "r1b", "label": "g1r1b", "digest": "d_r1b", "behavior": "b_r1b",
             "beats_incumbent": False, "paired": 4, "better": 2, "total_tasks": 4,
             "mean_delta": 0.000614, "hl_delta": 0.000614, "robust_delta": -0.027125,
             "min_delta": -0.028239, "win_rate": 0.5},
        ]
        # Strict mode (final stage / default) stays on incumbent
        strict_lead = pick_stage_leader(g1_ranked, fallback_digest="seed", fallback_label="incumbent")
        self.assertFalse(strict_lead["advanced"])
        self.assertEqual(strict_lead["digest"], "seed")

        # Intermediate Stage 1 -> Stage 2 allows stepping stone and picks g1r1c (skipping negative r1d and weak r1b)
        ss_lead = pick_stage_leader(
            g1_ranked, fallback_digest="seed", fallback_label="incumbent", allow_stepping_stone=True
        )
        self.assertTrue(ss_lead["advanced"])
        self.assertTrue(ss_lead.get("stepping_stone"))
        self.assertEqual(ss_lead["digest"], "d_r1c")

        # Beam mode (k=2) advances at most ONE stepping stone while keeping incumbent as anchor in slot #2
        elites = pick_stage_elites(
            g1_ranked,
            k=2,
            fallback_elites=[{"digest": "seed", "behavior": "b_seed", "label": "incumbent", "delta": 0.0}],
            allow_stepping_stone=True,
        )
        self.assertEqual([e["digest"] for e in elites], ["d_r1c", "seed"])
        self.assertTrue(elites[0].get("stepping_stone"))
        self.assertFalse(elites[1]["advanced"])

        # Catastrophic tail crash (min_delta < -0.06) or 1/4 outlier (hl <= 0) NEVER qualifies as stepping stone
        bad_ranked = [
            {"name": "r1_crash", "label": "g2r1x", "digest": "d_crash", "behavior": "b_crash",
             "beats_incumbent": False, "paired": 4, "better": 2, "total_tasks": 4,
             "mean_delta": 0.005, "hl_delta": 0.004, "robust_delta": -0.080, "min_delta": -0.085, "win_rate": 0.5},
            {"name": "r1_out", "label": "g2r1y", "digest": "d_out", "behavior": "b_out",
             "beats_incumbent": False, "paired": 4, "better": 1, "total_tasks": 4,
             "mean_delta": 0.008, "hl_delta": -0.002, "robust_delta": -0.015, "min_delta": -0.012, "win_rate": 0.25},
        ]
        self.assertFalse(
            pick_stage_leader(
                bad_ranked, fallback_digest="seed", fallback_label="incumbent", allow_stepping_stone=True
            )["advanced"]
        )

        # render_relay_brief explicitly surfaces the stepping-stone caveat to Stage 2 and does NOT claim win/final lock
        brief = render_relay_brief(
            generation=1, stage=2, total_stages=2,
            stage_tasks=[SimpleNamespace(id="t4")],
            prior_stages=[{"stage": 1, "tasks": ["t0"], "leader": ss_lead, "ranking": g1_ranked}],
            starting_label="g1r1c", starting_digest="d_r1c", incumbent_digest="seed", final_limit=2,
        )
        self.assertIn("踏脚石暂行晋级下段起点", brief)
        self.assertIn("暂行晋级的踏脚石", brief)
        self.assertNotIn("胜出并晋级下段起点", brief)
        self.assertNotIn("它已保留在终审候选池中", brief)

        # 3-stage relay: if Stage 2 did not beat incumbent (staying on Stage 1's stepping stone), Stage 3 STILL
        # recognizes it as an unconfirmed stepping stone rather than falsely claiming "上一阶段胜出 / 终审候选池"!
        s2_hold_lead = {"advanced": False, "name": None, "label": "g1r1c", "digest": "d_r1c"}
        brief_s3 = render_relay_brief(
            generation=1, stage=3, total_stages=3,
            stage_tasks=[SimpleNamespace(id="t6")],
            prior_stages=[
                {"stage": 1, "tasks": ["t0"], "leader": ss_lead, "ranking": g1_ranked},
                {"stage": 2, "tasks": ["t4"], "leader": s2_hold_lead, "ranking": []},
            ],
            starting_label="g1r1c", starting_digest="d_r1c", incumbent_digest="seed", final_limit=2,
        )
        self.assertIn("暂行晋级的踏脚石", brief_s3)
        self.assertNotIn("它已保留在终审候选池中", brief_s3)

        # Normal strict Stage-1 leader still states final-pool retention
        strict_win_lead = {
            "advanced": True, "name": "r1w", "label": "g1r1w", "digest": "d_r1w",
            "mean_delta": 0.025, "better": 3, "paired": 4,
        }
        brief_win = render_relay_brief(
            generation=1, stage=2, total_stages=2,
            stage_tasks=[SimpleNamespace(id="t4")],
            prior_stages=[{"stage": 1, "tasks": ["t0"], "leader": strict_win_lead, "ranking": g1_ranked}],
            starting_label="g1r1w", starting_digest="d_r1w", incumbent_digest="seed", final_limit=2,
        )
        self.assertIn("它已保留在终审候选池中", brief_win)

        # Stepping-stone tie-breaker MUST NOT demote robust_delta == 0.0 to -inf below negative robust_delta!
        tied_ss = [
            {"name": "r1_neg", "label": "g1r1n", "digest": "d_neg", "behavior": "b_neg",
             "beats_incumbent": False, "paired": 4, "better": 2, "total_tasks": 4,
             "mean_delta": 0.005, "hl_delta": 0.005, "robust_delta": -0.015, "min_delta": -0.020, "win_rate": 0.5},
            {"name": "r1_zero", "label": "g1r1z", "digest": "d_zero", "behavior": "b_zero",
             "beats_incumbent": False, "paired": 4, "better": 2, "total_tasks": 4,
             "mean_delta": 0.005, "hl_delta": 0.005, "robust_delta": 0.0, "min_delta": -0.005, "win_rate": 0.5},
        ]
        tied_lead = pick_stage_leader(
            tied_ss, fallback_digest="seed", fallback_label="incumbent", allow_stepping_stone=True
        )
        self.assertEqual(tied_lead["digest"], "d_zero")

    def test_incumbent_baseline_expires_stale_stochastic_and_pools_unbiased_fresh_rounds(self) -> None:
        tasks = [SimpleNamespace(id=f"t{i}", dataset="g") for i in range(4)]
        suite = SimpleNamespace(
            id="s", digest="sdig", title="s",
            tasks=lambda kind="train": list(tasks) if kind == "train" else [],
            gates=SimpleNamespace(min_delta=0.005, confidence=0.95, test="t"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(suite="s", generations=5, repeats=2, reuse_incumbent=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            snap = SimpleNamespace(until=0, guidance={t.id: "g1" for t in tasks})
            h_seed = _fake_harness("seed", "d_seed")
            h_det = _fake_harness("det", "d_det")

            def _eps(harness: str, gen: int, score: float, *, kept: bool = False, reused: bool = False,
                     role: str = "incumbent") -> list[dict[str, object]]:
                return [
                    {
                        "episode": f"ep:g{gen}:{harness}:{t.id}:{rep}",
                        "task": t.id, "harness": harness, "role": role, "candidate": None,
                        "replicate": rep, "guidance": "g1", "status": "finished",
                        "score": score, "score_status": "ok", "score_rejudged": False,
                        "scored_start": kept, "reused": reused, "predictions": "p.npz",
                    }
                    for t in tasks for rep in range(2)
                ]

            # 1) Gen 0 stochastic spike (0.150, kept=False) + Gen 2 reused copy (reused=True):
            #    usable in Gen 1 & Gen 2 (age <= 2), MUST EXPIRE at Gen 3 (age > STOCHASTIC_INCUMBENT_REUSE_MAX_AGE)!
            view_stale = {
                "rounds": [
                    {"generation": 0, "finished": True, "episodes": _eps("d_seed", 0, 0.150, kept=False)},
                    {"generation": 1, "finished": True, "episodes": []},
                    {"generation": 2, "finished": True, "episodes": _eps("d_seed", 0, 0.150, kept=False, reused=True)},
                ]
            }
            self.assertAlmostEqual(
                evo._incumbent_baseline(view_stale, h_seed, snap, generation=2)["t0"], 0.150, places=5
            )
            self.assertEqual(
                evo._incumbent_baseline(
                    view_stale, h_seed, snap, generation=STOCHASTIC_INCUMBENT_REUSE_MAX_AGE + 1
                ),
                {},
            )

            # 2) Multiple recent unbiased fresh rounds within age window pool replicates to halve variance
            view_pooled = {
                "rounds": [
                    {"generation": 1, "finished": True, "episodes": _eps("d_seed", 1, 0.120, kept=False)},
                    {"generation": 2, "finished": True, "episodes": _eps("d_seed", 2, 0.140, kept=False)},
                ]
            }
            bl_pooled = evo._incumbent_baseline(view_pooled, h_seed, snap, generation=3)
            self.assertAlmostEqual(bl_pooled["t0"], 0.130, places=5)

            # 3) Contemporary role="incumbent" episodes from relay_stages are also reused when round ended early
            view_relay_inc = {
                "rounds": [
                    {
                        "generation": 3, "finished": True, "episodes": [],
                        "relay_stages": [
                            {"stage": 1, "episodes": _eps("d_seed", 3, 0.132, kept=False)[:4]},
                            {"stage": 2, "episodes": _eps("d_seed", 3, 0.132, kept=False)[4:]},
                        ],
                    }
                ]
            }
            bl_relay = evo._incumbent_baseline(view_relay_inc, h_seed, snap, generation=4)
            self.assertEqual(len(bl_relay), 4)
            self.assertAlmostEqual(bl_relay["t0"], 0.132, places=5)

            # 4) Deterministic template-kept incumbent keeps full INCUMBENT_REUSE_MAX_AGE_ROUNDS window
            view_det = {
                "rounds": [
                    {"generation": 1, "finished": True, "episodes": _eps("d_det", 1, 0.210, kept=True)},
                ]
            }
            self.assertAlmostEqual(
                evo._incumbent_baseline(
                    view_det, h_det, snap, generation=1 + INCUMBENT_REUSE_MAX_AGE_ROUNDS
                )["t0"],
                0.210,
                places=5,
            )

            # 5) Same/future generation entries in view MUST NOT leak into prior baseline pooling
            view_future = {
                "rounds": [
                    {"generation": 1, "finished": True, "episodes": _eps("d_seed", 1, 0.120, kept=False)},
                    {"generation": 2, "finished": True, "episodes": _eps("d_seed", 2, 0.220, kept=False)},
                    {"generation": 3, "finished": True, "episodes": _eps("d_seed", 3, 0.320, kept=False)},
                ]
            }
            bl_gen2 = evo._incumbent_baseline(view_future, h_seed, snap, generation=2)
            self.assertAlmostEqual(bl_gen2["t0"], 0.120, places=5)

            # 5b) Partial final-gate incumbent episodes + fresh relay incumbent episodes merge across all tasks
            gen3_all = _eps("d_seed", 3, 0.145, kept=False)
            view_partial_relay = {
                "rounds": [
                    {
                        "generation": 3, "finished": True,
                        "episodes": [e for e in gen3_all if e["task"] == "t0"],
                        "relay_stages": [
                            {"stage": 1, "episodes": [e for e in gen3_all if e["task"] != "t0"]},
                        ],
                    }
                ]
            }
            bl_merged = evo._incumbent_baseline(view_partial_relay, h_seed, snap, generation=4)
            self.assertEqual(set(bl_merged.keys()), {"t0", "t1", "t2", "t3"})
            self.assertAlmostEqual(bl_merged["t2"], 0.145, places=5)

            # 6) orchestration_sources includes evolution/experience.py alongside playbook.py (outside measurement)
            import ecogym
            from ecogym.evolution.loop import measured_sources, orchestration_sources

            pkg_root = Path(ecogym.__file__).resolve().parent
            measured_names = {str(p.relative_to(pkg_root)) for p in measured_sources(pkg_root)}
            orch_names = {str(p.relative_to(pkg_root)) for p in orchestration_sources(pkg_root)}
            self.assertNotIn("evolution/experience.py", measured_names)
            self.assertIn("evolution/experience.py", orch_names)

    def test_dead_horizon_warning_in_template_warnings_and_screen_templates(self) -> None:
        # 1) Direct unit checks on _dead_horizons and template_warnings (replaying de3b g3r2a h=24 == 0 bug)
        reports_dead_24 = {
            "t0": {
                "status": "ok", "score": 0.10, "coverage": 1.0, "seconds": 1.0, "errors": [],
                "cells": [
                    {"cell": "temp@1", "skill": 0.18}, {"cell": "rh@1", "skill": 0.16},
                    {"cell": "temp@6", "skill": 0.09}, {"cell": "rh@6", "skill": 0.08},
                    {"cell": "temp@24", "skill": 0.0}, {"cell": "rh@24", "skill": 0.0},
                ],
            },
            "t1": {
                "status": "ok", "score": 0.11, "coverage": 1.0, "seconds": 1.0, "errors": [],
                "cells": [
                    {"cell": "temp@1", "skill": 0.20}, {"cell": "rh@1", "skill": 0.17},
                    {"cell": "temp@6", "skill": 0.10}, {"cell": "rh@6", "skill": 0.07},
                    {"cell": "temp@24", "skill": 0.0}, {"cell": "rh@24", "skill": 0.0},
                ],
            },
        }
        ref = {"t0": {"status": "ok", "score": 0.0}, "t1": {"status": "ok", "score": 0.0}}
        self.assertEqual(_dead_horizons(reports_dead_24), [24])
        warns = template_warnings(reports_dead_24, ref, main="t0", predictor_changed=True)
        self.assertTrue(any("部分时距退化为朴素基线" in w and "h=24" in w for w in warns), warns)

        # Canceling non-zero cells (+0.05 / -0.05 on h=24) must NOT trigger a false positive!
        reports_canceling = {
            "t0": {
                "status": "ok", "score": 0.09, "coverage": 1.0, "seconds": 1.0, "errors": [],
                "cells": [
                    {"cell": "temp@1", "skill": 0.18}, {"cell": "rh@1", "skill": 0.16},
                    {"cell": "temp@24", "skill": 0.05}, {"cell": "rh@24", "skill": -0.05},
                ],
            },
        }
        self.assertEqual(_dead_horizons(reports_canceling), [])

        # Explicit objective=None with finite non-zero skill MUST NOT falsely flag a dead horizon
        reports_none_obj = {
            "t0": {
                "status": "ok", "score": 0.12, "coverage": 1.0, "seconds": 1.0, "errors": [],
                "cells": [
                    {"cell": "temp@1", "objective": None, "skill": 0.16},
                    {"cell": "temp@24", "objective": None, "skill": 0.08},
                ],
            },
        }
        self.assertEqual(_dead_horizons(reports_none_obj), [])

        # Runtime helper edit (predictor_changed=False, runtime_changed=True) STILL fires dead-horizon warning!
        warns_helper = template_warnings(
            reports_dead_24, ref, main="t0", predictor_changed=False, runtime_changed=True
        )
        self.assertTrue(any("部分时距退化为朴素基线" in w and "h=24" in w for w in warns_helper), warns_helper)

        # All-zero template from runtime helper edit (predictor_changed=False, runtime_changed=True) STILL fires
        # the all-cells-zero warning instead of slipping between all-zero and _dead_horizons!
        reports_all_zero = {
            "t0": {
                "status": "ok", "score": 0.0, "coverage": 1.0, "seconds": 1.0, "errors": [],
                "cells": [{"cell": "temp@1", "skill": 0.0}, {"cell": "temp@24", "skill": 0.0}],
            },
        }
        self.assertEqual(_dead_horizons(reports_all_zero), [])
        warns_helper_zero = template_warnings(
            reports_all_zero, ref, main="t0", predictor_changed=False, runtime_changed=True
        )
        self.assertTrue(any("每一格的预报都和朴素基线完全相同" in w for w in warns_helper_zero), warns_helper_zero)

        # 2) screen_templates surfaces dead_horizons, dead_horizon_warning, note, AND breakthrough novelty exemption
        b1 = synthetic_bench(task=synthetic_task(id="syn.a@1", horizons=(1, 6, 24)), frame=synthetic_frame(days=90))
        inc = seed()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for vname, marker in (("v_dead24", "DEAD24"), ("v_break", "BREAK"), ("v_stuck", "STUCK")):
                vdir = root / "work" / "variants" / vname
                vdir.mkdir(parents=True)
                (vdir / "predictor.py").write_text(f"# {marker}\nclass Predictor:\n    pass\n", encoding="utf-8")
            tools = EvolverTools(
                root=root, incumbent=inc, names=("a", "b"), tag="deadh", runtime=None,
                smoke=b1, others=[], limits=Limits(), forbidden=(), deadline=clock.now() + 600,
                usage=dict, event=lambda *_: None, generation=2, stagnant_rounds=1,
                paradigm_switch_slots={"b"},
            )

            def fake_judge(bench, program, stage_name, runtime, limits, *, work=None, cancel=None):
                src = (Path(program) / "predictor.py").read_text(encoding="utf-8")
                stg = bench.stage(stage_name)
                if "DEAD24" in src:
                    pred = stg.observed - 0.85 * (stg.observed - stg.baseline)
                    cells = [
                        {"cell": c.key, "skill": 0.0 if c.key.endswith("@24") else 0.15,
                         "rmse": 1.0, "baseline_rmse": 1.0, "n": int(stg.size)}
                        for c in stg.cells
                    ]
                    score = 0.10
                elif "BREAK" in src:
                    # High err_corr vs incumbent (>= 0.992) yet genuine breakthrough gain >= 0.02
                    pred = stg.baseline + 1e-4
                    cells = [{"cell": c.key, "skill": PARADIGM_SWITCH_BREAKTHROUGH_GAIN + 0.01,
                              "rmse": 1.0, "baseline_rmse": 1.0, "n": int(stg.size)} for c in stg.cells]
                    score = PARADIGM_SWITCH_BREAKTHROUGH_GAIN + 0.01
                elif "STUCK" in src:
                    pred = stg.baseline + 1e-4
                    cells = [{"cell": c.key, "skill": 0.001, "rmse": 1.0, "baseline_rmse": 1.0, "n": int(stg.size)}
                             for c in stg.cells]
                    score = 0.001
                else:
                    pred = stg.baseline.copy()
                    cells = [{"cell": c.key, "skill": 0.0, "rmse": 1.0, "baseline_rmse": 1.0, "n": int(stg.size)}
                             for c in stg.cells]
                    score = 0.0
                ev = Evaluation(Genome("g"), stg, pred, np.zeros(len(stg.cells), dtype=int))
                rep = {
                    "status": "ok", "score": score, "coverage": 1.0, "origins": int(stg.size),
                    "interval": [score, score], "fit_seconds": 0.1, "seconds": 0.2,
                    "errors": [], "stderr": "", "cells": cells, "forecast_digest": f"fd-{score}-{src[:10]}",
                }
                return rep, ev

            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                out = tools.screen_templates(["v_dead24", "v_break", "v_stuck"], scope="full")
                by_name = {v["name"]: v for v in out["variants"]}
                self.assertEqual(by_name["v_dead24"].get("dead_horizons"), [24])
                self.assertIn("死时距预警", by_name["v_dead24"].get("dead_horizon_warning", ""))
                self.assertIn("死时距提醒", out["note"])
                # Breakthrough gain (>= 0.02) suppresses novelty_advisory even when err_corr >= 0.992
                self.assertGreaterEqual(by_name["v_break"]["err_corr"], PARADIGM_SWITCH_MAX_ERR_CORR)
                self.assertNotIn("novelty_advisory", by_name["v_break"])
                # Non-breakthrough stuck variant gets non-blocking novelty_advisory naming slot b
                self.assertIn("停滞期高相关提醒", by_name["v_stuck"].get("novelty_advisory", ""))
                self.assertIn("槽位 b", by_name["v_stuck"]["novelty_advisory"])

    def test_veel_naive_baseline_mismatch_and_micro_step_classification_replay_de3b_gen3(self) -> None:
        # Exact replay of evo:de3b6808d394 Gen 3:
        # - g3a: +0.0214 over 0.1348 agent seed, 6/8 tasks+, 3/3 horizons+, 2/2 groups+, worst -0.0102 (no veto)
        #   -> MUST be CONFIRMED_MICRO_STEP (not TRADE_OFF_SPECIALIST!)
        # - g3b: -0.0088 vs 0.1348 agent seed (hidden absolute 0.1260 vs local template 0.1225 over 0.0 naive seed)
        #   -> MUST be CONFIRMED_REGRESSION with local_baseline_mismatch=True (NOT LOCAL_TO_HIDDEN_ILLUSION!)
        #   and MUST NOT poison bundled core mechanisms as refuted overfit_trap / dead_end!
        # - g3c: genuine absolute collapse from naive seed (local 0.14 -> hidden -0.02)
        #   -> STILL caught as LOCAL_TO_HIDDEN_ILLUSION!
        # - g3d: severe single-task crash (min_delta=-0.030) -> STILL TRADE_OFF_SPECIALIST!
        tasks_cuc = [f"greenhouse.agc2018.cucumber.climate@1:C{i}" for i in range(4)]
        tasks_tom = [f"greenhouse.agc2019.tomato.climate@1:T{i}" for i in range(4)]
        all_tasks = tasks_cuc + tasks_tom

        g3a_deltas = [0.0115, -0.0028, 0.0039, 0.0249, -0.0102, 0.0398, 0.0616, 0.0428]
        g3b_deltas = [-0.0008, 0.0152, -0.0291, -0.0443, -0.0036, 0.0244, -0.0446, 0.0126]
        g3c_deltas = [-0.155] * 8
        g3d_deltas = [0.025, 0.020, 0.018, -0.030, 0.022, 0.019, 0.021, 0.015]

        def _dec(deltas, horizons, *, veto=False):
            return {
                "adopted": False,
                "reason": "task_regression" if veto else "interval_crosses_zero",
                "delta": sum(deltas) / len(deltas),
                "interval": [min(deltas), max(deltas)],
                "horizons": horizons,
                "tasks": [
                    {
                        "task": t,
                        "incumbent": 0.1348,
                        "candidate": 0.1348 + d,
                        "delta": d,
                        "reason": "credible_regression" if (veto and d < -0.04) else "within_uncertainty",
                    }
                    for t, d in zip(all_tasks, deltas, strict=True)
                ],
            }

        view = {
            "run_id": "evo:de3b6808d394",
            "incumbent": "seed0",
            "seed": {"digest": "seed0", "name": "seed"},
            "rounds": [{
                "generation": 3,
                "finished": True,
                "incumbent": "seed0",
                "candidates": [
                    {
                        "name": "a", "digest": "dig_g3a", "parent": "seed0", "status": "not_adopted",
                        "summary": "profile anchor + linear residual + horizon reweight",
                        "proposal": (
                            "---\nmechanism_tags: [anchor_baseline, profile_anchor_structure, linear_residual_model]\n"
                            "---\n# a\n"
                        ),
                        "changes": [{"path": "template/predictor.py", "patch": "+def profile_anchor(): pass\n"}],
                        "smoke": {"score": 0.1102, "incumbent_score": 0.0, "status": "ok"},
                        "decision": _dec(g3a_deltas, {"1": 0.0178, "6": 0.0366, "24": 0.0099}),
                    },
                    {
                        "name": "b", "digest": "dig_g3b", "parent": "seed0", "status": "not_adopted",
                        "summary": "exog + gbdt + ridge cold-start",
                        "proposal": (
                            "---\nmechanism_tags: [input_exog, nonlinear_model_family, residual_dynamics, "
                            "linear_residual_model, online_ema_bias]\n---\n# b\n"
                        ),
                        "changes": [{"path": "template/predictor.py", "patch": "+class GBDT: pass\n"}],
                        "smoke": {"score": 0.1225, "incumbent_score": 0.0, "status": "ok"},
                        "decision": _dec(g3b_deltas, {"1": -0.0035, "6": -0.0062, "24": -0.0167}, veto=True),
                    },
                    {
                        "name": "c", "digest": "dig_g3c", "parent": "seed0", "status": "not_adopted",
                        "summary": "true collapse on hidden",
                        "proposal": "---\nmechanism_tags: [tail_bias_calibration]\n---\n# c\n",
                        "changes": [{"path": "template/predictor.py", "patch": "+def bad_tail(): pass\n"}],
                        "smoke": {"score": 0.1400, "incumbent_score": 0.0, "status": "ok"},
                        "decision": _dec(g3c_deltas, {"1": -0.15, "6": -0.16, "24": -0.15}),
                    },
                    {
                        "name": "d", "digest": "dig_g3d", "parent": "seed0", "status": "not_adopted",
                        "summary": "severe single-task crash",
                        "proposal": "---\nmechanism_tags: [cross_target_coupling]\n---\n# d\n",
                        "changes": [{"path": "template/predictor.py", "patch": "+def cross_target(): pass\n"}],
                        "smoke": {"score": 0.1400, "incumbent_score": 0.0, "status": "ok"},
                        "decision": _dec(g3d_deltas, {"1": 0.015, "6": 0.014, "24": 0.012}),
                    },
                ],
            }],
        }
        art = build_experience_artifacts(view)
        by_lbl = {r["label"]: r for r in art["attribution_records"]}
        self.assertEqual(by_lbl["g3a"]["verdict"], VERDICT_CONFIRMED_MICRO_STEP)
        self.assertEqual(by_lbl["g3b"]["verdict"], VERDICT_CONFIRMED_REGRESSION)
        self.assertTrue(by_lbl["g3b"].get("local_baseline_mismatch"))
        self.assertEqual(by_lbl["g3c"]["verdict"], VERDICT_LOCAL_TO_HIDDEN_ILLUSION)
        self.assertEqual(by_lbl["g3d"]["verdict"], VERDICT_TRADE_OFF_SPECIALIST)

        pb = {e["mechanism_id"]: e for e in art["playbook"]["entries"]}
        self.assertEqual(pb["anchor_baseline"]["status"], "provisional")
        self.assertEqual(pb["anchor_baseline"]["category"], "confirmed_mechanism")
        for mech in ("input_exog", "nonlinear_model_family", "residual_dynamics"):
            self.assertNotEqual(pb[mech]["status"], "refuted", pb[mech])
            self.assertNotEqual(pb[mech]["category"], "overfit_trap", pb[mech])
        # Genuine collapse on g3c IS still refuted as overfit_trap!
        self.assertEqual(pb["tail_bias_calibration"]["status"], "refuted")
        self.assertEqual(pb["tail_bias_calibration"]["category"], "overfit_trap")

        # Rendered experience_bank.md MUST NOT list provisional cold-start g3b mechanisms under "## 4. 已证伪死路"!
        from ecogym.evolution.playbook import render_experience_bank

        bank_md = render_experience_bank(art["playbook"])
        self.assertNotIn("## 4. 已证伪死路与自动清退方向", bank_md)
        self.assertIn("## 4b. 待单因子复核的混杂/弱负信号", bank_md)
        for mech in ("input_exog", "nonlinear_model_family", "residual_dynamics"):
            self.assertIn(f"`{mech}`", bank_md.split("## 4b.", 1)[1])

        # curate_round_deltas also skips emitting permanent REFUTE ops for confounded cold-start g3b
        delta = curate_round_deltas(view, generation=3)
        self.assertIsNotNone(delta)
        assert delta is not None
        refuted_cands = {
            ref["cand"] for op in delta["ops"] if op["op"] == "REFUTE" for ref in op.get("evidence_refs") or ()
        }
        self.assertNotIn("g3b", refuted_cands)
        self.assertIn("g3c", refuted_cands)

    def test_ecotk_runtime_edit_enforces_hard_cap_and_dead_horizon_and_client_js_stepping_stone(self) -> None:
        from ecogym.evolution.evolver import TEMPLATE_HARD_MAX_LOCAL_SECONDS, copy_tree

        b1 = synthetic_bench(task=synthetic_task(id="syn.ecotk@1", horizons=(1, 6, 24)), frame=synthetic_frame(days=90))
        inc = seed()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for cname in ("a", "b"):
                copy_tree(inc.root, root / "work" / "candidates" / cname)
            (root / "work" / "proposals").mkdir(parents=True, exist_ok=True)
            for cname in ("a", "b"):
                (root / "work" / "proposals" / f"{cname}.md").write_text(
                    f"# 候选 {cname}\n\n" + "修改模板辅助模块以验证时距和耗时硬门控。" * 8,
                    encoding="utf-8",
                )
            # Candidate a edits ONLY template/ecotk/models.py (runtime helper, predictor.py untouched!)
            models_py = root / "work" / "candidates" / "a" / "template" / "ecotk" / "models.py"
            models_py.write_text(models_py.read_text(encoding="utf-8") + "\n# SLOW_DEAD_MODELS\n", encoding="utf-8")
            # Candidate b edits ONLY template/ecotk/backtest.py (offline backtest helper, not predictor runtime)
            bt_py = root / "work" / "candidates" / "b" / "template" / "ecotk" / "backtest.py"
            bt_py.write_text(bt_py.read_text(encoding="utf-8") + "\n# BACKTEST_ONLY\n", encoding="utf-8")

            tools = EvolverTools(
                root=root, incumbent=inc, names=("a", "b"), tag="ecotk", runtime=None,
                smoke=b1, others=[], limits=Limits(fit_seconds=90, forecast_seconds=30, total_seconds=300),
                forbidden=(), deadline=clock.now() + 600, usage=dict, event=lambda *_: None, generation=2,
            )

            def fake_judge(bench, program, stage_name, runtime, limits, *, work=None, cancel=None):
                stg = bench.stage(stage_name)
                m_src = (Path(program) / "ecotk" / "models.py").read_text(encoding="utf-8")
                if "SLOW_DEAD_MODELS" in m_src:
                    pred = stg.observed - 0.85 * (stg.observed - stg.baseline)
                    cells = [
                        {"cell": c.key, "skill": 0.0 if c.key.endswith("@24") else 0.14,
                         "rmse": 1.0, "baseline_rmse": 1.0, "n": int(stg.size)}
                        for c in stg.cells
                    ]
                    sec, score, fd = TEMPLATE_HARD_MAX_LOCAL_SECONDS + 5.0, 0.10, "fd-slow-models"
                else:
                    pred = stg.baseline.copy()
                    cells = [{"cell": c.key, "skill": 0.0, "rmse": 1.0, "baseline_rmse": 1.0, "n": int(stg.size)}
                             for c in stg.cells]
                    sec, score, fd = TEMPLATE_HARD_MAX_LOCAL_SECONDS + 5.0, 0.0, "fd-base"
                ev = Evaluation(Genome("g"), stg, pred, np.zeros(len(stg.cells), dtype=int))
                rep = {
                    "status": "ok", "score": score, "coverage": 1.0, "origins": int(stg.size),
                    "interval": [score, score], "fit_seconds": 1.0, "seconds": sec,
                    "errors": [], "stderr": "", "cells": cells, "forecast_digest": fd,
                }
                return rep, ev

            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                res_a = tools.check_candidate("a")
                res_b = tools.check_candidate("b")
            # a edited template/ecotk/models.py -> hard-blocked for >=90s runtime AND gets dead-horizon warning!
            self.assertFalse(res_a["ok"], res_a)
            self.assertTrue(any("耗时严重超限" in p for p in res_a["problems"]), res_a["problems"])
            self.assertTrue(any("部分时距退化为朴素基线" in w and "h=24" in w for w in res_a["warnings"]),
                            res_a["warnings"])
            # b edited ONLY template/ecotk/backtest.py -> does NOT trigger predictor runtime hard-cap
            self.assertFalse(any("耗时严重超限" in p for p in res_b["problems"]), res_b["problems"])

        # Cold-start clonal twin MUST NOT bypass HARD_OVERLAP_EDITS when peer was only fast-screened on a subset!
        b_easy = synthetic_bench(task=synthetic_task(id="syn.easy@1"), frame=synthetic_frame(days=90))
        b_hard = synthetic_bench(task=synthetic_task(id="syn.hard@1"), frame=synthetic_frame(days=92))
        with tempfile.TemporaryDirectory() as tmp2:
            root2 = Path(tmp2)
            for cname in ("a", "b"):
                copy_tree(inc.root, root2 / "work" / "candidates" / cname)
            (root2 / "work" / "proposals").mkdir(parents=True, exist_ok=True)
            for cname in ("a", "b"):
                (root2 / "work" / "proposals" / f"{cname}.md").write_text(
                    f"# 候选 {cname}\n\n" + "验证子集缓存与全量缓存同质克隆拦截逻辑。" * 8,
                    encoding="utf-8",
                )
            scaf = "\n".join(f"    v_{i} = {i} * 1.0" for i in range(25))
            src_b = f"from sklearn.linear_model import Ridge\ndef fit(frame):\n{scaf}\n    # CLONE_B\n    return None\n"
            src_a = f"from sklearn.linear_model import Ridge\ndef fit(frame):\n{scaf}\n    # CLONE_A\n    return None\n"
            (root2 / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(src_b, encoding="utf-8")
            (root2 / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(src_a, encoding="utf-8")
            # Put a in variants/va so screen_templates(scope="fast") caches a ONLY on b_easy (1 task), while
            # check_candidate("b") (preceded by "a" in canonical self.names order) judges b on BOTH b_easy (0.25)
            # and b_hard (0.05) -> 2-task mean 0.15 vs 1-task 0.25; common-task comparison still catches the clone!
            v_a = root2 / "work" / "variants" / "va"
            copy_tree(root2 / "work" / "candidates" / "a" / "template", v_a)
            tools2 = EvolverTools(
                root=root2, incumbent=inc, names=("a", "b"), tag="subsetclone", runtime=None,
                smoke=b_easy, others=[b_hard], limits=Limits(), forbidden=(),
                deadline=clock.now() + 600, usage=dict, event=lambda *_: None, generation=2, stagnant_rounds=1,
            )

            def judge_subset_clone(bench, program, stage_name, runtime, limits, *, work=None, cancel=None):
                stg = bench.stage(stage_name)
                src = (Path(program) / "predictor.py").read_text(encoding="utf-8")
                base_err = stg.baseline - stg.observed
                if "CLONE_A" in src or "CLONE_B" in src:
                    # Identical predictions on each task, with realistic easy (~0.25) vs hard (~0.05) scores!
                    scale = 0.75 if bench.task.id == b_easy.task.id else 0.95
                    pred = stg.observed + scale * base_err
                    fd = f"fd-{'a' if 'CLONE_A' in src else 'b'}-{bench.task.id}"
                else:
                    pred = stg.baseline.copy()
                    fd = f"fd-inc-{bench.task.id}"
                ev = Evaluation(Genome("g"), stg, pred, np.zeros(len(stg.cells), dtype=int))
                score = float(ev.score())
                rep = {
                    "status": "ok", "score": score, "coverage": 1.0, "origins": int(stg.size),
                    "interval": [score, score], "fit_seconds": 0.1, "seconds": 0.2,
                    "errors": [], "stderr": "",
                    "cells": ev.cells(),
                    "forecast_digest": fd,
                }
                return rep, ev

            with patch("ecogym.evolution.evolver.judge_program", side_effect=judge_subset_clone):
                # Cache a ONLY on b_easy (simulating scope="fast" subset screen)
                tools2._judge_template(v_a, root2 / "checks" / "fast-a", benches=[b_easy])
                # V31 Pillar 2: raw textual overlap emits similar() warning on check_candidate("b"),
                # while validating both a & b (or collect()) STILL hard-blocks the clonal twin on common tasks!
                res_clone_b_warn = tools2.check_candidate("b")
                self.assertTrue(
                    any("新增或改动的行有" in w for w in res_clone_b_warn["warnings"]),
                    res_clone_b_warn["warnings"],
                )
                collected_clone = {c["name"]: c for c in tools2.collect()}
            self.assertTrue(collected_clone["a"]["ok"], collected_clone["a"])
            self.assertFalse(collected_clone["b"]["ok"], collected_clone["b"])
            self.assertTrue(
                any("逐时刻预测完全一致" in p or "停滞期预测克隆硬拦截" in p for p in collected_clone["b"]["problems"]),
                collected_clone["b"]["problems"],
            )

        # Verify client.js renders stepping-stone label distinctly from strict stage win
        client_js = (
            Path(__file__).resolve().parents[2] / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"
        ).read_text(encoding="utf-8")
        self.assertIn("踏脚石暂行晋级", client_js)
        self.assertIn("踏脚石晋级下段", client_js)


if __name__ == "__main__":
    unittest.main()
