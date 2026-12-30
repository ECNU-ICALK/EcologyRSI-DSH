"""V38 WS-4 comprehensive tests for Loop Orchestration architectural fixes (`src/ecogym/evolution/loop.py`):

1. Split-Lane Per-Candidate Two-Tier Relay (`_is_fast_track_eligible_candidate`, `_partition_relay_stage_lanes`,
   `_merge_split_lane_rankings`, `_relay_stage_lane_plan`, `_relay_propose` mixed vs homogeneous stages).
2. Suite-Balanced Incumbent Pooling (`_unbiased_incumbent_pool_entries`, `_pool_incumbent_entries` — rejecting
   half-suite partial relay subsets from outer full-suite gates, admitting complete K/K waves with strictly
   equal replicate increments, preserving intra-stage relay baselines and same-gen deficit equalization).
3. Outer `auto_fast_track` Outlier-Resistant Rule 3b VOI & Incumbent+Candidate VOI Pooling, Strong-Template
   Non-Degradation Symmetry (`_check_deterministic_template_nondegrading_superiority`), Probe-Gate Stall
   Distinction (`_fast_track_stall_is_probe_blocked`), and 4-Ep Incumbent-Only VOI Pre-Probe before 24-Ep
   `FAST_TRACK_STALL_RESET`.
4. Gen-0 Prior-Run Episode Reuse (`_reusable_prior_run_gen0_episodes` matching `(harness_digest, task_id,
   bench_digest, model_tools_digest)`), Per-Mode `estimate_upcoming_round_seconds`, Adaptive
   `compute_holdout_verify_reserve_seconds` (`p90` extended duration + 1 retry slot), and S1 Cross-Check Hook
   (`_crosscheck_unverified_s1_finalists`).
"""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.judge import JUDGE_PROTOCOL, Limits, file_digest, save_predictions
from ecogym.episodes.models import ModelToolsConfig, canonical_model_tools_conditions, model_tools_digest
from ecogym.evaluation.gates import GatePolicy
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution.loop import (
    FAST_TRACK_STALL_RESET,
    Evolution,
    EvolveConfig,
    Snapshot,
    State,
    _auto_fast_track_status,
    _fast_track_eligible_candidates,
    _fast_track_stall_is_probe_blocked,
    _is_fast_track_eligible_candidate,
    _merge_split_lane_rankings,
    _partition_relay_stage_lanes,
    compute_holdout_verify_reserve_seconds,
    estimate_upcoming_round_seconds,
)
from ecogym.harness import Harness
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_harness(root: Path, *, name: str = "inc", code: str = "class Predictor:\n    pass\n") -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "template").mkdir(parents=True, exist_ok=True)
    (root / "memory").mkdir(parents=True, exist_ok=True)
    (root / "template" / "predictor.py").write_text(code, encoding="utf-8")
    (root / "instructions.md").write_text("Follow protocol.\n", encoding="utf-8")
    (root / "memory" / "lessons.md").write_text("# Notes\n", encoding="utf-8")
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "{name} summary"\n\n[agent]\nmodel = "deepseek-v4-pro"\n',
        encoding="utf-8",
    )
    return Harness.load(root)


def _make_stage_eval(stage, target_skill: float, *, seed: int = 0, name: str = "m") -> Evaluation:
    rng = np.random.default_rng(seed)
    obs = stage.observed
    base = stage.baseline
    err_base = base - obs
    raw_target = max(0.05, 1.0 - float(target_skill))
    jitter = rng.normal(0.0, 0.002, size=stage.size)
    mult = np.clip(raw_target + jitter, 0.05, 2.0)
    pred = obs + err_base * mult[None, :]
    ev = Evaluation(Genome(name, {}), stage, pred, np.zeros(len(stage.cells), dtype=int))
    cur = ev.score()
    if np.isfinite(cur) and abs(cur - target_skill) > 1e-6:
        cur_ratio = max(1e-6, 1.0 - cur)
        scale = raw_target / cur_ratio
        pred2 = obs + (pred - obs) * scale
        ev = Evaluation(Genome(name, {}), stage, pred2, np.zeros(len(stage.cells), dtype=int))
    return ev


def _make_ep(
    ep_id: str,
    task_id: str,
    score: float,
    *,
    harness: str = "inc",
    role: str = "incumbent",
    candidate: str | None = None,
    rep: int = 0,
    status: str = "finished",
    scored_start: bool = False,
    fast_track: bool = False,
    reused: bool = False,
    seconds: float = 900.0,
    guidance: str | None = None,
    extra: dict | None = None,
) -> dict:
    rec = {
        "episode": ep_id,
        "task": task_id,
        "harness": harness,
        "role": role,
        "candidate": candidate,
        "replicate": rep,
        "guidance": guidance,
        "status": status,
        "score": score,
        "score_status": "ok",
        "score_rejudged": False,
        "score_limits_match": True,
        "score_stage": "model_selection",
        "judge_protocol": JUDGE_PROTOCOL,
        "scored_start": scored_start,
        "fast_track": fast_track,
        "reused": reused,
        "seconds": seconds,
        "exit_code": 0,
        "submissions": 1,
        "predictions": f"/tmp/{ep_id}.npz",
        "predictions_digest": f"pd:{ep_id}",
    }
    if extra:
        rec.update(extra)
    return rec


class _FinalistListWithCrosscheck(list):
    """Duck-typed list subclass matching WS-1 ``select_finalists`` ``crosscheck_candidates`` contract."""

    def __init__(self, items, crosscheck_candidates=()):
        super().__init__(items)
        self.crosscheck_candidates = tuple(crosscheck_candidates)


# ===========================================================================
# 1. Split-Lane Per-Candidate Two-Tier Relay
# ===========================================================================


class TestV38SplitLaneRelay(unittest.TestCase):
    def _make_evo(self, tmp: str, n_tasks: int = 8, *, auto_fast_track: bool = True) -> tuple[Evolution, list]:
        tasks = [synthetic_task(id=f"syn:t{i}", dataset=f"g{i % 2}") for i in range(n_tasks)]
        suite = SimpleNamespace(
            id="syn_split",
            title="syn_split",
            train=[t.id for t in tasks],
            holdout=[],
            digest="sd_split",
            gates=SuiteGates(min_delta=0.005, task_cap=0.03),
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        cfg = EvolveConfig(
            suite="syn_split",
            generations=4,
            candidates=2,
            repeats=2,
            relay_stages=2,
            auto_fast_track=auto_fast_track,
        )
        with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
            evo = Evolution(cfg, Path(tmp) / "ledger.sqlite3")
        return evo, tasks

    def test_partition_and_lane_plan_splits_mixed_stage_and_preserves_homogeneous_lanes(self) -> None:
        c_wf = {"name": "r1a", "template_only": False, "trivial_doc_edit": False}
        c_tpl = {"name": "r1b", "template_only": True}
        c_doc = {"name": "r1c", "template_only": False, "trivial_doc_edit": True}

        self.assertFalse(_is_fast_track_eligible_candidate(c_wf))
        self.assertTrue(_is_fast_track_eligible_candidate(c_tpl))
        self.assertTrue(_is_fast_track_eligible_candidate(c_doc))
        self.assertFalse(_fast_track_eligible_candidates([c_wf, c_tpl, c_doc]))

        ft_lane, ag_lane = _partition_relay_stage_lanes([c_wf, c_tpl, c_doc])
        self.assertEqual([c["name"] for c in ft_lane], ["r1b", "r1c"])
        self.assertEqual([c["name"] for c in ag_lane], ["r1a"])

        with tempfile.TemporaryDirectory() as tmp:
            evo, tasks = self._make_evo(tmp, n_tasks=8, auto_fast_track=True)
            view_non_naive = {
                "incumbent": "inc_h",
                "rounds": [{
                    "generation": 1,
                    "finished": True,
                    "incumbent_after": "inc_h",
                    "template_attribution": {
                        "arms": {
                            "incumbent": {
                                "harness": "inc_h",
                                "tasks": {t.id: {"template": {"status": "ok", "score": 0.22}} for t in tasks},
                            }
                        }
                    },
                }],
            }
            baseline = {t.id: 0.23 for t in tasks}

            # Mixed stage -> splits cleanly into FT lane [r1b, r1c] + agent lane [r1a]
            ft, ag, j_inc = evo._relay_stage_lane_plan(
                3, [c_wf, c_tpl, c_doc], [], view_non_naive, stage_tasks=tasks[:4], incumbent_baseline=baseline
            )
            self.assertEqual([c["name"] for c in ft], ["r1b", "r1c"])
            self.assertEqual([c["name"] for c in ag], ["r1a"])
            self.assertTrue(j_inc)

            # Pure FT stage -> identical pure FT behavior
            ft_only, ag_empty, j_inc_ft = evo._relay_stage_lane_plan(
                3, [c_tpl, c_doc], [], view_non_naive, stage_tasks=tasks[:4], incumbent_baseline=baseline
            )
            self.assertEqual([c["name"] for c in ft_only], ["r1b", "r1c"])
            self.assertEqual(ag_empty, [])
            self.assertTrue(j_inc_ft)

            # Pure workflow stage -> identical pure agent behavior
            ft_empty, ag_only, j_inc_ag = evo._relay_stage_lane_plan(
                3, [c_wf], [], view_non_naive, stage_tasks=tasks[:4], incumbent_baseline=baseline
            )
            self.assertEqual(ft_empty, [])
            self.assertEqual([c["name"] for c in ag_only], ["r1a"])
            self.assertFalse(j_inc_ag)

            # Mixed stage when auto_fast_track=False -> stays pure agent lane
            evo_noft, _ = self._make_evo(tmp, n_tasks=8, auto_fast_track=False)
            ft_dis, ag_dis, _ = evo_noft._relay_stage_lane_plan(
                3, [c_wf, c_tpl], [], view_non_naive, stage_tasks=tasks[:4], incumbent_baseline=baseline
            )
            self.assertEqual(ft_dis, [])
            self.assertEqual([c["name"] for c in ag_dis], ["r1a", "r1b"])

    def test_relay_propose_split_lane_isolates_workflow_sibling_from_template_fast_track(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evo, tasks = self._make_evo(tmp, n_tasks=4, auto_fast_track=True)
            evo.config = EvolveConfig(
                suite="syn_split", generations=3, candidates=2, repeats=2, relay_stages=1, auto_fast_track=True
            )
            inc = _make_harness(root / "inc", name="inc", code="V = 0\n")
            c_wf_h = _make_harness(root / "wf", name="wf", code="V = 1\n")
            c_tpl_h = _make_harness(root / "tpl", name="tpl", code="V = 2\n")
            run_id = "evo:split_relay"
            with Ledger(evo.ledger_path) as db:
                db.append(run_id, "evolve_started", {
                    "config": evo.config.to_dict(),
                    "suite": {"id": "syn_split", "train": [t.id for t in tasks], "digest": "sd_split"},
                    "seed": {"digest": "seed0", "behavior": "b_seed0", "name": "seed"},
                })

            stage_found = [
                {
                    "name": "r1a", "label": "g2r1a", "digest": c_wf_h.digest, "behavior": "b_wf",
                    "template_only": False, "trivial_doc_edit": False, "harness": c_wf_h,
                },
                {
                    "name": "r1b", "label": "g2r1b", "digest": c_tpl_h.digest, "behavior": "b_tpl",
                    "template_only": True, "harness": c_tpl_h,
                },
            ]
            ft_seen_jobs: list[tuple[str, str | None]] = []
            agent_seen_cands: list[str] = []

            def _fake_ft(_rid, _gen, jobs, _snap, _pid, *, tasks=None, **_kw):
                for _h, role, cname in jobs:
                    ft_seen_jobs.append((role, cname))
                out = []
                for t in tasks or ():
                    for h_obj, role, cname in jobs:
                        sc = 0.21 if role == "incumbent" else 0.24
                        out.append(_make_ep(
                            f"ft:{role}:{cname}:{t.id}", t.id, sc,
                            harness=h_obj.digest, role=role, candidate=cname, fast_track=True, scored_start=True,
                        ))
                return out

            def _fake_relay_eps(_rid, _gen, _st, cands, _inc, st_tasks, need_inc, _snap, _pid):
                agent_seen_cands.extend(str(c["name"]) for c in cands)
                out = []
                for t in st_tasks:
                    if t in need_inc:
                        out.append(_make_ep(
                            f"ag:inc:{t.id}", t.id, 0.23, harness=inc.digest, role="incumbent", fast_track=False
                        ))
                    for c in cands:
                        out.append(_make_ep(
                            f"ag:{c['name']}:{t.id}", t.id, 0.20,
                            harness=c["harness"].digest, role="candidate", candidate=c["name"], fast_track=False,
                        ))
                return out

            # View with non-naive incumbent template (0.21 > 0.05) and partial agent baseline (missing t2, t3)
            view_start = {
                **evo.view(run_id),
                "incumbent": inc.digest,
                "rounds": [{
                    "generation": 1,
                    "finished": True,
                    "incumbent_after": inc.digest,
                    "template_attribution": {
                        "arms": {
                            "incumbent": {
                                "harness": inc.digest,
                                "tasks": {t.id: {"template": {"status": "ok", "score": 0.21}} for t in tasks},
                            }
                        }
                    },
                }],
            }
            snap = Snapshot(0, {t.id: None for t in tasks})
            state = State(2, inc.digest, set(), ())

            logged_stages: list[dict] = []
            orig_log = evo._log

            def _spy_log(rid, kind, body):
                if kind == "relay_stage_finished":
                    logged_stages.append(dict(body))
                return orig_log(rid, kind, body)

            with (
                patch.object(evo, "view", return_value=view_start),
                patch.object(evo, "_log", side_effect=_spy_log),
                patch.object(evo, "_base_measurement", return_value=None),
                patch.object(evo, "_orchestration_digest", return_value="o0"),
                patch.object(evo, "_load_relay_stage_checkpoints", return_value={}),
                patch.object(evo, "_incumbent_baseline", return_value={"syn:t0": 0.23, "syn:t1": 0.23}),
                patch.object(evo, "_incumbent_prior_entries", return_value={}),
                patch.object(evo, "_plan_relay_stage", return_value=("sp1", tasks, stage_found)),
                patch.object(evo, "_fast_track_templates", side_effect=_fake_ft),
                patch.object(evo, "_relay_episodes", side_effect=_fake_relay_eps),
                patch.object(evo, "_prefetch_round_v2_metadata", return_value={}),
                patch.object(evo, "_incumbent_is_naive_template", return_value=False),
                patch("ecogym.evolution.loop.resolve", side_effect=lambda d: {
                    inc.digest: inc, c_wf_h.digest: c_wf_h, c_tpl_h.digest: c_tpl_h
                }[d]),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"),
            ):
                promoted = evo._relay_propose(run_id, 2, inc, view_start, state, snap, "m0")

            # Pure-template r1b went ONLY to FT lane (with deterministic incumbent), NEVER to stochastic episodes!
            self.assertEqual(ft_seen_jobs, [("incumbent", None), ("candidate", "r1b")])
            # Substantive workflow r1a went ONLY to stochastic agent lane!
            self.assertEqual(agent_seen_cands, ["r1a"])
            self.assertEqual(len(logged_stages), 1)
            st_rec = logged_stages[0]
            self.assertTrue(st_rec.get("split_lane"))
            self.assertFalse(st_rec.get("fast_track"))
            self.assertEqual(st_rec["fast_track_candidates"], ["r1b"])
            self.assertEqual(st_rec["agent_candidates"], ["r1a"])
            # Merged ranking puts winning FT candidate r1b (+0.03) strictly ahead of regressing workflow r1a (-0.03)
            self.assertEqual([r["name"] for r in st_rec["ranking"]], ["r1b", "r1a"])
            self.assertEqual(st_rec["ranking"][0]["eval_lane"], "fast_track")
            self.assertEqual(st_rec["ranking"][1]["eval_lane"], "agent")
            # Baseline folding into checkpoint used agent incumbent (0.23), NOT FT template score (0.21)!
            ckpt_bl = st_rec["checkpoint"]["incumbent_baseline"]
            self.assertAlmostEqual(ckpt_bl["syn:t2"], 0.23, places=4)
            self.assertAlmostEqual(ckpt_bl["syn:t3"], 0.23, places=4)
            # Promoted finalist is r1b
            self.assertEqual([p["digest"] for p in promoted], [c_tpl_h.digest])

        # Verify _merge_split_lane_rankings handles constraint-first ordering cleanly
        merged = _merge_split_lane_rankings(
            [{"name": "ft_feas", "paired": 4, "total_tasks": 4, "feasible": True, "beats_incumbent": True,
              "robust_delta": 0.012, "mean_delta": 0.012, "win_rate": 1.0, "min_delta": 0.005, "mean_score": 0.24}],
            [{"name": "ag_infeas", "paired": 4, "total_tasks": 4, "feasible": False, "beats_incumbent": True,
              "robust_delta": 0.025, "mean_delta": 0.025, "win_rate": 1.0, "min_delta": 0.010, "mean_score": 0.26}],
            constraints_active=True,
        )
        self.assertEqual([r["name"] for r in merged], ["ft_feas", "ag_infeas"])


# ===========================================================================
# 2. Suite-Balanced Incumbent Pooling
# ===========================================================================


class TestV38SuiteBalancedIncumbentPooling(unittest.TestCase):
    def _make_evo(self, tmp: str, n_tasks: int = 8) -> tuple[Evolution, list]:
        tasks = [synthetic_task(id=f"syn:t{i}", dataset=f"g{i % 2}") for i in range(n_tasks)]
        suite = SimpleNamespace(
            id="syn_pool",
            title="syn_pool",
            train=[t.id for t in tasks],
            holdout=[],
            digest="sd_pool",
            gates=SuiteGates(min_delta=0.005, task_cap=0.03),
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        cfg = EvolveConfig(suite="syn_pool", generations=6, repeats=2, reuse_incumbent=True, concurrency=8)
        with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
            evo = Evolution(cfg, Path(tmp) / "ledger.sqlite3")
        return evo, tasks

    def test_half_suite_relay_incumbent_episodes_rejected_from_outer_full_suite_pool(self) -> None:
        """Reproduces V36 GH1 G3 Stg1 (4/8 tasks) -> G4 Outer [2,3] poisoning and verifies suite-balanced fix."""

        with tempfile.TemporaryDirectory() as tmp:
            evo, tasks = self._make_evo(tmp, n_tasks=8)
            inc = SimpleNamespace(digest="dig_g2a")
            snap = Snapshot(0, {t.id: None for t in tasks})

            # Gen 3 had ONLY Stage 1 non-FT (4/8 tasks: t0..t3) and Stage 2 was FT (0 non-FT incumbent eps)
            g3_half_relay_eps = [
                _make_ep(f"ep:g3s1:{tasks[i].id}", tasks[i].id, 0.35, harness="dig_g2a", extra={"relay_stage": 1})
                for i in range(4)
            ]
            g3_stage2_ft_eps = [
                _make_ep(f"ft:g3s2:{tasks[i].id}", tasks[i].id, 0.21, harness="dig_g2a", fast_track=True)
                for i in range(4, 8)
            ]
            view = {
                "rounds": [{
                    "generation": 3,
                    "finished": True,
                    "plan": {"measurement": "m1"},
                    "episodes": [],
                    "relay_stages": [
                        {"stage": 1, "finished": True, "measurement": "m1", "episodes": g3_half_relay_eps},
                        {"stage": 2, "finished": True, "fast_track": True, "measurement": "m1",
                         "episodes": g3_stage2_ft_eps},
                    ],
                }]
            }
            # Gen 4 Outer ran 2 replicates per task across all 8 tasks (16 total)
            cur_g4 = [
                _make_ep(f"ep:g4:{t.id}:r{r}", t.id, 0.22, harness="dig_g2a", rep=r)
                for t in tasks
                for r in range(2)
            ]
            with patch.object(evo, "_evaluation", return_value=object()):
                unbiased = evo._unbiased_incumbent_pool_entries(view, inc, snap, "m1", generation=4)
                pooled = evo._pool_incumbent_entries(view, inc, snap, "m1", generation=4, current_entries=cur_g4)
                # Intra-stage relay baseline STILL works cleanly for the 4 tasks covered in Gen 3 Stg 1!
                relay_bl = evo._incumbent_baseline(view, inc, snap, generation=4, measurement="m1")

            self.assertEqual(unbiased, {})
            self.assertEqual({tid: len(eps) for tid, eps in pooled.items()}, {t.id: 2 for t in tasks})
            self.assertEqual(sum(len(eps) for eps in pooled.values()), 16)
            self.assertEqual(set(relay_bl.keys()), {tasks[i].id for i in range(4)})

    def test_complete_kk_wave_admitted_with_equal_increment_and_uneven_wave_clamped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evo, tasks = self._make_evo(tmp, n_tasks=4)
            inc = SimpleNamespace(digest="dig_inc")
            snap = Snapshot(0, {t.id: None for t in tasks})

            # Gen 1 complete relay wave across Stage 1 (t0, t1) + Stage 2 (t2, t3) = 4/4 (100% of T)
            # Gen 2 uneven outer round (t0, t1 have 2 reps; t2, t3 have 1 rep) -> must admit ONLY +1 per task!
            view = {
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "plan": {"measurement": "m1"},
                        "episodes": [],
                        "relay_stages": [
                            {
                                "stage": 1, "finished": True, "measurement": "m1",
                                "episodes": [
                                    _make_ep(f"ep:g1s1:{tasks[i].id}", tasks[i].id, 0.22, harness="dig_inc")
                                    for i in range(2)
                                ],
                            },
                            {
                                "stage": 2, "finished": True, "measurement": "m1",
                                "episodes": [
                                    _make_ep(f"ep:g1s2:{tasks[i].id}", tasks[i].id, 0.22, harness="dig_inc")
                                    for i in range(2, 4)
                                ],
                            },
                        ],
                    },
                    {
                        "generation": 2,
                        "finished": True,
                        "plan": {"measurement": "m1"},
                        "episodes": [
                            _make_ep("ep:g2:t0:0", tasks[0].id, 0.23, harness="dig_inc", rep=0),
                            _make_ep("ep:g2:t0:1", tasks[0].id, 0.24, harness="dig_inc", rep=1),
                            _make_ep("ep:g2:t1:0", tasks[1].id, 0.23, harness="dig_inc", rep=0),
                            _make_ep("ep:g2:t1:1", tasks[1].id, 0.24, harness="dig_inc", rep=1),
                            _make_ep("ep:g2:t2:0", tasks[2].id, 0.23, harness="dig_inc", rep=0),
                            _make_ep("ep:g2:t3:0", tasks[3].id, 0.23, harness="dig_inc", rep=0),
                        ],
                    },
                ]
            }
            cur_g3 = [
                _make_ep(f"ep:g3:{t.id}:r{r}", t.id, 0.22, harness="dig_inc", rep=r)
                for t in tasks
                for r in range(2)
            ]
            with patch.object(evo, "_evaluation", return_value=object()):
                pooled = evo._pool_incumbent_entries(view, inc, snap, "m1", generation=3, current_entries=cur_g3)

            # Every task gets exactly 2 (cur) + 1 (Gen 2 clamped min) + 1 (Gen 1 complete relay) = 4 balanced reps!
            self.assertEqual({tid: len(eps) for tid, eps in pooled.items()}, {t.id: 4 for t in tasks})

            # Same-gen half-suite relay does NOT push an already-balanced [2,2,2,2] current round to [2,3]!
            view_cur_half = {
                "rounds": [{
                    "generation": 3,
                    "finished": False,
                    "relay_stages": [{
                        "stage": 1, "finished": True, "measurement": "m1",
                        "episodes": [
                            _make_ep(f"ep:g3s1:{tasks[i].id}", tasks[i].id, 0.30, harness="dig_inc")
                            for i in range(2)
                        ],
                    }],
                }]
            }
            with patch.object(evo, "_evaluation", return_value=object()):
                pooled_cur = evo._pool_incumbent_entries(
                    view_cur_half, inc, snap, "m1", generation=3, current_entries=cur_g3
                )
            self.assertEqual({tid: len(eps) for tid, eps in pooled_cur.items()}, {t.id: 2 for t in tasks})


# ===========================================================================
# 3. Outer auto_fast_track Rule 3b, Strong-Template Symmetry & 4-Ep Pre-Probe
# ===========================================================================


class TestV38AutoFastTrackSymmetryAndStallPreprobe(unittest.TestCase):
    def _build_voi_view(
        self,
        *,
        inc_tpl: float,
        inc_overs: list[float],
        cand_tpl: float | None = None,
        cand_overs: list[float] | None = None,
        cand_keep: float = 0.625,
        inc_keep: float = 0.25,
        cand_probe_rate: float = 1.0,
        inc_probe_rate: float = 1.0,
        cand_probe_failed: bool = False,
    ) -> dict:
        n = len(inc_overs)
        tids = [f"syn:t{i}" for i in range(n)]
        inc_tasks = {
            tid: {
                "template": {"status": "ok", "score": inc_tpl},
                "episode_mean": inc_tpl + ov,
                "episode_over_template": ov,
                "episode_count": 2,
                "scored_start_count": 2 if (idx / n) < inc_keep else 0,
            }
            for idx, (tid, ov) in enumerate(zip(tids, inc_overs, strict=True))
        }
        inc_p = {"probe_pass_rate": inc_probe_rate, "probe_passed": inc_probe_rate >= 1.0, "probe_status": "passed"}
        eps = [
            _make_ep(
                f"ep:i:{i}", tids[i % n], inc_tpl + inc_overs[i % n],
                harness="inc_h", role="incumbent",
                scored_start=(i < round(inc_keep * 2 * n)),
                extra={"probes": inc_p},
            )
            for i in range(2 * n)
        ]
        arms: dict = {"incumbent": {"harness": "inc_h", "tasks": inc_tasks}}
        cands: list = []
        if cand_tpl is not None and cand_overs is not None:
            cand_p = {
                "probe_pass_rate": cand_probe_rate,
                "probe_passed": not cand_probe_failed and cand_probe_rate >= 1.0,
                "probe_status": "failed" if cand_probe_failed else "passed",
            }
            cand_kept_n = round(cand_keep * 2 * n)
            cand_tasks = {
                tid: {
                    "template": {"status": "ok", "score": cand_tpl},
                    "episode_mean": cand_tpl + ov,
                    "episode_over_template": ov,
                    "episode_count": 2,
                    "scored_start_count": 2 if (idx * 2) < cand_kept_n else 0,
                }
                for idx, (tid, ov) in enumerate(zip(tids, cand_overs, strict=True))
            }
            arms["a"] = {"harness": "cand_h", "tasks": cand_tasks}
            cands.append({
                "name": "a",
                "digest": "cand_h",
                "template_only": True,
                "decision": {
                    "adopted": False,
                    "probe_pass_rate": cand_probe_rate,
                    "probe_feasible": not cand_probe_failed,
                },
            })
            eps.extend(
                _make_ep(
                    f"ep:c:{i}", tids[i % n], cand_tpl + cand_overs[i % n],
                    harness="cand_h", role="candidate", candidate="a",
                    scored_start=(i < cand_kept_n),
                    extra={"probes": cand_p},
                )
                for i in range(2 * n)
            )
        return {
            "incumbent": "inc_h",
            "rounds": [{
                "generation": 2,
                "finished": True,
                "incumbent_after": "inc_h",
                "plan": {"candidates": cands},
                "candidates": cands,
                "episodes": eps,
                "template_attribution": {"arms": arms},
            }],
        }

    def test_rule_3b_outlier_resistant_voi_breaks_single_spike_and_warmstart_deadlocks(self) -> None:
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)

        # 1) Single lucky incumbent task spike (+0.034 >= task_cap=0.03) with candidate saturation (62.5% keep,
        #    ep-tpl=+0.0004) MUST unlock Rule 3b!
        v_single_spike = self._build_voi_view(
            inc_tpl=0.217,
            inc_overs=[0.034, 0.003, 0.001, 0.002, 0.000, 0.002, -0.001, 0.004],
            cand_tpl=0.230,
            cand_overs=[0.001, 0.000, 0.000, 0.000, 0.001, 0.000, 0.000, 0.001],
            cand_keep=0.625,
        )
        ok_spike, why_spike = _auto_fast_track_status(
            v_single_spike, min_delta=0.005, task_cap=0.03, gate_policy=policy
        )
        self.assertTrue(ok_spike, why_spike)

        # 2) Saturated warm-start plateau: cand_tpl=0.368 < inc_tpl+0.0025 (0.370), 100% keep_start, 1 inc spike
        v_warmstart = self._build_voi_view(
            inc_tpl=0.370,
            inc_overs=[0.036, 0.001, 0.000, -0.001, 0.002, 0.000, 0.001, 0.000],
            cand_tpl=0.368,
            cand_overs=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            cand_keep=1.0,
        )
        ok_ws, why_ws = _auto_fast_track_status(v_warmstart, min_delta=0.005, task_cap=0.03, gate_policy=policy)
        self.assertTrue(ok_ws, why_ws)

        # 3) Negative guard: TWO incumbent tasks with strong upside (>= cap or high trimmed mean) -> stays False!
        v_two_spikes = self._build_voi_view(
            inc_tpl=0.217,
            inc_overs=[0.035, 0.032, 0.008, 0.007, 0.006, 0.006, 0.005, 0.007],
            cand_tpl=0.230,
            cand_overs=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            cand_keep=0.875,
        )
        self.assertFalse(_auto_fast_track_status(v_two_spikes, min_delta=0.005, task_cap=0.03, gate_policy=policy)[0])

        # 4) Negative guard: candidate fails probe gate -> stays False!
        v_bad_probe = self._build_voi_view(
            inc_tpl=0.217,
            inc_overs=[0.034, 0.002, 0.001, 0.000, 0.000, 0.001, 0.000, 0.002],
            cand_tpl=0.230,
            cand_overs=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            cand_keep=0.875,
            cand_probe_rate=0.50,
            cand_probe_failed=True,
        )
        self.assertFalse(_auto_fast_track_status(v_bad_probe, min_delta=0.005, task_cap=0.03, gate_policy=policy)[0])

    def test_strong_template_nondegrading_deterministic_superiority_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = synthetic_frame(160, seed=71)
            tasks = [synthetic_task(id=f"syn:t{i}", dataset=f"g{i % 2}") for i in range(8)]
            benches = {t.id: synthetic_bench(frame=frame, task=t) for t in tasks}
            suite = SimpleNamespace(
                id="syn_sym",
                title="syn_sym",
                train=[t.id for t in tasks],
                holdout=[],
                digest="sd_sym",
                gates=SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, test="signed_rank"),
                tasks=lambda kind="train": tasks if kind == "train" else [],
            )
            cfg = EvolveConfig(suite="syn_sym", generations=5, candidates=1, repeats=2)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")
            evo.benches = benches
            inc = _make_harness(root / "inc", name="inc", code="V = 1\n")
            cand = _make_harness(root / "cand", name="cand", code="V = 2\n")
            snap = Snapshot(0, {t.id: None for t in tasks})

            # Populate deterministic template evaluations: candidate strictly beats incumbent on 8/8 tasks (+0.015)
            evals_by_ep: dict[str, Evaluation] = {}
            entries: list[dict] = []
            for idx, t in enumerate(tasks):
                st = benches[t.id].stage("model_selection")
                ev_c = _make_stage_eval(st, 0.230 + 0.002 * idx, seed=200 + idx)
                ev_i = _make_stage_eval(st, 0.215 + 0.002 * idx, seed=300 + idx)
                c_ep_id = f"ep:c:{t.id}:0"
                i_ep_id = f"ep:i:{t.id}:0"
                evals_by_ep[c_ep_id] = ev_c
                evals_by_ep[i_ep_id] = ev_i
                entries.append(_make_ep(
                    c_ep_id, t.id, float(ev_c.score()), harness=cand.digest, role="candidate",
                    candidate="a", rep=0, scored_start=(idx < 5),  # 5/8 = 62.5% kept_start!
                ))
                entries.append(_make_ep(
                    i_ep_id, t.id, float(ev_i.score()), harness=inc.digest, role="incumbent",
                    candidate=None, rep=0, scored_start=True,
                ))

            def _fake_ft(_rid, _gen, jobs, _snap, _pid, *, tasks=None, **_kw):
                out = []
                for t in tasks or ():
                    idx = int(t.id.split("t")[-1])
                    st = benches[t.id].stage("model_selection")
                    for h_obj, role, cname in jobs:
                        sc = (0.230 if role == "candidate" else 0.215) + 0.002 * idx
                        ev = _make_stage_eval(st, sc, seed=(200 if role == "candidate" else 300) + idx)
                        ep_id = f"ft:{role}:{t.id}"
                        evals_by_ep[ep_id] = ev
                        out.append(_make_ep(
                            ep_id, t.id, float(ev.score()), harness=h_obj.digest,
                            role=role, candidate=cname, fast_track=True, scored_start=True,
                        ))
                return out

            stoch_dec = {
                "adopted": False,
                "reason": "interval_crosses_zero",
                "delta": 0.0091,
                "interval": [-0.0099, 0.0232],
                "tasks": [
                    {"task": t.id, "candidate": 0.230 + 0.002 * idx, "incumbent": 0.221 + 0.002 * idx, "passed": True}
                    for idx, t in enumerate(tasks)
                ],
                "probe_failures": {},
                "diagnostic_violations": {},
                "diagnostic_errors": {},
            }
            cand_rec = {"name": "a", "digest": cand.digest, "harness": cand, "template_only": True}

            with (
                patch.object(evo, "_evaluation", side_effect=lambda e: evals_by_ep[e["episode"]]),
                patch.object(evo, "_fast_track_templates", side_effect=_fake_ft),
                patch.object(evo, "_prefetch_round_v2_metadata", return_value={}),
            ):
                res = evo._check_deterministic_template_nondegrading_superiority(
                    "evo:sym", 5, inc, cand_rec, entries, stoch_dec, snap, "p5",
                    confidence=0.95, incumbent_is_naive_template=False,
                )
            self.assertIsNotNone(res)
            assert res is not None
            self.assertTrue(res["passed"])
            self.assertEqual(res["reason"], "improved")
            self.assertGreater(res["interval"][0], 0.0)
            self.assertGreater(res["delta"], 0.005)
            self.assertAlmostEqual(res["candidate_keep_rate"], 5.0 / 8.0, places=4)

            # Negative guard 1: non-template candidate -> None
            self.assertIsNone(evo._check_deterministic_template_nondegrading_superiority(
                "evo:sym", 5, inc, {**cand_rec, "template_only": False}, entries, stoch_dec, snap, "p5",
                confidence=0.95, incumbent_is_naive_template=False,
            ))
            # Negative guard 2: stochastic negative delta -> None
            self.assertIsNone(evo._check_deterministic_template_nondegrading_superiority(
                "evo:sym", 5, inc, cand_rec, entries, {**stoch_dec, "delta": -0.002}, snap, "p5",
                confidence=0.95, incumbent_is_naive_template=False,
            ))
            # Negative guard 3: hard probe gate failure -> None
            self.assertIsNone(evo._check_deterministic_template_nondegrading_superiority(
                "evo:sym", 5, inc, cand_rec, entries, {**stoch_dec, "reason": "probe_gate_failed:syn:t0"},
                snap, "p5", confidence=0.95, incumbent_is_naive_template=False,
            ))
            # Negative guard 4: naive incumbent template -> None
            self.assertIsNone(evo._check_deterministic_template_nondegrading_superiority(
                "evo:sym", 5, inc, cand_rec, entries, stoch_dec, snap, "p5",
                confidence=0.95, incumbent_is_naive_template=True,
            ))

    def test_probe_gate_stall_preserves_fast_track_and_4ep_voi_preprobe_gates_24ep_reset(self) -> None:
        # 1) Probe-blocked FT stall (e.g. 2/3 trailing FT rounds failed probe_gate_failed) stays in FT!
        agent_r1 = {
            "generation": 1,
            "finished": True,
            "incumbent_after": "inc_p",
            "episodes": [
                _make_ep(f"ep:g1:{i}", f"syn:t{i % 4}", 0.30, harness="inc_p", scored_start=True)
                for i in range(8)
            ],
            "template_attribution": {
                "arms": {
                    "incumbent": {
                        "harness": "inc_p",
                        "tasks": {
                            f"syn:t{i}": {
                                "template": {"status": "ok", "score": 0.30},
                                "episode_mean": 0.30,
                                "episode_over_template": 0.0,
                                "episode_count": 2,
                                "scored_start_count": 2,
                            }
                            for i in range(4)
                        },
                    }
                }
            },
        }
        probe_ft_rounds = [
            {
                "generation": g,
                "finished": True,
                "incumbent": "inc_p",
                "incumbent_after": "inc_p",
                "adopted": None,
                "plan": {"fast_track": True},
                "episodes": [_make_ep(f"ft:g{g}:t{i}", f"syn:t{i}", 0.30, harness="inc_p", fast_track=True)
                             for i in range(4)],
                "candidates": [{
                    "name": "a", "digest": f"c_{g}",
                    "decision": {
                        "adopted": False,
                        "reason": "probe_gate_failed:syn:t0" if g != 3 else "below_practical_delta",
                        "delta": 0.004,
                    },
                }],
            }
            for g in range(2, 2 + FAST_TRACK_STALL_RESET)
        ]
        v_probe_stall = {"incumbent": "inc_p", "rounds": [agent_r1, *probe_ft_rounds]}
        self.assertTrue(_fast_track_stall_is_probe_blocked(v_probe_stall))
        ok_ps, why_ps = _auto_fast_track_status(v_probe_stall, min_delta=0.005)
        self.assertTrue(ok_ps, why_ps)
        self.assertIn("探针", why_ps)

        # 2) Genuine plateau stall (neither shrinkage nor probe-blocked): _round_impl runs 4-ep VOI pre-probe FIRST!
        plateau_ft_rounds = [
            {
                "generation": g,
                "finished": True,
                "incumbent": "inc_p",
                "incumbent_after": "inc_p",
                "adopted": None,
                "plan": {"fast_track": True},
                "episodes": [_make_ep(f"ft:g{g}:t{i}", f"syn:t{i}", 0.30, harness="inc_p", fast_track=True)
                             for i in range(4)],
                "candidates": [{
                    "name": "a", "digest": f"c_{g}",
                    "decision": {"adopted": False, "reason": "below_practical_delta", "delta": 0.001},
                }],
            }
            for g in range(2, 2 + FAST_TRACK_STALL_RESET)
        ]
        tasks = [synthetic_task(id=f"syn:t{i}", dataset=f"g{i % 2}") for i in range(4)]
        suite = SimpleNamespace(
            id="syn_stall", title="syn_stall", train=[t.id for t in tasks], holdout=[], digest="sd_st",
            gates=SuiteGates(min_delta=0.005, task_cap=0.03),
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        def _run_stall_case(probe_positive: bool, expect_fast_track: bool) -> None:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg = EvolveConfig(
                    suite="syn_stall", generations=8, candidates=1, repeats=2,
                    auto_fast_track=True, relay_stages=1,
                )
                with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                    evo = Evolution(cfg, root / "ledger.sqlite3")
                inc_h = _make_harness(root / "inc", name="inc_p", code="V = 1\n")
                cand_h = _make_harness(root / "cand", name="cand_a", code="V = 2\n")
                run_id = "evo:stall_preprobe"
                with Ledger(evo.ledger_path) as db:
                    db.append(run_id, "evolve_started", {
                        "config": cfg.to_dict(),
                        "suite": {"id": "syn_stall", "train": [t.id for t in tasks], "digest": "sd_st"},
                        "seed": {"digest": "seed0", "behavior": "b_seed0", "name": "seed"},
                    })
                v_plateau = {
                    **evo.view(run_id),
                    "incumbent": inc_h.digest,
                    "rounds": [
                        {
                            **agent_r1,
                            "incumbent_after": inc_h.digest,
                            "episodes": [{**e, "harness": inc_h.digest} for e in agent_r1["episodes"]],
                            "template_attribution": {
                                "arms": {
                                    "incumbent": {
                                        "harness": inc_h.digest,
                                        "tasks": agent_r1["template_attribution"]["arms"]["incumbent"]["tasks"],
                                    }
                                }
                            },
                        },
                        *[
                            {
                                **r,
                                "incumbent": inc_h.digest,
                                "incumbent_after": inc_h.digest,
                                "episodes": [{**e, "harness": inc_h.digest} for e in r["episodes"]],
                            }
                            for r in plateau_ft_rounds
                        ],
                    ],
                }
                voi_probe_calls: list[str] = []
                ft_ran = False
                agent_ran = False

                def _fake_voi_probe(_rid, gen, _inc, _v, _snap, _m, *, reason="", min_delta=0.005):
                    voi_probe_calls.append(reason)
                    return {
                        "schema": "ecogym.voi-reprobe/1",
                        "generation": gen,
                        "incumbent": inc_h.digest,
                        "reason": reason,
                        "n_tasks": 4,
                        "n_episodes": 4,
                        "mean_tpl": 0.30,
                        "mean_over": 0.015 if probe_positive else 0.0,
                        "scored_start_rate": 0.25 if probe_positive else 1.0,
                        "probes_healthy": True,
                        "positive_voi": probe_positive,
                        "decision": "full_agent" if probe_positive else "fast_track",
                    }

                def _fake_ft(*_a, **_kw):
                    nonlocal ft_ran
                    ft_ran = True
                    return [
                        _make_ep(f"ft:i:{t.id}", t.id, 0.30, harness=inc_h.digest, role="incumbent", fast_track=True)
                        for t in tasks
                    ] + [
                        _make_ep(f"ft:c:{t.id}", t.id, 0.30, harness=cand_h.digest, role="candidate", candidate="a",
                                 fast_track=True)
                        for t in tasks
                    ]

                def _fake_eps(*_a, **_kw):
                    nonlocal agent_ran
                    agent_ran = True
                    return [
                        _make_ep(f"ag:i:{t.id}:r{r}", t.id, 0.30, harness=inc_h.digest, role="incumbent", rep=r)
                        for t in tasks for r in range(2)
                    ] + [
                        _make_ep(f"ag:c:{t.id}:r{r}", t.id, 0.30, harness=cand_h.digest, role="candidate",
                                 candidate="a", rep=r)
                        for t in tasks for r in range(2)
                    ]

                frame = synthetic_frame(120, seed=5)
                evo.benches = {t.id: synthetic_bench(frame=frame, task=t) for t in tasks}
                ev_const = _make_stage_eval(evo.benches[tasks[0].id].stage("model_selection"), 0.30, seed=1)
                eval_by_task = {
                    t.id: _make_stage_eval(evo.benches[t.id].stage("model_selection"), 0.30, seed=1 + i)
                    for i, t in enumerate(tasks)
                }
                with (
                    patch.object(evo, "_measurement", return_value="m_st"),
                    patch.object(evo, "_base_measurement", return_value=None),
                    patch.object(evo, "_orchestration_digest", return_value="o_st"),
                    patch.object(evo, "_run_incumbent_voi_probe", side_effect=_fake_voi_probe),
                    patch.object(evo, "_propose", return_value=[{
                        "name": "a", "digest": cand_h.digest, "harness": cand_h, "template_only": True,
                    }]),
                    patch.object(evo, "_fast_track_templates", side_effect=_fake_ft),
                    patch.object(evo, "_episodes", side_effect=_fake_eps),
                    patch.object(evo, "_evaluation", side_effect=lambda e: eval_by_task.get(e["task"], ev_const)),
                    patch.object(evo, "_prefetch_round_v2_metadata", return_value={}),
                    patch.object(evo, "_record_template_attribution"),
                    patch.object(evo, "_record_round_playbook"),
                    patch(
                        "ecogym.evolution.loop.resolve",
                        side_effect=lambda d: cand_h if d == cand_h.digest else inc_h,
                    ),
                ):
                    evo._round(run_id, v_plateau, State(2 + FAST_TRACK_STALL_RESET, inc_h.digest, set(), ()))

                self.assertEqual(len(voi_probe_calls), 1)
                self.assertIn("fast_track_stall_reset", voi_probe_calls[0])
                self.assertEqual(ft_ran, expect_fast_track)
                self.assertEqual(agent_ran, not expect_fast_track)

        _run_stall_case(False, True)
        _run_stall_case(True, False)


# ===========================================================================
# 4. Gen-0 Prior-Run Reuse, Per-Mode Duration, Adaptive Reserve & S1 Cross-Check
# ===========================================================================


class TestV38Gen0ReusePerModeDurationAdaptiveReserveAndS1Crosscheck(unittest.TestCase):
    def test_gen0_prior_run_episode_reuse_matches_exact_4tuple_and_blocks_mismatches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            frame = synthetic_frame(140, seed=91)
            tasks = [synthetic_task(id=f"syn:t{i}", dataset=f"g{i % 2}") for i in range(2)]
            benches = {t.id: synthetic_bench(frame=frame, task=t) for t in tasks}
            suite = SimpleNamespace(
                id="syn_g0", title="syn_g0", train=[t.id for t in tasks], holdout=[], digest="sd_g0",
                gates=SuiteGates(), tasks=lambda kind="train": tasks if kind == "train" else [],
            )
            inc_h = _make_harness(root / "inc_warm", name="warm_champ", code="V = 42\n")
            mt_cfg_a = EvolveConfig(
                suite="syn_g0", harness=inc_h.digest, generations=3, repeats=2, concurrency=4,
                minutes=35.0, tokens=500_000, model="deepseek-v4-pro",
                use_prior_runs=True, reuse_incumbent=True, model_tools_enabled=False,
            )
            # Save real predictions on disk and seed a prior evolution run whose final round adopted inc_h
            # (so inc_h's episodes had role="candidate", matching GH1 Phase 1 -> Phase 2b warm-start!).
            prior_eps: list[dict] = []
            with Ledger(lp) as db:
                db.append("evo:prior1", "evolve_started", {
                    "config": mt_cfg_a.to_dict(),
                    "suite": {"id": "syn_g0", "train": [t.id for t in tasks], "digest": "sd_g0"},
                    "seed": {"digest": "seed_old", "behavior": "b_old", "name": "seed"},
                })
                db.append("evo:prior1", "round_started", {"generation": 3, "incumbent": "seed_old"})
                db.append("evo:prior1", "round_planned", {
                    "id": "plan_prior3", "generation": 3, "incumbent": "seed_old",
                    "measurement": "meas_old_code_v32", "candidates": [{"name": "a", "digest": inc_h.digest}],
                    "fast_track": False, "expert_until": 0, "guidance": {t.id: None for t in tasks},
                })
                for idx, t in enumerate(tasks):
                    st = benches[t.id].stage("model_selection")
                    for r in range(2):
                        ep_id = f"ep:prior1:{t.id}:r{r}"
                        ev = _make_stage_eval(st, 0.37 + 0.01 * r, seed=500 + idx * 10 + r)
                        pp = root / f"prior_{t.id.replace(':', '_')}_r{r}.npz"
                        save_predictions(pp, benches[t.id], ev)
                        pd = file_digest(pp)
                        db.append(ep_id, "episode_started", {
                            "task_id": t.id,
                            "bench": benches[t.id].identity,
                            "judge_protocol": JUDGE_PROTOCOL,
                            "harness": {"digest": inc_h.digest, "name": inc_h.name},
                            "model": "deepseek-v4-pro",
                            "minutes": 35.0,
                            "tokens": 500_000,
                            "limits": asdict(Limits()),
                            "local_selection": mt_cfg_a.local_selection,
                            "context": {
                                "evolution": "evo:prior1", "generation": 3, "role": "candidate", "replicate": r,
                            },
                        })
                        prior_eps.append(_make_ep(
                            ep_id, t.id, float(ev.score()), harness=inc_h.digest,
                            role="candidate", candidate="a", rep=r, status="finished",
                            extra={"predictions": str(pp), "predictions_digest": pd},
                        ))
                db.append("evo:prior1", "episodes_finished", {"generation": 3, "episodes": prior_eps})
                db.append("evo:prior1", "round_finished", {
                    "generation": 3, "incumbent": inc_h.digest, "adopted": "a", "outcome": "adopted",
                })

            # 1) Warm-start run with use_prior_runs=True reuses ALL 4 prior episodes on Gen 0 (0 new episodes!)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(mt_cfg_a, lp)
            evo.benches = benches
            snap = Snapshot(0, {t.id: None for t in tasks})
            res = evo._reusable_prior_run_gen0_episodes(
                "evo:warm2", inc_h, snap, "meas_new_code_v38", required_repeats=2
            )
            self.assertIsNotNone(res)
            assert res is not None
            reused_entries, remaining = res
            self.assertIsNone(remaining)
            self.assertEqual(len(reused_entries), 4)
            self.assertTrue(all(e["role"] == "incumbent" and e["reused"] and e["reused_from_run"] == "evo:prior1"
                                for e in reused_entries))

            # Verify Gen 1 unbiased pool sees Gen 0's reused_from_run episodes cleanly (deduplicated once)!
            view_g1 = {
                "rounds": [{
                    "generation": 0, "finished": True,
                    "plan": {"measurement": "meas_new_code_v38"},
                    "episodes": reused_entries,
                }]
            }
            unbiased_g1 = evo._unbiased_incumbent_pool_entries(view_g1, inc_h, snap, "meas_new_code_v38", generation=1)
            self.assertEqual({tid: len(eps) for tid, eps in unbiased_g1.items()}, {t.id: 2 for t in tasks})

            # 2) Negative guard: use_prior_runs=False -> returns None!
            cfg_no_prior = EvolveConfig.from_dict({**mt_cfg_a.to_dict(), "use_prior_runs": False})
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo_no_prior = Evolution(cfg_no_prior, lp)
            evo_no_prior.benches = benches
            self.assertIsNone(evo_no_prior._reusable_prior_run_gen0_episodes(
                "evo:warm3", inc_h, snap, "meas_new_code_v38", required_repeats=2
            ))

            # 3) Negative guard: mismatched model_tools_digest (Mode B vs Mode A) -> returns None!
            cfg_modeb = EvolveConfig.from_dict(
                {**mt_cfg_a.to_dict(), "model_tools_enabled": True, "model_device": "cpu"}
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo_modeb = Evolution(cfg_modeb, lp)
            evo_modeb.benches = benches
            self.assertIsNone(evo_modeb._reusable_prior_run_gen0_episodes(
                "evo:warm4", inc_h, snap, "meas_modeb", required_repeats=2
            ))

            # 4) Negative guard: mismatched bench_digest -> returns None!
            other_frame = synthetic_frame(140, seed=999)
            evo.benches = {t.id: synthetic_bench(frame=other_frame, task=t) for t in tasks}
            self.assertIsNone(evo._reusable_prior_run_gen0_episodes(
                "evo:warm5", inc_h, snap, "meas_new_code_v38", required_repeats=2
            ))

            # 5) Mode B exact model_tools_digest match succeeds when both prior & current share identical config!
            mt_cond = canonical_model_tools_conditions(ModelToolsConfig(model_tools_enabled=True, model_device="cpu"))
            self.assertEqual(model_tools_digest(cfg_modeb), model_tools_digest(mt_cond))
            evo_modeb.benches = benches
            with Ledger(lp) as db:
                db.append("evo:prior_mb", "evolve_started", {
                    "config": cfg_modeb.to_dict(),
                    "suite": {"id": "syn_g0", "train": [t.id for t in tasks], "digest": "sd_g0"},
                    "seed": {"digest": inc_h.digest, "behavior": "b", "name": "s"},
                })
                mb_eps = []
                for idx, t in enumerate(tasks):
                    st = benches[t.id].stage("model_selection")
                    for r in range(2):
                        ep_id = f"ep:mb:{t.id}:r{r}"
                        ev = _make_stage_eval(st, 0.38, seed=700 + idx * 10 + r)
                        pp = root / f"mb_{t.id.replace(':', '_')}_r{r}.npz"
                        save_predictions(pp, benches[t.id], ev)
                        pd = file_digest(pp)
                        db.append(ep_id, "episode_started", {
                            "task_id": t.id, "bench": benches[t.id].identity,
                            "judge_protocol": evo_modeb._judge_protocol(),
                            "harness": {"digest": inc_h.digest}, "model": "deepseek-v4-pro",
                            "minutes": 35.0, "tokens": 500_000, "limits": asdict(Limits()),
                            "local_selection": cfg_modeb.local_selection, "model_tools": mt_cond,
                            "context": {
                                "evolution": "evo:prior_mb", "generation": 0, "role": "incumbent", "replicate": r,
                            },
                        })
                        mb_eps.append(_make_ep(
                            ep_id, t.id, float(ev.score()), harness=inc_h.digest, role="incumbent", rep=r,
                            extra={
                                "predictions": str(pp), "predictions_digest": pd,
                                "judge_protocol": evo_modeb._judge_protocol(),
                            },
                        ))
                db.append("evo:prior_mb", "round_started", {"generation": 0, "incumbent": inc_h.digest})
                db.append("evo:prior_mb", "round_planned", {
                    "id": "p_mb0", "generation": 0, "incumbent": inc_h.digest, "measurement": "m_mb0",
                    "candidates": [], "fast_track": False, "expert_until": 0, "guidance": {t.id: None for t in tasks},
                })
                db.append("evo:prior_mb", "episodes_finished", {"generation": 0, "episodes": mb_eps})
                db.append("evo:prior_mb", "round_finished", {"generation": 0, "incumbent": inc_h.digest})

            res_mb = evo_modeb._reusable_prior_run_gen0_episodes(
                "evo:warm_mb2", inc_h, snap, "m_mb_new", required_repeats=2
            )
            self.assertIsNotNone(res_mb)
            assert res_mb is not None
            self.assertIsNone(res_mb[1])
            self.assertEqual(len(res_mb[0]), 4)

            # 6) End-to-end Gen 0 _round with use_prior_runs=True runs ZERO new episodes!
            evo.benches = benches
            warm_rid = "evo:warm_e2e_g0"
            with Ledger(lp) as db:
                db.append(warm_rid, "evolve_started", {
                    "config": mt_cfg_a.to_dict(),
                    "suite": {"id": "syn_g0", "train": [t.id for t in tasks], "digest": "sd_g0"},
                    "seed": {"digest": inc_h.digest, "behavior": "b_warm", "name": inc_h.name},
                })
            run_pool_specs: list = []
            with (
                patch("ecogym.evolution.loop.resolve", return_value=inc_h),
                patch("ecogym.evolution.loop.behavior_digest", return_value="b_warm"),
                patch.object(evo, "_measurement", return_value="meas_new_code_v38"),
                patch.object(evo, "_base_measurement", return_value=None),
                patch.object(evo, "_orchestration_digest", return_value="o_g0"),
                patch.object(evo, "_run_episode_pool", side_effect=lambda batch, *a, **kw: (
                    run_pool_specs.extend(batch) or []
                )),
                patch.object(evo, "_prefetch_round_v2_metadata", return_value={}),
                patch.object(evo, "_record_template_attribution"),
            ):
                v_w = evo.view(warm_rid)
                evo._round(warm_rid, v_w, evo.state(v_w))
            self.assertEqual(run_pool_specs, [])
            v_after = evo.view(warm_rid)
            self.assertTrue(v_after["rounds"][0]["finished"])
            self.assertTrue(v_after["rounds"][0]["plan"].get("incumbent_reused"))
            self.assertEqual(len(v_after["rounds"][0]["episodes"]), 4)

    def test_per_mode_round_duration_prevents_stale_agent_estimate_stopping_fast_track_early(self) -> None:
        """Reproduces GH1 dd12 stopping with 5.23h left due to 19,271s agent estimate when FT takes ~25m."""

        cfg = EvolveConfig(
            suite="syn_dur", generations=10, candidates=2, repeats=2, concurrency=8,
            relay_stages=2, evolver_minutes=75.0, minutes=35.0, auto_fast_track=True,
            auto_verify_on_finish=True, deadline_unix=time.time() + 18_822.0,  # 5.23h remaining!
        )
        view_heavy_agent = {
            "suite": {"train": [f"syn:t{i}" for i in range(8)], "holdout_tasks": 2},
            "rounds": [
                {
                    "generation": g, "finished": True, "wall_seconds": 19_271.0,
                    "plan": {"fast_track": False},
                    "relay_stages": [{"stage": 1, "fast_track": False, "episodes": []}],
                    "episodes": [_make_ep(f"ep:g{g}:0", "syn:t0", 0.35, seconds=2100.0)],
                }
                for g in (1, 2, 3)
            ],
        }
        est_ft = estimate_upcoming_round_seconds(
            view_heavy_agent, cfg, generation=4, fast_track_expected=True, n_tasks=8
        )
        est_ag = estimate_upcoming_round_seconds(
            view_heavy_agent, cfg, generation=4, fast_track_expected=False, n_tasks=8, stage_fast=False
        )
        self.assertLess(est_ft, 3600.0)
        self.assertGreaterEqual(est_ag, 19_000.0)

        # In FT regime with 5.23h remaining, _deadline_wind_down_needed MUST NOT stop early!
        tasks = [synthetic_task(id=f"syn:t{i}", dataset="g0") for i in range(8)]
        suite = SimpleNamespace(
            id="syn_dur", title="syn_dur", train=[t.id for t in tasks], holdout=["h0", "h1"], digest="sd_d",
            gates=SuiteGates(), tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, Path(tmp) / "l.sqlite3")
            with patch.object(evo, "_fast_track_regime", return_value=True):
                self.assertIsNone(evo._deadline_wind_down_needed(view_heavy_agent, generation=4))
            # In stochastic agent mode with only 5.23h remaining (< 19271s + reserve), it DOES wind down cleanly!
            with patch.object(evo, "_fast_track_regime", return_value=False):
                wd = evo._deadline_wind_down_needed(view_heavy_agent, generation=4)
            self.assertIsNotNone(wd)
            assert wd is not None
            self.assertEqual(wd["estimated_round_mode"], "agent")
            self.assertLess(wd["estimated_ft_round_seconds"], 3600.0)
            self.assertGreaterEqual(wd["estimated_agent_round_seconds"], 19_000.0)

        # Fast-relay agent mode (stage_fast=True) must NOT inherit 19,271s from stochastic-relay rounds!
        est_fast_relay = estimate_upcoming_round_seconds(
            view_heavy_agent, cfg, generation=4, fast_track_expected=False, n_tasks=8, stage_fast=True
        )
        self.assertLess(est_fast_relay, est_ag)

    def test_adaptive_holdout_verify_reserve_sizes_from_observed_p90_and_retry_slot(self) -> None:
        cfg = EvolveConfig(
            suite="syn_res", minutes=35.0, repeats=2, concurrency=12,
            auto_verify_on_finish=True, holdout_verify_reserve_seconds=2400.0,
        )
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ECOGYM_HOLDOUT_RESERVE_MINUTES", None)
            # 1) No real episodes yet -> V40 R=4 target on C=12, 2 arms, 2 holdout -> 2 waves (2*2100 + 900 = 5100s)
            v_empty = {"suite": {"holdout_tasks": 2}, "rounds": []}
            self.assertEqual(compute_holdout_verify_reserve_seconds(cfg, v_empty, assume_two_arms=True), 5100.0)

            # 2) Observed 429 throttle extensions stretching p90 to ~2980s (49.7m):
            #    waves=1 -> 1*p90 + 1 retry slot (p90) + 300s >= 6000s, bounded <= 9000s!
            stretched_durs = [2150.0, 2200.0, 2400.0, 2600.0, 2860.0, 2919.0, 2980.0, 3042.0]
            v_throttled = {
                "suite": {"holdout_tasks": 2},
                "rounds": [{
                    "generation": 1, "finished": True,
                    "episodes": [
                        _make_ep(f"ep:th:{i}", f"syn:t{i}", 0.25, seconds=d)
                        for i, d in enumerate(stretched_durs)
                    ],
                }],
            }
            res_th = compute_holdout_verify_reserve_seconds(cfg, v_throttled, assume_two_arms=True)
            self.assertGreater(res_th, 6000.0)
            self.assertLessEqual(res_th, 9000.0)

            # 3) Multi-wave extreme case bounded cleanly at cap (<= 9000s)
            cfg_low_c = EvolveConfig(
                suite="syn_res", minutes=45.0, repeats=2, concurrency=2,
                auto_verify_on_finish=True, holdout_verify_reserve_seconds=2400.0,
            )
            res_cap = compute_holdout_verify_reserve_seconds(cfg_low_c, v_throttled, assume_two_arms=True)
            self.assertEqual(res_cap, 9000.0)

    def test_s1_crosscheck_hook_drops_regressing_survivor_and_promotes_generalizing_survivor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = [synthetic_task(id=f"syn:t{i}", dataset=f"g{i % 2}") for i in range(4)]
            suite = SimpleNamespace(
                id="syn_xc", title="syn_xc", train=[t.id for t in tasks], holdout=[], digest="sd_xc",
                gates=SuiteGates(min_delta=0.005, task_cap=0.03),
                tasks=lambda kind="train": tasks if kind == "train" else [],
            )
            cfg = EvolveConfig(suite="syn_xc", generations=3, candidates=2, repeats=2, relay_stages=2)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")

            inc_h = _make_harness(root / "inc", name="inc", code="V = 0\n")
            s1_bad_h = _make_harness(root / "s1_bad", name="s1_bad", code="V = 1\n")
            s1_good_h = _make_harness(root / "s1_good", name="s1_good", code="V = 2\n")
            run_id = "evo:s1_xc"
            with Ledger(evo.ledger_path) as db:
                db.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": "syn_xc", "train": [t.id for t in tasks], "digest": "sd_xc"},
                    "seed": {"digest": "seed0", "behavior": "b_seed0", "name": "seed"},
                })

            # Stage 2 already has deterministic FT incumbent entries on t2, t3 -> reused without re-judging incumbent!
            completed_stages = [
                {"stage": 1, "tasks": [tasks[0].id, tasks[1].id], "finished": True, "episodes": []},
                {
                    "stage": 2,
                    "tasks": [tasks[2].id, tasks[3].id],
                    "finished": True,
                    "fast_track": True,
                    "episodes": [
                        _make_ep(f"ft:s2:inc:{t.id}", t.id, 0.30, harness=inc_h.digest, role="incumbent",
                                 fast_track=True, scored_start=True)
                        for t in tasks[2:]
                    ],
                },
            ]
            s1_bad_item = {
                "name": "r1a", "label": "g1r1a", "digest": s1_bad_h.digest, "behavior": "b_bad",
                "template_only": True,
                "relay_origin": {"stage": 1, "stages_tested": [1], "name": "r1a", "label": "g1r1a"},
            }
            s1_good_item = {
                "name": "r1b", "label": "g1r1b", "digest": s1_good_h.digest, "behavior": "b_good",
                "template_only": True,
                "relay_origin": {"stage": 1, "stages_tested": [1], "name": "r1b", "label": "g1r1b"},
            }
            duck_selected = _FinalistListWithCrosscheck([], crosscheck_candidates=[s1_bad_item, s1_good_item])

            xc_seen_jobs: list[tuple[str, str]] = []

            def _fake_ft(_rid, _gen, jobs, _snap, _pid, *, tasks=None, **_kw):
                out = []
                for h_obj, role, cname in jobs:
                    xc_seen_jobs.append((role, h_obj.digest))
                    for t in tasks or ():
                        # s1_bad regresses (-0.02), s1_good generalizes (+0.025) on Stage 2!
                        sc = 0.28 if h_obj.digest == s1_bad_h.digest else 0.325
                        out.append(_make_ep(
                            f"xc:{cname}:{t.id}", t.id, sc, harness=h_obj.digest,
                            role=role, candidate=cname, fast_track=True, scored_start=True,
                        ))
                return out

            with (
                patch("ecogym.evolution.loop.select_finalists", return_value=duck_selected),
                patch("ecogym.evolution.loop.resolve", side_effect=lambda d: {
                    inc_h.digest: inc_h, s1_bad_h.digest: s1_bad_h, s1_good_h.digest: s1_good_h
                }[d]),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"),
                patch.object(evo, "_fast_track_templates", side_effect=_fake_ft),
                patch.object(evo, "_incumbent_is_naive_template", return_value=False),
            ):
                promoted = evo._promote_relay_finalists(
                    run_id, 1, inc_h, completed_stages,
                    view=evo.view(run_id), snapshot=Snapshot(0, {t.id: None for t in tasks}), measurement="m0",
                )

            # Incumbent was reused from Stage 2 FT entries (NOT re-judged); only S1 survivors were cross-checked!
            self.assertEqual([r for r, _ in xc_seen_jobs], ["candidate", "candidate"])
            # Regressing s1_bad was DROPPED; generalizing s1_good was PROMOTED with Stage 2 crosscheck metadata!
            self.assertEqual([p["digest"] for p in promoted], [s1_good_h.digest])
            ro = promoted[0]["relay_origin"]
            self.assertEqual(ro["stages_tested"], [1, 2])
            self.assertTrue(ro["final_stage_crosscheck"]["passed"])
            self.assertAlmostEqual(ro["final_stage_crosscheck"]["mean_delta"], 0.025, places=4)

            # Also verify per-item `needs_final_stage_crosscheck=True` flag drops a regressing survivor!
            flagged_only = [{**s1_bad_item, "needs_final_stage_crosscheck": True}]
            with (
                patch("ecogym.evolution.loop.select_finalists", return_value=flagged_only),
                patch("ecogym.evolution.loop.resolve", side_effect=lambda d: {
                    inc_h.digest: inc_h, s1_bad_h.digest: s1_bad_h
                }[d]),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"),
                patch.object(evo, "_fast_track_templates", side_effect=_fake_ft),
                patch.object(evo, "_incumbent_is_naive_template", return_value=False),
            ):
                promoted_flagged = evo._promote_relay_finalists(
                    run_id, 2, inc_h, completed_stages,
                    view=evo.view(run_id), snapshot=Snapshot(0, {t.id: None for t in tasks}), measurement="m0",
                )
            self.assertEqual(promoted_flagged, [])

    def test_p1_1_s1_crosscheck_preserves_non_ft_workflow_finalists_and_checks_only_ft_items(self) -> None:
        """Non-FT workflow/shell/agent_tool S1 finalists (template_only=False) must NEVER be sent to
        template-only _fast_track_templates or killed on unchanged-template mean_d == 0.0."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = [synthetic_task(id=f"syn:t{i}", dataset=f"g{i % 2}") for i in range(4)]
            suite = SimpleNamespace(
                id="syn_xc_wf", title="syn_xc_wf", train=[t.id for t in tasks], holdout=[], digest="sd_xc_wf",
                gates=SuiteGates(min_delta=0.005, task_cap=0.03),
                tasks=lambda kind="train": tasks if kind == "train" else [],
            )
            cfg = EvolveConfig(suite="syn_xc_wf", generations=3, candidates=3, repeats=2, relay_stages=2)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")

            inc_h = _make_harness(root / "inc", name="inc", code="V = 0\n")
            s2_ok_h = _make_harness(root / "s2_ok", name="s2_ok", code="V = 1\n")
            # Workflow S1 finalist has an UNCHANGED template relative to incumbent (mean_d == 0.0 in FT!)
            s1_wf_h = _make_harness(root / "s1_wf", name="s1_wf", code="V = 0\n")
            (s1_wf_h.root / "instructions.md").write_text("Improved workflow instructions.\n", encoding="utf-8")
            s1_wf_h = Harness.load(s1_wf_h.root)
            s1_ft_bad_h = _make_harness(root / "s1_ft_bad", name="s1_ft_bad", code="V = 2\n")
            s1_ft_good_h = _make_harness(root / "s1_ft_good", name="s1_ft_good", code="V = 3\n")

            run_id = "evo:s1_xc_wf"
            with Ledger(evo.ledger_path) as db:
                db.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": "syn_xc_wf", "train": [t.id for t in tasks], "digest": "sd_xc_wf"},
                    "seed": {"digest": "seed0", "behavior": "b_seed0", "name": "seed"},
                })

            completed_stages = [
                {"stage": 1, "tasks": [tasks[0].id, tasks[1].id], "finished": True, "episodes": []},
                {
                    "stage": 2,
                    "tasks": [tasks[2].id, tasks[3].id],
                    "finished": True,
                    "fast_track": True,
                    "episodes": [
                        _make_ep(f"ft:s2:inc:{t.id}", t.id, 0.30, harness=inc_h.digest, role="incumbent",
                                 fast_track=True, scored_start=True)
                        for t in tasks[2:]
                    ],
                },
            ]
            r1a_s2 = {
                "name": "r1a", "label": "g1r1a", "digest": s2_ok_h.digest, "behavior": "b_s2_ok",
                "template_only": True, "needs_final_stage_crosscheck": False,
                "relay_origin": {
                    "stage": 2, "stages_tested": [1, 2], "name": "r1a", "label": "g1r1a",
                    "needs_final_stage_crosscheck": False,
                },
            }
            r1b_wf = {
                "name": "r1b", "label": "g1r1b", "digest": s1_wf_h.digest, "behavior": "b_wf",
                "template_only": False, "trivial_doc_edit": False, "needs_final_stage_crosscheck": True,
                "relay_origin": {
                    "stage": 1, "stages_tested": [1], "name": "r1b", "label": "g1r1b",
                    "needs_final_stage_crosscheck": True,
                },
            }
            # Case 1 (exact live repro): verified S2 finalist + unverified S1 workflow finalist only ->
            # _fast_track_templates must NOT even be called, and r1b_wf is preserved!
            sel_wf_only = _FinalistListWithCrosscheck([r1a_s2, r1b_wf], crosscheck_candidates=[r1b_wf])
            with patch.object(
                evo, "_fast_track_templates", side_effect=AssertionError("must not FT-crosscheck non-FT workflow")
            ):
                kept = evo._crosscheck_unverified_s1_finalists(
                    run_id, 1, inc_h, completed_stages, sel_wf_only, limit=2,
                    view=evo.view(run_id), snapshot=Snapshot(0, {t.id: None for t in tasks}), measurement="m0",
                )
            self.assertEqual([it["digest"] for it in kept], [s2_ok_h.digest, s1_wf_h.digest])

            # Case 2 (mixed S1 FT + workflow): FT checks ONLY s1_ft_bad and s1_ft_good (NEVER s1_wf);
            # s1_ft_bad is dropped, s1_wf is preserved, and s1_ft_good passes with Stage 2 crosscheck metadata!
            s1_ft_bad_item = {
                "name": "r1c", "label": "g1r1c", "digest": s1_ft_bad_h.digest, "behavior": "b_ft_bad",
                "template_only": True, "needs_final_stage_crosscheck": True,
                "relay_origin": {
                    "stage": 1, "stages_tested": [1], "name": "r1c", "label": "g1r1c",
                    "needs_final_stage_crosscheck": True,
                },
            }
            s1_ft_good_item = {
                "name": "r1d", "label": "g1r1d", "digest": s1_ft_good_h.digest, "behavior": "b_ft_good",
                "template_only": True, "needs_final_stage_crosscheck": True,
                "relay_origin": {
                    "stage": 1, "stages_tested": [1], "name": "r1d", "label": "g1r1d",
                    "needs_final_stage_crosscheck": True,
                },
            }
            sel_mixed = _FinalistListWithCrosscheck(
                [s1_ft_bad_item, r1b_wf, s1_ft_good_item],
                crosscheck_candidates=[s1_ft_bad_item, r1b_wf, s1_ft_good_item],
            )
            checked_digests: list[str] = []

            def _fake_ft_mixed(_rid, _gen, jobs, _snap, _pid, *, tasks=None, **_kw):
                out = []
                for h_obj, role, cname in jobs:
                    checked_digests.append(h_obj.digest)
                    for t in tasks or ():
                        sc = 0.28 if h_obj.digest == s1_ft_bad_h.digest else 0.33
                        out.append(_make_ep(
                            f"xc:{cname}:{t.id}", t.id, sc, harness=h_obj.digest,
                            role=role, candidate=cname, fast_track=True, scored_start=True,
                        ))
                return out

            harness_map = {
                inc_h.digest: inc_h, s1_wf_h.digest: s1_wf_h,
                s1_ft_bad_h.digest: s1_ft_bad_h, s1_ft_good_h.digest: s1_ft_good_h,
            }
            with (
                patch("ecogym.evolution.loop.resolve", side_effect=lambda d: harness_map[d]),
                patch.object(evo, "_fast_track_templates", side_effect=_fake_ft_mixed),
            ):
                kept_mixed = evo._crosscheck_unverified_s1_finalists(
                    run_id, 1, inc_h, completed_stages, sel_mixed, limit=3,
                    view=evo.view(run_id), snapshot=Snapshot(0, {t.id: None for t in tasks}), measurement="m0",
                )
            self.assertEqual(checked_digests, [s1_ft_bad_h.digest, s1_ft_good_h.digest])
            self.assertNotIn(s1_wf_h.digest, checked_digests)
            self.assertEqual([it["digest"] for it in kept_mixed], [s1_wf_h.digest, s1_ft_good_h.digest])
            self.assertEqual(kept_mixed[1]["relay_origin"]["stages_tested"], [1, 2])
            self.assertTrue(kept_mixed[1]["relay_origin"]["final_stage_crosscheck"]["passed"])

    def test_p1_2_promote_relay_finalists_passes_isolated_incumbent_template_probes(self) -> None:
        """_promote_relay_finalists must pass deterministic FT incumbent_template_probes alongside stochastic
        incumbent_probes so split-lane FT finalists stay feasible against their FT incumbent baseline."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t1 = synthetic_task(id="syn:t0", dataset="g0")
            t1_with_probe = SimpleNamespace(id=t1.id, dataset="g0", probes=({"name": "p1"},))
            suite = SimpleNamespace(
                id="syn_split_fin", title="syn_split_fin", train=[t1.id], holdout=[], digest="sd_sf",
                gates=SuiteGates(min_delta=0.005, task_cap=0.03, require_probes=True, min_probe_pass_rate=0.60),
                tasks=lambda kind="train": [t1_with_probe] if kind == "train" else [],
            )
            cfg = EvolveConfig(suite="syn_split_fin", generations=2, candidates=2, repeats=1, relay_stages=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")

            inc_h = _make_harness(root / "inc", name="inc", code="V = 0\n")
            ft_h = _make_harness(root / "ft_cand", name="ft_cand", code="V = 1\n")
            ag_h = _make_harness(root / "ag_cand", name="ag_cand", code="V = 2\n")
            run_id = "evo:split_fin"
            with Ledger(evo.ledger_path) as db:
                db.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": "syn_split_fin", "train": [t1.id], "digest": "sd_sf"},
                    "seed": {"digest": "seed0", "behavior": "b_seed0", "name": "seed"},
                })

            completed_stages = [{
                "stage": 1,
                "tasks": [t1.id],
                "finished": True,
                "fast_track": False,
                "candidates": [
                    {
                        "name": "r1a", "label": "g1r1a", "digest": ft_h.digest,
                        "behavior": "b_ft", "template_only": True,
                    },
                    {
                        "name": "r1b", "label": "g1r1b", "digest": ag_h.digest,
                        "behavior": "b_ag", "template_only": False,
                    },
                ],
                "episodes": [
                    _make_ep(
                        "ft:inc:t0", t1.id, 0.20, harness=inc_h.digest, role="incumbent",
                        fast_track=True, scored_start=True,
                        extra={"probes": {"probe_passed": False, "probe_pass_rate": 0.75}},
                    ),
                    _make_ep(
                        "ag:inc:t0", t1.id, 0.25, harness=inc_h.digest, role="incumbent",
                        fast_track=False, scored_start=False,
                        extra={"probes": {"probe_passed": False, "probe_pass_rate": 0.95}},
                    ),
                    _make_ep(
                        "ft:c:t0", t1.id, 0.24, harness=ft_h.digest, role="candidate", candidate="r1a",
                        fast_track=True, scored_start=True,
                        extra={"probes": {"probe_passed": False, "probe_pass_rate": 0.76}},
                    ),
                    _make_ep(
                        "ag:c:t0", t1.id, 0.28, harness=ag_h.digest, role="candidate", candidate="r1b",
                        fast_track=False, scored_start=False,
                        extra={"probes": {"probe_passed": False, "probe_pass_rate": 0.96}},
                    ),
                ],
                "ranking": [
                    {
                        "name": "r1a", "label": "g1r1a", "digest": ft_h.digest, "eval_lane": "fast_track",
                        "beats_incumbent": True, "paired": 1, "better": 1, "total_tasks": 1,
                        "mean_delta": 0.04, "feasible": True, "probe_feasible": True, "probe_deficit": 0.0,
                        "incumbent_task_probes": {t1.id: {"probe_pass_rate": 0.75, "probe_passed": False}},
                        "task_deltas": [{"task": t1.id, "incumbent": 0.20, "candidate": 0.24, "delta": 0.04}],
                    },
                    {
                        "name": "r1b", "label": "g1r1b", "digest": ag_h.digest, "eval_lane": "agent",
                        "beats_incumbent": True, "paired": 1, "better": 1, "total_tasks": 1,
                        "mean_delta": 0.03, "feasible": True, "probe_feasible": True, "probe_deficit": 0.0,
                        "incumbent_task_probes": {t1.id: {"probe_pass_rate": 0.95, "probe_passed": False}},
                        "task_deltas": [{"task": t1.id, "incumbent": 0.25, "candidate": 0.28, "delta": 0.03}],
                    },
                ],
            }]

            harness_map = {inc_h.digest: inc_h, ft_h.digest: ft_h, ag_h.digest: ag_h}
            with (
                patch("ecogym.evolution.loop.resolve", side_effect=lambda d: harness_map[d]),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"),
                patch.object(evo, "_incumbent_is_naive_template", return_value=False),
            ):
                promoted = evo._promote_relay_finalists(
                    run_id, 1, inc_h, completed_stages,
                    view=evo.view(run_id), snapshot=Snapshot(0, {t1.id: None}), measurement="m0",
                )
            self.assertEqual([p["digest"] for p in promoted], [ft_h.digest, ag_h.digest])
            self.assertTrue(promoted[0]["relay_origin"]["feasible"])
            self.assertEqual(promoted[0]["relay_origin"]["probe_deficit"], 0.0)
            self.assertTrue(promoted[1]["relay_origin"]["feasible"])
            self.assertEqual(promoted[1]["relay_origin"]["probe_deficit"], 0.0)


if __name__ == "__main__":
    unittest.main()
