"""V35 WS-2 comprehensive first-principles tests for:

1. Typed Episode Records (`evolution/records.py`) & Compute-Only ZVP (`C1`):
   - `EpisodeKind` / `TypedEpisodeRecord` / `build_zvp_compute_skip_entry` invariants;
   - Mandatory `LOCAL_STAGE` (cold `StartCache` population, never skipped) + `SCORED_STAGE` check;
   - Exclusion of `zvp_compute_skip` from `_episode_attribution` / VOI / `keep_rate`, and
     no copying of `diagnostics` from `scored_start=False` incumbent episodes;
   - End-to-end `verify_sealed("validation")`, `verify_sealed("final_test")`, and `check_adoptions()`
     completion on ZVP-containing rounds with zero `episode_record_unavailable` errors;
   - Compute-only ZVP non-advantage in `compare_suite()` (no `zvp_suite_sig`, `zvp_breadth_sig`,
     or `active_indices` breadth shrinkage).
2. Statistical Rigor in `evaluation/suite.py` (`H1`):
   - Bonferroni monotonicity in `n_candidates = 1..8` for `n_tasks in {5, 6, 7}`;
   - Unclamped small-`df_rep=2` analytical Welch-Satterthwaite Student-t calibration;
   - Docstring alignment on `uncapped_task_losses` (`confirmed = deterministic or min_reps >= 2`
     and `interval[1] < 0`) + prepivoted `group_draws` for `regressed_groups`;
   - Monte Carlo null FWER verification across combined `improved` union `pareto_improvement`.
3. Single Symmetric Lexicographic (Feasibility-First) Gate (`C3`, `H2`):
   - Calibrated feasibility (`93.75%` inc vs `100%` cand; `87.5%` cand vs `50%` inc);
   - Pairwise transitivity across 3 candidates & raw undiscounted baselines;
   - Exact Relay <-> Outer `compare_suite()` alignment;
   - `_auto_fast_track_status` Rules 3b/3c routed through `GatePolicy.effective_probe_target`
     (`0.90` cap, `-0.02` tol, naive-seed exemption).
"""

from __future__ import annotations

import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.judge import JUDGE_PROTOCOL, file_digest, save_predictions
from ecogym.episodes.tools import StartCache, snapshot
from ecogym.evaluation.gates import (
    GatePolicy,
    evaluate_protocol_feasibility,
    is_probe_record_feasible,
    lexicographic_dominates_infeasible,
)
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.suite import (
    TaskPair,
    adjusted_confidence,
    compare_suite,
    summarize_probes,
    t_quantile,
)
from ecogym.evolution import verify
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    Snapshot,
    _auto_fast_track_status,
    _recent_template_attribution_voi,
    _recent_template_keep_rate,
)
from ecogym.evolution.records import (
    EPISODE_KIND_ZVP_COMPUTE_SKIP,
    EVAL_SCALE_EPISODE,
    EVAL_SCALE_TEMPLATE,
    EpisodeKind,
    EvalScale,
    TypedEpisodeRecord,
    build_zvp_compute_skip_entry,
    episode_kind_of,
    is_zvp_compute_skip,
    source_incumbent_episode_id,
)
from ecogym.evolution.relay import pick_stage_leader, rank_stage_candidates, select_finalists
from ecogym.harness import AgentOptions, Harness
from ecogym.harness import resolve as resolve_harness
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_stage_eval(
    stage,
    target_skill: float,
    *,
    block_sd: float = 0.010,
    seed: int = 0,
    name: str = "m",
) -> Evaluation:
    rng = np.random.default_rng(seed)
    obs = stage.observed
    base = stage.baseline
    err_base = base - obs
    uniq = np.unique(stage.blocks)
    mult = np.ones(stage.size, dtype=float)
    raw_target = max(0.05, 1.0 - float(target_skill))
    if block_sd > 0.0 and uniq.size >= 2:
        jit = rng.normal(0.0, block_sd, size=uniq.size)
        jit -= float(np.mean(jit))
        for b_id, dj in zip(uniq, jit, strict=True):
            mult[stage.blocks == b_id] = max(0.05, raw_target + float(dj))
    else:
        mult[:] = raw_target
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
    episode: str | None,
    task: str,
    score: float,
    *,
    harness: str = "seed",
    role: str = "incumbent",
    candidate: str | None = None,
    rep: int = 0,
    probes: dict | None = None,
    diagnostics: dict | None = None,
    scored_start: bool = False,
    extra: dict | None = None,
) -> dict:
    rec: dict = {
        "episode": episode,
        "task": task,
        "harness": harness,
        "role": role,
        "candidate": candidate,
        "replicate": rep,
        "status": "finished",
        "score": score,
        "score_status": "ok",
        "score_rejudged": False,
        "scored_start": scored_start,
        "predictions": f"/tmp/{episode or 'zvp'}.npz",
        "predictions_digest": f"pd:{episode or 'zvp'}",
        "score_stage": "model_selection",
        "judge_protocol": JUDGE_PROTOCOL,
    }
    if probes is not None:
        rec["probes"] = probes
    if diagnostics is not None:
        rec["diagnostics"] = diagnostics
    if extra:
        rec.update(extra)
    return rec


def _write_harness(root: Path, *, digest_id: str, template_code: str) -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "template").mkdir(parents=True, exist_ok=True)
    (root / "memory").mkdir(parents=True, exist_ok=True)
    (root / "template" / "predictor.py").write_text(template_code, encoding="utf-8")
    (root / "instructions.md").write_text("Follow standard instructions.\n", encoding="utf-8")
    (root / "memory" / "lessons.md").write_text("# Lessons\n", encoding="utf-8")
    (root / "harness.toml").write_text(f'name = "{digest_id}"\n', encoding="utf-8")
    return Harness(
        root=root,
        name=digest_id,
        parent="",
        author="agent",
        summary="",
        agent=AgentOptions(model="deepseek-v4-pro", reasoning_effort="high"),
        digest=digest_id,
    )


def _write_submitted_episode(
    ledger: Ledger,
    *,
    ep_id: str,
    task_id: str,
    bench,
    harness: Harness,
    traj_dir: Path,
    score: float,
    stage,
    model: str = "deepseek-v4-pro",
    minutes: float = 5.0,
    tokens: int = 100000,
) -> dict:
    """Persist a real episode record + workspace.tar.gz submission + predictions in ``ledger``."""

    traj_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = traj_dir / "_snap_tmp"
    snap_dir.mkdir(parents=True, exist_ok=True)
    prog_digest = snapshot(harness.root / "template", snap_dir)
    tar_path = traj_dir / "workspace.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(snap_dir.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=f"submissions/001/program/{p.relative_to(snap_dir)}")
    shutil.rmtree(snap_dir, ignore_errors=True)

    ev = _make_stage_eval(stage, score, block_sd=0.005, seed=abs(hash(ep_id)) % 10000, name=ep_id)
    pred_path = traj_dir / "predictions.npz"
    save_predictions(pred_path, bench, ev)
    pred_digest = file_digest(pred_path)

    ledger.append(ep_id, "episode_started", {
        "task_id": task_id,
        "harness": {"digest": harness.digest, "name": harness.name},
        "model": model,
        "minutes": minutes,
        "tokens": tokens,
        "bench": bench.identity,
        "context": {"role": "evolution"},
    })
    ledger.append(ep_id, "episode_scored", {
        "stage": "model_selection",
        "status": "ok",
        "n": 1,
        "score": float(ev.score()),
        "interval": [float(ev.score()) - 0.01, float(ev.score()) + 0.01],
        "digest": prog_digest,
        "predictions": pred_path.name,
        "predictions_digest": pred_digest,
        "judge_protocol": JUDGE_PROTOCOL,
        "rejudged": False,
        "start": False,
    })
    ledger.append(ep_id, "episode_finished", {
        "status": "finished",
        "trajectory": {"dir": str(traj_dir)},
    })
    return {
        "episode": ep_id,
        "episode_kind": EpisodeKind.REAL.value,
        "task": task_id,
        "harness": harness.digest,
        "role": "incumbent",
        "status": "finished",
        "score": float(ev.score()),
        "predictions": str(pred_path),
        "predictions_digest": pred_digest,
        "program_digest": prog_digest,
        "scored_start": False,
        "score_stage": "model_selection",
        "judge_protocol": JUDGE_PROTOCOL,
        "score_status": "ok",
        "score_rejudged": False,
        "score_limits_match": True,
    }


# ---------------------------------------------------------------------------
# 1. Typed Episode Records & Compute-Only ZVP (C1)
# ---------------------------------------------------------------------------


class TestV35TypedRecordsAndComputeOnlyZVP(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = synthetic_frame(days=60, seed=35)
        self.bench = synthetic_bench(frame=self.frame)
        self.stage = self.bench.stage("model_selection")

    def test_typed_records_and_zvp_builder_invariants(self) -> None:
        self.assertEqual(EvalScale.TEMPLATE_DIRECT, EVAL_SCALE_TEMPLATE)
        self.assertEqual(EvalScale.AGENT_EPISODE, EVAL_SCALE_EPISODE)
        self.assertEqual(episode_kind_of({"episode": "ep:1"}), EpisodeKind.REAL)
        self.assertEqual(episode_kind_of({"episode": "fast:1", "fast_track": True}), EpisodeKind.FAST_TRACK)
        self.assertEqual(episode_kind_of({"episode": "ep:1", "reused": True}), EpisodeKind.REUSED_INCUMBENT)
        self.assertEqual(
            episode_kind_of({"episode": "zvp:a:t0:ep:1", "paired_incumbent_episode": "ep:1"}),
            EpisodeKind.ZVP_COMPUTE_SKIP,
        )

        # Incumbent scored_start=False with diagnostics -> MUST NOT copy diagnostics onto ZVP entry!
        inc_ep_agent = _make_ep(
            "ep:inc_real_0", "t0", 0.25,
            scored_start=False,
            diagnostics={"violation_rate": 0.0, "diagnostic_status": "ok"},
            probes={"probe_pass_rate": 0.99, "probe_passed": True},
        )
        zvp_agent = build_zvp_compute_skip_entry(
            cand_name="a",
            cand_digest="h_cand",
            task_id="t0",
            rep_idx=0,
            incumbent_entry=inc_ep_agent,
            provenance={"candidate_program_digest": "prog_cand", "local_forecast_digest": "lfd0"},
            guidance="g0",
            default_score_stage="model_selection",
            default_judge_protocol=JUDGE_PROTOCOL,
        )
        self.assertIsNone(zvp_agent["episode"])
        self.assertEqual(zvp_agent["episode_kind"], EPISODE_KIND_ZVP_COMPUTE_SKIP)
        self.assertEqual(zvp_agent["source_incumbent_episode"], "ep:inc_real_0")
        self.assertNotIn("diagnostics", zvp_agent)
        self.assertNotIn("probes", zvp_agent)
        self.assertTrue(is_zvp_compute_skip(zvp_agent))
        self.assertEqual(source_incumbent_episode_id(zvp_agent), "ep:inc_real_0")

        # Multi-generation chained ZVP unwraps to the underlying real ledger episode!
        zvp_gen2 = build_zvp_compute_skip_entry(
            cand_name="b",
            cand_digest="h_cand2",
            task_id="t0",
            rep_idx=0,
            incumbent_entry=zvp_agent,
            provenance={"candidate_program_digest": "prog_cand2"},
            guidance="g0",
            default_score_stage="model_selection",
            default_judge_protocol=JUDGE_PROTOCOL,
        )
        self.assertIsNone(zvp_gen2["episode"])
        self.assertEqual(zvp_gen2["source_incumbent_episode"], "ep:inc_real_0")
        rec = TypedEpisodeRecord.from_mapping(zvp_gen2)
        self.assertTrue(rec.is_zvp_compute_skip)
        self.assertEqual(rec.ledger_episode_id, "ep:inc_real_0")

        # Incumbent scored_start=True -> safe to copy diagnostics (bit-identical untouched template)
        inc_ep_start = _make_ep(
            "ep:inc_start_0", "t0", 0.25,
            scored_start=True,
            diagnostics={"violation_rate": 0.01, "diagnostic_status": "ok"},
        )
        zvp_start = build_zvp_compute_skip_entry(
            cand_name="a",
            cand_digest="h_cand",
            task_id="t0",
            rep_idx=0,
            incumbent_entry=inc_ep_start,
            provenance={"candidate_program_digest": "prog_cand"},
            guidance="g0",
            default_score_stage="model_selection",
            default_judge_protocol=JUDGE_PROTOCOL,
        )
        self.assertEqual(zvp_start["diagnostics"]["violation_rate"], 0.01)

        # Multi-hop ZVP unwraps to root real ledger episode; fast_track incumbent yields None (template fallback)
        zvp_hop2 = build_zvp_compute_skip_entry(
            cand_name="b", cand_digest="h2", task_id="t0", rep_idx=0,
            incumbent_entry=zvp_start, provenance={"candidate_program_digest": "p2"},
            guidance="g0", default_score_stage="model_selection", default_judge_protocol=JUDGE_PROTOCOL,
        )
        self.assertEqual(source_incumbent_episode_id(zvp_hop2), "ep:inc_start_0")
        inc_fast = {**_make_ep("fast:inc_0", "t0", 0.25, scored_start=True), "fast_track": True}
        zvp_from_fast = build_zvp_compute_skip_entry(
            cand_name="c", cand_digest="h3", task_id="t0", rep_idx=0,
            incumbent_entry=inc_fast, provenance={"candidate_program_digest": "p3"},
            guidance="g0", default_score_stage="model_selection", default_judge_protocol=JUDGE_PROTOCOL,
        )
        self.assertIsNone(zvp_from_fast["episode"])
        self.assertIsNone(zvp_from_fast["source_incumbent_episode"])
        self.assertIsNone(source_incumbent_episode_id(zvp_from_fast))

    def test_zvp_populates_cold_start_cache_and_never_skips_local_stage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t0 = synthetic_task(id="t0@1", dataset="g0")
            suite = SimpleNamespace(
                id="s_local", title="s_local", train=[t0.id], holdout=[], digest="sd",
                gates=SuiteGates(), tasks=lambda _: [t0],
            )
            inc = _write_harness(root / "inc", digest_id="inc", template_code="v = 1\n")
            cand = _write_harness(root / "cand", digest_id="cand", template_code="v = 2\n")
            cfg = EvolveConfig(suite="s_local", generations=2, repeats=2, concurrency=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")
            evo.benches = {t0.id: self.bench}
            evo._start_cache = StartCache()
            local_stage = self.bench.stage("calibration_uq")
            ev_same = _make_stage_eval(local_stage, 0.25, block_sd=0.0, seed=1)
            ev_diff = _make_stage_eval(local_stage, 0.30, block_sd=0.0, seed=2)

            judge_calls: list[str] = []

            def fake_judge_steady(bench, prog_dir, stage_name, rt, **kw):
                del bench, rt, kw
                code = (Path(prog_dir) / "predictor.py").read_text(encoding="utf-8")
                judge_calls.append(f"{stage_name}:{code.strip()}")
                rep = {
                    "status": "ok",
                    "score": 0.25,
                    "interval": [0.24, 0.26],
                    "origins": 1,
                    "coverage": 1.0,
                    "cells": [],
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                    "stderr": "",
                }
                return rep, ev_same

            cands = [{"name": "a", "digest": "cand", "harness": cand, "template_only": True}]
            with (
                patch("ecogym.evolution.loop.discover_runtime", return_value=object()),
                patch("ecogym.evolution.loop.judge_steady", side_effect=fake_judge_steady),
                patch.object(
                    evo,
                    "_scored_template_fingerprint",
                    return_value={
                        "status": "ok", "program_digest": "p", "forecast_digest": "sfd",
                        "predictions_digest": "pd", "score": 0.25,
                    },
                ),
            ):
                # Cold cache MUST populate StartCache via LOCAL_STAGE judge_steady (never skip!)
                zvp_map = evo._identify_zero_variance_paired_tasks("evo:1", 1, inc, cands, {"rounds": []}, "m1")
                self.assertEqual(set(zvp_map.keys()), {("a", t0.id)})
                self.assertEqual(len(judge_calls), 2)  # both inc & cand populated StartCache!
                # Second call hits StartCache with 0 extra judge calls
                zvp_map2 = evo._identify_zero_variance_paired_tasks("evo:1", 1, inc, cands, {"rounds": []}, "m1")
                self.assertEqual(set(zvp_map2.keys()), {("a", t0.id)})
                self.assertEqual(len(judge_calls), 2)

            # Divergent LOCAL_STAGE predictions MUST block ZVP even if SCORED_STAGE matches!
            evo._start_cache = StartCache()

            def fake_judge_diff(bench, prog_dir, stage_name, rt, **kw):
                del bench, stage_name, rt, kw
                code = (Path(prog_dir) / "predictor.py").read_text(encoding="utf-8")
                rep = {
                    "status": "ok",
                    "score": 0.25,
                    "interval": [0.24, 0.26],
                    "origins": 1,
                    "coverage": 1.0,
                    "cells": [],
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                    "stderr": "",
                }
                return rep, (ev_same if "v = 1" in code else ev_diff)

            with (
                patch("ecogym.evolution.loop.discover_runtime", return_value=object()),
                patch("ecogym.evolution.loop.judge_steady", side_effect=fake_judge_diff),
                patch.object(
                    evo,
                    "_scored_template_fingerprint",
                    return_value={
                        "status": "ok", "program_digest": "p", "forecast_digest": "sfd",
                        "predictions_digest": "pd", "score": 0.25,
                    },
                ),
            ):
                zvp_diff = evo._identify_zero_variance_paired_tasks("evo:1", 1, inc, cands, {"rounds": []}, "m1")
                self.assertEqual(zvp_diff, {})

    def test_zvp_excluded_from_episode_attribution_voi_and_keep_rate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t0 = synthetic_task(id="t0@1", dataset="g0")
            suite = SimpleNamespace(
                id="s_voi", title="s_voi", train=[t0.id], holdout=[], digest="sd",
                gates=SuiteGates(), tasks=lambda _: [t0],
            )
            cfg = EvolveConfig(suite="s_voi", generations=2, repeats=2, concurrency=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")
            evo.benches = {t0.id: self.bench}
            ev = _make_stage_eval(self.stage, 0.25, block_sd=0.0, seed=1)
            evo._evaluations["ep:real0"] = ev
            evo._evaluations["ep:inc0"] = ev

            real_ep = _make_ep(
                "ep:real0", t0.id, 0.25, harness="cand", role="candidate", candidate="a", scored_start=False
            )
            zvp_ep = build_zvp_compute_skip_entry(
                cand_name="a", cand_digest="cand", task_id=t0.id, rep_idx=1,
                incumbent_entry=_make_ep("ep:inc0", t0.id, 0.25, scored_start=True),
                provenance={"candidate_program_digest": "prog_c"},
                guidance="g0", default_score_stage="model_selection", default_judge_protocol=JUDGE_PROTOCOL,
            )
            row, starts = evo._episode_attribution([real_ep, zvp_ep], "prog_c", expected_repeats=2)
            # Only the 1 real episode counts; cloned ZVP entry MUST NOT inflate episode_count or scored_start_count!
            self.assertEqual(row["episode_count"], 1)
            self.assertEqual(row["scored_start_count"], 0)
            self.assertEqual(starts, [])

            # _recent_template_keep_rate MUST ignore ZVP entries even when scored_start=True
            view = {
                "incumbent": "cand",
                "rounds": [{
                    "generation": 1,
                    "finished": True,
                    "incumbent_after": "cand",
                    "episodes": [
                        *[
                            _make_ep(
                                f"ep:r{i}", f"t{i % 2}", 0.25,
                                harness="cand", role="candidate", scored_start=False,
                            )
                            for i in range(4)
                        ],
                        *[
                            {**zvp_ep, "task": f"t{i % 2}", "scored_start": True}
                            for i in range(8)
                        ],
                    ],
                }],
            }
            self.assertEqual(_recent_template_keep_rate(view, min_episodes=4), 0.0)

    def test_verify_sealed_validation_final_test_and_check_adoptions_complete_with_zvp(self) -> None:
        """C1 end-to-end: ZVP-adopted harness completes validation, final_test, and check_adoptions cleanly."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            t0 = synthetic_task(id="syn.zvp.t0@1", dataset="g0")
            t1 = synthetic_task(id="syn.zvp.t1@1", dataset="g1")
            b0 = synthetic_bench(t0, frame=synthetic_frame(days=60, seed=101))
            b1 = synthetic_bench(t1, frame=synthetic_frame(days=60, seed=202))
            benches_by_id = {t0.id: b0, t1.id: b1}
            suite = SimpleNamespace(
                id="syn.zvp.suite@1",
                title="syn.zvp.suite@1",
                train=[t0.id, t1.id],
                holdout=[],
                digest="sd_zvp_e2e",
                gates=SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=200),
                tasks=lambda kind="train": [t0, t1] if kind == "train" else [],
            )

            seed_ref = resolve_harness("seed")
            h0_dir = root / "h0"
            h1_dir = root / "h1"
            shutil.copytree(seed_ref.root, h0_dir)
            shutil.copytree(seed_ref.root, h1_dir)
            (h1_dir / "template" / "predictor.py").write_text(
                (h1_dir / "template" / "predictor.py").read_text(encoding="utf-8") + "\n# v35-zvp-cand\n",
                encoding="utf-8",
            )
            h0 = Harness.load(h0_dir)
            h1 = Harness.load(h1_dir)
            harnesses_by_dig = {h0.digest: h0, h1.digest: h1}

            cfg = EvolveConfig(
                suite=suite.id, generations=2, candidates=1, repeats=2,
                model="deepseek-v4-pro", minutes=5.0, tokens=100000,
            )
            run_id = "evo:v35_zvp_verify"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": suite.train, "holdout": [], "digest": suite.digest},
                    "seed": {"digest": h0.digest, "behavior": "b_h0", "name": "seed"},
                })
                # Real episodes for seed H0 on t0 (r0, r1) and t1 (r0, r1)
                inc_t0_r0 = _write_submitted_episode(
                    ledger, ep_id="ep:h0_t0_0", task_id=t0.id, bench=b0, harness=h0,
                    traj_dir=root / "traj" / "h0_t0_0", score=0.20, stage=b0.stage("model_selection"),
                )
                inc_t0_r1 = _write_submitted_episode(
                    ledger, ep_id="ep:h0_t0_1", task_id=t0.id, bench=b0, harness=h0,
                    traj_dir=root / "traj" / "h0_t0_1", score=0.21, stage=b0.stage("model_selection"),
                )
                inc_t1_r0 = _write_submitted_episode(
                    ledger, ep_id="ep:h0_t1_0", task_id=t1.id, bench=b1, harness=h0,
                    traj_dir=root / "traj" / "h0_t1_0", score=0.20, stage=b1.stage("model_selection"),
                )
                inc_t1_r1 = _write_submitted_episode(
                    ledger, ep_id="ep:h0_t1_1", task_id=t1.id, bench=b1, harness=h0,
                    traj_dir=root / "traj" / "h0_t1_1", score=0.21, stage=b1.stage("model_selection"),
                )
                # Real episodes for candidate H1 on t1 (r0, r1)
                cand_t1_r0 = _write_submitted_episode(
                    ledger, ep_id="ep:h1_t1_0", task_id=t1.id, bench=b1, harness=h1,
                    traj_dir=root / "traj" / "h1_t1_0", score=0.26, stage=b1.stage("model_selection"),
                )
                cand_t1_r0.update({"role": "candidate", "candidate": "a", "replicate": 0})
                cand_t1_r1 = _write_submitted_episode(
                    ledger, ep_id="ep:h1_t1_1", task_id=t1.id, bench=b1, harness=h1,
                    traj_dir=root / "traj" / "h1_t1_1", score=0.27, stage=b1.stage("model_selection"),
                )
                cand_t1_r1.update({"role": "candidate", "candidate": "a", "replicate": 1})
                # ZVP compute-skip entries for candidate H1 on t0 (referencing H0's real episodes!)
                zvp_t0_r0 = build_zvp_compute_skip_entry(
                    cand_name="a", cand_digest=h1.digest, task_id=t0.id, rep_idx=0,
                    incumbent_entry=inc_t0_r0, provenance={"candidate_program_digest": "prog_h1"},
                    guidance="g0", default_score_stage="model_selection", default_judge_protocol=JUDGE_PROTOCOL,
                )
                zvp_t0_r1 = build_zvp_compute_skip_entry(
                    cand_name="a", cand_digest=h1.digest, task_id=t0.id, rep_idx=1,
                    incumbent_entry=inc_t0_r1, provenance={"candidate_program_digest": "prog_h1"},
                    guidance="g0", default_score_stage="model_selection", default_judge_protocol=JUDGE_PROTOCOL,
                )
                # Give H0 and H1 distinct candidate probes on t0 to verify _recorded_scored_probes isolation!
                inc_t0_r0["probes"] = {"probe_pass_rate": 0.91, "probe_passed": False, "probe_status": "failed"}
                inc_t0_r1["probes"] = {"probe_pass_rate": 0.91, "probe_passed": False, "probe_status": "failed"}
                zvp_t0_r0["probes"] = {"probe_pass_rate": 0.88, "probe_passed": False, "probe_status": "failed"}
                zvp_t0_r1["probes"] = {"probe_pass_rate": 0.88, "probe_passed": False, "probe_status": "failed"}

                ledger.append(run_id, "round_started", {"generation": 0, "incumbent": h0.digest})
                ledger.append(run_id, "episodes_finished", {
                    "generation": 0, "episodes": [inc_t0_r0, inc_t0_r1, inc_t1_r0, inc_t1_r1],
                })
                ledger.append(run_id, "round_finished", {
                    "generation": 0, "incumbent": h0.digest, "adopted": None, "outcome": "baseline",
                })
                ledger.append(run_id, "round_started", {"generation": 1, "incumbent": h0.digest})
                ledger.append(run_id, "candidate_proposed", {
                    "generation": 1,
                    "name": "a",
                    "status": "proposed",
                    "digest": h1.digest,
                    "behavior": "b_h1",
                    "parent": h0.digest,
                })
                ledger.append(run_id, "episodes_finished", {
                    "generation": 1,
                    "episodes": [
                        inc_t0_r0, inc_t0_r1, inc_t1_r0, inc_t1_r1,
                        zvp_t0_r0, zvp_t0_r1, cand_t1_r0, cand_t1_r1,
                    ],
                })
                ledger.append(run_id, "harness_adopted", {
                    "generation": 1, "name": "a", "digest": h1.digest, "parent": h0.digest,
                })
                ledger.append(run_id, "round_finished", {
                    "generation": 1, "incumbent": h0.digest, "incumbent_after": h1.digest,
                    "adopted": "a", "outcome": "adopted",
                })
                ledger.append(run_id, "evolve_finished", {"final": h1.digest, "reason": "completed"})

            def _fake_judge_steady(bench, program, stage_name, rt, *, sealed=None, **kw):
                del program, rt, kw
                st = bench.stage(stage_name, sealed=sealed)
                ev = _make_stage_eval(st, 0.25, block_sd=0.005, seed=7)
                rep = {
                    "status": "ok", "score": float(ev.score()),
                    "interval": [float(ev.score()) - 0.01, float(ev.score()) + 0.01],
                    "coverage": 1.0, "origins": st.size, "cells": ev.cells(),
                }
                return rep, ev

            home_dir = root / "ecogym_home"
            home_dir.mkdir(parents=True, exist_ok=True)
            with (
                patch("ecogym.evolution.verify.suite_spec", return_value=suite),
                patch("ecogym.evolution.verify.task_spec", side_effect=lambda tid: benches_by_id[tid].task),
                patch(
                    "ecogym.evolution.verify._open",
                    side_effect=lambda tid, cache: cache.setdefault(tid, benches_by_id[tid]),
                ),
                patch(
                    "ecogym.evolution.verify._key_bench",
                    side_effect=lambda tid, cache: cache.setdefault(tid, benches_by_id[tid]),
                ),
                patch("ecogym.evolution.verify.resolve_harness", side_effect=lambda dig: harnesses_by_dig[dig]),
                patch("ecogym.evolution.verify.ecogym_home", return_value=home_dir),
                patch("ecogym.evolution.verify.scratch_root", return_value=root / "scratch"),
                patch("ecogym.evolution.verify.discover_runtime", return_value=object()),
                patch("ecogym.evolution.verify.judge_steady", side_effect=_fake_judge_steady),
            ):
                (root / "scratch").mkdir(parents=True, exist_ok=True)
                with Ledger(lp) as ledger:
                    view = verify._finished_view(lp, run_id)
                    progs_h1 = verify.latest_programs(view, h1.digest)
                    self.assertEqual(progs_h1[t0.id], ["ep:h0_t0_0", "ep:h0_t0_1"])
                    self.assertEqual(progs_h1[t1.id], ["ep:h1_t1_0", "ep:h1_t1_1"])
                    looks, missing = verify.sealed_plan(ledger, view, suite, "validation")
                    self.assertEqual(missing, [], f"Unexpected sealed_plan missing: {missing}")
                    probes_rec = verify._recorded_scored_probes(view, looks)
                    self.assertAlmostEqual(probes_rec["seed"][t0.id]["probe_pass_rate"], 0.91)
                    self.assertAlmostEqual(probes_rec["final"][t0.id]["probe_pass_rate"], 0.88)

                val_res = verify.verify_sealed(lp, run_id, "validation")
                self.assertTrue(val_res["complete"], val_res)
                self.assertEqual(val_res["missing"], [])
                self.assertEqual(val_res["status"], "verified")

                # final_test MUST succeed after validation (no PermissionError / episode_record_unavailable!)
                ft_res = verify.verify_sealed(lp, run_id, "final_test")
                self.assertTrue(ft_res["complete"], ft_res)
                self.assertEqual(ft_res["missing"], [])
                self.assertEqual(ft_res["status"], "verified")

                # check_adoptions MUST also complete cleanly on ZVP-adopted round!
                adopt_checks = verify.check_adoptions(lp, run_id)
                self.assertEqual(len(adopt_checks), 1)
                self.assertTrue(adopt_checks[0]["complete"], adopt_checks[0])
                self.assertEqual(adopt_checks[0]["missing"], [])

    def test_zvp_compute_only_non_advantage_on_breadth_and_significance(self) -> None:
        gates4 = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=400, test="t")
        same_ev = (
            _make_stage_eval(self.stage, 0.20, block_sd=0.005, seed=1),
            _make_stage_eval(self.stage, 0.20, block_sd=0.005, seed=2),
        )
        better_ev = (
            _make_stage_eval(self.stage, 0.25, block_sd=0.005, seed=1),
            _make_stage_eval(self.stage, 0.25, block_sd=0.005, seed=2),
        )
        # 2 ZVP tasks (delta=0) + 2 improved tasks (delta=+0.05) on K=4 stratified_bootstrap:
        # Must NOT shrink breadth requirement from ceil(0.75*4)=3 down to ceil(0.75*2)=2!
        pairs_zvp = [
            TaskPair("t0", same_ev, same_ev, group="g0", zero_variance_paired=True),
            TaskPair("t1", same_ev, same_ev, group="g0", zero_variance_paired=True),
            TaskPair("t2", better_ev, same_ev, group="g1"),
            TaskPair("t3", better_ev, same_ev, group="g1"),
        ]
        pairs_plain = [
            TaskPair("t0", same_ev, same_ev, group="g0", zero_variance_paired=False),
            TaskPair("t1", same_ev, same_ev, group="g0", zero_variance_paired=False),
            TaskPair("t2", better_ev, same_ev, group="g1"),
            TaskPair("t3", better_ev, same_ev, group="g1"),
        ]
        dec_zvp = compare_suite(pairs_zvp, gates4, "zvp-no-adv", deterministic=False)
        dec_plain = compare_suite(pairs_plain, gates4, "zvp-no-adv", deterministic=False)
        self.assertEqual(dec_zvp.basis, "stratified_bootstrap")
        self.assertFalse(dec_zvp.adopted, f"ZVP must never relax breadth bar: {dec_zvp}")
        self.assertEqual(dec_zvp.reason, "insufficient_task_breadth")
        self.assertEqual(dec_zvp.adopted, dec_plain.adopted)
        self.assertEqual(dec_zvp.reason, dec_plain.reason)

    def test_zvp_unstarted_diag_rejudges_candidate_template_not_incumbent_eval(self) -> None:
        evo = Evolution.__new__(Evolution)
        evo.config = SimpleNamespace(limits=None)
        evo.cancel = None
        evo.benches = {"t1": SimpleNamespace(task=SimpleNamespace(id="t1"))}
        evo._resolve_entry_program = lambda entry, harness: (Path("/tmp/cand_tpl"), None)  # type: ignore[method-assign]

        ev_inc = _make_stage_eval(self.stage, 0.20, block_sd=0.0, seed=1)
        ev_cand = _make_stage_eval(self.stage, 0.25, block_sd=0.0, seed=2)
        seen_diag_evals: list[Evaluation] = []

        def fake_judge_prog(*_a, **_kw):
            return {"status": "ok", "score": 0.25}, ev_cand

        def fake_eval_diag(_bench, ev_obj):
            seen_diag_evals.append(ev_obj)
            return {"violation_rate": 0.0, "diagnostic_status": "ok"}

        zvp_entry = {
            "episode": None,
            "episode_kind": EPISODE_KIND_ZVP_COMPUTE_SKIP,
            "source_incumbent_episode": "ep:inc0",
            "zero_variance_paired": True,
            "scored_start": False,
        }
        with (
            patch("ecogym.evolution.loop._call_judge_program", side_effect=fake_judge_prog),
            patch("ecogym.evolution.loop.evaluate_program_diagnostics", side_effect=fake_eval_diag),
        ):
            dsum, psum = evo._run_entry_v2_probe_and_diag(
                SimpleNamespace(id="t1", diagnostics=("d0",)),
                zvp_entry,
                ev_inc,
                None,
                runtime=object(),
                model_context=None,
                need_diag=True,
                need_probe=False,
                require_diags=True,
            )
        self.assertIsNone(psum)
        self.assertIsNotNone(dsum)
        # MUST evaluate diagnostics on candidate's freshly judged template, NEVER incumbent inner-agent ev_inc!
        self.assertEqual(len(seen_diag_evals), 1)
        self.assertIs(seen_diag_evals[0], ev_cand)


# ---------------------------------------------------------------------------
# 2. Statistical Rigor in evaluation/suite.py (H1)
# ---------------------------------------------------------------------------


class TestV35SuiteStatisticalRigor(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = synthetic_frame(days=25, seed=41)
        self.bench = synthetic_bench(frame=self.frame)
        self.stage = self.bench.stage("model_selection")

    def test_bonferroni_monotonicity_for_n_tasks_5_6_7_across_candidates_1_to_8(self) -> None:
        gates = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=400, test="signed_rank")
        for n_tasks in (5, 6, 7):
            # Include 1 slight dip or mixed positive gains so signed_rank vs stratified_bootstrap would diverge
            gains = [0.020] * (n_tasks - 1) + [0.012]
            pairs = [
                TaskPair(
                    f"t{k}",
                    (
                        _make_stage_eval(self.stage, 0.20 + g, block_sd=0.006, seed=k),
                        _make_stage_eval(self.stage, 0.205 + g, block_sd=0.006, seed=k + 100),
                    ),
                    (
                        _make_stage_eval(self.stage, 0.20, block_sd=0.006, seed=k),
                        _make_stage_eval(self.stage, 0.205, block_sd=0.006, seed=k + 100),
                    ),
                    group=f"g{k // 2}",
                )
                for k, g in enumerate(gains)
            ]
            prev_lo = float("inf")
            seen_rejected = False
            for k_cands in range(1, 9):
                conf = adjusted_confidence(0.95, k_cands)
                dec = compare_suite(
                    pairs, gates, f"mono-{n_tasks}-{k_cands}",
                    confidence=conf, n_candidates=k_cands, deterministic=False,
                )
                with self.subTest(n_tasks=n_tasks, n_candidates=k_cands):
                    # NEVER switches to higher-power stratified_bootstrap!
                    self.assertEqual(dec.basis, "tasks_signed_rank")
                    self.assertLessEqual(dec.interval[0], prev_lo + 1e-12)
                    if seen_rejected:
                        self.assertFalse(
                            dec.adopted,
                            f"Non-monotonic adoption at n_tasks={n_tasks}, n_candidates={k_cands}: {dec}",
                        )
                    if not dec.adopted:
                        seen_rejected = True
                    prev_lo = dec.interval[0]

    def test_df_rep_2_unclamped_analytical_student_t_calibration(self) -> None:
        # 3 ZVP tasks + 1 active replicated task (r_c=2, r_i=2 -> df_rep=2), zero block noise.
        # Construct t_stat ~= 4.5: exceeds old 1/20000 bootstrap clamp (z=3.89) yet lies strictly below
        # exact analytical t_{1 - 0.80*(0.05/2), 2} = t_{0.98, 2} = 4.849 (and at m=4, t_{0.99, 2} = 6.965)!
        gates = SuiteGates(min_delta=0.0, confidence=0.95, task_cap=0.5, resamples=2000, test="t")
        ev_z = _make_stage_eval(self.stage, 0.20, block_sd=0.0, seed=0)
        # inc = [0.20, 0.22] (mean=0.21, var=0.0002, v_i=0.0001)
        # cand = [0.264, 0.284] (mean=0.274, var=0.0002, v_c=0.0001) -> delta_task=0.064, se_task=sqrt(0.0002)=0.01414
        # t_stat = 0.064 / 0.01414 = 4.525 -> MUST NOT clear m=2 (t_{0.98, 2} = 4.849) or m=4 (t_{0.99, 2} = 6.965)!
        inc_a = (
            _make_stage_eval(self.stage, 0.200, block_sd=0.0, seed=1),
            _make_stage_eval(self.stage, 0.220, block_sd=0.0, seed=2),
        )
        cand_a = (
            _make_stage_eval(self.stage, 0.264, block_sd=0.0, seed=3),
            _make_stage_eval(self.stage, 0.284, block_sd=0.0, seed=4),
        )
        pairs = [
            TaskPair(f"z{k}", (ev_z, ev_z), (ev_z, ev_z), group=f"g{k // 2}", zero_variance_paired=True)
            for k in range(3)
        ] + [
            TaskPair("a0", cand_a, inc_a, group="g1")
        ]
        for k_cands in (2, 4):
            conf = adjusted_confidence(0.95, k_cands)
            dec = compare_suite(
                pairs, gates, f"df2-m{k_cands}",
                confidence=conf, n_candidates=k_cands, deterministic=False,
            )
            self.assertEqual(dec.basis, "stratified_bootstrap")
            # Exact analytical Welch-Satterthwaite Student-t (df=2) keeps lower bound strictly below 0!
            expected_suite_tail = 0.80 * (0.05 / k_cands)
            expected_half = t_quantile(1.0 - expected_suite_tail, 2) * (np.sqrt(0.0002) / 4.0)
            self.assertLessEqual(dec.interval[0], dec.delta - expected_half + 1e-4)
            self.assertLess(dec.interval[0], 0.0)
            self.assertFalse(dec.adopted, dec)

    def test_stratified_uncapped_task_losses_respects_veto_replicates_and_ci(self) -> None:
        # Docstring contract: task veto requires (deterministic or min_reps >= 2) AND interval[1] < 0.
        gates = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=600, test="t")
        # 4 tasks: 3 tasks strong +0.05 (r=2), task 3 has R=1 unconfirmed dip -0.04 -> MUST NOT veto on R=1!
        pairs_r1 = []
        for k in range(3):
            inc = (
                _make_stage_eval(self.stage, 0.20, block_sd=0.005, seed=k),
                _make_stage_eval(self.stage, 0.202, block_sd=0.005, seed=k + 10),
            )
            cand = (
                _make_stage_eval(self.stage, 0.26, block_sd=0.005, seed=k),
                _make_stage_eval(self.stage, 0.262, block_sd=0.005, seed=k + 10),
            )
            pairs_r1.append(TaskPair(f"t{k}", cand, inc, group=f"g{k // 2}"))
        # Task 3: R=1 candidate (-0.04 loss) -> unconfirmed_regression, NOT credible_regression
        pairs_r1.append(TaskPair(
            "t3",
            (_make_stage_eval(self.stage, 0.16, block_sd=0.005, seed=3),),
            (
                _make_stage_eval(self.stage, 0.20, block_sd=0.005, seed=3),
                _make_stage_eval(self.stage, 0.20, block_sd=0.005, seed=13),
            ),
            group="g1",
        ))
        dec_r1 = compare_suite(pairs_r1, gates, "r1-unconf", deterministic=False)
        self.assertEqual(dec_r1.basis, "stratified_bootstrap")
        self.assertEqual(dec_r1.tasks[3].reason, "unconfirmed_regression")
        self.assertTrue(dec_r1.tasks[3].passed)
        self.assertFalse(dec_r1.reason.startswith("task_regression:"), dec_r1)

        # Contrast: Task 3 with R=2 confirmed loss -0.04 -> MUST veto as task_regression!
        pairs_r2 = [
            *pairs_r1[:3],
            TaskPair(
                "t3",
                (
                    _make_stage_eval(self.stage, 0.16, block_sd=0.005, seed=3),
                    _make_stage_eval(self.stage, 0.16, block_sd=0.005, seed=13),
                ),
                pairs_r1[3].incumbent,
                group="g1",
            ),
        ]
        dec_r2 = compare_suite(pairs_r2, gates, "r2-conf", deterministic=False)
        self.assertFalse(dec_r2.adopted)
        self.assertTrue(dec_r2.reason.startswith("task_regression:"), dec_r2)

    def test_stratified_regressed_groups_prepivots_group_draws(self) -> None:
        gates = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=600, test="t")
        # Group g0 gains strongly (+0.05 on t0, t1); group g1 has tiny noisy mean dip (-0.003) on r=2
        # with large replicate spread (sd=0.04) so prepivoted group upper bound crosses 0 (not a credible
        # group regression), whereas a genuine tight -0.004 group drop (zero noise) DOES block!
        g0_pairs = [
            TaskPair(
                f"t{k}",
                (
                    _make_stage_eval(self.stage, 0.25, block_sd=0.004, seed=k),
                    _make_stage_eval(self.stage, 0.252, block_sd=0.004, seed=k + 10),
                ),
                (
                    _make_stage_eval(self.stage, 0.20, block_sd=0.004, seed=k),
                    _make_stage_eval(self.stage, 0.202, block_sd=0.004, seed=k + 10),
                ),
                group="g0",
            )
            for k in (0, 1)
        ]
        # Noisy g1: t2 gains +0.014, t3 loses -0.020 with wide rep spread -> group mean = -0.003 (in (-0.005, -0.002))
        # and 3/4 tasks positive (t0, t1, t2) so breadth passes if g1 is NOT falsely vetoed!
        noisy_g1 = [
            TaskPair(
                "t2",
                (
                    _make_stage_eval(self.stage, 0.244, block_sd=0.004, seed=2),
                    _make_stage_eval(self.stage, 0.184, block_sd=0.004, seed=12),
                ),
                (
                    _make_stage_eval(self.stage, 0.170, block_sd=0.004, seed=2),
                    _make_stage_eval(self.stage, 0.230, block_sd=0.004, seed=12),
                ),
                group="g1",
            ),
            TaskPair(
                "t3",
                (
                    _make_stage_eval(self.stage, 0.210, block_sd=0.004, seed=3),
                    _make_stage_eval(self.stage, 0.150, block_sd=0.004, seed=13),
                ),
                (
                    _make_stage_eval(self.stage, 0.170, block_sd=0.004, seed=3),
                    _make_stage_eval(self.stage, 0.230, block_sd=0.004, seed=13),
                ),
                group="g1",
            ),
        ]
        dec_noisy = compare_suite([*g0_pairs, *noisy_g1], gates, "grp-prepivot-noisy", deterministic=False)
        self.assertEqual(dec_noisy.basis, "stratified_bootstrap")
        self.assertFalse(dec_noisy.reason.startswith("group_regression:"), dec_noisy)

        # Contrast: genuine deterministic -0.004 drop on both tasks of g1 -> MUST trigger group_regression!
        tight_g1 = [
            TaskPair(
                f"t{k}",
                (_make_stage_eval(self.stage, 0.196, block_sd=0.0, seed=k),),
                (_make_stage_eval(self.stage, 0.200, block_sd=0.0, seed=k),),
                group="g1",
            )
            for k in (2, 3)
        ]
        dec_tight = compare_suite(
            [*[TaskPair(p.task, (p.candidate[0],), (p.incumbent[0],), group=p.group) for p in g0_pairs], *tight_g1],
            gates,
            "grp-prepivot-tight",
            deterministic=True,
        )
        self.assertFalse(dec_tight.adopted)
        self.assertTrue(dec_tight.reason.startswith("group_regression:"), dec_tight)

    def test_monte_carlo_null_fwer_controlled_across_combined_pathways(self) -> None:
        rng = np.random.default_rng(3501)
        # Use alpha=0.10 (confidence=0.90) so unit test stays fast (<3s) while exercising the exact
        # 80%/20% union-of-pathways split across m=1 and m=2 stratified_bootstrap families.
        gates = SuiteGates(min_delta=0.0, confidence=0.90, resamples=250, task_cap=0.5, test="t")
        grid = np.linspace(-0.20, 0.60, 161)
        bank = [_make_stage_eval(self.stage, float(s), block_sd=0.012, seed=i) for i, s in enumerate(grid)]

        def nearest(v: float) -> Evaluation:
            return bank[int(np.clip(round((v + 0.20) / 0.005), 0, len(bank) - 1))]

        n_trials = 40
        fp_m1 = 0
        fp_m2 = 0
        conf2 = adjusted_confidence(0.90, 2)
        for trial in range(n_trials):
            inc = [rng.normal(0.20, 0.04, size=2) for _ in range(4)]
            c1 = [rng.normal(0.20, 0.04, size=2) for _ in range(4)]
            c2 = [rng.normal(0.20, 0.04, size=2) for _ in range(4)]
            p1 = [
                TaskPair(
                    f"t{k}",
                    (nearest(float(c1[k][0])), nearest(float(c1[k][1]))),
                    (nearest(float(inc[k][0])), nearest(float(inc[k][1]))),
                    group=f"g{k // 2}",
                )
                for k in range(4)
            ]
            p2 = [
                TaskPair(
                    f"t{k}",
                    (nearest(float(c2[k][0])), nearest(float(c2[k][1]))),
                    (nearest(float(inc[k][0])), nearest(float(inc[k][1]))),
                    group=f"g{k // 2}",
                )
                for k in range(4)
            ]
            if compare_suite(p1, gates, f"fwer-m1-{trial}", confidence=0.90, deterministic=False).adopted:
                fp_m1 += 1
            d1 = compare_suite(p1, gates, f"fwer-m2a-{trial}", confidence=conf2, n_candidates=2, deterministic=False)
            d2 = compare_suite(p2, gates, f"fwer-m2b-{trial}", confidence=conf2, n_candidates=2, deterministic=False)
            if d1.adopted or d2.adopted:
                fp_m2 += 1
        # With 80%/20% union alpha split, empirical FWER stays well within alpha=0.10 (+ finite-N margin)
        self.assertLessEqual(fp_m1 / n_trials, 0.15, f"m=1 combined FWER too high: {fp_m1}/{n_trials}")
        self.assertLessEqual(fp_m2 / n_trials, 0.15, f"m=2 combined FWER too high: {fp_m2}/{n_trials}")


# ---------------------------------------------------------------------------
# 3. Single Symmetric Lexicographic Gate & Fast-Track GatePolicy (C3, H2)
# ---------------------------------------------------------------------------


class TestV35SymmetricLexicographicRelayOuterAndFastTrack(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = synthetic_frame(days=25, seed=53)
        self.tasks = [synthetic_task(id=f"t{i}", dataset=f"g{i // 2}") for i in range(4)]
        self.stages = [synthetic_bench(t, frame=self.frame).stage("model_selection") for t in self.tasks]

    def test_calibrated_feasibility_9375_vs_100_and_875_vs_50_and_relay_outer_alignment(self) -> None:
        # Exact summarize_probes() output where 15/16 = 93.75% sets probe_passed=False, probe_status="failed"!
        p_9375 = summarize_probes({
            "summary": {"total": 16, "passed": 15, "failed": 1, "skipped": 0, "failed_probes": ["p1"]}
        })
        p_875 = summarize_probes({
            "summary": {"total": 16, "passed": 14, "failed": 2, "skipped": 0, "failed_probes": ["p1", "p2"]}
        })
        p_50 = summarize_probes({
            "summary": {"total": 16, "passed": 8, "failed": 8, "skipped": 0, "failed_probes": ["p1"]}
        })
        p_100 = summarize_probes({
            "summary": {"total": 16, "passed": 16, "failed": 0, "skipped": 0, "failed_probes": []}
        })
        assert p_9375 and p_875 and p_50 and p_100
        self.assertFalse(p_9375["probe_passed"])
        self.assertEqual(p_9375["probe_status"], "failed")

        # Canonical helper treats 93.75% and 87.5% as FEASIBLE under calibrated 0.70 bar, and 50% as INFEASIBLE!
        self.assertTrue(is_probe_record_feasible(p_9375, required_probe_pass_rate=0.70))
        self.assertTrue(is_probe_record_feasible(p_875, required_probe_pass_rate=0.70))
        self.assertFalse(is_probe_record_feasible(p_50, required_probe_pass_rate=0.70))
        self.assertFalse(is_probe_record_feasible(p_9375, required_probe_pass_rate=None))

        d_ok = {"violation_rate": 0.0, "diagnostic_status": "ok"}
        gates = SuiteGates(
            min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=300,
            require_probes=True, min_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05,
        )

        # Case A: 93.75% incumbent (score=0.22) vs 100% candidate (score=0.20) -> BOTH feasible, raw scores win!
        cands_a = [{"name": "c100", "label": "c100", "digest": "d100", "behavior": "b100"}]
        entries_a = [
            *[
                _make_ep(f"inc:{t.id}", t.id, 0.22, role="incumbent", probes=p_9375, diagnostics=d_ok)
                for t in self.tasks
            ],
            *[
                _make_ep(
                    f"c:{t.id}", t.id, 0.20, harness="d100", role="candidate",
                    candidate="c100", probes=p_100, diagnostics=d_ok,
                )
                for t in self.tasks
            ],
        ]
        ranked_a = rank_stage_candidates(
            cands_a, entries_a, self.tasks,
            required_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05, incumbent_is_naive_template=True,
        )
        self.assertTrue(ranked_a[0]["incumbent_probe_feasible"])
        self.assertTrue(ranked_a[0]["feasible"])
        self.assertAlmostEqual(ranked_a[0]["incumbent_mean"], 0.22, places=6)  # NO 0.9375 discounting!
        self.assertAlmostEqual(ranked_a[0]["mean_delta"], -0.02, places=6)
        self.assertFalse(ranked_a[0]["beats_incumbent"])

        pairs_a = [
            TaskPair(
                t.id,
                (_make_stage_eval(stg, 0.20, block_sd=0.004, seed=i),),
                (_make_stage_eval(stg, 0.22, block_sd=0.004, seed=i),),
                group=t.dataset,
                probe_passed=True, probe_pass_rate=1.0, probe_status="passed",
                incumbent_probe_pass_rate=0.9375, diagnostic_violation_rate=0.0, diagnostic_status="ok",
            )
            for i, (t, stg) in enumerate(zip(self.tasks, self.stages, strict=True))
        ]
        outer_a = compare_suite(pairs_a, gates, "align-a", deterministic=True, incumbent_is_naive_template=True)
        self.assertFalse(outer_a.adopted)
        self.assertEqual(ranked_a[0]["beats_incumbent"], outer_a.adopted)  # Exact Relay <-> Outer alignment!

        # Case B: 87.5% candidate (score=0.18) vs 50% incumbent (score=0.23) -> feasible strictly dominates infeasible!
        cands_b = [{"name": "c875", "label": "c875", "digest": "d875", "behavior": "b875"}]
        entries_b = [
            *[
                _make_ep(f"inc:{t.id}", t.id, 0.23, role="incumbent", probes=p_50, diagnostics=d_ok)
                for t in self.tasks
            ],
            *[
                _make_ep(
                    f"c:{t.id}", t.id, 0.18, harness="d875", role="candidate",
                    candidate="c875", probes=p_875, diagnostics=d_ok,
                )
                for t in self.tasks
            ],
        ]
        ranked_b = rank_stage_candidates(
            cands_b, entries_b, self.tasks,
            required_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05, incumbent_is_naive_template=True,
        )
        self.assertFalse(ranked_b[0]["incumbent_probe_feasible"])
        self.assertTrue(ranked_b[0]["feasible"])
        self.assertTrue(ranked_b[0]["beats_incumbent"])
        self.assertTrue(ranked_b[0].get("feasibility_dominates_incumbent"))
        self.assertAlmostEqual(ranked_b[0]["incumbent_mean"], 0.23, places=6)  # Raw undiscounted baseline!
        self.assertAlmostEqual(ranked_b[0]["mean_delta"], -0.05, places=6)

        pairs_b = [
            TaskPair(
                t.id,
                (_make_stage_eval(stg, 0.18, block_sd=0.004, seed=i),),
                (_make_stage_eval(stg, 0.23, block_sd=0.004, seed=i),),
                group=t.dataset,
                probe_passed=False, probe_pass_rate=0.875, probe_status="failed",
                incumbent_probe_pass_rate=0.50, diagnostic_violation_rate=0.0, diagnostic_status="ok",
            )
            for i, (t, stg) in enumerate(zip(self.tasks, self.stages, strict=True))
        ]
        outer_b = compare_suite(pairs_b, gates, "align-b", deterministic=True, incumbent_is_naive_template=True)
        self.assertTrue(outer_b.adopted, outer_b)
        self.assertEqual(outer_b.reason, "feasibility_improvement")
        self.assertEqual(ranked_b[0]["beats_incumbent"], outer_b.adopted)  # Exact Relay <-> Outer alignment!

        # Case C: Collapsed compliant candidate (score=0.02, drop=-0.21) MUST NOT dominate in Relay OR Outer!
        pairs_c = [
            TaskPair(
                t.id,
                (_make_stage_eval(stg, 0.02, block_sd=0.004, seed=i),),
                (_make_stage_eval(stg, 0.23, block_sd=0.004, seed=i),),
                group=t.dataset,
                probe_passed=True, probe_pass_rate=1.0, probe_status="passed",
                incumbent_probe_pass_rate=0.50, diagnostic_violation_rate=0.0, diagnostic_status="ok",
            )
            for i, (t, stg) in enumerate(zip(self.tasks, self.stages, strict=True))
        ]
        outer_c = compare_suite(pairs_c, gates, "align-c", deterministic=True, incumbent_is_naive_template=True)
        self.assertFalse(outer_c.adopted)
        self.assertFalse(
            lexicographic_dominates_infeasible(
                candidate_feasible=True, incumbent_feasible=False,
                candidate_mean_score=0.02, min_task_delta=-0.21, min_task_score=0.02, task_cap=0.03,
            )
        )
        policy = GatePolicy.from_suite_gates(gates)
        self.assertFalse(
            evaluate_protocol_feasibility({t.id: p_50 for t in self.tasks}, None, policy, mode="outer").probe_passed
        )
        self.assertTrue(
            evaluate_protocol_feasibility({t.id: p_875 for t in self.tasks}, None, policy, mode="outer").probe_passed
        )

    def test_relay_pairwise_transitivity_across_3_candidates(self) -> None:
        # Three candidates vs infeasible 50% incumbent (score=0.23):
        # A: 87.5% feasible, raw score=0.21 (delta=-0.02)
        # B: 100% feasible, raw score=0.18 (delta=-0.05)
        # C: 50% infeasible, raw score=0.26 (delta=+0.03)
        # Strict transitive order MUST be A > B > C both jointly and in every pairwise comparison!
        p_875 = {"probe_pass_rate": 0.875, "probe_passed": False, "probe_status": "failed"}
        p_100 = {"probe_pass_rate": 1.0, "probe_passed": True, "probe_status": "passed"}
        p_50 = {"probe_pass_rate": 0.50, "probe_passed": False, "probe_status": "failed"}
        d_ok = {"violation_rate": 0.0, "diagnostic_status": "ok"}

        cand_defs = {
            "A": ({"name": "A", "label": "A", "digest": "dA", "behavior": "bA"}, 0.21, p_875),
            "B": ({"name": "B", "label": "B", "digest": "dB", "behavior": "bB"}, 0.18, p_100),
            "C": ({"name": "C", "label": "C", "digest": "dC", "behavior": "bC"}, 0.26, p_50),
        }
        inc_eps = [
            _make_ep(f"inc:{t.id}", t.id, 0.23, role="incumbent", probes=p_50, diagnostics=d_ok)
            for t in self.tasks
        ]

        def _rank_subset(names: tuple[str, ...]) -> list[dict]:
            cands = [cand_defs[n][0] for n in names]
            eps = list(inc_eps)
            for n in names:
                meta, sc, pr = cand_defs[n]
                eps.extend(
                    _make_ep(
                        f"{n}:{t.id}", t.id, sc, harness=meta["digest"], role="candidate",
                        candidate=n, probes=pr, diagnostics=d_ok,
                    )
                    for t in self.tasks
                )
            return rank_stage_candidates(
                cands, eps, self.tasks,
                required_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05, incumbent_is_naive_template=True,
            )

        full = _rank_subset(("A", "B", "C"))
        self.assertEqual([r["name"] for r in full], ["A", "B", "C"])
        # All 3 candidates see the EXACT SAME raw incumbent_mean=0.23!
        for r in full:
            self.assertAlmostEqual(r["incumbent_mean"], 0.23, places=6)

        # Pairwise transitivity: A > B, B > C, A > C
        self.assertEqual([r["name"] for r in _rank_subset(("A", "B"))], ["A", "B"])
        self.assertEqual([r["name"] for r in _rank_subset(("B", "C"))], ["B", "C"])
        self.assertEqual([r["name"] for r in _rank_subset(("A", "C"))], ["A", "C"])

        # Leader & finalist selection agree on A!
        leader = pick_stage_leader(
            full, fallback_digest="seed", fallback_label="seed",
            required_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05, incumbent_is_naive_template=True,
        )
        self.assertTrue(leader["advanced"])
        self.assertEqual(leader["digest"], "dA")
        fins = select_finalists(
            [{
                "stage": 1,
                "tasks": [t.id for t in self.tasks],
                "candidates": [cand_defs[n][0] for n in ("A", "B", "C")],
                "ranking": full,
                "episodes": inc_eps,
            }],
            limit=1,
            required_probe_pass_rate=0.70,
            max_diagnostic_violation_rate=0.05,
            incumbent_is_naive_template=True,
        )
        self.assertEqual([f["digest"] for f in fins], ["dA"])

    def test_auto_fast_track_rules_3b_3c_use_gate_policy_cap_tol_and_naive_exemption(self) -> None:
        def _make_sat_view(*, inc_tpl: float, inc_over: float, inc_probe: float, cand_probe: float) -> dict:
            tids = [f"d{i // 2}:t{i}" for i in range(4)]
            inc_tasks = {
                tid: {
                    "template": {"status": "ok", "score": inc_tpl},
                    "episode_mean": inc_tpl + inc_over,
                    "episode_over_template": inc_over,
                    "episode_count": 2,
                    "scored_start_count": 0,
                }
                for tid in tids
            }
            cand_tasks = {
                tid: {
                    "template": {"status": "ok", "score": 0.22},
                    "episode_mean": 0.22,
                    "episode_over_template": 0.0,
                    "episode_count": 2,
                    "scored_start_count": 2,
                }
                for tid in tids
            }
            inc_p = {
                "probe_pass_rate": inc_probe,
                "probe_passed": inc_probe >= 1.0,
                "probe_status": "passed" if inc_probe >= 1.0 else "failed",
            }
            cand_p = {
                "probe_pass_rate": cand_probe,
                "probe_passed": cand_probe >= 1.0,
                "probe_status": "passed" if cand_probe >= 1.0 else "failed",
            }
            eps = [
                _make_ep(
                    f"inc:{i}", tids[i % 4], inc_tpl + inc_over,
                    harness="seed", role="incumbent", probes=inc_p,
                )
                for i in range(8)
            ] + [
                _make_ep(
                    f"c:{i}", tids[i % 4], 0.22,
                    harness="cand_a", role="candidate", candidate="a", scored_start=True, probes=cand_p,
                )
                for i in range(8)
            ]
            cand_entry = {
                "name": "a",
                "digest": "cand_a",
                "template_only": True,
                "decision": {"adopted": False, "probe_pass_rate": cand_probe},
            }
            return {
                "incumbent": "seed",
                "rounds": [{
                    "generation": 1,
                    "finished": True,
                    "incumbent_after": "seed",
                    "plan": {"candidates": [cand_entry]},
                    "candidates": [cand_entry],
                    "episodes": eps,
                    "template_attribution": {
                        "arms": {
                            "incumbent": {"harness": "seed", "tasks": inc_tasks},
                            "a": {"harness": "cand_a", "tasks": cand_tasks},
                        }
                    },
                }],
            }

        policy = GatePolicy(
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            probe_ratchet_cap=0.90,
        )

        # 1) Rule 3b (non-naive inc_tpl=0.14): inc_probe=0.98 -> ratchet capped at 0.90!
        #    cand_probe=0.90 MUST PASS (old uncapped ratchet demanded 0.98!), 0.88 MUST FAIL!
        v_3b_cap_ok = _make_sat_view(inc_tpl=0.14, inc_over=0.006, inc_probe=0.98, cand_probe=0.90)
        ok_cap, _ = _auto_fast_track_status(v_3b_cap_ok, min_delta=0.005, task_cap=0.03, gate_policy=policy)
        self.assertTrue(ok_cap, "Rule 3b must respect GatePolicy 0.90 ratchet cap")
        v_3b_cap_fail = _make_sat_view(inc_tpl=0.14, inc_over=0.006, inc_probe=0.98, cand_probe=0.88)
        self.assertFalse(_auto_fast_track_status(v_3b_cap_fail, min_delta=0.005, task_cap=0.03, gate_policy=policy)[0])

        # 2) Rule 3b: inc_probe=0.85 -> -0.02 tol allows 0.83, blocks 0.80!
        v_3b_tol_ok = _make_sat_view(inc_tpl=0.14, inc_over=0.006, inc_probe=0.85, cand_probe=0.83)
        self.assertTrue(_auto_fast_track_status(v_3b_tol_ok, min_delta=0.005, task_cap=0.03, gate_policy=policy)[0])
        v_3b_tol_fail = _make_sat_view(inc_tpl=0.14, inc_over=0.006, inc_probe=0.85, cand_probe=0.80)
        self.assertFalse(_auto_fast_track_status(v_3b_tol_fail, min_delta=0.005, task_cap=0.03, gate_policy=policy)[0])

        # 3) Rule 3c (naive seed inc_tpl=0.0): ephemeral episode inc_probe=1.00 MUST NOT ratchet!
        #    Protocol floor 0.70 allows cand_probe=0.80, blocks 0.65!
        v_3c_escape = _make_sat_view(inc_tpl=0.0, inc_over=0.21, inc_probe=1.00, cand_probe=0.80)
        ok_3c, _ = _auto_fast_track_status(v_3c_escape, min_delta=0.005, task_cap=0.03, gate_policy=policy)
        self.assertTrue(ok_3c, "Rule 3c must apply naive-seed exemption (protocol floor 0.70, no 1.00 ratchet)")
        v_3c_below = _make_sat_view(inc_tpl=0.0, inc_over=0.21, inc_probe=1.00, cand_probe=0.65)
        self.assertFalse(_auto_fast_track_status(v_3c_below, min_delta=0.005, task_cap=0.03, gate_policy=policy)[0])

        # Verify _recent_template_attribution_voi ranking honors the same GatePolicy bar
        voi = _recent_template_attribution_voi(v_3c_escape, gate_policy=policy)
        self.assertIsNotNone(voi)
        assert voi is not None
        self.assertAlmostEqual(voi["candidate_saturation"]["probe_pass_rate"], 0.80, places=4)

    def test_loop_relay_propose_passes_protocol_probe_floor_not_precalibrated_bar(self) -> None:
        """loop.py passes GatePolicy protocol floor (0.70), not pre-calibrated 0.90, to rank_stage_candidates."""

        probe_decl = (SimpleNamespace(name="p0"),)
        tasks = [SimpleNamespace(id=f"t{i}", dataset="g0", probes=probe_decl, diagnostics=()) for i in range(4)]
        suite = SimpleNamespace(
            id="s_relbar",
            title="s_relbar",
            train=[t.id for t in tasks],
            holdout=[],
            digest="sd_relbar",
            gates=SuiteGates(
                min_delta=0.005,
                task_cap=0.03,
                require_probes=True,
                min_probe_pass_rate=0.70,
                probe_regression_tol=0.02,
            ),
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="s_relbar", generations=2, candidates=1, repeats=1, relay_stages=1, evolver_minutes=40.0,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            inc = _write_harness(root / "inc", digest_id="inc_dig", template_code="v = 1\n")
            cand = _write_harness(root / "cand", digest_id="cand_dig", template_code="v = 2\n")
            run_id = "evo:relbar"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": suite.train, "digest": suite.digest},
                    "seed": {"digest": "other_seed", "behavior": "b_seed", "name": "seed"},
                })
            # Incumbent has 95% probes -> _calibrated_target_probe_bar returns 0.90,
            # yet _relay_propose MUST pass the protocol floor 0.70 so rank_stage_candidates
            # evaluates incumbent feasibility against 0.70 and calibrates candidate against stage_inc_probes!
            p_95 = {"probe_pass_rate": 0.95, "probe_passed": False, "probe_status": "failed"}
            p_92 = {"probe_pass_rate": 0.92, "probe_passed": False, "probe_status": "failed"}
            stage_entries = [
                *[
                    _make_ep(f"inc:{t.id}", t.id, 0.20, harness=inc.digest, role="incumbent", probes=p_95)
                    for t in tasks
                ],
                *[
                    _make_ep(
                        f"c:{t.id}", t.id, 0.24, harness=cand.digest, role="candidate", candidate="r1a", probes=p_92,
                    )
                    for t in tasks
                ],
            ]
            seen_req_probes: list[float | None] = []
            orig_rank = rank_stage_candidates

            def _spy_rank(*args, **kwargs):
                seen_req_probes.append(kwargs.get("required_probe_pass_rate"))
                return orig_rank(*args, **kwargs)

            cand_item = {"name": "r1a", "label": "g1r1a", "digest": cand.digest, "behavior": "b_cand", "harness": cand}
            snap = Snapshot(until=0, guidance={t.id: "g0" for t in tasks})
            state = evo.state(evo.view(run_id))
            with (
                patch("ecogym.evolution.loop.rank_stage_candidates", side_effect=_spy_rank),
                patch("ecogym.evolution.loop.resolve", side_effect=lambda d: cand if d == cand.digest else inc),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"b_{h.digest}"),
                patch.object(evo, "_base_measurement", return_value=None),
                patch.object(evo, "_orchestration_digest", return_value="o0"),
                patch.object(evo, "_load_relay_stage_checkpoints", return_value={}),
                patch.object(evo, "_incumbent_baseline", return_value={t.id: 0.20 for t in tasks}),
                patch.object(evo, "_incumbent_prior_entries", return_value={}),
                patch.object(evo, "_plan_relay_stage", return_value=("p1", tasks, [cand_item])),
                patch.object(evo, "_relay_stage_fast_track", return_value=(True, False)),
                patch.object(evo, "_fast_track_templates", return_value=stage_entries),
                patch.object(evo, "_prefetch_round_v2_metadata", return_value={}),
                patch.object(evo, "_incumbent_is_naive_template", return_value=False),
                patch.object(evo, "_promote_relay_finalists", return_value=[]),
            ):
                evo._relay_propose(run_id, 1, inc, evo.view(run_id), state, snap, "m0")
            self.assertEqual(seen_req_probes, [0.70])

    def test_infeasible_incumbent_ratchet_never_vetoes_protocol_feasible_candidate_1a_and_1b(self) -> None:
        """Auditor Bug 1A & 1B: infeasible incumbent ratchet must never veto a protocol-feasible candidate."""

        gates = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            task_cap=0.03,
            resamples=200,
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
        )
        t_objs = [
            SimpleNamespace(id="t0", dataset="g0"),
            SimpleNamespace(id="t1", dataset="g0"),
            SimpleNamespace(id="t2", dataset="g1"),
            SimpleNamespace(id="t3", dataset="g1"),
        ]
        groups = {t.id: t.dataset for t in t_objs}
        ev_inc = _make_stage_eval(self.stages[0], 0.30, block_sd=0.004, seed=1)
        ev_cand = _make_stage_eval(self.stages[0], 0.28, block_sd=0.004, seed=2)

        # --- Case 1A: single-task active-control collapse on incumbent (t3 ac=0.0) ---
        inc_p_1a = {
            "t0": {"probe_pass_rate": 1.0, "probe_passed": True, "probe_status": "passed",
                   "active_control_pass_rate": 1.0, "active_control_total": 4},
            "t1": {"probe_pass_rate": 1.0, "probe_passed": True, "probe_status": "passed",
                   "active_control_pass_rate": 1.0, "active_control_total": 4},
            "t2": {"probe_pass_rate": 1.0, "probe_passed": True, "probe_status": "passed",
                   "active_control_pass_rate": 1.0, "active_control_total": 4},
            "t3": {"probe_pass_rate": 0.50, "probe_passed": False, "probe_status": "failed",
                   "active_control_pass_rate": 0.0, "active_control_total": 4},
        }
        cand_p_1a = {
            t.id: {"probe_pass_rate": 0.80, "probe_passed": False, "probe_status": "failed",
                   "active_control_pass_rate": 0.80, "active_control_total": 4}
            for t in t_objs
        }
        pairs_1a = [
            TaskPair(
                t.id, (ev_cand,), (ev_inc,), group=t.dataset,
                probe_passed=False, probe_pass_rate=0.80, probe_status="failed",
                active_control_pass_rate=0.80, active_control_total=4,
                incumbent_probe_pass_rate=inc_p_1a[t.id]["probe_pass_rate"],
                incumbent_active_control_pass_rate=inc_p_1a[t.id]["active_control_pass_rate"],
            )
            for t in t_objs
        ]
        dec_1a = compare_suite(pairs_1a, gates, "bug1a", deterministic=True)
        self.assertTrue(dec_1a.adopted, dec_1a)
        self.assertEqual(dec_1a.reason, "feasibility_improvement")

        cands_1a = [{"name": "a", "label": "g1a", "digest": "d_a", "behavior": "b_a"}]
        entries_1a = [
            *[_make_ep(f"i:{t.id}", t.id, 0.30, role="incumbent", probes=inc_p_1a[t.id]) for t in t_objs],
            *[_make_ep(f"c:{t.id}", t.id, 0.28, role="candidate", candidate="a", probes=cand_p_1a[t.id])
              for t in t_objs],
        ]
        ranked_1a = rank_stage_candidates(
            cands_1a, entries_1a, t_objs,
            required_probe_pass_rate=0.70, task_groups=groups, incumbent_probes=inc_p_1a,
        )
        self.assertTrue(ranked_1a[0]["feasible"], ranked_1a[0])
        self.assertFalse(ranked_1a[0]["incumbent_feasible"], ranked_1a[0])
        self.assertTrue(ranked_1a[0]["feasibility_dominates_incumbent"], ranked_1a[0])
        self.assertTrue(ranked_1a[0]["beats_incumbent"], ranked_1a[0])
        fins_1a = select_finalists(
            [{"stage": 1, "tasks": [t.id for t in t_objs], "candidates": cands_1a, "ranking": ranked_1a}],
            limit=1,
            required_probe_pass_rate=0.70,
            task_groups=groups,
            incumbent_probes=inc_p_1a,
        )
        self.assertEqual([f["name"] for f in fins_1a], ["a"])
        self.assertTrue(fins_1a[0]["feasible"])

        # --- Case 1B: multi-group collapse (inc g0=1.0, g1=0.0; cand g0=0.85, g1=0.80) ---
        inc_p_1b = {
            t.id: {
                "probe_pass_rate": 1.0 if t.dataset == "g0" else 0.0,
                "probe_passed": t.dataset == "g0",
                "probe_status": "passed" if t.dataset == "g0" else "failed",
                "active_control_pass_rate": 1.0 if t.dataset == "g0" else 0.0,
                "active_control_total": 4,
            }
            for t in t_objs
        }
        cand_p_1b = {
            t.id: {
                "probe_pass_rate": 0.85 if t.dataset == "g0" else 0.80,
                "probe_passed": False,
                "probe_status": "failed",
                "active_control_pass_rate": 0.85 if t.dataset == "g0" else 0.80,
                "active_control_total": 4,
            }
            for t in t_objs
        }
        pairs_1b = [
            TaskPair(
                t.id, (ev_cand,), (ev_inc,), group=t.dataset,
                probe_passed=False,
                probe_pass_rate=cand_p_1b[t.id]["probe_pass_rate"],
                probe_status="failed",
                active_control_pass_rate=cand_p_1b[t.id]["active_control_pass_rate"],
                active_control_total=4,
                incumbent_probe_pass_rate=inc_p_1b[t.id]["probe_pass_rate"],
                incumbent_active_control_pass_rate=inc_p_1b[t.id]["active_control_pass_rate"],
            )
            for t in t_objs
        ]
        dec_1b = compare_suite(pairs_1b, gates, "bug1b", deterministic=True)
        self.assertTrue(dec_1b.adopted, dec_1b)
        self.assertEqual(dec_1b.reason, "feasibility_improvement")

        entries_1b = [
            *[_make_ep(f"i:{t.id}", t.id, 0.30, role="incumbent", probes=inc_p_1b[t.id]) for t in t_objs],
            *[_make_ep(f"c:{t.id}", t.id, 0.28, role="candidate", candidate="a", probes=cand_p_1b[t.id])
              for t in t_objs],
        ]
        ranked_1b = rank_stage_candidates(
            cands_1a, entries_1b, t_objs,
            required_probe_pass_rate=0.70, task_groups=groups, incumbent_probes=inc_p_1b,
        )
        self.assertTrue(ranked_1b[0]["feasible"], ranked_1b[0])
        self.assertFalse(ranked_1b[0]["incumbent_feasible"], ranked_1b[0])
        self.assertTrue(ranked_1b[0]["feasibility_dominates_incumbent"], ranked_1b[0])
        self.assertTrue(ranked_1b[0]["beats_incumbent"], ranked_1b[0])

        # Stepping-stone preservation: cand (0.55) vs uniformly infeasible inc (0.50) does NOT claim
        # feasibility dominance (still infeasible < 0.70), so score drop rejects cleanly!
        ev_hi = _make_stage_eval(self.stages[0], 0.35, block_sd=0.004, seed=3)
        pairs_ss_lo = [
            TaskPair(
                t.id, (ev_cand,), (ev_inc,), group=t.dataset,
                probe_passed=False, probe_pass_rate=0.55, probe_status="failed",
                active_control_pass_rate=0.55, active_control_total=4,
                incumbent_probe_pass_rate=0.50, incumbent_active_control_pass_rate=0.50,
            )
            for t in t_objs
        ]
        dec_ss_lo = compare_suite(pairs_ss_lo, gates, "ss-lo", deterministic=True)
        self.assertFalse(dec_ss_lo.adopted, dec_ss_lo)
        pairs_ss_hi = [
            TaskPair(
                t.id, (ev_hi,), (ev_inc,), group=t.dataset,
                probe_passed=False, probe_pass_rate=0.55, probe_status="failed",
                active_control_pass_rate=0.55, active_control_total=4,
                incumbent_probe_pass_rate=0.50, incumbent_active_control_pass_rate=0.50,
            )
            for t in t_objs
        ]
        dec_ss_hi = compare_suite(pairs_ss_hi, gates, "ss-hi", deterministic=True)
        self.assertTrue(dec_ss_hi.adopted, dec_ss_hi)
        self.assertEqual(dec_ss_hi.reason, "improved")

    def test_diagnostic_infeasible_incumbent_relay_outer_alignment_2a_and_2b(self) -> None:
        """Auditor Bug 2A & 2B: diagnostic-infeasible incumbent gives identical Relay & Outer dominance."""

        t_objs = [
            SimpleNamespace(id="t0", dataset="g0"),
            SimpleNamespace(id="t1", dataset="g0"),
            SimpleNamespace(id="t2", dataset="g1"),
            SimpleNamespace(id="t3", dataset="g1"),
        ]
        groups = {t.id: t.dataset for t in t_objs}
        ev_inc = _make_stage_eval(self.stages[0], 0.30, block_sd=0.004, seed=11)
        ev_cand = _make_stage_eval(self.stages[0], 0.28, block_sd=0.004, seed=12)
        cands = [{"name": "a", "label": "g1a", "digest": "d_a", "behavior": "b_a"}]
        d_inc = {"violation_rate": 0.25, "diagnostic_status": "ok"}
        d_cand = {"violation_rate": 0.00, "diagnostic_status": "ok"}
        p_90 = {
            "probe_pass_rate": 0.90, "probe_passed": False, "probe_status": "failed",
            "active_control_pass_rate": 0.90, "active_control_total": 4,
        }

        # --- Case 2A: diagnostics only (require_probes=False, max_diagnostic_violation_rate=0.05) ---
        gates_2a = SuiteGates(
            min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=200,
            require_probes=False, max_diagnostic_violation_rate=0.05,
        )
        pairs_2a = [
            TaskPair(
                t.id, (ev_cand,), (ev_inc,), group=t.dataset,
                diagnostic_violation_rate=0.00, diagnostic_status="ok",
                incumbent_diagnostic_violation_rate=0.25, incumbent_diagnostic_status="ok",
            )
            for t in t_objs
        ]
        dec_2a = compare_suite(pairs_2a, gates_2a, "bug2a", deterministic=True)
        self.assertTrue(dec_2a.adopted, dec_2a)
        self.assertEqual(dec_2a.reason, "feasibility_improvement")

        entries_2a = [
            *[_make_ep(f"i:{t.id}", t.id, 0.30, role="incumbent", diagnostics=d_inc) for t in t_objs],
            *[_make_ep(f"c:{t.id}", t.id, 0.28, role="candidate", candidate="a", diagnostics=d_cand)
              for t in t_objs],
        ]
        ranked_2a = rank_stage_candidates(
            cands, entries_2a, t_objs,
            max_diagnostic_violation_rate=0.05, task_groups=groups,
        )
        self.assertFalse(ranked_2a[0]["incumbent_feasible"], ranked_2a[0])
        self.assertTrue(ranked_2a[0]["feasible"], ranked_2a[0])
        self.assertTrue(ranked_2a[0]["feasibility_dominates_incumbent"], ranked_2a[0])
        self.assertTrue(ranked_2a[0]["beats_incumbent"], ranked_2a[0])

        # --- Case 2B: probes + diagnostics (both pass probes at 0.90, inc fails diag at 0.25 > 0.05) ---
        gates_2b = SuiteGates(
            min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=200,
            require_probes=True, min_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05,
        )
        pairs_2b = [
            TaskPair(
                t.id, (ev_cand,), (ev_inc,), group=t.dataset,
                probe_passed=False, probe_pass_rate=0.90, probe_status="failed",
                active_control_pass_rate=0.90, active_control_total=4,
                incumbent_probe_pass_rate=0.90, incumbent_active_control_pass_rate=0.90,
                diagnostic_violation_rate=0.00, diagnostic_status="ok",
                incumbent_diagnostic_violation_rate=0.25, incumbent_diagnostic_status="ok",
            )
            for t in t_objs
        ]
        dec_2b = compare_suite(pairs_2b, gates_2b, "bug2b", deterministic=True)
        self.assertTrue(dec_2b.adopted, dec_2b)
        self.assertEqual(dec_2b.reason, "feasibility_improvement")

        entries_2b = [
            *[_make_ep(f"i:{t.id}", t.id, 0.30, role="incumbent", probes=p_90, diagnostics=d_inc) for t in t_objs],
            *[_make_ep(f"c:{t.id}", t.id, 0.28, role="candidate", candidate="a", probes=p_90, diagnostics=d_cand)
              for t in t_objs],
        ]
        ranked_2b = rank_stage_candidates(
            cands, entries_2b, t_objs,
            required_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05, task_groups=groups,
        )
        self.assertFalse(ranked_2b[0]["incumbent_feasible"], ranked_2b[0])
        self.assertTrue(ranked_2b[0]["feasible"], ranked_2b[0])
        self.assertTrue(ranked_2b[0]["feasibility_dominates_incumbent"], ranked_2b[0])
        self.assertTrue(ranked_2b[0]["beats_incumbent"], ranked_2b[0])

        # Verify loop._build_task_pair & verify._compare thread incumbent diagnostics into compare_suite()
        tp_built = Evolution._build_task_pair(
            t_objs[0], (ev_cand,), (ev_inc,),
            {
                "probe_passed": None, "probe_pass_rate": None, "probe_status": "not_declared",
                "diagnostic_violation_rate": 0.0, "diagnostic_status": "ok",
                "incumbent_diagnostic_violation_rate": 0.25, "incumbent_diagnostic_status": "ok",
                "failed_probes": (),
            },
        )
        self.assertEqual(tp_built.incumbent_diagnostic_violation_rate, 0.25)
        self.assertEqual(tp_built.incumbent_diagnostic_status, "ok")

        evals_v = {
            "seed": {t.id: (ev_inc,) for t in t_objs},
            "final": {t.id: (ev_cand,) for t in t_objs},
        }
        diags_v = {
            "seed": {t.id: dict(d_inc) for t in t_objs},
            "final": {t.id: dict(d_cand) for t in t_objs},
        }
        with patch(
            "ecogym.evolution.verify.task_spec",
            side_effect=lambda tid: SimpleNamespace(
                id=tid, dataset=groups[tid], probes=(), diagnostics=("d0",),
            ),
        ):
            cmp_res = verify._compare(
                evals_v, gates_2a, "v-diag-2a", ("final", "seed"),
                diagnostics_by_version=diags_v,
            )
        self.assertIsNotNone(cmp_res)
        assert cmp_res is not None
        self.assertTrue(cmp_res["adopted"], cmp_res)
        self.assertEqual(cmp_res["reason"], "feasibility_improvement")


if __name__ == "__main__":
    unittest.main()
