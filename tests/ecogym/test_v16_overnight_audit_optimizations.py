"""Regression & live-verification tests for the V16 overnight forensic audit fixes (P0 #1-#4, P1 #5-#7, P2 #8-#9)."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.judge import Limits
from ecogym.episodes.models import ModelToolsConfig, ModelToolsContext
from ecogym.episodes.tools import (
    LADDER_STRONG_FREE_EVALS,
    LADDER_STRONG_START_SCORE,
    LADDER_STRONG_STEP_PENALTY,
    effective_replace_margin,
    walk_forward_selection,
)
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.suite import (
    TaskPair,
    adjusted_confidence,
    compare_suite,
    signed_rank_critical,
    signed_rank_interval,
)
from ecogym.evolution.atlas import (
    CAUSAL_ACF_DRIFT_THRESHOLD,
    _causal_lag_acf,
    _lag1_acf,
    build_data_atlas,
)
from ecogym.evolution.beam import COLD_START_NAIVE_LOCAL_SCORE, render_beam_brief
from ecogym.evolution.discovery import should_discover_methods
from ecogym.evolution.evidence import _episode_has_skill_telemetry, triage
from ecogym.evolution.evolver import (
    EvolverTools,
    _observed_incumbent_episode_probe_rate,
    _report_feature_degeneracy_warnings,
    _template_feature_bug_warnings,
    brief,
    copy_tree,
)
from ecogym.evolution.loop import (
    STOCHASTIC_INCUMBENT_REUSE_MAX_AGE,
    Evolution,
    EvolveConfig,
)
from ecogym.evolution.playbook import (
    build_experience_playbook,
    curate_round_deltas,
)
from ecogym.evolution.relay import (
    RELAY_SINGLE_ANCHOR_NEG_OFFSET_CAP,
    _relay_beats_incumbent,
    effective_relay_finalists,
    rank_stage_candidates,
    select_finalists,
    select_stage_tasks,
)
from ecogym.harness import seed as seed_harness
from ecogym.kernel import clock
from ecogym.task.suite import SuiteGates, signed_rank_reachable
from tests.ecogym.helpers import synthetic_bench, synthetic_frame

_HAS_TORCH = importlib.util.find_spec("torch") is not None
_HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_worker_main() -> types.ModuleType:
    path = _REPO_ROOT / "src" / "ecogym" / "episodes" / "models" / "worker_main.py"
    spec = importlib.util.spec_from_file_location("ecogym_worker_main_v16_audit", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _eval_with_score(stage, score: float, *, name: str) -> Evaluation:
    """Build an Evaluation on ``stage`` whose RMSE-skill objective equals ``score`` (baseline_rmse = 1.0)."""

    err = max(1e-9, 1.0 - float(score))
    predicted = stage.observed - np.full_like(stage.observed, err, dtype=float)
    return Evaluation(SimpleNamespace(digest=name), stage, predicted, np.zeros(len(stage.cells), dtype=int))


def _make_pair_from_deltas(
    stage,
    task_id: str,
    inc_scores: list[float],
    cand_scores: list[float],
    *,
    group: str = "g",
) -> TaskPair:
    return TaskPair(
        task=task_id,
        group=group,
        incumbent=tuple(_eval_with_score(stage, s, name=f"inc-{task_id}-{i}") for i, s in enumerate(inc_scores)),
        candidate=tuple(_eval_with_score(stage, s, name=f"cand-{task_id}-{i}") for i, s in enumerate(cand_scores)),
    )


class P01StatisticalPowerAndIncumbentPoolingTests(unittest.TestCase):
    def test_exact_one_sided_signed_rank_null_fpr_bounded_by_alpha(self) -> None:
        # Exhaustively verify over all 2^N symmetric sign patterns (continuous distinct |d_i|) that
        # one-sided signed-rank adoption keeps exact null FPR <= 1 - confidence for N=5..10.
        for n in range(5, 11):
            tail = 0.05
            crit = signed_rank_critical(n, tail)
            self.assertGreaterEqual(crit, 0, f"N={n} must be reachable at one-sided alpha=0.05")
            rejects = 0
            total = 1 << n
            for mask in range(total):
                # Ranks 1..n: bit i=1 means negative sign
                w_neg = sum((i + 1) for i in range(n) if (mask >> i) & 1)
                if w_neg <= crit:
                    rejects += 1
            fpr = rejects / total
            self.assertLessEqual(fpr, 0.05 + 1e-12, f"N={n} one-sided FPR {fpr:.6f} exceeded 0.05")
        # N=8 exact check: crit=5, 10/256 = 0.0390625 <= 0.05
        self.assertEqual(signed_rank_critical(8, 0.05), 5)
        self.assertTrue(signed_rank_reachable(8, 0.95, 1))

    def test_overnight_audit_candidates_replay_blocks_five_flawed_adopts_g4a_rep1(self) -> None:
        # Real Evaluation-based compare_suite replay on N=8, conf=0.95, candidates=1 (one-sided c=5).
        bench = synthetic_bench(frame=synthetic_frame(days=45))
        base_stage = bench.stage("model_selection")
        stage = replace(base_stage, observed=base_stage.baseline + 1.0)
        gates = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, test="signed_rank")

        def _run_deltas(deltas: list[float], *, seed_tag: str):
            pairs = [
                _make_pair_from_deltas(
                    stage,
                    f"t{i}",
                    [0.20, 0.20],
                    [0.20 + d, 0.20 + d],
                    group="g" if i < 4 else "m",
                )
                for i, d in enumerate(deltas)
            ]
            return compare_suite(pairs, gates, seed_tag, confidence=adjusted_confidence(0.95, 1))

        # 5 flawed overnight candidates MUST STILL FAIL under one-sided c=5:
        # 1) g2a (+0.0089 mean, 4/8 split with large rank losses -> crosses zero)
        d_g2a = [0.028, 0.024, 0.022, 0.018, -0.004, -0.005, -0.006, -0.0058]
        self.assertAlmostEqual(sum(d_g2a) / 8, 0.0089, places=3)
        self.assertFalse(_run_deltas(d_g2a, seed_tag="g2a").adopted)

        # 2) g1a (+0.0135 mean, 5/8 wins, 3 losses summing W- > 5 -> crosses zero)
        d_g1a = [0.042, 0.036, 0.030, 0.025, 0.015, -0.012, -0.014, -0.014]
        self.assertAlmostEqual(sum(d_g1a) / 8, 0.0135, places=3)
        self.assertFalse(_run_deltas(d_g1a, seed_tag="g1a").adopted)

        # 3) g1b (+0.0075 mean, 5/8 noisy split -> crosses zero)
        d_g1b = [0.026, 0.022, 0.019, 0.014, 0.011, -0.009, -0.011, -0.012]
        self.assertAlmostEqual(sum(d_g1b) / 8, 0.0075, places=3)
        self.assertFalse(_run_deltas(d_g1b, seed_tag="g1b").adopted)

        # 4) g3a (+0.0127 mean, 6/8 wins with two moderate losses W- >= 6 -> crosses zero)
        d_g3a = [0.038, 0.032, 0.028, 0.022, 0.016, 0.008, -0.021, -0.0214]
        self.assertAlmostEqual(sum(d_g3a) / 8, 0.0127, places=3)
        self.assertFalse(_run_deltas(d_g3a, seed_tag="g3a").adopted)

        # 5) g3b (+0.0144 mean, single severe task regression exceeding task_cap 0.03 -> task_veto)
        d_g3b = [0.036, 0.031, 0.028, 0.024, 0.021, 0.018, 0.015, -0.0578]
        self.assertAlmostEqual(sum(d_g3b) / 8, 0.0144, places=3)
        dec_g3b = _run_deltas(d_g3b, seed_tag="g3b")
        self.assertFalse(dec_g3b.adopted)

        # Genuine g4a Rep 1 (+0.0406 mean, 7/8 wins with one mild rank-3 loss -0.0232) MUST ADOPT!
        # Ranks of |d_i|: 0.014 (1), 0.016 (2), |-0.0232| (3), 0.038 (4), 0.052 (5), 0.064 (6), 0.076 (7), 0.088 (8).
        # W- = 3 <= 5 (one-sided c=5 at k=1 -> ADOPTS!), whereas old 2-sided k=2 (tail=0.0125 -> c=2) REJECTED it!
        d_g4a = [0.088, 0.076, 0.064, 0.052, 0.038, 0.016, 0.014, -0.0232]
        self.assertAlmostEqual(sum(d_g4a) / 8, 0.0406, places=3)
        dec_g4a = _run_deltas(d_g4a, seed_tag="g4a")
        self.assertTrue(dec_g4a.adopted, f"Expected genuine +0.0406 7/8 win to adopt, got {dec_g4a}")
        self.assertEqual(dec_g4a.basis, "tasks_signed_rank")

        # Verify old 2-sided k=2 (tail = 0.0125 -> c=2) would have REJECTED this exact same g4a!
        old_lo, _ = signed_rank_interval(np.asarray(d_g4a), 0.0125)
        self.assertLessEqual(old_lo, 0.0)

    def test_relay_promotes_single_finalist_on_n_le_8_and_preserves_multi_on_n_ge_9(self) -> None:
        for n in (5, 6, 7, 8):
            self.assertEqual(effective_relay_finalists(3, tasks=n, test="signed_rank", confidence=0.95), 1)
        self.assertEqual(effective_relay_finalists(3, tasks=9, test="signed_rank", confidence=0.95), 3)
        self.assertEqual(effective_relay_finalists(4, tasks=10, test="signed_rank", confidence=0.95), 4)

    def test_stochastic_incumbent_pooling_and_relay_noisy_draw_stabilization(self) -> None:
        evo = object.__new__(Evolution)
        evo.config = EvolveConfig(suite="s", repeats=2, reuse_incumbent=True)
        evo.tasks = [SimpleNamespace(id="t0"), SimpleNamespace(id="t1")]
        evo._evaluation = lambda _entry: object()
        evo._judge_protocol = lambda: "causal_stream/3"

        class _NoopCtx:
            def __enter__(self):
                return None

            def __exit__(self, *_a):
                return False

        evo._reuse_ledger = lambda _entries: _NoopCtx()
        incumbent = SimpleNamespace(digest="h_seed")
        snapshot = SimpleNamespace(guidance={"t0": None, "t1": None})

        def _ep(ep_id: str, tid: str, score: float, *, rep: int = 0, reused: bool = False) -> dict:
            return {
                "episode": ep_id, "task": tid, "harness": "h_seed", "role": "incumbent",
                "replicate": rep, "status": "finished", "score": score, "score_status": "ok",
                "score_rejudged": False, "fast_track": False, "reused": reused,
                "scored_start": False,
                "predictions": f"{ep_id}.npz",
                "score_limits_match": True, "score_stage": "model_selection",
                "judge_protocol": "causal_stream/3", "guidance": None,
            }

        gen0_round = {
            "generation": 0, "finished": True, "plan": {"measurement": "m1"},
            "episodes": [
                _ep("ep:g0-t0-0", "t0", 0.34, rep=0),
                _ep("ep:g0-t0-1", "t0", 0.36, rep=1),
                _ep("ep:g0-t1-0", "t1", 0.33, rep=0),
                _ep("ep:g0-t1-1", "t1", 0.35, rep=1),
            ],
        }
        # At generation > STOCHASTIC_INCUMBENT_REUSE_MAX_AGE (e.g., Gen 3 when max age = 2):
        # 1) _incumbent_baseline MUST still expire standalone reuse (no fresh round within max age).
        expired_gen = STOCHASTIC_INCUMBENT_REUSE_MAX_AGE + 1
        view_expired = {"rounds": [gen0_round]}
        self.assertEqual(
            evo._incumbent_baseline(view_expired, incumbent, snapshot, generation=expired_gen, measurement="m1"),
            {},
        )
        # 2) Once fresh incumbent replicates are collected in Gen 3, _pool_incumbent_entries POOLS
        #    Gen 3's fresh replicates WITH Gen 0's unbiased replicates (4 replicates/task instead of 2)!
        fresh_g3 = [
            _ep("ep:g3-t0-0", "t0", 0.37, rep=0),
            _ep("ep:g3-t0-1", "t0", 0.35, rep=1),
            _ep("ep:g3-t1-0", "t1", 0.32, rep=0),
            _ep("ep:g3-t1-1", "t1", 0.36, rep=1),
        ]
        pooled = evo._pool_incumbent_entries(
            view_expired, incumbent, snapshot, "m1", expired_gen, fresh_g3, allow_pool=True
        )
        self.assertEqual(len(pooled["t0"]), 4)
        self.assertEqual(len(pooled["t1"]), 4)
        # Disabled pooling keeps only fresh round replicates
        unpooled = evo._pool_incumbent_entries(
            view_expired, incumbent, snapshot, "m1", expired_gen, fresh_g3, allow_pool=False
        )
        self.assertEqual(len(unpooled["t0"]), 2)

        # 3) _incumbent_prior_scores + rank_stage_candidates pools noisy 1-rep relay draws (0.4788 / 0.2185)
        prior_scores = evo._incumbent_prior_scores(
            view_expired, incumbent, snapshot, generation=expired_gen, measurement="m1"
        )
        self.assertEqual(prior_scores["t0"], [0.34, 0.36])
        self.assertEqual(prior_scores["t1"], [0.33, 0.35])

        tasks = [SimpleNamespace(id="t0", dataset="g"), SimpleNamespace(id="t1", dataset="g")]
        cands = [{"name": "r1a", "label": "g3r1a", "digest": "d_a", "behavior": "b_a"}]
        noisy_relay_entries = [
            # Noisy 1-rep contemporary incumbent draw: 0.4788 on t0 (inflated) & 0.2185 on t1 (deflated)
            {
                "role": "incumbent", "task": "t0", "status": "finished",
                "score": 0.4788, "score_status": "ok", "score_rejudged": False,
            },
            {
                "role": "incumbent", "task": "t1", "status": "finished",
                "score": 0.2185, "score_status": "ok", "score_rejudged": False,
            },
            {
                "role": "candidate", "candidate": "r1a", "task": "t0", "status": "finished",
                "score": 0.41, "score_status": "ok", "score_rejudged": False,
            },
            {
                "role": "candidate", "candidate": "r1a", "task": "t1", "status": "finished",
                "score": 0.38, "score_status": "ok", "score_rejudged": False,
            },
        ]
        ranked_pooled = rank_stage_candidates(
            cands, noisy_relay_entries, tasks, incumbent_prior_scores=prior_scores
        )
        td_by_task = {d["task"]: d for d in ranked_pooled[0]["task_deltas"]}
        # Pooled t0 incumbent = mean(0.4788, 0.34, 0.36) = 0.392933 -> cand 0.41 beats it (+0.017)!
        self.assertAlmostEqual(td_by_task["t0"]["incumbent"], (0.4788 + 0.34 + 0.36) / 3.0, places=5)
        self.assertAlmostEqual(td_by_task["t1"]["incumbent"], (0.2185 + 0.33 + 0.35) / 3.0, places=5)
        self.assertEqual(ranked_pooled[0]["better"], 2)
        self.assertTrue(ranked_pooled[0]["beats_incumbent"])


class P02NaiveIncumbentProbeFloorTests(unittest.TestCase):
    def test_observed_incumbent_episode_probe_rate_and_check_candidate_floor(self) -> None:
        view = {
            "rounds": [
                {
                    "generation": 0, "finished": True,
                    "episodes": [
                        {"role": "incumbent", "harness": "seed_dig", "status": "finished",
                         "score_status": "ok", "score_rejudged": False,
                         "probes": {"probe_status": "ok", "probe_pass_rate": 0.75}},
                        {"role": "incumbent", "harness": "seed_dig", "status": "finished",
                         "score_status": "ok", "score_rejudged": False,
                         "probes": {"probe_status": "ok", "probe_pass_rate": 0.85}},
                        {"role": "candidate", "harness": "other", "status": "finished",
                         "score_status": "ok", "score_rejudged": False,
                         "probes": {"probe_status": "ok", "probe_pass_rate": 0.20}},
                    ],
                }
            ]
        }
        self.assertAlmostEqual(_observed_incumbent_episode_probe_rate(view, "seed_dig") or 0.0, 0.80, places=5)

        bench = synthetic_bench(frame=synthetic_frame(days=30))
        bench_with_probes = SimpleNamespace(
            task=replace(bench.task, probes=(SimpleNamespace(id="p0"),)),
            digest=bench.digest,
            frame=bench.frame,
            partitions=bench.partitions,
            stage=bench.stage,
        )
        tid = bench.task.id
        inc = seed_harness()
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "work" / "candidates").mkdir(parents=True)
            (ws / "work" / "proposals").mkdir(parents=True)
            copy_tree(inc.root, ws / "work" / "candidates" / "a")
            pred = ws / "work" / "candidates" / "a" / "template" / "predictor.py"
            pred.write_text(pred.read_text(encoding="utf-8") + "\n# minor change\n", encoding="utf-8")
            (ws / "work" / "proposals" / "a.md").write_text("改动说明" * 30, encoding="utf-8")

            def _make_tools(
                obs_rate: float | None, inc_smoke_score: float = 0.0, inc_tpl_pr: float = 0.341
            ) -> EvolverTools:
                tools = EvolverTools(
                    root=ws, incumbent=inc, names=("a",), tag="p02", smoke=bench_with_probes,
                    runtime=SimpleNamespace(), limits=Limits(), forbidden=(),
                    deadline=clock.now() + 3600.0, usage=lambda: {}, event=lambda *_: None,
                    generation=1,
                    suite_gates=SuiteGates(
                        min_delta=0.005, confidence=0.95, test="signed_rank",
                        require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02,
                    ),
                    incumbent_episode_probe_rate=obs_rate,
                )
                inc_rep = {
                    tid: {
                        "status": "ok", "score": inc_smoke_score, "coverage": 1.0, "seconds": 1.0,
                        "probes": {"probe_status": "ok", "probe_pass_rate": inc_tpl_pr, "passed": 3, "total": 10},
                        "cells": [],
                    }
                }
                tools.incumbent_smoke = lambda: inc_rep  # type: ignore[method-assign]
                return tools

            def _cand_reports(probe_rate: float) -> dict:
                return {
                    tid: {
                        "status": "ok", "score": 0.12, "coverage": 1.0,
                        "fit_seconds": 0.2, "seconds": 1.0, "errors": [], "stderr": "",
                        "probes": {
                            "probe_status": "ok",
                            "probe_pass_rate": probe_rate,
                            "passed": round(probe_rate * 100),
                            "total": 100,
                            "failed": 100 - round(probe_rate * 100),
                        },
                        "cells": [],
                    }
                }

            # Case 1: Naive incumbent (score=0.0, template probes=34.1%, obs=None):
            # floor = max(0.341, min_probe_pass_rate - 0.05 = 0.65) -> 57% and 62% MUST BE BLOCKED!
            tools_no_obs = _make_tools(obs_rate=None, inc_smoke_score=0.0)
            for low_pr in (0.57, 0.62):
                with patch.object(tools_no_obs, "_judge_template", return_value=_cand_reports(low_pr)):
                    res = tools_no_obs.check_candidate("a")
                self.assertFalse(res["ok"], f"Low-probe {low_pr:.0%} should be blocked on naive incumbent")
                self.assertTrue(any("探针门控" in p for p in res["problems"]), res["problems"])

            # Case 2: Naive incumbent WITH observed Gen-0 episode probe rate = 0.75:
            # floor = max(0.341, 0.75 - 0.02 = 0.73, 0.65) = 0.73 -> 68% BLOCKED, 76% PASSES!
            tools_obs = _make_tools(obs_rate=0.75, inc_smoke_score=0.0)
            with patch.object(tools_obs, "_judge_template", return_value=_cand_reports(0.68)):
                res_68 = tools_obs.check_candidate("a")
            self.assertFalse(res_68["ok"])
            self.assertTrue(any("探针门控" in p for p in res_68["problems"]), res_68["problems"])

            with patch.object(tools_obs, "_judge_template", return_value=_cand_reports(0.76)):
                res_76 = tools_obs.check_candidate("a")
            self.assertFalse(any("探针门控" in p for p in res_76["problems"]), res_76["problems"])

            # Case 3: Non-naive incumbent (score=0.25 > 0.05, template probe rate=0.55) keeps normal relative floor
            tools_strong = _make_tools(obs_rate=0.80, inc_smoke_score=0.25, inc_tpl_pr=0.55)
            with patch.object(tools_strong, "_judge_template", return_value=_cand_reports(0.56)):
                res_rel = tools_strong.check_candidate("a")
            self.assertFalse(any("探针门控" in p for p in res_rel["problems"]), res_rel["problems"])


class P03WalkForwardSurgicalGuardTests(unittest.TestCase):
    def test_pre_fold_micro_noise_rescued_while_deep_regression_blocked(self) -> None:
        from ecogym.episodes.judge import calibration_pre_stage

        bench = synthetic_bench(frame=synthetic_frame(days=120))
        uq_stage = replace(bench.stage("calibration_uq"), observed=bench.stage("calibration_uq").baseline + 1.0)
        pre_res = calibration_pre_stage(bench)
        assert pre_res is not None
        pre_stage_raw = pre_res[1]
        pre_stage = replace(pre_stage_raw, observed=pre_stage_raw.baseline + 1.0)

        # 1) Weak start (0.05): -0.0002 pre-fold wobble with wf_delta=0.0159 >= eff_mean_margin (0.015)
        #    and uq_delta=+0.032 (< 2*eff_margin=0.040) PASSES!
        s_uq = _eval_with_score(uq_stage, 0.05, name="s_uq")
        s_pre = _eval_with_score(pre_stage, 0.05, name="s_pre")
        c_uq_micro = _eval_with_score(uq_stage, 0.05 + 0.032, name="c_uq")
        c_pre_micro = _eval_with_score(pre_stage, 0.05 - 0.0002, name="c_pre")
        wf_ok = walk_forward_selection(
            c_uq_micro, s_uq, candidate_pre=c_pre_micro, start_pre=s_pre, pre_available=True
        )
        self.assertTrue(wf_ok["passed"], wf_ok)
        self.assertTrue(wf_ok.get("pre_noise_tolerated"))

        # 2) Weak start (0.05): -0.007 pre-fold dip WITHOUT 2*eff_margin STILL FAILS (< -0.005 floor)
        c_pre_dip = _eval_with_score(pre_stage, 0.05 - 0.007, name="c_pre_dip")
        wf_weak_fail = walk_forward_selection(
            _eval_with_score(uq_stage, 0.05 + 0.032, name="c_uq_32"),
            s_uq, candidate_pre=c_pre_dip, start_pre=s_pre, pre_available=True,
        )
        self.assertFalse(wf_weak_fail["passed"])
        self.assertEqual(wf_weak_fail["reason"], "pre_fold_regression")

        # 3) Strong start (0.16 >= 0.15): -0.007 pre-fold wobble (>= -0.008) with wf >= eff_mean_margin
        #    and uq_delta < 2 * eff_margin PASSES via strong-start micro noise floor!
        strong_m = effective_replace_margin(0.16, 1)
        ss_uq = _eval_with_score(uq_stage, 0.16, name="ss_uq")
        ss_pre = _eval_with_score(pre_stage, 0.16, name="ss_pre")
        wf_strong_ok = walk_forward_selection(
            _eval_with_score(uq_stage, 0.16 + 0.0292, name="cs_uq"),
            ss_uq,
            candidate_pre=_eval_with_score(pre_stage, 0.16 - 0.007, name="cs_pre"),
            start_pre=ss_pre,
            pre_available=True,
            margin=strong_m,
        )
        self.assertLess(0.0292, 2.0 * strong_m)
        self.assertTrue(wf_strong_ok["passed"], wf_strong_ok)
        self.assertTrue(wf_strong_ok.get("pre_noise_tolerated"))

        # 4) Deep pre-fold regression (-0.025) STILL FAILS even on strong start
        wf_deep = walk_forward_selection(
            _eval_with_score(uq_stage, 0.16 + 0.055, name="cs_uq_big"),
            ss_uq,
            candidate_pre=_eval_with_score(pre_stage, 0.16 - 0.025, name="cs_pre_bad"),
            start_pre=ss_pre,
            pre_available=True,
            margin=strong_m,
        )
        self.assertFalse(wf_deep["passed"])
        self.assertEqual(wf_deep["reason"], "pre_fold_regression")

    def test_strong_start_ladder_free_evals_and_step_penalty(self) -> None:
        self.assertEqual(LADDER_STRONG_START_SCORE, 0.15)
        self.assertEqual(LADDER_STRONG_FREE_EVALS, 5)
        self.assertEqual(LADDER_STRONG_STEP_PENALTY, 0.001)
        base_strong = effective_replace_margin(0.30, 1)
        self.assertAlmostEqual(effective_replace_margin(0.30, 5), base_strong, places=6)
        self.assertAlmostEqual(effective_replace_margin(0.30, 6), base_strong + 0.001, places=6)
        self.assertAlmostEqual(effective_replace_margin(0.30, 7), base_strong + 0.002, places=6)
        # Weak start (< 0.15) keeps stricter free=3, step=0.0025
        base_weak = effective_replace_margin(0.10, 1)
        self.assertAlmostEqual(effective_replace_margin(0.10, 3), base_weak, places=6)
        self.assertAlmostEqual(effective_replace_margin(0.10, 4), base_weak + 0.0025, places=6)


class P04RelayBalanceSplitAndCrashedAnchorTests(unittest.TestCase):
    def test_balance_scores_interleaves_stage1_and_stage2_difficulty(self) -> None:
        # 8 tasks across 2 datasets with large score spread:
        # g0..g3 have Gen-0 scores [0.05, 0.15, 0.35, 0.45]; m0..m3 have [0.10, 0.20, 0.40, 0.50]
        tasks = [
            SimpleNamespace(id="g0", dataset="g"), SimpleNamespace(id="g1", dataset="g"),
            SimpleNamespace(id="g2", dataset="g"), SimpleNamespace(id="g3", dataset="g"),
            SimpleNamespace(id="m0", dataset="m"), SimpleNamespace(id="m1", dataset="m"),
            SimpleNamespace(id="m2", dataset="m"), SimpleNamespace(id="m3", dataset="m"),
        ]
        gen0_scores = {
            "g0": 0.05, "g1": 0.15, "g2": 0.35, "g3": 0.45,
            "m0": 0.10, "m1": 0.20, "m2": 0.40, "m3": 0.50,
        }
        s1 = select_stage_tasks(tasks, stage=1, total_stages=2, batch_size=4, generation=1, balance_scores=gen0_scores)
        s2 = select_stage_tasks(tasks, stage=2, total_stages=2, batch_size=4, generation=1, balance_scores=gen0_scores)
        # Disjoint and covers all 8 tasks, stratified 2g + 2m per stage
        self.assertEqual(len({t.id for t in s1} | {t.id for t in s2}), 8)
        self.assertEqual(len({t.id for t in s1} & {t.id for t in s2}), 0)
        self.assertEqual(sum(1 for t in s1 if t.dataset == "g"), 2)
        self.assertEqual(sum(1 for t in s2 if t.dataset == "g"), 2)
        # Serpentine balancing makes Stage 1 and Stage 2 mean Gen-0 scores identical (0.275 vs 0.275)!
        mean_s1 = sum(gen0_scores[t.id] for t in s1) / 4.0
        mean_s2 = sum(gen0_scores[t.id] for t in s2) / 4.0
        self.assertAlmostEqual(mean_s1, mean_s2, places=4)

    def test_relaxed_50pct_split_and_single_crashed_anchor_offset_cap(self) -> None:
        # Relaxed moderate 50%-split passes when mean>=0.008, hl>=0.005, min>=-0.025
        self.assertTrue(_relay_beats_incumbent(
            paired=4, better=2, mean_delta=0.009, hl_delta=0.006, robust_delta=-0.0135, total_tasks=4, min_delta=-0.020
        ))
        # Moderate split with loss deeper than -0.025 still blocked
        self.assertFalse(_relay_beats_incumbent(
            paired=4, better=2, mean_delta=0.009, hl_delta=0.006, robust_delta=-0.018, total_tasks=4, min_delta=-0.030
        ))

        # Single crashed leader on Stage 2 (Stage 1 leader +0.05 crashes to -0.08, 0/4 on Stage 2)
        # MUST cap stage_offset at -0.025 instead of -0.13 and NOT auto-kill clean untested Stage-1 3/4 winner!
        stages_crashed = [
            {
                "stage": 1, "tasks": ["t0", "t1", "t2", "t3"],
                "candidates": [
                    {"name": "r1a", "label": "g2r1a", "digest": "d_lead", "behavior": "b_lead"},
                    {"name": "r1b", "label": "g2r1b", "digest": "d_clean", "behavior": "b_clean"},
                ],
                "ranking": [
                    {
                        "name": "r1a", "label": "g2r1a", "digest": "d_lead", "beats_incumbent": True,
                        "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.050,
                        "task_deltas": [
                            {"task": f"t{i}", "incumbent": 0.2, "candidate": 0.25, "delta": 0.050}
                            for i in range(4)
                        ],
                    },
                    {
                        "name": "r1b", "label": "g2r1b", "digest": "d_clean", "beats_incumbent": True,
                        "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.028,
                        "task_deltas": [
                            {"task": "t0", "incumbent": 0.2, "candidate": 0.24, "delta": 0.040},
                            {"task": "t1", "incumbent": 0.2, "candidate": 0.24, "delta": 0.040},
                            {"task": "t2", "incumbent": 0.2, "candidate": 0.236, "delta": 0.036},
                            {"task": "t3", "incumbent": 0.2, "candidate": 0.196, "delta": -0.004},
                        ],
                    },
                ],
            },
            {
                "stage": 2, "tasks": ["t4", "t5", "t6", "t7"],
                "candidates": [
                    {
                        "name": "r2_lead", "label": "g2r1a", "digest": "d_lead",
                        "behavior": "b_lead", "carried_leader": True,
                    },
                    {
                        "name": "r2a", "label": "g2r2a", "digest": "d_r2a",
                        "behavior": "b_r2a", "base": {"digest": "d_lead"},
                    },
                ],
                "ranking": [
                    {
                        "name": "r2_lead", "label": "g2r1a", "digest": "d_lead", "beats_incumbent": False,
                        "paired": 4, "better": 0, "total_tasks": 4, "mean_delta": -0.080,
                        "task_deltas": [
                            {"task": f"t{i}", "incumbent": 0.2, "candidate": 0.12, "delta": -0.080}
                            for i in range(4, 8)
                        ],
                    },
                    {
                        "name": "r2a", "label": "g2r2a", "digest": "d_r2a", "beats_incumbent": False,
                        "paired": 4, "better": 1, "total_tasks": 4, "mean_delta": -0.040,
                        "task_deltas": [
                            {"task": "t4", "incumbent": 0.2, "candidate": 0.21, "delta": 0.010},
                            {"task": "t5", "incumbent": 0.2, "candidate": 0.14, "delta": -0.060},
                            {"task": "t6", "incumbent": 0.2, "candidate": 0.14, "delta": -0.060},
                            {"task": "t7", "incumbent": 0.2, "candidate": 0.15, "delta": -0.050},
                        ],
                    },
                ],
            },
        ]
        chosen = select_finalists(stages_crashed, limit=1)
        self.assertEqual([c["digest"] for c in chosen], ["d_clean"])
        # Calibrated delta used capped offset (-0.025), NOT uncapped -0.1625
        self.assertGreater(chosen[0]["relay_origin"]["calibrated_delta"], 0.0)
        self.assertEqual(RELAY_SINGLE_ANCHOR_NEG_OFFSET_CAP, -0.025)


class P15InnerLoopDiscoveryAndFeatureDiagnosticsTests(unittest.TestCase):
    def test_triage_surfaces_top_verified_inner_loop_discoveries_and_code_pointers(self) -> None:
        view = {
            "incumbent": "d_seed",
            "rounds": [
                {
                    "generation": 1, "incumbent": "d_seed", "finished": True,
                    "episodes": [
                        {"episode": "ep:1", "task": "t0", "role": "candidate", "candidate": "a",
                         "harness": "d_g1a", "status": "finished", "score": 0.24, "score_status": "ok",
                         "score_rejudged": False},
                        {"episode": "ep:2", "task": "t1", "role": "incumbent", "candidate": None,
                         "harness": "d_seed", "status": "finished", "score": 0.15, "score_status": "ok",
                         "score_rejudged": False},
                    ],
                }
            ],
        }
        records = {
            "ep:1": {
                "episode": "ep:1", "task_id": "t0",
                "scored": {"score": 0.24, "start": False, "n": 1, "digest": "sub1", "seconds": 12.0},
                "start": {"local": {"score": 0.15}},
                "submissions": [{
                    "n": 1,
                    "note": "Pooled LightGBM with Huber loss and cumulative 1..h control sums",
                }],
                "evaluations": [],
            },
            "ep:2": {
                "episode": "ep:2", "task_id": "t1",
                "scored": {"score": 0.15, "start": True, "n": 0, "digest": "start1", "seconds": 8.0},
                "start": {"local": {"score": 0.15}},
                "submissions": [],
                "evaluations": [{
                    "n": 1, "score": 0.21, "note": "Sparse ffill setpoint + future_pairings NWP delta",
                    "selection": {
                        "passed": False, "reason": "pre_fold_regression", "delta": 0.06,
                        "windows": [{"delta": 0.05}, {"delta": 0.06}, {"delta": 0.07}],
                    },
                }],
            },
        }
        md = triage(
            view, records, {"d_g1a": "g1a", "d_seed": "seed"},
            template_scores={("d_g1a", "t0"): 0.15, ("d_seed", "t1"): 0.15},
            innovation_entries=[{
                "episode": "ep:2", "task_id": "t1", "delta": 0.06,
                "window_count": 3, "window_wins": 3,
                "code_dir": "episodes/ep-2/best_attempt/",
                "note": "Sparse ffill setpoint + future_pairings NWP delta",
            }],
            generation=1,
        )
        self.assertIn("## 0. Top Verified Inner-Loop Discoveries", md)
        self.assertIn("episodes/ep-1/submission/", md)
        self.assertIn("Pooled LightGBM with Huber loss", md)
        self.assertIn("episodes/ep-2/best_attempt/", md)
        self.assertIn("Sparse ffill setpoint", md)
        # Must appear right at the top (before Section 1 failure breakdown)
        self.assertLess(md.index("## 0. Top Verified Inner-Loop Discoveries"), md.index("## 1."))

    def test_template_feature_bug_and_runtime_degeneracy_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpl = Path(tmp) / "template"
            tpl.mkdir()
            (tpl / "predictor.py").write_text(
                "import numpy as np\n"
                "def build(history, future, spec):\n"
                "    for past_col, fut_col in spec.get('future_pairings', {}).items():\n"
                "        pass\n"
                "    runpos = np.arange(len(history))\n"
                "    runpos = np.clip(runpos, 0.0, 1.0)\n"
                "    bad = np.clip(runpos, 5.0, 2.0)\n"
                "    return bad\n",
                encoding="utf-8",
            )
            static_warns = _template_feature_bug_warnings(tpl)
            self.assertTrue(any("future_pairings" in w for w in static_warns), static_warns)
            self.assertTrue(any("轨迹位置特征" in w for w in static_warns), static_warns)
            self.assertTrue(any("退化裁剪" in w for w in static_warns), static_warns)

            # Direct future[col] - history[col] without consulting future_pairings
            tpl2 = Path(tmp) / "tpl2"
            tpl2.mkdir()
            (tpl2 / "predictor.py").write_text(
                "def feat(history, future):\n"
                "    return future['x'] - history['x']\n",
                encoding="utf-8",
            )
            w2 = _template_feature_bug_warnings(tpl2)
            self.assertTrue(any("future_pairings" in w for w in w2), w2)

        # Runtime degeneracy warnings: stderr All-NaN + per-task silent zero-skill fallback
        reports = {
            "t0": {
                "status": "ok", "stderr": "RuntimeWarning: All-NaN slice encountered",
                "cells": [{"cell": "y@1", "skill": 0.14}],
            },
            "t1": {
                "status": "ok", "stderr": "",
                "cells": [{"cell": "y@1", "skill": 0.0}, {"cell": "y@6", "skill": 0.0}],
            },
        }
        rt_warns = _report_feature_degeneracy_warnings(reports)
        self.assertTrue(any("All-NaN" in w for w in rt_warns), rt_warns)
        self.assertTrue(any("分任务静默回退基线" in w for w in rt_warns), rt_warns)


class P16CausalLagAcfAtlasTests(unittest.TestCase):
    def test_causal_lag_h_acf_eliminates_overlapping_ma_artifact_and_detects_true_drift(self) -> None:
        rng = np.random.default_rng(42)
        n = 600
        h = 6
        eps = rng.normal(0.0, 1.0, size=n + h)
        # Optimal h-step random-walk forecast error is MA(h-1): sum_{k=1..h} eps[t+k]
        rw_err = np.array([float(np.sum(eps[t + 1 : t + 1 + h])) for t in range(n)], dtype=float)
        times = np.arange(n, dtype=np.int64)

        # Overlapping lag-1 ACF is ~ (h-1)/h = 0.833 (spurious!)
        lag1 = _lag1_acf(rw_err, times)
        self.assertIsNotNone(lag1)
        self.assertGreater(lag1 or 0.0, 0.70)

        # Causal lag-h ACF corr(e_{t|t-h}, e_{t+h|t}) is ~ 0.0 (below 0.25 threshold!)
        causal_rw = _causal_lag_acf(rw_err, times, lag=h)
        self.assertIsNotNone(causal_rw)
        self.assertLess(abs(causal_rw or 0.0), CAUSAL_ACF_DRIFT_THRESHOLD)

        # True causal lag-h drift: e_{t+h} = 0.65 * e_t + eta -> causal ACF(h) > 0.40 > 0.25!
        drift = np.zeros(n, dtype=float)
        eta = rng.normal(0.0, 0.5, size=n)
        for t in range(n):
            drift[t] = (0.65 * drift[t - h] if t >= h else 0.0) + eta[t]
        causal_drift = _causal_lag_acf(drift, times, lag=h)
        self.assertIsNotNone(causal_drift)
        self.assertGreater(causal_drift or 0.0, 0.40)

        # End-to-end build_data_atlas: suppresses persistent-drift bullet on MA(h-1) random-walk error,
        # emits persistent-drift bullet when true causal lag-h drift (> 0.25) exists!
        bench = synthetic_bench(frame=synthetic_frame(days=45))
        uq_stage = bench.stage("calibration_uq")
        # Build synthetic Evaluation where residuals on each cell are pure MA(h-1) random-walk vs true lag-h drift
        err_rw = np.zeros_like(uq_stage.observed, dtype=float)
        err_dr = np.zeros_like(uq_stage.observed, dtype=float)
        n_orig = uq_stage.observed.shape[1]
        for ci, cell in enumerate(uq_stage.cells):
            h_c = int(cell.horizon)
            eps_c = rng.normal(0.0, 1.0, size=n_orig + h_c)
            rw_c = np.array([float(np.sum(eps_c[k + 1 : k + 1 + h_c])) for k in range(n_orig)], dtype=float)
            dr_c = np.zeros(n_orig, dtype=float)
            eta_c = rng.normal(0.0, 0.4, size=n_orig)
            for k in range(n_orig):
                dr_c[k] = (0.75 * dr_c[k - h_c] if k >= h_c else 0.0) + eta_c[k]
            err_rw[ci, :] = rw_c
            err_dr[ci, :] = dr_c
        ev_rw = Evaluation(
            SimpleNamespace(digest="rw"), uq_stage, uq_stage.observed - err_rw, np.zeros(len(uq_stage.cells), dtype=int)
        )
        ev_dr = Evaluation(
            SimpleNamespace(digest="dr"), uq_stage, uq_stage.observed - err_dr, np.zeros(len(uq_stage.cells), dtype=int)
        )
        res_rw = build_data_atlas([bench.task], {bench.task.id: bench}, local_evals={bench.task.id: ev_rw})
        res_dr = build_data_atlas([bench.task], {bench.task.id: bench}, local_evals={bench.task.id: ev_dr})
        self.assertFalse(any("持续" in b or "漂移" in b for b in res_rw.discovery_bullets), res_rw.discovery_bullets)
        self.assertTrue(any("漂移" in b or "ACF" in b for b in res_dr.discovery_bullets), res_dr.discovery_bullets)


class P17MisleadingSignalsFixesTests(unittest.TestCase):
    def test_triage_runtime_warning_only_for_scored_start_and_suppresses_early_skill_pruning(self) -> None:
        # 1) 236s non-start inner-loop runtime MUST NOT emit template slowness warning;
        #    generation <= 1 or incomplete telemetry MUST NOT emit skill-pruning advice.
        view1 = {
            "incumbent": "d_seed",
            "rounds": [{
                "generation": 1, "incumbent": "d_seed", "finished": True,
                "episodes": [
                    {"episode": "ep:0", "task": "t0", "role": "incumbent", "harness": "d_seed",
                     "status": "finished", "score": 0.15, "score_status": "ok", "score_rejudged": False},
                ],
            }],
        }
        rec_non_start = {
            "ep:0": {
                "episode": "ep:0", "task_id": "t0",
                "scored": {"score": 0.15, "start": False, "seconds": 236.0},
                "start": {"local": {"score": 0.0}},
                "tool_calls": [], "evaluations": [], "submissions": [],
            }
        }
        fake_harness = SimpleNamespace(
            root=Path("/nonexistent"),
            skills=("a.md", "b.md"),
            files=lambda: {"skills/a.md": "# a", "skills/b.md": "# b"},
        )
        md_g1 = triage(view1, rec_non_start, {"d_seed": "seed"}, harnesses={"d_seed": fake_harness}, generation=1)
        self.assertNotIn("236", md_g1)
        self.assertNotIn("建议合并或剪枝", md_g1)
        self.assertFalse(_episode_has_skill_telemetry(rec_non_start["ep:0"]))

        # 2) scored_start=True with slow 185s (>= 150s threshold) template DOES emit template runtime warning;
        #    generation >= 2 WITH skill telemetry DOES emit skill-pruning advice for unread skills.
        with tempfile.TemporaryDirectory() as tmp:
            h_root = Path(tmp) / "h"
            (h_root / "skills" / "alpha").mkdir(parents=True)
            (h_root / "skills" / "unused").mkdir(parents=True)
            (h_root / "skills" / "alpha" / "SKILL.md").write_text("# alpha\n", encoding="utf-8")
            (h_root / "skills" / "unused" / "SKILL.md").write_text("# unused\n", encoding="utf-8")
            real_h = SimpleNamespace(root=h_root)
            view2 = {
                "incumbent": "d_inc",
                "rounds": [{
                    "generation": 2, "incumbent": "d_inc", "finished": True,
                    "episodes": [
                        {"episode": "ep:1", "task": "t0", "role": "incumbent", "harness": "d_inc",
                         "status": "finished", "score": 0.15, "score_status": "ok", "score_rejudged": False},
                    ],
                }],
            }
            rec_start = {
                "ep:1": {
                    "episode": "ep:1", "task_id": "t0",
                    "scored": {"score": 0.15, "start": True, "seconds": 185.0},
                    "start": {"local": {"score": 0.15}},
                    "tool_calls": [{"name": "read_file", "args": {"path": "skills/alpha/SKILL.md"}}],
                    "evaluations": [], "submissions": [],
                }
            }
            md_g2 = triage(
                view2, rec_start, {"d_inc": "inc"},
                harnesses={"d_inc": real_h},
                transcripts_by_ep={"ep:1": "read skills/alpha/SKILL.md"},
                generation=2,
            )
            self.assertIn("185", md_g2)
            self.assertIn("在任模板评测耗时告警", md_g2)
            self.assertIn("建议合并或剪枝", md_g2)
            self.assertTrue(_episode_has_skill_telemetry(rec_start["ep:1"], "read skills/alpha/SKILL.md"))

    def test_beam_brief_skips_naive_incumbent_transplant_on_both_b1_and_b2(self) -> None:
        frontier = [
            {
                "digest": "d_b1", "label": "g1a", "score": 0.18, "delta": 0.03,
                "horizon_deltas": {"1": 0.04, "6": -0.02},
            },
            {
                "digest": "d_b2", "label": "g1b", "score": 0.17, "delta": 0.02,
                "horizon_deltas": {"1": -0.02, "6": 0.05},
            },
        ]
        for b_idx in (0, 1):
            md_naive = render_beam_brief(
                generation=2, branch_index=b_idx, total_branches=2,
                parent=frontier[b_idx], frontier=frontier, branch_quota=2, beam_width=2,
                incumbent_digest="d_seed", incumbent_local_score=0.0,
            )
            self.assertNotIn("从在任主干 `incumbent/template/` 移植", md_naive)
            self.assertIn("切勿从 `incumbent/template/` 移植", md_naive)
            self.assertIn("best_attempt/", md_naive)
        # Non-naive incumbent (> 0.05) keeps normal transplant guidance
        md_real = render_beam_brief(
            generation=2, branch_index=0, total_branches=2,
            parent=frontier[0], frontier=frontier, branch_quota=2, beam_width=2,
            incumbent_digest="d_inc", incumbent_local_score=0.22,
        )
        self.assertIn("incumbent/template/", md_real)
        self.assertNotIn("切勿从 `incumbent/template/` 移植", md_real)
        self.assertEqual(COLD_START_NAIVE_LOCAL_SCORE, 0.05)

    def test_cold_start_asymmetric_base_overlap_uses_incremental_edits_and_err_corr(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        inc = seed_harness()
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "work" / "candidates").mkdir(parents=True)
            (ws / "work" / "proposals").mkdir(parents=True)
            arch_dir = ws / "archive" / "g1a"
            copy_tree(inc.root, arch_dir)
            base_skel = (inc.root / "template" / "predictor.py").read_text(encoding="utf-8") + "\n" + "\n".join(
                f"SHARED_SKEL_{i} = {i}" for i in range(45)
            )
            (arch_dir / "template" / "predictor.py").write_text(base_skel + "\n", encoding="utf-8")
            copy_tree(inc.root, ws / "work" / "candidates" / "a")
            copy_tree(arch_dir, ws / "work" / "candidates" / "b")
            # Candidate a (base=None) and Candidate b (base=g1a) share the 45-line skeleton vs seed,
            # but b's incremental edit over g1a is a completely different module!
            (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                base_skel + "\nALPHA_PATH = 'ridge_only'\n", encoding="utf-8"
            )
            (ws / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                base_skel + "\nBETA_PATH = 'huber_tree'\nBETA_EXTRA = 42\n", encoding="utf-8"
            )
            tools = EvolverTools(
                root=ws, incumbent=inc, names=("a", "b"), tag="ov", smoke=bench,
                runtime=SimpleNamespace(), limits=SimpleNamespace(), forbidden=(),
                deadline=clock.now() + 3600.0, usage=lambda: {}, event=lambda *_: None,
                generation=2,
                archived={"g1a": SimpleNamespace(digest="d_g1a", root=arch_dir)},
            )
            tools.bases["b"] = "g1a"
            # Incremental comparison between base=None (a) and base=g1a (b) must be low overlap (< 0.65)!
            edits = {
                n: tools._edit_sets(n, ws / "work" / "candidates" / n)
                for n in ("a", "b")
            }
            ov, _ = tools._overlap_score("a", "b", edits)
            self.assertLess(ov, 0.65, f"Expected low incremental overlap for base=None vs base=g1a, got {ov}")

            # True clone (a copies g1a + b's exact incremental edit) MUST STILL BE BLOCKED (>= 0.65)!
            (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                base_skel + "\nBETA_PATH = 'huber_tree'\nBETA_EXTRA = 42\n", encoding="utf-8"
            )
            edits_clone = {
                n: tools._edit_sets(n, ws / "work" / "candidates" / n)
                for n in ("a", "b")
            }
            ov_clone, _ = tools._overlap_score("a", "b", edits_clone)
            self.assertGreaterEqual(ov_clone, 0.90, f"Expected true clone to remain blocked, got {ov_clone}")

    def test_playbook_tradeoff_specialist_attributes_only_diff_mechanisms(self) -> None:
        # Parent (g1a) introduced online_ema_bias; child (g2a) inherited online_ema_bias and added
        # tail_bias_calibration, then got TRADE_OFF_SPECIALIST. Playbook MUST attribute REFINE_CONDITION
        # ONLY to tail_bias_calibration (diff), NOT to inherited online_ema_bias!
        view = {
            "seed": {"digest": "d_seed"},
            "rounds": [
                {
                    "generation": 1, "finished": True, "incumbent": "d_seed",
                    "candidates": [
                        {
                            "name": "a", "digest": "d_g1a", "status": "not_adopted",
                            "summary": "Online EMA bias tracking",
                            "changes": [{"path": "template/predictor.py", "patch": "@@ -1 +1 @@\n+ema_bias = 0.0\n"}],
                            "decision": {
                                "adopted": False, "delta": 0.025, "basis": "tasks_signed_rank",
                                "reason": "interval_crosses_zero",
                                "tasks": [
                                    {"task": "t0", "delta": 0.03}, {"task": "t1", "delta": 0.02},
                                ],
                            },
                        }
                    ],
                },
                {
                    "generation": 2, "finished": True, "incumbent": "d_seed",
                    "candidates": [
                        {
                            "name": "a", "digest": "d_g2a", "status": "not_adopted",
                            "base": {"digest": "d_g1a", "label": "g1a"},
                            "summary": "Keep online EMA bias, add tail_bias calibration",
                            "changes": [{
                                "path": "template/predictor.py",
                                "patch": "@@ -1 +1 @@\n+ema_bias = 0.0\n+tail_bias = 0.1\n",
                            }],
                            "decision": {
                                "adopted": False, "delta": 0.004, "basis": "tasks_signed_rank",
                                "reason": "task_veto",
                                "tasks": [
                                    {"task": "t0", "delta": 0.05},
                                    {"task": "t1", "delta": -0.042},
                                ],
                            },
                        }
                    ],
                },
            ],
        }
        delta_ev = curate_round_deltas(view, 2, task_groups={"t0": "g", "t1": "m"})
        self.assertIsNotNone(delta_ev)
        refine_ops = [op for op in (delta_ev or {}).get("ops", []) if op.get("op") == "REFINE_CONDITION"]
        self.assertTrue(refine_ops, f"Expected REFINE_CONDITION op in {delta_ev}")
        refined_mechs = {m for op in refine_ops for m in op.get("mechanism_tags", ())}
        self.assertIn("tail_bias_calibration", refined_mechs)
        self.assertNotIn("online_ema_bias", refined_mechs)
        # Also verify build_experience_playbook deterministic fallback respects diff attribution
        pb = build_experience_playbook(view, task_groups={"t0": "g", "t1": "m"})
        cond_mechs = {
            m for e in pb.get("entries", []) if e.get("category") == "conditional_mechanism"
            for m in e.get("mechanism_tags", ())
        }
        self.assertNotIn("online_ema_bias", cond_mechs)


class P28TorchSequenceResidualPartitionSkipTests(unittest.TestCase):
    def test_numpy_residual_baseline_structural_zero_and_partition_routing(self) -> None:
        wm = _load_worker_main()
        # 1) Seasonal baseline selection vs persistence
        t = np.arange(120, dtype=np.float64)
        seas_sig = np.sin(2.0 * np.pi * t / 24.0)[:, None]
        use_s = wm._select_use_seasonal_mask([seas_sig], 1, [1, 6, 24], 24)
        # At h=6 (lag=18), seasonal matches sin exactly while persistence has huge phase error
        self.assertTrue(bool(use_s[1, 0]))
        # At h=24 (lag=0), lag<=0 -> persistence (equal to y(t))
        self.assertFalse(bool(use_s[2, 0]))
        base = wm._compute_origin_baseline(seas_sig, 50, [1, 6, 24], 24, use_s)
        self.assertAlmostEqual(float(base[1, 0]), float(seas_sig[50 - 18, 0]), places=6)

        # 2) Structural-zero clamp detects intermediate step-t+3 positive pulse on h=6!
        zero_y = np.zeros((10, 1), dtype=np.float64)
        fut_steps = np.zeros((24, 1), dtype=np.float64)
        fut_steps[2, 0] = 0.5  # pulse at step t+3 (index 2)
        mask_pulse = wm._structural_zero_clamp_mask(
            zero_y, fut_steps, 3, 1, horizons=[1, 6, 24], future_columns=["action_dose"]
        )
        # h=1 (steps 1..1): no pulse -> clamped True; h=6 (steps 1..6) & h=24 -> pulse at step 3 -> False!
        self.assertTrue(bool(mask_pulse[0, 0]))
        self.assertFalse(bool(mask_pulse[1, 0]))
        self.assertFalse(bool(mask_pulse[2, 0]))

        # 3) Partition routing matches (step, horizons) without cross-pooling
        parts = [
            {"step": "1h", "trained_horizons": [1, 6, 24]},
            {"step": "1d", "trained_horizons": [1, 2, 3]},
        ]
        self.assertEqual(wm._select_partition_entry(parts, {"step": "1h", "horizons": [1, 6, 24]})["step"], "1h")
        self.assertEqual(wm._select_partition_entry(parts, {"step": "1d", "horizons": [1, 2, 3]})["step"], "1d")

    @unittest.skipUnless(_HAS_TORCH and _HAS_SAFETENSORS, "torch and safetensors required for live neural tests")
    def test_live_torch_residual_structural_zero_future_skip_and_legacy_load(self) -> None:
        import torch  # type: ignore[import-not-found]

        wm = _load_worker_main()
        rng = np.random.default_rng(7)
        n = 160
        ctrl = np.zeros((n, 1), dtype=np.float64)
        ctrl[40:100, 0] = rng.uniform(0.5, 2.0, size=60)
        y = np.zeros((n, 1), dtype=np.float64)
        for i in range(1, n):
            # Zero state stays 0 when control=0, responds linearly to control when positive
            y[i, 0] = 0.8 * y[i - 1, 0] + 1.5 * ctrl[i, 0] if (y[i - 1, 0] > 0 or ctrl[i, 0] > 0) else 0.0
        hist = np.hstack([y, ctrl])
        spec = {
            "targets": ["y0"], "horizons": [1, 2, 3], "season_steps": 1,
            "known_future_columns": ["action_ctrl"],
        }
        entry = wm._fit_sequence_estimator(
            "dlinear_revin",
            hist,
            spec,
            device="cpu",
            config={"lookback": 8, "epochs": 15, "lr": 5e-3, "early_stopping": False},
            seed=7,
            future=ctrl,
            future_columns=["action_ctrl"],
        )
        self.assertTrue(entry["predict_residuals"])
        # Verify fut_linear skip path exists on _FutureConditionedSeqNet
        self.assertTrue(hasattr(entry["net"], "fut_linear"))

        # Structural-zero continuation: constant-zero tail with zero future action -> EXACT 0.0!
        zero_tail = np.zeros((10, 2), dtype=np.float64)
        zero_fut = np.zeros((3, 1), dtype=np.float64)
        pred_zero = wm._predict_sequence_entry(
            entry, zero_tail, future=zero_fut, future_columns=["action_ctrl"]
        )
        self.assertEqual(pred_zero.shape, (1, 3))
        np.testing.assert_allclose(pred_zero, 0.0, atol=1e-12)

        # Positive future intervention un-clamps structural zero and yields finite response
        pulse_fut = np.array([[2.0], [2.0], [2.0]], dtype=np.float64)
        pred_pulse = wm._predict_sequence_entry(
            entry, zero_tail, future=pulse_fut, future_columns=["action_ctrl"]
        )
        self.assertEqual(pred_pulse.shape, (1, 3))
        self.assertTrue(np.all(np.isfinite(pred_pulse)))
        self.assertGreater(float(np.max(np.abs(pred_pulse))), 1e-4)

        # Backward-compatible checkpoint load: drop fut_linear.weight from state_dict and reload cleanly!
        sd = {f"state.{k}": v.detach().cpu().numpy() for k, v in entry["net"].state_dict().items()}
        legacy_sd = {k: v for k, v in sd.items() if "fut_linear" not in k}
        base_net = wm._build_torch_sequence_net(
            "dlinear_revin", entry["lookback"], 1, 1, 3, {"predict_residuals": True}, horizons=[1, 2, 3]
        )
        fresh_net = wm._wrap_torch_future_net(base_net, 1, 1, {"predict_residuals": True})
        loaded_net = wm._load_torch_state_dict(fresh_net, legacy_sd)
        self.assertTrue(torch.allclose(loaded_net.fut_linear.weight, torch.zeros_like(loaded_net.fut_linear.weight)))

    @unittest.skipUnless(_HAS_TORCH and _HAS_SAFETENSORS, "torch and safetensors required for partitioned test")
    def test_live_torch_partitioned_standalone_artifact_save_load_route(self) -> None:
        wm = _load_worker_main()
        rng = np.random.default_rng(11)
        # Partition A: 1h continuous series, horizons [1, 6, 24], season_steps=24, WITH future control
        t_h = np.arange(160, dtype=np.float64)
        fut_h = np.sin(2.0 * np.pi * t_h / 24.0)[:, None]
        y_h = (20.0 + 3.0 * fut_h[:, 0] + rng.normal(0.0, 0.1, size=160))[:, None]
        hist_h = np.hstack([y_h, fut_h])
        # Partition B: 1d discrete series, horizons [1, 2, 3], season_steps=1, NO future control
        t_d = np.arange(80, dtype=np.float64)
        y_d = (1.5 + 0.02 * t_d + rng.normal(0.0, 0.05, size=80))[:, None]
        hist_d = np.hstack([y_d, np.zeros((80, 1), dtype=np.float64)])

        arrays = {"history_0": hist_h, "future_0": fut_h, "history_1": hist_d}
        spec = {
            "targets": ["y0"],
            "horizons": [1, 2, 3, 6, 24],
            "known_future_columns": ["u0"],
            "series_partitions": [
                {"step": "1h", "horizons": [1, 6, 24], "season_steps": 24},
                {"step": "1d", "horizons": [1, 2, 3], "season_steps": 1},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "art"
            saved = wm._save_standalone_artifact(
                "timexer_revin",
                "sequence_forecaster",
                arrays,
                out_dir,
                device="cpu",
                config={"lookback": 12, "epochs": 8, "d_model": 16, "n_heads": 2, "early_stopping": False},
                seed=11,
                spec=spec,
            )
            self.assertTrue(saved["config"]["partitioned"])
            self.assertEqual(len(saved["config"]["partitions"]), 2)
            self.assertEqual(saved["metrics"]["n_partitions"], 2.0)

            manifest = {
                "digest": "art_part_test_001",
                "trainer": "timexer_revin",
                "kind": "sequence_forecaster",
                "weights_filename": saved["weights_filename"],
                "config": saved["config"],
            }
            # Reload from disk SafeTensors and route 1h vs 1d requests to their dedicated heads!
            w_path = out_dir / saved["weights_filename"]
            fc_1h, meta_1h = wm._predict_from_artifact(
                w_path, manifest,
                {"history_tail": hist_h[-24:], "future": fut_h[-24:]},
                device="cpu",
                spec={"step": "1h", "targets": ["y0"], "horizons": [1, 6, 24], "known_future_columns": ["u0"]},
            )
            self.assertEqual(meta_1h["horizons"], [1, 6, 24])
            self.assertEqual(fc_1h["forecasts"].shape, (1, 3))
            self.assertTrue(np.all(np.isfinite(fc_1h["forecasts"])))

            fc_1d, meta_1d = wm._predict_from_artifact(
                w_path, manifest,
                {"history_tail": hist_d[-16:]},
                device="cpu",
                spec={"step": "1d", "targets": ["y0"], "horizons": [1, 2, 3]},
            )
            self.assertEqual(meta_1d["horizons"], [1, 2, 3])
            self.assertEqual(fc_1d["forecasts"].shape, (1, 3))
            self.assertTrue(np.all(np.isfinite(fc_1d["forecasts"])))


class P29ModeBDiscoveryAndUnbiasedSurfacingTests(unittest.TestCase):
    def test_discovery_retriggers_after_1_non_adopting_gen_on_zero_adoptions_or_mode_b_zero_artifacts(self) -> None:
        r1_disc_kept = {
            "generation": 1, "finished": True, "outcome": "kept",
            "evolver": {"method_research": {"discovery": {"status": "complete"}}},
        }
        r1_disc_adopted = {**r1_disc_kept, "outcome": "adopted"}
        r2_kept = {"generation": 2, "finished": True, "outcome": "kept", "evolver": {"method_research": {}}}

        # adoptions == 0 -> re-triggers at Gen 3 (breaks Gen 2 & Gen 3 lockout!)
        self.assertTrue(should_discover_methods("autonomous", 3, {"rounds": [r1_disc_kept, r2_kept]}))
        # Gen 2 still respects immediate cooldown after Gen 1 discovery
        self.assertFalse(should_discover_methods("autonomous", 2, {"rounds": [r1_disc_kept]}))
        # Mode B with 0 artifacts & 0 acquisitions re-triggers at Gen 3 even if Gen 1 adopted a non-model harness
        mode_b_empty_view = {
            "config": {"model_tools_enabled": True},
            "model_artifacts": [],
            "acquired_resources": [],
            "rounds": [r1_disc_adopted, r2_kept],
        }
        self.assertTrue(should_discover_methods("autonomous", 3, mode_b_empty_view))
        # Mode B WITH a valid artifact + 1 adoption respects normal 2-round cooldown at Gen 3
        mode_b_populated_view = {
            **mode_b_empty_view,
            "model_artifacts": [{"digest": "art1", "status": "ready"}],
        }
        self.assertFalse(should_discover_methods("autonomous", 3, mode_b_populated_view))

    def test_mode_b_brief_surfaces_untested_trainers_and_neutral_acquire_reminder_with_zero_brand_bias(self) -> None:
        self.assertEqual(EvolveConfig(suite="s").model_max_trains_per_gen, 4)
        self.assertEqual(ModelToolsConfig().model_max_trains_per_gen, 4)

        cfg = ModelToolsConfig(
            model_tools_enabled=True,
            model_acquire_enabled=True,
            model_pretrained_enabled=False,
            model_training_enabled=True,
            model_max_trains_per_gen=4,
        )
        mctx = ModelToolsContext.from_config(cfg)
        assert mctx is not None
        caps = {
            "hardware": {"effective_device": "cuda", "gpu_name": "NVIDIA L4", "gpu_vram_gb": 24.0},
            "trainers": {
                mid: {"status": "ready", "device": "cuda"}
                for mid in ("dlinear_revin", "timexer_revin", "patchtst_revin", "tabm", "catboost", "nsm_ude_pulse")
            },
            "pretrained_models": {},
        }
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        tasks_list = [bench.task]
        from ecogym.episodes.judge import Limits

        with patch("ecogym.episodes.models.probe_capabilities", return_value=caps):
            text = brief(
                generation=2,
                suite=SimpleNamespace(
                    id="ecology.control.cross_domain@1",
                    title="Cross-Domain",
                    train=[bench.task.id],
                    gates=SuiteGates(min_delta=0.005, confidence=0.95, test="signed_rank"),
                ),
                tasks=tasks_list,
                benches={bench.task.id: bench},
                names=("a", "b"),
                repeats=2,
                episode_minutes=45.0,
                episode_tokens=5_000_000,
                model=None,
                incumbent=seed_harness(),
                limits=Limits(),
                forbidden=(),
                minutes=60.0,
                tokens=6_000_000,
                deadline=clock.now() + 3600.0,
                model_context=mctx,
                model_artifact_count=0,
                acquired_resource_count=0,
                tested_trainers=("dlinear_revin",),
            )
        # Must surface untested ready generic trainers (excluding already-tested dlinear_revin)
        self.assertIn("尚未测试的就绪通用 GPU/树训练器", text)
        self.assertIn("timexer_revin", text)
        self.assertIn("patchtst_revin", text)
        self.assertIn("tabm", text)
        self.assertIn("nsm_ude_pulse", text)
        # Must surface neutral host acquire reminder when 0 acquisitions occurred
        self.assertIn("宿主动态获取工具提醒", text)
        self.assertIn("install_model_package", text)
        self.assertIn("download_model_weights", text)
        # Must NEVER contain hardcoded preset pretrained foundation model brand tokens or repo IDs!
        lower = text.lower()
        for forbidden in (
            "chronos", "timesfm", "tabpfn", "tabicl", "tirex", "moirai", "lag-llama", "amazon/", "google/",
        ):
            self.assertNotIn(forbidden, lower, f"Mode B autonomous brief leaked forbidden brand token {forbidden!r}")

    def test_colab_v16_notebooks_preserve_concurrency_and_mode_b_zero_pre_download(self) -> None:
        nb_a = json.loads(
            (_REPO_ROOT / "colab" / "EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb").read_text(encoding="utf-8")
        )
        nb_b = json.loads(
            (_REPO_ROOT / "colab" / "EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb").read_text(encoding="utf-8")
        )
        src_a = "\n".join("".join(c.get("source", [])) for c in nb_a.get("cells", []))
        src_b = "\n".join("".join(c.get("source", [])) for c in nb_b.get("cells", []))
        self.assertIn('"concurrency": 32', src_a)
        self.assertIn('"concurrency": 16', src_b)
        self.assertIn('"model_max_trains_per_gen": 4', src_b)
        self.assertIn('"model_pretrained_enabled": False', src_b)
        self.assertIn('"enabled_models": []', src_b)
        self.assertEqual(ModelToolsConfig.from_obj({"enabled": True}).model_max_trains_per_gen, 4)


class ReviewHardeningEdgeCaseTests(unittest.TestCase):
    def test_probe_gate_explicit_min_required_rate_handles_large_tol_without_rounding_jump(self) -> None:
        from ecogym.evaluation.suite import evaluate_probe_gate

        gates = SuiteGates(
            min_delta=0.005, confidence=0.95, test="signed_rank",
            require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.06,
        )
        verdict = evaluate_probe_gate(
            {"t0": {"probe_status": "ok", "probe_pass_rate": 0.66}},
            gates,
            min_required_rate=0.65,
        )
        self.assertTrue(verdict.passed)
        self.assertEqual(verdict.required_pass_rate, 0.65)
        blocked = evaluate_probe_gate(
            {"t0": {"probe_status": "ok", "probe_pass_rate": 0.62}},
            gates,
            min_required_rate=0.65,
        )
        self.assertFalse(blocked.passed)
        self.assertEqual(blocked.required_pass_rate, 0.65)

    def test_relay_balance_handles_singleton_datasets_on_multi_domain_suites(self) -> None:
        import ecogym.domains as domains
        from ecogym.task.spec import task_spec
        from ecogym.task.suite import suite_spec

        domains.load_domains()
        sample_scores = [0.45, 0.22, 0.55, 0.28, 0.18, 0.05, 0.30, 0.10, 0.40, 0.12]
        for sid in ("ecology.world_model.4domain@1", "ecology.world_model.5domain@1"):
            sp = suite_spec(sid)
            tasks = [task_spec(t) for t in sp.train]
            bal = {t.id: sample_scores[i] for i, t in enumerate(tasks)}
            s1 = select_stage_tasks(tasks, generation=1, stage=1, total_stages=2, balance_scores=bal)
            s2 = select_stage_tasks(tasks, generation=1, stage=2, total_stages=2, balance_scores=bal)
            m1 = float(np.mean([bal[t.id] for t in s1]))
            m2 = float(np.mean([bal[t.id] for t in s2]))
            self.assertLess(abs(m1 - m2), 0.03, f"Expected balanced halves on {sid}, got {m1:.4f} vs {m2:.4f}")
            self.assertEqual(len({t.id for t in s1} | {t.id for t in s2}), len(tasks))

    def test_template_feature_bug_warnings_allows_normalized_runpos_clip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / "predictor.py").write_text(
                "import numpy as np\n"
                "def feat(runpos_norm, well_pos_frac):\n"
                "    return np.clip(runpos_norm, 0.0, 1.0), min(well_pos_frac, 1.0)\n",
                encoding="utf-8",
            )
            self.assertEqual(_template_feature_bug_warnings(tdir), [])

    def test_playbook_tradeoff_diff_finds_non_relay_incomplete_parent_in_round_candidates(self) -> None:
        view = {
            "incumbent": "seed_dig",
            "rounds": [
                {
                    "generation": 1, "finished": True, "incumbent": "seed_dig",
                    "candidates": [{
                        "name": "a", "digest": "parent_dig", "parent": "seed_dig",
                        "changes": [
                            {"path": "template/predictor.py", "diff": "+# seasonal lag ridge\n+def fit(): pass"}
                        ],
                        "summary": "seasonal lag ridge",
                        "proposal": (
                            "---\nmechanism_tags:\n  - lag_features\n"
                            "  - ridge_model\n  - seasonal_baseline\n---\np"
                        ),
                        "missing": ["t7"],
                        "decision": {"adopted": False, "reason": "missing_tasks:t7", "delta": 0.02, "tasks": []},
                    }],
                },
                {
                    "generation": 2, "finished": True, "incumbent": "seed_dig",
                    "candidates": [{
                        "name": "a", "digest": "child_dig", "parent": "seed_dig",
                        "base": {"label": "g1a", "digest": "parent_dig"},
                        "changes": [{"path": "template/predictor.py", "diff": "+# seasonal lag ridge\n+huber loss"}],
                        "summary": "added huber loss",
                        "proposal": (
                            "---\nmechanism_tags:\n  - lag_features\n  - ridge_model\n"
                            "  - seasonal_baseline\n  - robust_loss\n---\nc"
                        ),
                        "decision": {
                            "adopted": False, "reason": "task_regression:t1", "delta": 0.012,
                            "tasks": [
                                {"task": "t0", "delta": 0.04, "reason": "better"},
                                {"task": "t1", "delta": -0.04, "reason": "credible_regression"},
                                {"task": "t2", "delta": 0.036, "reason": "better"},
                            ],
                        },
                    }],
                },
            ],
        }
        pb = build_experience_playbook(view)
        self.assertEqual([e["id"] for e in pb.get("entries", [])], ["exp-robust_loss"])

    def test_write_evidence_materializes_older_top_discovery_beyond_max_materialized_cap(self) -> None:
        import io
        import tarfile

        from ecogym.evolution.evidence import MAX_MATERIALIZED_EPISODES, write_evidence
        from ecogym.kernel.ledger import Ledger

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ledger = Ledger(tmp_path / "ledger.sqlite")
            traj_dir = tmp_path / "traj_disc"
            traj_dir.mkdir(parents=True)
            payload = b"# verified +0.09 discovery\n"
            with tarfile.open(traj_dir / "workspace.tar.gz", "w:gz") as tf:
                ti = tarfile.TarInfo("submissions/001/program/predictor.py")
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))

            total_eps = MAX_MATERIALIZED_EPISODES + 8
            g0_eps = []
            g2_eps = []
            # Gen 0 discovery episode (oldest, would be evicted without discovery-pinning!)
            disc_ep = "ep:g0-disc-000"
            ledger.append(disc_ep, "episode_started", {
                "task_id": "t0", "harness": {"digest": "h_seed", "name": "seed"},
                "start": {"local": {"score": 0.0}},
            })
            ledger.append(disc_ep, "episode_submitted", {"n": 1, "note": "sparse ffill + Huber"})
            ledger.append(disc_ep, "episode_scored", {
                "score": 0.09, "start": False, "n": 1, "digest": "sub_disc_001", "status": "ok",
            })
            ledger.append(disc_ep, "episode_finished", {
                "status": "finished", "trajectory": {"dir": str(traj_dir)},
            })
            g0_eps.append({
                "episode": disc_ep, "task": "t0", "harness": "h_seed", "role": "incumbent",
                "status": "finished", "score": 0.09, "score_status": "ok", "score_rejudged": False,
            })

            # Fill MAX_MATERIALIZED_EPISODES + 7 newer Gen 2 episodes to exceed the materialization cap
            for i in range(total_eps - 1):
                ep_id = f"ep:g2-fill-{i:03d}"
                ledger.append(ep_id, "episode_started", {
                    "task_id": "t0", "harness": {"digest": "h_seed", "name": "seed"},
                    "start": {"local": {"score": 0.0}},
                })
                ledger.append(ep_id, "episode_scored", {
                    "score": 0.005, "start": True, "digest": f"start_{i}", "status": "ok",
                })
                ledger.append(ep_id, "episode_finished", {
                    "status": "finished", "trajectory": {"dir": ""},
                })
                g2_eps.append({
                    "episode": ep_id, "task": "t0", "harness": "h_seed", "role": "incumbent",
                    "status": "finished", "score": 0.005, "score_status": "ok", "score_rejudged": False,
                })

            view = {
                "run_id": "evo:matcap",
                "incumbent": "h_seed",
                "seed": {"digest": "h_seed", "name": "seed"},
                "config": {},
                "frontier": [{"digest": "h_seed", "label": "seed"}],
                "rounds": [
                    {
                        "generation": 0, "finished": True, "incumbent": "h_seed",
                        "episodes": g0_eps, "candidates": [], "notes": [],
                    },
                    {
                        "generation": 2, "finished": True, "incumbent": "h_seed",
                        "episodes": g2_eps, "candidates": [], "notes": [],
                    },
                ],
            }
            ev_dir = tmp_path / "evidence"
            write_evidence(ev_dir, ledger=ledger, view=view, tasks=["t0"], names={"h_seed": "seed"})
            triage_md = (ev_dir / "triage.md").read_text(encoding="utf-8")
            self.assertIn("ep-g0-disc-000/submission/", triage_md)
            self.assertTrue(
                (ev_dir / "episodes" / "ep-g0-disc-000" / "submission" / "predictor.py").is_file(),
                "Top discovery pointer in triage.md must be materialized even above MAX_MATERIALIZED_EPISODES",
            )

    def test_structural_zero_uses_known_future_specs_action_role_and_handles_3d_future(self) -> None:
        wm = _load_worker_main()
        z_y = np.zeros((16, 1), dtype=np.float64)
        z_fut = np.column_stack([np.zeros(24), np.full(24, 15.0)])
        fspecs = [
            {"name": "aeration_airflow", "role": "action"},
            {"name": "nwp_temp", "role": "weather_forecast"},
        ]
        mask = wm._structural_zero_clamp_mask(
            z_y, z_fut, 3, 1, horizons=[1, 6, 24],
            future_columns=["aeration_airflow", "nwp_temp"],
            future_specs=fspecs,
        )
        self.assertEqual(mask[:, 0].tolist(), [True, True, True])
        # 3D future tensor (N, max_h, F) must also clamp cleanly without crashing
        mask_3d = wm._structural_zero_clamp_mask(
            z_y, z_fut[None, :, :], 3, 1, horizons=[1, 6, 24],
            future_columns=["aeration_airflow", "nwp_temp"],
            future_specs=fspecs,
        )
        self.assertEqual(mask_3d[:, 0].tolist(), [True, True, True])
        # Positive pulse on action column at step 4 unclamps h=6 and h=24 while keeping h=1 clamped
        z_fut_pulse = z_fut.copy()
        z_fut_pulse[3, 0] = 2.0
        mask_p = wm._structural_zero_clamp_mask(
            z_y, z_fut_pulse, 3, 1, horizons=[1, 6, 24],
            future_columns=["aeration_airflow", "nwp_temp"],
            future_specs=fspecs,
        )
        self.assertEqual(mask_p[:, 0].tolist(), [True, False, False])

    @unittest.skipUnless(_HAS_TORCH and _HAS_SAFETENSORS, "PyTorch + SafeTensors required for live sequence tests")
    def test_live_torch_all_architectures_day1_episodic_and_heterogeneous_partition_routing(self) -> None:
        import warnings

        wm = _load_worker_main()
        rng = np.random.default_rng(7)
        t_arr = np.arange(120, dtype=np.float64)
        y_1d = 20.0 + 3.0 * np.sin(2.0 * np.pi * t_arr / 24.0) + rng.normal(0.0, 0.2, 120)
        ex_1d = np.cos(2.0 * np.pi * t_arr / 24.0)
        hist_2c = np.column_stack([y_1d, ex_1d])
        fut_1c = np.sin(2.0 * np.pi * (t_arr + 1) / 24.0)[:, None]

        # 1) All 6 built-in PyTorch architectures train/predict cleanly in residual mode with zero warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for arch in (
                "dlinear_revin", "patchtst_revin", "itransformer_revin",
                "timexer_revin", "mirnn_masked", "nsm_ude_pulse",
            ):
                ent = wm._fit_sequence_estimator(
                    arch, hist_2c,
                    {
                        "targets": ["y"], "horizons": [1, 6, 24], "season_steps": 24,
                        "known_future_columns": ["aeration_airflow"],
                        "known_future_specs": [{"name": "aeration_airflow", "role": "action"}],
                    },
                    device="cpu",
                    config={"epochs": 6, "lookback": 16, "d_model": 16, "nhead": 4, "hidden_dim": 16},
                    seed=0, future=fut_1c, future_columns=["aeration_airflow"],
                )
                self.assertEqual(ent["action_future_indices"], [0])
                pred = wm._predict_sequence_entry(
                    ent, hist_2c[-32:], future=fut_1c[-24:], future_columns=["aeration_airflow"]
                )
                self.assertEqual(pred.shape, (1, 3))
                self.assertTrue(np.all(np.isfinite(pred)))
        self.assertFalse(any("enable_nested_tensor" in str(w.message) for w in caught))

        # 2) Day-1 padded episodic well (zero variance input) must NOT collapse residual output to ~0.002
        wells = []
        for w in range(25):
            y0 = 5.0 + (w % 5)
            wells.append(np.array([[y0 + 2.0 * d, 0.5] for d in range(8)], dtype=np.float64))
            wells.append(np.full((3, 2), np.nan, dtype=np.float64))
        ep_hist = np.vstack(wells)
        ent_ep = wm._fit_sequence_estimator(
            "dlinear_revin", ep_hist,
            {"targets": ["y"], "horizons": [1, 2, 3], "season_steps": 1},
            device="cpu", config={"epochs": 40, "lookback": 8, "lr": 1e-2}, seed=0,
        )
        day1_pred = wm._predict_sequence_entry(ent_ep, np.array([[7.0, 0.5]]))
        self.assertGreater(float(day1_pred[0, 0] - 7.0), 0.5, f"Day-1 residual collapsed: {day1_pred}")

        # 3) Heterogeneous channel-count partitioned artifact routes by n_cols even when 'step' is omitted,
        #    and honors predict_residuals=False in top-level saved_cfg.
        with tempfile.TemporaryDirectory() as tmp:
            h_1h = np.column_stack([y_1d, ex_1d, ex_1d * 2.0])  # 3 cols
            h_1d = ep_hist[:, :2]                                # 2 cols
            saved = wm._save_standalone_artifact(
                "dlinear_revin", "sequence_forecaster",
                {"history_0": h_1d, "history_1": h_1h},
                Path(tmp), device="cpu", config={"epochs": 4, "lookback": 8}, seed=0,
                spec={
                    "targets": ["y"], "horizons": [1, 2, 3, 6, 24],
                    "series_partitions": [
                        {"step": "1d", "horizons": [1, 2, 3], "season_steps": 1},
                        {"step": "1h", "horizons": [1, 6, 24], "season_steps": 24},
                    ],
                },
            )
            manifest = {"trainer": "dlinear_revin", "kind": "sequence_forecaster", "config": saved["config"]}
            out_arrs, meta = wm._predict_from_artifact(
                Path(saved["weights_path"]), manifest,
                {"history_tail": h_1h[-24:]},
                device="cpu", spec={"targets": ["y"], "horizons": [1]},
            )
            self.assertEqual(out_arrs["forecasts"].shape, (1, 1))
            self.assertTrue(np.all(np.isfinite(out_arrs["forecasts"])))
            self.assertEqual(meta["horizons"], [1])

            saved_nores = wm._save_standalone_artifact(
                "dlinear_revin", "sequence_forecaster",
                {"history_0": h_1d, "history_1": h_1h},
                Path(tmp) / "nores", device="cpu",
                config={"epochs": 3, "lookback": 8, "predict_residuals": False}, seed=0,
                spec={
                    "targets": ["y"], "horizons": [1, 2, 3, 6, 24],
                    "series_partitions": [
                        {"step": "1d", "horizons": [1, 2, 3], "season_steps": 1},
                        {"step": "1h", "horizons": [1, 6, 24], "season_steps": 24},
                    ],
                },
            )
            self.assertFalse(saved_nores["config"]["predict_residuals"])


if __name__ == "__main__":
    unittest.main()
