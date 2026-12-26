"""Comprehensive V33 regression tests for Cluster 1:

1. Behavioral-diff-aware zero-variance pairing (CD1 Mode B r=7 untouched-domain noise veto).
2. Final-generation VOI fast-track rule & outlier-robust VOI (CD1 Mode A r=10, MC2 Mode B r=10).
3. Unified FWER-controlled Pareto adoption across Full & FT rounds + small-n_tasks (<= 6) bootstrap power.
4. Cold-start beam width preservation via distinct quarantined drafts + mid-round relay stage checkpointing.
"""

from __future__ import annotations

import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.suite import (
    TaskPair,
    adjusted_confidence,
    compare_suite,
)
from ecogym.evolution.beam import is_seed_only_frontier
from ecogym.evolution.lifecycle import RunStopped
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    Snapshot,
    _auto_fast_track_status,
    _harnesses_have_identical_agent_shell,
    _huber_location,
    _recent_template_attribution_voi,
    _select_cold_start_drafts,
)
from ecogym.evolution.relay import (
    RELAY_STAGE_CHECKPOINT_SCHEMA,
    build_relay_stage_checkpoint,
    extract_relay_stage_checkpoints,
    restore_relay_checkpoint_state,
)
from ecogym.harness import AgentOptions, Harness, behavior_digest
from ecogym.kernel.ledger import Ledger
from ecogym.solvers import Genome
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_task


def _make_stage_eval(
    stage,
    target_skill: float,
    *,
    block_sd: float = 0.010,
    seed: int = 0,
    name: str = "m",
) -> Evaluation:
    """Create a synthetic Evaluation on ``stage`` whose overall skill is calibrated to ``target_skill``."""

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
    # Rescale residual uniformly so exact stage objective matches target_skill tightly
    cur = ev.score()
    if np.isfinite(cur) and abs(cur - target_skill) > 1e-6:
        cur_ratio = max(1e-6, 1.0 - cur)
        scale = raw_target / cur_ratio
        pred2 = obs + (pred - obs) * scale
        ev = Evaluation(Genome(name, {}), stage, pred2, np.zeros(len(stage.cells), dtype=int))
    return ev


def _write_harness(
    root: Path,
    *,
    digest_id: str,
    template_code: str,
    instructions: str = "Follow standard instructions.\n",
    lessons: str = "# Lessons\n",
    reasoning_effort: str = "high",
    model: str = "deepseek-v4-pro",
) -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "template").mkdir(parents=True, exist_ok=True)
    (root / "memory").mkdir(parents=True, exist_ok=True)
    (root / "template" / "predictor.py").write_text(template_code, encoding="utf-8")
    (root / "instructions.md").write_text(instructions, encoding="utf-8")
    (root / "memory" / "lessons.md").write_text(lessons, encoding="utf-8")
    (root / "harness.toml").write_text(f'name = "{digest_id}"\n', encoding="utf-8")
    return Harness(
        root=root,
        name=digest_id,
        parent="",
        author="agent",
        summary="",
        agent=AgentOptions(model=model, reasoning_effort=reasoning_effort),
        digest=digest_id,
    )


def _voi_view(
    per_task_overs: dict[str, float] | list[float],
    *,
    kept: int,
    total: int,
    tpl: float = 0.28,
    incumbent: str = "h_inc",
    generation: int = 1,
) -> dict:
    if isinstance(per_task_overs, list):
        task_map = {f"t{i}": v for i, v in enumerate(per_task_overs)}
    else:
        task_map = dict(per_task_overs)
    tasks_attr = {
        tid: {
            "template": {"status": "ok", "score": tpl},
            "episode_mean": tpl + ov,
            "episode_over_template": ov,
        }
        for tid, ov in task_map.items()
    }
    tids = list(task_map)
    episodes = [
        {
            "episode": f"ep:{i}",
            "task": tids[i % len(tids)],
            "harness": incumbent,
            "role": "incumbent",
            "status": "finished",
            "predictions": f"p{i}.npz",
            "score": tpl + task_map[tids[i % len(tids)]],
            "score_status": "ok",
            "scored_start": i < kept,
            "fast_track": False,
        }
        for i in range(total)
    ]
    return {
        "incumbent": incumbent,
        "rounds": [
            {
                "generation": generation,
                "finished": True,
                "incumbent_after": incumbent,
                "episodes": episodes,
                "template_attribution": {
                    "arms": {"incumbent": {"harness": incumbent, "tasks": tasks_attr}},
                },
            }
        ],
    }


class TestBehavioralDiffZeroVariancePairing(unittest.TestCase):
    """Fix 1: Behavioral-diff-aware zero-variance pairing eliminates untouched-domain noise veto."""

    def setUp(self) -> None:
        self.bench = synthetic_bench()
        self.stage = self.bench.stage("model_selection")

    def test_cd1_modeb_r7_replay_zvp_adopts_mc_gain_without_gh_noise_veto(self) -> None:
        gates = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            task_cap=0.03,
            test="signed_rank",
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            max_diagnostic_violation_rate=0.05,
        )
        gh_tasks = [
            ("greenhouse.cucumber@1", "gh_cuc"),
            ("greenhouse.cucumber@1:DeepGreens", "gh_cuc"),
            ("greenhouse.tomato@1", "gh_tom"),
            ("greenhouse.tomato@1:Digilog", "gh_tom"),
        ]
        mc_tasks = [
            ("microcosm.b1@1", "mc_b1"),
            ("microcosm.b1@1:B1_OOD_A", "mc_b1"),
            ("microcosm.b2@1", "mc_b2"),
            ("microcosm.b2@1:B2_OOD_A", "mc_b2"),
        ]
        mc_gains = [0.0111, 0.0201, 0.0165, 0.0207]  # exact Mode B r=7 MC gains (+0.0171 mean)

        # 1) Without zero-variance pairing: untouched tomato@1 -0.0203 stochastic noise vetoes MC gain!
        noisy_gh_deltas = [+0.0004, -0.0030, -0.0203, -0.0020]
        pairs_noisy = []
        for k, (tid, grp) in enumerate(gh_tasks):
            inc_ev = (
                _make_stage_eval(self.stage, 0.160, block_sd=0.010, seed=10 * k),
                _make_stage_eval(self.stage, 0.158, block_sd=0.010, seed=10 * k + 1),
            )
            cand_ev = (
                _make_stage_eval(self.stage, 0.160 + noisy_gh_deltas[k], block_sd=0.010, seed=500 + 10 * k),
                _make_stage_eval(self.stage, 0.158 + noisy_gh_deltas[k], block_sd=0.010, seed=500 + 10 * k + 1),
            )
            pairs_noisy.append(TaskPair(
                tid, cand_ev, inc_ev, group=grp,
                probe_passed=True, probe_pass_rate=0.97, probe_status="passed",
                incumbent_probe_pass_rate=0.96, active_control_pass_rate=0.95, active_control_total=4,
                incumbent_active_control_pass_rate=0.95, diagnostic_violation_rate=0.0, diagnostic_status="ok",
            ))
        for k, (tid, grp) in enumerate(mc_tasks):
            inc_ev = (
                _make_stage_eval(self.stage, 0.415, block_sd=0.008, seed=200 + 10 * k),
                _make_stage_eval(self.stage, 0.417, block_sd=0.008, seed=200 + 10 * k + 1),
            )
            cand_ev = (
                _make_stage_eval(self.stage, 0.415 + mc_gains[k], block_sd=0.008, seed=200 + 10 * k),
                _make_stage_eval(self.stage, 0.417 + mc_gains[k], block_sd=0.008, seed=200 + 10 * k + 1),
            )
            pairs_noisy.append(TaskPair(
                tid, cand_ev, inc_ev, group=grp,
                probe_passed=True, probe_pass_rate=0.97, probe_status="passed",
                incumbent_probe_pass_rate=0.96, active_control_pass_rate=0.95, active_control_total=4,
                incumbent_active_control_pass_rate=0.95, diagnostic_violation_rate=0.0, diagnostic_status="ok",
            ))
        dec_noisy = compare_suite(pairs_noisy, gates, "cd1-r7-noisy")
        self.assertFalse(dec_noisy.adopted, f"Expected GH noise to veto without ZVP, got {dec_noisy}")
        self.assertEqual(dec_noisy.reason, "interval_crosses_zero")

        # 2) Compute-only ZVP: ZVP eliminates untouched-domain variance (delta=0, interval=(0,0))
        #    WITHOUT relaxing the statistical bar (no zvp_suite_sig backdoor). On exact-tie r=2,
        #    both ZVP and non-ZVP identical predictions obey the exact same tasks_signed_rank / Holm bar.
        pairs_zvp = []
        pairs_non_zvp_tie = []
        for k, (tid, grp) in enumerate(gh_tasks):
            inc_ev = (
                _make_stage_eval(self.stage, 0.160, block_sd=0.010, seed=10 * k),
                _make_stage_eval(self.stage, 0.158, block_sd=0.010, seed=10 * k + 1),
            )
            pairs_zvp.append(TaskPair(
                tid, inc_ev, inc_ev, group=grp,
                probe_passed=True, probe_pass_rate=0.97, probe_status="passed",
                incumbent_probe_pass_rate=0.96, active_control_pass_rate=0.95, active_control_total=4,
                incumbent_active_control_pass_rate=0.95, diagnostic_violation_rate=0.0, diagnostic_status="ok",
                zero_variance_paired=True,
            ))
            pairs_non_zvp_tie.append(TaskPair(
                tid, inc_ev, inc_ev, group=grp,
                probe_passed=True, probe_pass_rate=0.97, probe_status="passed",
                incumbent_probe_pass_rate=0.96, active_control_pass_rate=0.95, active_control_total=4,
                incumbent_active_control_pass_rate=0.95, diagnostic_violation_rate=0.0, diagnostic_status="ok",
                zero_variance_paired=False,
            ))
        pairs_zvp.extend(pairs_noisy[4:])
        pairs_non_zvp_tie.extend(pairs_noisy[4:])
        dec_zvp = compare_suite(pairs_zvp, gates, "cd1-r7-zvp")
        dec_non_zvp_tie = compare_suite(pairs_non_zvp_tie, gates, "cd1-r7-zvp")
        self.assertEqual(dec_zvp.adopted, dec_non_zvp_tie.adopted)
        self.assertEqual(dec_zvp.reason, dec_non_zvp_tie.reason)
        self.assertEqual(len(dec_zvp.zero_variance_paired_tasks), 4)
        for v in dec_zvp.tasks[:4]:
            self.assertTrue(v.zero_variance_paired)
            self.assertEqual(v.delta, 0.0)
            self.assertEqual(v.interval, (0.0, 0.0))
            self.assertEqual(v.reason, "paired_unchanged")
        # When MC gains clear the unchanged Holm-Bonferroni FWER bar (e.g. deterministic template eval),
        # ZVP adopts via the exact same pareto_improvement rule as non-ZVP!
        dec_zvp_det = compare_suite(pairs_zvp, gates, "cd1-r7-zvp-det", deterministic=True)
        dec_non_zvp_det = compare_suite(pairs_non_zvp_tie, gates, "cd1-r7-zvp-det", deterministic=True)
        self.assertTrue(dec_zvp_det.adopted, dec_zvp_det)
        self.assertEqual(dec_zvp_det.reason, "pareto_improvement")
        self.assertEqual(dec_zvp_det.adopted, dec_non_zvp_det.adopted)
        self.assertEqual(dec_zvp_det.reason, dec_non_zvp_det.reason)

    def test_zvp_strict_behavioral_invariants_and_defensive_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _write_harness(root / "inc", digest_id="inc", template_code="x = 1\n")
            tpl_only = _write_harness(root / "tpl", digest_id="tpl", template_code="x = 2\n")
            instr_diff = _write_harness(
                root / "instr", digest_id="instr", template_code="x = 2\n", instructions="New prompt rule.\n"
            )
            lessons_diff = _write_harness(
                root / "less", digest_id="less", template_code="x = 2\n", lessons="# Lessons\n- new tip\n"
            )
            agent_diff = _write_harness(
                root / "agent", digest_id="agent", template_code="x = 2\n", reasoning_effort="low"
            )
            model_only_diff = _write_harness(
                root / "m", digest_id="m", template_code="x = 2\n", model="other-model"
            )

            # Identical non-template shell -> allowed
            self.assertTrue(_harnesses_have_identical_agent_shell({"harness": tpl_only, "template_only": True}, inc))
            # Any instruction, lesson, trivial_doc_edit, or [agent] diff -> strictly forbidden!
            self.assertFalse(_harnesses_have_identical_agent_shell({"harness": instr_diff}, inc))
            self.assertFalse(_harnesses_have_identical_agent_shell({"harness": lessons_diff}, inc))
            self.assertFalse(_harnesses_have_identical_agent_shell(
                {"harness": tpl_only, "template_only": True, "trivial_doc_edit": True}, inc
            ))
            self.assertFalse(_harnesses_have_identical_agent_shell({"harness": agent_diff}, inc))
            self.assertFalse(_harnesses_have_identical_agent_shell(
                {"harness": model_only_diff}, inc, pinned_model=False
            ))
            self.assertTrue(_harnesses_have_identical_agent_shell(
                {"harness": model_only_diff}, inc, pinned_model=True
            ))

        # Defensive suite.py guard: mismatched predictions ignore zero_variance_paired=True!
        ev_a = _make_stage_eval(self.stage, 0.25, block_sd=0.01, seed=1)
        ev_b = _make_stage_eval(self.stage, 0.20, block_sd=0.01, seed=2)
        pair_bad = TaskPair("t0", (ev_a, ev_a), (ev_b, ev_b), zero_variance_paired=True)
        dec_bad = compare_suite([pair_bad], SuiteGates(test="t"), "defensive")
        self.assertFalse(dec_bad.tasks[0].zero_variance_paired)
        self.assertEqual(dec_bad.zero_variance_paired_tasks, ())
        self.assertGreater(dec_bad.tasks[0].delta, 0.04)

    def test_zvp_still_enforces_candidate_probes_on_paired_tasks(self) -> None:
        gates = SuiteGates(
            min_delta=0.005, confidence=0.95, test="t",
            require_probes=True, min_probe_pass_rate=0.70,
        )
        same_ev = (
            _make_stage_eval(self.stage, 0.25, block_sd=0.01, seed=1),
            _make_stage_eval(self.stage, 0.25, block_sd=0.01, seed=2),
        )
        better_ev = (
            _make_stage_eval(self.stage, 0.30, block_sd=0.01, seed=1),
            _make_stage_eval(self.stage, 0.30, block_sd=0.01, seed=2),
        )
        pairs = [
            # Paired task where candidate broke counterfactual probes!
            TaskPair(
                "t0", same_ev, same_ev, group="g0",
                probe_passed=False, probe_pass_rate=0.40, probe_status="failed",
                failed_probes=("dilution_to_chlre",), incumbent_probe_pass_rate=0.95,
                active_control_pass_rate=0.0, active_control_total=4,
                zero_variance_paired=True,
            ),
            *[
                TaskPair(
                    f"t{k}", better_ev, same_ev, group=f"g{k}",
                    probe_passed=True, probe_pass_rate=0.95, probe_status="passed",
                    incumbent_probe_pass_rate=0.95, active_control_pass_rate=0.95, active_control_total=4,
                )
                for k in range(1, 4)
            ],
        ]
        dec = compare_suite(pairs, gates, "zvp-probe-fail")
        self.assertFalse(dec.adopted)
        self.assertIn("probe_gate_failed", dec.reason)

    def test_zvp_skips_unchanged_candidate_episodes_and_synthesizes_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            t0 = synthetic_task(id="gh.t0@1", dataset="gh")
            t1 = synthetic_task(id="mc.t1@1", dataset="mc")
            suite = SimpleNamespace(
                id="s_zvp", title="s_zvp", train=[t0.id, t1.id], holdout=[], digest="sd",
                gates=SuiteGates(min_delta=0.005, confidence=0.95, test="t"),
                tasks=lambda _: [t0, t1],
            )
            inc = _write_harness(root / "inc", digest_id="inc", template_code="v = 1\n")
            cand = _write_harness(root / "cand", digest_id="cand", template_code="v = 2\n")
            cfg = EvolveConfig(suite="s_zvp", generations=2, repeats=2, concurrency=2)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, ledger_path)
            evo.benches = {t0.id: self.bench, t1.id: self.bench}

            # Mock deterministic LOCAL_STAGE & SCORED_STAGE template fingerprints:
            # identical on gh.t0, different on mc.t1
            def fake_local_fp(harness, task, *, smoke=None):
                del smoke
                if task.id == t0.id:
                    return "lfd_identical_gh"
                return f"lfd_{harness.digest}_mc"

            def fake_fp(harness, task, view, meas):
                if task.id == t0.id:
                    return {
                        "status": "ok",
                        "program_digest": f"prog_{harness.digest}",
                        "forecast_digest": "fd_identical_gh",
                        "predictions_digest": "pd_identical_gh",
                        "score": 0.16,
                    }
                return {
                    "status": "ok",
                    "program_digest": f"prog_{harness.digest}",
                    "forecast_digest": f"fd_{harness.digest}_mc",
                    "predictions_digest": f"pd_{harness.digest}_mc",
                    "score": 0.43 if harness.digest == "cand" else 0.41,
                }

            cands = [{"name": "a", "digest": "cand", "harness": cand, "template_only": True}]
            # Cold/unavailable LOCAL_STAGE fails closed (never skips LOCAL_STAGE check!)
            with (
                patch.object(evo, "_local_template_fingerprint", return_value=None),
                patch.object(evo, "_scored_template_fingerprint", side_effect=fake_fp),
            ):
                self.assertEqual(
                    evo._identify_zero_variance_paired_tasks("evo:1", 1, inc, cands, {"rounds": []}, "m1"),
                    {},
                )
            with (
                patch.object(evo, "_local_template_fingerprint", side_effect=fake_local_fp),
                patch.object(evo, "_scored_template_fingerprint", side_effect=fake_fp),
            ):
                zvp_map = evo._identify_zero_variance_paired_tasks("evo:1", 1, inc, cands, {"rounds": []}, "m1")

            self.assertEqual(set(zvp_map.keys()), {("a", t0.id)})
            self.assertEqual(zvp_map[("a", t0.id)]["candidate_program_digest"], "prog_cand")
            self.assertEqual(zvp_map[("a", t0.id)]["local_forecast_digest"], "lfd_identical_gh")
            self.assertEqual(zvp_map[("a", t0.id)]["reason"], "identical_template_predictions_and_agent_shell")

            # Verify _episodes skips candidate specs on gh.t0 while running mc.t1!
            launched: list[tuple[str, str | None, str, int]] = []

            def fake_pool(batch, *_a, **_kw):
                for _h, role, name, task, rep in batch:
                    launched.append((role, name, task.id, rep))
                return []

            snap = Snapshot(0, {t0.id: "g0", t1.id: "g1"})
            with (
                patch.object(evo, "_recover_episodes", return_value=({}, {})),
                patch.object(evo, "_run_episode_pool", side_effect=fake_pool),
            ):
                evo._episodes(
                    "evo:1", 1, [(inc, "incumbent", None), (cand, "candidate", "a")],
                    snap, "plan1", skip_candidate_tasks=set(zvp_map),
                )
            cand_launched = [(name, tid, rep) for role, name, tid, rep in launched if role == "candidate"]
            self.assertEqual(sorted(cand_launched), [("a", t1.id, 0), ("a", t1.id, 1)])
            inc_launched = [(tid, rep) for role, _name, tid, rep in launched if role == "incumbent"]
            self.assertEqual(len(inc_launched), 4)

            # Verify synthesized paired entries carry typed provenance without fake "zvp:..." IDs
            inc_pool = {
                t0.id: [
                    {
                        "episode": "ep:inc0", "task": t0.id, "harness": "inc", "role": "incumbent",
                        "status": "finished", "score": 0.16, "predictions": "p0.npz",
                        "predictions_digest": "pd0", "program_digest": "prog_inc",
                        "scored_start": True, "score_status": "ok",
                        "probes": {"probe_pass_rate": 0.99, "probe_passed": True},
                    }
                ]
            }
            synthesized = evo._synthesize_zero_variance_paired_entries(cands, [], inc_pool, zvp_map, snap)
            self.assertEqual(len(synthesized), 1)
            se = synthesized[0]
            self.assertIsNone(se["episode"])
            self.assertEqual(se["episode_kind"], "zvp_compute_skip")
            self.assertEqual(se["source_incumbent_episode"], "ep:inc0")
            self.assertTrue(se["zero_variance_paired"])
            self.assertTrue(se["reused"])
            self.assertEqual(se["paired_incumbent_episode"], "ep:inc0")
            self.assertEqual(se["program_digest"], "prog_cand")
            self.assertNotIn("probes", se)  # candidate's own probes must still be evaluated!
            self.assertEqual(se["tokens"], 0)

    def test_zvp_null_false_positive_rate_controlled(self) -> None:
        rng = np.random.default_rng(3301)
        gates = SuiteGates(min_delta=0.005, confidence=0.95, resamples=800, task_cap=0.03, test="signed_rank")
        grid = np.linspace(0.0, 0.50, 51)
        bank = [_make_stage_eval(self.stage, float(s), block_sd=0.012, seed=i) for i, s in enumerate(grid)]

        def nearest(v: float) -> Evaluation:
            return bank[int(np.clip(round(v / 0.01), 0, len(bank) - 1))]

        fixed_ev = (nearest(0.20), nearest(0.20))
        n_trials = 150
        fps = 0
        for t in range(n_trials):
            pairs = [
                TaskPair(f"gh{k}", fixed_ev, fixed_ev, group=f"gh{k // 2}", zero_variance_paired=True)
                for k in range(4)
            ]
            for k in range(4):
                cs = rng.normal(0.30, 0.03, size=2)
                is_ = rng.normal(0.30, 0.03, size=2)
                pairs.append(TaskPair(
                    f"mc{k}", (nearest(float(cs[0])), nearest(float(cs[1]))),
                    (nearest(float(is_[0])), nearest(float(is_[1]))), group=f"mc{k // 2}",
                ))
            dec = compare_suite(pairs, gates, f"zvp-null-{t}")
            if dec.adopted:
                fps += 1
        fpr = fps / n_trials
        self.assertLessEqual(fpr, 0.08, f"ZVP null FPR inflated: {fpr:.4f} ({fps}/{n_trials})")


class TestFinalGenVOIFastTrackAndOutlierRobustVOI(unittest.TestCase):
    """Fix 2: Replace hard final-gen fast-track cliff with VOI rule + outlier-robust VOI."""

    def _make_evo(self, *, generations: int = 10, auto_fast_track: bool = True) -> Evolution:
        evo = Evolution.__new__(Evolution)
        evo.config = EvolveConfig(
            suite="cd1", generations=generations, minutes=30.0,
            auto_fast_track=auto_fast_track, template_fast_track=False,
        )
        evo.suite = SimpleNamespace(gates=SuiteGates(min_delta=0.005, task_cap=0.03))
        return evo

    def test_final_gen_allows_fast_track_when_voi_confirms_template_dominates(self) -> None:
        evo = self._make_evo(generations=10)
        # CD1 Mode A r=10: inc tpl=+0.3130, inc over=-0.00014
        cd1_r10_view = _voi_view(
            {
                "greenhouse.cuc@1": -0.0002,
                "greenhouse.cuc@1:DG": 0.0000,
                "greenhouse.tom@1": -0.0001,
                "greenhouse.tom@1:D": 0.0001,
                "microcosm.b1@1": -0.0003,
                "microcosm.b1@1:OOD": 0.0000,
                "microcosm.b2@1": -0.0002,
                "microcosm.b2@1:OOD": -0.0004,
            },
            kept=12, total=16, tpl=0.3130, generation=7,
        )
        cands_tpl = [{"name": "a", "template_only": True}]
        self.assertTrue(evo._fast_track_regime(10, cd1_r10_view))
        self.assertTrue(evo._fast_track(10, cands_tpl, cd1_r10_view))
        self.assertNotEqual(evo._fast_track_note(10, cd1_r10_view), "")

        # MC2 Mode B r=10: fresh VOI reprobe confirms negative agent overlay -> final gen stays fast-track!
        mc2_r10_view = {
            "incumbent": "3341fa3a",
            "rounds": [
                {
                    "generation": 9, "finished": True, "incumbent_after": "3341fa3a",
                    "plan": {"fast_track": True}, "episodes": [],
                }
            ],
            "voi_reprobes": [
                {
                    "generation": 10, "incumbent": "3341fa3a",
                    "mean_tpl": 0.2960, "mean_over": -0.0040,
                    "scored_start_rate": 0.75, "positive_voi": False,
                }
            ],
        }
        self.assertTrue(evo._fast_track_regime(10, mc2_r10_view))
        self.assertTrue(evo._fast_track(10, cands_tpl, mc2_r10_view))

    def test_final_gen_forces_agents_on_instruction_change_positive_voi_or_unattributed_fallback(self) -> None:
        evo = self._make_evo(generations=10)
        saturated_view = _voi_view([-0.0005, -0.0002, 0.0, -0.0003], kept=12, total=16, tpl=0.28)

        # 1) Substantive non-template instruction edit -> MUST run full agent episodes!
        cands_instr = [{"name": "a", "template_only": False, "trivial_doc_edit": False}]
        self.assertFalse(evo._fast_track(10, cands_instr, saturated_view))

        # 2) Agent materially beats template -> MUST run full agent episodes!
        pos_voi_view = _voi_view([+0.015, +0.012, +0.018, +0.014], kept=4, total=16, tpl=0.22)
        self.assertFalse(evo._fast_track_regime(10, pos_voi_view))
        self.assertFalse(evo._fast_track(10, [{"name": "a", "template_only": True}], pos_voi_view))

        # 3) Unattributed keep-only view (NO template_attribution, NO voi_reprobe) -> final gen stays conservative!
        unattributed = {
            "incumbent": "h_inc",
            "rounds": [
                {
                    "generation": 1, "finished": True, "incumbent_after": "h_inc",
                    "episodes": [
                        {
                            "status": "finished", "predictions": "p", "score": 0.2,
                            "score_status": "ok", "scored_start": True, "fast_track": False,
                        }
                        for _ in range(10)
                    ],
                }
            ],
        }
        self.assertTrue(evo._fast_track(5, [{"name": "a", "template_only": True}], unattributed))
        self.assertFalse(evo._fast_track(10, [{"name": "a", "template_only": True}], unattributed))
        self.assertFalse(evo._fast_track_regime(10, unattributed))

    def test_outlier_robust_voi_blocks_catastrophic_negative_distortion_and_per_domain_upside(self) -> None:
        # 1) Single catastrophic negative episode (-0.25) dragging mean_over deeply negative while 3/4 gain +0.012!
        v_neg_crash = _voi_view([-0.250, +0.010, +0.012, +0.015], kept=14, total=16, tpl=0.25)
        voi = _recent_template_attribution_voi(v_neg_crash)
        assert voi is not None
        self.assertLess(voi["mean_over"], -0.05)
        self.assertGreater(voi["huber_over"], 0.005)
        self.assertFalse(_auto_fast_track_status(v_neg_crash, min_delta=0.005)[0])

        # 2) Per-domain positive VOI protection on 8-task 2-domain suite:
        #    MC is flat 0.0, GH has 3/4 strong +0.012..+0.014 upside + 1 -0.08 crash dragging overall mean negative!
        v_dom_split = _voi_view(
            {
                "greenhouse.cuc@1": -0.080,
                "greenhouse.cuc@1:DG": +0.012,
                "greenhouse.tom@1": +0.014,
                "greenhouse.tom@1:D": +0.013,
                "microcosm.b1@1": 0.0,
                "microcosm.b1@1:OOD": 0.0,
                "microcosm.b2@1": 0.0,
                "microcosm.b2@1:OOD": 0.0,
            },
            kept=10, total=16, tpl=0.25,
        )
        voi_dom = _recent_template_attribution_voi(v_dom_split)
        assert voi_dom is not None
        self.assertLess(voi_dom["mean_over"], 0.0)
        self.assertIn("greenhouse", voi_dom["group_voi"])
        self.assertFalse(
            _auto_fast_track_status(v_dom_split, min_delta=0.005)[0],
            "Per-domain GH positive VOI must block false fast-track trigger!",
        )

    def test_outlier_robust_voi_resists_single_positive_spike_on_saturated_suite(self) -> None:
        # 7/8 tasks saturated at ~0.0 (keep=87.5%), 1 noisy outlier spike +0.025 (< task_cap 0.03) pushing
        # raw mean_over=+0.0031 > 0.5*min_delta and boot_ucb > min_delta while trimmed_over=0.0 & huber<=0.0025
        v_single_spike = _voi_view(
            {
                "greenhouse.cuc@1": +0.025,
                "greenhouse.cuc@1:DG": 0.0,
                "greenhouse.tom@1": -0.0002,
                "greenhouse.tom@1:D": 0.0,
                "microcosm.b1@1": 0.0,
                "microcosm.b1@1:OOD": 0.0,
                "microcosm.b2@1": -0.0001,
                "microcosm.b2@1:OOD": 0.0,
            },
            kept=14, total=16, tpl=0.28,
        )
        ok, reason = _auto_fast_track_status(v_single_spike, min_delta=0.005, task_cap=0.03)
        self.assertTrue(ok, f"Single noisy outlier on 1/8 saturated tasks should not starve fast-track: {reason!r}")

        # Negative check 1: single-task lift >= task_cap (0.035 >= 0.03) preserves task_cap headroom guard!
        v_exceeds_cap = _voi_view(
            {
                "greenhouse.cuc@1": +0.035,
                "greenhouse.cuc@1:DG": 0.0,
                "greenhouse.tom@1": 0.0,
                "greenhouse.tom@1:D": 0.0,
                "microcosm.b1@1": 0.0,
                "microcosm.b1@1:OOD": 0.0,
                "microcosm.b2@1": 0.0,
                "microcosm.b2@1:OOD": 0.0,
            },
            kept=15, total=16, tpl=0.28,
        )
        self.assertFalse(_auto_fast_track_status(v_exceeds_cap, min_delta=0.005, task_cap=0.03)[0])

        # Negative check 2: 2 tasks with material upside -> MUST stay in agent mode!
        v_two_upside = _voi_view(
            {
                "greenhouse.cuc@1": +0.025,
                "greenhouse.cuc@1:DG": +0.015,
                "greenhouse.tom@1": 0.0,
                "greenhouse.tom@1:D": 0.0,
                "microcosm.b1@1": 0.0,
                "microcosm.b1@1:OOD": 0.0,
                "microcosm.b2@1": 0.0,
                "microcosm.b2@1:OOD": 0.0,
            },
            kept=12, total=16, tpl=0.28,
        )
        self.assertFalse(_auto_fast_track_status(v_two_upside, min_delta=0.005, task_cap=0.03)[0])
        self.assertAlmostEqual(_huber_location([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]), 0.0, places=2)


class TestUnifiedFWERParetoAndSmallNBootstrap(unittest.TestCase):
    """Fix 3: Unify FWER-controlled Pareto across Full & FT + fix small-n_tasks (<= 6) bootstrap cliff."""

    def setUp(self) -> None:
        self.bench = synthetic_bench()
        self.stage = self.bench.stage("model_selection")

    def test_mc2_modeb_g5b_replicated_full_round_pareto_adopts(self) -> None:
        gates = SuiteGates(
            min_delta=0.005, confidence=0.95, task_cap=0.03, test="t",
            require_probes=True, min_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05,
        )
        # Exact MC2 Mode B G5b task gains: [+0.0001, +0.0081, +0.0035, +0.0062], mean = +0.004475 < 0.005
        gains = [0.0001, 0.0081, 0.0035, 0.0062]
        groups = ["b1", "b1", "b2", "b2"]
        pairs = []
        for k, g in enumerate(gains):
            inc_ev = (
                _make_stage_eval(self.stage, 0.2700, block_sd=0.006, seed=100 + k),
                _make_stage_eval(self.stage, 0.2710, block_sd=0.006, seed=100 + k),
            )
            cand_ev = (
                _make_stage_eval(self.stage, 0.2700 + g, block_sd=0.006, seed=100 + k),
                _make_stage_eval(self.stage, 0.2710 + g, block_sd=0.006, seed=100 + k),
            )
            pairs.append(TaskPair(
                f"mc{k}", cand_ev, inc_ev, group=groups[k],
                probe_passed=True, probe_pass_rate=0.9643, probe_status="passed",
                incumbent_probe_pass_rate=0.9643, active_control_pass_rate=0.95, active_control_total=4,
                incumbent_active_control_pass_rate=0.95, diagnostic_violation_rate=0.0, diagnostic_status="ok",
            ))
        conf = adjusted_confidence(0.95, 2)
        dec = compare_suite(pairs, gates, "mc2-g5b-full", confidence=conf, deterministic=False)
        self.assertEqual(dec.basis, "stratified_bootstrap")
        self.assertLess(dec.delta, 0.005)
        self.assertGreater(dec.interval[0], 0.0)
        self.assertTrue(dec.adopted, f"Expected MC2 Mode B G5b to adopt via unified Pareto, got {dec}")
        self.assertEqual(dec.reason, "pareto_improvement")

    def test_stochastic_pareto_negative_guards_block_regressions_micro_noise_and_r1(self) -> None:
        gates = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, test="t")
        groups = ["b1", "b1", "b2", "b2"]

        def _make_pairs(gains: list[float], reps: int = 2) -> list[TaskPair]:
            out = []
            for k, g in enumerate(gains):
                inc = tuple(_make_stage_eval(self.stage, 0.25, block_sd=0.005, seed=k) for _ in range(reps))
                cand = tuple(_make_stage_eval(self.stage, 0.25 + g, block_sd=0.005, seed=k) for _ in range(reps))
                out.append(TaskPair(f"t{k}", cand, inc, group=groups[k]))
            return out

        # 1) Any material task dip (-0.002 < -PARETO_TIE) on stochastic <min_delta -> REJECTED!
        dec_dip = compare_suite(_make_pairs([+0.006, +0.006, +0.006, -0.002]), gates, "dip", deterministic=False)
        self.assertFalse(dec_dip.adopted)
        self.assertEqual(dec_dip.reason, "below_practical_delta")

        # 2) Sub-floor micro-noise (+0.0005 <= pareto_floor 0.001) -> REJECTED!
        dec_tiny = compare_suite(_make_pairs([+0.0005] * 4), gates, "tiny", deterministic=False)
        self.assertFalse(dec_tiny.adopted)
        self.assertEqual(dec_tiny.reason, "below_practical_delta")

        # 3) Un-replicated r=1 stochastic -> REJECTED!
        dec_r1 = compare_suite(_make_pairs([+0.004] * 4, reps=1), gates, "r1", deterministic=False)
        self.assertFalse(dec_r1.adopted)
        self.assertEqual(dec_r1.reason, "below_practical_delta")

    def test_small_k_partial_replication_preserves_stratified_bootstrap_and_disjoint_segments(self) -> None:
        gates = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, test="t")
        groups = ["b1", "b1", "b2", "b2"]
        # Create physically disjoint segment blocks for B1_POOL vs B1_OOD_A within the same group="b1"
        n_orig = self.stage.size
        seg_a = np.repeat(np.arange(10, 20, dtype=np.int64), n_orig // 10 + 1)[:n_orig]
        seg_b = np.repeat(np.arange(110, 120, dtype=np.int64), n_orig // 10 + 1)[:n_orig]
        stg_a = replace(self.stage, blocks=seg_a)
        stg_b = replace(self.stage, blocks=seg_b)
        stages = [stg_a, stg_b, stg_a, stg_b]

        # 1 timeout on task 0 (r_c=1, r_i=2), remaining 3 tasks fully replicated (r_c=2, r_i=2)
        gains = [0.012, 0.015, 0.014, 0.016]
        pairs_partial = []
        pairs_full = []
        for k, g in enumerate(gains):
            inc_ev = (
                _make_stage_eval(stages[k], 0.250, block_sd=0.008, seed=300 + k),
                _make_stage_eval(stages[k], 0.256, block_sd=0.008, seed=300 + k),
            )
            cand_ev_full = (
                _make_stage_eval(stages[k], 0.250 + g, block_sd=0.008, seed=300 + k),
                _make_stage_eval(stages[k], 0.256 + g, block_sd=0.008, seed=300 + k),
            )
            cand_ev_part = (cand_ev_full[0],) if k == 0 else cand_ev_full
            pairs_partial.append(TaskPair(f"t{k}", cand_ev_part, inc_ev, group=groups[k]))
            pairs_full.append(TaskPair(f"t{k}", cand_ev_full, inc_ev, group=groups[k]))

        conf = adjusted_confidence(0.95, 2)
        dec_part = compare_suite(pairs_partial, gates, "partial-rep", confidence=conf, deterministic=False)
        dec_full = compare_suite(pairs_full, gates, "partial-rep", confidence=conf, deterministic=False)
        # Does NOT collapse to df=3 tasks_t when 1/4 task loses 1 replicate!
        self.assertEqual(dec_part.basis, "stratified_bootstrap")
        self.assertTrue(dec_part.adopted, dec_part)
        # Imputed variance on the under-replicated arm stays conservatively wider than full r=2!
        width_part = dec_part.interval[1] - dec_part.interval[0]
        width_full = dec_full.interval[1] - dec_full.interval[0]
        self.assertGreaterEqual(width_part, width_full - 1e-6)

    def test_small_k_unified_pareto_null_fpr_strictly_controlled(self) -> None:
        rng = np.random.default_rng(3302)
        gates = SuiteGates(min_delta=0.005, confidence=0.95, resamples=1000, task_cap=0.03, test="t")
        grid = np.linspace(-0.10, 0.50, 61)
        bank = [_make_stage_eval(self.stage, float(s), block_sd=0.015, seed=i) for i, s in enumerate(grid)]

        def nearest(v: float) -> Evaluation:
            return bank[int(np.clip(round((v + 0.10) / 0.01), 0, len(bank) - 1))]

        n_trials = 200
        fps = 0
        for trial in range(n_trials):
            pairs = []
            for k in range(4):
                cs = rng.normal(0.20, 0.04, size=2)
                is_ = rng.normal(0.20, 0.04, size=2)
                pairs.append(TaskPair(
                    f"t{k}",
                    (nearest(float(cs[0])), nearest(float(cs[1]))),
                    (nearest(float(is_[0])), nearest(float(is_[1]))),
                    group="b1" if k < 2 else "b2",
                ))
            dec = compare_suite(pairs, gates, f"v33-null-{trial}", deterministic=False)
            if dec.adopted:
                fps += 1
        fpr = fps / n_trials
        self.assertLessEqual(fpr, 0.065, f"K=4 unified Pareto null FPR too high: {fpr:.4f} ({fps}/{n_trials})")


class TestColdStartBeamPreservationAndRelayCheckpointing(unittest.TestCase):
    """Fix 4: Cold-start beam width preservation & mid-round relay stage checkpointing."""

    def test_multi_draft_selection_preserves_complementary_domain_and_blocker_drafts(self) -> None:
        drafts = [
            {
                "draft_id": "d_gh_strong",
                "digest": "dig_gh",
                "template_digest": "td_gh",
                "local_score": 0.24,
                "probe_pass_rate": 0.80,
                "blockers": ["probe_gate_failed:mc0"],
                "task_diagnostics": {"gh0": {"score": 0.30}, "mc0": {"score": 0.18}},
            },
            {
                "draft_id": "d_gh_clone",
                "digest": "dig_gh",
                "template_digest": "td_gh",
                "local_score": 0.23,
                "probe_pass_rate": 0.79,
                "blockers": ["probe_gate_failed:mc0"],
                "task_diagnostics": {"gh0": {"score": 0.29}, "mc0": {"score": 0.17}},
            },
            {
                "draft_id": "d_mc_strong",
                "digest": "dig_mc",
                "template_digest": "td_mc",
                "local_score": 0.21,
                "probe_pass_rate": 0.92,
                "blockers": ["below_practical_delta"],
                "task_diagnostics": {"gh0": {"score": 0.12}, "mc0": {"score": 0.30}},
            },
        ]
        picked = _select_cold_start_drafts(drafts, max_drafts=2, target_probe_bar=0.85)
        self.assertEqual(len(picked), 2)
        self.assertEqual({p["draft_id"] for p in picked}, {"d_gh_strong", "d_mc_strong"})
        self.assertTrue(all(p["quarantined"] and not p["adoptable"] for p in picked))

    def test_cold_start_beam_preserves_width_2_with_valid_drafts_and_collapses_without(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            tasks = [synthetic_task(id=f"t{i}@1", dataset=f"d{i}") for i in range(2)]
            suite = SimpleNamespace(
                id="s_cs", title="s_cs", train=[t.id for t in tasks], holdout=[], digest="sd_cs",
                gates=SuiteGates(min_delta=0.005, require_probes=True, min_probe_pass_rate=0.70),
                tasks=lambda _: tasks,
            )
            seed_h = _write_harness(root / "seed", digest_id="seed", template_code="x = 0\n")
            d1_h = _write_harness(root / "d1", digest_id="dig_d1", template_code="x = 1\n")
            d2_h = _write_harness(root / "d2", digest_id="dig_d2", template_code="x = 2\n")
            harnesses = {"seed": seed_h, "dig_d1": d1_h, "dig_d2": d2_h}
            cfg = EvolveConfig(suite="s_cs", generations=4, candidates=2, beam_width=2, relay_stages=2)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, ledger_path)

            run_id = "evo:coldbeam"
            with Ledger(ledger_path) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "seed": {"digest": "seed", "name": "seed", "behavior": behavior_digest(seed_h)},
                    "suite": {"digest": "sd_cs"},
                    "config": cfg.to_dict(),
                })

            # 0 drafts -> returns [] (preserves single-session cold start)
            v0 = evo.view(run_id)
            self.assertTrue(is_seed_only_frontier(evo.state(v0).frontier, "seed"))
            self.assertEqual(evo._resolve_cold_start_beam_parents(v0, seed_h, run_id=run_id, beam_width=2), [])

            # 1 valid draft -> preserves beam width 2 ([seed, draft:d1])
            evo._persist_cold_start_draft(
                run_id, 1, seed_h,
                {
                    "draft_id": "g1_gh", "digest": "dig_d1", "harness": d1_h,
                    "local_score": 0.22, "probe_pass_rate": 0.78, "blockers": ["probe_gate_failed:mc"],
                    "task_diagnostics": {"t0@1": {"score": 0.30}, "t1@1": {"score": 0.14}},
                },
                source="relay",
            )
            v1 = evo.view(run_id)
            with patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get):
                p1 = evo._resolve_cold_start_beam_parents(v1, seed_h, run_id=run_id, beam_width=2)
            self.assertEqual(len(p1), 2)
            self.assertEqual(p1[0][1].digest, "seed")
            self.assertEqual(p1[1][1].digest, "dig_d1")
            self.assertEqual(p1[1][0]["role"], "cold_start_draft_repair")
            self.assertFalse(p1[1][0]["adoptable"])

            # 2 distinct drafts across domains/blockers -> preserves beam width 2 with BOTH drafts!
            evo._persist_cold_start_draft(
                run_id, 1, seed_h,
                {
                    "draft_id": "g1_mc", "digest": "dig_d2", "harness": d2_h,
                    "local_score": 0.20, "probe_pass_rate": 0.94, "blockers": ["below_practical_delta"],
                    "task_diagnostics": {"t0@1": {"score": 0.10}, "t1@1": {"score": 0.30}},
                },
                source="relay",
            )
            v2 = evo.view(run_id)
            # Formal frontier MUST still stay strictly [seed] (quarantined drafts never enter frontier!)
            self.assertTrue(is_seed_only_frontier(evo.state(v2).frontier, "seed"))
            with patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get):
                p2 = evo._resolve_cold_start_beam_parents(v2, seed_h, run_id=run_id, beam_width=2)
            self.assertEqual(len(p2), 2)
            self.assertEqual({h.digest for _, h in p2}, {"dig_d1", "dig_d2"})
            self.assertTrue(all(info["quarantined"] and not info["adoptable"] for info, _ in p2))

            # End-to-end _propose runs 2 beam branches instead of collapsing 2 -> 1!
            branch_calls: list[tuple[str, str]] = []

            def fake_ev(rid, gen, inc, v, snap, **kw):
                branch_calls.append((kw["starting"].digest, str(kw.get("relay_note") or "")))
                return {
                    "session": {"status": "finished", "seconds": 1.0, "tokens": 10, "final_text": ""},
                    "candidates": [],
                }

            snap = Snapshot(0, {t.id: "g0" for t in tasks})
            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch.object(evo, "_run_evolver_session", side_effect=fake_ev),
            ):
                evo._propose(run_id, 2, seed_h, v2, evo.state(v2), snap)
            self.assertEqual(len(branch_calls), 2)
            self.assertEqual({dig for dig, _ in branch_calls}, {"dig_d1", "dig_d2"})
            self.assertTrue(all("draft:" in note for _, note in branch_calls))

    def test_relay_stage_checkpoint_helpers_and_preemption_resume(self) -> None:
        # 1) Pure helper roundtrip & invalidation checks
        ckpt1 = build_relay_stage_checkpoint(
            run_id="evo:r1", generation=3, stage=1, total_stages=2, plan_id="p_s1",
            incumbent_digest="inc_dig", measurement="meas_v1", base_measurement="base_v1",
            expert_until=42, guidance={"t0": "g0", "t1": "g1"},
            tasks=["t0", "t1"],
            candidates=[{"name": "r1a", "label": "g3r1a", "digest": "c1", "behavior": "beh1", "harness": object()}],
            episodes=[{"role": "incumbent", "task": "t0", "status": "finished", "score": 0.25, "score_status": "ok"}],
            ranking=[
                {
                    "name": "r1a", "digest": "c1", "beats_incumbent": True,
                    "mean_delta": 0.02, "paired": 2, "better": 2,
                }
            ],
            leader={"advanced": True, "digest": "c1", "label": "g3r1a"},
            elites=[{"digest": "c1", "label": "g3r1a"}],
            starting_next_digest="c1", starting_next_label="g3r1a",
            incumbent_baseline={"t0": 0.25},
            stage_seen={"beh1"},
            stage_seen_fps={("shell_tpl", "sh1", ("sig1", "sig2"))},
            balance_scores={"t0": 0.25, "t1": 0.30},
        )
        self.assertEqual(ckpt1["schema"], RELAY_STAGE_CHECKPOINT_SCHEMA)
        self.assertNotIn("harness", ckpt1["candidates"][0])

        # Wrong measurement or wrong incumbent rejected cleanly
        self.assertEqual(
            extract_relay_stage_checkpoints(
                [{"checkpoint": ckpt1}], generation=3, incumbent_digest="other", measurement="meas_v1"
            ),
            {},
        )
        self.assertEqual(
            extract_relay_stage_checkpoints(
                [{"checkpoint": ckpt1}], generation=3, incumbent_digest="inc_dig", measurement="meas_v2"
            ),
            {},
        )
        # Base measurement match allowed when allow_base_measurement=True
        matched = extract_relay_stage_checkpoints(
            [{"checkpoint": ckpt1}], generation=3, incumbent_digest="inc_dig",
            measurement="meas_v2", base_measurement="base_v1", allow_base_measurement=True,
        )
        self.assertEqual(list(matched.keys()), [1])
        restored = restore_relay_checkpoint_state(
            matched, total_stages=2, default_starting_digest="inc_dig", default_starting_label="incumbent",
            default_elites=[], beam_width=2,
        )
        self.assertEqual(restored["next_stage"], 2)
        self.assertFalse(restored["all_stages_complete"])
        self.assertEqual(restored["starting_digest"], "c1")
        self.assertEqual(restored["incumbent_baseline"]["t0"], 0.25)
        self.assertIn(("shell_tpl", "sh1", ("sig1", "sig2")), restored["stage_seen_fps"])

        # Out-of-order stray S2 without S1 does NOT skip S1!
        ckpt2 = {**ckpt1, "stage": 2, "plan_id": "p_s2"}
        restored_gap = restore_relay_checkpoint_state(
            {2: ckpt2}, total_stages=2, default_starting_digest="inc_dig", default_starting_label="incumbent",
            default_elites=[], beam_width=1,
        )
        self.assertEqual(restored_gap["next_stage"], 1)
        self.assertEqual(restored_gap["completed_stages"], [])

        # 2) End-to-end SQLite ledger preemption after S1 -> resume skips S1, runs ONLY S2;
        #    preemption after S2 -> resume skips BOTH S1 & S2 and promotes finalists directly!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            tasks = [synthetic_task(id=f"t{i}@1", dataset=f"d{i % 2}") for i in range(4)]
            suite = SimpleNamespace(
                id="s_ckpt", title="s_ckpt", train=[t.id for t in tasks], holdout=[], digest="sd_ckpt",
                gates=SuiteGates(min_delta=0.005, confidence=0.95, test="t"),
                tasks=lambda _: tasks,
            )
            inc_h = _write_harness(root / "inc", digest_id="inc", template_code="x = 0\n")
            c1_h = _write_harness(root / "c1", digest_id="c1", template_code="x = 1\n")
            c2_h = _write_harness(root / "c2", digest_id="c2", template_code="x = 2\n")
            harnesses = {"inc": inc_h, "c1": c1_h, "c2": c2_h}
            cfg = EvolveConfig(
                suite="s_ckpt", generations=3, candidates=1, repeats=2,
                relay_stages=2, evolver_minutes=40.0, minutes=10.0,
                deadline_unix=time.time() + 100.0,  # forces graceful checkpoint drain after Stage 1!
                holdout_verify_reserve_seconds=60.0,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo1 = Evolution(cfg, ledger_path)
            run_id = "evo:ckpt_e2e"
            with Ledger(ledger_path) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "seed": {"digest": "inc", "name": "seed", "behavior": behavior_digest(inc_h)},
                    "suite": {"digest": "sd_ckpt"},
                    "config": cfg.to_dict(),
                })
                ledger.append(run_id, "round_started", {
                    "generation": 1, "incumbent": "inc", "expert_until": 5,
                    "guidance": {t.id: "g" for t in tasks},
                })

            planned_stages: list[int] = []

            def make_plan_stage(evo_inst: Evolution):
                def fake_plan(rid, gen, stage, total_stages, inc, starting, starting_label, st, snap, meas,
                              comp_stages, extra_arch, st_seen, **kw):
                    planned_stages.append(stage)
                    cand_h = c1_h if stage == 1 else c2_h
                    st_tasks = tasks[:2] if stage == 1 else tasks[2:]
                    st_found = [{
                        "name": f"r{stage}a", "label": f"g1r{stage}a", "digest": cand_h.digest,
                        "behavior": behavior_digest(cand_h), "harness": cand_h, "template_only": True,
                        "summary": f"stage {stage}",
                    }]
                    pid = f"plan_s{stage}"
                    evo_inst._log(rid, "relay_stage_planned", {
                        "generation": gen, "stage": stage, "total_stages": total_stages,
                        "plan_id": pid, "measurement": meas, "tasks": [t.id for t in st_tasks],
                        "candidates": [{k: v for k, v in item.items() if k != "harness"} for item in st_found],
                    })
                    return pid, st_tasks, st_found
                return fake_plan

            def fake_relay_eps(rid, gen, stage, st_found, inc, st_tasks, need_inc, snap, pid):
                out = []
                for t in st_tasks:
                    out.append({
                        "episode": f"ep:s{stage}:inc:{t.id}", "task": t.id, "harness": inc.digest,
                        "role": "incumbent", "candidate": None, "replicate": 0, "status": "finished",
                        "score": 0.20, "predictions": "p.npz", "score_status": "ok",
                    })
                    for item in st_found:
                        out.append({
                            "episode": f"ep:s{stage}:{item['name']}:{t.id}", "task": t.id, "harness": item["digest"],
                            "role": "candidate", "candidate": item["name"], "replicate": 0, "status": "finished",
                            "score": 0.24 if stage == 1 else 0.26, "predictions": "p.npz", "score_status": "ok",
                        })
                return out

            snap = Snapshot(5, {t.id: "g" for t in tasks})
            # Attempt 1: completes Stage 1, persists checkpoint to SQLite, then drains cleanly before deadline!
            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch.object(evo1, "_measurement", return_value="meas_ckpt"),
                patch.object(evo1, "_base_measurement", return_value=None),
                patch.object(evo1, "_orchestration_digest", return_value="orch1"),
                patch.object(evo1, "_plan_relay_stage", side_effect=make_plan_stage(evo1)),
                patch.object(evo1, "_relay_episodes", side_effect=fake_relay_eps),
                patch.object(evo1, "_prefetch_round_v2_metadata", return_value={}),
            ):
                v = evo1.view(run_id)
                with self.assertRaises(RunStopped):
                    evo1._relay_propose(run_id, 1, inc_h, v, evo1.state(v), snap, "meas_ckpt")
            self.assertEqual(planned_stages, [1])
            self.assertEqual(evo1.stop_reason, "deadline_relay_checkpoint")

            # Attempt 2 (new VM / new Evolution instance, plenty of time): skips Stage 1, runs ONLY Stage 2!
            cfg2 = replace(cfg, deadline_unix=None)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo2 = Evolution(cfg2, ledger_path)
            planned_stages.clear()
            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch.object(evo2, "_measurement", return_value="meas_ckpt"),
                patch.object(evo2, "_base_measurement", return_value=None),
                patch.object(evo2, "_orchestration_digest", return_value="orch1"),
                patch.object(evo2, "_plan_relay_stage", side_effect=make_plan_stage(evo2)),
                patch.object(evo2, "_relay_episodes", side_effect=fake_relay_eps),
                patch.object(evo2, "_prefetch_round_v2_metadata", return_value={}),
            ):
                v2 = evo2.view(run_id)
                finalists = evo2._relay_propose(run_id, 1, inc_h, v2, evo2.state(v2), snap, "meas_ckpt")
            self.assertEqual(planned_stages, [2], "Resume after S1 checkpoint MUST skip S1 and run ONLY S2!")
            self.assertEqual(len(finalists), 1)
            self.assertIn(finalists[0]["digest"], {"c1", "c2"})

            # Attempt 3 (preemption right after S2 finished before round_planned): skips BOTH S1 & S2!
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo3 = Evolution(cfg2, ledger_path)
            planned_stages.clear()
            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch.object(evo3, "_measurement", return_value="meas_ckpt"),
                patch.object(evo3, "_base_measurement", return_value=None),
                patch.object(evo3, "_orchestration_digest", return_value="orch1"),
                patch.object(evo3, "_plan_relay_stage", side_effect=make_plan_stage(evo3)),
                patch.object(evo3, "_relay_episodes", side_effect=fake_relay_eps),
                patch.object(evo3, "_prefetch_round_v2_metadata", return_value={}),
            ):
                v3 = evo3.view(run_id)
                finalists3 = evo3._relay_propose(run_id, 1, inc_h, v3, evo3.state(v3), snap, "meas_ckpt")
            self.assertEqual(planned_stages, [], "Resume after S2 checkpoint MUST skip BOTH S1 & S2!")
            self.assertEqual(len(finalists3), 1)


if __name__ == "__main__":
    unittest.main()
