"""V32 WS-3 regression tests for evaluation gates/suite and evolution loop/relay/lifecycle/verify.

Covers all 10 WS-3 fixes:
1. O1 / E2: TaskPair.incumbent_active_control_pass_rate, unified compare_suite() diagnostics
   (with _RATE_EPS & error precedence), elimination of loop.py dual-gate contradiction, and
   verify._compare active-control non-regression.
2. O2: screen_jitter_tol applied cleanly to required_ac_rate, req_group_ac_rates, and
   explicit_group_floor in mode="screen" (clamped at min(0.50, unjittered)) while outer/relay/
   bootstrap stay strictly unjittered.
3. E3: Strict-dominance monotonicity in compare_suite() on K<=7 deterministic suites and
   consistent regressed_groups enforcement.
4. O3: select_finalists() & loop._promote_relay_finalists() per-subset incumbent probe
   calibration preserving stronger Stage-1 winners.
5. O4: Warm-start champion Gen-0 template_attribution checked in _incumbent_is_naive_template
   and _incumbent_local_score before digest fallback.
6. O5 (part 2): _run_incumbent_voi_probe prefetches probes via _prefetch_round_v2_metadata so
   probes_healthy actively gates positive_voi.
7. O8 & O9 (loop side): _candidate_fp_keys emits ("tpl_only", sig) for trivial_doc_edit in
   fast_track_mode; bootstrap graduation candidate_proposed persists template_sig,
   template_digest, and non_template_shell_digest.
8. O12: ModelHealth.record_probe("ok") respects RECOVERY_REQUIRED_PROBES=2 hysteresis while
   down; ServiceGate.confirm() is single-flight; wait_for_recovery() wakes promptly with
   ServiceDown once the sole ServiceGate gives up.
9. O18: verify_sealed per-task scale parity & seed pairing for hybrid fast-track-train +
   episode-holdout runs; verify_holdout retries/filters provider_starved & tool_loop_aborted
   via classify_episode_outcome().infra_valid; verify_holdout forwards
   incumbent_is_naive_template and respects non_blocking skipped_unavailable probes.
10. O19 (loop side): _holdout_verify_reserve_seconds returns 0.0 when auto_verify_on_finish=False.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.evaluation.gates import (
    AUTO_MIN_GROUP_PROBE_FLOOR,
    GatePolicy,
    evaluate_candidate_gates,
)
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.suite import (
    TaskPair,
    compare_suite,
)
from ecogym.evolution import lifecycle, relay, verify
from ecogym.evolution.lifecycle import (
    RECOVERY_REQUIRED_PROBES,
    ModelHealth,
    ServiceDown,
    ServiceGate,
)
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    State,
    _candidate_fp_keys,
)
from ecogym.harness import Harness
from ecogym.harness import resolve as resolve_harness
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _eval_with_skill(stage, skill: float, *, name: str, block_jitter_sd: float = 0.0, seed: int = 0) -> Evaluation:
    """Create a deterministic Evaluation with target skill (1 - err_scale) and optional per-block jitter."""

    err = stage.observed - stage.baseline
    if block_jitter_sd <= 0.0:
        predicted = stage.observed - float(1.0 - skill) * err
    else:
        rng = np.random.default_rng(seed)
        blocks = np.unique(stage.blocks)
        jitter = rng.normal(0.0, block_jitter_sd, size=blocks.size)
        jitter = jitter - jitter.mean()
        scale_per_origin = np.ones(stage.size, dtype=float) * float(1.0 - skill)
        for bid, j in zip(blocks, jitter, strict=True):
            scale_per_origin[stage.blocks == bid] = max(0.01, float(1.0 - skill) - float(j))
        predicted = stage.observed - scale_per_origin[None, :] * err
    missing = np.zeros(len(stage.cells), dtype=np.int64)
    return Evaluation(Genome(name), stage, predicted, missing)


def _fake_harness(dig: str) -> SimpleNamespace:
    return SimpleNamespace(
        digest=dig,
        name=dig,
        root=None,
        agent=SimpleNamespace(model="test/model", reasoning_effort=None),
    )


def _make_ep(
    episode: str,
    task: str,
    score: float,
    *,
    harness: str = "h0",
    role: str = "incumbent",
    candidate: str | None = None,
    fast_track: bool = False,
    probes: dict | None = None,
    diagnostics: dict | None = None,
    scored_start: bool = False,
) -> dict:
    rec: dict = {
        "episode": episode,
        "task": task,
        "harness": harness,
        "role": role,
        "candidate": candidate,
        "status": "finished",
        "score": score,
        "score_status": "ok",
        "score_rejudged": False,
        "fast_track": fast_track,
        "scored_start": scored_start,
        "predictions": f"/tmp/{episode}.npz",
    }
    if probes is not None:
        rec["probes"] = probes
    if diagnostics is not None:
        rec["diagnostics"] = diagnostics
    return rec


def _make_stored_harness(tmp_path: Path, name: str, marker: str) -> tuple[Harness, str]:
    from ecogym.episodes.tools import snapshot

    seed_h = resolve_harness("seed")
    dst = tmp_path / name
    shutil.copytree(seed_h.root, dst)
    pred = dst / "template" / "predictor.py"
    pred.write_text(pred.read_text(encoding="utf-8") + f"\n# {marker}\n", encoding="utf-8")
    h = Harness.load(dst)
    stored_dir = tmp_path / "harnesses" / h.digest
    if not stored_dir.exists():
        shutil.copytree(dst, stored_dir)
    tpl_dig = snapshot(stored_dir / "template", tmp_path / f"snap-{name}")
    return Harness.load(stored_dir), tpl_dig


# ---------------------------------------------------------------------------
# 1. O1 / E2: TaskPair.incumbent_active_control_pass_rate & Unified Diagnostics
# ---------------------------------------------------------------------------


class TestO1E2ActiveControlAndUnifiedDiagnostics(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = synthetic_frame(days=25, seed=11)
        self.tasks = [
            synthetic_task(id="g1:t0@1", dataset="g1"),
            synthetic_task(id="g1:t1@1", dataset="g1"),
            synthetic_task(id="g2:t2@1", dataset="g2"),
            synthetic_task(id="g2:t3@1", dataset="g2"),
        ]
        self.stages = [synthetic_bench(t, frame=self.frame).stage("model_selection") for t in self.tasks]
        self.gates = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            task_cap=0.03,
            resamples=200,
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            max_diagnostic_violation_rate=0.05,
        )

    def test_loop_round_adopts_improving_low_ac_group_without_dual_gate_contradiction(self) -> None:
        """O1/E2: Non-naive incumbent g2 ac=0.35 -> candidate improves to ac=0.45 MUST adopt cleanly."""

        bench = synthetic_bench(frame=self.frame)
        stage = bench.stage("model_selection")
        probe_decl = (SimpleNamespace(name="p0"),)
        tasks = [
            SimpleNamespace(id="g1:t0@1", dataset="g1", probes=probe_decl, diagnostics=()),
            SimpleNamespace(id="g1:t1@1", dataset="g1", probes=probe_decl, diagnostics=()),
            SimpleNamespace(id="g2:t2@1", dataset="g2", probes=probe_decl, diagnostics=()),
            SimpleNamespace(id="g2:t3@1", dataset="g2", probes=probe_decl, diagnostics=()),
        ]
        suite = SimpleNamespace(
            id="s_o1",
            title="s_o1",
            train=[t.id for t in tasks],
            holdout=[],
            digest="sd_o1",
            gates=SuiteGates(
                min_delta=0.005,
                task_cap=0.03,
                resamples=200,
                require_probes=True,
                min_probe_pass_rate=0.70,
                probe_regression_tol=0.02,
            ),
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="s_o1",
                generations=5,
                candidates=1,
                repeats=1,
                template_fast_track=True,
                auto_fast_track=False,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {t.id: bench for t in tasks}
            run_id = "evo:o1_e2e"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": suite.train, "digest": suite.digest},
                    "seed": {"digest": "seed_dig", "behavior": "b_seed", "name": "seed"},
                })
            inc_h = _fake_harness("inc_dig")
            cand_h = _fake_harness("cand_dig")

            def _fake_ft(_rid, _gen, jobs, _snap, _pid, **kw):
                out = []
                for h_obj, role, cname in jobs:
                    for t in (kw.get("tasks") or tasks):
                        eid = f"fast:{role}:{cname or 'inc'}:{t.id}"
                        sc = 0.35 if role == "candidate" else 0.30
                        evo._evaluations[eid] = _eval_with_skill(stage, sc, name=eid)
                        if t.dataset == "g1":
                            prb = {
                                "probe_pass_rate": 0.90,
                                "probe_passed": False,
                                "probe_status": "failed",
                                "active_control_pass_rate": 0.85,
                                "active_control_total": 10,
                            }
                        else:
                            # g2 incumbent ac=0.35 -> candidate improves BOTH overall (0.60->0.68) AND ac (0.35->0.45)!
                            prb = {
                                "probe_pass_rate": 0.68 if role == "candidate" else 0.60,
                                "probe_passed": False,
                                "probe_status": "failed",
                                "active_control_pass_rate": 0.45 if role == "candidate" else 0.35,
                                "active_control_total": 10,
                            }
                        out.append(_make_ep(
                            eid, t.id, sc, harness=h_obj.digest, role=role, candidate=cname,
                            fast_track=True, probes=prb,
                        ))
                return out

            view = {"seed": {"digest": "seed_dig", "name": "seed"}, "incumbent": "inc_dig", "rounds": []}
            with (
                patch("ecogym.evolution.loop.resolve", return_value=inc_h),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"b_{h.digest}"),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_measurement", return_value="m_o1"),
                patch.object(evo, "_base_measurement", return_value=None),
                patch.object(evo, "_orchestration_digest", return_value="o_o1"),
                patch.object(evo, "_propose", return_value=[{
                    "name": "a", "digest": "cand_dig", "harness": cand_h, "template_only": True,
                }]),
                patch.object(evo, "_fast_track_templates", side_effect=_fake_ft),
                patch.object(evo, "_record_round_playbook", return_value=None),
            ):
                evo._round(run_id, view, State(1, "inc_dig", set(), ()))

            with Ledger(lp) as ledger:
                comp = ledger.events(run_id, "candidate_compared")
                adop = ledger.events(run_id, "harness_adopted")
            self.assertEqual(len(comp), 1)
            dec = comp[0].body["decision"]
            self.assertTrue(dec["adopted"], dec)
            self.assertAlmostEqual(dec["incumbent_active_control_pass_rate"], 0.60, places=4)
            self.assertAlmostEqual(dec["required_group_active_control_pass_rates"]["g2"], 0.33, places=4)
            self.assertAlmostEqual(dec["group_active_control_pass_rates"]["g2"], 0.45, places=4)
            self.assertEqual(len(adop), 1)

    def test_verify_compare_enforces_incumbent_active_control_non_regression_and_improvement(self) -> None:
        """O1/E2: verify._compare blocks 0.90->0.65 AC collapse and allows 0.30->0.45 double improvement."""

        task = SimpleNamespace(
            id="v.t1@1", dataset="v_ds", probes=(SimpleNamespace(name="p0"),), diagnostics=()
        )
        ev_seed = _eval_with_skill(self.stages[0], 0.25, name="seed")
        ev_final = _eval_with_skill(self.stages[0], 0.40, name="final")
        evals = {"final": {task.id: (ev_final,)}, "seed": {task.id: (ev_seed,)}}
        gates = SuiteGates(
            min_delta=0.005, resamples=200, require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02
        )

        # Case 1: Active-control collapses 0.90 -> 0.65 (-25pp) while overall probes hold at 0.80 -> MUST REJECT!
        with patch.object(verify, "task_spec", return_value=task):
            dec_collapse = verify._compare(
                evals,
                gates,
                "ver-ac-collapse",
                probes_by_version={
                    "seed": {task.id: {
                        "probe_pass_rate": 0.80, "probe_status": "failed",
                        "active_control_pass_rate": 0.90, "active_control_total": 10,
                    }},
                    "final": {task.id: {
                        "probe_pass_rate": 0.80, "probe_status": "failed",
                        "active_control_pass_rate": 0.65, "active_control_total": 10,
                    }},
                },
            )
        assert dec_collapse is not None
        self.assertFalse(dec_collapse["adopted"], dec_collapse)
        self.assertIn("probe_gate_failed", dec_collapse["reason"])
        self.assertAlmostEqual(dec_collapse["incumbent_active_control_pass_rate"], 0.90, places=4)
        self.assertAlmostEqual(dec_collapse["required_active_control_pass_rate"], 0.88, places=4)

        # Case 2: Low-AC incumbent 0.30 -> candidate improves overall (0.72->0.75) AND AC (0.30->0.45) -> MUST ADOPT!
        with patch.object(verify, "task_spec", return_value=task):
            dec_improve = verify._compare(
                evals,
                gates,
                "ver-ac-improve",
                probes_by_version={
                    "seed": {task.id: {
                        "probe_pass_rate": 0.72, "probe_status": "failed",
                        "active_control_pass_rate": 0.30, "active_control_total": 10,
                    }},
                    "final": {task.id: {
                        "probe_pass_rate": 0.75, "probe_status": "failed",
                        "active_control_pass_rate": 0.45, "active_control_total": 10,
                    }},
                },
            )
        assert dec_improve is not None
        self.assertTrue(dec_improve["adopted"], dec_improve)
        self.assertAlmostEqual(dec_improve["required_active_control_pass_rate"], 0.28, places=4)

    def test_compare_suite_delegates_diagnostics_with_rate_eps_and_error_precedence(self) -> None:
        """E2: compare_suite respects _RATE_EPS on diagnostic cap and puts error status before violation rate."""

        pairs_eps = [
            TaskPair(
                task=t.id,
                candidate=(_eval_with_skill(st, 0.40, name=f"c_{i}"),),
                incumbent=(_eval_with_skill(st, 0.25, name=f"i_{i}"),),
                group=t.dataset,
                probe_passed=True,
                probe_pass_rate=0.90,
                probe_status="passed",
                incumbent_probe_pass_rate=0.90,
                active_control_pass_rate=0.90,
                active_control_total=10,
                incumbent_active_control_pass_rate=0.90,
                diagnostic_violation_rate=0.05 + 1e-12,
                diagnostic_status="ok",
            )
            for i, (t, st) in enumerate(zip(self.tasks, self.stages, strict=True))
        ]
        dec_eps = compare_suite(pairs_eps, self.gates, "diag-eps", deterministic=True)
        self.assertTrue(dec_eps.adopted, dec_eps)
        self.assertEqual(dec_eps.diagnostic_violations, {})

        pairs_err = [
            TaskPair(
                task=t.id,
                candidate=(_eval_with_skill(st, 0.40, name=f"ce_{i}"),),
                incumbent=(_eval_with_skill(st, 0.25, name=f"ie_{i}"),),
                group=t.dataset,
                probe_passed=True,
                probe_pass_rate=0.90,
                probe_status="passed",
                incumbent_probe_pass_rate=0.90,
                active_control_pass_rate=0.90,
                active_control_total=10,
                incumbent_active_control_pass_rate=0.90,
                diagnostic_violation_rate=0.25 if i == 0 else 0.0,
                diagnostic_status="error" if i == 0 else "ok",
            )
            for i, (t, st) in enumerate(zip(self.tasks, self.stages, strict=True))
        ]
        dec_err = compare_suite(pairs_err, self.gates, "diag-err", deterministic=True)
        self.assertFalse(dec_err.adopted)
        self.assertIn("diagnostic_gate_failed:", dec_err.reason)
        self.assertEqual(dec_err.diagnostic_errors.get(self.tasks[0].id), "error")
        self.assertEqual(dec_err.diagnostic_violations, {})


# ---------------------------------------------------------------------------
# 2. O2: screen_jitter_tol on Active-Control & Group Floors
# ---------------------------------------------------------------------------


class TestO2ScreenJitterOnACAndGroupFloors(unittest.TestCase):
    def test_screen_jitter_applies_to_ac_group_ac_and_explicit_group_floor_while_outer_stays_strict(self) -> None:
        policy = GatePolicy(
            require_probes=True,
            min_probe_pass_rate=0.85,
            min_group_probe_rate=0.75,
            probe_regression_tol=0.02,
            probe_ratchet_cap=0.90,
        )
        cand = {
            "t1": {
                "probe_pass_rate": 0.80,
                "probe_status": "failed",
                "active_control_pass_rate": 0.80,
                "active_control_total": 10,
            }
        }
        inc = {
            "t1": {
                "probe_pass_rate": 0.90,
                "probe_status": "failed",
                "active_control_pass_rate": 0.90,
                "active_control_total": 10,
            }
        }
        groups = {"t1": "g1"}

        # 1) mode="screen" with jitter=0.10: required overall=0.78, required_ac=0.78, group_ac=0.78 -> PASSES!
        v_screen = evaluate_candidate_gates(
            cand, None, policy, task_groups=groups, incumbent_probes=inc,
            mode="screen", screen_jitter_tol=0.10,
        )
        self.assertTrue(v_screen.ok, v_screen)
        self.assertAlmostEqual(v_screen.required_probe_pass_rate or 0.0, 0.78, places=4)
        self.assertAlmostEqual(v_screen.required_active_control_pass_rate or 0.0, 0.78, places=4)
        self.assertAlmostEqual(v_screen.required_group_active_control_pass_rates["g1"], 0.78, places=4)
        self.assertAlmostEqual(v_screen.required_group_probe_pass_rates["g1"], 0.65, places=4)

        # 2) mode="outer" / "relay" / "bootstrap" stay strictly unjittered (0.80 < 0.88 -> BLOCKED!)
        for strict_mode in ("outer", "relay"):
            v_strict = evaluate_candidate_gates(
                cand, None, policy, task_groups=groups, incumbent_probes=inc,
                mode=strict_mode, screen_jitter_tol=0.10,
            )
            self.assertFalse(v_strict.ok, strict_mode)
            self.assertAlmostEqual(v_strict.required_active_control_pass_rate or 0.0, 0.88, places=4)
            self.assertAlmostEqual(v_strict.required_group_active_control_pass_rates["g1"], 0.88, places=4)
            self.assertAlmostEqual(v_strict.required_group_probe_pass_rates["g1"], 0.75, places=4)

        # 3) 0.20 active-control STILL hard-blocks in screen mode (floor clamped at AUTO_MIN_GROUP_PROBE_FLOOR=0.50)
        cand_low_ac = {
            "t1": {
                "probe_pass_rate": 0.80,
                "probe_status": "failed",
                "active_control_pass_rate": 0.20,
                "active_control_total": 10,
            }
        }
        v_block = evaluate_candidate_gates(
            cand_low_ac, None, policy, task_groups=groups, incumbent_probes=inc,
            mode="screen", screen_jitter_tol=0.10,
        )
        self.assertFalse(v_block.ok)
        self.assertTrue(any("probe_active_control_regression" in b for b in v_block.blockers))

        # 4) Low incumbent AC (0.35 -> unjittered 0.33 < 0.50) is NOT raised to 0.50 in screen mode!
        inc_low = {
            "t1": {
                "probe_pass_rate": 0.85,
                "probe_status": "failed",
                "active_control_pass_rate": 0.35,
                "active_control_total": 10,
            }
        }
        cand_match_low = {
            "t1": {
                "probe_pass_rate": 0.80,
                "probe_status": "failed",
                "active_control_pass_rate": 0.35,
                "active_control_total": 10,
            }
        }
        v_low_inc = evaluate_candidate_gates(
            cand_match_low, None, policy, task_groups=groups, incumbent_probes=inc_low,
            mode="screen", screen_jitter_tol=0.10,
        )
        self.assertTrue(v_low_inc.ok, v_low_inc)
        self.assertAlmostEqual(v_low_inc.required_active_control_pass_rate or 0.0, 0.33, places=4)
        self.assertLess(v_low_inc.required_active_control_pass_rate or 1.0, AUTO_MIN_GROUP_PROBE_FLOOR)


# ---------------------------------------------------------------------------
# 3. E3: Strict-Dominance Monotonicity in compare_suite() on K=4
# ---------------------------------------------------------------------------


class TestE3CompareSuiteStrictDominanceMonotonicity(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = synthetic_frame(days=30, seed=19)
        self.tasks = [
            synthetic_task(id="g1:t0@1", dataset="g1"),
            synthetic_task(id="g1:t1@1", dataset="g1"),
            synthetic_task(id="g2:t2@1", dataset="g2"),
            synthetic_task(id="g2:t3@1", dataset="g2"),
        ]
        self.stages = [synthetic_bench(t, frame=self.frame).stage("model_selection") for t in self.tasks]

    def _run_deltas(self, deltas: list[float], *, gates: SuiteGates | None = None, seed: str = "mono") -> object:
        eff_gates = gates or SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=400, test="t")
        pairs = [
            TaskPair(
                task=t.id,
                candidate=(_eval_with_skill(st, 0.20 + d, name=f"c_{i}"),),
                incumbent=(_eval_with_skill(st, 0.20, name=f"i_{i}"),),
                group=t.dataset,
            )
            for i, (t, st, d) in enumerate(zip(self.tasks, self.stages, deltas, strict=True))
        ]
        return compare_suite(pairs, eff_gates, seed, deterministic=True)

    def test_k4_no_monotonicity_inversion_across_min_delta_boundary(self) -> None:
        """E3: Increasing Task 0's gain on K=4 deterministic suite NEVER flips adopted=True -> False."""

        # Exact #89 repro pair: A has only 2/4 better -> MUST NOT adopt below min_delta while dominating B fails!
        dec_a = self._run_deltas([0.010, 0.009, -0.001, -0.001], seed="e3-a")
        dec_b = self._run_deltas([0.014, 0.009, -0.001, -0.001], seed="e3-b")
        self.assertEqual(dec_a.basis, "stratified_bootstrap")
        self.assertEqual(dec_b.basis, "stratified_bootstrap")
        self.assertFalse(dec_a.adopted, dec_a)
        self.assertFalse(dec_b.adopted, dec_b)

        # Broad 3/4 gain below min_delta adopts as pareto_improvement, and strictly dominating D also adopts!
        dec_c = self._run_deltas([0.004, 0.004, 0.004, -0.001], seed="e3-c")
        dec_d = self._run_deltas([0.016, 0.004, 0.004, -0.001], seed="e3-d")
        self.assertTrue(dec_c.adopted, dec_c)
        self.assertEqual(dec_c.reason, "pareto_improvement")
        self.assertTrue(dec_d.adopted, dec_d)
        self.assertEqual(dec_d.reason, "improved")

        # Monotonicity sweep on Task 0 across multiple base profiles
        base_profiles = [
            [0.004, 0.004, 0.004, -0.001],
            [0.008, 0.008, -0.001, -0.001],
            [0.006, 0.0, 0.0, 0.0],
            [0.003, 0.003, 0.0, 0.0],
        ]
        for p_idx, prof in enumerate(base_profiles):
            saw_adopted = False
            for bump in (0.0, 0.002, 0.006, 0.012, 0.025):
                deltas = [prof[0] + bump, *prof[1:]]
                dec = self._run_deltas(deltas, seed=f"sweep-{p_idx}")
                if saw_adopted:
                    self.assertTrue(
                        dec.adopted,
                        f"Strict-dominance monotonicity violated for profile={prof} bump={bump}: {dec}",
                    )
                if dec.adopted:
                    saw_adopted = True

    def test_regressed_groups_enforced_below_min_delta_plateau(self) -> None:
        """E3: regressed_groups blocks adoption even when delta <= min_delta on stratified_bootstrap."""

        tight_gates = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.0015, resamples=400, test="t")
        dec = self._run_deltas([0.009, 0.009, -0.0018, -0.0018], gates=tight_gates, seed="e3-grp")
        self.assertFalse(dec.adopted, dec)


# ---------------------------------------------------------------------------
# 4. O3: select_finalists() Per-Subset Incumbent Probe Calibration
# ---------------------------------------------------------------------------


class TestO3RelayFinalistSubsetProbeCalibration(unittest.TestCase):
    def test_select_finalists_preserves_stronger_stage1_winner_with_harder_probe_subset(self) -> None:
        """O3: Stage-1 r1a (+0.08, 0.78 vs inc 0.72) must NOT be killed by Stage-2's easier 0.92 inc bar."""

        stage_records = [
            {
                "stage": 1,
                "tasks": ["t1"],
                "candidates": [{"name": "r1a", "label": "g1r1a", "digest": "d_r1a", "behavior": "b_r1a"}],
                "episodes": [
                    _make_ep("ep:s1:inc", "t1", 0.20, harness="inc_d", role="incumbent",
                             probes={"probe_pass_rate": 0.72, "probe_status": "failed"}),
                    _make_ep("ep:s1:r1a", "t1", 0.28, harness="d_r1a", role="candidate", candidate="r1a",
                             probes={"probe_pass_rate": 0.78, "probe_status": "failed"}),
                ],
                "ranking": [{
                    "name": "r1a", "label": "g1r1a", "digest": "d_r1a", "behavior": "b_r1a",
                    "paired": 1, "better": 1, "total_tasks": 1, "mean_delta": 0.08, "beats_incumbent": True,
                    "task_deltas": [{"task": "t1", "candidate": 0.28, "incumbent": 0.20, "delta": 0.08}],
                }],
            },
            {
                "stage": 2,
                "tasks": ["t2"],
                "candidates": [{"name": "r2a", "label": "g1r2a", "digest": "d_r2a", "behavior": "b_r2a"}],
                "episodes": [
                    _make_ep("ep:s2:inc", "t2", 0.20, harness="inc_d", role="incumbent",
                             probes={"probe_pass_rate": 0.92, "probe_status": "failed"}),
                    _make_ep("ep:s2:r2a", "t2", 0.22, harness="d_r2a", role="candidate", candidate="r2a",
                             probes={"probe_pass_rate": 0.90, "probe_status": "failed"}),
                ],
                "ranking": [{
                    "name": "r2a", "label": "g1r2a", "digest": "d_r2a", "behavior": "b_r2a",
                    "paired": 1, "better": 1, "total_tasks": 1, "mean_delta": 0.02, "beats_incumbent": True,
                    "task_deltas": [{"task": "t2", "candidate": 0.22, "incumbent": 0.20, "delta": 0.02}],
                }],
            },
        ]

        # Even when full-suite 0.80 is passed, matched incumbent_probes calibrates each finalist on its own subset!
        finalists = relay.select_finalists(
            stage_records,
            limit=2,
            min_delta=0.005,
            task_cap=0.03,
            required_probe_pass_rate=0.80,
            incumbent_probes={"t1": 0.72, "t2": 0.92},
        )
        digs = [f["digest"] for f in finalists]
        self.assertEqual(digs, ["d_r1a", "d_r2a"], finalists)
        self.assertTrue(all(f["feasible"] for f in finalists))

        # Verify loop._promote_relay_finalists passes protocol floor (0.70) instead of full-suite bar (0.80)
        probe_decl = (SimpleNamespace(name="p0"),)
        tasks = [
            SimpleNamespace(id="t1", dataset="g1", probes=probe_decl, diagnostics=()),
            SimpleNamespace(id="t2", dataset="g2", probes=probe_decl, diagnostics=()),
        ]
        suite = SimpleNamespace(
            id="s_o3", title="s_o3", train=["t1", "t2"], holdout=[], digest="sd_o3",
            gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02),
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg = EvolveConfig(suite="s_o3", candidates=2)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, Path(tmp) / "l.sqlite3")
            captured: dict = {}

            def _spy_select(stages, **kw):
                captured.update(kw)
                return []

            view = {"seed": {"digest": "seed_d"}, "incumbent": "inc_d", "rounds": []}
            with patch("ecogym.evolution.loop.select_finalists", side_effect=_spy_select):
                evo._promote_relay_finalists("evo:o3", 1, _fake_harness("inc_d"), stage_records, view=view)
            self.assertAlmostEqual(captured["required_probe_pass_rate"], 0.70, places=4)
            self.assertEqual(set(captured["incumbent_probes"].keys()), {"t1", "t2"})


# ---------------------------------------------------------------------------
# 5. O4: Warm-Start Gen-0 Template Attribution in _incumbent_is_naive_template
# ---------------------------------------------------------------------------


class TestO4WarmStartNaiveClassification(unittest.TestCase):
    def test_warm_start_champion_with_gen0_template_attribution_is_not_naive(self) -> None:
        tasks = [synthetic_task(id="t0", dataset="d0")]
        suite = SimpleNamespace(
            id="s_o4", title="s_o4", train=["t0"], holdout=[], digest="sd_o4",
            gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70),
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(EvolveConfig(suite="s_o4"), Path(tmp) / "l.sqlite3")

            warm_view = {
                "seed": {"digest": "champ123"},  # no seed["smoke"]!
                "incumbent": "champ123",
                "rounds": [{
                    "generation": 0,
                    "finished": True,
                    "incumbent_after": "champ123",
                    "candidates": [],
                    "template_attribution": {
                        "arms": {
                            "incumbent": {
                                "harness": "champ123",
                                "tasks": {"t0": {"template": {"status": "ok", "score": 0.52}}},
                            }
                        }
                    },
                }],
            }
            self.assertFalse(evo._incumbent_is_naive_template(warm_view, incumbent_digest="champ123"))
            self.assertAlmostEqual(
                evo._incumbent_local_score(warm_view, _fake_harness("champ123")) or 0.0,
                0.52,
                places=4,
            )

            # Cold-start naive seed with Gen-0 template_attribution score 0.00 -> STILL naive (True)!
            cold_view = {
                "seed": {"digest": "seed000"},
                "incumbent": "seed000",
                "rounds": [{
                    "generation": 0,
                    "finished": True,
                    "incumbent_after": "seed000",
                    "candidates": [],
                    "template_attribution": {
                        "arms": {
                            "incumbent": {
                                "harness": "seed000",
                                "tasks": {"t0": {"template": {"status": "ok", "score": 0.00}}},
                            }
                        }
                    },
                }],
            }
            self.assertTrue(evo._incumbent_is_naive_template(cold_view, incumbent_digest="seed000"))
            cold_sc = evo._incumbent_local_score(cold_view, _fake_harness("seed000"))
            self.assertIsNotNone(cold_sc)
            assert cold_sc is not None
            self.assertAlmostEqual(cold_sc, 0.0, places=4)


# ---------------------------------------------------------------------------
# 6. O5 (part 2): _run_incumbent_voi_probe Prefetches Probes
# ---------------------------------------------------------------------------


class TestO5VoiProbePrefetch(unittest.TestCase):
    def test_voi_probe_prefetches_probes_and_gates_positive_voi(self) -> None:
        probe_decl = (SimpleNamespace(name="p0"),)
        task = SimpleNamespace(id="t0", dataset="d0", probes=probe_decl, diagnostics=())
        suite = SimpleNamespace(
            id="s_o5", title="s_o5", train=["t0"], holdout=[], digest="sd_o5",
            gates=SuiteGates(min_delta=0.005, require_probes=True, min_probe_pass_rate=0.70),
            tasks=lambda kind="train": [task] if kind == "train" else [],
        )
        for cand_probe_rate, expect_healthy in ((0.40, False), (0.90, True)):
            with tempfile.TemporaryDirectory() as tmp:
                lp = Path(tmp) / "l.sqlite3"
                with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                    evo = Evolution(EvolveConfig(suite="s_o5"), lp)
                evo.benches = {"t0": object()}
                inc = _fake_harness("inc_o5")
                prefetch_calls: list[dict] = []

                def _fake_prefetch(
                    run_id, gen, cands, entries,
                    _calls=prefetch_calls, _rate=cand_probe_rate, **kw,
                ):
                    _calls.append({"entries": len(entries), **kw})
                    for e in entries:
                        e["probes"] = {
                            "probe_status": "passed" if _rate >= 1.0 else "failed",
                            "probe_pass_rate": _rate,
                            "probe_passed": _rate >= 1.0,
                        }
                    return {}

                raw_ep = _make_ep("ep:voi:0", "t0", 0.35, harness="inc_o5", role="incumbent", scored_start=False)
                view = {
                    "rounds": [{
                        "generation": 0,
                        "finished": True,
                        "template_attribution": {
                            "arms": {
                                "incumbent": {
                                    "harness": "inc_o5",
                                    "tasks": {"t0": {"template": {"status": "ok", "score": 0.25}}},
                                }
                            }
                        },
                    }]
                }
                with (
                    patch.object(evo, "_recover_episodes", return_value=({}, {})),
                    patch.object(evo, "_run_episode_pool", return_value=[raw_ep]),
                    patch.object(evo, "_prefetch_round_v2_metadata", side_effect=_fake_prefetch),
                    patch.object(evo, "_log"),
                ):
                    rec = evo._run_incumbent_voi_probe(
                        "evo:o5", 2, inc, view, SimpleNamespace(), "m0", min_delta=0.005, reason="stall"
                    )
                assert rec is not None
                self.assertEqual(len(prefetch_calls), 1)
                self.assertTrue(prefetch_calls[0].get("include_incumbent_probes"))
                self.assertEqual(rec["probes_healthy"], expect_healthy, rec)
                self.assertEqual(rec["positive_voi"], expect_healthy, rec)
                self.assertEqual(rec["decision"], "full_agent" if expect_healthy else "fast_track")


# ---------------------------------------------------------------------------
# 7. O8 & O9 (loop side): trivial_doc_edit FP Keys & Bootstrap Graduation Digests
# ---------------------------------------------------------------------------


class TestO8O9DedupParityAndBootstrapGraduation(unittest.TestCase):
    def test_o8_trivial_doc_edit_emits_tpl_only_fp_key_in_fast_track_mode(self) -> None:
        c_tpl_only = {
            "template_sig": ["sig_abc"],
            "non_template_shell_digest": "shell_base",
            "template_only": True,
        }
        c_doc_1 = {
            "template_sig": ["sig_abc"],
            "non_template_shell_digest": "shell_doc_1",
            "template_only": False,
            "trivial_doc_edit": True,
        }
        c_doc_2 = {
            "template_sig": ["sig_abc"],
            "non_template_shell_digest": "shell_doc_2",
            "template_only": False,
            "trivial_doc_edit": True,
        }
        k_tpl = _candidate_fp_keys(c_tpl_only, template_only=True, fast_track_mode=True)
        k_d1 = _candidate_fp_keys(c_doc_1, template_only=False, fast_track_mode=True)
        k_d2 = _candidate_fp_keys(c_doc_2, template_only=False, fast_track_mode=True)
        self.assertIn(("tpl_only", ("sig_abc",)), k_d1)
        self.assertTrue(k_tpl & k_d1)
        self.assertTrue(k_d1 & k_d2)

        # Outside fast_track_mode, distinct shells do NOT emit ("tpl_only", ...)
        k_agent_1 = _candidate_fp_keys(c_doc_1, template_only=False, fast_track_mode=False)
        k_agent_2 = _candidate_fp_keys(c_doc_2, template_only=False, fast_track_mode=False)
        self.assertFalse(k_agent_1 & k_agent_2)

    def test_o9_bootstrap_graduation_persists_template_sig_and_digests(self) -> None:
        task = synthetic_task(id="t0", dataset="d0")
        suite = SimpleNamespace(
            id="s_o9", title="s_o9", train=["t0"], holdout=[], digest="sd_o9",
            gates=SuiteGates(), tasks=lambda kind="train": [task] if kind == "train" else [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lp = tmp_path / "l.sqlite3"
            grad_h, _ = _make_stored_harness(tmp_path, "grad", "boot-grad")
            inc_h, _ = _make_stored_harness(tmp_path, "inc", "inc-seed")
            cfg = EvolveConfig(suite="s_o9", generations=3, candidates=1, repeats=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            run_id = "evo:o9"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": suite.train, "digest": suite.digest},
                    "seed": {"digest": inc_h.digest, "behavior": "b_inc", "name": "seed"},
                })
            grad_cand = {
                "digest": grad_h.digest,
                "harness": grad_h,
                "label": "boot_g1a",
                "step": 1,
                "det_score": 0.31,
                "template_sig": ["pred_fp_1", "pred_fp_2"],
                "template_digest": "tpl_dig_xyz",
                "non_template_shell_digest": "shell_dig_xyz",
            }
            view = {"seed": {"digest": inc_h.digest}, "incumbent": inc_h.digest, "rounds": []}
            with (
                patch("ecogym.evolution.loop.resolve", return_value=inc_h),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_measurement", return_value="m_o9"),
                patch.object(evo, "_base_measurement", return_value=None),
                patch.object(evo, "_orchestration_digest", return_value="o_o9"),
                patch.object(evo, "_episodes", side_effect=RuntimeError("stop_after_plan")),
                self.assertRaisesRegex(RuntimeError, "stop_after_plan"),
            ):
                evo._round(run_id, view, State(1, inc_h.digest, set(), ()), graduated_candidate=grad_cand)

            with Ledger(lp) as ledger:
                proposed = ledger.events(run_id, "candidate_proposed")
            self.assertEqual(len(proposed), 1)
            body = proposed[0].body
            self.assertEqual(body.get("template_sig"), ["pred_fp_1", "pred_fp_2"])
            self.assertEqual(body.get("template_digest"), "tpl_dig_xyz")
            self.assertEqual(body.get("non_template_shell_digest"), "shell_dig_xyz")


# ---------------------------------------------------------------------------
# 8. O12: lifecycle.py Hysteresis, Single-Flight confirm(), & Gave-Up Wakeup
# ---------------------------------------------------------------------------


class TestO12LifecycleCircuitBreaker(unittest.TestCase):
    def test_record_probe_ok_respects_recovery_required_probes_hysteresis(self) -> None:
        self.assertEqual(RECOVERY_REQUIRED_PROBES, 2)
        health = ModelHealth("v32test/o12-hyst")
        health.mark_down("503")
        self.assertFalse(health.is_up)

        # 1st ok probe while down -> recovering, NOT up yet!
        health.record_probe("ok", "200 #1")
        self.assertFalse(health.is_up)
        self.assertEqual(health.status, "recovering")
        self.assertEqual(health.consecutive_ok_probes, 1)

        # 2nd consecutive ok probe -> lifts circuit breaker!
        health.record_probe("ok", "200 #2")
        self.assertTrue(health.is_up)
        self.assertEqual(health.status, "ok")
        self.assertEqual(health.consecutive_ok_probes, 0)

    def test_confirm_is_single_flight_under_concurrent_callers(self) -> None:
        health = ModelHealth("v32test/o12-singleflight")
        gate = ServiceGate("v32test/o12-singleflight", 30.0, lambda _k, _b: None, health=health)
        calls = {"n": 0}
        entered = threading.Event()

        def _slow_down(_ref: str) -> tuple[str, str]:
            calls["n"] += 1
            entered.set()
            time.sleep(0.08)
            return ("down", "503")

        results: list[bool] = []
        barrier = threading.Barrier(6)

        def _worker() -> None:
            barrier.wait()
            results.append(gate.confirm("503"))

        with patch("ecogym.evolution.lifecycle.providers.answers", side_effect=_slow_down):
            threads = [threading.Thread(target=_worker) for _ in range(6)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=5.0)
        self.assertEqual(calls["n"], 1)
        self.assertEqual(results, [True] * 6)
        self.assertFalse(health.is_up)

    def test_wait_for_recovery_raises_service_down_when_sole_gate_gives_up(self) -> None:
        health = ModelHealth("v32test/o12-gaveup")
        gate = ServiceGate("v32test/o12-gaveup", 5.0, lambda _k, _b: None, health=health)
        health.mark_down("503")
        gate._gave_up = ("model gave no reply", True)
        self.assertIsNone(health._active_gate())

        t0 = time.monotonic()
        with self.assertRaises(ServiceDown) as caught:
            health.wait_for_recovery(threading.Event())
        self.assertLess(time.monotonic() - t0, 0.5)
        self.assertTrue(caught.exception.outage)

        # Also verify giving up mid-wait unblocks cleanly via note_gate_gave_up
        health2 = ModelHealth("v32test/o12-gaveup-mid")
        gate2 = ServiceGate("v32test/o12-gaveup-mid", 0.05, lambda _k, _b: None, health=health2)
        with (
            patch.object(lifecycle, "PROBE_EVERY", 0.02),
            patch("ecogym.evolution.lifecycle.providers.answers", return_value=("down", "503")),
        ):
            gate2.confirm("503")
            t1 = time.monotonic()
            with self.assertRaises(ServiceDown):
                health2.wait_for_recovery(threading.Event())
            self.assertLess(time.monotonic() - t1, 1.0)


# ---------------------------------------------------------------------------
# 9. O18: verify_sealed Hybrid Paired Scope & verify_holdout infra_valid Retry
# ---------------------------------------------------------------------------


class TestO18VerifySealedHybridAndHoldoutInfraValid(unittest.TestCase):
    def test_verify_sealed_allows_paired_hybrid_fast_track_train_and_episode_holdout(self) -> None:
        """O18: Fast-track train (paired template_direct) + episode holdout succeeds without allow_mixed_scope."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            run_id = "evo:o18-hybrid"
            seed_h, _ = _make_stored_harness(root, "seed_h", "seed-marker")
            final_h, final_tpl_dig = _make_stored_harness(root, "final_h", "final-marker")
            cfg = EvolveConfig(suite="demo-hybrid", model="deepseek-v4-flash", minutes=8, tokens=3000)
            train_task = synthetic_task(id="tr:a@1", dataset="tr_ds")
            hold_task = synthetic_task(id="ho:b@1", dataset="ho_ds")
            suite = SimpleNamespace(
                id="demo-hybrid",
                digest="suite-hybrid",
                gates=SuiteGates(min_delta=0.005, resamples=200),
                tasks=lambda side: [train_task] if side == "train" else [hold_task],
            )
            harnesses = {seed_h.digest: seed_h, final_h.digest: final_h}

            def _record_ep(db: Ledger, ep_id: str, h_dig: str, task_id: str, role: str) -> dict:
                (root / f"{ep_id}.npz").write_bytes(b"npz")
                db.append(ep_id, "episode_started", {
                    "task_id": task_id,
                    "harness": {"digest": h_dig},
                    "model": "deepseek-v4-flash",
                    "minutes": 8.0,
                    "tokens": 3000,
                    "local_selection": cfg.local_selection,
                    "context": {"role": role},
                })
                db.append(ep_id, "episode_scored", {
                    "digest": f"{ep_id}-prog",
                    "score": 0.30,
                    "interval": None,
                    "predictions": f"{ep_id}.npz",
                    "judge_protocol": verify.JUDGE_PROTOCOL,
                })
                db.append(ep_id, "episode_finished", {"status": "finished", "trajectory": {"dir": str(root)}})
                return {"episode": ep_id, "task": task_id, "harness": h_dig, "status": "finished",
                        "predictions": str(root / f"{ep_id}.npz")}

            with Ledger(ledger_path) as db:
                db.append(run_id, "evolve_started", {
                    "seed": {"digest": seed_h.digest},
                    "suite": {"digest": "suite-hybrid"},
                    "config": cfg.to_dict(),
                })
                # Gen 0: agent episodes on train for seed
                ep_s0 = _record_ep(db, "ep:s0", seed_h.digest, train_task.id, "incumbent")
                ep_s1 = _record_ep(db, "ep:s1", seed_h.digest, train_task.id, "incumbent")
                db.append(run_id, "round_started", {"generation": 0, "incumbent": seed_h.digest})
                db.append(run_id, "episodes_finished", {"episodes": [ep_s0, ep_s1]})
                db.append(run_id, "round_finished", {"generation": 0, "incumbent": seed_h.digest})
                # Gen 1: pure fast-track adoption for final_h
                db.append(run_id, "round_started", {"generation": 1, "incumbent": seed_h.digest})
                db.append(run_id, "candidate_proposed", {"generation": 1, "name": "a", "digest": final_h.digest})
                db.append(run_id, "round_planned", {"id": "p1", "fast_track": True})
                db.append(run_id, "episodes_finished", {"episodes": [
                    {"episode": "fast:inc", "task": train_task.id, "harness": seed_h.digest, "role": "incumbent",
                     "status": "finished", "score": 0.15, "fast_track": True},
                    {"episode": "fast:fin", "task": train_task.id, "harness": final_h.digest, "role": "candidate",
                     "candidate": "a", "status": "finished", "score": 0.28, "fast_track": True,
                     "program_digest": final_tpl_dig},
                ]})
                db.append(run_id, "harness_adopted", {"generation": 1, "name": "a", "digest": final_h.digest,
                                                      "delta": 0.13})
                db.append(run_id, "round_finished", {"generation": 1, "incumbent": final_h.digest, "adopted": "a"})
                db.append(run_id, "evolve_finished", {"final": final_h.digest})
                # Holdout episodes for BOTH seed and final
                ho_seed = _record_ep(db, "ep:ho:seed", seed_h.digest, hold_task.id, verify.HOLDOUT)
                ho_final = _record_ep(db, "ep:ho:final", final_h.digest, hold_task.id, verify.HOLDOUT)
                db.append(run_id, "holdout_verified", {
                    "tasks": [hold_task.id],
                    "versions": {
                        "seed": {"digest": seed_h.digest, "episodes": {hold_task.id: ho_seed}},
                        "final": {"digest": final_h.digest, "episodes": {hold_task.id: ho_final}},
                    },
                    "complete": True,
                })

            bench = synthetic_bench()
            fake_results = {
                "seed": {
                    train_task.id: {"score": 0.15, "status": "ok", "mode": verify.TEMPLATE_DIRECT},
                    hold_task.id: {"score": 0.18, "status": "ok"},
                },
                "final": {
                    train_task.id: {"score": 0.28, "status": "ok", "mode": verify.TEMPLATE_DIRECT},
                    hold_task.id: {"score": 0.30, "status": "ok"},
                },
            }
            fake_evals = {
                "seed": {train_task.id: (object(),), hold_task.id: (object(),)},
                "final": {train_task.id: (object(),), hold_task.id: (object(),)},
            }
            with (
                patch.object(verify, "ecogym_home", return_value=root),
                patch.object(verify, "scratch_root", return_value=root),
                patch.object(verify, "suite_spec", return_value=suite),
                patch.object(verify, "resolve_harness", side_effect=harnesses.get),
                patch.object(verify, "_key_bench", return_value=bench),
                patch.object(verify, "_audit_version_artifacts", return_value=[]),
                patch.object(verify, "_seal_locked", return_value=(fake_results, fake_evals, [])),
                patch.object(verify, "_compare", return_value={"adopted": True, "delta": 0.12}),
            ):
                with Ledger(ledger_path) as db:
                    looks, missing = verify.sealed_plan(db, verify.fold(db.events(run_id)), suite, "validation")
                self.assertEqual(missing, [])
                modes = {(lk.label, lk.task): lk.mode for lk in looks}
                self.assertEqual(modes[("seed", train_task.id)], verify.TEMPLATE_DIRECT)
                self.assertEqual(modes[("final", train_task.id)], verify.TEMPLATE_DIRECT)
                self.assertEqual(modes[("seed", hold_task.id)], "episodes")
                self.assertEqual(modes[("final", hold_task.id)], "episodes")

                # MUST succeed with allow_mixed_scope=False (default)!
                body = verify.verify_sealed(ledger_path, run_id, "validation")
            self.assertTrue(body["complete"])
            self.assertEqual(body["scope"], "hybrid_paired")
            self.assertFalse(body.get("mixed_scope", False))

    def test_verify_holdout_retries_provider_starved_and_handles_naive_seed_and_non_blocking_probes(self) -> None:
        """O18: provider_starved timeout is retried (not locked), naive seed uses floor, skipped_unavailable ok."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            run_id = "evo:o18-holdout"
            frame = synthetic_frame(days=25, seed=29)
            hold_task = synthetic_task(id="ho.t1@1", dataset="ho_ds")
            hold_task_p = SimpleNamespace(
                id=hold_task.id,
                dataset=hold_task.dataset,
                probes=(SimpleNamespace(name="p0"),),
                diagnostics=(),
                horizons=hold_task.horizons,
            )
            bench = synthetic_bench(hold_task, frame=frame)
            ev_seed = _eval_with_skill(bench.stage("model_selection"), 0.20, name="seed")
            ev_final = _eval_with_skill(bench.stage("model_selection"), 0.35, name="final")

            cfg = EvolveConfig(
                suite="ho-o18", model="deepseek-v4-flash", minutes=8, tokens=3000, retries=1
            )
            gates = SuiteGates(
                min_delta=0.005, resamples=200, require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02
            )
            suite = SimpleNamespace(
                id="ho-o18",
                digest="suite-ho-o18",
                gates=gates,
                tasks=lambda side: [hold_task_p] if side == "holdout" else [],
            )
            with Ledger(ledger_path) as db:
                db.append(run_id, "evolve_started", {
                    "seed": {"digest": "seed-naive"},
                    "suite": {"digest": "suite-ho-o18"},
                    "config": cfg.to_dict(),
                })
                db.append(run_id, "evolve_finished", {"final": "final-good"})

            calls_by_label: dict[str, int] = {"seed": 0, "final": 0}

            def _fake_run_ep(ep_cfg, *_a, **_kw):
                label = ep_cfg.context["version"]
                calls_by_label[label] += 1
                pred_file = root / f"{label}_{calls_by_label[label]}.npz"
                pred_file.write_bytes(b"npz")
                # Attempt 1 for final is HTTP-200 provider_starved timeout -> MUST BE RETRIED!
                if label == "final" and calls_by_label[label] == 1:
                    return {
                        "episode": "ep:final:starved",
                        "status": "timeout",
                        "provider_starved": True,
                        "score": 0.05,
                        "predictions": str(pred_file),
                        "scored": {
                            "interval": None,
                            "predictions_digest": None,
                            "judge_protocol": verify.JUDGE_PROTOCOL,
                            "status": "ok",
                            "rejudged": False,
                        },
                    }
                return {
                    "episode": f"ep:{label}:{calls_by_label[label]}",
                    "status": "finished",
                    "score": 0.35 if label == "final" else 0.20,
                    "predictions": str(pred_file),
                    "scored": {
                        "interval": None,
                        "predictions_digest": None,
                        "judge_protocol": verify.JUDGE_PROTOCOL,
                        "status": "ok",
                        "rejudged": False,
                    },
                }

            def _fake_load(path, *_a, **_kw):
                return ev_final if path.name.startswith("final") else ev_seed

            # Naive seed had 0.95 holdout probes, final has 0.80 (>= 0.70 floor) -> MUST ADOPT under naive escape!
            naive_probes = {
                "stage": "model_selection",
                "non_blocking": True,
                "tasks": [hold_task_p.id],
                "by_version": {
                    "seed": {hold_task_p.id: {
                        "probe_pass_rate": 0.95, "probe_status": "failed",
                        "active_control_pass_rate": 0.95, "active_control_total": 10,
                    }},
                    "final": {hold_task_p.id: {
                        "probe_pass_rate": 0.80, "probe_status": "failed",
                        "active_control_pass_rate": 0.80, "active_control_total": 10,
                    }},
                },
                "mean_pass_rate": {"seed": 0.95, "final": 0.80},
            }
            with (
                patch.object(verify, "ecogym_home", return_value=root),
                patch.object(verify, "scratch_root", return_value=root),
                patch.object(verify, "suite_spec", return_value=suite),
                patch.object(verify, "task_spec", return_value=hold_task_p),
                patch.object(verify, "_open", side_effect=lambda tid, b: b.setdefault(tid, bench)),
                patch.object(verify, "run_episode", side_effect=_fake_run_ep),
                patch.object(verify, "load_predictions", side_effect=_fake_load),
                patch.object(verify, "_collect_holdout_diagnostic_probes", return_value=naive_probes),
            ):
                body = verify.verify_holdout(ledger_path, run_id, concurrency=1)

            self.assertEqual(calls_by_label["final"], 2)  # retried after provider_starved!
            self.assertEqual(body["versions"]["final"]["episodes"][hold_task_p.id]["episode"], "ep:final:2")
            self.assertTrue(body["complete"])
            assert body["decision"] is not None
            self.assertTrue(body["decision"]["adopted"], body["decision"])
            self.assertAlmostEqual(body["decision"]["required_probe_pass_rate"], 0.70, places=4)

            # Also verify non_blocking skipped_unavailable probes do not fail holdout decision!
            run_id_2 = "evo:o18-holdout-unavail"
            with Ledger(ledger_path) as db:
                db.append(run_id_2, "evolve_started", {
                    "seed": {"digest": "seed-u"},
                    "suite": {"digest": "suite-ho-o18"},
                    "config": cfg.to_dict(),
                })
                db.append(run_id_2, "evolve_finished", {"final": "final-u"})
            unavail_probes = {
                "stage": "model_selection",
                "non_blocking": True,
                "tasks": [hold_task_p.id],
                "by_version": {
                    "seed": {hold_task_p.id: {"probe_status": "skipped_unavailable", "probe_pass_rate": None}},
                    "final": {hold_task_p.id: {"probe_status": "skipped_unavailable", "probe_pass_rate": None}},
                },
                "mean_pass_rate": {"seed": None, "final": None},
            }
            calls_by_label["seed"] = 0
            calls_by_label["final"] = 0
            with (
                patch.object(verify, "ecogym_home", return_value=root),
                patch.object(verify, "scratch_root", return_value=root),
                patch.object(verify, "suite_spec", return_value=suite),
                patch.object(verify, "task_spec", return_value=hold_task_p),
                patch.object(verify, "_open", side_effect=lambda tid, b: b.setdefault(tid, bench)),
                patch.object(verify, "run_episode", side_effect=_fake_run_ep),
                patch.object(verify, "load_predictions", side_effect=_fake_load),
                patch.object(verify, "_collect_holdout_diagnostic_probes", return_value=unavail_probes),
            ):
                body2 = verify.verify_holdout(ledger_path, run_id_2, concurrency=1)
            self.assertTrue(body2["complete"])
            assert body2["decision"] is not None
            self.assertTrue(body2["decision"]["adopted"], body2["decision"])
            self.assertEqual(
                body2["diagnostic_probes"]["by_version"]["final"][hold_task_p.id]["probe_status"],
                "skipped_unavailable",
            )

    def test_verify_holdout_retries_tool_loop_aborted_and_does_not_reuse_infra_invalid(self) -> None:
        """O18: unrecovered tool_loop_aborted is retried; exhausted infra-invalid is not reused across runs."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            run_id = "evo:o18-tla"
            hold_task = synthetic_task(id="ho.tla@1", dataset="ho_ds")
            bench = synthetic_bench(hold_task, frame=synthetic_frame(days=20, seed=31))
            ev_ok = _eval_with_skill(bench.stage("model_selection"), 0.30, name="ok")
            cfg = EvolveConfig(suite="ho-tla", model="deepseek-v4-flash", minutes=8, tokens=3000, retries=1)
            suite = SimpleNamespace(
                id="ho-tla",
                digest="suite-tla",
                gates=SuiteGates(min_delta=0.005, resamples=200),
                tasks=lambda side: [hold_task] if side == "holdout" else [],
            )
            with Ledger(ledger_path) as db:
                db.append(run_id, "evolve_started", {
                    "seed": {"digest": "seed-tla"},
                    "suite": {"digest": "suite-tla"},
                    "config": cfg.to_dict(),
                })
                db.append(run_id, "evolve_finished", {"final": "final-tla"})

            attempt_n = {"final": 0, "seed": 0}

            def _run_ep(ep_cfg, *_a, **_kw):
                label = ep_cfg.context["version"]
                attempt_n[label] += 1
                ep_id = f"ep:{label}:{attempt_n[label]}"
                pred_file = root / f"{label}_{attempt_n[label]}.npz"
                pred_file.write_bytes(b"npz")
                # Seed fails both attempts on run 1 with tool_loop_aborted, then succeeds on run 2!
                if label == "seed" and attempt_n[label] <= 2:
                    with Ledger(ledger_path) as db:
                        db.append(ep_id, "episode_started", {
                            "task_id": hold_task.id,
                            "harness": {"digest": ep_cfg.harness},
                            "model": "deepseek-v4-flash",
                            "minutes": 8.0,
                            "tokens": 3000,
                            "local_selection": cfg.local_selection,
                            "context": dict(ep_cfg.context),
                        })
                        db.append(ep_id, "episode_scored", {
                            "digest": f"{ep_id}-prog", "score": 0.05, "interval": None,
                            "predictions": pred_file.name, "judge_protocol": verify.JUDGE_PROTOCOL,
                            "status": "ok", "rejudged": False,
                        })
                        db.append(ep_id, "episode_finished", {
                            "status": "tool_loop_aborted",
                            "tool_loop_aborted": True,
                            "accepted_submissions": 0,
                            "trajectory": {"dir": str(root)},
                        })
                    return {
                        "episode": ep_id,
                        "status": "tool_loop_aborted",
                        "tool_loop_aborted": True,
                        "accepted_submissions": 0,
                        "score": 0.05,
                        "predictions": str(pred_file),
                        "scored": {
                            "interval": None, "predictions_digest": None,
                            "judge_protocol": verify.JUDGE_PROTOCOL, "status": "ok", "rejudged": False,
                        },
                    }
                with Ledger(ledger_path) as db:
                    db.append(ep_id, "episode_started", {
                        "task_id": hold_task.id,
                        "harness": {"digest": ep_cfg.harness},
                        "model": "deepseek-v4-flash",
                        "minutes": 8.0,
                        "tokens": 3000,
                        "local_selection": cfg.local_selection,
                        "context": dict(ep_cfg.context),
                    })
                    db.append(ep_id, "episode_scored", {
                        "digest": f"{ep_id}-prog", "score": 0.30, "interval": None,
                        "predictions": pred_file.name, "judge_protocol": verify.JUDGE_PROTOCOL,
                        "status": "ok", "rejudged": False,
                    })
                    db.append(ep_id, "episode_finished", {
                        "status": "finished",
                        "trajectory": {"dir": str(root)},
                    })
                return {
                    "episode": ep_id,
                    "status": "finished",
                    "score": 0.30,
                    "predictions": str(pred_file),
                    "scored": {
                        "interval": None, "predictions_digest": None,
                        "judge_protocol": verify.JUDGE_PROTOCOL, "status": "ok", "rejudged": False,
                    },
                }

            with (
                patch.object(verify, "ecogym_home", return_value=root),
                patch.object(verify, "scratch_root", return_value=root),
                patch.object(verify, "suite_spec", return_value=suite),
                patch.object(verify, "task_spec", return_value=hold_task),
                patch.object(verify, "_open", side_effect=lambda tid, b: b.setdefault(tid, bench)),
                patch.object(verify, "run_episode", side_effect=_run_ep),
                patch.object(verify, "load_predictions", return_value=ev_ok),
                patch.object(verify, "_compare", return_value={"adopted": True, "delta": 0.05}),
            ):
                first = verify.verify_holdout(ledger_path, run_id, concurrency=1)
                self.assertFalse(first["complete"])
                self.assertEqual(attempt_n["seed"], 2)  # retried tool_loop_aborted
                self.assertEqual(first["missing"][0]["reason"], "infra_invalid_episode")

                # Re-running verify_holdout MUST NOT reuse the poisoned tool_loop_aborted attempt!
                second = verify.verify_holdout(ledger_path, run_id, concurrency=1)
                self.assertTrue(second["complete"])
                self.assertEqual(attempt_n["seed"], 3)
                self.assertEqual(second["versions"]["seed"]["episodes"][hold_task.id]["episode"], "ep:seed:3")


# ---------------------------------------------------------------------------
# 10. O19 (loop side): Zero Holdout Reserve When auto_verify_on_finish=False
# ---------------------------------------------------------------------------


class TestO19HoldoutReserveAutoVerifyDisabled(unittest.TestCase):
    def test_holdout_reserve_is_zero_when_auto_verify_disabled(self) -> None:
        train_tasks = [synthetic_task(id=f"t{i}", dataset="d0") for i in range(4)]
        hold_tasks = [synthetic_task(id=f"h{i}", dataset="dh") for i in range(2)]
        suite = SimpleNamespace(
            id="s_o19",
            title="s_o19",
            train=[t.id for t in train_tasks],
            holdout=[t.id for t in hold_tasks],
            digest="sd_o19",
            gates=SuiteGates(),
            tasks=lambda kind="train": train_tasks if kind == "train" else hold_tasks,
        )
        view = {"seed": {"digest": "s0"}, "incumbent": "final_d", "rounds": []}
        with tempfile.TemporaryDirectory() as tmp:
            cfg_off = EvolveConfig(
                suite="s_o19",
                minutes=35.0,
                concurrency=8,
                holdout_verify_reserve_seconds=2400.0,
                auto_verify_on_finish=False,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo_off = Evolution(cfg_off, Path(tmp) / "off.sqlite3")
            with patch.dict(os.environ, {"ECOGYM_HOLDOUT_RESERVE_MINUTES": "60"}):
                self.assertEqual(evo_off._holdout_verify_reserve_seconds(view), 0.0)
                self.assertEqual(evo_off._holdout_verify_reserve_seconds(view, assume_two_arms=True), 0.0)

            # With auto_verify_on_finish=True, wave-max reserve remains active
            cfg_on = EvolveConfig(
                suite="s_o19",
                minutes=35.0,
                concurrency=8,
                holdout_verify_reserve_seconds=2400.0,
                auto_verify_on_finish=True,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo_on = Evolution(cfg_on, Path(tmp) / "on.sqlite3")
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ECOGYM_HOLDOUT_RESERVE_MINUTES", None)
                # V40 SSoT: C=8, 2 arms, 2 holdout -> target R=4 -> 2 waves * 35m + 15m = 5100s
                self.assertEqual(evo_on._holdout_verify_reserve_seconds(view), 5100.0)


if __name__ == "__main__":
    unittest.main()
