"""Comprehensive V18 root-cause tests for loop, suite adoption, bootstrap, fold/process, and relay fixes."""

from __future__ import annotations

import os
import tempfile
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.judge import JUDGE_PROTOCOL, file_digest, save_predictions
from ecogym.episodes.models.acquire import AcquiredResourceRegistry
from ecogym.episodes.workspace import SCORED_STAGE
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.suite import (
    TaskPair,
    adjusted_confidence,
    compare_suite,
)
from ecogym.evolution import loop as loop_mod
from ecogym.evolution.discovery import should_discover_methods
from ecogym.evolution.fold import evolver_sessions, fold, round_discovery, round_research
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    Snapshot,
    _episode_healthy_for_reuse,
    _filter_degenerate_arm_entries,
    _task_entries_unstable_for_reuse,
)
from ecogym.evolution.process import evolver_session
from ecogym.evolution.relay import pick_stage_elites
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates

from .helpers import synthetic_bench, synthetic_frame

_AUDIT_ROOT_ENV = os.environ.get("ECOGYM_V17_AUDIT_ROOT", "").strip()
AUDIT_ROOT: Path | None = Path(_AUDIT_ROOT_ENV) if _AUDIT_ROOT_ENV else None
RUN1_LEDGER: Path | None = (AUDIT_ROOT / "run1_cd_mode_a" / "drive" / "ledger.sqlite3") if AUDIT_ROOT else None
RUN2_LEDGER: Path | None = (AUDIT_ROOT / "run2_cd_mode_b" / "drive" / "ledger.sqlite3") if AUDIT_ROOT else None
RUN3_LEDGER: Path | None = (AUDIT_ROOT / "run3_mc2_mode_a" / "drive" / "ledger.sqlite3") if AUDIT_ROOT else None
RUN4_LEDGER: Path | None = (AUDIT_ROOT / "run4_mc2_mode_b" / "drive" / "ledger.sqlite3") if AUDIT_ROOT else None


def _make_block_eval(stage, target_skill: float, *, block_jitter_sd: float = 0.0, seed: int = 0) -> Evaluation:
    """Build an Evaluation on ``stage`` with mean skill ``target_skill`` and controlled per-block variation."""

    obs = stage.baseline + 1.0
    unit_stage = replace(
        stage,
        observed=obs,
        scales=np.ones(len(stage.cells), dtype=float),
    )
    n_orig = unit_stage.size
    blocks = unit_stage.blocks
    uniq_b = np.unique(blocks)
    s_val = float(target_skill)
    base_err = max(1e-4, 1.0 - s_val) if s_val >= 0.0 else (1.0 / max(1e-4, 1.0 + s_val))
    if block_jitter_sd > 0.0 and uniq_b.size >= 2:
        rng = np.random.default_rng(seed)
        raw = rng.normal(0.0, block_jitter_sd, size=uniq_b.size)
        raw -= raw.mean()
        # Scale per-block errors so overall RMSE equals base_err while blocks carry realistic variance
        errs_b = np.clip(base_err + raw, 1e-3, 10.0)
        err_vec = np.empty(n_orig, dtype=np.float64)
        for bid, e_val in zip(uniq_b, errs_b, strict=True):
            err_vec[blocks == bid] = e_val
        # Re-center origin-weighted RMS back to base_err so ev.score() == target_skill exactly
        rms = float(np.sqrt(np.mean(err_vec**2)))
        if rms > 0:
            err_vec = err_vec * (base_err / rms)
        pred = obs - err_vec[None, :]
    else:
        pred = obs - np.full_like(obs, base_err)
    return Evaluation(Genome(f"g_{target_skill:.4f}_{seed}"), unit_stage, pred, np.zeros(len(stage.cells), dtype=int))


@dataclass
class _FakeAgent:
    model: str = "m"
    effort: str = "low"


def _fake_harness(name: str, dig: str, root: Path | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        digest=dig,
        root=root or Path("/tmp/unused"),
        agent=_FakeAgent(),
    )


class TestP0ReuseMeasurement(unittest.TestCase):
    """[P0-REUSE] Exclude purely additive acquired packages from _measurement() while preserving core ABI safety."""

    def test_additive_acquired_packages_preserve_mode_b_measurement_while_core_abi_flips_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_py = root / "py"
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_mpy = root / "mpy"
            fake_mpy.write_text("#!/bin/sh\n", encoding="utf-8")
            m_root = root / "mvenv"
            sp = m_root / "lib" / "python3.12" / "site-packages"
            for core_dist in (
                "torch-2.6.0+cu124.dist-info",
                "numpy-2.1.3.dist-info",
                "scipy-1.14.1.dist-info",
                "pandas-2.2.3.dist-info",
                "scikit_learn-1.6.1.dist-info",
                "lightgbm-4.5.0.dist-info",
                "onnxruntime-1.20.1.dist-info",
                "safetensors-0.4.5.dist-info",
            ):
                (sp / core_dist).mkdir(parents=True)

            runtime = SimpleNamespace(
                python=fake_py,
                dsh=None,
                python_roots=(),
                model_python=fake_mpy,
                model_python_roots=(m_root,),
            )
            suite = SimpleNamespace(
                id="demo", title="Demo", digest="sd", train=("t1",), holdout=(),
                gates=SuiteGates(), tasks=lambda _: [SimpleNamespace(id="t1")],
            )
            acq_dir = root / "acquired_models"
            with (
                patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir)}),
                patch.object(loop_mod, "suite_spec", return_value=suite),
                patch.object(loop_mod, "discover_runtime", return_value=runtime),
                patch.object(loop_mod, "measured_sources", return_value=[]),
            ):
                evo_a = Evolution(EvolveConfig(suite="demo"), root / "l.sqlite3")
                evo_a.benches = {"t1": SimpleNamespace(identity="b1")}
                evo_b = Evolution(EvolveConfig(suite="demo", model_tools_enabled=True), root / "l.sqlite3")
                evo_b.benches = {"t1": SimpleNamespace(identity="b1")}

                m_a0 = evo_a._measurement()
                m_b0 = evo_b._measurement()
                self.assertNotEqual(m_a0, m_b0)

                # Simulate Mode B install_model_package(["neuralforecast==3.4.1"]) + transitive deps
                reg = AcquiredResourceRegistry(root=acq_dir)
                reg.record_package("neuralforecast", spec="neuralforecast==3.4.1", version="3.4.1")
                for add_dist in (
                    "neuralforecast-3.4.1.dist-info",
                    "pytorch_lightning-2.5.0.dist-info",
                    "coreforecast-0.0.16.dist-info",
                    "utilsforecast-0.2.10.dist-info",
                    "optuna-4.2.0.dist-info",
                    "ray-2.40.0.dist-info",
                    "fsspec-2024.10.0.dist-info",
                ):
                    (sp / add_dist).mkdir(parents=True)

                m_a1 = evo_a._measurement()
                m_b1 = evo_b._measurement()
                self.assertEqual(m_a0, m_a1)
                self.assertEqual(m_b0, m_b1, "Purely additive acquired packages must NOT churn Mode B measurement!")

                # Optional/transitive GBDT packages (e.g., xgboost) also do NOT churn Mode B measurement in V21
                (sp / "xgboost-2.1.3.dist-info").mkdir(parents=True)
                self.assertEqual(evo_b._measurement(), m_b1)

                # Upgrading/adding a core ABI package (numpy/scipy/torch/scikit-learn) MUST flip Mode B!
                (sp / "scipy-1.15.0.dist-info").mkdir(parents=True)
                m_a2 = evo_a._measurement()
                m_b2 = evo_b._measurement()
                self.assertEqual(m_a0, m_a2)
                self.assertNotEqual(m_b1, m_b2, "Core science runtime ABI change MUST flip Mode B measurement!")

                # Upgrading a CUDA/NVIDIA ABI library MUST also flip Mode B measurement
                (sp / "nvidia_cublas_cu12-12.4.5.8.dist-info").mkdir(parents=True)
                m_b3 = evo_b._measurement()
                self.assertNotEqual(m_b2, m_b3)

                # Replacing model_python binary MUST flip Mode B measurement
                fake_mpy.write_text("#!/bin/sh\n# upgraded\n", encoding="utf-8")
                m_b4 = evo_b._measurement()
                self.assertNotEqual(m_b3, m_b4)


class TestP0PruneAttributionAndFrontier(unittest.TestCase):
    """[P0-PRUNE] Pool-consistent SE-aware early pruning, partial attribution, and stable frontier score."""

    def _make_evo(self, tmp: str, n_tasks: int = 8, *, reuse: bool = True) -> tuple[Evolution, list[SimpleNamespace]]:
        tasks = [SimpleNamespace(id=f"t{i}", dataset="gh" if i < 4 else "mc") for i in range(n_tasks)]
        suite = SimpleNamespace(
            id="s", title="s", train=[t.id for t in tasks], holdout=[], digest="sd",
            gates=SuiteGates(min_delta=0.005, confidence=0.95, test="signed_rank" if n_tasks >= 8 else "t"),
            tasks=lambda _: tasks,
        )
        cfg = EvolveConfig(suite="s", repeats=2, concurrency=4, early_prune=True, reuse_incumbent=reuse)
        with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
            evo = Evolution(cfg, Path(tmp) / "ledger.sqlite3")
        return evo, tasks

    def test_prunable_candidates_uses_pooled_incumbent_and_se_margin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evo, tasks = self._make_evo(tmp, n_tasks=8)
            inc_h = _fake_harness("seed", "d_seed")
            cand_a = _fake_harness("a", "d_a")
            cand_bad = _fake_harness("bad", "d_bad")
            jobs = [(inc_h, "incumbent", None), (cand_a, "candidate", "a"), (cand_bad, "candidate", "bad")]

            # Exact Run #1 Gen 1 scores (cand a vs Gen-1 lucky 1-rep refresh vs 24-ep Gen0+Gen1 pool)
            g1_inc_scores = [0.1332, 0.2107, 0.2093, 0.2077, 0.3005, 0.2839, 0.4201, 0.4682]
            g0_inc_scores = [0.0924, 0.0763, 0.1367, 0.1363, 0.3575, 0.2776, 0.3820, 0.4630]
            cand_a_scores = [0.1233, 0.2269, 0.1789, 0.1526, 0.3033, 0.3950, 0.3477, 0.3641]
            cand_bad_scores = [s - 0.08 for s in g0_inc_scores]

            wave1 = [
                *[
                    {"task": t.id, "role": "incumbent", "candidate": None, "status": "finished",
                     "score": sc, "predictions": "p.npz"}
                    for t, sc in zip(tasks, g1_inc_scores, strict=True)
                ],
                *[
                    {"task": t.id, "role": "candidate", "candidate": "a", "status": "finished",
                     "score": sc, "predictions": "p.npz"}
                    for t, sc in zip(tasks, cand_a_scores, strict=True)
                ],
                *[
                    {"task": t.id, "role": "candidate", "candidate": "bad", "status": "finished",
                     "score": sc, "predictions": "p.npz"}
                    for t, sc in zip(tasks, cand_bad_scores, strict=True)
                ],
            ]

            # 1) Even unpooled (N=1 refresh noise, t=-0.763), SE-aware guard refuses to prune noisy cand a,
            #    while genuinely dominated cand bad IS pruned!
            pruned_unpooled = evo._prunable_candidates(wave1, jobs)
            self.assertNotIn("a", pruned_unpooled)
            self.assertIn("bad", pruned_unpooled)

            # 2) With pooled incumbent (24-ep pool: 2x g0 + 1x g1), cand a has pooled_delta=+0.0083 (4/8 wins)
            #    -> NEVER pruned!
            pooled_map = {
                t.id: [
                    {"task": t.id, "role": "incumbent", "status": "finished", "score": g0s, "predictions": "p.npz"},
                    {"task": t.id, "role": "incumbent", "status": "finished", "score": g0s, "predictions": "p.npz"},
                    {"task": t.id, "role": "incumbent", "status": "finished", "score": g1s, "predictions": "p.npz"},
                ]
                for t, g0s, g1s in zip(tasks, g0_inc_scores, g1_inc_scores, strict=True)
            }
            pruned_pooled = evo._prunable_candidates(wave1, jobs, incumbent_pool=pooled_map)
            self.assertNotIn("a", pruned_pooled)
            self.assertIn("bad", pruned_pooled)

            # 3) _episodes passes incumbent_pool_fn into _prunable_candidates so cand a finishes rep 1
            ran_slots: list[tuple[str, str | None, str, int]] = []
            task_idx = {t.id: i for i, t in enumerate(tasks)}

            def fake_ep(rid, gen, h, role, name, task, rep, snap, pid, att):
                ran_slots.append((role, name, task.id, rep))
                idx = task_idx[task.id]
                sc = g1_inc_scores[idx] if role == "incumbent" else (
                    cand_a_scores[idx] if name == "a" else cand_bad_scores[idx]
                )
                return {
                    "episode": f"ep:{role}:{name}:{task.id}:{rep}",
                    "task": task.id, "harness": h.digest, "role": role, "candidate": name,
                    "replicate": rep, "status": "finished", "score": sc, "predictions": "p.npz",
                }

            snap = Snapshot(0, {t.id: None for t in tasks})
            with patch.object(evo, "_episode", side_effect=fake_ep):
                entries = evo._episodes(
                    "evo:r1", 1, jobs, snap, "plan1",
                    incumbent_repeats=1,
                    incumbent_pool_fn=lambda _w: pooled_map,
                )
            # cand a ran BOTH rep 0 and rep 1 (16 eps); cand bad was pruned after rep 0 (8 eps + 8 pruned)
            self.assertEqual(sum(1 for _, n, _, _ in ran_slots if n == "a"), 16)
            self.assertEqual(sum(1 for _, n, _, _ in ran_slots if n == "bad"), 8)
            self.assertEqual(sum(1 for e in entries if e.get("status") == "pruned" and e.get("candidate") == "bad"), 8)
            self.assertEqual(sum(1 for e in entries if e.get("status") == "pruned" and e.get("candidate") == "a"), 0)

    def test_episode_attribution_preserves_partial_rep0_data_with_partial_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            task = bench.task
            suite = SimpleNamespace(
                id="s", title="s", train=[task.id], holdout=[], digest="sd",
                gates=SuiteGates(), tasks=lambda _: [task],
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(EvolveConfig(suite="s", repeats=2), root / "ledger.sqlite3")
            evo.benches[task.id] = bench

            def mk_harness(name: str, body: str) -> SimpleNamespace:
                hdir = root / name
                (hdir / "template").mkdir(parents=True)
                (hdir / "template" / "predictor.py").write_text(body, encoding="utf-8")
                return SimpleNamespace(root=hdir, digest=name)

            inc_h = mk_harness("inc", "# inc")
            cand_h = mk_harness("cand", "# cand")
            stage = bench.stage(SCORED_STAGE)

            def mk_entry(role: str, cand: str | None, rep: int, imp: float) -> dict:
                pred = stage.baseline + imp * (stage.observed - stage.baseline)
                ev = Evaluation(Genome("g"), stage, pred, np.zeros(len(stage.cells)))
                p = save_predictions(root / f"{role}-{cand}-{rep}.npz", bench, ev)
                return {
                    "task": task.id, "role": role, "candidate": cand, "episode": f"ep:{role}:{cand}:{rep}",
                    "status": "finished", "replicate": rep, "judge_protocol": JUDGE_PROTOCOL,
                    "predictions": str(p), "predictions_digest": file_digest(p),
                    "score_stage": SCORED_STAGE, "score_status": "ok", "score_limits_match": True,
                }

            # Incumbent has complete 2 reps; candidate a was pruned after rep 0 (only 1 rep!)
            entries = [
                mk_entry("incumbent", None, 0, 0.20),
                mk_entry("incumbent", None, 1, 0.30),
                mk_entry("candidate", "a", 0, 0.45),
            ]
            tpl_eval = Evaluation(Genome("tpl"), stage, stage.baseline + 0.10 * (stage.observed - stage.baseline),
                                  np.zeros(len(stage.cells)))
            tpl_rep = {"status": "ok", "coverage": 1.0, "origins": stage.size,
                       "score": tpl_eval.score(), "seconds": 0.1}
            with (
                patch("ecogym.evolution.loop.scratch_root", return_value=root),
                patch("ecogym.evolution.loop.discover_runtime", return_value=SimpleNamespace()),
                patch("ecogym.evolution.loop.judge_program", return_value=(tpl_rep, tpl_eval)),
            ):
                res = evo._template_attribution(
                    [(inc_h, "incumbent", None), (cand_h, "candidate", "a")],
                    entries, "m1", [],
                )
            inc_row = res["arms"]["incumbent"]["tasks"][task.id]
            cand_row = res["arms"]["a"]["tasks"][task.id]
            self.assertNotIn("partial", inc_row)
            self.assertAlmostEqual(inc_row["episode_mean"], 0.25, places=4)
            # Candidate row MUST keep rep-0 attribution instead of wiping to None, with partial=True!
            self.assertTrue(cand_row.get("partial"))
            self.assertEqual(cand_row["episode_count"], 1)
            self.assertAlmostEqual(cand_row["episode_mean"], 0.45, places=4)
            self.assertAlmostEqual(cand_row["episode_over_template"], 0.35, places=4)
            self.assertTrue(cand_row["episode_horizons"])
            self.assertEqual(res["status"], "partial")

    def test_frontier_incumbent_score_uses_pooled_incumbent_when_not_adopted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            stage = bench.stage(SCORED_STAGE)
            tasks = [SimpleNamespace(id=f"t{i}", dataset="b1" if i < 2 else "b2") for i in range(4)]
            suite = SimpleNamespace(
                id="mc2", title="mc2", train=[t.id for t in tasks], holdout=[], digest="sd",
                gates=SuiteGates(min_delta=0.005, confidence=0.95, test="t"),
                tasks=lambda _: tasks,
            )
            cfg = EvolveConfig(suite="mc2", generations=3, repeats=2, beam_width=2, reuse_incumbent=True)
            lp = root / "ledger.sqlite3"
            seed_h = _fake_harness("seed", "d_seed", root)
            cand_h = _fake_harness("cand", "d_cand", root)
            harnesses = {"d_seed": seed_h, "d_cand": cand_h}

            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            with Ledger(lp) as ledger:
                ledger.append("evo:fr", "evolve_started", {
                    "seed": {"digest": "d_seed", "name": "seed", "behavior": "b_seed"},
                    "suite": {"id": "mc2", "train": [t.id for t in tasks], "holdout": []},
                    "config": cfg.to_dict(),
                })
                # Gen 0: 8 seed eps with mean = 0.2158
                g0_eps = [
                    {
                        "episode": f"ep:g0:{t.id}:{r}", "task": t.id, "harness": "d_seed",
                        "role": "incumbent", "candidate": None, "replicate": r, "guidance": None,
                        "status": "finished", "score": 0.2158, "predictions": "p.npz",
                        "score_stage": SCORED_STAGE, "score_status": "ok", "score_limits_match": True,
                        "judge_protocol": evo._judge_protocol(), "exit_code": 0, "submissions": 1,
                    }
                    for t in tasks for r in range(2)
                ]
                ledger.append("evo:fr", "round_started", {"generation": 0, "incumbent": "d_seed"})
                ledger.append("evo:fr", "round_planned", {"id": "p0", "measurement": "m1"})
                ledger.append("evo:fr", "episodes_finished", {"generation": 0, "episodes": g0_eps})
                ledger.append("evo:fr", "round_finished", {
                    "generation": 0, "incumbent": "d_seed", "outcome": "baseline",
                    "frontier": [{
                        "digest": "d_seed", "behavior": "b_seed", "label": "seed",
                        "score": 0.2158, "delta": 0.0, "generation": 0, "role": "incumbent", "passed": True,
                    }],
                })

            # Gen 1: 4 fresh refresh incumbent eps = 0.2351 -> pooled 12-ep inc = (2*0.2158 + 0.2351)/3 = 0.222233!
            # Candidate is worse (0.18), so adopted is None.
            g1_eps = [
                *[
                    {
                        "episode": f"ep:g1:inc:{t.id}:0", "task": t.id, "harness": "d_seed",
                        "role": "incumbent", "candidate": None, "replicate": 0, "guidance": None,
                        "status": "finished", "score": 0.2351, "predictions": "p.npz",
                        "score_stage": SCORED_STAGE, "score_status": "ok", "score_limits_match": True,
                        "judge_protocol": evo._judge_protocol(), "exit_code": 0, "submissions": 1,
                    }
                    for t in tasks
                ],
                *[
                    {
                        "episode": f"ep:g1:a:{t.id}:{r}", "task": t.id, "harness": "d_cand",
                        "role": "candidate", "candidate": "a", "replicate": r, "guidance": None,
                        "status": "finished", "score": 0.18, "predictions": "p.npz",
                        "score_stage": SCORED_STAGE, "score_status": "ok", "score_limits_match": True,
                        "judge_protocol": evo._judge_protocol(), "exit_code": 0, "submissions": 1,
                    }
                    for t in tasks for r in range(2)
                ],
            ]
            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.evolution.loop._safe_behavior", side_effect=lambda h, d: f"b_{d}"),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_propose", return_value=[{"name": "a", "digest": "d_cand", "harness": cand_h}]),
                patch.object(evo, "_episodes", return_value=g1_eps),
                patch.object(evo, "_evaluation", side_effect=lambda e: _make_block_eval(stage, e["score"])),
                patch.object(evo, "_record_template_attribution"),
                patch.object(evo, "_record_round_playbook"),
            ):
                v0 = evo.view("evo:fr")
                evo._round("evo:fr", v0, evo.state(v0))

            v1 = evo.view("evo:fr")
            expected_pooled = (2 * 0.2158 + 0.2351) / 3.0
            self.assertAlmostEqual(v1["frontier"][0]["score"], expected_pooled, places=4)


class TestP0OutlierAwareIncumbentReuse(unittest.TestCase):
    """[P0-OUTLIER-REUSE] Catastrophic probe-failing crashes & low-N task dispersion trigger targeted refresh."""

    def test_episode_healthy_for_reuse_blocks_probe_failing_crash_while_filter_keeps_candidate_bugs(self) -> None:
        run4_crash = {
            "episode": "ep:9ed7a78e6ea1",
            "status": "finished",
            "exit_code": 0,
            "submissions": 2,
            "local_evaluations": 3,
            "score": -0.704882,
            "probes": {"probe_status": "failed", "probe_pass_rate": 0.375, "probe_passed": False},
        }
        healthy_rep = {
            "episode": "ep:7d0a839b9286",
            "status": "finished",
            "exit_code": 0,
            "submissions": 2,
            "local_evaluations": 3,
            "score": 0.136745,
            "probes": {"probe_status": "passed", "probe_pass_rate": 1.0, "probe_passed": True},
        }
        # V30 Invariant 1 (Strict Ex-Ante Validity): cleanly finished episodes (exit_code=0, local_evaluations >= 1)
        # are NEVER pruned based on hidden score Y or hidden probe pass rate (eliminates one-arm selection bias).
        # Ex-ante infra failures (timeout without accepted submission) are filtered symmetrically instead!
        self.assertTrue(_episode_healthy_for_reuse(run4_crash))
        self.assertTrue(_episode_healthy_for_reuse(healthy_rep))

        timeout_crash = {
            "episode": "ep:timeout_crash",
            "status": "timeout",
            "exit_code": 1,
            "submissions": 1,
            "accepted_submissions": 0,
            "scored_start": True,
            "local_evaluations": 2,
            "score": 0.0,
        }
        self.assertFalse(_episode_healthy_for_reuse(timeout_crash))
        kept_clean = _filter_degenerate_arm_entries([run4_crash, healthy_rep])
        self.assertEqual([e["episode"] for e in kept_clean], [run4_crash["episode"], healthy_rep["episode"]])
        kept_ex_ante = _filter_degenerate_arm_entries([timeout_crash, healthy_rep])
        self.assertEqual([e["episode"] for e in kept_ex_ante], [healthy_rep["episode"]])
        self.assertEqual(len(_filter_degenerate_arm_entries([timeout_crash, {**timeout_crash, "episode": "ep:c2"}])), 2)

    def test_unstable_task_triggers_targeted_per_task_refresh_with_and_without_probes(self) -> None:
        for mode in ("with_probe_crash", "without_probes_extreme_spread", "moderate_spread_gt_025"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                tasks = [SimpleNamespace(id=tid, dataset="b1" if "b1" in tid else "b2")
                         for tid in ("b1", "b1_ood", "b2", "b2_ood")]
                suite = SimpleNamespace(
                    id="mc2", title="mc2", train=[t.id for t in tasks], holdout=[], digest="sd",
                    gates=SuiteGates(), tasks=lambda _, _t=tasks: _t,
                )
                cfg = EvolveConfig(suite="mc2", generations=4, repeats=2, reuse_incumbent=True)
                lp = Path(tmp) / "ledger.sqlite3"
                with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                    evo = Evolution(cfg, lp)
                evo.benches = {t.id: SimpleNamespace(task=t) for t in tasks}

                if mode == "with_probe_crash":
                    b1_scores = (-0.7049, 0.1367)
                    b1_probes = (
                        {"probe_status": "failed", "probe_pass_rate": 0.375},
                        {"probe_status": "passed", "probe_pass_rate": 1.0},
                    )
                elif mode == "without_probes_extreme_spread":
                    b1_scores = (-0.7049, 0.1367)
                    b1_probes = (None, None)
                else:
                    b1_scores = (0.04, 0.35)
                    b1_probes = (None, None)

                self.assertTrue(_task_entries_unstable_for_reuse([{"score": b1_scores[0]}, {"score": b1_scores[1]}]))
                self.assertFalse(_task_entries_unstable_for_reuse([{"score": 0.25}, {"score": 0.29}]))

                g1_eps = []
                for tid in ("b1", "b1_ood", "b2", "b2_ood"):
                    for r in range(2):
                        sc = b1_scores[r] if tid == "b1" else (0.25 + 0.02 * r)
                        pr = b1_probes[r] if tid == "b1" else {"probe_status": "passed", "probe_pass_rate": 0.95}
                        ep = {
                            "episode": f"ep:g1:{tid}:{r}", "task": tid, "harness": "seed",
                            "role": "incumbent", "candidate": None, "replicate": r, "guidance": None,
                            "status": "finished", "score": sc, "predictions": "p.npz",
                            "score_stage": SCORED_STAGE, "score_status": "ok", "score_limits_match": True,
                            "judge_protocol": evo._judge_protocol(), "exit_code": 0, "submissions": 2,
                            "scored_start": False,
                        }
                        if pr is not None:
                            ep["probes"] = pr
                        g1_eps.append(ep)

                view = {
                    "rounds": [{
                        "generation": 1, "finished": True, "plan": {"measurement": "m1"},
                        "episodes": g1_eps,
                    }]
                }
                seed_h = _fake_harness("seed", "seed")
                snap = Snapshot(0, {t.id: None for t in tasks})
                with patch.object(evo, "_evaluation", return_value=object()):
                    # Full blind reuse MUST refuse to freeze the unstable N=2 task!
                    self.assertIsNone(evo._reusable_incumbent_episodes(view, seed_h, snap, "m1", generation=2))
                    # Targeted reuse MUST reuse the 3 stable tasks (6 eps) and refresh ONLY b1!
                    targeted = evo._targeted_incumbent_reuse_plan(view, seed_h, snap, "m1", generation=2)
                    self.assertIsNotNone(targeted)
                    assert targeted is not None
                    reused_stable, refresh_tasks = targeted
                    self.assertEqual({e["task"] for e in reused_stable}, {"b1_ood", "b2", "b2_ood"})
                    self.assertEqual(len(reused_stable), 6)
                    self.assertEqual(set(refresh_tasks.keys()), {"b1"})
                    # V20 filters non-probe peer crash outliers (-0.7049 vs healthy 0.1367),
                    # leaving 1 healthy peer and refreshing 1 slot across all three modes.
                    self.assertEqual(refresh_tasks["b1"], 1)

                # Verify _episodes executes ONLY b1 fresh incumbent slot(s) while carrying the 6 reused slots
                ran_inc: list[tuple[str, int]] = []

                def fake_ep(rid, gen, h, role, name, task, rep, sp, pid, att, _sink=ran_inc):
                    if role == "incumbent":
                        _sink.append((task.id, rep))
                    return {
                        "episode": f"ep:g2:{role}:{name}:{task.id}:{rep}",
                        "task": task.id, "harness": h.digest, "role": role, "candidate": name,
                        "replicate": rep, "status": "finished", "score": 0.25, "predictions": "p.npz",
                    }

                cand_h = _fake_harness("a", "d_a")
                with patch.object(evo, "_episode", side_effect=fake_ep):
                    entries = evo._episodes(
                        "evo:t", 2, [(seed_h, "incumbent", None), (cand_h, "candidate", "a")],
                        snap, "p2",
                        reused_incumbent=reused_stable,
                        incumbent_task_repeats=refresh_tasks,
                    )
                self.assertEqual(len(ran_inc), refresh_tasks["b1"])
                self.assertTrue(all(tid == "b1" for tid, _ in ran_inc))
                self.assertEqual(sum(1 for e in entries if e.get("reused")), 6)


class TestP0SmallKFixedBenchmarkAdoptionGate(unittest.TestCase):
    """[P0-STATS] Prepivoted small-K stratified bootstrap CI + anti-specialization guards + Run #3/#4 replays."""

    def setUp(self) -> None:
        self.bench = synthetic_bench(frame=synthetic_frame(days=60))
        self.stage = self.bench.stage(SCORED_STAGE)

    def _pair_from_reps(
        self,
        tid: str,
        cand_scores: list[float],
        inc_scores: list[float],
        *,
        group: str,
        block_sd: float = 0.012,
        seed_base: int = 0,
        probe_rate: float | None = None,
        inc_probe_rate: float | None = None,
    ) -> TaskPair:
        c_evals = tuple(
            _make_block_eval(self.stage, sc, block_jitter_sd=block_sd, seed=seed_base + i)
            for i, sc in enumerate(cand_scores)
        )
        i_evals = tuple(
            _make_block_eval(self.stage, sc, block_jitter_sd=block_sd, seed=seed_base + 100 + i)
            for i, sc in enumerate(inc_scores)
        )
        return TaskPair(
            tid, c_evals, i_evals, group=group,
            probe_passed=(probe_rate >= 0.70 if probe_rate is not None else None),
            probe_pass_rate=probe_rate,
            probe_status=("passed" if (probe_rate or 0.0) >= 0.70 else "failed") if probe_rate is not None else None,
            diagnostic_violation_rate=0.0,
            diagnostic_status="ok",
            incumbent_probe_pass_rate=inc_probe_rate,
        )

    def test_adversarial_spike_and_specialist_strictly_rejected_while_broad_gain_adopts(self) -> None:
        gates = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, test="t")
        groups = ["b1", "b1", "b2", "b2"]

        def run_case(means: list[float], *, n_cands: int = 2, tag: str) -> object:
            pairs = [
                self._pair_from_reps(
                    f"t{k}",
                    [0.20 + m - 0.004, 0.20 + m + 0.004],
                    [0.20 - 0.004, 0.20 + 0.004],
                    group=groups[k],
                    block_sd=0.008,
                    seed_base=k * 1000,
                )
                for k, m in enumerate(means)
            ]
            return compare_suite(pairs, gates, tag, confidence=adjusted_confidence(0.95, n_cands))

        # 1) 1-task spike + 1-task regression [+0.15, -0.04, 0, 0] -> MUST REJECT!
        d_spike_reg = run_case([0.15, -0.04, 0.0, 0.0], tag="spike-reg")
        self.assertEqual(d_spike_reg.basis, "stratified_bootstrap")
        self.assertFalse(d_spike_reg.adopted, d_spike_reg)

        # 2) 1-task spike only [+0.15, 0, 0, 0] -> MUST REJECT (insufficient_task_breadth)!
        d_spike = run_case([0.15, 0.0, 0.0, 0.0], tag="spike-only")
        self.assertFalse(d_spike.adopted, d_spike)
        self.assertEqual(d_spike.reason, "insufficient_task_breadth")

        # 3) 2-task group specialist [+0.08, +0.08, -0.02, -0.02] -> MUST REJECT (group_regression)!
        d_spec = run_case([0.08, 0.08, -0.02, -0.02], tag="specialist")
        self.assertFalse(d_spec.adopted, d_spec)
        self.assertTrue(d_spec.reason.startswith("group_regression:"), d_spec.reason)

        # 4) 3/4 gains + 1 uncapped loss [+0.08, +0.08, +0.08, -0.04] -> MUST REJECT (task_regression)!
        d_veto = run_case([0.08, 0.08, 0.08, -0.04], tag="veto")
        self.assertFalse(d_veto.adopted, d_veto)
        self.assertTrue(d_veto.reason.startswith("task_regression:"), d_veto.reason)

        # 5) Genuine heterogeneous broad gain [+0.01, +0.02, +0.05, +0.08] under Bonferroni m=2 -> ADOPTS!
        #    (Classic df=3 tasks_t with t_{0.975,3}=3.1824 rejected this!)
        d_broad = run_case([0.01, 0.02, 0.05, 0.08], n_cands=2, tag="broad")
        self.assertEqual(d_broad.basis, "stratified_bootstrap")
        self.assertTrue(d_broad.adopted, d_broad)
        self.assertEqual(d_broad.reason, "improved")

        # 6) K=8 suites stay on tasks_signed_rank / tasks_t (untouched!)
        pairs_8 = [
            self._pair_from_reps(f"t{k}", [0.23, 0.25], [0.20, 0.21], group=f"g{k // 4}", seed_base=k * 50)
            for k in range(8)
        ]
        dec_8_sr = compare_suite(pairs_8, SuiteGates(test="signed_rank"), "k8-sr")
        dec_8_t = compare_suite(pairs_8, SuiteGates(test="t"), "k8-t")
        self.assertEqual(dec_8_sr.basis, "tasks_signed_rank")
        self.assertEqual(dec_8_t.basis, "tasks_t")

    def test_pure_null_false_positive_rate_controlled_under_5_percent(self) -> None:
        """Monte Carlo verification of real compare_suite() Type-I error <= 5% under H0 for K=4, r=2."""

        rng = np.random.default_rng(2026)
        gates = SuiteGates(min_delta=0.005, confidence=0.95, resamples=1200, task_cap=0.03, test="t")
        # Pre-generate a bank of block-jittered evaluations covering a grid of scores to keep 400 real
        # compare_suite() trials fast (~2s) while exercising the exact production code path!
        grid = np.linspace(-0.20, 0.60, 81)
        eval_bank = [
            _make_block_eval(self.stage, float(s), block_jitter_sd=0.015, seed=idx)
            for idx, s in enumerate(grid)
        ]

        def nearest_eval(val: float) -> Evaluation:
            idx = int(np.clip(round((val - (-0.20)) / 0.01), 0, len(eval_bank) - 1))
            return eval_bank[idx]

        n_trials = 300
        false_positives = 0
        for trial in range(n_trials):
            pairs = []
            for k in range(4):
                c_s = rng.normal(0.20, 0.04, size=2)
                i_s = rng.normal(0.20, 0.04, size=2)
                pairs.append(TaskPair(
                    f"t{k}",
                    (nearest_eval(float(c_s[0])), nearest_eval(float(c_s[1]))),
                    (nearest_eval(float(i_s[0])), nearest_eval(float(i_s[1]))),
                    group="b1" if k < 2 else "b2",
                ))
            dec = compare_suite(pairs, gates, f"null-{trial}")
            self.assertEqual(dec.basis, "stratified_bootstrap")
            if dec.adopted:
                false_positives += 1
        fpr = false_positives / n_trials
        # Binomial 99% upper bound for p=0.05 at n=300 is 0.080; calibrated prepivoting keeps empirical <= 0.055
        self.assertLessEqual(
            fpr, 0.065,
            f"K=4 stratified_bootstrap null FPR too high: {fpr:.4f} ({false_positives}/{n_trials})",
        )

    def test_offline_replay_run3_and_run4_microcosm_v2_decisions(self) -> None:
        """Offline replay of exact Run #3 (g1a, g2a, g2b) and Run #4 (g1a, g2a, g2b) scores and probes."""

        gates = SuiteGates(
            min_delta=0.005, confidence=0.95, task_cap=0.03, test="t",
            require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02,
            max_diagnostic_violation_rate=0.05,
        )
        tasks = [
            ("microcosm.b1.control@2", "b1"),
            ("microcosm.b1.control@2:B1_OOD_A", "b1"),
            ("microcosm.b2.control@2", "b2"),
            ("microcosm.b2.control@2:B2_OOD_A", "b2"),
        ]

        # Run #3 Gen 1 g1a (pooled 3 inc reps vs 2 cand reps, probes 0.9531 vs 0.8772) -> MUST ADOPT!
        r3_inc = [
            [0.183826, 0.083109, 0.186730],
            [0.266604, 0.222914, 0.245169],
            [0.259185, 0.190738, 0.188701],
            [0.235104, 0.284576, 0.319762],
        ]
        r3_g1a = [
            [0.182400, 0.199422],
            [0.266726, 0.266726],
            [0.298096, 0.243375],
            [0.267377, 0.282362],
        ]
        r3_g1a_probes = [0.875, 0.9375, 1.0, 1.0]
        pairs_r3_g1a = [
            self._pair_from_reps(
                tid, r3_g1a[k], r3_inc[k], group=grp, block_sd=0.012, seed_base=k * 10,
                probe_rate=r3_g1a_probes[k], inc_probe_rate=0.8772,
            )
            for k, (tid, grp) in enumerate(tasks)
        ]
        dec_r3_g1a = compare_suite(pairs_r3_g1a, gates, "run3-g1a", confidence=adjusted_confidence(0.95, 1))
        self.assertEqual(dec_r3_g1a.basis, "stratified_bootstrap")
        self.assertTrue(dec_r3_g1a.adopted, dec_r3_g1a)
        self.assertGreater(dec_r3_g1a.interval[0], 0.0)
        self.assertAlmostEqual(dec_r3_g1a.delta, 0.02861, places=3)

        # Run #3 Gen 2 g2a (B1 specialist trade-off: B1 -0.0105, B2 +0.0452) -> MUST REJECT!
        r3_g2a = [
            [0.160794, 0.168126],
            [0.207017, 0.214141],
            [0.237051, 0.237051],
            [0.345941, 0.345941],
        ]
        pairs_r3_g2a = [
            self._pair_from_reps(
                tid, r3_g2a[k], r3_inc[k], group=grp, block_sd=0.018, seed_base=k * 20,
                probe_rate=0.9688, inc_probe_rate=0.8772,
            )
            for k, (tid, grp) in enumerate(tasks)
        ]
        dec_r3_g2a = compare_suite(pairs_r3_g2a, gates, "run3-g2a", confidence=adjusted_confidence(0.95, 2))
        self.assertFalse(dec_r3_g2a.adopted, dec_r3_g2a)

        # Run #3 Gen 2 g2b (delta=0.00495 < 0.005, b1_ood=-0.0480 regression) -> MUST REJECT!
        r3_g2b = [
            [0.195953, 0.195953],
            [0.194743, 0.199002],
            [0.287112, 0.266650],
            [0.225197, 0.252576],
        ]
        pairs_r3_g2b = [
            self._pair_from_reps(
                tid, r3_g2b[k], r3_inc[k], group=grp, block_sd=0.014, seed_base=k * 30,
                probe_rate=0.9375, inc_probe_rate=0.8772,
            )
            for k, (tid, grp) in enumerate(tasks)
        ]
        dec_r3_g2b = compare_suite(pairs_r3_g2b, gates, "run3-g2b", confidence=adjusted_confidence(0.95, 2))
        self.assertFalse(dec_r3_g2b.adopted, dec_r3_g2b)

        # Run #4 Gen 1 g1a (4/4 wins, Δ=+0.1751, probes 0.8918 >= 0.8572, EVEN against -0.7049 crash!) -> MUST ADOPT!
        r4_inc_poisoned = [
            [-0.704882, 0.136745],
            [0.286078, 0.259136],
            [0.180309, 0.253735],
            [0.199907, 0.280049],
        ]
        r4_g1a = [
            [0.168269, 0.194766],
            [0.280742, 0.290608],
            [0.321267, 0.332511],
            [0.351869, 0.351869],
        ]
        r4_g1a_probes = [0.8438, 0.9375, 0.8571, 0.9286]
        pairs_r4_g1a = [
            self._pair_from_reps(
                tid, r4_g1a[k], r4_inc_poisoned[k], group=grp, block_sd=0.012, seed_base=k * 40,
                probe_rate=r4_g1a_probes[k], inc_probe_rate=0.8772,
            )
            for k, (tid, grp) in enumerate(tasks)
        ]
        # For Run #4 G1 a, actual skill is 1 - RMSE(pred)/RMSE(base); when target_skill < 0 (e.g. -0.7049),
        # base_err = 1.0 - (-0.7049) = 1.7049 -> exact skill = 1 - 1.7049 = -0.7049!
        dec_r4_g1a = compare_suite(pairs_r4_g1a, gates, "run4-g1a", confidence=adjusted_confidence(0.95, 1))
        self.assertEqual(dec_r4_g1a.basis, "stratified_bootstrap")
        self.assertTrue(dec_r4_g1a.adopted, dec_r4_g1a)
        self.assertGreater(dec_r4_g1a.interval[0], 0.0)
        self.assertAlmostEqual(dec_r4_g1a.delta, 0.1751, places=3)

        # Run #4 Gen 1 g1a against CLEAN Gen 0 + Gen 1 (without -0.7049 crash) -> ALSO cleanly ADOPTS!
        r4_inc_clean = [
            [0.181805, 0.161015, 0.136745],
            [0.258623, 0.249215, 0.286078, 0.259136],
            [0.232708, 0.228250, 0.180309, 0.253735],
            [0.299906, 0.352211, 0.199907, 0.280049],
        ]
        pairs_r4_clean = [
            self._pair_from_reps(
                tid, r4_g1a[k], r4_inc_clean[k], group=grp, block_sd=0.012, seed_base=k * 50,
                probe_rate=r4_g1a_probes[k], inc_probe_rate=0.8772,
            )
            for k, (tid, grp) in enumerate(tasks)
        ]
        dec_r4_clean = compare_suite(pairs_r4_clean, gates, "run4-g1a-clean", confidence=adjusted_confidence(0.95, 1))
        self.assertTrue(dec_r4_clean.adopted, dec_r4_clean)
        self.assertGreater(dec_r4_clean.interval[0], 0.02)

        # Run #4 Gen 2 g2a (probes 0.8415 < 0.8572) -> STILL blocked by probe_gate_failed!
        pairs_r4_g2a = [
            self._pair_from_reps(
                tid, r4_g1a[k], r4_inc_poisoned[k], group=grp, block_sd=0.012, seed_base=k * 60,
                probe_rate=0.8415, inc_probe_rate=0.8772,
            )
            for k, (tid, grp) in enumerate(tasks)
        ]
        dec_r4_g2a = compare_suite(pairs_r4_g2a, gates, "run4-g2a", confidence=adjusted_confidence(0.95, 2))
        self.assertFalse(dec_r4_g2a.adopted)
        self.assertTrue(dec_r4_g2a.reason.startswith("probe_gate_failed:"), dec_r4_g2a.reason)


class TestP1BootstrapPlateauAndObservability(unittest.TestCase):
    """[P1-BOOTSTRAP/OBSERVABILITY] Plateau early-exit, fold/process bootstrap wiring, and relay elites[0] fix."""

    def test_bootstrap_plateau_early_exit_prevents_step3_waste(self) -> None:
        bench = synthetic_bench()
        stage = bench.stage(SCORED_STAGE)

        def run_bootstrap_scenario(
            step_scores: dict[int, float],
            *,
            inc_agent_score: float = 0.26,
            probe_rate: float = 0.86,
            group_scores_by_step: dict[int, dict[str, float]] | None = None,
        ) -> tuple[list[int], dict]:
            with tempfile.TemporaryDirectory() as tmp:
                tasks = [
                    SimpleNamespace(id=f"t{i}", dataset="gh" if i < 2 else "mc", probes=("p1",), diagnostics=("d1",))
                    for i in range(4)
                ]
                gates = SuiteGates(min_delta=0.005, confidence=0.95, test="t",
                                   require_probes=True, min_probe_pass_rate=0.70)
                suite = SimpleNamespace(
                    id="s", title="s", train=[t.id for t in tasks], holdout=[], digest="sd",
                    gates=gates, tasks=lambda _: tasks,
                )
                cfg = EvolveConfig(suite="s", generations=1, repeats=2, bootstrap_max_steps=3)
                lp = Path(tmp) / "ledger.sqlite3"
                with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                    evo = Evolution(cfg, lp)
                evo.benches = {t.id: SimpleNamespace(task=t) for t in tasks}
                harnesses = {"seed": _fake_harness("seed", "seed")}
                for st in step_scores:
                    harnesses[f"c{st}"] = _fake_harness(f"c{st}", f"c{st}")
                with Ledger(lp) as ledger:
                    ledger.append("evo:bp", "evolve_started", {
                        "seed": {"digest": "seed", "name": "seed", "behavior": "b_seed"},
                        "suite": {"id": "s", "digest": "sd", "train": [t.id for t in tasks], "holdout": []},
                        "config": cfg.to_dict(),
                    })
                    ledger.append("evo:bp", "round_started", {"generation": 0, "incumbent": "seed"})
                    ledger.append("evo:bp", "round_planned", {"id": "p0", "measurement": "m1"})
                    ledger.append("evo:bp", "episodes_finished", {
                        "generation": 0,
                        "episodes": [
                            {"episode": f"ep:g0:{t.id}:{r}", "task": t.id, "harness": "seed", "role": "incumbent",
                             "replicate": r, "status": "finished", "score": inc_agent_score, "predictions": "p.npz"}
                            for t in tasks for r in range(2)
                        ],
                    })
                    ledger.append("evo:bp", "round_finished", {
                        "generation": 0, "incumbent": "seed", "outcome": "baseline",
                    })
                    ledger.append("evo:bp", "template_attribution_checked", {
                        "generation": 0, "round_plan": "p0", "status": "complete",
                        "arms": {"incumbent": {"harness": "seed", "tasks": {
                            t.id: {"episode_count": 2, "episode_mean": inc_agent_score,
                                   "episode_over_template": inc_agent_score,
                                   "template": {"status": "ok", "score": 0.0}}
                            for t in tasks
                        }}},
                    })
                steps_run: list[int] = []

                def fake_ev(rid, gen, inc, view, snap, **kw):
                    st = kw["bootstrap_step"]
                    steps_run.append(st)
                    dig = f"c{st}"
                    return {
                        "session": {"status": "finished", "seconds": 5.0, "tokens": 100,
                                    "metered_tokens": 100, "final_text": f"step {st}"},
                        "candidates": [{
                            "name": "a", "status": "proposed", "ok": True, "digest": dig,
                            "harness": harnesses[dig], "agent": {"model": "m", "effort": "low"},
                            "changes": [{"path": "template/predictor.py", "patch": f"+# {dig}"}],
                            "summary": dig, "proposal": "", "problems": [], "warnings": [],
                        }],
                    }

                def fake_ft(rid, gen, jobs, snap, plan_id, *, bootstrap_step=None, **kw):
                    out = []
                    for h, role, name in jobs:
                        for t in tasks:
                            if h.digest == "seed":
                                sc = 0.0
                            elif group_scores_by_step and bootstrap_step in group_scores_by_step:
                                sc = group_scores_by_step[bootstrap_step][t.dataset]
                            else:
                                sc = step_scores[bootstrap_step]
                            out.append({
                                "episode": f"fast:b{bootstrap_step}:{h.digest}:{t.id}",
                                "task": t.id, "harness": h.digest, "role": role, "candidate": name,
                                "replicate": 0, "status": "finished", "score": sc,
                                "fast_track": True, "scored_start": True,
                                "predictions": "p.npz", "predictions_digest": f"pd_{h.digest}",
                                "probes": {
                                    "probe_passed": probe_rate >= 0.70, "probe_pass_rate": probe_rate,
                                    "probe_status": "passed" if probe_rate >= 0.70 else "failed",
                                    "failed_probes": [] if probe_rate >= 0.70 else ["p1"],
                                },
                                "diagnostics": {"passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"},
                            })
                    return out

                def fake_round(rid, v, st, *, graduated_candidate=None):
                    evo._log(rid, "round_started", {"generation": 1, "incumbent": "seed", "bootstrap_graduation": True})
                    evo._log(rid, "round_finished", {"generation": 1, "incumbent": "seed", "outcome": "kept"})

                with (
                    patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                    patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh_{h.digest}"),
                    patch("ecogym.evolution.loop._safe_behavior", side_effect=lambda h, d: f"beh_{d}"),
                    patch("ecogym.evolution.loop._guidance_digest", return_value="g0"),
                    patch("ecogym.episodes.expert.guidance", return_value=[]),
                    patch.object(evo, "_open_benches"),
                    patch.object(evo, "_measurement", return_value="m1"),
                    patch.object(evo, "_run_evolver_session", side_effect=fake_ev),
                    patch.object(evo, "_fast_track_templates", side_effect=fake_ft),
                    patch.object(evo, "_evaluation", side_effect=lambda e: _make_block_eval(stage, e["score"])),
                    patch.object(evo, "_round", side_effect=fake_round),
                ):
                    evo._rounds("evo:bp", stop=None)
                return steps_run, evo.view("evo:bp")

        # 1) Plateau at Step 2 (+0.003 < 0.005 while 0.223 > 0.15 and probes 0.86 >= 0.70) -> exits at Step 2!
        s_plat, v_plat = run_bootstrap_scenario({1: 0.220, 2: 0.223, 3: 0.224}, inc_agent_score=0.26)
        self.assertEqual(s_plat, [1, 2])
        self.assertTrue(v_plat["bootstrap_graduated"])
        self.assertEqual(v_plat["bootstrap_exit_reason"], "plateau_hard_gates_passed")

        # 2) V31 Pillar 5: multi-step early graduation requires margin >= BOOTSTRAP_EARLY_GRAD_MARGIN (+0.02);
        #    overall 0.265 >= inc_agent 0.240 + 0.02 (all groups strong, probes 0.85) -> exits at Step 2!
        s_r1, v_r1 = run_bootstrap_scenario(
            {1: 0.217, 2: 0.265, 3: 0.267},
            inc_agent_score=0.240,
            group_scores_by_step={
                1: {"gh": 0.18, "mc": 0.254},
                2: {"gh": 0.222, "mc": 0.308},
                3: {"gh": 0.226, "mc": 0.308},
            },
        )
        self.assertEqual(s_r1, [1, 2])
        self.assertTrue(v_r1["bootstrap_graduated"])

        # 3) Still climbing strongly at Step 2 (0.114 -> 0.207, +0.093 >= 0.005) -> continues to Step 3!
        s_climb, _ = run_bootstrap_scenario({1: 0.114, 2: 0.207, 3: 0.211}, inc_agent_score=0.263)
        self.assertEqual(s_climb, [1, 2, 3])

        # 4) Low probes (< min_probe_pass_rate=0.70) MUST NOT trigger plateau early-exit at Step 2!
        s_lowp, v_lowp = run_bootstrap_scenario({1: 0.220, 2: 0.223, 3: 0.224}, inc_agent_score=0.26, probe_rate=0.60)
        self.assertEqual(s_lowp, [1, 2, 3])
        self.assertFalse(v_lowp["bootstrap_graduated"])

    def test_fold_and_process_wire_bootstrap_evolvers_and_honor_discovery_cooldown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            with Ledger(lp) as ledger:
                ledger.append("evo:bf", "evolve_started", {
                    "seed": {"digest": "seed", "name": "seed"},
                    "suite": {"id": "s", "train": ["t0", "t1"]},
                    "config": EvolveConfig(suite="s", generations=5).to_dict(),
                })
                ledger.append("evo:bf", "round_started", {"generation": 0, "incumbent": "seed"})
                ledger.append("evo:bf", "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})
                ledger.append("evo:bf", "bootstrap_step_started", {
                    "step": 1, "max_steps": 3, "incumbent": "seed", "inc_agent_score": 0.25, "inc_tpl_score": 0.0,
                })
                ledger.append("evo:bf", "evolver_finished", {
                    "generation": 1, "bootstrap_step": 1, "status": "finished", "model": "deepseek-v4-pro",
                    "seconds": 300.0, "tokens": 5000, "metered_tokens": 2000, "final_text": "boot step 1 summary",
                    "method_research": {"discovery": {"status": "ok", "queries": ["neuralforecast"]}},
                })
                ledger.append("evo:bf", "bootstrap_step_finished", {
                    "step": 1, "max_steps": 3, "best_score": 0.21, "step_gain": 0.21,
                    "candidates": [{"name": "a", "label": "b1a", "digest": "d1", "det_score": 0.21}],
                    "completed": False, "graduated": False,
                })
                ledger.append("evo:bf", "bootstrap_step_started", {
                    "step": 2, "max_steps": 3, "incumbent": "seed", "inc_agent_score": 0.25, "inc_tpl_score": 0.0,
                })
                ledger.append("evo:bf", "evolver_finished", {
                    "generation": 1, "bootstrap_step": 2, "status": "finished", "model": "deepseek-v4-pro",
                    "seconds": 250.0, "tokens": 4000, "metered_tokens": 1500, "final_text": "boot step 2 summary",
                })
                ledger.append("evo:bf", "bootstrap_step_finished", {
                    "step": 2, "max_steps": 3, "best_score": 0.26, "step_gain": 0.05,
                    "candidates": [{"name": "a", "label": "b2a", "digest": "d2", "det_score": 0.26}],
                    "completed": True, "graduated": True, "exit_reason": "reached_agent_baseline",
                })
                ledger.append("evo:bf", "round_started", {
                    "generation": 1, "incumbent": "seed", "bootstrap_graduation": True,
                })
                ledger.append("evo:bf", "candidate_proposed", {
                    "generation": 1, "name": "a", "digest": "d2", "summary": "graduated",
                })
                ledger.append("evo:bf", "round_planned", {
                    "id": "p1", "generation": 1, "bootstrap_graduation": True,
                    "candidates": [{"name": "a", "digest": "d2"}],
                })
                ledger.append("evo:bf", "round_finished", {
                    "generation": 1, "incumbent": "seed", "adopted": None, "outcome": "kept",
                })
                view = fold(ledger.events("evo:bf"))

            # 1) fold attaches bootstrap_evolvers without double-counting in evolver_sessions()
            self.assertEqual(len(evolver_sessions(view)), 2)
            g1 = next(r for r in view["rounds"] if r["generation"] == 1)
            self.assertEqual(len(g1.get("bootstrap_evolvers") or ()), 2)
            self.assertIsNotNone(round_discovery(g1))
            self.assertIsNotNone((round_research(g1) or {}).get("discovery"))

            # 2) discovery.py respects 1-round cooldown in Gen 2 (NO redundant Gen 2 discovery!)
            self.assertFalse(should_discover_methods("autonomous", 2, view))

            # 3) process.evolver_session(view, 1) returns HTTP-200 payload (NOT None / 404!)
            self.assertIsNone(evolver_session(view, 0, steps=False))
            sess1 = evolver_session(view, 1, steps=False)
            self.assertIsNotNone(sess1)
            assert sess1 is not None
            self.assertTrue(sess1["bootstrap"])
            self.assertEqual(sess1["bootstrap_step"], 2)
            self.assertEqual(sess1["final_text"], "boot step 2 summary")
            self.assertEqual(len(sess1["bootstrap_steps"]), 2)
            self.assertEqual(sess1["session"]["model"], "deepseek-v4-pro")

            # Specific bootstrap step selectable via stage=1
            sess1_s1 = evolver_session(view, 1, steps=False, stage=1)
            self.assertIsNotNone(sess1_s1)
            assert sess1_s1 is not None
            self.assertEqual(sess1_s1["bootstrap_step"], 1)
            self.assertEqual(sess1_s1["final_text"], "boot step 1 summary")

    def test_relay_pick_stage_elites_does_not_overwrite_incumbent_fields_with_top_candidate(self) -> None:
        ranked = [
            {
                "name": "r1a", "label": "g2r1a", "digest": "d_r1a", "behavior": "b_r1a",
                "beats_incumbent": False, "mean_delta": 0.003342, "better": 3, "paired": 4, "total_tasks": 4,
            },
            {
                "name": "r1b", "label": "g2r1b", "digest": "d_r1b", "behavior": "b_r1b",
                "beats_incumbent": False, "mean_delta": -0.005, "better": 2, "paired": 4, "total_tasks": 4,
            },
        ]
        fallback = [
            {
                "digest": "d_seed", "behavior": "b_seed", "label": "seed",
                "role": "incumbent", "score": 0.25, "delta": 0.0,
            },
        ]
        elites = pick_stage_elites(ranked, k=1, fallback_elites=fallback, allow_stepping_stone=False)
        self.assertEqual(len(elites), 1)
        inc_entry = elites[0]
        self.assertEqual(inc_entry["digest"], "d_seed")
        self.assertEqual(inc_entry["role"], "incumbent")
        self.assertFalse(inc_entry["advanced"])
        # Incumbent keeps its OWN accurate fields (NOT overwritten by r1a's +0.003342 / 3/4!)
        self.assertEqual(inc_entry["mean_delta"], 0.0)
        self.assertEqual(inc_entry["better"], 0)
        self.assertEqual(inc_entry["paired"], 0)
        # Top candidate summary is stored cleanly in dedicated best_candidate_* fields
        self.assertAlmostEqual(inc_entry["best_candidate_delta"], 0.003342, places=6)
        self.assertEqual(inc_entry["best_candidate_better"], 3)
        self.assertEqual(inc_entry["best_candidate_paired"], 4)
        self.assertEqual(inc_entry["best_candidate_name"], "r1a")

    @unittest.skipUnless(
        all(p is not None and p.is_file() for p in (RUN1_LEDGER, RUN2_LEDGER, RUN3_LEDGER, RUN4_LEDGER)),
        "set ECOGYM_V17_AUDIT_ROOT to run optional live V17 audit ledger replays",
    )
    def test_real_v17_audit_ledgers_replay_fold_process_discovery_and_outlier_health(self) -> None:
        assert RUN1_LEDGER is not None and RUN2_LEDGER is not None
        assert RUN3_LEDGER is not None and RUN4_LEDGER is not None
        # 1) All 4 live runs: fold() populates Gen 1 discovery provenance & evolver_session(view, 1) returns non-None!
        for lp in (RUN1_LEDGER, RUN2_LEDGER, RUN3_LEDGER, RUN4_LEDGER):
            with Ledger(lp) as ledger:
                rid = sorted({ev.run_id for ev in ledger.events(kind="evolve_started")})[0]
                view = fold(ledger.events(rid))
            g1 = next(r for r in view["rounds"] if r["generation"] == 1)
            self.assertIsNotNone(round_discovery(g1), f"{lp.parent.parent.name}: Gen 1 missing discovery provenance")
            sess1 = evolver_session(view, 1, steps=False)
            self.assertIsNotNone(sess1, f"{lp.parent.parent.name}: evolver_session(view, 1) returned None (HTTP 404)")
            assert sess1 is not None
            self.assertTrue(sess1.get("bootstrap"))
            # Run #2 specifically had redundant Gen 2 discovery; cooldown must now block it!
            if lp == RUN2_LEDGER:
                self.assertFalse(should_discover_methods("autonomous", 2, view))

        # 2) Run #4 real ledger: ep:9ed7a78e6ea1 (-0.7049, probes 0.375) rejected as reuse anchor
        with Ledger(RUN4_LEDGER) as ledger:
            rid4 = sorted({ev.run_id for ev in ledger.events(kind="evolve_started")})[0]
            view4 = fold(ledger.events(rid4))
        g1_r4 = next(r for r in view4["rounds"] if r["generation"] == 1)
        crash_ep = next(e for e in g1_r4["episodes"] if e.get("episode") == "ep:9ed7a78e6ea1")
        good_ep = next(e for e in g1_r4["episodes"] if e.get("episode") == "ep:7d0a839b9286")
        self.assertFalse(_episode_healthy_for_reuse(crash_ep))
        self.assertTrue(_episode_healthy_for_reuse(good_ep))

        # 3) Run #1 real ledger: pooled Gen 0 + Gen 1 incumbent has positive delta for Gen 1 cand a
        with Ledger(RUN1_LEDGER) as ledger:
            rid1 = sorted({ev.run_id for ev in ledger.events(kind="evolve_started")})[0]
            view1 = fold(ledger.events(rid1))
        g0_r1 = next(r for r in view1["rounds"] if r["generation"] == 0)
        g1_r1 = next(r for r in view1["rounds"] if r["generation"] == 1)
        tasks_r1 = [SimpleNamespace(id=tid, dataset="ds") for tid in view1["suite"]["train"]]
        suite_r1 = SimpleNamespace(
            id="cd", title="cd", train=[t.id for t in tasks_r1], holdout=[], digest="sd",
            gates=SuiteGates(min_delta=0.005, confidence=0.95, test="signed_rank"),
            tasks=lambda _: tasks_r1,
        )
        with tempfile.TemporaryDirectory() as tmp, patch("ecogym.evolution.loop.suite_spec", return_value=suite_r1):
            evo1 = Evolution(EvolveConfig(suite="cd", repeats=2, early_prune=True), Path(tmp) / "l.sqlite3")
        pool_r1: dict[str, list[dict]] = {}
        for e in (*g0_r1["episodes"], *(ep for ep in g1_r1["episodes"] if ep.get("role") == "incumbent")):
            pool_r1.setdefault(e["task"], []).append(e)
        wave1_r1 = [e for e in g1_r1["episodes"] if e.get("status") != "pruned"]
        jobs_r1 = [(_fake_harness("seed", "s"), "incumbent", None), (_fake_harness("a", "a"), "candidate", "a")]
        self.assertNotIn("a", evo1._prunable_candidates(wave1_r1, jobs_r1, incumbent_pool=pool_r1))
        self.assertNotIn("a", evo1._prunable_candidates(wave1_r1, jobs_r1))


if __name__ == "__main__":
    unittest.main()
