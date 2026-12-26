"""Comprehensive V21 regression tests for outer evolution loop (``loop.py``) and relay scheduler (``relay.py``).

Covers all 4 V21 root-cause fixes:
1. [P0] Mode B ``_measurement()`` isolation from dynamic/transitive package installs + non-model-tools harness
   exemption via ``base_measurement`` (eliminates Run #2 Gen 0 32-episode discard).
2. [P0] ``auto_fast_track`` double-deadlock fix: drop ``any(template_only)`` in ``_fast_track_eligible_candidates``
   and remove ``keep_rate >= 60%`` gating from VOI ``eff_ucb < min_delta`` / ``mean_over <= 0`` (Run #3 fix).
3. [P0] Unified bootstrap graduation gate across early plateau, 2-step stall, and ``max_steps`` + probe-balance
   frontier ranking + specialist-preserving ``bootstrap_frontier`` persistence into post-bootstrap ``archive/``.
4. [P1] Incremental stochastic incumbent top-up until ``n_pool >= 4/task``, skip wasteful ``timed_out_empty``
   reruns after deterministic ``check_candidate`` gate rejections, tighter ``0.0`` naive-fallback & ``-0.15``
   peer-divergent crash reuse filter, and SD-aware ``R=1`` relay tail-loss guard.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.models.acquire import AcquiredResourceRegistry
from ecogym.episodes.workspace import SCORED_STAGE
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution import loop as loop_mod
from ecogym.evolution.loop import (
    _MODEL_CORE_RUNTIME_PACKAGES,
    BOOTSTRAP_EARLY_PLATEAU_MAX_GROUP_DEFICIT,
    STOCHASTIC_INCUMBENT_MIN_POOL_REPS,
    STOCHASTIC_INCUMBENT_REUSE_MAX_AGE,
    WEAK_START_THRESHOLD,
    Evolution,
    EvolveConfig,
    EvolverSettings,
    Snapshot,
    _auto_fast_track_status,
    _bootstrap_graduation_gate,
    _episode_healthy_for_reuse,
    _fast_track_eligible_candidates,
    _has_deterministic_gate_rejections,
    _select_bootstrap_frontier,
)
from ecogym.evolution.relay import (
    _relay_beats_incumbent,
    _relay_tail_loss_rejected,
    rank_stage_candidates,
    select_finalists,
)
from ecogym.harness import AgentOptions
from ecogym.kernel.ledger import Ledger
from ecogym.solvers import Genome
from ecogym.task.suite import SuiteGates

from .helpers import synthetic_bench


def _eval_with_score(stage, target_score: float) -> Evaluation:
    """Build an Evaluation whose ``score()`` equals ``target_score``."""

    base_err = stage.observed - stage.baseline
    scale = max(0.0, 1.0 - float(target_score))
    pred = stage.observed - scale * base_err
    return Evaluation(
        Genome("v21-test", {}),
        stage,
        pred,
        np.zeros(len(stage.cells), dtype=int),
    )


def _fake_harness(name: str, digest_val: str, root: Path | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        digest=digest_val,
        root=root,
        summary=name,
        agent=AgentOptions(model="m", reasoning_effort="low"),
    )


def _make_evo_harness_dir(base: Path, name: str, *, with_model_tools: bool = False) -> Path:
    hdir = base / name
    tpl = hdir / "template"
    tpl.mkdir(parents=True, exist_ok=True)
    if with_model_tools:
        (tpl / "model_tools.json").write_text(
            '{"schema": "ecogym.model-tools/1", "trainers": [{"alias": "m", "model_id": "tabm"}]}',
            encoding="utf-8",
        )
        (tpl / "predictor.py").write_text("import ecogym_models\n", encoding="utf-8")
    else:
        (tpl / "predictor.py").write_text("import numpy as np\n", encoding="utf-8")
    return hdir


class TestV21ModeBMeasurementIsolation(unittest.TestCase):
    """Req 1 [P0]: Restrict Mode B ``_measurement()`` to core base ABI & exempt non-model-tools harnesses."""

    def test_core_abi_whitelist_excludes_transitive_optional_packages(self) -> None:
        self.assertEqual(_MODEL_CORE_RUNTIME_PACKAGES, frozenset({"numpy", "scipy", "torch", "scikit-learn"}))
        for opt_pkg in (
            "statsmodels",
            "pyarrow",
            "pandas",
            "lightgbm",
            "xgboost",
            "catboost",
            "numba",
            "joblib",
            "safetensors",
            "onnxruntime",
            "torchvision",
            "torchaudio",
            "triton",
        ):
            self.assertNotIn(opt_pkg, _MODEL_CORE_RUNTIME_PACKAGES)

    def test_run2_dynamic_installs_preserve_measurement_and_seed_exempt_from_model_libraries(self) -> None:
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
                "scikit_learn-1.6.1.dist-info",
            ):
                (sp / core_dist).mkdir(parents=True)

            seed_root = _make_evo_harness_dir(root, "seed_h", with_model_tools=False)
            modeb_root = _make_evo_harness_dir(root, "modeb_h", with_model_tools=True)
            seed_h = _fake_harness("seed", "d_seed", root=seed_root)
            modeb_h = _fake_harness("modeb", "d_modeb", root=modeb_root)

            runtime = SimpleNamespace(
                python=fake_py,
                dsh=None,
                python_roots=(),
                model_python=fake_mpy,
                model_python_roots=(m_root,),
            )
            tasks = [SimpleNamespace(id="t0", dataset="g0"), SimpleNamespace(id="t1", dataset="g1")]
            suite = SimpleNamespace(
                id="demo", title="Demo", digest="sd", train=("t0", "t1"), holdout=(),
                gates=SuiteGates(), tasks=lambda _: tasks,
            )
            acq_dir = root / "acquired_models"
            with (
                patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir)}),
                patch.object(loop_mod, "suite_spec", return_value=suite),
                patch.object(loop_mod, "discover_runtime", return_value=runtime),
                patch.object(loop_mod, "measured_sources", return_value=[]),
            ):
                evo_b = Evolution(
                    EvolveConfig(suite="demo", repeats=2, reuse_incumbent=True, model_tools_enabled=True),
                    root / "l.sqlite3",
                )
                evo_b.benches = {t.id: SimpleNamespace(identity=f"b_{t.id}") for t in tasks}

                m0 = evo_b._measurement()
                base0 = evo_b._base_measurement()
                self.assertIsNotNone(base0)
                self.assertEqual(evo_b._measurement(seed_h), base0)
                self.assertEqual(evo_b._measurement(modeb_h), m0)
                self.assertNotEqual(m0, base0)

                # Exact Run #2 dynamic installs: neuralforecast + chronos-forecasting + transitive statsmodels/pyarrow!
                reg = AcquiredResourceRegistry(root=acq_dir)
                reg.record_package("neuralforecast", spec="neuralforecast==3.4.1", version="3.4.1")
                reg.record_package("chronos-forecasting", spec="chronos-forecasting==3.0.0", version="3.0.0")
                for transitive_dist in (
                    "neuralforecast-3.4.1.dist-info",
                    "chronos_forecasting-3.0.0.dist-info",
                    "statsmodels-0.14.4.dist-info",
                    "pyarrow-18.1.0.dist-info",
                    "pandas-2.2.3.dist-info",
                    "lightgbm-4.5.0.dist-info",
                    "xgboost-2.1.3.dist-info",
                    "safetensors-0.4.5.dist-info",
                    "triton-3.2.0.dist-info",
                ):
                    (sp / transitive_dist).mkdir(parents=True)

                # Measurement MUST remain 100% invariant after Run #2 installs!
                self.assertEqual(evo_b._measurement(), m0)
                self.assertEqual(evo_b._measurement(modeb_h), m0)
                self.assertEqual(evo_b._measurement(seed_h), base0)

                # Now upgrade a true core ABI package (torch) in MODEL_VENV:
                (sp / "torch-2.6.0+cu124.dist-info").rmdir()
                (sp / "torch-2.7.0+cu124.dist-info").mkdir(parents=True)
                m1 = evo_b._measurement()
                base1 = evo_b._base_measurement()
                self.assertNotEqual(m1, m0, "Core torch ABI change MUST flip Mode B measurement")
                self.assertEqual(evo_b._measurement(modeb_h), m1)
                self.assertEqual(base1, base0, "Core MODEL_VENV change MUST NOT flip base_measurement")
                self.assertEqual(evo_b._measurement(seed_h), base0)

                # Verify Gen 0 seed pool & reuse survive a MODEL_VENV torch upgrade while Mode B harness invalidates!
                g0_eps = [
                    {
                        "episode": f"ep:g0:{t.id}:{r}",
                        "task": t.id,
                        "harness": "d_seed",
                        "role": "incumbent",
                        "candidate": None,
                        "replicate": r,
                        "guidance": None,
                        "status": "finished",
                        "score": 0.25 + 0.01 * r,
                        "predictions": "p.npz",
                        "score_stage": SCORED_STAGE,
                        "score_status": "ok",
                        "score_limits_match": True,
                        "judge_protocol": evo_b._judge_protocol(),
                        "exit_code": 0,
                        "submissions": 2,
                        "scored_start": False,
                    }
                    for t in tasks
                    for r in range(4)
                ]
                g0_modeb_eps = [{**e, "episode": f"mb_{e['episode']}", "harness": "d_modeb"} for e in g0_eps]
                view = {
                    "rounds": [{
                        "generation": 0,
                        "finished": True,
                        "plan": {"measurement": m0, "base_measurement": base0},
                        "episodes": [*g0_eps, *g0_modeb_eps],
                    }]
                }
                snap = Snapshot(0, {t.id: None for t in tasks})
                with patch.object(evo_b, "_evaluation", return_value=object()):
                    seed_pool = evo_b._unbiased_incumbent_pool_entries(view, seed_h, snap, m1, generation=1)
                    seed_reused = evo_b._reusable_incumbent_episodes(view, seed_h, snap, m1, generation=1)
                    modeb_pool = evo_b._unbiased_incumbent_pool_entries(view, modeb_h, snap, m1, generation=1)
                    modeb_reused = evo_b._reusable_incumbent_episodes(view, modeb_h, snap, m1, generation=1)
                self.assertEqual({tid: len(v) for tid, v in seed_pool.items()}, {"t0": 4, "t1": 4})
                self.assertIsNotNone(seed_reused)
                self.assertEqual(modeb_pool, {})
                self.assertIsNone(modeb_reused)

                # Changing base runtime (e.g. bench identity) invalidates BOTH seed and Mode B harnesses!
                evo_b.benches["t0"] = SimpleNamespace(identity="b_t0_v2")
                m2 = evo_b._measurement()
                with patch.object(evo_b, "_evaluation", return_value=object()):
                    self.assertEqual(evo_b._unbiased_incumbent_pool_entries(view, seed_h, snap, m2, generation=1), {})
                    self.assertIsNone(evo_b._reusable_incumbent_episodes(view, seed_h, snap, m2, generation=1))


class TestV21AutoFastTrackDoubleDeadlock(unittest.TestCase):
    """Req 2 [P0]: Unblock Run #3 ``auto_fast_track`` double deadlock."""

    @staticmethod
    def _voi_view(
        overs: list[float],
        *,
        kept: int,
        total: int,
        tpl: float = 0.23,
        inc: str = "g2a",
    ) -> dict:
        n_tasks = len(overs)
        eps = [
            {
                "episode": f"ep:g5:{i}",
                "harness": inc,
                "role": "incumbent",
                "task": f"t{i % n_tasks}",
                "status": "finished",
                "score": tpl + overs[i % n_tasks],
                "predictions": f"p{i}.npz",
                "score_status": "ok",
                "scored_start": i < kept,
                "fast_track": False,
            }
            for i in range(total)
        ]
        t_map = {
            f"t{i}": {
                "episode_count": max(1, total // n_tasks),
                "episode_mean": tpl + overs[i],
                "episode_over_template": overs[i],
                "template": {"status": "ok", "score": tpl},
            }
            for i in range(n_tasks)
        }
        return {
            "incumbent": inc,
            "rounds": [{
                "generation": 5,
                "finished": True,
                "incumbent": inc,
                "incumbent_after": inc,
                "plan": {"fast_track": False},
                "episodes": eps,
                "template_attribution": {"arms": {"incumbent": {"harness": inc, "tasks": t_map}}},
            }],
        }

    def test_fast_track_eligible_accepts_all_trivial_doc_edits_without_requiring_any_pure_template_only(self) -> None:
        # Exact Run #3 Gen 2-7 case: BOTH candidates appended 1-2 lines to memory/lessons.md
        self.assertTrue(
            _fast_track_eligible_candidates([
                {"name": "a", "template_only": False, "trivial_doc_edit": True},
                {"name": "b", "template_only": False, "trivial_doc_edit": True},
            ])
        )
        self.assertTrue(
            _fast_track_eligible_candidates([
                {"name": "a", "template_only": False, "trivial_doc_edit": True},
            ])
        )
        self.assertTrue(
            _fast_track_eligible_candidates([
                {"name": "a", "template_only": True, "trivial_doc_edit": False},
                {"name": "b", "template_only": False, "trivial_doc_edit": True},
            ])
        )
        # Substantive non-template edit still exits fast-track
        self.assertFalse(
            _fast_track_eligible_candidates([
                {"name": "a", "template_only": False, "trivial_doc_edit": True},
                {"name": "b", "template_only": False, "trivial_doc_edit": False},
            ])
        )
        self.assertFalse(_fast_track_eligible_candidates([]))

    def test_auto_fast_track_triggers_on_low_ucb_or_nonpositive_voi_without_60pct_keep_gate(self) -> None:
        self.assertAlmostEqual(WEAK_START_THRESHOLD, 0.05, places=6)

        # 1) Exact Run #3 profile: keep = 3/8 (37.5% < 60%), EP-TPL = -0.0006, boot_ucb < 0.005 -> TRIGGERS!
        v_run3_ucb = self._voi_view([-0.0006, -0.0004, -0.0008, -0.0006], kept=3, total=8, tpl=0.238)
        ok_ucb, reason_ucb = _auto_fast_track_status(v_run3_ucb, min_delta=0.005)
        self.assertTrue(ok_ucb, reason_ucb)
        self.assertIn("UCB", reason_ucb)

        # 2) Low keep (25%) + cross-task noise pushes UCB >= 0.005, YET mean_over <= 0.0 & tpl > 0.05 -> TRIGGERS!
        v_run3_nonpos = self._voi_view([+0.015, -0.010, -0.004, -0.003], kept=2, total=8, tpl=0.228)
        ok_np, reason_np = _auto_fast_track_status(v_run3_nonpos, min_delta=0.005)
        self.assertTrue(ok_np, reason_np)
        self.assertTrue(("低增益饱和" in reason_np) or ("UCB" in reason_np), reason_np)

        # 3) Naive template (<= WEAK_START_THRESHOLD=0.05) stays False even with non-positive mean!
        v_weak_noisy = self._voi_view([+0.025, -0.020, -0.003, -0.003], kept=2, total=8, tpl=0.03)
        self.assertFalse(_auto_fast_track_status(v_weak_noisy, min_delta=0.005)[0])

        # 4) Genuine positive agent upside (mean_over > 0 and eff_ucb >= min_delta) -> stays False!
        v_positive = self._voi_view([+0.012, +0.008, +0.015, +0.009], kept=2, total=8, tpl=0.23)
        self.assertFalse(_auto_fast_track_status(v_positive, min_delta=0.005)[0])

        # 5) End-to-end Evolution._fast_track activates when both Run #3 deadlocks occur simultaneously!
        evo = Evolution.__new__(Evolution)
        evo.config = EvolveConfig(suite="mc2", generations=8, minutes=30.0, auto_fast_track=True)
        evo.suite = SimpleNamespace(gates=SuiteGates(min_delta=0.005, task_cap=0.03))
        cands = [
            {"name": "a", "template_only": False, "trivial_doc_edit": True},
            {"name": "b", "template_only": False, "trivial_doc_edit": True},
        ]
        self.assertTrue(evo._fast_track(6, cands, v_run3_ucb))
        self.assertTrue(evo._fast_track(6, cands, v_run3_nonpos))
        # V33: final generation follows principled VOI (stays fast-track when VOI confirms template dominance
        # and candidates only edit template/bounded docs; forces full agent episodes when non-template agent
        # instructions changed or agent has positive VOI over template).
        self.assertTrue(evo._fast_track(8, cands, v_run3_ucb))
        substantive_cands = [{"name": "a", "template_only": False, "trivial_doc_edit": False}]
        self.assertFalse(evo._fast_track(8, substantive_cands, v_run3_ucb))
        self.assertFalse(evo._fast_track(8, cands, v_positive))


class TestV21UnifiedBootstrapGraduationAndFrontier(unittest.TestCase):
    """Req 3 [P0]: Unify bootstrap graduation gate, probe-balance ranking, & post-bootstrap frontier persistence."""

    def test_unified_graduation_gate_blocks_run2_b2a_early_plateau_and_sub_baseline(self) -> None:
        self.assertAlmostEqual(BOOTSTRAP_EARLY_PLATEAU_MAX_GROUP_DEFICIT, 0.07, places=6)
        # Exact Run #2 b2a replay: det_score=0.2345, GH=0.0975 vs Gen 0 healthy GH=0.1735 (deficit=0.076 > 0.07)
        b2a = {
            "det_score": 0.2345,
            "task_scores": {"gh0": 0.0734, "gh1": 0.1216, "mc0": 0.365, "mc1": 0.378},
            "group_scores": {"gh": 0.0975, "mc": 0.3715},
            "hard_gates_passed": True,
        }
        ok_early, reason_early = _bootstrap_graduation_gate(
            b2a,
            inc_tpl_score=0.0,
            inc_agent_score=0.272,
            group_inc_agent={"gh": 0.1735, "mc": 0.3705},
            max_group_deficit=BOOTSTRAP_EARLY_PLATEAU_MAX_GROUP_DEFICIT,
            reason_prefix="plateau",
        )
        self.assertFalse(ok_early)
        self.assertEqual(reason_early, "plateau_group_deficit")

    def test_bootstrap_early_plateau_blocked_on_group_deficit_and_continues_to_step3(self) -> None:
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        tasks = [
            SimpleNamespace(id="gh0", dataset="gh", probes=("p1",)),
            SimpleNamespace(id="gh1", dataset="gh", probes=("p1",)),
            SimpleNamespace(id="mc0", dataset="mc", probes=("p1",)),
            SimpleNamespace(id="mc1", dataset="mc", probes=("p1",)),
        ]
        suite = SimpleNamespace(
            id="cd_boot", title="cd_boot", train=[t.id for t in tasks], holdout=[], digest="sd_boot",
            gates=SuiteGates(min_delta=0.005, min_probe_pass_rate=0.70),
            tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="cd_boot", generations=2, candidates=2, repeats=2, concurrency=2,
                bootstrap_max_steps=3, auto_fast_track=True,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {t.id: bench for t in tasks}
            run_id = "evo:v21:boot_unify"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                    "seed": {"digest": "seed", "behavior": "beh_seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed"})
                ledger.append(run_id, "round_planned", {"id": "p0", "generation": 0, "measurement": "m1"})
                ledger.append(run_id, "episodes_finished", {
                    "generation": 0,
                    "episodes": [
                        {
                            "episode": f"ep:g0:{t.id}", "task": t.id, "harness": "seed", "role": "incumbent",
                            "status": "finished", "score": 0.173 if t.dataset == "gh" else 0.371,
                            "predictions": "p.npz", "score_status": "ok",
                            "probes": {"probe_status": "passed", "probe_pass_rate": 0.82},
                        }
                        for t in tasks
                    ],
                })
                ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})
                ledger.append(run_id, "template_attribution_checked", {
                    "generation": 0,
                    "round_plan": "p0",
                    "arms": {
                        "incumbent": {
                            "harness": "seed",
                            "tasks": {
                                "gh0": {
                                    "episode_count": 4, "episode_mean": 0.173,
                                    "template": {"status": "ok", "score": 0.0},
                                },
                                "gh1": {
                                    "episode_count": 4, "episode_mean": 0.174,
                                    "template": {"status": "ok", "score": 0.0},
                                },
                                "mc0": {
                                    "episode_count": 4, "episode_mean": 0.370,
                                    "template": {"status": "ok", "score": 0.0},
                                },
                                "mc1": {
                                    "episode_count": 4, "episode_mean": 0.372,
                                    "template": {"status": "ok", "score": 0.0},
                                },
                            },
                        }
                    },
                })

            harnesses = {k: _fake_harness(k, k) for k in ("seed", "b1a", "b2a", "b3a", "b3b")}
            # Step 1 & Step 2: Run #2 b2a profile (plateau +0.002 < 0.005, BUT GH=0.0975 -> -0.076 deficit > 0.07!)
            # Step 3: b3a fixes GH (+0.193, probe=0.84) & b3b hits overall (+0.260, GH=0.175, MC=0.345, probe=0.71)!
            score_table = {
                "seed": {"gh0": 0.0, "gh1": 0.0, "mc0": 0.0, "mc1": 0.0},
                "b1a": {"gh0": 0.070, "gh1": 0.120, "mc0": 0.365, "mc1": 0.375},
                "b2a": {"gh0": 0.0734, "gh1": 0.1216, "mc0": 0.366, "mc1": 0.377},
                "b3a": {"gh0": 0.190, "gh1": 0.196, "mc0": 0.315, "mc1": 0.335},  # det=0.259, GH=0.193, probe=0.84!
                "b3b": {"gh0": 0.135, "gh1": 0.139, "mc0": 0.380, "mc1": 0.386},  # det=0.260, MC=0.383, probe=0.71!
            }
            probe_table = {"seed": 0.34, "b1a": 0.84, "b2a": 0.84, "b3a": 0.84, "b3b": 0.71}
            steps_seen: list[int] = []
            grad_seen: list[str | None] = []

            def fake_ev(rid, gen, inc, view, snap, **kwargs):
                st = kwargs["bootstrap_step"]
                steps_seen.append(st)
                picks = [("a", "b1a")] if st == 1 else ([("a", "b2a")] if st == 2 else [("a", "b3a"), ("b", "b3b")])
                return {
                    "session": {"status": "finished", "seconds": 3.0, "tokens": 50, "final_text": ""},
                    "candidates": [
                        {
                            "name": nm, "status": "proposed", "ok": True, "digest": dig,
                            "harness": harnesses[dig], "agent": asdict(harnesses[dig].agent),
                            "changes": [{"path": "template/predictor.py", "patch": f"+# {dig}"}],
                            "summary": dig, "proposal": "", "problems": [], "warnings": [],
                        }
                        for nm, dig in picks
                    ],
                }

            def fake_ft(rid, gen, jobs, snap, plan_id, *, bootstrap_step=None, **kw):
                return [
                    {
                        "episode": f"fast:b{bootstrap_step}:{h.digest}:{t.id}",
                        "task": t.id, "harness": h.digest, "role": role, "candidate": name,
                        "replicate": 0, "status": "finished", "score": score_table[h.digest][t.id],
                        "fast_track": True, "scored_start": True, "predictions": "p.npz",
                        "predictions_digest": f"pd_{h.digest}_{t.id}",
                        "probes": {
                            "probe_passed": probe_table[h.digest] >= 0.70,
                            "probe_pass_rate": probe_table[h.digest],
                            "probe_status": "passed" if probe_table[h.digest] >= 0.70 else "failed",
                            "failed_probes": [],
                        },
                        "diagnostics": {"passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"},
                    }
                    for h, role, name in jobs
                    for t in tasks
                ]

            def fake_round(rid, v, st, *, graduated_candidate=None):
                grad_seen.append(graduated_candidate["digest"] if graduated_candidate else None)
                evo._log(rid, "round_started", {"generation": st.generation, "incumbent": st.incumbent})
                evo._log(
                    rid, "round_finished",
                    {"generation": st.generation, "incumbent": st.incumbent, "outcome": "kept"},
                )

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
                patch.object(
                    evo, "_evaluation",
                    side_effect=lambda e: _eval_with_score(stage, score_table[e["harness"]][e["task"]]),
                ),
                patch.object(evo, "_round", side_effect=fake_round),
            ):
                evo._rounds(run_id, stop=None)

            # Step 2 MUST NOT prematurely graduate b2a with -0.076 GH deficit -> ran all 3 steps!
            self.assertEqual(steps_seen, [1, 2, 3])
            view = evo.view(run_id)
            self.assertTrue(view["bootstrap_completed"])
            self.assertTrue(view["bootstrap_graduated"])
            # V31 Pillar 1: naive seed escape uses protocol floor 0.70 (NOT episode ratchet 0.80),
            # so BOTH b3a (0.84 >= 0.70) and b3b (0.71 >= 0.70) clear the probe gate and b3b wins on higher det=0.260!
            self.assertEqual(grad_seen[0], "b3b")
            # Both b3a (overall + GH + probe) AND b3b (MC specialist!) are persisted in view["bootstrap_frontier"]!
            bf_digests = [item["digest"] for item in view["bootstrap_frontier"]]
            self.assertIn("b3a", bf_digests)
            self.assertIn("b3b", bf_digests)

            # Post-bootstrap Gen 2 _run_evolver_session MUST persist bootstrap_frontier & extra_archived!
            seen_ev_kwargs: list[dict] = []

            def capture_run_evolver(**kwargs):
                seen_ev_kwargs.append(kwargs)
                return {
                    "session": {"status": "finished", "seconds": 2.0, "tokens": 50, "final_text": ""},
                    "candidates": [],
                }

            settings = EvolverSettings(minutes=10.0, tokens=1000, model="m", candidates=2)
            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.evolution.loop.run_evolver", side_effect=capture_run_evolver),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
                patch.object(evo, "_gate", return_value=None),
            ):
                evo._run_evolver_session(
                    run_id, 2, harnesses["seed"], view, Snapshot(0, {t.id: None for t in tasks}),
                    settings=settings,
                )
            self.assertEqual(len(seen_ev_kwargs), 1)
            passed_bf = [item["digest"] for item in (seen_ev_kwargs[0].get("bootstrap_frontier") or ())]
            passed_arch = {h.digest for h in (seen_ev_kwargs[0].get("extra_archived") or {}).values()}
            self.assertIn("b3a", passed_bf)
            self.assertIn("b3b", passed_bf)
            self.assertIn("b3a", passed_arch)
            self.assertIn("b3b", passed_arch)

    def test_select_bootstrap_frontier_preserves_run1_b3a_specialist_alongside_overall_leader(self) -> None:
        cands = [
            {
                "label": "b3b", "digest": "d_b3b", "behavior": "beh_b3b", "det_score": 0.2590,
                "probe_pass_rate": 0.7170, "hard_gates_passed": True, "diag_passed": True,
                "group_scores": {"gh": 0.1748, "mc": 0.3433},
            },
            {
                "label": "b2b", "digest": "d_b2b", "behavior": "beh_b2b", "det_score": 0.2520,
                "probe_pass_rate": 0.7200, "hard_gates_passed": True, "diag_passed": True,
                "group_scores": {"gh": 0.1680, "mc": 0.3360},
            },
            {
                "label": "b3a", "digest": "d_b3a", "behavior": "beh_b3a", "det_score": 0.2215,
                "probe_pass_rate": 0.8344, "hard_gates_passed": True, "diag_passed": True,
                "group_scores": {"gh": 0.1929, "mc": 0.2500},
            },
        ]
        frontier = _select_bootstrap_frontier(
            cands,
            rank_fn=lambda it: (1 if it["hard_gates_passed"] else 0, it["det_score"]),
            inc_tpl_score=0.0,
            group_names=("gh", "mc"),
            base_width=2,
            max_saved=4,
        )
        labels = [it["label"] for it in frontier]
        self.assertEqual(labels[0], "b3b")
        self.assertIn("b3a", labels, "b3a (probe=83.44%, GH=+0.1929) MUST NOT be evicted by clone b2b!")

    def test_bootstrap_two_step_no_progress_respects_unified_graduation_gate(self) -> None:
        """2-step no_progress branch MUST NOT bypass quality/min-task/group-deficit graduation gate."""

        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        tasks = [
            SimpleNamespace(id="gh0", dataset="gh", probes=("p1",)),
            SimpleNamespace(id="gh1", dataset="gh", probes=("p1",)),
            SimpleNamespace(id="mc0", dataset="mc", probes=("p1",)),
            SimpleNamespace(id="mc1", dataset="mc", probes=("p1",)),
        ]
        suite = SimpleNamespace(
            id="cd_np", title="cd_np", train=[t.id for t in tasks], holdout=[], digest="sd_np",
            gates=SuiteGates(min_delta=0.005, min_probe_pass_rate=0.70),
            tasks=lambda _: tasks,
        )
        # Step 1: det=0.200 (gain=+0.004 over seed_tpl=0.196 -> wait: seed_tpl=0.0, so make Step 1=0.008, Step 2=0.014?
        # No, for 2-step no_progress with bh_score >= plateau_grad_floor, we need Step 2 & Step 3 gains < 0.010
        # while best_hard has a catastrophic task collapse (-0.08 < -0.05)!)
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="cd_np", generations=1, candidates=1, repeats=2, concurrency=2,
                bootstrap_max_steps=4, auto_fast_track=True,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {t.id: bench for t in tasks}
            run_id = "evo:v21:boot_np"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                    "seed": {"digest": "seed", "behavior": "beh_seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed"})
                ledger.append(run_id, "round_planned", {"id": "p0", "generation": 0, "measurement": "m1"})
                ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})
                ledger.append(run_id, "template_attribution_checked", {
                    "generation": 0,
                    "round_plan": "p0",
                    "arms": {
                        "incumbent": {
                            "harness": "seed",
                            "tasks": {
                                t.id: {
                                    "episode_count": 4,
                                    "episode_mean": 0.20 if t.dataset == "gh" else 0.34,
                                    "template": {"status": "ok", "score": 0.0},
                                }
                                for t in tasks
                            },
                        }
                    },
                })
            harnesses = {k: _fake_harness(k, k) for k in ("seed", "c1", "c2", "c3")}
            # All 3 steps have gh0 = -0.08 (< -0.05 collapse!) while overall climbs 0.220 -> 0.226 -> 0.232
            # (Step 2 & Step 3 gains are +0.006 < 0.010 -> triggers 2-step no_progress exit at Step 3!)
            score_table = {
                "seed": {t.id: 0.0 for t in tasks},
                "c1": {"gh0": -0.08, "gh1": 0.320, "mc0": 0.320, "mc1": 0.320},  # det=0.220
                "c2": {"gh0": -0.08, "gh1": 0.328, "mc0": 0.328, "mc1": 0.328},  # det=0.226 (+0.006)
                "c3": {"gh0": -0.08, "gh1": 0.336, "mc0": 0.336, "mc1": 0.336},  # det=0.232 (+0.006)
            }
            steps_seen: list[int] = []
            grad_seen: list[str | None] = []

            def fake_ev(rid, gen, inc, view, snap, **kwargs):
                st = kwargs["bootstrap_step"]
                steps_seen.append(st)
                dig = f"c{st}"
                return {
                    "session": {"status": "finished", "seconds": 3.0, "tokens": 50, "final_text": ""},
                    "candidates": [{
                        "name": "a", "status": "proposed", "ok": True, "digest": dig,
                        "harness": harnesses[dig], "agent": asdict(harnesses[dig].agent),
                        "changes": [{"path": "template/predictor.py", "patch": f"+# {dig}"}],
                        "summary": dig, "proposal": "", "problems": [], "warnings": [],
                    }],
                }

            def fake_ft(rid, gen, jobs, snap, plan_id, *, bootstrap_step=None, **kw):
                return [
                    {
                        "episode": f"fast:b{bootstrap_step}:{h.digest}:{t.id}",
                        "task": t.id, "harness": h.digest, "role": role, "candidate": name,
                        "replicate": 0, "status": "finished", "score": score_table[h.digest][t.id],
                        "fast_track": True, "scored_start": True, "predictions": "p.npz",
                        "predictions_digest": f"pd_{h.digest}_{t.id}",
                        "probes": {
                            "probe_passed": True, "probe_pass_rate": 0.85,
                            "probe_status": "passed", "failed_probes": [],
                        },
                        "diagnostics": {"passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"},
                    }
                    for h, role, name in jobs
                    for t in tasks
                ]

            def fake_round(rid, v, st, *, graduated_candidate=None):
                grad_seen.append(graduated_candidate["digest"] if graduated_candidate else None)
                evo._log(rid, "round_started", {"generation": 1, "incumbent": "seed"})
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
                patch.object(
                    evo, "_evaluation",
                    side_effect=lambda e: _eval_with_score(stage, score_table[e["harness"]][e["task"]]),
                ),
                patch.object(evo, "_round", side_effect=fake_round),
            ):
                evo._rounds(run_id, stop=None)

            self.assertEqual(steps_seen, [1, 2, 3])
            view = evo.view(run_id)
            self.assertTrue(view["bootstrap_completed"])
            self.assertFalse(view["bootstrap_graduated"])
            self.assertEqual(view["bootstrap_exit_reason"], "plateau_task_collapse")
            self.assertEqual(grad_seen, [None])


class TestV21IncumbentTopUpTimeoutGuardReuseFilterAndRelaySD(unittest.TestCase):
    """Req 4 [P1]: Incumbent n_pool>=4 top-up, timed_out_empty gate guard, tighter crash filter, SD-aware relay."""

    def test_4a_incremental_incumbent_topup_runs_from_age1_until_pool_reaches_4(self) -> None:
        self.assertEqual(STOCHASTIC_INCUMBENT_MIN_POOL_REPS, 4)
        tasks = [SimpleNamespace(id=f"t{i}", dataset="mc") for i in range(4)]
        suite = SimpleNamespace(
            id="mc2", title="mc2", train=[t.id for t in tasks], holdout=[], digest="sd",
            gates=SuiteGates(), tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            # V31 Pillar 5: concurrency >= 2 * len(tasks) (8 >= 8) activates STOCHASTIC_INCUMBENT_MIN_POOL_REPS = 4
            cfg = EvolveConfig(suite="mc2", generations=8, candidates=2, repeats=2, concurrency=8, reuse_incumbent=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            g2a = _fake_harness("g2a", "d_g2a")
            snap = Snapshot(0, {t.id: None for t in tasks})

            def _round_eps(gen: int, reps: int, *, role: str = "incumbent", kept_start: bool = False) -> list[dict]:
                return [
                    {
                        "episode": f"ep:g{gen}:{t.id}:{r}",
                        "task": t.id, "harness": "d_g2a", "role": role,
                        "candidate": "a" if role == "candidate" else None,
                        "replicate": r, "guidance": None, "status": "finished",
                        "score": 0.24, "predictions": "p.npz", "score_stage": SCORED_STAGE,
                        "score_status": "ok", "score_limits_match": True,
                        "judge_protocol": evo._judge_protocol(), "exit_code": 0, "submissions": 2,
                        "scored_start": kept_start,
                    }
                    for t in tasks
                    for r in range(reps)
                ]

            r2 = {"generation": 2, "finished": True, "plan": {"measurement": "m1"},
                  "episodes": _round_eps(2, 2, role="candidate")}
            r3 = {"generation": 3, "finished": True, "plan": {"measurement": "m1"},
                  "episodes": _round_eps(3, 2, role="incumbent")}
            r4 = {"generation": 4, "finished": True, "plan": {"measurement": "m1"},
                  "episodes": _round_eps(4, 1, role="incumbent")}
            r5 = {"generation": 5, "finished": True, "plan": {"measurement": "m1"},
                  "episodes": _round_eps(5, 1, role="incumbent")}

            with patch.object(evo, "_evaluation", return_value=object()):
                # Gen 4 (age=1, n_pool=2 < 4): MUST NOT blind-reuse; incremental refresh=1!
                v4 = {"rounds": [r2, r3]}
                self.assertIsNone(evo._reusable_incumbent_episodes(v4, g2a, snap, "m1", generation=4))
                self.assertIsNone(evo._targeted_incumbent_reuse_plan(v4, g2a, snap, "m1", generation=4))
                self.assertEqual(evo._incremental_incumbent_refresh_repeats(v4, g2a, snap, "m1", generation=4), 1)

                # Gen 5 (age=1, n_pool=3 < 4): STILL tops up with incremental refresh=1!
                v5 = {"rounds": [r2, r3, r4]}
                self.assertIsNone(evo._reusable_incumbent_episodes(v5, g2a, snap, "m1", generation=5))
                self.assertIsNone(evo._targeted_incumbent_reuse_plan(v5, g2a, snap, "m1", generation=5))
                self.assertEqual(evo._incremental_incumbent_refresh_repeats(v5, g2a, snap, "m1", generation=5), 1)

                # Gen 6 (age=1 since Gen 5 refresh, n_pool=4 >= 4): FULL REUSE cleanly unlocks!
                v6 = {"rounds": [r2, r3, r4, r5]}
                reused_6 = evo._reusable_incumbent_episodes(v6, g2a, snap, "m1", generation=6)
                self.assertIsNotNone(reused_6)
                assert reused_6 is not None
                self.assertEqual(reused_6[1], 5)
                self.assertEqual(len(reused_6[0]), 8)

                # Gen 7 (age=2 <= STOCHASTIC_INCUMBENT_REUSE_MAX_AGE): STILL reuses!
                self.assertIsNotNone(
                    evo._reusable_incumbent_episodes(
                        v6, g2a, snap, "m1", generation=5 + STOCHASTIC_INCUMBENT_REUSE_MAX_AGE
                    )
                )
                # Gen 8 (age=3 > STOCHASTIC_INCUMBENT_REUSE_MAX_AGE): expires -> refresh=1!
                self.assertIsNone(
                    evo._reusable_incumbent_episodes(
                        v6, g2a, snap, "m1", generation=5 + STOCHASTIC_INCUMBENT_REUSE_MAX_AGE + 1
                    )
                )

                # Gen 0 with R=4 (n_pool=4 from Day 1) immediately reuses at Gen 1!
                v_r4 = {
                    "rounds": [{
                        "generation": 0, "finished": True, "plan": {"measurement": "m1"},
                        "episodes": _round_eps(0, 4, role="incumbent"),
                    }]
                }
                self.assertIsNotNone(evo._reusable_incumbent_episodes(v_r4, g2a, snap, "m1", generation=1))

                # Partial n=3 on t0 and n=4 on t1..t3 -> targeted reuse refreshes ONLY t0!
                r0_partial = [
                    e for e in _round_eps(0, 4, role="incumbent")
                    if not (e["task"] == "t0" and e["replicate"] == 3)
                ]
                v_part = {
                    "rounds": [{
                        "generation": 0, "finished": True, "plan": {"measurement": "m1"},
                        "episodes": r0_partial,
                    }]
                }
                self.assertIsNone(evo._reusable_incumbent_episodes(v_part, g2a, snap, "m1", generation=1))
                targeted = evo._targeted_incumbent_reuse_plan(v_part, g2a, snap, "m1", generation=1)
                self.assertIsNotNone(targeted)
                assert targeted is not None
                self.assertEqual({e["task"] for e in targeted[0]}, {"t1", "t2", "t3"})
                self.assertEqual(targeted[1], {"t0": 1})

    def test_4b_skip_wasteful_timed_out_empty_rerun_after_deterministic_gate_rejections(self) -> None:
        deadlocked_outcome = {
            "session": {
                "status": "timeout", "seconds": 2400.0, "tokens": 500000, "metered_tokens": 200000,
                "llm_calls": 30, "answered_calls": 30, "failed_calls": 0, "stalled_seconds": 0.0,
                "final_text": "", "activity": {"tool_calls": {"check_candidate": 4}},
            },
            "candidates": [
                {"name": "a", "status": "invalid", "problems": ["反事实探针通过率 0.71 < 0.80"]},
                {"name": "b", "status": "invalid", "problems": ["反事实探针通过率 0.68 < 0.80"]},
            ],
        }
        self.assertTrue(_has_deterministic_gate_rejections(deadlocked_outcome))
        # Single invalid candidate with >=2 check_candidate calls also counts
        self.assertTrue(
            _has_deterministic_gate_rejections({
                "session": {"activity": {"tool_calls": {"check_candidate": 3}}},
                "candidates": [
                    {"name": "a", "status": "invalid", "problems": ["probe gate failed"]},
                    {"name": "b", "status": "unchanged", "problems": []},
                ],
            })
        )
        # Unchanged / collect_timed_out do NOT trigger gate-deadlock skip
        self.assertFalse(
            _has_deterministic_gate_rejections({
                "session": {"activity": {}},
                "candidates": [{"name": "a", "status": "unchanged"}],
            })
        )
        self.assertFalse(
            _has_deterministic_gate_rejections({
                "session": {"activity": {"tool_calls": {"check_candidate": 2}}},
                "candidates": [
                    {"name": "a", "status": "invalid", "problems": ["timeout"], "collect_timed_out": True},
                    {"name": "b", "status": "invalid", "problems": ["timeout"], "collect_timed_out": True},
                ],
            })
        )

        # End-to-end _run_evolver_session: stalled==0 + >=2 gate failures MUST NOT rerun!
        tasks = [SimpleNamespace(id="t0", dataset="g0")]
        suite = SimpleNamespace(
            id="s", title="s", train=["t0"], holdout=[], digest="sd",
            gates=SuiteGates(), tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(EvolveConfig(suite="s", generations=4), lp)
            inc = _fake_harness("seed", "seed")
            snap = Snapshot(0, {"t0": None})
            settings = EvolverSettings(model="deepseek-v4-pro", reasoning_effort="high", minutes=40.0)

            calls_deadlock = 0

            def fake_deadlock(**kwargs):
                nonlocal calls_deadlock
                calls_deadlock += 1
                return deadlocked_outcome

            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=fake_deadlock),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
                patch.object(evo, "_gate", return_value=None),
            ):
                res = evo._run_evolver_session("evo:dl", 2, inc, {"rounds": []}, snap, settings=settings)
            self.assertEqual(
                calls_deadlock, 1,
                "Must skip cold timed_out_empty rerun when gate-deadlocked at stalled=0!",
            )
            self.assertEqual(res["session"]["status"], "timeout")

            # Contrast: when stalled > 0 (provider stalls interrupted session), rerun STILL happens!
            calls_stalled = 0

            def fake_stalled(**kwargs):
                nonlocal calls_stalled
                calls_stalled += 1
                if calls_stalled == 1:
                    return {
                        **deadlocked_outcome,
                        "session": {**deadlocked_outcome["session"], "stalled_seconds": 600.0},
                    }
                return {
                    "session": {
                        "status": "finished", "seconds": 100.0, "tokens": 500,
                        "stalled_seconds": 0.0, "final_text": "ok",
                    },
                    "candidates": [{"name": "a", "status": "proposed", "harness": inc}],
                }

            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=fake_stalled),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
                patch.object(evo, "_gate", return_value=None),
            ):
                res_stalled = evo._run_evolver_session("evo:st", 2, inc, {"rounds": []}, snap, settings=settings)
            self.assertEqual(calls_stalled, 2)
            self.assertEqual(res_stalled["session"]["status"], "finished")

    def test_4c_tighter_reuse_crash_filter_catches_zero_fallbacks_and_run4_negative_outlier(self) -> None:
        healthy_peer = {
            "episode": "ep:peer",
            "task": "b1",
            "status": "finished",
            "exit_code": 0,
            "local_evaluations": 3,
            "submissions": 2,
            "score": 0.2193,
            "scored_start": False,
            "probes": {"probe_status": "passed", "probe_pass_rate": 0.90},
        }
        # 1) Normal finished local-gate-rejection 0.0 episodes (status="finished", exit_code=0,
        #    local_evaluations >= 1) are KEPT in V23 (#245 P1 #2) so incumbent baselines are not
        #    asymmetrically inflated, while genuine zero-eval / timeout / non-zero-exit degenerate 0.0
        #    episodes remain REJECTED!
        run1_zero = {
            "episode": "ep:d33ffd917af5",
            "task": "b1",
            "status": "finished",
            "exit_code": 0,
            "local_evaluations": 1,
            "submissions": 0,
            "scored_start": True,
            "start_local_score": 0.0,
            "score": 0.0,
        }
        self.assertTrue(_episode_healthy_for_reuse(run1_zero, peers=[run1_zero, healthy_peer]))
        run1_zero_degenerate = {**run1_zero, "local_evaluations": 0, "submissions": 0}
        self.assertFalse(_episode_healthy_for_reuse(run1_zero_degenerate, peers=[run1_zero_degenerate, healthy_peer]))
        run1_zero_timeout = {**run1_zero, "status": "timeout", "exit_code": 124}
        self.assertFalse(_episode_healthy_for_reuse(run1_zero_timeout, peers=[run1_zero_timeout, healthy_peer]))

        # 2) Normal finished low-probe 0.0 episode is KEPT, while zero-eval / timeout low-probe 0.0 is REJECTED!
        run2_zero = {
            "episode": "ep:r2_zero",
            "task": "b1",
            "status": "finished",
            "exit_code": 0,
            "local_evaluations": 2,
            "submissions": 1,
            "scored_start": False,
            "score": 0.0,
            "probes": {"probe_status": "failed", "probe_pass_rate": 0.40},
        }
        self.assertTrue(_episode_healthy_for_reuse(run2_zero, peers=[run2_zero, healthy_peer]))
        run2_zero_degenerate = {**run2_zero, "status": "timeout", "exit_code": 124, "scored_start": True}
        self.assertFalse(_episode_healthy_for_reuse(run2_zero_degenerate, peers=[run2_zero_degenerate, healthy_peer]))

        # 3) V30 Invariant 1 (Strict Ex-Ante Validity): cleanly finished negative-score episodes (exit_code=0,
        #    local_evaluations >= 1) are retained symmetrically on both arms (no hidden-score left-tail pruning!).
        run4_neg = {
            "episode": "ep:5deb550d",
            "task": "b1",
            "status": "finished",
            "exit_code": 0,
            "local_evaluations": 3,
            "submissions": 2,
            "scored_start": False,
            "score": -0.1897,
            "probes": {"probe_status": "passed", "probe_pass_rate": 0.85},
        }
        self.assertTrue(_episode_healthy_for_reuse(run4_neg, peers=[run4_neg, healthy_peer]))

        # 4) Legitimate non-crash boundaries remain healthy!
        # Non-naive 0.0 with good probes and scored_start=False -> KEPT
        self.assertTrue(
            _episode_healthy_for_reuse(
                {**run2_zero, "probes": {"probe_status": "passed", "probe_pass_rate": 0.90}},
                peers=[healthy_peer],
            )
        )
        # Peer <= 0.05 does NOT trigger rejection
        self.assertTrue(_episode_healthy_for_reuse(run1_zero, peers=[{**healthy_peer, "score": 0.04}]))
        self.assertTrue(_episode_healthy_for_reuse(run4_neg, peers=[{**healthy_peer, "score": 0.04}]))
        # Spread <= 0.35 (-0.18 vs +0.10 -> spread 0.28 <= 0.35) -> KEPT
        self.assertTrue(
            _episode_healthy_for_reuse(
                {**run4_neg, "score": -0.18},
                peers=[{**healthy_peer, "score": 0.10}],
            )
        )
        # Mild negative score >= -0.15 (-0.14 vs +0.30) -> KEPT
        self.assertTrue(
            _episode_healthy_for_reuse(
                {**run4_neg, "score": -0.14},
                peers=[{**healthy_peer, "score": 0.30}],
            )
        )

    def test_4d_sd_aware_relay_tail_loss_guard_preserves_catastrophic_ceiling(self) -> None:
        # 1) Direct _relay_tail_loss_rejected & _relay_beats_incumbent boundary checks
        # Non-catastrophic tail loss 0.080 (2.67 * 0.03) with hl=0.035 (< 0.5*0.080=0.040):
        # Without SD -> REJECTED!
        self.assertTrue(
            _relay_tail_loss_rejected(worst_loss=0.080, hl_delta=0.035, task_cap=0.03)
        )
        # With R=1, better=3/4 (0.75), high CD1 SD=0.08 -> relax=min(1.5*0.08, 0.03)=0.03 -> cap=0.09 -> PASSES!
        self.assertFalse(
            _relay_tail_loss_rejected(
                worst_loss=0.080, hl_delta=0.035, task_cap=0.03,
                worst_task_sd=0.08, candidate_replicates=1, better=3, paired=4,
            )
        )
        # Hard catastrophic ceiling > 3.5 * 0.03 = 0.105 ALWAYS REJECTED even with huge SD=0.25!
        self.assertTrue(
            _relay_tail_loss_rejected(
                worst_loss=0.108, hl_delta=0.080, task_cap=0.03,
                worst_task_sd=0.25, candidate_replicates=1, better=3, paired=4,
            )
        )
        # Relaxation capped at +1.0 * task_cap (2.0 + 1.0 = 3.0 * 0.03 = 0.090): 0.095 STILL REJECTED!
        self.assertTrue(
            _relay_tail_loss_rejected(
                worst_loss=0.095, hl_delta=0.035, task_cap=0.03,
                worst_task_sd=0.20, candidate_replicates=1, better=3, paired=4,
            )
        )
        # R=2 (multi-replicate) does NOT relax!
        self.assertTrue(
            _relay_tail_loss_rejected(
                worst_loss=0.080, hl_delta=0.035, task_cap=0.03,
                worst_task_sd=0.08, candidate_replicates=2, better=3, paired=4,
            )
        )
        # better < 0.75 * paired (2/4 split) does NOT relax!
        self.assertTrue(
            _relay_tail_loss_rejected(
                worst_loss=0.080, hl_delta=0.035, task_cap=0.03,
                worst_task_sd=0.08, candidate_replicates=1, better=2, paired=4,
            )
        )
        # Low SD (0.005) gives tiny relaxation (+0.0075 -> cap 0.0675 < 0.080) -> STILL REJECTED!
        self.assertTrue(
            _relay_tail_loss_rejected(
                worst_loss=0.080, hl_delta=0.035, task_cap=0.03,
                worst_task_sd=0.005, candidate_replicates=1, better=3, paired=4,
            )
        )

        # 2) End-to-end rank_stage_candidates -> select_finalists with CD1 noisy SD vs clean SD
        tasks = [SimpleNamespace(id=f"t{i}") for i in range(4)]
        cands = [{"name": "r1a", "label": "g2r1a", "digest": "d_a", "behavior": "b_a"}]
        baseline = {"t0": 0.15, "t1": 0.15, "t2": 0.35, "t3": 0.35}
        # Deltas: +0.038, +0.038, +0.038, -0.078 -> mean=+0.009 >= 0.005, hl=+0.038 < 0.5*0.078=0.039
        entries_r1 = [
            {"role": "candidate", "candidate": "r1a", "task": "t0", "status": "finished", "score": 0.188},
            {"role": "candidate", "candidate": "r1a", "task": "t1", "status": "finished", "score": 0.188},
            {"role": "candidate", "candidate": "r1a", "task": "t2", "status": "finished", "score": 0.388},
            {"role": "candidate", "candidate": "r1a", "task": "t3", "status": "finished", "score": 0.272},
        ]
        noisy_priors = {
            "t0": [0.13, 0.17, 0.14, 0.16],
            "t1": [0.13, 0.17, 0.14, 0.16],
            "t2": [0.33, 0.37, 0.34, 0.36],
            "t3": [0.26, 0.44, 0.28, 0.42],  # high SD ~ 0.093
        }
        clean_priors = {tid: [v - 0.004, v + 0.004, v - 0.003, v + 0.003] for tid, v in baseline.items()}

        ranked_noisy = rank_stage_candidates(
            cands, entries_r1, tasks, incumbent_baseline=baseline, incumbent_prior_scores=noisy_priors
        )
        self.assertTrue(ranked_noisy[0]["beats_incumbent"])
        fin_noisy = select_finalists(
            [{"stage": 1, "tasks": [t.id for t in tasks], "candidates": cands, "ranking": ranked_noisy}],
            limit=1, min_delta=0.005, task_cap=0.03,
        )
        self.assertEqual([c["digest"] for c in fin_noisy], ["d_a"])

        # Same deltas with clean low SD -> REJECTED in both rank_stage_candidates and select_finalists!
        ranked_clean = rank_stage_candidates(
            cands, entries_r1, tasks, incumbent_baseline=baseline, incumbent_prior_scores=clean_priors
        )
        self.assertFalse(ranked_clean[0]["beats_incumbent"])
        fin_clean = select_finalists(
            [{"stage": 1, "tasks": [t.id for t in tasks], "candidates": cands, "ranking": ranked_clean}],
            limit=1, min_delta=0.005, task_cap=0.03,
        )
        self.assertEqual(fin_clean, [])

        # Same deltas on R=2 candidate replicates -> NO SD relaxation -> REJECTED!
        entries_r2 = [*entries_r1, *entries_r1]
        ranked_r2 = rank_stage_candidates(
            cands, entries_r2, tasks, incumbent_baseline=baseline, incumbent_prior_scores=noisy_priors
        )
        self.assertFalse(ranked_r2[0]["beats_incumbent"])

        # Direct _relay_beats_incumbent accepts SD-relaxed R=1 while rejecting catastrophic -0.110
        self.assertTrue(
            _relay_beats_incumbent(
                paired=4, better=3, mean_delta=0.009, hl_delta=0.038, robust_delta=-0.0395,
                total_tasks=4, min_delta=-0.078, practical_delta=0.005, task_cap=0.03,
                worst_task_sd=0.09, candidate_replicates=1,
            )
        )
        self.assertFalse(
            _relay_beats_incumbent(
                paired=4, better=3, mean_delta=0.030, hl_delta=0.060, robust_delta=-0.0495,
                total_tasks=4, min_delta=-0.110, practical_delta=0.005, task_cap=0.03,
                worst_task_sd=0.20, candidate_replicates=1,
            )
        )


if __name__ == "__main__":
    unittest.main()
