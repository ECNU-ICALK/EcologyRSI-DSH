"""V31 WS-5 unit & regression tests: Pillar 1 (naive-seed probe plumbing in loop/relay),
Pillar 2 (zero-piggybacking co-evolution, deleting Gen-1+ sticky force_template_only, select_local_finalists),
and Pillar 5 (velocity, bootstrap calibration, concurrency-aware incumbent pool, MIN_STAGE_MINUTES=20,
and wave-max guaranteed zero-leakage holdout verification)."""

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

from ecogym.evaluation.harness import Evaluation
from ecogym.evolution.evidence import write_evidence
from ecogym.evolution.loop import (
    BOOTSTRAP_COLD_START_MULTI_DOMAIN_MAX_MINUTES,
    BOOTSTRAP_EARLY_GRAD_MARGIN,
    BOOTSTRAP_STEP_MAX_MINUTES,
    TRIVIAL_DOC_SHELL_MAX_LINES_BY_PATH,
    VOI_REPROBE_CUMULATIVE_GAIN,
    VOI_REPROBE_INTERVAL,
    Evolution,
    EvolveConfig,
    Snapshot,
    State,
    _fast_track_eligible_candidates,
    _is_trivial_doc_only_shell_edit,
)
from ecogym.evolution.relay import (
    MIN_STAGE_MINUTES,
    _evaluate_relay_constraints,
    effective_relay_stages,
    effective_stage_minutes,
    pick_stage_elites,
    pick_stage_leader,
    rank_stage_candidates,
    select_finalists,
    select_local_finalists,
)
from ecogym.harness import AgentOptions, Harness
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_task


def _make_harness(digest_id: str, root: Path | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        digest=digest_id,
        name=digest_id,
        summary="",
        agent=AgentOptions(model="fake/model", reasoning_effort="low"),
        root=root,
    )


def _eval_with_score(stage, target_score: float, *, label: str = "e") -> Evaluation:
    alpha = 1.0 - float(target_score)
    predicted = stage.observed + alpha * (stage.baseline - stage.observed)
    unscored = np.zeros(len(stage.cells), dtype=int)
    return Evaluation(Genome(f"{label}_{target_score:.6f}"), stage, predicted, unscored)


def _make_ep(
    eid: str,
    task_id: str,
    score: float,
    *,
    harness: str = "seed_dig",
    role: str = "incumbent",
    candidate: str | None = None,
    rep: int = 0,
    fast_track: bool = False,
    scored_start: bool = False,
    probes: dict | None = None,
    diagnostics: dict | None = None,
    predictions: str | None = None,
) -> dict:
    ep: dict = {
        "episode": eid,
        "task": task_id,
        "harness": harness,
        "role": role,
        "candidate": candidate,
        "replicate": rep,
        "guidance": None,
        "status": "finished",
        "score": float(score),
        "score_status": "ok",
        "score_rejudged": False,
        "score_limits_match": True,
        "score_stage": "model_selection",
        "scored_start": scored_start,
        "fast_track": fast_track,
        "seconds": 30.0,
        "tokens": 1000,
        "predictions": predictions or f"/tmp/{eid.replace(':', '_')}.npz",
        "predictions_digest": f"pd_{eid}",
    }
    if probes is not None:
        ep["probes"] = probes
    if diagnostics is not None:
        ep["diagnostics"] = diagnostics
    if predictions is not None:
        ep["predictions"] = predictions
    return ep


def _smoke_entry(deltas: dict[str, tuple[float, float]]) -> dict:
    return {
        "tasks": {
            tid: {"status": "ok", "score": cand_s, "incumbent_score": inc_s}
            for tid, (cand_s, inc_s) in deltas.items()
        }
    }


def _create_real_harness_dir(
    base_dir: Path,
    *,
    instructions_text: str = "# Instructions\nFollow local selection faithfully.\n",
    lessons_text: str = "# Lessons\n- Baseline recorded.\n",
    predictor_text: str = "def predict(df, horizon):\n    return 0.0\n",
) -> Harness:
    root = base_dir / "harness"
    (root / "template").mkdir(parents=True, exist_ok=True)
    (root / "memory").mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        'name = "test_h"\nsummary = "test"\n[agent]\nmodel = "fake/model"\nreasoning_effort = "low"\n',
        encoding="utf-8",
    )
    (root / "instructions.md").write_text(instructions_text, encoding="utf-8")
    (root / "memory" / "lessons.md").write_text(lessons_text, encoding="utf-8")
    (root / "template" / "predictor.py").write_text(predictor_text, encoding="utf-8")
    return Harness.load(root)


# ---------------------------------------------------------------------------
# 1. Pillar 1 — Naive-Seed Probe Plumbing (loop.py & relay.py)
# ---------------------------------------------------------------------------


class TestPillar1NaiveSeedProbePlumbing(unittest.TestCase):
    def _make_loop(self, tmp: str, *, tasks=None, gates=None, **cfg_kw) -> tuple[Evolution, list]:
        tasks = tasks or [synthetic_task(id=f"t{i}", dataset="d0") for i in range(4)]
        suite = SimpleNamespace(
            id="s_p1",
            title="s_p1",
            train=[t.id for t in tasks],
            holdout=[],
            digest="sd_p1",
            gates=gates
            or SuiteGates(
                min_delta=0.005,
                task_cap=0.03,
                require_probes=True,
                min_probe_pass_rate=0.70,
                probe_regression_tol=0.02,
            ),
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        cfg = EvolveConfig(suite="s_p1", **cfg_kw)
        with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
            evo = Evolution(cfg, Path(tmp) / "ledger.sqlite3")
        return evo, tasks

    def test_incumbent_is_naive_template_visible_identity_only_never_hidden_scores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evo, _ = self._make_loop(tmp)

            # 1) incumbent == seed digest -> True
            view_seed = {"seed": {"digest": "seed_d"}, "incumbent": "seed_d", "rounds": []}
            self.assertTrue(evo._incumbent_is_naive_template(view_seed))

            # 2) incumbent != seed digest, recorded visible local smoke <= 0.05 -> True
            view_weak_local = {
                "seed": {"digest": "seed_d"},
                "incumbent": "h_weak",
                "rounds": [{
                    "generation": 1,
                    "finished": True,
                    "incumbent_after": "h_weak",
                    "candidates": [{
                        "digest": "h_weak",
                        "smoke": {"tasks": {"t0": {"score": 0.03}, "t1": {"score": 0.05}}},
                    }],
                }],
            }
            self.assertTrue(evo._incumbent_is_naive_template(view_weak_local))

            # 3) incumbent != seed digest, recorded visible local smoke > 0.05 -> False
            view_strong_local = {
                "seed": {"digest": "seed_d"},
                "incumbent": "h_strong",
                "rounds": [{
                    "generation": 1,
                    "finished": True,
                    "incumbent_after": "h_strong",
                    "candidates": [{
                        "digest": "h_strong",
                        "smoke": {"tasks": {"t0": {"score": 0.22}, "t1": {"score": 0.28}}},
                    }],
                }],
            }
            self.assertFalse(evo._incumbent_is_naive_template(view_strong_local))

            # 4) incumbent != seed digest with ONLY hidden SCORED_STAGE scores (0.01) and NO local smoke -> False!
            view_hidden_only = {
                "seed": {"digest": "seed_d"},
                "incumbent": "h_hidden",
                "rounds": [{
                    "generation": 1,
                    "finished": True,
                    "incumbent_after": "h_hidden",
                    "episodes": [_make_ep("ep:1", "t0", 0.01, harness="h_hidden", fast_track=True)],
                    "template_attribution": {
                        "arms": {
                            "incumbent": {
                                "harness": "h_hidden",
                                "tasks": {"t0": {"template": {"status": "ok", "score": 0.01}}},
                            }
                        }
                    },
                    "candidates": [{"digest": "h_hidden"}],
                }],
            }
            self.assertFalse(evo._incumbent_is_naive_template(view_hidden_only))

            # 5) None view -> False
            self.assertFalse(evo._incumbent_is_naive_template(None))

    def test_outer_round_seed_escape_and_non_naive_non_regression(self) -> None:
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        probe_decl = (SimpleNamespace(name="p0"),)
        tasks = [
            SimpleNamespace(id=f"g0:t{i}", dataset="g0", probes=probe_decl, diagnostics=())
            for i in range(4)
        ]

        def _run_round_case(
            tmp_dir: str,
            *,
            seed_dig: str,
            inc_dig: str,
            inc_probe_rate: float,
            inc_ac_rate: float,
            cand_probe_rate: float,
            cand_ac_rate: float,
        ) -> dict:
            evo, _ = self._make_loop(
                tmp_dir,
                tasks=tasks,
                generations=5,
                candidates=1,
                repeats=1,
                template_fast_track=True,
                auto_fast_track=False,
            )
            evo.benches = {t.id: bench for t in tasks}
            run_id = f"evo:p1:{inc_dig}"
            with Ledger(evo.ledger_path) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": evo.config.to_dict(),
                    "suite": {"id": evo.suite.id, "train": evo.suite.train, "digest": evo.suite.digest},
                    "seed": {"digest": seed_dig, "behavior": f"b_{seed_dig}", "name": "seed"},
                })
            inc_h = _make_harness(inc_dig)
            cand_h = _make_harness("cand_dig")

            def _fake_ft(_rid, _gen, jobs, _snap, _pid, **kw):
                out = []
                for h_obj, role, cname in jobs:
                    for t in (kw.get("tasks") or tasks):
                        eid = f"fast:{role}:{cname or 'inc'}:{t.id}"
                        sc = 0.3457 if role == "candidate" else 0.3000
                        evo._evaluations[eid] = _eval_with_score(stage, sc, label=eid)
                        pr = cand_probe_rate if role == "candidate" else inc_probe_rate
                        ac = cand_ac_rate if role == "candidate" else inc_ac_rate
                        out.append(_make_ep(
                            eid, t.id, sc, harness=h_obj.digest, role=role, candidate=cname,
                            fast_track=True,
                            probes={
                                "probe_pass_rate": pr,
                                "probe_passed": pr >= 1.0,
                                "probe_status": "passed" if pr >= 1.0 else "failed",
                                "active_control_pass_rate": ac,
                                "active_control_total": 10,
                            },
                        ))
                return out

            view = {
                "seed": {"digest": seed_dig, "name": "seed"},
                "incumbent": inc_dig,
                "rounds": (
                    []
                    if inc_dig == seed_dig
                    else [{
                        "generation": 1,
                        "finished": True,
                        "incumbent_after": inc_dig,
                        "candidates": [{"digest": inc_dig, "smoke": {"score": 0.28}}],
                    }]
                ),
            }
            with (
                patch("ecogym.evolution.loop.resolve", return_value=inc_h),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"b_{h.digest}"),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_measurement", return_value="m_p1"),
                patch.object(evo, "_base_measurement", return_value=None),
                patch.object(evo, "_orchestration_digest", return_value="o_p1"),
                patch.object(evo, "_propose", return_value=[{
                    "name": "a", "digest": "cand_dig", "harness": cand_h, "template_only": True,
                }]),
                patch.object(evo, "_fast_track_templates", side_effect=_fake_ft),
                patch.object(evo, "_record_round_playbook", return_value=None),
            ):
                evo._round(run_id, view, State(1 if inc_dig == seed_dig else 2, inc_dig, set(), ()))

            with Ledger(evo.ledger_path) as ledger:
                comp = ledger.events(run_id, "candidate_compared")
            self.assertEqual(len(comp), 1)
            return comp[0].body["decision"]

        # (a) Seed escape: seed episodes had 0.953 probes, candidate has 0.847 / ac=0.80 -> ADOPTS cleanly!
        with tempfile.TemporaryDirectory() as tmp_a:
            dec_a = _run_round_case(
                tmp_a, seed_dig="seed_d", inc_dig="seed_d",
                inc_probe_rate=0.953, inc_ac_rate=0.95,
                cand_probe_rate=0.847, cand_ac_rate=0.80,
            )
            self.assertTrue(dec_a["adopted"], dec_a)

        # (b) Seed escape single-group active-control floor: probe=0.90 but active_control=0.20 < 0.50 -> BLOCKED!
        with tempfile.TemporaryDirectory() as tmp_b:
            dec_b = _run_round_case(
                tmp_b, seed_dig="seed_d", inc_dig="seed_d",
                inc_probe_rate=0.953, inc_ac_rate=0.95,
                cand_probe_rate=0.90, cand_ac_rate=0.20,
            )
            self.assertFalse(dec_b["adopted"], dec_b)
            self.assertIn("probe", str(dec_b["reason"]))

        # (c) Non-naive incumbent: dropping active_control 0.85 -> 0.70 -> BLOCKED by non-regression!
        with tempfile.TemporaryDirectory() as tmp_c:
            dec_c = _run_round_case(
                tmp_c, seed_dig="seed_d", inc_dig="adopted_d",
                inc_probe_rate=0.90, inc_ac_rate=0.85,
                cand_probe_rate=0.88, cand_ac_rate=0.70,
            )
            self.assertFalse(dec_c["adopted"], dec_c)
            self.assertIn("probe", str(dec_c["reason"]))

    def test_relay_constraints_and_selection_honor_naive_seed_and_keep_strict_070_floor(self) -> None:
        inc_probes = {
            "t0": {"probe_pass_rate": 0.953, "active_control_pass_rate": 0.95, "active_control_total": 10},
            "t1": {"probe_pass_rate": 0.953, "active_control_pass_rate": 0.95, "active_control_total": 10},
        }
        cand_847 = {
            "t0": {"probe_pass_rate": 0.847, "active_control_pass_rate": 0.80, "active_control_total": 10},
            "t1": {"probe_pass_rate": 0.847, "active_control_pass_rate": 0.80, "active_control_total": 10},
        }
        cand_680 = {
            "t0": {"probe_pass_rate": 0.68, "active_control_pass_rate": 0.68, "active_control_total": 10},
            "t1": {"probe_pass_rate": 0.68, "active_control_pass_rate": 0.68, "active_control_total": 10},
        }
        cand_ac20 = {
            "t0": {"probe_pass_rate": 0.90, "active_control_pass_rate": 0.20, "active_control_total": 10},
            "t1": {"probe_pass_rate": 0.90, "active_control_pass_rate": 0.20, "active_control_total": 10},
        }

        # Naive seed escape: 0.847 / ac=0.80 passes protocol floor 0.70 (no 0.953 episode ratchet!)
        res_ok = _evaluate_relay_constraints(
            task_probes=cand_847, agg_probe=None, task_diags={}, agg_diag=None,
            required_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05,
            task_groups={"t0": "g0", "t1": "g0"}, min_group_probe_rate=None,
            incumbent_probes=inc_probes, incumbent_is_naive_template=True,
        )
        self.assertTrue(res_ok["feasible"], res_ok)
        self.assertTrue(res_ok["probe_feasible"], res_ok)

        # Hidden relay stays STRICT at 0.70 (mode="relay", screen_jitter_tol=0.0): 0.68 MUST fail!
        res_680 = _evaluate_relay_constraints(
            task_probes=cand_680, agg_probe=None, task_diags={}, agg_diag=None,
            required_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05,
            task_groups={"t0": "g0", "t1": "g0"}, min_group_probe_rate=None,
            incumbent_probes=inc_probes, incumbent_is_naive_template=True,
        )
        self.assertFalse(res_680["feasible"], res_680)
        self.assertFalse(res_680["probe_feasible"], res_680)

        # Single-group active-control floor enforced even under naive-seed escape: ac=0.20 MUST fail!
        res_ac20 = _evaluate_relay_constraints(
            task_probes=cand_ac20, agg_probe=None, task_diags={}, agg_diag=None,
            required_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05,
            task_groups={"t0": "g0", "t1": "g0"}, min_group_probe_rate=None,
            incumbent_probes=inc_probes, incumbent_is_naive_template=True,
        )
        self.assertFalse(res_ac20["feasible"], res_ac20)

        # Non-naive incumbent: ac=0.80 vs inc ac=0.95 fails calibrated non-regression!
        res_non_naive = _evaluate_relay_constraints(
            task_probes=cand_847, agg_probe=None, task_diags={}, agg_diag=None,
            required_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05,
            task_groups={"t0": "g0", "t1": "g0"}, min_group_probe_rate=None,
            incumbent_probes=inc_probes, incumbent_is_naive_template=False,
        )
        self.assertFalse(res_non_naive["feasible"], res_non_naive)

        # Threading through rank_stage_candidates -> pick_stage_leader -> pick_stage_elites -> select_finalists
        tasks = [synthetic_task(id="t0", dataset="g0"), synthetic_task(id="t1", dataset="g0")]
        cands = [{"name": "r1a", "label": "g1r1a", "digest": "d_a", "behavior": "b_a"}]
        entries = [
            _make_ep("e:inc:t0", "t0", 0.25, harness="seed_d", role="incumbent", probes=inc_probes["t0"]),
            _make_ep("e:inc:t1", "t1", 0.25, harness="seed_d", role="incumbent", probes=inc_probes["t1"]),
            _make_ep("e:a:t0", "t0", 0.30, harness="d_a", role="candidate", candidate="r1a", probes=cand_847["t0"]),
            _make_ep("e:a:t1", "t1", 0.30, harness="d_a", role="candidate", candidate="r1a", probes=cand_847["t1"]),
        ]
        ranked_naive = rank_stage_candidates(
            cands, entries, tasks,
            required_probe_pass_rate=0.70, incumbent_probes=inc_probes, incumbent_is_naive_template=True,
        )
        self.assertTrue(ranked_naive[0]["feasible"])
        leader = pick_stage_leader(
            ranked_naive, fallback_digest="seed_d", fallback_label="seed",
            required_probe_pass_rate=0.70, incumbent_probes=inc_probes, incumbent_is_naive_template=True,
        )
        self.assertTrue(leader["advanced"])
        self.assertEqual(leader["digest"], "d_a")
        elites = pick_stage_elites(
            ranked_naive, beam_width=2, fallback_elites=[{"digest": "seed_d", "label": "seed"}],
            required_probe_pass_rate=0.70, incumbent_probes=inc_probes, incumbent_is_naive_template=True,
        )
        self.assertEqual(elites[0]["digest"], "d_a")
        stage_rec = {
            "stage": 1, "tasks": ["t0", "t1"], "candidates": cands,
            "episodes": entries, "ranking": ranked_naive, "finished": True,
        }
        fins = select_finalists(
            [stage_rec], limit=1, required_probe_pass_rate=0.70,
            incumbent_probes=inc_probes, incumbent_is_naive_template=True,
        )
        self.assertEqual(len(fins), 1)
        self.assertEqual(fins[0]["digest"], "d_a")

    def test_run_evolver_session_forwards_seed_digest_when_supported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evo, tasks = self._make_loop(tmp, generations=3, candidates=1)
            inc = _make_harness("inc_d")
            snap = Snapshot(0, {t.id: None for t in tasks})
            view = {"seed": {"digest": "seed_dig_xyz", "name": "seed"}, "incumbent": "inc_d", "rounds": []}
            seen_seed_digests: list[str] = []

            def _fake_run_evolver_with_seed(*, seed_digest: str = "", **kw):
                seen_seed_digests.append(seed_digest)
                return {
                    "session": {"status": "finished", "seconds": 10.0, "tokens": 100, "metered_tokens": 100},
                    "candidates": [],
                }

            from ecogym.evolution.evolver import EvolverSettings

            settings = EvolverSettings(minutes=10.0, tokens=100_000, model="fake/m", candidates=1)
            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=_fake_run_evolver_with_seed),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_base_measurement", return_value=None),
            ):
                evo._run_evolver_session("evo:sd", 1, inc, view, snap, settings=settings)
            self.assertEqual(seen_seed_digests, ["seed_dig_xyz"])

            # Also verify graceful tolerance when run_evolver does not yet declare seed_digest
            seen_legacy: list[bool] = []

            def _fake_legacy_run_evolver(
                *, run_id, generation, incumbent, suite, tasks, benches, view, ledger_path, settings,
                repeats, episode_minutes, episode_tokens, model, limits, expert_text="", cancel=None,
                workers=4, method_research="internal", method_registry=None, local_selection="walk_forward",
                starting=None, starting_label=None, extra_archived=None, extra_known=None, relay_note="",
                allow_discovery=True, stage_tag="", inherited_discovery=None, fast_track_note="",
                shared_judged=None, shared_evals=None, local_evals=None, pre_evals=None, use_prior_runs=None,
            ):
                seen_legacy.append(True)
                return {
                    "session": {"status": "finished", "seconds": 5.0, "tokens": 50, "metered_tokens": 50},
                    "candidates": [],
                }

            with (
                patch("ecogym.evolution.loop.run_evolver", new=_fake_legacy_run_evolver),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_base_measurement", return_value=None),
            ):
                evo._run_evolver_session("evo:sd_legacy", 1, inc, view, snap, settings=settings)
            self.assertEqual(seen_legacy, [True])


# ---------------------------------------------------------------------------
# 2. Pillar 2 — Zero-Piggybacking Co-Evolution & select_local_finalists
# ---------------------------------------------------------------------------


class TestPillar2ZeroPiggybackingCoEvolutionAndLocalFinalists(unittest.TestCase):
    def test_auto_fast_track_force_template_only_is_false_for_all_gen1_plus(self) -> None:
        tasks = [synthetic_task(id=f"t{i}", dataset="d0") for i in range(4)]
        suite = SimpleNamespace(
            id="s_ft", title="s_ft", train=[t.id for t in tasks], holdout=[], digest="sd_ft",
            gates=SuiteGates(min_delta=0.005), tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg = EvolveConfig(suite="s_ft", generations=5, auto_fast_track=True, template_fast_track=False)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, Path(tmp) / "ledger.sqlite3")
            with patch.object(evo, "_auto_fast_track_state", return_value=(True, "template kept")):
                for gen in (1, 2, 3, 4, 5):
                    self.assertFalse(evo._auto_fast_track_force_template_only(gen, {}))
                # _fast_track_note must reflect V31 zero-piggybacking co-evolution (no sticky force_template_only=True)
                note = evo._fast_track_note(2, {})
                self.assertNotIn("force_template_only=True", note)
                self.assertIn("40", note)
                self.assertIn("15", note)

    def test_trivial_doc_bounds_and_clean_lint_route_fast_track_vs_agent_eval(self) -> None:
        self.assertEqual(TRIVIAL_DOC_SHELL_MAX_LINES_BY_PATH, {"memory/lessons.md": 40, "instructions.md": 15})
        tpl_edit = {"path": "template/predictor.py", "added": 12, "removed": 4, "patch": ""}

        # Bounded lessons (<= 40L) and instructions (<= 15L) paired with template edit -> True
        self.assertTrue(_is_trivial_doc_only_shell_edit(
            [tpl_edit, {"path": "memory/lessons.md", "added": 30, "removed": 10}], False
        ))
        self.assertTrue(_is_trivial_doc_only_shell_edit(
            [tpl_edit, {"path": "instructions.md", "added": 10, "removed": 5}], False
        ))
        self.assertTrue(_is_trivial_doc_only_shell_edit(
            [
                tpl_edit,
                {"path": "memory/lessons.md", "added": 40, "removed": 0},
                {"path": "instructions.md", "added": 15, "removed": 0},
            ],
            False,
        ))

        # Substantive edits (> 40L lessons, > 15L instructions, skills/, hooks/, [agent], or no template edit) -> False!
        self.assertFalse(_is_trivial_doc_only_shell_edit(
            [tpl_edit, {"path": "memory/lessons.md", "added": 41, "removed": 0}], False
        ))
        self.assertFalse(_is_trivial_doc_only_shell_edit(
            [tpl_edit, {"path": "instructions.md", "added": 16, "removed": 0}], False
        ))
        self.assertFalse(_is_trivial_doc_only_shell_edit(
            [tpl_edit, {"path": "skills/my_skill/SKILL.md", "added": 3, "removed": 0}], False
        ))
        self.assertFalse(_is_trivial_doc_only_shell_edit(
            [tpl_edit, {"path": "hooks/audit.py", "added": 2, "removed": 0}], False
        ))
        self.assertFalse(_is_trivial_doc_only_shell_edit(
            [tpl_edit, {"path": "memory/lessons.md", "added": 5, "removed": 0}], True
        ))
        self.assertFalse(_is_trivial_doc_only_shell_edit(
            [{"path": "memory/lessons.md", "added": 5, "removed": 0}], False
        ))

        # Real harness directory lint gates: PROMPT_BLOAT_CHARS, instruction_warnings, term_problems
        with tempfile.TemporaryDirectory() as tmp:
            clean_h = _create_real_harness_dir(Path(tmp) / "clean")
            self.assertTrue(_is_trivial_doc_only_shell_edit(
                [tpl_edit, {"path": "memory/lessons.md", "added": 10, "removed": 0}],
                False,
                harness=clean_h,
                forbidden_terms_list=("secret_site_xyz",),
            ))

            bloat_h = _create_real_harness_dir(Path(tmp) / "bloat", lessons_text="x" * 15_000)
            self.assertFalse(_is_trivial_doc_only_shell_edit(
                [tpl_edit, {"path": "memory/lessons.md", "added": 5, "removed": 0}],
                False,
                harness=bloat_h,
            ))

            warn_h = _create_real_harness_dir(
                Path(tmp) / "warn",
                instructions_text="# Rules\n只有最后一次已接受提交才评分。\n",
            )
            self.assertFalse(_is_trivial_doc_only_shell_edit(
                [tpl_edit, {"path": "instructions.md", "added": 2, "removed": 0}],
                False,
                harness=warn_h,
            ))

            term_h = _create_real_harness_dir(
                Path(tmp) / "term",
                lessons_text="# Lessons\nUse secret_site_xyz heuristics.\n",
            )
            self.assertFalse(_is_trivial_doc_only_shell_edit(
                [tpl_edit, {"path": "memory/lessons.md", "added": 2, "removed": 0}],
                False,
                harness=term_h,
                forbidden_terms_list=("secret_site_xyz",),
            ))

        # Fast-track routing: bounded linted doc rides fast-track; substantive shell edit routes to stochastic agents!
        self.assertTrue(_fast_track_eligible_candidates([
            {"name": "a", "template_only": True},
            {"name": "b", "template_only": False, "trivial_doc_edit": True},
        ]))
        self.assertFalse(_fast_track_eligible_candidates([
            {"name": "a", "template_only": True},
            {"name": "b", "template_only": False, "trivial_doc_edit": False},
        ]))

        # End-to-end _candidate_record + _fast_track check on real harness directories
        tasks = [synthetic_task(id=f"t{i}", dataset="d0") for i in range(4)]
        suite = SimpleNamespace(
            id="s_route", title="s_route", train=[t.id for t in tasks], holdout=[], digest="sd_route",
            gates=SuiteGates(min_delta=0.005), tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg = EvolveConfig(suite="s_route", generations=4, auto_fast_track=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, Path(tmp) / "l.sqlite3")
            inc_h = _create_real_harness_dir(Path(tmp) / "inc")
            doc_h = _create_real_harness_dir(
                Path(tmp) / "doc_ok", predictor_text="def predict(df, h):\n    return 1\n"
            )
            big_h = _create_real_harness_dir(
                Path(tmp) / "doc_big", predictor_text="def predict(df, h):\n    return 2\n"
            )
            body_doc, tpl_doc = evo._candidate_record(
                2,
                inc_h,
                {
                    "name": "a",
                    "status": "proposed",
                    "digest": doc_h.digest,
                    "harness": doc_h,
                    "agent": asdict(inc_h.agent),
                    "changes": [tpl_edit, {"path": "memory/lessons.md", "added": 25, "removed": 5, "patch": ""}],
                    "problems": [],
                    "warnings": [],
                },
                set(),
            )
            body_big, tpl_big = evo._candidate_record(
                2,
                inc_h,
                {
                    "name": "b",
                    "status": "proposed",
                    "digest": big_h.digest,
                    "harness": big_h,
                    "agent": asdict(inc_h.agent),
                    "changes": [tpl_edit, {"path": "instructions.md", "added": 20, "removed": 0, "patch": ""}],
                    "problems": [],
                    "warnings": [],
                },
                set(),
            )
            self.assertFalse(tpl_doc)
            self.assertTrue(body_doc.get("trivial_doc_edit"))
            self.assertFalse(tpl_big)
            self.assertFalse(body_big.get("trivial_doc_edit"))
            with patch.object(evo, "_auto_fast_track_state", return_value=(True, "template kept")):
                self.assertTrue(evo._fast_track(2, [{**body_doc, "template_only": tpl_doc}], {}))
                self.assertFalse(evo._fast_track(2, [{**body_big, "template_only": tpl_big}], {}))

    def test_select_local_finalists_never_preprunes_within_cap_and_ranks_non_degraded_ahead_over_cap(self) -> None:
        good_smoke = _smoke_entry({"t0": (0.25, 0.20), "t1": (0.26, 0.20), "t2": (0.24, 0.20), "t3": (0.25, 0.20)})
        bad_smoke = _smoke_entry({"t0": (0.12, 0.20), "t1": (0.14, 0.20), "t2": (0.15, 0.20), "t3": (0.13, 0.20)})
        cands_2 = [
            {"name": "a", "template_only": True, "smoke": good_smoke},
            {"name": "b", "template_only": True, "smoke": bad_smoke},
        ]
        # V40 RC-P0-2: ex-ante prune strictly degraded sibling `b` alongside positive non-degraded `a`
        # even when len(items) == 2 <= cap == 2 (preserving Bonferroni power on hidden eval!).
        kept_2, pruned_2 = select_local_finalists(cands_2, limit=2, total_tasks=4, prefer_template_only=True)
        self.assertEqual([c["name"] for c in kept_2], ["a"])
        self.assertEqual([c["name"] for c, _ in pruned_2], ["b"])

        # len(items) == 3 > cap == 2 -> non-degraded ranked strictly ahead, degraded pruned (preserving Bonferroni cap)
        cands_3 = [
            {"name": "a", "template_only": True, "smoke": good_smoke},
            {"name": "b", "template_only": True, "smoke": bad_smoke},
            {"name": "c", "template_only": True, "smoke": good_smoke},
        ]
        kept_3, pruned_3 = select_local_finalists(cands_3, limit=2, total_tasks=4, prefer_template_only=True)
        self.assertEqual([c["name"] for c in kept_3], ["a", "c"])
        self.assertEqual([c["name"] for c, _ in pruned_3], ["b"])

    def test_select_local_finalists_ft_pref_trivial_doc_and_material_full_harness_override(self) -> None:
        s_010 = _smoke_entry({"t0": (0.210, 0.200), "t1": (0.210, 0.200), "t2": (0.210, 0.200)})
        s_018 = _smoke_entry({"t0": (0.218, 0.200), "t1": (0.218, 0.200), "t2": (0.218, 0.200)})
        s_020 = _smoke_entry({"t0": (0.220, 0.200), "t1": (0.220, 0.200), "t2": (0.220, 0.200)})
        s_024 = _smoke_entry({"t0": (0.224, 0.200), "t1": (0.224, 0.200), "t2": (0.224, 0.200)})
        s_030 = _smoke_entry({"t0": (0.230, 0.200), "t1": (0.230, 0.200), "t2": (0.230, 0.200)})

        # (1) trivial_doc_edit is recognized by _is_ft_pref and stays preferred over non-materially-stronger full edit
        kept_td, _ = select_local_finalists(
            [
                {"name": "tpl", "template_only": True, "smoke": s_020},
                {"name": "doc", "template_only": False, "trivial_doc_edit": True, "smoke": s_018},
                {"name": "full", "template_only": False, "trivial_doc_edit": False, "smoke": s_024},
            ],
            limit=2,
            total_tasks=3,
            prefer_template_only=True,
        )
        self.assertEqual([c["name"] for c in kept_td], ["tpl", "doc"])

        # (2) Weaker template_only (+0.010) does NOT evict materially stronger full-harness (+0.030 > +0.025)!
        kept_override, pruned_override = select_local_finalists(
            [
                {"name": "tpl", "template_only": True, "beam_branch": 1, "smoke": s_010},
                {"name": "full_strong", "template_only": False, "beam_branch": 2, "smoke": s_030},
            ],
            limit=1,
            total_tasks=3,
            prefer_template_only=True,
        )
        self.assertEqual([c["name"] for c in kept_override], ["full_strong"])
        self.assertEqual([c["name"] for c, _ in pruned_override], ["tpl"])

        # (3) Marginal full-harness (+0.024 <= +0.010 + 0.015) does NOT break fast-track
        kept_marginal, _ = select_local_finalists(
            [
                {"name": "tpl", "template_only": True, "smoke": s_010},
                {"name": "full_marginal", "template_only": False, "smoke": s_024},
            ],
            limit=1,
            total_tasks=3,
            prefer_template_only=True,
        )
        self.assertEqual([c["name"] for c in kept_marginal], ["tpl"])


# ---------------------------------------------------------------------------
# 3. Pillar 5 — Velocity, Bootstrap Calibration, Pool, Relay & Holdout Reserve
# ---------------------------------------------------------------------------


class TestPillar5VelocityBootstrapPoolRelayAndHoldout(unittest.TestCase):
    def test_pillar5_constants_and_two_stage_relay_at_60m(self) -> None:
        self.assertEqual(MIN_STAGE_MINUTES, 20.0)
        self.assertEqual(effective_relay_stages(2, 60.0), 2)
        self.assertEqual(effective_relay_stages(2, 39.0), 1)
        s1 = effective_stage_minutes(60.0, 2, 1, front_load=True)
        s2 = effective_stage_minutes(60.0, 2, 2, front_load=True)
        self.assertGreaterEqual(s1, 20.0)
        self.assertGreaterEqual(s2, 20.0)
        self.assertAlmostEqual(s1 + s2, 60.0, places=1)

        self.assertEqual(BOOTSTRAP_STEP_MAX_MINUTES, 30.0)
        self.assertEqual(BOOTSTRAP_COLD_START_MULTI_DOMAIN_MAX_MINUTES, 35.0)
        self.assertEqual(BOOTSTRAP_EARLY_GRAD_MARGIN, 0.02)
        self.assertEqual(VOI_REPROBE_INTERVAL, 6)
        self.assertEqual(VOI_REPROBE_CUMULATIVE_GAIN, 0.04)

    def _run_bootstrap_scenario(
        self,
        *,
        max_steps: int,
        step_scores: list[float],
        inc_agent_score: float = 0.25,
        inc_tpl_score: float = 0.0,
    ) -> tuple[dict | None, dict, list[dict]]:
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        tasks = [
            synthetic_task(id="g1:t0", dataset="g1"),
            synthetic_task(id="g1:t1", dataset="g1"),
            synthetic_task(id="g2:t0", dataset="g2"),
            synthetic_task(id="g2:t1", dataset="g2"),
        ]
        suite = SimpleNamespace(
            id="s_boot", title="s_boot", train=[t.id for t in tasks], holdout=[], digest="sd_boot",
            gates=SuiteGates(min_delta=0.005, task_cap=0.03, require_probes=True, min_probe_pass_rate=0.70),
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="s_boot",
                generations=4,
                candidates=2,
                repeats=2,
                evolver_minutes=60.0,
                auto_fast_track=True,
                bootstrap_max_steps=max_steps,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {t.id: bench for t in tasks}
            run_id = "evo:boot_test"
            seed_h = _make_harness("seed_d")
            step_harnesses = {
                f"cand_s{i + 1}": _make_harness(f"cand_s{i + 1}")
                for i in range(len(step_scores))
            }
            all_h = {"seed_d": seed_h, **step_harnesses}

            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": suite.train, "digest": suite.digest},
                    "seed": {"digest": "seed_d", "behavior": "b_seed_d", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed_d"})
                ledger.append(run_id, "round_planned", {"id": "p0", "generation": 0, "measurement": "m0"})
                ledger.append(run_id, "episodes_finished", {
                    "generation": 0,
                    "episodes": [_make_ep(f"ep:0:{t.id}", t.id, inc_agent_score, harness="seed_d") for t in tasks],
                })
                ledger.append(run_id, "round_finished", {
                    "generation": 0, "incumbent": "seed_d", "adopted": None, "outcome": "baseline",
                })
                ledger.append(run_id, "template_attribution_checked", {
                    "generation": 0,
                    "round_plan": "p0",
                    "arms": {
                        "incumbent": {
                            "harness": "seed_d",
                            "tasks": {
                                t.id: {
                                    "episode_count": 2,
                                    "episode_mean": inc_agent_score,
                                    "template": {"status": "ok", "score": inc_tpl_score},
                                }
                                for t in tasks
                            },
                        }
                    },
                })

            step_counter = {"n": 0}

            def _fake_session(*_a, bootstrap_step=1, **_kw):
                step_counter["n"] += 1
                dig = f"cand_s{bootstrap_step}"
                return {
                    "session": {"status": "finished", "seconds": 12.0, "tokens": 100, "metered_tokens": 100},
                    "candidates": [{
                        "name": "a",
                        "status": "proposed",
                        "ok": True,
                        "digest": dig,
                        "harness": all_h[dig],
                        "agent": asdict(all_h[dig].agent),
                        "changes": [{"path": "template/predictor.py", "patch": "+x\n", "added": 1, "removed": 0}],
                        "summary": f"step {bootstrap_step}",
                        "proposal": f"step {bootstrap_step}",
                        "problems": [],
                        "warnings": [],
                    }],
                }

            def _fake_ft(_rid, _gen, jobs, _snap, _pid, *, bootstrap_step=1, **_kw):
                cand_score = step_scores[bootstrap_step - 1]
                out = []
                for h_obj, role, cname in jobs:
                    for t in tasks:
                        eid = f"fast:b{bootstrap_step}:{role}:{t.id}"
                        sc = inc_tpl_score if role == "incumbent" else cand_score
                        evo._evaluations[eid] = _eval_with_score(stage, sc, label=eid)
                        out.append(_make_ep(
                            eid, t.id, sc, harness=h_obj.digest, role=role, candidate=cname,
                            fast_track=True,
                            probes={
                                "probe_pass_rate": 0.90,
                                "probe_passed": True,
                                "probe_status": "passed",
                                "active_control_pass_rate": 0.90,
                                "active_control_total": 10,
                            },
                            diagnostics={"count": 1, "passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"},
                        ))
                return out

            with (
                patch("ecogym.evolution.loop.resolve", side_effect=all_h.get),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"b_{h.digest}"),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_measurement", return_value="m0"),
                patch.object(evo, "_base_measurement", return_value=None),
                patch.object(evo, "_orchestration_digest", return_value="o0"),
                patch.object(evo, "_run_evolver_session", side_effect=_fake_session),
                patch.object(evo, "_fast_track_templates", side_effect=_fake_ft),
            ):
                view0 = evo.view(run_id)
                grad = evo._run_bootstrap(run_id, view0, evo.state(view0))

            final_view = evo.view(run_id)
            with Ledger(lp) as ledger:
                step_evs = [ev.body for ev in ledger.events(run_id, "bootstrap_step_finished")]
            return grad, final_view, step_evs

    def test_bootstrap_single_step_weak_becomes_stepping_stone_and_strong_solo_graduates(self) -> None:
        # (i) max_steps == 1 below 0.85 * inc_agent_score (0.18 < 0.2125) -> stepping stone, NOT solo graduation!
        grad_weak, view_weak, evs_weak = self._run_bootstrap_scenario(
            max_steps=1, step_scores=[0.18], inc_agent_score=0.25, inc_tpl_score=0.0,
        )
        self.assertIsNone(grad_weak)
        self.assertEqual(len(evs_weak), 1)
        self.assertTrue(evs_weak[0]["completed"])
        self.assertFalse(evs_weak[0]["graduated"])
        self.assertEqual(evs_weak[0]["exit_reason"], "single_step_stepping_stone")
        self.assertTrue(view_weak["bootstrap_completed"])
        self.assertFalse(view_weak["bootstrap_graduated"])
        self.assertEqual(view_weak["bootstrap_exit_reason"], "single_step_stepping_stone")
        # Frontier keeps Step 1's best template archived as stepping stone for Gen 1's candidates=2 beam!
        self.assertEqual(len(view_weak["bootstrap_frontier"]), 1)
        self.assertEqual(view_weak["bootstrap_frontier"][0]["digest"], "cand_s1")

        # (ii) V34: max_steps == 1 at 0.85 * inc_agent_score (0.2125) with all hard gates & all tasks > 0
        #      graduates as variance-reduction cold_start_stepping_stone!
        grad_ss, view_ss, evs_ss = self._run_bootstrap_scenario(
            max_steps=1, step_scores=[0.2125], inc_agent_score=0.25, inc_tpl_score=0.0,
        )
        self.assertIsNotNone(grad_ss)
        self.assertEqual(grad_ss["digest"], "cand_s1")
        self.assertNotIn("cold_start_stepping_stone", grad_ss)
        self.assertTrue(evs_ss[0]["graduated"])
        self.assertEqual(evs_ss[0]["exit_reason"], "cold_start_stepping_stone")
        self.assertTrue(view_ss["bootstrap_graduated"])

        # (iii) max_steps == 1 with max_score >= inc_agent_score (0.255 >= 0.25) -> solo-graduates cleanly!
        grad_strong, view_strong, evs_strong = self._run_bootstrap_scenario(
            max_steps=1, step_scores=[0.255], inc_agent_score=0.25, inc_tpl_score=0.0,
        )
        self.assertIsNotNone(grad_strong)
        self.assertEqual(grad_strong["digest"], "cand_s1")
        self.assertTrue(evs_strong[0]["graduated"])
        self.assertTrue(view_strong["bootstrap_graduated"])

    def test_bootstrap_multi_step_noisy_tie_does_not_exit_early_at_step1(self) -> None:
        # max_steps == 2 with Step-1 noisy tie +0.0004 (< BOOTSTRAP_EARLY_GRAD_MARGIN = 0.02) -> continues to Step 2!
        grad, _view, evs = self._run_bootstrap_scenario(
            max_steps=2, step_scores=[0.2504, 0.2750], inc_agent_score=0.2500, inc_tpl_score=0.0,
        )
        self.assertEqual(len(evs), 2, "Step 1 noisy tie (+0.0004 < +0.02) MUST NOT exit early!")
        self.assertFalse(evs[0]["completed"])
        self.assertFalse(evs[0]["graduated"])
        self.assertTrue(evs[1]["completed"])
        self.assertTrue(evs[1]["graduated"])
        self.assertIsNotNone(grad)
        self.assertEqual(grad["digest"], "cand_s2")

    def test_effective_incumbent_min_pool_reps_is_concurrency_aware(self) -> None:
        def _build_evo(tmp: str, *, concurrency: int, n_tasks: int, repeats: int = 2) -> Evolution:
            tasks = [synthetic_task(id=f"t{i}", dataset="d0") for i in range(n_tasks)]
            suite = SimpleNamespace(
                id="s_pool", title="s_pool", train=[t.id for t in tasks], holdout=[], digest="sd_pool",
                gates=SuiteGates(), tasks=lambda kind="train": tasks if kind == "train" else [],
            )
            cfg = EvolveConfig(
                suite="s_pool", concurrency=concurrency, repeats=repeats, reuse_incumbent=True
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                return Evolution(cfg, Path(tmp) / f"l_{concurrency}_{n_tasks}_{repeats}.sqlite3")

        with tempfile.TemporaryDirectory() as tmp:
            e16_8 = _build_evo(tmp, concurrency=16, n_tasks=8, repeats=2)
            e12_4 = _build_evo(tmp, concurrency=12, n_tasks=4, repeats=2)
            e8_8 = _build_evo(tmp, concurrency=8, n_tasks=8, repeats=2)
            e12_8 = _build_evo(tmp, concurrency=12, n_tasks=8, repeats=2)
            e4_8_r3 = _build_evo(tmp, concurrency=4, n_tasks=8, repeats=3)
            self.assertEqual(e16_8._effective_incumbent_min_pool_reps(), 4)
            # V34 wave alignment: C=12 on K=4 fits 3 reps in 1 full wave (12 eps, 0 idle) matching _gen0_repeats().
            self.assertEqual(e12_4._effective_incumbent_min_pool_reps(), 3)
            self.assertEqual(e8_8._effective_incumbent_min_pool_reps(), 2)
            self.assertEqual(e12_8._effective_incumbent_min_pool_reps(), 2)
            self.assertEqual(e4_8_r3._effective_incumbent_min_pool_reps(), 3)

            # Behavioral verification: on C=8, K=8, repeats=2, a 2-rep/task stochastic incumbent IS reusable!
            evo_c8 = _build_evo(tmp, concurrency=8, n_tasks=8, repeats=2)
            evo_c16 = _build_evo(tmp, concurrency=16, n_tasks=8, repeats=2)
            inc_h = _make_harness("inc_stoch")
            snap = Snapshot(0, {t.id: None for t in evo_c8.tasks})
            g0_eps = [
                _make_ep(
                    f"ep:0:{t.id}:{r}", t.id, 0.22, harness="inc_stoch", role="incumbent", rep=r, scored_start=False
                )
                for t in evo_c8.tasks
                for r in range(2)
            ]
            view_2rep = {
                "seed": {"digest": "inc_stoch"},
                "incumbent": "inc_stoch",
                "rounds": [{
                    "generation": 0, "finished": True, "plan": {"measurement": "m0"},
                    "episodes": g0_eps,
                }],
            }
            with (
                patch.object(evo_c8, "_evaluation", return_value=SimpleNamespace()),
                patch.object(evo_c16, "_evaluation", return_value=SimpleNamespace()),
                patch("ecogym.evolution.loop._episode_healthy_for_reuse", return_value=True),
            ):
                reused_c8 = evo_c8._reusable_incumbent_episodes(view_2rep, inc_h, snap, "m0", generation=1)
                reused_c16 = evo_c16._reusable_incumbent_episodes(view_2rep, inc_h, snap, "m0", generation=1)
            self.assertIsNotNone(reused_c8)
            self.assertIsNone(reused_c16)

    def test_wave_max_holdout_reserve_bounds_and_env_override(self) -> None:
        def _reserve_for(
            tmp: str,
            *,
            minutes: float,
            concurrency: int,
            n_holdout: int,
            incumbent: str,
            seed: str = "seed_d",
            auto_verify: bool = True,
            repeats: int = 2,
        ) -> float:
            train_tasks = [synthetic_task(id=f"t{i}", dataset="d0") for i in range(4)]
            hold_tasks = [synthetic_task(id=f"h{i}", dataset="d_h") for i in range(n_holdout)]
            suite = SimpleNamespace(
                id="s_res", title="s_res", train=[t.id for t in train_tasks], holdout=[t.id for t in hold_tasks],
                digest="sd_res", gates=SuiteGates(),
                tasks=lambda kind="train": train_tasks if kind == "train" else hold_tasks,
            )
            cfg = EvolveConfig(
                suite="s_res",
                minutes=minutes,
                concurrency=concurrency,
                repeats=repeats,
                auto_verify_on_finish=auto_verify,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, Path(tmp) / "l.sqlite3")
            view = {"seed": {"digest": seed}, "incumbent": incumbent, "rounds": []}
            return evo._holdout_verify_reserve_seconds(view)

        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ECOGYM_HOLDOUT_RESERVE_MINUTES", None)
                # V40 SSoT: 2 arms * 2 holdout * R=4 reps / C=8 -> 2 waves * 35m + 15m = 85m = 5100s
                self.assertEqual(
                    _reserve_for(tmp, minutes=35.0, concurrency=8, n_holdout=2, incumbent="final_d"),
                    5100.0,
                )
                # 2 arms * 2 holdout * 1 rep / C=2 -> 2 waves * 35m + 15m = 85m = 5100s
                self.assertEqual(
                    _reserve_for(tmp, minutes=35.0, concurrency=2, n_holdout=2, incumbent="final_d", repeats=1),
                    5100.0,
                )
                # 2 arms * 2 holdout * 2 reps / C=4 -> 2 waves * 35m + 15m = 85m = 5100s
                self.assertEqual(
                    _reserve_for(tmp, minutes=35.0, concurrency=4, n_holdout=2, incumbent="final_d", repeats=2),
                    5100.0,
                )
                # 2 arms * 2 holdout * 2 reps / C=2 -> 4 waves -> upper cap at 90m = 5400s
                self.assertEqual(
                    _reserve_for(tmp, minutes=35.0, concurrency=2, n_holdout=2, incumbent="final_d", repeats=2),
                    5400.0,
                )
                # Upper cap at 90m = 5400s
                self.assertEqual(
                    _reserve_for(tmp, minutes=45.0, concurrency=1, n_holdout=4, incumbent="final_d"),
                    5400.0,
                )
                # Lower floor at 40m = 2400s (1 arm * 1 holdout / C=8 -> 10m + 15m = 25m -> clamped to 40m)
                self.assertEqual(
                    _reserve_for(tmp, minutes=10.0, concurrency=8, n_holdout=1, incumbent="seed_d"),
                    2400.0,
                )
            # Explicit env override ECOGYM_HOLDOUT_RESERVE_MINUTES
            with patch.dict(os.environ, {"ECOGYM_HOLDOUT_RESERVE_MINUTES": "75"}):
                self.assertEqual(
                    _reserve_for(tmp, minutes=35.0, concurrency=8, n_holdout=2, incumbent="final_d"),
                    4500.0,
                )

    def test_wave_max_holdout_wind_down_auto_verify_and_zero_evidence_leakage(self) -> None:
        train_tasks = [synthetic_task(id=f"train_t{i}", dataset="d0") for i in range(4)]
        holdout_tasks = [
            synthetic_task(id="holdout_secret_task_0", dataset="d_hold"),
            synthetic_task(id="holdout_secret_task_1", dataset="d_hold"),
        ]
        suite = SimpleNamespace(
            id="s_hold_e2e", title="s_hold_e2e",
            train=[t.id for t in train_tasks],
            holdout=[t.id for t in holdout_tasks],
            digest="sd_hold_e2e",
            gates=SuiteGates(min_delta=0.005),
            tasks=lambda kind="train": train_tasks if kind == "train" else holdout_tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            ev_dir = Path(tmp) / "evidence"
            # minutes=35.0, C=8, 2 holdout tasks, incumbent != seed -> wave_reserve = 3000.0s (50m).
            # Leave 3800s (~63m) before deadline; est_round (~3600s+) + 3000s > 3800s -> MUST wind down cleanly!
            cfg = EvolveConfig(
                suite="s_hold_e2e",
                generations=6,
                candidates=2,
                repeats=2,
                concurrency=8,
                minutes=35.0,
                evolver_minutes=60.0,
                deadline_unix=time.time() + 3800.0,
                auto_verify_on_finish=True,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            run_id = "evo:holdout_e2e"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": suite.train, "holdout_tasks": 2, "digest": suite.digest},
                    "seed": {"digest": "seed_dig", "behavior": "b_seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed_dig"})
                ledger.append(run_id, "episodes_finished", {
                    "generation": 0,
                    "episodes": [_make_ep(f"ep:0:{t.id}", t.id, 0.20, harness="seed_dig") for t in train_tasks],
                })
                ledger.append(run_id, "round_finished", {
                    "generation": 0, "incumbent": "seed_dig", "adopted": None, "outcome": "baseline",
                })
                ledger.append(run_id, "round_started", {"generation": 1, "incumbent": "seed_dig"})
                ledger.append(run_id, "candidate_proposed", {
                    "generation": 1, "name": "a", "status": "proposed", "digest": "final_dig",
                    "behavior": "b_final", "parent": "seed_dig", "summary": "improved",
                    "proposal": "improved", "changes": [], "problems": [], "warnings": [],
                })
                ledger.append(run_id, "harness_adopted", {
                    "generation": 1, "name": "a", "digest": "final_dig", "delta": 0.05,
                    "interval": [0.02, 0.08], "parent": "seed_dig", "passing": 1,
                })
                ledger.append(run_id, "round_finished", {
                    "generation": 1, "incumbent": "final_dig", "adopted": "a", "outcome": "adopted",
                })

            verify_calls: list[str] = []

            def _fake_verify(ledger_path, rid, **_kw):
                verify_calls.append(rid)
                payload = {
                    "complete": True,
                    "tasks": ["holdout_secret_task_0", "holdout_secret_task_1"],
                    "versions": {
                        "seed": {"digest": "seed_dig", "episodes": {"holdout_secret_task_0": {"score": 0.11111}}},
                        "final": {"digest": "final_dig", "episodes": {"holdout_secret_task_0": {"score": 0.98765}}},
                    },
                    "decision": {"delta": 0.87654, "reason": "improved"},
                }
                with Ledger(ledger_path) as db:
                    db.append(rid, "holdout_verified", payload)
                return payload

            with (
                patch.dict(os.environ, {}, clear=False),
                patch("ecogym.evolution.loop.estimate_upcoming_round_seconds", return_value=1800.0),
                patch.object(evo, "_open_benches", return_value=None),
                patch.object(evo, "_watch", return_value=None),
                patch.object(evo, "_round", side_effect=AssertionError("Must wind down cleanly before Gen 2!")),
                patch("ecogym.evolution.verify.verify_holdout", side_effect=_fake_verify),
            ):
                os.environ.pop("ECOGYM_HOLDOUT_RESERVE_MINUTES", None)
                res = evo.run(run_id)

            self.assertTrue(res.get("ended_early"))
            self.assertEqual(res.get("reason"), "wall_clock_deadline")
            self.assertEqual(res.get("holdout_verify_reserve_seconds"), 5100.0)
            self.assertTrue(res.get("holdout_verified"))
            self.assertEqual(verify_calls, [run_id])
            view_after = evo.view(run_id)
            self.assertEqual(view_after["status"], "finished")
            self.assertIsNotNone(view_after["verification"]["holdout"])

            # Zero-leakage check: rendering evidence/ even after holdout_verified MUST contain ZERO holdout leakage!
            with Ledger(lp) as ledger:
                write_evidence(
                    ev_dir,
                    ledger=ledger,
                    view=view_after,
                    tasks=[t.id for t in train_tasks],
                    names={t.id: t.id for t in train_tasks},
                )
            for path in ev_dir.rglob("*"):
                if path.is_file():
                    text = path.read_text(encoding="utf-8", errors="replace")
                    self.assertNotIn("holdout_secret_task_0", text, f"Holdout task leaked into {path}")
                    self.assertNotIn("holdout_secret_task_1", text, f"Holdout task leaked into {path}")
                    self.assertNotIn("0.98765", text, f"Holdout score leaked into {path}")
                    self.assertNotIn("0.87654", text, f"Holdout delta leaked into {path}")

            # _maybe_auto_verify_holdout ignores expired deadline_unix, yet honors explicit user stop!
            verify_calls_2: list[str] = []
            cfg_past = EvolveConfig(
                suite="s_hold_e2e", minutes=35.0, concurrency=8,
                deadline_unix=time.time() - 120.0,  # already past deadline!
                auto_verify_on_finish=True,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo_past = Evolution(cfg_past, lp)
            # Clear prior holdout verification by using a fresh finished run
            run_id_2 = "evo:holdout_past_dl"
            with Ledger(lp) as ledger:
                ledger.append(run_id_2, "evolve_started", {
                    "config": cfg_past.to_dict(),
                    "suite": {"id": suite.id, "train": suite.train, "holdout_tasks": 2, "digest": suite.digest},
                    "seed": {"digest": "seed_dig", "behavior": "b_seed", "name": "seed"},
                })
                ledger.append(run_id_2, "evolve_finished", {"final": "seed_dig", "generations": 0})
            def _record_verify(*_a, **_k):
                verify_calls_2.append("ran")
                return {"complete": True}

            with patch("ecogym.evolution.verify.verify_holdout", side_effect=_record_verify):
                # Explicit user stop -> skipped!
                res_stopped = evo_past._maybe_auto_verify_holdout(run_id_2, {"final": "seed_dig"}, stop=lambda: True)
                self.assertNotIn("holdout_verified", res_stopped)
                self.assertEqual(verify_calls_2, [])
                # Past deadline_unix WITHOUT user stop -> STILL runs verify_holdout!
                res_past = evo_past._maybe_auto_verify_holdout(run_id_2, {"final": "seed_dig"}, stop=lambda: False)
                self.assertTrue(res_past.get("holdout_verified"))
                self.assertEqual(verify_calls_2, ["ran"])


if __name__ == "__main__":
    unittest.main()
