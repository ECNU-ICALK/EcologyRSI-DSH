"""Comprehensive V25 regression tests for ``loop.py`` and ``relay.py``.

Reproduces every live Run #1, Run #2, Run #4, and V24 adversarial audit failure:
1. Task 1 [P0/P1]: Decoupled freshness gating vs unbiased historical incumbent pooling across
   ``_incumbent_baseline``, ``_incumbent_prior_scores``, ``_unbiased_incumbent_pool_entries``,
   and ``_pool_incumbent_entries`` (eliminating Gen 5 Age-4 and Gen 7 Age-6 cliffs), inclusion of
   unbiased ``role=="incumbent"`` relay refresh episodes, and unified Mean/SD pooling in
   ``relay.rank_stage_candidates`` (exact Run #1 Gen 5 S1 ``seq=1862`` replay).
2. Task 2 [P1]: 2-degenerate-timeout (and 2-timeout / failed-replacement) incumbent detection via
   ``_is_timeout_only_incumbent_arm`` powering BOTH Layer 1 ``_replace_under_replicated_timeout_incumbents``
   AND Layer 2 Manski sensitivity veto whenever ``finished_inc_count == 0``.
3. Task 3 [P1]: ``pick_stage_elites`` fallback ordering putting strictly positive frontier elites
   (e.g. Run #1 Gen 3/4 S1 ``g2a``, ``+0.0181``) ahead of ``incumbent`` (``seed``, ``0.0``) when
   ``len(chosen) >= 1``, while keeping ``incumbent`` ahead of ``delta <= 0`` elites.
4. Task 4 [P1]: Canonical public ``is_locally_degraded_smoke()`` helper in ``relay.py`` matching
   Run #4 G10 ``g10b`` (``-0.0115``, ``1/4``) and used inside ``_local_smoke_stats`` /
   ``select_local_finalists``.
5. Task 5 [P2]:
   (a) Eliminating Gen 3 double incumbent refresh by recording hidden probes & diagnostics on
       ``role=="incumbent"`` relay refresh episodes and reusing/pooling them in same-gen Final.
   (b) ``relay.py`` ``is_ks`` using ``scored_start`` (excluding timeouts/crashes), matching Run #1
       ``ep:4279936920fd`` vs ``ep:803e065ab66b``.
   (c) ``_is_provider_starved`` returning ``False`` for ``status == "finished"``.
   (d) ``_parse_check_candidate_rejection_result`` inspecting full ``<=20KB`` truncated text and
       handling compact JSON (``"ok":false``).
   (e) Fast-track GPU model-tool telemetry propagation into fast-track episode entries.
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

import numpy as np

import ecogym.evolution.relay as relay_mod
from ecogym.episodes.judge import JUDGE_PROTOCOL
from ecogym.episodes.workspace import SCORED_STAGE
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution.loop import (
    INCUMBENT_REUSE_MAX_AGE_ROUNDS,
    STOCHASTIC_INCUMBENT_REUSE_MAX_AGE,
    Evolution,
    EvolveConfig,
    Snapshot,
    _episode_health_fields,
    _extract_fast_track_model_telemetry,
    _is_provider_starved,
    _is_timeout_only_incumbent_arm,
    _parse_check_candidate_rejection_result,
)
from ecogym.evolution.relay import (
    is_locally_degraded_smoke,
    pick_stage_elites,
    rank_stage_candidates,
    select_finalists,
    select_local_finalists,
)
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _eval_with_score(stage, target_skill: float, label: str = "g") -> Evaluation:
    """Construct a valid deterministic ``Evaluation`` on ``stage`` whose ``score()`` equals ``target_skill``."""

    alpha = 1.0 - float(target_skill)
    predicted = stage.observed + alpha * (stage.baseline - stage.observed)
    unscored = np.zeros(len(stage.cells), dtype=int)
    return Evaluation(Genome(f"{label}_{target_skill:.6f}"), stage, predicted, unscored)


def _fake_harness(name: str, digest_val: str, root: Path | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        digest=digest_val,
        root=root,
        agent=SimpleNamespace(model="test-model", reasoning_effort="high"),
    )


def _make_ep(
    ep_id: str,
    task_id: str,
    score: float,
    *,
    harness: str = "dig_seed",
    role: str = "incumbent",
    candidate: str | None = None,
    rep: int = 0,
    status: str = "finished",
    exit_code: int = 0,
    local_evals: int = 2,
    subs: int = 1,
    scored_start: bool = False,
    kept_start: bool = False,
    reused: bool = False,
    fast_track: bool = False,
    guidance: str | None = None,
    relay_stage: int | None = None,
    probes: dict | None = None,
    diagnostics: dict | None = None,
) -> dict:
    entry: dict = {
        "episode": ep_id,
        "task": task_id,
        "harness": harness,
        "role": role,
        "candidate": candidate,
        "replicate": rep,
        "guidance": guidance,
        "status": status,
        "exit_code": exit_code,
        "score": score,
        "local_evaluations": local_evals,
        "submissions": subs,
        "scored_start": scored_start,
        "kept_start": kept_start,
        "reused": reused,
        "fast_track": fast_track,
        "predictions": f"{ep_id}.npz",
        "predictions_digest": f"pd:{ep_id}",
        "program_digest": f"prog:{ep_id}",
        "score_status": "ok",
        "score_rejudged": False,
        "score_limits_match": True,
        "score_stage": SCORED_STAGE,
        "judge_protocol": JUDGE_PROTOCOL,
    }
    if relay_stage is not None:
        entry["relay_stage"] = relay_stage
    if probes is not None:
        entry["probes"] = probes
    if diagnostics is not None:
        entry["diagnostics"] = diagnostics
    return entry


class TestTask1IncumbentPoolingAndUnifiedRelayBaseline(unittest.TestCase):
    """Task 1 [P0/P1]: Decoupled freshness gating vs unbounded historical pooling & unified Relay Mean/SD."""

    def _make_evo(self, tmp: str, task_ids: tuple[str, ...], *, repeats: int = 2) -> Evolution:
        tasks = [SimpleNamespace(id=tid, dataset=tid.partition(".")[0]) for tid in task_ids]
        suite = SimpleNamespace(
            id="cd1", title="CD1", train=list(task_ids), holdout=[], digest="sd_cd1",
            gates=SuiteGates(test="t", confidence=0.95, min_delta=0.005, task_cap=0.03),
            tasks=lambda _: list(tasks),
        )
        cfg = EvolveConfig(suite="cd1", generations=10, repeats=repeats, reuse_incumbent=True)
        with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
            evo = Evolution(cfg, Path(tmp) / "ledger.sqlite3")
        evo._judge_protocol = lambda: JUDGE_PROTOCOL  # type: ignore[method-assign]
        return evo

    def test_run1_gen5_seq1862_no_age4_cutoff_and_no_split_brain(self) -> None:
        """Exact Run #1 Gen 5 S1 (seq=1862) vs Gen 4 S2 (seq=1574) replay:
        Gen 0's 4 reps MUST stay pooled with Gen 3's 1 rep at Gen 5 (N=5), preventing
        gh.tom:Dig collapsing 0.1524->0.0534 and falsely crowning negative g5r1b (+0.0181, 3/4)."""

        tids = ("gh.cuc", "gh.tom:Dig", "mc.b1", "mc.b2:OOD")
        # Gen 3 single noisy replicate (1-rep mean = 0.2378)
        g3_scores = {
            "gh.cuc": 0.0789,
            "gh.tom:Dig": 0.0534,
            "mc.b1": 0.3829,
            "mc.b2:OOD": 0.4360,
        }
        # Gen 0's 4 replicates chosen so 5-rep pooled means match Run #1 seq=1574 exact numbers:
        # gh.cuc=0.1424, gh.tom:Dig=0.1524, mc.b1=0.3490, mc.b2:OOD=0.3819 (overall 0.256425)
        g0_scores = {
            "gh.cuc": [0.1450, 0.1600, 0.1580, 0.1701],      # sum + 0.0789 = 0.7120 -> /5 = 0.1424
            "gh.tom:Dig": [0.1650, 0.1950, 0.1720, 0.1766],  # sum + 0.0534 = 0.7620 -> /5 = 0.1524
            "mc.b1": [0.3300, 0.3450, 0.3420, 0.3451],       # sum + 0.3829 = 1.7450 -> /5 = 0.3490
            "mc.b2:OOD": [0.3600, 0.3750, 0.3680, 0.3705],   # sum + 0.4360 = 1.9095 -> /5 = 0.3819
        }
        # g5r1b candidate scores: true delta vs 5-rep = -0.0005 (only 1/4 better),
        # while vs corrupted 1-rep Gen 3 baseline = +0.0181 (3/4 better -> FALSE beats_incumbent=True!)
        g5r1b_scores = {
            "gh.cuc": 0.1300,      # vs 5-rep: -0.0124 | vs 1-rep: +0.0511
            "gh.tom:Dig": 0.1450,  # vs 5-rep: -0.0074 | vs 1-rep: +0.0916
            "mc.b1": 0.3900,       # vs 5-rep: +0.0410 | vs 1-rep: +0.0071
            "mc.b2:OOD": 0.3587,   # vs 5-rep: -0.0232 | vs 1-rep: -0.0773
        }
        view = {
            "rounds": [
                {
                    "generation": 0,
                    "finished": True,
                    "plan": {"measurement": "m1"},
                    "episodes": [
                        _make_ep(f"ep:g0:{tid}:{r}", tid, sc, rep=r)
                        for tid, vals in g0_scores.items()
                        for r, sc in enumerate(vals)
                    ],
                },
                {
                    "generation": 3,
                    "finished": True,
                    "plan": {"measurement": "m1"},
                    "episodes": [
                        _make_ep(f"ep:g3:{tid}:0", tid, sc, rep=0)
                        for tid, sc in g3_scores.items()
                    ],
                },
                {
                    "generation": 4,
                    "finished": True,
                    "plan": {"measurement": "m1"},
                    "episodes": [
                        _make_ep(f"ep:g3:{tid}:0", tid, sc, rep=0, reused=True)
                        for tid, sc in g3_scores.items()
                    ],
                },
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            evo = self._make_evo(tmp, tids)
            seed_h = _fake_harness("seed", "dig_seed")
            snap = Snapshot(0, {tid: None for tid in tids})

            bl_g4 = evo._incumbent_baseline(view, seed_h, snap, generation=4, measurement="m1")
            bl_g5 = evo._incumbent_baseline(view, seed_h, snap, generation=5, measurement="m1")
            prior_g5 = evo._incumbent_prior_scores(view, seed_h, snap, generation=5, measurement="m1")

            # Identical 5-rep pooled baseline at Gen 4 AND Gen 5 (zero Age-4 cliff!)
            for tid in tids:
                self.assertEqual(len(prior_g5[tid]), 5)
                self.assertAlmostEqual(bl_g5[tid], bl_g4[tid], places=6)
                self.assertAlmostEqual(bl_g5[tid], sum(prior_g5[tid]) / 5.0, places=6)
            self.assertAlmostEqual(bl_g5["gh.tom:Dig"], 0.1524, places=4)
            self.assertAlmostEqual(sum(bl_g5.values()) / 4.0, 0.256425, places=5)

            tasks = [SimpleNamespace(id=tid) for tid in tids]
            cands = [{"name": "r1b", "label": "g5r1b", "digest": "d_g5r1b", "behavior": "b_g5r1b"}]
            stage_entries = [
                _make_ep(f"ep:g5r1b:{tid}", tid, sc, harness="d_g5r1b", role="candidate", candidate="r1b")
                for tid, sc in g5r1b_scores.items()
            ]
            ranked = rank_stage_candidates(
                cands, stage_entries, tasks,
                incumbent_baseline=bl_g5,
                incumbent_prior_scores=prior_g5,
                min_delta=0.005,
                task_cap=0.03,
            )
            row = ranked[0]
            self.assertFalse(row["beats_incumbent"])
            self.assertEqual(row["better"], 1)
            self.assertAlmostEqual(row["mean_delta"], -0.0005, places=4)
            self.assertAlmostEqual(row["incumbent_mean"], 0.256425, places=4)

    def test_gen7_plus_no_max_pool_age6_cliff_across_all_pool_methods(self) -> None:
        """At Gen 7+ (7 - 0 = 7 > old max_pool_age=6), Gen 0's 4 replicates MUST stay pooled
        in _incumbent_baseline, _incumbent_prior_scores, _unbiased_incumbent_pool_entries,
        _pool_incumbent_entries, and _reusable_incumbent_episodes."""

        tids = ("t0", "t1")
        view = {
            "rounds": [
                {
                    "generation": 0,
                    "finished": True,
                    "plan": {"measurement": "m1"},
                    "episodes": [
                        _make_ep(f"ep:g0:{tid}:{r}", tid, 0.20 + 0.01 * r, rep=r)
                        for tid in tids
                        for r in range(4)
                    ],
                },
                {
                    "generation": 3,
                    "finished": True,
                    "plan": {"measurement": "m1"},
                    "episodes": [_make_ep(f"ep:g3:{tid}:0", tid, 0.22, rep=0) for tid in tids],
                },
                {
                    "generation": 6,
                    "finished": True,
                    "plan": {"measurement": "m1"},
                    "episodes": [_make_ep(f"ep:g6:{tid}:0", tid, 0.21, rep=0) for tid in tids],
                },
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            evo = self._make_evo(tmp, tids)
            seed_h = _fake_harness("seed", "dig_seed")
            snap = Snapshot(0, {tid: None for tid in tids})
            with patch.object(evo, "_evaluation", return_value=object()):
                bl_g7 = evo._incumbent_baseline(view, seed_h, snap, generation=7, measurement="m1")
                prior_g7 = evo._incumbent_prior_scores(view, seed_h, snap, generation=7, measurement="m1")
                unbiased_g7 = evo._unbiased_incumbent_pool_entries(view, seed_h, snap, "m1", generation=7)
                pooled_g7 = evo._pool_incumbent_entries(
                    view,
                    seed_h,
                    snap,
                    "m1",
                    generation=7,
                    current_entries=[_make_ep(f"ep:g7:{tid}:0", tid, 0.23, rep=0) for tid in tids],
                    allow_pool=True,
                )
                reused_g7 = evo._reusable_incumbent_episodes(view, seed_h, snap, "m1", generation=7)

            expected_6_mean = (0.21 + 0.22 + 0.20 + 0.21 + 0.22 + 0.23) / 6.0
            for tid in tids:
                self.assertEqual(len(prior_g7[tid]), 6)
                self.assertEqual(len(unbiased_g7[tid]), 6)
                self.assertEqual(len(pooled_g7[tid]), 7)  # 1 fresh Gen 7 + 1 Gen 6 + 1 Gen 3 + 4 Gen 0
                self.assertAlmostEqual(bl_g7[tid], expected_6_mean, places=6)
            self.assertIsNotNone(reused_g7)
            assert reused_g7 is not None
            self.assertEqual(reused_g7[1], 6)

    def test_freshness_gating_expires_stale_rounds_and_tracks_per_task_freshness(self) -> None:
        tids = ("t0", "t1", "t2", "t3")
        with tempfile.TemporaryDirectory() as tmp:
            evo = self._make_evo(tmp, tids)
            seed_h = _fake_harness("seed", "dig_seed")
            det_h = _fake_harness("det", "dig_det")
            snap = Snapshot(0, {tid: None for tid in tids})

            # 1) Standalone stochastic Gen 0 MUST expire at Gen 3 (age=3 > STOCHASTIC_INCUMBENT_REUSE_MAX_AGE=2)
            view_stoch_only = {
                "rounds": [{
                    "generation": 0, "finished": True, "plan": {"measurement": "m1"},
                    "episodes": [_make_ep(f"ep:g0:{tid}:{r}", tid, 0.20, rep=r) for tid in tids for r in range(4)],
                }]
            }
            self.assertEqual(
                len(evo._incumbent_baseline(view_stoch_only, seed_h, snap, generation=2, measurement="m1")),
                4,
            )
            self.assertEqual(
                evo._incumbent_baseline(
                    view_stoch_only, seed_h, snap, generation=STOCHASTIC_INCUMBENT_REUSE_MAX_AGE + 1, measurement="m1"
                ),
                {},
            )

            # 2) Standalone deterministic Gen 0 keeps INCUMBENT_REUSE_MAX_AGE_ROUNDS=4 and expires at Gen 5
            view_det_only = {
                "rounds": [{
                    "generation": 0, "finished": True, "plan": {"measurement": "m1"},
                    "episodes": [
                        _make_ep(f"ep:d0:{tid}:0", tid, 0.25, harness="dig_det", scored_start=True)
                        for tid in tids
                    ],
                }]
            }
            self.assertEqual(
                len(evo._incumbent_baseline(
                    view_det_only, det_h, snap, generation=INCUMBENT_REUSE_MAX_AGE_ROUNDS, measurement="m1"
                )),
                4,
            )
            self.assertEqual(
                evo._incumbent_baseline(
                    view_det_only, det_h, snap, generation=INCUMBENT_REUSE_MAX_AGE_ROUNDS + 1, measurement="m1"
                ),
                {},
            )

            # 3) Per-task freshness: Gen 3 refreshed ONLY t0, t1 -> at Gen 5, ONLY t0 & t1 pool Gen 0;
            #    stale t2 & t3 are omitted so relay refreshes them!
            view_partial = {
                "rounds": [
                    view_stoch_only["rounds"][0],
                    {
                        "generation": 3, "finished": True, "plan": {"measurement": "m1"},
                        "episodes": [
                            _make_ep("ep:g3:t0:0", "t0", 0.30),
                            _make_ep("ep:g3:t1:0", "t1", 0.30),
                        ],
                    },
                ]
            }
            bl_part = evo._incumbent_baseline(view_partial, seed_h, snap, generation=5, measurement="m1")
            self.assertEqual(set(bl_part.keys()), {"t0", "t1"})
            # Pooled 5 reps = (0.30 + 4 * 0.20) / 5 = 0.22
            self.assertAlmostEqual(bl_part["t0"], 0.22, places=6)
            self.assertAlmostEqual(bl_part["t1"], 0.22, places=6)

    def test_rank_stage_candidates_unified_pool_eliminates_mean_vs_sd_split_brain(self) -> None:
        """Even if a caller supplies a mismatched 1-rep incumbent_baseline alongside a 5-rep
        incumbent_prior_scores, rank_stage_candidates MUST compute BOTH Mean and SD from the exact
        same unified pool so Mean(N=1) vs SD(N=5) split-brain is structurally impossible."""

        tasks = [SimpleNamespace(id="gh.tom:Dig"), SimpleNamespace(id="gh.cuc")]
        cands = [{"name": "r1b", "label": "g5r1b", "digest": "d_b", "behavior": "b_b"}]
        entries = [
            _make_ep("ep:c0", "gh.tom:Dig", 0.1450, harness="d_b", role="candidate", candidate="r1b"),
            _make_ep("ep:c1", "gh.cuc", 0.1300, harness="d_b", role="candidate", candidate="r1b"),
        ]
        # Deliberately corrupted 1-rep baseline vs true 5-rep prior pool
        corrupted_baseline = {"gh.tom:Dig": 0.0534, "gh.cuc": 0.0789}
        true_5_priors = {
            "gh.tom:Dig": [0.0534, 0.1650, 0.1950, 0.1720, 0.1766],  # mean=0.1524
            "gh.cuc": [0.0789, 0.1450, 0.1600, 0.1580, 0.1701],      # mean=0.1424
        }
        ranked = rank_stage_candidates(
            cands, entries, tasks,
            incumbent_baseline=corrupted_baseline,
            incumbent_prior_scores=true_5_priors,
        )
        by_t = {td["task"]: td for td in ranked[0]["task_deltas"]}
        expected_mean_tom = sum(true_5_priors["gh.tom:Dig"]) / 5.0
        expected_sd_tom = math.sqrt(
            sum((x - expected_mean_tom) ** 2 for x in true_5_priors["gh.tom:Dig"]) / 4.0
        )
        self.assertAlmostEqual(by_t["gh.tom:Dig"]["incumbent"], expected_mean_tom, places=5)
        self.assertAlmostEqual(by_t["gh.tom:Dig"]["incumbent_sd"], expected_sd_tom, places=5)
        self.assertLess(by_t["gh.tom:Dig"]["delta"], 0.0)
        self.assertFalse(ranked[0]["beats_incumbent"])

        # Scalar-only baseline (no prior_scores) still works cleanly without SD
        ranked_scalar = rank_stage_candidates(
            cands, entries, tasks, incumbent_baseline={"gh.tom:Dig": 0.15, "gh.cuc": 0.14}
        )
        self.assertNotIn("incumbent_sd", ranked_scalar[0]["task_deltas"][0])
        self.assertAlmostEqual(ranked_scalar[0]["task_deltas"][0]["incumbent"], 0.15, places=5)

    def test_unbiased_relay_incumbent_episodes_included_in_baseline_and_prior_scores(self) -> None:
        """Unbiased role=="incumbent" relay refresh episodes are included in BOTH _incumbent_baseline
        and _incumbent_prior_scores (even when round episodes also exist, deduped by episode id)."""

        tids = ("t0", "t1")
        view = {
            "rounds": [
                {
                    "generation": 0, "finished": True, "plan": {"measurement": "m1"},
                    "episodes": [_make_ep(f"ep:g0:{tid}:{r}", tid, 0.20, rep=r) for tid in tids for r in range(4)],
                },
                {
                    "generation": 3, "finished": True, "plan": {"measurement": "m1"},
                    "episodes": [_make_ep(f"ep:g3f:{tid}", tid, 0.26) for tid in tids],
                    "relay_stages": [{
                        "stage": 1, "finished": True, "measurement": "m1",
                        "episodes": [_make_ep(f"ep:g3r:{tid}", tid, 0.32, relay_stage=1) for tid in tids],
                    }],
                },
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            evo = self._make_evo(tmp, tids)
            seed_h = _fake_harness("seed", "dig_seed")
            snap = Snapshot(0, {tid: None for tid in tids})
            bl = evo._incumbent_baseline(view, seed_h, snap, generation=5, measurement="m1")
            priors = evo._incumbent_prior_scores(view, seed_h, snap, generation=5, measurement="m1")
            # 6 unique reps: Gen 3 Final (0.26) + Gen 3 Relay (0.32) + 4x Gen 0 (0.20) -> mean 0.23
            for tid in tids:
                self.assertEqual(len(priors[tid]), 6)
                self.assertAlmostEqual(bl[tid], (0.26 + 0.32 + 4 * 0.20) / 6.0, places=6)


class TestTask2TwoTimeoutIncumbentBypassFix(unittest.TestCase):
    """Task 2 [P1]: 2-degenerate-timeout (and failed-replacement) incumbents cannot bypass Layer 1 or Layer 2."""

    TASKS_8 = (
        ("greenhouse.agc2018.cucumber.control_climate@1", "greenhouse"),
        ("greenhouse.agc2018.cucumber.control_climate@1:DeepGreens", "greenhouse"),
        ("greenhouse.agc2019.tomato.control_climate@1", "greenhouse"),
        ("greenhouse.agc2019.tomato.control_climate@1:Digilog", "greenhouse"),
        ("microcosm.b1.control@1", "microcosm"),
        ("microcosm.b1.control@1:B1_OOD_A", "microcosm"),
        ("microcosm.b2.control@1", "microcosm"),
        ("microcosm.b2.control@1:B2_OOD_A", "microcosm"),
    )

    # Exact Run #2 Gen 5 false-positive profile (g5a vs g4a)
    GEN5_SCORES: ClassVar[dict[str, tuple[float, float]]] = {
        "greenhouse.agc2018.cucumber.control_climate@1": (0.213281, 0.193576),
        "greenhouse.agc2018.cucumber.control_climate@1:DeepGreens": (0.209228, 0.196234),
        "greenhouse.agc2019.tomato.control_climate@1": (0.173643, 0.190521),
        "greenhouse.agc2019.tomato.control_climate@1:Digilog": (0.135459, 0.100548),
        "microcosm.b1.control@1": (0.367557, 0.110078),  # 2 degenerate zero-progress timeouts!
        "microcosm.b1.control@1:B1_OOD_A": (0.404773, 0.314626),
        "microcosm.b2.control@1": (0.427833, 0.420407),
        "microcosm.b2.control@1:B2_OOD_A": (0.469624, 0.446724),
    }

    # Exact Run #2 Gen 4 genuine 8/8 win profile
    GEN4_SCORES: ClassVar[dict[str, tuple[float, float]]] = {
        "greenhouse.agc2018.cucumber.control_climate@1": (0.196744, 0.149366),
        "greenhouse.agc2018.cucumber.control_climate@1:DeepGreens": (0.201592, 0.132105),
        "greenhouse.agc2019.tomato.control_climate@1": (0.187059, 0.159561),
        "greenhouse.agc2019.tomato.control_climate@1:Digilog": (0.177809, 0.120489),
        "microcosm.b1.control@1": (0.382587, 0.110078),  # 2 degenerate timeouts, still 7/7 clean sweep!
        "microcosm.b1.control@1:B1_OOD_A": (0.410143, 0.367682),
        "microcosm.b2.control@1": (0.435015, 0.423737),
        "microcosm.b2.control@1:B2_OOD_A": (0.460759, 0.438670),
    }

    def _build_evo(self, tmp: str) -> tuple[Evolution, dict, dict, str]:
        tasks, benches, stages = [], {}, {}
        for i, (tid, ds) in enumerate(self.TASKS_8):
            t = synthetic_task(id=tid, dataset=ds)
            b = synthetic_bench(task=t, frame=synthetic_frame(days=40, seed=200 + i))
            tasks.append(t)
            benches[tid] = b
            stages[tid] = b.stage(SCORED_STAGE)
        gates = SuiteGates(test="signed_rank", confidence=0.95, min_delta=0.005, task_cap=0.03)
        suite = SimpleNamespace(
            id="cd1", title="CD1", train=[t.id for t in tasks], holdout=[], digest="sd_cd1",
            gates=gates, tasks=lambda _: list(tasks),
        )
        lp = Path(tmp) / "ledger.sqlite3"
        cfg = EvolveConfig(suite="cd1", harness="g4a", repeats=2, reuse_incumbent=False)
        with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
            evo = Evolution(cfg, lp)
        evo.benches = benches
        run_id = "evo:v25_t2"
        with Ledger(lp) as ledger:
            ledger.append(run_id, "evolve_started", {
                "seed": {"digest": "inc_dig", "name": "g4a"},
                "suite": {"digest": "sd_cd1"},
                "config": cfg.to_dict(),
            })
            ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "inc_dig"})
            ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "inc_dig", "outcome": "baseline"})
        harnesses = {
            "inc_dig": _fake_harness("g4a", "inc_dig"),
            "cand_dig": _fake_harness("g5a", "cand_dig"),
        }
        return evo, stages, harnesses, run_id

    def _build_entries(
        self,
        scores_by_task: dict[str, tuple[float, float]],
        *,
        two_degenerate_tasks: set[str] = frozenset(),
        one_prod_one_deg_tasks: set[str] = frozenset(),
    ) -> list[dict]:
        entries: list[dict] = []
        for tid, (cand_sc, inc_sc) in scores_by_task.items():
            for rep in range(2):
                entries.append(
                    _make_ep(
                        f"ep:c:{tid}:{rep}", tid, cand_sc,
                        harness="cand_dig", role="candidate", candidate="a", rep=rep,
                    )
                )
            if tid in two_degenerate_tasks:
                for rep in range(2):
                    entries.append({
                        **_make_ep(
                            f"ep:inc_deg:{tid}:{rep}", tid, inc_sc, harness="inc_dig", role="incumbent",
                            rep=rep, status="timeout", exit_code=1, local_evals=0, subs=0,
                        ),
                        "auto_ratchet": False,
                        "auto_workspace_ratchet": False,
                    })
            elif tid in one_prod_one_deg_tasks:
                entries.append(
                    _make_ep(
                        f"ep:inc_prod:{tid}:0", tid, 0.264802, harness="inc_dig", role="incumbent",
                        rep=0, status="timeout", exit_code=1, local_evals=1, subs=1,
                    )
                )
                entries.append({
                    **_make_ep(
                        f"ep:inc_deg:{tid}:1", tid, 0.110078, harness="inc_dig", role="incumbent",
                        rep=1, status="timeout", exit_code=1, local_evals=0, subs=0,
                    ),
                    "auto_ratchet": False,
                    "auto_workspace_ratchet": False,
                })
            else:
                for rep in range(2):
                    entries.append(
                        _make_ep(
                            f"ep:i:{tid}:{rep}", tid, inc_sc,
                            harness="inc_dig", role="incumbent", rep=rep,
                        )
                    )
        return entries

    def _run_round(self, evo, stages, harnesses, run_id, entries, *, replacement_fn=None) -> dict:
        proposed = [{"name": "a", "digest": "cand_dig", "harness": harnesses["cand_dig"]}]

        def eval_fn(entry: dict) -> Evaluation:
            return _eval_with_score(stages[entry["task"]], float(entry["score"]), label=entry["role"])
        patches = [
            patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
            patch("ecogym.episodes.expert.guidance", return_value=[]),
            patch.object(evo, "_measurement", return_value="m_cd1"),
            patch.object(evo, "_propose", return_value=proposed),
            patch.object(evo, "_episodes", return_value=entries),
            patch.object(evo, "_evaluation", side_effect=eval_fn),
            patch.object(evo, "_record_template_attribution"),
            patch.object(evo, "_record_round_playbook"),
        ]
        if replacement_fn is not None:
            patches.append(patch.object(evo, "_episode", side_effect=replacement_fn))
        else:
            patches.append(
                patch.object(evo, "_replace_under_replicated_timeout_incumbents", side_effect=lambda *a, **kw: a[6])
            )
        with (
            patches[0], patches[1], patches[2], patches[3],
            patches[4], patches[5], patches[6], patches[7], patches[8],
        ):
            view = evo.view(run_id)
            evo._round(run_id, view, evo.state(view))
        return evo.view(run_id)["rounds"][-1]

    def test_is_timeout_only_incumbent_arm_covers_all_cardinalities(self) -> None:
        t1 = [{"status": "timeout"}]
        t2 = [{"status": "timeout"}, {"status": "timeout"}]
        mixed = [{"status": "timeout"}, {"status": "finished"}]
        f1 = [{"status": "finished"}]
        self.assertTrue(_is_timeout_only_incumbent_arm(t1, required_replicates=2))
        self.assertTrue(_is_timeout_only_incumbent_arm(t2, required_replicates=2))
        self.assertFalse(_is_timeout_only_incumbent_arm(mixed, required_replicates=2))
        self.assertFalse(_is_timeout_only_incumbent_arm(f1, required_replicates=2))
        self.assertFalse(_is_timeout_only_incumbent_arm([], required_replicates=2))
        self.assertFalse(_is_timeout_only_incumbent_arm(t1, required_replicates=1))

    def test_two_degenerate_timeout_incumbents_vetoed_by_manski_when_unreplaced(self) -> None:
        """Previously in V24, 2 degenerate timeouts fell back to len(theirs)==2 and SILENTLY BYPASSED
        Layer 2 Manski sensitivity! In V25, finished_inc_count==0 triggers Manski veto cleanly."""

        with tempfile.TemporaryDirectory() as tmp:
            evo, stages, harnesses, run_id = self._build_evo(tmp)
            entries = self._build_entries(self.GEN5_SCORES, two_degenerate_tasks={"microcosm.b1.control@1"})
            round_ = self._run_round(evo, stages, harnesses, run_id, entries)
            self.assertEqual(round_["outcome"], "kept")
            self.assertIsNone(round_["adopted"])
            dec = round_["candidates"][0]["decision"]
            self.assertFalse(dec["adopted"])
            self.assertEqual(dec["reason"], "under_replicated_timeout_incumbent")
            self.assertEqual(dec["timeout_only_under_rep_incumbent"], ["microcosm.b1.control@1"])
            self.assertFalse(dec["timeout_incumbent_sensitivity"]["passed"])

    def test_two_degenerate_timeout_incumbents_trigger_layer1_replacement_and_purge_degenerates(self) -> None:
        """Previously in V24, 2 degenerate timeouts bypassed Layer 1 replacement. In V25, Layer 1 runs
        rep 2; when rep 2 finishes cleanly (0.3826), BOTH degenerate timeouts are purged cleanly!"""

        with tempfile.TemporaryDirectory() as tmp:
            evo, stages, harnesses, run_id = self._build_evo(tmp)
            entries = self._build_entries(self.GEN5_SCORES, two_degenerate_tasks={"microcosm.b1.control@1"})
            replaced: list[tuple[str, int]] = []

            def fake_replace(rid, gen, harness, role, name, task, rep, snap, plan_id, first_att, **kw):
                replaced.append((task.id, rep))
                return _make_ep(
                    f"ep:repl:{task.id}:{rep}", task.id, 0.382587, harness=harness.digest,
                    role="incumbent", rep=rep, status="finished", exit_code=0,
                )

            round_ = self._run_round(evo, stages, harnesses, run_id, entries, replacement_fn=fake_replace)
            self.assertEqual(replaced, [("microcosm.b1.control@1", 2)])
            dec = round_["candidates"][0]["decision"]
            self.assertNotIn("timeout_only_under_rep_incumbent", dec)
            b1_row = next(t for t in dec["tasks"] if t["task"] == "microcosm.b1.control@1")
            # Both degenerate timeouts purged -> b1 uses ONLY clean finished replacement (0.3826)!
            self.assertAlmostEqual(b1_row["incumbent"], 0.382587, places=5)
            self.assertEqual(b1_row["replicates"], [2, 1])

    def test_replacement_rep2_also_timing_out_still_vetoes_via_manski(self) -> None:
        """If rep 0 timed out + rep 1 was degenerate, and Layer 1 replacement rep 2 ALSO times out
        (giving len(theirs)==2 with 0 finished reps), Layer 2 Manski veto MUST STILL fire!"""

        with tempfile.TemporaryDirectory() as tmp:
            evo, stages, harnesses, run_id = self._build_evo(tmp)
            entries = self._build_entries(self.GEN5_SCORES, one_prod_one_deg_tasks={"microcosm.b1.control@1"})
            replaced: list[tuple[str, int]] = []

            def fake_timeout_replace(rid, gen, harness, role, name, task, rep, snap, plan_id, first_att, **kw):
                replaced.append((task.id, rep))
                return _make_ep(
                    f"ep:repl_to:{task.id}:{rep}", task.id, 0.250, harness=harness.digest,
                    role="incumbent", rep=rep, status="timeout", exit_code=1, local_evals=1, subs=1,
                )

            round_ = self._run_round(evo, stages, harnesses, run_id, entries, replacement_fn=fake_timeout_replace)
            self.assertEqual(replaced, [("microcosm.b1.control@1", 2)])
            self.assertEqual(round_["outcome"], "kept")
            dec = round_["candidates"][0]["decision"]
            self.assertFalse(dec["adopted"])
            self.assertEqual(dec["reason"], "under_replicated_timeout_incumbent")
            self.assertEqual(dec["timeout_only_under_rep_incumbent"], ["microcosm.b1.control@1"])
            b1_row = next(t for t in dec["tasks"] if t["task"] == "microcosm.b1.control@1")
            self.assertEqual(b1_row["replicates"], [2, 2])  # 2 timeouts, 0 finished -> STILL caught!

    def test_genuine_clean_sweep_still_adopts_with_two_degenerate_timeout_incumbents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evo, stages, harnesses, run_id = self._build_evo(tmp)
            entries = self._build_entries(self.GEN4_SCORES, two_degenerate_tasks={"microcosm.b1.control@1"})
            round_ = self._run_round(evo, stages, harnesses, run_id, entries)
            self.assertEqual(round_["outcome"], "adopted")
            dec = round_["candidates"][0]["decision"]
            self.assertTrue(dec["adopted"])
            self.assertEqual(dec["timeout_only_under_rep_incumbent"], ["microcosm.b1.control@1"])
            self.assertTrue(dec["timeout_incumbent_sensitivity"]["passed"])


class TestTask3PickStageElitesFallbackOrdering(unittest.TestCase):
    """Task 3 [P1]: pick_stage_elites prefers positive frontier elites over seed (0.0) when len(chosen) >= 1."""

    def test_run1_gen3_and_gen4_s1_picks_g2a_over_seed(self) -> None:
        """Exact Run #1 Gen 3 S1 (seq=897) & Gen 4 S1 (seq=1439) replay."""

        fallback = [
            {
                "digest": "d_seed", "behavior": "b_seed", "label": "seed",
                "role": "incumbent", "score": 0.2658, "delta": 0.0,
            },
            {
                "digest": "d_g2a", "behavior": "b_g2a", "label": "g2a",
                "role": "elite", "score": 0.2839, "delta": 0.0181,
            },
        ]
        # 1) Gen 3 S1: 1 strict stage winner g3r1b + fallback [seed(0.0), g2a(+0.0181)] -> MUST keep g2a!
        g3_ranked = [{
            "name": "r1b", "label": "g3r1b", "digest": "d_g3r1b", "behavior": "b_g3r1b",
            "beats_incumbent": True, "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.0072,
        }]
        g3_elites = pick_stage_elites(g3_ranked, k=2, fallback_elites=fallback, allow_stepping_stone=True)
        self.assertEqual([e["digest"] for e in g3_elites], ["d_g3r1b", "d_g2a"])
        self.assertEqual(g3_elites[1]["label"], "g2a")
        self.assertAlmostEqual(g3_elites[1]["mean_delta"], 0.0181, places=4)

        # 2) Gen 4 S1: 1 stepping stone g4r1c + fallback [seed(0.0), g2a(+0.0181)] -> MUST keep g2a!
        g4_ranked = [{
            "name": "r1c", "label": "g4r1c", "digest": "d_g4r1c", "behavior": "b_g4r1c",
            "beats_incumbent": False, "paired": 4, "better": 2, "total_tasks": 4,
            "mean_delta": 0.0135, "hl_delta": 0.0135, "robust_delta": -0.01, "min_delta": -0.02, "win_rate": 0.5,
        }]
        g4_elites = pick_stage_elites(g4_ranked, k=2, fallback_elites=fallback, allow_stepping_stone=True)
        self.assertEqual([e["digest"] for e in g4_elites], ["d_g4r1c", "d_g2a"])
        self.assertTrue(g4_elites[0].get("stepping_stone"))

    def test_ranking_among_multiple_elites_incumbent_and_nonpositive_elites(self) -> None:
        winner = [{
            "name": "r1a", "label": "g4r1a", "digest": "d_w", "behavior": "b_w",
            "beats_incumbent": True, "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.02,
        }]
        # Multiple positive elites: highest positive delta wins ahead of incumbent
        fb_multi = [
            {"digest": "d_seed", "behavior": "b_seed", "label": "seed", "role": "incumbent", "delta": 0.0},
            {"digest": "d_e1", "behavior": "b_e1", "label": "g2b", "role": "elite", "delta": 0.009},
            {"digest": "d_e2", "behavior": "b_e2", "label": "g2a", "role": "elite", "delta": 0.025},
        ]
        elites_multi = pick_stage_elites(winner, k=2, fallback_elites=fb_multi)
        self.assertEqual([e["digest"] for e in elites_multi], ["d_w", "d_e2"])

        # Negative and zero-delta elites MUST stay behind incumbent
        fb_nonpos = [
            {"digest": "d_seed", "behavior": "b_seed", "label": "seed", "role": "incumbent", "delta": 0.0},
            {"digest": "d_zero", "behavior": "b_zero", "label": "g1z", "role": "elite", "delta": 0.0},
            {"digest": "d_neg", "behavior": "b_neg", "label": "g1n", "role": "elite", "delta": -0.0026},
        ]
        elites_nonpos = pick_stage_elites(winner, k=2, fallback_elites=fb_nonpos)
        self.assertEqual([e["digest"] for e in elites_nonpos], ["d_w", "d_seed"])

        # Prior positive elite re-evaluated negatively in this stage drops behind incumbent!
        ranked_refuted = [
            winner[0],
            {"name": "r1_old", "label": "g2a", "digest": "d_e2", "behavior": "b_e2",
             "beats_incumbent": False, "paired": 4, "better": 1, "total_tasks": 4, "mean_delta": -0.015},
        ]
        elites_refuted = pick_stage_elites(ranked_refuted, k=2, fallback_elites=[fb_multi[0], fb_multi[2]])
        self.assertEqual([e["digest"] for e in elites_refuted], ["d_w", "d_seed"])

        # When len(chosen) == 0, raw fallback order [incumbent, elite] is preserved cleanly!
        ranked_none = [{
            "name": "r1bad", "label": "g4r1bad", "digest": "d_bad", "behavior": "b_bad",
            "beats_incumbent": False, "paired": 4, "better": 0, "total_tasks": 4, "mean_delta": -0.05,
        }]
        elites_none = pick_stage_elites(ranked_none, k=2, fallback_elites=[fb_multi[0], fb_multi[2]])
        self.assertEqual([e["digest"] for e in elites_none], ["d_seed", "d_e2"])


class TestTask4CanonicalIsLocallyDegradedSmoke(unittest.TestCase):
    """Task 4 [P1]: Exported canonical is_locally_degraded_smoke() helper matching select_local_finalists."""

    def test_exported_in_all_and_matches_run4_g10b_and_boundaries(self) -> None:
        self.assertIn("is_locally_degraded_smoke", relay_mod.__all__)
        # Exact Run #4 G10 g10b (smoke -0.0115, 1/4)
        self.assertTrue(is_locally_degraded_smoke(-0.0115, 1, 4))
        # Zero-improved branch: better == 0 and mean_delta < -0.001
        self.assertTrue(is_locally_degraded_smoke(-0.0011, 0, 4))
        self.assertFalse(is_locally_degraded_smoke(-0.001, 0, 4))
        self.assertFalse(is_locally_degraded_smoke(-0.0005, 0, 4))
        # Half-or-fewer improved branch: mean_delta <= -0.005 and better <= total // 2
        self.assertTrue(is_locally_degraded_smoke(-0.005, 2, 4))
        self.assertFalse(is_locally_degraded_smoke(-0.005, 3, 4))
        self.assertFalse(is_locally_degraded_smoke(-0.0049, 2, 4))
        self.assertTrue(is_locally_degraded_smoke(-0.005, 1, 3))
        self.assertFalse(is_locally_degraded_smoke(-0.005, 2, 3))
        # Edge / invalid inputs
        self.assertFalse(is_locally_degraded_smoke(-0.10, 0, 1))
        self.assertFalse(is_locally_degraded_smoke(-0.10, 0, 0))
        self.assertFalse(is_locally_degraded_smoke(None, 0, 4))
        self.assertFalse(is_locally_degraded_smoke(float("nan"), 0, 4))
        self.assertFalse(is_locally_degraded_smoke(float("-inf"), 0, 4))

    def test_select_local_finalists_prunes_run4_g10b_via_canonical_helper(self) -> None:
        cands = [
            {
                "name": "a",
                "digest": "d_g10a",
                "smoke": {
                    "tasks": {
                        "b1": {"status": "ok", "score": 0.200, "incumbent_score": 0.198},
                        "B1_OOD_A": {"status": "ok", "score": 0.281, "incumbent_score": 0.280},
                        "b2": {"status": "ok", "score": 0.292, "incumbent_score": 0.291},
                        "B2_OOD_A": {"status": "ok", "score": 0.322, "incumbent_score": 0.323},
                    }
                },
            },
            {
                "name": "b",
                "digest": "d_g10b",
                "smoke": {
                    "tasks": {
                        "b1": {"status": "ok", "score": 0.180, "incumbent_score": 0.198},       # -0.018
                        "B1_OOD_A": {"status": "ok", "score": 0.282, "incumbent_score": 0.280}, # +0.002
                        "b2": {"status": "ok", "score": 0.275, "incumbent_score": 0.291},       # -0.016
                        "B2_OOD_A": {"status": "ok", "score": 0.309, "incumbent_score": 0.323}, # -0.014
                    }
                },
            },
        ]
        # V40 RC-P0-2: ex-ante prune strictly degraded sibling `b` (robust_delta < -min_delta, <50% better)
        # whenever a non-degraded positive sibling (`a`) exists, even when len(items) <= cap!
        kept_within, pruned_within = select_local_finalists(cands, limit=2, total_tasks=4)
        self.assertEqual([c["name"] for c in kept_within], ["a"])
        self.assertEqual([c["name"] for c, _ in pruned_within], ["b"])

        kept, pruned = select_local_finalists(cands, limit=1, total_tasks=4)
        self.assertEqual([c["name"] for c in kept], ["a"])
        self.assertEqual(len(pruned), 1)
        self.assertEqual(pruned[0][0]["name"], "b")


class TestTask5RelayRefreshAndEdgeCases(unittest.TestCase):
    """Task 5 [P2]: Gen 3 double-refresh elimination, relay is_ks, provider_starved, parser, FT GPU telemetry."""

    def test_5a_gen3_relay_refresh_records_probes_diags_and_skips_duplicate_final_refresh(self) -> None:
        """Exact Run #1 Gen 3 flow: Gen 3 Relay refreshes 1 rep/task (recording hidden probes & diagnostics),
        then Gen 3 Final reuses Gen 3 Relay + Gen 0 (5 reps/task) with ZERO duplicate Final incumbent episodes!"""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            tasks, benches, stages = [], {}, {}
            for i in range(4):
                tid = f"t{i}"
                t = synthetic_task(
                    id=tid,
                    dataset=f"g{i % 2}",
                    probes=({"id": "p0", "kind": "sign", "input": "u0", "target": "y0", "direction": "positive"},),
                    diagnostics={"bounds": {"y0": [-10.0, 10.0]}},
                )
                b = synthetic_bench(task=t, frame=synthetic_frame(days=40, seed=300 + i))
                tasks.append(t)
                benches[tid] = b
                stages[tid] = b.stage(SCORED_STAGE)

            gates = SuiteGates(
                test="t", confidence=0.95, min_delta=0.005, task_cap=0.03,
                require_probes=True, min_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.10,
            )
            suite = SimpleNamespace(
                id="cd_v25", title="CD", train=[t.id for t in tasks], holdout=[], digest="sd_v25",
                gates=gates, tasks=lambda _: list(tasks),
            )
            cfg = EvolveConfig(
                suite="cd_v25", harness="seed", generations=6, repeats=2,
                relay_stages=2, evolver_minutes=90.0, reuse_incumbent=True,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = benches
            evo._judge_protocol = lambda: JUDGE_PROTOCOL  # type: ignore[method-assign]

            seed_h = _fake_harness("seed", "dig_seed")
            cand_h = _fake_harness("g3a", "dig_g3a")
            harnesses = {"dig_seed": seed_h, "dig_g3a": cand_h}
            snap = Snapshot(0, {t.id: None for t in tasks})
            run_id = "evo:gen3_nodup"

            # Populate Gen 0 (R=4 = 16 unbiased seed episodes) + Gen 1-2 empty finished rounds
            g0_eps = [
                _make_ep(
                    f"ep:g0:{t.id}:{r}", t.id, 0.25 + 0.005 * r, rep=r,
                    probes={"probe_status": "passed", "probe_pass_rate": 0.90, "probe_passed": True},
                    diagnostics={"count": 1, "passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"},
                )
                for t in tasks for r in range(4)
            ]
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "seed": {"digest": "dig_seed", "name": "seed"},
                    "suite": {"digest": "sd_v25"},
                    "config": cfg.to_dict(),
                })
                ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "dig_seed"})
                ledger.append(run_id, "round_planned", {
                    "id": "p0", "generation": 0, "incumbent": "dig_seed", "measurement": "m1",
                    "expert_until": 0, "guidance": snap.guidance, "candidates": [], "fast_track": False,
                })
                ledger.append(run_id, "episodes_finished", {"generation": 0, "episodes": g0_eps})
                ledger.append(
                    run_id, "round_finished", {"generation": 0, "incumbent": "dig_seed", "outcome": "baseline"}
                )
                for g in (1, 2):
                    ledger.append(run_id, "round_started", {"generation": g, "incumbent": "dig_seed"})
                    ledger.append(
                        run_id, "round_finished",
                        {"generation": g, "incumbent": "dig_seed", "outcome": "no_candidates"},
                    )

            # 1) Verify _relay_propose prefetches probes & diagnostics on role=="incumbent" relay refresh episodes!
            probe_calls: list[str] = []
            diag_calls: list[str] = []

            def fake_v2_probe_and_diag(task, entry, ev, harness, **kw):
                dsum = None
                psum = None
                if kw.get("need_diag"):
                    diag_calls.append(entry["episode"])
                    dsum = {"count": 1, "passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"}
                if kw.get("need_probe"):
                    probe_calls.append(entry["episode"])
                    psum = {"probe_status": "passed", "probe_pass_rate": 0.95, "probe_passed": True}
                return dsum, psum

            def fake_plan_stage(rid, gen, stage, total_stages, *a, **kw):
                st_tasks = tasks[:2] if stage == 1 else tasks[2:]
                st_plan = f"rp_g3_s{stage}"
                st_cand = {
                    "name": f"r{stage}a", "label": f"g3r{stage}a",
                    "digest": "dig_g3a", "behavior": "beh_g3a", "harness": cand_h,
                }
                evo._log(rid, "relay_stage_planned", {
                    "generation": gen, "stage": stage, "total_stages": total_stages,
                    "plan_id": st_plan, "measurement": "m1", "tasks": [t.id for t in st_tasks],
                    "candidates": [{k: v for k, v in st_cand.items() if k != "harness"}],
                })
                return st_plan, st_tasks, [st_cand]

            def fake_relay_eps(rid, gen, stage, stage_found, inc, stage_tasks, need_inc_tasks, snap_arg, plan_id):
                eps = []
                for t in need_inc_tasks:
                    eps.append(_make_ep(f"ep:g3r{stage}:inc:{t.id}", t.id, 0.27, rep=0, relay_stage=stage))
                for t in stage_tasks:
                    for c in stage_found:
                        eps.append(_make_ep(
                            f"ep:g3r{stage}:{c['name']}:{t.id}", t.id, 0.30,
                            harness=c["digest"], role="candidate", candidate=c["name"], rep=0, relay_stage=stage,
                        ))
                return eps

            def fake_eval(entry: dict) -> Evaluation:
                return _eval_with_score(stages[entry["task"]], float(entry["score"]), label=entry["role"])

            seen_final_inc_jobs: list[tuple] = []

            def fake_final_episodes(rid, gen, jobs, snap_arg, plan_id, **kw):
                reused_inc = list(kw.get("reused_incumbent") or ())
                # Record whether Final tried to launch ANY fresh incumbent jobs!
                if not reused_inc:
                    seen_final_inc_jobs.extend(j for j in jobs if j[1] == "incumbent")
                cand_eps = [
                    _make_ep(
                        f"ep:g3fin:{name}:{t.id}:{r}", t.id, 0.30,
                        harness=h.digest, role="candidate", candidate=name, rep=r,
                        probes={"probe_status": "passed", "probe_pass_rate": 0.95, "probe_passed": True},
                        diagnostics={"count": 1, "passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"},
                    )
                    for h, role, name in jobs if role == "candidate"
                    for t in tasks for r in range(2)
                ]
                return [*reused_inc, *cand_eps]

            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_plan_relay_stage", side_effect=fake_plan_stage),
                patch.object(evo, "_relay_stage_fast_track", return_value=(False, False)),
                patch.object(evo, "_relay_episodes", side_effect=fake_relay_eps),
                patch.object(evo, "_run_entry_v2_probe_and_diag", side_effect=fake_v2_probe_and_diag),
                patch.object(evo, "_evaluation", side_effect=fake_eval),
                patch.object(evo, "_episodes", side_effect=fake_final_episodes),
                patch.object(evo, "_record_template_attribution"),
                patch.object(evo, "_record_round_playbook"),
            ):
                view_before = evo.view(run_id)
                evo._round(run_id, view_before, evo.state(view_before))

            # Hidden probes & diagnostics WERE recorded on all 4 incumbent + 4 candidate Gen 3 relay episodes (8 total)!
            self.assertEqual(len(probe_calls), 8)
            self.assertEqual(len(diag_calls), 8)
            self.assertEqual(sum(1 for ep in probe_calls if ":inc:" in ep), 4)
            self.assertEqual(sum(1 for ep in probe_calls if ":inc:" not in ep), 4)
            self.assertEqual(sum(1 for ep in diag_calls if ":inc:" in ep), 4)
            self.assertEqual(sum(1 for ep in diag_calls if ":inc:" not in ep), 4)
            # Final ran ZERO duplicate incumbent episodes!
            self.assertEqual(seen_final_inc_jobs, [])

            final_view = evo.view(run_id)
            g3_round = final_view["rounds"][-1]
            self.assertEqual(g3_round["generation"], 3)
            self.assertTrue(g3_round["plan"].get("incumbent_reused"))
            # Relay stage incumbent episodes have probes & diagnostics persisted on ledger!
            relay_inc_eps = [
                ep
                for st in g3_round["relay_stages"]
                for ep in st["episodes"]
                if ep["role"] == "incumbent"
            ]
            self.assertEqual(len(relay_inc_eps), 4)
            for ep in relay_inc_eps:
                self.assertEqual(ep["probes"]["probe_pass_rate"], 0.95)
                self.assertEqual(ep["diagnostics"]["violation_rate"], 0.0)
            # Final comparison pooled ALL 5 unique unbiased reps/task (1 Gen 3 Relay + 4 Gen 0 = 20 total)!
            dec = g3_round["candidates"][0]["decision"]
            self.assertEqual(dec["incumbent_pool_count"], 20)
            # And in Gen 4 & Gen 5, _incumbent_baseline and _reusable_incumbent_episodes see Gen 3 Relay cleanly!
            with patch.object(evo, "_evaluation", side_effect=fake_eval):
                bl_g5 = evo._incumbent_baseline(final_view, seed_h, snap, generation=5, measurement="m1")
                reused_g5 = evo._reusable_incumbent_episodes(final_view, seed_h, snap, "m1", generation=5)
            self.assertEqual(len(bl_g5), 4)
            self.assertIsNotNone(reused_g5)
            assert reused_g5 is not None
            self.assertEqual(reused_g5[1], 3)

            # 2) Newly-adopted stochastic incumbent with 0 prior unbiased reps + 1 fresh Gen 3 Relay rep/task:
            #    _incremental_incumbent_refresh_repeats returns 1 (not None/2) so Final runs 1 more (1+1=2)!
            new_inc = _fake_harness("g2a", "dig_g2a")
            view_new_inc = {
                "rounds": [{
                    "generation": 3,
                    "finished": False,
                    "relay_stages": [{
                        "stage": 1, "finished": True, "measurement": "m1",
                        "episodes": [
                            _make_ep(f"ep:g3r:new:{t.id}", t.id, 0.30, harness="dig_g2a", relay_stage=1)
                            for t in tasks
                        ],
                    }],
                }]
            }
            with patch.object(evo, "_evaluation", side_effect=fake_eval):
                self.assertIsNone(evo._reusable_incumbent_episodes(view_new_inc, new_inc, snap, "m1", generation=3))
                self.assertEqual(
                    evo._incremental_incumbent_refresh_repeats(view_new_inc, new_inc, snap, "m1", generation=3),
                    1,
                )

    def test_5b_relay_is_ks_uses_scored_start_and_excludes_timeouts_and_crashes(self) -> None:
        """Exact Run #1 ep:4279936920fd (finished, scored_start=True, kept_start=False) gets kept_start=True,
        while ep:803e065ab66b (timeout, scored_start=True) and crashed exit_code=1 are excluded!"""

        tasks = [SimpleNamespace(id="t_fin"), SimpleNamespace(id="t_to"), SimpleNamespace(id="t_crash")]
        cands = [{"name": "r1a", "label": "g3r1a", "digest": "d_a", "behavior": "b_a"}]
        baseline = {"t_fin": 0.20, "t_to": 0.20, "t_crash": 0.20}
        entries = [
            # Finished normally, scored on start template without explicit keep_start() (ep:4279936920fd)
            _make_ep(
                "ep:4279936920fd", "t_fin", 0.25, harness="d_a", role="candidate", candidate="r1a",
                status="finished", exit_code=0, scored_start=True, kept_start=False,
            ),
            # Timeout fallback to start template (ep:803e065ab66b) -> MUST NOT be marked kept_start
            _make_ep(
                "ep:803e065ab66b", "t_to", 0.25, harness="d_a", role="candidate", candidate="r1a",
                status="timeout", exit_code=1, scored_start=True, kept_start=False,
            ),
            # Non-zero exit crash -> MUST NOT be marked kept_start
            _make_ep(
                "ep:crash", "t_crash", 0.25, harness="d_a", role="candidate", candidate="r1a",
                status="finished", exit_code=1, scored_start=True, kept_start=False,
            ),
        ]
        ranked = rank_stage_candidates(cands, entries, tasks, incumbent_baseline=baseline)
        td_by_task = {td["task"]: td for td in ranked[0]["task_deltas"]}
        self.assertTrue(td_by_task["t_fin"].get("kept_start"))
        self.assertFalse(td_by_task["t_to"].get("kept_start", False))
        self.assertFalse(td_by_task["t_crash"].get("kept_start", False))

        # Verify select_finalists episode fallback (when task_deltas lacks kept_start) uses the same rule!
        # Construct an 8-task relay where t_fin has a -0.095 dip on R=1 (requires kept_start=True relaxation!)
        tasks_8 = [SimpleNamespace(id=f"t{i}") for i in range(8)]
        cands_8 = [{"name": "r1a", "label": "g4r1a", "digest": "d_a", "behavior": "b_a"}]
        # Exact boundary where SD=0.015 alone caps tail at 0.06 + 1.5*0.015 = 0.0825 (< 0.095 -> REJECT),
        # while kept_start=True adds +0.5*0.03 = 0.015 -> cap 0.0975 (> 0.095 -> PASS)!
        eps_8 = [
            _make_ep(
                "ep:t0", "t0", 0.205, harness="d_a", role="candidate", candidate="r1a",
                status="finished", exit_code=0, scored_start=True, kept_start=False,
            ),
            *(
                _make_ep(
                    f"ep:t{i}", f"t{i}", 0.332, harness="d_a", role="candidate", candidate="r1a",
                    status="finished", exit_code=0, scored_start=False, kept_start=False,
                )
                for i in range(1, 8)
            ),
        ]
        row_8 = {
            "name": "r1a", "label": "g4r1a", "digest": "d_a", "beats_incumbent": True,
            "paired": 8, "better": 7, "total_tasks": 8, "mean_delta": 0.016125, "hl_delta": 0.032,
            "candidate_replicates": 1,
            "task_deltas": [
                {"task": "t0", "candidate": 0.205, "incumbent": 0.300, "delta": -0.095, "incumbent_sd": 0.015},
                *(
                    {"task": f"t{i}", "candidate": 0.332, "incumbent": 0.300, "delta": 0.032, "incumbent_sd": 0.015}
                    for i in range(1, 8)
                ),
            ],
        }
        stage_clean = {
            "stage": 1, "tasks": [t.id for t in tasks_8], "candidates": cands_8,
            "episodes": eps_8, "ranking": [row_8],
        }
        fin_clean = select_finalists([stage_clean], limit=1, min_delta=0.005, task_cap=0.03)
        self.assertEqual([c["digest"] for c in fin_clean], ["d_a"])

        # Same stage but ep:t0 was a timeout fallback -> kept_start=False -> relaxation NOT granted -> rejected!
        eps_8_timeout = [{**eps_8[0], "status": "timeout", "exit_code": 1}, *eps_8[1:]]
        stage_timeout = {**stage_clean, "episodes": eps_8_timeout}
        fin_timeout = select_finalists([stage_timeout], limit=1, min_delta=0.005, task_cap=0.03)
        self.assertEqual(fin_timeout, [])

    def test_5c_is_provider_starved_false_on_finished_episodes(self) -> None:
        finished_slow = {
            "status": "finished",
            "exit_code": 0,
            "local_evaluations": 3,
            "submissions": 1,
            "provider_starved": False,
            "stats": {"provider_starved": False, "excess_slow_wait_seconds": 450.0},
        }
        self.assertFalse(_is_provider_starved(finished_slow))
        self.assertFalse(_is_provider_starved({**finished_slow, "provider_starved": True}))
        health = _episode_health_fields(finished_slow, budget_seconds=1800.0)
        self.assertNotIn("provider_starved", health)
        self.assertEqual(health["excess_slow_wait_seconds"], 450.0)

        # Timeout episode with >= 600s legacy excess wait (and without explicit provider_starved=False) returns True
        timeout_slow = {
            "status": "timeout",
            "exit_code": 1,
            "local_evaluations": 3,
            "submissions": 1,
            "stats": {"excess_slow_wait_seconds": 650.0},
        }
        self.assertTrue(_is_provider_starved(timeout_slow))
        self.assertTrue(_episode_health_fields(timeout_slow, budget_seconds=1800.0).get("provider_starved"))

    def test_5d_parse_check_candidate_rejection_full_20kb_and_compact_json(self) -> None:
        # 1) Long summary (>4096 bytes) pushing "problems" past old 4096 cutoff (truncated at ~18KB)
        long_summary_truncated = (
            '{\n  "name": "a",\n  "ok": false,\n  "status": "invalid",\n'
            '  "summary": "' + ("s" * 5500) + '",\n'
            '  "problems": ["probe gate failed"],\n'
            '  "smoke": {"blob": "' + ("x" * 10000)
        )
        self.assertTrue(_parse_check_candidate_rejection_result(long_summary_truncated))

        # 2) Compact JSON (no spaces after colons) with long summary and truncated tail
        compact_truncated = (
            '{"name":"a","ok":false,"status":"invalid","summary":"'
            + ("s" * 5000)
            + '","problems":["zero-skill cell collapse"],"smoke":{"blob":"'
            + ("x" * 8000)
        )
        self.assertTrue(_parse_check_candidate_rejection_result(compact_truncated))

        # 3) Compact JSON with collect_timed_out:true MUST return False
        compact_collect_to = (
            '{"name":"a","ok":false,"status":"invalid","collect_timed_out":true,'
            '"problems":["timed out"],"smoke":{"blob":"' + ("x" * 5000)
        )
        self.assertFalse(_parse_check_candidate_rejection_result(compact_collect_to))

        # 4) Compact JSON with empty problems:[] MUST return False
        compact_empty_probs = (
            '{"name":"a","ok":false,"status":"invalid","problems":[],"smoke":{"blob":"' + ("x" * 5000)
        )
        self.assertFalse(_parse_check_candidate_rejection_result(compact_empty_probs))

    def test_5e_fast_track_gpu_telemetry_copied_into_entry(self) -> None:
        # Unit check on helper for Mode B and Mode A
        rep_modeb = {
            "status": "ok",
            "score": 0.2738,
            "seconds": 45.2,
            "python_seconds": 30.1,
            "model_tool_seconds": 15.1,
            "model_cache_hits": 42,
            "model_cache_misses": 18,
            "model_tool_error_count": 0,
            "model_tool_device_used": "cuda",
            "model_tool_devices_used": ["cuda"],
            "cells": [],
        }
        tel = _extract_fast_track_model_telemetry(rep_modeb, model_context_active=True)
        self.assertEqual(tel["model_tool_seconds"], 15.1)
        self.assertEqual(tel["model_cache_hits"], 42)
        self.assertEqual(tel["model_tool_cache_hits"], 42)
        self.assertEqual(tel["model_cache_misses"], 18)
        self.assertEqual(tel["model_tool_cache_misses"], 18)
        self.assertEqual(tel["model_tool_error_count"], 0)
        self.assertEqual(tel["model_tool_device_used"], "cuda")
        self.assertEqual(tel["model_tool_devices_used"], ["cuda"])

        # Mode A (model_context_active=False, all zero/empty) emits {}
        rep_modea = {
            "status": "ok", "score": 0.25, "seconds": 3.0, "python_seconds": 3.0,
            "model_tool_seconds": 0.0, "model_cache_hits": 0, "model_cache_misses": 0,
            "model_tool_error_count": 0, "model_tool_device_used": None, "model_tool_devices_used": [],
        }
        self.assertEqual(_extract_fast_track_model_telemetry(rep_modea, model_context_active=False), {})

        # End-to-end _fast_track_templates persists all GPU telemetry keys onto entry!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tpl_dir = root / "h_g9a" / "template"
            tpl_dir.mkdir(parents=True)
            (tpl_dir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")

            bench = synthetic_bench()
            task = bench.task
            ev = _eval_with_score(bench.stage(SCORED_STAGE), 0.2738, label="g9a")
            suite = SimpleNamespace(
                id="mc2", title="MC2", train=[task.id], holdout=[], digest="sd_mc2",
                gates=SuiteGates(), tasks=lambda _: [task],
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(EvolveConfig(suite="mc2", repeats=2), root / "ledger.sqlite3")
            evo.benches = {task.id: bench}
            h_g9a = _fake_harness("g9a", "dig_g9a", root=root / "h_g9a")
            snap = Snapshot(0, {task.id: None})

            with (
                patch("ecogym.evolution.loop.discover_runtime", return_value=object()),
                patch("ecogym.evolution.loop.ecogym_home", return_value=root / "home"),
                patch("ecogym.evolution.loop.scratch_root", return_value=root),
                patch.object(evo, "_ensure_model_context", return_value=object()),
                patch("ecogym.evolution.loop.judge_steady", return_value=(rep_modeb, ev)),
            ):
                entries = evo._fast_track_templates(
                    "evo:r4_ft", 10, [(h_g9a, "candidate", "a")], snap, "plan12345678", notify=False
                )
            self.assertEqual(len(entries), 1)
            entry = entries[0]
            self.assertEqual(entry["model_tool_seconds"], 15.1)
            self.assertEqual(entry["model_cache_hits"], 42)
            self.assertEqual(entry["model_tool_cache_hits"], 42)
            self.assertEqual(entry["model_cache_misses"], 18)
            self.assertEqual(entry["model_tool_cache_misses"], 18)
            self.assertEqual(entry["model_tool_error_count"], 0)
            self.assertEqual(entry["model_tool_device_used"], "cuda")
            self.assertEqual(entry["model_tool_devices_used"], ["cuda"])


if __name__ == "__main__":
    unittest.main()
