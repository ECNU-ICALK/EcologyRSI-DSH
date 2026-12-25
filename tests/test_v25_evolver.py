"""Comprehensive unit tests for V25 evolver fixes (Tasks 1-6).

Reproduces every live and adversarial audit finding:
1. [Task 1] `_collect_ancestor_digests` no longer unconditionally bans rejected
   `bootstrap_graduated_candidate` from Gen 2+ crossover, while adopted ones still become ancestors once superseded.
2. [Task 2] `_rank_crossover_pairwise_rows` & `render_crossover_brief` compare `eval_basis="template_direct"`
   rows on template scale (`incumbent_ref_score` / `incumbent_template_score`) instead of agent `incumbent_score`,
   and `run_evolver` wires `incumbent_template_score=inc_tpl_score`.
3. [Task 3] Check-vs-collect parity: `_is_locally_degraded_smoke` matches `relay.select_local_finalists`,
   `screen_templates` surfaces `local_smoke_degraded` in `check_candidate_blockers` & `warnings`, and
   `check_candidate` blocks Run #4 G10 `g10b`-style degraded templates while preserving single-slot,
   final-second fallback, and naive `seed` exemptions.
4. [Task 4] `evolver_follow_up` & `_select_follow_up_widest` filter out superseded `seed`-only pairs and
   already-reviewed pairs (Run #3 Gen 2/4/9, Run #4 Gen 8), and skip prose follow-ups under
   `force_template_only=True` when no fresh post-incumbent contrast pair exists.
5. [Task 5] `_reconcile_candidate_base` reconciles stale pre-seeded `self.bases[name]` when a candidate
   overwrites its template via bash and declares `base: incumbent` or another archived label (Run #3 Gen 8 `g8b`),
   while refusing reconciliation when template similarity still favors the pre-seeded parent.
6. [Task 6] Blend-probe step-down aligns `probe_bar` with `suite.py` (`CALIBRATED_PROBE_RATCHET_CAP=0.90` &
   `probe_regression_tol=0.02`), clears stale unconstrained `blend_*`/`frontier_blend_*` keys on empty
   `step_blend` fallback, passes bounded `budget_event` / wall-clock caps from `train_standalone_model`, and
   propagates `model_tool_device_used` / `model_tool_devices_used` from judge reports at `_judge_template_stage`.
"""

from __future__ import annotations

import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes.judge import Limits, calibration_pre_stage
from ecogym.episodes.models import ArtifactStore, ModelToolsConfig, ModelToolsContext
from ecogym.episodes.workspace import LOCAL_STAGE
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.suite import CALIBRATED_PROBE_RATCHET_CAP, evaluate_probe_gate
from ecogym.evolution import evolver
from ecogym.evolution.evolver import (
    CALIBRATED_PROBE_FLOOR,
    DEFAULT_LOCAL_SELECTION,
    DEFAULT_STANDALONE_PROBE_FLOOR,
    LOCAL_DEGRADED_PIVOT_RESERVE_SECONDS,
    PRE_LOCAL_STAGE,
    EvolverSettings,
    EvolverTools,
    _calibrated_blend_probe_bar,
    _collect_ancestor_digests,
    _is_locally_degraded_smoke,
    _rank_crossover_pairwise_rows,
    _select_follow_up_widest,
    copy_tree,
    evolver_follow_up,
    render_crossover_brief,
    run_evolver,
    smoke_cache_key,
)
from ecogym.evolution.relay import _local_smoke_stats
from ecogym.harness import Harness, normalize, seed, store, write_meta
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.task.spec import Target
from ecogym.task.suite import SuiteGates, SuiteSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_harness(
    folder: Path,
    *,
    name: str,
    predictor_code: str,
    summary: str = "",
) -> Harness:
    base = seed()
    folder.mkdir(parents=True, exist_ok=True)
    copy_tree(base.root, folder)
    (folder / "template" / "predictor.py").write_text(predictor_code, encoding="utf-8")
    normalize(folder, name=name, parent="", author="test")
    if summary:
        loaded = Harness.load(folder)
        write_meta(
            folder,
            name=loaded.name,
            parent=loaded.parent,
            author=loaded.author,
            summary=summary,
            agent=loaded.agent,
        )
    return Harness.load(folder)


def _make_action_bench(
    *,
    task_id: str,
    dataset: str = "ds_v25",
    targets: tuple[str, ...] = ("y_main",),
    horizons: tuple[int, ...] = (1, 2, 4, 8),
    with_probes: bool = True,
    days: int = 60,
    seed_val: int = 17,
):
    rng = np.random.default_rng(seed_val)
    n = days * 24
    hours = np.arange(1_000_000, 1_000_000 + n, dtype=np.int64)
    u = np.clip(np.sin(2.0 * np.pi * (hours % 24) / 24.0) + rng.normal(0.0, 0.25, size=n), -2.0, 2.0)
    cols: dict[str, np.ndarray] = {"u": u.astype(np.float64)}
    col_specs: dict[str, ColumnSpec] = {"u": ColumnSpec("u", "action", "u")}
    for idx, tname in enumerate(targets):
        y = (
            10.0
            + idx
            + 1.5 * np.sin(2.0 * np.pi * (hours % 24) / 24.0)
            + 0.8 * u
            + rng.normal(0.0, 0.1, size=n)
        )
        cols[tname] = y.astype(np.float64)
        col_specs[tname] = ColumnSpec(tname, "state", "u")
    frame = Frame.build(dataset, "1h", [("A", hours, cols)], col_specs)
    probes = (
        (
            {
                "name": "act_monotone",
                "column": "u",
                "target": targets[0],
                "delta": 1.0,
                "expected_sign": 1,
                "horizons": horizons[:2],
                "min_compliance": 0.75,
            },
        )
        if with_probes
        else ()
    )
    task = synthetic_task(
        id=task_id,
        dataset=dataset,
        targets=tuple(Target(t, 1.0, lo=0.0, hi=30.0) for t in targets),
        horizons=horizons,
        exogenous_roles=("action",),
        known_future_roles=("action",),
        probes=probes,
    )
    return synthetic_bench(task=task, frame=frame)


def _make_tools(
    root: Path,
    *,
    benches: list,
    names: tuple[str, ...] = ("a", "b"),
    suite_gates: SuiteGates | None = None,
    incumbent_episode_probe_rate: float | None = None,
    model_context: ModelToolsContext | None = None,
    incumbent: Harness | None = None,
    archived: dict[str, Harness] | None = None,
    deadline: float | None = None,
) -> EvolverTools:
    inc = incumbent or seed()
    work = root / "work"
    (work / "candidates").mkdir(parents=True, exist_ok=True)
    (work / "proposals").mkdir(parents=True, exist_ok=True)
    (work / "variants").mkdir(parents=True, exist_ok=True)
    (work / "evidence").mkdir(parents=True, exist_ok=True)
    for n in names:
        copy_tree(inc.root, work / "candidates" / n)
    return EvolverTools(
        root=root,
        incumbent=inc,
        names=names,
        tag="v25",
        smoke=benches[0],
        others=benches[1:],
        runtime=None,
        limits=Limits(),
        forbidden=(),
        deadline=(clock.now() + 900.0) if deadline is None else deadline,
        usage=lambda: {},
        event=lambda *_a, **_k: None,
        generation=2,
        archived=archived or {},
        suite_gates=suite_gates,
        incumbent_episode_probe_rate=incumbent_episode_probe_rate,
        model_context=model_context,
    )


def _eval_from_scale(bench, stage_name: str, scale: float, *, solver: str = "s") -> Evaluation:
    if stage_name == PRE_LOCAL_STAGE:
        pre_pair = calibration_pre_stage(bench)
        assert pre_pair is not None
        stg = pre_pair[1]
    else:
        stg = bench.stage(stage_name)
    obs = np.asarray(stg.observed, dtype=np.float64)
    base = np.asarray(stg.baseline, dtype=np.float64)
    pred = base + scale * (obs - base)
    return Evaluation(SimpleNamespace(solver=solver), stg, pred, np.zeros(len(stg.cells), dtype=np.int64))


def _seed_cached_evals(tools: EvolverTools, stage: str, tpl_dig: str, benches: list, evals: dict[str, Evaluation]):
    key = smoke_cache_key(
        stage,
        tpl_dig,
        tuple(b.digest for b in benches),
        tools.limits,
        model_tools_digest=tools._model_tools_digest(),
    )
    tools._evals_store()[key] = dict(evals)


def _fake_runtime(root: Path):
    return SimpleNamespace(
        python=str(Path(os.sys.executable)),
        sandbox=None,
        packages=(),
        cwd=root,
    )


def _fake_gateway():
    gw = SimpleNamespace(
        deadline=clock.now() + 600.0,
        token_budget=100_000,
        has_search=False,
        has_deepseek=False,
        has_free_search=False,
        search_enabled=False,
        tool_call_timeout_ms=600_000,
        budget_hint_callback=None,
        usage=lambda: {"tokens": 0, "calls": 0},
    )
    return gw


def _fake_session(continuations: int = 0):
    return SimpleNamespace(
        status="finished",
        seconds=12.0,
        tokens=1000,
        metered_tokens=1000,
        llm_calls=2,
        answered_calls=2,
        failed_calls=0,
        continuations=continuations,
        stalled_seconds=0.0,
        queued_seconds=0.0,
        lost_seconds=0.0,
        extended_seconds=0.0,
        upstream_error="",
        final_text="done",
        activity={"tool_calls": {}},
        to_dict=lambda: {
            "status": "finished",
            "seconds": 12.0,
            "tokens": 1000,
            "continuations": continuations,
            "final_text": "done",
            "activity": {"tool_calls": {}},
        },
    )


class TestV25Task1BootstrapGraduatedAncestor(unittest.TestCase):
    """Task 1 [P1]: rejected bootstrap_graduated_candidate must stay eligible; adopted one becomes ancestor."""

    def test_rejected_bootstrap_graduated_candidate_stays_eligible_for_crossover(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_seed = _make_harness(root / "seed", name="seed", predictor_code="# seed\nclass Predictor: pass\n")
            h_b1b = _make_harness(root / "b1b", name="b1b", predictor_code="# b1b rejected\nclass Predictor: pass\n")
            h_g2a = _make_harness(root / "g2a", name="g2a", predictor_code="# g2a inc\nclass Predictor: pass\n")

            view = {
                "seed": {"digest": h_seed.digest, "name": "seed"},
                "incumbent": h_g2a.digest,
                "bootstrap_graduated_candidate": {"digest": h_b1b.digest, "label": "b1b"},
                "adoptions": [{"generation": 2, "name": "a", "digest": h_g2a.digest}],
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "incumbent": h_seed.digest,
                        "incumbent_after": h_seed.digest,
                        "candidates": [
                            {
                                "name": "a",
                                "digest": h_b1b.digest,
                                "status": "not_adopted",
                                "decision": {"adopted": False, "reason": "below_min_delta"},
                            }
                        ],
                    },
                    {
                        "generation": 2,
                        "finished": True,
                        "incumbent": h_seed.digest,
                        "incumbent_after": h_g2a.digest,
                        "adopted": "a",
                        "candidates": [
                            {
                                "name": "a",
                                "digest": h_g2a.digest,
                                "parent": h_seed.digest,
                                "status": "adopted",
                                "decision": {"adopted": True, "delta": 0.04},
                            }
                        ],
                    },
                ],
            }

            anc = _collect_ancestor_digests(view, h_g2a.digest)
            self.assertIn(h_seed.digest, anc)
            self.assertNotIn(h_g2a.digest, anc)
            # Core V25 Task 1 assertion: rejected b1b was NEVER an incumbent -> NOT in ancestors!
            self.assertNotIn(h_b1b.digest, anc)

            md = render_crossover_brief(
                h_g2a,
                {"b1b": h_b1b, "seed": h_seed},
                pairs=(),
                points=(),
                diversity={
                    "pairwise": [
                        {
                            "a_digest": h_g2a.digest,
                            "b_digest": h_b1b.digest,
                            "tasks": 4,
                            "err_corr": 0.82,
                            "score_a": 0.28,
                            "score_b": 0.27,
                            "blend_score": 0.295,
                            "blend_gain": 0.015,
                            "eval_basis": "template_direct",
                        }
                    ],
                    "err_corr_vs_incumbent": {h_b1b.digest: 0.82},
                },
                incumbent_template_score=0.28,
                ancestor_digests=anc,
            )
            self.assertIn("## 存档 `b1b`", md)

    def test_adopted_bootstrap_graduated_candidate_becomes_ancestor_once_superseded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_seed = _make_harness(root / "seed", name="seed", predictor_code="# seed\nclass Predictor: pass\n")
            h_b1b = _make_harness(root / "b1b", name="b1b", predictor_code="# b1b adopted\nclass Predictor: pass\n")
            h_g2a = _make_harness(root / "g2a", name="g2a", predictor_code="# g2a supersedes\nclass Predictor: pass\n")

            view_gen2 = {
                "seed": {"digest": h_seed.digest, "name": "seed"},
                "incumbent": h_b1b.digest,
                "bootstrap_graduated_candidate": {"digest": h_b1b.digest, "label": "b1b"},
                "adoptions": [{"generation": 1, "name": "a", "digest": h_b1b.digest}],
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "incumbent": h_seed.digest,
                        "incumbent_after": h_b1b.digest,
                        "adopted": "a",
                        "candidates": [
                            {"name": "a", "digest": h_b1b.digest, "status": "adopted", "decision": {"adopted": True}}
                        ],
                    }
                ],
            }
            # While b1b is still the active incumbent, it is excluded from ancestors
            anc_active = _collect_ancestor_digests(view_gen2, h_b1b.digest)
            self.assertIn(h_seed.digest, anc_active)
            self.assertNotIn(h_b1b.digest, anc_active)

            # Once g2a supersedes b1b, b1b IS captured as an ancestor via adoptions & rounds[*].incumbent
            view_gen3 = {
                **view_gen2,
                "incumbent": h_g2a.digest,
                "adoptions": [
                    {"generation": 1, "name": "a", "digest": h_b1b.digest},
                    {"generation": 2, "name": "a", "digest": h_g2a.digest},
                ],
                "rounds": [
                    *view_gen2["rounds"],
                    {
                        "generation": 2,
                        "finished": True,
                        "incumbent": h_b1b.digest,
                        "incumbent_after": h_g2a.digest,
                        "adopted": "a",
                        "candidates": [
                            {
                                "name": "a",
                                "digest": h_g2a.digest,
                                "parent": h_b1b.digest,
                                "status": "adopted",
                                "decision": {"adopted": True},
                            }
                        ],
                    },
                ],
            }
            anc_superseded = _collect_ancestor_digests(view_gen3, h_g2a.digest)
            self.assertIn(h_b1b.digest, anc_superseded)
            self.assertIn(h_seed.digest, anc_superseded)
            self.assertNotIn(h_g2a.digest, anc_superseded)


class TestV25Task2CrossScaleCrossoverRanking(unittest.TestCase):
    """Task 2 [P1]: template_direct rows must compare on template scale, never agent incumbent_score."""

    def test_rank_crossover_pairwise_rows_separates_template_direct_and_agent_scales(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_inc = _make_harness(root / "inc", name="g5a", predictor_code="# inc\nclass Predictor: pass\n")
            h_t1 = _make_harness(root / "t1", name="g5b", predictor_code="# t1\nclass Predictor: pass\n")
            h_t2 = _make_harness(root / "t2", name="g5c", predictor_code="# t2\nclass Predictor: pass\n")
            h_e1 = _make_harness(root / "e1", name="g4a", predictor_code="# e1\nclass Predictor: pass\n")
            h_e2 = _make_harness(root / "e2", name="g4b", predictor_code="# e2\nclass Predictor: pass\n")

            rows = [
                # Negative-synergy agent episode pair slightly below incumbent agent score 0.35
                {
                    "a_digest": h_inc.digest,
                    "b_digest": h_e1.digest,
                    "tasks": 4,
                    "err_corr": 0.90,
                    "score_a": 0.3500,
                    "score_b": 0.3400,
                    "blend_score": 0.3490,
                    "blend_gain": -0.0010,
                    "eval_basis": "agent_episode",
                },
                # Modest incumbent-beating agent episode pair (+0.0020 over agent 0.35)
                {
                    "a_digest": h_inc.digest,
                    "b_digest": h_e2.digest,
                    "tasks": 4,
                    "err_corr": 0.89,
                    "score_a": 0.3500,
                    "score_b": 0.3480,
                    "blend_score": 0.3520,
                    "blend_gain": 0.0020,
                    "eval_basis": "agent_episode",
                },
                # Template-direct synergy pair: blend 0.2096 vs incumbent template 0.15 (+0.0596!)
                {
                    "a_digest": h_inc.digest,
                    "b_digest": h_t1.digest,
                    "tasks": 4,
                    "err_corr": 0.72,
                    "score_a": 0.1500,
                    "score_b": 0.1600,
                    "blend_score": 0.2096,
                    "blend_gain": 0.0496,
                    "eval_basis": "template_direct",
                },
                # Template-direct pair with explicit per-pair incumbent_ref_score=0.14 (+0.0650!)
                {
                    "a_digest": h_t1.digest,
                    "b_digest": h_t2.digest,
                    "tasks": 4,
                    "err_corr": 0.70,
                    "score_a": 0.1550,
                    "score_b": 0.1500,
                    "blend_score": 0.2050,
                    "blend_gain": 0.0500,
                    "eval_basis": "template_direct",
                    "incumbent_ref_score": 0.1400,
                },
            ]

            ranked = _rank_crossover_pairwise_rows(
                rows,
                incumbent_score=0.35,
                incumbent_template_score=0.15,
            )
            self.assertEqual(
                [(r["a_digest"], r["b_digest"]) for r in ranked],
                [
                    (h_t1.digest, h_t2.digest),  # +0.0650 over explicit ref 0.14
                    (h_inc.digest, h_t1.digest),  # +0.0596 over incumbent_template_score 0.15
                    (h_inc.digest, h_e2.digest),  # +0.0020 over agent incumbent_score 0.35
                    (h_inc.digest, h_e1.digest),  # -0.0010 sub-incumbent
                ],
            )

            archived = {"g5b": h_t1, "g5c": h_t2, "g4a": h_e1, "g4b": h_e2}
            md = render_crossover_brief(
                h_inc,
                archived,
                pairs=(),
                points=(),
                diversity={"pairwise": rows, "err_corr_vs_incumbent": {}},
                incumbent_score=0.35,
                incumbent_template_score=0.15,
            )
            # Top inspiration section must come from template_direct synergy pair g5b x g5c, NOT g4a!
            self.assertIn("## 存档 `g5b`", md)
            self.assertIn("## 存档 `g5c`", md)
            self.assertLess(md.index("| `g5b` | `g5c` |"), md.index("| `incumbent` | `g4a` |"))

            # Without incumbent_template_score or incumbent_ref_score, template_direct rows must NOT
            # be penalized against agent incumbent_score=0.35 (still ranked by blend_gain cleanly).
            tpl_only_rows = [
                {
                    "a_digest": h_t1.digest,
                    "b_digest": h_t2.digest,
                    "tasks": 4,
                    "err_corr": 0.80,
                    "score_a": 0.15,
                    "score_b": 0.16,
                    "blend_score": 0.21,
                    "blend_gain": 0.05,
                    "eval_basis": "template_direct",
                },
                {
                    "a_digest": h_t1.digest,
                    "b_digest": h_e1.digest,
                    "tasks": 4,
                    "err_corr": 0.90,
                    "score_a": 0.15,
                    "score_b": 0.18,
                    "blend_score": 0.17,
                    "blend_gain": -0.01,
                    "eval_basis": "template_direct",
                },
            ]
            ranked_no_tpl_ref = _rank_crossover_pairwise_rows(
                tpl_only_rows,
                incumbent_score=0.35,
                incumbent_template_score=None,
            )
            self.assertEqual(ranked_no_tpl_ref[0]["b_digest"], h_t2.digest)

    def test_run_evolver_wires_incumbent_template_score_to_render_crossover_brief(self) -> None:
        bench = synthetic_bench(task=synthetic_task(id="v25.cs@1", dataset="ds_cs"), frame=synthetic_frame(days=20))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {"ECOGYM_HOME": str(root / "ecogym_home")}):
                h_seed = _make_harness(root / "seed", name="seed", predictor_code="# seed\nclass Predictor: pass\n")
                h_inc = _make_harness(root / "g5a", name="g5a", predictor_code="# g5a\nclass Predictor: pass\n")
                store(h_seed)
                store(h_inc)
                ledger_path = root / "ledger.sqlite3"
                with Ledger(ledger_path):
                    pass
                view = {
                    "run_id": "run:v25cs",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "incumbent": h_inc.digest,
                    "adoptions": [{"generation": 5, "name": "a", "digest": h_inc.digest}],
                    "rounds": [],
                }
                seen_kwargs: list[dict] = []

                def _spy_render(*_args, **kwargs):
                    seen_kwargs.append(dict(kwargs))
                    return ""

                fake_abs = {h_inc.digest: {"score": 0.35, "template_score": 0.15}}
                with (
                    patch.object(evolver, "discover_runtime", return_value=_fake_runtime(root)),
                    patch.object(evolver, "make_gateway", return_value=_fake_gateway()),
                    patch.object(evolver, "run_agent", return_value=_fake_session()),
                    patch.object(evolver, "_warm_incumbent_evals", return_value=({}, {}, {})),
                    patch.object(evolver, "extract_absolute_scores", return_value=fake_abs),
                    patch.object(evolver, "render_crossover_brief", side_effect=_spy_render),
                    patch.object(evolver, "archive_versions", return_value={}),
                    patch.object(evolver, "scratch_root", return_value=root / "scratch"),
                    patch.object(evolver, "ecogym_home", return_value=root / "home"),
                ):
                    run_evolver(
                        run_id="run:v25cs",
                        generation=6,
                        suite=SuiteSpec(
                            id="v25.cs", title="v25", train=(bench.task.id,), holdout=(), gates=SuiteGates()
                        ),
                        tasks=(bench.task,),
                        benches={bench.task.id: bench},
                        incumbent=h_inc,
                        view=view,
                        ledger_path=ledger_path,
                        settings=EvolverSettings(minutes=10.0, candidates=2),
                        repeats=1,
                        episode_minutes=10.0,
                        episode_tokens=100_000,
                        model=None,
                        limits=Limits(),
                        local_selection=DEFAULT_LOCAL_SELECTION,
                        method_research="internal",
                    )

                self.assertEqual(len(seen_kwargs), 1)
                self.assertAlmostEqual(seen_kwargs[0]["incumbent_score"], 0.35, places=6)
                self.assertAlmostEqual(seen_kwargs[0]["incumbent_template_score"], 0.15, places=6)


class TestV25Task3LocalSmokeDegradedGate(unittest.TestCase):
    """Task 3 [P1]: Check-vs-collect parity for local smoke degradation (Run #4 G10 g10b)."""

    def test_is_locally_degraded_smoke_matches_relay_predicate_exactly(self) -> None:
        cases = [
            # (deltas, expected_degraded)
            ([-0.02], False),  # <2 tasks never degraded
            ([-0.002, -0.002, -0.001, -0.001], True),  # 0/4 better & mean < -0.001
            ([-0.0005, -0.0005, -0.0005, -0.0005], False),  # 0/4 better but mean >= -0.001
            ([0.001, -0.015, -0.016, -0.016], True),  # Run #4 G10 g10b: 1/4 better, mean=-0.0115 <= -0.005
            ([0.001, 0.001, -0.012, -0.012], True),  # 2/4 (<= 4//2), mean=-0.0055 <= -0.005
            ([0.001, 0.001, 0.001, -0.030], False),  # 3/4 (> 4//2) improved -> NOT degraded
            ([0.001, -0.006, -0.006, -0.006], False),  # 1/4 better, mean=-0.00425 > -0.005
        ]
        for deltas, expected in cases:
            mean_d = sum(deltas) / len(deltas)
            imp = sum(1 for d in deltas if d > 1e-9)
            self.assertEqual(
                _is_locally_degraded_smoke(mean_d, imp, len(deltas)),
                expected,
                f"mismatch for deltas={deltas}",
            )
            smoke = {
                "tasks": {
                    f"t{i}": {"status": "ok", "score": 0.25 + d, "incumbent_score": 0.25}
                    for i, d in enumerate(deltas)
                }
            }
            relay_st = _local_smoke_stats(smoke)
            relay_deg = bool(relay_st["degraded"]) if relay_st is not None else False
            self.assertEqual(relay_deg, expected, f"relay parity mismatch for deltas={deltas}")
        self.assertFalse(_is_locally_degraded_smoke(None, 0, 4))
        self.assertFalse(_is_locally_degraded_smoke(float("nan"), 0, 4))

    def test_screen_templates_surfaces_local_smoke_degraded_blocker_and_warning(self) -> None:
        benches = [
            synthetic_bench(
                task=synthetic_task(id=f"v25.deg@{i}", dataset=f"ds_{i}"),
                frame=synthetic_frame(days=20, seed=30 + i),
            )
            for i in range(4)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="g9b", predictor_code="# inc g9b\nclass Predictor: pass\n")
            tools = _make_tools(root / "evo", benches=benches, incumbent=inc)
            for vname, code in (
                ("g10b_deg", "# g10b degraded\nclass Predictor: pass\n"),
                ("g10a_good", "# g10a improved\nclass Predictor: pass\n"),
            ):
                vdir = tools.work / "variants" / vname
                copy_tree(inc.root / "template", vdir)
                (vdir / "predictor.py").write_text(code, encoding="utf-8")

            ref_rep = {
                b.task.id: {
                    "status": "ok",
                    "score": 0.25,
                    "coverage": 1.0,
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                    "stderr": "",
                    "cells": [{"cell": "y@1", "skill": 0.25}],
                }
                for b in benches
            }

            def _fake_judge(tpl_dir: Path, *_a, **_kw):
                txt = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                deltas = [0.001, -0.015, -0.016, -0.016] if "g10b degraded" in txt else [0.01, 0.01, 0.01, 0.01]
                return {
                    b.task.id: {
                        "status": "ok",
                        "score": 0.25 + d,
                        "coverage": 1.0,
                        "fit_seconds": 0.1,
                        "seconds": 0.2,
                        "errors": [],
                        "stderr": "",
                        "cells": [{"cell": "y@1", "skill": 0.25 + d}],
                    }
                    for b, d in zip(benches, deltas, strict=True)
                }

            with (
                patch.object(tools, "incumbent_smoke", return_value=ref_rep),
                patch.object(tools, "_judge_template", side_effect=_fake_judge),
                patch.object(tools, "_attach_pre_screen", return_value=None),
            ):
                out = tools.screen_templates(["g10b_deg", "g10a_good"], scope="full")

            by_v = {it["name"]: it for it in out["variants"]}
            g10b = by_v["g10b_deg"]
            g10a = by_v["g10a_good"]
            # V31 Pillar 2: local_smoke_degraded is demoted from hard blocker to advisory warning
            # (preserving local_smoke_degraded telemetry flag and ranking tie-breaker in select_local_finalists).
            self.assertTrue(g10b.get("local_smoke_degraded"))
            self.assertFalse(
                any("local_smoke_degraded" in b for b in g10b.get("check_candidate_blockers") or ()),
                g10b.get("check_candidate_blockers"),
            )
            self.assertTrue(
                any("local_smoke_degraded" in w for w in g10b.get("warnings") or ()),
                g10b.get("warnings"),
            )
            self.assertFalse(g10a.get("local_smoke_degraded", False))
            self.assertNotIn("check_candidate_blockers", g10a)

    def test_check_candidate_blocks_run4_g10b_degraded_and_preserves_exemptions(self) -> None:
        benches = [
            synthetic_bench(
                task=synthetic_task(id=f"v25.chk@{i}", dataset=f"ds_c{i}"),
                frame=synthetic_frame(days=20, seed=40 + i),
            )
            for i in range(4)
        ]

        def _make_reports(scores: list[float], sig_tag: str) -> dict[str, dict]:
            return {
                b.task.id: {
                    "status": "ok",
                    "score": sc,
                    "coverage": 1.0,
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                    "stderr": "",
                    "cells": [{"cell": "y@1", "skill": sc}],
                    "forecast_digest": f"{sig_tag}_{b.task.id}",
                }
                for b, sc in zip(benches, scores, strict=True)
            }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="g9b", predictor_code="# inc g9b\nclass Predictor: pass\n")
            ref_pos = _make_reports([0.25, 0.25, 0.25, 0.25], "inc")
            rep_good = _make_reports([0.26, 0.26, 0.26, 0.26], "good")
            # Run #4 G10 g10b: mean_delta = -0.0115, 1/4 better
            rep_deg = _make_reports([0.251, 0.235, 0.234, 0.234], "deg")

            def _judge_dispatch(tpl_dir: Path, *_a, **_kw):
                txt = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                return rep_deg if "g10b_deg" in txt else rep_good

            # (1) V31 Pillar 2: local_smoke_degraded is demoted to advisory warning (never hard-blocks check_candidate),
            # while still flagging smoke["local_smoke_degraded"]=True and emitting a clear non-blocking warning!
            tools = _make_tools(root / "evo1", benches=benches, names=("a", "b"), incumbent=inc)
            (tools.work / "candidates" / "a" / "template" / "predictor.py").write_text(
                "# g10a_good\nclass Predictor:\n    def fit(self, h): return 1\n", encoding="utf-8"
            )
            (tools.work / "candidates" / "b" / "template" / "predictor.py").write_text(
                "# g10b_deg\nclass Predictor:\n    def fit(self, h): return 2\n", encoding="utf-8"
            )
            with (
                patch.object(tools, "incumbent_smoke", return_value=ref_pos),
                patch.object(tools, "_judge_template", side_effect=_judge_dispatch),
            ):
                chk_a = tools.check_candidate("a")
                self.assertTrue(chk_a["ok"], chk_a.get("problems"))
                chk_b = tools.check_candidate("b")
                self.assertTrue(chk_b["ok"], chk_b.get("problems"))
                self.assertTrue(chk_b["smoke"].get("local_smoke_degraded"))
                self.assertTrue(
                    any("local_smoke_degraded" in w for w in chk_b["warnings"]),
                    chk_b["warnings"],
                )

            # (2) 2-slot session before peer passes: still non-blocking advisory warning
            tools2 = _make_tools(root / "evo2", benches=benches, names=("a", "b"), incumbent=inc)
            (tools2.work / "candidates" / "b" / "template" / "predictor.py").write_text(
                "# g10b_deg\nclass Predictor:\n    def fit(self, h): return 2\n", encoding="utf-8"
            )
            with (
                patch.object(tools2, "incumbent_smoke", return_value=ref_pos),
                patch.object(tools2, "_judge_template", side_effect=_judge_dispatch),
            ):
                chk_first_deg = tools2.check_candidate("b")
                self.assertTrue(chk_first_deg["ok"], chk_first_deg.get("problems"))
                self.assertTrue(chk_first_deg["smoke"].get("local_smoke_degraded"))

            # (3) Final-second fallback exemption: <= reserve left AND no non-degraded peer -> allowed (no deadlock)
            tight_dl = clock.now() + max(5.0, LOCAL_DEGRADED_PIVOT_RESERVE_SECONDS * 0.5)
            tools3 = _make_tools(root / "evo3", benches=benches, names=("a", "b"), incumbent=inc, deadline=tight_dl)
            (tools3.work / "candidates" / "b" / "template" / "predictor.py").write_text(
                "# g10b_deg\nclass Predictor:\n    def fit(self, h): return 2\n", encoding="utf-8"
            )
            with (
                patch.object(tools3, "incumbent_smoke", return_value=ref_pos),
                patch.object(tools3, "_judge_template", side_effect=_judge_dispatch),
            ):
                chk_tight = tools3.check_candidate("b")
                self.assertTrue(chk_tight["ok"], chk_tight.get("problems"))

            # (4) Single-slot exemption: names=("a",) -> never pruned by select_local_finalists -> allowed
            tools4 = _make_tools(root / "evo4", benches=benches, names=("a",), incumbent=inc)
            (tools4.work / "candidates" / "a" / "template" / "predictor.py").write_text(
                "# g10b_deg\nclass Predictor:\n    def fit(self, h): return 2\n", encoding="utf-8"
            )
            with (
                patch.object(tools4, "incumbent_smoke", return_value=ref_pos),
                patch.object(tools4, "_judge_template", side_effect=_judge_dispatch),
            ):
                chk_single = tools4.check_candidate("a")
                self.assertTrue(chk_single["ok"], chk_single.get("problems"))

            # (5) Naive/zero-skill seed baseline exemption (inc_mean == 0.0 <= COLD_START_NAIVE_LOCAL_SCORE)
            ref_seed = _make_reports([0.0, 0.0, 0.0, 0.0], "seed")
            rep_seed_deg = _make_reports([-0.01, -0.01, -0.01, -0.01], "sdeg")
            tools5 = _make_tools(root / "evo5", benches=benches, names=("a", "b"), incumbent=inc)
            (tools5.work / "candidates" / "b" / "template" / "predictor.py").write_text(
                "# g10b_deg\nclass Predictor:\n    def fit(self, h): return 2\n", encoding="utf-8"
            )
            with (
                patch.object(tools5, "incumbent_smoke", return_value=ref_seed),
                patch.object(tools5, "_judge_template", return_value=rep_seed_deg),
            ):
                chk_seed = tools5.check_candidate("b")
                self.assertTrue(chk_seed["ok"], chk_seed.get("problems"))


class TestV25Task4FollowUpWidestAndFastTrack(unittest.TestCase):
    """Task 4 [P1]: Filter obsolete seed / already-reviewed widest pairs & fast-track prose follow-ups."""

    def test_filters_superseded_seed_pairs_and_already_reviewed_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ev_dir = Path(tmp) / "evidence"
            for ep_slug in ("ep-seedhi", "ep-seedlo", "ep-g2ahi", "ep-g2alo"):
                p = ev_dir / "episodes" / ep_slug / "transcript.md"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("# transcript\n", encoding="utf-8")

            view = {
                "seed": {"digest": "dig_seed", "name": "seed"},
                "incumbent": "dig_g2a",
                "adoptions": [{"generation": 2, "name": "a", "digest": "dig_g2a"}],
                "rounds": [
                    {
                        "generation": 0,
                        "incumbent": "dig_seed",
                        "incumbent_after": "dig_seed",
                        "episodes": [
                            {
                                "episode": "ep:seedhi",
                                "harness": "dig_seed",
                                "task": "t1",
                                "status": "finished",
                                "score": 0.295,
                            },
                            {
                                "episode": "ep:seedlo",
                                "harness": "dig_seed",
                                "task": "t1",
                                "status": "finished",
                                "score": 0.001,
                            },
                        ],
                    },
                    {
                        "generation": 2,
                        "incumbent": "dig_seed",
                        "incumbent_after": "dig_g2a",
                        "episodes": [
                            {
                                "episode": "ep:g2ahi",
                                "harness": "dig_g2a",
                                "task": "t1",
                                "status": "finished",
                                "score": 0.340,
                            },
                            {
                                "episode": "ep:g2alo",
                                "harness": "dig_g2a",
                                "task": "t1",
                                "status": "finished",
                                "score": 0.260,
                            },
                        ],
                    },
                ],
            }
            seed_widest = ["episodes/ep-seedhi/transcript.md", "episodes/ep-seedlo/transcript.md"]

            # Post-seed: obsolete seed pair must be rejected in favor of fresh g2a pair
            picked = _select_follow_up_widest(
                seed_widest,
                view=view,
                incumbent_digest="dig_g2a",
                evidence_dir=ev_dir,
                force_template_only=False,
            )
            self.assertEqual(picked, ["episodes/ep-g2ahi/transcript.md", "episodes/ep-g2alo/transcript.md"])

            ask_fn = evolver_follow_up(
                deadline=clock.now() + 1200.0,
                minutes=20.0,
                widest=seed_widest,
                view=view,
                incumbent_digest="dig_g2a",
                evidence_dir=ev_dir,
            )
            msg = ask_fn(1, "first pass summary")
            self.assertIsNotNone(msg)
            self.assertIn("ep-g2ahi", msg or "")
            self.assertNotIn("ep-seedhi", msg or "")

            # Once g2a pair was already reviewed (via prior activity follow_up_widest), do NOT re-assign it
            view_reviewed_act = {
                **view,
                "rounds": [
                    *view["rounds"],
                    {
                        "generation": 3,
                        "incumbent": "dig_g2a",
                        "evolver": {
                            "continuations": 1,
                            "activity": {
                                "follow_up_widest": [
                                    "episodes/ep-g2ahi/transcript.md",
                                    "episodes/ep-g2alo/transcript.md",
                                ]
                            },
                            "final_text": "reviewed",
                        },
                        "episodes": [],
                    },
                ],
            }
            self.assertIsNone(
                _select_follow_up_widest(
                    seed_widest,
                    view=view_reviewed_act,
                    incumbent_digest="dig_g2a",
                    evidence_dir=ev_dir,
                )
            )

            # Also detect prior review via final_text mentioning both episode IDs
            view_reviewed_text = {
                **view,
                "rounds": [
                    *view["rounds"],
                    {
                        "generation": 3,
                        "incumbent": "dig_g2a",
                        "evolver": {
                            "continuations": 1,
                            "final_text": "对照了 ep:g2ahi 与 ep:g2alo 的会话差异。",
                        },
                        "episodes": [],
                    },
                ],
            }
            ask_done = evolver_follow_up(
                deadline=clock.now() + 1200.0,
                minutes=20.0,
                widest=["episodes/ep-g2ahi/transcript.md", "episodes/ep-g2alo/transcript.md"],
                view=view_reviewed_text,
                incumbent_digest="dig_g2a",
                evidence_dir=ev_dir,
            )
            self.assertIsNone(ask_done(1, "done"))

    def test_skips_prose_follow_up_under_force_template_only_without_fresh_post_incumbent_pair(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ev_dir = Path(tmp) / "evidence"
            for ep_slug in ("ep-seed1", "ep-seed2", "ep-g4a1", "ep-g4a2", "ep-g8a1", "ep-g8a2"):
                p = ev_dir / "episodes" / ep_slug / "transcript.md"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("# transcript\n", encoding="utf-8")

            # Run #3 Gen 9: incumbent=g8a after 3 adoptions; only Gen 0 seed & superseded g4a pairs exist
            view_stale = {
                "seed": {"digest": "dig_seed", "name": "seed"},
                "incumbent": "dig_g8a",
                "adoptions": [
                    {"generation": 4, "name": "a", "digest": "dig_g4a"},
                    {"generation": 8, "name": "a", "digest": "dig_g8a"},
                ],
                "rounds": [
                    {
                        "generation": 0,
                        "incumbent": "dig_seed",
                        "episodes": [
                            {
                                "episode": "ep:seed1",
                                "harness": "dig_seed",
                                "task": "t1",
                                "status": "finished",
                                "score": 0.25,
                            },
                            {
                                "episode": "ep:seed2",
                                "harness": "dig_seed",
                                "task": "t1",
                                "status": "finished",
                                "score": 0.05,
                            },
                        ],
                    },
                    {
                        "generation": 4,
                        "incumbent": "dig_seed",
                        "incumbent_after": "dig_g4a",
                        "episodes": [
                            {
                                "episode": "ep:g4a1",
                                "harness": "dig_g4a",
                                "task": "t1",
                                "status": "finished",
                                "score": 0.30,
                            },
                            {
                                "episode": "ep:g4a2",
                                "harness": "dig_g4a",
                                "task": "t1",
                                "status": "finished",
                                "score": 0.22,
                            },
                        ],
                    },
                    {
                        "generation": 8,
                        "incumbent": "dig_g4a",
                        "incumbent_after": "dig_g8a",
                        "episodes": [
                            {
                                "episode": "ep:g8a1",
                                "harness": "dig_g8a",
                                "task": "t1",
                                "status": "finished",
                                "score": 0.33,
                                "fast_track": True,
                            },
                            {
                                "episode": "ep:g8a2",
                                "harness": "dig_g8a",
                                "task": "t1",
                                "status": "finished",
                                "score": 0.33,
                                "fast_track": True,
                            },
                        ],
                    },
                ],
            }
            ask_skip = evolver_follow_up(
                deadline=clock.now() + 1200.0,
                minutes=20.0,
                widest=["episodes/ep-seed1/transcript.md", "episodes/ep-seed2/transcript.md"],
                force_template_only=True,
                view=view_stale,
                incumbent_digest="dig_g8a",
                evidence_dir=ev_dir,
            )
            self.assertIsNone(ask_skip(1, "fast-track summary"))

            # When a fresh non-fast-track contrast pair on current incumbent g8a DOES exist, allow it
            view_fresh = {
                **view_stale,
                "rounds": [
                    *view_stale["rounds"][:2],
                    {
                        "generation": 8,
                        "incumbent": "dig_g4a",
                        "incumbent_after": "dig_g8a",
                        "episodes": [
                            {
                                "episode": "ep:g8a1",
                                "harness": "dig_g8a",
                                "task": "t1",
                                "status": "finished",
                                "score": 0.36,
                            },
                            {
                                "episode": "ep:g8a2",
                                "harness": "dig_g8a",
                                "task": "t1",
                                "status": "finished",
                                "score": 0.28,
                            },
                        ],
                    },
                ],
            }
            ask_ok = evolver_follow_up(
                deadline=clock.now() + 1200.0,
                minutes=20.0,
                widest=["episodes/ep-seed1/transcript.md", "episodes/ep-seed2/transcript.md"],
                force_template_only=True,
                view=view_fresh,
                incumbent_digest="dig_g8a",
                evidence_dir=ev_dir,
            )
            prompt_ok = ask_ok(1, "fast-track summary")
            self.assertIsNotNone(prompt_ok)
            self.assertIn("ep-g8a1", prompt_ok or "")
            self.assertIn("ep-g8a2", prompt_ok or "")

    def test_preserves_seed_contrast_when_incumbent_is_still_seed_non_fast_track(self) -> None:
        view_gen1 = {
            "seed": {"digest": "dig_seed", "name": "seed"},
            "incumbent": "dig_seed",
            "rounds": [
                {
                    "generation": 0,
                    "incumbent": "dig_seed",
                    "episodes": [
                        {"episode": "ep:s1", "harness": "dig_seed", "task": "t1", "status": "finished", "score": 0.25},
                        {"episode": "ep:s2", "harness": "dig_seed", "task": "t1", "status": "finished", "score": 0.05},
                    ],
                }
            ],
        }
        ask_fn = evolver_follow_up(
            deadline=clock.now() + 1200.0,
            minutes=20.0,
            widest=["episodes/ep-s1/transcript.md", "episodes/ep-s2/transcript.md"],
            force_template_only=False,
            view=view_gen1,
            incumbent_digest="dig_seed",
        )
        msg = ask_fn(1, "gen1 summary")
        self.assertIsNotNone(msg)
        self.assertIn("ep-s1", msg or "")


class TestV25Task5ReconcileStaleBase(unittest.TestCase):
    """Task 5 [P2]: Reconcile stale host-pre-seeded self.bases[name] in check_candidate (Run #3 Gen 8 g8b)."""

    def test_run3_gen8_g8b_overwriting_preseeded_g7b_with_incumbent_g7a_reconciles_base(self) -> None:
        bench = synthetic_bench(task=synthetic_task(id="v25.base@1", dataset="ds_b"), frame=synthetic_frame(days=20))
        g7a_lines = "\n".join(f"G7A_FEATURE_{i} = {i} * 0.01" for i in range(71))
        g7b_lines = "\n".join(f"G7B_TREE_NODE_{i} = {i} * 0.02" for i in range(112))
        g6a_lines = "\n".join(f"G6A_SPECTRAL_{i} = {i} * 0.03" for i in range(80))

        g7a_code = f"# g7a incumbent\n{g7a_lines}\nclass Predictor:\n    def fit(self, h): return 1\n"
        g7b_code = f"# g7b pre-seeded\n{g7b_lines}\nclass Predictor:\n    def fit(self, h): return 2\n"
        g6a_code = f"# g6a archived\n{g6a_lines}\nclass Predictor:\n    def fit(self, h): return 3\n"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_g7a = _make_harness(root / "g7a", name="tag-g7a", predictor_code=g7a_code, summary="inc g7a")
            h_g7b = _make_harness(root / "g7b", name="tag-g7b", predictor_code=g7b_code, summary="arch g7b")
            h_g6a = _make_harness(root / "g6a", name="tag-g6a", predictor_code=g6a_code, summary="arch g6a")
            archived = {"g7b": h_g7b, "g6a": h_g6a}

            ref_rep = {
                bench.task.id: {
                    "status": "ok",
                    "score": 0.28,
                    "coverage": 1.0,
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                    "stderr": "",
                    "cells": [{"cell": "y@1", "skill": 0.28}],
                    "forecast_digest": "inc_g7a",
                }
            }
            cand_rep = {
                bench.task.id: {
                    **ref_rep[bench.task.id],
                    "score": 0.29,
                    "forecast_digest": "cand_g8b",
                }
            }

            # (1) Reproduce Run #3 Gen 8 g8b: pre-seeded to g7b, overwritten with g7a + edit, base: incumbent
            tools = _make_tools(root / "evo1", benches=[bench], incumbent=h_g7a, archived=archived)
            copy_tree(h_g7b.root, tools.work / "candidates" / "b")
            tools.bases["b"] = "g7b"
            tools._base_scopes["b"] = "template"
            # Overwrite template via bash with g7a (69/71 lines retained, 0/112 lines of g7b) + new edit
            g8b_code = "\n".join(
                [
                    "# g8b rebuilt from g7a incumbent",
                    *(f"G7A_FEATURE_{i} = {i} * 0.01" for i in range(69)),
                    "G8B_NEW_TERM = 0.123",
                    "class Predictor:",
                    "    def fit(self, h): return 42",
                ]
            )
            (tools.work / "candidates" / "b" / "template" / "predictor.py").write_text(g8b_code, encoding="utf-8")
            (tools.work / "proposals" / "b.md").write_text(
                "---\nbase: incumbent\nmechanism_tags: [residual_dynamics]\n"
                "falsification: 回退则放弃\n---\n"
                "# 候选 b\n\n从在任版本 g7a 重新出发并叠加 G8B_NEW_TERM 残差项，预期提升全任务本地与隐藏期表现。\n",
                encoding="utf-8",
            )
            with (
                patch.object(tools, "incumbent_smoke", return_value=ref_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep),
            ):
                res = tools.check_candidate("b")
            self.assertTrue(res["ok"], res.get("problems"))
            self.assertIsNone(res["base"])
            self.assertNotIn("b", tools.bases)

            # (2) Overwrite pre-seeded g7b with archived g6a + edit, declaring base: g6a -> reconciles to g6a
            tools2 = _make_tools(root / "evo2", benches=[bench], incumbent=h_g7a, archived=archived)
            copy_tree(h_g7b.root, tools2.work / "candidates" / "b")
            tools2.bases["b"] = "g7b"
            tools2._base_scopes["b"] = "template"
            rebuilt_g6a = (
                f"# rebuilt from g6a\n{g6a_lines}\nEXTRA_G6A = 9\n"
                "class Predictor:\n    def fit(self, h): return 9\n"
            )
            (tools2.work / "candidates" / "b" / "template" / "predictor.py").write_text(rebuilt_g6a, encoding="utf-8")
            (tools2.work / "proposals" / "b.md").write_text(
                "---\nbase: g6a\nmechanism_tags: [spectral_features]\n"
                "falsification: 若无提升则放弃\n---\n"
                "# 候选 b\n\n改以存档 g6a 为起点并新增 EXTRA_G6A 频谱特征分支以改善中长时距表现。\n",
                encoding="utf-8",
            )
            with (
                patch.object(tools2, "incumbent_smoke", return_value=ref_rep),
                patch.object(tools2, "_judge_template", return_value=cand_rep),
            ):
                res2 = tools2.check_candidate("b")
            self.assertTrue(res2["ok"], res2.get("problems"))
            self.assertEqual(res2["base"], {"label": "g6a", "digest": h_g6a.digest})
            self.assertEqual(tools2.bases.get("b"), "g6a")

            # (3) Guard: candidate STILL keeps g7b's lines (0/71 of g7a) while proposal mistakenly says base: incumbent
            tools3 = _make_tools(root / "evo3", benches=[bench], incumbent=h_g7a, archived=archived)
            copy_tree(h_g7b.root, tools3.work / "candidates" / "b")
            tools3.bases["b"] = "g7b"
            tools3._base_scopes["b"] = "template"
            still_g7b = f"{g7b_code}\nEXTRA_ON_G7B = 7\n"
            (tools3.work / "candidates" / "b" / "template" / "predictor.py").write_text(still_g7b, encoding="utf-8")
            (tools3.work / "proposals" / "b.md").write_text(
                "---\nbase: incumbent\nmechanism_tags: [tree_depth]\n"
                "falsification: 若退化则放弃\n---\n"
                "# 候选 b\n\n保留了 g7b 全部树结构并新增 EXTRA_ON_G7B，提案头误写为 incumbent。\n",
                encoding="utf-8",
            )
            with (
                patch.object(tools3, "incumbent_smoke", return_value=ref_rep),
                patch.object(tools3, "_judge_template", return_value=cand_rep),
            ):
                res3 = tools3.check_candidate("b")
            self.assertTrue(res3["ok"], res3.get("problems"))
            self.assertEqual(res3["base"], {"label": "g7b", "digest": h_g7b.digest})
            self.assertEqual(tools3.bases.get("b"), "g7b")


class TestV25Task6BlendProbeHardeningAndDeviceUsed(unittest.TestCase):
    """Task 6 [P2]: Calibrated probe_bar, stale blend key cleanup, bounded step-down budget, device_used."""

    def test_calibrated_probe_bar_matches_suite_ratchet_and_passthrough_vs_stepdown(self) -> None:
        gates_70 = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        self.assertAlmostEqual(CALIBRATED_PROBE_RATCHET_CAP, 0.90, places=4)
        # Verify exact parity with evaluation.suite.evaluate_probe_gate across regimes
        for inc_r, expected in ((0.94, 0.90), (0.85, 0.83), (0.71, 0.70), (0.60, 0.58)):
            self.assertAlmostEqual(_calibrated_blend_probe_bar(inc_r, suite_gates=gates_70), expected, places=4)
            verdict = evaluate_probe_gate(
                {"t1": {"probe_status": "failed", "probe_pass_rate": expected}},
                gates_70,
                incumbent_pass_rate=inc_r,
            )
            self.assertAlmostEqual(verdict.required_pass_rate or 0.0, expected, places=4)
        self.assertAlmostEqual(CALIBRATED_PROBE_FLOOR, 0.50, places=4)
        self.assertAlmostEqual(
            _calibrated_blend_probe_bar(None, suite_gates=gates_70),
            DEFAULT_STANDALONE_PROBE_FLOOR,
            places=4,
        )

        bench = _make_action_bench(task_id="v25.pb@1", dataset="ds_pb", with_probes=True, seed_val=61)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="g5b", predictor_code="# inc g5b\nclass Predictor: pass\n")
            tools = _make_tools(
                root / "evo",
                benches=[bench],
                suite_gates=gates_70,
                incumbent_episode_probe_rate=0.94,
                incumbent=inc,
            )
            art_tpl = root / "art_tpl"
            copy_tree(seed().root / "template", art_tpl)
            (art_tpl / "predictor.py").write_text("# art\nclass Predictor: pass\n", encoding="utf-8")

            inc_dig = tools._incumbent_template_digest()
            cand_dig = evolver.template_digest(art_tpl)
            inc_pre_ev = _eval_from_scale(bench, PRE_LOCAL_STAGE, 0.5, solver="inc")
            cand_pre_ev = _eval_from_scale(bench, PRE_LOCAL_STAGE, 1.9, solver="cand")
            inc_uq_ev = _eval_from_scale(bench, LOCAL_STAGE, 0.5, solver="inc")
            cand_uq_ev = _eval_from_scale(bench, LOCAL_STAGE, 1.9, solver="cand")
            _seed_cached_evals(tools, PRE_LOCAL_STAGE, inc_dig, [bench], {bench.task.id: inc_pre_ev})
            _seed_cached_evals(tools, PRE_LOCAL_STAGE, cand_dig, [bench], {bench.task.id: cand_pre_ev})
            _seed_cached_evals(tools, LOCAL_STAGE, inc_dig, [bench], {bench.task.id: inc_uq_ev})
            _seed_cached_evals(tools, LOCAL_STAGE, cand_dig, [bench], {bench.task.id: cand_uq_ev})

            inc_rep = {
                bench.task.id: {
                    "status": "ok",
                    "score": float(inc_uq_ev.score()),
                    "coverage": 1.0,
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                    "stderr": "",
                    "cells": inc_uq_ev.cells(),
                    "probes": {"probe_status": "failed", "probe_pass_rate": 0.94, "sample_size": 32},
                }
            }
            inc_pre_rep = {
                bench.task.id: {
                    "status": "ok",
                    "score": float(inc_pre_ev.score()),
                    "coverage": 1.0,
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                    "stderr": "",
                    "cells": inc_pre_ev.cells(),
                }
            }
            cand_uq_rep = {
                bench.task.id: {
                    "status": "ok",
                    "score": float(cand_uq_ev.score()),
                    "coverage": 1.0,
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                    "stderr": "",
                    "cells": cand_uq_ev.cells(),
                    "probes": {"probe_status": "failed", "probe_pass_rate": 0.72},
                }
            }
            cand_pre_rep = {
                bench.task.id: {
                    "status": "ok",
                    "score": float(cand_pre_ev.score()),
                    "coverage": 1.0,
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                    "stderr": "",
                    "cells": cand_pre_ev.cells(),
                }
            }

            # (a) >= 0.90 pass-through: w=0.35 gets 0.9174 >= calibrated bar 0.90 -> ZERO step-down calls!
            probed_pass: list[float] = []

            def _probe_pass(_bench, tpl_dir: Path, *_a, **_kw):
                w_line = next(
                    ln for ln in (tpl_dir / "predictor.py").read_text(encoding="utf-8").splitlines()
                    if ln.startswith("BLEND_W = ")
                )
                probed_pass.append(round(float(w_line.split("=", 1)[1].strip()), 2))
                return {"probe_passed": False, "probe_pass_rate": 0.9174, "probe_status": "failed"}

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "incumbent_pre_smoke", return_value=inc_pre_rep),
                patch.object(tools, "_judge_template", return_value=cand_uq_rep),
                patch.object(tools, "_judge_template_pre", return_value=cand_pre_rep),
                patch.object(evolver, "run_program_counterfactual_probes", side_effect=_probe_pass),
            ):
                res_pass = tools._evaluate_probe_template(
                    art_tpl, label="artifact:pass90", scope="full", run_probes=True, evaluate_blend_gates=True
                )
            self.assertEqual(probed_pass, [0.35])
            self.assertAlmostEqual(res_pass["blend_probe_bar"], 0.90, places=4)
            self.assertAlmostEqual(res_pass["blend_w"], 0.35, places=4)
            self.assertTrue(res_pass["blend_probe_safe"])
            self.assertNotIn("unconstrained_blend_w", res_pass)

            # (b) < 0.90 step-down on V31 BLEND_WEIGHT_GRID (0.10, 0.20, 0.35, 0.50, 0.65, 0.80):
            # w=0.35 (0.86) -> w=0.20 (0.88) -> w=0.10 (0.94 >= 0.90)
            probed_step: list[float] = []

            def _probe_step(_bench, tpl_dir: Path, *_a, **_kw):
                w_line = next(
                    ln for ln in (tpl_dir / "predictor.py").read_text(encoding="utf-8").splitlines()
                    if ln.startswith("BLEND_W = ")
                )
                w_v = round(float(w_line.split("=", 1)[1].strip()), 2)
                probed_step.append(w_v)
                rates = {0.35: 0.86, 0.20: 0.88, 0.15: 0.91, 0.10: 0.94, 0.05: 0.96}
                return {"probe_passed": False, "probe_pass_rate": rates[w_v], "probe_status": "failed"}

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "incumbent_pre_smoke", return_value=inc_pre_rep),
                patch.object(tools, "_judge_template", return_value=cand_uq_rep),
                patch.object(tools, "_judge_template_pre", return_value=cand_pre_rep),
                patch.object(evolver, "run_program_counterfactual_probes", side_effect=_probe_step),
            ):
                res_step = tools._evaluate_probe_template(
                    art_tpl, label="artifact:step90", scope="full", run_probes=True, evaluate_blend_gates=True
                )
            self.assertEqual(probed_step, [0.35, 0.20, 0.10])
            self.assertAlmostEqual(res_step["blend_w"], 0.10, places=4)
            self.assertTrue(res_step["blend_probe_safe"])

    def test_empty_step_blend_clears_stale_unconstrained_and_frontier_keys(self) -> None:
        bench = _make_action_bench(task_id="v25.stale@1", dataset="ds_st", with_probes=True, seed_val=67)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="seed_naive", predictor_code="# inc\nclass Predictor: pass\n")
            fr = _make_harness(root / "fr", name="b1a", predictor_code="# frontier\nclass Predictor: pass\n")
            tools = _make_tools(
                root / "evo",
                benches=[bench],
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70),
                incumbent=inc,
                archived={"b1a": fr},
            )
            art_tpl = root / "art_tpl"
            copy_tree(seed().root / "template", art_tpl)
            (art_tpl / "predictor.py").write_text("# art stale\nclass Predictor: pass\n", encoding="utf-8")

            fr_dig = evolver.template_digest(fr.root / "template")
            cand_dig = evolver.template_digest(art_tpl)
            fr_uq_ev = _eval_from_scale(bench, LOCAL_STAGE, 0.5, solver="fr")
            cand_uq_ev = _eval_from_scale(bench, LOCAL_STAGE, 1.9, solver="cand")
            _seed_cached_evals(tools, LOCAL_STAGE, fr_dig, [bench], {bench.task.id: fr_uq_ev})
            _seed_cached_evals(tools, LOCAL_STAGE, cand_dig, [bench], {bench.task.id: cand_uq_ev})

            # Incumbent is naive (score=0.0) so frontier_ref is used
            inc_rep = {
                bench.task.id: {
                    "status": "ok", "score": 0.0, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.1,
                    "errors": [], "stderr": "", "cells": [],
                }
            }
            cand_rep = {
                bench.task.id: {
                    "status": "ok", "score": float(cand_uq_ev.score()), "coverage": 1.0,
                    "fit_seconds": 0.1, "seconds": 0.1, "errors": [], "stderr": "", "cells": cand_uq_ev.cells(),
                }
            }

            def _fake_causal_blend(_dig, *, fixed_weight=None, **_kw):
                if fixed_weight is None:
                    return {
                        "blend_w": 0.35,
                        "blend_pre_gain": 0.0412,
                        "blend_uq_gain": 0.0315,
                        "blend_uq_score": 0.3115,
                        "blend_wf_gain": 0.0315,
                        "blend_group_gains": {"g1": 0.04, "g2": 0.023},
                        "blend_group_split": False,
                    }
                # Simulate empty step_blend fallback!
                return {}

            def _probe_rates(_bench, tpl_dir: Path, *_a, **_kw):
                w_line = next(
                    ln for ln in (tpl_dir / "predictor.py").read_text(encoding="utf-8").splitlines()
                    if ln.startswith("BLEND_W = ")
                )
                w_v = round(float(w_line.split("=", 1)[1].strip()), 2)
                pr = 0.78 if w_v <= 0.10 else 0.55
                return {"probe_passed": False, "probe_pass_rate": pr, "probe_status": "failed"}

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "incumbent_pre_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep),
                patch.object(tools, "_judge_template_pre", return_value=cand_rep),
                patch.object(tools, "_resolve_frontier_blend_reference", return_value=("b1a", fr, fr_dig, 0.28)),
                patch.object(tools, "_compute_causal_blend", side_effect=_fake_causal_blend),
                patch.object(evolver, "run_program_counterfactual_probes", side_effect=_probe_rates),
            ):
                res = tools._evaluate_probe_template(
                    art_tpl, label="artifact:empty_step", scope="full", run_probes=True, evaluate_blend_gates=True
                )

            self.assertAlmostEqual(res["blend_w"], 0.10, places=4)
            self.assertAlmostEqual(res["frontier_blend_w"], 0.10, places=4)
            self.assertTrue(res["blend_probe_safe"])
            # Unconstrained 0.35 metadata preserved transparently
            self.assertAlmostEqual(res["unconstrained_blend_w"], 0.35, places=4)
            self.assertAlmostEqual(res["unconstrained_blend_pre_gain"], 0.0412, places=4)
            self.assertAlmostEqual(res["unconstrained_blend_uq_gain"], 0.0315, places=4)
            # Stale w=0.35 metrics MUST be cleared instead of lingering next to blend_w=0.10!
            for stale_k in (
                "blend_pre_gain",
                "blend_uq_gain",
                "blend_uq_score",
                "blend_wf_gain",
                "blend_group_gains",
                "blend_group_split",
                "frontier_blend_pre_gain",
                "frontier_blend_uq_gain",
                "frontier_blend_uq_score",
                "frontier_blend_wf_gain",
            ):
                self.assertNotIn(stale_k, res, f"stale key {stale_k} leaked next to blend_w=0.10")

    def test_stepdown_respects_budget_event_and_train_standalone_model_passes_bounded_budget(self) -> None:
        bench = _make_action_bench(task_id="v25.bdg@1", dataset="ds_bdg", with_probes=True, seed_val=71)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="g5b", predictor_code="# inc\nclass Predictor: pass\n")
            # (a) Verify train_standalone_model passes bounded budget/cancel/cap kwargs
            art_store = ArtifactStore(root / "artifacts")
            saved = art_store.save(
                name="bounded_art",
                kind="sequence_forecaster",
                trainer="patchtst_revin",
                weights={"bias": np.zeros((1,), dtype=np.float32)},
                train_tasks=[bench.task.id],
                max_stage="calibration_fit_prefix",
                config={"seed": 0},
                feature_schema={"input_mode": "sequence"},
                metrics={"device_used": "cuda"},
                device_used="cuda",
            )
            saved_dig = saved["digest"]

            class _FakeBroker:
                def train_standalone(self, **_kw):
                    return {"artifact_digest": saved_dig, "manifest": saved, "device_used": "cuda"}

            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                ),
                allowed_models=("patchtst_revin",),
                run_id="evo:v25bdg",
                generation=2,
                artifacts=art_store,
                broker=_FakeBroker(),
            )
            tools = _make_tools(
                root / "evo",
                benches=[bench],
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70),
                model_context=ctx,
                incumbent=inc,
            )
            seen_eval_kwargs: list[dict] = []

            def _spy_eval(_tpl_dir, **kwargs):
                seen_eval_kwargs.append(dict(kwargs))
                return {"status": "ok", "mean": 0.25}

            with patch.object(tools, "_evaluate_probe_template", side_effect=_spy_eval):
                out = tools.train_standalone_model("bounded_art", "sequence_forecaster", "patchtst_revin")
            self.assertTrue(out["ok"])
            self.assertEqual(len(seen_eval_kwargs), 1)
            kw = seen_eval_kwargs[0]
            self.assertIsInstance(kw.get("budget_event"), threading.Event)
            self.assertIsNotNone(kw.get("cancel_override"))
            self.assertGreater(float(kw.get("budget_seconds") or 0.0), 0.0)
            self.assertGreater(float(kw.get("task_total_cap") or 0.0), 0.0)

            # (b) Verify step-down stops immediately once budget_event fires mid-search
            art_tpl = root / "art_tpl"
            copy_tree(seed().root / "template", art_tpl)
            (art_tpl / "predictor.py").write_text("# art bdg\nclass Predictor: pass\n", encoding="utf-8")
            inc_dig = tools._incumbent_template_digest()
            cand_dig = evolver.template_digest(art_tpl)
            inc_pre_ev = _eval_from_scale(bench, PRE_LOCAL_STAGE, 0.5, solver="inc")
            cand_pre_ev = _eval_from_scale(bench, PRE_LOCAL_STAGE, 1.9, solver="cand")
            inc_uq_ev = _eval_from_scale(bench, LOCAL_STAGE, 0.5, solver="inc")
            cand_uq_ev = _eval_from_scale(bench, LOCAL_STAGE, 1.9, solver="cand")
            _seed_cached_evals(tools, PRE_LOCAL_STAGE, inc_dig, [bench], {bench.task.id: inc_pre_ev})
            _seed_cached_evals(tools, PRE_LOCAL_STAGE, cand_dig, [bench], {bench.task.id: cand_pre_ev})
            _seed_cached_evals(tools, LOCAL_STAGE, inc_dig, [bench], {bench.task.id: inc_uq_ev})
            _seed_cached_evals(tools, LOCAL_STAGE, cand_dig, [bench], {bench.task.id: cand_uq_ev})

            rep_ok = {
                bench.task.id: {
                    "status": "ok", "score": float(inc_uq_ev.score()), "coverage": 1.0,
                    "fit_seconds": 0.1, "seconds": 0.1, "errors": [], "stderr": "", "cells": inc_uq_ev.cells(),
                }
            }
            ev_budget = threading.Event()
            probed_w: list[float] = []

            def _probe_trip_budget(_bench, tpl_dir: Path, *_a, **_kw):
                w_line = next(
                    ln for ln in (tpl_dir / "predictor.py").read_text(encoding="utf-8").splitlines()
                    if ln.startswith("BLEND_W = ")
                )
                w_v = round(float(w_line.split("=", 1)[1].strip()), 2)
                probed_w.append(w_v)
                if len(probed_w) >= 2:
                    ev_budget.set()
                return {"probe_passed": False, "probe_pass_rate": 0.50, "probe_status": "failed"}

            with (
                patch.object(tools, "incumbent_smoke", return_value=rep_ok),
                patch.object(tools, "incumbent_pre_smoke", return_value=rep_ok),
                patch.object(tools, "_judge_template", return_value=rep_ok),
                patch.object(tools, "_judge_template_pre", return_value=rep_ok),
                patch.object(evolver, "run_program_counterfactual_probes", side_effect=_probe_trip_budget),
            ):
                res_cap = tools._evaluate_probe_template(
                    art_tpl,
                    label="artifact:cap",
                    scope="full",
                    budget_event=ev_budget,
                    budget_seconds=30.0,
                    run_probes=True,
                    evaluate_blend_gates=True,
                )
            # Stopped right after 2nd probe (0.35 + 0.20), never probed 0.15/0.10/0.05
            self.assertEqual(probed_w, [0.35, 0.20])
            self.assertTrue(res_cap.get("budget_capped"))

    def test_judge_template_stage_propagates_model_tool_device_used_and_fallback(self) -> None:
        bench = synthetic_bench(task=synthetic_task(id="v25.dev@1", dataset="ds_dev"), frame=synthetic_frame(days=20))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tpl_dir = root / "tpl"
            copy_tree(seed().root / "template", tpl_dir)

            # (a) Report includes model_tool_device_used & model_tool_devices_used -> propagated to telemetry
            tools_cuda = _make_tools(root / "evo_cuda", benches=[bench])
            fake_rep_cuda = {
                "status": "ok",
                "score": 0.30,
                "coverage": 1.0,
                "fit_seconds": 0.2,
                "seconds": 3.0,
                "errors": [],
                "stderr": "",
                "cells": [],
                "model_tool_seconds": 2.4,
                "model_tool_device_used": "cuda",
                "model_tool_devices_used": ["cpu", "cuda"],
            }
            with patch.object(evolver, "judge_program", return_value=(fake_rep_cuda, None)):
                tools_cuda._judge_template(tpl_dir, root / "chk_cuda")
            tel = tools_cuda.model_telemetry_summary()
            self.assertAlmostEqual(tel["model_tool_seconds"], 2.4, places=3)
            self.assertEqual(tel["device_used"], "cuda")
            self.assertEqual(tel["devices_used"], ["cpu", "cuda"])

            # (b) Cached GPU call with model_tool_seconds=0.0 still records device_used="cuda"
            tools_cached = _make_tools(root / "evo_cached", benches=[bench])
            fake_rep_cached = {
                **fake_rep_cuda,
                "model_tool_seconds": 0.0,
                "model_tool_device_used": "cuda",
                "model_tool_devices_used": ["cuda"],
            }
            with patch.object(evolver, "judge_program", return_value=(fake_rep_cached, None)):
                tools_cached._judge_template(tpl_dir, root / "chk_cached")
            tel_cached = tools_cached.model_telemetry_summary()
            self.assertEqual(tel_cached["device_used"], "cuda")
            self.assertEqual(tel_cached["devices_used"], ["cuda"])

            # (c) Legacy report without model_tool_device* falls back cleanly
            tools_legacy = _make_tools(root / "evo_legacy", benches=[bench])
            fake_rep_legacy = {
                "status": "ok",
                "score": 0.25,
                "coverage": 1.0,
                "fit_seconds": 0.1,
                "seconds": 1.5,
                "errors": [],
                "stderr": "",
                "cells": [],
                "model_tool_seconds": 1.1,
            }
            with patch.object(evolver, "judge_program", return_value=(fake_rep_legacy, None)):
                tools_legacy._judge_template(tpl_dir, root / "chk_legacy")
            tel_leg = tools_legacy.model_telemetry_summary()
            self.assertAlmostEqual(tel_leg["model_tool_seconds"], 1.1, places=3)
            self.assertEqual(tel_leg["device_used"], "")
            self.assertEqual(tel_leg["devices_used"], [])

            # (d) Bare-string / frozenset model_tool_devices_used without scalar device_used still records device
            tools_str = _make_tools(root / "evo_str", benches=[bench])
            fake_rep_str = {
                **fake_rep_legacy,
                "model_tool_seconds": 0.0,
                "model_tool_devices_used": "cuda",
            }
            with patch.object(evolver, "judge_program", return_value=(fake_rep_str, None)):
                tools_str._judge_template(tpl_dir, root / "chk_str")
            tel_str = tools_str.model_telemetry_summary()
            self.assertEqual(tel_str["device_used"], "cuda")
            self.assertEqual(tel_str["devices_used"], ["cuda"])


if __name__ == "__main__":
    unittest.main()
