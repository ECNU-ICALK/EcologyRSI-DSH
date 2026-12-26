"""V35 WS-4 regression tests covering diff_policy, evolver parity, Mode B bridges, archive hygiene, and stock ecotk.

Covers audit findings:
  - H9: Cold-start pivot gate (canonical EVAL_SCALE_TEMPLATE, same_run+eval_scale dead_ends, collect() cache reset)
  - H10: diff_policy SSoT (global prose diff, trivial_doc_edit mutual exclusion, normal-round 1-comment bypass closed)
  - H11: screen_templates <-> _inspect parity, _restore_missing_stock_ecotk isolation/version-skew,
         _transplant_template, and zero calibration_uq peeking in _evaluate_probe_template
  - H12: beam.py cross-scale delta & mixed-round scale purity; ecotk/backtest.py synthetic_smoke custom spec,
         forecast_step-only, and zero eval-future leakage into fit()
  - M1: 0.0 vs -1e9 falsy ranking fixes across drafts, salvage, .best_screened, and blend reference
  - M2: _ensure_full_suite_probes_verified state/retry separation, short-task sample_size/cache, collect() fail-closed
  - M3: playbook.py cooldown counting & trunk-adopted protection
  - M4: pareto.py unified disqualification & canonical eval_scale; experience.py full-history mode_b_scopes;
        evidence.py delegation to ancestry.provenance_runs with single-pass ledger cache
  - M5: Mode B bridge fixes (0-pkg unlock, exact package aliases, v31+ contract versions, skipped_empty blend ref,
        compiled_policy_proof['enforced'] priority, install_model_package unlocked_model_ids filtering)
  - M6: historical stock ecotk SHA-256 exemption, apply_sign_preserving_blend continuity at base_resp==0.0,
        safe_past_series / safe_past_value segment length check and -1 barrier parity
  - M12: dead overlap-exemption stack removed from similar() and collect()
  - L1: domains/greenhouse/knowledge_control.md decoupled from stock ecotk symbol names
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from ecogym.episodes.agent import AgentSpec
from ecogym.episodes.judge import Limits
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext
from ecogym.episodes.sandbox import discover_runtime
from ecogym.episodes.workspace import LOCAL_STAGE
from ecogym.evolution import beam, diff_policy, evidence, evolver, experience, pareto, playbook
from ecogym.evolution.evolver import (
    EvolverTools,
    _classify_acquired_resource_bridges,
    _classify_artifact_contract,
    _is_action_policy_enforced,
    _is_stock_builtin_ecotk_file,
    _restore_missing_stock_ecotk,
    _transplant_template,
    _unused_acquired_packages_for_sandbox_py,
    copy_tree,
    dead_ends,
)
from ecogym.evolution.fold import EVAL_SCALE_EPISODE, EVAL_SCALE_TEMPLATE, fold
from ecogym.harness import Harness, fork, normalize, write_meta
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.task.spec import Target
from ecogym.task.suite import SuiteGates

REPO_ROOT = Path(__file__).resolve().parents[1]
ECOTK_DIR = REPO_ROOT / "src" / "ecogym" / "harness" / "seed" / "template" / "ecotk"
GREENHOUSE_KNOWLEDGE_CONTROL = REPO_ROOT / "src" / "ecogym" / "domains" / "greenhouse" / "knowledge_control.md"


@contextlib.contextmanager
def _import_stock_ecotk():
    parent = str(ECOTK_DIR.parent)
    sys.path.insert(0, parent)
    for mod_name in list(sys.modules):
        if mod_name == "ecotk" or mod_name.startswith("ecotk."):
            sys.modules.pop(mod_name, None)
    try:
        yield importlib.import_module("ecotk")
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(parent)
        for mod_name in list(sys.modules):
            if mod_name == "ecotk" or mod_name.startswith("ecotk."):
                sys.modules.pop(mod_name, None)


def _make_harness(
    path: Path,
    *,
    name: str = "seed",
    predictor: str = "class Predictor:\n    def __init__(self, spec): self.spec = spec\n"
    "    def fit(self, history, future=None): return None\n"
    "    def forecast(self, history, future=None):\n"
    "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
    instructions: str = "Use walk_forward/1 multi-window validation.\n",
    lessons: str = "# Lessons\n- Baseline recorded.\n",
    include_ecotk: bool = True,
) -> Harness:
    path.mkdir(parents=True, exist_ok=True)
    (path / "instructions.md").write_text(instructions, encoding="utf-8")
    (path / "memory").mkdir(exist_ok=True)
    (path / "memory" / "lessons.md").write_text(lessons, encoding="utf-8")
    (path / "template").mkdir(exist_ok=True)
    (path / "template" / "predictor.py").write_text(predictor, encoding="utf-8")
    if include_ecotk:
        (path / "template" / "ecotk").mkdir(exist_ok=True)
        (path / "template" / "ecotk" / "__init__.py").write_text(
            '"""ecotk."""\n__all__ = []\n', encoding="utf-8"
        )
        (path / "template" / "ecotk" / "backtest.py").write_text(
            "def run(*a, local_fit_end=None, **kw): return {'score': 0.0}\n", encoding="utf-8"
        )
    write_meta(
        path,
        name=name,
        summary=f"summary {name}",
        parent="0" * 64,
        author="test",
        agent=AgentSpec(model="deepseek-chat"),
    )
    return normalize(path, name=name, parent="0" * 64, author="test")


def _make_bench(
    task_id: str = "s.t1@1",
    *,
    dataset: str = "d1",
    with_probes: bool = False,
    with_diagnostics: bool = False,
    stage_origins: int = 40,
) -> Any:
    probes = (
        [
            SimpleNamespace(
                name="act0_to_y0",
                kind="counterfactual_monotonicity",
                target="y0",
                column="act0",
                delta=2.0,
                expected_sign=1,
                horizons=(1, 6),
                min_compliance=0.8,
            )
        ]
        if with_probes
        else []
    )
    diagnostics = ["bounds_check"] if with_diagnostics else []
    task = SimpleNamespace(
        id=task_id,
        dataset=dataset,
        step="1h",
        season_steps=24,
        target_names=["y0"],
        targets=[Target("y0", 1.0)],
        horizons=[1, 6],
        max_horizon=6,
        history_steps=24,
        block_steps=24,
        protocol=SimpleNamespace(embargo=0, min_history_finite=None),
        episodes=["ep0"],
        known_future_roles=("action",),
        probes=probes,
        diagnostics=diagnostics,
    )
    return SimpleNamespace(
        task=task,
        digest=f"bench_{task_id}",
        frame=SimpleNamespace(
            step="1h",
            season_steps=24,
            time=np.arange(0, dtype=np.int64),
            columns=(),
            episode_rows=lambda _ep: np.arange(0, dtype=np.int64),
        ),
        partitions=SimpleNamespace(
            intervals={
                "calibration_fit": {"ep0": (0, 20)},
                "calibration_uq": {"ep0": (20, 20 + stage_origins)},
                "model_selection": {"ep0": (100, 220)},
            }
        ),
        stage=lambda _name: SimpleNamespace(size=stage_origins),
        reference_scores=lambda _stage: {"ridge": 0.20},
        local_origins=stage_origins,
        has_pre_stage=False,
    )


def _ok_report(
    score: float,
    *,
    forecast_digest: str = "fd1",
    seconds: float = 1.0,
    probes: dict | None = None,
    diagnostics: dict | None = None,
    quadratic_probe: dict | None = None,
    stage_origins: int | None = None,
    coverage: float = 1.0,
) -> dict:
    rep: dict = {
        "status": "ok",
        "score": score,
        "coverage": coverage,
        "fit_seconds": 0.2,
        "seconds": seconds,
        "errors": [],
        "stderr": "",
        "forecast_digest": forecast_digest,
        "cells": [
            {"target": "y0", "horizon": 1, "skill": score, "n": 24, "eligible": 24, "coverage": coverage},
            {"target": "y0", "horizon": 6, "skill": score, "n": 24, "eligible": 24, "coverage": coverage},
        ],
    }
    if probes is not None:
        rep["probes"] = probes
    if diagnostics is not None:
        rep["diagnostics"] = diagnostics
    if quadratic_probe is not None:
        rep["quadratic_probe"] = quadratic_probe
    if stage_origins is not None:
        rep["stage_origins"] = stage_origins
    return rep


def _setup_tools(
    root: Path,
    *,
    benches: list[Any],
    incumbent: Harness | None = None,
    names: tuple[str, ...] = ("a", "b"),
    suite_gates: SuiteGates | None = None,
    dead_ends_list: list[dict] | None = None,
    archived: dict[str, Harness] | None = None,
    forbidden: tuple[str, ...] = (),
    fast_track_active: bool = False,
    stagnant_rounds: int = 0,
    relay_stage: int | None = None,
    model_context: ModelToolsContext | None = None,
) -> EvolverTools:
    inc = incumbent or _make_harness(root / "inc", name="seed")
    tools = EvolverTools(
        root=root,
        incumbent=inc,
        names=names,
        tag="v35",
        smoke=benches[0],
        others=benches[1:],
        runtime=SimpleNamespace(python=sys.executable, model_python=Path(sys.executable)),
        limits=Limits(),
        forbidden=forbidden,
        deadline=clock.now() + 600.0,
        usage=dict,
        event=lambda *_: None,
        generation=1,
        suite_gates=suite_gates,
        dead_ends=tuple(dead_ends_list or ()),
        archived=archived or {},
        fast_track_active=fast_track_active,
        stagnant_rounds=stagnant_rounds,
        relay_stage=relay_stage,
        model_context=model_context,
    )
    for slot in names:
        cand_dir = root / "work" / "candidates" / slot
        fork(inc, cand_dir)
        prop_p = root / "work" / "proposals" / f"{slot}.md"
        prop_p.parent.mkdir(parents=True, exist_ok=True)
        prop_p.write_text(
            "# Proposal\n\nDetailed structural modeling hypothesis and verification protocol.\n" * 2,
            encoding="utf-8",
        )
    return tools


def _substantive_distillation(tag: str) -> str:
    return (
        f"# Workflow Distillation ({tag})\n"
        + "".join(
            f"- Rule {i} ({tag}): run explicit multi-fold diagnostics and verify causal feature coverage step {i}.\n"
            for i in range(1, 14)
        )
    )


# ===========================================================================
# 1. H9 & H10 & M12: diff_policy SSoT, Cold-Start Pivot, Normal-Round Bypass
# ===========================================================================


class TestH9H10M12DiffPolicyAndColdStartPivot(unittest.TestCase):
    def test_h10_prose_line_diff_global_move_zero_and_no_trivial_substantive_contradiction(self) -> None:
        base_txt = "Alpha directive line one.\nBeta directive line two.\nGamma directive line three.\n"
        moved_txt = "Gamma directive line three.\nAlpha directive line one.\nBeta directive line two.\n"
        self.assertEqual(diff_policy.prose_line_diff_metrics(base_txt, moved_txt), (0, 0))

        # 1 single 600-char line in instructions.md MUST NOT count as substantive (mutually exclusive with <=15L)
        long_line = "x" * 700
        shell_a = {"agent": {}, "files": {"instructions.md": base_txt}}
        shell_b = {"agent": {}, "files": {"instructions.md": base_txt + long_line + "\n"}}
        self.assertFalse(diff_policy.has_substantive_non_template_diff(shell_a, shell_b))

        # >15 distinct lines with sufficient chars DOES count as substantive
        many_lines = base_txt + "".join(f"- Workflow directive {i}: distinct causal check {i}.\n" for i in range(18))
        shell_c = {"agent": {}, "files": {"instructions.md": many_lines}}
        self.assertTrue(diff_policy.has_substantive_non_template_diff(shell_a, shell_c))

    def test_h10_normal_round_one_comment_line_cannot_bypass_dedup_noop_or_scalar_guards(self) -> None:
        b1 = _make_bench("s.t1@1", dataset="d1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="inc", predictor="W = 1.0\n")
            arch = _make_harness(root / "arch", name="g1a", predictor="W = 5.0\n")
            dead_list = [
                {
                    "label": "g1x",
                    "same_run": True,
                    "eval_scale": EVAL_SCALE_EPISODE,
                    "delta": -0.02,
                    "reason": "below_practical_delta",
                    "lines": {"template/predictor.py:W = 9.0"},
                    "template_sig": ("fd_rej",),
                    "template_digest": "r" * 64,
                    "local_mean": 0.25,
                    "smoke_tasks": {b1.task.id: {"status": "ok", "score": 0.25, "seconds": 2.0}},
                }
            ]
            # Normal round: fast_track_active=False!
            tools = _setup_tools(
                root,
                benches=[b1],
                incumbent=inc,
                names=("a", "b"),
                dead_ends_list=dead_list,
                archived={"g1a": arch},
                fast_track_active=False,
                stagnant_rounds=2,
            )
            tools.known[evolver.behavior_digest(arch)] = "g1a"
            inc_rep = {b1.task.id: _ok_report(0.20, forecast_digest="fd_inc")}
            rej_rep = {b1.task.id: _ok_report(0.25, forecast_digest="fd_rej")}
            arch_rep = {b1.task.id: _ok_report(0.22, forecast_digest="fd_arch")}

            # Add 1 comment line to instructions.md on a normal round
            cand_a = root / "work" / "candidates" / "a"
            (cand_a / "instructions.md").write_text(
                (cand_a / "instructions.md").read_text(encoding="utf-8") + "# comment bypass attempt\n",
                encoding="utf-8",
            )

            # (a) Incumbent noop template + 1 comment -> STILL HARD-BLOCKED!
            (cand_a / "template" / "predictor.py").write_text("W = 1.0  # noop edit\n", encoding="utf-8")
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=inc_rep),
            ):
                chk_inc = tools.check_candidate("a")
            self.assertFalse(chk_inc["ok"])
            self.assertEqual(chk_inc["status"], "duplicate")

            # (b) Cross-gen rejected twin + 1 comment -> STILL HARD-BLOCKED!
            (cand_a / "template" / "predictor.py").write_text("W = 9.0\n", encoding="utf-8")
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=rej_rep),
            ):
                chk_rej = tools.check_candidate("a")
            self.assertFalse(chk_rej["ok"])
            self.assertEqual(chk_rej["status"], "duplicate")
            self.assertTrue(any("跨代失败克隆硬拦截" in p for p in chk_rej["problems"]), chk_rej["problems"])

            # (c) Scalar-only template tweak + 1 comment -> STILL flagged scalar_only=True!
            (cand_a / "template" / "predictor.py").write_text("W = 2.0\n", encoding="utf-8")
            distinct_rep = {b1.task.id: _ok_report(0.24, forecast_digest="fd_new")}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=distinct_rep),
            ):
                chk_sc = tools.check_candidate("a")
            self.assertTrue(chk_sc["ok"], chk_sc.get("problems"))
            self.assertTrue(chk_sc["scalar_only"])

            # (d) Archived base noop template + 1 comment -> STILL HARD-BLOCKED!
            tools.bases["b"] = "g1a"
            cand_b = root / "work" / "candidates" / "b"
            (cand_b / "template" / "predictor.py").write_text("W = 5.0  # noop\n", encoding="utf-8")
            (cand_b / "instructions.md").write_text(
                (cand_b / "instructions.md").read_text(encoding="utf-8") + "# tiny comment\n",
                encoding="utf-8",
            )
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_archive_smoke", return_value=arch_rep),
                patch.object(tools, "_judge_template", return_value=arch_rep),
            ):
                chk_arch = tools.check_candidate("b")
            self.assertFalse(chk_arch["ok"])
            self.assertEqual(chk_arch["status"], "duplicate")

    def test_h9_cold_start_pivot_three_bugs_fixed(self) -> None:
        b1 = _make_bench("s.t1@1", dataset="d1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="seed")

            # Bug 1: template_direct fast-track loss MUST NOT unlock cold-start prose pivot!
            view_ft_loss = {
                "seed": {"digest": inc.digest, "name": "seed"},
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "incumbent": inc.digest,
                        "episodes": [{"status": "finished", "score_status": "ok", "fast_track": True, "score": 0.1}],
                        "candidates": [
                            {
                                "name": "a",
                                "digest": "cand_ft",
                                "template_only": True,
                                "fast_track": True,
                                "eval_scale": EVAL_SCALE_TEMPLATE,
                                "template_digest": "f" * 64,
                                "changes": [
                                    {"path": "template/predictor.py", "added": 20, "removed": 1, "patch": "+FT = 1\n"}
                                ],
                                "decision": {"adopted": False, "delta": -0.03, "reason": "below_practical_delta"},
                            }
                        ],
                    }
                ],
            }
            self.assertFalse(
                diff_policy.prior_cold_start_template_lost_to_seed(view_ft_loss, inc, seed_digest=inc.digest)
            )
            # Outer agent_episode loss DOES unlock
            view_ep_loss = {
                "seed": {"digest": inc.digest, "name": "seed"},
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "incumbent": inc.digest,
                        "episodes": [{"status": "finished", "score_status": "ok", "fast_track": False, "score": 0.1}],
                        "candidates": [
                            {
                                "name": "a",
                                "digest": "cand_ep",
                                "template_only": True,
                                "eval_scale": EVAL_SCALE_EPISODE,
                                "template_digest": "e" * 64,
                                "changes": [
                                    {"path": "template/predictor.py", "added": 20, "removed": 1, "patch": "+EP = 1\n"}
                                ],
                                "decision": {"adopted": False, "delta": -0.03, "reason": "below_practical_delta"},
                            }
                        ],
                    }
                ],
            }
            self.assertTrue(
                diff_policy.prior_cold_start_template_lost_to_seed(view_ep_loss, inc, seed_digest=inc.digest)
            )

            # Bug 2: cross-run (same_run=False) or template_direct dead_ends MUST NOT unlock Stage-1 pivot!
            de_cross = dead_ends([{"run_id": "evo:other", **view_ep_loss}], min_delta=0.005, current="evo:cur")
            self.assertEqual(len(de_cross), 1)
            self.assertFalse(de_cross[0]["same_run"])
            self.assertEqual(de_cross[0].get("eval_scale"), EVAL_SCALE_EPISODE)

            de_ft_same = dead_ends([{"run_id": "evo:cur", **view_ft_loss}], min_delta=0.005, current="evo:cur")
            self.assertEqual(len(de_ft_same), 1)
            self.assertTrue(de_ft_same[0]["same_run"])
            self.assertEqual(de_ft_same[0].get("eval_scale"), EVAL_SCALE_TEMPLATE)

            tools_s1 = _setup_tools(
                root / "s1",
                benches=[b1],
                incumbent=inc,
                names=("a",),
                dead_ends_list=[*de_cross, *de_ft_same],
                relay_stage=1,
            )
            self.assertFalse(tools_s1._cold_start_empirical_pivot_eligible())

            # Same-run agent_episode dead_end DOES unlock
            de_ep_same = dead_ends([{"run_id": "evo:cur", **view_ep_loss}], min_delta=0.005, current="evo:cur")
            tools_s1.dead_ends = tuple(de_ep_same)
            self.assertTrue(tools_s1._cold_start_empirical_pivot_eligible())

            # Bug 3: collect() clears stale _cold_start_prose_pivot_slots & self.checks!
            tools_c = _setup_tools(root / "col", benches=[b1], incumbent=inc, names=("a", "b"), relay_stage=2)
            inc_naive = {b1.task.id: _ok_report(0.0, forecast_digest="fd_naive")}
            cand_strong = {b1.task.id: _ok_report(0.25, forecast_digest="fd_strong")}
            tools_c._incumbent_smoke = inc_naive

            # Step 1: interactively check b as prose pivot -> b claims _cold_start_prose_pivot_slots
            (root / "col" / "work" / "candidates" / "b" / "instructions.md").write_text(
                _substantive_distillation("pivot_b"), encoding="utf-8"
            )
            res_b_piv = tools_c.check_candidate("b")
            self.assertTrue(res_b_piv["ok"], res_b_piv.get("problems"))
            self.assertIn("b", tools_c._cold_start_prose_pivot_slots)

            # Step 2: rewrite b into a template candidate, and turn a into the prose pivot (no check_candidate)
            (root / "col" / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                "STRONG = 1\nclass Predictor:\n    def __init__(self, s): self.spec = s\n", encoding="utf-8"
            )
            (root / "col" / "work" / "candidates" / "a" / "instructions.md").write_text(
                _substantive_distillation("pivot_a"), encoding="utf-8"
            )
            with (
                patch.object(tools_c, "incumbent_smoke", return_value=inc_naive),
                patch.object(tools_c, "_judge_template", return_value=cand_strong),
                patch.object(evolver, "store", side_effect=lambda h: h),
            ):
                collected = {r["name"]: r for r in tools_c.collect()}
            self.assertTrue(collected["a"]["ok"], collected["a"].get("problems"))
            self.assertTrue(collected["a"].get("cold_start_prose_pivot"))
            self.assertTrue(collected["b"]["ok"], collected["b"].get("problems"))

    def test_m12_similar_never_calls_smoke_and_collect_skips_dead_overlap_problems(self) -> None:
        b1 = _make_bench("s.t1@1", dataset="d1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _setup_tools(root, benches=[b1], names=("a", "b"))
            same = {f"template/predictor.py:line_{i}" for i in range(30)}
            edits = {"a": (same, same), "b": (same, same)}
            with (
                patch.object(tools, "incumbent_smoke", side_effect=AssertionError("similar must not run smoke")),
                patch.object(tools, "_archive_smoke", side_effect=AssertionError("similar must not run archive smoke")),
            ):
                warns = tools.similar("a", edits)
            self.assertTrue(warns)


# ===========================================================================
# 2. H11, M1, M2, M5, M6: screen_templates Parity, Restore, Peeking, Probes, Mode B
# ===========================================================================


class TestH11M1M2M5M6EvolverParityProbesAndModeB(unittest.TestCase):
    def test_h11_screen_templates_parity_fail_closed_probes_forbidden_quadratic_aliasing_diag_and_skipped_empty(
        self,
    ) -> None:
        b1 = _make_bench("s.t1@1", dataset="d1", with_probes=True, with_diagnostics=True)
        b2 = _make_bench("s.t2@1", dataset="d2", with_probes=True, with_diagnostics=True)
        gates = SuiteGates(
            require_probes=True,
            min_probe_pass_rate=0.70,
            max_diagnostic_violation_rate=0.05,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _setup_tools(
                root,
                benches=[b1, b2],
                names=("a",),
                suite_gates=gates,
                forbidden=("secret_dataset_token",),
            )
            var_dir = root / "work" / "variants" / "v_bad"
            var_dir.mkdir(parents=True)
            (var_dir / "predictor.py").write_text(
                "# references secret_dataset_token\n"
                "import ecogym_models\n"
                "class Predictor:\n    def __init__(self, s): self.spec = s\n",
                encoding="utf-8",
            )
            inc_reps = {
                b1.task.id: _ok_report(
                    0.10,
                    forecast_digest="inc1",
                    probes={"probe_pass_rate": 0.90, "active_control_pass_rate": 0.90, "sample_size": 32},
                    diagnostics={"violation_rate": 0.0, "passed": True, "diagnostic_status": "ok"},
                ),
                b2.task.id: _ok_report(
                    0.10,
                    forecast_digest="inc2",
                    probes={"probe_pass_rate": 0.90, "active_control_pass_rate": 0.90, "sample_size": 32},
                    diagnostics={"violation_rate": 0.0, "passed": True, "diagnostic_status": "ok"},
                ),
            }
            # Candidate missing probes (probes=None), has O(T^2) quadratic_probe, high slowest_sec, diag error!
            cand_reps = {
                b1.task.id: _ok_report(
                    0.30,
                    forecast_digest="c1",
                    seconds=150.0,
                    probes=None,
                    diagnostics={"diagnostic_status": "error", "passed": False},
                    quadratic_probe={"is_quadratic": True, "ratio": 6.0, "ms_long": 35.0},
                ),
                b2.task.id: _ok_report(
                    0.30,
                    forecast_digest="c2",
                    seconds=150.0,
                    probes=None,
                    diagnostics={"violation_rate": 0.0, "passed": True, "diagnostic_status": "ok"},
                    quadratic_probe={"is_quadratic": True, "ratio": 5.5, "ms_long": 28.0},
                ),
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reps),
                patch.object(tools, "_judge_template", return_value=cand_reps),
                patch.object(evolver, "_horizon_aliasing_findings", return_value=["s.t1@1(h1==h6)"]),
                patch.object(evolver, "multi_task_error_correlation", return_value=0.5),
                patch.object(evolver, "prediction_rms_distance", return_value=0.1),
                patch.object(tools, "_get_cached_evals", return_value={b1.task.id: SimpleNamespace()}),
            ):
                out = tools.screen_templates(["v_bad"], scope="full")
            item = out["variants"][0]
            blockers = "\n".join(item.get("check_candidate_blockers") or ())
            self.assertFalse(item.get("full_probe_verified"))
            self.assertIn("secret_dataset_token", blockers)
            self.assertIn("ecogym_models", blockers)
            self.assertIn("O(T²)", blockers)
            self.assertIn("耗时严重超限", blockers)
            self.assertIn("Horizon Aliasing", blockers)
            self.assertIn("诊断门控未通过", blockers)
            self.assertIn("全套件反事实探针验证未完成", blockers)

            # Symmetric skipped_empty in _screen_result even when reference task lacks empty annotation!
            empty_rep = {
                "status": "ok",
                "score": None,
                "coverage": 0.0,
                "errors": [],
                "stage_origins": 0,
                "cells": [{"target": "y0", "horizon": 1, "eligible": 0, "n": 0}],
            }
            sr = EvolverTools._screen_result(
                "v_emp",
                {b1.task.id: empty_rep, b2.task.id: _ok_report(0.25)},
                {b1.task.id: _ok_report(0.10), b2.task.id: _ok_report(0.10)},
                benches_by_id={b1.task.id: b1, b2.task.id: b2},
            )
            self.assertEqual(sr["status"], "ok")
            self.assertIn(b1.task.id, sr.get("skipped_empty_tasks", []))
            self.assertEqual(sr["tasks"][b1.task.id]["status"], "skipped_empty")

    def test_h11_m6_restore_stock_ecotk_isolation_version_skew_transplant_and_historical_shas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Incumbent has a custom non-stock helper ecotk/incumbent_custom.py -> MUST NOT be copied into draft!
            inc = _make_harness(root / "inc", name="inc")
            (inc.root / "template" / "ecotk" / "__init__.py").write_bytes((ECOTK_DIR / "__init__.py").read_bytes())
            (inc.root / "template" / "ecotk" / "incumbent_custom.py").write_text("SECRET = 999\n", encoding="utf-8")

            draft_tpl = root / "draft" / "template"
            draft_ecotk = draft_tpl / "ecotk"
            draft_ecotk.mkdir(parents=True)
            (draft_tpl / "predictor.py").write_text("import ecotk\n", encoding="utf-8")
            # Pre-V34 style features.py & models.py lacking V34 ProjectedRidge / phase_aligned_control_delta
            (draft_ecotk / "features.py").write_text("def lag(s, k): return s\n", encoding="utf-8")
            (draft_ecotk / "models.py").write_text("class Ridge:\n    pass\n", encoding="utf-8")

            upgraded, restored = _restore_missing_stock_ecotk(
                draft_tpl, incumbent_root=inc.root, preserve_incumbent_backtest=False
            )
            self.assertTrue(upgraded)
            self.assertNotIn("ecotk/incumbent_custom.py", restored)
            self.assertFalse((draft_ecotk / "incumbent_custom.py").exists())
            self.assertTrue((draft_ecotk / "__init__.py").is_file())
            self.assertTrue((draft_ecotk / "backtest.py").is_file())

            # Version-skew check: importing restored ecotk in a fresh subprocess MUST succeed without ImportError!
            probe_cmd = (
                f"import sys; sys.path.insert(0, {str(draft_tpl)!r}); "
                "import ecotk; assert hasattr(ecotk, 'Ridge')"
            )
            proc = subprocess.run(
                [sys.executable, "-c", probe_cmd],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            # 2) _transplant_template(preserve_incumbent_backtest=False) restores backtest.py when source uses ecotk!
            src_h = _make_harness(
                root / "src_uses_ecotk",
                name="src_ec",
                predictor="import ecotk\nclass Predictor:\n    def __init__(self, s): pass\n",
                include_ecotk=False,
            )
            tgt = root / "transplanted"
            upg = _transplant_template(inc, src_h, tgt, preserve_incumbent_backtest=False)
            self.assertTrue(upg)
            self.assertTrue((tgt / "template" / "ecotk" / "backtest.py").is_file())
            self.assertFalse((tgt / "template" / "ecotk" / "incumbent_custom.py").exists())

            # 3) M6: Historical stock ecotk SHA-256 allowlist exempts unmodified pre-V34 stock files
            hist_blob = subprocess.check_output(
                ["git", "show", "b8e9e35:src/ecogym/harness/seed/template/ecotk/models.py"],
                cwd=str(REPO_ROOT),
            )
            old_mod = root / "old_tpl" / "ecotk" / "models.py"
            old_mod.parent.mkdir(parents=True)
            old_mod.write_bytes(hist_blob)
            self.assertTrue(_is_stock_builtin_ecotk_file(Path("ecotk/models.py"), old_mod))
            # Mutating even 1 byte immediately disqualifies stock exemption
            old_mod.write_bytes(hist_blob + b"\n# user edit\n")
            self.assertFalse(_is_stock_builtin_ecotk_file(Path("ecotk/models.py"), old_mod))

    def test_h11_evaluate_probe_template_no_calibration_uq_peeking(self) -> None:
        b1 = _make_bench("s.t1@1", dataset="d1", with_probes=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _setup_tools(
                root,
                benches=[b1],
                names=("a",),
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70),
            )
            art_dir = root / "art_tpl"
            copy_tree(tools.incumbent.root / "template", art_dir)
            ok_rep = {
                b1.task.id: _ok_report(
                    0.20,
                    probes={"probe_pass_rate": 1.0, "probe_passed": True, "probe_status": "passed", "sample_size": 32},
                )
            }
            # Adversarial curve where w=0.10 has huge uq_gain (+0.090) while geometric 0.5*0.50 -> w=0.20 has +0.004
            curve = [
                {"w": 0.10, "pre_gain": 0.03, "uq_gain": 0.090},
                {"w": 0.20, "pre_gain": 0.06, "uq_gain": 0.004},
                {"w": 0.35, "pre_gain": 0.08, "uq_gain": 0.050},
                {"w": 0.50, "pre_gain": 0.09, "uq_gain": -0.015},
            ]

            def _fake_blend(_dig: str, *, fixed_weight: float | None = None, **_kw):
                w_use = 0.50 if fixed_weight is None else float(fixed_weight)
                row = next(r for r in curve if abs(r["w"] - w_use) < 1e-6)
                return {
                    "blend_w": w_use,
                    "blend_pre_gain": row["pre_gain"],
                    "blend_uq_gain": row["uq_gain"],
                    "blend_uq_score": round(0.20 + row["uq_gain"], 4),
                    "blend_wf_gain": row["uq_gain"],
                    "blend_weight_curve": curve,
                }

            with (
                patch.object(tools, "incumbent_smoke", return_value=ok_rep),
                patch.object(tools, "incumbent_pre_smoke", return_value=ok_rep),
                patch.object(tools, "_judge_template", return_value=ok_rep),
                patch.object(tools, "_judge_template_pre", return_value=ok_rep),
                patch.object(tools, "_compute_causal_blend", side_effect=_fake_blend),
                patch.object(evolver, "calibration_pre_stage", return_value=SimpleNamespace(size=20)),
                patch.object(
                    evolver,
                    "run_program_counterfactual_probes",
                    return_value={"probe_pass_rate": 1.0, "probe_passed": True, "probe_status": "passed"},
                ),
            ):
                res = tools._evaluate_probe_template(
                    art_dir, label="artifact:no_peek", scope="full", run_probes=True, evaluate_blend_gates=True
                )
            # Must choose deterministic fixed geometric step-down w=0.20 (NOT argmax-uq w=0.10!)
            self.assertAlmostEqual(float(res["blend_w"]), 0.20, places=4)
            self.assertEqual(res.get("blend_stepdown_reason"), "pre_uq_sign_inversion")

    def test_m1_zero_score_beats_negative_scores_everywhere(self) -> None:
        b1 = _make_bench("s.t1@1", dataset="d1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _setup_tools(root, benches=[b1], names=("a",))
            staging_zero = root / "stg_zero"
            staging_neg = root / "stg_neg"
            fork(tools.incumbent, staging_zero)
            fork(tools.incumbent, staging_neg)
            (staging_zero / "template" / "predictor.py").write_text("Z = 0\n", encoding="utf-8")
            (staging_neg / "template" / "predictor.py").write_text("N = -1\n", encoding="utf-8")

            # Persist 0.0 local_score draft first, then try persisting -0.50 draft -> 0.0 MUST stay best!
            rec_zero = tools._persist_near_miss_draft(
                name="a",
                staging=staging_zero,
                result={"problems": ["minor"], "smoke": {"probes": {"pass_rate": 0.0}}},
                reports={b1.task.id: _ok_report(0.0)},
            )
            self.assertIsNotNone(rec_zero)
            rec_after = tools._persist_near_miss_draft(
                name="a",
                staging=staging_neg,
                result={"problems": ["worse"], "smoke": {"probes": {"pass_rate": 0.0}}},
                reports={b1.task.id: _ok_report(-0.50)},
            )
            self.assertEqual(rec_after["draft_id"], rec_zero["draft_id"])
            self.assertAlmostEqual(rec_after["local_score"], 0.0)

            # salvage_best_draft also preserves 0.0 over -0.50 screened variant!
            snap_neg = root / "snap_neg"
            snap_neg.mkdir()
            (snap_neg / "predictor.py").write_text("N = -1\n", encoding="utf-8")
            tools._screened_salvage_candidates.append({
                "variant": "v_neg",
                "scope": "full",
                "is_full_scope": True,
                "n_tasks_evaluated": 1,
                "template_digest": "n" * 64,
                "snapshot_dir": str(snap_neg),
                "local_score": -0.50,
                "probe_pass_rate": 0.0,
                "has_blockers": True,
                "blockers": ["minor"],
                "task_diagnostics": {b1.task.id: {"status": "ok", "score": -0.50}},
            })
            salvaged = tools.salvage_best_draft()
            self.assertEqual(salvaged["draft_id"], rec_zero["draft_id"])

    def test_m2_probe_execution_state_transient_retry_short_task_and_collect_fail_closed(self) -> None:
        b1 = _make_bench("s.short@1", dataset="d1", with_probes=True)
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _setup_tools(root, benches=[b1], names=("a",), suite_gates=gates)
            tpl_dir = root / "tpl"
            copy_tree(tools.incumbent.root / "template", tpl_dir)

            # 1) Transient probe_sandbox_unavailable error IS retried and upgrades cleanly; short task preserves 12!
            calls: list[int] = []

            def _retry_ok(bench_i, _tpl, _stg, _rt, **_kw):
                calls.append(1)
                return {
                    "probe_status": "passed",
                    "probe_passed": True,
                    "probe_pass_rate": 1.0,
                    "active_control_pass_rate": 1.0,
                    "sample_size": 12,
                }

            reports = {
                b1.task.id: _ok_report(
                    0.25,
                    stage_origins=12,
                    probes=evolver.probe_failure_summary(b1, "probe_sandbox_unavailable"),
                )
            }
            with patch.object(evolver, "run_program_counterfactual_probes", side_effect=_retry_ok):
                verif = tools._ensure_full_suite_probes_verified(tpl_dir, reports, [b1])
            self.assertEqual(len(calls), 1)
            self.assertTrue(verif["full_suite_verified"])
            self.assertEqual(verif["task_states"][b1.task.id], "ok")
            # Short task sample_size=12 NOT fabricated to 32!
            self.assertEqual(reports[b1.task.id]["probes"]["sample_size"], 12)

            # 2) Short task with sample_size=12 (== stage_origins) does NOT loop cache-missing in _judge_template_stage!
            tdig = evolver.template_digest(tpl_dir)
            tools._judged[(tdig, (b1.digest,))] = {b1.task.id: dict(reports[b1.task.id])}
            with patch.object(
                evolver,
                "run_program_counterfactual_probes",
                side_effect=AssertionError("short task should hit cache without re-running probes"),
            ):
                rep_cached = tools._judge_template_stage(
                    tpl_dir, root / "chk", stage=LOCAL_STAGE, benches=[b1], cache=tools._judged, prefix="p",
                    run_probes=True, probe_sample_size=32,
                )
            self.assertEqual(rep_cached[b1.task.id]["probes"]["sample_size"], 12)

            # 3) collect() fails closed when smoke lacks full_probe_verified key!
            def _fake_inspect(_name: str):
                stg = root / "stg_missing_fpv"
                fork(tools.incumbent, stg)
                tools._edits["a"] = ({"template/predictor.py:x=1"}, {"template/predictor.py:x=1"})
                return (
                    {
                        "name": "a",
                        "ok": True,
                        "status": "proposed",
                        "changes": [{"path": "template/predictor.py", "status": "modified"}],
                        "smoke": {"status": "ok", "score": 0.25},  # full_probe_verified omitted!
                        "problems": [],
                        "warnings": [],
                    },
                    stg,
                )

            tools.inspect = _fake_inspect  # type: ignore[method-assign]
            collected = tools.collect()
            self.assertFalse(collected[0]["ok"])
            self.assertTrue(any("全套件反事实探针验证未完成" in p for p in collected[0]["problems"]))

    def test_m5_mode_b_bridges_proof_priority_pkg_aliases_contract_version_and_skipped_empty_ref(self) -> None:
        # 1) compiled_policy_proof['enforced'] takes precedence over stale action_policy_enforced
        self.assertFalse(
            _is_action_policy_enforced(
                {"action_policy_enforced": True, "compiled_policy_proof": {"enforced": False}},
                is_builtin_trainer=True,
                is_sequence=False,
            )
        )
        self.assertTrue(
            _is_action_policy_enforced(
                {"action_policy_enforced": False, "compiled_policy_proof": {"enforced": True}},
                is_builtin_trainer=True,
                is_sequence=True,
            )
        )
        self.assertEqual(
            _classify_artifact_contract({"action_policy_enforced": True, "compiled_policy_proof": {"enforced": False}}),
            "legacy",
        )
        # Typed version check recognizes v31+ and v35+ as current
        self.assertEqual(_classify_artifact_contract({"contract_version": "v31_action_policy"}), "current")
        self.assertEqual(_classify_artifact_contract({"contract_version": "v35_action_policy"}), "current")
        self.assertEqual(_classify_artifact_contract({"contract_version": "v35_unenforced"}), "legacy")

        # 2) _classify_acquired_resource_bridges: 0 packages does NOT falsely unlock HF repo requiring chronos!
        snap_zero_pkgs = {
            "packages": [],
            "models": [
                {
                    "repo_id": "amazon/chronos-2",
                    "execution_contract": {"bridge_kind": "builtin_pretrained", "predictor_invocable": False},
                }
            ],
        }
        bridge_0 = _classify_acquired_resource_bridges(snap_zero_pkgs, model_context=None)
        mod0 = bridge_0["models"][0]
        self.assertEqual(mod0["bridge_status"], "ecogym_models_missing_package")
        self.assertEqual(mod0["unlocked_model_ids"], [])
        self.assertEqual(mod0["acquire_execution_contract"]["bridge_kind"], "builtin_pretrained")
        self.assertIsInstance(mod0["execution_contract_summary"], str)

        # 3) _unused_acquired_packages_for_sandbox_py: exact alias matching (torch != torch-geometric, sklearn == pkg)
        snap_pkgs = {
            "packages": [
                {"name": "torch-geometric", "version": "2.6.0"},
                {"name": "scikit-learn", "version": "1.6.0"},
            ],
            "models": [],
        }
        view_art = {
            "model_artifacts": [
                {
                    "name": "custom_sklearn",
                    "artifact_digest": "a" * 64,
                    "trainer": "custom:train_sk.py",
                    "inference_track": "sandbox_py",
                    "trainer_source": "import torch\nimport sklearn\n",
                }
            ],
            "rounds": [],
        }
        unused = _unused_acquired_packages_for_sandbox_py(view_art, snap_pkgs)
        self.assertEqual(unused, ["torch-geometric==2.6.0"])

        # 4) _resolve_working_blend_reference tolerates skipped_empty tasks
        b1 = _make_bench("s.t1@1", dataset="d1")
        b2 = _make_bench("s.t2@1", dataset="d2")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _setup_tools(root, benches=[b1, b2], names=("a",))
            (root / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                "BETTER = 1\n", encoding="utf-8"
            )
            w_reps = {
                b1.task.id: _ok_report(0.30),
                b2.task.id: {"status": "ok", "score": None, "coverage": 0.0, "stage_origins": 0, "cells": []},
            }
            with patch.object(tools, "_judge_template", return_value=w_reps):
                ref = tools._resolve_working_blend_reference(
                    active_benches=[b1, b2], pre_benches=[], folder=root / "ref_f"
                )
            self.assertIsNotNone(ref)
            self.assertEqual(ref[0], "candidate:a")

            # 5) install_model_package does NOT report unrelated acquired chronos repo as unlocked!
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    model_training_enabled=True,
                    model_acquire_enabled=True,
                ),
                run_id="evo:v35_pkg",
                generation=1,
                artifacts=ArtifactStore(root / "arts"),
            )
            tools_m = _setup_tools(root / "m", benches=[b1], names=("a",), model_context=ctx)
            fake_acq = SimpleNamespace(
                install_model_package=lambda pkgs, **_kw: {
                    "ok": True,
                    "packages": list(pkgs),
                    "installed_versions": {"optuna": "4.0.0"},
                    "import_smoke": {"status": "passed", "passed": True},
                },
                acquired_repo_ids=lambda: frozenset({"amazon/chronos-2"}),
            )
            with (
                patch.object(evolver, "_import_acquire_module", return_value=fake_acq),
                patch.object(evolver, "_acquired_resources_snapshot", return_value={"packages": [], "models": []}),
            ):
                inst_res = tools_m.install_model_package(["optuna"])
            self.assertTrue(inst_res["ok"])
            self.assertNotIn("unlocked_model_ids", inst_res)


# ===========================================================================
# 3. H12, M3, M4: Beam, Pareto, Playbook, Experience, Evidence Hygiene
# ===========================================================================


class TestH12M3M4ArchiveBeamParetoPlaybookExperienceEvidence(unittest.TestCase):
    def test_h12_beam_no_cross_scale_subtraction_and_mixed_round_scale_purity(self) -> None:
        # 1) Retaining template_direct elite on agent_episode adoption MUST NOT subtract cross-scale deltas!
        prev_frontier = [
            {
                "digest": "d_old_inc",
                "behavior": "b_old",
                "label": "inc",
                "score": 0.40,
                "delta": 0.0,
                "generation": 1,
                "role": "incumbent",
                "passed": True,
                "eval_scale": EVAL_SCALE_EPISODE,
            },
            {
                "digest": "d_tpl_elite",
                "behavior": "b_tpl",
                "label": "g1a",
                "score": 0.48,
                "delta": 0.012,
                "generation": 1,
                "role": "elite",
                "passed": False,
                "eval_scale": EVAL_SCALE_TEMPLATE,
                "scores_by_scale": {EVAL_SCALE_TEMPLATE: 0.48},
            },
        ]
        # Mixed round: candidate 'a' adopted on agent_episode (+0.025), candidate 'b' evaluated via fast_track!
        round_candidates = [
            {
                "name": "a",
                "digest": "d_new_inc",
                "behavior": "b_new",
                "status": "adopted",
                "fast_track": False,
                "eval_scale": EVAL_SCALE_EPISODE,
                "decision": {
                    "adopted": True,
                    "delta": 0.025,
                    "reason": "adopted",
                    "tasks": [{"task": "t1", "candidate": 0.425, "incumbent": 0.400, "delta": 0.025}],
                },
            },
            {
                "name": "b",
                "digest": "d_ft_cand",
                "behavior": "b_ft",
                "status": "not_adopted",
                "fast_track": True,
                "decision": {
                    "adopted": False,
                    "delta": 0.015,
                    "reason": "below_practical_delta",
                    "tasks": [{"task": "t1", "candidate": 0.500, "incumbent": 0.485, "delta": 0.015}],
                },
            },
        ]
        frontier = beam.select_top_k_frontier(
            prev_frontier,
            incumbent_digest="d_new_inc",
            incumbent_score=0.425,
            generation=2,
            round_candidates=round_candidates,
            beam_width=4,
            eval_scale=EVAL_SCALE_EPISODE,
        )
        by_dig = {f["digest"]: f for f in frontier}
        # Prior template_direct elite keeps its own-scale delta +0.012 (NOT 0.012 - 0.025 = -0.013!)
        self.assertIn("d_tpl_elite", by_dig)
        self.assertAlmostEqual(by_dig["d_tpl_elite"]["delta"], 0.012, places=6)
        # Fast-track candidate b keeps eval_scale=template_direct (NEVER stamped into agent_episode!)
        self.assertIn("d_ft_cand", by_dig)
        self.assertEqual(by_dig["d_ft_cand"]["eval_scale"], EVAL_SCALE_TEMPLATE)
        self.assertIn(EVAL_SCALE_TEMPLATE, by_dig["d_ft_cand"]["scores_by_scale"])
        self.assertNotIn(EVAL_SCALE_EPISODE, by_dig["d_ft_cand"]["scores_by_scale"])
        self.assertAlmostEqual(by_dig["d_ft_cand"]["delta"], 0.015, places=6)

    def test_m4_pareto_unified_disqualification_and_canonical_eval_scale(self) -> None:
        inc_abs = {"score": 0.45, "tasks": {"t1": 0.45}, "eval_scale": EVAL_SCALE_EPISODE}
        by_label = {
            "g1a": {
                "parent": "d_inc",
                "status": "not_adopted",
                "eval_scale": EVAL_SCALE_EPISODE,
                "decision": {
                    "adopted": False,
                    "delta": 0.04,
                    "reason": "below_threshold",
                    "probe_passed": False,
                    "tasks": [{"task": "t1", "candidate": 0.49, "delta": 0.04}],
                },
            },
            "g1b": {
                "parent": "d_inc",
                "status": "not_adopted",
                "eval_scale": EVAL_SCALE_EPISODE,
                "decision": {
                    "adopted": False,
                    "delta": 0.03,
                    "reason": "below_threshold",
                    "diagnostic_passed": False,
                    "tasks": [{"task": "t1", "candidate": 0.48, "delta": 0.03}],
                },
            },
            "g1c": {
                "parent": "d_inc",
                "status": "not_adopted",
                "eval_scale": EVAL_SCALE_EPISODE,
                "decision": {
                    "adopted": False,
                    "delta": 0.02,
                    "reason": "below_practical_delta",
                    "probe_passed": True,
                    "diagnostic_passed": True,
                    "tasks": [{"task": "t1", "candidate": 0.47, "delta": 0.02}],
                },
            },
        }
        pts = pareto.extract_points(
            by_label,
            {"g1a": "d1", "g1b": "d2", "g1c": "d3"},
            parent="d_inc",
            incumbent_abs=inc_abs,
        )
        # g1a (probe_passed=False) and g1b (diagnostic_passed=False) MUST be filtered just like beam.py!
        self.assertEqual([p.label for p in pts], ["g1c"])

    def test_m3_playbook_cooldown_never_demotes_confirmed_win_or_trunk_adopted_to_dead_end(self) -> None:
        # Gen 1 regression, Gen 2 noop, Gen 3 VERDICT_CONFIRMED_WIN (unadopted) -> MUST NOT become refuted/dead_end!
        recs = [
            {
                "generation": 1,
                "label": "g1a",
                "digest": "d1",
                "verdict": experience.VERDICT_CONFIRMED_REGRESSION,
                "hidden_delta": -0.02,
                "adopted": False,
                "mechanism_tags": ["linear_ridge"],
            },
            {
                "generation": 2,
                "label": "g2a",
                "digest": "d2",
                "verdict": experience.VERDICT_INEFFECTIVE_NOOP,
                "hidden_delta": 0.0,
                "adopted": False,
                "mechanism_tags": ["linear_ridge"],
            },
            {
                "generation": 3,
                "label": "g3a",
                "digest": "d3",
                "verdict": experience.VERDICT_CONFIRMED_WIN,
                "hidden_delta": 0.015,
                "adopted": False,
                "mechanism_tags": ["linear_ridge"],
            },
        ]
        entries = playbook._synthesize_deterministic_entries(recs, trunk_digests=set())
        entry = next(e for e in entries if e["mechanism_id"] == "linear_ridge")
        self.assertEqual(entry["helpful_count"], 1)
        self.assertNotEqual(entry["status"], "refuted")
        self.assertNotEqual(entry["category"], "dead_end")

        # Trunk-adopted entry with 3 subsequent unadopted wins MUST NEVER have helpful mutated or demoted!
        trunk_recs = [
            {
                "generation": 1,
                "label": "g1a",
                "digest": "d_trunk",
                "verdict": experience.VERDICT_CONFIRMED_WIN,
                "hidden_delta": 0.02,
                "adopted": True,
                "mechanism_tags": ["linear_ridge"],
            },
            *[
                {
                    "generation": g,
                    "label": f"g{g}a",
                    "digest": f"d_{g}",
                    "verdict": experience.VERDICT_CONFIRMED_WIN,
                    "hidden_delta": 0.01,
                    "adopted": False,
                    "mechanism_tags": ["linear_ridge"],
                }
                for g in (2, 3, 4)
            ],
        ]
        t_entries = playbook._synthesize_deterministic_entries(trunk_recs, trunk_digests={"d_trunk"})
        t_entry = next(e for e in t_entries if e["mechanism_id"] == "linear_ridge")
        self.assertEqual(t_entry["helpful_count"], 4)
        self.assertFalse(t_entry.get("cooldown_active"))
        self.assertNotEqual(t_entry["category"], "dead_end")

    def test_m4_experience_mode_b_scopes_survive_more_than_6_later_trials(self) -> None:
        view = {
            "run_id": "evo:m4_exp",
            "seed": {"digest": "d_seed", "name": "seed"},
            "incumbent": "d_seed",
            "rounds": [],
        }
        records = [
            {
                "generation": 1,
                "label": "g1a",
                "digest": "d1",
                "verdict": experience.VERDICT_CONFIRMED_REGRESSION,
                "hidden_delta": -0.02,
                "adopted": False,
                "mechanism_tags": ["causal_model_training"],
                "mode_b_scopes": [{"trainer": "dlinear_revin", "action_policy_enforced": True}],
            },
            {
                "generation": 2,
                "label": "g2a",
                "digest": "d2",
                "verdict": experience.VERDICT_CONFIRMED_REGRESSION,
                "hidden_delta": -0.015,
                "adopted": False,
                "mechanism_tags": ["causal_model_training"],
                "mode_b_scopes": [{"trainer": "dlinear_revin", "action_policy_enforced": True}],
            },
            # 8 later neutral trials push g1a & g2a out of playbook.py's refs[-6:] window!
            *[
                {
                    "generation": g,
                    "label": f"g{g}a",
                    "digest": f"d{g}",
                    "verdict": experience.VERDICT_INCONCLUSIVE_NOISE,
                    "hidden_delta": 0.0005,
                    "adopted": False,
                    "mechanism_tags": ["causal_model_training"],
                    "mode_b_scopes": [{"trainer": "patchtst_revin", "action_policy_enforced": True}],
                }
                for g in range(3, 11)
            ],
        ]
        with patch.object(experience, "build_attribution_records", return_value=records):
            arts = experience.build_experience_artifacts(view)
        dead = {d["mechanism_id"]: d for d in arts["playbook_dead_ends"]}
        self.assertIn("causal_model_training", dead)
        trainers = [sc["trainer"] for sc in dead["causal_model_training"]["mode_b_scopes"]]
        self.assertEqual(trainers, ["dlinear_revin"])
        self.assertNotIn("patchtst_revin", trainers)

    def test_m4_evidence_reuses_ancestry_provenance_runs_without_duplication(self) -> None:
        self.assertFalse(hasattr(evidence, "_build_provenance_index"))
        self.assertFalse(hasattr(evidence, "_query_provenance_index"))
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            with Ledger(lp) as ledger:
                ledger.append("evo:r1", "evolve_started", {
                    "seed": {"digest": "d_seed", "name": "seed"},
                    "suite": {"id": "s", "train": ["t1"]},
                    "config": {"model_tools_enabled": False, "method_research": "internal"},
                })
                ledger.append("evo:cur", "evolve_started", {
                    "seed": {"digest": "d_seed", "name": "seed"},
                    "suite": {"id": "s", "train": ["t1"]},
                    "config": {"model_tools_enabled": False, "method_research": "internal"},
                })
                cur_view = fold(ledger.events("evo:cur"))
                real_ebr = ledger.events_by_runs
                calls = 0

                def _count_ebr(*a, **kw):
                    nonlocal calls
                    calls += 1
                    return real_ebr(*a, **kw)

                with patch.object(ledger, "events_by_runs", side_effect=_count_ebr):
                    rel = evidence.related_runs(ledger, cur_view)
                self.assertEqual([r["run_id"] for r in rel], ["evo:r1"])
                self.assertLessEqual(calls, 1)


# ===========================================================================
# 4. H12, M6, L1: Stock ecotk Correctness & Domain-Doc Decoupling
# ===========================================================================


class TestH12M6L1StockEcotkAndDomainDecoupling(unittest.TestCase):
    def test_h12_synthetic_smoke_custom_spec_forecast_step_and_zero_eval_leakage(self) -> None:
        script = (
            "import json, sys\n"
            "import numpy as np\n"
            f"sys.path.insert(0, {str(ECOTK_DIR.parent)!r})\n"
            "import ecotk\n"
            "custom_spec = {\n"
            "    'targets': ['biomass_y'],\n"
            "    'horizons': [1, 6],\n"
            "    'step': '1h',\n"
            "    'season_steps': 24,\n"
            "    'history_steps': 24,\n"
            "    'embargo': 0,\n"
            "    'bounds': {'biomass_y': [-100.0, 200.0]},\n"
            "    'target_weights': {'biomass_y': 1.0},\n"
            "    'baselines': {'biomass_y@1': 'persistence', 'biomass_y@6': 'seasonal'},\n"
            "    'columns': [\n"
            "        {'name': 'biomass_y', 'role': 'target'},\n"
            "        {'name': 'valve_cmd', 'role': 'action'},\n"
            "        {'name': 'valve_sparse', 'role': 'action'},\n"
            "        {'name': 'ambient_fcst', 'role': 'weather_forecast'},\n"
            "    ],\n"
            "    'known_future_columns': ['valve_cmd', 'valve_sparse', 'ambient_fcst'],\n"
            "    'known_future_specs': [\n"
            "        {'name': 'valve_cmd', 'role': 'action'},\n"
            "        {'name': 'valve_sparse', 'role': 'action'},\n"
            "        {'name': 'ambient_fcst', 'role': 'weather_forecast'},\n"
            "    ],\n"
            "}\n"
            "observed_fit_tail_nans = []\n"
            "class ForecastStepOnlyPredictor:\n"
            "    def __init__(self, spec):\n"
            "        self.spec = spec\n"
            "        self.medians = {}\n"
            "    def fit(self, history, future=None):\n"
            "        for col in ('valve_cmd', 'valve_sparse'):\n"
            "            if col in history.columns:\n"
            "                vals = history[col].to_numpy(dtype=np.float64)\n"
            "                fin = vals[np.isfinite(vals)]\n"
            "                self.medians[col] = float(np.median(fin)) if fin.size else 0.0\n"
            "        if isinstance(future, dict) and 'valve_cmd' in future:\n"
            "            arr = np.asarray(future['valve_cmd'], dtype=np.float64)\n"
            "            observed_fit_tail_nans.append(bool(np.all(np.isnan(arr[-1, :]))))\n"
            "    def forecast_step(self, ts, row, future=None):\n"
            "        y_now = float(row.get('biomass_y', 0.0))\n"
            "        if not np.isfinite(y_now):\n"
            "            y_now = 0.0\n"
            "        outs = []\n"
            "        for h in self.spec['horizons']:\n"
            "            delta = 0.0\n"
            "            if future is not None:\n"
            "                for col in ('valve_cmd', 'valve_sparse'):\n"
            "                    if col in future.columns:\n"
            "                        fv = float(future[col].iloc[h - 1])\n"
            "                        pv = float(row.get(col, np.nan))\n"
            "                        anchor = pv if np.isfinite(pv) else self.medians.get(col, 0.0)\n"
            "                        if np.isfinite(fv):\n"
            "                            delta += 0.4 * (fv - anchor)\n"
            "            outs.append(y_now + delta)\n"
            "        return {'biomass_y': outs}\n"
            "res = ecotk.synthetic_smoke(\n"
            "    ForecastStepOnlyPredictor, spec=custom_spec, with_future=True, with_sparse_past=True\n"
            ")\n"
            "print(json.dumps({'res': res, 'tail_nans': observed_fit_tail_nans}))\n"
        )
        if importlib.util.find_spec("pandas") is not None:
            py_exec = sys.executable
        else:
            rt = discover_runtime()
            py_exec = str(rt.python) if (rt is not None and rt.python is not None) else ""
        self.assertTrue(py_exec, "python runtime with pandas required to test synthetic_smoke")
        proc = subprocess.run([py_exec, "-c", script], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = json.loads(proc.stdout)
        res = payload["res"]
        observed_fit_tail_nans = payload["tail_nans"]
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["future_action_responsive"], res)
        self.assertTrue(res["sparse_past_responsive"], res)
        self.assertGreater(res["action_delta_max"], 0.5)
        self.assertGreater(res["sparse_past_delta_max"], 0.5)
        self.assertTrue(observed_fit_tail_nans and all(observed_fit_tail_nans), observed_fit_tail_nans)

    def test_m6_apply_sign_preserving_blend_continuous_at_zero_base_resp(self) -> None:
        with _import_stock_ecotk() as ecotk:
            ref = np.array([10.0, 10.0])
            base = np.array([10.0, 10.0])  # base_resp == 0.0 exactly!
            # Element 0: aux pushes wrong-signed (-5 vs expected_sign=+1); Element 1: aux pushes right-signed (+5)
            aux = np.array([5.0, 15.0])
            out = ecotk.apply_sign_preserving_blend(
                base, aux, 0.5, expected_sign=np.array([1.0, 1.0]), reference_pred=ref
            )
            # Wrong-sign pull MUST clamp back to ref==base (10.0); right-sign pull passes through (12.5)!
            self.assertAlmostEqual(float(out[0]), 10.0, places=6)
            self.assertAlmostEqual(float(out[1]), 12.5, places=6)

    def test_m6_safe_past_series_and_value_segment_length_error_and_barrier_parity(self) -> None:
        with _import_stock_ecotk() as ecotk:
            vals = np.array([10.0, 20.0, np.nan, np.nan, np.nan])
            # Mismatched segment_id length MUST raise ValueError (never silently disable barriers!)
            with self.assertRaises(ValueError):
                ecotk.safe_past_series(vals, segment_id=np.array([0, 0, 0]))
            with self.assertRaises(ValueError):
                ecotk.safe_past_value(vals, segment_id=np.array([0, 0, 0]))

            # Intervening -1 barrier with repeated segment ID 0 on both sides: [0, 0, -1, 0, 0]
            seg = np.array([0, 0, -1, 0, 0], dtype=np.int64)
            for lag_v in (0, 1, 2, 3):
                ser = ecotk.safe_past_series(vals, lag=lag_v, max_fill_age=6, fallback=-99.0, segment_id=seg)
                val = ecotk.safe_past_value(vals, lag=lag_v, max_fill_age=6, fallback=-99.0, segment_id=seg)
                # Must NEVER cross the -1 barrier at index 2 to read 20.0 or 10.0!
                self.assertAlmostEqual(float(ser[-1]), -99.0, places=6)
                self.assertAlmostEqual(float(val), float(ser[-1]), places=6)

    def test_l1_greenhouse_knowledge_control_decoupled_from_stock_ecotk_symbols(self) -> None:
        txt = GREENHOUSE_KNOWLEDGE_CONTROL.read_text(encoding="utf-8")
        # Genuine domain physics principles preserved
        self.assertIn("closed-loop confounding", txt.lower())
        self.assertIn("a(t + h) - a(t + h - season_steps)", txt)
        self.assertIn("past_missing_share", txt)
        # Hardcoded stock ecotk.* API symbol names removed
        for sym in (
            "ecotk.",
            "ProjectedRidge",
            "phase_aligned_control_delta",
            "baseline_anchor_lag",
            "safe_past_series",
            "safe_past_value",
        ):
            self.assertNotIn(sym, txt)


class TestAuditorReviewRegressions(unittest.TestCase):
    def test_h9_stage2_10_line_pivot_with_noop_predictor_comment_and_stage1_prose_only(self) -> None:
        b1 = _make_bench("s.t1@1", dataset="d1")
        inc_naive = {b1.task.id: _ok_report(0.0, forecast_digest="fd_naive")}
        # 10 distinct lines (~820 chars): satisfies COLD_START_PIVOT_MIN_LINES (8) & MIN_CHARS (300)
        # while staying <= TRIVIAL_DOC_SHELL_MAX_LINES_BY_PATH["instructions.md"] (15).
        distill_10 = "\n".join(
            f"- Empirical workflow rule {i}: enforce causal split diagnostics and segment barrier checks step {i}."
            for i in range(1, 11)
        ) + "\n"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Stage 2 + 10-line distillation + 1-line comment in predictor.py -> MUST PASS as cold_start_prose_pivot!
            tools_s2 = _setup_tools(root / "s2", benches=[b1], names=("a",), relay_stage=2)
            tools_s2._incumbent_smoke = inc_naive
            cand_s2 = root / "s2" / "work" / "candidates" / "a"
            (cand_s2 / "instructions.md").write_text(distill_10, encoding="utf-8")
            (cand_s2 / "template" / "predictor.py").write_text(
                (cand_s2 / "template" / "predictor.py").read_text(encoding="utf-8") + "# noop comment\n",
                encoding="utf-8",
            )
            with patch.object(tools_s2, "_judge_template", return_value=inc_naive):
                res_s2 = tools_s2.check_candidate("a")
            self.assertTrue(res_s2["ok"], res_s2)
            self.assertTrue(res_s2.get("cold_start_prose_pivot"), res_s2)

            # Stage 1 + same 10-line distillation + 1-line comment in predictor.py -> BLOCKED with cold_start_prose_only
            tools_s1 = _setup_tools(root / "s1", benches=[b1], names=("a",), relay_stage=1)
            tools_s1._incumbent_smoke = inc_naive
            cand_s1 = root / "s1" / "work" / "candidates" / "a"
            (cand_s1 / "instructions.md").write_text(distill_10, encoding="utf-8")
            (cand_s1 / "template" / "predictor.py").write_text(
                (cand_s1 / "template" / "predictor.py").read_text(encoding="utf-8") + "# noop comment\n",
                encoding="utf-8",
            )
            with patch.object(tools_s1, "_judge_template", return_value=inc_naive):
                res_s1 = tools_s1.check_candidate("a")
            self.assertFalse(res_s1["ok"], res_s1)
            self.assertTrue(res_s1.get("cold_start_prose_only"), res_s1)

            # Stage 2 + trivial 1-line prose + 1-line comment in predictor.py -> STILL BLOCKED (cold_start_prose_only)!
            tools_triv = _setup_tools(root / "triv", benches=[b1], names=("a",), relay_stage=2)
            tools_triv._incumbent_smoke = inc_naive
            cand_t = root / "triv" / "work" / "candidates" / "a"
            (cand_t / "instructions.md").write_text("Hello world\n", encoding="utf-8")
            (cand_t / "template" / "predictor.py").write_text(
                (cand_t / "template" / "predictor.py").read_text(encoding="utf-8") + "# noop comment\n",
                encoding="utf-8",
            )
            with patch.object(tools_triv, "_judge_template", return_value=inc_naive):
                res_triv = tools_triv.check_candidate("a")
            self.assertFalse(res_triv["ok"], res_triv)
            self.assertTrue(res_triv.get("cold_start_prose_only"), res_triv)

    def test_m2_h11_skipped_empty_probe_task_exempted_across_all_verification_paths(self) -> None:
        b_ok = _make_bench("s.ok@1", dataset="d1", with_probes=True, stage_origins=40)
        b_emp = _make_bench("s.emp@1", dataset="d2", with_probes=True, stage_origins=0)
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70)
        valid_probe = {
            "probe_pass_rate": 1.0,
            "active_control_pass_rate": 1.0,
            "probe_passed": True,
            "probe_status": "passed",
            "sample_size": 32,
            "probe_scope": "full",
        }
        empty_rep = {
            "status": "ok",
            "score": None,
            "coverage": 0.0,
            "fit_seconds": 0.1,
            "seconds": 0.1,
            "errors": [],
            "stderr": "",
            "forecast_digest": "fd_emp",
            "stage_origins": 0,
            "cells": [{"target": "y0", "horizon": 1, "eligible": 0, "n": 0, "coverage": 0.0}],
        }
        inc_reps = {
            b_ok.task.id: _ok_report(0.10, forecast_digest="inc_ok", probes=valid_probe, stage_origins=40),
            b_emp.task.id: dict(empty_rep),
        }
        cand_reps = {
            b_ok.task.id: _ok_report(0.25, forecast_digest="cand_ok", probes=valid_probe, stage_origins=40),
            b_emp.task.id: dict(empty_rep),
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _setup_tools(root, benches=[b_ok, b_emp], names=("a",), suite_gates=gates)
            var_dir = root / "work" / "variants" / "v_emp_ok"
            copy_tree(tools.incumbent.root / "template", var_dir)
            (var_dir / "predictor.py").write_text(
                (var_dir / "predictor.py").read_text(encoding="utf-8") + "\nX = 1\n", encoding="utf-8"
            )

            # 1) screen_templates(scope="full"): full_probe_verified=True, zero fail-closed probe blocker!
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reps),
                patch.object(tools, "_judge_template", return_value=cand_reps),
            ):
                out = tools.screen_templates(["v_emp_ok"], scope="full")
            item = out["variants"][0]
            self.assertTrue(item.get("full_probe_verified"), item)
            self.assertFalse(
                any("全套件反事实探针验证未完成" in b for b in (item.get("check_candidate_blockers") or ())),
                item.get("check_candidate_blockers"),
            )

            # 2) _ensure_full_suite_probes_verified + check_candidate + collect()
            reps_copy = {k: dict(v) for k, v in cand_reps.items()}
            with patch.object(
                evolver,
                "run_program_counterfactual_probes",
                side_effect=AssertionError("must not run probes on skipped_empty task"),
            ):
                verif = tools._ensure_full_suite_probes_verified(
                    var_dir, reps_copy, [b_ok, b_emp], cand_tpl_digest="d" * 64
                )
            self.assertTrue(verif["full_suite_verified"], verif)
            self.assertEqual(verif["unverified_tasks"], [])
            self.assertEqual(verif["task_states"][b_emp.task.id], "skipped_empty")
            self.assertEqual(verif["task_states"][b_ok.task.id], "ok")

            cand_a = root / "work" / "candidates" / "a"
            (cand_a / "template" / "predictor.py").write_text(
                (cand_a / "template" / "predictor.py").read_text(encoding="utf-8") + "\nA = 2\n", encoding="utf-8"
            )
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reps),
                patch.object(tools, "_judge_template", return_value=cand_reps),
                patch.object(evolver, "store", side_effect=lambda h: h),
            ):
                chk = tools.check_candidate("a")
                self.assertTrue(chk["ok"], chk.get("problems"))
                self.assertTrue(chk["smoke"].get("full_probe_verified"))
                col = tools.collect()
                self.assertTrue(col[0]["ok"], col[0].get("problems"))

            # 3) _evaluate_probe_template: full_probe_verified=True with empty probe task!
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reps),
                patch.object(tools, "_judge_template", return_value=cand_reps),
            ):
                ev_res = tools._evaluate_probe_template(
                    var_dir, label="artifact:emp_ok", scope="full", run_probes=True, evaluate_blend_gates=False
                )
            self.assertTrue(ev_res.get("full_probe_verified"), ev_res)

    def test_h11_restore_missing_stock_ecotk_upgrades_stale_backtest_when_incumbent_also_stale(self) -> None:
        stale_bt = "def run(*args, **kwargs):\n    return {'score': 0.0}\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="inc")
            (inc.root / "template" / "ecotk" / "backtest.py").write_text(stale_bt, encoding="utf-8")

            # Case A: draft has stale backtest.py AND incumbent has stale backtest.py -> upgraded from stock!
            for preserve in (False, True):
                draft_tpl = root / f"draft_stale_{preserve}" / "template"
                (draft_tpl / "ecotk").mkdir(parents=True)
                (draft_tpl / "predictor.py").write_text("import ecotk\n", encoding="utf-8")
                (draft_tpl / "ecotk" / "backtest.py").write_text(stale_bt, encoding="utf-8")
                upgraded, restored = _restore_missing_stock_ecotk(
                    draft_tpl, incumbent_root=inc.root, preserve_incumbent_backtest=preserve
                )
                self.assertTrue(upgraded)
                self.assertIn("ecotk/backtest.py", restored)
                self.assertIn(
                    "local_fit_end",
                    (draft_tpl / "ecotk" / "backtest.py").read_text(encoding="utf-8"),
                )

            # Case B: draft is missing backtest.py AND incumbent is stale -> restores modern stock backtest.py!
            draft_miss = root / "draft_miss" / "template"
            (draft_miss / "ecotk").mkdir(parents=True)
            (draft_miss / "predictor.py").write_text("import ecotk\n", encoding="utf-8")
            upgraded_m, restored_m = _restore_missing_stock_ecotk(
                draft_miss, incumbent_root=inc.root, preserve_incumbent_backtest=False
            )
            self.assertTrue(upgraded_m)
            self.assertIn("ecotk/backtest.py", restored_m)
            self.assertIn(
                "local_fit_end",
                (draft_miss / "ecotk" / "backtest.py").read_text(encoding="utf-8"),
            )


if __name__ == "__main__":
    unittest.main()
