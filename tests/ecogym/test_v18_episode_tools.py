"""V18 root-cause regression tests for ``src/ecogym/episodes/tools.py``.

Covers forensic findings from the 4 live V17 runs:
1. [P0] ``budget_rescue`` honesty on naive ``<= 0.01`` start + block-count-aware ``pre_fold_regression`` veto
   (Run #1 ``ep:83bf782742ed`` & ``ep:f3ff4ace69d8``).
2. [P2] Inner-loop submission tie-break within ``1e-4`` respecting ``probe_pass_rate`` before ``-n``
   (Run #3 ``ep:a4d5ab20cc92``).
3. [P2] Distinct ``probe_below_required_floor`` verdict/messaging (Run #2 ``ep:72f2125dd794``)
   and deduplicated, task-labelled ``O(T²)`` runtime black-box warnings (Run #2 & Run #4 ``#252``).
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.judge import Limits
from ecogym.episodes.tools import (
    BEST_LOCAL_SELECTION,
    NAIVE_START_PRE_SOFT_FLOOR,
    NON_TRIVIAL_START_SCORE,
    PRE_BLOCK_REF,
    PRE_MAX_LOSS_CAP,
    PRE_SMALL_BLOCK_MAX_SCALE,
    SINGLE_WINDOW_SELECTION,
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    aggregate_runtime_blackbox_warnings,
    apply_probe_non_regression_guard,
    paired_block_se,
    runtime_blackbox_warnings,
    walk_forward_selection,
)
from ecogym.evaluation.harness import Evaluation, StageData
from ecogym.evolution.pareto import build_structural_directives
from ecogym.kernel import clock
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell

from .helpers import synthetic_bench, synthetic_frame


def _make_block_eval(
    block_errors: list[float],
    *,
    stage_name: str = "calibration_uq",
    obs_per_block: int = 8,
    baseline_err: float = 1.0,
    name: str = "prog",
) -> Evaluation:
    """Build a synthetic ``Evaluation`` with exact per-block RMSE ratios (skill = 1 - err / baseline_err)."""

    n_blocks = len(block_errors)
    n_obs = n_blocks * obs_per_block
    blocks = np.repeat(np.arange(n_blocks, dtype=np.int64), obs_per_block)
    times = np.arange(n_obs, dtype=np.int64)
    cells = (Cell("y", 1), Cell("y", 6))
    baseline = np.zeros((len(cells), n_obs), dtype=np.float64)
    observed = np.full((len(cells), n_obs), float(baseline_err), dtype=np.float64)
    predicted = np.empty_like(observed)
    for b_idx, err in enumerate(block_errors):
        sl = slice(b_idx * obs_per_block, (b_idx + 1) * obs_per_block)
        predicted[:, sl] = observed[:, sl] - float(err)
    origins = SimpleNamespace(size=n_obs, time=times, _frame=SimpleNamespace(step="1h"))
    stage = StageData(
        name=stage_name,
        origins=origins,  # type: ignore[arg-type]
        cells=cells,
        observed=observed,
        baseline=baseline,
        blocks=blocks,
        scales=np.ones(len(cells), dtype=np.float64),
        weights=np.ones(len(cells), dtype=np.float64),
    )
    return Evaluation(
        Genome(name, {}),
        stage,
        predicted,
        np.zeros(len(cells), dtype=np.int64),
    )


def _make_tools(
    root: Path,
    *,
    start: dict | None = None,
    deadline_offset: float = 60.0,
    budget_minutes: float = 30.0,
    selection_policy: str = WALK_FORWARD_SELECTION,
    require_probes: bool = False,
    min_probe_pass_rate: float | None = None,
) -> EpisodeTools:
    sub_dir = root / "work" / "submission"
    sub_dir.mkdir(parents=True, exist_ok=True)
    (sub_dir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
    bench = synthetic_bench(frame=synthetic_frame(days=30))
    return EpisodeTools(
        bench=bench,
        root=root,
        runtime=None,  # type: ignore[arg-type]
        limits=Limits(),
        deadline=clock.now() + deadline_offset,
        usage=dict,
        event=lambda *_: None,
        start=start,
        budget_minutes=budget_minutes,
        selection_policy=selection_policy,
        require_probes=require_probes,
        min_probe_pass_rate=min_probe_pass_rate,
    )


class TestV18BudgetRescueAndPreFoldCalibration(unittest.TestCase):
    """Fix 1: Honest budget_rescue on naive ~0.0 start + block-count-calibrated pre_fold veto."""

    def test_budget_rescue_never_claims_nonzero_fallback_on_naive_seed_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Naive 0.0 seed start (Run #1 ep:83bf782742ed): must NOT lie "不会记 0 分"
            tools_zero = _make_tools(
                root,
                start={"healthy": True, "local": {"score": 0.0}},
                deadline_offset=54.0,  # 0.9 min left
            )
            notice_zero = tools_zero._pacing_notice()
            self.assertIsNotNone(notice_zero)
            assert notice_zero is not None
            self.assertNotIn("不会记 0 分", notice_zero)
            self.assertNotIn("切勿额外调用 submit", notice_zero)
            self.assertIn("0 分", notice_zero)
            self.assertIn("walk_forward", notice_zero)
            self.assertIn("submit", notice_zero)
            self.assertFalse(tools_zero._has_nontrivial_start())

            # 2) Boundary start_local_score == 0.01 and negative start (-0.1296) also treated as naive
            for low_score in (NON_TRIVIAL_START_SCORE, -0.1296):
                tools_low = _make_tools(
                    root,
                    start={"healthy": True, "local": {"score": low_score}},
                    deadline_offset=60.0,
                )
                msg = tools_low._pacing_notice()
                assert msg is not None
                self.assertNotIn("不会记 0 分", msg, f"low_score={low_score}")
                self.assertFalse(tools_low._has_nontrivial_start())

            # 3) Genuine non-trivial start (> 0.01) retains "不会记 0 分" safety messaging
            tools_strong = _make_tools(
                root,
                start={"healthy": True, "local": {"score": 0.24}},
                deadline_offset=60.0,
            )
            msg_strong = tools_strong._pacing_notice()
            assert msg_strong is not None
            self.assertIn("不会记 0 分", msg_strong)
            self.assertIn("+0.2400", msg_strong)
            self.assertTrue(tools_strong._has_nontrivial_start())

            # 4) Custom rescue.md hook also never gets lying "不会记 0 分" anchor on naive 0.0 start
            hooks_dir = root / "harness" / "hooks"
            hooks_dir.mkdir(parents=True, exist_ok=True)
            (hooks_dir / "rescue.md").write_text("自定义救援步骤。", encoding="utf-8")

            msg_hook_zero = tools_zero._pacing_notice()
            assert msg_hook_zero is not None
            self.assertNotIn("不会记 0 分", msg_hook_zero)
            self.assertIn("接近 0 分", msg_hook_zero)
            self.assertIn("自定义救援步骤", msg_hook_zero)

            msg_hook_strong = tools_strong._pacing_notice()
            assert msg_hook_strong is not None
            self.assertIn("不会记 0 分", msg_hook_strong)
            self.assertIn("自定义救援步骤", msg_hook_strong)

            # 5) Unhealthy / missing start keeps "无有效起始模板保底"
            (hooks_dir / "rescue.md").unlink()
            tools_missing = _make_tools(root, start={"healthy": False, "local": {"score": 0.30}}, deadline_offset=60.0)
            msg_missing = tools_missing._pacing_notice()
            assert msg_missing is not None
            self.assertIn("无有效起始模板保底", msg_missing)

    def test_pre_fold_block_count_calibration_rescues_small_n_and_protects_well_powered(self) -> None:
        # Compare n=7 (small greenhouse fold) vs n=36 (well-powered fold) with non-trivial moderate start=0.10
        # (< STRONG_TEMPLATE_SCORE_FLOOR=0.15), similar se_pre (~0.014) and pre_delta (~ -0.018):
        # - On n=7: scale = min(2.0, sqrt(30/7)) = 2.0 -> eff_pre_z = 1.80 -> pre_floor = -0.025 -> PASSES!
        # - On n=36: scale = 1.0 -> eff_pre_z = 0.90 -> pre_floor ~= -0.0126 -> BLOCKED!
        start_score = 0.10
        base_err = 1.0 - start_score  # 0.90 -> skill = 0.10

        # Build 7-block pre-fold with autocorrelated block regimes giving pre_delta ~= -0.018 and se_pre ~= 0.015
        pre_errs_7 = [0.87, 0.87, 0.96, 0.96, 0.885, 0.95, 0.925]
        s_uq_7 = _make_block_eval([base_err] * 7, stage_name="calibration_uq")
        c_uq_7 = _make_block_eval([base_err - 0.12] * 7, stage_name="calibration_uq")
        s_pre_7 = _make_block_eval([base_err] * 7, stage_name="calibration_pre")
        c_pre_7 = _make_block_eval(pre_errs_7, stage_name="calibration_pre")
        se_7 = paired_block_se(c_pre_7, s_pre_7)
        pre_delta_7 = c_pre_7.score() - s_pre_7.score()
        assert se_7 is not None
        self.assertLess(pre_delta_7, -0.014)
        self.assertGreater(pre_delta_7, -0.024)
        self.assertLess(pre_delta_7, -0.90 * se_7)  # Old unscaled SE_PRE_Z=0.90 would have rejected!

        res_7 = walk_forward_selection(c_uq_7, s_uq_7, candidate_pre=c_pre_7, start_pre=s_pre_7, unique_evals=1)
        self.assertTrue(res_7["passed"], res_7)
        self.assertTrue(res_7.get("pre_noise_tolerated"))
        self.assertAlmostEqual(res_7["pre_block_scale"], PRE_SMALL_BLOCK_MAX_SCALE, places=4)
        self.assertGreaterEqual(res_7["effective_pre_floor"], -PRE_MAX_LOSS_CAP - 1e-9)

        # V31 Pillar 3 strong-template guard: at start=0.20, SE-calibrated pre_floor = max(-0.015, -0.75*se_pre)
        # still blocks the -0.018 dip cleanly!
        s_uq_s = _make_block_eval([0.80] * 7, stage_name="calibration_uq")
        c_uq_s = _make_block_eval([0.68] * 7, stage_name="calibration_uq")
        s_pre_s = _make_block_eval([0.80] * 7, stage_name="calibration_pre")
        c_pre_s = _make_block_eval([0.77, 0.77, 0.86, 0.86, 0.785, 0.85, 0.825], stage_name="calibration_pre")
        res_strong = walk_forward_selection(c_uq_s, s_uq_s, candidate_pre=c_pre_s, start_pre=s_pre_s, unique_evals=1)
        self.assertFalse(res_strong["passed"], res_strong)
        self.assertEqual(res_strong["reason"], "pre_fold_regression")
        self.assertGreaterEqual(res_strong["effective_pre_floor"], -0.015 - 1e-9)
        self.assertLess(res_strong["effective_pre_floor"], 0.0)

        # Now build well-powered n=36 with similar pre_delta (~ -0.018) and se_pre (~0.014):
        # Block-level waves of length 3 give moving-block SE ~= 0.014 while n=36 >= PRE_BLOCK_REF=30.
        pattern_36 = ([0.83] * 3 + [1.00] * 3) * 6
        s_uq_36 = _make_block_eval([base_err] * 36, stage_name="calibration_uq")
        c_uq_36 = _make_block_eval([base_err - 0.12] * 36, stage_name="calibration_uq")
        s_pre_36 = _make_block_eval([base_err] * 36, stage_name="calibration_pre")
        c_pre_36 = _make_block_eval(pattern_36, stage_name="calibration_pre")
        se_36 = paired_block_se(c_pre_36, s_pre_36)
        pre_delta_36 = c_pre_36.score() - s_pre_36.score()
        assert se_36 is not None
        self.assertLess(pre_delta_36, -0.90 * se_36)

        res_36 = walk_forward_selection(c_uq_36, s_uq_36, candidate_pre=c_pre_36, start_pre=s_pre_36, unique_evals=1)
        self.assertAlmostEqual(res_36["pre_block_scale"], 1.0, places=4)
        self.assertFalse(res_36["passed"], res_36)
        self.assertEqual(res_36["reason"], "pre_fold_regression")

        # Monotonic check: n=15 scales strictly between n=7 (2.0) and n=36 (1.0)
        s_uq_15 = _make_block_eval([base_err] * 15, stage_name="calibration_uq")
        c_uq_15 = _make_block_eval([base_err - 0.10] * 15, stage_name="calibration_uq")
        s_pre_15 = _make_block_eval([base_err] * 15, stage_name="calibration_pre")
        c_pre_15 = _make_block_eval([base_err - 0.05] * 15, stage_name="calibration_pre")
        res_15 = walk_forward_selection(c_uq_15, s_uq_15, candidate_pre=c_pre_15, start_pre=s_pre_15, unique_evals=1)
        self.assertAlmostEqual(res_15["pre_block_scale"], (PRE_BLOCK_REF / 15.0) ** 0.5, places=4)
        self.assertGreater(res_7["pre_block_scale"], res_15["pre_block_scale"])
        self.assertGreater(res_15["pre_block_scale"], res_36["pre_block_scale"])

    def test_forensic_replay_run1_ep_83bf782742ed_and_naive_start_guardrails(self) -> None:
        # Exact Run #1 ep:83bf782742ed setup: start=0.0, pre_start=0.0, eligible_blocks=7
        s_uq = _make_block_eval([1.0] * 7, stage_name="calibration_uq")
        s_pre = _make_block_eval([1.0] * 7, stage_name="calibration_pre")
        c_uq_good = _make_block_eval([0.865] * 7, stage_name="calibration_uq")  # +0.135 uq score
        # Tiny pre_fold dip (~ -0.018), even with small SE (zero/tiny block variance)
        c_pre_blip = _make_block_eval([1.018] * 7, stage_name="calibration_pre")
        # Deep pre_fold regression (~ -0.058 like eval[1])
        c_pre_deep = _make_block_eval([1.058] * 7, stage_name="calibration_pre")

        probes_pass = {"status": "passed", "evaluated": 5, "passed": 5, "pass_rate": 1.0, "all_passed": True}
        probes_fail = {"status": "failed", "evaluated": 5, "passed": 2, "pass_rate": 0.4, "all_passed": False}
        start_probes = {"status": "failed", "evaluated": 5, "passed": 1, "pass_rate": 0.2, "all_passed": False}

        # 1) Strong positive WF (+0.0585) + 5/5 probes + tiny -0.018 pre blip on naive 0.0 start -> PASSES!
        res_pass = walk_forward_selection(
            c_uq_good,
            s_uq,
            candidate_pre=c_pre_blip,
            start_pre=s_pre,
            candidate_probes=probes_pass,
            start_probes=start_probes,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertTrue(res_pass["passed"], res_pass)
        self.assertTrue(res_pass.get("pre_noise_tolerated"))
        self.assertTrue(res_pass.get("naive_start_pre_relaxed"))
        self.assertAlmostEqual(res_pass["effective_pre_floor"], NAIVE_START_PRE_SOFT_FLOOR, places=6)

        # 2) Same candidate when probes FAIL (2/5 = 40% < 50% floor) -> BLOCKED!
        res_bad_probe = walk_forward_selection(
            c_uq_good,
            s_uq,
            candidate_pre=c_pre_blip,
            start_pre=s_pre,
            candidate_probes=probes_fail,
            start_probes=start_probes,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_bad_probe["passed"], res_bad_probe)
        self.assertEqual(res_bad_probe["reason"], "pre_fold_regression")

        # 3) Under V27 baseline-aware composite floor, strong +0.135 uq / 5/5 probes with moderate -0.055 pre
        #    replaces broken 0.0 / 20%-probe naive start, while catastrophic pre collapse (< -0.50) STILL blocks!
        res_mod = walk_forward_selection(
            c_uq_good,
            s_uq,
            candidate_pre=c_pre_deep,
            start_pre=s_pre,
            candidate_probes=probes_pass,
            start_probes=start_probes,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertTrue(res_mod["passed"], res_mod)
        self.assertTrue(res_mod.get("naive_start_composite_relaxed"), res_mod)

        c_pre_cat = _make_block_eval([1.0 / 0.45] * 7, stage_name="calibration_pre")  # pre_score = -0.55 < -0.50
        res_cat = walk_forward_selection(
            c_uq_good,
            s_uq,
            candidate_pre=c_pre_cat,
            start_pre=s_pre,
            candidate_probes=probes_pass,
            start_probes=start_probes,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_cat["passed"], res_cat)
        self.assertEqual(res_cat["reason"], "pre_fold_regression")

        # 4) Non-naive pre_start (+0.20) with uq_start=0.0 does NOT trigger naive relaxation!
        s_pre_strong = _make_block_eval([0.80] * 7, stage_name="calibration_pre")
        c_pre_strong_dip = _make_block_eval([0.818] * 7, stage_name="calibration_pre")
        res_mixed = walk_forward_selection(
            c_uq_good,
            s_uq,
            candidate_pre=c_pre_strong_dip,
            start_pre=s_pre_strong,
            candidate_probes=probes_pass,
            start_probes=start_probes,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_mixed["passed"], res_mixed)
        self.assertEqual(res_mixed["reason"], "pre_fold_regression")

        # 5) Genuine well-powered regression on strong start (Run #1 ep:f3ff4ace69d8: start=0.164, n=64, pre=-0.066)
        s_uq_64 = _make_block_eval([0.836] * 64, stage_name="calibration_uq")
        c_uq_64 = _make_block_eval([0.761] * 64, stage_name="calibration_uq")
        s_pre_64 = _make_block_eval([0.832] * 64, stage_name="calibration_pre")
        c_pre_64 = _make_block_eval([0.898] * 64, stage_name="calibration_pre")
        res_mc = walk_forward_selection(c_uq_64, s_uq_64, candidate_pre=c_pre_64, start_pre=s_pre_64)
        self.assertFalse(res_mc["passed"], res_mc)
        self.assertEqual(res_mc["reason"], "pre_fold_regression")
        self.assertAlmostEqual(res_mc["pre_block_scale"], 1.0, places=4)

        # 6) End-to-end EpisodeTools._selection + _apply_local_probe_guard on naive 0.0 start (n=7, pre=-0.018):
        #    5/5 probes passes; 2/5 probes is blocked with probe_below_required_floor.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(
                root,
                start={
                    "healthy": True,
                    "digest": "start_seed",
                    "local": {"score": 0.0},
                    "evaluation": s_uq,
                    "pre_evaluation": s_pre,
                    "probes": start_probes,
                },
                require_probes=True,
                min_probe_pass_rate=0.70,
            )
            uq_rep = {"status": "ok", "origins": 56, "coverage": 1.0, "score": c_uq_good.score()}
            pre_rep = {"status": "ok", "origins": 56, "coverage": 1.0, "score": c_pre_blip.score()}
            with (
                patch("ecogym.episodes.tools.calibration_pre_stage", return_value=((0, 56), s_pre.stage)),
                patch.object(tools, "_judge_stage", return_value=(pre_rep, c_pre_blip, False)),
            ):
                accepted, sel = tools._selection(
                    uq_rep,
                    c_uq_good,
                    uq_rep,
                    program=root / "work" / "submission",
                    digest="cand_dig",
                    unique_evals=1,
                )
            self.assertTrue(accepted)
            self.assertTrue(sel["passed"], sel)
            sel_ok, _ = tools._apply_local_probe_guard(sel, probes_pass, accepted=True)
            self.assertTrue(sel_ok["passed"], sel_ok)
            # V26 floor-inversion fix: strict double improvement (1/5=20% -> 2/5=40%) passes without reverting to 20%
            sel_imp, _ = tools._apply_local_probe_guard(sel, probes_fail, accepted=True)
            self.assertTrue(sel_imp["passed"], sel_imp)
            # Flat non-improving probe below 50% floor (20% -> 20%) is still blocked with probe_below_required_floor
            probes_flat = {"status": "failed", "evaluated": 5, "passed": 1, "pass_rate": 0.20, "all_passed": False}
            sel_bad, _ = tools._apply_local_probe_guard(sel, probes_flat, accepted=True)
            self.assertFalse(sel_bad["passed"], sel_bad)
            self.assertEqual(sel_bad["reason"], "probe_below_required_floor")


class TestV18SubmissionTieBreakRespectsProbes(unittest.TestCase):
    """Fix 2: Inner-loop submission selection breaks 1e-4 ties by probe_pass_rate before -n."""

    def _sub(
        self,
        n: int,
        wf_score: float,
        cand_score: float,
        *,
        sel_pr: float | None = None,
        probes_pr: float | None = None,
    ) -> dict:
        sel: dict = {
            "policy": WALK_FORWARD_SELECTION,
            "passed": True,
            "reason": "passed",
            "walk_forward_score": wf_score,
            "candidate_score": cand_score,
        }
        if sel_pr is not None:
            sel["probe_pass_rate"] = sel_pr
        rec: dict = {
            "n": n,
            "accepted": True,
            "local": {"score": cand_score},
            "local_selection": sel,
        }
        if probes_pr is not None:
            rec["probes"] = {
                "status": "passed" if probes_pr >= 1.0 else "failed",
                "evaluated": 16,
                "passed": round(probes_pr * 16),
                "pass_rate": probes_pr,
            }
        return rec

    def test_forensic_replay_run3_ep_a4d5ab20cc92_prefers_16_of_16_probes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(Path(tmp), selection_policy=WALK_FORWARD_SELECTION)
            s2 = self._sub(2, 0.224025, 0.3038, sel_pr=0.6875, probes_pr=0.6875)
            s4 = self._sub(4, 0.224025, 0.3038, sel_pr=1.0, probes_pr=1.0)
            tools.submissions.extend([s2, s4])
            winner = tools.final()
            self.assertIs(winner, s4)
            self.assertGreater(tools._rank_key(s4), tools._rank_key(s2))

    def test_near_tie_within_1e4_prefers_probes_across_rounding_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(Path(tmp), selection_policy=WALK_FORWARD_SELECTION)
            # Diff is 2e-5 <= 1e-4, straddling the 0.30385 rounding boundary
            s2 = self._sub(2, 0.30386, 0.30386, probes_pr=0.6875)
            s4 = self._sub(4, 0.30384, 0.30384, probes_pr=1.0)
            tools.submissions.extend([s2, s4])
            self.assertIs(tools.final(), s4)
            self.assertGreater(tools._rank_key(s4), tools._rank_key(s2))

    def test_genuine_score_gain_above_1e4_beats_probe_tie_break(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(Path(tmp), selection_policy=WALK_FORWARD_SELECTION)
            s2 = self._sub(2, 0.3038, 0.3038, sel_pr=1.0)
            s4 = self._sub(4, 0.3045, 0.3045, sel_pr=0.875)
            tools.submissions.extend([s2, s4])
            self.assertIs(tools.final(), s4)
            self.assertGreater(tools._rank_key(s4), tools._rank_key(s2))

    def test_exact_tie_on_score_and_probes_falls_back_to_earliest_n(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(Path(tmp), selection_policy=WALK_FORWARD_SELECTION)
            s2 = self._sub(2, 0.3038, 0.3038, sel_pr=1.0)
            s4 = self._sub(4, 0.3038, 0.3038, sel_pr=1.0)
            tools.submissions.extend([s2, s4])
            self.assertIs(tools.final(), s2)
            self.assertGreater(tools._rank_key(s2), tools._rank_key(s4))

    def test_equal_probes_prefers_higher_exact_score_within_1e4(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(Path(tmp), selection_policy=WALK_FORWARD_SELECTION)
            s1 = self._sub(1, 0.30380, 0.30380, sel_pr=1.0)
            s2 = self._sub(2, 0.30386, 0.30386, sel_pr=1.0)
            tools.submissions.extend([s1, s2])
            self.assertIs(tools.final(), s2)

    def test_best_local_and_single_window_policies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools_best = _make_tools(Path(tmp), selection_policy=BEST_LOCAL_SELECTION)
            b1 = self._sub(1, 0.25, 0.25, probes_pr=0.625)
            b2 = self._sub(2, 0.25, 0.24995, probes_pr=1.0)
            tools_best.submissions.extend([b1, b2])
            self.assertIs(tools_best.final(), b2)

            tools_sw = _make_tools(Path(tmp), selection_policy=SINGLE_WINDOW_SELECTION)
            sw1 = self._sub(1, 0.30, 0.30, probes_pr=1.0)
            sw2 = self._sub(2, 0.20, 0.20, probes_pr=0.5)
            tools_sw.submissions.extend([sw1, sw2])
            self.assertIs(tools_sw.final(), sw2)

    def test_cand_score_nontie_and_submit_verdict_on_probe_upgrade(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # When wf_score ties within 1e-4 but candidate_score differs by > 1e-4, higher cand_score wins
            tools = _make_tools(root, selection_policy=WALK_FORWARD_SELECTION)
            a = self._sub(1, 0.2500, 0.3200, sel_pr=0.75)
            b = self._sub(2, 0.2500, 0.3000, sel_pr=1.0)
            tools.submissions.extend([a, b])
            self.assertIs(tools.final(), a)

            # End-to-end submit() verdict reflects S#4 beating S#2 on probes at tied score
            tools2 = _make_tools(
                root,
                start={"healthy": True, "local": {"score": 0.0}},
                selection_policy=WALK_FORWARD_SELECTION,
            )
            fake_sum = {
                "status": "ok",
                "score": 0.3038,
                "interval": [0.25, 0.35],
                "coverage": 1.0,
                "cells": {},
                "fit_seconds": 0.1,
                "seconds": 0.2,
                "errors": [],
                "stderr_tail": "",
            }
            sel_s2 = {
                "policy": WALK_FORWARD_SELECTION,
                "passed": True,
                "reason": "passed",
                "walk_forward_score": 0.224025,
                "candidate_score": 0.3038,
                "probe_pass_rate": 0.6875,
            }
            sel_s4 = {
                **sel_s2,
                "probe_pass_rate": 1.0,
            }
            with (
                patch.object(
                    tools2,
                    "_run_local",
                    side_effect=[
                        (2, "dig_s2", root / "work" / "submission", fake_sum, True, dict(sel_s2)),
                        (4, "dig_s4", root / "work" / "submission", fake_sum, True, dict(sel_s4)),
                    ],
                ),
                patch.object(tools2, "_audit_submission", return_value=([], None)),
            ):
                r2 = tools2.submit("S#2 with 11/16 probes")
                r4 = tools2.submit("S#4 with 16/16 probes")
            self.assertTrue(r2["replaces_start"])
            self.assertTrue(r4["replaces_start"])
            self.assertEqual(tools2.final()["n"], 4)  # type: ignore[index]
            self.assertIn("现在评分用这次提交", r4["verdict"])
            self.assertNotIn("已有本地成绩更好的提交", r4["verdict"])


class TestV18ProbeFloorVerdictAndDeduplicatedO2Warnings(unittest.TestCase):
    """Fix 3: Accurate local probe floor verdict + deduplicated task-labelled O(T²) warnings."""

    def test_forensic_replay_run2_ep_72f2125dd794_probe_below_required_floor(self) -> None:
        sel = {"policy": WALK_FORWARD_SELECTION, "passed": True, "reason": "passed", "candidate_score": 0.1035}
        start_p = {"status": "failed", "evaluated": 3, "passed": 1, "pass_rate": 0.3333, "all_passed": False}
        cand_same = {"status": "failed", "evaluated": 3, "passed": 1, "pass_rate": 0.3333, "all_passed": False}

        # 1) 33.3% -> 33.3% vs req=50.0% emits probe_below_required_floor, NOT probe_regression_above_cap
        updated, warn = apply_probe_non_regression_guard(
            sel, cand_same, start_p, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertFalse(updated["passed"])
        self.assertEqual(updated["reason"], "probe_below_required_floor")
        self.assertAlmostEqual(updated["required_probe_pass_rate"], 0.5, places=4)
        assert warn is not None
        self.assertIn("未达到最低要求", warn)
        self.assertIn("33.3%", warn)
        self.assertIn("50.0%", warn)
        self.assertNotIn("大幅退步", warn)

        # 2) V26 floor-inversion fix: strict double improvement (20% -> 40%) with zero probe errors passes
        #    so a strictly better candidate is never reverted to a worse 20% start; flat 20% -> 20% still blocks.
        start_20 = {"status": "failed", "evaluated": 5, "passed": 1, "pass_rate": 0.20, "all_passed": False}
        cand_40 = {"status": "failed", "evaluated": 5, "passed": 2, "pass_rate": 0.40, "all_passed": False}
        upd_imp, _ = apply_probe_non_regression_guard(
            sel, cand_40, start_20, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertTrue(upd_imp["passed"])
        self.assertAlmostEqual(upd_imp["required_probe_pass_rate"], 0.20, places=4)
        cand_20_flat = {"status": "failed", "evaluated": 5, "passed": 1, "pass_rate": 0.20, "all_passed": False}
        upd_flat, _ = apply_probe_non_regression_guard(
            sel, cand_20_flat, start_20, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertFalse(upd_flat["passed"])
        self.assertEqual(upd_flat["reason"], "probe_below_required_floor")

        # 3) Genuine regression (100% -> 50%, drop 50% > 15% cap, below local_cap 60%)
        #    STILL emits probe_regression_above_cap!
        start_100 = {"status": "passed", "evaluated": 10, "passed": 10, "pass_rate": 1.0, "all_passed": True}
        cand_50 = {"status": "failed", "evaluated": 10, "passed": 5, "pass_rate": 0.50, "all_passed": False}
        upd_reg, _ = apply_probe_non_regression_guard(
            sel, cand_50, start_100, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertFalse(upd_reg["passed"])
        self.assertEqual(upd_reg["reason"], "probe_regression_above_cap")

        # 4) submit() formats accurate Chinese verdict for probe_below_required_floor
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(
                root,
                start={"healthy": True, "local": {"score": 0.0}, "probes": start_p},
                require_probes=True,
                min_probe_pass_rate=0.70,
            )
            fake_summary = {
                "status": "ok",
                "score": 0.1035,
                "interval": [0.05, 0.15],
                "coverage": 1.0,
                "cells": {},
                "fit_seconds": 0.1,
                "seconds": 0.2,
                "errors": [],
                "stderr_tail": "",
            }
            with (
                patch.object(
                    tools,
                    "_run_local",
                    return_value=(1, "cand_dig", root / "work" / "submission", fake_summary, True, dict(sel)),
                ),
                patch.object(tools, "_run_local_probes", return_value=cand_same),
                patch.object(tools, "_audit_submission", return_value=([], None)),
            ):
                res = tools.submit("first attempt")
            self.assertFalse(res["replaces_start"])
            self.assertEqual(res["local_selection"]["reason"], "probe_below_required_floor")
            self.assertIn("本地反事实探针未达到最低要求（33.3% < 50.0%）", res["verdict"])
            self.assertNotIn("大幅退步", res["verdict"])

    def test_runtime_blackbox_warnings_task_labelled_and_deduplicated_across_tasks(self) -> None:
        # 1) Single-task warning with explicit task_id OR summary["task_id"] labels task & keeps O(T²) token
        w_single = runtime_blackbox_warnings(
            {"quadratic_probe": {"is_quadratic": True, "ms_short": 1.25, "ms_long": 9.5, "ratio": 7.6}},
            task_id="gh.tom@1",
        )
        self.assertEqual(len(w_single), 1)
        self.assertIn("gh.tom@1", w_single[0])
        self.assertIn("O(T²)", w_single[0])
        self.assertIn("7.60×", w_single[0])

        w_from_dict = runtime_blackbox_warnings(
            {
                "task_id": "gh.cuc@1",
                "quadratic_probe": {"is_quadratic": True, "ms_short": 1.0, "ms_long": 5.0, "ratio": 5.0},
            }
        )
        self.assertEqual(len(w_from_dict), 1)
        self.assertIn("gh.cuc@1", w_from_dict[0])

        # 2) Multi-task reports (Run #4 #252: 3 tasks; Run #2: 8 tasks) deduplicate to 1 task-labelled O(T²) warning!
        reports = {
            "mc.b1@2": {
                "quadratic_probe": {"is_quadratic": True, "ms_short": 1.1, "ms_long": 5.5, "ratio": 5.0},
                "tabular_calls": 40,
                "stage_steps": 10,
                "target_count": 2,
            },
            "mc.b2@2": {
                "quadratic_probe": {"is_quadratic": True, "ms_short": 1.5, "ms_long": 13.05, "ratio": 8.7},
                "tabular_calls": 50,
                "stage_steps": 10,
                "target_count": 2,
                "tsfm_dropoff": True,
                "tsfm_first_step_calls": 3,
                "future_sensitivity": {"checked": True, "future_ignored": True},
            },
            "mc.b2_ood@2": {
                "quadratic_probe": {"is_quadratic": True, "ms_short": 1.2, "ms_long": 7.8, "ratio": 6.5},
                "tsfm_dropoff": True,
                "tsfm_first_step_calls": 2,
                "future_sensitivity": {"checked": True, "future_ignored": True},
            },
            "mc.b1_ood@2": {
                "quadratic_probe": {"is_quadratic": False, "ms_short": 1.0, "ms_long": 1.4, "ratio": 1.4},
            },
        }
        agg = aggregate_runtime_blackbox_warnings(reports)
        o2_warns = [w for w in agg if "O(T²)" in w]
        tab_warns = [w for w in agg if "表格推理未批量化" in w]
        tsfm_warns = [w for w in agg if "TSFM 预热后中断" in w]
        fut_warns = [w for w in agg if "已知未来特征未使用" in w]

        self.assertEqual(len(o2_warns), 1, agg)
        self.assertIn("影响 3 个任务", o2_warns[0])
        self.assertIn("mc.b2@2", o2_warns[0])
        self.assertIn("mc.b2_ood@2", o2_warns[0])
        self.assertIn("mc.b1@2", o2_warns[0])
        self.assertNotIn("mc.b1_ood@2", o2_warns[0])
        # Worst ratio (mc.b2@2 8.70x) listed first
        self.assertLess(o2_warns[0].index("mc.b2@2"), o2_warns[0].index("mc.b1@2"))

        self.assertEqual(len(tab_warns), 1, agg)
        self.assertIn("mc.b1@2", tab_warns[0])
        self.assertIn("mc.b2@2", tab_warns[0])

        self.assertEqual(len(tsfm_warns), 1, agg)
        self.assertIn("mc.b2@2", tsfm_warns[0])
        self.assertIn("mc.b2_ood@2", tsfm_warns[0])

        self.assertEqual(len(fut_warns), 1, agg)
        self.assertIn("mc.b2@2", fut_warns[0])
        self.assertIn("mc.b2_ood@2", fut_warns[0])

        # Compatible with downstream pareto.build_structural_directives
        directives = build_structural_directives(agg)
        self.assertTrue(any("推理提速" in d for d in directives), directives)
        self.assertTrue(any("表格推理批量化" in d for d in directives), directives)
        self.assertTrue(any("TSFM" in d for d in directives), directives)
        self.assertTrue(any("已知未来" in d for d in directives), directives)

        # include_future_sensitivity=False omits future_ignored warnings
        agg_no_fut = aggregate_runtime_blackbox_warnings(reports, include_future_sensitivity=False)
        self.assertFalse(any("已知未来特征未使用" in w for w in agg_no_fut))

        # 2b) >8 affected tasks (10 tasks) collapses to 1 warning with "等共 10 个任务"
        many_reports = {
            f"t{i}@1": {
                "quadratic_probe": {"is_quadratic": True, "ms_short": 1.0, "ms_long": 4.5 + i, "ratio": 4.5 + i}
            }
            for i in range(10)
        }
        agg_many = aggregate_runtime_blackbox_warnings(many_reports)
        self.assertEqual(len(agg_many), 1)
        self.assertIn("影响 10 个任务", agg_many[0])
        self.assertIn("等共 10 个任务", agg_many[0])
        self.assertIn("t9@1", agg_many[0])

        # 3) _audit_submission passes task_id from bench.task.id
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(Path(tmp))
            tools.bench = SimpleNamespace(task=SimpleNamespace(id="custom.task@1"))  # type: ignore[assignment]
            warns, err = tools._audit_submission(
                Path(tmp) / "work" / "submission",
                "d1",
                {
                    "status": "ok",
                    "score": 0.2,
                    "cells": {},
                    "quadratic_probe": {"is_quadratic": True, "ms_short": 1.0, "ms_long": 6.0, "ratio": 6.0},
                },
                {"passed": True, "delta": 0.05},
            )
            self.assertIsNone(err)
            self.assertTrue(any("custom.task@1" in w and "O(T²)" in w for w in warns), warns)


if __name__ == "__main__":
    unittest.main()
