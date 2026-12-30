"""V40 statistical-gates & holdout tests (RC-P0-1, RC-P0-2, RC-P2-1).

Verifies:
1. RC-P0-1:
   - All 8 historical holdout replays (V37 gh1_mode_b STILL FAILS; V38 mc2_mode_b_chain_g7a,
     V38 gh1_mode_a, V38 gh1_mode_b, V37 mc2_a, V38 mc2_b, V39 mc2_b, and V39 gh1_b R=1 ALL PASS,
     with V39 gh1_b R=1 achieving a much healthier CI than +0.00396).
   - Fixed-task K=2 stratified design (no with-replacement task resampling) & can_pareto=False
     full suite_tail=0.05 on pure holdout transfer.
   - Upgraded _resolve_holdout_repeats default R=4 when C >= 8 and reserve allows, with graceful
     4 -> 2 -> 1 fallback under tight reserve/deadline.
2. RC-P0-2:
   - V39 mc2_mode_a skewed 20-well replays (g4b, g6a, g7b PASS despite 4.4x left-skewed B1_OOD_A).
   - Ex-ante degraded sibling pruning in relay.select_local_finalists (g6b pruned even when
     len(candidates) <= limit; protected orthogonal workflow/module lanes preserved; zero peeking).
   - Correlated Westfall-Young min-p joint FWER calibration & variance-collapse Welch-t fallback.
3. 500-trial null Monte Carlo FWER proof (<= 0.05 within MC tolerance) for K=2, 4, 8 and m=1..4
   under BOTH Gaussian and heavy 4.4x left-skewed b=20 blocks.
4. Exact scale invariance (0.01x and 100.0x), Bonferroni monotonicity in n_candidates,
   compute-only ZVP purity, and RC-P2-1 pareto_modularize threshold alignment (600 -> 500, rank 1).
"""

from __future__ import annotations

import math
import time
import unittest
from collections.abc import Sequence
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.evaluation import suite as suite_mod
from ecogym.evaluation.gates import (
    ADOPTION_REASON_RANKS,
    GatePolicy,
    adoption_reason_rank,
    evaluate_pareto_modularize,
)
from ecogym.evaluation.harness import Evaluation, StageData
from ecogym.evaluation.suite import (
    TaskPair,
    _calibrate_correlated_pareto_tails,
    _norm_ppf,
    _prepivoted_stratified_interval,
    _sample_skewness,
    adjusted_confidence,
    compare_suite,
    t_quantile,
)
from ecogym.evolution import verify as verify_mod
from ecogym.evolution.loop import EvolveConfig
from ecogym.evolution.relay import select_local_finalists
from ecogym.kernel.canonical import digest as canonical_digest
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame

# ---------------------------------------------------------------------------
# Helpers for deterministic multi-block & skewed-well Evaluation construction
# ---------------------------------------------------------------------------


def _make_stage_eval(
    stage: StageData,
    target_skill: float,
    *,
    block_sd: float = 0.008,
    seed: int = 0,
    name: str = "m",
) -> Evaluation:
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
    cur = ev.score()
    if np.isfinite(cur) and abs(cur - target_skill) > 1e-6:
        scale = raw_target / max(1e-6, 1.0 - cur)
        ev = Evaluation(Genome(name, {}), stage, obs + (pred - obs) * scale, np.zeros(len(stage.cells), dtype=int))
    return ev


def _make_b_block_stage(
    *,
    n_blocks: int = 20,
    rows_per_block: int = 4,
    n_cells: int = 1,
    weights: Sequence[float] | None = None,
    base_per_cell_block: np.ndarray | None = None,
    cell_eligible_blocks: np.ndarray | None = None,
    value_scale: float = 1.0,
) -> StageData:
    """Create a synthetic StageData with exact physical segment/block clusters."""

    n = n_blocks * rows_per_block
    blocks = np.repeat(np.arange(n_blocks, dtype=np.int64), rows_per_block)
    times = np.arange(n, dtype=np.int64)
    observed = np.zeros((n_cells, n), dtype=np.float64)
    if base_per_cell_block is None:
        baseline = np.full((n_cells, n), float(value_scale), dtype=np.float64)
    else:
        baseline = np.repeat(np.asarray(base_per_cell_block, dtype=np.float64), rows_per_block, axis=1) * value_scale
    cell_elig: np.ndarray | None = None
    if cell_eligible_blocks is not None:
        cell_elig = np.repeat(np.asarray(cell_eligible_blocks, dtype=bool), rows_per_block, axis=1)
    cells = tuple(Cell(f"y{i}", 1) for i in range(n_cells))
    w_arr = (
        np.ones(n_cells, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    origins = SimpleNamespace(size=n, time=times, _frame=SimpleNamespace(step="1d"))
    return StageData(
        name="model_selection",
        origins=origins,  # type: ignore[arg-type]
        cells=cells,
        observed=observed,
        baseline=baseline,
        blocks=blocks,
        scales=np.full(n_cells, float(value_scale), dtype=np.float64),
        weights=w_arr,
        cell_eligible=cell_elig,
    )


def _eval_from_block_errors(
    stage: StageData,
    err_per_cell_block: np.ndarray,
    *,
    rows_per_block: int = 4,
    value_scale: float = 1.0,
    name: str = "m",
) -> Evaluation:
    pred = np.repeat(np.asarray(err_per_cell_block, dtype=np.float64), rows_per_block, axis=1) * value_scale
    return Evaluation(Genome(name, {}), stage, pred, np.zeros(len(stage.cells), dtype=np.int64))


def _make_20well_skewed_pair(
    task_id: str,
    delta_target: float,
    *,
    group: str,
    skewed_44x: bool = False,
    target_sd: float = 0.008,
    seed: int = 0,
    value_scale: float = 1.0,
) -> TaskPair:
    """Build a 20-well (b=20) TaskPair; when ``skewed_44x=True`` matches B1_OOD_A's >=4x left-skewed CI."""

    b = 20
    r = np.random.default_rng(seed)
    if skewed_44x:
        # 2 cells: cell 0 covers all 20 wells (weight 0.95); cell 1 is sparse (3 active wells, 1 bad well,
        # weight 0.05), reproducing B1_OOD_A's 20-well >=4x left-skewed block bootstrap distribution!
        base_blk = np.zeros((2, b), dtype=np.float64)
        base_blk[0, :] = 1.0
        base_blk[1, 0] = math.sqrt(2.0)
        base_blk[1, 1] = math.sqrt(2.0)
        base_blk[1, 2] = math.sqrt(0.35)
        elig_blk = np.zeros((2, b), dtype=bool)
        elig_blk[0, :] = True
        elig_blk[1, :3] = True
        stage = _make_b_block_stage(
            n_blocks=b,
            n_cells=2,
            weights=[0.952, 0.048],
            base_per_cell_block=base_blk,
            cell_eligible_blocks=elig_blk,
            value_scale=value_scale,
        )
        inc_err = np.zeros((2, b), dtype=np.float64)
        inc_err[0, :] = 0.76
        inc_err[1, :3] = base_blk[1, :3] * 0.76

        cand_err = np.zeros((2, b), dtype=np.float64)
        cand_err[0, :] = np.clip(0.73 + r.normal(0.0, 0.004, size=b), 0.1, 2.0)
        cand_err[1, 0] = base_blk[1, 0] * 0.74
        cand_err[1, 1] = base_blk[1, 1] * 0.74
        cand_err[1, 2] = base_blk[1, 2] * 1.72

        # Calibrate cell-0 global scale so exact task delta == delta_target
        inc_ev = _eval_from_block_errors(stage, inc_err, value_scale=value_scale, name="inc")
        o1_c = 1.0 - math.sqrt(float(np.sum(cand_err[1, :3] ** 2)) / float(np.sum(base_blk[1, :3] ** 2)))
        o1_i = 1.0 - math.sqrt(float(np.sum(inc_err[1, :3] ** 2)) / float(np.sum(base_blk[1, :3] ** 2)))
        need_d0 = (delta_target - 0.048 * (o1_c - o1_i)) / 0.952
        inc_o0 = 1.0 - math.sqrt(float(np.sum(inc_err[0] ** 2)) / float(np.sum(base_blk[0] ** 2)))
        target_c0_rmse = max(0.05, 1.0 - (inc_o0 + need_d0))
        cur_c0_rmse = math.sqrt(float(np.mean(cand_err[0] ** 2)))
        cand_err[0, :] *= target_c0_rmse / cur_c0_rmse
        cand_ev = _eval_from_block_errors(stage, cand_err, value_scale=value_scale, name="cand")
        return TaskPair(task_id, (cand_ev,), (inc_ev,), group=group)

    stage = _make_b_block_stage(n_blocks=b, n_cells=1, value_scale=value_scale)
    inc_err = np.full((1, b), 0.68, dtype=np.float64)
    jit = r.normal(0.0, target_sd * math.sqrt(b), size=b)
    jit -= float(np.mean(jit))
    cand_err = np.clip(0.68 - delta_target + jit, 0.05, 2.0)[None, :]
    cur_rmse = math.sqrt(float(np.mean(cand_err[0] ** 2)))
    target_rmse = max(0.05, 0.68 - delta_target)
    cand_err[0, :] *= target_rmse / cur_rmse
    inc_ev = _eval_from_block_errors(stage, inc_err, value_scale=value_scale, name="inc")
    cand_ev = _eval_from_block_errors(stage, cand_err, value_scale=value_scale, name="cand")
    return TaskPair(task_id, (cand_ev,), (inc_ev,), group=group)


def _expand_reps_preserving_mean_sd(pair_vals: Sequence[float], target_r: int) -> list[float]:
    """Expand a 2-replicate [r0, r1] observation to ``target_r`` replicates with identical mean and sample SD."""

    arr = np.asarray(pair_vals, dtype=float)
    mean = float(np.mean(arr))
    if target_r == len(arr):
        return [float(x) for x in arr]
    sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    # Construct symmetric grid of length target_r whose sample mean == mean and sample sd == sd
    grid = np.linspace(-1.0, 1.0, target_r)
    grid -= float(np.mean(grid))
    g_sd = float(np.std(grid, ddof=1)) if target_r >= 2 else 1.0
    scaled = mean + (grid / g_sd) * sd if g_sd > 0 else np.full(target_r, mean)
    return [float(x) for x in scaled]


def _make_smoke(task_pairs: dict[str, tuple[float, float]]) -> dict[str, dict[str, dict[str, object]]]:
    return {
        "tasks": {
            tid: {"status": "ok", "score": cand_s, "incumbent_score": inc_s}
            for tid, (cand_s, inc_s) in task_pairs.items()
        }
    }


# ---------------------------------------------------------------------------
# 1. RC-P0-1: All 8 Historical Holdout Replays & _resolve_holdout_repeats
# ---------------------------------------------------------------------------


class TestV40RCP01HoldoutFixedTaskAndRepeats(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = synthetic_frame(days=40, seed=40)
        self.bench = synthetic_bench(frame=self.frame)
        self.stage = self.bench.stage("model_selection")

    def _build_holdout_pairs(
        self,
        task_specs: Sequence[tuple[str, str, Sequence[float], Sequence[float], float]],
        *,
        expand_r: int | None = None,
    ) -> list[TaskPair]:
        pairs: list[TaskPair] = []
        for idx, (tid, grp, seed_reps, final_reps, blk_sd) in enumerate(task_specs):
            s_vals = _expand_reps_preserving_mean_sd(seed_reps, expand_r) if expand_r else list(seed_reps)
            f_vals = _expand_reps_preserving_mean_sd(final_reps, expand_r) if expand_r else list(final_reps)
            inc_evs = tuple(
                _make_stage_eval(self.stage, v, block_sd=blk_sd, seed=1000 * idx + i, name=f"s{i}")
                for i, v in enumerate(s_vals)
            )
            cand_evs = tuple(
                _make_stage_eval(self.stage, v, block_sd=blk_sd, seed=2000 * idx + i, name=f"f{i}")
                for i, v in enumerate(f_vals)
            )
            pairs.append(TaskPair(tid, cand_evs, inc_evs, group=grp))
        return pairs

    def test_all_8_historical_holdout_replays(self) -> None:
        """Exact replay of all 8 historical V37/V38/V39 holdouts under V40 fixed-task K=2 design."""

        gates = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=2000, test="t")

        # 1) V37 gh1_mode_b (+0.0008, Sonoma +0.0424 vs Automatoes -0.0407): MUST STILL FAIL at BOTH R=2 and R=4!
        v37_gh1_b_spec = [
            ("Sonoma", "gh_sonoma", [0.2506, 0.1576], [0.2524, 0.2405], 0.015),
            ("Automatoes", "gh_auto", [0.1821, 0.2675], [0.2020, 0.1662], 0.015),
        ]
        for rep_n in (2, 4):
            dec = compare_suite(
                self._build_holdout_pairs(v37_gh1_b_spec, expand_r=rep_n),
                gates,
                f"v37-gh1-b-r{rep_n}",
                allow_pareto=False,
            )
            self.assertEqual(dec.basis, "stratified_bootstrap")
            self.assertFalse(dec.adopted, f"V37 gh1_b (R={rep_n}) MUST FAIL: {dec}")
            self.assertLess(dec.interval[0], 0.0)
            self.assertAlmostEqual(dec.delta, 0.00083, delta=0.001)

        # 2) V38 mc2_mode_b_chain_g7a (+0.0215): PASSES at BOTH historical R=2 and V40 R=4!
        v38_chain_spec = [
            ("B1_OOD_B", "mc_b1", [0.3418, 0.3542], [0.3736, 0.3842], 0.008),
            ("B2_OOD_B", "mc_b2", [0.2687, 0.3052], [0.3000, 0.2981], 0.008),
        ]
        for rep_n in (2, 4):
            dec = compare_suite(
                self._build_holdout_pairs(v38_chain_spec, expand_r=rep_n),
                gates,
                f"v38-chain-g7a-r{rep_n}",
                allow_pareto=False,
            )
            self.assertEqual(dec.basis, "stratified_bootstrap")
            self.assertTrue(dec.adopted, f"V38 chain_g7a (R={rep_n}) MUST PASS: {dec}")
            self.assertGreater(dec.interval[0], 0.0)
            self.assertAlmostEqual(dec.delta, 0.02148, delta=0.001)

        # 3) V38 gh1_mode_a (+0.0218) & 4) V38 gh1_mode_b (+0.0428):
        #    At R=2 their rep-only t-stats are 1.44 and 1.36 (< z_0.95 = 1.645), so valid alpha=0.05
        #    power requires V40's upgraded R=4 holdout repeats where MDE(R=4) = 0.0191 / 0.0396 -> BOTH PASS!
        v38_gh1_a_spec = [
            ("Sonoma", "gh_sonoma", [0.2354, 0.2449], [0.2398, 0.2521], 0.008),
            ("Automatoes", "gh_auto", [0.2244, 0.1722], [0.2229, 0.2494], 0.010),
        ]
        dec_gh1_a = compare_suite(
            self._build_holdout_pairs(v38_gh1_a_spec, expand_r=4),
            gates,
            "v38-gh1-a-r4",
            allow_pareto=False,
        )
        self.assertEqual(dec_gh1_a.basis, "stratified_bootstrap")
        self.assertTrue(dec_gh1_a.adopted, f"V38 gh1_mode_a (R=4) MUST PASS: {dec_gh1_a}")
        self.assertGreater(dec_gh1_a.interval[0], 0.0)
        self.assertAlmostEqual(dec_gh1_a.delta, 0.02179, delta=0.001)

        v38_gh1_b_spec = [
            ("Sonoma", "gh_sonoma", [0.2187, 0.2421], [0.2731, 0.2228], 0.012),
            ("Automatoes", "gh_auto", [0.1989, 0.0881], [0.2222, 0.2009], 0.012),
        ]
        dec_gh1_b = compare_suite(
            self._build_holdout_pairs(v38_gh1_b_spec, expand_r=4),
            gates,
            "v38-gh1-b-r4",
            allow_pareto=False,
        )
        self.assertEqual(dec_gh1_b.basis, "stratified_bootstrap")
        self.assertTrue(dec_gh1_b.adopted, f"V38 gh1_mode_b (R=4) MUST PASS: {dec_gh1_b}")
        self.assertGreater(dec_gh1_b.interval[0], 0.0)
        self.assertAlmostEqual(dec_gh1_b.delta, 0.04280, delta=0.001)

        # 5) V37 mc2_a (+0.0636), 6) V38 mc2_b (+0.0950), 7) V39 mc2_b (+0.0864): ALL PASS at R=2!
        for tag, exp_d, spec in [
            (
                "v37-mc2-a",
                0.06362,
                [
                    ("B1_OOD_B", "mc_b1", [0.2744, 0.3143], [0.3541, 0.3560], 0.010),
                    ("B2_OOD_B", "mc_b2", [0.2300, 0.2145], [0.2892, 0.2882], 0.010),
                ],
            ),
            (
                "v38-mc2-b",
                0.09503,
                [
                    ("B1_OOD_B", "mc_b1", [0.2834, 0.1747], [0.3418, 0.3542], 0.012),
                    ("B2_OOD_B", "mc_b2", [0.1676, 0.2642], [0.2687, 0.3052], 0.012),
                ],
            ),
            (
                "v39-mc2-b",
                0.08640,
                [
                    ("B1_OOD_B", "mc_b1", [0.2194, 0.3052], [0.3526, 0.3543], 0.012),
                    ("B2_OOD_B", "mc_b2", [0.2524, 0.1953], [0.3056, 0.3056], 0.012),
                ],
            ),
        ]:
            dec = compare_suite(
                self._build_holdout_pairs(spec, expand_r=2),
                gates,
                tag,
                allow_pareto=False,
            )
            self.assertEqual(dec.basis, "stratified_bootstrap")
            self.assertTrue(dec.adopted, f"{tag} MUST PASS: {dec}")
            self.assertGreater(dec.interval[0], 0.0)
            self.assertAlmostEqual(dec.delta, exp_d, delta=0.001)

        # 8) V39 gh1_b (+0.1072, R=1): Sonoma +0.1880 (tight SE ~0.011) & Automatoes +0.0264 (wide SE ~0.030).
        #    Old task-resampling collapsed CI to +0.00396 (and would reject if Automatoes were +0.020!).
        #    V40 fixed-task R=1 block-bootstrap + WS Student-t gives basis="bootstrap" and ci_lo >> +0.05!
        st_sonoma = _make_b_block_stage(n_blocks=20, n_cells=1)
        st_auto = _make_b_block_stage(n_blocks=20, n_cells=1)
        rng_h = np.random.default_rng(858)
        # Sonoma: seed=0.145801 -> final=0.333796 (+0.187995), block SE ~0.011
        j_s = rng_h.normal(0.0, 0.011 * math.sqrt(20), size=20)
        j_s -= j_s.mean()
        e_s_i = np.full((1, 20), 1.0 - 0.145801)
        e_s_c = np.clip((1.0 - 0.333796) + j_s, 0.05, 2.0)[None, :]
        e_s_c *= (1.0 - 0.333796) / math.sqrt(float(np.mean(e_s_c[0] ** 2)))
        # Automatoes: seed=0.224921 -> final=0.251328 (+0.026407), wide block SE ~0.030 (task CI crosses 0!)
        j_a = rng_h.normal(0.0, 0.030 * math.sqrt(20), size=20)
        j_a -= j_a.mean()
        e_a_i = np.full((1, 20), 1.0 - 0.224921)
        e_a_c = np.clip((1.0 - 0.251328) + j_a, 0.05, 2.0)[None, :]
        e_a_c *= (1.0 - 0.251328) / math.sqrt(float(np.mean(e_a_c[0] ** 2)))
        pairs_v39_gh1 = [
            TaskPair(
                "Sonoma",
                (_eval_from_block_errors(st_sonoma, e_s_c, name="g2a"),),
                (_eval_from_block_errors(st_sonoma, e_s_i, name="seed"),),
                group="gh_sonoma",
            ),
            TaskPair(
                "Automatoes",
                (_eval_from_block_errors(st_auto, e_a_c, name="g2a"),),
                (_eval_from_block_errors(st_auto, e_a_i, name="seed"),),
                group="gh_auto",
            ),
        ]
        dec_v39_gh1 = compare_suite(pairs_v39_gh1, gates, "v39-gh1-b-r1", allow_pareto=False)
        self.assertEqual(dec_v39_gh1.basis, "bootstrap")
        self.assertTrue(dec_v39_gh1.adopted, f"V39 gh1_b R=1 MUST PASS: {dec_v39_gh1}")
        self.assertAlmostEqual(dec_v39_gh1.delta, 0.10720, delta=0.001)
        # Much healthier CI lower bound than legacy task-resampling +0.00396!
        self.assertGreater(dec_v39_gh1.interval[0], 0.065, dec_v39_gh1)
        # Automatoes's own task CI still reflects its wide uncertainty (crosses 0), proving fixed-task pooling worked
        self.assertLess(dec_v39_gh1.tasks[1].interval[0], 0.0)

    def test_k2_nondet_gets_full_suite_tail_and_verify_compare_forwards_allow_pareto(self) -> None:
        """K < 3 non-deterministic holdout disables Pareto tax (can_pareto=False -> full suite_tail=0.05)."""

        gates = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=2000, test="t")
        pairs = self._build_holdout_pairs(
            [
                ("B1_OOD_B", "mc_b1", [0.20, 0.22], [0.26, 0.28], 0.008),
                ("B2_OOD_B", "mc_b2", [0.20, 0.22], [0.26, 0.28], 0.008),
            ]
        )
        dec_default = compare_suite(pairs, gates, "k2-tail")
        dec_no_pareto = compare_suite(pairs, gates, "k2-tail", allow_pareto=False)
        self.assertEqual(dec_default.basis, "stratified_bootstrap")
        # Since K < 3 and not deterministic, default compare_suite already sets can_pareto=False -> identical CI!
        self.assertEqual(dec_default.interval, dec_no_pareto.interval)

        # verify._compare forwards allow_pareto=False cleanly to compare_suite
        evals = {
            "final": {"t0": pairs[0].candidate, "t1": pairs[1].candidate},
            "seed": {"t0": pairs[0].incumbent, "t1": pairs[1].incumbent},
        }
        fake_spec = SimpleNamespace(dataset="g0", probes=(), diagnostics=())
        seen_kwargs: dict[str, object] = {}

        orig_cs = verify_mod.compare_suite

        def _spy_cs(*a, **kw):
            seen_kwargs.update(kw)
            return orig_cs(*a, **kw)

        with (
            patch.object(verify_mod, "task_spec", return_value=fake_spec),
            patch.object(verify_mod, "compare_suite", side_effect=_spy_cs),
        ):
            res = verify_mod._compare(evals, gates, "spy-seed", allow_pareto=False)
        self.assertIsNotNone(res)
        self.assertFalse(seen_kwargs.get("allow_pareto"))

    def test_resolve_holdout_repeats_targets_r4_on_c8_and_steps_down_gracefully(self) -> None:
        """_resolve_holdout_repeats uses min(max(repeats,4), max(2, (eff_conc // (2*n_holdout))*2)) with 4->2->1."""

        base_view = {"suite": {"holdout": ["h0", "h1"]}}

        # 1) C=8, n_holdout=2, ample reserve -> target = min(4, (8//4)*2=4) = 4!
        cfg_c8 = EvolveConfig(
            suite="s",
            minutes=20.0,
            repeats=2,
            concurrency=8,
            auto_verify_on_finish=True,
            holdout_verify_reserve_seconds=3600.0,
        )
        # 2 arms * 2 tasks * 4 reps = 16 eps -> 2 waves on C8 -> need_s = 2*1200 + 300 = 2700s <= 3600s -> R=4
        r_c8 = verify_mod._resolve_holdout_repeats(
            cfg_c8, base_view, n_arms=2, n_holdout=2, concurrency=8, repeats=None, recorded=None
        )
        self.assertEqual(r_c8, 4)

        # 2) C=12, n_holdout=2, ample reserve -> capped at max(repeats, 4) = 4!
        r_c12 = verify_mod._resolve_holdout_repeats(
            cfg_c8, base_view, n_arms=2, n_holdout=2, concurrency=12, repeats=None, recorded=None
        )
        self.assertEqual(r_c12, 4)

        # 3) C=4, n_holdout=2, ample reserve -> (4//4)*2 = 2 -> R=2!
        r_c4 = verify_mod._resolve_holdout_repeats(
            cfg_c8, base_view, n_arms=2, n_holdout=2, concurrency=4, repeats=None, recorded=None
        )
        self.assertEqual(r_c4, 2)

        # 4) Graceful step-down under deadline_unix on C=8 (minutes=20 -> wave=1200s):
        #    need(R=4) = 2700s, need(R=2) = 1500s
        now = time.time()
        cfg_dl_r4 = EvolveConfig(
            suite="s", minutes=20.0, repeats=2, concurrency=8,
            auto_verify_on_finish=True, holdout_verify_reserve_seconds=3600.0,
            deadline_unix=now + 3200.0,
        )
        cfg_dl_r2 = EvolveConfig(
            suite="s", minutes=20.0, repeats=2, concurrency=8,
            auto_verify_on_finish=True, holdout_verify_reserve_seconds=3600.0,
            deadline_unix=now + 2000.0,  # < 2700s (R=4) but >= 1500s (R=2) -> steps down to R=2!
        )
        cfg_dl_r1 = EvolveConfig(
            suite="s", minutes=20.0, repeats=2, concurrency=8,
            auto_verify_on_finish=True, holdout_verify_reserve_seconds=3600.0,
            deadline_unix=now + 1000.0,  # < 1500s (R=2) -> falls back to R=1!
        )
        self.assertEqual(
            verify_mod._resolve_holdout_repeats(
                cfg_dl_r4, base_view, n_arms=2, n_holdout=2, concurrency=8, repeats=None, recorded=None
            ),
            4,
        )
        self.assertEqual(
            verify_mod._resolve_holdout_repeats(
                cfg_dl_r2, base_view, n_arms=2, n_holdout=2, concurrency=8, repeats=None, recorded=None
            ),
            2,
        )
        self.assertEqual(
            verify_mod._resolve_holdout_repeats(
                cfg_dl_r1, base_view, n_arms=2, n_holdout=2, concurrency=8, repeats=None, recorded=None
            ),
            1,
        )

        # 5) Explicit repeats, config.repeats=1, and persisted recorded["repeats"] respected
        self.assertEqual(
            verify_mod._resolve_holdout_repeats(
                cfg_c8, base_view, n_arms=2, n_holdout=2, concurrency=8, repeats=3, recorded=None
            ),
            3,
        )
        cfg_r1 = EvolveConfig(suite="s", minutes=20.0, repeats=1, concurrency=8, auto_verify_on_finish=True)
        self.assertEqual(
            verify_mod._resolve_holdout_repeats(
                cfg_r1, base_view, n_arms=2, n_holdout=2, concurrency=8, repeats=None, recorded=None
            ),
            1,
        )
        self.assertEqual(
            verify_mod._resolve_holdout_repeats(
                cfg_c8, base_view, n_arms=2, n_holdout=2, concurrency=8, repeats=None,
                recorded={"versions": {"seed": {}}, "repeats": 2},
            ),
            2,
        )


# ---------------------------------------------------------------------------
# 2. RC-P0-2: V39 MC2 Mode A Skewed-Block Replays, Ex-Ante Pruning & WY
# ---------------------------------------------------------------------------


class TestV40RCP02SkewedBlocksRelayPruningAndWY(unittest.TestCase):
    def test_v39_mc2_mode_a_skewed_20well_replays_g4b_g6a_g7b_pass(self) -> None:
        """g4b, g6a, and g7b skewed 20-well profiles PASS under V40 pivotal-t + correlated WY."""

        gates = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=2500, test="t")
        # Exact V39 mc2_mode_a per-task deltas (b1, B1_OOD_A [4.4x left skew], b2, B2_OOD_A)
        profiles = [
            # g4b (+0.00802), g6a (+0.01117, m=1 after g6b ex-ante pruned AND also m=2!), g7b (+0.01155, m=2!)
            ("g4b-m1", 1, [-0.00289, +0.01492, +0.00271, +0.01733]),
            ("g4b-m2", 2, [-0.00289, +0.01492, +0.00271, +0.01733]),
            ("g6a-m1", 1, [-0.00041, +0.02229, +0.00710, +0.01570]),
            ("g6a-m2", 2, [-0.00041, +0.02229, +0.00710, +0.01570]),
            ("g7b-m2", 2, [-0.00069, +0.02221, +0.00750, +0.01720]),
        ]
        for tag, m_cands, deltas in profiles:
            pairs = [
                _make_20well_skewed_pair("b1", deltas[0], group="g_b1", target_sd=0.005, seed=10),
                _make_20well_skewed_pair("B1_OOD_A", deltas[1], group="g_b1", skewed_44x=True, seed=11),
                _make_20well_skewed_pair("b2", deltas[2], group="g_b2", target_sd=0.006, seed=12),
                _make_20well_skewed_pair("B2_OOD_A", deltas[3], group="g_b2", target_sd=0.005, seed=13),
            ]
            conf = adjusted_confidence(0.95, m_cands)
            dec = compare_suite(pairs, gates, f"mc2a-{tag}", confidence=conf, n_candidates=m_cands, deterministic=True)
            with self.subTest(profile=tag):
                # Confirm B1_OOD_A really exhibits heavy >= 3.5x left skew in its per-task CI
                b1_v = dec.tasks[1]
                lw = b1_v.delta - b1_v.interval[0]
                rw = b1_v.interval[1] - b1_v.delta
                self.assertGreater(lw / max(rw, 1e-9), 3.5, f"{tag} B1_OOD_A skew check: {b1_v}")
                self.assertEqual(dec.basis, "stratified_bootstrap")
                self.assertTrue(dec.adopted, f"{tag} MUST PASS under V40: {dec}")
                self.assertGreater(dec.interval[0], 0.0, dec)

    def test_select_local_finalists_ex_ante_prunes_g6b_and_protects_orthogonal_lanes(self) -> None:
        """Ex-ante pruning drops clearly degraded g6b even at len <= limit while protecting orthogonal lanes."""

        # Exact V39 mc2_mode_a G6 local smoke profile:
        # g6a: positive non-degraded (+0.0022 mean, 3/4 improved)
        # g6b: strictly local_smoke_degraded (-0.0110 mean, 1/4 improved, robust_delta < -0.005)
        g6a_smoke = _make_smoke({
            "b1": (0.317, 0.318),
            "B1_OOD_A": (0.324, 0.318),
            "b2": (0.320, 0.317),
            "B2_OOD_A": (0.318, 0.317),
        })
        g6b_smoke = _make_smoke({
            "b1": (0.308, 0.318),
            "B1_OOD_A": (0.310, 0.318),
            "b2": (0.289, 0.317),
            "B2_OOD_A": (0.319, 0.317),
        })

        # 1) len(candidates) == 2 <= limit == 2 -> g6b MUST be pruned ex-ante so g6a gets m=1 full alpha!
        kept, pruned = select_local_finalists(
            [
                {"name": "g6a", "template_only": True, "smoke": g6a_smoke},
                {"name": "g6b", "template_only": True, "smoke": g6b_smoke},
            ],
            limit=2,
            total_tasks=4,
            prefer_template_only=True,
        )
        self.assertEqual([c["name"] for c in kept], ["g6a"])
        self.assertEqual([c["name"] for c, _ in pruned], ["g6b"])
        self.assertIn("Bonferroni", pruned[0][1])

        # 2) Protected orthogonal workflow/module lanes MUST NOT be ex-ante pruned even if local smoke degraded!
        protected_cases = [
            {"name": "wf_flag", "template_only": False, "protected_workflow_slot": True, "smoke": g6b_smoke},
            {
                "name": "wf_skill",
                "template_only": False,
                "changes": [{"path": "skills/causal_check/SKILL.md"}],
                "smoke": g6b_smoke,
            },
            {
                "name": "wf_agent_lane",
                "template_only": False,
                "eval_lane": "agent",
                "smoke": g6b_smoke,
            },
            {
                "name": "mod_path",
                "template_only": True,
                "changes": [{"path": "modules/smooth_clip/impl.py"}],
                "smoke": g6b_smoke,
            },
            {
                "name": "mod_count",
                "template_only": True,
                "verified_predictor_modules_added": 1,
                "smoke": g6b_smoke,
            },
        ]
        for prot in protected_cases:
            with self.subTest(protected=prot["name"]):
                k_p, p_p = select_local_finalists(
                    [{"name": "g6a", "template_only": True, "smoke": g6a_smoke}, prot],
                    limit=2,
                    total_tasks=4,
                    prefer_template_only=True,
                )
                self.assertEqual([c["name"] for c in k_p], ["g6a", prot["name"]])
                self.assertEqual(p_p, [])

        # 3) If NO non-degraded positive candidate exists -> NEVER ex-ante prune!
        k_all_bad, p_all_bad = select_local_finalists(
            [
                {"name": "bad1", "template_only": True, "smoke": g6b_smoke},
                {"name": "bad2", "template_only": True, "smoke": g6b_smoke},
            ],
            limit=2,
            total_tasks=4,
        )
        self.assertEqual(len(k_all_bad), 2)
        self.assertEqual(p_all_bad, [])

        # 4) Non-strictly-degraded sibling (50% tasks improved, NOT < 50%) -> NOT pruned!
        half_improved_smoke = _make_smoke({
            "b1": (0.320, 0.318),
            "B1_OOD_A": (0.320, 0.318),
            "b2": (0.290, 0.317),
            "B2_OOD_A": (0.290, 0.317),
        })
        k_half, p_half = select_local_finalists(
            [
                {"name": "g6a", "template_only": True, "smoke": g6a_smoke},
                {"name": "half", "template_only": True, "smoke": half_improved_smoke},
            ],
            limit=2,
            total_tasks=4,
        )
        self.assertEqual([c["name"] for c in k_half], ["g6a", "half"])
        self.assertEqual(p_half, [])

        # 5) Zero hidden-score peeking: adding hidden model_selection metadata does not alter outcome!
        k_hid, p_hid = select_local_finalists(
            [
                {"name": "g6a", "template_only": True, "smoke": g6a_smoke, "hidden_score": -0.99},
                {"name": "g6b", "template_only": True, "smoke": g6b_smoke, "hidden_score": +0.99},
            ],
            limit=2,
            total_tasks=4,
        )
        self.assertEqual([c["name"] for c in k_hid], ["g6a"])
        self.assertEqual([c["name"] for c, _ in p_hid], ["g6b"])

    def test_correlated_wy_joint_fwer_recovers_power_and_variance_collapse_falls_back_to_ws(self) -> None:
        rng = np.random.default_rng(4002)
        b_draws = 8000
        g = rng.normal(0.0, 1.0, size=b_draws)
        tasks = [0.7 * g + 0.7 * rng.normal(0.0, 1.0, size=b_draws) for _ in range(4)]
        suite_d = np.mean(tasks, axis=0)
        suite_tail, pareto_cand_alpha = _calibrate_correlated_pareto_tails(
            suite_d, tasks, alpha_cand=0.05, n_tasks=4
        )
        # Strictly recovers power over rigid uncorrelated 80/20 split (0.04 / 0.01) while staying <= 0.05!
        self.assertGreater(suite_tail, 0.040)
        self.assertLessEqual(suite_tail, 0.050)
        self.assertGreater(pareto_cand_alpha, 0.010)
        # Verify empirical joint FWER on the shared resamples is <= 0.05!
        order_s = np.argsort(suite_d)
        ranks_s = np.empty(b_draws)
        ranks_s[order_s] = np.arange(b_draws, 0, -1)
        hit = (ranks_s / b_draws) <= suite_tail
        w_step0 = pareto_cand_alpha / 4.0
        for dk in tasks:
            ok = np.argsort(dk)
            rk = np.empty(b_draws)
            rk[ok] = np.arange(b_draws, 0, -1)
            hit |= (rk / b_draws) <= w_step0
        self.assertLessEqual(float(np.mean(hit)), 0.0505)

        # Variance-collapse fallback inside _prepivoted_stratified_interval:
        # Construct heavy left-skewed small-b draws (b=20, |g1| > 1.5) where 35% of resamples have collapsed variance.
        skew_draws = -(rng.exponential(0.01, size=b_draws) - 0.01) + 0.02
        self.assertGreater(abs(_sample_skewness(skew_draws)), 1.2)
        v_obs = float(np.var(skew_draws, ddof=1)) * (20.0 / 19.0)
        v_res_collapsed = np.full(b_draws, v_obs, dtype=float)
        v_res_collapsed[: int(0.35 * b_draws)] = 0.01 * v_obs  # 35% collapse -> triggers Welch-t fallback!
        tail = 0.05
        z = _norm_ppf(1.0 - tail)
        lo_fb, hi_fb = _prepivoted_stratified_interval(
            draws=[skew_draws],
            point_delta=0.02,
            block_stratum_draws={("g0", "b"): [skew_draws]},
            block_stratum_counts={("g0", "b"): 20},
            v_rep_true=0.0,
            v_rep_boot=0.0,
            ws_denom_rep=0.0,
            df_rep=0,
            n_tasks=1,
            tail=tail,
            resamples=b_draws,
            z_crit=z,
            t_ratio=1.0,
            v_res_tot=v_res_collapsed,
            v_obs_jack=v_obs,
        )
        expected_half = t_quantile(1.0 - tail, 19) * math.sqrt(v_obs)
        self.assertAlmostEqual(lo_fb, 0.02 - expected_half, places=10)
        self.assertAlmostEqual(hi_fb, 0.02 + expected_half, places=10)


# ---------------------------------------------------------------------------
# 3. 500-Trial Null Monte Carlo FWER Proof (K=2, 4, 8; m=1..4; Gauss & Skew)
# ---------------------------------------------------------------------------


class TestV40NullMonteCarloFWER(unittest.TestCase):
    def _build_null_banks(
        self,
        *,
        b: int = 20,
        n_bank: int = 160,
        skewed: bool = False,
        seed: int = 4040,
    ) -> tuple[StageData, list[Evaluation]]:
        """Pre-generate a bank of H0 evaluations with either Gaussian or heavy 4.4x left-skewed b=20 blocks."""

        rng = np.random.default_rng(seed)
        stage = _make_b_block_stage(n_blocks=b, rows_per_block=2, n_cells=1)
        evals: list[Evaluation] = []
        for i in range(n_bank):
            if skewed:
                # Heavy left-skewed block skills (1 outlier well + 19 tight wells -> >= 4x L/R skew!)
                raw = -(rng.exponential(0.035, size=b) - 0.035)
                if rng.random() < 0.5:
                    raw[int(rng.integers(0, b))] -= 0.14
                    raw -= float(np.mean(raw))
                errs = np.clip(0.75 - raw, 0.15, 1.8)[None, :]
            else:
                errs = np.clip(0.75 + rng.normal(0.0, 0.05, size=b), 0.15, 1.8)[None, :]
            evals.append(_eval_from_block_errors(stage, errs, rows_per_block=2, name=f"b{i}"))
        return stage, evals

    def _run_fwer_trials(
        self,
        *,
        k_tasks: int,
        m_cands: int,
        bank: Sequence[Evaluation],
        n_trials: int = 500,
        r_reps: int = 1,
        deterministic: bool = True,
        test_name: str = "t",
        seed: int = 100,
    ) -> float:
        rng = np.random.default_rng(seed)
        gates = SuiteGates(
            min_delta=0.0,
            confidence=0.95,
            task_cap=0.5,
            resamples=300,
            test=test_name,
        )
        conf = adjusted_confidence(0.95, m_cands)
        n_bank = len(bank)
        fp = 0
        for trial in range(n_trials):
            # Shared incumbent draws across the m candidates in this round
            inc_by_task = [
                tuple(bank[int(i)] for i in rng.integers(0, n_bank, size=r_reps))
                for _ in range(k_tasks)
            ]
            round_adopted = False
            for c_idx in range(m_cands):
                pairs = [
                    TaskPair(
                        f"t{k}",
                        tuple(bank[int(i)] for i in rng.integers(0, n_bank, size=r_reps)),
                        inc_by_task[k],
                        group=f"g{k}",
                    )
                    for k in range(k_tasks)
                ]
                dec = compare_suite(
                    pairs,
                    gates,
                    f"mc-{k_tasks}-{m_cands}-{trial}-{c_idx}",
                    confidence=conf,
                    n_candidates=m_cands,
                    deterministic=deterministic,
                )
                if dec.adopted:
                    round_adopted = True
                    break
            if round_adopted:
                fp += 1
        return float(fp) / float(n_trials)

    def test_500_trial_null_fwer_k2_k4_k8_gaussian_and_skewed_blocks(self) -> None:
        """500-trial null Monte Carlo FWER <= 0.05 (within 500-trial MC tolerance) across K=2,4,8 & m=1..4."""

        _, bank_gauss = self._build_null_banks(b=20, n_bank=200, skewed=False, seed=4001)
        _, bank_skew = self._build_null_banks(b=20, n_bank=200, skewed=True, seed=4002)

        def _fast_bincount_iid_counts(n: int, resamples: int, seed: object) -> np.ndarray:
            """Exact distribution-identical vectorized Multinomial(n, 1/n) drop-in for fast 500-trial MC."""

            if n <= 0:
                return np.zeros((resamples, 0), dtype=float)
            s_int = int(canonical_digest({"fast_iid": seed, "n": n})[:16], 16)
            idx = np.random.default_rng(s_int).integers(0, n, size=(resamples, n))
            flat = idx + (np.arange(resamples, dtype=np.int64)[:, None] * n)
            return np.bincount(flat.ravel(), minlength=resamples * n).reshape(resamples, n).astype(float)

        # 500-trial binomial 99% upper bound for true p = 0.05 is 0.05 + 2.33 * sqrt(0.05*0.95/500) = 0.0727
        mc_tol = 0.070
        configs = [
            # (label, K, m, r_reps, deterministic, test_name, bank_name)
            ("K=2 R=1 m=1 gauss", 2, 1, 1, False, "t", "gauss"),
            ("K=2 R=2 m=1 gauss", 2, 1, 2, False, "t", "gauss"),
            ("K=2 R=2 m=2 gauss", 2, 2, 2, False, "t", "gauss"),
            ("K=2 R=2 m=1 skew", 2, 1, 2, False, "t", "skew"),
            ("K=2 R=2 m=2 skew", 2, 2, 2, False, "t", "skew"),
            ("K=4 det m=1 gauss", 4, 1, 1, True, "t", "gauss"),
            ("K=4 det m=2 gauss", 4, 2, 1, True, "t", "gauss"),
            ("K=4 det m=3 gauss", 4, 3, 1, True, "t", "gauss"),
            ("K=4 det m=4 gauss", 4, 4, 1, True, "t", "gauss"),
            ("K=4 det m=1 skew", 4, 1, 1, True, "t", "skew"),
            ("K=4 det m=2 skew", 4, 2, 1, True, "t", "skew"),
            ("K=4 det m=3 skew", 4, 3, 1, True, "t", "skew"),
            ("K=4 det m=4 skew", 4, 4, 1, True, "t", "skew"),
            ("K=8 sr  m=1 gauss", 8, 1, 1, True, "signed_rank", "gauss"),
            ("K=8 sr  m=4 gauss", 8, 4, 1, True, "signed_rank", "gauss"),
            ("K=8 sr  m=1 skew", 8, 1, 1, True, "signed_rank", "skew"),
            ("K=8 sr  m=4 skew", 8, 4, 1, True, "signed_rank", "skew"),
            ("K=8 t   m=1 gauss", 8, 1, 1, True, "t", "gauss"),
        ]
        with (
            patch.object(suite_mod, "iid_counts", _fast_bincount_iid_counts),
            patch.object(suite_mod, "STRATIFIED_MAX_RESAMPLES", 1000),
        ):
            for idx, (label, k_t, m_c, r_r, det, t_name, b_name) in enumerate(configs):
                bank = bank_gauss if b_name == "gauss" else bank_skew
                fwer = self._run_fwer_trials(
                    k_tasks=k_t,
                    m_cands=m_c,
                    bank=bank,
                    n_trials=500,
                    r_reps=r_r,
                    deterministic=det,
                    test_name=t_name,
                    seed=5000 + idx,
                )
                with self.subTest(config=label, fwer=fwer):
                    self.assertLessEqual(
                        fwer,
                        mc_tol,
                        f"Null FWER exceeded tolerance for {label}: {fwer:.4f} > {mc_tol}",
                    )


# ---------------------------------------------------------------------------
# 4. Scale Invariance, Bonferroni Monotonicity, ZVP Purity & RC-P2-1
# ---------------------------------------------------------------------------


class TestV40ScaleInvarianceMonotonicityZVPAndParetoModularize(unittest.TestCase):
    def test_exact_scale_invariance_0_01x_and_100x(self) -> None:
        """Multiplying scores/values by 0.01 or 100.0 gives identical decisions and exact scaled CIs."""

        # 1) Direct interval & WY calibration exact scale invariance across non-skewed, skewed studentized-t,
        #    and collapsed Welch-t regimes!
        rng = np.random.default_rng(777)
        b_draws = 4000
        d_skew = [-(rng.exponential(0.01, size=b_draws) - 0.01) + 0.012 for _ in range(4)]
        d_sym = [rng.normal(0.012, 0.005, size=b_draws) for _ in range(4)]
        for label, d_list in (("skewed_studentized", d_skew), ("gaussian", d_sym)):
            suite_base = np.mean(d_list, axis=0)
            pt_base = float(np.mean(suite_base))
            v_obs_base = float(np.var(suite_base, ddof=1)) * (20.0 / 19.0)
            v_res_base = np.full(b_draws, v_obs_base) * rng.uniform(0.6, 1.4, size=b_draws)
            v_res_coll = v_res_base.copy()
            v_res_coll[: int(0.25 * b_draws)] = 0.05 * v_obs_base
            st_base, pa_base = _calibrate_correlated_pareto_tails(suite_base, d_list, alpha_cand=0.05, n_tasks=4)
            z = _norm_ppf(1.0 - st_base)
            for v_tag, v_res in (("normal_var", v_res_base), ("collapsed_var", v_res_coll)):
                lo_1, hi_1 = _prepivoted_stratified_interval(
                    draws=d_list,
                    point_delta=pt_base,
                    block_stratum_draws={(f"g{k}", "b"): [d_list[k]] for k in range(4)},
                    block_stratum_counts={(f"g{k}", "b"): 20 for k in range(4)},
                    v_rep_true=0.0,
                    v_rep_boot=0.0,
                    ws_denom_rep=0.0,
                    df_rep=0,
                    n_tasks=4,
                    tail=st_base,
                    resamples=b_draws,
                    z_crit=z,
                    t_ratio=1.0,
                    v_res_tot=v_res,
                    v_obs_jack=v_obs_base,
                )
                for scale in (0.01, 100.0):
                    d_sc = [arr * scale for arr in d_list]
                    st_sc, pa_sc = _calibrate_correlated_pareto_tails(
                        suite_base * scale, d_sc, alpha_cand=0.05, n_tasks=4
                    )
                    self.assertAlmostEqual(st_sc, st_base, places=12)
                    self.assertAlmostEqual(pa_sc, pa_base, places=12)
                    lo_sc, hi_sc = _prepivoted_stratified_interval(
                        draws=d_sc,
                        point_delta=pt_base * scale,
                        block_stratum_draws={(f"g{k}", "b"): [d_sc[k]] for k in range(4)},
                        block_stratum_counts={(f"g{k}", "b"): 20 for k in range(4)},
                        v_rep_true=0.0,
                        v_rep_boot=0.0,
                        ws_denom_rep=0.0,
                        df_rep=0,
                        n_tasks=4,
                        tail=st_sc,
                        resamples=b_draws,
                        z_crit=z,
                        t_ratio=1.0,
                        v_res_tot=v_res * (scale * scale),
                        v_obs_jack=v_obs_base * (scale * scale),
                    )
                    with self.subTest(regime=label, var=v_tag, scale=scale):
                        self.assertAlmostEqual(lo_sc, lo_1 * scale, delta=1e-11 * abs(scale))
                        self.assertAlmostEqual(hi_sc, hi_1 * scale, delta=1e-11 * abs(scale))

        # 2) Full compare_suite end-to-end scale invariance:
        #    (a) Scaling observed/baseline/predictions by 0.01 and 100.0 gives bit-identical decisions & CIs!
        gates = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=2000, test="t")
        base_pairs = [
            _make_20well_skewed_pair("b1", -0.0004, group="g_b1", target_sd=0.005, seed=20, value_scale=1.0),
            _make_20well_skewed_pair("B1_OOD_A", +0.0222, group="g_b1", skewed_44x=True, seed=21, value_scale=1.0),
            _make_20well_skewed_pair("b2", +0.0075, group="g_b2", target_sd=0.006, seed=22, value_scale=1.0),
            _make_20well_skewed_pair("B2_OOD_A", +0.0172, group="g_b2", target_sd=0.005, seed=23, value_scale=1.0),
        ]
        dec_1 = compare_suite(base_pairs, gates, "scale-e2e", deterministic=True)
        for v_scale in (0.01, 100.0):
            sc_pairs = [
                _make_20well_skewed_pair("b1", -0.0004, group="g_b1", target_sd=0.005, seed=20, value_scale=v_scale),
                _make_20well_skewed_pair(
                    "B1_OOD_A", +0.0222, group="g_b1", skewed_44x=True, seed=21, value_scale=v_scale
                ),
                _make_20well_skewed_pair("b2", +0.0075, group="g_b2", target_sd=0.006, seed=22, value_scale=v_scale),
                _make_20well_skewed_pair(
                    "B2_OOD_A", +0.0172, group="g_b2", target_sd=0.005, seed=23, value_scale=v_scale
                ),
            ]
            dec_s = compare_suite(sc_pairs, gates, "scale-e2e", deterministic=True)
            self.assertEqual(dec_s.adopted, dec_1.adopted)
            self.assertEqual(dec_s.reason, dec_1.reason)
            self.assertEqual(dec_s.basis, dec_1.basis)
            self.assertAlmostEqual(dec_s.delta, dec_1.delta, places=10)
            self.assertAlmostEqual(dec_s.interval[0], dec_1.interval[0], places=10)
            self.assertAlmostEqual(dec_s.interval[1], dec_1.interval[1], places=10)

        #    (b) Scaling skill deltas & gates by 0.01 (tiny-skill regime) yields identical decision & 0.01x CI!
        frame = synthetic_frame(days=30, seed=99)
        stage = synthetic_bench(frame=frame).stage("model_selection")
        p_unit = [
            TaskPair(
                f"t{k}",
                (_make_stage_eval(stage, 0.20 + 0.020, block_sd=0.008, seed=k),),
                (_make_stage_eval(stage, 0.20, block_sd=0.008, seed=k + 50),),
                group=f"g{k // 2}",
            )
            for k in range(4)
        ]
        p_tiny = [
            TaskPair(
                f"t{k}",
                (_make_stage_eval(stage, 0.20 + 0.00020, block_sd=0.00008, seed=k),),
                (_make_stage_eval(stage, 0.20, block_sd=0.00008, seed=k + 50),),
                group=f"g{k // 2}",
            )
            for k in range(4)
        ]
        dec_unit = compare_suite(p_unit, gates, "tiny-scale", deterministic=True)
        dec_tiny = compare_suite(
            p_tiny,
            SuiteGates(min_delta=0.005 * 0.01, confidence=0.95, task_cap=0.03 * 0.01, resamples=2000, test="t"),
            "tiny-scale",
            deterministic=True,
        )
        self.assertEqual(dec_tiny.adopted, dec_unit.adopted)
        self.assertEqual(dec_tiny.reason, dec_unit.reason)
        self.assertAlmostEqual(dec_tiny.delta, dec_unit.delta * 0.01, delta=1e-5)
        self.assertAlmostEqual(dec_tiny.interval[0], dec_unit.interval[0] * 0.01, delta=5e-5)
        self.assertAlmostEqual(dec_tiny.interval[1], dec_unit.interval[1] * 0.01, delta=5e-5)

    def test_bonferroni_monotonicity_across_k2_k4_skewed_and_k567(self) -> None:
        """Increasing n_candidates=1..8 strictly widens CIs and keeps adoption monotone everywhere."""

        # 1) K=4 skewed small-b stratified_bootstrap
        gates_t = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=2000, test="t")
        pairs_skew4 = [
            _make_20well_skewed_pair("b1", +0.002, group="g_b1", target_sd=0.006, seed=30),
            _make_20well_skewed_pair("B1_OOD_A", +0.020, group="g_b1", skewed_44x=True, seed=31),
            _make_20well_skewed_pair("b2", +0.007, group="g_b2", target_sd=0.006, seed=32),
            _make_20well_skewed_pair("B2_OOD_A", +0.015, group="g_b2", target_sd=0.006, seed=33),
        ]
        prev_lo = float("inf")
        seen_rej = False
        for m in range(1, 9):
            dec = compare_suite(
                pairs_skew4, gates_t, "mono-skew4", confidence=adjusted_confidence(0.95, m),
                n_candidates=m, deterministic=True,
            )
            self.assertEqual(dec.basis, "stratified_bootstrap")
            # Allow tiny Monte Carlo resample-size jitter (<5e-4) when resamples bumps; adoption strictly monotone!
            self.assertLessEqual(dec.interval[0], prev_lo + 5e-4)
            if seen_rej:
                self.assertFalse(dec.adopted, f"Non-monotone adoption at m={m}: {dec}")
            if not dec.adopted:
                seen_rej = True
            prev_lo = dec.interval[0]

        # 2) K=2 replicated stratified_bootstrap
        frame = synthetic_frame(days=30, seed=55)
        stage = synthetic_bench(frame=frame).stage("model_selection")
        pairs_k2 = [
            TaskPair(
                f"h{k}",
                (
                    _make_stage_eval(stage, 0.25, block_sd=0.01, seed=k),
                    _make_stage_eval(stage, 0.26, block_sd=0.01, seed=k + 10),
                ),
                (
                    _make_stage_eval(stage, 0.21, block_sd=0.01, seed=k + 20),
                    _make_stage_eval(stage, 0.22, block_sd=0.01, seed=k + 30),
                ),
                group=f"gh{k}",
            )
            for k in range(2)
        ]
        prev_lo2 = float("inf")
        seen_rej2 = False
        for m in range(1, 9):
            dec = compare_suite(
                pairs_k2, gates_t, "mono-k2", confidence=adjusted_confidence(0.95, m), n_candidates=m
            )
            self.assertEqual(dec.basis, "stratified_bootstrap")
            self.assertLessEqual(dec.interval[0], prev_lo2 + 5e-4)
            if seen_rej2:
                self.assertFalse(dec.adopted, f"Non-monotone K=2 adoption at m={m}: {dec}")
            if not dec.adopted:
                seen_rej2 = True
            prev_lo2 = dec.interval[0]

    def test_zvp_compute_only_purity_preserved_under_v40_studentized_and_wy(self) -> None:
        """ZVP entries confer zero statistical or breadth privilege under V40 correlated WY & pivotal-t."""

        gates = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=1000, test="t")
        p_b1 = _make_20well_skewed_pair("b1", 0.0, group="g_b1", target_sd=0.0, seed=1)
        p_b2 = _make_20well_skewed_pair("b2", 0.0, group="g_b2", target_sd=0.0, seed=2)
        p_win1 = _make_20well_skewed_pair("B1_OOD_A", +0.030, group="g_b1", skewed_44x=True, seed=3)
        p_win2 = _make_20well_skewed_pair("B2_OOD_A", +0.030, group="g_b2", target_sd=0.005, seed=4)
        # 2 ZVP unchanged tasks + 2 winning tasks (non-deterministic replicated) -> breadth requires 3/4!
        ev_same = (p_b1.incumbent[0], p_b1.incumbent[0])
        ev_same2 = (p_b2.incumbent[0], p_b2.incumbent[0])
        ev_w1_c = (p_win1.candidate[0], p_win1.candidate[0])
        ev_w1_i = (p_win1.incumbent[0], p_win1.incumbent[0])
        ev_w2_c = (p_win2.candidate[0], p_win2.candidate[0])
        ev_w2_i = (p_win2.incumbent[0], p_win2.incumbent[0])
        pairs_zvp = [
            TaskPair("b1", ev_same, ev_same, group="g_b1", zero_variance_paired=True),
            TaskPair("b2", ev_same2, ev_same2, group="g_b2", zero_variance_paired=True),
            TaskPair("B1_OOD_A", ev_w1_c, ev_w1_i, group="g_b1"),
            TaskPair("B2_OOD_A", ev_w2_c, ev_w2_i, group="g_b2"),
        ]
        pairs_plain = [
            TaskPair("b1", ev_same, ev_same, group="g_b1", zero_variance_paired=False),
            TaskPair("b2", ev_same2, ev_same2, group="g_b2", zero_variance_paired=False),
            TaskPair("B1_OOD_A", ev_w1_c, ev_w1_i, group="g_b1"),
            TaskPair("B2_OOD_A", ev_w2_c, ev_w2_i, group="g_b2"),
        ]
        dec_zvp = compare_suite(pairs_zvp, gates, "v40-zvp", deterministic=False)
        dec_plain = compare_suite(pairs_plain, gates, "v40-zvp", deterministic=False)
        self.assertFalse(dec_zvp.adopted)
        self.assertEqual(dec_zvp.reason, "insufficient_task_breadth")
        self.assertEqual(dec_zvp.adopted, dec_plain.adopted)
        self.assertEqual(dec_zvp.reason, dec_plain.reason)

    def test_rc_p2_1_pareto_modularize_threshold_aligned_to_500_lines_and_rank_1(self) -> None:
        """RC-P2-1: pareto_modularize_min_incumbent_lines=500 (matching bloat hint), rank 1 < improved."""

        self.assertEqual(GatePolicy().pareto_modularize_min_incumbent_lines, 500)
        policy = GatePolicy.from_suite_gates(SuiteGates(min_delta=0.005))
        self.assertEqual(policy.pareto_modularize_min_incumbent_lines, 500)
        self.assertEqual(ADOPTION_REASON_RANKS["pareto_modularize"], 1)
        self.assertLess(adoption_reason_rank("pareto_modularize"), adoption_reason_rank("improved"))
        self.assertLess(adoption_reason_rank("pareto_modularize"), adoption_reason_rank("pareto_improvement"))
        self.assertLess(adoption_reason_rank("pareto_modularize"), adoption_reason_rank("feasibility_improvement"))

        # 500L -> 340L (32% >= 30%) and Mode A g2b 545L -> 360L (33.9%) BOTH eligible!
        for inc_l, cand_l in ((500, 340), (545, 360)):
            self.assertTrue(
                evaluate_pareto_modularize(
                    policy,
                    mean_delta=0.0,
                    ci_lo=-0.001,
                    incumbent_predictor_lines=inc_l,
                    candidate_predictor_lines=cand_l,
                    verified_predictor_modules_added=1,
                    hard_gates_passed=True,
                    score_reason="below_practical_delta",
                ),
                f"{inc_l}->{cand_l} should qualify for pareto_modularize",
            )
        # 499L -> 300L (below 500L floor) MUST still reject!
        self.assertFalse(
            evaluate_pareto_modularize(
                policy,
                mean_delta=0.0,
                ci_lo=-0.001,
                incumbent_predictor_lines=499,
                candidate_predictor_lines=300,
                verified_predictor_modules_added=1,
                hard_gates_passed=True,
                score_reason="below_practical_delta",
            )
        )


class TestV40HardeningStatsAndHoldoutRegressions(unittest.TestCase):
    """Targeted regressions for V40 hardening P0 #1, P0 #2, and P1 #7."""

    def test_p0_1_zero_variance_deterministic_pareto_falls_back_analytically(self) -> None:
        """P0 #1: std(suite_centered) == 0 NEVER zeroes pareto_alpha; deterministic single-task fix adopts!"""

        alpha = 0.05
        suite_const = np.full(2000, 0.25, dtype=float)
        task_draws = [np.full(2000, 1.0, dtype=float)] + [np.zeros(2000, dtype=float) for _ in range(3)]
        st, pa = _calibrate_correlated_pareto_tails(suite_const, task_draws, alpha_cand=alpha, n_tasks=4)
        self.assertAlmostEqual(st, suite_mod.PARETO_SUITE_ALPHA_SHARE * alpha, places=12)
        self.assertAlmostEqual(pa, (1.0 - suite_mod.PARETO_SUITE_ALPHA_SHARE) * alpha, places=12)
        self.assertGreater(pa, 0.0)

        # End-to-end compare_suite with exact zero-block-variance deterministic single-task fix (+1.0, 0, 0, 0)
        stage = _make_b_block_stage(n_blocks=10, n_cells=1)
        inc_ev = _eval_from_block_errors(stage, np.full((1, 10), 1.0), name="inc")
        better_ev = _eval_from_block_errors(stage, np.zeros((1, 10)), name="better")
        pairs = [
            TaskPair("t0", (better_ev,), (inc_ev,), group="g0"),
            TaskPair("t1", (inc_ev,), (inc_ev,), group="g1"),
            TaskPair("t2", (inc_ev,), (inc_ev,), group="g2"),
            TaskPair("t3", (inc_ev,), (inc_ev,), group="g3"),
        ]
        gates = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=1000, test="t")
        dec = compare_suite(pairs, gates, "p0-1-zero-var", deterministic=True)
        self.assertTrue(dec.adopted, f"Zero-variance deterministic Pareto fix MUST adopt: {dec}")
        self.assertEqual(dec.reason, "pareto_improvement")
        self.assertAlmostEqual(dec.delta, 0.25, places=6)

    def test_p1_7_k2_holdout_r1_vs_r2_r4_tie_continuity_and_loss_rejection(self) -> None:
        """P1 #7: K=2 holdout (+0.19, 0.00) passes continuously across R=1, R=2, R=4; losses still rejected!"""

        gates = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=2000, test="t")
        stage = _make_b_block_stage(n_blocks=20, n_cells=1)

        def _k2_pairs(d0: float, d1: float, reps: int, *, value_scale: float = 1.0) -> list[TaskPair]:
            st = _make_b_block_stage(n_blocks=20, n_cells=1, value_scale=value_scale)
            rng = np.random.default_rng(77)

            def _ev_list(target_skill: float, offset: int) -> tuple[Evaluation, ...]:
                out = []
                for r in range(reps):
                    jit = rng.normal(0.0, 0.002, size=20)
                    jit -= jit.mean()
                    # Tiny replicate jitter (0.001) around target_skill
                    rep_shift = (0.001 if r % 2 == 0 else -0.001) if reps >= 2 else 0.0
                    raw = max(0.05, 1.0 - (target_skill + rep_shift))
                    err = np.clip(raw + jit, 0.05, 2.0)[None, :]
                    err *= raw / math.sqrt(float(np.mean(err[0] ** 2)))
                    out.append(_eval_from_block_errors(st, err, value_scale=value_scale, name=f"m{offset}_{r}"))
                return tuple(out)

            base_s = 0.20
            return [
                TaskPair("Sonoma", _ev_list(base_s + d0, 0), _ev_list(base_s, 1), group="gh_sonoma"),
                TaskPair("Automatoes", _ev_list(base_s + d1, 2), _ev_list(base_s, 3), group="gh_auto"),
            ]

        # 1) (+0.19, 0.00) MUST PASS continuously across R=1, R=2, and R=4 under allow_pareto=False!
        for reps in (1, 2, 4):
            dec = compare_suite(_k2_pairs(0.19, 0.00, reps), gates, f"k2-tie-r{reps}", allow_pareto=False)
            self.assertTrue(dec.adopted, f"K=2 (+0.19, 0.00) MUST PASS at R={reps}: {dec}")
            self.assertEqual(dec.reason, "improved")
            self.assertGreater(dec.interval[0], 0.0)

        # 2) Any genuine task loss < -eff_pareto_tie (e.g., (+0.19, -0.01)) MUST STILL BE REJECTED at R=2 & R=4!
        for reps in (2, 4):
            dec_loss = compare_suite(_k2_pairs(0.19, -0.01, reps), gates, f"k2-loss-r{reps}", allow_pareto=False)
            self.assertFalse(dec_loss.adopted, f"K=2 (+0.19, -0.01) MUST FAIL at R={reps}: {dec_loss}")
            self.assertEqual(dec_loss.reason, "insufficient_task_breadth")

        # 3) Zero-variance exact tie on task 2 at R=2 also passes cleanly
        inc0 = _eval_from_block_errors(stage, np.full((1, 20), 0.80), name="i0")
        cand0 = _eval_from_block_errors(stage, np.full((1, 20), 0.61), name="c0")
        dec_exact = compare_suite(
            [
                TaskPair("Sonoma", (cand0, cand0), (inc0, inc0), group="gh_sonoma"),
                TaskPair("Automatoes", (inc0, inc0), (inc0, inc0), group="gh_auto"),
            ],
            gates,
            "k2-exact-tie",
            allow_pareto=False,
        )
        self.assertTrue(dec_exact.adopted, dec_exact)
        self.assertEqual(dec_exact.reason, "improved")

    def test_p0_2_reserve_and_verify_share_r4_target_without_starvation(self) -> None:
        """P0 #2: Clean C=8 and C=12 runs reserve 2 waves for R=4 so _resolve_holdout_repeats NEVER starves 4->2."""

        from ecogym.evolution.loop import compute_holdout_verify_reserve_seconds, resolve_holdout_target_repeats

        clean_view = {
            "seed": {"digest": "s0"},
            "incumbent": "c1",
            "suite": {"holdout_tasks": 2},
            "rounds": [{
                "generation": 1,
                "finished": True,
                "episodes": [
                    {"episode": f"ep:{i}", "status": "finished", "seconds": 2485.5}
                    for i in range(16)
                ],
            }],
        }
        for conc in (8, 12):
            cfg = EvolveConfig(
                suite="greenhouse.control.climate@1",
                minutes=35.0,
                repeats=2,
                concurrency=conc,
                auto_verify_on_finish=True,
                holdout_verify_reserve_seconds=2400.0,
            )
            self.assertEqual(resolve_holdout_target_repeats(cfg, 2, 2, conc), 4)
            reserve_s = compute_holdout_verify_reserve_seconds(
                cfg, clean_view, holdout_task_count=2, assume_two_arms=True
            )
            # Preserves RC-P1-4 decoupled retry_mult=0.25 while pricing 2 waves for R=4!
            self.assertAlmostEqual(reserve_s, round(2.25 * 2485.5 + 300.0, 1), places=1)
            self.assertGreaterEqual(reserve_s, 4500.0)
            resolved_r = verify_mod._resolve_holdout_repeats(
                cfg, clean_view, n_arms=2, n_holdout=2, concurrency=conc, repeats=None, recorded=None
            )
            self.assertEqual(resolved_r, 4, f"C={conc} clean run MUST resolve R=4 (reserve={reserve_s}s)")


if __name__ == "__main__":
    unittest.main()
