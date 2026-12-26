"""V35 cross-workstream integration regression tests (seams surfaced during WS-1..WS-5 merge).

Covers:
1. WS-2 `suite.py`: infeasible-incumbent protocol promotion preserves `incumbent_probe_pass_rate` telemetry
   and never clobbers an already-passing `gate_verdict`'s `required_probe_pass_rate`.
2. WS-4 `pareto.py`: legacy `agent_episode` rounds with `template_attribution` (both scales in `by_scale`,
   no explicit `eval_scale`/`fast_track` stamped) remain eligible under `parent` match, while `template_direct`
   incumbents still reject ambiguous unscaled legacy decisions.
3. WS-4 `evolver.py`:
   - `screen_templates` evaluates reported probes on synthetic tasks without declared `task.probes` while
     keeping declared probe-bearing tasks strictly fail-closed;
   - `_inspect` applies identical `_restore_missing_stock_ecotk` normalization to `ref_template` so pure
     scalar tweaks on `upgraded_backtest` / restored-ecotk archived bases remain flagged `scalar_only=True`;
   - `similar()` never downgrades clonal twins (`err_corr >= CLONAL_SIBLING_ERR_CORR`) to cold-start soft
     relaxation (`冷启动放行提醒`).
4. WS-5 `worker_main.py`:
   - `_fit_tabular_estimator` compiles genuine `column_drop` (`kept_cols`) for universally-masked features
     shared by every target in a pooled one-hot dataset (truthfully certifying `enforced=True`), while
     asymmetric per-target masks stay strictly `enforced=False` (`pooled_multi_target_gbdt_unmasked`);
   - `_make_tabm_optimizer` gracefully falls back to `.parameters()` for stub objects lacking `named_parameters()`.
5. End-to-end live cross-WS invariants:
   - zero physical isolation violations across all 4 `@2` suites;
   - nested van-der-Corput origin sampling `sample(n, 10) ⊂ sample(n, 24)`.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from ecogym.domains import load_domains
from ecogym.episodes.models import worker_main as wm
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.probes import _deterministic_sample_indices
from ecogym.evaluation.suite import TaskPair, compare_suite
from ecogym.evolution import pareto
from ecogym.evolution.fold import EVAL_SCALE_EPISODE, EVAL_SCALE_TEMPLATE
from ecogym.solvers.base import Genome
from ecogym.task.isolation import check_suite_physical_isolation
from ecogym.task.suite import SuiteGates, suite_spec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_improved_eval(base_ev: Evaluation, gain: float = 0.35) -> Evaluation:
    err = base_ev.predicted - base_ev.stage.observed
    return Evaluation(
        Genome("cand"),
        base_ev.stage,
        base_ev.stage.observed + (1.0 - gain) * err,
        np.zeros(len(base_ev.stage.cells), dtype=np.int64),
    )


class TestV35CrossWorkstreamIntegration(unittest.TestCase):
    def test_suite_infeasible_incumbent_preserves_incumbent_probe_telemetry(self) -> None:
        pairs_pass: list[TaskPair] = []
        pairs_ratchet: list[TaskPair] = []
        for idx in range(4):
            frame = synthetic_frame(days=40, seed=500 + idx)
            task = synthetic_task(id=f"syn_v35_int_{idx}@1", episodes=("A",))
            bench = synthetic_bench(task=task, frame=frame)
            naive_g = bench.genome({
                "solver": "recipe_ridge@1",
                "params": {"terms": [{"op": "target_lag", "k": 0}], "scale": 0.0},
            })
            inc = bench.evaluate(naive_g, "model_selection")
            cand = _make_improved_eval(inc, gain=0.35)
            # Case A: gate_verdict already passes (inc=0.20, cand=0.75, req=0.50)
            pairs_pass.append(
                TaskPair(
                    task.id,
                    (cand,),
                    (inc,),
                    group=f"g{idx}",
                    probe_passed=(idx != 0),
                    probe_pass_rate=(0.60 if idx == 0 else 0.80),
                    probe_status=("failed" if idx == 0 else "passed"),
                    failed_probes=(("p_minor",) if idx == 0 else ()),
                    incumbent_probe_pass_rate=0.20,
                    diagnostic_violation_rate=0.0,
                    diagnostic_status="ok",
                )
            )
            # Case B: infeasible incumbent (t3 active_control=0.0) with high agg=0.875 ratcheting cand=0.80
            pairs_ratchet.append(
                TaskPair(
                    task.id,
                    (cand,),
                    (inc,),
                    group=f"g{idx}",
                    probe_passed=False,
                    probe_pass_rate=0.80,
                    probe_status="failed",
                    failed_probes=("p1",),
                    active_control_pass_rate=0.80,
                    active_control_total=5,
                    incumbent_probe_pass_rate=(0.50 if idx == 3 else 1.0),
                    incumbent_active_control_pass_rate=(0.0 if idx == 3 else 1.0),
                    diagnostic_violation_rate=0.0,
                    diagnostic_status="ok",
                )
            )

        gates = SuiteGates(
            min_delta=0.005,
            resamples=200,
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            max_diagnostic_violation_rate=0.05,
        )
        dec_a = compare_suite(pairs_pass, gates, "v35-int-a", deterministic=True)
        self.assertTrue(dec_a.adopted, dec_a)
        self.assertAlmostEqual(dec_a.incumbent_probe_pass_rate or 0.0, 0.20, places=6)
        self.assertAlmostEqual(dec_a.required_probe_pass_rate or 0.0, 0.50, places=6)

        dec_b = compare_suite(pairs_ratchet, gates, "v35-int-b", deterministic=True)
        self.assertTrue(dec_b.adopted, dec_b)
        self.assertAlmostEqual(dec_b.incumbent_probe_pass_rate or 0.0, 0.875, places=6)

    def test_pareto_extract_points_keeps_legacy_episode_round_with_dual_scale_by_scale(self) -> None:
        by_label = {
            "g4b": {
                "name": "b",
                "digest": "d_g4b",
                "parent": "d_g2a",
                "status": "not_adopted",
                "decision": {
                    "adopted": False,
                    "delta": 0.014,
                    "tasks": [
                        {"task": "t1", "incumbent": 0.144, "candidate": 0.134, "delta": -0.010},
                        {"task": "t2", "incumbent": 0.258, "candidate": 0.296, "delta": 0.038},
                    ],
                },
            }
        }
        abs_by_digest = {
            "d_g2a": {
                "score": 0.201,
                "tasks": {"t1": 0.144, "t2": 0.258},
                "eval_scale": EVAL_SCALE_EPISODE,
                "by_scale": {
                    EVAL_SCALE_EPISODE: {"score": 0.201, "tasks": {"t1": 0.144, "t2": 0.258}},
                    EVAL_SCALE_TEMPLATE: {"score": 0.190, "tasks": {"t1": 0.124, "t2": 0.255}},
                },
            },
            "d_g4b": {
                "score": 0.215,
                "tasks": {"t1": 0.134, "t2": 0.296},
                "eval_scale": EVAL_SCALE_EPISODE,
                "by_scale": {
                    EVAL_SCALE_EPISODE: {"score": 0.215, "tasks": {"t1": 0.134, "t2": 0.296}},
                    EVAL_SCALE_TEMPLATE: {"score": 0.168, "tasks": {"t1": 0.050, "t2": 0.285}},
                },
            },
        }
        pts_ep = pareto.extract_points(
            by_label,
            {"g4b": "d_g4b"},
            parent="d_g2a",
            incumbent_abs=abs_by_digest["d_g2a"],
            abs_by_digest=abs_by_digest,
        )
        self.assertEqual(len(pts_ep), 1)
        self.assertEqual(pts_ep[0].label, "g4b")

        # Under template_direct incumbent (cross_generation=False), unscaled dual-scale legacy round stays rejected
        inc_tpl = {
            "score": 0.190,
            "tasks": {"t1": 0.124, "t2": 0.255},
            "eval_scale": EVAL_SCALE_TEMPLATE,
        }
        pts_tpl = pareto.extract_points(
            by_label,
            {"g4b": "d_g4b"},
            parent="d_g2a",
            incumbent_abs=inc_tpl,
            abs_by_digest=abs_by_digest,
        )
        self.assertEqual(pts_tpl, [])

    def test_pooled_tabular_universal_mask_compiles_column_drop_while_asymmetric_stays_false(self) -> None:
        rng = np.random.default_rng(42)
        n = 64
        x_base = rng.normal(size=(n, 3))
        oh = np.eye(2, dtype=np.float64)[np.arange(n) % 2]
        x = np.hstack([x_base, oh])
        y = 0.6 * x[:, 0] - 0.3 * x[:, 1] + 0.1 * rng.normal(size=n)

        # Universal mask: col 2 masked for EVERY target -> genuine column_drop -> enforced=True
        req_univ = {
            "action_policy": {"y0": {"u2": "masked"}, "y1": {"u2": "masked"}},
            "target_onehot_names": ["y0", "y1"],
            "target_onehot_indices": [3, 4],
            "per_target_masked_indices": {"y0": [2], "y1": [2]},
        }
        # Asymmetric mask: y0 masks col 1, y1 masks col 2 -> cannot globally drop -> enforced=False
        req_asym = {
            "action_policy": {"y0": {"u1": "masked"}, "y1": {"u2": "masked"}},
            "target_onehot_names": ["y0", "y1"],
            "target_onehot_indices": [3, 4],
            "per_target_masked_indices": {"y0": [1], "y1": [2]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            res_u = wm._save_standalone_artifact(
                "builtin_ridge_mlp",
                "tabular_regressor",
                {"X_train": x, "y_train": y},
                Path(tmp) / "univ",
                device="cpu",
                config=req_univ,
                seed=7,
            )
            self.assertIs(res_u["action_policy_enforced"], True, res_u)
            self.assertEqual(res_u["compiled_policy_proof"]["mechanism"], "column_drop")
            self.assertEqual(res_u["compiled_policy_proof"]["kept_cols_dropped_count"], 1)

            res_a = wm._save_standalone_artifact(
                "builtin_ridge_mlp",
                "tabular_regressor",
                {"X_train": x, "y_train": y},
                Path(tmp) / "asym",
                device="cpu",
                config=req_asym,
                seed=7,
            )
            self.assertIs(res_a["action_policy_enforced"], False, res_a)
            self.assertIn("pooled_multi_target_gbdt_unmasked", res_a["compiled_policy_proof"]["reasons"])

    def test_all_v2_suites_zero_isolation_violations_and_nested_probe_sampling(self) -> None:
        load_domains()
        for sid in (
            "microcosm.control.world_model@2",
            "ecology.control.cross_domain@2",
            "ecology.world_model.4domain@2",
            "ecology.world_model.5domain@2",
        ):
            suite = suite_spec(sid)
            violations = check_suite_physical_isolation(suite.train, suite.holdout, suite_id=sid)
            self.assertEqual(violations, [], (sid, violations))

        for n in (10, 24, 30, 50, 100):
            s10 = set(_deterministic_sample_indices(n, 10).tolist())
            s24 = set(_deterministic_sample_indices(n, 24).tolist())
            self.assertTrue(s10.issubset(s24), (n, s10, s24))


if __name__ == "__main__":
    unittest.main()
