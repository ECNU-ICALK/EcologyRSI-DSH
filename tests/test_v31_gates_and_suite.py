"""V31 WS-1 unit & regression tests for ``evaluation/gates.py`` and ``evaluation/suite.py``.

Covers every V31 Pillar 1 and Pillar 2 (``gates.py`` / ``suite.py``) invariant:
1. ``GatePolicy.effective_probe_target``:
   - Exact keyword-only signature preserved;
   - Strictly monotonic in ``candidate_local_score`` (inverted ``>= anchor_score_floor`` cliff deleted);
   - Naive-seed escape (``incumbent_is_naive_template=True``) uses protocol floor only in ``outer`` /
     ``relay`` modes (zero episode-probe ratchet) and applies ``screen_jitter_tol`` down to
     ``CALIBRATED_PROBE_FLOOR`` in ``screen`` mode;
   - Non-naive incumbent (``incumbent_is_naive_template=False``) retains matched-scale calibrated
     non-regression in ``outer`` / ``relay`` and applies ``screen_jitter_tol`` down to
     ``CALIBRATED_PROBE_FLOOR`` in ``screen`` mode.
2. ``evaluate_candidate_gates``:
   - Naive-seed escape (e.g. ``84.7%`` candidate vs ``95.3%`` seed episode probes -> PASSES at ``0.70``);
   - Screen jitter (``0.638`` / ``0.685`` PASS with ``screen_probe_below_outer_target`` warning at
     ``floor=0.60``) vs outer/relay strictness (``0.70`` FAIL) vs screen ``0.55 < 0.60`` FAIL;
   - Single-group active-control floor closed (``required_ac_rate = base_auto_floor = 0.50`` whenever
     ``active_ctrl_agg is not None`` and ``inc_ac_agg is None``): ``20%`` and ``47.5%`` active-control
     hard-blocked, per-group ``< 50%`` floor preserved, ``0.0%`` collapse & dropped metadata fail-closed;
   - ``incumbent_diagnostics`` preserved for ``skipped_empty`` anti-spoofing when
     ``incumbent_is_naive_template=True``;
   - ``local_smoke_degraded`` demoted from ``blockers`` to ``warnings`` while preserving
     ``verdict.local_degraded``.
3. ``suite.evaluate_probe_gate`` and ``suite.compare_suite``:
   - Clean forwarding of ``incumbent_is_naive_template`` to ``evaluate_candidate_gates(..., mode="outer")``;
   - Seed escape adoption (``84.7%`` vs ``95.3%``) vs non-naive ratchet rejection vs single-group
     active-control hard block vs intact statistical FWER/practical-delta gates.
"""

from __future__ import annotations

import inspect
import unittest

import numpy as np

from ecogym.evaluation.gates import (
    CALIBRATED_PROBE_FLOOR,
    CALIBRATED_PROBE_RATCHET_CAP,
    GatePolicy,
    evaluate_candidate_gates,
)
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.suite import TaskPair, compare_suite, evaluate_probe_gate
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _eval_with_error_scale(stage, scale: float, *, name: str) -> Evaluation:
    """Create a deterministic Evaluation with skill ``1 - scale`` relative to baseline."""
    err = stage.observed - stage.baseline
    predicted = stage.observed - float(scale) * err
    missing = np.zeros(len(stage.cells), dtype=np.int64)
    return Evaluation(Genome(name), stage, predicted, missing)


class TestV31EffectiveProbeTarget(unittest.TestCase):
    def test_signature_preserved_exact_keyword_only(self) -> None:
        sig = inspect.signature(GatePolicy.effective_probe_target)
        params = list(sig.parameters.values())
        self.assertEqual(params[0].name, "self")
        expected_kw = [
            ("incumbent_pass_rate", None),
            ("incumbent_episode_pass_rate", None),
            ("incumbent_is_naive_template", False),
            ("candidate_local_score", None),
            ("anchor_score_floor", 0.15),
            ("mode", "outer"),
            ("bootstrap_floor", None),
            ("screen_jitter_tol", 0.0),
        ]
        kw_params = params[1:]
        self.assertEqual([(p.name, p.default) for p in kw_params], expected_kw)
        for p in kw_params:
            self.assertEqual(p.kind, inspect.Parameter.KEYWORD_ONLY, p.name)

    def test_monotonic_in_candidate_local_score_no_penalty_cliff(self) -> None:
        policy = GatePolicy(
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            probe_ratchet_cap=CALIBRATED_PROBE_RATCHET_CAP,
        )
        scores = [None, -0.10, 0.02, 0.10, 0.149, 0.15, 0.22, 0.30, 0.75]
        for is_naive in (True, False):
            for mode in ("outer", "relay", "screen", "bootstrap"):
                for j_tol in (0.0, 0.10):
                    targets = [
                        policy.effective_probe_target(
                            incumbent_pass_rate=0.0 if is_naive else 0.85,
                            incumbent_episode_pass_rate=0.953,
                            incumbent_is_naive_template=is_naive,
                            candidate_local_score=sc,
                            anchor_score_floor=0.15,
                            mode=mode,
                            bootstrap_floor=0.55 if mode == "bootstrap" else None,
                            screen_jitter_tol=j_tol,
                        )
                        for sc in scores
                    ]
                    self.assertEqual(len(set(targets)), 1, (is_naive, mode, j_tol, targets))

    def test_naive_seed_escape_protocol_floor_only_and_screen_jitter(self) -> None:
        policy = GatePolicy(
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            probe_ratchet_cap=0.90,
        )
        # Outer & relay ignore incumbent_pass_rate, incumbent_episode_pass_rate, bootstrap_floor, and screen_jitter_tol
        for mode in ("outer", "relay"):
            target = policy.effective_probe_target(
                incumbent_pass_rate=0.953,
                incumbent_episode_pass_rate=0.953,
                incumbent_is_naive_template=True,
                candidate_local_score=0.30,
                mode=mode,
                bootstrap_floor=0.50,
                screen_jitter_tol=0.10,
            )
            self.assertAlmostEqual(target, 0.70)

        # Screen mode with jitter=0.10 drops 0.70 -> 0.60; jitter=0.0 stays at 0.70
        self.assertAlmostEqual(
            policy.effective_probe_target(
                incumbent_pass_rate=0.953,
                incumbent_episode_pass_rate=0.953,
                incumbent_is_naive_template=True,
                candidate_local_score=0.30,
                mode="screen",
                screen_jitter_tol=0.10,
            ),
            0.60,
        )
        self.assertAlmostEqual(
            policy.effective_probe_target(
                incumbent_pass_rate=0.953,
                incumbent_episode_pass_rate=0.953,
                incumbent_is_naive_template=True,
                mode="screen",
                screen_jitter_tol=0.0,
            ),
            0.70,
        )
        # Screen mode with bootstrap_floor uses bootstrap_floor as base and never drops below CALIBRATED_PROBE_FLOOR
        self.assertAlmostEqual(
            policy.effective_probe_target(
                incumbent_is_naive_template=True,
                mode="screen",
                bootstrap_floor=0.55,
                screen_jitter_tol=0.10,
            ),
            CALIBRATED_PROBE_FLOOR,
        )
        # Bootstrap mode uses bootstrap_floor if given, else min_probe_pass_rate
        self.assertAlmostEqual(
            policy.effective_probe_target(
                incumbent_is_naive_template=True,
                mode="bootstrap",
                bootstrap_floor=0.55,
            ),
            0.55,
        )
        self.assertAlmostEqual(
            policy.effective_probe_target(incumbent_is_naive_template=True, mode="bootstrap"),
            0.70,
        )
        # Custom low min_rate < CALIBRATED_PROBE_FLOOR is never raised by screen_jitter_tol
        low_policy = GatePolicy(require_probes=True, min_probe_pass_rate=0.40)
        self.assertAlmostEqual(
            low_policy.effective_probe_target(
                incumbent_is_naive_template=True,
                mode="screen",
                screen_jitter_tol=0.10,
            ),
            0.40,
        )

    def test_non_naive_incumbent_ratchet_and_screen_jitter(self) -> None:
        policy = GatePolicy(
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            probe_ratchet_cap=0.90,
        )
        # Outer & relay keep exact calibrated ratchet (ignoring screen_jitter_tol)
        for mode in ("outer", "relay"):
            self.assertAlmostEqual(
                policy.effective_probe_target(incumbent_pass_rate=0.859, mode=mode, screen_jitter_tol=0.10),
                0.839,
            )
            self.assertAlmostEqual(
                policy.effective_probe_target(incumbent_pass_rate=0.98, mode=mode),
                0.90,
            )
            self.assertAlmostEqual(
                policy.effective_probe_target(incumbent_pass_rate=0.40, mode=mode),
                0.50,
            )
            # Falls back to incumbent_episode_pass_rate only when incumbent_pass_rate is None
            self.assertAlmostEqual(
                policy.effective_probe_target(incumbent_episode_pass_rate=0.86, mode=mode),
                0.84,
            )

        # Screen mode applies screen_jitter_tol down to CALIBRATED_PROBE_FLOOR (0.50), even below min_rate (0.70)
        self.assertAlmostEqual(
            policy.effective_probe_target(incumbent_pass_rate=0.859, mode="screen", screen_jitter_tol=0.10),
            0.739,
        )
        self.assertAlmostEqual(
            policy.effective_probe_target(incumbent_pass_rate=0.70, mode="screen", screen_jitter_tol=0.10),
            0.60,
        )
        self.assertAlmostEqual(
            policy.effective_probe_target(incumbent_pass_rate=0.55, mode="screen", screen_jitter_tol=0.10),
            CALIBRATED_PROBE_FLOOR,
        )

        # Strict & disabled policies
        strict = GatePolicy(require_probes=True, min_probe_pass_rate=None)
        self.assertEqual(strict.effective_probe_target(incumbent_is_naive_template=True, mode="outer"), 1.0)
        self.assertEqual(strict.effective_probe_target(mode="bootstrap", bootstrap_floor=0.60), 0.60)
        off = GatePolicy(require_probes=False, min_probe_pass_rate=0.70)
        self.assertIsNone(off.effective_probe_target(incumbent_is_naive_template=True, mode="outer"))


class TestV31EvaluateCandidateGates(unittest.TestCase):
    def test_naive_seed_escape_passes_847_vs_953_while_non_naive_blocks(self) -> None:
        """Reproduces V25 MC2 A 307e9ec9 seed escape: 84.7% candidate vs 95.3% naive-seed episode probes."""
        policy = GatePolicy(
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            probe_ratchet_cap=0.90,
            max_diagnostic_violation_rate=0.05,
        )
        cand_probes = {
            "t1": {
                "probe_pass_rate": 0.847,
                "probe_status": "failed",
                "active_control_total": 10,
                "active_control_passed": 8,
                "active_control_pass_rate": 0.80,
            },
            "t2": {
                "probe_pass_rate": 0.847,
                "probe_status": "failed",
                "active_control_total": 10,
                "active_control_passed": 8,
                "active_control_pass_rate": 0.80,
            },
        }
        seed_ep_probes = {
            "t1": {
                "probe_pass_rate": 0.953,
                "probe_status": "failed",
                "active_control_total": 10,
                "active_control_passed": 10,
                "active_control_pass_rate": 1.0,
            },
            "t2": {
                "probe_pass_rate": 0.953,
                "probe_status": "failed",
                "active_control_total": 10,
                "active_control_passed": 9,
                "active_control_pass_rate": 0.90,
            },
        }
        diags = {
            "t1": {"violation_rate": 0.0, "diagnostic_status": "ok"},
            "t2": {"violation_rate": 0.0, "diagnostic_status": "ok"},
        }

        v_escape = evaluate_candidate_gates(
            cand_probes,
            diags,
            policy,
            task_groups={"t1": "grp_a", "t2": "grp_a"},
            incumbent_probes=seed_ep_probes,
            incumbent_active_control_pass_rate=0.95,
            incumbent_group_active_control_rates={"grp_a": 0.95},
            incumbent_is_naive_template=True,
            mode="outer",
        )
        self.assertTrue(v_escape.ok, v_escape)
        self.assertTrue(v_escape.probe_passed)
        self.assertAlmostEqual(v_escape.required_probe_pass_rate, 0.70)
        self.assertAlmostEqual(v_escape.required_active_control_pass_rate, 0.50)
        self.assertIsNone(v_escape.incumbent_probe_pass_rate)
        self.assertIsNone(v_escape.incumbent_active_control_pass_rate)

        # Against a real non-naive incumbent at 0.953 -> ratchet cap 0.90 still blocks 0.847!
        v_real_inc = evaluate_candidate_gates(
            cand_probes,
            diags,
            policy,
            task_groups={"t1": "grp_a", "t2": "grp_a"},
            incumbent_probes=seed_ep_probes,
            incumbent_active_control_pass_rate=0.95,
            incumbent_group_active_control_rates={"grp_a": 0.95},
            incumbent_is_naive_template=False,
            mode="outer",
        )
        self.assertFalse(v_real_inc.ok)
        self.assertFalse(v_real_inc.probe_passed)
        self.assertAlmostEqual(v_real_inc.required_probe_pass_rate, 0.90)
        self.assertAlmostEqual(v_real_inc.required_active_control_pass_rate, 0.90)

    def test_screen_jitter_warning_vs_outer_and_relay_strictness(self) -> None:
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)

        for rate in (0.638, 0.685):
            probes = {
                "t1": {
                    "probe_pass_rate": rate,
                    "probe_status": "failed",
                    "active_control_total": 10,
                    "active_control_passed": 7,
                    "active_control_pass_rate": 0.70,
                }
            }
            # Screen with jitter=0.10 -> floor=0.60 -> PASSES with advisory warning
            v_screen = evaluate_candidate_gates(
                probes,
                None,
                policy,
                incumbent_is_naive_template=True,
                mode="screen",
                screen_jitter_tol=0.10,
            )
            self.assertTrue(v_screen.ok, (rate, v_screen))
            self.assertAlmostEqual(v_screen.required_probe_pass_rate, 0.60)
            self.assertTrue(
                any("screen_probe_below_outer_target:" in w for w in v_screen.warnings),
                v_screen.warnings,
            )

            # Outer -> strict 0.70 -> FAILS
            v_outer = evaluate_candidate_gates(
                probes,
                None,
                policy,
                incumbent_is_naive_template=True,
                mode="outer",
                screen_jitter_tol=0.10,
            )
            self.assertFalse(v_outer.ok, rate)
            self.assertAlmostEqual(v_outer.required_probe_pass_rate, 0.70)

            # Relay -> strict 0.70 -> FAILS
            v_relay = evaluate_candidate_gates(
                probes,
                None,
                policy,
                incumbent_is_naive_template=True,
                mode="relay",
                screen_jitter_tol=0.10,
            )
            self.assertFalse(v_relay.ok, rate)
            self.assertAlmostEqual(v_relay.required_probe_pass_rate, 0.70)

        # Screen below 0.60 (0.55) -> HARD-BLOCKED
        v_low = evaluate_candidate_gates(
            {
                "t1": {
                    "probe_pass_rate": 0.55,
                    "probe_status": "failed",
                    "active_control_total": 10,
                    "active_control_passed": 6,
                    "active_control_pass_rate": 0.60,
                }
            },
            None,
            policy,
            incumbent_is_naive_template=True,
            mode="screen",
            screen_jitter_tol=0.10,
        )
        self.assertFalse(v_low.ok)
        self.assertAlmostEqual(v_low.required_probe_pass_rate, 0.60)

        # Screen >= unjittered outer target (0.72 >= 0.70) -> PASSES with NO below-outer warning
        v_clean = evaluate_candidate_gates(
            {
                "t1": {
                    "probe_pass_rate": 0.72,
                    "probe_status": "failed",
                    "active_control_total": 10,
                    "active_control_passed": 7,
                    "active_control_pass_rate": 0.70,
                }
            },
            None,
            policy,
            incumbent_is_naive_template=True,
            mode="screen",
            screen_jitter_tol=0.10,
        )
        self.assertTrue(v_clean.ok)
        self.assertFalse(any("screen_probe_below_outer_target:" in w for w in v_clean.warnings))

        # Non-naive screen jitter: inc=0.85 -> outer=0.83, screen(0.10)=0.73 -> 0.76 passes w/ warning
        v_nn_screen = evaluate_candidate_gates(
            {
                "t1": {
                    "probe_pass_rate": 0.76,
                    "probe_status": "failed",
                    "active_control_total": 10,
                    "active_control_passed": 8,
                    "active_control_pass_rate": 0.80,
                }
            },
            None,
            policy,
            incumbent_probes={"t1": {"probe_pass_rate": 0.85}},
            incumbent_is_naive_template=False,
            mode="screen",
            screen_jitter_tol=0.10,
        )
        self.assertTrue(v_nn_screen.ok, v_nn_screen)
        self.assertAlmostEqual(v_nn_screen.required_probe_pass_rate, 0.73)
        self.assertIn("screen_probe_below_outer_target:0.7600<0.8300", v_nn_screen.warnings)

    def test_single_group_active_control_floor_blocks_20pct_and_below_50pct_physical_floors(self) -> None:
        """Closes L895-904 hole: 100% invariance + 20% active-control on single-group seed escape MUST HARD-BLOCK."""
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05)

        # 1) Single-group naive seed escape: overall=0.80 >= 0.70, active_control=0.20 < 0.50 -> HARD-BLOCKED!
        for groups in ({"t1": "grp_only"}, None):
            v_block = evaluate_candidate_gates(
                {
                    "t1": {
                        "probe_pass_rate": 0.80,
                        "probe_status": "failed",
                        "active_control_total": 5,
                        "active_control_passed": 1,
                        "active_control_pass_rate": 0.20,
                    }
                },
                {"t1": {"violation_rate": 0.0, "diagnostic_status": "ok"}},
                policy,
                task_groups=groups,
                incumbent_probes={
                    "t1": {"probe_pass_rate": 0.95, "active_control_pass_rate": 0.95, "active_control_total": 5}
                },
                incumbent_is_naive_template=True,
                mode="outer",
            )
            self.assertFalse(v_block.ok, groups)
            self.assertFalse(v_block.probe_passed)
            self.assertAlmostEqual(v_block.required_active_control_pass_rate, 0.50)
            self.assertTrue(
                any("probe_active_control_regression:0.20<0.50" in b for b in v_block.blockers),
                v_block.blockers,
            )

        # 2) Screen mode also preserves < 0.50 active-control physical floor (e.g. 63.8% overall, 47.5% ac -> BLOCKED!)
        v_ac475 = evaluate_candidate_gates(
            {
                "t1": {
                    "probe_pass_rate": 0.638,
                    "probe_status": "failed",
                    "active_control_total": 40,
                    "active_control_passed": 19,
                    "active_control_pass_rate": 0.475,
                }
            },
            None,
            policy,
            task_groups={"t1": "grp_only"},
            incumbent_is_naive_template=True,
            mode="screen",
            screen_jitter_tol=0.10,
        )
        self.assertFalse(v_ac475.ok)
        self.assertAlmostEqual(v_ac475.required_active_control_pass_rate, 0.50)
        self.assertTrue(
            any("probe_active_control_regression:0.47<0.50" in b or "probe_active_control_regression:0.48<0.50" in b
                for b in v_ac475.blockers),
            v_ac475.blockers,
        )

        # 3) Multi-group < 0.50 per-group floor preserved even when overall (68.5%) and ac (71.0%) pass in screen mode
        v_grp483 = evaluate_candidate_gates(
            {
                "t_a": {
                    "probe_pass_rate": 0.887,
                    "probe_status": "failed",
                    "active_control_total": 10,
                    "active_control_passed": 8,
                    "active_control_pass_rate": 0.80,
                },
                "t_b": {
                    "probe_pass_rate": 0.483,
                    "probe_status": "failed",
                    "active_control_total": 10,
                    "active_control_passed": 6,
                    "active_control_pass_rate": 0.62,
                },
            },
            None,
            policy,
            task_groups={"t_a": "grp_a", "t_b": "grp_b"},
            incumbent_is_naive_template=True,
            mode="screen",
            screen_jitter_tol=0.10,
        )
        self.assertFalse(v_grp483.ok)
        self.assertTrue(any("probe_group_floor_failed:grp_b" in b for b in v_grp483.blockers), v_grp483.blockers)

        # 4) 0.0% active-control task collapse and dropped active-control metadata stay fail-closed under naive escape
        v_zero = evaluate_candidate_gates(
            {
                "t1": {
                    "probe_pass_rate": 1.0,
                    "probe_status": "passed",
                    "active_control_total": 4,
                    "active_control_passed": 4,
                    "active_control_pass_rate": 1.0,
                },
                "t2": {
                    "probe_pass_rate": 0.50,
                    "probe_status": "failed",
                    "active_control_total": 4,
                    "active_control_passed": 0,
                    "active_control_pass_rate": 0.0,
                },
            },
            None,
            policy,
            incumbent_is_naive_template=True,
            mode="outer",
        )
        self.assertFalse(v_zero.ok)
        self.assertTrue(any("probe_zero_task_collapse:t2" in b for b in v_zero.blockers))

        v_dropped = evaluate_candidate_gates(
            {
                "t1": {
                    "probe_pass_rate": 0.90,
                    "probe_status": "failed",
                    "active_control_total": 4,
                }
            },
            None,
            policy,
            incumbent_is_naive_template=True,
            mode="outer",
        )
        self.assertFalse(v_dropped.ok)
        self.assertTrue(any("probe_active_control_dropped:t1" in b for b in v_dropped.blockers))

    def test_naive_escape_keeps_incumbent_diagnostics_antispoofing_and_diag_cap(self) -> None:
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05)
        ok_probes = {
            "t_empty": {
                "probe_pass_rate": 0.85,
                "probe_status": "failed",
                "active_control_total": 4,
                "active_control_passed": 3,
                "active_control_pass_rate": 0.75,
            }
        }
        # Candidate spoofs skipped_empty while incumbent_diagnostics had stage_origins=80 -> MUST STILL BLOCK!
        v_spoof = evaluate_candidate_gates(
            ok_probes,
            {"t_empty": {"violation_rate": None, "diagnostic_status": "skipped_empty", "stage_origins": 0}},
            policy,
            incumbent_probes={"t_empty": 0.95},
            incumbent_diagnostics={"t_empty": {"violation_rate": 0.0, "diagnostic_status": "ok", "stage_origins": 80}},
            incumbent_is_naive_template=True,
            mode="outer",
        )
        self.assertTrue(v_spoof.probe_passed)
        self.assertFalse(v_spoof.diag_passed)
        self.assertFalse(v_spoof.ok)
        self.assertEqual(v_spoof.diagnostic_errors.get("t_empty"), "skipped_empty_incumbent_nonempty")

        # Diagnostic violation > 0.05 still blocks cleanly
        v_diag = evaluate_candidate_gates(
            ok_probes,
            {"t_empty": {"violation_rate": 0.08, "diagnostic_status": "ok", "stage_origins": 80}},
            policy,
            incumbent_is_naive_template=True,
            mode="outer",
        )
        self.assertFalse(v_diag.diag_passed)
        self.assertFalse(v_diag.ok)
        self.assertIn("t_empty", v_diag.diagnostic_violations)

    def test_local_smoke_degraded_demoted_to_warning_not_blocker(self) -> None:
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=0.70, max_diagnostic_violation_rate=0.05)
        probes_ok = {
            "t1": {
                "probe_pass_rate": 0.85,
                "probe_status": "failed",
                "active_control_total": 4,
                "active_control_passed": 3,
                "active_control_pass_rate": 0.75,
            }
        }
        diags_ok = {"t1": {"violation_rate": 0.0, "diagnostic_status": "ok"}}

        verdict = evaluate_candidate_gates(
            probes_ok,
            diags_ok,
            policy,
            incumbent_is_naive_template=True,
            local_degraded=True,
        )
        self.assertTrue(verdict.ok, verdict)
        self.assertTrue(verdict.local_degraded)
        self.assertIn("local_smoke_degraded", verdict.warnings)
        self.assertNotIn("local_smoke_degraded", verdict.blockers)
        self.assertEqual(verdict.blockers, ())

        # When probes fail AND local_degraded=True, probes block while local_smoke_degraded stays a warning
        v_fail = evaluate_candidate_gates(
            {
                "t1": {
                    "probe_pass_rate": 0.50,
                    "probe_status": "failed",
                    "active_control_total": 4,
                    "active_control_passed": 2,
                    "active_control_pass_rate": 0.50,
                }
            },
            diags_ok,
            policy,
            incumbent_is_naive_template=True,
            local_degraded=True,
        )
        self.assertFalse(v_fail.ok)
        self.assertTrue(v_fail.local_degraded)
        self.assertIn("local_smoke_degraded", v_fail.warnings)
        self.assertNotIn("local_smoke_degraded", v_fail.blockers)


class TestV31SuiteIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = synthetic_frame(days=25, seed=7)
        self.tasks = [
            synthetic_task(id=f"ds_s1:t{i}@1", dataset="ds_s1")
            for i in range(4)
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

    def _make_pairs(
        self,
        *,
        cand_scale: float,
        inc_scale: float,
        cand_probe: float,
        inc_probe: float,
        cand_ac: float,
        ac_total: int = 10,
    ) -> list[TaskPair]:
        pairs: list[TaskPair] = []
        for task, stage in zip(self.tasks, self.stages, strict=True):
            ev_c = _eval_with_error_scale(stage, cand_scale, name=f"cand_{task.id}")
            ev_i = _eval_with_error_scale(stage, inc_scale, name=f"inc_{task.id}")
            pairs.append(
                TaskPair(
                    task=task.id,
                    candidate=(ev_c,),
                    incumbent=(ev_i,),
                    group="ds_s1",
                    probe_passed=(cand_probe >= 1.0),
                    probe_pass_rate=cand_probe,
                    probe_status="passed" if cand_probe >= 1.0 else "failed",
                    diagnostic_violation_rate=0.0,
                    diagnostic_status="ok",
                    incumbent_probe_pass_rate=inc_probe,
                    active_control_pass_rate=cand_ac,
                    active_control_total=ac_total,
                )
            )
        return pairs

    def test_evaluate_probe_gate_and_compare_suite_naive_seed_escape(self) -> None:
        # Candidate gains +0.05 over incumbent, probes=0.847 (ac=0.80) vs naive seed episode probes=0.953
        pairs = self._make_pairs(
            cand_scale=0.55,
            inc_scale=0.60,
            cand_probe=0.847,
            inc_probe=0.953,
            cand_ac=0.80,
        )

        # evaluate_probe_gate with incumbent_is_naive_template=True -> PASSES at 0.70
        pv_escape = evaluate_probe_gate(pairs, self.gates, incumbent_is_naive_template=True)
        self.assertTrue(pv_escape.passed, pv_escape)
        self.assertAlmostEqual(pv_escape.required_pass_rate, 0.70)
        self.assertIsNone(pv_escape.incumbent_pass_rate)

        # evaluate_probe_gate with incumbent_is_naive_template=False -> FAILS at ratchet cap 0.90
        pv_non_naive = evaluate_probe_gate(pairs, self.gates, incumbent_is_naive_template=False)
        self.assertFalse(pv_non_naive.passed)
        self.assertAlmostEqual(pv_non_naive.required_pass_rate, 0.90)

        # compare_suite with incumbent_is_naive_template=True -> ADOPTS
        dec_escape = compare_suite(
            pairs,
            self.gates,
            "v31-seed-escape",
            deterministic=True,
            incumbent_is_naive_template=True,
        )
        self.assertTrue(dec_escape.adopted, dec_escape)
        self.assertAlmostEqual(dec_escape.required_probe_pass_rate, 0.70)
        self.assertIsNone(dec_escape.incumbent_probe_pass_rate)

        # compare_suite with incumbent_is_naive_template=False -> REJECTS on probe ratchet
        dec_non_naive = compare_suite(
            pairs,
            self.gates,
            "v31-seed-escape",
            deterministic=True,
            incumbent_is_naive_template=False,
        )
        self.assertFalse(dec_non_naive.adopted)
        self.assertIn("probe_gate_failed", dec_non_naive.reason)
        self.assertAlmostEqual(dec_non_naive.required_probe_pass_rate, 0.90)

    def test_compare_suite_blocks_single_group_active_control_and_enforces_outer_floor(self) -> None:
        # 1) Single-group suite, naive seed escape, overall=0.85 >= 0.70, yet active_control=0.20 < 0.50 -> BLOCKED!
        pairs_ac_bad = self._make_pairs(
            cand_scale=0.50,
            inc_scale=0.60,
            cand_probe=0.85,
            inc_probe=0.95,
            cand_ac=0.20,
        )
        dec_ac_bad = compare_suite(
            pairs_ac_bad,
            self.gates,
            "v31-ac-block",
            deterministic=True,
            incumbent_is_naive_template=True,
        )
        self.assertFalse(dec_ac_bad.adopted)
        self.assertIn("probe_gate_failed", dec_ac_bad.reason)
        self.assertAlmostEqual(dec_ac_bad.active_control_pass_rate, 0.20)

        # 2) Outer compare_suite stays strict at 0.70 (0.685 fails even with incumbent_is_naive_template=True!)
        pairs_below_outer = self._make_pairs(
            cand_scale=0.50,
            inc_scale=0.60,
            cand_probe=0.685,
            inc_probe=0.95,
            cand_ac=0.70,
        )
        dec_below = compare_suite(
            pairs_below_outer,
            self.gates,
            "v31-outer-strict",
            deterministic=True,
            incumbent_is_naive_template=True,
        )
        self.assertFalse(dec_below.adopted)
        self.assertIn("probe_gate_failed", dec_below.reason)
        self.assertAlmostEqual(dec_below.required_probe_pass_rate, 0.70)

        # 3) Statistical / practical delta gate remains untouched when probes pass under naive seed escape
        pairs_no_gain = self._make_pairs(
            cand_scale=0.60,
            inc_scale=0.60,
            cand_probe=0.85,
            inc_probe=0.95,
            cand_ac=0.80,
        )
        dec_no_gain = compare_suite(
            pairs_no_gain,
            self.gates,
            "v31-no-gain",
            deterministic=True,
            incumbent_is_naive_template=True,
        )
        self.assertFalse(dec_no_gain.adopted)
        self.assertEqual(dec_no_gain.reason, "below_practical_delta")


if __name__ == "__main__":
    unittest.main()
