"""V46 WS-6 unit & integration tests for RC-14, RC-16, and RC-18.

Covers:
1. RC-14 (NEW-ZHI-2):
   - Exact failing probe names & pass rates extracted into ``blend_failed_probes`` across
     ``run_program_counterfactual_probes``, ``_aggregate_probe_summaries``, ``_evaluate_probe_template``,
     ``train_standalone_model`` (return payload, ``manifest["metrics"]``, ledger event, dedup reuse,
     in-session & cross-generation ``evidence/model_artifacts.md``, and step-down clearing/archival).
   - Domain-agnostic extension of ``_estimate_prefix_action_policy`` to known-future ``role="environment"``
     (and ``forecast``) columns with strict affine invariance, ``calibration_fit_prefix`` leakage firewall,
     cross-task constant-treatment fallback, zero blinding of weak/nonlinear environment forcings,
     and end-to-end ``tabular_features.build_tabular_dataset`` monotone compilation.
2. RC-16 (NEW-JIE-2):
   - Full-suite deterministic probe screening in ``gates.evaluate_candidate_gates`` and
     ``EvolverTools.check_candidate`` / ``collect`` / ``screen_templates(scope="full")`` eliminates the
     false ``0.10`` stochastic jitter tolerance against non-naive incumbents across overall ``pass_rate``,
     ``active_control``, and ``min_group`` floors, turning local outer-target regressions (replaying GH1
     G4–G9 ``0.8083 -> 0.7833/0.7583``, ``grp_a 0.7167 -> 0.6667``) into actionable hard blockers with
     exact per-probe failure details.
   - Strictly preserves ``0.10`` jitter tolerance for sub-sampled ``screen_templates(scope="fast")``,
     naive-seed escape, legacy unverified calls, and probe-improving / ``pareto_probe_repair`` candidates.
3. RC-18 (NEW-JIE-4):
   - ``resolve_collect_inspect_timeout_seconds`` & ``EvolverTools._collect_inspect_timeout_seconds`` scale
     Mode B GPU cold-warmup caps regardless of host ``cpu_count > 4`` (e.g., 12-vCPU L4 VM with 8 tasks /
     2 GPU slots -> ``720s``, 4 tasks -> ``540s``), while preserving Mode A CPU bounds and fast-test caps.
4. Purity & ``brief()`` <= 10,000 char ceiling across all 8 Mode B flag combinations + Mode A.
"""

from __future__ import annotations

import itertools
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes.judge import Limits, Run
from ecogym.episodes.models import ModelToolsConfig, ModelToolsContext
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.episodes.models.tabular_features import build_tabular_train_dataset
from ecogym.episodes.sandbox import Runtime
from ecogym.evaluation.gates import GatePolicy, evaluate_candidate_gates
from ecogym.evaluation.harness import Bench
from ecogym.evolution.evolver import (
    COLLECT_INSPECT_GPU_MAX_SECONDS,
    COLLECT_INSPECT_TIMEOUT_SECONDS,
    COLLECT_INSPECT_TIMEOUT_SECONDS_MODELS,
    FULL_PROBE_SAMPLE_SIZE,
    EvolverTools,
    _aggregate_probe_summaries,
    _augment_model_artifacts_md,
    _estimate_prefix_action_policy,
    _extract_blend_failed_probes,
    brief,
    calibration_fit_prefix_data,
    copy_tree,
    resolve_collect_inspect_timeout_seconds,
    run_program_counterfactual_probes,
)
from ecogym.harness import Harness
from ecogym.harness import resolve as resolve_harness
from ecogym.kernel import clock
from ecogym.task.spec import GateSpec, ProtocolSpec, Target, TaskSpec
from ecogym.task.suite import SuiteGates, SuiteSpec

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_minimal_harness(root: Path, *, name: str = "inc", predictor_src: str | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        f'name = "{name}"\n\n[agent]\nmodel = "test/model"\n',
        encoding="utf-8",
    )
    (root / "instructions.md").write_text("System instructions.\n", encoding="utf-8")
    (root / "template").mkdir(exist_ok=True)
    (root / "template" / "predictor.py").write_text(
        predictor_src
        or (
            "class Predictor:\n"
            "    def __init__(self, spec):\n"
            "        self.spec = spec\n"
            "    def fit(self, history, spec=None):\n"
            "        return self\n"
            "    def forecast(self, history, future=None, spec=None):\n"
            "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n"
        ),
        encoding="utf-8",
    )
    return root


def _make_mixed_action_env_bench(
    *,
    task_id: str = "syn.mix@1",
    dataset: str = "syn_mix",
    n_steps: int = 240,
    seed: int = 29,
    y_scale: float = 1.0,
    y_offset: float = 0.0,
    u_scale: float = 1.0,
    u_offset: float = 0.0,
    e_scale: float = 1.0,
    e_offset: float = 0.0,
    include_action: bool = True,
    const_env_level: float | None = None,
) -> Bench:
    rng = np.random.default_rng(seed)
    times = np.arange(10_000, 10_000 + n_steps, dtype=np.int64)
    if const_env_level is not None:
        e_neg = np.full(n_steps, float(const_env_level) * e_scale + e_offset, dtype=np.float64)
        e_neg_std = np.full(n_steps, float(const_env_level), dtype=np.float64)
    else:
        e_neg_std = rng.normal(0.0, 1.0, size=n_steps)
        e_neg = e_scale * e_neg_std + e_offset
    e_pos_std = rng.normal(0.0, 1.0, size=n_steps)
    e_pos = e_scale * e_pos_std + e_offset
    e_noise = e_scale * rng.normal(0.0, 1.0, size=n_steps) + e_offset

    u_pos_std = rng.normal(0.0, 1.0, size=n_steps)
    u_pos = u_scale * u_pos_std + u_offset
    u_neut = u_scale * rng.normal(0.0, 1.0, size=n_steps) + u_offset

    y_raw = np.zeros(n_steps, dtype=np.float64)
    for i in range(1, n_steps):
        act_term = 2.4 * u_pos_std[i] if include_action else 0.0
        env_term = -2.2 * e_neg_std[i] + (1.9 * e_pos_std[i] if const_env_level is None else 0.0)
        y_raw[i] = 0.55 * y_raw[i - 1] + act_term + env_term + rng.normal(0.0, 0.2)
    y = y_scale * y_raw + y_offset

    data_cols: dict[str, np.ndarray] = {
        "y": y,
        "e_neg": e_neg,
        "e_pos": e_pos,
        "e_noise": e_noise,
    }
    specs: dict[str, ColumnSpec] = {
        "y": ColumnSpec("y", "target", "u"),
        "e_neg": ColumnSpec("e_neg", "environment", "u"),
        "e_pos": ColumnSpec("e_pos", "environment", "u"),
        "e_noise": ColumnSpec("e_noise", "environment", "u"),
    }
    roles: tuple[str, ...] = ("environment",)
    probes: list[dict[str, object]] = [
        {
            "name": "env_neg_lowers_y",
            "column": "e_neg",
            "target": "y",
            "delta": 1.0,
            "expected_sign": -1,
            "min_compliance": 0.95,
        },
    ]
    if include_action:
        data_cols["u_pos"] = u_pos
        data_cols["u_neut"] = u_neut
        specs["u_pos"] = ColumnSpec("u_pos", "action", "u")
        specs["u_neut"] = ColumnSpec("u_neut", "action", "u")
        roles = ("action", "environment")
        probes.append(
            {
                "name": "act_pos_raises_y",
                "column": "u_pos",
                "target": "y",
                "delta": 1.0,
                "expected_sign": 1,
                "min_compliance": 0.85,
            }
        )

    frame = Frame.build(dataset, "1h", [("A", times, data_cols)], specs)
    task = TaskSpec(
        id=task_id,
        title=f"synthetic {task_id}",
        dataset=dataset,
        episodes=("A",),
        targets=(Target("y", 1.0, lo=None, hi=None),),
        horizons=(1, 2),
        history_steps=24,
        history_scope="partition",
        exogenous_roles=roles,
        known_future_roles=roles,
        fill_age={r: 6 for r in roles},
        min_coverage=0.2,
        block_steps=12,
        season_steps=24,
        periods=(24,),
        baselines=("persistence",),
        tie_tolerance=1e-12,
        protocol=ProtocolSpec(
            embargo=4,
            min_fit_origins=8,
            min_fit_blocks=3,
            min_uq_rows=8,
            min_uq_blocks=2,
        ),
        gates=GateSpec(resamples=100),
        probes=tuple(probes),
    )
    return Bench(task, frame, optimization=["A"])


def _ok_rep(
    score: float,
    *,
    probes: dict | None = None,
    forecast_digest: str = "fd-1",
    origins: int = 40,
) -> dict:
    rep: dict = {
        "status": "ok",
        "score": score,
        "coverage": 1.0,
        "fit_seconds": 0.1,
        "seconds": 0.2,
        "origins": origins,
        "errors": [],
        "stderr": "",
        "cells": [{"cell": "y@1", "skill": score}, {"cell": "y@2", "skill": score}],
        "forecast_digest": forecast_digest,
    }
    if probes is not None:
        rep["probes"] = probes
    return rep


def _full_probe(
    rate: float,
    *,
    ac_rate: float | None = None,
    ac_total: int = 4,
    failed: list[str] | None = None,
    failed_rates: dict[str, float] | None = None,
    sample_size: int = FULL_PROBE_SAMPLE_SIZE,
    probe_scope: str = "full",
) -> dict:
    eff_ac = rate if ac_rate is None else ac_rate
    out: dict = {
        "probe_status": "passed" if rate >= 1.0 - 1e-9 else "failed",
        "probe_passed": rate >= 1.0 - 1e-9,
        "probe_pass_rate": rate,
        "active_control_pass_rate": eff_ac,
        "active_control_total": ac_total,
        "failed_probes": list(failed or []),
        "sample_size": sample_size,
        "probe_scope": probe_scope,
    }
    if failed_rates:
        out["failed_probe_rates"] = dict(failed_rates)
    return out


# ---------------------------------------------------------------------------
# RC-14: blend_failed_probes + environment-role _estimate_prefix_action_policy
# ---------------------------------------------------------------------------


class TestV46RC14BlendFailedProbesAndEnvActionPolicy(unittest.TestCase):
    """RC-14 (NEW-ZHI-2): Persist/render blend_failed_probes & extend prefix policy to role='environment'."""

    def test_aggregate_and_extract_blend_failed_probes_exact_rates(self) -> None:
        by_task = {
            "t1": {
                "probe_status": "failed",
                "probe_passed": False,
                "probe_pass_rate": 0.875,
                "failed_probes": ["env_to_y"],
                "failed_probe_rates": {"env_to_y": 0.9375},
            },
            "t2": {"probe_status": "passed", "probe_passed": True, "probe_pass_rate": 1.0, "failed_probes": []},
            "t3": {"probe_status": "passed", "probe_passed": True, "probe_pass_rate": 1.0, "failed_probes": []},
            "t4": {"probe_status": "passed", "probe_passed": True, "probe_pass_rate": 1.0, "failed_probes": []},
        }
        agg = _aggregate_probe_summaries(by_task)
        assert agg is not None
        self.assertAlmostEqual(agg["pass_rate"], 0.9688, places=4)
        self.assertEqual(agg["failed_probe_rates"], {"env_to_y": 0.9375})
        self.assertEqual(_extract_blend_failed_probes({"blend_probes": agg}), {"env_to_y": 0.9375})

        # Fallback when per-probe compliance rate is absent: computes task-level pass rate across tasks
        by_task_no_comp = {
            "t1": {
                "probe_status": "failed",
                "probe_passed": False,
                "probe_pass_rate": 0.5,
                "failed_probes": ["p_a", "p_b"],
            },
            "t2": {
                "probe_status": "failed",
                "probe_passed": False,
                "probe_pass_rate": 0.75,
                "failed_probes": ["p_a"],
            },
            "t3": {"probe_status": "passed", "probe_passed": True, "probe_pass_rate": 1.0, "failed_probes": []},
            "t4": {"probe_status": "passed", "probe_passed": True, "probe_pass_rate": 1.0, "failed_probes": []},
        }
        agg_fb = _aggregate_probe_summaries(by_task_no_comp)
        assert agg_fb is not None
        self.assertEqual(agg_fb["failed_probe_rates"], {"p_a": 0.5, "p_b": 0.75})
        # Sorted worst-pass-rate first
        self.assertEqual(list(agg_fb["failed_probe_rates"].keys()), ["p_a", "p_b"])

        # Clean pass returns empty dict
        clean_agg = _aggregate_probe_summaries(
            {"t1": {"probe_status": "passed", "probe_passed": True, "probe_pass_rate": 1.0, "failed_probes": []}}
        )
        self.assertEqual(_extract_blend_failed_probes({"blend_probes": clean_agg}), {})

    def test_run_program_counterfactual_probes_records_failed_probe_rates(self) -> None:
        bench = _make_mixed_action_env_bench(task_id="syn.liveprobe@1", include_action=False, n_steps=720)
        with tempfile.TemporaryDirectory() as tmp:
            tpl = Path(tmp) / "tpl"
            tpl.mkdir()
            (tpl / "predictor.py").write_text("# stub\n", encoding="utf-8")
            rt = Runtime(python=Path("/usr/bin/python3"), python_roots=(), node_root=None, dsh=None)

            # Craft predictor with 15/16 = 0.9375 compliance on env_neg_lowers_y (< min_compliance=0.95)
            def _fake_slip_run(_pdir, stream, _spec, _rt, **_kw) -> Run:
                n_ask = stream.ask.size
                fut_e = stream.stage_future[stream.ask, :, 0]  # e_neg is column 0
                pred = np.zeros((1, len(bench.task.horizons), n_ask), dtype=np.float64)
                for hi, h in enumerate(bench.task.horizons):
                    # First origin has inverted sign (+1), remaining 15 have correct sign (-1) -> 15/16 = 0.9375
                    signs = np.full(n_ask, -1.0, dtype=np.float64)
                    if n_ask > 0:
                        signs[0] = 1.0
                    pred[0, hi, :] = 10.0 + signs * fut_e[:, h - 1]
                return Run(predicted=pred, status="ok", errors=[], fit_seconds=0.01, seconds=0.02, stderr="")

            with patch("ecogym.evolution.evolver.run_predictor", side_effect=_fake_slip_run):
                psum = run_program_counterfactual_probes(bench, tpl, "calibration_uq", rt, sample_size=16)
            self.assertIsNotNone(psum)
            assert psum is not None
            self.assertIn("env_neg_lowers_y", psum.get("failed_probes", ()))
            self.assertIn("failed_probe_rates", psum)
            self.assertAlmostEqual(psum["failed_probe_rates"]["env_neg_lowers_y"], 0.9375, places=4)

    def test_train_standalone_model_persists_and_renders_blend_failed_probes_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = _make_mixed_action_env_bench(task_id="syn.bfp@1")
            inc = Harness.load(_write_minimal_harness(root / "inc"))
            art_store = ArtifactStore(root / "arts")
            mctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_training_enabled=True,
                    model_device="cpu",
                    model_max_trains_per_gen=6,
                ),
                artifacts=art_store,
                train_budget_remaining=6,
            )

            class _FakeBroker:
                def train_standalone(self, **kwargs):
                    info = art_store.save(
                        name=kwargs["name"],
                        kind=kwargs["kind"],
                        trainer=kwargs["trainer"],
                        weights={"w": np.zeros((2, 2), dtype=np.float32)},
                        config=kwargs["config"],
                        feature_schema=kwargs["feature_schema"],
                        train_tasks=kwargs["train_tasks"],
                        max_stage=kwargs["max_stage"],
                        metrics={"device_used": "cpu"},
                    )
                    return {
                        "artifact_digest": info["digest"],
                        "manifest": info,
                        "device_used": "cpu",
                        "action_policy_enforced": True,
                    }

            mctx.broker = _FakeBroker()  # type: ignore[assignment]
            events: list[tuple[str, dict]] = []
            tools = EvolverTools(
                root=root / "ev",
                incumbent=inc,
                names=("a",),
                tag="g5",
                smoke=bench,
                others=[],
                runtime=None,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda k, b: events.append((k, b)),
                generation=5,
                model_context=mctx,
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70),
            )
            (tools.work / "evidence").mkdir(parents=True, exist_ok=True)
            fake_eval = {
                "status": "ok",
                "scope": "fast",
                "mean": 0.1947,
                "pre_mean": 0.4137,
                "blend_w": 0.2,
                "blend_uq_gain": 0.0314,
                "blend_probe_pass_rate": 0.9688,
                "blend_probe_safe": False,
                "blend_probes": {
                    "evaluated_tasks": 4,
                    "pass_rate": 0.9688,
                    "failed_tasks": {"syn.bfp@1": ["env_neg_lowers_y"]},
                    "failed_probe_rates": {"env_neg_lowers_y": 0.9375},
                },
                "probes": {"pass_rate": 1.0, "passed": True},
            }
            with patch.object(tools, "_evaluate_probe_template", return_value=fake_eval):
                out = tools.train_standalone_model(
                    "cov_residual_v1",
                    "tabular_regressor",
                    "realmlp",
                    control_blind=True,
                    config={"seed": 7},
                )
            self.assertTrue(out["ok"])
            self.assertEqual(out["blend_failed_probes"], {"env_neg_lowers_y": 0.9375})
            self.assertIn("role='environment'", out.get("blend_probe_repair_hint", ""))
            # Persisted in manifest["metrics"] and ledger event
            stored = art_store.get(out["artifact_digest"])
            assert stored is not None
            self.assertEqual(stored["metrics"]["blend_failed_probes"], {"env_neg_lowers_y": 0.9375})
            trained_evs = [b for k, b in events if k == "evolver_model_trained"]
            self.assertEqual(len(trained_evs), 1)
            self.assertEqual(trained_evs[0]["metrics"]["blend_failed_probes"], {"env_neg_lowers_y": 0.9375})
            # Rendered in in-session evidence/model_artifacts.md
            art_md = (tools.work / "evidence" / "model_artifacts.md").read_text(encoding="utf-8")
            self.assertIn("blend_failed_probes=`env_neg_lowers_y=93.75%`", art_md)
            self.assertIn("role='environment'", art_md)
            # Rendered in cross-generation evidence/model_artifacts.md via _augment_model_artifacts_md
            ev_next = root / "ev_next"
            _augment_model_artifacts_md(
                ev_next,
                view={"rounds": [], "model_artifacts": [stored]},
                artifact_store=art_store,
                mode_b=True,
                generation=6,
            )
            next_md = (ev_next / "model_artifacts.md").read_text(encoding="utf-8")
            self.assertIn("blend_failed_probes=`env_neg_lowers_y=93.75%`", next_md)
            self.assertIn("role='environment'", next_md)
            # Preserved cleanly on dedup reuse without re-running eval
            with patch.object(tools, "_evaluate_probe_template", side_effect=AssertionError("should dedup")):
                out_dup = tools.train_standalone_model(
                    "cov_residual_v1",
                    "tabular_regressor",
                    "realmlp",
                    control_blind=True,
                    config={"seed": 7},
                )
            self.assertTrue(out_dup.get("dedup_hit"))
            self.assertEqual(out_dup["blend_failed_probes"], {"env_neg_lowers_y": 0.9375})

            # Step-down safe artifact clears blend_failed_probes while preserving unconstrained_blend_failed_probes
            fake_stepdown_eval = {
                "status": "ok",
                "scope": "fast",
                "mean": 0.21,
                "pre_mean": 0.25,
                "blend_w": 0.1,
                "blend_uq_gain": 0.018,
                "blend_probe_pass_rate": 1.0,
                "blend_probe_safe": True,
                "unconstrained_blend_w": 0.2,
                "unconstrained_blend_probe_pass_rate": 0.9688,
                "unconstrained_blend_failed_probes": {"env_neg_lowers_y": 0.9375},
                "probes": {"pass_rate": 1.0, "passed": True},
            }
            with patch.object(tools, "_evaluate_probe_template", return_value=fake_stepdown_eval):
                out_sd = tools.train_standalone_model(
                    "cov_residual_stepdown_v2",
                    "tabular_regressor",
                    "realmlp",
                    control_blind=True,
                    config={"seed": 8},
                )
            self.assertTrue(out_sd["ok"])
            self.assertNotIn("blend_failed_probes", out_sd)
            self.assertEqual(out_sd["unconstrained_blend_failed_probes"], {"env_neg_lowers_y": 0.9375})
            stored_sd = art_store.get(out_sd["artifact_digest"])
            assert stored_sd is not None
            self.assertNotIn("blend_failed_probes", stored_sd["metrics"])
            self.assertEqual(
                stored_sd["metrics"]["unconstrained_blend_failed_probes"],
                {"env_neg_lowers_y": 0.9375},
            )

    def test_estimate_prefix_action_policy_covers_environment_columns_and_compiles_monotone(self) -> None:
        # 1) Mixed action + environment bench: affine-invariant & leakage-firewalled
        b_base = _make_mixed_action_env_bench(seed=41)
        b_scaled = _make_mixed_action_env_bench(
            seed=41,
            y_scale=250.0,
            y_offset=-777.0,
            u_scale=0.05,
            u_offset=19.0,
            e_scale=12.0,
            e_offset=300.0,
        )
        d_base = calibration_fit_prefix_data(b_base)
        d_scaled = calibration_fit_prefix_data(b_scaled)
        pol_base = _estimate_prefix_action_policy([d_base])
        pol_scaled = _estimate_prefix_action_policy([d_scaled])
        self.assertEqual(pol_base, pol_scaled)
        self.assertEqual(pol_base["y"]["u_pos"], "positive")
        self.assertEqual(pol_base["y"]["u_neut"], "masked")
        self.assertEqual(pol_base["y"]["e_neg"], "negative")
        self.assertEqual(pol_base["y"]["e_pos"], "positive")
        # Weak/noisy environment column is NOT masked (never blind weather/environment forcings!)
        self.assertNotIn("e_noise", pol_base["y"])
        # Leakage firewall: non-prefix stage ignored
        self.assertEqual(_estimate_prefix_action_policy([{**d_base, "stage": "calibration_uq"}]), {})

        # 2) Environment-only bench (zero role='action' columns!) still estimates causal environment signs
        b_env = _make_mixed_action_env_bench(task_id="syn.envonly@1", include_action=False, seed=43)
        d_env = calibration_fit_prefix_data(b_env)
        pol_env = _estimate_prefix_action_policy([d_env])
        self.assertEqual(pol_env, {"y": {"e_neg": "negative", "e_pos": "positive"}})

        # 3) Cross-task constant-treatment fallback (fixed treatment regime per task) is globally affine-invariant
        b_lo = _make_mixed_action_env_bench(task_id="syn.tlo@1", include_action=False, seed=51, const_env_level=-2.0)
        b_hi = _make_mixed_action_env_bench(task_id="syn.thi@1", include_action=False, seed=52, const_env_level=2.0)
        pol_cross = _estimate_prefix_action_policy(
            [calibration_fit_prefix_data(b_lo), calibration_fit_prefix_data(b_hi)]
        )
        b_lo_s = _make_mixed_action_env_bench(
            task_id="syn.tlo@1",
            include_action=False,
            seed=51,
            const_env_level=-2.0,
            e_scale=3.0,
            e_offset=20.0,
            y_scale=50.0,
        )
        b_hi_s = _make_mixed_action_env_bench(
            task_id="syn.thi@1",
            include_action=False,
            seed=52,
            const_env_level=2.0,
            e_scale=3.0,
            e_offset=20.0,
            y_scale=50.0,
        )
        pol_cross_s = _estimate_prefix_action_policy(
            [calibration_fit_prefix_data(b_lo_s), calibration_fit_prefix_data(b_hi_s)]
        )
        self.assertEqual(pol_cross["y"]["e_neg"], "negative")
        self.assertEqual(pol_cross, pol_cross_s)

        # 3b) role="forecast" maps canonically to "environment" matching tabular_features.py
        d_fc = {
            **d_env,
            "spec": {
                **d_env["spec"],
                "columns": [
                    {**c, "role": ("forecast" if c.get("name") == "e_neg" else c.get("role"))}
                    for c in d_env["spec"]["columns"]
                ],
                "future_roles": {
                    **(d_env["spec"].get("future_roles") or {}),
                    "e_neg": "forecast",
                },
            },
        }
        pol_fc = _estimate_prefix_action_policy([d_fc])
        self.assertEqual(pol_fc["y"]["e_neg"], "negative")

        # 4) Compiled cleanly into tabular_features per_target_monotone_signs for role='environment' slot!
        _, _, schema_out = build_tabular_train_dataset([d_env], feature_schema={"action_policy": pol_env})
        pt_signs = schema_out.get("per_target_monotone_signs") or {}
        self.assertIn("y", pt_signs)
        sign_vals = list(pt_signs["y"].values()) if isinstance(pt_signs["y"], dict) else list(pt_signs["y"])
        self.assertTrue(any(s == -1 for s in sign_vals), f"Expected -1 sign for e_neg: {pt_signs}")
        self.assertTrue(any(s == 1 for s in sign_vals), f"Expected +1 sign for e_pos: {pt_signs}")

    def test_auto_action_monotonicity_works_on_env_only_and_control_blind_plus_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench_env = _make_mixed_action_env_bench(task_id="syn.envauto@1", include_action=False, seed=61)
            bench_mix = _make_mixed_action_env_bench(task_id="syn.mixauto@1", include_action=True, seed=62)
            inc = Harness.load(_write_minimal_harness(root / "inc"))
            art_store = ArtifactStore(root / "arts")
            seen_calls: list[dict] = []

            class _FakeBroker:
                def train_standalone(self, **kwargs):
                    seen_calls.append(dict(kwargs))
                    info = art_store.save(
                        name=kwargs["name"],
                        kind=kwargs["kind"],
                        trainer=kwargs["trainer"],
                        weights={"w": np.zeros((2, 2), dtype=np.float32)},
                        config=kwargs["config"],
                        feature_schema=kwargs["feature_schema"],
                        train_tasks=kwargs["train_tasks"],
                        max_stage=kwargs["max_stage"],
                        metrics={"device_used": "cpu"},
                    )
                    return {
                        "artifact_digest": info["digest"],
                        "manifest": info,
                        "device_used": "cpu",
                        "action_policy_enforced": True,
                    }

            mctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_training_enabled=True,
                    model_device="cpu",
                    model_max_trains_per_gen=6,
                ),
                artifacts=art_store,
                train_budget_remaining=6,
            )
            mctx.broker = _FakeBroker()  # type: ignore[assignment]
            fake_eval = {
                "status": "ok",
                "scope": "fast",
                "mean": 0.25,
                "pre_mean": 0.26,
                "blend_w": 0.3,
                "blend_uq_gain": 0.02,
                "probes": {"pass_rate": 1.0, "passed": True},
                "blend_probe_safe": True,
            }

            # (a) Environment-only suite with auto_action_monotonicity=True compiles env policy
            tools_env = EvolverTools(
                root=root / "ev_env",
                incumbent=inc,
                names=("a",),
                tag="g2",
                smoke=bench_env,
                others=[],
                runtime=None,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                generation=2,
                model_context=mctx,
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70),
            )
            with patch.object(tools_env, "_evaluate_probe_template", return_value=fake_eval):
                out_env = tools_env.train_standalone_model(
                    "env_auto_v1",
                    "tabular_regressor",
                    "realmlp",
                    config={"auto_action_monotonicity": True, "seed": 1},
                )
            self.assertTrue(out_env["ok"])
            self.assertEqual(
                seen_calls[-1]["config"]["action_policy"],
                {"y": {"e_neg": "negative", "e_pos": "positive"}},
            )

            # (b) Mixed suite with control_blind=True + auto_action_monotonicity=True compiles env-only policy!
            tools_mix = EvolverTools(
                root=root / "ev_mix",
                incumbent=inc,
                names=("a",),
                tag="g2",
                smoke=bench_mix,
                others=[],
                runtime=None,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                generation=2,
                model_context=mctx,
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70),
            )
            with patch.object(tools_mix, "_evaluate_probe_template", return_value=fake_eval):
                out_cb_env = tools_mix.train_standalone_model(
                    "cb_env_auto_v1",
                    "tabular_regressor",
                    "realmlp",
                    control_blind=True,
                    config={"auto_action_monotonicity": True, "seed": 2},
                )
            self.assertTrue(out_cb_env["ok"])
            self.assertTrue(seen_calls[-1]["config"]["control_blind"])
            self.assertEqual(
                seen_calls[-1]["config"]["action_policy"],
                {"y": {"e_neg": "negative", "e_pos": "positive"}},
            )


# ---------------------------------------------------------------------------
# RC-16: Deterministic full-suite probe regression / outer-target precheck
# ---------------------------------------------------------------------------


class TestV46RC16DeterministicFullSuiteProbePrecheck(unittest.TestCase):
    """RC-16 (NEW-JIE-2): Eliminate false 0.10 jitter on full-suite deterministic check_candidate / collect."""

    @staticmethod
    def _gh1_like_probes(
        *,
        a_rates: tuple[float, float, float, float],
        b_rates: tuple[float, float, float, float],
        ac_rates_a: tuple[float, float, float, float] | None = None,
        ac_rates_b: tuple[float, float, float, float] | None = None,
        failed_map: dict[str, list[str]] | None = None,
        probe_scope: str = "full",
        sample_size: int = FULL_PROBE_SAMPLE_SIZE,
    ) -> tuple[dict[str, dict], dict[str, str]]:
        groups: dict[str, str] = {}
        probes: dict[str, dict] = {}
        ac_a = ac_rates_a or a_rates
        ac_b = ac_rates_b or b_rates
        fmap = failed_map or {}
        for i, (r, ac) in enumerate(zip(a_rates, ac_a, strict=True)):
            tid = f"suite.grp_a_{i}@1"
            groups[tid] = "grp_a"
            probes[tid] = _full_probe(
                r,
                ac_rate=ac,
                ac_total=4,
                failed=fmap.get(tid, ["p_ctrl_a"] if r < 1.0 else []),
                sample_size=sample_size,
                probe_scope=probe_scope,
            )
        for i, (r, ac) in enumerate(zip(b_rates, ac_b, strict=True)):
            tid = f"suite.grp_b_{i}@1"
            groups[tid] = "grp_b"
            probes[tid] = _full_probe(
                r,
                ac_rate=ac,
                ac_total=4,
                failed=fmap.get(tid, ["p_ctrl_b"] if r < 1.0 else []),
                sample_size=sample_size,
                probe_scope=probe_scope,
            )
        return probes, groups

    def test_gates_deterministic_full_suite_blocks_gh1_g4_g9_regressions_while_preserving_partial_and_repair(
        self,
    ) -> None:
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        # Incumbent mirrors GH1 G5b local probes: grp_a=0.7167, grp_b=0.9000, overall=0.8083, ac=0.9062
        inc_probes, groups = self._gh1_like_probes(
            a_rates=(0.80, 0.60, 0.80, 0.6667),
            b_rates=(0.80, 0.80, 1.00, 1.00),
            ac_rates_a=(0.75, 0.75, 1.00, 0.75),
            ac_rates_b=(1.00, 1.00, 1.00, 1.00),
        )
        # Candidate mirrors GH1 G6a/G7a/G9a/G9b: overall=0.7833 (< outer 0.7883), grp_a=0.6667 (< 0.70!)
        # while active_control stays at incumbent parity (0.9062) -> previously slipped past 0.10 jitter!
        cand_reg_probes, _ = self._gh1_like_probes(
            a_rates=(0.80, 0.60, 0.60, 0.6667),
            b_rates=(0.80, 0.80, 1.00, 1.00),
            ac_rates_a=(0.75, 0.75, 1.00, 0.75),
            ac_rates_b=(1.00, 1.00, 1.00, 1.00),
            failed_map={"suite.grp_a_2@1": ["p_ctrl_regressed"]},
        )

        # 1) Sub-sampled/stochastic screen (deterministic_full_suite=False) preserves 0.10 jitter + warning
        v_sub = evaluate_candidate_gates(
            cand_reg_probes,
            None,
            policy,
            task_groups=groups,
            incumbent_probes=inc_probes,
            mode="screen",
            screen_jitter_tol=0.10,
            ac_screen_jitter_tol=0.0,
            deterministic_full_suite=False,
        )
        self.assertTrue(v_sub.ok, v_sub)
        self.assertTrue(any("screen_probe_below_outer_target:" in w for w in v_sub.warnings))

        # 2) Full-suite deterministic screen (deterministic_full_suite=True) enforces exact 1:1 parity
        #    with mode="outer" (eliminating 0.10 jitter tolerance) and HARD-BLOCKS the GH1 overall regression!
        v_det = evaluate_candidate_gates(
            cand_reg_probes,
            None,
            policy,
            task_groups=groups,
            incumbent_probes=inc_probes,
            mode="screen",
            screen_jitter_tol=0.10,
            ac_screen_jitter_tol=0.0,
            deterministic_full_suite=True,
        )
        v_outer_reg = evaluate_candidate_gates(
            cand_reg_probes,
            None,
            policy,
            task_groups=groups,
            incumbent_probes=inc_probes,
            mode="outer",
        )
        self.assertFalse(v_det.ok)
        self.assertFalse(v_det.probe_passed)
        self.assertEqual(v_det.probe_passed, v_outer_reg.probe_passed)
        self.assertAlmostEqual(v_det.required_probe_pass_rate or 0.0, 0.7883, places=4)
        self.assertEqual(v_det.required_group_probe_pass_rates, v_outer_reg.required_group_probe_pass_rates)
        self.assertAlmostEqual(v_det.required_group_probe_pass_rates["grp_a"], 0.5883, places=4)
        self.assertTrue(any(b.startswith("probe_outer_target_regression:") for b in v_det.blockers), v_det.blockers)
        self.assertIn("suite.grp_a_2@1", v_det.probe_failures)
        self.assertIn("p_ctrl_regressed", v_det.probe_failures["suite.grp_a_2@1"])

        # 3a) P1-2 Screen-vs-Outer parity invariant (screen MUST NEVER be stricter than outer!):
        #     GH1-like (min_rate=0.70, inc grp_a=0.7167, grp_b=0.90, overall=0.8083):
        #     cand grp_a=0.6667, grp_b=0.95 (overall=0.8083) passes mode="outer" (base_auto_floor=0.5883)
        #     and MUST ALSO pass mode="screen", deterministic_full_suite=True!
        cand_grp_tradeoff, _ = self._gh1_like_probes(
            a_rates=(0.80, 0.60, 0.60, 0.6667),
            b_rates=(1.00, 0.80, 1.00, 1.00),
            ac_rates_a=(0.75, 0.75, 1.00, 0.75),
            ac_rates_b=(1.00, 1.00, 1.00, 1.00),
            failed_map={"suite.grp_a_2@1": ["p_grp_a_drop"]},
        )
        v_trade_screen = evaluate_candidate_gates(
            cand_grp_tradeoff,
            None,
            policy,
            task_groups=groups,
            incumbent_probes=inc_probes,
            mode="screen",
            screen_jitter_tol=0.10,
            deterministic_full_suite=True,
        )
        v_trade_outer = evaluate_candidate_gates(
            cand_grp_tradeoff,
            None,
            policy,
            task_groups=groups,
            incumbent_probes=inc_probes,
            mode="outer",
        )
        self.assertTrue(v_trade_outer.ok, v_trade_outer)
        self.assertEqual(v_trade_screen.ok, v_trade_outer.ok, (v_trade_screen, v_trade_outer))
        self.assertEqual(v_trade_screen.required_group_probe_pass_rates, v_trade_outer.required_group_probe_pass_rates)

        # 3b) Second P1-2 parity case: min_rate=0.85, inc g1=0.90, g2=0.82 (overall=0.86) ->
        #     cand g1=0.82, g2=0.92 (overall=0.87) passes outer (req_grp=0.65) and MUST pass det screen!
        policy_85 = GatePolicy(
            require_probes=True,
            min_probe_pass_rate=0.85,
            probe_regression_tol=0.02,
            max_diagnostic_violation_rate=0.05,
        )
        g85 = {"t1": "g1", "t2": "g2"}
        inc_85 = {
            "t1": {"passed": 9, "total": 10, "evaluated": 10, "pass_rate": 0.90, "status": "ok"},
            "t2": {"passed": 41, "total": 50, "evaluated": 50, "pass_rate": 0.82, "status": "ok"},
        }
        cand_85 = {
            "t1": {"passed": 41, "total": 50, "evaluated": 50, "pass_rate": 0.82, "status": "ok"},
            "t2": {"passed": 46, "total": 50, "evaluated": 50, "pass_rate": 0.92, "status": "ok"},
        }
        v85_outer = evaluate_candidate_gates(
            cand_85, None, policy_85, task_groups=g85, incumbent_probes=inc_85, mode="outer"
        )
        v85_screen = evaluate_candidate_gates(
            cand_85,
            None,
            policy_85,
            task_groups=g85,
            incumbent_probes=inc_85,
            mode="screen",
            screen_jitter_tol=0.10,
            deterministic_full_suite=True,
        )
        self.assertTrue(v85_outer.ok, v85_outer)
        self.assertTrue(v85_screen.ok, v85_screen)
        self.assertEqual(v85_screen.required_group_probe_pass_rates, v85_outer.required_group_probe_pass_rates)

        # 3c) Group collapse below base_auto_floor (0.5883) masked by high grp_b is still blocked!
        cand_grp_collapse, _ = self._gh1_like_probes(
            a_rates=(0.60, 0.50, 0.50, 0.50),
            b_rates=(1.00, 1.00, 1.00, 1.00),
            ac_rates_a=(0.75, 0.75, 1.00, 0.75),
            ac_rates_b=(1.00, 1.00, 1.00, 1.00),
            failed_map={"suite.grp_a_2@1": ["p_grp_a_collapse"]},
        )
        v_col_screen = evaluate_candidate_gates(
            cand_grp_collapse,
            None,
            policy,
            task_groups=groups,
            incumbent_probes=inc_probes,
            mode="screen",
            screen_jitter_tol=0.10,
            deterministic_full_suite=True,
        )
        v_col_outer = evaluate_candidate_gates(
            cand_grp_collapse,
            None,
            policy,
            task_groups=groups,
            incumbent_probes=inc_probes,
            mode="outer",
        )
        self.assertFalse(v_col_outer.ok)
        self.assertFalse(v_col_screen.ok)
        self.assertTrue(
            any("probe_group_floor_failed:grp_a=" in b for b in v_col_screen.blockers),
            v_col_screen.blockers,
        )
        self.assertIn("p_grp_a_collapse", v_col_screen.probe_failures.get("suite.grp_a_2@1", ()))

        # 4) Parity & probe-improving (pareto_probe_repair) candidates PASS cleanly!
        v_parity = evaluate_candidate_gates(
            inc_probes,
            None,
            policy,
            task_groups=groups,
            incumbent_probes=inc_probes,
            mode="screen",
            screen_jitter_tol=0.10,
            deterministic_full_suite=True,
        )
        self.assertTrue(v_parity.ok, v_parity)

        cand_repair, _ = self._gh1_like_probes(
            a_rates=(0.80, 0.80, 0.80, 0.80),
            b_rates=(1.00, 0.80, 1.00, 1.00),
            ac_rates_a=(1.00, 1.00, 1.00, 0.75),
            ac_rates_b=(1.00, 1.00, 1.00, 1.00),
        )
        v_repair = evaluate_candidate_gates(
            cand_repair,
            None,
            policy,
            task_groups=groups,
            incumbent_probes=inc_probes,
            mode="screen",
            screen_jitter_tol=0.10,
            deterministic_full_suite=True,
        )
        self.assertTrue(v_repair.ok, v_repair)

        # 4b) Task regressing 1.00 -> 0.80 (individually > 0.7883 yet dragging overall < 0.7883) is named explicitly!
        cand_high_task_reg, _ = self._gh1_like_probes(
            a_rates=(0.80, 0.60, 0.80, 0.6667),
            b_rates=(0.80, 0.80, 1.00, 0.80),
            ac_rates_a=(0.75, 0.75, 1.00, 0.75),
            ac_rates_b=(1.00, 1.00, 1.00, 1.00),
            failed_map={"suite.grp_b_3@1": ["p_high_task_lost"]},
        )
        v_hi_reg = evaluate_candidate_gates(
            cand_high_task_reg,
            None,
            policy,
            task_groups=groups,
            incumbent_probes=inc_probes,
            mode="screen",
            screen_jitter_tol=0.10,
            deterministic_full_suite=True,
        )
        self.assertFalse(v_hi_reg.ok)
        self.assertIn("suite.grp_b_3@1", v_hi_reg.probe_failures)
        self.assertIn("p_high_task_lost", v_hi_reg.probe_failures["suite.grp_b_3@1"])

        # 4c) Already-weak group (< 0.70, e.g. 0.6167) blocks further regression dragging overall below
        #     outer target (or below base_auto_floor), while allowing repair!
        weak_inc, _ = self._gh1_like_probes(
            a_rates=(0.60, 0.60, 0.60, 0.6667),
            b_rates=(0.80, 0.80, 1.00, 1.00),
            ac_rates_a=(0.75, 0.75, 0.75, 0.75),
            ac_rates_b=(1.00, 1.00, 1.00, 1.00),
        )
        weak_reg, _ = self._gh1_like_probes(
            a_rates=(0.50, 0.50, 0.40, 0.6667),
            b_rates=(0.80, 0.80, 1.00, 1.00),
            ac_rates_a=(0.75, 0.75, 0.75, 0.75),
            ac_rates_b=(1.00, 1.00, 1.00, 1.00),
            failed_map={"suite.grp_a_2@1": ["p_weak_reg"]},
        )
        v_weak_reg = evaluate_candidate_gates(
            weak_reg,
            None,
            policy,
            task_groups=groups,
            incumbent_probes=weak_inc,
            mode="screen",
            screen_jitter_tol=0.10,
            deterministic_full_suite=True,
        )
        v_weak_reg_outer = evaluate_candidate_gates(
            weak_reg,
            None,
            policy,
            task_groups=groups,
            incumbent_probes=weak_inc,
            mode="outer",
        )
        self.assertFalse(v_weak_reg.ok)
        self.assertFalse(v_weak_reg_outer.ok)
        self.assertEqual(v_weak_reg.required_group_probe_pass_rates, v_weak_reg_outer.required_group_probe_pass_rates)
        self.assertTrue(any("probe_group_floor_failed:grp_a=" in b for b in v_weak_reg.blockers))

        v_weak_repair = evaluate_candidate_gates(
            cand_repair,
            None,
            policy,
            task_groups=groups,
            incumbent_probes=weak_inc,
            mode="screen",
            screen_jitter_tol=0.10,
            deterministic_full_suite=True,
        )
        self.assertTrue(v_weak_repair.ok, v_weak_repair)

        # 5) Naive seed escape STILL preserves 0.10 jitter floor (0.60) even when deterministic_full_suite=True
        v_naive = evaluate_candidate_gates(
            {"t1": _full_probe(0.64, ac_rate=0.60)},
            None,
            policy,
            incumbent_probes={"t1": _full_probe(0.95, ac_rate=0.95)},
            incumbent_is_naive_template=True,
            mode="screen",
            screen_jitter_tol=0.10,
            deterministic_full_suite=True,
        )
        self.assertTrue(v_naive.ok, v_naive)
        self.assertAlmostEqual(v_naive.required_probe_pass_rate or 0.0, 0.60, places=4)

    def test_check_candidate_collect_and_screen_templates_enforce_deterministic_full_suite_parity(self) -> None:
        benches = [
            _make_mixed_action_env_bench(task_id=f"suite.ga_{i}@1", dataset="grp_a", seed=70 + i, n_steps=240)
            for i in range(2)
        ] + [
            _make_mixed_action_env_bench(task_id=f"suite.gb_{i}@1", dataset="grp_b", seed=80 + i, n_steps=240)
            for i in range(2)
        ]
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = Harness.load(_write_minimal_harness(root / "inc", name="g5b"))
            tools = EvolverTools(
                root=root / "ev",
                incumbent=inc,
                names=("a",),
                tag="g6",
                smoke=benches[0],
                others=benches[1:],
                runtime=None,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                generation=6,
                suite_gates=gates,
                seed_digest="different_seed_digest",
                fast_track_active=True,
            )
            copy_tree(inc.root, tools.work / "candidates" / "a")
            (tools.work / "proposals").mkdir(parents=True, exist_ok=True)
            pred_a = tools.work / "candidates" / "a" / "template" / "predictor.py"
            pred_a.write_text(pred_a.read_text(encoding="utf-8") + "\n# g6_tweak\n", encoding="utf-8")
            (tools.work / "proposals" / "a.md").write_text(
                "---\nbase: incumbent\n---\nTesting deterministic full-suite probe gate.\n",
                encoding="utf-8",
            )
            # Incumbent: grp_a=0.72, grp_b=0.90, overall=0.81 -> outer target=0.79, grp_a floor=0.70
            inc_reps = {
                benches[0].task.id: _ok_rep(0.38, probes=_full_probe(0.74, ac_rate=0.90), forecast_digest="inc0"),
                benches[1].task.id: _ok_rep(0.38, probes=_full_probe(0.70, ac_rate=0.90), forecast_digest="inc1"),
                benches[2].task.id: _ok_rep(0.38, probes=_full_probe(0.90, ac_rate=0.95), forecast_digest="inc2"),
                benches[3].task.id: _ok_rep(0.38, probes=_full_probe(0.90, ac_rate=0.95), forecast_digest="inc3"),
            }
            # Regressed candidate: grp_a=0.66 (< 0.70), grp_b=0.90, overall=0.78 (< outer 0.79)
            cand_reg_reps = {
                benches[0].task.id: _ok_rep(
                    0.39,
                    probes=_full_probe(
                        0.66,
                        ac_rate=0.90,
                        failed=["env_neg_lowers_y"],
                        failed_rates={"env_neg_lowers_y": 0.75},
                    ),
                    forecast_digest="cand0",
                ),
                benches[1].task.id: _ok_rep(
                    0.39,
                    probes=_full_probe(
                        0.66,
                        ac_rate=0.90,
                        failed=["env_neg_lowers_y"],
                        failed_rates={"env_neg_lowers_y": 0.8125},
                    ),
                    forecast_digest="cand1",
                ),
                benches[2].task.id: _ok_rep(0.39, probes=_full_probe(0.90, ac_rate=0.95), forecast_digest="cand2"),
                benches[3].task.id: _ok_rep(0.39, probes=_full_probe(0.90, ac_rate=0.95), forecast_digest="cand3"),
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reps),
                patch.object(tools, "_judge_template", return_value=cand_reg_reps),
            ):
                chk_bad = tools.check_candidate("a")
            self.assertFalse(chk_bad["ok"])
            self.assertTrue(chk_bad["smoke"]["probe_gate"]["deterministic_full_suite"])
            self.assertAlmostEqual(chk_bad["smoke"]["probe_gate"]["required_pass_rate"], 0.79, places=4)
            prob_txt = " | ".join(chk_bad["problems"])
            self.assertIn("env_neg_lowers_y", prob_txt)
            self.assertIn("75.00%", prob_txt)
            self.assertIn("suite.ga_0@1", prob_txt)

            # screen_templates(scope="fast") keeps 0.10 jitter (0.78 >= 0.69 -> advisory only, no hard warning!)
            vdir = tools.work / "variants" / "v_reg"
            vdir.mkdir(parents=True)
            (vdir / "predictor.py").write_text(pred_a.read_text(encoding="utf-8"), encoding="utf-8")
            fast_reps = {
                benches[0].task.id: _ok_rep(
                    0.39,
                    probes=_full_probe(0.75, ac_rate=0.90, sample_size=16, probe_scope="fast_subset"),
                    forecast_digest="f0",
                ),
                benches[2].task.id: _ok_rep(
                    0.39,
                    probes=_full_probe(0.81, ac_rate=0.95, sample_size=16, probe_scope="fast_subset"),
                    forecast_digest="f2",
                ),
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reps),
                patch.object(tools, "_judge_template", return_value=fast_reps),
                patch.object(tools, "_judge_template_pre", return_value={}),
            ):
                scr_fast = tools.screen_templates(["v_reg"], scope="fast")
            self.assertNotIn("probe_warning", scr_fast["variants"][0])

            # screen_templates(scope="full") surfaces probe_warning matching check_candidate parity!
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reps),
                patch.object(tools, "_judge_template", return_value=cand_reg_reps),
                patch.object(tools, "_judge_template_pre", return_value={}),
            ):
                scr_full = tools.screen_templates(["v_reg"], scope="full")
            self.assertIn("probe_warning", scr_full["variants"][0])

            # collect() also blocks the regressed candidate and passes once repaired!
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reps),
                patch.object(tools, "_judge_template", return_value=cand_reg_reps),
            ):
                collected_bad = tools.collect()
            self.assertFalse(collected_bad[0]["ok"])

            # Repair candidate probes (overall 0.85, grp_a 0.80) -> check_candidate & collect PASS!
            cand_repaired_reps = {
                benches[0].task.id: _ok_rep(0.39, probes=_full_probe(0.80, ac_rate=0.95), forecast_digest="rep0"),
                benches[1].task.id: _ok_rep(0.39, probes=_full_probe(0.80, ac_rate=0.95), forecast_digest="rep1"),
                benches[2].task.id: _ok_rep(0.39, probes=_full_probe(0.90, ac_rate=0.95), forecast_digest="rep2"),
                benches[3].task.id: _ok_rep(0.39, probes=_full_probe(0.90, ac_rate=0.95), forecast_digest="rep3"),
            }
            tools.closing.clear()
            pred_a.write_text(pred_a.read_text(encoding="utf-8") + "\n# g6_repaired\n", encoding="utf-8")
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reps),
                patch.object(tools, "_judge_template", return_value=cand_repaired_reps),
            ):
                chk_ok = tools.check_candidate("a")
                self.assertTrue(chk_ok["ok"], chk_ok.get("problems"))
                collected_ok = tools.collect()
            self.assertTrue(collected_ok[0]["ok"], collected_ok[0].get("problems"))


# ---------------------------------------------------------------------------
# RC-18: Mode B GPU cold-warmup aware resolve_collect_inspect_timeout_seconds
# ---------------------------------------------------------------------------


class TestV46RC18ModeBGpuCollectTimeout(unittest.TestCase):
    """RC-18 (NEW-JIE-4): Decouple Mode B GPU collect() timeout scaling from cpu_count <= 4."""

    def test_resolve_collect_inspect_timeout_scales_for_modeb_gpu_regardless_of_cpu_count(self) -> None:
        # 1) GH1 #694 replay: 12-vCPU L4 VM, 8 tasks, gpu_capacity=2, observed_screen=1151s -> 720s!
        self.assertEqual(
            resolve_collect_inspect_timeout_seconds(
                model_tools_enabled=True,
                cpu_count=12,
                observed_screen_seconds=1151.4,
                gpu_enabled=True,
                n_tasks=8,
                gpu_capacity=2,
            ),
            COLLECT_INSPECT_GPU_MAX_SECONDS,
        )
        # 2) Cold candidate never screened before collect() on 12-vCPU L4 VM with 8 tasks -> still 720s!
        self.assertEqual(
            resolve_collect_inspect_timeout_seconds(
                model_tools_enabled=True,
                cpu_count=12,
                observed_screen_seconds=0.0,
                gpu_enabled=True,
                n_tasks=8,
                gpu_capacity=2,
            ),
            720.0,
        )
        # 3) 4-task Mode B GPU suite (e.g. mc2 on 12-vCPU L4) -> 540s
        self.assertEqual(
            resolve_collect_inspect_timeout_seconds(
                model_tools_enabled=True,
                cpu_count=12,
                observed_screen_seconds=120.0,
                gpu_enabled=True,
                n_tasks=4,
                gpu_capacity=2,
            ),
            540.0,
        )
        # 4) High-vCPU Mode B auto-device with 8 tasks + slow observed screen (>=90s) -> 720s
        self.assertEqual(
            resolve_collect_inspect_timeout_seconds(
                model_tools_enabled=True,
                cpu_count=12,
                observed_screen_seconds=200.0,
                n_tasks=8,
            ),
            720.0,
        )
        # 4b) 2-task Mode B suite with observed GPU warmup >= 90s on 12-vCPU VM -> 540s
        self.assertEqual(
            resolve_collect_inspect_timeout_seconds(
                model_tools_enabled=True,
                cpu_count=12,
                observed_screen_seconds=10.0,
                observed_gpu_seconds=120.0,
                n_tasks=2,
            ),
            540.0,
        )
        # 5) Fast single-task Mode B test stays at 360s
        self.assertEqual(
            resolve_collect_inspect_timeout_seconds(
                model_tools_enabled=True,
                cpu_count=12,
                observed_screen_seconds=5.0,
                gpu_enabled=True,
                n_tasks=1,
            ),
            COLLECT_INSPECT_TIMEOUT_SECONDS_MODELS,
        )
        # 6) Mode A strictly preserves CPU timeout bounds (ignores GPU flags & n_tasks)
        self.assertEqual(
            resolve_collect_inspect_timeout_seconds(
                model_tools_enabled=False,
                cpu_count=12,
                observed_screen_seconds=500.0,
                gpu_enabled=True,
                n_tasks=8,
                gpu_capacity=2,
            ),
            COLLECT_INSPECT_TIMEOUT_SECONDS,
        )
        self.assertEqual(
            resolve_collect_inspect_timeout_seconds(
                model_tools_enabled=False,
                cpu_count=4,
                observed_screen_seconds=120.0,
            ),
            360.0,
        )
        # 7) Existing CPU-only high-vCPU contract (no GPU/n_tasks context) preserved verbatim
        self.assertEqual(
            resolve_collect_inspect_timeout_seconds(
                model_tools_enabled=True,
                cpu_count=8,
                observed_screen_seconds=500.0,
            ),
            COLLECT_INSPECT_TIMEOUT_SECONDS_MODELS,
        )

    def test_evolver_tools_collect_inspect_timeout_wires_gpu_and_task_count(self) -> None:
        benches = [
            _make_mixed_action_env_bench(task_id=f"suite.t{i}@1", seed=90 + i, n_steps=240)
            for i in range(8)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = Harness.load(_write_minimal_harness(root / "inc"))
            mctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_training_enabled=True,
                    model_device="cuda",
                ),
                artifacts=ArtifactStore(root / "arts"),
            )
            mctx.broker = SimpleNamespace(gpu_capacity=2, effective_device="cuda")  # type: ignore[assignment]
            tools_b = EvolverTools(
                root=root / "ev_b",
                incumbent=inc,
                names=("a",),
                tag="g6",
                smoke=benches[0],
                others=benches[1:],
                runtime=None,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                generation=6,
                model_context=mctx,
            )
            with patch("os.cpu_count", return_value=12):
                self.assertEqual(tools_b._collect_inspect_timeout_seconds(), 720.0)

            tools_a = EvolverTools(
                root=root / "ev_a",
                incumbent=inc,
                names=("a",),
                tag="g6",
                smoke=benches[0],
                others=benches[1:],
                runtime=None,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                generation=6,
            )
            tools_a._max_screen_call_seconds = 500.0
            with patch("os.cpu_count", return_value=12):
                self.assertEqual(tools_a._collect_inspect_timeout_seconds(), 240.0)


# ---------------------------------------------------------------------------
# Brief Budget (<= 10,000 chars across all 8 Mode B combos + Mode A) & Purity
# ---------------------------------------------------------------------------


class TestV46WS6BriefBudgetAndCorePurity(unittest.TestCase):
    def test_brief_stays_under_10k_across_all_8_modeb_combos_and_core_purity_is_clean(self) -> None:
        from scripts.build_colab_release import validate_core_purity

        bench = _make_mixed_action_env_bench(task_id="syn.brief@1", seed=99, n_steps=240)
        suite = SuiteSpec(
            id="ws6.modeb@1",
            title="WS6 Mode B Brief Check",
            train=(bench.task.id,),
            holdout=(),
            gates=SuiteGates(min_delta=0.005, require_probes=True, min_probe_pass_rate=0.70),
        )
        inc = resolve_harness("seed")
        with tempfile.TemporaryDirectory() as tmp:
            arts = ArtifactStore(Path(tmp) / "arts")
            # All 2^3 = 8 combinations of (pretrained, training, acquire) — covers Mode A (F,F,F) + Mode B!
            for pre_on, trn_on, acq_on in itertools.product((False, True), repeat=3):
                with self.subTest(pretrained=pre_on, training=trn_on, acquire=acq_on):
                    mode_b_enabled = bool(pre_on or trn_on)
                    ctx = ModelToolsContext.from_config(
                        ModelToolsConfig(
                            model_tools_enabled=mode_b_enabled,
                            model_pretrained_enabled=pre_on,
                            model_training_enabled=trn_on,
                            model_acquire_enabled=acq_on if mode_b_enabled else False,
                        ),
                        run_id="evo:ws6:brief",
                        generation=2,
                        artifacts=arts,
                    )
                    md = brief(
                        generation=2,
                        suite=suite,
                        tasks=[bench.task],
                        benches={bench.task.id: bench},
                        names=("a", "b"),
                        repeats=2,
                        episode_minutes=35.0,
                        episode_tokens=1_000_000,
                        model=None,
                        incumbent=inc,
                        limits=Limits(),
                        forbidden=(),
                        minutes=65.0,
                        tokens=6_000_000,
                        deadline=clock.now() + 3900.0,
                        model_context=ctx,
                    )
                    self.assertLessEqual(
                        len(md),
                        10_000,
                        f"brief({pre_on=}, {trn_on=}, {acq_on=}) = {len(md)} > 10,000",
                    )

        # Core purity gate: zero violations across entire repository
        self.assertEqual(validate_core_purity(REPO_ROOT), [])


if __name__ == "__main__":
    unittest.main()
