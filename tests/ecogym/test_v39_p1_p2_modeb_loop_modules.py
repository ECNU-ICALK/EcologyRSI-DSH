"""V39 regression tests for P1-1, P1-2, P2-1, and P2-2 root-cause fixes."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes import sandbox as sbx
from ecogym.episodes.judge import JUDGE_PROTOCOL, Limits, calibration_fit_prefix_data
from ecogym.episodes.models import acquire as acquire_mod
from ecogym.episodes.models import policy_contract as pc_mod
from ecogym.episodes.models import sandbox_py as sdk_mod
from ecogym.episodes.models.sequence_features import compile_sequence_action_policy
from ecogym.episodes.models.tabular_features import resolve_action_mode as tab_resolve_action_mode
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import ToolError
from ecogym.evaluation.gates import ADOPTION_REASON_RANKS, GatePolicy, evaluate_pareto_modularize
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.suite import TaskPair, compare_suite
from ecogym.evolution.evidence import render_modules_starter_guide
from ecogym.evolution.evolver import (
    PROMPT_BLOAT_CHARS,
    TEMPLATE_BLOAT_WARN_LINES,
    EvolverTools,
    _build_train_prefix_schema_preview,
    _check_weights_package_abi_compatibility_shared,
    _CircuitBreakerRefusal,
    _is_action_policy_enforced,
    _select_follow_up_widest,
)
from ecogym.evolution.loop import (
    VOI_REPROBE_INTERVAL,
    Evolution,
    EvolveConfig,
    Snapshot,
    _merge_split_lane_rankings,
    compute_holdout_verify_reserve_seconds,
)
from ecogym.evolution.records import EPISODE_KIND_REUSED_PRIOR_RUN, EpisodeKind, is_same_run_reuse
from ecogym.harness import seed
from ecogym.harness.modules import (
    MODULE_KINDS,
    materialize_modules_package,
    validate_modules,
)
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates

from .helpers import synthetic_bench, synthetic_task

try:
    LIVE_RUNTIME = sbx.discover_runtime()
except (sbx.SandboxUnavailable, OSError):
    LIVE_RUNTIME = None
HAVE_SANDBOX = sbx.available() and LIVE_RUNTIME is not None
requires_sandbox = unittest.skipUnless(HAVE_SANDBOX, "agent runtime or sandbox backend not available")


def _dummy_runtime(root: Path) -> Runtime:
    dsh = root / "dsh"
    dsh.write_text("#!/bin/sh\n", encoding="utf-8")
    return Runtime(
        python=Path(sys.executable),
        python_roots=(Path(sys.prefix),),
        node_root=root / "node",
        dsh=dsh,
    )


def _make_evo(tmp: Path, *, suite_id: str = "syn_demo", **cfg_kwargs) -> Evolution:
    tasks = [synthetic_task(id=f"syn:t{i}", dataset="g0") for i in range(4)]
    suite = SimpleNamespace(
        id=suite_id,
        title=suite_id,
        train=[t.id for t in tasks],
        holdout=[],
        digest="sd_demo",
        gates=SuiteGates(min_delta=0.005, task_cap=0.03),
        tasks=lambda kind="train": list(tasks) if kind == "train" else [],
    )
    cfg = EvolveConfig(suite=suite_id, **cfg_kwargs)
    with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
        evo = Evolution(cfg, tmp / "ledger.sqlite3")
    evo.tasks = tasks
    return evo


def _make_eval(stage, score_val: float, *, seed_num: int = 0, name: str = "m") -> Evaluation:
    rng = np.random.default_rng(seed_num)
    obs = stage.observed
    base = stage.baseline
    err_base = base - obs
    raw_target = max(0.05, 1.0 - float(score_val))
    jitter = rng.normal(0.0, 0.002, size=stage.size)
    mult = np.clip(raw_target + jitter, 0.05, 2.0)
    pred = obs + err_base * mult[None, :]
    ev = Evaluation(Genome(name, {}), stage, pred, np.zeros(len(stage.cells), dtype=int))
    cur = ev.score()
    if np.isfinite(cur) and abs(cur - score_val) > 1e-6:
        cur_ratio = max(1e-6, 1.0 - cur)
        scale = raw_target / cur_ratio
        pred2 = obs + (pred - obs) * scale
        ev = Evaluation(Genome(name, {}), stage, pred2, np.zeros(len(stage.cells), dtype=int))
    return ev


class TestV39P11LifecycleReserveAndRule3b(unittest.TestCase):
    def test_holdout_verify_reserve_scales_with_empirical_failure_rate_and_throttling(self) -> None:
        def _make_view(ep_secs: list[float], bad_count: int) -> dict:
            eps = []
            for idx, sec in enumerate(ep_secs):
                eps.append({
                    "episode": f"ep:{idx}",
                    "status": "timeout" if idx < bad_count else "finished",
                    "seconds": sec,
                })
            return {
                "seed": {"digest": "d_seed"},
                "incumbent": "d_win",
                "suite": {"holdout_tasks": 6},
                "rounds": [{"generation": 0, "finished": True, "episodes": eps}],
            }

        cfg = EvolveConfig(
            suite="greenhouse.control.climate@1",
            auto_verify_on_finish=True,
            holdout_verify_reserve_seconds=2400.0,
            minutes=35.0,  # nominal = 2100s (matches Colab production)
            repeats=2,
            concurrency=8,  # 2 arms * 2 holdout * 2 reps = 8 eps -> 1 wave; nominal_reserve = 3000s
        )
        # V40 R=4 target on C=8, 2 arms, 2 holdout -> 2 waves -> nominal_reserve = 5100s
        # 0% failure rate -> 0.25 * p90 retry slot (max(5100, 4725) = 5100s)
        r_clean = compute_holdout_verify_reserve_seconds(
            cfg, _make_view([2100.0] * 20, bad_count=0), holdout_task_count=2
        )
        # 5% (< 10%) failure rate -> 0.50 * p90 retry slot (2*2100 + 1050 = 5250s)
        r_low = compute_holdout_verify_reserve_seconds(
            cfg, _make_view([2100.0] * 20, bad_count=1), holdout_task_count=2
        )
        # 25% (>= 10%) failure rate -> 1.00 * p90 retry slot (2*2100 + 2100 = 6300s)
        r_high = compute_holdout_verify_reserve_seconds(
            cfg, _make_view([2100.0] * 20, bad_count=5), holdout_task_count=2
        )
        self.assertEqual(r_clean, 5100.0)
        self.assertLess(r_clean, r_low)
        self.assertLess(r_low, r_high)

        # Throttled storm (p90 > 1.05 * nominal) preserves full 1.0 * p90 retry slot even at 0% failure
        r_throttled = compute_holdout_verify_reserve_seconds(
            cfg, _make_view([2800.0] * 20, bad_count=0), holdout_task_count=2
        )
        self.assertGreater(r_throttled, r_high)

    def test_auto_fast_track_state_defers_optional_reprobe_under_wind_down(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evo = _make_evo(Path(tmp), auto_fast_track=True)
            tasks = [f"syn:t{i}" for i in range(4)]
            agent_round = {
                "generation": 1,
                "finished": True,
                "plan": {"fast_track": False},
                "incumbent": "inc0",
                "incumbent_after": "inc0",
                "episodes": [
                    {
                        "episode": f"ep:g1:{i}",
                        "harness": "inc0",
                        "role": "incumbent",
                        "task": tasks[i % 4],
                        "status": "finished",
                        "score": 0.25,
                        "score_status": "ok",
                        "score_stage": "model_selection",
                        "score_limits_match": True,
                        "judge_protocol": JUDGE_PROTOCOL,
                        "exit_code": 0,
                        "scored_start": True,
                    }
                    for i in range(8)
                ],
                "template_attribution": {
                    "arms": {
                        "incumbent": {
                            "harness": "inc0",
                            "tasks": {
                                t: {
                                    "template": {"status": "ok", "score": 0.25},
                                    "episode_mean": 0.25,
                                    "episode_over_template": 0.0,
                                    "episode_count": 2,
                                    "scored_start_count": 2,
                                }
                                for t in tasks
                            },
                        }
                    }
                },
                "candidates": [],
            }
            ft_rounds = [
                {
                    "generation": g,
                    "finished": True,
                    "adopted": True,
                    "plan": {"fast_track": True},
                    "incumbent_after": f"d{g}",
                    "episodes": [],
                    "candidates": [{"name": "a", "digest": f"d{g}", "adopted": True, "template_only": True}],
                }
                for g in range(2, VOI_REPROBE_INTERVAL + 3)
            ]
            view = {
                "incumbent": f"d{VOI_REPROBE_INTERVAL + 2}",
                "seed": {"digest": "inc0"},
                "rounds": [agent_round, *ft_rounds],
            }
            elig_normal, _ = evo._auto_fast_track_state(view, ignore_reprobe_due=False)
            elig_deferred, _ = evo._auto_fast_track_state(view, ignore_reprobe_due=True)
            self.assertFalse(elig_normal)
            self.assertTrue(elig_deferred)

    def test_prior_run_incumbent_gen0_profile_detects_warm_start_and_ft_adopted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ledger_p = tmp_p / "ledger.sqlite3"
            with Ledger(ledger_p) as db:
                db.append(
                    "evo:prev1",
                    "evolve_started",
                    {
                        "suite": {"id": "syn_demo", "digest": "sd_demo"},
                        "seed": {"digest": "d_seed"},
                        "incumbent": "d_seed",
                    },
                )
                db.append(
                    "evo:prev1",
                    "round_started",
                    {"generation": 1, "incumbent": "d_seed"},
                )
                db.append(
                    "evo:prev1",
                    "candidate_proposed",
                    {"generation": 1, "name": "a", "digest": "d_prev_win"},
                )
                db.append(
                    "evo:prev1",
                    "round_planned",
                    {"generation": 1, "fast_track": True, "candidates": ["a"]},
                )
                db.append(
                    "evo:prev1",
                    "harness_adopted",
                    {"generation": 1, "name": "a", "digest": "d_prev_win", "delta": 0.05},
                )
                db.append(
                    "evo:prev1",
                    "round_finished",
                    {
                        "generation": 1,
                        "adopted": "a",
                        "incumbent": "d_prev_win",
                    },
                )
            evo = _make_evo(tmp_p, use_prior_runs=True)
            warm, ft = evo._prior_run_incumbent_gen0_profile("evo:cur", SimpleNamespace(digest="d_prev_win"))
            self.assertTrue(warm)
            self.assertTrue(ft)


class TestV39P12ModeBPolicyAbiBreakerSdkAndDryRun(unittest.TestCase):
    def test_wildcard_action_policy_ignores_environment_columns_in_tabular_and_sequence(self) -> None:
        pol = {"y1": {"*": "masked"}}
        # Tabular: wildcard '*' MUST NOT constrain environment columns (is_action_col=False)
        self.assertEqual(tab_resolve_action_mode("y1", "env_other", action_policy=pol, is_action_col=False), "free")
        # Wildcard '*' MUST still constrain action columns (is_action_col=True)
        self.assertEqual(tab_resolve_action_mode("y1", "act_valve", action_policy=pol, is_action_col=True), "masked")
        # Explicit column rule still applies regardless of is_action_col
        pol_exp = {"y1": {"env_other": "masked"}}
        self.assertEqual(
            tab_resolve_action_mode("y1", "env_other", action_policy=pol_exp, is_action_col=False),
            "masked",
        )

        # Sequence: compile_sequence_action_policy masks act_valve under '*', leaves env_other unconstrained (None)!
        mat, enforced = compile_sequence_action_policy(
            targets=["y1"],
            future_columns=["act_valve", "env_other"],
            future_specs=[
                {"name": "act_valve", "role": "action"},
                {"name": "env_other", "role": "environment"},
            ],
            action_policy=pol,
        )
        self.assertTrue(enforced)
        self.assertIsNotNone(mat)
        assert mat is not None
        self.assertEqual(mat[0][0], 0, "action slot must be masked (0) by '*'")
        self.assertIsNone(mat[1][0], "environment slot must NOT be masked by '*'")

    def test_control_blind_true_strictly_enforces_masked_action_policy(self) -> None:
        pol_masked = {"y1": {"act_a": "masked", "*": "neutral"}}
        pol_pos = {"y1": {"act_a": "positive"}}

        self.assertTrue(
            pc_mod.control_blind_enforces_action_policy(pol_masked, control_blind=True, action_columns={"act_a"})
        )
        self.assertFalse(
            pc_mod.control_blind_enforces_action_policy(pol_masked, control_blind=False, action_columns={"act_a"})
        )
        self.assertFalse(
            pc_mod.control_blind_enforces_action_policy(pol_pos, control_blind=True, action_columns={"act_a"})
        )

        # Sequence proof with control_blind=True marks enforced=True for masked policy
        proof = pc_mod.build_sequence_policy_proof(
            {"action_policy": pol_masked},
            trainer="patchtst",
            policy_requested=True,
            compiled_ok=False,
            n_fut=0,
            has_compiled_monotonicity=False,
            control_head_active=False,
            targets=["y1"],
            control_blind=True,
            action_columns={"act_a"},
        )
        self.assertTrue(proof.enforced)
        self.assertEqual(proof.mechanism, "control_blind_mask")

        # _is_action_policy_enforced honors host-side control_blind=True even when boilerplate metrics.json
        # wrote action_policy_enforced=False (without explicit compiled_policy_proof override).
        self.assertTrue(
            _is_action_policy_enforced(
                {"metrics": {"action_policy_enforced": False}},
                is_builtin_trainer=False,
                is_sequence=False,
                eff_action_policy=pol_masked,
                control_blind=True,
                action_columns={"act_a"},
            )
        )
        # Positive sign policy is NOT satisfied by control_blind=True
        self.assertFalse(
            _is_action_policy_enforced(
                {"metrics": {"action_policy_enforced": False}},
                is_builtin_trainer=False,
                is_sequence=False,
                eff_action_policy=pol_pos,
                control_blind=True,
                action_columns={"act_a"},
            )
        )
        # Empty action_columns=[] (task with zero action columns) MUST NOT falsely enforce env masks or '*'!
        self.assertFalse(
            pc_mod.control_blind_enforces_action_policy(
                {"y1": {"env_col": "masked"}}, control_blind=True, action_columns=[]
            )
        )
        self.assertFalse(
            pc_mod.control_blind_enforces_action_policy(
                {"y1": {"*": "masked"}}, control_blind=True, action_columns=[]
            )
        )

    def test_unified_abi_precheck_and_persistent_failed_packages_block_companion_weights(self) -> None:
        # Resolve non-catalog companion package mapping (granite-tsfm / tsfm_public)
        comp_pkgs = acquire_mod.resolve_repo_companion_packages("ibm-granite/granite-timeseries-ttm-r2")
        self.assertTrue(any("tsfm" in p.lower() for p in comp_pkgs), comp_pkgs)

        with tempfile.TemporaryDirectory() as tmp:
            reg_root = Path(tmp) / "acq"
            reg = acquire_mod.AcquiredResourceRegistry(root=reg_root)
            reg.record_failed_package(
                name="granite-tsfm",
                spec="granite-tsfm>=0.2",
                error="torch==2.10.0+cu128 incompatible with granite-tsfm requiring torch<2.6",
                protected_torch="2.10.0+cu128",
                abi_conflict=True,
            )
            listed = reg.list_failed_packages()
            self.assertIsInstance(listed, dict)
            self.assertEqual(len(listed), 1)
            self.assertIn("granite-tsfm", listed)
            self.assertTrue(listed["granite-tsfm"]["abi_conflict"])

            # Direct acquire.check_package_abi_compatibility & shared helper block using persisted failure!
            abi_res = acquire_mod.check_package_abi_compatibility(
                [],
                repo_id="ibm-granite/granite-timeseries-ttm-r2",
                registry=reg,
            )
            self.assertFalse(abi_res["compatible"])
            self.assertEqual(abi_res["source"], "persisted_failure")

            # Shared Discovery/Build pre-check helper reads dict values from reg.list_failed_packages() cleanly!
            orig_reg_cls = acquire_mod.AcquiredResourceRegistry
            with patch.object(
                acquire_mod, "AcquiredResourceRegistry", lambda root=None: orig_reg_cls(reg_root)
            ):
                blocked = _check_weights_package_abi_compatibility_shared(
                    "ibm-granite/granite-timeseries-ttm-r2",
                    py_exe=None,
                    acquire_mod=acquire_mod,
                    failed_map={},
                )
                self.assertIsNotNone(blocked)
                assert blocked is not None
                self.assertFalse(blocked["ok"])
                self.assertTrue(blocked["abi_conflict"])

                # Different protected_torch in current model_python ignores stale failed_packages record!
                with (
                    patch.object(acquire_mod, "_probe_dist_versions", return_value={"torch": "2.5.0"}),
                    patch.object(
                        acquire_mod,
                        "check_package_abi_compatibility",
                        return_value={"compatible": True, "source": "ok"},
                    ),
                ):
                    not_blocked = _check_weights_package_abi_compatibility_shared(
                        "ibm-granite/granite-timeseries-ttm-r2",
                        py_exe=Path(sys.executable),
                        acquire_mod=acquire_mod,
                        failed_map={},
                    )
                    self.assertIsNone(not_blocked)

            # Recording a successful package clears its failed_package entry
            reg.record_package(name="granite-tsfm", spec="granite-tsfm>=0.2", version="0.3.0")
            self.assertEqual(reg.list_failed_packages(), {})

            # Subprocess-mocked dry-run solver path:
            # (a) Selective multi-package ABI conflict persists ONLY conflicting pkg into failed_packages
            fake_proc_conflict = SimpleNamespace(
                returncode=1,
                stdout="",
                stderr="error: No solution found because granite-tsfm>=0.2 depends on torch<2.6",
            )
            with (
                patch.object(
                    acquire_mod,
                    "_probe_dist_versions",
                    side_effect=[{"torch": "2.10.0"}, {"good-pkg": None, "granite-tsfm": None}],
                ),
                patch.object(acquire_mod, "_run_subprocess_bounded", return_value=(fake_proc_conflict, False, False)),
            ):
                dry_conflict = acquire_mod.check_package_abi_compatibility(
                    ["good-pkg>=1.0", "granite-tsfm>=0.2"],
                    model_python=Path(sys.executable),
                    registry=reg,
                )
            self.assertFalse(dry_conflict["compatible"])
            self.assertEqual(dry_conflict["source"], "dry_run_solver")
            self.assertEqual(dry_conflict["conflicting_packages"], ["granite-tsfm"])
            persisted = reg.list_failed_packages()
            self.assertIn("granite-tsfm", persisted)
            self.assertNotIn("good-pkg", persisted)

            # (b) Offline / timeout dry-run degrades gracefully to source="offline_unverified" (compatible=True)
            with (
                patch.object(
                    acquire_mod,
                    "_probe_dist_versions",
                    side_effect=[{"torch": "2.10.0"}, {"other-pkg": None}],
                ),
                patch.object(acquire_mod, "_run_subprocess_bounded", return_value=(None, True, False)),
            ):
                dry_offline = acquire_mod.check_package_abi_compatibility(
                    ["other-pkg>=1.0"],
                    model_python=Path(sys.executable),
                    registry=reg,
                )
            self.assertTrue(dry_offline["compatible"])
            self.assertEqual(dry_offline["source"], "offline_unverified")
            self.assertNotIn("other-pkg", reg.list_failed_packages())

    def test_ecogym_train_sdk_isolated_import_and_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            sdk_path = sdk_mod.install_train_sdk(d)
            self.assertTrue(sdk_path.is_file())
            launcher = d / "_launcher.py"
            launcher.write_text(
                "import runpy, sys\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
                "sys.argv = [sys.argv[1]]\n"
                "runpy.run_path(sys.argv[0], run_name='__main__')\n",
                encoding="utf-8",
            )
            script = d / "test_use_sdk.py"
            script.write_text(
                textwrap.dedent(
                    """\
                    import json, pathlib
                    import numpy as np
                    import ecogym_train_sdk as sdk

                    vals = np.arange(20, dtype=float).reshape(10, 2)
                    seg = np.array([1, 1, 1, 2, 2, 2, 2, 2, 2, 2], dtype=np.int64)
                    tail, valid_rows = sdk.slice_segment_tail(vals, segment_id=seg, lookback=4)
                    assert tail.shape == (4, 2) and valid_rows == 4 and float(tail[0, 0]) == 12.0
                    # Must never cross segment boundary into seg 1 (only 7 rows in seg 2)
                    tail_pad, vr_pad = sdk.slice_segment_tail(vals, segment_id=seg, lookback=9)
                    assert tail_pad.shape == (9, 2) and vr_pad == 7 and np.isnan(tail_pad[0, 0])
                    # validate_feature_matrix rejects NaN by default and accepts finite matrix
                    try:
                        sdk.validate_feature_matrix(np.array([[1.0, float('nan')], [2.0, 3.0]]))
                        raise AssertionError("expected ValueError on NaN")
                    except ValueError:
                        pass
                    X = sdk.validate_feature_matrix(np.array([[1.0, 2.0], [3.0, 4.0]]), expected_dim=2)
                    assert np.all(np.isfinite(X))
                    W = np.array([[1.0, 0.5], [0.0, 2.0]])
                    b = np.array([0.1, -0.1])
                    y = sdk.linear_forward(X, W, b)
                    assert y.shape == (2, 2)
                    out_npz = pathlib.Path(__file__).parent / "w.npz"
                    sdk.save_weights_npz(out_npz, {"W": W, "b": b}, metadata={"arch": "linear_v1"})
                    loaded_w, loaded_meta = sdk.load_weights_npz(out_npz)
                    assert np.allclose(loaded_w["W"], W) and loaded_meta["arch"] == "linear_v1"
                    print(json.dumps({"ok": True}))
                    """
                ),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, "-I", "-B", str(launcher), str(script)],
                capture_output=True,
                text=True,
                check=False,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(json.loads(proc.stdout.strip())["ok"])

    def test_dry_run_custom_trainer_mode_b_only_zero_budget_and_config_keyed_breaker(self) -> None:
        b1 = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt = _dummy_runtime(root)
            inc = seed()
            ra = root / "ra"
            (ra / "work" / "candidates" / "a").mkdir(parents=True)
            tools_a = EvolverTools(
                root=ra,
                incumbent=inc,
                names=("a",),
                tag="g1",
                smoke=b1,
                runtime=rt,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=lambda _k, _p: None,
                generation=1,
            )
            # Mode A MUST NOT expose dry_run_custom_trainer!
            names_a = {t.name for t in tools_a.catalog()}
            self.assertNotIn("dry_run_custom_trainer", names_a)

            # Mode B exposes dry_run_custom_trainer when training is enabled
            rb = root / "rb"
            (rb / "work" / "candidates" / "a").mkdir(parents=True)
            mctx = SimpleNamespace(
                enabled=True,
                config=SimpleNamespace(
                    model_training_enabled=True,
                    model_pretrained_enabled=False,
                    model_acquire_enabled=False,
                    model_device="cpu",
                    model_train_seconds=60.0,
                    model_max_trains_per_gen=4,
                    enabled_models=(),
                ),
                is_model_allowed=lambda *_a, **_k: True,
                refund_train_budget=lambda *_a, **_k: None,
                run_id="evo:test_mb",
            )
            tools_b = EvolverTools(
                root=rb,
                incumbent=inc,
                names=("a",),
                tag="g1",
                smoke=b1,
                runtime=rt,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=lambda _k, _p: None,
                generation=1,
                model_context=mctx,
            )
            names_b = {t.name for t in tools_b.catalog()}
            self.assertIn("dry_run_custom_trainer", names_b)

            # Calling dry_run_custom_trainer catches ToolError cleanly and does NOT increment _train_failed_attempts
            (tools_b.work / "t_script.py").write_text("print('hi')\n", encoding="utf-8")
            with patch.object(
                tools_b,
                "_run_custom_trainer_script",
                side_effect=_CircuitBreakerRefusal("breaker tripped"),
            ):
                res_dry = tools_b.dry_run_custom_trainer("t_script.py")
                self.assertFalse(res_dry["ok"])
                self.assertEqual(res_dry["budget_consumed"], 0)
                self.assertEqual(int(getattr(tools_b, "_train_failed_attempts", 0)), 0)

    @requires_sandbox
    def test_live_sandbox_dry_run_custom_trainer_and_config_keyed_circuit_breaker(self) -> None:
        assert LIVE_RUNTIME is not None
        b1 = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "work" / "candidates" / "a").mkdir(parents=True)
            mctx = SimpleNamespace(
                enabled=True,
                config=SimpleNamespace(
                    model_training_enabled=True,
                    model_pretrained_enabled=False,
                    model_acquire_enabled=False,
                    model_device="cpu",
                    model_train_seconds=60.0,
                    model_max_trains_per_gen=4,
                    enabled_models=(),
                ),
                is_model_allowed=lambda *_a, **_k: True,
                refund_train_budget=lambda *_a, **_k: None,
                run_id="evo:live_breaker",
            )
            tools = EvolverTools(
                root=root,
                incumbent=seed(),
                names=("a",),
                tag="g1",
                smoke=b1,
                runtime=LIVE_RUNTIME,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=lambda _k, _p: None,
                generation=1,
                model_context=mctx,
            )
            script_src = (
                "import argparse, json\n"
                "from pathlib import Path\n"
                "import numpy as np\n"
                "import ecogym_train_sdk as sdk\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--data-dir', required=True)\n"
                "p.add_argument('--output-dir', required=True)\n"
                "p.add_argument('--config', required=True)\n"
                "args = p.parse_args()\n"
                "out = Path(args.output_dir)\n"
                "cfg = (json.loads(Path(args.config).read_text(encoding='utf-8')).get('config') or {})\n"
                "sdk.save_weights_npz(\n"
                "    out / 'weights.npz',\n"
                "    {'scale': np.array([float(cfg.get('scale', 1.0))], dtype=np.float32)},\n"
                "    metadata={'ok': True},\n"
                ")\n"
                "bad = \"raise RuntimeError('forced_dry_fail')\" if cfg.get('fail_dry') else 'pass'\n"
                "mdef = (\n"
                "    'import numpy as np\\n'\n"
                "    'import ecogym_train_sdk as sdk\\n'\n"
                "    'def predict(weights_path, arrays, manifest, spec):\\n'\n"
                "    f'    {bad}\\n'\n"
                "    '    w, _m = sdk.load_weights_npz(weights_path)\\n'\n"
                "    '    scale = float(np.asarray(w[\"scale\"]).reshape(-1)[0])\\n'\n"
                "    '    hist = np.asarray(arrays[\"history_tail\"], dtype=np.float64)\\n'\n"
                "    '    targets = list((spec or {}).get(\"targets\") or [\"y\"])\\n'\n"
                "    '    horizons = list((spec or {}).get(\"horizons\") or [1])\\n'\n"
                "    '    last = float(hist[-1, 0]) if hist.size else 0.0\\n'\n"
                "    '    return {t: [last * scale + 0.01 * h for h in horizons] for t in targets}\\n'\n"
                ")\n"
                "(out / 'model_def.py').write_text(mdef, encoding='utf-8')\n"
                "(out / 'metrics.json').write_text(json.dumps({'ok': True}), encoding='utf-8')\n"
            )
            (tools.work / "my_trainer.py").write_text(script_src, encoding="utf-8")

            # 1) Live sandbox dry_run_custom_trainer accepts BOTH 'my_trainer.py' and 'custom:my_trainer.py'
            res_plain = tools.dry_run_custom_trainer("my_trainer.py", config={"scale": 1.0})
            self.assertTrue(res_plain["ok"], res_plain)
            self.assertEqual(res_plain["budget_consumed"], 0)
            self.assertTrue((res_plain.get("contract_dry_run") or {}).get("ok"))
            res_pref = tools.dry_run_custom_trainer("custom:my_trainer.py", config={"scale": 1.0})
            self.assertTrue(res_pref["ok"], res_pref)

            # 2) Real config-keyed circuit breaker: 2 identical fails -> 3rd trips _CircuitBreakerRefusal
            # without bumping _train_failed_attempts; changing config OR control_blind bypasses stale breaker!
            td = [calibration_fit_prefix_data(b1)]
            for _ in range(2):
                with self.assertRaises(ToolError):
                    tools._run_custom_trainer_script(
                        script_rel="my_trainer.py",
                        name="m_fail",
                        kind="custom_seq",
                        train_data=td,
                        train_task_ids=[b1.task.id],
                        feature_schema={},
                        config={"fail_dry": True, "scale": 1.0},
                        timeout=30.0,
                        control_blind=False,
                    )
            with self.assertRaises(_CircuitBreakerRefusal):
                tools._run_custom_trainer_script(
                    script_rel="my_trainer.py",
                    name="m_fail",
                    kind="custom_seq",
                    train_data=td,
                    train_task_ids=[b1.task.id],
                    feature_schema={},
                    config={"fail_dry": True, "scale": 1.0},
                    timeout=30.0,
                    control_blind=False,
                )
            # Changing config bypasses stale breaker cleanly (dry_run_only=False would save artifact; check no refusal!)
            with patch.object(tools, "_artifact_store") as mock_store:
                mock_store.return_value.save.return_value = {"digest": "d_ok"}
                res_cfg_changed = tools._run_custom_trainer_script(
                    script_rel="my_trainer.py",
                    name="m_ok_cfg",
                    kind="custom_seq",
                    train_data=td,
                    train_task_ids=[b1.task.id],
                    feature_schema={},
                    config={"fail_dry": False, "scale": 1.0},
                    timeout=30.0,
                    control_blind=False,
                )
                self.assertEqual(res_cfg_changed["manifest"]["digest"], "d_ok")
                # Changing control_blind=True also bypasses the control_blind=False breaker key!
                res_cb_changed = tools._run_custom_trainer_script(
                    script_rel="my_trainer.py",
                    name="m_ok_cb",
                    kind="custom_seq",
                    train_data=td,
                    train_task_ids=[b1.task.id],
                    feature_schema={},
                    config={"fail_dry": False, "scale": 1.0},
                    timeout=30.0,
                    control_blind=True,
                )
                self.assertEqual(res_cb_changed["manifest"]["digest"], "d_ok")

    def test_train_prefix_schema_preview_emits_segment_stats_and_short_panel_advisory(self) -> None:
        b1 = synthetic_bench()
        n_rows = len(b1.frame.time)
        short_seg = np.arange(n_rows, dtype=np.int64) // 6
        fake_item = {
            "task_id": b1.task.id,
            "stage": "calibration_fit_prefix",
            "step": "1d",
            "columns": ["y"],
            "future_columns": [],
            "values": np.ones((n_rows, 1), dtype=np.float64),
            "time": np.arange(n_rows, dtype=np.int64),
            "segment_id": short_seg,
            "rows": n_rows,
            "spec": {"columns": [{"name": "y", "role": "target"}], "targets": ["y"], "horizons": [1, 2]},
        }
        with patch("ecogym.evolution.evolver.calibration_fit_prefix_data", return_value=fake_item):
            prev = _build_train_prefix_schema_preview([b1])
        self.assertIn("short_panel_advisory", prev)
        t0 = prev["tasks"][0]
        self.assertLessEqual(t0["p90_segment_len"], 16.0)
        self.assertGreater(t0["segment_count"], 1)
        self.assertIn("usable_windows", t0)


class TestV39P21ModulesErgonomicsDualScaleParetoAndP22Reuse(unittest.TestCase):
    def test_scaffold_module_in_variants_inheritance_and_direct_symbol_exports(self) -> None:
        b1 = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt = _dummy_runtime(root)
            r_dir = root / "r"
            work = r_dir / "work"
            (work / "candidates" / "a").mkdir(parents=True)
            (work / "variants" / "v1").mkdir(parents=True)
            tools = EvolverTools(
                root=r_dir,
                incumbent=seed(),
                names=("a",),
                tag="g1",
                smoke=b1,
                runtime=rt,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=lambda _k, _p: None,
                generation=1,
            )
            # Scaffold directly inside variants/v1/
            res = tools.scaffold_module(
                variant="v1",
                module_id="smooth_clip",
                kind="calibrator",
                scope="predictor",
                root_cause_class="variance_overfit",
                summary="Bounded median anchor for finite series",
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["variant"], "v1")
            self.assertTrue((work / "variants" / "v1" / "modules" / "smooth_clip" / "impl.py").is_file())
            self.assertEqual(validate_modules(work / "variants" / "v1"), [])

            # Add an extra helper function to impl.py and verify direct `from harness_modules.smooth_clip import ...`
            impl_p = work / "variants" / "v1" / "modules" / "smooth_clip" / "impl.py"
            impl_p.write_text(
                impl_p.read_text(encoding="utf-8") + "\ndef custom_helper(x):\n    return float(x) * 2.0\n",
                encoding="utf-8",
            )
            pkg_dir = materialize_modules_package(work / "variants" / "v1", root / "pkg_out" / "harness_modules")
            self.assertIsNotNone(pkg_dir)
            assert pkg_dir is not None
            sub_init = (pkg_dir / "smooth_clip" / "__init__.py").read_text(encoding="utf-8")
            self.assertIn("custom_helper", sub_init)
            self.assertIn("run", sub_init)

            # Stage variant modules inherits incumbent/modules and overlays variants/v1/modules
            fake_inc_root = root / "inc_h"
            (fake_inc_root / "modules" / "inc_mod").mkdir(parents=True)
            (fake_inc_root / "modules" / "inc_mod" / "module.toml").write_text("id='inc_mod'\n", encoding="utf-8")
            tools.incumbent = SimpleNamespace(root=fake_inc_root)
            stage_folder = root / "stage_check"
            (stage_folder / "template").mkdir(parents=True)
            tools._stage_variant_modules(
                work / "variants" / "v1", work / "variants" / "v1", stage_folder / "template", stage_folder
            )
            self.assertTrue((stage_folder / "modules" / "inc_mod" / "module.toml").is_file())
            self.assertTrue((stage_folder / "modules" / "smooth_clip" / "impl.py").is_file())

    def test_starter_guide_ssot_fast_track_note_dual_scale_and_pareto_modularize(self) -> None:
        # 1) Starter guide uses MODULE_KINDS SSoT and stays <= 42 lines
        guide = render_modules_starter_guide()
        self.assertLessEqual(len(guide.splitlines()), 42)
        for k in MODULE_KINDS:
            self.assertIn(k, guide)

        # 2) _fast_track_note explicitly allows scope="predictor" modules
        with tempfile.TemporaryDirectory() as tmp:
            evo = _make_evo(Path(tmp), template_fast_track=True)
            ft_txt = evo._fast_track_note(1, {"incumbent": "d0", "rounds": []})
        self.assertIn('scope="predictor"', ft_txt)

        # 3) _merge_split_lane_rankings protects a feasible winning workflow/skill candidate
        ft_lane = [
            {
                "name": "tpl_0",
                "eval_lane": "fast_track",
                "paired": 4,
                "total_tasks": 4,
                "beats_incumbent": True,
                "feasible": True,
                "robust_delta": 0.030,
                "mean_delta": 0.030,
                "min_delta": 0.01,
                "mean_score": 0.25,
                "win_rate": 1.0,
            },
            {
                "name": "tpl_1",
                "eval_lane": "fast_track",
                "paired": 4,
                "total_tasks": 4,
                "beats_incumbent": True,
                "feasible": True,
                "robust_delta": 0.025,
                "mean_delta": 0.025,
                "min_delta": 0.01,
                "mean_score": 0.245,
                "win_rate": 1.0,
            },
        ]
        agent_lane = [
            {
                "name": "wf_skill",
                "eval_lane": "agent",
                "paired": 4,
                "total_tasks": 4,
                "beats_incumbent": True,
                "feasible": True,
                "robust_delta": 0.018,
                "mean_delta": 0.018,
                "min_delta": 0.005,
                "mean_score": 0.24,
                "win_rate": 0.75,
            }
        ]
        merged = _merge_split_lane_rankings(
            ft_lane,
            agent_lane,
            incumbent_voi_offset=0.01,
            protected_workflow_slot=True,
        )
        merged_names = [m["name"] for m in merged[:2]]
        self.assertIn("wf_skill", merged_names)

        # 4) pareto_modularize lowest-rank tie-breaker adopts clean modularized predictor with non-regressing score
        self.assertEqual(ADOPTION_REASON_RANKS["pareto_modularize"], 1)
        policy = GatePolicy.from_suite_gates(SuiteGates(min_delta=0.01))
        self.assertTrue(
            evaluate_pareto_modularize(
                policy,
                mean_delta=0.0,
                ci_lo=-0.002,
                incumbent_predictor_lines=600,
                candidate_predictor_lines=400,
                verified_predictor_modules_added=1,
                hard_gates_passed=True,
                score_reason="below_practical_delta",
            )
        )
        self.assertFalse(
            evaluate_pareto_modularize(
                policy,
                mean_delta=-0.02,
                ci_lo=-0.03,
                incumbent_predictor_lines=600,
                candidate_predictor_lines=400,
                verified_predictor_modules_added=1,
                hard_gates_passed=True,
                score_reason="below_practical_delta",
            )
        )

        # Compare suite adopts via pareto_modularize when standard gate misses min_delta on tie score
        benches = [synthetic_bench(synthetic_task(id=f"syn:m{i}")) for i in range(4)]
        pairs = []
        for idx, b in enumerate(benches):
            st = b.stage("model_selection")
            ev_inc = _make_eval(st, 0.200, seed_num=10 + idx)
            ev_cand = _make_eval(st, 0.201, seed_num=20 + idx)
            pairs.append(TaskPair(b.task.id, (ev_cand,), (ev_inc,)))
        dec = compare_suite(
            pairs,
            SuiteGates(min_delta=0.01, confidence=0.90),
            seed={"test": "pareto_mod"},
            deterministic=True,
            incumbent_predictor_lines=600,
            candidate_predictor_lines=400,
            verified_predictor_modules_added=1,
        )
        self.assertTrue(dec.adopted)
        self.assertTrue(dec.pareto_modularize_adopted)
        self.assertEqual(dec.reason, "pareto_modularize")

    def test_p22_is_same_run_reuse_distinguishes_prior_run_from_same_run_reuse(self) -> None:
        self.assertEqual(EpisodeKind.REUSED_PRIOR_RUN.value, EPISODE_KIND_REUSED_PRIOR_RUN)
        # Same-run reuse -> True
        self.assertTrue(is_same_run_reuse({"reused": True}))
        self.assertTrue(is_same_run_reuse({"reused": True, "reused_from_run": None}))
        # Cross-run / prior-run reuse -> False!
        self.assertFalse(is_same_run_reuse({"reused": True, "reused_from_run": "evo:prev_run"}))
        self.assertFalse(is_same_run_reuse({"reused": True, "episode_kind": EPISODE_KIND_REUSED_PRIOR_RUN}))
        # Fresh episode -> False
        self.assertFalse(is_same_run_reuse({"reused": False}))

    def test_build_install_smoke_fail_blocks_same_session_weights_and_merges_persisted_abi(self) -> None:
        """Defect 2 regression: Build install_model_package smoke failure sets abi_conflict=True in-session
        AND _check_weights_package_abi_compatibility_shared merges persisted abi_conflict=True over
        in-memory abi_conflict=False."""

        b1 = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_root = root / "acq"
            reg_root.mkdir()
            fake_py = root / "model_python"
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            rt = _dummy_runtime(root)
            r_dir = root / "r"
            (r_dir / "work" / "candidates" / "a").mkdir(parents=True)
            mctx = SimpleNamespace(
                enabled=True,
                config=SimpleNamespace(
                    model_training_enabled=True,
                    model_pretrained_enabled=True,
                    model_acquire_enabled=True,
                    model_device="cpu",
                    model_train_seconds=60.0,
                    model_max_trains_per_gen=4,
                    enabled_models=(),
                ),
                is_model_allowed=lambda *_a, **_k: True,
                refund_train_budget=lambda *_a, **_k: None,
                run_id="evo:test_abi_smoke",
            )
            tools = EvolverTools(
                root=r_dir,
                incumbent=seed(),
                names=("a",),
                tag="g1",
                smoke=b1,
                runtime=rt,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=lambda _k, _p: None,
                generation=1,
                model_context=mctx,
            )

            orig_reg_cls = acquire_mod.AcquiredResourceRegistry
            dl_called = {"n": 0}

            def _fail_if_called(*_a, **_k):
                dl_called["n"] += 1
                return {"ok": True}

            with (
                patch.object(acquire_mod, "AcquiredResourceRegistry", lambda root=None: orig_reg_cls(reg_root)),
                patch("ecogym.episodes.models.catalog.resolve_model_python", return_value=fake_py),
                patch.object(
                    acquire_mod,
                    "install_model_package",
                    return_value={
                        "ok": True,
                        "packages": ["granite-tsfm>=0.2"],
                        "installed_versions": {"granite-tsfm": "0.2.0"},
                        "protected_torch": "2.10.0+cu128",
                    },
                ),
                patch(
                    "ecogym.evolution.evolver._smoke_check_installed_packages",
                    return_value={
                        "passed": False,
                        "status": "failed",
                        "failed": ["tsfm_public"],
                        "error": "No module named 'tsfm_public'",
                    },
                ),
                patch.object(acquire_mod, "_probe_dist_versions", return_value={"torch": "2.10.0+cu128"}),
                patch.object(acquire_mod, "download_model_weights", side_effect=_fail_if_called),
            ):
                pkg_res = tools.install_model_package(["granite-tsfm>=0.2"], reason="verify smoke abi")
                self.assertFalse(pkg_res["ok"])
                self.assertIn("import smoke check failed", str(pkg_res.get("error") or "").lower())
                self.assertTrue(tools._failed_package_installs["granite-tsfm"]["abi_conflict"])

                # Same-session download_model_weights MUST be blocked without calling download_model_weights!
                dl_res = tools.download_model_weights(
                    "ibm-granite/granite-timeseries-ttm-r2", reason="try weights after smoke fail"
                )
                self.assertFalse(dl_res["ok"])
                self.assertTrue(dl_res.get("abi_conflict"))
                self.assertEqual(dl_called["n"], 0)

                # Even if an in-memory record has abi_conflict=False, persisted abi_conflict=True MUST NOT be shadowed,
                # and the persisted ABI error text MUST replace the stale non-ABI in-memory error!
                merged_block = _check_weights_package_abi_compatibility_shared(
                    "ibm-granite/granite-timeseries-ttm-r2",
                    py_exe=fake_py,
                    acquire_mod=acquire_mod,
                    failed_map={
                        "granite-tsfm": {
                            "name": "granite-tsfm",
                            "spec": "granite-tsfm>=0.2",
                            "aliases": ["granite_tsfm"],
                            "error": "transient",
                            "protected_torch": "2.10.0+cu128",
                            "abi_conflict": False,
                        }
                    },
                )
                self.assertIsNotNone(merged_block)
                assert merged_block is not None
                self.assertFalse(merged_block["ok"])
                self.assertTrue(merged_block["abi_conflict"])
                self.assertIn("tsfm_public", str(merged_block.get("error") or ""))
                self.assertNotIn("transient", str(merged_block.get("error") or ""))

                # A later successful install clears the in-session failed entry
                with patch(
                    "ecogym.evolution.evolver._smoke_check_installed_packages",
                    return_value={"passed": True, "status": "passed", "failed": []},
                ):
                    ok_pkg = tools.install_model_package(["granite-tsfm>=0.3"], reason="fixed pkg")
                self.assertTrue(ok_pkg["ok"])
                self.assertNotIn("granite-tsfm", tools._failed_package_installs)

            # Cross-session test: REAL acquire_mod.install_model_package atomic smoke failure MUST persist
            # failed_packages so a fresh Build EvolverTools instance (empty in-memory map) blocks weights!
            self.assertTrue(
                acquire_mod._is_abi_or_solver_conflict_error(
                    "import smoke check failed: No module named 'tsfm_public'"
                )
            )
            reg_root_atomic = root / "acq_atomic"
            reg_root_atomic.mkdir()
            fake_ok_proc = SimpleNamespace(returncode=0, stdout="ok", stderr="")
            with (
                patch.object(
                    acquire_mod,
                    "_probe_dist_versions",
                    side_effect=[{"torch": "2.10.0+cu128"}, {"granite-tsfm": "0.2.0"}],
                ),
                patch.object(acquire_mod, "_run_subprocess_bounded", return_value=(fake_ok_proc, False, False)),
                patch.object(
                    acquire_mod,
                    "smoke_check_installed_packages",
                    return_value={
                        "status": "failed",
                        "passed": False,
                        "failed": ["granite-tsfm"],
                        "error": "No module named 'tsfm_public'",
                    },
                ),
            ):
                atomic_res = acquire_mod.install_model_package(
                    ["granite-tsfm>=0.2"],
                    model_python=Path(sys.executable),
                    root=reg_root_atomic,
                )
            self.assertFalse(atomic_res["ok"])
            persisted_atomic = orig_reg_cls(reg_root_atomic).list_failed_packages()
            self.assertIn("granite-tsfm", persisted_atomic)
            self.assertTrue(persisted_atomic["granite-tsfm"]["abi_conflict"])

            r_dir_fresh = root / "r_fresh"
            (r_dir_fresh / "work" / "candidates" / "a").mkdir(parents=True)
            tools_fresh = EvolverTools(
                root=r_dir_fresh,
                incumbent=seed(),
                names=("a",),
                tag="g2",
                smoke=b1,
                runtime=rt,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=lambda _k, _p: None,
                generation=2,
                model_context=mctx,
            )
            with (
                patch.object(acquire_mod, "AcquiredResourceRegistry", lambda root=None: orig_reg_cls(reg_root_atomic)),
                patch("ecogym.episodes.models.catalog.resolve_model_python", return_value=fake_py),
                patch(
                    "ecogym.evolution.evolver._smoke_check_installed_packages",
                    return_value={"passed": False, "status": "failed", "failed": ["granite-tsfm"]},
                ),
                patch.object(acquire_mod, "_probe_dist_versions", return_value={"torch": "2.10.0+cu128"}),
                patch.object(acquire_mod, "download_model_weights", side_effect=_fail_if_called),
            ):
                dl_cross = tools_fresh.download_model_weights(
                    "ibm-granite/granite-timeseries-ttm-r2", reason="cross-session check"
                )
            self.assertFalse(dl_cross["ok"])
            self.assertTrue(dl_cross.get("abi_conflict"))
            self.assertEqual(dl_called["n"], 0)

    def test_incumbent_template_probes_map_skips_no_probe_tasks_and_caches_skipped_inactive(self) -> None:
        """Defect 3 regression: _incumbent_template_probes_map filters lazy eval to probe-declaring tasks
        and caches skipped_inactive/not_declared so subsequent generations do not re-run _fast_track_templates."""

        t_no_probe = synthetic_task(id="syn:no_probe", probes=())
        t_inactive = synthetic_task(id="syn:inactive", probes=(SimpleNamespace(name="p_inact"),))
        t_active = synthetic_task(id="syn:active", probes=(SimpleNamespace(name="p_act"),))
        t_err = synthetic_task(id="syn:transient_err", probes=(SimpleNamespace(name="p_err"),))
        tasks = [t_no_probe, t_inactive, t_active]
        suite = SimpleNamespace(
            id="syn_lazy_probes",
            title="syn_lazy_probes",
            train=[t.id for t in tasks],
            holdout=[],
            digest="sd_lp",
            gates=SuiteGates(min_delta=0.005, task_cap=0.03, require_probes=True),
            tasks=lambda kind="train": list(tasks) if kind == "train" else [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(EvolveConfig(suite="syn_lazy_probes"), root / "ledger.sqlite3")
            evo.tasks = list(tasks)
            inc = seed()
            snap = Snapshot(0, {t.id: None for t in [*tasks, t_err]})

            ft_calls: list[list[str]] = []

            def _fake_ft(_rid, _gen, _jobs, _snap, _pid, *, tasks=None, **_kw):
                tids = [t.id for t in (tasks or ())]
                ft_calls.append(tids)
                out_eps = []
                for t in tasks or ():
                    if t.id == t_inactive.id:
                        psum = {"probe_status": "skipped_inactive", "passed": True, "pass_rate": None}
                    elif t.id == t_err.id:
                        psum = {"probe_status": "error", "passed": False, "pass_rate": None}
                    else:
                        psum = {"probe_status": "ok", "passed": True, "pass_rate": 1.0}
                    out_eps.append({
                        "episode": f"ft:{t.id}",
                        "task": t.id,
                        "harness": inc.digest,
                        "role": "incumbent",
                        "status": "finished",
                        "predictions": f"/tmp/ft_{t.id}.npz",
                        "predictions_digest": f"pd:{t.id}",
                        "score": 0.2,
                        "score_status": "ok",
                        "score_stage": "model_selection",
                        "score_limits_match": True,
                        "judge_protocol": JUDGE_PROTOCOL,
                        "exit_code": 0,
                        "scored_start": True,
                        "fast_track": True,
                        "probes": psum,
                    })
                return out_eps

            with (
                patch.object(evo, "_fast_track_templates", side_effect=_fake_ft),
                patch.object(evo, "_prefetch_round_v2_metadata", return_value={}),
            ):
                # Gen 1: runs _fast_track_templates ONLY on probe-declaring tasks [t_inactive, t_active]
                res_g1 = evo._incumbent_template_probes_map(
                    [],
                    inc,
                    run_id="evo:lp",
                    generation=1,
                    snapshot=snap,
                    plan_id="p1",
                    lazy_evaluate_missing=True,
                )
                self.assertEqual(ft_calls, [[t_inactive.id, t_active.id]])
                self.assertEqual(set(res_g1.keys()), {t_active.id})
                # Both active and skipped_inactive are cached under _scored_probe_cache
                cached_tids = {tid for tid, _dig in evo._scored_probe_cache}
                self.assertIn(t_inactive.id, cached_tids)
                self.assertIn(t_active.id, cached_tids)

                # Gen 2: same incumbent -> ZERO additional _fast_track_templates calls!
                res_g2 = evo._incumbent_template_probes_map(
                    [],
                    inc,
                    run_id="evo:lp",
                    generation=2,
                    snapshot=snap,
                    plan_id="p2",
                    lazy_evaluate_missing=True,
                )
                self.assertEqual(len(ft_calls), 1, f"must not re-evaluate skipped_inactive: {ft_calls}")
                self.assertEqual(set(res_g2.keys()), {t_active.id})

                # Transient error status is NOT cached and DOES retry on next call
                evo.tasks = [*tasks, t_err]
                evo._incumbent_template_probes_map(
                    [],
                    inc,
                    run_id="evo:lp",
                    generation=3,
                    snapshot=snap,
                    plan_id="p3",
                    lazy_evaluate_missing=True,
                )
                evo._incumbent_template_probes_map(
                    [],
                    inc,
                    run_id="evo:lp",
                    generation=4,
                    snapshot=snap,
                    plan_id="p4",
                    lazy_evaluate_missing=True,
                )
                self.assertEqual(ft_calls[1:], [[t_err.id], [t_err.id]])

            # Strict-probe mode (require_probes=True, min_probe_pass_rate=None) with REAL _prefetch_round_v2_metadata:
            # _fast_track_templates does NOT run incumbent probes when min_probe_pass_rate is None, so
            # _incumbent_template_probes_map MUST pass include_incumbent_probes=True to prefetch and cache once!
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo_strict = Evolution(EvolveConfig(suite="syn_lazy_probes"), root / "ledger_strict.sqlite3")
            evo_strict.tasks = [t_no_probe, t_inactive, t_active]
            strict_ft_calls: list[list[str]] = []
            strict_probe_runs: list[str] = []

            def _fake_ft_strict(_rid, _gen, _jobs, _snap, _pid, *, tasks=None, **_kw):
                strict_ft_calls.append([t.id for t in (tasks or ())])
                return [
                    {
                        "episode": f"ft_s:{t.id}:{len(strict_ft_calls)}",
                        "task": t.id,
                        "harness": inc.digest,
                        "role": "incumbent",
                        "status": "finished",
                        "predictions": f"/tmp/ft_s_{t.id}.npz",
                        "predictions_digest": f"pds:{t.id}",
                        "score": 0.2,
                        "score_status": "ok",
                        "score_stage": "model_selection",
                        "score_limits_match": True,
                        "judge_protocol": JUDGE_PROTOCOL,
                        "exit_code": 0,
                        "scored_start": True,
                        "fast_track": True,
                    }
                    for t in (tasks or ())
                ]

            def _fake_run_probe(task, *_a, **_kw):
                strict_probe_runs.append(task.id)
                if task.id == t_inactive.id:
                    return None, {"probe_status": "skipped_inactive", "probe_passed": None, "probe_pass_rate": None}
                return None, {"probe_status": "passed", "probe_passed": True, "probe_pass_rate": 1.0}

            with (
                patch.object(evo_strict, "_fast_track_templates", side_effect=_fake_ft_strict),
                patch.object(
                    evo_strict, "_evaluation", return_value=SimpleNamespace(raw_predicted=None, clipped=[])
                ),
                patch.object(evo_strict, "_run_entry_v2_probe_and_diag", side_effect=_fake_run_probe),
            ):
                s_g1 = evo_strict._incumbent_template_probes_map(
                    [],
                    inc,
                    run_id="evo:lp_s",
                    generation=1,
                    snapshot=snap,
                    plan_id="ps1",
                    lazy_evaluate_missing=True,
                )
                s_g2 = evo_strict._incumbent_template_probes_map(
                    [],
                    inc,
                    run_id="evo:lp_s",
                    generation=2,
                    snapshot=snap,
                    plan_id="ps2",
                    lazy_evaluate_missing=True,
                )
            self.assertEqual(strict_ft_calls, [[t_inactive.id, t_active.id]])
            self.assertEqual(sorted(strict_probe_runs), sorted([t_inactive.id, t_active.id]))
            self.assertEqual(set(s_g1.keys()), {t_active.id})
            self.assertEqual(set(s_g2.keys()), {t_active.id})

    def test_check_candidate_emits_single_consolidated_bloat_warning_and_contrast_uses_same_run_reuse(self) -> None:
        """Defect 4 regressions:
        (a) check_candidate emits 1 consolidated predictor bloat warning (no duplicate mono_warn),
            while still warning on oversized helper modules even when instructions.md is bloated.
        (b) _select_follow_up_widest uses is_same_run_reuse so prior-run Gen-0 imports are eligible
            while within-run reused duplicates are excluded."""

        b1 = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt = _dummy_runtime(root)
            inc = seed()
            r_dir = root / "r_bloat"
            cand_a = r_dir / "work" / "candidates" / "a"
            cand_b = r_dir / "work" / "candidates" / "b"
            cand_c = r_dir / "work" / "candidates" / "c"
            cand_a.mkdir(parents=True)
            cand_b.mkdir(parents=True)
            cand_c.mkdir(parents=True)
            tools = EvolverTools(
                root=r_dir,
                incumbent=inc,
                names=("a", "b", "c"),
                tag="g1",
                smoke=b1,
                runtime=rt,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=lambda _k, _p: None,
                generation=1,
            )
            tools.reset_candidate("a", "incumbent")
            tools.reset_candidate("b", "incumbent")
            tools.reset_candidate("c", "incumbent")

            # Candidate a: edited 1,297L template/predictor.py -> exactly 1 predictor bloat warning (no duplicate!)
            filler = "\n".join(f"_PAD_{i} = {i}" for i in range(TEMPLATE_BLOAT_WARN_LINES + 90))
            (cand_a / "template" / "predictor.py").write_text(
                f"{filler}\nclass Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): pass\n"
                "    def forecast(self, history, future=None):\n"
                "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            # Candidate b: bloated instructions.md + short predictor.py + 1,250L custom helper -> MUST emit BOTH!
            (cand_b / "instructions.md").write_text("x" * (PROMPT_BLOAT_CHARS + 500) + "\n", encoding="utf-8")
            (cand_b / "template" / "ecotk").mkdir(parents=True, exist_ok=True)
            (cand_b / "template" / "ecotk" / "custom_big.py").write_text(
                "\n".join(f"C_{i} = {i}" for i in range(TEMPLATE_BLOAT_WARN_LINES + 50)) + "\n",
                encoding="utf-8",
            )
            # Candidate c: bloated instructions.md + 600L predictor.py -> prompt bloat MUST NOT suppress
            # template_warnings's 可编辑性提醒!
            (cand_c / "instructions.md").write_text("x" * (PROMPT_BLOAT_CHARS + 500) + "\n", encoding="utf-8")
            mid_filler = "\n".join(f"_MID_{i} = {i}" for i in range(600))
            (cand_c / "template" / "predictor.py").write_text(
                f"{mid_filler}\nclass Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): pass\n"
                "    def forecast(self, history, future=None):\n"
                "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )

            ok_rep = {
                b1.task.id: {
                    "status": "ok",
                    "score": 0.20,
                    "coverage": 1.0,
                    "fit_seconds": 0.05,
                    "seconds": 0.10,
                    "errors": [],
                    "cells": [],
                    "origins": 12,
                }
            }
            with (
                patch.object(tools, "_judge_template", return_value=ok_rep),
                patch.object(tools, "incumbent_smoke", return_value=ok_rep),
                patch(
                    "ecogym.evolution.evolver.run_schema_renaming_invariance_probe",
                    return_value={"checked": True, "passed": True, "max_abs_diff": 0.0},
                ),
            ):
                chk_a = tools.check_candidate("a")
                chk_b = tools.check_candidate("b")
                chk_c = tools.check_candidate("c")

            warns_a = list(chk_a.get("warnings") or ())
            pred_bloat_warns_a = [w for w in warns_a if "template/predictor.py" in w]
            self.assertEqual(len(pred_bloat_warns_a), 1, warns_a)
            self.assertTrue(any("模板主文件可能过度膨胀" in w for w in warns_a), warns_a)
            self.assertFalse(any("模板单文件篇幅提醒" in w for w in warns_a), warns_a)

            warns_b = list(chk_b.get("warnings") or ())
            self.assertTrue(any("上下文可能过度膨胀" in w for w in warns_b), warns_b)
            self.assertTrue(any("template/ecotk/custom_big.py" in w for w in warns_b), warns_b)

            warns_c = list(chk_c.get("warnings") or ())
            self.assertTrue(any("上下文可能过度膨胀" in w for w in warns_c), warns_c)
            self.assertTrue(any("可编辑性提醒" in w for w in warns_c), warns_c)

        # _select_follow_up_widest: prior-run Gen-0 imports (reused=True, reused_from_run="evo:prev") ARE eligible,
        # while same-run reused duplicates (reused=True, reused_from_run=None) are skipped!
        view_prior = {
            "seed": {"digest": "d_seed"},
            "incumbent": "d_inc",
            "rounds": [
                {
                    "generation": 0,
                    "episodes": [
                        {
                            "episode": "ep:prior_hi",
                            "harness": "d_inc",
                            "task": "t0",
                            "score": 0.35,
                            "status": "finished",
                            "reused": True,
                            "reused_from_run": "evo:prev_run",
                            "episode_kind": EPISODE_KIND_REUSED_PRIOR_RUN,
                        },
                        {
                            "episode": "ep:prior_lo",
                            "harness": "d_inc",
                            "task": "t0",
                            "score": 0.10,
                            "status": "finished",
                            "reused": True,
                            "reused_from_run": "evo:prev_run",
                            "episode_kind": EPISODE_KIND_REUSED_PRIOR_RUN,
                        },
                    ],
                },
                {
                    "generation": 1,
                    "episodes": [
                        {
                            "episode": "ep:same_hi",
                            "harness": "d_inc",
                            "task": "t1",
                            "score": 0.90,
                            "status": "finished",
                            "reused": True,
                        },
                        {
                            "episode": "ep:same_lo",
                            "harness": "d_inc",
                            "task": "t1",
                            "score": 0.01,
                            "status": "finished",
                            "reused": True,
                        },
                    ],
                },
            ],
        }
        picked = _select_follow_up_widest(None, view=view_prior, incumbent_digest="d_inc")
        self.assertEqual(
            picked,
            ["episodes/ep-prior_hi/transcript.md", "episodes/ep-prior_lo/transcript.md"],
        )


if __name__ == "__main__":
    unittest.main()
