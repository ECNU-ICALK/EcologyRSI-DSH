"""V46 WS-4 regression & statistical-invariant tests for RC-10, RC-11a, and RC-12.

Covers:
1. RC-10 [P1]: Module-aware ``_candidate_fp_keys`` & ``_candidate_record`` in ``loop.py`` so
   distinct ``pareto_modularize`` refactors (replaying ``lake1_a_pjlab #782``) or a modularized
   refactor vs an unmodularized template are never falsely deduplicated, while identical
   non-modularizing candidates and identical inherited-module candidates still deduplicate cleanly
   and round-trip across relay checkpoints.
2. RC-11a [P2]: Numeric ``budget_seconds`` (plus applied GPU/stall extension telemetry) always
   emitted across every ``evolver_finished`` logging path in ``loop.py``, and Mode B Stage-1
   front-loading & budget conservation parity in ``relay.py`` / ``loop.py`` preserving
   ``MIN_STAGE_MINUTES``.
3. RC-12 [P2]: Strictly scale-invariant (INV-3), tightly bounded noise-tolerant complete
   ``100%/100%`` ``evaluate_pareto_probe_repair`` allowance in ``suite.py`` (replaying
   ``lake1_a_pjlab #708/#735`` G4a/G5b) with full INV-8 200-trial Monte Carlo null &
   score-inferior (``delta_true = -0.005``) FWER verification ``<= 0.05``.
"""

from __future__ import annotations

import math
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.agent import SESSION_TELEMETRY_KEYS, AgentCrashed, Cancelled, Session
from ecogym.evaluation.gates import select_winning_adoption
from ecogym.evaluation.suite import (
    PARETO_PROBE_REPAIR_NONINF_EPS,
    TaskPair,
    adjusted_confidence,
    compare_suite,
    evaluate_pareto_probe_repair,
)
from ecogym.evolution.evolver import EvolverSettings
from ecogym.evolution.loop import (
    EVOLVER_STALL_COMPENSATION_MAX_SECONDS,
    Evolution,
    EvolveConfig,
    Snapshot,
    _candidate_fp_keys,
    _safe_modules_digest,
)
from ecogym.evolution.relay import (
    MIN_STAGE_MINUTES,
    build_relay_stage_checkpoint,
    effective_stage_minutes,
    restore_relay_checkpoint_state,
)
from ecogym.harness import Harness, normalize, store
from ecogym.kernel.ledger import Ledger
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_task
from tests.ecogym.test_v42_playbook_search import _make_stage_eval


def _write_module(root: Path, mod_id: str, *, scope: str = "predictor", body: str = "return x") -> None:
    mod_dir = root / "modules" / mod_id
    mod_dir.mkdir(parents=True, exist_ok=True)
    (mod_dir / "module.toml").write_text(
        'schema = "ecogym.module/1"\n'
        f'id = "{mod_id}"\n'
        'kind = "transform"\n'
        f'scope = "{scope}"\n'
        'entrypoint = "impl:run"\n'
        "timeout_ms = 2000\n"
        "[contract]\n"
        'inputs = ["x"]\n'
        'outputs = ["y"]\n'
        'invariants = ["deterministic"]\n'
        "[attribution]\n"
        'root_cause_class = "structural_representation"\n'
        'mechanism = "reusable_transform"\n'
        'generalization_scope = "generic_series"\n'
        'why_not_patch = "shared across predictors"\n',
        encoding="utf-8",
    )
    (mod_dir / "impl.py").write_text(
        f"def run(x):\n    {body}\n",
        encoding="utf-8",
    )
    (mod_dir / "contract_test.py").write_text(
        "def test_contract():\n    assert True\n",
        encoding="utf-8",
    )


def _make_harness_on_disk(
    tmp_dir: Path,
    name: str,
    *,
    predictor_code: str = "def fit_predict(x):\n    return x\n",
    lessons_text: str = "# Lessons\n- baseline\n",
    modules: dict[str, tuple[str, str]] | None = None,
) -> Harness:
    hdir = tmp_dir / name
    (hdir / "template").mkdir(parents=True, exist_ok=True)
    (hdir / "memory").mkdir(parents=True, exist_ok=True)
    (hdir / "harness.toml").write_text(
        f'name = "{name}"\n'
        'summary = "test"\n'
        "[agent]\n"
        'model = "test/m"\n',
        encoding="utf-8",
    )
    (hdir / "instructions.md").write_text("# Instructions\nFollow evidence.\n", encoding="utf-8")
    (hdir / "memory" / "lessons.md").write_text(lessons_text, encoding="utf-8")
    (hdir / "template" / "predictor.py").write_text(predictor_code, encoding="utf-8")
    for mod_id, (scope, body) in (modules or {}).items():
        _write_module(hdir, mod_id, scope=scope, body=body)
    normalize(hdir, name=name, parent=None, author="test")
    return store(Harness.load(hdir))


def _make_session(*, status: str = "finished", seconds: float = 10.0, exit_code: int = 0) -> Session:
    return Session(
        status=status,
        seconds=seconds,
        exit_code=exit_code,
        killed=False,
        tokens=100,
        metered_tokens=80,
        llm_calls=1,
        answered_calls=1 if status == "finished" else 0,
        failed_calls=0 if status == "finished" else 1,
        refused_calls=0,
        final_text="",
        trajectory={},
        activity={},
    )


def _make_evo(
    tmp_dir: Path, *, evolver_minutes: float = 60.0, model_tools_enabled: bool = False
) -> tuple[Evolution, Path]:
    task = synthetic_task(id="t0", dataset="d0")
    suite = SimpleNamespace(
        id="s_v46_ws4",
        title="s_v46_ws4",
        train=["t0"],
        holdout=[],
        digest="sd_v46_ws4",
        gates=SuiteGates(min_delta=0.005),
        tasks=lambda kind="train": [task] if kind == "train" else [],
    )
    lp = tmp_dir / "ledger.sqlite3"
    cfg = EvolveConfig(
        suite="s_v46_ws4",
        generations=3,
        candidates=2,
        repeats=1,
        concurrency=1,
        evolver_minutes=evolver_minutes,
        model_tools_enabled=model_tools_enabled,
    )
    with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
        evo = Evolution(cfg, lp)
    return evo, lp


# ---------------------------------------------------------------------------
# 1. RC-10 [P1]: Module-Aware _candidate_fp_keys
# ---------------------------------------------------------------------------


class TestV46RC10ModuleAwareFingerprintDedup(unittest.TestCase):
    def test_lake1_g7_dual_branch_pareto_modularize_refactors_never_falsely_dedup(self) -> None:
        """Replay lake1_a_pjlab #782: Branch 1 (1 mod) and Branch 2 (2 mods) share bit-exact tpl_sig."""

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            evo, _ = _make_evo(tmp_path)
            inc = _make_harness_on_disk(
                tmp_path,
                "g6b_inc",
                predictor_code="# monolith\n" + "\n".join(f"x_{i} = {i}" for i in range(40)) + "\n",
            )
            br1 = _make_harness_on_disk(
                tmp_path,
                "g7_br1_1mod",
                predictor_code="from harness_modules.causal_feature_core import run\nval = run(1)\n",
                modules={"causal_feature_core": ("predictor", "return x + 0")},
            )
            br2 = _make_harness_on_disk(
                tmp_path,
                "g7_br2_2mod",
                predictor_code=(
                    "from harness_modules.causal_feature_engine import run as r1\n"
                    "from harness_modules.structured_oof_stack import run as r2\n"
                    "val = r2(r1(1))\n"
                ),
                modules={
                    "causal_feature_engine": ("predictor", "return x"),
                    "structured_oof_stack": ("predictor", "return x"),
                },
            )
            self.assertIsNone(_safe_modules_digest(inc))
            mod_dig_1 = _safe_modules_digest(br1)
            mod_dig_2 = _safe_modules_digest(br2)
            self.assertIsNotNone(mod_dig_1)
            self.assertIsNotNone(mod_dig_2)
            self.assertNotEqual(mod_dig_1, mod_dig_2)

            shared_sig = ["bit_exact_g6b_sig"]
            seen: set[str] = set()
            seen_fps: set[tuple] = set()

            cand1 = {
                "name": "a",
                "status": "proposed",
                "ok": True,
                "digest": br1.digest,
                "harness": br1,
                "agent": asdict(br1.agent),
                "template_sig": list(shared_sig),
                "modules_changed": True,
                "changes": [
                    {"path": "template/predictor.py", "patch": "@@"},
                    {"path": "modules/causal_feature_core/module.toml", "patch": "@@"},
                    {"path": "modules/causal_feature_core/impl.py", "patch": "@@"},
                ],
                "problems": [],
                "warnings": [],
            }
            cand2 = {
                "name": "b",
                "status": "proposed",
                "ok": True,
                "digest": br2.digest,
                "harness": br2,
                "agent": asdict(br2.agent),
                "template_sig": list(shared_sig),
                "modules_changed": True,
                "changes": [
                    {"path": "template/predictor.py", "patch": "@@"},
                    {"path": "modules/causal_feature_engine/module.toml", "patch": "@@"},
                    {"path": "modules/causal_feature_engine/impl.py", "patch": "@@"},
                    {"path": "modules/structured_oof_stack/module.toml", "patch": "@@"},
                    {"path": "modules/structured_oof_stack/impl.py", "patch": "@@"},
                ],
                "problems": [],
                "warnings": [],
            }

            body1, tpl_only1 = evo._candidate_record(
                7, inc, cand1, seen, seen_fps=seen_fps, fast_track_mode=True
            )
            body2, tpl_only2 = evo._candidate_record(
                7, inc, cand2, seen, seen_fps=seen_fps, fast_track_mode=True
            )

            self.assertTrue(tpl_only1)
            self.assertTrue(tpl_only2)
            self.assertEqual(cand1["status"], "proposed")
            self.assertEqual(cand2["status"], "proposed")
            self.assertEqual(body1["modules_digest"], mod_dig_1)
            self.assertEqual(body2["modules_digest"], mod_dig_2)
            self.assertTrue(body1["modules_changed"])
            self.assertTrue(body2["modules_changed"])
            self.assertIn(("tpl_mod", mod_dig_1, tuple(shared_sig)), seen_fps)
            self.assertIn(("tpl_mod", mod_dig_2, tuple(shared_sig)), seen_fps)
            self.assertNotIn(("tpl_only", tuple(shared_sig)), seen_fps)

            # Tied pareto_modularize decisions select Branch 2 (2 active modules > 1 active module)
            _, winner = select_winning_adoption([
                (
                    {
                        "adopted": True,
                        "reason": "pareto_modularize",
                        "delta": 0.0,
                        "verified_predictor_modules_added": 1,
                    },
                    {"name": "br1_1mod"},
                ),
                (
                    {
                        "adopted": True,
                        "reason": "pareto_modularize",
                        "delta": 0.0,
                        "verified_predictor_modules_added": 2,
                    },
                    {"name": "br2_2mod"},
                ),
            ])
            self.assertEqual(winner["name"], "br2_2mod")

    def test_modularized_vs_unmodularized_disjoint_while_identical_non_mod_and_same_mod_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            unmod_1 = _make_harness_on_disk(tmp_path, "u1", predictor_code="a = 1\n")
            unmod_2 = _make_harness_on_disk(
                tmp_path, "u2", predictor_code="a = 1 + 0\n", lessons_text="# Lessons\n- extra note\n"
            )
            mod_a = _make_harness_on_disk(
                tmp_path, "ma", predictor_code="a = 1\n", modules={"feat_core": ("predictor", "return x")}
            )
            mod_a_same_doc = _make_harness_on_disk(
                tmp_path,
                "ma_doc",
                predictor_code="a = 1 + 0\n",
                lessons_text="# Lessons\n- trivial doc tweak\n",
                modules={"feat_core": ("predictor", "return x")},
            )

            sig = ["sig_shared"]
            k_u1 = _candidate_fp_keys(
                {"template_sig": sig, "template_only": True}, harness=unmod_1, fast_track_mode=True
            )
            k_u2 = _candidate_fp_keys(
                {"template_sig": sig, "trivial_doc_edit": True}, harness=unmod_2, fast_track_mode=True
            )
            k_ma = _candidate_fp_keys(
                {"template_sig": sig, "template_only": True}, harness=mod_a, fast_track_mode=True
            )
            k_ma_doc = _candidate_fp_keys(
                {"template_sig": sig, "trivial_doc_edit": True}, harness=mod_a_same_doc, fast_track_mode=True
            )

            # Non-modularizing identical predictions STILL dedup across trivial doc edits
            self.assertIn(("tpl_only", ("sig_shared",)), k_u1)
            self.assertTrue(k_u1 & k_u2)
            # Modularized candidate NEVER collides with unmodularized candidate
            self.assertFalse(k_u1 & k_ma)
            self.assertFalse(k_u2 & k_ma)
            # Two candidates sharing the EXACT SAME modules/ tree + identical tpl_sig STILL dedup (even with doc edit)
            self.assertTrue(k_ma & k_ma_doc)

            # Dict-only legacy record with modules_changed=True (no harness/modules_digest) never emits bare tpl_only
            k_legacy_1 = _candidate_fp_keys(
                {
                    "template_sig": sig,
                    "template_only": True,
                    "modules_changed": True,
                    "non_template_shell_digest": "shell_mod_1",
                },
                fast_track_mode=True,
            )
            k_legacy_2 = _candidate_fp_keys(
                {
                    "template_sig": sig,
                    "template_only": True,
                    "modules_changed": True,
                    "non_template_shell_digest": "shell_mod_2",
                },
                fast_track_mode=True,
            )
            self.assertNotIn(("tpl_only", ("sig_shared",)), k_legacy_1)
            self.assertFalse(k_legacy_1 & k_u1)
            self.assertFalse(k_legacy_1 & k_legacy_2)

    def test_module_fp_keys_roundtrip_via_relay_checkpoint_and_dict_only_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mod_h = _make_harness_on_disk(
                tmp_path, "m_ckpt", modules={"alpha_core": ("predictor", "return x * 1")}
            )
            mod_dig = _safe_modules_digest(mod_h)
            assert mod_dig is not None
            persisted_body = {
                "name": "r1a",
                "digest": mod_h.digest,
                "template_sig": ["sig_ckpt"],
                "template_only": True,
                "modules_digest": mod_dig,
                "modules_changed": True,
            }
            keys_with_harness = _candidate_fp_keys(
                {"template_sig": ["sig_ckpt"], "template_only": True},
                harness=mod_h,
                fast_track_mode=True,
            )
            keys_from_ledger_dict = _candidate_fp_keys(
                persisted_body,
                harness=None,
                template_only=True,
                fast_track_mode=True,
            )
            self.assertIn(("tpl_mod", mod_dig, ("sig_ckpt",)), keys_with_harness)
            self.assertIn(("tpl_mod", mod_dig, ("sig_ckpt",)), keys_from_ledger_dict)

            ckpt = build_relay_stage_checkpoint(
                run_id="evo:ckpt_mod",
                generation=7,
                stage=1,
                total_stages=2,
                plan_id="p1",
                incumbent_digest="inc_dig",
                measurement="m1",
                tasks=["t0"],
                candidates=[persisted_body],
                stage_seen_fps=keys_with_harness,
            )
            restored = restore_relay_checkpoint_state(
                {1: ckpt},
                total_stages=2,
                default_starting_digest="inc_dig",
            )
            self.assertIn(("tpl_mod", mod_dig, ("sig_ckpt",)), restored["stage_seen_fps"])

            # Whitespace-only modules_digest falls back cleanly to _safe_modules_digest(harness)
            keys_ws = _candidate_fp_keys(
                {"template_sig": ["sig_ckpt"], "template_only": True, "modules_digest": "   "},
                harness=mod_h,
                fast_track_mode=True,
            )
            self.assertIn(("tpl_mod", mod_dig, ("sig_ckpt",)), keys_ws)


# ---------------------------------------------------------------------------
# 2. RC-11a [P2]: evolver_finished budget_seconds + extension telemetry & Relay Stage-1 parity
# ---------------------------------------------------------------------------


class TestV46RC11aEvolverBudgetTelemetryAndRelayStage1Parity(unittest.TestCase):
    def test_evolver_finished_always_emits_numeric_budget_seconds_and_extension_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            evo, lp = _make_evo(tmp_path, evolver_minutes=75.0, model_tools_enabled=True)
            evo.benches = {"t0": synthetic_bench()}
            inc = _make_harness_on_disk(tmp_path, "seed_inc")
            run_id = "evo:v46:budget"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": evo.config.to_dict(),
                    "suite": {"id": "s_v46_ws4", "train": ["t0"], "digest": "sd_v46_ws4"},
                    "seed": {"digest": inc.digest, "behavior": "b_seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 1, "incumbent": inc.digest})

            retry_outcome = {
                "session": {
                    "status": "timeout",
                    "termination_reason": "wall_timeout",
                    "seconds": 2250.0,
                    "stalled_seconds": 0.0,
                    "upstream_error": "",
                    "final_text": "timed out on first try",
                    "activity": {"gpu_tool_seconds": 612.4, "gpu_tool_extended_seconds": 612.4},
                },
                "candidates": [],
                "model_tool_seconds": 612.4,
                "gpu_tool_seconds": 612.4,
                "gpu_tool_extended_seconds": 612.4,
                "screen_seconds": 48.2,
                "device_used": "cuda",
            }
            ok_outcome = {
                "session": {
                    "status": "finished",
                    "termination_reason": "finished",
                    "seconds": 980.0,
                    "stalled_seconds": 0.0,
                    "upstream_error": "",
                    "final_text": "done",
                    "activity": {"gpu_tool_seconds": 420.5, "gpu_tool_extended_seconds": 420.5},
                },
                "candidates": [{"name": "a", "status": "proposed", "harness": inc}],
                "model_tool_seconds": 420.5,
                "gpu_tool_seconds": 420.5,
                "gpu_tool_extended_seconds": 420.5,
                "screen_seconds": 31.7,
                "device_used": "cuda",
            }
            queue = [retry_outcome, ok_outcome]

            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=lambda **kw: queue.pop(0)),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
            ):
                out = evo._run_evolver_session(
                    run_id,
                    1,
                    inc,
                    evo.view(run_id),
                    Snapshot(0, {"t0": "g0"}),
                    settings=EvolverSettings(
                        minutes=45.0,
                        tokens=20_000,
                        model="test/m",
                        candidates=2,
                        reasoning_effort="high",
                    ),
                    relay_stage=1,
                )
                evo._log_evolver_finished(run_id, 1, out, relay_stage=1, model="test/m")

            # Also verify Cancelled, AgentCrashed, and generic Exception paths all emit numeric budget_seconds
            cancel_err = Cancelled("stop")
            cancel_err.session = _make_session(status="interrupted", seconds=12.0)
            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=cancel_err),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
                self.assertRaises(Cancelled),
            ):
                evo._run_evolver_session(
                    run_id, 1, inc, evo.view(run_id), Snapshot(0, {"t0": "g0"}),
                    settings=EvolverSettings(minutes=30.0, tokens=10_000, model="test/m", candidates=1),
                )

            crash_calls = [0]

            def _crash_then_ok(**_kw):
                crash_calls[0] += 1
                if crash_calls[0] == 1:
                    raise AgentCrashed("boom", session=_make_session(status="crashed", seconds=3.0, exit_code=1))
                return {
                    "session": {"status": "finished", "seconds": 20.0, "final_text": "ok", "activity": {}},
                    "candidates": [{"name": "a", "status": "proposed", "harness": inc}],
                }

            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=_crash_then_ok),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
            ):
                evo._run_evolver_session(
                    run_id, 1, inc, evo.view(run_id), Snapshot(0, {"t0": "g0"}),
                    settings=EvolverSettings(minutes=25.0, tokens=10_000, model="test/m", candidates=1),
                )

            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=RuntimeError("unexpected")),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
                self.assertRaises(RuntimeError),
            ):
                evo._run_evolver_session(
                    run_id, 1, inc, evo.view(run_id), Snapshot(0, {"t0": "g0"}),
                    settings=EvolverSettings(minutes=20.0, tokens=10_000, model="test/m", candidates=1),
                )

            # Direct _log_evolver_finished call with pre-existing budget_seconds=None falls back to config * 60
            evo._log_evolver_finished(
                run_id,
                2,
                {
                    "budget_seconds": None,
                    "session": {
                        "status": "finished",
                        "seconds": 50.0,
                        "budget_seconds": None,
                        "final_text": "ok",
                        "activity": {"model_tool_seconds": 12.5},
                    },
                    "candidates": [],
                },
                model="test/m",
            )

            with Ledger(lp) as ledger:
                ev_events = [e.body for e in ledger.events(run_id) if e.kind == "evolver_finished"]

            # Expect 6 events: retry, normal, interrupted, crash-rerun, unexpected-error, direct-fallback
            self.assertEqual(len(ev_events), 6)
            expected_budgets = [2700.0, 2700.0, 1800.0, 1500.0, 1200.0, 4500.0]
            for ev, exp_b in zip(ev_events, expected_budgets, strict=True):
                self.assertIsInstance(ev.get("budget_seconds"), (int, float))
                self.assertEqual(ev["budget_seconds"], exp_b)

            # Verify full SESSION_TELEMETRY_KEYS + GPU/stall extension telemetry on retry & normal events
            for ev in (ev_events[0], ev_events[1]):
                for key in SESSION_TELEMETRY_KEYS:
                    self.assertIn(key, ev)
                self.assertLessEqual(ev["stall_compensation_cap_seconds"], EVOLVER_STALL_COMPENSATION_MAX_SECONDS)
            self.assertEqual(ev_events[0]["gpu_tool_seconds"], 612.4)
            self.assertEqual(ev_events[0]["gpu_tool_extended_seconds"], 612.4)
            self.assertEqual(ev_events[0]["screen_seconds"], 48.2)
            self.assertEqual(ev_events[1]["gpu_tool_seconds"], 420.5)
            self.assertEqual(ev_events[1]["gpu_tool_extended_seconds"], 420.5)
            self.assertEqual(ev_events[1]["screen_seconds"], 31.7)
            self.assertEqual(ev_events[1]["device_used"], "cuda")
            self.assertEqual(ev_events[-1]["model_tool_seconds"], 12.5)

    def test_relay_effective_stage_minutes_mode_b_front_load_and_min_stage_invariants(self) -> None:
        # Mode B (model_tools_enabled=True): 75m 2-stage relay front-loads S1 to 45.0m (vs old 37.5m)
        s1_75 = effective_stage_minutes(75.0, 2, 1, front_load=False, model_tools_enabled=True)
        s2_75 = effective_stage_minutes(75.0, 2, 2, front_load=False, model_tools_enabled=True)
        self.assertEqual(s1_75, 45.0)
        self.assertEqual(s2_75, 30.0)
        self.assertAlmostEqual(s1_75 + s2_75, 75.0, places=1)
        self.assertGreaterEqual(s2_75, MIN_STAGE_MINUTES)

        # Mode B at 60m 2-stage: 36.0 + 24.0 = 60.0 (both >= MIN_STAGE_MINUTES=20.0)
        s1_60 = effective_stage_minutes(60.0, 2, 1, model_tools_enabled=True)
        s2_60 = effective_stage_minutes(60.0, 2, 2, model_tools_enabled=True)
        self.assertEqual(s1_60, 36.0)
        self.assertEqual(s2_60, 24.0)
        self.assertAlmostEqual(s1_60 + s2_60, 60.0, places=1)
        self.assertGreaterEqual(s2_60, MIN_STAGE_MINUTES)

        # Tight budget 40m / 2 stages preserves exact MIN_STAGE_MINUTES floor
        self.assertEqual(effective_stage_minutes(40.0, 2, 1, model_tools_enabled=True), MIN_STAGE_MINUTES)
        self.assertEqual(effective_stage_minutes(40.0, 2, 2, model_tools_enabled=True), MIN_STAGE_MINUTES)
        self.assertEqual(effective_stage_minutes(30.0, 2, 1, model_tools_enabled=True), 15.0)
        self.assertEqual(effective_stage_minutes(30.0, 2, 2, model_tools_enabled=True), 15.0)

        # Mode B 3-stage at 120m: 54.0 + 33.0 + 33.0 = 120.0
        t1 = effective_stage_minutes(120.0, 3, 1, model_tools_enabled=True)
        t2 = effective_stage_minutes(120.0, 3, 2, model_tools_enabled=True)
        t3 = effective_stage_minutes(120.0, 3, 3, model_tools_enabled=True)
        self.assertEqual(t1, 54.0)
        self.assertEqual(t2, 33.0)
        self.assertEqual(t3, 33.0)
        self.assertAlmostEqual(t1 + t2 + t3, 120.0, places=1)

        # Mode A defaults remain 100% backward compatible
        self.assertEqual(effective_stage_minutes(75.0, 2, 1, front_load=False), 37.5)
        self.assertEqual(effective_stage_minutes(75.0, 2, 2, front_load=False), 37.5)
        self.assertEqual(effective_stage_minutes(85.0, 2, 1, front_load=True), 47.6)
        self.assertEqual(effective_stage_minutes(85.0, 2, 2, front_load=True), 37.4)
        self.assertEqual(effective_stage_minutes(0.0, 2, 1, model_tools_enabled=True), 0.0)
        self.assertEqual(effective_stage_minutes(float("nan"), 2, 1, model_tools_enabled=True), 0.0)

    def test_loop_relay_propose_wires_mode_b_stage1_front_load_on_gen2_internal(self) -> None:
        """Verify Evolution._relay_propose passes model_tools_enabled=True even on Gen>=2 internal research."""

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            evo, lp = _make_evo(tmp_path, evolver_minutes=75.0, model_tools_enabled=True)
            evo.config = EvolveConfig(
                suite="s_v46_ws4",
                generations=3,
                candidates=2,
                repeats=1,
                concurrency=1,
                evolver_minutes=75.0,
                relay_stages=2,
                method_research="internal",
                model_tools_enabled=True,
            )
            inc = _make_harness_on_disk(tmp_path, "seed_mb")
            run_id = "evo:v46:relay_mb"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": evo.config.to_dict(),
                    "suite": {"id": "s_v46_ws4", "train": ["t0"], "digest": "sd_v46_ws4"},
                    "seed": {"digest": inc.digest, "behavior": "b_seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 2, "incumbent": inc.digest})

            seen_stage_minutes: list[tuple[int, float]] = []

            def _fake_plan_stage(
                _run_id, _gen, stage, _total, _inc, _start, _slbl, _state, _snap, _meas, _comp, _arch, _seen, **kw
            ):
                seen_stage_minutes.append((stage, float(kw["stage_minutes"])))
                return f"plan-{stage}", [], []

            state = SimpleNamespace(tried=set(), frontier=[])
            with (
                patch.object(evo, "_incumbent_baseline", return_value={"t0": 0.2}),
                patch.object(evo, "_incumbent_prior_entries", return_value={}),
                patch.object(evo, "_task_difficulty", return_value={}),
                patch.object(evo, "_gen0_balance_scores", return_value={}),
                patch.object(evo, "_measured_incumbent_template_score", return_value=0.25),
                patch.object(evo, "_plan_relay_stage", side_effect=_fake_plan_stage),
                patch.object(evo, "_promote_relay_finalists", return_value=[]),
            ):
                evo._relay_propose(run_id, 2, inc, evo.view(run_id), state, Snapshot(0, {"t0": "g0"}), "m1")

            self.assertEqual(seen_stage_minutes, [(1, 45.0), (2, 30.0)])


# ---------------------------------------------------------------------------
# 3. RC-12 [P2]: Scale-Invariant Bounded Complete-Repair Tolerance + INV-8 MC Proof
# ---------------------------------------------------------------------------


class TestV46RC12ParetoProbeRepairNoiseToleranceAndINV8(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = synthetic_bench()
        self.stage = self.bench.stage("model_selection")

    def _make_pairs(
        self,
        deltas: list[float],
        *,
        inc_pr: float = 0.9167,
        cand_pr: float = 1.0,
        inc_ac: float = 0.9167,
        cand_ac: float = 1.0,
        diag_viol: float = 0.0,
        reps: int = 1,
        block_sd: float = 0.002,
        base_score: float = 0.15,
        seed: int = 100,
    ) -> list[TaskPair]:
        pairs: list[TaskPair] = []
        for idx, dv in enumerate(deltas):
            inc_evs = tuple(
                _make_stage_eval(
                    self.stage, base_score, block_sd=block_sd, seed=seed + idx * 31 + r, name=f"i{idx}_{r}"
                )
                for r in range(reps)
            )
            cand_evs = tuple(
                _make_stage_eval(
                    self.stage, base_score + dv, block_sd=block_sd, seed=seed + 5000 + idx * 31 + r, name=f"c{idx}_{r}"
                )
                for r in range(reps)
            )
            pairs.append(
                TaskPair(
                    f"t{idx}",
                    cand_evs,
                    inc_evs,
                    group=f"g{idx}",
                    probe_passed=(cand_pr >= 1.0 - 1e-9),
                    probe_pass_rate=cand_pr,
                    incumbent_probe_pass_rate=inc_pr,
                    active_control_pass_rate=cand_ac,
                    active_control_total=4,
                    incumbent_active_control_pass_rate=inc_ac,
                    probe_status="passed" if cand_pr >= 1.0 - 1e-9 else "failed",
                    diagnostic_violation_rate=diag_viol,
                    diagnostic_status="ok",
                    incumbent_diagnostic_violation_rate=0.0,
                    incumbent_diagnostic_status="ok",
                )
            )
        return pairs

    def test_lake1_g4a_and_g5b_complete_probe_repair_adopt_on_train_and_reject_on_holdout(self) -> None:
        """Replay lake1_a_pjlab #708 (G4a) & #735 (G5b): 91.67% -> 100.0% full repair with 1 tiny noise dip."""

        gates = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            task_cap=0.03,
            test="signed_rank",
            require_probes=True,
            min_probe_pass_rate=0.70,
            max_diagnostic_violation_rate=0.05,
            resamples=400,
        )
        # G4a-like profile (6/8 positive, CRAM -0.0005, PRPO -0.0030, CI_lo slightly < 0 via wide spread)
        self.assertTrue(
            evaluate_pareto_probe_repair(
                require_probes=True,
                allow_pareto=True,
                mean_delta=0.01196,
                ci_lo=-0.00054,
                min_delta=0.005,
                all_non_regressing_tie=False,
                hard_gates_passed=True,
                score_reason="interval_crosses_zero",
                probe_pass_rate=1.0,
                incumbent_probe_pass_rate=0.9167,
                active_control_pass_rate=1.0,
                incumbent_active_control_pass_rate=0.9167,
                zero_diagnostic_violations=True,
                min_task_delta=-0.0030,
                task_cap=0.03,
                positive_task_count=6,
                task_count=8,
                dip_below_tie_count=1,
            )
        )
        # G5b end-to-end replay through compare_suite: 5/8 pos, FLNT -0.0019, CRAM -0.0005, PRPO -0.0025
        g5b_deltas = [0.032, 0.028, 0.024, 0.024, 0.024, -0.0019, -0.0005, -0.0025]
        dec_train = compare_suite(
            self._make_pairs(g5b_deltas),
            gates,
            "lake1-g5b-train",
            confidence=adjusted_confidence(0.95, 2),
            deterministic=True,
            allow_pareto=True,
        )
        self.assertTrue(dec_train.adopted, dec_train)
        self.assertEqual(dec_train.reason, "pareto_probe_repair")
        self.assertTrue(dec_train.pareto_probe_repair_adopted)

        # Holdout (allow_pareto=False) MUST strictly reject!
        dec_holdout = compare_suite(
            self._make_pairs(g5b_deltas),
            gates,
            "lake1-g5b-holdout",
            confidence=adjusted_confidence(0.95, 2),
            deterministic=True,
            allow_pareto=False,
        )
        self.assertFalse(dec_holdout.adopted)
        self.assertEqual(dec_holdout.reason, "interval_crosses_zero")

    def test_strict_boundary_rejections_preserve_all_safety_guards(self) -> None:
        base_kw = dict(
            require_probes=True,
            allow_pareto=True,
            mean_delta=0.012,
            ci_lo=-0.001,
            min_delta=0.005,
            all_non_regressing_tie=False,
            hard_gates_passed=True,
            score_reason="interval_crosses_zero",
            probe_pass_rate=1.0,
            incumbent_probe_pass_rate=0.9167,
            active_control_pass_rate=1.0,
            incumbent_active_control_pass_rate=0.9167,
            zero_diagnostic_violations=True,
            min_task_delta=-0.0030,
            task_cap=0.03,
            positive_task_count=6,
            task_count=8,
            dip_below_tie_count=1,
        )
        self.assertTrue(evaluate_pareto_probe_repair(**base_kw))

        # 1) Partial repair (80% -> 95%, reaches_full=False) -> REJECTED!
        self.assertFalse(
            evaluate_pareto_probe_repair(**{**base_kw, "incumbent_probe_pass_rate": 0.80, "probe_pass_rate": 0.95})
        )
        # 2) Mean gain below min_delta (0.004 < 0.005) -> REJECTED!
        self.assertFalse(
            evaluate_pareto_probe_repair(
                **{**base_kw, "mean_delta": 0.004, "score_reason": "below_practical_delta", "min_task_delta": -0.001}
            )
        )
        # 3) Dip exceeds 0.65 * min_delta (-0.0035 < -0.00325) -> REJECTED!
        self.assertFalse(evaluate_pareto_probe_repair(**{**base_kw, "min_task_delta": -0.0035}))
        # 4) Dip exceeds 0.50 * mean_delta (mean_delta=0.0052 -> tol=0.0026; -0.0028 rejected) -> REJECTED!
        self.assertFalse(evaluate_pareto_probe_repair(**{**base_kw, "mean_delta": 0.0052, "min_task_delta": -0.0028}))
        # 5) Dip exceeds 0.25 * task_cap (task_cap=0.008 -> cap=0.002; -0.0025 rejected) -> REJECTED!
        self.assertFalse(evaluate_pareto_probe_repair(**{**base_kw, "task_cap": 0.008, "min_task_delta": -0.0025}))
        # 6) Not strict majority positive (4/8 == 50%) -> REJECTED!
        self.assertFalse(evaluate_pareto_probe_repair(**{**base_kw, "positive_task_count": 4}))
        # 7) Too many tasks dipping below -eff_pareto_tie (3/8 > 8//4 = 2) -> REJECTED!
        self.assertFalse(evaluate_pareto_probe_repair(**{**base_kw, "dip_below_tie_count": 3}))
        # 8) Small suite (K=3 < 4) -> REJECTED!
        self.assertFalse(evaluate_pareto_probe_repair(**{**base_kw, "task_count": 3, "positive_task_count": 2}))
        # 9) CI lower bound violates non-inferiority floor -> REJECTED!
        self.assertFalse(
            evaluate_pareto_probe_repair(**{**base_kw, "ci_lo": -(PARETO_PROBE_REPAIR_NONINF_EPS + 0.0005)})
        )
        # 10) Non-zero diagnostic violation -> REJECTED!
        self.assertFalse(evaluate_pareto_probe_repair(**{**base_kw, "zero_diagnostic_violations": False}))
        # 11) Missing (None) or invalid dip_below_tie_count / bool counts -> FAIL-CLOSED REJECTED!
        self.assertFalse(evaluate_pareto_probe_repair(**{**base_kw, "dip_below_tie_count": None}))
        self.assertFalse(evaluate_pareto_probe_repair(**{**base_kw, "dip_below_tie_count": -1}))
        self.assertFalse(evaluate_pareto_probe_repair(**{**base_kw, "dip_below_tie_count": True}))
        self.assertFalse(evaluate_pareto_probe_repair(**{**base_kw, "positive_task_count": True}))
        self.assertFalse(
            evaluate_pareto_probe_repair(**{**base_kw, "dip_below_tie_count": 3, "positive_task_count": 6})
        )

    def test_inv3_exact_scale_invariance_and_bonferroni_monotonicity(self) -> None:
        # INV-3: exact 0.01x / 1x / 100x invariance on both sides of the -0.65 * min_delta boundary
        for scale in (0.01, 1.0, 100.0):
            common = dict(
                require_probes=True,
                allow_pareto=True,
                mean_delta=0.012 * scale,
                ci_lo=-0.001 * scale,
                min_delta=0.005 * scale,
                all_non_regressing_tie=False,
                hard_gates_passed=True,
                score_reason="interval_crosses_zero",
                probe_pass_rate=1.0,
                incumbent_probe_pass_rate=0.9167,
                active_control_pass_rate=1.0,
                incumbent_active_control_pass_rate=0.9167,
                zero_diagnostic_violations=True,
                task_cap=0.03 * scale,
                positive_task_count=6,
                task_count=8,
                dip_below_tie_count=1,
            )
            self.assertTrue(
                evaluate_pareto_probe_repair(**common, min_task_delta=-0.0030 * scale),
                f"Expected adopt at scale={scale}",
            )
            self.assertFalse(
                evaluate_pareto_probe_repair(**common, min_task_delta=-0.0035 * scale),
                f"Expected reject at scale={scale}",
            )

        # P2-3: Fail-closed bool rejection on min_task_delta and task_cap (bool is a subclass of int!)
        bool_base = dict(
            require_probes=True,
            allow_pareto=True,
            mean_delta=0.012,
            ci_lo=-0.001,
            min_delta=0.005,
            all_non_regressing_tie=False,
            hard_gates_passed=True,
            score_reason="interval_crosses_zero",
            probe_pass_rate=1.0,
            incumbent_probe_pass_rate=0.9167,
            active_control_pass_rate=1.0,
            incumbent_active_control_pass_rate=0.9167,
            zero_diagnostic_violations=True,
            positive_task_count=6,
            task_count=8,
            dip_below_tie_count=1,
        )
        self.assertFalse(evaluate_pareto_probe_repair(**bool_base, task_cap=0.03, min_task_delta=True))
        self.assertFalse(evaluate_pareto_probe_repair(**bool_base, task_cap=0.03, min_task_delta=False))
        self.assertFalse(evaluate_pareto_probe_repair(**bool_base, task_cap=True, min_task_delta=-0.001))
        self.assertFalse(evaluate_pareto_probe_repair(**bool_base, task_cap=False, min_task_delta=-0.001))

        # Bonferroni monotonicity: k=1 -> k=4 strictly lowers ci_lo and never flips reject -> adopt
        gates = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            task_cap=0.03,
            test="signed_rank",
            require_probes=True,
            min_probe_pass_rate=0.70,
            max_diagnostic_violation_rate=0.05,
            resamples=400,
        )
        borderline = [0.025, 0.022, 0.018, 0.015, 0.012, -0.0020, -0.0004, -0.0028]
        pairs = self._make_pairs(borderline)
        d1 = compare_suite(
            pairs, gates, "m-k1", confidence=adjusted_confidence(0.95, 1), deterministic=True, allow_pareto=True
        )
        d4 = compare_suite(
            pairs, gates, "m-k4", confidence=adjusted_confidence(0.95, 4), deterministic=True, allow_pareto=True
        )
        self.assertLessEqual(d4.interval[0], d1.interval[0] + 1e-9)
        if not d1.adopted:
            self.assertFalse(d4.adopted)

    def test_inv8_fresh_200_trial_mc_null_and_score_inferior_fwer_le_005(self) -> None:
        """Fresh 200-trial MC proof on K=8 deterministic signed_rank AND K=4 replicated t: FWER <= 0.05."""

        n_trials = 200
        rng = np.random.default_rng(2026046)

        # Regime A: K=8 deterministic signed_rank (exact lake1 topology), score-inferior delta_true=-0.005, 91.67%->100%
        gates_k8 = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            task_cap=0.03,
            test="signed_rank",
            require_probes=True,
            min_probe_pass_rate=0.70,
            max_diagnostic_violation_rate=0.05,
            resamples=100,
        )
        k8_inf_hits = 0
        k8_null_hits = 0
        for t in range(n_trials):
            null_deltas = [float(rng.normal(0.0, 0.010)) for _ in range(8)]
            p_null = self._make_pairs(
                null_deltas, inc_pr=0.9167, cand_pr=0.9167, inc_ac=0.9167, cand_ac=0.9167,
                reps=1, block_sd=0.003, seed=10_000 + t * 97,
            )
            if compare_suite(p_null, gates_k8, f"k8-null-{t}", deterministic=True, allow_pareto=True).adopted:
                k8_null_hits += 1

            inf_deltas = [float(rng.normal(-0.005, 0.010)) for _ in range(8)]
            p_inf = self._make_pairs(
                inf_deltas, inc_pr=0.9167, cand_pr=1.0, inc_ac=0.9167, cand_ac=1.0,
                reps=1, block_sd=0.003, seed=40_000 + t * 97,
            )
            if compare_suite(p_inf, gates_k8, f"k8-inf-{t}", deterministic=True, allow_pareto=True).adopted:
                k8_inf_hits += 1

        self.assertLessEqual(
            k8_null_hits / n_trials, 0.05, f"K=8 null FWER > 0.05: {k8_null_hits}/{n_trials}"
        )
        self.assertLessEqual(
            k8_inf_hits / n_trials, 0.05, f"K=8 score-inferior (-0.005) FWER > 0.05: {k8_inf_hits}/{n_trials}"
        )

        # Regime B: K=4 replicated (R=2, stratified_bootstrap), score-inferior delta_true=-0.005 with rep_sd=0.008
        gates_k4 = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            task_cap=0.03,
            require_probes=True,
            min_probe_pass_rate=0.70,
            max_diagnostic_violation_rate=0.05,
            resamples=100,
        )
        k4_inf_hits = 0
        for t in range(n_trials):
            pairs_k4: list[TaskPair] = []
            for idx in range(4):
                inc_evs = tuple(
                    _make_stage_eval(
                        self.stage, 0.25 + float(rng.normal(0.0, 0.008)),
                        block_sd=0.008, seed=70_000 + t * 89 + idx * 11 + r, name=f"i{idx}_{r}",
                    )
                    for r in range(2)
                )
                cand_evs = tuple(
                    _make_stage_eval(
                        self.stage, 0.25 - 0.005 + float(rng.normal(0.0, 0.008)),
                        block_sd=0.008, seed=90_000 + t * 89 + idx * 11 + r, name=f"c{idx}_{r}",
                    )
                    for r in range(2)
                )
                pairs_k4.append(
                    TaskPair(
                        f"t{idx}",
                        cand_evs,
                        inc_evs,
                        group=f"g{idx}",
                        probe_passed=True,
                        probe_pass_rate=1.0,
                        incumbent_probe_pass_rate=0.80,
                        active_control_pass_rate=1.0,
                        active_control_total=4,
                        incumbent_active_control_pass_rate=0.75,
                        probe_status="passed",
                        diagnostic_violation_rate=0.0,
                        diagnostic_status="ok",
                        incumbent_diagnostic_violation_rate=0.0,
                        incumbent_diagnostic_status="ok",
                    )
                )
            if compare_suite(pairs_k4, gates_k4, f"k4-inf-{t}", deterministic=False, allow_pareto=True).adopted:
                k4_inf_hits += 1

        self.assertLessEqual(
            k4_inf_hits / n_trials,
            0.05,
            f"K=4 R=2 score-inferior (-0.005, sd=0.008) FWER > 0.05: {k4_inf_hits}/{n_trials}",
        )
        # Sanity check finite math import usage
        self.assertTrue(math.isfinite(k4_inf_hits / n_trials))


if __name__ == "__main__":
    unittest.main()
