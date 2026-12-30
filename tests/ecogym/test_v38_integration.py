"""V38 Wave 2 end-to-end integration tests across evolver, gates, suite, loop, relay, and Colab release.

Covers all V38 root-cause fixes and cross-workstream seams:
1. Real-schema twin invariance probe in ``check_candidate`` catching active-suite column/regex hardcoding
   while passing genuine role-driven predictors, plus all-column ``schema_tokens`` in ``analyze_patch_smells``.
2. Mode A ``scaffold_module`` generating valid ``modules/<id>/`` passing ``validate_modules`` and
   ``run_module_contract_tests``, overwrite protection, always-on ``evidence/modules.md`` pointer and
   ``>500`` LOC modularization note in ``brief()``.
3. ``calibration_pre`` collapse & ``uq - pre`` divergence hard gate in ``check_candidate``.
4. Fail-fast detection of silent ``NameError``/``TypeError``/``AttributeError`` masked by broad
   ``except Exception:`` without false-flagging valid optional-import guards.
5. Zero ``0.10`` active-control jitter masking in ``_evaluate_screen_probe_gate``, borderline probe
   compliance margins in ``screen_templates`` & ``check_candidate``, and ``gain_concentration`` in
   ``check_candidate``.
6. O(1) digest-bound ``collect()`` & rollback verification (zero re-run of ``_inspect`` on unchanged
   ``validated/`` snapshots, immediate invalidation on edit).
7. Mode B separate ``(success_budget, failed_attempt_cap)`` counters + ``finally:`` ``model_tool_seconds``
   accounting on failed trainings.
8. Mode B automatic ``eval_with_online_adaptation`` pass (``adapt_artifact_on_history`` +
   ``apply_artifact_calibration``) when frozen weights trigger ``ood_overfit_warning``.
9. Mode B package ABI compatibility pre-check refusing ``download_model_weights`` before download when
   a companion library conflicted with protected ``torch`` ABI.
10. Strict Mode A ``note()`` isolation (no Mode B scoping tags when ``model_context is None``).
11. End-to-end WS-1 + WS-4 seams: split-lane relay, suite-balanced pooling, S1 cross-check, deterministic
    ``incumbent_template_probes`` override, count-aware ``group_probe_counts`` single-flip tolerance,
    and Pareto ``pareto_speedup`` adoption ranked strictly below ``improved``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from ecogym.episodes.agent import AgentSpec
from ecogym.episodes.judge import JUDGE_PROTOCOL, Limits
from ecogym.episodes.mcp import ToolError
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext
from ecogym.episodes.module_runner import run_module_contract_tests
from ecogym.episodes.sandbox import discover_runtime
from ecogym.evaluation.gates import ADOPTION_REASON_RANKS, adoption_reason_rank
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.suite import TaskPair, compare_suite
from ecogym.evolution import evolver
from ecogym.evolution.evolver import (
    EvolverTools,
    _extract_reference_schema_for_invariance_probe,
    _suite_schema_tokens,
    brief,
)
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    Snapshot,
    _partition_relay_stage_lanes,
)
from ecogym.evolution.relay import RelayFinalistSelection, select_finalists
from ecogym.harness import Harness, fork, normalize, write_meta
from ecogym.harness.modules import validate_modules
from ecogym.kernel import clock
from ecogym.solvers.base import Genome
from ecogym.task.spec import Target
from ecogym.task.suite import SuiteGates, SuiteSpec

from .helpers import synthetic_bench, synthetic_task

REPO_ROOT = Path(__file__).resolve().parents[2]

_ROLE_DRIVEN_PREDICTOR = textwrap.dedent(
    """\
    import numpy as np


    class Predictor:
        def __init__(self, spec):
            self.spec = spec
            self.targets = list(spec["targets"])
            self.horizons = list(spec["horizons"])
            self.means = {}

        def fit(self, history, future=None):
            for col in self.targets:
                vals = history[col].to_numpy(dtype=float)
                fin = vals[np.isfinite(vals)]
                self.means[col] = float(np.mean(fin)) if len(fin) else 0.0

        def forecast(self, history, future=None):
            out = {}
            for col in self.targets:
                vals = history[col].to_numpy(dtype=float)
                fin = vals[np.isfinite(vals)]
                last = float(fin[-1]) if len(fin) else self.means.get(col, 0.0)
                mu = self.means.get(col, last)
                out[col] = [0.75 * last + 0.25 * mu for _ in self.horizons]
            return out
    """
)


def _make_harness(root: Path, *, name: str = "seed", predictor: str = _ROLE_DRIVEN_PREDICTOR) -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "instructions.md").write_text("Follow walk_forward/1 strictly.\n", encoding="utf-8")
    (root / "memory").mkdir(exist_ok=True)
    (root / "memory" / "lessons.md").write_text("# Lessons\n- Baseline.\n", encoding="utf-8")
    (root / "template").mkdir(exist_ok=True)
    (root / "template" / "predictor.py").write_text(predictor, encoding="utf-8")
    write_meta(
        root,
        name=name,
        summary=f"summary {name}",
        parent="0" * 64,
        author="test",
        agent=AgentSpec(model="deepseek-chat"),
    )
    return normalize(root, name=name, parent="0" * 64, author="test")


def _make_schema_stub_bench(
    task_id: str = "synth.panel@1",
    *,
    dataset: str = "grp_a",
    target_names: tuple[str, ...] = ("biomass_flux", "canopy_index"),
    exog_names: tuple[str, ...] = ("ambient_lux",),
    action_names: tuple[str, ...] = ("valve_pulse",),
    probes: tuple[dict, ...] = (),
) -> SimpleNamespace:
    cols = [
        SimpleNamespace(name=t, role="target", unit="u", label=t) for t in target_names
    ] + [
        SimpleNamespace(name=x, role="environment", unit="u", label=x) for x in exog_names
    ] + [
        SimpleNamespace(name=a, role="action", unit="u", label=a) for a in action_names
    ]
    task = SimpleNamespace(
        id=task_id,
        dataset=dataset,
        episodes=("ep0",),
        step="1h",
        season_steps=24,
        history_steps=24,
        block_steps=24,
        max_horizon=3,
        protocol=SimpleNamespace(embargo=0, min_history_finite=None),
        targets=tuple(Target(t, 1.0 / len(target_names), None, None) for t in target_names),
        target_names=target_names,
        horizons=(1, 3),
        exogenous_roles=("environment", "action"),
        known_future_roles=("action",),
        future_pairings={a: a for a in action_names},
        probes=probes,
        diagnostics={},
        presets={},
        columns=cols,
    )
    frame = SimpleNamespace(
        step="1h",
        season_steps=24,
        time=np.arange(0, dtype=np.int64),
        columns=[c.name for c in cols],
        spec=SimpleNamespace(columns=cols),
        episode_rows=lambda _ep: np.arange(0, dtype=np.int64),
    )
    return SimpleNamespace(
        task=task,
        frame=frame,
        digest=f"dig-{task_id}",
        partitions=SimpleNamespace(
            intervals={
                "calibration_fit": {"ep0": (0, 20)},
                "calibration_uq": {"ep0": (20, 60)},
                "model_selection": {"ep0": (60, 120)},
            }
        ),
        stage=lambda _name: SimpleNamespace(size=40),
        reference_scores=lambda _stage: {"ridge": 0.20},
        local_origins=40,
        has_pre_stage=False,
    )


def _ok_report(
    score: float,
    *,
    forecast_digest: str = "fd",
    probes: dict | None = None,
    seconds: float = 1.0,
) -> dict:
    rep: dict = {
        "status": "ok",
        "score": float(score),
        "coverage": 1.0,
        "fit_seconds": 0.1,
        "seconds": float(seconds),
        "errors": [],
        "origins": 40,
        "forecast_digest": forecast_digest,
        "cells": [
            {"cell": "biomass_flux@1", "skill": float(score), "n": 40, "eligible": 40},
            {"cell": "biomass_flux@3", "skill": float(score), "n": 40, "eligible": 40},
        ],
    }
    if probes is not None:
        rep["probes"] = probes
    return rep


def _valid_proposal(name: str = "a") -> str:
    return textwrap.dedent(
        f"""\
        ---
        base: incumbent
        evidence_refs: [triage.md, data_atlas.md]
        observed_failure: "Cross-group multi-horizon drift under nonstationary series."
        root_cause_class: nonstationarity_drift
        root_cause: "Unregularized persistence drifts at longer horizons across all tasks."
        generalizable_capability: "Role-driven damped mean-reversion shrinkage primitive."
        capability_form: template_model
        why_not_patch: "Operates solely on role metadata and dimensionless series statistics."
        transfer_scope: "All continuous multi-horizon panels."
        mechanism_tags: [linear_residual_model]
        edit_scope: [template_model]
        expected_direction: {{overall: "+"}}
        expected_groups: {{all: "+"}}
        falsification: "Reject if validation skill drops."
        ---

        # Candidate {name}

        Introduces a schema-agnostic damped mean-reversion estimator verified across tasks.
        """
    )


def _make_tools(
    root: Path,
    *,
    benches: list,
    names: tuple[str, ...] = ("a",),
    incumbent: Harness | None = None,
    suite_gates: SuiteGates | None = None,
    model_context: ModelToolsContext | None = None,
    events: list | None = None,
    use_real_runtime: bool = False,
) -> EvolverTools:
    inc = incumbent if incumbent is not None else _make_harness(root / "inc", name="seed")
    work = root / "work"
    for sub in ("candidates", "proposals", "variants", "evidence"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    for nm in names:
        fork(inc, work / "candidates" / nm)
        (work / "proposals" / f"{nm}.md").write_text(_valid_proposal(nm), encoding="utf-8")
    rt = discover_runtime() if use_real_runtime else SimpleNamespace(kind="fake", python=None)
    ev_log = events if events is not None else []
    return EvolverTools(
        root=root,
        incumbent=inc,
        names=names,
        tag="v38",
        smoke=benches[0],
        others=benches[1:],
        runtime=rt,  # type: ignore[arg-type]
        limits=Limits(fit_seconds=30.0, forecast_seconds=30.0, total_seconds=120.0),
        forbidden=(),
        deadline=clock.now() + 3600.0,
        usage=lambda: {},
        event=lambda k, b: ev_log.append((k, dict(b))),
        generation=2,
        suite_gates=suite_gates or SuiteGates(),
        model_context=model_context,
    )


class TestV38RealSchemaInvarianceAndAntipatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            cls.runtime = discover_runtime()
        except Exception:
            cls.runtime = None

    def test_real_schema_invariance_catches_active_suite_regex_hardcoding_and_passes_role_driven(self) -> None:
        if self.runtime is None:
            self.skipTest("sandbox runtime unavailable")
        b1 = _make_schema_stub_bench(
            "synth.ctrl@1",
            target_names=("biomass_flux", "canopy_index"),
            exog_names=("ambient_lux",),
            action_names=("valve_pulse",),
        )
        ref_schema = _extract_reference_schema_for_invariance_probe([b1.task], [b1])
        assert ref_schema is not None
        self.assertEqual(ref_schema["targets"], ["biomass_flux", "canopy_index"])
        self.assertIn("valve_pulse", ref_schema["actions"])
        self.assertIn("ambient_lux", ref_schema["exogenous"])
        tokens = _suite_schema_tokens([b1.task], [b1])
        for expected_tok in ("biomass_flux", "canopy_index", "ambient_lux", "valve_pulse"):
            self.assertIn(expected_tok, tokens)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[b1], names=("a", "b"), use_real_runtime=True)
            inc_rep = {b1.task.id: _ok_report(0.10, forecast_digest="fd_inc")}
            cand_rep_a = {b1.task.id: _ok_report(0.22, forecast_digest="fd_a")}
            cand_rep_b = {b1.task.id: _ok_report(0.24, forecast_digest="fd_b")}

            # Candidate A: genuine role-driven predictor + optional-import guard -> PASSES with zero false smells
            clean_pred = textwrap.dedent(
                """\
                import numpy as np
                try:
                    import lightgbm as lgb
                except Exception:
                    lgb = None


                class Predictor:
                    def __init__(self, spec):
                        self.spec = spec
                        self.targets = list(spec["targets"])
                        self.horizons = list(spec["horizons"])
                        self.means = {}

                    def fit(self, history, future=None):
                        for col in self.targets:
                            vals = history[col].to_numpy(dtype=float)
                            fin = vals[np.isfinite(vals)]
                            self.means[col] = float(np.mean(fin)) if len(fin) else 0.0

                    def forecast(self, history, future=None):
                        out = {}
                        for col in self.targets:
                            vals = history[col].to_numpy(dtype=float)
                            fin = vals[np.isfinite(vals)]
                            last = float(fin[-1]) if len(fin) else self.means.get(col, 0.0)
                            mu = self.means.get(col, last)
                            out[col] = [0.65 * last + 0.35 * mu for _ in self.horizons]
                        return out
                """
            )
            (root / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                clean_pred, encoding="utf-8"
            )
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep_a),
            ):
                chk_a = tools.check_candidate("a")
            self.assertTrue(chk_a["ok"], f"Clean role-driven predictor must pass: {chk_a.get('problems')}")
            self.assertFalse(
                any("silent_fallback_swallow" in w for w in (chk_a.get("warnings") or ())),
                chk_a.get("warnings"),
            )

            # Candidate B: regex-hardcodes active-suite exogenous/action column names (`valve_pulse` / `ambient_lux`)
            # Legacy synthetic-only probe missed this; V38 real-schema twin catches it AND flags schema_tokens!
            hardcoded_pred = textwrap.dedent(
                """\
                import re
                import numpy as np


                class Predictor:
                    def __init__(self, spec):
                        self.spec = spec
                        self.targets = list(spec["targets"])
                        self.horizons = list(spec["horizons"])
                        self.means = {}

                    def fit(self, history, future=None):
                        for col in self.targets:
                            vals = history[col].to_numpy(dtype=float)
                            fin = vals[np.isfinite(vals)]
                            self.means[col] = float(np.mean(fin)) if len(fin) else 0.0

                    def forecast(self, history, future=None):
                        pat = re.compile(r"valve_pulse|ambient_lux")
                        bonus = 0.0
                        for c in history.columns:
                            if pat.search(str(c)):
                                bonus = 4.0
                        out = {}
                        for col in self.targets:
                            vals = history[col].to_numpy(dtype=float)
                            fin = vals[np.isfinite(vals)]
                            last = float(fin[-1]) if len(fin) else self.means.get(col, 0.0)
                            mu = self.means.get(col, last)
                            out[col] = [0.65 * last + 0.35 * mu + bonus for _ in self.horizons]
                        return out
                """
            )
            (root / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                hardcoded_pred, encoding="utf-8"
            )
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep_b),
            ):
                chk_b = tools.check_candidate("b")
            self.assertFalse(chk_b["ok"])
            self.assertTrue(
                any("列名置换不变性探针失败" in p for p in (chk_b.get("problems") or ())),
                chk_b.get("problems"),
            )
            self.assertTrue(
                any("schema_token_hardcoding" in w for w in (chk_b.get("warnings") or ())),
                chk_b.get("warnings"),
            )


class TestV38ScaffoldModuleBriefAndPreCollapse(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            cls.runtime = discover_runtime()
        except Exception:
            cls.runtime = None

    def test_scaffold_module_generates_valid_modules_and_brief_always_guides_modules(self) -> None:
        if self.runtime is None:
            self.skipTest("sandbox runtime unavailable")
        b1 = _make_schema_stub_bench("synth.mod@1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Build incumbent with >500 LOC predictor.py to trigger non-blocking modularization hint
            long_pred = _ROLE_DRIVEN_PREDICTOR + "\n" + "".join(f"# helper_line_{i}\n" for i in range(520))
            inc = _make_harness(root / "inc", name="big_tpl", predictor=long_pred)
            tools = _make_tools(root, benches=[b1], names=("a",), incumbent=inc, use_real_runtime=True)

            tool_names = {t.name for t in tools.catalog()}
            self.assertIn("scaffold_module", tool_names)

            for mod_id, kind, scope in (
                ("damped_shrink", "calibrator", "predictor"),
                ("series_probe", "diagnostic", "agent_tool"),
                ("cov_audit", "audit_rule", "audit_rule"),
            ):
                res = tools.scaffold_module(
                    candidate="a",
                    module_id=mod_id,
                    kind=kind,
                    scope=scope,
                    root_cause_class="nonstationarity_drift",
                    summary=f"Deterministic {kind} primitive for {scope} scope",
                )
                self.assertTrue(res["ok"])
                self.assertEqual(res["fast_track_preserved"], scope == "predictor")
                self.assertEqual(len(res["files"]), 3)

            # Overwrite protection: re-scaffolding without overwrite=True must fail
            with self.assertRaises(ToolError) as ctx:
                tools.scaffold_module(
                    candidate="a",
                    module_id="damped_shrink",
                    kind="calibrator",
                    scope="predictor",
                    root_cause_class="nonstationarity_drift",
                    summary="Attempt overwrite",
                )
            self.assertIn("overwrite=True", str(ctx.exception))

            cand_a = root / "work" / "candidates" / "a"
            self.assertEqual(validate_modules(cand_a), [])
            self.assertEqual(run_module_contract_tests(cand_a, self.runtime), [])

            suite = SuiteSpec(id="synth.suite@1", title="Synth", train=(b1.task.id,), holdout=(), gates=SuiteGates())
            b_txt = brief(
                generation=3,
                suite=suite,
                tasks=[b1.task],
                benches={b1.task.id: b1},
                names=("a",),
                repeats=1,
                episode_minutes=5.0,
                episode_tokens=100_000,
                model="deepseek-chat",
                incumbent=inc,
                limits=Limits(),
                forbidden=(),
                minutes=15.0,
                tokens=200_000,
                deadline=clock.now() + 900.0,
                has_modules=False,
            )
            self.assertIn("`modules.md`", b_txt)
            self.assertIn("scaffold_module", b_txt)
            self.assertIn("模块化抽取提示", b_txt)
            self.assertIn('scope="predictor"', b_txt)

    def test_calibration_pre_collapse_gate_blocks_severe_pre_collapse_and_allows_healthy_lift(self) -> None:
        b1 = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[b1], names=("a", "b"), use_real_runtime=False)
            (root / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                _ROLE_DRIVEN_PREDICTOR + "\n# cand_a\n", encoding="utf-8"
            )
            (root / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                _ROLE_DRIVEN_PREDICTOR + "\n# cand_b\n", encoding="utf-8"
            )

            inc_uq = {b1.task.id: _ok_report(0.0, forecast_digest="inc_uq")}
            inc_pre = {b1.task.id: _ok_report(0.0, forecast_digest="inc_pre")}
            # Candidate A mirrors GH1 b3a: uq=+0.215, pre=-0.0893 -> MUST hard-block!
            cand_a_uq = {b1.task.id: _ok_report(0.215, forecast_digest="a_uq")}
            cand_a_pre = {b1.task.id: _ok_report(-0.0893, forecast_digest="a_pre")}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_uq),
                patch.object(tools, "_judge_template", return_value=cand_a_uq),
                patch.object(tools, "incumbent_pre_smoke", return_value=inc_pre),
                patch.object(tools, "_judge_template_pre", return_value=cand_a_pre),
            ):
                chk_a = tools.check_candidate("a")
            self.assertFalse(chk_a["ok"])
            self.assertAlmostEqual(chk_a["smoke"]["pre_gain"], -0.0893, places=4)
            self.assertTrue(
                any("calibration_pre" in p for p in (chk_a.get("problems") or ())),
                chk_a.get("problems"),
            )

            # Candidate B: healthy lift on BOTH uq (+0.30) and pre (+0.10) -> PASSES even though uq - pre = 0.20!
            cand_b_uq = {b1.task.id: _ok_report(0.30, forecast_digest="b_uq")}
            cand_b_pre = {b1.task.id: _ok_report(0.10, forecast_digest="b_pre")}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_uq),
                patch.object(tools, "_judge_template", return_value=cand_b_uq),
                patch.object(tools, "incumbent_pre_smoke", return_value=inc_pre),
                patch.object(tools, "_judge_template_pre", return_value=cand_b_pre),
            ):
                chk_b = tools.check_candidate("b")
            self.assertTrue(chk_b["ok"], f"Healthy lift must pass: {chk_b.get('problems')}")
            self.assertAlmostEqual(chk_b["smoke"]["pre_gain"], 0.10, places=4)

    def test_fail_fast_silent_nameerror_and_masked_typeerror_in_forecast(self) -> None:
        b1 = _make_schema_stub_bench("synth.ff@1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[b1], names=("a",), use_real_runtime=False)
            buggy_pred = textwrap.dedent(
                """\
                import numpy as np


                class Predictor:
                    def __init__(self, spec):
                        self.spec = spec
                        self.targets = list(spec["targets"])
                        self.horizons = list(spec["horizons"])

                    def fit(self, history, future=None):
                        return None

                    def forecast(self, history, future=None):
                        out = {}
                        for col in self.targets:
                            try:
                                val = undefined_typo_variable + 1.0
                            except Exception:
                                val = 0.0
                            out[col] = [val for _ in self.horizons]
                        return out
                """
            )
            (root / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                buggy_pred, encoding="utf-8"
            )
            vdir = root / "work" / "variants" / "v_bug"
            vdir.mkdir(parents=True)
            (vdir / "predictor.py").write_text(buggy_pred, encoding="utf-8")

            inc_rep = {b1.task.id: _ok_report(0.10, forecast_digest="inc")}
            cand_rep = {b1.task.id: _ok_report(0.0, forecast_digest="zero_bug")}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep),
            ):
                scr = tools.screen_templates(["v_bug"], scope="full")
                chk = tools.check_candidate("a")
            v_item = scr["variants"][0]
            self.assertIn("masked_runtime_bug_warning", v_item)
            self.assertTrue(any("NameError" in b for b in (v_item.get("check_candidate_blockers") or ())))
            self.assertFalse(chk["ok"])
            self.assertTrue(any("NameError" in p for p in (chk.get("problems") or ())), chk.get("problems"))

            # Also verify runtime masked TypeError under broad except Exception: is surfaced cleanly
            if self.runtime is not None:
                te_pred = textwrap.dedent(
                    """\
                    import numpy as np


                    class Predictor:
                        def __init__(self, spec):
                            self.spec = spec
                            self.targets = list(spec["targets"])
                            self.horizons = list(spec["horizons"])

                        def fit(self, history, future=None):
                            return None

                        def forecast(self, history, future=None):
                            out = {}
                            for col in self.targets:
                                try:
                                    val = len(123)
                                except Exception:
                                    val = 0.0
                                out[col] = [float(val) for _ in self.horizons]
                            return out
                    """
                )
                tpl_te = root / "tpl_te"
                tpl_te.mkdir()
                (tpl_te / "predictor.py").write_text(te_pred, encoding="utf-8")
                bug_te = evolver._detect_masked_runtime_bugs(tpl_te, runtime=self.runtime)
                self.assertTrue(bug_te["masked_bugs"], bug_te)
                self.assertTrue(any("TypeError" in m for m in bug_te["masked_bugs"]), bug_te)
                self.assertIsNotNone(bug_te["warning"])


class TestV38ProbesGainConcentrationAndO1Collect(unittest.TestCase):
    def test_ac_jitter_not_masked_borderline_margins_and_check_candidate_gain_concentration(self) -> None:
        probes_decl = (
            {
                "name": "p_ctrl",
                "column": "valve_pulse",
                "delta": 1.0,
                "target": "biomass_flux",
                "expected_sign": 1,
            },
        )
        benches = [
            _make_schema_stub_bench("synth.t1@1", dataset="grp_a", probes=probes_decl),
            _make_schema_stub_bench("synth.t2@1", dataset="grp_a", probes=probes_decl),
            _make_schema_stub_bench("synth.t3@1", dataset="grp_b", probes=probes_decl),
            _make_schema_stub_bench("synth.t4@1", dataset="grp_b", probes=probes_decl),
        ]
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=benches, names=("a",), suite_gates=gates, use_real_runtime=False)

            # 1) Active-control regression (0.90 -> 0.80, -10pp on N=20 per group) is NO LONGER masked by 0.10 jitter!
            strong_ref_reports = {b.task.id: _ok_report(0.25, forecast_digest=f"inc_{b.task.id}") for b in benches}
            ref_probes = {
                b.task.id: {
                    "probe_pass_rate": 0.90,
                    "probe_passed": False,
                    "active_control_pass_rate": 0.90,
                    "active_control_total": 10,
                }
                for b in benches
            }
            regressed_ac_probes = {
                b.task.id: {
                    "probe_pass_rate": 0.85,
                    "probe_passed": False,
                    "active_control_pass_rate": 0.80,
                    "active_control_total": 10,
                }
                for b in benches
            }
            v_ac = tools._evaluate_screen_probe_gate(
                regressed_ac_probes,
                ref_probes=ref_probes,
                ref_reports=strong_ref_reports,
                task_groups={b.task.id: b.task.dataset for b in benches},
            )
            self.assertFalse(v_ac.passed, f"0.90 -> 0.80 AC regression must NOT be masked by 0.10 jitter: {v_ac}")
            self.assertAlmostEqual(v_ac.required_active_control_pass_rate or 0.0, 0.88, places=4)

            # 2) Borderline probe margins + gain_concentration surfaced in check_candidate AND screen_templates!
            (root / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                _ROLE_DRIVEN_PREDICTOR + "\n# spiked_borderline\n", encoding="utf-8"
            )
            vdir = root / "work" / "variants" / "v_bl"
            vdir.mkdir(parents=True)
            (vdir / "predictor.py").write_text(_ROLE_DRIVEN_PREDICTOR + "\n# spiked_borderline\n", encoding="utf-8")

            bl_probe = {
                "probe_passed": True,
                "probe_pass_rate": 0.90,
                "probe_status": "passed",
                "active_control_pass_rate": 0.90,
                "active_control_total": 10,
                "sample_size": 32,
                "min_compliance_margin": 0.02,
                "mean_compliance_rate": 0.86,
                "active_control_mean_compliance_rate": 0.86,
                "borderline_probes": [
                    {
                        "name": "p_ctrl",
                        "expected_sign": 1,
                        "is_active_control": True,
                        "passed": True,
                        "compliance_rate": 0.82,
                        "min_compliance": 0.80,
                        "margin": 0.02,
                        "borderline": True,
                    }
                ],
            }
            inc_reps = {
                b.task.id: _ok_report(
                    0.10,
                    forecast_digest=f"i_{b.task.id}",
                    probes={**bl_probe, "borderline_probes": []},
                )
                for b in benches
            }
            cand_reps = {
                "synth.t1@1": _ok_report(0.32, forecast_digest="c_1", probes=bl_probe),
                "synth.t2@1": _ok_report(0.10, forecast_digest="c_2", probes=bl_probe),
                "synth.t3@1": _ok_report(0.09, forecast_digest="c_3", probes=bl_probe),
                "synth.t4@1": _ok_report(0.09, forecast_digest="c_4", probes=bl_probe),
            }
            inc_probe_map = {b.task.id: inc_reps[b.task.id]["probes"] for b in benches}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reps),
                patch.object(tools, "_judge_template", return_value=cand_reps),
                patch.object(tools, "_incumbent_probe_summaries", return_value=inc_probe_map),
            ):
                scr = tools.screen_templates(["v_bl"], scope="full")
                chk = tools.check_candidate("a")

            self.assertTrue(chk["ok"], chk.get("problems"))
            # Borderline probe margin surfaced in both screen_templates & check_candidate
            self.assertIn("borderline_probe_warning", scr["variants"][0])
            self.assertAlmostEqual(scr["variants"][0]["probes"]["min_compliance_margin"], 0.02, places=4)
            self.assertAlmostEqual(chk["smoke"]["probes"]["min_compliance_margin"], 0.02, places=4)
            self.assertTrue(chk["smoke"]["probes"]["borderline_probes"])
            self.assertIn("borderline_probe_warning", chk["smoke"])
            # Gain concentration surfaced in check_candidate
            gc = chk["gain_concentration"]
            self.assertTrue(gc["is_concentrated_patch_risk"])
            self.assertEqual(gc["top1_task"], "synth.t1@1")
            self.assertTrue(any("增益过度集中提醒" in w for w in (chk.get("warnings") or ())))

    def test_collect_o1_digest_bound_cache_hit_and_rollback_skip_inspect(self) -> None:
        b1 = _make_schema_stub_bench("synth.col@1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[b1], names=("a",), use_real_runtime=False)
            cand_pred = root / "work" / "candidates" / "a" / "template" / "predictor.py"
            cand_pred.write_text(_ROLE_DRIVEN_PREDICTOR + "\n# valid_v1\n", encoding="utf-8")

            inc_rep = {b1.task.id: _ok_report(0.10, forecast_digest="inc")}
            cand_rep = {b1.task.id: _ok_report(0.25, forecast_digest="v1")}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep),
                patch.object(evolver, "store", side_effect=lambda h: h),
            ):
                chk = tools.check_candidate("a")
                self.assertTrue(chk["ok"], chk.get("problems"))

                # 1) Unchanged candidate -> collect() hits O(1) cache with ZERO calls to _inspect!
                with patch.object(tools, "_inspect", side_effect=AssertionError("collect must hit O(1) cache")):
                    collected = tools.collect()
                self.assertEqual(len(collected), 1)
                self.assertTrue(collected[0]["ok"])
                self.assertTrue(collected[0].get("collect_cache_hit"))

            # 2) Break candidate after check_candidate -> _inspect fails, rollback to validated/a hits O(1) cache!
            cand_pred.write_text("def broken(:\n    pass\n", encoding="utf-8")
            inspect_calls: list[str] = []
            orig_inspect = tools._inspect

            def _counting_inspect(cname: str, *, for_collect: bool = False):
                inspect_calls.append(cname)
                return orig_inspect(cname, for_collect=for_collect)

            def _syntax_aware_judge(tpl_dir: Path, _folder: Path, **_kw):
                try:
                    compile((tpl_dir / "predictor.py").read_text(encoding="utf-8"), "predictor.py", "exec")
                except SyntaxError as exc:
                    return {
                        b1.task.id: {
                            "status": "error",
                            "score": None,
                            "coverage": 0.0,
                            "fit_seconds": 0.0,
                            "seconds": 0.0,
                            "errors": [f"SyntaxError: {exc}"],
                            "cells": [],
                        }
                    }
                return cand_rep

            with (
                patch.object(tools, "_inspect", side_effect=_counting_inspect),
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", side_effect=_syntax_aware_judge),
                patch.object(evolver, "store", side_effect=lambda h: h),
            ):
                rolled = tools.collect()
            self.assertEqual(len(rolled), 1)
            self.assertTrue(rolled[0]["ok"])
            self.assertTrue(rolled[0].get("restored_snapshot"))
            self.assertTrue(rolled[0].get("collect_cache_hit"))
            # _inspect ran ONLY once (for the broken workspace), NEVER a second time after restoring validated/a!
            self.assertEqual(len(inspect_calls), 1)

            # 3) Editing a single byte after check_candidate invalidates the O(1) cache cleanly
            cand_pred.write_text(_ROLE_DRIVEN_PREDICTOR + "\n# valid_v2_modified\n", encoding="utf-8")
            inspect_calls_v2: list[str] = []

            def _counting_inspect_v2(cname: str, *, for_collect: bool = False):
                inspect_calls_v2.append(cname)
                return orig_inspect(cname, for_collect=for_collect)

            cand_rep_v2 = {b1.task.id: _ok_report(0.26, forecast_digest="v2")}
            with (
                patch.object(tools, "_inspect", side_effect=_counting_inspect_v2),
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep_v2),
                patch.object(evolver, "store", side_effect=lambda h: h),
            ):
                res_v2 = tools.collect()
            self.assertEqual(len(inspect_calls_v2), 1)
            self.assertTrue(res_v2[0]["ok"])
            self.assertFalse(res_v2[0].get("collect_cache_hit", False))


class TestV38ModeBRootCausesAndModeAIsolation(unittest.TestCase):
    def test_mode_b_failed_attempt_cap_and_finally_telemetry(self) -> None:
        b1 = synthetic_bench()
        events: list[tuple[str, dict]] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
                model_max_trains_per_gen=2,
            )
            ctx = ModelToolsContext(config=cfg, generation=2, train_budget_remaining=2)
            tools = _make_tools(root, benches=[b1], names=("a",), model_context=ctx, events=events)
            script_path = root / "work" / "train_broken.py"
            script_path.write_text("raise RuntimeError('broken custom trainer')\n", encoding="utf-8")

            def _slow_fail(**_kw):
                import time
                time.sleep(0.05)
                raise RuntimeError("boom in custom trainer")

            # Cap = max(3, model_max_trains_per_gen=2) = 3 failed attempts
            with patch.object(tools, "_run_custom_trainer_script", side_effect=_slow_fail):
                for _ in range(3):
                    with self.assertRaises((ToolError, RuntimeError)):
                        tools.train_standalone_model("bad_m", "custom_torch", "train_broken.py")

                # Success budget stays refunded (2), failed attempts hit cap (3), telemetry recorded > 0s!
                self.assertEqual(ctx.train_budget_remaining, 2)
                self.assertEqual(tools._train_failed_attempts, 3)
                self.assertGreater(tools._model_tool_seconds_total, 0.0)

                # 4th attempt MUST be immediately rejected by failed-attempt cap without running script!
                with (
                    patch.object(
                        tools,
                        "_run_custom_trainer_script",
                        side_effect=AssertionError("must not run past cap"),
                    ),
                    self.assertRaises(ToolError) as cap_exc,
                ):
                    tools.train_standalone_model("bad_m4", "custom_torch", "train_broken.py")
                self.assertIn("failed-attempt cap", str(cap_exc.exception))

    def test_online_recalibration_eval_pass_on_high_ood_drop(self) -> None:
        b1 = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Verify _render_custom_artifact_probe_template(..., online_adapt=True) emits adapt+apply hooks
            tpl_adapt = root / "tpl_adapt"
            EvolverTools._render_custom_artifact_probe_template(
                tpl_adapt,
                "a" * 64,
                "custom_torch",
                "art_a",
                online_adapt=True,
            )
            pred_src = (tpl_adapt / "predictor.py").read_text(encoding="utf-8")
            self.assertIn("ONLINE_ADAPT = True", pred_src)
            self.assertIn("adapt_artifact_on_history", pred_src)
            self.assertIn("apply_artifact_calibration", pred_src)

            # 2) Verify train_standalone_model auto-runs eval_with_online_adaptation on ood_overfit_warning
            art_dir = root / "artifacts"
            from ecogym.episodes.models.artifacts import ArtifactStore

            store_obj = ArtifactStore(root=art_dir)
            cfg = ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
                model_max_trains_per_gen=4,
            )
            ctx = ModelToolsContext(config=cfg, artifacts=store_obj, generation=2, train_budget_remaining=4)
            tools = _make_tools(root, benches=[b1], names=("a",), model_context=ctx)
            (root / "work" / "train_ok.py").write_text("# stub\n", encoding="utf-8")

            fake_dig = "b" * 64
            fake_manifest = {
                "digest": fake_dig,
                "kind": "custom_torch",
                "weights_file": "model.safetensors",
                "model_def_file": "model_def.py",
                "inference_track": "sandbox_py",
                "train_tasks": [b1.task.id],
                "metrics": {},
                "config": {},
                "feature_schema": {},
            }
            eval_calls: list[str] = []

            def _fake_eval_probe(tpl_dir: Path, **kw):
                lbl = str(kw.get("label") or "")
                eval_calls.append(lbl)
                src_txt = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                if "ONLINE_ADAPT = True" in src_txt:
                    return {
                        "status": "ok",
                        "scope": "fast",
                        "mean": 0.14,
                        "pre_mean": 0.16,
                        "blend_w": 0.35,
                        "blend_uq_gain": 0.018,
                        "blend_uq_score": 0.27,
                        "blend_probe_safe": True,
                        "blend_probe_pass_rate": 0.96,
                        "probes": {"passed": True, "pass_rate": 0.96},
                    }
                return {
                    "status": "ok",
                    "scope": "fast",
                    "mean": 0.02,
                    "pre_mean": 0.22,
                    "blend_w": 0.0,
                    "blend_uq_gain": -0.005,
                    "blend_uq_score": 0.24,
                    "blend_probe_safe": True,
                    "blend_probe_pass_rate": 0.96,
                    "probes": {"passed": True, "pass_rate": 0.96},
                }

            with (
                patch.object(
                    tools,
                    "_run_custom_trainer_script",
                    return_value={
                        "artifact_digest": fake_dig,
                        "manifest": fake_manifest,
                        "device_used": "cpu",
                        "inference_track": "sandbox_py",
                        "has_model_def": True,
                    },
                ),
                patch.object(store_obj, "verify", return_value={"digest": fake_dig, "manifest": fake_manifest}),
                patch.object(store_obj, "update_metrics", side_effect=lambda _d, m: {**fake_manifest, "metrics": m}),
                patch.object(tools, "_evaluate_probe_template", side_effect=_fake_eval_probe),
            ):
                out = tools.train_standalone_model(
                    "cds_ood",
                    "custom_torch",
                    "train_ok.py",
                    control_blind=True,
                )

            self.assertEqual(len(eval_calls), 2, eval_calls)
            self.assertIn("online_adapt", eval_calls[1])
            self.assertIn("eval_with_online_adaptation", out)
            ad = out["eval_with_online_adaptation"]
            self.assertAlmostEqual(ad["blend_uq_gain"], 0.018, places=4)
            self.assertTrue(ad["safe_for_inference"])
            self.assertTrue(out["safe_for_inference"])
            self.assertTrue(out.get("requires_online_adaptation"))

    def test_abi_compatibility_precheck_refuses_download_before_fetching_weights(self) -> None:
        b1 = _make_schema_stub_bench("synth.abi@1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = ModelToolsConfig(
                model_tools_enabled=True,
                model_acquire_enabled=True,
                model_pretrained_enabled=False,
            )
            ctx = ModelToolsContext(config=cfg, generation=2)
            tools = _make_tools(root, benches=[b1], names=("a",), model_context=ctx)

            fake_acq = MagicMock()
            fake_acq.install_model_package.return_value = {
                "ok": False,
                "packages": ["granite-tsfm"],
                "protected_torch": "2.6.0+cu124",
                "error": "No solution found: granite-tsfm conflicts with protected torch==2.6.0+cu124",
            }
            fake_acq.download_model_weights.side_effect = AssertionError(
                "download_model_weights must NOT be called when companion package failed torch ABI!"
            )
            fake_acq.acquired_repo_ids.return_value = frozenset()

            fake_rt = SimpleNamespace(kind="fake", python=None, model_python=Path("/usr/bin/python3"))
            with (
                patch.object(evolver, "_import_acquire_module", return_value=fake_acq),
                patch.object(tools, "runtime", fake_rt),
            ):
                inst_res = tools.install_model_package(["granite-tsfm"], reason="test ABI failure")
                self.assertFalse(inst_res["ok"])
                dl_res = tools.download_model_weights("ibm-granite/granite-timeseries-ttm-r2", reason="test guard")

            self.assertFalse(dl_res["ok"])
            self.assertTrue(dl_res.get("abi_conflict"))
            self.assertIn("torch", dl_res.get("error", ""))
            fake_acq.download_model_weights.assert_not_called()

    def test_mode_a_note_isolation_never_leaks_mode_b_scope_tags(self) -> None:
        b1 = _make_schema_stub_bench("synth.note@1")
        events: list[tuple[str, dict]] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools_a = _make_tools(root, benches=[b1], names=("a",), model_context=None, events=events)
            res = tools_a.note(
                "dead_end",
                "dlinear_revin GPU sequence artifact regressed on long horizon",
                trainer="dlinear_revin",
                feature_schema_version="seq_v1",
                action_policy_enforced=False,
            )
            self.assertTrue(res["recorded"])
            self.assertNotIn("mode_b_scope", res)
            self.assertNotIn("mode_b_scope", events[-1][1])
            self.assertNotIn("[mode_b_scope:", events[-1][1]["text"])


class TestV38CrossWSSeamsEndToEnd(unittest.TestCase):
    def test_ws1_ws4_split_lane_s1_crosscheck_count_aware_probes_and_pareto_speedup(self) -> None:
        # 1) Split-lane relay partitioning separates template_only vs workflow candidates
        cands = [
            {"name": "a", "template_only": True, "changes": [{"path": "template/predictor.py"}]},
            {"name": "b", "template_only": False, "changes": [{"path": "instructions.md"}]},
        ]
        ft_lane, agent_lane = _partition_relay_stage_lanes(cands)
        self.assertEqual([c["name"] for c in ft_lane], ["a"])
        self.assertEqual([c["name"] for c in agent_lane], ["b"])

        # 1b) Suite-balanced incumbent pooling rejects partial 1/2-task relay waves from full-suite outer pool
        with tempfile.TemporaryDirectory() as tmp_pool:
            pool_tasks = [synthetic_task(id="syn:t1", dataset="g0"), synthetic_task(id="syn:t2", dataset="g1")]
            pool_suite = SimpleNamespace(
                id="syn_pool",
                title="syn_pool",
                train=[t.id for t in pool_tasks],
                holdout=[],
                digest="sd_pool",
                gates=SuiteGates(min_delta=0.005, task_cap=0.03),
                tasks=lambda kind="train": pool_tasks if kind == "train" else [],
            )
            pool_cfg = EvolveConfig(
                suite="syn_pool",
                generations=4,
                repeats=2,
                reuse_incumbent=True,
                concurrency=4,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=pool_suite):
                evo_pool = Evolution(pool_cfg, Path(tmp_pool) / "ledger.sqlite3")
            inc_stub = SimpleNamespace(digest="h_inc")
            snap_pool = Snapshot(0, {t.id: None for t in pool_tasks})
            def _ep_rec(ep_id: str, tid: str, score: float, **extra: object) -> dict[str, object]:
                return {
                    "episode": ep_id,
                    "role": "incumbent",
                    "harness": "h_inc",
                    "task": tid,
                    "replicate": 0,
                    "guidance": None,
                    "status": "finished",
                    "score": score,
                    "score_status": "ok",
                    "score_rejudged": False,
                    "score_limits_match": True,
                    "score_stage": "model_selection",
                    "judge_protocol": JUDGE_PROTOCOL,
                    "scored_start": False,
                    "fast_track": False,
                    "reused": False,
                    "seconds": 120.0,
                    "exit_code": 0,
                    "submissions": 1,
                    "predictions": f"/tmp/{ep_id}.npz",
                    "predictions_digest": f"pd:{ep_id}",
                    **extra,
                }

            view_pool = {
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "plan": {"measurement": "m1"},
                        "episodes": [
                            _ep_rec("ep:g1:t1", "syn:t1", 0.20),
                            _ep_rec("ep:g1:t2", "syn:t2", 0.22),
                        ],
                        "relay_stages": [
                            {
                                "stage": 1,
                                "finished": True,
                                "measurement": "m1",
                                "episodes": [_ep_rec("ep:g1s1:t1", "syn:t1", 0.40, relay_stage=1)],
                            }
                        ],
                    }
                ]
            }
            with patch.object(evo_pool, "_evaluation", return_value=object()):
                balanced = evo_pool._unbiased_incumbent_pool_entries(
                    view_pool,
                    inc_stub,
                    snap_pool,
                    "m1",
                    generation=2,
                    require_suite_balanced=True,
                )
            self.assertEqual(len(balanced["syn:t1"]), 1)
            self.assertEqual(len(balanced["syn:t2"]), 1)
            self.assertAlmostEqual(balanced["syn:t1"][0]["score"], 0.20, places=4)

        # 2) WS-1 Relay S1 negative EB retention + crosscheck marker
        s1_tasks = ["t0", "t1", "t2", "t3"]
        s2_tasks = ["t4", "t5", "t6", "t7"]
        s1_stage = {
            "stage": 1,
            "tasks": s1_tasks,
            "candidates": [
                {"name": "r1a", "label": "g1r1a", "digest": "d_lead", "behavior": "b_lead"},
                {"name": "r1c", "label": "g1r1c", "digest": "d_s1_only", "behavior": "b_s1_only"},
            ],
            "ranking": [
                {
                    "name": "r1a", "label": "g1r1a", "digest": "d_lead", "beats_incumbent": True,
                    "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.0170,
                    "task_deltas": [{"task": t, "incumbent": 0.0, "delta": 0.0170} for t in s1_tasks],
                },
                {
                    "name": "r1c", "label": "g1r1c", "digest": "d_s1_only", "beats_incumbent": True,
                    "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.0240,
                    "task_deltas": [{"task": t, "incumbent": 0.0, "delta": 0.0240} for t in s1_tasks],
                },
            ],
        }
        s2_stage = {
            "stage": 2,
            "tasks": s2_tasks,
            "candidates": [
                {"name": "r2_lead", "label": "g1r1a", "digest": "d_lead", "behavior": "b_lead", "carried_leader": True},
                {"name": "r2a", "label": "g1r2a", "digest": "d_r2a", "behavior": "b_r2a"},
            ],
            "ranking": [
                {
                    "name": "r2_lead", "label": "g1r1a", "digest": "d_lead", "beats_incumbent": False,
                    "paired": 4, "better": 1, "total_tasks": 4, "mean_delta": -0.0080,
                    "task_deltas": [{"task": t, "incumbent": 0.0, "delta": -0.0080} for t in s2_tasks],
                },
                {
                    "name": "r2a", "label": "g1r2a", "digest": "d_r2a", "beats_incumbent": False,
                    "paired": 4, "better": 1, "total_tasks": 4, "mean_delta": -0.0040,
                    "task_deltas": [{"task": t, "incumbent": 0.0, "delta": -0.0040} for t in s2_tasks],
                },
            ],
        }
        sel = select_finalists([s1_stage, s2_stage], limit=2)
        self.assertIsInstance(sel, RelayFinalistSelection)
        self.assertIsInstance(sel, list)
        self.assertLess(sel.stage_offsets[1], 0.0)
        self.assertTrue(any(f.get("needs_final_stage_crosscheck") for f in sel))
        self.assertTrue(len(sel.crosscheck_candidates) >= 1)

        # 3) WS-1 + WS-5 compare_suite seam: count-aware 1-flip tolerance + incumbent_template_probes + pareto_speedup
        b1 = synthetic_bench()
        stage = b1.stage("model_selection")
        y_obs = stage.observed.copy()
        n_cells = len(stage.cells)
        cand_ev = Evaluation(Genome("cand_fast", {}), stage, y_obs * 0.8, np.zeros(n_cells, dtype=np.int64))
        inc_real = Evaluation(Genome("inc_slow", {}), stage, y_obs * 0.8, np.zeros(n_cells, dtype=np.int64))

        # Group B1 has N=22 AC probes (1 flip: 20/22 = 0.9091 -> 19/22 = 0.8636) while Group B2 gains (18/20 -> 20/20).
        # Overall AC improves (0.9045 -> 0.9318); stochastic incumbent had 0.9545, deterministic template 0.9091!
        pair1 = TaskPair(
            "t_b1",
            (cand_ev,),
            (inc_real,),
            group="B1",
            probe_passed=False,
            probe_pass_rate=0.92,
            active_control_pass_rate=19 / 22,
            active_control_total=22,
            incumbent_probe_pass_rate=0.95,
            incumbent_active_control_pass_rate=21 / 22,
        )
        pair2 = TaskPair(
            "t_b2",
            (cand_ev,),
            (inc_real,),
            group="B2",
            probe_passed=True,
            probe_pass_rate=1.0,
            active_control_pass_rate=1.0,
            active_control_total=20,
            incumbent_probe_pass_rate=0.90,
            incumbent_active_control_pass_rate=18 / 20,
        )
        gates = SuiteGates(
            min_delta=0.005,
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
        )
        inc_tpl_probes = {
            "t_b1": {"probe_pass_rate": 0.92, "active_control_pass_rate": 20 / 22, "active_control_total": 22},
            "t_b2": {"probe_pass_rate": 0.90, "active_control_pass_rate": 18 / 20, "active_control_total": 20},
        }
        dec = compare_suite(
            [pair1, pair2],
            gates,
            seed="v38-pareto-speedup",
            deterministic=True,
            incumbent_template_probes=inc_tpl_probes,
            candidate_is_template_only=True,
            group_probe_counts={"B1": 22, "B2": 20},
            speedup_ratio=7.3,
            incumbent_runtime_seconds=85.9,
        )
        self.assertTrue(dec.adopted, dec)
        self.assertEqual(dec.reason, "pareto_speedup")
        self.assertTrue(dec.pareto_speedup_adopted)
        self.assertEqual(dec.incumbent_probe_baseline, "template")
        self.assertEqual(dec.group_active_control_counts, {"B1": 22, "B2": 20})

        # 4) Adoption winner priority ranks genuine "improved" strictly above "pareto_speedup"
        self.assertGreater(adoption_reason_rank("improved"), adoption_reason_rank("pareto_speedup"))
        self.assertGreater(
            Evolution._adoption_priority({"adopted": True, "reason": "improved", "delta": 0.006}),
            Evolution._adoption_priority({"adopted": True, "reason": "pareto_speedup", "delta": 0.004}),
        )
        self.assertIn("pareto_speedup", ADOPTION_REASON_RANKS)

    def test_colab_v38_mode_b_12h_l4_guard_contract(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "build_colab_release_v38_test", REPO_ROOT / "scripts" / "build_colab_release.py"
        )
        assert spec is not None and spec.loader is not None
        rel = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = rel
        spec.loader.exec_module(rel)
        self.assertEqual(rel.DEFAULT_RELEASE, "v40")
        nb_b = json.loads((REPO_ROOT / rel.MODE_B_TEMPLATE).read_text(encoding="utf-8"))
        c4_src = "".join(nb_b["cells"][4]["source"])
        self.assertIn("ECOGYM_COLAB_ALLOW_OVER_11H", c4_src)
        self.assertIn("ECOGYM_COLAB_MAX_HOURS > 11.0", c4_src)
        self.assertEqual(rel.validate_colab_contracts(REPO_ROOT / rel.MODE_B_TEMPLATE, is_mode_b=True), [])


class TestV38VerifierHardeningIntegration(unittest.TestCase):
    """Regression tests for verifier findings P1-3, P2-2, and P2-3."""

    def test_p1_3_aggregate_probe_summaries_preserves_min_compliance_margin_on_raw_reports(self) -> None:
        raw_reports = {
            "t1": {
                "probe_passed": True,
                "probe_pass_rate": 1.0,
                "probes": [
                    {
                        "name": "p1",
                        "expected_sign": 1,
                        "passed": True,
                        "compliance_rate": 0.82,
                        "min_compliance": 0.80,
                    }
                ],
            }
        }
        agg = evolver._aggregate_probe_summaries(raw_reports, task_groups={"t1": "G1"})
        self.assertAlmostEqual(float(agg["min_compliance_margin"]), 0.02, places=4)
        borderline = agg.get("borderline_probes") or []
        self.assertEqual(len(borderline), 1)
        self.assertAlmostEqual(float(borderline[0]["margin"]), 0.02, places=4)

    def test_p2_2_dir_tree_digest_symlink_sentinel_invalidates_collect_cache_fail_closed(self) -> None:
        b1 = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Direct unit checks on _dir_tree_digest symlink sentinels (file, broken, dir, hidden, root)
            sample = root / "sample"
            sample.mkdir()
            (sample / "a.py").write_text("x = 1\n", encoding="utf-8")
            clean_dig = EvolverTools._dir_tree_digest(sample)
            self.assertTrue(clean_dig)

            # File symlink changes digest
            ext_file = root / "external.txt"
            ext_file.write_text("secret\n", encoding="utf-8")
            (sample / "link.py").symlink_to(ext_file)
            self.assertNotEqual(EvolverTools._dir_tree_digest(sample), clean_dig)
            (sample / "link.py").unlink()

            # Broken symlink changes digest
            (sample / "broken.py").symlink_to(root / "nonexistent_target")
            self.assertNotEqual(EvolverTools._dir_tree_digest(sample), clean_dig)
            (sample / "broken.py").unlink()

            # Hidden symlink changes digest
            (sample / ".hidden_link").symlink_to(ext_file)
            self.assertNotEqual(EvolverTools._dir_tree_digest(sample), clean_dig)
            (sample / ".hidden_link").unlink()

            # Directory symlink changes digest
            ext_dir = root / "ext_dir"
            ext_dir.mkdir()
            (sample / "sublink").symlink_to(ext_dir)
            self.assertNotEqual(EvolverTools._dir_tree_digest(sample), clean_dig)
            (sample / "sublink").unlink()

            # Root symlink returns non-empty sentinel distinct from missing directory ("")
            root_link = root / "root_link"
            root_link.symlink_to(ext_dir)
            self.assertEqual(EvolverTools._dir_tree_digest(root / "missing_dir"), "")
            self.assertTrue(EvolverTools._dir_tree_digest(root_link))

            # 2) End-to-end: symlink added under candidates/a/template/ post-check_candidate MUST invalidate
            #    the O(1) collect() cache and fall through to _inspect fail-closed rejection!
            tools = _make_tools(root / "ws", benches=[b1], names=("a",), use_real_runtime=False)
            cand_dir = root / "ws" / "work" / "candidates" / "a"
            cand_pred = cand_dir / "template" / "predictor.py"
            cand_pred.write_text(_ROLE_DRIVEN_PREDICTOR + "\n# symlink_test\n", encoding="utf-8")

            inc_rep = {b1.task.id: _ok_report(0.10, forecast_digest="inc")}
            cand_rep = {b1.task.id: _ok_report(0.25, forecast_digest="v1")}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep),
                patch.object(evolver, "store", side_effect=lambda h: h),
            ):
                chk = tools.check_candidate("a")
                self.assertTrue(chk["ok"], chk.get("problems"))

            # Inject a symlink under candidates/a/template/ post-check_candidate
            (cand_dir / "template" / "evil_link.py").symlink_to(ext_file)
            inspect_calls: list[str] = []
            orig_inspect = tools._inspect

            def _track_inspect(cname: str, *, for_collect: bool = False):
                inspect_calls.append(cname)
                return orig_inspect(cname, for_collect=for_collect)

            with (
                patch.object(tools, "_inspect", side_effect=_track_inspect),
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep),
                patch.object(evolver, "store", side_effect=lambda h: h),
            ):
                # Direct _inspect on the symlinked workspace must reject fail-closed, AND collect() must NOT
                # blindly return a cache hit on the symlinked workspace (must invoke _inspect!).
                collected = tools.collect()
            self.assertEqual(inspect_calls, ["a"])
            # Because validated/a exists as a clean immutable snapshot, collect() rolls back to validated/a
            # after _inspect rejects the symlinked workspace!
            self.assertEqual(len(collected), 1)
            self.assertTrue(collected[0].get("restored_snapshot"))

    def test_p2_3_train_standalone_model_finally_records_telemetry_once_on_autoeval_cancel_and_success(self) -> None:
        from ecogym.episodes.models.artifacts import ArtifactStore

        Cancelled = evolver.Cancelled

        b1 = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store_obj = ArtifactStore(root=root / "artifacts")
            cfg = ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
                model_max_trains_per_gen=4,
            )
            ctx = ModelToolsContext(config=cfg, artifacts=store_obj, generation=2, train_budget_remaining=4)
            tools = _make_tools(root, benches=[b1], names=("a",), model_context=ctx)
            (root / "work" / "train_cancel.py").write_text("# stub\n", encoding="utf-8")

            fake_dig = "c" * 64
            fake_manifest = {
                "digest": fake_dig,
                "kind": "custom_torch",
                "weights_file": "model.safetensors",
                "model_def_file": "model_def.py",
                "inference_track": "sandbox_py",
                "train_tasks": [b1.task.id],
                "metrics": {},
                "config": {},
                "feature_schema": {},
            }
            fake_train_out = {
                "artifact_digest": fake_dig,
                "manifest": fake_manifest,
                "device_used": "cpu",
                "inference_track": "sandbox_py",
                "has_model_def": True,
            }

            # 1) Cancelled mid-auto-eval: Cancelled propagates AND _record_model_telemetry runs EXACTLY ONCE!
            rec_calls_cancel: list[tuple[float, str]] = []
            orig_record = tools._record_model_telemetry

            def _spy_record_cancel(*, seconds: float, device: str | None = None, **kw):
                rec_calls_cancel.append((float(seconds), str(device or "")))
                return orig_record(seconds=seconds, device=device, **kw)

            def _cancel_mid_eval(_tpl_dir: Path, **_kw):
                import time
                time.sleep(0.03)
                raise Cancelled("cancelled mid-auto-eval")

            with (
                patch.object(tools, "_run_custom_trainer_script", return_value=fake_train_out),
                patch.object(store_obj, "verify", return_value={"manifest": dict(fake_manifest)}),
                patch.object(tools, "_evaluate_probe_template", side_effect=_cancel_mid_eval),
                patch.object(tools, "_record_model_telemetry", side_effect=_spy_record_cancel),
                self.assertRaises(Cancelled),
            ):
                tools.train_standalone_model("cancel_m", "custom_torch", "train_cancel.py")

            self.assertEqual(len(rec_calls_cancel), 1)
            self.assertGreater(rec_calls_cancel[0][0], 0.0)
            self.assertGreater(tools._model_tool_seconds_total, 0.0)

            # 2) Normal successful run (distinct config to avoid dedup): _record_model_telemetry runs EXACTLY ONCE!
            rec_calls_ok: list[tuple[float, str]] = []

            def _spy_record_ok(*, seconds: float, device: str | None = None, **kw):
                rec_calls_ok.append((float(seconds), str(device or "")))
                return orig_record(seconds=seconds, device=device, **kw)

            with (
                patch.object(tools, "_run_custom_trainer_script", return_value=fake_train_out),
                patch.object(store_obj, "verify", return_value={"manifest": dict(fake_manifest)}),
                patch.object(store_obj, "update_metrics", return_value=dict(fake_manifest)),
                patch.object(
                    tools,
                    "_evaluate_probe_template",
                    return_value={"status": "ok", "mean": 0.25, "pre_mean": 0.24, "blend_uq_gain": 0.02},
                ),
                patch.object(tools, "_record_model_telemetry", side_effect=_spy_record_ok),
            ):
                res_ok = tools.train_standalone_model(
                    "ok_m", "custom_torch", "train_cancel.py", config={"seed": 7}
                )
            self.assertEqual(res_ok["artifact_digest"], fake_dig)
            self.assertEqual(len(rec_calls_ok), 1)


if __name__ == "__main__":
    unittest.main()
