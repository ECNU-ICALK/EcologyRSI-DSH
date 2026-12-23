"""v26 WS-3 Evolver Screening, collect(), Drafts, Runtime/Complexity Caps & Mode B Alignment Tests."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes import sandbox as sbx
from ecogym.episodes.judge import Limits, judge_program
from ecogym.episodes.mcp import ToolError
from ecogym.episodes.models import ArtifactStore, ModelToolsConfig, ModelToolsContext
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.workspace import LOCAL_STAGE, SCORED_STAGE
from ecogym.evaluation.harness import Bench
from ecogym.evolution import discovery, evolver
from ecogym.evolution.evolver import (
    DRAFT_BASE_PREFIX,
    FAST_SCREEN_PROBE_SAMPLE_SIZE,
    FINALIZE_RESERVE_SECONDS,
    SCREEN_VARIANT_TIMEOUT_FAST_SECONDS,
    SCREEN_VARIANT_TIMEOUT_FULL_SECONDS,
    STRONG_START_FLOOR,
    TEMPLATE_ABSOLUTE_HARD_MAX_LINES,
    TEMPLATE_ABSOLUTE_WARN_LINES,
    TEMPLATE_MONOLITH_HARD_MAX_LINES,
    TEMPLATE_TOTAL_HARD_MAX_LINES,
    TRAIN_MIN_EXECUTION_SECONDS,
    EvolverSettings,
    EvolverTools,
    _build_convex_blend_probe_template,
    _collect_reviewed_contrast_pairs,
    _load_drafts_from_inputs,
    _project_hidden_runtime,
    _resolve_probe_gate_incumbent,
    _target_stem_hardcoding_problems_in_template,
    _template_monolith_check,
    run_evolver,
)
from ecogym.harness import Harness, normalize
from ecogym.harness import resolve as resolve_harness
from ecogym.harness import store as store_harness
from ecogym.kernel import clock
from ecogym.task.spec import Target
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_task


def _fake_runtime(root: Path) -> Runtime:
    return Runtime(
        python=Path(sys.executable),
        python_roots=(root / "fake_site",),
        node_root=None,
        dsh=None,
        links=(),
        dsh_root=None,
        model_python=Path(sys.executable),
        model_python_roots=(root / "fake_site",),
    )


def _make_harness(
    root: Path,
    *,
    name: str = "seed",
    predictor_code: str | None = None,
    instructions: str = "# Instructions\nFollow evidence.\n",
    extra_template_files: dict[str, str] | None = None,
    lessons: str | None = None,
) -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "{name} summary"\n[agent]\nmodel = "deepseek-chat"\n',
        encoding="utf-8",
    )
    (root / "instructions.md").write_text(instructions, encoding="utf-8")
    (root / "template").mkdir(exist_ok=True)
    if predictor_code is None:
        predictor_code = (
            "class Predictor:\n"
            "    def __init__(self, spec):\n"
            "        self.spec = spec\n"
            "    def fit(self, history, future=None):\n"
            "        return None\n"
            "    def forecast(self, history, future=None):\n"
            "        out = {}\n"
            "        for t in self.spec['targets']:\n"
            "            v = float(history[t].dropna().iloc[-1])\n"
            "            out[t] = [v for _ in self.spec['horizons']]\n"
            "        return out\n"
        )
    (root / "template" / "predictor.py").write_text(predictor_code, encoding="utf-8")
    for rel, content in (extra_template_files or {}).items():
        p = root / "template" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    if lessons is not None:
        (root / "memory").mkdir(exist_ok=True)
        (root / "memory" / "lessons.md").write_text(lessons, encoding="utf-8")
    return normalize(root, name=name, parent="", author="test")


def _make_action_bench(
    *,
    task_id: str = "g1@1",
    dataset: str = "g1",
    days: int = 35,
    seed_val: int = 7,
    with_probes: bool = True,
    with_diagnostics: bool = False,
) -> Bench:
    n = days * 24
    rng = np.random.default_rng(seed_val)
    hours = np.arange(1_000_000, 1_000_000 + n, dtype=np.int64)
    x_act = rng.uniform(0.0, 2.0, size=n).astype(np.float64)
    y_main = (
        10.0 + 0.5 * np.sin(np.arange(n) * 2.0 * np.pi / 24.0) - 0.8 * x_act + rng.normal(0.0, 0.2, size=n)
    ).astype(np.float64)
    frame = Frame.build(
        dataset,
        "1h",
        [("A", hours, {"y_main": y_main, "x_act": x_act})],
        {"y_main": ColumnSpec("y_main", "state", "u"), "x_act": ColumnSpec("x_act", "action", "u")},
    )
    probes = (
        (
            {
                "name": "act_lowers_y",
                "column": "x_act",
                "target": "y_main",
                "delta": 1.0,
                "expected_sign": -1,
                "horizons": (1,),
                "min_compliance": 0.75,
            },
        )
        if with_probes
        else ()
    )
    diagnostics = (
        (
            {
                "name": "y_nonneg",
                "kind": "nonnegative",
                "target": "y_main",
                "tol": 0.0,
            },
        )
        if with_diagnostics
        else ()
    )
    task = synthetic_task(
        id=task_id,
        dataset=dataset,
        targets=(Target("y_main", 1.0, lo=0.0, hi=30.0),),
        horizons=(1, 6),
        exogenous_roles=("action",),
        known_future_roles=("action",),
        probes=probes,
        diagnostics=diagnostics,
    )
    return synthetic_bench(task=task, frame=frame)


def _make_tools(
    root: Path,
    *,
    benches: list[Bench],
    incumbent: Harness | None = None,
    names: tuple[str, ...] = ("a", "b"),
    suite_gates: SuiteGates | None = None,
    archived: dict[str, Harness] | None = None,
    events_out: list[tuple[str, dict]] | None = None,
    model_context: ModelToolsContext | None = None,
    deadline_seconds: float = 1800.0,
    workers: int = 4,
    **extra: object,
) -> EvolverTools:
    inc = incumbent or _make_harness(root / "inc", name="seed")
    work = root / "work"
    work.mkdir(parents=True, exist_ok=True)
    for n in names:
        cand_dir = work / "candidates" / n
        if not cand_dir.exists():
            _make_harness(
                cand_dir,
                name=n,
                predictor_code=(inc.root / "template" / "predictor.py").read_text(encoding="utf-8"),
                instructions=(inc.root / "instructions.md").read_text(encoding="utf-8"),
            )
    if archived:
        for lbl, h in archived.items():
            arch_dst = work / "archive" / lbl
            if not arch_dst.exists():
                _make_harness(
                    arch_dst,
                    name=lbl,
                    predictor_code=(h.root / "template" / "predictor.py").read_text(encoding="utf-8"),
                    instructions=(h.root / "instructions.md").read_text(encoding="utf-8"),
                )
    ev_list = events_out if events_out is not None else []
    return EvolverTools(
        root=root,
        incumbent=inc,
        names=names,
        tag="g1",
        smoke=benches[0],
        others=tuple(benches[1:]),
        runtime=_fake_runtime(root),
        limits=Limits(),
        forbidden=(),
        deadline=clock.now() + deadline_seconds,
        usage=dict,
        event=lambda kind, body: ev_list.append((kind, dict(body))),
        generation=1,
        workers=workers,
        suite_gates=suite_gates,
        archived=archived or {},
        model_context=model_context,
        **extra,
    )


def _patch_candidate(work: Path, name: str, tag: str, *, proposal: bool = True) -> None:
    pred = work / "candidates" / name / "template" / "predictor.py"
    pred.write_text(pred.read_text(encoding="utf-8") + f"\n# edit_{tag}\n", encoding="utf-8")
    if proposal:
        prop_dir = work / "proposals"
        prop_dir.mkdir(parents=True, exist_ok=True)
        (prop_dir / f"{name}.md").write_text(
            f"---\nbase: incumbent\nmechanism_tags: [tag_{tag}]\n"
            f"edit_scope: template\nexpected_direction: up\n---\nHypothesis for {tag}.\n",
            encoding="utf-8",
        )


def _ok_report(
    score: float,
    *,
    probes: dict | None = None,
    diagnostics: dict | None = None,
    fit_seconds: float = 0.2,
    seconds: float = 0.5,
    origins: int = 40,
    forecast_digest: str = "fd_ok",
    extra: dict | None = None,
) -> dict:
    rep: dict = {
        "status": "ok",
        "score": score,
        "coverage": 1.0,
        "origins": origins,
        "fit_seconds": fit_seconds,
        "seconds": seconds,
        "errors": [],
        "stderr": "",
        "cells": [{"cell": "y_main@1", "skill": score, "eligible": origins}],
        "forecast_digest": forecast_digest,
    }
    if probes is not None:
        rep["probes"] = probes
    if diagnostics is not None:
        rep["diagnostics"] = diagnostics
    if extra:
        rep.update(extra)
    return rep


# ============================================================================
# Pillar 1: Unified Gates, _inspect, collect() & Screening-vs-Outer Consistency
# ============================================================================


class TestV26Pillar1UnifiedGatesAndCollect(unittest.TestCase):
    def test_01_strong_vs_weak_vs_bootstrap_probe_alignment_and_group_collapse_guard(self) -> None:
        b1 = _make_action_bench(task_id="g1@1", dataset="g1", seed_val=11)
        b2 = _make_action_bench(task_id="g2@1", dataset="g2", seed_val=12)
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        inc_reports = {
            b1.task.id: _ok_report(
                0.0,
                probes={"probe_status": "failed", "probe_pass_rate": 0.0, "probe_passed": False, "sample_size": 32},
                forecast_digest="fd_inc_1",
            ),
            b2.task.id: _ok_report(
                0.0,
                probes={"probe_status": "failed", "probe_pass_rate": 0.0, "probe_passed": False, "sample_size": 32},
                forecast_digest="fd_inc_2",
            ),
        }
        ref_probes = {tid: rep["probes"] for tid, rep in inc_reports.items()}

        # Strong candidate (>= STRONG_START_FLOOR=0.15) on naive seed aligns to max(0.70, outer_target - 0.02):
        # outer_target(ep=0.85) = 0.83 -> screen aligned target = 0.81
        eff_p_s, eff_r_s = _resolve_probe_gate_incumbent(
            ref_probes,
            gates,
            0.85,
            ref_reports=inc_reports,
            fast_track=False,
            cand_mean_score=STRONG_START_FLOOR + 0.05,
            bootstrap_mode=False,
        )
        self.assertIsNone(eff_p_s)
        self.assertAlmostEqual(eff_r_s or 0.0, 0.81, places=4)

        # Weak candidate (< 0.15) preserves soft min_rate transition (0.70)
        eff_p_w, eff_r_w = _resolve_probe_gate_incumbent(
            ref_probes,
            gates,
            0.85,
            ref_reports=inc_reports,
            fast_track=False,
            cand_mean_score=0.10,
            bootstrap_mode=False,
        )
        self.assertIsNone(eff_p_w)
        self.assertAlmostEqual(eff_r_w or 0.0, 0.70, places=4)

        # Bootstrap mode keeps soft transition even when score >= 0.15
        _, eff_r_boot = _resolve_probe_gate_incumbent(
            ref_probes,
            gates,
            0.85,
            ref_reports=inc_reports,
            fast_track=False,
            cand_mean_score=0.25,
            bootstrap_mode=True,
        )
        self.assertAlmostEqual(eff_r_boot or 0.0, 0.70, places=4)

        # Active-control 0.0% task collapse guard on multi-group suite blocks even when aggregate is 0.50/0.75:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(
                root / "collapse",
                benches=[b1, b2],
                suite_gates=gates,
                incumbent_episode_probe_rate=0.85,
                names=("a",),
            )
            _patch_candidate(tools.work, "a", "zero_active_group")
            cand_collapse = {
                b1.task.id: _ok_report(
                    0.22,
                    probes={
                        "probe_status": "ok",
                        "probe_pass_rate": 1.0,
                        "probe_passed": True,
                        "active_control_total": 2,
                        "active_control_passed": 2,
                        "active_control_pass_rate": 1.0,
                        "sample_size": 32,
                    },
                    forecast_digest="fd_c1",
                ),
                b2.task.id: _ok_report(
                    0.22,
                    probes={
                        "probe_status": "failed",
                        "probe_pass_rate": 0.65,
                        "probe_passed": False,
                        "active_control_total": 2,
                        "active_control_passed": 0,
                        "active_control_pass_rate": 0.0,
                        "failed_probes": ["act_lowers_y"],
                        "sample_size": 32,
                    },
                    forecast_digest="fd_c2",
                ),
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reports),
                patch.object(tools, "_judge_template", return_value=cand_collapse),
            ):
                chk = tools.check_candidate("a")
            self.assertFalse(chk["ok"])
            self.assertTrue(
                any("反事实物理单调性探针门控未通过" in p for p in chk["problems"]),
                chk["problems"],
            )

    def test_02_preexisting_diag_hard_block_no_silent_downgrade(self) -> None:
        bench = _make_action_bench(task_id="diag@1", dataset="g_diag", with_probes=False, with_diagnostics=True)
        gates = SuiteGates(max_diagnostic_violation_rate=0.05)
        inc_rep = {
            bench.task.id: _ok_report(
                0.12,
                diagnostics={"diagnostic_status": "failed", "violation_rate": 0.12, "passed": False},
                forecast_digest="fd_inc_d",
            )
        }
        # Candidate is slightly better than incumbent (0.10 < 0.12), yet STILL > cap 0.05 -> MUST HARD-BLOCK!
        cand_rep = {
            bench.task.id: _ok_report(
                0.20,
                diagnostics={"diagnostic_status": "failed", "violation_rate": 0.10, "passed": False},
                forecast_digest="fd_cand_d",
            )
        }
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(Path(tmp), benches=[bench], suite_gates=gates, names=("a",))
            _patch_candidate(tools.work, "a", "preexisting_diag")
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep),
            ):
                chk = tools.check_candidate("a")
            self.assertFalse(chk["ok"], "preexisting_diag > cap must never be silently downgraded to warning")
            self.assertTrue(any("诊断" in p for p in chk["problems"]), chk["problems"])

    def test_03_local_smoke_degraded_rollback_and_collect_zero_orphan_store(self) -> None:
        b1 = _make_action_bench(task_id="rb1@1", dataset="g_rb1", with_probes=False, seed_val=71)
        b2 = _make_action_bench(task_id="rb2@1", dataset="g_rb2", with_probes=False, seed_val=72)
        inc_rep = {
            b1.task.id: _ok_report(0.25, forecast_digest="fd_inc_rb1"),
            b2.task.id: _ok_report(0.25, forecast_digest="fd_inc_rb2"),
        }
        good_rep = {
            b1.task.id: _ok_report(0.32, forecast_digest="fd_good_rb1"),
            b2.task.id: _ok_report(0.32, forecast_digest="fd_good_rb2"),
        }
        bad_rep = {
            b1.task.id: _ok_report(0.20, forecast_digest="fd_bad_rb1"),
            b2.task.id: _ok_report(0.20, forecast_digest="fd_bad_rb2"),
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[b1, b2], names=("a", "b"))
            _patch_candidate(tools.work, "a", "good_v1")

            # Step 1: candidate a passes check_candidate -> validated/a snapshot saved
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=good_rep),
            ):
                chk_ok = tools.check_candidate("a")
            self.assertTrue(chk_ok["ok"], chk_ok.get("problems"))
            self.assertTrue((tools.root / "validated" / "a" / "template" / "predictor.py").is_file())

            # Step 2: late edit degrades a (triggers local_smoke_degraded) while b is unchecked twin of degraded/good
            _patch_candidate(tools.work, "a", "late_clobber_degraded")
            # Make candidate b a duplicate twin of candidate a's validated version
            good_pred = (tools.root / "validated" / "a" / "template" / "predictor.py").read_text(encoding="utf-8")
            (tools.work / "candidates" / "b" / "template" / "predictor.py").write_text(good_pred, encoding="utf-8")
            (tools.work / "proposals" / "b.md").write_text("---\nbase: incumbent\n---\nTwin.\n", encoding="utf-8")

            stored_names: list[str] = []
            orig_store = store_harness

            def spy_store(h: Harness) -> Harness:
                stored_names.append(h.name)
                return orig_store(h)

            def fake_judge(tpl_dir: Path, *_a, **_kw):
                src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                if "late_clobber_degraded" in src:
                    return bad_rep
                return good_rep

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", side_effect=fake_judge),
                patch("ecogym.evolution.evolver.store", side_effect=spy_store),
            ):
                # check_candidate rejects late degraded edit with local_smoke_degraded
                chk_bad = tools.check_candidate("a")
                self.assertFalse(chk_bad["ok"])
                self.assertTrue(chk_bad["smoke"].get("local_smoke_degraded"))

                # collect() MUST roll back a to validated/a, reject twin b BEFORE calling store()!
                collected = tools.collect()

            by_name = {item["name"]: item for item in collected}
            self.assertTrue(by_name["a"]["ok"], by_name["a"].get("problems"))
            self.assertTrue(by_name["a"].get("restored_snapshot"))
            self.assertFalse(by_name["b"]["ok"])
            self.assertEqual(by_name["b"]["status"], "duplicate")
            # CRITICAL: store() was ONLY called for the 1 surviving candidate (zero orphaned harnesses for b!)
            self.assertEqual(len(stored_names), 1)
            self.assertIn("g1", stored_names[0])
            # Defect #4 regression: higher-scoring duplicate twin b (0.32) must NEVER enter drafts/ or overwrite a!
            self.assertNotIn("quarantined_draft", by_name["b"])
            self.assertTrue(all(d.get("candidate_name") != "b" for d in tools.drafts.values()))
            if tools.best_draft() is not None:
                self.assertEqual(tools.best_draft()["candidate_name"], "a")

    def test_04_reconcile_base_pure_on_failure_and_cache_cleanup_on_post_inspect_reject(self) -> None:
        bench = _make_action_bench(task_id="pure@1", dataset="g_p", with_probes=False)
        inc_rep = {bench.task.id: _ok_report(0.10, forecast_digest="fd_inc_p")}
        good_rep = {bench.task.id: _ok_report(0.25, forecast_digest="fd_good_p")}
        fail_rep = {
            bench.task.id: {
                "status": "failed",
                "score": None,
                "coverage": 0.0,
                "fit_seconds": 0.1,
                "seconds": 0.2,
                "errors": ["RuntimeError: boom"],
                "stderr": "",
                "cells": [],
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arch_h = _make_harness(root / "arch_g0a", name="g0a", predictor_code="# arch_g0a\nclass Predictor: pass\n")
            tools = _make_tools(root / "evo", benches=[bench], archived={"g0a": arch_h}, names=("a", "b"))
            orig_base_a = tools.bases.get("a")

            # Put candidate a with base: g0a in proposal, but failing template -> self.bases["a"] MUST NOT mutate!
            _patch_candidate(tools.work, "a", "fail_reconcile", proposal=False)
            (tools.work / "proposals").mkdir(exist_ok=True)
            (tools.work / "proposals" / "a.md").write_text("---\nbase: g0a\n---\nTry g0a.\n", encoding="utf-8")
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=fail_rep),
            ):
                chk_fail = tools.check_candidate("a")
            self.assertFalse(chk_fail["ok"])
            self.assertEqual(tools.bases.get("a"), orig_base_a)

            # Now test post-inspect rejection (twin duplicate) cleans up _checked_template_digests and _edits
            _patch_candidate(tools.work, "a", "shared_twin")
            shared_src = (tools.work / "candidates" / "a" / "template" / "predictor.py").read_text(encoding="utf-8")
            (tools.work / "candidates" / "b" / "template" / "predictor.py").write_text(shared_src, encoding="utf-8")
            (tools.work / "proposals" / "b.md").write_text("---\nbase: incumbent\n---\nTwin b.\n", encoding="utf-8")
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=good_rep),
            ):
                chk_a = tools.check_candidate("a")
                chk_b = tools.check_candidate("b")
            self.assertTrue(chk_a["ok"])
            self.assertFalse(chk_b["ok"])
            self.assertEqual(chk_b["status"], "duplicate")
            self.assertNotIn("b", tools._checked_template_digests)
            self.assertNotIn("b", tools._edits)

    def test_05_dead_end_soft_exempt_contrast_pairs_and_hardcoding_hardening(self) -> None:
        bench = _make_action_bench(task_id="de@1", dataset="g_de", with_probes=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _make_tools(root, benches=[bench], names=("a",))

            # 1-line memory/lessons.md edit MUST NOT bypass dead-end hard block!
            de_item = {"label": "g0_dead", "digest": "d_dead", "lines": {"template/predictor.py:x = 1"}}
            lessons_only_mine = {
                "memory/lessons.md:one line lesson",
                "template/predictor.py:x = 1",
            }
            self.assertIsNone(
                tools._dead_end_soft_exempt_reason("a", de_item, lessons_only_mine, template_changed=True)
            )

            # Substantial instructions.md edit (>=3 added lines) DOES return soft exempt reason
            instr_mine = {
                "instructions.md:line 1",
                "instructions.md:line 2",
                "instructions.md:line 3",
                "instructions.md:line 4",
                "template/predictor.py:x = 1",
            }
            exempt = tools._dead_end_soft_exempt_reason("a", de_item, instr_mine, template_changed=True)
            self.assertIsNotNone(exempt)
            self.assertIn("工作流", exempt or "")

            # _collect_reviewed_contrast_pairs: line-scoped, NO Cartesian cross-product!
            view = {
                "notes": [
                    {"kind": "finding", "text": "Reviewed ep-1a vs ep-1b on fold 1.\nAlso ep-2a vs ep-2b separately."}
                ],
                "rounds": [],
            }
            pairs = _collect_reviewed_contrast_pairs(view)
            self.assertIn(frozenset({"ep-1a", "ep-1b"}), pairs)
            self.assertIn(frozenset({"ep-2a", "ep-2b"}), pairs)
            self.assertNotIn(frozenset({"ep-1a", "ep-2b"}), pairs)
            self.assertNotIn(frozenset({"ep-1b", "ep-2a"}), pairs)

            # Hardened _target_stem_hardcoding_problems_in_template: JSON file + 2-target hardcoding
            t_spec = synthetic_task(
                id="multi_t@1",
                dataset="g_mt",
                targets=(Target("alpha_flux", 0.5), Target("beta_storage", 0.5)),
                horizons=(1,),
            )
            tpl_json = root / "tpl_json"
            tpl_json.mkdir()
            (tpl_json / "predictor.py").write_text("class Predictor: pass\n", encoding="utf-8")
            (tpl_json / "config.json").write_text(
                json.dumps({"alpha_flux": 0.1, "beta_storage": 0.2}),
                encoding="utf-8",
            )
            probs_json = _target_stem_hardcoding_problems_in_template(tpl_json, [t_spec])
            self.assertTrue(probs_json, "Expected JSON target-stem hardcoding to be caught")


# ============================================================================
# Pillar 2: screen_templates(scope="fast"), .best_screened/, ecotk Sync Hint
# ============================================================================


class TestV26Pillar2FastScreenBestSnapshotAndEcotkHint(unittest.TestCase):
    def test_06_fast_screen_always_16_probes_1_per_group_wave_timeout_and_ledger_fields(self) -> None:
        # 8-task suite (4 groups x [base, OOD]) -> _fast_benches returns 4 (1/group, prioritizing deficit/OOD)
        benches_8 = []
        for g in range(1, 5):
            benches_8.append(_make_action_bench(task_id=f"grp{g}@1", dataset=f"grp{g}", seed_val=30 + g))
            benches_8.append(_make_action_bench(task_id=f"grp{g}@1:OOD", dataset=f"grp{g}", seed_val=40 + g))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            events: list[tuple[str, dict]] = []
            tools8 = _make_tools(
                root / "evo8",
                benches=benches_8,
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70),
                events_out=events,
                workers=4,
            )
            fast_ids = [b.task.id for b in tools8._fast_benches()]
            self.assertEqual(len(fast_ids), 4)
            for g in range(1, 5):
                self.assertIn(f"grp{g}@1:OOD", fast_ids)

            # 4-task full-coverage suite: scope="fast" STILL uses FAST_SCREEN_PROBE_SAMPLE_SIZE (16), never 32!
            benches_4 = benches_8[:4]
            events4: list[tuple[str, dict]] = []
            tools4 = _make_tools(
                root / "evo4",
                benches=benches_4,
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70),
                events_out=events4,
                workers=2,  # 4 tasks / 2 task_workers -> 2 waves!
            )
            self.assertEqual(len(tools4._fast_benches()), 4)
            vdir = tools4.work / "variants" / "v_fast"
            vdir.mkdir(parents=True)
            (vdir / "predictor.py").write_text("# v_fast\nclass Predictor: pass\n", encoding="utf-8")

            seen_probe_sizes: list[int] = []
            seen_timeouts: list[float] = []

            def fake_screen_one(name, ref, **kw):
                seen_probe_sizes.append(int(kw["probe_sample_size"]))
                seen_timeouts.append(float(kw["variant_timeout_seconds"]))
                return (
                    {
                        "name": name,
                        "status": "failed",
                        "timed_out": True,
                        "variant_timeout_seconds": float(kw["variant_timeout_seconds"]),
                        "failed_tasks": [{"task": "grp1@1", "status": "budget_capped", "coverage": 0.0}],
                        "problem": "timeout",
                    },
                    "dig_fast_v1",
                )

            inc_with_probes = {
                b.task.id: _ok_report(
                    0.1,
                    probes={"probe_status": "ok", "probe_pass_rate": 0.85, "probe_passed": True, "sample_size": 16},
                )
                for b in benches_4
            }
            with (
                patch.object(tools4, "incumbent_smoke", return_value=inc_with_probes),
                patch.object(tools4, "_screen_one", side_effect=fake_screen_one),
            ):
                tools4.screen_templates(["v_fast"], scope="fast")

            self.assertEqual(seen_probe_sizes, [FAST_SCREEN_PROBE_SAMPLE_SIZE])
            # Multi-task full coverage uses FULL timeout baseline scaled by 0.75 * 2 waves = 1.5x (capped at 1.5x FULL)
            expected_timeout = round(
                min(
                    SCREEN_VARIANT_TIMEOUT_FULL_SECONDS * 1.5,
                    SCREEN_VARIANT_TIMEOUT_FULL_SECONDS * max(1.0, 0.75 * 2),
                ),
                1,
            )
            self.assertAlmostEqual(seen_timeouts[0], expected_timeout, places=1)
            # Check evolver_screen ledger event carries timed_out, variant_timeout_seconds & failed_tasks
            scr_events = [body for kind, body in events4 if kind == "evolver_screen"]
            self.assertTrue(scr_events)
            ev0 = scr_events[-1]
            self.assertEqual(ev0.get("timed_out_variants"), ["v_fast"])
            self.assertTrue(ev0["variants"][0]["timed_out"])
            self.assertEqual(ev0["variants"][0]["failed_tasks"][0]["task"], "grp1@1")
            self.assertGreater(ev0["variants"][0]["variant_timeout_seconds"], SCREEN_VARIANT_TIMEOUT_FAST_SECONDS)

    def test_07_best_screened_auto_snapshot_and_ecotk_missing_hint(self) -> None:
        bench = _make_action_bench(task_id="bs@1", dataset="g_bs", with_probes=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(
                root / "inc",
                name="inc",
                extra_template_files={"ecotk/features.py": "def build(): return 1\n"},
            )
            tools = _make_tools(root / "evo", benches=[bench], incumbent=inc, names=("a",))

            # Variant 1: passing full-coverage variant -> auto-snapshotted to work/.best_screened/
            v_good = tools.work / "variants" / "v_good"
            v_good.mkdir(parents=True)
            (v_good / "predictor.py").write_text("# v_good_best\nclass Predictor: pass\n", encoding="utf-8")

            # Variant 2: missing ecotk/ dir and raises ModuleNotFoundError for ecotk.features
            v_no_ecotk = tools.work / "variants" / "v_no_ecotk"
            v_no_ecotk.mkdir(parents=True)
            (v_no_ecotk / "predictor.py").write_text(
                "from ecotk.features import build\nclass Predictor: pass\n", encoding="utf-8"
            )

            inc_rep = {bench.task.id: _ok_report(0.10, forecast_digest="fd_inc_bs")}

            def fake_judge(tpl_dir: Path, *_a, **_kw):
                src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                if "v_good_best" in src:
                    return {bench.task.id: _ok_report(0.30, forecast_digest="fd_vgood")}
                return {
                    bench.task.id: {
                        "status": "failed",
                        "score": None,
                        "coverage": 0.0,
                        "fit_seconds": 0.0,
                        "seconds": 0.1,
                        "errors": ["ModuleNotFoundError: No module named 'ecotk.features'"],
                        "stderr": "ModuleNotFoundError: No module named 'ecotk.features'",
                        "cells": [],
                    }
                }

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", side_effect=fake_judge),
            ):
                res = tools.screen_templates(["v_good", "v_no_ecotk"], scope="full")

            self.assertIn("best_screened", res)
            self.assertEqual(res["best_screened"]["variant"], "v_good")
            self.assertTrue((tools.work / ".best_screened" / "predictor.py").is_file())
            self.assertTrue((tools.work / ".best_screened" / ".best_screened_meta.json").is_file())
            self.assertIn(".best_screened/", res.get("note") or "")

            by_name = {item["name"]: item for item in res["variants"]}
            self.assertIn("ecotk_sync_hint", by_name["v_no_ecotk"])
            self.assertIn("ecotk", by_name["v_no_ecotk"]["ecotk_sync_hint"])


# ============================================================================
# Pillar 3: Quarantined Drafts, Projected Hidden Runtime, Complexity & Clamping
# ============================================================================


class TestV26Pillar3DraftsRuntimeComplexityAndClamping(unittest.TestCase):
    def test_08_quarantined_draft_persistence_reset_and_non_adoptable_guard(self) -> None:
        bench = _make_action_bench(task_id="dr@1", dataset="g_dr", with_probes=True)
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        inc_rep = {
            bench.task.id: _ok_report(
                0.0,
                probes={"probe_status": "failed", "probe_pass_rate": 0.0, "probe_passed": False, "sample_size": 32},
                forecast_digest="fd_inc_dr",
            )
        }
        near_miss_rep = {
            bench.task.id: _ok_report(
                0.24,
                probes={
                    "probe_status": "failed",
                    "probe_pass_rate": 0.30,
                    "probe_passed": False,
                    "failed_probes": ["act_lowers_y"],
                    "sample_size": 32,
                },
                forecast_digest="fd_nm_dr",
            )
        }
        fixed_rep = {
            bench.task.id: _ok_report(
                0.26,
                probes={"probe_status": "ok", "probe_pass_rate": 1.0, "probe_passed": True, "sample_size": 32},
                forecast_digest="fd_fix_dr",
            )
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drafts_dir = root / "shared_drafts"
            tools1 = _make_tools(
                root / "s1",
                benches=[bench],
                suite_gates=gates,
                names=("a",),
                drafts_dir=drafts_dir,
                run_id="evo:run_A",
            )
            _patch_candidate(tools1.work, "a", "near_miss_body")
            with (
                patch.object(tools1, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools1, "_judge_template", return_value=near_miss_rep),
            ):
                chk1 = tools1.check_candidate("a")
            self.assertFalse(chk1["ok"])
            draft = tools1.best_draft()
            self.assertIsNotNone(draft)
            assert draft is not None
            self.assertTrue(draft["quarantined"])
            self.assertFalse(draft["adoptable"])
            self.assertEqual(draft.get("run_id"), "evo:run_A")
            self.assertTrue(draft["label"].startswith(DRAFT_BASE_PREFIX))
            self.assertTrue(Path(draft["template_dir"], "predictor.py").is_file())
            self.assertTrue(draft["blockers"])

            # Cross-run isolation (#63): an unrelated run_id MUST NOT ingest evo:run_A's draft
            tools_other = _make_tools(
                root / "s_other",
                benches=[bench],
                suite_gates=gates,
                names=("a",),
                drafts_dir=drafts_dir,
                run_id="evo:run_B",
            )
            self.assertEqual(tools_other.drafts, {})

            # Defect #3 regression: WS-2 structured evolver_note {"kind": "cold_start_draft", "cold_start_draft": rec}
            ws2_note_view = {
                "notes": [
                    {
                        "kind": "cold_start_draft",
                        "text": "Quarantined near-miss draft summary",
                        "cold_start_draft": draft,
                    }
                ]
            }
            loaded_from_ws2 = _load_drafts_from_inputs(view=ws2_note_view, run_id="evo:run_A")
            self.assertIn(draft["label"], loaded_from_ws2)
            self.assertEqual(_load_drafts_from_inputs(view=ws2_note_view, run_id="evo:run_B"), {})

            # Same-run next session loads the quarantined draft and supports reset_candidate(..., base="draft:<id>")
            tools2 = _make_tools(
                root / "s2",
                benches=[bench],
                suite_gates=gates,
                names=("a",),
                drafts={draft["label"]: draft},
                drafts_dir=drafts_dir,
                run_id="evo:run_A",
            )
            rst = tools2.reset_candidate("a", draft["label"], scope="template")
            self.assertTrue(rst.get("reset"))
            self.assertTrue(rst.get("quarantined_draft"))
            pred_a_txt = (tools2.work / "candidates" / "a" / "template" / "predictor.py").read_text()
            self.assertIn("near_miss_body", pred_a_txt)

            # Unedited draft MUST NOT be adoptable/pass check_candidate directly!
            (tools2.work / "proposals").mkdir(exist_ok=True)
            (tools2.work / "proposals" / "a.md").write_text("---\nbase: incumbent\n---\nUnedited.\n", encoding="utf-8")
            with (
                patch.object(tools2, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools2, "_judge_template", return_value=fixed_rep),
            ):
                chk_unedited = tools2.check_candidate("a")
            self.assertFalse(chk_unedited["ok"])

            # After editing to fix blocker, check_candidate succeeds!
            _patch_candidate(tools2.work, "a", "repaired_probe")
            with (
                patch.object(tools2, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools2, "_judge_template", return_value=fixed_rep),
            ):
                chk_fixed = tools2.check_candidate("a")
            self.assertTrue(chk_fixed["ok"], chk_fixed.get("problems"))

    def test_09_projected_hidden_runtime_and_ipc_cap_gate(self) -> None:
        # Build a bench whose scored stage has many more origins than local stage
        bench = _make_action_bench(task_id="rt@1", dataset="g_rt", days=45, with_probes=False)
        n_hidden = int(bench.stage(SCORED_STAGE).size)
        self.assertGreater(n_hidden, 60)
        limits = Limits(total_seconds=180.0, fit_seconds=60.0, forecast_seconds=10.0)

        # Case 1: Heavy per-origin runtime (53s local on 60 origins -> >200s on hidden) -> HARD BLOCKER
        slow_reports = {
            bench.task.id: _ok_report(
                0.22,
                fit_seconds=5.0,
                seconds=53.0,
                origins=60,
                extra={"median_ms_per_origin": 800.0},
            )
        }
        proj_slow = _project_hidden_runtime(slow_reports, [bench], limits=limits, mode_b=False)
        self.assertTrue(proj_slow["blockers"], proj_slow)
        self.assertGreater(proj_slow["worst_projected_hidden_seconds"], limits.total_seconds)

        # Case 2: Excessive IPC calls per origin (20 calls/origin in Mode B) -> HARD BLOCKER
        ipc_reports = {
            bench.task.id: _ok_report(
                0.22,
                fit_seconds=1.0,
                seconds=10.0,
                origins=60,
                extra={"model_cache_hits": 600, "model_cache_misses": 600},
            )
        }
        proj_ipc = _project_hidden_runtime(ipc_reports, [bench], limits=limits, mode_b=True)
        self.assertTrue(proj_ipc["blockers"], proj_ipc)
        self.assertGreater(proj_ipc["worst_ipc_calls_per_origin"], 12.0)

        # Wired into check_candidate: rejects slow_reports
        with tempfile.TemporaryDirectory() as tmp:
            tools = _make_tools(Path(tmp), benches=[bench], names=("a",))
            tools.limits = limits
            _patch_candidate(tools.work, "a", "slow_hidden")
            with (
                patch.object(tools, "incumbent_smoke", return_value={bench.task.id: _ok_report(0.10)}),
                patch.object(tools, "_judge_template", return_value=slow_reports),
            ):
                chk = tools.check_candidate("a")
            self.assertFalse(chk["ok"])
            self.assertTrue(any("隐藏期投影耗时硬拦截" in p for p in chk["problems"]), chk["problems"])

    def test_10_unconditional_complexity_cap_and_template_digest_blackbox_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1) 0 user ecotk helpers + > 550 lines -> hard block
            t_mono = root / "t_mono"
            t_mono.mkdir()
            (t_mono / "predictor.py").write_text(
                "\n".join(f"x_{i} = {i}" for i in range(TEMPLATE_MONOLITH_HARD_MAX_LINES + 20)),
                encoding="utf-8",
            )
            blk1, _ = _template_monolith_check(t_mono)
            self.assertIsNotNone(blk1)

            # 2) With user ecotk/helper.py + 700 lines predictor.py -> warning (>650L), not blocked
            t_warn = root / "t_warn"
            (t_warn / "ecotk").mkdir(parents=True)
            (t_warn / "ecotk" / "helper.py").write_text("def f(): return 1\n", encoding="utf-8")
            (t_warn / "predictor.py").write_text(
                "\n".join(f"x_{i} = {i}" for i in range(TEMPLATE_ABSOLUTE_WARN_LINES + 30)),
                encoding="utf-8",
            )
            blk2, warn2 = _template_monolith_check(t_warn)
            self.assertIsNone(blk2)
            self.assertIsNotNone(warn2)

            # 3) With user ecotk/helper.py + > 850 lines predictor.py -> UNCONDITIONAL hard block!
            t_hard = root / "t_hard"
            (t_hard / "ecotk").mkdir(parents=True)
            (t_hard / "ecotk" / "helper.py").write_text("def f(): return 1\n", encoding="utf-8")
            (t_hard / "predictor.py").write_text(
                "\n".join(f"x_{i} = {i}" for i in range(TEMPLATE_ABSOLUTE_HARD_MAX_LINES + 20)),
                encoding="utf-8",
            )
            blk3, _ = _template_monolith_check(t_hard)
            self.assertIsNotNone(blk3)

            # Defect #5 regression: when ref_template_dir has the SAME 870-line predictor.py and only ecotk/ changed,
            # calling _template_monolith_check(tpl_dir, ref_template_dir=ref_dir) WITHOUT ref_predictor_text
            # returns (None, None) cleanly (100% parity between screen_templates and _inspect)!
            t_hard_child = root / "t_hard_child"
            (t_hard_child / "ecotk").mkdir(parents=True)
            (t_hard_child / "ecotk" / "helper.py").write_text("def f(): return 2\n", encoding="utf-8")
            (t_hard_child / "predictor.py").write_text(
                (t_hard / "predictor.py").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            self.assertEqual(_template_monolith_check(t_hard_child, ref_template_dir=t_hard), (None, None))

            # 4) Total template LOC > 2200 across ecotk/*.py -> hard block!
            t_tot = root / "t_tot"
            (t_tot / "ecotk").mkdir(parents=True)
            (t_tot / "predictor.py").write_text("class Predictor: pass\n", encoding="utf-8")
            (t_tot / "ecotk" / "huge.py").write_text(
                "\n".join(f"y_{i} = {i}" for i in range(TEMPLATE_TOTAL_HARD_MAX_LINES + 50)),
                encoding="utf-8",
            )
            blk4, _ = _template_monolith_check(t_tot)
            self.assertIsNotNone(blk4)

            # 5) Runtime blackbox & future-sensitivity audit triggers when ONLY template/ecotk/helper.py changes!
            bench = _make_action_bench(task_id="aud@1", dataset="g_aud", with_probes=False)
            inc = _make_harness(
                root / "inc_aud",
                name="inc_aud",
                extra_template_files={"ecotk/helper.py": "VAL = 1\n"},
            )
            tools = _make_tools(root / "evo_aud", benches=[bench], incumbent=inc, names=("a",))
            # Copy ecotk/helper.py into candidate a and modify ONLY ecotk/helper.py (predictor.py unchanged!)
            cand_ecotk = tools.work / "candidates" / "a" / "template" / "ecotk"
            cand_ecotk.mkdir(exist_ok=True)
            (cand_ecotk / "helper.py").write_text("VAL = 2\n", encoding="utf-8")
            (tools.work / "proposals").mkdir(exist_ok=True)
            (tools.work / "proposals" / "a.md").write_text(
                "---\nbase: incumbent\n---\nHelper edit.\n", encoding="utf-8"
            )

            audit_called: list[bool] = []

            def spy_audit(*_a, **_kw):
                audit_called.append(True)
                return ([], [])

            inc_aud_rep = {bench.task.id: _ok_report(0.10, forecast_digest="fd_i")}
            cand_aud_rep = {bench.task.id: _ok_report(0.20, forecast_digest="fd_c")}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_aud_rep),
                patch.object(tools, "_judge_template", return_value=cand_aud_rep),
                patch.object(tools, "_run_cached_blackbox_integrity_audit", side_effect=spy_audit),
                patch.object(tools, "_get_cached_evals", return_value={bench.task.id: SimpleNamespace()}),
                patch("ecogym.evolution.evolver.multi_task_error_correlation", return_value=0.5),
                patch("ecogym.evolution.evolver.judge_program", evolver._REAL_JUDGE_PROGRAM),
            ):
                chk_aud = tools.check_candidate("a")
            self.assertTrue(chk_aud["ok"], chk_aud.get("problems"))
            self.assertTrue(audit_called, "Blackbox audit must run when only template/ecotk/*.py changed")

    def test_11_deadline_clamping_and_stagnant_fast_track_clean_slate_unlock(self) -> None:
        bench = _make_action_bench(task_id="dl@1", dataset="g_dl", with_probes=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = ArtifactStore(root / "arts")
            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_training_enabled=True,
                    model_train_seconds=600.0,
                    model_max_trains_per_gen=2,
                ),
                artifacts=arts,
            )
            # Remaining time < reserve + min_exec -> raises ToolError, 0 budget spent!
            tools_low = _make_tools(
                root / "low",
                benches=[bench],
                model_context=ctx,
                deadline_seconds=FINALIZE_RESERVE_SECONDS + TRAIN_MIN_EXECUTION_SECONDS - 10.0,
                names=("a",),
            )
            with self.assertRaises(ToolError):
                tools_low.train_standalone_model("late_art", "sequence_forecaster", "dlinear_revin")
            self.assertEqual(ctx.train_budget_remaining, 2)

            # Remaining time 220s -> clamped timeout is 220 - 120 = 100s (< 600s config)
            tools_mid = _make_tools(
                root / "mid",
                benches=[bench],
                model_context=ctx,
                deadline_seconds=FINALIZE_RESERVE_SECONDS + 100.0,
                names=("a",),
            )
            seen_timeouts: list[float] = []

            class FakeBroker:
                def train_standalone(self, **kw):
                    seen_timeouts.append(float(kw["timeout"]))
                    raise RuntimeError("stop_after_capture")

            with patch.object(ctx, "ensure_broker", return_value=FakeBroker()), self.assertRaises(ToolError):
                tools_mid.train_standalone_model("mid_art", "sequence_forecaster", "dlinear_revin")
            self.assertTrue(seen_timeouts)
            self.assertLessEqual(seen_timeouts[0], 105.0)
            self.assertGreaterEqual(seen_timeouts[0], TRAIN_MIN_EXECUTION_SECONDS)

            # Fast-track stagnation >= 2 unlocks Clean-Slate seeding in run_evolver
            h_seed = store_harness(
                _make_harness(root / "h_seed", name="seed", predictor_code="# seed\nclass Predictor: pass\n")
            )
            h_inc = store_harness(
                _make_harness(root / "h_inc", name="g1a", predictor_code="# inc\nclass Predictor: pass\n")
            )
            suite = SimpleNamespace(
                id="syn", train=[bench.task.id], digest="sd", gates=SuiteGates(), tasks=lambda _: [bench.task]
            )
            view = {
                "run_id": "evo:ft_unlock",
                "seed": {"digest": h_seed.digest, "name": "seed"},
                "config": {},
                "suite": {"train": [bench.task.id]},
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "incumbent": h_seed.digest,
                        "adopted": h_inc.digest,
                        "candidates": [
                            {"name": "g1a", "digest": h_inc.digest, "decision": {"promoted": True, "delta": 0.25}}
                        ],
                    },
                    {
                        "generation": 2,
                        "finished": True,
                        "incumbent": h_inc.digest,
                        "adopted": None,
                        "candidates": [
                            {"name": "g2a", "digest": "d_col1", "decision": {"promoted": False, "delta": -0.05}}
                        ],
                    },
                    {
                        "generation": 3,
                        "finished": True,
                        "incumbent": h_inc.digest,
                        "adopted": None,
                        "candidates": [
                            {"name": "g3a", "digest": "d_col2", "decision": {"promoted": False, "delta": -0.06}}
                        ],
                    },
                ],
                "notes": [],
                "adoptions": [{"generation": 1, "digest": h_inc.digest, "name": "g1a"}],
            }
            captured_bases: dict[str, str] = {}

            def cap_agent(*, root: Path, **kw):
                del kw
                pred_b_path = root / "work" / "candidates" / "b" / "template" / "predictor.py"
                captured_bases["cand_b_pred"] = pred_b_path.read_text(encoding="utf-8")
                return SimpleNamespace(status="finished", activity={}, to_dict=lambda: {"status": "finished"})

            def fake_resolve(d: str) -> Harness:
                if d == h_seed.digest:
                    return h_seed
                if d == h_inc.digest:
                    return h_inc
                return resolve_harness(d)

            with (
                patch("ecogym.evolution.evolver.run_agent", side_effect=cap_agent),
                patch("ecogym.evolution.evolver.make_gateway", return_value=SimpleNamespace(
                    has_deepseek=False, deadline=clock.now() + 600, token_budget=10000,
                    on_call=None, tool_call_timeout_ms=600000, usage=lambda: {},
                )),
                patch("ecogym.evolution.evolver.write_evidence", return_value={}),
                patch("ecogym.evolution.evolver._warm_incumbent_evals", return_value=({}, {}, False)),
                patch("ecogym.evolution.evolver.discover_runtime", return_value=_fake_runtime(root)),
                patch("ecogym.evolution.evolver.resolve", side_effect=fake_resolve),
                patch("ecogym.evolution.evolver.version_diversity", return_value={
                    "err_corr_vs_incumbent": {},
                    "all_collapsed_985": True,
                    "recent_collapsed_985": True,
                }),
            ):
                run_evolver(
                    run_id="evo:ft_unlock",
                    generation=4,
                    incumbent=h_inc,
                    suite=suite,
                    tasks=[bench.task],
                    benches={bench.task.id: bench},
                    view=view,
                    ledger_path=root / "l.sqlite3",
                    settings=EvolverSettings(candidates=2, minutes=10, tokens=10000, model="deepseek-chat"),
                    repeats=1,
                    episode_minutes=5,
                    episode_tokens=5000,
                    model="deepseek-chat",
                    limits=Limits(),
                    fast_track_note="Fast-track active",
                )
            # Slot b was seeded with clean-slate seed template despite fast_track_note because stagnant == 2!
            self.assertIn("# seed", captured_bases.get("cand_b_pred", ""))


# ============================================================================
# Pillar 4: Mode B Evolver Alignment
# ============================================================================


class TestV26Pillar4ModeBAlignment(unittest.TestCase):
    def test_12_probe_pretrained_unlocked_by_acquire_and_cold_start_resource_guard(self) -> None:
        bench = _make_action_bench(task_id="mb@1", dataset="g_mb", with_probes=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_dir = root / "acq"
            acq_dir.mkdir()
            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_acquire_enabled=True,
                    model_training_enabled=True,
                ),
                artifacts=ArtifactStore(root / "arts"),
            )
            tools = _make_tools(root / "evo", benches=[bench], model_context=ctx, names=("a",))

            # 1) probe_pretrained_model IS exposed in catalog() when model_acquire_enabled=True!
            cat_names = {t.name for t in tools.catalog()}
            self.assertIn("probe_pretrained_model", cat_names)

            # 2) Before download: chronos2_cov is NOT allowed; calling probe_pretrained_model raises ToolError
            self.assertFalse(ctx.is_model_allowed("chronos2_cov", category="pretrained"))
            with self.assertRaises(ToolError):
                tools.probe_pretrained_model("chronos2_cov")

            # 3) Fake acquire module registers amazon/chronos-2 -> unlocks chronos2 AND triggers cold-start warning!
            state: dict[str, list[dict]] = {"packages": [], "models": []}
            fake_acq = types.ModuleType("ecogym.episodes.models.acquire")

            class FakeReg:
                def __init__(self, root=None):
                    self.root = acq_dir

                def list_packages(self):
                    return list(state["packages"])

                def list_models(self):
                    return list(state["models"])

                def get_model(self, repo_id, revision=None):
                    return next((m for m in state["models"] if m["repo_id"] == repo_id), None)

                def snapshot(self):
                    return {"schema": "ecogym.acquired-resources/1", "packages": [], "models": list(state["models"])}

            def fake_download(repo_id, **_kw):
                entry = {"repo_id": repo_id, "local_path": str(acq_dir / "m"), "size_bytes": 1024, "files_count": 2}
                state["models"].append(entry)
                return {"ok": True, **entry, "cached": False}

            fake_acq.ACQUIRED_MODELS_DIR_ENV = "ECOGYM_ACQUIRED_MODELS_DIR"  # type: ignore[attr-defined]
            fake_acq.acquired_models_root = lambda: acq_dir  # type: ignore[attr-defined]
            fake_acq.acquired_repo_ids = lambda root=None: frozenset(m["repo_id"] for m in state["models"])  # type: ignore[attr-defined]
            fake_acq.AcquiredResourceRegistry = FakeReg  # type: ignore[attr-defined]
            fake_acq.download_model_weights = fake_download  # type: ignore[attr-defined]

            import ecogym.episodes.models as models_pkg

            naive_inc = {bench.task.id: _ok_report(0.0, forecast_digest="fd_naive")}
            with (
                patch.dict(sys.modules, {"ecogym.episodes.models.acquire": fake_acq}),
                patch.object(models_pkg, "acquire", fake_acq, create=True),
                patch.object(tools, "incumbent_smoke", return_value=naive_inc),
            ):
                # 1st download on naive cold-start warns AND unlocks chronos2_cov / chronos2_univar!
                dl1 = tools.download_model_weights("amazon/chronos-2", reason="test unlock")
                self.assertTrue(dl1.get("ok"))
                self.assertIn("chronos2_cov", dl1.get("unlocked_model_ids") or [])
                self.assertIn("cold_start_guard_warning", dl1)
                self.assertTrue(ctx.is_model_allowed("chronos2_cov", category="pretrained"))

                # 2nd download on naive cold-start with no passing base template is blocked by cold-start guard!
                with self.assertRaises(ToolError) as cm:
                    tools.download_model_weights("Salesforce/moirai-2.0-R-small", reason="second heavy dl")
                self.assertIn("冷启动", str(cm.exception))

    def test_13_frontier_blend_reference_prioritizes_active_parents_and_suite_probe_gate(self) -> None:
        b1 = _make_action_bench(task_id="fb1@1", dataset="g1", seed_val=51)
        b2 = _make_action_bench(task_id="fb2@1", dataset="g2", seed_val=52)
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_seed = _make_harness(root / "seed", name="seed", predictor_code="# seed\nclass Predictor: pass\n")
            h_parent = _make_harness(
                root / "parent", name="g5_parent", predictor_code="# parent\nclass Predictor: pass\n"
            )
            h_other = _make_harness(root / "other", name="g4_other", predictor_code="# other\nclass Predictor: pass\n")
            tools = _make_tools(
                root / "evo",
                benches=[b1, b2],
                incumbent=h_seed,
                archived={"g5_parent": h_parent, "g4_other": h_other},
                suite_gates=gates,
                names=("a",),
            )
            tools.bases["a"] = "g5_parent"
            tools.frontier_local_scores = {"g4_other": 0.30, "g5_parent": 0.28}

            # Suite-level probe pass rate is (0.75 + 0.95) / 2 = 0.85 >= 0.70 even though b1 has probe_passed=False!
            parent_reps = {
                b1.task.id: _ok_report(
                    0.28,
                    probes={
                        "probe_status": "failed",
                        "probe_pass_rate": 0.75,
                        "probe_passed": False,
                        "sample_size": 32,
                    },
                    forecast_digest="fd_p1",
                ),
                b2.task.id: _ok_report(
                    0.28,
                    probes={"probe_status": "ok", "probe_pass_rate": 0.95, "probe_passed": True, "sample_size": 32},
                    forecast_digest="fd_p2",
                ),
            }
            other_reps = {
                b1.task.id: _ok_report(0.30, forecast_digest="fd_o1"),
                b2.task.id: _ok_report(0.30, forecast_digest="fd_o2"),
            }

            def fake_judge(tpl_dir: Path, *_a, **_kw):
                src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                return parent_reps if "# parent" in src else other_reps

            with (
                patch.object(tools, "_judge_template", side_effect=fake_judge),
                patch.object(tools, "_judge_template_pre", return_value={}),
            ):
                picked = tools._resolve_frontier_blend_reference([b1, b2], [], folder=root / "chk")
            self.assertIsNotNone(picked)
            assert picked is not None
            # Active parent g5_parent wins over g4_other and does NOT fall back to seed on per-task probe_passed=False!
            self.assertEqual(picked[0], "g5_parent")

    def test_14_convex_blend_probe_template_forecast_step_isolation_and_bounds_clip(self) -> None:
        bench = _make_action_bench(task_id="bl14@1", dataset="g_bl14", days=35, with_probes=False)
        tmp_base = sbx.scratch_root() if sbx.available() else None
        with tempfile.TemporaryDirectory(dir=tmp_base) as tmp:
            root = Path(tmp)

            # (A) Both forecast_step(time, row, future): isolation, bounds clip, last_zero & _current_segment_id
            inc_step = root / "inc_step"
            art_step = root / "art_step"
            bl_step = root / "bl_step"
            (inc_step / "ecotk").mkdir(parents=True)
            (art_step / "ecotk").mkdir(parents=True)
            (inc_step / "ecotk" / "shared_mod.py").write_text("VAL = 10.0\n", encoding="utf-8")
            (art_step / "ecotk" / "shared_mod.py").write_text("VAL = 100.0\n", encoding="utf-8")
            step_pred_code = (
                "from ecotk.shared_mod import VAL\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec; self.seen_seg = None\n"
                "    def fit(self, history, future=None): return None\n"
                "    def forecast_step(self, time, row, future=None):\n"
                "        self.seen_seg = getattr(self, '_current_segment_id', None)\n"
                "        base = 0.0 if abs(float(row.get('y_main', 1.0))) <= 1e-12 and VAL < 50.0 else VAL\n"
                "        return {'y_main': [base for _ in self.spec['horizons']]}\n"
            )
            (inc_step / "predictor.py").write_text(step_pred_code, encoding="utf-8")
            (art_step / "predictor.py").write_text(step_pred_code, encoding="utf-8")
            _build_convex_blend_probe_template(bl_step, inc_step, art_step, weight_artifact=0.5)

            blend_pred_path = bl_step / "predictor.py"
            ns: dict = {"__file__": str(blend_pred_path)}
            exec(compile(blend_pred_path.read_text(encoding="utf-8"), str(blend_pred_path), "exec"), ns)
            spec = {"targets": ["y_main"], "horizons": [1, 6], "bounds": {"y_main": [0.0, 50.0]}}
            pred = ns["Predictor"](spec)
            pred._current_segment_id = 7
            pred.fit(None)
            # 0.5 * 10.0 + 0.5 * 100.0 = 55.0 -> clipped to upper bound 50.0!
            out = pred.forecast_step("2025-01-01T00:00Z", {"y_main": 12.0})
            self.assertEqual(out["y_main"], [50.0, 50.0])
            self.assertEqual(pred._inc.seen_seg, 7)
            self.assertEqual(pred._art.seen_seg, 7)
            # last_zero guard on real row_dict: row['y_main'] == 0.0 and inc == 0.0 -> [0.0, 0.0] (not [50.0, 50.0]!)
            out_zero = pred.forecast_step("2025-01-01T01:00Z", {"y_main": 0.0})
            self.assertEqual(out_zero["y_main"], [0.0, 0.0])
            # Without bounds clip, unclipped blend verifies 55.0 (proving ecotk.shared_mod did NOT collide!)
            pred2 = ns["Predictor"]({"targets": ["y_main"], "horizons": [1]})
            pred2.fit(None)
            self.assertAlmostEqual(
                pred2.forecast_step("2025-01-01T00:00Z", {"y_main": 12.0})["y_main"][0], 55.0, places=5
            )

            # (B) Both forecast()-only: generated Predictor MUST NOT define forecast_step!
            inc_fc = root / "inc_fc"
            art_fc = root / "art_fc"
            bl_fc = root / "bl_fc"
            inc_fc.mkdir()
            art_fc.mkdir()
            fc_code = (
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): return None\n"
                "    def forecast(self, history, future=None):\n"
                "        v = float(history['y_main'].dropna().iloc[-1])\n"
                "        return {'y_main': [v for _ in self.spec['horizons']]}\n"
            )
            (inc_fc / "predictor.py").write_text(fc_code, encoding="utf-8")
            (art_fc / "predictor.py").write_text(fc_code, encoding="utf-8")
            _build_convex_blend_probe_template(bl_fc, inc_fc, art_fc, weight_artifact=0.4)
            ns_fc: dict = {"__file__": str(bl_fc / "predictor.py")}
            bl_fc_src = (bl_fc / "predictor.py").read_text(encoding="utf-8")
            exec(compile(bl_fc_src, str(bl_fc / "predictor.py"), "exec"), ns_fc)
            self.assertFalse(callable(getattr(ns_fc["Predictor"], "forecast_step", None)))

            # (C) Live sandbox judge_program across all 3 modes: forecast-only, both-step, and mixed (step + forecast)!
            if sbx.available():
                rt = sbx.discover_runtime()
                rep_fc, _ = judge_program(bench, bl_fc, LOCAL_STAGE, rt, limits=Limits())
                self.assertEqual(rep_fc["status"], "ok", rep_fc)
                self.assertAlmostEqual(rep_fc["coverage"], 1.0, places=4)

                rep_st, _ = judge_program(bench, bl_step, LOCAL_STAGE, rt, limits=Limits())
                self.assertEqual(rep_st["status"], "ok", rep_st)
                self.assertAlmostEqual(rep_st["coverage"], 1.0, places=4)

                bl_mixed = root / "bl_mixed"
                _build_convex_blend_probe_template(bl_mixed, inc_step, art_fc, weight_artifact=0.3)
                rep_mix, _ = judge_program(bench, bl_mixed, LOCAL_STAGE, rt, limits=Limits())
                self.assertEqual(rep_mix["status"], "ok", rep_mix)
                self.assertAlmostEqual(rep_mix["coverage"], 1.0, places=4)

    def test_16_cached_blend_probes_symmetric_no_fabricated_delta_on_dead_predictors(self) -> None:
        if not sbx.available():
            self.skipTest("no sandbox backend available")
        bench = _make_action_bench(task_id="sym@1", dataset="g_sym", days=60, with_probes=True)
        rt = sbx.discover_runtime()
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            root = Path(tmp)
            # Two dead constant predictors: inc = 0.0, art = 5.0 (zero action response -> true probe_pass_rate=0.0!)
            inc = _make_harness(
                root / "inc",
                name="dead_inc",
                predictor_code=(
                    "class Predictor:\n"
                    "    def __init__(self, spec): self.spec = spec\n"
                    "    def fit(self, history, future=None): return None\n"
                    "    def forecast(self, history, future=None):\n"
                    "        return {'y_main': [0.0 for _ in self.spec['horizons']]}\n"
                ),
            )
            art_dir = root / "art_tpl"
            art_dir.mkdir()
            (art_dir / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): return None\n"
                "    def forecast(self, history, future=None):\n"
                "        return {'y_main': [5.0 for _ in self.spec['horizons']]}\n",
                encoding="utf-8",
            )
            tools = _make_tools(
                root / "evo",
                benches=[bench],
                incumbent=inc,
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02),
                names=("a",),
            )
            tools.runtime = rt
            # Force blend_w = 0.30 so cached-member probe path evaluates blend at w=0.30 (inc=0.0, art=5.0 -> 1.5!)
            with patch.object(
                tools,
                "_compute_causal_blend",
                return_value={
                    "blend_w": 0.3,
                    "blend_pre_gain": 0.05,
                    "blend_uq_gain": 0.05,
                    "blend_uq_score": 0.10,
                    "blend_wf_gain": 0.05,
                    "err_corr": 0.0,
                },
            ):
                res = tools._evaluate_probe_template(
                    art_dir,
                    label="dead_art",
                    scope="full",
                    run_probes=True,
                    evaluate_blend_gates=True,
                )
            # Symmetric transform MUST yield 0.0 delta -> blend_probe_pass_rate == 0.0 (NEVER fabricated 1.0!)
            self.assertEqual(res.get("blend_probe_pass_rate"), 0.0, res)
            self.assertFalse(res.get("blend_probe_safe"), res)

            # Out-of-bounds dead constant pair: inc = -5.0 (< lo=0), art = 10.0, w = 0.5.
            # _blend_eval_symmetric MUST read raw_predicted (unclipped -5.0) matching run_predictor_scenarios!
            inc_oob = _make_harness(
                root / "inc_oob",
                name="dead_inc_oob",
                predictor_code=(
                    "class Predictor:\n"
                    "    def __init__(self, spec): self.spec = spec\n"
                    "    def fit(self, history, future=None): return None\n"
                    "    def forecast(self, history, future=None):\n"
                    "        return {'y_main': [-5.0 for _ in self.spec['horizons']]}\n"
                ),
            )
            art_oob = root / "art_oob_tpl"
            art_oob.mkdir()
            (art_oob / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): return None\n"
                "    def forecast(self, history, future=None):\n"
                "        return {'y_main': [10.0 for _ in self.spec['horizons']]}\n",
                encoding="utf-8",
            )
            tools_oob = _make_tools(
                root / "evo_oob",
                benches=[bench],
                incumbent=inc_oob,
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02),
                names=("a",),
            )
            tools_oob.runtime = rt
            with patch.object(
                tools_oob,
                "_compute_causal_blend",
                return_value={
                    "blend_w": 0.5,
                    "blend_pre_gain": 0.05,
                    "blend_uq_gain": 0.05,
                    "blend_uq_score": 0.10,
                    "blend_wf_gain": 0.05,
                    "err_corr": 0.0,
                },
            ):
                res_oob = tools_oob._evaluate_probe_template(
                    art_oob,
                    label="dead_art_oob",
                    scope="full",
                    run_probes=True,
                    evaluate_blend_gates=True,
                )
            self.assertEqual(res_oob.get("blend_probe_pass_rate"), 0.0, res_oob)
            self.assertFalse(res_oob.get("blend_probe_safe"), res_oob)

    def test_15_honest_device_status_tabfm_seg_isolation_and_neural_tabular_guidance(self) -> None:
        bench = _make_action_bench(task_id="hon@1", dataset="g_hon", days=35, with_probes=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = ArtifactStore(root / "arts")
            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_training_enabled=True,
                    model_pretrained_enabled=False,
                    model_acquire_enabled=True,
                    model_device="cuda",  # Host config says cuda!
                ),
                artifacts=arts,
            )
            tools = _make_tools(root / "evo", benches=[bench], model_context=ctx, names=("a",))

            # 1) list_model_tools & discovery guidance warn against per-(target,horizon) fit_tabular on realmlp/tabm
            mt = tools.list_model_tools()
            tr_by_id = {item["id"]: item for item in mt.get("trainers", []) if isinstance(item, dict)}
            for tid in ("realmlp", "tabm"):
                if tid in tr_by_id:
                    self.assertIn("usage_hint", tr_by_id[tid])
                    self.assertIn("train_standalone_model", tr_by_id[tid]["usage_hint"])
            prof = discovery._mode_b_training_profile(ctx)
            self.assertIsNotNone(prof)
            assert prof is not None
            self.assertIn("neural_tabular_pooling", prof.get("execution_tier_guidance") or {})

            # 2) TabFM probe template isolates lag features by segment_id (numerically verify zero cross-segment leak!)
            tab_tpl = root / "tab_tpl"
            tools._render_pretrained_probe_template(tab_tpl, "tabpfn_v2", {})
            tab_src = (tab_tpl / "predictor.py").read_text(encoding="utf-8")
            self.assertIn("seg=seg", tab_src)
            self.assertIn("seg[idx] == seg[idx + h]", tab_src)
            tab_ns: dict = {"__file__": str(tab_tpl / "predictor.py")}
            with patch.dict(sys.modules, {"ecogym_models": types.ModuleType("ecogym_models")}):
                exec(compile(tab_src, str(tab_tpl / "predictor.py"), "exec"), tab_ns)
            # Row 0-1 in segment 0 with huge sentinel 999.0; row 2 in segment 1 with 1.0 -> lag diff MUST be NaN!
            vals_2seg = np.array([[999.0], [999.0], [1.0]], dtype=np.float64)
            seg_2seg = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            feat_row2 = tab_ns["_lag_features"](vals_2seg, 2, 0, 1.0, (1, 2), 4, seg=seg_2seg)
            # cur - prev1 (index 1) and lag diffs (indices 3, 4) MUST all be NaN (never reading 999.0 from segment 0!)
            self.assertTrue(np.isnan(feat_row2[1]))
            self.assertTrue(np.isnan(feat_row2[3]))
            self.assertTrue(np.isnan(feat_row2[4]))

            # 3) Custom CPU script omitting device_used on GPU host MUST NOT fabricate device_used="cuda",
            #    and failed Track-2 auto-eval (eligible > 0) MUST keep honest status="failed" (NOT "ready")!
            script = tools.work / "cpu_train.py"
            script.write_text(
                "import argparse, json\n"
                "from pathlib import Path\n"
                "import numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir', required=True)\n"
                "ap.add_argument('--output-dir', required=True)\n"
                "ap.add_argument('--config', required=True)\n"
                "args = ap.parse_args()\n"
                "out = Path(args.output_dir)\n"
                "np.savez(out / 'weights.npz', w=np.ones((2,), dtype=np.float32))\n"
                "(out / 'model_def.py').write_text(\n"
                "    'import numpy as np\\n'\n"
                "    'def predict(weights_path, arrays, manifest, spec):\\n'\n"
                "    '    vals = np.asarray(arrays[\"history_tail\"], dtype=np.float64)\\n'\n"
                "    '    last = float(vals[-1, 0]) if vals.size else 1.0\\n'\n"
                "    '    return {t: [last for _ in spec[\"horizons\"]] for t in spec[\"targets\"]}\\n'\n"
                ")\n"
                "(out / 'metrics.json').write_text(json.dumps({'train_loss': 0.1}))\n",
                encoding="utf-8",
            )
            fake_eval_fail = {
                "status": "failed",
                "problem": "hon@1：状态 failed，覆盖率 0%，错误 ['RuntimeError: shape mismatch']",
                "tasks": {"hon@1": {"status": "failed", "coverage": 0.0, "error": "RuntimeError: shape mismatch"}},
                "model_tool_error_count": 1,
                "model_tool_errors": ["RuntimeError: shape mismatch"],
            }
            with (
                patch.object(tools, "_evaluate_probe_template", return_value=fake_eval_fail),
                patch(
                    "ecogym.evolution.evolver.confine_custom_trainer",
                    side_effect=lambda _d, _rt, _p, argv, **_kw: list(argv),
                ),
            ):
                res = tools.train_standalone_model(
                    "honest_custom", "custom_neural", "cpu_train.py", control_blind=True
                )
            self.assertNotEqual(res["device_used"], "cuda")
            self.assertNotEqual(res["manifest"]["metrics"].get("device_used"), "cuda")
            self.assertEqual(res["manifest"]["metrics"].get("status"), "failed")


if __name__ == "__main__":
    unittest.main()
