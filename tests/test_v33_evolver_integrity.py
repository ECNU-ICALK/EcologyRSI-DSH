"""Comprehensive V33 regression tests for Cluster 3 — Evolver Candidate Integrity:

1. Close the Clonal-Twin Template Bypass across ALL candidates (not just ``template_only``):
   - Bit-identical ``template/`` trees or identical behavioral prediction signatures blocked in both
     ``check_candidate`` and ``collect`` unless a substantive non-template strategy diff exists;
   - Near-clonal siblings (``_clonal_sibling_problem``) blocked across ALL candidates under stagnation
     unless a substantive non-template strategy diff exists;
   - Cosmetic prose/comment/whitespace/formatting churn NEVER bypasses duplicate/clonal rejection,
     while genuine strategy diffs (``[agent]``, ``hooks/*.py`` AST, ``skills/``, >15L ``instructions.md``)
     remain allowed.

2. Close the ``scope="fast"`` Probe Blindspot before candidate promotion:
   - ``screen_templates(scope="fast")`` transparently marks omitted probe tasks (``probe_scope="fast_subset"``,
     ``full_probe_verified=False``, ``omitted_probe_tasks``, ``probe_subset_warning``) and prevents
     fast-subset unverified variants from masquerading as blocker-free drafts in salvage;
   - ``check_candidate`` & ``collect`` automatically upgrade missing / ``fast_subset`` / under-sampled
     probes across ALL suite probe tasks at ``FULL_PROBE_SAMPLE_SIZE`` (32) and fail closed whenever
     any probe task fails or remains unverified.

3. Mode B Evolver Plumbing:
   - (a) Explicit ``control_blind=True`` (top-level param, ``config``, or ``feature_schema``) is ALWAYS
     honored on ALL built-in future-conditioned sequence trainers (``dlinear_revin``, ``itransformer_revin``,
     ``timexer_revin``, ``mirnn_masked``, ``nsm_ude_pulse``), forwarded to ``broker.train_standalone``,
     and honored in multivariate sequence probe templates;
   - (b) Pre-adoption cold-start ``blend_ref_version`` anchors to working session templates/drafts
     (``validated:<name>`` / ``candidate:<name>`` / ``screened:<var>`` / ``draft:<id>``) instead of naive
     ``seed`` (0.0), and honestly emits ``blend_ref_is_naive=True`` + ``blend_ref_warning`` when none exist;
   - (c) Multi-scale regime awareness (``1h`` vs ``1d``) via ``_describe_cadence_regimes``,
     ``train_prefix_schema.json``, ``list_model_tools``, and ``train_standalone_model(..., regime_step=...)``,
     plus Discovery-to-Build ``ecogym_models`` bridge contract surfacing for acquired packages & weights.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes.judge import Limits
from ecogym.episodes.mcp import ToolError
from ecogym.episodes.models import ArtifactStore, ModelToolsConfig, ModelToolsContext
from ecogym.episodes.sandbox import discover_runtime
from ecogym.evaluation.harness import Bench, Evaluation, StageData
from ecogym.evolution import evolver
from ecogym.evolution.evolver import (
    BUILTIN_FUTURE_CONDITIONED_SEQUENCE_TRAINERS,
    FAST_SCREEN_PROBE_SAMPLE_SIZE,
    FULL_PROBE_SAMPLE_SIZE,
    LOCAL_STAGE,
    EvolverTools,
    _build_train_prefix_schema_preview,
    _classify_acquired_resource_bridges,
    _describe_cadence_regimes,
    _has_substantive_non_template_diff,
    _prefer_probe_summary,
    copy_tree,
    render_acquired_resources_md,
    smoke_cache_key,
)
from ecogym.harness import Harness, seed
from ecogym.kernel import clock
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell, Target
from ecogym.task.suite import SuiteGates, SuiteSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_eval(
    *,
    observed: np.ndarray,
    predicted: np.ndarray,
    baseline: np.ndarray,
) -> Evaluation:
    n_obs, n_h, n_t = observed.shape
    targets = tuple(f"y{i}" for i in range(n_t))
    cells = tuple(
        Cell(target=t, horizon=h + 1)
        for t in targets
        for h in range(n_h)
    )
    n_cells = len(cells)
    obs = np.empty((n_cells, n_obs), dtype=np.float64)
    pred = np.empty((n_cells, n_obs), dtype=np.float64)
    base = np.empty((n_cells, n_obs), dtype=np.float64)
    idx = 0
    for ti in range(n_t):
        for hi in range(n_h):
            obs[idx] = observed[:, hi, ti]
            pred[idx] = predicted[:, hi, ti]
            base[idx] = baseline[:, hi, ti]
            idx += 1
    fake_origins = SimpleNamespace(
        time=np.arange(n_obs, dtype=np.int64),
        stage=LOCAL_STAGE,
        target_names=targets,
    )
    stage = StageData(
        name=LOCAL_STAGE,
        origins=fake_origins,  # type: ignore[arg-type]
        cells=cells,
        observed=obs,
        baseline=base,
        blocks=np.arange(n_obs, dtype=np.int64) // 5,
        scales=np.ones(n_cells, dtype=np.float64),
        weights=np.full(n_cells, 1.0 / n_cells, dtype=np.float64),
    )
    return Evaluation(
        genome=Genome(solver="test"),
        stage=stage,
        predicted=pred,
        clipped=np.zeros(n_cells, dtype=np.int64),
        raw_predicted=pred.copy(),
    )


def _make_harness(
    root: Path,
    *,
    name: str = "h",
    predictor: str = (
        "class Predictor:\n"
        "    def __init__(self, spec): self.spec = spec\n"
        "    def fit(self, history, future=None): return None\n"
        "    def forecast(self, history, future=None):\n"
        "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n"
    ),
    instructions: str = "Use walk_forward/1 multi-window validation.\n",
    reasoning_effort: str = "low",
) -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        f'name = "{name}"\n'
        f'summary = "summary for {name}"\n\n'
        f"[agent]\n"
        f'model = "deepseek-v4-pro"\n'
        f'reasoning_effort = "{reasoning_effort}"\n',
        encoding="utf-8",
    )
    (root / "instructions.md").write_text(instructions, encoding="utf-8")
    (root / "memory").mkdir(exist_ok=True)
    (root / "memory" / "lessons.md").write_text("# Lessons\n", encoding="utf-8")
    (root / "template").mkdir(exist_ok=True)
    (root / "template" / "predictor.py").write_text(predictor, encoding="utf-8")
    return Harness.load(root)


def _make_probe_bench(
    task_id: str,
    *,
    dataset: str,
    step: str = "1h",
    horizons: tuple[int, ...] = (1, 6, 24),
    season_steps: int = 24,
    with_probes: bool = True,
) -> Any:
    probes = [SimpleNamespace(name="heating_to_temp", expected_sign=1)] if with_probes else []
    task = SimpleNamespace(
        id=task_id,
        dataset=dataset,
        step=step,
        season_steps=season_steps,
        target_names=["y0", "y1"],
        targets=["y0", "y1"],
        horizons=list(horizons),
        episodes=["ep0"],
        known_future_roles=("action", "environment"),
        probes=probes,
        diagnostics=[],
    )
    return SimpleNamespace(
        task=task,
        digest=f"bench_{task_id}",
        frame=SimpleNamespace(step=step, season_steps=season_steps),
        partitions=SimpleNamespace(intervals={"model_selection": {"ep0": (100, 220)}}),
        stage=lambda _name: SimpleNamespace(size=40),
        reference_scores=lambda _stage: {"ridge": 0.25},
        local_origins=40,
        has_pre_stage=False,
    )


def _make_action_bench(
    *,
    task_id: str,
    dataset: str,
    step: str = "1h",
    horizons: tuple[int, ...] = (1, 6, 24),
    season_steps: int = 24,
    days: int = 30,
    seed_val: int = 17,
    with_probes: bool = True,
) -> Bench:
    rng = np.random.default_rng(seed_val)
    n_rows = days * (24 if step == "1h" else 1)
    n_rows = max(180, n_rows)
    times = np.arange(1_000_000, 1_000_000 + n_rows, dtype=np.int64)
    period = float(max(2, season_steps if season_steps > 1 else 7))
    exog = np.sin(2.0 * np.pi * (times % int(period)) / period) + 0.1 * rng.normal(size=n_rows)
    act = (rng.random(n_rows) < 0.35).astype(np.float64)
    y0 = 10.0 + 0.8 * exog - 1.5 * act + 0.15 * rng.normal(size=n_rows)
    cols_data: dict[str, np.ndarray] = {
        "y0": y0,
        "exog_env": exog,
        "act_ctrl": act,
    }
    specs: dict[str, ColumnSpec] = {
        "y0": ColumnSpec("y0", "state", "u"),
        "exog_env": ColumnSpec("exog_env", "environment", "u"),
        "act_ctrl": ColumnSpec("act_ctrl", "action", "u"),
    }
    frame = Frame.build(dataset, step, [("A", times, cols_data)], specs)
    probes = (
        (
            {
                "name": "ctrl_neg_y0",
                "column": "act_ctrl",
                "target": "y0",
                "delta": 1.0,
                "expected_sign": -1,
                "horizons": horizons,
                "min_compliance": 0.75,
            },
        )
        if with_probes
        else ()
    )
    block_steps = 24 if step == "1h" else 7
    task = synthetic_task(
        id=task_id,
        dataset=dataset,
        targets=(Target("y0", 1.0),),
        horizons=horizons,
        history_steps=24 if step == "1h" else 14,
        block_steps=block_steps,
        season_steps=season_steps if step == "1h" else 7,
        periods=(24,) if step == "1h" else (7,),
        exogenous_roles=("environment", "action"),
        known_future_roles=("environment", "action"),
        probes=probes,
    )
    return synthetic_bench(task=task, frame=frame)


def _ok_report(
    score: float,
    *,
    forecast_digest: str,
    probes: dict | None = None,
    seconds: float = 0.5,
) -> dict:
    rep = {
        "status": "ok",
        "score": float(score),
        "coverage": 1.0,
        "fit_seconds": 0.1,
        "seconds": float(seconds),
        "errors": [],
        "stderr": "",
        "cells": [
            {"cell": "y0:h1", "skill": float(score), "n": 25},
            {"cell": "y0:h6", "skill": float(score), "n": 25},
        ],
        "forecast_digest": forecast_digest,
        "stage_origins": 25,
    }
    if probes is not None:
        rep["probes"] = probes
    return rep


def _setup_tools(
    root: Path,
    *,
    benches: list,
    incumbent: Harness | None = None,
    names: tuple[str, ...] = ("a", "b"),
    stagnant_rounds: int = 0,
    suite_gates: SuiteGates | None = None,
    fast_track_active: bool = False,
    archived: dict[str, Harness] | None = None,
    drafts: list[dict] | None = None,
    model_context: ModelToolsContext | None = None,
    pinned: bool = False,
    runtime: Any | None = None,
) -> EvolverTools:
    inc = incumbent if incumbent is not None else _make_harness(root / "inc", name="inc")
    work = root / "work"
    for nm in names:
        cdir = work / "candidates" / nm
        cdir.parent.mkdir(parents=True, exist_ok=True)
        copy_tree(inc.root, cdir)
    (work / "proposals").mkdir(parents=True, exist_ok=True)
    for nm in names:
        (work / "proposals" / f"{nm}.md").write_text(
            "Hypothesis: structured modeling experiment with clear rationale, evidence, and verification plan.\n" * 2,
            encoding="utf-8",
        )
    return EvolverTools(
        root=root,
        incumbent=inc,
        names=names,
        tag="v33",
        smoke=benches[0],
        others=benches[1:],
        runtime=runtime if runtime is not None else SimpleNamespace(python="python3", model_python=None),
        limits=Limits(),
        forbidden=(),
        deadline=clock.now() + 3600.0,
        usage=dict,
        event=lambda *_: None,
        generation=3,
        stagnant_rounds=stagnant_rounds,
        suite_gates=suite_gates,
        fast_track_active=fast_track_active,
        archived=archived,
        drafts=drafts,
        model_context=model_context,
        pinned=pinned,
        shared_evals={},
    )


# ---------------------------------------------------------------------------
# 1. Close the Clonal-Twin Template Bypass (ALL Candidates)
# ---------------------------------------------------------------------------


class TestV33ClonalTwinTemplateBypass(unittest.TestCase):
    def test_non_template_substantive_diff_classifier_anti_gaming(self) -> None:
        base_shell = {
            "agent": {"model": "deepseek-v4-pro", "reasoning_effort": "low"},
            "files": {
                "instructions.md": "Use walk_forward/1 multi-window validation.\n",
                "memory/lessons.md": "# Lessons\n- Baseline recorded.\n",
                "hooks/audit_submission.py": "def audit(x):\n    return True\n",
            },
        }
        # 1) HTML comments, whitespace, blank lines, markdown bullets, and cosmetic comment lines -> False
        cosmetic_shell = {
            "agent": dict(base_shell["agent"]),
            "files": {
                "instructions.md": (
                    "<!-- changelog: g5b -->\n\n"
                    "- **Use walk_forward/1 multi-window validation.**\n"
                    "# cosmetic edit\n"
                    "# note: minor formatting\n"
                ),
                "memory/lessons.md": "# Lessons\n- Baseline recorded.\n- Tiny 2-line g5b changelog note.\n",
                "hooks/audit_submission.py": (
                    '"""Docstring churn only."""\n'
                    "def audit(x):\n    # comment only\n    return True\n"
                ),
            },
        }
        self.assertFalse(_has_substantive_non_template_diff(base_shell, cosmetic_shell))

        # 2) Repeated stub lines (>15 identical lines) -> deduplicated to 1 distinct line -> False
        repeated_shell = {
            "agent": dict(base_shell["agent"]),
            "files": {
                **base_shell["files"],
                "instructions.md": base_shell["files"]["instructions.md"] + ("- trivial repeat\n" * 30),
            },
        }
        self.assertFalse(_has_substantive_non_template_diff(base_shell, repeated_shell))

        # 3) Real [agent] option change -> True
        agent_shell = {
            "agent": {"model": "deepseek-v4-pro", "reasoning_effort": "high"},
            "files": dict(base_shell["files"]),
        }
        self.assertTrue(_has_substantive_non_template_diff(base_shell, agent_shell))

        # 4) Real Python hook AST change -> True
        hook_ast_shell = {
            "agent": dict(base_shell["agent"]),
            "files": {
                **base_shell["files"],
                "hooks/audit_submission.py": "def audit(x):\n    return bool(x) and x > 0\n",
            },
        }
        self.assertTrue(_has_substantive_non_template_diff(base_shell, hook_ast_shell))

        # 5) Real skill file addition -> True
        skill_shell = {
            "agent": dict(base_shell["agent"]),
            "files": {
                **base_shell["files"],
                "skills/causal_residual/SKILL.md": (
                    "# Causal Residual Workflow\n"
                    "1. Fit observational residual f_obs(hist, env) strictly without action cols.\n"
                    "2. Attach signed monotone g_ctrl(delta_u) and verify all probes.\n"
                ),
            },
        }
        self.assertTrue(_has_substantive_non_template_diff(base_shell, skill_shell))

        # 6) Substantive >15 distinct normalized-line workflow rewrite in instructions.md -> True
        substantive_instr_shell = {
            "agent": dict(base_shell["agent"]),
            "files": {
                **base_shell["files"],
                "instructions.md": base_shell["files"]["instructions.md"] + "".join(
                    f"- Step {i}: distinct diagnostic workflow directive number {i}.\n" for i in range(18)
                ),
            },
        }
        self.assertTrue(_has_substantive_non_template_diff(base_shell, substantive_instr_shell))

    def test_bit_identical_template_twins_with_trivial_prose_blocked_in_check_and_collect(self) -> None:
        """Exact MC2 Mode A G5 reproduction (651f799e vs 6aa1af1c): bit-identical template/ + trivial prose."""

        b1 = _make_probe_bench("mc2.b1@1", dataset="b1", step="1d", horizons=(1, 2, 3), with_probes=False)
        for stagnant in (0, 4):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                tools = _setup_tools(
                    root,
                    benches=[b1],
                    names=("a", "b"),
                    stagnant_rounds=stagnant,
                    fast_track_active=False,
                )
                shared_tpl = (
                    "SCALE = 1.25\n"
                    "class Predictor:\n"
                    "    def __init__(self, spec): self.spec = spec\n"
                    "    def fit(self, history, future=None): return None\n"
                    "    def forecast(self, history, future=None):\n"
                    "        return {t: [SCALE for _ in self.spec['horizons']] for t in self.spec['targets']}\n"
                )
                for nm in ("a", "b"):
                    (root / "work" / "candidates" / nm / "template" / "predictor.py").write_text(
                        shared_tpl, encoding="utf-8"
                    )
                # Both edit trivial prose so template_only=False (the old MC2 G5 bypass!)
                (root / "work" / "candidates" / "a" / "instructions.md").write_text(
                    "Use walk_forward/1 multi-window validation.\n- Note for g5a variant.\n",
                    encoding="utf-8",
                )
                (root / "work" / "candidates" / "b" / "memory" / "lessons.md").write_text(
                    "# Lessons\n- Minor prose changelog for g5b variant.\n",
                    encoding="utf-8",
                )
                inc_rep = {b1.task.id: _ok_report(0.20, forecast_digest="fd_inc")}
                cand_rep = {b1.task.id: _ok_report(0.25, forecast_digest="fd_same_g5")}
                with (
                    patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                    patch.object(tools, "_judge_template", return_value=cand_rep),
                    patch.object(evolver, "probe_future_sensitivity_warnings", return_value=[]),
                ):
                    chk_a = tools.check_candidate("a")
                    chk_b = tools.check_candidate("b")
                    self.assertTrue(chk_a["ok"], chk_a.get("problems"))
                    self.assertFalse(chk_a["template_only"])
                    self.assertFalse(chk_b["ok"], f"stagnant={stagnant}: twin b MUST be blocked")
                    self.assertEqual(chk_b["status"], "duplicate")
                    self.assertTrue(
                        any("模板目录内容完全一致" in p or "逐时刻预测完全一致" in p for p in chk_b["problems"]),
                        chk_b["problems"],
                    )
                    # collect() must independently block the twin too
                    tools._validated.clear()
                    collected = {item["name"]: item for item in tools.collect()}
                    self.assertTrue(collected["a"]["ok"], collected["a"].get("problems"))
                    self.assertFalse(collected["b"]["ok"])
                    self.assertEqual(collected["b"]["status"], "duplicate")

    def test_different_template_comments_but_identical_predictions_with_trivial_prose_blocked(self) -> None:
        """Even when template/ bytes differ (comment churn), identical forecast_digest + trivial prose MUST block."""

        b1 = _make_probe_bench("mc2.b1@1", dataset="b1", step="1d", horizons=(1, 2, 3), with_probes=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _setup_tools(root, benches=[b1], names=("a", "b"), stagnant_rounds=0, fast_track_active=False)
            (root / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                "# branch a comment\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): return None\n"
                "    def forecast(self, history, future=None):\n"
                "        return {t: [1.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            (root / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                "# branch b renamed comment only\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): return None\n"
                "    def forecast(self, history, future=None):\n"
                "        return {t: [1.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            # Trivial prose edit so template_only=False on b
            (root / "work" / "candidates" / "b" / "instructions.md").write_text(
                "Use walk_forward/1 multi-window validation.\n- Note for b.\n",
                encoding="utf-8",
            )
            inc_rep = {b1.task.id: _ok_report(0.20, forecast_digest="fd_inc")}
            same_pred_rep = {b1.task.id: _ok_report(0.25, forecast_digest="fd_identical_behavior")}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=same_pred_rep),
                patch.object(evolver, "probe_future_sensitivity_warnings", return_value=[]),
            ):
                chk_a = tools.check_candidate("a")
                chk_b = tools.check_candidate("b")
                self.assertTrue(chk_a["ok"], chk_a.get("problems"))
                self.assertFalse(chk_b["ok"])
                self.assertEqual(chk_b["status"], "duplicate")
                self.assertTrue(any("逐时刻预测完全一致" in p for p in chk_b["problems"]), chk_b["problems"])
                tools._validated.clear()
                collected = {item["name"]: item for item in tools.collect()}
                self.assertTrue(collected["a"]["ok"])
                self.assertFalse(collected["b"]["ok"])
                self.assertEqual(collected["b"]["status"], "duplicate")

    def test_near_clonal_sibling_with_trivial_prose_blocked_under_stagnation(self) -> None:
        """Non-template_only near-clonal sibling (err_corr >= 0.999, small gap, small rms) MUST be blocked."""

        b1 = _make_probe_bench("mc2.b1@1", dataset="b1", step="1d", horizons=(1, 2, 3), with_probes=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _setup_tools(root, benches=[b1], names=("a", "b"), stagnant_rounds=2, fast_track_active=False)
            (root / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                "TAG = 'a'\nclass Predictor:\n    def __init__(self, s): pass\n", encoding="utf-8"
            )
            (root / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                "TAG = 'b'\nclass Predictor:\n    def __init__(self, s): pass\n", encoding="utf-8"
            )
            # Add trivial prose edit on b to trigger the old template_only bypass!
            (root / "work" / "candidates" / "b" / "instructions.md").write_text(
                "Use walk_forward/1 multi-window validation.\n# cosmetic edit\n",
                encoding="utf-8",
            )
            (root / "work" / "candidates" / "b" / "memory" / "lessons.md").write_text(
                "# Lessons\n- Added short note about b.\n",
                encoding="utf-8",
            )
            rng = np.random.default_rng(7)
            obs = rng.normal(0.0, 1.0, size=(30, 2, 1))
            base = np.zeros_like(obs)
            pred_a = obs * 0.65 + rng.normal(0.0, 0.2, size=obs.shape)
            pred_b = pred_a + 1e-4  # err_corr > 0.9999, rms_dist < 0.001

            dig_a = evolver.template_digest(root / "work" / "candidates" / "a" / "template")
            dig_b = evolver.template_digest(root / "work" / "candidates" / "b" / "template")
            bdigs = (b1.digest,)
            tools._shared_evals[smoke_cache_key(LOCAL_STAGE, dig_a, bdigs, tools.limits)] = {
                b1.task.id: _make_eval(observed=obs, predicted=pred_a, baseline=base)
            }
            tools._shared_evals[smoke_cache_key(LOCAL_STAGE, dig_b, bdigs, tools.limits)] = {
                b1.task.id: _make_eval(observed=obs, predicted=pred_b, baseline=base)
            }
            inc_rep = {b1.task.id: _ok_report(0.20, forecast_digest="fd_inc")}

            def fake_judge(tpl_dir: Path, _folder: Path, **_kw):
                src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                if "TAG = 'a'" in src:
                    return {b1.task.id: _ok_report(0.2500, forecast_digest="fd_a")}
                return {b1.task.id: _ok_report(0.2504, forecast_digest="fd_b")}

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", side_effect=fake_judge),
                patch.object(evolver, "probe_future_sensitivity_warnings", return_value=[]),
            ):
                chk_a = tools.check_candidate("a")
                chk_b = tools.check_candidate("b")
                self.assertTrue(chk_a["ok"], chk_a.get("problems"))
                self.assertFalse(chk_b["ok"])
                self.assertEqual(chk_b["status"], "duplicate")
                self.assertTrue(any("停滞期预测克隆硬拦截" in p for p in chk_b["problems"]), chk_b["problems"])

                # collect() must reject b too
                tools._validated.clear()
                collected = {item["name"]: item for item in tools.collect()}
                self.assertTrue(collected["a"]["ok"])
                self.assertFalse(collected["b"]["ok"])
                self.assertEqual(collected["b"]["status"], "duplicate")

    def test_substantive_non_template_strategy_diff_allows_identical_template_sibling(self) -> None:
        """Legitimate A/B test of identical template/ + substantive skill or hook strategy diff stays allowed."""

        b1 = _make_probe_bench("mc2.b1@1", dataset="b1", step="1d", horizons=(1, 2, 3), with_probes=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _setup_tools(root, benches=[b1], names=("a", "b"), stagnant_rounds=2, fast_track_active=False)
            shared_tpl = (
                "SCALE = 1.5\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): return None\n"
                "    def forecast(self, history, future=None):\n"
                "        return {t: [SCALE for _ in self.spec['horizons']] for t in self.spec['targets']}\n"
            )
            for nm in ("a", "b"):
                (root / "work" / "candidates" / nm / "template" / "predictor.py").write_text(
                    shared_tpl, encoding="utf-8"
                )
            # Candidate b adds a real skill workflow strategy
            skill_dir = root / "work" / "candidates" / "b" / "skills" / "residual_audit"
            skill_dir.mkdir(parents=True, exist_ok=True)
            (skill_dir / "SKILL.md").write_text(
                "---\nname: residual_audit\ndescription: Structured residual audit workflow\n---\n\n"
                "# Residual Audit\n"
                "1. Inspect per-horizon error covariance before stacking.\n"
                "2. Validate control-blind residual separation on walk_forward/1.\n",
                encoding="utf-8",
            )
            inc_rep = {b1.task.id: _ok_report(0.20, forecast_digest="fd_inc")}
            cand_rep = {b1.task.id: _ok_report(0.26, forecast_digest="fd_shared")}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep),
                patch.object(evolver, "probe_future_sensitivity_warnings", return_value=[]),
            ):
                chk_a = tools.check_candidate("a")
                chk_b = tools.check_candidate("b")
                self.assertTrue(chk_a["ok"], chk_a.get("problems"))
                self.assertTrue(chk_b["ok"], chk_b.get("problems"))
                collected = {item["name"]: item for item in tools.collect()}
                self.assertTrue(collected["a"]["ok"], collected["a"].get("problems"))
                self.assertTrue(collected["b"]["ok"], collected["b"].get("problems"))


# ---------------------------------------------------------------------------
# 2. Close the scope="fast" 4-Task Probe Blindspot Before Promotion
# ---------------------------------------------------------------------------


class TestV33FullSuiteProbeVerificationAndFastScopeBlindspot(unittest.TestCase):
    def _make_8task_cross_domain_benches(self) -> list:
        return [
            _make_probe_bench("gh.cuc@1", dataset="cuc", step="1h", horizons=(1, 6, 24)),
            _make_probe_bench("gh.cuc:DeepGreens", dataset="cuc", step="1h", horizons=(1, 6, 24)),
            _make_probe_bench("gh.tom@1", dataset="tom", step="1h", horizons=(1, 6, 24)),
            _make_probe_bench("gh.tom:Digilog", dataset="tom", step="1h", horizons=(1, 6, 24)),
            _make_probe_bench("mc.b1@1", dataset="b1", step="1d", horizons=(1, 2, 3)),
            _make_probe_bench("mc.b1:B1_OOD_A", dataset="b1", step="1d", horizons=(1, 2, 3)),
            _make_probe_bench("mc.b2@1", dataset="b2", step="1d", horizons=(1, 2, 3)),
            _make_probe_bench("mc.b2:B2_OOD_A", dataset="b2", step="1d", horizons=(1, 2, 3)),
        ]

    def test_prefer_probe_summary_never_downgrades_full_with_fast_subset(self) -> None:
        full_p = {"probe_pass_rate": 0.90, "probe_scope": "full", "sample_size": FULL_PROBE_SAMPLE_SIZE}
        fast_p = {"probe_pass_rate": 0.95, "probe_scope": "fast_subset", "sample_size": FAST_SCREEN_PROBE_SAMPLE_SIZE}
        kept = _prefer_probe_summary(full_p, fast_p)
        assert kept is not None
        self.assertEqual(kept["probe_scope"], "full")
        self.assertEqual(kept["sample_size"], FULL_PROBE_SAMPLE_SIZE)

        upgraded = _prefer_probe_summary(fast_p, full_p)
        assert upgraded is not None
        self.assertEqual(upgraded["probe_scope"], "full")
        self.assertEqual(upgraded["sample_size"], FULL_PROBE_SAMPLE_SIZE)

    def test_screen_templates_fast_scope_surfaces_omitted_probes_and_salvage_blocker(self) -> None:
        benches = self._make_8task_cross_domain_benches()
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _setup_tools(root, benches=benches, names=("a",), suite_gates=gates)
            vdir = root / "work" / "variants" / "v_fast"
            vdir.mkdir(parents=True, exist_ok=True)
            (vdir / "predictor.py").write_text(
                "V = 1\nclass Predictor:\n    def __init__(self, s): pass\n", encoding="utf-8"
            )
            fast_b = tools._fast_benches()
            self.assertEqual(len(fast_b), 4)
            fast_ids = {b.task.id for b in fast_b}
            omitted_ids = [b.task.id for b in benches if b.task.id not in fast_ids]
            self.assertEqual(len(omitted_ids), 4)

            inc_fast = {
                b.task.id: _ok_report(
                    0.20,
                    forecast_digest=f"inc_{b.task.id}",
                    probes={"probe_pass_rate": 0.85, "active_control_pass_rate": 0.85, "sample_size": 16},
                )
                for b in fast_b
            }
            cand_fast = {
                b.task.id: _ok_report(
                    0.28,
                    forecast_digest=f"cand_{b.task.id}",
                    probes={
                        "probe_pass_rate": 0.82,
                        "active_control_pass_rate": 0.82,
                        "active_control_total": 4,
                        "sample_size": 16,
                        "probe_scope": "fast_subset",
                    },
                )
                for b in fast_b
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_fast),
                patch.object(tools, "_judge_template", return_value=cand_fast),
                patch.object(evolver, "calibration_pre_stage", return_value=None),
            ):
                out = tools.screen_templates(["v_fast"], scope="fast")
            self.assertFalse(out["full_probe_verified"])
            self.assertEqual(sorted(out["omitted_probe_tasks"]), sorted(omitted_ids))
            v_item = out["variants"][0]
            self.assertEqual(v_item["probe_scope"], "fast_subset")
            self.assertFalse(v_item["full_probe_verified"])
            self.assertEqual(v_item["probe_tasks_evaluated"], 4)
            self.assertEqual(v_item["probe_tasks_total"], 8)
            self.assertEqual(sorted(v_item["omitted_probe_tasks"]), sorted(omitted_ids))
            self.assertIn("probe_subset_warning", v_item)
            self.assertIn(v_item["probe_subset_warning"], v_item.get("warnings") or [])

            # Salvaged fast-scope candidate MUST carry an unverified-probe blocker (never looks probe-clean!)
            self.assertEqual(len(tools._screened_salvage_candidates), 1)
            srec = tools._screened_salvage_candidates[0]
            self.assertFalse(srec["full_probe_verified"])
            self.assertTrue(srec["has_blockers"])
            self.assertTrue(any("全套件反事实探针验证" in b for b in srec["blockers"]), srec["blockers"])

    def test_check_candidate_and_collect_auto_upgrade_fast_subset_probes_and_catch_cd1_blindspot(self) -> None:
        """Exact CD1 Mode A seq=1987 regression: 82% fast vs 0% heating probes on omitted tasks -> REJECT."""

        benches = self._make_8task_cross_domain_benches()
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _setup_tools(root, benches=benches, names=("a",), suite_gates=gates)
            (root / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                "V = 2\nclass Predictor:\n    def __init__(self, s): pass\n", encoding="utf-8"
            )
            fast_ids = {b.task.id for b in tools._fast_benches()}
            inc_all = {
                b.task.id: _ok_report(
                    0.20,
                    forecast_digest=f"inc_{b.task.id}",
                    probes={
                        "probe_pass_rate": 0.90,
                        "active_control_pass_rate": 0.90,
                        "active_control_total": 4,
                        "sample_size": FULL_PROBE_SAMPLE_SIZE,
                        "probe_scope": "full",
                    },
                )
                for b in benches
            }
            # Simulate _judge_template returning fast_subset probes on 4 tasks and NO probes on the 4 omitted tasks
            partial_cand_reps = {
                b.task.id: _ok_report(
                    0.30,
                    forecast_digest=f"cand_{b.task.id}",
                    probes=(
                        {
                            "probe_pass_rate": 0.82,
                            "active_control_pass_rate": 0.82,
                            "active_control_total": 4,
                            "sample_size": FAST_SCREEN_PROBE_SAMPLE_SIZE,
                            "probe_scope": "fast_subset",
                        }
                        if b.task.id in fast_ids
                        else None
                    ),
                )
                for b in benches
            }
            upgraded_calls: list[tuple[str, int]] = []

            def fake_full_probes(bench_i, _tpl, _stg, _rt, *, sample_size=32, **_kw):
                upgraded_calls.append((bench_i.task.id, int(sample_size)))
                if bench_i.task.id in fast_ids:
                    return {
                        "probe_pass_rate": 0.82,
                        "passed": True,
                        "evaluated": 4,
                        "passed_count": 3,
                        "active_control_pass_rate": 0.82,
                        "active_control_total": 4,
                        "sample_size": sample_size,
                    }
                # Omitted tasks fail counterfactual heating probes (CD1 seq=1987: 69.2% full, 0% omitted!)
                return {
                    "probe_pass_rate": 0.50,
                    "passed": False,
                    "evaluated": 4,
                    "passed_count": 2,
                    "failed": ["heating_to_temp"],
                    "active_control_pass_rate": 0.0,
                    "active_control_total": 2,
                    "sample_size": sample_size,
                }

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_all),
                patch.object(tools, "_judge_template", side_effect=lambda *_a, **_kw: {
                    k: dict(v) for k, v in partial_cand_reps.items()
                }),
                patch.object(evolver, "run_program_counterfactual_probes", side_effect=fake_full_probes),
                patch.object(evolver, "probe_future_sensitivity_warnings", return_value=[]),
            ):
                chk = tools.check_candidate("a")
            # Auto-upgrade MUST have run ALL 8 tasks at FULL_PROBE_SAMPLE_SIZE (32)!
            self.assertEqual(len(upgraded_calls), 8)
            self.assertTrue(all(sz == FULL_PROBE_SAMPLE_SIZE for _, sz in upgraded_calls))
            self.assertTrue(chk["smoke"]["full_probe_verified"])
            self.assertEqual(chk["smoke"]["probe_verification"]["evaluated_tasks"], 8)
            self.assertEqual(chk["smoke"]["probe_verification"]["total_probe_tasks"], 8)
            self.assertEqual(len(chk["smoke"]["probe_verification"]["upgraded_tasks"]), 8)
            # And the revealed omitted-task probe failure MUST hard-block candidate promotion!
            self.assertFalse(chk["ok"])
            self.assertEqual(chk["status"], "invalid")
            self.assertTrue(any("反事实物理单调性探针门控未通过" in p for p in chk["problems"]), chk["problems"])

            # Now simulate full-suite probes passing cleanly on ALL 8 tasks -> MUST PASS!
            upgraded_calls.clear()

            def fake_full_probes_ok(bench_i, _tpl, _stg, _rt, *, sample_size=32, **_kw):
                upgraded_calls.append((bench_i.task.id, int(sample_size)))
                return {
                    "probe_pass_rate": 0.92,
                    "passed": True,
                    "evaluated": 4,
                    "passed_count": 4,
                    "active_control_pass_rate": 0.92,
                    "active_control_total": 4,
                    "sample_size": sample_size,
                }

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_all),
                patch.object(tools, "_judge_template", side_effect=lambda *_a, **_kw: {
                    k: dict(v) for k, v in partial_cand_reps.items()
                }),
                patch.object(evolver, "run_program_counterfactual_probes", side_effect=fake_full_probes_ok),
                patch.object(evolver, "probe_future_sensitivity_warnings", return_value=[]),
            ):
                chk_ok = tools.check_candidate("a")
            self.assertTrue(chk_ok["ok"], chk_ok.get("problems"))
            self.assertTrue(chk_ok["smoke"]["full_probe_verified"])
            self.assertEqual(chk_ok["smoke"]["probe_verification"]["unverified_tasks"], [])

    def test_check_candidate_fails_closed_when_omitted_probe_task_remains_unverified(self) -> None:
        benches = self._make_8task_cross_domain_benches()[:2]
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _setup_tools(root, benches=benches, names=("a",), suite_gates=gates)
            (root / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                "V = 3\nclass Predictor:\n    def __init__(self, s): pass\n", encoding="utf-8"
            )
            inc_all = {
                b.task.id: _ok_report(
                    0.20,
                    forecast_digest=f"inc_{b.task.id}",
                    probes={"probe_pass_rate": 0.90, "active_control_pass_rate": 0.90, "sample_size": 32},
                )
                for b in benches
            }
            cand_partial = {
                benches[0].task.id: _ok_report(
                    0.30,
                    forecast_digest="cand_0",
                    probes={"probe_pass_rate": 0.95, "active_control_pass_rate": 0.95, "sample_size": 32},
                ),
                benches[1].task.id: _ok_report(0.30, forecast_digest="cand_1", probes=None),
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_all),
                patch.object(tools, "_judge_template", side_effect=lambda *_a, **_kw: {
                    k: dict(v) for k, v in cand_partial.items()
                }),
                patch.object(evolver, "run_program_counterfactual_probes", side_effect=RuntimeError("probe timeout")),
                patch.object(evolver, "probe_future_sensitivity_warnings", return_value=[]),
            ):
                chk = tools.check_candidate("a")
            self.assertFalse(chk["ok"])
            self.assertFalse(chk["smoke"]["full_probe_verified"])
            self.assertEqual(chk["smoke"]["probe_verification"]["unverified_tasks"], [benches[1].task.id])
            self.assertTrue(
                any("全套件反事实探针验证未完成" in p for p in chk["problems"]),
                chk["problems"],
            )

    def test_collect_independently_upgrades_and_blocks_omitted_probe_failure(self) -> None:
        """Even if check_candidate was never called, collect() MUST auto-upgrade omitted probes and fail closed."""

        benches = self._make_8task_cross_domain_benches()[:4]
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = _setup_tools(root, benches=benches, names=("a",), suite_gates=gates)
            (root / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                "V = 4\nclass Predictor:\n    def __init__(self, s): pass\n", encoding="utf-8"
            )
            inc_all = {
                b.task.id: _ok_report(
                    0.20,
                    forecast_digest=f"inc_{b.task.id}",
                    probes={"probe_pass_rate": 0.90, "active_control_pass_rate": 0.90, "sample_size": 32},
                )
                for b in benches
            }
            partial_cand = {
                b.task.id: _ok_report(
                    0.32,
                    forecast_digest=f"cand_{b.task.id}",
                    probes=(
                        {
                            "probe_pass_rate": 0.95,
                            "active_control_pass_rate": 0.95,
                            "sample_size": FAST_SCREEN_PROBE_SAMPLE_SIZE,
                            "probe_scope": "fast_subset",
                        }
                        if idx < 2
                        else None
                    ),
                )
                for idx, b in enumerate(benches)
            }
            upgraded_tasks: list[str] = []

            def fake_probes(bench_i, _tpl, _stg, _rt, *, sample_size=32, **_kw):
                upgraded_tasks.append(bench_i.task.id)
                ok_probe = bench_i.task.id in {benches[0].task.id, benches[1].task.id}
                return {
                    "probe_pass_rate": 0.92 if ok_probe else 0.30,
                    "passed": ok_probe,
                    "evaluated": 4,
                    "passed_count": 4 if ok_probe else 1,
                    "failed": [] if ok_probe else ["heating_to_temp"],
                    "active_control_pass_rate": 0.92 if ok_probe else 0.0,
                    "active_control_total": 2,
                    "sample_size": sample_size,
                }

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_all),
                patch.object(tools, "_judge_template", side_effect=lambda *_a, **_kw: {
                    k: dict(v) for k, v in partial_cand.items()
                }),
                patch.object(evolver, "run_program_counterfactual_probes", side_effect=fake_probes),
                patch.object(evolver, "probe_future_sensitivity_warnings", return_value=[]),
            ):
                collected = {item["name"]: item for item in tools.collect()}
            self.assertEqual(len(upgraded_tasks), 4)
            self.assertFalse(collected["a"]["ok"])
            self.assertTrue(
                any("反事实物理单调性探针门控未通过" in p for p in collected["a"]["problems"]),
                collected["a"]["problems"],
            )


# ---------------------------------------------------------------------------
# 3. Mode B Evolver Plumbing (control_blind, Pre-Adoption blend_ref, Multi-Scale & Bridges)
# ---------------------------------------------------------------------------


class TestV33ModeBEvolverPlumbing(unittest.TestCase):
    def test_3a_explicit_control_blind_true_always_honored_via_param_config_and_feature_schema(self) -> None:
        bench = _make_action_bench(task_id="v33.cb@1", dataset="g1", days=20, seed_val=31)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "arts")
            seen_calls: list[dict] = []

            class _FakeBroker:
                def train_standalone(self, **kwargs):
                    seen_calls.append(dict(kwargs))
                    wp = root / f"w_{len(seen_calls)}.npz"
                    np.savez(wp, w=np.zeros((1,), dtype=np.float32))
                    mf = art_store.save(
                        name=kwargs["name"],
                        kind=kwargs["kind"],
                        trainer=kwargs["trainer"],
                        weights=wp,
                        weights_filename="weights.npz",
                        config=kwargs["config"],
                        train_tasks=kwargs["train_tasks"],
                        max_stage=kwargs["max_stage"],
                        feature_schema=kwargs["feature_schema"],
                        metrics={"device_used": "cpu"},
                    )
                    return {"artifact_digest": mf["digest"], "manifest": mf}

            enabled = tuple(sorted(BUILTIN_FUTURE_CONDITIONED_SEQUENCE_TRAINERS))
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=enabled,
                    model_max_trains_per_gen=12,
                ),
                run_id="evo:v33_cb",
                generation=1,
                artifacts=art_store,
                broker=_FakeBroker(),
            )
            tools = _setup_tools(root / "w", benches=[bench], model_context=ctx)

            with patch.object(tools, "_evaluate_probe_template", return_value={"status": "ok", "mean": 0.15}):
                # 1) Explicit top-level control_blind=True on dlinear_revin
                r1 = tools.train_standalone_model(
                    "dl_param", "sequence_forecaster", "dlinear_revin", control_blind=True
                )
                # 2) Explicit config={"control_blind": True} on dlinear_revin (previously silently overridden!)
                r2 = tools.train_standalone_model(
                    "dl_cfg",
                    "sequence_forecaster",
                    "dlinear_revin",
                    config={"control_blind": True, "seed": 2},
                )
                # 3) Explicit feature_schema={"control_blind": True} on itransformer_revin
                r3 = tools.train_standalone_model(
                    "it_fs",
                    "sequence_forecaster",
                    "itransformer_revin",
                    feature_schema={"control_blind": True},
                    config={"seed": 3},
                )
                # 4) Explicit config={"control_blind": True} with action_monotonicity still honors explicit True!
                r4 = tools.train_standalone_model(
                    "tx_cfg_mono",
                    "sequence_forecaster",
                    "timexer_revin",
                    config={"control_blind": True, "action_monotonicity": -1, "seed": 4},
                )
                # 5) Conflicting config vs feature_schema raises ToolError (fail fast!)
                with self.assertRaises(ToolError) as cm_conf:
                    tools.train_standalone_model(
                        "dl_conflict",
                        "sequence_forecaster",
                        "dlinear_revin",
                        config={"control_blind": True},
                        feature_schema={"control_blind": False},
                    )
                self.assertIn("conflicting control_blind", str(cm_conf.exception))

            for idx, res in enumerate((r1, r2, r3, r4)):
                self.assertTrue(res["control_blind"], f"call {idx} lost explicit control_blind=True")
                self.assertTrue(seen_calls[idx]["control_blind"], f"broker kwarg control_blind missing on {idx}")
                self.assertTrue(seen_calls[idx]["config"]["control_blind"], f"config control_blind missing on {idx}")
                self.assertTrue(
                    seen_calls[idx]["feature_schema"]["control_blind"],
                    f"feature_schema control_blind missing on {idx}",
                )

            # Verify multivariate sequence probe template honors control_blind=True structurally!
            probe_tpl = root / "mv_probe_tpl"
            EvolverTools._render_artifact_probe_template(
                probe_tpl,
                "a" * 64,
                "sequence_forecaster",
                "art_mv",
                is_sequence=True,
                channel_independent=False,
                feature_schema={
                    "control_blind": True,
                    "shared_targets": ["y0"],
                    "shared_exog": ["exog_env"],
                    "shared_future_columns": ["exog_env", "act_ctrl"],
                    "future_specs": [
                        {"name": "exog_env", "role": "environment"},
                        {"name": "act_ctrl", "role": "action"},
                    ],
                },
            )
            rendered = (probe_tpl / "predictor.py").read_text(encoding="utf-8")
            self.assertIn("CONTROL_BLIND = True", rendered)
            self.assertIn("def _blind_future(self, future):", rendered)

    def test_3b_pre_adoption_cold_start_anchors_blend_ref_to_working_candidate_and_draft(self) -> None:
        bench = _make_action_bench(
            task_id="v33.blend@1",
            dataset="g1",
            horizons=(1, 3),
            days=60,
            seed_val=43,
            with_probes=True,
        )
        strong_working_code = (
            "import numpy as np\n"
            "class Predictor:\n"
            "    def __init__(self, spec): self.spec = spec\n"
            "    def fit(self, history, future=None): return None\n"
            "    def forecast(self, history, future=None):\n"
            "        ex = np.zeros(24) if future is None else "
            "np.nan_to_num(np.asarray(future['exog_env'], dtype=float), nan=0.0)\n"
            "        ac = np.zeros(24) if future is None else "
            "np.nan_to_num(np.asarray(future['act_ctrl'], dtype=float), nan=0.0)\n"
            "        out = {}\n"
            "        for t in self.spec['targets']:\n"
            "            out[t] = [float(10.0 + 0.8 * ex[min(h - 1, len(ex) - 1)] "
            "- 1.5 * ac[min(h - 1, len(ac) - 1)]) for h in self.spec['horizons']]\n"
            "        return out\n"
        )
        probe_code = (
            "import numpy as np\n"
            "class Predictor:\n"
            "    def __init__(self, spec): self.spec = spec\n"
            "    def fit(self, history, future=None): return None\n"
            "    def forecast(self, history, future=None):\n"
            "        ex = np.zeros(24) if future is None else "
            "np.nan_to_num(np.asarray(future['exog_env'], dtype=float), nan=0.0)\n"
            "        return {t: [float(10.0 + 0.75 * ex[min(h - 1, len(ex) - 1)]) "
            "for h in self.spec['horizons']] for t in self.spec['targets']}\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt = discover_runtime()
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(model_tools_enabled=True, model_pretrained_enabled=False, model_training_enabled=True),
                run_id="evo:v33_blend",
                generation=1,
                artifacts=ArtifactStore(root / "arts"),
            )
            # Case 1: Pre-adoption (incumbent=seed, archived={}) + working candidate a -> candidate:a
            tools = _setup_tools(
                root / "ws_cand",
                benches=[bench],
                incumbent=seed(),
                archived={},
                names=("a",),
                model_context=ctx,
                runtime=rt,
            )
            (root / "ws_cand" / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                strong_working_code, encoding="utf-8"
            )
            probe_tpl = root / "probe_tpl"
            probe_tpl.mkdir(parents=True)
            (probe_tpl / "predictor.py").write_text(probe_code, encoding="utf-8")

            res_cand = tools._evaluate_probe_template(
                probe_tpl,
                label="artifact:ctrl_blind_v1",
                scope="full",
                run_probes=True,
                evaluate_blend_gates=True,
            )
            self.assertEqual(res_cand["status"], "ok")
            self.assertEqual(res_cand["blend_ref_version"], "candidate:a")
            self.assertEqual(res_cand["blend_ref_source"], "working_template")
            self.assertGreater(res_cand["blend_ref_score"], 0.10)
            self.assertFalse(res_cand.get("blend_ref_is_naive", False))
            self.assertGreaterEqual(res_cand.get("blend_probe_pass_rate", 0.0), 0.75)

            # Case 2: Pre-adoption (incumbent=seed, archived={}, no candidate edits) + draft -> draft anchor
            draft_dir = root / "draft_store" / "g1a-working"
            (draft_dir / "template").mkdir(parents=True)
            (draft_dir / "template" / "predictor.py").write_text(strong_working_code, encoding="utf-8")
            draft_rec = {
                "draft_id": "g1a-working",
                "label": "draft:g1a-working",
                "template_dir": str(draft_dir / "template"),
                "template_digest": evolver.template_digest(draft_dir / "template"),
                "local_score": 0.55,
            }
            tools_draft = _setup_tools(
                root / "ws_draft",
                benches=[bench],
                incumbent=seed(),
                archived={},
                drafts=[draft_rec],
                names=("a",),
                model_context=ctx,
                runtime=rt,
            )
            res_draft = tools_draft._evaluate_probe_template(
                probe_tpl,
                label="artifact:ctrl_blind_v2",
                scope="full",
                run_probes=True,
                evaluate_blend_gates=True,
            )
            self.assertEqual(res_draft["status"], "ok")
            self.assertEqual(res_draft["blend_ref_version"], "draft:g1a-working")
            self.assertEqual(res_draft["blend_ref_source"], "working_template")
            self.assertGreater(res_draft["blend_ref_score"], 0.10)

            # Case 3: Pure naive cold start (no archive, working edits, or drafts) -> blend_ref_is_naive warning
            tools_naive = _setup_tools(
                root / "ws_naive",
                benches=[bench],
                incumbent=seed(),
                archived={},
                names=("a",),
                model_context=ctx,
                runtime=rt,
            )
            res_naive = tools_naive._evaluate_probe_template(
                probe_tpl,
                label="artifact:ctrl_blind_v3",
                scope="full",
                run_probes=False,
                evaluate_blend_gates=False,
            )
            self.assertEqual(res_naive["status"], "ok")
            self.assertEqual(res_naive["blend_ref_source"], "incumbent")
            self.assertTrue(res_naive.get("blend_ref_is_naive"))
            self.assertIn("blend_ref_warning", res_naive)

    def test_3c_multi_scale_cadence_regime_awareness_and_regime_step_partitioning(self) -> None:
        b_gh = _make_action_bench(
            task_id="cd1.gh@1", dataset="gh", step="1h", horizons=(1, 6, 24), season_steps=24, days=28, seed_val=11
        )
        b_mc = _make_action_bench(
            task_id="cd1.mc@1", dataset="mc", step="1d", horizons=(1, 2, 3), season_steps=1, days=600, seed_val=12
        )
        reg = _describe_cadence_regimes([b_gh, b_mc])
        self.assertTrue(reg["heterogeneous"])
        self.assertEqual(reg["distinct_steps"], ["1d", "1h"])
        self.assertEqual(len(reg["regimes"]), 2)
        self.assertIn("regime_step", reg["multi_scale_warning"])

        schema_preview = _build_train_prefix_schema_preview([b_gh, b_mc])
        self.assertTrue(schema_preview["cadence_regimes"]["heterogeneous"])
        self.assertIn("multi_scale_warning", schema_preview)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "arts")
            seen_train_tasks: list[list[str]] = []
            seen_eval_benches: list[list[str] | None] = []

            class _FakeBroker:
                def train_standalone(self, **kwargs):
                    seen_train_tasks.append(list(kwargs["train_tasks"]))
                    wp = root / f"w_{len(seen_train_tasks)}.npz"
                    np.savez(wp, w=np.zeros((1,), dtype=np.float32))
                    mf = art_store.save(
                        name=kwargs["name"],
                        kind=kwargs["kind"],
                        trainer=kwargs["trainer"],
                        weights=wp,
                        weights_filename="weights.npz",
                        config=kwargs["config"],
                        train_tasks=kwargs["train_tasks"],
                        max_stage=kwargs["max_stage"],
                        feature_schema=kwargs["feature_schema"],
                        metrics={"device_used": "cpu"},
                    )
                    return {"artifact_digest": mf["digest"], "manifest": mf}

            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("dlinear_revin",),
                    model_max_trains_per_gen=6,
                ),
                run_id="evo:v33_ms",
                generation=1,
                artifacts=art_store,
                broker=_FakeBroker(),
            )
            tools = _setup_tools(root / "w", benches=[b_gh, b_mc], model_context=ctx)

            # list_model_tools surfaces cadence_regimes and multi_scale_warning
            with patch.object(evolver, "_acquired_resources_snapshot", return_value={
                "acquired_models_dir": "/opt/acq", "packages": [], "models": [],
            }):
                lmt = tools.list_model_tools()
            self.assertTrue(lmt["cadence_regimes"]["heterogeneous"])
            self.assertIn("multi_scale_warning", lmt)

            def fake_eval_probe(_tpl_dir, **kw):
                eb = kw.get("eval_benches")
                seen_eval_benches.append([b.task.id for b in eb] if eb is not None else None)
                return {"status": "ok", "mean": 0.22}

            with patch.object(tools, "_evaluate_probe_template", side_effect=fake_eval_probe):
                # 1) Unpartitioned heterogeneous sequence training emits multi_scale_regime_warning
                r_pooled = tools.train_standalone_model(
                    "seq_pooled", "sequence_forecaster", "dlinear_revin", config={"seed": 1}
                )
                self.assertEqual(r_pooled["train_tasks"], ["cd1.gh@1", "cd1.mc@1"])
                self.assertIn("multi_scale_regime_warning", r_pooled)
                self.assertIsNone(seen_eval_benches[-1])

                # 2) Partitioned regime_step="1h" trains & evaluates strictly on 1h subset with NO multi-scale warning
                r_1h = tools.train_standalone_model(
                    "seq_hourly", "sequence_forecaster", "dlinear_revin", regime_step="1h", config={"seed": 2}
                )
                self.assertEqual(r_1h["train_tasks"], ["cd1.gh@1"])
                self.assertEqual(r_1h["regime_step"], "1h")
                self.assertNotIn("multi_scale_regime_warning", r_1h)
                self.assertEqual(seen_eval_benches[-1], ["cd1.gh@1"])

                # 3) Partitioned regime_step="1d" trains & evaluates strictly on 1d subset
                r_1d = tools.train_standalone_model(
                    "seq_daily", "sequence_forecaster", "dlinear_revin", regime_step="1d", config={"seed": 3}
                )
                self.assertEqual(r_1d["train_tasks"], ["cd1.mc@1"])
                self.assertEqual(r_1d["regime_step"], "1d")
                self.assertEqual(seen_eval_benches[-1], ["cd1.mc@1"])

                # 4) Invalid regime_step raises clear ToolError listing available steps
                with self.assertRaises(ToolError) as cm_step:
                    tools.train_standalone_model(
                        "seq_bad", "sequence_forecaster", "dlinear_revin", regime_step="5m"
                    )
                self.assertIn("1d", str(cm_step.exception))
                self.assertIn("1h", str(cm_step.exception))

    def test_3c_discovery_to_build_acquired_bridge_contract_surfacing(self) -> None:
        snap = {
            "acquired_models_dir": "/opt/ecogym/acquired_models",
            "packages": [
                {"name": "chronos-forecasting", "spec": "chronos-forecasting==3.0.0", "version": "3.0.0"},
                {"name": "neuralforecast", "spec": "neuralforecast==3.4.1", "version": "3.4.1"},
                {"name": "GreenLight", "spec": "GreenLight==2.0.7", "version": "2.0.7"},
            ],
            "models": [
                {"repo_id": "amazon/chronos-2", "local_path": "/opt/ecogym/acquired_models/amazon__chronos-2"},
                {
                    "repo_id": "custom-org/unbridged-tsfm",
                    "local_path": "/opt/ecogym/acquired_models/custom-org__unbridged-tsfm",
                },
            ],
        }
        bridge = _classify_acquired_resource_bridges(snap)
        pkgs_by_name = {p["name"]: p for p in bridge["packages"]}
        mods_by_repo = {m["repo_id"]: m for m in bridge["models"]}

        # chronos-forecasting + amazon/chronos-2 -> bridged and unlocked!
        self.assertEqual(pkgs_by_name["chronos-forecasting"]["bridge_status"], "catalog_pretrained_ready")
        self.assertFalse(pkgs_by_name["chronos-forecasting"]["predictor_importable"])
        self.assertIn("chronos2_cov", pkgs_by_name["chronos-forecasting"]["bridged_model_ids"])
        self.assertEqual(mods_by_repo["amazon/chronos-2"]["bridge_status"], "ecogym_models_unlocked")
        self.assertIn("chronos2_cov", mods_by_repo["amazon/chronos-2"]["unlocked_model_ids"])

        # neuralforecast & GreenLight -> model-python sandbox only (unbridged, NOT importable in predictor.py!)
        self.assertEqual(pkgs_by_name["neuralforecast"]["bridge_status"], "model_python_sandbox_only")
        self.assertFalse(pkgs_by_name["neuralforecast"]["predictor_importable"])
        self.assertEqual(pkgs_by_name["GreenLight"]["bridge_status"], "model_python_sandbox_only")
        self.assertIn("neuralforecast", bridge["unbridged_packages"])
        self.assertIn("GreenLight", bridge["unbridged_packages"])

        # Custom unbridged weights -> weights_sandbox_only
        self.assertEqual(mods_by_repo["custom-org/unbridged-tsfm"]["bridge_status"], "weights_sandbox_only")
        self.assertIn("custom-org/unbridged-tsfm", bridge["sandbox_only_weights"])

        # Rendered acquired_resources.md surfaces bridge status table & Build execution contract summary
        md = render_acquired_resources_md(snap, acquire_enabled=True)
        self.assertIn("`ecogym_models` 桥接状态与执行契约", md)
        self.assertIn("执行契约摘要（Build 阶段防空转必读）", md)
        self.assertIn("neuralforecast", md)
        self.assertIn("chronos2_cov", md)
        self.assertIn("custom-org/unbridged-tsfm", md)

        # list_model_tools + install_model_package + download_model_weights surface bridge metadata
        bench = synthetic_bench(
            task=synthetic_task(id="v33.br@1", dataset="g1"),
            frame=synthetic_frame(days=20, seed=5),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    model_acquire_enabled=True,
                ),
                run_id="evo:v33_br",
                generation=1,
                artifacts=ArtifactStore(root / "arts"),
            )
            tools = _setup_tools(root / "w", benches=[bench], model_context=ctx)
            tools.runtime = SimpleNamespace(python="python3", model_python=Path("/usr/bin/python3"))

            with patch.object(evolver, "_acquired_resources_snapshot", return_value=snap):
                lmt = tools.list_model_tools()
            self.assertIn("acquired_bridge_summary", lmt)
            self.assertIn("neuralforecast", lmt["acquired_bridge_summary"]["unbridged_packages"])
            self.assertIn("custom-org/unbridged-tsfm", lmt["acquired_bridge_summary"]["sandbox_only_weights"])

            fake_acq = SimpleNamespace(
                install_model_package=lambda pkgs, **_kw: {
                    "ok": True,
                    "packages": list(pkgs),
                    "installed_versions": {"neuralforecast": "3.4.1"},
                    "import_smoke": {"passed": True, "status": "passed"},
                },
                download_model_weights=lambda repo, **_kw: {
                    "ok": True,
                    "repo_id": repo,
                    "local_path": "/opt/acq/custom-org__unbridged-tsfm",
                    "size_mb": 42.0,
                    "files_count": 3,
                    "cached": False,
                },
                acquired_repo_ids=lambda: frozenset(),
            )
            empty_snap = {"acquired_models_dir": "/opt/acq", "packages": [], "models": []}
            with (
                patch.object(evolver, "_import_acquire_module", return_value=fake_acq),
                patch.object(evolver, "_acquired_resources_snapshot", return_value=empty_snap),
            ):
                pkg_res = tools.install_model_package(["neuralforecast==3.4.1"], reason="test unbridged")
                wt_res = tools.download_model_weights("custom-org/unbridged-tsfm", reason="test sandbox weights")
            self.assertEqual(pkg_res["bridge_status"], "model_python_sandbox_only")
            self.assertFalse(pkg_res["predictor_importable"])
            self.assertIn("bridge_warning", pkg_res)
            self.assertEqual(wt_res["bridge_status"], "weights_sandbox_only")
            self.assertFalse(wt_res["predictor_importable"])
            self.assertIn("bridge_warning", wt_res)

        # brief() surfaces BOTH multi-scale regime notice AND acquired bridge contract guidance
        b_gh = _make_action_bench(
            task_id="cd1.gh@1", dataset="gh", step="1h", horizons=(1, 6, 24), season_steps=24, days=28, seed_val=21
        )
        b_mc = _make_action_bench(
            task_id="cd1.mc@1", dataset="mc", step="1d", horizons=(1, 2, 3), season_steps=1, days=600, seed_val=22
        )
        suite = SuiteSpec(
            id="cd1.test@1",
            title="Cross-domain test",
            train=(b_gh.task.id, b_mc.task.id),
            holdout=(),
            gates=SuiteGates(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            ctx_b = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    model_acquire_enabled=True,
                ),
                run_id="evo:v33_brief",
                generation=1,
                artifacts=ArtifactStore(Path(tmp) / "arts"),
            )
            brief_md = evolver.brief(
                generation=1,
                suite=suite,
                tasks=[b_gh.task, b_mc.task],
                benches={b_gh.task.id: b_gh, b_mc.task.id: b_mc},
                names=("a", "b"),
                repeats=1,
                episode_minutes=10.0,
                episode_tokens=100_000,
                model=None,
                incumbent=seed(),
                limits=Limits(),
                forbidden=(),
                minutes=30.0,
                tokens=200_000,
                deadline=clock.now() + 1800.0,
                model_context=ctx_b,
                has_acquired_resources=True,
                model_acquire_enabled=True,
            )
        self.assertIn("regime_step", brief_md)
        self.assertIn("多尺度异质采样/步长预警", brief_md)
        self.assertIn("regime_step='1d'/regime_step='1h'", brief_md)
        self.assertIn("acquired_resources.md", brief_md)
        self.assertIn("桥接状态", brief_md)


if __name__ == "__main__":
    unittest.main()
