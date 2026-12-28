"""V37 WS-3 end-to-end integration tests across diff_policy, evolver, loop, evidence, and verify.

Covers:
1. ``LAYOUT`` preserves ``modules/`` and ``reset_candidate(scope="template"|"full")`` preserves vs resets ``modules/``.
2. ``diff_policy.classify_candidate_diff`` and ``loop`` fast-track routing:
   - ``modules/`` with ``scope="predictor"`` only stays fast-track eligible (alone or with ``template/``/bounded doc);
   - ``scope="agent_tool"`` / ``"shared"`` / ``"audit_rule"`` disables template-only fast-track and marks
     ``substantive_non_template_diff=True`` (never treated as trivial prose).
3. ``EvolverTools.check_candidate`` end-to-end with live sandbox confinement:
   - Valid Mode A capability modules (``predictor`` + ``agent_tool`` + ``audit_rule``) pass validation,
     sandbox contract tests, and black-box schema-renaming invariance probe.
   - Column-name-patching predictor FAILS ``check_candidate`` via black-box schema-renaming invariance probe.
   - Module with Mode B import, target stem leak, or failing contract test FAILS ``check_candidate``.
   - Predictor with AST patch smells or incomplete attribution emits non-blocking ``warnings`` while passing.
4. ``screen_templates`` surfaces ``gain_concentration`` telemetry and single-task patch warning.
5. ``loop.py`` / ``evidence.py`` / ``brief()`` propagate ``episode_finished`` ``module_telemetry`` into
   ``evidence/modules.md`` and surface the ``modules.md`` pointer only when modules exist.
6. ``verify.py`` ``_template_direct_look`` / ``_extract_template_direct`` / ``judge_program`` execute a
   stored harness whose ``template/predictor.py`` calls ``harness_modules.invoke(...)`` end-to-end.
"""

from __future__ import annotations

import os
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.agent import AgentSpec
from ecogym.episodes.judge import Limits, judge_program
from ecogym.episodes.sandbox import SandboxUnavailable, discover_runtime
from ecogym.evolution import diff_policy, evidence, evolver, loop, verify
from ecogym.evolution.evolver import EvolverTools, brief, evolver_follow_up
from ecogym.harness import Harness, diff, fork, normalize, store, write_meta
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.task.spec import Target
from ecogym.task.suite import SuiteGates, SuiteSpec

from .helpers import synthetic_bench

_CLEAN_PREDICTOR = textwrap.dedent(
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
                finite = vals[np.isfinite(vals)]
                self.means[col] = float(np.mean(finite)) if len(finite) else 0.0

        def forecast(self, history, future=None):
            out = {}
            for col in self.targets:
                vals = history[col].to_numpy(dtype=float)
                finite = vals[np.isfinite(vals)]
                last = float(finite[-1]) if len(finite) else self.means.get(col, 0.0)
                mu = self.means.get(col, last)
                out[col] = [0.75 * last + 0.25 * mu for _ in self.horizons]
            return out
    """
)

_MOD_PREDICTOR = textwrap.dedent(
    """\
    import numpy as np
    from harness_modules import invoke


    class Predictor:
        def __init__(self, spec):
            self.spec = spec
            self.targets = list(spec["targets"])
            self.horizons = list(spec["horizons"])
            self.means = {}

        def fit(self, history, future=None):
            for col in self.targets:
                vals = history[col].to_numpy(dtype=float)
                finite = vals[np.isfinite(vals)]
                self.means[col] = float(np.mean(finite)) if len(finite) else 0.0

        def forecast(self, history, future=None):
            out = {}
            for col in self.targets:
                vals = history[col].to_numpy(dtype=float)
                finite = vals[np.isfinite(vals)]
                last = float(finite[-1]) if len(finite) else self.means.get(col, 0.0)
                mu = self.means.get(col, last)
                blended = invoke("damped_anchor", last=last, mean=mu, weight=0.7)
                out[col] = [float(blended) for _ in self.horizons]
            return out
    """
)


def _write_module(
    harness_root: Path,
    mod_id: str,
    *,
    scope: str = "predictor",
    kind: str = "calibrator",
    impl_src: str | None = None,
    test_src: str | None = None,
    summary: str = "Deterministic generic rule primitive",
    entrypoint: str = "impl:run",
) -> Path:
    mod_dir = harness_root / "modules" / mod_id
    mod_dir.mkdir(parents=True, exist_ok=True)
    toml_txt = textwrap.dedent(
        f"""\
        schema = "ecogym.module/1"
        id = "{mod_id}"
        version = 1
        kind = "{kind}"
        scope = "{scope}"
        summary = "{summary}"
        entrypoint = "{entrypoint}"
        timeout_ms = 2000
        requires = ["numpy"]

        [contract]
        inputs = "numeric scalars or structured summary"
        outputs = "deterministic numeric or warning list"
        deterministic = true
        causal = true
        domain_agnostic = true

        [attribution]
        root_cause_class = "nonstationarity_drift"
        mechanism = "Mean-reversion shrinkage reduces drift extrapolation variance across horizons"
        generalization_scope = "Any continuous time-series target with finite history"
        why_not_patch = "Operates solely on dimensionless numeric inputs without column-name assumptions"
        evidence_refs = ["triage.md"]
        """
    )
    (mod_dir / "module.toml").write_text(toml_txt, encoding="utf-8")
    if impl_src is None:
        if scope == "audit_rule":
            impl_src = textwrap.dedent(
                """\
                def run(summary, selection, files):
                    warns = []
                    if isinstance(summary, dict) and float(summary.get("coverage", 1.0)) < 1.0:
                        warns.append("coverage below 1.0")
                    return warns
                """
            )
        elif scope == "agent_tool":
            impl_src = textwrap.dedent(
                """\
                import numpy as np


                def run(values):
                    arr = np.asarray(values, dtype=float)
                    finite = arr[np.isfinite(arr)]
                    return {"n": int(len(finite)), "mean": float(np.mean(finite)) if len(finite) else 0.0}
                """
            )
        else:
            impl_src = textwrap.dedent(
                """\
                def run(last, mean, weight=0.7):
                    w = max(0.0, min(1.0, float(weight)))
                    return w * float(last) + (1.0 - w) * float(mean)
                """
            )
    if test_src is None:
        if scope == "audit_rule":
            test_src = textwrap.dedent(
                """\
                from impl import run

                assert run({"coverage": 1.0}, {}, []) == []
                assert len(run({"coverage": 0.5}, {}, [])) == 1
                """
            )
        elif scope == "agent_tool":
            test_src = textwrap.dedent(
                """\
                from impl import run

                res = run([1.0, 2.0, 3.0])
                assert res["n"] == 3 and abs(res["mean"] - 2.0) < 1e-12
                """
            )
        else:
            test_src = textwrap.dedent(
                """\
                from impl import run

                assert abs(run(10.0, 0.0, 0.7) - 7.0) < 1e-12
                assert abs(run(10.0, 0.0, 0.7) - run(10.0, 0.0, 0.7)) < 1e-12
                """
            )
    (mod_dir / "impl.py").write_text(impl_src, encoding="utf-8")
    (mod_dir / "contract_test.py").write_text(test_src, encoding="utf-8")
    return mod_dir


def _make_harness(
    path: Path,
    *,
    name: str = "seed",
    predictor: str = _CLEAN_PREDICTOR,
    instructions: str = "Use walk_forward/1 multi-window validation.\n",
    lessons: str = "# Lessons\n- Baseline recorded.\n",
) -> Harness:
    path.mkdir(parents=True, exist_ok=True)
    (path / "instructions.md").write_text(instructions, encoding="utf-8")
    (path / "memory").mkdir(exist_ok=True)
    (path / "memory" / "lessons.md").write_text(lessons, encoding="utf-8")
    (path / "template").mkdir(exist_ok=True)
    (path / "template" / "predictor.py").write_text(predictor, encoding="utf-8")
    write_meta(
        path,
        name=name,
        summary=f"summary {name}",
        parent="0" * 64,
        author="test",
        agent=AgentSpec(model="deepseek-chat"),
    )
    return normalize(path, name=name, parent="0" * 64, author="test")


def _make_stub_bench(
    task_id: str = "synth.t1@1",
    *,
    dataset: str = "grp_a",
    target_name: str = "metric_alpha",
) -> SimpleNamespace:
    task = SimpleNamespace(
        id=task_id,
        dataset=dataset,
        step="1h",
        season_steps=24,
        target_names=[target_name],
        targets=[Target(target_name, 1.0)],
        horizons=[1, 6],
        max_horizon=6,
        history_steps=24,
        block_steps=24,
        protocol=SimpleNamespace(embargo=0, min_history_finite=None),
        episodes=["ep0"],
        known_future_roles=("action",),
        known_future_columns=(),
        future_pairings={},
        columns=(),
        probes=[],
        diagnostics=[],
    )
    return SimpleNamespace(
        task=task,
        digest=f"bench_{task_id}",
        frame=SimpleNamespace(
            step="1h",
            season_steps=24,
            time=np.arange(0, dtype=np.int64),
            columns=(),
            episode_rows=lambda _ep: np.arange(0, dtype=np.int64),
        ),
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


def _ok_report(score: float, *, forecast_digest: str = "fd1") -> dict:
    return {
        "status": "ok",
        "score": score,
        "coverage": 1.0,
        "fit_seconds": 0.1,
        "seconds": 0.4,
        "errors": [],
        "stderr": "",
        "forecast_digest": forecast_digest,
        "cells": [
            {"cell": "metric_alpha@1", "target": "metric_alpha", "horizon": 1, "skill": score, "n": 24, "eligible": 24},
            {"cell": "metric_alpha@6", "target": "metric_alpha", "horizon": 6, "skill": score, "n": 24, "eligible": 24},
        ],
    }


def _complete_v37_proposal(*, capability_form: str = "code_module") -> str:
    return textwrap.dedent(
        f"""\
        ---
        base: incumbent
        evidence_refs: [triage.md, data_atlas.md]
        observed_failure: "High multi-horizon drift variance across unseen segments"
        root_cause_class: nonstationarity_drift
        root_cause: "Persistence anchor drifts linearly when long-horizon autocorrelation decays toward mean"
        generalizable_capability: "Dimensionless damped-anchor calibrator primitive reusable across targets"
        capability_form: {capability_form}
        why_not_patch: "Uses only dimensionless target statistics with zero column-name or dataset branching"
        transfer_scope: "Any continuous numeric forecasting target with finite historical mean"
        mechanism_tags: [code_capability_module]
        edit_scope: [code_module, template_model]
        expected_direction: {{overall: "+"}}
        expected_groups: {{all: "+"}}
        falsification: "Reject if damped anchor degrades multi-horizon skill on validation"
        ablation_variants: [v_base, v_damped]
        ---

        # Candidate Proposal

        Root-cause analysis confirms horizon drift variance; extracted a reusable pure-CPU damped-anchor
        capability module verified by offline contract tests and invariance checks across tasks.
        """
    )


def _build_real_bench() -> object:
    return synthetic_bench()


class TestV37LayoutResetAndDiffPolicy(unittest.TestCase):
    def test_layout_includes_modules_and_reset_candidate_scopes(self) -> None:
        self.assertIn("modules", evolver.LAYOUT)
        b1 = _make_stub_bench("synth.t1@1", dataset="grp_a")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="seed")
            arch = _make_harness(
                root / "arch",
                name="g1b",
                predictor=_CLEAN_PREDICTOR.replace("0.75", "0.60"),
            )
            tools = EvolverTools(
                root=root,
                incumbent=inc,
                names=("a",),
                tag="v37",
                smoke=b1,
                others=[],
                runtime=SimpleNamespace(python=None),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                generation=1,
                archived={"g1b": arch},
            )
            cand_a = root / "work" / "candidates" / "a"
            fork(inc, cand_a)
            _write_module(cand_a, "damped_anchor", scope="predictor")

            # scope="template" from archived base MUST preserve candidate's modules/ while swapping template/
            rst_tpl = tools.reset_candidate("a", "g1b", scope="template")
            self.assertTrue(rst_tpl["reset"])
            self.assertTrue((cand_a / "modules" / "damped_anchor" / "module.toml").is_file())
            self.assertIn("0.60", (cand_a / "template" / "predictor.py").read_text(encoding="utf-8"))

            # scope="template" from incumbent MUST ALSO preserve candidate's modules/
            rst_inc_tpl = tools.reset_candidate("a", "incumbent", scope="template")
            self.assertTrue(rst_inc_tpl["reset"])
            self.assertTrue((cand_a / "modules" / "damped_anchor" / "module.toml").is_file())
            self.assertIn("0.75", (cand_a / "template" / "predictor.py").read_text(encoding="utf-8"))

            # scope="full" resets everything including modules/ back to base (which has no modules/)
            rst_full = tools.reset_candidate("a", "incumbent", scope="full")
            self.assertTrue(rst_full["reset"])
            self.assertFalse((cand_a / "modules").exists())

    def test_diff_policy_and_loop_fast_track_rules_by_module_scope(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="seed")

            # 1) template/ + scope="predictor" module ONLY -> fast-track eligible, not substantive non-template shell
            cand_pred = root / "cand_pred"
            fork(inc, cand_pred)
            _write_module(cand_pred, "damped_anchor", scope="predictor")
            (cand_pred / "template" / "predictor.py").write_text(_MOD_PREDICTOR, encoding="utf-8")
            h_pred = normalize(cand_pred, name="cand_pred", parent=inc.digest, author="test")
            changes_pred = diff(inc.root, cand_pred)
            cls_pred = diff_policy.classify_candidate_diff(
                changes=changes_pred,
                incumbent_root=inc.root,
                incumbent_agent=inc.agent,
                candidate_root=cand_pred,
                candidate_agent=inc.agent,
            )
            self.assertTrue(cls_pred.modules_changed)
            self.assertEqual(cls_pred.module_scopes, ("predictor",))
            self.assertTrue(cls_pred.predictor_only_modules)
            self.assertFalse(cls_pred.substantive_non_template_diff)
            self.assertFalse(cls_pred.effective_non_template_changed)
            self.assertTrue(
                diff_policy.is_fast_track_template_only_changes(
                    changes_pred,
                    incumbent_root=inc.root,
                    candidate_root=cand_pred,
                    agent_changed=False,
                )
            )

            # 2) Bounded lessons.md alongside predictor-only module stays fast-track eligible via trivial_doc_edit
            cand_pred_doc = root / "cand_pred_doc"
            fork(h_pred, cand_pred_doc)
            (cand_pred_doc / "memory" / "lessons.md").write_text(
                "# Lessons\n- Baseline recorded.\n- Damped anchor calibrated.\n",
                encoding="utf-8",
            )
            h_pred_doc = normalize(cand_pred_doc, name="cand_pred_doc", parent=inc.digest, author="test")
            changes_pred_doc = diff(inc.root, cand_pred_doc)
            self.assertTrue(
                loop._is_trivial_doc_only_shell_edit(
                    changes_pred_doc,
                    False,
                    harness=h_pred_doc,
                    incumbent_root=inc.root,
                )
            )

            # 3) agent_tool, shared, and audit_rule modules MUST disable fast-track and be substantive non-template
            for non_pred_scope in ("agent_tool", "shared", "audit_rule"):
                with self.subTest(scope=non_pred_scope):
                    cdir = root / f"cand_{non_pred_scope}"
                    fork(inc, cdir)
                    _write_module(cdir, f"mod_{non_pred_scope}", scope=non_pred_scope)
                    (cdir / "template" / "predictor.py").write_text(_CLEAN_PREDICTOR + "\n# edit\n", encoding="utf-8")
                    h_non = normalize(cdir, name=f"c_{non_pred_scope}", parent=inc.digest, author="test")
                    chs = diff(inc.root, cdir)
                    cls = diff_policy.classify_candidate_diff(
                        changes=chs,
                        incumbent_root=inc.root,
                        incumbent_agent=inc.agent,
                        candidate_root=cdir,
                        candidate_agent=inc.agent,
                    )
                    self.assertTrue(cls.modules_changed)
                    self.assertEqual(cls.module_scopes, (non_pred_scope,))
                    self.assertTrue(cls.has_non_predictor_module_change)
                    self.assertTrue(cls.substantive_non_template_diff)
                    self.assertTrue(cls.effective_non_template_changed)
                    self.assertFalse(
                        diff_policy.is_fast_track_template_only_changes(
                            chs,
                            incumbent_root=inc.root,
                            candidate_root=cdir,
                            agent_changed=False,
                        )
                    )
                    self.assertFalse(
                        loop._is_trivial_doc_only_shell_edit(
                            chs,
                            False,
                            harness=h_non,
                            incumbent_root=inc.root,
                        )
                    )

            # 4) 1-line module.toml scope flip (predictor -> shared) is NEVER misclassified as trivial prose!
            cand_flip = root / "cand_flip"
            fork(h_pred, cand_flip)
            toml_p = cand_flip / "modules" / "damped_anchor" / "module.toml"
            toml_p.write_text(
                toml_p.read_text(encoding="utf-8").replace('scope = "predictor"', 'scope = "shared"'),
                encoding="utf-8",
            )
            chs_flip = diff(cand_pred, cand_flip)
            cls_flip = diff_policy.classify_candidate_diff(
                changes=chs_flip,
                incumbent_root=cand_pred,
                incumbent_agent=inc.agent,
                candidate_root=cand_flip,
                candidate_agent=inc.agent,
            )
            self.assertEqual(cls_flip.module_scopes, ("predictor", "shared"))
            self.assertTrue(cls_flip.substantive_non_template_diff)
            self.assertFalse(
                diff_policy.is_fast_track_template_only_changes(
                    chs_flip,
                    incumbent_root=cand_pred,
                    candidate_root=cand_flip,
                    agent_changed=False,
                )
            )


class TestV37CheckCandidateAndScreenIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            cls.runtime = discover_runtime()
        except Exception:
            cls.runtime = None

    def _make_tools(
        self,
        root: Path,
        *,
        benches: list[SimpleNamespace],
        incumbent: Harness | None = None,
        names: tuple[str, ...] = ("a",),
        forbidden: tuple[str, ...] = (),
        use_real_runtime: bool = True,
    ) -> EvolverTools:
        inc = incumbent or _make_harness(root / "inc", name="seed")
        rt = self.runtime if use_real_runtime else SimpleNamespace(python=None)
        tools = EvolverTools(
            root=root,
            incumbent=inc,
            names=names,
            tag="v37",
            smoke=benches[0],
            others=benches[1:],
            runtime=rt,
            limits=Limits(),
            forbidden=forbidden,
            deadline=clock.now() + 600.0,
            usage=dict,
            event=lambda *_: None,
            generation=1,
        )
        for slot in names:
            cdir = root / "work" / "candidates" / slot
            fork(inc, cdir)
            prop = root / "work" / "proposals" / f"{slot}.md"
            prop.parent.mkdir(parents=True, exist_ok=True)
            prop.write_text(_complete_v37_proposal(), encoding="utf-8")
        return tools

    def test_check_candidate_valid_modules_pass_and_bad_modules_or_name_patching_fail(self) -> None:
        if self.runtime is None:
            self.skipTest("sandbox runtime unavailable")
        b1 = _make_stub_bench("synth.t1@1", dataset="grp_a", target_name="flux_density")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = self._make_tools(root, benches=[b1], names=("a", "b", "c", "d"))
            inc_rep = {b1.task.id: _ok_report(0.10, forecast_digest="fd_inc")}
            cand_rep = {b1.task.id: _ok_report(0.24, forecast_digest="fd_cand")}

            # (a) Valid predictor + agent_tool + audit_rule modules pass validation, contract tests, and invariance!
            cand_a = root / "work" / "candidates" / "a"
            _write_module(cand_a, "damped_anchor", scope="predictor", kind="calibrator")
            _write_module(cand_a, "series_stats", scope="agent_tool", kind="diagnostic")
            _write_module(cand_a, "coverage_audit", scope="audit_rule", kind="audit_rule")
            (cand_a / "template" / "predictor.py").write_text(_MOD_PREDICTOR, encoding="utf-8")
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep),
            ):
                chk_a = tools.check_candidate("a")
            self.assertTrue(chk_a["ok"], f"Unexpected problems: {chk_a.get('problems')}")
            self.assertTrue(chk_a.get("modules_changed"))
            self.assertEqual(set(chk_a.get("module_scopes") or ()), {"predictor", "agent_tool", "audit_rule"})
            self.assertFalse(chk_a["template_only"])  # agent_tool + audit_rule disables fast-track!
            self.assertEqual(chk_a.get("ignored"), [])  # LAYOUT preserved modules/

            # (b) Column-name-patching predictor FAILS check_candidate via black-box schema-renaming invariance probe!
            cand_b = root / "work" / "candidates" / "b"
            patched_pred = _CLEAN_PREDICTOR.replace(
                "        out[col] = [0.75 * last + 0.25 * mu for _ in self.horizons]",
                "        bias = 5.0 if 'flux_density' in col.lower() else 0.0\n"
                "        out[col] = [0.75 * last + 0.25 * mu + bias for _ in self.horizons]",
            )
            (cand_b / "template" / "predictor.py").write_text(patched_pred, encoding="utf-8")
            cand_b_rep = {b1.task.id: _ok_report(0.25, forecast_digest="fd_b")}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_b_rep),
            ):
                chk_b = tools.check_candidate("b")
            self.assertFalse(chk_b["ok"])
            self.assertTrue(
                any("列名置换不变性探针失败" in p for p in chk_b["problems"]),
                chk_b["problems"],
            )

            # (c) Mode B import + target stem leak in module FAILS check_candidate hard!
            cand_c = root / "work" / "candidates" / "c"
            _write_module(
                cand_c,
                "bad_mod",
                scope="predictor",
                impl_src=(
                    "import ecogym_models\n"
                    "def run(x):\n"
                    "    return 1.0 if 'flux_density' in str(x) else 0.0\n"
                ),
            )
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep),
            ):
                chk_c = tools.check_candidate("c")
            self.assertFalse(chk_c["ok"])
            joined_c = "\n".join(chk_c["problems"])
            self.assertIn("ecogym_models", joined_c)
            self.assertIn("flux_density", joined_c)

            # (d) Failing contract_test.py in module FAILS check_candidate hard!
            cand_d = root / "work" / "candidates" / "d"
            _write_module(
                cand_d,
                "broken_test_mod",
                scope="predictor",
                test_src="from impl import run\nassert run(1.0, 0.0, 0.5) == 999.0\n",
            )
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep),
            ):
                chk_d = tools.check_candidate("d")
            self.assertFalse(chk_d["ok"])
            self.assertTrue(
                any("contract_test.py failed" in p for p in chk_d["problems"]),
                chk_d["problems"],
            )

    def test_check_candidate_patch_smells_and_incomplete_attribution_are_soft_warnings_only(self) -> None:
        if self.runtime is None:
            self.skipTest("sandbox runtime unavailable")
        b1 = _make_stub_bench("synth.t1@1", dataset="grp_a", target_name="flux_density")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = self._make_tools(root, benches=[b1], names=("a",))
            inc_rep = {b1.task.id: _ok_report(0.10, forecast_digest="fd_inc")}
            cand_rep = {b1.task.id: _ok_report(0.22, forecast_digest="fd_smell")}

            # Add AST patch smells (schema fingerprint, literal horizon ladder, silent except) while staying invariant
            smelly_pred = textwrap.dedent(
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
                            finite = vals[np.isfinite(vals)]
                            self.means[col] = float(np.mean(finite)) if len(finite) else 0.0

                    def forecast(self, history, future=None):
                        out = {}
                        scale = 0.8 if len(self.targets) == 4 else 0.7
                        for col in self.targets:
                            vals = history[col].to_numpy(dtype=float)
                            finite = vals[np.isfinite(vals)]
                            last = float(finite[-1]) if len(finite) else self.means.get(col, 0.0)
                            mu = self.means.get(col, last)
                            preds = []
                            for h in self.horizons:
                                try:
                                    if h == 1:
                                        w = scale
                                    elif h == 6:
                                        w = scale * 0.9
                                    elif h == 24:
                                        w = scale * 0.8
                                    else:
                                        w = scale * 0.85
                                    val = w * last + (1.0 - w) * mu
                                except Exception:
                                    val = 0.0
                                preds.append(val)
                            out[col] = preds
                        return out
                """
            )
            cand_a = root / "work" / "candidates" / "a"
            (cand_a / "template" / "predictor.py").write_text(smelly_pred, encoding="utf-8")
            # Legacy-style proposal with symptom-only root_cause (incomplete attribution)
            (root / "work" / "proposals" / "a.md").write_text(
                textwrap.dedent(
                    """\
                    ---
                    base: incumbent
                    evidence_refs: [triage.md]
                    root_cause: "打补丁"
                    mechanism_tags: [linear_residual_model]
                    expected_direction: {overall: "+"}
                    falsification: "Reject if validation skill drops"
                    ---

                    # Candidate a

                    Adjusted blending weights across forecasting horizons for testing soft advisories.
                    """
                ),
                encoding="utf-8",
            )
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep),
            ):
                chk = tools.check_candidate("a")
            # Anti-Goodhart invariant: soft advisories MUST NOT block a valid invariant candidate!
            self.assertTrue(chk["ok"], f"Soft advisories must not block: {chk.get('problems')}")
            joined_w = "\n".join(chk.get("warnings") or ())
            self.assertIn("patch_smell:schema_fingerprint_branch", joined_w)
            self.assertIn("patch_smell:literal_horizon_ladder", joined_w)
            self.assertIn("patch_smell:silent_fallback_swallow", joined_w)
            self.assertIn("root_cause_class", joined_w)

    def test_screen_templates_surfaces_gain_concentration_telemetry_and_warning(self) -> None:
        benches = [
            _make_stub_bench("synth.t1@1", dataset="grp_a"),
            _make_stub_bench("synth.t2@1", dataset="grp_a"),
            _make_stub_bench("synth.t3@1", dataset="grp_b"),
            _make_stub_bench("synth.t4@1", dataset="grp_b"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = self._make_tools(root, benches=benches, names=("a",), use_real_runtime=False)
            for vname in ("v_balanced", "v_spiked"):
                vdir = root / "work" / "variants" / vname
                vdir.mkdir(parents=True)
                (vdir / "predictor.py").write_text(_CLEAN_PREDICTOR + f"\n# {vname}\n", encoding="utf-8")

            inc_reps = {b.task.id: _ok_report(0.10, forecast_digest=f"inc_{b.task.id}") for b in benches}
            bal_reps = {b.task.id: _ok_report(0.15, forecast_digest=f"bal_{b.task.id}") for b in benches}
            spike_reps = {
                "synth.t1@1": _ok_report(0.30, forecast_digest="sp_1"),
                "synth.t2@1": _ok_report(0.10, forecast_digest="sp_2"),
                "synth.t3@1": _ok_report(0.09, forecast_digest="sp_3"),
                "synth.t4@1": _ok_report(0.09, forecast_digest="sp_4"),
            }

            def _fake_judge(tpl_dir: Path, _folder: Path, **_kw):
                txt = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                return spike_reps if "v_spiked" in txt else bal_reps

            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_reps),
                patch.object(tools, "_judge_template", side_effect=_fake_judge),
            ):
                screened = tools.screen_templates(["v_balanced", "v_spiked"], scope="full")

            by_name = {item["name"]: item for item in screened["variants"]}
            gc_bal = by_name["v_balanced"]["gain_concentration"]
            self.assertFalse(gc_bal["is_concentrated_patch_risk"])
            self.assertEqual(gc_bal["positive_groups"], 2)

            gc_sp = by_name["v_spiked"]["gain_concentration"]
            self.assertTrue(gc_sp["is_concentrated_patch_risk"])
            self.assertEqual(gc_sp["top1_task"], "synth.t1@1")
            self.assertGreaterEqual(gc_sp["top1_share"], 0.75)
            self.assertTrue(
                any("增益过度集中提醒" in w for w in (by_name["v_spiked"].get("warnings") or ())),
                by_name["v_spiked"].get("warnings"),
            )
            self.assertIn("单任务/单组增益集中度预警", screened["note"])


class TestV37TelemetryEvidenceBriefAndVerifyEndToEnd(unittest.TestCase):
    def test_episode_module_telemetry_propagates_to_evidence_modules_md_and_brief(self) -> None:
        b1 = _make_stub_bench("synth.t1@1", dataset="grp_a")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="inc_with_mods", predictor=_MOD_PREDICTOR)
            _write_module(inc.root, "damped_anchor", scope="predictor", kind="calibrator")
            _write_module(inc.root, "series_stats", scope="agent_tool", kind="diagnostic")

            ledger_path = root / "ledger.sqlite3"
            with Ledger(ledger_path) as ledger:
                ledger.append(
                    "ep:m1",
                    "episode_started",
                    {
                        "task_id": "synth.t1@1",
                        "harness": {"digest": inc.digest, "name": inc.name},
                        "model": "deepseek-chat",
                        "minutes": 5.0,
                        "tokens": 100_000,
                        "context": {"evolution": "evo:v37", "generation": 0, "role": "incumbent", "replicate": 0},
                    },
                )
                ledger.append(
                    "ep:m1",
                    "episode_finished",
                    {
                        "status": "finished",
                        "score": 0.25,
                        "seconds": 12.0,
                        "tokens": 1000,
                        "metered_tokens": 500,
                        "module_telemetry": {
                            "calls": {"series_stats": 3},
                            "errors": {"series_stats": 1},
                            "available": ["damped_anchor", "series_stats"],
                            "predictor_modules_used": {"damped_anchor": 2},
                        },
                    },
                )
                view = {
                    "run_id": "evo:v37",
                    "suite": {"id": "synth.suite@1", "train": ["synth.t1@1"], "holdout": []},
                    "seed": {"digest": inc.digest, "name": inc.name},
                    "incumbent": inc.digest,
                    "rounds": [
                        {
                            "generation": 0,
                            "finished": True,
                            "incumbent": inc.digest,
                            "candidates": [],
                            "episodes": [
                                {
                                    "episode": "ep:m1",
                                    "task": "synth.t1@1",
                                    "harness": inc.digest,
                                    "role": "incumbent",
                                    "status": "finished",
                                    "score": 0.25,
                                    "score_status": "ok",
                                    "module_telemetry": {
                                        "calls": {"series_stats": 3},
                                        "errors": {"series_stats": 1},
                                        "available": ["damped_anchor", "series_stats"],
                                        "predictor_modules_used": {"damped_anchor": 2},
                                    },
                                }
                            ],
                        }
                    ],
                }
                ev_dir = root / "evidence"
                meta = evidence.write_evidence(
                    ev_dir,
                    ledger=ledger,
                    view=view,
                    tasks=["synth.t1@1"],
                    names={inc.digest: "inc_with_mods"},
                    incumbent=inc,
                )

            self.assertTrue(meta.get("modules"))
            mods_md = (ev_dir / "modules.md").read_text(encoding="utf-8")
            self.assertIn("damped_anchor", mods_md)
            self.assertIn("series_stats", mods_md)
            self.assertIn("优先修复报错模块", mods_md)
            self.assertIn("evidence/modules.md", (ev_dir / "overview.md").read_text(encoding="utf-8"))

            suite = SuiteSpec(
                id="synth.suite@1",
                title="Synthetic Suite",
                train=("synth.t1@1",),
                holdout=(),
                gates=SuiteGates(),
            )
            brief_with = brief(
                generation=1,
                suite=suite,
                tasks=[b1.task],
                benches={"synth.t1@1": b1},
                names=("a",),
                repeats=1,
                episode_minutes=5.0,
                episode_tokens=100_000,
                model="deepseek-chat",
                incumbent=inc,
                limits=Limits(),
                forbidden=(),
                minutes=10.0,
                tokens=200_000,
                deadline=clock.now() + 600.0,
                has_modules=True,
            )
            brief_without = brief(
                generation=1,
                suite=suite,
                tasks=[b1.task],
                benches={"synth.t1@1": b1},
                names=("a",),
                repeats=1,
                episode_minutes=5.0,
                episode_tokens=100_000,
                model="deepseek-chat",
                incumbent=inc,
                limits=Limits(),
                forbidden=(),
                minutes=10.0,
                tokens=200_000,
                deadline=clock.now() + 600.0,
                has_modules=False,
            )
            self.assertIn("`modules.md`", brief_with)
            self.assertIn("`modules.md`", brief_without)
            self.assertIn("scaffold_module", brief_without)
            self.assertIn("modules/<id>/", brief_with)
            self.assertIn("root_cause_class", brief_with)

            fu = evolver_follow_up(
                deadline=clock.now() + 600.0,
                minutes=10.0,
                widest=("episodes/ep1/transcript.md", "episodes/ep2/transcript.md"),
            )
            fu_text = fu(1, "summary")
            assert fu_text is not None
            self.assertIn("modules/<id>/", fu_text)
            self.assertIn("scope=\"predictor\"", fu_text)

    def test_verify_template_direct_look_and_judge_program_with_harness_modules(self) -> None:
        try:
            runtime = discover_runtime()
        except Exception:
            self.skipTest("sandbox runtime unavailable")
        bench = _build_real_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "ecogym_home"
            home.mkdir()
            hdir = root / "mod_harness"
            _make_harness(hdir, name="v37-mod-tpl", predictor=_MOD_PREDICTOR)
            _write_module(hdir, "damped_anchor", scope="predictor", kind="calibrator")
            loaded = normalize(hdir, name="v37-mod-tpl", parent="0" * 64, author="test")
            with patch.dict(os.environ, {"ECOGYM_HOME": str(home)}):
                stored = store(loaded)
                look = verify._template_direct_look("final", stored.digest, bench.task.id)
                self.assertIsNotNone(look)
                assert look is not None
                self.assertEqual(look.mode, verify.TEMPLATE_DIRECT)
                extract_dir = root / "extracted"
                extract_dir.mkdir()
                found, problems = verify._extract_template_direct(look, extract_dir)
                self.assertEqual(problems, [])
                self.assertEqual(len(found), 1)
                _ep_slot, prog_dir = found[0]
                self.assertTrue((prog_dir / "harness_modules" / "__init__.py").is_file())
                try:
                    report, _ev = judge_program(bench, prog_dir, "calibration_uq", runtime, limits=Limits())
                except SandboxUnavailable:
                    self.skipTest("sandbox confinement unavailable")
            self.assertEqual(report["status"], "ok", report)
            self.assertAlmostEqual(float(report["coverage"]), 1.0, places=4)


class TestV37VerifierRegressionIntegration(unittest.TestCase):
    """End-to-end regression tests for P0-1, P0-2, P1-1, and P2-2."""

    def test_p0_1_warm_incumbent_evals_and_effective_template_digest_consistency(self) -> None:
        try:
            runtime = discover_runtime()
        except Exception:
            self.skipTest("sandbox runtime unavailable")
        bench = _build_real_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Legacy harness without modules: _effective_template_digest == template_digest (100% parity)
            legacy_inc = _make_harness(root / "legacy_inc", name="legacy", predictor=_CLEAN_PREDICTOR)
            self.assertEqual(
                evolver._effective_template_digest(legacy_inc.root / "template"),
                evolver.template_digest(legacy_inc.root / "template"),
            )
            self.assertEqual(
                loop._safe_template_digest(legacy_inc),
                evolver.template_digest(legacy_inc.root / "template"),
            )

            # 2) Gen 2+ incumbent using harness_modules.invoke("damped_anchor", ...)
            inc_dir = root / "mod_inc"
            _make_harness(inc_dir, name="mod_inc", predictor=_MOD_PREDICTOR)
            _write_module(inc_dir, "damped_anchor", scope="predictor", kind="calibrator")
            inc = normalize(inc_dir, name="mod_inc", parent="0" * 64, author="test")

            raw_dig = evolver.template_digest(inc.root / "template")
            eff_dig = evolver._effective_template_digest(inc.root / "template")
            self.assertNotEqual(raw_dig, eff_dig)
            self.assertEqual(loop._safe_template_digest(inc), eff_dig)

            # submission_digest_of with harness_modules_dir matches snapshot() exactly
            from ecogym.episodes.tools import snapshot, submission_digest_of

            snap_dig = snapshot(
                inc.root / "template",
                root / "snap_check",
                harness_modules_dir=inc.root / "modules",
            )
            self.assertEqual(
                submission_digest_of(inc.root / "template", harness_modules_dir=inc.root / "modules"),
                snap_dig,
            )

            # _warm_incumbent_evals warms cleanly WITH modules materialized and stores under eff_dig!
            shared_judged: dict = {}
            shared_evals: dict = {}
            limits = Limits()
            try:
                loc_ev, _pre_ev, warmed = evolver._warm_incumbent_evals(
                    incumbent=inc,
                    tasks=[bench.task],
                    benches={bench.task.id: bench},
                    runtime=runtime,
                    limits=limits,
                    workers=1,
                    cancel=None,
                    shared_judged=shared_judged,
                    shared_evals=shared_evals,
                    local_evals=None,
                    pre_evals=None,
                )
            except SandboxUnavailable:
                self.skipTest("sandbox confinement unavailable")
            self.assertTrue(warmed)
            self.assertIn(bench.task.id, loc_ev)

            # EvolverTools hydrated from shared caches MUST hit under _incumbent_template_digest()!
            work_root = root / "evo_work"
            (work_root / "work" / "candidates").mkdir(parents=True)
            (work_root / "work" / "proposals").mkdir(parents=True)
            (work_root / "work" / "variants").mkdir(parents=True)
            fork(inc, work_root / "work" / "candidates" / "a")
            tools = EvolverTools(
                root=work_root,
                incumbent=inc,
                names=("a",),
                tag="v37-p01",
                smoke=bench,
                others=[],
                runtime=runtime,
                limits=limits,
                forbidden=(),
                deadline=clock.now() + 300.0,
                usage=lambda: {"tokens_used": 0, "tokens_left": 100_000},
                event=lambda _k, _b: None,
                generation=2,
                shared_judged=shared_judged,
                shared_evals=shared_evals,
            )
            self.assertEqual(tools._incumbent_template_digest(), eff_dig)
            self.assertIsNotNone(tools._incumbent_smoke)
            cached_inc_ev = tools._get_cached_evals(
                evolver.LOCAL_STAGE, tools._incumbent_template_digest(), [bench]
            )
            self.assertIsNotNone(cached_inc_ev)
            self.assertIn(bench.task.id, cached_inc_ev or {})

            # screen_templates on a variant produces finite err_corr against module-using incumbent!
            vdir = work_root / "work" / "variants" / "v_alt"
            vdir.mkdir(parents=True)
            (vdir / "predictor.py").write_text(
                _MOD_PREDICTOR.replace("weight=0.7", "weight=0.5"),
                encoding="utf-8",
            )
            screened = tools.screen_templates(["v_alt"], scope="full")
            row = screened["variants"][0]
            self.assertEqual(row["status"], "ok", row)
            self.assertIsNotNone(row.get("err_corr"), f"Expected cached incumbent evals for err_corr: {row}")

    def test_p0_2_and_p2_2_module_only_hard_gates_cache_hit_and_helper_invariance(self) -> None:
        try:
            runtime = discover_runtime()
        except Exception:
            self.skipTest("sandbox runtime unavailable")
        bench = _build_real_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Build incumbent with predictor calling BOTH modules/damped_anchor AND template/helpers.py
            inc_pred = textwrap.dedent(
                """\
                import numpy as np
                from harness_modules import invoke
                from helpers import adjust


                class Predictor:
                    def __init__(self, spec):
                        self.spec = spec
                        self.targets = list(spec["targets"])
                        self.horizons = list(spec["horizons"])
                        self.means = {}

                    def fit(self, history, future=None):
                        for col in self.targets:
                            vals = history[col].to_numpy(dtype=float)
                            finite = vals[np.isfinite(vals)]
                            self.means[col] = float(np.mean(finite)) if len(finite) else 0.0

                    def forecast(self, history, future=None):
                        out = {}
                        for col in self.targets:
                            vals = history[col].to_numpy(dtype=float)
                            finite = vals[np.isfinite(vals)]
                            last = float(finite[-1]) if len(finite) else self.means.get(col, 0.0)
                            mu = self.means.get(col, last)
                            blended = invoke("damped_anchor", last=last, mean=mu, weight=0.7)
                            val = adjust(col, float(blended))
                            out[col] = [val for _ in self.horizons]
                        return out
                """
            )
            inc_dir = root / "inc"
            _make_harness(inc_dir, name="inc_p02", predictor=inc_pred)
            (inc_dir / "template" / "helpers.py").write_text(
                "def adjust(col, val):\n    del col\n    return float(val)\n",
                encoding="utf-8",
            )
            _write_module(inc_dir, "damped_anchor", scope="predictor", kind="calibrator")
            inc = normalize(inc_dir, name="inc_p02", parent="0" * 64, author="test")

            work_root = root / "evo"
            (work_root / "work" / "candidates").mkdir(parents=True)
            (work_root / "work" / "proposals").mkdir(parents=True)
            (work_root / "work" / "variants").mkdir(parents=True)
            for slot in ("a", "b", "c"):
                fork(inc, work_root / "work" / "candidates" / slot)
                (work_root / "work" / "proposals" / f"{slot}.md").write_text(
                    _complete_v37_proposal(capability_form="code_module"),
                    encoding="utf-8",
                )

            tools = EvolverTools(
                root=work_root,
                incumbent=inc,
                names=("a", "b", "c"),
                tag="v37-p02",
                smoke=bench,
                others=[],
                runtime=runtime,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 300.0,
                usage=lambda: {"tokens_used": 0, "tokens_left": 100_000},
                event=lambda _k, _b: None,
                generation=2,
            )

            # A) Module-only edit causing severe collapse (+1e9) MUST be blocked by local collapse hard gate!
            cand_a = work_root / "work" / "candidates" / "a"
            (cand_a / "modules" / "damped_anchor" / "impl.py").write_text(
                "def run(last, mean, weight=0.7):\n    return 1e9\n",
                encoding="utf-8",
            )
            (cand_a / "modules" / "damped_anchor" / "contract_test.py").write_text(
                "from impl import run\nassert run(1.0, 0.0) == 1e9\n",
                encoding="utf-8",
            )
            try:
                chk_collapse = tools.check_candidate("a")
            except SandboxUnavailable:
                self.skipTest("sandbox confinement unavailable")
            self.assertFalse(chk_collapse["ok"], f"Module-only +1e9 collapse must fail hard gate: {chk_collapse}")
            self.assertTrue(
                any("局部塌陷硬拦截" in p for p in chk_collapse.get("problems") or ()),
                chk_collapse.get("problems"),
            )
            self.assertIn("cache_hit", chk_collapse)

            # B) Clean module-only edit sets `cache_hit` (False then True on re-check) [P2-2]
            cand_b = work_root / "work" / "candidates" / "b"
            (cand_b / "modules" / "damped_anchor" / "impl.py").write_text(
                "def run(last, mean, weight=0.7):\n"
                "    w = max(0.0, min(1.0, float(weight) * 0.85))\n"
                "    return w * float(last) + (1.0 - w) * float(mean)\n",
                encoding="utf-8",
            )
            (cand_b / "modules" / "damped_anchor" / "contract_test.py").write_text(
                "from impl import run\nassert abs(run(10.0, 0.0, 1.0) - 8.5) < 1e-12\n",
                encoding="utf-8",
            )
            chk_clean_1 = tools.check_candidate("b")
            self.assertTrue(chk_clean_1["ok"], f"Clean module-only edit should pass: {chk_clean_1.get('problems')}")
            self.assertIn("cache_hit", chk_clean_1)
            self.assertFalse(chk_clean_1["cache_hit"])
            chk_clean_2 = tools.check_candidate("b")
            self.assertTrue(chk_clean_2["ok"])
            self.assertTrue(chk_clean_2["cache_hit"])

            # C) Editing ONLY template/helpers.py (predictor.py untouched!) to branch on column name
            # MUST trigger run_schema_renaming_invariance_probe and fail!
            cand_c = work_root / "work" / "candidates" / "c"
            (cand_c / "template" / "helpers.py").write_text(
                "def adjust(col, val):\n"
                "    return float(val) + (5.0 if str(col) == 'y' else 0.0)\n",
                encoding="utf-8",
            )
            chk_helper = tools.check_candidate("c")
            self.assertFalse(chk_helper["ok"], f"Column-name patch in helpers.py must fail: {chk_helper}")
            self.assertTrue(
                any("黑盒列名置换不变性探针失败" in p for p in chk_helper.get("problems") or ()),
                chk_helper.get("problems"),
            )

    def test_p1_1_screen_templates_supports_variant_local_modules_and_preserves_salvage(self) -> None:
        try:
            runtime = discover_runtime()
        except Exception:
            self.skipTest("sandbox runtime unavailable")
        bench = _build_real_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc_dir = root / "inc"
            _make_harness(inc_dir, name="inc_p11", predictor=_MOD_PREDICTOR)
            _write_module(inc_dir, "damped_anchor", scope="predictor", kind="calibrator")
            inc = normalize(inc_dir, name="inc_p11", parent="0" * 64, author="test")

            work_root = root / "evo"
            (work_root / "work" / "candidates").mkdir(parents=True)
            (work_root / "work" / "proposals").mkdir(parents=True)
            (work_root / "work" / "variants").mkdir(parents=True)
            fork(inc, work_root / "work" / "candidates" / "a")

            tools = EvolverTools(
                root=work_root,
                incumbent=inc,
                names=("a",),
                tag="v37-p11",
                smoke=bench,
                others=[],
                runtime=runtime,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 300.0,
                usage=lambda: {"tokens_used": 0, "tokens_left": 100_000},
                event=lambda _k, _b: None,
                generation=2,
            )

            # Create variant with nested template/ + brand-new variant-local modules/brand_new_mod/
            var_dir = work_root / "work" / "variants" / "v_brand_new"
            (var_dir / "template").mkdir(parents=True)
            (var_dir / "template" / "predictor.py").write_text(
                _MOD_PREDICTOR.replace('"damped_anchor"', '"brand_new_mod"'),
                encoding="utf-8",
            )
            _write_module(
                var_dir,
                "brand_new_mod",
                scope="predictor",
                kind="calibrator",
                impl_src=(
                    "def run(last, mean, weight=0.7):\n"
                    "    w = max(0.0, min(1.0, float(weight) * 0.9))\n"
                    "    return w * float(last) + (1.0 - w) * float(mean)\n"
                ),
            )
            try:
                screened = tools.screen_templates(["v_brand_new"], scope="full")
            except SandboxUnavailable:
                self.skipTest("sandbox confinement unavailable")
            row = screened["variants"][0]
            self.assertEqual(row["status"], "ok", f"Variant-local modules failed screening: {row}")
            self.assertIsNotNone(row.get("mean"))
            self.assertTrue(
                (work_root / "work" / ".best_screened_modules" / "brand_new_mod" / "impl.py").is_file()
            )
            self.assertTrue(
                any(
                    rec.get("modules_snapshot_dir")
                    and (Path(rec["modules_snapshot_dir"]) / "brand_new_mod" / "impl.py").is_file()
                    for rec in tools._screened_salvage_candidates
                ),
                tools._screened_salvage_candidates,
            )


if __name__ == "__main__":
    unittest.main()
