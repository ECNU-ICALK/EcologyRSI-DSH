"""Regression tests for V45 Workstream 2 architectural fixes.

Covers:
1. (#64 #3) Per-module fault isolation in ``harness/modules.py``, ``evolution/evolver.py``, and ``episodes/tools.py``:
   a single malformed/empty/invalid subdir under ``modules/`` records explicit errors while all valid sibling
   modules still load, digest, materialize, and snapshot cleanly.
2. (#65 B5) Static AST verification of ``harness_modules`` imports & attribute accesses + broad ``except`` guard:
   stale/removed symbols (e.g. ``from harness_modules.aux_artifact_blend import blend, load_digest`` inside
   ``try ... except Exception:``) fail fast with ``missing_module_symbol`` and exact available exports in
   ``validate_modules``, ``check_candidate``, and ``screen_templates`` instead of fake sandbox-mount errors.
3. (#65 B4) Passing ``pareto_modularize`` / ``pareto_speedup`` / ``pareto_probe_repair`` siblings that lose a
   multi-candidate tie-break are never mislabeled ``INEFFECTIVE_NOOP`` and never emit ``REFUTE`` / ``dead_end``.
4. (#64 #4) Bootstrap single-task ``plateau_task_collapse`` diagnosis & recovery guidance in ``evolver.py``
   (strictly preserving graduation gates while surfacing exact collapsing task IDs, seed deltas, causes, and
   ``O(1)`` streaming directives in ``bootstrap_frontier.md`` and ``EVOLVE.md``).
5. (#65 B6) Runtime-cliff protection & ``submit_full`` 24-sample probe timeout scaling in ``episodes/tools.py``
   (fair sample-ratio + fit/forecast headroom + early ``evaluate_local`` >75% cliff warning) and
   ``evolution/evolver.py`` (``spd < 0.25`` / ``>4x`` slowdown warnings in ``screen_templates`` & ``triage.md``).
6. (#64 #5) Pre-download companion ABI check for ``ibm-granite/granite-timeseries-ttm-r2`` (``granite-tsfm>=0.3``)
   in ``episodes/models/acquire.py``: blocks incompatible downloads before fetching HF weights and persists
   conflicts in ``failed_packages``.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ecogym.episodes.judge import Limits
from ecogym.episodes.models import acquire as acquire_mod
from ecogym.episodes.tools import (
    LOCAL_EVAL_PROBE_SAMPLE_SIZE,
    LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
    EpisodeTools,
    compute_local_probe_budget,
    estimate_submit_probe_runtime_warning,
    snapshot,
)
from ecogym.evolution.evolver import (
    EvolverTools,
    _detect_runtime_cliff_regression,
    _effective_template_digest,
    _materialize_sibling_modules_if_needed,
    _render_bootstrap_brief_section,
    _render_bootstrap_frontier_md,
    _render_runtime_cliff_triage_section,
    diagnose_bootstrap_single_task_collapse,
    template_digest,
)
from ecogym.evolution.experience import (
    VERDICT_CONFIRMED_WIN,
    VERDICT_INCONCLUSIVE_NOISE,
    VERDICT_INEFFECTIVE_NOOP,
    build_attribution_records,
)
from ecogym.evolution.playbook import (
    build_experience_playbook,
    curate_round_deltas,
    verify_playbook_delta,
)
from ecogym.harness import Harness
from ecogym.harness.modules import (
    RUNTIME_MODULES_PACKAGE,
    check_predictor_module_imports,
    load_modules_from_dir,
    load_modules_isolated_from_dir,
    materialize_modules_package_isolated,
    module_exported_symbols,
    modules_metadata_dicts,
    validate_modules,
)
from ecogym.kernel import clock
from ecogym.kernel.config import ConfigError
from tests.ecogym.helpers import synthetic_bench


def _write_minimal_harness(root: Path, *, predictor_src: str | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        'name = "ws2_test_harness"\n'
        'summary = "ws2 test baseline"\n'
        "\n[agent]\n"
        'model = "openai/gpt-5.4"\n',
        encoding="utf-8",
    )
    (root / "instructions.md").write_text("# Instructions\nFollow causal evaluation rules.\n", encoding="utf-8")
    tpl = root / "template"
    tpl.mkdir(parents=True, exist_ok=True)
    (tpl / "predictor.py").write_text(
        predictor_src
        or (
            "class Predictor:\n"
            "    def fit(self, history, spec):\n"
            "        self.spec = spec\n"
            "    def forecast(self, history, future, spec):\n"
            "        return {t: [0.0 for _ in spec['horizons']] for t in spec['targets']}\n"
        ),
        encoding="utf-8",
    )
    return root


def _write_valid_module(
    harness_root: Path,
    mod_id: str,
    *,
    scope: str = "predictor",
    entrypoint: str = "impl:run",
    impl_code: str | None = None,
) -> Path:
    mdir = harness_root / "modules" / mod_id
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "module.toml").write_text(
        'schema = "ecogym.module/1"\n'
        f'id = "{mod_id}"\n'
        "version = 1\n"
        'kind = "transform"\n'
        f'scope = "{scope}"\n'
        f'summary = "Deterministic module {mod_id} for WS2 tests."\n'
        f'entrypoint = "{entrypoint}"\n'
        "timeout_ms = 2000\n"
        'requires = ["numpy"]\n'
        "\n[contract]\n"
        'inputs = "numeric array"\n'
        'outputs = "float scalar"\n'
        "deterministic = true\n"
        "causal = true\n"
        "domain_agnostic = true\n"
        "\n[attribution]\n"
        'root_cause_class = "nonstationarity_drift"\n'
        'mechanism = "adaptive_tail_shrink"\n'
        'generalization_scope = "all numeric time-series tasks"\n'
        'why_not_patch = "Domain-agnostic reusable streaming primitive."\n'
        'evidence_refs = ["triage.md"]\n',
        encoding="utf-8",
    )
    (mdir / "impl.py").write_text(
        impl_code
        or (
            "import numpy as np\n\n"
            "def _private_helper(vals):\n"
            "    return float(np.median(vals)) if len(vals) else 0.0\n\n"
            "def public_scale(vals):\n"
            "    arr = np.asarray(vals, dtype=float)\n"
            "    return float(np.std(arr)) if arr.size else 1.0\n\n"
            "def run(vals):\n"
            "    arr = np.asarray(vals, dtype=float)\n"
            "    return float(np.mean(arr)) + 0.1 * _private_helper(arr)\n"
        ),
        encoding="utf-8",
    )
    (mdir / "contract_test.py").write_text(
        "from impl import run\nassert isinstance(run([1.0, 2.0, 3.0]), float)\n",
        encoding="utf-8",
    )
    return mdir


class TestWS2PerModuleFaultIsolation(unittest.TestCase):
    """#64 #3: One broken sibling under modules/ must NEVER drop valid sibling modules."""

    def test_load_materialize_metadata_and_snapshot_isolate_broken_siblings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hroot = _write_minimal_harness(
                root / "h",
                predictor_src=(
                    "from harness_modules.good_alpha import run as alpha_run\n"
                    "class Predictor:\n"
                    "    def fit(self, history, spec): pass\n"
                    "    def forecast(self, history, future, spec):\n"
                    "        return {t: [alpha_run([1.0, 2.0]) for _ in spec['horizons']] for t in spec['targets']}\n"
                ),
            )
            _write_valid_module(hroot, "good_alpha", scope="predictor")
            _write_valid_module(hroot, "good_beta", scope="shared")

            # Inject 4 distinct broken sibling entries under modules/
            (hroot / "modules" / "empty_bad").mkdir()
            (hroot / "modules" / "Bad-Name!").mkdir()
            bad_toml = hroot / "modules" / "broken_meta"
            bad_toml.mkdir()
            (bad_toml / "module.toml").write_text("not = [valid toml\n", encoding="utf-8")
            (hroot / "modules" / "stray_file.txt").write_text("oops\n", encoding="utf-8")

            # Strict loader still fails fast for backward compatibility
            with self.assertRaises(ConfigError):
                load_modules_from_dir(hroot / "modules")

            # Fault-isolated loader keeps BOTH valid siblings and reports all 4 errors
            specs, errs = load_modules_isolated_from_dir(hroot / "modules")
            self.assertEqual([s.id for s in specs], ["good_alpha", "good_beta"])
            self.assertEqual(len(errs), 4, errs)

            # Metadata helper preserves valid siblings instead of returning []
            meta = modules_metadata_dicts(hroot)
            self.assertEqual([m["id"] for m in meta], ["good_alpha", "good_beta"])

            # Fault-isolated materialization still materializes both valid siblings and reports errors
            pkg_dest = root / "out_pkg" / RUNTIME_MODULES_PACKAGE
            mat_dest, mat_errs = materialize_modules_package_isolated(hroot, pkg_dest)
            self.assertEqual(mat_dest, pkg_dest)
            self.assertEqual(len(mat_errs), 4, mat_errs)
            self.assertTrue((pkg_dest / "good_alpha" / "impl.py").is_file())
            self.assertTrue((pkg_dest / "good_beta" / "impl.py").is_file())
            self.assertFalse((pkg_dest / "empty_bad").exists())

            # Evolver helpers: _materialize_sibling_modules_if_needed returns errors AND mounts valid siblings
            prog_dest = root / "judge_prog"
            prog_dest.mkdir()
            ev_errs = _materialize_sibling_modules_if_needed(hroot / "template", prog_dest)
            self.assertEqual(len(ev_errs), 4, ev_errs)
            self.assertTrue((prog_dest / RUNTIME_MODULES_PACKAGE / "good_alpha" / "impl.py").is_file())
            self.assertTrue((prog_dest / RUNTIME_MODULES_PACKAGE / "good_beta" / "impl.py").is_file())

            # _effective_template_digest STILL incorporates reachable valid modules despite broken siblings
            base_dig = template_digest(hroot / "template")
            eff_dig = _effective_template_digest(hroot / "template")
            self.assertNotEqual(eff_dig, base_dig)

            # episodes/tools.py snapshot() also isolates broken siblings and materializes valid modules
            snap_dest = root / "snap_prog"
            snap_dest.mkdir()
            snapshot(hroot / "template", snap_dest, harness_modules_dir=hroot / "modules")
            self.assertTrue((snap_dest / RUNTIME_MODULES_PACKAGE / "good_alpha" / "impl.py").is_file())
            self.assertTrue((snap_dest / RUNTIME_MODULES_PACKAGE / "good_beta" / "impl.py").is_file())


class TestWS2ModuleSymbolAndBroadExceptGuard(unittest.TestCase):
    """#65 B5: AST-verify harness_modules symbol imports/attrs and warn on broad try...except Exception."""

    def test_v44_g3_stale_symbols_inside_broad_except_caught_fail_fast(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hroot = _write_minimal_harness(
                Path(tmp) / "h",
                predictor_src=(
                    "try:\n"
                    "    from harness_modules.aux_artifact_blend import blend, load_digest\n"
                    "    from harness_modules.good_mod import run as good_run\n"
                    "except Exception:\n"
                    "    blend = load_digest = good_run = None\n\n"
                    "class Predictor:\n"
                    "    def fit(self, history, spec): pass\n"
                    "    def forecast(self, history, future, spec):\n"
                    "        return {t: [good_run([1.0]) for _ in spec['horizons']] for t in spec['targets']}\n"
                ),
            )
            _write_valid_module(
                hroot,
                "aux_artifact_blend",
                impl_code=(
                    "import numpy as np\n\n"
                    "def _aux_values(xs):\n"
                    "    return [float(x) for x in xs]\n\n"
                    "def run(xs):\n"
                    "    return float(np.mean(_aux_values(xs))) if xs else 0.0\n"
                ),
            )
            _write_valid_module(hroot, "good_mod")

            diag = check_predictor_module_imports(hroot / "template", hroot / "modules")
            missing_names = {m["symbol"] for m in diag["missing_symbols"]}
            self.assertEqual(missing_names, {"blend", "load_digest"})
            self.assertTrue(all(m["masked_by_broad_except"] for m in diag["missing_symbols"]))
            self.assertTrue(all("run" in m["available_exports"] for m in diag["missing_symbols"]))
            joined_probs = "\n".join(diag["problems"])
            self.assertIn("missing_module_symbol", joined_probs)
            self.assertIn("blend", joined_probs)
            self.assertIn("load_digest", joined_probs)
            self.assertIn("MASKED BY BROAD", joined_probs)
            self.assertTrue(diag["broad_except_warnings"])
            self.assertIn("harness_modules", diag["broad_except_warnings"][0])

            # validate_modules(hroot) automatically catches missing_module_symbol too!
            val_probs = validate_modules(hroot)
            self.assertTrue(any("missing_module_symbol" in p and "blend" in p for p in val_probs), val_probs)
            self.assertTrue(any("missing_module_symbol" in p and "load_digest" in p for p in val_probs), val_probs)

    def test_attribute_access_submodule_scope_and_valid_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hroot = _write_minimal_harness(
                Path(tmp) / "h",
                predictor_src=(
                    "import harness_modules as hm\n"
                    "import harness_modules.good_mod as gm\n"
                    "from harness_modules.good_mod import run, public_scale\n"
                    "from harness_modules.good_mod.impl import _private_helper, ghost_fn\n"
                    "from harness_modules.audit_only import run as audit_run\n"
                    "from harness_modules.no_such_mod import foo\n\n"
                    "def use_it(xs):\n"
                    "    _ = hm.good_mod.run(xs)\n"
                    "    _ = hm.good_mod.missing_attr(xs)\n"
                    "    _ = gm.public_scale(xs)\n"
                    "    _ = gm.removed_helper(xs)\n"
                    "    return run(xs) + public_scale(xs) + _private_helper(xs)\n"
                ),
            )
            _write_valid_module(hroot, "good_mod", scope="predictor")
            _write_valid_module(hroot, "audit_only", scope="audit_rule")

            specs, _ = load_modules_isolated_from_dir(hroot / "modules")
            good_spec = next(s for s in specs if s.id == "good_mod")
            top_exports = module_exported_symbols(good_spec)
            assert top_exports is not None
            self.assertIn("run", top_exports)
            self.assertIn("public_scale", top_exports)
            self.assertIn("impl", top_exports)
            self.assertNotIn("_private_helper", top_exports)
            impl_exports = module_exported_symbols(good_spec, "impl")
            assert impl_exports is not None
            self.assertIn("_private_helper", impl_exports)

            diag = check_predictor_module_imports(hroot / "template", hroot / "modules")
            missing_syms = {(m["module_id"], m["symbol"]) for m in diag["missing_symbols"]}
            self.assertIn(("good_mod", "ghost_fn"), missing_syms)
            self.assertIn(("good_mod", "missing_attr"), missing_syms)
            self.assertIn(("good_mod", "removed_helper"), missing_syms)
            self.assertIn(("audit_only", "run"), missing_syms)
            self.assertIn(("no_such_mod", "foo"), missing_syms)
            # Valid symbols MUST NOT be flagged
            self.assertNotIn(("good_mod", "run"), missing_syms)
            self.assertNotIn(("good_mod", "public_scale"), missing_syms)
            self.assertNotIn(("good_mod", "_private_helper"), missing_syms)
            self.assertEqual(diag["broad_except_warnings"], [])

    def test_evolver_check_candidate_blocks_stale_module_symbol_and_warns_broad_except(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            inc_root = _write_minimal_harness(root / "inc")
            _write_valid_module(inc_root, "aux_artifact_blend")
            incumbent = Harness.load(inc_root)
            work = root / "work"
            cand_dir = work / "candidates" / "a"
            _write_minimal_harness(
                cand_dir,
                predictor_src=(
                    "try:\n"
                    "    from harness_modules.aux_artifact_blend import blend\n"
                    "except Exception:\n"
                    "    blend = None\n"
                    "class Predictor:\n"
                    "    def fit(self, history, spec): pass\n"
                    "    def forecast(self, history, future, spec):\n"
                    "        return {t: [0.0 for _ in spec['horizons']] for t in spec['targets']}\n"
                ),
            )
            _write_valid_module(cand_dir, "aux_artifact_blend")
            (work / "proposals").mkdir(parents=True, exist_ok=True)
            (work / "proposals" / "a.md").write_text(
                "# 候选 a\n\n## 改了什么\nImport aux_artifact_blend helper.\n\n"
                "## 依据\nModularization test proposal with enough characters for check_candidate validation.\n\n"
                "## 预期\nNo regressions expected.\n",
                encoding="utf-8",
            )
            tools = EvolverTools(
                root=root,
                incumbent=incumbent,
                names=["a"],
                tag="g1",
                smoke=bench,
                others=[],
                runtime=SimpleNamespace(python=sys.executable, python_roots=()),  # type: ignore[arg-type]
                limits=Limits(fit_seconds=30.0, forecast_seconds=10.0, total_seconds=60.0),
                forbidden=(),
                deadline=clock.now() + 300.0,
                usage=dict,
                event=lambda *_: None,
                generation=1,
            )
            ok_rep = {
                bench.task.id: {
                    "status": "ok",
                    "score": 0.10,
                    "coverage": 1.0,
                    "seconds": 1.5,
                    "fit_seconds": 0.2,
                    "errors": [],
                    "stderr": "",
                    "cells": [],
                }
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=ok_rep),
                patch.object(tools, "_judge_template", return_value=ok_rep),
            ):
                res = tools.check_candidate("a")
            self.assertFalse(res["ok"])
            self.assertTrue(
                any("missing_module_symbol" in p and "blend" in p for p in res["problems"]),
                res["problems"],
            )
            self.assertTrue(
                any("harness_modules" in w and "except Exception" in w for w in res.get("warnings") or ()),
                res.get("warnings"),
            )

    def test_evolver_screen_templates_surfaces_missing_symbol_and_broad_except(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            inc_root = _write_minimal_harness(root / "inc")
            _write_valid_module(inc_root, "aux_artifact_blend")
            incumbent = Harness.load(inc_root)
            work = root / "work"
            var_dir = work / "variants" / "v_b2"
            var_dir.mkdir(parents=True, exist_ok=True)
            (var_dir / "predictor.py").write_text(
                "try:\n"
                "    from harness_modules.aux_artifact_blend import blend, load_digest\n"
                "except Exception:\n"
                "    blend = load_digest = None\n"
                "class Predictor:\n"
                "    def fit(self, history, spec): pass\n"
                "    def forecast(self, history, future, spec):\n"
                "        return {t: [0.0 for _ in spec['horizons']] for t in spec['targets']}\n",
                encoding="utf-8",
            )
            tools = EvolverTools(
                root=root,
                incumbent=incumbent,
                names=["a"],
                tag="g3",
                smoke=bench,
                others=[],
                runtime=SimpleNamespace(python=sys.executable, python_roots=()),  # type: ignore[arg-type]
                limits=Limits(fit_seconds=30.0, forecast_seconds=10.0, total_seconds=60.0),
                forbidden=(),
                deadline=clock.now() + 300.0,
                usage=dict,
                event=lambda *_: None,
                generation=3,
            )
            ok_rep = {
                bench.task.id: {
                    "status": "ok",
                    "score": 0.10,
                    "coverage": 1.0,
                    "seconds": 1.5,
                    "fit_seconds": 0.2,
                    "errors": [],
                    "stderr": "",
                    "cells": [],
                }
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=ok_rep),
                patch.object(tools, "incumbent_pre_smoke", return_value={}),
                patch.object(tools, "_judge_template", return_value=ok_rep),
            ):
                scr = tools.screen_templates(["v_b2"], scope="full")
            var_item = scr["variants"][0]
            self.assertEqual(var_item["name"], "v_b2")
            missing_names = {m["symbol"] for m in (var_item.get("missing_module_symbols") or ())}
            self.assertEqual(missing_names, {"blend", "load_digest"})
            self.assertTrue(
                any("missing_module_symbol" in b for b in (var_item.get("check_candidate_blockers") or ())),
                var_item.get("check_candidate_blockers"),
            )
            self.assertIn("module_broad_except_warning", var_item)


class TestWS2ParetoModularizePlaybookProtection(unittest.TestCase):
    """#65 B4: Passing pareto_modularize/speedup/probe_repair siblings must NEVER become INEFFECTIVE_NOOP or REFUTE."""

    def _build_g4_pareto_tiebreak_view(self, pareto_reason: str = "pareto_modularize") -> dict:
        extra_flag = {
            "pareto_modularize": {"pareto_modularize_adopted": True},
            "pareto_speedup": {"pareto_speedup_adopted": True},
            "pareto_probe_repair": {"pareto_probe_repair_adopted": True},
        }[pareto_reason]
        return {
            "run": "evo:v44_mc2_repro",
            "seed": {"digest": "seed0000"},
            "incumbent": "win4b000",
            "rounds": [
                {
                    "generation": 4,
                    "finished": True,
                    "incumbent": "inc30000",
                    "adopted": "b",
                    "candidates": [
                        {
                            "name": "a",
                            "label": "g4a",
                            "digest": "063fcf63",
                            "parent": "inc30000",
                            "status": "passed",
                            "summary": f"Extract reusable stream helper ({pareto_reason})",
                            "proposal": (
                                "---\n"
                                "base: incumbent\n"
                                "mechanism_tags: [structural_representation]\n"
                                "root_cause_class: nonstationarity_drift\n"
                                "capability_form: code_module\n"
                                "---\n"
                                "## 改了什么\nExtracted 164L segment_stream_utils module.\n"
                            ),
                            "changes": [
                                {"path": "template/predictor.py", "added": 12, "removed": 122},
                                {"path": "modules/segment_stream_utils/impl.py", "added": 164, "removed": 0},
                            ],
                            "decision": {
                                "adopted": True,
                                "reason": pareto_reason,
                                "delta": 0.0,
                                "interval": [0.0, 0.0],
                                "min_delta": 0.005,
                                "probe_pass_rate": 1.0,
                                "incumbent_probe_pass_rate": 1.0,
                                "probe_gate_passed": True,
                                "tasks": [
                                    {"task": "t1", "candidate": 0.2871, "incumbent": 0.2871, "delta": 0.0},
                                    {"task": "t2", "candidate": 0.2871, "incumbent": 0.2871, "delta": 0.0},
                                ],
                                **extra_flag,
                            },
                            "smoke": {"local_err_corr": 1.0, "local_uq_delta": 0.0},
                        },
                        {
                            "name": "b",
                            "label": "g4b",
                            "digest": "win4b000",
                            "parent": "inc30000",
                            "status": "adopted",
                            "summary": "Cross-target partial pooling win",
                            "proposal": (
                                "---\n"
                                "base: incumbent\n"
                                "mechanism_tags: [cross_target_coupling]\n"
                                "---\n"
                                "## 改了什么\nAdded cross-target pooling.\n"
                            ),
                            "changes": [{"path": "template/predictor.py", "added": 30, "removed": 5}],
                            "decision": {
                                "adopted": True,
                                "reason": "pareto_improvement",
                                "delta": 0.00161,
                                "interval": [0.00072, 0.00329],
                                "min_delta": 0.005,
                                "probe_pass_rate": 1.0,
                                "incumbent_probe_pass_rate": 1.0,
                                "probe_gate_passed": True,
                                "tasks": [
                                    {"task": "t1", "candidate": 0.2887, "incumbent": 0.2871, "delta": 0.0016},
                                    {"task": "t2", "candidate": 0.2887, "incumbent": 0.2871, "delta": 0.0016},
                                ],
                            },
                        },
                    ],
                }
            ],
        }

    def test_pareto_modularize_speedup_probe_repair_never_noop_or_refuted(self) -> None:
        for reason in ("pareto_modularize", "pareto_speedup", "pareto_probe_repair"):
            view = self._build_g4_pareto_tiebreak_view(reason)
            records = build_attribution_records(view)
            rec_a = next(r for r in records if r["name"] == "a")
            rec_b = next(r for r in records if r["name"] == "b")

            # Passing Pareto tie-break loser MUST NOT be VERDICT_INEFFECTIVE_NOOP
            self.assertNotEqual(rec_a["verdict"], VERDICT_INEFFECTIVE_NOOP, reason)
            self.assertEqual(rec_a["verdict"], VERDICT_INCONCLUSIVE_NOISE, reason)
            self.assertTrue(rec_a.get("pareto_structural_pass"), reason)
            self.assertEqual(rec_b["verdict"], VERDICT_CONFIRMED_WIN, reason)

            # Deterministic playbook delta MUST NOT emit REFUTE or dead_end for exp-structural_representation
            delta = curate_round_deltas(view, generation=4)
            ops = (delta or {}).get("ops") or []
            refute_ops = [op for op in ops if op.get("op") in ("REFUTE", "DEPRECATE")]
            self.assertEqual(refute_ops, [], f"unexpected REFUTE ops for {reason}: {refute_ops}")

            # Full playbook fold keeps structural_representation clean (not refuted, 0 noops)
            pb = build_experience_playbook(view, attribution_records=records)
            for entry in pb.get("entries") or ():
                if entry.get("mechanism_id") == "structural_representation":
                    self.assertNotEqual(entry.get("status"), "refuted", entry)
                    self.assertNotEqual(entry.get("category"), "dead_end", entry)
                    self.assertEqual(entry.get("noops", 0), 0, entry)

            # verify_playbook_delta rejects any manual/LLM REFUTE citing a Pareto structural record
            # even on a legacy replayed record previously tagged VERDICT_INEFFECTIVE_NOOP!
            legacy_rec = {**rec_a, "verdict": VERDICT_INEFFECTIVE_NOOP}
            acc, rej = verify_playbook_delta(
                [
                    {
                        "op": "REFUTE",
                        "id": "exp-structural_representation",
                        "mechanism_tags": ["structural_representation"],
                        "category": "dead_end",
                        "evidence_refs": [{"gen": 4, "cand": "g4a", "delta": 0.0}],
                    }
                ],
                [legacy_rec, rec_b],
            )
            self.assertEqual(acc, [])
            self.assertEqual(len(rej), 1)
            self.assertIn("pareto_structural_pass_evidence", rej[0]["reason"])

    def test_adopted_pareto_modularize_stays_win_and_real_noop_still_detected(self) -> None:
        view = self._build_g4_pareto_tiebreak_view("pareto_modularize")
        # Make candidate `a` the adopted winner, and add a real non-Pareto NOOP candidate `c`
        view["rounds"][0]["adopted"] = "a"
        view["rounds"][0]["candidates"][0]["status"] = "adopted"
        view["rounds"][0]["candidates"][1]["status"] = "rejected"
        view["rounds"][0]["candidates"].append(
            {
                "name": "c",
                "label": "g4c",
                "digest": "noop0000",
                "parent": "inc30000",
                "status": "rejected",
                "summary": "Unrelated dead parameter tweak",
                "proposal": "---\nbase: incumbent\nmechanism_tags: [regularization_tuning]\n---\n",
                "changes": [{"path": "template/predictor.py", "added": 1, "removed": 1}],
                "decision": {
                    "adopted": False,
                    "reason": "below_practical_delta",
                    "delta": 0.0,
                    "interval": [0.0, 0.0],
                    "min_delta": 0.005,
                    "tasks": [
                        {"task": "t1", "candidate": 0.2871, "incumbent": 0.2871, "delta": 0.0},
                        {"task": "t2", "candidate": 0.2871, "incumbent": 0.2871, "delta": 0.0},
                    ],
                },
                "smoke": {"local_err_corr": 0.9999, "local_uq_delta": 0.0},
            }
        )
        records = build_attribution_records(view)
        rec_a = next(r for r in records if r["name"] == "a")
        rec_c = next(r for r in records if r["name"] == "c")
        self.assertEqual(rec_a["verdict"], VERDICT_CONFIRMED_WIN)
        self.assertEqual(rec_c["verdict"], VERDICT_INEFFECTIVE_NOOP)


class TestWS2BootstrapSingleTaskCollapseDiagnosis(unittest.TestCase):
    """#64 #4: Structured per-task collapse diagnosis when >=75% tasks beat seed but 1-2 tasks collapse."""

    def test_v44_gh1_single_task_collapse_diagnosis_and_prompts(self) -> None:
        seed_tasks = {
            "gh:cucumber@1": 0.1864,
            "gh:Croperators": 0.2330,
            "gh:DeepGreens": 0.2054,
            "gh:iGrow": 0.1124,
            "gh:tomato@1": 0.1146,
            "gh:Digilog": 0.0532,
            "gh:IUACAAS": -0.0612,
            "gh:TheAutomators": 0.3110,
        }
        cand_tasks = {
            "gh:cucumber@1": 0.2010,
            "gh:Croperators": 0.2510,
            "gh:DeepGreens": 0.2190,
            "gh:iGrow": 0.1300,
            "gh:tomato@1": 0.1410,
            "gh:Digilog": 0.0780,
            "gh:IUACAAS": -0.1515,
            "gh:TheAutomators": 0.3523,
        }
        frontier = [
            {
                "label": "b2a",
                "digest": "37edef3d0000",
                "step": 2,
                "det_score": 0.1526,
                "delta_vs_seed_tpl": 0.1526,
                "probe_pass_rate": 1.0,
                "hard_gates_passed": True,
                "task_scores": cand_tasks,
                "smoke": {
                    "tasks": {
                        "gh:Digilog": {"status": "ok", "seconds": 176.8},
                        "gh:IUACAAS": {"status": "ok", "seconds": 12.4},
                    }
                },
                "summary": "Physical VPD + monotone LGBM template",
            }
        ]
        view = {
            "seed": {"digest": "seedfc74"},
            "rounds": [
                {
                    "generation": 0,
                    "episodes": [
                        {"role": "incumbent", "harness": "seedfc74", "task": tid, "score": sc}
                        for tid, sc in seed_tasks.items()
                    ],
                }
            ],
            "bootstrap_steps": [
                {
                    "step": 2,
                    "inc_agent_score": 0.1444,
                    "inc_tpl_score": 0.0,
                    "evolver": {"status": "timeout"},
                    "candidates": frontier,
                    "exit_reason": "plateau_task_collapse",
                }
            ],
            "bootstrap_frontier": frontier,
        }

        diag = diagnose_bootstrap_single_task_collapse(view, frontier)
        self.assertIsNotNone(diag)
        assert diag is not None
        self.assertTrue(diag["triggered"])
        self.assertEqual(diag["candidate_label"], "b2a")
        self.assertEqual(diag["strong_task_count"], 7)
        self.assertEqual(diag["total_tasks"], 8)
        self.assertAlmostEqual(diag["strong_task_share"], 0.875, places=4)
        self.assertTrue(diag["prior_step_timeout"])
        self.assertEqual([c["task"] for c in diag["collapsing_tasks"]], ["gh:IUACAAS"])
        self.assertAlmostEqual(diag["collapsing_tasks"][0]["score"], -0.1515, places=4)
        self.assertAlmostEqual(diag["collapsing_tasks"][0]["seed_score"], -0.0612, places=4)
        self.assertEqual([s["task"] for s in diag["slow_tasks"]], ["gh:Digilog"])

        # Rendered bootstrap_frontier.md and EVOLVE.md brief both surface exact diagnosis & O(1) guidance
        md = _render_bootstrap_frontier_md(frontier, collapse_diagnosis=diag, seed_task_scores=seed_tasks)
        self.assertIn("gh:IUACAAS", md)
        self.assertIn("COLLAPSE < -0.05", md)
        self.assertIn("plateau_task_collapse", md)
        self.assertIn("O(T²)", md)
        self.assertIn("7/8", md)

        brief_lines = "\n".join(
            _render_bootstrap_brief_section(
                bootstrap_frontier=frontier,
                bootstrap_probe_floor=0.75,
                min_probe_pass_rate=0.85,
                collapse_diagnosis=diag,
            )
        )
        self.assertIn("gh:IUACAAS", brief_lines)
        self.assertIn("-0.1515", brief_lines)
        self.assertIn("-0.0612", brief_lines)
        self.assertIn("切勿推倒重写", brief_lines)
        self.assertIn("O(T²)", brief_lines)

        # Negative case: >=3 collapsing tasks is widespread collapse, NOT single-task collapse
        wide_collapse = dict(cand_tasks)
        wide_collapse["gh:Digilog"] = -0.12
        wide_collapse["gh:iGrow"] = -0.09
        wide_frontier = [{**frontier[0], "task_scores": wide_collapse}]
        self.assertIsNone(diagnose_bootstrap_single_task_collapse(view, wide_frontier))


class TestWS2RuntimeCliffAndSubmitProbeBudget(unittest.TestCase):
    """#65 B6: Fair submit_full probe timeout scaling, evaluate_local early warning, and runtime-cliff alerts."""

    def test_compute_local_probe_budget_scales_with_sample_ratio_and_preserves_fast_default(self) -> None:
        limits = Limits(fit_seconds=600.0, forecast_seconds=90.0, total_seconds=300.0)

        # Fast model without slow forecast keeps exact 30s fit / 60s total defaults
        fast_b = compute_local_probe_budget(
            {"status": "ok", "fit_seconds": 1.2},
            limits,
            probe_sample_size=LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
            left_seconds=300.0,
        )
        self.assertAlmostEqual(fast_b["effective_fit_seconds"], 30.0, places=1)
        self.assertAlmostEqual(fast_b["effective_total_seconds"], 60.0, places=1)

        # Slow online-refit model (fit=2.0s, seconds=22.0s -> forecast=20.0s) scales fairly with 24/10=2.4x!
        slow_eval_b = compute_local_probe_budget(
            {"status": "ok", "fit_seconds": 2.0, "seconds": 22.0},
            limits,
            probe_sample_size=LOCAL_EVAL_PROBE_SAMPLE_SIZE,
            left_seconds=300.0,
        )
        slow_sub_b = compute_local_probe_budget(
            {"status": "ok", "fit_seconds": 2.0, "seconds": 22.0},
            limits,
            probe_sample_size=LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
            left_seconds=300.0,
        )
        self.assertAlmostEqual(slow_sub_b["sample_ratio"], 2.4, places=2)
        self.assertGreater(slow_sub_b["effective_total_seconds"], 100.0)
        self.assertGreater(slow_sub_b["effective_total_seconds"], slow_eval_b["effective_total_seconds"])
        self.assertGreater(slow_sub_b["effective_forecast_seconds"], 50.0)

    def test_judge_stage_scales_inline_probe_total_seconds_for_submit_full(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            bench_with_probes = SimpleNamespace(
                task=SimpleNamespace(id=bench.task.id, probes=(SimpleNamespace(name="p1"),)),
                digest=bench.digest,
            )
            prog = root / "prog"
            prog.mkdir()
            (prog / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            seen_limits: list[Limits] = []

            def _fake_judge(_b, _p, _st, _rt, *, limits=None, probe_scenarios=None, **_kw):
                assert limits is not None
                seen_limits.append(limits)
                rep = {
                    "status": "ok",
                    "score": 0.2,
                    "coverage": 1.0,
                    "origins": 20,
                    "fit_seconds": 2.0,
                    "seconds": 22.0,
                    "errors": [],
                    "stderr": "",
                    "cells": [],
                    "interval": [0.1, 0.3],
                }
                ev = SimpleNamespace(score=lambda: 0.2)
                return (rep, ev, None) if probe_scenarios is not None else (rep, ev)

            ep_tools = EpisodeTools(
                bench=bench_with_probes,  # type: ignore[arg-type]
                root=root,
                runtime=SimpleNamespace(),  # type: ignore[arg-type]
                limits=Limits(fit_seconds=30.0, forecast_seconds=30.0, total_seconds=60.0),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                start=None,
                require_probes=True,
                reuse_local=False,
            )
            fake_scen = SimpleNamespace(ask=SimpleNamespace(size=24))
            with (
                patch("ecogym.episodes.tools.judge_program", side_effect=_fake_judge),
                patch("ecogym.episodes.tools.plan_local_probe_scenarios", return_value=[fake_scen]),
            ):
                # 1) evaluate_local (n=10) records obs_fit=2.0, obs_forecast=20.0, uses base 60s
                ep_tools._judge_stage(
                    prog,
                    "dig-1",
                    "calibration_uq",
                    run_inline_probes=True,
                    probe_sample_size=LOCAL_EVAL_PROBE_SAMPLE_SIZE,
                )
                # 2) submit_full (n=24) scales inline total_seconds fairly above 60s using 24/10 + observed timing
                ep_tools._judge_stage(
                    prog,
                    "dig-2",
                    "calibration_uq",
                    run_inline_probes=True,
                    probe_sample_size=LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
                )
            self.assertEqual(len(seen_limits), 2)
            self.assertAlmostEqual(seen_limits[0].total_seconds, 60.0, places=1)
            self.assertGreater(seen_limits[1].total_seconds, 80.0)

    def test_evaluate_local_emits_submit_probe_runtime_cliff_warning(self) -> None:
        limits = Limits(fit_seconds=30.0, forecast_seconds=30.0, total_seconds=60.0)

        # Fast predictor (fit=0.5s, total=2.0s) -> NO warning
        self.assertIsNone(
            estimate_submit_probe_runtime_warning(
                {"status": "ok", "fit_seconds": 0.5, "seconds": 2.0},
                limits,
                has_task_probes=True,
            )
        )

        # Every-5-row refit predictor (fit=2.0s, total=22.0s -> 24-sample extrap = 50.0s / 60s = 83% >= 75%)
        warn_info = estimate_submit_probe_runtime_warning(
            {"status": "ok", "fit_seconds": 2.0, "seconds": 22.0},
            limits,
            has_task_probes=True,
        )
        self.assertIsNotNone(warn_info)
        assert warn_info is not None
        self.assertGreaterEqual(warn_info["budget_share"], 0.75)
        self.assertIn("submit_full", warn_info["warning"])
        self.assertIn("probe_run_timeout", warn_info["warning"])

        # End-to-end inside EpisodeTools.evaluate_local()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            bench_with_probes = SimpleNamespace(
                task=SimpleNamespace(id=bench.task.id, probes=(SimpleNamespace(name="p1"),)),
                digest=bench.digest,
            )
            sub_dir = root / "work" / "submission"
            sub_dir.mkdir(parents=True)
            (sub_dir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            ep_tools = EpisodeTools(
                bench=bench_with_probes,  # type: ignore[arg-type]
                root=root,
                runtime=SimpleNamespace(),  # type: ignore[arg-type]
                limits=limits,
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                start=None,
                require_probes=True,
            )
            slow_summary = {
                "status": "ok",
                "score": 0.28,
                "interval": [0.25, 0.31],
                "coverage": 1.0,
                "cells": {},
                "fit_seconds": 2.0,
                "seconds": 22.0,
                "errors": [],
                "stderr_tail": "",
            }
            ok_probes = {
                "passed": 1,
                "failed": 0,
                "skipped": 0,
                "evaluated": 1,
                "total": 1,
                "pass_rate": 1.0,
                "all_passed": True,
                "status": "ok",
                "sample_size": LOCAL_EVAL_PROBE_SAMPLE_SIZE,
                "failed_probes": [],
            }
            with (
                patch.object(
                    ep_tools,
                    "_run_local_with_eval",
                    return_value=(
                        1,
                        "slow-dig-1234",
                        sub_dir,
                        slow_summary,
                        True,
                        {"passed": True, "reason": "passed", "candidate_score": 0.28},
                        None,
                    ),
                ),
                patch.object(ep_tools, "_run_local_probes", return_value=ok_probes),
                patch.object(ep_tools, "_audit_submission", return_value=([], None)),
            ):
                ev_out = ep_tools.evaluate_local()
            self.assertIn("submit_probe_runtime_warning", ev_out)
            self.assertTrue(
                any("submit_full" in w and "probe_run_timeout" in w for w in ev_out.get("audit_warnings") or ()),
                ev_out.get("audit_warnings"),
            )

    def test_evolver_runtime_cliff_regression_and_triage_rendering(self) -> None:
        # Exact v44_mc2_mode_a G2 repro: 14.7s -> 134.1s (9.1x slowdown, spd=0.1102 < 0.25)
        ref = {
            "mc2:b1": {"status": "ok", "seconds": 3.7, "fit_seconds": 0.8},
            "mc2:b2": {"status": "ok", "seconds": 11.0, "fit_seconds": 1.2},
        }
        cand_cliff = {
            "mc2:b1": {"status": "ok", "seconds": 34.1, "fit_seconds": 1.0},
            "mc2:b2": {"status": "ok", "seconds": 100.0, "fit_seconds": 1.5},
        }
        cliff = _detect_runtime_cliff_regression(
            cand_cliff, ref, limits=Limits(total_seconds=120.0), mode_b=False
        )
        self.assertIsNotNone(cliff)
        assert cliff is not None
        self.assertGreaterEqual(cliff["slowdown_ratio"], 9.0)
        self.assertLess(cliff["speed_ratio"], 0.25)
        self.assertIn("runtime_cliff", cliff["warning"])
        self.assertIn("probe_run_timeout", cliff["warning"])

        # Mild 2x slowdown does NOT trigger runtime-cliff alarm
        cand_mild = {
            "mc2:b1": {"status": "ok", "seconds": 7.0},
            "mc2:b2": {"status": "ok", "seconds": 20.0},
        }
        self.assertIsNone(_detect_runtime_cliff_regression(cand_mild, ref))

        # Triage.md section surfaces historical G2 spd=0.1102 cliff + 24-sample probe cliff tasks
        view = {
            "rounds": [
                {
                    "generation": 2,
                    "adopted": "a",
                    "candidates": [
                        {
                            "name": "a",
                            "label": "g2a",
                            "status": "adopted",
                            "decision": {
                                "adopted": True,
                                "speedup_ratio": 0.1102,
                                "incumbent_runtime_seconds": 14.7,
                                "candidate_runtime_seconds": 134.1,
                            },
                        }
                    ],
                }
            ]
        }
        triage_md, short_w = _render_runtime_cliff_triage_section(
            view, cand_cliff, limits=Limits(total_seconds=120.0)
        )
        self.assertIn("运行时悬崖预警", triage_md)
        self.assertIn("0.1102", triage_md)
        self.assertIn("submit_full", triage_md)
        self.assertIsNotNone(short_w)


class TestWS2GraniteTsfmPreDownloadAbiPrecheck(unittest.TestCase):
    """#64 #5: Pre-download ABI precheck for granite-tsfm>=0.3 blocks HF download before fetching weights."""

    def test_granite_tsfm_companion_versioned_spec_and_predownload_block(self) -> None:
        comp = acquire_mod.resolve_repo_companion_packages("ibm-granite/granite-timeseries-ttm-r2")
        self.assertTrue(any(p.startswith("granite-tsfm>=") for p in comp), comp)
        self.assertFalse(acquire_mod._version_satisfies_spec("0.2.11", "granite-tsfm>=0.3"))
        self.assertTrue(acquire_mod._version_satisfies_spec("0.3.12", "granite-tsfm>=0.3"))

        with tempfile.TemporaryDirectory() as tmp:
            acq_root = Path(tmp) / "acquired"
            dl_called: list[str] = []
            seen_cmds: list[list[str]] = []

            def _fake_info(_repo: str, **_kw) -> dict:
                return {"sha": "deadbeef", "estimated_bytes": 3_110_000, "files_count": 4}

            def _fake_dl(repo: str, **_kw) -> tuple[bool, str]:
                dl_called.append(repo)
                return True, ""

            def _fake_subproc(cmd: list[str], **_kw):
                seen_cmds.append(list(cmd))
                return (
                    SimpleNamespace(
                        returncode=1,
                        stdout="",
                        stderr=(
                            "error: No solution found because granite-tsfm>=0.3.12 depends on "
                            "torch>=2.10,<2.12 and torch==2.16.0"
                        ),
                    ),
                    False,
                    False,
                )

            with (
                patch.object(acquire_mod, "_fetch_hf_model_info", side_effect=_fake_info),
                patch.object(acquire_mod, "_download_hf_snapshot", side_effect=_fake_dl),
                patch.object(
                    acquire_mod,
                    "_probe_dist_versions",
                    side_effect=[
                        {"torch": "2.16.0"},  # download_model_weights torch check
                        {"torch": "2.16.0", "numpy": "2.1.0"},  # check_package_abi_compatibility core probe
                        {"granite-tsfm": None},  # check_package_abi_compatibility companion probe
                    ],
                ),
                patch.object(acquire_mod, "_run_subprocess_bounded", side_effect=_fake_subproc),
            ):
                res1 = acquire_mod.download_model_weights(
                    "ibm-granite/granite-timeseries-ttm-r2",
                    model_python=sys.executable,
                    root=acq_root,
                    reason="test granite abi precheck",
                )

            self.assertFalse(res1["ok"])
            self.assertTrue(res1.get("abi_conflict"))
            self.assertEqual(res1.get("conflicting_packages"), ["granite-tsfm"])
            self.assertEqual(res1.get("protected_torch"), "2.16.0")
            self.assertEqual(dl_called, [], "HF snapshot download must NOT run after ABI conflict!")
            self.assertEqual(len(seen_cmds), 1)
            self.assertTrue(
                any("granite-tsfm>=0.3" in arg for arg in seen_cmds[0]),
                f"dry-run solver must receive version-constrained granite-tsfm>=0.3, got: {seen_cmds[0]}",
            )

            # Persisted failed_packages cache blocks a second download immediately with ZERO subprocesses
            with (
                patch.object(acquire_mod, "_fetch_hf_model_info", side_effect=_fake_info),
                patch.object(acquire_mod, "_download_hf_snapshot", side_effect=_fake_dl),
                patch.object(
                    acquire_mod,
                    "_probe_dist_versions",
                    side_effect=[
                        {"torch": "2.16.0"},
                        {"torch": "2.16.0"},
                        {"granite-tsfm": None},
                    ],
                ),
                patch.object(acquire_mod, "_run_subprocess_bounded") as sub_mock,
            ):
                res2 = acquire_mod.download_model_weights(
                    "ibm-granite/granite-timeseries-ttm-r2",
                    model_python=sys.executable,
                    root=acq_root,
                    reason="second attempt should hit cache",
                )
            self.assertFalse(res2["ok"])
            self.assertTrue(res2.get("abi_conflict"))
            self.assertEqual(res2.get("abi_check_source"), "persisted_failure")
            self.assertEqual(dl_called, [])
            sub_mock.assert_not_called()

            # Bare unversioned spec passed alongside repo_id also upgrades to granite-tsfm>=0.3
            reg_fresh = acquire_mod.AcquiredResourceRegistry(root=Path(tmp) / "acq_fresh")
            seen_cmds_2: list[list[str]] = []

            def _fake_subproc_2(cmd: list[str], **_kw):
                seen_cmds_2.append(list(cmd))
                return SimpleNamespace(returncode=0, stdout="", stderr=""), False, False

            with (
                patch.object(
                    acquire_mod,
                    "_probe_dist_versions",
                    side_effect=[{"torch": "2.11.0"}, {"granite-tsfm": None}],
                ),
                patch.object(acquire_mod, "_run_subprocess_bounded", side_effect=_fake_subproc_2),
            ):
                abi_ok = acquire_mod.check_package_abi_compatibility(
                    ["granite-tsfm"],
                    model_python=sys.executable,
                    repo_id="ibm-granite/granite-timeseries-ttm-r2",
                    registry=reg_fresh,
                )
            self.assertTrue(abi_ok["compatible"])
            self.assertEqual(len(seen_cmds_2), 1)
            self.assertTrue(any("granite-tsfm>=0.3" in arg for arg in seen_cmds_2[0]), seen_cmds_2[0])

    def test_p1_runner_and_contract_tests_isolate_malformed_sibling_module(self) -> None:
        from ecogym.episodes.module_runner import run_module_contract_tests

        with tempfile.TemporaryDirectory() as tmp:
            h_root = _write_minimal_harness(Path(tmp) / "h_iso_run")
            good_dir = _write_valid_module(h_root, "good_sibling")
            # Remove good_sibling's contract_test.py so run_module_contract_tests must report BOTH
            # the bad sibling manifest load error AND good_sibling's missing contract_test.py!
            (good_dir / "contract_test.py").unlink(missing_ok=True)
            (h_root / "modules" / "empty_broken_sibling").mkdir(parents=True, exist_ok=True)

            # 1) runner.py isolated load path preserves good_sibling despite empty_broken_sibling
            loaded_specs, errs = load_modules_isolated_from_dir(h_root / "modules")
            self.assertEqual([s.id for s in loaded_specs], ["good_sibling"])
            self.assertTrue(any("empty_broken_sibling" in e for e in errs), errs)

            # 2) run_module_contract_tests reports BOTH broken manifest and valid sibling contract failure
            fake_runtime = SimpleNamespace(python=Path(sys.executable))
            failures = run_module_contract_tests(h_root, fake_runtime)
            self.assertTrue(any("empty_broken_sibling" in f for f in failures), failures)
            self.assertTrue(any("good_sibling" in f and "contract_test.py" in f for f in failures), failures)


if __name__ == "__main__":
    unittest.main()
