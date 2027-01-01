"""V31 Pillar 5 & 6 automated Colab release, AST/overlay sync, deterministic SHA, and core-purity tests."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_colab_release.py"


def _load_release_module():
    spec = importlib.util.spec_from_file_location("build_colab_release", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestV31ColabReleaseSyncAndCorePurity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rel = _load_release_module()

    def test_core_purity_is_clean_and_catches_domain_and_library_leaks(self) -> None:
        # 1) Live repository core modules pass with 0 violations
        violations = self.rel.validate_core_purity(REPO_ROOT)
        self.assertEqual(violations, [], f"Core purity violations: {violations}")

        # 2) Docstrings / comments do not false-trigger, while executable strings/imports/idents DO trigger!
        benign_src = (
            '"""Historical note mentioning NEON_TOMB, chlorophyll, greenhouse, pygam, neuralforecast."""\n'
            "# Comment about NEON_BARC and pygam\n"
            "def f(x: float) -> float:\n"
            '    """Docstring mentioning chlorophyll and greenhouse."""\n'
            "    return x + 1.0\n"
        )
        self.assertEqual(self.rel.check_source_purity(benign_src, "src/ecogym/protocol/fake.py"), [])

        for label, bad_src, expected_term in (
            ("domain_str", 'def f():\n    return "NEON_TOMB"\n', "NEON_"),
            ("target_str", 'def f():\n    return "chlorophyll_a"\n', "chlorophyll"),
            ("suite_str", 'def f():\n    return "greenhouse.control.climate@1"\n', "greenhouse"),
            ("ext_import", "import pygam\n", "pygam"),
            ("ext_from_import", "from neuralforecast.models import TiDE\n", "neuralforecast"),
            ("ident_leak", "chlorophyll_scale = 1.0\n", "chlorophyll"),
        ):
            with self.subTest(case=label):
                leaks = self.rel.check_source_purity(bad_src, "src/ecogym/evolution/fake.py")
                self.assertTrue(leaks, f"{label} must trigger purity violation")
                self.assertTrue(any(expected_term.lower() in v.lower() for v in leaks), leaks)

    def test_deterministic_tarball_repeatability_and_packaging_completeness(self) -> None:
        # Two consecutive builds produce byte-for-byte identical SHA256
        bytes_1, rels_1 = self.rel.build_deterministic_src_tarball_bytes(REPO_ROOT)
        bytes_2, rels_2 = self.rel.build_deterministic_src_tarball_bytes(REPO_ROOT)
        self.assertEqual(rels_1, rels_2)
        self.assertEqual(hashlib.sha256(bytes_1).hexdigest(), hashlib.sha256(bytes_2).hexdigest())
        self.assertEqual(bytes_1, bytes_2)

        # Verify packaging metadata & deterministic tar headers (mtime=0, uid=0, gid=0)
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp) / "src.tar.gz"
            tpath.write_bytes(bytes_1)
            with tarfile.open(tpath, "r:gz") as tf:
                members = tf.getmembers()
                names = {m.name for m in members}
                for req in ("pyproject.toml", "README.md", "MANIFEST.in", "LICENSE", "NOTICE"):
                    self.assertIn(req, names)
                self.assertIn("src/ecogym/__init__.py", names)
                self.assertIn("src/ecogym/episodes/outcome.py", names)
                self.assertIn("src/ecogym/episodes/models/sandbox_py.py", names)
                for m in members:
                    self.assertEqual(m.mtime, 0)
                    self.assertEqual(m.uid, 0)
                    self.assertEqual(m.gid, 0)

    def test_neon_overlay_validator_catches_6c3e8d6_mode_a_regression(self) -> None:
        # Replicate the exact pre-6c3e8d6 Mode A bug where neon_weather_patch sat between `if` and `else:`!
        broken_nb = {
            "cells": [
                {
                    "cell_type": "code",
                    "source": [
                        "if data_all5_tar.is_file():\n",
                        "    pass\n",
                        "neon_weather_patch = DRV_BUNDLES / 'ecogym-neon-weather-v28.tar.gz'\n",
                        "if neon_weather_patch.is_file():\n",
                        "    pass\n",
                        "else:\n",
                        "    pass\n",
                    ],
                }
            ]
        }
        nested_nb = {
            "cells": [
                {
                    "cell_type": "code",
                    "source": [
                        "if data_all5_tar.is_file():\n",
                        "    neon_weather_patch = DRV_BUNDLES / 'ecogym-neon-weather-v28.tar.gz'\n",
                        "    if neon_weather_patch.is_file():\n",
                        "        pass\n",
                        "else:\n",
                        "    pass\n",
                    ],
                }
            ]
        }
        good_nb = {
            "cells": [
                {
                    "cell_type": "code",
                    "source": [
                        "if data_all5_tar.is_file():\n",
                        "    pass\n",
                        "else:\n",
                        "    pass\n",
                        "neon_weather_patch = DRV_BUNDLES / 'ecogym-neon-weather-v28.tar.gz'\n",
                        "if neon_weather_patch.is_file():\n",
                        "    pass\n",
                    ],
                }
            ]
        }
        syntax_err_nb = {"cells": [{"cell_type": "code", "source": ["def broken(:\n", "    pass\n"]}]}
        with tempfile.TemporaryDirectory() as tmp:
            p_broken = Path(tmp) / "broken.ipynb"
            p_nested = Path(tmp) / "nested.ipynb"
            p_good = Path(tmp) / "good.ipynb"
            p_syn = Path(tmp) / "syntax_err.ipynb"
            p_broken.write_text(json.dumps(broken_nb), encoding="utf-8")
            p_nested.write_text(json.dumps(nested_nb), encoding="utf-8")
            p_good.write_text(json.dumps(good_nb), encoding="utf-8")
            p_syn.write_text(json.dumps(syntax_err_nb), encoding="utf-8")

            # Note: the pre-6c3e8d6 Mode A bug was valid Python syntax (`else:` bound to `if neon_weather_patch`),
            # which is why validate_neon_weather_overlay AST structural inspection catches it!
            self.assertEqual(self.rel.validate_notebook_ast(p_broken), [])
            self.assertTrue(self.rel.validate_neon_weather_overlay(p_broken))
            self.assertTrue(self.rel.validate_notebook_ast(p_syn))
            self.assertEqual(self.rel.validate_notebook_ast(p_nested), [])
            self.assertTrue(self.rel.validate_neon_weather_overlay(p_nested))
            self.assertEqual(self.rel.validate_notebook_ast(p_good), [])
            self.assertEqual(self.rel.validate_neon_weather_overlay(p_good), [])

    def test_release_roundtrip_idempotency_in_temp_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            # Minimal fake repo containing real colab templates + tiny clean core tree
            (troot / "colab").mkdir(parents=True)
            for tpl_rel in (self.rel.MODE_A_TEMPLATE, self.rel.MODE_B_TEMPLATE):
                shutil.copy2(REPO_ROOT / tpl_rel, troot / tpl_rel)
            for top_file in self.rel.TARBALL_TOP_FILES:
                shutil.copy2(REPO_ROOT / top_file, troot / top_file)
            for rel_dir in self.rel.CORE_PURITY_DOMAIN_DIRS:
                d = troot / rel_dir
                d.mkdir(parents=True, exist_ok=True)
                (d / "__init__.py").write_text('"""Clean core module."""\nVALUE = 1\n', encoding="utf-8")

            for extra_rel in self.rel.CORE_PURITY_EXTRA_FILES:
                dst = troot / extra_rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(REPO_ROOT / extra_rel, dst)

            info1 = self.rel.build_release(troot, release_tag="v45", git_sha="deadbee")
            self.assertEqual(info1["release"], "v45")
            self.assertEqual(len(info1["notebooks"]), len(self.rel.V31_VARIANTS))
            self.assertTrue(all(p.startswith("dist/v45_notebooks/") for p in info1["notebooks"]), info1["notebooks"])
            self.assertEqual(self.rel.check_release(troot, require_dist=True), [])

            # Re-running build_release with default release_tag ("v45") is 100% idempotent
            snap_a = (troot / self.rel.MODE_A_TEMPLATE).read_text(encoding="utf-8")
            snap_b = (troot / self.rel.MODE_B_TEMPLATE).read_text(encoding="utf-8")
            info2 = self.rel.build_release(troot, git_sha="deadbee")
            self.assertEqual(info2["release"], "v45")
            self.assertEqual(info1["src_sha256"], info2["src_sha256"])
            self.assertEqual((troot / self.rel.MODE_A_TEMPLATE).read_text(encoding="utf-8"), snap_a)
            self.assertEqual((troot / self.rel.MODE_B_TEMPLATE).read_text(encoding="utf-8"), snap_b)
            self.assertEqual(self.rel.check_release(troot, release_tag="v45", require_dist=True), [])

    def test_v43_pf5_colab_contracts_hw_concurrency_idle_release_and_ws3_ws4_seam(self) -> None:
        import ast
        from unittest.mock import patch

        from ecogym.evolution.loop import _is_scaffold_boilerplate_impl
        from ecogym.harness.modules import is_scaffold_boilerplate_impl, scaffold_starter_impl
        from ecogym.service import Service

        # 1) Cross-workstream seam: WS-4 loop._is_scaffold_boilerplate_impl matches WS-3 canonical L7 impl
        for scope in ("predictor", "shared", "audit_rule", "agent_tool"):
            starter = scaffold_starter_impl(scope)
            self.assertTrue(is_scaffold_boilerplate_impl(starter), scope)
            self.assertTrue(_is_scaffold_boilerplate_impl(starter), scope)

        # 2) PF-5: Mode B Cell 4 _recommend_mode_b_concurrency mirrors HW-aware sizing (2 vCPU T4 -> c<=4)
        nb_b = json.loads((REPO_ROOT / self.rel.MODE_B_TEMPLATE).read_text(encoding="utf-8"))
        c4_b = "".join(nb_b["cells"][4]["source"])
        tree_b = ast.parse(c4_b)
        fn_seg = next(
            ast.get_source_segment(c4_b, n)
            for n in tree_b.body
            if isinstance(n, ast.FunctionDef) and n.name == "_recommend_mode_b_concurrency"
        )
        assert fn_seg is not None
        ns: dict[str, object] = {}
        exec(compile(fn_seg, "mode_b:cell4:_recommend_mode_b_concurrency", "exec"), ns)
        rec_fn = ns["_recommend_mode_b_concurrency"]
        assert callable(rec_fn)

        # 2 vCPU / 12.7 GiB / T4 (sm_75) defaults from 8 -> 4; force=True preserves 8
        c_t4, tier_t4 = rec_fn(8, cpu_count=2, ram_gb=12.7, gpu_vram_gb=15.0, cuda_sm_major=7, gpu_name="Tesla T4")
        self.assertEqual((c_t4, tier_t4), (4, "legacy_fp16"))
        c_t4_forced, _ = rec_fn(
            8, cpu_count=2, ram_gb=12.7, gpu_vram_gb=15.0, cuda_sm_major=7, gpu_name="Tesla T4", force=True
        )
        self.assertEqual(c_t4_forced, 8)
        # 12 vCPU / 53 GiB / L4 (sm_89) keeps 8
        c_l4, tier_l4 = rec_fn(8, cpu_count=12, ram_gb=53.0, gpu_vram_gb=22.5, cuda_sm_major=8, gpu_name="NVIDIA L4")
        self.assertEqual((c_l4, tier_l4), (8, "mid_bf16"))

        # 3) PF-5: Service.release_idle_models recycles idle broker workers when quiescent and skips when busy
        with tempfile.TemporaryDirectory() as tmp:
            svc = Service(Path(tmp) / "ledger.sqlite3")
            try:
                with (
                    patch("ecogym.episodes.models.has_active_model_broker_sessions", return_value=False),
                    patch(
                        "ecogym.episodes.models.recycle_global_broker_workers",
                        return_value={
                            "resident_recycled": 1,
                            "resident_deferred": 0,
                            "sandbox_recycled": 0,
                            "sandbox_deferred": 0,
                        },
                    ) as mock_recycle,
                ):
                    res = svc.release_idle_models()
                self.assertTrue(res["released"])
                self.assertEqual(res["resident_recycled"], 1)
                mock_recycle.assert_called_once()

                with patch("ecogym.episodes.models.has_active_model_broker_sessions", return_value=True):
                    res_busy = svc.release_idle_models()
                self.assertFalse(res_busy["released"])
                self.assertEqual(res_busy["reason"], "active_broker_sessions")
            finally:
                svc.close()

    def test_v44_cross_workstream_seams_bridge_pareto_and_ood_parity(self) -> None:
        from ecogym.episodes.models.acquire import AcquiredResourceRegistry
        from ecogym.episodes.models.policy_contract import evaluate_artifact_inference_safety
        from ecogym.evaluation.gates import (
            PARETO_MODULARIZE_DEFAULT_MIN_REDUCED_WITH_NEW_MODULE,
            GatePolicy,
            evaluate_pareto_modularize,
        )
        from ecogym.evaluation.suite import TaskPair, compare_suite
        from ecogym.evolution.evolver import (
            PARETO_MODULARIZE_DEFAULT_MIN_MODULE_EXTRACT_LINES_REDUCED,
            _classify_acquired_resource_bridges,
            _evaluate_standalone_artifact_ood_gate,
            _verified_pareto_modularize,
        )
        from ecogym.task.suite import SuiteGates

        # 1) WS-A <-> WS-B Seam: AcquiredResourceRegistry host-cache fallback -> _classify_acquired_resource_bridges
        with tempfile.TemporaryDirectory() as tmp:
            acq_root = Path(tmp) / "acquired_models"
            acq_root.mkdir()
            host_cache = Path(tmp) / "host_hf_cache" / "models--amazon--chronos-2"
            host_cache.mkdir(parents=True)
            (host_cache / "model.safetensors").write_bytes(b"weights")
            reg = AcquiredResourceRegistry(acq_root)
            rec = reg.record_model(
                "amazon/chronos-2",
                local_path=host_cache,
                size_bytes=7,
                files_count=1,
                reason="host_catalog_hf_fallback:chronos2_cov",
                sandbox_accessible=False,
                storage_scope="host_hf_cache_only",
            )
            self.assertFalse(rec["sandbox_accessible"])
            self.assertEqual(rec["storage_scope"], "host_hf_cache_only")
            snap = {"acquired_models_dir": str(acq_root), "packages": [], "models": reg.list_models()}
            caps_models = {
                "chronos2_cov": {"status": "ready", "missing_packages": []},
                "chronos2_univar": {"status": "ready", "missing_packages": []},
            }
            bridge = _classify_acquired_resource_bridges(snap, capabilities=caps_models)
            self.assertIn("chronos2_cov", bridge["ready_pretrained_ids"])
            self.assertIn("chronos2_univar", bridge["ready_pretrained_ids"])
            self.assertIn("amazon/chronos-2", bridge["host_cache_only_weights"])
            self.assertEqual(bridge["models"][0]["bridge_status"], "ecogym_models_unlocked")
            self.assertFalse(bridge["models"][0]["sandbox_accessible"])
            self.assertIn("download_model_weights", bridge["models"][0]["sandbox_accessibility_note"])

            # Legacy synthetic snapshot with only reason="host_catalog_hf_fallback:chronos2_cov" also detected
            legacy_snap = {
                "packages": [],
                "models": [
                    {
                        "repo_id": "amazon/chronos-2",
                        "local_path": str(host_cache),
                        "reason": "host_catalog_hf_fallback:chronos2_cov",
                    }
                ],
            }
            bridge_legacy = _classify_acquired_resource_bridges(legacy_snap, capabilities=caps_models)
            self.assertIn("amazon/chronos-2", bridge_legacy["host_cache_only_weights"])
            self.assertFalse(bridge_legacy["models"][0]["sandbox_accessible"])

        # 2) WS-B <-> WS-C Seam: unified pareto_modularize predicate across evolver, gates, and compare_suite
        self.assertEqual(
            PARETO_MODULARIZE_DEFAULT_MIN_MODULE_EXTRACT_LINES_REDUCED,
            PARETO_MODULARIZE_DEFAULT_MIN_REDUCED_WITH_NEW_MODULE,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc_dir = root / "inc"
            cand_dir = root / "cand"
            (inc_dir / "template").mkdir(parents=True)
            (cand_dir / "template").mkdir(parents=True)
            # 614L incumbent -> 522L candidate (-92L = -14.98%, <15% and <100L) + 258L active real module
            (inc_dir / "template" / "predictor.py").write_text(
                "\n".join(f"x_{i} = {i}" for i in range(614)) + "\n",
                encoding="utf-8",
            )
            (cand_dir / "template" / "predictor.py").write_text(
                "from harness_modules.feature_core import compute_core\n"
                + "\n".join(f"x_{i} = {i}" for i in range(521))
                + "\n",
                encoding="utf-8",
            )
            mod_dir = cand_dir / "modules" / "feature_core"
            mod_dir.mkdir(parents=True)
            (mod_dir / "module.toml").write_text(
                'schema = "ecogym.module/1"\n'
                'id = "feature_core"\n'
                "version = 1\n"
                'kind = "transform"\n'
                'scope = "predictor"\n'
                'entrypoint = "impl:compute_core"\n'
                'summary = "Extracted core feature pipeline."\n'
                "timeout_ms = 2000\n"
                'requires = ["numpy"]\n\n'
                "[contract]\n"
                'inputs = "scalar float"\n'
                'outputs = "scalar float"\n'
                "deterministic = true\n"
                "causal = true\n"
                "domain_agnostic = true\n\n"
                "[attribution]\n"
                'root_cause_class = "variance_overfit"\n'
                'mechanism = "Modularized core feature transform."\n'
                'generalization_scope = "Any numeric forecasting panel."\n'
                'why_not_patch = "Reusable standalone transform primitive."\n'
                "evidence_refs = []\n",
                encoding="utf-8",
            )
            (mod_dir / "impl.py").write_text(
                "def compute_core(v: float) -> float:\n"
                + "\n".join(f"    v = v + {i}.0 * 0.0" for i in range(256))
                + "\n    return v\n",
                encoding="utf-8",
            )
            ok_ev, inc_l, cand_l, red_l, mod_l, mod_ids = _verified_pareto_modularize(cand_dir, inc_dir)
            self.assertTrue(ok_ev)
            self.assertEqual((inc_l, cand_l, red_l, mod_l, mod_ids), (614, 522, 92, 258, ["feature_core"]))
            policy = GatePolicy()
            self.assertTrue(
                evaluate_pareto_modularize(
                    policy,
                    mean_delta=0.0,
                    ci_lo=0.0,
                    incumbent_predictor_lines=inc_l,
                    candidate_predictor_lines=cand_l,
                    verified_predictor_modules_added=len(mod_ids),
                    new_module_lines=mod_l,
                    active_predictor_modules_imported=True,
                    hard_gates_passed=True,
                    score_reason="below_practical_delta",
                )
            )
            # compare_suite forwards new_module_lines natively into evaluate_pareto_modularize
            import numpy as np

            from ecogym.evaluation.harness import Evaluation
            from tests.ecogym.helpers import synthetic_bench

            bench = synthetic_bench()
            stage = bench.stage("model_selection")
            genome = bench.genome({
                "solver": "recipe_ridge@1",
                "params": {"terms": [{"op": "target_lag", "k": 0}], "scale": 0.0},
            })
            ev_same = Evaluation(genome, stage, stage.baseline, np.zeros(len(stage.cells)))
            gates = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.05)
            pairs = [TaskPair(task=f"t{i}", candidate=(ev_same,), incumbent=(ev_same,), group="g1") for i in range(4)]
            dec = compare_suite(
                pairs,
                gates,
                seed="v44_seam",
                deterministic=True,
                incumbent_predictor_lines=inc_l,
                candidate_predictor_lines=cand_l,
                verified_predictor_modules_added=len(mod_ids),
                new_module_lines=mod_l,
            )
            self.assertTrue(dec.adopted)
            self.assertEqual(dec.reason, "pareto_modularize")
            self.assertTrue(dec.pareto_modularize_adopted)

        # 3) WS-A <-> WS-B Seam: severe-OOD & pre_uq_sign_inversion parity between policy_contract & evolver
        kw = {
            "action_policy_enforced": True,
            "control_blind": False,
            "blend_uq_gain": 0.020,
            "probe_passed": True,
            "blend_probe_safe": True,
            "tasks_have_probes": True,
            "calibration_pre_mean": 0.250,
            "calibration_uq_mean": 0.130,
            "blend_w": 0.20,
            "blend_stepdown_reason": "pre_uq_sign_inversion",
        }
        direct = evaluate_artifact_inference_safety(**kw)
        via_ev = _evaluate_standalone_artifact_ood_gate(**kw)
        self.assertFalse(direct["safe_for_inference"])
        self.assertFalse(via_ev["safe_for_inference"])
        self.assertTrue(via_ev["severe_ood_blocked"])
        self.assertIn("severe_ood_overfit_marginal_gain", via_ev["unsafe_reasons"])
        self.assertEqual(via_ev["unsafe_reasons"], direct["unsafe_reasons"])

    def test_v45_cross_workstream_seams_quota_fold_modules_and_colab_parity(self) -> None:
        import ast
        from types import SimpleNamespace
        from unittest.mock import patch

        from ecogym.episodes.agent import Session
        from ecogym.episodes.judge import _fresh_copy
        from ecogym.episodes.module_runner import _stage_program_for_probe, run_audit_rule_modules
        from ecogym.evolution.fold import fold
        from ecogym.evolution.loop import Evolution
        from ecogym.harness import Harness
        from ecogym.harness.modules import MODULE_SCHEMA
        from ecogym.kernel.ledger import Ledger
        from ecogym.service import Service

        # 1) WS-1 <-> fold.py <-> service.py seam: round_finished.wall_seconds and evolve_failed.quota_exhausted
        with tempfile.TemporaryDirectory() as td:
            ledger_p = Path(td) / "ledger.sqlite3"
            with Ledger(ledger_p) as led:
                led.append(
                    "evo:v45seam",
                    "evolve_started",
                    {
                        "suite": {"id": "greenhouse.control.climate@1", "digest": "s1", "holdout_tasks": 2},
                        "seed": {"digest": "h0", "name": "seed"},
                        "config": {
                            "suite": "greenhouse.control.climate@1",
                            "model": "ink/m1",
                            "evolver_model": "ink/m1",
                            "auto_resume": True,
                            "generations": 5,
                        },
                    },
                )
                led.append(
                    "evo:v45seam",
                    "round_started",
                    {"generation": 0, "incumbent": "h0", "owner": {"host": "h", "pid": 1}},
                )
                led.append(
                    "evo:v45seam",
                    "round_finished",
                    {"generation": 0, "incumbent": "h0", "outcome": "unchanged", "wall_seconds": 1825.5},
                )
                led.append(
                    "evo:v45seam",
                    "evolve_failed",
                    {
                        "error": "model ink/m1 did not answer for 180 minutes",
                        "reason": "service_down",
                        "stopped": False,
                        "quota_exhausted": True,
                    },
                )
                evs = led.events("evo:v45seam")
            folded = fold(evs)
            self.assertEqual(folded["rounds"][0]["wall_seconds"], 1825.5)
            self.assertTrue(folded["quota_exhausted"])
            from ecogym.evolution.fold import summary as fold_summary

            summ = fold_summary(folded)
            self.assertEqual(summ.get("stop_reason"), "service_down")
            self.assertEqual(summ.get("model"), "ink/m1")
            self.assertEqual(summ.get("evolver_model"), "ink/m1")

            svc = Service(ledger_p)
            self.assertTrue(svc._view_is_quota_exhausted(folded))
            probe_calls: list[dict[str, object]] = []

            def _fake_answers(ref: str, **kw: object) -> tuple[str, str]:
                probe_calls.append({"ref": ref, **kw})
                return ("down", "quota_exhausted (429)")

            with patch("ecogym.episodes.providers.answers", side_effect=_fake_answers):
                res = svc.resume_stopped(dry=True)
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0].get("waiting_for"), ["ink/m1"])
            self.assertTrue(probe_calls and probe_calls[0].get("quota_probe") is True, probe_calls)

        # 2) WS-1 <-> agent.py Session quota_exhausted propagation
        sess = Session(
            status="infra_failed",
            exit_code=1,
            killed=False,
            seconds=12.0,
            tokens=0,
            metered_tokens=0,
            llm_calls=1,
            answered_calls=0,
            failed_calls=1,
            refused_calls=0,
            final_text="",
            trajectory={},
            activity={},
            upstream_error="429 quota_exceeded",
            quota_exhausted=True,
            quota_exhausted_error="Not enough Ink-Point balance",
        )
        sd = sess.to_dict()
        self.assertTrue(sd["quota_exhausted"])
        self.assertIn("Ink-Point", sd["quota_exhausted_error"])

        # 3) WS-1 <-> WS-2 seam: per-module fault isolation in loop.py, judge.py, module_runner.py, harness.stage
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            h_dir = root / "cand"
            tpl_dir = h_dir / "template"
            tpl_dir.mkdir(parents=True)
            (h_dir / "harness.toml").write_text(
                'name = "cand"\nsummary = "test"\n[agent]\nmodel = "deepseek/deepseek-chat"\n',
                encoding="utf-8",
            )
            (tpl_dir / "predictor.py").write_text(
                "from harness_modules.good_mod import helper\n\ndef predict(x):\n    return helper(x)\n",
                encoding="utf-8",
            )
            good_mod = h_dir / "modules" / "good_mod"
            good_mod.mkdir(parents=True)
            (good_mod / "module.toml").write_text(
                f'schema = "{MODULE_SCHEMA}"\nid = "good_mod"\nversion = 1\n'
                'kind = "transform"\nscope = "predictor"\n'
                'summary = "good helper"\nentrypoint = "impl:helper"\ntimeout_ms = 2000\n'
                'requires = ["numpy"]\n\n[contract]\ninputs = "float"\noutputs = "float"\n'
                'deterministic = true\ncausal = true\ndomain_agnostic = true\n'
                '\n[attribution]\nroot_cause_class = "nonstationarity_drift"\n'
                'mechanism = "adaptive_tail_shrink"\ngeneralization_scope = "all numeric tasks"\n'
                'why_not_patch = "Reusable streaming primitive."\nevidence_refs = ["triage.md"]\n',
                encoding="utf-8",
            )
            body_lines = "\n".join(f"    v += {i} * 0.001" for i in range(1, 20))
            (good_mod / "impl.py").write_text(
                f"def helper(x):\n    v = float(x)\n{body_lines}\n    return v\n",
                encoding="utf-8",
            )
            # Broken sibling dir without module.toml
            (h_dir / "modules" / "broken_empty_dir").mkdir(parents=True)

            # loop.py _active_predictor_modules_added_stats still counts good_mod despite broken sibling
            inc_stub = SimpleNamespace(root=root / "empty_inc")
            (root / "empty_inc" / "template").mkdir(parents=True)
            cand_stub = SimpleNamespace(root=h_dir)
            mod_cnt, mod_lines = Evolution._active_predictor_modules_added_stats(inc_stub, cand_stub)
            self.assertEqual(mod_cnt, 1)
            self.assertGreater(mod_lines, 15)

            # judge.py _fresh_copy materializes good_mod despite broken sibling
            judge_dst = root / "judge_dst"
            _fresh_copy(tpl_dir, judge_dst)
            self.assertTrue((judge_dst / "harness_modules" / "good_mod" / "impl.py").is_file())

            # module_runner.py _stage_program_for_probe + run_audit_rule_modules isolate broken sibling
            probe_dst = root / "probe_dst"
            _stage_program_for_probe(tpl_dir, probe_dst)
            self.assertTrue((probe_dst / "harness_modules" / "good_mod" / "impl.py").is_file())
            _, audit_errs = run_audit_rule_modules(
                h_dir / "modules", None, summary={}, selection={}, files=()
            )
            self.assertTrue(any("broken_empty_dir" in e for e in audit_errs), audit_errs)

            # Harness.install and Harness.describe isolate broken sibling
            (h_dir / "instructions.md").write_text("# Instructions\n", encoding="utf-8")
            h_obj = Harness.load(h_dir)
            ep_dst = root / "ep_dst"
            ep_dst.mkdir()
            h_obj.install(ep_dst)
            self.assertTrue((ep_dst / "work" / "submission" / "harness_modules" / "good_mod" / "impl.py").is_file())
            self.assertEqual(h_obj.describe().get("modules_count"), 1)

        # 4) WS-1 <-> WS-3 seam: Colab Cell 4 _probe_run_models_ready sends quota_probe=True, refresh=True
        #    and _needs_service_down_resume handles deadline_relay_checkpoint and rolling_over
        for rel_nb in (self.rel.MODE_A_TEMPLATE, self.rel.MODE_B_TEMPLATE):
            nb = json.loads((REPO_ROOT / rel_nb).read_text(encoding="utf-8"))
            c4 = "".join(nb["cells"][4]["source"])
            tree = ast.parse(c4)
            wanted = {"_is_quota_or_outage_error", "_needs_service_down_resume", "_probe_run_models_ready"}
            ns: dict[str, object] = {
                "os": __import__("os"),
                "urllib": __import__("urllib.error"),
                "DOMAIN_EVOLVE_CFGS": {},
                "_BASE_EVOLVE_CFG": {"model": "ink/m1", "evolver_model": "ink/m1"},
                "_format_http_error": lambda e: str(e),
            }
            seen_api: list[tuple[str, str, dict[str, object]]] = []

            def _mock_api(
                method: str,
                path: str,
                body: dict[str, object],
                timeout: float = 30.0,
                _out: list[tuple[str, str, dict[str, object]]] = seen_api,
            ) -> dict[str, object]:
                _out.append((method, path, dict(body)))
                return {"model": body["model"], "ok": True, "status": "ok", "note": "ok", "quota_exhausted": False}

            ns["_api"] = _mock_api
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name in wanted:
                    seg = ast.get_source_segment(c4, node)
                    assert seg is not None
                    exec(compile(seg, f"{rel_nb}:{node.name}", "exec"), ns)

            ok_p, _ = ns["_probe_run_models_ready"]("s1", {"quota_exhausted": True, "model": "ink/m1"})
            self.assertTrue(ok_p)
            self.assertEqual(len(seen_api), 1)
            self.assertEqual(seen_api[0][1], "/api/models/check")
            self.assertTrue(seen_api[0][2].get("refresh"))
            self.assertTrue(seen_api[0][2].get("quota_probe"))

            # Reject when chk reports quota_exhausted=True even if ok=True
            ns["_api"] = lambda m, p, b, timeout=30.0: {"ok": True, "note": "ok", "quota_exhausted": True}
            ok_q, _ = ns["_probe_run_models_ready"]("s1", {"quota_exhausted": True, "model": "ink/m1"})
            self.assertFalse(ok_q)

            # _needs_service_down_resume handles deadline_relay_checkpoint, ServiceDown, and rolling_over
            self.assertTrue(
                ns["_needs_service_down_resume"]({"status": "stopped", "stop_reason": "deadline_relay_checkpoint"})
            )
            self.assertTrue(
                ns["_needs_service_down_resume"]({"status": "failed", "error": "ServiceDown: 502 Bad Gateway"})
            )
            self.assertTrue(
                ns["_is_quota_or_outage_error"]({"status": "failed", "error": "ServiceDown: 502 Bad Gateway"})
            )
            self.assertFalse(
                ns["_needs_service_down_resume"](
                    {"status": "failed", "stop_reason": "service_down", "rolling_over": True}
                )
            )

        # 5) Mode B Cell 3 mirrors ECOGYM_COLAB_GPU_SAFE_CAP_HOURS / ECOGYM_COLAB_L4_SAFE_CAP_HOURS clamp
        nb_b_obj = json.loads((REPO_ROOT / self.rel.MODE_B_TEMPLATE).read_text(encoding="utf-8"))
        nb_b_c3 = "".join(nb_b_obj["cells"][3]["source"])
        self.assertIn("ECOGYM_COLAB_GPU_SAFE_CAP_HOURS", nb_b_c3)
        self.assertIn("ECOGYM_COLAB_L4_SAFE_CAP_HOURS", nb_b_c3)
        self.assertIn("_vm_hard_cap_hours_str = str(_gpu_safe_cap_c3)", nb_b_c3)

    def test_live_repo_colab_templates_and_dist_release_pass_check(self) -> None:
        # Always validates live colab/ templates (AST, NEON overlay, V45 contracts, SHA parity vs deterministic src/)
        # & core purity; when dist/ artifacts exist (after --release v45), validates tarball & all 6 V45 notebooks too.
        has_dist = (REPO_ROOT / self.rel.SRC_TARBALL_REL).is_file()
        errors = self.rel.check_release(REPO_ROOT, release_tag=self.rel.DEFAULT_RELEASE, require_dist=has_dist)
        self.assertEqual(errors, [], f"Live repo release sync errors: {errors}")


if __name__ == "__main__":
    unittest.main()
