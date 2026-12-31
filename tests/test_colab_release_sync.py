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

            info1 = self.rel.build_release(troot, release_tag="v43", git_sha="deadbee")
            self.assertEqual(info1["release"], "v43")
            self.assertEqual(len(info1["notebooks"]), len(self.rel.V31_VARIANTS))
            self.assertTrue(all(p.startswith("dist/v43_notebooks/") for p in info1["notebooks"]), info1["notebooks"])
            self.assertEqual(self.rel.check_release(troot, require_dist=True), [])

            # Re-running build_release with default release_tag ("v43") is 100% idempotent
            snap_a = (troot / self.rel.MODE_A_TEMPLATE).read_text(encoding="utf-8")
            snap_b = (troot / self.rel.MODE_B_TEMPLATE).read_text(encoding="utf-8")
            info2 = self.rel.build_release(troot, git_sha="deadbee")
            self.assertEqual(info2["release"], "v43")
            self.assertEqual(info1["src_sha256"], info2["src_sha256"])
            self.assertEqual((troot / self.rel.MODE_A_TEMPLATE).read_text(encoding="utf-8"), snap_a)
            self.assertEqual((troot / self.rel.MODE_B_TEMPLATE).read_text(encoding="utf-8"), snap_b)
            self.assertEqual(self.rel.check_release(troot, release_tag="v43", require_dist=True), [])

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

    def test_live_repo_colab_templates_and_dist_release_pass_check(self) -> None:
        # Always validates live colab/ templates (AST, NEON overlay, V43 contracts, SHA parity vs deterministic src/)
        # & core purity; when dist/ artifacts exist (after --release v43), validates tarball & all 6 V43 notebooks too.
        has_dist = (REPO_ROOT / self.rel.SRC_TARBALL_REL).is_file()
        errors = self.rel.check_release(REPO_ROOT, release_tag=self.rel.DEFAULT_RELEASE, require_dist=has_dist)
        self.assertEqual(errors, [], f"Live repo release sync errors: {errors}")


if __name__ == "__main__":
    unittest.main()
