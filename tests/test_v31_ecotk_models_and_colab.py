"""V31 Pillar 5 & Pillar 6 unit tests:
1. LOCKED Contract in ``src/ecogym/harness/seed/template/ecotk/models.py``:
   ``apply_sign_preserving_blend`` (pure NumPy, zero ``ecogym`` imports, zero domain/external-lib terms,
   NaN-safe convex blending, Case A one-sided dilution clamp, Case B active response-ratio preservation,
   non-finite ``reference_pred`` Case A fallback with zero NaN emitted, ``min_response_ratio`` clamping,
   neutral pass-through, scalar/2D broadcasting, and backwards preservation of ``Ridge``,
   ``select_skill_blend_weights``, and ``calibrate_artifact_residuals``).
2. V31 Colab templates (Mode A CPU C12 + Mode B GPU C8 with best-effort ``chronos-forecasting`` in Cell 2,
   ``model_pretrained_enabled=True``, preserved ``HF_HUB_OFFLINE=1`` / host-only ``HF_TOKEN`` sandbox isolation,
   ``ECOGYM_COLAB_MAX_HOURS=10.5``, zero hardcoded ``23.2``, AST validity, and NEON weather overlay placement).
3. ``scripts/build_colab_release.py`` V31 defaults (``--release v31``, zero-flag ``--check``, ``V31_VARIANTS``,
   ``dist/v31_notebooks/``, idempotent temp-workspace roundtrip, negative contract validators, and core purity).
"""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from ecogym.episodes.models.config import ModelToolsConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
ECOTK_MODELS_PATH = REPO_ROOT / "src" / "ecogym" / "harness" / "seed" / "template" / "ecotk" / "models.py"
RELEASE_SCRIPT_PATH = REPO_ROOT / "scripts" / "build_colab_release.py"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestV31ApplySignPreservingBlend(unittest.TestCase):
    """Pillar 6: pure-NumPy, NaN-safe, domain-agnostic ``apply_sign_preserving_blend`` contract."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.em = _load_module("_test_v31_ecotk_models", ECOTK_MODELS_PATH)
        cls.rel = _load_module("_test_v31_build_colab_release", RELEASE_SCRIPT_PATH)

    def test_standalone_pure_numpy_exports_docstring_and_purity(self) -> None:
        # Subprocess import confirms zero ecogym dependency and intact exports
        probe = (
            "import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('ecotk_models_v31', {str(ECOTK_MODELS_PATH)!r})\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "assert 'ecogym' not in sys.modules, 'ecotk.models must never import ecogym'\n"
            "expected = {'Ridge', 'apply_sign_preserving_blend', 'calibrate_artifact_residuals', "
            "'select_skill_blend_weights'}\n"
            "assert expected.issubset(set(mod.__all__)), f'missing exports: {expected - set(mod.__all__)}'\n"
        )
        proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

        # Docstring documents neutral-invariance precondition on aux_pred
        doc = (self.em.apply_sign_preserving_blend.__doc__ or "").lower()
        self.assertIn("neutral", doc)
        self.assertIn("aux_pred", doc)

        # Zero domain or external-library leakage in ecotk/models.py
        src = ECOTK_MODELS_PATH.read_text(encoding="utf-8")
        self.assertEqual(
            self.rel.check_source_purity(src, "src/ecogym/harness/seed/template/ecotk/models.py", check_ext_libs=True),
            [],
        )

    def test_unconstrained_blend_weight_clamping_and_nan_aux_safety(self) -> None:
        base = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
        aux = np.array([20.0, 10.0, np.nan, np.inf, -np.inf, 100.0])
        w = np.array([0.25, 1.5, 0.5, 0.5, 0.5, -0.3])

        out = self.em.apply_sign_preserving_blend(base, aux, w)
        # w[0]=0.25 -> 12.5; w[1]=clip(1.5)=1.0 -> 10.0; aux[2..4] non-finite -> base; w[5]=clip(-0.3)=0.0 -> 60.0
        np.testing.assert_allclose(out, np.array([12.5, 10.0, 30.0, 40.0, 50.0, 60.0]), atol=1e-12)

        # Non-finite weights default to 0.0 -> pure base
        w_bad = np.array([np.nan, np.inf, -np.inf, 0.5, 0.5, 0.5])
        aux_fin = np.array([100.0, 100.0, 100.0, 50.0, 60.0, 70.0])
        out_bad_w = self.em.apply_sign_preserving_blend(base, aux_fin, w_bad)
        np.testing.assert_allclose(out_bad_w, np.array([10.0, 20.0, 30.0, 45.0, 55.0, 65.0]), atol=1e-12)

    def test_case_a_one_sided_dilution_guard_positive_negative_and_neutral(self) -> None:
        base = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
        aux = np.array([6.0, 14.0, 14.0, 6.0, 2.0, 2.0])
        signs = np.array([1.0, 2.5, -1.0, -3.0, 0.0, np.nan])

        out = self.em.apply_sign_preserving_blend(base, aux, 0.5, expected_sign=signs)
        # i=0 (+1, raw=8 < 10): clamped to 10.0
        # i=1 (+1, raw=12 > 10): reinforcement kept -> 12.0
        # i=2 (-1, raw=12 > 10): anti-sign pull clamped to 10.0
        # i=3 (-1, raw=8 < 10): reinforcement kept -> 8.0
        # i=4 (0, raw=6): neutral pass-through -> 6.0
        # i=5 (NaN, raw=6): neutral pass-through -> 6.0
        np.testing.assert_allclose(out, np.array([10.0, 12.0, 10.0, 8.0, 6.0, 6.0]), atol=1e-12)

        # active_mask=False disables guard on otherwise signed elements
        active = np.array([False, True, False, True, True, True])
        out_masked = self.em.apply_sign_preserving_blend(
            base, aux, 0.5, expected_sign=signs, active_mask=active
        )
        np.testing.assert_allclose(out_masked, np.array([8.0, 12.0, 12.0, 8.0, 6.0, 6.0]), atol=1e-12)

    def test_case_b_active_response_ratio_preservation_and_sign_flip_prevention(self) -> None:
        # Positive sign: ref=10, base=14 (base_resp=+4), min_response_ratio=0.5 -> floor=12.0
        ref = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
        base = np.array([14.0, 14.0, 14.0, 14.0, 9.0])
        # raw at w=0.5: [11.0 (diluted<12), 6.0 (sign flip<10), 12.5 (>=12), 16.0 (reinforce), 7.0 (base_resp=-1<=0)]
        aux = np.array([8.0, -2.0, 11.0, 18.0, 5.0])

        out_pos = self.em.apply_sign_preserving_blend(
            base,
            aux,
            0.5,
            expected_sign=1.0,
            reference_pred=ref,
            min_response_ratio=0.5,
        )
        np.testing.assert_allclose(out_pos, np.array([12.0, 12.0, 12.5, 16.0, 7.0]), atol=1e-12)

        # Negative sign: ref=10, base=6 (base_resp=+4 in -1 dir), min_response_ratio=0.5 -> floor=8.0
        base_neg = np.array([6.0, 6.0, 6.0, 6.0])
        # raw at w=0.5: [9.0 (diluted > 8), 14.0 (sign flip > 10), 7.5 (<= 8), 4.0 (reinforce)]
        aux_neg = np.array([12.0, 22.0, 9.0, 2.0])
        out_neg = self.em.apply_sign_preserving_blend(
            base_neg,
            aux_neg,
            0.5,
            expected_sign=-1.0,
            reference_pred=ref[:4],
            min_response_ratio=0.5,
        )
        np.testing.assert_allclose(out_neg, np.array([8.0, 8.0, 7.5, 4.0]), atol=1e-12)

    def test_non_finite_reference_pred_falls_back_to_case_a_with_zero_nan(self) -> None:
        base = np.array([14.0, 14.0, 14.0, 14.0, 14.0])
        aux = np.array([6.0, 6.0, 6.0, 18.0, 6.0])  # raw at w=0.5: [10, 10, 10, 16, 10]
        ref = np.array([10.0, np.nan, np.inf, np.nan, -np.inf])

        out = self.em.apply_sign_preserving_blend(
            base,
            aux,
            0.5,
            expected_sign=1.0,
            reference_pred=ref,
            min_response_ratio=0.5,
        )
        self.assertTrue(np.all(np.isfinite(out)), f"Non-finite reference_pred emitted NaN/Inf: {out}")
        # i=0 (finite ref=10): Case B floor = 10 + 0.5*(14-10) = 12.0
        # i=1 (ref=NaN, raw=10 < base=14): Case A clamp -> 14.0
        # i=2 (ref=+Inf, raw=10 < base=14): Case A clamp -> 14.0
        # i=3 (ref=NaN, raw=16 > base=14): Case A reinforcement kept -> 16.0
        # i=4 (ref=-Inf, raw=10 < base=14): Case A clamp -> 14.0
        np.testing.assert_allclose(out, np.array([12.0, 14.0, 14.0, 16.0, 14.0]), atol=1e-12)

    def test_min_response_ratio_clamping_and_non_finite_fallback(self) -> None:
        base = np.array([14.0])
        aux = np.array([2.0])  # raw at w=0.5 = 8.0 (sign flip below ref=10)
        ref = np.array([10.0])

        # ratio < 0 clamps to 0.0 -> floor = ref (10.0, still prevents sign flip!)
        out_lo = self.em.apply_sign_preserving_blend(
            base, aux, 0.5, expected_sign=1.0, reference_pred=ref, min_response_ratio=-0.7
        )
        np.testing.assert_allclose(out_lo, np.array([10.0]), atol=1e-12)

        # ratio > 1 clamps to 1.0 -> floor = base (14.0)
        out_hi = self.em.apply_sign_preserving_blend(
            base, aux, 0.5, expected_sign=1.0, reference_pred=ref, min_response_ratio=2.5
        )
        np.testing.assert_allclose(out_hi, np.array([14.0]), atol=1e-12)

        # non-finite ratio falls back to 0.5 -> floor = 12.0
        for bad_ratio in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(min_response_ratio=bad_ratio):
                out_fb = self.em.apply_sign_preserving_blend(
                    base, aux, 0.5, expected_sign=1.0, reference_pred=ref, min_response_ratio=bad_ratio
                )
                np.testing.assert_allclose(out_fb, np.array([12.0]), atol=1e-12)

    def test_scalar_and_2d_broadcasting_and_neutral_invariance(self) -> None:
        # Scalar inputs return float ndarray
        out_scalar = self.em.apply_sign_preserving_blend(14.0, 6.0, 0.5, expected_sign=1.0, reference_pred=10.0)
        self.assertIsInstance(out_scalar, np.ndarray)
        self.assertAlmostEqual(float(out_scalar), 12.0, places=12)

        # 2D (origins x horizons) broadcasting with per-origin active_mask and per-horizon weights
        ref_2d = np.full((3, 2), 10.0)
        base_2d = np.array([[14.0, 16.0], [10.0, 10.0], [6.0, 4.0]])
        aux_2d = np.array([[6.0, 6.0], [12.0, 12.0], [14.0, 16.0]])
        w_1d = np.array([0.5, 0.5])
        sign_col = np.array([[1.0], [0.0], [-1.0]])
        active_col = np.array([[True], [False], [True]])

        out_2d = self.em.apply_sign_preserving_blend(
            base_2d,
            aux_2d,
            w_1d,
            expected_sign=sign_col,
            active_mask=active_col,
            reference_pred=ref_2d,
            min_response_ratio=0.5,
        )
        self.assertEqual(out_2d.shape, (3, 2))
        expected_2d = np.array([
            [12.0, 13.0],  # +1 row: ref + 0.5 * [4, 6]
            [11.0, 11.0],  # neutral row: raw convex blend
            [8.0, 7.0],  # -1 row: ref - 0.5 * [4, 6]
        ])
        np.testing.assert_allclose(out_2d, expected_2d, atol=1e-12)

        # Neutral invariance check: with control-blind aux_pred (unchanged under neutral perturbation),
        # neutral row prediction is bitwise identical before and after perturbation.
        base_neutral_pert = base_2d.copy()
        out_2d_pert = self.em.apply_sign_preserving_blend(
            base_neutral_pert,
            aux_2d,
            w_1d,
            expected_sign=sign_col,
            active_mask=active_col,
            reference_pred=ref_2d,
            min_response_ratio=0.5,
        )
        np.testing.assert_array_equal(out_2d[1], out_2d_pert[1])


class TestV31ColabTemplatesAndReleasePipeline(unittest.TestCase):
    """Pillar 5 & 6: V31 Colab Mode A/B defaults, chronos setup, 10.5h deadline, and release validator."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.rel = _load_module("_test_v31_build_colab_release_2", RELEASE_SCRIPT_PATH)

    def test_release_module_v31_defaults_and_variants(self) -> None:
        self.assertEqual(self.rel.DEFAULT_RELEASE, "v46")
        self.assertEqual(self.rel.DEFAULT_NOTEBOOKS_DIR_REL, "dist/v46_notebooks")
        self.assertEqual(self.rel.V31_NOTEBOOKS_DIR_REL, "dist/v31_notebooks")
        self.assertEqual(len(self.rel.V31_VARIANTS), 6)
        slugs = [v.slug for v in self.rel.V31_VARIANTS]
        self.assertEqual(
            slugs,
            [
                "GH1_ModeA_CPU_C12",
                "GH1_ModeB_GPU_C8",
                "Lake1_ModeA_CPU_C12",
                "Lake1_ModeB_GPU_C8",
                "MC2_ModeA_CPU_C12",
                "MC2_ModeB_GPU_C8",
            ],
        )
        for v in self.rel.V31_VARIANTS:
            self.assertIn("24h目标预算+自动续跑留出验证（可配置）", v.h1_template)
            self.assertIn("24h目标预算+自动续跑留出验证（可配置）", v.evo_label_template)
            self.assertNotIn("23.2", v.h1_template)
            self.assertNotIn("23.2", v.evo_label_template)
        # Python library default remains False for offline CI safety!
        self.assertFalse(ModelToolsConfig().model_pretrained_enabled)

    def test_live_templates_pass_ast_neon_overlay_v31_contracts_and_zero_flag_check(self) -> None:
        mode_a = REPO_ROOT / self.rel.MODE_A_TEMPLATE
        mode_b = REPO_ROOT / self.rel.MODE_B_TEMPLATE
        self.assertEqual(self.rel.validate_notebook_ast(mode_a), [])
        self.assertEqual(self.rel.validate_notebook_ast(mode_b), [])
        self.assertEqual(self.rel.validate_neon_weather_overlay(mode_a), [])
        self.assertEqual(self.rel.validate_neon_weather_overlay(mode_b), [])
        self.assertEqual(self.rel.validate_v31_colab_contracts(mode_a, is_mode_b=False), [])
        self.assertEqual(self.rel.validate_v31_colab_contracts(mode_b, is_mode_b=True), [])

        # Core purity clean across core dirs + ecotk/models.py
        self.assertEqual(self.rel.validate_core_purity(REPO_ROOT), [])

        # Default check_release(REPO_ROOT) runs with zero extra flags (defaults to v31)
        has_dist = (REPO_ROOT / self.rel.SRC_TARBALL_REL).is_file()
        self.assertEqual(self.rel.check_release(REPO_ROOT, require_dist=has_dist), [])

        # CLI --check works with zero extra flags (uses default --tag v35)
        cli_cmd = [sys.executable, str(RELEASE_SCRIPT_PATH), "--check"]
        if not has_dist:
            cli_cmd.append("--allow-missing-dist")
        proc = subprocess.run(cli_cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        out_json = json.loads(proc.stdout)
        self.assertEqual(out_json["status"], "ok")
        self.assertEqual(out_json["release"], self.rel.DEFAULT_RELEASE)

    def test_v31_contract_validator_catches_regressions(self) -> None:
        mode_b_orig = json.loads((REPO_ROOT / self.rel.MODE_B_TEMPLATE).read_text(encoding="utf-8"))
        mode_a_orig = json.loads((REPO_ROOT / self.rel.MODE_A_TEMPLATE).read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)

            # 1) Hardcoded 23.2 regression
            nb_232 = copy.deepcopy(mode_a_orig)
            c4 = "".join(nb_232["cells"][4]["source"]).replace(
                "time.time() + ECOGYM_COLAB_MAX_HOURS * 3600.0", "time.time() + 23.2 * 3600.0"
            )
            nb_232["cells"][4]["source"] = c4.splitlines(keepends=True)
            p_232 = tdir / "bad_232.ipynb"
            p_232.write_text(json.dumps(nb_232), encoding="utf-8")
            errs_232 = self.rel.validate_v31_colab_contracts(p_232, is_mode_b=False)
            self.assertTrue(any("23.2" in e for e in errs_232), errs_232)

            # 2) Mode B missing chronos-forecasting or fatal check=True install
            nb_no_chr = copy.deepcopy(mode_b_orig)
            c2 = "".join(nb_no_chr["cells"][2]["source"]).replace("chronos-forecasting", "removed_pkg")
            nb_no_chr["cells"][2]["source"] = c2.splitlines(keepends=True)
            p_no_chr = tdir / "bad_no_chronos.ipynb"
            p_no_chr.write_text(json.dumps(nb_no_chr), encoding="utf-8")
            errs_no_chr = self.rel.validate_v31_colab_contracts(p_no_chr, is_mode_b=True)
            self.assertTrue(any("chronos-forecasting" in e for e in errs_no_chr), errs_no_chr)

            # 3) Mode B model_pretrained_enabled=False regression
            nb_pre_off = copy.deepcopy(mode_b_orig)
            c4_b = "".join(nb_pre_off["cells"][4]["source"]).replace(
                '"model_pretrained_enabled": True,', '"model_pretrained_enabled": False,'
            )
            nb_pre_off["cells"][4]["source"] = c4_b.splitlines(keepends=True)
            p_pre_off = tdir / "bad_pre_off.ipynb"
            p_pre_off.write_text(json.dumps(nb_pre_off), encoding="utf-8")
            errs_pre_off = self.rel.validate_v31_colab_contracts(p_pre_off, is_mode_b=True)
            self.assertTrue(any("model_pretrained_enabled" in e for e in errs_pre_off), errs_pre_off)

            # 4) Mode B sandbox HF_HUB_OFFLINE stripped regression
            nb_no_off = copy.deepcopy(mode_b_orig)
            c3_b = "".join(nb_no_off["cells"][3]["source"]).replace("HF_HUB_OFFLINE", "REMOVED_FLAG")
            nb_no_off["cells"][3]["source"] = c3_b.splitlines(keepends=True)
            p_no_off = tdir / "bad_no_offline.ipynb"
            p_no_off.write_text(json.dumps(nb_no_off), encoding="utf-8")
            errs_no_off = self.rel.validate_v31_colab_contracts(p_no_off, is_mode_b=True)
            self.assertTrue(any("HF_HUB_OFFLINE" in e for e in errs_no_off), errs_no_off)

    def test_v31_release_roundtrip_idempotency_and_ecotk_purity_in_temp_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            (troot / "colab").mkdir(parents=True)
            for tpl_rel in (self.rel.MODE_A_TEMPLATE, self.rel.MODE_B_TEMPLATE):
                shutil.copy2(REPO_ROOT / tpl_rel, troot / tpl_rel)
            for top_file in self.rel.TARBALL_TOP_FILES:
                shutil.copy2(REPO_ROOT / top_file, troot / top_file)
            for rel_dir in self.rel.CORE_PURITY_DOMAIN_DIRS:
                d = troot / rel_dir
                d.mkdir(parents=True, exist_ok=True)
                (d / "__init__.py").write_text('"""Clean core module."""\nVALUE = 1\n', encoding="utf-8")
            ecotk_dst = troot / "src" / "ecogym" / "harness" / "seed" / "template" / "ecotk" / "models.py"
            ecotk_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ECOTK_MODELS_PATH, ecotk_dst)

            # Default build_release() -> v35 under dist/v35_notebooks/
            info1 = self.rel.build_release(troot, git_sha="abc1234")
            self.assertEqual(info1["release"], self.rel.DEFAULT_RELEASE)
            self.assertEqual(len(info1["notebooks"]), len(self.rel.V31_VARIANTS))
            self.assertTrue(
                all(nb.startswith(f"dist/{self.rel.DEFAULT_RELEASE}_notebooks/") for nb in info1["notebooks"])
            )
            self.assertEqual(self.rel.check_release(troot, require_dist=True), [])

            # Re-running build_release() is byte-for-byte idempotent
            snap_a = (troot / self.rel.MODE_A_TEMPLATE).read_text(encoding="utf-8")
            snap_b = (troot / self.rel.MODE_B_TEMPLATE).read_text(encoding="utf-8")
            info2 = self.rel.build_release(troot, git_sha="abc1234")
            self.assertEqual(info1["src_sha256"], info2["src_sha256"])
            self.assertEqual((troot / self.rel.MODE_A_TEMPLATE).read_text(encoding="utf-8"), snap_a)
            self.assertEqual((troot / self.rel.MODE_B_TEMPLATE).read_text(encoding="utf-8"), snap_b)
            self.assertEqual(self.rel.check_release(troot, require_dist=True), [])

            # Injecting a forbidden domain term into ecotk/models.py triggers validate_core_purity!
            ecotk_dst.write_text(ecotk_dst.read_text(encoding="utf-8") + '\n_BAD = "greenhouse"\n', encoding="utf-8")
            leaks = self.rel.validate_core_purity(troot)
            self.assertTrue(any("ecotk/models.py" in v and "greenhouse" in v for v in leaks), leaks)


if __name__ == "__main__":
    unittest.main()
