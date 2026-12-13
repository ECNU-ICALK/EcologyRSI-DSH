"""Comprehensive verification suite for benchmarks/external_baselines (v2 / v2.1-Final).

Runs cleanly in BOTH:
- minimal repo ``.venv`` (numpy-only, ``make test`` / ``unittest discover``): runs all
  non-pandas hygiene, lazy-import, env_setup, data_fetch, package_data, runner guardrail,
  and notebook schema/AST tests while cleanly skipping pandas/sklearn-dependent tests.
- full runtime ``~/.ecogym/runtime/python`` (numpy + pandas + scipy + sklearn): runs the
  entire suite including core anti-leakage, mathematical operators, checkpoints, multi-seed,
  greenhouse/microcosm predictors, aggregate.py, and plot_benchmarks.py tests.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import io
import json
import math
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "benchmarks" / "external_baselines"
NOTEBOOKS_DIR = BENCH_DIR / "notebooks"

for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

HAS_PANDAS = importlib.util.find_spec("pandas") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None

if HAS_PANDAS:
    import pandas as pd


def _run_py(args: list[str], *, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )


class PackageHygieneAndNotebookTests(unittest.TestCase):
    """Lightweight static, hygiene, packaging, and notebook tests (no pandas required)."""

    def test_lazy_package_import_without_pandas(self) -> None:
        """Importing the top-level package must stay lazy so minimal .venv imports work."""
        code = (
            "import sys\n"
            f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
            f"sys.path.insert(0, {str(REPO_ROOT / 'src')!r})\n"
            "import benchmarks.external_baselines as eb\n"
            "assert 'benchmarks.external_baselines.core' not in sys.modules\n"
            "assert 'ALLOWED_STAGE' in dir(eb)\n"
            "import benchmarks.external_baselines.env_setup\n"
            "import benchmarks.external_baselines.data_fetch\n"
            "import benchmarks.external_baselines.package_data\n"
            "import benchmarks.external_baselines.runner\n"
            "import benchmarks.external_baselines.colab_dispatch\n"
            "assert 'pandas' not in sys.modules\n"
        )
        proc = _run_py(["-c", code])
        self.assertEqual(proc.returncode, 0, f"Lazy import failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")

    def test_all_python_modules_ast_parse(self) -> None:
        py_files = sorted(BENCH_DIR.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 10)
        for path in py_files:
            src = path.read_text(encoding="utf-8")
            ast.parse(src, filename=str(path))

    def test_no_hardcoded_holdout_exog_or_dead_requirements(self) -> None:
        for path in sorted(BENCH_DIR.glob("*.py")):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("EXCLUDED_EXOG", text, f"Stale EXCLUDED_EXOG found in {path.name}")
            self.assertNotIn(
                "humidity_deficit_setpoint",
                text,
                f"Hardcoded holdout column humidity_deficit_setpoint found in {path.name}",
            )

        cpu_req = (BENCH_DIR / "requirements-colab-cpu.txt").read_text(encoding="utf-8")
        gpu_req = (BENCH_DIR / "requirements-colab-gpu.txt").read_text(encoding="utf-8")
        active_cpu_lines = [ln.split("#", 1)[0].strip() for ln in cpu_req.splitlines() if ln.split("#", 1)[0].strip()]
        active_gpu_lines = [ln.split("#", 1)[0].strip() for ln in gpu_req.splitlines() if ln.split("#", 1)[0].strip()]
        all_req_lines = active_cpu_lines + active_gpu_lines

        self.assertTrue(
            any("scikit-learn>=1.6,<1.10" in ln for ln in active_cpu_lines),
            "scikit-learn ABI pin missing from requirements-colab-cpu.txt",
        )
        for forbidden in ("torch", "torchdiffeq", "statsmodels"):
            for ln in all_req_lines:
                pkg = ln.split("[", 1)[0].split(">=", 1)[0].split("==", 1)[0].split("<", 1)[0].strip().lower()
                self.assertNotEqual(
                    pkg,
                    forbidden,
                    f"Forbidden/dead package {forbidden!r} listed in requirements: {ln}",
                )

    def test_notebooks_valid_nbformat_v4_and_python_ast(self) -> None:
        expected_nbs = (
            "ecogym_baselines_colab.ipynb",
            "greenhouse_colab.ipynb",
            "microcosm_colab.ipynb",
        )
        for name in expected_nbs:
            nb_path = NOTEBOOKS_DIR / name
            self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4, f"{name} must be nbformat v4")
            cells = nb.get("cells")
            self.assertIsInstance(cells, list)
            self.assertGreaterEqual(len(cells), 4, f"{name} has too few cells")

            code_sources: list[str] = []
            for idx, cell in enumerate(cells):
                self.assertIn(cell.get("cell_type"), ("markdown", "code", "raw"))
                src = "".join(cell.get("source", []))
                if cell.get("cell_type") == "code":
                    ast.parse(src, filename=f"{name}#cell{idx}")
                    code_sources.append(src)

            combined = "\n".join(code_sources)
            self.assertIn("MPLBACKEND", combined, f"{name} must enforce MPLBACKEND=Agg")
            self.assertIn("env_setup.py", combined, f"{name} must invoke env_setup.py")
            self.assertIn("benchmarks.external_baselines.runner", combined, f"{name} must invoke runner")
            self.assertNotIn("statsmodels", combined, f"{name} must not install dead statsmodels")
            self.assertNotIn("torchdiffeq", combined, f"{name} must not install dead torchdiffeq")

            # Final export cell must import tarfile & Path itself so Cell 1 -> Cell 4 runs standalone
            last_code_tree = ast.parse(code_sources[-1], filename=f"{name}#last_code")
            last_imports: set[str] = set()
            for node in ast.walk(last_code_tree):
                if isinstance(node, ast.Import):
                    last_imports.update(a.asname or a.name.split(".")[0] for a in node.names)
                elif isinstance(node, ast.ImportFrom):
                    last_imports.update(a.asname or a.name for a in node.names)
            self.assertIn("tarfile", last_imports, f"{name} final cell must import tarfile")
            self.assertIn("Path", last_imports, f"{name} final cell must import Path")

        # Gate 3 1-click flagship defaults & Drive tarball auto-unpack checks
        flagship = json.loads((NOTEBOOKS_DIR / "ecogym_baselines_colab.ipynb").read_text(encoding="utf-8"))
        flagship_code = "\n".join(
            "".join(c.get("source", [])) for c in flagship["cells"] if c.get("cell_type") == "code"
        )
        self.assertIn('MODE = "full"', flagship_code)
        self.assertIn('DOMAIN = "all"', flagship_code)
        self.assertIn('SEEDS = "0,1,2"', flagship_code)
        self.assertIn("SMART_SEEDS = True", flagship_code)
        self.assertIn('RESULTS_SUBDIR = "results_v21"', flagship_code)
        self.assertIn("ecogym_code.tar.gz", flagship_code)
        self.assertIn("ecogym_agc_data.tar.gz", flagship_code)
        self.assertIn("--smart-seeds", flagship_code)
        self.assertIn("--all-methods-multiseed", flagship_code)

    def test_package_data_skip_rules(self) -> None:
        from benchmarks.external_baselines import package_data

        self.assertTrue(
            package_data._should_skip_code_path(
                Path("benchmarks/external_baselines/results/a.json"),
                Path("benchmarks/external_baselines/results/a.json"),
                include_results=False,
            )
        )
        self.assertFalse(
            package_data._should_skip_code_path(
                Path("benchmarks/external_baselines/core.py"),
                Path("benchmarks/external_baselines/core.py"),
                include_results=False,
            )
        )
        self.assertTrue(
            package_data._should_skip_code_path(
                Path("benchmarks/external_baselines/smoke_results/a.json"),
                Path("benchmarks/external_baselines/smoke_results/a.json"),
                include_results=False,
            )
        )
        self.assertTrue(
            package_data._should_skip_code_path(
                Path("benchmarks/external_baselines/results/ds/.tasks/m/ep.json"),
                Path("benchmarks/external_baselines/results/ds/.tasks/m/ep.json"),
                include_results=True,
            )
        )
        self.assertTrue(
            package_data._should_skip_code_path(
                Path("src/ecogym/__pycache__/cli.pyc"),
                Path("src/ecogym/__pycache__/cli.pyc"),
                include_results=False,
            )
        )


class EnvSetupDataFetchAndRunnerTests(unittest.TestCase):
    """Tests for env_setup.py, data_fetch.py, and runner.py (no pandas required)."""

    def test_env_setup_requirements_and_constraints(self) -> None:
        from benchmarks.external_baselines import env_setup

        gpu_specs = env_setup._parse_requirements(env_setup.GPU_REQ_FILE)
        self.assertEqual(len(gpu_specs), len(set(gpu_specs)), "Duplicate requirement lines found")
        self.assertTrue(any(s.startswith("pandas") for s in gpu_specs))
        self.assertTrue(any(s.startswith("chronos-forecasting") for s in gpu_specs))

        constraints = env_setup.build_constraints_lines(sys.executable)
        self.assertIn("scikit-learn>=1.6,<1.10", constraints)
        self.assertTrue(any(c.startswith("numpy==") for c in constraints))

        # v2.1-Final: +cuNNN local tag constraint pin + extra-index-url + --include-optional + xreg
        self.assertEqual(env_setup.format_constraint_pin("torch", "2.6.0+cu124"), "torch==2.6.0")
        self.assertEqual(
            env_setup.detect_pytorch_extra_index_urls({"torch": "2.6.0+cu124", "torchvision": "0.21.0+cu124"}),
            ["https://download.pytorch.org/whl/cu124"],
        )
        self.assertIn("timesfm[torch,xreg]", env_setup.GPU_OPTIONAL_PACKAGES)
        ns_opt = env_setup.build_arg_parser().parse_args(["--profile", "gpu", "--include-optional", "--check-only"])
        self.assertTrue(ns_opt.include_optional)
        ns_no = env_setup.build_arg_parser().parse_args(["--profile", "gpu", "--no-optional", "--check-only"])
        self.assertFalse(ns_no.include_optional)

    def test_env_setup_check_only_json_cli(self) -> None:
        proc = _run_py([str(BENCH_DIR / "env_setup.py"), "--profile", "cpu", "--check-only", "--json"])
        # Return code may be 1 in minimal environments without lightgbm/catboost/matplotlib,
        # but JSON output MUST be valid and well-structured.
        self.assertIn(proc.returncode, (0, 1), f"Unexpected rc={proc.returncode}: {proc.stderr}")
        report = json.loads(proc.stdout)
        self.assertEqual(report["profile"], "cpu")
        self.assertTrue(report["check_only"])
        self.assertEqual(report["mplbackend"], "Agg")
        self.assertIn("imports", report)
        self.assertIn("required", report["imports"])

    def test_data_fetch_tier1_bundled_microcosm(self) -> None:
        from benchmarks.external_baselines import data_fetch

        info = data_fetch.verify_microcosm_data()
        self.assertTrue(info["ok"], f"Tier 1 microcosm failed: {info}")
        self.assertEqual(info["tier"], "tier1_bundled_microcosm")
        for ds in ("microcosm_algae_b1_2026", "microcosm_algae_b2_2026"):
            self.assertTrue(info["datasets"][ds]["ok"])
            self.assertGreater(info["datasets"][ds]["file_count"], 0)

    def test_data_fetch_tier3_synthetic_greenhouse_and_isolation(self) -> None:
        from benchmarks.external_baselines import data_fetch

        with tempfile.TemporaryDirectory(prefix="ecogym_syn_test_") as tmp:
            syn_root = Path(tmp) / "syn_gh"
            res = data_fetch.create_synthetic_greenhouse_fixture(syn_root, n_days=115, seed=123)
            self.assertTrue(res["ok"], f"Tier 3 synthetic build failed: {res}")
            self.assertEqual(res["tier"], "tier3_synthetic_smoke")
            self.assertTrue(res["synthetic_smoke"])
            self.assertTrue(data_fetch.is_synthetic_data_root(syn_root))
            for ds in ("agc_cucumber_2018", "agc_tomato_2019"):
                self.assertTrue(res["datasets"][ds]["ok"])
                self.assertTrue(res["datasets"][ds]["synthetic_smoke"])

            # Verify prepare_greenhouse_data refuses to treat a synthetic dir as Tier 2 real data
            with (
                mock.patch.object(data_fetch, "DEFAULT_DATA_SEARCH_DIRS", ()),
                mock.patch.object(data_fetch, "DEFAULT_ARCHIVE_CANDIDATES", ()),
                mock.patch.dict("os.environ", {"ECOGYM_DATA_ROOT": ""}, clear=False),
            ):
                chk = data_fetch.prepare_greenhouse_data(
                    data_root=syn_root,
                    download_agc=False,
                    allow_synthetic_smoke=False,
                )
                self.assertFalse(chk["ok"])
                self.assertEqual(chk["tier"], "tier2_missing")

    def test_data_fetch_safe_extract_rejects_traversal(self) -> None:
        from benchmarks.external_baselines import data_fetch

        with tempfile.TemporaryDirectory(prefix="ecogym_arc_test_") as tmp:
            tmp_dir = Path(tmp)
            dest = tmp_dir / "dest"
            dest.mkdir()

            bad_tar = tmp_dir / "bad.tar.gz"
            with tarfile.open(bad_tar, "w:gz") as tf:
                ti = tarfile.TarInfo(name="../escape.txt")
                payload = b"evil"
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))
            with self.assertRaises(ValueError):
                data_fetch._safe_extract_tar(bad_tar, dest)

            bad_zip = tmp_dir / "bad.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../escape.txt", "evil")
            with self.assertRaises(ValueError):
                data_fetch._safe_extract_zip(bad_zip, dest)

            # Sibling prefix-collision traversal (/tmp/.../dest vs ../dest_sibling/evil.txt)
            sib_tar = tmp_dir / "sib.tar.gz"
            with tarfile.open(sib_tar, "w:gz") as tf:
                ti = tarfile.TarInfo(name="../dest_sibling/evil.txt")
                ti.size = 4
                tf.addfile(ti, io.BytesIO(b"evil"))
            with self.assertRaises(ValueError):
                data_fetch._safe_extract_tar(sib_tar, dest)

            sib_zip = tmp_dir / "sib.zip"
            with zipfile.ZipFile(sib_zip, "w") as zf:
                zf.writestr("../dest_sibling/evil.txt", "evil")
            with self.assertRaises(ValueError):
                data_fetch._safe_extract_zip(sib_zip, dest)

            # Combined bundle unpacked paths must be in DEFAULT_DATA_SEARCH_DIRS
            search_strs = {str(p) for p in data_fetch.DEFAULT_DATA_SEARCH_DIRS}
            self.assertIn("/content/ecogym_bench/ecogym_data", search_strs)

    def test_runner_guardrails_and_dry_run(self) -> None:
        from benchmarks.external_baselines import runner

        # Guardrail 1: refuse --mode smoke into canonical results/
        args_bad_dir = runner.build_arg_parser().parse_args(
            [
                "--mode",
                "smoke",
                "--domain",
                "microcosm",
                "--results-dir",
                str(runner.DEFAULT_FULL_RESULTS_DIR),
                "--dry-run",
            ]
        )
        with self.assertRaises(ValueError):
            runner.run_benchmark(args_bad_dir)

        # Guardrail 2: refuse --allow-synthetic-smoke outside smoke mode
        args_bad_syn = runner.build_arg_parser().parse_args(
            ["--mode", "standard", "--domain", "greenhouse", "--allow-synthetic-smoke", "--dry-run"]
        )
        with self.assertRaises(ValueError):
            runner.run_benchmark(args_bad_syn)

        # Valid dry-run for microcosm smoke
        with tempfile.TemporaryDirectory(prefix="ecogym_runner_dry_") as tmp:
            args_ok = runner.build_arg_parser().parse_args(
                [
                    "--mode",
                    "smoke",
                    "--domain",
                    "microcosm",
                    "--results-dir",
                    tmp,
                    "--skip-gpu",
                    "--skip-plots",
                    "--dry-run",
                ]
            )
            manifest = runner.run_benchmark(args_ok)
            self.assertTrue(manifest["ok"])
            self.assertEqual(manifest["mode"], "smoke")
            self.assertFalse(manifest["synthetic_smoke"])
            self.assertGreaterEqual(len(manifest["steps"]), 2)
            self.assertTrue(all(st["status"] == "dry_run" for st in manifest["steps"]))

        # v2.1-Final: --seeds accepts both space- and comma-separated tokens
        ns_space = runner.build_arg_parser().parse_args(["--seeds", "0", "1"])
        self.assertEqual(ns_space.seeds, ["0", "1"])
        ns_csv = runner.build_arg_parser().parse_args(["--seeds", "0,1"])
        self.assertEqual(ns_csv.seeds, ["0,1"])

        # v2.1-Final: _detect_gpu_available probes external python_exe via subprocess
        fake_probe_json = (
            '{"cuda": true, "mps": false, "device": "cuda", '
            '"name": "MockT4", "vram_gb": 15.0, "sm": [7, 5]}\n'
        )
        with mock.patch("subprocess.run") as mock_run:
            mock_run.return_value = types.SimpleNamespace(
                returncode=0,
                stdout=fake_probe_json,
                stderr="",
            )
            probe = runner._detect_gpu_available("/nonexistent/other/python")
            mock_run.assert_called_once()
            self.assertTrue(probe["cuda"])
            self.assertEqual(probe["name"], "MockT4")

    def test_runner_smart_seeds_classification_and_dry_run_splitting(self) -> None:
        from benchmarks.external_baselines import runner

        # Deterministic vs stochastic split preserves order and separates key families accurately
        sample = [
            "naive",
            "Chronos2_Univar",
            "Online_Chronos2_BiasCal",
            "Pooled_ET_Direct",
            "PatchTST_RevIN",
            "NSM_UDE_Pulse",
            "EDM_SMap",
            "TabPFNv2_Pooled",
        ]
        det, stoch = runner.split_methods_for_smart_seeds(sample)
        self.assertEqual(det, ["naive", "Chronos2_Univar", "Online_Chronos2_BiasCal", "EDM_SMap"])
        self.assertEqual(stoch, ["Pooled_ET_Direct", "PatchTST_RevIN", "NSM_UDE_Pulse", "TabPFNv2_Pooled"])
        self.assertFalse(runner.is_stochastic_method("TimesFM25_XReg"))
        self.assertTrue(runner.is_stochastic_method("Online_ExtraTrees_Refit"))

        # resolve_suite_mode_methods parity across all 4 suites and modes (62 Gate 3 full methods)
        full_counts = {}
        total_det = 0
        total_stoch = 0
        for suite in ("microcosm_cpu", "microcosm_gpu", "greenhouse_cpu", "greenhouse_gpu"):
            full_m = runner.resolve_suite_mode_methods(suite, mode="full")
            full_counts[suite] = len(full_m)
            d_m, s_m = runner.split_methods_for_smart_seeds(full_m)
            total_det += len(d_m)
            total_stoch += len(s_m)
        self.assertEqual(sum(full_counts.values()), 62)
        self.assertEqual(total_det + total_stoch, 62)
        self.assertGreater(total_det, 20)
        self.assertGreater(total_stoch, 20)

        # --include-automl must NOT leak into smoke mode, and MUST appear in standard/full
        for suite, automl_name in (
            ("greenhouse_cpu", "AutoGluon_TimeSeries"),
            ("microcosm_cpu", "AutoGluon_Tabular_Pooled"),
        ):
            self.assertNotIn(automl_name, runner.resolve_suite_mode_methods(suite, mode="smoke", include_automl=True))
            self.assertIn(automl_name, runner.resolve_suite_mode_methods(suite, mode="standard", include_automl=True))
            self.assertIn(automl_name, runner.resolve_suite_mode_methods(suite, mode="full", include_automl=True))

        # --include-chronos3 adds Chronos3_Small_* in standard mode, NOT in smoke mode
        gh_gpu_smoke = runner.resolve_suite_mode_methods("greenhouse_gpu", mode="smoke", include_chronos3=True)
        gh_gpu_std = runner.resolve_suite_mode_methods("greenhouse_gpu", mode="standard", include_chronos3=True)
        self.assertNotIn("Chronos3_Small_Univar", gh_gpu_smoke)
        self.assertIn("Chronos3_Small_Univar", gh_gpu_std)
        self.assertIn("Chronos3_Small_Covariates", gh_gpu_std)

        # Dry-run splitting: default --smart-seeds splits microcosm_cpu into 1-seed det + 3-seed stoch passes.
        # In minimal .venv (without pandas), suite scripts cannot execute `--help`, so stub _script_supported_flags
        # only when HAS_PANDAS is False; full runtime tests real unmocked `--help` probing.
        full_flags = {
            "--mode",
            "--data-root",
            "--device",
            "--n-jobs",
            "--n-folds",
            "--force-gpu-sciml",
            "--seed",
            "--seeds",
            "--methods",
            "--include-chronos3",
            "--include-automl",
            "--force",
        }
        flag_ctx = (
            mock.patch.object(runner, "_script_supported_flags", return_value=full_flags)
            if not HAS_PANDAS
            else mock.MagicMock()
        )
        with tempfile.TemporaryDirectory(prefix="ecogym_smart_dry_") as tmp, flag_ctx:
            args_smart = runner.build_arg_parser().parse_args(
                [
                    "--mode",
                    "full",
                    "--domain",
                    "microcosm",
                    "--seeds",
                    "0,1,2",
                    "--results-dir",
                    tmp,
                    "--skip-gpu",
                    "--skip-plots",
                    "--dry-run",
                ]
            )
            man_smart = runner.run_benchmark(args_smart)
            self.assertTrue(man_smart["ok"])
            self.assertTrue(man_smart["smart_seeds_active"])
            mc_steps = [s for s in man_smart["steps"] if "microcosm_cpu" in s["label"]]
            self.assertEqual(len(mc_steps), 2)
            det_step = next(s for s in mc_steps if "deterministic 1-seed" in s["label"])
            stoch_step = next(s for s in mc_steps if "stochastic 3-seed" in s["label"])
            self.assertNotIn("--seeds", det_step["cmd"])
            self.assertIn("--seeds", stoch_step["cmd"])
            self.assertIn("naive", det_step["cmd"])
            self.assertNotIn("Pooled_ET_Direct", det_step["cmd"])
            self.assertIn("Pooled_ET_Direct", stoch_step["cmd"])
            self.assertNotIn("naive", stoch_step["cmd"])

            # --all-methods-multiseed disables splitting (single 3-seed pass)
            args_all = runner.build_arg_parser().parse_args(
                [
                    "--mode",
                    "full",
                    "--domain",
                    "microcosm",
                    "--seeds",
                    "0",
                    "1",
                    "2",
                    "--all-methods-multiseed",
                    "--results-dir",
                    tmp,
                    "--skip-gpu",
                    "--skip-plots",
                    "--dry-run",
                ]
            )
            man_all = runner.run_benchmark(args_all)
            self.assertTrue(man_all["ok"])
            self.assertFalse(man_all["smart_seeds_active"])
            mc_all_steps = [s for s in man_all["steps"] if "microcosm_cpu" in s["label"]]
            self.assertEqual(len(mc_all_steps), 1)
            self.assertIn("--seeds", mc_all_steps[0]["cmd"])

            # Single seed does not activate multi-seed splitting
            args_one = runner.build_arg_parser().parse_args(
                [
                    "--mode",
                    "smoke",
                    "--domain",
                    "microcosm",
                    "--seeds",
                    "2",
                    "--results-dir",
                    tmp,
                    "--skip-gpu",
                    "--skip-plots",
                    "--dry-run",
                ]
            )
            man_one = runner.run_benchmark(args_one)
            self.assertTrue(man_one["ok"])
            self.assertFalse(man_one["smart_seeds_active"])


@unittest.skipUnless(HAS_PANDAS, "pandas required for core harness tests")
class CoreHarnessAndAntiLeakageTests(unittest.TestCase):
    """Tests for benchmarks/external_baselines/core.py contracts and anti-leakage guards."""

    def test_stage_regime_and_track_enforcement(self) -> None:
        from benchmarks.external_baselines import core

        self.assertEqual(core.assert_allowed_stage("model_selection"), "model_selection")
        for bad_stage in ("validation", "final_test", "test", "calibration_fit", ""):
            with self.assertRaises(ValueError):
                core.assert_allowed_stage(bad_stage)
        with self.assertRaises(ValueError):
            core.assert_allowed_stage(123)  # type: ignore[arg-type]

        for bad_stage in ("validation", "final_test"):
            with self.assertRaises(ValueError):
                core.evaluate_builtin("microcosm.b1.community@1", "naive", stage=bad_stage)
            with self.assertRaises(ValueError):
                core.evaluate_method("microcosm.b1.community@1", "naive", method="naive", stage=bad_stage)
            with self.assertRaises(ValueError):
                core.evaluate_dataset("microcosm_algae_b1_2026", "naive", method="naive", stage=bad_stage)
            with self.assertRaises(ValueError):
                core.get_reference_scores("microcosm.b1.community@1", stage=bad_stage)

        self.assertEqual(core.assert_valid_track(core.TRACK_FOUNDATION), core.TRACK_FOUNDATION)
        with self.assertRaises(ValueError):
            core.assert_valid_track("invalid_track")
        self.assertEqual(core.default_track_for("naive", "R1_cal_fit"), core.TRACK_BUILTIN)
        self.assertEqual(core.default_track_for("Online_X", "R3_online"), core.TRACK_R3_ONLINE)
        self.assertEqual(core.default_track_for("Chronos2", "R2_static", {"family": "tsfm"}), core.TRACK_FOUNDATION)
        self.assertEqual(core.default_track_for("Ridge", "R2_static"), core.TRACK_R2_SCRATCH)

    def test_t4_safe_autocast_dtype_and_vram_batch_size(self) -> None:
        from benchmarks.external_baselines import core

        self.assertEqual(core.select_autocast_dtype("cpu"), "fp32")
        self.assertEqual(core.select_autocast_dtype("mps"), "fp32")
        self.assertEqual(core.recommended_batch_size("cpu", base_l4=32, t4_cap=16, a100_cap=64), 16)

        def _fake_torch(major: int, minor: int, vram_gb: float, native_bf16: bool) -> types.SimpleNamespace:
            props = types.SimpleNamespace(total_memory=int(vram_gb * (1024**3)))

            def _is_bf16(including_emulation: bool = True) -> bool:
                return True if including_emulation else native_bf16

            cuda = types.SimpleNamespace(
                is_available=lambda: True,
                get_device_capability=lambda idx=0: (major, minor),
                is_bf16_supported=_is_bf16,
                get_device_properties=lambda idx=0: props,
                empty_cache=lambda: None,
            )
            return types.SimpleNamespace(cuda=cuda)

        # Turing T4 (sm_75, 15GB): emulated bf16=True MUST NOT trigger bf16 -> must select fp16!
        with mock.patch.dict(sys.modules, {"torch": _fake_torch(7, 5, 15.0, native_bf16=False)}):
            self.assertEqual(core.cuda_compute_capability("cuda"), (7, 5))
            self.assertEqual(core.select_autocast_dtype("cuda"), "fp16")
            self.assertEqual(core.recommended_batch_size("cuda"), 16)

        # Ada L4 (sm_89, 24GB): native bf16=True -> bf16, batch_size=32
        with mock.patch.dict(sys.modules, {"torch": _fake_torch(8, 9, 24.0, native_bf16=True)}):
            self.assertEqual(core.select_autocast_dtype("cuda"), "bf16")
            self.assertEqual(core.recommended_batch_size("cuda"), 32)

        # Ampere A100 (sm_80, 40GB): native bf16=True -> bf16, batch_size=64
        with mock.patch.dict(sys.modules, {"torch": _fake_torch(8, 0, 40.0, native_bf16=True)}):
            self.assertEqual(core.select_autocast_dtype("cuda"), "bf16")
            self.assertEqual(core.recommended_batch_size("cuda"), 64)

    def test_oom_backoff_halves_batch_size_and_recovers(self) -> None:
        from benchmarks.external_baselines import core

        calls: list[int] = []

        def flaky_fn(chunk: list[int]) -> list[int]:
            calls.append(len(chunk))
            if len(chunk) > 2:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return [x * 10 for x in chunk]

        items = [1, 2, 3, 4, 5, 6]
        out, eff_bs = core.run_batched_with_oom_backoff(flaky_fn, items, batch_size=8, min_batch_size=1)
        self.assertEqual(out, [10, 20, 30, 40, 50, 60])
        self.assertEqual(eff_bs, 2)
        self.assertEqual(calls[:2], [6, 4])

        # Non-OOM RuntimeError must propagate immediately without retrying
        def non_oom(_chunk: list[int]) -> list[int]:
            raise RuntimeError("shape mismatch")

        with self.assertRaises(RuntimeError):
            core.run_batched_with_oom_backoff(non_oom, items, batch_size=4)

    def test_shape_perturbation_catches_revin_leaky_cross_batch_model(self) -> None:
        """Shape-altering guard MUST catch a RevIN-normalized cross-batch leaky model where constant shift fails."""
        from benchmarks.external_baselines import core

        rng = np.random.default_rng(7)
        t = np.linspace(0.0, 4.0 * np.pi, 96)
        item0 = {"target": (20.0 + 3.0 * np.sin(t) + 0.2 * rng.normal(size=96)).astype(np.float32)}
        item1 = {"target": (22.0 + 2.5 * np.cos(t) + 0.1 * t).astype(np.float32)}

        def revin_norm(x: np.ndarray) -> tuple[np.ndarray, float, float]:
            mu = float(np.mean(x))
            sd = max(float(np.std(x)), 1e-5)
            return (x - mu) / sd, mu, sd

        # Leaky model: normalizes each item with RevIN, then mixes cross-batch normalized trajectories!
        def leaky_revin_batch_model(batch: list[dict[str, np.ndarray]]) -> list[np.ndarray]:
            normed = [revin_norm(it["target"].astype(np.float64)) for it in batch]
            batch_mean_curve = np.mean([n[0] for n in normed], axis=0)
            outs = []
            for z, mu, sd in normed:
                mixed = 0.75 * z + 0.25 * batch_mean_curve
                outs.append(mu + sd * mixed[-6:])
            return outs

        # Independent RevIN model: zero cross-batch coupling
        def clean_revin_batch_model(batch: list[dict[str, np.ndarray]]) -> list[np.ndarray]:
            outs = []
            for it in batch:
                z, mu, sd = revin_norm(it["target"].astype(np.float64))
                outs.append(mu + sd * z[-6:])
            return outs

        # 1. Prove naive constant shift produces a FALSE NEGATIVE on the leaky RevIN model!
        item1_const_shift = {"target": item1["target"] + 1000.0}
        naive_a = leaky_revin_batch_model([item0, item1])[0]
        naive_b = leaky_revin_batch_model([item0, item1_const_shift])[0]
        self.assertLess(float(np.max(np.abs(naive_a - naive_b))), 1e-5)

        # 2. Prove core.verify_batch_independence CATCHES the leaky RevIN model!
        leaky_res = core.verify_batch_independence(leaky_revin_batch_model, [item0, item1], tol=1e-5)
        self.assertFalse(leaky_res["passed"])
        self.assertEqual(leaky_res["safe_batch_size"], 1)
        self.assertGreater(leaky_res["max_diff"], 0.1)

        # 3. Prove clean independent model PASSES with 0.0 diff!
        clean_res = core.verify_batch_independence(clean_revin_batch_model, [item0, item1], tol=1e-5)
        self.assertTrue(clean_res["passed"])
        self.assertIsNone(clean_res["safe_batch_size"])
        self.assertLessEqual(clean_res["max_diff"], 1e-12)

    def test_select_safe_exog_columns_fit_only(self) -> None:
        from benchmarks.external_baselines import core

        n = 240
        t = np.arange(n, dtype=np.float64)
        # Daily-resetting sawtooth cumulative counter (like 2019 cumulative_irrigation resetting at midnight)
        sawtooth = np.where((t % 24) >= 6, (t % 24) - 5.0, 0.0) * 10.0
        df = pd.DataFrame(
            {
                "good_cyclic": 15.0 + 4.0 * np.sin(2.0 * np.pi * t / 24.0),
                "near_const": np.full(n, 5.0),
                "mostly_nan": np.where(t < 5, 1.0, np.nan),
                "monotonic_counter": np.cumsum(np.full(n, 0.5)),
                "daily_sawtooth": sawtooth,
            }
        )
        kept, dropped = core.select_safe_exog_columns(df, list(df.columns))
        self.assertEqual(kept, ["good_cyclic"])
        self.assertIn("near_const", dropped)
        self.assertIn("mostly_nan", dropped)
        self.assertIn("monotonic_counter", dropped)
        self.assertIn("daily_sawtooth", dropped)
        self.assertIn("sawtooth", dropped["daily_sawtooth"])

        # Deterministic strictly causal EWMA diurnal filter: corrupting future indices > k never changes <= k
        vals_a = 20.0 + 3.0 * np.sin(2.0 * np.pi * t / 24.0)
        vals_b = vals_a.copy()
        vals_b[121:] = 9999.0
        anc_a, anom_a, da_a = core.compute_causal_ewma_diurnal(t.astype(np.int64), vals_a, (1, 6, 24))
        anc_b, anom_b, da_b = core.compute_causal_ewma_diurnal(t.astype(np.int64), vals_b, (1, 6, 24))
        np.testing.assert_array_equal(anom_a[:121], anom_b[:121])
        np.testing.assert_array_equal(da_a[:121], da_b[:121])
        for h in (1, 6, 24):
            np.testing.assert_array_equal(anc_a[h][:121], anc_b[h][:121])

    def test_unix_steps_causality_builtin_parity_checkpoints_and_multiseed(self) -> None:
        from benchmarks.external_baselines import core

        from ecogym.episodes.judge import predictor_spec, stage_stream

        task_ref = "microcosm.b1.community@1"
        bench = core.open_bench(task_ref)
        stream, data = stage_stream(bench, core.ALLOWED_STAGE)
        batch = core.CausalBatch(bench, stream, data, predictor_spec(bench), regime="R2_static")

        # Exact Unix step alignment between fit_df index and CausalBatch
        fit_df = batch.fit_frame()
        np.testing.assert_array_equal(
            core.index_to_unix_steps(fit_df.index, step=batch.step),
            batch.fit_unix_steps,
        )
        np.testing.assert_array_equal(
            core.index_to_unix_steps(batch.origin_times, step=batch.step),
            batch.origin_unix_steps,
        )

        # CausalBatch must reject negative lags and never expose timestamps > origin
        with self.assertRaises(ValueError):
            batch.lag(batch.targets[0], -1)
        win0 = batch.window(0)
        self.assertEqual(win0.index[-1], batch.origin_times[0])

        # Exact builtin parity against Bench.reference_scores("model_selection")
        refs = core.get_reference_scores(task_ref)
        exp_res = core.evaluate_builtin(task_ref, "expert_equal_history")
        self.assertEqual(exp_res.status, "ok")
        self.assertAlmostEqual(exp_res.coverage or 0.0, 1.0, places=12)
        self.assertAlmostEqual(exp_res.score or 0.0, refs["expert_equal_history"], places=12)

        # Checkpoint resume, corruption recovery, isolated runtime_meta, and multi-seed forwarding
        with tempfile.TemporaryDirectory(prefix="ecogym_core_ckpt_") as tmp:
            res_dir = Path(tmp)
            call_seeds: list[int] = []
            shared_extra = {"tag": "immutable"}

            class DummyPredictor:
                def __init__(self, spec: dict[str, Any], seed: int = 0) -> None:
                    self.targets = list(spec["targets"])
                    self.horizons = list(spec["horizons"])
                    self.seed = int(seed)
                    self.runtime_meta = {
                        "batch_independence_max_diff": 0.0,
                        "batch_independence_passed": True,
                        "effective_batch_size": 16,
                    }

                def fit(self, fit_df: pd.DataFrame) -> None:
                    del fit_df

                def predict_causal(self, b: core.CausalBatch) -> dict[str, np.ndarray]:
                    out: dict[str, np.ndarray] = {}
                    offset = 0.02 * self.seed
                    for tgt in self.targets:
                        y0 = np.where(np.isfinite(b.current(tgt)), b.current(tgt), 0.0)
                        out[tgt] = np.repeat((y0 + offset)[:, None], len(self.horizons), axis=1)
                    return out

            def factory(spec: dict[str, Any], seed: int = 0) -> DummyPredictor:
                call_seeds.append(int(seed))
                return DummyPredictor(spec, seed=seed)

            p1 = core.evaluate_dataset(
                "microcosm_algae_b1_2026",
                factory,
                method="Dummy_Check",
                regime="R2_static",
                track=core.TRACK_R2_SCRATCH,
                results_dir=res_dir,
                tasks=[task_ref],
                seed=0,
                extra_meta=shared_extra,
            )
            self.assertEqual(p1["status"], "ok")
            self.assertEqual(p1["schema"], core.RESULT_SCHEMA_VERSION)
            self.assertEqual(p1["track"], core.TRACK_R2_SCRATCH)
            self.assertEqual(call_seeds, [0])
            self.assertEqual(shared_extra, {"tag": "immutable"}, "Shared extra_meta must never be mutated")
            self.assertEqual(p1["extra"]["batch_independence_max_diff"], 0.0)
            self.assertEqual(p1["extra"]["effective_batch_size_min"], 16)

            ckpt = core.task_checkpoint_path("microcosm_algae_b1_2026", "Dummy_Check", "B1_T25_L0", res_dir)
            self.assertTrue(ckpt.is_file(), "Per-task checkpoint JSON must exist")

            # Remove dataset JSON only -> evaluate_dataset must resume from .tasks checkpoint without calling factory!
            core.result_path("microcosm_algae_b1_2026", "Dummy_Check", res_dir).unlink()
            p_resumed = core.evaluate_dataset(
                "microcosm_algae_b1_2026",
                factory,
                method="Dummy_Check",
                regime="R2_static",
                track=core.TRACK_R2_SCRATCH,
                results_dir=res_dir,
                tasks=[task_ref],
                seed=0,
                extra_meta=shared_extra,
            )
            self.assertEqual(call_seeds, [0], "Must resume from valid per-task checkpoint without re-running")
            self.assertAlmostEqual(p_resumed["all_mean"], p1["all_mean"], places=12)

            # Corrupt checkpoint + remove dataset JSON -> must recover cleanly by recomputing!
            core.result_path("microcosm_algae_b1_2026", "Dummy_Check", res_dir).unlink()
            ckpt.write_text("{corrupt json", encoding="utf-8")
            p_recov = core.evaluate_dataset(
                "microcosm_algae_b1_2026",
                factory,
                method="Dummy_Check",
                regime="R2_static",
                track=core.TRACK_R2_SCRATCH,
                results_dir=res_dir,
                tasks=[task_ref],
                seed=0,
            )
            self.assertEqual(p_recov["status"], "ok")
            self.assertEqual(call_seeds, [0, 0])

            # Single-seed cache isolation: switching --seed 0 -> --seed 1 MUST recompute (never serve seed=0!)
            p_seed1 = core.evaluate_dataset(
                "microcosm_algae_b1_2026",
                factory,
                method="Dummy_Check",
                regime="R2_static",
                track=core.TRACK_R2_SCRATCH,
                results_dir=res_dir,
                tasks=[task_ref],
                seed=1,
            )
            self.assertEqual(p_seed1["seed"], 1)
            self.assertEqual(call_seeds[-1], 1)
            self.assertNotAlmostEqual(p_seed1["all_mean"], p1["all_mean"], places=6)

            # Multi-seed run with fresh seeds [2, 3] must invoke factory with each distinct seed
            # and record seed_scores, seed_task_scores, and score_std
            p_ms = core.evaluate_dataset(
                "microcosm_algae_b1_2026",
                factory,
                method="Dummy_Check",
                regime="R2_static",
                track=core.TRACK_R2_SCRATCH,
                results_dir=res_dir,
                tasks=[task_ref],
                seeds=[2, 3],
            )
            self.assertEqual(p_ms["status"], "ok")
            self.assertEqual(p_ms["seeds"], [2, 3])
            self.assertIn("seed_scores", p_ms)
            self.assertIn("seed_task_scores", p_ms)
            self.assertIn("score_std", p_ms)
            self.assertEqual(call_seeds[-2:], [2, 3])
            self.assertNotAlmostEqual(
                p_ms["seed_task_scores"]["2"][task_ref],
                p_ms["seed_task_scores"]["3"][task_ref],
                places=6,
            )


@unittest.skipUnless(HAS_PANDAS and HAS_SKLEARN, "pandas and sklearn required for greenhouse tests")
class GreenhouseBaselinesTests(unittest.TestCase):
    """Tests for greenhouse_cpu.py & greenhouse_gpu.py anti-leakage, math, and helper contracts."""

    def test_temporal_train_val_split_and_blocked_cv_embargo(self) -> None:
        from benchmarks.external_baselines import greenhouse_cpu, greenhouse_gpu

        steps = np.arange(1000, 1600, dtype=np.int64)
        for h in (1, 6, 24):
            split = greenhouse_cpu.temporal_train_val_split(steps, horizon=h, val_fraction=0.18, embargo_hours=24)
            self.assertIsNotNone(split)
            assert split is not None
            tr_idx, va_idx = split
            gap = int(steps[va_idx[0]]) - int(steps[tr_idx[-1]])
            self.assertGreaterEqual(gap, h + 24, f"Embargo violated at h={h}: gap={gap}")

            folds = greenhouse_gpu._blocked_temporal_cv_splits(steps, horizon=h, n_folds=3, embargo_hours=24)
            self.assertEqual(len(folds), 3)
            min_gap = max(48, h + 24)
            tail_hits = 0
            last_idx = len(steps) - 1
            for f_tr, f_va in folds:
                v_first, v_last = int(steps[f_va[0]]), int(steps[f_va[-1]])
                for ti in f_tr:
                    t_s = int(steps[ti])
                    self.assertTrue(
                        (t_s <= v_first - min_gap) or (t_s >= v_last + min_gap),
                        f"Two-sided embargo violated at h={h}: tr={t_s}, val=[{v_first},{v_last}]",
                    )
                if last_idx in f_tr:
                    tail_hits += 1
            self.assertGreaterEqual(tail_hits, 2, "Final pre-stage window must appear in >= 2 CV folds")

    def test_dlinear_proxy_features_and_fast_extratrees(self) -> None:
        from benchmarks.external_baselines import greenhouse_cpu
        from sklearn.ensemble import ExtraTreesRegressor

        n = 200
        idx = pd.date_range("2020-01-01", periods=n, freq="h")
        vals = 20.0 + 3.0 * np.sin(2.0 * np.pi * np.arange(n) / 24.0)
        df = pd.DataFrame({"air_temperature": vals}, index=idx)
        src = greenhouse_cpu._FitCausalSource(df, np.arange(60, n, dtype=np.int64))
        base, feat = greenhouse_cpu._build_dlinear_proxy_features(src, "air_temperature", 20.0, lookback=48, kernel=25)
        # 48 trend + 47 seasonal (collinear seasonal[:, -1] dropped)
        self.assertEqual(feat.shape, (n - 60, 95))
        self.assertEqual(base.shape, (n - 60,))

        # _fast_extratrees_predict_one must match sklearn predict identically
        rng = np.random.default_rng(42)
        x = rng.normal(size=(80, 6))
        y = x[:, 0] * 2.0 - x[:, 1]
        et = ExtraTreesRegressor(n_estimators=25, random_state=0).fit(x, y)
        for row_i in range(5):
            expected = float(et.predict(x[row_i : row_i + 1])[0])
            got = greenhouse_cpu._fast_extratrees_predict_one(et, x[row_i])
            self.assertAlmostEqual(got, expected, places=5)

    def test_greenhouse_online_strict_causality_on_synthetic_fixture(self) -> None:
        """Corrupting future rows (> t_k) must NEVER change Online predictor outputs at steps <= t_k."""
        from benchmarks.external_baselines import core, data_fetch, greenhouse_cpu

        from ecogym.episodes.judge import predictor_spec, stage_stream

        with tempfile.TemporaryDirectory(prefix="ecogym_gh_causal_") as tmp:
            syn_root = Path(tmp) / "syn"
            data_fetch.create_synthetic_greenhouse_fixture(
                syn_root, datasets=("agc_cucumber_2018",), n_days=115, seed=9
            )
            task_ref = "greenhouse.agc2018.cucumber.climate@1"
            bench = core.open_bench(task_ref, data_root=syn_root)
            stream, _data = stage_stream(bench, core.ALLOWED_STAGE)
            spec = predictor_spec(bench)
            fit_df = core._fit_frame_for_regime(bench, stream, "R3_online")
            stream_times = core._steps_to_datetime_index(stream.time, bench.frame.step)
            cols = list(stream.columns)

            def _run_online(pred_cls: type, corrupt_after: int | None) -> list[dict[str, list[float]]]:
                pred = pred_cls(spec)
                pred.fit(fit_df.copy())
                outs: list[dict[str, list[float]]] = []
                for pos in range(40):
                    row = {c: float(v) for c, v in zip(cols, stream.values[pos], strict=True)}
                    if corrupt_after is not None and pos > corrupt_after:
                        for t in spec["targets"]:
                            row[t] = 99999.0
                    outs.append(pred.forecast_step(stream_times[pos], row))
                return outs

            for online_cls in (
                greenhouse_cpu.OnlineEW4dAdaptiveARPredictor,
                greenhouse_cpu.OnlineEWMAAnomalyRidgePredictor,
            ):
                clean = _run_online(online_cls, corrupt_after=None)
                corrupted = _run_online(online_cls, corrupt_after=20)
                for pos in range(21):
                    for tgt in spec["targets"]:
                        np.testing.assert_allclose(clean[pos][tgt], corrupted[pos][tgt], rtol=0.0, atol=1e-12)

    def test_greenhouse_gpu_quantile_mean_and_tirex2_guards(self) -> None:
        from benchmarks.external_baselines import greenhouse_gpu

        # Skewed 9-quantile grid: mean != median (q50); extractor must return symmetric quantile mean!
        q_grid = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 4.0, 8.0, 17.0], dtype=np.float64)
        # Shape (batch=2, pred_len=24, n_quantiles=9)
        q_arr = np.broadcast_to(q_grid[None, None, :], (2, 24, 9)).copy()
        out = greenhouse_gpu._extract_chronos_point_forecast(q_arr, None, n_items=2, pred_len=24)
        self.assertEqual(out.shape, (2, 24))
        self.assertAlmostEqual(float(out[0, 0]), float(np.mean(q_grid)), places=10)
        self.assertGreater(float(out[0, 0]), 1.5, "Must average quantiles rather than taking median 1.0")

        # TiRex-2 shape handling across canonical layouts
        raw_3d_a = np.ones((3, 9, 24), dtype=np.float64) * np.arange(1, 4)[:, None, None]
        raw_3d_b = np.transpose(raw_3d_a, (0, 2, 1))
        raw_3d_c = np.transpose(raw_3d_a, (1, 0, 2))
        for arr in (raw_3d_a, raw_3d_b, raw_3d_c):
            ex = greenhouse_gpu._extract_tirex2_mean_forecast(arr, n_targets=3, max_h=24)
            self.assertEqual(ex.shape, (3, 24))
            np.testing.assert_allclose(ex[:, 0], [1.0, 2.0, 3.0], atol=1e-12)
        with self.assertRaises(ValueError):
            greenhouse_gpu._extract_tirex2_mean_forecast(np.zeros((24, 9, 3)), n_targets=3, max_h=24)

        # TiRex-2 sm_80 guard skips cleanly on T4 (sm_75) unless allow_cpu_fallback=True
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                get_device_capability=lambda idx=0: (7, 5),
            )
        )
        fake_tirex2 = types.SimpleNamespace()
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "tirex2": fake_tirex2}):
            for m_tirex in ("TiRex2_Univar", "TiRex2_Multivar"):
                ok_t4, reason_t4 = greenhouse_gpu._check_gpu_method_availability(
                    m_tirex, device="cuda", allow_cpu_fallback=False
                )
                self.assertFalse(ok_t4)
                self.assertIn("sm_75", reason_t4)
                ok_fb, _ = greenhouse_gpu._check_gpu_method_availability(
                    m_tirex, device="cuda", allow_cpu_fallback=True
                )
                self.assertTrue(ok_fb)

        # v2.1-Final: TimesFM25_XReg gated out of standard DEFAULT_GPU_METHODS (present in ALL_GPU_METHODS)
        self.assertNotIn("TimesFM25_XReg", greenhouse_gpu.DEFAULT_GPU_METHODS)
        self.assertIn("TimesFM25_XReg", greenhouse_gpu.ALL_GPU_METHODS)

        # v2.1-Final: wide-IQR spike guard preserves seasonal excursions while clipping 1e6 sensor glitches
        fit_ex = pd.DataFrame({"outside_temperature": np.linspace(5.0, 15.0, 200)})
        stats = greenhouse_gpu._fit_exog_stats(fit_ex, ["outside_temperature"])
        test_vals = np.array([[22.0], [1e6], [-1e6]])  # 22.0 is genuine summer excursion; +/-1e6 are glitches
        guarded = greenhouse_gpu._apply_exog_transform(test_vals, *stats, standardize=False)
        self.assertAlmostEqual(float(guarded[0, 0]), 22.0, places=6, msg="Seasonal excursion must NOT be clipped!")
        self.assertLess(float(guarded[1, 0]), 1e3, msg="1e6 sensor glitch must be clipped!")
        self.assertGreater(float(guarded[2, 0]), -1e3, msg="-1e6 sensor glitch must be clipped!")

        # v2.1-Final: OnlineChronos2BiasCalPredictor.predict_online_causal converges causally on constant bias
        from benchmarks.external_baselines import core, data_fetch

        from ecogym.episodes.judge import predictor_spec, stage_stream

        with tempfile.TemporaryDirectory(prefix="ecogym_ocb_") as tmp:
            syn_root = Path(tmp) / "syn"
            data_fetch.create_synthetic_greenhouse_fixture(
                syn_root, datasets=("agc_cucumber_2018",), n_days=115, seed=17
            )
            bench = core.open_bench("greenhouse.agc2018.cucumber.climate@1", data_root=syn_root)
            stream, data = stage_stream(bench, core.ALLOWED_STAGE)
            stream_s, data_s = core._slice_stream_and_stage(stream, data, 120)
            spec = predictor_spec(bench)
            fit_df = core._fit_frame_for_regime(bench, stream_s, "R3_online")
            batch = core.CausalBatch(bench, stream_s, data_s, spec, regime="R3_online")

            cal = greenhouse_gpu.OnlineChronos2BiasCalPredictor(spec, device="cpu", alpha_bias=0.15, shrink_k=4.0)
            cal.fit(fit_df)

            # Mock base predictor returning y_now - 2.0 (systematic -2.0 bias -> online bias should learn ~+2.0)
            def _fake_base_predict(b: core.CausalBatch) -> dict[str, np.ndarray]:
                cal.base_predictor_.runtime_meta = {
                    "batch_independence_passed": True,
                    "batch_independence_max_diff": 0.0,
                }
                return {
                    t: np.repeat((b.lag(t, 0) - 2.0)[:, None], len(spec["horizons"]), axis=1)
                    for t in spec["targets"]
                }

            cal.base_predictor_.predict_causal = _fake_base_predict  # type: ignore[method-assign]
            cal_out = cal.predict_online_causal(batch)
            self.assertGreater(cal.runtime_meta["total_bias_updates"], 100)
            self.assertEqual(cal.runtime_meta["online_calibration_mode"], "batched_frozen_base_causal_ewma")
            # At origin 0 (before any realization), bias correction MUST be strictly 0.0 (zero future leakage!)
            t0 = spec["targets"][0]
            y0_init = float(batch.lag(t0, 0)[0])
            self.assertAlmostEqual(float(cal_out[t0][0, 0]), y0_init - 2.0, places=10)
            # Late origins should have learned positive upward bias calibration (> raw forecast)
            self.assertGreater(float(cal_out[t0][-1, 0]), float(batch.lag(t0, 0)[-1]) - 1.0)

    def test_greenhouse_cli_list_methods_and_error_exit(self) -> None:
        for script in ("greenhouse_cpu.py", "greenhouse_gpu.py"):
            proc = _run_py([str(BENCH_DIR / script), "--list-methods"])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            methods = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            self.assertGreaterEqual(len(methods), 10)

            bad = _run_py([str(BENCH_DIR / script), "--methods", "__nonexistent_method__"])
            self.assertNotEqual(bad.returncode, 0)


@unittest.skipUnless(HAS_PANDAS and HAS_SKLEARN, "pandas and sklearn required for microcosm tests")
class MicrocosmBaselinesTests(unittest.TestCase):
    """Tests for microcosm_cpu.py & microcosm_gpu.py physics, grouping, causality, and helpers."""

    def test_exact_physical_25x_dilution_operator(self) -> None:
        from benchmarks.external_baselines import microcosm_cpu

        self.assertAlmostEqual(float(microcosm_cpu.apply_physical_dilution(0.0)), 0.0, places=12)
        ys = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 6.5], dtype=np.float64)
        y_post = np.asarray(microcosm_cpu.apply_physical_dilution(ys), dtype=np.float64)
        x_pre = np.power(10.0, ys) - 1.0
        x_post = np.power(10.0, y_post) - 1.0
        np.testing.assert_allclose(x_post, x_pre / 25.0, rtol=1e-10, atol=1e-10)
        # High abundance drop approaches -log10(25) ~= -1.39794
        self.assertAlmostEqual(float(y_post[-1] - ys[-1]), -math.log10(25.0), places=4)

    def test_community_pair_grouping_and_disjoint_folds(self) -> None:
        from benchmarks.external_baselines import core, microcosm_cpu

        from ecogym.episodes.judge import stage_stream

        bench = core.open_bench("microcosm.b1.community@1")
        stream, _ = stage_stream(bench, core.ALLOWED_STAGE)
        fit_df = core._fit_frame_for_regime(bench, stream, "R2_static")

        row_well, row_group = microcosm_cpu.assign_well_and_community_groups(fit_df)
        valid = row_well >= 0
        np.testing.assert_array_equal(row_group[valid], row_well[valid] // 2)

        tables = microcosm_cpu.build_pooled_train_arrays_with_groups(
            fit_df, bench.task.target_names, bench.task.horizons, microcosm_cpu.detect_varying_env_cols(fit_df)
        )
        _x, _yd, _ya, groups = tables[1]
        folds = microcosm_cpu.make_group_val_folds(groups, n_folds=5)
        self.assertGreaterEqual(len(folds), 2)
        for va_idx in folds:
            tr_mask = np.ones(groups.size, dtype=bool)
            tr_mask[va_idx] = False
            self.assertEqual(
                set(groups[tr_mask].tolist()).intersection(set(groups[va_idx].tolist())),
                set(),
                "Community-pair group leaked across train/val fold!",
            )

    def test_mechanistic_and_online_microcosm_zero_gating_and_causality(self) -> None:
        from benchmarks.external_baselines import core, microcosm_cpu

        from ecogym.episodes.judge import predictor_spec, stage_stream

        task_ref = "microcosm.b1.community@1"
        bench = core.open_bench(task_ref)
        stream, data = stage_stream(bench, core.ALLOWED_STAGE)
        spec = predictor_spec(bench)
        fit_df = core._fit_frame_for_regime(bench, stream, "R2_static")
        batch = core.CausalBatch(bench, stream, data, spec, regime="R2_static")

        # Verify ecological dynamical baselines run cleanly with 100% coverage & zero inoculation gating
        for cls in (
            microcosm_cpu.PooledRidgePredictor,
            microcosm_cpu.MAR1GompertzPulsePredictor,
            microcosm_cpu.GLVAbundancePulsePredictor,
            microcosm_cpu.PySINDyDiscretePulsePredictor,
            microcosm_cpu.SMapPredictor,
        ):
            pred = cls(spec)
            pred.fit(fit_df.copy())
            raw = pred.predict_causal(batch)
            for tgt in spec["targets"]:
                arr = raw[tgt]
                self.assertEqual(arr.shape, (batch.n_origins, len(spec["horizons"])))
                self.assertTrue(np.all(np.isfinite(arr)))
                inoc = batch.current(microcosm_cpu.inoc_col_for(tgt))
                absent = (~np.isfinite(inoc)) | (inoc <= 0.0)
                if np.any(absent):
                    np.testing.assert_array_equal(arr[absent], 0.0)

        # Verify ExtraTreesOnlinePredictor strict causality (corrupting future rows cannot alter past forecasts)
        stream_times = core._steps_to_datetime_index(stream.time, bench.frame.step)
        cols = list(stream.columns)

        def _stream_et(corrupt_after: int | None) -> list[dict[str, list[float]]]:
            et = microcosm_cpu.ExtraTreesOnlinePredictor(spec, n_estimators=20, seed=0, n_jobs=1)
            et.fit(fit_df.copy())
            outs = []
            for pos in range(min(30, stream.time.size)):
                row = {c: float(v) for c, v in zip(cols, stream.values[pos], strict=True)}
                if corrupt_after is not None and pos > corrupt_after:
                    for tgt in spec["targets"]:
                        row[tgt] = 7.9
                outs.append(et.forecast_step(stream_times[pos], row))
            return outs

        c_out = _stream_et(None)
        f_out = _stream_et(15)
        for pos in range(16):
            for tgt in spec["targets"]:
                np.testing.assert_allclose(c_out[pos][tgt], f_out[pos][tgt], rtol=0.0, atol=1e-12)

        # v2.1-Final: ExtraTreesOnlinePredictor._fast_et_predict matches sklearn predict bit-for-bit
        from sklearn.ensemble import ExtraTreesRegressor

        rng = np.random.default_rng(11)
        x_toy = rng.normal(size=(50, 5))
        y_toy = x_toy[:, 0] - 0.5 * x_toy[:, 2]
        et_m = ExtraTreesRegressor(n_estimators=20, random_state=0).fit(x_toy, y_toy)
        np.testing.assert_allclose(
            microcosm_cpu.ExtraTreesOnlinePredictor._fast_et_predict(et_m, x_toy[:6]),
            et_m.predict(x_toy[:6]),
            rtol=0.0,
            atol=1e-6,
        )

        # v2.1-Final: PySINDy_Discrete_Pulse aligns 1D focal state x.shape[1] == x_dot.shape[1] == 1
        fit_shapes: list[tuple[int, int]] = []

        class _FakeSINDy:
            def __init__(self, **_kw: Any) -> None:
                pass

            def fit(self, x: np.ndarray, u: np.ndarray | None = None, x_dot: np.ndarray | None = None) -> None:
                assert x_dot is not None
                fit_shapes.append((x.shape[1], x_dot.shape[1]))
                if x.shape[1] != x_dot.shape[1]:
                    raise ValueError("x and x_dot column mismatch")

            def predict(self, x: np.ndarray, u: np.ndarray | None = None) -> np.ndarray:
                del u
                return np.zeros((x.shape[0], 1), dtype=np.float64)

        fake_ps = types.SimpleNamespace(
            SINDy=_FakeSINDy,
            PolynomialLibrary=lambda **_kw: None,
            STLSQ=lambda **_kw: None,
        )
        with mock.patch.dict(sys.modules, {"pysindy": fake_ps}):
            sindy = microcosm_cpu.PySINDyDiscretePulsePredictor(spec, n_folds=2)
            sindy.fit(fit_df.copy())
            self.assertEqual(sindy.runtime_meta.get("backend_used"), "pysindy.SINDy(discrete_time=True)")
            self.assertTrue(fit_shapes and all(pair == (1, 1) for pair in fit_shapes))
            raw_sindy = sindy.predict_causal(batch)
            for tgt in spec["targets"]:
                self.assertTrue(np.all(np.isfinite(raw_sindy[tgt])))

    def test_microcosm_gpu_helpers_and_sciml_routing(self) -> None:
        from benchmarks.external_baselines import core, microcosm_cpu, microcosm_gpu

        from ecogym.episodes.judge import stage_stream

        # Tiny-tensor SciML auto-CPU routing
        dev, reason = microcosm_gpu._resolve_sciml_device("cuda", n_wells=16, force_gpu_sciml=False)
        self.assertEqual(dev, "cpu")
        self.assertEqual(reason, "auto_cpu_tiny_tensor")
        dev_forced, _ = microcosm_gpu._resolve_sciml_device("cuda", n_wells=16, force_gpu_sciml=True)
        self.assertEqual(dev_forced, "cuda")

        # Well extraction & baseline inverse-variance weights on real B1 fit data
        bench = core.open_bench("microcosm.b1.community@1")
        stream, _ = stage_stream(bench, core.ALLOWED_STAGE)
        fit_df = core._fit_frame_for_regime(bench, stream, "R2_static")
        vary_env = microcosm_cpu.detect_varying_env_cols(fit_df)
        wells, _em, _es = microcosm_gpu.extract_fit_wells(fit_df, bench.task.target_names, vary_env)
        self.assertGreaterEqual(len(wells), 8)
        weights = microcosm_gpu._compute_well_baseline_weights(wells, bench.task.horizons, floor=0.15)
        self.assertEqual(weights.shape, (len(bench.task.target_names), len(bench.task.horizons)))
        self.assertTrue(np.all(weights > 0.0))
        self.assertAlmostEqual(float(np.mean(weights)), 1.0, places=5)

        # Chronos2 short-seq point forecast prefers mean / symmetric quantile mean over median
        q_skew = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 4.0, 8.0, 17.0], dtype=np.float64)
        q_3d = np.broadcast_to(q_skew[None, None, :], (1, 3, 9)).copy()
        pt_q = microcosm_gpu.Chronos2ShortSeqControlPredictor._extract_mean_point(q_3d, None, max_h=3)
        self.assertEqual(pt_q.shape, (3,))
        self.assertAlmostEqual(float(pt_q[0]), float(np.mean(q_skew)), places=10)
        pt_m = microcosm_gpu.Chronos2ShortSeqControlPredictor._extract_mean_point(
            q_3d, np.array([[5.5, 6.5, 7.5]]), max_h=3
        )
        np.testing.assert_allclose(pt_m, [5.5, 6.5, 7.5], atol=1e-12)

        # v2.1-Final: open-weights TabPFNv2_Pooled present in default & smoke rosters as Track I
        self.assertIn("TabPFNv2_Pooled", microcosm_gpu.DEFAULT_GPU_METHODS)
        self.assertIn("TabPFNv2_Pooled", microcosm_gpu.SMOKE_GPU_METHODS)
        self.assertEqual(microcosm_gpu.METHOD_SPECS["TabPFNv2_Pooled"]["track"], core.TRACK_FOUNDATION)

    def test_microcosm_cli_list_methods_and_error_exit(self) -> None:
        for script in ("microcosm_cpu.py", "microcosm_gpu.py"):
            proc = _run_py([str(BENCH_DIR / script), "--list-methods"])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            methods = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            self.assertGreaterEqual(len(methods), 7)

            bad = _run_py([str(BENCH_DIR / script), "--methods", "__nonexistent_method__"])
            self.assertNotEqual(bad.returncode, 0)


@unittest.skipUnless(HAS_PANDAS, "pandas required for aggregate and plot tests")
class AggregateAndPlotTests(unittest.TestCase):
    """Tests for aggregate.py (Four-Track, partial/smoke, multi-seed, strict-regime) and plot_benchmarks.py."""

    def _make_dataset_payload(
        self,
        dataset: str,
        method: str,
        regime: str,
        track: str,
        score_base: float,
        *,
        partial: bool = False,
        multiseed: bool = False,
    ) -> dict[str, Any]:
        from benchmarks.external_baselines import core

        all_refs = core.dataset_tasks(dataset, "all")
        used_refs = all_refs[:1] if partial else all_refs
        tasks: dict[str, dict[str, Any]] = {}
        for idx, ref in enumerate(used_refs):
            s0 = score_base + 0.01 * idx
            s1 = s0 + 0.02
            extra: dict[str, Any] = {}
            if multiseed:
                extra["seeds"] = [0, 1]
                extra["seed_scores"] = {"0": s0, "1": s1}
                extra["score_std"] = float(np.std([s0, s1], ddof=1))
            tasks[ref] = {
                "task": ref,
                "dataset": dataset,
                "episode": core.task_episode(ref),
                "split": core.split_of_task(ref),
                "stage": core.ALLOWED_STAGE,
                "method": method,
                "regime": regime,
                "status": "ok",
                "error": None,
                "score": float(np.mean([s0, s1])) if multiseed else s0,
                "coverage": 1.0,
                "origins": 50,
                "clipped": 0,
                "fit_seconds": 0.1,
                "wall_seconds": 0.5,
                "horizons": {"1": s0, "2": s0, "3": s0},
                "targets": {},
                "extra": extra,
            }
        seed_scores = None
        score_std = None
        if multiseed:
            s0_vals = [tasks[r]["extra"]["seed_scores"]["0"] for r in used_refs]
            s1_vals = [tasks[r]["extra"]["seed_scores"]["1"] for r in used_refs]
            seed_scores = {
                "0": {
                    "train_mean": float(np.mean(s0_vals)),
                    "holdout_mean": float(s0_vals[-1]),
                    "all_mean": float(np.mean(s0_vals)),
                },
                "1": {
                    "train_mean": float(np.mean(s1_vals)),
                    "holdout_mean": float(s1_vals[-1]),
                    "all_mean": float(np.mean(s1_vals)),
                },
            }
            score_std = {
                "train_mean": float(
                    np.std([seed_scores["0"]["train_mean"], seed_scores["1"]["train_mean"]], ddof=1)
                ),
                "holdout_mean": float(
                    np.std([seed_scores["0"]["holdout_mean"], seed_scores["1"]["holdout_mean"]], ddof=1)
                ),
                "all_mean": float(
                    np.std([seed_scores["0"]["all_mean"], seed_scores["1"]["all_mean"]], ddof=1)
                ),
            }
        return core.summarize_dataset_results(
            dataset,
            tasks,
            method=method,
            regime=regime,
            hardware="cpu",
            seed=0,
            track=track,
            tasks_requested=used_refs,
            seeds=[0, 1] if multiseed else [0],
            seed_scores=seed_scores,
            score_std=score_std,
        )

    def test_aggregate_four_track_partial_multiseed_and_strict_regime(self) -> None:
        from benchmarks.external_baselines import aggregate, core

        with tempfile.TemporaryDirectory(prefix="ecogym_agg_test_") as tmp:
            res_dir = Path(tmp)
            # Write complete paired microcosm methods + 1 partial smoke method + 1 regime-mismatch method
            for ds, base in (("microcosm_algae_b1_2026", 0.35), ("microcosm_algae_b2_2026", 0.45)):
                core.save_result_json(
                    core.result_path(ds, "expert_equal_history", res_dir),
                    self._make_dataset_payload(ds, "expert_equal_history", "R2_static", core.TRACK_BUILTIN, base),
                )
                core.save_result_json(
                    core.result_path(ds, "TabICLv2_Pooled", res_dir),
                    self._make_dataset_payload(ds, "TabICLv2_Pooled", "R2_static", core.TRACK_FOUNDATION, base + 0.05),
                )
                core.save_result_json(
                    core.result_path(ds, "Pooled_ET_Direct", res_dir),
                    self._make_dataset_payload(
                        ds, "Pooled_ET_Direct", "R2_static", core.TRACK_R2_SCRATCH, base + 0.04, multiseed=True
                    ),
                )
                core.save_result_json(
                    core.result_path(ds, "ExtraTrees_Online", res_dir),
                    self._make_dataset_payload(ds, "ExtraTrees_Online", "R3_online", core.TRACK_R3_ONLINE, base + 0.08),
                )

            # Partial smoke method on B1 only
            core.save_result_json(
                core.result_path("microcosm_algae_b1_2026", "Smoke_Only", res_dir),
                self._make_dataset_payload(
                    "microcosm_algae_b1_2026", "Smoke_Only", "R2_static", core.TRACK_R2_SCRATCH, 0.30, partial=True
                ),
            )

            # Regime mismatch across B1 vs B2
            core.save_result_json(
                core.result_path("microcosm_algae_b1_2026", "Regime_Drift", res_dir),
                self._make_dataset_payload(
                    "microcosm_algae_b1_2026", "Regime_Drift", "R2_static", core.TRACK_R2_SCRATCH, 0.31
                ),
            )
            core.save_result_json(
                core.result_path("microcosm_algae_b2_2026", "Regime_Drift", res_dir),
                self._make_dataset_payload(
                    "microcosm_algae_b2_2026", "Regime_Drift", "R3_online", core.TRACK_R3_ONLINE, 0.41
                ),
            )

            # Synthetic smoke marker triggers warning banner
            (res_dir / ".synthetic_smoke_run.json").write_text('{"synthetic_smoke": true}\n', encoding="utf-8")

            # strict_regime=True must raise ValueError on Regime_Drift
            with self.assertRaises(ValueError):
                aggregate.build_summary(res_dir, strict_regime=True)

            # Non-strict mode excludes Regime_Drift from suite table and records mismatch + partial_ok
            summary = aggregate.aggregate_and_write(res_dir, strict_regime=False)
            self.assertTrue(summary["synthetic_smoke"])
            self.assertEqual(len(summary["regime_mismatches"]), 1)
            self.assertEqual(summary["counts"]["microcosm_algae_b1_2026"]["partial_ok"], 1)

            mc_suite = summary["suites"]["microcosm.community@1"]
            suite_method_names = {r["method"] for r in mc_suite["methods"]}
            self.assertIn("TabICLv2_Pooled", suite_method_names)
            self.assertIn("Pooled_ET_Direct", suite_method_names)
            self.assertIn("ExtraTrees_Online", suite_method_names)
            self.assertNotIn("Regime_Drift", suite_method_names)
            self.assertNotIn("Smoke_Only", suite_method_names)

            et_row = next(r for r in mc_suite["methods"] if r["method"] == "Pooled_ET_Direct")
            self.assertIsNotNone(et_row["train_std"])
            self.assertGreater(et_row["train_std"], 0.0)
            # Exact paired suite std: seed 1 is +0.02 above seed 0 on EVERY task -> std([m, m+0.02], ddof=1)
            self.assertAlmostEqual(et_row["train_std"], float(np.std([0.0, 0.02], ddof=1)), places=10)

            # Exact unequal-weight paired suite std test (B1 3 train +0.10, B2 5 train -0.06 -> net suite shift 0.0!)
            p_b1 = self._make_dataset_payload(
                "microcosm_algae_b1_2026", "Paired_Exact", "R2_static", core.TRACK_R2_SCRATCH, 0.35, multiseed=True
            )
            p_b2 = self._make_dataset_payload(
                "microcosm_algae_b2_2026", "Paired_Exact", "R2_static", core.TRACK_R2_SCRATCH, 0.45, multiseed=True
            )
            p_b1["seed_scores"] = {
                "0": {"train_mean": 0.35, "holdout_mean": 0.25, "all_mean": 0.325},
                "1": {"train_mean": 0.45, "holdout_mean": 0.25, "all_mean": 0.40},
            }
            p_b2["seed_scores"] = {
                "0": {"train_mean": 0.45, "holdout_mean": 0.40, "all_mean": 0.43125},
                "1": {"train_mean": 0.39, "holdout_mean": 0.40, "all_mean": 0.39375},
            }
            p_b1.pop("seed_task_scores", None)
            p_b2.pop("seed_task_scores", None)
            for t in p_b1["tasks"].values():
                t["extra"].pop("seed_scores", None)
            for t in p_b2["tasks"].values():
                t["extra"].pop("seed_scores", None)
            paired_std, paired_n = aggregate._compute_suite_paired_seed_std(
                p_b1,
                p_b2,
                ("microcosm_algae_b1_2026", "microcosm_algae_b2_2026"),
                "train",
                core.SUITES["microcosm.community@1"]["train"],
            )
            self.assertEqual(paired_n, 2)
            self.assertAlmostEqual(paired_std or -1.0, 0.0, places=10)

            # v2.1-Final: runner.py per-suite --methods routing across domains
            from benchmarks.external_baselines import runner

            with tempfile.TemporaryDirectory(prefix="ecogym_route_") as rtmp:
                args_rt = runner.build_arg_parser().parse_args(
                    [
                        "--mode",
                        "smoke",
                        "--domain",
                        "all",
                        "--methods",
                        "naive",
                        "Pooled_Ridge",
                        "--results-dir",
                        rtmp,
                        "--allow-synthetic-smoke",
                        "--skip-gpu",
                        "--skip-plots",
                        "--dry-run",
                    ]
                )
                man = runner.run_benchmark(args_rt)
                self.assertTrue(man["ok"])
                mc_step = next(s for s in man["steps"] if "microcosm_cpu" in s["label"])
                gh_step = next(s for s in man["steps"] if "greenhouse_cpu" in s["label"])
                self.assertIn("Pooled_Ridge", mc_step["cmd"])
                self.assertNotIn("Pooled_Ridge", gh_step["cmd"])
                self.assertIn("naive", gh_step["cmd"])

                args_bad_m = runner.build_arg_parser().parse_args(
                    [
                        "--mode",
                        "smoke",
                        "--domain",
                        "microcosm",
                        "--methods",
                        "__totally_unknown_method__",
                        "--results-dir",
                        rtmp,
                        "--skip-gpu",
                        "--skip-plots",
                        "--dry-run",
                    ]
                )
                with self.assertRaises(ValueError):
                    runner.run_benchmark(args_bad_m)

            # v2.1-Final track classification check
            self.assertEqual(aggregate.infer_track("EWMA_Diurnal_StaticAR", "R2_static"), core.TRACK_R2_SCRATCH)
            self.assertEqual(aggregate.infer_track("StatsForecast_MSTL_ARIMA", "R2_static"), core.TRACK_R2_SCRATCH)
            self.assertEqual(aggregate.infer_track("Online_EW4d_AdaptiveAR", "R3_online"), core.TRACK_R3_ONLINE)
            self.assertEqual(aggregate.infer_track("Online_EWMA_Anomaly_Ridge", "R3_online"), core.TRACK_R3_ONLINE)
            self.assertEqual(aggregate.infer_track("TiRex2_Univar", "R2_static"), core.TRACK_FOUNDATION)
            self.assertEqual(aggregate.infer_track("TabPFNv2_Pooled", "R2_static"), core.TRACK_FOUNDATION)

            md = (res_dir / "BENCHMARK_SUMMARY.md").read_text(encoding="utf-8")
            self.assertIn("SYNTHETIC SMOKE DATA DETECTED", md)
            self.assertIn("N/A (train-only)", md)
            self.assertIn("±", md)

    def test_plot_benchmarks_dynamic_classification_and_partial_rows(self) -> None:
        """Every listed method across all 4 suites must classify cleanly with zero KeyError."""
        all_methods: list[str] = []
        for script in ("greenhouse_cpu.py", "greenhouse_gpu.py", "microcosm_cpu.py", "microcosm_gpu.py"):
            proc = _run_py([str(BENCH_DIR / script), "--list-methods"])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            all_methods.extend(ln.strip() for ln in proc.stdout.splitlines() if ln.strip())
        self.assertGreaterEqual(len(all_methods), 40)

        # Every method in runner.DETERMINISTIC_METHODS must correspond to a real live suite method
        from benchmarks.external_baselines import runner

        self.assertEqual(
            sorted(set(runner.DETERMINISTIC_METHODS) - set(all_methods)),
            [],
            "Unknown stale method found in runner.DETERMINISTIC_METHODS",
        )

        def _load_plot_module() -> Any:
            if HAS_MATPLOTLIB:
                return importlib.import_module("benchmarks.external_baselines.plot_benchmarks")
            # Stub minimal matplotlib modules so classification & row collection stay testable without matplotlib
            fake_mpl = types.ModuleType("matplotlib")
            fake_mpl.use = lambda *_a, **_kw: None  # type: ignore[attr-defined]
            fake_fm = types.ModuleType("matplotlib.font_manager")
            fake_lines = types.ModuleType("matplotlib.lines")
            fake_patches = types.ModuleType("matplotlib.patches")
            fake_plt = types.ModuleType("matplotlib.pyplot")
            fake_plt.Axes = Any  # type: ignore[attr-defined]
            fake_plt.Figure = Any  # type: ignore[attr-defined]
            stubs = {
                "matplotlib": fake_mpl,
                "matplotlib.font_manager": fake_fm,
                "matplotlib.lines": fake_lines,
                "matplotlib.patches": fake_patches,
                "matplotlib.pyplot": fake_plt,
            }
            with mock.patch.dict(sys.modules, stubs):
                spec = importlib.util.spec_from_file_location("_plot_bench_stub", BENCH_DIR / "plot_benchmarks.py")
                assert spec is not None and spec.loader is not None
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod

        pb = _load_plot_module()
        valid_cats = set(pb.PALETTE.keys())
        for m in all_methods:
            cat = pb.classify_paradigm(m)
            self.assertIn(cat, valid_cats, f"Unexpected category {cat!r} for method {m!r}")

        # Partial smoke summary must render via _collect_domain_rows without KeyError,
        # and train-only evolution milestones must NEVER appear in holdout split!
        fake_summary = {
            "suites": {
                "greenhouse.wide.climate@2": {
                    "datasets": ["agc_cucumber_2018", "agc_tomato_2019"],
                    "methods": [
                        {
                            "method": "expert_equal_history",
                            "regime": "R2_static",
                            "track": "builtin",
                            "train_mean": 0.14,
                            "holdout_mean": 0.15,
                            "dataset_train_means": {"agc_cucumber_2018": 0.12, "agc_tomato_2019": 0.16},
                            "dataset_holdout_means": {"agc_cucumber_2018": 0.13, "agc_tomato_2019": 0.17},
                        }
                    ],
                    "milestones": [
                        {"name": "Evo Colab V9 G6d (adopted)", "train_mean": 0.20, "holdout_mean": None},
                        {"name": "Evo Local 4-Run G9", "train_mean": 0.218, "holdout_mean": 0.216},
                    ],
                },
                "microcosm.community@1": {
                    "datasets": ["microcosm_algae_b1_2026", "microcosm_algae_b2_2026"],
                    "methods": [],
                    "milestones": [],
                },
            },
            "datasets": {
                "microcosm_algae_b1_2026": {
                    "methods": [],
                    "partial_methods": [
                        {
                            "method": "New_Custom_Method_v2",
                            "regime": "R2_static",
                            "track": "track2_r2_scratch",
                            "all_mean": 0.41,
                            "n_tasks_ok": 1,
                        }
                    ],
                },
                "microcosm_algae_b2_2026": {"methods": [], "partial_methods": []},
            },
        }
        ho_rows, ho_exp, _ = pb._collect_domain_rows(
            fake_summary, "greenhouse.wide.climate@2", split="holdout", include_milestones=True
        )
        ho_names = {r["method"] for r in ho_rows}
        self.assertIn("Evo Local 4-Run G9", ho_names)
        self.assertNotIn("Evo Colab V9 G6d (adopted)", ho_names, "Train-only milestone leaked into holdout plot!")
        self.assertAlmostEqual(ho_exp or 0.0, 0.15, places=6)

        mc_rows, _, mc_partial = pb._collect_domain_rows(
            fake_summary, "microcosm.community@1", split="train", include_milestones=True
        )
        self.assertTrue(mc_partial)
        self.assertEqual(len(mc_rows), 1)
        self.assertEqual(mc_rows[0]["method"], "New_Custom_Method_v2")


if __name__ == "__main__":
    unittest.main()
