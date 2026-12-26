"""Comprehensive tests for V16 Agent-Driven Dynamic Model & Package Acquisition runtime.

Covers:
- Strict PEP 508 validation and injection rejection (flags, URLs, paths, shell metachars, ecogym).
- Strict HuggingFace repo_id, revision, and glob validation.
- Torch CUDA version protection via constraints file (`protect_torch=True`), uv/pip fallback,
  venv `a+rX` permissions, and `AcquiredResourceRegistry` persistence.
- `download_model_weights`: per-repo and total disk quota enforcement (pre- and post-download),
  cache reuse, symlink-escape rejection, `a+rX` permissions, subprocess fallback, host-only `HF_TOKEN`.
- `ModelToolsConfig.model_acquire_enabled` serialization & Mode A/B compatibility.
- `ArtifactStore` provenance (`acquired_models` & `acquired_packages`) + tamper detection + bundle round-trip.
- Offline read-only sandbox isolation (Seatbelt live test, Bubblewrap args, UserIsolation hardening,
  zero-leakage guard on `ECOGYM_HOME`/`data_root`/`trajectories`/`ledger.sqlite3`, no `HF_TOKEN`).
- `ModelBroker` `list_acquired` RPC/HTTP + `ecogym_models` client shim (judge RPC, HTTP broker,
  and offline `model_def.py` / `fit_custom_model` sandbox lookup).
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import types
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from ecogym.episodes import sandbox as sbx
from ecogym.episodes.models import acquire as acq
from ecogym.episodes.models.artifacts import (
    ArtifactError,
    ArtifactStore,
    bundle_harness_with_artifacts,
    import_harness_bundle,
)
from ecogym.episodes.models.broker import ModelBroker
from ecogym.episodes.models.cache import ModelCache
from ecogym.episodes.models.client_shim import generate_client_shim_source
from ecogym.episodes.models.config import (
    ModelToolsConfig,
    ModelToolsContext,
    canonical_model_tools_conditions,
    model_tools_digest,
)
from ecogym.harness import AgentOptions, Harness, write_meta


def _load_shim_module() -> types.ModuleType:
    src = generate_client_shim_source()
    mod = types.ModuleType("_ecogym_models_acquire_test")
    exec(compile(src, "ecogym_models.py", "exec"), mod.__dict__)
    return mod


class _FakePwdEntry:
    def __init__(self, name: str, uid: int, gid: int) -> None:
        self.pw_name = name
        self.pw_uid = uid
        self.pw_gid = gid


def _make_fake_venv(base: Path) -> Path:
    venv = base / "model-venv"
    (venv / "bin").mkdir(parents=True, exist_ok=True)
    (venv / "lib" / "python3.12" / "site-packages" / "demo_pkg").mkdir(parents=True, exist_ok=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    py_bin = venv / "bin" / "python"
    py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    os.chmod(py_bin, 0o700)
    mod_file = venv / "lib" / "python3.12" / "site-packages" / "demo_pkg" / "__init__.py"
    mod_file.write_text("VERSION = '1.0'\n", encoding="utf-8")
    os.chmod(mod_file, 0o600)
    os.chmod(mod_file.parent, 0o700)
    return py_bin


class ValidationSecurityTests(unittest.TestCase):
    def test_validate_package_spec_accepts_valid_pep508(self) -> None:
        valid = [
            "chronos-forecasting",
            "chronos-forecasting>=2.2",
            "timesfm[torch]>=1.3,<2.0",
            "scikit-learn[extra1, extra2] >= 1.4.0, != 1.5.0",
            "torchdiffeq~=0.2.4",
            "neuralforecast==1.7.5",
            "torch==2.6.0+cu124",
            "a",
        ]
        for spec in valid:
            self.assertEqual(acq.validate_package_spec(spec), spec.strip())

    def test_validate_package_spec_rejects_injections_and_ecogym(self) -> None:
        bad_specs = [
            "",
            "   ",
            "--index-url=https://evil.example/simple",
            "-e /tmp/local_pkg",
            "-r requirements.txt",
            "--pre",
            "pkg @ https://evil.example/pkg-1.0.whl",
            "pkg @ file:///tmp/evil.whl",
            "git+https://github.com/org/repo.git",
            "http://evil.example/pkg.tar.gz",
            "https://evil.example/pkg.whl",
            "file:///etc/passwd",
            "../evil_pkg",
            "/tmp/evil.whl",
            "foo\\bar",
            "foo..bar",
            "pkg; rm -rf /",
            "pkg && whoami",
            "pkg | cat /etc/passwd",
            "pkg$(id)",
            "pkg`id`",
            "pkg\n--extra-index-url https://evil.example",
            "pkg\r\nfoo",
            "pkg\x00bar",
            "pkg==1.0; python_version < '3.12'",
            "pkg*",
            "ecogym",
            "EcoGym>=0.1",
            "ECOGYM[all]",
            "pkg==badversion",
            "pkg-",
        ]
        for bad in bad_specs:
            with self.subTest(spec=bad), self.assertRaises(ValueError):
                acq.validate_package_spec(bad)

    def test_validate_repo_id_and_revision_and_globs(self) -> None:
        self.assertEqual(acq.validate_repo_id("amazon/chronos-2"), "amazon/chronos-2")
        self.assertEqual(acq.validate_repo_id("  NX-AI/TiRex-2  "), "NX-AI/TiRex-2")
        for bad_repo in (
            "",
            "single_name",
            "a/b/c",
            "../etc/passwd",
            "owner/..repo",
            "owner/repo\\bad",
            "https://huggingface.co/a/b",
            "-owner/repo",
            "owner/repo\nfoo",
        ):
            with self.subTest(repo=bad_repo), self.assertRaises(ValueError):
                acq.validate_repo_id(bad_repo)

        self.assertIsNone(acq.validate_revision(None))
        self.assertIsNone(acq.validate_revision(""))
        self.assertIsNone(acq.validate_revision("   "))
        self.assertEqual(acq.validate_revision("main"), "main")
        self.assertEqual(acq.validate_revision("refs/pr/4"), "refs/pr/4")
        self.assertEqual(acq.validate_revision("a1b2c3d4e5f6"), "a1b2c3d4e5f6")
        for bad_rev in ("../main", "/main", "main/", "a//b", "-flag", "rev;id", "rev\nfoo", "a/./b"):
            with self.subTest(rev=bad_rev), self.assertRaises(ValueError):
                acq.validate_revision(bad_rev)

        self.assertEqual(
            acq.validate_glob_patterns(["*.safetensors", "config.json"]),
            ["*.safetensors", "config.json"],
        )
        self.assertIsNone(acq.validate_glob_patterns([]))
        for bad_pat in (["../secret"], ["/etc/passwd"], ["~/secret"], ["a\\b"], ["http://x"], [""]):
            with self.subTest(pat=bad_pat), self.assertRaises(ValueError):
                acq.validate_glob_patterns(bad_pat)


class InstallModelPackageTests(unittest.TestCase):
    def test_install_protects_torch_sets_permissions_and_records_registry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            py_bin = _make_fake_venv(base)
            acq_root = base / "acquired"
            captured_cmds: list[list[str]] = []
            captured_constraints: list[str] = []

            def fake_run(cmd, **kwargs):
                del kwargs
                argv = [str(c) for c in cmd]
                captured_cmds.append(argv)
                if len(argv) >= 4 and argv[0] == str(py_bin) and argv[2] == "-c":
                    if "sys.prefix" in argv[3]:
                        return SimpleNamespace(returncode=0, stdout=f"{py_bin.parent.parent}\n", stderr="")
                    if "torch" in argv[4:]:
                        return SimpleNamespace(returncode=0, stdout='{"torch": "2.6.0+cu124"}\n', stderr="")
                    return SimpleNamespace(
                        returncode=0,
                        stdout='{"neuralforecast": "1.7.5", "einops": "0.8.0"}\n',
                        stderr="",
                    )
                if len(argv) >= 5 and argv[0] == str(py_bin) and argv[1:4] == ["-I", "-B", "-c"]:
                    smoke_out = (
                        '[{"distribution": "neuralforecast", "module": "neuralforecast", "ok": true}, '
                        '{"distribution": "einops", "module": "einops", "ok": true}]\n'
                    )
                    return SimpleNamespace(returncode=0, stdout=smoke_out, stderr="")
                if "-c" in argv:
                    c_path = Path(argv[argv.index("-c") + 1])
                    captured_constraints.append(c_path.read_text(encoding="utf-8"))
                return SimpleNamespace(returncode=0, stdout="Successfully installed", stderr="")

            with (
                mock.patch.object(acq.shutil, "which", return_value="/usr/local/bin/uv"),
                mock.patch.object(acq.subprocess, "run", side_effect=fake_run),
            ):
                res = acq.install_model_package(
                    ["neuralforecast>=1.7", "einops"],
                    model_python=py_bin,
                    reason="test seq model framework",
                    protect_torch=True,
                    root=acq_root,
                )

            self.assertTrue(res["ok"], res)
            self.assertEqual(res["protected_torch"], "2.6.0+cu124")
            self.assertEqual(res["packages"], ["neuralforecast>=1.7", "einops"])
            self.assertEqual(res["installed_versions"], {"neuralforecast": "1.7.5", "einops": "0.8.0"})
            self.assertEqual(res["reason"], "test seq model framework")
            self.assertEqual(captured_constraints, ["torch==2.6.0+cu124\n"])

            # Verify uv pip install command used -c and -- separator, and temp constraints file was cleaned up.
            install_cmd = next(c for c in captured_cmds if c[0] == "/usr/local/bin/uv")
            self.assertIn("--python", install_cmd)
            self.assertIn("-c", install_cmd)
            c_file = Path(install_cmd[install_cmd.index("-c") + 1])
            self.assertFalse(c_file.exists())
            sep_idx = install_cmd.index("--")
            self.assertEqual(install_cmd[sep_idx + 1 :], ["neuralforecast>=1.7", "einops"])

            # Verify a+rX permissions applied to venv files & dirs for ecogym-agent read-only imports.
            mod_file = py_bin.parent.parent / "lib" / "python3.12" / "site-packages" / "demo_pkg" / "__init__.py"
            self.assertEqual(stat.S_IMODE(mod_file.stat().st_mode) & 0o444, 0o444)
            self.assertEqual(stat.S_IMODE(mod_file.parent.stat().st_mode) & 0o555, 0o555)
            self.assertEqual(stat.S_IMODE(py_bin.stat().st_mode) & 0o555, 0o555)

            # Verify registry persisted cleanly.
            reg = acq.AcquiredResourceRegistry(acq_root)
            pkgs = reg.list_packages()
            self.assertEqual([p["name"] for p in pkgs], ["einops", "neuralforecast"])
            self.assertEqual(pkgs[1]["version"], "1.7.5")
            self.assertEqual(pkgs[1]["spec"], "neuralforecast>=1.7")

    def test_install_pip_fallback_and_caps_and_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            py_bin = _make_fake_venv(base)
            acq_root = base / "acquired"

            with self.assertRaises(ValueError):
                acq.install_model_package([f"pkg{i}" for i in range(9)], model_python=py_bin, root=acq_root)
            with self.assertRaises(ValueError):
                acq.install_model_package("einops", model_python=py_bin, root=acq_root)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                acq.install_model_package(["ecogym"], model_python=py_bin, root=acq_root)

            seen_cmds: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                del kwargs
                argv = [str(c) for c in cmd]
                seen_cmds.append(argv)
                if len(argv) >= 5 and argv[1] == "-I" and argv[2] == "-B" and argv[3] == "-c":
                    return SimpleNamespace(
                        returncode=0,
                        stdout='[{"distribution": "einops", "module": "einops", "ok": true}]\n',
                        stderr="",
                    )
                if len(argv) >= 3 and argv[1] == "-I":
                    if "sys.prefix" in argv[3]:
                        return SimpleNamespace(returncode=0, stdout=f"{py_bin.parent.parent}\n", stderr="")
                    return SimpleNamespace(returncode=0, stdout='{"einops": "0.8.0"}\n', stderr="")
                return SimpleNamespace(returncode=0, stdout="ok", stderr="")

            with (
                mock.patch.object(acq.shutil, "which", return_value=None),
                mock.patch.object(acq.subprocess, "run", side_effect=fake_run),
            ):
                res = acq.install_model_package(
                    ["einops"], model_python=py_bin, protect_torch=False, root=acq_root
                )
            self.assertTrue(res["ok"])
            self.assertIsNone(res["protected_torch"])
            pip_cmd = next(c for c in seen_cmds if "-m" in c and "pip" in c)
            self.assertNotIn("-c", pip_cmd)

            # Non-zero pip exit returns ok=False and does not pollute registry.
            with (
                mock.patch.object(acq.shutil, "which", return_value=None),
                mock.patch.object(
                    acq.subprocess,
                    "run",
                    return_value=SimpleNamespace(returncode=1, stdout="", stderr="No matching distribution"),
                ),
            ):
                fail = acq.install_model_package(
                    ["nonexistent-pkg-xyz"], model_python=py_bin, protect_torch=False, root=acq_root
                )
            self.assertFalse(fail["ok"])
            self.assertIn("No matching distribution", fail["error"])
            self.assertEqual([p["name"] for p in acq.AcquiredResourceRegistry(acq_root).list_packages()], ["einops"])


class DownloadModelWeightsTests(unittest.TestCase):
    def test_download_cache_reuse_permissions_and_registry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            acq_root = Path(tmp) / "acquired_models"
            download_calls: list[dict] = []

            def fake_info(repo_id, *, revision, allow_patterns, ignore_patterns, model_python):
                del repo_id, allow_patterns, ignore_patterns, model_python
                sha = "v21cafebabe9" if revision == "v2.1" else "deadbeef1234"
                return {"sha": sha, "estimated_bytes": 1024, "files_count": 2}

            def fake_download(repo_id, *, revision, local_dir, allow_patterns, ignore_patterns, model_python):
                download_calls.append({"repo_id": repo_id, "revision": revision, "local_dir": local_dir})
                cfg = local_dir / "config.json"
                w = local_dir / "model.safetensors"
                cfg.write_text('{"hidden_size": 16}\n', encoding="utf-8")
                w.write_bytes(b"\x00" * 512)
                os.chmod(cfg, 0o600)
                os.chmod(w, 0o600)
                return True, ""

            with (
                mock.patch.object(acq, "_fetch_hf_model_info", side_effect=fake_info),
                mock.patch.object(acq, "_download_hf_snapshot", side_effect=fake_download),
            ):
                res1 = acq.download_model_weights(
                    "acme/tiny-tsfm",
                    reason="candidate zero-shot baseline",
                    root=acq_root,
                )
                self.assertTrue(res1["ok"], res1)
                self.assertFalse(res1["cached"])
                self.assertEqual(res1["repo_id"], "acme/tiny-tsfm")
                self.assertEqual(res1["resolved_revision"], "deadbeef1234")
                self.assertEqual(res1["files_count"], 2)
                self.assertGreater(res1["size_bytes"], 512)
                local_dir = Path(res1["local_path"])
                self.assertEqual(local_dir.name, "acme__tiny-tsfm")
                self.assertEqual(stat.S_IMODE((local_dir / "model.safetensors").stat().st_mode) & 0o444, 0o444)
                self.assertEqual(stat.S_IMODE(local_dir.stat().st_mode) & 0o555, 0o555)
                self.assertEqual(len(download_calls), 1)

                # Second call with same resolved revision reuses cache without calling snapshot_download.
                res2 = acq.download_model_weights("acme/tiny-tsfm", root=acq_root)
                self.assertTrue(res2["ok"])
                self.assertTrue(res2["cached"])
                self.assertEqual(res2["local_path"], res1["local_path"])
                self.assertEqual(len(download_calls), 1)

                # Pinned revision goes into @<short_rev> subdirectory.
                res3 = acq.download_model_weights("acme/tiny-tsfm", revision="v2.1", root=acq_root)
                self.assertTrue(res3["ok"])
                self.assertFalse(res3["cached"])
                self.assertEqual(Path(res3["local_path"]).name, "acme__tiny-tsfm@v2.1")
                self.assertEqual(len(download_calls), 2)

            reg = acq.AcquiredResourceRegistry(acq_root)
            snap = reg.snapshot()
            self.assertIn("acme/tiny-tsfm", snap["models"])
            self.assertIsNotNone(reg.get_model("acme/tiny-tsfm"))

    def test_download_enforces_per_repo_and_total_quotas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            acq_root = Path(tmp) / "acquired_models"
            dl_called = False

            def should_not_download(*args, **kwargs):
                nonlocal dl_called
                dl_called = True
                return True, ""

            # Pre-check rejects repo exceeding max_repo_gb.
            with (
                mock.patch.object(
                    acq,
                    "_fetch_hf_model_info",
                    return_value={"sha": "abc", "estimated_bytes": 7 * (1024**3), "files_count": 3},
                ),
                mock.patch.object(acq, "_download_hf_snapshot", side_effect=should_not_download),
            ):
                res = acq.download_model_weights("acme/huge-model", max_repo_gb=6.0, root=acq_root)
            self.assertFalse(res["ok"])
            self.assertIn("per-repo quota", res["error"])
            self.assertFalse(dl_called)

            # Pre-check rejects when current root size + repo exceeds max_total_gb.
            existing = acq_root / "acme__existing"
            existing.mkdir(parents=True)
            (existing / "blob.bin").write_bytes(b"x" * (2 * 1024 * 1024))  # 2 MiB
            with (
                mock.patch.object(
                    acq,
                    "_fetch_hf_model_info",
                    return_value={"sha": "def", "estimated_bytes": 2 * 1024 * 1024, "files_count": 1},
                ),
                mock.patch.object(acq, "_download_hf_snapshot", side_effect=should_not_download),
            ):
                res_tot = acq.download_model_weights(
                    "acme/second-model",
                    max_repo_gb=1.0,
                    max_total_gb=3.0 / 1024.0,  # 3 MiB total cap
                    root=acq_root,
                )
            self.assertFalse(res_tot["ok"])
            self.assertIn("total disk quota", res_tot["error"])
            self.assertFalse(dl_called)

            # Post-download quota check catches oversized files when model_info is unavailable.
            def write_big(repo_id, *, revision, local_dir, allow_patterns, ignore_patterns, model_python):
                del repo_id, revision, allow_patterns, ignore_patterns, model_python
                (local_dir / "big.bin").write_bytes(b"y" * (2 * 1024 * 1024))  # 2 MiB
                return True, ""

            with (
                mock.patch.object(acq, "_fetch_hf_model_info", return_value=None),
                mock.patch.object(acq, "_download_hf_snapshot", side_effect=write_big),
            ):
                res_post = acq.download_model_weights(
                    "acme/surprise-big",
                    max_repo_gb=1.0 / 1024.0,  # 1 MiB cap
                    max_total_gb=1.0,
                    root=acq_root,
                )
            self.assertFalse(res_post["ok"])
            self.assertIn("per-repo quota", res_post["error"])
            self.assertFalse((acq_root / "acme__surprise-big").exists())

    def test_download_rejects_escaping_and_absolute_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            secret = base / "secret.txt"
            secret.write_text("TOP_SECRET", encoding="utf-8")
            acq_root = base / "acquired_models"

            def make_rel_escape(repo_id, *, revision, local_dir, allow_patterns, ignore_patterns, model_python):
                del repo_id, revision, allow_patterns, ignore_patterns, model_python
                sub = local_dir / "sub"
                sub.mkdir()
                os.symlink(os.path.relpath(secret, sub), sub / "escape.txt")
                return True, ""

            with (
                mock.patch.object(acq, "_fetch_hf_model_info", return_value=None),
                mock.patch.object(acq, "_download_hf_snapshot", side_effect=make_rel_escape),
                self.assertRaisesRegex(ValueError, "escaping target directory"),
            ):
                acq.download_model_weights("acme/evil-rel", root=acq_root)
            self.assertFalse((acq_root / "acme__evil-rel").exists())
            self.assertIsNone(acq.AcquiredResourceRegistry(acq_root).get_model("acme/evil-rel"))

            def make_abs_link(repo_id, *, revision, local_dir, allow_patterns, ignore_patterns, model_python):
                del repo_id, revision, allow_patterns, ignore_patterns, model_python
                os.symlink(str(secret), local_dir / "abs.txt")
                return True, ""

            with (
                mock.patch.object(acq, "_fetch_hf_model_info", return_value=None),
                mock.patch.object(acq, "_download_hf_snapshot", side_effect=make_abs_link),
                self.assertRaisesRegex(ValueError, "absolute symlink"),
            ):
                acq.download_model_weights("acme/evil-abs", root=acq_root)
            self.assertFalse((acq_root / "acme__evil-abs").exists())

            # Internal relative symlink staying within target_dir is allowed.
            def make_internal_link(repo_id, *, revision, local_dir, allow_patterns, ignore_patterns, model_python):
                del repo_id, revision, allow_patterns, ignore_patterns, model_python
                (local_dir / "real.bin").write_bytes(b"ok")
                os.symlink("real.bin", local_dir / "alias.bin")
                return True, ""

            with (
                mock.patch.object(acq, "_fetch_hf_model_info", return_value=None),
                mock.patch.object(acq, "_download_hf_snapshot", side_effect=make_internal_link),
            ):
                ok_res = acq.download_model_weights("acme/good-internal-link", root=acq_root)
            self.assertTrue(ok_res["ok"])

    def test_download_subprocess_fallback_when_host_lacks_huggingface_hub(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            py_bin = _make_fake_venv(base)
            acq_root = base / "acquired_models"
            seen_sub_cmds: list[list[str]] = []

            def fake_sub_run(cmd, **kwargs):
                del kwargs
                argv = [str(c) for c in cmd]
                seen_sub_cmds.append(argv)
                cfg = json.loads(argv[-1])
                if "local_dir" in cfg:
                    ld = Path(cfg["local_dir"])
                    (ld / "weights.safetensors").write_bytes(b"1234")
                    return SimpleNamespace(returncode=0, stdout=json.dumps({"local_path": str(ld)}), stderr="")
                info_payload = {
                    "sha": "subsha99",
                    "siblings": [{"rfilename": "weights.safetensors", "size": 4}],
                }
                return SimpleNamespace(returncode=0, stdout=json.dumps(info_payload), stderr="")

            with (
                mock.patch.object(acq, "_host_has_huggingface_hub", return_value=False),
                mock.patch.object(acq.subprocess, "run", side_effect=fake_sub_run),
            ):
                res = acq.download_model_weights("acme/sub-model", model_python=py_bin, root=acq_root)
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["resolved_revision"], "subsha99")
            self.assertEqual(len(seen_sub_cmds), 2)
            self.assertEqual(seen_sub_cmds[0][0], str(py_bin))

    def test_download_inprocess_huggingface_hub_uses_host_hf_token_and_no_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            acq_root = Path(tmp) / "acquired_models"
            seen_api_tokens: list[str | None] = []
            seen_dl_kwargs: list[dict] = []

            class FakeHfApi:
                def __init__(self, *, token=None) -> None:
                    seen_api_tokens.append(token)

                def model_info(self, repo_id, *, revision=None, files_metadata=False):
                    del repo_id, revision, files_metadata
                    return SimpleNamespace(
                        sha="feedface01",
                        siblings=[
                            SimpleNamespace(rfilename="model.safetensors", size=256),
                            SimpleNamespace(rfilename="huge.bin", size=10 * (1024**3)),
                        ],
                    )

            def fake_snapshot_download(
                *,
                repo_id,
                local_dir,
                revision=None,
                allow_patterns=None,
                ignore_patterns=None,
                token=None,
                local_dir_use_symlinks=True,
            ):
                seen_dl_kwargs.append({
                    "repo_id": repo_id,
                    "revision": revision,
                    "allow_patterns": allow_patterns,
                    "ignore_patterns": ignore_patterns,
                    "token": token,
                    "local_dir_use_symlinks": local_dir_use_symlinks,
                })
                (Path(local_dir) / "model.safetensors").write_bytes(b"z" * 256)
                return local_dir

            fake_hf = types.ModuleType("huggingface_hub")
            fake_hf.HfApi = FakeHfApi  # type: ignore[attr-defined]
            fake_hf.snapshot_download = fake_snapshot_download  # type: ignore[attr-defined]
            with (
                mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}),
                mock.patch.dict(os.environ, {"HF_TOKEN": "hf_host_only_secret"}, clear=False),
            ):
                # Ignoring huge.bin brings filtered estimate to 256 bytes, passing 1 GiB quota!
                res = acq.download_model_weights(
                    "acme/filtered-model",
                    allow_patterns=["*.safetensors"],
                    ignore_patterns=["*.bin"],
                    max_repo_gb=1.0,
                    root=acq_root,
                )
            self.assertTrue(res["ok"], res)
            self.assertEqual(seen_api_tokens, ["hf_host_only_secret"])
            self.assertEqual(len(seen_dl_kwargs), 1)
            self.assertEqual(seen_dl_kwargs[0]["token"], "hf_host_only_secret")
            self.assertIs(seen_dl_kwargs[0]["local_dir_use_symlinks"], False)


class ConfigAndArtifactProvenanceTests(unittest.TestCase):
    def test_model_acquire_enabled_config_serialization_and_mode_a_compat(self) -> None:
        cfg_a = ModelToolsConfig()
        self.assertFalse(cfg_a.model_tools_enabled)
        self.assertTrue(cfg_a.model_acquire_enabled)
        self.assertIsNone(canonical_model_tools_conditions(cfg_a))
        self.assertEqual(model_tools_digest(cfg_a), "")
        self.assertIsNone(ModelToolsContext.from_config(cfg_a))

        cfg_b = ModelToolsConfig(model_tools_enabled=True, model_acquire_enabled=False)
        d = cfg_b.to_dict()
        self.assertIn("model_acquire_enabled", d)
        self.assertFalse(d["model_acquire_enabled"])
        self.assertEqual(ModelToolsConfig.from_dict(d), cfg_b)

        cond_b = canonical_model_tools_conditions(cfg_b)
        assert cond_b is not None
        self.assertFalse(cond_b["acquire_enabled"])
        self.assertEqual(canonical_model_tools_conditions(cond_b), cond_b)

        cfg_b_on = ModelToolsConfig(model_tools_enabled=True, model_acquire_enabled=True)
        self.assertNotEqual(model_tools_digest(cfg_b), model_tools_digest(cfg_b_on))

        ctx_off = ModelToolsContext.from_config(cfg_b)
        ctx_on = ModelToolsContext.from_config(cfg_b_on)
        assert ctx_off is not None and ctx_on is not None
        self.assertFalse(ctx_off.acquire_enabled)
        self.assertTrue(ctx_on.acquire_enabled)

    def test_artifact_provenance_verify_tamper_and_bundle_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            store1 = ArtifactStore(base / "arts1")
            store2 = ArtifactStore(base / "arts2")
            acq_models = [
                {
                    "repo_id": "acme/backbone-v1",
                    "revision": "abc1234",
                    "local_path": "/opt/ecogym/acquired_models/acme__backbone-v1",
                },
            ]
            acq_pkgs = ["einops>=0.8", "neuralforecast==1.7.5"]
            manifest = store1.save(
                name="hybrid_forecaster",
                kind="sequence_custom",
                trainer="custom:hybrid",
                weights={"w": np.array([1.0, 2.0], dtype=np.float32)},
                train_tasks=["task_a"],
                acquired_models=acq_models,
                acquired_packages=acq_pkgs,
            )
            self.assertEqual(manifest["acquired_models"], acq_models)
            self.assertEqual(manifest["acquired_packages"], sorted(acq_pkgs))
            verified = store1.verify(manifest["digest"])
            self.assertTrue(verified["ok"])
            self.assertEqual(verified["manifest"]["acquired_models"], acq_models)

            # Build harness referencing the artifact, bundle it, and import into a clean store.
            h_dir = base / "harness"
            h_dir.mkdir()
            write_meta(h_dir, name="acq-h", parent="", author="test", summary="test", agent=AgentOptions())
            (h_dir / "instructions.md").write_text("# Test\n", encoding="utf-8")
            tpl = h_dir / "template"
            tpl.mkdir()
            (tpl / "predictor.py").write_text(
                "import ecogym_models\n"
                f"DIG = {manifest['digest']!r}\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, df): pass\n"
                "    def forecast(self, df): return ecogym_models.predict_artifact(DIG, df, spec=self.spec)\n",
                encoding="utf-8",
            )
            h_obj = Harness.load(h_dir)
            bundle_path = base / "export.tar.gz"
            with mock.patch.dict(os.environ, {"ECOGYM_HOME": str(base / "ecogym_home")}, clear=False):
                bundle_info = bundle_harness_with_artifacts(h_obj.root, bundle_path, store=store1)
                self.assertEqual(bundle_info["artifacts"], [manifest["digest"]])
                imp = import_harness_bundle(bundle_path, store=store2)
                self.assertEqual(imp["artifacts_imported"], [manifest["digest"]])

            reloaded = store2.get(manifest["digest"])
            assert reloaded is not None
            self.assertEqual(reloaded["acquired_models"], acq_models)
            self.assertEqual(reloaded["acquired_packages"], sorted(acq_pkgs))

            # Tampering with acquired_packages in manifest.json fails integrity verification.
            m_path = store2.artifact_dir(manifest["digest"]) / "manifest.json"
            tampered = json.loads(m_path.read_text(encoding="utf-8"))
            tampered["acquired_packages"] = ["tampered-pkg"]
            m_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
            with self.assertRaises(ArtifactError):
                store2.verify(manifest["digest"])


class OfflineSandboxIsolationTests(unittest.TestCase):
    def test_custom_trainer_env_offline_and_never_leaks_hf_token_or_sensitive_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            eco_home = base / "eco_home"
            data_dir = base / "data"
            cache_d = base / "cache"
            acq_dir = base / "acquired_models"
            work_dir = base / "work"
            for d in (eco_home, data_dir, cache_d, acq_dir, work_dir):
                d.mkdir(parents=True)

            env_in = {
                "ECOGYM_HOME": str(eco_home),
                "ECOGYM_DATA_ROOT": str(data_dir),
                "ECOGYM_CACHE_DIR": str(cache_d),
                "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir),
                "HF_TOKEN": "hf_SUPER_SECRET_TOKEN",
                "HUGGING_FACE_HUB_TOKEN": "hf_OTHER_SECRET",
            }
            with mock.patch.dict(os.environ, env_in, clear=False):
                env = sbx.custom_trainer_env(work_dir, allow_gpu=False)
            self.assertEqual(env.get("HF_HUB_OFFLINE"), "1")
            self.assertEqual(env.get("TRANSFORMERS_OFFLINE"), "1")
            self.assertEqual(env.get("HF_HUB_DISABLE_TELEMETRY"), "1")
            self.assertEqual(env.get("ECOGYM_ACQUIRED_MODELS_DIR"), str(acq_dir))
            self.assertNotIn("HF_TOKEN", env)
            self.assertNotIn("HUGGING_FACE_HUB_TOKEN", env)

            # Zero-leakage guard: refusing sensitive paths if misconfigured as ECOGYM_ACQUIRED_MODELS_DIR.
            for unsafe in (eco_home, data_dir, cache_d, eco_home / "trajectories", base):
                with mock.patch.dict(
                    os.environ,
                    {**env_in, "ECOGYM_ACQUIRED_MODELS_DIR": str(unsafe)},
                    clear=False,
                ):
                    self.assertIsNone(sbx._safe_acquired_models_dir(must_exist=False), f"must reject {unsafe}")
                    env_bad = sbx.custom_trainer_env(work_dir, allow_gpu=False)
                    self.assertNotIn("ECOGYM_ACQUIRED_MODELS_DIR", env_bad)

    def test_bubblewrap_ro_binds_acquired_models_only_and_masks_protected_roots(self) -> None:
        backend = sbx.BubblewrapBackend()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            eco_home = base / "eco_home"
            data_dir = base / "data"
            acq_dir = base / "acquired_models"
            work_dir = base / "work"
            py_root = base / "py"
            for d in (eco_home, data_dir, acq_dir, work_dir, py_root / "bin"):
                d.mkdir(parents=True)
            py_bin = py_root / "bin" / "python"
            py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            rt = sbx.Runtime(
                python=py_bin,
                python_roots=(py_root,),
                node_root=None,
                dsh=None,
                model_python=py_bin,
                model_python_roots=(py_root,),
            )
            env_patch = {
                "ECOGYM_HOME": str(eco_home),
                "ECOGYM_DATA_ROOT": str(data_dir),
                "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir),
            }
            with (
                mock.patch.dict(os.environ, env_patch, clear=False),
                mock.patch.object(backend, "available", return_value=True),
                mock.patch.object(sbx, "nvidia_devices_accessible", return_value=False),
            ):
                cmd_train = backend.confine_custom_trainer(
                    work_dir, rt, base / "train.sb", [str(py_bin), "train.py"], allow_gpu=False
                )
                cmd_inf = backend.confine_model_inference(
                    work_dir, None, rt, base / "inf.sb", [str(py_bin), "inf.py"], allow_gpu=False
                )
            for cmd in (cmd_train, cmd_inf):
                self.assertIn("--unshare-net", cmd)
                # Acquired models dir is ro-bound (NOT writable --bind).
                ro_pairs = [(cmd[i + 1], cmd[i + 2]) for i in range(len(cmd) - 2) if cmd[i] == "--ro-bind"]
                rw_pairs = [(cmd[i + 1], cmd[i + 2]) for i in range(len(cmd) - 2) if cmd[i] == "--bind"]
                self.assertIn((str(acq_dir), str(acq_dir)), ro_pairs)
                self.assertNotIn((str(acq_dir), str(acq_dir)), rw_pairs)
                self.assertNotIn((str(eco_home), str(eco_home)), ro_pairs)
                self.assertNotIn((str(data_dir), str(data_dir)), ro_pairs)

    def test_user_isolation_keeps_acquired_models_readable_while_hardening_secrets(self) -> None:
        backend = sbx.UserIsolationBackend()
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            base = Path(tmp).resolve()
            os.chmod(base, 0o755)
            eco_home = base / "eco_home"
            eco_home.mkdir(mode=0o755)
            ledger = eco_home / "ledger.sqlite3"
            ledger.write_text("secret", encoding="utf-8")
            os.chmod(ledger, 0o644)
            traj = eco_home / "trajectories"
            traj.mkdir(mode=0o755)
            acq_inside = eco_home / "acquired_models"
            acq_inside.mkdir(mode=0o755)
            data_dir = base / "data"
            data_dir.mkdir(mode=0o755)
            cache_d = base / "cache"
            cache_d.mkdir(mode=0o755)
            scratch = base / "scratch"
            scratch.mkdir(mode=0o755)
            work_dir = scratch / "job1" / "work"
            work_dir.mkdir(parents=True, mode=0o755)
            py_root = base / "opt_py"
            (py_root / "bin").mkdir(parents=True, mode=0o755)
            py_bin = py_root / "bin" / "python"
            py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(py_bin, 0o755)
            rt = sbx.Runtime(
                python=py_bin,
                python_roots=(py_root,),
                node_root=None,
                dsh=None,
                model_python=py_bin,
                model_python_roots=(py_root,),
            )
            chowned: list[Path] = []
            fake_pwd = SimpleNamespace(getpwnam=lambda name: _FakePwdEntry(name, 1001, 1001))
            env_patch = {
                "ECOGYM_HOME": str(eco_home),
                "ECOGYM_DATA_ROOT": str(data_dir),
                "ECOGYM_CACHE_DIR": str(cache_d),
                "ECOGYM_SCRATCH": str(scratch),
                "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_inside),
                "ECOGYM_SANDBOX_USER": "ecogym-agent",
            }
            with (
                mock.patch.dict(os.environ, env_patch, clear=False),
                mock.patch.object(sbx.sys, "platform", "linux"),
                mock.patch.object(sbx.os, "geteuid", return_value=os.geteuid()),
                mock.patch.object(sbx.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"),
                mock.patch.object(sbx, "pwd", fake_pwd),
                mock.patch.object(backend, "available", return_value=True),
                mock.patch.object(sbx, "nvidia_devices_accessible", return_value=False),
                mock.patch.object(sbx.os, "chown", side_effect=lambda p, u, g, **kw: chowned.append(Path(p))),
            ):
                backend.confine_custom_trainer(
                    work_dir, rt, scratch / "job1" / "train.sb", [str(py_bin), "train.py"], allow_gpu=False
                )
            # When acquired_models is inside ECOGYM_HOME, home is 0o711 (non-listable),
            # ledger/trajectories/data_root are 0o600/0o700, acquired_models stays 0o755 and NEVER chowned!
            self.assertEqual(stat.S_IMODE(eco_home.stat().st_mode), 0o711)
            self.assertEqual(stat.S_IMODE(ledger.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(traj.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(data_dir.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(acq_inside.stat().st_mode), 0o755)
            self.assertNotIn(acq_inside, chowned)

            # When acquired_models is outside ECOGYM_HOME (Colab layout), ECOGYM_HOME locks to 0o700.
            acq_outside = base / "opt_acquired_models"
            acq_outside.mkdir(mode=0o755)
            os.chmod(eco_home, 0o755)
            chowned.clear()
            with (
                mock.patch.dict(
                    os.environ,
                    {**env_patch, "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_outside)},
                    clear=False,
                ),
                mock.patch.object(sbx.sys, "platform", "linux"),
                mock.patch.object(sbx.os, "geteuid", return_value=os.geteuid()),
                mock.patch.object(sbx.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"),
                mock.patch.object(sbx, "pwd", fake_pwd),
                mock.patch.object(backend, "available", return_value=True),
                mock.patch.object(sbx, "nvidia_devices_accessible", return_value=False),
                mock.patch.object(sbx.os, "chown", side_effect=lambda p, u, g, **kw: chowned.append(Path(p))),
            ):
                backend.confine_custom_trainer(
                    work_dir, rt, scratch / "job1" / "train2.sb", [str(py_bin), "train.py"], allow_gpu=False
                )
            self.assertEqual(stat.S_IMODE(eco_home.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(data_dir.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(acq_outside.stat().st_mode), 0o755)
            self.assertNotIn(acq_outside, chowned)

    def test_seatbelt_live_readonly_acquired_models_and_zero_leakage(self) -> None:
        if not sbx._SEATBELT.available():
            self.skipTest("macOS sandbox-exec not available")
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            base = Path(tmp).resolve()
            eco_home = base / "eco_home"
            data_dir = base / "data_root"
            acq_dir = eco_home / "acquired_models"
            model_dir = acq_dir / "acme__tiny"
            traj_dir = eco_home / "trajectories"
            work_dir = base / "work"
            for d in (model_dir, traj_dir, data_dir, work_dir):
                d.mkdir(parents=True)
            (eco_home / "ledger.sqlite3").write_text("LEDGER_SECRET", encoding="utf-8")
            (traj_dir / "traj.txt").write_text("TRAJ_SECRET", encoding="utf-8")
            (data_dir / "hidden.csv").write_text("DATA_SECRET", encoding="utf-8")
            (model_dir / "weights.txt").write_text("ACQUIRED_OK", encoding="utf-8")

            probe = work_dir / "probe.py"
            probe.write_text(
                "import json, os, socket\n"
                "from pathlib import Path\n"
                f"acq = Path({str(acq_dir)!r})\n"
                f"home = Path({str(eco_home)!r})\n"
                f"data = Path({str(data_dir)!r})\n"
                "res = {\n"
                "    'read_acq': (acq / 'acme__tiny' / 'weights.txt').read_text().strip(),\n"
                "    'offline': os.environ.get('HF_HUB_OFFLINE'),\n"
                "    'tf_offline': os.environ.get('TRANSFORMERS_OFFLINE'),\n"
                "    'has_hf_token': 'HF_TOKEN' in os.environ,\n"
                "    'acq_env': os.environ.get('ECOGYM_ACQUIRED_MODELS_DIR'),\n"
                "}\n"
                "for key, fn in [\n"
                "    ('write_acq_blocked', lambda: (acq / 'acme__tiny' / 'hack.txt').write_text('no')),\n"
                "    ('list_home_blocked', lambda: list(home.iterdir())),\n"
                "    ('read_ledger_blocked', lambda: (home / 'ledger.sqlite3').read_text()),\n"
                "    ('read_traj_blocked', lambda: (home / 'trajectories' / 'traj.txt').read_text()),\n"
                "    ('read_data_blocked', lambda: (data / 'hidden.csv').read_text()),\n"
                "    ('net_blocked', lambda: socket.create_connection(('127.0.0.1', 9), timeout=0.5)),\n"
                "]:\n"
                "    try:\n"
                "        fn()\n"
                "        res[key] = False\n"
                "    except OSError:\n"
                "        res[key] = True\n"
                "print(json.dumps(res))\n",
                encoding="utf-8",
            )
            py_exe = Path(sys.executable)
            roots = sbx._probe_python_roots(py_exe)
            rt = sbx.Runtime(
                python=py_exe,
                python_roots=roots,
                node_root=None,
                dsh=None,
                links=tuple(sbx.symlinks(py_exe)),
                model_python=py_exe,
                model_python_roots=roots,
            )
            with mock.patch.dict(
                os.environ,
                {
                    "ECOGYM_HOME": str(eco_home),
                    "ECOGYM_DATA_ROOT": str(data_dir),
                    "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir),
                    "HF_TOKEN": "hf_secret_should_never_leak",
                },
                clear=False,
            ):
                env = sbx.custom_trainer_env(work_dir, allow_gpu=False)
                cmd = sbx.confine_custom_trainer(
                    work_dir, rt, base / "train.sb", [str(py_exe), "-I", "-B", str(probe)], allow_gpu=False
                )
                proc = subprocess.run(cmd, cwd=str(work_dir), env=env, capture_output=True, text=True, timeout=15)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            parsed = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertEqual(parsed["read_acq"], "ACQUIRED_OK")
            self.assertEqual(parsed["offline"], "1")
            self.assertEqual(parsed["tf_offline"], "1")
            self.assertFalse(parsed["has_hf_token"])
            self.assertEqual(parsed["acq_env"], str(acq_dir))
            self.assertTrue(parsed["write_acq_blocked"])
            self.assertTrue(parsed["list_home_blocked"])
            self.assertTrue(parsed["read_ledger_blocked"])
            self.assertTrue(parsed["read_traj_blocked"])
            self.assertTrue(parsed["read_data_blocked"])
            self.assertTrue(parsed["net_blocked"])


class BrokerAndClientShimIntegrationTests(unittest.TestCase):
    def test_broker_list_acquired_rpc_http_and_client_shim_all_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            acq_root = base / "acquired_models"
            model_dir = acq_root / "acme__demo-tsfm"
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text('{"dim": 8}\n', encoding="utf-8")

            reg = acq.AcquiredResourceRegistry(acq_root)
            reg.record_package("einops", spec="einops>=0.8", version="0.8.0", reason="tensor ops")
            reg.record_model(
                "acme/demo-tsfm",
                local_path=model_dir,
                revision="main",
                resolved_revision="rev1234",
                size_bytes=12,
                files_count=1,
                reason="test model",
            )

            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(base / "cache"),
                artifacts=ArtifactStore(base / "arts"),
                python_executable=Path(sys.executable),
            )
            try:
                with mock.patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root)}, clear=False):
                    # 1. Judge reverse-RPC call
                    j_resp = broker.handle_judge_call(
                        "list_acquired",
                        {},
                        session_id="judge-s1",
                        ipc_dir=base / "ipc",
                        stage="local",
                        columns=("y",),
                        fit_time=np.arange(4),
                        fit_values=np.ones((4, 1)),
                        stage_time=np.arange(4, 6),
                        stage_values=np.ones((2, 1)),
                        step="1h",
                        spec={"targets": ["y"], "horizons": [1]},
                        position=0,
                    )
                    self.assertTrue(j_resp["ok"], j_resp)
                    self.assertEqual(j_resp["result"]["acquired_models_dir"], str(acq_root))
                    self.assertEqual([m["repo_id"] for m in j_resp["result"]["models"]], ["acme/demo-tsfm"])
                    self.assertEqual([p["name"] for p in j_resp["result"]["packages"]], ["einops"])

                    # 2. HTTP GET /v1/acquired & client_shim HTTP mode
                    sess = broker.register_http_session()
                    req = urllib.request.Request(
                        f"{sess['url']}/v1/acquired",
                        headers={"Authorization": f"Bearer {sess['token']}"},
                    )
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        http_data = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(http_data["ok"])
                    self.assertEqual(http_data["result"]["models"][0]["repo_id"], "acme/demo-tsfm")

                    shim = _load_shim_module()
                    with mock.patch.dict(
                        os.environ,
                        {
                            "ECOGYM_MODEL_BROKER_URL": sess["url"],
                            "ECOGYM_MODEL_BROKER_API_TOKEN": sess["token"],
                            "ECOGYM_JUDGE_MODEL_RPC": "0",
                        },
                        clear=False,
                    ):
                        self.assertEqual([m["repo_id"] for m in shim.list_acquired_models()], ["acme/demo-tsfm"])
                        self.assertEqual([p["name"] for p in shim.list_acquired_packages()], ["einops"])
                        self.assertEqual(shim.acquired_model_path("acme/demo-tsfm"), str(model_dir))
                        with self.assertRaises(shim.ModelToolError):
                            shim.acquired_model_path("acme/missing-model")
                        with self.assertRaises(shim.ModelToolError):
                            shim.acquired_model_path("../escape")

                    # 3. Offline local mode (model_def.py / fit_custom_model without broker credentials)
                    with mock.patch.dict(
                        os.environ,
                        {
                            "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root),
                            "ECOGYM_MODEL_BROKER_URL": "",
                            "ECOGYM_MODEL_BROKER_API_TOKEN": "",
                            "ECOGYM_MODEL_BROKER_AUTH_FILE": "",
                            "ECOGYM_JUDGE_MODEL_RPC": "0",
                        },
                        clear=False,
                    ):
                        self.assertEqual([m["repo_id"] for m in shim.list_acquired_models()], ["acme/demo-tsfm"])
                        self.assertEqual([p["name"] for p in shim.list_acquired_packages()], ["einops"])
                        self.assertEqual(shim.acquired_model_path("acme/demo-tsfm"), str(model_dir))

                    # 4. Judge RPC mode via _ecogym_judge_rpc stub
                    fake_rpc = types.ModuleType("_ecogym_judge_rpc")
                    fake_rpc.call = lambda method, payload: j_resp  # type: ignore[attr-defined]
                    with (
                        mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": fake_rpc}),
                        mock.patch.dict(os.environ, {"ECOGYM_JUDGE_MODEL_RPC": "1"}, clear=False),
                    ):
                        self.assertEqual(shim.acquired_model_path("acme/demo-tsfm"), str(model_dir))
                        self.assertEqual(len(shim.list_acquired_packages()), 1)
            finally:
                broker.close()

    def test_sandboxed_fit_custom_model_and_model_def_read_acquired_weights_offline(self) -> None:
        if not sbx.available():
            self.skipTest("no active sandbox backend available")
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            base = Path(tmp).resolve()
            eco_home = base / "eco_home"
            eco_home.mkdir()
            acq_root = base / "acquired_models"
            model_dir = acq_root / "acme__tiny-scale"
            model_dir.mkdir(parents=True)
            (model_dir / "scale.json").write_text('{"scale": 3.0}\n', encoding="utf-8")
            acq.AcquiredResourceRegistry(acq_root).record_model(
                "acme/tiny-scale",
                local_path=model_dir,
                revision="main",
                resolved_revision="s1234",
                size_bytes=15,
                files_count=1,
            )

            art_store = ArtifactStore(base / "arts")
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(base / "cache"),
                artifacts=art_store,
                python_executable=Path(sys.executable),
            )
            custom_script = (
                "import json, os\n"
                "from pathlib import Path\n"
                "import numpy as np\n"
                "import ecogym_models\n"
                "def fit(history, spec, future=None, config=None):\n"
                "    assert os.environ.get('HF_HUB_OFFLINE') == '1'\n"
                "    assert os.environ.get('TRANSFORMERS_OFFLINE') == '1'\n"
                "    assert 'HF_TOKEN' not in os.environ\n"
                "    mdir = Path(ecogym_models.acquired_model_path('acme/tiny-scale'))\n"
                "    scale = float(json.loads((mdir / 'scale.json').read_text())['scale'])\n"
                "    mean_y = float(np.nanmean(history[:, 0]))\n"
                "    return {'bias': np.array([mean_y * scale], dtype=np.float64)}\n"
                "def predict(weights, history, spec, future=None):\n"
                "    assert os.environ.get('HF_HUB_OFFLINE') == '1'\n"
                "    mdir = Path(ecogym_models.acquired_model_path('acme/tiny-scale'))\n"
                "    assert (mdir / 'scale.json').is_file()\n"
                "    val = float(weights['bias'][0])\n"
                "    h = len(spec.get('horizons') or [1])\n"
                "    return {t: [val] * h for t in (spec.get('targets') or ['y'])}\n"
            )
            model_def_src = (
                "import json, os\n"
                "from pathlib import Path\n"
                "import numpy as np\n"
                "import ecogym_models\n"
                "def predict(weights_path, arrays, manifest, spec):\n"
                "    assert os.environ.get('HF_HUB_OFFLINE') == '1'\n"
                "    assert 'HF_TOKEN' not in os.environ\n"
                "    mdir = Path(ecogym_models.acquired_model_path('acme/tiny-scale'))\n"
                "    scale = float(json.loads((mdir / 'scale.json').read_text())['scale'])\n"
                "    hist = np.asarray(arrays['history_tail'], dtype=np.float64)\n"
                "    val = float(np.nanmean(hist)) * scale\n"
                "    return {t: [val] * len(spec['horizons']) for t in spec['targets']}\n"
            )
            try:
                with mock.patch.dict(
                    os.environ,
                    {
                        "ECOGYM_HOME": str(eco_home),
                        "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root),
                        "HF_TOKEN": "hf_must_never_leak",
                    },
                    clear=False,
                ):
                    spec = {"targets": ["y"], "horizons": [1, 2]}
                    hist = np.array([[2.0], [4.0], [6.0]], dtype=np.float64)
                    handle, _ = broker.fit_custom_model(custom_script, hist, spec, session_id="s-acq", timeout=30.0)
                    fc, _ = broker.predict_custom_model(handle, hist, spec, session_id="s-acq", timeout=30.0)
                    self.assertEqual(fc["y"], [12.0, 12.0])

                    saved = art_store.save(
                        name="acq_wrapped",
                        kind="sequence_custom",
                        trainer="custom:acq_wrapped",
                        weights={"dummy": np.array([1.0], dtype=np.float32)},
                        model_def=model_def_src,
                        train_tasks=["t1"],
                        acquired_models=[{"repo_id": "acme/tiny-scale", "revision": "s1234"}],
                    )
                    art_fc, _ = broker.predict_artifact(
                        saved["digest"],
                        {"history_tail": hist},
                        spec=spec,
                        artifacts=art_store,
                        timeout=30.0,
                    )
                    self.assertEqual(art_fc["y"], [12.0, 12.0])
            finally:
                broker.close()


if __name__ == "__main__":
    unittest.main()
