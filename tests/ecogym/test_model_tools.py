"""Comprehensive tests for ecogym.episodes.models (Phase 1+2+3 core engine)."""

from __future__ import annotations

import dataclasses
import importlib.util
import io
import json
import os
import sys
import tarfile
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import numpy as np

from ecogym.episodes.models import (
    ALL_MODEL_TOOLS,
    ALLOWED_WEIGHT_SUFFIXES,
    ARTIFACT_SCHEMA,
    BROKER_TOKEN_ENV,
    BROKER_URL_ENV,
    INLINE_IPC_MAX_BYTES,
    IPC_DIRNAME,
    JUDGE_IPC_DIR_ENV,
    JUDGE_RPC_ENV,
    MAX_STAGE_STANDALONE,
    MODEL_CATALOG,
    MODEL_PROFILE_OPTIONAL_PACKAGES,
    MODEL_PROFILES,
    MODEL_TOOLS_MANIFEST_SCHEMA,
    TRAINER_CATALOG,
    ArtifactError,
    ArtifactStore,
    ModelBroker,
    ModelCache,
    ModelToolsConfig,
    ModelToolsContext,
    _safe_rmtree_child,
    artifact_store_root,
    bundle_harness_with_artifacts,
    canonical_model_tools_conditions,
    check_model_tool,
    extract_model_tools_families,
    generate_client_shim_source,
    get_artifact,
    get_model_broker,
    import_harness_bundle,
    install_judge_shim,
    install_pyshim,
    invalidate_capability_cache,
    list_artifacts,
    load_safetensors,
    model_cache_root,
    model_runtime_optional_packages,
    model_runtime_packages,
    model_tools_digest,
    parse_id_tuple,
    probe_capabilities,
    resolve_model_python,
    save_artifact,
    save_safetensors,
    scan_harness_model_tools,
    setup_model_runtime,
    shutdown_model_broker,
    validate_model_tools_config,
    validate_model_tools_manifest,
    verify_artifact,
    verify_cross_batch_independence,
)
from ecogym.harness import AgentOptions, Harness, write_meta
from ecogym.harness import store as store_harness


def _make_sample_harness(root: Path, *, manifest: dict | None = None, predictor_code: str | None = None) -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    write_meta(root, name="test-harness", parent="", author="test", summary="unit test harness", agent=AgentOptions())
    (root / "instructions.md").write_text("# Instructions\nFollow causal protocol.\n", encoding="utf-8")
    tpl = root / "template"
    tpl.mkdir(exist_ok=True)
    code = predictor_code or (
        "class Predictor:\n"
        "    def __init__(self, spec): self.spec = spec\n"
        "    def fit(self, df): pass\n"
        "    def forecast(self, df): return {t: [0.0]*len(self.spec['horizons']) for t in self.spec['targets']}\n"
    )
    (tpl / "predictor.py").write_text(code, encoding="utf-8")
    if manifest is not None:
        (tpl / "model_tools.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return Harness.load(root)


def _load_module_from_path(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ConfigTests(unittest.TestCase):
    def test_defaults_and_mode_a_byte_compatibility(self) -> None:
        cfg = ModelToolsConfig()
        self.assertFalse(cfg.model_tools_enabled)
        self.assertFalse(cfg.model_pretrained_enabled)
        self.assertTrue(cfg.model_training_enabled)
        self.assertEqual(cfg.enabled_models, ())
        self.assertEqual(cfg.model_device, "auto")
        self.assertEqual(cfg.model_train_seconds, 300.0)
        self.assertEqual(cfg.model_max_trains_per_gen, 4)

        self.assertIsNone(canonical_model_tools_conditions(cfg))
        self.assertIsNone(canonical_model_tools_conditions({"model_tools_enabled": False}))
        self.assertEqual(model_tools_digest(cfg), "")
        self.assertIsNone(ModelToolsContext.from_config(cfg))

    def test_parse_id_tuple(self) -> None:
        self.assertEqual(parse_id_tuple(None), ())
        self.assertEqual(parse_id_tuple(""), ())
        self.assertEqual(parse_id_tuple("chronos3_cov, tabicl_v2, chronos3_cov"), ("chronos3_cov", "tabicl_v2"))
        self.assertEqual(parse_id_tuple(["lightgbm", "catboost", "lightgbm"]), ("lightgbm", "catboost"))
        with self.assertRaises(ValueError):
            parse_id_tuple([123])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            parse_id_tuple("bad id with/slash")

    def test_canonical_conditions_and_digest_mode_b(self) -> None:
        cfg1 = ModelToolsConfig(
            model_tools_enabled=True,
            model_pretrained_enabled=True,
            enabled_models=("tabicl_v2", "chronos3_cov"),
            model_device="CPU",
        )
        cfg2 = ModelToolsConfig(
            model_tools_enabled=True,
            model_pretrained_enabled=True,
            enabled_models=("chronos3_cov", "tabicl_v2"),
            model_device="cpu",
        )
        cond1 = canonical_model_tools_conditions(cfg1)
        cond2 = canonical_model_tools_conditions(cfg2)
        self.assertEqual(cond1, cond2)
        self.assertIsNotNone(cond1)
        assert cond1 is not None
        self.assertEqual(cond1["enabled_models"], ["chronos3_cov", "tabicl_v2"])
        self.assertEqual(canonical_model_tools_conditions(cond1), cond1)
        self.assertEqual(model_tools_digest(cfg1), model_tools_digest(cfg2))
        self.assertEqual(len(model_tools_digest(cfg1)), 64)

    def test_validate_config_rejects_invalid(self) -> None:
        validate_model_tools_config(ModelToolsConfig())
        validate_model_tools_config(
            ModelToolsConfig(
                model_tools_enabled=True, model_pretrained_enabled=False, model_training_enabled=True
            )
        )
        with self.assertRaises(ValueError):
            validate_model_tools_config(ModelToolsConfig(model_device="tpu"))
        with self.assertRaises(ValueError):
            validate_model_tools_config(ModelToolsConfig(model_train_seconds=0.0))
        with self.assertRaises(ValueError):
            validate_model_tools_config(ModelToolsConfig(model_train_seconds=float("nan")))
        with self.assertRaises(ValueError):
            validate_model_tools_config(ModelToolsConfig(model_max_trains_per_gen=-1))
        with self.assertRaises(ValueError):
            validate_model_tools_config({"model_max_trains_per_gen": True})
        with self.assertRaises(ValueError):
            validate_model_tools_config(
                ModelToolsConfig(model_tools_enabled=True, model_pretrained_enabled=False, model_training_enabled=False)
            )

    def test_context_budget_and_allowlist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                model_training_enabled=True,
                enabled_models=("chronos3_cov", "builtin_ridge_mlp"),
                model_max_trains_per_gen=2,
            )
            ctx = ModelToolsContext.from_config(
                cfg,
                run_id="evo:test",
                generation=1,
                cache=ModelCache(Path(tmp) / "cache"),
                artifacts=ArtifactStore(Path(tmp) / "arts"),
            )
            assert ctx is not None
            self.assertTrue(ctx.enabled)
            self.assertTrue(ctx.is_model_allowed("chronos3_cov"))
            self.assertTrue(ctx.is_model_allowed("builtin_ridge_mlp"))
            self.assertFalse(ctx.is_model_allowed("lightgbm"))
            self.assertEqual(ctx.consume_train_budget(), 1)
            self.assertEqual(ctx.consume_train_budget(), 0)
            with self.assertRaises(ValueError):
                ctx.consume_train_budget()
            # Regression: copying/constructing with train_budget_remaining=0 must NOT silently restore budget
            exhausted_copy = dataclasses.replace(ctx)
            self.assertEqual(exhausted_copy.train_budget_remaining, 0)
            with self.assertRaises(ValueError):
                exhausted_copy.consume_train_budget()
            explicit_zero = ModelToolsContext(config=cfg, train_budget_remaining=0)
            self.assertEqual(explicit_zero.train_budget_remaining, 0)
            ctx.reset_generation(2)
            self.assertEqual(ctx.generation, 2)
            self.assertEqual(ctx.train_budget_remaining, 2)


class CatalogTests(unittest.TestCase):
    def test_catalog_completeness(self) -> None:
        expected_pretrained = {
            "chronos2_univar", "chronos2_cov", "chronos3_univar", "chronos3_cov",
            "timesfm25", "tirex2", "tabicl_v2", "tabpfn_v2", "tabpfn_25",
        }
        expected_trainers = {
            "lightgbm", "xgboost", "catboost", "tabm", "realmlp",
            "patchtst_revin", "dlinear_revin", "itransformer_revin", "timexer_revin",
            "mirnn_masked", "nsm_ude_pulse", "chronos_lora", "builtin_ridge_mlp",
        }
        self.assertTrue(expected_pretrained.issubset(set(MODEL_CATALOG)))
        self.assertTrue(expected_trainers.issubset(set(TRAINER_CATALOG)))
        self.assertEqual(set(ALL_MODEL_TOOLS), set(MODEL_CATALOG) | set(TRAINER_CATALOG))
        self.assertEqual(set(MODEL_PROFILES), {"core", "gbdt", "tsfm", "tabfm", "all"})
        self.assertIn("torch", model_runtime_packages("core"))
        with self.assertRaises(ValueError):
            model_runtime_packages("nonexistent")

    def test_probe_and_check_without_model_python(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                "ECOGYM_HOME": tmp,
                "ECOGYM_MODEL_RUNTIME_PYTHON": str(Path(tmp) / "missing-python"),
                "ECOGYM_MODEL_ARTIFACT_DIR": str(Path(tmp) / "arts"),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                invalidate_capability_cache()
                self.assertIsNone(resolve_model_python())
                caps = probe_capabilities(refresh=True)
                self.assertFalse(caps["model_runtime_ready"])
                self.assertIsNone(caps["model_python"])
                self.assertEqual(caps["artifact_count"], 0)
                self.assertEqual(caps["models"]["builtin_ridge_mlp"]["status"], "ready")
                self.assertEqual(caps["models"]["chronos3_cov"]["status"], "missing_dep")
                self.assertEqual(len(caps["groups"]), 4)

                chk_builtin = check_model_tool("builtin_ridge_mlp", use_cache=False)
                self.assertTrue(chk_builtin["ok"], chk_builtin)
                self.assertEqual(chk_builtin["status"], "ready")
                chk_cached = check_model_tool("builtin_ridge_mlp", use_cache=True)
                self.assertTrue(chk_cached["cached"])

                chk_missing = check_model_tool("chronos3_cov", use_cache=False)
                self.assertFalse(chk_missing["ok"])
                self.assertEqual(chk_missing["status"], "missing_dep")

                chk_unknown = check_model_tool("does_not_exist", use_cache=False)
                self.assertFalse(chk_unknown["ok"])
                self.assertEqual(chk_unknown["status"], "unknown")

        heavy = {"torch", "chronos", "lightgbm", "catboost", "xgboost", "tabicl", "tabpfn", "timesfm", "tirex2"}
        self.assertEqual(heavy & set(sys.modules), set())

    def test_chronos_lora_marked_unsupported_everywhere_and_never_ready(self) -> None:
        from ecogym.episodes.models import catalog as catalog_mod
        from ecogym.episodes.models import worker_main

        spec = ALL_MODEL_TOOLS["chronos_lora"]
        self.assertFalse(spec.supported)
        self.assertTrue(spec.unsupported_reason)

        # Even when a fake model-python reports torch + chronos + peft installed, chronos_lora stays unsupported
        with tempfile.TemporaryDirectory() as tmp:
            fake_py = Path(tmp) / "python"
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_py.chmod(0o755)
            probe_out = json.dumps({
                "present": {
                    "numpy": True, "torch": True, "chronos": True, "peft": True,
                    "lightgbm": True, "xgboost": True, "catboost": True,
                },
                "hardware": {
                    "cuda_available": True, "cuda_device_name": "NVIDIA L4", "vram_gb": 24.0,
                    "mps_available": False, "cpu_count": 8, "torch_version": "2.6.0",
                    "chronos_version": "3.0.0",
                },
                "cached_repos": {"amazon/chronos-2": True, "amazon/chronos-3-small": True},
                "has_hf_token": True,
            })
            fake_proc = mock.MagicMock(returncode=0, stdout=probe_out, stderr="")
            with (
                mock.patch.object(catalog_mod, "resolve_model_python", return_value=fake_py),
                mock.patch.object(catalog_mod.subprocess, "run", return_value=fake_proc),
            ):
                invalidate_capability_cache()
                caps = probe_capabilities(refresh=True)
                self.assertEqual(caps["models"]["chronos_lora"]["status"], "unsupported")
                self.assertFalse(caps["models"]["chronos_lora"]["supported"])
                self.assertNotIn("chronos_lora", caps["ready_models"])
                self.assertIn("chronos3_cov", caps["ready_models"])

                # check_model_tool returns ok=False, status="unsupported" without running worker
                with mock.patch.object(catalog_mod, "_run_worker_smoke") as mock_smoke:
                    chk = check_model_tool("chronos_lora", use_cache=False)
                mock_smoke.assert_not_called()
                self.assertFalse(chk["ok"])
                self.assertEqual(chk["status"], "unsupported")

        # Worker smoke probe and sequence/standalone entrypoints reject chronos_lora honestly
        w_chk = worker_main._run_smoke_probe("chronos_lora", "cpu")
        self.assertFalse(w_chk["ok"])
        self.assertEqual(w_chk["status"], "unsupported")
        with self.assertRaises(NotImplementedError):
            worker_main._fit_sequence_estimator(
                "chronos_lora", np.zeros((32, 2)), {"targets": ["t0"], "horizons": [1]},
                device="cpu", config={}, seed=0,
            )
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(NotImplementedError):
            worker_main._save_standalone_artifact(
                "chronos_lora", "sequence_forecaster", {"history": np.zeros((32, 2))}, Path(tmp),
                device="cpu", config={}, seed=0, spec={"targets": ["t0"], "horizons": [1]},
            )

        # Config validation, context allowlist, broker, and manifest validation reject chronos_lora
        with self.assertRaisesRegex(ValueError, "unsupported"):
            validate_model_tools_config(
                ModelToolsConfig(model_tools_enabled=True, enabled_models=("chronos_lora",))
            )
        ctx = ModelToolsContext.from_config(ModelToolsConfig(model_tools_enabled=True))
        assert ctx is not None
        self.assertNotIn("chronos_lora", ctx.allowed_models)
        self.assertFalse(ctx.is_model_allowed("chronos_lora"))
        forced_ctx = ModelToolsContext(
            config=ModelToolsConfig(model_tools_enabled=True),
            allowed_models=("chronos_lora",),
        )
        self.assertFalse(forced_ctx.is_model_allowed("chronos_lora"))

        with self.assertRaisesRegex(ValueError, "not yet implemented|not supported"):
            ModelBroker._validate_model_interface("chronos_lora", "fit_sequence")
        with tempfile.TemporaryDirectory() as tmp:
            broker = ModelBroker(cache=ModelCache(Path(tmp) / "c"), artifacts=ArtifactStore(Path(tmp) / "a"))
            with self.assertRaisesRegex(ValueError, "not yet implemented|not supported"):
                broker.train_standalone(
                    name="lora_test", kind="sequence_forecaster", trainer="chronos_lora",
                    train_data={"history": np.zeros((32, 2))},
                )
            avail = broker.handle_judge_call(
                "list_available",
                {},
                session_id="test_sess",
                ipc_dir=Path(tmp) / "ipc",
                stage="local",
                columns=["t0"],
                fit_time=np.arange(10),
                fit_values=np.zeros((10, 1)),
                stage_time=np.arange(10, 12),
                stage_values=np.zeros((2, 1)),
                step="1h",
                spec={"targets": ["t0"], "horizons": [1]},
                position=None,
            )
            self.assertNotIn("chronos_lora", avail["result"]["allowed_models"])

        problems = validate_model_tools_manifest({
            "schema": MODEL_TOOLS_MANIFEST_SCHEMA,
            "trainers": [{"alias": "tr_lora", "model_id": "chronos_lora"}],
        })
        self.assertTrue(any("chronos_lora" in p and "not supported" in p for p in problems), problems)

    def test_check_model_tool_does_not_cache_failures(self) -> None:
        from ecogym.episodes.models import catalog as catalog_mod

        with tempfile.TemporaryDirectory() as tmp:
            fake_py = Path(tmp) / "python"
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_py.chmod(0o755)
            responses = [
                {"ok": False, "model_id": "lightgbm", "name": "LightGBM", "status": "error", "device": "cpu",
                 "elapsed_ms": 10, "detail": "", "error": "transient error", "cached": False, "checked_at": "t1"},
                {"ok": True, "model_id": "lightgbm", "name": "LightGBM", "status": "ready", "device": "cpu",
                 "elapsed_ms": 15, "detail": "ok", "error": None, "cached": False, "checked_at": "t2"},
            ]
            with (
                mock.patch.object(catalog_mod, "resolve_model_python", return_value=fake_py),
                mock.patch.object(catalog_mod, "_run_worker_smoke", side_effect=responses) as mock_smoke,
            ):
                invalidate_capability_cache()
                r1 = check_model_tool("lightgbm", device="cpu", use_cache=True)
                self.assertFalse(r1["ok"])
                r2 = check_model_tool("lightgbm", device="cpu", use_cache=True)
                self.assertTrue(r2["ok"])
                self.assertFalse(r2["cached"])
                r3 = check_model_tool("lightgbm", device="cpu", use_cache=True)
                self.assertTrue(r3["ok"])
                self.assertTrue(r3["cached"])
                self.assertEqual(mock_smoke.call_count, 2)

    def test_setup_model_runtime_profiles_optional_packages_and_chronos3_prefetch(self) -> None:
        import subprocess

        from ecogym.episodes.models import catalog as catalog_mod

        self.assertIn("chronos-forecasting>=2.2", MODEL_PROFILES["tsfm"])
        self.assertIn("chronos-forecasting>=2.2", MODEL_PROFILES["all"])
        self.assertIn("huggingface_hub", MODEL_PROFILES["tabfm"])
        self.assertNotIn("peft", MODEL_PROFILES["all"])
        self.assertEqual(MODEL_PROFILE_OPTIONAL_PACKAGES["tsfm"], ("timesfm[torch]", "tirex-2"))
        self.assertEqual(model_runtime_optional_packages("tsfm"), ("timesfm[torch]", "tirex-2"))
        self.assertEqual(model_runtime_optional_packages("all"), ("timesfm[torch]", "tirex-2"))
        self.assertEqual(model_runtime_optional_packages("core"), ())
        with self.assertRaises(ValueError):
            model_runtime_optional_packages("nonexistent")

        # Test setup_model_runtime with uppercase/whitespace profile, partial optional failure,
        # Chronos-3.x prefetch, and non-fatal snapshot_download timeout
        with tempfile.TemporaryDirectory() as tmp:
            fake_py = Path(tmp) / "venv" / "bin" / "python"
            fake_py.parent.mkdir(parents=True)
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            calls: list[list[str]] = []

            def fake_run(cmd, *args, **kwargs):
                del args, kwargs
                calls.append(list(cmd))
                if cmd[-1] == "tirex-2":
                    return mock.MagicMock(returncode=1, stdout="", stderr="no CUDA wheel")
                if cmd[-1] == "timesfm[torch]":
                    return mock.MagicMock(returncode=0, stdout="", stderr="")
                if len(cmd) >= 3 and cmd[1] == "-c" and "snapshot_download" in cmd[2]:
                    if "timesfm-2.5" in cmd[2]:
                        raise subprocess.TimeoutExpired(cmd=cmd, timeout=600)
                    return mock.MagicMock(returncode=0, stdout="", stderr="")
                return mock.MagicMock(returncode=0, stdout="", stderr="")

            tsfm_state_v3 = {
                "chronos_version": "3.0.1",
                "timesfm": True,
                "tirex2": False,
                "cuda_available": False,
            }
            with (
                mock.patch.object(catalog_mod.shutil, "which", return_value="/usr/bin/uv"),
                mock.patch.object(catalog_mod.subprocess, "run", side_effect=fake_run),
                mock.patch.object(catalog_mod, "_probe_installed_tsfm_state", return_value=tsfm_state_v3),
            ):
                res = setup_model_runtime(profile=" TSFM ", prefetch_weights=True, python=fake_py)

            self.assertEqual(res["profile"], "tsfm")
            self.assertEqual(res["optional_packages"], ["timesfm[torch]", "tirex-2"])
            self.assertEqual(res["optional_installed"], ["timesfm[torch]"])
            self.assertIn("tirex-2", res["optional_errors"])
            self.assertEqual(res["prefetched"], ["amazon/chronos-2", "amazon/chronos-3-small"])
            self.assertIn("google/timesfm-2.5-200m-pytorch", res["prefetch_errors"])
            self.assertNotIn("NX-AI/TiRex-2", res["prefetched"])
            self.assertNotIn("NX-AI/TiRex-2", res["prefetch_errors"])

            # With chronos-forecasting 2.2.0 only -> prefetches amazon/chronos-2, NOT chronos-3-small
            tsfm_state_v2 = {
                "chronos_version": "2.2.0",
                "timesfm": False,
                "tirex2": False,
                "cuda_available": False,
            }
            with (
                mock.patch.object(catalog_mod.shutil, "which", return_value="/usr/bin/uv"),
                mock.patch.object(catalog_mod.subprocess, "run", side_effect=fake_run),
                mock.patch.object(catalog_mod, "_probe_installed_tsfm_state", return_value=tsfm_state_v2),
            ):
                res2 = setup_model_runtime(profile="tsfm", prefetch_weights=True, python=fake_py)
            self.assertIn("amazon/chronos-2", res2["prefetched"])
            self.assertNotIn("amazon/chronos-3-small", res2["prefetched"])

    def test_host_fallback_hardware_labels_and_version_and_cuda_only_probing(self) -> None:
        from ecogym.episodes.models import catalog as catalog_mod

        # Apple Silicon fallback label clearly notes MPS requires PyTorch when torch_version is None
        with (
            mock.patch.object(catalog_mod.sys, "platform", "darwin"),
            mock.patch.object(catalog_mod.platform, "machine", return_value="arm64"),
            mock.patch.object(catalog_mod.shutil, "which", return_value=None),
        ):
            hw_auto = catalog_mod._host_fallback_hardware("auto")
            self.assertIsNone(hw_auto["torch_version"])
            self.assertEqual(hw_auto["effective_device"], "mps")
            self.assertIn("MPS requires PyTorch", hw_auto["label"])

            hw_cpu = catalog_mod._host_fallback_hardware("cpu")
            self.assertEqual(hw_cpu["effective_device"], "cpu")
            self.assertTrue(hw_cpu["label"].startswith("CPU ("), hw_cpu["label"])

        # NVIDIA host fallback label clearly notes PyTorch is not installed
        smi_proc = mock.MagicMock(returncode=0, stdout="NVIDIA L4, 24576\n", stderr="")
        with (
            mock.patch.object(catalog_mod.sys, "platform", "linux"),
            mock.patch.object(catalog_mod.platform, "machine", return_value="x86_64"),
            mock.patch.object(catalog_mod.shutil, "which", return_value="/usr/bin/nvidia-smi"),
            mock.patch.object(catalog_mod.subprocess, "run", return_value=smi_proc),
        ):
            hw_cuda = catalog_mod._host_fallback_hardware("auto")
            self.assertIsNone(hw_cuda["torch_version"])
            self.assertEqual(hw_cuda["effective_device"], "cuda")
            self.assertIn("NVIDIA L4", hw_cuda["label"])
            self.assertIn("PyTorch not installed", hw_cuda["label"])

            hw_cuda_cpu = catalog_mod._host_fallback_hardware("cpu")
            self.assertEqual(hw_cuda_cpu["effective_device"], "cpu")
            self.assertTrue(hw_cuda_cpu["label"].startswith("CPU ("), hw_cuda_cpu["label"])

        # Non-CUDA fresh machine marks tirex2 cuda_only and chronos_lora unsupported
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                "ECOGYM_HOME": tmp,
                "ECOGYM_MODEL_RUNTIME_PYTHON": str(Path(tmp) / "missing-python"),
                "ECOGYM_MODEL_ARTIFACT_DIR": str(Path(tmp) / "arts"),
            }
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(catalog_mod.shutil, "which", return_value=None),
            ):
                invalidate_capability_cache()
                caps = probe_capabilities(refresh=True)
                self.assertEqual(caps["models"]["tirex2"]["status"], "cuda_only")
                self.assertEqual(caps["models"]["chronos_lora"]["status"], "unsupported")
                self.assertEqual(caps["ready_models"], ["builtin_ridge_mlp"])

        # Installed chronos-forecasting 1.x, 2.1.x, or pre-release 2rc1 marks chronos2_* and chronos3_* missing_dep
        self.assertEqual(catalog_mod._parse_version_tuple("2.1.0"), (2, 1))
        self.assertEqual(catalog_mod._parse_version_tuple("2.2.0"), (2, 2))
        self.assertEqual(catalog_mod._parse_version_tuple("2rc1"), (2, 0))
        self.assertEqual(catalog_mod._parse_version_tuple("3.0.0rc1"), (3, 0))
        with tempfile.TemporaryDirectory() as tmp:
            fake_py = Path(tmp) / "python"
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_py.chmod(0o755)
            for old_ver in ("1.5.2", "2.1.0", "2rc1"):
                probe_out = json.dumps({
                    "present": {"numpy": True, "torch": True, "chronos": True, "tirex2": True, "lightgbm": True},
                    "hardware": {
                        "cuda_available": True, "cuda_device_name": "NVIDIA L4", "vram_gb": 24.0,
                        "mps_available": False, "cpu_count": 4, "torch_version": "2.6.0",
                        "chronos_version": old_ver,
                    },
                    "cached_repos": {
                        "amazon/chronos-2": True, "amazon/chronos-3-small": True, "NX-AI/TiRex-2": True,
                    },
                    "has_hf_token": False,
                })
                fake_proc = mock.MagicMock(returncode=0, stdout=probe_out, stderr="")
                with (
                    mock.patch.object(catalog_mod, "resolve_model_python", return_value=fake_py),
                    mock.patch.object(catalog_mod.subprocess, "run", return_value=fake_proc),
                ):
                    invalidate_capability_cache()
                    caps = probe_capabilities(device="auto", refresh=True)
                    self.assertEqual(caps["models"]["chronos2_cov"]["status"], "missing_dep", old_ver)
                    self.assertEqual(caps["models"]["chronos3_cov"]["status"], "missing_dep", old_ver)
                    self.assertEqual(caps["models"]["lightgbm"]["device"], "cpu")
                    self.assertIsNone(caps["models"]["chronos_lora"]["device"])
                    # Cached result must be mutation-safe (deep copy)
                    caps["models"]["lightgbm"]["status"] = "mutated"
                    caps_cached = probe_capabilities(device="auto", refresh=False)
                    self.assertEqual(caps_cached["models"]["lightgbm"]["status"], "ready")

                    # Requesting device="cpu" on a CUDA host must mark tirex2 cuda_only and exclude from ready_models
                    caps_cpu = probe_capabilities(device="cpu", refresh=True)
                    self.assertEqual(caps_cpu["models"]["tirex2"]["status"], "cuda_only")
                    self.assertIsNone(caps_cpu["models"]["tirex2"]["device"])
                    self.assertNotIn("tirex2", caps_cpu["ready_models"])

        # check_model_tool("tirex2") returns cuda_only on cpu/mps or non-CUDA fresh host
        with (
            mock.patch.object(catalog_mod, "resolve_model_python", return_value=None),
            mock.patch.object(catalog_mod.shutil, "which", return_value=None),
        ):
            chk_tx_cpu = check_model_tool("tirex2", device="cpu", use_cache=False)
            self.assertFalse(chk_tx_cpu["ok"])
            self.assertEqual(chk_tx_cpu["status"], "cuda_only")
            chk_tx_auto = check_model_tool("tirex2", device="auto", use_cache=False)
            self.assertFalse(chk_tx_auto["ok"])
            self.assertEqual(chk_tx_auto["status"], "cuda_only")

    def test_worker_smoke_probe_per_model_configs_and_tirex2_cuda_only(self) -> None:
        from ecogym.episodes.models import worker_main

        # Strict CatBoostRegressor rejects unknown kwargs like 'epochs' -> smoke must pass iterations=10 only
        cb_init_kwargs: list[dict] = []

        class _StrictCatBoost:
            def __init__(
                self, *, iterations=300, learning_rate=0.05, depth=6, random_seed=0, verbose=0, thread_count=1
            ) -> None:
                cb_init_kwargs.append({"iterations": iterations, "depth": depth})

            def fit(self, x, y):
                del x, y
                return self

            def predict(self, x):
                return np.zeros(len(x), dtype=np.float64)

        lgb_init_kwargs: list[dict] = []

        class _StrictLGBM:
            def __init__(
                self, *, n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=0, verbosity=-1, n_jobs=1
            ) -> None:
                lgb_init_kwargs.append({"n_estimators": n_estimators})

            def fit(self, x, y):
                del x, y
                return self

            def predict(self, x):
                return np.zeros(len(x), dtype=np.float64)

        with mock.patch.dict(
            sys.modules,
            {
                "catboost": types.SimpleNamespace(CatBoostRegressor=_StrictCatBoost),
                "lightgbm": types.SimpleNamespace(LGBMRegressor=_StrictLGBM),
            },
        ):
            res_cb = worker_main._run_smoke_probe("catboost", "cpu")
            res_lgb = worker_main._run_smoke_probe("lightgbm", "cpu")
        self.assertTrue(res_cb["ok"], res_cb)
        self.assertEqual(res_cb["device"], "cpu")
        self.assertEqual(cb_init_kwargs[0]["iterations"], 10)
        self.assertTrue(res_lgb["ok"], res_lgb)
        self.assertEqual(res_lgb["device"], "cpu")
        self.assertEqual(lgb_init_kwargs[0]["n_estimators"], 10)

        # TiRex-2 smoke probe on non-CUDA device reports cuda_only honestly
        res_tx = worker_main._run_smoke_probe("tirex2", "cpu")
        self.assertFalse(res_tx["ok"])
        self.assertEqual(res_tx["status"], "cuda_only")

    def test_pytorch_tabm_filters_nonfinite_targets(self) -> None:
        from ecogym.episodes.models import worker_main

        x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float64)
        y_bad = np.array([np.nan, np.inf, np.nan], dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "at least 2 finite"):
            worker_main._fit_pytorch_tabm(x, y_bad, device="cpu", seed=0, config={"epochs": 1})

    def test_tabpfn_v2_catalog_probe_worker_and_cpu_fallback(self) -> None:
        from ecogym.episodes.models import catalog as catalog_mod
        from ecogym.episodes.models import worker_main

        spec = MODEL_CATALOG["tabpfn_v2"]
        self.assertEqual(spec.id, "tabpfn_v2")
        self.assertEqual(spec.name, "TabPFNv2")
        self.assertEqual(spec.category, "pretrained")
        self.assertEqual(spec.group, "tabfm")
        self.assertEqual(spec.interface, "tabular")
        self.assertEqual(spec.family, "tabfm_foundation")
        self.assertFalse(spec.gated)
        self.assertEqual(spec.requires_packages, ("torch", "tabpfn"))
        self.assertIn("Apache-2.0", spec.description)
        self.assertIn("NaN", spec.description)

        # Without HF_TOKEN, tabpfn_v2 is ready while tabpfn_25 stays gated
        with tempfile.TemporaryDirectory() as tmp:
            fake_py = Path(tmp) / "python"
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_py.chmod(0o755)
            probe_out = json.dumps({
                "present": {"numpy": True, "torch": True, "tabpfn": True},
                "hardware": {
                    "cuda_available": True, "cuda_device_name": "Tesla T4",
                    "cuda_sm_major": 7, "cuda_sm_minor": 5, "vram_gb": 15.0,
                    "mps_available": False, "cpu_count": 4, "torch_version": "2.6.0",
                },
                "cached_repos": {},
                "has_hf_token": False,
            })
            fake_proc = mock.MagicMock(returncode=0, stdout=probe_out, stderr="")
            with (
                mock.patch.object(catalog_mod, "resolve_model_python", return_value=fake_py),
                mock.patch.object(catalog_mod.subprocess, "run", return_value=fake_proc),
            ):
                invalidate_capability_cache()
                caps = probe_capabilities(device="auto", refresh=True)
                self.assertEqual(caps["models"]["tabpfn_v2"]["status"], "ready")
                self.assertIn("tabpfn_v2", caps["ready_models"])
                self.assertEqual(caps["models"]["tabpfn_25"]["status"], "gated")
                self.assertNotIn("tabpfn_25", caps["ready_models"])

        # Worker dispatch calls TabPFNRegressor.create_default_for_version(ModelVersion.V2, ...),
        # safely filters extra kwargs, and falls back to CPU when CUDA raises
        calls: list[dict] = []

        class _FakeModelVersion:
            V2 = "v2_sentinel"

        class _FakeTabPFNRegressor:
            def __init__(self, *, device: str = "cpu", random_state: int = 0, n_estimators: int = 8) -> None:
                self.device = device
                self.random_state = random_state
                self.n_estimators = n_estimators
                self._mean = 0.0

            @classmethod
            def create_default_for_version(cls, version, **overrides):
                calls.append({"version": version, **overrides})
                if overrides.get("device") == "cuda":
                    raise RuntimeError("simulated CUDA init failure")
                return cls(**overrides)

            def fit(self, x, y):
                del x
                self._mean = float(np.nanmean(y)) + 0.01 * float(self.random_state)
                return self

            def predict(self, x):
                return np.full(len(x), self._mean, dtype=np.float32)

        fake_tabpfn_mod = types.SimpleNamespace(TabPFNRegressor=_FakeTabPFNRegressor)
        fake_const_mod = types.SimpleNamespace(ModelVersion=_FakeModelVersion)

        rng = np.random.default_rng(123)
        x_tr = rng.normal(size=(16, 4))
        x_tr[0, 1] = np.nan
        y_2d = np.column_stack([x_tr[:, 0], x_tr[:, 2] * 2.0])

        with mock.patch.dict(
            sys.modules,
            {"tabpfn": fake_tabpfn_mod, "tabpfn.constants": fake_const_mod},
        ):
            entry = worker_main._fit_tabular_estimator(
                "tabpfn_v2",
                x_tr,
                y_2d,
                device="cuda",
                config={"n_estimators": 4, "unsupported_extra_kw": 999},
                seed=7,
            )
            self.assertEqual(entry["kind"], "sk_multi")
            self.assertEqual(entry["dtype"], "float32")
            self.assertFalse(entry["was_1d"])
            self.assertEqual(entry["backend"], "tabpfn_v2:cpu")
            self.assertEqual(len(entry["models"]), 2)
            # First column tried cuda then fell back to cpu; unknown kwarg was filtered out
            self.assertEqual(calls[0]["version"], "v2_sentinel")
            self.assertEqual(calls[0]["device"], "cuda")
            self.assertEqual(calls[0]["random_state"], 7)
            self.assertEqual(calls[0]["n_estimators"], 4)
            self.assertNotIn("unsupported_extra_kw", calls[0])
            self.assertEqual(calls[1]["device"], "cpu")

            preds = worker_main._predict_tabular_entry(entry, x_tr[:3])
            self.assertEqual(preds.shape, (3, 2))
            self.assertTrue(np.all(np.isfinite(preds)))

            # Smoke probe passes for tabpfn_v2
            smoke = worker_main._run_smoke_probe("tabpfn_v2", "cpu")
            self.assertTrue(smoke["ok"], smoke)
            self.assertEqual(smoke["status"], "ready")
            self.assertIn("tabpfn_v2", smoke["detail"])

    def test_tirex2_min_cuda_sm_t4_rejection_l4_acceptance_and_prefetch_skip(self) -> None:
        from ecogym.episodes.models import catalog as catalog_mod
        from ecogym.episodes.models import worker_main

        self.assertEqual(MODEL_CATALOG["tirex2"].min_cuda_sm, (8, 0))
        self.assertEqual(MODEL_CATALOG["tirex2"].to_dict()["min_cuda_sm"], [8, 0])
        self.assertIsNone(MODEL_CATALOG["chronos3_cov"].min_cuda_sm)

        with tempfile.TemporaryDirectory() as tmp:
            fake_py = Path(tmp) / "python"
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_py.chmod(0o755)

            # Tesla T4 (sm_75) -> tirex2 must be marked unsupported with clear sm>=8.0 reason
            probe_t4 = json.dumps({
                "present": {"numpy": True, "torch": True, "tirex2": True, "chronos": True},
                "hardware": {
                    "cuda_available": True, "cuda_device_name": "Tesla T4",
                    "cuda_sm_major": 7, "cuda_sm_minor": 5, "vram_gb": 15.0,
                    "mps_available": False, "cpu_count": 4, "torch_version": "2.6.0",
                    "chronos_version": "2.2.2",
                },
                "cached_repos": {"NX-AI/TiRex-2": True, "amazon/chronos-2": True},
                "has_hf_token": False,
            })
            with (
                mock.patch.object(catalog_mod, "resolve_model_python", return_value=fake_py),
                mock.patch.object(
                    catalog_mod.subprocess, "run", return_value=mock.MagicMock(returncode=0, stdout=probe_t4, stderr="")
                ),
            ):
                invalidate_capability_cache()
                caps_t4 = probe_capabilities(device="auto", refresh=True)
                self.assertEqual(caps_t4["hardware"]["cuda_sm_major"], 7)
                self.assertEqual(caps_t4["hardware"]["cuda_sm_minor"], 5)
                self.assertEqual(caps_t4["models"]["tirex2"]["status"], "unsupported")
                self.assertIn("sm>=8.0", caps_t4["models"]["tirex2"]["reason"])
                self.assertIn("sm_75", caps_t4["models"]["tirex2"]["reason"])
                self.assertIsNone(caps_t4["models"]["tirex2"]["device"])
                self.assertNotIn("tirex2", caps_t4["ready_models"])
                self.assertIn("chronos2_cov", caps_t4["ready_models"])

            # NVIDIA L4 (sm_89) -> tirex2 is accepted and ready
            probe_l4 = json.dumps({
                "present": {"numpy": True, "torch": True, "tirex2": True},
                "hardware": {
                    "cuda_available": True, "cuda_device_name": "NVIDIA L4",
                    "cuda_sm_major": 8, "cuda_sm_minor": 9, "vram_gb": 24.0,
                    "mps_available": False, "cpu_count": 8, "torch_version": "2.6.0",
                },
                "cached_repos": {"NX-AI/TiRex-2": True},
                "has_hf_token": False,
            })
            with (
                mock.patch.object(catalog_mod, "resolve_model_python", return_value=fake_py),
                mock.patch.object(
                    catalog_mod.subprocess, "run", return_value=mock.MagicMock(returncode=0, stdout=probe_l4, stderr="")
                ),
            ):
                invalidate_capability_cache()
                caps_l4 = probe_capabilities(device="auto", refresh=True)
                self.assertEqual(caps_l4["hardware"]["cuda_sm_major"], 8)
                self.assertEqual(caps_l4["hardware"]["cuda_sm_minor"], 9)
                self.assertEqual(caps_l4["models"]["tirex2"]["status"], "ready")
                self.assertEqual(caps_l4["models"]["tirex2"]["device"], "cuda")
                self.assertIn("tirex2", caps_l4["ready_models"])

            # setup_model_runtime skips NX-AI/TiRex-2 weight prefetch on T4 (7, 5), prefetches on L4 (8, 9)
            fake_venv_py = Path(tmp) / "venv" / "bin" / "python"
            fake_venv_py.parent.mkdir(parents=True)
            fake_venv_py.write_text("#!/bin/sh\n", encoding="utf-8")

            def _ok_run(cmd, *args, **kwargs):
                del cmd, args, kwargs
                return mock.MagicMock(returncode=0, stdout="", stderr="")

            with (
                mock.patch.object(catalog_mod.shutil, "which", return_value="/usr/bin/uv"),
                mock.patch.object(catalog_mod.subprocess, "run", side_effect=_ok_run),
                mock.patch.object(
                    catalog_mod,
                    "_probe_installed_tsfm_state",
                    return_value={
                        "chronos_version": "2.2.2",
                        "timesfm": False,
                        "tirex2": True,
                        "cuda_available": True,
                        "cuda_sm_major": 7,
                        "cuda_sm_minor": 5,
                    },
                ),
            ):
                res_t4 = setup_model_runtime(profile="tsfm", prefetch_weights=True, python=fake_venv_py)
            self.assertNotIn("NX-AI/TiRex-2", res_t4["prefetched"])

            with (
                mock.patch.object(catalog_mod.shutil, "which", return_value="/usr/bin/uv"),
                mock.patch.object(catalog_mod.subprocess, "run", side_effect=_ok_run),
                mock.patch.object(
                    catalog_mod,
                    "_probe_installed_tsfm_state",
                    return_value={
                        "chronos_version": "2.2.2",
                        "timesfm": False,
                        "tirex2": True,
                        "cuda_available": True,
                        "cuda_sm_major": 8,
                        "cuda_sm_minor": 9,
                    },
                ),
            ):
                res_l4 = setup_model_runtime(profile="tsfm", prefetch_weights=True, python=fake_venv_py)
            self.assertIn("NX-AI/TiRex-2", res_l4["prefetched"])

        # Worker smoke probe also rejects tirex2 on T4 (sm_75) cleanly as unsupported
        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda _idx=0: (7, 5),
        )
        fake_torch = types.SimpleNamespace(
            cuda=fake_cuda,
            backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            smoke_t4 = worker_main._run_smoke_probe("tirex2", "cuda")
        self.assertFalse(smoke_t4["ok"])
        self.assertEqual(smoke_t4["status"], "unsupported")
        self.assertIn("sm>=8.0", str(smoke_t4["error"]))
        self.assertIn("sm_75", str(smoke_t4["error"]))

    def test_trainer_speed_tiers_in_catalog_capabilities_and_list_available(self) -> None:
        fast_trainers = {"lightgbm", "xgboost", "catboost", "dlinear_revin", "tabm", "realmlp", "builtin_ridge_mlp"}
        medium_trainers = {"patchtst_revin", "itransformer_revin", "timexer_revin", "mirnn_masked", "nsm_ude_pulse"}
        slow_trainers = {"chronos_lora"}
        self.assertEqual(set(TRAINER_CATALOG), fast_trainers | medium_trainers | slow_trainers)

        for tid in fast_trainers:
            self.assertTrue(TRAINER_CATALOG[tid].speed_tier.startswith("fast ("), tid)
        for tid in medium_trainers:
            self.assertTrue(TRAINER_CATALOG[tid].speed_tier.startswith("medium ("), tid)
        for tid in slow_trainers:
            self.assertTrue(TRAINER_CATALOG[tid].speed_tier.startswith("slow ("), tid)

        # Surfaced in to_dict(), probe_capabilities(), and broker list_available
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                "ECOGYM_HOME": tmp,
                "ECOGYM_MODEL_RUNTIME_PYTHON": str(Path(tmp) / "missing-python"),
                "ECOGYM_MODEL_ARTIFACT_DIR": str(Path(tmp) / "arts"),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                invalidate_capability_cache()
                caps = probe_capabilities(refresh=True)
                self.assertEqual(caps["models"]["lightgbm"]["speed_tier"], "fast (~20-90s)")
                self.assertEqual(caps["models"]["patchtst_revin"]["speed_tier"], "medium (~120-300s)")
                self.assertEqual(caps["models"]["chronos_lora"]["speed_tier"], "slow (~300-600s)")
                self.assertEqual(caps["models"]["builtin_ridge_mlp"]["speed_tier"], "fast (~5-15s)")

            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(Path(tmp) / "c"),
                artifacts=ArtifactStore(Path(tmp) / "a"),
                python_executable=sys.executable,
            )
            try:
                avail = broker.handle_judge_call(
                    "list_available",
                    {},
                    session_id="s_tiers",
                    ipc_dir=Path(tmp) / "ipc",
                    stage="local",
                    columns=["t0"],
                    fit_time=np.arange(10),
                    fit_values=np.zeros((10, 1)),
                    stage_time=np.arange(10, 12),
                    stage_values=np.zeros((2, 1)),
                    step="1h",
                    spec={"targets": ["t0"], "horizons": [1]},
                    position=None,
                )
                tiers = avail["result"]["trainer_speed_tiers"]
                self.assertEqual(tiers["lightgbm"], "fast (~20-90s)")
                self.assertEqual(tiers["dlinear_revin"], "fast (~20-90s)")
                self.assertEqual(tiers["patchtst_revin"], "medium (~120-300s)")
                self.assertNotIn("chronos_lora", tiers)
            finally:
                broker.close()


class CacheTests(unittest.TestCase):
    def test_content_addressed_cache_and_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"ECOGYM_MODEL_CACHE_DIR": tmp}, clear=False):
                self.assertEqual(model_cache_root(), Path(tmp))
            cache = ModelCache(tmp)
            arr = np.array([[1.0, np.nan], [3.5, -2.0]], dtype=np.float64)
            key = cache.make_key("infer", {"model": "test", "h": [1, 2]}, {"x": arr})
            self.assertIsNone(cache.get("infer", key))
            self.assertEqual(cache.stats()["misses"], 1)

            path = cache.put("infer", key, {"forecasts": np.array([[0.5, 1.5]])}, meta={"model": "test"})
            self.assertEqual(path.parent.name, key[:2])
            self.assertTrue(path.is_file())

            hit = cache.get("infer", key)
            assert hit is not None
            arrays, meta = hit
            np.testing.assert_allclose(arrays["forecasts"], np.array([[0.5, 1.5]]))
            self.assertEqual(meta["model"], "test")
            self.assertEqual(cache.stats()["hits"], 1)

            with self.assertRaises(ValueError):
                cache.put("trained", key, {"bad": np.array(["a", "b"], dtype=object)})

            path.write_bytes(b"corrupt")
            self.assertIsNone(cache.get("infer", key))


class ArtifactTests(unittest.TestCase):
    def test_safe_rmtree_guard_and_save_never_touches_cwd(self) -> None:
        """Regression test: save() and _safe_rmtree_child() must NEVER touch CWD or paths outside root."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "store_root"
            root.mkdir()
            outside = Path(tmp) / "outside_cwd"
            outside.mkdir()
            sentinel = outside / "sentinel.txt"
            sentinel.write_text("must survive", encoding="utf-8")

            # _safe_rmtree_child rejects Path() / CWD, root itself, and sibling outside root
            _safe_rmtree_child(None, root)
            with self.assertRaises(ArtifactError):
                _safe_rmtree_child(Path(), root)
            with self.assertRaises(ArtifactError):
                _safe_rmtree_child(root, root)
            with self.assertRaises(ArtifactError):
                _safe_rmtree_child(outside, root)
            with self.assertRaises(ArtifactError):
                _safe_rmtree_child(root.parent, root)
            self.assertTrue(sentinel.is_file())

            # Saving an artifact (both first save and duplicate save) while cwd == outside leaves outside intact
            prev_cwd = os.getcwd()
            try:
                os.chdir(outside)
                store = ArtifactStore(root)
                m1 = store.save(
                    name="cwd_safety_test",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    weights={"w": np.array([1.0, 2.0], dtype=np.float64)},
                    train_tasks=["task_1"],
                )
                # Duplicate save exercises the staging-leftover cleanup path inside self.root
                m2 = store.save(
                    name="cwd_safety_test",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    weights={"w": np.array([1.0, 2.0], dtype=np.float64)},
                    train_tasks=["task_1"],
                )
                self.assertEqual(m1["digest"], m2["digest"])
                self.assertTrue(sentinel.is_file())
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "must survive")
                # Also verify no leftover .tmp staging directories remain inside store.root
                self.assertEqual(list(root.glob("*.tmp")), [])
            finally:
                os.chdir(prev_cwd)

    def test_safetensors_roundtrip_and_object_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "weights.safetensors"
            tensors = {
                "w": np.arange(12, dtype=np.float64).reshape(3, 4),
                "b": np.array([1.0, -2.5], dtype=np.float32),
                "idx": np.array([1, 2, 3], dtype=np.int64),
                "flag": np.array([True, False], dtype=bool),
            }
            save_safetensors(p, tensors, metadata={"trainer": "builtin_ridge_mlp"})
            loaded = load_safetensors(p)
            for k, orig in tensors.items():
                np.testing.assert_array_equal(loaded[k], orig)

            with self.assertRaises(ArtifactError):
                save_safetensors(Path(tmp) / "bad.safetensors", {"obj": np.array([{"x": 1}], dtype=object)})

    def test_pickle_rejection_and_integrity_audits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ArtifactStore(Path(tmp) / "artifacts")
            with mock.patch.dict(os.environ, {"ECOGYM_MODEL_ARTIFACT_DIR": str(store.root)}, clear=False):
                self.assertEqual(artifact_store_root(), store.root)

            for bad_name in ("model.pkl", "model.pickle", "model.pt", "model.pth", "model.joblib"):
                with self.assertRaises(ArtifactError):
                    store.save(
                        name="bad_art",
                        kind="tabular_regressor",
                        trainer="builtin_ridge_mlp",
                        weights=b"fake",
                        weights_filename=bad_name,
                        train_tasks=["task_a"],
                    )

            self.assertEqual(
                ALLOWED_WEIGHT_SUFFIXES,
                frozenset({".safetensors", ".cbm", ".ubj", ".lgb", ".onnx", ".npz"}),
            )

            manifest = save_artifact(
                store=store,
                name="ridge_v1",
                kind="tabular_regressor",
                trainer="builtin_ridge_mlp",
                weights={"w": np.array([1.0, 2.0], dtype=np.float64)},
                train_tasks=["task_a", "task_b"],
                max_stage=MAX_STAGE_STANDALONE,
                metrics={"calibration_uq": 0.31},
                created_by_run="evo:001",
                created_by_gen=1,
            )
            self.assertEqual(manifest["schema"], ARTIFACT_SCHEMA)
            digest = manifest["digest"]
            self.assertEqual(get_artifact(digest[:12], store=store)["digest"], digest)  # type: ignore[index]
            self.assertEqual(len(list_artifacts(store=store)), 1)

            info = verify_artifact(
                digest,
                allowed_tasks=["task_a", "task_b", "task_c"],
                forbidden_tasks=["holdout_x"],
                require_prefix_stage=True,
                store=store,
            )
            self.assertTrue(info["ok"])

            with self.assertRaises(ArtifactError):
                verify_artifact(digest, forbidden_tasks=["task_b"], store=store)

            with self.assertRaises(ArtifactError):
                verify_artifact(digest, allowed_tasks=["task_a"], store=store)

            non_prefix = store.save(
                name="leaked_stage",
                kind="tabular_regressor",
                trainer="builtin_ridge_mlp",
                weights={"w": np.array([3.0], dtype=np.float64)},
                train_tasks=["task_a"],
                max_stage="validation",
            )
            with self.assertRaises(ArtifactError):
                store.verify(non_prefix["digest"], require_prefix_stage=True)

            wpath = store.weights_path(digest)
            raw = bytearray(wpath.read_bytes())
            raw[-1] ^= 0xFF
            wpath.write_bytes(bytes(raw))
            with self.assertRaises(ArtifactError):
                store.verify(digest)

    def test_harness_scan_manifest_families_and_portable_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home_a = Path(tmp) / "home_a"
            home_b = Path(tmp) / "home_b"
            with mock.patch.dict(
                os.environ,
                {"ECOGYM_HOME": str(home_a), "ECOGYM_MODEL_ARTIFACT_DIR": str(home_a / "model_artifacts")},
                clear=False,
            ):
                store_a = ArtifactStore()
                art = store_a.save(
                    name="seq_forecaster_v1",
                    kind="sequence_forecaster",
                    trainer="builtin_ridge_mlp",
                    weights={"w": np.ones((2, 2), dtype=np.float64)},
                    train_tasks=["train_task_1"],
                    max_stage=MAX_STAGE_STANDALONE,
                )
                manifest = {
                    "schema": MODEL_TOOLS_MANIFEST_SCHEMA,
                    "pretrained": [
                        {"alias": "tsfm_a", "model_id": "chronos3_cov", "params": {"context_length": 256}},
                        {"alias": "tab_a", "model_id": "tabicl_v2"},
                    ],
                    "trainers": [{"alias": "seq_a", "model_id": "patchtst_revin"}],
                    "artifacts": [{"alias": "art_a", "digest": art["digest"], "kind": "sequence_forecaster"}],
                }
                pred_code = (
                    "import ecogym_models\n"
                    "class Predictor:\n"
                    "    def __init__(self, spec): self.spec = spec\n"
                    "    def fit(self, df):\n"
                    "        self.h = ecogym_models.fit_sequence('patchtst_revin', df, self.spec)\n"
                    "    def forecast(self, df):\n"
                    "        return ecogym_models.forecast_tsfm('chronos3_cov', df, self.spec)\n"
                )
                h_dir = Path(tmp) / "src_harness"
                harness = store_harness(_make_sample_harness(h_dir, manifest=manifest, predictor_code=pred_code))

                scan = scan_harness_model_tools(harness.root)
                self.assertTrue(scan["has_manifest"])
                self.assertTrue(scan["imports_ecogym_models"])
                self.assertEqual(scan["artifact_digests"], [art["digest"]])

                expected_fams = {"tsfm_foundation", "tabfm_foundation", "deep_ts", "standalone_artifact"}
                self.assertEqual(extract_model_tools_families(harness.root), expected_fams)
                self.assertEqual(extract_model_tools_families(harness.root / "template"), expected_fams)

                self.assertEqual(
                    validate_model_tools_manifest(
                        manifest,
                        allowed_models=["chronos3_cov", "tabicl_v2", "patchtst_revin"],
                        forbidden_tasks=["holdout_1"],
                    ),
                    [],
                )
                errs = validate_model_tools_manifest(manifest, allowed_models=["chronos3_cov", "patchtst_revin"])
                self.assertTrue(any("tabicl_v2" in e for e in errs))
                leak_errs = validate_model_tools_manifest(manifest, forbidden_tasks=["train_task_1"])
                self.assertTrue(any("forbidden" in e for e in leak_errs))

                bundle_path = Path(tmp) / "portable.tar.gz"
                bundled = bundle_harness_with_artifacts(harness.digest, bundle_path)
                self.assertEqual(bundled["artifacts"], [art["digest"]])

            with mock.patch.dict(
                os.environ,
                {"ECOGYM_HOME": str(home_b), "ECOGYM_MODEL_ARTIFACT_DIR": str(home_b / "model_artifacts")},
                clear=False,
            ):
                imported = import_harness_bundle(bundle_path)
                self.assertEqual(imported["harness_digest"], harness.digest)
                self.assertEqual(imported["artifacts_imported"], [art["digest"]])
                self.assertTrue(verify_artifact(art["digest"])["ok"])

                evil_bundle = Path(tmp) / "evil.tar.gz"
                with tarfile.open(evil_bundle, "w:gz") as tf:
                    data = b"pickle payload"
                    info = tarfile.TarInfo("artifacts/deadbeef/model.pkl")
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
                with self.assertRaises(ArtifactError):
                    import_harness_bundle(evil_bundle)


class BrokerAndShimTests(unittest.TestCase):
    def tearDown(self) -> None:
        shutdown_model_broker()

    def test_cross_batch_independence_and_oom_backoff(self) -> None:
        items = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]), np.array([7.0, 8.0, 9.0])]

        def independent(chunk, _bs):
            return np.array([[float(np.mean(x)), float(x[-1])] for x in chunk])

        bs, diff = verify_cross_batch_independence(items, independent, 32)
        self.assertEqual(bs, 32)
        self.assertLess(diff, 1e-9)

        def coupled(chunk, _bs):
            batch_mean = float(np.mean([np.mean(x) for x in chunk]))
            return np.array([[float(np.mean(x)) + 0.1 * batch_mean] for x in chunk])

        bs_bad, diff_bad = verify_cross_batch_independence(items, coupled, 32)
        self.assertEqual(bs_bad, 1)
        self.assertGreater(diff_bad, 1.0)

        from ecogym.episodes.models import worker_main

        seen_bs: list[int] = []

        def oom_above_two(chunk, bs):
            seen_bs.append(bs)
            if bs > 2:
                raise RuntimeError("CUDA out of memory while allocating tensor")
            return np.array([[float(x[0])] for x in chunk])

        res = worker_main._run_batched_with_oom_backoff(items * 2, oom_above_two, initial_batch_size=8)
        self.assertEqual(len(res), 6)
        self.assertEqual(seen_bs[:3], [8, 4, 2])

    def test_dense_stage_warmup_no_ask_side_channel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(Path(tmp) / "cache"),
                artifacts=ArtifactStore(Path(tmp) / "arts"),
                python_executable=sys.executable,
            )
            try:
                spec = {"targets": ["y0", "y1"], "horizons": [1, 2], "season_steps": 24}
                fit_time = np.arange(0, 20, dtype=np.int64)
                fit_values = np.column_stack([np.arange(20, dtype=np.float64), np.arange(20, dtype=np.float64) * 2.0])
                stage_time = np.arange(20, 32, dtype=np.int64)
                stage_values = np.column_stack([
                    np.arange(20, 32, dtype=np.float64), np.arange(20, 32, dtype=np.float64) * 2.0,
                ])

                captured_windows: list[np.ndarray] = []

                def fake_worker_call(op, meta, in_arrays=None, **kwargs):
                    assert op == "forecast_tsfm" and in_arrays is not None
                    if "batch_windows" in in_arrays:
                        bw = in_arrays["batch_windows"]
                        captured_windows.append(bw.copy())
                        last = bw[:, -1, :2]
                        fc = np.stack([last, last + 1.0], axis=-1)
                        return {"guard": {"batch_size_used": 12}}, {"forecasts": fc}
                    h = in_arrays["history"]
                    last = h[-1, :2]
                    fc = np.stack([last, last + 1.0], axis=-1)
                    return {"guard": {"batch_size_used": 1}}, {"forecasts": fc}

                ctx = ModelToolsContext.from_config(
                    ModelToolsConfig(
                        model_tools_enabled=True,
                        model_pretrained_enabled=True,
                        enabled_models=("chronos3_cov",),
                    ),
                    cache=broker.cache,
                    artifacts=broker.artifacts,
                    broker=broker,
                )
                ipc_dir = Path(tmp) / IPC_DIRNAME
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=fake_worker_call):
                    # Regression: judge start/fit passes position=None (as well as position=-1)
                    for fit_pos in (None, -1):
                        fit_resp = broker.handle_judge_call(
                            "forecast_tsfm",
                            {"model_id": "chronos3_cov", "source": "raw_history", "context_length": 16},
                            session_id="s1",
                            ipc_dir=ipc_dir,
                            stage="model_selection",
                            columns=("y0", "y1"),
                            fit_time=fit_time,
                            fit_values=fit_values,
                            stage_time=stage_time,
                            stage_values=stage_values,
                            step="1h",
                            spec=spec,
                            position=fit_pos,
                            context=ctx,
                        )
                        self.assertTrue(fit_resp["ok"], fit_resp)
                        self.assertEqual(fit_resp["result"]["forecasts"]["y0"], [19.0, 20.0])

                    hits = []
                    for pos in range(len(stage_time)):
                        r = broker.handle_judge_call(
                            "forecast_tsfm",
                            {"model_id": "chronos3_cov", "source": "raw_history", "context_length": 16},
                            session_id="s1",
                            ipc_dir=ipc_dir,
                            stage="model_selection",
                            columns=("y0", "y1"),
                            fit_time=fit_time,
                            fit_values=fit_values,
                            stage_time=stage_time,
                            stage_values=stage_values,
                            step="1h",
                            spec=spec,
                            position=pos,
                            context=ctx,
                        )
                        self.assertTrue(r["ok"])
                        self.assertEqual(r["result"]["forecasts"]["y0"], [float(20 + pos), float(21 + pos)])
                        hits.append(r["cache_hit"])

                self.assertEqual(len(captured_windows), 1)
                self.assertEqual(captured_windows[0].shape, (12, 16, 2))
                for pos in range(12):
                    self.assertEqual(captured_windows[0][pos, -1, 0], float(20 + pos))
                self.assertEqual(hits, [False] + [True] * 11)
            finally:
                broker.close()

    def test_resident_worker_tabular_sequence_standalone_and_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(Path(tmp) / "cache"),
                artifacts=ArtifactStore(Path(tmp) / "arts"),
                python_executable=sys.executable,
            )
            try:
                rng = np.random.default_rng(42)
                x_tr = rng.normal(size=(80, 5))
                y_tr = 2.0 * x_tr[:, 0] - 1.5 * x_tr[:, 1] + 0.5
                x_te = rng.normal(size=(16, 5))
                y_te = 2.0 * x_te[:, 0] - 1.5 * x_te[:, 1] + 0.5

                handle, _ = broker.fit_tabular("builtin_ridge_mlp", x_tr, y_tr, session_id="sess1", seed=0)
                pred1, hit1 = broker.predict_tabular(handle, x_te, session_id="sess1")
                pred2, hit2 = broker.predict_tabular(handle, x_te, session_id="sess1")
                self.assertFalse(hit1)
                self.assertTrue(hit2)
                np.testing.assert_allclose(pred1, pred2)
                self.assertLess(float(np.sqrt(np.mean((pred1 - y_te) ** 2))), 0.15)
                self.assertEqual(broker.close_session("sess1"), 1)

                t = np.arange(90, dtype=np.float64)
                hist = np.column_stack([np.sin(t / 6.0) + 0.02 * t, np.cos(t / 6.0)])
                spec = {"targets": ["sig_a", "sig_b"], "horizons": [1, 3]}
                sh, _ = broker.fit_sequence(
                    "builtin_ridge_mlp", hist, spec, session_id="sess2", config={"lookback": 12}
                )
                fc1, shit1 = broker.predict_sequence(sh, hist[-12:], session_id="sess2")
                fc2, shit2 = broker.predict_sequence(sh, hist[-12:], session_id="sess2")
                self.assertFalse(shit1)
                self.assertTrue(shit2)
                self.assertEqual(set(fc1.keys()), {"sig_a", "sig_b"})
                self.assertEqual(len(fc1["sig_a"]), 2)
                self.assertEqual(fc1, fc2)

                art_tab = broker.train_standalone(
                    name="standalone_tab",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data={"X_train": x_tr, "y_train": y_tr},
                    train_tasks=["task_1"],
                    created_by_run="evo:demo",
                    created_by_gen=1,
                )
                self.assertTrue(art_tab["weights_file"].endswith(".safetensors"))
                prev_hits = broker.cache.stats()["hits"]
                art_tab_2 = broker.train_standalone(
                    name="standalone_tab",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data={"X_train": x_tr, "y_train": y_tr},
                    train_tasks=["task_1"],
                    created_by_run="evo:demo",
                    created_by_gen=1,
                )
                self.assertEqual(art_tab["digest"], art_tab_2["digest"])
                self.assertGreater(broker.cache.stats()["hits"], prev_hits)

                art_pred, _ = broker.predict_artifact(art_tab["digest"], x_te)
                self.assertLess(float(np.sqrt(np.mean((art_pred - y_te) ** 2))), 0.15)
                tensors = broker.load_artifact_tensors(art_tab["digest"])
                self.assertIn("ridge_w", tensors)

                art_seq = broker.train_standalone(
                    name="standalone_seq",
                    kind="sequence_forecaster",
                    trainer="builtin_ridge_mlp",
                    train_data={"history": hist, "spec": spec},
                    train_tasks=["task_1"],
                )
                seq_out, _ = broker.predict_artifact(art_seq["digest"], hist[-12:], spec=spec)
                self.assertEqual(set(seq_out.keys()), {"sig_a", "sig_b"})

                assert broker._worker is not None and broker._worker._proc is not None
                old_pid = broker._worker._proc.pid
                broker._worker._proc.kill()
                broker._worker._proc.wait(timeout=5)
                h_after, _ = broker.fit_tabular("builtin_ridge_mlp", x_tr[:20], y_tr[:20], session_id="s_restart")
                self.assertTrue(h_after.startswith("tab_"))
                assert broker._worker._proc is not None
                self.assertNotEqual(broker._worker._proc.pid, old_pid)
            finally:
                broker.close()

    def test_judge_shim_large_array_over_1mb_ipc(self) -> None:
        """Verify >1 MB arrays exchange via run_dir/_ecogym_ipc/*.npz while control JSON stays tiny."""

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "judge_run"
            shim_path = install_judge_shim(run_dir)
            ipc_dir = run_dir / IPC_DIRNAME
            self.assertTrue(shim_path.is_file())
            self.assertTrue(ipc_dir.is_dir())

            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(Path(tmp) / "cache"),
                artifacts=ArtifactStore(Path(tmp) / "arts"),
                python_executable=sys.executable,
            )
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(model_tools_enabled=True, enabled_models=("builtin_ridge_mlp",)),
                cache=broker.cache,
                artifacts=broker.artifacts,
                broker=broker,
            )
            wire_sizes: list[int] = []
            spec = {"targets": ["t0"], "horizons": [1]}

            class _FakeJudgeRpc(types.ModuleType):
                def call(self, method: str, payload: dict) -> dict:
                    wire_sizes.append(len(json.dumps(payload).encode("utf-8")))
                    resp = broker.handle_judge_call(
                        method,
                        payload,
                        session_id="judge_s1",
                        ipc_dir=ipc_dir,
                        stage="model_selection",
                        columns=("t0",),
                        fit_time=np.arange(10, dtype=np.int64),
                        fit_values=np.zeros((10, 1)),
                        stage_time=np.arange(10, 15, dtype=np.int64),
                        stage_values=np.zeros((5, 1)),
                        step="1h",
                        spec=spec,
                        position=0,
                        context=ctx,
                    )
                    wire_sizes.append(len(json.dumps(resp).encode("utf-8")))
                    return resp

            try:
                fake_rpc = _FakeJudgeRpc("_ecogym_judge_rpc")
                env = {JUDGE_RPC_ENV: "1", JUDGE_IPC_DIR_ENV: str(ipc_dir)}
                with (
                    mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": fake_rpc}),
                    mock.patch.dict(os.environ, env, clear=False),
                ):
                    client = _load_module_from_path("_test_judge_shim_client", shim_path)
                    rng = np.random.default_rng(7)
                    big_x = rng.normal(size=(2000, 150)).astype(np.float64)
                    self.assertGreater(big_x.nbytes, 2_000_000)
                    big_y = (big_x[:, 0] * 3.0 - big_x[:, 1]).astype(np.float64)

                    handle = client.fit_tabular("builtin_ridge_mlp", big_x, big_y, config={"steps": 10})
                    preds = client.predict_tabular(handle, big_x[:10])
                    self.assertEqual(preds.shape, (10,))
                    self.assertLess(float(np.sqrt(np.mean((preds - big_y[:10]) ** 2))), 0.25)

                    self.assertTrue(wire_sizes)
                    self.assertLess(max(wire_sizes), 2048)
                    self.assertEqual(list(ipc_dir.glob("*.npz")), [])
            finally:
                broker.close()

    def test_agent_http_shim_auth_security_and_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws_root = Path(tmp) / "episode"
            pyshim_path = install_pyshim(ws_root)
            self.assertEqual(pyshim_path, ws_root / "pyshims" / "ecogym_models.py")

            broker = get_model_broker(
                device="cpu",
                cache=ModelCache(Path(tmp) / "cache"),
                artifacts=ArtifactStore(Path(tmp) / "arts"),
                python_executable=sys.executable,
            )
            cancel = threading.Event()
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(model_tools_enabled=True, enabled_models=("builtin_ridge_mlp",)),
                cache=broker.cache,
                artifacts=broker.artifacts,
                broker=broker,
            )
            assert ctx is not None
            sess = broker.register_http_session(context=ctx, cancel=cancel)
            url = sess["url"]
            token = sess["token"]
            self.assertTrue(url.startswith("http://127.0.0.1:"))

            with self.assertRaises(urllib.error.HTTPError) as err_unauth:
                urllib.request.urlopen(f"{url}/health", timeout=5)
            self.assertEqual(err_unauth.exception.code, 401)

            req_404 = urllib.request.Request(f"{url}/v1/datasets", headers={"Authorization": f"Bearer {token}"})
            with self.assertRaises(urllib.error.HTTPError) as err_404:
                urllib.request.urlopen(req_404, timeout=5)
            self.assertEqual(err_404.exception.code, 404)

            req_raw = urllib.request.Request(
                f"{url}/v1/rpc",
                data=json.dumps({
                    "method": "forecast_tsfm",
                    "payload": {"model_id": "chronos3_cov", "source": "raw_history"},
                }).encode(),
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as err_raw:
                urllib.request.urlopen(req_raw, timeout=5)
            self.assertEqual(err_raw.exception.code, 400)

            env = {BROKER_URL_ENV: url, BROKER_TOKEN_ENV: token, JUDGE_RPC_ENV: "0"}
            with mock.patch.dict(os.environ, env, clear=False):
                client = _load_module_from_path("_test_http_shim_client", pyshim_path)
                avail = client.list_available()
                self.assertEqual(avail["allowed_models"], ["builtin_ridge_mlp"])

                rng = np.random.default_rng(11)
                x = rng.normal(size=(40, 3))
                y = x[:, 0] * 2.0 + 1.0
                h = client.fit_tabular("builtin_ridge_mlp", x, y)
                p = client.predict_tabular(h, x[:5])
                self.assertEqual(p.shape, (5,))
                self.assertLess(float(np.sqrt(np.mean((p - y[:5]) ** 2))), 0.15)
                p_batch = client.predict_tabular_batch([(h, x[:3]), (h, x[3:5])])
                self.assertEqual(len(p_batch), 2)
                np.testing.assert_allclose(np.concatenate(p_batch), p)

                with self.assertRaises(client.ModelToolError):
                    client.fit_tabular("lightgbm", x, y)

                art = broker.train_standalone(
                    name="http_art",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data={"X_train": x, "y_train": y},
                    train_tasks=["t1"],
                )
                ap = client.predict_artifact(art["digest"], x[:5])
                self.assertEqual(ap.shape, (5,))
                ts = client.load_artifact_tensors(art["digest"])
                self.assertIn("ridge_w", ts)

                cancel.set()
                with self.assertRaises(client.ModelToolError):
                    client.list_available()

            broker.unregister_http_session(token)
            self.assertIn("forecast_tsfm", generate_client_shim_source())

    def test_worker_stderr_drain_no_deadlock_and_cancel_fast_abort(self) -> None:
        from ecogym.episodes.models.broker import _ResidentWorker

        with tempfile.TemporaryDirectory() as tmp:
            ipc_root = Path(tmp) / "ipc"
            script = Path(tmp) / "fake_worker.py"
            script.write_text(
                "import json, sys, time\n"
                "sys.stdout.write(json.dumps({'op': 'ready', 'pid': 1}) + '\\n')\n"
                "sys.stdout.flush()\n"
                "for line in sys.stdin:\n"
                "    msg = json.loads(line)\n"
                "    op = msg.get('op')\n"
                "    if op == 'shutdown':\n"
                "        sys.stdout.write(json.dumps({'id': msg['id'], 'ok': True, 'result': {}}) + '\\n')\n"
                "        sys.stdout.flush()\n"
                "        break\n"
                "    if op == 'flood_stderr':\n"
                "        for i in range(400):\n"
                "            sys.stderr.write(f'worker log line {i} ' + ('x' * 512) + '\\n')\n"
                "        sys.stderr.flush()\n"
                "        sys.stdout.write(json.dumps({'id': msg['id'], 'ok': True, 'result': {'done': True}}))\n"
                "        sys.stdout.write('\\n')\n"
                "        sys.stdout.flush()\n"
                "    elif op == 'sleep':\n"
                "        time.sleep(10.0)\n"
                "        sys.stdout.write(json.dumps({'id': msg['id'], 'ok': True, 'result': {}}) + '\\n')\n"
                "        sys.stdout.flush()\n"
                "    elif op == 'crash':\n"
                "        sys.stderr.write('FATAL_BOOM_MARKER\\n')\n"
                "        sys.stderr.flush()\n"
                "        sys.exit(2)\n",
                encoding="utf-8",
            )
            reset_calls: list[int] = []
            worker = _ResidentWorker(Path(sys.executable), "cpu", ipc_root, on_reset=lambda: reset_calls.append(1))
            worker._worker_script = script
            try:
                # 1. >200KB of stderr output must NOT deadlock the pipe
                out = worker.call({"op": "flood_stderr"}, timeout=10.0)
                self.assertEqual(out, {"done": True})

                # 2. Mid-call cancel aborts promptly instead of waiting 10s
                cancel = threading.Event()
                timer = threading.Timer(0.25, cancel.set)
                timer.start()
                t0 = time.monotonic()
                try:
                    with self.assertRaisesRegex(RuntimeError, "cancelled"):
                        worker.call({"op": "sleep"}, timeout=15.0, cancel=cancel)
                finally:
                    timer.cancel()
                self.assertLess(time.monotonic() - t0, 3.0)
                self.assertGreaterEqual(len(reset_calls), 1)

                # 3. Crash reports stderr tail
                with self.assertRaisesRegex(RuntimeError, "FATAL_BOOM_MARKER"):
                    worker.call({"op": "crash"}, timeout=10.0)
            finally:
                worker.stop()

    def test_broker_session_isolated_content_cache_and_horizon_selection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = ModelCache(root / "cache")
            arts = ArtifactStore(root / "arts")
            broker = ModelBroker(
                device="cpu",
                cache=cache,
                artifacts=arts,
                python_executable=sys.executable,
            )
            try:
                rng = np.random.default_rng(7)
                x_tr = rng.normal(size=(60, 4))
                y_tr = 1.5 * x_tr[:, 0] - 0.8 * x_tr[:, 1]
                x_te = rng.normal(size=(10, 4))

                h1, _ = broker.fit_tabular("builtin_ridge_mlp", x_tr, y_tr, session_id="s1", seed=3)
                p1, hit1 = broker.predict_tabular(h1, x_te, session_id="s1")
                self.assertFalse(hit1)

                # Cross-session handle access is strictly forbidden even though cache exists
                with self.assertRaises(KeyError):
                    broker.predict_tabular(h1, x_te, session_id="s2")

                # A second session fitting the exact same data gets its own handle and hits content cache
                h2, _ = broker.fit_tabular("builtin_ridge_mlp", x_tr, y_tr, session_id="s2", seed=3)
                self.assertNotEqual(h1, h2)
                p2, hit2 = broker.predict_tabular(h2, x_te, session_id="s2")
                self.assertTrue(hit2)
                np.testing.assert_allclose(p1, p2)

                # Closing s1 invalidates h1 even though cache entries remain
                broker.close_session("s1")
                with self.assertRaises(KeyError):
                    broker.predict_tabular(h1, x_te, session_id="s1")

                # Sequence artifact + sequence session horizon selection (no silent shifting!)
                t = np.arange(80, dtype=np.float64)
                hist = np.column_stack([np.sin(t / 5.0) + 0.05 * t, np.cos(t / 5.0)])
                spec_full = {"targets": ["a", "b"], "horizons": [1, 3, 6]}
                art_seq = broker.train_standalone(
                    name="seq_horizon_art",
                    kind="sequence_forecaster",
                    trainer="builtin_ridge_mlp",
                    train_data={"history": hist, "spec": spec_full},
                    config={"lookback": 10},
                    train_tasks=["t1"],
                )
                fc_full, _ = broker.predict_artifact(art_seq["digest"], hist[-10:], spec=spec_full)
                fc_sub, sub_hit = broker.predict_artifact(
                    art_seq["digest"], hist[-10:], spec={"targets": ["b", "a"], "horizons": [6, 1]}
                )
                self.assertFalse(sub_hit)
                self.assertAlmostEqual(fc_sub["a"][0], fc_full["a"][2], places=10)
                self.assertAlmostEqual(fc_sub["a"][1], fc_full["a"][0], places=10)
                self.assertAlmostEqual(fc_sub["b"][0], fc_full["b"][2], places=10)
                self.assertAlmostEqual(fc_sub["b"][1], fc_full["b"][0], places=10)
                with self.assertRaises(RuntimeError):
                    broker.predict_artifact(
                        art_seq["digest"], hist[-10:], spec={"targets": ["a"], "horizons": [4]}
                    )

                # Same for fit_sequence / predict_sequence subset horizons
                sh, _ = broker.fit_sequence(
                    "builtin_ridge_mlp", hist, spec_full, session_id="s_seq", config={"lookback": 10}
                )
                sf_full, _ = broker.predict_sequence(sh, hist[-10:], spec=spec_full, session_id="s_seq")
                sf_sub, sf_hit = broker.predict_sequence(
                    sh, hist[-10:], spec={"targets": ["a"], "horizons": [6, 3]}, session_id="s_seq"
                )
                self.assertTrue(sf_hit)
                self.assertAlmostEqual(sf_sub["a"][0], sf_full["a"][2], places=10)
                self.assertAlmostEqual(sf_sub["a"][1], sf_full["a"][1], places=10)
            finally:
                broker.close()

    def test_worker_2d_covariates_timesfm_caps_and_tabm_standalone_path(self) -> None:
        from ecogym.episodes.models import worker_main

        # 1. 2D covariates and future_covariates in single-call forecast_tsfm are preserved & aligned
        captured_items: list[list[dict]] = []

        class _FakeChronosPipe:
            def predict_quantiles(self, inputs, prediction_length, quantile_levels=None, batch_size=None, **kw):
                del quantile_levels, batch_size, kw
                for it in inputs:
                    pc = set((it.get("past_covariates") or {}).keys())
                    fc_k = set((it.get("future_covariates") or {}).keys())
                    if not fc_k.issubset(pc):
                        raise ValueError(f"future_covariates keys {fc_k - pc} missing from past_covariates")
                captured_items.append(list(inputs))
                return np.zeros((len(inputs), 1, prediction_length, 1), dtype=np.float64), None

        windows = np.arange(20 * 2, dtype=np.float64).reshape(1, 20, 2)
        cov_2d = np.arange(30 * 2, dtype=np.float64).reshape(30, 2)  # longer than seq_len=20
        fcov_2d = np.arange(10 * 3, dtype=np.float64).reshape(10, 3)  # 2 paired + 1 extra future-only channel
        with mock.patch.object(worker_main, "_load_chronos", return_value=_FakeChronosPipe()):
            fc, _ = worker_main._run_tsfm_batch(
                "chronos2_cov",
                windows,
                {"targets": ["y0"], "horizons": [1, 4]},
                device="cpu",
                params={"batch_size": 4},
                covariates=cov_2d,
                future_covariates=fcov_2d,
            )
        self.assertEqual(fc.shape, (1, 1, 2))
        self.assertEqual(len(captured_items), 1)
        item = captured_items[0][0]
        self.assertIn("ext_0", item["past_covariates"])
        self.assertIn("ext_1", item["past_covariates"])
        self.assertIn("fext_2", item["past_covariates"])
        self.assertTrue(np.isnan(item["past_covariates"]["fext_2"]).all())
        self.assertEqual(len(item["past_covariates"]["ext_0"]), 20)
        self.assertEqual(set(item["future_covariates"].keys()), {"ext_0", "ext_1", "fext_2"})
        self.assertTrue(set(item["future_covariates"]).issubset(set(item["past_covariates"])))
        self.assertEqual(len(item["future_covariates"]["ext_0"]), 4)
        self.assertEqual(len(item["future_covariates"]["fext_2"]), 4)

        # 1b. TiRex-2 wires past_clock/fut_clock and future_covariates as (C_fut, L+H) and checks output shape
        tx_captured: list[dict] = []

        class _FakeTorch:
            @staticmethod
            def from_numpy(arr):
                return arr

        class _FakeTs:
            def __init__(self, **kw):
                tx_captured.append(kw)

        class _FakeTirexModel:
            def forecast(self, ts_items, prediction_length, output_type="numpy"):
                del output_type
                return [np.ones((9, prediction_length), dtype=np.float64) * 3.5 for _ in ts_items]

        with (
            mock.patch.dict(sys.modules, {"torch": _FakeTorch}),
            mock.patch.object(worker_main, "_load_tirex2", return_value=(_FakeTirexModel(), _FakeTs)),
        ):
            tx_fc, _ = worker_main._run_tsfm_batch(
                "tirex2",
                windows,
                {"targets": ["y0"], "horizons": [1, 4], "season_steps": 24},
                device="cpu",
                params={"batch_size": 4},
                origin_steps=np.array([100], dtype=np.int64),
                covariates=cov_2d,
                future_covariates=fcov_2d[:, :1],
            )
        self.assertEqual(tx_fc.shape, (1, 1, 2))
        self.assertAlmostEqual(float(tx_fc[0, 0, 1]), 3.5)
        self.assertEqual(len(tx_captured), 1)
        # 4 clock harmonics + 1 future covariate channel over L + H = 20 + 4 = 24 steps
        self.assertEqual(tx_captured[0]["future_covariates"].shape, (5, 24))
        # Unpaired past covariate ext_1 + non-target col_1 over L = 20 steps
        self.assertEqual(tx_captured[0]["past_covariates"].shape, (2, 20))
        with self.assertRaises(ValueError):
            worker_main._extract_tirex2_median(np.zeros((3, 7)), max_h=4)
        with self.assertRaises(ValueError):
            worker_main._run_tsfm_batch(
                "chronos2_cov",
                windows,
                {"targets": ["y0"], "horizons": [1, 4]},
                device="cpu",
                params={},
                covariates=np.zeros((3, 20, 1)),  # mismatched batch dim 3 != 1
            )

        # 2. _load_timesfm buckets max_context / max_horizon dynamically for large horizons/contexts
        compiled_cfgs: list[dict] = []

        class _FakeForecastConfig:
            def __init__(self, **kw):
                self.kw = kw

        class _FakeTimesFMModel:
            @classmethod
            def from_pretrained(cls, repo, device="cpu"):
                del repo, device
                return cls()

            def compile(self, cfg):
                compiled_cfgs.append(dict(cfg.kw))

        fake_tfm = types.SimpleNamespace(
            TimesFM_2p5_200M_torch=_FakeTimesFMModel,
            ForecastConfig=_FakeForecastConfig,
        )
        fake_torch = types.SimpleNamespace(set_float32_matmul_precision=lambda _p: None)
        worker_main._MODEL_CACHE.clear()
        worker_main._MODEL_HF_FALLBACK_INFO.clear()
        try:
            with mock.patch.dict(sys.modules, {"timesfm": fake_tfm, "torch": fake_torch}):
                worker_main._load_timesfm("cpu", max_context=600, max_horizon=48)
            self.assertEqual(len(compiled_cfgs), 1)
            self.assertGreaterEqual(compiled_cfgs[0]["max_context"], 600)
            self.assertGreaterEqual(compiled_cfgs[0]["max_horizon"], 48)
        finally:
            worker_main._MODEL_CACHE.clear()
            worker_main._MODEL_HF_FALLBACK_INFO.clear()

        # 3. tabm standalone saving uses pickle-free _fit_pytorch_tabm even if pytabkit is present
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "tabm_out"

            class _FakeTensor:
                def __init__(self, arr: np.ndarray) -> None:
                    self._arr = arr

                def detach(self):
                    return self

                def cpu(self):
                    return self

                def numpy(self):
                    return self._arr

            class _FakeNet:
                def state_dict(self):
                    return {"w": _FakeTensor(np.ones((2, 2), dtype=np.float32))}

            fake_entry = {
                "kind": "pytorch_tabm",
                "net": _FakeNet(),
                "device": "cpu",
                "med": np.zeros(2),
                "mean": np.zeros(2),
                "std": np.ones(2),
                "y_mean": np.zeros(1),
                "y_std": np.ones(1),
                "was_1d": True,
                "arch_cfg": {"in_features": 2, "out_dim": 1, "k_ensemble": 4, "hidden_dim": 8, "n_blocks": 1},
            }
            with mock.patch.object(worker_main, "_fit_pytorch_tabm", return_value=fake_entry) as mock_pt:
                saved = worker_main._save_standalone_artifact(
                    "tabm",
                    "tabular_regressor",
                    {"X_train": np.ones((10, 2)), "y_train": np.ones(10)},
                    out_dir,
                    device="cpu",
                    config={},
                    seed=0,
                )
            mock_pt.assert_called_once()
            self.assertTrue(saved["weights_filename"].endswith(".safetensors"))
            self.assertTrue(Path(saved["weights_path"]).is_file())

    def test_artifact_update_metrics_and_manifest_tamper_detection_and_http_400(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = ArtifactStore(root / "arts")
            m = store.save(
                name="tamper_test_v1",
                kind="tabular_regressor",
                trainer="builtin_ridge_mlp",
                weights={"w": np.array([1.0, 2.0], dtype=np.float64)},
                train_tasks=["t1"],
                max_stage=MAX_STAGE_STANDALONE,
            )
            digest = m["digest"]
            updated = store.update_metrics(digest, {"calibration_uq_mean": 0.42, "calibration_pre_mean": 0.38})
            self.assertEqual(updated["metrics"]["calibration_uq_mean"], 0.42)
            # Updating metrics preserves content-address integrity
            self.assertTrue(store.verify(digest, require_prefix_stage=True)["ok"])

            # Tampering manifest identity fields (e.g. train_tasks) on disk MUST fail verify()
            mpath = root / "arts" / digest / "manifest.json"
            tampered = json.loads(mpath.read_text(encoding="utf-8"))
            tampered["train_tasks"] = ["different_task"]
            mpath.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
            with self.assertRaisesRegex(ArtifactError, "identity digest mismatch"):
                store.verify(digest, require_prefix_stage=True)

            # HTTP RPC returns 400 cleanly for non-object JSON or malformed arrays_npz_b64
            broker = ModelBroker(
                device="cpu", cache=ModelCache(root / "cache"), artifacts=store, python_executable=sys.executable
            )
            try:
                sess = broker.register_http_session()
                headers = {"Authorization": f"Bearer {sess['token']}", "Content-Type": "application/json"}
                bad_payloads = (
                    b"[]",
                    json.dumps({"method": "fit_tabular", "arrays_npz_b64": "!!!not_b64!!!"}).encode(),
                )
                for bad_body in bad_payloads:
                    req = urllib.request.Request(f"{sess['url']}/v1/rpc", data=bad_body, headers=headers, method="POST")
                    with self.assertRaises(urllib.error.HTTPError) as err:
                        urllib.request.urlopen(req, timeout=5)
                    self.assertEqual(err.exception.code, 400)
                broker.unregister_http_session(sess["token"])
            finally:
                broker.close()

            # invalidate_capability_cache clears discover_runtime lru_cache
            from ecogym.episodes.sandbox import discover_runtime

            discover_runtime()
            self.assertGreaterEqual(discover_runtime.cache_info().currsize, 1)
            invalidate_capability_cache()
            self.assertEqual(discover_runtime.cache_info().currsize, 0)

    def test_catalog_hf_repos_and_strict_config_validation(self) -> None:
        self.assertEqual(MODEL_CATALOG["tabicl_v2"].repo_id, "jingang/TabICL")
        self.assertEqual(MODEL_CATALOG["tabpfn_25"].repo_id, "Prior-Labs/tabpfn_2_5")

        # Autonomous custom model IDs are accepted when training is enabled, rejected when training is off.
        validate_model_tools_config(
            ModelToolsConfig(
                model_tools_enabled=True,
                model_training_enabled=True,
                enabled_models=("custom_tide_v1",),
            )
        )
        with self.assertRaisesRegex(ValueError, "no active models"):
            validate_model_tools_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    model_training_enabled=False,
                    enabled_models=("custom_tide_v1",),
                )
            )
        with self.assertRaisesRegex(ValueError, "no active models"):
            validate_model_tools_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("chronos3_cov",),
                )
            )
        with self.assertRaisesRegex(ValueError, "no active models"):
            validate_model_tools_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    model_training_enabled=False,
                    enabled_models=("lightgbm",),
                )
            )

    def test_nonblocking_close_session_singleflight_warmup_and_startup_cancel(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        from ecogym.episodes.models.broker import _ResidentWorker

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Hung worker startup aborts quickly on cancel (never deadlocks)
            hung_script = root / "hung_start.py"
            hung_script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
            w_hung = _ResidentWorker(sys.executable, "cpu", root / "ipc_hung")
            w_hung._worker_script = hung_script
            cancel_ev = threading.Event()
            threading.Timer(0.15, cancel_ev.set).start()
            t0 = time.monotonic()
            try:
                with self.assertRaisesRegex(RuntimeError, "cancelled"):
                    w_hung.call({"op": "ping"}, timeout=15.0, cancel=cancel_ev)
                self.assertLess(time.monotonic() - t0, 2.0)
            finally:
                w_hung.stop()

            # 2. Non-blocking close_session never stalls behind a busy worker or kills it
            slow_script = root / "slow_worker.py"
            slow_script.write_text(
                "import json, sys, time\n"
                "SESS = {}\n"
                "sys.stdout.write(json.dumps({'op': 'ready'}) + '\\n'); sys.stdout.flush()\n"
                "for raw in sys.stdin:\n"
                "    msg = json.loads(raw)\n"
                "    op = msg.get('op')\n"
                "    if op == 'shutdown': break\n"
                "    if op == 'slow':\n"
                "        time.sleep(0.8)\n"
                "        res = {'done': True}\n"
                "    elif op == 'fit_fake':\n"
                "        SESS.setdefault(msg['session_id'], {})['h1'] = 1\n"
                "        res = {'handle': 'h1'}\n"
                "    elif op == 'close_session':\n"
                "        sids = msg.get('session_ids') or ([msg.get('session_id')] if msg.get('session_id') else [])\n"
                "        res = {'closed': sum(len(SESS.pop(s, {})) for s in sids)}\n"
                "    elif op == 'count':\n"
                "        res = {'sessions': sorted(SESS.keys())}\n"
                "    else:\n"
                "        res = {}\n"
                "    sys.stdout.write(json.dumps({'id': msg.get('id'), 'ok': True, 'result': res}) + '\\n')\n"
                "    sys.stdout.flush()\n",
                encoding="utf-8",
            )
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "c1"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                worker = broker._get_worker()
                worker._worker_script = slow_script
                worker.call({"op": "fit_fake", "session_id": "s_bg"}, timeout=5.0)
                broker._remember_handle("s_bg", "h1", {"kind": "tabular", "fp": "x"})

                # Start a 0.8s busy call in another thread
                done_slow: list[dict] = []

                def _run_slow() -> None:
                    done_slow.append(worker.call({"op": "slow"}, timeout=5.0))

                th = threading.Thread(target=_run_slow)
                th.start()
                time.sleep(0.1)

                # close_session must return immediately (< 0.25s) and MUST NOT kill the worker
                tc0 = time.monotonic()
                closed_now = broker.close_session("s_bg")
                self.assertEqual(closed_now, 0)
                self.assertLess(time.monotonic() - tc0, 0.25)
                # Empty session also returns immediately
                self.assertEqual(broker.close_session("never_had_handles"), 0)

                th.join(timeout=5.0)
                self.assertEqual(done_slow, [{"done": True}])
                self.assertTrue(worker.is_alive())
                # Next broker op flushes deferred close cleanly
                res_cnt, _ = broker._worker_call_with_arrays("count", {}, None, expect_out_arrays=False)
                self.assertEqual(res_cnt["sessions"], [])
            finally:
                broker.close()

            # 3. Singleflight warmup_stage_tsfm runs worker ONCE across 4 parallel threads & scopes LRU by cache root
            broker2 = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "c_sf1"),
                artifacts=ArtifactStore(root / "arts2"),
                python_executable=sys.executable,
            )
            try:
                call_count = 0
                count_lock = threading.Lock()

                def _fake_worker(op, meta, in_arrays=None, **kw):
                    nonlocal call_count
                    del op, meta, kw
                    time.sleep(0.15)
                    with count_lock:
                        call_count += 1
                    n_rows = in_arrays["batch_windows"].shape[0]
                    return {"guard": {}}, {"forecasts": np.ones((n_rows, 1, 2), dtype=np.float64) * call_count}

                fit_t = np.arange(0, 10, dtype=np.int64)
                fit_v = np.arange(10, dtype=np.float64)[:, None]
                st_t = np.arange(10, 15, dtype=np.int64)
                st_v = np.arange(10, 15, dtype=np.float64)[:, None]
                spec = {"targets": ["y"], "horizons": [1, 2]}

                def _do_warmup(_idx: int) -> dict:
                    return broker2.warmup_stage_tsfm(
                        "chronos3_cov",
                        stage="calibration_uq",
                        columns=["y"],
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=st_t,
                        stage_values=st_v,
                        step="1h",
                        spec=spec,
                        context_length=8,
                    )

                with mock.patch.object(broker2, "_worker_call_with_arrays", side_effect=_fake_worker):
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        outs = list(pool.map(_do_warmup, range(4)))
                    self.assertEqual(call_count, 1)
                    self.assertEqual(sum(1 for o in outs if o["cache_hit"]), 3)
                    self.assertEqual(sum(1 for o in outs if not o["cache_hit"]), 1)

                    # Distinct ModelCache root must NOT get a stale hit from c_sf1's in-memory LRU
                    other_cache = ModelCache(root / "c_sf2")
                    out_other = broker2.warmup_stage_tsfm(
                        "chronos3_cov",
                        stage="calibration_uq",
                        columns=["y"],
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=st_t,
                        stage_values=st_v,
                        step="1h",
                        spec=spec,
                        context_length=8,
                        cache=other_cache,
                    )
                    self.assertFalse(out_other["cache_hit"])
                    self.assertEqual(call_count, 2)
            finally:
                broker2.close()

    def test_interface_validation_runtime_artifact_isolation_and_shim_routing(self) -> None:
        from ecogym.evolution.pareto import extract_model_families

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = ArtifactStore(root / "arts")
            good_art = store.save(
                name="good_prefix_v1",
                kind="tabular_regressor",
                trainer="builtin_ridge_mlp",
                weights={"w": np.array([1.0], dtype=np.float64)},
                train_tasks=["t_train"],
                max_stage=MAX_STAGE_STANDALONE,
            )
            bad_stage_art = store.save(
                name="bad_stage_v1",
                kind="tabular_regressor",
                trainer="builtin_ridge_mlp",
                weights={"w": np.array([1.0], dtype=np.float64)},
                train_tasks=["t_train"],
                max_stage="validation",
            )
            holdout_art = store.save(
                name="holdout_leak_v1",
                kind="tabular_regressor",
                trainer="builtin_ridge_mlp",
                weights={"w": np.array([1.0], dtype=np.float64)},
                train_tasks=["t_holdout"],
                max_stage=MAX_STAGE_STANDALONE,
            )
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    enabled_models=("chronos3_cov", "lightgbm", "builtin_ridge_mlp"),
                ),
                artifacts=store,
                cache=ModelCache(root / "cache"),
                allowed_train_tasks=("t_train",),
                forbidden_tasks=("t_holdout",),
            )
            assert ctx is not None
            broker = ModelBroker(
                device="cpu", cache=ctx.cache, artifacts=store, python_executable=sys.executable
            )
            try:
                sess = broker.register_http_session(context=ctx)
                headers = {"Authorization": f"Bearer {sess['token']}", "Content-Type": "application/json"}

                # 1. Interface mismatch returns HTTP 400 cleanly (not 500)
                for bad_rpc in (
                    {"method": "forecast_tsfm", "payload": {"model_id": "lightgbm", "spec": {"targets": ["y"]}}},
                    {"method": "fit_tabular", "payload": {"model_id": "chronos3_cov"}},
                    {"method": "fit_sequence", "payload": {"trainer_id": "lightgbm", "spec": {"targets": ["y"]}}},
                ):
                    req = urllib.request.Request(
                        f"{sess['url']}/v1/rpc",
                        data=json.dumps(bad_rpc).encode(),
                        headers=headers,
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as err:
                        urllib.request.urlopen(req, timeout=5)
                    self.assertIn(err.exception.code, (400, 403))

                # Direct broker interface validation
                with self.assertRaisesRegex(ValueError, "cannot be used with forecast_tsfm"):
                    broker.forecast_tsfm("lightgbm", np.ones((10, 1)), {"targets": ["y"], "horizons": [1]})
                with self.assertRaisesRegex(ValueError, "cannot be used with fit_tabular"):
                    broker.fit_tabular("chronos3_cov", np.ones((10, 2)), np.ones(10))
                with self.assertRaisesRegex(ValueError, "cannot be used with fit_sequence"):
                    broker.fit_sequence("lightgbm", np.ones((10, 1)), {"targets": ["y"], "horizons": [1]})

                # 2. Runtime broker hides and rejects non-prefix and holdout-trained artifacts
                req_models = urllib.request.Request(f"{sess['url']}/v1/models", headers=headers)
                with urllib.request.urlopen(req_models, timeout=5) as resp:
                    listed = json.loads(resp.read().decode())["result"]["artifacts"]
                listed_digs = {a["digest"] for a in listed}
                self.assertEqual(listed_digs, {good_art["digest"]})

                for forbidden_dig in (bad_stage_art["digest"], holdout_art["digest"]):
                    body_bytes = json.dumps(
                        {"method": "load_artifact_tensors", "payload": {"digest": forbidden_dig}}
                    ).encode()
                    req_t = urllib.request.Request(
                        f"{sess['url']}/v1/rpc",
                        data=body_bytes,
                        headers=headers,
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as err:
                        urllib.request.urlopen(req_t, timeout=5)
                    self.assertEqual(err.exception.code, 400)

                # Same enforcement on Judge RPC
                j_res = broker.handle_judge_call(
                    "load_artifact_tensors",
                    {"digest": holdout_art["digest"]},
                    session_id="js1",
                    ipc_dir=root / "jipc",
                    stage="calibration_uq",
                    columns=["y"],
                    fit_time=np.arange(5, dtype=np.int64),
                    fit_values=np.ones((5, 1)),
                    stage_time=np.arange(5, 8, dtype=np.int64),
                    stage_values=np.ones((3, 1)),
                    step="1h",
                    spec={"targets": ["y"], "horizons": [1]},
                    position=0,
                    context=ctx,
                )
                self.assertFalse(j_res["ok"])
                self.assertIn("ArtifactError", str(j_res["error"]))
                broker.unregister_http_session(sess["token"])
            finally:
                broker.close()

            # 3. Client shim handles DataFrames with string "time" column and dict payload routing cleanly
            shim_path = install_pyshim(root / "ep")
            client = _load_module_from_path("_test_shim_df_routing", shim_path)

            class _MiniDataFrame:
                """Minimal pandas.DataFrame duck-type with a non-numeric string 'time' column."""

                def __init__(self, data: dict[str, list]) -> None:
                    self._data = data
                    self.columns = list(data.keys())

                def select_dtypes(self, include=None):
                    del include
                    num = {
                        k: v for k, v in self._data.items()
                        if all(isinstance(x, (int, float, bool)) for x in v)
                    }
                    return _MiniDataFrame(num)

                def __getitem__(self, cols):
                    return _MiniDataFrame({c: self._data[c] for c in cols})

                def to_numpy(self, dtype=None, copy=False):
                    del copy
                    return np.column_stack([np.asarray(self._data[c], dtype=dtype) for c in self.columns])

            df = _MiniDataFrame({
                "time": ["2025-01-01T00:00:00Z", "2025-01-01T01:00:00Z", "2025-01-01T02:00:00Z"],
                "exog": [10.0, 20.0, 30.0],
                "y": [1.0, 2.0, 3.0],
            })
            mat = client._to_numeric_matrix(df, {"targets": ["y"], "horizons": [1]})
            self.assertEqual(mat.shape, (3, 2))
            np.testing.assert_allclose(mat[:, 0], [1.0, 2.0, 3.0])
            np.testing.assert_allclose(mat[:, 1], [10.0, 20.0, 30.0])

            captured_calls: list[tuple[str, dict, dict | None]] = []

            def _fake_dispatch(method, payload, arrays=None):
                captured_calls.append((method, payload, arrays))
                if method == "predict_artifact" and payload.get("spec"):
                    return {"output_kind": "forecasts", "forecasts": {"t0": [1.0], "t1": [2.0]}}, {}
                return {"output_kind": "array"}, {"predictions": np.array([0.5])}

            with mock.patch.object(client, "_dispatch", side_effect=_fake_dispatch):
                # Column-dict with ndarray values + spec -> must pack both columns into history_tail!
                out_fc = client.predict_artifact(
                    "abc",
                    {"t0": np.array([1.0, 2.0]), "t1": np.array([3.0, 4.0])},
                    spec={"targets": ["t0", "t1"], "horizons": [1]},
                )
                self.assertEqual(out_fc, {"t0": [1.0], "t1": [2.0]})
                self.assertIn("history_tail", captured_calls[-1][2])
                self.assertEqual(captured_calls[-1][2]["history_tail"].shape, (2, 2))

                # Explicit X_test with plain Python list -> must convert to ndarray without crashing!
                out_arr = client.predict_artifact("abc", {"X_test": [[1.0, 2.0]]})
                self.assertEqual(out_arr.shape, (1,))
                self.assertEqual(captured_calls[-1][2]["X_test"].shape, (1, 2))

                with self.assertRaises(client.ModelToolError):
                    client.predict_artifact("abc", {})

            # 4. Two-pass AST scanner & pareto family extractor resolve constants, nested imports, and star imports
            tpl = root / "tpl_const"
            tpl.mkdir()
            (tpl / "predictor.py").write_text(
                "MODEL_ID = 'chronos3_cov'\n"
                "ARTIFACT_DIGEST = 'abcdef0123456789'\n"
                "class P:\n"
                "    def f(self, h, s):\n"
                "        from ecogym_models import *\n"
                "        _ = predict_artifact(ARTIFACT_DIGEST, h, spec=s)\n"
                "        return forecast_tsfm(MODEL_ID, h, s)\n",
                encoding="utf-8",
            )
            scan = scan_harness_model_tools(tpl)
            self.assertTrue(scan["imports_ecogym_models"])
            self.assertIn("chronos3_cov", scan["code_referenced_models"])
            self.assertIn("abcdef0123456789", scan["code_referenced_artifacts"])
            fams = extract_model_families(tpl, require_used=True)
            self.assertIn("tsfm_foundation", fams)
            self.assertIn("standalone_artifact", fams)

            # 5. Judge raw_history forecast_tsfm with non-subset target/horizon warms up req_spec (no mislabeling)
            broker_rh = ModelBroker(cache=ModelCache(root / "c_rh"), artifacts=ArtifactStore(root / "a_rh"))
            seen_specs: list[dict] = []

            def _fake_warmup(model_id, *, stage, columns, fit_time, fit_values, stage_time, stage_values, step, spec,
                             **kw):
                del model_id, stage, columns, fit_time, fit_values, stage_values, step, kw
                seen_specs.append(dict(spec))
                val = 100.0 if spec["targets"] == ["Tair"] else 999.0
                arr = np.full((len(stage_time), len(spec["targets"]), len(spec["horizons"])), val, dtype=np.float64)
                return {"forecasts": arr, "cache_hit": False}

            try:
                with mock.patch.object(broker_rh, "warmup_stage_tsfm", side_effect=_fake_warmup):
                    resp_exog = broker_rh.handle_judge_call(
                        "forecast_tsfm",
                        {"model_id": "chronos2_univar", "source": "raw_history",
                         "spec": {"targets": ["CO2air"], "horizons": [1]}},
                        session_id="s_rh",
                        ipc_dir=root / "ipc_rh",
                        stage="calibration_uq",
                        columns=["Tair", "CO2air"],
                        fit_time=np.arange(10),
                        fit_values=np.zeros((10, 2)),
                        stage_time=np.arange(10, 15),
                        stage_values=np.ones((5, 2)),
                        step="1h",
                        spec={"targets": ["Tair"], "horizons": [1]},
                        position=0,
                    )
                self.assertTrue(resp_exog["ok"], resp_exog)
                self.assertEqual(resp_exog["result"]["forecasts"], {"CO2air": [999.0]})
                self.assertEqual(seen_specs[-1]["targets"], ["CO2air"])
            finally:
                broker_rh.close()

    def test_small_tensor_inline_return_large_npz_fallback_and_predict_tabular_batch(self) -> None:
        from ecogym.episodes.models.broker import _serialize_judge_prediction

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "judge_run"
            shim_path = install_judge_shim(run_dir)
            ipc_dir = run_dir / IPC_DIRNAME

            # 1. Direct serialization boundary checks: <64KB inline (incl. NaN), >=64KB or inf -> .npz
            small_nan = np.array([[1.25, np.nan], [-3.5, 4.0]], dtype=np.float32)
            ser_small = _serialize_judge_prediction(small_nan, ipc_dir)
            self.assertIn("predictions_inline", ser_small)
            self.assertNotIn("result_ipc", ser_small)
            self.assertEqual(ser_small["shape"], [2, 2])
            self.assertEqual(ser_small["dtype"], "float32")
            # Strict JSON serialization (allow_nan=False) must succeed
            encoded_small = json.dumps(ser_small, allow_nan=False)
            self.assertIn("null", encoded_small)
            self.assertEqual(list(ipc_dir.glob("*.npz")), [])

            inf_arr = np.array([1.0, np.inf], dtype=np.float64)
            ser_inf = _serialize_judge_prediction(inf_arr, ipc_dir)
            self.assertIn("result_ipc", ser_inf)
            self.assertNotIn("predictions_inline", ser_inf)
            (ipc_dir / ser_inf["result_ipc"]).unlink()

            large_arr = np.arange(INLINE_IPC_MAX_BYTES // 8, dtype=np.float64)
            self.assertEqual(large_arr.nbytes, INLINE_IPC_MAX_BYTES)
            ser_large = _serialize_judge_prediction(large_arr, ipc_dir)
            self.assertIn("result_ipc", ser_large)
            self.assertNotIn("predictions_inline", ser_large)
            (ipc_dir / ser_large["result_ipc"]).unlink()

            # 2. End-to-end judge RPC + shim: inline small predictions, large .npz fallback,
            #    legacy result_ipc compatibility, predict_artifact inline, and predict_tabular_batch
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(model_tools_enabled=True, enabled_models=("builtin_ridge_mlp",)),
                cache=broker.cache,
                artifacts=broker.artifacts,
                broker=broker,
            )
            spec = {"targets": ["t0"], "horizons": [1]}
            rpc_log: list[tuple[str, dict]] = []

            class _RecordingJudgeRpc(types.ModuleType):
                def call(self, method: str, payload: dict) -> dict:
                    resp = broker.handle_judge_call(
                        method,
                        payload,
                        session_id="judge_p14",
                        ipc_dir=ipc_dir,
                        stage="model_selection",
                        columns=("t0",),
                        fit_time=np.arange(10, dtype=np.int64),
                        fit_values=np.zeros((10, 1)),
                        stage_time=np.arange(10, 15, dtype=np.int64),
                        stage_values=np.zeros((5, 1)),
                        step="1h",
                        spec=spec,
                        position=0,
                        context=ctx,
                    )
                    # Judge pipe strictly enforces allow_nan=False
                    json.dumps(resp, allow_nan=False)
                    rpc_log.append((method, resp))
                    return resp

            try:
                fake_rpc = _RecordingJudgeRpc("_ecogym_judge_rpc")
                env = {JUDGE_RPC_ENV: "1", JUDGE_IPC_DIR_ENV: str(ipc_dir)}
                with (
                    mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": fake_rpc}),
                    mock.patch.dict(os.environ, env, clear=False),
                ):
                    client = _load_module_from_path("_test_p14_judge_client", shim_path)
                    rng = np.random.default_rng(99)
                    x_a = rng.normal(size=(50, 4))
                    y_a = 2.5 * x_a[:, 0] - 1.0 * x_a[:, 1]
                    x_b = rng.normal(size=(50, 3))
                    y_b = np.column_stack([-1.5 * x_b[:, 0] + 0.5, x_b[:, 1] * 3.0])

                    ha = client.fit_tabular("builtin_ridge_mlp", x_a, y_a, config={"steps": 15})
                    hb = client.fit_tabular("builtin_ridge_mlp", x_b, y_b, config={"steps": 15})

                    # Small predict_tabular returns inline with zero resp_*.npz written
                    rpc_log.clear()
                    pa_small = client.predict_tabular(ha, x_a[:5])
                    self.assertEqual(pa_small.shape, (5,))
                    self.assertEqual(len(rpc_log), 1)
                    self.assertIn("predictions_inline", rpc_log[0][1]["result"])
                    self.assertNotIn("result_ipc", rpc_log[0][1]["result"])
                    self.assertEqual(list(ipc_dir.glob("*.npz")), [])

                    # Large predict_tabular (>=64KB output) uses result_ipc .npz fallback
                    rpc_log.clear()
                    big_x = np.tile(x_a[:10], (900, 1))  # 9000 rows -> 72000 bytes float64 predictions
                    pa_large = client.predict_tabular(ha, big_x)
                    self.assertEqual(pa_large.shape, (9000,))
                    self.assertIn("result_ipc", rpc_log[0][1]["result"])
                    self.assertNotIn("predictions_inline", rpc_log[0][1]["result"])
                    self.assertEqual(list(ipc_dir.glob("*.npz")), [])
                    np.testing.assert_allclose(pa_large[:5], pa_small)

                    # predict_artifact (small array output) also returns inline
                    art = broker.train_standalone(
                        name="inline_art",
                        kind="tabular_regressor",
                        trainer="builtin_ridge_mlp",
                        train_data={"X_train": x_a, "y_train": y_a},
                        train_tasks=["t1"],
                    )
                    rpc_log.clear()
                    art_small = client.predict_artifact(art["digest"], x_a[:4])
                    self.assertEqual(art_small.shape, (4,))
                    self.assertIn("predictions_inline", rpc_log[0][1]["result"])
                    self.assertNotIn("result_ipc", rpc_log[0][1]["result"])

                    # predict_tabular_batch: empty list -> 0 RPC calls
                    rpc_log.clear()
                    self.assertEqual(client.predict_tabular_batch([]), [])
                    self.assertEqual(len(rpc_log), 0)

                    # predict_tabular_batch: single item -> clean fallback to predict_tabular
                    rpc_log.clear()
                    single_out = client.predict_tabular_batch([(ha, x_a[:5])])
                    self.assertEqual(len(single_out), 1)
                    np.testing.assert_allclose(single_out[0], pa_small)
                    self.assertEqual(rpc_log[0][0], "predict_tabular")

                    # predict_tabular_batch: multi-handle, mixed shapes, dict + tuple items, duplicate item -> 1 RPC
                    rpc_log.clear()
                    batch_out = client.predict_tabular_batch([
                        (ha, x_a[5:8]),
                        {"handle": hb, "X_test": x_b[:4]},
                        (ha, x_a[5:8]),
                    ])
                    self.assertEqual(len(rpc_log), 1)
                    self.assertEqual(rpc_log[0][0], "predict_tabular_batch")
                    self.assertIn("predictions_inline_batch", rpc_log[0][1]["result"])
                    self.assertNotIn("result_ipc", rpc_log[0][1]["result"])
                    self.assertFalse(rpc_log[0][1]["cache_hit"])
                    self.assertEqual(len(batch_out), 3)
                    self.assertEqual(batch_out[0].shape, (3,))
                    self.assertEqual(batch_out[1].shape, (4, 2))
                    np.testing.assert_allclose(batch_out[0], batch_out[2])
                    # Mutating batch_out[0] must not mutate batch_out[2]
                    orig0 = batch_out[0].copy()
                    batch_out[0][0] = -9999.0
                    np.testing.assert_allclose(batch_out[2], orig0)

                    # Repeated batch hits shared LRU cache
                    rpc_log.clear()
                    batch_cached = client.predict_tabular_batch([
                        (ha, x_a[5:8]),
                        (hb, x_b[:4]),
                    ])
                    self.assertTrue(rpc_log[0][1]["cache_hit"])
                    np.testing.assert_allclose(batch_cached[0], orig0)
                    np.testing.assert_allclose(batch_cached[1], batch_out[1])

                    # Large batch (>= 64KB total output) falls back to ONE top-level result_ipc .npz
                    rpc_log.clear()
                    big_batch = client.predict_tabular_batch([
                        (ha, big_x[:5000]),
                        (ha, big_x[5000:]),
                    ])
                    self.assertEqual(len(rpc_log), 1)
                    self.assertIn("result_ipc", rpc_log[0][1]["result"])
                    self.assertNotIn("predictions_inline_batch", rpc_log[0][1]["result"])
                    self.assertEqual(big_batch[0].shape, (5000,))
                    self.assertEqual(big_batch[1].shape, (4000,))
                    self.assertEqual(list(ipc_dir.glob("*.npz")), [])

                    # Unknown handle raises ModelToolError cleanly
                    with self.assertRaises(client.ModelToolError):
                        client.predict_tabular_batch([(ha, x_a[:2]), ("tab_does_not_exist", x_a[:2])])

                # 3. Backward compatibility: shim still decodes legacy result_ipc even for small arrays
                class _LegacyNpcRpc(types.ModuleType):
                    def call(self, method: str, payload: dict) -> dict:
                        del method, payload
                        fname = "legacy_resp.npz"
                        np.savez(ipc_dir / fname, predictions=np.array([7.0, 8.0], dtype=np.float64))
                        return {"ok": True, "result": {"result_ipc": fname}}

                with (
                    mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": _LegacyNpcRpc("_ecogym_judge_rpc")}),
                    mock.patch.dict(os.environ, env, clear=False),
                ):
                    client_leg = _load_module_from_path("_test_p14_legacy_client", shim_path)
                    leg_pred = client_leg.predict_tabular("h_any", np.zeros((2, 3)))
                    np.testing.assert_allclose(leg_pred, [7.0, 8.0])
                    self.assertEqual(list(ipc_dir.glob("*.npz")), [])

                # 4. HTTP broker predict_tabular_batch dispatch roundtrip (in-process _dispatch_http_rpc)
                from ecogym.episodes.models.broker import _decode_npz_b64, _encode_npz_b64

                sess = broker.register_http_session(context=ctx)
                try:
                    with broker._http_lock:
                        http_sess = broker._http_sessions[sess["token"]]
                    st_fit, body_fit = broker._dispatch_http_rpc(
                        {
                            "method": "fit_tabular",
                            "payload": {"model_id": "builtin_ridge_mlp", "config": {"steps": 10}},
                            "arrays_npz_b64": _encode_npz_b64({"X_train": x_a, "y_train": y_a}),
                        },
                        http_sess,
                    )
                    self.assertEqual(st_fit, 200, body_fit)
                    hh = body_fit["result"]["handle"]
                    st_b, body_b = broker._dispatch_http_rpc(
                        {
                            "method": "predict_tabular_batch",
                            "payload": {"handles": [hh, hh]},
                            "arrays_npz_b64": _encode_npz_b64({"X_0": x_a[:3], "X_1": x_a[3:7]}),
                        },
                        http_sess,
                    )
                    self.assertEqual(st_b, 200, body_b)
                    self.assertEqual(body_b["result"]["count"], 2)
                    dec = _decode_npz_b64(body_b["arrays_npz_b64"])
                    self.assertEqual(dec["pred_0"].shape, (3,))
                    self.assertEqual(dec["pred_1"].shape, (4,))

                    # Exercise client_shim._call_http_broker + predict_tabular_batch via mocked urlopen
                    pyshim_path = install_pyshim(root / "ep_http")
                    http_client = _load_module_from_path("_test_p14_http_client", pyshim_path)

                    class _FakeUrlResp:
                        def __init__(self, raw: bytes) -> None:
                            self._raw = raw

                        def __enter__(self):
                            return self

                        def __exit__(self, *args):
                            return False

                        def read(self) -> bytes:
                            return self._raw

                    def _fake_urlopen(req_obj, timeout=None):
                        del timeout
                        req_json = json.loads(req_obj.data.decode("utf-8"))
                        _status, resp_body = broker._dispatch_http_rpc(req_json, http_sess)
                        return _FakeUrlResp(json.dumps(resp_body, allow_nan=False).encode("utf-8"))

                    http_env = {BROKER_URL_ENV: sess["url"], BROKER_TOKEN_ENV: sess["token"], JUDGE_RPC_ENV: "0"}
                    with (
                        mock.patch.dict(os.environ, http_env, clear=False),
                        mock.patch.object(http_client.urllib.request, "urlopen", side_effect=_fake_urlopen),
                    ):
                        http_preds = http_client.predict_tabular_batch([(hh, x_a[:3]), (hh, x_a[3:7])])
                        self.assertEqual(len(http_preds), 2)
                        np.testing.assert_allclose(http_preds[0], dec["pred_0"])
                        np.testing.assert_allclose(http_preds[1], dec["pred_1"])
                finally:
                    broker.unregister_http_session(sess["token"])
            finally:
                broker.close()


if __name__ == "__main__":
    unittest.main()
