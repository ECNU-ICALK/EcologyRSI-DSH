"""V44 WS-A regression tests: Mode B HF fallback reachability, severe-OOD safety gate, and SDK weight helper.

Covers:
1. [P0 · PF2-1] ``broker._record_hf_catalog_fallback_provenance`` + ``acquire.AcquiredResourceRegistry``:
   - ``sandbox_accessible`` and ``storage_scope`` persisted accurately for host-cache vs acquired-dir paths
   - Lazy inference of ``sandbox_accessible`` / ``storage_scope`` on legacy registry entries lacking the keys
   - Offline non-network ``capability_probe`` populated on host HF fallback records (including HF snapshot symlinks)
   - Healing of legacy V42 0-byte / ``capability_probe=None`` fallback stubs
2. [P0 · PF2-2] ``policy_contract.evaluate_artifact_inference_safety`` + ``broker._list_compliant_artifacts``:
   - Scale-invariant, domain-agnostic severe-OOD fail-closed guard blocking short-panel sequence collapses
   - Sign-inversion (``blend_stepdown_reason="pre_uq_sign_inversion"``) + drop > 0.10 fail-closed guard
   - Online adaptation rescue when OOD collapse is cleanly resolved vs rejected when unresolved/marginal
   - Zero regression on healthy artifacts (TabM, V40 RealMLP replay, high-skill models, strong sequence models)
3. [P2 · NR-7a] ``sandbox_py.find_acquired_model_dir`` & embedded ``ecogym_train_sdk.find_acquired_model_dir``:
   - Canonical ``ECOGYM_ACQUIRED_MODELS_DIR/<org>__<name>`` & registry lookup (including pinned revisions)
   - Host-cache exclusion (``sandbox_accessible=False`` & external ``local_path``), 0-file stub rejection,
     escaping symlink rejection, and path-traversal input rejection
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from ecogym.episodes.models import acquire as acquire_mod
from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import cache as cache_mod
from ecogym.episodes.models import catalog as catalog_mod
from ecogym.episodes.models import policy_contract as pc_mod
from ecogym.episodes.models import sandbox_py as sandbox_py_mod


class TestV44PF21HostCatalogFallbackReachabilityAndProbe(unittest.TestCase):
    """PF2-1: host_catalog_hf_fallback records sandbox_accessible, storage_scope, and offline capability_probe."""

    def test_hf_fallback_outside_acquired_dir_sets_sandbox_accessible_false_and_probes_offline(self) -> None:
        fake_chronos = types.ModuleType("chronos")
        fake_chronos.__version__ = "3.0.0"  # type: ignore[attr-defined]
        fake_chronos.BaseChronosPipeline = type("BaseChronosPipeline", (), {})  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_dir = root / "acquired_models"
            hf_hub = root / "hf_hub"
            model_cache = hf_hub / "models--amazon--chronos-3-small"
            blobs_dir = model_cache / "blobs"
            snap_dir = model_cache / "snapshots" / "rev_abc"
            blobs_dir.mkdir(parents=True)
            snap_dir.mkdir(parents=True)

            blob_w = blobs_dir / "1111aaaa"
            blob_cfg = blobs_dir / "2222bbbb"
            blob_w.write_bytes(b"W" * 1024)
            blob_cfg.write_text(json.dumps({"model_type": "chronos3"}), encoding="utf-8")

            (snap_dir / "model.safetensors").symlink_to(Path("..") / ".." / "blobs" / "1111aaaa")
            (snap_dir / "config.json").symlink_to(Path("..") / ".." / "blobs" / "2222bbbb")
            (snap_dir / "dup.safetensors").symlink_to(Path("..") / ".." / "blobs" / "1111aaaa")
            outside = root / "outside_escape.safetensors"
            outside.write_bytes(b"X" * 4096)
            (snap_dir / "escape.safetensors").symlink_to(outside)

            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=cache_mod.ModelCache(root / "cache"),
                artifacts=artifacts_mod.ArtifactStore(root / "arts"),
                python_executable=None,
            )
            try:
                with (
                    mock.patch.dict(sys.modules, {"chronos": fake_chronos}),
                    mock.patch.dict(
                        os.environ,
                        {
                            "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir),
                            "HF_HUB_CACHE": str(hf_hub),
                            "HF_HUB_OFFLINE": "1",
                        },
                        clear=False,
                    ),
                    mock.patch.object(broker_mod, "resolve_model_python", return_value=None),
                    mock.patch.object(acquire_mod, "_resolve_hf_subprocess_python", return_value=None),
                ):
                    guard = {
                        "hf_fallback_provenance": {
                            "repo_id": "amazon/chronos-3-small",
                            "source": "hf_hub_fallback",
                            "local_path": str(snap_dir),
                            "resolved_revision": "rev_abc",
                            "device": "cpu",
                        }
                    }
                    rec = broker._record_hf_catalog_fallback_provenance(guard, model_id="chronos3_cov")
                    self.assertIsNotNone(rec)
                    assert rec is not None
                    self.assertFalse(rec["sandbox_accessible"])
                    self.assertEqual(rec["storage_scope"], "host_hf_cache_only")
                    self.assertEqual(rec["files_count"], 2)
                    self.assertEqual(rec["size_bytes"], 1024 + blob_cfg.stat().st_size)

                    cap = rec.get("capability_probe")
                    self.assertIsInstance(cap, dict)
                    assert isinstance(cap, dict)
                    self.assertTrue(cap["companion_importable"])
                    self.assertEqual(cap["companion_version"], "3.0.0")
                    self.assertTrue(cap["loader_matched"])
                    self.assertTrue(cap["has_weight_files"])
                    self.assertEqual(cap["weight_files_count"], 1)
                    self.assertTrue(cap["has_config_json"])
                    self.assertEqual(cap["config_model_type"], "chronos3")
                    self.assertTrue(cap["invocable_now"])
                    self.assertEqual(cap["blocking_reasons"], [])

                    # Persisted in registry.json cleanly
                    saved = acquire_mod.AcquiredResourceRegistry(acq_dir).get_model("amazon/chronos-3-small")
                    self.assertIsNotNone(saved)
                    assert saved is not None
                    self.assertFalse(saved["sandbox_accessible"])
                    self.assertEqual(saved["storage_scope"], "host_hf_cache_only")
                    self.assertTrue(saved["capability_probe"]["companion_importable"])
                    self.assertTrue(saved["capability_probe"]["invocable_now"])
            finally:
                broker.close()

    def test_hf_fallback_inside_acquired_dir_sets_sandbox_accessible_true(self) -> None:
        fake_chronos = types.ModuleType("chronos")
        fake_chronos.__version__ = "2.2.2"  # type: ignore[attr-defined]
        fake_chronos.Chronos2Pipeline = type("Chronos2Pipeline", (), {})  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_dir = root / "acquired_models"
            model_dir = acq_dir / "amazon__chronos-2"
            model_dir.mkdir(parents=True)
            (model_dir / "model.safetensors").write_bytes(b"Z" * 256)
            (model_dir / "config.json").write_text(json.dumps({"model_type": "chronos2"}), encoding="utf-8")

            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=cache_mod.ModelCache(root / "cache"),
                artifacts=artifacts_mod.ArtifactStore(root / "arts"),
                python_executable=None,
            )
            try:
                with (
                    mock.patch.dict(sys.modules, {"chronos": fake_chronos}),
                    mock.patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir)}, clear=False),
                    mock.patch.object(broker_mod, "resolve_model_python", return_value=None),
                    mock.patch.object(acquire_mod, "_resolve_hf_subprocess_python", return_value=None),
                ):
                    guard = {
                        "hf_fallback_provenance": {
                            "repo_id": "amazon/chronos-2",
                            "source": "hf_hub_fallback",
                            "local_path": str(model_dir),
                            "resolved_revision": "rev2",
                            "device": "cpu",
                        }
                    }
                    rec = broker._record_hf_catalog_fallback_provenance(guard, model_id="chronos2_cov")
                    self.assertIsNotNone(rec)
                    assert rec is not None
                    self.assertTrue(rec["sandbox_accessible"])
                    self.assertEqual(rec["storage_scope"], "acquired_models_dir")
                    self.assertTrue(rec["capability_probe"]["companion_importable"])
                    self.assertTrue(rec["capability_probe"]["invocable_now"])
            finally:
                broker.close()

    def test_hf_fallback_empty_local_path_nonexistent_dir_marks_host_cache_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_dir = root / "acquired_models"
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=cache_mod.ModelCache(root / "cache"),
                artifacts=artifacts_mod.ArtifactStore(root / "arts"),
                python_executable=None,
            )
            try:
                with (
                    mock.patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir)}, clear=False),
                    mock.patch.object(broker_mod, "resolve_model_python", return_value=None),
                    mock.patch.object(acquire_mod, "_resolve_hf_subprocess_python", return_value=None),
                ):
                    guard = {
                        "hf_fallback_provenance": {
                            "repo_id": "amazon/chronos-2",
                            "source": "hf_hub_fallback",
                            "local_path": "",
                        }
                    }
                    rec = broker._record_hf_catalog_fallback_provenance(guard, model_id="chronos2_cov")
                    self.assertIsNotNone(rec)
                    assert rec is not None
                    self.assertFalse(rec["sandbox_accessible"])
                    self.assertEqual(rec["storage_scope"], "host_hf_cache_only")
                    self.assertIsInstance(rec.get("capability_probe"), dict)
            finally:
                broker.close()

    def test_legacy_registry_entries_lazily_infer_sandbox_accessible_and_broker_heals_v42_stub(self) -> None:
        fake_chronos = types.ModuleType("chronos")
        fake_chronos.__version__ = "2.2.2"  # type: ignore[attr-defined]
        fake_chronos.Chronos2Pipeline = type("Chronos2Pipeline", (), {})  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_dir = root / "acquired_models"
            acq_dir.mkdir(parents=True)
            in_root_dir = acq_dir / "org__in-root"
            in_root_dir.mkdir()
            (in_root_dir / "weights.safetensors").write_bytes(b"A" * 64)

            relocated_dir = acq_dir / "org__relocated"
            relocated_dir.mkdir()
            (relocated_dir / "weights.safetensors").write_bytes(b"B" * 64)

            hf_snap = root / "hf_hub" / "models--amazon--chronos-2" / "snapshots" / "rev_old"
            hf_snap.mkdir(parents=True)
            (hf_snap / "model.safetensors").write_bytes(b"C" * 512)

            legacy_registry = {
                "schema": "ecogym.acquired-resources/1",
                "updated_at": "2026-12-30T00:00:00+00:00",
                "packages": {},
                "models": {
                    "amazon/chronos-2": {
                        "repo_id": "amazon/chronos-2",
                        "local_path": str(hf_snap),
                        "rel_path": "amazon__chronos-2",
                        "size_bytes": 0,
                        "files_count": 0,
                        "reason": "host_catalog_hf_fallback:chronos2_cov",
                    },
                    "org/in-root": {
                        "repo_id": "org/in-root",
                        "local_path": str(in_root_dir),
                        "rel_path": "org__in-root",
                        "size_bytes": 64,
                        "files_count": 1,
                        "reason": "download",
                    },
                    "org/relocated": {
                        "repo_id": "org/relocated",
                        "local_path": "/nonexistent/old_vm/acquired_models/org__relocated",
                        "rel_path": "org__relocated",
                        "size_bytes": 64,
                        "files_count": 1,
                        "reason": "download",
                    },
                },
                "failed_packages": {},
            }
            (acq_dir / "registry.json").write_text(json.dumps(legacy_registry), encoding="utf-8")

            reg = acquire_mod.AcquiredResourceRegistry(acq_dir)
            m_host = reg.get_model("amazon/chronos-2")
            m_in = reg.get_model("org/in-root")
            m_rel = reg.get_model("org/relocated")
            assert m_host is not None and m_in is not None and m_rel is not None

            # Lazy inference on legacy entries lacking sandbox_accessible / storage_scope
            self.assertFalse(m_host["sandbox_accessible"])
            self.assertEqual(m_host["storage_scope"], "host_hf_cache_only")
            self.assertTrue(m_in["sandbox_accessible"])
            self.assertEqual(m_in["storage_scope"], "acquired_models_dir")
            self.assertTrue(m_rel["sandbox_accessible"])
            self.assertEqual(m_rel["storage_scope"], "acquired_models_dir")

            # Broker heals legacy 0-byte host_catalog_hf_fallback stub lacking capability_probe once
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=cache_mod.ModelCache(root / "cache"),
                artifacts=artifacts_mod.ArtifactStore(root / "arts"),
                python_executable=None,
            )
            try:
                with (
                    mock.patch.dict(sys.modules, {"chronos": fake_chronos}),
                    mock.patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir)}, clear=False),
                    mock.patch.object(broker_mod, "resolve_model_python", return_value=None),
                    mock.patch.object(acquire_mod, "_resolve_hf_subprocess_python", return_value=None),
                ):
                    guard = {
                        "hf_fallback_provenance": {
                            "repo_id": "amazon/chronos-2",
                            "source": "hf_hub_fallback",
                            "local_path": str(hf_snap),
                            "resolved_revision": "rev_old",
                        }
                    }
                    healed = broker._record_hf_catalog_fallback_provenance(guard, model_id="chronos2_cov")
                    self.assertIsNotNone(healed)
                    assert healed is not None
                    self.assertEqual(healed["size_bytes"], 512)
                    self.assertEqual(healed["files_count"], 1)
                    self.assertFalse(healed["sandbox_accessible"])
                    self.assertEqual(healed["storage_scope"], "host_hf_cache_only")
                    self.assertTrue(healed["capability_probe"]["companion_importable"])
                    # Second call remains idempotent
                    self.assertIsNone(broker._record_hf_catalog_fallback_provenance(guard, model_id="chronos2_cov"))
            finally:
                broker.close()

            # Overwriting host_cache_only entry via real acquisition into acq_dir upgrades sandbox_accessible -> True
            dl_dir = acq_dir / "amazon__chronos-2"
            dl_dir.mkdir()
            (dl_dir / "model.safetensors").write_bytes(b"D" * 1024)
            upgraded = reg.record_model(
                "amazon/chronos-2",
                local_path=dl_dir,
                resolved_revision="rev_old",
                size_bytes=1024,
                files_count=1,
                reason="download_model_weights",
            )
            self.assertTrue(upgraded["sandbox_accessible"])
            self.assertEqual(upgraded["storage_scope"], "acquired_models_dir")

    def test_hf_fallback_uses_offline_probe_capabilities_when_weight_probe_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_dir = root / "acquired_models"
            hf_snap = root / "hf_snap"
            hf_snap.mkdir()
            (hf_snap / "model.safetensors").write_bytes(b"Q" * 128)

            fake_caps = {
                "hardware": {
                    "effective_device": "cuda",
                    "cuda_available": True,
                    "cuda_sm_major": 8,
                    "cuda_sm_minor": 9,
                },
                "models": {
                    "chronos3_cov": {"status": "ready", "missing_packages": [], "reason": "Ready on cuda"},
                },
            }
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=cache_mod.ModelCache(root / "cache"),
                artifacts=artifacts_mod.ArtifactStore(root / "arts"),
                python_executable=None,
            )
            try:
                with (
                    mock.patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir)}, clear=False),
                    mock.patch.object(acquire_mod, "probe_acquired_weights_contract", side_effect=RuntimeError("boom")),
                    mock.patch.object(catalog_mod, "probe_capabilities", return_value=fake_caps),
                ):
                    guard = {
                        "hf_fallback_provenance": {
                            "repo_id": "amazon/chronos-3-small",
                            "source": "hf_hub_fallback",
                            "local_path": str(hf_snap),
                            "resolved_revision": "rev9",
                        }
                    }
                    rec = broker._record_hf_catalog_fallback_provenance(guard, model_id="chronos3_cov")
                    self.assertIsNotNone(rec)
                    assert rec is not None
                    self.assertFalse(rec["sandbox_accessible"])
                    self.assertEqual(rec["storage_scope"], "host_hf_cache_only")
                    self.assertTrue(rec["capability_probe"]["companion_importable"])
                    self.assertTrue(rec["capability_probe"]["invocable_now"])
                    self.assertEqual(rec["capability_probe"]["device"], "cuda")
            finally:
                broker.close()


class TestV44PF22SevereOODShortPanelSafetyGate(unittest.TestCase):
    """PF2-2: Scale-invariant, domain-agnostic severe-OOD guard in evaluate_artifact_inference_safety & broker."""

    def test_blocks_v42_short_panel_sequence_overfit_artifacts_with_marginal_local_gain(self) -> None:
        # Exact pre/uq/gain signatures observed in Round-2 audit (all 4 regressed 100% on hidden evaluation).
        collapsed_cases = [
            ("glv_ude_cid", 0.2910, 0.1735, 0.0066),
            ("sciml_mirnn", 0.3208, 0.1976, 0.0134),
            ("sciml_nsmude", 0.2692, 0.1444, 0.0036),
            ("pooled_dlinear", 0.2592, 0.1508, 0.0056),
        ]
        for label, pre_m, uq_m, gain in collapsed_cases:
            with self.subTest(model=label):
                res = pc_mod.evaluate_artifact_inference_safety(
                    action_policy_enforced=True,
                    control_blind=False,
                    blend_uq_gain=gain,
                    probe_passed=True,
                    tasks_have_probes=True,
                    calibration_pre_mean=pre_m,
                    calibration_uq_mean=uq_m,
                    blend_w=0.20,
                )
                self.assertFalse(res["safe_for_inference"], f"{label} should fail closed: {res}")
                self.assertTrue(res["severe_ood_overfit"])
                self.assertTrue(res["severe_ood_blocked"])
                self.assertFalse(res["online_adapt_rescued"])
                self.assertIn("severe_ood_overfit_marginal_gain", res["unsafe_reasons"])

    def test_blocks_pre_uq_sign_inversion_with_drop_over_0_10_even_on_larger_gain(self) -> None:
        # Relative drop = 0.12 / 0.50 = 24% (< 35%) and gain = +0.020 (>= 0.015),
        # yet pre_uq_sign_inversion + drop > 0.10 MUST still fail closed!
        res_reason = pc_mod.evaluate_artifact_inference_safety(
            action_policy_enforced=True,
            control_blind=False,
            blend_uq_gain=0.020,
            probe_passed=True,
            tasks_have_probes=True,
            calibration_pre_mean=0.50,
            calibration_uq_mean=0.38,
            blend_w=0.20,
            blend_stepdown_reason="pre_uq_sign_inversion",
        )
        self.assertFalse(res_reason["safe_for_inference"])
        self.assertTrue(res_reason["severe_ood_blocked"])
        self.assertIn("severe_ood_overfit_marginal_gain", res_reason["unsafe_reasons"])

        res_flag = pc_mod.evaluate_artifact_inference_safety(
            action_policy_enforced=True,
            control_blind=False,
            blend_uq_gain=0.020,
            probe_passed=True,
            tasks_have_probes=True,
            calibration_pre_mean=0.50,
            calibration_uq_mean=0.38,
            blend_w=0.20,
            pre_uq_sign_inversion=True,
        )
        self.assertFalse(res_flag["safe_for_inference"])
        self.assertIn("severe_ood_overfit_marginal_gain", res_flag["unsafe_reasons"])

        # Mild drop (<= 0.10) with sign-inversion stepdown does NOT trigger severe OOD block
        res_mild = pc_mod.evaluate_artifact_inference_safety(
            action_policy_enforced=True,
            control_blind=False,
            blend_uq_gain=0.012,
            probe_passed=True,
            tasks_have_probes=True,
            calibration_pre_mean=0.30,
            calibration_uq_mean=0.25,
            blend_w=0.20,
            blend_stepdown_reason="pre_uq_sign_inversion",
        )
        self.assertTrue(res_mild["safe_for_inference"])
        self.assertFalse(res_mild["severe_ood_overfit"])

    def test_preserves_healthy_models_and_scale_invariance(self) -> None:
        # 1) Healthy TabM (drop=0.0736 <= 0.10, gain=+0.0162)
        tabm = pc_mod.evaluate_artifact_inference_safety(
            action_policy_enforced=True,
            control_blind=False,
            blend_uq_gain=0.0162,
            probe_passed=True,
            tasks_have_probes=True,
            calibration_pre_mean=0.2654,
            calibration_uq_mean=0.1918,
            blend_w=0.65,
        )
        self.assertTrue(tabm["safe_for_inference"])
        self.assertFalse(tabm["severe_ood_overfit"])

        # 2) V40 RealMLP replay (drop=0.14, 0.14/0.45 = 31.1% <= 35%, capped gain=+0.0116)
        realmlp = pc_mod.evaluate_artifact_inference_safety(
            action_policy_enforced=True,
            control_blind=False,
            blend_uq_gain=-0.0021,
            probe_passed=True,
            tasks_have_probes=True,
            calibration_pre_mean=0.45,
            calibration_uq_mean=0.31,
            blend_w=0.50,
            blend_weight_curve=[
                {"w": 0.10, "uq_gain": 0.0062},
                {"w": 0.20, "uq_gain": 0.0116},
                {"w": 0.50, "uq_gain": -0.0021},
            ],
        )
        self.assertTrue(realmlp["safe_for_inference"])
        self.assertAlmostEqual(realmlp["recommended_blend_w"], 0.20, places=4)
        self.assertAlmostEqual(realmlp["effective_blend_uq_gain"], 0.0116, places=4)

        # 3) Strong well-generalizing sequence model (large drop > 35%, BUT strong gain >= 0.015 & no sign inversion)
        strong_seq = pc_mod.evaluate_artifact_inference_safety(
            action_policy_enforced=True,
            control_blind=False,
            blend_uq_gain=0.022,
            probe_passed=True,
            tasks_have_probes=True,
            calibration_pre_mean=0.30,
            calibration_uq_mean=0.18,
            blend_w=0.20,
        )
        self.assertTrue(strong_seq["safe_for_inference"])
        self.assertFalse(strong_seq["severe_ood_blocked"])

        # 4) INV-3 scale invariance: high-skill mild relative drop (15.3%) passes; severe relative drop (41.2%) blocks
        high_ok = pc_mod.evaluate_artifact_inference_safety(
            action_policy_enforced=True,
            control_blind=False,
            blend_uq_gain=0.010,
            probe_passed=True,
            tasks_have_probes=True,
            calibration_pre_mean=0.85,
            calibration_uq_mean=0.72,
            blend_w=0.20,
        )
        self.assertTrue(high_ok["safe_for_inference"])

        high_collapse = pc_mod.evaluate_artifact_inference_safety(
            action_policy_enforced=True,
            control_blind=False,
            blend_uq_gain=0.008,
            probe_passed=True,
            tasks_have_probes=True,
            calibration_pre_mean=0.85,
            calibration_uq_mean=0.50,
            blend_w=0.20,
        )
        self.assertFalse(high_collapse["safe_for_inference"])
        self.assertIn("severe_ood_overfit_marginal_gain", high_collapse["unsafe_reasons"])

        # 5) INV-3 low-skill collapse using floor 0.15 (0.35 * max(0.08, 0.15) = 0.0525 < 0.12)
        low_collapse = pc_mod.evaluate_artifact_inference_safety(
            action_policy_enforced=True,
            control_blind=False,
            blend_uq_gain=0.005,
            probe_passed=True,
            tasks_have_probes=True,
            calibration_pre_mean=0.08,
            calibration_uq_mean=-0.04,
            blend_w=0.20,
        )
        self.assertFalse(low_collapse["safe_for_inference"])
        self.assertIn("severe_ood_overfit_marginal_gain", low_collapse["unsafe_reasons"])

    def test_online_adaptation_rescues_only_when_ood_collapse_is_cleanly_resolved(self) -> None:
        base_kw = dict(
            action_policy_enforced=True,
            control_blind=False,
            blend_uq_gain=0.004,
            probe_passed=True,
            tasks_have_probes=True,
            calibration_pre_mean=0.29,
            calibration_uq_mean=0.17,
            blend_w=0.20,
        )
        # 1) Marginal online-adapted gain (< 0.015) without resolved pre/uq -> stays blocked
        still_marginal = pc_mod.evaluate_artifact_inference_safety(
            **base_kw,
            online_adapted_uq_gain=0.007,
        )
        self.assertFalse(still_marginal["safe_for_inference"])
        self.assertFalse(still_marginal["online_adapt_rescued"])
        self.assertIn("severe_ood_overfit_marginal_gain", still_marginal["unsafe_reasons"])

        # 2) Strong online-adapted gain (>= 0.015 and strictly > frozen) -> rescued!
        strong_adapt = pc_mod.evaluate_artifact_inference_safety(
            **base_kw,
            online_adapted_uq_gain=0.022,
        )
        self.assertTrue(strong_adapt["safe_for_inference"])
        self.assertTrue(strong_adapt["online_adapt_rescued"])
        self.assertEqual(strong_adapt["unsafe_reasons"], [])

        # 3) Adapted pre/uq eliminates the OOD collapse (drop=0.04) with positive gain -> rescued!
        resolved_drop = pc_mod.evaluate_artifact_inference_safety(
            **base_kw,
            online_adapted_uq_gain=0.010,
            online_adapted_pre_mean=0.28,
            online_adapted_uq_mean=0.24,
        )
        self.assertTrue(resolved_drop["safe_for_inference"])
        self.assertTrue(resolved_drop["online_adapt_rescued"])

        # 4) Adapted pre/uq STILL severely collapsed with marginal gain -> stays blocked!
        unresolved_drop = pc_mod.evaluate_artifact_inference_safety(
            **base_kw,
            online_adapted_uq_gain=0.010,
            online_adapted_pre_mean=0.30,
            online_adapted_uq_mean=0.16,
        )
        self.assertFalse(unresolved_drop["safe_for_inference"])
        self.assertFalse(unresolved_drop["online_adapt_rescued"])

        # 5) Sign-inversion artifact rescued only when adapted pre/uq eliminates severe drop
        sign_inv_resolved = pc_mod.evaluate_artifact_inference_safety(
            **base_kw,
            blend_stepdown_reason="pre_uq_sign_inversion",
            online_adapted_uq_gain=0.018,
            online_adapted_pre_mean=0.27,
            online_adapted_uq_mean=0.24,
        )
        self.assertTrue(sign_inv_resolved["safe_for_inference"])
        self.assertTrue(sign_inv_resolved["online_adapt_rescued"])

        sign_inv_unresolved = pc_mod.evaluate_artifact_inference_safety(
            **base_kw,
            blend_stepdown_reason="pre_uq_sign_inversion",
            online_adapted_uq_gain=0.018,
            online_adapted_pre_mean=0.30,
            online_adapted_uq_mean=0.17,
        )
        self.assertFalse(sign_inv_unresolved["safe_for_inference"])
        self.assertFalse(sign_inv_unresolved["online_adapt_rescued"])

    def test_broker_list_compliant_artifacts_enforces_severe_ood_sign_inversion_and_online_rescue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = artifacts_mod.ArtifactStore(root / "arts")
            cache = cache_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=cache,
                artifacts=arts,
                python_executable=sys.executable,
            )
            try:
                w = {"scale": np.array([1.0], dtype=np.float64)}
                base_cfg = {"action_policy": {"y": {"u": "positive"}}}

                arts.save(
                    name="healthy_tabm",
                    kind="tabular_regressor",
                    trainer="tabm",
                    weights=w,
                    train_tasks=["t1"],
                    config=base_cfg,
                    metrics={
                        "action_policy_enforced": True,
                        "has_action_policy": True,
                        "probe_passed": True,
                        "calibration_pre_mean": 0.2654,
                        "calibration_uq_mean": 0.1918,
                        "blend_w": 0.65,
                        "blend_uq_gain": 0.0162,
                    },
                )
                arts.save(
                    name="severe_ood_seq",
                    kind="sequence_forecaster",
                    trainer="mirnn_masked",
                    weights=w,
                    train_tasks=["t1"],
                    config=base_cfg,
                    metrics={
                        "action_policy_enforced": True,
                        "has_action_policy": True,
                        "probe_passed": True,
                        "calibration_pre_mean": 0.3208,
                        "calibration_uq_mean": 0.1976,
                        "blend_w": 0.20,
                        "blend_uq_gain": 0.0134,
                    },
                )
                arts.save(
                    name="sign_inv_seq",
                    kind="sequence_forecaster",
                    trainer="nsm_ude_pulse",
                    weights=w,
                    train_tasks=["t1"],
                    config=base_cfg,
                    metrics={
                        "action_policy_enforced": True,
                        "has_action_policy": True,
                        "probe_passed": True,
                        "calibration_pre_mean": 0.50,
                        "calibration_uq_mean": 0.38,
                        "blend_w": 0.20,
                        "blend_uq_gain": 0.020,
                        "blend_stepdown_reason": "pre_uq_sign_inversion",
                    },
                )
                arts.save(
                    name="online_rescued_seq",
                    kind="sequence_forecaster",
                    trainer="mirnn_masked",
                    weights=w,
                    train_tasks=["t1"],
                    config=base_cfg,
                    metrics={
                        "action_policy_enforced": True,
                        "has_action_policy": True,
                        "probe_passed": True,
                        "calibration_pre_mean": 0.30,
                        "calibration_uq_mean": 0.17,
                        "blend_w": 0.20,
                        "blend_uq_gain": 0.005,
                        "requires_online_adaptation": True,
                        "eval_with_online_adaptation": {
                            "pre_mean": 0.26,
                            "mean": 0.23,
                            "blend_w": 0.20,
                            "blend_uq_gain": 0.014,
                            "blend_probe_safe": True,
                        },
                    },
                )

                safe_list = broker._list_compliant_artifacts(arts, None, include_unsafe=False)
                safe_names = sorted(a["name"] for a in safe_list)
                self.assertEqual(safe_names, ["healthy_tabm", "online_rescued_seq"])

                all_by_name = {a["name"]: a for a in broker._list_compliant_artifacts(arts, None, include_unsafe=True)}
                self.assertFalse(all_by_name["severe_ood_seq"]["safe_for_inference"])
                self.assertFalse(all_by_name["sign_inv_seq"]["safe_for_inference"])
                self.assertTrue(all_by_name["online_rescued_seq"]["safe_for_inference"])
                self.assertAlmostEqual(all_by_name["online_rescued_seq"]["blend_uq_gain"], 0.014, places=4)
            finally:
                broker.close()


class TestV44NR7aFindAcquiredModelDirHelper(unittest.TestCase):
    """NR-7a: Canonical find_acquired_model_dir helper in sandbox_py and embedded ecogym_train_sdk."""

    def test_resolves_canonical_slug_registry_revision_and_inroot_hf_layout_in_host_and_sdk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_dir = root / "acquired_models"
            acq_dir.mkdir()

            # 1) Canonical <org>__<name> directory without registry.json
            c2_dir = acq_dir / "amazon__chronos-2"
            c2_dir.mkdir()
            (c2_dir / "config.json").write_text('{"model_type": "chronos2"}', encoding="utf-8")
            (c2_dir / "model.safetensors").write_bytes(b"W" * 32)

            # 2) Pinned revision directory registered via registry.json
            pinned_dir = acq_dir / "acme__custom-tsfm@v1.2"
            pinned_dir.mkdir()
            (pinned_dir / "weights.bin").write_bytes(b"P" * 32)

            # 3) In-root HF mirror layout (models--org--name/snapshots/rev) strictly inside acq_dir
            hf_inroot = acq_dir / "models--org--mirror" / "snapshots" / "rev42"
            hf_inroot.mkdir(parents=True)
            (hf_inroot / "model.safetensors").write_bytes(b"M" * 32)

            # 4) In-tree relative symlink inside acq_dir (safe)
            symlink_ok = acq_dir / "org__rel-ok"
            (symlink_ok / "blobs").mkdir(parents=True)
            (symlink_ok / "blobs" / "w.bin").write_bytes(b"K" * 16)
            (symlink_ok / "model.bin").symlink_to(Path("blobs") / "w.bin")

            reg = acquire_mod.AcquiredResourceRegistry(acq_dir)
            reg.record_model(
                "acme/custom-tsfm",
                local_path=pinned_dir,
                revision="v1.2",
                resolved_revision="sha_deadbeef",
                size_bytes=32,
                files_count=1,
            )

            # Host-side helper checks
            with mock.patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir)}, clear=False):
                self.assertEqual(sandbox_py_mod.find_acquired_model_dir("amazon/chronos-2"), c2_dir.resolve())
                self.assertEqual(sandbox_py_mod.find_acquired_model_dir("Amazon/Chronos-2"), c2_dir.resolve())
                self.assertEqual(
                    sandbox_py_mod.find_acquired_model_dir("acme/custom-tsfm", revision="sha_deadbeef"),
                    pinned_dir.resolve(),
                )
                self.assertEqual(sandbox_py_mod.find_acquired_model_dir("acme/custom-tsfm"), pinned_dir.resolve())
                self.assertEqual(sandbox_py_mod.find_acquired_model_dir("org/mirror"), hf_inroot.resolve())
                self.assertEqual(sandbox_py_mod.find_acquired_model_dir("org/rel-ok"), symlink_ok.resolve())
                self.assertIsNone(sandbox_py_mod.find_acquired_model_dir("missing/not-downloaded"))

            # Embedded ecogym_train_sdk.py runs identically inside isolated python -I -B
            sdk_dir = root / "sdk_box"
            sandbox_py_mod.install_train_sdk(sdk_dir)
            launcher = sdk_dir / "_run.py"
            launcher.write_text(
                "import runpy, sys\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
                "sys.argv = [sys.argv[1]]\n"
                "runpy.run_path(sys.argv[0], run_name='__main__')\n",
                encoding="utf-8",
            )
            script = sdk_dir / "check_sdk_find.py"
            script.write_text(
                textwrap.dedent(
                    f"""\
                    import json
                    from pathlib import Path
                    import ecogym_train_sdk as sdk

                    c2 = sdk.find_acquired_model_dir("amazon/chronos-2")
                    pin = sdk.find_acquired_model_dir("acme/custom-tsfm", revision="sha_deadbeef")
                    mir = sdk.find_acquired_model_dir("org/mirror")
                    ok_rel = sdk.find_acquired_model_dir("org/rel-ok")
                    miss = sdk.find_acquired_model_dir("missing/not-downloaded")
                    assert c2 == Path({str(c2_dir.resolve())!r}), c2
                    assert pin == Path({str(pinned_dir.resolve())!r}), pin
                    assert mir == Path({str(hf_inroot.resolve())!r}), mir
                    assert ok_rel == Path({str(symlink_ok.resolve())!r}), ok_rel
                    assert miss is None, miss
                    print(json.dumps({{"ok": True}}))
                    """
                ),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, "-I", "-B", str(launcher), str(script)],
                capture_output=True,
                text=True,
                env={**os.environ, "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir), "HF_HUB_OFFLINE": "1"},
                timeout=20,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(json.loads(proc.stdout.strip())["ok"])

    def test_never_escapes_to_host_hf_cache_and_rejects_empty_stubs_and_escaping_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_dir = root / "acquired_models"
            acq_dir.mkdir()

            # Host HF cache outside acq_dir
            host_hf_snap = root / "host_hf_cache" / "models--amazon--chronos-3-small" / "snapshots" / "rev1"
            host_hf_snap.mkdir(parents=True)
            (host_hf_snap / "model.safetensors").write_bytes(b"H" * 128)

            # Record host-cache-only entry (sandbox_accessible=False) AND a legacy external entry without flag
            reg = acquire_mod.AcquiredResourceRegistry(acq_dir)
            reg.record_model(
                "amazon/chronos-3-small",
                local_path=host_hf_snap,
                resolved_revision="rev1",
                size_bytes=128,
                files_count=1,
                reason="host_catalog_hf_fallback:chronos3_cov",
                sandbox_accessible=False,
                storage_scope="host_hf_cache_only",
            )
            # Empty 0-file stub dir (only dotfile metadata)
            empty_stub = acq_dir / "amazon__empty-stub"
            empty_stub.mkdir()
            (empty_stub / ".ecogym_download_meta.json").write_text("{}", encoding="utf-8")

            # Directory containing escaping file symlink to host cache
            escape_file_dir = acq_dir / "amazon__escape-file"
            escape_file_dir.mkdir()
            (escape_file_dir / "model.safetensors").symlink_to(host_hf_snap / "model.safetensors")

            # Top-level symlinked model directory pointing to host cache
            (acq_dir / "amazon__escape-dir").symlink_to(host_hf_snap)

            with mock.patch.dict(
                os.environ,
                {
                    "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir),
                    "HF_HUB_CACHE": str(root / "host_hf_cache"),
                },
                clear=False,
            ):
                self.assertIsNone(sandbox_py_mod.find_acquired_model_dir("amazon/chronos-3-small"))
                self.assertIsNone(sandbox_py_mod.find_acquired_model_dir("amazon/empty-stub"))
                self.assertIsNone(sandbox_py_mod.find_acquired_model_dir("amazon/escape-file"))
                self.assertIsNone(sandbox_py_mod.find_acquired_model_dir("amazon/escape-dir"))

            # Verify identical rejection inside embedded ecogym_train_sdk.py
            sdk_dir = root / "sdk_sec"
            sdk_path = sandbox_py_mod.install_train_sdk(sdk_dir)
            import importlib.util

            spec = importlib.util.spec_from_file_location("_test_v44_sdk_sec", str(sdk_path))
            assert spec is not None and spec.loader is not None
            sdk_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(sdk_mod)

            with mock.patch.dict(
                os.environ,
                {
                    "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir),
                    "HF_HUB_CACHE": str(root / "host_hf_cache"),
                },
                clear=False,
            ):
                self.assertIsNone(sdk_mod.find_acquired_model_dir("amazon/chronos-3-small"))
                self.assertIsNone(sdk_mod.find_acquired_model_dir("amazon/empty-stub"))
                self.assertIsNone(sdk_mod.find_acquired_model_dir("amazon/escape-file"))
                self.assertIsNone(sdk_mod.find_acquired_model_dir("amazon/escape-dir"))

    def test_rejects_path_traversal_and_malformed_repo_or_revision(self) -> None:
        bad_repos = [
            "",
            "   ",
            "noslash",
            "../etc/passwd",
            "amazon/../../etc",
            "/root/.cache/huggingface/hub/models--amazon--chronos-2",
            "amazon\\chronos-2",
            "https://huggingface.co/amazon/chronos-2",
            "amazon/chronos-2\n",
            "amazon/chronos-2/extra",
        ]
        sdk_src = sandbox_py_mod.generate_train_sdk_source()
        with tempfile.TemporaryDirectory() as tmp:
            sdk_path = sandbox_py_mod.install_train_sdk(Path(tmp) / "sdk")
            import importlib.util

            spec = importlib.util.spec_from_file_location("_test_v44_sdk_val", str(sdk_path))
            assert spec is not None and spec.loader is not None
            sdk_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(sdk_mod)
            self.assertIn("def find_acquired_model_dir", sdk_src)

            for bad in bad_repos:
                with self.subTest(repo_id=bad):
                    with self.assertRaises(ValueError):
                        sandbox_py_mod.find_acquired_model_dir(bad, acquired_dir=tmp)
                    with self.assertRaises(ValueError):
                        sdk_mod.find_acquired_model_dir(bad, acquired_dir=tmp)

            for bad_rev in ("../main", "/etc", "-flag", "a//b", "a\\b", "rev\x00"):
                with self.subTest(revision=bad_rev):
                    with self.assertRaises(ValueError):
                        sandbox_py_mod.find_acquired_model_dir("amazon/chronos-2", acquired_dir=tmp, revision=bad_rev)
                    with self.assertRaises(ValueError):
                        sdk_mod.find_acquired_model_dir("amazon/chronos-2", acquired_dir=tmp, revision=bad_rev)


if __name__ == "__main__":
    unittest.main()
