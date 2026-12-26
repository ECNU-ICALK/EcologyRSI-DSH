"""V33 cross-cluster integration regression tests.

Verifies clean end-to-end wiring across the 4 V33 structural fix clusters:
1. Acquire (Cluster 2) <-> Evolver (Cluster 3): structured execution_contract preservation,
   bridge_warning merging (never clobbered), capability_probe & canonical_key ledger/badge surfacing.
2. Sequence features / Worker (Cluster 2) <-> Broker <-> Evolver (Cluster 3): feature_schema
   metadata threading (future_channel_metadata, regime_keys, control_blind_omitted_future),
   canonical regime_step alias matching ('60m'/'3600s' -> '1h', '24h' -> '1d'), and regime_keys surfacing.
3. Runner / Gateway (Cluster 4) <-> Outcome <-> Loop (Cluster 1): infra_degenerate_stream
   classification as infra_valid=False and exclusion from scoring/pooling.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from ecogym.episodes.models.artifacts import ArtifactStore, save_safetensors
from ecogym.episodes.models.broker import ModelBroker
from ecogym.episodes.models.cache import ModelCache
from ecogym.episodes.outcome import classify_episode_outcome
from ecogym.evolution.evolver import (
    _attach_acquire_bridge_metadata,
    _classify_acquired_resource_bridges,
    _compact_capability_probe_event_fields,
)
from ecogym.evolution.loop import _episode_healthy_for_reuse, _should_retry_degenerate_episode


class TestV33CrossClusterAcquireEvolverWiring(unittest.TestCase):
    """Cluster 2 (acquire.py) <-> Cluster 3 (evolver.py) metadata & warning preservation."""

    def test_attach_acquire_bridge_metadata_preserves_structured_contract_and_merges_warnings(self) -> None:
        raw_acquire_res: dict[str, Any] = {
            "ok": True,
            "repo_id": "custom-org/unbridged-tsfm",
            "canonical_key": "custom-org/unbridged-tsfm@deadbeef",
            "execution_contract": {
                "bridge_kind": "unbridged_model_python",
                "predictor_invocable": False,
                "ecogym_models_api": "fit_custom_model",
            },
            "capability_probe": {
                "invocable_now": False,
                "device_compatible": True,
                "supports_known_future_covariates": False,
                "loader_matched": False,
                "blocking_reasons": ["bridge_kind=unbridged_model_python:requires_sandbox_py"],
                "warning": "Weights have no built-in ecogym_models pretrained bridge.",
            },
            "bridge_warning": "Weights have no built-in ecogym_models pretrained bridge.",
        }

        _attach_acquire_bridge_metadata(
            raw_acquire_res,
            bridge_status="weights_sandbox_only",
            contract_text="无内置目录适配器，须在隔离 model-python 沙箱离线加载。",
            bridge_warning_text="⚠ 权重 `custom-org/unbridged-tsfm`：须使用 Track-2 model_def.py。",
        )

        # Evolver human-readable contract & status preserved
        self.assertEqual(raw_acquire_res["bridge_status"], "weights_sandbox_only")
        self.assertFalse(raw_acquire_res["predictor_importable"])
        self.assertIsInstance(raw_acquire_res["execution_contract"], str)
        # Cluster 2 structured contract preserved without clobbering
        self.assertIsInstance(raw_acquire_res["acquire_execution_contract"], dict)
        self.assertEqual(
            raw_acquire_res["acquire_execution_contract"]["bridge_kind"],
            "unbridged_model_python",
        )
        # Both evolver warning and acquire.py capability-probe warning merged cleanly
        self.assertIn("Track-2 model_def.py", raw_acquire_res["bridge_warning"])
        self.assertIn("no built-in ecogym_models pretrained bridge", raw_acquire_res["bridge_warning"])
        # Compact ledger event fields preserve canonical_key, bridge_status, bridge_kind, capability_probe
        ev_fields = _compact_capability_probe_event_fields(raw_acquire_res)
        self.assertEqual(ev_fields["canonical_key"], "custom-org/unbridged-tsfm@deadbeef")
        self.assertEqual(ev_fields["bridge_status"], "weights_sandbox_only")
        self.assertEqual(ev_fields["bridge_kind"], "unbridged_model_python")
        self.assertFalse(ev_fields["capability_probe"]["invocable_now"])
        self.assertFalse(ev_fields["capability_probe"]["supports_known_future_covariates"])

    def test_classify_acquired_resource_bridges_preserves_registry_contract_and_probe_badges(self) -> None:
        snap = {
            "packages": [
                {
                    "name": "custom-unbridged-pkg",
                    "spec": "custom-unbridged-pkg>=1.0",
                    "version": "1.0.0",
                    "execution_contract": {
                        "bridge_kind": "unbridged_model_python",
                        "predictor_invocable": False,
                    },
                }
            ],
            "models": [
                {
                    "repo_id": "amazon/chronos-bolt-small",
                    "canonical_key": "amazon/chronos-bolt-small@abc123",
                    "execution_contract": {
                        "bridge_kind": "builtin_pretrained",
                        "predictor_invocable": True,
                    },
                    "capability_probe": {
                        "invocable_now": True,
                        "device_compatible": True,
                        "supports_known_future_covariates": False,
                        "companion_importable": True,
                    },
                }
            ],
        }
        info = _classify_acquired_resource_bridges(snap, model_context=None)
        pkg_row = info["packages"][0]
        mod_row = info["models"][0]
        self.assertEqual(pkg_row["acquire_execution_contract"]["bridge_kind"], "unbridged_model_python")
        self.assertIsInstance(pkg_row["execution_contract"], str)
        self.assertEqual(mod_row["acquire_execution_contract"]["bridge_kind"], "builtin_pretrained")
        self.assertIn("仅单变量", mod_row["bridge_badge"])

    def test_legacy_pinned_registry_entry_preserves_pinned_key_and_omits_blank_requested_revision(self) -> None:
        import json

        from ecogym.episodes.models.acquire import AcquiredResourceRegistry

        with tempfile.TemporaryDirectory() as tmp:
            acq_dir = Path(tmp) / "acquired_models"
            acq_dir.mkdir()
            (acq_dir / "registry.json").write_text(
                json.dumps({
                    "schema": "ecogym.acquired-resources/1",
                    "packages": {},
                    "models": {
                        "org/legacy-pinned@v1": {
                            "repo_id": "org/legacy-pinned",
                            "revision": "v1",
                            "local_path": str(acq_dir / "org__legacy-pinned@v1"),
                            "reason": "pinned legacy",
                        },
                    },
                }),
                encoding="utf-8",
            )
            reg = AcquiredResourceRegistry(acq_dir)
            snap = reg.snapshot()
            self.assertIn("org/legacy-pinned@v1", snap["models"])
            entry = snap["models"]["org/legacy-pinned@v1"]
            self.assertEqual(entry["revision"], "v1")
            self.assertNotIn("requested_revision", entry)


class TestV33CrossClusterBrokerFeatureSchemaThreading(unittest.TestCase):
    """Cluster 2 (sequence_features/worker_main) <-> broker.py <-> Cluster 3 (evolver.py)."""

    def test_broker_train_standalone_threads_v33_sequence_metadata_into_worker_config(self) -> None:
        captured_meta: dict[str, Any] = {}

        def _fake_worker_call(
            self_broker: ModelBroker,
            op: str,
            meta: dict[str, Any],
            in_arrays: dict[str, np.ndarray],
            **kwargs: Any,
        ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
            captured_meta.update(meta)
            out_dir = Path(meta["output_dir"])
            wpath = out_dir / "weights.safetensors"
            save_safetensors(wpath, {"w": np.zeros((2, 2), dtype=np.float32)})
            return {
                "weights_path": str(wpath),
                "weights_filename": "weights.safetensors",
                "config": {
                    **meta["config"],
                    "partitioned": True,
                    "regime_keys": ["3600s:1,6,24", "86400s:1,2,3"],
                    "heterogeneous_regimes": True,
                },
                "metrics": {"n_regimes": 2.0, "device_used": "cpu"},
                "backend": "builtin_seq:cpu",
            }, {}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "artifacts"),
                device="cpu",
            )
            fschema = {
                "future_channel_metadata": [
                    {"channel_index": 0, "channel_name": "u_ctrl", "role": "action", "identity_preserved": True}
                ],
                "regime_keys": ["3600s:1,6,24", "86400s:1,2,3"],
                "regime_summary": [{"regime_key": "3600s:1,6,24"}, {"regime_key": "86400s:1,2,3"}],
                "heterogeneous_regimes": True,
                "control_blind_omitted_future": True,
            }
            with patch.object(ModelBroker, "_worker_call_with_arrays", _fake_worker_call):
                manifest = broker.train_standalone(
                    name="v33_int_seq",
                    kind="sequence",
                    trainer="builtin_ridge_mlp",
                    train_data={"history": np.zeros((32, 2), dtype=np.float64)},
                    feature_schema=fschema,
                    config={"control_blind": True},
                    train_tasks=["t1", "t2"],
                )

        worker_cfg = captured_meta["config"]
        self.assertEqual(worker_cfg["future_channel_metadata"], fschema["future_channel_metadata"])
        self.assertEqual(worker_cfg["regime_keys"], ["3600s:1,6,24", "86400s:1,2,3"])
        self.assertTrue(worker_cfg["heterogeneous_regimes"])
        self.assertTrue(worker_cfg["control_blind_omitted_future"])
        self.assertTrue(manifest["config"]["partitioned"])
        self.assertEqual(manifest["config"]["regime_keys"], ["3600s:1,6,24", "86400s:1,2,3"])


class TestV33CrossClusterRuntimeOutcomeLoopWiring(unittest.TestCase):
    """Cluster 4 (runner.py/gateway.py) <-> outcome.py <-> Cluster 1 (loop.py)."""

    def test_infra_degenerate_stream_is_infra_invalid_and_excluded_by_loop(self) -> None:
        ep = {
            "episode": "ep:v33sse001",
            "status": "infra_failed",
            "termination_reason": "infra_degenerate_stream",
            "score": None,
            "local_evaluations": 0,
            "submissions": 0,
            "accepted_submissions": 0,
            "provider_starved": True,
            "sse_degenerate_aborts": 1,
            "main_sse_degenerate_aborts": 1,
            "last_chat_was_sse_degenerate": True,
            "stalled": "provider SSE repetition abort before any evaluation",
            "stats": {
                "termination_reason": "infra_degenerate_stream",
                "provider_starved": True,
                "tool_loop_aborted": False,
                "sse_degenerate_aborts": 1,
                "zero_eval_checkpoints_emitted": 0,
            },
        }
        outcome = classify_episode_outcome(ep, budget_seconds=1800.0)
        self.assertFalse(outcome.infra_valid)
        self.assertEqual(outcome.status, "infra_failed")
        self.assertEqual(outcome.termination_reason, "infra_degenerate_stream")
        self.assertEqual(outcome.invalid_reason, "status_infra_failed")
        self.assertFalse(_episode_healthy_for_reuse(ep))
        self.assertFalse(
            _should_retry_degenerate_episode(ep, {}, budget_seconds=1800.0, score=None)
        )


if __name__ == "__main__":
    unittest.main()
