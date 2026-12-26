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

import importlib.util
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from ecogym.episodes.models import acquire as acq_mod
from ecogym.episodes.models import sequence_features as sf_mod
from ecogym.episodes.models import worker_main as wm
from ecogym.episodes.models.artifacts import ArtifactStore, save_safetensors
from ecogym.episodes.models.broker import ModelBroker
from ecogym.episodes.models.cache import ModelCache
from ecogym.episodes.outcome import classify_episode_outcome
from ecogym.episodes.runner import _provider_starved
from ecogym.evolution.evolver import (
    EvolverTools,
    _attach_acquire_bridge_metadata,
    _classify_acquired_resource_bridges,
    _compact_capability_probe_event_fields,
)
from ecogym.evolution.loop import (
    Evolution,
    _episode_healthy_for_reuse,
    _should_retry_degenerate_episode,
)
from ecogym.evolution.relay import build_relay_stage_checkpoint, extract_relay_stage_checkpoints
from tests.ecogym.helpers import synthetic_bench

_HAS_TORCH = importlib.util.find_spec("torch") is not None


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
            reg = acq_mod.AcquiredResourceRegistry(acq_dir)
            snap = reg.snapshot()
            self.assertIn("org/legacy-pinned@v1", snap["models"])
            entry = snap["models"]["org/legacy-pinned@v1"]
            self.assertEqual(entry["revision"], "v1")
            self.assertNotIn("requested_revision", entry)

            # Finding #4: re-recording via record_model preserves legacy pinned key & requested_revision="v1"
            pdir = acq_dir / "org__legacy-pinned@v1"
            pdir.mkdir()
            (pdir / "weights.safetensors").write_bytes(b"0" * 16)
            rec = reg.record_model(
                "org/legacy-pinned",
                local_path=pdir,
                revision="v1",
                resolved_revision="v1",
                size_bytes=16,
                files_count=1,
            )
            snap2 = reg.snapshot()
            self.assertIn("org/legacy-pinned@v1", snap2["models"])
            self.assertNotIn("org/legacy-pinned", snap2["models"])
            self.assertEqual(rec["requested_revision"], "v1")
            self.assertEqual(snap2["models"]["org/legacy-pinned@v1"]["requested_revision"], "v1")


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


class TestV33AdversarialVerificationRegressions(unittest.TestCase):
    """Targeted regression tests for Findings #1-#7 from independent adversarial review (#51)."""

    def test_finding1_acquire_tools_tolerate_missing_model_context_attribute(self) -> None:
        et = EvolverTools.__new__(EvolverTools)
        et.closing = threading.Event()
        et.cancel = None
        et.generation = 1
        et.relay_stage = None
        et._acquire_md_lock = threading.Lock()
        et._cold_start_downloads_count = 0
        et.runtime = SimpleNamespace(model_python=Path("/usr/bin/python3"))
        et._open = lambda: None  # type: ignore[method-assign]
        et._model_tools_enabled = lambda: True  # type: ignore[method-assign]
        et._model_acquire_enabled = lambda: True  # type: ignore[method-assign]
        et._is_incumbent_naive_local = lambda: False  # type: ignore[method-assign]
        et._current_deadline = lambda: float("inf")  # type: ignore[method-assign]
        et._clock_hint = lambda **kw: {}  # type: ignore[method-assign]
        et._refresh_acquired_resources_md = lambda: None  # type: ignore[method-assign]
        et.event = lambda *a, **kw: None  # type: ignore[method-assign]

        def fake_pkg(pkgs: Any, **kw: Any) -> dict[str, Any]:
            return {"ok": True, "packages": list(pkgs), "import_smoke": {"passed": True, "status": "passed"}}

        def fake_dl(repo: str, **kw: Any) -> dict[str, Any]:
            return {"ok": True, "repo_id": repo, "local_path": "/tmp/m", "cached": True}

        with (
            patch.object(acq_mod, "install_model_package", side_effect=fake_pkg),
            patch.object(acq_mod, "download_model_weights", side_effect=fake_dl),
            patch.object(acq_mod, "acquired_repo_ids", return_value=frozenset()),
        ):
            r_pkg = et.install_model_package(["einops"], reason="test")
            r_dl = et.download_model_weights("amazon/chronos-2", reason="test")
        self.assertTrue(r_pkg["ok"])
        self.assertTrue(r_dl["ok"])

    def test_finding2_zvp_probe_does_not_reuse_inner_agent_base_eval(self) -> None:
        evo = Evolution.__new__(Evolution)
        evo.config = SimpleNamespace(limits=None)
        evo.cancel = None
        evo.benches = {"t1": SimpleNamespace(task=SimpleNamespace(id="t1"))}
        evo._resolve_entry_program = lambda entry, harness: (Path("/tmp/cand_tpl"), None)  # type: ignore[method-assign]

        seen_bases: list[Any] = []

        def fake_probes(bench: Any, prog: Any, stage: Any, rt: Any, **kw: Any) -> dict[str, Any]:
            seen_bases.append(kw.get("base_evaluation"))
            return {"probe_status": "ok", "probe_passed": True, "probe_pass_rate": 1.0}

        task_obj = SimpleNamespace(id="t1")
        ev_inner = {"fake": "inner_agent_eval"}
        ev_tpl = {"fake": "tpl_eval"}
        with patch("ecogym.evolution.loop.run_program_counterfactual_probes", side_effect=fake_probes):
            # ZVP on inner-agent incumbent (scored_start=False): MUST NOT pass inner-agent ev as base_evaluation
            evo._run_entry_v2_probe_and_diag(
                task_obj,
                {"episode": "ep:zvp_inner", "zero_variance_paired": True, "scored_start": False},
                ev_inner,  # type: ignore[arg-type]
                None,
                runtime=object(),
                model_context=None,
                need_diag=False,
                need_probe=True,
                require_diags=False,
            )
            # ZVP on template incumbent (scored_start=True): safe to reuse bit-identical template ev
            evo._run_entry_v2_probe_and_diag(
                task_obj,
                {"episode": "ep:zvp_tpl", "zero_variance_paired": True, "scored_start": True},
                ev_tpl,  # type: ignore[arg-type]
                None,
                runtime=object(),
                model_context=None,
                need_diag=False,
                need_probe=True,
                require_diags=False,
            )

        self.assertIsNone(seen_bases[0])
        self.assertEqual(seen_bases[1], ev_tpl)

    def test_finding3_control_blind_serve_and_generated_wrapper_align_with_train_allowlist(self) -> None:
        # 1) sequence_features._build_serve_exog_and_future_buckets drops role="state" under control_blind=True
        n_hist, h_len = 20, 3
        hist = np.column_stack([
            np.linspace(1.0, 2.0, n_hist),
            np.linspace(10.0, 20.0, n_hist),
            np.linspace(0.5, 1.5, n_hist),
        ])
        fut_a = np.column_stack([
            np.full(h_len, 15.0),  # env_temp (role="environment" -> safe)
            np.full(h_len, 1.0),   # state_aux (role="state" -> MUST drop under control_blind=True)
            np.full(h_len, 0.2),   # ctrl_u (role="action" -> MUST drop)
        ])
        fut_b = fut_a.copy()
        fut_b[:, 1] += 100.0  # perturb state_aux
        fut_b[:, 2] += 100.0  # perturb ctrl_u
        spec = {
            "targets": ["y0"],
            "horizons": [1, 2, 3],
            "columns": [
                {"name": "y0", "role": "target"},
                {"name": "env_temp", "role": "environment"},
                {"name": "state_aux", "role": "state"},
            ],
            "known_future_columns": ["env_temp", "state_aux", "ctrl_u"],
            "known_future_specs": [
                {"name": "env_temp", "role": "environment"},
                {"name": "state_aux", "role": "state"},
                {"name": "ctrl_u", "role": "action"},
            ],
        }
        schema = {"control_blind": True, "role_semantic_exog": True, "role_semantic_future": True}
        _, fut_buckets_a = sf_mod._build_serve_exog_and_future_buckets(
            hist,
            ["y0", "env_temp", "state_aux"],
            fut_a,
            ["env_temp", "state_aux", "ctrl_u"],
            spec,
            schema,
            role_buckets=sf_mod.ROLE_BUCKETS,
            target_set={"y0"},
            use_role_exog=True,
            use_role_future=True,
            control_blind=True,
        )
        _, fut_buckets_b = sf_mod._build_serve_exog_and_future_buckets(
            hist,
            ["y0", "env_temp", "state_aux"],
            fut_b,
            ["env_temp", "state_aux", "ctrl_u"],
            spec,
            schema,
            role_buckets=sf_mod.ROLE_BUCKETS,
            target_set={"y0"},
            use_role_exog=True,
            use_role_future=True,
            control_blind=True,
        )
        kept_names_a = [e[1] for bucket in fut_buckets_a.values() for e in bucket]
        kept_names_b = [e[1] for bucket in fut_buckets_b.values() for e in bucket]
        self.assertEqual(kept_names_a, ["env_temp"])
        self.assertEqual(kept_names_b, ["env_temp"])

        # 2) Generated multivariate _blind_future zeros non-safe roles (state/other/undeclared) & preserves safe roles
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = Path(tmp) / "tpl"
            EvolverTools._render_artifact_probe_template(
                tpl_dir,
                artifact_digest="deadbeef",
                kind="sequence",
                alias="seq_cb",
                is_sequence=True,
                channel_independent=False,
                feature_schema={
                    "control_blind": True,
                    "channel_independent": False,
                    "shared_targets": ["y0"],
                    "shared_exog": [],
                    "shared_future_columns": ["env_temp", "state_aux", "undeclared_u"],
                    "future_specs": [
                        {"name": "env_temp", "role": "environment"},
                        {"name": "state_aux", "role": "state"},
                    ],
                },
            )
            src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
            ns: dict[str, Any] = {}
            with patch.dict("sys.modules", {"ecogym_models": SimpleNamespace()}):
                exec(compile(src, "gen_predictor.py", "exec"), ns)
            pred = ns["Predictor"]({
                "columns": [
                    {"name": "env_temp", "role": "environment"},
                    {"name": "state_aux", "role": "state"},
                ],
                "known_future_specs": [
                    {"name": "env_temp", "role": "environment"},
                    {"name": "state_aux", "role": "state"},
                    {"name": "cal_hour", "role": "calendar"},
                ],
            })
            blinded = pred._blind_future({
                "env_temp": np.array([20.0, 21.0]),
                "cal_hour": np.array([6.0, 7.0]),
                "state_aux": np.array([5.0, 6.0]),
                "undeclared_u": np.array([9.0, 10.0]),
            })
            np.testing.assert_allclose(blinded["env_temp"], [20.0, 21.0])
            np.testing.assert_allclose(blinded["cal_hour"], [6.0, 7.0])
            np.testing.assert_allclose(blinded["state_aux"], [0.0, 0.0])
            np.testing.assert_allclose(blinded["undeclared_u"], [0.0, 0.0])

    def test_finding5_tabm_control_blind_merges_single_target_mask_and_remaps_kept_cols(self) -> None:
        # Part (b): single-target per_target_masked_indices merges with control_blind input_mask
        pol = wm._resolve_tabm_policy_spec(
            6,
            {
                "control_blind": True,
                "action_feature_indices": [1],
                "per_target_masked_indices": {"t0": [4]},
            },
        )
        self.assertIsNotNone(pol["input_mask"])
        self.assertEqual(float(pol["input_mask"][1]), 0.0)
        self.assertEqual(float(pol["input_mask"][4]), 0.0)
        self.assertEqual(float(pol["input_mask"][0]), 1.0)

        # Part (a) helper check: remapping indices when col 1 is sliced out
        remapped = wm._remap_tabm_policy_config_for_kept_cols(
            {
                "control_blind": True,
                "action_feature_indices": [1],
                "target_onehot_indices": [4, 5],
                "target_onehot_names": ["t0", "t1"],
                "per_target_masked_indices": {"t0": [3]},
                "per_target_monotone_signs": {"t1": {"2": 1.0}},
            },
            kept_cols=[0, 2, 3, 4, 5],
            orig_n_features=6,
        )
        self.assertEqual(remapped["target_onehot_indices"], [3, 4])
        self.assertEqual(remapped["per_target_masked_indices"], {"t0": [2]})
        self.assertEqual(remapped["per_target_monotone_signs"], {"t1": {"1": 1.0}})
        self.assertEqual(remapped["action_feature_indices"], [])

    @unittest.skipUnless(_HAS_TORCH, "requires torch")
    def test_finding5_real_pytorch_tabm_control_blind_preserves_onehot_and_per_target_masks(self) -> None:
        rng = np.random.default_rng(7)
        n = 64
        x = rng.normal(size=(n, 6)).astype(np.float64)
        # Cols 4, 5 are target one-hot for t0 vs t1
        is_t1 = (np.arange(n) % 2).astype(np.float64)
        x[:, 4] = 1.0 - is_t1
        x[:, 5] = is_t1
        y = (0.7 * x[:, 0] + 0.5 * x[:, 2] + 0.8 * x[:, 3] * is_t1 - 0.3 * x[:, 1]).astype(np.float64)

        with tempfile.TemporaryDirectory() as tmp:
            res = wm._save_standalone_artifact(
                "tabm",
                "tabular",
                {"X_train": x, "y_train": y},
                Path(tmp) / "tabm_cb_pt",
                device="cpu",
                config={
                    "epochs": 8,
                    "hidden_dim": 24,
                    "k_ensemble": 2,
                    "control_blind": True,
                    "action_feature_indices": [1],
                    "target_onehot_indices": [4, 5],
                    "target_onehot_names": ["t0", "t1"],
                    "per_target_masked_indices": {"t0": [3]},
                },
                seed=11,
            )
            cfg = res["config"]
            arch_cfg = cfg["arch_cfg"]
            self.assertEqual(arch_cfg["in_features"], 5)
            self.assertEqual(arch_cfg["target_onehot_indices"], [3, 4])
            self.assertEqual(float(arch_cfg["per_target_input_masks"][0][2]), 0.0)
            self.assertEqual(float(arch_cfg["per_target_input_masks"][1][2]), 1.0)

            manifest = {"trainer": "tabm", "kind": "tabular", "config": cfg}
            wm._ARTIFACT_MODEL_LRU.clear()
            x_t0 = x[:4].copy()
            x_t0[:, 4] = 1.0
            x_t0[:, 5] = 0.0
            p0 = np.asarray(
                wm._predict_from_artifact(Path(res["weights_path"]), manifest, {"X": x_t0}, device="cpu")[0][
                    "predictions"
                ],
                dtype=np.float64,
            )
            # Perturbing col 1 (control_blind dropped action) -> exact 0.0 delta
            x_p1 = x_t0.copy()
            x_p1[:, 1] += 50.0
            p1 = np.asarray(
                wm._predict_from_artifact(Path(res["weights_path"]), manifest, {"X": x_p1}, device="cpu")[0][
                    "predictions"
                ],
                dtype=np.float64,
            )
            self.assertEqual(float(np.max(np.abs(p1 - p0))), 0.0)
            # Perturbing col 3 (masked for t0 via remapped per_target_masked_indices) -> exact 0.0 delta on t0
            x_p3 = x_t0.copy()
            x_p3[:, 3] += 50.0
            p3 = np.asarray(
                wm._predict_from_artifact(Path(res["weights_path"]), manifest, {"X": x_p3}, device="cpu")[0][
                    "predictions"
                ],
                dtype=np.float64,
            )
            self.assertEqual(float(np.max(np.abs(p3 - p0))), 0.0)

    def test_finding6_relay_checkpoint_validation_fails_closed(self) -> None:
        ckpt_valid = build_relay_stage_checkpoint(
            run_id="run-1",
            generation=2,
            stage=1,
            total_stages=2,
            plan_id="plan-1",
            incumbent_digest="inc_a",
            measurement="m1",
            base_measurement="b1",
            tasks=["t1"],
            candidates=[],
            elites=[],
            stage_seen={},
            stage_seen_fps=set(),
            balance_scores={},
        )
        # (a) non-int generation does not crash
        bad_gen = {"checkpoint": {**ckpt_valid, "generation": "not-an-int"}}
        self.assertEqual(
            extract_relay_stage_checkpoints([bad_gen], generation=2, incumbent_digest="inc_a", measurement="m1"),
            {},
        )
        # (b) explicit finished=False is rejected even inside nested checkpoint
        unfinished = {"checkpoint": {**ckpt_valid, "finished": False}}
        self.assertEqual(
            extract_relay_stage_checkpoints([unfinished], generation=2, incumbent_digest="inc_a", measurement="m1"),
            {},
        )
        # (c) nested checkpoint missing incumbent fails closed when incumbent_digest is provided
        no_inc = dict(ckpt_valid)
        no_inc.pop("incumbent", None)
        self.assertEqual(
            extract_relay_stage_checkpoints(
                [{"checkpoint": no_inc}], generation=2, incumbent_digest="inc_a", measurement="m1"
            ),
            {},
        )
        # (d) loop._load_relay_stage_checkpoints ignores folded relay_stages from mismatched round incumbent
        evo = Evolution.__new__(Evolution)
        evo._model_tools_enabled = lambda: False  # type: ignore[method-assign]
        evo._harness_uses_model_tools = lambda h: False  # type: ignore[method-assign]
        evo.ledger_path = None
        folded_stage = {
            "stage": 1,
            "generation": 2,
            "finished": True,
            "plan_id": "plan-1",
            "measurement": "m1",
        }
        view_wrong_inc = {
            "rounds": [{"generation": 2, "finished": False, "incumbent": "inc_OTHER", "relay_stages": [folded_stage]}]
        }
        inc_obj = SimpleNamespace(digest="inc_a")
        self.assertEqual(
            evo._load_relay_stage_checkpoints("run1", 2, inc_obj, view_wrong_inc, "m1"),
            {},
        )

    def test_finding7_low_edge_cases_runner_transient_probes_and_float_regime_step(self) -> None:
        # 7a: recovered + workspace-edited episode with sse_deg>=2 is NOT classified as infra_degenerate_stream
        sess = SimpleNamespace(
            status="timeout",
            seconds=1750.0,
            answered_calls=10,
            failed_calls=0,
            stalled_seconds=0.0,
            lost_seconds=0.0,
            retry_wait_seconds=0.0,
            mcp_tools_missing=False,
            tool_loop_aborted=False,
            termination_reason="wall_timeout",
            upstream_error="",
            sse_degenerate_aborts=2,
            main_sse_degenerate_aborts=2,
            last_chat_was_sse_degenerate=False,
        )
        tools = SimpleNamespace(evaluations=0, submissions=[], kept_start=None)
        gw = SimpleNamespace(
            telemetry=lambda: {
                "slow_call_count": 0,
                "excess_slow_wait_seconds": 0.0,
                "uncompensated_excess_slow_wait_seconds": 0.0,
                "llm_wait_seconds": 100.0,
                "active_stream_seconds": 100.0,
                "qualifying_output_tokens": 500,
                "hard_stall_compensated_seconds": 0.0,
                "slow_wait_compensated_seconds": 0.0,
                "ttfb_excess_seconds": 0.0,
                "stream_pause_seconds": 0.0,
                "throttle_excess_seconds": 0.0,
                "throttle_compensated_seconds": 0.0,
                "throttle_cap_saturated": False,
                "sse_degenerate_aborts": 2,
                "main_sse_degenerate_aborts": 2,
                "sse_degenerate_retries": 2,
                "sse_degenerate_graceful_stops": 0,
                "last_chat_was_sse_degenerate": False,
            },
            tool_loop_aborted=False,
        )
        self.assertIsNone(_provider_starved(sess, tools, 1800.0, gateway=gw, workspace_edited=True))

        # 7b: parse_step_seconds float comparison matches via math.isclose (e.g. 0.5h == 1800s == 30m)
        self.assertEqual(sf_mod.parse_step_seconds("0.5h"), 1800.0)
        self.assertEqual(sf_mod.parse_step_seconds("30m"), 1800.0)

        # 7c: _ensure_full_suite_probes_verified upgrades transient probe summaries
        from ecogym.episodes.judge import Limits

        bench = synthetic_bench()
        et = EvolverTools.__new__(EvolverTools)
        et.runtime = object()
        et.limits = Limits()
        et.cancel = None
        et._judge_cancel = None
        et.model_context = None
        et.smoke = bench
        et.others = ()
        et._judged = {}
        et._shared_judged = None
        et._probe_cache = {}
        et._lock = threading.Lock()
        et._model_tools_enabled = lambda: False  # type: ignore[method-assign]
        et._model_tools_digest = lambda: ""  # type: ignore[method-assign]
        et._get_cached_evals = lambda *a, **kw: {}  # type: ignore[method-assign]
        reports: dict[str, dict[str, Any]] = {
            bench.task.id: {
                "status": "ok",
                "probes": {"probe_status": "skipped_low_budget", "probe_passed": None},
            }
        }
        upgraded_called: list[str] = []

        def fake_run_probes(b: Any, tpl: Any, stage: Any, rt: Any, **kw: Any) -> dict[str, Any]:
            upgraded_called.append(b.task.id)
            return {"probe_status": "ok", "probe_passed": True, "probe_pass_rate": 1.0, "sample_size": 32}

        with (
            tempfile.TemporaryDirectory() as tmp_p,
            patch("ecogym.evolution.evolver.run_program_counterfactual_probes", side_effect=fake_run_probes),
        ):
            tpl_p = Path(tmp_p)
            (tpl_p / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            out = et._ensure_full_suite_probes_verified(tpl_p, reports, [bench])
            self.assertEqual(upgraded_called, [bench.task.id])
            self.assertTrue(out["full_suite_verified"])

            # Explicit probe_status=="error" must NOT be overwritten and MUST stay fail-closed in unverified_tasks
            upgraded_called.clear()
            err_probe = {"probe_status": "error", "probe_passed": False, "probe_error": "boom"}
            err_reports: dict[str, dict[str, Any]] = {
                bench.task.id: {"status": "ok", "probes": dict(err_probe)}
            }
            out_err = et._ensure_full_suite_probes_verified(tpl_p, err_reports, [bench])
            self.assertEqual(upgraded_called, [])
            self.assertEqual(err_reports[bench.task.id]["probes"], err_probe)
            self.assertFalse(out_err["full_suite_verified"])
            self.assertEqual(out_err["unverified_tasks"], [bench.task.id])


if __name__ == "__main__":
    unittest.main()
