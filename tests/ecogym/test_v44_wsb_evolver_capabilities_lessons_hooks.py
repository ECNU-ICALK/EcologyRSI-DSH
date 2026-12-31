"""V44 WS-B tests: NR-1 capabilities bridge SSoT & sandbox_accessible contract,
PF2-2 hidden-stage short-panel sequence steering & builtin online adaptation, NR-7a catastrophic
custom trainer warning, NR-2 lessons.md preservation & erasure guard, NR-4 multi-artifact IPC floor,
NR-5 _HOOK_RUNNER detached stdout & 3-arg contract docs, NR-6 flat-variant modules/ skip,
PF2-3 unified pareto_modularize & scikit-learn alias, and PF2-5 extreme near-clone sibling blocker.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ecogym.episodes.judge import Limits
from ecogym.episodes.models import ArtifactStore, ModelToolsConfig, ModelToolsContext
from ecogym.episodes.sandbox import Runtime, discover_runtime
from ecogym.episodes.sandbox import available as sandbox_available
from ecogym.episodes.tools import _HOOK_RUNNER, run_audit_hook
from ecogym.evolution.diff_policy import (
    classify_candidate_diff,
    detect_lessons_erasure,
    preserve_incumbent_lessons,
    substantive_lessons_lines,
    template_term_problems,
)
from ecogym.evolution.evolver import (
    EvolverSettings,
    EvolverTools,
    _acquired_resources_snapshot,
    _classify_acquired_resource_bridges,
    _count_declared_model_slots,
    _detect_short_panel_sequence_steering,
    _project_hidden_runtime,
    _seed_stepping_stone_slot,
    _target_stem_hardcoding_problems_in_template,
    _unimported_template_scratch_files,
    _verified_pareto_modularize,
    brief,
    hook_problems,
    render_acquired_resources_md,
    run_evolver,
)
from ecogym.harness import Harness, resolve
from ecogym.harness.modules import load_module_spec
from ecogym.kernel import clock
from ecogym.kernel.config import ConfigError
from ecogym.task.spec import Target
from ecogym.task.suite import SuiteGates, SuiteSpec

from .helpers import synthetic_bench, synthetic_task


def _dummy_runtime(root: Path) -> Runtime:
    fake_node = root / "node"
    (fake_node / "bin").mkdir(parents=True, exist_ok=True)
    fake_dsh = root / "dsh"
    if not fake_dsh.exists():
        fake_dsh.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_dsh.chmod(0o755)
    return Runtime(
        python=Path(sys.executable),
        python_roots=(Path(sys.prefix),),
        node_root=fake_node,
        dsh=fake_dsh,
    )


def _ok_report(score: float, *, forecast_digest: str = "sig_default", seconds: float = 1.0) -> dict:
    return {
        "status": "ok",
        "score": float(score),
        "coverage": 1.0,
        "fit_seconds": 0.1,
        "seconds": float(seconds),
        "origins": 10,
        "errors": [],
        "stderr": "",
        "cells": [{"cell": "y@1", "skill": float(score)}],
        "forecast_digest": forecast_digest,
    }


def _make_predictor_src(*, extra_lines: int = 0, import_mod: str | None = None, bias: float = 0.0) -> str:
    body_lines = [
        "import numpy as np",
        *(
            [f"from harness_modules.{import_mod} import run as _mod_run"]
            if import_mod
            else []
        ),
        "",
        "class Predictor:",
        "    def __init__(self, spec):",
        "        self.spec = spec",
        f"        self.bias = {bias!r}",
        "",
        "    def fit(self, history, future=None):",
        "        self.last = 0.0",
        "",
        "    def forecast(self, history, future=None):",
        "        out = {}",
        "        for t in self.spec.get('targets', []):",
        "            val = float(self.bias)",
        *(["            val = float(_mod_run(val))"] if import_mod else []),
        "            out[t] = [val for _ in self.spec.get('horizons', [1])]",
        "        return out",
    ]
    for idx in range(extra_lines):
        body_lines.append(f"_PAD_{idx} = {idx}")
    return "\n".join(body_lines) + "\n"


def _write_real_module(harness_root: Path, mod_id: str, *, scope: str = "predictor", extra_lines: int = 20) -> Path:
    mod_dir = harness_root / "modules" / mod_id
    mod_dir.mkdir(parents=True, exist_ok=True)
    (mod_dir / "module.toml").write_text(
        textwrap.dedent(
            f"""\
            schema = "ecogym.module/1"
            id = "{mod_id}"
            version = 1
            kind = "transform"
            scope = "{scope}"
            summary = "Deterministic domain-agnostic numeric clamp transform."
            entrypoint = "impl:run"
            timeout_ms = 2000
            requires = ["numpy"]

            [contract]
            inputs = "numeric scalar"
            outputs = "clipped float"
            deterministic = true
            causal = true
            domain_agnostic = true

            [attribution]
            root_cause_class = "variance_overfit"
            mechanism = "Clip extreme scalar residual outputs cleanly."
            generalization_scope = "Any numeric forecasting target."
            why_not_patch = "Reusable standalone transform primitive."
            evidence_refs = []
            """
        ),
        encoding="utf-8",
    )
    impl_lines = [
        "import numpy as np",
        "",
        "def run(x: float) -> float:",
        "    val = float(np.clip(float(x), -10.0, 10.0))",
        "    return val",
    ]
    for idx in range(extra_lines):
        impl_lines.append(f"_MOD_CONST_{idx} = {idx} * 0.001")
    (mod_dir / "impl.py").write_text("\n".join(impl_lines) + "\n", encoding="utf-8")
    (mod_dir / "contract_test.py").write_text(
        "from impl import run\nassert run(25.0) == 10.0\nassert run(-25.0) == -10.0\n",
        encoding="utf-8",
    )
    return mod_dir


def _build_tools(
    root: Path,
    *,
    incumbent: Harness | None = None,
    names: tuple[str, ...] = ("a", "b"),
    model_context: ModelToolsContext | None = None,
    view: dict | None = None,
    attribution_records: list | None = None,
    archived: dict[str, Harness] | None = None,
    suite_gates: SuiteGates | None = None,
) -> tuple[EvolverTools, object]:
    b1 = synthetic_bench()
    inc = incumbent or resolve("seed")
    work = root / "work"
    (work / "proposals").mkdir(parents=True, exist_ok=True)
    for cname in names:
        cdir = work / "candidates" / cname
        if cdir.exists():
            shutil.rmtree(cdir)
        shutil.copytree(inc.root, cdir)
        (work / "proposals" / f"{cname}.md").write_text(
            f"# 候选 {cname}\n\n## 起点\nincumbent\n\n## 改了什么\n修改测试模板结构以验证门控行为。\n\n"
            "## 依据\n本地验证分析。\n\n## 预期\n提升泛化稳健性。\n\n## 风险\n低。\n",
            encoding="utf-8",
        )
    tools = EvolverTools(
        root=root,
        incumbent=inc,
        names=names,
        tag="test",
        smoke=b1,
        runtime=_dummy_runtime(root),
        limits=Limits(),
        forbidden=(),
        deadline=clock.now() + 3600.0,
        usage=dict,
        event=lambda *_: None,
        generation=3,
        archived=archived,
        model_context=model_context,
        suite_gates=suite_gates,
        view=view,
        attribution_records=attribution_records or (),
    )
    return tools, b1


class TestV44WSBNR1CapabilitiesBridgeAndSandboxAccessibility(unittest.TestCase):
    """[P0 · NR-1 & PF2-1 consumer] Capabilities SSoT in _classify_acquired_resource_bridges & host-cache contract."""

    def test_preinstalled_chronos_unlocked_via_explicit_capabilities_and_missing_dep_still_blocked(self) -> None:
        snap = {
            "acquired_models_dir": "/opt/ecogym/acquired_models",
            "packages": [],
            "models": [
                {
                    "repo_id": "amazon/chronos-2",
                    "local_path": "/opt/ecogym/acquired_models/amazon__chronos-2",
                    "sandbox_accessible": True,
                },
                {
                    "repo_id": "amazon/chronos-bolt-small",
                    "local_path": "/opt/ecogym/acquired_models/amazon__chronos-bolt-small",
                    "sandbox_accessible": True,
                },
            ],
        }
        # Full probe_capabilities() shape (nested under "models")
        full_caps = {
            "model_runtime_ready": True,
            "models": {
                "chronos2": {"status": "ready", "missing_packages": []},
                "chronos2_cov": {"status": "ready", "missing_packages": []},
                "chronos_bolt": {"status": "uncached", "missing_packages": []},
            },
        }
        info = _classify_acquired_resource_bridges(snap, model_context=None, capabilities=full_caps)
        by_repo = {m["repo_id"]: m for m in info["models"]}
        self.assertEqual(by_repo["amazon/chronos-2"]["bridge_status"], "ecogym_models_unlocked")
        self.assertEqual(by_repo["amazon/chronos-bolt-small"]["bridge_status"], "ecogym_models_unlocked")
        self.assertIn("chronos2_cov", info["ready_pretrained_ids"])
        self.assertIn("chronos_bolt", info["ready_pretrained_ids"])

        # Direct models sub-dict with available=True OR status="unknown" + missing_packages=[]
        sub_caps = {
            "chronos2": {"available": True},
            "chronos2_cov": {"status": "unknown", "missing_packages": []},
            "chronos_bolt": {"status": "missing_dep", "missing_packages": ["chronos-forecasting>=1.4"]},
        }
        info2 = _classify_acquired_resource_bridges(snap, model_context=None, capabilities=sub_caps)
        by_repo2 = {m["repo_id"]: m for m in info2["models"]}
        self.assertEqual(by_repo2["amazon/chronos-2"]["bridge_status"], "ecogym_models_unlocked")
        self.assertEqual(by_repo2["amazon/chronos-bolt-small"]["bridge_status"], "ecogym_models_missing_package")

        # unsupported / cuda_only with empty missing_packages must NOT falsely unlock
        blocked_caps = {
            "chronos2": {"status": "unsupported", "missing_packages": []},
            "chronos2_cov": {"status": "cuda_only", "missing_packages": []},
            "chronos_bolt": {"status": "missing_dep", "missing_packages": []},
        }
        info3 = _classify_acquired_resource_bridges(snap, model_context=None, capabilities=blocked_caps)
        for row in info3["models"]:
            self.assertEqual(row["bridge_status"], "ecogym_models_missing_package")

    def test_real_model_context_falls_back_to_probe_capabilities_and_surfaces_host_cache_note(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                model_training_enabled=True,
                model_acquire_enabled=True,
                model_device="cpu",
            )
            ctx = ModelToolsContext(config=cfg, artifacts=ArtifactStore(root / "arts"))
            self.assertFalse(hasattr(ctx, "capabilities"))

            fake_caps = {
                "model_runtime_ready": True,
                "hardware": {"effective_device": "cpu", "label": "CPU"},
                "models": {
                    "chronos2": {"status": "ready", "missing_packages": [], "device": "cpu"},
                    "chronos2_cov": {"status": "ready", "missing_packages": [], "device": "cpu"},
                },
            }
            snap = {
                "acquired_models_dir": "/opt/ecogym/acquired_models",
                "packages": [],
                "models": [
                    {
                        "repo_id": "amazon/chronos-2",
                        "local_path": "/root/.cache/huggingface/hub/models--amazon--chronos-2/snapshots/abc",
                        "sandbox_accessible": False,
                        "source": "host_catalog_hf_fallback",
                    },
                    {
                        # Legacy entry without explicit sandbox_accessible boolean -> inferred False from path!
                        "repo_id": "amazon/chronos-bolt-small",
                        "local_path": "/root/.cache/huggingface/hub/models--amazon--chronos-bolt-small/snapshots/def",
                        "source": "host_catalog_hf_fallback",
                    },
                ],
            }
            with patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=fake_caps):
                info = _classify_acquired_resource_bridges(snap, model_context=ctx)
                md = render_acquired_resources_md(snap, acquire_enabled=True, model_context=ctx)

            by_repo = {m["repo_id"]: m for m in info["models"]}
            c2 = by_repo["amazon/chronos-2"]
            self.assertEqual(c2["bridge_status"], "ecogym_models_unlocked")
            self.assertIs(c2["sandbox_accessible"], False)
            self.assertIn("ecogym_models.forecast_tsfm", c2["execution_contract"])
            self.assertIn("download_model_weights", c2["execution_contract"])
            self.assertIn("ECOGYM_ACQUIRED_MODELS_DIR", c2["execution_contract"])
            self.assertIn("amazon/chronos-2", info["host_cache_only_weights"])
            self.assertIs(by_repo["amazon/chronos-bolt-small"]["sandbox_accessible"], False)
            self.assertIn("ecogym_models.forecast_tsfm", md)
            self.assertIn("download_model_weights", md)

            # End-to-end through EvolverTools.list_model_tools()
            tools, _ = _build_tools(root, model_context=ctx)
            with (
                patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=fake_caps),
                patch("ecogym.evolution.evolver._acquired_resources_snapshot", return_value=snap),
            ):
                listed = tools.list_model_tools()
            listed_by_repo = {m["repo_id"]: m for m in listed["acquired_models"]}
            self.assertEqual(listed_by_repo["amazon/chronos-2"]["bridge_status"], "ecogym_models_unlocked")
            self.assertIn("amazon/chronos-2", listed["acquired_bridge_summary"]["host_cache_only_weights"])

    def test_acquired_resources_snapshot_lazily_infers_sandbox_accessible_for_legacy_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            acq_dir = Path(tmp) / "acquired_models"
            acq_dir.mkdir()
            inside = acq_dir / "org__in_sandbox"
            inside.mkdir()
            outside = Path(tmp) / "host_hf_cache" / "models--amazon--chronos-2"
            outside.mkdir(parents=True)
            from ecogym.episodes.models.acquire import AcquiredResourceRegistry

            AcquiredResourceRegistry(acq_dir).registry_path.write_text(
                json.dumps(
                    {
                        "schema": "ecogym.acquired-registry/1",
                        "packages": {},
                        "models": {
                            "org/in-sandbox": {"repo_id": "org/in-sandbox", "local_path": str(inside)},
                            "amazon/chronos-2": {"repo_id": "amazon/chronos-2", "local_path": str(outside)},
                        },
                    }
                ),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir)}):
                snap = _acquired_resources_snapshot()
            by_repo = {m["repo_id"]: m for m in snap["models"]}
            self.assertIs(by_repo["org/in-sandbox"]["sandbox_accessible"], True)
            self.assertEqual(by_repo["org/in-sandbox"]["storage_scope"], "acquired_models_dir")
            self.assertIs(by_repo["amazon/chronos-2"]["sandbox_accessible"], False)
            self.assertEqual(by_repo["amazon/chronos-2"]["storage_scope"], "host_hf_cache_only")


class TestV44WSBPF22ShortPanelHiddenSteeringOnlineAdaptAndNR7a(unittest.TestCase):
    """[P0 · PF2-2 + P2 · NR-7a] Hidden-stage sequence steering, builtin online adapt, and catastrophic uq warning."""

    def test_hidden_rejected_sequence_families_activate_short_panel_steering_unless_adopted_win_exists(self) -> None:
        dig_glv = "1111111111111111111111111111111111111111111111111111111111111111"
        dig_mirnn = "2222222222222222222222222222222222222222222222222222222222222222"
        # Both artifacts had positive local blend_uq_gain and safe_for_inference=True!
        arts = [
            {
                "digest": dig_glv,
                "name": "glv_ude_cid",
                "kind": "sequence",
                "trainer": "custom:train_glv_ude_cid.py",
                "metrics": {"blend_uq_gain": 0.0085, "safe_for_inference": True},
            },
            {
                "digest": dig_mirnn,
                "name": "mirnn_masked",
                "kind": "sequence",
                "trainer": "mirnn_masked",
                "metrics": {"blend_uq_gain": 0.0112, "safe_for_inference": True},
            },
        ]
        # Local metrics alone -> 0 falsified -> steering inactive
        local_only = _detect_short_panel_sequence_steering(
            artifacts=arts,
            enabled_tabular_trainers=["tabm", "realmlp"],
            max_p90_segment_len=12.0,
        )
        self.assertFalse(local_only["active"])
        self.assertEqual(local_only["falsified_sequence_count"], 0)

        # Hidden rejections in view & attribution ledger -> BOTH falsified -> steering ACTIVE!
        view_regressed = {
            "rounds": [
                {
                    "generation": 6,
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "cand_g6a",
                            "status": "not_adopted",
                            "artifact_digests": [dig_glv],
                            "decision": {"adopted": False, "delta": -0.00481},
                        },
                        {
                            "name": "b",
                            "digest": "cand_g6b",
                            "status": "not_adopted",
                            "artifact_digests": [dig_mirnn[:16]],
                            "decision": {"adopted": False, "delta": 0.0},
                        },
                    ],
                }
            ],
            "adoptions": [],
        }
        attr_records = [
            {
                "label": "g6b",
                "digest": "cand_g6b",
                "adopted": False,
                "hidden_delta": 0.0,
                "verdict": "LOCAL_TO_HIDDEN_ILLUSION",
            }
        ]
        steered = _detect_short_panel_sequence_steering(
            artifacts=arts,
            enabled_tabular_trainers=["tabm", "realmlp"],
            max_p90_segment_len=12.0,
            view=view_regressed,
            attribution_records=attr_records,
        )
        self.assertTrue(steered["active"])
        self.assertEqual(steered["falsified_sequence_count"], 2)
        self.assertEqual(steered["hidden_falsified_sequence_families"], ["glv_ude_cid", "mirnn_masked"])
        self.assertEqual(steered["recommended_trainer_interfaces"], ["tabular"])

        # If one sequence family achieved an adopted hidden win, it must NOT count as hidden-falsified!
        view_with_win = {
            "rounds": [
                *view_regressed["rounds"],
                {
                    "generation": 7,
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "cand_g7a_win",
                            "status": "adopted",
                            "artifact_digests": [dig_mirnn],
                            "decision": {"adopted": True, "delta": 0.012},
                        }
                    ],
                },
            ],
            "adoptions": [{"digest": "cand_g7a_win"}],
        }
        not_steered = _detect_short_panel_sequence_steering(
            artifacts=arts,
            enabled_tabular_trainers=["tabm", "realmlp"],
            max_p90_segment_len=12.0,
            view=view_with_win,
            attribution_records=attr_records,
        )
        self.assertFalse(not_steered["active"])
        self.assertEqual(not_steered["hidden_falsified_sequence_families"], ["glv_ude_cid"])

    def test_brief_and_list_model_tools_propagate_hidden_short_panel_steering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
                model_acquire_enabled=False,
                model_device="cpu",
            )
            ctx = ModelToolsContext(config=cfg, artifacts=ArtifactStore(root / "arts"))
            dig_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            dig_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
            view = {
                "model_artifacts": [
                    {"digest": dig_a, "name": "dlinear_revin", "kind": "sequence", "trainer": "dlinear_revin"},
                    {"digest": dig_b, "name": "mirnn_masked", "kind": "sequence", "trainer": "mirnn_masked"},
                ],
                "rounds": [
                    {
                        "generation": 6,
                        "candidates": [
                            {
                                "name": "a",
                                "digest": "c6a",
                                "status": "not_adopted",
                                "artifact_digests": [dig_a],
                                "decision": {"adopted": False, "delta": -0.005},
                            },
                            {
                                "name": "b",
                                "digest": "c6b",
                                "status": "not_adopted",
                                "artifact_digests": [dig_b],
                                "decision": {"adopted": False, "delta": -0.007},
                            },
                        ],
                    }
                ],
                "adoptions": [],
            }
            tools, b1 = _build_tools(root, model_context=ctx, view=view)
            with (
                patch("ecogym.evolution.evolver._compute_benches_max_p90_segment_len", return_value=12.0),
                patch(
                    "ecogym.episodes.models.catalog.probe_capabilities",
                    return_value={"model_runtime_ready": True, "hardware": {"effective_device": "cpu"}, "models": {}},
                ),
            ):
                listed = tools.list_model_tools()
                suite = SuiteSpec(
                    id="s@1",
                    title="test",
                    train=(b1.task.id,),
                    holdout=(),
                    gates=SuiteGates(),
                )
                md = brief(
                    generation=7,
                    suite=suite,
                    tasks=[b1.task],
                    benches={b1.task.id: b1},
                    names=("a", "b"),
                    repeats=1,
                    episode_minutes=10.0,
                    episode_tokens=10000,
                    model=None,
                    incumbent=tools.incumbent,
                    limits=Limits(),
                    forbidden=(),
                    minutes=10.0,
                    tokens=10000,
                    deadline=clock.now() + 600.0,
                    model_context=ctx,
                    view=view,
                )
            self.assertTrue((listed.get("short_panel_sequence_steering") or {}).get("active"))
            self.assertIn("短面板转向", md)

            # Pre-flight in train_standalone_model MUST steer away from a 3rd sequence architecture!
            from ecogym.episodes.mcp import ToolError

            with (
                patch("ecogym.evolution.evolver._compute_benches_max_p90_segment_len", return_value=12.0),
                self.assertRaises(ToolError) as err_ctx,
            ):
                tools.train_standalone_model(
                    name="third_seq",
                    kind="sequence",
                    trainer_or_script="nsm_ude_pulse",
                )
            self.assertIn("short-panel sequence saturation", str(err_ctx.exception))

    def test_builtin_sequence_ood_warning_runs_online_adaptation_and_custom_catastrophic_uq_warns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
                model_acquire_enabled=False,
                model_device="cpu",
            )
            arts = ArtifactStore(root / "arts")
            ctx = ModelToolsContext(config=cfg, artifacts=arts)
            tools, b1 = _build_tools(root, model_context=ctx)

            # 1) Builtin sequence trainer with ood_overfit_warning + safe_for_inference=True MUST still run online adapt
            dig_seq = "3333333333333333333333333333333333333333333333333333333333333333"
            manifest_seq = {
                "digest": dig_seq,
                "name": "builtin_seq_ood",
                "kind": "sequence",
                "trainer": "dlinear_revin",
                "weights_file": "weights.npz",
                "max_stage": "calibration_fit_prefix",
                "train_tasks": [b1.task.id],
                "config": {},
                "feature_schema": {},
                "metrics": {},
            }
            eval_calls: list[str] = []

            def _fake_eval_probe(tpl_dir: Path, **kwargs: object) -> dict:
                lbl = str(kwargs.get("label") or "")
                eval_calls.append(lbl)
                if "online_adapt" in lbl:
                    return {
                        "status": "ok",
                        "scope": "fast",
                        "mean": 0.23,
                        "pre_mean": 0.24,
                        "blend_w": 0.2,
                        "blend_uq_gain": 0.015,
                        "blend_uq_score": 0.25,
                        "blend_pre_gain": 0.014,
                        "blend_probe_safe": True,
                    }
                return {
                    "status": "ok",
                    "scope": "fast",
                    "mean": 0.14,
                    "pre_mean": 0.28,  # pre_to_uq_drop = 0.14 -> triggers ood_overfit_warning!
                    "blend_w": 0.2,
                    "blend_uq_gain": 0.008,
                    "blend_uq_score": 0.22,
                    "blend_pre_gain": 0.02,
                    "blend_probe_safe": True,
                }

            fake_ood_safe = {
                "safe_for_inference": True,
                "recommended_blend_w": 0.2,
                "effective_blend_uq_gain": 0.008,
                "ood_overfit_warning": "pre_to_uq drop > 0.10",
                "pre_to_uq_drop": 0.14,
                "unsafe_reasons": [],
            }
            class _FakeBroker:
                def train_standalone(self, **_kw: object) -> dict:
                    return {
                        "artifact_digest": dig_seq,
                        "manifest": dict(manifest_seq),
                        "device_used": "cpu",
                    }

                def close(self) -> None:
                    pass

            with (
                patch("ecogym.episodes.models.broker.ModelBroker", return_value=_FakeBroker()),
                patch.object(tools, "_evaluate_probe_template", side_effect=_fake_eval_probe),
                patch("ecogym.evolution.evolver._evaluate_standalone_artifact_ood_gate", return_value=fake_ood_safe),
                patch.object(arts, "verify", return_value={"manifest": dict(manifest_seq)}),
                patch.object(arts, "update_metrics", side_effect=lambda _d, m: {**manifest_seq, "metrics": dict(m)}),
            ):
                res_builtin = tools.train_standalone_model(
                    name="builtin_seq_ood",
                    kind="sequence",
                    trainer_or_script="dlinear_revin",
                    eval_scope="fast",
                )
            self.assertTrue(res_builtin["ok"])
            self.assertTrue(
                any("online_adapt" in c for c in eval_calls),
                f"Expected online_adapt probe for builtin sequence trainer, got {eval_calls}",
            )
            self.assertIsNotNone(res_builtin.get("eval_with_online_adaptation"))
            self.assertNotIn("catastrophic_custom_trainer_warning", res_builtin)

            # 2) Custom trainer with catastrophic uq_mean < -0.25 emits loud warning against dead_end!
            script_p = tools.work / "train_broken_custom.py"
            script_p.write_text("# custom script placeholder\n", encoding="utf-8")
            dig_cust = "4444444444444444444444444444444444444444444444444444444444444444"
            manifest_cust = {
                "digest": dig_cust,
                "name": "broken_custom",
                "kind": "tabular",
                "trainer": "custom:train_broken_custom.py",
                "weights_file": "weights.npz",
                "model_def_file": "model_def.py",
                "inference_track": "sandbox_py",
                "max_stage": "calibration_fit_prefix",
                "train_tasks": [b1.task.id],
                "config": {},
                "feature_schema": {},
                "metrics": {},
            }
            with (
                patch.object(
                    tools,
                    "_run_custom_trainer_script",
                    return_value={
                        "artifact_digest": dig_cust,
                        "manifest": dict(manifest_cust),
                        "device_used": "cpu",
                        "inference_track": "sandbox_py",
                        "has_model_def": True,
                    },
                ),
                patch.object(
                    tools,
                    "_evaluate_probe_template",
                    return_value={
                        "status": "ok",
                        "scope": "fast",
                        "mean": -0.48,
                        "pre_mean": -0.45,
                        "blend_w": 0.0,
                        "blend_uq_gain": 0.0,
                    },
                ),
                patch.object(arts, "verify", return_value={"manifest": dict(manifest_cust)}),
                patch.object(arts, "update_metrics", side_effect=lambda _d, m: {**manifest_cust, "metrics": dict(m)}),
            ):
                res_cust = tools.train_standalone_model(
                    name="broken_custom",
                    kind="tabular",
                    trainer_or_script="train_broken_custom.py",
                    eval_scope="fast",
                )
            self.assertTrue(res_cust["ok"])
            cat_warn = str(res_cust.get("catastrophic_custom_trainer_warning") or "")
            self.assertTrue(cat_warn, res_cust)
            self.assertIn("dead_end", cat_warn)
            self.assertIn("-0.4800", cat_warn)

            # 3) Contract dry-run / rename invariance failure MUST NOT be flipped safe=True by online adaptation!
            script_inv_p = tools.work / "train_inv_fail_custom.py"
            script_inv_p.write_text("# custom invariance-failing script placeholder\n", encoding="utf-8")
            dig_inv_fail = "5555555555555555555555555555555555555555555555555555555555555555"
            manifest_inv_fail = {
                **manifest_cust,
                "digest": dig_inv_fail,
                "name": "inv_fail_custom",
                "trainer": "custom:train_inv_fail_custom.py",
            }
            inv_eval_calls: list[str] = []

            def _fake_eval_inv_fail(_tpl_dir: Path, **kw: object) -> dict:
                lbl = str(kw.get("label") or "")
                inv_eval_calls.append(lbl)
                if "online_adapt" in lbl:
                    return {
                        "status": "ok",
                        "scope": "fast",
                        "mean": 0.27,
                        "pre_mean": 0.28,
                        "blend_w": 0.30,
                        "blend_uq_gain": 0.030,
                        "blend_probe_safe": True,
                        "probes": {"passed": True, "pass_rate": 1.0},
                    }
                return {
                    "status": "ok",
                    "scope": "fast",
                    "mean": 0.14,
                    "pre_mean": 0.28,
                    "blend_w": 0.20,
                    "blend_uq_gain": 0.005,
                    "blend_probe_safe": True,
                    "probes": {"passed": True, "pass_rate": 1.0},
                }

            with (
                patch.object(
                    tools,
                    "_run_custom_trainer_script",
                    return_value={
                        "artifact_digest": dig_inv_fail,
                        "manifest": dict(manifest_inv_fail),
                        "device_used": "cpu",
                        "inference_track": "sandbox_py",
                        "has_model_def": True,
                        "contract_dry_run": {
                            "ok": False,
                            "rename_invariance_passed": False,
                            "max_rename_diff": 0.42,
                        },
                    },
                ),
                patch.object(tools, "_evaluate_probe_template", side_effect=_fake_eval_inv_fail),
                patch.object(arts, "verify", return_value={"manifest": dict(manifest_inv_fail)}),
                patch.object(
                    arts,
                    "update_metrics",
                    side_effect=lambda _d, m: {**manifest_inv_fail, "metrics": dict(m)},
                ),
            ):
                res_inv_fail = tools.train_standalone_model(
                    name="inv_fail_custom",
                    kind="tabular",
                    trainer_or_script="train_inv_fail_custom.py",
                    eval_scope="fast",
                )
            self.assertTrue(res_inv_fail["ok"])
            self.assertTrue(any("online_adapt" in c for c in inv_eval_calls), inv_eval_calls)
            self.assertFalse(res_inv_fail["safe_for_inference"])
            self.assertFalse(res_inv_fail.get("requires_online_adaptation", False))


class TestV44WSBNR2LessonsPreservationAndErasureGuard(unittest.TestCase):
    """[P1 · NR-2] Preserve incumbent lessons.md on non-incumbent forks & block wholesale erasure."""

    def test_substantive_lessons_lines_erasure_detector_and_preserve_merge(self) -> None:
        seed_placeholder = "# 经验\n\n（暂无。回合结束后，被采纳的经验会写在这里。）\n"
        self.assertEqual(substantive_lessons_lines(seed_placeholder), [])

        rich_lessons = textwrap.dedent(
            """\
            # 经验

            ## 已验证机制
            - 使用滚动时间窗交叉验证避免泄漏。
            - 已知未来协变量与目标做同向一阶差分融合。
            - 对常数退化特征在回归前做方差过滤。
            - 控制变量单调响应约束在混合权重后保持不变。
            - 多尺度任务需按采样步长独立归一化。
            """
        )
        self.assertEqual(len(substantive_lessons_lines(rich_lessons)), 5)

        er_wipe = detect_lessons_erasure(rich_lessons, seed_placeholder)
        self.assertTrue(er_wipe["erased"])
        self.assertEqual(er_wipe["incumbent_lines"], 5)
        self.assertEqual(er_wipe["candidate_lines"], 0)
        self.assertGreater(er_wipe["deleted_ratio"], 0.5)

        er_down_to_2 = detect_lessons_erasure(
            rich_lessons, "# 经验\n- 使用滚动时间窗交叉验证避免泄漏。\n- 仅保留一条新说明。\n"
        )
        self.assertTrue(er_down_to_2["erased"])

        er_distilled_to_3 = detect_lessons_erasure(
            rich_lessons,
            "# 经验\n- 精简条目一：滚动交叉验证防泄漏。\n"
            "- 精简条目二：协变量差分融合。\n- 精简条目三：保留单调控制约束。\n",
        )
        self.assertFalse(er_distilled_to_3["erased"])

        with tempfile.TemporaryDirectory() as tmp:
            inc_r = Path(tmp) / "inc"
            tgt_empty = Path(tmp) / "tgt_empty"
            tgt_partial = Path(tmp) / "tgt_partial"
            for d in (inc_r, tgt_empty, tgt_partial):
                (d / "memory").mkdir(parents=True)
            (inc_r / "memory" / "lessons.md").write_text(rich_lessons, encoding="utf-8")
            (tgt_empty / "memory" / "lessons.md").write_text(seed_placeholder, encoding="utf-8")
            (tgt_partial / "memory" / "lessons.md").write_text(
                "# 经验\n- 使用滚动时间窗交叉验证避免泄漏。\n- 旧分支独有发现：滞后中位数抗噪。\n",
                encoding="utf-8",
            )

            self.assertTrue(preserve_incumbent_lessons(inc_r, tgt_empty))
            self.assertEqual((tgt_empty / "memory" / "lessons.md").read_text(encoding="utf-8"), rich_lessons)

            self.assertTrue(preserve_incumbent_lessons(inc_r, tgt_partial))
            merged = (tgt_partial / "memory" / "lessons.md").read_text(encoding="utf-8")
            self.assertEqual(len(substantive_lessons_lines(merged)), 6)
            self.assertIn("旧分支独有发现：滞后中位数抗噪。", merged)
            # Calling again when target >= incumbent is a no-op
            self.assertFalse(preserve_incumbent_lessons(inc_r, tgt_partial))

    def test_stepping_stone_fork_preserves_lessons_and_check_candidate_blocks_unjustified_erasure(self) -> None:
        rich_lessons = "\n".join([
            "# 经验",
            "",
            "- 滚动时间窗交叉验证比单窗稳定。",
            "- 未来协变量应做差分并检验因果方向。",
            "- 常数特征在拟合前必须剔除。",
            "- 控制变量单调响应约束在加权后须保留。",
            "- 跨任务模型应使用列角色投影而非硬编码列名。",
        ]) + "\n"
        seed_placeholder = "# 经验\n\n（暂无。回合结束后，被采纳的经验会写在这里。）\n"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_seed = resolve("seed")
            inc_dir = root / "inc"
            old_branch_dir = root / "old_branch"
            shutil.copytree(base_seed.root, inc_dir)
            shutil.copytree(base_seed.root, old_branch_dir)
            (inc_dir / "memory" / "lessons.md").write_text(rich_lessons, encoding="utf-8")
            (inc_dir / "template" / "predictor.py").write_text(_make_predictor_src(bias=0.1), encoding="utf-8")
            (old_branch_dir / "memory" / "lessons.md").write_text(seed_placeholder, encoding="utf-8")
            (old_branch_dir / "template" / "predictor.py").write_text(_make_predictor_src(bias=0.2), encoding="utf-8")

            inc_h = Harness.load(inc_dir)
            old_h = Harness.load(old_branch_dir)

            # _seed_stepping_stone_slot (full fork) must preserve incumbent's accumulated lessons.md
            slot_dst = root / "slot_fork"
            scope, _ = _seed_stepping_stone_slot(inc_h, old_h, slot_dst, preserve_incumbent_shell=False)
            self.assertEqual(scope, "full")
            self.assertEqual(
                len(substantive_lessons_lines((slot_dst / "memory" / "lessons.md").read_text(encoding="utf-8"))),
                5,
            )

            # check_candidate: wiping lessons.md without justification -> hard-blocked AND trivial_doc_edit_ok=False
            tools, b1 = _build_tools(root, incumbent=inc_h, names=("a", "b", "c"))
            cand_a = tools.work / "candidates" / "a"
            (cand_a / "template" / "predictor.py").write_text(_make_predictor_src(bias=0.35), encoding="utf-8")
            (cand_a / "memory" / "lessons.md").write_text(seed_placeholder, encoding="utf-8")

            # Verify diff_policy classification directly too
            diff_cls = classify_candidate_diff(
                changes=[
                    {"path": "template/predictor.py", "status": "modified", "added": 1, "removed": 1},
                    {"path": "memory/lessons.md", "status": "modified", "added": 1, "removed": 5},
                ],
                incumbent_root=inc_h.root,
                incumbent_agent=inc_h.agent,
                candidate_root=cand_a,
                candidate_agent=inc_h.agent,
                is_bounded_doc_fn=lambda _caps: True,
            )
            self.assertTrue(diff_cls.lessons_erased)
            self.assertFalse(diff_cls.trivial_doc_edit_ok)
            self.assertFalse(diff_cls.bounded_lessons_only_ok)

            inc_rep = {b1.task.id: _ok_report(0.20, forecast_digest="inc_sig")}
            cand_rep = {b1.task.id: _ok_report(0.25, forecast_digest="cand_sig_a")}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_rep),
                patch("ecogym.evolution.evolver.run_schema_renaming_invariance_probe", return_value={"checked": False}),
            ):
                chk_a = tools.check_candidate("a")
            self.assertFalse(chk_a["ok"], chk_a)
            self.assertFalse(bool(chk_a.get("trivial_doc_edit")))
            self.assertTrue(any("memory/lessons.md" in p for p in chk_a["problems"]), chk_a["problems"])

            # Candidate b: explicit retirement rationale in proposal -> NOT blocked, warning emitted, not trivial
            cand_b = tools.work / "candidates" / "b"
            (cand_b / "template" / "predictor.py").write_text(_make_predictor_src(bias=0.45), encoding="utf-8")
            (cand_b / "memory" / "lessons.md").write_text(seed_placeholder, encoding="utf-8")
            (tools.work / "proposals" / "b.md").write_text(
                "# 候选 b\n\n## 起点\nincumbent\n\n## 改了什么\n升级模板并清理淘汰过期 memory/lessons.md 条目。\n\n"
                "## 依据\n旧经验已被代码化，显式清理 memory/lessons.md 以防冲突。\n\n"
                "## 预期\n提升表现。\n\n## 风险\n低。\n",
                encoding="utf-8",
            )
            cand_b_rep = {b1.task.id: _ok_report(0.26, forecast_digest="cand_sig_b")}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_b_rep),
                patch("ecogym.evolution.evolver.run_schema_renaming_invariance_probe", return_value={"checked": False}),
            ):
                chk_b = tools.check_candidate("b")
            self.assertTrue(chk_b["ok"], chk_b.get("problems"))
            self.assertFalse(bool(chk_b.get("trivial_doc_edit")))
            self.assertTrue(any("memory/lessons.md" in w for w in chk_b["warnings"]), chk_b["warnings"])

            # Candidate c: legitimate bounded addition to lessons.md -> still passes with trivial_doc_edit=True
            cand_c = tools.work / "candidates" / "c"
            (cand_c / "template" / "predictor.py").write_text(_make_predictor_src(bias=0.55), encoding="utf-8")
            (cand_c / "memory" / "lessons.md").write_text(
                rich_lessons + "- 新增经验：残差裁剪需保留尾部非对称响应。\n",
                encoding="utf-8",
            )
            cand_c_rep = {b1.task.id: _ok_report(0.27, forecast_digest="cand_sig_c")}
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value=cand_c_rep),
                patch("ecogym.evolution.evolver.run_schema_renaming_invariance_probe", return_value={"checked": False}),
            ):
                chk_c = tools.check_candidate("c")
            self.assertTrue(chk_c["ok"], chk_c.get("problems"))
            self.assertTrue(bool(chk_c.get("trivial_doc_edit")))

    def test_run_evolver_non_incumbent_beam_parent_fork_preserves_incumbent_lessons(self) -> None:
        from ecogym.kernel.ledger import Ledger

        rich_lessons = "\n".join([
            "# 经验",
            "",
            "- 滚动时间窗交叉验证比单窗稳定。",
            "- 未来协变量应做差分并检验因果方向。",
            "- 常数特征在拟合前必须剔除。",
            "- 控制变量单调响应约束在加权后须保留。",
            "- 跨任务模型应使用列角色投影而非硬编码列名。",
        ]) + "\n"
        seed_placeholder = "# 经验\n\n（暂无。回合结束后，被采纳的经验会写在这里。）\n"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_seed = resolve("seed")
            inc_dir = root / "inc"
            beam_parent_dir = root / "g1a"
            shutil.copytree(base_seed.root, inc_dir)
            shutil.copytree(base_seed.root, beam_parent_dir)
            (inc_dir / "memory" / "lessons.md").write_text(rich_lessons, encoding="utf-8")
            (inc_dir / "template" / "predictor.py").write_text(_make_predictor_src(bias=0.1), encoding="utf-8")
            (beam_parent_dir / "memory" / "lessons.md").write_text(seed_placeholder, encoding="utf-8")
            (beam_parent_dir / "template" / "predictor.py").write_text(_make_predictor_src(bias=0.2), encoding="utf-8")
            inc_h = Harness.load(inc_dir)
            beam_parent_h = Harness.load(beam_parent_dir)

            b1 = synthetic_bench()
            suite = SuiteSpec(
                id="s@1",
                title="test",
                train=(b1.task.id,),
                holdout=(),
                gates=SuiteGates(),
            )
            ledger_path = root / "ledger.sqlite"
            with Ledger(ledger_path) as lg:
                lg.append("run_started", "r1", {"suite": suite.id, "seed": inc_h.digest})

            seen_lessons: list[str] = []

            class _FakeGateway:
                def __init__(self) -> None:
                    self.deadline = clock.now() + 600.0
                    self.token_budget = 10000
                    self.budget_hint_callback = None
                    self.has_deepseek = False
                    self.has_search = False
                    self.has_free_search = False
                    self.url = "http://127.0.0.1:0"
                    self.token = "tok"
                    self.stop_reason = None
                    self.calls = 0

                def __enter__(self) -> _FakeGateway:
                    return self

                def __exit__(self, *_a: object) -> None:
                    return None

                def close(self) -> None:
                    return None

                def usage(self) -> dict:
                    return {"input": 0, "output": 0, "total": 0}

            def _fake_run_agent(*_args: object, **kwargs: object) -> object:
                workspace = Path(kwargs["root"]) / "work"
                lp = workspace / "candidates" / "a" / "memory" / "lessons.md"
                seen_lessons.append(lp.read_text(encoding="utf-8"))
                return SimpleNamespace(
                    status="ok",
                    activity={"tool_calls": {}},
                    summary=lambda: {"status": "ok", "turns": 1},
                    to_dict=lambda: {"status": "ok", "turns": 1},
                    usage={},
                )

            view = {
                "run_id": "r1",
                "suite": {"id": suite.id, "train": [b1.task.id]},
                "incumbent": inc_h.digest,
                "seed": {"digest": inc_h.digest},
                "rounds": [],
                "adoptions": [],
            }
            settings = EvolverSettings(model="fake/model", candidates=1, minutes=5.0, tokens=10000)
            sc_dir = root / "scratch"
            hm_dir = root / "home"
            sc_dir.mkdir()
            hm_dir.mkdir()
            with (
                patch("ecogym.evolution.evolver.scratch_root", return_value=sc_dir),
                patch("ecogym.evolution.evolver.ecogym_home", return_value=hm_dir),
                patch("ecogym.evolution.evolver.discover_runtime", return_value=_dummy_runtime(root)),
                patch("ecogym.evolution.evolver.make_gateway", return_value=_FakeGateway()),
                patch("ecogym.evolution.evolver.run_agent", side_effect=_fake_run_agent),
                patch("ecogym.evolution.evolver.run_schema_renaming_invariance_probe", return_value={"checked": False}),
            ):
                run_evolver(
                    run_id="r1",
                    generation=3,
                    incumbent=inc_h,
                    suite=suite,
                    tasks=[b1.task],
                    benches={b1.task.id: b1},
                    view=view,
                    ledger_path=ledger_path,
                    settings=settings,
                    repeats=1,
                    episode_minutes=5.0,
                    episode_tokens=10000,
                    model=None,
                    limits=Limits(),
                    starting=beam_parent_h,
                    starting_label="g1a",
                    fast_track_note="",
                    allow_discovery=False,
                    extra_archived={"g1a": beam_parent_h},
                )
            self.assertEqual(len(seen_lessons), 1)
            self.assertEqual(len(substantive_lessons_lines(seen_lessons[0])), 5)
            self.assertEqual(seen_lessons[0], rich_lessons)


class TestV44WSBNR4NR5NR6IPCAndHooksAndFlatVariants(unittest.TestCase):
    """[P1 · NR-4, NR-5, NR-6] Multi-artifact IPC floor, detached hook stdout, flat-variant modules/ skip."""

    def test_multi_artifact_ipc_floor_avoids_false_alarm_but_catches_inner_loop_storm(self) -> None:
        b1 = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            tpl = Path(tmp) / "template"
            tpl.mkdir()
            # 2 distinct artifacts -> 2 slots -> floor = 2.50
            (tpl / "model_tools.json").write_text(
                json.dumps(
                    {
                        "schema": "ecogym.model-tools/1",
                        "artifacts": [
                            {"alias": "tab_pool", "digest": "a" * 64},
                            {"alias": "sciml_mirnn", "digest": "b" * 64},
                            {"alias": "dup_alias", "digest": "a" * 64},  # duplicate digest deduplicated
                        ],
                    }
                ),
                encoding="utf-8",
            )
            slots_2 = _count_declared_model_slots(tpl)
            self.assertEqual(slots_2, 2)

            # 2.43 calls/origin (exact v42_mc2_b #1077 case) -> NO warning for 2 slots, YES warning for 1 slot
            rep_243 = {
                b1.task.id: {
                    "status": "ok",
                    "origins": 100,
                    "seconds": 3.0,
                    "fit_seconds": 0.2,
                    "median_ms_per_origin": 10.0,
                    "ipc_calls": 243,
                }
            }
            proj_2 = _project_hidden_runtime(rep_243, [b1], limits=Limits(), mode_b=True, declared_model_slots=slots_2)
            self.assertIsNone(proj_2["ipc_advisory"])
            self.assertEqual(proj_2["ipc_advisory_floor"], 2.5)

            proj_1 = _project_hidden_runtime(rep_243, [b1], limits=Limits(), mode_b=True, declared_model_slots=1)
            self.assertIsNotNone(proj_1["ipc_advisory"])

            # Inner-loop storm (6.0 calls/origin) STILL flagged even with 2 or 3 declared slots!
            rep_600 = {b1.task.id: {**rep_243[b1.task.id], "ipc_calls": 600}}
            proj_storm = _project_hidden_runtime(rep_600, [b1], limits=Limits(), mode_b=True, declared_model_slots=3)
            self.assertIsNotNone(proj_storm["ipc_advisory"])
            self.assertIn("(target, h)", str(proj_storm["ipc_advisory"]))

            # Adding 1 pretrained model -> 3 slots -> floor 3.75
            (tpl / "model_tools.json").write_text(
                json.dumps(
                    {
                        "schema": "ecogym.model-tools/1",
                        "artifacts": [
                            {"alias": "a1", "digest": "a" * 64},
                            {"alias": "a2", "digest": "b" * 64},
                        ],
                        "pretrained": [{"alias": "tsfm", "model_id": "chronos2_cov"}],
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(_count_declared_model_slots(tpl), 3)

    def test_hook_runner_isolates_stdout_prints_and_hook_problems_documents_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hook_dir = root / "hooks"
            hook_dir.mkdir(parents=True)
            noisy_print_hook = hook_dir / "audit_submission.py"
            noisy_print_hook.write_text(
                textwrap.dedent(
                    """\
                    print("TOP_LEVEL_STDOUT_NOISE")

                    def audit(summary, selection, files):
                        print("DEBUG_INSIDE_AUDIT", summary, selection)
                        if not selection.get("passed"):
                            return ["informational note without nudge"]
                        return ["clean warning from audit"]
                    """
                ),
                encoding="utf-8",
            )
            payload = {
                "summary": {"status": "ok", "score": 0.25},
                "selection": {"passed": True, "delta": 0.03},
                "files": {},
            }
            # Direct _HOOK_RUNNER execution verifies stdout detachment regardless of sandbox availability
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _HOOK_RUNNER, str(noisy_print_hook)],
                input=json.dumps(payload),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(proc.stdout), ["clean warning from audit"])
            self.assertIn("TOP_LEVEL_STDOUT_NOISE", proc.stderr)
            self.assertIn("DEBUG_INSIDE_AUDIT", proc.stderr)

            if sandbox_available():
                rt = discover_runtime()
                warns, err = run_audit_hook(
                    noisy_print_hook,
                    rt,
                    summary=payload["summary"],
                    selection=payload["selection"],
                )
                self.assertIsNone(err)
                self.assertEqual(warns, ["clean warning from audit"])
                self.assertEqual(hook_problems(root, rt), [])

                # Bad arity hook reports exact 3-arg contract
                bad_arity_dir = root / "bad_arity"
                (bad_arity_dir / "hooks").mkdir(parents=True)
                (bad_arity_dir / "hooks" / "audit_submission.py").write_text(
                    "def audit(summary):\n    return []\n",
                    encoding="utf-8",
                )
                probs = hook_problems(bad_arity_dir, rt)
                self.assertTrue(
                    any("audit(summary, selection, files) -> list[str]" in p for p in probs),
                    probs,
                )

            # Missing audit symbol reports exact 3-arg contract even without sandbox
            missing_dir = root / "missing_audit"
            (missing_dir / "hooks").mkdir(parents=True)
            (missing_dir / "hooks" / "audit_submission.py").write_text("X = 1\n", encoding="utf-8")
            probs_miss = hook_problems(missing_dir, None)
            self.assertTrue(
                any("audit(summary, selection, files) -> list[str]" in p for p in probs_miss),
                probs_miss,
            )

    def test_flat_variant_skips_modules_in_scratch_term_and_hardcoding_checks(self) -> None:
        t_spec = synthetic_task(
            id="greenhouse.site2018.zone1.yield@1",
            targets=(
                Target(name="chamber_temp", weight=1.0),
                Target(name="vapor_deficit", weight=1.0),
                Target(name="canopy_humidity", weight=1.0),
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            vdir = Path(tmp) / "variants" / "v1"
            vdir.mkdir(parents=True)
            (vdir / "predictor.py").write_text(_make_predictor_src(import_mod="phys_closure"), encoding="utf-8")
            mod_dir = _write_real_module(vdir, "phys_closure", scope="predictor", extra_lines=5)
            # Put forbidden task term + target stems inside modules/phys_closure/contract_test.py
            (mod_dir / "contract_test.py").write_text(
                textwrap.dedent(
                    """\
                    from impl import run
                    # Synthetic fixture names inside contract_test.py
                    COLS = ["site2018", "chamber_temp", "vapor_deficit", "canopy_humidity"]
                    assert run(1.0) == 1.0
                    """
                ),
                encoding="utf-8",
            )
            # Also create a genuine stray scratch script at variant root
            stray = vdir / "_smoke.py"
            stray.write_text("print('stray')\n", encoding="utf-8")

            scratch = _unimported_template_scratch_files(vdir)
            self.assertEqual([p.name for p in scratch], ["_smoke.py"])
            stray.unlink()
            self.assertEqual(_unimported_template_scratch_files(vdir), [])

            # contract_test.py inside flat variant modules/ is skipped for term & target-stem checks
            self.assertEqual(template_term_problems(vdir, ["site2018"], rel_prefix="variants/v1"), [])
            self.assertEqual(
                _target_stem_hardcoding_problems_in_template(vdir, [t_spec], rel_prefix="variants/v1"),
                [],
            )

            # Genuine hardcoding inside predictor.py MUST still be caught!
            (vdir / "predictor.py").write_text(
                _make_predictor_src()
                + '\nBAD = ["site2018", "chamber_temp", "vapor_deficit", "canopy_humidity"]\n',
                encoding="utf-8",
            )
            self.assertTrue(template_term_problems(vdir, ["site2018"], rel_prefix="variants/v1"))
            self.assertTrue(_target_stem_hardcoding_problems_in_template(vdir, [t_spec], rel_prefix="variants/v1"))


class TestV44WSBPF23AndPF25ParetoModulesAliasAndExtremeClone(unittest.TestCase):
    """[P1 · PF2-3 & PF2-5] Unified pareto_modularize, scikit-learn alias, and extreme near-clone blocker."""

    def test_verified_pareto_modularize_unified_predicate_and_scaffold_tool_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = resolve("seed")

            def _make_pair(ref_extra: int, cand_extra: int, mod_extra: int) -> tuple[Path, Path]:
                tag = f"r{ref_extra}_c{cand_extra}_m{mod_extra}"
                ref_d = root / f"ref_{tag}"
                cand_d = root / f"cand_{tag}"
                shutil.copytree(seed.root, ref_d)
                shutil.copytree(seed.root, cand_d)
                (ref_d / "template" / "predictor.py").write_text(
                    _make_predictor_src(extra_lines=ref_extra), encoding="utf-8"
                )
                _write_real_module(cand_d, "extracted_mod", scope="predictor", extra_lines=mod_extra)
                (cand_d / "template" / "predictor.py").write_text(
                    _make_predictor_src(extra_lines=cand_extra, import_mod="extracted_mod"), encoding="utf-8"
                )
                return ref_d, cand_d

            # 1) v42_mc2_a G7a pattern: ~614L -> ~522L (-92L, 14.98% < 15%) with +258L new module -> QUALIFIES!
            ref1, cand1 = _make_pair(ref_extra=596, cand_extra=502, mod_extra=253)
            q1, rl1, cl1, red1, modl1, ids1 = _verified_pareto_modularize(cand1, ref1)
            self.assertGreaterEqual(rl1, 500)
            self.assertGreaterEqual(red1, 50)
            self.assertLess(red1, 100)
            self.assertGreaterEqual(modl1, 100)
            self.assertTrue(q1, (rl1, cl1, red1, modl1))
            self.assertEqual(ids1, ["extracted_mod"])

            # 2) new_module_lines >= 100 BUT lines_reduced < 50 -> DOES NOT QUALIFY!
            ref2, cand2 = _make_pair(ref_extra=580, cand_extra=545, mod_extra=150)
            q2, rl2, cl2, red2, modl2, _ = _verified_pareto_modularize(cand2, ref2)
            self.assertLess(red2, 50)
            self.assertGreaterEqual(modl2, 100)
            self.assertFalse(q2, (rl2, cl2, red2, modl2))

            # 3) Incumbent < 500 lines -> DOES NOT QUALIFY even with > 30% reduction (matches gates.py)!
            ref3, cand3 = _make_pair(ref_extra=420, cand_extra=250, mod_extra=150)
            q3, rl3, _, _, _, _ = _verified_pareto_modularize(cand3, ref3)
            self.assertLess(rl3, 500)
            self.assertFalse(q3)

            # 4) lines_reduced >= 100 with smaller module (< 100L) -> QUALIFIES!
            ref4, cand4 = _make_pair(ref_extra=680, cand_extra=570, mod_extra=40)
            q4, _rl4, _, red4, modl4, _ = _verified_pareto_modularize(cand4, ref4)
            self.assertGreaterEqual(red4, 100)
            self.assertLess(modl4, 100)
            self.assertTrue(q4)

            # Verify scaffold_module tool description updated from stale >= 30% to >= 15% / >= 100
            tools, _ = _build_tools(root)
            scaffold_tool = next(t for t in tools.catalog() if t.name == "scaffold_module")
            self.assertNotIn("30%", scaffold_tool.description)
            self.assertIn("15%", scaffold_tool.description)
            self.assertIn("100", scaffold_tool.description)

    def test_load_module_spec_normalizes_scikit_learn_alias_and_rejects_disallowed_packages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mod_dir = _write_real_module(root, "ridge_cal", scope="predictor", extra_lines=5)
            toml_p = mod_dir / "module.toml"
            raw = toml_p.read_text(encoding="utf-8")

            toml_p.write_text(
                raw.replace('requires = ["numpy"]', 'requires = ["scikit-learn", "numpy", "sklearn"]'),
                encoding="utf-8",
            )
            spec = load_module_spec(mod_dir)
            self.assertEqual(spec.requires, ("sklearn", "numpy"))

            # Disallowed package (e.g. torch) still raises ConfigError
            toml_p.write_text(raw.replace('requires = ["numpy"]', 'requires = ["torch"]'), encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_module_spec(mod_dir)

    def test_near_duplicate_sibling_blocks_extreme_clone_even_when_diff_fams_true(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, _ = _build_tools(root, names=("a", "b"))
            tools._incumbent_smoke = {"t1": _ok_report(0.25)}
            tools._checked_template_means = {"a": 0.3015, "b": 0.3022}  # |Δ| = 0.0007 < 0.005

            empty_edits = {"a": (set(), set()), "b": (set(), set())}
            # 1) Extreme clone (share=0.98 >= 0.95, corr=0.9928 >= 0.99, tiny gap) -> BLOCKED even with diff_fams=True!
            with (
                patch.object(tools, "_has_substantive_non_template_diff_between", return_value=False),
                patch.object(tools, "_overlap_score", return_value=(0.98, 0.98)),
                patch.object(tools, "_functional_orthogonality", return_value=(False, 0.9928, True)),
            ):
                msg_block = tools._near_duplicate_sibling_problem("b", ["a"], edits=empty_edits)
            self.assertIsNotNone(msg_block)
            self.assertIn("近似重复兄弟克隆硬拦截", str(msg_block))

            # 2) diff_fams=True with corr=0.97 < 0.99 -> ALLOWED (genuinely orthogonal ablation)
            with (
                patch.object(tools, "_has_substantive_non_template_diff_between", return_value=False),
                patch.object(tools, "_overlap_score", return_value=(0.98, 0.98)),
                patch.object(tools, "_functional_orthogonality", return_value=(True, 0.97, True)),
            ):
                self.assertIsNone(tools._near_duplicate_sibling_problem("b", ["a"], edits=empty_edits))

            # 3) diff_fams=True with share=0.92 < 0.95 -> ALLOWED
            with (
                patch.object(tools, "_has_substantive_non_template_diff_between", return_value=False),
                patch.object(tools, "_overlap_score", return_value=(0.92, 0.92)),
                patch.object(tools, "_functional_orthogonality", return_value=(False, 0.995, True)),
            ):
                self.assertIsNone(tools._near_duplicate_sibling_problem("b", ["a"], edits=empty_edits))

            # 4) Extreme overlap & corr BUT large score gap >= 0.005 -> ALLOWED
            tools._checked_template_means = {"a": 0.3015, "b": 0.3120}
            with (
                patch.object(tools, "_has_substantive_non_template_diff_between", return_value=False),
                patch.object(tools, "_overlap_score", return_value=(0.98, 0.98)),
                patch.object(tools, "_functional_orthogonality", return_value=(False, 0.995, True)),
            ):
                self.assertIsNone(tools._near_duplicate_sibling_problem("b", ["a"], edits=empty_edits))

            # 5) Same-family (diff_fams=False) with share=0.91, corr=0.96, tiny gap -> STILL BLOCKED!
            tools._checked_template_means = {"a": 0.3015, "b": 0.3020}
            with (
                patch.object(tools, "_has_substantive_non_template_diff_between", return_value=False),
                patch.object(tools, "_overlap_score", return_value=(0.91, 0.91)),
                patch.object(tools, "_functional_orthogonality", return_value=(False, 0.96, False)),
            ):
                msg_same = tools._near_duplicate_sibling_problem("b", ["a"], edits=empty_edits)
            self.assertIsNotNone(msg_same)


if __name__ == "__main__":
    unittest.main()
