"""Dual-mode Model-as-Tool tests for evolution loop, evolver, fold, verify, pareto, experience, and evidence."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from ecogym.episodes.judge import (
    JUDGE_PROTOCOL,
    JUDGE_PROTOCOL_MODELS,
    Limits,
    judge_protocol_for,
)
from ecogym.episodes.models import (
    ArtifactStore,
    ModelBroker,
    ModelCache,
    ModelToolsConfig,
    ModelToolsContext,
    canonical_model_tools_conditions,
)
from ecogym.episodes.sandbox import discover_runtime
from ecogym.evolution import evolver, loop, verify
from ecogym.evolution.evidence import related_runs, write_evidence
from ecogym.evolution.evolver import (
    EvolverTools,
    brief,
    smoke_cache_key,
)
from ecogym.evolution.experience import (
    build_experience_artifacts,
    extract_change_profile,
)
from ecogym.evolution.fold import EVENT_KINDS, fold
from ecogym.evolution.loop import Evolution, EvolveConfig, latest_version
from ecogym.evolution.pareto import extract_model_families
from ecogym.harness import Harness, fork, normalize, resolve, store
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench


def _fake_suite(train_id: str, holdout_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        id="test.suite",
        title="Test Suite",
        train=(train_id,),
        holdout=(holdout_id,),
        gates=SuiteGates(),
        digest="suit1234567890abcdef",
        tasks=lambda side="train": [SimpleNamespace(id=train_id if side == "train" else holdout_id)],
    )


def _make_harness(root: Path, *, name: str = "h0", predictor_code: str | None = None,
                  model_tools: dict | None = None) -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "test harness {name}"\n'
        '[agent]\nmodel = "deepseek-v4-flash"\nreasoning_effort = "low"\nweb_search = false\n'
        'subagent_depth = 0\nparallel_tool_calls = 4\n',
        encoding="utf-8",
    )
    (root / "instructions.md").write_text("# Instructions\nSolve the task cleanly.\n", encoding="utf-8")
    tpl = root / "template"
    tpl.mkdir(parents=True, exist_ok=True)
    code = predictor_code or (
        "import numpy as np\n"
        "class Predictor:\n"
        "    def __init__(self, spec):\n"
        "        self.spec = spec\n"
        "    def fit(self, history):\n"
        "        return None\n"
        "    def forecast(self, history):\n"
        "        out = {}\n"
        "        for t in self.spec['targets']:\n"
        "            s = history[t].to_numpy(dtype=float)\n"
        "            v = float(s[-1]) if s.size and np.isfinite(s[-1]) else 0.0\n"
        "            out[t] = [v for _ in self.spec['horizons']]\n"
        "        return out\n"
    )
    (tpl / "predictor.py").write_text(code, encoding="utf-8")
    if model_tools is not None:
        (tpl / "model_tools.json").write_text(json.dumps(model_tools, indent=2) + "\n", encoding="utf-8")
    return normalize(root, name=name, parent="", author="test")


class ConfigAndPreflightTests(unittest.TestCase):
    def test_evolve_config_model_tools_defaults_and_parsing(self) -> None:
        cfg = EvolveConfig(suite="demo")
        self.assertFalse(cfg.model_tools_enabled)
        self.assertEqual(cfg.model_pretrained_enabled, ModelToolsConfig().model_pretrained_enabled)
        self.assertTrue(cfg.model_training_enabled)
        self.assertEqual(cfg.enabled_models, ())
        self.assertEqual(cfg.model_device, "auto")
        self.assertEqual(cfg.model_train_seconds, 300.0)
        self.assertEqual(cfg.model_max_trains_per_gen, 3)

        cfg_b = EvolveConfig(
            suite="demo",
            model_tools_enabled=True,
            model_pretrained_enabled=True,
            enabled_models="chronos3_cov, tabicl_v2; chronos3_cov",  # type: ignore[arg-type]
            model_device="CPU",
            model_train_seconds=120.0,
            model_max_trains_per_gen=2,
        )
        self.assertEqual(cfg_b.enabled_models, ("chronos3_cov", "tabicl_v2"))
        self.assertEqual(cfg_b.model_device, "cpu")
        roundtrip = EvolveConfig.from_dict(cfg_b.to_dict())
        self.assertEqual(roundtrip, cfg_b)

        # Legacy Mode A dict missing the 7 fields deserializes cleanly into Mode A defaults
        legacy = EvolveConfig.from_dict({"suite": "demo", "generations": 2})
        self.assertFalse(legacy.model_tools_enabled)
        self.assertEqual(legacy.enabled_models, ())

    def test_evolve_config_validation_rejects_invalid_model_tools(self) -> None:
        with self.assertRaises(ValueError):
            EvolveConfig(suite="demo", model_tools_enabled=True, model_pretrained_enabled=False,
                         model_training_enabled=False)
        with self.assertRaises(ValueError):
            EvolveConfig(suite="demo", model_device="tpu")
        with self.assertRaises(ValueError):
            EvolveConfig(suite="demo", model_train_seconds=0.0)
        with self.assertRaises(ValueError):
            EvolveConfig(suite="demo", model_max_trains_per_gen=-1)

    def test_preflight_requires_model_python_unless_builtin_only(self) -> None:
        cfg_default_b = EvolveConfig(suite="demo", model_tools_enabled=True)
        with (
            patch.object(loop, "resolve_model_python", return_value=None),
            self.assertRaisesRegex(ValueError, "ecogym setup --with-models"),
        ):
            loop._preflight_model_tools(cfg_default_b)

        cfg_builtin_only = EvolveConfig(
            suite="demo",
            model_tools_enabled=True,
            model_pretrained_enabled=False,
            model_training_enabled=True,
            enabled_models=("builtin_ridge_mlp",),
        )
        with patch.object(loop, "resolve_model_python", return_value=None):
            loop._preflight_model_tools(cfg_builtin_only)

        # Inactive pretrained entry + active builtin entry resolves to builtin-only and passes preflight
        cfg_mixed_inactive = EvolveConfig(
            suite="demo",
            model_tools_enabled=True,
            model_pretrained_enabled=False,
            model_training_enabled=True,
            enabled_models=("chronos3_cov", "builtin_ridge_mlp"),
        )
        with patch.object(loop, "resolve_model_python", return_value=None):
            loop._preflight_model_tools(cfg_mixed_inactive)

        # Error message points to both setup and builtin_ridge_mlp fallback
        with (
            patch.object(loop, "resolve_model_python", return_value=None),
            self.assertRaisesRegex(ValueError, "builtin_ridge_mlp"),
        ):
            loop._preflight_model_tools(cfg_default_b)

        # Unsupported chronos_lora is rejected at config construction / validation
        with self.assertRaisesRegex(ValueError, "unsupported"):
            EvolveConfig(
                suite="demo",
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                enabled_models=("chronos_lora",),
            )

    def test_measurement_mode_a_vs_mode_b(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_py = root / "py"
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_mpy = root / "mpy"
            fake_mpy.write_text("#!/bin/sh\n", encoding="utf-8")
            m_root = root / "mvenv"
            dist = m_root / "lib" / "python3.12" / "site-packages" / "demo_pkg-1.0.dist-info"
            dist.mkdir(parents=True)

            runtime = SimpleNamespace(
                python=fake_py,
                dsh=None,
                python_roots=(),
                model_python=fake_mpy,
                model_python_roots=(m_root,),
            )
            suite = SimpleNamespace(
                id="demo", title="Demo", digest="sd", train=("t1",), holdout=(),
                gates=SuiteGates(), tasks=lambda _: [SimpleNamespace(id="t1")],
            )
            with patch.object(loop, "suite_spec", return_value=suite), \
                 patch.object(loop, "discover_runtime", return_value=runtime), \
                 patch.object(loop, "measured_sources", return_value=[]):
                evo_a = Evolution(EvolveConfig(suite="demo"), root / "l.sqlite3")
                evo_a.benches = {"t1": SimpleNamespace(identity="b1")}
                m_a1 = evo_a._measurement()

                evo_b = Evolution(EvolveConfig(suite="demo", model_tools_enabled=True), root / "l.sqlite3")
                evo_b.benches = {"t1": SimpleNamespace(identity="b1")}
                m_b1 = evo_b._measurement()

                # Adding a package in model_python_roots changes Mode B measurement but NOT Mode A
                (m_root / "lib" / "python3.12" / "site-packages" / "extra_pkg-2.0.dist-info").mkdir()
                m_a2 = evo_a._measurement()
                m_b2 = evo_b._measurement()

            self.assertEqual(m_a1, m_a2)
            self.assertNotEqual(m_b1, m_b2)
            self.assertNotEqual(m_a1, m_b1)


class FoldEvidenceExperienceParetoTests(unittest.TestCase):
    def test_fold_records_evolver_model_trained(self) -> None:
        self.assertIn("evolver_model_trained", EVENT_KINDS)
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            with Ledger(ledger_path) as db:
                db.append("evo:m1", "evolve_started", {
                    "seed": {"digest": "seed0", "name": "seed"},
                    "suite": {"id": "demo", "train": ["t1"]},
                    "config": EvolveConfig(suite="demo", model_tools_enabled=True).to_dict(),
                })
                db.append("evo:m1", "round_started", {"generation": 1, "incumbent": "seed0"})
                db.append("evo:m1", "evolver_model_trained", {
                    "generation": 1,
                    "name": "ridge_v1",
                    "kind": "tabular_regressor",
                    "trainer": "builtin_ridge_mlp",
                    "artifact_digest": "a" * 64,
                    "max_stage": "calibration_fit_prefix",
                    "train_tasks": ["t1"],
                    "metrics": {"calibration_pre_mean": 0.11, "calibration_uq_mean": 0.14},
                    "seconds": 2.5,
                })
                view = fold(db.events("evo:m1"))

            self.assertEqual(len(view["model_artifacts"]), 1)
            self.assertEqual(view["model_artifacts"][0]["artifact_digest"], "a" * 64)
            self.assertEqual(len(view["rounds"][0]["model_artifacts"]), 1)
            self.assertEqual(view["rounds"][0]["model_artifacts"][0]["name"], "ridge_v1")

    def test_one_way_cross_mode_isolation_related_runs_and_latest_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            h_a = _make_harness(root / "ha", name="ha")
            h_b = _make_harness(
                root / "hb",
                name="hb",
                predictor_code="import ecogym_models\nclass Predictor:\n    pass\n",
                model_tools={
                    "schema": "ecogym.model-tools/1",
                    "pretrained": [{"alias": "tsfm_main", "model_id": "chronos3_cov"}],
                },
            )
            with patch.dict("os.environ", {"ECOGYM_HOME": str(root)}):
                stored_a = store(h_a)
                stored_b = store(h_b)
                with Ledger(ledger_path) as db:
                    # Earlier Mode A run adopted h_a
                    cfg_a = EvolveConfig(suite="demo", model_tools_enabled=False, method_research="internal")
                    db.append("evo:mode_a", "evolve_started", {
                        "seed": {"digest": "seed0", "name": "seed"},
                        "suite": {"id": "demo", "train": ["t1"]},
                        "config": cfg_a.to_dict(),
                    })
                    db.append("evo:mode_a", "round_started", {"generation": 1, "incumbent": "seed0"})
                    db.append("evo:mode_a", "candidate_proposed", {
                        "generation": 1, "name": "a", "digest": stored_a.digest,
                    })
                    db.append("evo:mode_a", "harness_adopted", {
                        "generation": 1, "name": "a", "digest": stored_a.digest, "delta": 0.02,
                    })
                    db.append("evo:mode_a", "round_finished", {
                        "generation": 1, "incumbent": stored_a.digest, "adopted": "a",
                    })

                    # Newer Mode B run adopted h_b
                    cfg_b = EvolveConfig(suite="demo", model_tools_enabled=True, method_research="internal")
                    db.append("evo:mode_b", "evolve_started", {
                        "seed": {"digest": "seed0", "name": "seed"},
                        "suite": {"id": "demo", "train": ["t1"]},
                        "config": cfg_b.to_dict(),
                    })
                    db.append("evo:mode_b", "round_started", {"generation": 1, "incumbent": "seed0"})
                    db.append("evo:mode_b", "candidate_proposed", {
                        "generation": 1, "name": "a", "digest": stored_b.digest,
                    })
                    db.append("evo:mode_b", "harness_adopted", {
                        "generation": 1, "name": "a", "digest": stored_b.digest, "delta": 0.05,
                    })
                    db.append("evo:mode_b", "round_finished", {
                        "generation": 1, "incumbent": stored_b.digest, "adopted": "a",
                    })

                    view_a = {"run_id": "evo:new_a", "suite": {"train": ["t1"]},
                              "config": {"method_research": "internal", "model_tools_enabled": False}}
                    view_b = {"run_id": "evo:new_b", "suite": {"train": ["t1"]},
                              "config": {"method_research": "internal", "model_tools_enabled": True}}

                    rel_a = {r["run_id"] for r in related_runs(db, view_a)}
                    rel_b = {r["run_id"] for r in related_runs(db, view_b)}
                    self.assertEqual(rel_a, {"evo:mode_a"})
                    self.assertEqual(rel_b, {"evo:mode_a", "evo:mode_b"})

                    # Mode A latest_version skips Mode B run and inherits Mode A harness
                    lat_a = latest_version(db, ["t1"], method_research="internal", model_tools_enabled=False)
                    self.assertIsNotNone(lat_a)
                    assert lat_a is not None
                    self.assertEqual(lat_a[1], "evo:mode_a")
                    self.assertEqual(lat_a[0].digest, stored_a.digest)

                    # Mode B latest_version can inherit newest Mode B run
                    lat_b = latest_version(db, ["t1"], method_research="internal", model_tools_enabled=True)
                    self.assertIsNotNone(lat_b)
                    assert lat_b is not None
                    self.assertEqual(lat_b[1], "evo:mode_b")
                    self.assertEqual(lat_b[0].digest, stored_b.digest)

    def test_evidence_writes_model_artifacts_md_only_in_mode_b(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            with Ledger(ledger_path) as db:
                view_a = {
                    "run_id": "evo:a", "incumbent": "h0", "seed": {"digest": "h0", "name": "seed"},
                    "suite": {"id": "s", "train": ["t1"]}, "config": {"model_tools_enabled": False},
                    "rounds": [], "adoptions": [], "notes": [], "screens": [], "model_artifacts": [],
                }
                meta_a = write_evidence(root / "ev_a", ledger=db, view=view_a, tasks=["t1"], names={"h0": "seed"})
                self.assertNotIn("model_artifacts", meta_a)
                self.assertFalse((root / "ev_a" / "model_artifacts.md").exists())

                view_b = {
                    **view_a,
                    "run_id": "evo:b",
                    "config": {"model_tools_enabled": True},
                    "model_artifacts": [{
                        "generation": 1, "name": "seq_art_v1", "kind": "sequence_forecaster",
                        "trainer": "patchtst_revin", "artifact_digest": "b" * 64,
                        "max_stage": "calibration_fit_prefix", "train_tasks": ["t1"],
                        "metrics": {"calibration_pre_mean": 0.12, "calibration_uq_mean": 0.15},
                        "seconds": 12.3,
                    }],
                }
                meta_b = write_evidence(root / "ev_b", ledger=db, view=view_b, tasks=["t1"], names={"h0": "seed"})
                self.assertTrue(meta_b.get("model_artifacts"))
                art_md = (root / "ev_b" / "model_artifacts.md").read_text(encoding="utf-8")
                self.assertIn("seq_art_v1", art_md)
                self.assertIn("patchtst_revin", art_md)
                self.assertIn("b" * 16, art_md)

    def test_pareto_extract_model_families_json_and_ast_constants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h_root = Path(tmp) / "h"
            tpl = h_root / "template"
            tpl.mkdir(parents=True)
            (tpl / "model_tools.json").write_text(json.dumps({
                "schema": "ecogym.model-tools/1",
                "pretrained": [
                    {"alias": "tsfm_a", "model_id": "chronos3_cov"},
                    {"alias": "tabfm_a", "model_id": "tabicl_v2"},
                ],
                "trainers": [
                    {"alias": "deep_tab", "model_id": "tabm"},
                ],
                "artifacts": [
                    {"alias": "art_a", "digest": "c" * 64, "kind": "sequence_forecaster"},
                ],
            }), encoding="utf-8")
            (tpl / "predictor.py").write_text(
                "import ecogym_models as em\n"
                "from ecogym_models import fit_sequence\n"
                "def run(h, s):\n"
                "    em.forecast_tsfm('timesfm25', h, s)\n"
                "    fit_sequence('patchtst_revin', h, s)\n"
                "    fit_sequence(trainer_id='nsm_ude_pulse', history=h, spec=s)\n"
                "    em.predict_artifact('deadbeef1234', h)\n",
                encoding="utf-8",
            )
            fams_from_root = extract_model_families(h_root)
            fams_from_tpl = extract_model_families(tpl)
            expected = {
                "tsfm_foundation", "tabfm_foundation", "deep_ts",
                "deep_tabular", "sciml_neural", "standalone_artifact",
            }
            self.assertEqual(fams_from_root, fams_from_tpl)
            self.assertTrue(expected.issubset(fams_from_root))

    def test_experience_tags_model_tools_and_keeps_prose_isolation(self) -> None:
        mt_patch = (
            "+++ b/template/model_tools.json\n"
            '+  "pretrained": [{"alias": "ts_01", "model_id": "chronos3_cov"}],\n'
            '+  "trainers": [{"alias": "tr_01", "model_id": "patchtst_revin"}],\n'
            '+  "artifacts": [{"alias": "art_01", "digest": "' + "f" * 64 + '"}]\n'
        )
        prof = extract_change_profile(
            [{"path": "template/model_tools.json", "patch": mt_patch}],
            summary="Integrate foundation model tool and standalone artifact",
        )
        self.assertIn("pretrained_model_tool", prof["mechanism_tags"])
        self.assertIn("causal_model_training", prof["mechanism_tags"])
        self.assertIn("standalone_model_artifact", prof["mechanism_tags"])
        self.assertIn("nonlinear_model", prof["dimensions"])
        self.assertFalse(prof["is_prose_only"])

        # Artifact digest matching from evolver_model_trained events
        prof_art = extract_change_profile(
            [{"path": "template/predictor.py", "patch": "+DIG = '1234567890abcdef'\n"}],
            model_artifacts=[{"artifact_digest": "1234567890abcdef" + "0" * 48}],
        )
        self.assertIn("standalone_model_artifact", prof_art["mechanism_tags"])

        # Prose-only candidate discussing chronos3_cov must remain harness_workflow_prose
        prof_prose = extract_change_profile(
            [{"path": "instructions.md", "patch": "+Mention chronos3_cov in guidance.\n"}],
            summary="Update instructions about chronos3_cov",
        )
        self.assertTrue(prof_prose["is_prose_only"])
        self.assertEqual(prof_prose["mechanism_tags"], ["harness_workflow_prose"])

        # Trial journal renders trained artifacts section when present
        art_view = {
            "seed": {"digest": "s0", "name": "seed"},
            "incumbent": "s0",
            "rounds": [],
            "screens": [],
            "model_artifacts": [{
                "generation": 1, "name": "art_01", "kind": "tabular_regressor",
                "trainer": "builtin_ridge_mlp", "artifact_digest": "e" * 64,
                "metrics": {"calibration_pre_mean": 0.1, "calibration_uq_mean": 0.12},
                "seconds": 1.2,
            }],
        }
        exp = build_experience_artifacts(art_view)
        self.assertIn("art_01", exp["trial_journal_md"])


class VerifyModeBIsolationAndLeakageTests(unittest.TestCase):
    def test_conditions_and_ran_under_mode_a_vs_mode_b(self) -> None:
        cfg_a = EvolveConfig(suite="demo", model="deepseek-v4-flash", minutes=8, tokens=3000)
        cfg_b = EvolveConfig(
            suite="demo", model="deepseek-v4-flash", minutes=8, tokens=3000,
            model_tools_enabled=True, model_pretrained_enabled=True, enabled_models=("chronos3_cov",),
        )
        cond_a = verify.holdout_conditions(cfg_a)
        cond_b = verify.holdout_conditions(cfg_b)

        # Mode A omits "model_tools" completely (100% byte compatibility)
        self.assertNotIn("model_tools", cond_a)
        self.assertIn("model_tools", cond_b)
        self.assertEqual(cond_b["model_tools"], canonical_model_tools_conditions(cfg_b))

        # conditions_of mirrors record["model_tools"] only when enabled
        rec_a = {"model": "deepseek-v4-flash", "minutes": 8, "tokens": 3000, "local_selection": cfg_a.local_selection}
        rec_b = {**rec_a, "model_tools": cond_b["model_tools"]}
        self.assertNotIn("model_tools", verify.conditions_of(rec_a))
        self.assertEqual(verify.conditions_of(rec_b)["model_tools"], cond_b["model_tools"])

        self.assertTrue(verify._ran_under(verify.conditions_of(rec_a), cond_a))
        self.assertTrue(verify._ran_under(verify.conditions_of(rec_b), cond_b))
        self.assertFalse(verify._ran_under(verify.conditions_of(rec_a), cond_b))
        self.assertFalse(verify._ran_under(verify.conditions_of(rec_b), cond_a))

    def test_template_direct_look_and_protocol_dynamic(self) -> None:
        self.assertEqual(judge_protocol_for(False), JUDGE_PROTOCOL)
        self.assertEqual(judge_protocol_for(True), JUDGE_PROTOCOL_MODELS)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h = _make_harness(root / "h")
            with patch.object(verify, "resolve_harness", return_value=h):
                look_a = verify._template_direct_look("final", h.digest, "t1")
                self.assertIsNotNone(look_a)
                assert look_a is not None
                self.assertEqual(look_a.conditions, {"mode": verify.TEMPLATE_DIRECT})
                self.assertEqual(verify._look_protocol(look_a), JUDGE_PROTOCOL)

                mt = canonical_model_tools_conditions(ModelToolsConfig(model_tools_enabled=True))
                look_b = verify._template_direct_look("final", h.digest, "t1", model_tools=mt)
                self.assertIsNotNone(look_b)
                assert look_b is not None
                self.assertEqual(look_b.conditions, {"mode": verify.TEMPLATE_DIRECT, "model_tools": mt})
                self.assertEqual(verify._look_protocol(look_b), JUDGE_PROTOCOL_MODELS)

    def test_holdout_leakage_audits_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            art_root = root / "model_artifacts"
            art_store = ArtifactStore(art_root)

            clean_manifest = art_store.save(
                name="clean_art", kind="tabular_regressor", trainer="builtin_ridge_mlp",
                weights={"w": np.array([1.0, 2.0])}, train_tasks=["train_t1"],
                max_stage="calibration_fit_prefix",
            )
            leak_manifest = art_store.save(
                name="leak_art", kind="tabular_regressor", trainer="builtin_ridge_mlp",
                weights={"w": np.array([3.0, 4.0])}, train_tasks=["train_t1", "holdout_t1"],
                max_stage="calibration_fit_prefix",
            )
            bad_stage_manifest = art_store.save(
                name="bad_stage", kind="tabular_regressor", trainer="builtin_ridge_mlp",
                weights={"w": np.array([5.0, 6.0])}, train_tasks=["train_t1"],
                max_stage="calibration_uq",
            )
            tamper_manifest = art_store.save(
                name="tamper_art", kind="tabular_regressor", trainer="builtin_ridge_mlp",
                weights={"w": np.array([7.0, 8.0])}, train_tasks=["train_t1"],
                max_stage="calibration_fit_prefix",
            )
            # Tamper weights bytes after saving
            art_store.weights_path(tamper_manifest["digest"]).write_bytes(b"corrupted-bytes")

            def _check_digest(art_dig: str) -> list[dict]:
                h_dir = root / f"h_{art_dig[:8]}"
                h = _make_harness(h_dir, name=f"h_{art_dig[:8]}", model_tools={
                    "schema": "ecogym.model-tools/1",
                    "artifacts": [{"alias": "art_ref", "digest": art_dig, "kind": "tabular_regressor"}],
                })
                view = {
                    "run_id": "evo:test",
                    "seed": {"digest": h.digest},
                    "incumbent": h.digest,
                    "result": {"final": h.digest},
                }
                with patch.dict("os.environ", {"ECOGYM_MODEL_ARTIFACT_DIR": str(art_root)}), \
                     patch.object(verify, "resolve_harness", return_value=h), \
                     Ledger(ledger_path) as db:
                    return verify.holdout_leakage(db, view, ["holdout_t1"])

            self.assertEqual(_check_digest(clean_manifest["digest"]), [])
            leaks_overlap = _check_digest(leak_manifest["digest"])
            self.assertEqual(len(leaks_overlap), 1)
            self.assertEqual(leaks_overlap[0]["tasks"], ["holdout_t1"])
            self.assertEqual(len(_check_digest(bad_stage_manifest["digest"])), 1)
            self.assertEqual(len(_check_digest(tamper_manifest["digest"])), 1)

    def test_verify_sealed_mode_b_uses_causal_stream_3_and_model_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            cfg_b = EvolveConfig(
                suite="demo", model="deepseek-v4-flash", minutes=8, tokens=3000,
                model_tools_enabled=True, enabled_models=("builtin_ridge_mlp",),
            )
            mt_cond = canonical_model_tools_conditions(cfg_b)
            suite = SimpleNamespace(
                id="demo", digest="suite", gates=SuiteGates(),
                tasks=lambda side: [SimpleNamespace(id="train")] if side == "train" else [],
            )
            (root / "ep.npz").write_text("pred", encoding="utf-8")
            with Ledger(ledger_path) as db:
                db.append("evo:b", "evolve_started", {
                    "seed": {"digest": "seed"}, "suite": {"digest": "suite"},
                    "config": cfg_b.to_dict(),
                })
                db.append("evo:b", "round_started", {"generation": 0, "incumbent": "seed"})
                db.append("evo:b", "episodes_finished", {"episodes": [
                    {"episode": "ep:1", "task": "train", "harness": "seed", "status": "finished",
                     "predictions": str(root / "ep.npz")},
                    {"episode": "ep:2", "task": "train", "harness": "seed", "status": "finished",
                     "predictions": str(root / "ep.npz")},
                ]})
                db.append("evo:b", "round_finished", {"incumbent": "seed"})
                db.append("evo:b", "evolve_finished", {"final": "seed"})
                for ep in ("ep:1", "ep:2"):
                    db.append(ep, "episode_started", {
                        "task_id": "train", "harness": {"digest": "seed"},
                        "model": "deepseek-v4-flash", "minutes": 8, "tokens": 3000,
                        "local_selection": cfg_b.local_selection,
                        "model_tools": mt_cond,
                        "context": {"role": "incumbent"},
                    })
                    db.append(ep, "episode_scored", {
                        "digest": ep + "-prog", "score": 0.2, "interval": None,
                        "predictions": "ep.npz", "judge_protocol": JUDGE_PROTOCOL_MODELS,
                    })
                    db.append(ep, "episode_finished", {"status": "finished", "trajectory": {"dir": str(root)}})

            seen_kwargs: dict = {}

            def fake_seal(_path, _run, stage, looks, **kwargs):
                seen_kwargs.update(kwargs)
                look, = looks
                art = root / f"{stage}.npz"
                art.write_text("syn", encoding="utf-8")
                res = {
                    "plan": look.plan(),
                    "conditions": look.conditions,
                    "judge_protocol": JUDGE_PROTOCOL_MODELS,
                    "programs": [
                        {"episode": ep, "predictions": str(art), "predictions_digest": verify.file_digest(art)}
                        for ep in look.episodes
                    ],
                }
                return {"seed": {"train": res}}, {}, []

            with patch.object(verify, "ecogym_home", return_value=root), \
                 patch.object(verify, "scratch_root", return_value=root), \
                 patch.object(verify, "suite_spec", return_value=suite), \
                 patch.object(verify, "_key_bench"), \
                 patch.object(verify, "exposure_key", return_value="exp-b"), \
                 patch.object(verify, "_seal_locked", side_effect=fake_seal):
                body = verify.verify_sealed(ledger_path, "evo:b", "validation")

            self.assertTrue(body["complete"])
            self.assertEqual(body["judge_protocol"], JUDGE_PROTOCOL_MODELS)
            self.assertEqual(seen_kwargs.get("protocol"), JUDGE_PROTOCOL_MODELS)
            self.assertIsNotNone(seen_kwargs.get("model_context"))
            self.assertTrue(seen_kwargs["model_context"].enabled)


class EvolverModeBTests(unittest.TestCase):
    def _make_tools(self, root: Path, *, bench, model_context=None, events_log=None) -> EvolverTools:
        inc = _make_harness(root / "incumbent", name="inc")
        work = root / "work"
        (work / "candidates" / "a").mkdir(parents=True, exist_ok=True)
        (work / "proposals").mkdir(parents=True, exist_ok=True)
        (work / "variants").mkdir(parents=True, exist_ok=True)
        _make_harness(work / "candidates" / "a", name="inc")
        (work / "proposals" / "a.md").write_text("# 候选 a\n\n" + "测试提案内容。" * 20 + "\n", encoding="utf-8")
        logged = events_log if events_log is not None else []
        return EvolverTools(
            root=root,
            incumbent=inc,
            names=("a",),
            tag="demo",
            smoke=bench,
            runtime=SimpleNamespace(python=Path("/usr/bin/python3"), python_roots=(), node_root=None, dsh=None),
            limits=Limits(fit_seconds=90.0, forecast_seconds=30.0, total_seconds=300.0),
            forbidden=("forbidden_domain_term",),
            deadline=clock.now() + 1200.0,
            usage=lambda: {"tokens": 0},
            event=lambda kind, body: logged.append((kind, body)),
            generation=1,
            model_context=model_context,
        )

    def test_smoke_cache_key_mode_a_vs_mode_b(self) -> None:
        lim = Limits()
        k_a = smoke_cache_key("calibration_uq", "tpl1", ("b1",), lim)
        k_a_empty = smoke_cache_key("calibration_uq", "tpl1", ("b1",), lim, model_tools_digest="")
        k_b = smoke_cache_key("calibration_uq", "tpl1", ("b1",), lim, model_tools_digest="abc123")
        self.assertEqual(k_a, k_a_empty)
        self.assertEqual(len(k_a), 4)
        self.assertEqual(len(k_b), 5)
        self.assertNotEqual(k_a, k_b)

    def test_mcp_catalog_registers_model_tools_only_in_mode_b(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            tools_a = self._make_tools(root / "a", bench=bench, model_context=None)
            names_a = {t.name for t in tools_a.catalog()}
            self.assertNotIn("list_model_tools", names_a)
            self.assertNotIn("probe_pretrained_model", names_a)
            self.assertNotIn("train_standalone_model", names_a)

            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    enabled_models=("chronos3_cov", "builtin_ridge_mlp"),
                ),
                run_id="evo:b",
                generation=1,
                artifacts=ArtifactStore(root / "arts"),
            )
            tools_b = self._make_tools(root / "b", bench=bench, model_context=ctx)
            names_b = {t.name for t in tools_b.catalog()}
            self.assertIn("list_model_tools", names_b)
            self.assertIn("probe_pretrained_model", names_b)
            self.assertIn("train_standalone_model", names_b)

            listed = tools_b.list_model_tools()
            self.assertEqual([m["id"] for m in listed["pretrained_models"]], ["chronos3_cov"])
            self.assertEqual([m["id"] for m in listed["trainers"]], ["builtin_ridge_mlp"])
            self.assertEqual(listed["train_budget_remaining"], 3)

    def test_check_candidate_mode_a_rejects_model_tools_and_mode_b_validates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            tools_a = self._make_tools(root / "a", bench=bench, model_context=None)
            mt_payload = {
                "schema": "ecogym.model-tools/1",
                "pretrained": [{"alias": "ts1", "model_id": "chronos3_cov"}],
            }
            (root / "a" / "work" / "candidates" / "a" / "template" / "model_tools.json").write_text(
                json.dumps(mt_payload),
                encoding="utf-8",
            )
            fake_rep = {
                "status": "ok", "score": 0.2, "coverage": 1.0, "fit_seconds": 0.5, "seconds": 1.0,
                "errors": [], "stderr": "", "cells": [{"cell": "y@1", "skill": 0.2}],
                "forecast_digest": "fd-cand",
            }
            inc_rep = {**fake_rep, "score": 0.1, "forecast_digest": "fd-inc"}
            with patch.object(tools_a, "_judge_template", return_value={bench.task.id: fake_rep}), \
                 patch.object(tools_a, "incumbent_smoke", return_value={bench.task.id: inc_rep}):
                res_a = tools_a.check_candidate("a")
            self.assertFalse(res_a["ok"])
            self.assertTrue(any("Mode A" in p for p in res_a["problems"]))

            # Mode B: test python_seconds cap vs model_tool_seconds AND column-specific warning
            art_store = ArtifactStore(root / "arts")
            art_manifest = art_store.save(
                name="col_spec_art", kind="tabular_regressor", trainer="builtin_ridge_mlp",
                weights={"w": np.array([1.0])}, train_tasks=[bench.task.id],
                max_stage="calibration_fit_prefix",
                feature_schema={"columns": ["x1", "x2"]},
            )
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    enabled_models=("chronos3_cov", "builtin_ridge_mlp"),
                ),
                run_id="evo:b", generation=1, artifacts=art_store,
            )
            tools_b = self._make_tools(root / "b", bench=bench, model_context=ctx)
            (root / "b" / "work" / "candidates" / "a" / "template" / "model_tools.json").write_text(
                json.dumps({
                    "schema": "ecogym.model-tools/1",
                    "pretrained": [{"alias": "ts_tool", "model_id": "chronos3_cov"}],
                    "artifacts": [{"alias": "art_tool", "digest": art_manifest["digest"], "kind": "tabular_regressor"}],
                }),
                encoding="utf-8",
            )
            # Slow GPU warmup (model_tool_seconds=95s) but fast Python (python_seconds=15s < 90s) -> ALLOWED
            rep_gpu_ok = {
                **fake_rep,
                "seconds": 110.0,
                "model_tool_seconds": 95.0,
                "python_seconds": 15.0,
            }
            with patch.object(tools_b, "_judge_template", return_value={bench.task.id: rep_gpu_ok}), \
                 patch.object(tools_b, "incumbent_smoke", return_value={bench.task.id: inc_rep}):
                res_b_ok = tools_b.check_candidate("a")
            self.assertTrue(res_b_ok["ok"], res_b_ok.get("problems"))
            self.assertTrue(any("跨任务泛化提醒" in w for w in res_b_ok["warnings"]))

            # Slow Python code (python_seconds=95s >= 90s) -> REJECTED even in Mode B
            rep_py_slow = {
                **fake_rep,
                "seconds": 100.0,
                "model_tool_seconds": 5.0,
                "python_seconds": 95.0,
            }
            with patch.object(tools_b, "_judge_template", return_value={bench.task.id: rep_py_slow}), \
                 patch.object(tools_b, "incumbent_smoke", return_value={bench.task.id: inc_rep}):
                res_b_slow = tools_b.check_candidate("a")
            self.assertFalse(res_b_slow["ok"])
            self.assertTrue(any("纯 Python 耗时" in p for p in res_b_slow["problems"]))

    def test_train_standalone_model_firewall_budget_and_event(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            art_store = ArtifactStore(root / "arts")
            captured_train_data: list[dict] = []

            class _FakeBroker:
                def train_standalone(self, **kwargs):
                    captured_train_data.append(dict(kwargs["train_data"]))
                    manifest = art_store.save(
                        name=kwargs["name"],
                        kind=kwargs["kind"],
                        trainer=kwargs["trainer"],
                        weights={"coef": np.array([0.5, 0.5])},
                        train_tasks=kwargs["train_tasks"],
                        max_stage=kwargs["max_stage"],
                        feature_schema=kwargs["feature_schema"],
                        created_by_run=kwargs["created_by_run"],
                        created_by_gen=kwargs["created_by_gen"],
                    )
                    return manifest

            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_training_enabled=True,
                    enabled_models=("builtin_ridge_mlp",),
                    model_max_trains_per_gen=1,
                ),
                run_id="evo:train",
                generation=1,
                artifacts=art_store,
                broker=_FakeBroker(),
            )
            events_log: list[tuple[str, dict]] = []
            tools = self._make_tools(root / "w", bench=bench, model_context=ctx, events_log=events_log)

            # Rejects forbidden domain/task term in artifact name
            with self.assertRaises(evolver.ToolError):
                tools.train_standalone_model("my_forbidden_domain_term_v1", "tabular_regressor", "builtin_ridge_mlp")

            with patch.object(tools, "_evaluate_probe_template", return_value={
                "status": "ok", "mean": 0.25, "gain": 0.05, "pre_mean": 0.22,
                "pre_gain": 0.04, "walk_forward_gain": 0.045, "err_corr": 0.85,
                "blend_wf_gain": 0.06, "scope": "fast", "tasks_evaluated": [bench.task.id],
            }):
                res = tools.train_standalone_model(
                    "channel_indep_v1", "tabular_regressor", "builtin_ridge_mlp",
                    feature_schema={"channel_independent": True},
                )

            self.assertTrue(res["ok"])
            self.assertEqual(res["max_stage"], "calibration_fit_prefix")
            self.assertEqual(res["train_budget_remaining"], 0)
            self.assertIn("artifacts", res["model_tools_snippet"])
            self.assertIn("naming_reminder", res)
            self.assertEqual(len(captured_train_data), 1)
            self.assertEqual(captured_train_data[0]["stage"], "calibration_fit_prefix")
            self.assertIn("X_train", captured_train_data[0])
            self.assertIn("y_train", captured_train_data[0])
            self.assertGreater(captured_train_data[0]["X_train"].shape[0], 8)
            # 9 scale-invariant lag+run features + 2 standardized features per shared exogenous column
            self.assertGreaterEqual(captured_train_data[0]["X_train"].shape[1], 9)
            self.assertIn("shared_exog", res["manifest"]["feature_schema"])
            self.assertGreater(len(res["manifest"]["feature_schema"]["shared_exog"]), 0)
            # Emitted evolver_model_trained ledger event
            self.assertEqual(len(events_log), 1)
            self.assertEqual(events_log[0][0], "evolver_model_trained")
            self.assertEqual(events_log[0][1]["artifact_digest"], res["artifact_digest"])

            # Budget exhausted on second call in same generation
            with self.assertRaises(evolver.ToolError):
                tools.train_standalone_model("channel_indep_v2", "tabular_regressor", "builtin_ridge_mlp")

    def test_probe_pretrained_model_evaluates_and_checks_allowlist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    enabled_models=("chronos3_cov",),
                ),
                run_id="evo:probe",
                generation=1,
                artifacts=ArtifactStore(root / "arts"),
            )
            tools = self._make_tools(root / "p", bench=bench, model_context=ctx)
            with self.assertRaises(evolver.ToolError):
                tools.probe_pretrained_model("timesfm25")

            with patch.object(tools, "_evaluate_probe_template", return_value={
                "status": "ok", "mean": 0.31, "gain": 0.08, "pre_mean": 0.28,
                "pre_gain": 0.06, "walk_forward_gain": 0.07, "err_corr": 0.72,
                "blend_w": 0.35, "blend_pre_gain": 0.09, "blend_uq_gain": 0.10,
                "blend_wf_gain": 0.095, "scope": "fast", "tasks_evaluated": [bench.task.id],
                "tasks": {bench.task.id: {"score": 0.31, "incumbent": 0.23, "delta": 0.08}},
            }):
                out = tools.probe_pretrained_model("chronos3_cov", params={"context_length": 256}, scope="fast")
            self.assertEqual(out["model_id"], "chronos3_cov")
            self.assertEqual(out["family"], "tsfm_foundation")
            self.assertEqual(out["err_corr"], 0.72)
            self.assertEqual(out["blend_wf_gain"], 0.095)
            self.assertEqual(out["model_tools_snippet"]["pretrained"][0]["model_id"], "chronos3_cov")

    def test_brief_mode_a_vs_mode_b(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            inc = _make_harness(root / "inc")
            suite = SimpleNamespace(gates=SuiteGates())
            text_a = brief(
                generation=1, suite=suite, tasks=[bench.task], benches={bench.task.id: bench},
                names=("a",), repeats=1, episode_minutes=5.0, episode_tokens=100_000, model=None,
                incumbent=inc, limits=Limits(), forbidden=(), minutes=10.0, tokens=100_000,
                deadline=clock.now() + 600.0,
            )
            self.assertNotIn("train_standalone_model", text_a)
            self.assertNotIn("ecogym_models", text_a)

            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    enabled_models=("chronos3_cov", "builtin_ridge_mlp"),
                ),
                run_id="evo:b", generation=1, artifacts=ArtifactStore(root / "arts"),
            )
            text_b = brief(
                generation=1, suite=suite, tasks=[bench.task], benches={bench.task.id: bench},
                names=("a",), repeats=1, episode_minutes=5.0, episode_tokens=100_000, model=None,
                incumbent=inc, limits=Limits(), forbidden=(), minutes=10.0, tokens=100_000,
                deadline=clock.now() + 600.0, model_context=ctx, has_model_artifacts=True,
            )
            self.assertIn("list_model_tools", text_b)
            self.assertIn("probe_pretrained_model", text_b)
            self.assertIn("train_standalone_model", text_b)
            self.assertIn("ecogym_models", text_b)
            self.assertIn("template/model_tools.json", text_b)
            self.assertIn("model_artifacts.md", text_b)

    def test_evolution_run_finally_releases_broker_respecting_refcount(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            suite = SimpleNamespace(
                id="demo", title="Demo", digest="sd", train=("t1",), holdout=(),
                gates=SuiteGates(), tasks=lambda _: [SimpleNamespace(id="t1")],
            )
            cfg_b = EvolveConfig(
                suite="demo",
                model_tools_enabled=True,
                enabled_models=("builtin_ridge_mlp",),
            )
            with patch.object(loop, "suite_spec", return_value=suite), \
                 patch.object(loop, "shutdown_model_broker") as mock_shutdown:
                evo = Evolution(cfg_b, ledger_path)
                fake_ctx = MagicMock()
                fake_ctx.broker = SimpleNamespace(_http_sessions={})
                def _bind_ctx1(*_a, **_kw):
                    evo._run_model_context = fake_ctx
                    return fake_ctx

                with patch.object(evo, "_ensure_model_context", side_effect=_bind_ctx1), \
                     patch.object(evo, "_rounds", return_value={"final": "seed0"}):
                    evo.run("evo:b1")
                fake_ctx.release_http_session.assert_called_once()
                mock_shutdown.assert_called_once()

                # When another active Mode B run is in flight (_ACTIVE_MODEL_RUNS > 0), do NOT shut down shared broker
                mock_shutdown.reset_mock()
                fake_ctx2 = MagicMock()
                fake_ctx2.broker = SimpleNamespace(_http_sessions={})

                def _bind_ctx2(*_a, **_kw):
                    evo._run_model_context = fake_ctx2
                    return fake_ctx2

                with loop._MODEL_BROKER_REF_LOCK:
                    loop._ACTIVE_MODEL_RUNS = 1
                try:
                    with patch.object(evo, "_ensure_model_context", side_effect=_bind_ctx2), \
                         patch.object(evo, "_rounds", return_value={"final": "seed0"}):
                        evo.run("evo:b2")
                    fake_ctx2.release_http_session.assert_called_once()
                    mock_shutdown.assert_not_called()
                finally:
                    with loop._MODEL_BROKER_REF_LOCK:
                        loop._ACTIVE_MODEL_RUNS = 0

    def test_judge_template_stage_mode_a_vs_mode_b_limits_and_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            big_limits = Limits(fit_seconds=240.0, forecast_seconds=120.0, total_seconds=600.0)
            tools_a = self._make_tools(root / "a", bench=bench, model_context=None)
            tools_a.limits = big_limits
            ctx_b = ModelToolsContext.from_config(
                ModelToolsConfig(model_tools_enabled=True, enabled_models=("builtin_ridge_mlp",)),
                run_id="evo:lim", generation=1, artifacts=ArtifactStore(root / "arts"),
            )
            tools_b = self._make_tools(root / "b", bench=bench, model_context=ctx_b)
            tools_b.limits = big_limits

            calls: list[dict] = []

            def fake_judge_program(*args, **kwargs):
                calls.append(dict(kwargs))
                report = {
                    "status": "ok", "score": 0.1, "coverage": 1.0, "cells": [],
                    "fit_seconds": 0.1, "seconds": 0.2,
                    "python_seconds": 0.2, "model_tool_seconds": 0.0, "errors": [], "stderr": "",
                }
                return report, None

            with patch.object(evolver, "judge_program", side_effect=fake_judge_program):
                tools_a._judge_template(root / "a" / "incumbent" / "template", root / "a" / "chk")
                tools_b._judge_template(root / "b" / "incumbent" / "template", root / "b" / "chk")

            self.assertEqual(len(calls), 2)
            # Mode A strictly preserves 120s/90s/30s cap and never passes model_context
            self.assertEqual(calls[0]["limits"].total_seconds, 120.0)
            self.assertEqual(calls[0]["limits"].fit_seconds, 90.0)
            self.assertEqual(calls[0]["limits"].forecast_seconds, 30.0)
            self.assertNotIn("model_context", calls[0])
            # Mode B relaxes total/fit/forecast caps and forwards model_context
            self.assertEqual(calls[1]["limits"].total_seconds, 480.0)
            self.assertEqual(calls[1]["limits"].fit_seconds, 240.0)
            self.assertEqual(calls[1]["limits"].forecast_seconds, 120.0)
            self.assertIs(calls[1].get("model_context"), ctx_b)

    def test_train_standalone_model_custom_script_sandbox_and_training_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            art_store = ArtifactStore(root / "arts")
            rt = discover_runtime()

            # 1. model_training_enabled=False is rejected
            ctx_no_train = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    model_training_enabled=False,
                    enabled_models=("chronos3_cov",),
                ),
                run_id="evo:notrain", generation=1, artifacts=art_store,
            )
            tools_no_train = self._make_tools(root / "nt", bench=bench, model_context=ctx_no_train)
            with self.assertRaises(evolver.ToolError) as exc_nt:
                tools_no_train.train_standalone_model("m1", "tabular_regressor", "builtin_ridge_mlp")
            self.assertIn("model_training_enabled", str(exc_nt.exception))

            # 2. Custom sandboxed script writing safe .npz succeeds, .pkl is rejected
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_training_enabled=True,
                    enabled_models=("builtin_ridge_mlp",),
                    model_max_trains_per_gen=3,
                ),
                run_id="evo:custom", generation=1, artifacts=art_store,
            )
            events_log: list[tuple[str, dict]] = []
            tools = self._make_tools(root / "ct", bench=bench, model_context=ctx, events_log=events_log)
            tools.runtime = rt
            ok_script = tools.work / "train_safe.py"
            ok_script.write_text(
                "import argparse, json, pathlib, numpy as np\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--data-dir'); p.add_argument('--output-dir'); p.add_argument('--config')\n"
                "args = p.parse_args()\n"
                "manifest = json.loads((pathlib.Path(args.data_dir) / 'manifest.json').read_text())\n"
                "assert all(t['stage'] == 'calibration_fit_prefix' for t in manifest['tasks'])\n"
                "arr = np.load(pathlib.Path(args.data_dir) / manifest['tasks'][0]['npz'], allow_pickle=False)\n"
                "mean_v = float(np.nanmean(arr['values']))\n"
                "np.savez(pathlib.Path(args.output_dir) / 'weights.npz', bias=np.array([mean_v], dtype=np.float64))\n",
                encoding="utf-8",
            )
            with patch.object(tools, "_evaluate_probe_template", return_value={"status": "ok", "mean": 0.12}):
                out = tools.train_standalone_model("custom_safe_v1", "tabular_regressor", "train_safe.py")
            self.assertTrue(out["ok"])
            self.assertEqual(out["max_stage"], "calibration_fit_prefix")
            self.assertTrue(art_store.weights_path(out["artifact_digest"]).is_file())
            self.assertEqual(len(events_log), 1)

            # 3. Custom script writing forbidden .pkl is rejected
            bad_script = tools.work / "train_pickle.py"
            bad_script.write_text(
                "import argparse, pathlib\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--data-dir'); p.add_argument('--output-dir'); p.add_argument('--config')\n"
                "args = p.parse_args()\n"
                "(pathlib.Path(args.output_dir) / 'bad.pkl').write_bytes(b'pickle-data')\n",
                encoding="utf-8",
            )
            with self.assertRaises(evolver.ToolError) as exc_pkl:
                tools.train_standalone_model("custom_bad_pkl", "tabular_regressor", "train_pickle.py")
            self.assertIn("forbidden pickle", str(exc_pkl.exception))

            # 4. Path traversal is rejected
            with self.assertRaises(evolver.ToolError):
                tools.train_standalone_model("custom_escape", "tabular_regressor", "../escape.py")

    def test_train_standalone_model_live_builtin_ridge_mlp_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            art_store = ArtifactStore(root / "arts")
            cache = ModelCache(root / "cache")
            broker = ModelBroker(
                device="cpu",
                cache=cache,
                artifacts=art_store,
                python_executable=sys.executable,
            )
            try:
                ctx = ModelToolsContext.from_config(
                    ModelToolsConfig(
                        model_tools_enabled=True,
                        model_pretrained_enabled=False,
                        model_training_enabled=True,
                        enabled_models=("builtin_ridge_mlp",),
                        model_device="cpu",
                        model_max_trains_per_gen=3,
                    ),
                    run_id="evo:live",
                    generation=1,
                    artifacts=art_store,
                    broker=broker,
                )
                events_log: list[tuple[str, dict]] = []
                tools = self._make_tools(root / "live", bench=bench, model_context=ctx, events_log=events_log)
                tools.runtime = discover_runtime()
                # 1. Tabular standalone artifact end-to-end (real broker + real causal_stream/3 judge RPC)
                res_tab = tools.train_standalone_model(
                    "live_tab_v1",
                    "tabular_regressor",
                    "builtin_ridge_mlp",
                    feature_schema={"channel_independent": True},
                    eval_scope="fast",
                )
                self.assertTrue(res_tab["ok"])
                self.assertEqual(res_tab["evaluation"].get("status"), "ok", res_tab["evaluation"])
                self.assertIn("mean", res_tab["evaluation"])
                self.assertIn("pre_mean", res_tab["evaluation"])
                self.assertIn("blend_wf_gain", res_tab["evaluation"])
                self.assertEqual(len(events_log), 1)

                # 2. Sequence standalone artifact end-to-end (real broker + real causal_stream/3 judge RPC)
                res_seq = tools.train_standalone_model(
                    "live_seq_v1",
                    "sequence_forecaster",
                    "builtin_ridge_mlp",
                    feature_schema={"channel_independent": True},
                    eval_scope="fast",
                )
                self.assertTrue(res_seq["ok"])
                self.assertEqual(res_seq["evaluation"].get("status"), "ok", res_seq["evaluation"])
                self.assertIn("mean", res_seq["evaluation"])
                self.assertEqual(len(events_log), 2)
                # Verify out-of-sample evaluation metrics were persisted onto disk manifest.json
                disk_tab = art_store.get(res_tab["artifact_digest"])
                assert disk_tab is not None
                self.assertIn("calibration_uq_mean", disk_tab["metrics"])
                self.assertIn("calibration_pre_mean", disk_tab["metrics"])
                self.assertTrue(art_store.verify(res_tab["artifact_digest"], require_prefix_stage=True)["ok"])

                # Invalid custom trainer path must raise ToolError BEFORE burning training budget
                before_budget = ctx.train_budget_remaining
                with self.assertRaises(evolver.ToolError):
                    tools.train_standalone_model("missing_script_v1", "tabular_regressor", "does_not_exist.py")
                self.assertEqual(ctx.train_budget_remaining, before_budget)
            finally:
                broker.close()

    def test_template_warnings_mode_b_uses_python_seconds_and_pareto_require_used_and_unused_hints(self) -> None:
        from ecogym.evolution.pareto import extract_model_families, unused_ml_families

        reports = {
            "t0": {
                "status": "ok",
                "score": 0.2,
                "coverage": 1.0,
                "cells": [{"skill": 0.2}],
                "seconds": 25.0,
                "python_seconds": 0.4,
                "model_tool_seconds": 24.6,
                "errors": [],
            }
        }
        ref = {"t0": {"status": "ok", "score": 0.1, "seconds": 0.5}}
        w_a = evolver.template_warnings(reports, ref, main="t0", mode_b=False)
        w_b = evolver.template_warnings(reports, ref, main="t0", mode_b=True)
        self.assertTrue(any("本地检验耗时偏长" in w for w in w_a))
        self.assertFalse(any("本地检验耗时偏长" in w for w in w_b))

        # require_used=True ignores dummy unused model_tools.json when code never loads ecogym_models
        with tempfile.TemporaryDirectory() as tmp:
            tpl = Path(tmp) / "template"
            tpl.mkdir()
            (tpl / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            (tpl / "model_tools.json").write_text(
                json.dumps({
                    "schema": "ecogym.model-tools/1",
                    "pretrained": [{"alias": "ts1", "model_id": "chronos2_univar"}],
                }),
                encoding="utf-8",
            )
            self.assertIn("tsfm_foundation", extract_model_families(tpl, require_used=False))
            self.assertNotIn("tsfm_foundation", extract_model_families(tpl, require_used=True))

        # unused_ml_families surfaces Mode B families only when model_context is enabled
        ctx_b = ModelToolsContext.from_config(
            ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                model_training_enabled=True,
                enabled_models=("chronos3_cov", "patchtst_revin"),
            ),
            run_id="evo:hints",
            generation=1,
        )
        hints_a = unused_ml_families(set(), model_context=None)
        hints_b = unused_ml_families(set(), model_context=ctx_b)
        self.assertFalse(any("Mode B" in h for h in hints_a))
        self.assertTrue(any("chronos3_cov" in h for h in hints_b))
        self.assertTrue(any("patchtst_revin" in h for h in hints_b))
        self.assertTrue(any("train_standalone_model" in h for h in hints_b))

    def test_run_evolver_mode_b_registers_and_revokes_http_broker_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            h_seed = resolve("seed")
            ledger_path = root / "ledger.jsonl"
            suite = _fake_suite(bench.task.id, "holdout.t1@1")
            with Ledger(ledger_path) as db:
                db.append(
                    "evo:evhttp",
                    "evolve_started",
                    {
                        "suite": {"id": suite.id, "train": [bench.task.id], "holdout_tasks": 1},
                        "config": {"model_tools_enabled": True, "enabled_models": ["builtin_ridge_mlp"]},
                        "seed": {"digest": h_seed.digest, "name": h_seed.name, "summary": h_seed.summary},
                    },
                )
            with Ledger(ledger_path) as db:
                view = fold(db.events("evo:evhttp"))

            registered: list[str] = []
            unregistered: list[str] = []

            class _FakeHttpBroker:
                def register_http_session(self, *, context=None, cancel=None):
                    del context, cancel
                    registered.append("ev-tok-999")
                    return {"url": "http://127.0.0.1:44123", "port": 44123, "token": "ev-tok-999", "session_id": "s"}

                def unregister_http_session(self, token):
                    unregistered.append(token)

            parent_ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("builtin_ridge_mlp",),
                ),
                run_id="evo:evhttp",
                generation=1,
                artifacts=ArtifactStore(root / "arts"),
                broker=_FakeHttpBroker(),
            )
            seen_agent_ctx: list[ModelToolsContext] = []

            def fake_run_agent(*, on_close=None, model_context=None, **kwargs):
                del kwargs
                seen_agent_ctx.append(model_context)
                if callable(on_close):
                    on_close()
                return SimpleNamespace(
                    status="finished",
                    activity={"tool_calls": {}},
                    to_dict=lambda: {"status": "finished", "tokens": 10},
                )

            fake_gw = SimpleNamespace(
                deadline=clock.now() + 300.0,
                token_budget=10_000,
                has_deepseek=False,
                usage=lambda: {},
                on_call=None,
                close=lambda: None,
            )
            fake_rt = SimpleNamespace(
                python=Path(sys.executable), python_roots=(), dsh=Path("/bin/true"), node_root=Path("/tmp")
            )
            settings = evolver.EvolverSettings(model="deepseek/test", minutes=5, tokens=10_000, candidates=1)

            with (
                patch.dict(os.environ, {"ECOGYM_HOME": str(root / "home"), "ECOGYM_SCRATCH": str(root / "scratch")}),
                patch.object(evolver, "discover_runtime", return_value=fake_rt),
                patch.object(evolver, "make_gateway", return_value=fake_gw),
                patch.object(evolver, "run_agent", side_effect=fake_run_agent),
                patch.object(evolver, "check_workers", return_value=1),
                patch.object(evolver.EvolverTools, "collect", return_value=[]),
            ):
                evolver.run_evolver(
                    run_id="evo:evhttp",
                    generation=1,
                    incumbent=h_seed,
                    suite=suite,
                    tasks=[bench.task],
                    benches={bench.task.id: bench},
                    limits=Limits(),
                    ledger_path=ledger_path,
                    view=view,
                    repeats=1,
                    episode_minutes=1,
                    episode_tokens=1000,
                    model=None,
                    settings=settings,
                    model_context=parent_ctx,
                )

            self.assertEqual(registered, ["ev-tok-999"])
            self.assertEqual(unregistered, ["ev-tok-999"])
            self.assertEqual(len(seen_agent_ctx), 1)
            self.assertIsNot(seen_agent_ctx[0], parent_ctx)
            self.assertIsNone(parent_ctx.http_token)

    def test_mode_a_rejects_explicit_mode_b_harness_and_verify_sealed_audits_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            home.mkdir()
            with patch.dict(os.environ, {"ECOGYM_HOME": str(home)}):
                h_seed = resolve("seed")
                h_dir = Path(tmp) / "modeb_harness"
                fork(h_seed, h_dir)
                art_store = ArtifactStore(home / "model_artifacts")
                leaked_art = art_store.save(
                    name="leaked_stage_v1",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    weights={"w": np.array([1.0], dtype=np.float64)},
                    train_tasks=["suite.t1@1"],
                    max_stage="validation",
                )
                (h_dir / "template" / "model_tools.json").write_text(
                    json.dumps({
                        "schema": "ecogym.model-tools/1",
                        "artifacts": [{"alias": "a1", "digest": leaked_art["digest"], "kind": "tabular_regressor"}],
                    }),
                    encoding="utf-8",
                )
                h_modeb = store(normalize(h_dir, name="modeb_h", parent=h_seed.digest, author="test"))

                suite = _fake_suite("suite.t1@1", "suite.h1@1")
                ledger_path = home / "ledger.jsonl"

                # 1. Mode A Evolution.start() rejects explicit Mode B harness digest
                cfg_a = EvolveConfig(
                    suite=suite.id,
                    harness=h_modeb.digest,
                    model_tools_enabled=False,
                    evolver_model="deepseek/test",
                )
                with patch.object(loop, "suite_spec", return_value=suite):
                    evo_a = loop.Evolution(cfg_a, ledger_path)
                    with self.assertRaisesRegex(ValueError, "requires Mode B model tools"):
                        evo_a.start()

                # 2. verify_sealed catches leaked max_stage='validation' standalone artifact
                with Ledger(ledger_path) as db:
                    db.append(
                        "evo:seal_leak",
                        "evolve_started",
                        {
                            "config": EvolveConfig(
                                suite=suite.id,
                                model_tools_enabled=True,
                                enabled_models=("builtin_ridge_mlp",),
                                evolver_model="deepseek/test",
                            ).to_dict(),
                            "suite": {
                                "id": suite.id,
                                "title": suite.title,
                                "digest": suite.digest,
                                "train": list(suite.train),
                                "holdout_tasks": 1,
                            },
                            "seed": {"digest": h_seed.digest, "name": h_seed.name, "summary": h_seed.summary},
                        },
                    )
                    db.append(
                        "evo:seal_leak",
                        "candidate_proposed",
                        {"generation": 1, "name": "c1", "digest": h_modeb.digest, "parent": h_seed.digest},
                    )
                    db.append(
                        "evo:seal_leak",
                        "candidate_decided",
                        {"generation": 1, "name": "c1", "digest": h_modeb.digest, "adopted": True},
                    )
                    db.append(
                        "evo:seal_leak",
                        "evolve_finished",
                        {"final": h_modeb.digest, "adoptions": 1},
                    )
                with (
                    patch.object(verify, "suite_spec", return_value=suite),
                    self.assertRaisesRegex(verify.LeakageError, "sealed verification artifact audit failed"),
                ):
                    verify.verify_sealed(ledger_path, "evo:seal_leak", "validation")

                # 3. Module-level ARTIFACT_DIGEST constant (without model_tools.json) is STILL caught by verify_sealed
                const_dir = Path(tmp) / "h_const_leak"
                fork(h_seed, const_dir)
                (const_dir / "template" / "predictor.py").write_text(
                    f"import ecogym_models\n"
                    f"ARTIFACT_DIGEST = {leaked_art['digest']!r}\n"
                    "class Predictor:\n"
                    "    def __init__(self, spec): self.spec = spec\n"
                    "    def fit(self, history): pass\n"
                    "    def forecast(self, history):\n"
                    "        return ecogym_models.predict_artifact(ARTIFACT_DIGEST, history, spec=self.spec)\n",
                    encoding="utf-8",
                )
                h_const = store(normalize(const_dir, name="const_leak_h", parent=h_seed.digest, author="test"))
                with Ledger(ledger_path) as db:
                    db.append(
                        "evo:const_leak",
                        "evolve_started",
                        {
                            "config": EvolveConfig(
                                suite=suite.id,
                                model_tools_enabled=True,
                                enabled_models=("builtin_ridge_mlp",),
                                evolver_model="deepseek/test",
                            ).to_dict(),
                            "suite": {
                                "id": suite.id,
                                "title": suite.title,
                                "digest": suite.digest,
                                "train": list(suite.train),
                                "holdout_tasks": 1,
                            },
                            "seed": {"digest": h_seed.digest, "name": h_seed.name, "summary": h_seed.summary},
                        },
                    )
                    db.append("evo:const_leak", "evolve_finished", {"final": h_const.digest, "adoptions": 1})
                with (
                    patch.object(verify, "suite_spec", return_value=suite),
                    self.assertRaisesRegex(verify.LeakageError, "sealed verification artifact audit failed"),
                ):
                    verify.verify_sealed(ledger_path, "evo:const_leak", "validation")

    def test_custom_trainer_cancel_tmp_order_list_filter_seed_and_global_session_release(self) -> None:
        import threading
        import time

        from ecogym.episodes.agent import Cancelled
        from ecogym.episodes.models import MAX_STAGE_STANDALONE

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            art_store = ArtifactStore(root / "arts")
            good_art = art_store.save(
                name="ok_prefix",
                kind="tabular_regressor",
                trainer="builtin_ridge_mlp",
                weights={"w": np.ones(2, dtype=np.float64)},
                train_tasks=[bench.task.id],
                max_stage=MAX_STAGE_STANDALONE,
            )
            art_store.save(
                name="bad_stage",
                kind="tabular_regressor",
                trainer="builtin_ridge_mlp",
                weights={"w": np.ones(2, dtype=np.float64)},
                train_tasks=[bench.task.id],
                max_stage="validation",
            )
            art_store.save(
                name="foreign_task",
                kind="tabular_regressor",
                trainer="builtin_ridge_mlp",
                weights={"w": np.ones(2, dtype=np.float64)},
                train_tasks=["holdout:other"],
                max_stage=MAX_STAGE_STANDALONE,
            )

            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    enabled_models=("builtin_ridge_mlp",),
                    model_device="cpu",
                    model_max_trains_per_gen=5,
                ),
                run_id="evo:ct_check",
                generation=1,
                artifacts=art_store,
                allowed_train_tasks=(bench.task.id,),
                forbidden_tasks=("holdout:other",),
            )
            assert ctx is not None
            cancel_ev = threading.Event()
            tools = self._make_tools(root / "t1", bench=bench, model_context=ctx)
            tools.runtime = discover_runtime()
            tools.cancel = cancel_ev
            tools._judge_cancel = cancel_ev

            # 1. list_model_tools filters out non-prefix and foreign-task artifacts and excludes chronos_lora
            listed = tools.list_model_tools()
            self.assertEqual([a["digest"] for a in listed["artifacts"]], [good_art["digest"]])
            self.assertNotIn("chronos_lora", [t["id"] for t in listed["trainers"]])

            # 1b. Attempting to train unsupported chronos_lora or invalid config.seed fails cleanly
            #     WITHOUT consuming train budget
            budget_before = ctx.train_budget_remaining
            with self.assertRaisesRegex(evolver.ToolError, "not yet implemented|not supported"):
                tools.train_standalone_model("lora_attempt", "sequence_forecaster", "chronos_lora")
            self.assertEqual(ctx.train_budget_remaining, budget_before)
            with self.assertRaisesRegex(evolver.ToolError, "config.seed must be an integer"):
                tools.train_standalone_model(
                    "bad_seed_attempt", "tabular_regressor", "builtin_ridge_mlp", config={"seed": "42"}
                )
            self.assertEqual(ctx.train_budget_remaining, budget_before)
            from ecogym.evolution import pareto as pareto_mod

            self.assertNotIn("Chronos-LoRA", pareto_mod._FAMILY_LABELS["deep_ts"])

            # 2. train_standalone_model forwards config.seed and wraps broker RuntimeError into ToolError
            seen_seeds: list[int] = []

            class _FailBroker:
                def train_standalone(self, **kwargs):
                    seen_seeds.append(kwargs["seed"])
                    raise RuntimeError("boom from worker")

            ctx.broker = _FailBroker()
            with self.assertRaisesRegex(evolver.ToolError, "standalone model training failed: boom"):
                tools.train_standalone_model(
                    "seeded_err", "tabular_regressor", "builtin_ridge_mlp", config={"seed": 42}
                )
            self.assertEqual(seen_seeds, [42])

            # 3. _run_custom_trainer_script creates tmp/ BEFORE confine, puts profile outside train_dir,
            #    passes allow_gpu=False for cpu, and aborts quickly on cancel raising Cancelled
            script_rel = "sleep_trainer.py"
            (tools.work / script_rel).write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
            observed: dict[str, object] = {}

            def _spy_confine(work_dir, runtime, profile, argv, *, allow_gpu=True, logs=()):
                del runtime, logs
                observed["tmp_exists_before_confine"] = (work_dir / "tmp").is_dir()
                observed["profile_outside_work_dir"] = not profile.resolve().is_relative_to(work_dir.resolve())
                observed["allow_gpu"] = allow_gpu
                return list(argv)

            threading.Timer(0.2, cancel_ev.set).start()
            t0 = time.monotonic()
            with (
                patch.object(evolver, "confine_custom_trainer", side_effect=_spy_confine),
                self.assertRaises(Cancelled),
            ):
                tools.train_standalone_model("sleep_art", "tabular_regressor", script_rel)
            self.assertLess(time.monotonic() - t0, 2.5)
            self.assertTrue(observed.get("tmp_exists_before_confine"))
            self.assertTrue(observed.get("profile_outside_work_dir"))
            self.assertFalse(observed.get("allow_gpu"))

            # 4. Evolution._release_model_context checks global broker live HTTP sessions when ctx.broker is None
            suite = SimpleNamespace(
                id="demo", title="Demo", digest="sd", train=("t1",), holdout=(),
                gates=SuiteGates(), tasks=lambda _: [SimpleNamespace(id="t1")],
            )
            cfg_b = EvolveConfig(suite="demo", model_tools_enabled=True, enabled_models=("builtin_ridge_mlp",))
            with (
                patch.object(loop, "suite_spec", return_value=suite),
                patch.object(loop, "has_active_model_broker_sessions", return_value=True),
                patch.object(loop, "shutdown_model_broker") as mock_shutdown,
            ):
                evo = loop.Evolution(cfg_b, root / "rel_ledger.sqlite3")
                evo._run_model_context = MagicMock(broker=None)
                evo._release_model_context(last_active_run=True)
                mock_shutdown.assert_not_called()


class V14EvolverAstAndProbeBudgetTests(unittest.TestCase):
    """V14 regression tests for P1-1, P0-2, P0-3, P1-2, and P1-6."""

    @staticmethod
    def _v13_greenhouse_source(*, dict_name: str = "CONFIG", use_trees: bool, tsfm_model: str | None) -> str:
        return (
            "import time\n"
            "import numpy as np\n\n"
            f"{dict_name} = {{\n"
            '    "min_history": 48,\n'
            f'    "use_trees": {use_trees!r},       # blend an ExtraTrees residual learner\n'
            f'    "tsfm_model": {tsfm_model!r},     # e.g. "chronos3_cov" (requires ecogym_models)\n'
            '    "tsfm_max_avg_seconds": 2.5,\n'
            "}\n\n"
            "class _Features:\n"
            "    def __init__(self, history):\n"
            "        self.n = len(history)\n\n"
            "class Predictor:\n"
            "    def __init__(self, spec):\n"
            "        self.spec = spec\n"
            "        self.feat = None\n"
            f'        self._tsfm_state = {{"ok": {dict_name}["tsfm_model"] is not None, "total": 0.0, "calls": 0}}\n\n'
            "    def fit(self, history):\n"
            "        A = np.eye(2)\n"
            "        b = np.zeros(2)\n"
            "        self.w = np.linalg.solve(A, b)\n"
            f'        if {dict_name}["use_trees"]:\n'
            "            self.tree = self._fit_tree(A, b)\n\n"
            "    def _fit_tree(self, X, y):\n"
            "        from sklearn.ensemble import ExtraTreesRegressor\n"
            "        m = ExtraTreesRegressor(n_estimators=10, random_state=0)\n"
            "        m.fit(X, y)\n"
            "        return m\n\n"
            "    def _tsfm(self, history):\n"
            '        if not self._tsfm_state["ok"]:\n'
            "            return None\n"
            "        import ecogym_models as EM\n"
            "        t0 = time.time()\n"
            "        out = EM.forecast_tsfm(\n"
            f'            {dict_name}["tsfm_model"], history, self.spec, use_raw_history=True\n'
            "        )\n"
            "        dt = time.time() - t0\n"
            "        st = self._tsfm_state\n"
            '        st["total"] += dt\n'
            '        st["calls"] += 1\n'
            f'        if st["calls"] >= 8 and st["total"] / st["calls"] > {dict_name}["tsfm_max_avg_seconds"]:\n'
            '            st["ok"] = False\n'
            "        return out\n\n"
            "    def forecast(self, history):\n"
            "        n = len(history)\n"
            "        if self.feat is None or self.feat.n != n:\n"
            "            self.feat = _Features(history)\n"
            "        self.feat.n = n\n"
            f'        tsfm = self._tsfm(history) if ({dict_name}["tsfm_model"] and n >= {dict_name}["min_history"])'
            " else None\n"
            "        _ = tsfm\n"
            "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n"
        )

    @staticmethod
    def _v13_microcosm_source(*, tree_blend: float) -> str:
        return (
            "import numpy as np\n\n"
            f"TREE_BLEND = {tree_blend!r}  # 0.0 = pure ridge\n\n"
            "class _Panel:\n"
            "    def __init__(self, history):\n"
            "        self.n = len(history)\n\n"
            "class Predictor:\n"
            "    def __init__(self, spec):\n"
            "        self.spec = spec\n"
            "        self.tree_models = {}\n\n"
            "    def fit(self, history):\n"
            "        self.w = np.linalg.solve(np.eye(2), np.zeros(2))\n"
            "        if TREE_BLEND > 0:\n"
            "            self._fit_tree_blend()\n\n"
            "    def _fit_tree_blend(self):\n"
            "        from sklearn.ensemble import HistGradientBoostingRegressor\n"
            "        self.tree_models[1] = HistGradientBoostingRegressor(max_depth=3)\n\n"
            "    def forecast(self, history):\n"
            "        panel = _Panel(history)\n"
            "        _ = panel.n\n"
            "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n"
        )

    def test_p1_1_dead_branch_ast_pruning_and_runtime_telemetry_filter(self) -> None:
        from ecogym.evolution.pareto import filter_families_by_runtime_telemetry

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [
                ("g1r1a", self._v13_greenhouse_source(use_trees=False, tsfm_model=None), frozenset({"linear_ridge"})),
                (
                    "g1r1b",
                    self._v13_greenhouse_source(dict_name="PARAMS", use_trees=True, tsfm_model=None),
                    frozenset({"linear_ridge", "random_forest"}),
                ),
                (
                    "g1r1c",
                    self._v13_greenhouse_source(use_trees=False, tsfm_model="chronos3_cov"),
                    frozenset({"linear_ridge", "tsfm_foundation"}),
                ),
                ("micro_ridge", self._v13_microcosm_source(tree_blend=0.0), frozenset({"linear_ridge"})),
                ("micro_gbdt", self._v13_microcosm_source(tree_blend=0.5), frozenset({"gbdt", "linear_ridge"})),
            ]
            for label, code, expected in cases:
                tpl = root / label / "template"
                tpl.mkdir(parents=True)
                (tpl / "predictor.py").write_text(code, encoding="utf-8")
                self.assertEqual(extract_model_families(tpl, require_used=True), expected, label)
                self.assertEqual(extract_model_families(tpl, require_used=False), expected, label)

            # Direct live call with CONFIG["tsfm_model"] = None or "" must NOT tag tsfm_foundation
            for falsy_val in (None, ""):
                tpl_f = root / f"falsy_{falsy_val!r}" / "template"
                tpl_f.mkdir(parents=True)
                (tpl_f / "predictor.py").write_text(
                    "import ecogym_models\n"
                    f'CONFIG = {{"tsfm_model": {falsy_val!r}}}\n'
                    "class Predictor:\n"
                    "    def __init__(self, spec): self.spec = spec\n"
                    "    def fit(self, history): pass\n"
                    "    def forecast(self, history):\n"
                    '        return ecogym_models.forecast_tsfm(CONFIG["tsfm_model"], history, self.spec)\n',
                    encoding="utf-8",
                )
                self.assertNotIn("tsfm_foundation", extract_model_families(tpl_f, require_used=True))

            # Early-return guard `if not CONFIG["tsfm_model"]: return None` prunes trailing TSFM call
            tpl_early = root / "early_ret" / "template"
            tpl_early.mkdir(parents=True)
            (tpl_early / "predictor.py").write_text(
                "import ecogym_models\n"
                'CONFIG = {"tsfm_model": None}\n'
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history): pass\n"
                "    def forecast(self, history):\n"
                '        if not CONFIG["tsfm_model"]:\n'
                "            return {}\n"
                '        return ecogym_models.forecast_tsfm("chronos3_cov", history, self.spec)\n',
                encoding="utf-8",
            )
            self.assertNotIn("tsfm_foundation", extract_model_families(tpl_early, require_used=True))

            # Runtime telemetry filter strips Mode B families iff telemetry explicitly shows zero tool usage
            raw_fams = frozenset({"linear_ridge", "tsfm_foundation", "tabfm_foundation", "standalone_artifact"})
            zero_rep = {
                "t1": {"status": "ok", "model_tool_seconds": 0.0, "model_cache_hits": 0, "model_cache_misses": 0}
            }
            active_rep = {
                "t1": {"status": "ok", "model_tool_seconds": 1.2, "model_cache_hits": 5, "model_cache_misses": 1}
            }
            no_tel_rep = {"t1": {"status": "ok", "score": 0.2}}
            self.assertEqual(filter_families_by_runtime_telemetry(raw_fams, zero_rep), frozenset({"linear_ridge"}))
            self.assertEqual(filter_families_by_runtime_telemetry(raw_fams, active_rep), raw_fams)
            self.assertEqual(filter_families_by_runtime_telemetry(raw_fams, no_tel_rep), raw_fams)

            # Passing runtime_reports into extract_model_families strips dead runtime Mode B families
            tpl_c = root / "g1r1c" / "template"
            self.assertEqual(
                extract_model_families(tpl_c, require_used=True, runtime_reports=zero_rep),
                frozenset({"linear_ridge"}),
            )
            self.assertEqual(
                extract_model_families(tpl_c, require_used=True, runtime_reports=active_rep),
                frozenset({"linear_ridge", "tsfm_foundation"}),
            )

            # EvolverTools._functional_orthogonality uses runtime telemetry so dead Mode B never flattens diff_fams
            b_orth = synthetic_bench()
            inc_h = _make_harness(root / "orth_inc", name="inc")
            orth_root = root / "orth_run"
            work_orth = orth_root / "work"
            for nm, code in (
                (
                    "a",
                    "import ecogym_models\nimport numpy as np\n"
                    "class Predictor:\n"
                    "    def __init__(self, spec): self.spec = spec\n"
                    "    def fit(self, history): self.w = np.linalg.solve(np.eye(2), np.zeros(2))\n"
                    "    def forecast(self, history):\n"
                    "        if len(history) < 0:\n"
                    "            ecogym_models.forecast_tsfm('chronos3_cov', history, self.spec)\n"
                    "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                ),
                (
                    "b",
                    "import ecogym_models\nimport numpy as np\n"
                    "from sklearn.ensemble import ExtraTreesRegressor\n"
                    "class Predictor:\n"
                    "    def __init__(self, spec): self.spec = spec\n"
                    "    def fit(self, history):\n"
                    "        self.w = np.linalg.solve(np.eye(2), np.zeros(2))\n"
                    "        self.et = ExtraTreesRegressor()\n"
                    "    def forecast(self, history):\n"
                    "        if len(history) < 0:\n"
                    "            ecogym_models.forecast_tsfm('chronos3_cov', history, self.spec)\n"
                    "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                ),
            ):
                _make_harness(work_orth / "candidates" / nm, name=nm, predictor_code=code)
            orth_tools = EvolverTools(
                root=orth_root,
                incumbent=inc_h,
                names=("a", "b"),
                tag="orth",
                smoke=b_orth,
                runtime=SimpleNamespace(python=Path("/usr/bin/python3"), python_roots=(), node_root=None, dsh=None),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 1200.0,
                usage=lambda: {},
                event=lambda *_a: None,
                generation=1,
            )
            dig_a = evolver.template_digest(work_orth / "candidates" / "a" / "template")
            dig_b = evolver.template_digest(work_orth / "candidates" / "b" / "template")
            bdigs = (b_orth.digest,)
            orth_tools._judged[(dig_a, bdigs)] = {
                b_orth.task.id: {
                    "status": "ok", "score": 0.2, "model_tool_seconds": 0.0,
                    "model_cache_hits": 0, "model_cache_misses": 0,
                }
            }
            orth_tools._judged[(dig_b, bdigs)] = {
                b_orth.task.id: {
                    "status": "ok", "score": 0.25, "model_tool_seconds": 0.0,
                    "model_cache_hits": 0, "model_cache_misses": 0,
                }
            }
            from ecogym.evaluation.harness import Evaluation

            stage_uq = b_orth.stage("calibration_uq")
            obs = stage_uq.observed
            rng = np.random.default_rng(7)
            noise = rng.normal(scale=0.5, size=obs.shape)
            zeros_missing = np.zeros(len(stage_uq.cells), dtype=int)
            ev_a = Evaluation(SimpleNamespace(digest="mock"), stage_uq, obs + noise, zeros_missing)
            ev_b = Evaluation(
                SimpleNamespace(digest="mock"),
                stage_uq,
                obs + 0.96 * noise + rng.normal(scale=0.14, size=obs.shape),
                zeros_missing,
            )
            with (
                patch.object(orth_tools, "_template_overlap_eligible", return_value=True),
                patch.object(
                    orth_tools,
                    "_get_cached_evals",
                    side_effect=lambda _st, dig, _bs, **kw: {b_orth.task.id: ev_a if dig == dig_a else ev_b},
                ),
            ):
                is_orth, corr, diff_fams = orth_tools._functional_orthogonality("a", "b")
            self.assertTrue(diff_fams)
            self.assertIsNotNone(corr)
            self.assertTrue(is_orth)

    def test_p1_1_experience_strips_comments_docstrings_dead_branches_and_recognizes_tabpfn_v2(self) -> None:
        # 1. Comment and docstring mentioning chronos3_cov / tabpfn_v2 MUST NOT trigger pretrained_model_tool
        comment_patch = (
            '+"""Module docstring discussing chronos3_cov and tabpfn_v2."""\n'
            '+CONFIG = {\n'
            '+    "tsfm_model": None,  # e.g. "chronos3_cov" (requires ecogym_models)\n'
            '+}\n'
            "+# forecast_tsfm('timesfm25', h, s)\n"
            "+ALPHA = 10.0\n"
        )
        prof_comment = extract_change_profile(
            [{"path": "template/predictor.py", "patch": comment_patch}],
            summary="Pure Ridge regularization adjustment",
        )
        self.assertNotIn("pretrained_model_tool", prof_comment["mechanism_tags"])

        # 2. V13-style full-file diffs accurately separate g1r1a / g1r1b / g1r1c
        src_a = self._v13_greenhouse_source(use_trees=False, tsfm_model=None)
        src_b = self._v13_greenhouse_source(dict_name="PARAMS", use_trees=True, tsfm_model=None)
        src_c = self._v13_greenhouse_source(use_trees=False, tsfm_model="chronos3_cov")
        patch_a = "\n".join("+" + ln for ln in src_a.splitlines())
        patch_b = "\n".join("+" + ln for ln in src_b.splitlines())
        patch_c = "\n".join("+" + ln for ln in src_c.splitlines())
        prof_a = extract_change_profile(
            [{"path": "template/predictor.py", "patch": patch_a}], summary="纯线性岭回归"
        )
        prof_b = extract_change_profile(
            [{"path": "template/predictor.py", "patch": patch_b}], summary="ExtraTrees 混合"
        )
        prof_c = extract_change_profile(
            [{"path": "template/predictor.py", "patch": patch_c}], summary="chronos3_cov 融合"
        )
        self.assertNotIn("pretrained_model_tool", prof_a["mechanism_tags"])
        self.assertNotIn("nonlinear_model_family", prof_a["mechanism_tags"])
        self.assertIn("nonlinear_model_family", prof_b["mechanism_tags"])
        self.assertNotIn("pretrained_model_tool", prof_b["mechanism_tags"])
        self.assertIn("pretrained_model_tool", prof_c["mechanism_tags"])
        self.assertNotIn("nonlinear_model_family", prof_c["mechanism_tags"])

        # 3. Zero runtime telemetry gates out Mode B mechanisms even when code references them
        zero_smoke = {"status": "ok", "model_tool_seconds": 0.0, "model_cache_hits": 0, "model_cache_misses": 0}
        prof_c_zero = extract_change_profile(
            [{"path": "template/predictor.py", "patch": patch_c}],
            summary="chronos3_cov 融合",
            runtime_reports=zero_smoke,
        )
        self.assertNotIn("pretrained_model_tool", prof_c_zero["mechanism_tags"])

        # 4. tabpfn_v2 recognized in both model_tools.json and active fit_tabular AST
        tabpfn_mt = '+  "trainers": [{"alias": "tf1", "model_id": "tabpfn_v2"}]\n'
        prof_tabpfn_json = extract_change_profile(
            [{"path": "template/model_tools.json", "patch": tabpfn_mt}],
            summary="Use TabPFNv2 for short-panel task",
        )
        self.assertIn("pretrained_model_tool", prof_tabpfn_json["mechanism_tags"])
        tabpfn_code = (
            "import ecogym_models\n"
            "class Predictor:\n"
            "    def __init__(self, spec): self.spec = spec\n"
            "    def fit(self, history):\n"
            "        self.h = ecogym_models.fit_tabular('tabpfn_v2', [[1.0]], [0.0])\n"
            "    def forecast(self, history): return {}\n"
        )
        prof_tabpfn_ast = extract_change_profile(
            [{"path": "template/predictor.py", "patch": "\n".join("+" + ln for ln in tabpfn_code.splitlines())}],
            summary="Add tabular foundation model",
        )
        self.assertIn("pretrained_model_tool", prof_tabpfn_ast["mechanism_tags"])

    def test_p0_2_template_warnings_catches_tsfm_kill_switch_and_o_t2_rebuild(self) -> None:
        rep = {
            "t0": {
                "status": "ok", "score": 0.2, "coverage": 1.0,
                "cells": [{"skill": 0.2}], "seconds": 1.0, "errors": [],
            }
        }
        ref = {"t0": {"status": "ok", "score": 0.1, "seconds": 1.0}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. V13 5d47f624 TSFM step-1-inclusive avg-seconds kill-switch + O(T^2) _Features rebuild
            tpl_bad = root / "bad" / "template"
            tpl_bad.mkdir(parents=True)
            (tpl_bad / "predictor.py").write_text(
                self._v13_greenhouse_source(use_trees=False, tsfm_model="chronos3_cov"),
                encoding="utf-8",
            )
            w_bad = evolver.template_warnings(rep, ref, main="t0", template_dir=tpl_bad, mode_b=True)
            self.assertTrue(any("TSFM 预热熔断反模式告警" in w for w in w_bad), w_bad)
            self.assertTrue(any("O(T²)" in w and "_Features" in w for w in w_bad), w_bad)

            # 2. V13 microcosm unconditional _Panel(history) rebuild
            tpl_panel = root / "panel" / "template"
            tpl_panel.mkdir(parents=True)
            (tpl_panel / "predictor.py").write_text(self._v13_microcosm_source(tree_blend=0.0), encoding="utf-8")
            w_panel = evolver.template_warnings(rep, ref, main="t0", template_dir=tpl_panel, mode_b=True)
            self.assertFalse(any("TSFM 预热熔断" in w for w in w_panel), w_panel)
            self.assertTrue(any("O(T²)" in w and "_Panel" in w for w in w_panel), w_panel)

            # 3. Clean template (skips step 1 before timing + tail-slices history + stride refit) -> NO false alarms
            tpl_clean = root / "clean" / "template"
            tpl_clean.mkdir(parents=True)
            (tpl_clean / "predictor.py").write_text(
                "import time\n"
                "import ecogym_models as EM\n"
                "class _TailFeat:\n"
                "    def __init__(self, tail): self.n = len(tail)\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.last_fit = 0\n"
                '        self._st = {"ok": True, "calls": 0, "total": 0.0}\n'
                "    def fit(self, history): self.last_fit = len(history)\n"
                "    def _tsfm(self, history):\n"
                '        if not self._st["ok"]: return None\n'
                "        t0 = time.monotonic()\n"
                '        out = EM.forecast_tsfm("chronos3_cov", history, self.spec, use_raw_history=True)\n'
                "        dt = time.monotonic() - t0\n"
                '        if self._st["calls"] >= 1:\n'
                '            self._st["total"] += dt\n'
                '        self._st["calls"] += 1\n'
                '        if self._st["calls"] >= 8 and self._st["total"] / (self._st["calls"] - 1) > 2.5:\n'
                '            self._st["ok"] = False\n'
                "        return out\n"
                "    def forecast(self, history):\n"
                "        n = len(history)\n"
                "        if n - self.last_fit >= 48:\n"
                "            self.fit(history)\n"
                "        _ = _TailFeat(history.iloc[-64:])\n"
                "        _ = self._tsfm(history)\n"
                "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            w_clean = evolver.template_warnings(rep, ref, main="t0", template_dir=tpl_clean, mode_b=True)
            self.assertFalse(any("TSFM 预热熔断" in w for w in w_clean), w_clean)
            self.assertFalse(any("O(T²)" in w for w in w_clean), w_clean)

    def test_p1_2_and_p0_3_probe_budget_cap_sm_warmup_partial_results_and_tabpfn_v2(self) -> None:
        import ast
        import threading

        from ecogym.episodes.runner import Cancelled

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b_a = synthetic_bench()

            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    enabled_models=("chronos3_cov", "chronos3_univar", "tabpfn_v2", "lightgbm", "dlinear_revin"),
                ),
                run_id="evo:p12",
                generation=1,
                artifacts=ArtifactStore(root / "arts"),
            )
            inc = _make_harness(root / "incumbent", name="inc")
            work = root / "work"
            (work / "candidates" / "a").mkdir(parents=True, exist_ok=True)
            (work / "proposals").mkdir(parents=True, exist_ok=True)
            (work / "variants").mkdir(parents=True, exist_ok=True)
            _make_harness(work / "candidates" / "a", name="inc")

            def _mk(rem_sec: float, others=()):
                return EvolverTools(
                    root=root,
                    incumbent=inc,
                    names=("a",),
                    tag="p12",
                    smoke=b_a,
                    others=others,
                    runtime=SimpleNamespace(python=Path("/usr/bin/python3"), python_roots=(), node_root=None, dsh=None),
                    limits=Limits(fit_seconds=90.0, forecast_seconds=30.0, total_seconds=600.0),
                    forbidden=(),
                    deadline=clock.now() + rem_sec,
                    usage=lambda: {"tokens": 0},
                    event=lambda *_a: None,
                    generation=1,
                    model_context=ctx,
                )

            # 1. rem < 300s -> rejected immediately with clear budget-insufficient guidance
            tools_low = _mk(240.0)
            with self.assertRaisesRegex(evolver.ToolError, "300s|insufficient"):
                tools_low.probe_pretrained_model("chronos3_cov", scope="fast")

            # 2. Enforces 0.35 * rem budget cap, max_covariates=8 default, and T4 sm<(8,0) 240s task cap
            seen_eval_kwargs: list[dict] = []

            def _capture_eval(tpl_dir, **kwargs):
                seen_eval_kwargs.append({"code": (tpl_dir / "predictor.py").read_text(encoding="utf-8"), **kwargs})
                return {
                    "status": "ok", "mean": 0.25, "gain": 0.05,
                    "scope": kwargs["scope"], "tasks_evaluated": [b_a.task.id],
                }

            t4_caps = {"hardware": {"cuda_sm_major": 7, "cuda_sm_minor": 5, "effective_device": "cuda"}, "models": {}}
            l4_caps = {"hardware": {"cuda_sm_major": 8, "cuda_sm_minor": 9, "effective_device": "cuda"}, "models": {}}

            # rem=400 -> 0.35 * 400 = 140s (< 240s)
            tools_400 = _mk(400.0)
            with (
                patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=l4_caps),
                patch.object(tools_400, "_evaluate_probe_template", side_effect=_capture_eval),
            ):
                out_400 = tools_400.probe_pretrained_model("chronos3_cov", scope="fast")
            self.assertAlmostEqual(out_400["probe_budget_seconds"], 140.0, delta=2.0)
            self.assertEqual(out_400["params"]["max_covariates"], 8)
            self.assertAlmostEqual(seen_eval_kwargs[-1]["task_total_cap"], 140.0, delta=2.0)

            # rem=2000 on T4 (sm 7.5): fast probe_budget=360s, task_total_cap tightened to 240s!
            tools_2000 = _mk(2000.0)
            with (
                patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=t4_caps),
                patch.object(tools_2000, "_evaluate_probe_template", side_effect=_capture_eval),
            ):
                out_t4 = tools_2000.probe_pretrained_model("chronos3_cov", scope="fast")
            self.assertAlmostEqual(out_t4["probe_budget_seconds"], 360.0, delta=1.0)
            self.assertAlmostEqual(seen_eval_kwargs[-1]["task_total_cap"], 240.0, delta=1.0)

            # rem=2000 on L4 (sm 8.9) with scope="full": probe_budget=600s, task_total_cap=600s!
            with (
                patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=l4_caps),
                patch.object(tools_2000, "_evaluate_probe_template", side_effect=_capture_eval),
            ):
                out_l4 = tools_2000.probe_pretrained_model("chronos3_cov", params={"max_covariates": 6}, scope="full")
            self.assertAlmostEqual(out_l4["probe_budget_seconds"], 600.0, delta=1.0)
            self.assertEqual(out_l4["params"]["max_covariates"], 6)
            self.assertAlmostEqual(seen_eval_kwargs[-1]["task_total_cap"], 600.0, delta=1.0)

            # 3. tabpfn_v2 probe template renders valid native-NaN pooled batched fit_tabular/predict_tabular code
            with (
                patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=l4_caps),
                patch.object(tools_2000, "_evaluate_probe_template", side_effect=_capture_eval),
            ):
                out_tab = tools_2000.probe_pretrained_model("tabpfn_v2", scope="fast")
            self.assertEqual(out_tab["model_id"], "tabpfn_v2")
            self.assertEqual(out_tab["family"], "tabfm_foundation")
            self.assertEqual(out_tab["interface"], "tabular")
            self.assertNotIn("max_covariates", out_tab["params"])
            tab_code = seen_eval_kwargs[-1]["code"]
            ast.parse(tab_code)
            self.assertIn("'tabpfn_v2'", tab_code)
            self.assertIn("fit_tabular", tab_code)
            self.assertIn("predict_tabular", tab_code)

            # 4. Partial completed task results + fallback suggestions returned on budget expiry
            tools_partial = _mk(1000.0)
            tpl_p = root / "tpl_partial"
            EvolverTools._render_pretrained_probe_template(tpl_p, "chronos3_cov", {"max_covariates": 8})
            budget_ev = threading.Event()

            def _fake_judge_partial(bench, program, stage, runtime, limits=None, cancel=None, **kw):
                del program, stage, runtime, limits, cancel, kw
                if not budget_ev.is_set():
                    budget_ev.set()
                    return (
                        {
                            "status": "ok", "score": 0.32, "coverage": 1.0,
                            "cells": [{"cell": "y@1", "skill": 0.32}],
                            "fit_seconds": 0.1, "seconds": 1.0, "errors": [], "stderr": "",
                        },
                        None,
                    )
                raise Cancelled("probe budget expired")

            inc_smoke_ref = {b_a.task.id: {"status": "ok", "score": 0.2}}
            with (
                patch.object(tools_partial, "incumbent_smoke", return_value=inc_smoke_ref),
                patch.object(evolver, "judge_program", side_effect=_fake_judge_partial),
            ):
                part_res = tools_partial._evaluate_probe_template(
                    tpl_p,
                    label="pretrained:chronos3_cov",
                    scope="fast",
                    cancel_override=budget_ev,
                    budget_event=budget_ev,
                    task_total_cap=120.0,
                    budget_seconds=120.0,
                )
            self.assertEqual(part_res["status"], "budget_capped")
            self.assertTrue(part_res["budget_capped"])
            self.assertEqual(part_res["tasks_completed"], [b_a.task.id])
            self.assertAlmostEqual(part_res["mean"], 0.32, places=3)
            self.assertTrue(any("chronos3_univar" in s for s in part_res["fallback_suggestions"]))
            self.assertTrue(any("max_covariates=6" in s for s in part_res["fallback_suggestions"]))

            # 5. list_model_tools surfaces trainer speed_tier metadata
            listed = tools_2000.list_model_tools()
            by_tid = {t["id"]: t for t in listed["trainers"]}
            self.assertIn("lightgbm", by_tid)
            self.assertIn("fast", by_tid["lightgbm"].get("speed_tier", ""))
            self.assertIn("dlinear_revin", by_tid)
            self.assertIn("fast", by_tid["dlinear_revin"].get("speed_tier", ""))


if __name__ == "__main__":
    unittest.main()
