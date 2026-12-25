"""Unit and multi-generation simulated-evolution tests for autonomous Model-as-Tool co-evolution.

Covers:
1. Read-only ``trainer_source.py`` archiving, SHA-256 verification, cache invalidation on tamper,
   non-execution during inference, and portable bundle/import round-tripping in ``ArtifactStore``.
2. ``parent_artifact_digest`` + ``optimization_note`` lineage tracking across custom & built-in trainers.
3. ``evolver_model_train_failed`` ledger event emission, folding, budget refund, and failure memory
   rendering in ``evidence/model_artifacts.md`` (without firing on validation errors or cancellation).
4. Materialization of verified prior custom trainer scripts into ``evidence/trainers/g<gen>_<name>_<digest8>.py``
   with strict anti-leakage filtering (no holdout-task or tampered scripts).
5. Standardized ``metrics.json`` diagnostics, key ``config`` hyperparameters, lineage, trainer script path,
   and cross-referenced downstream adoption/rejection/ablation status (``adopted`` / ``tested_rejected`` / ``unused``)
   in ``evidence/model_artifacts.md``.
6. Multi-generation closed-loop simulated evolution (Gen 1 train + fail + reject -> Gen 2 inspect materialized
   script + optimize with parent lineage + adopt -> Gen 3 verify full evidence & portable bundle).
7. Autonomous 3-step co-evolution prompt calibration across ``evolver.md``, ``evolver.py``, and ``pareto.py``.
"""

from __future__ import annotations

import json
import os
import stat
import sys
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from ecogym.episodes import sandbox as sbx
from ecogym.episodes.judge import Limits
from ecogym.episodes.mcp import ToolError
from ecogym.episodes.models import (
    TRAINER_SOURCE_FILENAME,
    ArtifactError,
    ArtifactStore,
    ModelBroker,
    ModelCache,
    ModelToolsConfig,
    ModelToolsContext,
    bundle_harness_with_artifacts,
    import_harness_bundle,
)
from ecogym.episodes.runner import Cancelled
from ecogym.evolution.evidence import model_artifacts_summary, write_evidence
from ecogym.evolution.evolver import EvolverSettings, EvolverTools, brief, run_evolver
from ecogym.evolution.fold import EVENT_KINDS, fold
from ecogym.evolution.pareto import operator_schedule_section
from ecogym.harness import Harness
from ecogym.harness import store as store_harness
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.task.suite import SuiteGates

from .helpers import synthetic_bench, synthetic_frame

try:
    RUNTIME = sbx.discover_runtime()
except (sbx.SandboxUnavailable, OSError):
    RUNTIME = sbx.Runtime(
        python=Path(sys.executable),
        python_roots=tuple(dict.fromkeys([Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()])),
        node_root=None,
        dsh=None,
        links=tuple(dict.fromkeys(sbx.symlinks(Path(sys.executable)))),
    )


def _make_harness_dir(root: Path, *, name: str, artifact_digest: str | None = None) -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "test {name}"\n[agent]\nmodel = "deepseek-chat"\n',
        encoding="utf-8",
    )
    (root / "instructions.md").write_text("# Test instructions\n", encoding="utf-8")
    tpl = root / "template"
    tpl.mkdir(exist_ok=True)
    if artifact_digest:
        (tpl / "model_tools.json").write_text(
            json.dumps(
                {
                    "schema": "ecogym.model-tools/1",
                    "artifacts": [{"alias": "prior_tool", "digest": artifact_digest, "kind": "custom_prior"}],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (tpl / "predictor.py").write_text(
            "import ecogym_models\n"
            f'ARTIFACT_ID = "{artifact_digest}"\n'
            "class Predictor:\n"
            "    def __init__(self, spec): self.spec = spec\n"
            "    def fit(self, history): pass\n"
            "    def forecast(self, history):\n"
            "        _ = ecogym_models.load_artifact_tensors(ARTIFACT_ID)\n"
            "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
            encoding="utf-8",
        )
    else:
        (tpl / "predictor.py").write_text(
            "class Predictor:\n"
            "    def __init__(self, spec): self.spec = spec\n"
            "    def fit(self, history): pass\n"
            "    def forecast(self, history):\n"
            "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
            encoding="utf-8",
        )
    return store_harness(Harness.load(root))


class TrainerSourceArtifactStoreTests(unittest.TestCase):
    def test_trainer_source_readonly_sha256_verify_tamper_and_non_weight(self) -> None:
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            root = Path(tmp)
            store = ArtifactStore(root / "arts")
            src_code = "# read-only provenance\nraise RuntimeError('MUST NOT BE EXECUTED DURING INFERENCE')\n"

            # Legacy save without trainer_source keeps read_trainer_source() == None
            legacy = store.save(
                name="legacy_v1",
                kind="tabular_regressor",
                trainer="builtin_ridge_mlp",
                weights={"w": np.ones((2,), dtype=np.float32)},
                train_tasks=["t1"],
            )
            self.assertNotIn("trainer_source_file", legacy)
            self.assertNotIn("parent_artifact_digest", legacy)
            self.assertNotIn("optimization_note", legacy)
            self.assertIsNone(store.read_trainer_source(legacy["digest"], require_prefix_stage=True))

            # Save with trainer_source + parent lineage + optimization_note
            child = store.save(
                name="custom_v2",
                kind="custom_prior",
                trainer="custom:train_v2.py",
                weights={"w": np.array([1.0, 2.0], dtype=np.float32)},
                train_tasks=["t1"],
                trainer_source=src_code,
                parent_artifact_digest=legacy["digest"],
                optimization_note="switched to Huber loss and added l2=1e-2",
            )
            dig = child["digest"]
            self.assertEqual(child["trainer_source_file"], TRAINER_SOURCE_FILENAME)
            self.assertTrue(child["trainer_source_sha256"])
            self.assertEqual(child["parent_artifact_digest"], legacy["digest"])
            self.assertEqual(child["optimization_note"], "switched to Huber loss and added l2=1e-2")

            # trainer_source.py is written read-only (0o444, no write/exec bits)
            ts_path = store.artifact_dir(dig) / TRAINER_SOURCE_FILENAME
            self.assertTrue(ts_path.is_file())
            self.assertEqual(stat.S_IMODE(ts_path.stat().st_mode), 0o444)
            self.assertEqual(store.read_trainer_source(dig, allowed_tasks=["t1"], require_prefix_stage=True), src_code)

            # load_tensors refuses trainer_source.py (strictly non-weight metadata)
            with self.assertRaises(ArtifactError):
                store.load_tensors(dig, filename=TRAINER_SOURCE_FILENAME)

            # extra_files cannot collide with trainer_source.py
            with self.assertRaises(ArtifactError):
                store.save(
                    name="collide",
                    kind="custom_prior",
                    trainer="custom:x.py",
                    weights={"w": np.ones((2,), dtype=np.float32)},
                    extra_files={TRAINER_SOURCE_FILENAME: b"print(1)\n"},
                    train_tasks=["t1"],
                )

            # Invalid UTF-8 trainer_source and invalid parent_artifact_digest are rejected
            with self.assertRaises(ArtifactError):
                store.save(
                    name="bad_utf8",
                    kind="custom_prior",
                    trainer="custom:x.py",
                    weights={"w": np.ones((2,), dtype=np.float32)},
                    trainer_source=b"\xff\xfe\x00\x01",
                    train_tasks=["t1"],
                )
            with self.assertRaises(ArtifactError):
                store.save(
                    name="bad_parent",
                    kind="custom_prior",
                    trainer="custom:x.py",
                    weights={"w": np.ones((2,), dtype=np.float32)},
                    parent_artifact_digest="not-a-valid-hex!",
                    train_tasks=["t1"],
                )

            # Warm verify cache, then tamper with trainer_source.py -> MUST immediately fail verify()!
            self.assertTrue(store.verify(dig, require_prefix_stage=True)["ok"])
            self.assertTrue(store.verify(dig, require_prefix_stage=True)["ok"])
            os.chmod(ts_path, 0o644)
            ts_path.write_text(src_code + "# tampered\n", encoding="utf-8")
            with self.assertRaisesRegex(ArtifactError, "trainer_source.py SHA-256 mismatch"):
                store.verify(dig, require_prefix_stage=True)

    def test_bundle_import_preserves_trainer_source_lineage_and_rejects_tampered_bundle(self) -> None:
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            root = Path(tmp)
            arts = ArtifactStore(root / "arts_src")
            src_code = "# custom trainer source v1\nALPHA = 0.05\n"
            parent_dig = "a" * 64
            saved = arts.save(
                name="bundle_custom_v2",
                kind="custom_prior",
                trainer="custom:train_v2.py",
                weights={"w": np.array([[1.0, 2.0]], dtype=np.float32)},
                train_tasks=["t1"],
                trainer_source=src_code,
                parent_artifact_digest=parent_dig,
                optimization_note="tuned shrinkage alpha=0.05",
            )
            dig = saved["digest"]
            harness = _make_harness_dir(root / "h_bundle", name="h_bundle", artifact_digest=dig)
            bundle_path = root / "portable.tar.gz"
            bundle_harness_with_artifacts(harness.digest, bundle_path, store=arts)

            # Bundle contains artifacts/<dig>/trainer_source.py
            with tarfile.open(bundle_path, "r:gz") as tf:
                names = set(tf.getnames())
            self.assertIn(f"artifacts/{dig}/{TRAINER_SOURCE_FILENAME}", names)

            # Clean import into fresh store preserves exact digest, read-only 0o444 trainer_source.py, and lineage
            arts_dst = ArtifactStore(root / "arts_dst")
            imp = import_harness_bundle(bundle_path, store=arts_dst)
            self.assertEqual(imp["artifacts_imported"], [dig])
            loaded_m = arts_dst.get(dig)
            assert loaded_m is not None
            self.assertEqual(loaded_m["parent_artifact_digest"], parent_dig)
            self.assertEqual(loaded_m["optimization_note"], "tuned shrinkage alpha=0.05")
            self.assertEqual(arts_dst.read_trainer_source(dig, require_prefix_stage=True), src_code)
            dst_ts = arts_dst.artifact_dir(dig) / TRAINER_SOURCE_FILENAME
            self.assertEqual(stat.S_IMODE(dst_ts.stat().st_mode), 0o444)

            # Tampering with trainer_source.py inside the tarball fails import_harness_bundle
            tampered_bundle = root / "tampered.tar.gz"
            with tarfile.open(bundle_path, "r:gz") as src_tf, tarfile.open(tampered_bundle, "w:gz") as dst_tf:
                for member in src_tf.getmembers():
                    data = src_tf.extractfile(member).read() if member.isfile() else b""
                    if member.name.endswith(TRAINER_SOURCE_FILENAME):
                        data = b"# tampered in transit\n"
                        member.size = len(data)
                    import io

                    dst_tf.addfile(member, io.BytesIO(data) if member.isfile() else None)
            with self.assertRaisesRegex(ArtifactError, "trainer_source.py SHA-256 mismatch"):
                import_harness_bundle(tampered_bundle, store=ArtifactStore(root / "arts_bad"))

    def test_inference_never_executes_archived_trainer_source(self) -> None:
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            root = Path(tmp)
            arts = ArtifactStore(root / "arts")
            cache = ModelCache(root / "cache")
            broker = ModelBroker(device="cpu", cache=cache, artifacts=arts, python_executable=sys.executable)
            try:
                rng = np.random.default_rng(11)
                x = rng.normal(size=(30, 3))
                y = x[:, 0] * 1.5 - 0.5 * x[:, 1]
                art = broker.train_standalone(
                    name="infer_safe_art",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data={"X_train": x, "y_train": y},
                    train_tasks=["t1"],
                    parent_artifact_digest="b" * 64,
                    optimization_note="ridge baseline with lineage",
                )
                self.assertEqual(art["parent_artifact_digest"], "b" * 64)
                self.assertEqual(art["optimization_note"], "ridge baseline with lineage")

                # Re-save same weights with a toxic trainer_source.py that would crash if ever executed
                wpath = arts.weights_path(art["digest"])
                with_src = arts.save(
                    name="infer_safe_with_src",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    weights=wpath,
                    weights_filename=wpath.name,
                    config=art.get("config") or {},
                    train_tasks=["t1"],
                    trainer_source="import sys\nsys.exit(99)\n",
                )
                pred, _ = broker.predict_artifact(with_src["digest"], x[:2])
                self.assertEqual(pred.shape, (2,))
            finally:
                broker.close()


class MultiGenAutonomousTrainingClosedLoopTests(unittest.TestCase):
    def test_end_to_end_multi_generation_autonomous_training_optimization_and_ablation(self) -> None:
        if not sbx.available():
            self.skipTest("no sandbox backend available")
        bench = synthetic_bench(frame=synthetic_frame(days=20))
        task_id = bench.task.id
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            root = Path(tmp)
            arts = ArtifactStore(root / "arts")
            ledger_path = root / "ledger.sqlite3"
            run_id = "evo:autoloop"
            seed_h = _make_harness_dir(root / "seed_h", name="seed")

            # Seed ledger with evolve_started + round 1 started
            with Ledger(ledger_path) as db:
                db.append(
                    run_id,
                    "evolve_started",
                    {
                        "config": {"model_tools_enabled": True, "generations": 3},
                        "suite": {"id": "syn", "train": [task_id], "digest": "s"},
                        "seed": {"digest": seed_h.digest, "behavior": seed_h.digest, "name": "seed"},
                    },
                )
                db.append(run_id, "round_started", {"generation": 1, "incumbent": seed_h.digest})

            # Also save an unrelated holdout artifact to verify anti-leakage firewall in evidence/trainers/
            holdout_art = arts.save(
                name="holdout_secret",
                kind="custom_prior",
                trainer="custom:secret.py",
                weights={"w": np.ones((2,), dtype=np.float32)},
                train_tasks=["holdout:never_expose"],
                trainer_source="# HOLDOUT SECRET MUST NOT BE MATERIALIZED\n",
            )

            # ---- GENERATION 1: Train custom v1, record a failed attempt + timeout, test & reject in g1b ----
            ctx1 = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_training_enabled=True,
                    model_max_trains_per_gen=3,
                    model_train_seconds=30.0,
                ),
                run_id=run_id,
                generation=1,
                artifacts=arts,
                allowed_train_tasks=(task_id,),
            )

            def _emit_to_ledger(kind: str, body: dict) -> None:
                with Ledger(ledger_path) as db:
                    db.append(run_id, kind, body)

            g1_root = root / "g1"
            (g1_root / "work").mkdir(parents=True)
            tools1 = EvolverTools(
                root=g1_root,
                incumbent=seed_h,
                names=("a", "b"),
                tag="g1",
                smoke=bench,
                others=(),
                runtime=RUNTIME,
                limits=Limits(),
                forbidden=("forbidden_task_term",),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=_emit_to_ledger,
                generation=1,
                model_context=ctx1,
            )

            # Pre-flight validation error MUST NOT emit evolver_model_train_failed or burn budget
            with self.assertRaises(ToolError):
                tools1.train_standalone_model(
                    "bad_parent_ref", "custom_prior", "missing.py", parent_artifact_digest="short"
                )
            self.assertEqual(ctx1.train_budget_remaining, 3)

            script_v1 = (
                "import argparse, json\n"
                "from pathlib import Path\n"
                "import numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir', required=True)\n"
                "ap.add_argument('--output-dir', required=True)\n"
                "ap.add_argument('--config', required=True)\n"
                "args = ap.parse_args()\n"
                "cfg = json.loads(Path(args.config).read_text())\n"
                "l2 = float(cfg.get('config', {}).get('l2', 0.0))\n"
                "np.savez(Path(args.output_dir) / 'weights.npz', w=np.array([1.0 / (1.0 + l2)], dtype=np.float32))\n"
                "diag = {\n"
                "    'train_loss': 0.215,\n"
                "    'val_loss': 0.340,\n"
                "    'best_epoch': 12,\n"
                "    'early_stopped': True,\n"
                "    'per_target_rmse': {'target_a': 0.31, 'target_b': 0.37},\n"
                "}\n"
                "(Path(args.output_dir) / 'metrics.json').write_text(json.dumps(diag))\n"
            )
            (g1_root / "work" / "train_v1.py").write_text(script_v1, encoding="utf-8")
            res1 = tools1.train_standalone_model(
                "resid_prior_v1",
                "custom_prior",
                "train_v1.py",
                config={"lr": 0.01, "l2": 0.0, "epochs": 20},
                optimization_note="initial custom residual prior without regularization",
            )
            self.assertTrue(res1["ok"])
            dig1 = res1["artifact_digest"]
            self.assertEqual(ctx1.train_budget_remaining, 2)

            # Failing script emits evolver_model_train_failed AND refunds budget
            (g1_root / "work" / "train_fail.py").write_text(
                "import sys\nsys.stderr.write('ValueError: nan gradient explosion\\n')\nsys.exit(1)\n",
                encoding="utf-8",
            )
            with self.assertRaises(ToolError):
                tools1.train_standalone_model(
                    "diverged_v1",
                    "custom_prior",
                    "train_fail.py",
                    parent_artifact_digest=dig1[:12],
                    optimization_note="aggressive lr=1.0 without grad clip",
                )
            self.assertEqual(ctx1.train_budget_remaining, 2)

            # Timed-out script emits evolver_model_train_failed with timed_out=True AND refunds budget
            ctx1.config = ModelToolsConfig(
                model_tools_enabled=True,
                model_training_enabled=True,
                model_max_trains_per_gen=3,
                model_train_seconds=1.2,
            )
            (g1_root / "work" / "train_slow.py").write_text("import time\ntime.sleep(10)\n", encoding="utf-8")
            with self.assertRaisesRegex(ToolError, "timed out"):
                tools1.train_standalone_model("slow_v1", "custom_prior", "train_slow.py")
            self.assertEqual(ctx1.train_budget_remaining, 2)

            # Cancellation must NOT emit evolver_model_train_failed
            cancel_ev = threading.Event()
            tools1.cancel = cancel_ev
            tools1._judge_cancel = cancel_ev
            ctx1.config = ModelToolsConfig(
                model_tools_enabled=True,
                model_training_enabled=True,
                model_max_trains_per_gen=3,
                model_train_seconds=30.0,
            )
            threading.Timer(0.2, cancel_ev.set).start()
            with self.assertRaises(Cancelled):
                tools1.train_standalone_model("cancelled_v1", "custom_prior", "train_slow.py")
            self.assertEqual(ctx1.train_budget_remaining, 2)

            # Record Round 1 candidate g1b referencing dig1 -> tested & NOT adopted (delta -0.0040)
            h_g1b = _make_harness_dir(root / "h_g1b", name="g1b", artifact_digest=dig1)
            with Ledger(ledger_path) as db:
                db.append(
                    run_id,
                    "candidate_proposed",
                    {
                        "generation": 1,
                        "name": "b",
                        "digest": h_g1b.digest,
                        "parent": seed_h.digest,
                        "summary": "integrate resid_prior_v1",
                        "artifact_digests": [dig1],
                        "changes": [],
                    },
                )
                db.append(
                    run_id,
                    "candidate_compared",
                    {
                        "generation": 1,
                        "name": "b",
                        "decision": {
                            "adopted": False,
                            "delta": -0.0040,
                            "interval": [-0.012, 0.004],
                            "reason": "below min_delta",
                            "tasks": [{"task": task_id, "delta": -0.0040}],
                        },
                    },
                )
                db.append(
                    run_id,
                    "round_finished",
                    {"generation": 1, "incumbent": seed_h.digest, "outcome": "kept_incumbent"},
                )

            # ---- GENERATION 2: Materialize evidence/trainers/, read v1 script, optimize -> v2, adopt g2a ----
            with Ledger(ledger_path) as db:
                view_g2 = fold(db.events(run_id))
                # fold() recorded 1 artifact & 2 failures (diverged_v1, slow_v1; not cancelled/validation)
                self.assertIn("evolver_model_train_failed", EVENT_KINDS)
                self.assertEqual(len(view_g2["model_artifacts"]), 1)
                self.assertEqual(len(view_g2["model_train_failures"]), 2)
                self.assertEqual([f["name"] for f in view_g2["model_train_failures"]], ["diverged_v1", "slow_v1"])
                self.assertFalse(view_g2["model_train_failures"][0]["timed_out"])
                self.assertTrue(view_g2["model_train_failures"][1]["timed_out"])
                self.assertEqual(view_g2["model_train_failures"][0]["parent_artifact_digest"], dig1)

                # Inject holdout_art into view_g2 copy ONLY to verify anti-leakage blocks its trainer script!
                view_g2_with_foreign = {
                    **view_g2,
                    "model_artifacts": [
                        *view_g2["model_artifacts"],
                        {
                            "generation": 1,
                            "name": "holdout_secret",
                            "kind": "custom_prior",
                            "trainer": "custom:secret.py",
                            "artifact_digest": holdout_art["digest"],
                            "train_tasks": ["holdout:never_expose"],
                        },
                    ],
                }
                ev2_dir = root / "ev_g2"
                ev2_meta = write_evidence(
                    ev2_dir,
                    ledger=db,
                    view=view_g2_with_foreign,
                    tasks=[task_id],
                    names={seed_h.digest: "seed", h_g1b.digest: "g1b"},
                    archived={"g1b": h_g1b},
                    incumbent=seed_h,
                    artifact_store=arts,
                )

            self.assertTrue(ev2_meta.get("model_artifacts"))
            self.assertEqual(ev2_meta.get("model_trainers"), 1)
            expected_trainer_rel = f"evidence/trainers/g1_resid_prior_v1_{dig1[:8]}.py"
            materialized_v1 = ev2_dir / "trainers" / f"g1_resid_prior_v1_{dig1[:8]}.py"
            self.assertTrue(materialized_v1.is_file())
            self.assertEqual(materialized_v1.read_text(encoding="utf-8"), script_v1)
            # Holdout artifact trainer MUST NOT be materialized!
            self.assertEqual(list((ev2_dir / "trainers").iterdir()), [materialized_v1])

            md_g2 = (ev2_dir / "model_artifacts.md").read_text(encoding="utf-8")
            # Diagnostics, hyperparameters, materialized path, downstream rejected status, and failure memory
            self.assertIn("`resid_prior_v1`", md_g2)
            self.assertIn("`tested_rejected`", md_g2)
            self.assertIn("`g1b`", md_g2)
            self.assertIn("-0.0040", md_g2)
            self.assertIn("train_loss=0.215", md_g2)
            self.assertIn("val_loss=0.34", md_g2)
            self.assertIn("best_epoch=12", md_g2)
            self.assertIn("early_stopped=true", md_g2)
            self.assertIn("`per_target_rmse`={target_a:0.31, target_b:0.37}", md_g2)
            self.assertIn("`lr=0.01`", md_g2)
            self.assertIn(expected_trainer_rel, md_g2)
            self.assertIn("## 近期失败/超时训练记录（避坑记忆）", md_g2)
            self.assertIn("`diverged_v1`", md_g2)
            self.assertIn("nan gradient explosion", md_g2)
            self.assertIn("`slow_v1`", md_g2)
            self.assertIn("⏱ 超时", md_g2)

            # Gen-2 Evolver reads materialized_v1, iterates to v2 with l2=0.25 and parent_artifact_digest=dig1[:12]
            with Ledger(ledger_path) as db:
                db.append(run_id, "round_started", {"generation": 2, "incumbent": seed_h.digest})

            ctx2 = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_training_enabled=True,
                    model_max_trains_per_gen=3,
                    model_train_seconds=30.0,
                ),
                run_id=run_id,
                generation=2,
                artifacts=arts,
                allowed_train_tasks=(task_id,),
            )
            g2_root = root / "g2"
            (g2_root / "work").mkdir(parents=True)
            tools2 = EvolverTools(
                root=g2_root,
                incumbent=seed_h,
                names=("a", "b"),
                tag="g2",
                smoke=bench,
                others=(),
                runtime=RUNTIME,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=_emit_to_ledger,
                generation=2,
                model_context=ctx2,
            )
            prior_code = materialized_v1.read_text(encoding="utf-8")
            script_v2 = prior_code.replace("'val_loss': 0.340", "'val_loss': 0.190").replace(
                "'target_b': 0.37", "'target_b': 0.21"
            )
            (g2_root / "work" / "train_v2.py").write_text(script_v2, encoding="utf-8")
            res2 = tools2.train_standalone_model(
                "resid_prior_v2",
                "custom_prior",
                "train_v2.py",
                config={"lr": 0.005, "l2": 0.25, "epochs": 25},
                parent_artifact_digest=dig1[:12],
                optimization_note="added l2=0.25 regularization and halved lr based on g1 val_loss",
            )
            self.assertTrue(res2["ok"])
            dig2 = res2["artifact_digest"]
            self.assertEqual(res2["manifest"]["parent_artifact_digest"], dig1)
            self.assertEqual(
                res2["manifest"]["optimization_note"],
                "added l2=0.25 regularization and halved lr based on g1 val_loss",
            )
            # list_model_tools surfaces lineage & has_trainer_source
            listed2 = tools2.list_model_tools()
            by_d = {a["digest"]: a for a in listed2["artifacts"]}
            self.assertEqual(by_d[dig2]["parent_artifact_digest"], dig1)
            self.assertTrue(by_d[dig2]["has_trainer_source"])

            # Record Round 2: g2a integrates dig2 -> adopted (+0.0280); g2b drops dig1 (ablation) -> not_adopted
            h_g2a = _make_harness_dir(root / "h_g2a", name="g2a", artifact_digest=dig2)
            h_g2b_ablation = _make_harness_dir(root / "h_g2b", name="g2b", artifact_digest=None)
            with Ledger(ledger_path) as db:
                db.append(
                    run_id,
                    "candidate_proposed",
                    {
                        "generation": 2,
                        "name": "a",
                        "digest": h_g2a.digest,
                        "parent": seed_h.digest,
                        "summary": "adopt resid_prior_v2 after ablation",
                        "artifact_digests": [dig2],
                        "changes": [],
                    },
                )
                db.append(
                    run_id,
                    "candidate_proposed",
                    {
                        "generation": 2,
                        "name": "b",
                        "digest": h_g2b_ablation.digest,
                        "parent": seed_h.digest,
                        "summary": "ablation dropping prior artifact",
                        "changes": [
                            {
                                "path": "template/model_tools.json",
                                "status": "modified",
                                "added": 1,
                                "removed": 1,
                                "patch": f'-  "digest": "{dig1}"\n+  "artifacts": []\n',
                            }
                        ],
                    },
                )
                db.append(
                    run_id,
                    "candidate_compared",
                    {
                        "generation": 2,
                        "name": "a",
                        "decision": {
                            "adopted": True,
                            "delta": 0.0280,
                            "interval": [0.015, 0.041],
                            "reason": "adopted",
                            "tasks": [{"task": task_id, "delta": 0.0280}],
                        },
                    },
                )
                db.append(
                    run_id,
                    "candidate_compared",
                    {
                        "generation": 2,
                        "name": "b",
                        "decision": {
                            "adopted": False,
                            "delta": 0.0010,
                            "interval": [-0.005, 0.007],
                            "reason": "below min_delta",
                            "tasks": [{"task": task_id, "delta": 0.0010}],
                        },
                    },
                )
                db.append(
                    run_id,
                    "harness_adopted",
                    {"generation": 2, "name": "a", "digest": h_g2a.digest, "delta": 0.0280},
                )
                db.append(
                    run_id,
                    "round_finished",
                    {"generation": 2, "incumbent": h_g2a.digest, "adopted": "a", "outcome": "adopted"},
                )

            # ---- GENERATION 3: Verify evidence/model_artifacts.md & evidence/trainers/ reflect full closed loop ----
            with Ledger(ledger_path) as db:
                view_g3 = fold(db.events(run_id))
                ev3_dir = root / "ev_g3"
                ev3_meta = write_evidence(
                    ev3_dir,
                    ledger=db,
                    view=view_g3,
                    tasks=[task_id],
                    names={
                        seed_h.digest: "seed",
                        h_g1b.digest: "g1b",
                        h_g2a.digest: "g2a",
                        h_g2b_ablation.digest: "g2b",
                    },
                    archived={"g1b": h_g1b, "g2a": h_g2a, "g2b": h_g2b_ablation},
                    incumbent=h_g2a,
                    artifact_store=arts,
                )

            self.assertEqual(ev3_meta.get("model_trainers"), 2)
            self.assertTrue((ev3_dir / "trainers" / f"g1_resid_prior_v1_{dig1[:8]}.py").is_file())
            self.assertTrue((ev3_dir / "trainers" / f"g2_resid_prior_v2_{dig2[:8]}.py").is_file())

            md_g3 = (ev3_dir / "model_artifacts.md").read_text(encoding="utf-8")
            # v1 stayed tested_rejected and MUST NOT falsely claim g2b (which only had a '-' line) referenced it!
            self.assertNotIn("`g2b`", md_g3)
            self.assertIn(f"父制品 = `{dig1[:16]}` (`resid_prior_v1`)", md_g3)
            self.assertIn("added l2=0.25 regularization and halved lr based on g1 val_loss", md_g3)
            self.assertIn(f"evidence/trainers/g2_resid_prior_v2_{dig2[:8]}.py", md_g3)
            self.assertIn("`adopted`", md_g3)
            self.assertIn("当前在任使用中", md_g3)
            self.assertIn("+0.0280", md_g3)
            self.assertIn("val_loss=0.19", md_g3)

            # Unused artifact status check + failures-only rendering check
            md_unused = model_artifacts_summary(
                {
                    "model_artifacts": [
                        {
                            "generation": 3,
                            "name": "brand_new_v3",
                            "kind": "tabular_regressor",
                            "trainer": "lightgbm",
                            "artifact_digest": "c" * 64,
                            "train_tasks": [task_id],
                            "config": {"num_leaves": 31, "lr": 0.05},
                            "metrics": {"status": "ok", "calibration_pre_mean": 0.11, "calibration_uq_mean": 0.14},
                        }
                    ],
                    "rounds": [],
                }
            )
            self.assertIn("`unused`", md_unused)
            self.assertIn("尚无候选模板引用", md_unused)

            md_failures_only = model_artifacts_summary(
                {
                    "model_artifacts": [],
                    "model_train_failures": [
                        {
                            "generation": 1,
                            "name": "oom_try",
                            "kind": "sequence_forecaster",
                            "trainer": "custom:huge.py",
                            "error": "RuntimeError: CUDA out of memory",
                            "timed_out": False,
                            "seconds": 4.2,
                        }
                    ],
                }
            )
            self.assertIn("## 近期失败/超时训练记录（避坑记忆）", md_failures_only)
            self.assertIn("CUDA out of memory", md_failures_only)


class AutonomousCoEvolutionPromptCalibrationTests(unittest.TestCase):
    def test_prompts_and_mcp_schema_spell_out_autonomous_3_step_loop_without_forcing(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=20))
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            root = Path(tmp)
            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    model_training_enabled=True,
                ),
                artifacts=ArtifactStore(root / "arts"),
            )
            h_seed = store_harness(Harness.load(Path("src/ecogym/harness/seed")))
            suite = SimpleNamespace(
                id="syn", train=[bench.task.id], digest="s",
                gates=SuiteGates(), tasks=lambda _: [bench.task],
            )

            # 1. MCP schema includes parent_artifact_digest and optimization_note
            tools = EvolverTools(
                root=root, incumbent=h_seed, names=("a", "b"), tag="p", smoke=bench, others=(),
                runtime=RUNTIME, limits=Limits(), forbidden=(), deadline=clock.now() + 600.0,
                usage=lambda: {}, event=lambda *a: None, generation=1, model_context=ctx,
            )
            schema_props = {t.name: t for t in tools.catalog()}["train_standalone_model"].schema["properties"]
            self.assertIn("parent_artifact_digest", schema_props)
            self.assertIn("optimization_note", schema_props)

            # 2. evolver.md encodes the concise V31 autonomous Mode B workflow cleanly
            evolver_md = Path("src/ecogym/evolution/evolver.md").read_text(encoding="utf-8")
            for needle in (
                "不强行每代训练",
                "evidence/trainers/",
                "screen_templates",
                "template/model_tools.json",
                "ecotk.models",
            ):
                self.assertIn(needle, evolver_md)

            # 3. brief() in Mode B vs Mode A (V31 Pillar 4 concise Mode B contract)
            brief_b = brief(
                generation=2, suite=suite, tasks=[bench.task], benches={bench.task.id: bench},
                names=("a", "b"), repeats=1, episode_minutes=5, episode_tokens=5000, model="deepseek-chat",
                incumbent=h_seed, limits=Limits(), forbidden=(), minutes=10, tokens=10000,
                deadline=clock.now() + 600.0, model_context=ctx, has_model_artifacts=True, has_model_trainers=True,
            )
            for needle in (
                "train_standalone_model",
                "parent_artifact_digest",
                "evidence/model_artifacts.md",
                "screen_templates",
                "template/model_tools.json",
            ):
                self.assertIn(needle, brief_b)

            brief_a = brief(
                generation=2, suite=suite, tasks=[bench.task], benches={bench.task.id: bench},
                names=("a", "b"), repeats=1, episode_minutes=5, episode_tokens=5000, model="deepseek-chat",
                incumbent=h_seed, limits=Limits(), forbidden=(), minutes=10, tokens=10000,
                deadline=clock.now() + 600.0, model_context=None, has_model_artifacts=False,
            )
            self.assertNotIn("train_standalone_model", brief_a)
            self.assertNotIn("evidence/trainers/", brief_a)

            # 4. pareto operator_schedule_section in Mode B calibrates autonomous decision + ablation
            sched_b = operator_schedule_section(
                ["a", "b", "c"], generation=1, is_seed_start=True, mode_b=True, mode_b_training=True
            )
            self.assertIn("绝不强行炼丹", sched_b)
            self.assertIn("evidence/trainers/", sched_b)
            self.assertIn("parent_artifact_digest", sched_b)
            self.assertIn("screen_templates", sched_b)

            # 5. run_evolver registers evolver_model_train_failed in Events allowlist & writes AGENTS.md
            captured: dict[str, object] = {}

            def _cap_run_agent(*, root: Path, prompt: str, tools, **kwargs):
                captured["agents_md"] = (root / "work" / "AGENTS.md").read_text(encoding="utf-8")
                captured["prompt"] = prompt
                # Trigger a real failing custom script through run_evolver's real Events() -> SQLite Ledger!
                (root / "work" / "boom_train.py").write_text("import sys; sys.exit(3)\n", encoding="utf-8")
                train_tool = next(t for t in tools if t.name == "train_standalone_model")
                try:
                    train_tool.handler(
                        name="events_err_v1",
                        kind="custom_prior",
                        trainer_or_script="boom_train.py",
                        optimization_note="probe real Events allowlist",
                    )
                except ToolError as exc:
                    captured["train_err"] = str(exc)
                return SimpleNamespace(status="finished", activity={}, to_dict=lambda: {"status": "finished"})

            view = {
                "run_id": "evo:p", "seed": {"digest": h_seed.digest, "name": "seed"},
                "incumbent": h_seed.digest,
                "config": {"model_tools_enabled": True}, "suite": {"train": [bench.task.id]},
                "rounds": [], "notes": [], "adoptions": [],
            }
            ledger_p = root / "l.sqlite3"
            with Ledger(ledger_p) as db:
                db.append(
                    "evo:p",
                    "evolve_started",
                    {
                        "config": {"model_tools_enabled": True, "generations": 1},
                        "suite": {"id": "syn", "train": [bench.task.id], "digest": "s"},
                        "seed": {"digest": h_seed.digest, "behavior": h_seed.digest, "name": "seed"},
                    },
                )
                db.append("evo:p", "round_started", {"generation": 1, "incumbent": h_seed.digest})
            with (
                mock.patch("ecogym.evolution.evolver.run_agent", side_effect=_cap_run_agent),
                mock.patch(
                    "ecogym.evolution.evolver.make_gateway",
                    return_value=SimpleNamespace(
                        has_deepseek=False, deadline=clock.now() + 600, token_budget=10000,
                        on_call=None, tool_call_timeout_ms=600000, usage=lambda: {},
                    ),
                ),
                mock.patch("ecogym.evolution.evolver._warm_incumbent_evals", return_value=({}, {}, False)),
                mock.patch("ecogym.evolution.evolver.discover_runtime", return_value=RUNTIME),
            ):
                run_evolver(
                    run_id="evo:p", generation=1, incumbent=h_seed, suite=suite,
                    tasks=[bench.task], benches={bench.task.id: bench}, view=view,
                    ledger_path=ledger_p,
                    settings=EvolverSettings(candidates=2, minutes=10, tokens=10000, model="deepseek-chat"),
                    repeats=1, episode_minutes=5, episode_tokens=5000, model="deepseek-chat",
                    limits=Limits(), model_context=ctx,
                )
            self.assertIn("不强行每代训练", str(captured["agents_md"]))
            self.assertIn("evidence/trainers/", str(captured["agents_md"]))
            self.assertIn("train_standalone_model", str(captured["agents_md"]))
            self.assertIn("screen_templates", str(captured["agents_md"]))
            self.assertIn("train_standalone_model", str(captured["prompt"]))
            self.assertIn("exited with code 3", str(captured.get("train_err") or ""))
            with Ledger(ledger_p) as db:
                folded_p = fold(db.events("evo:p"))
            self.assertEqual(len(folded_p["model_train_failures"]), 1)
            self.assertEqual(folded_p["model_train_failures"][0]["name"], "events_err_v1")

    def test_adversarial_edge_cases_ablation_removal_legacy_diff_malformed_manifest_and_prefix_oracle(self) -> None:
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            root = Path(tmp)
            arts = ArtifactStore(root / "arts")
            # 1. Tampered manifest with invalid trainer_source_file or missing sha256 fails verify()
            art = arts.save(
                name="edge_v1",
                kind="custom_prior",
                trainer="custom:t.py",
                weights={"w": np.ones((2,), dtype=np.float32)},
                train_tasks=["t1"],
                trainer_source="# ok\n",
            )
            dig = art["digest"]
            m_path = arts.artifact_dir(dig) / "manifest.json"
            m_orig = json.loads(m_path.read_text(encoding="utf-8"))
            m_bad_pair = dict(m_orig)
            m_bad_pair.pop("trainer_source_sha256")
            m_path.write_text(json.dumps(m_bad_pair), encoding="utf-8")
            with self.assertRaisesRegex(ArtifactError, "both trainer_source_file and trainer_source_sha256"):
                arts.verify(dig, require_prefix_stage=True)

            m_bad_name = dict(m_orig)
            m_bad_name["trainer_source_file"] = "../escape.py"
            m_path.write_text(json.dumps(m_bad_name), encoding="utf-8")
            with self.assertRaisesRegex(ArtifactError, "invalid trainer_source_file"):
                arts.verify(dig, require_prefix_stage=True)
            # Restore valid manifest
            m_path.write_text(json.dumps(m_orig), encoding="utf-8")
            self.assertTrue(arts.verify(dig, require_prefix_stage=True)["ok"])

            # 2. Bundle missing trainer_source.py when manifest claims it fails import_harness_bundle
            h_with = _make_harness_dir(root / "h_with", name="h_with", artifact_digest=dig)
            h_without = _make_harness_dir(root / "h_without", name="h_without", artifact_digest=None)
            bundle_ok = root / "ok.tar.gz"
            bundle_harness_with_artifacts(h_with.digest, bundle_ok, store=arts)
            bundle_missing = root / "missing_ts.tar.gz"
            with tarfile.open(bundle_ok, "r:gz") as src_tf, tarfile.open(bundle_missing, "w:gz") as dst_tf:
                for member in src_tf.getmembers():
                    if member.name.endswith(TRAINER_SOURCE_FILENAME):
                        continue
                    data_f = src_tf.extractfile(member) if member.isfile() else None
                    dst_tf.addfile(member, data_f)
            with self.assertRaisesRegex(ArtifactError, "missing trainer_source.py"):
                import_harness_bundle(bundle_missing, store=ArtifactStore(root / "arts_imp_bad"))

            # 3. Adopted in Gen 1, then dropped by Gen 2 incumbent -> adopted [当前在任已移除], g2a not credited;
            #    plus legacy diff fallback (+) matches prefix, and NaN/Inf metrics do not crash formatting
            legacy_dig = "d" * 64
            view_edge = {
                "incumbent": h_without.digest,
                "adoptions": [
                    {"generation": 1, "name": "a", "digest": h_with.digest, "delta": 0.021},
                    {"generation": 2, "name": "a", "digest": h_without.digest, "delta": 0.015},
                ],
                "model_artifacts": [
                    {
                        "generation": 1,
                        "name": "dropped_later_v1",
                        "kind": "custom_prior",
                        "trainer": "custom:t.py",
                        "artifact_digest": dig,
                        "train_tasks": ["t1"],
                        "metrics": {
                            "status": "ready",
                            "train_loss": float("nan"),
                            "val_loss": float("inf"),
                            "best_epoch": 7,
                            "per_target_rmse": {"y1": 0.25, "y2": float("nan")},
                        },
                    },
                    {
                        "generation": 1,
                        "name": "legacy_diff_art",
                        "kind": "tabular_regressor",
                        "trainer": "lightgbm",
                        "artifact_digest": legacy_dig,
                        "train_tasks": ["t1"],
                    },
                ],
                "rounds": [
                    {
                        "generation": 1,
                        "candidates": [
                            {
                                "name": "a",
                                "digest": h_with.digest,
                                "status": "adopted",
                                "decision": {"adopted": True, "delta": 0.021},
                            },
                            {
                                "name": "b",
                                "digest": "legacy_cand_no_disk",
                                "status": "not_adopted",
                                "changes": [
                                    {
                                        "path": "template/model_tools.json",
                                        "status": "modified",
                                        "added": 1,
                                        "removed": 0,
                                        "patch": f'+  "digest": "{legacy_dig[:16]}"\n',
                                    }
                                ],
                                "decision": {"adopted": False, "delta": -0.006},
                            },
                        ],
                    },
                    {
                        "generation": 2,
                        "candidates": [
                            {
                                "name": "a",
                                "digest": h_without.digest,
                                "status": "adopted",
                                "changes": [
                                    {
                                        "path": "template/model_tools.json",
                                        "status": "modified",
                                        "added": 0,
                                        "removed": 1,
                                        "patch": f'-  "digest": "{dig}"\n',
                                    }
                                ],
                                "decision": {"adopted": True, "delta": 0.015},
                            },
                        ],
                    },
                ],
            }
            md_edge = model_artifacts_summary(
                view_edge, harnesses={h_with.digest: h_with, h_without.digest: h_without}
            )
            self.assertIn("当前在任已移除", md_edge)
            self.assertIn("`g1a`(adopted, Δ+0.0210)", md_edge)
            self.assertNotIn("`g2a`", md_edge)
            self.assertIn("`g1b`(not_adopted, Δ-0.0060)", md_edge)
            self.assertIn("best_epoch=7", md_edge)
            self.assertIn("`per_target_rmse`={y1:0.25}", md_edge)

            # 4. Forbidden holdout artifact prefix MUST NOT expand via parent_artifact_digest oracle!
            holdout = arts.save(
                name="holdout_only",
                kind="custom_prior",
                trainer="custom:h.py",
                weights={"w": np.ones((2,), dtype=np.float32)},
                train_tasks=["holdout:secret_task"],
            )
            bench = synthetic_bench(frame=synthetic_frame(days=20))
            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_training_enabled=True,
                    model_max_trains_per_gen=2,
                ),
                artifacts=arts,
                allowed_train_tasks=(bench.task.id,),
                forbidden_tasks=("holdout:secret_task",),
            )
            t_root = root / "oracle_test"
            (t_root / "work").mkdir(parents=True)
            (t_root / "work" / "ok_t.py").write_text(
                "import argparse, pathlib, numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir'); ap.add_argument('--output-dir'); ap.add_argument('--config')\n"
                "a = ap.parse_args()\n"
                "np.savez(pathlib.Path(a.output_dir) / 'weights.npz', w=np.ones(2, dtype=np.float32))\n",
                encoding="utf-8",
            )
            tools = EvolverTools(
                root=t_root, incumbent=h_without, names=("a",), tag="o", smoke=bench, others=(),
                runtime=RUNTIME, limits=Limits(), forbidden=(), deadline=clock.now() + 600.0,
                usage=lambda: {}, event=lambda *a: None, generation=1, model_context=ctx,
            )
            res = tools.train_standalone_model(
                "no_oracle_v1",
                "custom_prior",
                "ok_t.py",
                parent_artifact_digest=holdout["digest"][:12],
            )
            # Prefix was NOT expanded to the 64-char forbidden holdout digest!
            self.assertEqual(res["manifest"]["parent_artifact_digest"], holdout["digest"][:12])
            self.assertNotEqual(res["manifest"]["parent_artifact_digest"], holdout["digest"])

    def test_nan_metrics_predict_artifact_and_preflight_timeout_edge_cases(self) -> None:
        if not sbx.available():
            self.skipTest("no sandbox backend available")
        bench = synthetic_bench(frame=synthetic_frame(days=20))
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            root = Path(tmp)
            arts = ArtifactStore(root / "arts")
            cache = ModelCache(root / "cache")
            broker = ModelBroker(device="cpu", cache=cache, artifacts=arts, python_executable=sys.executable)
            try:
                # 1. NaN/Inf in update_metrics or save() MUST NOT break predict_artifact() (allow_nan=False)
                rng = np.random.default_rng(7)
                x = rng.normal(size=(24, 3))
                y = x[:, 0] * 1.2 - 0.3 * x[:, 1]
                art = broker.train_standalone(
                    name="nan_safe_v1",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data={"X_train": x, "y_train": y},
                    train_tasks=[bench.task.id],
                )
                updated = arts.update_metrics(
                    art["digest"],
                    {"train_loss": float("nan"), "val_loss": float("inf"), "best_epoch": 5},
                )
                self.assertIsNone(updated["metrics"]["train_loss"])
                self.assertIsNone(updated["metrics"]["val_loss"])
                # Even if a legacy manifest on disk has raw NaN, predict_artifact still succeeds!
                m_path = arts.artifact_dir(art["digest"]) / "manifest.json"
                raw_m = json.loads(m_path.read_text(encoding="utf-8"))
                raw_m["metrics"]["legacy_nan"] = float("nan")
                m_path.write_text(json.dumps(raw_m, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                pred, _ = broker.predict_artifact(art["digest"], x[:2])
                self.assertEqual(pred.shape, (2,))
            finally:
                broker.close()

            # 2. Custom script emitting NaN metrics.json + stderr containing 'timed out' on non-timeout exit
            #    + oversized >1 MiB script pre-flight rejection
            h_seed = _make_harness_dir(root / "h_seed", name="seed")
            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_training_enabled=True,
                    model_max_trains_per_gen=3,
                    model_train_seconds=30.0,
                ),
                artifacts=arts,
                allowed_train_tasks=(bench.task.id,),
            )
            events: list[tuple[str, dict]] = []
            t_root = root / "custom_edge"
            (t_root / "work").mkdir(parents=True)
            tools = EvolverTools(
                root=t_root, incumbent=h_seed, names=("a",), tag="ce", smoke=bench, others=(),
                runtime=RUNTIME, limits=Limits(), forbidden=(), deadline=clock.now() + 600.0,
                usage=lambda: {}, event=lambda k, b: events.append((k, b)), generation=1, model_context=ctx,
            )
            # Custom script with NaN in metrics.json -> sanitized to None in manifest.json (strict JSON)
            (t_root / "work" / "nan_metrics.py").write_text(
                "import argparse, json, pathlib, numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir'); ap.add_argument('--output-dir'); ap.add_argument('--config')\n"
                "a = ap.parse_args()\n"
                "np.savez(pathlib.Path(a.output_dir) / 'weights.npz', w=np.ones(2, dtype=np.float32))\n"
                "(pathlib.Path(a.output_dir) / 'metrics.json').write_text("
                "json.dumps({'train_loss': float('nan'), 'val_loss': 0.25}))\n",
                encoding="utf-8",
            )
            res_nan = tools.train_standalone_model("custom_nan_v1", "custom_prior", "nan_metrics.py")
            self.assertIsNone(res_nan["manifest"]["metrics"]["train_loss"])
            self.assertEqual(res_nan["manifest"]["metrics"]["val_loss"], 0.25)
            # Manifest on disk is strict RFC 8259 JSON (no raw NaN token)
            m_txt = (arts.artifact_dir(res_nan["artifact_digest"]) / "manifest.json").read_text(encoding="utf-8")
            self.assertNotIn("NaN", m_txt)

            # Non-timeout exit whose stderr mentions "timed out" MUST have timed_out=False
            (t_root / "work" / "fake_timeout_msg.py").write_text(
                "import sys\nsys.stderr.write('RuntimeError: internal socket timed out\\n')\nsys.exit(2)\n",
                encoding="utf-8",
            )
            with self.assertRaises(ToolError):
                tools.train_standalone_model(
                    "not_a_timeout", "custom_prior", "fake_timeout_msg.py", config={"lr": 0.5, "batch_size": 128}
                )
            fail_evs = [b for k, b in events if k == "evolver_model_train_failed"]
            self.assertEqual(len(fail_evs), 1)
            self.assertFalse(fail_evs[0]["timed_out"])
            # Failure memory renders config hyperparameters even when optimization_note is empty
            md_fail = model_artifacts_summary({"model_artifacts": [], "model_train_failures": fail_evs})
            self.assertIn("`lr=0.5`", md_fail)
            self.assertIn("`batch_size=128`", md_fail)
            self.assertNotIn("⏱ 超时", md_fail)

            # Oversized (>1 MiB) custom trainer script fails pre-flight without burning budget or logging failure
            budget_before = ctx.train_budget_remaining
            (t_root / "work" / "huge_trainer.py").write_text("# " + ("x" * (1_048_576 + 10)) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ToolError, "exceeds 1048576 bytes"):
                tools.train_standalone_model("too_big", "custom_prior", "huge_trainer.py")
            self.assertEqual(ctx.train_budget_remaining, budget_before)
            self.assertEqual(len([b for k, b in events if k == "evolver_model_train_failed"]), 1)

    def test_downstream_runner_up_unevaluated_relay_beam_and_materializer_edge_cases(self) -> None:
        from ecogym.cli import _progress

        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            root = Path(tmp)
            arts = ArtifactStore(root / "arts")
            art_runner_up = arts.save(
                name="runner_up_art",
                kind="custom_prior",
                trainer="custom:ru.py",
                weights={"w": np.ones((2,), dtype=np.float32)},
                train_tasks=["t1"],
                trainer_source="# runner-up trainer\n",
            )["digest"]
            art_winner = arts.save(
                name="winner_art",
                kind="custom_prior",
                trainer="custom:win.py",
                weights={"w": np.array([2.0, 3.0], dtype=np.float32)},
                train_tasks=["t1"],
                trainer_source="# winner trainer\n",
            )["digest"]
            art_untested = arts.save(
                name="untested_art",
                kind="custom_prior",
                trainer="custom:ut.py",
                weights={"w": np.array([4.0, 5.0], dtype=np.float32)},
                train_tasks=["t1"],
                trainer_source="# untested trainer\n",
            )["digest"]
            art_relay_only = arts.save(
                name="relay_only_art",
                kind="custom_prior",
                trainer="custom:ro.py",
                weights={"w": np.array([6.0, 7.0], dtype=np.float32)},
                train_tasks=["t1"],
                trainer_source="# relay only trainer\n",
            )["digest"]

            # 1. Runner-up passing candidate (status='passed', decision.adopted=True, NOT winner)
            #    must NOT be marked adopted; unevaluated candidates (invalid/unchanged/proposed/unfinished relay)
            #    must leave art_untested as 'unused'; promoted relay finalist must NOT be double-counted;
            #    and explicit artifact_digests=[] blocks diff-comment false positives!
            view = {
                "incumbent": "h_g2_dropped",
                "adoptions": [
                    {"generation": 1, "name": "b", "digest": "h_win", "delta": 0.050},
                    {"generation": 2, "name": "a", "digest": "h_g2_dropped", "delta": 0.012},
                ],
                "model_artifacts": [
                    {"generation": 1, "name": "runner_up_art", "kind": "custom_prior", "trainer": "custom:ru.py",
                     "artifact_digest": art_runner_up, "train_tasks": ["t1"]},
                    {"generation": 1, "name": "winner_art", "kind": "custom_prior", "trainer": "custom:win.py",
                     "artifact_digest": art_winner, "train_tasks": ["t1"]},
                    {"generation": 1, "name": "untested_art", "kind": "custom_prior", "trainer": "custom:ut.py",
                     "artifact_digest": art_untested, "train_tasks": ["t1"]},
                    {"generation": 1, "name": "relay_only_art", "kind": "custom_prior", "trainer": "custom:ro.py",
                     "artifact_digest": art_relay_only, "train_tasks": ["t1"]},
                ],
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "candidates": [
                            {
                                "name": "a",
                                "digest": "h_ru",
                                "status": "passed",  # passed gate, lost to b!
                                "artifact_digests": [art_runner_up],
                                "decision": {"adopted": True, "delta": 0.020},
                            },
                            {
                                "name": "b",
                                "digest": "h_win",
                                "status": "adopted",
                                "artifact_digests": [art_winner],
                                "decision": {"adopted": True, "delta": 0.050},
                            },
                            {
                                "name": "c",
                                "digest": "h_invalid",
                                "status": "invalid",
                                "artifact_digests": [art_untested],
                                "decision": None,
                            },
                            {
                                "name": "d",
                                "digest": "h_unchanged",
                                "status": "unchanged",
                                "artifact_digests": [art_untested],
                                "decision": None,
                            },
                        ],
                        "relay_stages": [
                            {
                                "stage": 1,
                                "finished": True,
                                "candidates": [
                                    {"name": "r1a", "label": "g1r1a", "digest": "h_win",
                                     "artifact_digests": [art_winner]},
                                    {"name": "r1b", "label": "g1r1b", "digest": "h_ro",
                                     "artifact_digests": [art_relay_only]},
                                ],
                                "ranking": [
                                    {"name": "r1a", "mean_delta": 0.044},
                                    {"name": "r1b", "mean_delta": -0.009},
                                ],
                            },
                            {
                                "stage": 2,
                                "finished": False,  # crashed mid-stage -> MUST NOT mark art_untested tested_rejected!
                                "candidates": [
                                    {"name": "r2a", "label": "g1r2a", "digest": "h_crashed",
                                     "artifact_digests": [art_untested]},
                                ],
                                "ranking": [],
                            },
                        ],
                    },
                    {
                        "generation": 2,
                        "finished": True,
                        "candidates": [
                            {
                                "name": "a",
                                "digest": "h_g2_dropped",
                                "status": "adopted",
                                # Explicit empty list after ablation drop, even though a comment mentions art_winner!
                                "artifact_digests": [],
                                "changes": [
                                    {
                                        "path": "template/predictor.py",
                                        "patch": f"+# dropped artifact {art_winner} after ablation\n",
                                    }
                                ],
                                "decision": {"adopted": True, "delta": 0.012},
                            }
                        ],
                    },
                ],
            }
            md = model_artifacts_summary(view)
            # Runner-up MUST be tested_rejected with g1a(passed, Δ+0.0200), NOT adopted!
            self.assertIn(f"`runner_up_art` | `custom_prior` | `custom:ru.py` | `{art_runner_up[:16]}`", md)
            ru_line = next(line for line in md.splitlines() if line.startswith("- `runner_up_art`"))
            self.assertIn("下游状态 = `tested_rejected`", ru_line)
            self.assertIn("`g1a`(passed, Δ+0.0200)", ru_line)
            self.assertNotIn("`adopted`", ru_line)

            # Winner MUST be adopted [当前在任已移除] (inferred from g2a's explicit artifact_digests=[]),
            # MUST NOT double-count relay stage r1a, and MUST NOT falsely credit g2a!
            win_line = next(line for line in md.splitlines() if line.startswith("- `winner_art`"))
            self.assertIn("下游状态 = `adopted` [当前在任已移除]", win_line)
            self.assertIn("`g1b`(adopted, Δ+0.0500)", win_line)
            self.assertNotIn("g1r1a", win_line)
            self.assertNotIn("g2a", win_line)

            # Untested artifact MUST remain unused despite invalid/unchanged/unfinished relay stage
            ut_line = next(line for line in md.splitlines() if line.startswith("- `untested_art`"))
            self.assertIn("下游状态 = `unused`", ut_line)

            # Relay-screened-only artifact MUST be tested_rejected with g1r1b(relay_screened, Δ-0.0090)
            ro_line = next(line for line in md.splitlines() if line.startswith("- `relay_only_art`"))
            self.assertIn("下游状态 = `tested_rejected`", ro_line)
            self.assertIn("`g1r1b`(relay_screened, Δ-0.0090)", ro_line)

            # 2. _materialize_trainer_scripts: 25 built-in artifacts MUST NOT starve an older custom script,
            #    and tasks=[] MUST fail closed (not leak holdout artifacts)!
            builtin_entries = []
            for idx in range(25):
                b_art = arts.save(
                    name=f"builtin_{idx}",
                    kind="tabular_regressor",
                    trainer="lightgbm",
                    weights={"w": np.array([float(idx)], dtype=np.float32)},
                    train_tasks=["t1"],
                )
                builtin_entries.append({
                    "generation": idx + 2,
                    "name": f"builtin_{idx}",
                    "kind": "tabular_regressor",
                    "trainer": "lightgbm",
                    "artifact_digest": b_art["digest"],
                    "train_tasks": ["t1"],
                })
            # Also verify active incumbent artifact from Gen 1 stays in detail bullets even past 12 artifacts!
            view_many = {
                "run_id": "evo:many",
                "seed": {"digest": "s", "name": "seed"},
                "incumbent": "h_win",
                "config": {"model_tools_enabled": True},
                "suite": {"train": ["t1"], "holdout": ["holdout:h1"]},
                "adoptions": [{"generation": 1, "name": "b", "digest": "h_win", "delta": 0.05}],
                "rounds": [
                    {
                        "generation": 1,
                        "incumbent": "s",
                        "finished": True,
                        "episodes": [],
                        "notes": [],
                        "candidates": [
                            {
                                "name": "b",
                                "digest": "h_win",
                                "status": "adopted",
                                "artifact_digests": [art_winner],
                                "decision": {
                                    "adopted": True,
                                    "delta": 0.05,
                                    "interval": [0.02, 0.08],
                                    "reason": "adopted",
                                    "tasks": [{"task": "t1", "delta": 0.05}],
                                },
                            }
                        ],
                    }
                ],
                "model_artifacts": [
                    {
                        "generation": 1,
                        "name": "winner_art",
                        "kind": "custom_prior",
                        "trainer": "custom:win.py",
                        "artifact_digest": art_winner,
                        "train_tasks": ["t1"],
                    },
                    *builtin_entries,
                ],
            }
            ledger_p = root / "many.sqlite3"
            with Ledger(ledger_p) as db:
                ev_dir = root / "ev_many"
                meta = write_evidence(
                    ev_dir,
                    ledger=db,
                    view=view_many,
                    tasks=["t1"],
                    names={"s": "seed", "h_win": "g1b"},
                    artifact_store=arts,
                )
                self.assertEqual(meta.get("model_trainers"), 1)
                self.assertTrue((ev_dir / "trainers" / f"g1_winner_art_{art_winner[:8]}.py").is_file())
                md_many = (ev_dir / "model_artifacts.md").read_text(encoding="utf-8")
                # Older active incumbent artifact from Gen 1 is STILL in detail bullets despite 25 newer built-ins!
                self.assertIn(
                    f"- `winner_art` (`custom:win.py`, `custom_prior`): 完整 digest = `{art_winner}`",
                    md_many,
                )

                # Fail-closed when tasks=[] -> MUST NOT materialize artifacts trained on t1!
                ev_empty = root / "ev_empty_tasks"
                meta_empty = write_evidence(
                    ev_empty,
                    ledger=db,
                    view=view_many,
                    tasks=[],
                    names={"s": "seed"},
                    artifact_store=arts,
                )
                self.assertNotIn("model_trainers", meta_empty)
                self.assertFalse((ev_empty / "trainers").exists())

            # 3. bundle_harness_with_artifacts deduplicates prefix + full digest references to same artifact
            h_dup_root = root / "h_dup_ref"
            h_dup_root.mkdir()
            (h_dup_root / "harness.toml").write_text(
                'name = "h_dup"\nsummary = "dup ref"\n[agent]\nmodel = "deepseek-chat"\n', encoding="utf-8"
            )
            (h_dup_root / "instructions.md").write_text("# test\n", encoding="utf-8")
            (h_dup_root / "template").mkdir()
            (h_dup_root / "template" / "model_tools.json").write_text(
                json.dumps({
                    "schema": "ecogym.model-tools/1",
                    "artifacts": [{"alias": "w1", "digest": art_winner, "kind": "custom_prior"}],
                }),
                encoding="utf-8",
            )
            (h_dup_root / "template" / "predictor.py").write_text(
                "import ecogym_models\n"
                f'SHORT_REF = "{art_winner[:16]}"\n'
                "class Predictor:\n"
                "    def __init__(self, s): self.s = s\n"
                "    def fit(self, h): pass\n"
                "    def forecast(self, h):\n"
                "        _ = ecogym_models.load_artifact_tensors(SHORT_REF)\n"
                "        return {}\n",
                encoding="utf-8",
            )
            h_dup = store_harness(Harness.load(h_dup_root))
            dup_bundle = root / "dup_bundle.tar.gz"
            b_info = bundle_harness_with_artifacts(h_dup.digest, dup_bundle, store=arts)
            self.assertEqual(b_info["artifacts"], [art_winner])
            with tarfile.open(dup_bundle, "r:gz") as tf:
                member_names = tf.getnames()
            self.assertEqual(len(member_names), len(set(member_names)))

            # 4. cli._progress handles evolver_model_train_failed cleanly
            import io
            from contextlib import redirect_stdout

            buf = io.StringIO()
            with redirect_stdout(buf):
                _progress("evolver_model_train_failed", {
                    "name": "oom_v1", "trainer": "custom:t.py", "error": "CUDA OOM\nline2",
                })
            self.assertIn("model train failed oom_v1 (custom:t.py): CUDA OOM line2", buf.getvalue())

            # 5. EvolverTools.inspect() in Mode B explicitly records artifact_digests=[] when dropping an artifact
            if sbx.available():
                from ecogym.evolution.loop import Evolution, EvolveConfig
                from ecogym.harness import fork

                bench = synthetic_bench(frame=synthetic_frame(days=20))
                art_for_inc = arts.save(
                    name="inc_art_drop",
                    kind="custom_prior",
                    trainer="custom:d.py",
                    weights={"w": np.ones((2,), dtype=np.float32)},
                    train_tasks=[bench.task.id],
                )["digest"]
                h_inc_art = _make_harness_dir(root / "h_inc_art", name="inc_art", artifact_digest=art_for_inc)
                ctx_drop = ModelToolsContext(
                    config=ModelToolsConfig(model_tools_enabled=True, model_training_enabled=True),
                    artifacts=arts,
                    allowed_train_tasks=(bench.task.id,),
                )
                drop_root = root / "drop_inspect"
                (drop_root / "work" / "candidates").mkdir(parents=True)
                (drop_root / "work" / "proposals").mkdir(parents=True)
                fork(h_inc_art, drop_root / "work" / "candidates" / "a")
                # Drop artifact from candidate a and add a comment mentioning art_for_inc
                (drop_root / "work" / "candidates" / "a" / "template" / "model_tools.json").unlink()
                (drop_root / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                    f"# ablated out {art_for_inc}\n"
                    "class Predictor:\n"
                    "    def __init__(self, spec): self.spec = spec\n"
                    "    def fit(self, history): pass\n"
                    "    def forecast(self, history):\n"
                    "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                    encoding="utf-8",
                )
                (drop_root / "work" / "proposals" / "a.md").write_text(
                    "# 候选 a\n\n## 起点\nincumbent\n\n## 改了什么\n移除无增益制品。\n\n"
                    "## 依据\n消融后无损失。\n\n## 预期\n简化模板。\n\n## 风险\n无。\n",
                    encoding="utf-8",
                )
                tools_drop = EvolverTools(
                    root=drop_root, incumbent=h_inc_art, names=("a",), tag="dr", smoke=bench, others=(),
                    runtime=RUNTIME, limits=Limits(), forbidden=(), deadline=clock.now() + 600.0,
                    usage=lambda: {}, event=lambda *a: None, generation=2, model_context=ctx_drop,
                )
                checked = tools_drop.check_candidate("a")
                self.assertIn("artifact_digests", checked)
                self.assertEqual(checked["artifact_digests"], [])
                # Evolution._candidate_record preserves explicit empty artifact_digests=[]
                evo = object.__new__(Evolution)
                evo.config = EvolveConfig(suite="syn", model_tools_enabled=True)
                rec_body, _ = evo._candidate_record(
                    2,
                    h_inc_art,
                    {
                        **checked,
                        "status": "proposed",
                        "ok": True,
                        "harness": h_dup,
                        "changes": [],
                    },
                    set(),
                )
                self.assertIn("artifact_digests", rec_body)
                self.assertEqual(rec_body["artifact_digests"], [])

    def test_import_harness_bundle_atomic_staging_leaves_zero_stray_artifacts_on_tamper(self) -> None:
        import io

        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            root = Path(tmp)
            arts = ArtifactStore(root / "arts_src")
            saved = arts.save(
                name="atomic_v1",
                kind="custom_prior",
                trainer="custom:a.py",
                weights={"w": np.array([1.0, 2.0], dtype=np.float32)},
                train_tasks=["t1"],
                trainer_source="# clean\n",
                optimization_note="clean note",
            )
            dig = saved["digest"]
            extra_art = arts.save(
                name="undeclared_v2",
                kind="custom_prior",
                trainer="custom:b.py",
                weights={"w": np.array([3.0, 4.0], dtype=np.float32)},
                train_tasks=["t1"],
            )
            extra_dig = extra_art["digest"]
            harness = _make_harness_dir(root / "h_atomic", name="h_atomic", artifact_digest=dig)
            bundle_ok = root / "ok.tar.gz"
            bundle_harness_with_artifacts(harness.digest, bundle_ok, store=arts)

            def _rewrite_tar(src_tar: Path, dst_tar: Path, mutator) -> None:
                with tarfile.open(src_tar, "r:gz") as sf, tarfile.open(dst_tar, "w:gz") as df:
                    for member in sf.getmembers():
                        raw = sf.extractfile(member).read() if member.isfile() else None
                        res = mutator(member, raw)
                        if res is None:
                            continue
                        m_out, b_out = res
                        if m_out.isfile():
                            assert b_out is not None
                            m_out.size = len(b_out)
                            df.addfile(m_out, io.BytesIO(b_out))
                        else:
                            df.addfile(m_out)

            # 1. Tamper optimization_note in manifest.json (weights & trainer_source SHA intact,
            #    only recomputed identity digest mismatches entry.name) -> ZERO stray dirs in dst!
            b_tamper_note = root / "tamper_note.tar.gz"

            def _mut_note(m, raw):
                if m.name == f"artifacts/{dig}/manifest.json":
                    obj = json.loads(raw.decode("utf-8"))
                    obj["optimization_note"] = "tampered note"
                    return m, (json.dumps(obj, indent=2) + "\n").encode("utf-8")
                return m, raw

            _rewrite_tar(bundle_ok, b_tamper_note, _mut_note)
            dst_1 = ArtifactStore(root / "dst_1")
            with self.assertRaisesRegex(ArtifactError, "digest mismatch"):
                import_harness_bundle(b_tamper_note, store=dst_1)
            self.assertEqual(dst_1.list(), [])
            self.assertFalse(dst_1.root.exists() and any(dst_1.root.iterdir()))

            # 2. Tamper harness file inside bundle -> fails BEFORE committing artifacts to dst!
            b_tamper_h = root / "tamper_harness.tar.gz"

            def _mut_h(m, raw):
                if m.name == "harness/instructions.md":
                    return m, b"# tampered instructions\n"
                return m, raw

            _rewrite_tar(bundle_ok, b_tamper_h, _mut_h)
            dst_2 = ArtifactStore(root / "dst_2")
            with self.assertRaisesRegex(ArtifactError, "bundled harness digest mismatch"):
                import_harness_bundle(b_tamper_h, store=dst_2)
            self.assertEqual(dst_2.list(), [])
            self.assertFalse(dst_2.root.exists() and any(dst_2.root.iterdir()))

            # 3. Missing declared artifact listed in bundle_manifest.json -> ArtifactError & zero stray dirs
            b_missing_decl = root / "missing_decl.tar.gz"

            def _mut_drop_art(m, raw):
                if m.name.startswith(f"artifacts/{dig}/"):
                    return None
                return m, raw

            _rewrite_tar(bundle_ok, b_missing_decl, _mut_drop_art)
            dst_3 = ArtifactStore(root / "dst_3")
            with self.assertRaisesRegex(ArtifactError, "missing declared artifact"):
                import_harness_bundle(b_missing_decl, store=dst_3)
            self.assertEqual(dst_3.list(), [])

            # 4. Undeclared extra artifact smuggled into artifacts/ -> ArtifactError & zero stray dirs
            b_undecl = root / "undecl.tar.gz"
            with tarfile.open(bundle_ok, "r:gz") as sf, tarfile.open(b_undecl, "w:gz") as df:
                for member in sf.getmembers():
                    data_f = sf.extractfile(member) if member.isfile() else None
                    df.addfile(member, data_f)
                ed = arts.artifact_dir(extra_dig)
                df.add(ed / "manifest.json", arcname=f"artifacts/{extra_dig}/manifest.json", recursive=False)
                df.add(
                    ed / extra_art["weights_file"],
                    arcname=f"artifacts/{extra_dig}/{extra_art['weights_file']}",
                    recursive=False,
                )
            dst_4 = ArtifactStore(root / "dst_4")
            with self.assertRaisesRegex(ArtifactError, "undeclared artifact"):
                import_harness_bundle(b_undecl, store=dst_4)
            self.assertEqual(dst_4.list(), [])
            self.assertFalse(dst_4.root.exists() and any(dst_4.root.iterdir()))

            # 5. Malformed JSON in bundle_manifest.json -> ArtifactError (not JSONDecodeError)
            b_bad_json = root / "bad_json.tar.gz"

            def _mut_bad_json(m, raw):
                if m.name == "bundle_manifest.json":
                    return m, b"{not valid json"
                return m, raw

            _rewrite_tar(bundle_ok, b_bad_json, _mut_bad_json)
            with self.assertRaisesRegex(ArtifactError, "unreadable bundle_manifest.json"):
                import_harness_bundle(b_bad_json, store=ArtifactStore(root / "dst_5"))

    def test_custom_trainer_non_utf8_object_npz_and_incumbent_trainer_retention(self) -> None:
        if not sbx.available():
            self.skipTest("no sandbox backend available")
        bench = synthetic_bench(frame=synthetic_frame(days=20))
        task_id = bench.task.id
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            root = Path(tmp)
            arts = ArtifactStore(root / "arts")
            h_seed = _make_harness_dir(root / "h_seed", name="seed")
            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_training_enabled=True,
                    model_max_trains_per_gen=3,
                    model_train_seconds=30.0,
                ),
                artifacts=arts,
                allowed_train_tasks=(task_id,),
            )
            events: list[tuple[str, dict]] = []
            t_root = root / "t_edge"
            (t_root / "work").mkdir(parents=True)
            tools = EvolverTools(
                root=t_root, incumbent=h_seed, names=("a",), tag="te", smoke=bench, others=(),
                runtime=RUNTIME, limits=Limits(), forbidden=(), deadline=clock.now() + 600.0,
                usage=lambda: {}, event=lambda k, b: events.append((k, b)), generation=1, model_context=ctx,
            )

            # 1. Non-UTF-8 script fails pre-flight without burning budget or emitting failure event
            (t_root / "work" / "bad_utf8.py").write_bytes(b"\xff\xfe\x00invalid")
            with self.assertRaisesRegex(ToolError, "valid UTF-8"):
                tools.train_standalone_model("bad_utf8_v1", "custom_prior", "bad_utf8.py")
            self.assertEqual(ctx.train_budget_remaining, 3)
            self.assertEqual(events, [])

            # 2. Custom script writing object-dtype .npz raises ToolError (not raw ArtifactError),
            #    emits evolver_model_train_failed, and refunds training budget
            (t_root / "work" / "obj_npz.py").write_text(
                "import argparse, pathlib, numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir'); ap.add_argument('--output-dir'); ap.add_argument('--config')\n"
                "a = ap.parse_args()\n"
                "np.savez(pathlib.Path(a.output_dir) / 'weights.npz', bad=np.array([{'a': 1}], dtype=object))\n",
                encoding="utf-8",
            )
            with self.assertRaises(ToolError):
                tools.train_standalone_model("obj_npz_v1", "custom_prior", "obj_npz.py")
            self.assertEqual(ctx.train_budget_remaining, 3)
            fail_evs = [b for k, b in events if k == "evolver_model_train_failed"]
            self.assertEqual(len(fail_evs), 1)
            self.assertEqual(fail_evs[0]["name"], "obj_npz_v1")

            # 3. Active incumbent custom trainer script from Gen 1 is retained in evidence/trainers/
            #    even when 26 newer custom trainer scripts exceed MAX_MATERIALIZED_TRAINERS (24)!
            inc_art = arts.save(
                name="incumbent_gen1",
                kind="custom_prior",
                trainer="custom:inc1.py",
                weights={"w": np.array([1.0], dtype=np.float32)},
                train_tasks=[task_id],
                trainer_source="# GEN 1 INCUMBENT MUST BE RETAINED\n",
            )
            inc_dig = inc_art["digest"]
            newer_entries = []
            for idx in range(26):
                a_i = arts.save(
                    name=f"newer_custom_{idx}",
                    kind="custom_prior",
                    trainer=f"custom:c{idx}.py",
                    weights={"w": np.array([float(idx + 2)], dtype=np.float32)},
                    train_tasks=[task_id],
                    trainer_source=f"# custom {idx}\n",
                )
                newer_entries.append({
                    "generation": idx + 2,
                    "name": f"newer_custom_{idx}",
                    "kind": "custom_prior",
                    "trainer": f"custom:c{idx}.py",
                    "artifact_digest": a_i["digest"],
                    "train_tasks": [task_id],
                })
            view_ret = {
                "run_id": "evo:ret",
                "seed": {"digest": h_seed.digest, "name": "seed"},
                "incumbent": "h_inc_g1",
                "config": {"model_tools_enabled": True},
                "suite": {"train": [task_id]},
                "adoptions": [{"generation": 1, "name": "a", "digest": "h_inc_g1", "delta": 0.03}],
                "rounds": [
                    {
                        "generation": 1,
                        "incumbent": h_seed.digest,
                        "finished": True,
                        "episodes": [],
                        "notes": [],
                        "candidates": [
                            {
                                "name": "a",
                                "digest": "h_inc_g1",
                                "status": "adopted",
                                "artifact_digests": [inc_dig],
                                "decision": {
                                    "adopted": True,
                                    "delta": 0.03,
                                    "interval": [0.01, 0.05],
                                    "reason": "adopted",
                                    "tasks": [{"task": task_id, "delta": 0.03}],
                                },
                            }
                        ],
                    }
                ],
                "model_artifacts": [
                    {
                        "generation": 1,
                        "name": "incumbent_gen1",
                        "kind": "custom_prior",
                        "trainer": "custom:inc1.py",
                        "artifact_digest": inc_dig,
                        "train_tasks": [task_id],
                    },
                    *newer_entries,
                ],
            }
            ledger_p = root / "ret.sqlite3"
            with Ledger(ledger_p) as db:
                ev_dir = root / "ev_ret"
                meta = write_evidence(
                    ev_dir,
                    ledger=db,
                    view=view_ret,
                    tasks=[task_id],
                    names={h_seed.digest: "seed", "h_inc_g1": "g1a"},
                    artifact_store=arts,
                )
            self.assertEqual(meta.get("model_trainers"), 24)
            inc_file = ev_dir / "trainers" / f"g1_incumbent_gen1_{inc_dig[:8]}.py"
            self.assertTrue(inc_file.is_file(), "Active incumbent trainer script must never be evicted")
            self.assertIn("GEN 1 INCUMBENT MUST BE RETAINED", inc_file.read_text(encoding="utf-8"))

    def test_import_harness_bundle_hardened_validation_multi_artifact_atomicity_and_idempotency(self) -> None:
        import io

        from ecogym.evolution.evidence import _materialize_trainer_scripts

        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            root = Path(tmp)
            arts = ArtifactStore(root / "arts_src")
            art1 = arts.save(
                name="multi_one",
                kind="custom_prior",
                trainer="custom:m1.py",
                weights={"w": np.array([1.0, 2.0], dtype=np.float32)},
                train_tasks=["t1"],
                trainer_source="# trainer one\nA = 1\n",
            )
            art2 = arts.save(
                name="multi_two",
                kind="custom_prior",
                trainer="custom:m2.py",
                weights={"w": np.array([3.0, 4.0], dtype=np.float32)},
                train_tasks=["t1"],
                trainer_source="# trainer two\nB = 2\n",
            )
            d1, d2 = art1["digest"], art2["digest"]

            # Build a harness referencing BOTH art1 and art2
            h_dir = root / "h_multi"
            h_dir.mkdir()
            (h_dir / "harness.toml").write_text(
                'name = "h_multi"\nsummary = "multi"\n[agent]\nmodel = "deepseek-chat"\n',
                encoding="utf-8",
            )
            (h_dir / "instructions.md").write_text("# multi\n", encoding="utf-8")
            (h_dir / "template").mkdir()
            (h_dir / "template" / "model_tools.json").write_text(
                json.dumps({
                    "schema": "ecogym.model-tools/1",
                    "artifacts": [
                        {"alias": "m1", "digest": d1, "kind": "custom_prior"},
                        {"alias": "m2", "digest": d2, "kind": "custom_prior"},
                    ],
                }),
                encoding="utf-8",
            )
            (h_dir / "template" / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, s): self.s = s\n"
                "    def fit(self, h): pass\n"
                "    def forecast(self, h): return {}\n",
                encoding="utf-8",
            )
            h_multi = store_harness(Harness.load(h_dir))
            bundle_ok = root / "multi_ok.tar.gz"
            bundle_harness_with_artifacts(h_multi.digest, bundle_ok, store=arts)

            def _rewrite(src_tar: Path, dst_tar: Path, fn) -> None:
                with tarfile.open(src_tar, "r:gz") as sf, tarfile.open(dst_tar, "w:gz") as df:
                    for member in sf.getmembers():
                        raw = sf.extractfile(member).read() if member.isfile() else None
                        m_out, b_out = fn(member, raw)
                        if m_out.isfile():
                            assert b_out is not None
                            m_out.size = len(b_out)
                            df.addfile(m_out, io.BytesIO(b_out))
                        else:
                            df.addfile(m_out)

            # 1. JSON array in bundle_manifest.json -> ArtifactError (not AttributeError)
            b_arr = root / "arr.tar.gz"
            with tarfile.open(b_arr, "w:gz") as tf:
                raw = b"[1, 2, 3]\n"
                ti = tarfile.TarInfo("bundle_manifest.json")
                ti.size = len(raw)
                tf.addfile(ti, io.BytesIO(raw))
            with self.assertRaisesRegex(ArtifactError, "must be a JSON object"):
                import_harness_bundle(b_arr, store=ArtifactStore(root / "dst_arr"))

            # 2. Corrupt non-tar file -> ArtifactError (not tarfile.ReadError)
            b_corrupt = root / "corrupt.tar.gz"
            b_corrupt.write_bytes(b"definitely not a tar archive")
            with self.assertRaisesRegex(ArtifactError, "unreadable bundle archive"):
                import_harness_bundle(b_corrupt, store=ArtifactStore(root / "dst_corrupt"))

            # 3. Malformed field types in artifact manifest.json -> ArtifactError (not TypeError)
            for bad_field, bad_val in (
                ("config", [1, 2]),
                ("train_tasks", 42),
                ("feature_schema", "bad"),
                ("metrics", [1]),
                ("parent_artifact_digest", 12345678),
            ):
                b_bad = root / f"bad_{bad_field}.tar.gz"

                def _mut_field(m, raw, bf=bad_field, bv=bad_val):
                    if m.name == f"artifacts/{d1}/manifest.json":
                        obj = json.loads(raw.decode("utf-8"))
                        obj[bf] = bv
                        return m, json.dumps(obj).encode("utf-8")
                    return m, raw

                _rewrite(bundle_ok, b_bad, _mut_field)
                dst_bad = ArtifactStore(root / f"dst_bad_{bad_field}")
                with self.assertRaises(ArtifactError):
                    import_harness_bundle(b_bad, store=dst_bad)
                self.assertFalse(dst_bad.root.exists() and any(dst_bad.root.iterdir()))

            # 4. Corrupt harness/harness.toml -> ArtifactError (not HarnessError)
            b_bad_toml = root / "bad_toml.tar.gz"

            def _mut_toml(m, raw):
                if m.name == "harness/harness.toml":
                    return m, b"[[[broken toml\n"
                return m, raw

            _rewrite(bundle_ok, b_bad_toml, _mut_toml)
            with self.assertRaisesRegex(ArtifactError, "invalid bundled harness"):
                import_harness_bundle(b_bad_toml, store=ArtifactStore(root / "dst_toml"))

            # 5. Multi-artifact bundle: art #1 valid, art #2 tampered -> ZERO artifacts committed!
            b_multi_tamper = root / "multi_tamper.tar.gz"

            def _mut_second(m, raw):
                if m.name == f"artifacts/{d2}/manifest.json":
                    obj = json.loads(raw.decode("utf-8"))
                    obj["optimization_note"] = "tampered second artifact"
                    return m, json.dumps(obj).encode("utf-8")
                return m, raw

            _rewrite(bundle_ok, b_multi_tamper, _mut_second)
            dst_multi_bad = ArtifactStore(root / "dst_multi_bad")
            with self.assertRaisesRegex(ArtifactError, "digest mismatch"):
                import_harness_bundle(b_multi_tamper, store=dst_multi_bad)
            self.assertEqual(dst_multi_bad.list(), [])
            self.assertFalse(dst_multi_bad.root.exists() and any(dst_multi_bad.root.iterdir()))

            # 6. Clean import followed by idempotent re-import (with 0o444 trainer_source.py) succeeds
            dst_idem = ArtifactStore(root / "dst_idem")
            imp1 = import_harness_bundle(bundle_ok, store=dst_idem)
            imp2 = import_harness_bundle(bundle_ok, store=dst_idem)
            self.assertEqual(set(imp1["artifacts_imported"]), {d1, d2})
            self.assertEqual(set(imp2["artifacts_imported"]), {d1, d2})
            self.assertEqual(dst_idem.read_trainer_source(d1, require_prefix_stage=True), "# trainer one\nA = 1\n")
            self.assertEqual(dst_idem.read_trainer_source(d2, require_prefix_stage=True), "# trainer two\nB = 2\n")

            # 7. Evidence prefix priority_digests retention + inherited incumbent empty-candidates text
            many_arts = [
                {
                    "generation": 1,
                    "name": "multi_one",
                    "kind": "custom_prior",
                    "trainer": "custom:m1.py",
                    "artifact_digest": d1,
                    "train_tasks": ["t1"],
                }
            ]
            for idx in range(25):
                ai = arts.save(
                    name=f"fill_{idx}",
                    kind="custom_prior",
                    trainer=f"custom:f{idx}.py",
                    weights={"w": np.array([float(idx + 10)], dtype=np.float32)},
                    train_tasks=["t1"],
                    trainer_source=f"# filler {idx}\n",
                )
                many_arts.append({
                    "generation": idx + 2,
                    "name": f"fill_{idx}",
                    "kind": "custom_prior",
                    "trainer": f"custom:f{idx}.py",
                    "artifact_digest": ai["digest"],
                    "train_tasks": ["t1"],
                })
            t_paths = _materialize_trainer_scripts(
                root / "ev_prefix_prio",
                {"model_artifacts": many_arts},
                tasks=["t1"],
                artifact_store=arts,
                priority_digests=[d1[:12]],
            )
            self.assertIn(d1, t_paths)

            md_inherited = model_artifacts_summary(
                {
                    "incumbent": h_multi.digest,
                    "rounds": [],
                    "adoptions": [],
                    "model_artifacts": [
                        {
                            "generation": 0,
                            "name": "multi_one",
                            "kind": "custom_prior",
                            "trainer": "custom:m1.py",
                            "artifact_digest": d1,
                            "train_tasks": ["t1"],
                        }
                    ],
                },
                harnesses={h_multi.digest: h_multi},
            )
            self.assertIn("`adopted` [当前在任使用中]（继承自在任版本", md_inherited)
            self.assertNotIn("尚无候选模板引用", md_inherited)

    def test_v14_gen2_standalone_ablation_short_panel_tabfm_batch_warmup_and_early_stop_prompts(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=20))
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            root = Path(tmp)
            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    model_training_enabled=True,
                ),
                artifacts=ArtifactStore(root / "arts"),
            )
            h_seed = store_harness(Harness.load(Path("src/ecogym/harness/seed")))
            suite = SimpleNamespace(
                id="syn", train=[bench.task.id], digest="s",
                gates=SuiteGates(), tasks=lambda _: [bench.task],
            )

            # 1. V31 Pillar 4 concise Mode B brief() surfaces artifact count & untested trainers without bloated recipes
            brief_g2_zero = brief(
                generation=2, suite=suite, tasks=[bench.task], benches={bench.task.id: bench},
                names=("a", "b"), repeats=1, episode_minutes=5, episode_tokens=5000, model="deepseek-chat",
                incumbent=h_seed, limits=Limits(), forbidden=(), minutes=10, tokens=10000,
                deadline=clock.now() + 600.0, model_context=ctx, has_model_artifacts=False,
                model_artifact_count=0,
            )
            for needle in (
                "制品 `0`",
                "lightgbm",
                "tabm",
                "predict_tabular_batch",
                "predict_artifact_batch",
                "ecotk.models.apply_sign_preserving_blend",
                "screen_templates",
            ):
                self.assertIn(needle, brief_g2_zero)

            # Gen 2+ brief() with artifacts >= 1 reflects the live artifact count
            brief_g2_has_art = brief(
                generation=2, suite=suite, tasks=[bench.task], benches={bench.task.id: bench},
                names=("a", "b"), repeats=1, episode_minutes=5, episode_tokens=5000, model="deepseek-chat",
                incumbent=h_seed, limits=Limits(), forbidden=(), minutes=10, tokens=10000,
                deadline=clock.now() + 600.0, model_context=ctx, has_model_artifacts=True,
                model_artifact_count=1,
            )
            self.assertIn("制品 `1`", brief_g2_has_art)
            self.assertNotIn("制品 `0`", brief_g2_has_art)

            # 2. operator_schedule_section Gen 2+ with artifacts == 0 emits lightweight ablation & short-panel TabFM
            sched_g2_zero = operator_schedule_section(
                ["a", "b", "c"],
                generation=2,
                is_seed_start=False,
                mode_b=True,
                mode_b_training=True,
                model_artifact_count=0,
            )
            self.assertIn("artifacts == 0", sched_g2_zero)
            self.assertIn("dlinear_revin", sched_g2_zero)
            self.assertIn("tabpfn_v2", sched_g2_zero)
            self.assertIn("tabicl_v2", sched_g2_zero)
            self.assertIn("切勿因此放弃 Mode B", sched_g2_zero)

            # Gen 1 non-stagnant with artifacts == 0 does NOT emit Gen 2+ ablation nudge
            sched_g1 = operator_schedule_section(
                ["a", "b", "c"],
                generation=1,
                is_seed_start=True,
                mode_b=True,
                mode_b_training=True,
                model_artifact_count=0,
            )
            self.assertNotIn("artifacts == 0", sched_g1)
            self.assertIn("tabpfn_v2", sched_g1)

            # 3. evolver.md encodes dead-branch cleanup and disciplined keep_start guidance
            evolver_md = Path("src/ecogym/evolution/evolver.md").read_text(encoding="utf-8")
            self.assertIn("清理未启用死分支", evolver_md)
            self.assertIn("保留起始模板", evolver_md)
            self.assertIn("禁止在 `instructions.md` 中注入无条件提前 `keep_start` 规则", evolver_md)


if __name__ == "__main__":
    unittest.main()
