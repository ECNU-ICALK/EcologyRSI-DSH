"""Regression tests for V23 Mode B and late-generation evolver/experience fixes (#244, #246, #247).

Covers:
1. (#247 P1 #1) Artifact digest -> real trainer family resolution (deep_ts/deep_tabular/sciml_neural/custom_model),
   Run #4 G3-G8 dead-bridge exclusion, lineage deduplication, and zero "standalone_artifact" saturation.
2. (#247 P1 #2) Autonomous Mode B operator_schedule_section wiring (mode_b, mode_b_pretrained, unused_acquired,
   untouched_gpu_families).
3. (#246 B2) Explicit valid 3-line JSON object schema examples for template/model_tools.json in EVOLVE.md.
4. (#246 B4) Non-overlapping wall-second model_tool_seconds telemetry in train_standalone_model and
   probe_pretrained_model.
5. (#244 P1 #1 / P2 #3 / P2 #4) crossover_pairs incumbent/ancestor/tried_pairs wiring, version_diversity &
   crossover_brief.md incumbent_score ranking, and _dead_end_family_escaped subtracting incumbent_families.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.judge import Limits
from ecogym.episodes.models import ArtifactStore, ModelToolsConfig, ModelToolsContext
from ecogym.evolution import evolver
from ecogym.evolution.evolver import (
    EvolverSettings,
    EvolverTools,
    _build_artifact_family_and_lineage,
    _collect_ancestor_digests,
    _collect_run_family_inventory,
    _collect_tried_crossover_pairs,
    _compute_untouched_gpu_families,
    _compute_unused_acquired_resources,
    _telemetry_shows_dead_mode_b,
    brief,
    render_crossover_brief,
    run_evolver,
)
from ecogym.evolution.experience import extract_change_profile
from ecogym.evolution.pareto import ArchivePoint
from ecogym.harness import Harness, normalize, seed, store
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.task.suite import SuiteGates, SuiteSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_harness(
    folder: Path,
    *,
    name: str,
    predictor_code: str,
    model_tools: dict | None = None,
    summary: str = "",
) -> Harness:
    base = seed()
    folder.mkdir(parents=True, exist_ok=True)
    for src in base.root.rglob("*"):
        rel = src.relative_to(base.root)
        dst = folder / rel
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
    (folder / "template" / "predictor.py").write_text(predictor_code, encoding="utf-8")
    mt_path = folder / "template" / "model_tools.json"
    if model_tools is not None:
        mt_path.write_text(json.dumps(model_tools, indent=2) + "\n", encoding="utf-8")
    elif mt_path.exists():
        mt_path.unlink()
    normalize(folder, name=name, parent="", author="test")
    return Harness.load(folder)


def _artifact_predictor_code(digest: str, *, extra_import: str = "") -> str:
    return (
        "import ecogym_models\n"
        "import numpy as np\n"
        f"{extra_import}\n"
        f"ART_DIGEST = {digest!r}\n"
        "class Predictor:\n"
        "    def __init__(self, spec):\n"
        "        self.spec = spec\n"
        "    def fit(self, history, future=None):\n"
        "        self.w = np.linalg.solve(np.eye(2), np.zeros(2))\n"
        "    def forecast(self, history, future=None):\n"
        "        try:\n"
        "            ecogym_models.predict_artifact(ART_DIGEST, history, future=future, spec=self.spec)\n"
        "        except Exception:\n"
        "            pass\n"
        "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n"
    )


def _artifact_manifest(digest: str, alias: str = "seq_bridge") -> dict:
    return {
        "schema": "ecogym.model-tools/1",
        "artifacts": [{"alias": alias, "digest": digest}],
    }


def _fake_gateway() -> SimpleNamespace:
    return SimpleNamespace(
        deadline=clock.now() + 600.0,
        token_budget=100_000,
        has_search=False,
        has_free_search=False,
        has_deepseek=False,
        search_enabled=False,
        usage=lambda: {},
        effective_deadline=None,
        on_call=None,
        close=lambda: None,
    )


def _fake_runtime(root: Path) -> SimpleNamespace:
    return SimpleNamespace(
        python=Path(sys.executable),
        python_roots=(),
        home=root / "home",
        sandbox=None,
        dsh=Path("/bin/true"),
        node_root=root / "node",
    )


def _fake_session() -> SimpleNamespace:
    return SimpleNamespace(
        status="finished",
        activity={"tool_calls": {}},
        to_dict=lambda: {"status": "finished", "seconds": 1.0, "activity": {"tool_calls": {}}, "final_text": ""},
    )


class TestV23Item1ArtifactFamilyAndDeadBridge(unittest.TestCase):
    """#247 P1 #1: Artifact digest -> trainer family resolution, dead-bridge exclusion, lineage dedup."""

    def test_run4_g3_g8_dead_bridge_never_blacklists_gpu_or_standalone_artifact(self) -> None:
        art_digest = "bf0c4d628da8e2ebacc176f2919ce18b952795dde84fc35489479ff960fde4dc"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {"ECOGYM_HOME": str(root / "ecogym_home")}):
                h_seed = seed()
                h_g3b = _make_harness(
                    root / "g3b",
                    name="g3b",
                    predictor_code=_artifact_predictor_code(art_digest) + "\n# g3b\n",
                    model_tools=_artifact_manifest(art_digest, alias="art_g3b"),
                )
                h_g4b = _make_harness(
                    root / "g4b",
                    name="g4b",
                    predictor_code=_artifact_predictor_code(art_digest) + "\n# g4b\n",
                    model_tools=_artifact_manifest(art_digest, alias="art_g4b"),
                )
                h_g4c = _make_harness(
                    root / "g4c",
                    name="g4c",
                    predictor_code=_artifact_predictor_code(art_digest) + "\n# g4c\n",
                    model_tools=_artifact_manifest(art_digest, alias="art_g4c"),
                )
                for h_obj in (h_seed, h_g3b, h_g4b, h_g4c):
                    store(h_obj)

                # Replicate Run #4 exact G3b (V21 HTTP 500 -> 0.103s, 0 hits, 0 misses),
                # G4b (V22+ explicit model_tool_error_count=12, 0 hits, 0 misses),
                # and G4c (0.0s unexecuted bridge).
                view = {
                    "run_id": "evo:run4_dead_bridge",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "incumbent": h_seed.digest,
                    "model_artifacts": [
                        {
                            "artifact_digest": art_digest,
                            "digest": art_digest,
                            "name": "joint_exog_residual",
                            "kind": "sequence_forecaster",
                            "trainer": "timexer_revin",
                        }
                    ],
                    "rounds": [
                        {
                            "generation": 3,
                            "finished": True,
                            "incumbent": h_seed.digest,
                            "candidates": [
                                {
                                    "name": "b",
                                    "digest": h_g3b.digest,
                                    "parent": h_seed.digest,
                                    "smoke": {
                                        "status": "ok",
                                        "score": 0.2886,
                                        "model_tool_seconds": 0.103,
                                        "model_cache_hits": 0,
                                        "model_cache_misses": 0,
                                    },
                                    "decision": {"adopted": False, "delta": 0.0172, "reason": "interval_crosses_zero"},
                                }
                            ],
                        },
                        {
                            "generation": 4,
                            "finished": True,
                            "incumbent": h_seed.digest,
                            "candidates": [
                                {
                                    "name": "b",
                                    "digest": h_g4b.digest,
                                    "parent": h_seed.digest,
                                    "smoke": {
                                        "status": "ok",
                                        "score": 0.2884,
                                        "model_tool_seconds": 0.089,
                                        "model_cache_hits": 0,
                                        "model_cache_misses": 0,
                                        "model_tool_error_count": 12,
                                    },
                                    "decision": {"adopted": False, "delta": 0.0090, "reason": "interval_crosses_zero"},
                                },
                                {
                                    "name": "c",
                                    "digest": h_g4c.digest,
                                    "parent": h_seed.digest,
                                    "smoke": {
                                        "status": "ok",
                                        "score": 0.2870,
                                        "model_tool_seconds": 0.0,
                                        "model_cache_hits": 0,
                                        "model_cache_misses": 0,
                                    },
                                    "decision": {"adopted": False, "delta": 0.0050, "reason": "below_practical_delta"},
                                },
                            ],
                        },
                    ],
                }

                inv = _collect_run_family_inventory(
                    view,
                    h_seed,
                    run_own_archived={"g3b": h_g3b, "g4b": h_g4b, "g4c": h_g4c},
                )
                self.assertEqual(inv["artifact_family_map"].get(art_digest), "deep_ts")
                # Dead/unexecuted/100%-erroring bridges MUST NOT pollute run_used_families or saturated_families
                self.assertNotIn("standalone_artifact", inv["run_used_families"])
                self.assertNotIn("deep_ts", inv["run_used_families"])
                self.assertNotIn("standalone_artifact", inv["saturated_families"])
                self.assertNotIn("deep_ts", inv["saturated_families"])
                self.assertNotIn("standalone_artifact", inv["fam_fail_counts"])
                self.assertNotIn("deep_ts", inv["fam_fail_counts"])
                # Classical linear_ridge from live np.linalg.solve IS counted accurately
                self.assertIn("linear_ridge", inv["run_used_families"])
                self.assertIn("linear_ridge", inv["saturated_families"])

    def test_live_artifact_resolution_and_lineage_deduplication(self) -> None:
        dig_timexer_v1 = "1" * 64
        dig_timexer_v2 = "2" * 64
        dig_dlinear = "3" * 64
        dig_tabm = "4" * 64
        dig_mirnn = "5" * 64
        dig_custom_v1 = "6" * 64
        dig_custom_v2 = "7" * 64
        dig_custom_other = "8" * 64
        live_smoke = {
            "status": "ok",
            "score": 0.25,
            "model_tool_seconds": 3.2,
            "model_cache_hits": 1,
            "model_cache_misses": 4,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {"ECOGYM_HOME": str(root / "ecogym_home")}):
                h_seed = seed()
                h_tx1 = _make_harness(
                    root / "tx1",
                    name="tx1",
                    predictor_code=_artifact_predictor_code(dig_timexer_v1) + "\n# tx1\n",
                    model_tools=_artifact_manifest(dig_timexer_v1, "tx1"),
                )
                h_tx2 = _make_harness(
                    root / "tx2",
                    name="tx2",
                    predictor_code=_artifact_predictor_code(dig_timexer_v2) + "\n# tx2\n",
                    model_tools=_artifact_manifest(dig_timexer_v2, "tx2"),
                )
                h_dl = _make_harness(
                    root / "dl",
                    name="dl",
                    predictor_code=_artifact_predictor_code(dig_dlinear) + "\n# dl\n",
                    model_tools=_artifact_manifest(dig_dlinear, "dl"),
                )
                h_tm = _make_harness(
                    root / "tm",
                    name="tm",
                    predictor_code=_artifact_predictor_code(dig_tabm) + "\n# tm\n",
                    model_tools=_artifact_manifest(dig_tabm, "tm"),
                )
                h_mi = _make_harness(
                    root / "mi",
                    name="mi",
                    predictor_code=_artifact_predictor_code(dig_mirnn) + "\n# mi\n",
                    model_tools=_artifact_manifest(dig_mirnn, "mi"),
                )
                h_c1 = _make_harness(
                    root / "c1",
                    name="c1",
                    predictor_code=_artifact_predictor_code(dig_custom_v1) + "\n# c1\n",
                    model_tools=_artifact_manifest(dig_custom_v1, "c1"),
                )
                h_c2 = _make_harness(
                    root / "c2",
                    name="c2",
                    predictor_code=_artifact_predictor_code(dig_custom_v2) + "\n# c2\n",
                    model_tools=_artifact_manifest(dig_custom_v2, "c2"),
                )
                h_c3 = _make_harness(
                    root / "c3",
                    name="c3",
                    predictor_code=_artifact_predictor_code(dig_custom_other) + "\n# c3\n",
                    model_tools=_artifact_manifest(dig_custom_other, "c3"),
                )
                for h_obj in (h_seed, h_tx1, h_tx2, h_dl, h_tm, h_mi, h_c1, h_c2, h_c3):
                    store(h_obj)

                artifacts = [
                    {"artifact_digest": dig_timexer_v1, "trainer": "timexer_revin"},
                    {
                        "artifact_digest": dig_timexer_v2,
                        "trainer": "timexer_revin",
                        "parent_artifact_digest": dig_timexer_v1,
                    },
                    {"artifact_digest": dig_dlinear, "trainer": "dlinear_revin"},
                    {"artifact_digest": dig_tabm, "trainer": "tabm"},
                    {"artifact_digest": dig_mirnn, "trainer": "mirnn_masked"},
                    {"artifact_digest": dig_custom_v1, "trainer": "variants/train_ode.py"},
                    {
                        "artifact_digest": dig_custom_v2,
                        "trainer": "variants/train_ode_v2.py",
                        "parent_artifact_digest": dig_custom_v1,
                    },
                    {"artifact_digest": dig_custom_other, "trainer": "variants/train_tide.py"},
                ]
                afm, meta = _build_artifact_family_and_lineage({"model_artifacts": artifacts})
                self.assertEqual(afm[dig_timexer_v1], "deep_ts")
                self.assertEqual(afm[dig_tabm], "deep_tabular")
                self.assertEqual(afm[dig_mirnn], "sciml_neural")
                self.assertEqual(afm[dig_custom_v1], "custom_model")
                self.assertEqual(meta[dig_custom_v2]["root_digest"], dig_custom_v1)

                # ArtifactStore fallback works even when view["model_artifacts"] is empty
                store_dir = root / "art_store_fallback"
                art_store = ArtifactStore(store_dir)
                w_file = root / "tabm_w.npz"
                np.savez(w_file, ridge_w=np.zeros((2, 2)))
                saved_tabm = art_store.save(
                    name="store_tabm",
                    kind="tabular_regressor",
                    trainer="tabm",
                    weights=w_file,
                    train_tasks=["t1"],
                )
                afm_store, meta_store = _build_artifact_family_and_lineage({}, artifact_store=art_store)
                self.assertEqual(afm_store[saved_tabm["digest"]], "deep_tabular")
                self.assertEqual(meta_store[saved_tabm["digest"]]["lineage_key"], "trainer:tabm")

                # Verify _extract_model_families_resolved forwards artifact_family_map when supported
                seen_afm: list[dict] = []

                def post_merge_extract(tpl, *, require_used=False, runtime_reports=None, artifact_family_map=None):
                    del tpl, require_used, runtime_reports
                    seen_afm.append(dict(artifact_family_map or {}))
                    return frozenset({"linear_ridge", "deep_ts"})

                with patch.object(evolver, "extract_model_families", side_effect=post_merge_extract):
                    fams_fwd = evolver._extract_model_families_resolved(
                        h_tx1.root / "template",
                        require_used=True,
                        runtime_reports=live_smoke,
                        artifact_family_map=afm,
                    )
                self.assertEqual(fams_fwd, frozenset({"linear_ridge", "deep_ts"}))
                self.assertEqual(seen_afm[0].get(dig_timexer_v1), "deep_ts")

                # Phase 1: 2 failed candidates on SAME trainer lineage (timexer_revin v1 -> v2)
                # + 2 failed candidates on SAME custom artifact lineage (c1 -> c2)
                # + 1 tabm + 1 mirnn -> NONE of the GPU families should be saturated yet!
                view_phase1 = {
                    "run_id": "evo:lin1",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "incumbent": h_seed.digest,
                    "model_artifacts": artifacts,
                    "rounds": [
                        {
                            "generation": 2,
                            "finished": True,
                            "incumbent": h_seed.digest,
                            "candidates": [
                                {
                                    "name": nm,
                                    "digest": h_obj.digest,
                                    "parent": h_seed.digest,
                                    "smoke": live_smoke,
                                    "decision": {"adopted": False, "delta": -0.001, "reason": "below_practical_delta"},
                                }
                                for nm, h_obj in (
                                    ("a", h_tx1),
                                    ("b", h_tx2),
                                    ("c", h_tm),
                                    ("d", h_mi),
                                    ("e", h_c1),
                                    ("f", h_c2),
                                )
                            ],
                        }
                    ],
                }
                inv1 = _collect_run_family_inventory(
                    view_phase1,
                    h_seed,
                    run_own_archived={
                        "g2a": h_tx1, "g2b": h_tx2, "g2c": h_tm, "g2d": h_mi, "g2e": h_c1, "g2f": h_c2
                    },
                    collapsed_985=True,
                )
                self.assertEqual(
                    inv1["run_used_families"],
                    {"linear_ridge", "deep_ts", "deep_tabular", "sciml_neural", "custom_model"},
                )
                self.assertNotIn("standalone_artifact", inv1["run_used_families"])
                self.assertNotIn("standalone_artifact", inv1["saturated_families"])
                self.assertNotIn("deep_ts", inv1["saturated_families"])
                self.assertNotIn("deep_tabular", inv1["saturated_families"])
                self.assertNotIn("sciml_neural", inv1["saturated_families"])
                self.assertNotIn("custom_model", inv1["saturated_families"])
                self.assertEqual(len(inv1["fam_fail_counts"]["deep_ts"]), 1)
                self.assertEqual(len(inv1["fam_fail_counts"]["custom_model"]), 1)

                # Phase 2: Add distinct dlinear_revin failure + independent custom artifact root ->
                # deep_ts (2 trainers) & custom_model (2 roots) saturate; deep_tabular & sciml_neural stay free
                view_phase2 = {
                    **view_phase1,
                    "rounds": [
                        *view_phase1["rounds"],
                        {
                            "generation": 3,
                            "finished": True,
                            "incumbent": h_seed.digest,
                            "candidates": [
                                {
                                    "name": "a",
                                    "digest": h_dl.digest,
                                    "parent": h_seed.digest,
                                    "smoke": live_smoke,
                                    "decision": {"adopted": False, "delta": -0.002, "reason": "below_practical_delta"},
                                },
                                {
                                    "name": "b",
                                    "digest": h_c3.digest,
                                    "parent": h_seed.digest,
                                    "smoke": live_smoke,
                                    "decision": {"adopted": False, "delta": -0.002, "reason": "below_practical_delta"},
                                },
                            ],
                        },
                    ],
                }
                inv2 = _collect_run_family_inventory(
                    view_phase2,
                    h_seed,
                    run_own_archived={
                        "g2a": h_tx1, "g2b": h_tx2, "g2c": h_tm, "g2d": h_mi,
                        "g2e": h_c1, "g2f": h_c2, "g3a": h_dl, "g3b": h_c3,
                    },
                )
                self.assertIn("deep_ts", inv2["saturated_families"])
                self.assertIn("custom_model", inv2["saturated_families"])
                self.assertNotIn("deep_tabular", inv2["saturated_families"])
                self.assertNotIn("sciml_neural", inv2["saturated_families"])
                self.assertNotIn("standalone_artifact", inv2["saturated_families"])

    def test_experience_resolves_artifact_families_and_strips_dead_bridges(self) -> None:
        dig_ts = "a1" * 32
        dig_tab = "b2" * 32
        dig_custom = "c3" * 32
        artifacts = [
            {"artifact_digest": dig_ts, "trainer": "timexer_revin"},
            {"artifact_digest": dig_tab, "trainer": "tabm"},
            {"artifact_digest": dig_custom, "trainer": "variants/custom_ssm.py"},
        ]

        # 1) Parseable AST diff -> resolves digest to deep_ts (NOT standalone_artifact)
        prof_ast = extract_change_profile(
            [
                {
                    "path": "template/predictor.py",
                    "patch": (
                        "@@ -1,1 +1,4 @@\n"
                        "+import ecogym_models\n"
                        f"+ART = {dig_ts!r}\n"
                        "+def run(x):\n"
                        "+    return ecogym_models.predict_artifact(ART, x)\n"
                    ),
                }
            ],
            model_artifacts=artifacts,
        )
        self.assertIn("deep_ts", prof_ast["model_families"])
        self.assertNotIn("standalone_artifact", prof_ast["model_families"])
        self.assertIn("standalone_model_artifact", prof_ast["mechanism_tags"])

        # 2) Unparseable elif hunk -> resolves digest to deep_tabular (NOT standalone_artifact)
        prof_unparsed = extract_change_profile(
            [
                {
                    "path": "template/predictor.py",
                    "patch": (
                        "@@ -10,1 +10,3 @@\n"
                        "+        elif use_gpu_tab:\n"
                        f"+            out = ecogym_models.predict_artifact({dig_tab!r}, X)\n"
                    ),
                }
            ],
            model_artifacts=artifacts,
        )
        self.assertIn("deep_tabular", prof_unparsed["model_families"])
        self.assertNotIn("standalone_artifact", prof_unparsed["model_families"])

        # 3) Custom trainer artifact -> resolves to custom_model
        prof_custom = extract_change_profile(
            [
                {
                    "path": "template/predictor.py",
                    "patch": (
                        "@@ -1,1 +1,2 @@\n"
                        f"+out = ecogym_models.predict_artifact({dig_custom!r}, X)\n"
                    ),
                }
            ],
            model_artifacts=artifacts,
        )
        self.assertIn("custom_model", prof_custom["model_families"])
        self.assertNotIn("standalone_artifact", prof_custom["model_families"])

        # 4) Dead / 100%-erroring runtime telemetry strips resolved GPU families & Mode B mechanism tags
        dead_err_smoke = {
            "status": "ok",
            "model_tool_seconds": 0.3,
            "model_cache_hits": 0,
            "model_cache_misses": 0,
            "model_tool_error_count": 8,
        }
        prof_dead = extract_change_profile(
            [
                {
                    "path": "template/predictor.py",
                    "patch": (
                        "@@ -1,1 +1,4 @@\n"
                        "+import ecogym_models\n"
                        f"+ART = {dig_ts!r}\n"
                        "+def run(x):\n"
                        "+    return ecogym_models.predict_artifact(ART, x)\n"
                    ),
                }
            ],
            model_artifacts=artifacts,
            runtime_reports=dead_err_smoke,
        )
        self.assertNotIn("deep_ts", prof_dead["model_families"])
        self.assertNotIn("standalone_artifact", prof_dead["model_families"])
        self.assertNotIn("standalone_model_artifact", prof_dead["mechanism_tags"])

        # 5) Partial error (hits + misses > 0) is NOT treated as dead
        partial_live = {
            "status": "ok",
            "model_tool_seconds": 1.2,
            "model_cache_hits": 2,
            "model_cache_misses": 1,
            "model_tool_error_count": 1,
        }
        self.assertFalse(_telemetry_shows_dead_mode_b(partial_live))
        self.assertTrue(_telemetry_shows_dead_mode_b(dead_err_smoke))


class TestV23Item2AutonomousModeBScheduleWiring(unittest.TestCase):
    """#247 P1 #2: Autonomous Mode B operator_schedule_section wiring."""

    def test_unused_acquired_and_untouched_gpu_helpers(self) -> None:
        view = {
            "acquired_resources": [
                {
                    "kind": "package",
                    "ok": True,
                    "packages": ["tirex-2>=0.5.0"],
                    "installed_versions": {"tirex-2": "0.5.0"},
                },
                {"kind": "weights", "ok": True, "repo_id": "NX-AI/TiRex-2"},
                {
                    "kind": "package",
                    "ok": True,
                    "packages": ["neuralforecast==3.4.1"],
                    "installed_versions": {"neuralforecast": "3.4.1"},
                },
                {"kind": "package", "ok": False, "packages": ["broken-pkg==0.1"]},
            ],
            "model_artifacts": [{"artifact_digest": "a" * 64, "trainer": "timexer_revin"}],
        }
        unused = _compute_unused_acquired_resources(view)
        self.assertEqual(unused, ["NX-AI/TiRex-2", "tirex-2==0.5.0", "neuralforecast==3.4.1"])

        # Once an artifact records acquired provenance for NX-AI/TiRex-2 & tirex-2, only neuralforecast remains
        view_used = {
            **view,
            "model_artifacts": [
                {
                    "artifact_digest": "b" * 64,
                    "trainer": "custom_tirex.py",
                    "acquired_models": [{"repo_id": "NX-AI/TiRex-2"}],
                    "acquired_packages": ["tirex-2"],
                }
            ],
        }
        self.assertEqual(_compute_unused_acquired_resources(view_used), ["neuralforecast==3.4.1"])

        # Ready GPU families with timexer_revin already trained -> deep_tabular & sciml_neural remain untouched
        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
            ),
            allowed_models=("tabm", "realmlp", "timexer_revin", "dlinear_revin", "mirnn_masked", "lightgbm"),
        )
        fake_caps = {
            "model_runtime_ready": True,
            "models": {
                "tabm": {"status": "ready"},
                "realmlp": {"status": "ready"},
                "timexer_revin": {"status": "ready"},
                "dlinear_revin": {"status": "ready"},
                "mirnn_masked": {"status": "ready"},
                "nsm_ude_pulse": {"status": "missing_dep"},
            },
        }
        with patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=fake_caps):
            untouched_gen2 = _compute_untouched_gpu_families(ctx, used_families={"linear_ridge"}, tested_trainers=())
            self.assertEqual(untouched_gen2, ["deep_tabular", "deep_ts", "sciml_neural"])
            untouched_gen8 = _compute_untouched_gpu_families(
                ctx, used_families={"linear_ridge", "gbdt"}, tested_trainers=("timexer_revin",)
            )
            self.assertEqual(untouched_gen8, ["deep_tabular", "sciml_neural"])

    def test_run_evolver_autonomous_mode_b_passes_mode_b_schedule_kwargs_and_activates_ablation(self) -> None:
        bench = synthetic_bench(
            task=synthetic_task(id="v23.autob@1", dataset="g1"),
            frame=synthetic_frame(days=20, seed=17),
        )
        suite = SuiteSpec(
            id="v23.autob", title="v23", train=(bench.task.id,), holdout=(), gates=SuiteGates()
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            with patch.dict(os.environ, {"ECOGYM_HOME": str(root / "ecogym_home")}):
                h_seed = seed()
                store(h_seed)
                with Ledger(ledger_path) as db:
                    db.append("evo:autob", "evolve_started", {
                        "suite": {"id": "v23.autob", "train": [bench.task.id], "holdout_tasks": 0},
                        "config": {
                            "model_tools_enabled": True,
                            "model_pretrained_enabled": False,
                            "model_training_enabled": True,
                        },
                        "seed": {"digest": h_seed.digest, "name": h_seed.name, "summary": h_seed.summary},
                    })
                view = {
                    "run_id": "evo:autob",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "incumbent": h_seed.digest,
                    "config": {
                        "model_tools_enabled": True,
                        "model_pretrained_enabled": False,
                        "model_training_enabled": True,
                    },
                    "model_artifacts": [],
                    "acquired_resources": [
                        {"kind": "weights", "ok": True, "repo_id": "NX-AI/TiRex-2"},
                        {
                            "kind": "package",
                            "ok": True,
                            "installed_versions": {"neuralforecast": "3.4.1"},
                        },
                    ],
                    "rounds": [
                        {
                            "generation": 1,
                            "finished": True,
                            "incumbent": h_seed.digest,
                            "candidates": [
                                {
                                    "name": "a",
                                    "digest": h_seed.digest,
                                    "parent": h_seed.digest,
                                    "decision": {"adopted": False, "delta": 0.0, "reason": "below_practical_delta"},
                                }
                            ],
                        }
                    ],
                }
                ctx = ModelToolsContext.from_config(
                    ModelToolsConfig(
                        model_tools_enabled=True,
                        model_pretrained_enabled=False,
                        model_training_enabled=True,
                        enabled_models=("tabm", "dlinear_revin", "mirnn_masked"),
                    ),
                    run_id="evo:autob",
                    generation=2,
                    artifacts=ArtifactStore(root / "arts"),
                    broker=SimpleNamespace(register_http_session=None),
                )

                # 1) Verify post-merge signature receives exact autonomous Mode B kwargs
                captured_op_kwargs: list[dict] = []

                def post_merge_op_schedule(
                    names,
                    *,
                    mode_b=False,
                    mode_b_training=True,
                    mode_b_pretrained=None,
                    unused_acquired=None,
                    untouched_gpu_families=None,
                    model_artifact_count=None,
                    stagnant_rounds=0,
                    **_rest,
                ):
                    captured_op_kwargs.append({
                        "names": list(names),
                        "mode_b": mode_b,
                        "mode_b_training": mode_b_training,
                        "mode_b_pretrained": mode_b_pretrained,
                        "unused_acquired": list(unused_acquired or ()),
                        "untouched_gpu_families": list(untouched_gpu_families or ()),
                        "model_artifact_count": model_artifact_count,
                        "stagnant_rounds": stagnant_rounds,
                    })
                    return "### 模拟排程\n- Mode B 自主建模探索提醒\n"

                fake_caps = {
                    "model_runtime_ready": True,
                    "models": {
                        "tabm": {"status": "ready"},
                        "dlinear_revin": {"status": "ready"},
                        "mirnn_masked": {"status": "ready"},
                    },
                }
                with (
                    patch.object(evolver, "discover_runtime", return_value=_fake_runtime(root)),
                    patch.object(evolver, "make_gateway", return_value=_fake_gateway()),
                    patch.object(evolver, "run_agent", return_value=_fake_session()),
                    patch.object(evolver, "_warm_incumbent_evals", return_value=({}, {}, False)),
                    patch.object(evolver, "version_diversity", return_value={"err_corr_vs_incumbent": {}}),
                    patch.object(evolver, "write_evidence", return_value={}),
                    patch.object(evolver, "ensemble_scores", return_value={}),
                    patch.object(evolver, "operator_schedule_section", side_effect=post_merge_op_schedule),
                    patch.object(
                        evolver, "_acquired_resources_snapshot", return_value={"packages": [], "models": []}
                    ),
                    patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=fake_caps),
                    patch.object(EvolverTools, "collect", return_value=[]),
                ):
                    run_evolver(
                        run_id="evo:autob",
                        generation=2,
                        incumbent=h_seed,
                        suite=suite,
                        tasks=[bench.task],
                        benches={bench.task.id: bench},
                        view=view,
                        ledger_path=ledger_path,
                        settings=EvolverSettings(minutes=5.0, candidates=2),
                        repeats=1,
                        episode_minutes=5.0,
                        episode_tokens=10_000,
                        model=None,
                        limits=Limits(),
                        model_context=ctx,
                        allow_discovery=False,
                        method_research="internal",
                        use_prior_runs=False,
                    )
                self.assertEqual(len(captured_op_kwargs), 1)
                kw = captured_op_kwargs[0]
                self.assertTrue(kw["mode_b"])
                self.assertTrue(kw["mode_b_training"])
                self.assertFalse(kw["mode_b_pretrained"])
                self.assertEqual(kw["model_artifact_count"], 0)
                self.assertGreaterEqual(kw["stagnant_rounds"], 1)
                self.assertEqual(kw["unused_acquired"], ["NX-AI/TiRex-2", "neuralforecast==3.4.1"])
                self.assertEqual(kw["untouched_gpu_families"], ["deep_tabular", "deep_ts", "sciml_neural"])

                # 2) Verify real operator_schedule_section activates need_standalone_ablation in EVOLVE.md
                evolve_md_holder: dict[str, str] = {}

                def capture_evolve_md(*, root: Path, **_kw):
                    evolve_md_holder["text"] = (root / "work" / "EVOLVE.md").read_text(encoding="utf-8")
                    return _fake_session()

                with (
                    patch.object(evolver, "discover_runtime", return_value=_fake_runtime(root)),
                    patch.object(evolver, "make_gateway", return_value=_fake_gateway()),
                    patch.object(evolver, "run_agent", side_effect=capture_evolve_md),
                    patch.object(evolver, "_warm_incumbent_evals", return_value=({}, {}, False)),
                    patch.object(evolver, "version_diversity", return_value={"err_corr_vs_incumbent": {}}),
                    patch.object(evolver, "write_evidence", return_value={}),
                    patch.object(evolver, "ensemble_scores", return_value={}),
                    patch.object(
                        evolver, "_acquired_resources_snapshot", return_value={"packages": [], "models": []}
                    ),
                    patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=fake_caps),
                    patch.object(EvolverTools, "collect", return_value=[]),
                ):
                    run_evolver(
                        run_id="evo:autob",
                        generation=2,
                        incumbent=h_seed,
                        suite=suite,
                        tasks=[bench.task],
                        benches={bench.task.id: bench},
                        view=view,
                        ledger_path=ledger_path,
                        settings=EvolverSettings(minutes=5.0, candidates=2),
                        repeats=1,
                        episode_minutes=5.0,
                        episode_tokens=10_000,
                        model=None,
                        limits=Limits(),
                        model_context=ctx,
                        allow_discovery=False,
                        method_research="internal",
                        use_prior_runs=False,
                    )
                self.assertIn("独立制品轻量消融建议（`artifacts == 0`）", evolve_md_holder["text"])


class TestV23Item3ModelToolsJsonSchemaExamples(unittest.TestCase):
    """#246 B2: Explicit valid 3-line JSON schema examples for model_tools.json in EVOLVE.md."""

    def test_brief_contains_valid_json_schema_examples_for_both_mode_b_variants(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=20, seed=13))
        suite = SimpleNamespace(gates=SuiteGates())
        # V31 Pillar 4: unified compact Mode B brief embeds valid inline JSON schema example
        json_inline_re = re.compile(r"`(\{\"schema\":\s*\"ecogym\.model-tools/1\"[^`]*\})`")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="inc", predictor_code="class Predictor: pass\n")
            for pretrained_on in (True, False):
                ctx = ModelToolsContext(
                    config=ModelToolsConfig(
                        model_tools_enabled=True,
                        model_pretrained_enabled=pretrained_on,
                        model_training_enabled=True,
                    ),
                    allowed_models=(
                        ("chronos3_cov", "dlinear_revin") if pretrained_on else ("dlinear_revin", "tabm")
                    ),
                )
                md = brief(
                    generation=2,
                    suite=suite,
                    tasks=[bench.task],
                    benches={bench.task.id: bench},
                    names=("a", "b"),
                    repeats=1,
                    episode_minutes=10.0,
                    episode_tokens=100_000,
                    model=None,
                    incumbent=inc,
                    limits=Limits(),
                    forbidden=(),
                    minutes=10.0,
                    tokens=100_000,
                    deadline=clock.now() + 600.0,
                    model_context=ctx,
                )
                blocks = json_inline_re.findall(md)
                self.assertTrue(blocks, f"missing inline JSON schema example when pretrained_on={pretrained_on}")
                parsed = json.loads(blocks[0])
                self.assertEqual(parsed["schema"], "ecogym.model-tools/1")
                self.assertIsInstance(parsed["trainers"], list)
                self.assertIsInstance(parsed["trainers"][0], dict)
                self.assertIn("alias", parsed["trainers"][0])
                self.assertIn("model_id", parsed["trainers"][0])
                self.assertNotIn("trainer_id", parsed["trainers"][0])
                self.assertIsInstance(parsed["artifacts"], list)
                self.assertIsInstance(parsed["artifacts"][0], dict)
                self.assertIn("alias", parsed["artifacts"][0])
                self.assertIn("digest", parsed["artifacts"][0])
                self.assertIn("禁 `trainer_id`", md)
                if pretrained_on:
                    self.assertIn("pretrained", parsed)
                    self.assertIn("model_id", parsed["pretrained"][0])
                else:
                    self.assertNotIn("pretrained", parsed)
                    self.assertNotIn("chronos3_cov", md)
                    self.assertNotIn("forecast_tsfm", md)


class TestV23Item4ModelToolSecondsNoDoubleCount(unittest.TestCase):
    """#246 B4: Non-overlapping wall seconds telemetry in train_standalone_model & probe_pretrained_model."""

    def test_train_standalone_model_does_not_double_count_inner_judge_seconds(self) -> None:
        b1 = synthetic_bench(task=synthetic_task(id="v23.tel1@1", dataset="g1"), frame=synthetic_frame(days=20, seed=1))
        b2 = synthetic_bench(task=synthetic_task(id="v23.tel2@1", dataset="g2"), frame=synthetic_frame(days=20, seed=2))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "arts")
            h_inc = _make_harness(root / "inc", name="inc", predictor_code="class Predictor: pass\n")

            class _FakeBroker:
                def train_standalone(self, **_kw):
                    weights = root / "w.npz"
                    np.savez(weights, ridge_w=np.zeros((2, 2)))
                    saved = art_store.save(
                        name="resid_seq_dlinear",
                        kind="sequence_forecaster",
                        trainer="dlinear_revin",
                        weights=weights,
                        train_tasks=[b1.task.id, b2.task.id],
                        feature_schema={"channel_independent": True},
                        config={"horizons": [1]},
                    )
                    return {"artifact_digest": saved["digest"], "manifest": saved, "device_used": "cuda"}

            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                ),
                allowed_models=("dlinear_revin",),
                broker=_FakeBroker(),
                artifacts=art_store,
                run_id="evo:b4",
                generation=3,
            )
            tools = EvolverTools(
                root=root / "session",
                incumbent=h_inc,
                names=("a",),
                tag="g3",
                smoke=b1,
                others=(b2,),
                runtime=_fake_runtime(root),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 3600.0,
                usage=dict,
                event=lambda *_a: None,
                generation=3,
                workers=2,
                model_context=ctx,
            )
            tools.work.mkdir(parents=True, exist_ok=True)
            (tools.work / "evidence").mkdir(parents=True, exist_ok=True)

            # Simulate inner _judge_template_stage calling judge_program across 2 parallel tasks,
            # each reporting 133.06s (4 * 133.06 = 532.24s across uq + pre), while outer wall time is 481.46s.
            def fake_judge_program(_fn, bench, program, stage, runtime, **_kw):
                del bench, program, runtime
                rep = {
                    "stage": stage,
                    "status": "ok",
                    "score": 0.15,
                    "coverage": 1.0,
                    "fit_seconds": 0.1,
                    "seconds": 135.0,
                    "python_seconds": 1.94,
                    "model_tool_seconds": 133.06,
                    "model_cache_hits": 1,
                    "model_cache_misses": 1,
                    "errors": [],
                    "stderr": "",
                    "cells": [],
                }
                return rep, SimpleNamespace(predictions=np.zeros((1, 1)), observed=np.zeros((1, 1)))

            mono_vals = iter([1000.0, 1481.46])
            real_mono = evolver.time.monotonic

            def controlled_mono() -> float:
                try:
                    return next(mono_vals)
                except StopIteration:
                    return 1481.46

            with (
                patch.object(evolver, "_call_judge_program", side_effect=fake_judge_program),
                patch.object(tools, "incumbent_smoke", return_value={b1.task.id: {"status": "ok", "score": 0.0}}),
                patch.object(tools, "incumbent_pre_smoke", return_value={b1.task.id: {"status": "ok", "score": 0.0}}),
                patch.object(evolver, "multi_task_error_correlation", return_value=0.82),
                patch.object(tools, "_compute_causal_blend", return_value={}),
                patch.object(evolver.time, "monotonic", side_effect=controlled_mono),
            ):
                _ = real_mono
                res = tools.train_standalone_model(
                    name="resid_seq_dlinear",
                    kind="sequence_forecaster",
                    trainer_or_script="dlinear_revin",
                    eval_scope="full",
                )
            self.assertEqual(res["seconds"], 481.46)
            tel = tools.model_telemetry_summary()
            # MUST equal exact outer wall seconds 481.46, NOT 481.46 + 532.24 = 1013.70!
            self.assertAlmostEqual(tel["model_tool_seconds"], 481.46, places=2)
            self.assertEqual(tel["device_used"], "cuda")

            # Standalone _judge_template_stage outside train_standalone_model STILL records non-overlapping wall time
            tpl_dir = root / "standalone_tpl"
            tpl_dir.mkdir()
            (tpl_dir / "predictor.py").write_text("class Predictor: pass\n", encoding="utf-8")
            with patch.object(evolver, "_call_judge_program", side_effect=fake_judge_program):
                tools._judge_template(tpl_dir, root / "chk_standalone", benches=[b1, b2], run_probes=False)
            # 2 parallel tasks with workers=2 each 133.06s -> non-overlapping wall estimate = 133.06s (not 266.12s)
            tel_after = tools.model_telemetry_summary()
            self.assertAlmostEqual(tel_after["model_tool_seconds"], 481.46 + 133.06, places=2)

    def test_probe_pretrained_model_does_not_double_count_inner_judge_seconds(self) -> None:
        b1 = synthetic_bench(task=synthetic_task(id="v23.prb1@1", dataset="g1"), frame=synthetic_frame(days=20, seed=3))
        b2 = synthetic_bench(task=synthetic_task(id="v23.prb2@1", dataset="g2"), frame=synthetic_frame(days=20, seed=4))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_inc = _make_harness(root / "inc", name="inc", predictor_code="class Predictor: pass\n")
            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    model_training_enabled=True,
                ),
                allowed_models=("chronos3_cov",),
                artifacts=ArtifactStore(root / "arts"),
                run_id="evo:b4p",
                generation=1,
            )
            tools = EvolverTools(
                root=root / "session",
                incumbent=h_inc,
                names=("a",),
                tag="g1",
                smoke=b1,
                others=(b2,),
                runtime=_fake_runtime(root),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 3600.0,
                usage=dict,
                event=lambda *_a: None,
                generation=1,
                workers=2,
                model_context=ctx,
            )
            tools.work.mkdir(parents=True, exist_ok=True)

            sim_clock = [2000.0]

            def fake_judge_program(_fn, bench, program, stage, runtime, **_kw):
                del bench, program, runtime
                sim_clock[0] = 2040.0
                rep = {
                    "stage": stage,
                    "status": "ok",
                    "score": 0.12,
                    "coverage": 1.0,
                    "fit_seconds": 0.1,
                    "seconds": 30.0,
                    "python_seconds": 0.5,
                    "model_tool_seconds": 29.5,
                    "model_cache_hits": 0,
                    "model_cache_misses": 1,
                    "errors": [],
                    "stderr": "",
                    "cells": [],
                }
                return rep, SimpleNamespace(predictions=np.zeros((1, 1)), observed=np.zeros((1, 1)))

            def controlled_mono() -> float:
                return sim_clock[0]

            with (
                patch.object(evolver, "_call_judge_program", side_effect=fake_judge_program),
                patch.object(tools, "incumbent_smoke", return_value={b1.task.id: {"status": "ok", "score": 0.0}}),
                patch.object(tools, "incumbent_pre_smoke", return_value={b1.task.id: {"status": "ok", "score": 0.0}}),
                patch.object(evolver, "multi_task_error_correlation", return_value=0.8),
                patch.object(tools, "_compute_causal_blend", return_value={}),
                patch(
                    "ecogym.episodes.models.catalog.probe_capabilities",
                    return_value={"hardware": {"effective_device": "cuda"}},
                ),
                patch.object(evolver.time, "monotonic", side_effect=controlled_mono),
            ):
                res = tools.probe_pretrained_model("chronos3_cov", scope="full")
            self.assertAlmostEqual(res["seconds"], 40.0, places=1)
            tel = tools.model_telemetry_summary()
            # MUST equal exact outer wall time 40.0s, NOT 40.0 + inner _judge_template_stage seconds!
            self.assertAlmostEqual(tel["model_tool_seconds"], 40.0, places=2)


class TestV23Item5CrossoverAndDeadEndFixes(unittest.TestCase):
    """#244 P1 #1 / P2 #3 / P2 #4: crossover_pairs wiring, crossover_brief ranking, _dead_end_family_escaped."""

    def test_ancestor_digests_tried_pairs_and_run_evolver_wiring(self) -> None:
        bench = synthetic_bench(
            task=synthetic_task(id="v23.xover@1", dataset="g1"),
            frame=synthetic_frame(days=20, seed=23),
        )
        suite = SuiteSpec(
            id="v23.xover", title="v23", train=(bench.task.id,), holdout=(), gates=SuiteGates()
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            with patch.dict(os.environ, {"ECOGYM_HOME": str(root / "ecogym_home")}):
                h_seed = seed()
                h_g1a = _make_harness(root / "g1a", name="g1a", predictor_code="# g1a\nclass Predictor: pass\n")
                h_g4a = _make_harness(root / "g4a", name="g4a", predictor_code="# g4a\nclass Predictor: pass\n")
                h_g4b = _make_harness(root / "g4b", name="g4b", predictor_code="# g4b\nclass Predictor: pass\n")
                h_g5b = _make_harness(root / "g5b", name="g5b", predictor_code="# g5b\nclass Predictor: pass\n")
                h_g6b = _make_harness(root / "g6b", name="g6b", predictor_code="# g6b\nclass Predictor: pass\n")
                h_g7b = _make_harness(root / "g7b", name="g7b", predictor_code="# g7b\nclass Predictor: pass\n")
                h_g8b = _make_harness(root / "g8b", name="g8b", predictor_code="# g8b\nclass Predictor: pass\n")
                for h_obj in (h_seed, h_g1a, h_g4a, h_g4b, h_g5b, h_g6b, h_g7b, h_g8b):
                    store(h_obj)

                with Ledger(ledger_path) as db:
                    db.append("evo:r3", "evolve_started", {
                        "suite": {"id": "v23.xover", "train": [bench.task.id], "holdout_tasks": 0},
                        "config": {},
                        "seed": {"digest": h_seed.digest, "name": h_seed.name, "summary": h_seed.summary},
                    })

                def _task_dec(cand_sc: float, inc_sc: float, delta: float) -> list[dict]:
                    return [{"task": bench.task.id, "candidate": cand_sc, "incumbent": inc_sc, "delta": delta}]

                view = {
                    "run_id": "evo:r3",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "incumbent": h_g6b.digest,
                    "adoptions": [
                        {"generation": 1, "name": "a", "digest": h_g1a.digest, "delta": 0.06},
                        {"generation": 5, "name": "b", "digest": h_g5b.digest, "delta": 0.013},
                        {"generation": 6, "name": "b", "digest": h_g6b.digest, "delta": 0.0012},
                    ],
                    "rounds": [
                        {
                            "generation": 1,
                            "finished": True,
                            "incumbent": h_seed.digest,
                            "incumbent_after": h_g1a.digest,
                            "candidates": [
                                {
                                    "name": "a",
                                    "digest": h_g1a.digest,
                                    "parent": h_seed.digest,
                                    "decision": {
                                        "adopted": True,
                                        "delta": 0.06,
                                        "tasks": _task_dec(0.24, 0.18, 0.06),
                                    },
                                }
                            ],
                        },
                        {
                            "generation": 4,
                            "finished": True,
                            "incumbent": h_g1a.digest,
                            "candidates": [
                                {
                                    "name": "a",
                                    "digest": h_g4a.digest,
                                    "parent": h_g1a.digest,
                                    "decision": {
                                        "adopted": False,
                                        "delta": 0.008,
                                        "reason": "insufficient_task_breadth",
                                        "tasks": _task_dec(0.2881, 0.28, 0.0081),
                                    },
                                },
                                {
                                    "name": "b",
                                    "digest": h_g4b.digest,
                                    "parent": h_g1a.digest,
                                    "decision": {
                                        "adopted": False,
                                        "delta": 0.004,
                                        "reason": "below_practical_delta",
                                        "tasks": _task_dec(0.2840, 0.28, 0.0040),
                                    },
                                },
                            ],
                        },
                        {
                            "generation": 5,
                            "finished": True,
                            "incumbent": h_g1a.digest,
                            "incumbent_after": h_g5b.digest,
                            "candidates": [
                                {
                                    "name": "b",
                                    "digest": h_g5b.digest,
                                    "parent": h_g1a.digest,
                                    "base": {"label": "g4b", "digest": h_g4b.digest},
                                    "summary": "三族残差融合（g4b×g4a 交叉合并）",
                                    "decision": {
                                        "adopted": True,
                                        "delta": 0.013,
                                        "tasks": _task_dec(0.2927, 0.2794, 0.0133),
                                    },
                                }
                            ],
                        },
                        {
                            "generation": 6,
                            "finished": True,
                            "incumbent": h_g5b.digest,
                            "incumbent_after": h_g6b.digest,
                            "candidates": [
                                {
                                    "name": "b",
                                    "digest": h_g6b.digest,
                                    "parent": h_g5b.digest,
                                    "decision": {
                                        "adopted": True,
                                        "delta": 0.0012,
                                        "tasks": _task_dec(0.2940, 0.2927, 0.0013),
                                    },
                                }
                            ],
                        },
                        {
                            "generation": 7,
                            "finished": True,
                            "incumbent": h_g6b.digest,
                            "candidates": [
                                {
                                    "name": "b",
                                    "digest": h_g7b.digest,
                                    "parent": h_g6b.digest,
                                    "decision": {
                                        "adopted": False,
                                        "delta": -0.0009,
                                        "reason": "below_practical_delta",
                                        "tasks": _task_dec(0.2931, 0.2940, -0.0009),
                                    },
                                }
                            ],
                        },
                        {
                            "generation": 8,
                            "finished": True,
                            "incumbent": h_g6b.digest,
                            "candidates": [
                                {
                                    "name": "b",
                                    "digest": h_g8b.digest,
                                    "parent": h_g6b.digest,
                                    "base": {"label": "g4a", "digest": h_g4a.digest},
                                    "summary": "踏脚石交叉合并：g4a（逐目标因果 OOF 凸权）× g7b（Nystroem RBF 核岭）",
                                    "decision": {
                                        "adopted": False,
                                        "delta": -0.0044,
                                        "reason": "below_practical_delta",
                                        "tasks": _task_dec(0.2895, 0.2940, -0.0045),
                                    },
                                }
                            ],
                        },
                    ],
                }

                ancestors = _collect_ancestor_digests(view, h_g6b.digest)
                self.assertEqual(
                    ancestors,
                    {h_seed.digest, h_g1a.digest, h_g4b.digest, h_g5b.digest},
                )
                self.assertNotIn(h_g6b.digest, ancestors)

                tried = _collect_tried_crossover_pairs(view, label_to_digest={})
                self.assertIn((min(h_g4a.digest, h_g7b.digest), max(h_g4a.digest, h_g7b.digest)), tried)
                self.assertIn((min(h_g4a.digest, h_g4b.digest), max(h_g4a.digest, h_g4b.digest)), tried)

                seen_div: list[dict] = []
                seen_xover: list[dict] = []

                def post_merge_div(*_a, incumbent_score=None, **_kw):
                    seen_div.append({"incumbent_score": incumbent_score})
                    return {"err_corr_vs_incumbent": {}, "pairwise": []}

                def post_merge_xover(
                    _pts,
                    *,
                    incumbent_abs=None,
                    incumbent_digest=None,
                    ancestor_digests=None,
                    tried_pairs=None,
                    **_kw,
                ):
                    seen_xover.append({
                        "incumbent_abs": incumbent_abs,
                        "incumbent_digest": incumbent_digest,
                        "ancestor_digests": set(ancestor_digests or ()),
                        "tried_pairs": set(tried_pairs or ()),
                    })
                    return []

                def fake_write_evidence(ev_dir: Path, **_kw):
                    ev_dir.mkdir(parents=True, exist_ok=True)
                    return {}

                with (
                    patch.object(evolver, "discover_runtime", return_value=_fake_runtime(root)),
                    patch.object(evolver, "make_gateway", return_value=_fake_gateway()),
                    patch.object(evolver, "run_agent", return_value=_fake_session()),
                    patch.object(evolver, "_warm_incumbent_evals", return_value=({}, {}, False)),
                    patch.object(evolver, "version_diversity", side_effect=post_merge_div),
                    patch.object(evolver, "crossover_pairs", side_effect=post_merge_xover),
                    patch.object(evolver, "write_evidence", side_effect=fake_write_evidence),
                    patch.object(evolver, "ensemble_scores", return_value={}),
                    patch.object(EvolverTools, "collect", return_value=[]),
                ):
                    run_evolver(
                        run_id="evo:r3",
                        generation=9,
                        incumbent=h_g6b,
                        suite=suite,
                        tasks=[bench.task],
                        benches={bench.task.id: bench},
                        view=view,
                        ledger_path=ledger_path,
                        settings=EvolverSettings(minutes=5.0, candidates=2),
                        repeats=1,
                        episode_minutes=5.0,
                        episode_tokens=10_000,
                        model=None,
                        limits=Limits(),
                        allow_discovery=False,
                        method_research="internal",
                        use_prior_runs=False,
                    )

                self.assertEqual(len(seen_div), 1)
                self.assertAlmostEqual(seen_div[0]["incumbent_score"], 0.2940, places=4)
                self.assertGreaterEqual(len(seen_xover), 1)
                self.assertEqual(seen_xover[0]["incumbent_digest"], h_g6b.digest)
                expected_ancs = {h_seed.digest, h_g1a.digest, h_g4b.digest, h_g5b.digest}
                self.assertTrue(expected_ancs <= seen_xover[0]["ancestor_digests"])
                self.assertIn(
                    (min(h_g4a.digest, h_g7b.digest), max(h_g4a.digest, h_g7b.digest)),
                    seen_xover[0]["tried_pairs"],
                )

    def test_render_crossover_brief_ranks_full_task_competitive_pairs_above_stale_relics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_inc = _make_harness(root / "g6b", name="g6b", predictor_code="# inc g6b\nclass Predictor: pass\n")
            h_g2b = _make_harness(root / "g2b", name="g2b", predictor_code="# stale g2b\nclass Predictor: pass\n")
            h_g8a = _make_harness(root / "g8a", name="g8a", predictor_code="# top g8a\nclass Predictor: pass\n")
            h_g9a = _make_harness(root / "g9a", name="g9a", predictor_code="# top g9a\nclass Predictor: pass\n")
            archived = {"g2b": h_g2b, "g8a": h_g8a, "g9a": h_g9a}

            # Replicate Run #3 G8-G10 pairwise table where 3/4-task low-score g2b relics had larger raw blend_gain
            diversity = {
                "err_corr_vs_incumbent": {h_g2b.digest: 0.72, h_g8a.digest: 0.96, h_g9a.digest: 0.95},
                "pairwise": [
                    {
                        "a_digest": h_g2b.digest,
                        "b_digest": h_g8a.digest,
                        "tasks": 3,
                        "err_corr": 0.70,
                        "score_a": 0.2452,
                        "score_b": 0.2948,
                        "blend_score": 0.2740,
                        "blend_gain": 0.0190,
                    },
                    {
                        "a_digest": h_g2b.digest,
                        "b_digest": h_g9a.digest,
                        "tasks": 3,
                        "err_corr": 0.71,
                        "score_a": 0.2452,
                        "score_b": 0.2951,
                        "blend_score": 0.2735,
                        "blend_gain": 0.0180,
                    },
                    {
                        "a_digest": h_g8a.digest,
                        "b_digest": h_g9a.digest,
                        "tasks": 4,
                        "err_corr": 0.94,
                        "score_a": 0.2948,
                        "score_b": 0.2951,
                        "blend_score": 0.2959,
                        "blend_gain": 0.0008,
                    },
                    {
                        "a_digest": h_inc.digest,
                        "b_digest": h_g9a.digest,
                        "tasks": 4,
                        "err_corr": 0.95,
                        "score_a": 0.2940,
                        "score_b": 0.2951,
                        "blend_score": 0.2956,
                        "blend_gain": 0.0005,
                    },
                ],
            }
            points = [
                ArchivePoint(
                    label="g8a",
                    digest=h_g8a.digest,
                    delta=0.0008,
                    win_share=0.5,
                    horizons={},
                    groups={},
                    status="not_adopted",
                    parent=h_inc.digest,
                ),
                ArchivePoint(
                    label="g9a",
                    digest=h_g9a.digest,
                    delta=0.0012,
                    win_share=0.5,
                    horizons={},
                    groups={},
                    status="not_adopted",
                    parent=h_inc.digest,
                ),
            ]
            md = render_crossover_brief(
                h_inc, archived, pairs=(), points=points, diversity=diversity, incumbent_score=0.2940
            )
            # Top chosen fallback section MUST be g8a x g9a (NOT stale 3/4-task g2b!)
            self.assertIn("## 存档 `g8a`", md)
            self.assertIn("## 存档 `g9a`", md)
            self.assertNotIn("## 存档 `g2b`", md)
            # Full-task competitive rows appear BEFORE stale 3/4-task g2b rows in the table
            pos_top = md.index("| `g8a` | `g9a` | 4 |")
            pos_inc_top = md.index("| `incumbent` | `g9a` | 4 |")
            pos_stale = md.index("| `g2b` | `g8a` | 3 |")
            self.assertLess(pos_top, pos_stale)
            self.assertLess(pos_inc_top, pos_stale)

    def test_dead_end_family_escaped_subtracts_incumbent_families(self) -> None:
        # Direct Run #3 scenario: incumbent g6b has {gbdt, linear_ridge, random_forest, knn_local},
        # dead end g8b dropped knn_local & random_forest and added kernel_svm.
        # Candidate g10b re-adds incumbent's knn_local + random_forest onto g8b -> NOT a genuinely new family!
        dead_item = {"label": "g8b", "families": ["gbdt", "linear_ridge", "kernel_svm"]}
        inc_fams = {"gbdt", "linear_ridge", "random_forest", "knn_local"}
        readded_inc_cand = {"gbdt", "linear_ridge", "kernel_svm", "random_forest", "knn_local"}
        truly_new_cand = {*readded_inc_cand, "mlp_neural"}

        self.assertFalse(
            EvolverTools._dead_end_family_escaped(
                dead_item, readded_inc_cand, template_changed=True, incumbent_families=inc_fams
            )
        )
        self.assertTrue(
            EvolverTools._dead_end_family_escaped(
                dead_item, truly_new_cand, template_changed=True, incumbent_families=inc_fams
            )
        )

        # End-to-end check inside EvolverTools.dead_end_problems under stagnation
        bench = synthetic_bench(frame=synthetic_frame(days=20, seed=5))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc_code = (
                "from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor\n"
                "from sklearn.neighbors import KNeighborsRegressor\n"
                "import numpy as np\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history):\n"
                "        self.m1 = HistGradientBoostingRegressor()\n"
                "        self.m2 = ExtraTreesRegressor()\n"
                "        self.m3 = KNeighborsRegressor()\n"
                "        self.w = np.linalg.solve(np.eye(2), np.zeros(2))\n"
                "    def forecast(self, history): return {t: [0.0] for t in self.spec['targets']}\n"
            )
            h_inc = _make_harness(root / "inc", name="g6b", predictor_code=inc_code)
            shared_lines = {f"template/predictor.py:+line_{i}" for i in range(10)}
            tools = EvolverTools(
                root=root / "sess",
                incumbent=h_inc,
                names=("b",),
                tag="g10",
                smoke=bench,
                runtime=_fake_runtime(root),
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_a: None,
                generation=10,
                stagnant_rounds=2,
                dead_ends=[
                    {
                        "label": "g8b",
                        "same_run": True,
                        "delta": -0.0044,
                        "reason": "below_practical_delta",
                        "lines": shared_lines,
                        "families": ["gbdt", "linear_ridge", "kernel_svm"],
                    }
                ],
            )
            # V31 Pillar 2: raw line-overlap dead_end_problems is demoted to dead_end_warnings
            # (functional clones are hard-blocked by _rejected_prediction_twin_problem instead).
            self.assertEqual(
                tools.dead_end_problems("b", mine=shared_lines, cand_families=readded_inc_cand, template_changed=True),
                [],
            )
            warns_readded = tools.dead_end_warnings(
                "b", mine=shared_lines, cand_families=readded_inc_cand, template_changed=True
            )
            self.assertTrue(warns_readded)
            warns_new = tools.dead_end_warnings(
                "b", mine=shared_lines, cand_families=truly_new_cand, template_changed=True
            )
            self.assertTrue(warns_new)


if __name__ == "__main__":
    unittest.main()
