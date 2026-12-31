"""V44 WS-C tests: Playbook causal-invariant exemption, pareto_modularize parity,
antipatch loop-tuple narrowing, and evidence hook contract + VOI reprobe triage highlights.

Covers Round-2 triage items:
- [P1 · NR-3] `playbook.py`: `CAUSAL_INVARIANT_TAGS` / `is_causal_invariant_tag` exemption from
  false `overfit_trap` / `REFUTE` accuracy blame while keeping genuine modeling overfit traps refutable.
- [P1 · PF2-3] `gates.py` + `loop.py`: unified `pareto_modularize` predicate with optional
  `new_module_lines` parity (`new_module_lines >= 100` & `lines_reduced >= 50`) and boilerplate exclusion.
- [P1 · PF2-4] `antipatch.py`: narrow standalone `ast.For` / `(label, mask)` tuple false positive
  (`"event"` vs `dilution_event`) while preserving real schema-column hardcoding detection.
- [P1/P2 · NR-5 & NR-7b] `evidence.py`: concise 3-arg `audit(summary, selection, files) -> list[str]`
  hook contract note + positive-delta active-incumbent VOI reprobe highlights in `triage.md`
  with zero hidden-stage leakage.
"""

from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ecogym.evaluation.gates import (
    PARETO_MODULARIZE_DEFAULT_MIN_REDUCED_WITH_NEW_MODULE,
    GatePolicy,
    evaluate_pareto_modularize,
)
from ecogym.evolution.antipatch import analyze_patch_smells
from ecogym.evolution.evidence import (
    collect_positive_voi_reprobe_episodes,
    triage,
    write_evidence,
)
from ecogym.evolution.loop import Evolution
from ecogym.evolution.playbook import (
    CAUSAL_INVARIANT_TAGS,
    VERDICT_CONFIRMED_REGRESSION,
    VERDICT_CONFIRMED_WIN,
    VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
    apply_playbook_deltas,
    build_experience_playbook,
    curate_round_deltas,
    is_causal_invariant_tag,
    playbook_dead_ends,
    verify_playbook_delta,
)
from ecogym.kernel.ledger import Ledger
from ecogym.task.suite import SuiteGates


def _write_harness_dir(
    root: Path,
    *,
    predictor_lines: int,
    predictor_extra: str = "",
    modules: dict[str, dict[str, str]] | None = None,
) -> Any:
    """Create a minimal harness directory with ``template/predictor.py`` and optional ``modules/``."""

    (root / "template").mkdir(parents=True, exist_ok=True)
    header = "class Predictor:\n    def fit(self, *a, **kw):\n        return self\n"
    if predictor_extra:
        header = predictor_extra.rstrip("\n") + "\n" + header
    cur_lines = header.splitlines()
    pad_needed = max(0, int(predictor_lines) - len(cur_lines))
    body_lines = cur_lines + [f"    # line {i}" for i in range(pad_needed)]
    (root / "template" / "predictor.py").write_text("\n".join(body_lines) + "\n", encoding="utf-8")

    for mod_id, files in (modules or {}).items():
        mdir = root / "modules" / mod_id
        mdir.mkdir(parents=True, exist_ok=True)
        for rel_name, content in files.items():
            fp = mdir / rel_name
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")
    return SimpleNamespace(root=root, digest=f"dig-{root.name}")


def _real_module_files(mod_id: str, *, scope: str = "predictor", body_lines: int = 120) -> dict[str, str]:
    toml_txt = textwrap.dedent(
        f"""\
        schema = "ecogym.module/1"
        id = "{mod_id}"
        version = 1
        kind = "transform"
        scope = "{scope}"
        summary = "Real extracted numeric transform module"
        entrypoint = "impl:run"
        timeout_ms = 2000
        requires = ["numpy"]

        [contract]
        inputs = "numeric array"
        outputs = "scalar"
        deterministic = true
        causal = true
        domain_agnostic = true

        [attribution]
        root_cause_class = "structural_representation"
        mechanism = "generic transform"
        generalization_scope = "any continuous series"
        why_not_patch = "operates solely on dimensionless values"
        evidence_refs = ["triage.md"]
        """
    )
    code_lines = [
        "from __future__ import annotations",
        "import math",
        "",
        "def run(values, scale=1.0):",
        "    total = 0.0",
        "    count = 0",
        "    for idx, val in enumerate(values):",
        "        if math.isfinite(val):",
        "            total += float(val) * float(scale)",
        "            count += 1",
    ]
    while len(code_lines) < max(20, body_lines - 2):
        code_lines.append(f"    total += 0.0 * {len(code_lines)}")
    code_lines.extend([
        "    return total / max(1, count)",
        "__all__ = ['run']",
    ])
    return {
        "module.toml": toml_txt,
        "impl.py": "\n".join(code_lines) + "\n",
    }


def _boilerplate_module_files(mod_id: str, *, scope: str = "predictor", pad_lines: int = 150) -> dict[str, str]:
    toml_txt = textwrap.dedent(
        f"""\
        schema = "ecogym.module/1"
        id = "{mod_id}"
        version = 1
        kind = "transform"
        scope = "{scope}"
        summary = "Scaffold stub"
        entrypoint = "impl:run"
        timeout_ms = 2000
        requires = ["numpy"]

        [contract]
        inputs = "numeric array"
        outputs = "scalar"
        deterministic = true
        causal = true
        domain_agnostic = true

        [attribution]
        root_cause_class = "structural_representation"
        mechanism = "starter stub"
        generalization_scope = "any continuous series"
        why_not_patch = "starter boilerplate"
        evidence_refs = ["triage.md"]
        """
    )
    stub = textwrap.dedent(
        """\
        \"\"\"Deterministic Mode A predictor capability module (fast-track compatible).\"\"\"

        import numpy as np


        def run(values, *, shrink=0.25):
            \"\"\"Return a deterministic, schema-agnostic mean-reversion anchor over finite observations.\"\"\"

            arr = np.asarray(values, dtype=float).ravel()
            finite = arr[np.isfinite(arr)]
            if finite.size == 0:
                return 0.0
            w = max(0.0, min(1.0, float(shrink)))
            return float((1.0 - w) * float(finite[-1]) + w * float(np.mean(finite)))
        """
    )
    stub += "\n".join(f"# stub padding {i}" for i in range(pad_lines)) + "\n"
    return {
        "module.toml": toml_txt,
        "impl.py": stub,
    }


# ---------------------------------------------------------------------------
# 1. [P1 · NR-3] Playbook Causal-Invariant Tag Exemption
# ---------------------------------------------------------------------------


class TestPlaybookCausalInvariantExemption(unittest.TestCase):
    def test_is_causal_invariant_tag_recognizes_core_tags_and_rejects_modeling_tags(self) -> None:
        expected_core = {
            "control_monotonicity",
            "known_future_covariate_path",
            "physical_constraint",
            "conservation_law",
            "action_policy_compliance",
        }
        self.assertTrue(expected_core.issubset(CAUSAL_INVARIANT_TAGS))
        for tag in expected_core:
            self.assertTrue(is_causal_invariant_tag(tag), tag)
            self.assertTrue(is_causal_invariant_tag(tag.upper()), tag)
        self.assertTrue(is_causal_invariant_tag("control_monotonicity_guard"))
        self.assertTrue(is_causal_invariant_tag("physical_constraints"))

        for modeling_tag in (
            "",
            "evidence_gate",
            "residual_dynamics",
            "sciml_neural",
            "gbdt",
            "ast_exog_features",
            "causal_model_training",
            "online_ema_bias",
            "standalone_model_artifact",
        ):
            self.assertFalse(is_causal_invariant_tag(modeling_tag), modeling_tag)

    def test_playbook_exempts_causal_invariant_from_overfit_trap_while_refuting_modeling_traps(self) -> None:
        # Mirror v42_mc2_b #1067, #1085: two generations of overfit neural blends that passed
        # 100% of probes (zero probe regression) while carrying causal-invariant tags alongside
        # genuine modeling overfit traps (`evidence_gate`, `residual_dynamics`).
        view = {
            "run_id": "evo:mc2b_test",
            "incumbent": "inc_g4b",
            "seed": {"digest": "seed_0"},
            "rounds": [],
        }
        records = [
            {
                "generation": 6,
                "name": "a",
                "label": "g6a",
                "digest": "dig_g6a",
                "parent": "inc_g4b",
                "adopted": False,
                "verdict": VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
                "hidden_delta": -0.0057,
                "local_uq_delta": 0.0134,
                "interval": [-0.0095, -0.0018],
                "ci_crosses_zero": False,
                "reason": "interval_crosses_zero",
                "probe_status": "passed",
                "probe_pass_rate": 1.0,
                "probe_delta": 0.0,
                "changed_files": ["template/predictor.py", "template/model_tools.json"],
                "model_families": ["sciml_neural"],
                "mode_b_scopes": ["artifact:glv_ude_cid"],
                "mechanism_tags": [
                    "control_monotonicity",
                    "known_future_covariate_path",
                    "evidence_gate",
                    "residual_dynamics",
                ],
                "horizons": {1: -0.004, 6: -0.007},
                "groups": {"g1": -0.006},
            },
            {
                "generation": 7,
                "name": "b",
                "label": "g7b",
                "digest": "dig_g7b",
                "parent": "inc_g4b",
                "adopted": False,
                "verdict": VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
                "hidden_delta": -0.0077,
                "local_uq_delta": 0.0121,
                "interval": [-0.0120, -0.0031],
                "ci_crosses_zero": False,
                "reason": "below_practical_delta",
                "probe_status": "passed",
                "probe_pass_rate": 1.0,
                "probe_delta": 0.0,
                "changed_files": ["template/predictor.py", "template/model_tools.json"],
                "model_families": ["sciml_neural"],
                "mode_b_scopes": ["artifact:nsm_ude_pulse"],
                "mechanism_tags": [
                    "control_monotonicity",
                    "known_future_covariate_path",
                    "evidence_gate",
                    "residual_dynamics",
                ],
                "horizons": {1: -0.006, 6: -0.009},
                "groups": {"g1": -0.008},
            },
        ]

        pb = build_experience_playbook(view, attribution_records=records)
        by_id = {e["id"]: e for e in pb["entries"]}
        dead_ids = {d["id"] for d in playbook_dead_ends(pb)}

        # Core causal-invariant tags MUST NOT become overfit_trap or refuted dead-ends.
        for causal_id in ("exp-control_monotonicity", "exp-known_future_covariate_path"):
            self.assertIn(causal_id, by_id)
            self.assertNotEqual(by_id[causal_id]["status"], "refuted")
            self.assertNotEqual(by_id[causal_id]["category"], "overfit_trap")
            self.assertNotEqual(by_id[causal_id]["category"], "dead_end")
            self.assertEqual(by_id[causal_id]["harmful_count"], 0)
            self.assertNotIn(causal_id, dead_ids)

        # Genuine modeling overfit traps on the EXACT SAME candidates remain 100% refutable!
        for trap_id in ("exp-evidence_gate", "exp-residual_dynamics"):
            self.assertIn(trap_id, by_id)
            self.assertEqual(by_id[trap_id]["status"], "refuted")
            self.assertEqual(by_id[trap_id]["category"], "overfit_trap")
            self.assertIn(trap_id, dead_ids)

        # Deterministic round curation end-to-end via full view MUST NOT emit REFUTE for
        # causal-invariant tags, while still emitting REFUTE (overfit_trap) for modeling overfit traps.
        full_view = {
            "run_id": "evo:mc2b_curate",
            "incumbent": "inc_g4b",
            "seed": {"digest": "seed_0"},
            "screens": [
                {
                    "generation": 6,
                    "variants": [{"name": "a", "status": "ok", "template_digest": "td_g6a", "gain": 0.0134}],
                },
                {
                    "generation": 7,
                    "variants": [{"name": "b", "status": "ok", "template_digest": "td_g7b", "gain": 0.0121}],
                },
            ],
            "rounds": [
                {
                    "generation": 6,
                    "finished": True,
                    "incumbent": "inc_g4b",
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "dig_g6a",
                            "template_digest": "td_g6a",
                            "smoke": {"score": 0.3134, "incumbent_score": 0.3000, "template_digest": "td_g6a"},
                            "parent": "inc_g4b",
                            "status": "not_adopted",
                            "fast_track": True,
                            "changes": [
                                {"path": "template/predictor.py", "added": 25, "removed": 5},
                                {"path": "template/model_tools.json", "added": 4, "removed": 0},
                            ],
                            "hypothesis": {
                                "mechanism_tags": [
                                    "control_monotonicity",
                                    "known_future_covariate_path",
                                    "evidence_gate",
                                    "residual_dynamics",
                                ],
                                "expected_direction": {"overall": "+"},
                            },
                            "decision": {
                                "adopted": False,
                                "delta": -0.0057,
                                "interval": [-0.0095, -0.0018],
                                "reason": "interval_crosses_zero",
                                "probe_pass_rate": 1.0,
                                "incumbent_probe_pass_rate": 1.0,
                                "required_probe_pass_rate": 0.9,
                                "tasks": [{"task": "t1", "delta": -0.0057, "passed": True}],
                                "horizons": {1: -0.004, 6: -0.007},
                            },
                        }
                    ],
                    "episodes": [],
                },
                {
                    "generation": 7,
                    "finished": True,
                    "incumbent": "inc_g4b",
                    "candidates": [
                        {
                            "name": "b",
                            "digest": "dig_g7b",
                            "template_digest": "td_g7b",
                            "smoke": {"score": 0.3121, "incumbent_score": 0.3000, "template_digest": "td_g7b"},
                            "parent": "inc_g4b",
                            "status": "not_adopted",
                            "fast_track": True,
                            "changes": [
                                {"path": "template/predictor.py", "added": 22, "removed": 4},
                                {"path": "template/model_tools.json", "added": 4, "removed": 0},
                            ],
                            "hypothesis": {
                                "mechanism_tags": [
                                    "control_monotonicity",
                                    "known_future_covariate_path",
                                    "evidence_gate",
                                    "residual_dynamics",
                                ],
                                "expected_direction": {"overall": "+"},
                            },
                            "decision": {
                                "adopted": False,
                                "delta": -0.0077,
                                "interval": [-0.0120, -0.0031],
                                "reason": "below_practical_delta",
                                "probe_pass_rate": 1.0,
                                "incumbent_probe_pass_rate": 1.0,
                                "required_probe_pass_rate": 0.9,
                                "tasks": [{"task": "t1", "delta": -0.0077, "passed": True}],
                                "horizons": {1: -0.006, 6: -0.009},
                            },
                        }
                    ],
                    "episodes": [],
                },
            ],
        }
        delta_ev = curate_round_deltas(full_view, 7)
        self.assertIsNotNone(delta_ev)
        ops_by_id = {op["id"]: op for op in delta_ev["ops"]}
        self.assertNotIn("exp-control_monotonicity", ops_by_id)
        self.assertNotIn("exp-known_future_covariate_path", ops_by_id)
        self.assertEqual(ops_by_id["exp-evidence_gate"]["op"], "REFUTE")
        self.assertEqual(ops_by_id["exp-evidence_gate"]["category"], "overfit_trap")
        self.assertEqual(ops_by_id["exp-residual_dynamics"]["op"], "REFUTE")
        self.assertEqual(ops_by_id["exp-residual_dynamics"]["category"], "overfit_trap")

        # Anti-hallucination verifier MUST reject LLM-curated REFUTE / overfit_trap ops
        # targeting exempt causal-invariant tags, while accepting REFUTE on modeling traps.
        proposed_ops = [
            {
                "op": "REFUTE",
                "id": "exp-control_monotonicity",
                "category": "overfit_trap",
                "mechanism_tags": ["control_monotonicity"],
                "evidence_refs": [
                    {"gen": 7, "cand": "g7b", "verdict": VERDICT_LOCAL_TO_HIDDEN_ILLUSION, "delta": -0.0077}
                ],
            },
            {
                "op": "ADD",
                "id": "exp-known_future_covariate_path",
                "title": "Known Future Covariate Path",
                "status": "refuted",
                "category": "overfit_trap",
                "mechanism_tags": ["known_future_covariate_path"],
                "evidence_refs": [
                    {"gen": 7, "cand": "g7b", "verdict": VERDICT_LOCAL_TO_HIDDEN_ILLUSION, "delta": -0.0077}
                ],
            },
            {
                "op": "REFUTE",
                "id": "exp-evidence_gate",
                "category": "overfit_trap",
                "mechanism_tags": ["evidence_gate"],
                "evidence_refs": [
                    {"gen": 7, "cand": "g7b", "verdict": VERDICT_LOCAL_TO_HIDDEN_ILLUSION, "delta": -0.0077}
                ],
            },
        ]
        accepted, rejected = verify_playbook_delta(proposed_ops, records)
        self.assertEqual([op["id"] for op in accepted], ["exp-evidence_gate"])
        self.assertEqual(len(rejected), 2)
        for rej in rejected:
            self.assertTrue(
                str(rej["reason"]).startswith("causal_invariant_exempt_from_accuracy_blame:"),
                rej,
            )

    def test_playbook_does_not_exempt_causal_invariant_when_probes_regressed_or_failed(self) -> None:
        view = {"run_id": "evo:probe_fail", "incumbent": "inc_0", "seed": {"digest": "inc_0"}, "rounds": []}
        records = [
            {
                "generation": 2,
                "name": "a",
                "label": "g2a",
                "digest": "dig_g2a",
                "parent": "inc_0",
                "adopted": False,
                "verdict": VERDICT_CONFIRMED_REGRESSION,
                "hidden_delta": -0.012,
                "interval": [-0.020, -0.004],
                "ci_crosses_zero": False,
                "reason": "probe_gate_failed:active_control",
                "probe_status": "failed",
                "probe_pass_rate": 0.50,
                "probe_delta": -0.50,
                "changed_files": ["template/predictor.py"],
                "mechanism_tags": ["control_monotonicity"],
            },
            {
                "generation": 3,
                "name": "a",
                "label": "g3a",
                "digest": "dig_g3a",
                "parent": "inc_0",
                "adopted": False,
                "verdict": VERDICT_CONFIRMED_REGRESSION,
                "hidden_delta": -0.015,
                "interval": [-0.025, -0.005],
                "ci_crosses_zero": False,
                "reason": "below_practical_delta",
                "probe_status": "passed",
                "probe_pass_rate": 0.90,
                "probe_delta": -0.10,  # regressed probes despite gate passing
                "changed_files": ["template/predictor.py"],
                "mechanism_tags": ["control_monotonicity"],
            },
        ]
        pb = build_experience_playbook(view, attribution_records=records)
        by_id = {e["id"]: e for e in pb["entries"]}
        self.assertEqual(by_id["exp-control_monotonicity"]["harmful_count"], 2)
        self.assertEqual(by_id["exp-control_monotonicity"]["status"], "refuted")

    def test_playbook_preserves_absorbed_causal_invariant_and_apply_deltas_safety(self) -> None:
        view = {
            "run_id": "evo:trunk_keep",
            "incumbent": "dig_g1a",
            "seed": {"digest": "seed_0"},
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "incumbent": "seed_0",
                    "adopted": "a",
                    "candidates": [{"name": "a", "digest": "dig_g1a", "status": "adopted"}],
                }
            ],
        }
        records = [
            {
                "generation": 1,
                "name": "a",
                "label": "g1a",
                "digest": "dig_g1a",
                "parent": "seed_0",
                "adopted": True,
                "verdict": VERDICT_CONFIRMED_WIN,
                "hidden_delta": 0.025,
                "probe_status": "passed",
                "probe_delta": 0.05,
                "changed_files": ["template/predictor.py"],
                "mechanism_tags": ["control_monotonicity"],
            },
            {
                "generation": 2,
                "name": "a",
                "label": "g2a",
                "digest": "dig_g2a",
                "parent": "dig_g1a",
                "adopted": False,
                "verdict": VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
                "hidden_delta": -0.008,
                "local_uq_delta": 0.015,
                "ci_crosses_zero": False,
                "probe_status": "passed",
                "probe_delta": 0.0,
                "changed_files": ["template/predictor.py", "template/model_tools.json"],
                "model_families": ["sciml_neural"],
                "mechanism_tags": ["control_monotonicity", "sciml_neural"],
            },
        ]
        pb = build_experience_playbook(view, attribution_records=records)
        by_id = {e["id"]: e for e in pb["entries"]}
        self.assertEqual(by_id["exp-control_monotonicity"]["status"], "absorbed_in_incumbent")
        self.assertEqual(by_id["exp-control_monotonicity"]["harmful_count"], 0)

        # Even if a legacy delta tries to REFUTE exp-control_monotonicity referencing g2a,
        # apply_playbook_deltas rejects/neutralizes it via canonical verifier + _ref_stats.
        applied, rejected_cnt = apply_playbook_deltas(
            pb["entries"],
            [
                {
                    "generation": 2,
                    "source": "curated",
                    "ops": [
                        {
                            "op": "REFUTE",
                            "id": "exp-control_monotonicity",
                            "category": "overfit_trap",
                            "mechanism_tags": ["control_monotonicity"],
                            "evidence_refs": [
                                {
                                    "gen": 2,
                                    "cand": "g2a",
                                    "verdict": VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
                                    "delta": -0.008,
                                }
                            ],
                        }
                    ],
                }
            ],
            records,
        )
        self.assertEqual(rejected_cnt, 1)
        applied_by_id = {e["id"]: e for e in applied}
        self.assertEqual(applied_by_id["exp-control_monotonicity"]["status"], "absorbed_in_incumbent")


# ---------------------------------------------------------------------------
# 2. [P1 · PF2-3] Unified pareto_modularize & loop.py new_module_lines Parity
# ---------------------------------------------------------------------------


class TestParetoModularizeUnifiedParity(unittest.TestCase):
    def test_evaluate_pareto_modularize_unified_ssot_and_backward_compat(self) -> None:
        policy = GatePolicy()
        self.assertEqual(PARETO_MODULARIZE_DEFAULT_MIN_REDUCED_WITH_NEW_MODULE, 50)

        # Exact v42_mc2_a G7a case: 614 -> 522 (-92L = -14.98%, misses 15% and 100L), +258L modules/
        common_kw: dict[str, Any] = {
            "mean_delta": 0.0002,
            "ci_lo": -0.0005,
            "incumbent_predictor_lines": 614,
            "candidate_predictor_lines": 522,
            "verified_predictor_modules_added": 1,
            "active_predictor_modules_imported": True,
            "hard_gates_passed": True,
            "score_reason": "below_practical_delta",
        }
        # Legacy caller omitting new_module_lines keeps strict backward compatibility (False).
        self.assertFalse(evaluate_pareto_modularize(policy, **common_kw))
        # new_module_lines < 100 still fails.
        self.assertFalse(evaluate_pareto_modularize(policy, new_module_lines=99, **common_kw))
        # new_module_lines >= 100 with lines_reduced >= 50 passes!
        self.assertTrue(evaluate_pareto_modularize(policy, new_module_lines=100, **common_kw))
        self.assertTrue(evaluate_pareto_modularize(policy, new_module_lines=258, **common_kw))

        # Exact lines_reduced >= 50 boundary: 49 fails, 50 passes.
        self.assertFalse(
            evaluate_pareto_modularize(
                policy,
                mean_delta=0.0,
                ci_lo=-0.0005,
                incumbent_predictor_lines=614,
                candidate_predictor_lines=565,  # lines_reduced = 49 < 50
                verified_predictor_modules_added=1,
                new_module_lines=258,
                hard_gates_passed=True,
                score_reason="below_practical_delta",
            )
        )
        self.assertTrue(
            evaluate_pareto_modularize(
                policy,
                mean_delta=0.0,
                ci_lo=-0.0005,
                incumbent_predictor_lines=614,
                candidate_predictor_lines=564,  # lines_reduced = 50
                verified_predictor_modules_added=1,
                new_module_lines=100,
                hard_gates_passed=True,
                score_reason="below_practical_delta",
            )
        )

        # inc_l < 500 MUST fail even with large new_module_lines and high reduction ratio.
        self.assertFalse(
            evaluate_pareto_modularize(
                policy,
                mean_delta=0.0,
                ci_lo=0.0,
                incumbent_predictor_lines=499,
                candidate_predictor_lines=399,
                verified_predictor_modules_added=1,
                new_module_lines=258,
                hard_gates_passed=True,
                score_reason="below_practical_delta",
            )
        )

        # Zero verified modules or hard_gates_passed=False or non-score reason MUST fail.
        self.assertFalse(
            evaluate_pareto_modularize(
                policy,
                **{**common_kw, "verified_predictor_modules_added": 0},
                new_module_lines=258,
            )
        )
        self.assertFalse(
            evaluate_pareto_modularize(
                policy,
                **{**common_kw, "hard_gates_passed": False},
                new_module_lines=258,
            )
        )
        self.assertFalse(
            evaluate_pareto_modularize(
                policy,
                **{**common_kw, "score_reason": "task_regression:t1"},
                new_module_lines=258,
            )
        )
        self.assertFalse(
            evaluate_pareto_modularize(
                policy,
                **{**common_kw, "mean_delta": -0.002},
                new_module_lines=258,
            )
        )

    def test_loop_new_module_lines_excludes_boilerplate_unimported_and_contract_tests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _write_harness_dir(root / "inc", predictor_lines=614)

            # 1) Boilerplate stub module padded to 150L and imported -> 0 active mods, 0 new_module_lines!
            cand_stub = _write_harness_dir(
                root / "cand_stub",
                predictor_lines=522,
                predictor_extra="from harness_modules.stub_mod import run as _stub_run\n",
                modules={"stub_mod": _boilerplate_module_files("stub_mod", pad_lines=150)},
            )
            self.assertEqual(Evolution._active_predictor_modules_added_stats(inc, cand_stub), (0, 0))
            self.assertEqual(
                Evolution._estimate_modularize_details(inc, cand_stub, pair_det=True),
                (614, 522, 0, 0),
            )
            # Legacy 3-tuple API preserved!
            self.assertEqual(
                Evolution._estimate_modularize_metrics(inc, cand_stub, pair_det=True),
                (614, 522, 0),
            )

            # 2) Unimported real 120L module -> 0 active mods, 0 new_module_lines!
            cand_unimported = _write_harness_dir(
                root / "cand_unimported",
                predictor_lines=522,
                modules={"unused_mod": _real_module_files("unused_mod", body_lines=120)},
            )
            self.assertEqual(Evolution._active_predictor_modules_added_stats(inc, cand_unimported), (0, 0))

            # 3) Real active 120L module + 80L contract_test.py + 150L boilerplate stub ->
            #    counts ONLY the real active module's non-test LOC (120L)!
            real_files = _real_module_files("feat_core", scope="shared", body_lines=120)
            real_files["contract_test.py"] = "\n".join(f"# test line {i}" for i in range(80)) + "\n"
            cand_mixed = _write_harness_dir(
                root / "cand_mixed",
                predictor_lines=522,
                predictor_extra=(
                    "from harness_modules.feat_core import run as _feat_run\n"
                    "from harness_modules.stub_pad import run as _stub_pad\n"
                ),
                modules={
                    "feat_core": real_files,
                    "stub_pad": _boilerplate_module_files("stub_pad", pad_lines=150),
                },
            )
            added_cnt, new_mod_l = Evolution._active_predictor_modules_added_stats(inc, cand_mixed)
            self.assertEqual(added_cnt, 1)
            self.assertEqual(new_mod_l, 120)
            self.assertEqual(
                Evolution._estimate_modularize_details(inc, cand_mixed, pair_det=True),
                (614, 522, 1, 120),
            )
            self.assertEqual(
                Evolution._estimate_modularize_metrics(inc, cand_mixed, pair_det=True),
                (614, 522, 1),
            )

    def test_loop_try_apply_pareto_modularize_new_module_lines_respects_hard_gates(self) -> None:
        gates = SuiteGates(min_delta=0.003, task_cap=0.02, max_horizon_loss=((1, 0.02),))
        policy = GatePolicy.from_suite_gates(gates)

        base_decision: dict[str, Any] = {
            "adopted": False,
            "reason": "below_practical_delta",
            "delta": 0.0001,
            "interval": [-0.0004, 0.0006],
            "basis": "stratified_bootstrap",
            "tasks": [
                {"task": "t1", "passed": True, "delta": 0.0001},
                {"task": "t2", "passed": True, "delta": 0.0001},
            ],
            "horizons": {1: 0.0001, 6: 0.0001},
            "groups": {"g1": {"tasks": 2, "delta": 0.0001}},
            "diagnostic_violations": {},
            "diagnostic_errors": {},
            "pareto_modularize_adopted": False,
        }

        # Happy path: 614 -> 522 (-92L), +258L real modules, all hard gates pass -> adopted!
        dec_ok = dict(base_decision)
        promoted = Evolution._try_apply_pareto_modularize_new_module_lines(
            dec_ok,
            policy=policy,
            gates=gates,
            incumbent_predictor_lines=614,
            candidate_predictor_lines=522,
            verified_predictor_modules_added=1,
            new_module_lines=258,
        )
        self.assertTrue(promoted)
        self.assertTrue(dec_ok["adopted"])
        self.assertEqual(dec_ok["reason"], "pareto_modularize")
        self.assertTrue(dec_ok["pareto_modularize_adopted"])

        # Hard-gate failures MUST block pareto_modularize even with new_module_lines=258.
        for label, mutate in (
            ("failed_task", lambda d: d.update(tasks=[{"task": "t1", "passed": False, "delta": -0.05}])),
            ("horizon_degraded", lambda d: d.update(horizons={1: -0.05, 6: 0.002})),
            ("diag_violation", lambda d: d.update(diagnostic_violations={"t1": 0.1})),
            ("group_regressed", lambda d: d.update(groups={"g1": {"tasks": 2, "delta": -0.01}})),
            ("probe_blocked_reason", lambda d: d.update(reason="probe_gate_failed:active_control")),
        ):
            dec_bad = dict(base_decision)
            mutate(dec_bad)
            res = Evolution._try_apply_pareto_modularize_new_module_lines(
                dec_bad,
                policy=policy,
                gates=gates,
                incumbent_predictor_lines=614,
                candidate_predictor_lines=522,
                verified_predictor_modules_added=1,
                new_module_lines=258,
            )
            self.assertFalse(res, label)
            self.assertFalse(dec_bad["adopted"], label)


# ---------------------------------------------------------------------------
# 3. [P1 · PF2-4] antipatch.py ast.For / (label, mask) Tuple Narrowing
# ---------------------------------------------------------------------------


class TestAntipatchForLoopLabelTupleNarrowing(unittest.TestCase):
    def test_zero_false_positive_on_for_loop_label_mask_tuples(self) -> None:
        schema_tokens = ["dilution_event", "inoculum_richness", "chamber_temp"]
        clean_src = textwrap.dedent(
            """\
            def fit_regimes(event, fin, vals):
                out = {}
                for reg, m in (("event", event & fin), ("calm", (~event) & fin)):
                    out[reg] = vals[m]
                for reg, mask in (("event", event & fin), ("calm", (~event) & fin)):
                    out[reg] = vals[mask]
                for reg in ("event", "calm"):
                    out.setdefault(reg, 0.0)
                regimes = [("event", event & fin), ("calm", (~event) & fin)]
                return out, regimes
            """
        )
        smells = analyze_patch_smells(clean_src, path="template/predictor.py", schema_tokens=schema_tokens)
        hardcode = [s for s in smells if s.kind == "schema_token_hardcoding"]
        self.assertEqual(hardcode, [], f"Unexpected false positives: {hardcode}")

    def test_zero_false_positive_when_for_loop_label_tuple_sits_inside_if_block(self) -> None:
        schema_tokens = ["dilution_event", "inoculum_richness", "chamber_temp"]
        nested_clean_src = textwrap.dedent(
            """\
            def fit_regimes(ok, nested, event, fin, vals):
                out = {}
                if ok:
                    for reg, m in (("event", event & fin), ("calm", (~event) & fin)):
                        out[reg] = vals[m]
                    if nested:
                        for reg in ("event", "calm"):
                            out.setdefault(reg, 0.0)
                return out
            """
        )
        smells = analyze_patch_smells(nested_clean_src, path="template/predictor.py", schema_tokens=schema_tokens)
        hardcode = [s for s in smells if s.kind == "schema_token_hardcoding"]
        self.assertEqual(hardcode, [], f"Unexpected false positives inside if-body: {hardcode}")

        # Inside If.test MUST still trigger schema_token_hardcoding!
        if_test_bad = textwrap.dedent(
            """\
            def bad_if_test(col):
                if "dilut" in ("dilut", "calm"):
                    return 1.0
                if ("dilut", "calm"):
                    return 2.0
                return 0.0
            """
        )
        bad_smells = [
            s
            for s in analyze_patch_smells(if_test_bad, path="template/predictor.py", schema_tokens=schema_tokens)
            if s.kind == "schema_token_hardcoding"
        ]
        self.assertGreaterEqual(len(bad_smells), 2, bad_smells)

    def test_real_schema_hardcoding_still_caught_in_loops_and_tuples(self) -> None:
        schema_tokens = ["dilution_event", "inoculum_richness", "chamber_temp"]

        # 1) Exact schema column name inside (label, mask) pair MUST still be caught!
        exact_col_in_pair = textwrap.dedent(
            """\
            def bad1(event, fin):
                for reg, m in (("dilution_event", event & fin),):
                    pass
            """
        )
        s1 = [
            s
            for s in analyze_patch_smells(exact_col_in_pair, path="template/predictor.py", schema_tokens=schema_tokens)
            if s.kind == "schema_token_hardcoding"
        ]
        self.assertEqual(len(s1), 1, s1)

        # 2) Schema-named loop target (`col`) iterating prefix stems MUST still be caught!
        schema_loop_var = textwrap.dedent(
            """\
            def bad2(df, m1, m2):
                for col in ("dilut", "inoc"):
                    _ = df
                for col, m in (("dilut", m1), ("inoc", m2)):
                    _ = (col, m)
            """
        )
        s2 = [
            s
            for s in analyze_patch_smells(schema_loop_var, path="template/predictor.py", schema_tokens=schema_tokens)
            if s.kind == "schema_token_hardcoding"
        ]
        self.assertGreaterEqual(len(s2), 4, s2)

        # 3) Schema-named lookup binding & regex patterns & condition membership MUST still be caught!
        other_bad = textwrap.dedent(
            """\
            SPECIAL_COLS = ("dilut", "inoc")
            COL_WEIGHTS = [("dilut", 0.5)]
            def bad3(col, event, fin):
                if col in ("dilut", "inoc"):
                    return 1.0
                for reg, m in ((r"dilut|inoc", event & fin),):
                    pass
                return 0.0
            """
        )
        s3 = [
            s
            for s in analyze_patch_smells(other_bad, path="template/predictor.py", schema_tokens=schema_tokens)
            if s.kind == "schema_token_hardcoding"
        ]
        self.assertGreaterEqual(len(s3), 4, s3)


# ---------------------------------------------------------------------------
# 4. [P1/P2 · NR-5 & NR-7b] evidence.py Hook Contract & VOI Reprobe Highlights
# ---------------------------------------------------------------------------


class TestEvidenceHookContractAndVoiReprobeHighlights(unittest.TestCase):
    def test_triage_documents_audit_submission_3arg_contract_and_no_stdout(self) -> None:
        view = {
            "run_id": "evo:hook_doc",
            "incumbent": "inc_11112222",
            "seed": {"digest": "inc_11112222"},
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "incumbent": "inc_11112222",
                    "episodes": [
                        {
                            "episode": "ep:hook1",
                            "harness": "inc_11112222",
                            "task": "t1",
                            "status": "finished",
                            "score_status": "ok",
                        }
                    ],
                }
            ],
        }
        records = {
            "ep:hook1": {
                "episode": "ep:hook1",
                "task_id": "t1",
                "harness": {"digest": "inc_11112222"},
                "start": {"local": {"score": 0.10}},
                "submissions": [{"n": 1, "local": {"score": 0.30}}],
                "scored": {"score": 0.15, "status": "ok", "start": False, "n": 1},
                "finished": {"hook_fired": False, "rescue_triggered": False},
                "notes": [],
            }
        }
        md = triage(view, records, {"inc_11112222": "g1a"})
        self.assertIn("audit(summary, selection, files) -> list[str]", md)
        self.assertIn("stdout", md)

    def test_triage_highlights_positive_delta_incumbent_voi_reprobes_without_hidden_leakage(self) -> None:
        inc_dig = "eab57556aaaa"
        old_dig = "old00000bbbb"
        view = {
            "run_id": "evo:voi_hi",
            "incumbent": inc_dig,
            "seed": {"digest": old_dig},
            "rounds": [],  # Pure fast-track / zero scored_items still surfaces VOI highlights!
            "voi_reprobes": [
                {
                    "generation": 4,
                    "incumbent": old_dig,  # Superseded incumbent -> must be excluded
                    "decision": "fast_track",
                    "positive_voi": False,
                    "task_details": {
                        "task_old": {
                            "episode": "ep:old_superseded",
                            "episode_score": 0.3500,
                            "template_score": 0.3000,
                            "episode_over_template": 0.0500,
                            "scored_start": False,
                        }
                    },
                },
                {
                    "generation": 9,
                    "incumbent": inc_dig,
                    "decision": "fast_track",
                    "positive_voi": False,
                    "task_details": {
                        "task_a": {
                            "episode": "ep:02f790bf8d8b",
                            "episode_score": 0.3124,
                            "template_score": 0.3100,
                            "episode_over_template": 0.0024,
                            "scored_start": False,
                        },
                        "task_b": {
                            "episode": "ep:neg_reg",
                            "episode_score": 0.2990,
                            "template_score": 0.3000,
                            "episode_over_template": -0.0010,
                            "scored_start": False,
                        },
                        "task_c": {
                            "episode": "ep:kept_tpl",
                            "episode_score": 0.3100,
                            "template_score": 0.3100,
                            "episode_over_template": 0.0005,
                            "scored_start": True,  # Kept template -> must be excluded
                        },
                    },
                },
            ],
        }
        records = {
            "ep:02f790bf8d8b": {
                "episode": "ep:02f790bf8d8b",
                "task_id": "task_a",
                "harness": {"digest": inc_dig},
                "start": {"local": {"score": 0.2700}},
                "submissions": [
                    {
                        "n": 1,
                        "note": "Fixed max_gap=0 gap boundary and detect_inoc tie-break",
                        "local": {"score": 0.3037},
                        "local_selection": {"delta": 0.0337},
                    }
                ],
                "notes": [
                    {
                        "kind": "finding",
                        "text": "max_gap=0 caused zero-gap segments to drop history rows",
                    }
                ],
                "scored": {
                    "score": 0.3124,
                    "status": "ok",
                    "start": False,
                    "n": 1,
                    "errors": ["ValueError: SECRET_HIDDEN_RAW_VALUE_98765"],
                },
                "finished": {},
            },
            "ep:neg_reg": {
                "episode": "ep:neg_reg",
                "task_id": "task_b",
                "harness": {"digest": inc_dig},
                "scored": {"score": 0.2990, "status": "ok", "start": False, "n": 1},
                "notes": [{"kind": "finding", "text": "Regressed on hidden"}],
            },
            "ep:old_superseded": {
                "episode": "ep:old_superseded",
                "task_id": "task_old",
                "harness": {"digest": old_dig},
                "scored": {"score": 0.3500, "status": "ok", "start": False, "n": 1},
                "notes": [{"kind": "finding", "text": "Old superseded note"}],
            },
        }

        rows = collect_positive_voi_reprobe_episodes(view, records, {inc_dig: "g6b"})
        self.assertEqual([r["episode"] for r in rows], ["ep:02f790bf8d8b"])
        self.assertAlmostEqual(rows[0]["delta_over_template"], 0.0024, places=6)
        self.assertAlmostEqual(rows[0]["local_delta"], 0.0337, places=6)
        self.assertIn("max_gap=0", rows[0]["note"])
        self.assertNotIn("SECRET_HIDDEN_RAW_VALUE_98765", rows[0]["note"])

        md = triage(view, records, {inc_dig: "g6b"})
        self.assertIn("VOI 复测正向发现", md)
        self.assertIn("ep:02f790bf8d8b", md)
        self.assertIn("+0.0024", md)
        self.assertIn("+0.0337", md)
        self.assertIn("max_gap=0", md)
        self.assertIn("evidence/episodes/ep-02f790bf8d8b/submission/", md)
        self.assertNotIn("ep:neg_reg", md)
        self.assertNotIn("ep:kept_tpl", md)
        self.assertNotIn("ep:old_superseded", md)
        self.assertNotIn("SECRET_HIDDEN_RAW_VALUE_98765", md)

    def test_write_evidence_folds_voi_reprobe_episodes_into_triage_and_lessons(self) -> None:
        inc_dig = "eab57556cccc"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = Ledger(root / "ledger.sqlite")
            try:
                ep_id = "ep:voi_harvest_1"
                ledger.append(
                    ep_id,
                    "episode_started",
                    {
                        "task_id": "task_a",
                        "harness": {"digest": inc_dig},
                        "model": "test-model",
                        "start": {"local": {"score": 0.2800, "status": "ok"}},
                    },
                )
                ledger.append(
                    ep_id,
                    "episode_note",
                    {"kind": "finding", "text": "Fixed tie-break bug when two candidates have equal score"},
                )
                ledger.append(
                    ep_id,
                    "episode_submitted",
                    {
                        "n": 1,
                        "accepted": True,
                        "note": "Surgical tie-break fix on incumbent module",
                        "local": {"score": 0.3050, "status": "ok"},
                        "local_selection": {"delta": 0.0250},
                    },
                )
                ledger.append(
                    ep_id,
                    "episode_scored",
                    {
                        "score": 0.3150,
                        "status": "ok",
                        "start": False,
                        "n": 1,
                        "errors": ["RuntimeError: SECRET_HIDDEN_LEAK_TOKEN"],
                    },
                )
                ledger.append(ep_id, "episode_finished", {"tokens": 1000, "seconds": 12.0})

                view = {
                    "run_id": "evo:voi_e2e",
                    "incumbent": inc_dig,
                    "seed": {"digest": "seed_old"},
                    "config": {},
                    "rounds": [],
                    "voi_reprobes": [
                        {
                            "generation": 9,
                            "incumbent": inc_dig,
                            "decision": "fast_track",
                            "positive_voi": False,
                            "episodes": [
                                {
                                    "episode": ep_id,
                                    "task": "task_a",
                                    "harness": inc_dig,
                                    "score": 0.3150,
                                    "scored_start": False,
                                }
                            ],
                            "task_details": {
                                "task_a": {
                                    "episode": ep_id,
                                    "episode_score": 0.3150,
                                    "template_score": 0.3100,
                                    "episode_over_template": 0.0050,
                                    "scored_start": False,
                                }
                            },
                        }
                    ],
                }
                out_dir = root / "evidence"
                write_evidence(
                    out_dir,
                    ledger=ledger,
                    view=view,
                    tasks=["task_a"],
                    names={inc_dig: "g6b"},
                )
                triage_txt = (out_dir / "triage.md").read_text(encoding="utf-8")
                lessons_txt = (out_dir / "lessons.md").read_text(encoding="utf-8")
                self.assertIn(ep_id, triage_txt)
                self.assertIn("+0.0050", triage_txt)
                self.assertIn("Surgical tie-break fix", triage_txt)
                self.assertNotIn("SECRET_HIDDEN_LEAK_TOKEN", triage_txt)
                self.assertIn("Fixed tie-break bug", lessons_txt)
                self.assertTrue((out_dir / "episodes" / "ep-voi_harvest_1" / "summary.md").is_file())
            finally:
                ledger.close()


if __name__ == "__main__":
    unittest.main()
