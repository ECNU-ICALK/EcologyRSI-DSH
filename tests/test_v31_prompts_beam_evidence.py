"""V31 Pillar 4 (WS-4) regression tests for prompts, beam charters, evidence caps, and seed instructions.

Verifies:
1. ``src/ecogym/evolution/evolver.md``: de-prescribed scientific tone, length <= 4,200c (target 3,400-3,900c),
   zero obsolete monolith/gate threats or rigid formulas, accurate V31 dual-loop co-evolution & Mode B pointers,
   and zero domain/external-library/brand leaks.
2. ``src/ecogym/harness/seed/instructions.md``: restored domain-agnostic scientific inner-agent playbook within
   [2,000c, 2,600c], zero ``instruction_warnings`` across all selection policies, and zero forbidden terms.
3. ``src/ecogym/evolution/beam.py``: softened complementary diversity charters and brief wording permitting
   cross-axis synthesis when evidence warrants, while preserving exact schema keys and frontier rendering.
4. ``src/ecogym/evolution/evidence.py``: ``MAX_ARCHIVE_ROUNDS == 8`` and ``MAX_ARCHIVE_BYTES == 50_000``,
   verified end-to-end against ``archive()`` on multi-generation and oversized synthetic views.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import unittest
from pathlib import Path
from typing import Any

from ecogym.episodes.tools import (
    DEFAULT_LOCAL_SELECTION,
    SINGLE_WINDOW_SELECTION,
    WALK_FORWARD_SELECTION,
    instruction_warnings,
)
from ecogym.evolution import beam, evidence
from ecogym.evolution.evolver import METHOD_RESEARCH_MARKER
from ecogym.harness import seed as load_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
EVOLVER_MD_PATH = REPO_ROOT / "src" / "ecogym" / "evolution" / "evolver.md"
SEED_DIR = REPO_ROOT / "src" / "ecogym" / "harness" / "seed"
SEED_INSTRUCTIONS_PATH = SEED_DIR / "instructions.md"
BUILD_SCRIPT_PATH = REPO_ROOT / "scripts" / "build_colab_release.py"


def _load_build_release_module() -> Any:
    mod_name = "_v31_build_colab_release"
    spec = importlib.util.spec_from_file_location(mod_name, BUILD_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_BUILD_RELEASE = _load_build_release_module()
FORBIDDEN_DOMAIN_TERMS: tuple[str, ...] = tuple(_BUILD_RELEASE.FORBIDDEN_DOMAIN_TERMS)
FORBIDDEN_EXT_LIB_TERMS: tuple[str, ...] = tuple(_BUILD_RELEASE.FORBIDDEN_EXT_LIB_TERMS)
FORBIDDEN_BRAND_TOKENS: tuple[str, ...] = (
    "chronos",
    "timesfm",
    "tirex",
    "tabpfn",
    "tabicl",
    "moirai",
    "lag-llama",
    "forecast_tsfm",
    "probe_pretrained_model",
)
HISTORICAL_TEMPLATE_LEAKS: tuple[str, ...] = (
    "vpd",
    "dewpoint",
    "vapor_pressure",
    "n_uninoculated",
    "extinct species",
    "profile_shrink",
    "_pick_exog",
    "exog_hints",
    "runpos",
    "direct_w",
    "w_direct",
    "结构零门控",
    "periodic dilution",
    "dilution_next_1d",
    "triage.md:h=24",
)


def _find_forbidden_matches(text: str, terms: tuple[str, ...]) -> list[str]:
    return [term for term in terms if re.search(re.escape(term), text, re.IGNORECASE)]


class TestV31EvolverPromptDePrescription(unittest.TestCase):
    """V31 Pillar 4.1: evolver.md size ceiling, de-prescription, accuracy, and core purity."""

    def setUp(self) -> None:
        self.text = EVOLVER_MD_PATH.read_text(encoding="utf-8")

    def test_evolver_md_length_within_v31_target_and_ceiling(self) -> None:
        n_chars = len(self.text)
        self.assertLessEqual(n_chars, 4200, f"evolver.md exceeded hard 4200c ceiling: {n_chars}")
        self.assertGreaterEqual(n_chars, 3400, f"evolver.md unexpectedly short (< 3400c): {n_chars}")
        self.assertLessEqual(n_chars, 3900, f"evolver.md outside V31 target band 3400-3900c: {n_chars}")

    def test_evolver_md_removes_obsolete_gate_threats_and_prescribed_formulas(self) -> None:
        obsolete_strings = (
            "550",
            "600",
            "650",
            "850",
            "force_template_only",
            "FRONTIER_DROP",
            "HARD_OVERLAP_EDITS",
            "四项第一性原理",
            "y_anchor + r_action_sign_constrained",
            "fit_tabular('realmlp'|'tabm')",
            "PRED_VENV",
            "AutoGluon",
            "anchoring_risk_warning",
        )
        for token in obsolete_strings:
            with self.subTest(obsolete=token):
                self.assertNotIn(token, self.text)

    def test_evolver_md_core_purity_zero_domain_extlib_or_brand_leaks(self) -> None:
        self.assertEqual(_find_forbidden_matches(self.text, FORBIDDEN_DOMAIN_TERMS), [])
        self.assertEqual(_find_forbidden_matches(self.text, FORBIDDEN_EXT_LIB_TERMS), [])
        self.assertEqual(_find_forbidden_matches(self.text, FORBIDDEN_BRAND_TOKENS), [])
        self.assertEqual(_find_forbidden_matches(self.text, HISTORICAL_TEMPLATE_LEAKS), [])

    def test_evolver_md_preserves_principles_coevolution_rules_and_markers(self) -> None:
        required_snippets = (
            "未见任务",
            "封存时期",
            "反事实",
            "冷启动",
            "强在任",
            "外生驱动",
            "evidence/triage.md",
            "evidence/experience_bank.md",
            "evidence/data_atlas.md",
            'screen_templates(variants, scope="fast")',
            'screen_templates(variants, scope="full")',
            "walk_forward_gain",
            "blend_uq_gain",
            "err_corr",
            "40 行",
            "15 行",
            "可观测数据结构工况",
            "配对随机内循环实测",
            "禁止在 `instructions.md` 中注入无条件提前 `keep_start`",
            "TASK.md",
            "保留起始模板",
            "check_candidate",
            "1..h",
            "EVOLVE.md",
            "evidence/train_prefix_schema.json",
            "train_standalone_model",
            "fit_custom_model",
            "template/model_tools.json",
            "template/ecotk/",
            "ecotk.models",
            "## 平台期策略",
            METHOD_RESEARCH_MARKER,
            "## 公开方法调研",
        )
        for snippet in required_snippets:
            with self.subTest(required=snippet):
                self.assertIn(snippet, self.text)


class TestV31SeedInstructionsRestoration(unittest.TestCase):
    """V31 Pillar 4.3: scientific seed/instructions.md within [2000c, 2600c] with zero warnings."""

    def setUp(self) -> None:
        self.text = SEED_INSTRUCTIONS_PATH.read_text(encoding="utf-8")

    def test_seed_instructions_length_within_v31_bounds(self) -> None:
        n_chars = len(self.text)
        self.assertGreaterEqual(n_chars, 2000, f"seed/instructions.md too short (< 2000c): {n_chars}")
        self.assertLessEqual(n_chars, 2600, f"seed/instructions.md too long (> 2600c): {n_chars}")

    def test_seed_instructions_pass_instruction_warnings_with_zero_warnings(self) -> None:
        installed_seed = load_seed()
        for label, root in (("source_seed", SEED_DIR), ("installed_seed", installed_seed.root)):
            for policy in (WALK_FORWARD_SELECTION, DEFAULT_LOCAL_SELECTION, SINGLE_WINDOW_SELECTION):
                with self.subTest(root=label, policy=policy):
                    self.assertEqual(instruction_warnings(root, local_selection=policy), [])

    def test_seed_instructions_zero_forbidden_terms(self) -> None:
        self.assertEqual(_find_forbidden_matches(self.text, FORBIDDEN_DOMAIN_TERMS), [])
        self.assertEqual(_find_forbidden_matches(self.text, FORBIDDEN_EXT_LIB_TERMS), [])
        self.assertEqual(_find_forbidden_matches(self.text, FORBIDDEN_BRAND_TOKENS), [])
        self.assertEqual(_find_forbidden_matches(self.text, HISTORICAL_TEMPLATE_LEAKS), [])

    def test_seed_instructions_cover_scientific_playbook_elements(self) -> None:
        required_snippets = (
            "TASK.md",
            "skills/",
            "skill",
            "data/start_eval.json",
            "data/profile.md",
            "data/history.csv",
            "known_future_columns",
            "1..h",
            "submission/ecotk/backtest.py",
            "evaluate_local",
            "local_selection.passed",
            "submit",
            "反事实探针",
            "洁净重写逃生阀",
            "notes/start_backup/",
            "keep_start",
            "[有效]",
            "[无效]",
            "note",
            "minutes_left",
            "20%",
            "15%",
            "notes/",
        )
        for snippet in required_snippets:
            with self.subTest(required=snippet):
                self.assertIn(snippet, self.text)


class TestV31BeamSoftDiversityCharters(unittest.TestCase):
    """V31 Pillar 4.2: softened beam charters & brief while preserving schema and frontier semantics."""

    PROHIBITIVE_TOKENS = ("严禁", "禁止侵入", "强制错位")

    def test_default_axes_have_no_exclusionary_prohibitions(self) -> None:
        for dim_id, label, directive in beam.DEFAULT_ORTHOGONAL_MECHANISM_AXES:
            for bad in self.PROHIBITIVE_TOKENS:
                with self.subTest(dim=dim_id, bad=bad):
                    self.assertNotIn(bad, label)
                    self.assertNotIn(bad, directive)

    def test_assign_beam_branch_charters_soft_wording_and_schema_preserved(self) -> None:
        cov = {
            "rows": [
                {
                    "dimension": "regularization_loss",
                    "label": "正则",
                    "candidates": 5,
                    "screen_variants": 15,
                    "wins": 1,
                },
                {
                    "dimension": "representation_features",
                    "label": "特征",
                    "candidates": 0,
                    "screen_variants": 0,
                    "wins": 0,
                },
                {
                    "dimension": "model_family",
                    "label": "模型族",
                    "candidates": 0,
                    "screen_variants": 0,
                    "wins": 0,
                },
            ],
            "blind_spots": ["representation_features", "model_family"],
            "under_explored": ["representation_features", "model_family"],
        }
        parents = [
            {"digest": "g3a", "label": "g3a", "role": "incumbent"},
            {"digest": "g3a", "label": "g3a#explore", "role": "incumbent_fork"},
        ]
        charters = beam.assign_beam_branch_charters(
            2,
            parents=parents,
            incumbent_digest="g3a",
            coverage_audit=cov,
            fast_track_active=True,
            model_tools_enabled=True,
        )
        self.assertEqual(len(charters), 2)
        expected_keys = {
            "branch_index",
            "dimension",
            "label",
            "directive",
            "incumbent_fork",
            "excluded_dimensions",
            "markdown",
        }
        for idx, ch in enumerate(charters):
            self.assertEqual(set(ch.keys()), expected_keys)
            self.assertEqual(ch["branch_index"], idx)
            self.assertIsInstance(ch["excluded_dimensions"], list)
            self.assertEqual(len(ch["excluded_dimensions"]), 1)
            md = ch["markdown"]
            self.assertIn("建议优先主攻方向", md)
            self.assertIn("并行兄弟分支侧重", md)
            self.assertIn("跨轴", md)
            for bad in self.PROHIBITIVE_TOKENS:
                self.assertNotIn(bad, md)

        self.assertNotEqual(charters[0]["dimension"], charters[1]["dimension"])
        self.assertEqual(charters[0]["excluded_dimensions"], [charters[1]["dimension"]])
        self.assertEqual(charters[1]["excluded_dimensions"], [charters[0]["dimension"]])
        self.assertFalse(charters[0]["incumbent_fork"])
        self.assertTrue(charters[1]["incumbent_fork"])
        self.assertIn("同源在任分叉互补侧重", charters[1]["markdown"])

    def test_render_beam_brief_soft_wording_allows_cross_axis_and_preserves_structure(self) -> None:
        frontier = [
            {
                "digest": "d_inc",
                "label": "g2a",
                "role": "incumbent",
                "score": 0.25,
                "delta": 0.0,
            },
            {
                "digest": "d_e1",
                "label": "g2b",
                "role": "elite",
                "score": 0.245,
                "delta": -0.005,
                "horizon_deltas": {"1": 0.012, "6": -0.008},
            },
        ]
        charters = beam.assign_beam_branch_charters(
            2, parents=frontier, incumbent_digest="d_inc", fast_track_active=True
        )
        for idx in (0, 1):
            brief = beam.render_beam_brief(
                generation=3,
                branch_index=idx,
                total_branches=2,
                parent=frontier[idx],
                frontier=frontier,
                branch_quota=1,
                beam_width=2,
                fast_track_active=True,
                incumbent_digest="d_inc",
                incumbent_local_score=0.25,
                branch_charter=charters[idx],
            )
            self.assertIn("Top-2 束进化", brief)
            self.assertIn(f"分支 {idx + 1}/2", brief)
            self.assertIn("本分支互补探索侧重", brief)
            self.assertIn("跨分支分时距互补杂交", brief)
            self.assertIn("跨轴", brief)
            self.assertNotIn("请**仅修改 `template/`**", brief)
            for bad in self.PROHIBITIVE_TOKENS:
                self.assertNotIn(bad, brief)


class TestV31EvidenceArchiveCaps(unittest.TestCase):
    """V31 Pillar 4.2: MAX_ARCHIVE_ROUNDS == 8 and MAX_ARCHIVE_BYTES == 50_000."""

    def test_archive_constants_match_v31_targets(self) -> None:
        self.assertEqual(evidence.MAX_ARCHIVE_ROUNDS, 8)
        self.assertEqual(evidence.MAX_ARCHIVE_BYTES, 50_000)

    def test_archive_truncates_rounds_to_8_and_bounds_utf8_bytes_to_50kb(self) -> None:
        rounds = []
        big_proposal = ("# 候选提案\n\n" + "跨任务双折与探针实验证据详细分析。" * 60 + "\n")
        for g in range(1, 16):
            rounds.append({
                "generation": g,
                "finished": True,
                "incumbent": f"inc_{g:02d}_abcdef1234",
                "incumbent_after": f"inc_{g:02d}_abcdef1234",
                "evolver": {"status": "finished"},
                "candidates": [
                    {
                        "name": "a",
                        "digest": f"cand_{g:02d}_a_12345678",
                        "status": "not_adopted",
                        "summary": f"第 {g} 代候选 a 摘要 " + ("细节" * 40),
                        "proposal": big_proposal,
                        "changes": [{"path": "template/predictor.py", "status": "modified", "added": 20, "removed": 5}],
                        "decision": {
                            "adopted": False,
                            "delta": -0.001,
                            "interval": [-0.01, 0.008],
                            "reason": "below_practical_delta",
                            "tasks": [{"task": "t0", "delta": -0.001, "candidate": 0.20, "incumbent": 0.201}],
                            "horizons": {"1": -0.001},
                        },
                    },
                    {
                        "name": "b",
                        "digest": f"cand_{g:02d}_b_12345678",
                        "status": "not_adopted",
                        "summary": f"第 {g} 代候选 b 摘要 " + ("细节" * 40),
                        "proposal": big_proposal,
                        "changes": [{"path": "template/predictor.py", "status": "modified", "added": 18, "removed": 4}],
                        "decision": {
                            "adopted": False,
                            "delta": -0.002,
                            "interval": [-0.012, 0.007],
                            "reason": "below_practical_delta",
                            "tasks": [{"task": "t0", "delta": -0.002, "candidate": 0.199, "incumbent": 0.201}],
                            "horizons": {"1": -0.002},
                        },
                    },
                ],
                "notes": [{"kind": "lesson", "text": f"第 {g} 代经验笔记：" + ("跨组验证结论。" * 50)}],
            })

        view = {"seed": {"digest": "seed_00000000", "name": "seed"}, "incumbent": "inc_15_abcdef1234", "rounds": rounds}
        rendered = evidence.archive(view, records={}, archived={})
        rendered_bytes = len(rendered.encode("utf-8"))

        self.assertLessEqual(rendered_bytes, 50_000, f"archive.md exceeded 50KB cap: {rendered_bytes} bytes")
        self.assertIn("最近 8 个已完成代数明细（较早 7 代已汇总", rendered)
        self.assertNotIn("## 第 1 代", rendered)
        self.assertNotIn("## 第 7 代", rendered)
        self.assertIn("## 第 8 代", rendered)


if __name__ == "__main__":
    unittest.main()
