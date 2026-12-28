"""V37 WS-2 tests: anti-patch advisories, gain concentration, VEEL root-cause attribution,
evidence/modules.md rendering, and anti-patching prompts."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ecogym.evolution.antipatch import (
    CAPABILITY_FORMS,
    ROOT_CAUSE_CLASSES,
    PatchSmell,
    analyze_patch_smells,
    compute_gain_concentration,
    format_patch_smells,
    validate_attribution_fields,
)
from ecogym.evolution.evidence import render_modules_evidence, write_evidence
from ecogym.evolution.evolver import PROPOSAL_MIN, _proposal_body_text
from ecogym.evolution.experience import (
    PROPOSAL_FRONTMATTER_TEMPLATE,
    VERDICT_CONFIRMED_WIN,
    VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
    HypothesisSpec,
    attribution_warnings,
    build_attribution_records,
    build_experience_artifacts,
    extract_change_profile,
    hypothesis_warnings,
    parse_hypothesis,
    render_attribution_ledger,
    render_capability_transfer_summary,
)
from ecogym.evolution.pareto import operator_schedule_section
from ecogym.kernel.ledger import Ledger

REPO_ROOT = Path(__file__).resolve().parents[2]
EVOLVER_MD_PATH = REPO_ROOT / "src" / "ecogym" / "evolution" / "evolver.md"


class TestV37PatchSmellsAndConcentration(unittest.TestCase):
    """AST patch-smell advisory checks & cross-task gain concentration telemetry."""

    def test_analyze_patch_smells_detects_all_four_classes(self) -> None:
        src = (
            "def forecast(history, spec, h):\n"
            "    targets = spec['targets']\n"
            "    horizons = spec['horizons']\n"
            "    if len(targets) == 4:\n"
            "        scale = 0.5\n"
            "    if horizons == [1, 6, 24]:\n"
            "        scale = 0.7\n"
            "    if h == 1:\n"
            "        w = 0.8\n"
            "    elif h == 6:\n"
            "        w = 0.4\n"
            "    elif h == 24:\n"
            "        w = 0.15\n"
            "    else:\n"
            "        w = 0.1\n"
            "    for col in spec['columns']:\n"
            "        if 'flux_index' in col:\n"
            "            w *= 1.2\n"
            "    try:\n"
            "        out = w * 2.0\n"
            "    except Exception:\n"
            "        return baseline\n"
            "    return out\n"
        )
        smells = analyze_patch_smells(src, path="template/predictor.py", target_stems=("flux_index", "biomass_rate"))
        kinds = {s.kind for s in smells}
        self.assertIn("schema_fingerprint_branch", kinds)
        self.assertIn("literal_horizon_ladder", kinds)
        self.assertIn("single_stem_branch", kinds)
        self.assertIn("silent_fallback_swallow", kinds)
        self.assertTrue(all(isinstance(s, PatchSmell) and s.path == "template/predictor.py" for s in smells))

        # Formatting respects limit and appends summary line when truncated
        formatted = format_patch_smells(smells, limit=2)
        self.assertEqual(len(formatted), 3)
        self.assertIn("patch_smell:summary", formatted[-1])

    def test_analyze_patch_smells_added_lines_filtering_ignores_untouched_legacy_code(self) -> None:
        src = (
            "def legacy_fn(spec, h):\n"          # L1
            "    if len(spec['targets']) == 3:\n"  # L2 - untouched legacy smell
            "        return 1.0\n"                # L3
            "    try:\n"                          # L4
            "        return 2.0\n"                # L5
            "    except Exception:\n"             # L6 - untouched legacy smell
            "        pass\n"                      # L7
            "def new_clean_fn(h, season):\n"      # L8 - newly added clean code
            "    decay = 1.0 / (1.0 + h / max(1, season))\n"  # L9
            "    return decay\n"                  # L10
        )
        # Only lines 8..10 were added -> zero smells reported
        self.assertEqual(analyze_patch_smells(src, path="predictor.py", added_lines={8, 9, 10}), [])
        # Only line 6 touched -> only silent_fallback_swallow reported
        only_exc = analyze_patch_smells(src, path="predictor.py", added_lines={6, 7})
        self.assertEqual([s.kind for s in only_exc], ["silent_fallback_swallow"])

    def test_analyze_patch_smells_clean_generalizable_code_has_zero_smells(self) -> None:
        clean_src = (
            "import logging\n"
            "import math\n"
            "logger = logging.getLogger(__name__)\n\n"
            "def adaptive_shrink(history, spec, h):\n"
            "    targets = spec.get('targets') or []\n"
            "    if len(targets) == 0:\n"
            "        return {}\n"
            "    season = max(1, int(spec.get('season_steps') or 1))\n"
            "    weight = math.exp(-float(h) / float(season))\n"
            "    try:\n"
            "        val = weight * float(history[-1])\n"
            "    except ValueError as exc:\n"
            "        logger.warning('invalid history value: %s', exc)\n"
            "        raise\n"
            "    return {t: val for t in targets}\n"
        )
        smells = analyze_patch_smells(clean_src, path="modules/shrink/impl.py", target_stems=("flux_index",))
        self.assertEqual(smells, [])

    def test_compute_gain_concentration_balanced_vs_single_task_patch_spike(self) -> None:
        balanced = compute_gain_concentration(
            {"t1": 0.012, "t2": 0.010, "t3": 0.011, "t4": 0.009},
            group_gains={"g1": 0.011, "g2": 0.010},
        )
        self.assertEqual(balanced["total_tasks"], 4)
        self.assertEqual(balanced["positive_tasks"], 4)
        self.assertEqual(balanced["negative_tasks"], 0)
        self.assertLess(float(balanced["top1_share"]), 0.35)
        self.assertFalse(balanced["is_concentrated_patch_risk"])
        self.assertIsNone(balanced["warning"])

        # Single-task spike dominates >= 75% of all positive gain
        spike = compute_gain_concentration(
            {"t1": 0.080, "t2": 0.004, "t3": -0.002, "t4": -0.005},
            group_gains={"g1": 0.042, "g2": -0.0035},
        )
        self.assertEqual(spike["top1_task"], "t1")
        self.assertGreaterEqual(float(spike["top1_share"]), 0.90)
        self.assertEqual(spike["positive_groups"], 1)
        self.assertEqual(spike["total_groups"], 2)
        self.assertTrue(spike["is_concentrated_patch_risk"])
        self.assertIsNotNone(spike["warning"])
        self.assertIn("t1", str(spike["warning"]))

        # Multi-group concentration even when top1_share < 0.75 (2 tasks in g1 positive, g2 negative)
        group_conc = compute_gain_concentration(
            {"t1": 0.020, "t2": 0.020, "t3": -0.004, "t4": -0.003},
            group_gains={"g1": 0.020, "g2": -0.0035},
        )
        self.assertLess(float(group_conc["top1_share"]), 0.75)
        self.assertTrue(group_conc["is_concentrated_patch_risk"])
        self.assertIn("1/2", str(group_conc["warning"]))

        # Fewer than 3 tasks never false-flags concentration risk
        small = compute_gain_concentration({"t1": 0.05, "t2": 0.0})
        self.assertFalse(small["is_concentrated_patch_risk"])

    def test_validate_attribution_fields_complete_vs_incomplete_and_symptom_only(self) -> None:
        complete = HypothesisSpec(
            has_frontmatter=True,
            observed_failure="长时距在多组分段面板上持续外推偏移",
            root_cause_class="nonstationarity_drift",
            root_cause="滞后窗口跨越分段边界且存在单调累计趋势项导致均值漂移",
            generalizable_capability="分段边界隔离与单调累计列自动一阶差分规则模块",
            capability_form="code_module",
            why_not_patch="仅依赖 segment_id 元数据与统计单调性检验，换列名与换尺度严格不变",
            transfer_scope="任意含 segment_id 或单调累计协变量的时序与面板任务",
            has_attribution_fields=True,
        )
        self.assertEqual(validate_attribution_fields(complete), [])

        bad = HypothesisSpec(
            has_frontmatter=True,
            root_cause_class="not_a_real_class",
            root_cause="修复报错",
            generalizable_capability="",
            capability_form="code_module",
            why_not_patch="仅针对单任务打补丁",
            transfer_scope="",
            has_attribution_fields=True,
        )
        warns = validate_attribution_fields(bad)
        self.assertTrue(any("root_cause_class" in w for w in warns))
        self.assertTrue(any("root_cause" in w for w in warns))
        self.assertTrue(any("generalizable_capability" in w for w in warns))
        self.assertTrue(any("why_not_patch" in w for w in warns))
        self.assertTrue(any("transfer_scope" in w for w in warns))


class TestV37ExperienceAttributionAndLedger(unittest.TestCase):
    """HypothesisSpec v2 parsing, backward compatibility, warnings, and VEEL ledger/bank summaries."""

    def test_parse_v37_frontmatter_and_legacy_v36_backward_compatibility(self) -> None:
        v37_prop = (
            "---\n"
            "base: incumbent\n"
            "evidence_refs: [triage.md, data_atlas.md]\n"
            'observed_failure: "多任务短时距外生响应方向偶发反转"\n'
            "root_cause_class: control_monotonicity\n"
            'root_cause: "残差混合未区分主动控制行与中性行导致控制响应被稀释"\n'
            'generalizable_capability: "基于角色元数据的保号残差约束模块"\n'
            "capability_form: code_module\n"
            'why_not_patch: "纯角色驱动与无量纲符号约束，跨未见任务与换列名严格不变"\n'
            'transfer_scope: "任意声明 known_future_roles 含 action 的受控预测任务"\n'
            "mechanism_tags: [code_capability_module]\n"
            "edit_scope: [code_module]\n"
            "expected_direction: {overall: '+', h1: '+'}\n"
            "expected_groups: {all: '+'}\n"
            'falsification: "若主动控制探针通过率或跨组双折均分未提升则推翻"\n'
            "ablation_variants: []\n"
            "---\n"
            "# 候选 a\n\n基于根因抽取保号约束代码模块。\n"
        )
        spec = parse_hypothesis(v37_prop)
        self.assertTrue(spec.has_frontmatter)
        self.assertTrue(spec.has_attribution_fields)
        self.assertEqual(spec.root_cause_class, "control_monotonicity")
        self.assertEqual(spec.capability_form, "code_module")
        self.assertIn("角色元数据", spec.generalizable_capability)
        self.assertIn("known_future_roles", spec.transfer_scope)
        self.assertEqual(hypothesis_warnings(v37_prop, template_mechanisms=spec.mechanism_tags), [])
        self.assertEqual(attribution_warnings(v37_prop), [])

        # Untouched V37 PROPOSAL_FRONTMATTER_TEMPLATE keeps stripped body < PROPOSAL_MIN
        untouched = (
            PROPOSAL_FRONTMATTER_TEMPLATE.format(base="incumbent")
            + "\n# 候选 a\n\n## 起点\n\n## 改了什么\n\n## 依据\n\n## 预期\n\n## 风险\n"
        )
        self.assertLess(len(_proposal_body_text(untouched)), PROPOSAL_MIN)
        # Filling body without filling V37 attribution fields triggers V37 advisories
        incomplete_v37 = (
            PROPOSAL_FRONTMATTER_TEMPLATE.format(base="incumbent")
            + "\n# 候选 a\n\n"
            + "本次尝试了若干改动来观察效果。" * 8
        )
        inc_warns = hypothesis_warnings(incomplete_v37)
        self.assertTrue(any("root_cause_class" in w for w in inc_warns))
        self.assertTrue(any("why_not_patch" in w for w in inc_warns))

        # Legacy V36 complete frontmatter stays warning-free by default; warns with require_attribution=True
        legacy_v36 = (
            "---\n"
            "base: incumbent\n"
            "evidence_refs: [triage.md]\n"
            "mechanism_tags: [cross_target_coupling]\n"
            "edit_scope: [template_feature]\n"
            "expected_direction: {overall: '+'}\n"
            "expected_groups: {all: '+'}\n"
            'falsification: "若隐藏期增益为负则推翻"\n'
            "ablation_variants: []\n"
            "---\n"
            "# 候选 a\n\n旧版 V36 格式提案正文足够长。\n"
        )
        legacy_spec = parse_hypothesis(legacy_v36)
        self.assertFalse(legacy_spec.has_attribution_fields)
        self.assertEqual(legacy_spec.root_cause_class, "")
        self.assertEqual(hypothesis_warnings(legacy_v36, template_mechanisms=legacy_spec.mechanism_tags), [])
        self.assertTrue(
            hypothesis_warnings(
                legacy_v36,
                template_mechanisms=legacy_spec.mechanism_tags,
                require_attribution=True,
            )
        )

    def test_extract_change_profile_recognizes_modules_as_non_prose_code_module(self) -> None:
        changes = [
            {"path": "modules/drift_guard/module.toml", "status": "added", "patch": '+id = "drift_guard"\n'},
            {"path": "modules/drift_guard/impl.py", "status": "added", "patch": "+def run(x): return x\n"},
            {"path": "instructions.md", "status": "changed", "patch": "+使用 drift_guard 模块\n"},
        ]
        prof = extract_change_profile(changes, summary="新增漂移门控能力模块")
        self.assertFalse(prof["is_prose_only"])
        self.assertIn("code_module", prof["edit_scopes"])
        self.assertIn("code_capability_module", prof["mechanism_tags"])

    def test_attribution_ledger_and_experience_bank_render_capability_transfer_summary(self) -> None:
        prop_mod = (
            "---\n"
            "base: incumbent\n"
            "evidence_refs: [data_atlas.md]\n"
            "root_cause_class: nonstationarity_drift\n"
            'root_cause: "累计外生列跨期漂移"\n'
            'generalizable_capability: "自动累计列差分规则模块"\n'
            "capability_form: code_module\n"
            'why_not_patch: "基于统计单调性自动判定，不依赖列名"\n'
            'transfer_scope: "任意存在单调累计协变量的时序任务"\n'
            "mechanism_tags: [code_capability_module]\n"
            "expected_direction: {overall: '+'}\n"
            'falsification: "若多组隐藏期未正向则推翻"\n'
            "---\n正文\n"
        )
        prop_tpl = (
            "---\n"
            "base: incumbent\n"
            "evidence_refs: [triage.md]\n"
            "root_cause_class: variance_overfit\n"
            'root_cause: "单窗阈值过拟合"\n'
            'generalizable_capability: "树深正则调整"\n'
            "capability_form: template_model\n"
            'why_not_patch: "统一作用于所有树学习器"\n'
            "mechanism_tags: [gbdt]\n"
            "expected_direction: {overall: '+'}\n"
            'falsification: "若隐藏期反转则推翻"\n'
            "---\n正文\n"
        )
        view = {
            "run_id": "evo:v37-test",
            "seed": {"digest": "d_seed", "name": "seed"},
            "incumbent": "d_g1a",
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "incumbent": "d_seed",
                    "incumbent_after": "d_g1a",
                    "adopted": "a",
                    "episodes": [],
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d_g1a",
                            "parent": "d_seed",
                            "status": "adopted",
                            "summary": "封装通用累计列差分模块",
                            "proposal": prop_mod,
                            "changes": [
                                {"path": "modules/drift_diff/impl.py", "patch": "+def run(x): return x\n"},
                            ],
                            "smoke": {"score": 0.25, "incumbent_score": 0.22},
                            "decision": {
                                "adopted": True,
                                "delta": 0.022,
                                "reason": "adopted",
                                "interval": [0.01, 0.03],
                                "tasks": [
                                    {"task": "t1", "delta": 0.025},
                                    {"task": "t2", "delta": 0.019},
                                ],
                            },
                        },
                        {
                            "name": "b",
                            "digest": "d_g1b",
                            "parent": "d_seed",
                            "status": "not_adopted",
                            "summary": "模板树深度微调",
                            "proposal": prop_tpl,
                            "changes": [
                                {"path": "template/predictor.py", "patch": "+max_depth = 7\n"},
                            ],
                            "smoke": {"score": 0.26, "incumbent_score": 0.22},
                            "decision": {
                                "adopted": False,
                                "delta": -0.012,
                                "reason": "negative_gain",
                                "interval": [-0.02, -0.004],
                                "tasks": [
                                    {"task": "t1", "delta": -0.010},
                                    {"task": "t2", "delta": -0.014},
                                ],
                            },
                        },
                    ],
                }
            ],
        }
        recs = build_attribution_records(view)
        by_lbl = {r["label"]: r for r in recs}
        self.assertEqual(by_lbl["g1a"]["verdict"], VERDICT_CONFIRMED_WIN)
        self.assertEqual(by_lbl["g1a"]["capability_form"], "code_module")
        self.assertEqual(by_lbl["g1a"]["root_cause_class"], "nonstationarity_drift")
        self.assertEqual(by_lbl["g1b"]["verdict"], VERDICT_LOCAL_TO_HIDDEN_ILLUSION)

        ledger_md = render_attribution_ledger(recs)
        self.assertIn("根因:nonstationarity_drift", ledger_md)
        self.assertIn("载体:code_module", ledger_md)
        self.assertIn("V37 Attribution Summary", ledger_md)
        self.assertIn("| `code_module` |", ledger_md)
        self.assertIn("| `template_model` |", ledger_md)

        exp = build_experience_artifacts(view)
        self.assertIn("V37 Attribution Summary", exp["experience_bank_md"])
        self.assertIn("`code_module`", exp["experience_bank_md"])
        self.assertEqual(render_capability_transfer_summary([{"label": "legacy_only"}]), "")


class TestV37ModulesEvidence(unittest.TestCase):
    """evidence/modules.md rendering and zero-bloat behavior when no modules exist."""

    def _write_module(
        self,
        harness_root: Path,
        mod_id: str,
        *,
        kind: str = "rule_engine",
        scope: str = "shared",
        version: int = 1,
        root_cause_class: str = "nonstationarity_drift",
    ) -> None:
        mdir = harness_root / "modules" / mod_id
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "module.toml").write_text(
            'schema = "ecogym.module/1"\n'
            f'id = "{mod_id}"\n'
            f"version = {version}\n"
            f'kind = "{kind}"\n'
            f'scope = "{scope}"\n'
            f'summary = "通用模块 {mod_id}"\n'
            'entrypoint = "impl:run"\n'
            "timeout_ms = 2000\n\n"
            "[contract]\n"
            'inputs = "x"\n'
            'outputs = "y"\n'
            "deterministic = true\n"
            "causal = true\n"
            "domain_agnostic = true\n\n"
            "[attribution]\n"
            f'root_cause_class = "{root_cause_class}"\n'
            'mechanism = "跨分段漂移根因"\n'
            'generalization_scope = "任意分段面板任务"\n'
            'why_not_patch = "仅依赖统计特征与分段元数据"\n'
            'evidence_refs = ["data_atlas.md"]\n',
            encoding="utf-8",
        )
        (mdir / "impl.py").write_text("def run(x):\n    return x\n", encoding="utf-8")

    def test_render_modules_evidence_empty_vs_active_unused_errored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # No modules/ dir -> compact V38 starter guide with ecogym.module/1 schema & canonical enums
            starter_md = render_modules_evidence(root)
            self.assertIn('schema = "ecogym.module/1"', starter_md)
            self.assertIn("scaffold_module", starter_md)
            self.assertIn('scope = "predictor"', starter_md)
            for rc in ROOT_CAUSE_CLASSES:
                self.assertIn(f"`{rc}`", starter_md)
            for cf in CAPABILITY_FORMS:
                self.assertIn(f"`{cf}`", starter_md)

            self._write_module(root, "drift_guard", kind="rule_engine", scope="shared", version=2)
            self._write_module(root, "dead_helper", kind="diagnostic", scope="agent_tool", version=1)
            self._write_module(
                root,
                "broken_audit",
                kind="audit_rule",
                scope="audit_rule",
                version=1,
                root_cause_class="diagnostic_blindspot",
            )

            # Before telemetry: all pending
            md_pending = render_modules_evidence(root)
            self.assertIn("`drift_guard`", md_pending)
            self.assertIn("待观测", md_pending)
            self.assertNotIn("维护建议", md_pending)

            # With episode telemetry: active, zero-call, and errored classified accurately
            telemetry = [
                {
                    "module_telemetry": {
                        "calls": {"drift_guard": 3, "broken_audit": 1},
                        "errors": {"broken_audit": 1},
                        "predictor_modules_used": {"drift_guard": 1},
                    }
                },
                {
                    "finished": {
                        "module_telemetry": {
                            "calls": {"drift_guard": 2},
                            "errors": {},
                            "predictor_modules_used": ["drift_guard"],
                        }
                    }
                },
            ]
            md = render_modules_evidence(root, episode_telemetry=telemetry)
            self.assertIn("活跃使用", md)
            self.assertIn("⚠ 零调用（候选精简/退役）", md)
            self.assertIn("⚠ 有报错（需排查修复）", md)
            self.assertIn("5 / 2 / 0", md)
            self.assertIn("优先修复报错模块", md)
            self.assertIn("清理死重模块", md)
            self.assertIn("`dead_helper`", md)

    def test_write_evidence_emits_modules_md_only_when_modules_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ledger_path = base / "ledger.db"
            view = {
                "run_id": "evo:mod-ev",
                "seed": {"digest": "d_seed", "name": "seed"},
                "incumbent": "d_seed",
                "rounds": [],
            }
            # 1) Harness without modules/ -> writes compact starter guide modules.md, keeps overview.md bloat-free
            h_empty = base / "h_empty"
            h_empty.mkdir()
            ev_empty = base / "ev_empty"
            with Ledger(ledger_path) as ledger:
                res_empty = write_evidence(
                    ev_empty,
                    ledger=ledger,
                    view=view,
                    tasks=["t1"],
                    names={"d_seed": "seed"},
                    incumbent=SimpleNamespace(digest="d_seed", root=h_empty),
                )
            self.assertTrue(res_empty.get("modules"))
            self.assertTrue((ev_empty / "modules.md").is_file())
            empty_mods_md = (ev_empty / "modules.md").read_text(encoding="utf-8")
            self.assertIn('schema = "ecogym.module/1"', empty_mods_md)
            self.assertIn("scaffold_module", empty_mods_md)
            self.assertNotIn("evidence/modules.md", (ev_empty / "overview.md").read_text(encoding="utf-8"))

            # 2) Harness with modules/ -> emits modules.md and brief overview pointer
            h_mods = base / "h_mods"
            self._write_module(h_mods, "scale_calibrator", kind="calibrator", scope="predictor")
            ev_mods = base / "ev_mods"
            with Ledger(ledger_path) as ledger:
                res_mods = write_evidence(
                    ev_mods,
                    ledger=ledger,
                    view=view,
                    tasks=["t1"],
                    names={"d_seed": "seed"},
                    incumbent=SimpleNamespace(digest="d_seed", root=h_mods),
                )
            self.assertTrue(res_mods.get("modules"))
            self.assertTrue((ev_mods / "modules.md").is_file())
            self.assertIn("scale_calibrator", (ev_mods / "modules.md").read_text(encoding="utf-8"))
            self.assertIn("evidence/modules.md", (ev_mods / "overview.md").read_text(encoding="utf-8"))

    def test_p1_3_write_evidence_filters_to_incumbent_and_separates_fast_track(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            h_inc = base / "h_inc"
            self._write_module(h_inc, "pred_mod", kind="calibrator", scope="predictor")
            self._write_module(h_inc, "tool_mod", kind="diagnostic", scope="agent_tool")
            self._write_module(h_inc, "audit_mod", kind="audit_rule", scope="audit_rule")

            ledger_path = base / "ledger.db"
            with Ledger(ledger_path) as ledger:
                # 1) Rejected/old candidate episode with errors on pred_mod and calls on tool_mod
                ledger.append(
                    "ep:old_cand",
                    "episode_started",
                    {
                        "task_id": "t1",
                        "harness": {"digest": "d_rejected_other", "name": "rejected"},
                        "model": "deepseek-chat",
                        "minutes": 5.0,
                        "tokens": 100_000,
                        "context": {"evolution": "evo:p13", "generation": 1, "role": "candidate", "replicate": 0},
                    },
                )
                ledger.append(
                    "ep:old_cand",
                    "episode_finished",
                    {
                        "status": "finished",
                        "score": 0.1,
                        "seconds": 5.0,
                        "tokens": 500,
                        "metered_tokens": 500,
                        "module_telemetry": {
                            "calls": {"tool_mod": 9, "audit_mod": 4},
                            "errors": {"pred_mod": 3, "tool_mod": 2},
                            "available": ["pred_mod", "tool_mod", "audit_mod"],
                            "predictor_modules_used": {},
                        },
                    },
                )
                # View with rejected candidate episode + fast-track incumbent episode (NO inner agent episodes for inc)
                view_ft_only = {
                    "run_id": "evo:p13",
                    "seed": {"digest": "d_inc", "name": "inc"},
                    "incumbent": "d_inc",
                    "rounds": [
                        {
                            "generation": 1,
                            "finished": True,
                            "incumbent": "d_inc",
                            "candidates": [],
                            "episodes": [
                                {
                                    "episode": "ep:old_cand",
                                    "task": "t1",
                                    "harness": "d_rejected_other",
                                    "role": "candidate",
                                    "candidate": "a",
                                    "status": "finished",
                                    "score": 0.1,
                                    "score_status": "ok",
                                    "module_telemetry": {
                                        "calls": {"tool_mod": 9, "audit_mod": 4},
                                        "errors": {"pred_mod": 3, "tool_mod": 2},
                                        "available": ["pred_mod", "tool_mod", "audit_mod"],
                                    },
                                },
                                {
                                    "episode": "fast:g1-inc-t1",
                                    "task": "t1",
                                    "harness": "d_inc",
                                    "role": "incumbent",
                                    "fast_track": True,
                                    "status": "finished",
                                    "score": 0.25,
                                    "score_status": "ok",
                                    "module_telemetry": {
                                        "calls": {},
                                        "errors": {},
                                        "available": ["pred_mod", "tool_mod", "audit_mod"],
                                        "predictor_modules_used": {"pred_mod": 2},
                                        "fast_track": True,
                                    },
                                },
                            ],
                        }
                    ],
                }
                ev_ft = base / "ev_ft"
                write_evidence(
                    ev_ft,
                    ledger=ledger,
                    view=view_ft_only,
                    tasks=["t1"],
                    names={"d_inc": "inc", "d_rejected_other": "rejected"},
                    incumbent=SimpleNamespace(digest="d_inc", root=h_inc),
                )
                md_ft = (ev_ft / "modules.md").read_text(encoding="utf-8")
                # Rejected candidate errors & calls MUST NOT leak into incumbent modules.md!
                self.assertNotIn("⚠ 有报错", md_ft)
                self.assertNotIn("优先修复报错模块", md_ft)
                # Fast-track shows pred_mod active, and tool_mod/audit_mod pending inner episode (NOT dead weight!)
                self.assertIn(
                    "| `pred_mod` | `calibrator` | `predictor` | v1 | `nonstationarity_drift` | 0 / 2 / 0 | 活跃使用 |",
                    md_ft,
                )
                self.assertIn(
                    "| `tool_mod` | `diagnostic` | `agent_tool` | v1 | `nonstationarity_drift`"
                    " | 0 / 0 / 0 | 待内层 episode 观测 |",
                    md_ft,
                )
                self.assertIn(
                    "| `audit_mod` | `audit_rule` | `audit_rule` | v1 | `nonstationarity_drift`"
                    " | 0 / 0 / 0 | 待内层 episode 观测 |",
                    md_ft,
                )
                self.assertNotIn("⚠ 零调用", md_ft)
                self.assertNotIn("清理死重模块", md_ft)

                # 2) Once an actual inner-agent episode runs on incumbent with 0 tool/audit calls, THEN flag zero-call!
                ledger.append(
                    "ep:inc_agent_1",
                    "episode_started",
                    {
                        "task_id": "t1",
                        "harness": {"digest": "d_inc", "name": "inc"},
                        "model": "deepseek-chat",
                        "minutes": 5.0,
                        "tokens": 100_000,
                        "context": {"evolution": "evo:p13", "generation": 2, "role": "incumbent", "replicate": 0},
                    },
                )
                ledger.append(
                    "ep:inc_agent_1",
                    "episode_finished",
                    {
                        "status": "finished",
                        "score": 0.26,
                        "seconds": 8.0,
                        "tokens": 800,
                        "metered_tokens": 800,
                        "module_telemetry": {
                            "calls": {},
                            "errors": {},
                            "available": ["pred_mod", "tool_mod", "audit_mod"],
                            "predictor_modules_used": {"pred_mod": 1},
                        },
                    },
                )
                view_with_agent = {
                    **view_ft_only,
                    "rounds": [
                        *view_ft_only["rounds"],
                        {
                            "generation": 2,
                            "finished": True,
                            "incumbent": "d_inc",
                            "candidates": [],
                            "episodes": [
                                {
                                    "episode": "ep:inc_agent_1",
                                    "task": "t1",
                                    "harness": "d_inc",
                                    "role": "incumbent",
                                    "status": "finished",
                                    "score": 0.26,
                                    "score_status": "ok",
                                    "module_telemetry": {
                                        "calls": {},
                                        "errors": {},
                                        "available": ["pred_mod", "tool_mod", "audit_mod"],
                                        "predictor_modules_used": {"pred_mod": 1},
                                    },
                                }
                            ],
                        },
                    ],
                }
                ev_ag = base / "ev_ag"
                write_evidence(
                    ev_ag,
                    ledger=ledger,
                    view=view_with_agent,
                    tasks=["t1"],
                    names={"d_inc": "inc", "d_rejected_other": "rejected"},
                    incumbent=SimpleNamespace(digest="d_inc", root=h_inc),
                )
                md_ag = (ev_ag / "modules.md").read_text(encoding="utf-8")
                self.assertNotIn("⚠ 有报错", md_ag)
                self.assertIn(
                    "| `tool_mod` | `diagnostic` | `agent_tool` | v1 | `nonstationarity_drift`"
                    " | 0 / 0 / 0 | ⚠ 零调用（候选精简/退役） |",
                    md_ag,
                )
                self.assertIn(
                    "| `audit_mod` | `audit_rule` | `audit_rule` | v1 | `nonstationarity_drift`"
                    " | 0 / 0 / 0 | ⚠ 零调用（候选精简/退役） |",
                    md_ag,
                )
                self.assertIn("清理死重模块", md_ag)


class TestV37PromptsAndConstants(unittest.TestCase):
    """Verify V37 anti-patching & Mode A module guidance in evolver.md and pareto.py."""

    def test_constants_match_v37_contract(self) -> None:
        self.assertEqual(
            ROOT_CAUSE_CLASSES,
            (
                "causality_alignment",
                "control_monotonicity",
                "nonstationarity_drift",
                "missingness_sparsity",
                "regime_shift",
                "scale_heterogeneity",
                "variance_overfit",
                "diagnostic_blindspot",
                "structural_representation",
            ),
        )
        self.assertEqual(
            CAPABILITY_FORMS,
            ("code_module", "skill", "hook", "template_model", "prompt_memory", "mode_b_model"),
        )

    def test_evolver_md_has_v37_attribution_and_modules_within_length_band(self) -> None:
        text = EVOLVER_MD_PATH.read_text(encoding="utf-8")
        self.assertGreaterEqual(len(text), 3400)
        self.assertLessEqual(len(text), 3900)
        for snippet in (
            "根因归因",
            "打补丁",
            "observed_failure",
            "root_cause_class",
            "generalizable_capability",
            "capability_form",
            "why_not_patch",
            "modules/<id>/",
            "module.toml",
            "contract_test.py",
            "harness_modules",
            "list_modules",
            "run_module",
            "audit_rule",
            "evidence/modules.md",
        ):
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, text)

    def test_operator_schedule_section_uses_root_cause_and_anti_patch_language(self) -> None:
        sched = operator_schedule_section(["a", "b", "c"], generation=2, is_seed_start=False)
        self.assertNotIn("单点病灶", sched)
        self.assertIn("根因归因", sched)
        self.assertIn("打补丁", sched)
        self.assertIn("modules/", sched)


if __name__ == "__main__":
    unittest.main()
