"""V38 WS-3 tests: real-schema twin invariance probe, HypothesisSpec canonical round-trip,
bracket-aware inline list parsing, HARD_GATE_BLOCKED_GAIN verdict, gain_concentration persistence,
high-signal antipatch precision, honest scissors divergence alerts, always-on modules.md scaffold,
and compact evolver.md enum reference."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ecogym.episodes import sandbox as sbx
from ecogym.episodes.module_runner import (
    _normalize_reference_schema,
    run_schema_renaming_invariance_probe,
)
from ecogym.evolution.antipatch import (
    CAPABILITY_FORMS,
    ROOT_CAUSE_CLASSES,
    analyze_patch_smells,
    compute_gain_concentration,
    format_attribution_enum_reference,
    validate_attribution_fields,
)
from ecogym.evolution.evidence import (
    _scissors_divergences,
    overview,
    render_modules_evidence,
    render_modules_starter_guide,
    write_evidence,
)
from ecogym.evolution.experience import (
    ALL_VERDICTS,
    VERDICT_CONFIRMED_MICRO_STEP,
    VERDICT_CONFIRMED_REGRESSION,
    VERDICT_HARD_GATE_BLOCKED_GAIN,
    VERDICT_INCONCLUSIVE_NOISE,
    VERDICT_LABELS,
    HypothesisSpec,
    _classify_verdict,
    _parse_inline_list,
    build_attribution_records,
    build_experience_artifacts,
    build_experience_playbook,
    extract_change_profile,
    parse_hypothesis,
    render_attribution_ledger,
    render_trial_journal,
    summarize_screen_batch,
    verify_playbook_delta,
)
from ecogym.kernel.ledger import Ledger

REPO_ROOT = Path(__file__).resolve().parents[2]
EVOLVER_MD_PATH = REPO_ROOT / "src" / "ecogym" / "evolution" / "evolver.md"

try:
    RUNTIME = sbx.discover_runtime()
except (sbx.SandboxUnavailable, OSError):
    RUNTIME = None
HAVE_SANDBOX = sbx.available() and RUNTIME is not None
requires_sandbox = unittest.skipUnless(HAVE_SANDBOX, "agent runtime or sandbox backend not available")


def _write_predictor(root: Path, code: str) -> Path:
    tpl = root / "template"
    tpl.mkdir(parents=True, exist_ok=True)
    (tpl / "predictor.py").write_text(code, encoding="utf-8")
    return tpl


class TestV38RealSchemaTwinInvarianceProbe(unittest.TestCase):
    """Fix 1: real-schema twin invariance probe catches real column regex/subscript hardcoding."""

    def test_normalize_reference_schema_bounds_columns_and_horizons(self) -> None:
        self.assertIsNone(_normalize_reference_schema(None))
        self.assertIsNone(_normalize_reference_schema({"targets": []}))

        ref = _normalize_reference_schema({
            "task": "suite.panel@1",
            "targets": [f"tgt_{i}" for i in range(20)],
            "exogenous": [f"exo_{i}" for i in range(25)],
            "actions": [f"act_{i}" for i in range(15)],
            "future_pairings": {"act_0": "act_0_next", "act_1": "act_1_next"},
            "horizons": [1, 2, 6, 12, 24],
            "step": "1d",
            "season_steps": 7,
        })
        assert ref is not None
        self.assertEqual(len(ref["targets"]), 16)
        self.assertEqual(ref["horizons"], [1, 6, 24])
        self.assertEqual(ref["future_pairings"]["act_0"], "act_0_next")
        fut_names = [fc["name"] for fc in ref["future_columns"]]
        self.assertIn("act_0_next", fut_names)
        self.assertEqual(ref["step"], "1d")

    @requires_sandbox
    def test_real_schema_probe_catches_hardcoded_regex_and_subscript_that_passes_synthetic_only(self) -> None:
        assert RUNTIME is not None
        # Predictor hardcodes real-looking domain-free column names via regex + subscript + dict.
        # On synthetic-only (target_alpha vs __t_z9), neither matches -> false-negative max_abs_diff=0.0!
        # On reference_schema supplying those exact column names, World A matches while opaque World B
        # does not -> caught immediately with passed=False!
        evading_predictor = (
            "import re\n"
            "import numpy as np\n\n"
            "ROLE_PATTERNS = {'supply': r'phosph|nitro', 'valve': r'chamber_valve'}\n\n"
            "class Predictor:\n"
            "    def __init__(self, spec):\n"
            "        self.targets = list(spec['targets'])\n"
            "        self.horizons = list(spec['horizons'])\n"
            "        self.cols = [c['name'] for c in spec.get('columns', [])]\n"
            "        self.has_supply = any(re.search(ROLE_PATTERNS['supply'], c) for c in self.cols)\n\n"
            "    def fit(self, history, future=None):\n"
            "        del history, future\n\n"
            "    def forecast(self, history, future=None):\n"
            "        del future\n"
            "        out = {}\n"
            "        bonus = 1.5 if self.has_supply else 0.0\n"
            "        if 'sensor_flux_rate' in history.columns:\n"
            "            bonus += 0.1 * float(history['sensor_flux_rate'].iloc[-1])\n"
            "        for t in self.targets:\n"
            "            cur = float(history[t].to_numpy(dtype=float)[-1])\n"
            "            out[t] = [cur + bonus for _ in self.horizons]\n"
            "        return out\n"
        )
        reference_schema = {
            "task": "synth.real_panel@2",
            "targets": ["sensor_flux_rate", "sensor_yield_idx"],
            "exogenous": ["phosphorus_supply", "nitrogen_supply", "ambient_lux"],
            "actions": ["chamber_valve"],
            "future_pairings": {"chamber_valve": "chamber_valve_next"},
            "horizons": [1, 3, 6],
            "step": "1h",
            "season_steps": 24,
        }
        with tempfile.TemporaryDirectory() as tmp:
            tpl = _write_predictor(Path(tmp), evading_predictor)

            # 1) Legacy synthetic-only (reference_schema=None) -> passes (proving the V37 FN blindspot)
            res_synth = run_schema_renaming_invariance_probe(tpl, RUNTIME)
            self.assertTrue(res_synth["checked"], res_synth)
            self.assertTrue(res_synth["passed"], res_synth)
            self.assertEqual(res_synth.get("schema_mode"), "synthetic")
            self.assertLessEqual(float(res_synth["max_abs_diff"] or 0.0), 1e-7)

            # 2) Real-schema twin probe -> MUST FAIL with large divergence!
            res_real = run_schema_renaming_invariance_probe(
                tpl, RUNTIME, reference_schema=reference_schema
            )
            self.assertTrue(res_real["checked"], res_real)
            self.assertFalse(res_real["passed"], f"real-schema twin should catch hardcoding: {res_real}")
            self.assertEqual(res_real.get("schema_mode"), "reference_twin")
            self.assertGreater(float(res_real["max_abs_diff"] or 0.0), 1.0)
            self.assertTrue(str(res_real.get("reason") or "").startswith("schema_renaming_divergence"))

    @requires_sandbox
    def test_clean_role_and_future_pairing_predictor_passes_real_schema_twin(self) -> None:
        assert RUNTIME is not None
        clean_predictor = (
            "import numpy as np\n\n"
            "class Predictor:\n"
            "    def __init__(self, spec):\n"
            "        self.targets = list(spec['targets'])\n"
            "        self.horizons = list(spec['horizons'])\n"
            "        self.pairings = dict(spec.get('future_pairings') or {})\n"
            "        self.action_cols = [c['name'] for c in spec.get('columns', []) if c.get('role') == 'action']\n"
            "        self.means = {}\n\n"
            "    def fit(self, history, future=None):\n"
            "        del future\n"
            "        for t in self.targets:\n"
            "            self.means[t] = float(np.nanmean(history[t].to_numpy(dtype=float)))\n\n"
            "    def forecast(self, history, future=None):\n"
            "        ctrl_delta = 0.0\n"
            "        if future is not None and self.action_cols:\n"
            "            ac = self.action_cols[0]\n"
            "            fc = self.pairings.get(ac, ac)\n"
            "            if ac in history.columns and fc in future.columns:\n"
            "                ctrl_delta = 0.25 * (float(future[fc].iloc[0]) - float(history[ac].iloc[-1]))\n"
            "        out = {}\n"
            "        for t in self.targets:\n"
            "            cur = float(history[t].to_numpy(dtype=float)[-1])\n"
            "            out[t] = [0.8 * cur + 0.2 * self.means[t] + ctrl_delta for _ in self.horizons]\n"
            "        return out\n"
        )
        reference_schema = {
            "task": "synth.paired_ctrl@2",
            "targets": ["sensor_flux_rate", "sensor_yield_idx"],
            "exogenous": ["phosphorus_supply", "ambient_lux"],
            "actions": ["chamber_valve"],
            "future_pairings": {"chamber_valve": "chamber_valve_next"},
            "horizons": [1, 2, 4],
            "bounds": {"sensor_flux_rate": [0.0, None], "sensor_yield_idx": [-10.0, 50.0]},
            "step": "1d",
            "season_steps": 7,
        }
        with tempfile.TemporaryDirectory() as tmp:
            tpl = _write_predictor(Path(tmp), clean_predictor)
            res = run_schema_renaming_invariance_probe(tpl, RUNTIME, reference_schema=reference_schema)
            self.assertTrue(res["checked"], res)
            self.assertTrue(res["passed"], f"clean role-based predictor should pass real-schema twin: {res}")
            self.assertEqual(res.get("schema_mode"), "reference_twin")
            self.assertLessEqual(float(res["max_abs_diff"] or 0.0), 1e-7)


class TestV38ExperienceRoundTripVerdictAndConcentration(unittest.TestCase):
    """Fix 2: HypothesisSpec canonical round-trip, bracket-aware list parser, 7th verdict, gain_concentration."""

    def test_hypothesis_spec_canonical_from_mapping_to_mapping_roundtrip_and_ledger_preservation(self) -> None:
        prop = (
            "---\n"
            "base: g1a\n"
            "evidence_refs: [evidence/triage.md (h=1, h=6), evidence/data_atlas.md (regime A, B)]\n"
            'observed_failure: "长时距在多任务上呈现系统性漂移"\n'
            "root_cause_class: nonstationarity_drift\n"
            'root_cause: "未对单调累计协变量做差分导致外推偏移"\n'
            'generalizable_capability: "无量纲单调漂移自动差分模块"\n'
            "capability_form: code_module\n"
            'why_not_patch: "仅依赖统计单调性检验，不依赖具体列名或单任务特判"\n'
            'transfer_scope: "任意含单调累计协变量的时序面板任务"\n'
            "mechanism_tags: [code_capability_module, ast_exog_features]\n"
            "edit_scope: [code_module, template_code]\n"
            "expected_direction: {overall: '+', h1: '+'}\n"
            "expected_groups: {all: '+'}\n"
            'falsification: "若多组隐藏期均分未提升则推翻"\n'
            "ablation_variants: [v_base, v_diff (h=1, h=6), v_combined]\n"
            "---\n正文\n"
        )
        spec = parse_hypothesis(prop)
        self.assertTrue(spec.has_frontmatter)
        self.assertTrue(spec.has_attribution_fields)
        self.assertEqual(
            spec.evidence_refs,
            ("evidence/triage.md (h=1, h=6)", "evidence/data_atlas.md (regime A, B)"),
        )
        self.assertEqual(
            spec.ablation_variants,
            ("v_base", "v_diff (h=1, h=6)", "v_combined"),
        )

        # Canonical to_mapping / to_dict / from_mapping exact round-trip
        mapped = spec.to_mapping()
        self.assertEqual(mapped, spec.to_dict())
        self.assertTrue(mapped["has_attribution_fields"])
        restored = HypothesisSpec.from_mapping(mapped)
        self.assertEqual(restored, spec)

        # Legacy V37 dict omitting has_attribution_fields still restores all 7 fields & has_attribution_fields=True
        legacy_dict = {k: v for k, v in mapped.items() if k != "has_attribution_fields"}
        restored_legacy = HypothesisSpec.from_mapping(legacy_dict)
        self.assertTrue(restored_legacy.has_attribution_fields)
        self.assertEqual(restored_legacy.root_cause_class, "nonstationarity_drift")
        self.assertEqual(restored_legacy.capability_form, "code_module")
        self.assertEqual(restored_legacy.why_not_patch, spec.why_not_patch)

        # extract_change_profile preserves full mapping through HypothesisSpec.from_mapping
        prof = extract_change_profile(
            [{"path": "modules/drift_diff/impl.py", "patch": "+def run(x): return x\n"}],
            hypothesis=legacy_dict,
        )
        self.assertIn("code_capability_module", prof["mechanism_tags"])

        # Live V37 bug regression test: cand dict with pre-serialized `hypothesis` (without needing re-parse)
        # MUST NOT drop any of the 7 V37 attribution fields inside build_attribution_records!
        view = {
            "run_id": "evo:v38-rt",
            "seed": {"digest": "d_seed", "name": "seed"},
            "incumbent": "d_g2a",
            "rounds": [
                {
                    "generation": 2,
                    "finished": True,
                    "incumbent": "d_seed",
                    "incumbent_after": "d_g2a",
                    "adopted": "a",
                    "episodes": [],
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d_g2a",
                            "parent": "d_seed",
                            "status": "adopted",
                            "summary": "通用漂移差分模块",
                            "proposal": "",  # forces reconstruction strictly from `hypothesis` mapping!
                            "hypothesis": legacy_dict,
                            "changes": [
                                {"path": "modules/drift_diff/impl.py", "patch": "+def run(x): return x\n"},
                            ],
                            "decision": {
                                "adopted": True,
                                "delta": 0.025,
                                "reason": "improved",
                                "interval": [0.010, 0.040],
                                "tasks": [
                                    {"task": "t1", "delta": 0.022},
                                    {"task": "t2", "delta": 0.028},
                                ],
                            },
                        }
                    ],
                }
            ],
        }
        recs = build_attribution_records(view)
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        self.assertEqual(rec["root_cause_class"], "nonstationarity_drift")
        self.assertEqual(rec["capability_form"], "code_module")
        self.assertTrue(rec["hypothesis"]["has_attribution_fields"])
        self.assertEqual(rec["hypothesis"]["observed_failure"], spec.observed_failure)
        self.assertEqual(rec["hypothesis"]["root_cause"], spec.root_cause)
        self.assertEqual(rec["hypothesis"]["generalizable_capability"], spec.generalizable_capability)
        self.assertEqual(rec["hypothesis"]["why_not_patch"], spec.why_not_patch)
        self.assertEqual(rec["hypothesis"]["transfer_scope"], spec.transfer_scope)

        exp = build_experience_artifacts(view)
        self.assertIn("根因:nonstationarity_drift", exp["attribution_md"])
        self.assertIn("载体:code_module", exp["attribution_md"])
        self.assertIn("`nonstationarity_drift`", exp["experience_bank_md"])

    def test_parse_inline_list_tracks_nested_parens_brackets_braces_and_quotes(self) -> None:
        self.assertEqual(
            _parse_inline_list("[triage.md (h=1, h=6), data_atlas.md（高方差，长时距）, cfg[1, 2], m{a: 1, b: 2}]"),
            [
                "triage.md (h=1, h=6)",
                "data_atlas.md（高方差，长时距）",
                "cfg[1, 2]",
                "m{a: 1, b: 2}",
            ],
        )
        self.assertEqual(
            _parse_inline_list(r'''["item, with \"quotes\"", plain (x, y)]'''),
            [r'item, with \"quotes\"', "plain (x, y)"],
        )

    def test_seventh_verdict_hard_gate_blocked_gain_and_playbook_safety(self) -> None:
        self.assertIn(VERDICT_HARD_GATE_BLOCKED_GAIN, ALL_VERDICTS)
        self.assertIn(VERDICT_HARD_GATE_BLOCKED_GAIN, VERDICT_LABELS)

        # 1) V37 g6b replay: +0.0098, 4/4+, CI [+0.0026, +0.0177], blocked by probe_gate_failed
        verdict_g6b, flags_g6b = _classify_verdict(
            adopted=False,
            passed_gate=False,
            status="not_adopted",
            hidden_delta=0.0098,
            win_share=1.0,
            task_deltas=[0.011, 0.009, 0.010, 0.0092],
            credible_veto=False,
            horizons={1: 0.010, 3: 0.0095},
            groups={"g1": 0.010, "g2": 0.0096},
            local_uq_delta=0.012,
            err_corr=0.92,
            ci_crosses_zero=False,
            ci_lo=0.0026,
            decision_reason="probe_gate_failed:group_ac_b1_86.37<88.91",
        )
        self.assertEqual(verdict_g6b, VERDICT_HARD_GATE_BLOCKED_GAIN)
        self.assertTrue(any("probe_gate_failed" in f for f in flags_g6b))

        # 2) V36 g6a replay: delta >= min_delta (+0.0063) with majority positive blocked by diagnostic_gate_failed
        verdict_diag, _ = _classify_verdict(
            adopted=False,
            passed_gate=False,
            status="not_adopted",
            hidden_delta=0.0063,
            win_share=0.75,
            task_deltas=[0.008, 0.007, 0.011, -0.0008],
            credible_veto=False,
            horizons={1: 0.006, 3: 0.0065},
            groups={"g1": 0.0075, "g2": 0.0051},
            local_uq_delta=0.008,
            err_corr=0.93,
            ci_crosses_zero=True,
            ci_lo=-0.001,
            min_delta=0.005,
            decision_reason="diagnostic_gate_failed:mass_balance",
        )
        self.assertEqual(verdict_diag, VERDICT_HARD_GATE_BLOCKED_GAIN)

        # 3) Negative regression with probe_gate_failed stays CONFIRMED_REGRESSION, never HARD_GATE_BLOCKED_GAIN
        verdict_reg, _ = _classify_verdict(
            adopted=False,
            passed_gate=False,
            status="not_adopted",
            hidden_delta=-0.015,
            win_share=0.0,
            task_deltas=[-0.014, -0.016],
            credible_veto=True,
            horizons={1: -0.015},
            groups={"g1": -0.015},
            local_uq_delta=-0.005,
            err_corr=0.90,
            ci_crosses_zero=False,
            decision_reason="probe_gate_failed:0.40<0.75",
        )
        self.assertEqual(verdict_reg, VERDICT_CONFIRMED_REGRESSION)

        # 4) nonfinite_score is never CONFIRMED_MICRO_STEP and never HARD_GATE_BLOCKED_GAIN
        verdict_nf, _ = _classify_verdict(
            adopted=False,
            passed_gate=False,
            status="not_adopted",
            hidden_delta=0.02,
            win_share=1.0,
            task_deltas=[0.02, 0.02],
            credible_veto=False,
            horizons={1: 0.02},
            groups={"g1": 0.02},
            local_uq_delta=0.02,
            err_corr=0.90,
            ci_crosses_zero=False,
            ci_lo=0.01,
            decision_reason="nonfinite_score",
        )
        self.assertEqual(verdict_nf, VERDICT_INCONCLUSIVE_NOISE)
        self.assertNotEqual(verdict_nf, VERDICT_CONFIRMED_MICRO_STEP)

        # 5) End-to-end artifacts surface HARD_GATE_BLOCKED_GAIN in attribution_ledger.md & experience_bank.md
        view = {
            "run_id": "evo:v38-blocked",
            "seed": {"digest": "d_seed", "name": "seed"},
            "incumbent": "d_seed",
            "rounds": [
                {
                    "generation": 6,
                    "finished": True,
                    "incumbent": "d_seed",
                    "episodes": [],
                    "candidates": [
                        {
                            "name": "b",
                            "digest": "d_g6b",
                            "parent": "d_seed",
                            "status": "not_adopted",
                            "summary": "多任务残差校准显著提升但单组探针差一格",
                            "hypothesis": {
                                "has_frontmatter": True,
                                "root_cause_class": "variance_overfit",
                                "capability_form": "template_model",
                                "mechanism_tags": ["ast_oof_stacking"],
                            },
                            "changes": [{"path": "template/predictor.py", "patch": "+blend = True\n"}],
                            "smoke": {"score": 0.33, "incumbent_score": 0.32},
                            "decision": {
                                "adopted": False,
                                "delta": 0.0098,
                                "reason": "probe_gate_failed:group_b1_86.37<88.91",
                                "interval": [0.0026, 0.0177],
                                "tasks": [
                                    {"task": "t1", "delta": 0.010},
                                    {"task": "t2", "delta": 0.009},
                                    {"task": "t3", "delta": 0.011},
                                    {"task": "t4", "delta": 0.0092},
                                ],
                            },
                        }
                    ],
                }
            ],
        }
        exp = build_experience_artifacts(view)
        recs = exp["attribution_records"]
        self.assertEqual(recs[0]["verdict"], VERDICT_HARD_GATE_BLOCKED_GAIN)
        self.assertIn("HARD_GATE_BLOCKED_GAIN", exp["attribution_md"])
        self.assertIn("probe_gate_failed:group_b1_86.37<88.91", exp["attribution_md"])
        self.assertIn("HARD_GATE_BLOCKED_GAIN", exp["experience_bank_md"] or "HARD_GATE_BLOCKED_GAIN")
        self.assertIn("probe_gate_failed:group_b1_86.37<88.91", exp["experience_bank_md"])

        # Playbook must NOT refute a HARD_GATE_BLOCKED_GAIN candidate!
        pb = build_experience_playbook(view, attribution_records=recs)
        for entry in pb["entries"]:
            self.assertNotEqual(entry["status"], "refuted")
            self.assertNotEqual(entry["category"], "dead_end")
        accepted, rejected = verify_playbook_delta(
            [{
                "op": "REFUTE",
                "id": "exp-ast_oof_stacking",
                "title": "ast_oof_stacking",
                "mechanism_tags": ["ast_oof_stacking"],
                "evidence_refs": [{"gen": 6, "cand": "g6b", "delta": 0.0098}],
            }],
            recs,
        )
        self.assertEqual(accepted, [])
        self.assertEqual(len(rejected), 1)

    def test_summarize_screen_batch_persists_gain_concentration_and_surfaces_in_ledger(self) -> None:
        gc_spike = compute_gain_concentration(
            {"t1": 0.060, "t2": 0.002, "t3": -0.003, "t4": -0.004},
            group_gains={"g1": 0.031, "g2": -0.0035},
        )
        batch = summarize_screen_batch(
            generation=5,
            scope="full",
            incumbent_digest="d_inc",
            incumbent_mean=0.25,
            tasks=["t1", "t2", "t3", "t4"],
            results=[
                {
                    "name": "v_spiked",
                    "status": "ok",
                    "mean": 0.264,
                    "gain": 0.0138,
                    "walk_forward_gain": 0.011,
                    "group_gains": {"g1": 0.031, "g2": -0.0035},
                    "gain_concentration": gc_spike,
                }
            ],
            seconds=4.2,
            variant_diffs={"v_spiked": {"template_digest": "td1234567890abcd", "mechanisms": ["gbdt"]}},
        )
        var = batch["variants"][0]
        self.assertIn("gain_concentration", var)
        gc_saved = var["gain_concentration"]
        self.assertTrue(gc_saved["is_concentrated_patch_risk"])
        self.assertEqual(gc_saved["positive_tasks"], 2)
        self.assertEqual(gc_saved["total_tasks"], 4)
        self.assertGreater(gc_saved["top1_share"], 0.90)
        self.assertIsNotNone(gc_saved["warning"])

        journal = render_trial_journal({"screens": [batch]})
        self.assertIn("增益集中", journal)

        # Outer attribution ledger also computes & surfaces concentrated-gain flags
        view = {
            "run_id": "evo:v38-gc",
            "seed": {"digest": "d_inc", "name": "seed"},
            "incumbent": "d_inc",
            "screens": [batch],
            "rounds": [
                {
                    "generation": 5,
                    "finished": True,
                    "incumbent": "d_inc",
                    "episodes": [],
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d_g5a",
                            "parent": "d_inc",
                            "status": "not_adopted",
                            "template_digest": "td1234567890abcd",
                            "summary": "单任务集中增益测试",
                            "changes": [{"path": "template/predictor.py", "patch": "+k = 2\n"}],
                            "decision": {
                                "adopted": False,
                                "delta": 0.0047,
                                "reason": "below_practical_delta",
                                "tasks": [
                                    {"task": "t1", "delta": 0.020},
                                    {"task": "t2", "delta": -0.001},
                                    {"task": "t3", "delta": 0.000},
                                    {"task": "t4", "delta": -0.0002},
                                ],
                            },
                        }
                    ],
                }
            ],
        }
        recs = build_attribution_records(view, task_groups={"t1": "g1", "t2": "g1", "t3": "g2", "t4": "g2"})
        self.assertTrue(recs[0]["gain_concentration"]["is_concentrated_patch_risk"])
        ledger_md = render_attribution_ledger(recs)
        self.assertIn("⚠增益集中", ledger_md)
        self.assertIn("单任务/单组增益集中度告警", ledger_md)


class TestV38AntipatchPrecisionAndEnumDocs(unittest.TestCase):
    """Fix 3: optional-import exemption, regex/subscript/dict schema_tokens scan, negation awareness, SSoT docs."""

    def test_optional_import_guard_exempt_while_runtime_swallow_still_flagged(self) -> None:
        src = (
            "try:\n"
            "    import optional_fast_lib as ofl\n"
            "    HAS_OFL = True\n"
            "    OFL_VER = getattr(ofl, '__version__', '')\n"
            "except Exception:\n"
            "    ofl = None\n"
            "    HAS_OFL = False\n\n"
            "try:\n"
            "    from optional_pkg import HelperClass\n"
            "except Exception:\n"
            "    HelperClass = None\n\n"
            "def forecast_one(x, baseline):\n"
            "    try:\n"
            "        return x * 2.0\n"
            "    except Exception:\n"
            "        return baseline\n"
        )
        smells = analyze_patch_smells(src, path="template/predictor.py")
        swallows = [s for s in smells if s.kind == "silent_fallback_swallow"]
        # Only the runtime forecast_one except block (line 17) is flagged; both optional-import guards have 0 FP!
        self.assertEqual(len(swallows), 1, smells)
        self.assertGreaterEqual(swallows[0].lineno, 15)

    def test_schema_tokens_detects_regex_subscript_and_role_dicts_without_generic_fp(self) -> None:
        suite_tokens = (
            "sensor_flux_rate",
            "phosphorus_supply",
            "nitrogen_supply",
            "chamber_valve",
            "richness_index",
            "log_total_density",
            "time",
            "step",
            "mean",
        )
        bad_src = (
            "import re\n"
            "ROLE_TABLE = {\n"
            "    'supply': r'phosph|nitro',\n"
            "    'richness_index': 'aggregate',\n"
            "}\n"
            "SPECIAL_COLS = ('log_total_density', 'chamber_valve')\n"
            "def extract(df, row, col):\n"
            "    hit = re.search(r'phosph.*|chamber_valve', col)\n"
            "    a = df['richness_index']\n"
            "    b = row['log_total_density']\n"
            "    return hit, a, b\n"
        )
        smells = analyze_patch_smells(bad_src, path="template/predictor.py", schema_tokens=suite_tokens)
        hardcode = [s for s in smells if s.kind == "schema_token_hardcoding"]
        self.assertGreaterEqual(len(hardcode), 5, smells)

        # Generic words & generic regexes MUST NOT trigger false positives!
        clean_src = (
            "import re\n"
            "IDENT_RE = re.compile(r'^[a-z0-9_]+$')\n"
            "META_MAP = {'time': 'idx', 'step': '1h', 'mean': 'stat'}\n"
            "def clean_extract(df, row, spec):\n"
            "    ts = df['time']\n"
            "    m = row['mean']\n"
            "    targets = spec['targets']\n"
            "    return IDENT_RE.match(targets[0]), ts, m\n"
        )
        self.assertEqual(
            analyze_patch_smells(clean_src, path="template/predictor.py", schema_tokens=suite_tokens),
            [],
        )

    def test_negation_aware_symptom_hint_prevents_champion_false_positives(self) -> None:
        negated_phrases = [
            "基于角色元数据与通用统计量，不依赖具体列名或单任务特判，跨未见任务稳定成立。",
            "全局无量纲正则化，避免对单任务打补丁或硬裁剪，换列名完全不变。",
            "并非仅针对单个任务修复，而是抽象出跨任务漂移校准机理。",
            "Role-driven calibration without patching for a single task; invariant across unseen suites.",
            "Schema-agnostic shrinkage rule; never hotfix on one task.",
        ]
        for why_not in negated_phrases:
            with self.subTest(why_not=why_not):
                spec = HypothesisSpec(
                    has_frontmatter=True,
                    root_cause_class="nonstationarity_drift",
                    root_cause="不依赖单任务特判，基于跨期漂移方差的通用自适应收缩机制",
                    generalizable_capability="通用自适应漂移收缩规则",
                    capability_form="template_model",
                    why_not_patch=why_not,
                    has_attribution_fields=True,
                )
                self.assertEqual(validate_attribution_fields(spec), [], f"unexpected FP on: {why_not}")

        # Genuine positive symptom-patching claims (including after adversative '但') MUST still warn!
        genuine_patches = [
            "仅针对单任务打补丁来消除该回合负分",
            "虽不依赖列名，但仅针对该任务修复报错",
            "Quick hotfix for a single task that failed validation",
        ]
        for bad_why in genuine_patches:
            with self.subTest(bad_why=bad_why):
                spec = HypothesisSpec(
                    has_frontmatter=True,
                    root_cause_class="variance_overfit",
                    root_cause="长时距协变量高方差导致预测偏移",
                    generalizable_capability="残差裁剪规则",
                    capability_form="template_model",
                    why_not_patch=bad_why,
                    has_attribution_fields=True,
                )
                warns = validate_attribution_fields(spec)
                self.assertTrue(any("why_not_patch" in w for w in warns), f"expected warning for: {bad_why}")

    def test_format_attribution_enum_reference_matches_ssot_constants(self) -> None:
        ref = format_attribution_enum_reference()
        for rc in ROOT_CAUSE_CLASSES:
            self.assertIn(f"`{rc}`", ref)
        for cf in CAPABILITY_FORMS:
            self.assertIn(f"`{cf}`", ref)


class TestV38HonestScissorsModulesScaffoldAndEvolverPrompt(unittest.TestCase):
    """Fix 4: honest scissors divergence alerts, always-on modules.md starter guide, compact evolver.md."""

    @staticmethod
    def _make_attr(*, tpl_i: float, ep_i: float, tpl_c: float, ep_c: float, task_id: str = "t1") -> dict:
        eot_i = ep_i - tpl_i
        eot_c = ep_c - tpl_c
        t_gain = tpl_c - tpl_i
        e_gain = ep_c - ep_i
        eot_gain = eot_c - eot_i
        return {
            "status": "complete",
            "matched_arm_tasks": 2,
            "expected_arm_tasks": 2,
            "expected_episodes": 2,
            "arms": {
                "incumbent": {
                    "harness": "d_inc",
                    "tasks": {
                        task_id: {
                            "template": {"status": "ok", "score": tpl_i},
                            "episode_mean": ep_i,
                            "episode_over_template": eot_i,
                            "episode_count": 2,
                            "scored_start_count": 0,
                        }
                    },
                },
                "a": {
                    "harness": "d_a",
                    "tasks": {
                        task_id: {
                            "template": {"status": "ok", "score": tpl_c},
                            "episode_mean": ep_c,
                            "episode_over_template": eot_c,
                            "episode_count": 2,
                            "scored_start_count": 1,
                        }
                    },
                },
            },
            "comparisons": {
                "a": {
                    "matched_tasks": 1,
                    "expected_tasks": 1,
                    "mean_on_matched_tasks": {
                        "template_gain": t_gain,
                        "episode_gain": e_gain,
                        "episode_over_template_gain": eot_gain,
                    },
                    "tasks": {
                        task_id: {
                            "template_gain": t_gain,
                            "episode_gain": e_gain,
                            "episode_over_template_gain": eot_gain,
                        }
                    },
                }
            },
        }

    def test_scissors_suppresses_weak_seed_and_non_degrading_candidates_and_prints_absolutes(self) -> None:
        # 1) Live V36 GH1 g2a false positive: naive seed (tpl_i=0.0, ep_i=0.1556) vs strong candidate
        #    (tpl_c=0.2169, ep_c=0.2247 -> eot_gain=-0.1478, yet ep_c > tpl_c and ep_c > ep_i!).
        attr_g2a = self._make_attr(tpl_i=0.0000, ep_i=0.1556, tpl_c=0.2169, ep_c=0.2247)
        sc_tasks, sc_mean = _scissors_divergences(
            attr_g2a["comparisons"]["a"], arms=attr_g2a["arms"], candidate_name="a"
        )
        self.assertEqual(sc_tasks, [])
        self.assertFalse(sc_mean)

        md_g2a = overview(
            {
                "incumbent": "d_inc",
                "rounds": [
                    {
                        "generation": 2,
                        "finished": True,
                        "episodes": [],
                        "candidates": [],
                        "template_attribution": attr_g2a,
                    }
                ],
            },
            {},
            ["t1"],
            {},
        )
        self.assertNotIn("剪刀差告警", md_g2a)
        # Absolute scores displayed alongside deltas so +0.0690 delta is never confused with absolute score!
        self.assertIn("+0.1556 → +0.2247", md_g2a)
        self.assertIn("+0.0000 → +0.2169", md_g2a)

        # 2) Non-weak incumbent (tpl_i=0.10, ep_i=0.20) vs stronger candidate (tpl_c=0.21, ep_c=0.22):
        #    eot_gain=-0.09 <= -0.015, yet ep_c (0.22) > tpl_c (0.21) and ep_c > ep_i -> NO false alarm!
        attr_healthy = self._make_attr(tpl_i=0.10, ep_i=0.20, tpl_c=0.21, ep_c=0.22)
        sc_h, sc_hm = _scissors_divergences(
            attr_healthy["comparisons"]["a"], arms=attr_healthy["arms"], candidate_name="a"
        )
        self.assertEqual(sc_h, [])
        self.assertFalse(sc_hm)

        # 3) Genuine scissors: candidate template improves (0.20 -> 0.24) while candidate episodes fall below
        #    its own template (0.225 < 0.24 - 0.005) -> MUST fire!
        attr_real_eot = self._make_attr(tpl_i=0.20, ep_i=0.21, tpl_c=0.24, ep_c=0.225)
        sc_r1, sc_r1m = _scissors_divergences(
            attr_real_eot["comparisons"]["a"], arms=attr_real_eot["arms"], candidate_name="a"
        )
        self.assertEqual(len(sc_r1), 1)
        self.assertTrue(sc_r1m)

        # 4) Genuine scissors: candidate template improves (0.20 -> 0.23) while episodes regress below incumbent
        #    (0.21 -> 0.195) -> MUST fire with absolute values in overview!
        attr_real_reg = self._make_attr(tpl_i=0.20, ep_i=0.21, tpl_c=0.23, ep_c=0.195, task_id="task_sc")
        md_real = overview(
            {
                "incumbent": "d_inc",
                "rounds": [
                    {
                        "generation": 3,
                        "finished": True,
                        "episodes": [],
                        "candidates": [],
                        "template_attribution": attr_real_reg,
                    }
                ],
            },
            {},
            ["task_sc"],
            {},
        )
        self.assertIn("剪刀差告警", md_real)
        self.assertIn("+0.2000→+0.2300", md_real)
        self.assertIn("+0.2100→+0.1950", md_real)

    def test_always_on_modules_md_starter_guide_is_compact_and_complete(self) -> None:
        import re
        import tomllib

        guide = render_modules_starter_guide()
        self.assertLessEqual(len(guide.splitlines()), 42)
        self.assertIn('schema = "ecogym.module/1"', guide)
        self.assertIn('scope = "predictor"', guide)
        self.assertIn("scaffold_module", guide)
        self.assertIn("500", guide)
        self.assertIn(format_attribution_enum_reference(), guide)
        # Embedded TOML example must be 100% valid TOML
        m = re.search(r"```toml\n(.*?)\n```", guide, re.DOTALL)
        assert m is not None
        parsed = tomllib.loads(m.group(1))
        self.assertEqual(parsed["schema"], "ecogym.module/1")
        self.assertEqual(parsed["scope"], "predictor")
        self.assertIn(parsed["attribution"]["root_cause_class"], ROOT_CAUSE_CLASSES)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            h_empty = base / "h_empty"
            h_empty.mkdir()
            self.assertEqual(render_modules_evidence(h_empty), guide)
            ev_dir = base / "ev"
            with Ledger(base / "ledger.db") as ledger:
                meta = write_evidence(
                    ev_dir,
                    ledger=ledger,
                    view={
                        "run_id": "evo:starter",
                        "seed": {"digest": "d0", "name": "seed"},
                        "incumbent": "d0",
                        "rounds": [],
                    },
                    tasks=["t1"],
                    names={"d0": "seed"},
                    incumbent=SimpleNamespace(digest="d0", root=h_empty),
                )
            self.assertTrue(meta.get("modules"))
            self.assertTrue((ev_dir / "modules.md").is_file())
            self.assertEqual((ev_dir / "modules.md").read_text(encoding="utf-8"), guide)
            self.assertNotIn("evidence/modules.md", (ev_dir / "overview.md").read_text(encoding="utf-8"))

    def test_evolver_md_strict_band_and_canonical_enum_coverage(self) -> None:
        text = EVOLVER_MD_PATH.read_text(encoding="utf-8")
        self.assertGreaterEqual(len(text), 3400)
        self.assertLessEqual(len(text), 3900)
        self.assertIn("scaffold_module", text)
        self.assertIn("evidence/modules.md", text)
        for rc in ROOT_CAUSE_CLASSES:
            with self.subTest(root_cause_class=rc):
                self.assertIn(rc, text)
        for cf in CAPABILITY_FORMS:
            with self.subTest(capability_form=cf):
                self.assertIn(cf, text)


if __name__ == "__main__":
    unittest.main()
