"""Regression tests for V44+ live interactive evolution audit fixes.

Covers:
1. Mode A module static validator allowing ``from __future__ import annotations`` while blocking
   bare ``import __future__``, wildcards, and unknown future directives.
2. ``_format_probe_gate_failure_rates`` reporting failing overall AC threshold and failing group
   AC thresholds (``group_active_control_pass_rates`` < ``required_group_active_control_pass_rates``).
3. ``_format_runner_error`` and ``EvolverTools._screen_result`` never emitting empty error details
   on ``fit_failed`` / ``crashed`` when ``trace`` or ``stderr`` carries diagnostics.
4. ``verify_sealed`` emitting ``split_means``/``split_modes`` (train vs holdout), preserving real
   Round-0 ``seed`` training episodes under explicit ``allow_mixed_scope=True``, and CLI
   ``_format_split_means_line`` rendering transparent train vs holdout sub-means.
5. ``EvolverTools.collect`` stripping or synthesizing stale incumbent ``harness.toml`` summaries
   on rejected candidates so ``evolve show`` never displays the incumbent summary under rejections.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ecogym.cli import _format_split_means_line
from ecogym.episodes.judge import JUDGE_PROTOCOL, _format_runner_error
from ecogym.episodes.tools import snapshot
from ecogym.evolution import verify
from ecogym.evolution.evolver import (
    EvolverTools,
    ProbeGateVerdict,
    _effective_template_digest,
    _format_probe_gate_failure_rates,
    _template_monolith_check,
    _template_user_python_modules,
    template_digest,
)
from ecogym.evolution.loop import EvolveConfig
from ecogym.harness import Harness, store
from ecogym.harness.modules import _check_python_purity
from ecogym.kernel.ledger import Ledger
from tests.ecogym.helpers import synthetic_bench


class TestV44LiveInteractiveFixes(unittest.TestCase):
    def test_mode_a_module_allows_future_annotations_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ok_file = root / "impl.py"
            ok_file.write_text(
                "from __future__ import annotations\n"
                "import numpy as np\n\n"
                "def run(x: list[float]) -> float:\n"
                "    return float(np.mean(x)) if x else 0.0\n",
                encoding="utf-8",
            )
            _, probs_ok = _check_python_purity(
                ok_file,
                rel="impl.py",
                local_stems=frozenset({"impl"}),
                valid_module_ids=frozenset(),
                is_test_file=False,
                target_stems=(),
            )
            self.assertEqual(probs_ok, [])

            bad_bare = root / "bad_bare.py"
            bad_bare.write_text("import __future__\n\ndef run(x):\n    return x\n", encoding="utf-8")
            _, probs_bare = _check_python_purity(
                bad_bare,
                rel="bad_bare.py",
                local_stems=frozenset({"bad_bare"}),
                valid_module_ids=frozenset(),
                is_test_file=False,
                target_stems=(),
            )
            self.assertTrue(any("__future__" in p for p in probs_bare), probs_bare)

            bad_star = root / "bad_star.py"
            bad_star.write_text("from __future__ import *\n\ndef run(x):\n    return x\n", encoding="utf-8")
            _, probs_star = _check_python_purity(
                bad_star,
                rel="bad_star.py",
                local_stems=frozenset({"bad_star"}),
                valid_module_ids=frozenset(),
                is_test_file=False,
                target_stems=(),
            )
            self.assertTrue(any("wildcard" in p for p in probs_star), probs_star)

            bad_feat = root / "bad_feat.py"
            bad_feat.write_text(
                "from __future__ import barry_as_FLUFL\n\ndef run(x):\n    return x\n",
                encoding="utf-8",
            )
            _, probs_feat = _check_python_purity(
                bad_feat,
                rel="bad_feat.py",
                local_stems=frozenset({"bad_feat"}),
                valid_module_ids=frozenset(),
                is_test_file=False,
                target_stems=(),
            )
            self.assertTrue(any("disallowed __future__ import" in p for p in probs_feat), probs_feat)

    def test_format_probe_gate_failure_rates_includes_group_ac_thresholds(self) -> None:
        verdict = ProbeGateVerdict(
            passed=False,
            reason="group_ac_floor",
            mode="relative_to_incumbent",
            candidate_pass_rate=0.75,
            required_pass_rate=0.70,
            incumbent_pass_rate=0.70,
            active_control_pass_rate=0.62,
            required_active_control_pass_rate=0.70,
            group_probe_pass_rates={"agc_cucumber_2018_v2": 0.60, "agc_tomato_2019_v2": 0.90},
            required_group_probe_pass_rates={"agc_cucumber_2018_v2": 0.50, "agc_tomato_2019_v2": 0.50},
            group_active_control_pass_rates={"agc_cucumber_2018_v2": 0.40, "agc_tomato_2019_v2": 0.85},
            required_group_active_control_pass_rates={"agc_cucumber_2018_v2": 0.50, "agc_tomato_2019_v2": 0.50},
        )
        bits = _format_probe_gate_failure_rates(verdict)
        joined = " | ".join(bits)
        self.assertIn("62.0%<70.0%", joined)
        self.assertIn("分组主动控制下限未达标", joined)
        self.assertIn("agc_cucumber_2018_v2=40.0%<50.0%", joined)
        self.assertNotIn("agc_tomato_2019_v2=85.0%", joined)

    def test_runner_error_and_screen_result_preserve_fit_failed_details(self) -> None:
        trace_sample = (
            "Traceback (most recent call last):\n"
            '  File "predictor.py", line 42, in fit\n'
            '    x = df["col_x"]\n'
            "KeyError: 'col_x'\n"
        )
        msg_with_trace = _format_runner_error(
            {"op": "error", "message": "KeyError: 'col_x'", "trace": trace_sample},
            include_trace_tail=True,
        )
        self.assertIn("KeyError: 'col_x'", msg_with_trace)
        self.assertIn('File "predictor.py", line 42, in fit', msg_with_trace)

        trace_empty = (
            "Traceback (most recent call last):\n"
            '  File "predictor.py", line 7, in fit\n'
            "AssertionError\n"
        )
        msg_empty = _format_runner_error(
            {"op": "error", "message": "", "trace": trace_empty},
            include_trace_tail=True,
        )
        self.assertIn("AssertionError", msg_empty)
        self.assertIn("line 7", msg_empty)

        self.assertTrue(len(_format_runner_error({"op": "error", "message": ""})) > 0)

        res = EvolverTools._screen_result(
            "broken_var",
            {
                "t1": {
                    "status": "fit_failed",
                    "coverage": 0.0,
                    "score": None,
                    "errors": [],
                    "stderr": "Traceback...\nValueError: singular matrix in fit()\n",
                }
            },
            {"t1": {"status": "ok", "score": 0.2}},
        )
        self.assertEqual(res["status"], "failed")
        self.assertNotIn("错误 []", res["problem"])
        self.assertIn("singular matrix in fit()", res["problem"])
        self.assertIn("singular matrix in fit()", res["failed_tasks"][0]["error"])

        res_empty = EvolverTools._screen_result(
            "silent_crash",
            {"t1": {"status": "fit_failed", "coverage": 0.0, "score": None, "errors": [], "stderr": ""}},
            {"t1": {"status": "ok", "score": 0.2}},
        )
        self.assertNotIn("错误 []", res_empty["problem"])
        self.assertIn("fit_failed", res_empty["problem"])

    def test_sealed_split_means_and_allow_mixed_scope_preserves_seed_episodes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home = root / "home"
            home.mkdir()
            ledger_path = home / "ledger.sqlite3"
            run_id = "evo:mixed-split-test"

            def _make_stored(name: str, summary: str, val: float) -> tuple[Harness, str]:
                hdir = root / f"src-{name}"
                (hdir / "template").mkdir(parents=True)
                (hdir / "memory").mkdir(parents=True)
                (hdir / "template" / "predictor.py").write_text(
                    "class Predictor:\n"
                    "    def __init__(self, spec): self.spec = spec\n"
                    "    def fit(self, history): pass\n"
                    "    def forecast(self, history):\n"
                    f"        return {{t: [{val}] * len(self.spec['horizons']) for t in self.spec['targets']}}\n",
                    encoding="utf-8",
                )
                (hdir / "instructions.md").write_text("Follow rules.\n", encoding="utf-8")
                (hdir / "memory" / "lessons.md").write_text("# Notes\n", encoding="utf-8")
                (hdir / "harness.toml").write_text(
                    f'name = "{name}"\nsummary = "{summary}"\n\n[agent]\nmodel = "deepseek-v4-pro"\n',
                    encoding="utf-8",
                )
                with patch.dict("os.environ", {"ECOGYM_HOME": str(home)}):
                    stored = store(Harness.load(hdir))
                snap_d = root / f"snap-{name}"
                snap_d.mkdir(parents=True)
                return stored, snapshot(stored.root / "template", snap_d)

            with patch.dict("os.environ", {"ECOGYM_HOME": str(home)}):
                seed_h, _ = _make_stored("seed-mixed", "seed", 0.0)
                final_h, final_tpl_dig = _make_stored("final-mixed", "final", 1.0)
                cfg = EvolveConfig(suite="demo.suite", repeats=1)
                suite = SimpleNamespace(
                    id="demo.suite",
                    digest="suite-demo",
                    gates=SimpleNamespace(require_probes=False, max_diagnostic_violation_rate=None),
                    tasks=lambda split: (
                        [SimpleNamespace(id="train_a")]
                        if split == "train"
                        else [SimpleNamespace(id="hold_b")]
                    ),
                )
                with Ledger(ledger_path) as db:
                    db.append(
                        run_id,
                        "evolve_started",
                        {
                            "seed": {"digest": seed_h.digest},
                            "suite": {"digest": "suite-demo"},
                            "config": cfg.to_dict(),
                        },
                    )
                    ep_tr = "ep:seed-train-0"
                    ep_ho_s = "ep:seed-hold-0"
                    ep_ho_f = "ep:final-hold-0"
                    for eid, h_dig, tid, ep_role in (
                        (ep_tr, seed_h.digest, "train_a", "incumbent"),
                        (ep_ho_s, seed_h.digest, "hold_b", verify.HOLDOUT),
                        (ep_ho_f, final_h.digest, "hold_b", verify.HOLDOUT),
                    ):
                        db.append(
                            eid,
                            "episode_started",
                            {
                                "task_id": tid,
                                "harness": {"digest": h_dig},
                                "model": "deepseek-v4-pro",
                                "minutes": cfg.minutes,
                                "tokens": cfg.tokens,
                                "local_selection": cfg.local_selection,
                                "context": {"role": ep_role},
                            },
                        )
                        db.append(
                            eid,
                            "episode_scored",
                            {
                                "digest": f"{eid}-prog",
                                "score": 0.25,
                                "interval": None,
                                "predictions": str(root / "agent.npz"),
                                "judge_protocol": JUDGE_PROTOCOL,
                            },
                        )
                        db.append(
                            eid,
                            "episode_finished",
                            {"status": "finished", "trajectory": {"dir": str(root)}},
                        )
                    db.append(run_id, "round_started", {"generation": 0, "incumbent": seed_h.digest})
                    db.append(
                        run_id,
                        "episodes_finished",
                        {
                            "episodes": [
                                {
                                    "episode": ep_tr,
                                    "task": "train_a",
                                    "harness": seed_h.digest,
                                    "role": "incumbent",
                                    "status": "finished",
                                    "score": 0.25,
                                }
                            ]
                        },
                    )
                    db.append(run_id, "round_finished", {"generation": 0, "incumbent": seed_h.digest})
                    db.append(run_id, "round_started", {"generation": 1, "incumbent": seed_h.digest})
                    db.append(run_id, "candidate_proposed", {"generation": 1, "name": "a", "digest": final_h.digest})
                    db.append(run_id, "round_planned", {"id": "plan-1", "fast_track": True})
                    db.append(
                        run_id,
                        "episodes_finished",
                        {
                            "episodes": [
                                {
                                    "episode": "fast:g1-inc",
                                    "task": "train_a",
                                    "harness": seed_h.digest,
                                    "role": "incumbent",
                                    "status": "finished",
                                    "score": 0.0,
                                    "fast_track": True,
                                },
                                {
                                    "episode": "fast:g1-a",
                                    "task": "train_a",
                                    "harness": final_h.digest,
                                    "role": "candidate",
                                    "candidate": "a",
                                    "status": "finished",
                                    "score": 0.35,
                                    "fast_track": True,
                                    "program_digest": final_tpl_dig,
                                },
                            ]
                        },
                    )
                    db.append(
                        run_id,
                        "harness_adopted",
                        {"generation": 1, "name": "a", "digest": final_h.digest, "delta": 0.35},
                    )
                    db.append(run_id, "round_finished", {"generation": 1, "incumbent": final_h.digest, "adopted": "a"})
                    db.append(run_id, "evolve_finished", {"final": final_h.digest})
                    db.append(
                        run_id,
                        "holdout_verified",
                        {
                            "complete": True,
                            "versions": {
                                "seed": {
                                    "digest": seed_h.digest,
                                    "episodes": {"hold_b": {"episode": ep_ho_s, "status": "finished", "score": 0.30}},
                                },
                                "final": {
                                    "digest": final_h.digest,
                                    "episodes": {"hold_b": {"episode": ep_ho_f, "status": "finished", "score": 0.38}},
                                },
                            },
                        },
                    )

                    view = verify.fold(db.events(run_id))
                    bench = synthetic_bench()
                    with (
                        patch.object(verify, "_key_bench", return_value=bench),
                        patch.object(verify, "suite_spec", return_value=suite),
                    ):
                        looks_def, miss_def = verify.sealed_plan(
                            db, view, suite, "validation", prefer_episodes_on_mixed=False
                        )
                        self.assertEqual(miss_def, [])
                        seed_train_def = next(lk for lk in looks_def if lk.label == "seed" and lk.task == "train_a")
                        self.assertEqual(seed_train_def.mode, verify.TEMPLATE_DIRECT)

                        looks_mix, miss_mix = verify.sealed_plan(
                            db, view, suite, "validation", prefer_episodes_on_mixed=True
                        )
                        self.assertEqual(miss_mix, [])
                        seed_train_mix = next(lk for lk in looks_mix if lk.label == "seed" and lk.task == "train_a")
                        final_train_mix = next(lk for lk in looks_mix if lk.label == "final" and lk.task == "train_a")
                        self.assertEqual(seed_train_mix.mode, "episodes")
                        self.assertEqual(seed_train_mix.episodes, (ep_tr,))
                        self.assertEqual(final_train_mix.mode, verify.TEMPLATE_DIRECT)

                line = _format_split_means_line(
                    {
                        "scope": "hybrid_paired",
                        "split_means": {
                            "train": {"seed": 0.0, "final": 0.3712},
                            "holdout": {"seed": 0.3375, "final": 0.3921},
                        },
                        "split_modes": {
                            "train": {"seed": "template_direct", "final": "template_direct"},
                            "holdout": {"seed": "episodes", "final": "episodes"},
                        },
                    }
                )
                self.assertIn("train (seed=template_direct, final=template_direct): seed +0.0000, final +0.3712", line)
                self.assertIn("holdout (seed=episodes, final=episodes): seed +0.3375, final +0.3921", line)

    def test_rejected_candidate_does_not_leak_stale_incumbent_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inc_dir = root / "inc"
            (inc_dir / "template").mkdir(parents=True)
            (inc_dir / "memory").mkdir(parents=True)
            (inc_dir / "template" / "predictor.py").write_text(
                "class Predictor:\n    def __init__(self, s): pass\n    def fit(self, h): pass\n"
                "    def forecast(self, h): return {}\n",
                encoding="utf-8",
            )
            (inc_dir / "instructions.md").write_text("Follow rules.\n", encoding="utf-8")
            (inc_dir / "memory" / "lessons.md").write_text("# Notes\n", encoding="utf-8")
            (inc_dir / "harness.toml").write_text(
                'name = "inc"\nsummary = "INCUMBENT STALE SUMMARY"\n\n[agent]\nmodel = "deepseek-v4-pro"\n',
                encoding="utf-8",
            )
            inc = Harness.load(inc_dir)
            ev_root = root / "ev"
            (ev_root / "work" / "candidates" / "a").mkdir(parents=True)
            (ev_root / "work" / "proposals").mkdir(parents=True)
            tools = EvolverTools(
                root=ev_root,
                incumbent=inc,
                names=("a",),
                tag="test",
                smoke=None,
                runtime=None,
                limits=None,
                forbidden=(),
                deadline=1e18,
                usage=lambda: {},
                event=lambda *_a, **_k: None,
                generation=1,
            )
            fake_result = {
                "name": "a",
                "ok": False,
                "status": "invalid",
                "summary": "INCUMBENT STALE SUMMARY",
                "proposal": "",
                "changes": [],
                "problems": ["broken"],
                "warnings": [],
                "template_only": False,
            }
            with patch.object(tools, "inspect", return_value=(fake_result, None)):
                found = tools.collect()
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["summary"], "")

    def test_template_user_python_modules_excludes_variant_modules_only_when_opted_in(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vdir = root / "v1"
            (vdir / "modules" / "valid_mod").mkdir(parents=True)
            (vdir / "modules" / "no_toml").mkdir(parents=True)
            (vdir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            (vdir / "modules" / "valid_mod" / "module.toml").write_text(
                'id = "valid_mod"\nscope = "predictor"\nkind = "calibrator"\n',
                encoding="utf-8",
            )
            big_body = "\n".join(f"x_{i} = {i}" for i in range(1400)) + "\n"
            (vdir / "modules" / "valid_mod" / "impl.py").write_text(big_body, encoding="utf-8")
            (vdir / "modules" / "no_toml" / "stray.py").write_text("y = 1\n", encoding="utf-8")

            # Default (candidates/*/template): MUST NOT skip template/modules/ even with module.toml.
            default_rels = {rel for rel, _, _ in _template_user_python_modules(vdir)}
            self.assertIn("modules/valid_mod/impl.py", default_rels)
            self.assertIn("modules/no_toml/stray.py", default_rels)
            _, default_warn = _template_monolith_check(vdir)
            self.assertIsNotNone(default_warn)
            assert default_warn is not None
            self.assertIn("modules/valid_mod/impl.py", default_warn)

            # Opt-in (variants/<v>/ validated separately by validate_modules): skips valid Mode A modules only.
            opt_rels = {rel for rel, _, _ in _template_user_python_modules(vdir, exclude_variant_modules=True)}
            self.assertNotIn("modules/valid_mod/impl.py", opt_rels)
            self.assertIn("modules/no_toml/stray.py", opt_rels)
            self.assertIn("predictor.py", opt_rels)
            block_opt, warn_opt = _template_monolith_check(vdir, exclude_variant_modules=True)
            self.assertIsNone(block_opt)
            self.assertIsNone(warn_opt)

    def test_effective_template_digest_matches_screen_and_candidate_for_reachable_modules(self) -> None:
        def _write_mod(mod_dir: Path, mod_id: str, impl_src: str) -> None:
            d = mod_dir / mod_id
            d.mkdir(parents=True, exist_ok=True)
            (d / "module.toml").write_text(
                'schema = "ecogym.module/1"\n'
                f'id = "{mod_id}"\n'
                "version = 1\n"
                'kind = "calibrator"\n'
                'scope = "predictor"\n'
                f'summary = "{mod_id} test module"\n'
                'entrypoint = "impl:run"\n'
                "timeout_ms = 2000\n"
                'requires = ["numpy"]\n'
                "\n[contract]\n"
                'inputs = "x"\n'
                'outputs = "y"\n'
                "deterministic = true\n"
                "causal = true\n"
                "domain_agnostic = true\n"
                "\n[attribution]\n"
                'root_cause_class = "variance_overfit"\n'
                'mechanism = "Deterministic numeric helper"\n'
                'generalization_scope = "Any numeric predictor"\n'
                'why_not_patch = "Pure reusable math primitive"\n'
                'evidence_refs = ["triage.md"]\n',
                encoding="utf-8",
            )
            (d / "impl.py").write_text(impl_src, encoding="utf-8")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pred_b = (
                "from harness_modules.cand_b_mod import run\n\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history): pass\n"
                "    def forecast(self, history): return run(history)\n"
            )
            # Screen staging: inherits incumbent's inc_mod + overlays cand_b_mod + transitive helper_mod
            scr = root / "screen_stage"
            (scr / "template").mkdir(parents=True)
            (scr / "template" / "predictor.py").write_text(pred_b, encoding="utf-8")
            _write_mod(scr / "modules", "inc_mod", "def run(x):\n    return 1\n")
            _write_mod(
                scr / "modules",
                "cand_b_mod",
                "from harness_modules.helper_mod import run as hrun\n\ndef run(x):\n    return hrun(x)\n",
            )
            _write_mod(scr / "modules", "helper_mod", "def run(x):\n    return 2\n")

            # Candidate staging: removed unused inc_mod, kept cand_b_mod + helper_mod
            cand = root / "cand_stage"
            (cand / "template").mkdir(parents=True)
            (cand / "template" / "predictor.py").write_text(pred_b, encoding="utf-8")
            _write_mod(
                cand / "modules",
                "cand_b_mod",
                "from harness_modules.helper_mod import run as hrun\n\ndef run(x):\n    return hrun(x)\n",
            )
            _write_mod(cand / "modules", "helper_mod", "def run(x):\n    return 2\n")

            dig_scr = _effective_template_digest(scr / "template")
            dig_cand = _effective_template_digest(cand / "template")
            self.assertNotEqual(dig_scr, template_digest(scr / "template"))
            self.assertEqual(dig_scr, dig_cand)

            # Mutating unused inc_mod does NOT invalidate cache digest
            (scr / "modules" / "inc_mod" / "impl.py").write_text("def run(x):\n    return 999\n", encoding="utf-8")
            self.assertEqual(_effective_template_digest(scr / "template"), dig_cand)

            # Mutating transitive helper_mod DOES invalidate cache digest
            (scr / "modules" / "helper_mod" / "impl.py").write_text("def run(x):\n    return 3\n", encoding="utf-8")
            self.assertNotEqual(_effective_template_digest(scr / "template"), dig_cand)

            # Dynamic dispatch conservatively hashes ALL modules (mutating inc_mod changes digest)
            dyn_pred = (
                "import harness_modules\n\n"
                "def call_any(name, x):\n"
                "    return harness_modules.invoke(name, x)\n"
            )
            (scr / "template" / "predictor.py").write_text(dyn_pred, encoding="utf-8")
            dig_dyn_1 = _effective_template_digest(scr / "template")
            (scr / "modules" / "inc_mod" / "impl.py").write_text("def run(x):\n    return 1234\n", encoding="utf-8")
            dig_dyn_2 = _effective_template_digest(scr / "template")
            self.assertNotEqual(dig_dyn_1, dig_dyn_2)


if __name__ == "__main__":
    unittest.main()
