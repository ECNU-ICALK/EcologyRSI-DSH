"""V21 root-cause regression tests for evolver.py and evolver.md.

Covers all 4 V21 evolver fix groups (zero domain hardcoding, zero band-aids):
1. [P0] Decouple non-fast-track `check_candidate` probe gate from episode probe rate
   (eliminating Run #1's 7.6h 0-episode deadlock) + pool `_observed_incumbent_episode_probe_rate`
   across ALL valid incumbent episodes across rounds.
2. [P0] Mode B standalone tabular contract parity (`tabular_features` lazy integration + V2 fallback),
   per-column future env/action features (fixing 8-env scalar averaging), constant-zero non-negative
   segment preservation + `spec["bounds"]` clipping, non-silent `control_blind=False` default for
   built-in tabular trainers, `control_blind=True` N/A & blend diagnostics surfacing,
   `train_prefix_schema.json` key alignment, and `model_tool_seconds` / `device_used` rollup.
3. [P0/P1] Persist `bootstrap_frontier` specialists post-bootstrap, disqualify failed `relay_stages`
   from `frontier_local_scores`, soften `FRONTIER_DROP` for distinct model families (`err_corr < 0.90`),
   scaffold-aware `HARD_OVERLAP_EDITS`, raw `err_corr >= 0.992` downgrade on new family / 100% task wins,
   exclude generic `^v\\d+$` tokens from `forbidden_terms()`, anti-crash auto-seeding (`tpl_task_delta < -0.03`),
   and black-box `future_known`-drop & origin-mutation warnings.
4. [P1] First-principles `evolver.md` upgrade (4 domain-general paradigms, zero domain terms).
"""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes.judge import Limits, calibration_fit_prefix_data, predictor_spec
from ecogym.episodes.models import ArtifactStore, ModelToolsConfig, ModelToolsContext
from ecogym.episodes.sandbox import discover_runtime
from ecogym.evaluation.harness import Bench, Evaluation
from ecogym.evaluation.suite import evaluate_probe_gate
from ecogym.evolution.evolver import (
    HARD_OVERLAP_EDITS,
    PARADIGM_SWITCH_MAX_ERR_CORR,
    EvolverSettings,
    EvolverTools,
    _build_train_prefix_schema_preview,
    _collect_disqualified_frontier_digests,
    _is_disqualified_frontier_candidate,
    _observed_incumbent_episode_probe_rate,
    _resolve_probe_gate_incumbent,
    _select_eligible_island_member,
    _select_persisted_bootstrap_frontier,
    _template_crash_digests,
    archive_versions,
    copy_tree,
    forbidden_terms,
    probe_future_known_only_drop_warnings,
    probe_origin_mutation_warnings,
    run_evolver,
    smoke_cache_key,
    template_digest,
)
from ecogym.evolution.fold import fold
from ecogym.harness import Harness, normalize, resolve, seed, store
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.spec import Target
from ecogym.task.suite import SuiteGates, SuiteSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_multi_env_action_bench(
    task_id: str = "v21.ctrl@1",
    *,
    dataset: str = "v21_ctrl_ds",
    targets: tuple[str, ...] = ("y_main",),
    horizons: tuple[int, ...] = (1, 3),
    days: int = 24,
    seed_val: int = 21,
    n_env_cols: int = 4,
    with_probes: bool = True,
    with_segments: bool = False,
    with_future_only_col: bool = False,
    lo: float | None = 0.0,
    hi: float | None = 25.0,
) -> Bench:
    rng = np.random.default_rng(seed_val)
    n_rows = days * 24
    hours = np.arange(1_000_000, 1_000_000 + n_rows, dtype=np.int64)
    cols_data: dict[str, np.ndarray] = {}
    specs: dict[str, ColumnSpec] = {}
    env_names = [f"env_cov_{i}" for i in range(n_env_cols)]
    for i, ename in enumerate(env_names):
        cols_data[ename] = np.sin(2.0 * np.pi * (hours % 24) / 24.0 + 0.5 * i) + 0.2 * rng.normal(size=n_rows)
        specs[ename] = ColumnSpec(ename, "environment", "u")
    act = (rng.random(n_rows) < 0.30).astype(np.float64)
    cols_data["act_u"] = act
    specs["act_u"] = ColumnSpec("act_u", "action", "u")

    fut_only_3d: dict[str, np.ndarray] = {}
    vintage_specs: dict[str, ColumnSpec] = {}
    if with_future_only_col:
        max_h = max(horizons)
        fk_mat = rng.normal(0.0, 1.0, size=(n_rows, max_h))
        fut_only_3d["fut_only_forecast"] = fk_mat
        vintage_specs["fut_only_forecast"] = ColumnSpec("fut_only_forecast", "environment", "u")

    for idx, t_name in enumerate(targets):
        base_sig = 10.0 + 1.5 * idx + 0.9 * cols_data[env_names[0]] - 0.9 * cols_data[env_names[-1]] - 1.5 * act
        y_vals = base_sig + 0.15 * rng.normal(size=n_rows)
        if lo is not None:
            y_vals = np.maximum(y_vals, lo + 1.0)
        if hi is not None:
            y_vals = np.minimum(y_vals, hi - 1.0)
        cols_data[t_name] = y_vals
        specs[t_name] = ColumnSpec(t_name, "state", "u")

    seg_map = (
        {"A": np.repeat(np.arange(max(1, n_rows // 24), dtype=np.int64), 24)[:n_rows]}
        if with_segments
        else None
    )
    frame = Frame.build(
        dataset,
        "1h",
        [("A", hours, cols_data)],
        specs,
        vintages={"A": fut_only_3d} if fut_only_3d else None,
        vintage_specs=vintage_specs if vintage_specs else None,
        segment_ids=seg_map,
    )
    probes = (
        (
            {
                "name": "act_lowers_y",
                "column": "act_u",
                "target": targets[0],
                "delta": 1.0,
                "expected_sign": -1,
                "horizons": horizons,
                "min_compliance": 0.75,
            },
        )
        if with_probes
        else ()
    )
    task = synthetic_task(
        id=task_id,
        dataset=dataset,
        targets=tuple(Target(t, 1.0, lo=lo, hi=hi) for t in targets),
        horizons=horizons,
        exogenous_roles=("environment", "action"),
        known_future_roles=("environment", "action"),
        probes=probes,
    )
    return synthetic_bench(task=task, frame=frame)


def _make_custom_harness(
    root: Path,
    *,
    name: str = "h_custom",
    summary: str = "custom harness",
    predictor_code: str | None = None,
    ecotk_helpers: dict[str, str] | None = None,
) -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "harness.toml").write_text(
        f'name = "{name}"\n'
        f'summary = "{summary}"\n'
        "[agent]\n"
        'model = "deepseek-v4-flash"\n'
        'reasoning_effort = "low"\n'
        "web_search = false\n"
        "subagent_depth = 0\n"
        "parallel_tool_calls = 4\n",
        encoding="utf-8",
    )
    (root / "instructions.md").write_text("# Instructions\nWork cleanly.\n", encoding="utf-8")
    tpl = root / "template"
    tpl.mkdir(parents=True, exist_ok=True)
    if predictor_code is None:
        predictor_code = (
            "import numpy as np\n"
            "class Predictor:\n"
            "    def __init__(self, spec): self.spec = spec\n"
            "    def fit(self, history, future=None): return None\n"
            "    def forecast(self, history, future=None):\n"
            "        out = {}\n"
            "        for t in self.spec['targets']:\n"
            "            s = history[t].to_numpy(dtype=float)\n"
            "            fin = s[np.isfinite(s)]\n"
            "            v = float(fin[-1]) if fin.size else 0.0\n"
            "            out[t] = [v for _ in self.spec['horizons']]\n"
            "        return out\n"
        )
    (tpl / "predictor.py").write_text(predictor_code, encoding="utf-8")
    if ecotk_helpers:
        ecotk_dir = tpl / "ecotk"
        ecotk_dir.mkdir(parents=True, exist_ok=True)
        (ecotk_dir / "__init__.py").write_text("", encoding="utf-8")
        for fname, code in ecotk_helpers.items():
            (ecotk_dir / fname).write_text(code, encoding="utf-8")
    return normalize(root, name=name, parent="", author="test")


def _make_tools(
    root: Path,
    *,
    benches: list[Bench],
    incumbent: Harness | None = None,
    names: tuple[str, ...] = ("a",),
    archived: dict[str, Harness] | None = None,
    model_context: ModelToolsContext | None = None,
    events_log: list | None = None,
    fast_track_active: bool = False,
    bootstrap_mode: bool = False,
    stagnant_rounds: int = 0,
    paradigm_switch_slots: set[str] | tuple[str, ...] = (),
    frontier_local_scores: dict[str, float] | None = None,
    excluded_frontier_digests: set[str] | tuple[str, ...] = (),
    shared_judged: dict | None = None,
    shared_evals: dict | None = None,
    suite_gates: SuiteGates | None = None,
    incumbent_episode_probe_rate: float | None = None,
    forbidden: tuple[str, ...] = (),
) -> EvolverTools:
    inc = incumbent if incumbent is not None else seed()
    (root / "work" / "candidates").mkdir(parents=True, exist_ok=True)
    (root / "work" / "proposals").mkdir(parents=True, exist_ok=True)
    (root / "work" / "variants").mkdir(parents=True, exist_ok=True)
    (root / "work" / "evidence").mkdir(parents=True, exist_ok=True)
    for nm in names:
        cdir = root / "work" / "candidates" / nm
        if not cdir.exists():
            copy_tree(inc.root, cdir)
    return EvolverTools(
        root=root,
        incumbent=inc,
        names=names,
        tag="v21test",
        smoke=benches[0],
        others=benches[1:],
        runtime=discover_runtime(),
        limits=Limits(),
        forbidden=forbidden,
        deadline=clock.now() + 3600.0,
        usage=dict,
        event=(lambda k, b: events_log.append((k, b))) if events_log is not None else (lambda *_: None),
        generation=2,
        workers=2,
        archived=archived,
        stagnant_rounds=stagnant_rounds,
        paradigm_switch_slots=paradigm_switch_slots,
        model_context=model_context,
        fast_track_active=fast_track_active,
        bootstrap_mode=bootstrap_mode,
        frontier_local_scores=frontier_local_scores,
        excluded_frontier_digests=excluded_frontier_digests,
        shared_judged=shared_judged,
        shared_evals=shared_evals,
        suite_gates=suite_gates,
        incumbent_episode_probe_rate=incumbent_episode_probe_rate,
    )


def _patch_cand(cand_dir: Path, summary: str, extra_code: str) -> None:
    ht = cand_dir / "harness.toml"
    txt = ht.read_text(encoding="utf-8")
    ht.write_text(txt.replace('summary = "seed"', f'summary = "{summary}"'), encoding="utf-8")
    pred = cand_dir / "template" / "predictor.py"
    pred.write_text(pred.read_text(encoding="utf-8") + "\n" + extra_code + "\n", encoding="utf-8")


class _MiniFrame:
    """Minimal pandas-compatible frame view for testing rendered templates without pandas."""

    def __init__(self, data: dict[str, list[float] | np.ndarray], index: np.ndarray | None = None) -> None:
        self._cols = {k: np.asarray(v, dtype=np.float64) for k, v in data.items()}
        self.columns = list(self._cols.keys())
        self._n = len(next(iter(self._cols.values()))) if self._cols else 0
        self.index = index if index is not None else np.arange(self._n, dtype=np.int64)

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, col: str) -> _MiniSeries:
        return _MiniSeries(self._cols[col])


class _MiniSeries:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=np.float64)
        self.iloc = self

    def __getitem__(self, idx: int) -> float:
        return float(self._arr[idx])

    def to_numpy(self, dtype=np.float64, copy: bool = False) -> np.ndarray:
        out = self._arr.astype(dtype, copy=copy)
        return out.copy() if copy else out


# ---------------------------------------------------------------------------
# 1. [P0] Probe Gate Decoupling & Episode Probe Pooling
# ---------------------------------------------------------------------------


class TestV21ProbeGateDecouplingAndPooling(unittest.TestCase):
    def test_non_fast_track_caps_naive_incumbent_at_min_probe_pass_rate_and_fast_track_enforces_full(self) -> None:
        gates = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
        )
        ref_naive = {"t1": {"probe_status": "failed", "probe_pass_rate": 0.3412, "probe_passed": False}}
        ref_reports_naive = {"t1": {"status": "ok", "score": 0.0, "coverage": 1.0}}

        # V31 Pillar 1: naive seed escape returns (None, None) regardless of fast_track or episode probe rate;
        # evaluate_probe_gate(..., incumbent_is_naive_template=True) enforces protocol floor 0.70 only!
        eff_p_pre, eff_r_pre = _resolve_probe_gate_incumbent(
            ref_naive, gates, 0.8173, ref_reports=ref_reports_naive, fast_track=False
        )
        self.assertIsNone(eff_p_pre)
        self.assertIsNone(eff_r_pre)
        v_pre = evaluate_probe_gate(
            {"t1": {"probe_status": "ok", "probe_pass_rate": 0.75, "probe_passed": False}},
            gates,
            incumbent_probes=eff_p_pre,
            incumbent_pass_rate=eff_r_pre,
            incumbent_is_naive_template=True,
        )
        self.assertTrue(v_pre.passed)
        self.assertAlmostEqual(v_pre.required_pass_rate or 0.0, 0.70, places=4)

        # Bare template below 70% still fails outer hard gate
        v_low = evaluate_probe_gate(
            {"t1": {"probe_status": "ok", "probe_pass_rate": 0.68, "probe_passed": False}},
            gates,
            incumbent_probes=eff_p_pre,
            incumbent_pass_rate=eff_r_pre,
            incumbent_is_naive_template=True,
        )
        self.assertFalse(v_low.passed)

        # Fast-track on naive seed ALSO returns (None, None) (deleted V21 fast_track episode-probe inflation!)
        eff_p_ft, eff_r_ft = _resolve_probe_gate_incumbent(
            ref_naive, gates, 0.8173, ref_reports=ref_reports_naive, fast_track=True
        )
        self.assertIsNone(eff_p_ft)
        self.assertIsNone(eff_r_ft)
        v_ft = evaluate_probe_gate(
            {"t1": {"probe_status": "ok", "probe_pass_rate": 0.75, "probe_passed": False}},
            gates,
            incumbent_probes=eff_p_ft,
            incumbent_pass_rate=eff_r_ft,
            incumbent_is_naive_template=True,
        )
        self.assertTrue(v_ft.passed)
        self.assertAlmostEqual(v_ft.required_pass_rate or 0.0, 0.70, places=4)

        # Non-naive incumbent still anchors strictly to static template ref_probes (non-regression preserved!)
        ref_strong = {"t1": {"probe_status": "passed", "probe_pass_rate": 0.84, "probe_passed": True}}
        ref_reports_strong = {"t1": {"status": "ok", "score": 0.25, "coverage": 1.0}}
        eff_p_st, eff_r_st = _resolve_probe_gate_incumbent(
            ref_strong, gates, 0.95, ref_reports=ref_reports_strong, fast_track=False
        )
        self.assertEqual(eff_p_st, ref_strong)
        self.assertIsNone(eff_r_st)

    def test_check_candidate_emits_advisory_warning_instead_of_blocking_non_fast_track_template(self) -> None:
        bench = _make_multi_env_action_bench(task_id="v21.pr@1", days=20, seed_val=3)
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        inc_rep = {
            bench.task.id: {
                "status": "ok", "score": 0.0, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                "errors": [], "stderr": "", "cells": [{"cell": "y_main@1", "skill": 0.0}],
                "forecast_digest": "fd_inc",
                "probes": {"probe_status": "failed", "probe_pass_rate": 0.34, "probe_passed": False, "sample_size": 32},
            }
        }
        cand_rep_weak = {
            bench.task.id: {
                "status": "ok", "score": 0.10, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                "errors": [], "stderr": "", "cells": [{"cell": "y_main@1", "skill": 0.10}],
                "forecast_digest": "fd_cand_weak",
                "probes": {
                    "probe_status": "ok", "probe_pass_rate": 0.76, "probe_passed": False,
                    "failed_probes": ["act_lowers_y"], "sample_size": 24,
                },
            }
        }
        cand_rep = {
            bench.task.id: {
                "status": "ok", "score": 0.24, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                "errors": [], "stderr": "", "cells": [{"cell": "y_main@1", "skill": 0.24}],
                "forecast_digest": "fd_cand",
                "probes": {
                    "probe_status": "ok", "probe_pass_rate": 0.76, "probe_passed": False,
                    "failed_probes": ["act_lowers_y"], "sample_size": 24,
                },
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # V31 Pillar 1: naive seed escape uses protocol floor 0.70 (screen 0.60) monotonically across
            # weak/strong/fast-track candidates — 76% PASSES cleanly, while < 60% IS hard-blocked!
            tools_pre = _make_tools(
                root / "pre",
                benches=[bench],
                suite_gates=gates,
                incumbent_episode_probe_rate=0.8173,
                fast_track_active=False,
            )
            _patch_cand(tools_pre.work / "candidates" / "a", "bare cross-domain tpl", "x_pre = 1")
            with (
                patch.object(tools_pre, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools_pre, "_judge_template", return_value=cand_rep_weak),
            ):
                res_pre = tools_pre.check_candidate("a")
            self.assertTrue(res_pre["ok"], res_pre.get("problems"))

            # Strong candidate (>= 0.15) on naive seed at 76% ALSO passes (no inverted score cliff!)
            tools_strong = _make_tools(
                root / "strong",
                benches=[bench],
                suite_gates=gates,
                incumbent_episode_probe_rate=0.8173,
                fast_track_active=False,
            )
            _patch_cand(tools_strong.work / "candidates" / "a", "strong tpl", "x_strong = 1")
            with (
                patch.object(tools_strong, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools_strong, "_judge_template", return_value=cand_rep),
            ):
                res_strong = tools_strong.check_candidate("a")
            self.assertTrue(res_strong["ok"], res_strong.get("problems"))

            # Fast-track on naive seed: 76% PASSES, while 55% (< 60% screen floor) IS hard-blocked!
            cand_rep_55 = {
                bench.task.id: {
                    **cand_rep[bench.task.id],
                    "probes": {
                        "probe_status": "failed", "probe_pass_rate": 0.55, "probe_passed": False,
                        "failed_probes": ["act_lowers_y"], "sample_size": 24,
                    },
                }
            }
            tools_ft = _make_tools(
                root / "ft",
                benches=[bench],
                suite_gates=gates,
                incumbent_episode_probe_rate=0.8173,
                fast_track_active=True,
            )
            _patch_cand(tools_ft.work / "candidates" / "a", "fast-track tpl", "x_ft = 1")
            with (
                patch.object(tools_ft, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools_ft, "_judge_template", return_value=cand_rep_55),
            ):
                res_ft = tools_ft.check_candidate("a")
            self.assertFalse(res_ft["ok"])
            self.assertTrue(any("反事实物理单调性探针门控未通过" in p for p in res_ft["problems"]), res_ft["problems"])

            # Bootstrap mode: 0.60 floor enforced
            tools_boot = _make_tools(
                root / "boot",
                benches=[bench],
                suite_gates=gates,
                incumbent_episode_probe_rate=0.85,
                bootstrap_mode=True,
            )
            self.assertAlmostEqual(tools_boot._effective_bootstrap_probe_floor() or 0.0, 0.60, places=4)

    def test_observed_incumbent_episode_probe_rate_pools_all_rounds_and_deduplicates_reused(self) -> None:
        view = {
            "rounds": [
                {
                    "generation": 0,
                    "finished": True,
                    "incumbent": "d_seed",
                    "episodes": [
                        {"episode": "ep:1", "role": "incumbent", "harness": "d_seed", "task": "t1",
                         "probes": {"probe_status": "ok", "probe_pass_rate": 0.80}},
                        {"episode": "ep:2", "role": "incumbent", "harness": "d_seed", "task": "t1",
                         "probes": {"probe_status": "ok", "probe_pass_rate": 0.90}},
                        {"episode": "ep:3", "role": "incumbent", "harness": "d_seed", "task": "t2",
                         "probes": {"probe_status": "ok", "probe_pass_rate": 0.70}},
                        {"episode": "ep:4", "role": "incumbent", "harness": "d_seed", "task": "t2",
                         "probes": {"probe_status": "ok", "probe_pass_rate": 0.90}},
                    ],
                },
                {
                    "generation": 1,
                    "finished": True,
                    "incumbent": "d_seed",
                    # Reused subset of only the lower episodes (would be 0.75 if last-round-only!)
                    "episodes": [
                        {"episode": "ep:1", "role": "incumbent", "harness": "d_seed", "task": "t1", "reused": True,
                         "probes": {"probe_status": "ok", "probe_pass_rate": 0.80}},
                        {"episode": "ep:3", "role": "incumbent", "harness": "d_seed", "task": "t2", "reused": True,
                         "probes": {"probe_status": "ok", "probe_pass_rate": 0.70}},
                    ],
                },
                {
                    "generation": 2,
                    "finished": True,
                    "incumbent": "d_seed",
                    # Fresh refresh ep added to t2 (t1=(0.8+0.9)/2=0.85, t2=(0.7+0.9+0.8)/3=0.80 -> 0.825)
                    "episodes": [
                        {"episode": "ep:5", "role": "incumbent", "harness": "d_seed", "task": "t2",
                         "probes": {"probe_status": "ok", "probe_pass_rate": 0.80}},
                    ],
                },
            ]
        }
        pooled = _observed_incumbent_episode_probe_rate(view, "d_seed")
        self.assertIsNotNone(pooled)
        self.assertAlmostEqual(pooled or 0.0, 0.825, places=4)


# ---------------------------------------------------------------------------
# 2. [P0] Mode B Contract, Physical Validity, control_blind, Schema, Telemetry
# ---------------------------------------------------------------------------


class TestV21ModeBContractPhysicalValidityAndTelemetry(unittest.TestCase):
    def test_tabular_v2_per_column_env_slots_constant_zero_bounds_and_direct_predict_contract(self) -> None:
        bench = _make_multi_env_action_bench(
            task_id="v21.tab@1", n_env_cols=4, targets=("y_main",), lo=0.0, hi=20.0, seed_val=41
        )
        prefix = [calibration_fit_prefix_data(bench)]
        spec = predictor_spec(bench)

        _payload, ci, schema = EvolverTools._prepare_standalone_train_data(
            prefix, is_sequence=False, feature_schema={"control_blind": False}
        )
        self.assertTrue(ci)
        self.assertEqual(schema.get("tabular_feature_version"), 2)
        self.assertGreaterEqual(int((schema.get("role_future_slots") or {}).get("environment", 0)), 4)

        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = Path(tmp) / "tpl_v2"
            EvolverTools._render_artifact_probe_template(
                tpl_dir,
                "a" * 64,
                "tabular_regressor",
                "art_v2",
                is_sequence=False,
                channel_independent=True,
                feature_schema=schema,
            )
            src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")

            # 1) Direct V2 predict_artifact(digest, history, future=..., spec=...) path works & applies bounds+zero mask
            direct_calls: list[dict] = []

            def fake_direct(dig, hist_in, *, future=None, spec=None):
                direct_calls.append({"dig": dig, "has_fut": future is not None, "has_spec": spec is not None})
                return {"y_main": [-5.0, 99.0]}  # out of [0.0, 20.0] bounds

            ns_d: dict = {}
            with patch.dict(sys.modules, {"ecogym_models": SimpleNamespace(predict_artifact=fake_direct)}):
                exec(compile(src, "predictor.py", "exec"), ns_d)
            pred_d = ns_d["Predictor"](spec)
            hist_active = _MiniFrame({
                "y_main": [10.0, 10.5, 11.0, 10.8, 11.2, 11.0, 10.9, 11.1],
                "act_u": [0.0] * 8,
                "env_cov_0": [0.1] * 8,
                "env_cov_1": [0.2] * 8,
                "env_cov_2": [0.3] * 8,
                "env_cov_3": [0.4] * 8,
            })
            fut_base = _MiniFrame({
                "act_u": [0.0, 0.0, 0.0],
                "env_cov_0": [0.1, 0.1, 0.1],
                "env_cov_1": [0.2, 0.2, 0.2],
                "env_cov_2": [0.3, 0.3, 0.3],
                "env_cov_3": [0.4, 0.4, 0.4],
            })
            out_clipped = pred_d.forecast(hist_active, future=fut_base)
            self.assertEqual(len(direct_calls), 1)
            self.assertEqual(out_clipped["y_main"], [0.0, 20.0])

            # Constant-zero non-negative target segment preserves exact 0.0 even if model predicts nonzero!
            hist_zero = _MiniFrame({
                "y_main": [0.0] * 8,
                "act_u": [0.0] * 8,
                "env_cov_0": [0.1] * 8,
                "env_cov_1": [0.2] * 8,
                "env_cov_2": [0.3] * 8,
                "env_cov_3": [0.4] * 8,
            })
            out_zero = pred_d.forecast(hist_zero, future=fut_base)
            self.assertEqual(out_zero["y_main"], [0.0, 0.0])

            # 2) Legacy 2-arg X_test fallback preserves distinct per-env features (no opposite-sign cancellation!)
            seen_x: list[np.ndarray] = []

            def fake_x_only(_dig, req):
                x = np.asarray(req["X_test"], dtype=np.float64)
                seen_x.append(x.copy())
                return np.full(x.shape[0], 0.5, dtype=np.float64)

            ns_x: dict = {}
            with patch.dict(sys.modules, {"ecogym_models": SimpleNamespace(predict_artifact=fake_x_only)}):
                exec(compile(src, "predictor.py", "exec"), ns_x)
            pred_x = ns_x["Predictor"](spec)
            pred_x.fit(
                _MiniFrame({c: bench.frame.columns[c][:96] for c in bench.frame.columns}),
            )
            fut_opp = _MiniFrame({
                "act_u": [0.0, 0.0, 0.0],
                "env_cov_0": [5.1, 5.1, 5.1],   # +5
                "env_cov_1": [0.2, 0.2, 0.2],
                "env_cov_2": [0.3, 0.3, 0.3],
                "env_cov_3": [-4.6, -4.6, -4.6],  # -5 (would cancel if averaged into 1 scalar!)
            })
            pred_x.forecast(hist_active, future=fut_base)
            pred_x.forecast(hist_active, future=fut_opp)
            self.assertEqual(len(seen_x), 2)
            # Because each env col has its own slot, +5 on env_cov_0 and -5 on env_cov_3 MUST NOT cancel!
            self.assertGreater(float(np.max(np.abs(seen_x[1] - seen_x[0]))), 1.0)
            # And constant-zero segment on X_test fallback STILL outputs exact 0.0 (not 0 + 0.5 * s_floor!)
            out_zero_x = pred_x.forecast(hist_zero, future=fut_base)
            self.assertEqual(out_zero_x["y_main"], [0.0, 0.0])

        # 3) Lazy tabular_features module hook is invoked seamlessly when present
        fake_tf = types.ModuleType("ecogym.episodes.models.tabular_features")
        called_tf: list[bool] = []

        def fake_build(items, feature_schema=None, **_kw):
            called_tf.append(True)
            return (
                np.ones((12, 7), dtype=np.float64),
                np.zeros((12,), dtype=np.float64),
                {"tabular_feature_version": 2, "feature_dim": 7, "role_future_slots": {"action": 1, "environment": 4}},
            )

        fake_tf.build_tabular_train_dataset = fake_build  # type: ignore[attr-defined]
        with patch("ecogym.evolution.evolver._import_tabular_features_module", return_value=fake_tf):
            p_tf, ci_tf, s_tf = EvolverTools._prepare_standalone_train_data(
                prefix, is_sequence=False, feature_schema={}
            )
        self.assertTrue(called_tf)
        self.assertTrue(ci_tf)
        self.assertEqual(p_tf["X_train"].shape, (12, 7))
        self.assertEqual(s_tf["feature_dim"], 7)

    def test_builtin_tabular_control_blind_default_false_and_explicit_true_surfaces_na_and_blend_metrics(self) -> None:
        bench = _make_multi_env_action_bench(task_id="v21.cb@1", days=20, seed_val=42)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_store = ArtifactStore(root / "arts")
            seen: list[dict] = []

            class _FakeBroker:
                def train_standalone(self, **kwargs):
                    seen.append(dict(kwargs))
                    wp = root / f"w_{len(seen)}.npz"
                    np.savez(wp, w=np.zeros((1,), dtype=np.float32))
                    mf = art_store.save(
                        name=kwargs["name"],
                        kind=kwargs["kind"],
                        trainer=kwargs["trainer"],
                        weights=wp,
                        weights_filename="weights.npz",
                        config=kwargs["config"],
                        train_tasks=kwargs["train_tasks"],
                        max_stage=kwargs["max_stage"],
                        feature_schema=kwargs["feature_schema"],
                        metrics={"device_used": "cuda"},
                    )
                    return {"artifact_digest": mf["digest"], "manifest": mf, "device_used": "cuda"}

            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    enabled_models=("lightgbm", "realmlp", "tabm", "patchtst_revin"),
                    model_max_trains_per_gen=8,
                ),
                run_id="evo:v21_cb",
                generation=1,
                artifacts=art_store,
                broker=_FakeBroker(),
            )
            tools = _make_tools(root / "w", benches=[bench], model_context=ctx)
            mock_eval = {
                "status": "ok",
                "mean": 0.16,
                "blend_w": 0.35,
                "blend_uq_gain": 0.0281,
                "blend_uq_score": 0.2700,
                "blend_probe_pass_rate": 0.929,
                "blend_diagnostic_violation_rate": 0.642,
                "masked_blend_diagnostic_violation_rate": 0.0,
            }
            with patch.object(tools, "_evaluate_probe_template", return_value=dict(mock_eval)):
                r_lgb = tools.train_standalone_model("lgb_open", "tabular_regressor", "lightgbm")
                r_rmlp = tools.train_standalone_model("realmlp_open", "tabular_regressor", "realmlp")
                r_pt = tools.train_standalone_model("pt_ci", "sequence_forecaster", "patchtst_revin")
                r_cb = tools.train_standalone_model("tabm_blind", "tabular_regressor", "tabm", control_blind=True)

            # Built-in tabular trainers default to control_blind=False when action columns exist!
            self.assertFalse(r_lgb["control_blind"])
            self.assertFalse(r_rmlp["control_blind"])
            # Channel-independent patchtst_revin keeps control_blind=True
            self.assertTrue(r_pt["control_blind"])
            # Explicit control_blind=True marks standalone probes N/A and highlights blend_uq_score & masked diagnostics
            self.assertTrue(r_cb["control_blind"])
            self.assertTrue(r_cb.get("standalone_action_probes_na"))
            self.assertAlmostEqual(r_cb.get("blend_uq_score") or 0.0, 0.27, places=4)
            self.assertAlmostEqual(r_cb.get("blend_probe_pass_rate") or 0.0, 0.929, places=4)
            self.assertAlmostEqual(r_cb.get("masked_blend_diagnostic_violation_rate"), 0.0, places=6)
            md_txt = (tools.work / "evidence" / "model_artifacts.md").read_text(encoding="utf-8")
            self.assertIn("standalone_action_probes=`N/A(control_blind)`", md_txt)
            self.assertIn("blend_uq_score=`+0.2700`", md_txt)
            self.assertIn("masked_blend_diagnostic_violation_rate=`0.000000`", md_txt)

            # Model telemetry rolled up device_used='cuda' and positive model_tool_seconds
            tel = tools.model_telemetry_summary()
            self.assertEqual(tel["device_used"], "cuda")
            self.assertIn("cuda", tel["devices_used"])
            self.assertGreaterEqual(tel["model_tool_seconds"], 0.0)

    def test_train_prefix_schema_key_alignment_and_evolver_finished_telemetry_rollup(self) -> None:
        b1 = _make_multi_env_action_bench(task_id="v21.sch@1", with_segments=True, seed_val=43)
        preview = _build_train_prefix_schema_preview([b1])
        row = preview["tasks"][0]
        # manifest_columns is list[str], columns & spec["columns"] are exact list[dict]
        self.assertIsInstance(row["manifest_columns"], list)
        self.assertTrue(all(isinstance(c, str) for c in row["manifest_columns"]))
        self.assertIsInstance(row["columns"], list)
        self.assertTrue(all(isinstance(c, dict) and "name" in c and "role" in c for c in row["columns"]))
        self.assertEqual(row["columns"], row["spec"]["columns"])
        self.assertEqual(row["columns"], row["spec_columns"])
        self.assertEqual([c["name"] for c in row["columns"]], row["manifest_columns"])

        # End-to-end run_evolver rolls up model_tool_seconds & device_used into outcome["session"]["activity"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            h_seed = resolve("seed")
            with Ledger(ledger_path) as db:
                db.append("evo:tel", "evolve_started", {
                    "suite": {"id": "demo", "train": [b1.task.id], "holdout_tasks": 0},
                    "config": {},
                    "seed": {"digest": h_seed.digest, "name": h_seed.name, "summary": h_seed.summary},
                })
                db.append("evo:tel", "round_started", {"generation": 1, "incumbent": h_seed.digest})
                view = fold(db.events("evo:tel"))
            suite = SuiteSpec(
                id="demo", title="demo", notes="demo",
                train=(b1.task.id,), holdout=(), gates=SuiteGates(),
            )
            fake_session = SimpleNamespace(
                activity={"tool_calls": {}},
                to_dict=lambda: {
                    "status": "finished",
                    "seconds": 12.0,
                    "activity": {"tool_calls": {}},
                    "final_text": "",
                },
            )

            def fake_run_agent(*, tools, **_kw):
                # Simulate Mode B CUDA call inside session
                for t in tools:
                    if t.name == "task_info":
                        t.handler.__self__._record_model_telemetry(seconds=42.5, device="cuda")
                        break
                return fake_session

            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(model_tools_enabled=True, model_pretrained_enabled=False, model_training_enabled=True),
                run_id="evo:tel",
                generation=1,
                artifacts=ArtifactStore(root / "arts"),
                broker=SimpleNamespace(register_http_session=None),
            )
            fake_gw = SimpleNamespace(
                has_free_search=False,
                has_search=False,
                has_deepseek=False,
                search_enabled=False,
                deadline=0.0,
                token_budget=100_000,
                usage=lambda: {},
                tool_call_timeout_ms=1000,
                stalled_seconds=0.0,
                close=lambda: None,
            )
            with (
                patch("ecogym.evolution.evolver.make_gateway", return_value=fake_gw),
                patch("ecogym.evolution.evolver.run_agent", side_effect=fake_run_agent),
                patch("ecogym.evolution.evolver._warm_incumbent_evals", return_value=({}, {}, False)),
                patch(
                    "ecogym.evolution.evolver.build_data_atlas",
                    return_value=SimpleNamespace(markdown="", discovery_bullets=()),
                ),
                patch("ecogym.evolution.evolver.version_diversity", return_value={"err_corr_vs_incumbent": {}}),
                patch("ecogym.evolution.evolver.write_evidence", return_value={}),
                patch("ecogym.evolution.evolver.ensemble_scores", return_value={}),
                patch.object(EvolverTools, "collect", return_value=[]),
            ):
                outcome = run_evolver(
                    run_id="evo:tel",
                    generation=1,
                    incumbent=h_seed,
                    suite=suite,
                    tasks=[b1.task],
                    benches={b1.task.id: b1},
                    view=view,
                    ledger_path=ledger_path,
                    settings=EvolverSettings(minutes=10.0, candidates=1),
                    repeats=1,
                    episode_minutes=10.0,
                    episode_tokens=100_000,
                    model=None,
                    limits=Limits(),
                    model_context=ctx,
                    allow_discovery=False,
                    method_research="internal",
                )
            self.assertAlmostEqual(outcome["model_tool_seconds"], 42.5, places=2)
            self.assertEqual(outcome["device_used"], "cuda")
            self.assertAlmostEqual(outcome["session"]["activity"]["model_tool_seconds"], 42.5, places=2)
            self.assertEqual(outcome["session"]["activity"]["device_used"], "cuda")


# ---------------------------------------------------------------------------
# 3. [P0/P1] Frontier, Relay Disqualification, Overlap, err_corr, Terms, Seeding, Black-Box Warnings
# ---------------------------------------------------------------------------


class TestV21FrontierOverlapErrCorrSeedingAndBlackBoxWarnings(unittest.TestCase):
    def test_bootstrap_frontier_specialists_persist_into_post_bootstrap_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_seed = resolve("seed")
            h_b3a = store(
                _make_custom_harness(root / "b3a", name="b3a", summary="ridge probe specialist", predictor_code="X=1\n")
            )
            h_b3b = store(
                _make_custom_harness(root / "b3b", name="b3b", summary="gbdt mc specialist", predictor_code="X=2\n")
            )
            view = {
                "run_id": "evo:r1_boot",
                "seed": {"digest": h_seed.digest, "name": "seed"},
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "incumbent": h_seed.digest,
                        "candidates": [
                            {
                                "name": "a",
                                "digest": h_b3b.digest,
                                "decision": {"adopted": False, "delta": -0.0003, "reason": "probe_gate_failed"},
                            }
                        ],
                    }
                ],
                "bootstrap_frontier": [
                    {
                        "label": "b3b",
                        "digest": h_b3b.digest,
                        "det_score": 0.2590,
                        "probe_pass_rate": 0.7170,
                        "probe_passed": True,
                        "diag_passed": True,
                        "hard_gates_passed": True,
                        "group_scores": {"g1": 0.1748, "g2": 0.3433},
                    },
                    {
                        "label": "b3a",
                        "digest": h_b3a.digest,
                        "det_score": 0.2215,
                        "probe_pass_rate": 0.8594,
                        "probe_passed": True,
                        "diag_passed": True,
                        "hard_gates_passed": True,
                        "group_scores": {"g1": 0.1929, "g2": 0.2500},
                    },
                ],
            }
            persisted = _select_persisted_bootstrap_frontier(view)
            self.assertIn(h_b3a.digest, [p["digest"] for p in persisted])
            self.assertIn(h_b3b.digest, [p["digest"] for p in persisted])

            archived = archive_versions(view, h_seed, ())
            self.assertIn("b3a", archived)
            self.assertEqual(archived["b3a"].digest, h_b3a.digest)

    def test_relay_stage_disqualification_and_distinct_family_frontier_drop_softening(self) -> None:
        # 1) Relay failure disqualification (Run #2 g2r1a)
        self.assertTrue(_is_disqualified_frontier_candidate({"name": "r1a", "mean_delta": -0.022}))
        self.assertTrue(_is_disqualified_frontier_candidate({"name": "r1a", "tail_loss_rejected": True}))
        self.assertTrue(_is_disqualified_frontier_candidate({"name": "r1a", "probe_passed": False}))
        view = {
            "rounds": [
                {
                    "generation": 2,
                    "candidates": [],
                    "relay_stages": [
                        {
                            "stage": 1,
                            "candidates": [{"name": "r1a", "digest": "d_g2r1a"}, {"name": "r1b", "digest": "d_g2r1b"}],
                            "rejected": [{"name": "r1c", "digest": "d_g2r1c"}],
                            "ranking": [
                                {"name": "r1a", "digest": "d_g2r1a", "mean_delta": -0.018},
                                {"name": "r1b", "digest": "d_g2r1b", "mean_delta": 0.025},
                            ],
                        }
                    ],
                }
            ]
        }
        disq = _collect_disqualified_frontier_digests(view)
        self.assertIn("d_g2r1a", disq)
        self.assertIn("d_g2r1c", disq)
        self.assertNotIn("d_g2r1b", disq)

        # 2) FRONTIER_DROP softened to warning when distinct model family has err_corr < 0.90
        bench = synthetic_bench(
            task=synthetic_task(id="v21.fd@1", dataset="g1"), frame=synthetic_frame(days=40, seed=5)
        )
        stg = bench.stage("calibration_uq")
        rng = np.random.default_rng(77)
        obs, base = stg.observed, stg.baseline
        pred_front = obs - 0.70 * (obs - base)
        # Distinct orthogonal error pattern (err_corr << 0.90) with local score 0.16 (0.10 drop below 0.266 frontier)
        pred_orth = obs + rng.normal(0.0, 1.0, size=obs.shape)
        ev_front = Evaluation(Genome("front"), stg, pred_front, np.zeros(len(stg.cells), dtype=int))
        ev_orth = Evaluation(Genome("orth"), stg, pred_orth, np.zeros(len(stg.cells), dtype=int))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_front = _make_custom_harness(
                root / "h_front",
                name="g2a",
                predictor_code=(
                    "from sklearn.linear_model import Ridge\n"
                    "class Predictor:\n"
                    "    def fit(self,h,f=None): Ridge()\n"
                ),
            )
            front_tdig = template_digest(h_front.root / "template")
            tools = _make_tools(
                root / "w",
                benches=[bench],
                archived={"g2a": h_front},
                frontier_local_scores={"g2a": 0.266},
            )
            cand_dir = tools.work / "candidates" / "a"
            (cand_dir / "harness.toml").write_text(
                (cand_dir / "harness.toml")
                .read_text(encoding="utf-8")
                .replace(f'summary = "{tools.incumbent.summary}"', 'summary = "distinct family mlp"'),
                encoding="utf-8",
            )
            (cand_dir / "template" / "predictor.py").write_text(
                "from sklearn.neural_network import MLPRegressor\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): self.m = MLPRegressor()\n"
                "    def forecast(self, history, future=None):\n"
                "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            cand_tdig = template_digest(cand_dir / "template")
            tools._local_evals[smoke_cache_key("calibration_uq", front_tdig, (bench.digest,), tools.limits)] = {
                bench.task.id: ev_front
            }
            tools._local_evals[smoke_cache_key("calibration_uq", cand_tdig, (bench.digest,), tools.limits)] = {
                bench.task.id: ev_orth
            }

            def _rep(sc: float, fd: str) -> dict:
                return {
                    "status": "ok", "score": sc, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.3,
                    "errors": [], "stderr": "", "cells": [{"cell": "y@1", "skill": sc}], "forecast_digest": fd,
                }

            with (
                patch.object(tools, "incumbent_smoke", return_value={bench.task.id: _rep(0.0, "fd_inc")}),
                patch.object(tools, "_judge_template", return_value={bench.task.id: _rep(0.16, "fd_orth")}),
            ):
                res = tools.check_candidate("a")
            self.assertTrue(res["ok"], res.get("problems"))
            self.assertTrue(any("前沿回退软提醒" in w for w in res["warnings"]), res["warnings"])

    def test_scaffold_aware_overlap_uses_shared_archived_base_and_net_ecotk_while_blocking_clones(self) -> None:
        bench = synthetic_bench(
            task=synthetic_task(id="v21.ov@1", dataset="g1"), frame=synthetic_frame(days=20, seed=9)
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared_panel = "\n".join(f"panel_line_{i} = {i}" for i in range(40)) + "\n"
            h_stone = _make_custom_harness(
                root / "stone",
                name="g1a",
                predictor_code="\n".join(f"stone_base_{i} = {i}" for i in range(30)) + "\nclass Predictor:\n    pass\n",
                ecotk_helpers={"panel.py": shared_panel},
            )
            tools = _make_tools(root / "w", benches=[bench], names=("a", "b"), archived={"g1a": h_stone})
            tools._incumbent_smoke = {bench.task.id: {"status": "ok", "score": 0.0, "coverage": 1.0}}

            # 1) Both candidates copied archived stepping stone g1a WITHOUT calling reset_candidate,
            #    then made completely distinct incremental edits -> overlap measured vs g1a (~0%), NOT vs seed!
            for nm, extra in (
                ("a", "alpha_only_1 = 1\nalpha_only_2 = 2\n"),
                ("b", "beta_only_1 = 9\nbeta_only_2 = 8\n"),
            ):
                cdir = tools.work / "candidates" / nm
                copy_tree(h_stone.root, cdir)
                p = cdir / "template" / "predictor.py"
                p.write_text(p.read_text(encoding="utf-8") + "\n" + extra, encoding="utf-8")
            edits_imp = {nm: tools._edit_sets(nm, tools.work / "candidates" / nm) for nm in ("a", "b")}
            share_imp, own_imp = tools._overlap_score("a", "b", edits_imp)
            self.assertIsNotNone(own_imp)
            self.assertLess(share_imp, HARD_OVERLAP_EDITS)

            # 2) Shared template/ecotk/ scaffold (40 lines) with completely distinct predictor.py (15 lines each)
            #    while incumbent is naive seed -> unblocked net of shared ecotk/!
            tools_no_arch = _make_tools(root / "w2", benches=[bench], names=("a", "b"))
            tools_no_arch._incumbent_smoke = {bench.task.id: {"status": "ok", "score": 0.0, "coverage": 1.0}}
            ecotk_lines = {f"template/ecotk/panel.py:panel_line_{i} = {i}" for i in range(40)}
            a_only = {f"template/predictor.py:ridge_line_{i} = {i}" for i in range(15)}
            b_only = {f"template/predictor.py:gbdt_line_{i} = {i}" for i in range(15)}
            edits_net = {
                "a": (ecotk_lines | a_only, ecotk_lines | a_only),
                "b": (ecotk_lines | b_only, ecotk_lines | b_only),
            }
            share_net, _ = tools_no_arch._overlap_score("a", "b", edits_net)
            self.assertLess(share_net, HARD_OVERLAP_EDITS)

            # 3) True twin clones (identical predictor.py + identical ecotk/) -> STILL >= 0.65 (blocked!)
            edits_clone = {
                "a": (ecotk_lines | a_only, ecotk_lines | a_only),
                "b": (ecotk_lines | a_only, ecotk_lines | a_only),
            }
            share_clone, _ = tools_no_arch._overlap_score("a", "b", edits_clone)
            self.assertGreaterEqual(share_clone, HARD_OVERLAP_EDITS)

    def test_err_corr_992_downgraded_on_new_family_or_100pct_task_wins_and_blocks_stagnant_tweak(self) -> None:
        b1 = synthetic_bench(task=synthetic_task(id="v21.ec1@1", dataset="g1"), frame=synthetic_frame(days=40, seed=1))
        b2 = synthetic_bench(task=synthetic_task(id="v21.ec2@1", dataset="g2"), frame=synthetic_frame(days=40, seed=2))
        s1, s2 = b1.stage("calibration_uq"), b2.stage("calibration_uq")
        inc_e1 = Evaluation(Genome("inc"), s1, s1.baseline.copy(), np.zeros(len(s1.cells), dtype=int))
        inc_e2 = Evaluation(Genome("inc"), s2, s2.baseline.copy(), np.zeros(len(s2.cells), dtype=int))
        # High error correlation in the V31 0.992..0.998 soft-warning band (distinct from V46 RC-9 0.999 near-clones)
        rng_v21 = np.random.default_rng(21)
        err1_inc = s1.observed - inc_e1.predicted
        err2_inc = s2.observed - inc_e2.predicted
        n1 = rng_v21.normal(0.0, float(np.nanstd(err1_inc)) * 0.09, size=s1.baseline.shape)
        n2 = rng_v21.normal(0.0, float(np.nanstd(err2_inc)) * 0.09, size=s2.baseline.shape)
        c_e1 = Evaluation(Genome("c"), s1, s1.baseline + n1, np.zeros(len(s1.cells), dtype=int))
        c_e2 = Evaluation(Genome("c"), s2, s2.baseline + n2, np.zeros(len(s2.cells), dtype=int))

        def _reps(s1_v: float, s2_v: float, fd: str) -> dict:
            return {
                b1.task.id: {
                    "status": "ok", "score": s1_v, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                    "errors": [], "stderr": "", "cells": [{"cell": "y@1", "skill": s1_v}], "forecast_digest": f"{fd}1",
                },
                b2.task.id: {
                    "status": "ok", "score": s2_v, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                    "errors": [], "stderr": "", "cells": [{"cell": "y@1", "skill": s2_v}], "forecast_digest": f"{fd}2",
                },
            }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_custom_harness(
                root / "inc",
                name="g2a",
                predictor_code=(
                    "from sklearn.linear_model import Ridge\n"
                    "class Predictor:\n"
                    "    def fit(self,h,f=None): Ridge()\n"
                ),
            )
            tools = _make_tools(
                root / "w",
                benches=[b1, b2],
                incumbent=inc,
                names=("a", "b"),
                stagnant_rounds=2,
                paradigm_switch_slots={"b"},
            )
            inc_tdig = template_digest(inc.root / "template")
            tools._local_evals[smoke_cache_key("calibration_uq", inc_tdig, (b1.digest, b2.digest), tools.limits)] = {
                b1.task.id: inc_e1, b2.task.id: inc_e2,
            }

            # Case 1: New model family (ExtraTreesRegressor) + err_corr >= 0.992 -> SOFT WARNING (PASSES!)
            cand_b = tools.work / "candidates" / "b"
            (cand_b / "harness.toml").write_text(
                (cand_b / "harness.toml")
                .read_text(encoding="utf-8")
                .replace('summary = "custom harness"', 'summary = "add extra trees"'),
                encoding="utf-8",
            )
            (cand_b / "template" / "predictor.py").write_text(
                "from sklearn.linear_model import Ridge\n"
                "from sklearn.ensemble import ExtraTreesRegressor\n"
                "class Predictor:\n"
                "    def fit(self,h,f=None): Ridge(); ExtraTreesRegressor()\n",
                encoding="utf-8",
            )
            c_tdig1 = template_digest(cand_b / "template")
            tools._local_evals[smoke_cache_key("calibration_uq", c_tdig1, (b1.digest, b2.digest), tools.limits)] = {
                b1.task.id: c_e1, b2.task.id: c_e2,
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=_reps(0.20, 0.20, "inc")),
                patch.object(tools, "_judge_template", return_value=_reps(0.208, 0.206, "et")),
            ):
                r_fam = tools.check_candidate("b")
            self.assertTrue(r_fam["ok"], r_fam.get("problems"))
            self.assertGreaterEqual(r_fam["smoke"]["err_corr"], PARADIGM_SWITCH_MAX_ERR_CORR)
            self.assertTrue(any("停滞期高相关软提醒" in w for w in r_fam["warnings"]), r_fam["warnings"])

            # Case 2: Same family, 100% of tasks improved (+0.005 each) -> SOFT WARNING (PASSES!)
            (cand_b / "template" / "predictor.py").write_text(
                "from sklearn.linear_model import Ridge\n"
                "class Predictor:\n"
                "    def fit(self,h,f=None): Ridge(alpha=2.0)\n",
                encoding="utf-8",
            )
            c_tdig2 = template_digest(cand_b / "template")
            tools._local_evals[smoke_cache_key("calibration_uq", c_tdig2, (b1.digest, b2.digest), tools.limits)] = {
                b1.task.id: c_e1, b2.task.id: c_e2,
            }
            with (
                patch.object(tools, "incumbent_smoke", return_value=_reps(0.20, 0.20, "inc")),
                patch.object(tools, "_judge_template", return_value=_reps(0.205, 0.206, "allpos")),
            ):
                r_all = tools.check_candidate("b")
            self.assertTrue(r_all["ok"], r_all.get("problems"))
            self.assertTrue(any("停滞期高相关软提醒" in w for w in r_all["warnings"]), r_all["warnings"])

            # Case 3: V31 Pillar 2 demoted PARADIGM_SWITCH_MAX_ERR_CORR (0.992) from hard blocker to soft warning
            with (
                patch.object(tools, "incumbent_smoke", return_value=_reps(0.20, 0.20, "inc")),
                patch.object(tools, "_judge_template", return_value=_reps(0.202, 0.199, "stuck")),
            ):
                r_warn = tools.check_candidate("b")
            self.assertTrue(r_warn["ok"], r_warn.get("problems"))
            self.assertTrue(any("停滞期高相关提醒" in w for w in r_warn["warnings"]), r_warn["warnings"])

    def test_forbidden_terms_excludes_generic_version_tokens_and_anti_crash_auto_seeding(self) -> None:
        t_v2 = synthetic_task(id="synth.panel_b1_2026_v2_disjoint@2", dataset="synth_panel_b1_2026_v2_disjoint")
        forb = forbidden_terms([t_v2])
        forb_low = {x.lower() for x in forb}
        self.assertNotIn("v2", forb_low)
        self.assertIn("b1", forb_low)  # real identifier token remains forbidden

        # Anti-crash auto-seeding (Run #3 g4b: b1 TPL +0.0502 vs g2a +0.124 -> delta -0.0738 < -0.03)
        view = {
            "seed": {"digest": "d_seed"},
            "rounds": [
                {
                    "generation": 4,
                    "incumbent": "d_g2a",
                    "candidates": [{"name": "b", "digest": "d_g4b"}, {"name": "a", "digest": "d_g4a"}],
                    "template_attribution": {
                        "arms": {
                            "incumbent": {
                                "harness": "d_g2a",
                                "tasks": {
                                    "t_b1": {"template": {"status": "ok", "score": 0.124}},
                                    "t_b2": {"template": {"status": "ok", "score": 0.255}},
                                },
                            },
                            "b": {
                                "harness": "d_g4b",
                                "tasks": {
                                    "t_b1": {"template": {"status": "ok", "score": 0.050}},  # -0.074 crash!
                                    "t_b2": {"template": {"status": "ok", "score": 0.285}},
                                },
                            },
                            "a": {
                                "harness": "d_g4a",
                                "tasks": {
                                    "t_b1": {"template": {"status": "ok", "score": 0.134}},
                                    "t_b2": {"template": {"status": "ok", "score": 0.270}},
                                },
                            },
                        }
                    },
                }
            ],
        }
        crashed = _template_crash_digests(view, "d_g2a")
        self.assertIn("d_g4b", crashed)
        self.assertNotIn("d_g4a", crashed)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_g4b = _make_custom_harness(root / "g4b", name="g4b", predictor_code="X=41\n")
            h_g4a = _make_custom_harness(root / "g4a", name="g4a", predictor_code="X=42\n")
            islands = {
                "island_1": {
                    "leader": {"label": "g4b", "digest": h_g4b.digest, "delta": 0.010, "children": 0},
                    "members": [{"label": "g4a", "digest": h_g4a.digest, "delta": 0.005, "children": 0}],
                }
            }
            pick = _select_eligible_island_member(
                islands,
                "island_1",
                archived={"g4b": h_g4b, "g4a": h_g4a},
                incumbent_digest="d_g2a",
                clade_stats={},
                excluded_digests={h_g4b.digest},
            )
            self.assertIsNotNone(pick)
            self.assertEqual((pick or {}).get("label"), "g4a")

    def test_blackbox_future_known_only_drop_and_origin_mutation_warnings(self) -> None:
        rt = discover_runtime()
        bench = _make_multi_env_action_bench(
            task_id="v21.bb@1",
            days=40,
            seed_val=51,
            n_env_cols=2,
            with_probes=False,
            with_future_only_col=True,
            lo=0.0,
            hi=30.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Template that uses act_u (in history) but DROPS fut_only_forecast (only in future) -> WARNS!
            drop_dir = root / "tpl_drop"
            drop_dir.mkdir()
            (drop_dir / "predictor.py").write_text(
                "import numpy as np\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None):\n"
                "        kfc = self.spec.get('known_future_columns') or []\n"
                "        self.cols = [c for c in kfc if c in history.columns]\n"
                "    def forecast(self, history, future=None):\n"
                "        y0 = float(history['y_main'].iloc[-1])\n"
                "        adj = 0.0\n"
                "        if future is not None and 'act_u' in self.cols and 'act_u' in future.columns:\n"
                "            adj = -0.5 * float(future['act_u'].iloc[0])\n"
                "        return {'y_main': [y0 + adj for _ in self.spec['horizons']]}\n",
                encoding="utf-8",
            )
            fk_warns = probe_future_known_only_drop_warnings([bench], drop_dir, "calibration_uq", rt, max_origins=2)
            self.assertTrue(fk_warns, "Expected future_known-only drop warning for template ignoring future-only col")
            self.assertIn("仅未来可见协变量被忽略告警", fk_warns[0])

            # 2) Clean template reading fut_only_forecast directly from future -> ZERO warning!
            clean_dir = root / "tpl_clean"
            clean_dir.mkdir()
            (clean_dir / "predictor.py").write_text(
                "import numpy as np\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): return None\n"
                "    def forecast(self, history, future=None):\n"
                "        y0 = float(history['y_main'].iloc[-1])\n"
                "        adj = 0.0\n"
                "        if future is not None and 'fut_only_forecast' in future.columns:\n"
                "            v = float(future['fut_only_forecast'].iloc[0])\n"
                "            if np.isfinite(v): adj = 0.4 * v\n"
                "        return {'y_main': [y0 + adj for _ in self.spec['horizons']]}\n",
                encoding="utf-8",
            )
            self.assertEqual(
                probe_future_known_only_drop_warnings([bench], clean_dir, "calibration_uq", rt, max_origins=2),
                [],
            )
            self.assertEqual(
                probe_origin_mutation_warnings([bench], clean_dir, "calibration_uq", rt, max_origins=2),
                [],
            )

            # 3) Run #3 clean_series bug: overwrites sharp downward drop at forecast origin y0 with y[-1] -> WARNS!
            mut_dir = root / "tpl_mut"
            mut_dir.mkdir()
            (mut_dir / "predictor.py").write_text(
                "import numpy as np\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): return None\n"
                "    def forecast(self, history, future=None):\n"
                "        arr = history['y_main'].to_numpy(dtype=float).copy()\n"
                "        # Broken clean_series boundary mutation: replaces sharp drop at pos=n-1 with prev_v\n"
                "        if arr.size >= 2 and np.isfinite(arr[-1]) and np.isfinite(arr[-2]):\n"
                "            if (arr[-2] - arr[-1]) > 1.5:\n"
                "                arr[-1] = arr[-2]\n"
                "        y0 = float(arr[-1])\n"
                "        return {'y_main': [y0 for _ in self.spec['horizons']]}\n",
                encoding="utf-8",
            )
            om_warns = probe_origin_mutation_warnings([bench], mut_dir, "calibration_uq", rt, max_origins=2)
            self.assertTrue(om_warns, "Expected origin-mutation warning for clean_series boundary overwrite bug")
            self.assertIn("预测起点非对称篡改告警", om_warns[0])

            # 4) Verify screen_templates + check_candidate surface origin_mutation_warning cleanly
            tools = _make_tools(root / "w_bb", benches=[bench])
            v_mut = tools.work / "variants" / "v_mut"
            copy_tree(mut_dir, v_mut)
            scr = tools.screen_templates(["v_mut"], scope="full")
            self.assertEqual(scr["variants"][0]["status"], "ok")
            self.assertIn("origin_mutation_warning", scr["variants"][0])
            self.assertIn("预测起点篡改预警", scr["note"])


# ---------------------------------------------------------------------------
# 4. [P1] First-Principles evolver.md Upgrade
# ---------------------------------------------------------------------------


class TestV21EvolverMdFirstPrinciples(unittest.TestCase):
    def test_evolver_md_teaches_four_domain_general_paradigms(self) -> None:
        # V31 Pillar 4: evolver.md deleted the 4 rigid V21 modeling recipes in favor of concise
        # scientific principles, anti-hardcoding/probe fidelity, co-evolution, and brand-neutral Mode B pointers.
        md = Path("src/ecogym/evolution/evolver.md").read_text(encoding="utf-8")
        self.assertLessEqual(len(md), 4200)
        self.assertIn("screen_templates", md)
        self.assertIn("EVOLVE.md", md)
        self.assertIn("ecotk.models", md)
        self.assertIn("check_candidate", md)
        # Brand neutrality check (no hardcoded third-party foundation model brand names)
        self.assertNotIn("chronos", md.lower())


if __name__ == "__main__":
    unittest.main()
