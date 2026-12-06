"""Verification tests for evaluation accuracy, beam frontier climbing, early-prune isolation,
evidence_refs grounding, multi-branch inspection, and cross-domain/microcosm diagnostics."""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from dataclasses import asdict
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.domains import load_domains
from ecogym.episodes.agent import AgentSpec
from ecogym.episodes.judge import Limits, judge_program
from ecogym.episodes.sandbox import SandboxUnavailable, discover_runtime
from ecogym.episodes.workspace import export_visible
from ecogym.evaluation.harness import Bench, Evaluation
from ecogym.evaluation.suite import SuiteDecision, TaskPair, compare_suite
from ecogym.evolution.atlas import build_data_atlas
from ecogym.evolution.beam import ELITE_LAG_TOLERANCE, extract_frontier, render_beam_brief, select_top_k_frontier
from ecogym.evolution.evidence import archive, overview, render_local_residual_profile
from ecogym.evolution.evolver import PROPOSAL_MIN, _proposal_body_text, brief, dead_ends
from ecogym.evolution.experience import (
    PROPOSAL_FRONTMATTER_TEMPLATE,
    VERDICT_INCONCLUSIVE_NOISE,
    build_attribution_records,
    build_experience_playbook,
    build_lineage_chain,
    hypothesis_warnings,
    parse_hypothesis,
    render_attribution_ledger,
)
from ecogym.evolution.fold import evolver_sessions, fold, summary
from ecogym.evolution.lifecycle import result_of
from ecogym.evolution.loop import Evolution, EvolveConfig
from ecogym.evolution.playbook import curate_round_deltas, verify_playbook_delta
from ecogym.evolution.process import evolver_session
from ecogym.kernel.ledger import Ledger
from ecogym.service import ApiError, Service, make_server
from ecogym.solvers.base import Genome
from ecogym.task.suite import suite_spec

from .helpers import dataset_available

load_domains()

REPO_ROOT = Path(__file__).resolve().parents[2]
SEED_TEMPLATE = REPO_ROOT / "src" / "ecogym" / "harness" / "seed" / "template"
CLIENT_JS = REPO_ROOT / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"


class BacktestParityAndDailyWindowsTests(unittest.TestCase):
    def test_workspace_exports_history_scope_and_backtest_matches_judge_on_microcosm_and_sparse_frames(self) -> None:
        bench = Bench.open("microcosm.b2.community@1")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            info = export_visible(bench, tmp_p / "data")
            spec = json.loads((tmp_p / "data" / "spec.json").read_text(encoding="utf-8"))
            self.assertEqual(spec.get("history_scope"), "partition")
            self.assertEqual(spec.get("step"), "1d")

            try:
                runtime = discover_runtime()
            except (SandboxUnavailable, PermissionError):
                self.skipTest("agent runtime not available")

            prog = tmp_p / "prog"
            prog.mkdir()
            prog_src = (
                "import numpy as np\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.targets = spec['targets']\n"
                "        self.horizons = spec['horizons']\n"
                "        self.means = {}\n"
                "    def fit(self, history):\n"
                "        for t in self.targets:\n"
                "            vals = history[t].dropna().to_numpy(dtype=float)\n"
                "            self.means[t] = float(np.mean(vals)) if vals.size else 0.0\n"
                "    def forecast(self, history):\n"
                "        out = {}\n"
                "        for t in self.targets:\n"
                "            y = float(history[t].iloc[-1])\n"
                "            mu = self.means[t]\n"
                "            out[t] = [\n"
                "                mu if not np.isfinite(y) else y + 0.25 * (mu - y) * min(1.0, h / 3.0)\n"
                "                for h in self.horizons\n"
                "            ]\n"
                "        return out\n"
            )
            (prog / "predictor.py").write_text(prog_src, encoding="utf-8")
            rep, _ = judge_program(bench, prog, "calibration_uq", runtime, limits=Limits(30, 10, 60))
            self.assertEqual(rep["status"], "ok")

            bnds = info["boundaries"]
            script = f"""
import gzip
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, {str(SEED_TEMPLATE)!r})
sys.path.insert(0, {str(prog)!r})
from ecotk import backtest
from predictor import Predictor

spec = json.loads(open({str(tmp_p / 'data' / 'spec.json')!r}, encoding='utf-8').read())
hist = pd.read_csv({str(tmp_p / 'data' / 'history.csv')!r}, index_col='time', parse_dates=True)
uq_dense = backtest.run(Predictor, spec, hist, {bnds['local_check'][0]!r}, {bnds['local_check'][1]!r})
hist_sp = hist.dropna(how='all')
uq_sparse = backtest.run(Predictor, spec, hist_sp, {bnds['local_check'][0]!r}, {bnds['local_check'][1]!r})
roll_daily = backtest.rolling(Predictor, spec, hist, count=3)

# Hourly seasonal partition vs causal check + empty DataFrame edge case
idx_h = pd.date_range('2025-01-01', periods=24 * 20, freq='1h')
vals_h = np.sin(np.arange(len(idx_h)) * 2 * np.pi / 24.0)
df_h = pd.DataFrame({{'y': vals_h}}, index=idx_h)
spec_h_part = {{'targets': ['y'], 'horizons': [1], 'step': '1h', 'season_steps': 24,
                'history_steps': 4, 'history_scope': 'partition', 'baselines': {{'y@1': 'seasonal'}}}}
spec_h_caus = {{**spec_h_part, 'history_scope': 'causal'}}
class ZeroShift:
    def __init__(self, s): pass
    def fit(self, h): pass
    def forecast(self, h): return {{'y': [float(h['y'].iloc[-1])]}}
res_part = backtest.run(ZeroShift, spec_h_part, df_h, idx_h[24 * 10], idx_h[24 * 12])
res_caus = backtest.run(ZeroShift, spec_h_caus, df_h, idx_h[24 * 10], idx_h[24 * 12])
win_h = backtest.windows(df_h, count=3, step='1h', fit_only=False)
win_empty = backtest.windows(df_h.iloc[:0], count=3, step='1h')

print(json.dumps({{
    'dense_score': uq_dense['score'],
    'dense_n': next(v['n'] for v in uq_dense['cells'].values() if v),
    'sparse_score': uq_sparse['score'],
    'sparse_n': next(v['n'] for v in uq_sparse['cells'].values() if v),
    'roll_mean': roll_daily['mean'],
    'roll_counts': [next((c['n'] for c in w['cells'].values() if c), 0) for w in roll_daily['windows']],
    'part_n': res_part['cells']['y@1']['n'],
    'caus_n': res_caus['cells']['y@1']['n'],
    'hourly_span_days': (win_h[-1][1] - win_h[-1][0]).total_seconds() / 86400.0,
    'empty_windows': len(win_empty),
}}))
"""
            done = subprocess.run([str(runtime.python), "-c", script], capture_output=True, text=True, check=True)
            out = json.loads(done.stdout.strip())
            # Exact origin count and numerical parity with judge_program on calibration_uq
            self.assertEqual(out["dense_n"], rep["origins"])
            self.assertAlmostEqual(out["dense_score"], rep["score"], places=5)
            # Dropping NaN barrier rows gives identical origins and score (no cross-well leakage!)
            self.assertEqual(out["sparse_n"], out["dense_n"])
            self.assertAlmostEqual(out["sparse_score"], out["dense_score"], places=9)
            # Auto daily rolling windows yield 3 non-empty windows with >= 8 origins each
            self.assertIsNotNone(out["roll_mean"])
            self.assertEqual(len(out["roll_counts"]), 3)
            self.assertTrue(all(n >= 8 for n in out["roll_counts"]), out["roll_counts"])
            # Partition scope skips first (history_steps - 1) = 3 origins vs causal scope
            self.assertEqual(out["caus_n"] - out["part_n"], 3)
            # Hourly default window remains 5.0 days and empty history returns []
            self.assertAlmostEqual(out["hourly_span_days"], 5.0, places=5)
            self.assertEqual(out["empty_windows"], 0)

    def test_backtest_embargo_zero_leakage_unsorted_bool_inf_and_window_edge_cases(self) -> None:
        try:
            runtime = discover_runtime()
        except (SandboxUnavailable, PermissionError):
            self.skipTest("agent runtime not available")

        script = f"""
import gzip
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, {str(SEED_TEMPLATE)!r})
from ecotk import backtest
from predictor import Predictor as SeedPredictor

idx = pd.date_range("2025-01-01", periods=30, freq="1D")
df = pd.DataFrame({{"y": np.arange(30, dtype=float), "k": np.arange(30, dtype=int)}}, index=idx)
spec = {{"targets": ["y"], "horizons": [1], "history_steps": 2, "season_steps": 1,
        "step": "1d", "embargo": 5, "history_scope": "partition"}}  # baselines intentionally omitted

leaked_non_null = []
embargo_row_counts = []
class SpyPred:
    def __init__(self, s): self.fit_max = None
    def fit(self, h):
        assert h.index.is_monotonic_increasing
        self.fit_max = h.index.max()
        assert self.fit_max < pd.Timestamp("2025-01-15")
    def forecast(self, h):
        assert h.index.is_monotonic_increasing
        emb = h[(h.index > self.fit_max) & (h.index < pd.Timestamp("2025-01-20"))]
        embargo_row_counts.append(len(emb))
        if emb.notna().any().any():
            leaked_non_null.append(int(emb.notna().sum().sum()))
        return {{"y": [float(h["y"].iloc[-1])]}}

class CausalCheckPred:
    def __init__(self, s): pass
    def fit(self, h): assert h.index.is_monotonic_increasing
    def forecast(self, h):
        assert h.index.is_monotonic_increasing
        return {{"y": [float(h["y"].iloc[-1])]}}

r_emb = backtest.run(SpyPred, spec, df, pd.Timestamp("2025-01-20"), pd.Timestamp("2025-01-28"))
assert df.loc[pd.Timestamp("2025-01-15"):pd.Timestamp("2025-01-19")].notna().all().all(), "caller df mutated"

# Positional seasonal lag alignment across a 5-hour embargo gap using seed/template/predictor.py
idx_h = pd.date_range("2025-01-01", periods=120, freq="1h")
vals_h = np.sin(np.arange(len(idx_h)) * 2.0 * np.pi / 24.0) + 0.05 * np.arange(len(idx_h))
df_h = pd.DataFrame({{"y": vals_h}}, index=idx_h)
spec_h = {{
    "targets": ["y"], "horizons": [1, 20], "history_steps": 1, "season_steps": 24,
    "step": "1h", "embargo": 5, "history_scope": "causal",
    "baselines": {{"y@1": "seasonal", "y@20": "seasonal"}},
}}
lag_checks = []
class LagSpySeed(SeedPredictor):
    def forecast(self, h):
        out = super().forecast(h)
        cur_ts = h.index[-1]
        if cur_ts == idx_h[60]:
            # At start=idx_h[60], fit_cutoff=idx_h[55], embargo=[55..59]:
            # h=1 -> back=23 -> idx_h[37] (unmasked fit row, MUST align with exact timestamp!)
            # h=20 -> back=4 -> idx_h[56] (masked embargo row -> NaN -> fallback to now=idx_h[60], zero leakage!)
            lag_checks.append({{
                "pred_h1": out["y"][0],
                "true_lag23": float(vals_h[37]),
                "shifted_wrong_lag": float(vals_h[32]),
                "pred_h20": out["y"][1],
                "now_val": float(vals_h[60]),
                "embargo_val": float(vals_h[56]),
            }})
        return out
r_lag = backtest.run(LagSpySeed, spec_h, df_h, idx_h[60], idx_h[100])

# Duplicate and NaT timestamps must raise ValueError cleanly in run(), windows(), and rolling()
df_dup = pd.concat([df.iloc[:10], df.iloc[[9]], df.iloc[10:]])
dup_errors = {{}}
for key, fn in (
    ("run", lambda: backtest.run(CausalCheckPred, {{**spec, "embargo": 0}}, df_dup, idx[15], idx[25])),
    ("windows", lambda: backtest.windows(df_dup, count=2, step="1d", fit_only=False)),
    ("rolling", lambda: backtest.rolling(CausalCheckPred, {{**spec, "embargo": 0}}, df_dup, count=2, fit_only=False)),
):
    try:
        fn()
        dup_errors[key] = None
    except ValueError as exc:
        dup_errors[key] = str(exc)

idx_nat = pd.DatetimeIndex(list(idx[:10]) + [pd.NaT] + list(idx[10:]))
df_nat = pd.DataFrame({{"y": np.arange(len(idx_nat), dtype=float)}}, index=idx_nat)
nat_errors = {{}}
for key, fn in (
    ("run", lambda: backtest.run(CausalCheckPred, {{**spec, "embargo": 0}}, df_nat, idx[15], idx[25])),
    ("windows", lambda: backtest.windows(df_nat, count=2, step="1d", fit_only=False)),
    ("rolling", lambda: backtest.rolling(CausalCheckPred, {{**spec, "embargo": 0}}, df_nat, count=2, fit_only=False)),
    ("nat_bound", lambda: backtest.run(CausalCheckPred, {{**spec, "embargo": 0}}, df, pd.NaT, idx[25])),
):
    try:
        fn()
        nat_errors[key] = None
    except ValueError as exc:
        nat_errors[key] = str(exc)

# Timezone-aware DatetimeIndex + forecast_step + sparse embargo gap + caller mutation isolation
idx_tz = pd.date_range("2025-01-01", periods=30, freq="1D", tz="UTC")
df_tz = pd.DataFrame({{"y": np.arange(30, dtype=float)}}, index=idx_tz).drop(index=[idx_tz[16], idx_tz[18]])
step_seen = []
class StepEmbPred:
    def __init__(self, s): self.fit_max = None
    def fit(self, h):
        self.fit_max = h.index.max()
        h.iloc[0, 0] = -9999.0  # attempt to mutate fit frame
    def forecast_step(self, ts, row):
        step_seen.append(str(ts))
        return {{"y": [float(row["y"])]}}
r_tz_step = backtest.run(StepEmbPred, spec, df_tz, "2025-01-20", "2025-01-28")
assert float(df_tz.iloc[0, 0]) == 0.0, "fit() mutated caller df_tz"

class MutatingPred:
    def __init__(self, s): pass
    def fit(self, h): h.iloc[0, 0] = -777.0
    def forecast(self, h):
        val = float(h["y"].iloc[-1])
        h.iloc[-1, 0] = -888.0
        return {{"y": [val]}}
r_mut = backtest.run(MutatingPred, {{**spec, "embargo": 0}}, df, pd.Timestamp("2025-01-15"), pd.Timestamp("2025-01-25"))
assert float(df["y"].iloc[0]) == 0.0 and float(df["y"].iloc[20]) == 20.0, "forecast() mutated caller df"

r_unsorted = backtest.run(
    CausalCheckPred, {{**spec, "embargo": 0}}, df.iloc[::-1],
    pd.Timestamp("2025-01-15"), pd.Timestamp("2025-01-25"),
)

class BoolPred:
    def __init__(self, s): pass
    def fit(self, h): pass
    def forecast(self, h): return {{"y": [True]}}

class StrPred:
    def __init__(self, s): pass
    def fit(self, h): pass
    def forecast(self, h): return {{"y": ["not_a_number"]}}

class RawStrPred:
    def __init__(self, s): pass
    def fit(self, h): pass
    def forecast(self, h): return {{"y": "123"}}

class DictValPred:
    def __init__(self, s): pass
    def fit(self, h): pass
    def forecast(self, h): return {{"y": {{1: 9.0}}}}

class ZeroDPred:
    def __init__(self, s): pass
    def fit(self, h): pass
    def forecast(self, h): return {{"y": np.array(1.5)}}

class InfPred:
    def __init__(self, s): pass
    def fit(self, h): pass
    def forecast(self, h): return {{"y": [1e200]}}

rb = backtest.run(BoolPred, {{**spec, "embargo": 0}}, df, pd.Timestamp("2025-01-15"), pd.Timestamp("2025-01-25"))
rs = backtest.run(StrPred, {{**spec, "embargo": 0}}, df, pd.Timestamp("2025-01-15"), pd.Timestamp("2025-01-25"))
rrs = backtest.run(RawStrPred, {{**spec, "embargo": 0}}, df, pd.Timestamp("2025-01-15"), pd.Timestamp("2025-01-25"))
rd = backtest.run(DictValPred, {{**spec, "embargo": 0}}, df, pd.Timestamp("2025-01-15"), pd.Timestamp("2025-01-25"))
rz = backtest.run(ZeroDPred, {{**spec, "embargo": 0}}, df, pd.Timestamp("2025-01-15"), pd.Timestamp("2025-01-25"))
ri = backtest.run(InfPred, {{**spec, "embargo": 0}}, df, pd.Timestamp("2025-01-15"), pd.Timestamp("2025-01-25"))

print(json.dumps({{
    "leaked_non_null": leaked_non_null,
    "embargo_row_counts": sorted(set(embargo_row_counts)),
    "emb_score": r_emb["score"],
    "emb_n": r_emb["cells"]["y@1"]["n"],
    "lag_checks": lag_checks,
    "lag_score": r_lag["score"],
    "lag_h1_skill": r_lag["cells"]["y@1"]["skill"],
    "lag_h20_skill": r_lag["cells"]["y@20"]["skill"],
    "dup_errors": dup_errors,
    "nat_errors": nat_errors,
    "tz_step_score": r_tz_step["score"],
    "tz_step_n": len(step_seen),
    "mut_score": r_mut["score"],
    "unsorted_score": r_unsorted["score"],
    "unsorted_n": r_unsorted["cells"]["y@1"]["n"],
    "bool_score": rb["score"],
    "bool_cov": rb["cells"]["y@1"]["coverage"],
    "str_score": rs["score"],
    "str_cov": rs["cells"]["y@1"]["coverage"],
    "raw_str_cov": rrs["cells"]["y@1"]["coverage"],
    "dict_val_cov": rd["cells"]["y@1"]["coverage"],
    "zero_d_cov": rz["cells"]["y@1"]["coverage"],
    "inf_score": ri["score"],
    "inf_skill": ri["cells"]["y@1"]["skill"],
    "w_one_row": len(backtest.windows(df.iloc[:1])),
    "w_days_zero": len(backtest.windows(df, days=0)),
    "w_days_neg": len(backtest.windows(df, days=-3)),
    "w_count_zero": len(backtest.windows(df, count=0)),
}}))
"""
        done = subprocess.run([str(runtime.python), "-c", script], capture_output=True, text=True, check=True)
        out = json.loads(done.stdout.strip())
        self.assertEqual(out["leaked_non_null"], [])
        self.assertEqual(out["embargo_row_counts"], [5])
        self.assertEqual(out["emb_score"], 0.0)
        self.assertEqual(out["emb_n"], 6)
        self.assertEqual(len(out["lag_checks"]), 1)
        lc = out["lag_checks"][0]
        self.assertAlmostEqual(lc["pred_h1"], lc["true_lag23"], places=9)
        self.assertNotAlmostEqual(lc["pred_h1"], lc["shifted_wrong_lag"], places=3)
        self.assertAlmostEqual(lc["pred_h20"], lc["now_val"], places=9)
        self.assertNotAlmostEqual(lc["pred_h20"], lc["embargo_val"], places=3)
        self.assertEqual(out["lag_score"], 0.0)
        self.assertEqual(out["lag_h1_skill"], 0.0)
        self.assertEqual(out["lag_h20_skill"], 0.0)
        for key in ("run", "windows", "rolling"):
            self.assertIsNotNone(out["dup_errors"][key], key)
            self.assertIn("duplicate", out["dup_errors"][key].lower())
        for key in ("run", "windows", "rolling", "nat_bound"):
            self.assertIsNotNone(out["nat_errors"][key], key)
        self.assertEqual(out["tz_step_score"], 0.0)
        self.assertEqual(out["tz_step_n"], 8)
        self.assertEqual(out["mut_score"], 0.0)
        self.assertEqual(out["unsorted_score"], 0.0)
        self.assertEqual(out["unsorted_n"], 8)
        self.assertEqual(out["bool_score"], -1.0)
        self.assertEqual(out["bool_cov"], 0.0)
        self.assertEqual(out["str_score"], -1.0)
        self.assertEqual(out["str_cov"], 0.0)
        self.assertEqual(out["raw_str_cov"], 0.0)
        self.assertEqual(out["dict_val_cov"], 0.0)
        self.assertEqual(out["zero_d_cov"], 0.0)
        self.assertEqual(out["inf_score"], -1.0)
        self.assertEqual(out["inf_skill"], -1.0)
        self.assertEqual((out["w_one_row"], out["w_days_zero"], out["w_days_neg"], out["w_count_zero"]), (0, 0, 0, 0))

        # Official judge_program via predictor_runner rejects bool, dict, string, and 0-d ndarray forecasts
        # cleanly (coverage=0.0, score=-1.0), and preserves valid sibling targets when one target is None.
        bench = Bench.open("microcosm.b2.community@1")
        with tempfile.TemporaryDirectory() as tmp:
            for name, body in (
                ("bool_prog", "return {t: [True for _ in self.spec['horizons']] for t in self.spec['targets']}"),
                ("dict_prog", "return {t: {h: 9.0 for h in self.spec['horizons']} for t in self.spec['targets']}"),
                ("str_prog", "return {t: '123' for t in self.spec['targets']}"),
                ("zero_d_prog", "return {t: np.array(1.5) for t in self.spec['targets']}"),
            ):
                prog = Path(tmp) / name
                prog.mkdir()
                (prog / "predictor.py").write_text(
                    "import numpy as np\n"
                    "class Predictor:\n"
                    "    def __init__(self, spec): self.spec = spec\n"
                    "    def fit(self, history): pass\n"
                    f"    def forecast(self, history): {body}\n",
                    encoding="utf-8",
                )
                rep, _ = judge_program(bench, prog, "calibration_uq", runtime, limits=Limits(30, 10, 60))
                self.assertEqual(rep["status"], "ok", name)
                self.assertEqual(rep["errors"], [], name)
                self.assertEqual(rep["coverage"], 0.0, name)
                self.assertEqual(rep["score"], -1.0, name)

            partial_prog = Path(tmp) / "partial_none_prog"
            partial_prog.mkdir()
            (partial_prog / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history): pass\n"
                "    def forecast(self, history):\n"
                "        ts = self.spec['targets']\n"
                "        n_h = len(self.spec['horizons'])\n"
                "        return {ts[0]: None, **{t: [float(history[t].iloc[-1])] * n_h for t in ts[1:]}}\n",
                encoding="utf-8",
            )
            rep_part, _ = judge_program(bench, partial_prog, "calibration_uq", runtime, limits=Limits(30, 10, 60))
            self.assertEqual(rep_part["status"], "ok")
            self.assertEqual(rep_part["errors"], [])
            expected_cov = (len(bench.task.target_names) - 1) / len(bench.task.target_names)
            self.assertAlmostEqual(rep_part["coverage"], expected_cov, places=6)


class BeamFrontierAndPruneIsolationTests(unittest.TestCase):
    def test_beam_frontier_admits_improved_non_incumbent_child_and_rejects_regressions(self) -> None:
        prev = [
            {"digest": "d_g1a", "behavior": "b_g1a", "label": "g1a", "score": 0.200, "delta": 0.0,
             "generation": 1, "role": "incumbent", "passed": True},
            {"digest": "d_g1b", "behavior": "b_g1b", "label": "g1b", "score": 0.190, "delta": -0.010,
             "generation": 1, "role": "elite", "passed": False},
        ]
        # 1) Child of non-incumbent g1b improves from 0.190 -> 0.198 (-0.002 vs incumbent g1a):
        #    MUST replace strictly inferior parent g1b in slot #2!
        after = select_top_k_frontier(
            prev,
            incumbent_digest="d_g1a", incumbent_behavior="b_g1a", incumbent_label="g1a", incumbent_score=0.200,
            generation=2,
            round_candidates=[
                {
                    "name": "a", "digest": "d_g2a_reg", "behavior": "b_g2a_reg", "beam_parent": "d_g1a",
                    "status": "not_adopted",
                    "decision": {"adopted": False, "delta": -0.005, "reason": "below_practical_delta",
                                 "tasks": [{"task": "t0", "delta": -0.005, "candidate": 0.195}]},
                },
                {
                    "name": "b", "digest": "d_g2b_up", "behavior": "b_g2b_up", "beam_parent": "d_g1b",
                    "status": "not_adopted",
                    "decision": {"adopted": False, "delta": -0.002, "reason": "below_practical_delta",
                                 "tasks": [{"task": "t0", "delta": -0.002, "candidate": 0.198}]},
                },
            ],
            beam_width=2,
        )
        self.assertEqual([item["digest"] for item in after], ["d_g1a", "d_g2b_up"])
        self.assertEqual(after[1]["beam_parent"], "d_g1b")
        self.assertAlmostEqual(after[1]["parent_gain"], 0.008, places=6)
        brief = render_beam_brief(
            generation=3, branch_index=1, total_branches=2,
            parent=after[1], frontier=after, branch_quota=1, beam_width=2,
        )
        self.assertIn("较分支父代 +0.0080", brief)

        # 2) Child of non-incumbent g1b that regressed vs its OWN parent (0.185 < 0.190) is rejected; g1b stays!
        regressed = select_top_k_frontier(
            prev,
            incumbent_digest="d_g1a", incumbent_behavior="b_g1a", incumbent_label="g1a", incumbent_score=0.200,
            generation=2,
            round_candidates=[
                {
                    "name": "b", "digest": "d_g2b_down", "behavior": "b_g2b_down", "beam_parent": "d_g1b",
                    "status": "not_adopted",
                    "decision": {"adopted": False, "delta": -0.015, "reason": "below_practical_delta",
                                 "tasks": [{"task": "t0", "delta": -0.015, "candidate": 0.185}]},
                },
            ],
            beam_width=2,
        )
        self.assertEqual([item["digest"] for item in regressed], ["d_g1a", "d_g1b"])

        # 3) Child improved over non-incumbent parent (0.175 > 0.170) but still > ELITE_LAG_TOLERANCE behind
        #    new incumbent (0.200, rel_delta = -0.025 < -0.02) is STILL evicted (while d_g1a at -0.020 stays)!
        prev_far = [
            {"digest": "d_g1a", "behavior": "b_g1a", "label": "g1a", "score": 0.180, "delta": 0.0, "generation": 1,
             "role": "incumbent"},
            {"digest": "d_g1b", "behavior": "b_g1b", "label": "g1b", "score": 0.170, "delta": -0.010, "generation": 1,
             "role": "elite"},
        ]
        evicted = select_top_k_frontier(
            prev_far,
            incumbent_digest="d_g2_jump", incumbent_behavior="b_jump", incumbent_label="g2a", incumbent_score=0.200,
            generation=2,
            round_candidates=[
                {
                    "name": "a", "digest": "d_g2_jump", "behavior": "b_jump", "beam_parent": "d_g1a",
                    "status": "adopted",
                    "decision": {"adopted": True, "delta": 0.020, "reason": "improved",
                                 "tasks": [{"task": "t0", "delta": 0.020, "candidate": 0.200}]},
                },
                {
                    "name": "b", "digest": "d_g2b_far", "behavior": "b_far", "beam_parent": "d_g1b",
                    "status": "not_adopted",
                    "decision": {"adopted": False, "delta": -0.005, "reason": "below_practical_delta",
                                 "tasks": [{"task": "t0", "delta": -0.005, "candidate": 0.175}]},
                },
            ],
            beam_width=2,
        )
        self.assertEqual([item["digest"] for item in evicted], ["d_g2_jump", "d_g1a"])
        self.assertNotIn("d_g2b_far", [item["digest"] for item in evicted])
        self.assertLess(0.175 - 0.200, -ELITE_LAG_TOLERANCE)

    def test_early_prune_isolated_from_playbook_dead_ends_and_lifecycle_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            run_id = "evo:pruneiso"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": EvolveConfig(suite="demo", candidates=2, repeats=2, early_prune=True,
                                           reuse_incumbent=True).to_dict(),
                    "suite": {"id": "demo", "train": ["t0", "t1", "t2"], "digest": "s"},
                    "seed": {"digest": "seed", "behavior": "b:seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed"})
                ledger.append(run_id, "episodes_finished", {
                    "generation": 0,
                    "episodes": [
                        {"episode": "ep:g0-t0", "task": "t0", "harness": "seed", "role": "incumbent",
                         "candidate": None, "replicate": 0, "status": "finished", "score": 0.20,
                         "tokens": 1000, "metered_tokens": 500},
                    ],
                })
                ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})
                ledger.append(run_id, "round_started", {"generation": 1, "incumbent": "seed"})
                ledger.append(run_id, "evolver_finished", {
                    "generation": 1, "status": "finished", "tokens": 300, "metered_tokens": 150,
                    "candidates": [{"name": "b", "status": "proposed"}], "final_text": "ok",
                })
                ledger.append(run_id, "candidate_proposed", {
                    "generation": 1, "name": "b", "digest": "d_pruned", "behavior": "b:pruned",
                    "parent": "seed", "summary": "HistGBDT 非线性残差",
                    "proposal": (
                        "---\nbase: incumbent\nevidence_refs: [triage.md:h=24]\n"
                        "mechanism_tags: [nonlinear_model_family]\nedit_scope: [template_model]\n"
                        "expected_direction: {overall: '+'}\nfalsification: '若隐藏期为负则推翻'\n---\n正文\n"
                    ),
                    "changes": [{
                        "path": "template/predictor.py", "status": "modified", "added": 5, "removed": 0,
                        "patch": "@@ -1 +1 @@\n+from sklearn.ensemble import HistGradientBoostingRegressor\n",
                    }],
                    "smoke": {"tasks": {"t0": {"status": "ok", "score": 0.24, "incumbent_score": 0.20}}},
                })
                ledger.append(run_id, "episodes_finished", {
                    "generation": 1, "incumbent_reused": True,
                    "episodes": [
                        {"episode": "ep:g0-t0", "task": "t0", "harness": "seed", "role": "incumbent",
                         "candidate": None, "replicate": 0, "status": "finished", "score": 0.20,
                         "tokens": 1000, "metered_tokens": 500, "reused": True, "reused_from_generation": 0},
                        {"episode": "ep:g1-b-0", "task": "t0", "harness": "d_pruned", "role": "candidate",
                         "candidate": "b", "replicate": 0, "status": "finished", "score": 0.16,
                         "tokens": 800, "metered_tokens": 400},
                        {"episode": None, "task": "t0", "harness": "d_pruned", "role": "candidate",
                         "candidate": "b", "replicate": 1, "status": "pruned"},
                    ],
                })
                ledger.append(run_id, "candidate_compared", {
                    "generation": 1, "name": "b", "digest": "d_pruned",
                    "decision": {
                        "adopted": False, "delta": -0.04, "interval": [-0.05, -0.03],
                        "reason": "pruned_after_replicate_0",
                        "tasks": [{"task": "t0", "delta": -0.04, "candidate": 0.16, "incumbent": 0.20}],
                        "horizons": {"1": -0.04},
                    },
                })
                ledger.append(run_id, "round_finished", {"generation": 1, "incumbent": "seed", "outcome": "kept"})
                view = fold(ledger.events(run_id))

            # 1) lifecycle.result_of matches fold.summary (excludes reused & pruned episodes and duplicate tokens!)
            res = result_of(view)
            summ = summary(view)
            self.assertEqual(res["episodes"], 2)
            self.assertEqual(res["episodes"], summ["episodes"])
            self.assertEqual(res["tokens"], 2100)  # 1000 + 800 + 300 (NOT 3100)
            self.assertEqual(res["tokens"], summ["tokens"])
            self.assertEqual(res["metered_tokens"], 1050)

            # 2) Attribution marks early_pruned=True and INCONCLUSIVE_NOISE (NOT overfit illusion!)
            recs = build_attribution_records(view)
            self.assertEqual(len(recs), 1)
            self.assertTrue(recs[0]["early_pruned"])
            self.assertEqual(recs[0]["verdict"], VERDICT_INCONCLUSIVE_NOISE)
            self.assertEqual(recs[0]["evidence_refs"], ["triage.md:h=24"])
            ledger_md = render_attribution_ledger(recs)
            self.assertIn("仅跑第 0 重复即早剪枝", ledger_md)
            self.assertIn("依据:triage.md:h=24", ledger_md)

            # 3) Playbook & round delta do NOT refute nonlinear_model_family from a 1-replicate pruned candidate!
            pb = build_experience_playbook(view, attribution_records=recs)
            self.assertEqual(pb["entries"], [])
            delta_ev = curate_round_deltas(view, generation=1)
            self.assertIsNone(delta_ev)

            # 4) dead_ends excludes pruned_after_replicate_0 so it never triggers hard blocks!
            self.assertEqual(dead_ends([view], min_delta=0.005, current=run_id), [])

    def test_evolution_round_preserves_beam_parent_for_non_incumbent_climbing_resume_and_relay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            tasks = [SimpleNamespace(id=f"t{i}", dataset="dsA", title=f"t{i}", target_names=("y",)) for i in range(4)]
            suite = SimpleNamespace(
                id="syn.beam", title="Syn", train=[t.id for t in tasks], holdout=[], digest="s1",
                gates=SimpleNamespace(test="t", confidence=0.95, min_delta=0.005, task_cap=0.03, max_horizon_loss=()),
                tasks=lambda _: list(tasks),
            )
            cfg = EvolveConfig(suite="syn.beam", generations=3, candidates=2, repeats=1,
                               concurrency=1, beam_width=2, reuse_incumbent=True)
            run_id = "evo:beamclimb"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                    "seed": {"digest": "seed", "behavior": "beh:seed", "name": "seed"},
                })
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            harnesses: dict[str, SimpleNamespace] = {}
            scores: dict[str, float] = {}
            agent = AgentSpec(model="m", reasoning_effort="low")
            for dig, sc in (
                ("seed", 0.100),
                ("g1_inc", 0.250),
                ("g1_el", 0.240),
                ("g2_b1_reg", 0.245),
                ("g2_b2_climb", 0.247),  # +0.007 over parent g1_el (0.240), -0.003 behind g1_inc (0.250)
                ("g3_b1_reg", 0.244),
                ("g3_b2_climb", 0.249),  # +0.002 over parent g2_b2_climb (0.247), -0.001 behind g1_inc (0.250)
            ):
                harnesses[dig] = SimpleNamespace(name=dig, digest=dig, summary=dig,
                                                 root=Path("/nonexistent"), agent=agent)
                scores[dig] = sc

            def fake_run_evolver(**kw):
                gen, tag = kw["generation"], kw.get("stage_tag") or ""
                if gen == 1:
                    picks = ["g1_inc", "g1_el"]
                elif gen == 2:
                    picks = ["g2_b1_reg"] if tag == "-b1" else ["g2_b2_climb"]
                else:
                    picks = ["g3_b1_reg"] if tag == "-b1" else ["g3_b2_climb"]
                return {
                    "session": {"status": "finished", "seconds": 1.0, "tokens": 100, "metered_tokens": 50,
                                "llm_calls": 1, "answered_calls": 1, "failed_calls": 0, "final_text": "ok"},
                    "candidates": [
                        {"name": "ab"[i], "status": "proposed", "ok": True, "digest": d, "harness": harnesses[d],
                         "summary": d, "proposal": f"# 候选 {'ab'[i]}\n" + "x" * 80,
                         "agent": asdict(agent), "changes": [], "problems": [], "warnings": []}
                        for i, d in enumerate(picks)
                    ],
                }

            ep_n = {"n": 0}
            def fake_ep(rid, gen, h, role, name, task, rep, snap, plan_id, first, *, relay_stage=None):
                ep_n["n"] += 1
                return {
                    "episode": f"ep:{ep_n['n']}", "task": task.id, "harness": h.digest, "role": role,
                    "candidate": name, "replicate": rep, "guidance": snap.guidance[task.id],
                    "status": "finished", "score": scores[h.digest], "predictions": "p.npz", "predictions_digest": "s",
                }

            def fake_cmp(pairs, gates, meta, confidence=0.95, **kw):
                cs, ins = float(pairs[0].candidate[0]), float(pairs[0].incumbent[0])
                d = round(cs - ins, 6)
                adopted = (d >= 0.005 and meta["candidate"] == "a") if meta["generation"] == 1 else (d >= 0.005)
                return SuiteDecision(
                    adopted=adopted, reason="improved" if adopted else "below_practical_delta", delta=d,
                    interval=(d - 0.002, d + 0.002), confidence=confidence, task_confidence=0.95, basis="tasks_t",
                    tasks=tuple({"task": t.id, "delta": d, "candidate": cs, "incumbent": ins,
                                 "interval": [d - 0.002, d + 0.002], "replicates": [1, 1], "reason": "ok"}
                                for t in tasks),
                    cells={},
                )

            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"),
                patch("ecogym.evolution.loop.run_evolver", side_effect=fake_run_evolver),
                patch("ecogym.evolution.loop.compare_suite", side_effect=fake_cmp),
                patch("ecogym.evolution.loop.expert.guidance", return_value=[]),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_episode", side_effect=fake_ep),
                patch.object(evo, "_evaluation", side_effect=lambda e: e["score"]),
                patch.object(evo, "_record_template_attribution"),
                patch.object(evo, "_record_round_playbook"),
            ):
                for _ in range(3):  # G0, G1, G2 (fresh)
                    v = evo.view(run_id)
                    evo._round(run_id, v, evo.state(v))

                # Simulate an interrupted Gen 3 that wrote round_planned with beam_parent and then resumed!
                with Ledger(lp) as ledger:
                    ledger.append(run_id, "round_started", {
                        "generation": 3, "incumbent": "g1_inc", "expert_until": 0,
                        "guidance": {t.id: None for t in tasks},
                    })
                    ledger.append(run_id, "round_planned", {
                        "id": "plan-g3", "generation": 3, "incumbent": "g1_inc", "measurement": "m1",
                        "expert_until": 0, "guidance": {t.id: None for t in tasks}, "fast_track": False,
                        "candidates": [
                            {"name": "a", "digest": "g3_b1_reg", "beam_branch": 1,
                             "beam_parent": "g1_inc", "beam_parent_label": "g1a"},
                            {"name": "b", "digest": "g3_b2_climb", "beam_branch": 2,
                             "beam_parent": "g2_b2_climb", "beam_parent_label": "g2b"},
                        ],
                    })
                v3 = evo.view(run_id)
                evo._round(run_id, v3, evo.state(v3))

                # Also verify _promote_relay_finalists preserves beam metadata in returned dicts
                promoted = evo._promote_relay_finalists(run_id, 4, harnesses["g1_inc"], [{
                    "stage": 1,
                    "candidates": [{
                        "name": "r1a", "local_name": "a", "label": "g4r1a", "digest": "g2_b2_climb",
                        "behavior": "beh:g2_b2_climb", "summary": "climb", "proposal": "# 候选 a\n正文",
                        "beam_branch": 2, "beam_parent": "g1_el", "beam_parent_label": "g1b",
                        "base": {"label": "g1b", "digest": "g1_el"}, "template_only": True,
                    }],
                    "ranking": [{
                        "name": "r1a", "label": "g4r1a", "digest": "g2_b2_climb",
                        "beats_incumbent": True, "mean_delta": 0.01, "paired": 2, "better": 2,
                    }],
                }])
                self.assertEqual(len(promoted), 1)
                self.assertEqual(promoted[0]["beam_branch"], 2)
                self.assertEqual(promoted[0]["beam_parent"], "g1_el")
                self.assertEqual(promoted[0]["beam_parent_label"], "g1b")
                self.assertEqual(promoted[0]["base"], {"label": "g1b", "digest": "g1_el"})

            fv = evo.view(run_id)
            f2 = fv["rounds"][2]["frontier"]
            self.assertEqual([x["digest"] for x in f2], ["g1_inc", "g2_b2_climb"])
            self.assertEqual(f2[1]["beam_parent"], "g1_el")
            self.assertAlmostEqual(f2[1]["parent_gain"], 0.007, places=6)
            f3 = fv["rounds"][-1]["frontier"]
            self.assertEqual([x["digest"] for x in f3], ["g1_inc", "g3_b2_climb"])
            self.assertEqual(f3[1]["beam_parent"], "g2_b2_climb")
            self.assertAlmostEqual(f3[1]["parent_gain"], 0.002, places=6)
            self.assertEqual([x["digest"] for x in extract_frontier(fv, beam_width=2)], ["g1_inc", "g3_b2_climb"])

    def test_fold_evolver_sessions_no_double_count_on_branch_retry_and_playbook_rejects_early_pruned_refute(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            with Ledger(lp) as ledger:
                ledger.append("evo:retry", "evolve_started", {
                    "config": EvolveConfig(suite="s", generations=3).to_dict(),
                    "suite": {"id": "s", "train": []}, "seed": {"digest": "s0"},
                })
                ledger.append("evo:retry", "round_started", {"generation": 1, "incumbent": "s0"})
                ledger.append("evo:retry", "evolver_finished", {
                    "generation": 1, "beam_branch": 1, "beam_parent": "s0",
                    "status": "infra_failed", "tokens": 100, "metered_tokens": 50,
                })
                ledger.append("evo:retry", "evolver_finished", {
                    "generation": 1, "beam_branch": 2, "beam_parent": "e1",
                    "status": "finished", "tokens": 200, "metered_tokens": 100,
                })
                ledger.append("evo:retry", "evolver_finished", {
                    "generation": 1, "beam_branch": 1, "beam_parent": "s0",
                    "status": "finished", "tokens": 300, "metered_tokens": 150,
                })
                view = fold(list(ledger.events("evo:retry")))
        evs = evolver_sessions(view)
        self.assertEqual(len(evs), 3)
        self.assertEqual(sum(int(e.get("tokens") or 0) for e in evs), 600)
        self.assertEqual(summary(view)["tokens"], 600)
        self.assertEqual(result_of(view)["tokens"], 600)
        self.assertEqual(result_of(view)["metered_tokens"], 300)

        pruned_rec = {
            "generation": 2, "name": "b", "label": "g2b", "digest": "dg2b",
            "hidden_delta": -0.025, "local_uq_delta": 0.015,
            "verdict": VERDICT_INCONCLUSIVE_NOISE, "adopted": False,
            "early_pruned": True, "reason": "pruned_after_replicate_0",
            "mechanism_tags": ["linear_residual_model"],
        }
        for op_type in ("REFUTE", "DEPRECATE"):
            op = {
                "op": op_type, "id": "pb_001", "mechanism_id": "linear_residual_model",
                "evidence_refs": [{"gen": 2, "cand": "g2b", "delta": -0.025}],
            }
            accepted, rejected = verify_playbook_delta([op], [pruned_rec])
            self.assertEqual(accepted, [])
            self.assertEqual(len(rejected), 1)
            self.assertEqual(rejected[0]["reason"], "early_pruned_evidence:g2b")


class EvidenceGroundingBeamProvenanceAndDiagnosticsTests(unittest.TestCase):
    def test_evidence_refs_frontmatter_and_beam_proposal_rebinding(self) -> None:
        # Untouched template with evidence_refs still stays below PROPOSAL_MIN
        untouched = (
            PROPOSAL_FRONTMATTER_TEMPLATE.format(base="incumbent")
            + "\n# 候选 a\n\n## 起点\n\n## 改了什么\n\n## 依据\n\n## 预期\n\n## 风险\n"
        )
        self.assertIn("evidence_refs: []", untouched)
        self.assertLess(len(_proposal_body_text(untouched)), PROPOSAL_MIN)

        # Parses both inline list and block-list alias ("evidence:")
        spec_inline = parse_hypothesis(
            "---\nbase: g1b\nevidence_refs: [triage.md:h=24, data_atlas.md:dilution_next_1d]\n"
            "mechanism_tags: [linear_residual_model]\n---\nBody\n"
        )
        self.assertEqual(spec_inline.evidence_refs, ("triage.md:h=24", "data_atlas.md:dilution_next_1d"))
        self.assertEqual(spec_inline.to_dict()["evidence_refs"], ["triage.md:h=24", "data_atlas.md:dilution_next_1d"])

        spec_alias = parse_hypothesis(
            "---\nevidence:\n  - episodes/ep-1/summary.md\n  - trial_journal.md:v2\n---\nBody\n"
        )
        self.assertEqual(spec_alias.evidence_refs, ("episodes/ep-1/summary.md", "trial_journal.md:v2"))

        spec_fallback = parse_hypothesis(
            "---\nevidence_refs: []\nevidence: [triage.md:horizon_bottleneck]\n---\nBody\n"
        )
        self.assertEqual(spec_fallback.evidence_refs, ("triage.md:horizon_bottleneck",))

        # hypothesis_warnings() warns on missing frontmatter (mentioning evidence_refs), empty evidence_refs: [],
        # omitted evidence_refs, and blank items; stays silent when evidence_refs and required fields are populated.
        no_fm_warns = hypothesis_warnings("# 候选 a\n\n" + "正文说明" * 20)
        self.assertTrue(any("evidence_refs" in w for w in no_fm_warns), no_fm_warns)

        for empty_proposal in (
            (
                "---\nbase: incumbent\nevidence_refs: []\nmechanism_tags: [linear_residual_model]\n"
                "expected_direction: {overall: '+'}\nfalsification: '若隐藏期为负则推翻'\n---\n正文\n"
            ),
            (
                "---\nbase: incumbent\nmechanism_tags: [linear_residual_model]\n"
                "expected_direction: {overall: '+'}\nfalsification: '若隐藏期为负则推翻'\n---\n正文\n"
            ),
            (
                "---\nbase: incumbent\nevidence_refs: ['  ', '']\nmechanism_tags: [linear_residual_model]\n"
                "expected_direction: {overall: '+'}\nfalsification: '若隐藏期为负则推翻'\n---\n正文\n"
            ),
        ):
            empty_warns = hypothesis_warnings(empty_proposal, template_mechanisms=("linear_residual_model",))
            self.assertEqual(len(empty_warns), 1, empty_warns)
            self.assertIn("evidence_refs", empty_warns[0])

        populated_inline = (
            "---\nbase: incumbent\nevidence_refs: [triage.md:horizon_bottleneck, data_atlas.md:top_exog_signal]\n"
            "mechanism_tags: [linear_residual_model]\nexpected_direction: {overall: '+'}\n"
            "falsification: '若隐藏期为负则推翻'\n---\n正文\n"
        )
        self.assertEqual(hypothesis_warnings(populated_inline, template_mechanisms=("linear_residual_model",)), [])

        populated_alias = (
            "---\nbase: incumbent\nevidence:\n  - episodes/ep-1/summary.md\n"
            "mechanism_tags: [linear_residual_model]\nexpected_direction: {overall: '+'}\n"
            "falsification: '若隐藏期为负则推翻'\n---\n正文\n"
        )
        self.assertEqual(hypothesis_warnings(populated_alias, template_mechanisms=("linear_residual_model",)), [])

        # Framework prompts and modules must stay strictly domain-agnostic (no domain-specific column/horizon leaks)
        evolver_md = (REPO_ROOT / "src" / "ecogym" / "evolution" / "evolver.md").read_text(encoding="utf-8")
        evidence_py = (REPO_ROOT / "src" / "ecogym" / "evolution" / "evidence.py").read_text(encoding="utf-8")
        self.assertNotIn("dilution_next_1d", evolver_md)
        self.assertNotIn("triage.md:h=24", evolver_md)
        self.assertNotIn("dilution_next_1d", evidence_py)

        # Beam candidate collection rebinds "# 候选 a" and "候选 a" warnings when branch 2's "a" becomes round "b"
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            tasks = [SimpleNamespace(id="t0", dataset="dsA", title="t0", target_names=("y",))]
            suite = SimpleNamespace(
                id="demo", title="Demo", train=["t0"], holdout=[], digest="s",
                gates=SimpleNamespace(test="t", confidence=0.95, min_delta=0.005, task_cap=0.03, max_horizon_loss=()),
                tasks=lambda _: tasks,
            )
            cfg = EvolveConfig(suite="demo", candidates=2, beam_width=2)
            run_id = "evo:rebind"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(), "suite": {"id": "demo", "train": ["t0"], "digest": "s"},
                    "seed": {"digest": "seed", "behavior": "b:seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 2, "incumbent": "d_inc"})
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            agent = AgentSpec(model="deepseek-v4-flash", reasoning_effort="low")
            h_inc = SimpleNamespace(name="g1a", digest="d_inc", root=Path("/nonexistent"), agent=agent)
            h_el2 = SimpleNamespace(name="g1b", digest="d_el2", root=Path("/nonexistent"), agent=agent)
            h_c1 = SimpleNamespace(name="c1", digest="d_c1", root=Path("/nonexistent"), agent=agent)
            h_c2 = SimpleNamespace(name="c2", digest="d_c2", root=Path("/nonexistent"), agent=agent)
            out1 = {
                "session": {"status": "finished", "seconds": 2.0, "tokens": 100, "metered_tokens": 50,
                            "llm_calls": 1, "answered_calls": 1, "failed_calls": 0, "final_text": "b1"},
                "candidates": [{
                    "name": "a", "status": "proposed", "digest": "d_c1", "harness": h_c1, "summary": "c1",
                    "proposal": "# 候选 a\n\n分支1改进。", "changes": [], "problems": [], "warnings": [],
                }],
            }
            out2 = {
                "session": {"status": "finished", "seconds": 2.0, "tokens": 100, "metered_tokens": 50,
                            "llm_calls": 1, "answered_calls": 1, "failed_calls": 0, "final_text": "b2"},
                "candidates": [{
                    "name": "a", "status": "proposed", "digest": "d_c2", "harness": h_c2, "summary": "c2",
                    "proposal": "---\nbase: g1b\nevidence_refs: [triage.md]\n---\n# 候选 a\n\n分支2改进。",
                    "changes": [], "problems": [], "warnings": ["候选 a 与模板相近"],
                }],
            }
            with patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"):
                found, _ = evo._collect_beam_candidates(
                    run_id, 2, h_inc,
                    [(0, {"label": "g1a"}, h_inc, out1), (1, {"label": "g1b"}, h_el2, out2)],
                    {"beh:d_inc", "beh:d_el2"}, budget=2, chosen_model="m",
                )
            self.assertEqual([c["name"] for c in found], ["a", "b"])
            view = evo.view(run_id)
            cand_b = next(c for c in view["rounds"][-1]["candidates"] if c["name"] == "b")
            self.assertIn("# 候选 b（束分支 2，起点 g1b）", cand_b["proposal"])
            self.assertIn("候选 b（分支 2）", cand_b["warnings"][0])
            self.assertEqual(cand_b["beam_branch"], 2)
            self.assertEqual(cand_b["beam_parent"], "d_el2")
            self.assertEqual(cand_b["beam_parent_label"], "g1b")

    def test_multi_branch_evolver_session_api_and_client_js(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            run_id = "evo:branches"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": EvolveConfig(suite="demo", candidates=2, beam_width=2).to_dict(),
                    "suite": {"id": "demo", "train": ["t0"], "digest": "s"},
                    "seed": {"digest": "seed", "behavior": "b:seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 2, "incumbent": "d_inc"})
                ledger.append(run_id, "evolver_finished", {
                    "generation": 2, "beam_branch": 1, "beam_parent": "d_inc", "status": "finished",
                    "model": "m1", "seconds": 10.0, "tokens": 500, "metered_tokens": 250,
                    "candidates": [{"name": "a", "status": "proposed"}], "final_text": "branch-1-summary",
                })
                ledger.append(run_id, "evolver_finished", {
                    "generation": 2, "beam_branch": 2, "beam_parent": "d_el2", "status": "finished",
                    "model": "m2", "seconds": 12.0, "tokens": 600, "metered_tokens": 300,
                    "candidates": [{"name": "b", "status": "proposed"}], "final_text": "branch-2-summary",
                })
                ledger.append(run_id, "round_finished", {"generation": 2, "incumbent": "d_inc", "outcome": "kept"})
                view = fold(ledger.events(run_id))

            s_default = evolver_session(view, 2, steps=False)
            s_b1 = evolver_session(view, 2, steps=False, branch=1)
            s_b2 = evolver_session(view, 2, steps=False, branch=2)
            self.assertIsNotNone(s_default)
            self.assertIsNotNone(s_b1)
            self.assertIsNotNone(s_b2)
            assert s_b1 is not None and s_b2 is not None and s_default is not None
            self.assertEqual(s_default["beam_branch"], 2)
            self.assertEqual(len(s_default["beam_branches"]), 2)
            self.assertEqual(s_b1["final_text"], "branch-1-summary")
            self.assertEqual(s_b1["beam_parent"], "d_inc")
            self.assertEqual(s_b2["final_text"], "branch-2-summary")
            self.assertEqual(s_b2["beam_parent"], "d_el2")
            self.assertIsNone(evolver_session(view, 2, steps=False, branch=3))

            # When container.evolver lacks trajectory.dir but a beam_evolver has one, branch=None picks it
            traj_dir = Path(tmp) / "traj_b2"
            traj_dir.mkdir()
            with gzip.open(traj_dir / "llm_calls.jsonl.gz", "wt", encoding="utf-8") as gz:
                gz.write(json.dumps({
                    "seq": 1, "path": "/v1/chat/completions", "status": 200, "model": "m2",
                    "request": {"messages": [{"role": "user", "content": "review evidence"}]},
                    "reply": {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"},
                }) + "\n")
            lp_rec = Path(tmp) / "ledger_rec.sqlite3"
            with Ledger(lp_rec) as ledger:
                ledger.append("evo:rec", "evolve_started", {
                    "config": EvolveConfig(suite="demo", candidates=2, beam_width=2).to_dict(),
                    "suite": {"id": "demo", "train": ["t0"], "digest": "s"},
                    "seed": {"digest": "seed", "behavior": "b:seed", "name": "seed"},
                })
                ledger.append("evo:rec", "round_started", {"generation": 2, "incumbent": "d_inc"})
                ledger.append("evo:rec", "evolver_finished", {
                    "generation": 2, "relay_stage": 1, "beam_branch": 2, "beam_parent": "d_el2",
                    "status": "finished", "final_text": "B2_RECORDED", "trajectory": {"dir": str(traj_dir)},
                })
                ledger.append("evo:rec", "evolver_finished", {
                    "generation": 2, "relay_stage": 1, "beam_branch": 1, "beam_parent": "d_inc",
                    "status": "error", "final_text": "",
                })
                rec_view = fold(ledger.events("evo:rec"))
            rec_sess = evolver_session(rec_view, 2, stage=1, branch=None)
            self.assertIsNotNone(rec_sess)
            assert rec_sess is not None
            self.assertTrue(rec_sess["recorded"])
            self.assertEqual(rec_sess["beam_branch"], 2)
            self.assertEqual(rec_sess["final_text"], "B2_RECORDED")
            self.assertEqual(rec_sess["turns"], 1)

            svc = Service(lp)
            try:
                api_b1 = svc.evolver_session(run_id, "2", steps="0", branch="1")
                self.assertEqual(api_b1["final_text"], "branch-1-summary")
                self.assertEqual(len(api_b1["beam_branches"]), 2)
                with self.assertRaises(ApiError) as ctx:
                    svc.evolver_session(run_id, "2", steps="0", branch="0")
                self.assertEqual(ctx.exception.status, HTTPStatus.BAD_REQUEST)
            finally:
                svc.close()

        node = shutil.which("node")
        if node:
            script = r"""
const fs = require("fs"), vm = require("vm"), assert = require("assert");
const src = fs.readFileSync(process.argv[1], "utf8");
let stateIdx = 0, states = [];
const resetHooks = () => { stateIdx = 0; states = []; };
const rerender = () => { stateIdx = 0; };
const React = {
  Fragment: Symbol("F"), Component: class {},
  createElement: (type, props, ...children) => ({ type, props: props || {}, children: children.flat() }),
  useState: (init) => {
    const i = stateIdx++;
    if (!(i in states)) states[i] = typeof init === "function" ? init() : init;
    return [states[i], (v) => { states[i] = typeof v === "function" ? v(states[i]) : v; }];
  },
  useEffect: () => {}, useMemo: (fn) => fn(), useRef: (v) => ({ current: v }), useCallback: (fn) => fn,
};
let loadedDef = null;
const sandbox = {
  window: {
    __ModuleLoader__: { load: (d) => { loadedDef = d; } },
    location: { search: "", pathname: "/", origin: "http://127.0.0.1:8765" },
    history: { pushState: () => {}, replaceState: () => {} },
    addEventListener: () => {}, removeEventListener: () => {},
    localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  },
  document: {
    hidden: false,
    createElement: () => ({ style: {}, dataset: {}, setAttribute: () => {}, appendChild: () => {}, textContent: "" }),
    head: { appendChild: () => {}, append: () => {} },
    getElementById: () => null, querySelector: () => null,
    addEventListener: () => {}, removeEventListener: () => {},
  },
  localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  URLSearchParams,
  fetch: async () => ({ ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => ({}) }),
  console, setTimeout, clearTimeout, setInterval, clearInterval,
  Date, Math, Number, String, Boolean, Object, Array, Set, Map, JSON, RegExp, Promise, Error, Intl, Symbol,
};
sandbox.globalThis = sandbox; sandbox.self = sandbox.window;
const patched = src.replace(
  "return module.exports;",
  "exports.__test = { Api, EvolverStep, EVIDENCE_FILES }; return module.exports;",
);
vm.runInNewContext(patched, sandbox);
const exp = loadedDef.factory((id) => (id === "react" ? React : {})).__test;
const renderText = (n) => {
  if (n == null || typeof n === "boolean") return "";
  if (typeof n === "string" || typeof n === "number") return String(n);
  if (Array.isArray(n)) return n.map(renderText).join("");
  if (typeof n.type === "function") return renderText(n.type({ ...n.props, children: n.children }));
  return (n.children || []).map(renderText).join("");
};
const findAll = (n, pred, out = []) => {
  if (!n || typeof n !== "object") return out;
  if (Array.isArray(n)) { n.forEach((x) => findAll(x, pred, out)); return out; }
  if (pred(n)) out.push(n);
  if (typeof n.type === "function") return findAll(n.type({ ...n.props, children: n.children }), pred, out);
  (n.children || []).forEach((x) => findAll(x, pred, out));
  return out;
};

assert.strictEqual(exp.Api.evolverSession("evo:x", 2, true, null, 1), "evolutions/evo%3Ax/evolver/2?branch=1");
assert.strictEqual(
  exp.Api.evolverSession("evo:x", 2, false, 1, 2),
  "evolutions/evo%3Ax/evolver/2?steps=0&stage=1&branch=2",
);
assert.strictEqual(exp.EVIDENCE_FILES["data_atlas.md"], "全域数据图谱");
assert.strictEqual(exp.EVIDENCE_FILES["attribution_ledger.md"], "四维归因账本");

resetHooks();
const round = {
  generation: 2,
  finished: true,
  evolver: { beam_branch: 2, beam_parent: "bbb222333444", status: "finished", final_text: "SECOND_BRANCH_TEXT" },
  beam_evolvers: [
    { beam_branch: 1, beam_parent: "aaa111222333", status: "finished", final_text: "FIRST_BRANCH_TEXT" },
    { beam_branch: 2, beam_parent: "bbb222333444", status: "finished", final_text: "SECOND_BRANCH_TEXT" },
  ],
  notes: [],
};
let tree = exp.EvolverStep({ view: { run_id: "evo:x", active: false }, round, go: () => {}, back: null });
let txt = renderText(tree);
assert(txt.includes("束分支 1"), txt);
assert(txt.includes("束分支 2"), txt);
assert(txt.includes("SECOND_BRANCH_TEXT"), txt);
const b1Btn = findAll(tree, (n) => n.type === "button" && renderText(n).includes("束分支 1"))[0];
assert(b1Btn, "expected branch 1 button");
b1Btn.props.onClick();
rerender();
tree = exp.EvolverStep({ view: { run_id: "evo:x", active: false }, round, go: () => {}, back: null });
txt = renderText(tree);
assert(txt.includes("FIRST_BRANCH_TEXT"), txt);
process.exit(0);
"""
            done = subprocess.run([node, "-e", script, str(CLIENT_JS)], capture_output=True, text=True, timeout=30)
            self.assertEqual(done.returncode, 0, msg=f"stderr:\n{done.stderr}\nstdout:\n{done.stdout}")

    def test_overview_fast_track_cells_groups_frontier_archive_and_microcosm_event_profile(self) -> None:
        view = {
            "run_id": "evo:diag",
            "incumbent": "d_ft_inc",
            "seed": {"digest": "seed", "name": "seed"},
            "config": {"local_selection": "walk_forward/1"},
            "frontier": [
                {"digest": "d_ft_inc", "label": "g1a", "score": 0.25, "delta": 0.0},
                {"digest": "d_el2", "label": "g1b", "score": 0.242, "delta": -0.008},
            ],
            "rounds": [{
                "generation": 1,
                "finished": True,
                "incumbent": "seed",
                "incumbent_after": "d_ft_inc",
                "adopted": "a",
                "notes": [],
                "episodes": [
                    {
                        "episode": "fast:g1-a-t0", "task": "t0", "harness": "d_ft_inc", "role": "candidate",
                        "candidate": "a", "fast_track": True, "status": "finished", "score": 0.25,
                        "cells": [{"cell": "y@1", "skill": 0.28}, {"cell": "y@3", "skill": 0.22}],
                    },
                    {
                        "episode": "ep:g0-t0", "task": "t0", "harness": "seed", "role": "incumbent",
                        "candidate": None, "status": "finished", "score": 0.10,
                        "reused": True, "reused_from_generation": 0,
                    },
                ],
                "candidates": [{
                    "name": "a", "digest": "d_ft_inc", "status": "adopted",
                    "beam_branch": 2, "beam_parent": "d_el2", "beam_parent_label": "g0_el2",
                    "summary": "加入稀释事件特征",
                    "hypothesis": {"evidence_refs": ["data_atlas.md:dilution_next_1d", "triage.md:h=3"]},
                    "decision": {
                        "adopted": True, "delta": 0.15, "interval": [0.10, 0.20], "reason": "improved",
                        "tasks": [{"task": "t0", "delta": 0.14}, {"task": "t1", "delta": 0.16}],
                        "horizons": {"1": 0.12, "3": 0.18},
                        "groups": {
                            "agc_tomato_2019": {"tasks": 1, "delta": 0.14},
                            "microcosm_algae_b1_2026": {"tasks": 1, "delta": 0.16},
                        },
                    },
                }],
            }],
        }
        ov = overview(view, {}, ["t0", "t1"], {"d_ft_inc": "g1a", "seed": "seed"})
        self.assertIn("当前活跃 Top-2 精英束", ov)
        self.assertIn("## 在任版本的逐格技能（模板直评）", ov)
        self.assertIn("| y@1 | +0.280 |", ov)
        self.assertIn("在任对照复用自第 0 代", ov)
        self.assertIn("各数据组：`agc_tomato_2019` +0.140，`microcosm_algae_b1_2026` +0.160", ov)
        self.assertIn("[束分支 2←g0_el2]", ov)

        ar = archive(view)
        self.assertIn("束分支 2，起点 `g0_el2`", ar)
        self.assertIn("- 修改依据：`data_atlas.md:dilution_next_1d`、`triage.md:h=3`", ar)
        self.assertIn(
            "分数据组平均变化：`agc_tomato_2019` +0.140（1 任务），`microcosm_algae_b1_2026` +0.160（1 任务）",
            ar,
        )

        # Real microcosm causal scheduled-action/event residual profile & domain-neutral DataAtlas wording
        bench_b1 = Bench.open("microcosm.b1.community@1")
        uq_stage = bench_b1.stage("calibration_uq")
        # Construct deterministic non-trivial predictions (slightly damped towards target mean)
        pred = uq_stage.baseline.copy()
        for idx in range(pred.shape[0]):
            obs_row = uq_stage.observed[idx]
            mu = float(np.nanmean(obs_row))
            pred[idx] = np.where(np.isfinite(pred[idx]), pred[idx] + 0.25 * (mu - pred[idx]), mu)
        ev_uq = Evaluation(Genome("damped"), uq_stage, pred, np.zeros(len(uq_stage.cells), dtype=int))
        prof_md = "\n".join(render_local_residual_profile(
            {"microcosm.b1.community@1": ev_uq},
            {"microcosm.b1.community@1": bench_b1.task.season_steps},
        ))
        self.assertNotIn("日内相位", prof_md)
        self.assertIn("计划动作/事件触发段技能", prof_md)
        self.assertIn("`dilution_next_1d`", prof_md)
        self.assertIn("`dilution_within_2d`", prof_md)
        self.assertIn("`dilution_within_3d`", prof_md)

        bench_b2 = Bench.open("microcosm.b2.community@1")
        atlas = build_data_atlas(
            [bench_b1.task, bench_b2.task],
            {bench_b1.task.id: bench_b1, bench_b2.task.id: bench_b2},
            incumbent_template=SEED_TEMPLATE,
        )
        self.assertNotIn("独立天气/数据集组", atlas.markdown)
        self.assertIn("独立数据集组", atlas.markdown)

    def test_beam_parent_lineage_http_branch_route_and_ui_components(self) -> None:
        # 1) Attribution & lineage fall back to beam_parent / beam_parent_label when base is absent
        view_lin = {
            "run_id": "evo:lin", "incumbent": "d2b", "seed": {"digest": "s0", "name": "seed"},
            "rounds": [
                {
                    "generation": 1, "finished": True, "incumbent": "s0", "incumbent_after": "d1a",
                    "adopted": "a", "episodes": [],
                    "candidates": [
                        {"name": "a", "digest": "d1a", "parent": "s0", "status": "adopted",
                         "decision": {"adopted": True, "delta": 0.05, "reason": "improved",
                                      "tasks": [{"task": "t0", "delta": 0.05}]}},
                        {"name": "b", "digest": "d1b", "parent": "s0", "status": "not_adopted",
                         "decision": {"adopted": False, "delta": 0.04, "reason": "p_value",
                                      "tasks": [{"task": "t0", "delta": 0.04}]}},
                    ],
                },
                {
                    "generation": 2, "finished": True, "incumbent": "d1a", "incumbent_after": "d2b",
                    "adopted": "b", "episodes": [],
                    "candidates": [{
                        "name": "b", "digest": "d2b", "parent": "d1a", "status": "adopted",
                        "beam_branch": 2, "beam_parent": "d1b", "beam_parent_label": "g1b",
                        "decision": {"adopted": True, "delta": 0.02, "reason": "improved",
                                     "tasks": [{"task": "t0", "delta": 0.02}]},
                    }],
                },
            ],
        }
        recs = build_attribution_records(view_lin)
        rec_g2b = next(r for r in recs if r["label"] == "g2b")
        self.assertEqual(rec_g2b["base_label"], "g1b")
        self.assertEqual(rec_g2b["base_digest"], "d1b")
        chain = build_lineage_chain(view_lin, recs)
        self.assertEqual([h["digest"] for h in chain["hops"]], ["d1b", "d2b"])

        # Evolver brief uses beam-appropriate wording when relay_note describes Top-K beam mode
        bench_brief = Bench.open("microcosm.b2.community@1")
        fake_inc = SimpleNamespace(digest="aaa111222333", agent=AgentSpec(model="m", reasoning_effort="low"))
        fake_gates = SimpleNamespace(test="t", confidence=0.95, min_delta=0.005, task_cap=0.03, max_horizon_loss=())
        fake_suite = SimpleNamespace(id="demo", title="Demo", gates=fake_gates)
        beam_brief_md = brief(
            generation=2, suite=fake_suite, tasks=[bench_brief.task], benches={bench_brief.task.id: bench_brief},
            names=["a"], repeats=1, episode_minutes=10.0, episode_tokens=100_000, model=None,
            incumbent=fake_inc, limits=Limits(30, 10, 60), forbidden=(), minutes=10.0, tokens=100_000,
            deadline=1e12, archived={"g1b": fake_inc}, relay_note="## Top-2 束进化\n", starting_label="g1b",
        )
        self.assertIn("本分支进化起点 `g1b`", beam_brief_md)
        self.assertNotIn("上一阶段胜出版本", beam_brief_md)

        # 2) Live HTTP server routing for ?branch=... and ?stage=...&branch=...
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            run_id = "evo:httpbranch"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": EvolveConfig(suite="demo", candidates=2, beam_width=2).to_dict(),
                    "suite": {"id": "demo", "train": ["t0"], "digest": "s"},
                    "seed": {"digest": "seed", "behavior": "b:seed", "name": "seed"},
                })
                ledger.append(run_id, "round_started", {"generation": 2, "incumbent": "d_inc"})
                ledger.append(run_id, "evolver_finished", {
                    "generation": 2, "relay_stage": 1, "beam_branch": 1, "beam_parent": "d_inc",
                    "status": "finished", "model": "m1", "seconds": 5.0, "tokens": 200, "metered_tokens": 100,
                    "final_text": "stage1-branch1",
                })
                ledger.append(run_id, "evolver_finished", {
                    "generation": 2, "relay_stage": 1, "beam_branch": 2, "beam_parent": "d_el2",
                    "status": "finished", "model": "m2", "seconds": 6.0, "tokens": 250, "metered_tokens": 125,
                    "final_text": "stage1-branch2",
                })
                ledger.append(run_id, "relay_stage_planned", {
                    "generation": 2, "stage": 1, "total_stages": 2, "plan_id": "sp1", "measurement": "m1",
                    "tasks": ["t0"], "incumbent_tasks": [], "starting": {"digest": "d_inc", "label": "incumbent"},
                    "candidates": [{
                        "name": "r1b", "label": "g2r1b", "digest": "d_c2", "summary": "beam2 cand",
                        "beam_branch": 2, "beam_parent": "d_el2", "beam_parent_label": "g1b",
                        "hypothesis": {"evidence_refs": ["data_atlas.md:dilution_next_1d"]},
                    }],
                    "rejected": [],
                })
                ledger.append(run_id, "round_finished", {"generation": 2, "incumbent": "d_inc", "outcome": "kept"})

            svc = Service(lp)
            srv = make_server(svc, "127.0.0.1", 0)
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                base_url = f"http://127.0.0.1:{srv.server_address[1]}"
                with urllib.request.urlopen(
                    f"{base_url}/api/evolutions/{run_id}/evolver/2?steps=0&stage=1&branch=2", timeout=5
                ) as resp:
                    self.assertEqual(resp.status, 200)
                    payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["final_text"], "stage1-branch2")
                self.assertEqual(payload["beam_branch"], 2)
                self.assertEqual(len(payload["beam_branches"]), 2)
                self.assertEqual(payload["candidates"][0]["beam_parent_label"], "g1b")
                self.assertEqual(payload["candidates"][0]["hypothesis"]["evidence_refs"],
                                 ["data_atlas.md:dilution_next_1d"])
                with self.assertRaises(urllib.error.HTTPError) as err:
                    urllib.request.urlopen(f"{base_url}/api/evolutions/{run_id}/evolver/2?branch=0", timeout=5)
                self.assertEqual(err.exception.code, 400)
                err.exception.close()
            finally:
                srv.shutdown()
                srv.server_close()
                svc.close()

        # 3) Node VM verification for EvolverPage, CandidateStory, runFacts, written, and baseText
        node = shutil.which("node")
        if node:
            script = r"""
const fs = require("fs"), vm = require("vm"), assert = require("assert");
const src = fs.readFileSync(process.argv[1], "utf8");
let stateIdx = 0, states = [];
const resetHooks = () => { stateIdx = 0; states = []; };
let mockResourceData = null;
const React = {
  Fragment: Symbol("F"), Component: class {},
  createElement: (type, props, ...children) => ({ type, props: props || {}, children: children.flat() }),
  useState: (init) => {
    const i = stateIdx++;
    if (!(i in states)) states[i] = typeof init === "function" ? init() : init;
    return [states[i], (v) => { states[i] = typeof v === "function" ? v(states[i]) : v; }];
  },
  useEffect: () => {}, useMemo: (fn) => fn(), useRef: (v) => ({ current: v }), useCallback: (fn) => fn,
};
let loadedDef = null;
const sandbox = {
  window: {
    __ModuleLoader__: { load: (d) => { loadedDef = d; } },
    location: { search: "", pathname: "/", origin: "http://127.0.0.1:8765" },
    history: { pushState: () => {}, replaceState: () => {} },
    addEventListener: () => {}, removeEventListener: () => {},
    localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  },
  document: {
    hidden: false,
    createElement: () => ({ style: {}, dataset: {}, setAttribute: () => {}, appendChild: () => {}, textContent: "" }),
    head: { appendChild: () => {}, append: () => {} },
    getElementById: () => null, querySelector: () => null,
    addEventListener: () => {}, removeEventListener: () => {},
  },
  localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  URLSearchParams,
  fetch: async () => ({ ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => ({}) }),
  console, setTimeout, clearTimeout, setInterval, clearInterval,
  Date, Math, Number, String, Boolean, Object, Array, Set, Map, JSON, RegExp, Promise, Error, Intl, Symbol,
};
sandbox.globalThis = sandbox; sandbox.self = sandbox.window;
const patched = src
  .replace(
    "function useResource(path, { interval = 0, enabled = true } = {}) {",
    "function useResource(path, { interval = 0, enabled = true } = {}) {\n"
    + "      if (globalThis.__mockResource && path) return { data: globalThis.__mockResource(path), error: null };",
  )
  .replace(
    "return module.exports;",
    "exports.__test = { G, runFacts, written, baseText, CandidateStory, EvolverPage, "
    + "Lineage, LineageCard, RelayStagesStep }; return module.exports;",
  );
assert.notStrictEqual(patched, src, "failed to patch useResource in client.js");
vm.runInNewContext(patched, sandbox);
const exp = loadedDef.factory((id) => (id === "react" ? React : {})).__test;
const renderText = (n) => {
  if (n == null || typeof n === "boolean") return "";
  if (typeof n === "string" || typeof n === "number") return String(n);
  if (Array.isArray(n)) return n.map(renderText).join("");
  if (typeof n.type === "function") return renderText(n.type({ ...n.props, children: n.children }));
  return (n.children || []).map(renderText).join("");
};
const findAll = (n, pred, out = []) => {
  if (!n || typeof n !== "object") return out;
  if (Array.isArray(n)) { n.forEach((x) => findAll(x, pred, out)); return out; }
  if (pred(n)) out.push(n);
  if (typeof n.type === "function") return findAll(n.type({ ...n.props, children: n.children }), pred, out);
  (n.children || []).forEach((x) => findAll(x, pred, out));
  return out;
};

// A) written() strips plain, fenced, and BOM-prefixed YAML frontmatter so untouched skeletons are false
const skeleton = "---\nbase: incumbent\nevidence_refs: []\nmechanism_tags: []\n---\n# 候选 a\n\n## 依据\n";
const fencedSkeleton = "\ufeff```yaml\n" + skeleton.replace("# 候选 a", "```\n# 候选 a");
assert.strictEqual(exp.written(skeleton), false);
assert.strictEqual(exp.written(fencedSkeleton), false);
assert.strictEqual(exp.written(skeleton + "\n依据 data_atlas.md 增加特征。\n"), true);
assert.strictEqual(exp.written(fencedSkeleton + "\n依据 triage.md 增加特征。\n"), true);

// B) runFacts() counts all beam_evolvers without double-counting round.evolver (even after JSON.parse)
const parsedView = JSON.parse(JSON.stringify({
  config: { generations: 2 },
  adoptions: [],
  rounds: [{
    generation: 2, finished: true, episodes: [],
    earlier_evolvers: [{ beam_branch: 1, tokens: 1000 }],
    beam_evolvers: [
      { beam_branch: 1, beam_parent: "d1", tokens: 12000 },
      { beam_branch: 2, beam_parent: "d2", tokens: 18000 },
    ],
    evolver: { beam_branch: 1, beam_parent: "d1", tokens: 12000 },
  }],
}));
const facts = exp.runFacts(parsedView);
assert(facts.some((f) => f.includes("31K token")), `expected 31K token in ${JSON.stringify(facts)}`);

// C) baseText() falls back to beam_parent / beam_parent_label when base is absent
const viewForBase = {
  seed: { digest: "seed" },
  rounds: [{ generation: 1, candidates: [{ name: "b", digest: "d_el2" }] }],
};
const bTxt = exp.baseText(viewForBase, { parent: "d_inc", beam_parent: "d_el2", beam_parent_label: "g1b" });
assert(bTxt.includes("第 1 代的候选 b"), bTxt);

// D) CandidateStory renders beam_branch, evidence_refs, mechanism_tags, skeleton notice, and beam_parent diff toggle
resetHooks();
sandbox.__mockResource = () => [];
const csTree = exp.CandidateStory({
  view: viewForBase, index: 1, catalog: {}, focused: false,
  candidate: {
    name: "b", status: "not_adopted", digest: "d2b000111222", parent: "d_inc",
    beam_branch: 2, beam_parent: "d_el2", beam_parent_label: "g1b",
    summary: "束分支改进", proposal: skeleton, changes: [],
    hypothesis: { evidence_refs: ["data_atlas.md:dilution_next_1d"], mechanism_tags: ["linear_residual_model"] },
  },
});
const csTxt = renderText(csTree);
assert(csTxt.includes("束分支 2 · g1b"), csTxt);
assert(csTxt.includes("相对出发的版本 g1b"), `expected beam_parent diff toggle in CandidateStory: ${csTxt}`);
assert(csTxt.includes("依据: data_atlas.md:dilution_next_1d"), csTxt);
assert(csTxt.includes("linear_residual_model"), csTxt);
assert(csTxt.includes("没有写提案"), csTxt);
sandbox.__mockResource = null;

// E) EvolverPage renders stage+branch chips, candidate provenance, and navigates on branch click
resetHooks();
sandbox.__mockResource = () => ({
  run_id: "evo:x", generation: 2, stage: 1, total_stages: 2, incumbent: "d_inc",
  started_at: "2026-01-01T00:00:00Z", beam_branch: 2, beam_parent: "d_el2",
  beam_branches: [
    { branch: 1, parent: "d_inc", status: "finished" },
    { branch: 2, parent: "d_el2", status: "finished" },
  ],
  session: {
    status: "finished", model: "m2", seconds: 12, tokens: 500, metered_tokens: 250,
    llm_calls: 2, activity: { tool_calls: {} },
  },
  turns: 2, reads: [], timeline: [], notes: [], threads: [], final_text: "BRANCH_2_FINAL",
  candidates: [{
    name: "b", status: "proposed", digest: "d2b000111222", summary: "cand b",
    beam_branch: 2, beam_parent: "d_el2", beam_parent_label: "g1b",
    hypothesis: { evidence_refs: ["triage.md:h=3"] },
  }],
});
let navigated = null;
const epTree = exp.EvolverPage({ id: "evo:x|2|1|2", go: (target) => { navigated = target; }, catalog: {}, back: null });
const epTxt = renderText(epTree);
assert(epTxt.includes("接力阶段 1/2 · 束分支 2"), epTxt);
assert(epTxt.includes("从束起点 g1b 出发"), epTxt);
assert(epTxt.includes("修改依据：triage.md:h=3"), epTxt);
const b1Btn = findAll(epTree, (n) => n.type === "button" && renderText(n).includes("束分支 1"))[0];
assert(b1Btn, "expected branch 1 switch button in EvolverPage");
b1Btn.props.onClick();
assert.strictEqual(
  JSON.stringify(navigated),
  JSON.stringify({ page: "evolver", id: "evo:x|2|1|1", back: null }),
);

// F) Lineage & LineageCard render beam_parent fallback edges (intra-run "base", incumbent "fork", external "external")
resetHooks();
let pickedNode = null;
const lineageView = {
  run_id: "evo:linjs",
  status: "finished",
  seed: { digest: "seed00000000" },
  incumbent: "d2b000000000",
  rounds: [
    {
      generation: 1,
      finished: true,
      incumbent: "seed00000000",
      incumbent_after: "d1a000000000",
      adopted: "a",
      episodes: [],
      candidates: [
        { name: "a", digest: "d1a000000000", parent: "seed00000000", status: "adopted",
          decision: { delta: 0.05, interval: [0.03, 0.07], reason: "improved", tasks: [{ delta: 0.05 }] } },
        { name: "b", digest: "d1b000000000", parent: "seed00000000", status: "not_adopted",
          decision: { delta: 0.04, interval: [0.01, 0.07], reason: "p_value", tasks: [{ delta: 0.04 }] } },
      ],
    },
    {
      generation: 2,
      finished: true,
      incumbent: "d1a000000000",
      incumbent_after: "d2b000000000",
      adopted: "b",
      episodes: [],
      candidates: [
        // Incumbent beam_parent === round.incumbent -> must draw "fork", NOT "base"
        { name: "a", digest: "d2a000000000", parent: "d1a000000000",
          beam_parent: "d1a000000000", beam_parent_label: "g1a", status: "not_adopted",
          decision: {
            delta: -0.01, interval: [-0.02, 0.0],
            reason: "below_practical_delta", tasks: [{ delta: -0.01 }],
          } },
        // Non-incumbent intra-run beam_parent without base -> must draw "base" edge from c0-b to c1-b
        { name: "b", digest: "d2b000000000", parent: "d1a000000000",
          beam_parent: "d1b000000000", beam_parent_label: "g1b", status: "adopted",
          decision: { delta: 0.02, interval: [0.01, 0.03], reason: "improved", tasks: [{ delta: 0.02 }] } },
        // External unseen beam_parent without base -> must create external node x0 and draw "external" edge
        { name: "c", digest: "d2c000000000", parent: "d1a000000000",
          beam_parent: "dext00000000", beam_parent_label: "ext1", status: "not_adopted",
          decision: { delta: 0.005, interval: [-0.01, 0.02], reason: "p_value", tasks: [{ delta: 0.005 }] } },
      ],
    },
  ],
};
const linCardTree = exp.LineageCard({ view: lineageView, catalog: {}, onPick: (p) => { pickedNode = p; } });
const linCardTxt = renderText(linCardTree);
assert(linCardTxt.includes("在以前没采纳的候选上接着改"), `expected beam base legend in LineageCard: ${linCardTxt}`);
const linTree = exp.Lineage({ view: lineageView, catalog: {}, onPick: (p) => { pickedNode = p; } });
const edgePaths = findAll(linTree, (n) => n.type === "path" && n.props.className === "edge");
const edgeKinds = edgePaths.map((p) => p.props["data-kind"]);
assert(edgeKinds.includes("base"), `expected intra-run beam base edge in ${JSON.stringify(edgeKinds)}`);
assert(edgeKinds.includes("external"), `expected external beam edge in ${JSON.stringify(edgeKinds)}`);
assert.strictEqual(
  edgeKinds.filter((k) => k === "fork").length, 3,
  `expected 3 fork edges (g1a, g1b, g2a): ${JSON.stringify(edgeKinds)}`,
);
const extNodes = findAll(linTree, (n) => n.type === "g" && n.props["data-kind"] === "external");
assert.strictEqual(extNodes.length, 1);
assert(renderText(extNodes[0]).includes("ext1"), renderText(extNodes[0]));
// Verify intra-run "base" edge connects c0-b's right edge to c1-b's left edge
const candNodes = findAll(linTree, (n) => n.type === "g" && n.props["data-kind"] === "candidate");
const nodeXY = (node) => {
  const m = String(node.props.transform || "").match(/translate\(([-\d.]+),([-\d.]+)\)/);
  assert(m, `missing transform on node: ${node.props.transform}`);
  return [Number(m[1]), Number(m[2])];
};
const g1bNode = candNodes.find((n) => renderText(n).includes("g1b"));
const g2bNode = candNodes.find((n) => renderText(n).includes("g2b"));
assert(g1bNode && g2bNode, "expected g1b and g2b nodes");
const [x1b, y1b] = nodeXY(g1bNode);
const [x2b, y2b] = nodeXY(g2bNode);
const baseEdge = edgePaths.find((p) => p.props["data-kind"] === "base");
assert(
  baseEdge.props.d.startsWith(`M${x1b + exp.G.node},${y1b + exp.G.height / 2}`),
  `unexpected base edge start: ${baseEdge.props.d}`,
);
assert(
  baseEdge.props.d.endsWith(`${x2b},${y2b + exp.G.height / 2}`),
  `unexpected base edge end: ${baseEdge.props.d}`,
);
g2bNode.props.onClick();
assert.strictEqual(JSON.stringify(pickedNode), JSON.stringify({ generation: 2, name: "b" }));

// LineageCard uses lastAttempts(view): superseded interrupted attempt's beam_parent does not leak into legend
const rerunNoBaseView = {
  run_id: "evo:rr", status: "finished", seed: { digest: "s0" }, incumbent: "s0",
  rounds: [
    { generation: 1, finished: false, incumbent: "s0",
      candidates: [{ name: "a", digest: "d1", parent: "s0", beam_parent: "d_old", status: "not_adopted" }] },
    { generation: 1, finished: true, incumbent: "s0",
      candidates: [{ name: "a", digest: "d2", parent: "s0", status: "not_adopted" }] },
  ],
};
const rerunCardTxt = renderText(exp.LineageCard({ view: rerunNoBaseView, catalog: {}, onPick: () => {} }));
assert(!rerunCardTxt.includes("在以前没采纳的候选上接着改"), `unexpected phantom legend: ${rerunCardTxt}`);

// G) RelayStagesStep detects sessions from st.beam_evolvers[*].trajectory.dir and routes directly to recorded branch
resetHooks();
let relayNav = null;
const relayRound = {
  generation: 2,
  incumbent: "d1a000000000",
  relay_stages: [
    {
      stage: 1,
      total_stages: 3,
      finished: true,
      tasks: ["t0"],
      starting: { label: "incumbent", digest: "d1a000000000" },
      evolver: { model: "m1" },  // intentionally no trajectory.dir on st.evolver
      beam_evolvers: [
        { beam_branch: 1, beam_parent: "d1a000000000", status: "finished" },
        { beam_branch: 2, beam_parent: "d1b000000000", status: "finished", trajectory: { dir: "/tmp/s1-b2" } },
      ],
      candidates: [{ name: "r1b", label: "g2r1b", digest: "d2b000000000" }],
      ranking: [{
        name: "r1b", label: "g2r1b", digest: "d2b000000000",
        mean_delta: 0.01, better: 1, paired: 1, mean_score: 0.2, beats_incumbent: true,
      }],
      leader: { advanced: true, name: "r1b", label: "g2r1b", mean_delta: 0.01, better: 1, paired: 1 },
      episodes: [],
    },
    {
      stage: 2,
      total_stages: 3,
      finished: true,
      tasks: ["t1"],
      starting: { label: "g2r1b", digest: "d2b000000000" },
      evolver: { model: "m2" },
      beam_evolvers: [
        { beam_branch: 1, beam_parent: "d2b000000000", status: "finished" },
      ],
      candidates: [],
      ranking: [],
      leader: { advanced: false },
      episodes: [],
    },
    {
      stage: 3,
      total_stages: 3,
      finished: true,
      tasks: ["t2"],
      starting: { label: "g2r1b", digest: "d2b000000000" },
      evolver: { model: "m3", trajectory: { dir: "/tmp/s3" } },
      candidates: [],
      ranking: [],
      leader: { advanced: false },
      episodes: [],
    },
  ],
};
const relayBack = { page: "evolution", id: "evo:x" };
const relayTree = exp.RelayStagesStep({
  view: { run_id: "evo:x" },
  round: relayRound,
  index: 1,
  catalog: {},
  go: (target) => { relayNav = target; },
  back: relayBack,
});
const stageLinks = findAll(relayTree, (n) => n.type === "a" && renderText(n).includes("看本阶段评审 →"));
assert.strictEqual(
  stageLinks.length, 2,
  `expected 2 stage session links (stage 1 via beam_evolvers + stage 3 via evolver), got ${stageLinks.length}`,
);
stageLinks[0].props.onClick({ preventDefault: () => {} });
assert.strictEqual(
  JSON.stringify(relayNav),
  JSON.stringify({ page: "evolver", id: "evo:x|2|1|2", back: relayBack }),
);
stageLinks[1].props.onClick({ preventDefault: () => {} });
assert.strictEqual(
  JSON.stringify(relayNav),
  JSON.stringify({ page: "evolver", id: "evo:x|2|3", back: relayBack }),
);
process.exit(0);
"""
            done = subprocess.run([node, "-e", script, str(CLIENT_JS)], capture_output=True, text=True, timeout=30)
            self.assertEqual(done.returncode, 0, msg=f"stderr:\n{done.stderr}\nstdout:\n{done.stdout}")

    @unittest.skipUnless(
        dataset_available("agc_cucumber_2018") and dataset_available("agc_tomato_2019"),
        "greenhouse AGC CSVs not available (set ECOGYM_DATA_ROOT)",
    )
    def test_cross_domain_suite_end_to_end_atlas_residual_profile_and_compare_suite(self) -> None:
        suite = suite_spec("ecology.cross_domain@1")
        train_tasks = suite.tasks("train")
        expected_datasets = {
            "agc_cucumber_2018",
            "agc_tomato_2019",
            "microcosm_algae_b1_2026",
            "microcosm_algae_b2_2026",
        }
        self.assertEqual(len(train_tasks), 8)
        self.assertEqual({t.dataset for t in train_tasks}, expected_datasets)

        # 1) Bench.open succeeds across all 8 training tasks spanning all 4 datasets
        benches = {t.id: Bench.open(t) for t in train_tasks}
        for t in train_tasks:
            uq = benches[t.id].stage("calibration_uq")
            ms = benches[t.id].stage("model_selection")
            self.assertGreater(uq.size, 0, t.id)
            self.assertGreater(ms.size, 0, t.id)

        # 2) build_data_atlas covers all 4 datasets with domain-neutral wording
        atlas = build_data_atlas(train_tasks, benches, incumbent_template=SEED_TEMPLATE)
        self.assertEqual(set(atlas.groups), expected_datasets)
        for ds in expected_datasets:
            self.assertIn(ds, atlas.markdown)
        self.assertIn("独立数据集组", atlas.markdown)
        self.assertNotIn("独立天气/数据集组", atlas.markdown)

        # 3) render_local_residual_profile handles hourly greenhouse + daily microcosm together cleanly
        local_evals = {}
        season_by_task = {}
        for t in train_tasks:
            bench = benches[t.id]
            local_evals[t.id] = bench.evaluate(bench.preset("recipe_seed"), "calibration_uq")
            season_by_task[t.id] = bench.task.season_steps
        profile_md = "\n".join(render_local_residual_profile(local_evals, season_by_task))
        self.assertIn("目标时刻相位段", profile_md)
        self.assertIn("Q1 周期第1象限", profile_md)
        self.assertIn("剧烈跃迁段技能", profile_md)
        self.assertIn("起点高辐射/强日照技能", profile_md)
        self.assertIn("计划动作/事件触发段技能", profile_md)
        self.assertIn("`dilution_next_1d`", profile_md)

        # 4) compare_suite evaluates expert vs recipe_seed across all 4 datasets using signed_rank
        pairs = []
        for t in train_tasks:
            bench = benches[t.id]
            cand = bench.evaluate(bench.preset("expert"), "model_selection")
            inc = bench.evaluate(bench.preset("recipe_seed"), "model_selection")
            pairs.append(TaskPair(t.id, (cand,), (inc,), group=t.dataset))
        decision = compare_suite(pairs, suite.gates, seed="cross-domain-e2e", deterministic=True)
        self.assertEqual(decision.basis, "tasks_signed_rank")
        self.assertTrue(decision.adopted, f"expected expert to adopt over recipe_seed on cross_domain: {decision}")
        self.assertEqual(len(decision.tasks), 8)
        self.assertEqual(set(decision.groups), expected_datasets)
        for ds in expected_datasets:
            self.assertEqual(decision.groups[ds]["tasks"], 2)
            self.assertTrue(np.isfinite(decision.groups[ds]["delta"]))
        self.assertGreater(decision.delta, suite.gates.min_delta)
        self.assertGreater(decision.interval[0], 0.0)


if __name__ == "__main__":
    unittest.main()
