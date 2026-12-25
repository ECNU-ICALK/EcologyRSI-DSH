"""Comprehensive V20 regression tests for episode judging, keep_start/runner, and inner-loop selection fixes.

Covers:
1. [P0] Single-fit ``quadratic_probe`` in ``judge.py``:
   - O(1) tail-window ensembles with ``fit()`` min-sample guards (Run #3 ``g4b`` replay) are NOT falsely
     flagged as O(T^2), and ``fit()`` executes strictly once.
   - True O(T)/step (O(T^2) total) ``forecast()`` loops STILL trigger ``is_quadratic=True`` with ``ratio >= 4.0``.
   - Stateful & un-deepcopyable predictors, segment_id + known-future streams, and error fail-safe handling.
2. [P0] ``keep_start()`` & ``_deliberate_strong_template_keep()`` / ``STRONG_START_EARLY_EXIT_SCORE``:
   - Blocks keeping broken/negative or naive starts (``<= 0.01``) unconditionally (Run #2 Digilog ``-0.0564``).
   - Blocks 0-eval ``keep_start`` on weak/mid-tier starts below reference-aware floor (Run #2 tomato ``+0.0443``,
     Run #1/2 mid-tier ``0.21`` vs ``0.35`` ref), while permitting genuine strong starts or post-eval keeps.
   - Aligns ``STRONG_START_EARLY_EXIT_SCORE`` with ``max_ref_local`` so ``0.21`` vs ``0.35`` ref continues.
3. [P0/P1] Inner-loop ``walk_forward_selection`` in ``tools.py``:
   - No single-fold ``uq_horizon_exceeded`` short-circuit when ``pre_available=True`` (Run #1 ``ep:0583`` replay),
     with 2x catastrophic single-fold guard, two-fold ``wf_h`` enforcement, per-horizon ``uq_horizon_caps`` /
     ``wf_horizon_caps``, and exact tripped horizon + cap reporting.
   - Bounded ``pre_floor`` relaxation for (a) broken negative start ``< 0`` (Run #2 ``ep:decc`` replay) and
     (b) asymmetric ``pre_start - start_score >= 0.05`` (Run #1 ``ep:86cc`` replay), keeping catastrophic
     regressions and failing probes strictly blocked.
   - Strong-start probe-fix unblock (Run #2 ``ep:348e`` replay): ``wf_delta > 0`` + ``probe_gain >= +0.10``.
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes import runner as runner_mod
from ecogym.episodes.judge import (
    QUADRATIC_PROBE_LONG_ROWS,
    QUADRATIC_PROBE_SHORT_ROWS,
    QUADRATIC_PROBE_STEPS,
    Limits,
    predictor_spec,
    probe_quadratic_scaling,
    stage_stream,
)
from ecogym.episodes.sandbox import SandboxUnavailable, discover_runtime
from ecogym.episodes.tools import (
    KEEP_START_ZERO_EVAL_FLOOR,
    NAIVE_START_PRE_CATASTROPHIC_FLOOR,
    NON_TRIVIAL_START_SCORE,
    PROBE_FIX_MIN_GAIN,
    WALK_FORWARD_HORIZON_CAP,
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    walk_forward_selection,
)
from ecogym.episodes.workspace import LOCAL_STAGE
from ecogym.evaluation.harness import Evaluation, StageData
from ecogym.kernel import clock
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell

from .helpers import synthetic_bench, synthetic_frame, synthetic_task


def _try_runtime():
    try:
        return discover_runtime()
    except (SandboxUnavailable, PermissionError, OSError):
        return None


def _make_block_eval(
    block_errors: list[float],
    *,
    stage_name: str = "calibration_uq",
    origins_per_block: int = 8,
    horizons: tuple[int, ...] = (1,),
    horizon_errors: dict[int, list[float]] | None = None,
) -> Evaluation:
    """Build an Evaluation with baseline RMSE = 1.0 and exact per-block (and optional per-horizon) errors."""

    n_blocks = len(block_errors)
    n_origins = n_blocks * origins_per_block
    blocks = np.repeat(np.arange(n_blocks, dtype=np.int64), origins_per_block)
    times = np.arange(n_origins, dtype=np.int64)
    cells = tuple(Cell("y", h) for h in horizons)
    baseline = np.zeros((len(cells), n_origins), dtype=np.float64)
    observed = np.ones((len(cells), n_origins), dtype=np.float64)
    predicted = np.zeros((len(cells), n_origins), dtype=np.float64)
    for ci, h in enumerate(horizons):
        errs = horizon_errors[h] if (horizon_errors is not None and h in horizon_errors) else block_errors
        err_arr = np.repeat(np.asarray(errs, dtype=np.float64), origins_per_block)
        predicted[ci] = observed[ci] - err_arr
    origins = SimpleNamespace(size=n_origins, time=times, _frame=SimpleNamespace(step="1h"))
    stage = StageData(
        name=stage_name,
        origins=origins,  # type: ignore[arg-type]
        cells=cells,
        observed=observed,
        baseline=baseline,
        blocks=blocks,
        scales=np.ones(len(cells), dtype=np.float64),
        weights=np.ones(len(cells), dtype=np.float64),
    )
    return Evaluation(Genome("g", {}), stage, predicted, np.zeros(len(cells), dtype=np.int64))


def _make_tools_stub(
    *,
    start_score: float,
    healthy: bool = True,
    evaluations: int = 0,
    notes: int = 0,
    kept_start: dict | None = None,
    final_sub: dict | None = None,
    unique_scores: list[float] | None = None,
    max_ref_local_override: float | None = None,
) -> SimpleNamespace:
    scores = unique_scores if unique_scores is not None else ([final_sub["local"]["score"]] if final_sub else [])
    return SimpleNamespace(
        start={"healthy": healthy, "local": {"score": start_score}},
        evaluations=evaluations,
        fresh_evaluations=evaluations,
        submissions=[final_sub] if final_sub is not None else [],
        notes=[{"kind": "finding", "text": "verified"}] * notes,
        kept_start=kept_start,
        selection_policy=WALK_FORWARD_SELECTION,
        best_local=lambda: final_sub,
        final=lambda: final_sub,
        scored_text=lambda: "起始模板" if final_sub is None else "提交 #1",
        _unique_eval_scores=[(f"d{i}", s) for i, s in enumerate(scores)],
        _unique_eval_digests={f"d{i}": i + 1 for i in range(len(scores))},
        _effective_margin=lambda _q: 0.005,
        _max_ref_local_override=max_ref_local_override,
    )


# ---------------------------------------------------------------------------
# 1. [P0] Single-fit quadratic_probe tests (src/ecogym/episodes/judge.py)
# ---------------------------------------------------------------------------


class TestV20SingleFitQuadraticProbe(unittest.TestCase):
    def _bench_and_stream(self, *, with_segment: bool = False):
        frame = synthetic_frame(days=30, seed=41)
        task = synthetic_task(id="syn_v20_quad@1", known_future_roles=("action",))
        bench = synthetic_bench(task=task, frame=frame)
        stream, _ = stage_stream(bench, LOCAL_STAGE)
        if with_segment:
            fit_seg = np.arange(stream.fit_values.shape[0], dtype=np.int64) // 16
            stg_seg = np.full(stream.values.shape[0], int(fit_seg[-1]) + 1, dtype=np.int64)
            stream = replace(stream, fit_segment_id=fit_seg, stage_segment_id=stg_seg)
        return bench, stream, predictor_spec(bench)

    def test_single_fit_eliminates_g4b_style_min_sample_guard_false_positive(self) -> None:
        """Run #3 g4b replay: fit() enables heavy families at >=128 rows, forecast() slices tail 64 (O(1))."""
        rt = _try_runtime()
        if rt is None:
            self.skipTest("sandbox runtime unavailable")
        bench, stream, spec = self._bench_and_stream(with_segment=True)
        with tempfile.TemporaryDirectory() as tmp:
            prog = Path(tmp) / "g4b_o1"
            prog.mkdir()
            (prog / "predictor.py").write_text(
                "import sys, time\n"
                "FIT_CALLS = 0\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.heavy_enabled = False\n"
                "        self.fit_len = 0\n"
                "    def fit(self, history, future=None):\n"
                "        global FIT_CALLS\n"
                "        FIT_CALLS += 1\n"
                "        self.fit_len = len(history)\n"
                "        # Simulate HistGB/Nystroem/solo min-sample fit guards (skipped at 64 rows, active at 512).\n"
                "        self.heavy_enabled = len(history) >= 128\n"
                "        print(f'FIT_CALL_COUNT={FIT_CALLS} FIT_LEN={self.fit_len}', file=sys.stderr)\n"
                "    def forecast(self, history, future=None):\n"
                "        # Strictly O(1) tail slice like g4b FORECAST_TAIL = 64.\n"
                "        tail = history.iloc[-64:]\n"
                "        if self.heavy_enabled:\n"
                "            time.sleep(0.028)\n"
                "        else:\n"
                "            time.sleep(0.003)\n"
                "        y0 = float(tail['y'].iloc[-1])\n"
                "        return {'y': [y0 for _ in self.spec['horizons']]}\n",
                encoding="utf-8",
            )
            res = probe_quadratic_scaling(prog, stream, spec, rt, step=bench.frame.step)
            self.assertEqual(res["status"], "ok", res)
            self.assertTrue(res.get("single_fit"), res)
            self.assertEqual(res["short_rows"], QUADRATIC_PROBE_SHORT_ROWS)
            self.assertEqual(res["long_rows"], QUADRATIC_PROBE_LONG_ROWS)
            self.assertEqual(res["steps"], QUADRATIC_PROBE_STEPS)
            # Both short and long use the SAME heavy fitted model (~28ms each) -> ratio ~1.0x!
            self.assertFalse(res["is_quadratic"], res)
            self.assertLess(res["ratio"], 2.0, res)
            self.assertGreaterEqual(res["ms_short"], 20.0, res)
            self.assertGreaterEqual(res["ms_long"], 20.0, res)

    def test_single_fit_still_catches_true_quadratic_forecast_loop(self) -> None:
        """True O(T) per-step (O(T^2) total) forecast() must STILL trigger is_quadratic=True with ratio >= 4.0."""
        rt = _try_runtime()
        if rt is None:
            self.skipTest("sandbox runtime unavailable")
        bench, stream, spec = self._bench_and_stream()
        with tempfile.TemporaryDirectory() as tmp:
            prog = Path(tmp) / "true_quad"
            prog.mkdir()
            (prog / "predictor.py").write_text(
                "import time\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.fitted = False\n"
                "    def fit(self, history, future=None):\n"
                "        self.fitted = len(history) >= 128\n"
                "    def forecast(self, history, future=None):\n"
                "        # Re-scans entire history on every step -> O(T) per step, O(T^2) total.\n"
                "        time.sleep(0.00010 * len(history))\n"
                "        y0 = float(history['y'].iloc[-1])\n"
                "        return {'y': [y0 for _ in self.spec['horizons']]}\n",
                encoding="utf-8",
            )
            res = probe_quadratic_scaling(prog, stream, spec, rt, step=bench.frame.step)
            self.assertEqual(res["status"], "ok", res)
            self.assertTrue(res["is_quadratic"], res)
            self.assertGreaterEqual(res["ratio"], 4.0, res)
            self.assertGreaterEqual(res["ms_long"], 40.0, res)

    def test_single_fit_executes_fit_once_and_handles_stateful_and_unpicklable_predictors(self) -> None:
        """Verify fit() runs strictly once (even on stateful & un-deepcopyable models) without state corruption."""
        rt = _try_runtime()
        if rt is None:
            self.skipTest("sandbox runtime unavailable")
        bench, stream, spec = self._bench_and_stream()
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Stateful predictor that raises if fit() is ever called a second time or if phase state leaks!
            p_stateful = Path(tmp) / "stateful"
            p_stateful.mkdir()
            (p_stateful / "predictor.py").write_text(
                "import time\n"
                "FIT_CALLS = 0\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.step_count = 0\n"
                "    def fit(self, history, future=None):\n"
                "        global FIT_CALLS\n"
                "        FIT_CALLS += 1\n"
                "        if FIT_CALLS > 1:\n"
                "            raise RuntimeError('fit called more than once!')\n"
                "        self.step_count = 0\n"
                "    def forecast(self, history, future=None):\n"
                "        self.step_count += 1\n"
                "        # If snapshot wasn't restored between phases, step_count exceeds 3 and blows up latency.\n"
                "        if self.step_count > 3:\n"
                "            time.sleep(0.200)\n"
                "        else:\n"
                "            time.sleep(0.015)\n"
                "        y0 = float(history['y'].iloc[-1])\n"
                "        return {'y': [y0 for _ in self.spec['horizons']]}\n",
                encoding="utf-8",
            )
            res_stateful = probe_quadratic_scaling(p_stateful, stream, spec, rt, step=bench.frame.step)
            self.assertEqual(res_stateful["status"], "ok", res_stateful)
            self.assertFalse(res_stateful["is_quadratic"], res_stateful)
            self.assertLess(res_stateful["ratio"], 2.0, res_stateful)

            # 2) Un-deepcopyable predictor (holds threading.Lock) -> still single-fit, no crash, O(1) passes!
            p_nodeep = Path(tmp) / "nodeep"
            p_nodeep.mkdir()
            (p_nodeep / "predictor.py").write_text(
                "import threading, time\n"
                "FIT_CALLS = 0\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self._lock = threading.Lock()\n"
                "        self.heavy = False\n"
                "    def fit(self, history, future=None):\n"
                "        global FIT_CALLS\n"
                "        FIT_CALLS += 1\n"
                "        if FIT_CALLS > 1:\n"
                "            raise RuntimeError('fit called more than once!')\n"
                "        self.heavy = len(history) >= 128\n"
                "    def forecast(self, history, future=None):\n"
                "        with self._lock:\n"
                "            time.sleep(0.018 if self.heavy else 0.002)\n"
                "        y0 = float(history['y'].iloc[-1])\n"
                "        return {'y': [y0 for _ in self.spec['horizons']]}\n",
                encoding="utf-8",
            )
            res_nodeep = probe_quadratic_scaling(p_nodeep, stream, spec, rt, step=bench.frame.step)
            self.assertEqual(res_nodeep["status"], "ok", res_nodeep)
            self.assertFalse(res_nodeep["is_quadratic"], res_nodeep)
            self.assertLess(res_nodeep["ratio"], 2.0, res_nodeep)

            # 3) Predictor failing inside fit() or short-history forecast() fails closed to status='skipped'.
            p_err = Path(tmp) / "err_short"
            p_err.mkdir()
            (p_err / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "    def fit(self, history, future=None):\n"
                "        pass\n"
                "    def forecast(self, history, future=None):\n"
                "        if len(history) < 100:\n"
                "            raise ValueError('needs >= 100 rows')\n"
                "        return {'y': [float(history['y'].iloc[-1]) for _ in self.spec['horizons']]}\n",
                encoding="utf-8",
            )
            res_err = probe_quadratic_scaling(p_err, stream, spec, rt, step=bench.frame.step)
            self.assertEqual(res_err["status"], "skipped", res_err)
            self.assertFalse(res_err["is_quadratic"], res_err)


# ---------------------------------------------------------------------------
# 2. [P0] keep_start(), _deliberate_strong_template_keep(), STRONG_START_EARLY_EXIT_SCORE
# ---------------------------------------------------------------------------


class TestV20KeepStartAndStrongStartAlignment(unittest.TestCase):
    def _make_episode_tools(
        self,
        root: Path,
        *,
        start_score: float,
        max_ref_local: float | None = None,
        evaluations: int = 0,
        events: list | None = None,
    ) -> EpisodeTools:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        tools = EpisodeTools(
            bench=bench,
            root=root,
            runtime=None,
            limits=Limits(),
            deadline=clock.now() + 1800.0,
            usage=dict,
            event=(lambda k, b: events.append((k, b))) if events is not None else (lambda *_: None),
            start={"digest": "s0", "healthy": True, "local": {"score": start_score}},
            max_ref_local=max_ref_local,
        )
        tools.evaluations = evaluations
        return tools

    def test_keep_start_refuses_negative_and_naive_starts_unconditionally(self) -> None:
        """Run #2 ep:decc17a22581 (Digilog -0.0564) and naive 0.0/0.01 starts MUST refuse keep_start."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bad_score in (-0.0564, 0.0, NON_TRIVIAL_START_SCORE):
                events: list = []
                tools = self._make_episode_tools(
                    root, start_score=bad_score, max_ref_local=0.15, evaluations=5, events=events
                )
                tools.notes.append({"kind": "finding", "text": "tried 5 edits"})
                res = tools.keep_start("keeping start template")
                self.assertFalse(res["recorded"], (bad_score, res))
                self.assertFalse(res["kept_start"], (bad_score, res))
                self.assertEqual(res["refused_reason"], "start_not_nontrivial", res)
                self.assertIsNone(tools.kept_start)
                self.assertFalse(tools.task_info()["kept_start"])
                self.assertEqual(events, [])

    def test_keep_start_refuses_zero_eval_on_weak_or_mid_tier_starts_relative_to_max_ref(self) -> None:
        """Run #2 tomato (+0.0443) and mid-tier (0.21 vs 0.35 ref) refuse 0-eval keep_start; strong/evaluated pass."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Run #2 ep:3f0e8e415194 tomato (+0.0443, 0 evals, max_ref=0.19) -> REFUSED
            t_tom = self._make_episode_tools(root, start_score=0.0443, max_ref_local=0.19, evaluations=0)
            r_tom = t_tom.keep_start("no evals run")
            self.assertFalse(r_tom["recorded"], r_tom)
            self.assertFalse(r_tom["kept_start"], r_tom)
            self.assertEqual(r_tom["refused_reason"], "zero_eval_below_strong_floor")
            self.assertAlmostEqual(r_tom["required_start_score_for_zero_eval"], 0.19, places=4)
            self.assertIsNone(t_tom.kept_start)

            # 2) Mid-tier Microcosm (0.2126 < max_ref=0.35, 0 evals) -> REFUSED
            t_mid = self._make_episode_tools(root, start_score=0.2126, max_ref_local=0.35, evaluations=0)
            r_mid = t_mid.keep_start("mid-tier 0-eval quit")
            self.assertFalse(r_mid["recorded"], r_mid)
            self.assertEqual(r_mid["refused_reason"], "zero_eval_below_strong_floor")
            self.assertAlmostEqual(r_mid["required_start_score_for_zero_eval"], 0.35, places=4)

            # 3) Same mid-tier (0.2126 < 0.35) AFTER >= 1 evaluate_local -> ACCEPTED
            t_mid_eval = self._make_episode_tools(root, start_score=0.2126, max_ref_local=0.35, evaluations=1)
            r_mid_eval = t_mid_eval.keep_start("verified candidate trailed start via evaluate_local")
            self.assertTrue(r_mid_eval["recorded"], r_mid_eval)
            self.assertTrue(r_mid_eval["kept_start"], r_mid_eval)
            self.assertIsNotNone(t_mid_eval.kept_start)

            # 4) Genuinely strong start above max_ref_local (0.38 >= 0.35, 0 evals) -> ACCEPTED
            t_strong = self._make_episode_tools(root, start_score=0.38, max_ref_local=0.35, evaluations=0)
            r_strong = t_strong.keep_start("start already exceeds local reference ceiling")
            self.assertTrue(r_strong["recorded"], r_strong)
            self.assertTrue(r_strong["kept_start"], r_strong)

            # 5) Without explicit max_ref_local on synthetic bench (ref=0.0): floor is KEEP_START_ZERO_EVAL_FLOOR (0.10)
            t_low_noref = self._make_episode_tools(root, start_score=0.06, max_ref_local=None, evaluations=0)
            r_low_noref = t_low_noref.keep_start("below 0.10 with 0 evals")
            self.assertFalse(r_low_noref["recorded"], r_low_noref)
            self.assertAlmostEqual(
                r_low_noref["required_start_score_for_zero_eval"], KEEP_START_ZERO_EVAL_FLOOR, places=4
            )

    def test_runner_deliberate_keep_and_strong_start_early_exit_align_with_max_ref_local(self) -> None:
        now = clock.now()
        # 1) Negative start (-0.0564) NEVER stops _follow_up even with evals + elapsed time + kept_start
        t_neg = _make_tools_stub(
            start_score=-0.0564, evaluations=3, notes=2, kept_start={"reason": "gave up on negative start"}
        )
        self.assertFalse(
            runner_mod._deliberate_strong_template_keep(t_neg, "", left=1000.0, minutes=45.0, max_ref_local=0.15)
        )
        ask_neg = runner_mod._follow_up(t_neg, deadline=now + 1200.0, minutes=45.0, max_ref_local=0.15)
        self.assertIsNotNone(ask_neg(1, "done"))

        # 2) Tomato (+0.0443) with 0 evals + notes + meaningful elapsed -> MUST NOT stop (requires has_eval!)
        t_tom0 = _make_tools_stub(
            start_score=0.0443, evaluations=0, notes=3, kept_start={"reason": "0-eval tomato quit"}
        )
        self.assertFalse(
            runner_mod._deliberate_strong_template_keep(t_tom0, "", left=1000.0, minutes=45.0, max_ref_local=0.19)
        )
        ask_tom0 = runner_mod._follow_up(t_tom0, deadline=now + 1200.0, minutes=45.0, max_ref_local=0.19)
        self.assertIsNotNone(ask_tom0(1, "done"))

        # 3) Mid-tier 0.21 vs max_ref_local=0.35:
        #    (a) 0 evals + notes + elapsed -> MUST NOT stop
        t_mid0 = _make_tools_stub(
            start_score=0.21, evaluations=0, notes=3, kept_start={"reason": "0-eval mid quit"}
        )
        self.assertFalse(
            runner_mod._deliberate_strong_template_keep(t_mid0, "", left=1000.0, minutes=45.0, max_ref_local=0.35)
        )
        #    (b) >= 1 eval + meaningful elapsed -> allowed to stop cleanly
        t_mid1 = _make_tools_stub(
            start_score=0.21, evaluations=1, notes=1, kept_start={"reason": "tested locally"}
        )
        self.assertTrue(
            runner_mod._deliberate_strong_template_keep(t_mid1, "", left=1000.0, minutes=45.0, max_ref_local=0.35)
        )
        #    (c) >= 1 eval but only 10% elapsed -> continues
        self.assertFalse(
            runner_mod._deliberate_strong_template_keep(t_mid1, "", left=2430.0, minutes=45.0, max_ref_local=0.35)
        )

        # 4) STRONG_START_EARLY_EXIT_SCORE aligned with max_ref_local:
        #    start_s=0.21, 1 passing submission at 0.24 (no recent eval gain):
        #    - When max_ref_local=0.35 -> 0.21 < 0.35 -> NOT saturated -> CONTINUES!
        sub_24 = {
            "n": 1,
            "local": {"score": 0.24},
            "local_selection": {"walk_forward_score": 0.24, "walk_forward_delta": 0.03},
        }
        t_sub = _make_tools_stub(start_score=0.21, evaluations=1, final_sub=sub_24, unique_scores=[0.24])
        ask_high_ref = runner_mod._follow_up(t_sub, deadline=1e12, minutes=30.0, max_ref_local=0.35)
        self.assertIsNotNone(ask_high_ref(1, "locked first milestone at 0.24"))

        #    - Propagates via tools._max_ref_local_override even if max_ref_local arg omitted!
        t_sub_ov = _make_tools_stub(
            start_score=0.21, evaluations=1, final_sub=sub_24, unique_scores=[0.24], max_ref_local_override=0.35
        )
        ask_ov = runner_mod._follow_up(t_sub_ov, deadline=1e12, minutes=30.0)
        self.assertIsNotNone(ask_ov(1, "locked first milestone at 0.24"))

        #    - When max_ref_local=0.12 (below 0.15 floor) -> 0.21 >= 0.15 -> stops cleanly!
        ask_low_ref = runner_mod._follow_up(t_sub, deadline=1e12, minutes=30.0, max_ref_local=0.12)
        self.assertIsNone(ask_low_ref(1, "beat strong start"))

        #    - When start_s=0.36 >= max_ref_local=0.35 -> stops cleanly!
        sub_38 = {
            "n": 1,
            "local": {"score": 0.38},
            "local_selection": {"walk_forward_score": 0.38, "walk_forward_delta": 0.02},
        }
        t_sat = _make_tools_stub(start_score=0.36, evaluations=1, final_sub=sub_38, unique_scores=[0.38])
        ask_sat = runner_mod._follow_up(t_sat, deadline=1e12, minutes=30.0, max_ref_local=0.35)
        self.assertIsNone(ask_sat(1, "beat saturated strong start"))


# ---------------------------------------------------------------------------
# 3. [P0/P1] Inner-loop walk_forward_selection fixes (src/ecogym/episodes/tools.py)
# ---------------------------------------------------------------------------


class TestV20WalkForwardInnerLoopFixes(unittest.TestCase):
    def test_horizon_gate_defers_single_fold_uq_to_two_fold_wf_and_reports_exact_tripped_cap(self) -> None:
        """Run #1 ep:0583 replay: uq_h[1] = -0.060 rescued by pre_h[1] = +0.065 -> wf_h[1] = +0.0025 passes!"""
        horizons = (1, 6, 24)
        # Moderate start skill = 0.10 (err=0.90 < STRONG_TEMPLATE_SCORE_FLOOR=0.15) across all horizons and blocks;
        # V28 strong-template tightening (start >= 0.15 -> cap 0.03) is verified explicitly in step 4b below.
        s_uq = _make_block_eval([0.90] * 10, stage_name="calibration_uq", horizons=horizons)
        s_pre = _make_block_eval([0.90] * 10, stage_name="calibration_pre", horizons=horizons)

        # Candidate on UQ:
        # - h=1 drops -0.060 uniformly (err=0.96, se_h=0 -> uq cap=0.050; 2x catastrophic cap=0.100)
        # - h=6 and h=24 gain strongly with multi-block waves so moving-block SE gives wide caps (> 0.08)!
        h6_uq = [0.55, 0.55, 0.55, 0.92, 0.92, 0.92, 0.55, 0.55, 0.92, 0.92]
        h24_uq = [0.50, 0.50, 0.50, 0.94, 0.94, 0.94, 0.50, 0.50, 0.94, 0.94]
        c_uq = _make_block_eval(
            [0.90] * 10,
            stage_name="calibration_uq",
            horizons=horizons,
            horizon_errors={1: [0.96] * 10, 6: h6_uq, 24: h24_uq},
        )
        # Candidate on PRE: h=1 gains +0.065 (err=0.835) -> wf_h[1] = 0.5*(-0.060 + 0.065) = +0.0025!
        c_pre_rescue = _make_block_eval(
            [0.90] * 10,
            stage_name="calibration_pre",
            horizons=horizons,
            horizon_errors={1: [0.835] * 10, 6: [0.80] * 10, 24: [0.80] * 10},
        )
        # 1) With pre_available=True: does NOT short-circuit on uq_h[1]=-0.060 -> computes pre_fold & PASSES!
        res_pass = walk_forward_selection(c_uq, s_uq, candidate_pre=c_pre_rescue, start_pre=s_pre, pre_available=True)
        self.assertTrue(res_pass["passed"], res_pass)
        self.assertIn("uq_horizon_caps", res_pass)
        self.assertIn("wf_horizon_caps", res_pass)
        self.assertAlmostEqual(res_pass["uq_horizon_caps"]["1"], WALK_FORWARD_HORIZON_CAP, places=4)
        self.assertGreater(res_pass["walk_forward_horizons"]["1"], 0.0)

        # 1b) _two_fold_prelim=True defers non-catastrophic uq_h[1]=-0.060 so _selection runs pre_fold!
        prelim = walk_forward_selection(c_uq, s_uq, pre_available=False, _two_fold_prelim=True)
        self.assertTrue(prelim["passed"], prelim)

        # 2) With pre_available=False (true single-fold): STILL blocks uq_h[1]=-0.060 AND reports ACTUAL cap (0.05)!
        res_single = walk_forward_selection(c_uq, s_uq, pre_available=False)
        self.assertFalse(res_single["passed"], res_single)
        self.assertEqual(res_single["reason"], "horizon_loss_above_cap")
        self.assertEqual(res_single["tripped_horizon"], 1)
        self.assertEqual(res_single["tripped_horizon_scope"], "uq")
        self.assertAlmostEqual(res_single["tripped_horizon_cap"], WALK_FORWARD_HORIZON_CAP, places=4)
        self.assertAlmostEqual(res_single["effective_horizon_loss_cap"], WALK_FORWARD_HORIZON_CAP, places=4)
        self.assertGreater(max(res_single["uq_horizon_caps"].values()), res_single["tripped_horizon_cap"])

        # 3) Catastrophic single-fold uq collapse (h=1 drops -0.14 < -2*0.05 = -0.10): blocked BEFORE pre_fold!
        c_uq_cat = _make_block_eval(
            [0.90] * 10,
            stage_name="calibration_uq",
            horizons=horizons,
            horizon_errors={1: [1.04] * 10, 6: [0.65] * 10, 24: [0.65] * 10},
        )
        res_cat = walk_forward_selection(
            c_uq_cat, s_uq, candidate_pre=c_pre_rescue, start_pre=s_pre, pre_available=True
        )
        self.assertFalse(res_cat["passed"], res_cat)
        self.assertEqual(res_cat["reason"], "horizon_loss_above_cap")
        self.assertEqual(res_cat["tripped_horizon"], 1)
        self.assertEqual(res_cat["tripped_horizon_scope"], "uq_catastrophic")
        self.assertAlmostEqual(res_cat["tripped_horizon_cap"], 2.0 * WALK_FORWARD_HORIZON_CAP, places=4)

        # 4) Genuine two-fold wf_h collapse (uq_h[1]=-0.060 AND pre_h[1]=-0.060 -> wf_h[1]=-0.060 < -0.050):
        #    Blocked at wf_h AND reports h=1's actual cap (0.050), NOT max(wf_h_caps)!
        c_pre_bad_h1 = _make_block_eval(
            [0.90] * 10,
            stage_name="calibration_pre",
            horizons=horizons,
            horizon_errors={1: [0.96] * 10, 6: h6_uq, 24: h24_uq},
        )
        res_wf_bad = walk_forward_selection(c_uq, s_uq, candidate_pre=c_pre_bad_h1, start_pre=s_pre, pre_available=True)
        self.assertFalse(res_wf_bad["passed"], res_wf_bad)
        self.assertEqual(res_wf_bad["reason"], "horizon_loss_above_cap")
        self.assertEqual(res_wf_bad["tripped_horizon"], 1)
        self.assertEqual(res_wf_bad["tripped_horizon_scope"], "walk_forward")
        self.assertAlmostEqual(res_wf_bad["tripped_horizon_cap"], WALK_FORWARD_HORIZON_CAP, places=4)
        self.assertAlmostEqual(res_wf_bad["effective_horizon_loss_cap"], WALK_FORWARD_HORIZON_CAP, places=4)
        self.assertGreater(max(res_wf_bad["wf_horizon_caps"].values()), res_wf_bad["tripped_horizon_cap"])

        # 4b) V28 strong-template guard (start=0.20 >= 0.15): tightens uq/wf horizon cap to 0.03!
        s_uq_20 = _make_block_eval([0.80] * 10, stage_name="calibration_uq", horizons=horizons)
        s_pre_20 = _make_block_eval([0.80] * 10, stage_name="calibration_pre", horizons=horizons)
        c_uq_20 = _make_block_eval(
            [0.80] * 10, stage_name="calibration_uq", horizons=horizons,
            horizon_errors={1: [0.845] * 10, 6: [0.65] * 10, 24: [0.65] * 10},
        )
        c_pre_20 = _make_block_eval(
            [0.80] * 10, stage_name="calibration_pre", horizons=horizons,
            horizon_errors={1: [0.845] * 10, 6: [0.65] * 10, 24: [0.65] * 10},
        )
        res_20 = walk_forward_selection(
            c_uq_20, s_uq_20, candidate_pre=c_pre_20, start_pre=s_pre_20, pre_available=True
        )
        self.assertFalse(res_20["passed"], res_20)
        self.assertEqual(res_20["reason"], "horizon_loss_above_cap")
        self.assertAlmostEqual(res_20["uq_horizon_caps"]["1"], 0.03, places=4)
        self.assertAlmostEqual(res_20["wf_horizon_caps"]["1"], 0.03, places=4)

        # 5) End-to-end EpisodeTools.submit() verdict prints actual tripped horizon h=1 and its cap 0.05!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub_dir = root / "work" / "submission"
            sub_dir.mkdir(parents=True)
            (sub_dir / "predictor.py").write_text("# h1 collapse\n", encoding="utf-8")
            bench = synthetic_bench(frame=synthetic_frame(days=30))
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=None,
                limits=Limits(),
                deadline=clock.now() + 1800.0,
                usage=dict,
                event=lambda *_: None,
                start={
                    "digest": "start_s",
                    "healthy": True,
                    "local": {"score": s_uq.score()},
                    "evaluation": s_uq,
                    "pre_evaluation": s_pre,
                },
                selection_policy=WALK_FORWARD_SELECTION,
            )
            uq_rep = {
                "status": "ok", "origins": 80, "coverage": 1.0, "score": c_uq.score(),
                "interval": [0.0, 0.5], "cells": [], "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "",
            }
            pre_rep = {
                "status": "ok", "origins": 80, "coverage": 1.0, "score": c_pre_bad_h1.score(),
                "interval": [0.0, 0.5], "cells": [], "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "",
            }
            with (
                patch("ecogym.episodes.tools.calibration_pre_stage", return_value=((0, 80), s_pre.stage)),
                patch.object(
                    tools, "_judge_stage", side_effect=[(uq_rep, c_uq, False), (pre_rep, c_pre_bad_h1, False)]
                ),
            ):
                sub = tools.submit("test h1 cap reporting")
            self.assertFalse(sub["replaces_start"])
            self.assertEqual(sub["local_selection"]["reason"], "horizon_loss_above_cap")
            self.assertIn("h=1", sub["verdict"])
            self.assertIn("0.05", sub["verdict"])

    def test_negative_start_bounded_pre_floor_relaxation_replay_ep_decc(self) -> None:
        """Run #2 ep:decc17a22581 replay: start=-0.0564, pre_start=-0.0759, cand=+0.0309, pre=-0.1253 (-0.0494)."""
        s_uq = _make_block_eval([1.0564] * 10, stage_name="calibration_uq")
        s_pre = _make_block_eval([1.0759] * 10, stage_name="calibration_pre")
        c_uq = _make_block_eval([0.9691] * 10, stage_name="calibration_uq")  # +0.0309 (> 0.0, uq_delta=+0.0873)
        c_pre = _make_block_eval([1.1253] * 10, stage_name="calibration_pre")  # -0.1253 (pre_delta=-0.0494)
        probes_ok = {"status": "ok", "evaluated": 5, "passed": 4, "pass_rate": 0.80, "all_passed": False}
        probes_bad = {"status": "ok", "evaluated": 5, "passed": 1, "pass_rate": 0.20, "all_passed": False}

        # 1) Beats naive (>0), passing wf_delta (+0.01895), passing probes (80%), pre_delta=-0.0494 -> PASSES
        #    under V30's unified naive_start composite regime!
        res = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre,
            start_pre=s_pre,
            candidate_probes=probes_ok,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertTrue(res["passed"], res)
        self.assertEqual(res.get("pre_regime"), "naive_start", res)
        self.assertTrue(res.get("naive_start_composite_relaxed"), res)
        self.assertAlmostEqual(res["effective_pre_floor"], NAIVE_START_PRE_CATASTROPHIC_FLOOR, places=6)

        # 2) Failing probes -> BLOCKED!
        res_bad_p = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre,
            start_pre=s_pre,
            candidate_probes=probes_bad,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_bad_p["passed"], res_bad_p)
        self.assertEqual(res_bad_p["reason"], "pre_fold_regression")

        # 3) On negative/naive starts with passing probes, V27 baseline-aware composite floor allows
        #    mild pre dip (-0.064) when composite (0.75*uq + 0.25*pre >= 0), while STILL blocking
        #    negative-composite / catastrophic pre_fold regression (e.g., pre_delta ~ -0.35 -> composite < 0)!
        c_pre_mild_comp = _make_block_eval([1.1559] * 10, stage_name="calibration_pre")
        res_mild_comp = walk_forward_selection(
            c_uq, s_uq, candidate_pre=c_pre_mild_comp, start_pre=s_pre, candidate_probes=probes_ok
        )
        self.assertTrue(res_mild_comp["passed"], res_mild_comp)
        self.assertTrue(res_mild_comp.get("naive_start_composite_relaxed"), res_mild_comp)

        c_pre_cat = _make_block_eval([1.65] * 10, stage_name="calibration_pre")
        res_cat = walk_forward_selection(
            c_uq, s_uq, candidate_pre=c_pre_cat, start_pre=s_pre, candidate_probes=probes_ok
        )
        self.assertFalse(res_cat["passed"], res_cat)
        self.assertEqual(res_cat["reason"], "pre_fold_regression")

        # 4) Candidate still negative (<= 0.0, fails to beat naive) -> STILL BLOCKED!
        c_uq_still_neg = _make_block_eval([1.005] * 10, stage_name="calibration_uq")  # score=-0.005
        c_pre_mild = _make_block_eval([1.110] * 10, stage_name="calibration_pre")
        res_neg = walk_forward_selection(
            c_uq_still_neg, s_uq, candidate_pre=c_pre_mild, start_pre=s_pre, candidate_probes=probes_ok
        )
        self.assertFalse(res_neg["passed"], res_neg)
        self.assertEqual(res_neg["reason"], "pre_fold_regression")

    def test_pre_asymmetry_bounded_pre_floor_relaxation_replay_ep_86cc(self) -> None:
        """Run #1 ep:86cc67de9e25 replay: start=0.126, pre_start=0.232 (+0.106 gap), uq=+0.0525, pre=-0.0158."""
        s_uq = _make_block_eval([0.874] * 10, stage_name="calibration_uq")
        s_pre = _make_block_eval([0.768] * 10, stage_name="calibration_pre")
        c_uq = _make_block_eval([0.804] * 10, stage_name="calibration_uq")  # +0.070 uq gain
        c_pre = _make_block_eval([0.7838] * 10, stage_name="calibration_pre")  # -0.0158 pre dip
        probes_ok = {"status": "ok", "evaluated": 8, "passed": 8, "pass_rate": 1.0, "all_passed": True}
        probes_bad = {"status": "ok", "evaluated": 8, "passed": 2, "pass_rate": 0.25, "all_passed": False}

        # 1) V30 collapsed 8 overlapping pre_floor mutations into 3 disjoint regimes (probe_repair / naive_start /
        #    standard) and deleted the ad-hoc pre_asymmetry_relaxed override: positive standard starts enforce
        #    the clean SE-based base_pre_floor (0.0 on zero-variance blocks), blocking pre_delta=-0.0158 while
        #    passing non-regressing pre_delta >= 0.0!
        res = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre,
            start_pre=s_pre,
            candidate_probes=probes_ok,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res["passed"], res)
        self.assertEqual(res.get("pre_regime"), "standard", res)
        self.assertEqual(res["reason"], "pre_fold_regression")
        self.assertAlmostEqual(res["effective_pre_floor"], 0.0, places=6)

        c_pre_ok = _make_block_eval([0.768] * 10, stage_name="calibration_pre")
        res_ok = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre_ok,
            start_pre=s_pre,
            candidate_probes=probes_ok,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertTrue(res_ok["passed"], res_ok)
        self.assertEqual(res_ok.get("pre_regime"), "standard", res_ok)

        # 2) Failing probes -> BLOCKED!
        res_bad_p = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre,
            start_pre=s_pre,
            candidate_probes=probes_bad,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_bad_p["passed"], res_bad_p)
        self.assertEqual(res_bad_p["reason"], "pre_fold_regression")

        # 3) Catastrophic pre_fold regression (-0.04 < -0.025) -> STILL BLOCKED!
        c_pre_cat = _make_block_eval([0.808] * 10, stage_name="calibration_pre")
        res_cat = walk_forward_selection(
            c_uq, s_uq, candidate_pre=c_pre_cat, start_pre=s_pre, candidate_probes=probes_ok
        )
        self.assertFalse(res_cat["passed"], res_cat)
        self.assertEqual(res_cat["reason"], "pre_fold_regression")

        # 4) wf_delta < 2 * eff_wf_margin -> STILL BLOCKED!
        c_uq_small = _make_block_eval([0.834] * 10, stage_name="calibration_uq")  # +0.040 -> wf_delta=+0.012 < 2*0.015
        res_small = walk_forward_selection(
            c_uq_small, s_uq, candidate_pre=c_pre, start_pre=s_pre, candidate_probes=probes_ok
        )
        self.assertFalse(res_small["passed"], res_small)
        self.assertEqual(res_small["reason"], "pre_fold_regression")

        # 5) Symmetric start (gap=0.02 < 0.05) -> STILL BLOCKED!
        s_pre_sym = _make_block_eval([0.854] * 10, stage_name="calibration_pre")
        c_pre_sym = _make_block_eval([0.8698] * 10, stage_name="calibration_pre")
        res_sym = walk_forward_selection(
            c_uq, s_uq, candidate_pre=c_pre_sym, start_pre=s_pre_sym, candidate_probes=probes_ok
        )
        self.assertFalse(res_sym["passed"], res_sym)
        self.assertEqual(res_sym["reason"], "pre_fold_regression")

    def test_strong_start_probe_fix_unblock_replay_ep_348e_direct_and_end_to_end(self) -> None:
        """Run #2 ep:348efe6e8c8f replay: strong start 0.268, probes 75% -> 100%, wf_delta=+0.0027 < 0.005."""
        s_uq = _make_block_eval([0.732] * 10, stage_name="calibration_uq")
        s_pre = _make_block_eval([0.732] * 10, stage_name="calibration_pre")
        c_uq = _make_block_eval([0.7266] * 10, stage_name="calibration_uq")  # +0.0054 uq gain
        c_pre = _make_block_eval([0.732] * 10, stage_name="calibration_pre")  # 0.0 pre delta -> wf_delta = +0.0027
        start_probes = {"status": "ok", "evaluated": 16, "passed": 12, "pass_rate": 0.75, "all_passed": False}
        cand_probes_100 = {"status": "ok", "evaluated": 16, "passed": 16, "pass_rate": 1.00, "all_passed": True}
        cand_probes_80 = {"status": "ok", "evaluated": 16, "passed": 13, "pass_rate": 0.8125, "all_passed": False}

        # 1) Strong start + wf_delta=+0.0027 > 0 + probe_gain=+0.25 >= 0.10 -> UNBLOCKED & PASSES!
        res = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre,
            start_pre=s_pre,
            candidate_probes=cand_probes_100,
            start_probes=start_probes,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertTrue(res["passed"], res)
        self.assertTrue(res.get("probe_fix_unblocked"), res)
        self.assertAlmostEqual(res.get("probe_gain", 0.0), 0.25, places=4)
        self.assertGreater(res["walk_forward_delta"], 0.0)
        self.assertLess(res["walk_forward_delta"], 0.005)

        # 2) Small uq_delta (+0.0025 < eff_margin) + positive pre_delta (+0.0015) -> wf_delta=+0.0020 > 0 -> PASSES!
        c_uq_small = _make_block_eval([0.7295] * 10, stage_name="calibration_uq")
        c_pre_pos = _make_block_eval([0.7305] * 10, stage_name="calibration_pre")
        res_small_uq = walk_forward_selection(
            c_uq_small,
            s_uq,
            candidate_pre=c_pre_pos,
            start_pre=s_pre,
            candidate_probes=cand_probes_100,
            start_probes=start_probes,
            require_probes=True,
        )
        self.assertTrue(res_small_uq["passed"], res_small_uq)
        self.assertTrue(res_small_uq.get("probe_fix_unblocked"), res_small_uq)

        # 3) Probe gain < +0.10 (75% -> 81.25%, +0.0625) -> STILL BLOCKED!
        res_small_gain = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre,
            start_pre=s_pre,
            candidate_probes=cand_probes_80,
            start_probes=start_probes,
            require_probes=True,
        )
        self.assertFalse(res_small_gain["passed"], res_small_gain)
        self.assertIn(res_small_gain["reason"], ("overall_gain_below_margin", "walk_forward_gain_below_margin"))

        # 4) Zero or negative wf_delta <= 0 even with +0.25 probe gain -> STILL BLOCKED!
        c_uq_zero = _make_block_eval([0.732] * 10, stage_name="calibration_uq")
        res_zero_wf = walk_forward_selection(
            c_uq_zero,
            s_uq,
            candidate_pre=c_pre,
            start_pre=s_pre,
            candidate_probes=cand_probes_100,
            start_probes=start_probes,
            require_probes=True,
        )
        self.assertFalse(res_zero_wf["passed"], res_zero_wf)
        self.assertEqual(res_zero_wf["reason"], "walk_forward_gain_below_margin")

        # 5) Weak start (0.02 <= 0.05) -> does NOT trigger strong-start probe-fix unblock!
        s_uq_weak = _make_block_eval([0.98] * 10, stage_name="calibration_uq")
        s_pre_weak = _make_block_eval([0.98] * 10, stage_name="calibration_pre")
        c_uq_weak = _make_block_eval([0.975] * 10, stage_name="calibration_uq")
        c_pre_weak = _make_block_eval([0.98] * 10, stage_name="calibration_pre")
        res_weak = walk_forward_selection(
            c_uq_weak,
            s_uq_weak,
            candidate_pre=c_pre_weak,
            start_pre=s_pre_weak,
            candidate_probes=cand_probes_100,
            start_probes=start_probes,
            require_probes=True,
        )
        self.assertFalse(res_weak["passed"], res_weak)

        # 6) End-to-end EpisodeTools._selection() forwards cached start_probes & unblocks prelim + full WF!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench(frame=synthetic_frame(days=30))
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=None,
                limits=Limits(),
                deadline=clock.now() + 1800.0,
                usage=dict,
                event=lambda *_: None,
                start={
                    "digest": "start_g1a",
                    "healthy": True,
                    "local": {"score": s_uq.score()},
                    "evaluation": s_uq,
                    "pre_evaluation": s_pre,
                    "probes": start_probes,
                },
                selection_policy=WALK_FORWARD_SELECTION,
                require_probes=True,
                min_probe_pass_rate=0.70,
            )
            tools._local_probe_cache["cand_fix"] = cand_probes_100
            uq_rep = {"status": "ok", "origins": 80, "coverage": 1.0, "score": c_uq_small.score()}
            pre_rep = {"status": "ok", "origins": 80, "coverage": 1.0, "score": c_pre_pos.score()}
            with (
                patch("ecogym.episodes.tools.calibration_pre_stage", return_value=((0, 80), s_pre.stage)),
                patch.object(tools, "_judge_stage", return_value=(pre_rep, c_pre_pos, False)),
            ):
                accepted, sel = tools._selection(
                    uq_rep, c_uq_small, uq_rep, program=root / "p", digest="cand_fix", unique_evals=1
                )
            self.assertTrue(accepted)
            self.assertTrue(sel["passed"], sel)
            self.assertTrue(sel.get("probe_fix_unblocked"), sel)
            self.assertGreaterEqual(sel.get("probe_gain", 0.0), PROBE_FIX_MIN_GAIN)


if __name__ == "__main__":
    unittest.main()
