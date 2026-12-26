"""V34 Cluster 1 — Microcosm @2 Split Integrity & Counterfactual Probe Physics Tests.

Covers:
1. Microcosm ``B1_POOLED`` & ``B2_POOLED`` calibration split integrity (``control_loader.py``,
   ``block1_control_v2.toml``, ``block2_control_v2.toml``):
   - Strict pairwise community disjointness across ``calibration_fit``, ``calibration_uq``,
     ``model_selection``, ``holdout`` (``OOD_B``), and ``sealed`` (``validation`` + ``final_test``).
   - Zero physical ``(block, env_id, community)`` well overlap across train/holdout/sealed.
   - ``>= 2`` distinct positive ``inoc_frac`` values (wide spread ``>= 0.25``) per target species
     across ``calibration_fit`` (eliminating ``I(y0 > 0) == inoc`` collinearity).
   - ``B2_POOLED`` ``calibration_fit`` white-light ``ND={0, 9}`` endpoint coverage and negative
     empirical multivariate OLS partial slope for ``nd_filter_level -> log_chlre``.
   - Local-to-hidden Ridge generalization without split inversion and 100% expert probe pass.
   - Synthetic fallback check for ``_pooled_trajectories_v2`` disjointness enforcement.
2. Multiplicative dilution zero-state probe physics (``probes.py``, ``block1_control_v2.toml``,
   ``block2_control_v2.toml``):
   - Physically exact saturating dilution ``log10(1 + (10^y - 1) / 25)`` passes on 45% ``y0 == 0``
     stages (and on real ``microcosm.b1.control@2`` ``dilution_to_gollo``).
   - Rejects models predicting ``dy > 0`` at ``y0 == 0`` (``zero_floor_violation``), passive
     ``dy == 0`` models, active-underperforming models coasting on zero-floor origins, and
     anti-cheat models collapsing all ``y_base`` to the zero floor.
   - Preserves full backward compatibility for probes without ``zero_floor_origin_col``.
3. Sparse-past ``past_missing_share`` probe diagnostics (``probes.py``):
   - Emits accurate overall and per-horizon ``past_missing_share`` across dense, sparse, and
     paired-vintage probes.
   - Emits concise ``diagnostic_hint`` when ``past_missing_share >= 0.25`` on failed, skipped,
     or marginal probes, while omitting it on clean passes or dense-past failures.
"""

from __future__ import annotations

import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ecogym.data.catalog import dataset_spec, load_frame
from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.domains import load_domains
from ecogym.domains.microcosm import control_loader as cl
from ecogym.domains.microcosm.loader import (
    ACTIVE_DAYS,
    _read_communities,
    _read_environments,
    _read_observations,
)
from ecogym.episodes.judge import calibration_pre_stage
from ecogym.evaluation.harness import Bench, Evaluation
from ecogym.evaluation.probes import run_counterfactual_probe
from ecogym.evaluation.suite import summarize_diagnostics
from ecogym.protocol.baselines import BaselineProfile
from ecogym.protocol.origins import eligible
from ecogym.protocol.partitions import STAGES
from ecogym.protocol.views import Origins
from ecogym.solvers.base import Genome, SolverContext
from ecogym.task.spec import GateSpec, ProtocolSpec, Target, TaskSpec, task_spec
from ecogym.task.suite import check_suite, suite_spec

load_domains()

_MICROCOSM_DATA_DIR = Path(cl.__file__).resolve().parent / "data"


def _has_real_microcosm_data() -> bool:
    return all(
        (_MICROCOSM_DATA_DIR / fname).is_file()
        for fname in ("initial_community.csv", "initial_environment.csv", "block1_data.csv", "block2_data.csv")
    )


def _make_synthetic_probe_stage(
    *,
    y0_vals: np.ndarray,
    inoc_vals: np.ndarray,
    dil_vals: np.ndarray,
    past_x_vals: np.ndarray | None = None,
    fut_x_vals: np.ndarray | None = None,
    probe_spec: dict,
    future_pairings: dict[str, str] | None = None,
    horizons: tuple[int, ...] = (1, 2, 3),
) -> tuple[Origins, SolverContext]:
    """Build a minimal deterministic single-episode ``Origins`` + ``SolverContext`` for probe tests."""

    n = int(y0_vals.size)
    max_h = max(horizons)
    total = n + max_h
    times = np.arange(10_000, 10_000 + total, dtype=np.int64)

    y_arr = np.zeros(total, dtype=np.float64)
    y_arr[:n] = y0_vals
    inoc_arr = np.zeros(total, dtype=np.float64)
    inoc_arr[:n] = inoc_vals
    dil_arr = np.zeros(total, dtype=np.float64)
    dil_arr[: dil_vals.size] = dil_vals

    cols: dict[str, np.ndarray] = {
        "log_gollo": y_arr,
        "inoc_gollo_frac": inoc_arr,
        "dilution_event": dil_arr,
    }
    specs: dict[str, ColumnSpec] = {
        "log_gollo": ColumnSpec("log_gollo", "population", "log10_count", required=True),
        "inoc_gollo_frac": ColumnSpec("inoc_gollo_frac", "community", "fraction", required=True),
        "dilution_event": ColumnSpec("dilution_event", "action", "flag", required=True),
    }

    vintages = None
    vintage_specs = None
    if past_x_vals is not None:
        x_arr = np.full(total, np.nan, dtype=np.float64)
        x_arr[: past_x_vals.size] = past_x_vals
        cols["heating_setpoint"] = x_arr
        specs["heating_setpoint"] = ColumnSpec("heating_setpoint", "action", "degC", required=False)
    if fut_x_vals is not None:
        # 3D vintage column for testing future_pairings resolution.
        v_mat = np.full((total, max_h), np.nan, dtype=np.float64)
        for h in range(1, max_h + 1):
            v_mat[: fut_x_vals.size, h - 1] = fut_x_vals
        vintages = {"A": {"nwp_heating": v_mat}}
        vintage_specs = {
            "nwp_heating": ColumnSpec("nwp_heating", "action", "degC", max_horizon=max_h, required=False)
        }

    frame = Frame.build(
        "syn_v34_probe",
        "1d",
        [("A", times, cols)],
        specs,
        vintages=vintages,
        vintage_specs=vintage_specs,
    )
    mask = np.ones(total, dtype=bool)
    origins = Origins(
        frame,
        np.arange(n, dtype=np.int64),
        stage="model_selection",
        history=mask,
        labels=mask,
        future_region=mask,
        known_future_roles=("action",),
        target_names=("log_gollo",),
    )
    task = TaskSpec(
        id="syn.v34.probe@1",
        title="Synthetic V34 Probe",
        dataset="syn_v34_probe",
        episodes=("A",),
        targets=(Target("log_gollo", 1.0, lo=0.0, hi=8.0),),
        horizons=horizons,
        history_steps=2,
        history_scope="partition",
        exogenous_roles=("action", "community"),
        fill_age={"action": 0, "community": 0},
        min_coverage=0.0,
        block_steps=5,
        season_steps=1,
        periods=(),
        baselines=("persistence",),
        tie_tolerance=1e-12,
        protocol=ProtocolSpec(),
        gates=GateSpec(),
        known_future_roles=("action",),
        future_pairings=dict(future_pairings or {}),
        probes=(probe_spec,),
    )
    ctx = SolverContext(
        task=task,
        baselines=BaselineProfile(
            kinds={f"log_gollo@{h}": "persistence" for h in horizons},
            evidence={},
            digest="syn-v34",
        ),
    )
    return origins, ctx


class TestV34MicrocosmSplitIntegrity(unittest.TestCase):
    """Verify strictly disjoint communities, inoc_frac richness, and ND endpoint coverage on @2."""

    def test_pooled_trajectories_v2_rejects_overlapping_communities_synthetic(self) -> None:
        # Pure synthetic check independent of bundled CSV availability.
        with self.assertRaisesRegex(ValueError, "community-disjoint"):
            cl._pooled_trajectories_v2(
                fit_assignments=((1, (1, 2)), (12, (3, 4))),
                uq_assignments=((1, (3, 4)), (19, (1, 2))),
                ms_assignments=((9, (1, 2, 3, 4)),),
                sealed_communities=(5, 11),
                all_envs=(1, 2, 3, 4),
            )
        with self.assertRaisesRegex(ValueError, "community-disjoint"):
            cl._pooled_trajectories_v2(
                fit_assignments=((1, (1, 2)), (12, (3, 4))),
                uq_assignments=((2, (1, 2)), (19, (3, 4))),
                ms_assignments=((5, (1, 2, 3, 4)),),
                sealed_communities=(5, 11),
                all_envs=(1, 2, 3, 4),
            )
        ok_pairs = cl._pooled_trajectories_v2(
            fit_assignments=((1, (1, 2)), (12, (3, 4))),
            uq_assignments=((2, (1, 2)), (19, (3, 4))),
            ms_assignments=((9, (1, 2, 3, 4)),),
            sealed_communities=(5, 11),
            all_envs=(1, 2, 3, 4),
        )
        self.assertEqual(len(ok_pairs), 4 + 4 + 4 + 8)
        self.assertEqual(len(set(ok_pairs)), len(ok_pairs))

    def test_v2_pooled_and_holdout_strictly_community_disjoint_and_wide_inoc_frac(self) -> None:
        # Check community disjointness across ALL 5 stages + holdout for BOTH B1 and B2!
        for ds_id, pooled_ep, holdout_ep, sealed_comms, active_sp in (
            (
                "microcosm_algae_b1_2026_v2_disjoint",
                "B1_POOLED",
                "B1_OOD_B",
                set(cl.B1_SEALED_COMMUNITIES),
                (1, 2, 3, 4, 5),
            ),
            (
                "microcosm_algae_b2_2026_v2_disjoint",
                "B2_POOLED",
                "B2_OOD_B",
                set(cl.B2_SEALED_COMMUNITIES),
                (1, 2, 4, 5),
            ),
        ):
            with self.subTest(dataset=ds_id):
                p_stages = cl.microcosm_episode_stage_wells(ds_id, pooled_ep)
                h_stages = cl.microcosm_episode_stage_wells(ds_id, holdout_ep)
                self.assertIsNotNone(p_stages)
                self.assertIsNotNone(h_stages)
                assert p_stages is not None and h_stages is not None

                fit_c = {c for (_b, _e, c) in p_stages["calibration_fit"]}
                uq_c = {c for (_b, _e, c) in p_stages["calibration_uq"]}
                ms_c = {c for (_b, _e, c) in p_stages["model_selection"]}
                val_c = {c for (_b, _e, c) in p_stages["validation"]}
                ft_c = {c for (_b, _e, c) in p_stages["final_test"]}
                ho_c = {
                    c
                    for st in ("calibration_fit", "calibration_uq", "model_selection")
                    for (_b, _e, c) in h_stages[st]
                }

                # Strictly pairwise community-disjoint across fit, uq, ms, holdout, validation, final_test!
                groups = [fit_c, uq_c, ms_c, ho_c, val_c, ft_c]
                for i in range(len(groups)):
                    self.assertTrue(groups[i], f"stage group {i} is empty")
                    for j in range(i + 1, len(groups)):
                        self.assertEqual(
                            groups[i] & groups[j],
                            set(),
                            f"{ds_id}: community leakage between group {i} ({groups[i]}) and group {j} ({groups[j]})",
                        )
                self.assertEqual(val_c | ft_c, sealed_comms)

                # Verify >= 2 distinct positive inoc_frac values (wide spread >= 0.25) + 0.0 per species in fit!
                if _has_real_microcosm_data():
                    comms = _read_communities(_MICROCOSM_DATA_DIR / "initial_community.csv")
                    for sp in active_sp:
                        pos_fracs = sorted({comms[c][sp] / 2000.0 for c in fit_c if comms[c][sp] > 0.0})
                        self.assertGreaterEqual(
                            len(pos_fracs),
                            2,
                            f"{pooled_ep} S{sp}: needs >=2 distinct positive inoc_frac in fit, got {pos_fracs}",
                        )
                        self.assertGreaterEqual(
                            max(pos_fracs) - min(pos_fracs),
                            0.25 - 1e-9,
                            f"{pooled_ep} S{sp}: inoc_frac spread too narrow ({pos_fracs})",
                        )
                        # Every stage has BOTH inoculated and uninoculated communities for every species.
                        for st_name, st_comms in (("fit", fit_c), ("uq", uq_c), ("ms", ms_c)):
                            self.assertTrue(
                                any(comms[c][sp] > 0.0 for c in st_comms),
                                f"{pooled_ep} {st_name} missing inoculated S{sp}",
                            )
                            self.assertTrue(
                                any(comms[c][sp] == 0.0 for c in st_comms),
                                f"{pooled_ep} {st_name} missing uninoculated S{sp}",
                            )

        # Suite-level physical well isolation still has zero violations.
        for sid in ("microcosm.control.world_model@2", "ecology.control.cross_domain@2"):
            suite = suite_spec(sid)
            check_suite(suite)
            self.assertEqual(cl.check_microcosm_suite_physical_isolation(suite.train, suite.holdout, suite_id=sid), [])

    def test_b2_pooled_fit_spans_nd_endpoints_with_negative_ols_slope_and_no_ridge_collapse(self) -> None:
        if not _has_real_microcosm_data():
            self.skipTest("bundled microcosm CSV files absent")

        comms = _read_communities(_MICROCOSM_DATA_DIR / "initial_community.csv")
        envs = _read_environments(_MICROCOSM_DATA_DIR / "initial_environment.csv")
        obs_b2 = _read_observations(_MICROCOSM_DATA_DIR / "block2_data.csv", (1, 2, 4, 5), frozenset({3}))

        b2_stages = cl.microcosm_episode_stage_wells("microcosm_algae_b2_2026_v2_disjoint", "B2_POOLED")
        assert b2_stages is not None
        fit_wells = b2_stages["calibration_fit"]

        # 1) B2_POOLED calibration_fit white-light wells for log_chlre (S2) span ND={0, 9} endpoints!
        chlre_white_nds = {
            envs[(2, e)]["light_filter"].strip().lower()
            for (_b, e, c) in fit_wells
            if comms[c][2] > 0.0 and envs[(2, e)]["light_color"].strip() == "白光"
        }
        self.assertIn("none", chlre_white_nds, f"B2_POOLED fit missing ND=0 endpoint for log_chlre: {chlre_white_nds}")
        self.assertIn("9nd", chlre_white_nds, f"B2_POOLED fit missing ND=9 endpoint for log_chlre: {chlre_white_nds}")

        # 2) Empirical multivariate OLS partial slope of nd_filter_level -> dy(log_chlre) is strictly negative!
        nd_map = {"none": 0.0, "3nd": 3.0, "6nd": 6.0, "9nd": 9.0}
        rows = []
        for _b, e, c in sorted(fit_wells):
            if comms[c][2] <= 0.0:
                continue
            er = envs[(2, e)]
            nd = nd_map[er["light_filter"].strip().lower()]
            n_pct = float(er["nitrogen_wc_percent"])
            p_pct = float(er["phosphorus_wc_percent"])
            col = er["light_color"].strip()
            lw, lr, lb = (1.0 if col == "白光" else 0.0), (1.0 if col == "红" else 0.0), (1.0 if col == "蓝" else 0.0)
            inoc_sp = [s for s in (1, 2, 4, 5) if comms[c][s] > 0.0]
            for day in range(1, 12):
                s0 = obs_b2.get((e, c, day), {})
                s1 = obs_b2.get((e, c, day + 1), {})
                if all(s0.get(s, (0.0, 0))[1] == 0 for s in inoc_sp) or all(
                    s1.get(s, (0.0, 0))[1] == 0 for s in inoc_sp
                ):
                    continue
                y0 = math.log10(1.0 + max(0.0, s0.get(2, (0.0, 0))[0]))
                y1 = math.log10(1.0 + max(0.0, s1.get(2, (0.0, 0))[0]))
                rows.append((y1 - y0, y0, 1.0 if day == 6 else 0.0, nd, n_pct, p_pct, lr, lb, lw, float(day)))
        arr = np.asarray(rows, dtype=np.float64)
        X = np.column_stack([np.ones(arr.shape[0]), arr[:, 1:]])
        beta = np.linalg.lstsq(X, arr[:, 0], rcond=None)[0]
        self.assertLess(float(beta[3]), 0.0, f"B2_POOLED fit OLS slope(nd->dy_chlre) flipped positive: {beta[3]}")

        # 3) Real-frame verification across ALL 6 @2 tasks: zero split wells, pre_stage, expert > past_only,
        #    100% probes passing (0 skipped) on BOTH calibration_uq and model_selection, and Ridge non-collapse!
        with tempfile.TemporaryDirectory() as tmp_cache, patch.dict(os.environ, {"ECOGYM_CACHE_DIR": tmp_cache}):
            suite = suite_spec("microcosm.control.world_model@2")
            for ref in (*suite.train, *suite.holdout):
                with self.subTest(task=ref):
                    card = task_spec(ref)
                    frame = load_frame(dataset_spec(card.dataset), cache=True)
                    bench = Bench(card, frame, optimization=list(card.episodes))
                    ep = card.episodes[0]
                    expected_counts = (
                        (12, 8, 20, 32, 24)
                        if card.dataset == "microcosm_algae_b1_2026_v2_disjoint"
                        else (24, 16, 40, 64, 48)
                    )
                    for st_name, exp_w in zip(STAGES, expected_counts, strict=True):
                        n_rows = int(bench.partitions.rows[st_name][ep])
                        self.assertEqual(n_rows % ACTIVE_DAYS, 0, f"{ref} {st_name} split a well")
                        self.assertEqual(n_rows // ACTIVE_DAYS, exp_w, f"{ref} {st_name} well count mismatch")

                    self.assertIsNotNone(calibration_pre_stage(bench))
                    ev_uq = bench.evaluate(bench.preset("expert"), "calibration_uq")
                    ev_ms = bench.evaluate(bench.preset("expert"), "model_selection")
                    ev_past = bench.evaluate(bench.preset("past_only_expert"), "model_selection")
                    self.assertGreater(ev_uq.score(), 0.05)
                    self.assertGreater(ev_ms.score(), ev_past.score() + 0.05)

                    diag = summarize_diagnostics(bench.evaluate_diagnostics(ev_ms))
                    assert diag is not None
                    self.assertTrue(diag["passed"], diag)

                    for st_name in ("calibration_uq", "model_selection"):
                        probes = bench.run_counterfactual_probe(bench.preset("expert"), st_name, sample_size=64)
                        self.assertEqual(probes["summary"]["skipped"], 0, f"{ref} {st_name}: {probes['summary']}")
                        self.assertTrue(probes["summary"]["all_passed"], f"{ref} {st_name}: {probes['summary']}")

            # Verify Ridge (even WITHOUT filtering inoc<=0 rows!) no longer suffers the -0.13 B2_POOLED cliff!
            b2_card = task_spec("microcosm.b2.control@2")
            b2_frame = load_frame(dataset_spec(b2_card.dataset), cache=True)
            b2_bench = Bench(b2_card, b2_frame, optimization=list(b2_card.episodes))
            for st_name in ("calibration_uq", "model_selection"):
                ev_st = b2_bench.stage(st_name)
                if st_name == "calibration_uq":
                    tr_orig = b2_bench.fit_data
                else:
                    fmask = b2_bench.partitions.mask(b2_frame, "calibration_fit") | b2_bench.partitions.mask(
                        b2_frame, "calibration_uq"
                    )
                    tr_orig = Origins(
                        b2_frame,
                        np.flatnonzero(fmask & b2_frame.present),
                        stage="fit_uq",
                        history=fmask,
                        labels=fmask,
                        future_region=fmask,
                        known_future_roles=b2_card.known_future_roles,
                        target_names=b2_card.target_names,
                        strata_column=b2_card.strata_column,
                    )
                tr_orig = tr_orig.take(eligible(tr_orig, b2_card))
                ev_orig = ev_st.origins
                preds = np.zeros_like(ev_st.observed)
                for ci, cell in enumerate(ev_st.cells):
                    icol = f"inoc_{cell.target.removeprefix('log_')}_frac"
                    y0_tr = tr_orig.past(cell.target, 0)
                    inoc_tr = tr_orig.past(icol, 0)
                    cdil_tr = sum(
                        np.nan_to_num(tr_orig.future_known("dilution_event", k), nan=0.0)
                        for k in range(1, cell.horizon + 1)
                    )
                    md_tr = (
                        np.log10(
                            1.0 + np.maximum(0.0, (10.0 ** np.clip(y0_tr, 0.0, 12.0) - 1.0) / (25.0 ** cdil_tr))
                        )
                        - y0_tr
                    )
                    X_tr = np.column_stack([y0_tr, y0_tr ** 2, inoc_tr, tr_orig.past("richness", 0), cdil_tr])
                    y_tr = tr_orig.label(cell.target, cell.horizon) - y0_tr - md_tr
                    ok = np.all(np.isfinite(X_tr), axis=1) & np.isfinite(y_tr)
                    X = X_tr[ok]
                    y = y_tr[ok]
                    mu, sd = X.mean(axis=0), X.std(axis=0)
                    keep = sd > 1e-8
                    Z = (X[:, keep] - mu[keep]) / sd[keep]
                    ym = float(y.mean())
                    w = np.linalg.solve(Z.T @ Z + 10.0 * np.eye(Z.shape[1]), Z.T @ (y - ym))

                    y0_ev = ev_orig.past(cell.target, 0)
                    inoc_ev = ev_orig.past(icol, 0)
                    cdil_ev = sum(
                        np.nan_to_num(ev_orig.future_known("dilution_event", k), nan=0.0)
                        for k in range(1, cell.horizon + 1)
                    )
                    md_ev = (
                        np.log10(
                            1.0 + np.maximum(0.0, (10.0 ** np.clip(y0_ev, 0.0, 12.0) - 1.0) / (25.0 ** cdil_ev))
                        )
                        - y0_ev
                    )
                    X_ev = np.column_stack([y0_ev, y0_ev ** 2, inoc_ev, ev_orig.past("richness", 0), cdil_ev])
                    Z_ev = (X_ev[:, keep] - mu[keep]) / sd[keep]
                    pred = y0_ev + md_ev + ym + Z_ev @ w
                    preds[ci] = np.where(inoc_ev <= 0.0, 0.0, np.clip(pred, 0.0, 8.0))

                ridge_ev = Evaluation(
                    Genome("ridge_unfiltered"),
                    ev_st,
                    preds,
                    np.zeros(len(ev_st.cells), dtype=int),
                    raw_predicted=preds,
                )
                self.assertGreater(
                    ridge_ev.score(),
                    0.12,
                    f"B2_POOLED Ridge(all_rows) collapsed on {st_name}: {ridge_ev.score():.4f}",
                )


class TestV34ZeroFloorMultiplicativeDilutionProbes(unittest.TestCase):
    """Verify zero-floor depletion semantics on synthetic and real microcosm dilution probes."""

    def test_v2_toml_cards_wire_zero_floor_origin_col_on_all_dilution_probes(self) -> None:
        for task_id, expected_targets in (
            ("microcosm.b1.control@2", ("log_synwsp", "log_chlre", "log_gollo", "log_scesp", "log_chlvu")),
            ("microcosm.b2.control@2", ("log_synwsp", "log_chlre", "log_scesp", "log_chlvu")),
        ):
            card = task_spec(task_id)
            dil_probes = {p["name"]: p for p in card.probes if p["name"].startswith("dilution_to_")}
            self.assertEqual(len(dil_probes), len(expected_targets))
            for tgt in expected_targets:
                pname = f"dilution_to_{tgt.removeprefix('log_')}"
                self.assertIn(pname, dil_probes)
                self.assertEqual(dil_probes[pname].get("zero_floor_origin_col"), tgt)

    def test_saturating_dilution_passes_and_adversarial_models_fail_with_45pct_zero_origins(self) -> None:
        # 10 uninoculated (inoc == 0) + 40 inoculated origins: 18 at y0 == 0.0 (45%) + 22 at y0 > 0 (55%).
        # Place positive y0 origins at the tail with positive trailing future labels so every active
        # origin has strictly positive exogenous y_true(t+h) > 0 across h=1..3.
        y0_vals = np.concatenate([
            np.zeros(10, dtype=np.float64),
            np.zeros(18, dtype=np.float64),
            np.linspace(1.5, 4.5, 22),
            np.full(3, 4.5, dtype=np.float64),
        ])
        inoc_vals = np.concatenate([np.zeros(10, dtype=np.float64), np.full(43, 0.25)])
        dil_vals = np.zeros(56, dtype=np.float64)

        base_probe = {
            "name": "dilution_to_gollo",
            "column": "dilution_event",
            "delta": 1.0,
            "target": "log_gollo",
            "expected_sign": -1,
            "perturb_mode": "step_1",
            "condition_column": "inoc_gollo_frac",
            "condition_gt": 0.0,
            "min_compliance": 0.85,
            "clip": [0.0, 1.0],
        }
        zf_probe = {**base_probe, "zero_floor_origin_col": "log_gollo"}

        origins_legacy, ctx_legacy = _make_synthetic_probe_stage(
            y0_vals=y0_vals, inoc_vals=inoc_vals, dil_vals=dil_vals, probe_spec=base_probe
        )
        origins_zf, ctx_zf = _make_synthetic_probe_stage(
            y0_vals=y0_vals, inoc_vals=inoc_vals, dil_vals=dil_vals, probe_spec=zf_probe
        )
        # Restrict to first 50 origins (10 uninoculated + 18 zero-origin + 22 positive-origin);
        # rows 50..52 supply positive h=1..3 labels for origins 47..49.
        origins_legacy = origins_legacy.take(np.arange(50, dtype=np.int64))
        origins_zf = origins_zf.take(np.arange(50, dtype=np.int64))

        # 1) Physically exact 25x saturating dilution: y -> log10(1 + (10^y - 1) / 25^cum_dil)
        def _exact_saturating(orig: Origins, ctx: SolverContext) -> dict[str, np.ndarray]:
            y0 = orig.past("log_gollo", 0)
            inoc = orig.past("inoc_gollo_frac", 0)
            out = {}
            for h in ctx.task.horizons:
                cum_d = sum(np.nan_to_num(orig.future_known("dilution_event", k), nan=0.0) for k in range(1, h + 1))
                diluted = np.log10(1.0 + np.maximum(0.0, (10.0 ** np.clip(y0, 0.0, 12.0) - 1.0) / (25.0 ** cum_d)))
                out[f"log_gollo@{h}"] = np.where(inoc <= 0.0, 0.0, diluted)
            return out

        # Without zero_floor_origin_col (backward-compatible legacy mode): capped at 22/40 = 55% < 85% -> FAILS!
        rep_legacy = run_counterfactual_probe(_exact_saturating, origins_legacy, ctx_legacy, sample_size=None)
        self.assertFalse(rep_legacy["summary"]["all_passed"])
        self.assertAlmostEqual(rep_legacy["probes"][0]["compliance_rate"], 22.0 / 40.0, places=6)
        self.assertNotIn("zero_floor_violations", rep_legacy["probes"][0])

        # With zero_floor_origin_col: active 22/22 = 100% >= 85% AND zero-floor 18/18 = 100% -> PASSES!
        rep_zf = run_counterfactual_probe(_exact_saturating, origins_zf, ctx_zf, sample_size=None)
        self.assertTrue(rep_zf["summary"]["all_passed"], rep_zf)
        p_ok = rep_zf["probes"][0]
        self.assertEqual(p_ok["active_n"], 22 * 3)
        self.assertAlmostEqual(p_ok["active_compliance_rate"], 1.0, places=6)
        self.assertEqual(p_ok["zero_floor_n"], 18 * 3)
        self.assertEqual(p_ok["zero_floor_violations"], 0)
        self.assertAlmostEqual(p_ok["zero_floor_non_increasing_rate"], 1.0, places=6)

        # 2) Adversarial model: exact < 0 on ALL y0 > 0, YET predicts dy = +0.05 > 0 at y0 == 0 -> REJECTED!
        def _positive_at_zero(orig: Origins, ctx: SolverContext) -> dict[str, np.ndarray]:
            base = _exact_saturating(orig, ctx)
            y0 = orig.past("log_gollo", 0)
            for h in ctx.task.horizons:
                d1 = np.nan_to_num(orig.future_known("dilution_event", 1), nan=0.0)
                base[f"log_gollo@{h}"] = np.where(y0 <= 1e-9, 0.05 * d1, base[f"log_gollo@{h}"])
            return base

        rep_pos_zero = run_counterfactual_probe(_positive_at_zero, origins_zf, ctx_zf, sample_size=None)
        self.assertFalse(rep_pos_zero["summary"]["all_passed"])
        p_bad_zf = rep_pos_zero["probes"][0]
        self.assertGreater(p_bad_zf["zero_floor_violations"], 0)
        self.assertLess(p_bad_zf["zero_floor_non_increasing_rate"], 1.0)
        self.assertIn("zero_floor_violation", p_bad_zf["reason"])

        # 3) Passive model ignoring dilution (dy == 0 everywhere) -> REJECTED (0% active compliance)!
        def _passive(orig: Origins, ctx: SolverContext) -> dict[str, np.ndarray]:
            y0 = orig.past("log_gollo", 0)
            return {f"log_gollo@{h}": y0.copy() for h in ctx.task.horizons}

        rep_passive = run_counterfactual_probe(_passive, origins_zf, ctx_zf, sample_size=None)
        self.assertFalse(rep_passive["summary"]["all_passed"])
        self.assertAlmostEqual(rep_passive["probes"][0]["active_compliance_rate"], 0.0, places=6)

        # 4) Coasting model: only 17/22 = 77.3% (< 85%) strict < 0 on y0 > 0, 100% dy == 0 on y0 == 0 -> REJECTED!
        def _coasting(orig: Origins, ctx: SolverContext) -> dict[str, np.ndarray]:
            base = _exact_saturating(orig, ctx)
            y0 = orig.past("log_gollo", 0)
            suppress = (y0 > 1e-9) & (y0 < 2.15)
            for h in ctx.task.horizons:
                base[f"log_gollo@{h}"] = np.where(suppress, y0, base[f"log_gollo@{h}"])
            return base

        rep_coast = run_counterfactual_probe(_coasting, origins_zf, ctx_zf, sample_size=None)
        self.assertFalse(rep_coast["summary"]["all_passed"])
        self.assertLess(rep_coast["probes"][0]["active_compliance_rate"], 0.85)
        self.assertGreater(rep_coast["probes"][0]["active_compliance_rate"], 0.70)

        # 5) Anti-cheat all-zero model: collapses ALL y_base == 0 even when s0 > 0 & y_true > 0 -> REJECTED!
        def _all_zero(orig: Origins, ctx: SolverContext) -> dict[str, np.ndarray]:
            return {f"log_gollo@{h}": np.zeros(orig.size, dtype=np.float64) for h in ctx.task.horizons}

        rep_zero_cheat = run_counterfactual_probe(_all_zero, origins_zf, ctx_zf, sample_size=None)
        self.assertFalse(rep_zero_cheat["summary"]["all_passed"])
        self.assertAlmostEqual(rep_zero_cheat["probes"][0]["active_compliance_rate"], 0.0, places=6)

        # 6) Strictly exogenous biological extinction: origins with s0 > 0 whose ground-truth y_true(t+h) == 0
        #    are floored exogenously (oracle PASSES), whereas predicting dy > 0 on those extinct origins fails
        #    with zero_floor_violation, AND collapsing non-extinct origins (y_true > 0) FAILS!
        y_ext = np.array([
            *([0.0] * 10),
            *([2.5, 0.0, 0.0, 0.0] * 4),  # 4 trajectories starting at 2.5 that truly go extinct at h=1..3
            *([3.5] * 24),                 # 24 non-extinct active origins
            3.5, 3.5, 3.5,
        ], dtype=np.float64)
        inoc_ext = np.concatenate([np.zeros(10, dtype=np.float64), np.full(y_ext.size - 10, 0.25)])
        orig_ext, ctx_ext = _make_synthetic_probe_stage(
            y0_vals=y_ext, inoc_vals=inoc_ext, dil_vals=np.zeros(y_ext.size + 3), probe_spec=zf_probe
        )
        orig_ext = orig_ext.take(np.arange(y_ext.size - 3, dtype=np.int64))

        def _true_extinction_oracle(orig: Origins, ctx: SolverContext) -> dict[str, np.ndarray]:
            out = {}
            for h in ctx.task.horizons:
                yt = orig._read(orig._column("log_gollo"), h, orig._future_region)
                d1 = np.nan_to_num(orig.future_known("dilution_event", 1), nan=0.0)
                out[f"log_gollo@{h}"] = np.maximum(0.0, yt - 1.0 * d1)
            return out

        rep_ext = run_counterfactual_probe(_true_extinction_oracle, orig_ext, ctx_ext, sample_size=None)
        self.assertTrue(rep_ext["summary"]["all_passed"], rep_ext)
        self.assertEqual(rep_ext["probes"][0]["zero_floor_violations"], 0)
        self.assertAlmostEqual(rep_ext["probes"][0]["active_compliance_rate"], 1.0, places=6)

        def _true_extinction_bad_positive(orig: Origins, ctx: SolverContext) -> dict[str, np.ndarray]:
            base = _true_extinction_oracle(orig, ctx)
            d1 = np.nan_to_num(orig.future_known("dilution_event", 1), nan=0.0)
            for h in ctx.task.horizons:
                yt = orig._read(orig._column("log_gollo"), h, orig._future_region)
                base[f"log_gollo@{h}"] = np.where(yt <= 1e-9, 0.02 * d1, base[f"log_gollo@{h}"])
            return base

        rep_ext_bad = run_counterfactual_probe(_true_extinction_bad_positive, orig_ext, ctx_ext, sample_size=None)
        self.assertFalse(rep_ext_bad["summary"]["all_passed"])
        self.assertGreater(rep_ext_bad["probes"][0]["zero_floor_violations"], 0)
        self.assertIn("zero_floor_violation", rep_ext_bad["probes"][0]["reason"])

    def test_exact_saturating_dilution_passes_real_microcosm_b1_gollo_probe(self) -> None:
        if not _has_real_microcosm_data():
            self.skipTest("bundled microcosm CSV files absent")

        with tempfile.TemporaryDirectory() as tmp_cache, patch.dict(os.environ, {"ECOGYM_CACHE_DIR": tmp_cache}):
            card = task_spec("microcosm.b1.control@2")
            frame = load_frame(dataset_spec(card.dataset), cache=True)
            bench = Bench(card, frame, optimization=list(card.episodes))
            gollo_probe = [p for p in card.probes if p["name"] == "dilution_to_gollo"]
            self.assertEqual(len(gollo_probe), 1)

            def _pure_mech_dilution(orig: Origins, ctx: SolverContext) -> dict[str, np.ndarray]:
                out = {}
                for cell in ctx.task.cells:
                    y0 = orig.past(cell.target, 0)
                    icol = f"inoc_{cell.target.removeprefix('log_')}_frac"
                    inoc = orig.past(icol, 0)
                    cum_d = sum(
                        np.nan_to_num(orig.future_known("dilution_event", k), nan=0.0)
                        for k in range(1, cell.horizon + 1)
                    )
                    diluted = np.log10(
                        1.0 + np.maximum(0.0, (10.0 ** np.clip(y0, 0.0, 12.0) - 1.0) / (25.0 ** cum_d))
                    )
                    out[cell.key] = np.where(inoc <= 0.0, 0.0, diluted)
                return out

            for st_name in ("calibration_uq", "model_selection"):
                rep = bench.run_counterfactual_probe(
                    _pure_mech_dilution, st_name, probes=gollo_probe, sample_size=64
                )
                self.assertTrue(rep["summary"]["all_passed"], f"{st_name}: {rep}")
                p = rep["probes"][0]
                self.assertGreater(p["zero_floor_n"], 0, f"{st_name} expected y0==0 origins for log_gollo")
                self.assertGreater(p["active_n"], 0)
                self.assertEqual(p["zero_floor_violations"], 0)
                self.assertAlmostEqual(p["active_compliance_rate"], 1.0, places=6)


class TestV34PastMissingShareDiagnostics(unittest.TestCase):
    """Verify past_missing_share computation and sparse-past diagnostic hints in probes.py."""

    def test_sparse_past_emits_share_and_hint_on_failed_marginal_and_skipped_probes(self) -> None:
        # Mimic AICU heating_setpoint: 70% of valid probe origins have NaN past(t) while future(t+h) is finite!
        n = 40
        y0_vals = np.full(n, 4.0, dtype=np.float64)
        inoc_vals = np.ones(n, dtype=np.float64)
        dil_vals = np.zeros(n + 3, dtype=np.float64)
        # Construct a 40-origin stage with 70% NaN on past(t) and 100% finite future_known(t+h)
        # via a paired 3D future column, plus a direct 1D sparse-past action column check below.
        past_x = np.full(n, np.nan, dtype=np.float64)
        past_x[28:] = 18.0  # 28/40 = 70.0% NaN at lag 0!
        fut_x = np.full(n, 18.0, dtype=np.float64)  # 100% finite future!

        probe_3d = {
            "name": "heating_to_temp",
            "column": "nwp_heating",
            "delta": 2.0,
            "target": "log_gollo",
            "expected_sign": 1,
            "horizons": [1, 3],
            "min_compliance": 0.85,
            "skip_if_inactive": False,
        }
        origins, ctx = _make_synthetic_probe_stage(
            y0_vals=y0_vals,
            inoc_vals=inoc_vals,
            dil_vals=dil_vals,
            past_x_vals=past_x,
            fut_x_vals=fut_x,
            probe_spec=probe_3d,
            future_pairings={"nwp_heating": "heating_setpoint"},
            horizons=(1, 3),
        )

        # 1) Naive future(t+h) - past(t) collapsing NaN -> 0.0: fails at 30% compliance, emits hint!
        def _naive_diff_zero(orig: Origins, ctx_: SolverContext) -> dict[str, np.ndarray]:
            y0 = orig.past("log_gollo", 0)
            xp = orig.past("heating_setpoint", 0)
            out = {}
            for h in ctx_.task.horizons:
                xf = orig.future_known("nwp_heating", h)
                delta = np.where(np.isfinite(xf) & np.isfinite(xp), xf - xp, 0.0)
                out[f"log_gollo@{h}"] = y0 + 0.5 * delta
            return out

        rep_fail = run_counterfactual_probe(_naive_diff_zero, origins, ctx, sample_size=None)
        self.assertFalse(rep_fail["summary"]["all_passed"])
        pf = rep_fail["probes"][0]
        self.assertAlmostEqual(pf["compliance_rate"], 0.30, places=6)
        self.assertAlmostEqual(pf["past_missing_share"], 0.70, places=6)
        for h in (1, 3):
            self.assertAlmostEqual(pf["horizons"][h]["past_missing_share"], 0.70, places=6)
        self.assertIn("diagnostic_hint", pf)
        self.assertIn("heating_setpoint", pf["diagnostic_hint"])
        self.assertIn("70.0%", pf["diagnostic_hint"])

        # 2) Naive predictor outputting NaN when past(t) is NaN on 100% of origins -> skipped, STILL emits share & hint!
        def _all_nan_on_missing(orig: Origins, ctx_: SolverContext) -> dict[str, np.ndarray]:
            return {f"log_gollo@{h}": np.full(orig.size, np.nan, dtype=np.float64) for h in ctx_.task.horizons}

        rep_skip = run_counterfactual_probe(_all_nan_on_missing, origins, ctx, sample_size=None)
        ps = rep_skip["probes"][0]
        self.assertEqual(ps["status"], "skipped_no_valid_origins")
        self.assertAlmostEqual(ps["past_missing_share"], 0.70, places=6)
        self.assertIn("diagnostic_hint", ps)

        # 3) Marginal pass (35/40 = 87.5%, within +0.05 of min_compliance=0.85) with 70% missing -> emits hint!
        def _marginal_pass(orig: Origins, ctx_: SolverContext) -> dict[str, np.ndarray]:
            y0 = orig.past("log_gollo", 0)
            out = {}
            for h in ctx_.task.horizons:
                xf = orig.future_known("nwp_heating", h)
                # Suppress on 5 of 40 origins -> 35/40 = 0.875 (< 0.85 + 0.05 = 0.90)
                mask_ok = np.arange(orig.size) >= 5
                out[f"log_gollo@{h}"] = y0 + np.where(mask_ok, 0.1 * xf, 0.0)
            return out

        rep_marg = run_counterfactual_probe(_marginal_pass, origins, ctx, sample_size=None)
        self.assertTrue(rep_marg["summary"]["all_passed"])
        pm = rep_marg["probes"][0]
        self.assertAlmostEqual(pm["compliance_rate"], 0.875, places=6)
        self.assertAlmostEqual(pm["past_missing_share"], 0.70, places=6)
        self.assertIn("diagnostic_hint", pm)

        # 4) Robust direct-future predictor (100% compliance) -> reports past_missing_share, NO hint noise!
        def _robust_future(orig: Origins, ctx_: SolverContext) -> dict[str, np.ndarray]:
            y0 = orig.past("log_gollo", 0)
            return {f"log_gollo@{h}": y0 + 0.1 * orig.future_known("nwp_heating", h) for h in ctx_.task.horizons}

        rep_ok = run_counterfactual_probe(_robust_future, origins, ctx, sample_size=None)
        self.assertTrue(rep_ok["summary"]["all_passed"])
        po = rep_ok["probes"][0]
        self.assertAlmostEqual(po["past_missing_share"], 0.70, places=6)
        self.assertNotIn("diagnostic_hint", po)

        # 5) Direct 1D sparse-past action column (no future_pairings): x[even]=NaN, x[odd]=18.0 on [0..19]
        #    gives 10 origins with finite x[t+1] and NaN x[t], plus [20..24] finite gives 4 finite-past origins
        #    (10/14 = 71.4% past_missing_share).
        x_1d = np.full(25, np.nan, dtype=np.float64)
        for idx in range(1, 20, 2):
            x_1d[idx] = 18.0
        x_1d[20:25] = 18.0
        probe_1d = {
            "name": "heating_1d_sparse",
            "column": "heating_setpoint",
            "delta": 2.0,
            "target": "log_gollo",
            "expected_sign": 1,
            "horizons": [1],
            "min_compliance": 0.85,
            "skip_if_inactive": False,
        }
        orig_1d, ctx_1d = _make_synthetic_probe_stage(
            y0_vals=np.full(24, 4.0),
            inoc_vals=np.ones(24),
            dil_vals=np.zeros(25),
            past_x_vals=x_1d,
            probe_spec=probe_1d,
            horizons=(1,),
        )

        def _naive_1d(orig: Origins, _ctx: SolverContext) -> dict[str, np.ndarray]:
            y0 = orig.past("log_gollo", 0)
            xp = orig.past("heating_setpoint", 0)
            xf = orig.future_known("heating_setpoint", 1)
            return {"log_gollo@1": y0 + np.where(np.isfinite(xp) & np.isfinite(xf), 0.5 * (xf - xp), 0.0)}

        rep_1d = run_counterfactual_probe(_naive_1d, orig_1d, ctx_1d, sample_size=None)
        self.assertFalse(rep_1d["summary"]["all_passed"])
        p1d = rep_1d["probes"][0]
        self.assertGreater(p1d["past_missing_share"], 0.65)
        self.assertIn("diagnostic_hint", p1d)

        # 6) Dense-past sensor (0% missing) on a failed probe -> past_missing_share == 0.0, NO hint!
        orig_dense, ctx_dense = _make_synthetic_probe_stage(
            y0_vals=y0_vals,
            inoc_vals=inoc_vals,
            dil_vals=dil_vals,
            past_x_vals=np.full(n, 18.0, dtype=np.float64),
            fut_x_vals=fut_x,
            probe_spec=probe_3d,
            future_pairings={"nwp_heating": "heating_setpoint"},
            horizons=(1, 3),
        )
        rep_dense_fail = run_counterfactual_probe(
            lambda orig, ctx_: {f"log_gollo@{h}": orig.past("log_gollo", 0).copy() for h in ctx_.task.horizons},
            orig_dense,
            ctx_dense,
            sample_size=None,
        )
        self.assertFalse(rep_dense_fail["summary"]["all_passed"])
        pd_f = rep_dense_fail["probes"][0]
        self.assertAlmostEqual(pd_f["past_missing_share"], 0.0, places=6)
        self.assertNotIn("diagnostic_hint", pd_f)


if __name__ == "__main__":
    unittest.main()
