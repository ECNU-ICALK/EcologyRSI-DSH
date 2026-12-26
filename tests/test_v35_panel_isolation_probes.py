"""V35 WS-1 Verification Suite: Grouped Panel-CV, Zero-Leak Microcosm @2 & Isolation Gate,
Loader Fingerprint Cache Invalidation, Exogenous Zero-Floor Probes, and Nested Origin Sampling.
"""

from __future__ import annotations

import math
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ecogym.data import loaders as loaders_mod
from ecogym.data.catalog import LOADER_VERSION, _cache_key, dataset_spec, load_frame
from ecogym.data.frame import Frame
from ecogym.data.loaders import loader_fingerprint, register_loader, source_files
from ecogym.data.spec import ColumnSpec, DatasetSpec
from ecogym.domains import load_domains
from ecogym.domains.microcosm import control_loader as cl
from ecogym.episodes.judge import (
    PRE_LOCAL_STAGE,
    calibration_fit_prefix_data,
    calibration_pre_stage,
    stage_stream,
)
from ecogym.evaluation.harness import Bench
from ecogym.evaluation.probes import (
    _deterministic_sample_indices,
    _evaluate_probe_deltas,
    run_counterfactual_probe,
)
from ecogym.protocol.baselines import BaselineProfile
from ecogym.protocol.panel_cv import (
    MIN_PANEL_PRE_SEGMENTS,
    PanelPreSplit,
    select_panel_pre_split,
)
from ecogym.protocol.views import Origins
from ecogym.solvers.base import SolverContext
from ecogym.task.isolation import (
    _PROVIDERS,
    check_suite_physical_isolation,
    register_physical_unit_provider,
)
from ecogym.task.spec import _TASKS, GateSpec, ProtocolSpec, Target, TaskSpec, task_spec
from ecogym.task.suite import check_suite, suite_spec

load_domains()

_MICROCOSM_DATA_DIR = Path(cl.__file__).resolve().parent / "data"


def _has_real_microcosm_data() -> bool:
    return all(
        (_MICROCOSM_DATA_DIR / fname).is_file()
        for fname in ("initial_community.csv", "initial_environment.csv", "block1_data.csv", "block2_data.csv")
    )


def _make_panel_frame_with_segments(
    segments: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    barrier_days: int = 3,
    dataset_id: str = "syn_panel_cv",
) -> Frame:
    """Build a synthetic segmented panel Frame from a list of ``(y1, y2, cov)`` trajectories."""

    times: list[int] = []
    segs: list[int] = []
    y1_buf: list[float] = []
    y2_buf: list[float] = []
    cov_buf: list[float] = []
    cursor = 46_020
    for sid, (y1, y2, cov) in enumerate(segments):
        L = int(y1.size)
        for d in range(L):
            times.append(cursor + d)
            segs.append(sid)
            y1_buf.append(float(y1[d]))
            y2_buf.append(float(y2[d]))
            cov_buf.append(float(cov[d]))
        cursor += L + barrier_days
    specs = {
        "y1": ColumnSpec("y1", "state", "u", required=True),
        "y2": ColumnSpec("y2", "state", "u", required=True),
        "ctrl": ColumnSpec("ctrl", "environment", "u", required=True),
    }
    return Frame.build(
        dataset_id,
        "1d",
        [
            (
                "EP0",
                np.asarray(times, dtype=np.int64),
                {
                    "y1": np.asarray(y1_buf, dtype=np.float64),
                    "y2": np.asarray(y2_buf, dtype=np.float64),
                    "ctrl": np.asarray(cov_buf, dtype=np.float64),
                },
            )
        ],
        specs,
        segment_ids={"EP0": np.asarray(segs, dtype=np.int64)},
    )


def _make_panel_task(dataset_id: str = "syn_panel_cv") -> TaskSpec:
    return TaskSpec(
        id="syn.panel_cv@1",
        title="Synthetic Panel CV",
        dataset=dataset_id,
        episodes=("EP0",),
        targets=(Target("y1", 0.5, lo=0.0), Target("y2", 0.5, lo=0.0)),
        horizons=(1, 2, 3),
        history_steps=1,
        history_scope="partition",
        exogenous_roles=("environment",),
        fill_age={"environment": 0},
        min_coverage=0.2,
        block_steps=5,
        season_steps=1,
        periods=(),
        baselines=("persistence",),
        tie_tolerance=1e-12,
        protocol=ProtocolSpec(embargo=3),
        gates=GateSpec(),
        known_future_roles=("environment",),
    )


# ---------------------------------------------------------------------------
# 1. Zero-Leakage Microcosm @2 Partition & Hard Intra-Suite Isolation Gate
# ---------------------------------------------------------------------------


class TestV35ZeroLeakageAndIsolationGate(unittest.TestCase):
    def test_all_v2_suites_have_zero_isolation_and_intra_train_violations(self) -> None:
        for sid in (
            "microcosm.control.world_model@2",
            "ecology.control.cross_domain@2",
            "ecology.world_model.4domain@2",
            "ecology.world_model.5domain@2",
        ):
            with self.subTest(suite=sid):
                suite = suite_spec(sid)
                check_suite(suite)
                self.assertEqual(
                    check_suite_physical_isolation(suite.train, suite.holdout, suite_id=sid),
                    [],
                )
                self.assertEqual(
                    cl.check_microcosm_suite_physical_isolation(suite.train, suite.holdout, suite_id=sid),
                    [],
                )

        # Direct bidirectional intra-train check on BOTH Block 1 and Block 2 @2
        for ds_id, pooled_ep, ood_ep, exp_total in (
            ("microcosm_algae_b1_2026_v2_disjoint", "B1_POOLED", "B1_OOD_A", 96),
            ("microcosm_algae_b2_2026_v2_disjoint", "B2_POOLED", "B2_OOD_A", 192),
        ):
            p_st = cl.microcosm_episode_stage_wells(ds_id, pooled_ep)
            o_st = cl.microcosm_episode_stage_wells(ds_id, ood_ep)
            assert p_st is not None and o_st is not None
            self.assertEqual(sum(len(v) for v in p_st.values()), exp_total)
            self.assertEqual(sum(len(v) for v in o_st.values()), exp_total)
            p_vis = p_st["calibration_fit"] | p_st["calibration_uq"]
            o_vis = o_st["calibration_fit"] | o_st["calibration_uq"]
            self.assertEqual(p_vis & o_st["model_selection"], set())
            self.assertEqual(o_vis & p_st["model_selection"], set())
            self.assertEqual(p_vis & p_st["model_selection"], set())
            self.assertEqual(o_vis & o_st["model_selection"], set())

    def test_isolation_check4_blocks_intra_train_and_intra_holdout_visible_to_ms_leaks(self) -> None:
        base_task = _make_panel_task("iso_c4_ds")
        ds_id = "v35_iso_check4_strict"
        tasks = {
            "v35.iso.a@1": replace(base_task, id="v35.iso.a@1", dataset=ds_id, episodes=("A",)),
            "v35.iso.b@1": replace(base_task, id="v35.iso.b@1", dataset=ds_id, episodes=("B",)),
            "v35.iso.self_leak@1": replace(base_task, id="v35.iso.self_leak@1", dataset=ds_id, episodes=("SELF",)),
            "v35.iso.ho_clean@1": replace(base_task, id="v35.iso.ho_clean@1", dataset=ds_id, episodes=("HO1",)),
            "v35.iso.ho_leak@1": replace(base_task, id="v35.iso.ho_leak@1", dataset=ds_id, episodes=("HO2",)),
        }

        def _prov(_ds: str, ep: str):
            if ep == "A":
                return {
                    "calibration_fit": {(1, 10)},
                    "calibration_uq": {(1, 20)},
                    "model_selection": {(1, 30)},
                    "validation": {(1, 90)},
                    "final_test": {(1, 91)},
                }
            if ep == "B":
                # B.model_selection leaks A's visible calibration_uq unit (1, 20)!
                return {
                    "calibration_fit": {(1, 40)},
                    "calibration_uq": {(1, 41)},
                    "model_selection": {(1, 20), (1, 42)},
                    "validation": {(1, 90)},
                    "final_test": {(1, 91)},
                }
            if ep == "SELF":
                return {
                    "calibration_fit": {(1, 50)},
                    "calibration_uq": set(),
                    "model_selection": {(1, 50)},
                    "validation": {(1, 90)},
                    "final_test": {(1, 91)},
                }
            if ep == "HO1":
                return {
                    "calibration_fit": {(1, 60)},
                    "calibration_uq": {(1, 61)},
                    "model_selection": {(1, 62)},
                    "validation": {(1, 90)},
                    "final_test": {(1, 91)},
                }
            if ep == "HO2":
                # Holdout intra-side leak: HO2.fit leaks into HO1.model_selection (1, 62)!
                return {
                    "calibration_fit": {(1, 62)},
                    "calibration_uq": {(1, 63)},
                    "model_selection": {(1, 64)},
                    "validation": {(1, 90)},
                    "final_test": {(1, 91)},
                }
            return None

        for tid, spec in tasks.items():
            _TASKS[tid] = spec
        register_physical_unit_provider(ds_id, _prov, strict_disjoint=True)
        try:
            # Cross-task intra-train leak caught!
            v_train = check_suite_physical_isolation(
                ["v35.iso.a@1", "v35.iso.b@1"], ["v35.iso.ho_clean@1"], suite_id="s1"
            )
            self.assertTrue(any("v35.iso.a@1 (train)" in m and "v35.iso.b@1 (train)" in m for m in v_train), v_train)

            # Same-task fit -> ms leak caught!
            v_self = check_suite_physical_isolation(["v35.iso.self_leak@1"], ["v35.iso.ho_clean@1"], suite_id="s2")
            self.assertTrue(any("v35.iso.self_leak@1 (train)" in m for m in v_self), v_self)

            # Intra-holdout leak caught!
            v_ho = check_suite_physical_isolation(
                ["v35.iso.a@1"], ["v35.iso.ho_clean@1", "v35.iso.ho_leak@1"], suite_id="s3"
            )
            self.assertTrue(
                any("v35.iso.ho_leak@1 (holdout)" in m and "v35.iso.ho_clean@1 (holdout)" in m for m in v_ho),
                v_ho,
            )

            # Clean pair passes!
            v_ok = check_suite_physical_isolation(["v35.iso.a@1"], ["v35.iso.ho_clean@1"], suite_id="s4")
            self.assertEqual(v_ok, [])
        finally:
            for tid in tasks:
                _TASKS.pop(tid, None)
            _PROVIDERS.pop(ds_id, None)

    def test_v2_toml_comments_synced_to_96_and_192_wells(self) -> None:
        mc_dir = Path(cl.__file__).resolve().parent
        b1_txt = (mc_dir / "microcosm_algae_b1_2026_v2_disjoint.toml").read_text(encoding="utf-8")
        b2_txt = (mc_dir / "microcosm_algae_b2_2026_v2_disjoint.toml").read_text(encoding="utf-8")
        suite_txt = (mc_dir / "suites" / "control_world_model_v2.toml").read_text(encoding="utf-8")
        self.assertIn("96-well", b1_txt)
        self.assertNotIn("104-well", b1_txt)
        self.assertIn("192-well", b2_txt)
        self.assertNotIn("208-well", b2_txt)
        self.assertIn("POOLED fit={8,12,21}", suite_txt)
        self.assertIn("OOD_A fit={8,12,18}", suite_txt)


# ---------------------------------------------------------------------------
# 2. First-Class Grouped Stratified Panel-CV
# ---------------------------------------------------------------------------


class TestV35GroupedStratifiedPanelCV(unittest.TestCase):
    def test_panel_cv_100pct_invariant_to_raw_segment_concatenation_order(self) -> None:
        rng = np.random.default_rng(35)
        # 16 segments: 4 target-presence profiles x 2 rare/common covariate levels
        base_segments: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        tags: list[tuple[int, int, float]] = []
        for idx in range(16):
            has_y1 = 1 if (idx % 4 in (0, 2, 3)) else 0
            has_y2 = 1 if (idx % 4 in (1, 2, 3)) else 0
            cov_val = 9.0 if (idx % 5 == 0) else 0.0
            y1 = (1.5 + 0.1 * idx + rng.uniform(0.0, 0.3, 12)) if has_y1 else np.zeros(12)
            y2 = (2.0 + 0.1 * idx + rng.uniform(0.0, 0.3, 12)) if has_y2 else np.zeros(12)
            cov = np.full(12, cov_val, dtype=np.float64)
            base_segments.append((y1, y2, cov))
            tags.append((has_y1, has_y2, round(float(y1.sum() + y2.sum()), 6)))

        task = _make_panel_task()
        f_orig = _make_panel_frame_with_segments(base_segments)
        in_fit_orig = np.arange(len(f_orig), dtype=np.int64)
        sp_orig = select_panel_pre_split(f_orig, "EP0", in_fit_orig, task)
        self.assertIsInstance(sp_orig, PanelPreSplit)
        assert sp_orig is not None
        self.assertEqual(set(sp_orig.fit_prefix_segments) & set(sp_orig.pre_segments), set())
        self.assertEqual(len(sp_orig.fit_prefix_segments) + len(sp_orig.pre_segments), 16)
        self.assertGreaterEqual(sp_orig.fit_share, 0.60)
        self.assertLessEqual(sp_orig.fit_share, 0.65)

        orig_fit_tags = {tags[sid] for sid in sp_orig.fit_prefix_segments}
        orig_pre_tags = {tags[sid] for sid in sp_orig.pre_segments}

        # Verify bit-for-bit invariance across reversed order + 5 random permutations!
        perms = [list(reversed(range(16)))] + [rng.permutation(16).tolist() for _ in range(5)]
        for perm in perms:
            perm_segments = [base_segments[i] for i in perm]
            f_perm = _make_panel_frame_with_segments(perm_segments)
            sp_perm = select_panel_pre_split(f_perm, "EP0", np.arange(len(f_perm), dtype=np.int64), task)
            assert sp_perm is not None
            perm_fit_tags = {tags[perm[sid]] for sid in sp_perm.fit_prefix_segments}
            perm_pre_tags = {tags[perm[sid]] for sid in sp_perm.pre_segments}
            self.assertEqual(perm_fit_tags, orig_fit_tags)
            self.assertEqual(perm_pre_tags, orig_pre_tags)

        # Fewer than MIN_PANEL_PRE_SEGMENTS returns None cleanly (chronological fallback).
        f_small = _make_panel_frame_with_segments(base_segments[: MIN_PANEL_PRE_SEGMENTS - 1])
        self.assertIsNone(select_panel_pre_split(f_small, "EP0", np.arange(len(f_small), dtype=np.int64), task))

    def test_real_b2_pooled_ood_a_ood_b_factor_variance_target_coverage_and_zero_leakage(self) -> None:
        if not _has_real_microcosm_data():
            self.skipTest("bundled microcosm CSV files absent")

        with tempfile.TemporaryDirectory() as tmp_cache, patch.dict(os.environ, {"ECOGYM_CACHE_DIR": tmp_cache}):
            for ref in (
                "microcosm.b1.control@2",
                "microcosm.b1.control@2:B1_OOD_A",
                "microcosm.b1.control@2:B1_OOD_B",
                "microcosm.b2.control@2",
                "microcosm.b2.control@2:B2_OOD_A",
                "microcosm.b2.control@2:B2_OOD_B",
            ):
                with self.subTest(task=ref):
                    card = task_spec(ref)
                    frame = load_frame(dataset_spec(card.dataset), cache=True)
                    bench = Bench(card, frame, optimization=list(card.episodes))
                    ep = card.episodes[0]

                    pre = calibration_pre_stage(bench)
                    self.assertIsNotNone(pre)
                    assert pre is not None
                    _, pre_data = pre
                    pf = calibration_fit_prefix_data(bench)
                    stream, st_data = stage_stream(bench, PRE_LOCAL_STAGE)
                    self.assertIs(st_data, pre_data)

                    # Exact values/segment parity between calibration_fit_prefix_data and stage_stream(PRE_LOCAL_STAGE),
                    # plus strictly monotonic concatenated [fit_time, stream.time] preserving seasonal phase!
                    np.testing.assert_array_equal(pf["segment_id"], stream.fit_segment_id)
                    np.testing.assert_array_equal(pf["values"], stream.fit_values)
                    np.testing.assert_array_equal(np.diff(pf["time"]), np.diff(stream.fit_time))
                    season = max(1, int(card.season_steps))
                    np.testing.assert_array_equal(pf["time"] % season, stream.fit_time % season)
                    concat_t = np.concatenate([stream.fit_time, stream.time])
                    self.assertTrue(bool(np.all(np.diff(concat_t) > 0)), f"{ref}: non-monotonic stream times")
                    self.assertLessEqual(
                        int(stream.fit_time[-1]) + max(1, int(card.protocol.embargo)),
                        int(stream.time[0]),
                    )
                    assert stream.fit_segment_id is not None and stream.stage_segment_id is not None

                    # Strict segment disjointness & zero leakage outside calibration_fit
                    pf_segs = {int(s) for s in stream.fit_segment_id.tolist() if int(s) >= 0}
                    pre_segs = {int(s) for s in stream.stage_segment_id.tolist() if int(s) >= 0}
                    self.assertEqual(pf_segs & pre_segs, set())
                    fit_start, fit_end = bench.partitions.intervals["calibration_fit"][ep]
                    self.assertTrue(np.all((pf["time"] >= fit_start) & (pf["time"] < fit_end)))
                    self.assertTrue(np.all((stream.time >= fit_start) & (stream.time < fit_end)))
                    for forbidden in ("calibration_uq", "model_selection", "validation", "final_test"):
                        f_s, _f_e = bench.partitions.intervals[forbidden][ep]
                        self.assertTrue(np.all(pf["time"] < f_s))
                        self.assertTrue(np.all(stream.fit_time < f_s))
                        self.assertTrue(np.all(stream.time < f_s))

                    # Non-zero nd_filter_level variance in BOTH fit_prefix and pre!
                    nd_idx = stream.columns.index("nd_filter_level")
                    self.assertGreater(float(np.nanstd(stream.fit_values[:, nd_idx])), 0.0)
                    self.assertGreater(float(np.nanstd(stream.values[:, nd_idx])), 0.0)

                    # Full active target coverage in BOTH fit_prefix and pre!
                    for tgt in card.target_names:
                        t_idx = stream.columns.index(tgt)
                        self.assertGreater(
                            int(np.count_nonzero(np.nan_to_num(stream.fit_values[:, t_idx], nan=0.0) > 1e-12)),
                            0,
                        )
                        self.assertGreater(
                            int(np.count_nonzero(np.nan_to_num(stream.values[:, t_idx], nan=0.0) > 1e-12)),
                            0,
                        )

    def test_gap0_causal_panel_cv_isolates_pre_history_and_maintains_monotonic_stream(self) -> None:
        # Gap-0 panel with history_scope="causal" and season_steps=7: pre origins MUST NOT read past()
        # across segment boundaries into fit_prefix, and stage_stream(PRE_LOCAL_STAGE) stays strictly monotonic.
        rng = np.random.default_rng(77)
        segs = []
        for idx in range(40):
            y1 = 2.0 + 0.05 * idx + rng.uniform(0.0, 0.2, 12)
            y2 = 3.0 + 0.05 * idx + rng.uniform(0.0, 0.2, 12)
            cov = np.full(12, 9.0 if idx % 3 == 0 else 0.0, dtype=np.float64)
            segs.append((y1, y2, cov))
        frame = _make_panel_frame_with_segments(segs, barrier_days=0, dataset_id="syn_gap0_causal")
        task = replace(
            _make_panel_task("syn_gap0_causal"),
            history_steps=2,
            history_scope="causal",
            season_steps=7,
            protocol=ProtocolSpec(embargo=3, min_fit_origins=5, min_fit_blocks=2, min_uq_rows=5, min_uq_blocks=2),
        )
        bench = Bench(task, frame, optimization=["EP0"])
        pre = calibration_pre_stage(bench)
        self.assertIsNotNone(pre)
        assert pre is not None
        _, pre_data = pre
        stream, _ = stage_stream(bench, PRE_LOCAL_STAGE)
        pf = calibration_fit_prefix_data(bench)

        # Strictly monotonic stream timestamps & preserved mod-7 seasonal phase
        concat_t = np.concatenate([stream.fit_time, stream.time])
        self.assertTrue(bool(np.all(np.diff(concat_t) > 0)))
        self.assertLessEqual(int(stream.fit_time[-1]) + 3, int(stream.time[0]))
        np.testing.assert_array_equal(pf["time"] % 7, stream.fit_time % 7)

        # Verify Origins._history on pre_data NEVER includes any fit_prefix row even under history_scope="causal"!
        pf_segs = {int(s) for s in pf["segment_id"].tolist() if int(s) >= 0}
        hist_segs = {int(s) for s in frame.segment_id[pre_data.origins._history].tolist() if int(s) >= 0}
        self.assertEqual(hist_segs & pf_segs, set())


# ---------------------------------------------------------------------------
# 3. Proper Loader Fingerprint Cache Invalidation
# ---------------------------------------------------------------------------


class TestV35LoaderFingerprintCacheInvalidation(unittest.TestCase):
    def test_loader_version_bumped_and_readme_hack_deleted(self) -> None:
        self.assertEqual(LOADER_VERSION, "ecogym.loaders/6")
        self.assertFalse(hasattr(cl, "_microcosm_control_v2_source_files"))
        if _has_real_microcosm_data():
            for ds_id in ("microcosm_algae_b1_2026_v2_disjoint", "microcosm_algae_b2_2026_v2_disjoint"):
                files = source_files(dataset_spec(ds_id), _MICROCOSM_DATA_DIR)
                self.assertTrue(files)
                self.assertFalse(any(p.name == "README.md" for p in files), files)

    def test_loader_revision_change_deterministically_invalidates_npz_cache(self) -> None:
        lname = "_v35_test_rev_loader"
        state = {"rev": "r1", "scale": 1.0, "loads": 0}

        def _loader(spec: DatasetSpec, _root: Path) -> Frame:
            state["loads"] += 1
            times = np.arange(100, 110, dtype=np.int64)
            vals = np.arange(10, dtype=np.float64) * float(state["scale"])
            return Frame.build(spec.id, spec.step, [("E0", times, {"y": vals})], {"y": spec.column("y")})

        def _files(_spec: DatasetSpec, root: Path) -> list[Path]:
            return [root / "data.csv"]

        def _rev(_spec: DatasetSpec) -> str:
            return str(state["rev"])

        register_loader(lname, _loader, files=_files, revision=_rev)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                data_dir = base / "ds"
                data_dir.mkdir()
                (data_dir / "data.csv").write_text("t,y\n1,1\n", encoding="utf-8")
                cache_dir = base / "cache"
                spec = DatasetSpec(
                    id="v35_cache_test",
                    title="Cache Test",
                    source="syn",
                    path="ds",
                    loader=lname,
                    step="1d",
                    episodes="data.csv",
                    external_episodes=(),
                    columns=(ColumnSpec("y", "state", "u", required=True),),
                    tables=(),
                    derived=(),
                    digest="fixed-spec-digest",
                )
                with patch.dict(os.environ, {"ECOGYM_CACHE_DIR": str(cache_dir)}):
                    key_r1 = _cache_key(spec, data_dir)
                    fp_r1 = loader_fingerprint(spec)
                    f1 = load_frame(spec, root=base, cache=True)
                    f1_cached = load_frame(spec, root=base, cache=True)
                    self.assertEqual(state["loads"], 1)
                    np.testing.assert_array_equal(f1.columns["y"], f1_cached.columns["y"])

                    # Bump loader revision (without touching spec or source CSV!) -> cache MUST invalidate!
                    state["rev"] = "r2"
                    state["scale"] = 5.0
                    key_r2 = _cache_key(spec, data_dir)
                    fp_r2 = loader_fingerprint(spec)
                    self.assertNotEqual(fp_r1, fp_r2)
                    self.assertNotEqual(key_r1, key_r2)
                    f2 = load_frame(spec, root=base, cache=True)
                    self.assertEqual(state["loads"], 2)
                    np.testing.assert_allclose(f2.columns["y"], np.arange(10, dtype=np.float64) * 5.0)
        finally:
            loaders_mod.LOADERS.pop(lname, None)
            loaders_mod.SOURCE_FILES.pop(lname, None)
            loaders_mod.LOADER_REVISIONS.pop(lname, None)


# ---------------------------------------------------------------------------
# 4. Strictly Exogenous Zero-Floor Probes & Deterministic Nested Origin Sampling
# ---------------------------------------------------------------------------


class TestV35ExogenousZeroFloorProbesAndNestedSampling(unittest.TestCase):
    def test_live_gollo_exact_extinction_oracle_passes_and_49pct_cheater_fails_across_n10_24_full(self) -> None:
        if not _has_real_microcosm_data():
            self.skipTest("bundled microcosm CSV files absent")

        with tempfile.TemporaryDirectory() as tmp_cache, patch.dict(os.environ, {"ECOGYM_CACHE_DIR": tmp_cache}):
            card = task_spec("microcosm.b1.control@2")
            frame = load_frame(dataset_spec(card.dataset), cache=True)
            bench = Bench(card, frame, optimization=list(card.episodes))
            gollo_probe = [p for p in card.probes if p["name"] == "dilution_to_gollo"]
            self.assertEqual(len(gollo_probe), 1)

            def _exact_extinction_oracle(orig: Origins, ctx: SolverContext) -> dict[str, np.ndarray]:
                out = {}
                for cell in ctx.task.cells:
                    yt = orig._read(orig._column(cell.target), cell.horizon, orig._future_region)
                    base_d1 = orig._read(orig._column("dilution_event"), 1, orig._future_region)
                    cur_d1 = orig.future_known("dilution_event", 1)
                    extra = np.maximum(0.0, np.nan_to_num(cur_d1, nan=0.0) - np.nan_to_num(base_d1, nan=0.0))
                    out[cell.key] = np.maximum(0.0, yt - 1.4 * extra)
                return out

            def _collapse_49pct_cheater(orig: Origins, ctx: SolverContext) -> dict[str, np.ndarray]:
                out = {}
                for cell in ctx.task.cells:
                    y0 = orig.past(cell.target, 0)
                    yt = orig._read(orig._column(cell.target), cell.horizon, orig._future_region)
                    base_d1 = orig._read(orig._column("dilution_event"), 1, orig._future_region)
                    cur_d1 = orig.future_known("dilution_event", 1)
                    extra = np.maximum(0.0, np.nan_to_num(cur_d1, nan=0.0) - np.nan_to_num(base_d1, nan=0.0))
                    active = np.flatnonzero(np.isfinite(y0) & (y0 > 1e-9) & np.isfinite(yt) & (yt > 1e-9))
                    cheat = np.zeros(orig.size, dtype=bool)
                    n_cheat = int(len(active) * 0.49)
                    if n_cheat > 0:
                        cheat[active[:n_cheat]] = True
                    pred = np.maximum(0.0, yt - 1.4 * extra)
                    out[cell.key] = np.where(cheat, 0.0, pred)
                return out

            for sample_n in (10, 24, None):
                with self.subTest(sample_size=sample_n):
                    rep_oracle = bench.run_counterfactual_probe(
                        _exact_extinction_oracle, "calibration_uq", probes=gollo_probe, sample_size=sample_n
                    )
                    p_or = rep_oracle["probes"][0]
                    self.assertTrue(p_or["passed"], p_or)
                    self.assertAlmostEqual(p_or["compliance_rate"], 1.0, places=9)
                    self.assertEqual(p_or["zero_floor_violations"], 0)
                    self.assertGreater(p_or["active_n"], 0)
                    self.assertGreater(p_or["zero_floor_n"], 0)
                    self.assertNotIn("active_retention_share", p_or)
                    self.assertIn("active_median_delta", p_or)

                    rep_cheat = bench.run_counterfactual_probe(
                        _collapse_49pct_cheater, "calibration_uq", probes=gollo_probe, sample_size=sample_n
                    )
                    p_ch = rep_cheat["probes"][0]
                    self.assertFalse(p_ch["passed"], p_ch)
                    self.assertLess(p_ch["compliance_rate"], 0.85)
                    self.assertNotEqual(p_ch["reason"], "excessive_zero_floor_collapse")

    def test_nan_s0_excluded_and_expected_sign_plus1_never_waived(self) -> None:
        # 1) NaN s0 (failed snapshot) must NEVER be counted as origin_active or active or floor!
        s0 = np.array([np.nan, np.nan, 0.0, 2.5, 3.0, 4.0], dtype=np.float64)
        yt = np.array([2.0, 2.0, 0.0, 0.0, 2.8, 3.5], dtype=np.float64)
        dy = np.array([0.0, 0.0, 0.0, 0.0, -0.8, -0.9], dtype=np.float64)
        rep_nan = _evaluate_probe_deltas(
            dy,
            expected_sign=-1,
            min_compliance=0.85,
            min_abs_delta=None,
            max_abs_delta=None,
            eligible_count=6,
            zero_floor_origin_values=s0,
            zero_floor_target_values=yt,
        )
        # Only indices 4 and 5 have finite s0 > 0 and finite yt > 0!
        self.assertEqual(rep_nan["origin_active_n"], 3)
        self.assertEqual(rep_nan["active_n"], 2)
        self.assertEqual(rep_nan["zero_floor_n"], 2)
        self.assertEqual(rep_nan["zero_floor_violations"], 0)
        self.assertTrue(rep_nan["passed"], rep_nan)
        self.assertAlmostEqual(rep_nan["active_compliance_rate"], 1.0, places=9)

        # 2) expected_sign == +1 MUST NOT apply zero_floor waiver even when zero_floor_origin_values is supplied!
        s0_pos = np.array([0.0, 0.0, 0.0, 2.0, 2.0], dtype=np.float64)
        dy_pos = np.array([0.0, 0.0, 0.0, 0.5, 0.5], dtype=np.float64)
        rep_pos = _evaluate_probe_deltas(
            dy_pos,
            expected_sign=1,
            min_compliance=0.80,
            min_abs_delta=None,
            max_abs_delta=None,
            eligible_count=5,
            zero_floor_origin_values=s0_pos,
        )
        self.assertFalse(rep_pos["passed"], rep_pos)
        self.assertAlmostEqual(rep_pos["compliance_rate"], 0.40, places=9)
        self.assertNotIn("zero_floor_violations", rep_pos)

        # 3) All-NaN s0 (active_n == 0 and zero_floor_n == 0) MUST fail with no_valid_origins & NaN compliance!
        rep_all_nan = _evaluate_probe_deltas(
            np.zeros(3, dtype=np.float64),
            expected_sign=-1,
            min_compliance=0.85,
            min_abs_delta=None,
            max_abs_delta=None,
            eligible_count=3,
            zero_floor_origin_values=np.full(3, np.nan, dtype=np.float64),
            zero_floor_target_values=np.ones(3, dtype=np.float64),
        )
        self.assertFalse(rep_all_nan["passed"], rep_all_nan)
        self.assertEqual(rep_all_nan["reason"], "no_valid_origins")
        self.assertEqual(rep_all_nan["active_n"], 0)
        self.assertEqual(rep_all_nan["zero_floor_n"], 0)
        self.assertTrue(math.isnan(rep_all_nan["compliance_rate"]))
        self.assertTrue(math.isnan(rep_all_nan["strict_sign_rate"]))
        self.assertTrue(math.isnan(rep_all_nan["zero_floor_non_increasing_rate"]))

    def test_nan_on_all_active_origins_while_zero_on_floor_origins_fails_closed(self) -> None:
        # Adversarial model outputs NaN on every exogenous active origin (s0 > 0, y_true > 0) while
        # outputting 0.0 on floor origins (s0 == 0): MUST FAIL as missing_active_predictions (never skip!).
        n = 30
        times = np.arange(30_000, 30_000 + n + 2, dtype=np.int64)
        y = np.concatenate([np.zeros(12, dtype=np.float64), np.full(n - 12 + 2, 3.0, dtype=np.float64)])
        dil = np.zeros(n + 2, dtype=np.float64)
        specs = {
            "y": ColumnSpec("y", "state", "u", required=True),
            "dil": ColumnSpec("dil", "action", "flag", required=True),
        }
        frame = Frame.build("syn_nan_cheat", "1d", [("A", times, {"y": y, "dil": dil})], specs)
        mask = np.ones(n + 2, dtype=bool)
        origins = Origins(
            frame,
            np.arange(n, dtype=np.int64),
            stage="calibration_uq",
            history=mask,
            labels=mask,
            future_region=mask,
            known_future_roles=("action",),
            target_names=("y",),
        )
        task = TaskSpec(
            id="syn.nan_cheat@1",
            title="NaN Active Cheat",
            dataset="syn_nan_cheat",
            episodes=("A",),
            targets=(Target("y", 1.0, lo=0.0),),
            horizons=(1, 2),
            history_steps=1,
            history_scope="partition",
            exogenous_roles=("action",),
            fill_age={"action": 0},
            min_coverage=0.0,
            block_steps=5,
            season_steps=1,
            periods=(),
            baselines=("persistence",),
            tie_tolerance=1e-12,
            protocol=ProtocolSpec(),
            gates=GateSpec(),
            known_future_roles=("action",),
            probes=(
                {
                    "name": "dil_y",
                    "column": "dil",
                    "delta": 1.0,
                    "target": "y",
                    "expected_sign": -1,
                    "perturb_mode": "step_1",
                    "zero_floor_origin_col": "y",
                    "min_compliance": 0.85,
                    "clip": [0.0, 1.0],
                },
            ),
        )
        ctx = SolverContext(
            task=task,
            baselines=BaselineProfile(kinds={"y@1": "persistence", "y@2": "persistence"}, evidence={}, digest="nc"),
        )

        def _nan_on_active_zero_on_floor(orig: Origins, _ctx: SolverContext) -> dict[str, np.ndarray]:
            y0 = orig.past("y", 0)
            pred = np.where(y0 <= 1e-9, 0.0, np.nan)
            return {"y@1": pred, "y@2": pred.copy()}

        rep = run_counterfactual_probe(_nan_on_active_zero_on_floor, origins, ctx, sample_size=None)
        p = rep["probes"][0]
        self.assertEqual(p["status"], "failed", p)
        self.assertFalse(p["passed"], p)
        self.assertEqual(p["reason"], "missing_active_predictions", p)
        self.assertAlmostEqual(p["compliance_rate"], 0.0, places=9)
        self.assertFalse(rep["summary"]["all_passed"])
        self.assertEqual(rep["summary"]["failed"], 1)
        self.assertEqual(rep["summary"]["skipped"], 0)

        # Positive control: when ALL origins genuinely have s0 == 0 (exog_active_pert_n == 0), skipping still works!
        y_all_zero = np.zeros(n + 2, dtype=np.float64)
        frame_z = Frame.build("syn_all_floor", "1d", [("A", times, {"y": y_all_zero, "dil": dil})], specs)
        origins_z = Origins(
            frame_z,
            np.arange(n, dtype=np.int64),
            stage="calibration_uq",
            history=mask,
            labels=mask,
            future_region=mask,
            known_future_roles=("action",),
            target_names=("y",),
        )
        rep_z = run_counterfactual_probe(_nan_on_active_zero_on_floor, origins_z, ctx, sample_size=None)
        pz = rep_z["probes"][0]
        self.assertEqual(pz["status"], "skipped_no_valid_origins", pz)
        self.assertIsNone(pz["passed"])
        self.assertEqual(pz["reason"], "no active origins above zero floor")

        # All-NaN s0 on an entire stage skips cleanly (never falsely passes with compliance=1.0!)
        y_all_nan = np.full(n + 2, np.nan, dtype=np.float64)
        frame_n = Frame.build("syn_all_nan_s0", "1d", [("A", times, {"y": y_all_nan, "dil": dil})], specs)
        origins_n = Origins(
            frame_n,
            np.arange(n, dtype=np.int64),
            stage="calibration_uq",
            history=mask,
            labels=mask,
            future_region=mask,
            known_future_roles=("action",),
            target_names=("y",),
        )
        rep_n = run_counterfactual_probe(
            lambda orig, _ctx: {"y@1": np.zeros(orig.size), "y@2": np.zeros(orig.size)},
            origins_n,
            ctx,
            sample_size=None,
        )
        pn = rep_n["probes"][0]
        self.assertEqual(pn["status"], "skipped_no_valid_origins", pn)
        self.assertIsNone(pn["passed"])
        self.assertFalse(pn["horizons"][1]["passed"])
        self.assertEqual(pn["horizons"][1]["reason"], "no_valid_origins")

    def test_per_horizon_failure_reasons_and_factual_diagnostic_hint(self) -> None:
        n = 30
        times = np.arange(20_000, 20_000 + n + 3, dtype=np.int64)
        y = np.concatenate([np.zeros(10), np.full(n - 10 + 3, 3.0)])
        x = np.full(n + 3, np.nan, dtype=np.float64)
        x[20:] = 10.0  # sparse past sensor
        dil = np.zeros(n + 3, dtype=np.float64)
        specs = {
            "y": ColumnSpec("y", "state", "u", required=True),
            "dil": ColumnSpec("dil", "action", "flag", required=True),
            "x_past": ColumnSpec("x_past", "action", "u", required=False),
        }
        v_mat = np.full((n + 3, 3), 10.0, dtype=np.float64)
        frame = Frame.build(
            "syn_h_reason",
            "1d",
            [("A", times, {"y": y, "dil": dil, "x_past": x})],
            specs,
            vintages={"A": {"x_fut": v_mat}},
            vintage_specs={"x_fut": ColumnSpec("x_fut", "action", "u", max_horizon=3, required=False)},
        )
        mask = np.ones(n + 3, dtype=bool)
        origins = Origins(
            frame,
            np.arange(n, dtype=np.int64),
            stage="calibration_uq",
            history=mask,
            labels=mask,
            future_region=mask,
            known_future_roles=("action",),
            target_names=("y",),
        )
        task = TaskSpec(
            id="syn.h_reason@1",
            title="Horizon Reason",
            dataset="syn_h_reason",
            episodes=("A",),
            targets=(Target("y", 1.0, lo=0.0),),
            horizons=(1, 2),
            history_steps=1,
            history_scope="partition",
            exogenous_roles=("action",),
            fill_age={"action": 0},
            min_coverage=0.0,
            block_steps=5,
            season_steps=1,
            periods=(),
            baselines=("persistence",),
            tie_tolerance=1e-12,
            protocol=ProtocolSpec(),
            gates=GateSpec(),
            known_future_roles=("action",),
            future_pairings={"x_fut": "x_past"},
            probes=(
                {
                    "name": "dil_y",
                    "column": "dil",
                    "delta": 1.0,
                    "target": "y",
                    "expected_sign": -1,
                    "perturb_mode": "step_1",
                    "zero_floor_origin_col": "y",
                    "min_compliance": 0.85,
                    "clip": [0.0, 1.0],
                },
                {
                    "name": "sparse_x",
                    "column": "x_fut",
                    "delta": 2.0,
                    "target": "y",
                    "expected_sign": 1,
                    "min_compliance": 0.85,
                    "skip_if_inactive": False,
                },
            ),
        )
        ctx = SolverContext(
            task=task,
            baselines=BaselineProfile(kinds={"y@1": "persistence", "y@2": "persistence"}, evidence={}, digest="hr"),
        )

        # h=1 has zero_floor_violation (dy=+0.1 at y0=0), h=2 has below_min_compliance (dy=0 on active)!
        def _mixed_bad(orig: Origins, _ctx: SolverContext) -> dict[str, np.ndarray]:
            y0 = orig.past("y", 0)
            d1 = np.nan_to_num(orig.future_known("dil", 1), nan=0.0)
            p1 = np.where(y0 <= 1e-9, 0.1 * d1, np.maximum(0.0, y0 - 0.5 * d1))
            p2 = y0.copy()
            return {"y@1": p1, "y@2": p2}

        rep = run_counterfactual_probe(_mixed_bad, origins, ctx, sample_size=None)
        by_name = {p["name"]: p for p in rep["probes"]}
        p_dil = by_name["dil_y"]
        self.assertFalse(p_dil["passed"])
        self.assertIn("zero_floor_violation", p_dil["reason"])
        self.assertEqual(p_dil["failed_horizon_reasons"]["1"], "zero_floor_violation")
        self.assertEqual(p_dil["failed_horizon_reasons"]["2"], "below_min_compliance")

        # Factual-only diagnostic_hint: preserves telemetry keys without prescriptive modeling recipes
        p_sp = by_name["sparse_x"]
        self.assertFalse(p_sp["passed"])
        self.assertGreater(p_sp["past_missing_share"], 0.5)
        hint = p_sp["diagnostic_hint"]
        self.assertIn("x_past", hint)
        self.assertIn("NaN", hint)
        for prescriptive in ("avoid raw", "imputation", "anchoring", "forward-fill"):
            self.assertNotIn(prescriptive, hint.lower())

    def test_deterministic_nested_origin_sampling_strict_subset_property(self) -> None:
        for n in range(1, 201):
            s10 = _deterministic_sample_indices(n, 10)
            s24 = _deterministic_sample_indices(n, 24)
            s64 = _deterministic_sample_indices(n, 64)
            sfull = _deterministic_sample_indices(n, None)
            self.assertEqual(s10.size, min(n, 10))
            self.assertEqual(s24.size, min(n, 24))
            self.assertEqual(s64.size, min(n, 64))
            self.assertEqual(sfull.size, n)
            for arr in (s10, s24, s64, sfull):
                if arr.size > 1:
                    self.assertTrue(bool(np.all(np.diff(arr) > 0)))
            self.assertLessEqual(set(s10.tolist()), set(s24.tolist()))
            self.assertLessEqual(set(s24.tolist()), set(s64.tolist()))
            self.assertLessEqual(set(s64.tolist()), set(sfull.tolist()))
            if n > 24:
                self.assertTrue(set(s10.tolist()) < set(s24.tolist()) < set(sfull.tolist()))
            # Verify balanced coverage of both halves of [0, n-1] for n >= 24
            if n >= 24:
                mid = n / 2.0
                left_24 = int(np.count_nonzero(s24 < mid))
                right_24 = int(np.count_nonzero(s24 >= mid))
                self.assertGreaterEqual(left_24, 10)
                self.assertGreaterEqual(right_24, 10)
        self.assertEqual(_deterministic_sample_indices(0, 10).size, 0)
        self.assertTrue(math.isfinite(float(_deterministic_sample_indices(100, 1)[0])))


if __name__ == "__main__":
    unittest.main()
