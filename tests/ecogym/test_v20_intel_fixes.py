"""Comprehensive regression tests for V20 evolution intelligence root-cause fixes.

Covers all three strictly file-disjoint V20 intel fixes (zero domain hardcoding, zero leakage):
1. [P0] Per-task per-cell diagnostics + ``Version x Task`` leaderboard + task-regressing note flagging
   (``evidence.py`` & ``pareto.py:render_pareto_section`` / ``archive/README.md``).
2. [P0] Exhausted / stagnant-clade eviction from ``i1_leader``, ``i2_leader``, and stepping-stone
   selection (``pareto.py:build_island_table`` & ``select_stepping_stone_parent``).
3. [P1] Dynamic introspection and surfacing of all ready built-in GPU/neural/tabular trainers in Mode B
   discovery (``discovery.py:_mode_b_training_profile`` & ``TASK_PROFILE.md``).
"""

from __future__ import annotations

import gzip
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

from ecogym.episodes.agent import Session
from ecogym.episodes.judge import Limits
from ecogym.episodes.models.catalog import ALL_MODEL_TOOLS, TRAINER_CATALOG
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext
from ecogym.evolution.discovery import _mode_b_training_profile, discover_methods
from ecogym.evolution.evidence import (
    ARCHIVE_MATRIX_MAX_ROWS,
    archive,
    lessons,
    prior_runs,
    triage,
    write_evidence,
)
from ecogym.evolution.evolver import (
    EvolverSettings,
    _select_eligible_island_member,
    archive_readme,
)
from ecogym.evolution.pareto import (
    MAX_VERSION_TASK_ROWS,
    ArchivePoint,
    build_island_table,
    clade_progress,
    extract_points,
    operator_schedule_section,
    render_pareto_section,
    render_version_task_matrix,
    select_stepping_stone_parent,
)
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger

from .helpers import synthetic_bench, synthetic_frame, synthetic_task

FORBIDDEN_BRAND_TOKENS = (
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


def _cell_list(mapping: dict[str, float]) -> list[dict[str, Any]]:
    return [{"cell": k, "objective": v, "skill": v} for k, v in mapping.items()]


def _make_ep_record(
    ep_id: str,
    task_id: str,
    harness_digest: str,
    score: float,
    cells: dict[str, float],
    *,
    notes: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    return {
        "episode": ep_id,
        "started_at": "2026-12-19T00:00:00+00:00",
        "task_id": task_id,
        "harness": {"digest": harness_digest, "name": harness_digest[:8]},
        "scored": {
            "score": score,
            "status": "ok",
            "start": False,
            "auto": False,
            "n": 1,
            "cells": _cell_list(cells),
        },
        "finished": {"status": "finished", "tokens": 100_000, "seconds": 120.0},
        "evaluations": [{"n": 1, "at": "2026-12-19T00:01:00+00:00", "local": {"score": score}}],
        "submissions": [{"n": 1, "at": "2026-12-19T00:02:00+00:00", "accepted": True, "local": {"score": score}}],
        "notes": list(notes or ()),
        "questions": [],
        "start": {"local": {"score": 0.0}},
    }


def _build_masking_scenario() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Build a 4-task, 4-generation synthetic scenario mirroring suite-average cell masking.

    - ``t_a``, ``t_b``, ``t_c``, ``t_d`` each evaluate 2 targets x 3 horizons (``var_x@1..3``, ``var_y@1..3``).
    - Gen 1 ``g1a`` achieves the per-task record on ``t_b`` (``+0.2667``; ``var_y@1..3 = +0.093/+0.174/+0.191``)
      with no task regression ``< -0.02``.
    - Gen 2 ``g2a`` introduces a bug crashing ``t_b:var_y@1..3`` to ``-0.198/-0.113/-0.077`` (``t_b = +0.2106``,
      ``-0.0417`` vs incumbent and ``-0.0561`` vs prior record ``g1a``), while improving ``t_a/t_c/t_d`` so the
      suite-averaged ``decision["cells"]["var_y@1"]`` turns POSITIVE (``+0.013``).
    - Gen 3 ``g3b`` sets records on ``t_a`` (``+0.2021``) and ``t_d`` (``+0.3583``) while inheriting ``g2a``'s
      ``t_b:var_y`` crash.
    - Gen 4 ``g4b`` sets the record on ``t_c`` (``+0.2968``) while still carrying the ``t_b:var_y`` crash
      (``-0.180/-0.084/-0.050`` -> ``-0.231/-0.169/-0.141`` vs inc and ``-0.274/-0.258/-0.242`` vs ``g1a``).
    """

    d_seed = "seed000000000000"
    d_g1a = "g1a0000000000001"
    d_g2a = "g2a0000000000002"
    d_g2b = "g2b0000000000003"
    d_g3b = "g3b0000000000004"
    d_g4b = "g4b0000000000005"

    tasks = ["t_a", "t_b", "t_c", "t_d"]
    seed_scores = {"t_a": 0.1560, "t_b": 0.2523, "t_c": 0.1830, "t_d": 0.2771}
    g1a_scores = {"t_a": 0.1909, "t_b": 0.2667, "t_c": 0.2707, "t_d": 0.2749}
    g2a_scores = {"t_a": 0.1645, "t_b": 0.2106, "t_c": 0.2371, "t_d": 0.3459}
    g2b_scores = {"t_a": 0.1960, "t_b": 0.2600, "t_c": 0.2769, "t_d": 0.2890}
    g3b_scores = {"t_a": 0.2021, "t_b": 0.2164, "t_c": 0.2911, "t_d": 0.3583}
    g4b_scores = {"t_a": 0.1962, "t_b": 0.2287, "t_c": 0.2968, "t_d": 0.3502}

    def _c(x1: float, x2: float, x3: float, y1: float, y2: float, y3: float) -> dict[str, float]:
        return {"var_x@1": x1, "var_x@2": x2, "var_x@3": x3, "var_y@1": y1, "var_y@2": y2, "var_y@3": y3}

    seed_cells = {
        "t_a": _c(0.20, 0.22, 0.21, 0.050, 0.060, 0.070),
        "t_b": _c(0.38, 0.37, 0.39, 0.051, 0.085, 0.091),
        "t_c": _c(0.24, 0.25, 0.26, 0.100, 0.110, 0.120),
        "t_d": _c(0.30, 0.31, 0.32, 0.200, 0.210, 0.220),
    }
    g1a_cells = {
        "t_a": _c(0.24, 0.25, 0.24, 0.100, 0.120, 0.130),
        "t_b": _c(0.40, 0.40, 0.40, 0.093, 0.174, 0.191),
        "t_c": _c(0.31, 0.31, 0.31, 0.180, 0.190, 0.200),
        "t_d": _c(0.30, 0.30, 0.30, 0.200, 0.200, 0.210),
    }
    g2a_cells = {
        "t_a": _c(0.22, 0.23, 0.22, 0.200, 0.180, 0.190),
        "t_b": _c(0.37, 0.37, 0.37, -0.198, -0.113, -0.077),
        "t_c": _c(0.29, 0.30, 0.30, 0.170, 0.160, 0.170),
        "t_d": _c(0.38, 0.39, 0.40, 0.270, 0.280, 0.300),
    }
    g2b_cells = {
        "t_a": _c(0.25, 0.25, 0.25, 0.120, 0.130, 0.140),
        "t_b": _c(0.39, 0.39, 0.39, 0.080, 0.120, 0.130),
        "t_c": _c(0.32, 0.32, 0.32, 0.190, 0.200, 0.210),
        "t_d": _c(0.32, 0.33, 0.33, 0.220, 0.230, 0.240),
    }
    g3b_cells = {
        "t_a": _c(0.28, 0.29, 0.28, 0.210, 0.190, 0.200),
        "t_b": _c(0.37, 0.37, 0.37, -0.188, -0.100, -0.063),
        "t_c": _c(0.33, 0.34, 0.34, 0.165, 0.175, 0.185),
        "t_d": _c(0.40, 0.41, 0.41, 0.265, 0.275, 0.295),
    }
    g4b_cells = {
        "t_a": _c(0.27, 0.28, 0.27, 0.207, 0.185, 0.205),
        "t_b": _c(0.37, 0.37, 0.37, -0.180, -0.084, -0.050),
        "t_c": _c(0.34, 0.35, 0.35, 0.165, 0.175, 0.190),
        "t_d": _c(0.39, 0.40, 0.40, 0.263, 0.275, 0.295),
    }

    records: dict[str, dict[str, Any]] = {}
    ep_entries_by_round: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: [], 3: [], 4: []}

    def _add_arm(gen: int, role: str, cand_name: str | None, dig: str, scores_m: dict[str, float],
                 cells_m: dict[str, dict[str, float]], notes_by_task: dict[str, list[dict[str, str]]] | None = None):
        for tid in tasks:
            ep_id = f"ep:g{gen}:{cand_name or 'inc'}:{tid}"
            records[ep_id] = _make_ep_record(
                ep_id, tid, dig, scores_m[tid], cells_m[tid], notes=(notes_by_task or {}).get(tid),
            )
            ep_entries_by_round[gen].append({
                "episode": ep_id,
                "role": role,
                "candidate": cand_name,
                "harness": dig,
                "task": tid,
                "status": "finished",
                "score": scores_m[tid],
                "score_status": "ok",
            })

    _add_arm(0, "incumbent", None, d_seed, seed_scores, seed_cells)
    _add_arm(
        1, "candidate", "a", d_g1a, g1a_scores, g1a_cells,
        notes_by_task={"t_b": [{"kind": "lesson", "text": "Direct multi-horizon ridge preserves zero-runs cleanly."}]},
    )
    _add_arm(
        2, "candidate", "a", d_g2a, g2a_scores, g2a_cells,
        notes_by_task={"t_b": [{"kind": "lesson", "text": "Use in-place lookback replacement for dip smoothing."}]},
    )
    _add_arm(
        2, "candidate", "b", d_g2b, g2b_scores, g2b_cells,
        notes_by_task={"t_b": [{"kind": "lesson", "text": "Clean linear shrinkage avoids dip bias."}]},
    )
    _add_arm(3, "candidate", "b", d_g3b, g3b_scores, g3b_cells)
    _add_arm(4, "candidate", "b", d_g4b, g4b_scores, g4b_cells)

    def _make_decision(cand_scores: dict[str, float], cand_cells: dict[str, dict[str, float]]) -> dict[str, Any]:
        task_list = [
            {
                "task": tid,
                "candidate": cand_scores[tid],
                "incumbent": seed_scores[tid],
                "delta": cand_scores[tid] - seed_scores[tid],
            }
            for tid in tasks
        ]
        mean_d = sum(t["delta"] for t in task_list) / len(task_list)
        all_cell_keys = sorted(seed_cells["t_a"])
        suite_cells = {
            ck: sum(cand_cells[tid][ck] - seed_cells[tid][ck] for tid in tasks) / len(tasks)
            for ck in all_cell_keys
        }
        return {
            "adopted": False,
            "reason": "interval_crosses_zero",
            "delta": mean_d,
            "interval": [mean_d - 0.05, mean_d + 0.05],
            "tasks": task_list,
            "cells": suite_cells,
            "horizons": {"1": 0.03, "2": 0.02, "3": 0.02},
        }

    view: dict[str, Any] = {
        "run_id": "evo:v20test",
        "status": "running",
        "started_at": "2026-12-19T00:00:00Z",
        "suite": {"id": "synth@1", "train": tasks},
        "seed": {"digest": d_seed, "name": "seed"},
        "incumbent": d_seed,
        "adoptions": [],
        "notes": [
            {"generation": 1, "kind": "lesson", "text": "候选a（g1a）直接多步基线在全部任务上稳健。"},
            {"generation": 2, "kind": "finding", "text": "候选a（g2a）引入原地回看平滑机制，本地得分提升。"},
            {"generation": 2, "kind": "finding", "text": "候选b（g2b）线性收缩基线在四任务上均稳健为正。"},
            {"generation": 2, "kind": "lesson", "text": "通用启发式：应对低读数启用三行回看替换。"},
        ],
        "rounds": [
            {
                "generation": 0,
                "incumbent": d_seed,
                "finished": True,
                "candidates": [],
                "episodes": ep_entries_by_round[0],
                "notes": [],
            },
            {
                "generation": 1,
                "incumbent": d_seed,
                "finished": True,
                "candidates": [{
                    "name": "a",
                    "digest": d_g1a,
                    "parent": d_seed,
                    "status": "not_adopted",
                    "summary": "direct multi-horizon ridge",
                    "changes": [{"path": "template/predictor.py", "status": "changed", "added": 200, "removed": 10}],
                    "decision": _make_decision(g1a_scores, g1a_cells),
                }],
                "episodes": ep_entries_by_round[1],
                "notes": [
                    {"generation": 1, "kind": "lesson", "text": "候选a（g1a）直接多步基线在全部任务上稳健。"},
                ],
            },
            {
                "generation": 2,
                "incumbent": d_seed,
                "finished": True,
                "candidates": [
                    {
                        "name": "a",
                        "digest": d_g2a,
                        "parent": d_seed,
                        "status": "not_adopted",
                        "summary": "in-place dip smoother",
                        "changes": [
                            {"path": "template/predictor.py", "status": "changed", "added": 80, "removed": 5},
                            {"path": "memory/lessons.md", "status": "changed", "added": 6, "removed": 0},
                        ],
                        "decision": _make_decision(g2a_scores, g2a_cells),
                    },
                    {
                        "name": "b",
                        "digest": d_g2b,
                        "parent": d_seed,
                        "status": "not_adopted",
                        "summary": "clean shrinkage",
                        "changes": [{"path": "template/predictor.py", "status": "changed", "added": 50, "removed": 5}],
                        "decision": _make_decision(g2b_scores, g2b_cells),
                    },
                ],
                "episodes": ep_entries_by_round[2],
                "notes": [
                    {"generation": 2, "kind": "finding", "text": "候选a（g2a）引入原地回看平滑机制，本地得分提升。"},
                    {"generation": 2, "kind": "finding", "text": "候选b（g2b）线性收缩基线在四任务上均稳健为正。"},
                    {"generation": 2, "kind": "lesson", "text": "通用启发式：应对低读数启用三行回看替换。"},
                ],
            },
            {
                "generation": 3,
                "incumbent": d_seed,
                "finished": True,
                "candidates": [{
                    "name": "b",
                    "digest": d_g3b,
                    "parent": d_seed,
                    "status": "not_adopted",
                    "summary": "heterogeneous pool over g2a",
                    "changes": [
                        {"path": "template/predictor.py", "status": "changed", "added": 120, "removed": 10},
                        {"path": "instructions.md", "status": "changed", "added": 4, "removed": 0},
                    ],
                    "decision": _make_decision(g3b_scores, g3b_cells),
                }],
                "episodes": ep_entries_by_round[3],
                "notes": [],
            },
            {
                "generation": 4,
                "incumbent": d_seed,
                "finished": True,
                "candidates": [{
                    "name": "b",
                    "digest": d_g4b,
                    "parent": d_seed,
                    "status": "not_adopted",
                    "summary": "coupled ensemble over g3b",
                    "changes": [
                        {"path": "template/predictor.py", "status": "changed", "added": 100, "removed": 10},
                        {"path": "memory/lessons.md", "status": "changed", "added": 5, "removed": 1},
                    ],
                    "decision": _make_decision(g4b_scores, g4b_cells),
                }],
                "episodes": ep_entries_by_round[4],
                "notes": [],
            },
        ],
    }
    return view, records


class TestV20IntelEvidenceFixes(unittest.TestCase):
    """[P0] Requirement 1: Version x Task leaderboard, per-task per-cell diagnostics, & regressing-note flags."""

    def test_01_archive_and_readme_version_x_task_matrix_with_record_holders(self) -> None:
        view, records = _build_masking_scenario()
        d_seed = view["seed"]["digest"]
        archived = {
            "seed": SimpleNamespace(digest=d_seed, summary="naive baseline"),
            "g1a": SimpleNamespace(digest="g1a0000000000001", summary="direct ridge"),
            "g2a": SimpleNamespace(digest="g2a0000000000002", summary="dip smoother"),
            "g3b": SimpleNamespace(digest="g3b0000000000004", summary="hetero pool"),
            "g4b": SimpleNamespace(digest="g4b0000000000005", summary="coupled ensemble"),
        }

        # (a) archive/README.md (via evolver.archive_readme -> pareto.render_pareto_section)
        readme = archive_readme(view, archived, (), incumbent=d_seed)
        self.assertIn("## 版本 × 任务隐藏期绝对成绩榜", readme)
        self.assertIn("**+0.2667 ★**", readme)  # g1a holds t_b record!
        self.assertIn("**+0.2021 ★**", readme)  # g3b holds t_a record!
        self.assertIn("**+0.2968 ★**", readme)  # g4b holds t_c record!
        self.assertIn("**+0.3583 ★**", readme)  # g3b holds t_d record!
        self.assertIn("`t_b` → `g1a` (+0.2667)", readme)
        self.assertIn("`t_a` → `g3b` (+0.2021)", readme)
        self.assertIn("`t_c` → `g4b` (+0.2968)", readme)
        self.assertIn("`t_d` → `g3b` (+0.3583)", readme)

        # (b) evidence/archive.md also includes the Version x Task leaderboard at the top
        arch_md = archive(view, archived, records=records)
        top_section = arch_md[: arch_md.index("## 第 1 代")]
        self.assertIn("## 版本 × 任务隐藏期绝对成绩榜", top_section)
        self.assertIn("**+0.2667 ★**", top_section)
        self.assertIn("`t_b` → `g1a` (+0.2667)", top_section)

        # (c) Even with only 1 archived candidate (Gen 1), render_pareto_section still emits the leaderboard
        g1_only_arch = {"seed": archived["seed"], "g1a": archived["g1a"]}
        g1_view = {**view, "rounds": view["rounds"][:2]}
        g1_readme = archive_readme(g1_view, g1_only_arch, (), incumbent=d_seed)
        self.assertIn("## 版本 × 任务隐藏期绝对成绩榜", g1_readme)
        self.assertIn("**+0.2667 ★**", g1_readme)

    def test_02_version_x_task_matrix_is_bounded_deterministic_and_preserves_old_record_holder(self) -> None:
        # 20 archived versions (> MAX_VERSION_TASK_ROWS=12): Gen 1 g1a holds t_b record despite low mean
        pts: list[ArchivePoint] = [
            ArchivePoint(
                "g1a", "dig_1", 0.005, 0.5, {}, {}, "not_adopted", "inc",
                abs_score=0.20, abs_tasks={"t_a": 0.10, "t_b": 0.30}, effective_delta=0.005, generation=1,
            ),
        ]
        for gen in range(2, 21):
            sc_a = 0.15 + 0.005 * gen
            sc_b = 0.20 + 0.002 * gen  # never reaches g1a's 0.30!
            pts.append(
                ArchivePoint(
                    f"g{gen}a", f"dig_{gen}", 0.01 + 0.001 * gen, 0.75, {}, {}, "not_adopted", "inc",
                    abs_score=0.5 * (sc_a + sc_b), abs_tasks={"t_a": sc_a, "t_b": sc_b},
                    effective_delta=0.01 + 0.001 * gen, generation=gen,
                )
            )
        inc_abs = {"score": 0.15, "tasks": {"t_a": 0.12, "t_b": 0.18}}
        md1 = render_version_task_matrix(
            pts, incumbent_digest="inc", incumbent_abs=inc_abs, digests={"seed": "inc"},
        )
        # Reversed input order must yield byte-identical deterministic output
        md2 = render_version_task_matrix(
            list(reversed(pts)), incumbent_digest="inc", incumbent_abs=inc_abs, digests={"seed": "inc"},
        )
        self.assertEqual(md1, md2)
        # Count candidate data rows (excluding header, separator, and incumbent row)
        table_rows = [ln for ln in md1.splitlines() if ln.startswith("| ") and not ln.startswith("| 版本")]
        # 1 incumbent + MAX_VERSION_TASK_ROWS candidates
        self.assertEqual(len(table_rows), 1 + MAX_VERSION_TASK_ROWS)
        self.assertIn("`g1a`", md1)  # Gen 1 record-holder preserved!
        self.assertIn("**+0.3000 ★**", md1)
        self.assertIn("`g20a`", md1)  # Latest/top candidate preserved!
        self.assertIn(f"展示 {MAX_VERSION_TASK_ROWS}/20 个候选", md1)

        # Verify archive() bounding matches ARCHIVE_MATRIX_MAX_ROWS as well
        self.assertEqual(ARCHIVE_MATRIX_MAX_ROWS, MAX_VERSION_TASK_ROWS)

    def test_03_per_task_per_cell_diagnostics_unmask_positive_suite_average(self) -> None:
        view, records = _build_masking_scenario()
        # Sanity check: g4b's suite-averaged var_y@1 is POSITIVE (+0.0138) despite crashing -0.231 on t_b!
        g4b_dec = view["rounds"][4]["candidates"][0]["decision"]
        self.assertGreater(g4b_dec["cells"]["var_y@1"], 0.01)

        arch_md = archive(view, records=records)
        g4b_idx = arch_md.index("### 候选 b `g4b000000000`")
        g4b_block = arch_md[g4b_idx:]
        # Suite average line is still present, AND per-task per-cell unmasking follows right beneath it!
        self.assertIn("逐格平均变化", g4b_block)
        self.assertIn("分任务弱格退化诊断", g4b_block)
        self.assertIn("`t_b`（Δ vs 在任 -0.024，落后纪录 `g1a` -0.038）", g4b_block)
        # Worst cells on t_b vs BOTH incumbent (-0.231, -0.169, -0.141) AND record-holder g1a (-0.273, -0.258, -0.241)
        self.assertIn("`var_y@1` -0.231 vs 在任 / -0.273 vs `g1a`", g4b_block)
        self.assertIn("`var_y@2` -0.169 vs 在任 / -0.258 vs `g1a`", g4b_block)
        self.assertIn("`var_y@3` -0.141 vs 在任 / -0.241 vs `g1a`", g4b_block)

        # triage.md also surfaces the latest round's per-task per-cell degradation
        triage_md = triage(view, records, {view["seed"]["digest"]: "seed", "g4b0000000000005": "g4b"})
        self.assertIn("最新代（第 4 代）分任务弱格退化诊断", triage_md)
        self.assertIn("`var_y@1` -0.231 vs 在任 / -0.273 vs `g1a`", triage_md)

    def test_04_per_task_per_cell_fast_track_inline_fixtures_and_threshold(self) -> None:
        # (a) Fast-track episodes carrying inline `cells` directly on round_["episodes"] (records=None)
        ft_view = {
            "run_id": "evo:ft",
            "seed": {"digest": "inc_ft", "name": "seed"},
            "incumbent": "inc_ft",
            "rounds": [
                {
                    "generation": 0, "incumbent": "inc_ft", "finished": True, "candidates": [], "notes": [],
                    "episodes": [
                        {"episode": "fast:0:t1", "harness": "inc_ft", "task": "t1", "fast_track": True,
                         "status": "finished", "score": 0.25, "score_status": "ok",
                         "cells": [{"cell": "c@1", "skill": 0.20}, {"cell": "c@2", "skill": 0.30}]},
                        {"episode": "fast:0:t2", "harness": "inc_ft", "task": "t2", "fast_track": True,
                         "status": "finished", "score": 0.25, "score_status": "ok",
                         "cells": [{"cell": "c@1", "skill": 0.20}, {"cell": "c@2", "skill": 0.30}]},
                    ],
                },
                {
                    "generation": 1, "incumbent": "inc_ft", "finished": True, "notes": [],
                    "episodes": [
                        {"episode": "fast:1:a:t1", "harness": "cand_ft", "task": "t1", "fast_track": True,
                         "status": "finished", "score": 0.35, "score_status": "ok",
                         "cells": [{"cell": "c@1", "skill": 0.40}, {"cell": "c@2", "skill": 0.30}]},
                        {"episode": "fast:1:a:t2", "harness": "cand_ft", "task": "t2", "fast_track": True,
                         "status": "finished", "score": 0.21, "score_status": "ok",
                         "cells": [{"cell": "c@1", "skill": 0.05}, {"cell": "c@2", "skill": 0.37}]},
                    ],
                    "candidates": [{
                        "name": "a", "digest": "cand_ft", "parent": "inc_ft", "status": "not_adopted",
                        "decision": {
                            "adopted": False, "delta": 0.03, "interval": [-0.01, 0.07], "reason": "interval",
                            "tasks": [
                                {"task": "t1", "candidate": 0.35, "incumbent": 0.25, "delta": 0.10},
                                {"task": "t2", "candidate": 0.21, "incumbent": 0.25, "delta": -0.04},
                            ],
                            "cells": {"c@1": 0.025, "c@2": 0.035},
                        },
                    }],
                },
            ],
        }
        ft_md = archive(ft_view)
        self.assertIn("`t2`（Δ vs 在任 -0.040，在任即纪录保持者）：`c@1` -0.150 vs 在任", ft_md)

        # (b) Inline synthetic decision["task_cells"] without any episodes
        inline_view = {
            "incumbent": "inc_in",
            "rounds": [{
                "generation": 1, "incumbent": "inc_in", "finished": True, "episodes": [], "notes": [],
                "candidates": [{
                    "name": "a", "digest": "cand_in", "parent": "inc_in", "status": "not_adopted",
                    "decision": {
                        "adopted": False, "delta": 0.01, "interval": [-0.02, 0.04], "reason": "interval",
                        "tasks": [
                            {"task": "t1", "candidate": 0.30, "incumbent": 0.25, "delta": 0.05},
                            {"task": "t2", "candidate": 0.22, "incumbent": 0.25, "delta": -0.03},
                        ],
                        "cells": {"c@1": 0.01},
                        "task_cells": {"t2": {"c@1": -0.18, "c@2": 0.04}},
                    },
                }],
            }],
        }
        in_md = archive(inline_view)
        self.assertIn("`t2`（Δ vs 在任 -0.030，在任即纪录保持者）：`c@1` -0.180 vs 在任", in_md)

        # (c) Threshold check: small non-regressing dip (-0.008 <= 0.01) triggers ZERO warning
        clean_view = {
            "incumbent": "inc_cl",
            "rounds": [{
                "generation": 1, "incumbent": "inc_cl", "finished": True, "episodes": [], "notes": [],
                "candidates": [{
                    "name": "a", "digest": "cand_cl", "parent": "inc_cl", "status": "adopted",
                    "decision": {
                        "adopted": True, "delta": 0.02, "interval": [0.01, 0.03], "reason": "improved",
                        "tasks": [
                            {"task": "t1", "candidate": 0.30, "incumbent": 0.25, "delta": 0.05},
                            {"task": "t2", "candidate": 0.242, "incumbent": 0.25, "delta": -0.008},
                        ],
                        "cells": {"c@1": 0.02},
                    },
                }],
            }],
        }
        self.assertNotIn("分任务弱格退化诊断", archive(clean_view))

    def test_05_flag_notes_and_lessons_authored_by_task_regressing_candidates(self) -> None:
        view, records = _build_masking_scenario()
        arch_md = archive(view, records=records)

        # Gen 1 g1a had worst delta -0.0022 (NO regression < -0.02): its Gen 1 note MUST NOT be flagged!
        g1_sec = arch_md[arch_md.index("## 第 1 代") : arch_md.index("## 第 2 代")]
        self.assertIn("候选a（g1a）直接多步基线在全部任务上稳健。", g1_sec)
        self.assertNotIn("未核实/含任务退化", g1_sec)

        # Gen 2: g2a regressed t_b (-0.042 vs inc / -0.056 vs prior g1a), while g2b had ZERO regressions!
        g2_sec = arch_md[arch_md.index("## 第 2 代") : arch_md.index("## 第 3 代")]
        # g2a modified memory/lessons.md -> contamination warning emitted on g2a
        g2a_block = g2_sec[g2_sec.index("### 候选 a") : g2_sec.index("### 候选 b")]
        self.assertIn("未核实/含任务退化经验提醒", g2a_block)
        self.assertIn("`memory/lessons.md`", g2a_block)

        # Round 2 notes:
        # - Note mentioning g2a -> FLAGGED!
        # - Note mentioning ONLY healthy g2b -> NOT falsely flagged!
        # - General lesson naming neither candidate -> FLAGGED with g2a!
        g2_notes_sec = g2_sec[g2_sec.index("评审员的笔记：") :]
        note_lines = [ln for ln in g2_notes_sec.splitlines() if ln.startswith("- ")]
        self.assertEqual(len(note_lines), 3)
        self.assertIn("未核实/含任务退化", note_lines[0])
        self.assertIn("`g2a`", note_lines[0])
        self.assertNotIn("未核实/含任务退化", note_lines[1])  # g2b was healthy!
        self.assertIn("未核实/含任务退化", note_lines[2])
        self.assertIn("`g2a`", note_lines[2])

        # lessons.md flags episode notes authored under regressing g2a, while NOT flagging healthy g1a or g2b
        names = {
            view["seed"]["digest"]: "seed",
            "g1a0000000000001": "g1a",
            "g2a0000000000002": "g2a",
            "g2b0000000000003": "g2b",
        }
        les_md = lessons(records.values(), names, view=view)
        for line in les_md.splitlines():
            if "Use in-place lookback replacement" in line:
                self.assertIn("⚠ 所属版本含任务退化（未核实）", line)
                self.assertIn("`t_b`", line)
            elif (
                "Direct multi-horizon ridge preserves zero-runs" in line
                or "Clean linear shrinkage avoids dip bias" in line
            ):
                self.assertNotIn("所属版本含任务退化", line)

        # prior_runs.md also flags regressing evolver notes from related prior runs
        cur_stub = {"run_id": "evo:cur", "suite": {"train": ["t_a", "t_b", "t_c", "t_d"]}}
        prior_md = prior_runs(None, cur_stub, runs=[view])  # type: ignore[arg-type]
        self.assertIn("未核实/含任务退化", prior_md)

    def test_06_prior_record_regression_flags_even_when_positive_vs_weak_incumbent(self) -> None:
        # Gen 1 g1a raises t_b from 0.10 to 0.30. Gen 2 g2a scores 0.25 on t_b: +0.15 vs seed,
        # YET -0.05 vs prior record g1a (< -0.02) -> MUST still be flagged!
        view = {
            "run_id": "evo:prior_reg",
            "seed": {"digest": "d_seed", "name": "seed"},
            "incumbent": "d_seed",
            "rounds": [
                {
                    "generation": 1, "incumbent": "d_seed", "finished": True, "episodes": [], "notes": [],
                    "candidates": [{
                        "name": "a", "digest": "d_g1a", "parent": "d_seed", "status": "not_adopted",
                        "decision": {
                            "adopted": False, "delta": 0.10, "interval": [-0.01, 0.21], "reason": "interval",
                            "tasks": [
                                {"task": "t_a", "candidate": 0.20, "incumbent": 0.10, "delta": 0.10},
                                {"task": "t_b", "candidate": 0.30, "incumbent": 0.10, "delta": 0.20},
                            ],
                        },
                    }],
                },
                {
                    "generation": 2, "incumbent": "d_seed", "finished": True, "episodes": [],
                    "candidates": [{
                        "name": "a", "digest": "d_g2a", "parent": "d_seed", "status": "not_adopted",
                        "changes": [{"path": "memory/lessons.md", "status": "changed", "added": 3, "removed": 0}],
                        "decision": {
                            "adopted": False, "delta": 0.15, "interval": [-0.01, 0.31], "reason": "interval",
                            "tasks": [
                                {"task": "t_a", "candidate": 0.25, "incumbent": 0.10, "delta": 0.15},
                                {"task": "t_b", "candidate": 0.25, "incumbent": 0.10, "delta": 0.15},
                            ],
                        },
                    }],
                    "notes": [{"generation": 2, "kind": "lesson", "text": "New heuristic looks positive vs seed."}],
                },
            ],
        }
        arch_md = archive(view)
        self.assertIn("未核实/含任务退化", arch_md)
        self.assertIn("先前纪录 `g1a`", arch_md)
        self.assertIn("-0.050 vs 先前纪录 `g1a`", arch_md)

    def test_07_write_evidence_end_to_end_with_sqlite_ledger(self) -> None:
        view, records = _build_masking_scenario()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with Ledger(root / "ledger.sqlite3") as ledger:
                for ep_id, rec in records.items():
                    ledger.append(ep_id, "episode_started", {
                        "task_id": rec["task_id"],
                        "harness": rec["harness"],
                        "start": rec["start"],
                    })
                    for note in rec["notes"]:
                        ledger.append(ep_id, "episode_note", note)
                    ledger.append(ep_id, "episode_scored", rec["scored"])
                    ledger.append(ep_id, "episode_finished", rec["finished"])
                ev_dir = root / "evidence"
                write_evidence(
                    ev_dir,
                    ledger=ledger,
                    view=view,
                    tasks=["t_a", "t_b", "t_c", "t_d"],
                    names={
                        view["seed"]["digest"]: "seed",
                        "g1a0000000000001": "g1a",
                        "g2a0000000000002": "g2a",
                        "g2b0000000000003": "g2b",
                        "g3b0000000000004": "g3b",
                        "g4b0000000000005": "g4b",
                    },
                    prior=[],
                )
            arch_txt = (ev_dir / "archive.md").read_text(encoding="utf-8")
            les_txt = (ev_dir / "lessons.md").read_text(encoding="utf-8")
            tri_txt = (ev_dir / "triage.md").read_text(encoding="utf-8")
            self.assertIn("**+0.2667 ★**", arch_txt)
            self.assertIn("`var_y@1` -0.231 vs 在任 / -0.273 vs `g1a`", arch_txt)
            self.assertIn("⚠ 所属版本含任务退化（未核实）", les_txt)
            self.assertIn("最新代（第 4 代）分任务弱格退化诊断", tri_txt)


class TestV20IntelParetoEvictionFixes(unittest.TestCase):
    """[P0] Requirement 2: Evict exhausted & stagnant clades from i1_leader and stepping-stone pinning."""

    def test_08_evict_sole_exhausted_or_stagnant_clade_from_i1_and_i2_leader(self) -> None:
        sole_g1a = ArchivePoint(
            "g1a", "d_g1a", -0.0015, 0.5, {1: -0.01, 24: 0.015}, {"G1": -0.01, "G2": 0.01},
            "not_adopted", "seed", abs_score=0.2655, effective_delta=-0.0015,
            families=frozenset({"gbdt"}), err_corr=0.72,
        )

        # Case A: Exhausted via children >= 2 as sole Island 1 member -> MUST be evicted (leader is None!)
        isl_exh = build_island_table(
            [sole_g1a],
            incumbent_digest="seed",
            incumbent_families=("linear_ridge",),
            incumbent_abs={"score": 0.2670, "horizons": {1: 0.28, 24: 0.20}},
            children_counts={"d_g1a": 2},
            clade_stats={},
        )
        self.assertIsNone(isl_exh["island_1"]["leader"])
        self.assertEqual(isl_exh["island_1"]["members"], [])
        self.assertIn("g1a", isl_exh["island_1"]["evicted"])
        self.assertIsNone(isl_exh["island_2"]["leader"])
        self.assertEqual(isl_exh["island_2"]["members"], [])

        # Case B: Stagnant clade flagged in clade_stats even with children_counts=1 -> MUST be evicted!
        isl_stag = build_island_table(
            [sole_g1a],
            incumbent_digest="seed",
            incumbent_families=("linear_ridge",),
            children_counts={"d_g1a": 1},
            clade_stats={"d_g1a": {"children": 3, "positive": 0, "max_gain": -0.02, "stagnant": True}},
        )
        self.assertIsNone(isl_stag["island_1"]["leader"])
        self.assertEqual(isl_stag["island_1"]["members"], [])

        # Case C: >= 3 negative/failing children in clade_stats even without explicit `stagnant` flag -> evicted!
        isl_3neg = build_island_table(
            [sole_g1a],
            incumbent_digest="seed",
            incumbent_families=("linear_ridge",),
            children_counts={"d_g1a": 0},
            clade_stats={"d_g1a": {"children": 3, "positive": 0, "max_gain": -0.015}},
        )
        self.assertIsNone(isl_3neg["island_1"]["leader"])

        # Case D: Healthy non-exhausted candidate (children=1, not stagnant) IS still eligible!
        isl_healthy = build_island_table(
            [sole_g1a],
            incumbent_digest="seed",
            incumbent_families=("linear_ridge",),
            children_counts={"d_g1a": 1},
            clade_stats={"d_g1a": {"children": 1, "positive": 0, "max_gain": -0.01, "stagnant": False}},
        )
        self.assertIsNotNone(isl_healthy["island_1"]["leader"])
        self.assertEqual(isl_healthy["island_1"]["leader"]["label"], "g1a")

    def test_09_evicted_clade_falls_back_to_healthy_candidate_and_callers_handle_none_safely(self) -> None:
        dead_g1a = ArchivePoint(
            "g1a", "d_g1a", -0.0015, 0.5, {1: -0.01, 24: 0.025}, {"G1": -0.01, "G2": 0.01},
            "not_adopted", "seed", abs_score=0.2655, effective_delta=-0.0015,
            families=frozenset({"gbdt"}), err_corr=0.65,
        )
        fresh_g3a = ArchivePoint(
            "g3a", "d_g3a", -0.008, 0.5, {1: -0.015, 24: 0.010}, {"G1": -0.005, "G2": 0.005},
            "not_adopted", "seed", abs_score=0.2590, effective_delta=-0.008,
            families=frozenset({"mlp_neural"}), err_corr=0.82,
        )
        # End-to-end clade_progress with 5 negative relay children off g1a (mirroring Run #2!)
        run2_view = {
            "incumbent": "seed",
            "rounds": [
                {
                    "generation": gen,
                    "incumbent": "seed",
                    "finished": True,
                    "candidates": [],
                    "episodes": [],
                    "relay_stages": [
                        {
                            "stage": st,
                            "candidates": [
                                {"name": "r1b", "digest": f"d_child_{gen}_{st}", "base": {"digest": "d_g1a"}}
                            ],
                            "ranking": [{"name": "r1b", "mean_delta": -0.03 - 0.005 * st}],
                        }
                        for st in (1, 2)
                    ],
                }
                for gen in (2, 3, 4)
            ],
        }
        c_stats = clade_progress(run2_view)
        self.assertTrue(c_stats["d_g1a"]["stagnant"])
        self.assertEqual(c_stats["d_g1a"]["children"], 6)
        self.assertEqual(c_stats["d_g1a"]["positive"], 0)
        self.assertEqual(c_stats["d_g1a"]["negative"], 6)

        # (a) With healthy g3a present: g1a is evicted, g3a becomes i1_leader cleanly
        islands_fb = build_island_table(
            [dead_g1a, fresh_g3a],
            incumbent_digest="seed",
            incumbent_families=("linear_ridge",),
            incumbent_abs={"score": 0.2670, "horizons": {1: 0.28, 24: 0.20}},
            children_counts={"d_g1a": 6, "d_g3a": 0},
            clade_stats=c_stats,
        )
        self.assertEqual(islands_fb["island_1"]["leader"]["label"], "g3a")
        self.assertNotIn("g1a", [m["label"] for m in islands_fb["island_1"]["members"]])
        self.assertIn("g1a", islands_fb["island_1"]["evicted"])

        # (b) With ONLY dead_g1a present: i1_leader, i2_leader, i0_leader, and select_stepping_stone_parent ALL None!
        islands_empty = build_island_table(
            [dead_g1a],
            incumbent_digest="seed",
            incumbent_families=("linear_ridge",),
            incumbent_abs={"score": 0.2670, "horizons": {1: 0.28, 24: 0.20}},
            children_counts={"d_g1a": 6},
            clade_stats=c_stats,
        )
        self.assertIsNone(islands_empty["island_1"]["leader"])
        self.assertIsNone(islands_empty["island_2"]["leader"])
        self.assertIsNone(islands_empty["island_0"]["leader"])
        stone = select_stepping_stone_parent([dead_g1a], {"d_g1a": 6}, clade_stats=c_stats)
        self.assertIsNone(stone)

        # (c) All downstream callers handle None leaders cleanly without crashing
        arch = {"g1a": SimpleNamespace(digest="d_g1a", summary="dead monolith")}
        self.assertIsNone(
            _select_eligible_island_member(
                islands_empty, "island_1", archived=arch, incumbent_digest="seed", clade_stats=c_stats,
            )
        )
        op_md = operator_schedule_section(
            ["a", "b"], points=[dead_g1a], children_counts={"d_g1a": 6},
            islands=islands_empty, clade_stats=c_stats, generation=4,
        )
        self.assertIsInstance(op_md, str)
        by_lbl = {
            "g1a": {"status": "not_adopted", "parent": "seed", "decision": {"delta": -0.0015, "tasks": []}},
            "g3a": {"status": "not_adopted", "parent": "seed", "decision": {"delta": -0.008, "tasks": []}},
        }
        pareto_md = render_pareto_section(
            by_lbl, {"g1a": "d_g1a", "g3a": "d_g3a"},
            children_counts={"d_g1a": 6, "d_g3a": 0},
            parent="seed",
            clade_stats=c_stats,
            islands=islands_empty,
        )
        self.assertIn("非支配帕累托前沿", pareto_md)
        self.assertNotIn("Island 1（异构正交范式", pareto_md)

    def test_10_extract_points_cross_gen_with_render_pareto_section_scoping(self) -> None:
        # Ensure render_pareto_section preserves strict parent scoping when cross_generation=False
        by_label = {
            "g1a": {"status": "not_adopted", "parent": "old_inc", "decision": {
                "delta": 0.10, "tasks": [{"task": "t1", "candidate": 0.25, "incumbent": 0.15, "delta": 0.10}],
            }},
            "g2a": {"status": "not_adopted", "parent": "new_inc", "decision": {
                "delta": 0.02, "tasks": [{"task": "t1", "candidate": 0.32, "incumbent": 0.30, "delta": 0.02}],
            }},
            "g2b": {"status": "not_adopted", "parent": "new_inc", "decision": {
                "delta": 0.01, "tasks": [{"task": "t1", "candidate": 0.31, "incumbent": 0.30, "delta": 0.01}],
            }},
        }
        digests = {"g1a": "d1", "g2a": "d2", "g2b": "d3"}
        pts = extract_points(by_label, digests, parent="new_inc", cross_generation=False)
        self.assertEqual({p.label for p in pts}, {"g2a", "g2b"})
        rendered = render_pareto_section(by_label, digests, parent="new_inc", cross_generation=False)
        self.assertNotIn("g1a", rendered)
        self.assertIn("**+0.3200 ★**", rendered)


class TestV20IntelDiscoveryModeBFixes(unittest.TestCase):
    """[P1] Requirement 3: Surface all ready built-in GPU/neural/tabular trainers in Mode B discovery."""

    @staticmethod
    def _mock_gpu_capabilities(*, missing_ids: tuple[str, ...] = ("realmlp",)) -> dict[str, Any]:
        models_map: dict[str, dict[str, Any]] = {}
        ready_models: list[str] = []
        for mid, spec in ALL_MODEL_TOOLS.items():
            if not spec.supported:
                st = "unsupported"
                dev = None
            elif spec.category == "pretrained" or mid in missing_ids:
                st = "missing_dep"
                dev = "cuda"
            else:
                st = "ready"
                dev = "cpu" if (spec.builtin or "torch" not in spec.requires_packages) else "cuda"
                ready_models.append(mid)
            models_map[mid] = {**spec.to_dict(), "status": st, "device": dev}
        return {
            "model_runtime_ready": True,
            "hardware": {
                "requested_device": "auto",
                "effective_device": "cuda",
                "label": "Test GPU (24.0 GB VRAM)",
                "cuda_available": True,
            },
            "models": models_map,
            "ready_models": ready_models,
        }

    def test_11_mode_b_training_profile_introspects_all_ready_builtin_trainers(self) -> None:
        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
                model_acquire_enabled=True,
                model_device="auto",
            ),
        )
        fake_caps = self._mock_gpu_capabilities(missing_ids=("realmlp",))
        with patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=fake_caps):
            prof = _mode_b_training_profile(ctx)
        self.assertIsNotNone(prof)
        assert prof is not None

        ready = prof["ready_builtin_trainers"]
        ready_by_id = {entry["id"]: entry for entry in ready}
        expected_ready = {
            tid for tid, spec in TRAINER_CATALOG.items() if spec.supported and tid != "realmlp"
        }
        self.assertEqual(set(ready_by_id), expected_ready)
        # Missing-dep and unsupported trainers MUST NOT be advertised as ready
        self.assertNotIn("realmlp", ready_by_id)
        self.assertNotIn("chronos_lora", ready_by_id)

        # Verify tabular vs sequence/future-conditioned types, devices, and invocation contracts
        for seq_id in (
            "patchtst_revin", "dlinear_revin", "itransformer_revin",
            "timexer_revin", "mirnn_masked", "nsm_ude_pulse",
        ):
            self.assertEqual(ready_by_id[seq_id]["model_type"], "sequence_future_conditioned")
            self.assertTrue(ready_by_id[seq_id]["future_conditioned"])
            self.assertEqual(ready_by_id[seq_id]["device"], "cuda")
            self.assertIn("fit_sequence", ready_by_id[seq_id]["invocation"])
            self.assertIn("train_standalone_model", ready_by_id[seq_id]["invocation"])
        for tab_id in ("tabm", "lightgbm", "xgboost", "catboost", "builtin_ridge_mlp"):
            self.assertEqual(ready_by_id[tab_id]["model_type"], "tabular")
            self.assertFalse(ready_by_id[tab_id]["future_conditioned"])
            self.assertIn("fit_tabular", ready_by_id[tab_id]["invocation"])
            self.assertIn("train_standalone_model", ready_by_id[tab_id]["invocation"])
        self.assertEqual(ready_by_id["tabm"]["device"], "cuda")

        # training_tracks dynamically lists both built-in sequence and tabular tracks
        tracks_joined = "\n".join(prof["training_tracks"])
        self.assertIn("builtin_sequence_future_conditioned", tracks_joined)
        self.assertIn("builtin_tabular", tracks_joined)
        self.assertIn("dlinear_revin", tracks_joined)
        self.assertIn("tabm", tracks_joined)
        self.assertIn("cross_task_custom_trainer", tracks_joined)

        # Narrow allowlist respected cleanly
        ctx_narrow = ModelToolsContext(
            config=ctx.config,
            allowed_models=("tabm", "dlinear_revin"),
        )
        with patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=fake_caps):
            prof_narrow = _mode_b_training_profile(ctx_narrow)
        assert prof_narrow is not None
        self.assertEqual({t["id"] for t in prof_narrow["ready_builtin_trainers"]}, {"tabm", "dlinear_revin"})

        # Probe failure falls back cleanly to zero-dependency builtin trainers without crashing
        with patch("ecogym.episodes.models.catalog.probe_capabilities", side_effect=RuntimeError("probe failed")):
            prof_fb = _mode_b_training_profile(ctx)
        assert prof_fb is not None
        self.assertEqual([t["id"] for t in prof_fb["ready_builtin_trainers"]], ["builtin_ridge_mlp"])

    def test_12_task_profile_md_surfaces_ready_builtin_gpu_trainers_without_brand_leaks(self) -> None:
        frame = synthetic_frame(days=24, seed=11)
        task = synthetic_task(
            id="synth.ctrl_panel@1",
            title="Private Benchmark Title",
            dataset="private_ds_1",
            known_future_roles=("action",),
        )
        bench = synthetic_bench(task, frame=frame)
        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
                model_acquire_enabled=True,
                model_device="auto",
            ),
        )
        fake_caps = self._mock_gpu_capabilities(missing_ids=("realmlp",))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            traj = root / "traj"
            traj.mkdir()
            with gzip.open(traj / "llm_calls.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write("")
            captured: dict[str, str] = {}

            def fake_agent(**kwargs: Any) -> Session:
                captured["profile"] = (kwargs["root"] / "work" / "TASK_PROFILE.md").read_text(encoding="utf-8")
                return Session("finished", 0, False, 1, 10, 10, 0, 0, 0, 0, "done", {}, {})

            with (
                patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=fake_caps),
                patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(root / "empty_acquired")}),
            ):
                discover_methods(
                    root=root / "disc",
                    trajectory=traj,
                    runtime=None,
                    settings=EvolverSettings(minutes=4, tokens=400),
                    tasks=[task],
                    benches={task.id: bench},
                    limits=Limits(),
                    started=clock.now(),
                    cancel=None,
                    observe_search=Mock(),
                    make_gateway_fn=lambda *a, **kw: Mock(),
                    run_agent_fn=fake_agent,
                    model_context=ctx,
                )

            profile_md = captured["profile"]
            # JSON block at top of TASK_PROFILE.md remains valid JSON with ready_builtin_trainers
            json_body = profile_md.split("\n\n", 2)[1]
            parsed = json.loads(json_body)
            self.assertIsInstance(parsed, list)
            auto_sec = parsed[0]["autonomous_self_training"]
            self.assertGreaterEqual(len(auto_sec["ready_builtin_trainers"]), 10)

            # Prose section surfaces all ready GPU trainers, types, and invocation contracts
            self.assertIn("已就绪内置 GPU/神经/表格训练器", profile_md)
            self.assertIn("sequence_future_conditioned", profile_md)
            self.assertIn("`dlinear_revin`", profile_md)
            self.assertIn("`patchtst_revin`", profile_md)
            self.assertIn("`itransformer_revin`", profile_md)
            self.assertIn("`timexer_revin`", profile_md)
            self.assertIn("`mirnn_masked`", profile_md)
            self.assertIn("`nsm_ude_pulse`", profile_md)
            self.assertIn("`tabm`", profile_md)
            self.assertIn("`catboost`", profile_md)
            self.assertIn("`xgboost`", profile_md)
            self.assertIn("`lightgbm`", profile_md)
            self.assertIn("ecogym_models.fit_sequence", profile_md)
            self.assertIn("ecogym_models.fit_tabular", profile_md)
            self.assertIn("train_standalone_model(trainer_or_script=", profile_md)
            self.assertIn("template/model_tools.json", profile_md)

            # Strict neutrality: zero pretrained brand tokens leak into TASK_PROFILE.md
            low_md = profile_md.lower()
            for bad in FORBIDDEN_BRAND_TOKENS:
                self.assertNotIn(bad, low_md, f"Unexpected brand token {bad!r} in TASK_PROFILE.md")

            # Mode A remains unaffected
            captured_a: dict[str, str] = {}

            def fake_agent_a(**kwargs: Any) -> Session:
                captured_a["profile"] = (kwargs["root"] / "work" / "TASK_PROFILE.md").read_text(encoding="utf-8")
                return Session("finished", 0, False, 1, 10, 10, 0, 0, 0, 0, "done", {}, {})

            discover_methods(
                root=root / "disc_a",
                trajectory=traj,
                runtime=None,
                settings=EvolverSettings(minutes=4, tokens=400),
                tasks=[task],
                benches={task.id: bench},
                limits=Limits(),
                started=clock.now(),
                cancel=None,
                observe_search=Mock(),
                make_gateway_fn=lambda *a, **kw: Mock(),
                run_agent_fn=fake_agent_a,
                model_context=None,
            )
            self.assertNotIn("ready_builtin_trainers", captured_a["profile"])
            self.assertNotIn("已就绪内置 GPU/神经/表格训练器", captured_a["profile"])

    def test_chronological_multi_adoption_never_flags_earlier_winners_against_future_incumbent(self) -> None:
        """Multi-adoption run (seed -> g1a -> g2a) must not leak future incumbent g2a into Gen 1 prior_best."""

        from ecogym.evolution.evidence import _collect_archive_task_cell_intel

        d_seed = "seed000000000000"
        d_g1a = "g1a0000000000001"
        d_g2a = "g2a0000000000002"
        d_g3a = "g3a0000000000003"
        records = {
            "ep_g1a": {
                "episode": "ep_g1a",
                "task_id": "t1",
                "harness": {"digest": d_g1a},
                "scored": {"score": 0.25, "status": "ok"},
                "notes": [{"kind": "lesson", "text": "Gen 1 direct multi-horizon ridge boosted t1 cleanly."}],
            },
            "ep_g3a": {
                "episode": "ep_g3a",
                "task_id": "t1",
                "harness": {"digest": d_g3a},
                "scored": {"score": 0.30, "status": "ok"},
                "notes": [{"kind": "lesson", "text": "Gen 3 aggressive smoother regressed t1."}],
            },
        }
        view = {
            "run_id": "evo:chrono",
            "status": "running",
            "seed": {"digest": d_seed, "name": "seed"},
            "incumbent": d_g2a,
            "rounds": [
                {
                    "generation": 0,
                    "incumbent": d_seed,
                    "finished": True,
                    "candidates": [],
                    "episodes": [
                        {"episode": "e0", "harness": d_seed, "task": "t1", "status": "finished",
                         "score_status": "ok", "score": 0.10}
                    ],
                    "notes": [],
                },
                {
                    "generation": 1,
                    "incumbent": d_seed,
                    "finished": True,
                    "candidates": [{
                        "name": "a",
                        "digest": d_g1a,
                        "parent": d_seed,
                        "status": "adopted",
                        "summary": "winning g1a",
                        "changes": [{"path": "template/predictor.py", "status": "changed", "added": 10, "removed": 2}],
                        "decision": {
                            "adopted": True,
                            "reason": "adopted",
                            "delta": 0.15,
                            "interval": [0.10, 0.20],
                            "tasks": [{"task": "t1", "candidate": 0.25, "incumbent": 0.10, "delta": 0.15}],
                        },
                    }],
                    "episodes": [
                        {"episode": "ep_g1a", "harness": d_g1a, "task": "t1", "status": "finished",
                         "score_status": "ok", "score": 0.25}
                    ],
                    "notes": [{"generation": 1, "kind": "lesson", "text": "候选a（g1a）显著提升 t1。"}],
                },
                {
                    "generation": 2,
                    "incumbent": d_g1a,
                    "finished": True,
                    "candidates": [{
                        "name": "a",
                        "digest": d_g2a,
                        "parent": d_g1a,
                        "status": "adopted",
                        "summary": "winning g2a",
                        "changes": [{"path": "template/predictor.py", "status": "changed", "added": 12, "removed": 1}],
                        "decision": {
                            "adopted": True,
                            "reason": "adopted",
                            "delta": 0.15,
                            "interval": [0.10, 0.20],
                            "tasks": [{"task": "t1", "candidate": 0.40, "incumbent": 0.25, "delta": 0.15}],
                        },
                    }],
                    "episodes": [
                        {"episode": "ep_g2a", "harness": d_g2a, "task": "t1", "status": "finished",
                         "score_status": "ok", "score": 0.40}
                    ],
                    "notes": [{"generation": 2, "kind": "lesson", "text": "候选a（g2a）再创新高。"}],
                },
                {
                    "generation": 3,
                    "incumbent": d_g2a,
                    "finished": True,
                    "candidates": [{
                        "name": "a",
                        "digest": d_g3a,
                        "parent": d_g2a,
                        "status": "not_adopted",
                        "summary": "regressing g3a",
                        "changes": [{"path": "template/predictor.py", "status": "changed", "added": 5, "removed": 5}],
                        "decision": {
                            "adopted": False,
                            "reason": "below_incumbent",
                            "delta": -0.10,
                            "interval": [-0.15, -0.05],
                            "tasks": [{"task": "t1", "candidate": 0.30, "incumbent": 0.40, "delta": -0.10}],
                        },
                    }],
                    "episodes": [
                        {"episode": "ep_g3a", "harness": d_g3a, "task": "t1", "status": "finished",
                         "score_status": "ok", "score": 0.30}
                    ],
                    "notes": [{"generation": 3, "kind": "finding", "text": "候选a（g3a）尝试激进平滑。"}],
                },
            ],
        }
        intel = _collect_archive_task_cell_intel(view, records)
        # Earlier monotonic winners g1a and g2a must NOT be flagged against future incumbent g2a!
        self.assertNotIn((1, "a"), intel["cand_regressions_by_key"])
        self.assertNotIn((2, "a"), intel["cand_regressions_by_key"])
        self.assertNotIn(d_g1a, intel["cand_regressions_by_digest"])
        self.assertNotIn(d_g2a, intel["cand_regressions_by_digest"])
        # Genuine Gen 3 regression g3a (-0.10 vs g2a) MUST still be flagged!
        self.assertIn((3, "a"), intel["cand_regressions_by_key"])
        self.assertIn(d_g3a, intel["cand_regressions_by_digest"])

        arch_md = archive(view, records=records)
        g1_block = arch_md[arch_md.index("## 第 1 代") : arch_md.index("## 第 2 代")]
        self.assertNotIn("未核实/含任务退化", g1_block)
        g3_block = arch_md[arch_md.index("## 第 3 代") :]
        self.assertIn("未核实/含任务退化", g3_block)

        lessons_md = lessons(records.values(), {d_g1a: "g1a", d_g3a: "g3a"}, view=view)
        for line in lessons_md.splitlines():
            if "Gen 1 direct multi-horizon" in line:
                self.assertNotIn("所属版本含任务退化", line)
            if "Gen 3 aggressive smoother" in line:
                self.assertIn("所属版本含任务退化", line)


if __name__ == "__main__":
    unittest.main()
