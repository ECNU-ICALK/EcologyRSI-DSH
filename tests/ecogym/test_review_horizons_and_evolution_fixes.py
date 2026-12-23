"""Comprehensive regression tests for P0-P3 review fixes in horizons, evolution, suite, verify, and client UI."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from ecogym.data import spec as data_spec
from ecogym.episodes import search as episodes_search
from ecogym.episodes.agent import Session
from ecogym.episodes.judge import PRE_LOCAL_STAGE, Limits
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import ToolError, runtime_blackbox_warnings
from ecogym.episodes.workspace import LOCAL_STAGE, SCORED_STAGE
from ecogym.evaluation.suite import (
    _is_empty_diagnostic_block,
    extract_diagnostic_violation_rate,
)
from ecogym.evolution import verify
from ecogym.evolution.evidence import triage
from ecogym.evolution.evolver import (
    EvolverSettings,
    EvolverTools,
    _canonical_role_bucket,
    _discover_methods,
    _execute_search_hf_hub,
    _execute_search_pypi,
    _warm_incumbent_evals,
    archive_readme,
    template_warnings,
)
from ecogym.evolution.experience import (
    _check_expectations,
    _parse_inline_map,
    parse_hypothesis,
)
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    _auto_fast_track_status,
)
from ecogym.evolution.pareto import (
    ArchivePoint,
    _horizon_sort_key,
    _parse_horizon_key,
    build_island_table,
    build_structural_directives,
    crossover_pairs,
    extract_absolute_scores,
    extract_points,
    niche_leaders,
    pareto_front,
    render_pareto_section,
)
from ecogym.harness import Harness, resolve
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeSeries:
    def __init__(self, values: np.ndarray) -> None:
        self._values = np.asarray(values)

    def to_numpy(self, dtype: Any = None, copy: bool = False) -> np.ndarray:
        arr = np.asarray(self._values, dtype=dtype) if dtype is not None else self._values
        return arr.copy() if copy else arr

    @property
    def iloc(self) -> Any:
        return self._values


class _FakeIloc:
    def __init__(self, frame: _FakeFrame) -> None:
        self._frame = frame

    def __getitem__(self, item: Any) -> _FakeFrame:
        sliced = {col: arr[item] for col, arr in self._frame._data.items()}
        return _FakeFrame(sliced, index=self._frame.index[item], attrs={})


class _FakeFrame:
    """Minimal pandas-DataFrame duck type (zero optional pandas dependency in host venv)."""

    def __init__(
        self,
        data: dict[str, np.ndarray],
        *,
        index: np.ndarray | None = None,
        attrs: dict[str, Any] | None = None,
    ) -> None:
        self._data = {k: np.asarray(v) for k, v in data.items()}
        self.columns = list(self._data.keys())
        n = len(next(iter(self._data.values()))) if self._data else 0
        self.index = np.arange(n, dtype=np.int64) if index is None else np.asarray(index)
        self.attrs: dict[str, Any] = dict(attrs or {})

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, col: str) -> _FakeSeries:
        return _FakeSeries(self._data[col])

    @property
    def iloc(self) -> _FakeIloc:
        return _FakeIloc(self)

    def to_numpy(self, dtype: Any = np.float64, copy: bool = False) -> np.ndarray:
        mat = np.column_stack([np.asarray(self._data[c], dtype=dtype) for c in self.columns])
        return mat.copy() if copy else mat

    def copy(self) -> _FakeFrame:
        return _FakeFrame(
            {k: v.copy() for k, v in self._data.items()},
            index=self.index.copy(),
            attrs=dict(self.attrs),
        )


def _load_generated_module(py_path: Path, *, mock_ecogym_models: Any) -> types.ModuleType:
    """Load a generated standalone probe ``predictor.py`` with a stubbed ``ecogym_models`` module."""

    mod_name = f"_ecogym_gen_probe_{abs(hash((str(py_path), py_path.read_text(encoding='utf-8'))))}"
    spec = importlib.util.spec_from_file_location(mod_name, py_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"ecogym_models": mock_ecogym_models}):
        spec.loader.exec_module(mod)
    return mod


class TestMultiUnitHorizonKeysEndToEnd(unittest.TestCase):
    def test_pareto_horizon_parse_and_sort_key_mixed_int_and_unit_keys(self) -> None:
        self.assertEqual(_parse_horizon_key(24), 24)
        self.assertEqual(_parse_horizon_key("24"), 24)
        self.assertEqual(_parse_horizon_key("1h:24"), "1h:24")
        self.assertEqual(_parse_horizon_key("1d:7"), "1d:7")
        self.assertEqual(_parse_horizon_key("15min:4"), "15min:4")
        self.assertIsNone(_parse_horizon_key(0))
        self.assertIsNone(_parse_horizon_key("0"))
        self.assertIsNone(_parse_horizon_key(-3))
        self.assertIsNone(_parse_horizon_key(True))
        self.assertIsNone(_parse_horizon_key("not_a_horizon"))

        mixed: list[int | str] = ["1d:7", 24, "1h:24", "1h:6", 1, "1d:1", "15min:4", 6]
        ordered = sorted(mixed, key=_horizon_sort_key)
        self.assertEqual(ordered, [1, 6, 24, "15min:4", "1h:6", "1h:24", "1d:1", "1d:7"])

    def test_pareto_extract_absolute_scores_preserves_multi_unit_without_conflation(self) -> None:
        view = {
            "rounds": [
                {
                    "generation": 0,
                    "finished": True,
                    "incumbent": "seed",
                    "episodes": [
                        {
                            "episode": "ep:1",
                            "task": "hourly_task",
                            "harness": "seed",
                            "status": "finished",
                            "score_status": "ok",
                            "score": 0.20,
                            "fast_track": True,
                            "step": "1h",
                            "horizons": {"1": 0.30, "24": 0.10},
                        },
                        {
                            "episode": "ep:2",
                            "task": "daily_task",
                            "harness": "seed",
                            "status": "finished",
                            "score_status": "ok",
                            "score": 0.60,
                            "fast_track": True,
                            "step": "1d",
                            "cells": [
                                {"cell": "y@1", "skill": 0.80},
                                {"cell": "y@7", "skill": 0.40},
                            ],
                        },
                    ],
                    "candidates": [],
                },
                {
                    "generation": 1,
                    "finished": True,
                    "fast_track": True,
                    "incumbent": "seed",
                    "episodes": [],
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "cand_a",
                            "parent": "seed",
                            "status": "adopted",
                            "fast_track": True,
                            "decision": {
                                "delta": 0.05,
                                "tasks": [
                                    {"task": "hourly_task", "candidate": 0.25, "incumbent": 0.20, "delta": 0.05},
                                    {"task": "daily_task", "candidate": 0.65, "incumbent": 0.60, "delta": 0.05},
                                ],
                                "horizons": {
                                    "1h:1": 0.02,
                                    "1h:24": 0.08,
                                    "1d:1": -0.01,
                                    "1d:7": 0.11,
                                },
                            },
                        }
                    ],
                },
            ]
        }
        scores = extract_absolute_scores(view)
        seed_h = scores["seed"]["horizons"]
        self.assertEqual(set(seed_h.keys()), {"1h:1", "1h:24", "1d:1", "1d:7"})
        self.assertAlmostEqual(seed_h["1h:1"], 0.30, places=6)
        self.assertAlmostEqual(seed_h["1d:1"], 0.80, places=6)
        self.assertAlmostEqual(seed_h["1h:24"], 0.10, places=6)
        self.assertAlmostEqual(seed_h["1d:7"], 0.40, places=6)

        # Fixed-point reconstruction from parent absolutes + unit-prefixed deltas
        cand_h = scores["cand_a"]["horizons"]
        self.assertAlmostEqual(cand_h["1h:1"], 0.32, places=6)
        self.assertAlmostEqual(cand_h["1h:24"], 0.18, places=6)
        self.assertAlmostEqual(cand_h["1d:1"], 0.79, places=6)
        self.assertAlmostEqual(cand_h["1d:7"], 0.51, places=6)

        # Single-unit suite retains bare integer keys
        single_view = {
            "rounds": [
                {
                    "generation": 0,
                    "finished": True,
                    "incumbent": "seed",
                    "episodes": [
                        {
                            "episode": "ep:s1",
                            "task": "h_only",
                            "harness": "seed",
                            "status": "finished",
                            "score_status": "ok",
                            "score": 0.20,
                            "step": "1h",
                            "horizons": {"1": 0.25, "24": 0.15},
                        }
                    ],
                    "candidates": [],
                }
            ]
        }
        single_scores = extract_absolute_scores(single_view)
        self.assertEqual(single_scores["seed"]["horizons"], {1: 0.25, 24: 0.15})

    def test_pareto_pipeline_and_render_with_multi_unit_and_mixed_keys(self) -> None:
        by_label = {
            "g1a": {
                "parent": "inc",
                "status": "not_adopted",
                "decision": {
                    "delta": 0.002,
                    "tasks": [
                        {"task": "t_h", "candidate": 0.31, "delta": 0.01},
                        {"task": "t_d", "candidate": 0.49, "delta": -0.006},
                    ],
                    "horizons": {"1h:1": 0.004, "1h:24": 0.018, "1d:1": -0.004, "1d:7": -0.008},
                    "groups": {"g_h": {"delta": 0.01}, "g_d": {"delta": -0.006}},
                },
            },
            "g1b": {
                "parent": "inc",
                "status": "not_adopted",
                "decision": {
                    "delta": 0.001,
                    "tasks": [
                        {"task": "t_h", "candidate": 0.295, "delta": -0.005},
                        {"task": "t_d", "candidate": 0.507, "delta": 0.007},
                    ],
                    "horizons": {"1h:1": -0.002, "1h:24": -0.006, "1d:1": 0.005, "1d:7": 0.014},
                    "groups": {"g_h": {"delta": -0.005}, "g_d": {"delta": 0.007}},
                },
            },
            "g0c": {
                "parent": "older_inc",
                "status": "not_adopted",
                "decision": {
                    "delta": 0.050,
                    "tasks": [
                        {"task": "t_h", "candidate": 0.305, "delta": 0.05},
                        {"task": "t_d", "candidate": 0.495, "delta": 0.05},
                    ],
                    "horizons": {"1h:24": 0.05},
                },
            },
        }
        digests = {"g1a": "d_a", "g1b": "d_b", "g0c": "d_c"}
        inc_abs = {
            "score": 0.40,
            "tasks": {"t_h": 0.30, "t_d": 0.50},
            "horizons": {"1h:1": 0.35, "1h:24": 0.12, "1d:1": 0.60, "1d:7": 0.20},
            "groups": {"g_h": 0.30, "g_d": 0.50},
        }
        abs_by_digest = {
            "d_a": {
                "score": 0.40,
                "tasks": {"t_h": 0.31, "t_d": 0.49},
                "horizons": {"1h:1": 0.354, "1h:24": 0.138, "1d:1": 0.596, "1d:7": 0.192},
                "groups": {"g_h": 0.31, "g_d": 0.49},
            },
            "d_b": {
                "score": 0.401,
                "tasks": {"t_h": 0.295, "t_d": 0.507},
                "horizons": {"1h:1": 0.348, "1h:24": 0.114, "1d:1": 0.605, "1d:7": 0.214},
                "groups": {"g_h": 0.295, "g_d": 0.507},
            },
            "d_c": {
                "score": 0.40,
                "tasks": {"t_h": 0.305, "t_d": 0.495},
                "horizons": {"1h:24": 0.145, "1d:7": 0.195},
                "groups": {"g_h": 0.305, "g_d": 0.495},
            },
        }

        pts = extract_points(
            by_label,
            digests,
            parent="inc",
            cross_generation=True,
            incumbent_abs=inc_abs,
            abs_by_digest=abs_by_digest,
        )
        self.assertEqual(len(pts), 3)
        pt_by_label = {p.label: p for p in pts}
        self.assertIn("1h:24", pt_by_label["g1a"].horizons)
        self.assertIn("1d:7", pt_by_label["g1b"].horizons)
        self.assertAlmostEqual(pt_by_label["g0c"].horizons["1h:24"], 0.025, places=6)

        front = pareto_front(pts)
        self.assertGreaterEqual(len(front), 2)
        leaders = niche_leaders(pts)
        self.assertEqual(leaders["h=1h:24"].label, "g0c")
        self.assertEqual(leaders["h=1d:7"].label, "g1b")
        pairs = crossover_pairs(pts)
        self.assertTrue(pairs)
        islands = build_island_table(pts, incumbent_digest="inc", incumbent_abs=inc_abs)
        self.assertEqual(islands["island_2"]["weakest_horizon"], "1h:24")
        self.assertIsNotNone(islands["island_2"]["leader"])

        md = render_pareto_section(
            by_label,
            digests,
            parent="inc",
            cross_generation=True,
            incumbent_abs=inc_abs,
            abs_by_digest=abs_by_digest,
            islands=islands,
        )
        self.assertIn("h=1h:24 最优", md)
        self.assertIn("h=1d:7 最优", md)

        # Mixed int and str ArchivePoints must never raise TypeError
        mixed_pts = [
            ArchivePoint(
                label="p_int",
                digest="di",
                delta=0.01,
                win_share=0.5,
                horizons={1: 0.01, 24: 0.02},
                groups={},
                status="not_adopted",
                parent="inc",
            ),
            ArchivePoint(
                label="p_str",
                digest="ds",
                delta=0.01,
                win_share=0.5,
                horizons={"1h:24": 0.03, "1d:7": 0.04},
                groups={},
                status="not_adopted",
                parent="inc",
            ),
        ]
        self.assertEqual(len(pareto_front(mixed_pts)), 2)
        self.assertIn("h=24", niche_leaders(mixed_pts))
        self.assertIn("h=1d:7", niche_leaders(mixed_pts))
        self.assertIsNotNone(build_island_table(mixed_pts, incumbent_digest="inc")["island_2"]["weakest_horizon"])

    def test_archive_index_long_horizon_stepping_stone_badge_for_unit_prefixed_keys(self) -> None:
        view = {
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "incumbent": "inc",
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "dig_a",
                            "parent": "inc",
                            "status": "not_adopted",
                            "decision": {
                                "delta": -0.002,
                                "reason": "below_practical_delta",
                                "tasks": [{"task": "t1", "delta": 0.005}, {"task": "t2", "delta": -0.009}],
                                "horizons": {"1h:1": 0.001, "1h:24": 0.014, "1d:1": -0.002, "1d:7": 0.002},
                            },
                        },
                        {
                            "name": "b",
                            "digest": "dig_b",
                            "parent": "inc",
                            "status": "not_adopted",
                            "decision": {
                                "delta": -0.001,
                                "reason": "below_practical_delta",
                                "tasks": [{"task": "t1", "delta": -0.003}, {"task": "t2", "delta": 0.001}],
                                "horizons": {"1": -0.002, "24": 0.009},
                            },
                        },
                    ],
                }
            ]
        }
        archived = {
            "g1a": SimpleNamespace(digest="dig_a", summary="multi-unit long stone"),
            "g1b": SimpleNamespace(digest="dig_b", summary="single-unit long stone"),
        }
        md = archive_readme(view, archived, (), incumbent="inc")
        self.assertIn("◇ Δ -0.0020", md)
        self.assertIn("（h=1h:24 +0.0140）", md)
        self.assertIn("◇ Δ -0.0010", md)
        self.assertIn("（h=24 +0.0090）", md)

    def test_screen_result_multi_unit_horizon_deltas_separate_units(self) -> None:
        reports = {
            "task_h": {
                "status": "ok",
                "coverage": 1.0,
                "score": 0.30,
                "errors": [],
                "cells": [{"cell": "y@1", "skill": 0.40}, {"cell": "y@24", "skill": 0.20}],
            },
            "task_d": {
                "status": "ok",
                "coverage": 1.0,
                "score": 0.50,
                "errors": [],
                "cells": [{"cell": "y@1", "skill": 0.70}, {"cell": "y@7", "skill": 0.30}],
            },
        }
        reference = {
            "task_h": {"score": 0.20, "horizons": {1: 0.30, 24: 0.10}},
            "task_d": {"score": 0.55, "horizons": {1: 0.80, 7: 0.30}},
        }
        res_multi = EvolverTools._screen_result(
            "v_multi", reports, reference, task_steps={"task_h": "1h", "task_d": "1d"}
        )
        self.assertEqual(res_multi["status"], "ok")
        self.assertEqual(list(res_multi["horizons"].keys()), ["1h:1", "1h:24", "1d:1", "1d:7"])
        self.assertAlmostEqual(res_multi["horizons"]["1h:1"], 0.10, places=4)
        self.assertAlmostEqual(res_multi["horizons"]["1d:1"], -0.10, places=4)
        self.assertAlmostEqual(res_multi["horizons"]["1h:24"], 0.10, places=4)
        self.assertAlmostEqual(res_multi["horizons"]["1d:7"], 0.00, places=4)

        # Single-unit keeps bare numeric keys
        res_single = EvolverTools._screen_result(
            "v_single",
            {"task_h": reports["task_h"]},
            {"task_h": reference["task_h"]},
            task_steps={"task_h": "1h"},
        )
        self.assertEqual(list(res_single["horizons"].keys()), ["1", "24"])

    def test_triage_multi_unit_fast_and_regular_horizon_skills(self) -> None:
        view = {
            "incumbent": "inc",
            "config": {},
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "episodes": [
                        {
                            "episode": "fast:1",
                            "task": "task_h",
                            "harness": "inc",
                            "fast_track": True,
                            "status": "finished",
                            "score_status": "ok",
                            "step": "1h",
                            "cells": [{"cell": "y@1", "skill": 0.22}, {"cell": "y@24", "skill": 0.05}],
                        },
                        {
                            "episode": "fast:2",
                            "task": "task_d",
                            "harness": "inc",
                            "fast_track": True,
                            "status": "finished",
                            "score_status": "ok",
                            "step": "1d",
                            "horizons": {"1": 0.77, "7": 0.44},
                        },
                    ],
                }
            ],
        }
        md = triage(view, {}, {"inc": "seed"})
        self.assertIn("`h=1h:1`", md)
        self.assertIn("`h=1h:24`", md)
        self.assertIn("`h=1d:1`", md)
        self.assertIn("`h=1d:7`", md)
        self.assertNotIn("| `h=1` |", md)

    def test_experience_yaml_quoted_colon_keys_inline_and_block(self) -> None:
        inline = _parse_inline_map('{"1h:24": "+", \'1d:7\': "-", 6: "0"}')
        self.assertEqual(inline, {"1h:24": "+", "1d:7": "-", "6": "0"})
        single_inline = _parse_inline_map('{"1h:24": "+"}')
        self.assertEqual(single_inline, {"1h:24": "+"})

        prop_inline = (
            "---\n"
            "base: incumbent\n"
            'expected_direction: {"1h:24": "+", "1d:7": "-", "overall": "+"}\n'
            "falsification: drops if hourly lag removed\n"
            "---\nbody\n"
        )
        spec_inline = parse_hypothesis(prop_inline)
        self.assertEqual(spec_inline.expected_direction, {"1h:24": "+", "1d:7": "-", "overall": "+"})

        prop_block = (
            "---\n"
            "base: incumbent\n"
            "expected_direction:\n"
            '  "1h:24": "+"\n'
            "  '1d:7': '-'\n"
            '  "15min:4": "0"\n'
            "falsification: drops if hourly lag removed\n"
            "---\nbody\n"
        )
        spec_block = parse_hypothesis(prop_block)
        self.assertEqual(spec_block.expected_direction, {"1h:24": "+", "1d:7": "-", "15min:4": "0"})

        cmp_out = _check_expectations(
            spec_block,
            hidden_delta=0.01,
            horizons={"1h:24": 0.012, "1d:7": -0.008, "15min:4": 0.0002},
            groups={},
            local_uq_delta=None,
        )
        self.assertEqual(cmp_out["checked"], 3)
        self.assertEqual(cmp_out["matched"], 3)
        self.assertEqual(cmp_out["surprises"], [])

    def test_client_js_decision_breakdown_formats_unit_prefixed_and_bare_horizons(self) -> None:
        client_js = REPO_ROOT / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"
        script = r"""
const fs = require('fs');
const src = fs.readFileSync(process.argv[1], 'utf8');
const m = src.match(/function decisionBreakdown\(decision\) \{[\s\S]*?\n    \}/);
if (!m) throw new Error('decisionBreakdown not found');
const h = (_tag, _props, ...children) => children.flat().filter(Boolean);
const signed = (v, d) => (v >= 0 ? '+' : '') + Number(v).toFixed(d);
const fn = new Function('h', 'signed', m[0] + '; return decisionBreakdown;')(h, signed);
const out1 = fn({ horizons: { '24': 0.012, '1h:24': 0.015, '1d:7': -0.005 } });
console.log(JSON.stringify(out1));
"""
        proc = subprocess.run(
            ["node", "-e", script, str(client_js)],
            check=True,
            capture_output=True,
            text=True,
        )
        rendered = json.loads(proc.stdout)
        joined = " ".join(str(x) for x in rendered)
        self.assertIn("24 步 +0.0120", joined)
        self.assertIn("1h:24 +0.0150", joined)
        self.assertNotIn("1h:24 步", joined)
        self.assertIn("1d:7 -0.0050", joined)
        self.assertNotIn("1d:7 步", joined)


class TestModeBRoleBucketingParity(unittest.TestCase):
    def test_rendered_sequence_and_tabular_probe_templates_match_canonical_role_bucket_100pct(self) -> None:
        all_roles: list[Any] = [
            None,
            "",
            "   ",
            "unknown_misc",
            "resource",
            "resources",
            "population",
            "treatment",
            "command",
            "policy",
            "ambient",
            "disturbance",
            "nwp",
            "level",
            "observation",
            "sensor",
            "status",
            "audit_state",
            "target_level",
            "calendar_state",
            "nwp_weather",
            "future_action_control",
            "greenhouse_resource_in",
            "microcosm_population_density",
            *sorted(data_spec._AUDIT_ROLE_TOKENS),
            *sorted(data_spec._TARGET_ROLE_TOKENS),
            *sorted(data_spec._FORECAST_ROLE_TOKENS),
            *sorted(data_spec._ACTION_ROLE_TOKENS),
            *sorted(data_spec._CALENDAR_ROLE_TOKENS),
            *sorted(data_spec._ENVIRONMENT_ROLE_TOKENS),
            *sorted(data_spec._STATE_ROLE_TOKENS),
        ]
        stub_models = SimpleNamespace(predict_artifact=lambda *_a, **_k: {})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seq_dir = root / "seq_ci"
            tab_dir = root / "tab"
            EvolverTools._render_artifact_probe_template(
                seq_dir,
                "a" * 64,
                "sequence_nn",
                "seq_ci_alias",
                is_sequence=True,
                channel_independent=True,
                feature_schema={"role_semantic_exog": True, "role_semantic_future": True},
            )
            EvolverTools._render_artifact_probe_template(
                tab_dir,
                "b" * 64,
                "tabular_gbdt",
                "tab_alias",
                is_sequence=False,
                channel_independent=True,
                feature_schema={"role_semantic_exog": True, "role_semantic_future": True},
            )
            seq_mod = _load_generated_module(seq_dir / "predictor.py", mock_ecogym_models=stub_models)
            tab_mod = _load_generated_module(tab_dir / "predictor.py", mock_ecogym_models=stub_models)

            for role in all_roles:
                expected = _canonical_role_bucket(role)
                self.assertEqual(seq_mod._bucket(role), expected, f"seq template mismatch for role={role!r}")
                self.assertEqual(tab_mod._bucket(role), expected, f"tab template mismatch for role={role!r}")
            # Explicit high-impact domain checks
            self.assertEqual(seq_mod._bucket("resource"), "environment")
            self.assertEqual(seq_mod._bucket("population"), "state")
            self.assertEqual(tab_mod._bucket("treatment"), "action")
            self.assertEqual(tab_mod._bucket("ambient"), "environment")
            self.assertEqual(tab_mod._bucket("sensor"), "state")


class TestSegmentIdStandaloneAndProbeTemplates(unittest.TestCase):
    def test_prepare_standalone_train_data_sequence_preserves_segment_id_multivariate_and_ci(self) -> None:
        n = 16
        vals = np.column_stack([np.linspace(1.0, 2.0, n), np.linspace(3.0, 4.0, n)])
        seg_raw = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2], dtype=np.int64)
        seg_with_nan = np.array([0.0] * 8 + [np.nan] + [1.0] * 7, dtype=np.float64)
        prefix_items = [
            {
                "task_id": "t1",
                "stage": "calibration_fit_prefix",
                "columns": ["y1", "y2"],
                "values": vals,
                "segment_id": seg_raw,
                "step": "1h",
                "spec": {"targets": ["y1", "y2"], "horizons": [1, 6], "step": "1h", "season_steps": 24},
            },
            {
                "task_id": "t2",
                "stage": "calibration_fit_prefix",
                "columns": ["y1", "y2"],
                "values": vals + 1.0,
                "segment_id": seg_with_nan,
                "step": "1h",
                "spec": {"targets": ["y1", "y2"], "horizons": [1, 6], "step": "1h", "season_steps": 24},
            },
        ]

        # 1) Multivariate sequence payload
        multi_payload, is_ci_m, _ = EvolverTools._prepare_standalone_train_data(
            prefix_items, is_sequence=True, feature_schema={"channel_independent": False}
        )
        self.assertFalse(is_ci_m)
        self.assertIn("segment_id", multi_payload["tasks"]["t1"])
        self.assertIn("segment_id", multi_payload["tasks"]["t2"])
        np.testing.assert_array_equal(multi_payload["tasks"]["t1"]["segment_id"], seg_raw)
        self.assertEqual(multi_payload["tasks"]["t2"]["segment_id"].dtype, np.int64)
        self.assertEqual(int(multi_payload["tasks"]["t2"]["segment_id"][8]), -1)

        # 2) Channel-independent sequence payload (2 tasks x 2 targets = 4 histories & 4 segment_ids)
        ci_payload, is_ci, _ = EvolverTools._prepare_standalone_train_data(
            prefix_items, is_sequence=True, feature_schema={"channel_independent": True}
        )
        self.assertTrue(is_ci)
        self.assertEqual(len(ci_payload["histories"]), 4)
        self.assertIn("segment_ids", ci_payload)
        self.assertEqual(len(ci_payload["segment_ids"]), 4)
        np.testing.assert_array_equal(ci_payload["segment_ids"][0], seg_raw)
        np.testing.assert_array_equal(ci_payload["segment_ids"][1], seg_raw)
        self.assertEqual(int(ci_payload["segment_ids"][2][8]), -1)
        self.assertEqual(int(ci_payload["segment_ids"][3][8]), -1)

    def test_generated_probe_templates_extract_segment_id_from_attrs_and_column_fallback_with_tail_slice(
        self,
    ) -> None:
        seg = np.array([0, 0, 0, 0, 0, 1, 1, 1, 2, 2], dtype=np.int64)
        df = _FakeFrame(
            {"y": np.linspace(10.0, 19.0, 10), "x": np.linspace(1.0, 10.0, 10)},
            attrs={"segment_id": seg},
        )
        df_col_fallback = _FakeFrame(
            {
                "y": np.linspace(10.0, 19.0, 10),
                "x": np.linspace(1.0, 10.0, 10),
                "segment_id": np.array([0.0, 0.0, 0.0, 0.0, 0.0, np.nan, 1.0, 1.0, 2.0, 2.0]),
            },
            attrs={},
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # A) Multivariate sequence probe template
            seen_multi: list[dict[str, Any]] = []
            stub_multi = SimpleNamespace(
                predict_artifact=lambda _d, payload, **_k: (seen_multi.append(payload) or {"y": [19.0]})
            )
            EvolverTools._render_artifact_probe_template(
                root / "multi",
                "1" * 64,
                "sequence_nn",
                "m_alias",
                is_sequence=True,
                channel_independent=False,
                feature_schema={"shared_targets": ["y"], "shared_exog": ["x"]},
            )
            mod_m = _load_generated_module(root / "multi" / "predictor.py", mock_ecogym_models=stub_multi)
            pred_m = mod_m.Predictor({"targets": ["y"], "horizons": [1]})
            pred_m.forecast(df)
            self.assertEqual(len(seen_multi), 1)
            np.testing.assert_array_equal(seen_multi[0]["segment_id"], seg)

            # B) Channel-independent sequence probe template
            seen_ci: list[dict[str, Any]] = []
            stub_ci = SimpleNamespace(
                predict_artifact=lambda _d, payload, **_k: (seen_ci.append(payload) or {"y": [19.0]})
            )
            EvolverTools._render_artifact_probe_template(
                root / "ci",
                "2" * 64,
                "sequence_nn",
                "ci_alias",
                is_sequence=True,
                channel_independent=True,
                feature_schema={},
            )
            mod_ci = _load_generated_module(root / "ci" / "predictor.py", mock_ecogym_models=stub_ci)
            pred_ci = mod_ci.Predictor({"targets": ["y"], "horizons": [1]})
            pred_ci.forecast(df)
            pred_ci.forecast(df_col_fallback)
            np.testing.assert_array_equal(seen_ci[0]["segment_id"], seg)
            self.assertEqual(int(seen_ci[1]["segment_id"][5]), -1)

            # C) Tabular probe template reads history.attrs["segment_id"] cleanly
            seen_tab_x: list[np.ndarray] = []
            stub_tab = SimpleNamespace(
                predict_artifact=lambda _d, payload, **_k: (seen_tab_x.append(payload["X_test"]) or np.zeros(1))
            )
            EvolverTools._render_artifact_probe_template(
                root / "tab",
                "3" * 64,
                "tabular_gbdt",
                "tab_alias",
                is_sequence=False,
                channel_independent=True,
                feature_schema={},
            )
            mod_tab = _load_generated_module(root / "tab" / "predictor.py", mock_ecogym_models=stub_tab)
            pred_tab = mod_tab.Predictor({"targets": ["y"], "horizons": [1]})
            pred_tab.forecast(df)
            df_no_seg = df.copy()
            df_no_seg.attrs = {}
            pred_tab.forecast(df_no_seg)
            # With segment_id breaking at index 8 (2 rows in seg 2), lag features differ from unbroken 10-row run
            self.assertFalse(np.allclose(seen_tab_x[0], seen_tab_x[1]))

            # D) Custom artifact probe template slices segment_id to tail[-CONTEXT_LENGTH:]
            seen_custom: list[dict[str, Any]] = []
            stub_custom = SimpleNamespace(
                predict_artifact=lambda _d, payload, **_k: (seen_custom.append(payload) or {"y": [19.0]})
            )
            EvolverTools._render_custom_artifact_probe_template(
                root / "custom",
                "4" * 64,
                "sandbox_py",
                "custom_alias",
                context_length=4,
            )
            mod_c = _load_generated_module(root / "custom" / "predictor.py", mock_ecogym_models=stub_custom)
            pred_c = mod_c.Predictor({"targets": ["y"], "horizons": [1], "step": "1h"})
            pred_c.forecast(df)
            self.assertEqual(seen_custom[0]["history_tail"].shape, (4, 2))
            np.testing.assert_array_equal(seen_custom[0]["segment_id"], seg[-4:])
            # Fallback column path with tail slicing and NaN -> -1 coercion
            pred_c.forecast(df_col_fallback)
            np.testing.assert_array_equal(seen_custom[1]["segment_id"], np.array([1, 1, 2, 2], dtype=np.int64))


class TestRuntimeStructWarningsAndDirectives(unittest.TestCase):
    def test_build_structural_directives_matches_current_runtime_blackbox_warnings(self) -> None:
        pareto_src = (REPO_ROOT / "src" / "ecogym" / "evolution" / "pareto.py").read_text(encoding="utf-8")
        self.assertNotIn("结构衰减提醒", pareto_src)

        w_o2 = runtime_blackbox_warnings(
            {"quadratic_probe": {"is_quadratic": True, "ms_short": 1.0, "ms_long": 8.5, "ratio": 8.5}}
        )
        d_o2 = build_structural_directives(w_o2)
        self.assertTrue(any("推理提速" in d for d in d_o2))

        w_tab = runtime_blackbox_warnings({"tabular_calls": 60, "stage_steps": 10, "target_count": 2})
        d_tab = build_structural_directives(w_tab)
        self.assertTrue(any("表格推理批量化" in d for d in d_tab))

        w_tsfm = runtime_blackbox_warnings({"tsfm_dropoff": True, "tsfm_first_step_calls": 2})
        d_tsfm = build_structural_directives(w_tsfm)
        self.assertTrue(any("TSFM" in d for d in d_tsfm))

        w_fut = runtime_blackbox_warnings({"future_sensitivity": {"checked": True, "future_ignored": True}})
        d_fut = build_structural_directives(w_fut)
        self.assertTrue(any("已知未来" in d for d in d_fut))

    def test_run_evolver_source_populates_inc_struct_warnings_from_runtime_blackbox_warnings(self) -> None:
        evolver_src = (REPO_ROOT / "src" / "ecogym" / "evolution" / "evolver.py").read_text(encoding="utf-8")
        anchor = evolver_src.index("inc_struct_warnings: list[str] = []")
        snippet = evolver_src[anchor : anchor + 1500]
        self.assertIn("runtime_blackbox_warnings(rep)", snippet)
        self.assertIn("inc_struct_warnings.append(rw)", snippet)


class TestWebSearchDisabledGatesRegistryTools(unittest.TestCase):
    def test_disable_web_search_env_hides_and_blocks_hf_and_pypi_tools(self) -> None:
        bench = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = resolve("seed")
            mctx = SimpleNamespace(
                enabled=True,
                config=SimpleNamespace(
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                    model_acquire_enabled=True,
                ),
            )
            tools = EvolverTools(
                root=root / "t",
                incumbent=inc,
                names=("a",),
                tag="t",
                smoke=bench,
                others=(),
                runtime=None,  # type: ignore[arg-type]
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 300,
                usage=dict,
                event=lambda _k, _b: None,
                generation=1,
                model_context=mctx,
                model_acquire_enabled=True,
                web_search=True,
            )
            fake_hf = Mock(return_value=[])
            fake_pypi = Mock(return_value=[])
            with (
                patch.dict(os.environ, {"ECOGYM_DISABLE_WEB_SEARCH": "1"}),
                patch.object(episodes_search, "search_hf_hub", fake_hf),
                patch.object(episodes_search, "search_pypi", fake_pypi),
            ):
                cat_names = {t.name for t in tools.catalog()}
                self.assertNotIn("search_hf_hub", cat_names)
                self.assertNotIn("search_pypi", cat_names)

                with self.assertRaises(ToolError):
                    _execute_search_hf_hub(query="time series")
                with self.assertRaises(ToolError):
                    _execute_search_pypi(package_name="lightgbm")
                with self.assertRaises(ToolError):
                    tools.search_hf_hub(query="time series")
                with self.assertRaises(ToolError):
                    tools.search_pypi(package_name="lightgbm")

                fake_hf.assert_not_called()
                fake_pypi.assert_not_called()

                # Discovery must also omit registry tools when ECOGYM_DISABLE_WEB_SEARCH=1
                seen_tools: list[set[str]] = []

                def fake_agent(**kwargs: Any) -> Session:
                    seen_tools.append({t.name for t in kwargs["tools"]})
                    return Session("finished", 0, False, 1, 10, 10, 0, 0, 0, 0, "done", {}, {})

                traj = root / "traj"
                traj.mkdir()
                with (
                    patch("ecogym.evolution.evolver.make_gateway", return_value=Mock()),
                    patch("ecogym.evolution.evolver.run_agent", side_effect=fake_agent),
                ):
                    _discover_methods(
                        root=root / "disc",
                        trajectory=traj,
                        runtime=None,  # type: ignore[arg-type]
                        settings=EvolverSettings(minutes=4, tokens=400),
                        tasks=[bench.task],
                        benches={bench.task.id: bench},
                        limits=Limits(),
                        started=clock.now(),
                        cancel=None,
                        observe_search=Mock(),
                        model_context=mctx,
                    )
                self.assertEqual(len(seen_tools), 1)
                self.assertNotIn("search_hf_hub", seen_tools[0])
                self.assertNotIn("search_pypi", seen_tools[0])


class TestDeduplicatedFutureSensitivityWarning(unittest.TestCase):
    def test_check_candidate_emits_future_sensitivity_warning_only_once(self) -> None:
        frame = synthetic_frame(days=40)
        task = synthetic_task(id="syn.fut@1", horizons=(1, 2), known_future_roles=("action",))
        bench = synthetic_bench(task=task, frame=frame)
        obs = np.ones((2, 4), dtype=np.float64)
        ev = SimpleNamespace(
            predicted=obs + 0.1,
            stage=SimpleNamespace(observed=obs, weights=np.ones(2, dtype=np.float64), cells=()),
        )

        rep_ignored = {
            "status": "ok",
            "score": 0.1,
            "coverage": 1.0,
            "fit_seconds": 0.1,
            "seconds": 0.2,
            "errors": [],
            "stderr": "",
            "cells": [{"cell": "y@1", "skill": 0.1}],
            "future_sensitivity": {"checked": True, "future_ignored": True, "max_diff": 0.0},
        }
        inc_rep = {
            bench.task.id: {
                "status": "ok",
                "score": 0.0,
                "coverage": 1.0,
                "cells": [{"cell": "y@1", "skill": 0.0}],
            }
        }

        # Direct template_warnings still emits once by default
        direct = template_warnings({bench.task.id: rep_ignored}, inc_rep, main=bench.task.id)
        fut_direct = [w for w in direct if "未来" in w]
        self.assertEqual(len(fut_direct), 1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = resolve("seed")
            tools = EvolverTools(
                root=root,
                incumbent=inc,
                names=("a",),
                tag="t",
                smoke=bench,
                others=(),
                runtime=None,  # type: ignore[arg-type]
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 300,
                usage=dict,
                event=lambda _k, _b: None,
                generation=1,
            )
            cand_dir = tools.work / "candidates" / "a"
            (cand_dir / "template").mkdir(parents=True, exist_ok=True)
            (tools.work / "proposals").mkdir(parents=True, exist_ok=True)
            (cand_dir / "harness.toml").write_text('name = "a"\nsummary = "s"\n', encoding="utf-8")
            (cand_dir / "instructions.md").write_text("# A\n", encoding="utf-8")
            (cand_dir / "template" / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history, future=None): pass\n"
                "    def forecast(self, history, future=None): return {'y': [1.0, 1.0]}\n",
                encoding="utf-8",
            )
            (tools.work / "proposals" / "a.md").write_text("proposal\n", encoding="utf-8")
            with (
                patch.object(tools, "incumbent_smoke", return_value=inc_rep),
                patch.object(tools, "_judge_template", return_value={bench.task.id: rep_ignored}),
                patch.object(tools, "_get_cached_evals", return_value={bench.task.id: ev}),
                patch("ecogym.evolution.evolver.probe_future_sensitivity_warnings") as mock_probe,
            ):
                res = tools.check_candidate("a")
            mock_probe.assert_not_called()
            fut_warns = [w for w in res["warnings"] if "未来" in w]
            self.assertEqual(len(fut_warns), 1, f"expected 1 future warning, got {fut_warns}")
            self.assertIn(bench.task.id, fut_warns[0])


class TestSuiteEmptyDiagnosticBlockTightening(unittest.TestCase):
    def test_is_empty_diagnostic_block_distinguishes_denominators_from_numerators(self) -> None:
        self.assertFalse(_is_empty_diagnostic_block({"n_total": 100, "n_anomalies": 0, "violation_rate": 0.0}))
        self.assertFalse(_is_empty_diagnostic_block({"n_anomalies": 0, "n_missed": 0, "violation_rate": 0.0}))
        self.assertFalse(_is_empty_diagnostic_block({"n_samples": 50, "n_windows": 0, "violation_rate": 0.05}))
        self.assertFalse(_is_empty_diagnostic_block({"n": 10, "n_samples": 0, "violation_rate": 0.1}))
        self.assertFalse(_is_empty_diagnostic_block({"violation_rate": 0.25}))

        self.assertTrue(_is_empty_diagnostic_block({"n": 0, "violation_rate": float("nan")}))
        self.assertTrue(_is_empty_diagnostic_block({"n_samples": 0, "violation_rate": float("nan")}))
        self.assertTrue(_is_empty_diagnostic_block({"n_samples": 0, "n_pairs": 0}))

        # End-to-end extraction must NOT drop a valid 0% violation block with n_anomalies=0
        rate = extract_diagnostic_violation_rate(
            {"diagnostics": {"check_a": {"n_total": 100, "n_anomalies": 0, "violation_rate": 0.0}}}
        )
        self.assertEqual(rate, 0.0)


class TestVerifyHoldoutRequireProbes(unittest.TestCase):
    def test_verify_holdout_propagates_require_probes_to_episode_config_and_conditions(self) -> None:
        cfg = EvolveConfig(suite="s@1", generations=1, minutes=5.0, tokens=1000)
        cond_true = verify.holdout_conditions(cfg, require_probes=True)
        cond_false = verify.holdout_conditions(cfg, require_probes=False)
        self.assertTrue(cond_true["require_probes"])
        self.assertFalse(cond_false["require_probes"])
        self.assertNotEqual(cond_true, cond_false)
        self.assertFalse(verify._ran_under(cond_false, cond_true))
        self.assertTrue(verify._ran_under(cond_true, cond_true))

        task = synthetic_task(id="t_hold", probes=({"name": "p1", "expected_sign": 1},))
        bench = SimpleNamespace(task=task)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            traj_dir = root / "traj"
            traj_dir.mkdir()
            pred_path = traj_dir / "predictions.npz"
            pred_path.write_bytes(b"fake")
            pred_digest = hashlib.sha256(b"fake").hexdigest()

            h_dir = root / "h0"
            (h_dir / "template").mkdir(parents=True)
            (h_dir / "harness.toml").write_text('name = "h0"\nsummary = "h0"\n', encoding="utf-8")
            (h_dir / "instructions.md").write_text("# h0\n", encoding="utf-8")
            (h_dir / "template" / "predictor.py").write_text("class Predictor:\n pass\n", encoding="utf-8")
            h0 = Harness.load(h_dir)

            with Ledger(ledger_path) as ledger:
                ledger.append(
                    "evo:rp1",
                    "evolve_started",
                    {
                        "suite": {"id": "s@1", "digest": "d" * 64, "train": ["t_train"], "holdout": ["t_hold"]},
                        "seed": {"name": "h0", "digest": h0.digest},
                        "config": {"suite": "s@1", "harness": h0.digest},
                    },
                )
                ledger.append("evo:rp1", "evolve_finished", {"final": h0.digest, "adoptions": 0})

            seen_ep_configs: list[Any] = []
            seen_exp_conditions: list[dict[str, Any]] = []

            def fake_exposure_key(
                _b: Any, _h: str, _s: str, _k: str, *, conditions: dict[str, Any] | None = None
            ) -> str:
                seen_exp_conditions.append(dict(conditions or {}))
                return "exp:rp1"

            def fake_run_episode(ep_cfg: Any, ldg: Path, **_kwargs: Any) -> dict[str, Any]:
                seen_ep_configs.append(ep_cfg)
                eid = "ep:rp1"
                with Ledger(ldg) as l2:
                    l2.append(
                        eid,
                        "episode_started",
                        {"task": ep_cfg.task, "harness": ep_cfg.harness, "context": ep_cfg.context},
                    )
                    l2.append(eid, "episode_finished", {"trajectory": {"dir": str(traj_dir)}})
                return {
                    "episode": eid,
                    "status": "finished",
                    "score": 0.25,
                    "predictions": str(pred_path),
                    "scored": {
                        "status": "ok",
                        "rejudged": False,
                        "predictions_digest": pred_digest,
                        "judge_protocol": verify.judge_protocol_for(False),
                    },
                }

            fake_suite = SimpleNamespace(
                id="s@1",
                digest="d" * 64,
                train=("t_train",),
                holdout=("t_hold",),
                tasks=lambda kind: (task,) if kind == "holdout" else (),
                gates=SuiteGates(require_probes=True),
            )
            fake_probe_res = {
                "probe_status": "passed",
                "probe_pass_rate": 1.0,
                "probe_passed": True,
                "failed_probes": [],
            }
            with (
                patch.object(verify, "suite_spec", return_value=fake_suite),
                patch.object(verify, "versions", return_value=[("final", h0.digest)]),
                patch.object(verify, "holdout_leakage", return_value=[]),
                patch.object(verify, "_open", side_effect=lambda tid, out: out.setdefault(tid, bench)),
                patch.object(verify, "exposure_key", side_effect=fake_exposure_key),
                patch.object(verify, "run_episode", side_effect=fake_run_episode),
                patch.object(verify, "load_predictions", return_value=SimpleNamespace(score=0.25, cells=())),
                patch.object(verify, "_compare", return_value={"adopted": False, "reason": "same"}),
                patch.object(verify, "discover_runtime", return_value=SimpleNamespace(python=Path(sys.executable))),
                patch.object(verify, "extract_submission"),
                patch("ecogym.evolution.evolver.run_program_counterfactual_probes", return_value=fake_probe_res),
            ):
                verify.verify_holdout(ledger_path, "evo:rp1")

            self.assertEqual(len(seen_ep_configs), 1)
            self.assertTrue(seen_ep_configs[0].require_probes)
            self.assertEqual(len(seen_exp_conditions), 1)
            self.assertTrue(seen_exp_conditions[0]["require_probes"])


class TestP3StepUnitsVoiMinEpisodesAndDiagnosticScoping(unittest.TestCase):
    def test_custom_probe_template_step_units_supports_wks_and_week_aliases(self) -> None:
        stub = SimpleNamespace(predict_artifact=lambda *_a, **_k: {})
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "custom"
            EvolverTools._render_custom_artifact_probe_template(tdir, "a" * 64, "sandbox_py", "wk_alias")
            mod = _load_generated_module(tdir / "predictor.py", mock_ecogym_models=stub)
            for step_str, expected in (
                ("1w", 604800),
                ("1wk", 604800),
                ("1wks", 604800),
                ("2wks", 2 * 604800),
                ("1week", 604800),
                ("2weeks", 2 * 604800),
            ):
                self.assertEqual(mod._parse_step_seconds(step_str), expected, step_str)

    def test_auto_fast_track_voi_enforces_min_episodes(self) -> None:
        def _make_view(total_eps: int) -> dict[str, Any]:
            eps = [
                {
                    "role": "incumbent",
                    "harness": "inc",
                    "task": f"t{i % 2}",
                    "status": "finished",
                    "score": 0.30,
                    "scored_start": True,
                    "fast_track": False,
                    "predictions": f"p{i}.npz",
                    "score_status": "ok",
                }
                for i in range(total_eps)
            ]
            return {
                "incumbent": "inc",
                "rounds": [
                    {
                        "generation": 1,
                        "finished": True,
                        "incumbent": "inc",
                        "incumbent_after": "inc",
                        "episodes": eps,
                        "template_attribution": {
                            "arms": {
                                "incumbent": {
                                    "harness": "inc",
                                    "tasks": {
                                        "t0": {
                                            "template": {"status": "ok", "score": 0.30},
                                            "episode_over_template": 0.0,
                                        },
                                        "t1": {
                                            "template": {"status": "ok", "score": 0.30},
                                            "episode_over_template": 0.0,
                                        },
                                    },
                                }
                            }
                        },
                    }
                ],
            }

        # Only 2 episodes must NOT bypass min_episodes=8 via VOI branch
        view_2 = _make_view(2)
        self.assertFalse(_auto_fast_track_status(view_2, min_episodes=8, min_delta=0.005)[0])
        # Explicitly lowering min_episodes to 2 allows it
        self.assertTrue(_auto_fast_track_status(view_2, min_episodes=2, min_delta=0.005)[0])
        # With 8 episodes it passes min_episodes=8
        view_8 = _make_view(8)
        self.assertTrue(_auto_fast_track_status(view_8, min_episodes=8, min_delta=0.005)[0])

    def test_check_runtime_diagnostics_scoped_to_local_stage_only(self) -> None:
        bench = synthetic_bench()
        seen_calls: list[tuple[str, Any]] = []

        def fake_judge(_b: Any, _prog: Path, stage: str, _rt: Any, **kwargs: Any) -> tuple[dict[str, Any], Any]:
            seen_calls.append((stage, kwargs.get("check_runtime_diagnostics")))
            return (
                {"status": "ok", "score": 0.1, "coverage": 1.0, "seconds": 0.1, "errors": [], "cells": []},
                SimpleNamespace(predicted=np.zeros((1, 1)), stage=SimpleNamespace(observed=np.zeros((1, 1)), cells=())),
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = resolve("seed")
            tools = EvolverTools(
                root=root / "t",
                incumbent=inc,
                names=("a",),
                tag="t",
                smoke=bench,
                others=(),
                runtime=None,  # type: ignore[arg-type]
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 300,
                usage=dict,
                event=lambda _k, _b: None,
                generation=1,
            )
            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                tools._judge_template_stage(
                    inc.root / "template", root / "chk1", stage=LOCAL_STAGE, benches=[bench], cache={}, prefix="p"
                )
                tools._judge_template_stage(
                    inc.root / "template", root / "chk2", stage=PRE_LOCAL_STAGE, benches=[bench], cache={}, prefix="p"
                )
            self.assertEqual(seen_calls, [(LOCAL_STAGE, True), (PRE_LOCAL_STAGE, False)])

            seen_calls.clear()
            fake_rt = Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.executable).parent,),
                node_root=None,
                dsh=None,
            )
            with (
                patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge),
                patch("ecogym.evolution.evolver.calibration_pre_stage", return_value=((0, 10), object())),
            ):
                _warm_incumbent_evals(
                    incumbent=inc,
                    tasks=[bench.task],
                    benches={bench.task.id: bench},
                    runtime=fake_rt,
                    limits=Limits(),
                    workers=1,
                    cancel=None,
                    shared_judged={},
                    shared_evals={},
                    local_evals=None,
                    pre_evals=None,
                )
            self.assertEqual(seen_calls, [(LOCAL_STAGE, True), (PRE_LOCAL_STAGE, False)])

        # Verify all 3 loop.py SCORED_STAGE calls explicitly pass check_runtime_diagnostics=False
        loop_src = (REPO_ROOT / "src" / "ecogym" / "evolution" / "loop.py").read_text(encoding="utf-8")
        self.assertGreaterEqual(loop_src.count("check_runtime_diagnostics=False"), 3)
        evo = Evolution.__new__(Evolution)
        evo.config = EvolveConfig(suite="s", generations=1, minutes=5.0, tokens=1000, concurrency=1)
        evo.cancel = MagicMock(is_set=lambda: False)
        evo._model_tools_enabled = lambda: False  # type: ignore[method-assign]
        evo._ensure_model_context = lambda: None  # type: ignore[method-assign]
        seen_loop_calls: list[tuple[str, Any]] = []

        def fake_loop_judge(_b: Any, _prog: Path, stage: str, _rt: Any, **kwargs: Any) -> tuple[dict[str, Any], Any]:
            seen_loop_calls.append((stage, kwargs.get("check_runtime_diagnostics")))
            return (
                {"status": "ok", "score": 0.2, "coverage": 1.0, "origins": 4, "seconds": 0.1},
                SimpleNamespace(predicted=np.zeros((1, 1)), stage=SimpleNamespace(observed=np.zeros((1, 1)), cells=())),
            )

        refs: dict[str, dict[str, Any]] = {"k1": {}}
        with (
            patch("ecogym.evolution.loop.discover_runtime", return_value=None),
            patch("ecogym.evolution.loop.judge_program", side_effect=fake_loop_judge),
            patch("ecogym.evolution.loop._forecast_fingerprint", return_value="fp"),
            patch("ecogym.evolution.loop._horizon_scores", return_value={1: 0.2}),
        ):
            evo._replay_templates({"k1": (bench, Path("."))}, refs, clock.now())
        self.assertEqual(seen_loop_calls, [(SCORED_STAGE, False)])


if __name__ == "__main__":
    unittest.main()
