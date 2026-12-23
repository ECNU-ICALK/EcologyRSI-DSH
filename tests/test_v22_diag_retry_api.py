"""V22 regression tests for:

1. P1 Bug #3: ``summarize_diagnostics`` & ``aggregate_diagnostic_summaries`` per-check ``by_check`` breakdown
   (``src/ecogym/evaluation/suite.py``).
2. P2 Bug #4: ``timed_out_empty`` retry discovery inheritance and post-bootstrap Gen 1 discovery reuse
   (``src/ecogym/evolution/loop.py``).
3. P2 Bug #5: Bootstrap evolver transcript observability API after Gen 1..N rounds exist
   (``src/ecogym/evolution/process.py`` & ``src/ecogym/service.py``).
"""

from __future__ import annotations

import gzip
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.domains.microcosm.control_expert import ECOLOGY_DIAGNOSTIC
from ecogym.evaluation.harness import Evaluation, StageData
from ecogym.evaluation.probes import evaluate_diagnostics
from ecogym.evaluation.suite import (
    aggregate_diagnostic_summaries,
    extract_diagnostic_violation_rate,
    summarize_diagnostics,
)
from ecogym.evolution.evolver import (
    EvolverSettings,
    _aggregate_diagnostic_summaries,
    _format_diagnostic_by_check,
    evaluate_program_diagnostics,
)
from ecogym.evolution.fold import fold, round_discovery
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    Snapshot,
    State,
    _bootstrap_completed_discovery,
    _extract_reusable_discovery,
)
from ecogym.evolution.process import evolver_session, parse_evolver_selector
from ecogym.harness import Harness
from ecogym.kernel.ledger import Ledger
from ecogym.service import ApiError, Service, make_server
from ecogym.task.spec import Cell
from ecogym.task.suite import SuiteGates


def _write_transcript(traj_dir: Path, prompt_text: str, reply_text: str) -> None:
    traj_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "seq": 1,
        "at": "2026-12-20T12:10:00Z",
        "path": "/v1/chat/completions",
        "status": 200,
        "model": "deepseek-official/deepseek-chat",
        "request": {
            "messages": [{"role": "user", "content": prompt_text}],
        },
        "reply": {
            "message": {"role": "assistant", "content": reply_text},
            "finish_reason": "stop",
        },
    }
    with gzip.open(traj_dir / "llm_calls.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def _make_harness(root: Path, name: str, code: str = "x = 1\n") -> Harness:
    hdir = root / name
    (hdir / "template").mkdir(parents=True, exist_ok=True)
    (hdir / "harness.toml").write_text(f'name = "{name}"\nsummary = "{name}"\n', encoding="utf-8")
    (hdir / "instructions.md").write_text(f"# {name}\n", encoding="utf-8")
    (hdir / "template" / "predictor.py").write_text(code, encoding="utf-8")
    return Harness.load(hdir)


class _FakeOrigins:
    """Minimal Origins-compatible stub for testing real declarative diagnostic emitters without pandas."""

    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self._arrays = arrays
        self.columns = tuple(arrays.keys())
        self._frame = SimpleNamespace(columns=self.columns)
        self.has_labels = False

    def past(self, col: str, lag: int = 0) -> np.ndarray:
        assert lag == 0
        return self._arrays[col]


class TestDiagnosticSubCheckBreakdown(unittest.TestCase):
    """P1 Bug #3: ``summarize_diagnostics`` exposes exact per-check ``by_check`` breakdown."""

    def test_microcosm_ecology_by_check_breakdown_and_ordering(self) -> None:
        report = {
            "count": 1,
            "diagnostics": {
                "microcosm.ecology@1": {
                    "id": "microcosm.ecology@1",
                    "pre_clip_bounds": {
                        "n": 1000,
                        "below_lo_count": 0,
                        "above_hi_count": 0,
                        "violation_count": 0,
                        "violation_rate": 0.0,
                        "passed": True,
                    },
                    "post_clip_bounds": {
                        "n": 1000,
                        "violation_count": 0,
                        "violation_rate": 0.0,
                        "passed": True,
                    },
                    "pre_clip_zero_inoculation": {
                        "n_uninoculated": 400,
                        "violation_count": 78,
                        "violation_rate": 78 / 400,
                        "max_abs_error": 1.42,
                        "passed": False,
                    },
                    "post_clip_zero_inoculation": {
                        "n_uninoculated": 400,
                        "violation_count": 78,
                        "violation_rate": 78 / 400,
                        "passed": False,
                    },
                    "log_total_density": {"rmse": 0.25, "skill": 0.31},
                    "horizons": {
                        1: {
                            "pre_clip_zero_inoculation": {
                                "n_uninoculated": 100,
                                "violation_count": 50,
                                "violation_rate": 0.5,
                                "passed": False,
                            }
                        }
                    },
                    "passed": False,
                }
            },
        }

        summary = summarize_diagnostics(report, task_id="microcosm.b1.control@2")
        self.assertIsNotNone(summary)
        assert summary is not None

        # Existing top-level & per-diagnostic keys preserved 100%.
        self.assertEqual(summary["count"], 1)
        self.assertFalse(summary["passed"])
        self.assertAlmostEqual(summary["violation_rate"], 0.195, places=6)
        self.assertAlmostEqual(extract_diagnostic_violation_rate(report) or 0.0, 0.195, places=6)
        diag_entry = summary["by_diagnostic"]["microcosm.ecology@1"]
        self.assertFalse(diag_entry["passed"])
        self.assertAlmostEqual(diag_entry["violation_rate"], 0.195, places=6)

        # New by_check schema: descending by violation_rate, post_clip & horizons excluded.
        by_check = summary["by_check"]
        self.assertEqual(list(by_check.keys()), ["pre_clip_zero_inoculation", "pre_clip_bounds"])
        self.assertEqual(
            by_check["pre_clip_zero_inoculation"],
            {
                "violations": 78,
                "total": 400,
                "violation_rate": 0.195,
                "tasks": ["microcosm.b1.control@2"],
            },
        )
        self.assertEqual(
            by_check["pre_clip_bounds"],
            {
                "violations": 0,
                "total": 1000,
                "violation_rate": 0.0,
                "tasks": [],
            },
        )
        self.assertEqual(diag_entry["by_check"], by_check)

    def test_empty_subcheck_is_excluded_and_domain_neutrality_preserved(self) -> None:
        suite_src = (Path(__file__).resolve().parents[1] / "src" / "ecogym" / "evaluation" / "suite.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("n_uninoculated", suite_src)

        report = {
            "diagnostics": {
                "microcosm.ecology@1": {
                    "passed": True,
                    "pre_clip_bounds": {"n": 200, "violation_count": 0, "violation_rate": 0.0, "passed": True},
                    "pre_clip_zero_inoculation": {
                        "n_uninoculated": 0,
                        "violation_count": 0,
                        "violation_rate": float("nan"),
                        "passed": True,
                    },
                }
            }
        }
        summary = summarize_diagnostics(report)
        assert summary is not None
        self.assertEqual(list(summary["by_check"].keys()), ["pre_clip_bounds"])
        self.assertEqual(summary["by_check"]["pre_clip_bounds"]["total"], 200)

    def test_multi_domain_emitters_no_double_counting_and_tie_break_sorting(self) -> None:
        report = {
            "diagnostics": {
                "aquatics.water_physics@1": {
                    "passed": False,
                    "pre_clip_water_physics": {
                        "n": 500,
                        "violation_count": 10,
                        "violation_rate": 0.02,
                        "passed": False,
                    },
                    "post_clip_water_physics": {"n": 500, "violation_count": 0, "violation_rate": 0.0, "passed": True},
                    "violation_count": 10,
                    "violation_rate": 0.02,
                },
                "bioreactor.nitrification@1": {
                    "passed": False,
                    "pre_clip_bounds": {"n": 300, "violation_count": 6, "violation_rate": 0.02, "passed": False},
                    "pre_clip_do_bounds": {"n": 100, "violation_count": 6, "violation_rate": 0.06, "passed": False},
                    "pre_clip_nh4_bounds": {"n": 100, "violation_count": 0, "violation_rate": 0.0, "passed": True},
                    "pre_clip_no3_bounds": {"n": 100, "violation_count": 0, "violation_rate": 0.0, "passed": True},
                    "post_clip_bounds": {"n": 300, "violation_count": 0, "violation_rate": 0.0, "passed": True},
                    "violation_count": 6,
                    "violation_rate": 0.02,
                },
                "bounds@1": {
                    "passed": False,
                    "targets": {
                        "air_temp": {
                            "raw": {"n": 200, "violation_count": 4, "violation_rate": 0.02, "passed": False},
                            "clipped": {"n": 200, "violation_count": 0, "violation_rate": 0.0, "passed": True},
                        },
                        "co2": {
                            "raw": {"n": 200, "violation_count": 0, "violation_rate": 0.0, "passed": True},
                            "clipped": {"n": 200, "violation_count": 0, "violation_rate": 0.0, "passed": True},
                        },
                    },
                },
                "flat_custom_diag": {"passed": False, "violation_rate": 0.05},
            }
        }
        summary = summarize_diagnostics(report, task_id="t_mix")
        assert summary is not None
        by_check = summary["by_check"]

        # Wrapper top-level keys must NOT be duplicated when child checks exist.
        self.assertNotIn("aquatics.water_physics@1", by_check)
        self.assertNotIn("bioreactor.nitrification@1", by_check)
        self.assertIn("flat_custom_diag", by_check)

        # Sorting: descending violation_rate -> descending violations -> ascending name.
        # At 0.02: pre_clip_water_physics (10) > pre_clip_bounds (6) > targets.air_temp.raw (4).
        # At 0.0: alphabetical: pre_clip_nh4_bounds, pre_clip_no3_bounds, targets.co2.raw.
        self.assertEqual(
            list(by_check.keys()),
            [
                "pre_clip_do_bounds",
                "flat_custom_diag",
                "pre_clip_water_physics",
                "pre_clip_bounds",
                "targets.air_temp.raw",
                "pre_clip_nh4_bounds",
                "pre_clip_no3_bounds",
                "targets.co2.raw",
            ],
        )
        self.assertEqual(by_check["pre_clip_do_bounds"]["violations"], 6)
        self.assertEqual(by_check["pre_clip_do_bounds"]["total"], 100)
        self.assertEqual(by_check["targets.air_temp.raw"]["tasks"], ["t_mix"])
        self.assertEqual(by_check["targets.co2.raw"]["tasks"], [])

    def test_aggregate_diagnostic_summaries_pools_counts_across_tasks(self) -> None:
        d_mc1 = summarize_diagnostics(
            {
                "diagnostics": {
                    "microcosm.ecology@1": {
                        "passed": False,
                        "pre_clip_bounds": {"n": 1000, "violation_count": 0, "violation_rate": 0.0, "passed": True},
                        "pre_clip_zero_inoculation": {
                            "n_uninoculated": 400,
                            "violation_count": 78,
                            "violation_rate": 78 / 400,
                            "passed": False,
                        },
                    }
                }
            }
        )
        d_mc2 = summarize_diagnostics(
            {
                "diagnostics": {
                    "microcosm.ecology@1": {
                        "passed": False,
                        "pre_clip_bounds": {"n": 1000, "violation_count": 5, "violation_rate": 0.005, "passed": False},
                        "pre_clip_zero_inoculation": {
                            "n_uninoculated": 600,
                            "violation_count": 22,
                            "violation_rate": 22 / 600,
                            "passed": False,
                        },
                    }
                }
            }
        )
        d_gh = summarize_diagnostics(
            {
                "diagnostics": {
                    "greenhouse.psychrometrics@1": {
                        "passed": False,
                        "pre_clip_thermodynamics": {
                            "n": 500,
                            "violation_count": 10,
                            "violation_rate": 0.02,
                            "passed": False,
                        },
                    }
                }
            }
        )
        assert d_mc1 is not None and d_mc2 is not None and d_gh is not None
        agg = aggregate_diagnostic_summaries({"mc_b1": d_mc1, "mc_b2": d_mc2, "gh_cuc": d_gh})
        assert agg is not None

        self.assertEqual(agg["tasks"], 3)
        self.assertFalse(agg["passed"])
        self.assertAlmostEqual(agg["max_violation_rate"], 0.195, places=6)
        self.assertEqual(set(agg["nonzero_tasks"].keys()), {"mc_b1", "mc_b2", "gh_cuc"})
        self.assertEqual(
            list(agg["by_check"].keys()),
            ["pre_clip_zero_inoculation", "pre_clip_thermodynamics", "pre_clip_bounds"],
        )
        self.assertEqual(
            agg["by_check"]["pre_clip_zero_inoculation"],
            {"violations": 100, "total": 1000, "violation_rate": 0.1, "tasks": ["mc_b1", "mc_b2"]},
        )
        self.assertEqual(
            agg["by_check"]["pre_clip_thermodynamics"],
            {"violations": 10, "total": 500, "violation_rate": 0.02, "tasks": ["gh_cuc"]},
        )
        self.assertEqual(
            agg["by_check"]["pre_clip_bounds"],
            {"violations": 5, "total": 2000, "violation_rate": 0.0025, "tasks": ["mc_b2"]},
        )

    def test_real_ecology_diagnostic_emitter_end_to_end(self) -> None:
        n = 10
        origins = _FakeOrigins(
            {
                "log_sp1": np.zeros(n, dtype=np.float64),
                "inoc_sp1_frac": np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float64),
            }
        )
        cell = Cell(target="log_sp1", horizon=1)
        stage = StageData(
            name="model_selection",
            origins=origins,  # type: ignore[arg-type]
            cells=(cell,),
            observed=np.zeros((1, n)),
            baseline=np.zeros((1, n)),
            blocks=np.zeros(n, dtype=int),
            scales=np.ones(1),
            weights=np.ones(1),
        )
        # Raw predictions stay in [0, 8] (0 bounds violations), but 2 of 4 uninoculated wells predict > 0.
        raw_pred = np.array([[0.25, 0.15, 0.0, 0.0, 2.0, 2.5, 3.0, 3.1, 2.8, 2.9]])
        ev = Evaluation(
            genome=SimpleNamespace(name="cand"),  # type: ignore[arg-type]
            stage=stage,
            predicted=np.clip(raw_pred, 0.0, 8.0),
            clipped=np.zeros(1, dtype=int),
            raw_predicted=raw_pred,
        )
        diag_rep = evaluate_diagnostics(ev, [{"id": ECOLOGY_DIAGNOSTIC.id, "lo": 0.0, "hi": 8.0, "zero_tol": 1e-6}])
        summary = summarize_diagnostics(diag_rep, task_id="microcosm.b1.control@2")
        assert summary is not None
        self.assertFalse(summary["passed"])
        self.assertEqual(list(summary["by_check"].keys()), ["pre_clip_zero_inoculation", "pre_clip_bounds"])
        self.assertEqual(summary["by_check"]["pre_clip_zero_inoculation"]["violations"], 2)
        self.assertEqual(summary["by_check"]["pre_clip_zero_inoculation"]["total"], 4)
        self.assertAlmostEqual(summary["by_check"]["pre_clip_zero_inoculation"]["violation_rate"], 0.5, places=6)
        self.assertEqual(summary["by_check"]["pre_clip_zero_inoculation"]["tasks"], ["microcosm.b1.control@2"])
        self.assertEqual(summary["by_check"]["pre_clip_bounds"]["violations"], 0)
        self.assertEqual(summary["by_check"]["pre_clip_bounds"]["total"], 10)
        self.assertEqual(summary["by_check"]["pre_clip_bounds"]["violation_rate"], 0.0)
        self.assertEqual(summary["by_check"]["pre_clip_bounds"]["tasks"], [])

    def test_cross_branch_suite_and_evolver_diagnostic_pipeline(self) -> None:
        """Cross-branch integration: evaluate_program_diagnostics -> aggregate -> _format_diagnostic_by_check."""

        n = 10
        origins = _FakeOrigins(
            {
                "log_sp1": np.zeros(n, dtype=np.float64),
                "inoc_sp1_frac": np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float64),
            }
        )
        cell = Cell(target="log_sp1", horizon=1)
        stage = StageData(
            name="model_selection",
            origins=origins,  # type: ignore[arg-type]
            cells=(cell,),
            observed=np.zeros((1, n)),
            baseline=np.zeros((1, n)),
            blocks=np.zeros(n, dtype=int),
            scales=np.ones(1),
            weights=np.ones(1),
        )
        raw_pred = np.array([[0.25, 0.15, 0.0, 0.0, 2.0, 2.5, 3.0, 3.1, 2.8, 2.9]])
        ev = Evaluation(
            genome=SimpleNamespace(name="cand"),  # type: ignore[arg-type]
            stage=stage,
            predicted=np.clip(raw_pred, 0.0, 8.0),
            clipped=np.zeros(1, dtype=int),
            raw_predicted=raw_pred,
        )
        diag_cfg = [{"id": ECOLOGY_DIAGNOSTIC.id, "lo": 0.0, "hi": 8.0, "zero_tol": 1e-6}]
        fake_bench = SimpleNamespace(
            task=SimpleNamespace(id="microcosm.b1.control@2", diagnostics=diag_cfg),
            evaluate_diagnostics=lambda evaluation: evaluate_diagnostics(evaluation, diag_cfg),
        )
        dsum = evaluate_program_diagnostics(fake_bench, ev)  # type: ignore[arg-type]
        assert dsum is not None
        self.assertEqual(dsum["diagnostic_status"], "ok")
        self.assertEqual(dsum["by_check"]["pre_clip_zero_inoculation"]["tasks"], ["microcosm.b1.control@2"])

        # Nested-only by_diagnostic fallback & mixed counted + countless check aggregation stay 100% aligned.
        by_task = {
            "microcosm.b1.control@2": dsum,
            "nested_only_task": {
                "count": 1,
                "passed": False,
                "violation_rate": 0.15,
                "by_diagnostic": {
                    "custom@1": {
                        "passed": False,
                        "violation_rate": 0.15,
                        "by_check": {
                            "pre_clip_bounds": {"violations": 0, "total": 0, "violation_rate": 0.15, "tasks": []},
                        },
                    }
                },
            },
        }
        agg_suite = aggregate_diagnostic_summaries(by_task)
        agg_evolver = _aggregate_diagnostic_summaries(by_task)
        self.assertEqual(agg_evolver, agg_suite)
        assert agg_evolver is not None
        self.assertAlmostEqual(agg_evolver["by_check"]["pre_clip_zero_inoculation"]["violation_rate"], 0.5, places=6)
        # Countless positive violation_rate (0.15) must NOT be zeroed out by counted 0/10 on another task.
        self.assertAlmostEqual(agg_evolver["by_check"]["pre_clip_bounds"]["violation_rate"], 0.15, places=6)
        self.assertEqual(agg_evolver["by_check"]["pre_clip_bounds"]["tasks"], ["nested_only_task"])

        clause, hint, tag = _format_diagnostic_by_check(agg_evolver)
        self.assertIn("pre_clip_zero_inoculation=50.0%", clause)
        self.assertIn("pre_clip_bounds=15.0%", clause)
        self.assertIn("NaN", hint)
        self.assertIn("spec['bounds']", hint)
        self.assertEqual(tag, ", pre_clip_zero_inoculation=50.0%")


class TestTimedOutEmptyRetryDiscoveryInheritance(unittest.TestCase):
    """P2 Bug #4: ``timed_out_empty`` retry forwards completed discovery and post-bootstrap Gen 1 reuses it."""

    def _make_evo(self, root: Path, *, relay_stages: int = 1) -> tuple[Evolution, Harness, Snapshot]:
        seed = _make_harness(root, "seed")
        task1 = SimpleNamespace(id="domain_a.t1@1", dataset="ds_a", diagnostics=(), probes=())
        task2 = SimpleNamespace(id="domain_b.t2@1", dataset="ds_b", diagnostics=(), probes=())
        suite = SimpleNamespace(
            id="s_test@1",
            title="test",
            train=(task1.id, task2.id),
            holdout=(),
            gates=SuiteGates(),
            tasks=lambda split: [task1, task2] if split == "train" else [],
        )
        ledger_path = root / "ledger.sqlite3"
        config = EvolveConfig(
            suite="s_test@1",
            harness=seed.digest,
            generations=3,
            candidates=2,
            repeats=1,
            minutes=5.0,
            tokens=1000,
            evolver_minutes=40.0,
            evolver_tokens=100_000,
            model="deepseek-official/deepseek-chat",
            method_research="autonomous",
            relay_stages=relay_stages,
            relay_candidates=2,
            relay_batch=1,
        )
        with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
            evo = Evolution(config, ledger_path)
        snap = Snapshot(until=0, guidance={task1.id: "g1", task2.id: "g2"})
        return evo, seed, snap

    def test_timed_out_empty_retry_forwards_completed_discovery_and_preserves_round_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evo, seed, snap = self._make_evo(root)
            calls: list[dict] = []

            def fake_run_evolver(**kwargs):
                calls.append(
                    {
                        "allow_discovery": kwargs.get("allow_discovery"),
                        "inherited_discovery": kwargs.get("inherited_discovery"),
                        "reasoning_effort": kwargs["settings"].reasoning_effort,
                    }
                )
                if len(calls) == 1:
                    return {
                        "session": {
                            "status": "timeout",
                            "seconds": 2400.0,
                            "tokens": 5000,
                            "metered_tokens": 2000,
                            "llm_calls": 10,
                            "answered_calls": 10,
                            "failed_calls": 0,
                            "stalled_seconds": 0.0,
                            "final_text": "timed out after discovery",
                        },
                        "candidates": [],
                        "method_research": {
                            "mode": "autonomous",
                            "search_available": True,
                            "discovery_web_search_calls": 8,
                            "discovery": {
                                "status": "complete",
                                "records": [{"source": "https://arxiv.org/abs/2304.08424", "family": "tide"}],
                                "search_leads": [{"query": "tide exog", "sources": []}],
                                "acquired_resources": [{"kind": "package", "name": "neuralforecast"}],
                                "session": {"seconds": 180.0, "stalled_seconds": 0.0},
                                "builder_started_at": 12345.0,
                                "handoff_sha256": "abc123",
                            },
                        },
                    }
                inh = kwargs.get("inherited_discovery")
                return {
                    "session": {
                        "status": "finished",
                        "seconds": 900.0,
                        "tokens": 3000,
                        "metered_tokens": 1200,
                        "llm_calls": 6,
                        "answered_calls": 6,
                        "failed_calls": 0,
                        "stalled_seconds": 0.0,
                        "final_text": "proposed candidate on retry",
                    },
                    "candidates": [{"name": "a", "status": "proposed"}],
                    "method_research": {
                        "mode": "autonomous",
                        "search_available": True,
                        "discovery_web_search_calls": 0,
                        **({"inherited_discovery": dict(inh)} if inh is not None else {}),
                    },
                }

            settings = EvolverSettings(
                minutes=40.0,
                tokens=100_000,
                model="deepseek-official/deepseek-chat",
                candidates=2,
                reasoning_effort="high",
            )
            with Ledger(evo.ledger_path) as ledger:
                ledger.append("evo:retry1", "evolve_started", {"seed": {"digest": seed.digest}, "config": {}})
                ledger.append("evo:retry1", "round_started", {"generation": 1, "incumbent": seed.digest})
            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=fake_run_evolver),
                patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
            ):
                outcome = evo._run_evolver_session(
                    "evo:retry1",
                    1,
                    seed,
                    {"rounds": []},
                    snap,
                    settings=settings,
                    relay_stage=1,
                    allow_discovery=True,
                )
            evo._log_evolver_finished("evo:retry1", 1, outcome, relay_stage=1, model="test-model")

            self.assertEqual(len(calls), 2)
            # Attempt 1 ran discovery at high effort.
            self.assertTrue(calls[0]["allow_discovery"])
            self.assertIsNone(calls[0]["inherited_discovery"])
            self.assertEqual(calls[0]["reasoning_effort"], "high")
            # Attempt 2 stepped down effort, disabled re-discovery, and inherited Attempt 1's discovery.
            self.assertFalse(calls[1]["allow_discovery"])
            self.assertNotEqual(calls[1]["reasoning_effort"], "high")
            inh_arg = calls[1]["inherited_discovery"]
            self.assertIsNotNone(inh_arg)
            assert inh_arg is not None
            self.assertEqual(inh_arg["status"], "complete")
            self.assertEqual(inh_arg["records"][0]["family"], "tide")
            self.assertEqual(inh_arg["acquired_resources"][0]["name"], "neuralforecast")
            # Session-bound fields must be stripped before forwarding.
            self.assertNotIn("session", inh_arg)
            self.assertNotIn("builder_started_at", inh_arg)
            self.assertNotIn("handoff_sha256", inh_arg)

            # Final outcome preserves both inherited_discovery and discovery so round_discovery() stays intact.
            self.assertEqual(outcome["method_research"]["inherited_discovery"]["status"], "complete")
            self.assertEqual(outcome["method_research"]["discovery"]["status"], "complete")

            view = evo.view("evo:retry1")
            r1 = view["rounds"][-1]
            rd = round_discovery(r1)
            self.assertIsNotNone(rd)
            assert rd is not None
            self.assertEqual(rd["records"][0]["family"], "tide")

            # Ledger event for ev[0] rerun retains its method_research provenance too.
            with Ledger(evo.ledger_path) as ledger:
                ev_events = [e.body for e in ledger.events("evo:retry1") if e.kind == "evolver_finished"]
            self.assertEqual(len(ev_events), 2)
            self.assertTrue(ev_events[0]["rerun"])
            self.assertEqual(ev_events[0]["method_research"]["discovery"]["status"], "complete")

    def test_timed_out_empty_retry_on_stage2_keeps_stage1_inherited_discovery_without_promoting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evo, seed, snap = self._make_evo(root)
            calls: list[dict] = []
            stage1_disc = {
                "status": "partial",
                "records": [{"source": "https://example.test/s1", "family": "arx"}],
                "search_leads": [],
            }

            def fake_run_evolver(**kwargs):
                calls.append(
                    {
                        "allow_discovery": kwargs.get("allow_discovery"),
                        "inherited_discovery": kwargs.get("inherited_discovery"),
                    }
                )
                if len(calls) == 1:
                    return {
                        "session": {
                            "status": "timeout",
                            "seconds": 2100.0,
                            "tokens": 4000,
                            "metered_tokens": 1500,
                            "llm_calls": 8,
                            "answered_calls": 8,
                            "failed_calls": 0,
                            "stalled_seconds": 0.0,
                            "final_text": "stage 2 timed out",
                        },
                        "candidates": [],
                        "method_research": {"mode": "autonomous", "inherited_discovery": dict(stage1_disc)},
                    }
                return {
                    "session": {
                        "status": "finished",
                        "seconds": 800.0,
                        "tokens": 2000,
                        "metered_tokens": 900,
                        "llm_calls": 4,
                        "answered_calls": 4,
                        "failed_calls": 0,
                        "stalled_seconds": 0.0,
                        "final_text": "stage 2 retry done",
                    },
                    "candidates": [{"name": "a", "status": "proposed"}],
                    "method_research": {
                        "mode": "autonomous",
                        "inherited_discovery": dict(kwargs["inherited_discovery"]),
                    },
                }

            settings = EvolverSettings(
                minutes=35.0,
                tokens=100_000,
                model="deepseek-official/deepseek-chat",
                candidates=2,
                reasoning_effort="high",
            )
            with Ledger(evo.ledger_path) as ledger:
                ledger.append("evo:retry2", "evolve_started", {"seed": {"digest": seed.digest}, "config": {}})
                ledger.append("evo:retry2", "round_started", {"generation": 1, "incumbent": seed.digest})
            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=fake_run_evolver),
                patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
            ):
                outcome = evo._run_evolver_session(
                    "evo:retry2",
                    1,
                    seed,
                    {"rounds": []},
                    snap,
                    settings=settings,
                    relay_stage=2,
                    allow_discovery=False,
                    inherited_discovery=stage1_disc,
                )

            self.assertEqual(len(calls), 2)
            self.assertFalse(calls[1]["allow_discovery"])
            self.assertEqual(calls[1]["inherited_discovery"]["records"][0]["family"], "arx")
            # Stage 2 did not originate the discovery, so it keeps inherited_discovery only (no duplicate discovery).
            self.assertNotIn("discovery", outcome["method_research"])
            self.assertEqual(outcome["method_research"]["inherited_discovery"]["records"][0]["family"], "arx")

    def test_extract_reusable_discovery_rejects_unavailable_and_crashed_empty(self) -> None:
        unavail = {"method_research": {"discovery": {"status": "search_unavailable", "records": []}}}
        self.assertIsNone(_extract_reusable_discovery(unavail))
        self.assertIsNone(
            _extract_reusable_discovery(
                {
                    "method_research": {
                        "discovery": {
                            "status": "no_matched_sources",
                            "records": [],
                            "search_leads": [],
                            "error": "AgentCrashed: boom",
                        }
                    }
                }
            )
        )
        valid = _extract_reusable_discovery(
            {
                "method_research": {
                    "discovery": {
                        "status": "complete",
                        "records": [{"source": "https://example.test/ok"}],
                        "session": {"seconds": 100.0},
                    }
                }
            }
        )
        self.assertIsNotNone(valid)
        assert valid is not None
        self.assertNotIn("session", valid)
        self.assertEqual(valid["status"], "complete")

    def test_non_graduated_bootstrap_discovery_reused_in_gen1_while_gen2_refresh_intact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evo, seed, snap = self._make_evo(root, relay_stages=2)
            boot_disc = {
                "status": "complete",
                "records": [
                    {"source": "https://arxiv.org/abs/2304.08424", "family": "tide", "lane": "competitive"},
                    {"source": "https://example.test/arx", "family": "arx", "lane": "practical"},
                ],
                "search_leads": [],
                "recent_competitive": 1,
                "practical": 1,
                "session": {"seconds": 210.0},
            }
            # Simulate Run #2: Boot 1 completed full discovery, Boot 2 had none, bootstrap did not graduate.
            with Ledger(evo.ledger_path) as ledger:
                ledger.append("evo:b2g1", "evolve_started", {"seed": {"digest": seed.digest}, "config": {}})
                ledger.append(
                    "evo:b2g1",
                    "bootstrap_step_started",
                    {"step": 1, "max_steps": 3, "incumbent": seed.digest},
                )
                ledger.append(
                    "evo:b2g1",
                    "evolver_finished",
                    {
                        "generation": 1,
                        "bootstrap_step": 1,
                        "status": "finished",
                        "final_text": "boot 1 done",
                        "method_research": {"mode": "autonomous", "discovery": boot_disc},
                    },
                )
                ledger.append(
                    "evo:b2g1",
                    "bootstrap_step_finished",
                    {"step": 1, "max_steps": 3, "completed": False, "graduated": False},
                )
                ledger.append(
                    "evo:b2g1",
                    "bootstrap_step_started",
                    {"step": 2, "max_steps": 3, "incumbent": seed.digest},
                )
                ledger.append(
                    "evo:b2g1",
                    "evolver_finished",
                    {"generation": 1, "bootstrap_step": 2, "status": "finished", "final_text": "boot 2 done"},
                )
                ledger.append(
                    "evo:b2g1",
                    "bootstrap_step_finished",
                    {"step": 2, "max_steps": 3, "completed": True, "graduated": False, "exit_reason": "no_progress"},
                )
                ledger.append("evo:b2g1", "round_started", {"generation": 1, "incumbent": seed.digest})

            view = evo.view("evo:b2g1")
            extracted = _bootstrap_completed_discovery(view, require_records=True)
            self.assertIsNotNone(extracted)
            assert extracted is not None
            self.assertEqual(extracted["status"], "complete")
            self.assertEqual(len(extracted["records"]), 2)
            self.assertNotIn("session", extracted)

            # Verify _plan_relay_stage & _propose for Gen 1 inherit Boot 1's discovery (no redundant re-discovery),
            # while Gen 2 preserves allow_discovery=True for cross-generation refresh.
            captured: list[dict] = []

            def fake_session(rid, gen, inc, vw, sn, **kwargs):
                captured.append(
                    {
                        "generation": gen,
                        "relay_stage": kwargs.get("relay_stage"),
                        "allow_discovery": kwargs.get("allow_discovery"),
                        "inherited_discovery": kwargs.get("inherited_discovery"),
                    }
                )
                inh = kwargs.get("inherited_discovery")
                return {
                    "session": {
                        "status": "finished",
                        "seconds": 10.0,
                        "tokens": 100,
                        "metered_tokens": 50,
                        "llm_calls": 1,
                        "answered_calls": 1,
                        "failed_calls": 0,
                        "final_text": "ok",
                    },
                    "candidates": [],
                    "method_research": {
                        "mode": "autonomous",
                        **({"inherited_discovery": dict(inh)} if inh else {}),
                    },
                }

            state = State(generation=1, incumbent=seed.digest, tried=set(), frontier=[])
            state_adopted = State(
                generation=2,
                incumbent="adopted_h1",
                tried={seed.digest, "adopted_h1"},
                frontier=[{"digest": "adopted_h1", "label": "g1a"}],
            )
            with patch.object(evo, "_run_evolver_session", side_effect=fake_session):
                evo._plan_relay_stage(
                    "evo:b2g1", 1, 1, 2, seed, seed, "incumbent", state, snap, "m1", [], {}, set(),
                    stage_cands=2, stage_minutes=35.0, stage_tokens=50_000,
                )
                evo._plan_relay_stage(
                    "evo:b2g1", 1, 2, 2, seed, seed, "incumbent", state, snap, "m1", [], {}, set(),
                    stage_cands=2, stage_minutes=35.0, stage_tokens=50_000,
                )
                # V26 cold-start guard: Gen 2 Stage 1 on seed-only frontier suppresses redundant discovery,
                # whereas once a non-seed frontier member is adopted, Gen 2 keeps cross-gen discovery open!
                evo._plan_relay_stage(
                    "evo:b2g1", 2, 1, 2, seed, seed, "incumbent", state, snap, "m1", [], {}, set(),
                    stage_cands=2, stage_minutes=35.0, stage_tokens=50_000,
                )
                evo._plan_relay_stage(
                    "evo:b2g1", 2, 1, 2, seed, seed, "incumbent", state_adopted, snap, "m1", [], {}, set(),
                    stage_cands=2, stage_minutes=35.0, stage_tokens=50_000,
                )
                # Also verify single-stage _propose on Gen 1 vs Gen 2
                evo._propose("evo:b2g1", 1, seed, view, state, snap)
                evo._propose("evo:b2g1", 2, seed, view, state_adopted, snap)

            # Gen 1 Stage 1: skips redundant re-discovery and inherits Boot 1's GPU/TiDE blueprint.
            self.assertFalse(captured[0]["allow_discovery"])
            self.assertEqual(captured[0]["inherited_discovery"]["records"][0]["family"], "tide")
            # Gen 1 Stage 2: also inherits Boot 1's blueprint even though Stage 1 didn't emit fresh discovery.
            self.assertFalse(captured[1]["allow_discovery"])
            self.assertEqual(captured[1]["inherited_discovery"]["records"][0]["family"], "tide")
            # Gen 2 Stage 1 on seed-only cold-start frontier suppresses redundant re-discovery.
            self.assertFalse(captured[2]["allow_discovery"])
            # Gen 2 Stage 1 once an adopted frontier member exists: cross-generation discovery refresh intact!
            self.assertTrue(captured[3]["allow_discovery"])
            self.assertIsNone(captured[3]["inherited_discovery"])
            # Single-stage _propose: Gen 1 inherits, post-adoption Gen 2 keeps discovery open.
            self.assertFalse(captured[4]["allow_discovery"])
            self.assertEqual(captured[4]["inherited_discovery"]["records"][0]["family"], "tide")
            self.assertTrue(captured[5]["allow_discovery"])
            self.assertIsNone(captured[5]["inherited_discovery"])

    def test_bootstrap_completed_discovery_prefers_complete_and_reads_earlier_evolvers(self) -> None:
        view = {
            "bootstrap_steps": [
                {
                    "step": 1,
                    "earlier_evolvers": [
                        {
                            "generation": 1,
                            "bootstrap_step": 1,
                            "status": "timeout",
                            "rerun": True,
                            "method_research": {
                                "mode": "autonomous",
                                "discovery": {
                                    "status": "complete",
                                    "records": [
                                        {"source": "https://arxiv.org/abs/2304.08424", "family": "tide"},
                                        {"source": "https://example.test/p", "family": "arx"},
                                    ],
                                    "session": {"seconds": 150.0},
                                },
                            },
                        }
                    ],
                    "evolver": {
                        "generation": 1,
                        "bootstrap_step": 1,
                        "status": "finished",
                        "method_research": {
                            "mode": "autonomous",
                            "discovery": {
                                "status": "partial",
                                "records": [{"source": "https://example.test/p", "family": "arx"}],
                            },
                        },
                    },
                }
            ]
        }
        best = _bootstrap_completed_discovery(view, require_records=True)
        self.assertIsNotNone(best)
        assert best is not None
        self.assertEqual(best["status"], "complete")
        self.assertEqual(len(best["records"]), 2)
        self.assertNotIn("session", best)

        # Empty no_matched_sources discovery is NOT considered complete for Gen 1 bypass,
        # so Gen 1 can still run fresh discovery if bootstrap discovery found zero records.
        empty_view = {
            "bootstrap_steps": [
                {
                    "step": 1,
                    "evolver": {
                        "generation": 1,
                        "bootstrap_step": 1,
                        "status": "finished",
                        "method_research": {
                            "mode": "autonomous",
                            "discovery": {
                                "status": "no_matched_sources",
                                "records": [],
                                "search_leads": [{"query": "q1", "sources": []}],
                                "distinct_queries": 1,
                            },
                        },
                    },
                }
            ]
        }
        self.assertIsNone(_bootstrap_completed_discovery(empty_view, require_records=True))
        # But bootstrap step 2 (require_records=False) can still see step 1's leads.
        step2_leads = _bootstrap_completed_discovery(empty_view, require_records=False)
        self.assertIsNotNone(step2_leads)
        assert step2_leads is not None
        self.assertEqual(len(step2_leads["search_leads"]), 1)


class TestBootstrapEvolverTranscriptAPI(unittest.TestCase):
    """P2 Bug #5: Bootstrap evolver transcripts remain reachable via API even after Gen 1..N have rounds."""

    def _build_run_with_bootstrap_and_gen1_gen2(self, root: Path) -> tuple[Path, str, dict]:
        ledger_path = root / "ledger.sqlite3"
        run_id = "evo:run2_obs"

        t_boot1 = root / "traj_boot1"
        t_boot2 = root / "traj_boot2"
        t_g1_r1 = root / "traj_g1_r1"
        t_g1_r2 = root / "traj_g1_r2"
        t_g2 = root / "traj_g2"
        _write_transcript(t_boot1, "boot1 prompt", "Boot 1 transcript body")
        _write_transcript(t_boot2, "boot2 prompt", "Boot 2 transcript body")
        _write_transcript(t_g1_r1, "g1r1 prompt", "Gen 1 Relay Stage 1 body")
        _write_transcript(t_g1_r2, "g1r2 prompt", "Gen 1 Relay Stage 2 body")
        _write_transcript(t_g2, "g2 prompt", "Gen 2 evolver body")

        with Ledger(ledger_path) as ledger:
            ledger.append(
                run_id,
                "evolve_started",
                {
                    "suite": {"id": "cd@1", "digest": "s" * 64, "train": ["t1"], "holdout": []},
                    "seed": {"name": "seed", "digest": "seed_dig"},
                    "config": {"suite": "cd@1", "harness": "seed_dig"},
                },
            )
            # Gen 0 baseline
            ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed_dig"})
            ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed_dig", "outcome": "baseline"})
            # Bootstrap Step 1 (with an earlier timed-out attempt + final attempt)
            ledger.append(run_id, "bootstrap_step_started", {"step": 1, "max_steps": 3, "incumbent": "seed_dig"})
            ledger.append(run_id, "evolver_note", {"generation": 1, "text": "boot step 1 note"})
            ledger.append(
                run_id,
                "evolver_finished",
                {
                    "generation": 1,
                    "bootstrap_step": 1,
                    "status": "timeout",
                    "rerun": True,
                    "model": "test-model",
                    "final_text": "boot 1 try 1 timed out",
                },
            )
            ledger.append(
                run_id,
                "evolver_finished",
                {
                    "generation": 1,
                    "bootstrap_step": 1,
                    "status": "finished",
                    "model": "test-model",
                    "seconds": 120.0,
                    "tokens": 5000,
                    "final_text": "boot 1 final summary",
                    "trajectory": {"dir": str(t_boot1)},
                },
            )
            ledger.append(
                run_id,
                "bootstrap_step_finished",
                {
                    "step": 1,
                    "max_steps": 3,
                    "best_score": 0.05,
                    "step_gain": 0.05,
                    "candidates": [{"name": "a", "label": "b1a", "status": "rejected", "digest": "d_b1a"}],
                    "completed": False,
                    "graduated": False,
                },
            )
            # Bootstrap Step 2 (exits without graduating -> falls through to normal Gen 1)
            ledger.append(run_id, "bootstrap_step_started", {"step": 2, "max_steps": 3, "incumbent": "seed_dig"})
            ledger.append(run_id, "evolver_note", {"generation": 1, "text": "boot step 2 note"})
            ledger.append(
                run_id,
                "evolver_finished",
                {
                    "generation": 1,
                    "bootstrap_step": 2,
                    "status": "finished",
                    "model": "test-model",
                    "seconds": 140.0,
                    "tokens": 6000,
                    "final_text": "boot 2 final summary",
                    "trajectory": {"dir": str(t_boot2)},
                },
            )
            ledger.append(
                run_id,
                "bootstrap_step_finished",
                {
                    "step": 2,
                    "max_steps": 3,
                    "best_score": 0.05,
                    "step_gain": 0.0,
                    "candidates": [{"name": "a", "label": "b2a", "status": "rejected", "digest": "d_b2a"}],
                    "completed": True,
                    "graduated": False,
                    "exit_reason": "no_progress",
                },
            )
            # Normal Gen 1 with 2 relay stages
            ledger.append(run_id, "round_started", {"generation": 1, "incumbent": "seed_dig"})
            ledger.append(run_id, "evolver_note", {"generation": 1, "text": "gen 1 relay note"})
            ledger.append(
                run_id,
                "evolver_finished",
                {
                    "generation": 1,
                    "relay_stage": 1,
                    "status": "finished",
                    "model": "test-model",
                    "final_text": "gen 1 relay stage 1 summary",
                    "trajectory": {"dir": str(t_g1_r1)},
                },
            )
            ledger.append(
                run_id,
                "relay_stage_planned",
                {
                    "stage": 1,
                    "total_stages": 2,
                    "plan_id": "rp1",
                    "tasks": ["t1"],
                    "candidates": [{"name": "r1a", "status": "proposed", "digest": "d_g1r1a"}],
                },
            )
            ledger.append(
                run_id,
                "evolver_finished",
                {
                    "generation": 1,
                    "relay_stage": 2,
                    "status": "finished",
                    "model": "test-model",
                    "final_text": "gen 1 relay stage 2 summary",
                    "trajectory": {"dir": str(t_g1_r2)},
                },
            )
            ledger.append(
                run_id,
                "relay_stage_planned",
                {
                    "stage": 2,
                    "total_stages": 2,
                    "plan_id": "rp2",
                    "tasks": ["t1"],
                    "candidates": [{"name": "r2a", "status": "proposed", "digest": "d_g1r2a"}],
                },
            )
            ledger.append(
                run_id,
                "candidate_proposed",
                {"generation": 1, "name": "a", "digest": "d_g1a", "summary": "gen1 cand"},
            )
            ledger.append(
                run_id,
                "round_finished",
                {"generation": 1, "incumbent": "seed_dig", "outcome": "no_candidates"},
            )
            # Gen 2 normal round
            ledger.append(run_id, "round_started", {"generation": 2, "incumbent": "seed_dig"})
            ledger.append(
                run_id,
                "evolver_finished",
                {
                    "generation": 2,
                    "status": "finished",
                    "model": "test-model",
                    "final_text": "gen 2 summary",
                    "trajectory": {"dir": str(t_g2)},
                },
            )
            ledger.append(
                run_id,
                "round_finished",
                {"generation": 2, "incumbent": "seed_dig", "outcome": "kept"},
            )
            view = fold(ledger.events(run_id))
        return ledger_path, run_id, view

    def test_parse_evolver_selector_matrix(self) -> None:
        self.assertEqual(parse_evolver_selector("1"), (1, None, False))
        self.assertEqual(parse_evolver_selector("1", stage="2"), (1, 2, False))
        self.assertEqual(parse_evolver_selector("1", stage="bootstrap"), (1, None, True))
        self.assertEqual(parse_evolver_selector("1", stage="bootstrap_1"), (1, 1, True))
        self.assertEqual(parse_evolver_selector("1", stage="bootstrap-2"), (1, 2, True))
        self.assertEqual(parse_evolver_selector("1", stage="boot1"), (1, 1, True))
        self.assertEqual(parse_evolver_selector("1", stage="b3"), (1, 3, True))
        self.assertEqual(parse_evolver_selector("1", stage="2", bootstrap=True), (1, 2, True))
        self.assertEqual(parse_evolver_selector("bootstrap"), (1, None, True))
        self.assertEqual(parse_evolver_selector("bootstrap", stage="2"), (1, 2, True))
        self.assertEqual(parse_evolver_selector("b1"), (1, 1, True))
        self.assertEqual(parse_evolver_selector("bootstrap_2", stage="2"), (1, 2, True))

        for bad_gen, bad_stage in [
            ("abc", None),
            ("-1", None),
            ("b", None),
            ("b0", None),
            ("bootstrap_0", None),
            ("1", "xyz"),
            ("1", "b0"),
            ("b1", "2"),
        ]:
            with self.assertRaises(ValueError, msg=f"expected ValueError for {(bad_gen, bad_stage)}"):
                parse_evolver_selector(bad_gen, stage=bad_stage)

    def test_process_and_service_and_http_bootstrap_transcripts_after_gen1_and_gen2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path, run_id, view = self._build_run_with_bootstrap_and_gen1_gen2(root)

            # 1) Backward compatibility: normal Gen 1..2 requests stay untouched.
            g1_default = evolver_session(view, 1)
            assert g1_default is not None
            self.assertFalse(g1_default.get("bootstrap", False))
            self.assertEqual(g1_default["final_text"], "gen 1 relay stage 2 summary")
            self.assertTrue(g1_default["recorded"])

            g1_s1 = evolver_session(view, 1, stage=1)
            assert g1_s1 is not None
            self.assertEqual(g1_s1["stage"], 1)
            self.assertEqual(g1_s1["final_text"], "gen 1 relay stage 1 summary")

            g2 = evolver_session(view, 2)
            assert g2 is not None
            self.assertEqual(g2["final_text"], "gen 2 summary")
            self.assertIsNone(evolver_session(view, 0))

            # 2) Bootstrap transcripts remain reachable via ALL supported selectors after Gen 1 & Gen 2 exist.
            for label, res in [
                ("stage='bootstrap'", evolver_session(view, 1, stage="bootstrap")),
                ("bootstrap=True", evolver_session(view, 1, bootstrap=True)),
                ("gen='bootstrap'", evolver_session(view, "bootstrap")),
                ("stage='b2'", evolver_session(view, 1, stage="b2")),
                ("gen='bootstrap_2'", evolver_session(view, "bootstrap_2")),
            ]:
                self.assertIsNotNone(res, label)
                assert res is not None
                self.assertTrue(res["bootstrap"], label)
                self.assertEqual(res["bootstrap_step"], 2, label)
                self.assertEqual(res["final_text"], "boot 2 final summary", label)
                self.assertTrue(res["recorded"], label)
                self.assertEqual(len(res["bootstrap_steps"]), 2, label)
                # Must return Boot 2's own candidates & notes (NOT Gen 1's relay candidates/notes).
                self.assertEqual([c["label"] for c in res["candidates"]], ["b2a"], label)
                self.assertEqual([n["text"] for n in res["notes"]], ["boot step 2 note"], label)
                self.assertIn("Boot 2 transcript body", json.dumps(res["threads"]))

            for label, res in [
                ("stage='bootstrap_1'", evolver_session(view, 1, stage="bootstrap_1")),
                ("stage='b1'", evolver_session(view, 1, stage="b1")),
                ("bootstrap=True, stage=1", evolver_session(view, 1, stage=1, bootstrap=True)),
                ("gen='b1'", evolver_session(view, "b1")),
                ("gen='bootstrap', stage=1", evolver_session(view, "bootstrap", stage=1)),
            ]:
                self.assertIsNotNone(res, label)
                assert res is not None
                self.assertTrue(res["bootstrap"], label)
                self.assertEqual(res["bootstrap_step"], 1, label)
                self.assertEqual(res["final_text"], "boot 1 final summary", label)
                self.assertTrue(res["recorded"], label)
                self.assertEqual([c["label"] for c in res["candidates"]], ["b1a"], label)
                self.assertEqual([n["text"] for n in res["notes"]], ["boot step 1 note"], label)
                self.assertIn("Boot 1 transcript body", json.dumps(res["threads"]))

            # 3) Service.evolver_session & real HTTP server routing
            svc = Service(ledger_path)
            try:
                api_b1 = svc.evolver_session(run_id, "1", stage="bootstrap_1")
                self.assertTrue(api_b1["bootstrap"])
                self.assertEqual(api_b1["bootstrap_step"], 1)
                self.assertEqual(api_b1["final_text"], "boot 1 final summary")

                api_b2_flag = svc.evolver_session(run_id, "1", bootstrap="1", stage="2")
                self.assertTrue(api_b2_flag["bootstrap"])
                self.assertEqual(api_b2_flag["bootstrap_step"], 2)

                api_gen_boot = svc.evolver_session(run_id, "bootstrap", stage="1")
                self.assertTrue(api_gen_boot["bootstrap"])
                self.assertEqual(api_gen_boot["bootstrap_step"], 1)

                api_g1_r1 = svc.evolver_session(run_id, "1", stage="1")
                self.assertFalse(api_g1_r1.get("bootstrap", False))
                self.assertEqual(api_g1_r1["stage"], 1)

                with self.assertRaises(ApiError) as cm_bad:
                    svc.evolver_session(run_id, "1", stage="not_a_stage")
                self.assertEqual(cm_bad.exception.status, HTTPStatus.BAD_REQUEST)

                with self.assertRaises(ApiError) as cm_bad_flag:
                    svc.evolver_session(run_id, "1", bootstrap="maybe")
                self.assertEqual(cm_bad_flag.exception.status, HTTPStatus.BAD_REQUEST)

                with self.assertRaises(ApiError) as cm_nf:
                    svc.evolver_session(run_id, "1", stage="b9")
                self.assertEqual(cm_nf.exception.status, HTTPStatus.NOT_FOUND)

                # Live HTTP round-trip exercising Route(..., query=("steps", "stage", "branch", "bootstrap"))
                server = make_server(svc, "127.0.0.1", 0)
                port = server.server_address[1]
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    base = f"http://127.0.0.1:{port}/api/evolutions/{run_id}/evolver"
                    for suffix, exp_step, exp_text in [
                        ("/1?stage=bootstrap_1", 1, "boot 1 final summary"),
                        ("/1?stage=b2", 2, "boot 2 final summary"),
                        ("/1?bootstrap=1&stage=1", 1, "boot 1 final summary"),
                        ("/bootstrap?stage=2", 2, "boot 2 final summary"),
                        ("/b1", 1, "boot 1 final summary"),
                    ]:
                        with urllib.request.urlopen(base + suffix, timeout=5) as resp:
                            self.assertEqual(resp.status, 200, suffix)
                            payload = json.loads(resp.read().decode("utf-8"))
                        self.assertTrue(payload["bootstrap"], suffix)
                        self.assertEqual(payload["bootstrap_step"], exp_step, suffix)
                        self.assertEqual(payload["final_text"], exp_text, suffix)

                    # Normal Gen 1 relay stage 1 still works identically over HTTP
                    with urllib.request.urlopen(base + "/1?stage=1", timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        g1_payload = json.loads(resp.read().decode("utf-8"))
                    self.assertFalse(g1_payload.get("bootstrap", False))
                    self.assertEqual(g1_payload["stage"], 1)

                    # Invalid stage returns HTTP 400
                    with self.assertRaises(urllib.error.HTTPError) as http_err:
                        urllib.request.urlopen(base + "/1?stage=b0", timeout=5)
                    self.assertEqual(http_err.exception.code, 400)
                finally:
                    server.shutdown()
                    server.server_close()
            finally:
                svc.close()

    def test_bootstrap_graduated_round_keeps_backward_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            run_id = "evo:boot_grad"
            t_b1 = root / "traj_b1"
            _write_transcript(t_b1, "grad boot1 prompt", "Graduated Boot 1 reply")
            with Ledger(ledger_path) as ledger:
                ledger.append(
                    run_id,
                    "evolve_started",
                    {"seed": {"name": "seed", "digest": "seed_dig"}, "config": {"harness": "seed_dig"}},
                )
                ledger.append(run_id, "bootstrap_step_started", {"step": 1, "max_steps": 3, "incumbent": "seed_dig"})
                ledger.append(
                    run_id,
                    "evolver_finished",
                    {
                        "generation": 1,
                        "bootstrap_step": 1,
                        "status": "finished",
                        "model": "test-model",
                        "final_text": "boot 1 graduated",
                        "trajectory": {"dir": str(t_b1)},
                    },
                )
                ledger.append(
                    run_id,
                    "bootstrap_step_finished",
                    {"step": 1, "max_steps": 3, "completed": True, "graduated": True},
                )
                ledger.append(
                    run_id,
                    "round_started",
                    {"generation": 1, "incumbent": "seed_dig", "bootstrap_graduation": True},
                )
                ledger.append(
                    run_id,
                    "candidate_proposed",
                    {"generation": 1, "name": "a", "digest": "d_b1a", "summary": "grad cand"},
                )
                ledger.append(run_id, "round_finished", {"generation": 1, "incumbent": "d_b1a", "outcome": "adopted"})
                view = fold(ledger.events(run_id))

            # Both implicit fallback and explicit bootstrap selectors return Step 1 cleanly.
            for sess in (
                evolver_session(view, 1),
                evolver_session(view, 1, stage=1),
                evolver_session(view, 1, stage="bootstrap_1"),
                evolver_session(view, "b1"),
            ):
                assert sess is not None
                self.assertTrue(sess["bootstrap"])
                self.assertEqual(sess["bootstrap_step"], 1)
                self.assertEqual(sess["final_text"], "boot 1 graduated")
                self.assertTrue(sess["recorded"])


if __name__ == "__main__":
    unittest.main()
