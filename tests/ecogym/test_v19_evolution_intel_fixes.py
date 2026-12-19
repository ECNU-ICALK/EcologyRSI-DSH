"""Comprehensive regression tests for V19 Slice-7 evolution-intel audit fixes (all 13 bugs)."""

from __future__ import annotations

import ast
import gzip
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from typing import Any

from ecogym.evolution.discovery import (
    _bootstrap_method_research,
    _effective_round_research,
    _round_has_discovery,
    discovery_sources,
    prior_search_broken,
    should_discover_methods,
)
from ecogym.evolution.evidence import (
    MAX_MATERIALIZED_EPISODES,
    contrasts,
    triage,
    write_evidence,
)
from ecogym.evolution.experience import (
    VERDICT_INCONCLUSIVE_NOISE,
    _check_expectations,
    extract_change_profile,
    parse_hypothesis,
)
from ecogym.evolution.pareto import (
    _MODE_B_RUNTIME_FAMILIES,
    _UNKNOWN_CONST,
    ArchivePoint,
    _eval_const_expr,
    clade_progress,
    collect_live_ast_modules,
    extract_absolute_scores,
    extract_model_families,
    extract_points,
    filter_families_by_runtime_telemetry,
    operator_schedule_section,
    pareto_front,
)
from ecogym.evolution.playbook import (
    _synthesize_deterministic_entries,
    build_experience_playbook,
    curate_round_deltas,
)
from ecogym.kernel.ledger import Ledger


def _make_episode_record(
    episode: str,
    task_id: str,
    harness: str,
    score: float,
    *,
    tokens: int = 10_000,
    seconds: float = 30.0,
    trajectory_dir: Path | None = None,
) -> dict[str, Any]:
    return {
        "episode": episode,
        "task_id": task_id,
        "harness": {"digest": harness},
        "scored": {"score": score, "n": 1, "start": False, "auto": False},
        "finished": {
            "status": "finished",
            "tokens": tokens,
            "seconds": seconds,
            "trajectory": {"dir": str(trajectory_dir)} if trajectory_dir is not None else {},
        },
        "evaluations": [{"n": 1, "local": {"score": score}}],
        "submissions": [{"n": 1, "local": {"score": score}}],
        "notes": [],
        "start": {"local": {"score": 0.0}},
    }


def _make_search_call_line(query: str, url: str, title: str) -> str:
    payload = {
        "status": 200,
        "error": None,
        "path": "/anthropic/v1/messages",
        "request": {
            "messages": [{"role": "user", "content": f"Perform a web search for the query: {query}"}],
        },
        "reply": {
            "content": [
                {
                    "type": "web_search_tool_result",
                    "content": [{"type": "web_search_result", "url": url, "title": title}],
                }
            ]
        },
    }
    return json.dumps(payload)


def _make_min_round(
    generation: int,
    incumbent: str,
    candidates: list[dict[str, Any]],
    *,
    adopted: str | None = None,
) -> dict[str, Any]:
    return {
        "generation": generation,
        "incumbent": incumbent,
        "finished": True,
        "adopted": adopted,
        "outcome": "adopted" if adopted else "rejected",
        "candidates": candidates,
        "episodes": [],
        "relay_stages": [],
    }


class TestV19EvolutionIntelFixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # Bug 1 [P0]: pareto.py unhashable subscript/dict & dynamic dict keys
    # ------------------------------------------------------------------
    def test_01_unhashable_subscript_and_dynamic_dict_keys(self) -> None:
        src = (
            "from sklearn.ensemble import HistGradientBoostingRegressor\n"
            "CONFIG = {get_key(): True}\n"
            "class Predictor:\n"
            "    def fit(self, df, arr):\n"
            "        df[['a', 'b']] = 0.0\n"
            "        arr[[0, 1]] = 1.0\n"
            "        arr[(0, [1, 2])] = 2.0\n"
            "        if CONFIG.get('use_trees', False):\n"
            "            self.m = HistGradientBoostingRegressor()\n"
            "    def forecast(self, df):\n"
            "        return df\n"
        )
        tree = ast.parse(src)
        live = collect_live_ast_modules([tree])
        self.assertEqual(len(live), 1)
        _mod, const_env, _nodes = live[0]
        # Dynamic dict key must not evaluate to empty {} (must be unknown -> absent from const_env)
        self.assertNotIn("CONFIG", const_env)

        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = Path(tmp) / "template"
            tpl_dir.mkdir()
            (tpl_dir / "predictor.py").write_text(src, encoding="utf-8")
            fams = extract_model_families(tpl_dir, require_used=True)
            self.assertIn("gbdt", fams)

            # Static False branch still prunes cleanly
            dead_src = (
                "from sklearn.ensemble import HistGradientBoostingRegressor\n"
                "CONFIG = {'use_trees': False}\n"
                "class Predictor:\n"
                "    def fit(self, df):\n"
                "        df[['a', 'b']] = 0.0\n"
                "        if CONFIG.get('use_trees', False):\n"
                "            self.m = HistGradientBoostingRegressor()\n"
                "    def forecast(self, df):\n"
                "        return df\n"
            )
            (tpl_dir / "predictor.py").write_text(dead_src, encoding="utf-8")
            self.assertEqual(extract_model_families(tpl_dir, require_used=True), frozenset())

        # Direct _eval_const_expr unhashable dict insertion / .get() / subscript
        env = {"CONFIG": {"a": 1}}
        for expr in (
            "{[1, 2]: foo()}",
            "{[1, 2]: 3}",
            "CONFIG.get(['x'], False)",
            "CONFIG[['x']]",
            "{get_k(): 1}",
        ):
            node = ast.parse(expr, mode="eval").body
            self.assertIs(_eval_const_expr(node, env), _UNKNOWN_CONST, f"Failed for {expr}")

    # ------------------------------------------------------------------
    # Bug 2 [P1]: pareto.py _MODE_B_RUNTIME_FAMILIES includes deep_ts/deep_tabular/sciml_neural
    # ------------------------------------------------------------------
    def test_02_mode_b_runtime_families_filtering_and_schedule(self) -> None:
        self.assertTrue(
            {"deep_ts", "deep_tabular", "sciml_neural", "tsfm_foundation", "tabfm_foundation",
             "standalone_artifact", "custom_model"} <= _MODE_B_RUNTIME_FAMILIES
        )
        zero_rep = {
            "task_a": {
                "status": "ok",
                "model_tool_seconds": 0.0,
                "model_cache_hits": 0,
                "model_cache_misses": 0,
            }
        }
        filtered = filter_families_by_runtime_telemetry(
            {"linear_ridge", "tsfm_foundation", "deep_ts", "deep_tabular", "sciml_neural", "custom_model"},
            zero_rep,
        )
        self.assertEqual(filtered, frozenset({"linear_ridge"}))

        active_rep = {
            "task_a": {
                "status": "ok",
                "model_tool_seconds": 2.4,
                "model_cache_hits": 0,
                "model_cache_misses": 1,
            }
        }
        kept = filter_families_by_runtime_telemetry(
            {"linear_ridge", "deep_ts", "deep_tabular", "sciml_neural"},
            active_rep,
        )
        self.assertEqual(kept, frozenset({"linear_ridge", "deep_ts", "deep_tabular", "sciml_neural"}))

        # operator_schedule_section shares _MODE_B_RUNTIME_FAMILIES: using deep_ts counts as Mode B explored
        sec = operator_schedule_section(
            ["a", "b"],
            generation=2,
            mode_b=True,
            used_families=["deep_ts"],
            incumbent_families=["linear_ridge"],
        )
        self.assertNotIn("Mode B 尚未激活提醒", sec)

    # ------------------------------------------------------------------
    # Bug 3 [P1]: evidence.py triage() Section 3 HDA decision_delta vs current incumbent
    # ------------------------------------------------------------------
    def test_03_triage_hda_uses_current_incumbent_frame(self) -> None:
        # Gen 1: seed (0.10) -> g1a (0.25, +0.15 adopted), g1b (0.20, +0.10 rejected)
        # Gen 2: g1a -> g2a (0.30, +0.05 adopted) -> current incumbent is g2a
        # Gen 3: g2a -> g3a (0.34, +0.04 direct vs g2a), g3m (missing=True, +0.50), g3n (NaN)
        records = {
            "ep:seed:t1": _make_episode_record("ep:seed:t1", "t1", "seed0000", 0.10, tokens=10_000),
            "ep:g1a:t1": _make_episode_record("ep:g1a:t1", "t1", "g1a00000", 0.25, tokens=10_000),
            "ep:g1b:t1": _make_episode_record("ep:g1b:t1", "t1", "g1b00000", 0.20, tokens=10_000),
            "ep:g2a:t1": _make_episode_record("ep:g2a:t1", "t1", "g2a00000", 0.30, tokens=10_000),
            "ep:g3a:t1": _make_episode_record("ep:g3a:t1", "t1", "g3a00000", 0.34, tokens=10_000),
            "ep:g3m:t1": _make_episode_record("ep:g3m:t1", "t1", "g3m00000", 0.12, tokens=10_000),
            "ep:g3n:t1": _make_episode_record("ep:g3n:t1", "t1", "g3n00000", 0.15, tokens=10_000),
        }
        view = {
            "incumbent": "g2a00000",
            "rounds": [
                {
                    "generation": 1,
                    "incumbent": "seed0000",
                    "finished": True,
                    "adopted": "a",
                    "candidates": [
                        {"name": "a", "digest": "g1a00000", "parent": "seed0000", "decision": {"delta": 0.15}},
                        {"name": "b", "digest": "g1b00000", "parent": "seed0000", "decision": {"delta": 0.10}},
                    ],
                    "episodes": [
                        {"episode": "ep:seed:t1", "task": "t1", "harness": "seed0000", "status": "finished"},
                        {"episode": "ep:g1a:t1", "task": "t1", "harness": "g1a00000", "status": "finished"},
                        {"episode": "ep:g1b:t1", "task": "t1", "harness": "g1b00000", "status": "finished"},
                    ],
                },
                {
                    "generation": 2,
                    "incumbent": "g1a00000",
                    "finished": True,
                    "adopted": "a",
                    "candidates": [
                        {"name": "a", "digest": "g2a00000", "parent": "g1a00000", "decision": {"delta": 0.05}},
                    ],
                    "episodes": [
                        {"episode": "ep:g2a:t1", "task": "t1", "harness": "g2a00000", "status": "finished"},
                    ],
                },
                {
                    "generation": 3,
                    "incumbent": "g2a00000",
                    "finished": True,
                    "adopted": None,
                    "candidates": [
                        {"name": "a", "digest": "g3a00000", "parent": "g2a00000", "decision": {"delta": 0.04}},
                        {
                            "name": "m",
                            "digest": "g3m00000",
                            "parent": "g2a00000",
                            "missing": True,
                            "decision": {"delta": 0.50},
                        },
                        {
                            "name": "n",
                            "digest": "g3n00000",
                            "parent": "g2a00000",
                            "decision": {"delta": float("nan")},
                        },
                    ],
                    "episodes": [
                        {"episode": "ep:g3a:t1", "task": "t1", "harness": "g3a00000", "status": "finished"},
                        {"episode": "ep:g3m:t1", "task": "t1", "harness": "g3m00000", "status": "finished"},
                        {"episode": "ep:g3n:t1", "task": "t1", "harness": "g3n00000", "status": "finished"},
                    ],
                },
            ],
        }
        names = {
            "seed0000": "seed",
            "g1a00000": "g1a",
            "g1b00000": "g1b",
            "g2a00000": "g2a",
            "g3a00000": "g3a",
            "g3m00000": "g3m",
            "g3n00000": "g3n",
        }
        md = triage(view, records, names)
        rows = {line.split("|")[1].strip(): line for line in md.splitlines() if line.startswith("| ") and "`" in line}
        g1a_row = next(v for k, v in rows.items() if "g1a00000" in k)
        g1b_row = next(v for k, v in rows.items() if "g1b00000" in k)
        g2a_row = next(v for k, v in rows.items() if "g2a00000" in k)
        g3a_row = next(v for k, v in rows.items() if "g3a00000" in k)
        g3m_row = next(v for k, v in rows.items() if "g3m00000" in k)
        g3n_row = next(v for k, v in rows.items() if "g3n00000" in k)

        self.assertIn("基线", g2a_row)
        self.assertIn("-0.0500", g1a_row)
        self.assertNotIn("+0.1500", g1a_row)
        self.assertNotIn("提效且增分", g1a_row)
        self.assertIn("-0.1000", g1b_row)
        self.assertNotIn("+0.1000", g1b_row)
        self.assertIn("+0.0400", g3a_row)
        # Missing and NaN candidates must ignore bogus decision deltas and fall back to score - inc_score
        self.assertIn("-0.1800", g3m_row)
        self.assertNotIn("+0.5000", g3m_row)
        self.assertIn("-0.1500", g3n_row)

        # Shared-task mean diff beats unbalanced replicate counts for earlier-gen harnesses
        records_unbal = {
            "ep:inc:t1": _make_episode_record("ep:inc:t1", "t1", "inc00000", 0.20),
            "ep:inc:t2": _make_episode_record("ep:inc:t2", "t2", "inc00000", 0.80),
            "ep:old:t1a": _make_episode_record("ep:old:t1a", "t1", "old00000", 0.20),
            "ep:old:t1b": _make_episode_record("ep:old:t1b", "t1", "old00000", 0.20),
            "ep:old:t2": _make_episode_record("ep:old:t2", "t2", "old00000", 0.80),
        }
        view_unbal = {
            "incumbent": "inc00000",
            "rounds": [
                {
                    "generation": 1,
                    "incumbent": "seed0000",
                    "finished": True,
                    "candidates": [],
                    "episodes": [
                        {
                            "episode": ep,
                            "task": rec["task_id"],
                            "harness": rec["harness"]["digest"],
                            "status": "finished",
                        }
                        for ep, rec in records_unbal.items()
                    ],
                }
            ],
        }
        md_unbal = triage(view_unbal, records_unbal, {"inc00000": "inc", "old00000": "old"})
        old_row = next(line for line in md_unbal.splitlines() if "old00000" in line)
        # Shared-task mean diff is 0.0000 (not raw replicate mean 0.40 - 0.50 = -0.1000)
        self.assertIn("+0.0000", old_row)

    # ------------------------------------------------------------------
    # Bug 4 [P1]: evidence.py contrasts() missing program & materialize_set pairing
    # ------------------------------------------------------------------
    def test_04_contrasts_missing_program_and_materialization(self) -> None:
        view = {
            "rounds": [
                {
                    "generation": 1,
                    "episodes": [
                        {"episode": "ep:best", "task": "t1", "harness": "h100000000000", "status": "finished"},
                        {"episode": "ep:worst", "task": "t1", "harness": "h100000000000", "status": "finished"},
                    ],
                }
            ]
        }
        records = {
            "ep:best": _make_episode_record("ep:best", "t1", "h100000000000", 0.85),
            "ep:worst": _make_episode_record("ep:worst", "t1", "h100000000000", 0.15),
        }
        names = {"h100000000000": "v1"}
        programs = {"ep:best": {"predictor.py": b"class Predictor:\n    pass\n"}, "ep:worst": {}}

        md_partial = contrasts(view, records, names, programs, materialized={"ep:best"})
        self.assertIn("（两个回合评分的程序相同，或其中一个没有存下程序。）", md_partial)
        self.assertNotIn("~~~~~diff", md_partial)
        self.assertNotIn("+++ 好/predictor.py", md_partial)
        self.assertIn("episodes/ep-best/transcript.md", md_partial)
        self.assertNotIn("episodes/ep-worst/transcript.md", md_partial)

        md_none_mat = contrasts(view, records, names, programs, materialized=set())
        self.assertNotIn("transcript.md", md_none_mat)
        self.assertIn("未物化完整会话记录", md_none_mat)

        # End-to-end write_evidence with > MAX_MATERIALIZED_EPISODES verifies contrast pair endpoints are materialized
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = Ledger(root / "ledger.sqlite")
            trajs = root / "trajs"
            trajs.mkdir()

            def _make_traj(ep_id: str, code: str) -> Path:
                tdir = trajs / ep_id.replace(":", "-")
                tdir.mkdir(parents=True)
                src_file = tdir / "predictor.py"
                src_file.write_text(code, encoding="utf-8")
                with tarfile.open(tdir / "workspace.tar.gz", "w:gz") as tf:
                    tf.add(src_file, arcname="submissions/001/program/predictor.py")
                with gzip.open(tdir / "llm_calls.jsonl.gz", "wt", encoding="utf-8") as gz:
                    gz.write(json.dumps({
                        "seq": 1,
                        "status": 200,
                        "path": "/v1/chat/completions",
                        "request": {"messages": [{"role": "user", "content": f"solve {ep_id}"}]},
                        "reply": {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": f"done {ep_id}"},
                        },
                    }) + "\n")
                return tdir

            # Create MAX_MATERIALIZED_EPISODES + 4 episodes across 6 generations so gen 1 is outside recency window
            rounds: list[dict[str, Any]] = []
            h_old = "h_old_0000000000"
            h_cur = "h_cur_0000000000"
            gen1_eps: list[dict[str, Any]] = []
            for ep_id, score, code in (
                ("ep:g1:best", 0.90, "def predict():\n    return 2.0\n"),
                ("ep:g1:worst", 0.10, "def predict():\n    return 0.0\n"),
            ):
                tdir = _make_traj(ep_id, code)
                ledger.append(ep_id, "episode_started", {"task_id": "t1", "harness": {"digest": h_old}})
                ledger.append(ep_id, "episode_submitted", {"n": 1, "local": {"score": score}})
                ledger.append(ep_id, "episode_scored", {"score": score, "n": 1, "start": False, "auto": False})
                ledger.append(
                    ep_id,
                    "episode_finished",
                    {"status": "finished", "tokens": 5000, "seconds": 10.0, "trajectory": {"dir": str(tdir)}},
                )
                gen1_eps.append({
                    "episode": ep_id,
                    "role": "incumbent",
                    "task": "t1",
                    "harness": h_old,
                    "status": "finished",
                })
            rounds.append({
                "generation": 1,
                "incumbent": h_old,
                "finished": True,
                "episodes": gen1_eps,
                "candidates": [],
                "notes": [],
            })

            # Fill generations 2..6 with MAX_MATERIALIZED_EPISODES + 2 recent episodes (narrow scores)
            n_filler = MAX_MATERIALIZED_EPISODES + 2
            for gen in range(2, 7):
                eps_g: list[dict[str, Any]] = []
                per_gen = (n_filler // 5) + (1 if gen - 2 < (n_filler % 5) else 0)
                for j in range(per_gen):
                    ep_id = f"ep:g{gen}:f{j}"
                    ledger.append(ep_id, "episode_started", {"task_id": "t2", "harness": {"digest": h_cur}})
                    ledger.append(ep_id, "episode_scored", {"score": 0.50, "n": 1, "start": True, "auto": False})
                    ledger.append(ep_id, "episode_finished", {"status": "finished", "tokens": 1000, "seconds": 5.0})
                    eps_g.append({
                        "episode": ep_id,
                        "role": "incumbent",
                        "task": "t2",
                        "harness": h_cur,
                        "status": "finished",
                    })
                rounds.append({
                    "generation": gen,
                    "incumbent": h_cur,
                    "finished": True,
                    "episodes": eps_g,
                    "candidates": [],
                    "notes": [],
                })

            view_full = {
                "run_id": "evo:test_mat",
                "incumbent": h_cur,
                "seed": {"digest": h_old},
                "suite": {"train": ["t1", "t2"]},
                "config": {},
                "rounds": rounds,
                "frontier": [],
                "notes": [],
                "screens": [],
            }
            ev_dir = root / "evidence"
            write_evidence(
                ev_dir,
                ledger=ledger,
                view=view_full,
                tasks=["t1", "t2"],
                names={h_old: "v0", h_cur: "v1"},
                prior=[],
            )
            contrasts_txt = (ev_dir / "contrasts.md").read_text(encoding="utf-8")
            self.assertIn("~~~~~diff", contrasts_txt)
            self.assertIn("-    return 0.0", contrasts_txt)
            self.assertIn("+    return 2.0", contrasts_txt)
            self.assertTrue((ev_dir / "episodes" / "ep-g1-best" / "transcript.md").is_file())
            self.assertTrue((ev_dir / "episodes" / "ep-g1-worst" / "transcript.md").is_file())
            self.assertIn("episodes/ep-g1-best/transcript.md", contrasts_txt)
            self.assertIn("episodes/ep-g1-worst/transcript.md", contrasts_txt)

    # ------------------------------------------------------------------
    # Bug 5 [P1]: experience.py extract_change_profile indented hunks, unparsed fallback, linalg & ecogym_models
    # ------------------------------------------------------------------
    def test_05_extract_change_profile_hunks_fallback_linalg_and_mode_b(self) -> None:
        # (a) Parseable features.py + indented hunk in predictor.py
        prof_a = extract_change_profile([
            {"path": "template/features.py", "patch": "@@ -0,0 +1,2 @@\n+def make_feats(x):\n+    return x\n"},
            {"path": "template/predictor.py", "patch": "@@ -20,1 +20,2 @@\n+        self.m = LGBMRegressor()\n"},
        ])
        self.assertIn("gbdt", prof_a["model_families"])
        self.assertIn("gbdt", prof_a["mechanism_tags"])

        # (b) Parseable features.py + genuinely unparseable elif hunk in predictor.py (scanned IN ADDITION)
        prof_b = extract_change_profile([
            {"path": "template/features.py", "patch": "@@ -0,0 +1,2 @@\n+def make_feats(x):\n+    return x\n"},
            {
                "path": "template/predictor.py",
                "patch": "@@ -20,1 +20,3 @@\n+        elif mode == 'tree':\n+            self.m = LGBMRegressor()\n",
            },
        ])
        self.assertIn("gbdt", prof_b["model_families"])
        self.assertIn("gbdt", prof_b["mechanism_tags"])

        # (c) Single-file indented hunk with Mode B calls (dedented AST path)
        prof_c = extract_change_profile([
            {
                "path": "template/predictor.py",
                "patch": (
                    "@@ -30,1 +30,3 @@\n"
                    "+        self.custom = ecogym_models.fit_custom_model('arch', X, y)\n"
                    "+        self.tsfm = ecogym_models.forecast_tsfm('chronos2_univar', y)\n"
                ),
            }
        ])
        self.assertIn("custom_model", prof_c["model_families"])
        self.assertIn("tsfm_foundation", prof_c["model_families"])
        self.assertIn("causal_model_training", prof_c["mechanism_tags"])
        self.assertIn("pretrained_model_tool", prof_c["mechanism_tags"])

        # (d) Unparseable elif hunk with ecogym_models.* and np.linalg.solve (unparsed fallback path)
        prof_d = extract_change_profile([
            {"path": "template/features.py", "patch": "@@ -0,0 +1,2 @@\n+X = 1\n"},
            {
                "path": "template/predictor.py",
                "patch": (
                    "@@ -40,1 +40,4 @@\n"
                    "+        elif use_combo:\n"
                    "+            w = np.linalg.solve(A, b)\n"
                    "+            p = ecogym_models.predict_artifact('art_1', X)\n"
                    "+            c = ecogym_models.fit_custom_model('m', X, y)\n"
                ),
            },
        ])
        self.assertIn("linear_ridge", prof_d["model_families"])
        self.assertIn("standalone_artifact", prof_d["model_families"])
        self.assertIn("custom_model", prof_d["model_families"])
        self.assertIn("standalone_model_artifact", prof_d["mechanism_tags"])
        self.assertIn("causal_model_training", prof_d["mechanism_tags"])

        # (e) Multi-hunk diff at different indents + linalg solver in AST path
        prof_e = extract_change_profile([
            {
                "path": "template/predictor.py",
                "patch": (
                    "@@ -1,1 +1,2 @@\n"
                    "+import numpy as np\n"
                    "@@ -50,1 +51,2 @@\n"
                    "+        w = np.linalg.lstsq(X, y, rcond=None)[0]\n"
                ),
            }
        ])
        self.assertIn("linear_ridge", prof_e["model_families"])

        # (f) Dead branch in parseable file is still pruned
        prof_f = extract_change_profile([
            {
                "path": "template/predictor.py",
                "patch": "@@ -10,1 +10,3 @@\n+        if False:\n+            self.m = LGBMRegressor()\n",
            }
        ])
        self.assertNotIn("gbdt", prof_f["model_families"])

    # ------------------------------------------------------------------
    # Bug 6 [P1]: playbook.py skips timeout_contaminated in synthesis & curation
    # ------------------------------------------------------------------
    def test_06_timeout_contaminated_skipped_in_playbook(self) -> None:
        recs = [
            {
                "generation": 1,
                "name": "a",
                "label": "g1a",
                "digest": "d1",
                "parent": "d0",
                "adopted": True,
                "verdict": "confirmed_win",
                "hidden_delta": 0.02,
                "local_uq_delta": None,
                "mechanism_tags": ["gbdt"],
                "horizons": {1: 0.02, 24: 0.01},
                "groups": {},
                "timeout_contaminated": False,
            },
            {
                "generation": 2,
                "name": "a",
                "label": "g2a",
                "digest": "d2",
                "parent": "d1",
                "adopted": False,
                "verdict": VERDICT_INCONCLUSIVE_NOISE,
                "hidden_delta": -0.02,
                "local_uq_delta": 0.01,
                "mechanism_tags": ["gbdt"],
                "horizons": {1: 0.01, 24: -0.05},
                "groups": {"eco": -0.04},
                "timeout_contaminated": True,
            },
        ]
        entries = _synthesize_deterministic_entries(recs, trunk_digests={"d0", "d1"})
        gbdt = next(e for e in entries if e["id"] == "exp-gbdt")
        self.assertEqual(gbdt["status"], "absorbed_in_incumbent")
        self.assertEqual(gbdt["category"], "confirmed_mechanism")
        self.assertEqual(gbdt["horizon_effects"], {"1": 0.02, "24": 0.01})
        self.assertEqual(gbdt["group_effects"], {})
        self.assertEqual(gbdt["local_to_hidden_total"], 0)

        # curate_round_deltas must also skip timeout_contaminated candidates completely
        view = {
            "incumbent": "d0",
            "seed": {"digest": "d0"},
            "rounds": [
                {
                    "generation": 1,
                    "incumbent": "d0",
                    "finished": True,
                    "adopted": None,
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d1_to",
                            "parent": "d0",
                            "status": "rejected",
                            "changes": [{"path": "template/predictor.py", "patch": "+self.m = LGBMRegressor()\n"}],
                            "decision": {
                                "adopted": False,
                                "delta": -0.08,
                                "tasks": [
                                    {"task": "t1", "delta": 0.01, "candidate": 0.21, "incumbent": 0.20},
                                    {"task": "t2", "delta": -0.17, "candidate": 0.03, "incumbent": 0.20},
                                ],
                                "horizons": {1: 0.01, 24: -0.08},
                            },
                        }
                    ],
                    "episodes": [
                        {
                            "role": "candidate",
                            "candidate": "a",
                            "harness": "d1_to",
                            "task": "t1",
                            "status": "finished",
                            "score_status": "ok",
                        },
                        {
                            "role": "candidate",
                            "candidate": "a",
                            "harness": "d1_to",
                            "task": "t2",
                            "status": "finished",
                            "score_status": "timeout",
                        },
                    ],
                }
            ],
        }
        self.assertIsNone(curate_round_deltas(view, generation=1))

    # ------------------------------------------------------------------
    # Bug 7 [P1]: discovery.py prior_search_broken inspects bootstrap sessions
    # ------------------------------------------------------------------
    def test_07_prior_search_broken_bootstrap_containers_and_dedup(self) -> None:
        auth_ev = {
            "method_research": {
                "search_responses": {"attempted": 2, "http_200": 0, "auth_failed": 2},
                "discovery": {"search_auth_failed": True},
            }
        }
        # 1) view["bootstrap_evolvers"]
        broken, reason = prior_search_broken({"bootstrap_evolvers": [auth_ev], "rounds": []})
        self.assertTrue(broken)
        self.assertIn("鉴权失败", reason)

        # 2) view["bootstrap_steps"] (both evolver and earlier_evolvers)
        step_ev_a = {"method_research": {"search_responses": {"attempted": 2, "http_200": 0, "auth_failed": 0}}}
        step_ev_b = {"method_research": {"search_responses": {"attempted": 2, "http_200": 0, "auth_failed": 0}}}
        broken_steps, reason_steps = prior_search_broken({
            "bootstrap_steps": [{"step": 1, "earlier_evolvers": [step_ev_a], "evolver": step_ev_b}],
            "rounds": [],
        })
        self.assertTrue(broken_steps)
        self.assertIn("连续无响应", reason_steps)

        # 3) round_["bootstrap_evolvers"]
        broken_round, _ = prior_search_broken({
            "rounds": [{"generation": 1, "evolver": None, "bootstrap_evolvers": [auth_ev]}],
        })
        self.assertTrue(broken_round)

        # 4) Folded shallow-copy deduplication: single 2-attempt session copied across bootstrap
        # containers must NOT double-count to 4
        single_ev = {"method_research": {"search_responses": {"attempted": 2, "http_200": 0, "auth_failed": 0}}}
        broken_dedup, _ = prior_search_broken({
            "bootstrap_evolvers": [single_ev],
            "bootstrap_steps": [{"step": 1, "evolver": single_ev}],
            "rounds": [{"generation": 1, "evolver": None, "bootstrap_evolvers": [dict(single_ev)]}],
        })
        self.assertFalse(broken_dedup)

    # ------------------------------------------------------------------
    # Bug 8 [P1]: discovery.py search_unavailable cooldown & failed acquisitions / artifact_digest
    # ------------------------------------------------------------------
    def test_08_discovery_filters_search_unavailable_and_failed_acquisitions(self) -> None:
        r1_unavail = {
            "generation": 1,
            "finished": True,
            "outcome": "rejected",
            "evolver": {
                "method_research": {
                    "discovery": {"status": "search_unavailable", "records": []},
                }
            },
        }
        view_unavail = {"rounds": [r1_unavail], "config": {}}
        self.assertFalse(_round_has_discovery(r1_unavail, view_unavail))
        self.assertTrue(should_discover_methods("autonomous", 2, view_unavail))

        # _bootstrap_method_research & _effective_round_research do not let search_unavailable mask real discovery
        real_disc = {"status": "complete", "records": [{"family": "tide"}]}
        boot_view = {
            "bootstrap_evolvers": [
                {"method_research": {"discovery": {"status": "search_unavailable", "records": []}}},
                {"method_research": {"discovery": real_disc}},
            ],
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "bootstrap_graduation": True,
                    "evolver": None,
                    "relay_stages": [],
                }
            ],
        }
        boot_res = _bootstrap_method_research(boot_view)
        self.assertIsNotNone(boot_res)
        self.assertEqual(boot_res.get("discovery"), real_disc)
        eff_res = _effective_round_research(boot_view["rounds"][0], boot_view)
        self.assertIsNotNone(eff_res)
        self.assertEqual(eff_res.get("discovery"), real_disc)
        self.assertTrue(_round_has_discovery(boot_view["rounds"][0], boot_view))

        # Failed acquisition (ok: False) must NOT disable mode_b_unexplored acceleration
        base_rounds = [
            {"generation": 1, "finished": True, "outcome": "adopted", "evolver": {}},
            {"generation": 2, "finished": True, "outcome": "rejected", "evolver": {}},
        ]
        view_fail_acq = {
            "config": {"model_tools_enabled": True, "generations": 10},
            "rounds": base_rounds,
            "model_artifacts": [],
            "acquired_resources": [{"kind": "package", "package": "broken_pkg", "ok": False}],
        }
        self.assertTrue(should_discover_methods("autonomous", 3, view_fail_acq))

        # Successful acquisition (ok: True) marks Mode B explored
        view_ok_acq = {
            **view_fail_acq,
            "acquired_resources": [{"kind": "package", "package": "good_pkg", "ok": True}],
        }
        self.assertFalse(should_discover_methods("autonomous", 3, view_ok_acq))

        # Valid artifact keyed by artifact_digest (without digest key) also marks Mode B explored
        view_art_dig = {
            **view_fail_acq,
            "acquired_resources": [],
            "model_artifacts": [{"artifact_digest": "abcdef0123456789"}],
        }
        self.assertFalse(should_discover_methods("autonomous", 3, view_art_dig))

    # ------------------------------------------------------------------
    # Bug 9 [P2]: pareto.py disjoint-task pseudo-gain & NaN pollution in pareto_front
    # ------------------------------------------------------------------
    def test_09_extract_points_disjoint_tasks_and_pareto_front_nan(self) -> None:
        by_label = {
            "g1a": {
                "parent": "seed0",
                "status": "rejected",
                "decision": {"delta": 0.20, "tasks": [{"task": "t_old", "candidate": 0.50, "delta": 0.20}]},
            }
        }
        digests = {"g1a": "d_g1a"}
        abs_by_digest = {"d_g1a": {"score": 0.50, "tasks": {"t_old": 0.50}, "horizons": {}, "groups": {}}}
        inc_abs = {"score": 0.20, "tasks": {"t_new": 0.20}, "horizons": {}, "groups": {}}
        pts = extract_points(
            by_label,
            digests,
            parent="d_inc",
            cross_generation=True,
            incumbent_abs=inc_abs,
            abs_by_digest=abs_by_digest,
        )
        self.assertEqual(pts, [])

        # NaN filtering in pareto_front
        good_pt = ArchivePoint(
            label="good",
            digest="d_good",
            delta=0.05,
            win_share=0.75,
            horizons={1: 0.04},
            groups={"g": 0.03},
            status="rejected",
            parent="d_inc",
        )
        nan_delta_pt = ArchivePoint(
            label="nan_d",
            digest="d_nan1",
            delta=float("nan"),
            win_share=0.5,
            horizons={1: 0.01},
            groups={},
            status="rejected",
            parent="d_inc",
        )
        nan_ws_pt = ArchivePoint(
            label="nan_w",
            digest="d_nan2",
            delta=0.02,
            win_share=float("nan"),
            horizons={},
            groups={},
            status="rejected",
            parent="d_inc",
        )
        nan_h_pt = ArchivePoint(
            label="nan_h",
            digest="d_nan3",
            delta=0.01,
            win_share=0.5,
            horizons={1: float("nan")},
            groups={"g": float("nan")},
            status="rejected",
            parent="d_inc",
        )

        self.assertEqual(pareto_front([nan_delta_pt]), [])
        front = pareto_front([nan_delta_pt, nan_ws_pt, nan_h_pt, good_pt])
        self.assertEqual([p.label for p in front], ["good"])

    # ------------------------------------------------------------------
    # Bug 10 [P2]: pareto.py clade_progress beam_parent/view priority & extract_absolute_scores horizon dedup
    # ------------------------------------------------------------------
    def test_10_clade_progress_and_horizon_deduplication(self) -> None:
        # (a) beam_parent resolution & round incumbent fallback in clade_progress
        view_beam = {
            "incumbent": "inc0",
            "rounds": [
                {
                    "generation": 2,
                    "incumbent": "inc0",
                    "finished": True,
                    "candidates": [
                        {
                            "name": "b1",
                            "digest": "c1",
                            "parent": "inc0",
                            "beam_parent": "beam_p",
                            "decision": {"delta": -0.01},
                        },
                        {
                            "name": "b2",
                            "digest": "c2",
                            "parent": "inc0",
                            "beam_parent": "beam_p",
                            "decision": {"delta": -0.02},
                        },
                        {
                            "name": "fallback_inc",
                            "digest": "c3",
                            "decision": {"delta": 0.03},
                        },
                    ],
                    "episodes": [],
                }
            ],
        }
        cp = clade_progress(view_beam)
        self.assertIn("beam_p", cp)
        self.assertEqual(cp["beam_p"]["children"], 2)
        self.assertTrue(cp["beam_p"]["stagnant"])
        # fallback_inc (no base, no beam_parent, no parent) resolves to round_.get("incumbent") == "inc0"
        self.assertEqual(cp["inc0"]["children"], 1)
        self.assertAlmostEqual(cp["inc0"]["max_gain"], 0.03)

        # (b) view takes precedence over subset prior in clade_progress abs_map
        prior_subset = {
            "incumbent": "d_p",
            "rounds": [
                {
                    "generation": 1,
                    "incumbent": "seed",
                    "finished": True,
                    "candidates": [],
                    "episodes": [
                        {"episode": "ep:prior:1", "harness": "d_p", "task": "t1", "status": "finished", "score": 0.10},
                    ],
                }
            ],
        }
        cur_full = {
            "incumbent": "d_p",
            "rounds": [
                {
                    "generation": 1,
                    "incumbent": "d_p",
                    "finished": True,
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d_c",
                            "parent": "d_p",
                            "decision": {"delta": 0.50},
                        }
                    ],
                    "episodes": [
                        {"episode": "ep:cur:p1", "harness": "d_p", "task": "t1", "status": "finished", "score": 0.10},
                        {"episode": "ep:cur:p2", "harness": "d_p", "task": "t2", "status": "finished", "score": 0.90},
                        {"episode": "ep:cur:c2", "harness": "d_c", "task": "t2", "status": "finished", "score": 0.85},
                    ],
                }
            ],
        }
        cp_prio = clade_progress(cur_full, prior=[prior_subset])
        # Shared task between d_p and d_c is t2 (0.85 - 0.90 = -0.05);
        # if prior shadowed d_p, d_p would only have t1 (disjoint -> skipped!)
        self.assertIn("d_p", cp_prio)
        self.assertAlmostEqual(cp_prio["d_p"]["max_gain"], -0.05)

        # (c) extract_absolute_scores deduplicates episode horizons vs template_attribution.episode_horizons
        view_h = {
            "rounds": [
                {
                    "generation": 1,
                    "incumbent": "h1",
                    "finished": True,
                    "candidates": [],
                    "episodes": [
                        {
                            "episode": "ep1",
                            "harness": "h1",
                            "task": "t1",
                            "status": "finished",
                            "score": 0.10,
                            "horizons": {1: 0.10},
                        },
                        {
                            "episode": "ep2",
                            "harness": "h1",
                            "task": "t1",
                            "status": "finished",
                            "score": 0.10,
                            "horizons": {1: 0.10},
                        },
                        {
                            "episode": "ep3",
                            "harness": "h1",
                            "task": "t2",
                            "status": "finished",
                            "score": 0.50,
                            "horizons": {1: 0.50},
                        },
                    ],
                    "template_attribution": {
                        "arms": {
                            "inc": {
                                "harness": "h1",
                                "tasks": {
                                    "t1": {"episode_mean": 0.10, "episode_horizons": {1: 0.10}},
                                    "t2": {"episode_mean": 0.50, "episode_horizons": {1: 0.50}},
                                },
                            }
                        }
                    },
                }
            ]
        }
        abs_h = extract_absolute_scores(view_h)
        # Without dedup, mean was (0.10+0.10+0.50+0.10+0.50)/5 = 0.26;
        # with dedup it is (0.10+0.10+0.50)/3 = 0.233333...
        self.assertAlmostEqual(abs_h["h1"]["horizons"][1], (0.10 + 0.10 + 0.50) / 3.0, places=6)

    # ------------------------------------------------------------------
    # Bug 11 [P2]: playbook.py build_experience_playbook preserves prior curated & chronological order
    # ------------------------------------------------------------------
    def test_11_build_experience_playbook_prior_curated_and_order(self) -> None:
        gbdt_cand = {
            "name": "a",
            "digest": "d_p1",
            "parent": "d_seed",
            "status": "adopted",
            "changes": [{"path": "template/predictor.py", "patch": "+self.m = LGBMRegressor()\n"}],
            "decision": {
                "adopted": True,
                "delta": 0.04,
                "tasks": [{"task": "t1", "delta": 0.04, "candidate": 0.34, "incumbent": 0.30}],
                "horizons": {1: 0.04},
            },
        }
        prior_run_with_curated = {
            "run_id": "evo:prior_1",
            "incumbent": "d_p1",
            "seed": {"digest": "d_seed"},
            "rounds": [_make_min_round(1, "d_seed", [gbdt_cand], adopted="a")],
            "playbook_deltas": [
                {
                    "generation": 1,
                    "source": "curated",
                    "ops": [
                        {
                            "op": "REFINE_CONDITION",
                            "id": "exp-gbdt",
                            "title": "GBDT",
                            "condition": "CUSTOM_CURATED_BOUNDARY",
                            "guidance": "Keep max_depth <= 4",
                            "evidence_refs": [{"gen": 1, "cand": "g1a", "delta": 0.04}],
                        }
                    ],
                }
            ],
        }
        cur_empty_view = {"run_id": "evo:cur", "incumbent": "d_seed", "seed": {"digest": "d_seed"}, "rounds": []}
        pb = build_experience_playbook(cur_empty_view, prior=[prior_run_with_curated])
        gbdt_entry = next(e for e in pb["entries"] if e["id"] == "exp-gbdt")
        self.assertIn("CUSTOM_CURATED_BOUNDARY", gbdt_entry["condition"])
        self.assertEqual(gbdt_entry["status"], "inherited_provisional")

        # Own entries must NEVER be overridden by prior curated entries
        own_gbdt_cand = {**gbdt_cand, "digest": "d_own1"}
        cur_with_own = {
            "run_id": "evo:cur_own",
            "incumbent": "d_own1",
            "seed": {"digest": "d_seed"},
            "rounds": [_make_min_round(1, "d_seed", [own_gbdt_cand], adopted="a")],
        }
        pb_own = build_experience_playbook(cur_with_own, prior=[prior_run_with_curated])
        own_gbdt = next(e for e in pb_own["entries"] if e["id"] == "exp-gbdt")
        self.assertNotIn("CUSTOM_CURATED_BOUNDARY", own_gbdt["condition"])
        self.assertEqual(own_gbdt["status"], "absorbed_in_incumbent")

        # Chronological folding: prior=[newer, older] (newest-first) folds oldest-to-newest
        older_prior = {
            "run_id": "evo:older",
            "incumbent": "d_old",
            "seed": {"digest": "d_seed"},
            "rounds": [
                _make_min_round(
                    1,
                    "d_seed",
                    [
                        {
                            "name": "a",
                            "digest": "d_old",
                            "parent": "d_seed",
                            "status": "rejected",
                            "changes": [{"path": "template/predictor.py", "patch": "+self.m = Ridge()\n"}],
                            "decision": {
                                "adopted": False,
                                "delta": -0.02,
                                "tasks": [{"task": "t1", "delta": -0.02, "candidate": 0.28, "incumbent": 0.30}],
                            },
                        }
                    ],
                )
            ],
        }
        newer_prior = {
            "run_id": "evo:newer",
            "incumbent": "d_new",
            "seed": {"digest": "d_seed"},
            "rounds": [
                _make_min_round(
                    1,
                    "d_seed",
                    [
                        {
                            "name": "b",
                            "digest": "d_new",
                            "parent": "d_seed",
                            "status": "adopted",
                            "changes": [{"path": "template/predictor.py", "patch": "+self.m = Ridge()\n"}],
                            "decision": {
                                "adopted": True,
                                "delta": 0.05,
                                "tasks": [{"task": "t1", "delta": 0.05, "candidate": 0.35, "incumbent": 0.30}],
                            },
                        }
                    ],
                    adopted="b",
                )
            ],
        }
        pb_order = build_experience_playbook(cur_empty_view, prior=[newer_prior, older_prior])
        ridge_entry = next(e for e in pb_order["entries"] if e["id"] == "exp-linear_ridge")
        # Oldest (g1a, -0.02) must precede newest (g1b, +0.05)
        self.assertEqual([r["cand"] for r in ridge_entry["evidence_refs"]], ["g1a", "g1b"])
        self.assertEqual(ridge_entry["status"], "inherited_provisional")

    # ------------------------------------------------------------------
    # Bug 12 [P2]: discovery.py discovery_sources handles truncated gzip & bad JSON lines
    # ------------------------------------------------------------------
    def test_12_discovery_sources_truncated_gzip_and_bad_json(self) -> None:
        line1 = _make_search_call_line(
            "ecological time series forecasting",
            "https://arxiv.org/abs/2501.00001",
            "Paper 1",
        )
        line2 = _make_search_call_line(
            "physics informed neural forecasting",
            "https://arxiv.org/abs/2501.00002",
            "Paper 2",
        )

        with tempfile.TemporaryDirectory() as tmp:
            # (a) Truncated gzip (missing trailer -> EOFError)
            traj_trunc = Path(tmp) / "trunc"
            traj_trunc.mkdir()
            gz_path = traj_trunc / "llm_calls.jsonl.gz"
            with gzip.open(gz_path, "wt", encoding="utf-8") as gz:
                gz.write(line1 + "\n")
                gz.write(line2 + "\n")
            raw_bytes = gz_path.read_bytes()
            gz_path.write_bytes(raw_bytes[:-6])

            sources, leads, queries = discovery_sources(traj_trunc)
            self.assertIn("https://arxiv.org/abs/2501.00001", sources)
            self.assertGreaterEqual(len(leads), 1)
            self.assertGreaterEqual(len(queries), 1)

            # (b) Corrupt middle JSON line skipped without dropping subsequent valid lines
            traj_bad = Path(tmp) / "bad_json"
            traj_bad.mkdir()
            with gzip.open(traj_bad / "llm_calls.jsonl.gz", "wt", encoding="utf-8") as gz:
                gz.write(line1 + "\n")
                gz.write("{corrupted_json_line\n")
                gz.write('"not_a_dict"\n')
                gz.write(line2 + "\n")

            sources2, leads2, queries2 = discovery_sources(traj_bad)
            self.assertIn("https://arxiv.org/abs/2501.00001", sources2)
            self.assertIn("https://arxiv.org/abs/2501.00002", sources2)
            self.assertEqual(len(leads2), 2)
            self.assertEqual(len(queries2), 2)

    # ------------------------------------------------------------------
    # Bug 13 [P2]: experience.py multi-unit horizon keys in YAML & _check_expectations
    # ------------------------------------------------------------------
    def test_13_multi_unit_horizon_keys_frontmatter_and_expectations(self) -> None:
        proposal_inline = (
            "---\n"
            "base: incumbent\n"
            "mechanism_tags: [gbdt]\n"
            'expected_direction: {overall: "+", 1h:24: "+", "h=1d:7": "+", horizon=1h:6: "+"}\n'
            "---\n"
            "Body text.\n"
        )
        spec = parse_hypothesis(proposal_inline)
        self.assertTrue(spec.has_frontmatter)
        self.assertEqual(
            spec.expected_direction,
            {"overall": "+", "1h:24": "+", "h=1d:7": "+", "horizon=1h:6": "+"},
        )

        # Also test block YAML map style
        proposal_block = (
            "---\n"
            "expected_direction:\n"
            "  overall: +\n"
            "  1h:24: +\n"
            "  h=1d:7: +\n"
            "---\n"
        )
        spec_block = parse_hypothesis(proposal_block)
        self.assertEqual(spec_block.expected_direction, {"overall": "+", "1h:24": "+", "h=1d:7": "+"})

        res = _check_expectations(
            spec,
            hidden_delta=0.02,
            horizons={"1h:24": -0.05, "1d:7": -0.04, "1h:6": 0.03},
            groups={},
            local_uq_delta=None,
        )
        self.assertEqual(res["checked"], 4)
        self.assertEqual(res["matched"], 2)
        self.assertEqual(len(res["surprises"]), 2)
        surprise_txt = "\n".join(res["surprises"])
        self.assertIn("1h:24", surprise_txt)
        self.assertIn("1d:7", surprise_txt)

        # Standard numeric horizon prefix still works alongside multi-unit keys
        spec_num = parse_hypothesis('---\nexpected_direction: {h=24: "+"}\n---\n')
        res_num = _check_expectations(
            spec_num,
            hidden_delta=0.0,
            horizons={24: -0.03},
            groups={},
            local_uq_delta=None,
        )
        self.assertEqual(res_num["checked"], 1)
        self.assertEqual(res_num["matched"], 0)
        self.assertEqual(len(res_num["surprises"]), 1)


if __name__ == "__main__":
    unittest.main()
