"""V11 verification recovery, archive roundtrip, equal-history benchmark, lock hygiene, and docs calibration tests."""

from __future__ import annotations

import json
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.domains import load_domains
from ecogym.episodes import classical, expert
from ecogym.episodes.history import fold_episode
from ecogym.episodes.judge import JUDGE_PROTOCOL, predictor_spec
from ecogym.episodes.tools import snapshot
from ecogym.episodes.trajectory import (
    attempt_files,
    extract_submission,
    store,
    submission_files,
)
from ecogym.episodes.workspace import export_visible
from ecogym.evaluation.harness import Bench
from ecogym.evaluation.harness import reference_scores as harness_reference_scores
from ecogym.evolution import verify
from ecogym.evolution.loop import EvolveConfig
from ecogym.harness import Harness, fork, normalize, resolve
from ecogym.harness import store as store_harness
from ecogym.kernel.ledger import Ledger
from ecogym.protocol.views import LeakageError
from ecogym.service import ApiError, Service
from ecogym.task.suite import SuiteGates, suite_spec

from .helpers import requires_agc, synthetic_bench

REPO_ROOT = Path(__file__).resolve().parents[2]


class HoldoutRecoveryAndIsolationTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.ledger = self.root / "ledger.sqlite3"
        self.run = "evo:demo"
        self.config = EvolveConfig(suite="demo", model="deepseek-v4-flash", minutes=8, tokens=3000, retries=2)
        self.train = [SimpleNamespace(id="train_a")]
        self.holdout = [SimpleNamespace(id="holdout_a")]
        self.suite = SimpleNamespace(
            id="demo",
            digest="suite-demo",
            gates=SuiteGates(),
            train=("train_a",),
            holdout=("holdout_a",),
            tasks=lambda side: self.train if side == "train" else self.holdout,
        )
        for name, value in (
            ("ecogym_home", lambda: self.root),
            ("scratch_root", lambda: self.root),
            ("suite_spec", lambda _: self.suite),
        ):
            mock = patch.object(verify, name, value)
            mock.start()
            self.addCleanup(mock.stop)

    def append(self, kind: str, body: dict, *, run: str | None = None):
        with Ledger(self.ledger) as db:
            return db.append(run or self.run, kind, body)

    def start_run(self, *, run: str | None = None, seed: dict | None = None, final: str = "new",
                  suite_train: list[str] | None = None, episodes: list[dict] | None = None):
        target = run or self.run
        self.append(
            "evolve_started",
            {
                "seed": seed or {"digest": "seed"},
                "suite": {"id": "demo", "digest": "suite-demo", "train": suite_train or ["train_a"]},
                "config": self.config.to_dict(),
            },
            run=target,
        )
        if episodes is not None:
            self.append("round_started", {"generation": 0, "incumbent": (seed or {"digest": "seed"})["digest"]},
                        run=target)
            self.append("episodes_finished", {"episodes": episodes}, run=target)
            self.append("round_finished", {"incumbent": final}, run=target)
        return self.append("evolve_finished", {"final": final}, run=target)

    def test_verify_holdout_retries_infra_failed_with_empty_scored_without_keyerror(self):
        self.start_run()
        attempts: dict[str, int] = {}

        def fake_run(ep_config, *_args, **_kwargs):
            idx = attempts.get(ep_config.harness, 0)
            attempts[ep_config.harness] = idx + 1
            if ep_config.harness == "seed" and idx == 0:
                return {"episode": "ep:infra0", "status": "infra_failed", "score": None,
                        "scored": {}, "predictions": None}
            if ep_config.harness == "new" and idx == 0:
                return {"episode": "ep:infra1", "status": "infra_failed", "score": None,
                        "scored": None, "predictions": None}
            ep_id = f"ep:ok-{ep_config.harness}-{idx}"
            pred = self.root / f"{ep_config.harness}.npz"
            pred.touch()
            self.append(
                "episode_started",
                {
                    "task_id": "holdout_a",
                    "harness": {"digest": ep_config.harness},
                    "model": "deepseek-v4-flash",
                    "minutes": 8,
                    "tokens": 3000,
                    "local_selection": ep_config.local_selection,
                    "expert_until": ep_config.expert_until,
                    "context": dict(ep_config.context),
                },
                run=ep_id,
            )
            self.append(
                "episode_scored",
                {"digest": ep_id + "-prog", "score": 0.25, "interval": [0.1, 0.4],
                 "predictions": pred.name, "judge_protocol": JUDGE_PROTOCOL, "status": "ok"},
                run=ep_id,
            )
            self.append("episode_finished", {"status": "finished", "trajectory": {"dir": str(self.root)}}, run=ep_id)
            return {
                "episode": ep_id,
                "status": "finished",
                "score": 0.25,
                "predictions": str(pred),
                "scored": {"interval": [0.1, 0.4], "judge_protocol": JUDGE_PROTOCOL, "status": "ok"},
            }

        def open_bench(task, benches):
            benches[task] = object()

        with (
            patch.object(verify, "_open", side_effect=open_bench),
            patch.object(verify, "exposure_key", side_effect=lambda _, harness, *a, **kw: f"exp-{harness}"),
            patch.object(verify, "run_episode", side_effect=fake_run) as runs,
            patch.object(verify, "load_predictions"),
            patch.object(verify, "_compare", return_value=None),
        ):
            body = verify.verify_holdout(self.ledger, self.run)

        self.assertEqual(runs.call_count, 4)  # seed fail+ok, new fail+ok
        self.assertTrue(body["complete"])
        self.assertEqual(body["status"], "verified")
        self.assertEqual(body["missing"], [])
        self.assertEqual(body["versions"]["seed"]["episodes"]["holdout_a"]["episode"], "ep:ok-seed-1")
        self.assertEqual(body["versions"]["final"]["episodes"]["holdout_a"]["episode"], "ep:ok-new-1")

    def test_verify_holdout_exhausted_infra_failed_records_incomplete_cleanly(self):
        self.config = EvolveConfig(suite="demo", model="deepseek-v4-flash", minutes=8, tokens=3000, retries=1)
        self.start_run()

        def fake_run(ep_config, *_args, **_kwargs):
            if ep_config.harness == "seed":
                return {"episode": f"ep:down-{ep_config.context['attempt']}", "status": "infra_failed",
                        "score": None, "scored": {}, "predictions": None}
            pred = self.root / "final.npz"
            pred.touch()
            return {
                "episode": "ep:final-ok",
                "status": "finished",
                "score": 0.3,
                "predictions": str(pred),
                "scored": {"interval": [0.2, 0.4], "judge_protocol": JUDGE_PROTOCOL, "status": "ok"},
            }

        with (
            patch.object(verify, "_open", side_effect=lambda task, benches: benches.setdefault(task, object())),
            patch.object(verify, "exposure_key", side_effect=lambda _, harness, *a, **kw: f"exp-{harness}"),
            patch.object(verify, "run_episode", side_effect=fake_run) as runs,
            patch.object(verify, "load_predictions"),
            patch.object(verify, "_compare", return_value=None),
        ):
            body = verify.verify_holdout(self.ledger, self.run)

        self.assertEqual(runs.call_count, 3)  # seed tried 2 times (retries=1), final succeeded once
        self.assertFalse(body["complete"])
        self.assertEqual(body["status"], "incomplete")
        self.assertEqual(body["missing"], [{"version": "seed", "task": "holdout_a", "reason": "unscored_episode"}])
        failed = body["versions"]["seed"]["episodes"]["holdout_a"]
        self.assertEqual(failed["status"], "infra_failed")
        self.assertIsNone(failed["interval"])
        self.assertIsNone(failed["score"])
        self.assertEqual(body["versions"]["final"]["episodes"]["holdout_a"]["episode"], "ep:final-ok")

    def test_fold_episode_preserves_expert_until_and_timeouts(self):
        with Ledger(self.ledger) as db:
            db.append(
                "ep:full",
                "episode_started",
                {
                    "task_id": "holdout_a",
                    "harness": {"digest": "seed"},
                    "model": "deepseek-v4-flash",
                    "minutes": 8,
                    "tokens": 3000,
                    "local_selection": "walk_forward/1",
                    "expert_until": 77,
                    "timeouts": {"upstream_timeout": 180.0, "stream_timeout": 180.0},
                    "context": {"role": "holdout"},
                },
            )
            db.append(
                "ep:legacy",
                "episode_started",
                {
                    "task_id": "holdout_a",
                    "harness": {"digest": "seed"},
                    "model": "deepseek-v4-flash",
                    "minutes": 8,
                    "tokens": 3000,
                    "local_selection": "walk_forward/1",
                    "context": {"role": "holdout"},
                },
            )
            rec_full = fold_episode(db.events("ep:full"))
            rec_legacy = fold_episode(db.events("ep:legacy"))

        self.assertEqual(rec_full["expert_until"], 77)
        self.assertEqual(rec_full["timeouts"], {"upstream_timeout": 180.0, "stream_timeout": 180.0})
        self.assertIsNone(rec_legacy["expert_until"])
        self.assertIsNone(rec_legacy["timeouts"])
        # Neither expert_until nor timeouts alters conditions_of or triggers holdout_conditions_differ
        self.assertEqual(verify.conditions_of(rec_full), verify.conditions_of(rec_legacy))

    def test_verify_holdout_freezes_expert_until_and_keeps_exposure_key_invariant(self):
        with Ledger(self.ledger) as db:
            expert.add_note(db, "*", "pre-finish expert guidance")
        finish_ev = self.start_run()
        with Ledger(self.ledger) as db:
            expert.add_note(db, "*", "post-finish expert note that must not leak")

        seen_until: list[int | None] = []
        seen_keys: list[str] = []
        bench = synthetic_bench()
        base_key = verify.exposure_key(bench, "seed", "model_selection", verify.HOLDOUT,
                                       conditions=verify.holdout_conditions(self.config))

        def fake_run(ep_config, *_args, **_kwargs):
            seen_until.append(ep_config.expert_until)
            seen_keys.append(ep_config.context["exposure"])
            if len(seen_until) == 1:
                with Ledger(self.ledger) as db:
                    expert.add_note(db, "*", "mid-retry expert note")
                return {"episode": "ep:retry0", "status": "infra_failed", "score": None,
                        "scored": {}, "predictions": None}
            pred = self.root / f"{ep_config.harness}.npz"
            pred.touch()
            ep_id = f"ep:{ep_config.harness}-{len(seen_until)}"
            self.append(
                "episode_started",
                {
                    "task_id": "holdout_a",
                    "harness": {"digest": ep_config.harness},
                    "model": "deepseek-v4-flash",
                    "minutes": 8,
                    "tokens": 3000,
                    "local_selection": ep_config.local_selection,
                    "expert_until": ep_config.expert_until,
                    "timeouts": {"upstream_timeout": 180.0},
                    "context": dict(ep_config.context),
                },
                run=ep_id,
            )
            self.append(
                "episode_scored",
                {"digest": ep_id + "-prog", "score": 0.2, "interval": None,
                 "predictions": pred.name, "judge_protocol": JUDGE_PROTOCOL, "status": "ok"},
                run=ep_id,
            )
            self.append("episode_finished", {"status": "finished", "trajectory": {"dir": str(self.root)}}, run=ep_id)
            return {
                "episode": ep_id,
                "status": "finished",
                "score": 0.2,
                "predictions": str(pred),
                "scored": {"interval": None, "judge_protocol": JUDGE_PROTOCOL, "status": "ok"},
            }

        with (
            patch.object(verify, "_open", side_effect=lambda task, benches: benches.setdefault(task, bench)),
            patch.object(verify, "run_episode", side_effect=fake_run),
            patch.object(verify, "load_predictions"),
            patch.object(verify, "_compare", return_value=None),
        ):
            body = verify.verify_holdout(self.ledger, self.run, concurrency=1)

        self.assertEqual(body["expert_until"], finish_ev.seq)
        self.assertTrue(seen_until)
        self.assertEqual(set(seen_until), {finish_ev.seq})
        # Exposure key for seed must equal the pure key without expert_until
        self.assertEqual(seen_keys[0], base_key)
        self.assertEqual(seen_keys[1], base_key)
        # Re-checking _holdout_record succeeds cleanly with folded expert_until & timeouts
        with Ledger(self.ledger) as db:
            seed_ep = body["versions"]["seed"]["episodes"]["holdout_a"]["episode"]
            rec = verify._holdout_record(db, seed_ep, "seed", "holdout_a", verify.holdout_conditions(self.config))
            self.assertIsNotNone(rec)
            self.assertEqual(rec["expert_until"], finish_ev.seq)

    def test_cross_suite_holdout_leak_guard_blocks_inherited_overlap(self):
        # Source run trained on holdout_a and adopted h_leaked
        self.append(
            "evolve_started",
            {
                "seed": {"digest": "seed"},
                "suite": {"id": "wide", "digest": "suite-wide", "train": ["train_a", "holdout_a"]},
                "config": self.config.to_dict(),
            },
            run="evo:source",
        )
        self.append("round_started", {"generation": 1, "incumbent": "seed"}, run="evo:source")
        self.append("candidate_proposed", {"generation": 1, "name": "a", "digest": "h_leaked"}, run="evo:source")
        self.append("harness_adopted", {"generation": 1, "name": "a", "digest": "h_leaked", "delta": 0.05},
                    run="evo:source")
        self.append("round_finished", {"generation": 1, "incumbent": "h_leaked", "adopted": "a"}, run="evo:source")
        self.append("evolve_finished", {"final": "h_leaked"}, run="evo:source")

        # Target run inherits h_leaked (without even needing from_run — detected via ancestry!)
        self.start_run(run="evo:target_ancestry", seed={"digest": "h_leaked"}, final="h_leaked")
        # Also test explicit from_run with a different digest
        self.start_run(run="evo:target_from", seed={"digest": "h_other", "from_run": "evo:source"}, final="h_other")
        # Clean run trained on disjoint tasks
        self.append(
            "evolve_started",
            {
                "seed": {"digest": "seed"},
                "suite": {"id": "clean", "digest": "suite-clean", "train": ["train_a"]},
                "config": self.config.to_dict(),
            },
            run="evo:clean_src",
        )
        self.append("round_started", {"generation": 1, "incumbent": "seed"}, run="evo:clean_src")
        self.append("harness_adopted", {"generation": 1, "name": "a", "digest": "h_clean", "delta": 0.02},
                    run="evo:clean_src")
        self.append("round_finished", {"generation": 1, "incumbent": "h_clean", "adopted": "a"}, run="evo:clean_src")
        self.append("evolve_finished", {"final": "h_clean"}, run="evo:clean_src")
        self.start_run(run="evo:target_clean", seed={"digest": "h_clean", "from_run": "evo:clean_src"}, final="h_clean")

        with Ledger(self.ledger) as db:
            leaks_anc = verify.holdout_leakage(db, verify.fold(db.events("evo:target_ancestry")), ["holdout_a"])
            leaks_from = verify.holdout_leakage(db, verify.fold(db.events("evo:target_from")), ["holdout_a"])
            leaks_clean = verify.holdout_leakage(db, verify.fold(db.events("evo:target_clean")), ["holdout_a"])

        self.assertEqual(len(leaks_anc), 1)
        self.assertEqual(leaks_anc[0]["source_run"], "evo:source")
        self.assertEqual(leaks_anc[0]["tasks"], ["holdout_a"])
        self.assertEqual(len(leaks_from), 1)
        self.assertEqual(leaks_clean, [])

        with (
            patch.object(verify, "run_episode") as runs,
            self.assertRaises(LeakageError),
        ):
            verify.verify_holdout(self.ledger, "evo:target_ancestry")
        runs.assert_not_called()


class TrajectoryArchiveRoundtripTests(unittest.TestCase):
    def test_timeout_workspace_archived_and_extracted_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root, programs, traj = base / "ep", base / "programs", base / "traj"
            work_sub = root / "work" / "submission"
            work_sub.mkdir(parents=True)
            (work_sub / "predictor.py").write_text("# stale work copy\nclass Predictor: pass\n", encoding="utf-8")

            ws_prog = programs / "timeout-workspace" / "program"
            ws_prog.mkdir(parents=True)
            ws_code = b"# ratcheted timeout workspace program\nclass Predictor:\n    pass\n"
            (ws_prog / "predictor.py").write_bytes(ws_code)
            snap_dir = base / "snap"
            snap_dir.mkdir()
            ws_digest = snapshot(ws_prog, snap_dir)

            store(root, traj, None, programs=programs)
            with tarfile.open(traj / "workspace.tar.gz") as arc:
                names = arc.getnames()
            self.assertIn("timeout-workspace/program/predictor.py", names)

            scored = {
                "n": 3,
                "digest": ws_digest,
                "auto": False,
                "auto_ratchet": True,
                "auto_workspace_ratchet": True,
                "start": False,
            }
            files = submission_files(traj, scored)
            self.assertEqual(files.get("predictor.py"), ws_code)
            self.assertEqual(attempt_files(traj, "timeout-workspace").get("predictor.py"), ws_code)

            replay = extract_submission(traj, scored, base / "replay")
            self.assertEqual((replay / "predictor.py").read_bytes(), ws_code)

    def test_legacy_timeout_workspace_falls_back_to_work_submission_with_digest_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root, traj = base / "ep", base / "traj"
            work_sub = root / "work" / "submission"
            work_sub.mkdir(parents=True)
            code = b"class Predictor:\n    def fit(self, *a): pass\n"
            (work_sub / "predictor.py").write_bytes(code)
            snap_dir = base / "snap"
            snap_dir.mkdir()
            digest_ok = snapshot(work_sub, snap_dir)

            # Archive without timeout-workspace (legacy archive)
            store(root, traj, None)
            scored_ok = {"n": 1, "digest": digest_ok, "auto": False, "auto_ratchet": True,
                         "auto_workspace_ratchet": True, "start": False}
            replay = extract_submission(traj, scored_ok, base / "replay-ok")
            self.assertEqual((replay / "predictor.py").read_bytes(), code)

            scored_bad = {**scored_ok, "digest": "0" * 64}
            self.assertEqual(submission_files(traj, scored_bad), {})
            with self.assertRaises(FileNotFoundError):
                extract_submission(traj, scored_bad, base / "replay-bad")


class TemplateDirectSealedVerificationTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.ledger = self.root / "ledger.sqlite3"
        self.run = "evo:fast"
        self.config = EvolveConfig(suite="demo", model="deepseek-v4-flash", minutes=8, tokens=3000, repeats=2)
        self.train = [SimpleNamespace(id="train_a")]
        self.holdout: list = []
        self.suite = SimpleNamespace(
            id="demo",
            digest="suite-demo",
            gates=SuiteGates(),
            tasks=lambda side: self.train if side == "train" else self.holdout,
        )
        for name, value in (
            ("ecogym_home", lambda: self.root),
            ("scratch_root", lambda: self.root),
            ("suite_spec", lambda _: self.suite),
        ):
            mock = patch.object(verify, name, value)
            mock.start()
            self.addCleanup(mock.stop)
        env_patch = patch.dict("os.environ", {"ECOGYM_HOME": str(self.root)})
        env_patch.start()
        self.addCleanup(env_patch.stop)

    def append(self, kind: str, body: dict, *, run: str | None = None):
        with Ledger(self.ledger) as db:
            db.append(run or self.run, kind, body)

    def _make_stored_harness(self, name: str, suffix_comment: str) -> tuple[Harness, str]:
        base_seed = resolve("seed")
        work = self.root / f"build-{name}"
        fork(base_seed, work)
        pred_path = work / "template" / "predictor.py"
        pred_path.write_text(pred_path.read_text(encoding="utf-8") + f"\n# {suffix_comment}\n", encoding="utf-8")
        h = store_harness(normalize(work, name=name, parent=base_seed.digest, author="agent"))
        snap_dir = self.root / f"snap-{name}"
        snap_dir.mkdir()
        tpl_digest = snapshot(h.root / "template", snap_dir)
        return h, tpl_digest

    def _add_agent_episode(self, ep_id: str, harness_digest: str, *, task: str = "train_a") -> dict:
        (self.root / "agent.npz").touch()
        self.append(
            "episode_started",
            {
                "task_id": task,
                "harness": {"digest": harness_digest},
                "model": "deepseek-v4-flash",
                "minutes": 8,
                "tokens": 3000,
                "local_selection": self.config.local_selection,
                "context": {"role": "incumbent"},
            },
            run=ep_id,
        )
        self.append(
            "episode_scored",
            {"digest": ep_id + "-prog", "score": 0.15, "interval": None,
             "predictions": "agent.npz", "judge_protocol": JUDGE_PROTOCOL},
            run=ep_id,
        )
        self.append("episode_finished", {"status": "finished", "trajectory": {"dir": str(self.root)}}, run=ep_id)
        return {"episode": ep_id, "task": task, "harness": harness_digest, "status": "finished",
                "predictions": str(self.root / "agent.npz")}

    def test_pure_fast_track_winner_verifies_on_validation_and_final_test_via_template_direct(self):
        seed_h, _ = self._make_stored_harness("seed-copy", "seed version")
        fast_h, fast_tpl_digest = self._make_stored_harness("g6d-fast", "fast-track winner")

        self.append(
            "evolve_started",
            {"seed": {"digest": seed_h.digest}, "suite": {"digest": "suite-demo"}, "config": self.config.to_dict()},
        )
        # Round 0: agent episodes for seed
        self.append("round_started", {"generation": 0, "incumbent": seed_h.digest})
        ep0 = self._add_agent_episode("ep:s0", seed_h.digest)
        ep1 = self._add_agent_episode("ep:s1", seed_h.digest)
        self.append("episodes_finished", {"episodes": [ep0, ep1]})
        self.append("round_finished", {"generation": 0, "incumbent": seed_h.digest})
        # Round 1: pure fast-track round adopting fast_h (NO agent episodes for fast_h!)
        self.append("round_started", {"generation": 1, "incumbent": seed_h.digest})
        self.append("candidate_proposed", {"generation": 1, "name": "a", "digest": fast_h.digest})
        self.append("round_planned", {"id": "plan-1", "fast_track": True})
        self.append(
            "episodes_finished",
            {
                "episodes": [
                    {"episode": "fast:g1-inc", "task": "train_a", "harness": seed_h.digest, "role": "incumbent",
                     "status": "finished", "score": 0.15, "fast_track": True},
                    {"episode": "fast:g1-a", "task": "train_a", "harness": fast_h.digest, "role": "candidate",
                     "candidate": "a", "status": "finished", "score": 0.25, "fast_track": True,
                     "program_digest": fast_tpl_digest},
                ]
            },
        )
        self.append("harness_adopted", {"generation": 1, "name": "a", "digest": fast_h.digest, "delta": 0.10})
        self.append("round_finished", {"generation": 1, "incumbent": fast_h.digest, "adopted": "a"})
        self.append("evolve_finished", {"final": fast_h.digest})

        bench = synthetic_bench()
        with (
            patch.object(verify, "_key_bench", return_value=bench),
            Ledger(self.ledger) as db,
        ):
            view = verify.fold(db.events(self.run))
            looks, missing = verify.sealed_plan(db, view, self.suite, "validation")

        self.assertEqual(missing, [])
        by_label = {look.label: look for look in looks}
        # V32 O18: unfrozen seed pairs as template_direct on fast-track train task for scale parity
        self.assertEqual(by_label["seed"].mode, verify.TEMPLATE_DIRECT)
        self.assertEqual(by_label["final"].mode, verify.TEMPLATE_DIRECT)
        self.assertEqual(by_label["final"].conditions, {"mode": verify.TEMPLATE_DIRECT})

        # Exposure key for template_direct must be strictly distinct from an episode-backed look on the same harness
        ep_conditions = verify.holdout_conditions(self.config)
        ep_like = verify.Look("final", fast_h.digest, "train_a", ("ep:other",), ep_conditions)
        self.assertNotEqual(
            verify.look_key(bench, by_label["final"], "validation"),
            verify.look_key(bench, ep_like, "validation"),
        )

        # Verify _extract extracts the real template directory for template_direct
        extracted_dir = self.root / "extract-check"
        extracted_dir.mkdir()
        programs, problems = verify._extract(self.ledger, by_label["final"], extracted_dir)
        self.assertEqual(problems, [])
        self.assertEqual(len(programs), 1)
        self.assertTrue((programs[0][1] / "predictor.py").is_file())
        self.assertIn("fast-track winner", (programs[0][1] / "predictor.py").read_text(encoding="utf-8"))

        # End-to-end validation -> final_test (must NOT raise PermissionError!)
        judged_modes: list[str] = []

        def fake_judge(_bench, program_dir, stage, *_args, **_kwargs):
            judged_modes.append(f"{stage}:{program_dir.name}")
            return {"status": "ok", "score": 0.22, "interval": [0.1, 0.3], "coverage": 1.0,
                    "origins": 5, "cells": []}, object()

        def fake_extract(ledger_path, look, scratch):
            if look.mode == verify.TEMPLATE_DIRECT:
                return verify._extract_template_direct(look, scratch)
            out = []
            for idx, ep in enumerate(look.episodes):
                d = scratch / f"ep-{idx}"
                d.mkdir(parents=True, exist_ok=True)
                out.append((ep, d))
            return out, []

        with (
            patch.object(verify, "_key_bench", return_value=bench),
            patch.object(verify, "_open", return_value=bench),
            patch.object(verify, "discover_runtime", return_value=object()),
            patch.object(verify, "_extract", side_effect=fake_extract),
            patch.object(verify, "judge_program", side_effect=fake_judge),
            patch.object(verify, "save_predictions", side_effect=lambda path, *_: path.write_text("pred")),
            patch.object(verify, "_evaluations", return_value=(object(),)),
            patch.object(verify, "_compare", return_value={"adopted": True, "delta": 0.08}),
        ):
            # Paired template_direct on train_a passes by default without needing allow_mixed_scope=True
            val_body = verify.verify_sealed(self.ledger, self.run, "validation")
            ft_body = verify.verify_sealed(self.ledger, self.run, "final_test")

        self.assertTrue(val_body["complete"])
        self.assertEqual(val_body["status"], "verified")
        self.assertEqual(val_body["scope"], verify.TEMPLATE_DIRECT)
        self.assertEqual(val_body["mode"], verify.TEMPLATE_DIRECT)
        self.assertFalse(val_body.get("mixed_scope", False))
        self.assertEqual(val_body["versions"]["seed"]["tasks"]["train_a"]["mode"], verify.TEMPLATE_DIRECT)
        self.assertEqual(val_body["versions"]["final"]["tasks"]["train_a"]["mode"], verify.TEMPLATE_DIRECT)

        self.assertTrue(ft_body["complete"])
        self.assertEqual(ft_body["status"], "verified")
        self.assertEqual(ft_body["scope"], verify.TEMPLATE_DIRECT)
        self.assertEqual(ft_body["mode"], verify.TEMPLATE_DIRECT)
        self.assertEqual(val_body["plan"], ft_body["plan"])
        # Re-running validation/final_test is idempotent and does not re-judge
        with (
            patch.object(verify, "_key_bench", return_value=bench),
            patch.object(verify, "_open", return_value=bench),
            patch.object(verify, "judge_program") as judge_again,
        ):
            val_again = verify.verify_sealed(self.ledger, self.run, "validation")
            ft_again = verify.verify_sealed(self.ledger, self.run, "final_test")
        judge_again.assert_not_called()
        self.assertEqual(val_again["scope"], verify.TEMPLATE_DIRECT)
        self.assertEqual(ft_again["scope"], verify.TEMPLATE_DIRECT)

    def test_frozen_episodes_seed_and_fast_track_final_refuse_mixed_scope_until_opted_in(self):
        seed_h, _ = self._make_stored_harness("seed-frozen", "seed frozen")
        fast_h, fast_tpl_digest = self._make_stored_harness("final-fast-mixed", "fast mixed winner")

        self.append(
            "evolve_started",
            {"seed": {"digest": seed_h.digest}, "suite": {"digest": "suite-demo"}, "config": self.config.to_dict()},
        )
        self.append("round_started", {"generation": 0, "incumbent": seed_h.digest})
        ep0 = self._add_agent_episode("ep:fm0", seed_h.digest)
        ep1 = self._add_agent_episode("ep:fm1", seed_h.digest)
        self.append("episodes_finished", {"episodes": [ep0, ep1]})
        self.append("round_finished", {"generation": 0, "incumbent": seed_h.digest})
        self.append("round_started", {"generation": 1, "incumbent": seed_h.digest})
        self.append("candidate_proposed", {"generation": 1, "name": "a", "digest": fast_h.digest})
        self.append("round_planned", {"id": "plan-1", "fast_track": True})
        self.append(
            "episodes_finished",
            {
                "episodes": [
                    {"episode": "fast:g1-inc", "task": "train_a", "harness": seed_h.digest, "role": "incumbent",
                     "status": "finished", "score": 0.15, "fast_track": True},
                    {"episode": "fast:g1-a", "task": "train_a", "harness": fast_h.digest, "role": "candidate",
                     "candidate": "a", "status": "finished", "score": 0.25, "fast_track": True,
                     "program_digest": fast_tpl_digest},
                ]
            },
        )
        self.append("harness_adopted", {"generation": 1, "name": "a", "digest": fast_h.digest, "delta": 0.10})
        self.append("round_finished", {"generation": 1, "incumbent": fast_h.digest, "adopted": "a"})
        self.append("evolve_finished", {"final": fast_h.digest})

        bench = synthetic_bench()
        # Freeze an episode-backed validation look for seed so seed cannot pair as template_direct
        with (
            patch.object(verify, "_key_bench", return_value=bench),
            Ledger(self.ledger) as db,
        ):
            seed_looks, seed_missing = verify._looks(db, [("seed", seed_h.digest, "train_a", ("ep:fm0", "ep:fm1"))])
            self.assertEqual(seed_missing, [])
            seed_look = seed_looks[0]
            seed_key = verify.look_key(bench, seed_look, "validation")
            verify._record_look(db, self.run, "validation", seed_look, seed_key, {}, protocol=JUDGE_PROTOCOL)
            view = verify.fold(db.events(self.run))
            looks, missing = verify.sealed_plan(db, view, self.suite, "validation")

        self.assertEqual(missing, [])
        by_label = {look.label: look for look in looks}
        self.assertEqual(by_label["seed"].mode, "episodes")
        self.assertEqual(by_label["final"].mode, verify.TEMPLATE_DIRECT)

        def fake_judge(_bench, _program_dir, _stage, *_args, **_kwargs):
            return {"status": "ok", "score": 0.22, "interval": [0.1, 0.3], "coverage": 1.0,
                    "origins": 5, "cells": []}, object()

        def fake_extract(_ledger_path, look, scratch):
            if look.mode == verify.TEMPLATE_DIRECT:
                return verify._extract_template_direct(look, scratch)
            out = []
            for idx, ep in enumerate(look.episodes):
                d = scratch / f"ep-{idx}"
                d.mkdir(parents=True, exist_ok=True)
                out.append((ep, d))
            return out, []

        with (
            patch.object(verify, "_key_bench", return_value=bench),
            patch.object(verify, "_open", return_value=bench),
            patch.object(verify, "discover_runtime", return_value=object()),
            patch.object(verify, "_extract", side_effect=fake_extract),
            patch.object(verify, "judge_program", side_effect=fake_judge),
            patch.object(verify, "save_predictions", side_effect=lambda path, *_: path.write_text("pred")),
            patch.object(verify, "_evaluations", return_value=(object(),)),
            patch.object(verify, "_compare", return_value={"adopted": True, "delta": 0.08}),
        ):
            # Refuses mixed scope (episodes vs template_direct on same task) by default before burning exposures
            with self.assertRaises(ValueError):
                verify.verify_sealed(self.ledger, self.run, "validation")
            # Explicit opt-in with allow_mixed_scope=True verifies validation -> final_test cleanly
            val_body = verify.verify_sealed(self.ledger, self.run, "validation", allow_mixed_scope=True)
            ft_body = verify.verify_sealed(self.ledger, self.run, "final_test", allow_mixed_scope=True)

        self.assertTrue(val_body["complete"])
        self.assertEqual(val_body["status"], "verified")
        self.assertEqual(val_body["scope"], "mixed")
        self.assertEqual(val_body["mode"], "mixed")
        self.assertTrue(val_body["mixed_scope"])
        self.assertEqual(val_body["versions"]["seed"]["tasks"]["train_a"].get("mode", "episodes"), "episodes")
        self.assertEqual(val_body["versions"]["final"]["tasks"]["train_a"]["mode"], verify.TEMPLATE_DIRECT)

        self.assertTrue(ft_body["complete"])
        self.assertEqual(ft_body["status"], "verified")
        self.assertEqual(ft_body["scope"], "mixed")
        self.assertEqual(ft_body["mode"], "mixed")
        self.assertEqual(val_body["plan"], ft_body["plan"])
        # Re-running validation/final_test is idempotent and does not re-judge
        with (
            patch.object(verify, "_key_bench", return_value=bench),
            patch.object(verify, "_open", return_value=bench),
            patch.object(verify, "judge_program") as judge_again,
        ):
            val_again = verify.verify_sealed(self.ledger, self.run, "validation", allow_mixed_scope=True)
            ft_again = verify.verify_sealed(self.ledger, self.run, "final_test", allow_mixed_scope=True)
        judge_again.assert_not_called()
        self.assertEqual(val_again["scope"], "mixed")
        self.assertEqual(ft_again["scope"], "mixed")

    def test_empty_plan_reports_unverifiable_no_program_status(self):
        self.append(
            "evolve_started",
            {"seed": {"digest": "seed"}, "suite": {"digest": "suite-demo"}, "config": self.config.to_dict()},
        )
        self.append("evolve_finished", {"final": "new"})
        body = verify.verify_sealed(self.ledger, self.run, "validation")
        self.assertFalse(body["complete"])
        self.assertEqual(body["status"], "unverifiable_no_program")


class EqualHistoryExpertBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_domains()

    def test_equal_history_expert_benchmark_parallel_to_expert(self):
        suite = suite_spec("microcosm.community@1")
        orig_scores, eq_scores = [], []
        for task in suite.tasks("train"):
            bench = Bench.open(task)
            before = bench.fit_data_before("model_selection")
            stage_start = next(iter(bench.partitions.intervals["model_selection"].values()))[0]
            self.assertGreater(before.size, bench.fit_data.size)
            self.assertTrue(np.all(before.time < stage_start))

            refs = bench.reference_scores("model_selection")
            self.assertEqual(refs, harness_reference_scores(bench, "model_selection"))
            self.assertEqual(refs, classical.reference_scores(bench, "model_selection"))
            self.assertIn("expert", refs)
            self.assertIn("expert_equal_history", refs)
            self.assertEqual(refs["naive"], 0.0)
            self.assertAlmostEqual(refs["expert"], bench.evaluate(bench.preset("expert"), "model_selection").score())
            self.assertAlmostEqual(
                refs["expert_equal_history"],
                bench.evaluate(bench.preset("expert"), "model_selection", equal_history=True).score(),
            )
            orig_scores.append(refs["expert"])
            eq_scores.append(refs["expert_equal_history"])

        self.assertAlmostEqual(float(np.mean(orig_scores)), 0.3216, places=4)
        self.assertAlmostEqual(float(np.mean(eq_scores)), 0.4055, places=4)

        # Sealed stage guard must still hold for equal_history=True
        first_bench = Bench.open(suite.tasks("train")[0])
        with self.assertRaises(PermissionError):
            first_bench.evaluate(first_bench.preset("expert"), "validation", equal_history=True)

        # classical_reference_tool lists and runs preset:expert_equal_history alongside preset:expert
        tool = classical.classical_reference_tool((first_bench,), check_open=lambda: None)
        catalog = tool.handler()
        methods = catalog["methods"][first_bench.task.id]
        self.assertIn("preset:expert", methods)
        self.assertIn("preset:expert_equal_history", methods)
        res_orig = tool.handler(name="preset:expert")
        res_eq = tool.handler(name="preset:expert_equal_history")
        self.assertEqual(res_orig["fit_scope"], "calibration_fit")
        self.assertEqual(res_eq["fit_scope"], "before:calibration_uq")
        self.assertEqual(res_eq["tasks"][first_bench.task.id]["status"], "ok")

    @requires_agc
    def test_greenhouse_equal_history_expert_benchmark_matches_documented_reference(self):
        suite = suite_spec("greenhouse.wide.climate@2")
        orig_scores, eq_scores = [], []
        for task in suite.tasks("train"):
            bench = Bench.open(task)
            refs = bench.reference_scores("model_selection")
            orig_scores.append(refs["expert"])
            eq_scores.append(refs["expert_equal_history"])
        self.assertAlmostEqual(float(np.mean(orig_scores)), 0.1400, places=4)
        self.assertAlmostEqual(float(np.mean(eq_scores)), 0.1468, places=4)


class ServiceLockHygieneTests(unittest.TestCase):
    def test_start_evolution_releases_jobs_lock_during_probe_and_cleans_up_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            svc = Service(Path(tmp) / "ledger.sqlite3")
            probe_entered = threading.Event()
            release_probe = threading.Event()

            class _SlowStartEvo:
                def __init__(self, config, ledger_path):
                    self.config = config
                    self.ledger_path = ledger_path

                def start(self, *, label=""):
                    probe_entered.set()
                    release_probe.wait(timeout=5.0)
                    return "evo:probed123456"

            result_holder: dict[str, object] = {}

            def worker():
                with (
                    patch("ecogym.evolution.Evolution", _SlowStartEvo),
                    patch.object(svc, "_launch", lambda *_a, **_k: None),
                    patch("ecogym.task.suite.suite_spec", return_value=SimpleNamespace(repeats=2)),
                ):
                    result_holder["res"] = svc.start_evolution({"suite": "demo"})

            thread = threading.Thread(target=worker)
            thread.start()
            self.assertTrue(probe_entered.wait(timeout=5.0))
            # While evolution.start() is blocked in probe, another thread must acquire _jobs immediately!
            acquired = svc._jobs.acquire(blocking=False)
            try:
                self.assertTrue(acquired, "Service._jobs lock was held during blocking evolution.start() probe")
            finally:
                if acquired:
                    svc._jobs.release()
            release_probe.set()
            thread.join(timeout=5.0)
            self.assertEqual(result_holder["res"], {"run_id": "evo:probed123456"})
            self.assertEqual(svc._starting, set())

            # Error path rolls back _starting cleanly and returns HTTP 400 ApiError
            class _FailingEvo:
                def __init__(self, config, ledger_path):
                    pass

                def start(self, *, label=""):
                    raise ValueError("probe refused")

            with (
                patch("ecogym.evolution.Evolution", _FailingEvo),
                patch("ecogym.task.suite.suite_spec", return_value=SimpleNamespace(repeats=2)),
                self.assertRaises(ApiError) as caught,
            ):
                svc.start_evolution({"suite": "demo"})
            self.assertEqual(caught.exception.status, 400)
            self.assertEqual(svc._starting, set())

            # Shutdown race during probe: marks newly started run stopped and raises 503 without launching
            probe_entered2 = threading.Event()
            release_probe2 = threading.Event()
            launched: list[str] = []

            class _ShutdownRaceEvo:
                def __init__(self, config, ledger_path):
                    self.ledger_path = ledger_path

                def start(self, *, label=""):
                    with Ledger(self.ledger_path) as db:
                        db.append("evo:shutdownrace", "evolve_started", {"seed": {"digest": "s"}, "config": {}})
                    probe_entered2.set()
                    release_probe2.wait(timeout=5.0)
                    return "evo:shutdownrace"

            err_holder: list[BaseException] = []

            def worker2():
                try:
                    with (
                        patch("ecogym.evolution.Evolution", _ShutdownRaceEvo),
                        patch.object(svc, "_launch", lambda rid, _evo: launched.append(rid)),
                        patch("ecogym.task.suite.suite_spec", return_value=SimpleNamespace(repeats=2)),
                    ):
                        svc.start_evolution({"suite": "demo"})
                except BaseException as exc:
                    err_holder.append(exc)

            t2 = threading.Thread(target=worker2)
            t2.start()
            self.assertTrue(probe_entered2.wait(timeout=5.0))
            svc.close()
            release_probe2.set()
            t2.join(timeout=5.0)
            self.assertEqual(launched, [])
            self.assertEqual(len(err_holder), 1)
            self.assertIsInstance(err_holder[0], ApiError)
            self.assertEqual(err_holder[0].status, 503)
            with Ledger(svc.ledger_path) as db:
                kinds = [ev.kind for ev in db.events("evo:shutdownrace")]
            self.assertIn("evolve_failed", kinds)


class WorkspaceSpecAndDocsCalibrationTests(unittest.TestCase):
    def test_workspace_readme_clarifies_extra_spec_json_metadata_keys(self):
        bench = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            export_visible(bench, data_dir)
            spec = json.loads((data_dir / "spec.json").read_text(encoding="utf-8"))
            readme = (data_dir / "README.md").read_text(encoding="utf-8")

        extra = set(spec) - set(predictor_spec(bench))
        self.assertEqual(extra, {"local_fit_end", "history_scope", "target_weights"})
        for key in ("local_fit_end", "history_scope", "target_weights"):
            self.assertIn(key, readme)

    def test_client_js_and_docs_calibration(self):
        client_js = (REPO_ROOT / "src/ecogym/web/plugin/lib/client.js").read_text(encoding="utf-8")
        self.assertIn("65%", client_js)
        self.assertIn("0.25", client_js)
        self.assertIn("+0.001", client_js)
        self.assertIn("连续 3 代未采纳", client_js)

        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("零先验自主发现", readme)
        self.assertIn("Block 2 为 4 种活跃微藻", readme)
        self.assertIn("microcosm.control.world_model@2", readme)
        self.assertIn("results_v2_control_disjoint/BENCHMARK_SUMMARY.md", readme)
        self.assertIn("docs/technical-appendix.md", readme)

        appendix = (REPO_ROOT / "docs/technical-appendix.md").read_text(encoding="utf-8")
        self.assertIn("0.4033", appendix)
        self.assertIn("-0.00080", appendix)
        self.assertIn("0.4055", appendix)
        self.assertIn("0.1464", appendix)
        self.assertIn("8 训练（4 温室 + 4 微宇宙）/ 6 留出", appendix)
        self.assertIn("Colab V3", appendix)
        self.assertIn("G4a", appendix)
        self.assertIn("G2a", appendix)

        changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertIn("正式采纳峰值 G6d **`0.2023`**", changelog)
        self.assertIn("未采纳候选峰值 G9c `0.2037`", changelog)
        self.assertIn("正式采纳峰值 G7a **`0.4923`**", changelog)
        self.assertIn("未采纳候选峰值 G8a `0.4947`", changelog)


if __name__ == "__main__":
    unittest.main()
