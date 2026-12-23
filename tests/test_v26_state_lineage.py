"""V26 WS-0 unit, regression, concurrency, and V25 replay tests for ledger, fold, and ancestry contracts."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from ecogym.evolution.ancestry import (
    ancestry,
    provenance_runs,
    resolve_candidate_origin,
)
from ecogym.evolution.fold import (
    EVAL_SCALE_EPISODE,
    EVAL_SCALE_TEMPLATE,
    all_round_episodes,
    finished_rounds,
    fold,
    round_eval_scale,
    summary,
)
from ecogym.kernel.ledger import (
    SCHEMA_VERSION,
    Ledger,
    LedgerConflict,
    LedgerError,
    RunWriterLease,
    writer_lease,
)

V25_SNAPSHOT_ENV = "ECOGYM_V25_SNAPSHOT_DIR"


def _v25_runs_root() -> Path | None:
    raw = os.environ.get(V25_SNAPSHOT_ENV, "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    return path if path.is_dir() else None


def _start_body(
    seed_digest: str = "seed0",
    *,
    from_run: str = "",
    train: list[str] | None = None,
    generations: int = 5,
) -> dict[str, object]:
    seed: dict[str, object] = {"digest": seed_digest, "name": "seed"}
    if from_run:
        seed["from_run"] = from_run
    return {
        "seed": seed,
        "suite": {"id": "suite:test", "train": list(train or ["t0", "t1"])},
        "config": {"generations": generations},
    }


class LedgerConcurrencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "ledger.sqlite3"

    def test_append_checked_enforces_seq_and_hash_without_sequence_gaps(self) -> None:
        with Ledger(self.path) as ledger:
            self.assertEqual(ledger.run_last_seq("evo:a"), 0)
            self.assertEqual(ledger.run_tip("evo:a"), (0, ""))

            with self.assertRaises(ValueError):
                ledger.append_checked("evo:a", "evolve_started", _start_body(), after=-1)
            with self.assertRaises(ValueError):
                ledger.append_checked("evo:a", "evolve_started", _start_body(), after=True)  # type: ignore[arg-type]
            with self.assertRaises(LedgerConflict):
                ledger.append_checked("evo:a", "evolve_started", _start_body(), after=0, expected_hash="bad")

            ev1 = ledger.append_checked("evo:a", "evolve_started", _start_body(), after=0, expected_hash="")
            self.assertEqual(ledger.run_last_seq("evo:a"), ev1.seq)
            self.assertEqual(ledger.run_tip("evo:a"), (ev1.seq, ev1.hash))

            # Stale sequence fails atomically without leaving a gap
            with self.assertRaises(LedgerConflict):
                ledger.append_checked("evo:a", "round_started", {"generation": 0, "incumbent": "seed0"}, after=0)
            # Wrong hash at matching sequence also fails cleanly
            with self.assertRaises(LedgerConflict):
                ledger.append_checked(
                    "evo:a",
                    "round_started",
                    {"generation": 0, "incumbent": "seed0"},
                    after=ev1.seq,
                    expected_hash="0" * 64,
                )

            ev2 = ledger.append_checked(
                "evo:a",
                "round_started",
                {"generation": 0, "incumbent": "seed0"},
                after=ev1.seq,
                expected_hash=ev1.hash,
            )
            self.assertEqual(ev2.seq, ev1.seq + 1)
            self.assertEqual(ledger.verify(), 2)
            self.assertEqual(SCHEMA_VERSION, "ecogym.ledger/1")

    def test_writer_lease_single_writer_and_out_of_band_conflict(self) -> None:
        with Ledger(self.path) as ledger:
            e0 = ledger.append("evo:a", "evolve_started", _start_body())
            with ledger.writer_lease("evo:a", after=e0.seq) as lease:
                self.assertTrue(lease.active)
                self.assertEqual(lease.last_seq, e0.seq)
                self.assertEqual(lease.last_hash, e0.hash)

                # Same run cannot be leased twice concurrently in the same process
                with self.assertRaises(LedgerConflict):
                    RunWriterLease.acquire(ledger, "evo:a")

                # A different run on the same SQLite ledger CAN be leased concurrently
                with ledger.writer_lease("evo:b") as lease_b:
                    ev_b = lease_b.append("evolve_started", _start_body("seed_b"))
                    self.assertEqual(lease_b.last_seq, ev_b.seq)

                e1 = lease.append("round_started", {"generation": 0, "incumbent": "seed0"})
                self.assertEqual(lease.last_seq, e1.seq)
                self.assertEqual(lease.verify_tip(), (e1.seq, e1.hash))

                # Simulate an uncoordinated external writer appending directly to the same run
                with Ledger(self.path) as rogue:
                    rogue.append("evo:a", "evolver_note", {"text": "rogue"})

                with self.assertRaises(LedgerConflict):
                    lease.verify_tip()
                with self.assertRaises(LedgerConflict):
                    lease.append("round_finished", {"generation": 0, "incumbent": "seed0"})

                # Explicit sync_tip allows deliberate resynchronization
                synced_seq, synced_hash = lease.sync_tip()
                self.assertGreater(synced_seq, e1.seq)
                self.assertEqual(lease.last_hash, synced_hash)
                lease.append("round_finished", {"generation": 0, "incumbent": "seed0"})

            self.assertFalse(lease.active)
            with self.assertRaises(LedgerError):
                lease.append("evolver_note", {"text": "after_close"})

            # Stale `after` on acquire fails cleanly without leaking the lock
            with self.assertRaises(LedgerConflict):
                RunWriterLease.acquire(ledger, "evo:a", after=0)
            with ledger.writer_lease("evo:a") as reacquired:
                reacquired.append("evolver_note", {"text": "clean_reacquire"})

            self.assertGreater(ledger.verify(), 0)

    def test_writer_lease_multithreaded_and_cross_process_exclusion(self) -> None:
        with Ledger(self.path) as ledger:
            ledger.append("evo:mt", "evolve_started", _start_body())

        errors: list[BaseException] = []
        seqs: list[int] = []

        def _worker(lease: RunWriterLease, idx: int) -> None:
            try:
                ev = lease.append("evolver_note", {"worker": idx})
                seqs.append(ev.seq)
            except BaseException as exc:  # pragma: no cover - asserted empty below
                errors.append(exc)

        with writer_lease(self.path, "evo:mt") as lease:
            threads = [threading.Thread(target=_worker, args=(lease, i)) for i in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            self.assertEqual(len(seqs), 6)
            self.assertEqual(len(set(seqs)), 6)

            # Cross-process writer_lease attempt MUST fail immediately with LedgerConflict
            repo_src = str(Path(__file__).resolve().parents[1] / "src")
            probe = (
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "from ecogym.kernel.ledger import LedgerConflict, writer_lease\n"
                "try:\n"
                "    with writer_lease(sys.argv[2], 'evo:mt'):\n"
                "        sys.exit(0)\n"
                "except LedgerConflict:\n"
                "    sys.exit(42)\n"
            )
            proc = subprocess.run(
                [sys.executable, "-c", probe, repo_src, str(self.path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 42, f"stdout={proc.stdout!r} stderr={proc.stderr!r}")

        # After parent releases lease, subprocess can acquire and append cleanly
        repo_src = str(Path(__file__).resolve().parents[1] / "src")
        resume_script = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from ecogym.kernel.ledger import writer_lease\n"
            "with writer_lease(sys.argv[2], 'evo:mt') as l:\n"
            "    l.append('evolver_note', {'worker': 'child'})\n"
        )
        proc2 = subprocess.run(
            [sys.executable, "-c", resume_script, repo_src, str(self.path)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc2.returncode, 0, f"stdout={proc2.stdout!r} stderr={proc2.stderr!r}")

        with Ledger(self.path) as ledger:
            self.assertEqual(ledger.verify(), 8)  # 1 start + 6 threads + 1 child

    def test_in_memory_writer_lease(self) -> None:
        with Ledger(":memory:") as ledger, ledger.writer_lease("evo:mem") as lease:
            e1 = lease.append("evolve_started", _start_body())
            e2 = lease.append("round_started", {"generation": 0, "incumbent": "seed0"})
            self.assertEqual((e1.seq, e2.seq), (1, 2))
            self.assertEqual(ledger.verify(), 2)


class FoldContractAndBugfixTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "ledger.sqlite3"

    def test_round_eval_scale_and_folded_eval_scale_field(self) -> None:
        self.assertEqual(round_eval_scale({"plan": {"fast_track": True}, "episodes": []}), EVAL_SCALE_TEMPLATE)
        self.assertEqual(round_eval_scale({"fast_track": True, "episodes": []}), EVAL_SCALE_TEMPLATE)
        self.assertEqual(round_eval_scale({"plan": {"fast_track": False}, "episodes": []}), EVAL_SCALE_EPISODE)
        self.assertEqual(
            round_eval_scale({
                "episodes": [
                    {"role": "incumbent", "status": "finished", "fast_track": True},
                    {"role": "candidate", "status": "finished", "fast_track": True},
                    # Errored/pruned/unconfirmed entries without fast_track must not flip scale
                    {"role": "candidate", "status": "error", "fast_track": False},
                    {"role": "candidate", "status": "finished", "score_status": "timeout", "fast_track": False},
                ],
            }),
            EVAL_SCALE_TEMPLATE,
        )
        self.assertEqual(
            round_eval_scale({
                "episodes": [
                    {"role": "incumbent", "status": "finished", "fast_track": True},
                    {"role": "candidate", "status": "finished", "fast_track": False},
                ],
            }),
            EVAL_SCALE_EPISODE,
        )

        with Ledger(self.path) as ledger:
            rid = "evo:scales"
            ledger.append(rid, "evolve_started", _start_body())
            # Gen 0: agent_episode
            ledger.append(rid, "round_started", {"generation": 0, "incumbent": "seed0"})
            ledger.append(rid, "round_planned", {"id": "p0", "generation": 0, "fast_track": False})
            ledger.append(rid, "episodes_finished", {
                "generation": 0,
                "episodes": [{"episode": "ep:0", "role": "incumbent", "status": "finished", "tokens": 100}],
            })
            ledger.append(rid, "round_finished", {"generation": 0, "incumbent": "seed0", "outcome": "baseline"})
            # Gen 1: template_direct via plan fast_track=True
            ledger.append(rid, "round_started", {"generation": 1, "incumbent": "seed0"})
            ledger.append(rid, "round_planned", {"id": "p1", "generation": 1, "fast_track": True})
            ledger.append(rid, "episodes_finished", {
                "generation": 1,
                "fast_track": True,
                "episodes": [
                    {"episode": "fast:1i", "role": "incumbent", "status": "finished", "fast_track": True, "tokens": 0},
                    {"episode": "fast:1a", "role": "candidate", "status": "finished", "fast_track": True, "tokens": 0},
                ],
            })
            ledger.append(rid, "round_finished", {"generation": 1, "incumbent": "d1", "outcome": "adopted"})
            view = fold(ledger.events(rid))

        self.assertEqual(view["rounds"][0]["eval_scale"], EVAL_SCALE_EPISODE)
        self.assertEqual(view["rounds"][1]["eval_scale"], EVAL_SCALE_TEMPLATE)

    def test_finished_rounds_dedup_ordering_and_summary_excludes_unfinished(self) -> None:
        with Ledger(self.path) as ledger:
            rid = "evo:fin"
            ledger.append(rid, "evolve_started", _start_body())
            # Gen 0 finished
            ledger.append(rid, "round_started", {"generation": 0, "incumbent": "seed0"})
            ledger.append(rid, "episodes_finished", {
                "generation": 0,
                "episodes": [{"episode": "ep:g0", "role": "incumbent", "status": "finished", "tokens": 100}],
            })
            ledger.append(rid, "round_finished", {"generation": 0, "incumbent": "seed0", "outcome": "baseline"})
            # Gen 1 attempt 1: interrupted (unfinished) with partial episodes and candidate
            ledger.append(rid, "round_started", {"generation": 1, "incumbent": "seed0"})
            ledger.append(rid, "candidate_proposed", {"generation": 1, "name": "stale", "digest": "d_stale"})
            ledger.append(rid, "episodes_finished", {
                "generation": 1,
                "episodes": [{"episode": "ep:g1-stale", "role": "candidate", "status": "finished", "tokens": 999}],
            })
            # Gen 1 attempt 2: finished
            ledger.append(rid, "round_started", {"generation": 1, "incumbent": "seed0"})
            ledger.append(rid, "candidate_proposed", {"generation": 1, "name": "a", "digest": "d1"})
            ledger.append(rid, "episodes_finished", {
                "generation": 1,
                "episodes": [{"episode": "ep:g1-ok", "role": "candidate", "status": "finished", "tokens": 200}],
            })
            ledger.append(rid, "round_finished", {"generation": 1, "incumbent": "d1", "outcome": "adopted"})
            # Gen 2: still in progress (unfinished) with relay episodes & candidate
            ledger.append(rid, "round_started", {"generation": 2, "incumbent": "d1"})
            ledger.append(rid, "candidate_proposed", {"generation": 2, "name": "wip", "digest": "d_wip"})
            ledger.append(rid, "relay_stage_planned", {"stage": 1, "candidates": [{"name": "wip", "digest": "d_wip"}]})
            ledger.append(rid, "relay_stage_finished", {
                "stage": 1,
                "episodes": [{"episode": "ep:g2-relay", "role": "candidate", "status": "finished", "tokens": 777}],
            })
            view = fold(ledger.events(rid))

        fin_all = finished_rounds(view)
        self.assertEqual([r["generation"] for r in fin_all], [0, 1])
        self.assertEqual(fin_all[1]["outcome"], "adopted")
        self.assertEqual([r["generation"] for r in finished_rounds(view, include_gen0=False)], [1])

        # Duplicate finished records for the same generation keep the latest one, sorted by generation
        synthetic = {
            "rounds": [
                {"generation": 2, "finished": True, "tag": "g2_v1"},
                {"generation": 0, "finished": True, "tag": "g0"},
                {"generation": 2, "finished": True, "tag": "g2_v2"},
                {"generation": 1, "finished": False, "tag": "g1_wip"},
                {"generation": 1, "finished": True, "tag": "g1_ok"},
            ]
        }
        deduped = finished_rounds(synthetic)
        self.assertEqual([(r["generation"], r["tag"]) for r in deduped], [(0, "g0"), (1, "g1_ok"), (2, "g2_v2")])

        # all_round_episodes & summary default to finished_rounds; opt-in include_unfinished=True exposes in-progress
        ep_ids_fin = [e["episode"] for e in all_round_episodes(view)]
        self.assertEqual(ep_ids_fin, ["ep:g0", "ep:g1-ok"])
        ep_ids_all = [e["episode"] for e in all_round_episodes(view, include_unfinished=True)]
        self.assertEqual(ep_ids_all, ["ep:g0", "ep:g1-stale", "ep:g1-ok", "ep:g2-relay"])

        summ_fin = summary(view)
        self.assertEqual(summ_fin["rounds_finished"], 1)
        self.assertEqual(summ_fin["episodes"], 2)
        self.assertEqual(summ_fin["candidates"], 1)
        self.assertEqual(summ_fin["tokens"], 300)

        summ_all = summary(view, include_unfinished=True)
        self.assertEqual(summ_all["episodes"], 4)
        self.assertEqual(summ_all["candidates"], 3)
        self.assertEqual(summ_all["tokens"], 300 + 999 + 777)

    def test_sealed_task_preserved_both_before_and_after_finish_and_without_rounds(self) -> None:
        with Ledger(self.path) as ledger:
            # Case A: Run with zero rounds (current is None) + evolve_finished + sealed_task
            r_empty = "evo:sealed-empty"
            ledger.append(r_empty, "evolve_started", _start_body())
            ledger.append(r_empty, "evolve_finished", {"seed": "seed0", "final": "seed0"})
            ledger.append(r_empty, "sealed_task", {
                "stage": "validation", "version": "seed", "harness": "seed0", "task": "t0",
                "exposure_key": "k0", "status": "ok", "score": 0.12, "complete": True,
            })
            v_empty = fold(ledger.events(r_empty))

            # Case B: Normal run with finished rounds + evolve_finished + multiple sealed_task events
            r_norm = "evo:sealed-norm"
            ledger.append(r_norm, "evolve_started", _start_body())
            ledger.append(r_norm, "round_started", {"generation": 0, "incumbent": "seed0"})
            ledger.append(r_norm, "round_finished", {"generation": 0, "incumbent": "seed0", "outcome": "baseline"})
            ledger.append(r_norm, "evolve_finished", {"seed": "seed0", "final": "seed0"})
            ledger.append(r_norm, "sealed_task", {
                "stage": "validation", "version": "seed", "harness": "seed0", "task": "t0",
                "exposure_key": "k1", "status": "pending", "complete": False,
            })
            ledger.append(r_norm, "sealed_task", {
                "stage": "validation", "version": "seed", "harness": "seed0", "task": "t0",
                "exposure_key": "k1", "status": "ok", "score": 0.25, "complete": True,
            })
            v_norm = fold(ledger.events(r_norm))

        self.assertEqual(len(v_empty["verification"]["sealed_tasks"]), 1)
        self.assertEqual(v_empty["verification"]["sealed_tasks"][0]["exposure_key"], "k0")
        self.assertEqual(len(v_norm["verification"]["sealed_tasks"]), 2)
        self.assertEqual([t["status"] for t in v_norm["verification"]["sealed_tasks"]], ["pending", "ok"])
        self.assertAlmostEqual(v_norm["verification"]["sealed_tasks"][1]["score"], 0.25)

    def test_template_attribution_checked_retry_recovery_and_error_protection(self) -> None:
        with Ledger(self.path) as ledger:
            rid = "evo:tattr"
            ledger.append(rid, "evolve_started", _start_body())
            ledger.append(rid, "round_started", {"generation": 1, "incumbent": "seed0"})
            ledger.append(rid, "round_planned", {"id": "plan-1", "generation": 1, "fast_track": False})
            ledger.append(rid, "round_finished", {"generation": 1, "incumbent": "seed0", "outcome": "kept"})
            # First attempt errors out
            ledger.append(rid, "template_attribution_checked", {
                "generation": 1, "round_plan": "plan-1", "status": "error", "error": "transient OOM",
            })
            v_err = fold(ledger.events(rid))
            self.assertEqual(v_err["rounds"][0]["template_attribution"]["status"], "error")

            # Unrelated round_plan must not overwrite
            ledger.append(rid, "template_attribution_checked", {
                "generation": 1, "round_plan": "wrong-plan", "status": "complete", "arms": {},
            })
            self.assertEqual(fold(ledger.events(rid))["rounds"][0]["template_attribution"]["status"], "error")

            # Retry succeeds -> overwrites error record!
            ledger.append(rid, "template_attribution_checked", {
                "generation": 1, "round_plan": "plan-1", "status": "complete",
                "arms": {"incumbent": {"harness": "seed0", "tasks": {}}},
            })
            v_ok = fold(ledger.events(rid))
            self.assertEqual(v_ok["rounds"][0]["template_attribution"]["status"], "complete")

            # Later error record MUST NOT clobber the valid attribution record!
            ledger.append(rid, "template_attribution_checked", {
                "generation": 1, "round_plan": "plan-1", "status": "error", "error": "late failure",
            })
            v_final = fold(ledger.events(rid))
            self.assertEqual(v_final["rounds"][0]["template_attribution"]["status"], "complete")

    def test_current_bootstrap_cleared_on_finish_and_boot_side_entries_idempotent(self) -> None:
        with Ledger(self.path) as ledger:
            rid = "evo:boot-clean"
            ledger.append(rid, "evolve_started", _start_body())
            ledger.append(rid, "round_started", {"generation": 0, "incumbent": "seed0"})
            ledger.append(rid, "round_finished", {"generation": 0, "incumbent": "seed0", "outcome": "baseline"})
            # Step 1 starts, logs note + screen, crashes, resumes step 1, logs another note, finishes
            ledger.append(rid, "bootstrap_step_started", {"step": 1, "max_steps": 2, "incumbent": "seed0"})
            note1 = {"generation": 1, "kind": "finding", "text": "boot-note-1"}
            screen1 = {"generation": 1, "label": "b1a", "score": 0.25}
            ledger.append(rid, "evolver_note", note1)
            ledger.append(rid, "evolver_screen", screen1)
            ledger.append(rid, "bootstrap_step_finished", {"step": 1, "graduated": True, "completed": True})

            # Stray side event AFTER bootstrap_step_finished (while current is Gen 0 finished!)
            # MUST NOT leak into bootstrap_steps[0] or graduation round's boot_side_entries!
            ledger.append(rid, "evolver_note", {"generation": 99, "kind": "stray", "text": "post-boot-stray"})

            # Gen 1 graduation round (also receives the exact same note entry on replay/resume)
            ledger.append(rid, "round_started", {
                "generation": 1, "incumbent": "seed0", "bootstrap_graduation": True,
            })
            ledger.append(rid, "round_planned", {
                "id": "p-grad", "generation": 1, "bootstrap_graduation": True, "fast_track": False,
            })
            ledger.append(rid, "evolver_note", {"generation": 1, "kind": "finding", "text": "gen1-own-note"})
            ledger.append(rid, "round_finished", {"generation": 1, "incumbent": "d_grad", "outcome": "adopted"})
            events = ledger.events(rid)
            view = fold(events)

        boot_notes = [n["text"] for n in view["bootstrap_steps"][0]["notes"]]
        self.assertEqual(boot_notes, ["boot-note-1"])
        self.assertNotIn("post-boot-stray", boot_notes)

        g1 = next(r for r in view["rounds"] if r["generation"] == 1)
        self.assertEqual([n["text"] for n in g1["notes"]], ["boot-note-1", "gen1-own-note"])
        self.assertEqual([s["label"] for s in g1["screens"]], ["b1a"])

        # Replaying duplicate bootstrap_step_started + identical event timestamped note stays idempotent
        dup_event = next(e for e in events if e.kind == "evolver_note" and e.body.get("text") == "boot-note-1")
        replayed = fold([*events[:6], dup_event, *events[6:]])
        g1_replayed = next(r for r in replayed["rounds"] if r["generation"] == 1)
        self.assertEqual([n["text"] for n in g1_replayed["notes"]], ["boot-note-1", "gen1-own-note"])


class LineageAndProvenanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "ledger.sqlite3"

    def test_resolve_candidate_origin_priority_and_valid_digests(self) -> None:
        # 1. base > beam_parent > parent > incumbent
        cand_all = {
            "base": {"digest": "d_base", "label": "g1a"},
            "beam_parent": "d_beam",
            "parent": "d_parent",
        }
        self.assertEqual(resolve_candidate_origin(cand_all, round_incumbent="d_inc"), ("d_base", "base"))

        # Flat base_digest supported (e.g. attribution records)
        self.assertEqual(
            resolve_candidate_origin({"base_digest": "d_flat", "parent": "d_p"}, round_incumbent="d_inc"),
            ("d_flat", "base"),
        )

        # 2. beam_parent when distinct from round_incumbent
        self.assertEqual(
            resolve_candidate_origin({"beam_parent": "d_beam", "parent": "d_inc"}, round_incumbent="d_inc"),
            ("d_beam", "beam_parent"),
        )

        # beam_parent == round_incumbent falls through to parent (or incumbent if parent absent)
        self.assertEqual(
            resolve_candidate_origin({"beam_parent": "d_inc", "parent": "d_stage1"}, round_incumbent="d_inc"),
            ("d_stage1", "parent"),
        )
        self.assertEqual(
            resolve_candidate_origin({"beam_parent": "d_inc"}, round_incumbent="d_inc"),
            ("d_inc", "incumbent"),
        )

        # 3. parent > incumbent
        self.assertEqual(
            resolve_candidate_origin({"parent": "d_parent"}, round_incumbent="d_inc"),
            ("d_parent", "parent"),
        )

        # 4. incumbent fallback
        self.assertEqual(resolve_candidate_origin({}, round_incumbent="d_inc"), ("d_inc", "incumbent"))
        self.assertEqual(resolve_candidate_origin({}), ("", ""))

        # 5. valid_digests filtering cascades down cleanly
        self.assertEqual(
            resolve_candidate_origin(cand_all, round_incumbent="d_inc", valid_digests={"d_beam", "d_inc"}),
            ("d_beam", "beam_parent"),
        )
        self.assertEqual(
            resolve_candidate_origin(cand_all, round_incumbent="d_inc", valid_digests={"d_parent", "d_inc"}),
            ("d_parent", "parent"),
        )
        self.assertEqual(
            resolve_candidate_origin(cand_all, round_incumbent="d_inc", valid_digests={"d_inc"}),
            ("d_inc", "incumbent"),
        )
        self.assertEqual(
            resolve_candidate_origin(cand_all, round_incumbent="d_inc", valid_digests={"unrelated"}),
            ("", ""),
        )

    def test_provenance_runs_blocks_multihop_multi_adopter_base_beam_parent_leakage(self) -> None:
        with Ledger(self.path) as ledger:
            # 1) Leaky Mode-B / holdout run produces d_leak (not even adopted!) and d_shared
            ledger.append("evo:leaky", "evolve_started", _start_body("S0", train=["t0", "t_holdout"]))
            ledger.append("evo:leaky", "round_started", {"generation": 1, "incumbent": "S0"})
            ledger.append("evo:leaky", "candidate_proposed", {
                "generation": 1, "name": "a", "digest": "d_leak", "parent": "S0",
            })
            ledger.append("evo:leaky", "candidate_proposed", {
                "generation": 1, "name": "b", "digest": "d_shared", "parent": "S0",
            })
            ledger.append("evo:leaky", "harness_adopted", {"generation": 1, "name": "b", "digest": "d_shared"})
            ledger.append("evo:leaky", "round_finished", {"generation": 1, "incumbent": "d_shared", "adopted": "b"})

            # 2) Clean run ALSO adopts d_shared first in ledger? Make another clean run adopting d_shared
            ledger.append("evo:clean_dup", "evolve_started", _start_body("S0", train=["t0"]))
            ledger.append("evo:clean_dup", "round_started", {"generation": 1, "incumbent": "S0"})
            ledger.append("evo:clean_dup", "candidate_proposed", {
                "generation": 1, "name": "a", "digest": "d_shared", "parent": "S0",
            })
            ledger.append("evo:clean_dup", "harness_adopted", {"generation": 1, "name": "a", "digest": "d_shared"})
            ledger.append("evo:clean_dup", "round_finished", {"generation": 1, "incumbent": "d_shared", "adopted": "a"})

            # 3) Middle run starts from clean S0, builds d_m1 via base=d_leak (not adopted),
            #    then d_m2 via beam_parent=d_m1, then adopts d_m3 via parent=d_m2
            ledger.append("evo:mid", "evolve_started", _start_body("S0", train=["t0"]))
            ledger.append("evo:mid", "round_started", {"generation": 1, "incumbent": "S0"})
            ledger.append("evo:mid", "candidate_proposed", {
                "generation": 1, "name": "a", "digest": "d_m1", "base": {"digest": "d_leak", "label": "leak"},
            })
            ledger.append("evo:mid", "round_finished", {"generation": 1, "incumbent": "S0", "outcome": "kept"})
            ledger.append("evo:mid", "round_started", {"generation": 2, "incumbent": "S0"})
            ledger.append("evo:mid", "relay_stage_planned", {
                "stage": 1, "starting": "S0",
                "candidates": [{"name": "a", "digest": "d_m2", "beam_parent": "d_m1", "parent": "S0"}],
            })
            ledger.append("evo:mid", "candidate_proposed", {
                "generation": 2, "name": "b", "digest": "d_m3", "parent": "d_m2",
            })
            ledger.append("evo:mid", "harness_adopted", {"generation": 2, "name": "b", "digest": "d_m3"})
            ledger.append("evo:mid", "round_finished", {"generation": 2, "incumbent": "d_m3", "adopted": "b"})

            # 4) Downstream run starts from d_m3 with explicit seed.from_run="evo:mid"
            ledger.append("evo:child", "evolve_started", _start_body("d_m3", from_run="evo:mid", train=["t0"]))
            ledger.append("evo:child", "round_started", {"generation": 1, "incumbent": "d_m3"})
            ledger.append("evo:child", "candidate_proposed", {
                "generation": 1, "name": "a", "digest": "d_final", "parent": "d_m3",
            })
            ledger.append("evo:child", "harness_adopted", {"generation": 1, "name": "a", "digest": "d_final"})
            ledger.append("evo:child", "round_finished", {"generation": 1, "incumbent": "d_final", "adopted": "a"})

            # 5) Unrelated clean run ALSO starting from universal seed S0 (even reverting back to S0 once!)
            ledger.append("evo:unrelated", "evolve_started", _start_body("S0", train=["t0"]))
            ledger.append("evo:unrelated", "round_started", {"generation": 1, "incumbent": "S0"})
            ledger.append("evo:unrelated", "candidate_proposed", {
                "generation": 1, "name": "a", "digest": "d_clean", "parent": "S0",
            })
            ledger.append("evo:unrelated", "harness_adopted", {"generation": 1, "name": "a", "digest": "d_clean"})
            ledger.append("evo:unrelated", "round_finished", {"generation": 1, "incumbent": "d_clean", "adopted": "a"})
            ledger.append("evo:unrelated", "round_started", {"generation": 2, "incumbent": "d_clean"})
            ledger.append("evo:unrelated", "candidate_proposed", {
                "generation": 2, "name": "noop", "digest": "S0", "parent": "d_clean",
            })
            ledger.append(
                "evo:unrelated", "round_finished", {"generation": 2, "incumbent": "d_clean", "outcome": "kept"}
            )

            # 6) Bootstrap-only producer run
            ledger.append("evo:boot_src", "evolve_started", _start_body("S0", train=["t_holdout"]))
            ledger.append("evo:boot_src", "bootstrap_step_finished", {
                "step": 1,
                "candidates": [{"name": "a", "digest": "d_boot"}],
                "graduated_candidate": {"name": "a", "digest": "d_boot"},
            })

            # Multi-adopter check: provenance_runs finds BOTH adopters, while legacy ancestry() stays intact
            self.assertEqual(provenance_runs(ledger, "d_shared"), {"evo:leaky", "evo:clean_dup"})
            self.assertEqual(len(ancestry(ledger, "d_shared")), 1)

            # Multi-hop DAG: d_final -> evo:child -> d_m3 -> evo:mid -> d_m2 -> d_m1 -> d_leak -> evo:leaky
            self.assertEqual(
                provenance_runs(ledger, "d_final", exclude="evo:target"),
                {"evo:child", "evo:mid", "evo:leaky"},
            )
            # Excluding evo:child still traverses through evo:child's edges to find upstream runs
            self.assertEqual(
                provenance_runs(ledger, "d_final", exclude="evo:child"),
                {"evo:mid", "evo:leaky"},
            )
            # Legacy ancestry() cannot see base/beam_parent non-adopted edges, proving why provenance_runs is needed
            self.assertEqual([step["run_id"] for step in ancestry(ledger, "d_final")], ["evo:child", "evo:mid"])

            # Universal seed isolation: evo:unrelated never contaminates or gets contaminated via shared S0
            self.assertEqual(provenance_runs(ledger, "d_clean"), {"evo:unrelated"})
            self.assertEqual(provenance_runs(ledger, "S0"), set())

            # Bootstrap producer discovered
            self.assertEqual(provenance_runs(ledger, "d_boot"), {"evo:boot_src"})

            # Limit respected deterministically
            self.assertEqual(len(provenance_runs(ledger, "d_final", limit=2)), 2)
            self.assertEqual(provenance_runs(ledger, "d_final", limit=0), set())

    def test_provenance_runs_handles_cycles_safely(self) -> None:
        with Ledger(self.path) as ledger:
            ledger.append("evo:c1", "evolve_started", _start_body("d2", from_run="evo:c2"))
            ledger.append(
                "evo:c1", "candidate_proposed", {"generation": 1, "name": "a", "digest": "d1", "parent": "d2"}
            )
            ledger.append("evo:c2", "evolve_started", _start_body("d1", from_run="evo:c1"))
            ledger.append(
                "evo:c2", "candidate_proposed", {"generation": 1, "name": "a", "digest": "d2", "parent": "d1"}
            )
            self.assertEqual(provenance_runs(ledger, "d1"), {"evo:c1", "evo:c2"})
            self.assertEqual(provenance_runs(ledger, "d1", exclude="evo:c1"), {"evo:c2"})


class V25SnapshotReplayTests(unittest.TestCase):
    """Read-only replay verification against V25 Run 1-4 SQLite snapshots (skips cleanly when absent on CI)."""

    def test_v25_runs_verify_fold_eval_scale_and_provenance_read_only(self) -> None:
        runs_root = _v25_runs_root()
        if runs_root is None:
            self.skipTest(f"{V25_SNAPSHOT_ENV} not set or not a directory")

        expected = {
            "run1": {
                "run_id": "evo:397683837e37",
                "finished_gens": [0, 1, 2, 3],
                "template_gens": [],
                "has_unfinished": True,
                "adopted": False,
            },
            "run2": {
                "run_id": "evo:f36f6db6f74b",
                "finished_gens": [0, 1, 2, 3, 4, 5],
                "template_gens": [],
                "has_unfinished": True,
                "adopted": False,
            },
            "run3": {
                "run_id": "evo:fb50a05feffa",
                "finished_gens": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                "template_gens": [7, 8, 9],
                "has_unfinished": True,
                "adopted": True,
            },
            "run4": {
                "run_id": "evo:b62a7e657b18",
                "finished_gens": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                "template_gens": [6, 7, 8, 9],
                "has_unfinished": True,
                "adopted": True,
            },
        }

        with tempfile.TemporaryDirectory() as td:
            for name, spec in expected.items():
                src_db = runs_root / name / "ledger.sqlite3"
                if not src_db.is_file():
                    self.skipTest(f"Missing snapshot ledger: {src_db}")
                # Copy to temp dir so original V25 snapshots are never touched
                dst_db = Path(td) / f"{name}_ledger.sqlite3"
                shutil.copy2(src_db, dst_db)

                with Ledger(dst_db) as ledger:
                    verified_count = ledger.verify()
                    self.assertGreater(verified_count, 100, name)
                    run_id = str(spec["run_id"])
                    view = fold(ledger.events(run_id))

                    # Every round carries additive eval_scale
                    for rd in view["rounds"]:
                        self.assertIn(rd["eval_scale"], (EVAL_SCALE_EPISODE, EVAL_SCALE_TEMPLATE), name)

                    fin = finished_rounds(view)
                    self.assertEqual([r["generation"] for r in fin], spec["finished_gens"], name)
                    if spec["has_unfinished"]:
                        self.assertGreater(len(view["rounds"]), len(fin), name)

                    for rd in fin:
                        want_scale = (
                            EVAL_SCALE_TEMPLATE if rd["generation"] in spec["template_gens"] else EVAL_SCALE_EPISODE
                        )
                        self.assertEqual(rd["eval_scale"], want_scale, f"{name} gen {rd['generation']}")

                    # Verification structure preserves sealed_tasks key
                    self.assertEqual(view["verification"]["sealed_tasks"], [])

                    # Summary matches finished rounds cleanly
                    summ = summary(view)
                    self.assertEqual(summ["rounds_finished"], len(spec["finished_gens"]) - 1, name)
                    if spec["template_gens"]:
                        self.assertGreater(summ["fast_evaluations"], 0, name)
                    else:
                        self.assertEqual(summ["fast_evaluations"], 0, name)

                    # Provenance on incumbent works cleanly on historical ledgers
                    prov = provenance_runs(ledger, view["incumbent"])
                    if spec["adopted"]:
                        self.assertEqual(prov, {run_id}, name)
                    else:
                        self.assertEqual(prov, set(), name)


if __name__ == "__main__":
    unittest.main()
