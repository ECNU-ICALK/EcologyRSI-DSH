"""How many times one slot of a round runs when its episodes end in service failures or host errors."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ecogym.evolution.loop import OUTAGE_RERUNS, SERVICE_RERUNS, Evolution, EvolveConfig, Snapshot

from .helpers import synthetic_bench


class Gate:
    """A model service whose test request goes unanswered (``down``) or is answered."""

    def __init__(self, *, down: bool) -> None:
        self.down = down
        self.confirmed = 0

    def wait(self, cancel) -> None:
        pass

    def confirm(self, error: str) -> bool:
        self.confirmed += 1
        return self.down


class EpisodeRetryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        bench = synthetic_bench()
        self.task = bench.task
        suite = SimpleNamespace(id="synthetic", train=[bench.task.id], digest="suite",
                                gates=SimpleNamespace(test="t", confidence=0.95), tasks=lambda _: [bench.task])
        with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
            self.evolution = Evolution(EvolveConfig(suite="synthetic", repeats=1, retries=1, concurrency=1),
                                       Path(directory.name) / "ledger.sqlite3")
        self.evolution.benches[bench.task.id] = bench
        self.harness = SimpleNamespace(digest="seed", agent=SimpleNamespace(model=None))

    def run_slot(self, outcomes, gate):
        """One slot whose attempts end as ``outcomes`` say (a status, or an exception the host raised)."""

        configs = []

        def run_episode(config, *args, **kwargs):
            configs.append(config)
            outcome = outcomes[len(configs) - 1]
            if isinstance(outcome, Exception):
                raise outcome
            return {"episode": f"ep:{len(configs)}", "status": outcome, "score": 0.1, "predictions": None,
                    "scored": {}, "tokens": 1, "metered_tokens": 1, "seconds": 1.0,
                    "upstream_error": "503: Service is temporarily unable" if outcome == "infra_failed" else None}

        with (patch("ecogym.evolution.loop.run_episode", side_effect=run_episode),
              patch.object(self.evolution, "_gate", return_value=gate)):
            entry = self.evolution._episode("evo:test", 1, self.harness, "incumbent", None, self.task, 0,
                                            Snapshot(0, {self.task.id: None}), "plan", 0)
        return entry, [config.context["attempt"] for config in configs]

    def test_an_unstable_service_does_not_use_up_the_retries(self):
        """The test request is answered, yet the episodes end infra_failed (2026-11-17/18: pjlab failing most
        calls for hours): the slot runs again instead of being lost after ``retries``."""

        gate = Gate(down=False)
        entry, attempts = self.run_slot(["infra_failed"] * SERVICE_RERUNS + ["finished"], gate)
        self.assertEqual(entry["status"], "finished")
        self.assertEqual(attempts, list(range(SERVICE_RERUNS + 1)))
        self.assertEqual((entry["attempt"], entry["service_reruns"]), (SERVICE_RERUNS, SERVICE_RERUNS))
        self.assertNotIn("upstream_error", entry)
        self.assertEqual(gate.confirmed, SERVICE_RERUNS)

    def test_reruns_after_service_failures_are_bounded(self):
        entry, attempts = self.run_slot(["infra_failed"] * 10, Gate(down=False))
        self.assertEqual(len(attempts), 1 + SERVICE_RERUNS + self.evolution.config.retries)
        self.assertEqual((entry["status"], entry["service_reruns"]), ("infra_failed", SERVICE_RERUNS))
        self.assertIn("503", entry["upstream_error"])

    def test_a_confirmed_outage_reruns_first(self):
        entry, attempts = self.run_slot(["infra_failed"] * (OUTAGE_RERUNS + 1) + ["finished"], Gate(down=True))
        self.assertEqual(entry["status"], "finished")
        self.assertEqual((entry["outage_reruns"], entry["service_reruns"]), (OUTAGE_RERUNS, 1))
        self.assertEqual(attempts, list(range(OUTAGE_RERUNS + 2)))

    def test_host_errors_still_count_against_retries(self):
        entry, attempts = self.run_slot([RuntimeError("judge crashed")] * 3 + ["finished"], Gate(down=False))
        self.assertEqual(entry["status"], "error")
        self.assertEqual(len(attempts), 1 + self.evolution.config.retries)
        self.assertNotIn("service_reruns", entry)

    def test_a_host_error_names_the_episode_it_logged(self):
        """The run's page links an attempt that failed on the host to its episode, whose page says why; an error
        raised before the episode was logged has none."""

        logged = RuntimeError("the agent exited with code -6 before its first model call")
        logged.episode = "ep:logged"  # as run_episode tags what it raises once the episode is in the ledger
        entry, attempts = self.run_slot([RuntimeError("no workspace"), logged], Gate(down=False))
        self.assertEqual((entry["status"], entry["episode"], len(attempts)), ("error", "ep:logged", 2))
        entry, _ = self.run_slot([logged, RuntimeError("no workspace")], Gate(down=False))
        self.assertIsNone(entry["episode"])

    def test_a_round_that_failed_on_this_machine_stops_as_a_host_failure(self):
        """Not as ``ServiceDown``: the model service was never asked. The reasons are counted, not repeated."""

        from ecogym.evolution.loop import HostFailure, ServiceDown, _require_replies

        crash = "AgentCrashed: the agent exited with code -6 before its first model call, so no provider was asked"
        with self.assertRaises(HostFailure) as caught:
            _require_replies([{"status": "error", "error": crash}] * 16)
        self.assertIn(f"16× {crash}", str(caught.exception))
        self.assertNotIsInstance(caught.exception, ServiceDown)
        with self.assertRaises(ServiceDown) as mixed:
            _require_replies([{"status": "error", "error": crash}, {"status": "infra_failed", "upstream_error": "503"}])
        self.assertFalse(mixed.exception.outage)
        _require_replies([{"status": "error", "error": crash}, {"status": "finished"}])  # one ran: the round goes on


class EvolverCrashTests(unittest.TestCase):
    """An evolver session in which no call reached the gateway (``AgentCrashed``)."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        bench = synthetic_bench()
        suite = SimpleNamespace(id="synthetic", train=[bench.task.id], digest="suite",
                                gates=SimpleNamespace(test="t", confidence=0.95), tasks=lambda _: [bench.task])
        self.ledger_path = Path(directory.name) / "ledger.sqlite3"
        with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
            self.evolution = Evolution(EvolveConfig(suite="synthetic", repeats=1, concurrency=1), self.ledger_path)
        self.evolution.benches[bench.task.id] = bench

    def review(self, outcomes):
        from ecogym.evolution.evolver import EvolverSettings

        def run_evolver(**kwargs):
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        with (patch("ecogym.evolution.loop.run_evolver", side_effect=run_evolver),
              patch.object(self.evolution, "_gate", return_value=None)):
            return self.evolution._run_evolver_session("evo:test", 1, SimpleNamespace(digest="seed"), {"rounds": []},
                                                       Snapshot(0, {}), settings=EvolverSettings(minutes=20))

    def finished(self):
        from ecogym.kernel.ledger import Ledger

        with Ledger(self.ledger_path) as ledger:
            return [event.body for event in ledger.events("evo:test") if event.kind == "evolver_finished"]

    @staticmethod
    def crashed():
        from ecogym.episodes.agent import AgentCrashed, Session

        session = Session(status="error", exit_code=-6, killed=False, seconds=1.5, tokens=0, metered_tokens=0,
                          llm_calls=0, answered_calls=0, failed_calls=0, refused_calls=0, final_text="",
                          trajectory={"dir": "trajectory", "files": {}}, activity={})
        return AgentCrashed("the agent exited with code -6 before its first model call", session)

    def test_one_crash_is_reviewed_again(self):
        """Counted as a service failure, a crashed evolver was reviewed once more; raised, one crash stopped the run."""

        done = {"session": {"status": "finished", "seconds": 600.0, "stalled_seconds": 0.0, "failed_calls": 0},
                "candidates": [{"status": "proposed"}]}
        self.assertIs(self.review([self.crashed(), done]), done)
        first, = self.finished()
        self.assertEqual((first["status"], first["rerun"], first["exit_code"]), ("error", True, -6))
        self.assertIn("AgentCrashed", first["error"])

    def test_a_second_crash_stops_the_run_as_a_host_failure(self):
        from ecogym.evolution.loop import HostFailure

        with self.assertRaises(HostFailure):
            self.review([self.crashed(), self.crashed()])
        self.assertEqual([item.get("rerun") for item in self.finished()], [True, None])


if __name__ == "__main__":
    unittest.main()
