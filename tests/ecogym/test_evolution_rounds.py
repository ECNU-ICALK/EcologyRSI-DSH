"""How a round compares its candidates: the replicate rule, the fast track and its Pareto rule."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.evaluation.harness import Evaluation
from ecogym.evolution.ensemble import ensemble_scores
from ecogym.evolution.evidence import write_evidence
from ecogym.evolution.loop import Evolution, EvolveConfig, latest_version
from ecogym.evolution.verify import latest_programs
from ecogym.harness import HarnessError
from ecogym.kernel.ledger import Ledger
from ecogym.solvers import Genome
from ecogym.task.suite import SuiteGates

from .helpers import synthetic_bench

RUN = "evo:rounds"


class RoundDecisionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.ledger_path = Path(folder.name) / "ledger.sqlite3"
        stage = synthetic_bench().stage("model_selection")
        unscored = np.zeros(len(stage.cells), dtype=int)
        self.better = Evaluation(Genome("cand"), stage, stage.observed.copy(), unscored)
        self.base = Evaluation(Genome("inc"), stage, stage.baseline.copy(), unscored)
        self.tasks = [SimpleNamespace(id=f"t{i}", dataset=f"ds{i % 2}") for i in range(4)]
        self.harnesses = {name: SimpleNamespace(digest=name) for name in ("inc", "cand")}

    def evolution(self, **settings) -> Evolution:
        suite = SimpleNamespace(id="s", title="s", train=[task.id for task in self.tasks], holdout=[], digest="sd",
                                gates=SuiteGates(), tasks=lambda _: self.tasks)
        config = EvolveConfig(suite="s", harness="seed", **settings)
        with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
            evo = Evolution(config, self.ledger_path)
        with Ledger(self.ledger_path) as ledger:
            ledger.append(RUN, "evolve_started", {"seed": {"digest": "inc"}, "suite": {"digest": "sd"},
                                                  "config": config.to_dict()})
            ledger.append(RUN, "round_started", {"generation": 0, "incumbent": "inc"})
            ledger.append(RUN, "round_finished", {"incumbent": "inc", "outcome": "baseline"})
        return evo

    def entries(self, lost=()):
        """Both versions on every task and replicate; the candidate has no usable episode in the ``lost``
        (task, replicate) slots."""

        found = []
        for replicate in range(2):
            for task in self.tasks:
                for role, name, version in (("incumbent", None, "inc"), ("candidate", "a", "cand")):
                    gone = role == "candidate" and (task.id, replicate) in lost
                    found.append({"episode": f"ep:{version}:{task.id}:{replicate}", "task": task.id,
                                  "harness": version, "role": role, "candidate": name, "replicate": replicate,
                                  "status": "infra_failed" if gone else "finished", "score": 0.0,
                                  "predictions": None if gone else "p.npz"})
        return found

    def run_round(self, evo: Evolution, entries) -> dict:
        proposed = [{"name": "a", "digest": "cand", "harness": self.harnesses["cand"]}]
        with (patch("ecogym.evolution.loop.resolve", side_effect=self.harnesses.get),
              patch("ecogym.episodes.expert.guidance", return_value=[]),
              patch.object(evo, "_measurement", return_value="m1"),
              patch.object(evo, "_propose", return_value=proposed),
              patch.object(evo, "_episodes", return_value=entries),
              patch.object(evo, "_evaluation",
                           side_effect=lambda entry: self.better if entry["role"] == "candidate" else self.base),
              patch.object(evo, "_record_template_attribution")):
            view = evo.view(RUN)
            evo._round(RUN, view, evo.state(view))
        return evo.view(RUN)["rounds"][-1]

    def finish_round(self, generation: int, *, kept: int, episodes: int = 10) -> None:
        """A finished round whose agents scored on their start template in ``kept`` of ``episodes``."""

        with Ledger(self.ledger_path) as ledger:
            ledger.append(RUN, "round_started", {"generation": generation, "incumbent": "inc"})
            ledger.append(RUN, "round_planned", {"id": f"plan-{generation}", "generation": generation,
                                                 "candidates": []})
            ledger.append(RUN, "episodes_finished", {"generation": generation, "episodes": [
                {"episode": f"ep:g{generation}-{index}", "task": "t0", "harness": "inc", "role": "incumbent",
                 "candidate": None, "replicate": index, "status": "finished", "score": 0.0,
                 "predictions": "p.npz", "scored_start": index < kept} for index in range(episodes)]})
            ledger.append(RUN, "round_finished", {"generation": generation, "incumbent": "inc", "outcome": "kept"})

    def fast_round(self, evo: Evolution, *, fixes: str = "t0") -> tuple[dict, bool]:
        """A round of one template-only candidate that beats the incumbent on ``fixes`` alone and is identical
        elsewhere; whether it ran agents."""

        proposed = [{"name": "a", "digest": "cand", "harness": self.harnesses["cand"], "template_only": True}]
        versions = (("incumbent", None, "inc"), ("candidate", "a", "cand"))
        fast = [{"episode": f"fast:{version}-{task.id}", "task": task.id, "harness": version, "role": role,
                 "candidate": name, "replicate": 0, "status": "finished", "score": 0.0, "predictions": "p.npz",
                 "fast_track": True}
                for task in self.tasks for role, name, version in versions]
        agents = []

        def evaluation(entry):
            return self.better if entry["role"] == "candidate" and entry["task"] == fixes else self.base

        def episodes(*args):
            agents.append(args)
            return self.entries()

        def propose(run_id, generation, *args):
            evo._log(run_id, "candidate_proposed", {"generation": generation, "name": "a", "digest": "cand"})
            return proposed

        with (patch("ecogym.evolution.loop.resolve", side_effect=self.harnesses.get),
              patch("ecogym.episodes.expert.guidance", return_value=[]),
              patch.object(evo, "_measurement", return_value="m1"),
              patch.object(evo, "_propose", side_effect=propose),
              patch.object(evo, "_fast_track_templates", return_value=fast),
              patch.object(evo, "_episodes", side_effect=episodes),
              patch.object(evo, "_evaluation", side_effect=evaluation),
              patch.object(evo, "_record_template_attribution")):
            view = evo.view(RUN)
            evo._round(RUN, view, evo.state(view))
        return evo.view(RUN)["rounds"][-1], bool(agents)

    def test_template_only_rounds_skip_agents_when_agents_kept_their_templates(self):
        evo = self.evolution(generations=3)
        self.finish_round(1, kept=9)
        round_, ran_agents = self.fast_round(evo)
        self.assertFalse(ran_agents)
        self.assertTrue(round_["plan"]["fast_track"])
        decision = round_["candidates"][0]["decision"]
        # one task fixed, three bit-identical: the t interval crosses zero, the deterministic comparison adopts
        self.assertEqual(decision["reason"], "pareto_improvement")
        self.assertEqual(round_["outcome"], "adopted")

    def test_agents_still_run_in_the_last_generation_and_where_they_replaced_templates(self):
        for generations, kept, legacy in ((2, 9, False), (3, 8, False), (3, 9, True)):
            with self.subTest(generations=generations, kept=kept, legacy=legacy):
                folder = tempfile.TemporaryDirectory()
                self.addCleanup(folder.cleanup)
                self.ledger_path = Path(folder.name) / "ledger.sqlite3"
                evo = self.evolution(generations=generations)
                if legacy:  # a run recorded before 0.6.0 has no auto_fast_track: it keeps running agents
                    evo.config = EvolveConfig.from_dict({key: value for key, value in evo.config.to_dict().items()
                                                         if key != "auto_fast_track"})
                self.finish_round(1, kept=kept)
                round_, ran_agents = self.fast_round(evo)
                self.assertTrue(ran_agents)
                self.assertFalse(round_["plan"]["fast_track"])

    def test_the_evolver_is_told_how_template_only_candidates_will_be_compared(self):
        evo = self.evolution(generations=3)
        self.finish_round(1, kept=9)
        view = evo.view(RUN)
        self.assertIn("上一代 90% 的回合按起始模板评分", evo._fast_track_note(2, view))
        self.assertIn("不论区间是否跨 0", evo._fast_track_note(2, view))
        self.assertEqual(evo._fast_track_note(3, view), "")  # the last generation runs agents
        evo.config = EvolveConfig.from_dict({**evo.config.to_dict(), "template_fast_track": True})
        self.assertIn("本次运行设了快速通道", evo._fast_track_note(3, view))

    def test_a_fast_tracked_round_is_no_evidence_about_agents(self):
        evo = self.evolution(generations=4)
        self.finish_round(1, kept=9)
        self.fast_round(evo)  # generation 2, fast-tracked
        # generation 3 reads generation 1's agents, not generation 2's templates (until 0.6.0: no agents, rate 0)
        round_, ran_agents = self.fast_round(evo, fixes="t1")
        self.assertEqual(round_["generation"], 3)
        self.assertFalse(ran_agents)

    def test_evidence_and_verification_read_fast_track_entries_as_templates(self):
        """A fast-track entry (``fast:``) has no episode events: the next evolver's evidence folded it and
        stopped the run, verification planned its program and ensembles averaged it with agents' forecasts."""

        evo = self.evolution(generations=3, template_fast_track=True)
        self.fast_round(evo)
        view = evo.view(RUN)
        target = self.ledger_path.parent / "evidence"
        with Ledger(self.ledger_path) as ledger:
            written = write_evidence(target, ledger=ledger, view=view, tasks=[task.id for task in self.tasks],
                                     names={"inc": "seed", "cand": "g1a"}, prior=[])
        self.assertEqual(written["episodes"], 0)
        text = (target / "overview.md").read_text(encoding="utf-8")
        self.assertIn("模板直评（快速通道）", text)
        self.assertIn("| g1a `cand`（在任） | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |", text)
        self.assertEqual(latest_programs(view, "cand"), {})
        self.assertEqual(ensemble_scores(view, lambda task: None), {})

    def test_one_task_short_of_a_replicate_is_compared_and_two_block_adoption(self):
        """evo:cd3b3de10d82 stopped with a NameError the first time a task lost one candidate replicate."""

        round_ = self.run_round(self.evolution(), self.entries(lost={("t0", 1)}))
        candidate = round_["candidates"][0]
        self.assertEqual(round_["outcome"], "adopted")
        self.assertEqual(candidate["decision"]["under_replicated"], ["t0"])
        self.assertEqual(candidate["missing"], [])

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.ledger_path = Path(folder.name) / "ledger.sqlite3"
        round_ = self.run_round(self.evolution(), self.entries(lost={("t0", 1), ("t1", 0)}))
        candidate = round_["candidates"][0]
        self.assertEqual(round_["outcome"], "kept")
        self.assertEqual(candidate["decision"]["reason"], "missing_tasks:t0,t1")
        self.assertEqual(candidate["missing"], ["t0", "t1"])


class LatestVersionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.ledger_path = Path(folder.name) / "ledger.sqlite3"

    def adopt(self, run: str, train: list[str], seed: str, adopted: str | None, mode: str = "autonomous") -> None:
        with Ledger(self.ledger_path) as ledger:
            ledger.append(run, "evolve_started", {"seed": {"digest": seed, "name": "seed"}, "config": {
                "method_research": mode, "generations": 1}, "suite": {"id": "s", "train": train, "digest": "sd"}})
            if adopted:
                ledger.append(run, "round_started", {"generation": 1, "incumbent": seed})
                ledger.append(run, "candidate_proposed", {"generation": 1, "name": "a", "digest": adopted})
                ledger.append(run, "harness_adopted", {"generation": 1, "name": "a", "digest": adopted})
                ledger.append(run, "round_finished", {"generation": 1, "incumbent": adopted, "adopted": "a"})

    def latest(self, mode: str = "autonomous", missing: tuple[str, ...] = ()):
        def resolve(ref):
            if ref in missing:
                raise HarnessError(f"no harness {ref}")
            return SimpleNamespace(digest=ref)

        with Ledger(self.ledger_path) as ledger, patch("ecogym.evolution.loop.resolve", side_effect=resolve):
            found = latest_version(ledger, ["t0", "t1", "t2"], method_research=mode)
        return (found[0].digest, found[1]) if found else None

    def test_latest_is_the_newest_version_evolved_on_these_training_tasks_alone(self):
        self.adopt("evo:a", ["t0", "t1"], "seed", "dA")
        self.adopt("evo:b", ["t0", "t9"], "seed", "dB")  # another task: it may be one of this suite's holdout tasks
        self.adopt("evo:c", ["t0"], "dB", "dC")  # its tasks qualify, but it started from evo:b's version
        self.adopt("evo:d", ["t0", "t1"], "seed", None)  # adopted nothing
        self.assertEqual(self.latest(), ("dA", "evo:a"))
        self.assertIsNone(self.latest(missing=("dA",)))  # a version this machine does not hold
        self.assertIsNone(self.latest(mode="internal"))  # a run without web research never starts from one with it
        self.adopt("evo:e", ["t2"], "dA", "dE")
        self.assertEqual(self.latest(), ("dE", "evo:e"))

    def test_a_run_records_where_its_latest_start_came_from(self):
        self.adopt("evo:a", ["t0", "t1"], "seed", "dA")
        tasks = [SimpleNamespace(id=task, dataset="ds") for task in ("t0", "t1", "t2")]
        suite = SimpleNamespace(id="s", title="s", train=("t0", "t1", "t2"), holdout=(), digest="sd",
                                gates=SuiteGates(), tasks=lambda _: tasks)
        versions = {name: SimpleNamespace(digest=name, name=name, summary="", agent=SimpleNamespace(model="m"))
                    for name in ("dA", "seed-digest")}
        versions["seed"] = versions["seed-digest"]
        for config, start in (({"harness": "latest"}, "dA"),
                              ({"harness": "latest", "method_research": "internal"}, "seed-digest")):
            with (patch("ecogym.evolution.loop.suite_spec", return_value=suite),
                  patch("ecogym.evolution.loop.resolve", side_effect=versions.__getitem__),
                  patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda harness: harness.digest),
                  patch("ecogym.evolution.loop.providers")):
                evo = Evolution(EvolveConfig(suite="s", **config), self.ledger_path)
                run = evo.start()
            seed = evo.view(run)["seed"]
            self.assertEqual(seed["digest"], start)
            self.assertEqual(seed["requested"], "latest")
            self.assertEqual(seed["from_run"], "evo:a" if start == "dA" else None)

        # Default config starts independently from built-in seed without inheriting evo:a.
        with (patch("ecogym.evolution.loop.suite_spec", return_value=suite),
              patch("ecogym.evolution.loop.resolve", side_effect=versions.__getitem__),
              patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda harness: harness.digest),
              patch("ecogym.evolution.loop.providers")):
            evo_default = Evolution(EvolveConfig(suite="s"), self.ledger_path)
            default_run = evo_default.start()
        default_seed = evo_default.view(default_run)["seed"]
        self.assertEqual(default_seed["digest"], "seed-digest")
        self.assertNotIn("from_run", default_seed)


if __name__ == "__main__":
    unittest.main()
