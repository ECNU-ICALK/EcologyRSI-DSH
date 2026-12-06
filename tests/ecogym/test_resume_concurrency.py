"""Tests for overriding concurrency when resuming an evolution run."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ecogym.domains import load_domains
from ecogym.evolution.fold import fold
from ecogym.evolution.lifecycle import claim_resume
from ecogym.evolution.loop import EvolveConfig
from ecogym.kernel.ledger import Ledger
from ecogym.service import ApiError, Service


def _seed_stopped_run(ledger_path: Path, run_id: str = "evo:test12345678", concurrency: int = 8) -> None:
    cfg = EvolveConfig(suite="greenhouse.wide.climate@2", concurrency=concurrency, model="token-plan/Sage-S2.1-Flash",
                       evolver_model="token-plan/Sage-S2.1-Flash")
    with Ledger(ledger_path) as ledger:
        ledger.append(run_id, "evolve_started", {
            "label": "test",
            "config": cfg.to_dict(),
            "suite": {"id": cfg.suite, "title": "test", "digest": "abc", "train": [], "holdout_tasks": 0},
            "seed": {"digest": "deadbeef", "name": "seed", "summary": "seed"},
        })
        ledger.append(run_id, "evolve_failed", {"error": "stopped", "stopped": True, "reason": "user"})


class ResumeConcurrencyTests(unittest.TestCase):
    def test_claim_resume_overrides_folded_concurrency_and_preserves_chain(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.sqlite3"
            _seed_stopped_run(lp, concurrency=8)

            claim_resume(lp, "evo:test12345678", by="user", concurrency=32)

            with Ledger(lp) as ledger:
                ledger.verify()
                view = fold(ledger.events("evo:test12345678"))
            self.assertEqual(view["config"]["concurrency"], 32)
            self.assertEqual(view["resumes"][-1]["concurrency"], 32)
            self.assertEqual(EvolveConfig.from_dict(view["config"]).concurrency, 32)

    def test_claim_resume_rejects_invalid_concurrency(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.sqlite3"
            _seed_stopped_run(lp, concurrency=8)
            for bad in (0, -4, True):
                with self.assertRaises(ValueError):
                    claim_resume(lp, "evo:test12345678", by="user", concurrency=bad)  # type: ignore[arg-type]

    def test_service_resume_passes_concurrency_to_evolution_and_ledger(self) -> None:
        load_domains()
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.sqlite3"
            _seed_stopped_run(lp, concurrency=8)
            svc = Service(lp)
            launched: list[int] = []

            def fake_launch(run_id: str, evolution: object) -> None:
                launched.append(evolution.config.concurrency)  # type: ignore[attr-defined]

            with mock.patch.object(svc, "_launch", side_effect=fake_launch):
                res = svc.resume_evolution("evo:test12345678", {"concurrency": 24})
            self.assertEqual(res, {"run_id": "evo:test12345678", "resumed": True, "concurrency": 24})
            self.assertEqual(launched, [24])
            with Ledger(lp) as ledger:
                self.assertEqual(fold(ledger.events("evo:test12345678"))["config"]["concurrency"], 24)

            with self.assertRaises(ApiError):
                svc.resume_evolution("evo:test12345678", {"concurrency": 0, "force": True})


if __name__ == "__main__":
    unittest.main()
