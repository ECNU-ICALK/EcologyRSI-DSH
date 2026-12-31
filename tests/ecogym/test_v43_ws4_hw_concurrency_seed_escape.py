"""V43 WS-4 regression & statistical-invariant tests:

1. [P1 · PF-4] Hardware-aware concurrency (``recommend_hardware_concurrency``) on BOTH fresh runs
   (``ri=0``) and rollovers (``ri>=1``), covering 2-vCPU T4, 8-vCPU CPU, 12-vCPU L4, A100/H100/B200,
   RAM-only bottlenecks, minimal/mocked ``hw`` dicts, and ``ECOGYM_FORCE_CONCURRENCY=1``.
2. [P1 · RC-E] Principled cold-start ``seed`` escape (``deterministic_template_beats_seed_agent``)
   with ex-ante Bonferroni alpha-splitting, **Monte Carlo null FWER <= 0.05** proof (``INV-8``),
   affine/scale invariance (``INV-3``), and feasibility-aware ``task_cap`` exclusion of
   diagnostic-violating incumbent episodes (matching ``v42_gh1_a #507`` while keeping main CI honest
   and clean-incumbent regressions strictly vetoed).
3. [P0 · RC-B (loop side)] Scaffold boilerplate guard in ``_count_active_predictor_modules_added``
   preventing untouched starter stubs from earning ``verified_predictor_modules_added``,
   ``pareto_modularize``, or ``code_capability_module`` credit, with canonical L7 delegation.
"""

from __future__ import annotations

import copy
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.evaluation import suite as suite_mod
from ecogym.evaluation.gates import (
    GatePolicy,
    adoption_reason_rank,
    evaluate_pareto_modularize,
    filter_clean_incumbent_indices,
    select_winning_adoption,
)
from ecogym.evaluation.harness import Evaluation, StageData
from ecogym.evaluation.suite import TaskPair, adjusted_confidence, compare_suite
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    Snapshot,
    _is_scaffold_boilerplate_impl,
    classify_gpu_tier,
    recommend_hardware_concurrency,
    seed_escape_confidence_split,
)
from ecogym.harness import Harness
from ecogym.harness import modules as harness_modules_mod
from ecogym.kernel.canonical import digest as canonical_digest
from ecogym.kernel.ledger import Ledger
from ecogym.service import Service
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

_STARTER_PREDICTOR_IMPL = (
    '"""Deterministic Mode A predictor capability module (fast-track compatible)."""\n\n'
    "import numpy as np\n\n\n"
    "def run(values, *, shrink=0.25):\n"
    '    """Return a deterministic, schema-agnostic mean-reversion anchor over finite observations."""\n\n'
    "    arr = np.asarray(values, dtype=float).ravel()\n"
    "    finite = arr[np.isfinite(arr)]\n"
    "    if finite.size == 0:\n"
    "        return 0.0\n"
    "    w = max(0.0, min(1.0, float(shrink)))\n"
    "    return float((1.0 - w) * float(finite[-1]) + w * float(np.mean(finite)))\n"
)

_STARTER_SHARED_IMPL = (
    '"""Deterministic Mode A capability module."""\n\n'
    "import numpy as np\n\n\n"
    "def run(values, *, shrink=0.25):\n"
    '    """Compute a deterministic, schema-agnostic finite summary and damped anchor."""\n\n'
    "    arr = np.asarray(values, dtype=float).ravel()\n"
    "    finite = arr[np.isfinite(arr)]\n"
    "    if finite.size == 0:\n"
    "        return {'n': 0, 'last': 0.0, 'mean': 0.0, 'anchored': 0.0}\n"
    "    w = max(0.0, min(1.0, float(shrink)))\n"
    "    last = float(finite[-1])\n"
    "    mean = float(np.mean(finite))\n"
    "    anchored = (1.0 - w) * last + w * mean\n"
    "    return {'n': int(finite.size), 'last': last, 'mean': mean, 'anchored': float(anchored)}\n"
)

_STARTER_AUDIT_IMPL = (
    '"""Deterministic Mode A submission audit rule module."""\n\n\n'
    "def run(summary, selection, files):\n"
    '    """Return non-empty warning strings when a structural contract issue is detected."""\n\n'
    "    del selection, files\n"
    "    warnings = []\n"
    "    if isinstance(summary, dict):\n"
    "        cov = summary.get('coverage')\n"
    "        if isinstance(cov, (int, float)) and not isinstance(cov, bool) and float(cov) < 1.0:\n"
    "            warnings.append(f'incomplete local coverage: {float(cov):.2%}')\n"
    "    return warnings\n"
)

_REAL_PREDICTOR_IMPL = (
    '"""Deterministic segmented-series finite-difference trend primitive."""\n\n'
    "import numpy as np\n\n\n"
    "def run(series, *, window=4, damp=0.6):\n"
    "    arr = np.asarray(series, dtype=float).ravel()\n"
    "    fin = arr[np.isfinite(arr)]\n"
    "    if fin.size < 2:\n"
    "        return float(fin[-1]) if fin.size == 1 else 0.0\n"
    "    k = max(2, min(int(window), int(fin.size)))\n"
    "    diffs = np.diff(fin[-k:])\n"
    "    weights = np.linspace(0.5, 1.5, diffs.size)\n"
    "    slope = float(np.sum(diffs * weights) / np.sum(weights))\n"
    "    return float(fin[-1] + float(damp) * slope)\n"
)


def _make_harness(
    root: Path,
    *,
    name: str = "h",
    predictor_code: str | None = None,
    n_lines: int = 10,
    modules: dict[str, tuple[str, str]] | None = None,
) -> Harness:
    """Create a minimal valid harness on disk, optionally with ``modules/<id>/`` entries."""

    root.mkdir(parents=True, exist_ok=True)
    (root / "template").mkdir(parents=True, exist_ok=True)
    (root / "memory").mkdir(parents=True, exist_ok=True)
    if predictor_code is None:
        padding = "\n".join(f"    _pad_{i} = {i}" for i in range(max(0, n_lines - 3)))
        predictor_code = (
            "class Predictor:\n"
            f"{padding}\n"
            "    def fit(self, history, spec): return self\n"
            "    def predict(self, history, future, spec): return {}\n"
        )
    (root / "template" / "predictor.py").write_text(predictor_code, encoding="utf-8")
    (root / "instructions.md").write_text("Follow protocol.\n", encoding="utf-8")
    (root / "memory" / "lessons.md").write_text("# Notes\n", encoding="utf-8")
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "{name}"\n\n[agent]\nmodel = "deepseek-v4-pro"\n',
        encoding="utf-8",
    )
    for mod_id, (scope, impl_src) in (modules or {}).items():
        mdir = root / "modules" / mod_id
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "module.toml").write_text(
            'schema = "ecogym.module/1"\n'
            f'id = "{mod_id}"\n'
            "version = 1\n"
            'kind = "transform"\n'
            f'scope = "{scope}"\n'
            f'summary = "Module {mod_id}"\n'
            'entrypoint = "impl:run"\n'
            "timeout_ms = 2000\n"
            'requires = ["numpy"]\n\n'
            "[contract]\n"
            'inputs = "numeric array"\n'
            'outputs = "scalar"\n'
            "deterministic = true\n"
            "causal = true\n"
            "domain_agnostic = true\n\n"
            "[attribution]\n"
            'root_cause_class = "structural_representation"\n'
            'mechanism = "generic transform"\n'
            'generalization_scope = "any continuous series"\n'
            'why_not_patch = "operates solely on dimensionless values"\n'
            'evidence_refs = ["triage.md"]\n',
            encoding="utf-8",
        )
        (mdir / "impl.py").write_text(impl_src, encoding="utf-8")
        (mdir / "contract_test.py").write_text("from impl import run\nassert run is not None\n", encoding="utf-8")
    return Harness.load(root)


def _make_stage(n_blocks: int = 20, rows_per_block: int = 4, *, value_scale: float = 1.0) -> StageData:
    n = n_blocks * rows_per_block
    blocks = np.repeat(np.arange(n_blocks, dtype=np.int64), rows_per_block)
    times = np.arange(n, dtype=np.int64)
    origins = SimpleNamespace(size=n, time=times, _frame=SimpleNamespace(step="1d"))
    return StageData(
        name="model_selection",
        origins=origins,  # type: ignore[arg-type]
        cells=(Cell("y0", 1),),
        observed=np.zeros((1, n), dtype=np.float64),
        baseline=np.full((1, n), float(value_scale), dtype=np.float64),
        blocks=blocks,
        scales=np.array([float(value_scale)], dtype=np.float64),
        weights=np.array([1.0], dtype=np.float64),
    )


def _make_stage_eval(
    stage: StageData,
    target_skill: float,
    *,
    block_sd: float = 0.006,
    seed: int = 0,
    name: str = "m",
) -> Evaluation:
    rng = np.random.default_rng(seed)
    obs = stage.observed
    base = stage.baseline
    err_base = base - obs
    uniq = np.unique(stage.blocks)
    mult = np.ones(stage.size, dtype=float)
    raw_target = max(0.05, 1.0 - float(target_skill))
    if block_sd > 0.0 and uniq.size >= 2:
        jit = rng.normal(0.0, block_sd, size=uniq.size)
        jit -= float(np.mean(jit))
        for b_id, dj in zip(uniq, jit, strict=True):
            mult[stage.blocks == b_id] = max(0.05, raw_target + float(dj))
    else:
        mult[:] = raw_target
    pred = obs + err_base * mult[None, :]
    ev = Evaluation(Genome(name, {}), stage, pred, np.zeros(len(stage.cells), dtype=int))
    cur = ev.score()
    if np.isfinite(cur) and abs(cur - target_skill) > 1e-6:
        scale = raw_target / max(1e-6, 1.0 - cur)
        ev = Evaluation(Genome(name, {}), stage, obs + (pred - obs) * scale, np.zeros(len(stage.cells), dtype=int))
    return ev


def _make_ep(
    ep_id: str,
    task_id: str,
    score: float,
    *,
    harness: str,
    role: str = "candidate",
    candidate: str | None = None,
    rep: int = 0,
    scored_start: bool = False,
    fast_track: bool = False,
    diag_vr: float | None = 0.0,
) -> dict:
    rec: dict = {
        "episode": ep_id,
        "task": task_id,
        "score": float(score),
        "status": "finished",
        "harness": harness,
        "role": role,
        "candidate": candidate,
        "replicate": rep,
        "scored_start": scored_start,
        "fast_track": fast_track,
        "predictions": f"/tmp/{ep_id}.npz",
        "predictions_digest": f"dig_{ep_id}",
    }
    if diag_vr is not None:
        rec["diagnostics"] = {"violation_rate": float(diag_vr), "diagnostic_status": "ok"}
    return rec


# ---------------------------------------------------------------------------
# 1. [P1 · PF-4] Hardware-Aware Concurrency on Fresh Runs (ri=0) & Rollovers
# ---------------------------------------------------------------------------


class TestV43PF4HardwareAwareConcurrency(unittest.TestCase):
    def test_recommend_hardware_concurrency_all_profiles_and_force_override(self) -> None:
        hw_2vcpu_t4 = {
            "device": "cuda",
            "gpu_name": "Tesla T4",
            "cuda_sm": "sm_75",
            "vram_gb": 15.0,
            "cpu_count": 2,
            "ram_gb": 12.7,
        }
        hw_8vcpu_cpu = {"device": "cpu", "cpu_count": 8, "ram_gb": 51.0}
        hw_12vcpu_l4 = {
            "device": "cuda",
            "gpu_name": "NVIDIA L4",
            "cuda_sm": "sm_89",
            "vram_gb": 22.5,
            "cpu_count": 12,
            "ram_gb": 53.0,
        }
        hw_12vcpu_a100 = {
            "device": "cuda",
            "gpu_name": "NVIDIA A100-SXM4-40GB",
            "cuda_sm": "sm_80",
            "vram_gb": 40.0,
            "cpu_count": 12,
            "ram_gb": 83.5,
        }
        hw_12vcpu_b200 = {
            "device": "cuda",
            "gpu_name": "NVIDIA B200",
            "cuda_sm": "sm_100",
            "vram_gb": 192.0,
            "cpu_count": 16,
            "ram_gb": 160.0,
        }

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ECOGYM_FORCE_CONCURRENCY", None)

            # 1) 2-vCPU / 12.7 GiB / Tesla T4 Mode B c=8 -> clamped to 4, max_judges=2, max_gpu_jobs=1
            rec_t4 = recommend_hardware_concurrency(8, hw_2vcpu_t4, model_tools_enabled=True)
            self.assertTrue(rec_t4["clamped"])
            self.assertFalse(rec_t4["forced"])
            self.assertEqual(rec_t4["recommended_concurrency"], 4)
            self.assertEqual(rec_t4["recommended_max_judges"], 2)
            self.assertEqual(rec_t4["recommended_max_gpu_jobs"], 1)
            self.assertEqual(rec_t4["caps"], {"cpu_cap": 4, "ram_cap": 4, "gpu_cap": 4})
            self.assertEqual(set(rec_t4["limiting_factors"]), {"cpu", "ram", "gpu_tier"})
            self.assertIsNotNone(rec_t4["reason"])

            # 2) 8-vCPU / 51 GiB CPU Mode A c=12 -> UNCHANGED (cpu_cap=16, ram_cap=17)
            rec_cpu8 = recommend_hardware_concurrency(12, hw_8vcpu_cpu, model_tools_enabled=False)
            self.assertFalse(rec_cpu8["clamped"])
            self.assertEqual(rec_cpu8["recommended_concurrency"], 12)
            self.assertEqual(rec_cpu8["caps"], {"cpu_cap": 16, "ram_cap": 17, "gpu_cap": None})

            # 3) 12-vCPU / 53 GiB L4 Mode B: c=8 passes, c=12 clamps to 8 (gpu_tier cap)
            rec_l4_8 = recommend_hardware_concurrency(8, hw_12vcpu_l4, model_tools_enabled=True)
            self.assertFalse(rec_l4_8["clamped"])
            self.assertEqual(rec_l4_8["recommended_concurrency"], 8)
            rec_l4_12 = recommend_hardware_concurrency(12, hw_12vcpu_l4, model_tools_enabled=True)
            self.assertTrue(rec_l4_12["clamped"])
            self.assertEqual(rec_l4_12["recommended_concurrency"], 8)
            self.assertEqual(rec_l4_12["limiting_factors"], ["gpu_tier"])

            # 4) A100 / B200 datacenter_bf16 Mode B: c=12 passes, c=16 clamps to 12
            for hw_dc in (hw_12vcpu_a100, hw_12vcpu_b200):
                rec_dc12 = recommend_hardware_concurrency(12, hw_dc, model_tools_enabled=True)
                self.assertFalse(rec_dc12["clamped"])
                self.assertEqual(rec_dc12["recommended_concurrency"], 12)
                rec_dc16 = recommend_hardware_concurrency(16, hw_dc, model_tools_enabled=True)
                self.assertTrue(rec_dc16["clamped"])
                self.assertEqual(rec_dc16["recommended_concurrency"], 12)
                self.assertEqual(rec_dc16["limiting_factors"], ["gpu_tier"])

            # 5) RAM-only cap: 8 vCPU / 9.0 GiB RAM -> ram_cap=3
            rec_ram = recommend_hardware_concurrency(
                8, {"device": "cpu", "cpu_count": 8, "ram_gb": 9.0}, model_tools_enabled=False
            )
            self.assertTrue(rec_ram["clamped"])
            self.assertEqual(rec_ram["recommended_concurrency"], 3)
            self.assertEqual(rec_ram["limiting_factors"], ["ram"])

            # 6) Minimal/mocked hw dicts omitting cpu_count & ram_gb never unexpectedly clamp
            for minimal_hw in (None, {}, {"device": "cpu"}):
                rec_min = recommend_hardware_concurrency(12, minimal_hw, model_tools_enabled=False)
                self.assertFalse(rec_min["clamped"])
                self.assertEqual(rec_min["recommended_concurrency"], 12)
                self.assertEqual(rec_min["caps"], {"cpu_cap": None, "ram_cap": None, "gpu_cap": None})

            # Mode A on a GPU dict without cpu_count/ram_gb ignores GPU tier cap
            rec_modea_t4 = recommend_hardware_concurrency(
                12, {"device": "cuda", "gpu_name": "Tesla T4", "cuda_sm": "sm_75", "vram_gb": 15.0},
                model_tools_enabled=False,
            )
            self.assertFalse(rec_modea_t4["clamped"])
            self.assertEqual(rec_modea_t4["recommended_concurrency"], 12)

        # 7) ECOGYM_FORCE_CONCURRENCY=1 bypasses clamping while still reporting physical caps
        with patch.dict(os.environ, {"ECOGYM_FORCE_CONCURRENCY": "1"}, clear=False):
            rec_forced = recommend_hardware_concurrency(8, hw_2vcpu_t4, model_tools_enabled=True)
            self.assertFalse(rec_forced["clamped"])
            self.assertTrue(rec_forced["forced"])
            self.assertEqual(rec_forced["recommended_concurrency"], 8)
            self.assertEqual(rec_forced["caps"], {"cpu_cap": 4, "ram_cap": 4, "gpu_cap": 4})

    def test_service_start_evolution_clamps_fresh_ri0_2vcpu_t4_and_preserves_8vcpu_cpu_c12(self) -> None:
        hw_2vcpu_t4 = classify_gpu_tier({
            "device": "cuda",
            "gpu_name": "Tesla T4",
            "cuda_sm": "sm_75",
            "vram_gb": 15.0,
            "cpu_count": 2,
            "ram_gb": 12.7,
        })
        hw_8vcpu_cpu = classify_gpu_tier({"device": "cpu", "cpu_count": 8, "ram_gb": 51.0})
        self.assertAlmostEqual(hw_2vcpu_t4["ram_gb"], 12.7, places=1)
        self.assertAlmostEqual(hw_8vcpu_cpu["ram_gb"], 51.0, places=1)

        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            svc = Service(lp)
            captured_cfgs: list[EvolveConfig] = []
            captured_reports: list[dict | None] = []

            class _FakeEvo:
                def __init__(self, config: EvolveConfig, ledger_path: Path) -> None:
                    self.config = config
                    self.ledger_path = ledger_path
                    self._hardware_concurrency_report = None
                    captured_cfgs.append(config)

                def start(self, *, label: str = "") -> str:
                    del label
                    captured_reports.append(self._hardware_concurrency_report)
                    return f"evo:run{len(captured_cfgs)}"

            try:
                fake_suite = SimpleNamespace(id="syn.pf4@1", repeats=2, train=("t0",), holdout=())
                ready = {"train_data_ready": True, "train_missing_datasets": [], "holdout_open_errors": {}}
                with (
                    patch("ecogym.evolution.Evolution", _FakeEvo),
                    patch("ecogym.task.suite.suite_spec", return_value=fake_suite),
                    patch("ecogym.service._suite_readiness", return_value=ready),
                    patch.object(svc, "_launch", lambda *_a, **_k: None),
                    patch.dict(os.environ, {}, clear=False),
                ):
                    os.environ.pop("ECOGYM_FORCE_CONCURRENCY", None)

                    # Fresh Mode B ri=0 on 2-vCPU / 12.7 GiB / T4 requesting c=8 -> auto-clamped to c=4!
                    with patch("ecogym.evolution.loop.detect_runtime_hardware", return_value=hw_2vcpu_t4):
                        resp_t4 = svc.start_evolution({
                            "suite": fake_suite.id,
                            "concurrency": 8,
                            "model_tools_enabled": True,
                        })
                    self.assertEqual(captured_cfgs[-1].concurrency, 4)
                    self.assertIn("hardware_concurrency", resp_t4)
                    self.assertTrue(resp_t4["hardware_concurrency"]["clamped"])
                    self.assertEqual(resp_t4["hardware_concurrency"]["requested_concurrency"], 8)
                    self.assertEqual(resp_t4["hardware_concurrency"]["recommended_concurrency"], 4)
                    self.assertIsNotNone(captured_reports[-1])
                    assert captured_reports[-1] is not None
                    self.assertTrue(captured_reports[-1]["clamped"])

                    # Fresh Mode A ri=0 omitting concurrency uses EvolveConfig default (4) cleanly!
                    with patch("ecogym.evolution.loop.detect_runtime_hardware", return_value=hw_8vcpu_cpu):
                        resp_def = svc.start_evolution({"suite": fake_suite.id})
                    self.assertEqual(captured_cfgs[-1].concurrency, 4)
                    self.assertNotIn("hardware_concurrency", resp_def)

                    # Fresh Mode A ri=0 on 8-vCPU / 51 GiB CPU requesting c=12 -> stays c=12!
                    with patch("ecogym.evolution.loop.detect_runtime_hardware", return_value=hw_8vcpu_cpu):
                        resp_cpu = svc.start_evolution({
                            "suite": fake_suite.id,
                            "concurrency": 12,
                            "model_tools_enabled": False,
                        })
                    self.assertEqual(captured_cfgs[-1].concurrency, 12)
                    self.assertNotIn("hardware_concurrency", resp_cpu)

                    # Fresh Mode B ri=0 with ECOGYM_FORCE_CONCURRENCY=1 stays c=8!
                    with (
                        patch.dict(os.environ, {"ECOGYM_FORCE_CONCURRENCY": "1"}, clear=False),
                        patch("ecogym.evolution.loop.detect_runtime_hardware", return_value=hw_2vcpu_t4),
                    ):
                        resp_force = svc.start_evolution({
                            "suite": fake_suite.id,
                            "concurrency": 8,
                            "model_tools_enabled": True,
                        })
                    self.assertEqual(captured_cfgs[-1].concurrency, 8)
                    self.assertNotIn("hardware_concurrency", resp_force)
            finally:
                svc.close(timeout=2.0)

    def test_service_same_tier_rollover_clamps_on_2vcpu_host_and_logs_telemetry(self) -> None:
        hw_8vcpu_t4 = classify_gpu_tier({
            "device": "cuda",
            "gpu_name": "Tesla T4",
            "cuda_sm": "sm_75",
            "vram_gb": 15.0,
            "cpu_count": 8,
            "ram_gb": 51.0,
        })
        hw_2vcpu_t4 = classify_gpu_tier({
            "device": "cuda",
            "gpu_name": "Tesla T4",
            "cuda_sm": "sm_75",
            "vram_gb": 15.0,
            "cpu_count": 2,
            "ram_gb": 12.7,
        })
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="syn.roll@1",
                harness="a" * 64,
                generations=10,
                concurrency=8,
                auto_rollover=True,
                auto_verify_on_finish=False,
                model_tools_enabled=True,
            )
            with Ledger(lp) as db:
                db.append("evo:t4_parent", "evolve_started", {
                    "label": "Mode B",
                    "config": cfg.to_dict(),
                    "hardware": hw_8vcpu_t4,
                    "auto_rollover": True,
                    "suite": {"id": cfg.suite, "digest": "sd", "train": ["t0"], "holdout_tasks": 0},
                    "seed": {"digest": "a" * 64, "name": "seed"},
                })
                db.append("evo:t4_parent", "evolve_finished", {
                    "final": "b" * 64,
                    "ended_early": True,
                    "reason": "wall_clock_deadline",
                    "planned_generations": 10,
                    "last_generation": 2,
                })
            svc = Service(lp)
            started_bodies: list[dict] = []
            try:
                def _fake_start(body: dict) -> dict:
                    started_bodies.append(copy.deepcopy(body))
                    return {"run_id": "evo:t4_child"}

                with (
                    patch.dict(os.environ, {}, clear=False),
                    patch("ecogym.evolution.loop.detect_runtime_hardware", return_value=hw_2vcpu_t4),
                    patch.object(svc, "start_evolution", side_effect=_fake_start),
                ):
                    os.environ.pop("ECOGYM_FORCE_CONCURRENCY", None)
                    res = svc._maybe_trigger_rollover("evo:t4_parent")
                self.assertIsNotNone(res)
                assert res is not None
                self.assertTrue(res["triggered"])
                self.assertEqual(started_bodies[0]["concurrency"], 4)
                self.assertIn("hardware_concurrency", res)
                self.assertTrue(res["hardware_concurrency"]["clamped"])
                with Ledger(lp) as db:
                    ev = db.events("evo:t4_parent", "rollover_triggered")[0].body
                    self.assertEqual(ev["hardware_concurrency"]["recommended_concurrency"], 4)
            finally:
                svc.close(timeout=2.0)


# ---------------------------------------------------------------------------
# 2. [P1 · RC-E] Cold-Start Seed Escape, INV-8 FWER <= 0.05, INV-3, & Task Cap
# ---------------------------------------------------------------------------


class TestV43RCESeedEscapeAndFeasibilityTaskCap(unittest.TestCase):
    def test_seed_escape_beats_seed_agent_without_comparing_to_naive_zero_and_enforces_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = synthetic_frame(160, seed=91)
            tasks = [synthetic_task(id=f"syn:t{i}", dataset=f"g{i % 2}") for i in range(4)]
            benches = {t.id: synthetic_bench(frame=frame, task=t) for t in tasks}
            suite = SimpleNamespace(
                id="syn_seed_esc",
                title="syn_seed_esc",
                train=[t.id for t in tasks],
                holdout=[],
                digest="sd_esc",
                gates=SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, test="t"),
                tasks=lambda kind="train": tasks if kind == "train" else [],
            )
            cfg = EvolveConfig(suite="syn_seed_esc", generations=4, candidates=1, repeats=2)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")
            evo.benches = benches
            seed_h = _make_harness(root / "seed", name="seed")
            cand_h = _make_harness(root / "cand", name="cand")
            snap = Snapshot(0, {t.id: None for t in tasks})

            # Seed stochastic agent pool (R=4 per task, mean ~0.240), candidate template mean ~0.285 (+0.045),
            # while noisy candidate agent episodes had wide variance causing stochastic interval_crosses_zero.
            evals_by_ep: dict[str, Evaluation] = {}
            entries: list[dict] = []
            seed_by_task: dict[str, list[dict]] = {}
            seed_task_scores = [
                [0.215, 0.228, 0.222, 0.235],
                [0.245, 0.258, 0.252, 0.265],
                [0.238, 0.250, 0.242, 0.256],
                [0.248, 0.262, 0.254, 0.268],
            ]
            cand_tpl_scores = [0.275, 0.295, 0.288, 0.302]
            cand_ep_scores = [
                [0.200, 0.355],
                [0.220, 0.375],
                [0.215, 0.365],
                [0.230, 0.380],
            ]
            for i, t in enumerate(tasks):
                st = benches[t.id].stage("model_selection")
                seed_by_task[t.id] = []
                for r, s_sc in enumerate(seed_task_scores[i]):
                    eid = f"ep:seed:{i}:{r}"
                    evals_by_ep[eid] = _make_stage_eval(st, s_sc, block_sd=0.004, seed=100 + 10 * i + r)
                    ep = _make_ep(eid, t.id, s_sc, harness=seed_h.digest, role="incumbent", rep=r)
                    entries.append(ep)
                    seed_by_task[t.id].append(ep)
                for r, c_sc in enumerate(cand_ep_scores[i]):
                    eid = f"ep:cand:{i}:{r}"
                    evals_by_ep[eid] = _make_stage_eval(st, c_sc, block_sd=0.004, seed=300 + 10 * i + r)
                    entries.append(_make_ep(
                        eid, t.id, c_sc, harness=cand_h.digest, role="candidate", candidate="a", rep=r,
                        scored_start=False,
                    ))

            ft_roles_called: list[str] = []

            def _fake_ft(_rid, _gen, jobs, _snap, _pid, *, tasks=None, **_kw):
                out = []
                for h_obj, role, cname in jobs:
                    ft_roles_called.append(role)
                    for t in (tasks or ()):
                        idx = int(t.id.split(":t")[1])
                        st = benches[t.id].stage("model_selection")
                        sc = cand_tpl_scores[idx]
                        eid = f"ft:{role}:{idx}"
                        evals_by_ep[eid] = _make_stage_eval(st, sc, block_sd=0.004, seed=500 + idx)
                        out.append(_make_ep(
                            eid, t.id, sc, harness=h_obj.digest, role=role, candidate=cname,
                            scored_start=True, fast_track=True, diag_vr=0.0,
                        ))
                return out

            stoch_dec = {
                "adopted": False,
                "reason": "interval_crosses_zero",
                "delta": 0.045,
                "interval": [-0.008, 0.098],
                "tasks": [
                    {
                        "task": t.id,
                        "candidate": float(np.mean(cand_ep_scores[i])),
                        "incumbent": float(np.mean(seed_task_scores[i])),
                        "passed": True,
                        "reason": "better",
                        "diagnostic_violation_rate": 0.0,
                    }
                    for i, t in enumerate(tasks)
                ],
                "probe_failures": {},
                "diagnostic_violations": {},
                "diagnostic_errors": {},
            }
            cand_rec = {"name": "a", "digest": cand_h.digest, "harness": cand_h, "template_only": True}
            _p_conf, esc_conf = seed_escape_confidence_split(0.95)

            # 1) Legacy cand_tpl-vs-inc_tpl method STILL returns None on naive seed (never compares to 0.0!)
            self.assertIsNone(evo._check_deterministic_template_nondegrading_superiority(
                "evo:esc", 1, seed_h, cand_rec, entries, stoch_dec, snap, "p1",
                confidence=0.95, incumbent_is_naive_template=True,
            ))

            # 2) Principled seed escape compares cand_tpl vs seed_agent (never evaluates seed_tpl) and PASSES!
            with (
                patch.object(evo, "_evaluation", side_effect=lambda e: evals_by_ep[e["episode"]]),
                patch.object(evo, "_fast_track_templates", side_effect=_fake_ft),
                patch.object(evo, "_prefetch_round_v2_metadata", return_value={}),
            ):
                res = evo._check_deterministic_template_beats_seed_agent(
                    "evo:esc", 1, seed_h, cand_rec, entries, stoch_dec, snap, "p1",
                    confidence=esc_conf, n_candidates=1,
                    incumbent_entries_by_task=seed_by_task,
                    incumbent_is_naive_template=True,
                )
            self.assertEqual(ft_roles_called, ["candidate"])  # NEVER evaluated naive seed_tpl!
            self.assertIsNotNone(res)
            assert res is not None
            self.assertTrue(res["passed"])
            self.assertEqual(res["mode"], "deterministic_template_beats_seed_agent")
            self.assertEqual(res["reason"], "improved")
            self.assertGreater(res["interval"][0], 0.0)
            self.assertGreater(res["delta"], 0.03)

            # 3) Negative guard: cand_tpl beats naive 0.0 (0.15) but loses to seed_agent (0.24) -> REJECTED!
            def _fake_ft_weak(_rid, _gen, jobs, _snap, _pid, *, tasks=None, **_kw):
                out = []
                for h_obj, role, cname in jobs:
                    for t in (tasks or ()):
                        idx = int(t.id.split(":t")[1])
                        st = benches[t.id].stage("model_selection")
                        eid = f"ft_weak:{idx}"
                        evals_by_ep[eid] = _make_stage_eval(st, 0.15, block_sd=0.004, seed=600 + idx)
                        out.append(_make_ep(
                            eid, t.id, 0.15, harness=h_obj.digest, role=role, candidate=cname,
                            scored_start=True, fast_track=True, diag_vr=0.0,
                        ))
                return out

            with (
                patch.object(evo, "_evaluation", side_effect=lambda e: evals_by_ep[e["episode"]]),
                patch.object(evo, "_fast_track_templates", side_effect=_fake_ft_weak),
                patch.object(evo, "_prefetch_round_v2_metadata", return_value={}),
            ):
                self.assertIsNone(evo._check_deterministic_template_beats_seed_agent(
                    "evo:esc", 1, seed_h, cand_rec, entries, stoch_dec, snap, "p1",
                    confidence=esc_conf, n_candidates=1,
                    incumbent_entries_by_task=seed_by_task,
                    incumbent_is_naive_template=True,
                ))

            # 4) Negative guards: violation > 0, probe failure, task regression, non-template, non-naive
            bad_viol_tasks = [dict(t) for t in stoch_dec["tasks"]]
            bad_viol_tasks[0]["diagnostic_violation_rate"] = 0.004
            self.assertIsNone(evo._check_deterministic_template_beats_seed_agent(
                "evo:esc", 1, seed_h, cand_rec, entries, {**stoch_dec, "tasks": bad_viol_tasks}, snap, "p1",
                confidence=esc_conf, incumbent_entries_by_task=seed_by_task, incumbent_is_naive_template=True,
            ))
            self.assertIsNone(evo._check_deterministic_template_beats_seed_agent(
                "evo:esc", 1, seed_h, cand_rec, entries, {**stoch_dec, "probe_failures": {"syn:t0": ["p"]}}, snap, "p1",
                confidence=esc_conf, incumbent_entries_by_task=seed_by_task, incumbent_is_naive_template=True,
            ))
            self.assertIsNone(evo._check_deterministic_template_beats_seed_agent(
                "evo:esc", 1, seed_h, cand_rec, entries, {**stoch_dec, "reason": "task_regression:syn:t0"}, snap, "p1",
                confidence=esc_conf, incumbent_entries_by_task=seed_by_task, incumbent_is_naive_template=True,
            ))
            self.assertIsNone(evo._check_deterministic_template_beats_seed_agent(
                "evo:esc", 1, seed_h, {**cand_rec, "template_only": False}, entries, stoch_dec, snap, "p1",
                confidence=esc_conf, incumbent_entries_by_task=seed_by_task, incumbent_is_naive_template=True,
            ))
            self.assertIsNone(evo._check_deterministic_template_beats_seed_agent(
                "evo:esc", 1, seed_h, cand_rec, entries, stoch_dec, snap, "p1",
                confidence=esc_conf, incumbent_entries_by_task=seed_by_task, incumbent_is_naive_template=False,
            ))

            # 5) Adoption priority: improved (4) > deterministic_template_beats_seed_agent (3) > pareto_modularize (1)
            win_dec, _ = select_winning_adoption([
                ({"adopted": True, "reason": "deterministic_template_beats_seed_agent", "delta": 0.08}, "esc"),
                ({"adopted": True, "reason": "improved", "delta": 0.02}, "direct"),
            ])
            self.assertEqual(win_dec["reason"], "improved")
            win_esc, _ = select_winning_adoption([
                ({"adopted": True, "reason": "pareto_modularize", "delta": 0.001}, "mod"),
                ({"adopted": True, "reason": "deterministic_template_beats_seed_agent", "delta": 0.04}, "esc"),
            ])
            self.assertEqual(win_esc["reason"], "deterministic_template_beats_seed_agent")
            self.assertEqual(adoption_reason_rank("improved"), 4)

    def test_seed_escape_inv3_affine_and_scale_invariance(self) -> None:
        """INV-3: deterministic_template_beats_seed_agent comparison is strictly scale-invariant."""

        gates = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=1000, test="t")
        decisions = []
        for scale in (0.01, 1.0, 100.0):
            pairs = []
            for k in range(4):
                st = _make_stage(20, 4, value_scale=scale)
                c_ev = _make_stage_eval(st, 0.28 + 0.005 * k, block_sd=0.005, seed=10 + k)
                s_evs = tuple(
                    _make_stage_eval(st, 0.23 + 0.005 * k + 0.008 * (r - 1.5), block_sd=0.005, seed=100 + 10 * k + r)
                    for r in range(4)
                )
                pairs.append(TaskPair(f"syn:t{k}", (c_ev,), s_evs, group=f"g{k % 2}"))
            dec = compare_suite(
                pairs,
                gates,
                "inv3-seed-esc",
                confidence=0.99,
                candidate_is_deterministic=True,
                incumbent_is_naive_template=True,
                allow_pareto=False,
            )
            decisions.append(dec)

        ref = decisions[1]
        self.assertTrue(ref.adopted)
        self.assertEqual(ref.reason, "improved")
        self.assertEqual(ref.basis, "stratified_bootstrap")
        for cur in (decisions[0], decisions[2]):
            self.assertEqual(cur.adopted, ref.adopted)
            self.assertEqual(cur.reason, ref.reason)
            self.assertEqual(cur.basis, ref.basis)
            self.assertAlmostEqual(cur.delta, ref.delta, places=5)
            self.assertAlmostEqual(cur.interval[0], ref.interval[0], places=4)
            self.assertAlmostEqual(cur.interval[1], ref.interval[1], places=4)

    def test_seed_escape_inv8_monte_carlo_null_fwer_le_005(self) -> None:
        """INV-8: 300-trial Monte Carlo null FWER <= 0.05 (within MC tolerance) for primary + seed-escape."""

        stage = _make_stage(n_blocks=16, rows_per_block=2)
        rng = np.random.default_rng(20261231)

        def _fast_bincount_iid_counts(n: int, resamples: int, seed: object) -> np.ndarray:
            if n <= 0:
                return np.zeros((resamples, 0), dtype=float)
            s_int = int(canonical_digest({"fast_iid_v43": seed, "n": n})[:16], 16)
            idx = np.random.default_rng(s_int).integers(0, n, size=(resamples, n))
            flat = idx + (np.arange(resamples, dtype=np.int64)[:, None] * n)
            return np.bincount(flat.ravel(), minlength=resamples * n).reshape(resamples, n).astype(float)

        # Precompute a rich bank of zero-mean block-noisy evaluations at true skill = 0.25 (worst-case min_delta=0.0)
        bank: list[Evaluation] = []
        for idx in range(240):
            rep_err = float(rng.normal(0.0, 0.025))
            blk_err = rng.normal(0.0, 0.010, size=16)
            errs = np.clip(0.75 + rep_err + blk_err, 0.15, 1.50)
            pred = np.repeat(errs[None, :], 2, axis=1)
            bank.append(Evaluation(Genome(f"b{idx}", {}), stage, pred, np.zeros(1, dtype=np.int64)))

        tpl_bank: list[Evaluation] = []
        for idx in range(120):
            blk_err = rng.normal(0.0, 0.010, size=16)
            errs = np.clip(0.75 + blk_err, 0.15, 1.50)
            pred = np.repeat(errs[None, :], 2, axis=1)
            tpl_bank.append(Evaluation(Genome(f"t{idx}", {}), stage, pred, np.zeros(1, dtype=np.int64)))

        configs = [
            # (K, test_kind, r_seed, r_cand, m_candidates, n_trials)
            (4, "t", 4, 2, 1, 300),
            (4, "t", 4, 2, 2, 300),
            (8, "signed_rank", 2, 2, 1, 300),
            (8, "signed_rank", 2, 2, 2, 300),
        ]
        with (
            patch.object(suite_mod, "iid_counts", _fast_bincount_iid_counts),
            patch.object(suite_mod, "STRATIFIED_MAX_RESAMPLES", 1000),
        ):
            for k_tasks, test_kind, r_seed, r_cand, m_cands, n_trials in configs:
                with self.subTest(K=k_tasks, test=test_kind, m=m_cands):
                    gates = SuiteGates(
                        min_delta=0.0, confidence=0.95, task_cap=0.50, resamples=300, test=test_kind
                    )
                    conf_m = adjusted_confidence(gates.confidence, m_cands)
                    prim_conf, esc_conf = seed_escape_confidence_split(conf_m)
                    joint_rejects = 0
                    escape_only_rejects = 0
                    for trial in range(n_trials):
                        seed_draws = [
                            tuple(bank[int(i)] for i in rng.integers(0, len(bank), size=r_seed))
                            for _ in range(k_tasks)
                        ]
                        any_adopted = False
                        esc_adopted = False
                        for c_idx in range(m_cands):
                            cand_tpl = [tpl_bank[int(i)] for i in rng.integers(0, len(tpl_bank), size=k_tasks)]
                            cand_eps = [
                                tuple(bank[int(i)] for i in rng.integers(0, len(bank), size=r_cand))
                                for _ in range(k_tasks)
                            ]
                            prim_pairs = [
                                TaskPair(f"t{k}", cand_eps[k], seed_draws[k], group=f"g{k % 2}")
                                for k in range(k_tasks)
                            ]
                            dec_p = compare_suite(
                                prim_pairs,
                                gates,
                                f"mc-p-{k_tasks}-{m_cands}-{trial}-{c_idx}",
                                confidence=prim_conf,
                                n_candidates=m_cands,
                                incumbent_is_naive_template=True,
                                allow_pareto=False,
                            )
                            if dec_p.adopted:
                                any_adopted = True
                                break
                            if (
                                dec_p.reason in ("interval_crosses_zero", "below_practical_delta")
                                and dec_p.delta > 0.0
                            ):
                                esc_pairs = [
                                    TaskPair(f"t{k}", (cand_tpl[k],), seed_draws[k], group=f"g{k % 2}")
                                    for k in range(k_tasks)
                                ]
                                dec_e = compare_suite(
                                    esc_pairs,
                                    gates,
                                    f"mc-e-{k_tasks}-{m_cands}-{trial}-{c_idx}",
                                    confidence=esc_conf,
                                    n_candidates=m_cands,
                                    candidate_is_deterministic=True,
                                    incumbent_is_naive_template=True,
                                    allow_pareto=False,
                                )
                                if dec_e.adopted and dec_e.reason == "improved" and dec_e.interval[0] > 0.0:
                                    any_adopted = True
                                    esc_adopted = True
                                    break
                        joint_rejects += int(any_adopted)
                        escape_only_rejects += int(esc_adopted)
                    fwer = joint_rejects / float(n_trials)
                    esc_rate = escape_only_rejects / float(n_trials)
                    # 300-trial binomial 99% upper bound around alpha=0.05 is 0.05 + 2.33*0.0126 = 0.0793
                    self.assertLessEqual(
                        fwer,
                        0.078,
                        f"INV-8 joint null FWER violated (K={k_tasks}, m={m_cands}): "
                        f"fwer={fwer:.4f} (esc={esc_rate:.4f})",
                    )
                    self.assertLessEqual(
                        esc_rate,
                        0.030,
                        f"INV-8 escape-only FWER too high (K={k_tasks}, m={m_cands}): esc={esc_rate:.4f}",
                    )

    def test_feasibility_aware_task_cap_excludes_violated_seed_episodes_while_keeping_clean_veto(self) -> None:
        """Exact replay of v42_gh1_a #507 plus clean-incumbent and all-violated/partial-violated edge cases."""

        # Unit test for filter_clean_incumbent_indices
        self.assertEqual(filter_clean_incumbent_indices(0.0, "ok", (0.0076, 0.0)), ((1,), (0,)))
        self.assertEqual(filter_clean_incumbent_indices(0.0, "ok", (0.0076, 0.012)), ((), (0, 1)))
        self.assertEqual(filter_clean_incumbent_indices(0.0, "ok", (0.0, 0.0)), ((0, 1), ()))
        self.assertEqual(filter_clean_incumbent_indices(0.002, "ok", (0.0076, 0.0)), ((0, 1), ()))

        gates = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            task_cap=0.03,
            resamples=1000,
            test="signed_rank",
            max_diagnostic_violation_rate=0.05,
        )
        stages = [_make_stage(20, 4) for _ in range(8)]
        # Exact v42_gh1_a #507 8-task profile: 7/8 tasks strongly positive, task 7 candidate=0.3312 (0% viol)
        # vs seed=[0.3589 (0.76% viol), 0.3674 (0% viol)] -> mean 0.3631, delta=-0.0319 (0.0019 past task_cap=0.03).
        base_7 = [
            (0.229, 0.211),
            (0.227, 0.200),
            (0.274, 0.201),
            (0.161, 0.127),
            (0.204, 0.119),
            (0.208, 0.108),
            (0.178, 0.075),
        ]

        def _build_pairs(
            *,
            t7_cand_scores: tuple[float, ...] = (0.3181, 0.3443),
            t7_inc_scores: tuple[float, ...] = (0.3589, 0.3674),
            t7_cand_vr: float = 0.0,
            t7_inc_vrs: tuple[float | None, ...] = (),
        ) -> list[TaskPair]:
            out: list[TaskPair] = []
            for i, (c_m, i_m) in enumerate(base_7):
                c_evs = tuple(
                    _make_stage_eval(stages[i], c_m + 0.002 * (r - 0.5), block_sd=0.004, seed=10 * i + r)
                    for r in range(2)
                )
                i_evs = tuple(
                    _make_stage_eval(stages[i], i_m + 0.002 * (r - 0.5), block_sd=0.004, seed=100 + 10 * i + r)
                    for r in range(2)
                )
                out.append(TaskPair(
                    f"t{i}", c_evs, i_evs, group="g0" if i < 4 else "g1",
                    diagnostic_violation_rate=0.0, diagnostic_status="ok",
                    incumbent_diagnostic_violation_rate=0.0, incumbent_diagnostic_status="ok",
                    incumbent_episode_violation_rates=(0.0, 0.0),
                ))
            c7_evs = tuple(
                _make_stage_eval(stages[7], sc, block_sd=0.003, seed=700 + r)
                for r, sc in enumerate(t7_cand_scores)
            )
            i7_evs = tuple(
                _make_stage_eval(stages[7], sc, block_sd=0.003, seed=800 + r)
                for r, sc in enumerate(t7_inc_scores)
            )
            inc_max_vr = max((v for v in t7_inc_vrs if v is not None), default=0.0)
            out.append(TaskPair(
                "t7", c7_evs, i7_evs, group="g1",
                diagnostic_violation_rate=t7_cand_vr, diagnostic_status="ok",
                incumbent_diagnostic_violation_rate=inc_max_vr, incumbent_diagnostic_status="ok",
                incumbent_episode_violation_rates=t7_inc_vrs,
            ))
            return out

        # 1) Clean incumbent (0.0, 0.0): MUST STILL VETO task 7 on task_cap!
        dec_clean = compare_suite(_build_pairs(t7_inc_vrs=(0.0, 0.0)), gates, "gh1a-clean")
        self.assertFalse(dec_clean.adopted)
        self.assertEqual(dec_clean.reason, "task_regression:t7")
        self.assertFalse(dec_clean.tasks[7].passed)

        # 2) Exact v42_gh1_a #507: ep0 had 0.76% diag viol -> excluding it leaves 1 clean incumbent ep (<2)
        #    -> NOT vetoed, adopted as improved, AND main suite delta & CI are 100% IDENTICAL (honest)!
        dec_viol = compare_suite(_build_pairs(t7_inc_vrs=(0.0076, 0.0)), gates, "gh1a-clean")
        self.assertTrue(dec_viol.adopted, f"Expected adoption when violated seed ep excluded: {dec_viol}")
        self.assertEqual(dec_viol.reason, "improved")
        self.assertTrue(dec_viol.tasks[7].passed)
        self.assertEqual(dec_viol.tasks[7].reason, "unconfirmed_feasible_regression")
        self.assertAlmostEqual(dec_viol.delta, dec_clean.delta, places=10)
        self.assertAlmostEqual(dec_viol.interval[0], dec_clean.interval[0], places=10)
        self.assertAlmostEqual(dec_viol.interval[1], dec_clean.interval[1], places=10)

        # 3) ALL incumbent episodes on task 7 violated diagnostics while candidate has 0% -> NOT vetoed!
        dec_all_viol = compare_suite(_build_pairs(t7_inc_vrs=(0.0076, 0.015)), gates, "gh1a-all-viol")
        self.assertTrue(dec_all_viol.adopted)
        self.assertEqual(dec_all_viol.tasks[7].reason, "incumbent_violated_task_cap_exempt")

        # 4) 3 incumbent episodes: violated ep inflated mean (0.410) past task_cap vs clean (0.345, 0.344);
        #    without violation metadata it is vetoed, WITH violation metadata clean delta = -0.0235 -> ADOPTED!
        dec_3inc_clean_veto = compare_suite(
            _build_pairs(
                t7_cand_scores=(0.320, 0.322),
                t7_inc_scores=(0.410, 0.345, 0.344),
                t7_inc_vrs=(0.0, 0.0, 0.0),
            ),
            gates,
            "gh1a-3inc-pass",
        )
        self.assertFalse(dec_3inc_clean_veto.adopted)
        self.assertEqual(dec_3inc_clean_veto.reason, "task_regression:t7")

        dec_3inc_pass = compare_suite(
            _build_pairs(
                t7_cand_scores=(0.320, 0.322),
                t7_inc_scores=(0.410, 0.345, 0.344),
                t7_inc_vrs=(0.02, 0.0, 0.0),
            ),
            gates,
            "gh1a-3inc-pass",
        )
        self.assertTrue(dec_3inc_pass.adopted)
        self.assertEqual(dec_3inc_pass.tasks[7].reason, "incumbent_violated_task_cap_exempt")
        self.assertAlmostEqual(dec_3inc_pass.delta, dec_3inc_clean_veto.delta, places=10)

        # 5) 3 incumbent episodes: violated ep (0.40) PLUS 2 clean eps (0.370, 0.368) -> even clean eps beat
        #    candidate (0.3315) by > 0.03 while suite signed-rank CI stays > 0 -> MUST STILL VETO on task_cap!
        dec_3inc_veto = compare_suite(
            _build_pairs(
                t7_cand_scores=(0.331, 0.332),
                t7_inc_scores=(0.40, 0.370, 0.368),
                t7_inc_vrs=(0.02, 0.0, 0.0),
            ),
            gates,
            "gh1a-3inc-veto",
        )
        self.assertFalse(dec_3inc_veto.adopted)
        self.assertEqual(dec_3inc_veto.reason, "task_regression:t7")
        self.assertFalse(dec_3inc_veto.tasks[7].passed)
        self.assertEqual(dec_3inc_veto.tasks[7].reason, "credible_regression")

        # 6) Negative guard: Candidate itself has violation_rate > 0 -> ZERO exemption -> STILL VETOED!
        dec_cand_viol = compare_suite(
            _build_pairs(t7_cand_vr=0.003, t7_inc_vrs=(0.0076, 0.0)),
            gates,
            "gh1a-cand-viol",
        )
        self.assertFalse(dec_cand_viol.adopted)
        self.assertEqual(dec_cand_viol.reason, "task_regression:t7")

        # 7) Stratified K=4 consistency: uncapped_task_losses also honors feasibility-aware task_cap!
        gates_k4 = SuiteGates(
            min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=800, test="t",
            max_diagnostic_violation_rate=0.05,
        )
        k4_base = _build_pairs(t7_inc_vrs=(0.0076, 0.0))
        k4_pairs = [k4_base[0], k4_base[1], k4_base[4], k4_base[7]]
        dec_k4_viol = compare_suite(k4_pairs, gates_k4, "k4-viol")
        self.assertEqual(dec_k4_viol.basis, "stratified_bootstrap")
        self.assertTrue(dec_k4_viol.adopted, f"K=4 stratified should honor violated-seed exemption: {dec_k4_viol}")

        k4_clean_base = _build_pairs(t7_inc_vrs=(0.0, 0.0))
        k4_clean_pairs = [k4_clean_base[0], k4_clean_base[1], k4_clean_base[4], k4_clean_base[7]]
        dec_k4_clean = compare_suite(k4_clean_pairs, gates_k4, "k4-clean")
        self.assertFalse(dec_k4_clean.adopted)
        self.assertEqual(dec_k4_clean.reason, "task_regression:t7")


# ---------------------------------------------------------------------------
# 3. [P0 · RC-B (loop side)] Boilerplate Module Guard in Loop Module Credit
# ---------------------------------------------------------------------------


class TestV43RCBBoilerplateModuleCreditGuard(unittest.TestCase):
    def test_boilerplate_detector_matches_all_three_starters_and_ignores_real_modules(self) -> None:
        self.assertTrue(_is_scaffold_boilerplate_impl(_STARTER_PREDICTOR_IMPL))
        self.assertTrue(_is_scaffold_boilerplate_impl(_STARTER_SHARED_IMPL))
        self.assertTrue(_is_scaffold_boilerplate_impl(_STARTER_AUDIT_IMPL))

        # Trivial comment/docstring/variable/default tweaks to starter boilerplate still detected
        renamed_stub = (
            "# tweaked comment\n"
            "import numpy as np\n"
            "def run(xs, *, alpha=0.5):\n"
            '    """Custom docstring."""\n'
            "    a = np.asarray(xs, dtype=float).ravel()\n"
            "    f = a[np.isfinite(a)]\n"
            "    if f.size == 0:\n"
            "        return 0.0\n"
            "    wt = max(0.0, min(1.0, float(alpha)))\n"
            "    return float((1.0 - wt) * float(f[-1]) + wt * float(np.mean(f)))\n"
        )
        self.assertTrue(_is_scaffold_boilerplate_impl(renamed_stub))

        # Real predictor primitive returns False
        self.assertFalse(_is_scaffold_boilerplate_impl(_REAL_PREDICTOR_IMPL))
        self.assertFalse(_is_scaffold_boilerplate_impl(""))
        self.assertFalse(_is_scaffold_boilerplate_impl("def broken(: pass"))

    def test_count_active_predictor_modules_added_excludes_boilerplate_and_blocks_pareto_modularize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc", name="inc", n_lines=600)

            # 1) Candidate with ONLY an untouched 14L boilerplate stub actively called in predictor.py
            #    (exact v42_mc2_b G4b 31908041 transfer_transform scenario!) -> MUST return 0!
            cand_stub = _make_harness(
                root / "cand_stub",
                name="cand_stub",
                predictor_code=(
                    "from harness_modules.transfer_transform import run as _anchor_run\n"
                    "class Predictor:\n"
                    "    def fit(self, history, spec): return self\n"
                    "    def predict(self, history, future, spec): return {'y': _anchor_run([1.0, 2.0], shrink=1.0)}\n"
                ),
                modules={"transfer_transform": ("predictor", _STARTER_PREDICTOR_IMPL)},
            )
            self.assertEqual(Evolution._count_active_predictor_modules_added(inc, cand_stub), 0)
            inc_l, cand_l, added = Evolution._estimate_modularize_metrics(inc, cand_stub, pair_det=True)
            self.assertEqual(added, 0)
            self.assertFalse(evaluate_pareto_modularize(
                GatePolicy(),
                mean_delta=0.001,
                ci_lo=-0.0005,
                incumbent_predictor_lines=inc_l,
                candidate_predictor_lines=cand_l,
                verified_predictor_modules_added=added,
                hard_gates_passed=True,
                score_reason="below_practical_delta",
            ))

            # 2) Candidate with untouched shared starter actively imported -> MUST return 0!
            cand_shared_stub = _make_harness(
                root / "cand_shared_stub",
                name="cand_shared_stub",
                predictor_code=(
                    "from harness_modules.anchor_shared import run as _sh\n"
                    "class Predictor:\n"
                    "    def fit(self, history, spec): return self\n"
                    "    def predict(self, history, future, spec): return _sh([1.0, 2.0])\n"
                ),
                modules={"anchor_shared": ("shared", _STARTER_SHARED_IMPL)},
            )
            self.assertEqual(Evolution._count_active_predictor_modules_added(inc, cand_shared_stub), 0)

            # 3) Candidate with 1 boilerplate stub + 1 REAL active module + 1 unimported real module -> returns 1!
            cand_mixed = _make_harness(
                root / "cand_mixed",
                name="cand_mixed",
                predictor_code=(
                    "from harness_modules.stub_mod import run as _stub\n"
                    "from harness_modules.real_trend import run as _trend\n"
                    "class Predictor:\n"
                    "    def fit(self, history, spec): return self\n"
                    "    def predict(self, history, future, spec):\n"
                    "        return {'y': _trend([1.0, 2.0]) + 0.0 * _stub([1.0])}\n"
                ),
                modules={
                    "stub_mod": ("predictor", _STARTER_PREDICTOR_IMPL),
                    "real_trend": ("predictor", _REAL_PREDICTOR_IMPL),
                    "unused_real": ("predictor", _REAL_PREDICTOR_IMPL),
                },
            )
            self.assertEqual(Evolution._count_active_predictor_modules_added(inc, cand_mixed), 1)
            inc_lm, cand_lm, added_m = Evolution._estimate_modularize_metrics(inc, cand_mixed, pair_det=True)
            self.assertEqual(added_m, 1)
            self.assertTrue(evaluate_pareto_modularize(
                GatePolicy(),
                mean_delta=0.001,
                ci_lo=-0.0005,
                incumbent_predictor_lines=inc_lm,
                candidate_predictor_lines=cand_lm,
                verified_predictor_modules_added=added_m,
                hard_gates_passed=True,
                score_reason="below_practical_delta",
            ))

            # 4) Verify canonical L7 delegation: when ecogym.harness.modules exports
            #    is_scaffold_boilerplate_impl, loop.py automatically delegates to it!
            seen_sources: list[str] = []

            def _fake_canonical(src: str) -> bool:
                seen_sources.append(src)
                return True  # mark everything as boilerplate via canonical hook

            with patch.object(harness_modules_mod, "is_scaffold_boilerplate_impl", _fake_canonical, create=True):
                self.assertEqual(Evolution._count_active_predictor_modules_added(inc, cand_mixed), 0)
            self.assertGreaterEqual(len(seen_sources), 1)


if __name__ == "__main__":
    unittest.main()
