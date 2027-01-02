"""The outer loop: evolve an agent harness on a suite's training tasks.

Round 0 runs the starting harness on every training task (``repeats``
episodes each). Every later round:

1. an evolver session reviews the evidence of all earlier rounds and writes
   up to ``candidates`` candidate harnesses (``ecogym.evolution.evolver``);
   one that behaves like the incumbent or like a candidate compared before
   (``behavior_digest``) is not run;
2. every valid candidate and the incumbent run ``repeats`` episodes on every
   training task with the same budget, queued task by task so no version
   starts later than another, and with the same expert guidance: what the
   ledger held when the round started;
3. each candidate is compared with the incumbent's episodes from the same
   round under the suite's gates (``ecogym.evaluation.suite``), with
   the suite interval Bonferroni-adjusted for the number of candidates;
4. the passing candidate with the largest gain becomes the incumbent;
5. optionally (``check_adoptions``, off by default since 0.4.0), after an
   adoption, the programs of the new incumbent and of the version it replaced
   are judged again on the training tasks' sealed validation period
   (``verify.check_adoptions``): a run adopts small gains chosen on one hidden
   period, and this says how much of each holds on a period nobody saw.
   People read it; the evolver never does.

An episode whose agent never got a model reply is retried (``retries``) and
otherwise left out: service failures are not harness effects. Before a retry
the loop sends the model one test request (``ServiceGate``): when that gets no
answer either, the service is down, no session starts until it answers again
(for up to ``outage_minutes``), and the episode the outage cut short runs
again without using up its retries. When the test request is answered but the
episode still ended ``infra_failed`` (an unstable provider failing many calls),
it also runs again without using up its retries, up to ``SERVICE_RERUNS``
times. A candidate missing usable episodes on
any training task is not adopted that round. An evolver session that got no
reply, or that failed model calls kept from working for more than
``STALL_SHARE`` of its time (the builder's: generation 1's research session
has its own) while it left no candidate to compare, is reviewed
once more, after the outage; a second such session, or an outage longer than
``outage_minutes``, stops the run (``ServiceDown``, resumable, and resumed by
the service itself with ``auto_resume``): its generation runs again rather
than being spent on the outage. Failures of this machine instead (an agent
that never reached the gateway, ``AgentCrashed``) are not waited out: an
episode that fails so is retried within ``retries``, an evolver session is
reviewed once more, and a round none of whose episodes ran, or an evolver that
failed twice, stops the run (``HostFailure``, resumable by hand only). A
research session that fails so leaves the builder without its findings.
Failed candidates stay in the record; later evolvers read them in
``archive.md``. All loop state is recomputed from the ledger at every round,
so ``Evolution.run`` continues an interrupted run after its last finished
round. Each round's plan (``round_planned``: candidates, incumbent, expert
guidance and the identity of the data, code and runtime) is recorded before
its episodes run, so a resumed round keeps its candidates and reuses its
verified episodes; when the data, code or runtime changed meanwhile, the same
candidates run again, every episode, under a new plan that names the one it
replaces. ``round_started`` names the process that runs it (``owner``), so
another process can tell a live run from a dead one (``stale``). A stopped
run can be ended where it is (``finish_run``), so its result can be verified.
Holdout tasks and sealed stages are touched only by
``ecogym.evolution.verify``.
"""

from __future__ import annotations

import ast
import collections
import contextlib
import gzip
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from .. import __version__
from ..episodes import expert, providers
from ..episodes.agent import AgentCrashed, Cancelled, session_telemetry_dict
from ..episodes.gateway import GatewayTimeouts, effective_dispatch_concurrency
from ..episodes.governor import configure_judge_limit, judge_governor
from ..episodes.history import fold_episode
from ..episodes.judge import (
    PRE_LOCAL_STAGE,
    Limits,
    Run,
    calibration_pre_stage,
    file_digest,
    judge_program,
    judge_protocol_for,
    judge_steady,
    load_predictions,
    reference_scores,
    report_of,
    save_predictions,
    score_usable,
)
from ..episodes.mcp import ToolError
from ..episodes.models import (
    ModelToolsContext,
    has_active_model_broker_sessions,
    model_tools_digest,
    parse_id_tuple,
    preflight_model_tools,
    resolve_model_python,
    scan_harness_model_tools,
    shutdown_model_broker,
    validate_model_tools_config,
)
from ..episodes.models.acquire import AcquiredResourceRegistry
from ..episodes.module_runner import run_schema_renaming_invariance_probe
from ..episodes.outcome import (
    classify_episode_outcome,
    episode_has_accepted_submission,
    is_provider_starved,
)
from ..episodes.providers import is_quota_exhausted_error
from ..episodes.runner import STALL_SHARE, WEAK_START_THRESHOLD, EpisodeConfig, run_episode
from ..episodes.sandbox import SandboxUnavailable, discover_runtime, ecogym_home, scratch_root
from ..episodes.tools import (
    DEFAULT_LOCAL_SELECTION,
    LOCAL_SELECTION_POLICIES,
    StartCache,
    instruction_warnings,
    submission_digest_of,
)
from ..episodes.tools import snapshot as snapshot_program
from ..episodes.trajectory import extract_submission
from ..episodes.workspace import LOCAL_STAGE, SCORED_STAGE
from ..evaluation.gates import (
    CALIBRATED_PROBE_FLOOR,
    CandidateValidityVerdict,
    GatePolicy,
    adoption_reason_rank,
    evaluate_candidate_gates,
    evaluate_pareto_modularize,
    extract_active_control_info,
    select_winning_adoption,
)
from ..evaluation.harness import Bench, Evaluation
from ..evaluation.suite import (
    PARETO_DELTA_SHARE,
    PARETO_MIN_DELTA,
    PARETO_TIE,
    PLATEAU_TASK_TOLERANCE,
    STRATIFIED_GROUP_TOL,
    STRATIFIED_MIN_WIN_SHARE,
    TaskPair,
    adjusted_confidence,
    compare_suite,
    evaluate_probe_gate,
    report_horizon_scores,
    signed_rank_critical,
    signed_rank_interval,
    t_quantile,
)
from ..harness import (
    EFFORTS,
    Harness,
    HarnessError,
    behavior_digest,
    content_files,
    diff,
    fork,
    normalize,
    resolve,
    store,
    term_problems,
)
from ..harness import modules as harness_modules_mod
from ..harness.modules import (
    load_modules_isolated_from_dir,
    modules_tree_digest,
    scan_predictor_module_usage,
)
from ..kernel import clock
from ..kernel.canonical import digest, finite_float, is_finite
from ..kernel.ledger import Ledger, LedgerConflict, RunWriterLease, writer_lease
from ..task.spec import TaskSpec
from ..task.suite import SuiteGates, signed_rank_reachable, suite_spec
from .ancestry import provenance_runs
from .beam import (
    COLD_START_NAIVE_LOCAL_SCORE,
    MAX_BEAM_WIDTH,
    allocate_beam_slots,
    assign_beam_branch_charters,
    extract_frontier,
    is_seed_only_frontier,
    render_beam_brief,
    select_top_k_frontier,
)
from .diff_policy import (
    changed_module_scopes,
    is_fast_track_template_only_changes,
    is_predictor_only_modules,
)
from .ensemble import version_diversity
from .evidence import related_runs
from .evolver import (
    MAX_SHARED_EVALS,
    MAX_SHARED_JUDGED,
    METHOD_RESEARCH_MODES,
    NAMES,
    PROMPT_BLOAT_CHARS,
    SIMILAR_EDITS,
    EvolverSettings,
    _effective_template_digest,
    _extract_reference_schema_for_invariance_probe,
    _forecast_digest,
    copy_tree,
    edit_lines,
    edit_overlap,
    evaluate_program_diagnostics,
    forbidden_terms,
    non_template_shell_digest,
    probe_failure_summary,
    run_evolver,
    run_program_counterfactual_probes,
    smoke_cache_key,
)
from .experience import audit_mechanism_coverage, build_attribution_records, curate_round_deltas
from .fold import (
    EVAL_SCALE_EPISODE,
    EVAL_SCALE_TEMPLATE,
    EVENT_KINDS,
    SCORED_STATUSES,
    finished_rounds,
    fold,
    round_discovery,
    round_eval_scale,
    round_research,
)
from .lifecycle import (
    OUTAGE_RERUNS,
    SERVICE_RERUNS,
    HostFailure,
    RunBusy,
    RunStopped,
    ServiceDown,
    ServiceGate,
    claim_resume,
    finish_run,
    model_key,
    owner,
    result_of,
    run_durations,
    run_models,
    spent_by,
    stale,
)
from .records import (
    build_zvp_compute_skip_entry,
    is_same_run_reuse,
    is_zvp_compute_skip,
    source_incumbent_episode_id,
)
from .relay import (
    DEFAULT_TASK_CAP,
    MAJORITY_CATASTROPHIC_LOSS_CAP_MULT,
    _hodges_lehmann,
    build_relay_stage_checkpoint,
    effective_relay_batch,
    effective_relay_candidates,
    effective_relay_finalists,
    effective_relay_stages,
    effective_stage_minutes,
    extract_relay_stage_checkpoints,
    is_prose_or_memory_only_candidate,
    pick_stage_elites,
    pick_stage_leader,
    rank_stage_candidates,
    render_relay_brief,
    restore_relay_checkpoint_state,
    select_finalists,
    select_local_finalists,
    select_stage_tasks,
    shrink_stochastic_lane_delta,
)

PATCH_LIMIT = 60_000  # characters of unified diff kept per candidate in the ledger
PUBLIC_REFERENCE_SECONDS = 120.0  # shared by all tasks in this optional development diagnostic
# shared across all fixed replays in one round, split evenly between them. Scoring a program on model_selection
# takes 49 s at the median and 85 s at the 90th percentile (400 scorings in the ledger, 2026-11-17); with one worker,
# 120 s gave each replay less than the median once three were pending. Most rounds need few replays (an episode that
# kept its template already scored it), and the budget is a cap, not a wait
TEMPLATE_ATTRIBUTION_SECONDS = 600.0
TEMPLATE_ATTRIBUTION_SECONDS_MODELS = 1200.0
EVOLVER_STALL_COMPENSATION_SHARE = 0.35
EVOLVER_STALL_COMPENSATION_MAX_SECONDS = 600.0
EVOLVER_EARLY_CRIPPLED_STALL_SHARE = 0.40
_MODEL_BROKER_REF_LOCK = threading.Lock()
_ACTIVE_MODEL_RUNS = 0
_RUNTIME_HW_LOCK = threading.Lock()
_RUNTIME_HW_CACHE: dict[str, dict[str, Any]] = {}
SEED_ESCAPE_PRIMARY_ALPHA_SHARE = 0.80  # ex-ante Bonferroni alpha split preserving INV-8 FWER <= 0.05
SEED_ESCAPE_FALLBACK_ALPHA_SHARE = 0.20

_SCAFFOLD_BOILERPLATE_TEMPLATES: tuple[str, ...] = (
    # scaffold_module: scope == "audit_rule"
    (
        "def run(summary, selection, files):\n"
        "    del selection, files\n"
        "    warnings = []\n"
        "    if isinstance(summary, dict):\n"
        "        cov = summary.get('coverage')\n"
        "        if isinstance(cov, (int, float)) and not isinstance(cov, bool) and float(cov) < 1.0:\n"
        "            warnings.append(f'incomplete local coverage: {float(cov):.2%}')\n"
        "    return warnings\n"
    ),
    # scaffold_module: scope in ("agent_tool", "shared")
    (
        "import numpy as np\n"
        "def run(values, *, shrink=0.25):\n"
        "    arr = np.asarray(values, dtype=float).ravel()\n"
        "    finite = arr[np.isfinite(arr)]\n"
        "    if finite.size == 0:\n"
        "        return {'n': 0, 'last': 0.0, 'mean': 0.0, 'anchored': 0.0}\n"
        "    w = max(0.0, min(1.0, float(shrink)))\n"
        "    last = float(finite[-1])\n"
        "    mean = float(np.mean(finite))\n"
        "    anchored = (1.0 - w) * last + w * mean\n"
        "    return {'n': int(finite.size), 'last': last, 'mean': mean, 'anchored': float(anchored)}\n"
    ),
    # scaffold_module: scope == "predictor"
    (
        "import numpy as np\n"
        "def run(values, *, shrink=0.25):\n"
        "    arr = np.asarray(values, dtype=float).ravel()\n"
        "    finite = arr[np.isfinite(arr)]\n"
        "    if finite.size == 0:\n"
        "        return 0.0\n"
        "    w = max(0.0, min(1.0, float(shrink)))\n"
        "    return float((1.0 - w) * float(finite[-1]) + w * float(np.mean(finite)))\n"
    ),
)

_BOILERPLATE_KEEP_NAMES: frozenset[str] = frozenset({
    "bool", "dict", "float", "int", "isinstance", "max", "min", "np", "numpy", "run",
})


def _normalize_boilerplate_ast(source_text: str) -> str | None:
    """Return an AST-normalized signature ignoring comments, docstrings, and local identifier renames."""

    if not isinstance(source_text, str) or not source_text.strip():
        return None
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return None

    def _strip_docstring(stmts: list[ast.stmt]) -> list[ast.stmt]:
        if (
            stmts
            and isinstance(stmts[0], ast.Expr)
            and isinstance(stmts[0].value, ast.Constant)
            and isinstance(stmts[0].value.value, str)
        ):
            return stmts[1:]
        return stmts

    tree.body = _strip_docstring(tree.body)
    np_aliases: set[str] = set()
    cleaned_body: list[ast.stmt] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            new_names = []
            for alias in stmt.names:
                if alias.name == "numpy":
                    np_aliases.add(alias.asname or alias.name)
                    new_names.append(ast.alias(name="numpy", asname="np"))
                else:
                    new_names.append(alias)
            stmt.names = new_names
        elif isinstance(stmt, ast.FunctionDef):
            stmt.body = _strip_docstring(stmt.body)
        cleaned_body.append(stmt)
    tree.body = cleaned_body

    local_map: dict[str, str] = {}

    def _map_local(name: str) -> str:
        if name in np_aliases:
            return "np"
        if name in _BOILERPLATE_KEEP_NAMES:
            return name
        if name not in local_map:
            local_map[name] = f"_v{len(local_map)}"
        return local_map[name]

    class _AlphaRenamer(ast.NodeTransformer):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
            for arg in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            ):
                arg.arg = _map_local(arg.arg)
            if node.args.vararg is not None:
                node.args.vararg.arg = _map_local(node.args.vararg.arg)
            if node.args.kwarg is not None:
                node.args.kwarg.arg = _map_local(node.args.kwarg.arg)
            # Normalize numeric default values on kwonly defaults (e.g. shrink=0.25 vs shrink=0.5)
            node.args.kw_defaults = [
                ast.Constant(value=0.0)
                if (isinstance(d, ast.Constant) and isinstance(d.value, (int, float)) and not isinstance(d.value, bool))
                else d
                for d in node.args.kw_defaults
            ]
            return self.generic_visit(node)

        def visit_Name(self, node: ast.Name) -> ast.AST:
            node.id = _map_local(node.id)
            return node

    norm = _AlphaRenamer().visit(tree)
    ast.fix_missing_locations(norm)
    return ast.dump(norm, include_attributes=False)


_SCAFFOLD_BOILERPLATE_SIGNATURES: frozenset[str] = frozenset(
    sig for tpl in _SCAFFOLD_BOILERPLATE_TEMPLATES if (sig := _normalize_boilerplate_ast(tpl)) is not None
)


def _is_scaffold_boilerplate_impl_fallback(source_text: str) -> bool:
    """Local AST-normalized fallback matching WS-3's ``ecogym.harness.modules.is_scaffold_boilerplate_impl``."""

    sig = _normalize_boilerplate_ast(source_text)
    return bool(sig is not None and sig in _SCAFFOLD_BOILERPLATE_SIGNATURES)


def _is_scaffold_boilerplate_impl(source_text: str) -> bool:
    """Delegate to canonical L7 ``ecogym.harness.modules.is_scaffold_boilerplate_impl`` when available."""

    canonical_fn = getattr(harness_modules_mod, "is_scaffold_boilerplate_impl", None)
    if callable(canonical_fn):
        return bool(canonical_fn(source_text))
    return _is_scaffold_boilerplate_impl_fallback(source_text)


def seed_escape_confidence_split(confidence: float) -> tuple[float, float]:
    """Ex-ante Bonferroni alpha split for naive-seed rounds eligible for ``deterministic_template_beats_seed_agent``.

    Splits ``alpha = 1 - confidence`` into ``(primary_conf, escape_conf)`` with
    ``(1 - primary_conf) + (1 - escape_conf) == alpha`` so the joint union FWER of primary stochastic
    comparison and deterministic-template-vs-seed-agent escape is provably bounded by ``alpha`` (INV-8).
    """

    conf = max(0.5, min(0.999999, float(confidence)))
    alpha = max(1e-9, 1.0 - conf)
    primary_conf = 1.0 - alpha * SEED_ESCAPE_PRIMARY_ALPHA_SHARE
    escape_conf = 1.0 - alpha * SEED_ESCAPE_FALLBACK_ALPHA_SHARE
    return primary_conf, escape_conf


def _detect_host_ram_gb() -> float | None:
    """Best-effort, zero-dependency host physical memory probe in GiB."""

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        with contextlib.suppress(OSError, ValueError):
            for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kb = float(parts[1])
                        if math.isfinite(kb) and kb > 0.0:
                            return round(kb / (1024.0 * 1024.0), 2)
    with contextlib.suppress(AttributeError, ValueError, OSError):
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
            gb = (float(pages) * float(page_size)) / float(1024 ** 3)
            if math.isfinite(gb) and gb > 0.0:
                return round(gb, 2)
    return None


def classify_gpu_tier(hw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize hardware metadata into a domain-agnostic compute tier for rollover adaptation.

    Tiers:
    - ``datacenter_bf16`` (rank 3): CUDA sm>=8.0 with >=36 GB VRAM (e.g. A100/H100/L40).
    - ``mid_bf16`` (rank 2): CUDA sm>=8.0 with <36 GB VRAM (e.g. L4/A10G/RTX 30-40).
    - ``legacy_fp16`` (rank 1): CUDA sm<8.0 (e.g. Turing T4 sm_75, Volta V100 sm_70) without native bf16.
    - ``cpu`` (rank 0): CPU or non-CUDA accelerator.
    """

    device = str(hw.get("device") or hw.get("effective_device") or "cpu").strip().lower()
    gpu_name_raw = hw.get("gpu_name") or hw.get("cuda_device_name")
    gpu_name = str(gpu_name_raw).strip() if gpu_name_raw else None
    raw_vram = hw.get("vram_gb")
    vram_gb: float | None = (
        round(float(raw_vram), 2)
        if isinstance(raw_vram, (int, float))
        and not isinstance(raw_vram, bool)
        and math.isfinite(float(raw_vram))
        and float(raw_vram) > 0.0
        else None
    )
    raw_ram = hw.get("ram_gb")
    ram_gb: float | None = (
        round(float(raw_ram), 2)
        if isinstance(raw_ram, (int, float))
        and not isinstance(raw_ram, bool)
        and math.isfinite(float(raw_ram))
        and float(raw_ram) > 0.0
        else None
    )
    sm_maj = hw.get("cuda_sm_major")
    sm_min = hw.get("cuda_sm_minor")
    if (sm_maj is None or sm_min is None) and isinstance(hw.get("cuda_sm"), str):
        m_sm = re.match(r"^sm_(\d+)(\d)$", str(hw["cuda_sm"]).strip().lower())
        if m_sm:
            sm_maj = int(m_sm.group(1))
            sm_min = int(m_sm.group(2))
    cuda_sm_major = int(sm_maj) if isinstance(sm_maj, int) and not isinstance(sm_maj, bool) else None
    cuda_sm_minor = int(sm_min) if isinstance(sm_min, int) and not isinstance(sm_min, bool) else None
    cuda_sm = (
        f"sm_{cuda_sm_major}{cuda_sm_minor}"
        if cuda_sm_major is not None and cuda_sm_minor is not None
        else (str(hw.get("cuda_sm")).strip().lower() if hw.get("cuda_sm") else None)
    )
    raw_cpu = hw.get("cpu_count")
    cpu_count = (
        int(raw_cpu)
        if isinstance(raw_cpu, int) and not isinstance(raw_cpu, bool) and int(raw_cpu) > 0
        else (os.cpu_count() or 1)
    )
    has_cuda = device == "cuda" or bool(hw.get("cuda_available")) or bool(gpu_name)
    if not has_cuda or device == "cpu":
        return {
            "device": "cpu" if device == "cpu" else device,
            "gpu_name": None,
            "cuda_sm": None,
            "cuda_sm_major": None,
            "cuda_sm_minor": None,
            "vram_gb": None,
            "bf16_supported": False,
            "gpu_tier": "cpu",
            "tier_rank": 0,
            "recommended_max_gpu_jobs": 0,
            "cpu_count": cpu_count,
            **({"ram_gb": ram_gb} if ram_gb is not None else {}),
        }
    explicit_bf16 = hw.get("bf16_supported")
    if cuda_sm_major is not None:
        bf16_supported = bool((cuda_sm_major, cuda_sm_minor or 0) >= (8, 0))
    elif isinstance(explicit_bf16, bool):
        bf16_supported = explicit_bf16
    elif vram_gb is not None:
        bf16_supported = vram_gb >= 20.0
    else:
        bf16_supported = False

    if bf16_supported and vram_gb is not None and vram_gb >= 36.0:
        gpu_tier = "datacenter_bf16"
        tier_rank = 3
        rec_jobs = 3 if vram_gb >= 38.0 else 2
    elif bf16_supported:
        gpu_tier = "mid_bf16"
        tier_rank = 2
        rec_jobs = 2 if (vram_gb is not None and vram_gb >= 20.0) else 1
    else:
        gpu_tier = "legacy_fp16"
        tier_rank = 1
        rec_jobs = 1

    return {
        "device": "cuda",
        "gpu_name": gpu_name,
        "cuda_sm": cuda_sm,
        "cuda_sm_major": cuda_sm_major,
        "cuda_sm_minor": cuda_sm_minor,
        "vram_gb": vram_gb,
        "bf16_supported": bf16_supported,
        "gpu_tier": gpu_tier,
        "tier_rank": tier_rank,
        "recommended_max_gpu_jobs": rec_jobs,
        "cpu_count": cpu_count,
        **({"ram_gb": ram_gb} if ram_gb is not None else {}),
    }


def recommend_hardware_concurrency(
    requested_concurrency: int,
    hw: Mapping[str, Any] | None,
    *,
    model_tools_enabled: bool = False,
) -> dict[str, Any]:
    """Recommend hardware-safe episode concurrency and judge/GPU caps from physical host resources.

    Applies purely physical, domain-agnostic resource bounds on BOTH fresh runs (``ri=0``) and
    rollovers unless ``ECOGYM_FORCE_CONCURRENCY=1`` is explicitly set:
    - ``cpu_cap = max(2, cpu_count * 2)`` (when ``cpu_count`` is explicitly present in ``hw``);
    - ``ram_cap = max(2, int(ram_gb // 3))`` (when ``ram_gb`` is explicitly present in ``hw``);
    - when ``model_tools_enabled=True``, GPU tier cap: ``legacy_fp16`` -> ``4``, ``mid_bf16`` -> ``8``,
      ``datacenter_bf16`` -> ``12`` (CPU-only hosts rely on ``cpu_cap`` / ``ram_cap``).

    Minimal/mocked ``hw`` dicts omitting ``cpu_count`` and ``ram_gb`` leave those caps unset so unit
    tests never experience unexpected clamping.
    """

    req = max(1, int(requested_concurrency))
    forced = str(os.environ.get("ECOGYM_FORCE_CONCURRENCY") or "").strip().lower() in (
        "1", "true", "yes", "on",
    )
    if not isinstance(hw, Mapping) or not hw:
        return {
            "requested_concurrency": req,
            "recommended_concurrency": req,
            "clamped": False,
            "forced": forced,
            "limiting_factors": [],
            "caps": {"cpu_cap": None, "ram_cap": None, "gpu_cap": None},
            "recommended_max_judges": None,
            "recommended_max_gpu_jobs": None,
            "cpu_count": None,
            "ram_gb": None,
            "gpu_tier": None,
            "reason": None,
        }

    raw_cpu = hw.get("cpu_count")
    cpu_count: int | None = (
        int(raw_cpu)
        if isinstance(raw_cpu, int) and not isinstance(raw_cpu, bool) and int(raw_cpu) > 0
        else None
    )
    raw_ram = hw.get("ram_gb")
    ram_gb: float | None = (
        round(float(raw_ram), 2)
        if isinstance(raw_ram, (int, float))
        and not isinstance(raw_ram, bool)
        and math.isfinite(float(raw_ram))
        and float(raw_ram) > 0.0
        else None
    )
    cpu_cap: int | None = max(2, cpu_count * 2) if cpu_count is not None else None
    ram_cap: int | None = max(2, int(ram_gb // 3.0)) if ram_gb is not None else None

    has_gpu_info = any(
        k in hw for k in ("device", "effective_device", "gpu_name", "cuda_device_name", "cuda_available", "gpu_tier")
    )
    classified = classify_gpu_tier(hw) if has_gpu_info else None
    gpu_tier = str(classified.get("gpu_tier") or "").strip().lower() if isinstance(classified, Mapping) else None
    tier_rank = int(classified.get("tier_rank") or 0) if isinstance(classified, Mapping) else 0
    gpu_cap: int | None = None
    rec_gpu_jobs: int | None = None
    if model_tools_enabled and gpu_tier:
        if gpu_tier == "legacy_fp16" or tier_rank == 1:
            gpu_cap = 4
        elif gpu_tier == "mid_bf16" or tier_rank == 2:
            gpu_cap = 8
        elif gpu_tier == "datacenter_bf16" or tier_rank >= 3:
            gpu_cap = 12
        if tier_rank > 0 and isinstance(classified, Mapping):
            raw_gj = classified.get("recommended_max_gpu_jobs")
            if isinstance(raw_gj, int) and not isinstance(raw_gj, bool) and raw_gj > 0:
                rec_gpu_jobs = raw_gj

    active_caps = [
        (name, val)
        for name, val in (("cpu", cpu_cap), ("ram", ram_cap), ("gpu_tier", gpu_cap))
        if val is not None
    ]
    hard_cap = min((val for _, val in active_caps), default=None)
    if forced or hard_cap is None or req <= hard_cap:
        effective = req
        clamped = False
        limiting_factors: list[str] = []
    else:
        effective = max(1, min(req, hard_cap))
        clamped = effective < req
        limiting_factors = [name for name, val in active_caps if val == hard_cap and val < req]

    rec_max_judges: int | None = (
        max(1, min(effective, cpu_count)) if cpu_count is not None else None
    )
    reason: str | None = None
    if clamped:
        detail_parts: list[str] = []
        if cpu_cap is not None and cpu_cap < req:
            detail_parts.append(f"cpu_count={cpu_count} (cap={cpu_cap})")
        if ram_cap is not None and ram_cap < req:
            detail_parts.append(f"ram_gb={ram_gb:.1f} (cap={ram_cap})")
        if gpu_cap is not None and gpu_cap < req:
            gpu_label = (classified.get("gpu_name") if isinstance(classified, Mapping) else None) or gpu_tier
            detail_parts.append(f"gpu={gpu_label}/{gpu_tier} (cap={gpu_cap})")
        reason = (
            f"clamped concurrency {req}->{effective} for hardware safety ("
            + ", ".join(detail_parts)
            + "; set ECOGYM_FORCE_CONCURRENCY=1 to override)"
        )

    return {
        "requested_concurrency": req,
        "recommended_concurrency": effective,
        "clamped": clamped,
        "forced": forced,
        "limiting_factors": limiting_factors,
        "caps": {"cpu_cap": cpu_cap, "ram_cap": ram_cap, "gpu_cap": gpu_cap},
        "recommended_max_judges": rec_max_judges,
        "recommended_max_gpu_jobs": rec_gpu_jobs,
        "cpu_count": cpu_count,
        "ram_gb": ram_gb,
        "gpu_tier": gpu_tier,
        "reason": reason,
    }


def detect_runtime_hardware(requested_device: str = "auto", *, refresh: bool = False) -> dict[str, Any]:
    """Fast, cached host hardware probe (``gpu_name``, ``cuda_sm``, ``vram_gb``, ``ram_gb``, ``gpu_tier``)."""

    req = str(requested_device or "auto").strip().lower() or "auto"
    if not refresh:
        with _RUNTIME_HW_LOCK:
            cached = _RUNTIME_HW_CACHE.get(req)
            if cached is not None:
                return dict(cached)
    cpu_count = os.cpu_count() or 1
    ram_gb = _detect_host_ram_gb()
    raw: dict[str, Any] = {
        "device": "cpu",
        "gpu_name": None,
        "cuda_sm": None,
        "cuda_sm_major": None,
        "cuda_sm_minor": None,
        "vram_gb": None,
        "bf16_supported": False,
        "cpu_count": cpu_count,
        **({"ram_gb": ram_gb} if ram_gb is not None else {}),
    }
    if req != "cpu":
        nvidia_smi = shutil.which("nvidia-smi") or (
            "/opt/bin/nvidia-smi" if Path("/opt/bin/nvidia-smi").is_file() else None
        )
        if nvidia_smi:
            for query in ("name,memory.total,compute_cap", "name,memory.total"):
                try:
                    proc = subprocess.run(
                        [nvidia_smi, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                        capture_output=True,
                        text=True,
                        timeout=3,
                        check=False,
                    )
                except Exception:
                    break
                if proc.returncode == 0 and proc.stdout.strip():
                    first = proc.stdout.strip().splitlines()[0]
                    parts = [p.strip() for p in first.split(",")]
                    if parts and parts[0]:
                        raw["device"] = "cuda"
                        raw["gpu_name"] = parts[0]
                    if len(parts) > 1:
                        with contextlib.suppress(ValueError):
                            raw["vram_gb"] = round(float(parts[1]) / 1024.0, 2)
                    if len(parts) > 2 and "." in parts[2]:
                        maj_s, min_s = parts[2].split(".", 1)
                        with contextlib.suppress(ValueError):
                            raw["cuda_sm_major"] = int(maj_s)
                            raw["cuda_sm_minor"] = int(min_s)
                            raw["cuda_sm"] = f"sm_{int(maj_s)}{int(min_s)}"
                    break
    classified = classify_gpu_tier(raw)
    with _RUNTIME_HW_LOCK:
        _RUNTIME_HW_CACHE[req] = dict(classified)
    return classified


def _call_judge_program(
    fn: Any,
    *args: Any,
    check_runtime_diagnostics: bool,
    **kwargs: Any,
) -> tuple[dict[str, Any], Any]:
    """Call ``judge_program`` with explicit ``check_runtime_diagnostics`` and optional ``wall_deadline``
    while tolerating legacy mock signatures that omit either keyword."""

    call_kwargs = {"check_runtime_diagnostics": check_runtime_diagnostics, **kwargs}
    for _ in range(3):
        try:
            return fn(*args, **call_kwargs)
        except TypeError as exc:
            msg = str(exc)
            dropped = False
            for opt_key in ("wall_deadline", "check_runtime_diagnostics"):
                if opt_key in call_kwargs and opt_key in msg:
                    call_kwargs.pop(opt_key, None)
                    dropped = True
            if not dropped:
                raise
    return fn(*args, **call_kwargs)
# ``auto_fast_track``: VOI-based automatic fast-track gate using paired UCB over recent agent-round
# ``episode_over_template`` gains (triggers when ``UCB < gates.min_delta`` AND template keep rate
# >= ``AUTO_FAST_TRACK_MIN_KEEP``). Falls back to ``AUTO_FAST_TRACK_FALLBACK_KEEP`` only when
# paired attribution sample count is tiny or unavailable.
AUTO_FAST_TRACK_MIN_KEEP = 0.60
AUTO_FAST_TRACK_FALLBACK_KEEP = 0.85
AUTO_FAST_TRACK_KEEP = AUTO_FAST_TRACK_FALLBACK_KEEP  # backward-compatible alias for stochastic-arm checks
AUTO_FAST_TRACK_DEFAULT_MIN_DELTA = 0.005
AUTO_FAST_TRACK_DEFAULT_TASK_CAP = 0.03
AUTO_FAST_TRACK_NEAR_ZERO_OVER = 0.0005  # noise-floor epsilon for lightweight VOI re-probe check
AUTO_FAST_TRACK_ROBUST_SAT_TASK_SHARE = 0.75  # candidate-arm share of tasks with over <= task_sat_tol
AUTO_FAST_TRACK_ROBUST_SAT_TASK_OVER = 0.002  # per-task saturation threshold for candidate-arm VOI
AUTO_FAST_TRACK_ROBUST_SAT_MEDIAN = 0.001  # median task over ceiling for candidate-arm VOI
AUTO_FAST_TRACK_CAND_SAT_KEEP = 0.75  # candidate-arm retention floor for template_only joint saturation
AUTO_FAST_TRACK_CAND_SAT_OVER = 0.001  # candidate-arm ep_over_tpl ceiling for template_only joint saturation
RELAY_INCUMBENT_MAX_EXTENSION_SHARE = 0.40  # exclude high-extension relay incumbent outliers from final pooling
FAST_TRACK_STALL_RESET = 3  # pause auto_fast_track for 1 agent round after N unadopted fast-track gens
VOI_REPROBE_INTERVAL = 6  # periodic agent VOI re-probe after N finished fast-track rounds since last agent VOI
VOI_REPROBE_CUMULATIVE_GAIN = 0.04  # periodic agent VOI re-probe once fast-track adoptions gain >= +0.04
VOI_REPROBE_FAST_TRACK_KEEP = 0.75  # incumbent scored_start floor keeping candidates on fast-track after VOI probe
_LOOP_EVENT_KINDS = EVENT_KINDS | frozenset({"voi_reprobe_checked"})
FAST_TRACK_STALL_RESET_MAX_RUNTIME_SHARE = 0.50  # skip full-ep stall probe if template alone eats >=50% budget
RELAY_AUTO_FAST_TRACK_KEEP = 0.75  # relay preliminary screening fast-track threshold when template retention is high
BOOTSTRAP_STEP_MAX_MINUTES = 30.0  # default bootstrap step evolver wall-clock cap
BOOTSTRAP_COLD_START_MULTI_DOMAIN_MAX_MINUTES = 35.0  # relaxed cold-start bootstrap cap on multi-domain suites
BOOTSTRAP_COLD_START_MULTI_DOMAIN_MIN_TASKS = 6  # task count threshold defining a multi-domain suite for bootstrap cap
BOOTSTRAP_EARLY_GRAD_MARGIN = 0.02  # required margin above inc_agent_score for early (< max_steps) bootstrap exit
_EVOLVER_SIDE_EVENT_KINDS = frozenset({
    "evolver_note",
    "expert_question",
    "evolver_screen",
    "evolver_model_trained",
    "evolver_model_train_failed",
    "evolver_resource_acquired",
})
_MAX_SCORED_PROBE_CACHE = 1024
BOOTSTRAP_NO_PROGRESS_MIN_GAIN = 0.010  # 2 consecutive steps below this gain exit cold-start bootstrap
BOOTSTRAP_PLATEAU_MIN_GAIN = 0.005  # step>=2 gain below this after strong lift exits bootstrap early
BOOTSTRAP_PLATEAU_MIN_SCORE_OVER_SEED = 0.15  # required score lift above seed template for plateau early-exit
BOOTSTRAP_GROUP_TOLERANCE = 0.02  # max allowed group deficit vs Gen 0 agent baseline for early graduation
BOOTSTRAP_FRONTIER_WIDTH = 2  # Top-2 beam width retained during cold-start shadow bootstrap
BOOTSTRAP_FRONTIER_MAX_SAVED = 4  # max retained bootstrap frontier specialists (overall + probe + per-group)
BOOTSTRAP_PROBE_RANK_PENALTY = 0.25  # probe-deficit weight when ranking top bootstrap candidates
BOOTSTRAP_MAX_STEPS_MIN_AGENT_SHARE = 0.85  # min bh_score / inc_agent_score for unified bootstrap graduation
BOOTSTRAP_MAX_STEPS_AGENT_BASELINE_FLOOR = 0.05  # apply agent-share floor when inc_agent_score > 0.05
BOOTSTRAP_MAX_STEPS_MIN_TASK_SCORE = -0.05  # block bootstrap graduation on catastrophic negative task score
BOOTSTRAP_STEPPING_STONE_MIN_SCORE = 0.10  # min absolute & over-seed score for naive-seed stepping-stone graduation
BOOTSTRAP_MAX_STEPS_MAX_GROUP_DEFICIT = 0.12  # max allowed group deficit vs group_inc_agent at max_steps/2-step stall
BOOTSTRAP_EARLY_PLATEAU_MAX_GROUP_DEFICIT = 0.07  # stricter group-deficit cap for early (< max_steps) plateau exit
MAX_INCUMBENT_TIMEOUT_REPLACEMENTS_PER_ROUND = 2  # cap on targeted pre-compare incumbent replacement episodes per round
REUSE_TASK_MAX_SPREAD = 0.10  # max tolerated stochastic replicate spread at low N (<= 2) before targeted refresh
STALE_TPS_REUSE_RATIO = 0.60  # guard stale stochastic reuse when live median TPS < 0.60 * reused median TPS
STALE_TPS_SATURATED_SHARE = 0.50  # fraction of live episodes saturating throttle cap confirming extreme slowdown
QUARANTINE_DRAFT_MIN_SCORE = -0.25  # minimum local/det score for quarantined cold-start draft selection
_MODEL_CORE_RUNTIME_PACKAGES: frozenset[str] = frozenset({
    "numpy",
    "scipy",
    "torch",
    "scikit-learn",
})
_MODEL_CORE_RUNTIME_PREFIXES: tuple[str, ...] = ("nvidia-", "cuda-", "cudnn-", "nccl-")


def _dist_info_pkg_name(dist_info_path: Path) -> str:
    """Extract normalized PEP 503 distribution name from a ``*.dist-info`` directory path."""

    name = dist_info_path.name
    stem = name[: -len(".dist-info")] if name.endswith(".dist-info") else name
    raw = re.split(r"-(?=\d)", stem, maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", raw).lower()


def _is_core_model_library(dist_info_path: Path) -> bool:
    """True when a ``*.dist-info`` belongs to core ABI / base science runtime packages."""

    pkg = _dist_info_pkg_name(dist_info_path)
    return pkg in _MODEL_CORE_RUNTIME_PACKAGES or any(
        pkg.startswith(prefix) for prefix in _MODEL_CORE_RUNTIME_PREFIXES
    )
_HIGH_CONCURRENCY_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _filter_optional_kwargs(fn: Any, optional: Mapping[str, Any]) -> dict[str, Any]:
    """Forward only keyword arguments accepted by ``fn`` (cleanly tolerates pre-merge/mock signatures)."""

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(optional)
    return {k: v for k, v in optional.items() if k in params}

class _SlotWaiter:
    __slots__ = ("granted",)

    def __init__(self) -> None:
        self.granted = False


class _FairEpisodeSlotPool:
    """Process-wide fair per-run round-robin slot pool bounded by ``ECOGYM_MAX_CONCURRENT_EPISODES``.

    Ensures a bursty run cannot starve a second run waiting for its first episode: when slots free up,
    the queued run with the fewest currently active slots (ties broken by least-recently-served round-robin
    order) receives the next slot, while a lone run freely borrows every idle slot.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._active: int = 0
        self._active_by_run: collections.Counter[str] = collections.Counter()
        self._queues: dict[str, collections.deque[_SlotWaiter]] = {}
        self._serve_seq: int = 0
        self._last_served_seq: dict[str, int] = {}

    def _dispatch_locked(self, limit: int) -> None:
        while self._active < limit and self._queues:
            empty_keys = [rk for rk, dq in self._queues.items() if not dq]
            for rk in empty_keys:
                self._queues.pop(rk, None)
            if not self._queues:
                break
            chosen = min(
                self._queues.keys(),
                key=lambda rk: (self._active_by_run.get(rk, 0), self._last_served_seq.get(rk, 0)),
            )
            dq = self._queues[chosen]
            waiter = dq.popleft()
            if not dq:
                self._queues.pop(chosen, None)
            waiter.granted = True
            self._active += 1
            self._active_by_run[chosen] += 1
            self._serve_seq += 1
            self._last_served_seq[chosen] = self._serve_seq
            self._cond.notify_all()

    def _release_locked(self, run_key: str, fallback_limit: int) -> None:
        self._active = max(0, self._active - 1)
        if self._active_by_run[run_key] > 1:
            self._active_by_run[run_key] -= 1
        else:
            self._active_by_run.pop(run_key, None)
        if self._active == 0 and not self._queues and len(self._last_served_seq) > 256:
            self._last_served_seq.clear()
        cur_limit = _global_episode_limit()
        effective = cur_limit if cur_limit > 0 else fallback_limit
        self._dispatch_locked(effective)
        self._cond.notify_all()

    def acquire(self, cancel: threading.Event, limit: int, run_key: str) -> None:
        with self._cond:
            if cancel.is_set():
                raise Cancelled("the run was cancelled")
            if not self._queues and self._active < limit:
                self._active += 1
                self._active_by_run[run_key] += 1
                self._serve_seq += 1
                self._last_served_seq[run_key] = self._serve_seq
                return
            waiter = _SlotWaiter()
            self._queues.setdefault(run_key, collections.deque()).append(waiter)
            self._dispatch_locked(limit)
            while not waiter.granted:
                if cancel.is_set():
                    dq = self._queues.get(run_key)
                    if dq is not None:
                        with contextlib.suppress(ValueError):
                            dq.remove(waiter)
                        if not dq:
                            self._queues.pop(run_key, None)
                    raise Cancelled("the run was cancelled")
                self._dispatch_locked(limit)
                if waiter.granted:
                    break
                self._cond.wait(timeout=0.05)
            if cancel.is_set():
                self._release_locked(run_key, limit)
                raise Cancelled("the run was cancelled")

    def release(self, run_key: str, fallback_limit: int) -> None:
        with self._cond:
            self._release_locked(run_key, fallback_limit)


_GLOBAL_EPISODE_POOL = _FairEpisodeSlotPool()


def _global_episode_limit() -> int:
    """Optional process-wide cap on live LLM episodes across simultaneous evolution runs.

    Controlled by ``ECOGYM_MAX_CONCURRENT_EPISODES`` (unset or ``<= 0`` disables the cap).
    Acquiring before ``run_episode`` starts prevents dual-run oversubscription from draining
    per-episode wall-clock budgets in local upstream FIFO queues.
    """

    raw = os.environ.get("ECOGYM_MAX_CONCURRENT_EPISODES", "").strip()
    if not raw:
        return 0
    try:
        limit = int(raw)
    except ValueError:
        return 0
    return limit if limit > 0 else 0


@contextlib.contextmanager
def _global_episode_slot(cancel: threading.Event, *, run_id: str | None = None) -> Iterator[None]:
    """Acquire one process-wide fair per-run episode slot before starting an episode's clock."""

    limit = _global_episode_limit()
    if limit <= 0:
        yield
        return
    run_key = str(run_id or "")
    _GLOBAL_EPISODE_POOL.acquire(cancel, limit, run_key)
    try:
        if cancel.is_set():
            raise Cancelled("the run was cancelled")
        yield
    finally:
        _GLOBAL_EPISODE_POOL.release(run_key, limit)
EPISODE_STAGGER_SECONDS = 1.5  # per-slot launch stagger in high-concurrency (>4) first waves to avoid RPM bursts
EPISODE_STAGGER_MAX_SECONDS = 30.0
LATEST = "latest"  # ``EvolveConfig.harness``: opt-in to start from the newest version evolved on this suite's tasks
SEED = "seed"  # ``EvolveConfig.harness``: default independent start from the built-in original harness
INCUMBENT_REUSE_MAX_AGE_ROUNDS = 4  # refresh reused template-kept incumbent episodes after this many generations
INCUMBENT_POOL_MAX_AGE_GENS = 4  # prefer incumbent pool replicates within this generation age window to limit drift
STOCHASTIC_INCUMBENT_REUSE_MAX_AGE = 2  # shorter refresh horizon for agent-edited (non-template-kept) incumbents
STOCHASTIC_INCUMBENT_MIN_POOL_REPS = 4  # top up stochastic incumbents (1 rep/task) until n_pool >= 4/task
CONSECUTIVE_NO_CANDIDATES_CIRCUIT_BREAKER = 3  # stop cleanly after >=3 consecutive identical-blocker dead rounds
_CRASHED_PLACEHOLDER_MARKERS = (
    "宿主生成的占位提案",
    "评审没有写提案",
)


def _classify_no_candidates_blocker(problem_text: str) -> str:
    """Map a candidate rejection problem line to a canonical, domain-agnostic blocker family."""

    low = str(problem_text or "").strip().lower()
    if not low:
        return "unspecified"
    if any(tok in low for tok in ("invariance", "renam", "不变性", "列名置换", "schema_renaming")):
        return "schema_invariance"
    if any(tok in low for tok in ("probe", "探针", "active_control", "主动控制")):
        return "probe_gate"
    if any(tok in low for tok in ("diagnostic", "诊断", "violation")):
        return "diagnostic_gate"
    if "calibration_pre" in low or "pre_collapse" in low:
        return "calibration_pre"
    if "zero_cell" in low or "zero_skill" in low or "零技能" in low:
        return "zero_cell"
    if "local_smoke_degraded" in low or "smoke" in low:
        return "local_smoke_degraded"
    if "duplicate" in low or "内容相同" in low or "指纹完全一致" in low:
        return "duplicate"
    if "unchanged" in low or "未修改" in low:
        return "unchanged"
    if "crashed_session_unverified_placeholder" in low or "占位提案" in low:
        return "crashed_placeholder"
    if any(tok in low for tok in ("syntaxerror", "nameerror", "typeerror", "importerror", "traceback", "exception")):
        return "syntax_or_runtime"
    head = low.split(":", 1)[0].split("：", 1)[0].strip()
    return head[:48] if head else "other"


def _round_no_candidates_blocker_family(round_: Mapping[str, Any]) -> str:
    """Extract a canonical blocker-family signature for a ``no_candidates`` round."""

    families: set[str] = set()
    for cand in round_.get("candidates") or ():
        if not isinstance(cand, Mapping):
            continue
        probs = cand.get("problems") or ()
        if isinstance(probs, Sequence) and not isinstance(probs, (str, bytes)) and probs:
            for prob in probs:
                families.add(_classify_no_candidates_blocker(str(prob)))
        elif cand.get("status") not in (None, "proposed", "passed", "adopted"):
            families.add(str(cand.get("status") or "rejected").strip().lower())
    for st in round_.get("relay_stages") or ():
        if not isinstance(st, Mapping):
            continue
        for rej in st.get("rejected") or ():
            if not isinstance(rej, Mapping):
                continue
            probs = rej.get("problems") or ()
            if isinstance(probs, Sequence) and not isinstance(probs, (str, bytes)) and probs:
                for prob in probs:
                    families.add(_classify_no_candidates_blocker(str(prob)))
            elif rej.get("status") or rej.get("reason"):
                families.add(str(rej.get("reason") or rej.get("status")).strip().lower())
    if not families:
        return "empty_evolver_output"
    return "+".join(sorted(families))


def _consecutive_no_candidates_blocker_streak(view: Mapping[str, Any]) -> tuple[int, str | None]:
    """Count trailing consecutive ``no_candidates`` finished rounds sharing an identical blocker family."""

    rounds = finished_rounds(view, include_gen0=False)
    if not rounds:
        return 0, None
    streak = 0
    expected_family: str | None = None
    for rd in reversed(rounds):
        if rd.get("adopted") is not None or str(rd.get("outcome") or "") != "no_candidates":
            break
        fam = _round_no_candidates_blocker_family(rd)
        if expected_family is None:
            expected_family = fam
            streak = 1
        elif fam == expected_family:
            streak += 1
        else:
            break
    return streak, expected_family


def _extract_seed_invariance_advisory(
    view: Mapping[str, Any],
    incumbent_digest: str,
) -> dict[str, Any] | None:
    """Return any persisted ``seed_invariance_migration_required`` advisory matching ``incumbent_digest``."""

    inc_d = str(incumbent_digest or "").strip()
    for note in reversed(view.get("notes") or ()):
        if not isinstance(note, Mapping):
            continue
        adv = note.get("seed_invariance_migration_required")
        if not isinstance(adv, Mapping):
            continue
        adv_dig = str(adv.get("seed_digest") or "").strip()
        if not inc_d or not adv_dig or adv_dig == inc_d:
            return dict(adv)
    return None


def _render_seed_invariance_advisory_note(advisory: Mapping[str, Any] | None) -> str:
    """Format a concise domain-agnostic migration advisory when a chained/non-stock seed fails invariance."""

    if not isinstance(advisory, Mapping) or not advisory:
        return ""
    keys = [str(k) for k in (advisory.get("world_a_only_keys") or ()) if str(k).strip()][:12]
    divs = [str(d) for d in (advisory.get("top_divergences") or ()) if str(d).strip()][:6]
    max_diff = finite_float(advisory.get("max_abs_diff"))
    lines = [
        "## Seed Schema-Invariance Migration Required (`seed_invariance_migration_required`)",
        "- Pre-check detected that the starting non-stock/chained seed fails the real-schema column-renaming "
        "invariance probe against the active suite's reference schema.",
        "- **Action required BEFORE incremental tuning**: remove literal column-name / prefix-stem branching "
        "in `template/predictor.py` (and helpers) and resolve columns strictly through `spec['targets']`, "
        "`spec['columns']` roles, `spec['future_pairings']`, and `spec['target_covariate_pairings']`.",
    ]
    if max_diff is not None:
        lines.append(f"- Observed World-A vs World-B `max_abs_diff`: `{max_diff:.6g}`.")
    if keys:
        lines.append(f"- World-A-only literal keys accessed: `{', '.join(keys)}`.")
    if divs:
        lines.append(f"- Top divergences: `{'; '.join(divs)}`.")
    err = str(advisory.get("error") or "").strip()
    if err:
        lines.append(f"- Probe error detail: `{err[:240]}`.")
    return "\n".join(lines) + "\n"


def _filter_crashed_session_candidates(
    candidates: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """On a crashed evolver session, drop unverified or host-placeholder candidate slots while keeping
    strictly verified completed slots (preventing crashed stub slots from taxing Bonferroni alpha)."""

    cleaned: list[dict[str, Any]] = []
    dropped: list[str] = []
    for raw_item in candidates:
        item = dict(raw_item)
        if str(item.get("status") or "") != "proposed":
            cleaned.append(item)
            continue
        proposal_txt = str(item.get("proposal") or "").strip()
        is_placeholder = (
            not proposal_txt
            or any(marker in proposal_txt for marker in _CRASHED_PLACEHOLDER_MARKERS)
        )
        smoke = item.get("smoke")
        smoke_ok = (
            isinstance(smoke, Mapping)
            and bool(smoke)
            and str(smoke.get("status") or "ok").strip().lower() == "ok"
        )
        has_problems = bool(item.get("problems"))
        explicit_unverified = item.get("ok") is False or item.get("checked") is False
        if is_placeholder or not smoke_ok or has_problems or explicit_unverified:
            reason = (
                "crashed_session_unverified_placeholder: evolver session crashed before completing/verifying "
                f"candidate `{item.get('name', '?')}` "
                f"({'placeholder/missing proposal' if is_placeholder else 'unverified local check'}); dropped."
            )
            item["status"] = "crashed_unverified_dropped"
            item["ok"] = False
            item["problems"] = [*list(item.get("problems") or ()), reason]
            dropped.append(str(item.get("name") or "?"))
        cleaned.append(item)
    return cleaned, dropped


_MODEL_SEP = re.compile(r"[,，]")


def parse_model_ring(value: Any) -> tuple[str, ...]:
    """Parse a proposer model rotation ring from a comma/Chinese-comma string or sequence of strings."""

    if isinstance(value, str):
        parts: Sequence[str] = _MODEL_SEP.split(value)
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        if not all(isinstance(part, str) for part in value):
            raise ValueError("evolver_models entries must be strings")
        parts = value
    else:
        raise ValueError("evolver_models must be a sequence of model references or a comma-separated string")
    return tuple(dict.fromkeys(part.strip() for part in parts if part.strip()))


@dataclass(frozen=True, slots=True)
class EvolveConfig:
    suite: str
    harness: str = SEED  # independent start from ``seed`` by default; ``latest``/digest opts into continuation
    generations: int = 3
    candidates: int = 1
    beam_width: int = 1  # bounded Top-K elite frontier width (1: single-incumbent; 2-4: parallel Top-K beam evolution)
    repeats: int = 2  # one episode per version and task makes adoptions fragile (docs/evolution.md, section 16)
    minutes: float = 45.0
    tokens: int = 5_000_000
    model: str | None = None  # pin the inner agents' model (<provider>/<model>); None lets each harness choose
    episode_reasoning_effort: str | None = None  # override inner-loop reasoning_effort (off/low/high/max); None=harness
    evolver_minutes: float = 60.0
    evolver_tokens: int = 6_000_000
    evolver_model: str = "deepseek-v4-pro"
    evolver_models: tuple[str, ...] = ()  # optional proposer model rotation ring across generations/stages
    concurrency: int = 4
    retries: int = 1
    check_adoptions: bool = False  # optional diagnostic on sealed validation, for people only
    outage_minutes: float = 120.0  # how long a round waits for the model service to answer again (0: not at all)
    auto_resume: bool = True  # the service continues the run by itself after it restarts or the service recovers
    limits: Limits = field(default_factory=Limits)
    timeouts: GatewayTimeouts = field(default_factory=GatewayTimeouts)
    method_research: str = "autonomous"
    method_registry: str | None = None
    local_selection: str = DEFAULT_LOCAL_SELECTION
    template_fast_track: bool = False  # evaluate template-only candidates deterministically without LLM episodes
    # ... also by itself when agents kept their template (``AUTO_FAST_TRACK_KEEP``), but never in the last generation
    auto_fast_track: bool = True
    early_prune: bool = True  # prune clearly dominated candidates after replicate 0 (when repeats >= 2)
    reuse_incumbent: bool = False  # reuse recent verified same-run incumbent episodes (same measurement & guidance)
    use_prior_runs: bool = False  # keep each run independent by default; True reads prior runs' archive/notes/dedup
    relay_stages: int = 1  # 1: standard single-stage round; 2-3: intra-generation mini-batch relay stages
    relay_batch: int = 0  # tasks per relay stage (0: auto stratified ceil(tasks / relay_stages))
    relay_candidates: int = 0  # candidates explored per relay stage (0: auto >= max(2, beam_width+1 if >1))
    model_tools_enabled: bool = False  # Mode A (False, default): pure Harness; Mode B (True): autonomous training
    model_acquire_enabled: bool = True  # Mode B: allow agent-chosen dynamic framework/weight acquisition on host
    model_pretrained_enabled: bool = False  # Mode B: opt-in external pretrained TSFM / TabFM ablation
    model_training_enabled: bool = True  # Mode B: allow per-task causal training & standalone model training
    enabled_models: tuple[str, ...] = ()  # Mode B allowlist of model/trainer IDs (empty = all allowed)
    model_device: str = "auto"  # "auto" | "cuda" | "mps" | "cpu"
    model_train_seconds: float = 300.0  # per-standalone-training timeout budget in seconds
    model_max_trains_per_gen: int = 4  # max standalone trainings per generation
    bootstrap_max_steps: int = 3  # cold-start shadow deterministic template bootstrap steps (0 disables)
    gen0_auto_repeats: bool = True  # auto-scale Gen 0 repeats up to 4 on C > 4 with C >= len(tasks) (K <= 8)
    deadline_unix: float | None = None  # optional host wall-clock deadline (Unix seconds) for graceful wind-down
    holdout_verify_reserve_seconds: float = 2400.0  # seconds reserved before deadline_unix for final holdout verify
    auto_verify_on_finish: bool = False  # automatically run verify_holdout on final incumbent when run finishes
    auto_rollover: bool = False  # automatically launch a chained continuation session on wall_clock_deadline
    rollover_session_hours: float = 24.0  # wall-clock target budget (hours) for each chained rollover session
    max_rollovers: int = 8  # maximum chained auto-rollover sessions after the root run
    parent_run_id: str | None = None  # run_id of preceding session in a rollover chain
    rollover_index: int = 0  # 0 for root run, k+1 for chained rollover continuation

    def __post_init__(self) -> None:
        int_fields = (
            self.generations, self.repeats, self.concurrency, self.retries,
            self.candidates, self.beam_width, self.relay_stages, self.relay_batch, self.relay_candidates,
            self.tokens, self.evolver_tokens, self.model_max_trains_per_gen, self.bootstrap_max_steps,
            self.max_rollovers, self.rollover_index,
        )
        if any(isinstance(v, bool) or not isinstance(v, int) for v in int_fields):
            raise ValueError("integer config fields must be integers, not booleans")
        if any(
            not isinstance(v, bool)
            for v in (
                self.reuse_incumbent,
                self.early_prune,
                self.gen0_auto_repeats,
                self.model_tools_enabled,
                self.model_acquire_enabled,
                self.model_pretrained_enabled,
                self.model_training_enabled,
                self.auto_verify_on_finish,
                self.auto_rollover,
            )
        ):
            raise ValueError("boolean config fields must be booleans")
        float_fields = (
            self.minutes,
            self.evolver_minutes,
            self.outage_minutes,
            self.model_train_seconds,
            self.holdout_verify_reserve_seconds,
            self.rollover_session_hours,
        )
        if any(isinstance(v, bool) or not is_finite(v) for v in float_fields):
            raise ValueError("minute and timing budgets must be finite numbers")
        if self.holdout_verify_reserve_seconds < 0:
            raise ValueError("holdout_verify_reserve_seconds must be a finite number of seconds, 0 or more")
        if self.rollover_session_hours <= 0:
            raise ValueError("rollover_session_hours must be a positive finite number of hours")
        if self.max_rollovers < 0 or self.rollover_index < 0:
            raise ValueError("max_rollovers and rollover_index must be non-negative integers")
        if self.parent_run_id is not None:
            if not isinstance(self.parent_run_id, str):
                raise ValueError("parent_run_id must be a string or None")
            cleaned_parent = self.parent_run_id.strip()
            object.__setattr__(self, "parent_run_id", cleaned_parent or None)
        if self.deadline_unix is not None and (
            isinstance(self.deadline_unix, bool)
            or not is_finite(self.deadline_unix)
            or self.deadline_unix <= 0
        ):
            raise ValueError("deadline_unix must be a positive finite Unix timestamp or None")
        if self.generations < 1 or self.repeats < 1 or self.concurrency < 1 or self.retries < 0:
            raise ValueError("generations, repeats and concurrency must be positive, retries non-negative")
        if not 0 <= self.bootstrap_max_steps <= 10:
            raise ValueError("bootstrap_max_steps must lie in 0..10")
        if not 1 <= self.candidates <= 6:
            raise ValueError("candidates must lie in 1..6")
        if not 1 <= self.beam_width <= MAX_BEAM_WIDTH:
            raise ValueError(f"beam_width must lie in 1..{MAX_BEAM_WIDTH}")
        if not 1 <= self.relay_stages <= 3:
            raise ValueError("relay_stages must lie in 1..3")
        if self.relay_batch < 0:
            raise ValueError("relay_batch must be non-negative")
        if not 0 <= self.relay_candidates <= 6:
            raise ValueError("relay_candidates must lie in 0..6")
        if self.minutes <= 0 or self.evolver_minutes <= 0 or self.tokens <= 0 or self.evolver_tokens <= 0:
            raise ValueError("budgets must be positive")
        if self.outage_minutes < 0:
            raise ValueError("outage_minutes must be a finite number of minutes, 0 or more")
        if self.method_research not in METHOD_RESEARCH_MODES:
            raise ValueError(f"method_research must be one of {', '.join(METHOD_RESEARCH_MODES)}")
        if self.local_selection not in LOCAL_SELECTION_POLICIES:
            raise ValueError(f"local_selection must be one of {', '.join(LOCAL_SELECTION_POLICIES)}")
        if self.method_research == "supplied" and not self.method_registry:
            raise ValueError("supplied method research needs a host method registry")
        if self.method_registry:
            object.__setattr__(self, "method_registry", str(Path(self.method_registry).expanduser().resolve()))
        object.__setattr__(self, "evolver_models", parse_model_ring(self.evolver_models))
        object.__setattr__(self, "enabled_models", parse_id_tuple(self.enabled_models))
        if isinstance(self.model_device, str):
            object.__setattr__(self, "model_device", self.model_device.strip().lower())
        validate_model_tools_config(self)
        if self.episode_reasoning_effort is not None:
            if not isinstance(self.episode_reasoning_effort, str):
                raise ValueError(f"episode_reasoning_effort must be one of {', '.join(EFFORTS)} or None")
            eff = self.episode_reasoning_effort.strip().lower()
            if not eff:
                object.__setattr__(self, "episode_reasoning_effort", None)
            elif eff not in EFFORTS:
                raise ValueError(
                    f"episode_reasoning_effort must be one of {', '.join(EFFORTS)}, "
                    f"got {self.episode_reasoning_effort!r}"
                )
            else:
                object.__setattr__(self, "episode_reasoning_effort", eff)
        for ref in (self.model, self.evolver_model, *self.evolver_models):
            if ref:
                providers.split(ref)  # <provider>/<model> or a DeepSeek id; ModelError is a ValueError

    def to_dict(self) -> dict[str, Any]:
        return {"schema": "ecogym.evolve-config/1", **asdict(self)}

    @classmethod
    def from_dict(cls, body: dict[str, Any]) -> EvolveConfig:
        valid = {f.name for f in fields(cls)}
        values = {key: value for key, value in body.items() if key in valid}
        values["limits"] = Limits(**(values.get("limits") or {}))
        values["timeouts"] = GatewayTimeouts(**(values.get("timeouts") or {}))
        return cls(**values)

    @property
    def stages(self) -> int:
        """Relay stages each later generation runs (``relay.effective_relay_stages``); 1: a standard round."""

        return effective_relay_stages(self.relay_stages, self.evolver_minutes)

    def episodes_per_round(
        self, tasks: int, *, test: str | None = None, confidence: float = 0.95
    ) -> tuple[int, int]:
        """Episodes in round 0 and in each later round with every candidate valid."""

        final_cands = (
            effective_relay_finalists(self.candidates, tasks=tasks, test=test, confidence=confidence)
            if (self.stages > 1 and test)
            else self.candidates
        )
        inc_arm = 0 if self.reuse_incumbent else 1
        later = tasks * self.repeats * (final_cands + inc_arm)
        if self.stages > 1:
            batch = effective_relay_batch(tasks, total_stages=self.stages, batch_size=self.relay_batch)
            relay_cands = effective_relay_candidates(
                self.candidates, self.relay_candidates, beam_width=self.beam_width
            )
            later += self.stages * batch * relay_cands
        return tasks * self.repeats, later


@dataclass(slots=True)
class State:
    generation: int  # the next round to run
    incumbent: str
    tried: set[str]  # behavior digests of the seed and of every candidate compared in a finished round
    frontier: tuple[dict[str, Any], ...] = ()  # bounded Top-K active elite parents (1 <= len <= beam_width)


@dataclass(frozen=True, slots=True)
class Snapshot:
    """The expert guidance of one round: ledger events up to ``until``, and its digest per training task."""

    until: int
    guidance: dict[str, str | None]


def _slot(entry: dict[str, Any]) -> tuple[str, str, str | None, str, int]:
    return entry["harness"], entry["role"], entry.get("candidate"), entry["task"], entry["replicate"]


def usable(entry: dict[str, Any]) -> bool:
    """An episode whose score measures its harness: the agent ran, its forecasts are stored, and its scored program
    was judged to the end. A judging that ended as the machine's load can make it end (``HOST_SENSITIVE``) counts
    only once a second judging confirmed it (``judge_steady``). Counted, 3 timed-out judgings of unchanged start
    templates entered evo:173a8ea6a062's comparisons, and its evolvers read the incumbent's mean as +0.098 where
    its template scores about +0.224."""

    if entry.get("status") not in SCORED_STATUSES or not entry.get("predictions"):
        return False
    score = entry.get("score")
    if score is not None and not is_finite(score):
        return False
    return score_usable(entry.get("score_status"), entry.get("score_rejudged"))


def _scored_program(scored: dict[str, Any]) -> dict[str, Any]:
    return {"program_digest": scored.get("digest"), "scored_start": bool(scored.get("start")),
            "score_stage": scored.get("stage"), "judge_protocol": scored.get("judge_protocol"),
            "score_status": scored.get("status"), "score_rejudged": bool(scored.get("rejudged"))}


def _extract_start_local_score(
    source: Mapping[str, Any] | None = None,
    *,
    started: Mapping[str, Any] | None = None,
) -> float | None:
    """Extract the visible local start-template score from an episode result or ``episode_started`` body."""

    for container in (source, started):
        if not isinstance(container, Mapping):
            continue
        direct = finite_float(container.get("start_local_score"))
        if direct is not None:
            return direct
        start_obj = container.get("start")
        if isinstance(start_obj, Mapping):
            local_obj = start_obj.get("local")
            if isinstance(local_obj, Mapping):
                sc = finite_float(local_obj.get("score"))
                if sc is not None:
                    return sc
    return None


_is_provider_starved = is_provider_starved


def _entry_throttle_cap_saturated(entry: Mapping[str, Any]) -> bool:
    """True when an episode record explicitly flags or mathematically saturated (>=90%) its throttle cap."""

    if not isinstance(entry, Mapping):
        return False
    stats = entry.get("stats") if isinstance(entry.get("stats"), Mapping) else {}
    for src in (entry, stats):
        raw = src.get("throttle_cap_saturated")
        if isinstance(raw, bool):
            return raw
    throttle_comp = finite_float(
        entry.get("throttle_compensated_seconds", stats.get("throttle_compensated_seconds"))
    )
    if throttle_comp is None or throttle_comp <= 0.0:
        return False
    throttle_cap = finite_float(
        entry.get("throttle_compensation_cap", stats.get("throttle_compensation_cap"))
    )
    if throttle_cap is None:
        budget_s = finite_float(entry.get("budget_seconds", stats.get("budget_seconds")))
        if budget_s is not None and budget_s > 0.0:
            throttle_cap = min(0.50 * budget_s, 900.0)
    if throttle_cap is None or throttle_cap <= 0.0:
        return False
    return throttle_comp >= 0.90 * throttle_cap - 1e-9


def _median_positive_tps(entries: Sequence[Mapping[str, Any]]) -> float | None:
    """Median positive finite ``streaming_tokens_per_sec`` across non-fast-track episodes."""

    vals: list[float] = []
    for entry in entries:
        if not isinstance(entry, Mapping) or entry.get("fast_track"):
            continue
        stats = entry.get("stats") if isinstance(entry.get("stats"), Mapping) else {}
        tps = finite_float(entry.get("streaming_tokens_per_sec", stats.get("streaming_tokens_per_sec")))
        if tps is not None and tps > 0.0:
            vals.append(float(tps))
    if not vals:
        return None
    vals.sort()
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 == 1 else 0.5 * (vals[mid - 1] + vals[mid])


def _stale_tps_stochastic_reuse_triggered(
    reused_entries: Sequence[Mapping[str, Any]],
    live_entries: Sequence[Mapping[str, Any]],
    *,
    tps_ratio: float = STALE_TPS_REUSE_RATIO,
    saturated_share: float = STALE_TPS_SATURATED_SHARE,
) -> bool:
    """Guard stale *stochastic* ``reuse_incumbent`` under extreme provider slowdowns.

    Returns ``True`` iff:
    1. ``reused_entries`` are stochastic (non-fast-track and template retention < ``AUTO_FAST_TRACK_KEEP``);
    2. Live non-fast-track, non-reused episodes have median ``streaming_tokens_per_sec < 0.60 * reused_median_tps``;
    3. Live episodes saturate the throttle compensation cap (``>= 50%`` with ``throttle_cap_saturated=True``).

    Never fires on deterministic fast-track, high-retention template reuse, normal runs, or moderate
    slowdowns absorbed cleanly below the throttle cap.
    """

    reused_list = [e for e in reused_entries if isinstance(e, Mapping) and not e.get("fast_track")]
    if not reused_list:
        return False
    scored_flags = [bool(e.get("scored_start")) for e in reused_list if "scored_start" in e]
    is_stochastic = bool(scored_flags) and (
        (sum(scored_flags) / len(scored_flags)) < AUTO_FAST_TRACK_KEEP
    )
    if not is_stochastic:
        return False
    live_list = [
        e
        for e in live_entries
        if isinstance(e, Mapping) and not e.get("fast_track") and not e.get("reused")
    ]
    if not live_list:
        return False
    reused_med_tps = _median_positive_tps(reused_list)
    live_med_tps = _median_positive_tps(live_list)
    if reused_med_tps is None or live_med_tps is None or reused_med_tps <= 0.0:
        return False
    if live_med_tps >= float(tps_ratio) * reused_med_tps:
        return False
    sat_count = sum(1 for e in live_list if _entry_throttle_cap_saturated(e))
    return (sat_count / len(live_list)) >= float(saturated_share) - 1e-9


def _recent_live_episodes_after(
    view: Mapping[str, Any],
    *,
    after_generation: int,
    current_generation: int,
) -> list[Mapping[str, Any]]:
    """Collect the freshest live (non-fast-track, non-reused) episodes strictly newer than ``after_generation``.

    Prefers completed relay stages in ``current_generation`` when present, otherwise inspects the newest
    finished round with ``after_generation < src_gen < current_generation``.
    """

    rounds = view.get("rounds") or ()
    cur_relay_live: list[Mapping[str, Any]] = []
    for round_ in reversed(rounds):
        if not isinstance(round_, Mapping):
            continue
        r_gen = int(round_.get("generation", -1))
        if not round_.get("finished") and r_gen == current_generation and r_gen > after_generation:
            for st in round_.get("relay_stages") or ():
                if not isinstance(st, Mapping) or not st.get("finished"):
                    continue
                for ep in st.get("episodes") or ():
                    if isinstance(ep, Mapping) and not ep.get("fast_track") and not ep.get("reused"):
                        cur_relay_live.append(ep)
    if cur_relay_live:
        return cur_relay_live
    for round_ in reversed(rounds):
        if not isinstance(round_, Mapping) or not round_.get("finished"):
            continue
        r_gen = int(round_.get("generation", -1))
        if r_gen <= after_generation or r_gen >= current_generation:
            continue
        live = [
            ep
            for ep in (round_.get("episodes") or ())
            if isinstance(ep, Mapping) and not ep.get("fast_track") and not ep.get("reused")
        ]
        if not live:
            live = [
                ep
                for st in (round_.get("relay_stages") or ())
                if isinstance(st, Mapping)
                for ep in (st.get("episodes") or ())
                if isinstance(ep, Mapping) and not ep.get("fast_track") and not ep.get("reused")
            ]
        if live:
            return live
    return []


def _episode_health_fields(
    source: Mapping[str, Any],
    *,
    budget_seconds: float | None = None,
    scored: Mapping[str, Any] | None = None,
    started: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compact ex-ante episode health summary persisted onto round episode entries for reuse/baseline gating."""

    stats_map = source.get("stats") if isinstance(source.get("stats"), Mapping) else {}
    lost = finite_float(source.get("lost_seconds")) or 0.0
    stalled = finite_float(source.get("stalled_seconds")) or 0.0
    extended = finite_float(source.get("extended_seconds")) or 0.0
    hard_comp = finite_float(
        source.get("hard_stall_compensated_seconds", stats_map.get("hard_stall_compensated_seconds"))
    )
    slow_comp = finite_float(
        source.get("slow_wait_compensated_seconds", stats_map.get("slow_wait_compensated_seconds"))
    )
    throttle_excess = finite_float(
        source.get("throttle_excess_seconds", stats_map.get("throttle_excess_seconds"))
    )
    throttle_comp = finite_float(
        source.get("throttle_compensated_seconds", stats_map.get("throttle_compensated_seconds"))
    )
    ttfb_excess = finite_float(source.get("ttfb_excess_seconds", stats_map.get("ttfb_excess_seconds")))
    stream_pause = finite_float(source.get("stream_pause_seconds", stats_map.get("stream_pause_seconds")))
    stream_tps = finite_float(source.get("streaming_tokens_per_sec", stats_map.get("streaming_tokens_per_sec")))
    baseline_tps = finite_float(source.get("baseline_stream_tps", stats_map.get("baseline_stream_tps")))
    asleep_s = finite_float(source.get("asleep_seconds"))
    eff_stall_comp = hard_comp if hard_comp is not None else extended
    uncomp = round(max(0.0, max(lost, stalled) - eff_stall_comp), 1)
    raw_evals = source.get("local_evaluations")
    raw_subs = source.get("submissions")
    raw_acc_subs = source.get("accepted_submissions", stats_map.get("accepted_submissions"))
    scored_map = scored if isinstance(scored, Mapping) else (
        source.get("scored") if isinstance(source.get("scored"), Mapping) else {}
    )
    start_local = _extract_start_local_score(source, started=started)
    explicit_keep_raw = source.get("explicit_keep_start", stats_map.get("explicit_keep_start"))
    outcome = classify_episode_outcome(
        source,
        scored=scored_map if scored_map else None,
        budget_seconds=budget_seconds,
        baseline_stream_tps=baseline_tps,
    )
    out: dict[str, Any] = {
        "exit_code": source.get("exit_code"),
        "local_evaluations": int(raw_evals) if isinstance(raw_evals, int) and not isinstance(raw_evals, bool) else None,
        "submissions": int(raw_subs) if isinstance(raw_subs, int) and not isinstance(raw_subs, bool) else None,
        "uncompensated_lost_seconds": uncomp,
        "kept_start": bool(source.get("kept_start")),
        **({"explicit_keep_start": bool(explicit_keep_raw)} if isinstance(explicit_keep_raw, bool) else {}),
        "auto_ratchet": bool(
            scored_map.get("auto_ratchet") if "auto_ratchet" in scored_map else source.get("auto_ratchet")
        ),
        "auto_workspace_ratchet": bool(
            scored_map.get("auto_workspace_ratchet")
            if "auto_workspace_ratchet" in scored_map
            else source.get("auto_workspace_ratchet")
        ),
        "tool_loop_aborted": outcome.tool_loop_aborted,
        "start_local_score": round(float(start_local), 6) if start_local is not None else None,
    }
    if isinstance(raw_acc_subs, int) and not isinstance(raw_acc_subs, bool):
        out["accepted_submissions"] = int(raw_acc_subs)
    elif "start" in scored_map:
        out["accepted_submissions"] = 1 if episode_has_accepted_submission(source, scored=scored_map) else 0
    if extended > 0.0:
        out["extended_seconds"] = round(float(extended), 1)
    if hard_comp is not None and hard_comp > 0.0:
        out["hard_stall_compensated_seconds"] = round(float(hard_comp), 1)
    if slow_comp is not None and (slow_comp > 0.0 or (hard_comp is not None and hard_comp > 0.0)):
        out["slow_wait_compensated_seconds"] = round(float(slow_comp), 1)
    if throttle_excess is not None and throttle_excess > 0.0:
        out["throttle_excess_seconds"] = round(float(throttle_excess), 1)
    if throttle_comp is not None and throttle_comp > 0.0:
        out["throttle_compensated_seconds"] = round(float(throttle_comp), 1)
    raw_throttle_sat: bool | None = (
        source["throttle_cap_saturated"]
        if isinstance(source.get("throttle_cap_saturated"), bool)
        else (
            stats_map["throttle_cap_saturated"]
            if isinstance(stats_map.get("throttle_cap_saturated"), bool)
            else None
        )
    )
    if raw_throttle_sat is None and throttle_comp is not None and throttle_comp > 0.0:
        throttle_cap = finite_float(
            source.get("throttle_compensation_cap", stats_map.get("throttle_compensation_cap"))
        )
        if (
            throttle_cap is None
            and budget_seconds is not None
            and is_finite(budget_seconds)
            and float(budget_seconds) > 0.0
        ):
            throttle_cap = min(0.50 * float(budget_seconds), 900.0)
        if throttle_cap is not None and throttle_cap > 0.0:
            raw_throttle_sat = throttle_comp >= 0.90 * throttle_cap - 1e-9
    if isinstance(raw_throttle_sat, bool):
        out["throttle_cap_saturated"] = raw_throttle_sat
    if ttfb_excess is not None and ttfb_excess > 0.0:
        out["ttfb_excess_seconds"] = round(float(ttfb_excess), 1)
    if stream_pause is not None and stream_pause > 0.0:
        out["stream_pause_seconds"] = round(float(stream_pause), 1)
    if stream_tps is not None and stream_tps >= 0.0:
        out["streaming_tokens_per_sec"] = round(float(stream_tps), 2)
    if baseline_tps is not None and baseline_tps > 0.0:
        out["baseline_stream_tps"] = round(float(baseline_tps), 2)
    if asleep_s is not None and asleep_s > 0.0:
        out["asleep_seconds"] = round(float(asleep_s), 1)

    excess_wait: float | None = None
    for src in (source, stats_map):
        val = finite_float(src.get("excess_slow_wait_seconds"))
        if val is not None and (excess_wait is None or val > excess_wait):
            excess_wait = val
    if excess_wait is not None and excess_wait > 0.0:
        out["excess_slow_wait_seconds"] = round(float(excess_wait), 1)

    uncomp_excess_explicit: float | None = None
    for src in (source, stats_map):
        val = finite_float(src.get("uncompensated_excess_slow_wait_seconds"))
        if val is not None:
            clamped = max(0.0, float(val))
            if uncomp_excess_explicit is None or clamped > uncomp_excess_explicit:
                uncomp_excess_explicit = clamped
    uncomp_excess_wait = (
        uncomp_excess_explicit
        if uncomp_excess_explicit is not None
        else (
            max(0.0, float(excess_wait) - max(0.0, slow_comp or 0.0) - max(0.0, throttle_comp or 0.0))
            if excess_wait is not None
            else None
        )
    )
    if uncomp_excess_wait is not None and (
        uncomp_excess_explicit is not None
        or uncomp_excess_wait > 0.0
        or (excess_wait is not None and excess_wait > 0.0)
    ):
        out["uncompensated_excess_slow_wait_seconds"] = round(float(uncomp_excess_wait), 1)

    has_split_source = any(
        k in src
        for src in (source, stats_map)
        for k in (
            "ttfb_excess_seconds",
            "stream_pause_seconds",
            "throttle_excess_seconds",
            "throttle_compensated_seconds",
            "output_tokens",
            "streaming_tokens_per_sec",
            "uncompensated_excess_slow_wait_seconds",
            "baseline_stream_tps",
        )
    )
    explicit_false = source.get("provider_starved") is False or stats_map.get("provider_starved") is False
    if outcome.provider_starved:
        out["provider_starved"] = True
    elif (has_split_source or outcome.tool_loop_aborted) and (
        explicit_false
        or outcome.tool_loop_aborted
        or source.get("status") == "finished"
        or "ttfb_excess_seconds" in out
        or "stream_pause_seconds" in out
        or "throttle_excess_seconds" in out
        or "streaming_tokens_per_sec" in out
        or "uncompensated_excess_slow_wait_seconds" in out
    ):
        out["provider_starved"] = False
        if ttfb_excess is not None and "ttfb_excess_seconds" not in out:
            out["ttfb_excess_seconds"] = round(float(ttfb_excess), 1)
    if budget_seconds is not None and is_finite(budget_seconds):
        out["budget_seconds"] = round(float(budget_seconds), 1)
    return out


def _is_high_extension_relay_outlier(entry: Mapping[str, Any]) -> bool:
    """True when a relay episode received excessive slow-wait/total wall-clock extension (>40% of budget)
    without compensating real outage loss, which would asymmetrically bias pooled incumbent baselines."""

    budget_s = finite_float(entry.get("budget_seconds"))
    if budget_s is None or budget_s <= 0.0:
        return False
    slow_comp = finite_float(entry.get("slow_wait_compensated_seconds"))
    hard_comp = finite_float(entry.get("hard_stall_compensated_seconds"))
    ext = finite_float(entry.get("extended_seconds"))
    if slow_comp is not None:
        eff_ext = slow_comp
    elif hard_comp is not None and ext is not None:
        eff_ext = max(0.0, ext - hard_comp)
    else:
        eff_ext = ext
    if eff_ext is None or eff_ext <= 0.0:
        return False
    uncomp = finite_float(entry.get("uncompensated_lost_seconds")) or 0.0
    return uncomp <= 0.0 and eff_ext > RELAY_INCUMBENT_MAX_EXTENSION_SHARE * budget_s


def _needs_health_ledger_lookup(entry: Mapping[str, Any]) -> bool:
    """True when an episode entry lacks health fields needed for reuse/pool gating and has an episode id."""

    if not entry.get("episode"):
        return False
    has_v1 = (
        "exit_code" in entry
        or "local_evaluations" in entry
        or "submissions" in entry
        or "uncompensated_lost_seconds" in entry
    )
    if not has_v1:
        return True
    is_timeout_or_fail = (entry.get("status") in ("timeout", "tool_loop_aborted")) or (
        entry.get("exit_code") not in (0, None)
    )
    if is_timeout_or_fail:
        if "tool_loop_aborted" not in entry:
            return True
        if "accepted_submissions" not in entry and "scored_start" not in entry:
            return True
        if (
            "kept_start" not in entry
            or "auto_ratchet" not in entry
            or "auto_workspace_ratchet" not in entry
        ):
            return True
    return False


def _entry_probe_pass_rate(entry: Mapping[str, Any]) -> float | None:
    """Extract finite counterfactual probe pass rate from an episode entry when probes ran."""

    probes = entry.get("probes")
    if not isinstance(probes, Mapping):
        return None
    status = str(probes.get("probe_status") or "").strip().lower()
    if status in ("error", "missing", "skipped_inactive", "not_declared", "skipped_early_exit"):
        return None
    rate = finite_float(probes.get("probe_pass_rate"))
    if rate is None:
        return None
    return max(0.0, min(1.0, float(rate)))


def _task_entries_unstable_for_reuse(
    entries: Sequence[Mapping[str, Any]],
    *,
    task_cap: float | None = None,
) -> bool:
    """True when a task's reusable stochastic incumbent replicates exhibit high low-N dispersion
    that should trigger targeted incremental refresh instead of freezing an N<=2 lucky spike."""

    scores = [s for e in entries if (s := finite_float(e.get("score"))) is not None]
    if len(scores) < 2:
        return False
    if entries and all(bool(e.get("scored_start")) for e in entries if isinstance(e, Mapping)):
        return False
    max_spread = REUSE_TASK_MAX_SPREAD
    if task_cap is not None and is_finite(task_cap) and float(task_cap) > 0.0:
        max_spread = min(0.12, max(0.08, 3.5 * float(task_cap)))
    if len(scores) <= 2:
        lo, hi = min(scores), max(scores)
        if (hi - lo) > max_spread:
            return True
    return False


def _group_usable_task_peers(
    entries: Sequence[Mapping[str, Any]],
    *,
    harness: str | None = None,
) -> dict[str, list[Mapping[str, Any]]]:
    """Group non-fast-track, non-same-run-reused usable episodes by task ID."""

    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        if harness and entry.get("harness") != harness:
            continue
        if (
            entry.get("fast_track")
            or is_same_run_reuse(entry)
            or not usable(dict(entry))
            or entry.get("score_limits_match") is False
            or entry.get("score_stage") not in (None, SCORED_STAGE)
        ):
            continue
        tid = str(entry.get("task") or "")
        if tid:
            grouped.setdefault(tid, []).append(entry)
    return grouped


def _episode_healthy_for_reuse(
    entry: Mapping[str, Any],
    *,
    ledger: Ledger | None = None,
    check_crash_outlier: bool = True,
    peers: Sequence[Mapping[str, Any]] | None = None,
) -> bool:
    """Strict ex-ante infrastructure/execution validity check for episode reuse and arm filtering.

    Delegates directly to ``episodes.outcome.classify_episode_outcome(...).infra_valid`` — NEVER
    conditioning on hidden evaluation score ``Y``, hidden probe pass rate, or peer score divergence
    (``check_crash_outlier`` and ``peers`` are accepted only for signature compatibility). Forms an
    exact closed partition with ``_should_retry_degenerate_episode`` (zero dead zone).
    """

    del check_crash_outlier, peers
    if not isinstance(entry, Mapping):
        return False
    payload: dict[str, Any] = dict(entry)
    budget_s = finite_float(payload.get("budget_seconds"))
    scored_body: Mapping[str, Any] | None = (
        payload.get("scored") if isinstance(payload.get("scored"), Mapping) else None
    )
    if _needs_health_ledger_lookup(payload) and ledger is not None:
        ep_id = str(payload.get("episode") or source_incumbent_episode_id(payload) or "")
        if ep_id:
            try:
                ep_events = ledger.events(ep_id)
            except Exception:
                ep_events = []
        else:
            ep_events = []
        if ep_events:
            started_body: Mapping[str, Any] = {}
            scored_ev: Mapping[str, Any] = {}
            finished_body: Mapping[str, Any] = {}
            for ev in ep_events:
                if ev.kind == "episode_started" and isinstance(ev.body, Mapping):
                    started_body = ev.body
                elif ev.kind == "episode_scored" and isinstance(ev.body, Mapping):
                    scored_ev = ev.body
                elif ev.kind == "episode_finished" and isinstance(ev.body, Mapping):
                    finished_body = ev.body
            if finished_body or scored_ev or started_body:
                mins = finite_float(started_body.get("minutes"))
                resolved_budget = mins * 60.0 if (mins is not None and mins > 0) else budget_s
                derived = _episode_health_fields(
                    finished_body,
                    budget_seconds=resolved_budget,
                    scored=scored_ev,
                    started=started_body,
                )
                merged_payload: dict[str, Any] = dict(derived)
                if finished_body.get("status") is not None:
                    merged_payload["status"] = finished_body.get("status")
                if finished_body.get("termination_reason") is not None:
                    merged_payload["termination_reason"] = finished_body.get("termination_reason")
                if "start" in scored_ev:
                    merged_payload["scored_start"] = bool(scored_ev.get("start"))
                for k, v in payload.items():
                    if v is not None or k not in merged_payload:
                        merged_payload[k] = v
                payload = merged_payload
                if scored_ev:
                    scored_body = scored_ev
                if resolved_budget is not None:
                    budget_s = resolved_budget
    return classify_episode_outcome(
        payload,
        scored=scored_body,
        budget_seconds=budget_s,
    ).infra_valid


def _bootstrap_graduation_gate(
    best_hard: Mapping[str, Any] | None,
    *,
    inc_tpl_score: float,
    inc_agent_score: float,
    group_inc_agent: Mapping[str, float] | None = None,
    max_group_deficit: float = BOOTSTRAP_MAX_STEPS_MAX_GROUP_DEFICIT,
    reason_prefix: str = "max_steps",
) -> tuple[bool, str]:
    """Unified bootstrap graduation gate enforcing baseline closeness, task non-collapse, and group balance.

    Applied identically to early plateau graduation, 2-step stall graduation, and forced ``max_steps`` graduation
    so sub-baseline templates, single-task collapses (< -0.05), or severe domain-group deficits can never graduate
    into an expensive full-episode anchoring valley.
    """

    if best_hard is None:
        return False, "hard_gates_not_passed"
    bh_score = finite_float(best_hard.get("det_score"))
    if bh_score is None or bh_score <= inc_tpl_score:
        return False, "hard_gates_not_passed"
    if inc_agent_score > BOOTSTRAP_MAX_STEPS_AGENT_BASELINE_FLOOR:
        if bh_score < BOOTSTRAP_MAX_STEPS_MIN_AGENT_SHARE * inc_agent_score:
            return False, f"{reason_prefix}_below_agent_baseline"
    elif bh_score <= 0.0:
        return False, f"{reason_prefix}_below_agent_baseline"
    raw_tasks = best_hard.get("task_scores")
    if isinstance(raw_tasks, Mapping) and raw_tasks:
        task_vals = [sc for v in raw_tasks.values() if (sc := finite_float(v)) is not None]
        if task_vals and min(task_vals) < BOOTSTRAP_MAX_STEPS_MIN_TASK_SCORE:
            return False, f"{reason_prefix}_task_collapse"
    raw_groups = best_hard.get("group_scores")
    if isinstance(raw_groups, Mapping) and raw_groups and group_inc_agent:
        deficits = [
            float(inc_g) - gv
            for grp, inc_g in group_inc_agent.items()
            if grp in raw_groups and is_finite(inc_g) and (gv := finite_float(raw_groups[grp])) is not None
        ]
        if deficits and max(deficits) > float(max_group_deficit):
            return False, f"{reason_prefix}_group_deficit"
    return True, f"{reason_prefix}_hard_gates_passed"


def _bootstrap_max_steps_graduation_reason(
    best_hard: Mapping[str, Any] | None,
    *,
    inc_tpl_score: float,
    inc_agent_score: float,
    group_inc_agent: Mapping[str, float] | None = None,
) -> tuple[bool, str]:
    """Gate forced ``max_steps`` bootstrap graduation on baseline closeness, task non-collapse, and group balance."""

    return _bootstrap_graduation_gate(
        best_hard,
        inc_tpl_score=inc_tpl_score,
        inc_agent_score=inc_agent_score,
        group_inc_agent=group_inc_agent,
        max_group_deficit=BOOTSTRAP_MAX_STEPS_MAX_GROUP_DEFICIT,
        reason_prefix="max_steps",
    )


def _bootstrap_cold_start_stepping_stone_eligible(
    cand: Mapping[str, Any] | None,
    *,
    inc_tpl_score: float,
    inc_agent_score: float,
    group_inc_agent: Mapping[str, float] | None = None,
    max_group_deficit: float = BOOTSTRAP_MAX_STEPS_MAX_GROUP_DEFICIT,
) -> bool:
    """Whether a bootstrap candidate qualifies for variance-reduction cold-start stepping-stone graduation.

    Applies ONLY when incumbent is a naive ``seed`` template (``inc_tpl_score <= COLD_START_NAIVE_LOCAL_SCORE``).
    Requires ALL hard gates passed with full probes (100% when probes exist), zero diagnostic violations/errors,
    strictly positive score on every task (zero task regressions at or below 0), substantial lift above naive
    seed (``det_score >= max(0.10, inc_tpl_score + 0.10)``), ``det_score >= 0.85 * inc_agent_score``, and
    healthy domain-group balance. Escapes the high-variance naive ``seed`` stochastic MDE trap safely.
    """

    if (
        cand is None
        or not is_finite(inc_tpl_score)
        or float(inc_tpl_score) > COLD_START_NAIVE_LOCAL_SCORE + 1e-12
    ):
        return False
    if not cand.get("hard_gates_passed"):
        return False
    if not cand.get("probe_passed"):
        return False
    pr = finite_float(cand.get("probe_pass_rate"))
    if pr is not None and pr < 1.0 - 1e-9:
        return False
    if not cand.get("diag_passed"):
        return False
    if cand.get("diagnostic_violations") or cand.get("diagnostic_errors"):
        return False
    det_score = finite_float(cand.get("det_score"))
    if det_score is None or det_score <= float(inc_tpl_score):
        return False
    min_abs = max(
        BOOTSTRAP_STEPPING_STONE_MIN_SCORE,
        float(inc_tpl_score) + BOOTSTRAP_STEPPING_STONE_MIN_SCORE,
    )
    if det_score < min_abs - 1e-12:
        return False
    if (
        inc_agent_score > BOOTSTRAP_MAX_STEPS_AGENT_BASELINE_FLOOR
        and det_score < BOOTSTRAP_MAX_STEPS_MIN_AGENT_SHARE * float(inc_agent_score) - 1e-12
    ):
        return False
    raw_tasks = cand.get("task_scores")
    if not isinstance(raw_tasks, Mapping) or not raw_tasks:
        return False
    for raw_v in raw_tasks.values():
        tv = finite_float(raw_v)
        if tv is None or tv <= 0.0:
            return False
    ok_gate, _ = _bootstrap_graduation_gate(
        cand,
        inc_tpl_score=inc_tpl_score,
        inc_agent_score=inc_agent_score,
        group_inc_agent=group_inc_agent,
        max_group_deficit=max_group_deficit,
        reason_prefix="max_steps",
    )
    return bool(ok_gate)


def _select_bootstrap_frontier(
    candidates: Sequence[Mapping[str, Any]],
    *,
    rank_fn: Callable[[Mapping[str, Any]], tuple[Any, ...]],
    inc_tpl_score: float,
    group_names: Sequence[str] = (),
    base_width: int = BOOTSTRAP_FRONTIER_WIDTH,
    max_saved: int = BOOTSTRAP_FRONTIER_MAX_SAVED,
) -> list[dict[str, Any]]:
    """Retain the overall bootstrap leader plus distinct probe and per-group specialists (bounded by ``max_saved``).

    Preserves complementary specialists (e.g. a high-probe / strong-group specialist alongside the top overall
    candidate) so post-bootstrap generations can cross-breed or route across regimes instead of erasing them.
    """

    ranked = sorted((dict(item) for item in candidates), key=rank_fn, reverse=True)
    if not ranked:
        return []
    cap = max(max(1, int(base_width)), int(max_saved))
    selected: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def _key(item: Mapping[str, Any]) -> str:
        return str(item.get("behavior") or item.get("digest") or item.get("label") or "")

    def _add(item: Mapping[str, Any], role: str) -> None:
        k = _key(item)
        if not k or k in seen_keys or len(selected) >= cap:
            return
        seen_keys.add(k)
        rec = dict(item)
        rec.setdefault("frontier_role", role)
        selected.append(rec)

    _add(ranked[0], "overall")

    # Eligible specialist pool: positive gain over seed template and clean diagnostics (preferring hard_gates_passed)
    specialist_pool = [
        item for item in ranked
        if (sc := finite_float(item.get("det_score"))) is not None
        and sc > inc_tpl_score
        and (item.get("hard_gates_passed") or item.get("diag_passed"))
    ]

    # 1) Best counterfactual probe specialist (when meaningfully higher probe rate than already selected)
    best_sel_probe = max(
        (pr for it in selected if (pr := finite_float(it.get("probe_pass_rate"))) is not None),
        default=-1.0,
    )
    probe_cands = [
        item for item in specialist_pool
        if _key(item) not in seen_keys and (pr := finite_float(item.get("probe_pass_rate"))) is not None
        and pr >= best_sel_probe + 0.02
    ]
    if probe_cands:
        probe_best = max(
            probe_cands,
            key=lambda it: (
                1 if it.get("hard_gates_passed") else 0,
                finite_float(it.get("probe_pass_rate")) or -1.0,
                rank_fn(it),
            ),
        )
        _add(probe_best, "probe_specialist")

    # 2) Best per-group specialist for each domain group (when meaningfully beating all already-selected entries)
    all_groups = sorted(
        {str(g) for g in group_names if g}
        | {
            str(g)
            for item in specialist_pool
            if isinstance(item.get("group_scores"), Mapping)
            for g in item["group_scores"]
        }
    )
    for grp in all_groups:
        if len(selected) >= cap:
            break
        best_sel_grp = max(
            (
                gv
                for it in selected
                if isinstance(it.get("group_scores"), Mapping)
                and (gv := finite_float(it["group_scores"].get(grp))) is not None
            ),
            default=float("-inf"),
        )
        grp_cands = [
            item for item in specialist_pool
            if _key(item) not in seen_keys
            and isinstance(item.get("group_scores"), Mapping)
            and (gv := finite_float(item["group_scores"].get(grp))) is not None
            and gv >= best_sel_grp + 0.01
        ]
        if grp_cands:
            grp_best = max(
                grp_cands,
                key=lambda it, g=grp: (
                    1 if it.get("hard_gates_passed") else 0,
                    finite_float((it.get("group_scores") or {}).get(g)) or float("-inf"),
                    rank_fn(it),
                ),
            )
            _add(grp_best, f"group_specialist:{grp}")

    # 3) Fill remaining core beam slots up to base_width with top overall runners-up
    for item in ranked[1:]:
        if len(selected) >= max(1, int(base_width)):
            break
        _add(item, "runner_up")

    if len(selected) > 1:
        selected = [selected[0], *sorted(selected[1:], key=rank_fn, reverse=True)]
    return selected


def _is_check_candidate_tool_name(name: Any) -> bool:
    s = str(name or "").strip()
    return s == "check_candidate" or s.endswith("__check_candidate")


def _parse_check_candidate_rejection_result(raw_result: Any) -> bool:
    """True when a completed in-session ``check_candidate`` MCP result is a deterministic gate rejection."""

    if isinstance(raw_result, Mapping):
        return (
            raw_result.get("ok") is False
            and raw_result.get("status") == "invalid"
            and bool(raw_result.get("problems"))
            and not bool(raw_result.get("collect_timed_out"))
        )
    if not isinstance(raw_result, str) or not raw_result.strip():
        return False
    text = raw_result.strip()
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    if isinstance(parsed, Mapping):
        return (
            parsed.get("ok") is False
            and parsed.get("status") == "invalid"
            and bool(parsed.get("problems"))
            and not bool(parsed.get("collect_timed_out"))
        )
    # Truncated JSON (>20KB mcp_calls.jsonl limit): inspect the full retained payload (not just [:4096])
    # and accept both pretty-printed ("ok": false) and compact ("ok":false) JSON formatting.
    if (
        not re.search(r'"ok"\s*:\s*false\b', text)
        or not re.search(r'"status"\s*:\s*"invalid"', text)
        or re.search(r'"collect_timed_out"\s*:\s*true\b', text)
    ):
        return False
    prob_match = re.search(r'"problems"\s*:\s*\[([^\]]*)', text, re.DOTALL)
    return bool(prob_match and prob_match.group(1).strip())


def _completed_in_session_check_candidate_failures(outcome: Mapping[str, Any]) -> int | None:
    """Count completed in-session ``check_candidate`` deterministic gate rejections from explicit telemetry
    or the sealed on-disk ``mcp_calls.jsonl(.gz)`` log (which closes BEFORE post-session ``collect()`` runs).
    Returns ``None`` when neither source is available."""

    for container in (outcome, outcome.get("session")):
        if not isinstance(container, Mapping):
            continue
        for key in ("in_session_check_candidate_failures", "check_candidate_failures"):
            val = container.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                return max(0, val)
    session = outcome.get("session")
    traj = session.get("trajectory") if isinstance(session, Mapping) else None
    traj_dir = traj.get("dir") if isinstance(traj, Mapping) else None
    if isinstance(traj_dir, (str, Path)) and str(traj_dir).strip():
        base = Path(str(traj_dir))
        for fname, is_gz in (("mcp_calls.jsonl.gz", True), ("mcp_calls.jsonl", False)):
            path = base / fname
            if not path.is_file():
                continue
            count = 0
            try:
                opener = gzip.open if is_gz else open
                with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(rec, Mapping):
                            continue
                        if not _is_check_candidate_tool_name(rec.get("tool")) or rec.get("error"):
                            continue
                        if _parse_check_candidate_rejection_result(rec.get("result")):
                            count += 1
                return count
            except OSError:
                continue
    return None


def _has_deterministic_gate_rejections(outcome: Mapping[str, Any], *, min_failures: int = 2) -> bool:
    """True when an evolver session with 0 proposed candidates already failed >= ``min_failures`` completed
    in-session deterministic ``check_candidate`` quality/probe gates (excluding host post-session ``collect()``
    invalidations on unverified or timed-out drafts)."""

    threshold = max(1, int(min_failures))
    completed_failures = _completed_in_session_check_candidate_failures(outcome)
    if completed_failures is not None:
        return completed_failures >= threshold

    # Fallback when neither an explicit counter nor an on-disk MCP log is present: require BOTH >= threshold
    # in-session ``check_candidate`` tool calls AND >= 1 invalid candidate not attributable solely to collect().
    session = outcome.get("session")
    activity = session.get("activity") if isinstance(session, Mapping) else None
    tool_calls = activity.get("tool_calls") if isinstance(activity, Mapping) else None
    check_calls = 0
    if isinstance(tool_calls, Mapping):
        for tname, raw_cnt in tool_calls.items():
            if _is_check_candidate_tool_name(tname) and isinstance(raw_cnt, int) and not isinstance(raw_cnt, bool):
                check_calls += raw_cnt
    if check_calls < threshold:
        return False
    candidates = outcome.get("candidates") or ()
    invalid_gate_cands = sum(
        1
        for item in candidates
        if isinstance(item, Mapping)
        and item.get("status") == "invalid"
        and bool(item.get("problems"))
        and not bool(item.get("collect_timed_out"))
        and not bool(item.get("from_collect"))
        and item.get("checked_in_session") is not False
        and item.get("source") != "collect"
    )
    return invalid_gate_cands >= 1


TRIVIAL_DOC_SHELL_MAX_LINES_BY_PATH: dict[str, int] = {
    "memory/lessons.md": 40,
    "instructions.md": 15,
}
TRIVIAL_DOC_SHELL_PATHS = frozenset(TRIVIAL_DOC_SHELL_MAX_LINES_BY_PATH)
TRIVIAL_DOC_SHELL_MAX_LINES = max(TRIVIAL_DOC_SHELL_MAX_LINES_BY_PATH.values())


def _is_trivial_doc_only_shell_edit(
    changes: Sequence[Mapping[str, Any]],
    agent_changed: bool,
    *,
    harness: Harness | None = None,
    incumbent_root: Path | None = None,
    local_selection: str = DEFAULT_LOCAL_SELECTION,
    forbidden_terms_list: Collection[str] | None = None,
) -> bool:
    """True when a candidate edits ``template/`` (and optionally predictor-only ``modules/``) plus only bounded
    linted doc edits (<=40 lines in ``memory/lessons.md`` and/or <=15 lines in ``instructions.md``) with clean
    ``term_problems``, ``PROMPT_BLOAT_CHARS`` compliance, and zero ``instruction_warnings``."""

    if agent_changed or not changes:
        return False
    has_mod_changes = any(str(item.get("path") or "").startswith("modules/") for item in changes)
    predictor_only_mods = False
    if has_mod_changes:
        scopes = changed_module_scopes(changes, incumbent_root, getattr(harness, "root", None))
        if not is_predictor_only_modules(scopes):
            return False
        predictor_only_mods = True
    if not any(
        str(item.get("path") or "").startswith("template/")
        or (predictor_only_mods and str(item.get("path") or "").startswith("modules/"))
        for item in changes
    ):
        return False
    shell_changes = [
        item for item in changes
        if not str(item.get("path") or "").startswith("template/")
        and str(item.get("path") or "") != "harness.toml"
        and not (predictor_only_mods and str(item.get("path") or "").startswith("modules/"))
    ]
    if not shell_changes:
        return False
    lines_by_path: dict[str, int] = {}
    for item in shell_changes:
        path = str(item.get("path") or "")
        if path not in TRIVIAL_DOC_SHELL_MAX_LINES_BY_PATH:
            return False
        raw_add = item.get("added")
        raw_rem = item.get("removed")
        if (
            isinstance(raw_add, int)
            and not isinstance(raw_add, bool)
            and isinstance(raw_rem, int)
            and not isinstance(raw_rem, bool)
        ):
            item_lines = max(0, raw_add) + max(0, raw_rem)
        else:
            patch = str(item.get("patch") or "")
            patch_lines_n = sum(
                1 for line in patch.splitlines()
                if (line.startswith("+") and not line.startswith("+++"))
                or (line.startswith("-") and not line.startswith("---"))
            )
            if patch_lines_n == 0 and str(item.get("kind") or "") != "unchanged":
                return False
            item_lines = patch_lines_n
        lines_by_path[path] = lines_by_path.get(path, 0) + item_lines
    if any(count > TRIVIAL_DOC_SHELL_MAX_LINES_BY_PATH[path] for path, count in lines_by_path.items()):
        return False
    root = getattr(harness, "root", None)
    if isinstance(root, Path) and root.is_dir():
        prompt_chars = 0
        for rel in ("instructions.md", "memory/lessons.md"):
            doc_path = root / rel
            if doc_path.is_file() and not doc_path.is_symlink():
                with contextlib.suppress(OSError):
                    prompt_chars += len(doc_path.read_text(encoding="utf-8", errors="replace")[:200_000])
        if prompt_chars > PROMPT_BLOAT_CHARS:
            return False
        if instruction_warnings(root, local_selection=local_selection):
            return False
        if forbidden_terms_list and term_problems(root, forbidden_terms_list):
            return False
    return True


_is_same_run_reuse = is_same_run_reuse


def _bench_digest_matches(recorded_bench: Any, bench: Any) -> bool:
    """True when ``recorded_bench`` (dict identity or digest string) matches ``bench``."""

    if recorded_bench is None or bench is None:
        return False
    bench_dig = getattr(bench, "digest", None)
    bench_ident = getattr(bench, "identity", None)
    if isinstance(recorded_bench, str):
        return bool(bench_dig and recorded_bench == bench_dig)
    if isinstance(recorded_bench, Mapping):
        if bench_ident is not None and dict(recorded_bench) == dict(bench_ident):
            return True
        if bench_dig:
            with contextlib.suppress(Exception):
                return digest(dict(recorded_bench)) == bench_dig
    return False


def _prior_episode_model_tools_digest(
    started: Mapping[str, Any] | None,
    entry: Mapping[str, Any],
    prior_cfg: Mapping[str, Any] | None,
) -> str | None:
    """Extract canonical ``model_tools_digest`` for a prior-run episode (``""`` for Mode A, ``None`` if unknown)."""

    if isinstance(started, Mapping):
        if "model_tools" in started:
            raw_mt = started.get("model_tools")
            if raw_mt is None:
                return ""
            try:
                return model_tools_digest(raw_mt)
            except Exception:
                return None
        # Older Mode A episodes omit "model_tools" on episode_started; verify via prior_cfg if present.
        if isinstance(prior_cfg, Mapping) and bool(prior_cfg.get("model_tools_enabled")):
            try:
                return model_tools_digest(prior_cfg)
            except Exception:
                return None
        return ""
    raw_entry_mt = entry.get("model_tools_digest")
    if isinstance(raw_entry_mt, str):
        return raw_entry_mt
    if isinstance(prior_cfg, Mapping):
        if not bool(prior_cfg.get("model_tools_enabled")):
            return ""
        try:
            return model_tools_digest(prior_cfg)
        except Exception:
            return None
    return None


def _is_fast_track_eligible_candidate(candidate: Mapping[str, Any]) -> bool:
    """True when a single candidate is pure ``template_only`` (including predictor-only ``modules/``)
    or has at most a bounded linted doc-only shell edit (``trivial_doc_edit``)."""

    return bool(candidate.get("template_only") or candidate.get("trivial_doc_edit"))


def _partition_relay_stage_lanes(
    candidates: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition relay stage candidates into ``(ft_lane, agent_lane)`` preserving relative order.

    Pure-template / predictor-only-module / bounded-doc candidates enter ``ft_lane`` (deterministic
    fast-track evaluation), while substantive workflow / ``agent_tool`` / ``shared`` / ``audit_rule`` /
    shell candidates enter ``agent_lane`` (stochastic paired episode evaluation).
    """

    ft_lane: list[dict[str, Any]] = []
    agent_lane: list[dict[str, Any]] = []
    for item in candidates:
        if _is_fast_track_eligible_candidate(item):
            ft_lane.append(item)  # type: ignore[arg-type]
        else:
            agent_lane.append(item)  # type: ignore[arg-type]
    return ft_lane, agent_lane


def _merge_split_lane_rankings(
    ranked_ft: Sequence[dict[str, Any]],
    ranked_agent: Sequence[dict[str, Any]],
    *,
    constraints_active: bool = False,
    task_cap: float | None = DEFAULT_TASK_CAP,
    incumbent_voi_offset: float | None = None,
    protected_workflow_slot: bool = False,
) -> list[dict[str, Any]]:
    """Combine independently ranked fast-track and stochastic-agent relay lanes using dual-scale
    normalization (preventing incumbent VOI from inflating ``ft_lane`` over ``agent_lane``) and
    optionally protecting one feasible winning workflow/skill candidate slot in multi-slot beams."""

    combined = [*ranked_ft, *ranked_agent]
    if not combined:
        return []
    eff_cap = max(1e-9, float(task_cap)) if (task_cap is not None and is_finite(task_cap)) else DEFAULT_TASK_CAP
    voi_shift = (
        max(0.0, float(incumbent_voi_offset))
        if (incumbent_voi_offset is not None and is_finite(incumbent_voi_offset))
        else 0.0
    )

    def _normalized_deltas(row: Mapping[str, Any]) -> tuple[float | None, float | None]:
        rob = finite_float(row.get("robust_delta"))
        mean_d = finite_float(row.get("mean_delta"))
        is_agent = str(row.get("eval_lane") or "") == "agent"
        if not is_agent:
            return rob, mean_d
        prose_or_mem_only = is_prose_or_memory_only_candidate(row)
        reps = int(row.get("candidate_replicates") or 1)
        t_deltas = row.get("task_deltas") if isinstance(row.get("task_deltas"), Sequence) else None
        paired_n = int(row.get("paired") or 0)
        min_d_row = finite_float(row.get("min_delta"))
        min_sd_row = finite_float(row.get("min_delta_task_sd"))
        rob_shrunk, _ = shrink_stochastic_lane_delta(
            rob,
            task_deltas=t_deltas,
            paired=paired_n,
            min_delta=min_d_row,
            min_delta_task_sd=min_sd_row,
            replicates=reps,
            reference_mean=mean_d,
        )
        mean_shrunk, _ = shrink_stochastic_lane_delta(
            mean_d,
            task_deltas=t_deltas,
            paired=paired_n,
            min_delta=min_d_row,
            min_delta_task_sd=min_sd_row,
            replicates=reps,
        )
        tpl_d = finite_float(row.get("template_delta"))
        voi_lift = finite_float(row.get("agent_voi_lift"))
        non_degrading = mean_d is not None and mean_d >= -0.5 * eff_cap
        if tpl_d is not None and voi_lift is not None and non_degrading:
            if prose_or_mem_only:
                # NEVER boost pure prose/memory-only edits (template_delta == 0) via voi_shift/voi_lift
                return rob_shrunk, mean_shrunk
            shrunk_lift_raw = max(0.0, 0.5 * voi_lift)
            shrunk_lift, _ = shrink_stochastic_lane_delta(
                shrunk_lift_raw,
                task_deltas=t_deltas,
                paired=paired_n,
                min_delta=min_d_row,
                min_delta_task_sd=min_sd_row,
                replicates=reps,
            )
            unified = tpl_d + (shrunk_lift if shrunk_lift is not None else 0.0)
            return unified, unified
        if (
            voi_shift > 0.0
            and bool(row.get("beats_incumbent"))
            and non_degrading
            and not prose_or_mem_only
        ):
            adj = 0.5 * voi_shift
            return (
                (rob_shrunk + adj if rob_shrunk is not None else None),
                (mean_shrunk + adj if mean_shrunk is not None else None),
            )
        return rob_shrunk, mean_shrunk

    def _lane_row_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
        paired = int(row.get("paired") or 0)
        total = int(row.get("total_tasks") or 0)
        min_req = max(1, math.ceil(0.75 * total)) if total > 0 else 1
        has_min = paired >= min_req if total > 0 else paired > 0
        full_cov = total > 0 and paired >= total
        rob, mean_d = _normalized_deltas(row)
        min_d = finite_float(row.get("min_delta"))
        mean_sc = finite_float(row.get("mean_score"))
        win_r = finite_float(row.get("win_rate")) or 0.0
        if constraints_active:
            is_feas = bool(row.get("feasible", True))
            feas_dom = bool(row.get("feasibility_dominates_incumbent"))
            cat_bad = min_d is not None and (-min_d > MAJORITY_CATASTROPHIC_LOSS_CAP_MULT * eff_cap)
            feas_healthy = is_feas and (
                feas_dom or (has_min and not cat_bad and (mean_d is None or mean_d >= -eff_cap))
            )
            return (
                paired > 0,
                feas_dom,
                feas_healthy,
                is_feas,
                bool(row.get("beats_incumbent")),
                has_min,
                full_cov,
                -float(row.get("probe_deficit") or 0.0),
                rob if rob is not None else -math.inf,
                mean_d if mean_d is not None else -math.inf,
                win_r,
                min_d if min_d is not None else -math.inf,
                mean_sc if mean_sc is not None else -math.inf,
            )
        return (
            paired > 0,
            bool(row.get("beats_incumbent")),
            has_min,
            full_cov,
            rob if rob is not None else -math.inf,
            mean_d if mean_d is not None else -math.inf,
            win_r,
            min_d if min_d is not None else -math.inf,
            mean_sc if mean_sc is not None else -math.inf,
        )

    combined.sort(key=_lane_row_key, reverse=True)
    if protected_workflow_slot and len(combined) >= 2 and ranked_ft and ranked_agent:
        # Preserve at least one feasible, genuinely winning workflow/skill candidate inside the top-2
        # slots when multiple FT siblings would otherwise crowd it out (never elevating regressing or
        # infeasible workflows ahead of winning FT candidates).
        top2_has_agent = any(str(r.get("eval_lane") or "") == "agent" for r in combined[:2])
        if not top2_has_agent:
            for idx in range(2, len(combined)):
                cand_row = combined[idx]
                if str(cand_row.get("eval_lane") or "") != "agent":
                    continue
                if is_prose_or_memory_only_candidate(cand_row):
                    continue
                is_feas = bool(cand_row.get("feasible", True))
                paired = int(cand_row.get("paired") or 0)
                total = int(cand_row.get("total_tasks") or 0)
                min_req = max(1, math.ceil(0.75 * total)) if total > 0 else 1
                rob_n, mean_n = _normalized_deltas(cand_row)
                tpl_d = finite_float(cand_row.get("template_delta"))
                voi_l = finite_float(cand_row.get("agent_voi_lift"))
                genuinely_winning = bool(
                    bool(cand_row.get("beats_incumbent"))
                    and (
                        (rob_n is not None and rob_n > 0.0)
                        or (mean_n is not None and mean_n > 0.0)
                        or (tpl_d is not None and tpl_d > 0.0 and voi_l is not None and voi_l > 0.0)
                    )
                )
                if is_feas and paired >= min_req and genuinely_winning:
                    chosen = combined.pop(idx)
                    combined.insert(1, chosen)
                    break
    return combined


def _fast_track_eligible_candidates(candidates: Sequence[Mapping[str, Any]]) -> bool:
    """True when every candidate is pure ``template_only`` or has at most a bounded linted doc-only shell edit
    (<=40 lines in ``memory/lessons.md`` and/or <=15 lines in ``instructions.md``), while substantive
    ``instructions.md``/``skills/``/``hooks/``/``[agent]`` edits route finalists to paired inner-agent evaluation."""

    return bool(candidates) and all(_is_fast_track_eligible_candidate(item) for item in candidates)


def _relay_elite_candidates_for_frontier(
    relay_stages: Sequence[Mapping[str, Any]],
    *,
    total_tasks: int,
    incumbent_digest: str,
    task_cap: float | None = DEFAULT_TASK_CAP,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float | None]:
    """Extract full-coverage relay leaders eligible to compete for a non-incumbent frontier elite slot
    when ``relay_no_viable_candidate`` ends a round before the final adoption gate.

    Requires full suite coverage (all ``total_tasks`` paired across stages), ``win_rate >= 0.75``,
    positive ``mean_delta`` and ``hl_delta``, and no catastrophic single-task crash
    (``worst_loss <= 3.5 * task_cap``). Never adopts a candidate as incumbent.
    """

    eff_cap = max(1e-9, float(task_cap)) if (task_cap is not None and is_finite(task_cap)) else DEFAULT_TASK_CAP
    relay_episodes: list[dict[str, Any]] = []
    merged: dict[str, dict[str, Any]] = {}
    inc_by_task: dict[str, list[float]] = {}
    for stage_rec in relay_stages:
        if not isinstance(stage_rec, Mapping):
            continue
        stage_num = int(stage_rec.get("stage") or 0)
        for ep in stage_rec.get("episodes") or ():
            if isinstance(ep, Mapping):
                relay_episodes.append(dict(ep))
        by_name = {
            str(item["name"]): item
            for item in (stage_rec.get("candidates") or ())
            if isinstance(item, Mapping) and item.get("name") and item.get("digest")
        }
        for row in stage_rec.get("ranking") or ():
            if not isinstance(row, Mapping):
                continue
            cand = by_name.get(str(row.get("name") or ""))
            if not cand:
                continue
            dig = str(cand.get("digest") or "")
            if not dig or dig == incumbent_digest:
                continue
            key = str(cand.get("behavior") or dig)
            bucket = merged.get(key)
            if bucket is None:
                bucket = {
                    "cand": dict(cand),
                    "stage": stage_num,
                    "name": str(cand["name"]),
                    "digest": dig,
                    "behavior": key,
                    "task_deltas": {},
                    "task_cands": {},
                    "task_incs": {},
                }
                merged[key] = bucket
            elif stage_num > bucket["stage"] and not cand.get("carried_leader"):
                bucket["cand"] = dict(cand)
                bucket["stage"] = stage_num
                bucket["name"] = str(cand["name"])
            for td in row.get("task_deltas") or ():
                if not isinstance(td, Mapping):
                    continue
                tid = str(td.get("task") or "")
                d_val = finite_float(td.get("delta"))
                if not tid or d_val is None:
                    continue
                bucket["task_deltas"].setdefault(tid, []).append(d_val)
                if (c_val := finite_float(td.get("candidate"))) is not None:
                    bucket["task_cands"].setdefault(tid, []).append(c_val)
                if (i_val := finite_float(td.get("incumbent"))) is not None:
                    bucket["task_incs"].setdefault(tid, []).append(i_val)
                    inc_by_task.setdefault(tid, []).append(i_val)

    elites: list[dict[str, Any]] = []
    for bucket in merged.values():
        task_deltas = bucket["task_deltas"]
        paired = len(task_deltas)
        if total_tasks <= 0 or paired < total_tasks:
            continue
        per_task_rows: list[dict[str, Any]] = []
        deltas: list[float] = []
        for tid in sorted(task_deltas):
            d_vals = task_deltas[tid]
            d_mean = sum(d_vals) / len(d_vals)
            deltas.append(d_mean)
            c_vals = bucket["task_cands"].get(tid) or ()
            i_vals = bucket["task_incs"].get(tid) or ()
            row_item: dict[str, Any] = {"task": tid, "delta": round(d_mean, 6)}
            if c_vals:
                row_item["candidate"] = round(sum(c_vals) / len(c_vals), 6)
            if i_vals:
                row_item["incumbent"] = round(sum(i_vals) / len(i_vals), 6)
            per_task_rows.append(row_item)
        better = sum(1 for d in deltas if d > 0.0)
        win_rate = better / paired
        mean_delta = sum(deltas) / paired
        hl_delta = _hodges_lehmann(deltas)
        worst_loss = max(0.0, -min(deltas))
        if (
            win_rate < 0.75
            or mean_delta <= 0.0
            or hl_delta is None
            or hl_delta <= 0.0
            or worst_loss > MAJORITY_CATASTROPHIC_LOSS_CAP_MULT * eff_cap
        ):
            continue
        rec: dict[str, Any] = {
            "name": bucket["name"],
            "digest": bucket["digest"],
            "behavior": bucket["behavior"],
            "status": "not_adopted",
            "decision": {
                "adopted": False,
                "reason": "relay_elite",
                "delta": round(mean_delta, 6),
                "tasks": per_task_rows,
            },
        }
        for meta_key in ("beam_branch", "beam_parent", "beam_parent_label", "base"):
            if bucket["cand"].get(meta_key) is not None:
                rec[meta_key] = bucket["cand"][meta_key]
        elites.append(rec)

    inc_score = (
        sum(sum(vs) / len(vs) for vs in inc_by_task.values()) / len(inc_by_task)
        if total_tasks > 0 and len(inc_by_task) >= total_tasks
        else None
    )
    return elites, relay_episodes, inc_score


def _filter_degenerate_arm_entries(
    arm_entries: Sequence[dict[str, Any]],
    *,
    ledger: Ledger | None = None,
    check_crash_outlier: bool = True,
    peers: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Symmetrically drop degenerate / crash-outlier replicates from either arm (candidate or incumbent)
    when at least one healthy replicate remains; never drops productive timeouts or empties a 1-rep arm."""

    entries_list = list(arm_entries)
    if len(entries_list) <= 1:
        return entries_list
    eff_peers = peers if peers is not None else entries_list
    healthy = [
        entry for entry in entries_list
        if _episode_healthy_for_reuse(
            entry,
            ledger=ledger,
            check_crash_outlier=check_crash_outlier,
            peers=eff_peers if check_crash_outlier else None,
        )
    ]
    return healthy if healthy else entries_list


def _is_timeout_only_incumbent_arm(
    entries: Sequence[Mapping[str, Any]],
    *,
    required_replicates: int,
) -> bool:
    """True when ``required_replicates >= 2``, at least one surviving incumbent replicate exists,
    and ZERO surviving replicates ended ``status == "finished"`` (100% timeouts / non-finished,
    whether under-replicated at ``len == 1`` or full-count fallback at ``len >= required_replicates``)."""

    return (
        required_replicates >= 2
        and len(entries) > 0
        and not any(e.get("status") == "finished" for e in entries)
    )


def _normalize_device_name(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip()
    return s or None


def _normalize_device_list(raw: Any, *, preserve_empty: bool = False) -> list[str] | None:
    if isinstance(raw, str):
        s = raw.strip()
        if s:
            return [s]
        return [] if preserve_empty else None
    if isinstance(raw, (Sequence, set, frozenset)) and not isinstance(raw, bytes):
        items = sorted(raw) if isinstance(raw, (set, frozenset)) else raw
        cleaned = [str(d).strip() for d in items if str(d).strip()]
        if cleaned:
            return cleaned
        return [] if preserve_empty else None
    return None


def _extract_fast_track_model_telemetry(
    report: Mapping[str, Any],
    *,
    model_context_active: bool = False,
) -> dict[str, Any]:
    """Copy Mode B model-tool latency, cache, error, and device telemetry from a judge report."""

    py_sec = finite_float(report.get("python_seconds"))
    sec = finite_float(report.get("model_tool_seconds"))
    ww_sec = finite_float(report.get("warmup_wait_seconds"))
    raw_hits = report.get("model_cache_hits") if "model_cache_hits" in report else report.get("model_tool_cache_hits")
    raw_misses = (
        report.get("model_cache_misses") if "model_cache_misses" in report else report.get("model_tool_cache_misses")
    )
    raw_errs = report.get("model_tool_error_count")
    hits = int(raw_hits) if isinstance(raw_hits, int) and not isinstance(raw_hits, bool) else None
    misses = int(raw_misses) if isinstance(raw_misses, int) and not isinstance(raw_misses, bool) else None
    err_cnt = int(raw_errs) if isinstance(raw_errs, int) and not isinstance(raw_errs, bool) else None
    has_dev = "model_tool_device_used" in report
    dev_used = _normalize_device_name(report.get("model_tool_device_used"))
    has_devs = "model_tool_devices_used" in report
    devs_used = _normalize_device_list(report.get("model_tool_devices_used"), preserve_empty=True)
    raw_err_list = report.get("model_tool_errors")
    err_list = (
        [str(e).strip() for e in raw_err_list if str(e).strip()]
        if isinstance(raw_err_list, Sequence) and not isinstance(raw_err_list, (str, bytes))
        else []
    )
    raw_last_err = report.get("last_model_tool_error")
    last_err = str(raw_last_err).strip() if isinstance(raw_last_err, str) and raw_last_err.strip() else None

    active = bool(
        model_context_active
        or (sec is not None and sec > 0.0)
        or (ww_sec is not None and ww_sec > 0.0)
        or (hits is not None and hits > 0)
        or (misses is not None and misses > 0)
        or (err_cnt is not None and err_cnt > 0)
        or bool(err_list)
        or bool(last_err)
        or bool(dev_used)
        or bool(devs_used)
    )
    if not active:
        return {}
    out: dict[str, Any] = {}
    if py_sec is not None:
        out["python_seconds"] = round(float(py_sec), 3)
    if sec is not None:
        out["model_tool_seconds"] = round(float(sec), 3)
    if ww_sec is not None and ww_sec > 0.0:
        out["warmup_wait_seconds"] = round(float(ww_sec), 3)
    if hits is not None:
        out["model_cache_hits"] = hits
        out["model_tool_cache_hits"] = hits
    if misses is not None:
        out["model_cache_misses"] = misses
        out["model_tool_cache_misses"] = misses
    if err_cnt is not None:
        out["model_tool_error_count"] = err_cnt
    if err_list:
        out["model_tool_errors"] = err_list
    if last_err:
        out["last_model_tool_error"] = last_err
    if has_dev:
        out["model_tool_device_used"] = dev_used
    if has_devs and devs_used is not None:
        out["model_tool_devices_used"] = devs_used
    return out


def _extract_episode_model_tool_seconds(
    primary: Mapping[str, Any] | None,
    fallback: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Extract ``model_tool_seconds``, ``local_model_tool_seconds``, and ``scored_model_tool_seconds``
    from an episode result (top-level or nested ``stats``) and/or its ``scored`` judge report."""

    out: dict[str, float] = {}
    p_map = primary if isinstance(primary, Mapping) else {}
    f_map = fallback if isinstance(fallback, Mapping) else {}
    p_stats = p_map.get("stats") if isinstance(p_map.get("stats"), Mapping) else {}
    f_stats = f_map.get("stats") if isinstance(f_map.get("stats"), Mapping) else {}

    for key in (
        "model_tool_seconds",
        "local_model_tool_seconds",
        "scored_model_tool_seconds",
        "warmup_wait_seconds",
    ):
        val: float | None = None
        for src in (p_map, p_stats, f_map, f_stats):
            cand = finite_float(src.get(key))
            if cand is not None and cand >= 0.0:
                val = cand
                break
        if val is None and key == "scored_model_tool_seconds":
            sc_cand = finite_float(f_map.get("model_tool_seconds"))
            if sc_cand is not None and sc_cand >= 0.0:
                val = sc_cand
        if val is not None:
            if key == "warmup_wait_seconds" and val <= 0.0:
                continue
            out[key] = round(float(val), 3)
    return out


def _aggregate_entries_model_tool_seconds(entries: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Sum Mode B model-tool latency fields across non-reused, non-ZVP episode entries."""

    totals = {
        "model_tool_seconds": 0.0,
        "local_model_tool_seconds": 0.0,
        "scored_model_tool_seconds": 0.0,
        "warmup_wait_seconds": 0.0,
    }
    seen = {k: False for k in totals}
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        if entry.get("reused") or is_zvp_compute_skip(entry):
            continue
        stats = entry.get("stats") if isinstance(entry.get("stats"), Mapping) else {}
        for key in totals:
            raw = entry.get(key)
            if raw is None:
                raw = stats.get(key)
            val = finite_float(raw)
            if val is not None and val >= 0.0:
                totals[key] += float(val)
                seen[key] = True
    return {
        key: round(totals[key], 3)
        for key in totals
        if seen[key] and (key != "warmup_wait_seconds" or totals[key] > 0.0)
    }


def _is_verified_runtime_speedup(candidate: Mapping[str, Any] | None) -> bool:
    """True when ``candidate`` (or its ``relay_origin``) carries a verified ``>=2x`` runtime speedup tag."""

    if not isinstance(candidate, Mapping):
        return False
    rs = candidate.get("runtime_speedup")
    if isinstance(rs, Mapping) and bool(rs.get("verified")):
        return True
    ro = candidate.get("relay_origin")
    if isinstance(ro, Mapping):
        ro_rs = ro.get("runtime_speedup")
        if isinstance(ro_rs, Mapping) and bool(ro_rs.get("verified")):
            return True
    return False


def _extract_model_tool_device_fields(
    primary: Mapping[str, Any],
    fallback: Mapping[str, Any],
) -> tuple[str | None, list[str] | None]:
    """Extract normalized ``(model_tool_device_used, model_tool_devices_used)`` without splitting strings."""

    dev = _normalize_device_name(primary.get("model_tool_device_used")) or _normalize_device_name(
        fallback.get("model_tool_device_used")
    )
    devs = _normalize_device_list(primary.get("model_tool_devices_used")) or _normalize_device_list(
        fallback.get("model_tool_devices_used")
    )
    return dev, devs


def _should_retry_degenerate_episode(
    finished: Mapping[str, Any],
    scored: Mapping[str, Any],
    *,
    budget_seconds: float,
    score: Any,
    start_local_score: float | None = None,
) -> bool:
    """True iff an episode failed ex-ante infrastructure/execution validity (excluding ``infra_failed`` and
    ``interrupted``, which use dedicated handling). Delegates directly to ``classify_episode_outcome`` so
    retry and incumbent reuse form a closed partition with zero dead zone."""

    del score, start_local_score
    if not isinstance(finished, Mapping):
        return False
    raw_status = str(finished.get("status") or "").strip().lower()
    if raw_status in ("infra_failed", "interrupted"):
        return False
    outcome = classify_episode_outcome(
        finished,
        scored=scored if isinstance(scored, Mapping) else None,
        budget_seconds=budget_seconds,
    )
    if outcome.status in ("infra_failed", "interrupted"):
        return False
    return not outcome.infra_valid


def _check_timeout_incumbent_sensitivity(
    decision: Mapping[str, Any],
    pairs: Sequence[TaskPair],
    clean_pairs: Sequence[TaskPair],
    corrupted_tasks: Sequence[str],
    gates: Any,
    seed: Any,
    *,
    confidence: float,
    deterministic: bool,
    max_under_replicated: int,
    incumbent_is_naive_template: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """Defense-in-depth sensitivity gate when ``decision["adopted"]`` is True despite one or more
    incumbent tasks being under-replicated with zero ``status == "finished"`` replicates (100% timeouts).

    Requires the adoption to hold BOTH:
    1. On the unaffected ``clean_pairs`` alone (with sufficient remaining clean tasks), via ``compare_suite``;
    2. Under empirical worst-case non-positive (Manski) imputation over all ``len(pairs)`` tasks, where each
       corrupted task's delta is conservatively bounded by ``min(observed_delta, 0.0, min_clean_delta)`` so a
       timeout-depressed incumbent cannot mask downside risk already observed on clean tasks, while genuine
       clean-sweep improvements (where all clean tasks are positive) continue to adopt cleanly.
    """

    corrupted_set = set(corrupted_tasks)
    n_total = len(pairs)
    min_clean_tasks = max(2, n_total - max(0, int(max_under_replicated))) if n_total >= 2 else n_total
    if len(clean_pairs) < min_clean_tasks or not clean_pairs:
        return False, {
            "passed": False,
            "reason": "too_few_clean_tasks",
            "clean_tasks": len(clean_pairs),
            "min_clean_tasks": min_clean_tasks,
        }

    clean_dec = compare_suite(
        clean_pairs,
        gates,
        seed,
        confidence=confidence,
        incumbent_is_naive_template=incumbent_is_naive_template,
        **({"deterministic": True} if deterministic else {}),
    ).to_dict()
    if not clean_dec.get("adopted"):
        return False, {
            "passed": False,
            "reason": f"clean_tasks_failed:{clean_dec.get('reason')}",
            "clean_tasks": len(clean_pairs),
            "clean_delta": clean_dec.get("delta"),
            "clean_interval": clean_dec.get("interval"),
        }

    task_rows = [t for t in (decision.get("tasks") or ()) if isinstance(t, Mapping)]
    clean_deltas = [
        val
        for t in task_rows
        if str(t.get("task") or "") not in corrupted_set
        and (val := finite_float(t.get("delta"))) is not None
    ]
    if len(clean_deltas) < min_clean_tasks:
        return False, {
            "passed": False,
            "reason": "too_few_clean_deltas",
            "clean_tasks": len(clean_deltas),
            "min_clean_tasks": min_clean_tasks,
        }
    empirical_floor = min(0.0, min(clean_deltas))
    cons_deltas: list[float] = []
    group_by_task = {p.task: (p.group or p.task) for p in pairs}
    cons_group_gains: dict[str, list[float]] = {}
    for t in task_rows:
        tid = str(t.get("task") or "")
        obs = finite_float(t.get("delta"))
        if obs is None:
            return False, {"passed": False, "reason": "nonfinite_task_delta", "clean_tasks": len(clean_pairs)}
        cons = min(obs, empirical_floor) if tid in corrupted_set else obs
        cons_deltas.append(cons)
        cons_group_gains.setdefault(group_by_task.get(tid, tid), []).append(cons)

    cons_arr = np.array(cons_deltas, dtype=float)
    cons_mean = float(cons_arr.mean())
    min_delta = float(getattr(gates, "min_delta", 0.0) or 0.0)
    is_pareto = deterministic and decision.get("reason") == "pareto_improvement"
    req_delta = (
        (max(PARETO_MIN_DELTA, PARETO_DELTA_SHARE * min_delta) if min_delta > 0.0 else 0.0)
        if is_pareto
        else min_delta
    )
    if not math.isfinite(cons_mean) or cons_mean <= req_delta:
        return False, {
            "passed": False,
            "reason": "conservative_below_min_delta",
            "empirical_floor": round(empirical_floor, 6),
            "conservative_delta": round(cons_mean, 6),
            "clean_delta": clean_dec.get("delta"),
            "clean_interval": clean_dec.get("interval"),
        }

    basis = str(decision.get("basis") or "")
    tail = 1.0 - float(confidence)
    cons_interval: list[float | None] = [None, None]
    if basis == "tasks_signed_rank" and signed_rank_critical(cons_arr.size, tail) >= 0:
        lo, hi = signed_rank_interval(cons_arr, tail)
        cons_interval = [round(float(lo), 6), round(float(hi), 6)]
        if not is_pareto and (not math.isfinite(lo) or lo <= 0.0):
            return False, {
                "passed": False,
                "reason": "conservative_interval_crosses_zero",
                "empirical_floor": round(empirical_floor, 6),
                "conservative_delta": round(cons_mean, 6),
                "conservative_interval": cons_interval,
                "clean_delta": clean_dec.get("delta"),
                "clean_interval": clean_dec.get("interval"),
            }
    elif basis == "tasks_t" and cons_arr.size >= 2:
        sd = float(cons_arr.std(ddof=1))
        half = t_quantile(1.0 - tail, cons_arr.size - 1) * sd / math.sqrt(cons_arr.size)
        lo, hi = cons_mean - half, cons_mean + half
        cons_interval = [round(float(lo), 6), round(float(hi), 6)]
        if not is_pareto and (not math.isfinite(lo) or lo <= 0.0):
            return False, {
                "passed": False,
                "reason": "conservative_interval_crosses_zero",
                "empirical_floor": round(empirical_floor, 6),
                "conservative_delta": round(cons_mean, 6),
                "conservative_interval": cons_interval,
                "clean_delta": clean_dec.get("delta"),
                "clean_interval": clean_dec.get("interval"),
            }
    elif basis == "stratified_bootstrap":
        task_cap = float(getattr(gates, "task_cap", 0.0) or 0.0)
        group_tol = min(STRATIFIED_GROUP_TOL, task_cap) if task_cap > 0.0 else STRATIFIED_GROUP_TOL
        for grp, vals in sorted(cons_group_gains.items()):
            if len(vals) >= 2 and float(np.mean(vals)) < -group_tol - 1e-12:
                return False, {
                    "passed": False,
                    "reason": f"conservative_group_regression:{grp}",
                    "empirical_floor": round(empirical_floor, 6),
                    "conservative_delta": round(cons_mean, 6),
                    "clean_delta": clean_dec.get("delta"),
                    "clean_interval": clean_dec.get("interval"),
                }
        better_count = sum(1 for d in cons_deltas if d > PARETO_TIE)
        req_better = math.ceil(STRATIFIED_MIN_WIN_SHARE * len(cons_deltas))
        if not is_pareto and better_count < req_better:
            return False, {
                "passed": False,
                "reason": "conservative_insufficient_task_breadth",
                "empirical_floor": round(empirical_floor, 6),
                "conservative_delta": round(cons_mean, 6),
                "conservative_better": better_count,
                "required_better": req_better,
                "clean_delta": clean_dec.get("delta"),
                "clean_interval": clean_dec.get("interval"),
            }

    return True, {
        "passed": True,
        "empirical_floor": round(empirical_floor, 6),
        "conservative_delta": round(cons_mean, 6),
        **({"conservative_interval": cons_interval} if cons_interval[0] is not None else {}),
        "clean_tasks": len(clean_pairs),
        "clean_delta": clean_dec.get("delta"),
        "clean_interval": clean_dec.get("interval"),
    }


def _normalize_template_sig(sig: Any) -> tuple[str, ...] | None:
    if isinstance(sig, str) and sig:
        return (sig,)
    if isinstance(sig, (list, tuple)) and sig and all(isinstance(item, str) and item for item in sig):
        return tuple(sig)
    return None


def _safe_shell_digest(harness: Any) -> str | None:
    if harness is None:
        return None
    try:
        return non_template_shell_digest(harness)
    except (AttributeError, TypeError, OSError, HarnessError):
        return None


def _harness_modules_dir_of(harness_root: Path | None) -> Path | None:
    if not isinstance(harness_root, Path):
        return None
    mod_dir = harness_root / "modules"
    return mod_dir if (mod_dir.is_dir() and not mod_dir.is_symlink()) else None


def _safe_modules_digest(harness: Any) -> str | None:
    """Deterministic SHA-256 digest of regular files under ``harness.root / 'modules'``, or ``None`` if absent/empty."""

    root = getattr(harness, "root", None)
    return modules_tree_digest(root) if isinstance(root, Path) else None


def _candidate_has_module_changes(cand: Mapping[str, Any]) -> bool:
    """True when candidate metadata or diff entries indicate a ``modules/`` change."""

    if cand.get("modules_changed"):
        return True
    raw_changes = cand.get("changes")
    if isinstance(raw_changes, Sequence) and not isinstance(raw_changes, (str, bytes)):
        for ch in raw_changes:
            if isinstance(ch, Mapping) and str(ch.get("path") or "").strip().lstrip("./").startswith("modules/"):
                return True
    return False


def _safe_template_digest(harness: Any) -> str | None:
    root = getattr(harness, "root", None)
    if not isinstance(root, Path) or not (root / "template").is_dir():
        return None
    try:
        return _effective_template_digest(root / "template")
    except (OSError, ValueError):
        return None


def _candidate_fp_keys(
    cand: Mapping[str, Any],
    *,
    harness: Any = None,
    template_only: bool = False,
    trivial_doc_edit: bool = False,
    fast_track_mode: bool = False,
) -> set[tuple[Any, ...]]:
    """Prediction-fingerprint deduplication keys for cross-branch / cross-stage candidates.

    Keys on ``(non_template_shell_digest, template_sig)`` so candidates with different code but identical
    local predictions and identical non-template shell are caught as duplicates, while strategy-only
    candidates that modify ``instructions.md``/``hooks/``/``[agent]`` get a distinct shell digest and are
    never falsely blocked. In pure-template / fast-track mode, ``template_only`` and ``trivial_doc_edit``
    candidates also dedup across docs using ``template_sig`` scoped by the candidate's active ``modules/``
    tree digest (``("tpl_mod", modules_digest, tpl_sig)`` when ``modules/`` is present, otherwise
    ``("tpl_only", tpl_sig)``), so distinct ``pareto_modularize`` refactors (or a modularized refactor vs
    an unmodularized template) are never falsely deduplicated while identical non-modularizing candidates
    still deduplicate cleanly.
    """

    tpl_sig = _normalize_template_sig(cand.get("template_sig"))
    if tpl_sig is None:
        return set()
    keys: set[tuple[Any, ...]] = set()
    shell_dig = cand.get("non_template_shell_digest") or _safe_shell_digest(harness)
    if isinstance(shell_dig, str) and shell_dig:
        keys.add(("shell_tpl", shell_dig, tpl_sig))
    eff_tpl_only = bool(
        template_only or trivial_doc_edit or cand.get("template_only") or cand.get("trivial_doc_edit")
    )
    if fast_track_mode and eff_tpl_only:
        raw_mod_dig = cand.get("modules_digest")
        mod_dig = (
            raw_mod_dig.strip()
            if isinstance(raw_mod_dig, str) and raw_mod_dig.strip()
            else _safe_modules_digest(harness)
        )
        if mod_dig:
            keys.add(("tpl_mod", mod_dig, tpl_sig))
        elif _candidate_has_module_changes(cand):
            fallback_id = str(
                shell_dig
                or cand.get("digest")
                or cand.get("behavior")
                or ""
            ).strip()
            if fallback_id:
                keys.add(("tpl_mod_changed", fallback_id, tpl_sig))
        else:
            keys.add(("tpl_only", tpl_sig))
    return keys


def _adopted_candidate_model(round_: Mapping[str, Any]) -> str:
    """Resolve the proposing model of the winning adopted candidate for multi-model reward attribution."""

    adopted_name = round_.get("adopted")
    candidates = [c for c in (round_.get("candidates") or ()) if isinstance(c, Mapping)]
    winner = next((c for c in candidates if adopted_name and c.get("name") == adopted_name), None)
    if winner is None:
        winner = next((c for c in candidates if c.get("status") == "adopted"), None)
    if winner is not None:
        if prop_m := str(winner.get("proposer_model") or ""):
            return prop_m
        win_branch = winner.get("beam_branch")
        win_dig = str(winner.get("digest") or "")
        origin = winner.get("relay_origin")
        stages = [st for st in (round_.get("relay_stages") or ()) if isinstance(st, Mapping)]
        if isinstance(origin, Mapping) and origin.get("stage") is not None:
            try:
                origin_stage = int(origin["stage"])
            except (TypeError, ValueError):
                origin_stage = -1
            st = next((s for s in stages if int(s.get("stage") or -1) == origin_stage), None)
            if st is not None:
                for sc in st.get("candidates") or ():
                    if (
                        isinstance(sc, Mapping)
                        and not sc.get("carried_leader")
                        and ((win_dig and sc.get("digest") == win_dig) or sc.get("name") == origin.get("name"))
                        and (sc_m := str(sc.get("proposer_model") or ""))
                    ):
                        return sc_m
                if win_branch is not None:
                    for bev in st.get("beam_evolvers") or ():
                        if isinstance(bev, Mapping) and bev.get("beam_branch") == win_branch and bev.get("model"):
                            return str(bev["model"])
                if st_m := str((st.get("evolver") or {}).get("model") or ""):
                    return st_m
        if win_dig and stages:
            for st in stages:
                for sc in st.get("candidates") or ():
                    if isinstance(sc, Mapping) and not sc.get("carried_leader") and sc.get("digest") == win_dig:
                        if sc_m := str(sc.get("proposer_model") or ""):
                            return sc_m
                        sc_branch = sc.get("beam_branch") if sc.get("beam_branch") is not None else win_branch
                        if sc_branch is not None:
                            for bev in st.get("beam_evolvers") or ():
                                if (
                                    isinstance(bev, Mapping)
                                    and bev.get("beam_branch") == sc_branch
                                    and bev.get("model")
                                ):
                                    return str(bev["model"])
                        if st_m := str((st.get("evolver") or {}).get("model") or ""):
                            return st_m
        if win_branch is not None:
            for bev in round_.get("beam_evolvers") or ():
                if isinstance(bev, Mapping) and bev.get("beam_branch") == win_branch and bev.get("model"):
                    return str(bev["model"])
    return str((round_.get("evolver") or {}).get("model") or "")


def _builder_stalled(outcome: dict[str, Any]) -> float:
    """Seconds an evolver's builder waited on failed model calls. The round's session record also holds generation
    1's research session (``discovery.include_discovery``), which has its own time on top of the builder's
    (``discovery.DISCOVERY_SHARE``), so its waiting does not count against the builder's budget. A research
    handed over from an earlier relay stage (``inherited_discovery``) ran in that stage's session, not this one."""

    research = ((outcome.get("method_research") or {}).get("discovery") or {}).get("session") or {}
    stalled = float(outcome["session"].get("stalled_seconds") or 0.0)
    return max(0.0, stalled - float(research.get("stalled_seconds") or 0.0))


def _is_reusable_discovery(disc: Any, *, require_records: bool = False) -> bool:
    """Whether ``disc`` holds a completed discovery handoff worth inheriting instead of re-running web research."""

    if not isinstance(disc, Mapping):
        return False
    status = str(disc.get("status") or "").strip().lower()
    if status == "search_unavailable":
        return False
    has_records = bool(disc.get("records"))
    has_leads = bool(disc.get("search_leads"))
    has_acquired = bool(disc.get("acquired_resources"))
    if disc.get("error") and not (has_records or has_leads or has_acquired):
        return False
    if require_records:
        return status == "complete" or (has_records and status != "")
    return (
        status in ("complete", "partial")
        or has_records
        or has_leads
        or has_acquired
        or int(disc.get("distinct_queries") or 0) > 0
        or int(disc.get("sources_returned") or 0) > 0
        or bool(disc.get("search_auth_failed"))
    )


def _extract_reusable_discovery(
    source: Mapping[str, Any] | None,
    *,
    require_records: bool = False,
) -> dict[str, Any] | None:
    """Extract a session-stripped reusable discovery payload from an evolver outcome or ``method_research`` record."""

    if not isinstance(source, Mapping):
        return None
    mr = source.get("method_research") if isinstance(source.get("method_research"), Mapping) else source
    if not isinstance(mr, Mapping):
        return None
    for key in ("discovery", "inherited_discovery"):
        cand = mr.get(key)
        if _is_reusable_discovery(cand, require_records=require_records):
            return {
                k: v
                for k, v in cand.items()
                if k not in ("session", "builder_started_at", "handoff_sha256")
            }
    return None


def _bootstrap_completed_discovery(
    view: Mapping[str, Any] | None,
    *,
    require_records: bool = True,
) -> dict[str, Any] | None:
    """Return the strongest completed discovery recorded during this run's bootstrap phase."""

    if not isinstance(view, Mapping):
        return None
    sessions: list[Mapping[str, Any]] = []
    seen_ids: set[int] = set()

    def _add(ev: Any) -> None:
        if isinstance(ev, Mapping) and id(ev) not in seen_ids:
            seen_ids.add(id(ev))
            sessions.append(ev)

    for st in view.get("bootstrap_steps") or ():
        if not isinstance(st, Mapping):
            continue
        for earlier in st.get("earlier_evolvers") or ():
            _add(earlier)
        _add(st.get("evolver"))
    for ev in view.get("bootstrap_evolvers") or ():
        _add(ev)

    best: dict[str, Any] | None = None
    best_rank = (-1, -1, -1)
    for sess in sessions:
        disc = _extract_reusable_discovery(sess, require_records=require_records)
        if disc is None:
            continue
        status = str(disc.get("status") or "").strip().lower()
        rank = (
            2 if status == "complete" else (1 if status == "partial" else 0),
            len(disc.get("records") or ()),
            len(disc.get("search_leads") or ()),
        )
        if rank >= best_rank:
            best = disc
            best_rank = rank
    return best


def _round_completed_discovery(
    view: Mapping[str, Any] | None,
    generation: int,
    *,
    relay_stage: int | None = None,
    require_records: bool = False,
) -> dict[str, Any] | None:
    """Return the strongest completed discovery already logged in an unfinished round/stage on resume."""

    if not isinstance(view, Mapping):
        return None
    sessions: list[Mapping[str, Any]] = []
    seen_ids: set[int] = set()

    def _add(ev: Any) -> None:
        if isinstance(ev, Mapping) and id(ev) not in seen_ids:
            seen_ids.add(id(ev))
            sessions.append(ev)

    for rnd in view.get("rounds") or ():
        if not isinstance(rnd, Mapping) or rnd.get("finished"):
            continue
        if int(rnd.get("generation") or -1) != int(generation):
            continue
        if relay_stage is not None:
            for st in rnd.get("relay_stages") or ():
                if not isinstance(st, Mapping) or int(st.get("stage") or -1) != int(relay_stage):
                    continue
                for earlier in st.get("earlier_evolvers") or ():
                    _add(earlier)
                for bev in st.get("beam_evolvers") or ():
                    _add(bev)
                _add(st.get("evolver"))
        else:
            for earlier in rnd.get("earlier_evolvers") or ():
                _add(earlier)
            for bev in rnd.get("beam_evolvers") or ():
                _add(bev)
            _add(rnd.get("evolver"))
            for st in rnd.get("relay_stages") or ():
                if not isinstance(st, Mapping):
                    continue
                for earlier in st.get("earlier_evolvers") or ():
                    _add(earlier)
                for bev in st.get("beam_evolvers") or ():
                    _add(bev)
                _add(st.get("evolver"))

    best: dict[str, Any] | None = None
    best_rank = (-1, -1, -1)
    for sess in sessions:
        disc = _extract_reusable_discovery(sess, require_records=require_records)
        if disc is None:
            continue
        status = str(disc.get("status") or "").strip().lower()
        rank = (
            2 if status == "complete" else (1 if status == "partial" else 0),
            len(disc.get("records") or ()),
            len(disc.get("search_leads") or ()),
        )
        if rank >= best_rank:
            best = disc
            best_rank = rank
    return best


def _run_completed_discovery(
    view: Mapping[str, Any] | None,
    *,
    require_records: bool = False,
) -> dict[str, Any] | None:
    """Return the strongest completed discovery recorded anywhere in this run (bootstrap or prior rounds)."""

    if not isinstance(view, Mapping):
        return None
    sessions: list[Mapping[str, Any]] = []
    seen_ids: set[int] = set()

    def _add(ev: Any) -> None:
        if isinstance(ev, Mapping) and id(ev) not in seen_ids:
            seen_ids.add(id(ev))
            sessions.append(ev)

    for st in view.get("bootstrap_steps") or ():
        if isinstance(st, Mapping):
            for earlier in st.get("earlier_evolvers") or ():
                _add(earlier)
            _add(st.get("evolver"))
    for ev in view.get("bootstrap_evolvers") or ():
        _add(ev)
    for rnd in view.get("rounds") or ():
        if not isinstance(rnd, Mapping):
            continue
        for earlier in rnd.get("earlier_evolvers") or ():
            _add(earlier)
        for bev in rnd.get("beam_evolvers") or ():
            _add(bev)
        _add(rnd.get("evolver"))
        for rev in rnd.get("relay_evolvers") or ():
            _add(rev)
        for st in rnd.get("relay_stages") or ():
            if not isinstance(st, Mapping):
                continue
            for earlier in st.get("earlier_evolvers") or ():
                _add(earlier)
            for bev in st.get("beam_evolvers") or ():
                _add(bev)
            _add(st.get("evolver"))

    best: dict[str, Any] | None = None
    best_rank = (-1, -1, -1)
    for sess in sessions:
        disc = _extract_reusable_discovery(sess, require_records=require_records)
        if disc is None:
            continue
        status = str(disc.get("status") or "").strip().lower()
        rank = (
            2 if status == "complete" else (1 if status == "partial" else 0),
            len(disc.get("records") or ()),
            len(disc.get("search_leads") or ()),
        )
        if rank >= best_rank:
            best = disc
            best_rank = rank
    return best


def _harnesses_have_identical_agent_shell(
    candidate: Mapping[str, Any],
    incumbent: Harness,
    *,
    pinned_model: bool = False,
) -> bool:
    """True iff ``candidate`` has zero non-template agent-instruction, skill, hook, memory, or ``[agent]``
    behavioral diff relative to ``incumbent`` (strictly False for ``trivial_doc_edit`` too, since inner-loop
    agents read ``instructions.md`` and ``memory/lessons.md`` during stochastic episodes)."""

    if candidate.get("trivial_doc_edit"):
        return False
    cand_harness = candidate.get("harness")
    inc_root = getattr(incumbent, "root", None)
    cand_root = getattr(cand_harness, "root", None)
    if (
        isinstance(inc_root, Path)
        and inc_root.is_dir()
        and isinstance(cand_root, Path)
        and cand_root.is_dir()
    ):
        cand_agent = getattr(cand_harness, "agent", None)
        inc_agent = getattr(incumbent, "agent", None)
        if cand_agent is not None and inc_agent is not None:
            c_dict = asdict(cand_agent)
            i_dict = asdict(inc_agent)
            if pinned_model:
                c_dict.pop("model", None)
                i_dict.pop("model", None)
            if c_dict != i_dict:
                return False
        elif cand_agent != inc_agent:
            return False
        try:
            inc_files = sorted(
                rel.as_posix()
                for rel in content_files(inc_root)
                if rel.as_posix() != "harness.toml" and not rel.as_posix().startswith("template/")
            )
            cand_files = sorted(
                rel.as_posix()
                for rel in content_files(cand_root)
                if rel.as_posix() != "harness.toml" and not rel.as_posix().startswith("template/")
            )
            if inc_files != cand_files:
                return False
            for rel in inc_files:
                if (inc_root / rel).read_bytes() != (cand_root / rel).read_bytes():
                    return False
        except (OSError, HarnessError):
            return False
        return True
    if not candidate.get("template_only"):
        return False
    cand_shell = candidate.get("non_template_shell_digest") or _safe_shell_digest(cand_harness)
    inc_shell = _safe_shell_digest(incumbent)
    if cand_shell and inc_shell:
        return str(cand_shell) == str(inc_shell)
    return True


def _extract_draft_score_provenance(
    raw: Mapping[str, Any],
    *,
    source: str | None = None,
) -> dict[str, Any]:
    """Strictly separate local ``calibration_uq`` smoke scores from outer ``model_selection`` scores.

    Never populates ``local_smoke_score`` / ``local_score`` from hidden ``model_selection`` metrics
    (``det_score``, ``outer_score``, ``task_deltas``, or compare-rejected ``mean_score``). Computes
    signed ``local_to_outer_gap`` (``outer - local``) and per-task ``local_to_outer_task_gaps``
    whenever both stages are present so local-to-hidden collapses are surfaced explicitly.
    """

    eff_source = str(source or raw.get("source") or "").strip().lower()
    raw_outer_stage = str(raw.get("outer_stage") or "").strip() or None
    raw_score_source = str(raw.get("score_source") or "").strip().lower()

    # 1. Local plane: strictly calibration_uq
    local_task_scores: dict[str, float] = {}
    raw_lts = raw.get("local_task_scores")
    if isinstance(raw_lts, Mapping):
        for tid, sv_raw in raw_lts.items():
            if (sv := finite_float(sv_raw)) is not None:
                local_task_scores[str(tid)] = round(float(sv), 6)

    smoke = raw.get("smoke")
    smoke_mean: float | None = None
    if isinstance(smoke, Mapping):
        smoke_tasks = smoke.get("tasks")
        if isinstance(smoke_tasks, Mapping) and smoke_tasks:
            vals: list[float] = []
            for tid, item in smoke_tasks.items():
                if isinstance(item, Mapping) and (v := finite_float(item.get("score"))) is not None:
                    local_task_scores.setdefault(str(tid), round(float(v), 6))
                    vals.append(float(v))
            if len(vals) == len(smoke_tasks):
                smoke_mean = sum(vals) / len(vals)
        if smoke_mean is None:
            smoke_mean = finite_float(smoke.get("score"))

    local_smoke_score = finite_float(raw.get("local_smoke_score"))
    if local_smoke_score is None and smoke_mean is not None:
        local_smoke_score = smoke_mean

    # 2. Outer plane: hidden model_selection (det_score, relay task_deltas, compare_rejected)
    outer_task_scores: dict[str, float] = {}
    raw_ots = raw.get("outer_task_scores")
    if isinstance(raw_ots, Mapping):
        for tid, sv_raw in raw_ots.items():
            if (sv := finite_float(sv_raw)) is not None:
                outer_task_scores[str(tid)] = round(float(sv), 6)

    has_outer_signal = bool(
        raw_outer_stage == SCORED_STAGE
        or raw_score_source in (SCORED_STAGE, f"calibration_uq_and_{SCORED_STAGE}")
        or finite_float(raw.get("outer_score")) is not None
        or finite_float(raw.get("det_score")) is not None
        or bool(outer_task_scores)
        or (
            isinstance(raw.get("task_deltas"), Sequence)
            and not isinstance(raw.get("task_deltas"), (str, bytes))
        )
        or eff_source in ("relay", "compare_rejected")
    )

    if has_outer_signal:
        raw_ts = raw.get("task_scores")
        if isinstance(raw_ts, Mapping):
            for tid, sv_raw in raw_ts.items():
                if (sv := finite_float(sv_raw)) is not None:
                    outer_task_scores.setdefault(str(tid), round(float(sv), 6))
        td_list = raw.get("task_deltas")
        if isinstance(td_list, Sequence) and not isinstance(td_list, (str, bytes)):
            for td in td_list:
                if isinstance(td, Mapping):
                    tid = str(td.get("task") or "")
                    if tid and (sv := finite_float(td.get("candidate"))) is not None:
                        outer_task_scores.setdefault(tid, round(float(sv), 6))

    raw_td = raw.get("task_diagnostics")
    if isinstance(raw_td, Mapping):
        for tid_raw, td_val in raw_td.items():
            if not isinstance(td_val, Mapping):
                continue
            tid = str(tid_raw)
            if (lv := finite_float(td_val.get("local_smoke_score"))) is not None:
                local_task_scores.setdefault(tid, round(float(lv), 6))
            if (ov := finite_float(td_val.get("outer_score"))) is not None:
                outer_task_scores.setdefault(tid, round(float(ov), 6))
            sv = finite_float(td_val.get("score"))
            if sv is not None:
                sc_stage = str(td_val.get("score_stage") or td_val.get("outer_stage") or "").strip()
                if sc_stage == SCORED_STAGE or (has_outer_signal and sc_stage != "calibration_uq"):
                    outer_task_scores.setdefault(tid, round(float(sv), 6))
                elif not has_outer_signal:
                    local_task_scores.setdefault(tid, round(float(sv), 6))

    outer_score = finite_float(raw.get("outer_score"))
    if outer_score is None:
        outer_score = finite_float(raw.get("det_score"))
    if outer_score is None and has_outer_signal:
        outer_score = finite_float(raw.get("mean_score"))
    if outer_score is None and outer_task_scores:
        outer_score = sum(outer_task_scores.values()) / len(outer_task_scores)

    # Only accept raw["local_score"] as local calibration_uq when it is NOT solely an outer-only record
    # without local evidence (mirrors evolver._normalize_draft_record's legacy V32/V33 outer guard).
    if local_smoke_score is None:
        raw_ls = finite_float(raw.get("local_score"))
        legacy_local_is_outer = bool(
            has_outer_signal
            and raw_score_source != "calibration_uq"
            and (
                (outer_score is not None and raw_ls is not None and abs(raw_ls - outer_score) <= 1e-9)
                or eff_source in ("bootstrap", "relay", "compare_rejected")
            )
        )
        if raw_ls is not None and raw_score_source != SCORED_STAGE and not legacy_local_is_outer:
            local_smoke_score = raw_ls
        elif local_task_scores:
            local_smoke_score = sum(local_task_scores.values()) / len(local_task_scores)

    outer_stage: str | None = None
    if outer_score is not None or outer_task_scores:
        outer_stage = raw_outer_stage or SCORED_STAGE

    outer_eval_scale: str | None = str(raw.get("outer_eval_scale") or "").strip() or None
    if (
        outer_eval_scale is None
        and outer_stage is not None
        and (finite_float(raw.get("det_score")) is not None or eff_source == "bootstrap")
    ):
        outer_eval_scale = "template_only"

    local_to_outer_gap: float | None = None
    if local_smoke_score is not None and outer_score is not None:
        local_to_outer_gap = round(float(outer_score) - float(local_smoke_score), 6)

    local_to_outer_task_gaps: dict[str, float] = {}
    collapse_tasks: list[str] = []
    for tid in sorted(set(local_task_scores) & set(outer_task_scores)):
        gap = round(float(outer_task_scores[tid]) - float(local_task_scores[tid]), 6)
        local_to_outer_task_gaps[tid] = gap
        if (local_task_scores[tid] >= 0.05 and outer_task_scores[tid] <= 0.02 and gap <= -0.08) or gap <= -0.10:
            collapse_tasks.append(tid)

    if local_smoke_score is not None and outer_score is not None:
        score_source: str | None = f"calibration_uq_and_{outer_stage or SCORED_STAGE}"
    elif outer_score is not None:
        score_source = outer_stage or SCORED_STAGE
    elif local_smoke_score is not None:
        score_source = "calibration_uq"
    else:
        score_source = None

    rank_score = outer_score if outer_score is not None else local_smoke_score
    if rank_score is None:
        rank_score = finite_float(raw.get("mean_score"))
    if rank_score is None:
        rank_score = finite_float(raw.get("score"))

    return {
        "local_smoke_score": round(float(local_smoke_score), 6) if local_smoke_score is not None else None,
        "local_task_scores": local_task_scores,
        "outer_score": round(float(outer_score), 6) if outer_score is not None else None,
        "outer_task_scores": outer_task_scores,
        "outer_stage": outer_stage,
        "outer_eval_scale": outer_eval_scale,
        "local_to_outer_gap": local_to_outer_gap,
        "local_to_outer_task_gaps": local_to_outer_task_gaps,
        "collapse_tasks": collapse_tasks,
        "score_source": score_source,
        "rank_score": round(float(rank_score), 6) if rank_score is not None else None,
    }


def _select_cold_start_drafts(
    candidates: Sequence[Mapping[str, Any]],
    *,
    max_drafts: int = 1,
    target_probe_bar: float | None = None,
    max_diagnostic_violation_rate: float | None = None,
) -> list[dict[str, Any]]:
    """Pick up to ``max_drafts`` distinct non-crashing full-coverage cold-start drafts for quarantine.

    Slot 0 selects the highest-ranked draft (preferring gate-passing relay/bootstrap candidates, then highest
    positive outer/local score with minimal probe/diagnostic deficit). Additional slots (when ``max_drafts > 1``)
    preserve beam diversity by preferring distinct templates with complementary per-domain/per-task strengths or
    distinct blocker profiles so cold-start beam width does not collapse ``2 -> 1`` back to ``[seed]``.
    Strictly separates ``local_smoke_score``/``local_task_scores`` (``calibration_uq``) from
    ``outer_score``/``outer_task_scores`` (``model_selection``) and never mislabels outer scores as
    ``local_score``. Returned drafts are strictly quarantined and non-adoptable.
    """

    limit = max(1, int(max_drafts))
    req_probe = finite_float(target_probe_bar)
    diag_cap = finite_float(max_diagnostic_violation_rate)
    scored: list[tuple[tuple[Any, ...], dict[str, Any], str, dict[str, float], frozenset[str]]] = []

    for raw in candidates:
        if not isinstance(raw, Mapping):
            continue
        if raw.get("crashed") or str(raw.get("status") or "").strip().lower() in (
            "error",
            "crashed",
            "timeout",
            "fit_timeout",
            "fit_failed",
            "unchanged",
            "duplicate",
        ):
            continue
        if not (raw.get("digest") or raw.get("template_dir") or raw.get("draft_dir")):
            continue
        missing = raw.get("missing")
        if isinstance(missing, Sequence) and not isinstance(missing, (str, bytes)) and len(missing) > 0:
            continue
        if raw.get("coverage_complete") is False:
            continue

        prov = _extract_draft_score_provenance(raw)
        score = prov["rank_score"]
        if score is None or score <= QUARANTINE_DRAFT_MIN_SCORE:
            continue
        task_score_map: dict[str, float] = dict(prov["outer_task_scores"] or prov["local_task_scores"])

        pr = finite_float(raw.get("probe_pass_rate"))
        d_vr = finite_float(raw.get("max_diagnostic_violation_rate"))
        if d_vr is None and isinstance(raw.get("diagnostic_violations"), Mapping) and raw["diagnostic_violations"]:
            d_vals = [v for val in raw["diagnostic_violations"].values() if (v := finite_float(val)) is not None]
            if d_vals:
                d_vr = max(d_vals)
        diag_ok = (
            raw.get("diag_passed") is True
            or raw.get("diag_feasible") is True
            or (
                d_vr is not None
                and (diag_cap is None or d_vr <= diag_cap + 1e-9)
                and not raw.get("diagnostic_errors")
            )
            or (
                d_vr is None
                and raw.get("diag_passed") is not False
                and raw.get("diag_feasible") is not False
                and not raw.get("diagnostic_violations")
                and not raw.get("diagnostic_errors")
            )
        )
        probe_ok = (
            raw.get("probe_feasible") is True
            or raw.get("probe_passed") is True
            or (req_probe is not None and pr is not None and pr + 1e-9 >= req_probe)
        )
        gate_passed = bool(
            raw.get("gate_passed_relay")
            or raw.get("feasible") is True
            or raw.get("hard_gates_passed") is True
            or (probe_ok and diag_ok)
        )
        if req_probe is not None and pr is not None:
            probe_def = max(0.0, req_probe - pr)
        elif pr is not None:
            probe_def = max(0.0, 1.0 - pr)
        else:
            probe_def = 0.0 if probe_ok else 1.0
        if diag_cap is not None and d_vr is not None:
            diag_exc = max(0.0, d_vr - diag_cap)
        elif d_vr is not None:
            diag_exc = max(0.0, d_vr)
        else:
            diag_exc = 0.0 if diag_ok else 1.0

        rank_key = (
            1 if gate_passed else 0,
            1 if score > 0.0 else 0,
            1 if diag_ok else 0,
            round(-probe_def, 4),
            round(-diag_exc, 4),
            round(score, 6),
        )
        dedup_key = str(
            raw.get("template_digest")
            or raw.get("digest")
            or raw.get("template_dir")
            or raw.get("draft_dir")
            or raw.get("draft_id")
            or raw.get("name")
            or ""
        )
        blocker_set = frozenset(str(b) for b in (raw.get("blockers") or ()) if str(b))
        item = {
            **dict(raw),
            "local_score": prov["local_smoke_score"],
            "local_smoke_score": prov["local_smoke_score"],
            "local_task_scores": dict(prov["local_task_scores"]),
            "outer_score": prov["outer_score"],
            "outer_task_scores": dict(prov["outer_task_scores"]),
            "outer_stage": prov["outer_stage"],
            **({"outer_eval_scale": prov["outer_eval_scale"]} if prov["outer_eval_scale"] else {}),
            "local_to_outer_gap": prov["local_to_outer_gap"],
            "local_to_outer_task_gaps": dict(prov["local_to_outer_task_gaps"]),
            **({"score_source": prov["score_source"]} if prov["score_source"] else {}),
            "probe_pass_rate": round(float(pr), 4) if pr is not None else None,
            "max_diagnostic_violation_rate": round(float(d_vr), 6) if d_vr is not None else None,
            "gate_passed_relay": gate_passed,
            "quarantined": True,
            "adoptable": False,
        }
        scored.append((rank_key, item, dedup_key, task_score_map, blocker_set))

    if not scored:
        return []
    # Keep best entry per distinct template/digest identity
    best_by_key: dict[str, tuple[tuple[Any, ...], dict[str, Any], dict[str, float], frozenset[str]]] = {}
    for rank_key, item, dedup_key, t_scores, b_set in scored:
        prev = best_by_key.get(dedup_key)
        if prev is None or rank_key > prev[0]:
            best_by_key[dedup_key] = (rank_key, item, t_scores, b_set)
    pool = sorted(best_by_key.items(), key=lambda kv: kv[1][0], reverse=True)
    selected_keys = [pool[0][0]]
    selected_items = [pool[0][1][1]]
    selected_tscores = [pool[0][1][2]]
    selected_blockers = [pool[0][1][3]]
    if limit <= 1 or len(pool) <= 1:
        return selected_items

    remaining = list(pool[1:])
    while len(selected_items) < limit and remaining:
        def _comp_key(entry: tuple[str, tuple[tuple[Any, ...], dict[str, Any], dict[str, float], frozenset[str]]]):
            _dk, (rk, _it, t_sc, b_set) = entry
            domain_adv = 0.0
            if t_sc:
                for tid, val in t_sc.items():
                    best_sel = max((s.get(tid, -math.inf) for s in selected_tscores), default=-math.inf)
                    if math.isfinite(best_sel) and val > best_sel + 0.01:
                        domain_adv = max(domain_adv, val - best_sel)
            distinct_blocker = int(bool(b_set) and all(b_set != sb for sb in selected_blockers))
            return (1 if domain_adv > 0.0 else 0, distinct_blocker, round(domain_adv, 4), rk)

        best_next = max(remaining, key=_comp_key)
        remaining.remove(best_next)
        if best_next[0] in selected_keys:
            continue
        selected_keys.append(best_next[0])
        selected_items.append(best_next[1][1])
        selected_tscores.append(best_next[1][2])
        selected_blockers.append(best_next[1][3])
    return selected_items


def _select_cold_start_draft(
    candidates: Sequence[Mapping[str, Any]],
    *,
    target_probe_bar: float | None = None,
    max_diagnostic_violation_rate: float | None = None,
) -> dict[str, Any] | None:
    """Pick the best non-crashing full-coverage cold-start draft for quarantine persistence.

    Prefers already-gate-passing relay/bootstrap candidates, then highest positive local/det score
    with minimal probe/diagnostic deficit. Returned drafts are strictly quarantined and non-adoptable.
    """

    picked = _select_cold_start_drafts(
        candidates,
        max_drafts=1,
        target_probe_bar=target_probe_bar,
        max_diagnostic_violation_rate=max_diagnostic_violation_rate,
    )
    return picked[0] if picked else None


def _forecast_fingerprint(evaluation: Evaluation) -> str:
    predicted = np.array(evaluation.predicted, dtype="<f8", copy=True, order="C")
    predicted[np.isnan(predicted)] = np.nan
    predicted[predicted == 0] = 0.0
    return hashlib.sha256(predicted.tobytes()).hexdigest()


def _horizon_scores(evaluation: Evaluation) -> dict[str, float]:
    return {str(horizon): score for horizon, score in evaluation.horizon_scores().items()}


def _attribution_summary(arms: dict[str, Any], tasks: Sequence[TaskSpec]) -> dict[str, Any]:
    comparisons = {}
    for label, arm in arms.items():
        if label == "incumbent":
            continue
        matched, missing = {}, []
        for task in tasks:
            own, incumbent = arm["tasks"][task.id], arms["incumbent"]["tasks"][task.id]
            if own["episode_over_template"] is None or incumbent["episode_over_template"] is None:
                missing.append(task.id)
                continue
            matched[task.id] = {"template_gain": own["template"]["score"] - incumbent["template"]["score"],
                                "episode_over_template_gain": (own["episode_over_template"]
                                                               - incumbent["episode_over_template"]),
                                "episode_gain": own["episode_mean"] - incumbent["episode_mean"]}
            horizon_gains = {}
            for horizon, score in own.get("episode_horizons", {}).items():
                before = incumbent.get("episode_horizons", {}).get(horizon)
                prior = incumbent["template"].get("horizons", {}).get(horizon)
                next_score = own["template"].get("horizons", {}).get(horizon)
                if None not in (before, prior, next_score):
                    horizon_gains[horizon] = {
                        "episode_gain": score - before, "template_gain": next_score - prior,
                        "episode_over_template_gain": (score - next_score) - (before - prior)}
            matched[task.id]["horizons"] = horizon_gains
        means = {key: sum(row[key] for row in matched.values()) / len(matched) if matched else None
                 for key in ("template_gain", "episode_over_template_gain", "episode_gain")}
        comparisons[label] = {"matched_tasks": len(matched), "expected_tasks": len(tasks), "missing_tasks": missing,
                              "status": "complete" if not missing else "partial" if matched else "unavailable",
                              "mean_on_matched_tasks": means, "tasks": matched}
    return comparisons


def _guidance_digest(entries: list[dict[str, Any]]) -> str | None:
    return digest({"schema": "ecogym.expert-guidance/1", "entries": entries}) if entries else None


# every file of these layers is part of a round's episode/judge measurement: the code that runs the episodes
# and the judge, and what the agents read (a domain pack's task background, presets, knowledge and expert;
# the seed harness). Pure outer-loop orchestration modules (evolution/*.py, evolver.md) are tracked separately
# in ``orchestration_sources`` / ``orchestration_digest`` so outer-loop bugfixes never invalidate historical
# episode scores.
MEASURED_LAYERS = ("data", "domains", "episodes", "evaluation", "harness", "kernel", "protocol", "solvers", "task")
ORCHESTRATION_SOURCES = (
    "beam.py",
    "loop.py",
    "evolver.py",
    "evolver.md",
    "discovery.py",
    "experience.py",
    "lifecycle.py",
    "methods.py",
    "pareto.py",
    "playbook.py",
    "relay.py",
)
_EXEC_IDENTITY_CACHE: dict[tuple[str, str, int], dict[str, Any]] = {}
_EXEC_HASH_MAX_BYTES = 32 * 1024 * 1024


def measured_sources(package: Path) -> list[Path]:
    """Episode/judge/domain/task/harness files whose bytes a round's semantic measurement identity covers."""

    sources: list[Path] = []
    for layer in MEASURED_LAYERS:
        root = package / layer
        # hidden files (.DS_Store) and byte code come and go without changing anything
        sources.extend(sorted(path for path in root.rglob("*") if path.is_file() and path.suffix != ".pyc"
                              and not any(part.startswith(".") or part == "__pycache__"
                                          for part in path.relative_to(root).parts)))
    return sources


def orchestration_sources(package: Path) -> list[Path]:
    """Outer-loop orchestration files recorded separately as ``orchestration_digest`` for auditability."""

    return [
        path
        for name in ORCHESTRATION_SOURCES
        if (path := package / "evolution" / name).is_file()
    ]


def _executable_semantic_identity(executable: Path, *, role: str = "") -> dict[str, Any]:
    """Semantic version/ABI identity of a runtime executable, strictly free of filesystem ``st_mtime_ns``.

    Resolves Python interpreters to ``(version, implementation, platform)`` and ``dsh`` to its npm package
    version when available, falling back to content SHA-256 (for small stubs/binaries) or file size so VM
    restarts and inode/mtime churn never invalidate historical measurements while actual binary upgrades still do.
    """

    target = executable.resolve()
    try:
        size = int(target.stat().st_size)
    except OSError:
        return {"role": role or target.name, "missing": True}
    cache_key = (role, str(target), size)
    cached = _EXEC_IDENTITY_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)

    identity: dict[str, Any] | None = None
    lower_name = target.name.lower()
    if role == "dsh" or lower_name.startswith("dsh"):
        cur = target.parent
        for _ in range(4):
            pkg_json = cur / "package.json"
            if pkg_json.is_file():
                with contextlib.suppress(OSError, ValueError, TypeError):
                    meta = json.loads(pkg_json.read_text(encoding="utf-8"))
                    if isinstance(meta, Mapping) and meta.get("version"):
                        identity = {
                            "kind": "dsh",
                            "name": str(meta.get("name") or "dsh"),
                            "version": str(meta["version"]),
                        }
                        break
            if cur.parent == cur:
                break
            cur = cur.parent
    elif (role in ("python", "model_python") or "python" in lower_name) and os.access(target, os.X_OK):
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            probe_code = (
                "import sys,sysconfig;"
                "v=sys.version_info;"
                "print(f'{v[0]}.{v[1]}.{v[2]}|{sys.implementation.name}|{sysconfig.get_platform()}')"
            )
            proc = subprocess.run(
                [str(target), "-c", probe_code],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            line = (proc.stdout or "").strip().splitlines()[-1] if proc.returncode == 0 and proc.stdout else ""
            parts = line.split("|")
            if len(parts) == 3 and parts[0]:
                identity = {
                    "kind": "python",
                    "version": parts[0],
                    "implementation": parts[1],
                    "platform": parts[2],
                }

    if identity is None:
        if size <= _EXEC_HASH_MAX_BYTES:
            try:
                sha = hashlib.sha256(target.read_bytes()).hexdigest()
                identity = {"kind": role or "binary", "sha256": sha, "size": size}
            except OSError:
                identity = {"kind": role or "binary", "size": size}
        else:
            identity = {"kind": role or "binary", "size": size}

    _EXEC_IDENTITY_CACHE[cache_key] = dict(identity)
    return identity


def _safe_behavior(harness: Any, fallback: str) -> str:
    """Return ``behavior_digest(harness)``, falling back to ``fallback`` for minimal test harnesses."""

    try:
        return behavior_digest(harness)
    except (AttributeError, TypeError, OSError):
        return fallback


class _DeadlineWindDown(RunStopped):
    """Internal mid-round relay checkpoint deadline signal converted to a clean ``wall_clock_deadline`` finish.

    Subclasses ``RunStopped`` so direct callers/tests of ``_relay_propose`` still observe ``RunStopped``
    with ``stop_reason == 'deadline_relay_checkpoint'``, while ``Evolution._rounds`` converts it into a
    clean ``evolve_finished`` (``reason='wall_clock_deadline'``) preserving the last adopted incumbent
    and allowing ``auto_verify_on_finish`` + ``auto_rollover`` to run cleanly.
    """

    def __init__(
        self,
        message: str,
        *,
        generation: int,
        stage: int,
        total_stages: int,
        remaining_seconds: float,
        next_stage_est: float,
        reserve_seconds: float,
    ) -> None:
        super().__init__(message)
        self.generation = int(generation)
        self.stage = int(stage)
        self.total_stages = int(total_stages)
        self.remaining_seconds = float(remaining_seconds)
        self.next_stage_est = float(next_stage_est)
        self.reserve_seconds = float(reserve_seconds)


def _gate_confirm(gate: Any, error: str, *, quota_exhausted: bool = False) -> bool:
    """Invoke ``gate.confirm`` with ``quota_exhausted`` while remaining compatible with 1-arg test doubles."""

    try:
        return bool(gate.confirm(error, quota_exhausted=quota_exhausted))
    except TypeError:
        return bool(gate.confirm(error))


def _require_replies(entries: list[dict[str, Any]]) -> None:
    """Stop the run (resumably) when no episode of a round ran, after retries: ``HostFailure`` when every attempt
    failed on this machine (``error``), else ``ServiceDown`` (no model reply: the provider is down or refusing;
    or a mix). The reasons are counted, most frequent first: many episodes failing alike give one line."""

    if entries and not any(entry.get("status") not in ("infra_failed", "error") for entry in entries):
        counts = collections.Counter(entry.get("upstream_error") or entry.get("error") or entry.get("status", "")
                                     for entry in entries)
        reasons = "; ".join(f"{count}× {reason}" if count > 1 else reason
                            for reason, count in counts.most_common())[:1500]
        if all(entry.get("status") == "error" for entry in entries):
            raise HostFailure("no episode of this round ran: this machine failed every attempt, not the model "
                              f"service (after retries): {reasons}")
        is_quota = any(
            bool(entry.get("quota_exhausted"))
            or is_quota_exhausted_error(None, str(entry.get("upstream_error") or entry.get("error") or ""))
            for entry in entries
        )
        raise ServiceDown(f"no episode of this round ran (no model reply or a host error, after retries): {reasons}",
                          outage=all(entry.get("status") == "infra_failed" for entry in entries),
                          quota_exhausted=is_quota)


def _detect_mass_provider_starvation(
    entries: Sequence[Mapping[str, Any]],
    tasks: Sequence[TaskSpec],
    candidates: Sequence[Mapping[str, Any]],
    *,
    required_replicates: int,
    incumbent_pool: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    skip_candidate_tasks: Collection[tuple[str, str]] = (),
) -> tuple[bool, bool, str]:
    """Detect mid-round mass ``provider_starved`` / ``quota_exhausted`` failures that would poison comparisons.

    Returns ``(triggered, is_quota_exhausted, error_summary)``. Never triggers on routine 1-2 crashed/timeout
    replicates without provider starvation or billing quota exhaustion.
    """

    fresh = [e for e in entries if not e.get("reused") and not e.get("fast_track")]
    if not fresh or not tasks:
        return False, False, ""
    quota_entries = [
        e for e in fresh
        if bool(e.get("quota_exhausted"))
        or is_quota_exhausted_error(None, str(e.get("upstream_error") or e.get("error") or ""))
    ]
    starved_entries = [
        e for e in fresh
        if bool(e.get("provider_starved"))
        or (
            e.get("status") == "infra_failed"
            and bool(e.get("upstream_error") or e.get("quota_exhausted"))
        )
    ]
    if not quota_entries and not starved_entries:
        return False, False, ""
    max_under_rep = max(1, len(tasks) // 4) if required_replicates >= 2 else 0
    has_missing_or_blocked = False
    if not candidates:
        # Gen-0 baseline: check incumbent task coverage
        for task in tasks:
            inc_ok = [e for e in entries if e.get("role") == "incumbent" and e.get("task") == task.id and usable(e)]
            if len(inc_ok) < 1:
                has_missing_or_blocked = True
                break
    else:
        skip_set = {(str(cn), str(tid)) for cn, tid in skip_candidate_tasks}
        for cand in candidates:
            cname = str(cand.get("name") or "")
            if any(e.get("status") == "pruned" and e.get("candidate") == cname for e in entries):
                continue
            miss_n = 0
            under_n = 0
            for task in tasks:
                if (cname, task.id) in skip_set:
                    continue
                own_ok = [
                    e for e in entries
                    if e.get("role") == "candidate" and e.get("candidate") == cname
                    and e.get("task") == task.id and usable(e)
                ]
                if incumbent_pool is not None:
                    inc_ok = list(incumbent_pool.get(task.id, ()))
                else:
                    inc_ok = [
                        e for e in entries
                        if e.get("role") == "incumbent" and e.get("task") == task.id and usable(e)
                    ]
                have = min(len(own_ok), len(inc_ok))
                if have < 1:
                    miss_n += 1
                elif have < required_replicates:
                    under_n += 1
            if miss_n > 0 or under_n > max_under_rep:
                has_missing_or_blocked = True
                break
    if not has_missing_or_blocked:
        return False, False, ""
    is_quota = bool(quota_entries)
    mass_starved = len(starved_entries) >= 2 and (len(starved_entries) / max(1, len(fresh))) >= 0.25
    if not (is_quota or mass_starved):
        return False, False, ""
    source = quota_entries if quota_entries else starved_entries
    counts = collections.Counter(
        str(e.get("upstream_error") or e.get("error") or e.get("status") or "provider_starved")[:300]
        for e in source
    )
    summary = "; ".join(f"{cnt}× {msg}" if cnt > 1 else msg for msg, cnt in counts.most_common(3))[:800]
    return True, is_quota, summary


def latest_version(ledger: Ledger, train: Sequence[str], *, method_research: str,
                   method_registry_digest: str | None = None,
                   model_tools_enabled: bool = False) -> tuple[Harness, str] | None:
    """The final version of the newest run that adopted one and its run id, for ``harness = "latest"``; None when
    no run qualifies. Every run that evolved it, back to a version no run adopted, trained on tasks all among
    ``train``: a version evolved with another task in view may have learned from one of this suite's holdout
    tasks (``evidence.related_runs`` applies the same rule to what the evolver reads). As there, a version from a
    run with method research reaches only runs with the same mode and registry (an ``internal`` run never starts
    from one found with web research); one from an ``internal`` run reaches every mode. Enforces one-way
    cross-mode isolation: Mode A (``model_tools_enabled=False``) never inherits from Mode B runs or harnesses
    requiring ``ecogym_models``; Mode B may inherit from either Mode A or Mode B runs. The version must resolve here."""

    probe = {
        "run_id": "",
        "suite": {"train": list(train)},
        "config": {
            "method_research": method_research,
            "model_tools_enabled": bool(model_tools_enabled),
        },
        "method_registry_digest": method_registry_digest,
    }
    allowed = {other["run_id"]: other for other in related_runs(ledger, probe)}
    for run_id, other in allowed.items():  # newest first
        if not other["adoptions"]:
            continue
        prov = provenance_runs(ledger, other["incumbent"], limit=None)
        if not prov or any(prov_run not in allowed for prov_run in prov):
            continue  # every run in its full provenance DAG must qualify
        with contextlib.suppress(HarnessError):
            resolved = resolve(other["incumbent"])
            resolved_root = getattr(resolved, "root", None)
            if (
                not model_tools_enabled
                and isinstance(resolved_root, Path)
                and scan_harness_model_tools(resolved_root).get("uses_model_tools")
            ):
                continue  # defense-in-depth: Mode A must never inherit a harness requiring ecogym_models
            return resolved, run_id
    return None


def _preflight_model_tools(config: EvolveConfig) -> None:
    """Verify isolated ``model-python`` readiness when Mode B is enabled."""

    preflight_model_tools(config, resolve_python=resolve_model_python)


def _step_down_reasoning_effort(effort: str) -> str:
    """Step down ``reasoning_effort`` one notch within valid DSH ``EFFORTS`` (off/low/high/max).

    DSH's ``llm-deepseek`` rejects ``"medium"`` with ``UNSUPPORTED_REASONING_EFFORT``, so stepping
    ``max -> high -> low`` (and ``medium -> low`` if ever supplied) stays valid across every route.
    """

    mapping = {"max": "high", "high": "low", "medium": "low"}
    return mapping.get(str(effort or "").strip().lower(), effort)


class Evolution:
    def __init__(self, config: EvolveConfig, ledger_path: Path, *,
                 on_event: Callable[[str, dict[str, Any]], None] | None = None) -> None:
        """``on_event`` sees every logged event and an ``episode`` notice per finished episode (progress only)."""

        self.config = config
        self.ledger_path = Path(ledger_path)
        self.suite = suite_spec(config.suite)
        gates = self.suite.gates
        if gates.test == "signed_rank" and not signed_rank_reachable(len(self.suite.train), gates.confidence,
                                                                     config.candidates):
            raise ValueError(f"with {config.candidates} candidates a round, the signed-rank gate of {self.suite.id} "
                             f"cannot pass on {len(self.suite.train)} training tasks; use fewer candidates")
        self.tasks: list[TaskSpec] = self.suite.tasks("train")
        self.benches: dict[str, Bench] = {}
        self.cancel = threading.Event()
        self.stop_reason: str | None = None  # why it is asked to stop (user, shutdown); set by whoever stops it
        self.on_event = on_event
        self._evaluations: dict[str, Evaluation] = {}
        mt_enabled = bool(getattr(config, "model_tools_enabled", False))
        self._start_cache = StartCache(
            protocol=judge_protocol_for(mt_enabled),
            model_tools_digest=model_tools_digest(config) if mt_enabled else "",
        )
        self._template_smoke_cache: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
        self._template_eval_cache: dict[tuple[Any, ...], dict[str, Evaluation]] = {}
        self._scored_probe_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._diversity_cache: dict[tuple[str, int, str], dict[str, Any]] = {}
        self._cache_lock = threading.Lock()
        self._notify_lock = threading.Lock()
        self._lease_lock = threading.RLock()
        self._writer_lease: RunWriterLease | None = None
        self._evolver_side_writers: int = 0
        self._active_target_probe_bar: float | None = None
        self._last_session_drafts: list[dict[str, Any]] = []
        self._gates: dict[str, ServiceGate] = {}  # model -> its gate, for the models the run was started with
        self._run_model_context: ModelToolsContext | None = None
        self._active_run_id: str = ""
        self._hardware_concurrency_report: dict[str, Any] | None = None
        self.method_registry = None
        if config.method_registry and config.method_research != "internal":
            from .methods import MethodRegistry

            self.method_registry = MethodRegistry(Path(config.method_registry)).pin()
            self.method_registry.check_agent_isolation(scratch_root() / "_method_registry_preflight",
                                                       discover_runtime())
            if config.method_research == "supplied" and not self.method_registry.available():
                raise ValueError("supplied method research needs at least one approved method")

    # ---- plumbing ---------------------------------------------------------------------------------------------

    def _notify(self, kind: str, body: dict[str, Any]) -> None:
        if self.on_event is not None:
            with self._notify_lock, contextlib.suppress(Exception):  # progress display must never break a run
                self.on_event(kind, body)

    def _sync_writer_lease(self, run_id: str) -> None:
        """Advance the active run writer lease tip after authorized in-process child appends."""

        lock = getattr(self, "_lease_lock", None)
        if lock is None:
            return
        with lock:
            lease = getattr(self, "_writer_lease", None)
            if lease is not None and lease.active and lease.run_id == run_id:
                lease.sync_tip()

    def _log(self, run_id: str, kind: str, body: dict[str, Any]) -> None:
        if kind not in _LOOP_EVENT_KINDS:
            raise ValueError(f"unknown event kind {kind}")
        lock = getattr(self, "_lease_lock", None)
        lease = getattr(self, "_writer_lease", None)
        if lock is not None and lease is not None and lease.active and lease.run_id == run_id:
            with lock:
                lease = getattr(self, "_writer_lease", None)
                if lease is not None and lease.active and lease.run_id == run_id:
                    try:
                        lease.append(kind, body)
                    except LedgerConflict:
                        # While our own child run_evolver session(s) are active, tolerate strictly
                        # authorized side-events appended by those child sessions; any structural
                        # out-of-band event from an external writer still fails closed!
                        if getattr(self, "_evolver_side_writers", 0) <= 0:
                            raise
                        with Ledger(self.ledger_path) as check_db:
                            newer = [
                                ev for ev in check_db.events(run_id) if ev.seq > lease.last_seq
                            ]
                        if not newer or not all(ev.kind in _EVOLVER_SIDE_EVENT_KINDS for ev in newer):
                            raise
                        lease.sync_tip()
                        lease.append(kind, body)
                else:
                    with Ledger(self.ledger_path) as ledger:
                        ledger.append(run_id, kind, body)
        else:
            with Ledger(self.ledger_path) as ledger:
                ledger.append(run_id, kind, body)
        self._notify(kind, body)

    def _gate_policy(self) -> GatePolicy:
        """Single-source-of-truth validity and probe gate policy derived from ``self.suite.gates``."""

        return GatePolicy.from_suite_gates(getattr(getattr(self, "suite", None), "gates", None))

    def _task_groups_map(self, tasks: Sequence[TaskSpec] | None = None) -> dict[str, str]:
        """Map task IDs to their dataset/domain group label for per-group probe enforcement."""

        chosen = getattr(self, "tasks", ()) if tasks is None else tasks
        groups: dict[str, str] = {}
        for task in chosen:
            grp = str(getattr(task, "dataset", "") or str(task.id).partition(":")[0]).strip()
            if grp:
                groups[str(task.id)] = grp
        return groups

    def _incumbent_probe_summary(
        self,
        view: Mapping[str, Any] | None,
        incumbent_digest: str | None = None,
        *,
        extra_entries: Sequence[Mapping[str, Any]] = (),
        task_ids: Collection[str] | None = None,
    ) -> tuple[dict[str, dict[str, Any]], float | None]:
        """Collect per-task empirical probe pass rates and aggregate rate for ``incumbent_digest``.

        When ``task_ids`` is supplied (e.g., a relay stage's task subset), restricts both the returned
        per-task map and aggregate probe pass rate strictly to ``task_ids`` so full-suite averages
        never leak into stage-local probe bars.

        Resolves per task (never dropping uncovered tasks or letting older rounds shadow fresh probes):
        1. Fresh ``extra_entries`` incumbent probes take precedence per task (preferring non-``fast_track``
           within ``extra_entries`` for that task when both exist).
        2. Any task still missing is filled per task newest-first from ``view["rounds"]`` (stopping per task
           at the newest finished round/stage containing that task, preferring non-``fast_track`` within that
           round for that task when both exist).
        """

        target_digest = str(incumbent_digest or "").strip()
        if not target_digest and isinstance(view, Mapping):
            target_digest = str(view.get("incumbent") or "").strip()
            if not target_digest and isinstance(view.get("seed"), Mapping):
                target_digest = str(view["seed"].get("digest") or "").strip()

        allowed_tasks: set[str] | None = (
            {str(tid) for tid in task_ids if str(tid)} if task_ids is not None else None
        )
        resolved_vals: dict[str, list[float]] = {}
        resolved_ac_vals: dict[str, list[float]] = {}
        resolved_ac_totals: dict[str, list[int]] = {}
        seen_eps: set[str] = set()

        def _collect_bucket(
            entries: Sequence[Any],
            *,
            require_incumbent_role: bool = False,
            skip_tasks: set[str] | None = None,
        ) -> tuple[
            dict[str, list[float]],
            dict[str, list[float]],
            dict[str, list[float]],
            dict[str, list[float]],
            dict[str, list[int]],
            dict[str, list[int]],
        ]:
            bucket_agent: dict[str, list[float]] = {}
            bucket_any: dict[str, list[float]] = {}
            bucket_ac_agent: dict[str, list[float]] = {}
            bucket_ac_any: dict[str, list[float]] = {}
            bucket_tot_agent: dict[str, list[int]] = {}
            bucket_tot_any: dict[str, list[int]] = {}
            for entry in entries:
                if not isinstance(entry, Mapping):
                    continue
                if require_incumbent_role and entry.get("role") != "incumbent":
                    continue
                if is_same_run_reuse(entry) or not usable(entry):
                    continue
                if target_digest and entry.get("harness") != target_digest:
                    continue
                if not target_digest and entry.get("role") != "incumbent":
                    continue
                tid = str(entry.get("task") or "")
                if not tid or (skip_tasks is not None and tid in skip_tasks):
                    continue
                if allowed_tasks is not None and tid not in allowed_tasks:
                    continue
                ep_id = str(entry.get("episode") or "")
                if ep_id:
                    if ep_id in seen_eps:
                        continue
                    seen_eps.add(ep_id)
                rate = _entry_probe_pass_rate(entry)
                if rate is None:
                    continue
                bucket_any.setdefault(tid, []).append(rate)
                _ac_p, ac_tot, ac_r = extract_active_control_info(entry.get("probes"))
                if ac_tot is not None:
                    bucket_tot_any.setdefault(tid, []).append(ac_tot)
                if ac_r is not None:
                    bucket_ac_any.setdefault(tid, []).append(ac_r)
                if not entry.get("fast_track"):
                    bucket_agent.setdefault(tid, []).append(rate)
                    if ac_tot is not None:
                        bucket_tot_agent.setdefault(tid, []).append(ac_tot)
                    if ac_r is not None:
                        bucket_ac_agent.setdefault(tid, []).append(ac_r)
            return bucket_agent, bucket_any, bucket_ac_agent, bucket_ac_any, bucket_tot_agent, bucket_tot_any

        def _commit_bucket(
            bucket_agent: Mapping[str, list[float]],
            bucket_any: Mapping[str, list[float]],
            bucket_ac_agent: Mapping[str, list[float]],
            bucket_ac_any: Mapping[str, list[float]],
            bucket_tot_agent: Mapping[str, list[int]],
            bucket_tot_any: Mapping[str, list[int]],
        ) -> None:
            for tid, vals_any in bucket_any.items():
                if tid in resolved_vals:
                    continue
                vals_agent = bucket_agent.get(tid)
                use_agent = bool(vals_agent)
                resolved_vals[tid] = list(vals_agent) if use_agent and vals_agent else list(vals_any)
                ac_vals = (bucket_ac_agent.get(tid) if use_agent else None) or bucket_ac_any.get(tid)
                if ac_vals:
                    resolved_ac_vals[tid] = list(ac_vals)
                tot_vals = (bucket_tot_agent.get(tid) if use_agent else None) or bucket_tot_any.get(tid)
                if tot_vals:
                    resolved_ac_totals[tid] = list(tot_vals)

        if extra_entries:
            ex_a, ex_any, ex_aca, ex_acany, ex_ta, ex_tany = _collect_bucket(
                extra_entries, require_incumbent_role=True
            )
            _commit_bucket(ex_a, ex_any, ex_aca, ex_acany, ex_ta, ex_tany)

        if isinstance(view, Mapping):
            for round_ in reversed(view.get("rounds") or ()):
                if not isinstance(round_, Mapping):
                    continue
                covered = set(resolved_vals)
                r_agent: dict[str, list[float]] = {}
                r_any: dict[str, list[float]] = {}
                r_ac_agent: dict[str, list[float]] = {}
                r_ac_any: dict[str, list[float]] = {}
                r_tot_agent: dict[str, list[int]] = {}
                r_tot_any: dict[str, list[int]] = {}
                if round_.get("finished"):
                    ep_a, ep_any, ep_aca, ep_acany, ep_ta, ep_tany = _collect_bucket(
                        round_.get("episodes") or (),
                        require_incumbent_role=False,
                        skip_tasks=covered,
                    )
                    for tid, vals in ep_any.items():
                        r_any.setdefault(tid, []).extend(vals)
                    for tid, vals in ep_a.items():
                        r_agent.setdefault(tid, []).extend(vals)
                    for tid, vals in ep_acany.items():
                        r_ac_any.setdefault(tid, []).extend(vals)
                    for tid, vals in ep_aca.items():
                        r_ac_agent.setdefault(tid, []).extend(vals)
                    for tid, vals in ep_tany.items():
                        r_tot_any.setdefault(tid, []).extend(vals)
                    for tid, vals in ep_ta.items():
                        r_tot_agent.setdefault(tid, []).extend(vals)
                for st in reversed(round_.get("relay_stages") or ()):
                    if isinstance(st, Mapping) and (round_.get("finished") or st.get("finished")):
                        st_a, st_any, st_aca, st_acany, st_ta, st_tany = _collect_bucket(
                            st.get("episodes") or (),
                            require_incumbent_role=True,
                            skip_tasks=covered,
                        )
                        for tid, vals in st_any.items():
                            r_any.setdefault(tid, []).extend(vals)
                        for tid, vals in st_a.items():
                            r_agent.setdefault(tid, []).extend(vals)
                        for tid, vals in st_acany.items():
                            r_ac_any.setdefault(tid, []).extend(vals)
                        for tid, vals in st_aca.items():
                            r_ac_agent.setdefault(tid, []).extend(vals)
                        for tid, vals in st_tany.items():
                            r_tot_any.setdefault(tid, []).extend(vals)
                        for tid, vals in st_ta.items():
                            r_tot_agent.setdefault(tid, []).extend(vals)
                if r_any:
                    _commit_bucket(r_agent, r_any, r_ac_agent, r_ac_any, r_tot_agent, r_tot_any)

        if not resolved_vals:
            return {}, None
        by_task: dict[str, dict[str, Any]] = {}
        for tid, vals in resolved_vals.items():
            mean_r = round(sum(vals) / len(vals), 4)
            rec: dict[str, Any] = {
                "probe_pass_rate": mean_r,
                "probe_passed": mean_r >= 1.0 - 1e-9,
                "probe_status": "passed" if mean_r >= 1.0 - 1e-9 else "failed",
            }
            if tid in resolved_ac_totals:
                rec["active_control_total"] = max(resolved_ac_totals[tid])
            if tid in resolved_ac_vals and (rec.get("active_control_total") is None or rec["active_control_total"] > 0):
                rec["active_control_pass_rate"] = round(sum(resolved_ac_vals[tid]) / len(resolved_ac_vals[tid]), 4)
            by_task[tid] = rec
        agg = round(sum(v["probe_pass_rate"] for v in by_task.values()) / len(by_task), 4)
        return by_task, agg

    def _incumbent_is_naive_template(
        self,
        view: Mapping[str, Any] | None = None,
        *,
        incumbent_digest: str | None = None,
    ) -> bool:
        """True iff incumbent matches seed digest OR its recorded static template local mean is
        ``<= COLD_START_NAIVE_LOCAL_SCORE`` (0.05).

        Strictly relies on visible local/digest identity (``seed.digest`` and ``LOCAL_STAGE`` candidate
        ``smoke`` records) — NEVER peeks at hidden ``SCORED_STAGE`` or holdout scores.
        """

        if not isinstance(view, Mapping):
            return False
        seed_obj = view.get("seed") if isinstance(view.get("seed"), Mapping) else {}
        seed_dig = str(seed_obj.get("digest") or "").strip()
        inc_dig = str(incumbent_digest or "").strip()
        if not inc_dig:
            inc_dig = str(view.get("incumbent") or "").strip()
        if not inc_dig:
            finished = [
                r for r in (view.get("rounds") or ())
                if isinstance(r, Mapping) and r.get("finished")
            ]
            if finished:
                inc_dig = str(finished[-1].get("incumbent_after") or "").strip()
        if not inc_dig:
            inc_dig = seed_dig
        if not inc_dig:
            return False

        def _smoke_local_mean(smoke_obj: Any) -> float | None:
            if not isinstance(smoke_obj, Mapping):
                return None
            tasks_map = smoke_obj.get("tasks")
            if isinstance(tasks_map, Mapping):
                vals = [
                    float(v)
                    for item in tasks_map.values()
                    if isinstance(item, Mapping) and (v := finite_float(item.get("score"))) is not None
                ]
                if vals:
                    return float(sum(vals) / len(vals))
            return finite_float(smoke_obj.get("score"))

        # Check measured static local template score FIRST (so warm-started strong champions whose
        # incumbent_digest == seed_digest are NOT misclassified as naive templates!).
        if (
            seed_dig
            and inc_dig == seed_dig
            and (seed_local_mean := _smoke_local_mean(seed_obj.get("smoke"))) is not None
        ):
            return seed_local_mean <= COLD_START_NAIVE_LOCAL_SCORE + 1e-9
        for round_ in reversed(view.get("rounds") or ()):
            if not isinstance(round_, Mapping):
                continue
            for cand in round_.get("candidates") or ():
                if not isinstance(cand, Mapping) or str(cand.get("digest") or "").strip() != inc_dig:
                    continue
                if (local_mean := _smoke_local_mean(cand.get("smoke"))) is not None:
                    return local_mean <= COLD_START_NAIVE_LOCAL_SCORE + 1e-9
            for st in reversed(round_.get("relay_stages") or ()):
                if not isinstance(st, Mapping):
                    continue
                for cand in st.get("candidates") or ():
                    if not isinstance(cand, Mapping) or str(cand.get("digest") or "").strip() != inc_dig:
                        continue
                    if (local_mean := _smoke_local_mean(cand.get("smoke"))) is not None:
                        return local_mean <= COLD_START_NAIVE_LOCAL_SCORE + 1e-9
        for st in reversed(view.get("bootstrap_steps") or ()):
            if not isinstance(st, Mapping):
                continue
            for cand in (*(st.get("candidates") or ()), *(st.get("frontier") or ())):
                if not isinstance(cand, Mapping) or str(cand.get("digest") or "").strip() != inc_dig:
                    continue
                if (local_mean := _smoke_local_mean(cand.get("smoke"))) is not None:
                    return local_mean <= COLD_START_NAIVE_LOCAL_SCORE + 1e-9
        # Before falling back to digest identity on warm-started champions (where seed_digest ==
        # incumbent_digest and evolve_started never populated seed["smoke"]), query recorded
        # template measurements (Gen-0 template_attribution / bootstrap inc_tpl_score / fast-track
        # template scores) for seed_dig so warm-started strong champions are NOT misclassified as naive.
        if seed_dig and inc_dig == seed_dig:
            measured_tpl = self._measured_incumbent_template_score(view, inc_dig)
            if measured_tpl is not None:
                return measured_tpl <= COLD_START_NAIVE_LOCAL_SCORE + 1e-9
            return True
        return False

    def _calibrated_target_probe_bar(
        self,
        view: Mapping[str, Any] | None = None,
        incumbent_digest: str | None = None,
        *,
        incumbent_probe_rate: float | None = None,
        extra_entries: Sequence[Mapping[str, Any]] = (),
        task_ids: Collection[str] | None = None,
        mode: str = "outer",
        incumbent_is_naive_template: bool | None = None,
        candidate_local_score: float | None = None,
        bootstrap_floor: float | None = None,
        allow_unrequired: bool = False,
    ) -> float | None:
        """Compute unified calibrated ``target_probe_bar`` via ``GatePolicy.effective_probe_target``."""

        policy = self._gate_policy()
        if not policy.require_probes:
            if not allow_unrequired:
                return None
            policy = replace(policy, require_probes=True)
        inc_is_naive = (
            bool(incumbent_is_naive_template)
            if incumbent_is_naive_template is not None
            else (
                self._incumbent_is_naive_template(view, incumbent_digest=incumbent_digest)
                if isinstance(view, Mapping)
                else False
            )
        )
        inc_rate = finite_float(incumbent_probe_rate)
        if inc_rate is None and (isinstance(view, Mapping) or extra_entries):
            _, inc_rate = self._incumbent_probe_summary(
                view, incumbent_digest, extra_entries=extra_entries, task_ids=task_ids
            )
        if inc_rate is None and mode in ("outer", "relay") and policy.min_probe_pass_rate is not None:
            return round(float(policy.min_probe_pass_rate), 4)
        return policy.effective_probe_target(
            incumbent_pass_rate=inc_rate,
            incumbent_episode_pass_rate=inc_rate,
            incumbent_is_naive_template=inc_is_naive,
            candidate_local_score=candidate_local_score,
            mode=mode,
            bootstrap_floor=bootstrap_floor,
        )

    def _measured_incumbent_template_score(
        self,
        view: Mapping[str, Any],
        incumbent: Harness | str,
    ) -> float | None:
        """Measured template-direct score of ``incumbent`` from attribution, bootstrap, smoke, or episodes.

        Returns ``None`` when no template score has been observed (preventing synthetic mock runs without
        template measurements from being misclassified as cold-start naive templates).
        """

        inc_dig = incumbent if isinstance(incumbent, str) else str(getattr(incumbent, "digest", "") or "")
        if not inc_dig:
            return None
        seed_obj = view.get("seed") if isinstance(view.get("seed"), Mapping) else {}
        seed_dig = str(seed_obj.get("digest") or "")
        if seed_dig and inc_dig == seed_dig:
            if getattr(self, "tasks", None):
                baseline = self._gen0_bootstrap_baseline(view)
                if baseline is not None and (tpl_sc := finite_float(baseline.get("inc_tpl_score"))) is not None:
                    return tpl_sc
            for st in reversed(view.get("bootstrap_steps") or ()):
                if isinstance(st, Mapping) and (tpl_sc := finite_float(st.get("inc_tpl_score"))) is not None:
                    return tpl_sc
        for round_ in reversed(view.get("rounds") or ()):
            if not isinstance(round_, Mapping) or not round_.get("finished"):
                continue
            tattr = round_.get("template_attribution")
            arms = (tattr or {}).get("arms") if isinstance(tattr, Mapping) else None
            if isinstance(arms, Mapping):
                for adata in arms.values():
                    if not isinstance(adata, Mapping) or adata.get("harness") != inc_dig:
                        continue
                    tmap = adata.get("tasks")
                    if isinstance(tmap, Mapping):
                        t_vals = [
                            sc
                            for tdata in tmap.values()
                            if isinstance(tdata, Mapping)
                            and isinstance(tdata.get("template"), Mapping)
                            and tdata["template"].get("status") in ("ok", "drift")
                            and (sc := finite_float(tdata["template"].get("score"))) is not None
                        ]
                        if t_vals:
                            return sum(t_vals) / len(t_vals)
            ft_vals = [
                sc
                for ep in (round_.get("episodes") or ())
                if isinstance(ep, Mapping)
                and ep.get("harness") == inc_dig
                and ep.get("fast_track")
                and usable(ep)
                and (sc := finite_float(ep.get("score"))) is not None
            ]
            if ft_vals:
                return sum(ft_vals) / len(ft_vals)
            for cand in round_.get("candidates") or ():
                if not isinstance(cand, Mapping) or cand.get("digest") != inc_dig:
                    continue
                smoke = cand.get("smoke")
                if isinstance(smoke, Mapping):
                    tasks_map = smoke.get("tasks")
                    if isinstance(tasks_map, Mapping):
                        s_vals = [
                            sc
                            for item in tasks_map.values()
                            if isinstance(item, Mapping) and (sc := finite_float(item.get("score"))) is not None
                        ]
                        if s_vals:
                            return sum(s_vals) / len(s_vals)
                    if (sc := finite_float(smoke.get("score"))) is not None:
                        return sc
        return None

    def _drafts_dir(self, run_id: str | None = None) -> Path:
        """Run-scoped quarantined cold-start drafts directory (compatible with evolver.py ``drafts_dir``)."""

        raw_run = str(run_id or getattr(self, "_active_run_id", "") or "").strip()
        safe_run = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_run).strip("_")
        base = self.ledger_path.parent / "drafts"
        return (base / safe_run) if safe_run else base

    def _collect_cold_start_drafts(
        self,
        view: Mapping[str, Any],
        incumbent: Harness,
        *,
        run_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Read run-scoped quarantined non-adoptable ``cold_start_draft`` records for ``incumbent``."""

        eff_run_id = str(run_id or view.get("run_id") or getattr(self, "_active_run_id", "") or "").strip()
        by_id: dict[str, dict[str, Any]] = {}
        for note in view.get("notes") or ():
            if not isinstance(note, Mapping) or note.get("kind") != "cold_start_draft":
                continue
            payload = note.get("cold_start_draft")
            if not isinstance(payload, Mapping):
                continue
            note_run = str(payload.get("run_id") or "").strip()
            if eff_run_id and note_run and note_run != eff_run_id:
                continue
            inc_dig = str(payload.get("incumbent_digest") or "")
            if inc_dig and inc_dig != incumbent.digest:
                continue
            draft_id = str(payload.get("draft_id") or "").strip()
            if not draft_id:
                continue
            by_id[draft_id] = {**dict(payload), "quarantined": True, "adoptable": False}
        drafts_root = self._drafts_dir(eff_run_id or None)
        if drafts_root.is_dir():
            for meta_path in sorted(drafts_root.glob("*/draft.json")):
                try:
                    raw = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not isinstance(raw, Mapping):
                    continue
                raw_run = str(raw.get("run_id") or "").strip()
                if eff_run_id and raw_run != eff_run_id:
                    continue
                inc_dig = str(raw.get("incumbent_digest") or "")
                if inc_dig and inc_dig != incumbent.digest:
                    continue
                draft_id = str(raw.get("draft_id") or meta_path.parent.name).strip()
                if draft_id and draft_id not in by_id:
                    by_id[draft_id] = {**dict(raw), "quarantined": True, "adoptable": False}
        return list(by_id.values())

    def _persist_cold_start_draft(
        self,
        run_id: str,
        generation: int,
        incumbent: Harness,
        draft: Mapping[str, Any],
        *,
        source: str,
        bootstrap_step: int | None = None,
    ) -> dict[str, Any]:
        """Persist one run-scoped quarantined non-adoptable ``cold_start_draft`` on disk and via ``evolver_note``."""

        raw_label = str(draft.get("draft_id") or draft.get("label") or draft.get("name") or f"g{generation}").strip()
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_label).strip("_") or f"g{generation}_draft"
        if not safe_id.startswith(("b", "g", "d")):
            prefix = f"b{bootstrap_step}_" if bootstrap_step is not None else f"g{generation}_"
            safe_id = f"{prefix}{safe_id}"
        draft_dir = self._drafts_dir(run_id) / safe_id
        template_dir = draft_dir / "template"
        existing_tpl_dir = str(draft.get("template_dir") or "").strip()
        harness_obj = draft.get("harness")
        if harness_obj is None and draft.get("digest"):
            with contextlib.suppress(HarnessError):
                harness_obj = resolve(str(draft["digest"]))
        src_tpl: Path | None = None
        if existing_tpl_dir and Path(existing_tpl_dir).is_dir():
            src_tpl = Path(existing_tpl_dir)
        elif harness_obj is not None:
            h_root = getattr(harness_obj, "root", None)
            if isinstance(h_root, Path) and (h_root / "template").is_dir():
                src_tpl = h_root / "template"
        if src_tpl is not None:
            draft_dir.mkdir(parents=True, exist_ok=True)
            if src_tpl.resolve() != template_dir.resolve():
                if template_dir.exists():
                    shutil.rmtree(template_dir, ignore_errors=True)
                shutil.copytree(src_tpl, template_dir)
        elif existing_tpl_dir:
            template_dir = Path(existing_tpl_dir)
        else:
            draft_dir.mkdir(parents=True, exist_ok=True)

        blockers = [str(b) for b in (draft.get("blockers") or ()) if str(b)]
        if not blockers:
            if draft.get("probe_passed") is False or draft.get("probe_feasible") is False:
                blockers.append("probe_gate_below_target")
            if draft.get("diag_passed") is False or draft.get("diag_feasible") is False:
                blockers.append("diagnostic_violation_above_cap")
            for p in draft.get("problems") or ():
                if str(p):
                    blockers.append(str(p))

        prov = _extract_draft_score_provenance(draft, source=source)
        task_diags: dict[str, Any] = {}
        raw_td = draft.get("task_diagnostics")
        if isinstance(raw_td, Mapping):
            for tid_raw, td_val in raw_td.items():
                if isinstance(td_val, Mapping):
                    task_diags[str(tid_raw)] = dict(td_val)
        all_tids = sorted(set(task_diags) | set(prov["local_task_scores"]) | set(prov["outer_task_scores"]))
        for tid in all_tids:
            entry_td = dict(task_diags.get(tid) or {})
            l_sc = prov["local_task_scores"].get(tid)
            o_sc = prov["outer_task_scores"].get(tid)
            if l_sc is not None:
                entry_td["local_smoke_score"] = l_sc
            if o_sc is not None:
                entry_td["outer_score"] = o_sc
                entry_td["outer_stage"] = prov["outer_stage"] or SCORED_STAGE
                entry_td["score"] = o_sc
                entry_td["score_stage"] = prov["outer_stage"] or SCORED_STAGE
            elif l_sc is not None:
                entry_td["score"] = l_sc
                entry_td["score_stage"] = "calibration_uq"
            if tid in prov["local_to_outer_task_gaps"]:
                entry_td["local_to_outer_gap"] = prov["local_to_outer_task_gaps"][tid]
            task_diags[tid] = entry_td

        tpl_dig = str(draft.get("template_digest") or _safe_template_digest(harness_obj) or "")
        record: dict[str, Any] = {
            "run_id": str(run_id),
            "draft_id": safe_id,
            "label": f"draft:{safe_id}",
            "base_ref": f"draft:{safe_id}",
            "generation": int(generation),
            "candidate_name": str(draft.get("candidate_name") or draft.get("name") or safe_id),
            "incumbent_digest": incumbent.digest,
            "template_digest": tpl_dig,
            "digest": str(draft.get("digest") or ""),
            "draft_dir": str(draft_dir),
            "template_dir": str(template_dir),
            "local_score": prov["local_smoke_score"],
            "local_smoke_score": prov["local_smoke_score"],
            "local_task_scores": dict(prov["local_task_scores"]),
            "outer_score": prov["outer_score"],
            "outer_task_scores": dict(prov["outer_task_scores"]),
            "outer_stage": prov["outer_stage"],
            **({"outer_eval_scale": prov["outer_eval_scale"]} if prov["outer_eval_scale"] else {}),
            "local_to_outer_gap": prov["local_to_outer_gap"],
            "local_to_outer_task_gaps": dict(prov["local_to_outer_task_gaps"]),
            **({"score_source": prov["score_source"]} if prov["score_source"] else {}),
            "probe_pass_rate": finite_float(draft.get("probe_pass_rate")),
            "max_diagnostic_violation_rate": finite_float(draft.get("max_diagnostic_violation_rate")),
            "blockers": blockers,
            "task_diagnostics": task_diags,
            "gate_passed_relay": bool(draft.get("gate_passed_relay")),
            "source": source,
            "quarantined": True,
            "adoptable": False,
            "created_at": time.time(),
            **({"bootstrap_step": int(bootstrap_step)} if bootstrap_step is not None else {}),
        }
        with contextlib.suppress(OSError):
            draft_dir.mkdir(parents=True, exist_ok=True)
            (draft_dir / "draft.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        local_txt = (
            f"{record['local_smoke_score']:+.4f}" if record["local_smoke_score"] is not None else "n/a"
        )
        outer_txt = f"{record['outer_score']:+.4f}" if record["outer_score"] is not None else "n/a"
        gap_txt = (
            f", local_to_outer_gap={record['local_to_outer_gap']:+.4f}"
            if record["local_to_outer_gap"] is not None
            else ""
        )
        pr_txt = f"{record['probe_pass_rate']:.1%}" if record["probe_pass_rate"] is not None else "n/a"
        blk_txt = "; ".join(blockers[:4]) if blockers else "not_promoted"
        summary_text = (
            f"Quarantined cold-start draft {record['base_ref']} (source={source}, "
            f"local_smoke(calibration_uq)={local_txt}, outer({record['outer_stage'] or 'none'})={outer_txt}"
            f"{gap_txt}, probe={pr_txt}, blockers={blk_txt}; non-adoptable until repaired via "
            f"reset_candidate(base='{record['base_ref']}'))"
        )
        self._log(run_id, "evolver_note", {
            "generation": int(generation),
            "kind": "cold_start_draft",
            "text": summary_text,
            "quarantined": True,
            "adoptable": False,
            "cold_start_draft": record,
        })
        return record

    @staticmethod
    def _relay_stage_draft_candidates(relay_stages: Sequence[Any]) -> list[dict[str, Any]]:
        """Extract cold-start draft candidate records from completed relay stages with strict stage provenance."""

        draft_candidates: list[dict[str, Any]] = []
        for st in relay_stages:
            if not isinstance(st, Mapping):
                continue
            st_tasks = list(st.get("tasks") or ())
            st_eval_scale = "template_only" if st.get("fast_track") else "agent_episode"
            by_name = {
                str(c.get("name") or ""): c
                for c in (st.get("candidates") or ())
                if isinstance(c, Mapping) and c.get("name")
            }
            for row in st.get("ranking") or ():
                if not isinstance(row, Mapping):
                    continue
                cname = str(row.get("name") or "")
                cmeta = by_name.get(cname, {})
                merged_d: dict[str, Any] = {**dict(cmeta), **dict(row)}
                merged_d["name"] = cname or str(cmeta.get("name") or "")
                merged_d.setdefault("digest", cmeta.get("digest"))
                merged_d.setdefault("source", "relay")
                td_list = row.get("task_deltas") or ()
                if st_tasks:
                    merged_d["coverage_complete"] = len(td_list) >= len(st_tasks)
                outer_tmap: dict[str, float] = {}
                for td in td_list:
                    if (
                        isinstance(td, Mapping)
                        and td.get("task")
                        and (sc := finite_float(td.get("candidate"))) is not None
                    ):
                        outer_tmap[str(td["task"])] = round(float(sc), 6)
                if outer_tmap:
                    merged_d["outer_task_scores"] = outer_tmap
                    merged_d["outer_score"] = round(sum(outer_tmap.values()) / len(outer_tmap), 6)
                    merged_d["outer_stage"] = SCORED_STAGE
                    merged_d["outer_eval_scale"] = st_eval_scale
                if row.get("feasible") is True or (
                    row.get("probe_feasible") is True and row.get("diag_feasible") is True
                ):
                    merged_d["gate_passed_relay"] = True
                draft_candidates.append(merged_d)
        return draft_candidates

    @staticmethod
    def _render_cold_start_draft_note(drafts: Sequence[Mapping[str, Any]]) -> str:
        """Concise markdown brief pointing the evolver at quarantined cold-start drafts via ``draft:<id>``."""

        if not drafts:
            return ""
        lines = [
            "## 隔离冷启动草稿（Quarantined Cold-Start Drafts，不可直接采纳）",
            "- 以下草稿来自前序无采纳轮次（严格隔离、未进入正式对照门禁），可用 "
            "`reset_candidate(name, base=\"draft:<id>\", scope=\"template\")` 接续修复阻塞项，"
            "避免从零重造基础模板（严格区分本地 `calibration_uq` 与隐藏 `model_selection` 评分）：",
        ]
        for item in drafts[-3:]:
            prov = _extract_draft_score_provenance(item)
            base_ref = str(item.get("base_ref") or f"draft:{item.get('draft_id', '')}")
            l_sc = prov["local_smoke_score"]
            o_sc = prov["outer_score"]
            o_stg = prov["outer_stage"] or SCORED_STAGE
            pr = finite_float(item.get("probe_pass_rate"))
            l_txt = f"{l_sc:+.4f}" if l_sc is not None else "n/a"
            o_txt = f"{o_sc:+.4f}" if o_sc is not None else "n/a"
            pr_txt = f"{pr:.1%}" if pr is not None else "n/a"
            blks = ", ".join(str(b) for b in (item.get("blockers") or ())[:3]) or "待修复门禁/复核"
            tag = "（接力门禁已通过）" if item.get("gate_passed_relay") else ""
            gap_parts: list[str] = []
            if prov["local_to_outer_gap"] is not None:
                gap_parts.append(f"gap={prov['local_to_outer_gap']:+.4f}")
            if prov["collapse_tasks"]:
                c_details = ", ".join(
                    f"{tid}: local {prov['local_task_scores'][tid]:+.3f}->{o_stg} {prov['outer_task_scores'][tid]:+.3f}"
                    for tid in prov["collapse_tasks"][:3]
                )
                gap_parts.append(f"ALERT_COLLAPSE({c_details})")
            gap_suffix = f", {'; '.join(gap_parts)}" if gap_parts else ""
            lines.append(
                f"  - `{base_ref}`{tag}: local(calibration_uq)={l_txt}, "
                f"outer({o_stg})={o_txt}{gap_suffix}, probe={pr_txt}, blockers={blks}"
            )
        return "\n".join(lines) + "\n"

    def view(self, run_id: str) -> dict[str, Any]:
        with Ledger(self.ledger_path) as ledger:
            events = ledger.events(run_id)
        return fold(events)

    def _incumbent_template_scores_by_task(
        self,
        view: Mapping[str, Any],
        incumbent: Harness,
    ) -> dict[str, float]:
        """Extract newest-first per-task deterministic ``template_score`` for ``incumbent``."""

        out: dict[str, float] = {}
        target = incumbent.digest
        for round_ in reversed(view.get("rounds") or ()):
            if not isinstance(round_, Mapping) or not round_.get("finished"):
                continue
            tattr = round_.get("template_attribution")
            arms = (tattr or {}).get("arms") if isinstance(tattr, Mapping) else None
            if isinstance(arms, Mapping):
                for adata in arms.values():
                    if not isinstance(adata, Mapping) or adata.get("harness") != target:
                        continue
                    tmap = adata.get("tasks")
                    if isinstance(tmap, Mapping):
                        for tid, tdata in tmap.items():
                            if tid in out or not isinstance(tdata, Mapping):
                                continue
                            tpl = tdata.get("template")
                            if (
                                isinstance(tpl, Mapping)
                                and tpl.get("status") in ("ok", "drift")
                                and (sc := finite_float(tpl.get("score"))) is not None
                            ):
                                out[str(tid)] = float(sc)
            for ep in round_.get("episodes") or ():
                if not isinstance(ep, Mapping) or not ep.get("fast_track"):
                    continue
                if ep.get("harness") != target or not usable(ep):
                    continue
                tid = str(ep.get("task") or "")
                if tid and tid not in out and (sc := finite_float(ep.get("score"))) is not None:
                    out[tid] = float(sc)
        return out

    def _holdout_verify_reserve_seconds(
        self,
        view: Mapping[str, Any] | None = None,
        *,
        assume_two_arms: bool = False,
    ) -> float:
        """Compute wave-max holdout verification reserve seconds before ``deadline_unix``."""

        holdout_tasks = tuple(getattr(getattr(self, "suite", None), "holdout", ()) or ())
        return compute_holdout_verify_reserve_seconds(
            self.config,
            view,
            holdout_task_count=len(holdout_tasks),
            assume_two_arms=assume_two_arms,
        )

    def _hydrate_round_wall_seconds(self, view: Mapping[str, Any]) -> Mapping[str, Any]:
        """Attach persisted active ``wall_seconds`` from ``round_finished`` ledger events onto a shallow view copy."""

        rounds = view.get("rounds")
        run_id = str(view.get("run_id") or getattr(self, "_active_run_id", "") or "").strip()
        if (
            not run_id
            or not isinstance(rounds, Sequence)
            or not rounds
            or not isinstance(self.ledger_path, Path)
            or not self.ledger_path.is_file()
        ):
            return view
        needs_hydration = any(
            isinstance(r, Mapping) and r.get("finished") and r.get("wall_seconds") is None
            for r in rounds
        )
        if not needs_hydration:
            return view
        by_gen: dict[int, float] = {}
        with contextlib.suppress(Exception), Ledger(self.ledger_path) as ledger:
            for ev in ledger.events(run_id, "round_finished"):
                ws = finite_float(ev.body.get("wall_seconds"))
                gen_v = ev.body.get("generation")
                if ws is not None and ws > 0.0 and isinstance(gen_v, int) and not isinstance(gen_v, bool):
                    by_gen[int(gen_v)] = float(ws)
        if not by_gen:
            return view
        hydrated_rounds = []
        for r in rounds:
            if isinstance(r, Mapping) and r.get("finished") and r.get("wall_seconds") is None:
                gen_v = r.get("generation")
                if isinstance(gen_v, int) and not isinstance(gen_v, bool) and int(gen_v) in by_gen:
                    hydrated_rounds.append({**r, "wall_seconds": by_gen[int(gen_v)]})
                    continue
            hydrated_rounds.append(r)
        return {**view, "rounds": hydrated_rounds}

    def _current_outage_seconds(self) -> float:
        """Cumulative outage wait seconds across distinct health tracks watched by this run."""

        seen_health: set[int] = set()
        total = 0.0
        for gate in (getattr(self, "_gates", None) or {}).values():
            health = getattr(gate, "_health", gate)
            hid = id(health)
            if hid in seen_health:
                continue
            seen_health.add(hid)
            total += float(getattr(gate, "total_outage_seconds", 0.0) or 0.0)
        return total

    def _deadline_wind_down_needed(
        self,
        view: Mapping[str, Any],
        generation: int,
    ) -> dict[str, Any] | None:
        """Check whether host ``deadline_unix`` leaves insufficient time for an upcoming round plus holdout reserve."""

        deadline = getattr(self.config, "deadline_unix", None)
        if deadline is None:
            return None
        view = self._hydrate_round_wall_seconds(view)
        now = time.time()
        remaining = float(deadline) - now
        reserve = self._holdout_verify_reserve_seconds(view, assume_two_arms=(generation >= 1))
        ft_expected = self._fast_track_regime(generation, dict(view)) if generation > 0 else False
        est_round = estimate_upcoming_round_seconds(
            view,
            self.config,
            generation=generation,
            fast_track_expected=ft_expected,
            n_tasks=len(self.tasks),
        )
        est_ft_round = (
            est_round
            if ft_expected
            else estimate_upcoming_round_seconds(
                view,
                self.config,
                generation=generation,
                fast_track_expected=True,
                n_tasks=len(self.tasks),
            )
        )
        est_agent_round = (
            est_round
            if not ft_expected
            else estimate_upcoming_round_seconds(
                view,
                self.config,
                generation=generation,
                fast_track_expected=False,
                n_tasks=len(self.tasks),
            )
        )
        # If fast-track was disabled SOLELY by an optional periodic VOI re-probe while VOI is saturated
        # and remaining time fits a fast-track round + holdout reserve (but not a full agent round),
        # defer the re-probe and continue in fast-track instead of terminating hours early!
        if (
            generation > 0
            and not ft_expected
            and self.config.auto_fast_track
            and not self.config.template_fast_track
            and remaining >= (est_ft_round + reserve)
            and remaining < (est_agent_round + reserve)
        ):
            reprobe_only_ft, _ = self._auto_fast_track_state(
                view,
                require_voi_evidence=(generation >= self.config.generations),
                ignore_reprobe_due=True,
            )
            if reprobe_only_ft:
                self._defer_voi_reprobe_for_gen = int(generation)
                return None
        finished = [
            int(r.get("generation") or 0)
            for r in (view.get("rounds") or ())
            if isinstance(r, Mapping) and r.get("finished")
        ]
        should_stop = (
            remaining < (est_round + reserve)
            if (generation >= 1 or bool(finished))
            else remaining <= 0.0
        )
        if not should_stop:
            return None
        return {
            "ended_early": True,
            "reason": "wall_clock_deadline",
            "deadline_unix": round(float(deadline), 3),
            "remaining_seconds": round(remaining, 1),
            "estimated_round_seconds": round(est_round, 1),
            "estimated_round_mode": "fast_track" if ft_expected else "agent",
            "estimated_ft_round_seconds": round(est_ft_round, 1),
            "estimated_agent_round_seconds": round(est_agent_round, 1),
            "holdout_verify_reserve_seconds": round(reserve, 1),
            "planned_generations": self.config.generations,
            "last_generation": max(finished) if finished else -1,
            "skipped_generation": int(generation),
        }

    def _maybe_auto_verify_holdout(
        self,
        run_id: str,
        result: dict[str, Any],
        *,
        stop: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Trigger ``verify_holdout`` automatically on finish when ``auto_verify_on_finish=True``.

        Ignores ``deadline_unix`` proximity (honors explicit user ``stop`` / ``cancel`` only) and runs
        strictly after ``status == "finished"`` is committed so holdout results never leak into evolution.
        """

        if not bool(getattr(self.config, "auto_verify_on_finish", False)):
            return result
        if not getattr(getattr(self, "suite", None), "holdout", ()):
            return result
        if self.cancel.is_set() or (stop is not None and stop()):
            return result
        try:
            view = self.view(run_id)
        except Exception as exc:
            err_type = type(exc).__name__
            err_msg = str(exc)
            err_text = f"verification failed: {err_type}: {err_msg}"
            with contextlib.suppress(Exception), Ledger(self.ledger_path) as ledger:
                ledger.append(
                    run_id,
                    "verify_failed",
                    {
                        "kind": "holdout",
                        "stage": None,
                        "error_type": err_type,
                        "message": err_msg[:1000],
                        "error": err_text[:1000],
                    },
                )
            return {
                **result,
                "holdout_verified": False,
                "holdout_verification_error": f"{err_type}: {err_msg}"[:1000],
            }
        if view.get("status") != "finished":
            return result
        final_dig = str(view.get("incumbent") or result.get("final") or "").strip()
        seed_obj = view.get("seed") if isinstance(view.get("seed"), Mapping) else {}
        seed_dig = str(seed_obj.get("digest") or "")
        ver_obj = view.get("verification") if isinstance(view.get("verification"), Mapping) else {}
        held = ver_obj.get("holdout")
        if isinstance(held, Mapping) and held.get("complete") is not False:
            held_versions = held.get("versions") if isinstance(held.get("versions"), Mapping) else {}
            target_label = "final" if (final_dig and final_dig != seed_dig) else "seed"
            target_ver = held_versions.get(target_label)
            verified_dig = str(target_ver.get("digest") or "") if isinstance(target_ver, Mapping) else ""
            if held_versions and final_dig and verified_dig == final_dig:
                return {**result, "holdout_verified": True, "holdout_verification_reused": True}
        from .verify import verify_holdout

        vh_kwargs: dict[str, Any] = {
            "concurrency": self.config.concurrency,
            "cancel": self.cancel,
        }
        if final_dig and seed_dig and final_dig == seed_dig:
            with contextlib.suppress(TypeError, ValueError):
                target_fn = (
                    verify_holdout.side_effect
                    if callable(getattr(verify_holdout, "side_effect", None))
                    else verify_holdout
                )
                vh_params = inspect.signature(target_fn).parameters
                if "settle_no_change" in vh_params:
                    vh_kwargs["settle_no_change"] = True

        try:
            verified = verify_holdout(
                self.ledger_path,
                run_id,
                **vh_kwargs,
            )
        except (Cancelled, KeyboardInterrupt):
            raise
        except Exception as exc:
            err_type = type(exc).__name__
            err_msg = str(exc)
            err_text = f"verification failed: {err_type}: {err_msg}"
            with contextlib.suppress(Exception), Ledger(self.ledger_path) as ledger:
                ledger.append(
                    run_id,
                    "verify_failed",
                    {
                        "kind": "holdout",
                        "stage": None,
                        "error_type": err_type,
                        "message": err_msg[:1000],
                        "error": err_text[:1000],
                    },
                )
            return {
                **result,
                "holdout_verified": False,
                "holdout_verification_error": f"{err_type}: {err_msg}"[:1000],
            }
        self._notify("holdout_verified", verified)
        return {**result, "holdout_verified": True, "holdout_verification": verified}

    def _open_benches(self) -> None:
        """Open every training bench in this thread and fill the caches episodes read concurrently."""

        for task in self.tasks:
            if task.id not in self.benches:
                bench = Bench.open(task)
                for stage in (LOCAL_STAGE, SCORED_STAGE):
                    bench.stage(stage)
                    reference_scores(bench, stage)
                calibration_pre_stage(bench)
                self.benches[task.id] = bench

    def _evaluation(self, entry: dict[str, Any]) -> Evaluation:
        ep_key = entry.get("episode") or source_incumbent_episode_id(entry)
        if not ep_key:
            ep_key = f"anon:{entry.get('task')}:{entry.get('predictions_digest') or entry.get('predictions')}"
        if ep_key not in self._evaluations:
            bench = self.benches[entry["task"]]
            self._evaluations[ep_key] = load_predictions(
                Path(entry["predictions"]), bench, bench.stage(SCORED_STAGE), expect=entry.get("predictions_digest"))
        return self._evaluations[ep_key]

    def _model_tools_enabled(self) -> bool:
        return bool(getattr(self.config, "model_tools_enabled", False))

    def _judge_protocol(self) -> str:
        return judge_protocol_for(self._model_tools_enabled())

    def _model_tools_digest(self) -> str:
        return model_tools_digest(self.config) if self._model_tools_enabled() else ""

    def _ensure_model_context(self, run_id: str = "", generation: int | None = None) -> ModelToolsContext | None:
        if not self._model_tools_enabled():
            return None
        rid = run_id or self._active_run_id
        with self._cache_lock:
            if self._run_model_context is None:
                train_ids = tuple(t.id for t in self.tasks)
                holdout_ids = tuple(t.id for t in self.suite.tasks("holdout")) if hasattr(self.suite, "tasks") else ()
                self._run_model_context = ModelToolsContext.from_config(
                    self.config,
                    run_id=rid,
                    generation=int(generation or 0),
                    allowed_train_tasks=train_ids,
                    forbidden_tasks=holdout_ids,
                )
            else:
                if rid and not self._run_model_context.run_id:
                    self._run_model_context.run_id = rid
                if generation is not None and int(generation) > self._run_model_context.generation:
                    self._run_model_context.reset_generation(int(generation))
            return self._run_model_context

    def _release_model_context(self, *, last_active_run: bool) -> None:
        with self._cache_lock:
            ctx = self._run_model_context
            self._run_model_context = None
        broker = getattr(ctx, "broker", None) if ctx is not None else None
        if ctx is not None:
            with contextlib.suppress(Exception):
                ctx.release_http_session()
        if last_active_run:
            # Only shut down the shared resident worker when no other active run or live HTTP session uses it.
            other_http = (
                (bool(getattr(broker, "_http_sessions", None)) if broker is not None else False)
                or has_active_model_broker_sessions()
            )
            if not other_http:
                with contextlib.suppress(Exception):
                    shutdown_model_broker()

    # ---- the run ----------------------------------------------------------------------------------------------

    def start(self, *, label: str = "", run_id: str | None = None) -> str:
        from ..task.isolation import check_suite_physical_isolation, uses_strict_physical_isolation

        suite_obj = getattr(self, "suite", None)
        suite_train = tuple(getattr(suite_obj, "train", ()) or ())
        suite_holdout = tuple(getattr(suite_obj, "holdout", ()) or ())
        if uses_strict_physical_isolation((*suite_train, *suite_holdout)):
            iso_violations = check_suite_physical_isolation(
                suite_train, suite_holdout, suite_id=str(getattr(suite_obj, "id", ""))
            )
            if iso_violations:
                raise ValueError("suite physical isolation violated: " + "; ".join(iso_violations))
        _preflight_model_tools(self.config)
        run_id = run_id or f"evo:{uuid.uuid4().hex[:12]}"
        origin: dict[str, Any] = {}
        if self.config.harness == LATEST:
            with Ledger(self.ledger_path) as ledger:
                found = latest_version(ledger, self.suite.train, method_research=self.config.method_research,
                                       method_registry_digest=self.method_registry.identity()
                                       if self.method_registry is not None else None,
                                       model_tools_enabled=self._model_tools_enabled())
            seed, origin = (found[0], {"requested": LATEST, "from_run": found[1]}) if found else (
                resolve("seed"), {"requested": LATEST, "from_run": None})
        else:
            seed = resolve(self.config.harness)
            seed_root = getattr(seed, "root", None)
            if (
                not self._model_tools_enabled()
                and isinstance(seed_root, Path)
                and scan_harness_model_tools(seed_root).get("uses_model_tools")
            ):
                raise ValueError(
                    f"harness {seed.digest[:12]} requires Mode B model tools "
                    "(ecogym_models / template/model_tools.json), which are disabled in Mode A "
                    "(model_tools_enabled=False)"
                )
        probed_refs = (
            self.config.model or seed.agent.model,
            self.config.evolver_model,
            *self.config.evolver_models,
        )
        for ref in dict.fromkeys(r for r in probed_refs if r):
            providers.check(ref)  # route, model and key: refuse a run whose agents could not get a reply
            providers.probe(ref)  # and one tiny request: settings may list a model the key cannot use
        runtime_hw = detect_runtime_hardware(self.config.model_device)
        hw_conc_report = (
            dict(self._hardware_concurrency_report)
            if isinstance(self._hardware_concurrency_report, Mapping)
            else recommend_hardware_concurrency(
                self.config.concurrency,
                runtime_hw,
                model_tools_enabled=self._model_tools_enabled(),
            )
        )
        self._log(run_id, "evolve_started", {
            "label": label, "config": self.config.to_dict(), "ecogym": __version__,
            # the process that runs it, from the start: one that dies before its first round (opening the benches
            # takes a while) reads as stale and is resumed by the service, instead of looking ownerless forever
            "owner": owner(),
            "hardware": runtime_hw,
            "hardware_concurrency": hw_conc_report,
            "auto_rollover": bool(self.config.auto_rollover),
            "rollover_session_hours": float(self.config.rollover_session_hours),
            "max_rollovers": int(self.config.max_rollovers),
            "parent_run_id": self.config.parent_run_id,
            "rollover_index": int(self.config.rollover_index),
            **({"method_registry_digest": self.method_registry.identity()} if self.method_registry is not None else {}),
            "suite": {"id": self.suite.id, "title": self.suite.title, "digest": self.suite.digest,
                      "train": list(self.suite.train), "holdout_tasks": len(self.suite.holdout)},
            "gates": asdict(self.suite.gates),
            "seed": {"digest": seed.digest, "name": seed.name, "summary": seed.summary,
                     "behavior": behavior_digest(seed), **origin},
        })
        return run_id

    def run(self, run_id: str, *, stop: Callable[[], bool] | None = None) -> dict[str, Any]:
        """Run, or continue, every remaining round; ``stop`` is polled between rounds."""

        global _ACTIVE_MODEL_RUNS
        started = time.monotonic()
        judge_limit = self.config.concurrency
        with contextlib.suppress(Exception):
            hw_rec_run = recommend_hardware_concurrency(
                self.config.concurrency,
                detect_runtime_hardware(self.config.model_device),
                model_tools_enabled=self._model_tools_enabled(),
            )
            if not hw_rec_run.get("forced") and hw_rec_run.get("recommended_max_judges") is not None:
                judge_limit = min(judge_limit, int(hw_rec_run["recommended_max_judges"]))
        configure_judge_limit(judge_limit)
        if self.config.concurrency >= 2:
            for thread_var in _HIGH_CONCURRENCY_THREAD_VARS:
                os.environ.setdefault(thread_var, "1")
        final_result: dict[str, Any] | None = None
        with writer_lease(self.ledger_path, run_id) as lease:
            lease_lock = getattr(self, "_lease_lock", None)
            with lease_lock if lease_lock is not None else contextlib.nullcontext():
                self._writer_lease = lease
            self._active_run_id = run_id
            tracked_model_run = False
            if self._model_tools_enabled():
                with _MODEL_BROKER_REF_LOCK:
                    _ACTIVE_MODEL_RUNS += 1
                    tracked_model_run = True
                self._ensure_model_context(run_id, generation=0)
            try:
                try:
                    with clock.awake():  # judging and the gaps between sessions too, not only the agents
                        result = self._rounds(run_id, stop)
                    if result is not None:
                        final_result = dict(result)
                except (RunStopped, Cancelled, KeyboardInterrupt) as error:
                    # asked to stop (Ctrl-C included): resumable
                    self.cancel.set()
                    self._log(run_id, "evolve_failed", {"error": str(error) or "interrupted (Ctrl-C)", "stopped": True,
                                                        "reason": self.stop_reason or "user"})
                    raise
                except ServiceDown as error:  # the model service stayed down: resumable, by the service once it answers
                    self.cancel.set()
                    is_quota = bool(getattr(error, "quota_exhausted", False)) or is_quota_exhausted_error(
                        None, str(error)
                    )
                    self._log(run_id, "evolve_failed", {
                        "error": f"ServiceDown: {error}"[:2000],
                        "reason": "service_down" if error.outage else None,
                        **({"quota_exhausted": True} if is_quota else {}),
                    })
                    raise
                except BaseException as error:
                    self.cancel.set()
                    self._log(run_id, "evolve_failed", {"error": f"{type(error).__name__}: {error}"[:2000]})
                    raise
                if final_result is None:
                    with Ledger(self.ledger_path) as ledger:
                        events = ledger.events(run_id)
                        view = fold(events)
                        spent = spent_by(ledger, view)
                    durations = run_durations(view, events, current_seconds=round(time.monotonic() - started, 1))
                    finished_gens = [
                        int(r.get("generation") or 0)
                        for r in (view.get("rounds") or ())
                        if isinstance(r, Mapping) and r.get("finished")
                    ]
                    rollover_meta = {
                        "planned_generations": int(self.config.generations),
                        "last_generation": max(finished_gens) if finished_gens else -1,
                        "auto_rollover": bool(self.config.auto_rollover),
                        "rollover_session_hours": float(self.config.rollover_session_hours),
                        "max_rollovers": int(self.config.max_rollovers),
                        "parent_run_id": self.config.parent_run_id,
                        "rollover_index": int(self.config.rollover_index),
                    }
                    early_meta = (
                        getattr(self, "_deadline_wind_down", None)
                        or getattr(self, "_early_exit_meta", None)
                        or {}
                    )
                    final_result = {**result_of(view, spent), **durations, **rollover_meta, **early_meta}
                    self._log(run_id, "evolve_finished", final_result)
            finally:
                lease_lock = getattr(self, "_lease_lock", None)
                with lease_lock if lease_lock is not None else contextlib.nullcontext():
                    if getattr(self, "_writer_lease", None) is lease:
                        self._writer_lease = None
                if tracked_model_run:
                    with _MODEL_BROKER_REF_LOCK:
                        _ACTIVE_MODEL_RUNS = max(0, _ACTIVE_MODEL_RUNS - 1)
                        is_last = _ACTIVE_MODEL_RUNS == 0
                    self._release_model_context(last_active_run=is_last)
        return self._maybe_auto_verify_holdout(run_id, final_result, stop=stop)

    def _rounds(self, run_id: str, stop: Callable[[], bool] | None) -> dict[str, Any] | None:
        """Every remaining round; the recorded result when the run had already finished, else None."""

        self._open_benches()
        prev_stop = getattr(self, "_active_stop", None)
        self._active_stop = stop
        self._deadline_wind_down: dict[str, Any] | None = None
        self._early_exit_meta: dict[str, Any] | None = None
        resumed = True
        try:
            while True:
                view = self.view(run_id)
                if view["status"] == "finished":
                    return view["result"]
                if view["suite"]["digest"] != self.suite.digest:
                    raise ValueError("the suite differs from the one this run started with")
                if (self.method_registry is not None
                        and view.get("method_registry_digest") != self.method_registry.identity()):
                    raise ValueError("the approved method registry differs from the one this run started with")
                if resumed:  # checks an interruption cut short, or that failed, are tried again once per resume
                    resumed = False
                    from .verify import unchecked

                    self._check_adoptions(run_id, unchecked(view))
                self._watch(run_id, view)
                state = self.state(view)
                if state.generation > self.config.generations:
                    return None
                if state.generation >= 1:
                    streak, blocker_family = _consecutive_no_candidates_blocker_streak(view)
                    if streak >= CONSECUTIVE_NO_CANDIDATES_CIRCUIT_BREAKER:
                        done_gens = [
                            int(r.get("generation") or 0)
                            for r in (view.get("rounds") or ())
                            if isinstance(r, Mapping) and r.get("finished")
                        ]
                        self._early_exit_meta = {
                            "ended_early": True,
                            "reason": "consecutive_no_candidates_circuit_breaker",
                            "consecutive_no_candidates": int(streak),
                            "blocker_family": blocker_family,
                            "planned_generations": int(self.config.generations),
                            "last_generation": max(done_gens) if done_gens else -1,
                            "skipped_generation": int(state.generation),
                        }
                        return None
                if stop is not None and stop():
                    raise RunStopped(f"stopped before round {state.generation}")
                wind_down = self._deadline_wind_down_needed(view, state.generation)
                if wind_down is not None:
                    self._deadline_wind_down = wind_down
                    return None
                def _run_round_with_deadline_guard(
                    cur_v: dict[str, Any],
                    cur_s: State,
                    *,
                    graduated_candidate: dict[str, Any] | None = None,
                ) -> bool:
                    """Run one round; True if mid-round relay checkpoint triggered wall_clock_deadline."""

                    try:
                        if graduated_candidate is not None:
                            self._round(run_id, cur_v, cur_s, graduated_candidate=graduated_candidate)
                        else:
                            self._round(run_id, cur_v, cur_s)
                    except _DeadlineWindDown as wd_exc:
                        # Convert mid-round relay deadline exit into a clean wall_clock_deadline finish
                        # (preserving the last adopted incumbent and allowing auto_verify + auto_rollover).
                        self.stop_reason = None
                        cur_view = self.view(run_id)
                        done_gens = [
                            int(r.get("generation") or 0)
                            for r in (cur_view.get("rounds") or ())
                            if isinstance(r, Mapping) and r.get("finished")
                        ]
                        self._deadline_wind_down = {
                            "ended_early": True,
                            "reason": "wall_clock_deadline",
                            "wind_down_origin": "deadline_relay_checkpoint",
                            "checkpointed_generation": int(wd_exc.generation),
                            "checkpointed_relay_stage": int(wd_exc.stage),
                            "total_relay_stages": int(wd_exc.total_stages),
                            "deadline_unix": (
                                round(float(self.config.deadline_unix), 3)
                                if self.config.deadline_unix is not None
                                else None
                            ),
                            "remaining_seconds": round(float(wd_exc.remaining_seconds), 1),
                            "estimated_next_stage_seconds": round(float(wd_exc.next_stage_est), 1),
                            "holdout_verify_reserve_seconds": round(float(wd_exc.reserve_seconds), 1),
                            "planned_generations": int(self.config.generations),
                            "last_generation": max(done_gens) if done_gens else -1,
                            "skipped_generation": int(wd_exc.generation),
                        }
                        return True
                    return False

                if state.generation == 1:
                    if self._should_run_bootstrap(view, state):
                        grad_cand = self._run_bootstrap(run_id, view, state, stop=stop)
                        view = self.view(run_id)
                        state = self.state(view)
                        if stop is not None and stop():
                            raise RunStopped(f"stopped before round {state.generation}")
                        wind_down_post_boot = self._deadline_wind_down_needed(view, state.generation)
                        if wind_down_post_boot is not None:
                            self._deadline_wind_down = wind_down_post_boot
                            return None
                        if grad_cand is not None:
                            if _run_round_with_deadline_guard(view, state, graduated_candidate=grad_cand):
                                return None
                            continue
                    else:
                        pending_grad = self._pending_graduated_candidate(view, state)
                        if pending_grad is not None:
                            if _run_round_with_deadline_guard(view, state, graduated_candidate=pending_grad):
                                return None
                            continue
                if _run_round_with_deadline_guard(view, state):
                    return None
        finally:
            self._active_stop = prev_stop

    def _watch(self, run_id: str, view: dict[str, Any]) -> None:
        """A gate for each model the run uses: its agents' (pinned, or the current incumbent's) and the evolver's.
        Sessions on another model (a candidate that names its own) retry as before, without waiting."""

        active_harness = view.get("incumbent") or view["seed"]["digest"]
        for key in run_models(self.config, active_harness):
            if key not in self._gates:
                self._gates[key] = ServiceGate(key, self.config.outage_minutes * 60,
                                               lambda kind, body: self._log(run_id, kind, body))

    def _gate(self, ref: str | None) -> ServiceGate | None:
        key = model_key(ref)
        return self._gates.get(key) if key else None

    def state(self, view: dict[str, Any]) -> State:
        finished = [round_ for round_ in view["rounds"] if round_["finished"]]
        generation = finished[-1]["generation"] + 1 if finished else 0
        incumbent = finished[-1]["incumbent_after"] if finished else view["seed"]["digest"]
        tried = {view["seed"].get("behavior") or view["seed"]["digest"]}
        for round_ in finished:
            for candidate in round_["candidates"]:
                decision = candidate.get("decision")
                if decision and not candidate.get("missing") and not decision["reason"].startswith("missing_tasks"):
                    tried.add(candidate.get("behavior") or candidate["digest"])
        frontier = tuple(extract_frontier(view, beam_width=self.config.beam_width))
        return State(generation, incumbent, tried, frontier)

    @staticmethod
    def _harness_uses_model_tools(harness: Harness | None) -> bool:
        """True when ``harness`` declares ``template/model_tools.json`` or imports ``ecogym_models``."""

        if harness is None:
            return False
        root = getattr(harness, "root", None)
        if not isinstance(root, Path) or not root.is_dir():
            return False
        if (root / "template" / "model_tools.json").is_file():
            return True
        try:
            info = scan_harness_model_tools(root)
        except Exception:
            return False
        return bool(info.get("uses_model_tools") or info.get("has_manifest"))

    def _measurement_config(self, *, include_model_runtime: bool) -> dict[str, Any]:
        """Extract only episode-execution and judge-scoring config fields for semantic measurement identity."""

        cfg = self.config
        out: dict[str, Any] = {
            "suite": cfg.suite,
            "minutes": cfg.minutes,
            "tokens": cfg.tokens,
            "model": cfg.model,
            "episode_reasoning_effort": cfg.episode_reasoning_effort,
            "limits": asdict(cfg.limits),
            "local_selection": cfg.local_selection,
        }
        if include_model_runtime:
            out.update({
                "model_tools_enabled": cfg.model_tools_enabled,
                "model_acquire_enabled": cfg.model_acquire_enabled,
                "model_pretrained_enabled": cfg.model_pretrained_enabled,
                "model_training_enabled": cfg.model_training_enabled,
                "enabled_models": list(cfg.enabled_models),
                "model_device": cfg.model_device,
                "model_train_seconds": cfg.model_train_seconds,
                "model_max_trains_per_gen": cfg.model_max_trains_per_gen,
            })
        return out

    def _measurement_payload(self, *, include_model_runtime: bool) -> dict[str, Any]:
        """Build the canonical semantic episode/judge measurement payload (free of mtimes & orchestration files)."""

        package = Path(__file__).resolve().parents[1]
        sources = measured_sources(package)
        runtime = discover_runtime()
        interpreters: dict[str, Any] = {}
        for role, executable in (("python", runtime.python), ("dsh", runtime.dsh)):
            if executable is not None:
                with contextlib.suppress(OSError):
                    interpreters[role] = _executable_semantic_identity(executable, role=role)
        libraries = sorted(str(path.relative_to(root)) for root in runtime.python_roots
                           for path in root.glob("lib/python*/site-packages/*.dist-info"))
        payload: dict[str, Any] = {
            "schema": "ecogym.measurement/2",
            "config": self._measurement_config(include_model_runtime=include_model_runtime),
            "suite": self.suite.digest,
            "judge_protocol": self._judge_protocol(),
            "bench": {task.id: self.benches[task.id].identity for task in self.tasks},
            "sources": {
                (str(path.relative_to(package)) if path.is_relative_to(package) else str(path)): (
                    hashlib.sha256(path.read_bytes()).hexdigest()
                )
                for path in sources
            },
            "interpreters": interpreters,
            "libraries": libraries,
        }
        if include_model_runtime:
            model_py = getattr(runtime, "model_python", None) or resolve_model_python()
            model_py_info: dict[str, Any] | None = None
            if model_py is not None:
                with contextlib.suppress(OSError):
                    model_py_info = _executable_semantic_identity(Path(model_py), role="model_python")
            model_roots = tuple(getattr(runtime, "model_python_roots", ()) or ())
            if not model_roots and model_py is not None:
                with contextlib.suppress(OSError):
                    model_roots = (Path(model_py).resolve().parent.parent,)
            # Hash model_python semantic version/ABI + strictly core base ABI packages (numpy/scipy/torch/scikit-learn
            # + CUDA ABI prefixes) only, never optional/transitive packages or filesystem mtimes.
            acquired_pkgs: set[str] = set()
            with contextlib.suppress(Exception):
                for rec in AcquiredResourceRegistry().list_packages():
                    raw_n = str(rec.get("name") or "").strip()
                    if raw_n:
                        acquired_pkgs.add(re.sub(r"[-_.]+", "-", raw_n).lower())
            non_core_acquired = acquired_pkgs - _MODEL_CORE_RUNTIME_PACKAGES
            model_libraries = sorted(
                str(path.relative_to(root))
                for root in model_roots
                for path in root.glob("lib/python*/site-packages/*.dist-info")
                if _is_core_model_library(path) and _dist_info_pkg_name(path) not in non_core_acquired
            )
            payload["model_python"] = model_py_info
            payload["model_libraries"] = model_libraries
        return payload

    def _orchestration_digest(self) -> str:
        """Audit digest of outer-loop orchestration code & full config (decoupled from episode measurement)."""

        package = Path(__file__).resolve().parents[1]
        sources = orchestration_sources(package)
        reg = getattr(self, "method_registry", None)
        registry_identity = reg.identity() if reg is not None else None
        return digest({
            "schema": "ecogym.orchestration-digest/1",
            "version": __version__,
            "config": self.config.to_dict(),
            "method_registry": registry_identity,
            "sources": {
                (str(path.relative_to(package)) if path.is_relative_to(package) else str(path)): (
                    hashlib.sha256(path.read_bytes()).hexdigest()
                )
                for path in sources
            },
        })

    def _measurement(self, harness: Harness | None = None) -> str:
        """Identity of the inputs and local software allowed to fill the same round plan.

        Harnesses that do not use Mode B model tools (no ``template/model_tools.json`` and no
        ``ecogym_models`` imports, e.g. ``seed``) are exempt from ``model_python``/``model_libraries``
        invalidation when ``harness`` is supplied (or via ``base_measurement`` plan matching).
        """

        include_model = self._model_tools_enabled() and (
            harness is None or self._harness_uses_model_tools(harness)
        )
        return digest(self._measurement_payload(include_model_runtime=include_model))

    def _base_measurement(self) -> str | None:
        """Mode-B-runtime-independent measurement digest for exempting non-model-tools harnesses (e.g. ``seed``)."""

        if not self._model_tools_enabled():
            return None
        try:
            return digest(self._measurement_payload(include_model_runtime=False))
        except Exception:
            return None

    def _plan_measurement_matches(
        self,
        plan_like: Mapping[str, Any] | None,
        *,
        measurement: str,
        harness: Harness | None = None,
        base_measurement: str | None = None,
    ) -> bool:
        """True when ``plan_like`` shares the same measurement (or same ``base_measurement`` for a harness that
        does not use Mode B model tools, preventing ``MODEL_VENV`` changes from discarding ``seed`` baselines)."""

        if not isinstance(plan_like, Mapping):
            return False
        plan_meas = plan_like.get("measurement")
        if not plan_meas:
            return False
        if plan_meas == measurement:
            return True
        if self._model_tools_enabled() and harness is not None and not self._harness_uses_model_tools(harness):
            plan_base = plan_like.get("base_measurement")
            if plan_base:
                cur_base = base_measurement if base_measurement is not None else self._base_measurement()
                if cur_base and plan_base == cur_base:
                    return True
        return False

    def _prior_run_incumbent_ft_provenance(self, view: Mapping[str, Any]) -> bool:
        """True when the current incumbent on a warm-start rollover / prior-run continuation already operated
        or was adopted in fast-track mode on its parent/prior run on the same suite."""

        use_prior = bool(getattr(self.config, "use_prior_runs", False))
        parent_rid = str(
            view.get("parent_run_id") or getattr(self.config, "parent_run_id", None) or ""
        ).strip()
        rollover_idx = int(view.get("rollover_index") or getattr(self.config, "rollover_index", 0) or 0)
        seed_obj = view.get("seed") if isinstance(view.get("seed"), Mapping) else {}
        seed_from_run = str(seed_obj.get("from_run") or "").strip()
        if not (use_prior or parent_rid or rollover_idx > 0 or seed_from_run):
            return False
        incumbent_dig = str(view.get("incumbent") or "").strip()
        seed_dig = str(seed_obj.get("digest") or "").strip()
        if not incumbent_dig or (seed_dig and incumbent_dig != seed_dig):
            return False
        ledger_path = getattr(self, "ledger_path", None)
        if not isinstance(ledger_path, Path) or not ledger_path.is_file():
            return False
        run_id = str(view.get("run_id") or "")
        suite_obj = view.get("suite") if isinstance(view.get("suite"), Mapping) else {}
        suite_id = str(suite_obj.get("id") or getattr(self.config, "suite", "") or "").strip()
        candidate_rids: list[str] = []
        seen: set[str] = {run_id} if run_id else set()
        try:
            with Ledger(ledger_path) as ledger:
                cur_pid = parent_rid or seed_from_run
                for _ in range(8):
                    if not cur_pid or cur_pid in seen:
                        break
                    seen.add(cur_pid)
                    candidate_rids.append(cur_pid)
                    evs = ledger.events(cur_pid)
                    if not evs or evs[0].kind != "evolve_started":
                        break
                    pv = fold(evs)
                    nxt = str(pv.get("parent_run_id") or (pv.get("seed") or {}).get("from_run") or "").strip()
                    cur_pid = nxt
                if use_prior:
                    for rid in reversed(ledger.runs(first="evolve_started")):
                        if rid not in seen:
                            seen.add(rid)
                            candidate_rids.append(rid)
                if not candidate_rids:
                    return False
                events_map = ledger.events_by_runs(candidate_rids)
        except Exception:
            return False
        for anc_rid in candidate_rids:
            ev_list = events_map.get(anc_rid) or ()
            if not ev_list:
                continue
            try:
                pview = fold(ev_list)
            except Exception:
                continue
            p_suite_obj = pview.get("suite") if isinstance(pview.get("suite"), Mapping) else {}
            p_cfg = pview.get("config") if isinstance(pview.get("config"), Mapping) else {}
            p_suite_id = str(p_suite_obj.get("id") or p_cfg.get("suite") or "").strip()
            if suite_id and p_suite_id and p_suite_id != suite_id:
                continue
            for rd in reversed(pview.get("rounds") or ()):
                if not isinstance(rd, Mapping) or not rd.get("finished"):
                    continue
                if int(rd.get("generation") or 0) <= 0:
                    continue
                rd_inc_after = str(rd.get("incumbent_after") or rd.get("incumbent") or "")
                rd_inc_before = str(rd.get("incumbent") or "")
                if incumbent_dig not in (rd_inc_after, rd_inc_before):
                    continue
                plan_ft = bool((rd.get("plan") or {}).get("fast_track"))
                if plan_ft or round_eval_scale(rd) == EVAL_SCALE_TEMPLATE:
                    return True
        return False

    def _auto_fast_track_state(
        self,
        view: Mapping[str, Any],
        *,
        require_voi_evidence: bool = False,
        ignore_reprobe_due: bool = False,
    ) -> tuple[bool, str]:
        gates = getattr(getattr(self, "suite", None), "gates", None)
        raw_md = getattr(gates, "min_delta", None)
        min_delta = (
            float(raw_md)
            if isinstance(raw_md, (int, float))
            and not isinstance(raw_md, bool)
            and math.isfinite(float(raw_md))
            and float(raw_md) > 0.0
            else AUTO_FAST_TRACK_DEFAULT_MIN_DELTA
        )
        raw_cap = getattr(gates, "task_cap", None)
        task_cap = (
            float(raw_cap)
            if isinstance(raw_cap, (int, float))
            and not isinstance(raw_cap, bool)
            and math.isfinite(float(raw_cap))
            and float(raw_cap) > 0.0
            else None
        )
        raw_req_probes = getattr(gates, "require_probes", None)
        req_probes = bool(raw_req_probes) if isinstance(raw_req_probes, bool) else None
        raw_min_pr = getattr(gates, "min_probe_pass_rate", None)
        min_probe_rate = (
            float(raw_min_pr)
            if isinstance(raw_min_pr, (int, float))
            and not isinstance(raw_min_pr, bool)
            and math.isfinite(float(raw_min_pr))
            else None
        )
        prior_ft_prov = self._prior_run_incumbent_ft_provenance(view)
        n_suite_tasks = len(getattr(self, "tasks", ()) or ())
        if n_suite_tasks <= 0:
            suite_train = (view.get("suite") or {}).get("train") if isinstance(view.get("suite"), Mapping) else None
            if isinstance(suite_train, Sequence) and not isinstance(suite_train, (str, bytes)):
                n_suite_tasks = len(suite_train)
        eff_min_episodes = min(8, max(2, n_suite_tasks)) if (prior_ft_prov and n_suite_tasks >= 2) else 8
        return _auto_fast_track_status(
            view,
            min_episodes=eff_min_episodes,
            max_episode_seconds=self.config.minutes * 60.0,
            min_delta=min_delta,
            task_cap=task_cap,
            require_voi_evidence=require_voi_evidence,
            require_probes=req_probes,
            min_probe_pass_rate=min_probe_rate,
            gate_policy=self._gate_policy() if hasattr(self, "suite") else None,
            ignore_reprobe_due=ignore_reprobe_due,
            prior_ft_provenance=prior_ft_prov,
            expected_suite_tasks=(n_suite_tasks if n_suite_tasks > 0 else None),
        )

    def _auto_fast_track_force_template_only(self, generation: int, view: Mapping[str, Any]) -> bool:
        """Always False for Gen 1+ evolution rounds (V31 Pillar 2).

        Sticky ``force_template_only=True`` is removed from Gen 1+ so substantive doc/instruction/skill/hook
        co-evolution is never hard-blocked pre-eval; bounded linted doc updates ride fast-track while
        substantive shell edits automatically route finalists to paired stochastic inner-agent evaluation.
        Cold-start bootstrap explicitly passes ``force_template_only=True``.
        """

        del generation, view
        return False

    def _fast_track_regime(self, generation: int, view: dict[str, Any]) -> bool:
        """Whether this generation operates in the high-template-retention fast-track regime, where splitting the
        evolver's budget into small mini-batch relay stages wastes LLM context-reading overhead and risks sub-batch
        overfitting instead of screening deeply across all training tasks.

        Replaces the hard final-generation ban with a principled VOI rule: on ``generation >= generations``,
        fast-track remains enabled whenever paired VOI evidence confirms template dominance over agents (while
        unattributed fallback runs without VOI attribution still run agents on the final generation)."""

        if generation <= 0:
            return False
        if self.config.template_fast_track:
            return True
        if not self.config.auto_fast_track:
            return False
        defer_reprobe = getattr(self, "_defer_voi_reprobe_for_gen", None) == int(generation)
        eligible, _ = self._auto_fast_track_state(
            view,
            require_voi_evidence=(generation >= self.config.generations),
            ignore_reprobe_due=defer_reprobe,
        )
        return eligible

    def _fast_track(self, generation: int, candidates: Sequence[dict[str, Any]], view: dict[str, Any]) -> bool:
        """Whether a round judges each version's template once (``_fast_track_templates``) instead of running
        agent episodes: candidates are ``template_only`` (or bounded doc-only alongside a template edit), and
        the run asks for it (``template_fast_track``) or, with ``auto_fast_track``, VOI confirms template
        dominance over agents without hitting ``FAST_TRACK_STALL_RESET``. On the final generation, allows
        fast-track when paired VOI evidence confirms template dominance and candidates did not change
        substantive agent instructions (preventing destructive negative agent overlay on strong final templates)."""

        if not generation or not _fast_track_eligible_candidates(candidates):
            return False
        if self.config.template_fast_track:
            return True
        if not self.config.auto_fast_track:
            return False
        defer_reprobe = getattr(self, "_defer_voi_reprobe_for_gen", None) == int(generation)
        eligible, _ = self._auto_fast_track_state(
            view,
            require_voi_evidence=(generation >= self.config.generations),
            ignore_reprobe_due=defer_reprobe,
        )
        return eligible

    def _fast_track_note(self, generation: int, view: dict[str, Any]) -> str:
        """What the evolver's brief says about this generation's fast track (``_fast_track``); "" when it has none."""

        sticky_auto = False
        if self.config.template_fast_track:
            when = "本次运行设了快速通道"
        elif self.config.auto_fast_track and generation > 0:
            defer_reprobe = getattr(self, "_defer_voi_reprobe_for_gen", None) == int(generation)
            eligible, when = self._auto_fast_track_state(
                view,
                require_voi_evidence=(generation >= self.config.generations),
                ignore_reprobe_due=defer_reprobe,
            )
            if not eligible:
                return ""
            sticky_auto = True
        else:
            return ""
        pareto_floor = (
            max(PARETO_MIN_DELTA, PARETO_DELTA_SHARE * self.suite.gates.min_delta)
            if self.suite.gates.min_delta > 0 else 0.0
        )
        task_cap = self.suite.gates.task_cap
        cap_txt = f"{task_cap:g}" if task_cap is not None else f"{PARETO_TIE:g}"
        co_evo_suffix = (
            "（允许随模板协同更新有界合规的 `memory/lessons.md` ≤40 行或 `instructions.md` ≤15 行并保持快速通道；"
            "若对 `instructions.md`（>15 行）、`skills/`、`hooks/` 或 `[agent]` 做实质性改写，将不予预筛硬拦截，"
            "并在入围终审后自动路由至配对随机智能体回合实测，杜绝未实测搭便车。）"
            if sticky_auto
            else ""
        )
        return (
            f"{when}：这一代的候选如果只改 `template/` 或 `scope=\"predictor\"` 的 `modules/<id>/`"
            "（或附带上述有界合规文档更新），就不跑智能体回合，每个版本的模板在每个训练任务的隐藏期上各评一次。"
            f"这时的比较是确定性的：常规门控要求平均增益大于实用门槛且区间下限大于 0，"
            f"单任务退步上限为 {cap_txt}（关键时距未超限）；"
            f"若平均增益大于实用门槛但区间跨 0，只要没有任务变差超过 {PARETO_TIE}（关键时距未超限），"
            "也可直接按确定性帕累托改进采纳，不论区间是否跨 0；"
            f"若平均增益未过实用门槛但大于 {pareto_floor:g}（关键时距未超限），"
            f"只要满足「区间下限大于 0 且无任务变差超过 {PLATEAU_TASK_TOLERANCE}」"
            f"或「至少一个任务达标提升且无任务变差超过 {PARETO_TIE}」，"
            f"也可作为平台期严格帕累托改进采纳。{co_evo_suffix}"
        )

    def _incumbent_has_complete_agent_episodes(self, view: dict[str, Any], incumbent_digest: str) -> bool:
        """Whether ``incumbent_digest`` already has >= ``repeats`` usable non-fast-track episodes on every task."""

        from .verify import latest_programs

        programs = latest_programs(view, incumbent_digest)
        return all(len(programs.get(task.id, ())) >= self.config.repeats for task in self.tasks)

    @contextlib.contextmanager
    def _reuse_ledger(self, candidates: Sequence[Mapping[str, Any]]) -> Iterator[Ledger | None]:
        """Lazily open the SQLite ledger only when legacy episode entries lack compact health fields."""

        needs_lookup = any(
            isinstance(e, Mapping) and _needs_health_ledger_lookup(e)
            for e in candidates
        )
        ledger_path = getattr(self, "ledger_path", None)
        if not needs_lookup or not isinstance(ledger_path, Path) or not ledger_path.is_file():
            yield None
            return
        with Ledger(ledger_path) as ledger:
            yield ledger

    def _prior_run_incumbent_gen0_profile(self, run_id: str, incumbent: Harness) -> tuple[bool, bool]:
        """Inspect prior runs when ``use_prior_runs=True`` to detect warm-start / FT-adopted chained incumbents.

        Returns ``(is_warm_start_non_seed, adopted_in_prior_fast_track)``.
        """

        if not bool(getattr(self.config, "use_prior_runs", False)):
            return False, False
        ledger_path = getattr(self, "ledger_path", None)
        if not isinstance(ledger_path, Path) or not ledger_path.is_file():
            return False, False
        adopted_in_prior = False
        adopted_in_ft = False
        try:
            with Ledger(ledger_path) as ledger:
                prior_rids = [rid for rid in ledger.runs(first="evolve_started") if rid != run_id]
                if not prior_rids:
                    return False, False
                events_map = ledger.events_by_runs(prior_rids)
        except Exception:
            return False, False
        for prior_rid in reversed(prior_rids):
            ev_list = events_map.get(prior_rid) or ()
            if not ev_list:
                continue
            try:
                pview = fold(ev_list)
            except Exception:
                continue
            p_seed = str((pview.get("seed") or {}).get("digest") or "")
            if p_seed and incumbent.digest != p_seed:
                for rd in reversed(pview.get("rounds") or ()):
                    if not isinstance(rd, Mapping) or not rd.get("finished"):
                        continue
                    if str(rd.get("incumbent_after") or "") == incumbent.digest and rd.get("adopted"):
                        adopted_in_prior = True
                        plan_ft = bool((rd.get("plan") or {}).get("fast_track"))
                        if plan_ft or round_eval_scale(rd) == EVAL_SCALE_TEMPLATE:
                            adopted_in_ft = True
                        break
            if adopted_in_prior:
                break
        return adopted_in_prior, adopted_in_ft

    def _gen0_repeats(
        self,
        *,
        warm_start_incumbent: bool = False,
        prior_ft_adopted: bool = False,
    ) -> int:
        """Wave-aligned Gen 0 replicate count preserving minimum statistical power (``>= 2``),
        and capping warm-start chained runs to 1 wave (or 1-rep/task VOI probe when chained from a
        prior fast-track-adopted champion)."""

        base_repeats = self.config.repeats
        n_tasks = len(self.tasks)
        conc = self.config.concurrency
        if bool(getattr(self.config, "use_prior_runs", False)) and n_tasks > 0:
            if prior_ft_adopted:
                return 1
            if warm_start_incumbent:
                return min(base_repeats, max(1, conc // n_tasks))
        if not getattr(self.config, "gen0_auto_repeats", True) or n_tasks <= 0:
            return base_repeats
        if conc > 4 and conc >= 2 * n_tasks:
            one_wave = conc // n_tasks
            if one_wave >= 3:
                return max(base_repeats, min(4, one_wave))
            if n_tasks <= 8 and (4 * n_tasks) % conc == 0:
                return max(base_repeats, 4)
            return max(base_repeats, max(2, one_wave))
        return base_repeats

    def _max_incumbent_pool_reps(self) -> int:
        """Maximum unbiased ``role=="incumbent"`` replicates pooled per task (newest-first)."""

        repeats = int(getattr(getattr(self, "config", None), "repeats", 2) or 2)
        return max(8, repeats * 4)

    def _effective_incumbent_min_pool_reps(self) -> int:
        """Wave-aligned concurrency-aware minimum unbiased incumbent pool replicates per task.

        Matches ``_gen0_repeats`` wave geometry when ``concurrency >= 2 * len(tasks)`` (e.g. ``3`` for
        ``4 tasks × concurrency=12`` so 1-wave Gen 0 baselines reuse cleanly without triggering an extra
        top-up wave, ``4`` for ``K=4, C=8`` / ``K=8, C=16`` / ``C >= 4 * K``), else ``max(2, repeats)``.
        """

        repeats = max(1, int(getattr(getattr(self, "config", None), "repeats", 2) or 2))
        conc = max(1, int(getattr(getattr(self, "config", None), "concurrency", 4) or 4))
        n_tasks = max(1, len(getattr(self, "tasks", ()) or ()))
        if conc >= 2 * n_tasks:
            one_wave = conc // n_tasks
            if one_wave >= 3:
                return max(repeats, min(STOCHASTIC_INCUMBENT_MIN_POOL_REPS, one_wave))
            if n_tasks <= 8 and (4 * n_tasks) % conc == 0:
                return max(repeats, STOCHASTIC_INCUMBENT_MIN_POOL_REPS)
            return max(repeats, max(2, one_wave))
        return max(2, repeats)

    def _round_relay_incumbent_entries(
        self,
        round_: Mapping[str, Any],
        incumbent: Harness,
        *,
        measurement: str | None,
        base_measurement: str | None,
        require_stage_finished: bool = False,
    ) -> list[dict[str, Any]]:
        """Extract unbiased non-fast-track ``role=="incumbent"`` relay refresh entries matching ``measurement``."""

        plan_obj = round_.get("plan")
        plan_meas = (plan_obj or {}).get("measurement") if isinstance(plan_obj, Mapping) else None
        plan_matches = (
            measurement is None
            or plan_meas is None
            or self._plan_measurement_matches(
                plan_obj,
                measurement=measurement,
                harness=incumbent,
                base_measurement=base_measurement,
            )
        )
        out: list[dict[str, Any]] = []
        for st in round_.get("relay_stages") or ():
            if not isinstance(st, Mapping) or st.get("fast_track"):
                continue
            if require_stage_finished and not st.get("finished"):
                continue
            st_meas = st.get("measurement")
            if measurement is not None:
                if st_meas is not None:
                    if not self._plan_measurement_matches(
                        st,
                        measurement=measurement,
                        harness=incumbent,
                        base_measurement=base_measurement,
                    ):
                        continue
                elif not plan_matches:
                    continue
            for ep in st.get("episodes") or ():
                if (
                    isinstance(ep, Mapping)
                    and ep.get("harness") == incumbent.digest
                    and ep.get("role") == "incumbent"
                    and not ep.get("fast_track")
                    and not ep.get("reused")
                    and not _is_high_extension_relay_outlier(ep)
                ):
                    out.append(dict(ep))
        return out

    def _unbiased_incumbent_pool_entries(
        self,
        view: Mapping[str, Any],
        incumbent: Harness,
        snapshot: Snapshot,
        measurement: str,
        generation: int,
        *,
        include_current_relay: bool = True,
        max_pool_age: int | None = None,
        target_tasks: Collection[str] | None = None,
        require_suite_balanced: bool = True,
    ) -> dict[str, list[dict[str, Any]]]:
        """Collect verified unbiased healthy ``role=="incumbent"`` replicates per task for ``incumbent``,
        pooling newest-first across same-measurement / same-guidance rounds (including unbiased relay
        refresh episodes) up to ``_max_incumbent_pool_reps()``, bounding cross-generation drift via
        ``INCUMBENT_POOL_MAX_AGE_GENS`` once recent generations supply >= ``STOCHASTIC_INCUMBENT_MIN_POOL_REPS``.

        When ``require_suite_balanced=True`` (default for outer full-suite pooling), only admits historical
        round/relay waves that cover 100% of ``target_tasks`` (default: all suite training tasks), preventing
        partial relay-stage subsets covering ``< len(T)`` tasks from poisoning outer full-suite gates.
        """

        max_pool_reps = self._max_incumbent_pool_reps()
        base_meas = self._base_measurement()
        req_tasks: set[str] = (
            {str(t) for t in target_tasks if str(t)}
            if target_tasks is not None
            else {t.id for t in (getattr(self, "tasks", ()) or ())}
        )
        rounds = view.get("rounds") or ()
        candidate_hist: list[Mapping[str, Any]] = []
        matching_peer_eps: list[Mapping[str, Any]] = []
        for round_ in rounds:
            if not isinstance(round_, Mapping):
                continue
            src_gen = int(round_.get("generation", -1))
            if max_pool_age is not None and src_gen >= 0 and (generation - src_gen) > max_pool_age:
                continue
            if round_.get("finished") and 0 <= src_gen < generation:
                plan_ok = self._plan_measurement_matches(
                    round_.get("plan"),
                    measurement=measurement,
                    harness=incumbent,
                    base_measurement=base_meas,
                )
                for e in round_.get("episodes") or ():
                    if isinstance(e, Mapping) and e.get("harness") == incumbent.digest and e.get("role") == "incumbent":
                        candidate_hist.append(e)
                        if plan_ok:
                            matching_peer_eps.append(e)
                relay_eps = self._round_relay_incumbent_entries(
                    round_,
                    incumbent,
                    measurement=measurement,
                    base_measurement=base_meas,
                    require_stage_finished=False,
                )
                candidate_hist.extend(relay_eps)
                matching_peer_eps.extend(relay_eps)
            elif include_current_relay and not round_.get("finished") and src_gen == generation:
                relay_eps = self._round_relay_incumbent_entries(
                    round_,
                    incumbent,
                    measurement=measurement,
                    base_measurement=base_meas,
                    require_stage_finished=True,
                )
                candidate_hist.extend(relay_eps)
                matching_peer_eps.extend(relay_eps)
        if not candidate_hist:
            return {}
        by_task: dict[str, list[dict[str, Any]]] = {}
        recent_counts: dict[str, int] = {}
        seen_eps: set[str] = set()
        eff_min_pool = self._effective_incumbent_min_pool_reps()
        peer_pool = _group_usable_task_peers(matching_peer_eps, harness=incumbent.digest)
        with self._reuse_ledger(candidate_hist) as ledger:
            def _collect_valid_wave(raw_eps: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
                wave: dict[str, list[dict[str, Any]]] = {}
                wave_seen: set[str] = set()
                for entry in raw_eps:
                    tid = str(entry.get("task") or "")
                    if (
                        entry.get("harness") != incumbent.digest
                        or entry.get("fast_track")
                        or _is_same_run_reuse(entry)
                        or not usable(entry)
                        or entry.get("score_limits_match") is False
                        or entry.get("score_stage") not in (None, SCORED_STAGE)
                        or entry.get("judge_protocol") not in (None, self._judge_protocol())
                        or not _episode_healthy_for_reuse(entry, ledger=ledger, peers=peer_pool.get(tid))
                    ):
                        continue
                    if tid not in snapshot.guidance:
                        continue
                    if (entry.get("guidance") or None) != snapshot.guidance.get(tid):
                        continue
                    ep_id = str(entry.get("episode") or "")
                    if not ep_id or ep_id in seen_eps or ep_id in wave_seen:
                        continue
                    try:
                        self._evaluation(dict(entry))
                    except (OSError, ValueError, KeyError, TypeError):
                        continue
                    wave_seen.add(ep_id)
                    wave.setdefault(tid, []).append(dict(entry))
                return wave

            def _admit_wave(
                wave: dict[str, list[dict[str, Any]]],
                *,
                is_stale: bool,
                equal_increment: bool,
            ) -> None:
                if not wave:
                    return
                if require_suite_balanced and req_tasks:
                    if not req_tasks.issubset(wave.keys()):
                        return
                    if is_stale and all(recent_counts.get(tid, 0) >= eff_min_pool for tid in req_tasks):
                        return
                    if equal_increment:
                        k_inc = min(
                            min(len(wave[tid]), max(0, max_pool_reps - len(by_task.get(tid, ()))))
                            for tid in req_tasks
                        )
                        if k_inc <= 0:
                            return
                        for tid in sorted(req_tasks):
                            for item in wave[tid][:k_inc]:
                                ep_id = str(item.get("episode") or "")
                                if ep_id:
                                    seen_eps.add(ep_id)
                                by_task.setdefault(tid, []).append(item)
                                if not is_stale:
                                    recent_counts[tid] = recent_counts.get(tid, 0) + 1
                        return
                for tid, items in wave.items():
                    if require_suite_balanced and req_tasks and tid not in req_tasks:
                        continue
                    if is_stale and recent_counts.get(tid, 0) >= eff_min_pool:
                        continue
                    for item in items:
                        if len(by_task.get(tid, ())) >= max_pool_reps:
                            break
                        ep_id = str(item.get("episode") or "")
                        if not ep_id or ep_id in seen_eps:
                            continue
                        seen_eps.add(ep_id)
                        by_task.setdefault(tid, []).append(item)
                        if not is_stale:
                            recent_counts[tid] = recent_counts.get(tid, 0) + 1

            for round_ in reversed(rounds):
                if not isinstance(round_, Mapping):
                    continue
                src_gen = int(round_.get("generation", -1))
                age = (generation - src_gen) if src_gen >= 0 else 0
                if max_pool_age is not None and age > max_pool_age:
                    continue
                is_stale_pool_round = age > INCUMBENT_POOL_MAX_AGE_GENS
                if round_.get("finished") and 0 <= src_gen < generation:
                    if self._plan_measurement_matches(
                        round_.get("plan"),
                        measurement=measurement,
                        harness=incumbent,
                        base_measurement=base_meas,
                    ):
                        outer_eps = [
                            e
                            for e in (round_.get("episodes") or ())
                            if isinstance(e, Mapping) and e.get("role") == "incumbent"
                        ]
                        _admit_wave(
                            _collect_valid_wave(outer_eps),
                            is_stale=is_stale_pool_round,
                            equal_increment=False,
                        )
                    relay_eps = self._round_relay_incumbent_entries(
                        round_,
                        incumbent,
                        measurement=measurement,
                        base_measurement=base_meas,
                        require_stage_finished=False,
                    )
                    _admit_wave(
                        _collect_valid_wave(relay_eps),
                        is_stale=is_stale_pool_round,
                        equal_increment=True,
                    )
                elif include_current_relay and not round_.get("finished") and src_gen == generation:
                    relay_eps = self._round_relay_incumbent_entries(
                        round_,
                        incumbent,
                        measurement=measurement,
                        base_measurement=base_meas,
                        require_stage_finished=True,
                    )
                    _admit_wave(
                        _collect_valid_wave(relay_eps),
                        is_stale=is_stale_pool_round,
                        equal_increment=require_suite_balanced,
                    )
        return by_task

    def _unbiased_incumbent_pool_counts(
        self,
        view: Mapping[str, Any],
        incumbent: Harness,
        snapshot: Snapshot,
        measurement: str,
        generation: int,
    ) -> dict[str, int]:
        """Count verified unbiased healthy ``role=="incumbent"`` historical replicates per task for ``incumbent``."""

        entries_map = self._unbiased_incumbent_pool_entries(view, incumbent, snapshot, measurement, generation)
        return {tid: len(vals) for tid, vals in entries_map.items()}

    def _incremental_incumbent_refresh_repeats(
        self,
        view: Mapping[str, Any],
        incumbent: Harness,
        snapshot: Snapshot,
        measurement: str,
        generation: int,
    ) -> int | None:
        """When stochastic incumbent reuse expired (age > STOCHASTIC_INCUMBENT_REUSE_MAX_AGE) but the unbiased
        healthy historical pool already holds >= 2 reps/task (or same-gen relay already refreshed >= 1 rep/task
        for every task), refresh incrementally instead of running redundant full-repeat incumbent episodes."""

        if not self.config.reuse_incumbent or generation <= 0 or self.config.repeats < 2 or not self.tasks:
            return None
        entries_map = self._unbiased_incumbent_pool_entries(view, incumbent, snapshot, measurement, generation)
        if all(len(entries_map.get(task.id, ())) >= 2 for task in self.tasks):
            return 1
        # If same-generation relay stages already produced >= 1 fresh healthy incumbent episode per task
        # (e.g. a newly adopted stochastic incumbent with 0 prior unbiased reps), only run the remaining repeats.
        base_meas = self._base_measurement()
        cur_relay_by_task: dict[str, set[str]] = {}
        for round_ in reversed(view.get("rounds") or ()):
            if not isinstance(round_, Mapping) or round_.get("finished"):
                continue
            if int(round_.get("generation", -1)) != generation:
                continue
            for ep in self._round_relay_incumbent_entries(
                round_,
                incumbent,
                measurement=measurement,
                base_measurement=base_meas,
                require_stage_finished=True,
            ):
                tid = str(ep.get("task") or "")
                ep_id = str(ep.get("episode") or "")
                if tid and ep_id and any(str(e.get("episode") or "") == ep_id for e in entries_map.get(tid, ())):
                    cur_relay_by_task.setdefault(tid, set()).add(ep_id)
        if all(len(cur_relay_by_task.get(task.id, ())) >= 1 for task in self.tasks):
            min_cur = min(len(cur_relay_by_task[task.id]) for task in self.tasks)
            return max(1, self.config.repeats - min_cur)
        return None

    def _incremental_incumbent_refresh_tasks(
        self,
        view: Mapping[str, Any],
        incumbent: Harness,
        snapshot: Snapshot,
        measurement: str,
        generation: int,
    ) -> dict[str, int] | None:
        """Per-task incremental final-round incumbent repeat plan crediting partial same-generation relay
        refresh episodes (e.g., when 7/8 tasks already have a fresh healthy same-gen relay incumbent episode
        and 1/8 failed/missed, run 1 rep on those 7 tasks + ``repeats`` on the 1 missing task instead of
        running all ``repeats * K`` incumbent episodes)."""

        if not self.config.reuse_incumbent or generation <= 0 or self.config.repeats < 2 or not self.tasks:
            return None
        entries_map = self._unbiased_incumbent_pool_entries(
            view, incumbent, snapshot, measurement, generation, require_suite_balanced=False
        )
        if not entries_map:
            return None
        base_meas = self._base_measurement()
        cur_relay_by_task: dict[str, set[str]] = {}
        for round_ in reversed(view.get("rounds") or ()):
            if not isinstance(round_, Mapping) or round_.get("finished"):
                continue
            if int(round_.get("generation", -1)) != generation:
                continue
            for ep in self._round_relay_incumbent_entries(
                round_,
                incumbent,
                measurement=measurement,
                base_measurement=base_meas,
                require_stage_finished=True,
            ):
                tid = str(ep.get("task") or "")
                ep_id = str(ep.get("episode") or "")
                if tid and ep_id and any(str(e.get("episode") or "") == ep_id for e in entries_map.get(tid, ())):
                    cur_relay_by_task.setdefault(tid, set()).add(ep_id)
        per_task: dict[str, int] = {}
        for task in self.tasks:
            n_hist = len(entries_map.get(task.id, ()))
            n_cur_relay = len(cur_relay_by_task.get(task.id, ()))
            if n_hist >= 2:
                per_task[task.id] = 1
            elif n_cur_relay >= 1:
                per_task[task.id] = max(1, self.config.repeats - n_cur_relay)
            else:
                per_task[task.id] = self.config.repeats
        if any(cnt < self.config.repeats for cnt in per_task.values()):
            return per_task
        return None

    def _episode_start_local_score(self, episode_id: str | None) -> float | None:
        if not episode_id:
            return None
        try:
            with Ledger(self.ledger_path) as ledger:
                for ev in ledger.events(str(episode_id)):
                    if ev.kind == "episode_started" and isinstance(ev.body, Mapping):
                        return _extract_start_local_score(started=ev.body)
        except Exception:
            return None
        return None

    def _reusable_incumbent_episodes(
        self,
        view: dict[str, Any],
        incumbent: Harness,
        snapshot: Snapshot,
        measurement: str,
        generation: int,
    ) -> tuple[list[dict[str, Any]], int] | None:
        """Reuse verified non-fast-track episodes of ``incumbent`` from a recent same-measurement round.

        Eliminates redundant incumbent re-evaluation when ``config.reuse_incumbent`` is enabled, while
        enforcing strict freshness (``<= INCUMBENT_REUSE_MAX_AGE_ROUNDS``), identical ``measurement`` and
        expert ``guidance``, matching judge limits, episode health gating, and on-disk prediction integrity.
        """

        if not self.config.reuse_incumbent or generation <= 0:
            return None
        task_ids = [task.id for task in self.tasks]
        base_meas = self._base_measurement()
        rounds = view.get("rounds") or ()
        all_round_eps: list[Mapping[str, Any]] = []
        matching_peer_eps: list[Mapping[str, Any]] = []
        for round_ in rounds:
            if not isinstance(round_, Mapping):
                continue
            src_gen = int(round_.get("generation", -1))
            if round_.get("finished") and 0 <= src_gen < generation:
                plan_ok = self._plan_measurement_matches(
                    round_.get("plan"),
                    measurement=measurement,
                    harness=incumbent,
                    base_measurement=base_meas,
                )
                for e in round_.get("episodes") or ():
                    if isinstance(e, Mapping) and e.get("harness") == incumbent.digest:
                        all_round_eps.append(e)
                        if plan_ok:
                            matching_peer_eps.append(e)
                relay_eps = self._round_relay_incumbent_entries(
                    round_,
                    incumbent,
                    measurement=measurement,
                    base_measurement=base_meas,
                    require_stage_finished=False,
                )
                all_round_eps.extend(relay_eps)
                matching_peer_eps.extend(relay_eps)
            elif not round_.get("finished") and src_gen == generation:
                relay_eps = self._round_relay_incumbent_entries(
                    round_,
                    incumbent,
                    measurement=measurement,
                    base_measurement=base_meas,
                    require_stage_finished=True,
                )
                all_round_eps.extend(relay_eps)
                matching_peer_eps.extend(relay_eps)
        peer_pool = _group_usable_task_peers(matching_peer_eps, harness=incumbent.digest)
        hist_pool_cache: dict[str, list[dict[str, Any]]] | None = None

        def _get_hist_pool() -> dict[str, list[dict[str, Any]]]:
            nonlocal hist_pool_cache
            if hist_pool_cache is None:
                hist_pool_cache = self._unbiased_incumbent_pool_entries(
                    view, incumbent, snapshot, measurement, generation
                )
            return hist_pool_cache

        newest_inc_gen_by_task: dict[str, int] = {}
        with self._reuse_ledger(all_round_eps) as ledger:
            for round_ in reversed(rounds):
                if not isinstance(round_, Mapping):
                    continue
                src_gen = int(round_.get("generation", -1))
                is_cur_unfinished = (not round_.get("finished")) and src_gen == generation
                if not is_cur_unfinished:
                    if not round_.get("finished"):
                        continue
                    if src_gen >= generation:
                        continue
                    if src_gen < 0 or (generation - src_gen) > INCUMBENT_REUSE_MAX_AGE_ROUNDS:
                        break
                round_eps: list[Mapping[str, Any]] = []
                if is_cur_unfinished:
                    round_eps.extend(
                        self._round_relay_incumbent_entries(
                            round_,
                            incumbent,
                            measurement=measurement,
                            base_measurement=base_meas,
                            require_stage_finished=True,
                        )
                    )
                else:
                    if self._plan_measurement_matches(
                        round_.get("plan"),
                        measurement=measurement,
                        harness=incumbent,
                        base_measurement=base_meas,
                    ):
                        round_eps.extend(
                            e for e in (round_.get("episodes") or ()) if isinstance(e, Mapping)
                        )
                    round_eps.extend(
                        self._round_relay_incumbent_entries(
                            round_,
                            incumbent,
                            measurement=measurement,
                            base_measurement=base_meas,
                            require_stage_finished=False,
                        )
                    )
                if not round_eps:
                    continue
                by_task: dict[str, list[dict[str, Any]]] = {}
                seen_eps: set[str] = set()
                for entry in round_eps:
                    task_id = str(entry.get("task") or "")
                    if (
                        entry.get("harness") != incumbent.digest
                        or entry.get("fast_track")
                        or _is_same_run_reuse(entry)
                        or not usable(entry)
                        or entry.get("score_limits_match") is False
                        or entry.get("score_stage") not in (None, SCORED_STAGE)
                        or entry.get("judge_protocol") not in (None, self._judge_protocol())
                        or not _episode_healthy_for_reuse(entry, ledger=ledger, peers=peer_pool.get(task_id))
                    ):
                        continue
                    if task_id not in snapshot.guidance:
                        continue
                    if (entry.get("guidance") or None) != snapshot.guidance.get(task_id):
                        continue
                    ep_id = str(entry.get("episode") or "")
                    if not ep_id or ep_id in seen_eps:
                        continue
                    try:
                        self._evaluation(dict(entry))
                    except (OSError, ValueError, KeyError, TypeError):
                        continue
                    seen_eps.add(ep_id)
                    by_task.setdefault(task_id, []).append(dict(entry))
                    if entry.get("role") == "incumbent" and task_id not in newest_inc_gen_by_task:
                        newest_inc_gen_by_task[task_id] = src_gen
                if all(len(by_task.get(tid, ())) >= self.config.repeats for tid in task_ids):
                    selected_by_task = {
                        tid: sorted(by_task[tid], key=lambda item: int(item.get("replicate", 0)))[: self.config.repeats]
                        for tid in task_ids
                    }
                    matched_all = [e for tid in task_ids for e in selected_by_task[tid]]
                    scored_flags = [bool(e.get("scored_start")) for e in matched_all if "scored_start" in e]
                    is_stochastic = bool(scored_flags) and (
                        sum(scored_flags) / len(scored_flags) < AUTO_FAST_TRACK_KEEP
                    )
                    # Winner's Curse guard: never reuse stochastic (agent-edited) episodes from the adopting round
                    # itself (role=="candidate"), whose lucky replicate spikes (e.g. +0.019 on one task) would
                    # freeze an unbeatable wall for 4 straight generations; cap stochastic incumbent reuse at 2.
                    if is_stochastic:
                        if all(e.get("role") == "candidate" for e in matched_all):
                            continue
                        if (generation - src_gen) > STOCHASTIC_INCUMBENT_REUSE_MAX_AGE:
                            continue
                        live_recent = _recent_live_episodes_after(
                            view, after_generation=src_gen, current_generation=generation
                        )
                        if _stale_tps_stochastic_reuse_triggered(matched_all, live_recent):
                            continue
                        # Incremental top-up guard: never freeze an under-pooled stochastic incumbent across
                        # generations; let incremental refresh add 1 rep/task until n_pool >= effective min pool.
                        if self.config.repeats >= 2:
                            hist_pool = _get_hist_pool()
                            eff_min_pool = self._effective_incumbent_min_pool_reps()
                            if any(
                                len(hist_pool.get(tid, ())) < eff_min_pool
                                for tid in task_ids
                            ):
                                continue
                    # Dispersion / crash-outlier guard: never blindly freeze an N<=2 unstable task across
                    # future generations unless wider unbiased history already stabilized that task (>= 3 reps).
                    t_cap_r = getattr(getattr(getattr(self, "suite", None), "gates", None), "task_cap", None)
                    unstable_tasks = [
                        tid
                        for tid in task_ids
                        if _task_entries_unstable_for_reuse(selected_by_task[tid], task_cap=t_cap_r)
                    ]
                    if unstable_tasks:
                        hist_pool = _get_hist_pool()
                        still_unstable = [
                            tid
                            for tid in unstable_tasks
                            if len(hist_pool.get(tid, ())) <= 2
                            or _task_entries_unstable_for_reuse(hist_pool.get(tid, ()), task_cap=t_cap_r)
                        ]
                        if still_unstable:
                            continue
                    reused: list[dict[str, Any]] = []
                    for tid in task_ids:
                        for rep_idx, entry in enumerate(selected_by_task[tid]):
                            reused.append({
                                **{k: v for k, v in entry.items() if k != "relay_stage"},
                                "role": "incumbent",
                                "candidate": None,
                                "replicate": rep_idx,
                                "reused": True,
                                "reused_from_generation": src_gen,
                            })
                    return reused, src_gen
        # Pooled-refresh reuse: after incremental 1-rep/task or same-gen relay top-ups accumulate >= 4 unbiased
        # healthy reps/task (no single recent round had >= repeats reps alone), reuse cleanly while the newest
        # refresh is within freshness age (eliminating duplicate Final incumbent refreshes after Relay refresh).
        if (
            self.config.repeats >= 2
            and task_ids
            and all(tid in newest_inc_gen_by_task for tid in task_ids)
        ):
            fresh_gen = min(newest_inc_gen_by_task[tid] for tid in task_ids)
            hist_pool = _get_hist_pool()
            pool_entries_all = [e for tid in task_ids for e in hist_pool.get(tid, ())]
            pool_scored = [bool(e.get("scored_start")) for e in pool_entries_all if "scored_start" in e]
            pool_is_stochastic = bool(pool_scored) and (
                sum(pool_scored) / len(pool_scored) < AUTO_FAST_TRACK_KEEP
            )
            pool_max_age = (
                STOCHASTIC_INCUMBENT_REUSE_MAX_AGE if pool_is_stochastic else INCUMBENT_REUSE_MAX_AGE_ROUNDS
            )
            if (generation - fresh_gen) <= pool_max_age:
                live_recent_pool = (
                    _recent_live_episodes_after(
                        view, after_generation=fresh_gen, current_generation=generation
                    )
                    if pool_is_stochastic
                    else []
                )
                min_needed = max(self.config.repeats, self._effective_incumbent_min_pool_reps())
                t_cap_p = getattr(getattr(getattr(self, "suite", None), "gates", None), "task_cap", None)
                if (
                    not _stale_tps_stochastic_reuse_triggered(pool_entries_all, live_recent_pool)
                    and all(
                        len(hist_pool.get(tid, ())) >= min_needed
                        and not _task_entries_unstable_for_reuse(hist_pool[tid], task_cap=t_cap_p)
                        for tid in task_ids
                    )
                ):
                    reused_pooled: list[dict[str, Any]] = []
                    for tid in task_ids:
                        for rep_idx, entry in enumerate(hist_pool[tid][: self.config.repeats]):
                            reused_pooled.append({
                                **{k: v for k, v in entry.items() if k != "relay_stage"},
                                "role": "incumbent",
                                "candidate": None,
                                "replicate": rep_idx,
                                "reused": True,
                                "reused_from_generation": fresh_gen,
                            })
                    return reused_pooled, fresh_gen
        return None

    def _reusable_prior_run_gen0_episodes(
        self,
        run_id: str,
        incumbent: Harness,
        snapshot: Snapshot,
        measurement: str,
        *,
        required_repeats: int,
    ) -> tuple[list[dict[str, Any]], dict[str, int] | None] | None:
        """Reuse valid, completed prior-run episodes on Gen 0 when ``use_prior_runs=True`` and
        ``(harness_digest, task_id, bench_digest, model_tools_digest)`` + budget/protocol/guidance match identically.

        Prefers unbiased ``role == "incumbent"`` episodes first, then completed ``role == "candidate"``
        episodes of ``incumbent.digest`` (supporting warm-starts from a prior run's final adopted champion).
        Returns ``(reused_entries, remaining_task_repeats)`` where ``remaining_task_repeats`` is ``None``
        when every task already has ``required_repeats`` verified episodes, or ``None`` if nothing matches.
        """

        if not bool(getattr(self.config, "use_prior_runs", False)) or not self.tasks or required_repeats <= 0:
            return None
        ledger_path = getattr(self, "ledger_path", None)
        if ledger_path is None or (isinstance(ledger_path, Path) and not ledger_path.is_file()):
            return None
        task_ids = [task.id for task in self.tasks]
        task_id_set = set(task_ids)
        cur_mt_dig = self._model_tools_digest()
        cur_proto = self._judge_protocol()
        cur_limits = asdict(self.config.limits)
        cur_local_sel = self.config.local_selection
        cur_minutes = float(self.config.minutes)
        cur_tokens = int(self.config.tokens)
        raw_cur_model = self.config.model or getattr(getattr(incumbent, "agent", None), "model", None)
        cur_model: str | None = None
        if raw_cur_model:
            try:
                cur_model = providers.canonical(str(raw_cur_model))
            except ValueError:
                cur_model = str(raw_cur_model)
        base_meas = self._base_measurement()

        try:
            with Ledger(ledger_path) as ledger:
                prior_rids = [rid for rid in ledger.runs(first="evolve_started") if rid != run_id]
                if not prior_rids:
                    return None
                events_map = ledger.events_by_runs(prior_rids)
                ep_events_all = ledger.evolution_episode_events(
                    prior_rids,
                    kinds=("episode_started",),
                )
        except Exception:
            return None

        started_by_ep: dict[str, Mapping[str, Any]] = {}
        for ev in ep_events_all:
            if ev.kind == "episode_started" and isinstance(ev.body, Mapping):
                started_by_ep[str(ev.run_id)] = ev.body

        # Collect candidate prior-run entries newest-first across runs & finished rounds, split into
        # preferred (role=="incumbent") and fallback (role=="candidate", e.g., prior run's adopted final).
        inc_role_candidates: list[tuple[str, int, Mapping[str, Any], Mapping[str, Any] | None, bool]] = []
        cand_role_candidates: list[tuple[str, int, Mapping[str, Any], Mapping[str, Any] | None, bool]] = []
        all_hist_eps: list[Mapping[str, Any]] = []
        peer_eps: list[Mapping[str, Any]] = []
        for prior_rid in reversed(prior_rids):
            ev_list = events_map.get(prior_rid) or ()
            if not ev_list:
                continue
            try:
                prior_view = fold(ev_list)
            except Exception:
                continue
            prior_cfg = prior_view.get("config") if isinstance(prior_view.get("config"), Mapping) else None
            for round_ in reversed(prior_view.get("rounds") or ()):
                if not isinstance(round_, Mapping) or not round_.get("finished"):
                    continue
                src_gen = int(round_.get("generation", -1))
                plan_ok = self._plan_measurement_matches(
                    round_.get("plan"),
                    measurement=measurement,
                    harness=incumbent,
                    base_measurement=base_meas,
                )
                for entry in round_.get("episodes") or ():
                    if not isinstance(entry, Mapping):
                        continue
                    if (
                        entry.get("harness") != incumbent.digest
                        or str(entry.get("task") or "") not in task_id_set
                        or entry.get("fast_track")
                        or entry.get("reused")
                        or is_zvp_compute_skip(entry)
                    ):
                        continue
                    all_hist_eps.append(entry)
                    if usable(entry):
                        peer_eps.append(entry)
                    if entry.get("role") == "incumbent":
                        inc_role_candidates.append((prior_rid, src_gen, entry, prior_cfg, plan_ok))
                    elif entry.get("role") == "candidate":
                        cand_role_candidates.append((prior_rid, src_gen, entry, prior_cfg, plan_ok))
        if not inc_role_candidates and not cand_role_candidates:
            return None

        peer_pool = _group_usable_task_peers(peer_eps, harness=incumbent.digest)
        by_task: dict[str, list[tuple[str, int, dict[str, Any]]]] = {tid: [] for tid in task_ids}
        seen_eps: set[str] = set()

        def _matches_prior_entry(
            entry: Mapping[str, Any],
            prior_cfg: Mapping[str, Any] | None,
            plan_ok: bool,
            ledger_obj: Any,
        ) -> bool:
            tid = str(entry.get("task") or "")
            if tid not in task_id_set:
                return False
            if (
                entry.get("status") != "finished"
                or not usable(entry)
                or entry.get("score_limits_match") is False
                or entry.get("score_stage") not in (None, SCORED_STAGE)
                or entry.get("judge_protocol") not in (None, cur_proto)
            ):
                return False
            if tid not in snapshot.guidance or (entry.get("guidance") or None) != snapshot.guidance.get(tid):
                return False
            ep_id = str(entry.get("episode") or "")
            if not ep_id or ep_id in seen_eps:
                return False
            started = started_by_ep.get(ep_id)
            bench = self.benches.get(tid)
            if bench is None:
                return False
            # 1) Exact (harness_digest, task_id, bench_digest) check
            if started is not None:
                st_h_obj = started.get("harness")
                st_h = st_h_obj.get("digest") if isinstance(st_h_obj, Mapping) else None
                if st_h and str(st_h) != incumbent.digest:
                    return False
                if started.get("task_id") and str(started.get("task_id")) != tid:
                    return False
                if not _bench_digest_matches(started.get("bench"), bench):
                    return False
                if started.get("judge_protocol") not in (None, cur_proto):
                    return False
                if started.get("local_selection") not in (None, cur_local_sel):
                    return False
                if started.get("limits") is not None and dict(started["limits"]) != cur_limits:
                    return False
                st_min = finite_float(started.get("minutes"))
                if st_min is not None and abs(st_min - cur_minutes) > 1e-6:
                    return False
                st_tok = started.get("tokens")
                if isinstance(st_tok, int) and not isinstance(st_tok, bool) and st_tok != cur_tokens:
                    return False
                st_model = started.get("model")
                if cur_model and st_model:
                    try:
                        st_model_canon = providers.canonical(str(st_model))
                    except ValueError:
                        st_model_canon = str(st_model)
                    if st_model_canon != cur_model:
                        return False
            else:
                rec_bench = entry.get("bench") if "bench" in entry else entry.get("bench_digest")
                if rec_bench is not None:
                    if not _bench_digest_matches(rec_bench, bench):
                        return False
                elif not plan_ok:
                    return False
                if isinstance(prior_cfg, Mapping):
                    p_min = finite_float(prior_cfg.get("minutes"))
                    if p_min is not None and abs(p_min - cur_minutes) > 1e-6:
                        return False
                    p_tok = prior_cfg.get("tokens")
                    if isinstance(p_tok, int) and not isinstance(p_tok, bool) and p_tok != cur_tokens:
                        return False
                    p_ls = prior_cfg.get("local_selection")
                    if p_ls is not None and str(p_ls) != str(cur_local_sel):
                        return False
            # 2) Exact model_tools_digest match
            ep_mt_dig = _prior_episode_model_tools_digest(started, entry, prior_cfg)
            if ep_mt_dig is None or ep_mt_dig != cur_mt_dig:
                return False
            # 3) Episode health & on-disk prediction verification
            if not _episode_healthy_for_reuse(entry, ledger=ledger_obj, peers=peer_pool.get(tid)):
                return False
            try:
                self._evaluation(dict(entry))
            except (OSError, ValueError, KeyError, TypeError):
                return False
            return True

        with self._reuse_ledger(all_hist_eps) as reuse_ledger:
            for pool_batch in (inc_role_candidates, cand_role_candidates):
                for prior_rid, src_gen, entry, prior_cfg, plan_ok in pool_batch:
                    tid = str(entry.get("task") or "")
                    if len(by_task.get(tid, ())) >= required_repeats:
                        continue
                    if not _matches_prior_entry(entry, prior_cfg, plan_ok, reuse_ledger):
                        continue
                    ep_id = str(entry.get("episode") or "")
                    seen_eps.add(ep_id)
                    by_task[tid].append((prior_rid, src_gen, dict(entry)))

        reused: list[dict[str, Any]] = []
        remaining: dict[str, int] = {}
        for tid in task_ids:
            picked = by_task.get(tid, ())[:required_repeats]
            for rep_idx, (prior_rid, src_gen, entry) in enumerate(picked):
                reused.append({
                    **{k: v for k, v in entry.items() if k != "relay_stage"},
                    "role": "incumbent",
                    "candidate": None,
                    "replicate": rep_idx,
                    "reused": True,
                    "reused_from_run": prior_rid,
                    "reused_from_generation": src_gen,
                })
            remaining[tid] = max(0, required_repeats - len(picked))
        if not reused:
            return None
        if all(cnt == 0 for cnt in remaining.values()):
            return reused, None
        return reused, remaining

    def _targeted_incumbent_reuse_plan(
        self,
        view: dict[str, Any],
        incumbent: Harness,
        snapshot: Snapshot,
        measurement: str,
        generation: int,
        *,
        min_pool_reps: int | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, int]] | None:
        """When some tasks in the newest valid incumbent round are stable and reusable while 1+ task(s) suffered
        extreme dispersion, a crash outlier, or a pool-count deficit (e.g. Gen 0 timeout before graduation),
        reuse the stable/sufficient tasks and schedule targeted incremental refresh replicates ONLY for the
        unstable/under-replicated task(s)."""

        if not self.config.reuse_incumbent or generation <= 0 or not self.tasks:
            return None
        task_ids = [task.id for task in self.tasks]
        base_meas = self._base_measurement()
        rounds = view.get("rounds") or ()
        all_round_eps: list[Mapping[str, Any]] = []
        matching_peer_eps: list[Mapping[str, Any]] = []
        for round_ in rounds:
            if not isinstance(round_, Mapping):
                continue
            src_gen = int(round_.get("generation", -1))
            if round_.get("finished") and 0 <= src_gen < generation:
                plan_ok = self._plan_measurement_matches(
                    round_.get("plan"),
                    measurement=measurement,
                    harness=incumbent,
                    base_measurement=base_meas,
                )
                for e in round_.get("episodes") or ():
                    if isinstance(e, Mapping) and e.get("harness") == incumbent.digest:
                        all_round_eps.append(e)
                        if plan_ok:
                            matching_peer_eps.append(e)
                relay_eps = self._round_relay_incumbent_entries(
                    round_,
                    incumbent,
                    measurement=measurement,
                    base_measurement=base_meas,
                    require_stage_finished=False,
                )
                all_round_eps.extend(relay_eps)
                matching_peer_eps.extend(relay_eps)
            elif not round_.get("finished") and src_gen == generation:
                relay_eps = self._round_relay_incumbent_entries(
                    round_,
                    incumbent,
                    measurement=measurement,
                    base_measurement=base_meas,
                    require_stage_finished=True,
                )
                all_round_eps.extend(relay_eps)
                matching_peer_eps.extend(relay_eps)
        if not all_round_eps:
            return None
        hist_pool = self._unbiased_incumbent_pool_entries(view, incumbent, snapshot, measurement, generation)
        peer_pool = _group_usable_task_peers(matching_peer_eps, harness=incumbent.digest)
        newest_inc_gen_by_task: dict[str, int] = {}
        with self._reuse_ledger(all_round_eps) as ledger:
            for round_ in reversed(rounds):
                if not isinstance(round_, Mapping):
                    continue
                src_gen = int(round_.get("generation", -1))
                is_cur_unfinished = (not round_.get("finished")) and src_gen == generation
                if not is_cur_unfinished:
                    if not round_.get("finished"):
                        continue
                    if src_gen >= generation:
                        continue
                    if src_gen < 0 or (generation - src_gen) > INCUMBENT_REUSE_MAX_AGE_ROUNDS:
                        break
                round_eps: list[Mapping[str, Any]] = []
                if is_cur_unfinished:
                    round_eps.extend(
                        self._round_relay_incumbent_entries(
                            round_,
                            incumbent,
                            measurement=measurement,
                            base_measurement=base_meas,
                            require_stage_finished=True,
                        )
                    )
                else:
                    if self._plan_measurement_matches(
                        round_.get("plan"),
                        measurement=measurement,
                        harness=incumbent,
                        base_measurement=base_meas,
                    ):
                        round_eps.extend(
                            e for e in (round_.get("episodes") or ()) if isinstance(e, Mapping)
                        )
                    round_eps.extend(
                        self._round_relay_incumbent_entries(
                            round_,
                            incumbent,
                            measurement=measurement,
                            base_measurement=base_meas,
                            require_stage_finished=False,
                        )
                    )
                if not round_eps:
                    continue
                by_task: dict[str, list[dict[str, Any]]] = {}
                seen_eps: set[str] = set()
                for entry in round_eps:
                    task_id = str(entry.get("task") or "")
                    if (
                        entry.get("harness") != incumbent.digest
                        or entry.get("fast_track")
                        or _is_same_run_reuse(entry)
                        or not usable(entry)
                        or entry.get("score_limits_match") is False
                        or entry.get("score_stage") not in (None, SCORED_STAGE)
                        or entry.get("judge_protocol") not in (None, self._judge_protocol())
                        or not _episode_healthy_for_reuse(entry, ledger=ledger, peers=peer_pool.get(task_id))
                    ):
                        continue
                    if task_id not in snapshot.guidance:
                        continue
                    if (entry.get("guidance") or None) != snapshot.guidance.get(task_id):
                        continue
                    ep_id = str(entry.get("episode") or "")
                    if not ep_id or ep_id in seen_eps:
                        continue
                    try:
                        self._evaluation(dict(entry))
                    except (OSError, ValueError, KeyError, TypeError):
                        continue
                    seen_eps.add(ep_id)
                    by_task.setdefault(task_id, []).append(dict(entry))
                    if entry.get("role") == "incumbent" and task_id not in newest_inc_gen_by_task:
                        newest_inc_gen_by_task[task_id] = src_gen
                if not by_task:
                    continue
                matched_all = [e for vals in by_task.values() for e in vals]
                scored_flags = [bool(e.get("scored_start")) for e in matched_all if "scored_start" in e]
                is_stochastic = bool(scored_flags) and (
                    sum(scored_flags) / len(scored_flags) < AUTO_FAST_TRACK_KEEP
                )
                if is_stochastic:
                    if all(e.get("role") == "candidate" for e in matched_all):
                        continue
                    if (generation - src_gen) > STOCHASTIC_INCUMBENT_REUSE_MAX_AGE:
                        continue
                    live_recent = _recent_live_episodes_after(
                        view, after_generation=src_gen, current_generation=generation
                    )
                    if _stale_tps_stochastic_reuse_triggered(matched_all, live_recent):
                        continue
                reused_stable: list[dict[str, Any]] = []
                refresh_tasks: dict[str, int] = {}
                eff_pool_floor = (
                    max(self.config.repeats, int(min_pool_reps))
                    if min_pool_reps is not None
                    else None
                )
                for tid in task_ids:
                    t_entries = sorted(by_task.get(tid, ()), key=lambda item: int(item.get("replicate", 0)))
                    selected = t_entries[: self.config.repeats]
                    hist_t = hist_pool.get(tid, ())
                    t_cap_t = getattr(getattr(getattr(self, "suite", None), "gates", None), "task_cap", None)
                    has_enough = len(selected) >= self.config.repeats and (
                        eff_pool_floor is None or len(hist_t) >= eff_pool_floor
                    )
                    is_unstable = (
                        _task_entries_unstable_for_reuse(selected, task_cap=t_cap_t)
                        and (len(hist_t) <= 2 or _task_entries_unstable_for_reuse(hist_t, task_cap=t_cap_t))
                    ) or (
                        eff_pool_floor is not None
                        and bool(hist_t)
                        and _task_entries_unstable_for_reuse(hist_t, task_cap=t_cap_t)
                    )
                    if has_enough and not is_unstable:
                        for rep_idx, entry in enumerate(selected):
                            reused_stable.append({
                                **{k: v for k, v in entry.items() if k != "relay_stage"},
                                "role": "incumbent",
                                "candidate": None,
                                "replicate": rep_idx,
                                "reused": True,
                                "reused_from_generation": src_gen,
                            })
                    else:
                        if not hist_t:
                            refresh_tasks[tid] = self.config.repeats
                        else:
                            if len(hist_t) <= 2 and _task_entries_unstable_for_reuse(
                                (*selected, *hist_t), task_cap=t_cap_t
                            ):
                                refresh_tasks[tid] = min(self.config.repeats, 2)
                            elif eff_pool_floor is not None and len(hist_t) < eff_pool_floor:
                                refresh_tasks[tid] = (
                                    1 if len(hist_t) >= 2 else max(1, self.config.repeats - len(hist_t))
                                )
                            else:
                                refresh_tasks[tid] = max(1, self.config.repeats - len(hist_t))
                eff_min_pool = self._effective_incumbent_min_pool_reps()
                if (
                    eff_pool_floor is None
                    and is_stochastic
                    and self.config.repeats >= 2
                    and any(len(hist_pool.get(tid, ())) >= eff_min_pool for tid in task_ids)
                    and any(len(hist_pool.get(tid, ())) < eff_min_pool for tid in task_ids)
                ):
                    reused_stable = [
                        e for e in reused_stable
                        if len(hist_pool.get(str(e.get("task") or ""), ())) >= eff_min_pool
                    ]
                    for tid in task_ids:
                        if (
                            tid not in refresh_tasks
                            and len(hist_pool.get(tid, ())) < eff_min_pool
                        ):
                            refresh_tasks[tid] = 1
                if reused_stable and refresh_tasks:
                    return reused_stable, refresh_tasks
        # Partial pooled-refresh reuse (e.g., same-gen relay refreshed 7/8 tasks cleanly while 1 task failed/omitted)
        if self.config.repeats >= 2 and newest_inc_gen_by_task:
            pool_entries_all = [e for tid in task_ids for e in hist_pool.get(tid, ())]
            pool_scored = [bool(e.get("scored_start")) for e in pool_entries_all if "scored_start" in e]
            pool_is_stochastic = bool(pool_scored) and (
                sum(pool_scored) / len(pool_scored) < AUTO_FAST_TRACK_KEEP
            )
            pool_max_age = (
                STOCHASTIC_INCUMBENT_REUSE_MAX_AGE if pool_is_stochastic else INCUMBENT_REUSE_MAX_AGE_ROUNDS
            )
            min_needed = max(
                self.config.repeats,
                self._effective_incumbent_min_pool_reps(),
                int(min_pool_reps or 0),
            )
            partial_reused: list[dict[str, Any]] = []
            partial_refresh: dict[str, int] = {}
            for tid in task_ids:
                hist_t = hist_pool.get(tid, ())
                t_gen = newest_inc_gen_by_task.get(tid)
                live_recent_t = (
                    _recent_live_episodes_after(
                        view, after_generation=t_gen, current_generation=generation
                    )
                    if (pool_is_stochastic and t_gen is not None)
                    else []
                )
                t_cap_pr = getattr(getattr(getattr(self, "suite", None), "gates", None), "task_cap", None)
                is_fresh_pooled = (
                    t_gen is not None
                    and (generation - t_gen) <= pool_max_age
                    and len(hist_t) >= min_needed
                    and not _task_entries_unstable_for_reuse(hist_t, task_cap=t_cap_pr)
                    and not _stale_tps_stochastic_reuse_triggered(hist_t, live_recent_t)
                )
                if is_fresh_pooled:
                    for rep_idx, entry in enumerate(hist_t[: self.config.repeats]):
                        partial_reused.append({
                            **{k: v for k, v in entry.items() if k != "relay_stage"},
                            "role": "incumbent",
                            "candidate": None,
                            "replicate": rep_idx,
                            "reused": True,
                            "reused_from_generation": t_gen,
                        })
                else:
                    partial_refresh[tid] = 1 if len(hist_t) >= 2 else self.config.repeats
            if partial_reused and partial_refresh:
                return partial_reused, partial_refresh
        return None

    def _episode_scored_meta(self, episode_id: str | None) -> dict[str, Any] | None:
        if not episode_id:
            return None
        try:
            with Ledger(self.ledger_path) as ledger:
                for ev in reversed(ledger.events(str(episode_id))):
                    if ev.kind == "episode_scored" and isinstance(ev.body, Mapping):
                        return dict(ev.body)
        except Exception:
            return None
        return None

    def _v2_probe_workers(self, n_items: int) -> int:
        if n_items <= 1:
            return 1
        conc = max(1, int(getattr(self.config, "concurrency", 4) or 4))
        gov_cap = max(1, int(judge_governor().capacity))
        return max(1, min(n_items, conc, gov_cap))

    @staticmethod
    def _incumbent_probe_pass_rate(incumbent_entries: Sequence[Mapping[str, Any]]) -> float | None:
        rates: list[float] = []
        for entry in incumbent_entries:
            psum = entry.get("probes")
            if not isinstance(psum, Mapping):
                continue
            status = str(psum.get("probe_status") or "").strip().lower()
            if status in ("error", "missing", "skipped_inactive", "not_declared", "skipped_early_exit"):
                continue
            rate = psum.get("probe_pass_rate")
            if isinstance(rate, (int, float)) and not isinstance(rate, bool) and math.isfinite(float(rate)):
                rates.append(max(0.0, min(1.0, float(rate))))
        if not rates:
            return None
        return round(float(sum(rates) / len(rates)), 4)

    @staticmethod
    def _incumbent_active_control_pass_rate(incumbent_entries: Sequence[Mapping[str, Any]]) -> float | None:
        ac_rates: list[float] = []
        ac_totals: list[int] = []
        for entry in incumbent_entries:
            if not isinstance(entry, Mapping):
                continue
            psum = entry.get("probes")
            if not isinstance(psum, Mapping):
                continue
            status = str(psum.get("probe_status") or psum.get("status") or "").strip().lower()
            if status in ("error", "missing", "skipped_inactive", "not_declared", "skipped_early_exit"):
                continue
            _acp, ac_tot, ac_r = extract_active_control_info(psum)
            if ac_tot is not None:
                ac_totals.append(ac_tot)
            if ac_r is not None:
                ac_rates.append(ac_r)
        if ac_totals and max(ac_totals) <= 0:
            return None
        if not ac_rates:
            return None
        return round(float(sum(ac_rates) / len(ac_rates)), 4)

    @staticmethod
    def _probe_triggers_early_exit(psum: Mapping[str, Any] | None, *, strict_mode: bool) -> bool:
        if not isinstance(psum, Mapping):
            return False
        status = str(psum.get("probe_status") or "").strip().lower()
        if status in ("error", "missing"):
            return True
        return bool(strict_mode and (psum.get("probe_passed") is False or status == "failed"))

    def _resolve_entry_program(
        self,
        entry: Mapping[str, Any],
        harness: Harness | None,
    ) -> tuple[Path | None, tempfile.TemporaryDirectory[str] | None]:
        if (
            (entry.get("scored_start") or is_zvp_compute_skip(entry))
            and harness is not None
            and (harness.root / "template" / "predictor.py").is_file()
        ):
            return harness.root / "template", None
        if entry.get("predictions"):
            traj_dir = Path(str(entry["predictions"])).parent
            scored_meta = self._episode_scored_meta(entry.get("episode") or source_incumbent_episode_id(entry))
            if scored_meta is not None and (traj_dir / "workspace.tar.gz").is_file():
                temp_dir_obj = tempfile.TemporaryDirectory(prefix="v2-probe-", dir=scratch_root())
                try:
                    h_mods_dir = _harness_modules_dir_of(getattr(harness, "root", None))
                    if h_mods_dir is not None:
                        resolved = extract_submission(
                            traj_dir,
                            scored_meta,
                            Path(temp_dir_obj.name) / "program",
                            harness_modules_dir=h_mods_dir,
                        )
                    else:
                        resolved = extract_submission(
                            traj_dir,
                            scored_meta,
                            Path(temp_dir_obj.name) / "program",
                        )
                    return resolved, temp_dir_obj
                except Exception:
                    temp_dir_obj.cleanup()
                    return None, None
        return None, None

    def _run_entry_v2_probe_and_diag(
        self,
        task: TaskSpec,
        entry: dict[str, Any],
        ev: Evaluation,
        harness: Harness | None,
        *,
        runtime: Any,
        model_context: Any,
        need_diag: bool,
        need_probe: bool,
        require_diags: bool,
        non_fatal_probe: bool = False,
        should_skip_probe: Callable[[], bool] | None = None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        bench = self.benches[task.id]
        zvp_unstarted = is_zvp_compute_skip(entry) and not entry.get("scored_start")
        need_prog_for_diag = (
            need_diag
            and (zvp_unstarted or (ev.raw_predicted is None and int(np.sum(ev.clipped)) > 0))
        )
        skip_probe = bool(need_probe and should_skip_probe is not None and should_skip_probe())
        effective_need_probe = bool(need_probe and not skip_probe)
        resolved_prog: Path | None = None
        temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
        if need_prog_for_diag or effective_need_probe:
            resolved_prog, temp_dir_obj = self._resolve_entry_program(entry, harness)
        dsum: dict[str, Any] | None = None
        psum: dict[str, Any] | None = None
        try:
            if need_diag:
                eval_for_diag: Evaluation = ev
                rejudge_error: str | None = None
                if need_prog_for_diag:
                    if runtime is None:
                        rejudge_error = "diagnostic_sandbox_unavailable"
                    elif resolved_prog is None:
                        rejudge_error = "diagnostic_program_unavailable"
                    else:
                        try:
                            extra = {"model_context": model_context} if model_context is not None else {}
                            _, fresh_ev = _call_judge_program(
                                judge_program,
                                bench,
                                resolved_prog,
                                SCORED_STAGE,
                                runtime,
                                limits=self.config.limits,
                                cancel=self.cancel,
                                check_runtime_diagnostics=False,
                                **extra,
                            )
                            eval_for_diag = fresh_ev
                        except Cancelled:
                            raise
                        except Exception as exc:
                            rejudge_error = f"diagnostic_rejudge_{type(exc).__name__}"
                if rejudge_error is not None and require_diags:
                    dsum = {
                        "count": len(getattr(task, "diagnostics", ()) or ()),
                        "passed": False,
                        "violation_rate": None,
                        "diagnostic_status": "error",
                        "error": rejudge_error,
                    }
                else:
                    dsum = evaluate_program_diagnostics(bench, eval_for_diag)
            if skip_probe:
                psum = {
                    "total": len(getattr(task, "probes", ()) or ()),
                    "evaluated": 0,
                    "passed_count": 0,
                    "failed_count": 0,
                    "skipped_count": 0,
                    "probe_passed": None,
                    "probe_pass_rate": None,
                    "probe_status": "skipped_early_exit",
                    "failed_probes": [],
                }
            elif effective_need_probe:
                if runtime is None:
                    psum = None if non_fatal_probe else probe_failure_summary(bench, "probe_sandbox_unavailable")
                elif resolved_prog is None:
                    psum = None if non_fatal_probe else probe_failure_summary(bench, "probe_program_unavailable")
                else:
                    probe_base_eval = None if zvp_unstarted else ev
                    try:
                        psum = run_program_counterfactual_probes(
                            bench,
                            resolved_prog,
                            SCORED_STAGE,
                            runtime,
                            limits=self.config.limits,
                            base_evaluation=probe_base_eval,
                            sample_size=32,
                            cancel=self.cancel,
                            model_context=model_context,
                        )
                    except Cancelled:
                        raise
                    except SandboxUnavailable:
                        psum = None if non_fatal_probe else probe_failure_summary(bench, "probe_sandbox_unavailable")
                    except Exception as exc:
                        psum = (
                            None
                            if non_fatal_probe
                            else probe_failure_summary(bench, f"probe_error_{type(exc).__name__}")
                        )
                    if psum is None and not non_fatal_probe:
                        psum = probe_failure_summary(bench, "probe_missing_result")
        finally:
            if temp_dir_obj is not None:
                temp_dir_obj.cleanup()
        return dsum, psum

    @staticmethod
    def _entry_program_digest(entry: Mapping[str, Any], harness: Harness | None = None) -> str:
        """Resolve program digest for probe deduplication, including ``scored_start``/``kept_start`` templates."""

        prog_dig = str(entry.get("program_digest") or "").strip()
        if prog_dig:
            return prog_dig
        if (
            entry.get("scored_start") or entry.get("kept_start") or is_zvp_compute_skip(entry)
        ) and harness is not None:
            h_root = getattr(harness, "root", None)
            if isinstance(h_root, Path) and (h_root / "template" / "predictor.py").is_file():
                with contextlib.suppress(OSError, ValueError):
                    return str(
                        submission_digest_of(
                            h_root / "template",
                            harness_modules_dir=_harness_modules_dir_of(h_root),
                        )
                        or ""
                    )
        return ""

    def _cache_scored_probe(self, task_id: str, prog_dig: str, psum: Mapping[str, Any] | None) -> None:
        """Store a valid ``SCORED_STAGE`` probe summary in ``self._scored_probe_cache``."""

        if not task_id or not prog_dig or not isinstance(psum, Mapping):
            return
        status = str(psum.get("probe_status") or psum.get("status") or "").strip().lower()
        if status in ("error", "missing", "skipped_early_exit"):
            return
        lock = getattr(self, "_cache_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            cache = getattr(self, "_scored_probe_cache", None)
            if cache is None:
                cache = {}
                self._scored_probe_cache = cache
            key = (task_id, prog_dig)
            if key in cache:
                cache.pop(key, None)
            elif len(cache) >= _MAX_SCORED_PROBE_CACHE:
                cache.pop(next(iter(cache)), None)
            cache[key] = dict(psum)

    def _prefetch_round_v2_metadata(
        self,
        run_id: str,
        generation: int,
        candidates: Sequence[dict[str, Any]],
        entries: Sequence[dict[str, Any]],
        incumbent_harness: Harness | None = None,
        *,
        include_incumbent_probes: bool = False,
    ) -> dict[tuple[str, str], dict[str, Any]]:
        """Run missing post-round counterfactual probes & clipped diagnostics concurrently across all candidates.

        Deduplicates probe executions by ``(task_id, program_digest)`` across candidates, replicates, and prior
        ``SCORED_STAGE`` template/relay probe evaluations via ``self._scored_probe_cache``; caps worker
        concurrency via ``min(concurrency, judge_governor().capacity)``; and early-exits remaining probe jobs
        for any candidate already guaranteed to fail (strict failure or probe error).
        """

        suite_obj = getattr(self, "suite", None)
        gates_obj = getattr(suite_obj, "gates", None)
        require_probes = bool(getattr(gates_obj, "require_probes", False)) if gates_obj is not None else False
        min_probe_rate = getattr(gates_obj, "min_probe_pass_rate", None)
        strict_mode = require_probes and (min_probe_rate is None)
        require_diags = (
            getattr(gates_obj, "max_diagnostic_violation_rate", None) is not None
            if gates_obj is not None
            else False
        )
        cache_lock = getattr(self, "_cache_lock", None)
        with cache_lock if cache_lock is not None else contextlib.nullcontext():
            scored_cache = getattr(self, "_scored_probe_cache", None) or {}
            shared_probe_cache: dict[tuple[str, str], dict[str, Any]] = {
                k: dict(v) for k, v in scored_cache.items()
            }
        tasks_by_id = {t.id: t for t in self.tasks}
        cand_by_name = {c["name"]: c for c in candidates}
        pruned_cands = {
            str(e.get("candidate") or "")
            for e in entries
            if e.get("status") == "pruned" and e.get("candidate")
        }

        # Seed cache from entries that already carry probe summaries (e.g. fast-track or prior cached runs).
        doomed_candidates: set[str] = set()
        for entry in entries:
            tid = str(entry.get("task") or "")
            psum = entry.get("probes")
            if isinstance(psum, Mapping):
                e_role = entry.get("role")
                e_harness = (
                    cand_by_name[str(entry.get("candidate") or "")].get("harness")
                    if e_role == "candidate" and str(entry.get("candidate") or "") in cand_by_name
                    else (incumbent_harness if e_role == "incumbent" else None)
                )
                prog_dig = self._entry_program_digest(entry, e_harness)
                if tid and prog_dig:
                    shared_probe_cache.setdefault((tid, prog_dig), dict(psum))
                    self._cache_scored_probe(tid, prog_dig, psum)
                if (
                    entry.get("role") == "candidate"
                    and entry.get("candidate")
                    and self._probe_triggers_early_exit(psum, strict_mode=strict_mode)
                ):
                    doomed_candidates.add(str(entry["candidate"]))

        # Deduplicate probe jobs by (task_id, program_digest); track diagnostic-only jobs separately.
        probe_jobs: dict[tuple[str, str], dict[str, Any]] = {}
        diag_only_jobs: list[dict[str, Any]] = []
        need_runtime = False
        unique_counter = 0

        for entry in entries:
            if not usable(entry):
                continue
            tid = str(entry.get("task") or "")
            task = tasks_by_id.get(tid)
            if task is None:
                continue
            role = entry.get("role")
            cname = str(entry.get("candidate") or "") if role == "candidate" else ""
            if role == "candidate":
                if cname not in cand_by_name or cname in pruned_cands:
                    continue
                harness = cand_by_name[cname].get("harness")
            elif role == "incumbent":
                harness = incumbent_harness
            else:
                continue

            has_probes = bool(getattr(task, "probes", None))
            has_diags = bool(getattr(task, "diagnostics", None))
            if not has_probes and not has_diags:
                continue
            prog_dig = self._entry_program_digest(entry, harness)
            need_diag = bool(has_diags and not isinstance(entry.get("diagnostics"), Mapping))
            wants_probe = bool(
                has_probes
                and require_probes
                and (role == "candidate" or min_probe_rate is not None or include_incumbent_probes)
            )
            need_probe = bool(
                wants_probe
                and not isinstance(entry.get("probes"), Mapping)
                and not (prog_dig and (tid, prog_dig) in shared_probe_cache)
            )
            if not need_diag and not need_probe:
                if (
                    wants_probe
                    and prog_dig
                    and (tid, prog_dig) in shared_probe_cache
                    and not isinstance(entry.get("probes"), Mapping)
                ):
                    entry["probes"] = dict(shared_probe_cache[(tid, prog_dig)])
                continue
            if (
                wants_probe
                and prog_dig
                and (tid, prog_dig) in shared_probe_cache
                and not isinstance(entry.get("probes"), Mapping)
            ):
                entry["probes"] = dict(shared_probe_cache[(tid, prog_dig)])
            try:
                ev = self._evaluation(entry)
            except (OSError, ValueError, KeyError, TypeError):
                if role == "incumbent":
                    continue
                raise
            if need_probe or (need_diag and ev.raw_predicted is None and int(np.sum(ev.clipped)) > 0):
                need_runtime = True
            if need_probe:
                if prog_dig:
                    job_key = (tid, prog_dig)
                else:
                    unique_counter += 1
                    job_key = (tid, f"__anon_{unique_counter}")
                job = probe_jobs.get(job_key)
                if job is None:
                    job = {
                        "task": task,
                        "key": (tid, prog_dig) if prog_dig else None,
                        "primary_entry": entry,
                        "primary_ev": ev,
                        "primary_harness": harness,
                        "primary_need_diag": need_diag,
                        "entries": [entry],
                        "owner_candidates": {cname} if cname else set(),
                        "has_candidate": role == "candidate",
                        "has_incumbent": role == "incumbent",
                    }
                    probe_jobs[job_key] = job
                else:
                    job["entries"].append(entry)
                    if cname:
                        job["owner_candidates"].add(cname)
                    if role == "candidate":
                        job["has_candidate"] = True
                        if job["primary_harness"] is None and harness is not None:
                            job["primary_harness"] = harness
                            job["primary_entry"] = entry
                            job["primary_ev"] = ev
                    if role == "incumbent":
                        job["has_incumbent"] = True
                    if need_diag:
                        diag_only_jobs.append({
                            "task": task,
                            "entry": entry,
                            "ev": ev,
                            "harness": harness,
                            "require_diags": require_diags if role == "candidate" else False,
                        })
            elif need_diag:
                diag_only_jobs.append({
                    "task": task,
                    "entry": entry,
                    "ev": ev,
                    "harness": harness,
                    "require_diags": require_diags if role == "candidate" else False,
                })

        if not probe_jobs and not diag_only_jobs:
            return shared_probe_cache

        runtime: Any = None
        model_context: Any = None
        if need_runtime:
            with contextlib.suppress(SandboxUnavailable, OSError):
                runtime = discover_runtime()
            model_context = self._ensure_model_context(run_id, generation=generation)

        state_lock = threading.Lock()
        all_probe_jobs = list(probe_jobs.values())
        workers = self._v2_probe_workers(len(all_probe_jobs) + len(diag_only_jobs))

        def _run_probe_job(job: dict[str, Any]) -> None:
            owners: set[str] = job["owner_candidates"]
            need_for_inc = bool(job["has_incumbent"])
            non_fatal = not job["has_candidate"]

            def _should_skip() -> bool:
                if non_fatal or need_for_inc or not owners:
                    return False
                with state_lock:
                    return owners.issubset(doomed_candidates)

            dsum, psum = self._run_entry_v2_probe_and_diag(
                job["task"],
                job["primary_entry"],
                job["primary_ev"],
                job["primary_harness"],
                runtime=runtime,
                model_context=model_context,
                need_diag=bool(job["primary_need_diag"]),
                need_probe=True,
                require_diags=(require_diags if job["has_candidate"] else False),
                non_fatal_probe=non_fatal,
                should_skip_probe=_should_skip,
            )
            with state_lock:
                if dsum is not None:
                    job["primary_entry"]["diagnostics"] = dsum
                if psum is not None:
                    if job["key"] is not None and psum.get("probe_status") != "skipped_early_exit":
                        shared_probe_cache[job["key"]] = dict(psum)
                        self._cache_scored_probe(job["key"][0], job["key"][1], psum)
                    for target_entry in job["entries"]:
                        target_entry["probes"] = dict(psum)
                    if job["has_candidate"] and self._probe_triggers_early_exit(psum, strict_mode=strict_mode):
                        doomed_candidates.update(owners)

        def _run_diag_job(djob: dict[str, Any]) -> None:
            dsum, _ = self._run_entry_v2_probe_and_diag(
                djob["task"],
                djob["entry"],
                djob["ev"],
                djob["harness"],
                runtime=runtime,
                model_context=model_context,
                need_diag=True,
                need_probe=False,
                require_diags=bool(djob.get("require_diags", require_diags)),
            )
            if dsum is not None:
                with state_lock:
                    djob["entry"]["diagnostics"] = dsum

        if workers <= 1:
            for job in all_probe_jobs:
                _run_probe_job(job)
            for djob in diag_only_jobs:
                _run_diag_job(djob)
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="v2-probes") as pool:
                futures = [
                    *[pool.submit(_run_probe_job, job) for job in all_probe_jobs],
                    *[pool.submit(_run_diag_job, djob) for djob in diag_only_jobs],
                ]
                try:
                    for fut in as_completed(futures):
                        fut.result()
                except BaseException:
                    cancel_ev = getattr(self, "cancel", None)
                    if cancel_ev is not None:
                        cancel_ev.set()
                    for fut in futures:
                        fut.cancel()
                    raise

        return shared_probe_cache

    def _task_pair_v2_metadata(
        self,
        task: TaskSpec,
        own_entries: Sequence[dict[str, Any]],
        own_evals: Sequence[Evaluation],
        candidate_harness: Harness | None,
        *,
        run_id: str,
        generation: int,
        incumbent_entries: Sequence[Mapping[str, Any]] = (),
        shared_probe_cache: dict[tuple[str, str], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Collect or evaluate v2 counterfactual probes & pre-clip diagnostics on ``SCORED_STAGE``."""

        has_probes = bool(getattr(task, "probes", None))
        has_diags = bool(getattr(task, "diagnostics", None))
        suite_obj = getattr(self, "suite", None)
        gates_obj = getattr(suite_obj, "gates", None)
        require_probes = (
            bool(getattr(gates_obj, "require_probes", False)) if gates_obj is not None else True
        )
        min_probe_rate = getattr(gates_obj, "min_probe_pass_rate", None)
        strict_mode = require_probes and (min_probe_rate is None)
        require_diags = (
            getattr(gates_obj, "max_diagnostic_violation_rate", None) is not None
            if gates_obj is not None
            else True
        )
        inc_probe_rate = self._incumbent_probe_pass_rate(incumbent_entries) if has_probes else None
        inc_ac_rate = self._incumbent_active_control_pass_rate(incumbent_entries) if has_probes else None
        inc_diag_rec = (
            self._incumbent_diagnostics_by_task({task.id: incumbent_entries}).get(task.id)
            if (has_diags and incumbent_entries)
            else None
        )
        inc_diag_rate = (
            finite_float(inc_diag_rec.get("violation_rate"))
            if isinstance(inc_diag_rec, Mapping)
            else None
        )
        inc_diag_status = (
            str(inc_diag_rec.get("diagnostic_status"))
            if isinstance(inc_diag_rec, Mapping) and inc_diag_rec.get("diagnostic_status")
            else None
        )
        inc_ep_vrs_raw = tuple(
            self._entry_diagnostic_violation_rate(e) for e in incumbent_entries
        )
        inc_ep_vrs: tuple[float | None, ...] = (
            inc_ep_vrs_raw if any(v is not None for v in inc_ep_vrs_raw) else ()
        )
        if not has_probes and not has_diags:
            return {
                "probe_passed": None,
                "probe_pass_rate": None,
                "probe_status": "not_declared",
                "incumbent_probe_pass_rate": None,
                "incumbent_active_control_pass_rate": None,
                "active_control_pass_rate": None,
                "active_control_total": None,
                "diagnostic_violation_rate": None,
                "diagnostic_status": "not_declared",
                "incumbent_diagnostic_violation_rate": None,
                "incumbent_diagnostic_status": None,
                "incumbent_episode_violation_rates": inc_ep_vrs,
                "failed_probes": (),
            }

        probe_cache: dict[tuple[str, str], dict[str, Any]] = (
            shared_probe_cache if shared_probe_cache is not None else {}
        )
        for entry in own_entries:
            psum_existing = entry.get("probes")
            prog_dig = str(entry.get("program_digest") or "")
            if isinstance(psum_existing, Mapping) and prog_dig:
                probe_cache.setdefault((task.id, prog_dig), dict(psum_existing))

        # Identify work items that still need diagnostics and/or probes, deduplicating probes by (task_id, digest).
        work_jobs: list[dict[str, Any]] = []
        probe_group_by_dig: dict[str, dict[str, Any]] = {}
        need_runtime = False

        for entry, ev in zip(own_entries, own_evals, strict=True):
            need_diag = bool(has_diags and not isinstance(entry.get("diagnostics"), Mapping))
            prog_dig = str(entry.get("program_digest") or "")
            if has_probes and not isinstance(entry.get("probes"), Mapping) and prog_dig:
                cached_p = probe_cache.get((task.id, prog_dig))
                if cached_p is not None:
                    entry["probes"] = dict(cached_p)
            need_probe = bool(
                has_probes
                and require_probes
                and not isinstance(entry.get("probes"), Mapping)
            )
            if not need_diag and not need_probe:
                continue
            if need_probe or (need_diag and ev.raw_predicted is None and int(np.sum(ev.clipped)) > 0):
                need_runtime = True
            if need_probe and prog_dig:
                existing_grp = probe_group_by_dig.get(prog_dig)
                if existing_grp is not None:
                    existing_grp["probe_targets"].append(entry)
                    if need_diag:
                        work_jobs.append({
                            "entry": entry,
                            "ev": ev,
                            "need_diag": True,
                            "need_probe": False,
                            "prog_dig": "",
                            "probe_targets": [],
                        })
                    continue
                job = {
                    "entry": entry,
                    "ev": ev,
                    "need_diag": need_diag,
                    "need_probe": True,
                    "prog_dig": prog_dig,
                    "probe_targets": [entry],
                }
                probe_group_by_dig[prog_dig] = job
                work_jobs.append(job)
            else:
                work_jobs.append({
                    "entry": entry,
                    "ev": ev,
                    "need_diag": need_diag,
                    "need_probe": need_probe,
                    "prog_dig": prog_dig,
                    "probe_targets": [entry] if need_probe else [],
                })

        if work_jobs:
            runtime: Any = None
            model_context: Any = None
            if need_runtime:
                with contextlib.suppress(SandboxUnavailable, OSError):
                    runtime = discover_runtime()
                model_context = self._ensure_model_context(run_id, generation=generation)

            early_stop = threading.Event()
            if any(
                self._probe_triggers_early_exit(e.get("probes"), strict_mode=strict_mode)
                for e in own_entries
            ):
                early_stop.set()
            job_lock = threading.Lock()

            def _exec_job(job: dict[str, Any]) -> None:
                dsum, psum = self._run_entry_v2_probe_and_diag(
                    task,
                    job["entry"],
                    job["ev"],
                    candidate_harness,
                    runtime=runtime,
                    model_context=model_context,
                    need_diag=bool(job["need_diag"]),
                    need_probe=bool(job["need_probe"]),
                    require_diags=require_diags,
                    should_skip_probe=early_stop.is_set,
                )
                with job_lock:
                    if dsum is not None:
                        job["entry"]["diagnostics"] = dsum
                    if psum is not None:
                        if job["prog_dig"] and psum.get("probe_status") != "skipped_early_exit":
                            probe_cache[(task.id, job["prog_dig"])] = dict(psum)
                        for tgt in job["probe_targets"]:
                            tgt["probes"] = dict(psum)
                        if self._probe_triggers_early_exit(psum, strict_mode=strict_mode):
                            early_stop.set()

            workers = self._v2_probe_workers(len(work_jobs))
            if workers <= 1:
                for job in work_jobs:
                    _exec_job(job)
            else:
                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="v2-task-probes") as pool:
                    futures = [pool.submit(_exec_job, job) for job in work_jobs]
                    try:
                        for fut in as_completed(futures):
                            fut.result()
                    except BaseException:
                        cancel_ev = getattr(self, "cancel", None)
                        if cancel_ev is not None:
                            cancel_ev.set()
                        for pending_fut in futures:
                            pending_fut.cancel()
                        raise

        bench = self.benches[task.id]
        diag_rates: list[float] = []
        diag_errors: list[str] = []
        diag_skipped_empty_count = 0
        probe_evals: list[dict[str, Any]] = []
        skipped_inactive_count = 0
        skipped_early_exit_count = 0
        bench_stage_size: int | None = None
        if has_diags:
            with contextlib.suppress(Exception):
                bench_stage_size = int(bench.stage(SCORED_STAGE).size)

        for entry in own_entries:
            if has_diags:
                dsum = entry.get("diagnostics") if isinstance(entry.get("diagnostics"), Mapping) else None
                if isinstance(dsum, Mapping):
                    d_st = str(dsum.get("diagnostic_status") or dsum.get("status") or "").strip().lower()
                    if d_st in ("error", "missing") or dsum.get("error"):
                        diag_errors.append(str(dsum.get("error") or d_st or "error"))
                    elif d_st == "skipped_empty":
                        raw_orig = dsum.get("stage_origins")
                        d_orig = (
                            int(raw_orig)
                            if isinstance(raw_orig, (int, float)) and not isinstance(raw_orig, bool)
                            else None
                        )
                        if (d_orig is not None and d_orig > 0) or (
                            bench_stage_size is not None and bench_stage_size > 0
                        ):
                            diag_errors.append("diagnostic_skipped_empty_nonempty_stage")
                        else:
                            diag_skipped_empty_count += 1
                    else:
                        vr = dsum.get("violation_rate")
                        if isinstance(vr, (int, float)) and not isinstance(vr, bool) and math.isfinite(float(vr)):
                            diag_rates.append(float(vr))
                        else:
                            diag_errors.append("diagnostic_missing_rate")
                else:
                    diag_errors.append("diagnostic_missing")

            if has_probes:
                psum = entry.get("probes") if isinstance(entry.get("probes"), Mapping) else None
                if isinstance(psum, Mapping):
                    if psum.get("probe_status") == "skipped_early_exit":
                        skipped_early_exit_count += 1
                    elif psum.get("probe_passed") is not None:
                        probe_evals.append(dict(psum))
                    else:
                        is_skipped_inactive = (
                            psum.get("probe_status") == "skipped_inactive"
                            or (
                                int(psum.get("total") or 0) > 0
                                and int(psum.get("evaluated") or 0) == 0
                                and int(psum.get("skipped_count") or 0) > 0
                                and not psum.get("failed_probes")
                            )
                        )
                        if is_skipped_inactive:
                            skipped_inactive_count += 1
                        elif require_probes:
                            probe_evals.append(probe_failure_summary(bench, "probe_missing_result"))
                elif require_probes:
                    probe_evals.append(probe_failure_summary(bench, "probe_missing_result"))

        if not has_diags:
            diag_rate: float | None = None
            diag_status = "not_declared"
        elif diag_errors:
            diag_rate = max(diag_rates) if diag_rates else None
            diag_status = "error"
        elif diag_rates:
            diag_rate = float(sum(diag_rates) / len(diag_rates))
            diag_status = "ok"
        elif diag_skipped_empty_count > 0 and diag_skipped_empty_count == len(own_entries):
            diag_rate = None
            diag_status = "skipped_empty"
        else:
            diag_rate = None
            diag_status = "missing"

        if not has_probes:
            return {
                "probe_passed": None,
                "probe_pass_rate": None,
                "probe_status": "not_declared",
                "incumbent_probe_pass_rate": None,
                "incumbent_active_control_pass_rate": None,
                "active_control_pass_rate": None,
                "active_control_total": None,
                "diagnostic_violation_rate": diag_rate,
                "diagnostic_status": diag_status,
                "incumbent_diagnostic_violation_rate": inc_diag_rate,
                "incumbent_diagnostic_status": inc_diag_status,
                "incumbent_episode_violation_rates": inc_ep_vrs,
                "failed_probes": (),
            }
        if not probe_evals:
            if skipped_early_exit_count > 0 and skipped_early_exit_count + skipped_inactive_count == len(own_entries):
                return {
                    "probe_passed": None,
                    "probe_pass_rate": None,
                    "probe_status": "skipped_early_exit",
                    "incumbent_probe_pass_rate": inc_probe_rate,
                    "incumbent_active_control_pass_rate": inc_ac_rate,
                    "active_control_pass_rate": None,
                    "active_control_total": None,
                    "diagnostic_violation_rate": diag_rate,
                    "diagnostic_status": diag_status,
                    "incumbent_diagnostic_violation_rate": inc_diag_rate,
                    "incumbent_diagnostic_status": inc_diag_status,
                    "incumbent_episode_violation_rates": inc_ep_vrs,
                    "failed_probes": (),
                }
            if skipped_inactive_count > 0 and skipped_inactive_count == len(own_entries):
                return {
                    "probe_passed": None,
                    "probe_pass_rate": None,
                    "probe_status": "skipped_inactive",
                    "incumbent_probe_pass_rate": inc_probe_rate,
                    "incumbent_active_control_pass_rate": inc_ac_rate,
                    "active_control_pass_rate": None,
                    "active_control_total": None,
                    "diagnostic_violation_rate": diag_rate,
                    "diagnostic_status": diag_status,
                    "incumbent_diagnostic_violation_rate": inc_diag_rate,
                    "incumbent_diagnostic_status": inc_diag_status,
                    "incumbent_episode_violation_rates": inc_ep_vrs,
                    "failed_probes": (),
                }
            if require_probes:
                return {
                    "probe_passed": False,
                    "probe_pass_rate": 0.0,
                    "probe_status": "missing",
                    "incumbent_probe_pass_rate": inc_probe_rate,
                    "incumbent_active_control_pass_rate": inc_ac_rate,
                    "active_control_pass_rate": None,
                    "active_control_total": None,
                    "diagnostic_violation_rate": diag_rate,
                    "diagnostic_status": diag_status,
                    "incumbent_diagnostic_violation_rate": inc_diag_rate,
                    "incumbent_diagnostic_status": inc_diag_status,
                    "incumbent_episode_violation_rates": inc_ep_vrs,
                    "failed_probes": ("probe_missing",),
                }
            return {
                "probe_passed": None,
                "probe_pass_rate": None,
                "probe_status": "missing",
                "incumbent_probe_pass_rate": inc_probe_rate,
                "incumbent_active_control_pass_rate": inc_ac_rate,
                "active_control_pass_rate": None,
                "active_control_total": None,
                "diagnostic_violation_rate": diag_rate,
                "diagnostic_status": diag_status,
                "incumbent_diagnostic_violation_rate": inc_diag_rate,
                "incumbent_diagnostic_status": inc_diag_status,
                "incumbent_episode_violation_rates": inc_ep_vrs,
                "failed_probes": (),
            }
        probe_passed = all(bool(item["probe_passed"]) for item in probe_evals)
        rates = [
            float(item["probe_pass_rate"])
            for item in probe_evals
            if isinstance(item.get("probe_pass_rate"), (int, float))
            and not isinstance(item.get("probe_pass_rate"), bool)
            and math.isfinite(float(item["probe_pass_rate"]))
        ]
        probe_pass_rate = round(float(sum(rates) / len(rates)), 4) if rates else None
        ac_totals: list[int] = []
        ac_rates: list[float] = []
        for item in probe_evals:
            _ac_p, ac_tot, ac_r = extract_active_control_info(item)
            if ac_tot is not None:
                ac_totals.append(ac_tot)
            if ac_r is not None:
                ac_rates.append(ac_r)
        active_control_total: int | None = max(ac_totals) if ac_totals else None
        active_control_pass_rate: float | None = (
            None
            if (active_control_total is not None and active_control_total <= 0)
            else (round(float(sum(ac_rates) / len(ac_rates)), 4) if ac_rates else None)
        )
        failed_probes = tuple(sorted({
            str(fn)
            for item in probe_evals
            for fn in (item.get("failed_probes") or ())
            if str(fn)
        }))
        probe_status = (
            "passed"
            if probe_passed
            else ("error" if any(item.get("probe_status") == "error" for item in probe_evals) else "failed")
        )
        return {
            "probe_passed": probe_passed,
            "probe_pass_rate": probe_pass_rate,
            "probe_status": probe_status,
            "incumbent_probe_pass_rate": inc_probe_rate,
            "incumbent_active_control_pass_rate": inc_ac_rate,
            "active_control_pass_rate": active_control_pass_rate,
            "active_control_total": active_control_total,
            "diagnostic_violation_rate": diag_rate,
            "diagnostic_status": diag_status,
            "incumbent_diagnostic_violation_rate": inc_diag_rate,
            "incumbent_diagnostic_status": inc_diag_status,
            "incumbent_episode_violation_rates": inc_ep_vrs,
            "failed_probes": failed_probes,
        }

    @staticmethod
    def _entry_diagnostic_violation_rate(entry: Mapping[str, Any]) -> float | None:
        """Extract a single episode entry's finite diagnostic violation rate if declared & valid."""

        if not isinstance(entry, Mapping):
            return None
        dsum = entry.get("diagnostics")
        if not isinstance(dsum, Mapping):
            return None
        st = str(dsum.get("diagnostic_status") or dsum.get("status") or "").strip().lower()
        if st in ("not_declared", "skipped_empty", "error", "missing") or dsum.get("error"):
            return None
        vr = finite_float(dsum.get("violation_rate"))
        if vr is None:
            vr = finite_float(dsum.get("max_violation_rate"))
        return vr

    @staticmethod
    def _incumbent_active_control_summary(
        incumbent_entries_by_task: Mapping[str, Sequence[Mapping[str, Any]]],
        task_groups: Mapping[str, str] | None = None,
    ) -> tuple[float | None, dict[str, float], dict[str, dict[str, Any]]]:
        """Extract incumbent overall & per-group ``active_control_pass_rate`` and per-task probe summaries."""

        per_task: dict[str, dict[str, Any]] = {}
        ac_by_task: dict[str, float] = {}
        for tid, entries in incumbent_entries_by_task.items():
            p_rates: list[float] = []
            ac_rates: list[float] = []
            ac_totals: list[int] = []
            for entry in entries:
                if not isinstance(entry, Mapping):
                    continue
                psum = entry.get("probes")
                if not isinstance(psum, Mapping):
                    continue
                st = str(psum.get("probe_status") or psum.get("status") or "").strip().lower()
                if st in ("error", "missing", "skipped_inactive", "not_declared", "skipped_early_exit"):
                    continue
                pr = finite_float(psum.get("probe_pass_rate"))
                if pr is not None:
                    p_rates.append(max(0.0, min(1.0, pr)))
                _acp, ac_tot, ac_r = extract_active_control_info(psum)
                if ac_tot is not None:
                    ac_totals.append(ac_tot)
                if ac_r is not None:
                    ac_rates.append(ac_r)
            if p_rates or ac_rates:
                rec: dict[str, Any] = {}
                if p_rates:
                    mr = round(sum(p_rates) / len(p_rates), 4)
                    rec["probe_pass_rate"] = mr
                    rec["probe_passed"] = mr >= 1.0 - 1e-9
                    rec["probe_status"] = "passed" if mr >= 1.0 - 1e-9 else "failed"
                if ac_totals:
                    rec["active_control_total"] = max(ac_totals)
                if ac_rates and (rec.get("active_control_total") is None or rec["active_control_total"] > 0):
                    mac = round(sum(ac_rates) / len(ac_rates), 4)
                    rec["active_control_pass_rate"] = mac
                    ac_by_task[str(tid)] = mac
                per_task[str(tid)] = rec
        inc_ac_agg = round(sum(ac_by_task.values()) / len(ac_by_task), 4) if ac_by_task else None
        group_lists: dict[str, list[float]] = {}
        for tid, ac_r in ac_by_task.items():
            gname = str((task_groups or {}).get(tid) or "").strip()
            if gname:
                group_lists.setdefault(gname, []).append(ac_r)
        inc_group_ac = {g: round(sum(vs) / len(vs), 4) for g, vs in sorted(group_lists.items()) if vs}
        return inc_ac_agg, inc_group_ac, per_task

    @staticmethod
    def _incumbent_diagnostics_by_task(
        incumbent_entries_by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> dict[str, dict[str, Any]]:
        """Extract per-task incumbent diagnostic summaries (including ``skipped_empty`` and ``stage_origins``)."""

        out: dict[str, dict[str, Any]] = {}
        for tid, entries in incumbent_entries_by_task.items():
            rates: list[float] = []
            saw_empty = False
            saw_not_declared = False
            saw_error = False
            origins_vals: list[int] = []
            for entry in entries:
                if not isinstance(entry, Mapping):
                    continue
                dsum = entry.get("diagnostics")
                if not isinstance(dsum, Mapping):
                    continue
                st = str(dsum.get("diagnostic_status") or dsum.get("status") or "").strip().lower()
                raw_o = dsum.get("stage_origins")
                if isinstance(raw_o, (int, float)) and not isinstance(raw_o, bool) and int(raw_o) >= 0:
                    origins_vals.append(int(raw_o))
                if st in ("error", "missing") or dsum.get("error"):
                    saw_error = True
                    vr_err = finite_float(dsum.get("violation_rate"))
                    if vr_err is not None:
                        rates.append(vr_err)
                    continue
                if st == "skipped_empty":
                    saw_empty = True
                    continue
                if st == "not_declared":
                    saw_not_declared = True
                    continue
                vr = finite_float(dsum.get("violation_rate"))
                if vr is not None:
                    rates.append(vr)
            if saw_error:
                rec: dict[str, Any] = {
                    "violation_rate": round(max(rates), 6) if rates else None,
                    "diagnostic_status": "error",
                }
                if origins_vals:
                    rec["stage_origins"] = max(origins_vals)
                out[str(tid)] = rec
            elif rates:
                rec = {"violation_rate": round(max(rates), 6), "diagnostic_status": "ok"}
                if origins_vals:
                    rec["stage_origins"] = max(origins_vals)
                out[str(tid)] = rec
            elif saw_empty:
                rec = {"violation_rate": None, "diagnostic_status": "skipped_empty"}
                if origins_vals:
                    rec["stage_origins"] = max(origins_vals)
                out[str(tid)] = rec
            elif saw_not_declared:
                out[str(tid)] = {"violation_rate": None, "diagnostic_status": "not_declared"}
        return out

    def _evaluate_outer_v2_gates(
        self,
        pairs: Sequence[TaskPair],
        incumbent_entries_by_task: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        task_groups: Mapping[str, str] | None = None,
        incumbent_is_naive_template: bool = False,
        incumbent_template_probes: Mapping[str, Mapping[str, Any] | float | None] | None = None,
        candidate_is_template_only: bool | None = None,
        group_probe_counts: Mapping[str, int] | None = None,
    ) -> CandidateValidityVerdict:
        """Evaluate ``evaluate_candidate_gates`` with incumbent ``active_control_pass_rate`` & ``skipped_empty``."""

        policy = self._gate_policy()
        inc_ac_agg, inc_group_ac, inc_probes_map = self._incumbent_active_control_summary(
            incumbent_entries_by_task, task_groups=task_groups
        )
        inc_diags_map = self._incumbent_diagnostics_by_task(incumbent_entries_by_task)
        eff_group_counts = group_probe_counts or self._pair_group_probe_counts(
            pairs, incumbent_entries_by_task=incumbent_entries_by_task, task_groups=task_groups
        )
        cand_diags_map: dict[str, dict[str, Any]] = {}
        for pair in pairs:
            d_rec: dict[str, Any] = {
                "violation_rate": pair.diagnostic_violation_rate,
                "diagnostic_status": pair.diagnostic_status,
            }
            if pair.task in self.benches:
                with contextlib.suppress(Exception):
                    d_rec["stage_origins"] = int(self.benches[pair.task].stage(SCORED_STAGE).size)
            cand_diags_map[pair.task] = d_rec
        return evaluate_candidate_gates(
            pairs,
            cand_diags_map,
            policy,
            task_groups=task_groups,
            incumbent_probes=inc_probes_map or None,
            incumbent_template_probes=incumbent_template_probes or None,
            candidate_is_template_only=candidate_is_template_only,
            incumbent_active_control_pass_rate=inc_ac_agg,
            incumbent_group_active_control_rates=inc_group_ac or None,
            group_probe_counts=eff_group_counts or None,
            incumbent_diagnostics=inc_diags_map or None,
            incumbent_is_naive_template=incumbent_is_naive_template,
            mode="outer",
        )

    @staticmethod
    def _pair_group_probe_counts(
        pairs: Sequence[TaskPair],
        *,
        incumbent_entries_by_task: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
        task_groups: Mapping[str, str] | None = None,
    ) -> dict[str, int]:
        """Compute exact per-group active-control probe denominators across ``pairs``."""

        counts_by_group: dict[str, list[int]] = {}
        for pair in pairs:
            grp = str((task_groups or {}).get(pair.task) or pair.group or "").strip()
            if not grp:
                continue
            ac_tot = pair.active_control_total
            if (ac_tot is None or ac_tot <= 0) and isinstance(incumbent_entries_by_task, Mapping):
                inc_tots: list[int] = []
                for ent in incumbent_entries_by_task.get(pair.task, ()):
                    if isinstance(ent, Mapping) and isinstance(ent.get("probes"), Mapping):
                        _, t_cnt, _ = extract_active_control_info(ent["probes"])
                        if t_cnt is not None and t_cnt > 0:
                            inc_tots.append(t_cnt)
                if inc_tots:
                    ac_tot = max(inc_tots)
            if isinstance(ac_tot, int) and not isinstance(ac_tot, bool) and ac_tot > 0:
                counts_by_group.setdefault(grp, []).append(ac_tot)
        return {g: int(sum(vals)) for g, vals in sorted(counts_by_group.items()) if vals}

    def _incumbent_template_probes_map(
        self,
        entries: Sequence[Mapping[str, Any]],
        incumbent: Harness,
        *,
        incumbent_entries_by_task: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
        shared_probe_cache: Mapping[tuple[str, str], Mapping[str, Any]] | None = None,
        run_id: str | None = None,
        generation: int = 0,
        snapshot: Snapshot | None = None,
        plan_id: str | None = None,
        lazy_evaluate_missing: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Collect deterministic incumbent template probe summaries per task so pure ``template_only``
        (and bounded-doc) candidates are never vetoed by ephemeral stochastic agent-episode probe ratchets.

        When ``lazy_evaluate_missing=True`` and caches are cold pre-FT, lazily evaluates and caches the
        missing tasks' deterministic incumbent template probes once per ``(task, incumbent_program_digest)``."""

        tpl_entries_by_task: dict[str, list[Mapping[str, Any]]] = {}
        for entry in entries:
            if (
                isinstance(entry, Mapping)
                and entry.get("role") == "incumbent"
                and entry.get("harness") == incumbent.digest
                and bool(entry.get("scored_start"))
                and usable(entry)
                and isinstance(entry.get("probes"), Mapping)
            ):
                tid = str(entry.get("task") or "")
                if tid:
                    tpl_entries_by_task.setdefault(tid, []).append(entry)
        if isinstance(incumbent_entries_by_task, Mapping):
            for tid, t_entries in incumbent_entries_by_task.items():
                if tid in tpl_entries_by_task:
                    continue
                for entry in t_entries:
                    if (
                        isinstance(entry, Mapping)
                        and bool(entry.get("scored_start"))
                        and isinstance(entry.get("probes"), Mapping)
                    ):
                        tpl_entries_by_task.setdefault(str(tid), []).append(entry)
        _, _, out = self._incumbent_active_control_summary(tpl_entries_by_task)
        resolved_tasks: set[str] = set(out.keys())
        for tid, t_entries in tpl_entries_by_task.items():
            if tid in resolved_tasks:
                continue
            for entry in t_entries:
                ep_p = entry.get("probes")
                if isinstance(ep_p, Mapping):
                    st = str(ep_p.get("probe_status") or ep_p.get("status") or "").strip().lower()
                    if st in ("skipped_inactive", "not_declared"):
                        resolved_tasks.add(tid)
                        break
        probe_tasks = [t for t in self.tasks if getattr(t, "probes", None)]
        # Fill any missing tasks from scored deterministic template probe cache when available
        inc_prog_digest: str | None = None
        cache_lock = getattr(self, "_cache_lock", None)
        with cache_lock if cache_lock is not None else contextlib.nullcontext():
            scored_cache_snap = dict(getattr(self, "_scored_probe_cache", None) or {})
        cached_task_ids = {tid for tid, _ in scored_cache_snap}
        if isinstance(shared_probe_cache, Mapping):
            cached_task_ids.update(tid for tid, _ in shared_probe_cache)
        need_cache_lookup = any(t.id not in resolved_tasks for t in probe_tasks) or any(
            t.id not in resolved_tasks and t.id in cached_task_ids for t in self.tasks
        )
        if need_cache_lookup:
            with contextlib.suppress(Exception):
                inc_mod_dir = incumbent.root / "modules"
                with tempfile.TemporaryDirectory(prefix="inc-tpl-dig-", dir=scratch_root()) as tmp_d:
                    inc_prog_digest = snapshot_program(
                        incumbent.root / "template",
                        Path(tmp_d) / "template",
                        harness_modules_dir=(
                            inc_mod_dir if (inc_mod_dir.is_dir() and not inc_mod_dir.is_symlink()) else None
                        ),
                    )
        if inc_prog_digest:
            for task in self.tasks:
                if task.id in resolved_tasks:
                    continue
                psum = None
                if isinstance(shared_probe_cache, Mapping):
                    psum = shared_probe_cache.get((task.id, inc_prog_digest))
                if psum is None:
                    psum = scored_cache_snap.get((task.id, inc_prog_digest))
                if isinstance(psum, Mapping):
                    st = str(psum.get("probe_status") or psum.get("status") or "").strip().lower()
                    if st in ("skipped_inactive", "not_declared"):
                        resolved_tasks.add(task.id)
                    elif st not in ("error", "missing", "skipped_early_exit"):
                        out[task.id] = dict(psum)
                        resolved_tasks.add(task.id)
        if (
            lazy_evaluate_missing
            and run_id is not None
            and snapshot is not None
            and getattr(getattr(self, "suite", None), "gates", None) is not None
            and bool(getattr(self.suite.gates, "require_probes", False))
        ):
            missing_tasks = [t for t in probe_tasks if t.id not in resolved_tasks]
            if missing_tasks:
                try:
                    lazy_pid = digest(
                        {"schema": "ecogym.inc-tpl-probes/1", "plan": plan_id or "", "inc": incumbent.digest}
                    )
                    ft_inc = self._fast_track_templates(
                        run_id,
                        generation,
                        [(incumbent, "incumbent", None)],
                        snapshot,
                        f"{lazy_pid}-inc",
                        tasks=missing_tasks,
                        notify=False,
                    )
                    ft_usable = [e for e in ft_inc if usable(e)]
                    if ft_usable:
                        prefetch_kw = _filter_optional_kwargs(
                            self._prefetch_round_v2_metadata,
                            {"incumbent_harness": incumbent, "include_incumbent_probes": True},
                        )
                        lazy_cache = self._prefetch_round_v2_metadata(
                            run_id, generation, [], ft_usable, **prefetch_kw
                        )
                        with cache_lock if cache_lock is not None else contextlib.nullcontext():
                            scored_cache_after = dict(getattr(self, "_scored_probe_cache", None) or {})
                        for e in ft_usable:
                            tid = str(e.get("task") or "")
                            if not tid or tid in resolved_tasks:
                                continue
                            ep_p = e.get("probes")
                            pdig = str(e.get("program_digest") or inc_prog_digest or "")
                            if not isinstance(ep_p, Mapping) and pdig:
                                ep_p = lazy_cache.get((tid, pdig)) or scored_cache_after.get((tid, pdig))
                            if isinstance(ep_p, Mapping):
                                st = str(ep_p.get("probe_status") or ep_p.get("status") or "").strip().lower()
                                if st in ("skipped_inactive", "not_declared"):
                                    resolved_tasks.add(tid)
                                    for c_dig in {d for d in (inc_prog_digest, pdig) if d}:
                                        self._cache_scored_probe(tid, c_dig, ep_p)
                                elif st not in ("error", "missing", "skipped_early_exit"):
                                    out[tid] = dict(ep_p)
                                    resolved_tasks.add(tid)
                                    for c_dig in {d for d in (inc_prog_digest, pdig) if d}:
                                        self._cache_scored_probe(tid, c_dig, ep_p)
                except Cancelled:
                    raise
                except Exception:
                    pass
        return out

    @staticmethod
    def _active_predictor_modules_added_stats(
        incumbent: Harness,
        candidate_harness: Harness | None,
    ) -> tuple[int, int]:
        """Return ``(verified_predictor_modules_added, new_module_lines)`` for newly added
        non-boilerplate ``scope='predictor'``/``'shared'`` modules actively imported by ``template/``.

        Excludes scaffold boilerplate modules/files, unimported modules, symlinks, and
        ``contract_test.py`` so boilerplate stubs can never inflate ``new_module_lines``.
        """

        if candidate_harness is None:
            return 0, 0
        inc_root = getattr(incumbent, "root", None)
        cand_root = getattr(candidate_harness, "root", None)
        if not isinstance(inc_root, Path) or not isinstance(cand_root, Path):
            return 0, 0
        inc_mods: set[str] = set()
        cand_specs = []
        with contextlib.suppress(Exception):
            inc_mdir = inc_root / "modules"
            if inc_mdir.is_dir() and not inc_mdir.is_symlink():
                inc_loaded, _ = load_modules_isolated_from_dir(inc_mdir)
                inc_mods = {m.id for m in inc_loaded if m.is_predictor_callable}
        with contextlib.suppress(Exception):
            cand_mdir = cand_root / "modules"
            if cand_mdir.is_dir() and not cand_mdir.is_symlink():
                cand_loaded, _ = load_modules_isolated_from_dir(cand_mdir)
                cand_specs = [m for m in cand_loaded if m.is_predictor_callable]
        real_new_specs = []
        for mod_spec in sorted(cand_specs, key=lambda m: m.id):
            if mod_spec.id in inc_mods:
                continue
            entry_path = mod_spec.root / f"{mod_spec.entrypoint_module}.py"
            if entry_path.is_symlink() or not entry_path.is_file():
                continue
            impl_path = mod_spec.root / "impl.py"
            check_files = [entry_path] if entry_path == impl_path else [entry_path, impl_path]
            is_stub = False
            read_ok = False
            for cp in check_files:
                if cp.is_symlink() or not cp.is_file():
                    continue
                try:
                    src_text = cp.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                read_ok = True
                if _is_scaffold_boilerplate_impl(src_text):
                    is_stub = True
                    break
            if not read_ok or is_stub:
                continue
            real_new_specs.append(mod_spec)
        if not real_new_specs:
            return 0, 0
        cand_tpl = cand_root / "template"
        if not cand_tpl.is_dir():
            return 0, 0
        usage = scan_predictor_module_usage(cand_tpl, [m.id for m in real_new_specs])
        active_specs = [m for m in real_new_specs if usage.get(m.id, 0) > 0]
        if not active_specs:
            return 0, 0
        new_module_lines = 0
        for mod_spec in active_specs:
            for py_p in sorted(mod_spec.root.rglob("*.py")):
                if py_p.is_symlink() or not py_p.is_file() or py_p.name == "contract_test.py":
                    continue
                try:
                    py_src = py_p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if _is_scaffold_boilerplate_impl(py_src):
                    continue
                new_module_lines += len(py_src.splitlines())
        return len(active_specs), new_module_lines

    @staticmethod
    def _count_active_predictor_modules_added(
        incumbent: Harness,
        candidate_harness: Harness | None,
    ) -> int:
        """Count newly added verified non-boilerplate ``scope='predictor'``/``'shared'`` modules
        actively imported by ``template/``."""

        added_count, _ = Evolution._active_predictor_modules_added_stats(incumbent, candidate_harness)
        return added_count

    @staticmethod
    def _estimate_modularize_details(
        incumbent: Harness,
        candidate_harness: Harness | None,
        *,
        pair_det: bool,
    ) -> tuple[int | None, int | None, int, int]:
        """Compute ``(inc_pred_lines, cand_pred_lines, verified_predictor_modules_added, new_module_lines)``."""

        if not pair_det or candidate_harness is None:
            return None, None, 0, 0
        inc_root = getattr(incumbent, "root", None)
        cand_root = getattr(candidate_harness, "root", None)
        if not isinstance(inc_root, Path) or not isinstance(cand_root, Path):
            return None, None, 0, 0
        inc_pred = inc_root / "template" / "predictor.py"
        cand_pred = cand_root / "template" / "predictor.py"
        if not inc_pred.is_file() or not cand_pred.is_file():
            return None, None, 0, 0
        try:
            inc_lines = len(inc_pred.read_text(encoding="utf-8", errors="replace").splitlines())
            cand_lines = len(cand_pred.read_text(encoding="utf-8", errors="replace").splitlines())
        except OSError:
            return None, None, 0, 0
        added_mods, new_mod_lines = Evolution._active_predictor_modules_added_stats(
            incumbent, candidate_harness
        )
        return inc_lines, cand_lines, added_mods, new_mod_lines

    @staticmethod
    def _estimate_modularize_metrics(
        incumbent: Harness,
        candidate_harness: Harness | None,
        *,
        pair_det: bool,
    ) -> tuple[int | None, int | None, int]:
        """Compute ``(incumbent_predictor_lines, candidate_predictor_lines, verified_predictor_modules_added)``."""

        inc_lines, cand_lines, added_mods, _ = Evolution._estimate_modularize_details(
            incumbent, candidate_harness, pair_det=pair_det
        )
        return inc_lines, cand_lines, added_mods

    @staticmethod
    def _decision_hard_gates_ok_for_pareto_modularize(
        decision: Mapping[str, Any],
        gates: SuiteGates,
    ) -> bool:
        """Verify a score-only rejected ``compare_suite`` decision passed all hard safety/probe/diag gates."""

        reason = str(decision.get("reason") or "").strip()
        if reason not in ("below_practical_delta", "interval_crosses_zero"):
            return False
        if decision.get("diagnostic_violations") or decision.get("diagnostic_errors"):
            return False
        tasks = decision.get("tasks") or ()
        if not tasks or any(not bool(t.get("passed")) for t in tasks if isinstance(t, Mapping)):
            return False
        dec_horizons = decision.get("horizons") or {}
        for horizon, cap in getattr(gates, "max_horizon_loss", ()) or ():
            matches = [
                float(hv)
                for hk, raw_v in dec_horizons.items()
                if (
                    (isinstance(hk, int) and hk == horizon)
                    or str(hk) == str(horizon)
                    or (":" in str(hk) and str(hk).rpartition(":")[2] == str(horizon))
                )
                and (hv := finite_float(raw_v)) is not None
            ]
            if not matches or any(val < -float(cap) for val in matches):
                return False
        if str(decision.get("basis") or "") == "stratified_bootstrap":
            min_d = float(getattr(gates, "min_delta", 0.0) or 0.0)
            task_cap = float(getattr(gates, "task_cap", 0.0) or 0.0)
            if min_d > 0.0 and (min_d < 0.005 or min_d >= 0.05):
                eff_plateau_tol = 0.40 * min_d
                eff_group_tol_base = min_d
            else:
                eff_plateau_tol = PLATEAU_TASK_TOLERANCE
                eff_group_tol_base = STRATIFIED_GROUP_TOL
            group_tol = min(eff_group_tol_base, task_cap) if task_cap > 0.0 else eff_group_tol_base
            safe_group_floor = min(eff_plateau_tol, group_tol)
            for grp_info in (decision.get("groups") or {}).values():
                if not isinstance(grp_info, Mapping):
                    continue
                if int(grp_info.get("tasks") or 0) < 2:
                    continue
                g_delta = finite_float(grp_info.get("delta"))
                if g_delta is None or g_delta < -safe_group_floor - 1e-12:
                    return False
        return True

    @staticmethod
    def _try_apply_pareto_modularize_new_module_lines(
        decision: dict[str, Any],
        *,
        policy: GatePolicy,
        gates: SuiteGates,
        incumbent_predictor_lines: int | None,
        candidate_predictor_lines: int | None,
        verified_predictor_modules_added: int,
        new_module_lines: int,
    ) -> bool:
        """Apply unified ``pareto_modularize`` SSoT with ``new_module_lines`` parity on score-only rejections."""

        if decision.get("adopted") or new_module_lines <= 0 or verified_predictor_modules_added < 1:
            return False
        interval = decision.get("interval")
        if not isinstance(interval, (list, tuple)) or len(interval) < 2:
            return False
        hard_ok = Evolution._decision_hard_gates_ok_for_pareto_modularize(decision, gates)
        if not hard_ok:
            return False
        qualified = evaluate_pareto_modularize(
            policy,
            mean_delta=finite_float(decision.get("delta")),
            ci_lo=finite_float(interval[0]),
            incumbent_predictor_lines=incumbent_predictor_lines,
            candidate_predictor_lines=candidate_predictor_lines,
            verified_predictor_modules_added=verified_predictor_modules_added,
            new_module_lines=new_module_lines,
            active_predictor_modules_imported=bool(verified_predictor_modules_added > 0),
            hard_gates_passed=hard_ok,
            score_reason=str(decision.get("reason") or ""),
        )
        if qualified:
            decision["adopted"] = True
            decision["reason"] = "pareto_modularize"
            decision["pareto_modularize_adopted"] = True
            return True
        return False

    @staticmethod
    def _estimate_deterministic_runtime_speedup(
        pairs: Sequence[TaskPair],
        own_by_task: Mapping[str, Sequence[Mapping[str, Any]]],
        theirs_by_task: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        pair_det: bool,
    ) -> tuple[float | None, float | None]:
        """Compute verified ``(speedup_ratio, incumbent_runtime_seconds)`` across deterministic template runs.

        Restricted strictly to deterministic template/fixed-start rounds (``pair_det=True``) so stochastic
        agent LLM think-time variance can never spoof a Pareto runtime speedup.
        """

        if not pair_det or not pairs:
            return None, None
        cand_total = 0.0
        inc_total = 0.0
        for pair in pairs:
            c_secs = [
                float(sv)
                for e in own_by_task.get(pair.task, ())
                if isinstance(e, Mapping)
                and (sv := finite_float(e.get("seconds"))) is not None
                and sv > 0.0
            ]
            i_secs = [
                float(sv)
                for e in theirs_by_task.get(pair.task, ())
                if isinstance(e, Mapping)
                and (sv := finite_float(e.get("seconds"))) is not None
                and sv > 0.0
            ]
            if not c_secs or not i_secs:
                return None, None
            cand_total += sum(c_secs) / len(c_secs)
            inc_total += sum(i_secs) / len(i_secs)
        if cand_total <= 0.0 or inc_total <= 0.0:
            return None, None
        return round(inc_total / cand_total, 4), round(inc_total, 3)

    @staticmethod
    def _adoption_priority(decision: Mapping[str, Any]) -> tuple[int, float]:
        """Strict winner-selection precedence: genuine score wins always outrank ``pareto_speedup``."""

        reason = str(decision.get("reason") or "").strip()
        rank = adoption_reason_rank(reason)
        if rank == 0 and reason in (
            "deterministic_template_superior_nondegrading",
            "deterministic_template_beats_seed_agent",
        ):
            rank = 3
        elif rank == 0 and decision.get("adopted"):
            rank = 2
        d_val = finite_float(decision.get("delta"))
        return (rank, d_val if d_val is not None else float("-inf"))

    @staticmethod
    def _build_task_pair(
        task: TaskSpec,
        own_evals: tuple[Evaluation, ...],
        their_evals: tuple[Evaluation, ...],
        v2_meta: Mapping[str, Any],
        *,
        zero_variance_paired: bool = False,
    ) -> TaskPair:
        """Build a ``TaskPair`` threading all v2 probe, active-control, diagnostic, and pairing metadata."""

        raw_inc_ep_vrs = v2_meta.get("incumbent_episode_violation_rates")
        inc_ep_vrs: tuple[float | None, ...] = (
            tuple(raw_inc_ep_vrs)
            if isinstance(raw_inc_ep_vrs, (list, tuple)) and len(raw_inc_ep_vrs) == len(their_evals)
            else ()
        )
        return TaskPair(
            task.id,
            own_evals,
            their_evals,
            group=task.dataset,
            probe_passed=v2_meta["probe_passed"],
            probe_pass_rate=v2_meta["probe_pass_rate"],
            diagnostic_violation_rate=v2_meta["diagnostic_violation_rate"],
            failed_probes=v2_meta["failed_probes"],
            probe_status=v2_meta["probe_status"],
            diagnostic_status=v2_meta["diagnostic_status"],
            incumbent_probe_pass_rate=v2_meta.get("incumbent_probe_pass_rate"),
            active_control_pass_rate=v2_meta.get("active_control_pass_rate"),
            active_control_total=v2_meta.get("active_control_total"),
            incumbent_active_control_pass_rate=v2_meta.get("incumbent_active_control_pass_rate"),
            incumbent_diagnostic_violation_rate=v2_meta.get("incumbent_diagnostic_violation_rate"),
            incumbent_diagnostic_status=v2_meta.get("incumbent_diagnostic_status"),
            incumbent_episode_violation_rates=inc_ep_vrs,
            zero_variance_paired=bool(zero_variance_paired),
        )

    def _any_fast_track_passes(
        self,
        run_id: str,
        generation: int,
        candidates: Sequence[dict[str, Any]],
        entries: Sequence[dict[str, Any]],
        *,
        incumbent_harness: Harness | None = None,
        incumbent_is_naive_template: bool = False,
    ) -> bool:
        """Return True when at least one candidate would pass deterministic suite comparison."""

        pool: dict[str, list[dict[str, Any]]] = {}
        for entry in entries:
            if entry["role"] == "incumbent" and usable(entry):
                pool.setdefault(entry["task"], []).append(entry)
        shared_probe_cache = self._prefetch_round_v2_metadata(
            run_id, generation, candidates, entries, incumbent_harness=incumbent_harness
        )
        confidence = adjusted_confidence(self.suite.gates.confidence, len(candidates))
        for candidate in candidates:
            pairs = []
            missing = False
            for task in self.tasks:
                own = [
                    entry for entry in entries
                    if entry["role"] == "candidate" and entry["task"] == task.id
                    and entry["candidate"] == candidate["name"] and usable(entry)
                ]
                theirs = pool.get(task.id, [])
                if not own or not theirs:
                    missing = True
                    break
                own_evals = tuple(self._evaluation(entry) for entry in own)
                v2_meta = self._task_pair_v2_metadata(
                    task, own, own_evals, candidate.get("harness"), run_id=run_id, generation=generation,
                    incumbent_entries=theirs, shared_probe_cache=shared_probe_cache,
                )
                pairs.append(self._build_task_pair(
                    task,
                    own_evals,
                    tuple(self._evaluation(entry) for entry in theirs),
                    v2_meta,
                ))
            if missing or not pairs:
                continue
            decision = compare_suite(
                pairs,
                self.suite.gates,
                {"run": run_id, "generation": generation, "candidate": candidate["name"]},
                confidence=confidence,
                deterministic=True,
                incumbent_is_naive_template=incumbent_is_naive_template,
            )
            if decision.adopted:
                return True
        return False

    def _check_deterministic_template_nondegrading_superiority(
        self,
        run_id: str,
        generation: int,
        incumbent: Harness,
        candidate: Mapping[str, Any],
        entries: Sequence[dict[str, Any]],
        stochastic_decision: Mapping[str, Any],
        snapshot: Snapshot,
        plan_id: str,
        *,
        confidence: float,
        incumbent_is_naive_template: bool = False,
    ) -> dict[str, Any] | None:
        """Check whether a pure ``template_only`` (or predictor-only module) candidate that passed all
        stochastic hard gates and stayed non-degrading under agent rollouts (with ``keep_start`` dominance)
        strictly passes full-suite deterministic template superiority under official ``compare_suite``.

        Prevents strong-template ``keep_start`` asymmetry (where a stronger candidate template keeps start
        while a weaker incumbent gets noisy upward luck on one task) from falsely killing deterministically
        superior templates, while strictly enforcing non-degradation under stochastic agent rollouts.
        """

        if incumbent_is_naive_template or not _is_fast_track_eligible_candidate(candidate):
            return None
        orig_reason = str(stochastic_decision.get("reason") or "")
        is_task_reg_reason = orig_reason.startswith("task_regression:")
        if orig_reason not in ("interval_crosses_zero", "below_practical_delta") and not is_task_reg_reason:
            return None
        if (
            stochastic_decision.get("probe_failures")
            or stochastic_decision.get("diagnostic_violations")
            or stochastic_decision.get("diagnostic_errors")
        ):
            return None
        stoch_tasks = [t for t in (stochastic_decision.get("tasks") or ()) if isinstance(t, Mapping)]
        if not stoch_tasks:
            return None
        if any(str(t.get("reason") or "") == "nonfinite_score" for t in stoch_tasks):
            return None
        stoch_task_by_id: dict[str, Mapping[str, Any]] = {
            str(t.get("task") or ""): t for t in stoch_tasks if str(t.get("task") or "")
        }
        regressed_tids: set[str] = {
            str(t.get("task") or "")
            for t in stoch_tasks
            if not bool(t.get("passed", True)) and str(t.get("task") or "")
        }
        if is_task_reg_reason:
            for raw_tid in orig_reason.partition(":")[2].split(","):
                cleaned_tid = raw_tid.strip()
                if cleaned_tid:
                    regressed_tids.add(cleaned_tid)
        if regressed_tids:
            max_allowed_reg = max(1, math.floor(0.15 * len(stoch_tasks) + 1e-9))
            if len(stoch_tasks) < 2 or len(regressed_tids) > max_allowed_reg:
                return None
            if any(tid not in stoch_task_by_id for tid in regressed_tids):
                return None
        stoch_delta = finite_float(stochastic_decision.get("delta"))
        stoch_iv = stochastic_decision.get("interval")
        stoch_ci_hi = (
            finite_float(stoch_iv[1])
            if isinstance(stoch_iv, (list, tuple)) and len(stoch_iv) >= 2
            else None
        )
        if stoch_delta is None or stoch_delta <= 0.0 or (stoch_ci_hi is not None and stoch_ci_hi <= 0.0):
            return None
        cand_name = str(candidate.get("name") or "")
        cand_harness = candidate.get("harness")
        if not cand_name or cand_harness is None or not self.tasks:
            return None
        cand_usable = [
            e
            for e in entries
            if e.get("role") == "candidate" and e.get("candidate") == cand_name and usable(e)
        ]
        if not cand_usable:
            return None
        cand_keep_rate = sum(1 for e in cand_usable if bool(e.get("scored_start"))) / len(cand_usable)
        inc_usable = [
            e
            for e in entries
            if e.get("role") == "incumbent" and e.get("harness") == incumbent.digest and usable(e)
        ]
        inc_keep_rate = (
            sum(1 for e in inc_usable if bool(e.get("scored_start"))) / len(inc_usable)
            if inc_usable
            else 0.0
        )
        stoch_wins = sum(
            1
            for t in stoch_tasks
            if (cv := finite_float(t.get("candidate"))) is not None
            and (iv := finite_float(t.get("incumbent"))) is not None
            and cv > iv
        )
        stoch_win_share = stoch_wins / len(stoch_tasks)
        # Cheap pre-filter before evaluating missing deterministic templates:
        # candidate must either keep its start template >= 50% OR win >= 62.5% of stochastic tasks
        # (non-degradation vs template mean is verified right after deterministic template scores load).
        if cand_keep_rate < 0.50 - 1e-9 and stoch_win_share < 0.625 - 1e-9:
            return None

        # Gather deterministic template evaluations per task for both candidate and incumbent,
        # reusing already-scored start-template entries whenever available and running fast-track
        # template evaluation only for missing (role, task) pairs.
        cand_tpl_entries: dict[str, dict[str, Any]] = {}
        inc_tpl_entries: dict[str, dict[str, Any]] = {}
        for e in entries:
            if not usable(e) or not bool(e.get("scored_start")):
                continue
            tid = str(e.get("task") or "")
            if not tid:
                continue
            if e.get("role") == "candidate" and e.get("candidate") == cand_name and tid not in cand_tpl_entries:
                cand_tpl_entries[tid] = dict(e)
            elif e.get("role") == "incumbent" and e.get("harness") == incumbent.digest and tid not in inc_tpl_entries:
                inc_tpl_entries[tid] = dict(e)

        missing_cand_tasks = [t for t in self.tasks if t.id not in cand_tpl_entries]
        missing_inc_tasks = [t for t in self.tasks if t.id not in inc_tpl_entries]
        det_plan_id = digest({"schema": "ecogym.det-symmetry/1", "plan": plan_id, "cand": cand_name})
        if missing_cand_tasks or missing_inc_tasks:
            try:
                if missing_cand_tasks:
                    ft_cand = self._fast_track_templates(
                        run_id, generation, [(cand_harness, "candidate", cand_name)],
                        snapshot, f"{det_plan_id}-c", tasks=missing_cand_tasks, notify=False,
                    )
                    for e in ft_cand:
                        tid = str(e.get("task") or "")
                        if tid and usable(e) and tid not in cand_tpl_entries:
                            cand_tpl_entries[tid] = dict(e)
                if missing_inc_tasks:
                    ft_inc = self._fast_track_templates(
                        run_id, generation, [(incumbent, "incumbent", None)],
                        snapshot, f"{det_plan_id}-i", tasks=missing_inc_tasks, notify=False,
                    )
                    for e in ft_inc:
                        tid = str(e.get("task") or "")
                        if tid and usable(e) and tid not in inc_tpl_entries:
                            inc_tpl_entries[tid] = dict(e)
            except Cancelled:
                raise
            except Exception:
                return None

        if any(t.id not in cand_tpl_entries or t.id not in inc_tpl_entries for t in self.tasks):
            return None

        det_all_entries = [*cand_tpl_entries.values(), *inc_tpl_entries.values()]
        det_probe_cache = self._prefetch_round_v2_metadata(
            run_id, generation, [dict(candidate)], det_all_entries, incumbent_harness=incumbent
        )
        det_pairs: list[TaskPair] = []
        cand_tpl_scores: list[float] = []
        cand_tpl_by_tid: dict[str, float] = {}
        inc_tpl_by_tid: dict[str, float] = {}
        for task in self.tasks:
            c_ent = cand_tpl_entries[task.id]
            i_ent = inc_tpl_entries[task.id]
            try:
                c_eval = self._evaluation(c_ent)
                i_eval = self._evaluation(i_ent)
            except (OSError, ValueError, KeyError, TypeError):
                return None
            c_sc = finite_float(c_ent.get("score"))
            if c_sc is None:
                c_sc = finite_float(c_eval.score())
            i_sc = finite_float(i_ent.get("score"))
            if i_sc is None:
                i_sc = finite_float(i_eval.score())
            if c_sc is None or i_sc is None:
                return None
            cand_tpl_scores.append(float(c_sc))
            cand_tpl_by_tid[task.id] = float(c_sc)
            inc_tpl_by_tid[task.id] = float(i_sc)
            v2_meta = self._task_pair_v2_metadata(
                task,
                [c_ent],
                (c_eval,),
                cand_harness,
                run_id=run_id,
                generation=generation,
                incumbent_entries=[i_ent],
                shared_probe_cache=det_probe_cache,
            )
            det_pairs.append(self._build_task_pair(task, (c_eval,), (i_eval,), v2_meta))

        raw_md = getattr(getattr(self, "suite", None), "gates", None)
        md_val = finite_float(getattr(raw_md, "min_delta", None))
        eff_min_delta = md_val if (md_val is not None and md_val > 0.0) else AUTO_FAST_TRACK_DEFAULT_MIN_DELTA

        # RC-P0-6: If a stochastic task_cap miss occurred on <=1 (or <=15%) task(s), permit deterministic
        # comparison ONLY when candidate's template strictly beat incumbent's template on that task AND
        # candidate's stochastic rollout did not degrade its own template (incumbent upward lucky spike!).
        if regressed_tids:
            for reg_tid in regressed_tids:
                c_tpl_t = cand_tpl_by_tid.get(reg_tid)
                i_tpl_t = inc_tpl_by_tid.get(reg_tid)
                c_ep_t = finite_float(stoch_task_by_id[reg_tid].get("candidate"))
                if (
                    c_tpl_t is None
                    or i_tpl_t is None
                    or c_ep_t is None
                    or not (c_tpl_t > i_tpl_t + 1e-9)
                    or c_ep_t < c_tpl_t - 0.5 * eff_min_delta - 1e-9
                ):
                    return None

        det_task_groups = {t.id: t.dataset for t in self.tasks if getattr(t, "dataset", "")}
        det_grp_probe_counts = self._pair_group_probe_counts(
            det_pairs,
            incumbent_entries_by_task={t.id: [inc_tpl_entries[t.id]] for t in self.tasks},
            task_groups=det_task_groups,
        )
        det_decision = compare_suite(
            det_pairs,
            self.suite.gates,
            {"run": run_id, "generation": generation, "candidate": cand_name, "symmetry": "det_template"},
            confidence=confidence,
            deterministic=True,
            incumbent_is_naive_template=False,
            group_probe_counts=det_grp_probe_counts or None,
        )
        cand_ep_scores = [
            val for t in stoch_tasks if (val := finite_float(t.get("candidate"))) is not None
        ]
        cand_ep_mean = (sum(cand_ep_scores) / len(cand_ep_scores)) if cand_ep_scores else None
        cand_tpl_mean = sum(cand_tpl_scores) / len(cand_tpl_scores) if cand_tpl_scores else None
        non_degrading_vs_tpl = (
            cand_ep_mean is not None
            and cand_tpl_mean is not None
            and cand_ep_mean >= cand_tpl_mean - 0.5 * eff_min_delta - 1e-9
        )
        retention_ok = bool(
            cand_keep_rate >= 0.50 - 1e-9
            or (non_degrading_vs_tpl and stoch_win_share >= 0.625 - 1e-9)
        )
        strict_det_superior = bool(
            det_decision.adopted
            and det_decision.reason == "improved"
            and det_decision.interval[0] > 0.0
            and det_decision.delta > float(self.suite.gates.min_delta)
        )
        return {
            "passed": bool(strict_det_superior and non_degrading_vs_tpl and retention_ok),
            "adopted": bool(det_decision.adopted),
            "reason": str(det_decision.reason),
            "delta": round(float(det_decision.delta), 6),
            "interval": [round(float(det_decision.interval[0]), 6), round(float(det_decision.interval[1]), 6)],
            "basis": str(det_decision.basis),
            "candidate_keep_rate": round(float(cand_keep_rate), 4),
            "incumbent_keep_rate": round(float(inc_keep_rate), 4),
            "stochastic_win_share": round(float(stoch_win_share), 4),
            "candidate_template_mean": round(float(cand_tpl_mean), 6) if cand_tpl_mean is not None else None,
            "candidate_episode_mean": round(float(cand_ep_mean), 6) if cand_ep_mean is not None else None,
            "non_degrading_vs_template": bool(non_degrading_vs_tpl),
            **({"incumbent_spike_exempt_tasks": sorted(regressed_tids)} if regressed_tids else {}),
        }

    def _check_deterministic_template_beats_seed_agent(
        self,
        run_id: str,
        generation: int,
        incumbent: Harness,
        candidate: Mapping[str, Any],
        entries: Sequence[dict[str, Any]],
        stochastic_decision: Mapping[str, Any],
        snapshot: Snapshot,
        plan_id: str,
        *,
        confidence: float,
        n_candidates: int | None = None,
        incumbent_entries_by_task: Mapping[str, Sequence[dict[str, Any]]] | None = None,
        incumbent_is_naive_template: bool = True,
    ) -> dict[str, Any] | None:
        """Principled cold-start ``seed`` escape: compare ``cand_tpl`` directly against ``seed``'s stochastic
        agent rollouts via official paired ``compare_suite`` (NEVER against naive ``seed_tpl = 0.0``).

        Requires ALL hard gates passed (probes, active-control, ``0%`` diagnostic violations, zero credible
        task regressions), non-degradation under candidate agent rollouts, and strict statistical superiority
        of the deterministic candidate template alone over ``seed``'s stochastic agent pool at FWER-controlled
        ``confidence`` (preserving ``INV-8`` null FWER <= 0.05 and ``INV-3`` affine/scale invariance).
        """

        if not incumbent_is_naive_template or not _is_fast_track_eligible_candidate(candidate):
            return None
        orig_reason = str(stochastic_decision.get("reason") or "")
        if orig_reason not in ("interval_crosses_zero", "below_practical_delta"):
            return None
        if (
            stochastic_decision.get("probe_failures")
            or stochastic_decision.get("diagnostic_violations")
            or stochastic_decision.get("diagnostic_errors")
        ):
            return None
        stoch_tasks = [t for t in (stochastic_decision.get("tasks") or ()) if isinstance(t, Mapping)]
        if not stoch_tasks:
            return None
        if any(
            str(t.get("reason") or "") == "nonfinite_score" or not bool(t.get("passed", True))
            for t in stoch_tasks
        ):
            return None
        # Require strictly 0% diagnostic violations on candidate stochastic rollouts whenever reported
        for t in stoch_tasks:
            d_vr = finite_float(t.get("diagnostic_violation_rate"))
            if d_vr is not None and d_vr > 1e-9:
                return None
        stoch_delta = finite_float(stochastic_decision.get("delta"))
        stoch_iv = stochastic_decision.get("interval")
        stoch_ci_hi = (
            finite_float(stoch_iv[1])
            if isinstance(stoch_iv, (list, tuple)) and len(stoch_iv) >= 2
            else None
        )
        if stoch_delta is None or stoch_delta <= 0.0 or (stoch_ci_hi is not None and stoch_ci_hi <= 0.0):
            return None
        cand_name = str(candidate.get("name") or "")
        cand_harness = candidate.get("harness")
        if not cand_name or cand_harness is None or not self.tasks:
            return None

        # Gather seed's stochastic agent episodes per task (the exact baseline pool, NEVER naive seed_tpl=0.0)
        seed_by_task: dict[str, list[dict[str, Any]]] = {}
        if isinstance(incumbent_entries_by_task, Mapping):
            for task in self.tasks:
                t_eps = [dict(e) for e in incumbent_entries_by_task.get(task.id, ()) if usable(e)]
                if t_eps:
                    seed_by_task[task.id] = t_eps
        else:
            for e in entries:
                if e.get("role") == "incumbent" and e.get("harness") == incumbent.digest and usable(e):
                    tid = str(e.get("task") or "")
                    if tid:
                        seed_by_task.setdefault(tid, []).append(dict(e))
        if any(task.id not in seed_by_task or not seed_by_task[task.id] for task in self.tasks):
            return None

        # Gather deterministic candidate template evaluations per task (reuse scored_start if present;
        # fast-track only missing candidate tasks; NEVER evaluate naive seed template)
        cand_tpl_entries: dict[str, dict[str, Any]] = {}
        for e in entries:
            if (
                usable(e)
                and bool(e.get("scored_start"))
                and e.get("role") == "candidate"
                and e.get("candidate") == cand_name
            ):
                tid = str(e.get("task") or "")
                if tid and tid not in cand_tpl_entries:
                    cand_tpl_entries[tid] = dict(e)

        missing_cand_tasks = [t for t in self.tasks if t.id not in cand_tpl_entries]
        if missing_cand_tasks:
            esc_plan_id = digest({"schema": "ecogym.seed-escape/1", "plan": plan_id, "cand": cand_name})
            try:
                ft_cand = self._fast_track_templates(
                    run_id,
                    generation,
                    [(cand_harness, "candidate", cand_name)],
                    snapshot,
                    f"{esc_plan_id}-c",
                    tasks=missing_cand_tasks,
                    notify=False,
                )
                for e in ft_cand:
                    tid = str(e.get("task") or "")
                    if tid and usable(e) and tid not in cand_tpl_entries:
                        cand_tpl_entries[tid] = dict(e)
            except Cancelled:
                raise
            except Exception:
                return None

        if any(t.id not in cand_tpl_entries for t in self.tasks):
            return None

        all_seed_entries = [e for task in self.tasks for e in seed_by_task[task.id]]
        esc_all_entries = [*cand_tpl_entries.values(), *all_seed_entries]
        esc_probe_cache = self._prefetch_round_v2_metadata(
            run_id, generation, [dict(candidate)], esc_all_entries, incumbent_harness=incumbent
        )
        escape_pairs: list[TaskPair] = []
        cand_tpl_scores: list[float] = []
        seed_agent_scores: list[float] = []
        for task in self.tasks:
            c_ent = cand_tpl_entries[task.id]
            s_ents = seed_by_task[task.id]
            try:
                c_eval = self._evaluation(c_ent)
                s_evals = tuple(self._evaluation(se) for se in s_ents)
            except (OSError, ValueError, KeyError, TypeError):
                return None
            c_sc = finite_float(c_ent.get("score"))
            if c_sc is None:
                c_sc = finite_float(c_eval.score())
            s_scs = [
                sv
                for se, sev in zip(s_ents, s_evals, strict=True)
                if (sv := finite_float(se.get("score")) or finite_float(sev.score())) is not None
            ]
            if c_sc is None or len(s_scs) != len(s_evals):
                return None
            cand_tpl_scores.append(float(c_sc))
            seed_agent_scores.append(sum(s_scs) / len(s_scs))
            v2_meta = self._task_pair_v2_metadata(
                task,
                [c_ent],
                (c_eval,),
                cand_harness,
                run_id=run_id,
                generation=generation,
                incumbent_entries=s_ents,
                shared_probe_cache=esc_probe_cache,
            )
            tpl_d_vr = finite_float(v2_meta.get("diagnostic_violation_rate"))
            if tpl_d_vr is not None and tpl_d_vr > 1e-9:
                return None
            escape_pairs.append(self._build_task_pair(task, (c_eval,), s_evals, v2_meta))

        cand_tpl_mean = sum(cand_tpl_scores) / len(cand_tpl_scores)
        seed_agent_mean = sum(seed_agent_scores) / len(seed_agent_scores)
        if not (cand_tpl_mean > seed_agent_mean):
            return None

        raw_md = getattr(getattr(self, "suite", None), "gates", None)
        md_val = finite_float(getattr(raw_md, "min_delta", None))
        eff_min_delta = md_val if (md_val is not None and md_val > 0.0) else AUTO_FAST_TRACK_DEFAULT_MIN_DELTA
        cand_ep_scores = [
            val for t in stoch_tasks if (val := finite_float(t.get("candidate"))) is not None
        ]
        cand_ep_mean = (sum(cand_ep_scores) / len(cand_ep_scores)) if cand_ep_scores else None
        non_degrading_vs_tpl = bool(
            cand_ep_mean is not None and cand_ep_mean >= cand_tpl_mean - 0.5 * eff_min_delta - 1e-9
        )
        if not non_degrading_vs_tpl:
            return None

        esc_task_groups = {t.id: t.dataset for t in self.tasks if getattr(t, "dataset", "")}
        esc_grp_probe_counts = self._pair_group_probe_counts(
            escape_pairs,
            incumbent_entries_by_task=seed_by_task,
            task_groups=esc_task_groups,
        )
        esc_decision = compare_suite(
            escape_pairs,
            self.suite.gates,
            {
                "run": run_id,
                "generation": generation,
                "candidate": cand_name,
                "seed_escape": "cand_tpl_vs_seed_agent",
            },
            confidence=confidence,
            n_candidates=n_candidates,
            deterministic=False,
            candidate_is_deterministic=True,
            incumbent_is_naive_template=True,
            candidate_is_template_only=True,
            group_probe_counts=esc_grp_probe_counts or None,
            allow_pareto=False,
        )
        strict_beats_seed = bool(
            esc_decision.adopted
            and esc_decision.reason == "improved"
            and esc_decision.interval[0] > 0.0
            and esc_decision.delta > float(self.suite.gates.min_delta)
            and not esc_decision.probe_failures
            and not esc_decision.diagnostic_violations
            and not esc_decision.diagnostic_errors
            and all(t.passed for t in esc_decision.tasks)
        )
        return {
            "mode": "deterministic_template_beats_seed_agent",
            "passed": bool(strict_beats_seed and non_degrading_vs_tpl),
            "adopted": bool(esc_decision.adopted),
            "reason": str(esc_decision.reason),
            "delta": round(float(esc_decision.delta), 6),
            "interval": [round(float(esc_decision.interval[0]), 6), round(float(esc_decision.interval[1]), 6)],
            "confidence": round(float(confidence), 6),
            "basis": str(esc_decision.basis),
            "candidate_template_mean": round(float(cand_tpl_mean), 6),
            "seed_agent_mean": round(float(seed_agent_mean), 6),
            "candidate_episode_mean": round(float(cand_ep_mean), 6) if cand_ep_mean is not None else None,
            "non_degrading_vs_template": bool(non_degrading_vs_tpl),
        }

    def _gen0_bootstrap_baseline(self, view: Mapping[str, Any]) -> dict[str, Any] | None:
        """Extract Gen 0 per-task agent vs. seed-template means from ``template_attribution_checked``."""

        seed_obj = view.get("seed")
        seed_digest = str(seed_obj.get("digest") or "") if isinstance(seed_obj, Mapping) else ""
        gen0_round = next(
            (r for r in (view.get("rounds") or ()) if int(r.get("generation", -1)) == 0 and r.get("finished")),
            None,
        )
        if not isinstance(gen0_round, Mapping):
            return None
        tattr = gen0_round.get("template_attribution")
        arms = (tattr or {}).get("arms") if isinstance(tattr, Mapping) else None
        if not isinstance(arms, Mapping) or not arms:
            return None
        target_arm: Mapping[str, Any] | None = None
        if seed_digest:
            for adata in arms.values():
                if isinstance(adata, Mapping) and adata.get("harness") == seed_digest:
                    target_arm = adata
                    break
        if target_arm is None and isinstance(arms.get("incumbent"), Mapping):
            target_arm = arms["incumbent"]
        if not isinstance(target_arm, Mapping):
            return None
        tasks_map = target_arm.get("tasks")
        if not isinstance(tasks_map, Mapping):
            return None

        inc_agent_scores: dict[str, float] = {}
        inc_tpl_scores: dict[str, float] = {}
        group_vals: dict[str, list[float]] = {}
        for task in self.tasks:
            tdata = tasks_map.get(task.id)
            if not isinstance(tdata, Mapping):
                continue
            ep_mean = finite_float(tdata.get("episode_mean"))
            tpl = tdata.get("template")
            if not isinstance(tpl, Mapping) or tpl.get("status") not in ("ok", "drift"):
                continue
            tpl_score = finite_float(tpl.get("score"))
            if ep_mean is None or tpl_score is None:
                continue
            inc_agent_scores[task.id] = float(ep_mean)
            inc_tpl_scores[task.id] = float(tpl_score)
            grp = str(getattr(task, "dataset", "") or task.id.partition(":")[0])
            group_vals.setdefault(grp, []).append(float(ep_mean))

        min_needed = max(1, math.ceil(0.75 * len(self.tasks))) if self.tasks else 1
        if len(inc_agent_scores) < min_needed:
            return None
        inc_agent_score = sum(inc_agent_scores.values()) / len(inc_agent_scores)
        inc_tpl_score = sum(inc_tpl_scores.values()) / len(inc_tpl_scores)
        group_inc_agent = {g: sum(vs) / len(vs) for g, vs in group_vals.items() if vs}
        gen0_probe_rates = [
            pr
            for ep in (gen0_round.get("episodes") or ())
            if isinstance(ep, Mapping)
            and not ep.get("fast_track")
            and usable(ep)
            and (not seed_digest or ep.get("harness") == seed_digest)
            and (pr := _entry_probe_pass_rate(ep)) is not None
        ]
        inc_agent_probe_rate = (
            sum(gen0_probe_rates) / len(gen0_probe_rates) if gen0_probe_rates else None
        )
        return {
            "inc_agent_score": float(inc_agent_score),
            "inc_tpl_score": float(inc_tpl_score),
            "inc_agent_scores": inc_agent_scores,
            "inc_tpl_scores": inc_tpl_scores,
            "group_inc_agent": group_inc_agent,
            "inc_agent_probe_rate": inc_agent_probe_rate,
            "matched_tasks": len(inc_agent_scores),
        }

    def _should_run_bootstrap(self, view: Mapping[str, Any], state: State) -> bool:
        """Activate shadow template bootstrap only on cold-start Gen 0->1 runs with a large template gap."""

        if (
            not self.config.auto_fast_track
            or self.config.template_fast_track
            or int(getattr(self.config, "bootstrap_max_steps", 0) or 0) <= 0
            or view.get("bootstrap_completed")
            or state.generation != 1
        ):
            return False
        seed_obj = view.get("seed")
        seed_digest = str(seed_obj.get("digest") or "") if isinstance(seed_obj, Mapping) else ""
        if not seed_digest or state.incumbent != seed_digest:
            return False
        if any(int(r.get("generation", -1)) >= 1 for r in (view.get("rounds") or ())):
            return False
        baseline = self._gen0_bootstrap_baseline(view)
        if baseline is None:
            return False
        gates_obj = getattr(getattr(self, "suite", None), "gates", None)
        raw_min_delta = getattr(gates_obj, "min_delta", AUTO_FAST_TRACK_DEFAULT_MIN_DELTA)
        valid_delta = isinstance(raw_min_delta, (int, float)) and not isinstance(raw_min_delta, bool)
        min_delta = max(float(raw_min_delta) if valid_delta else 0.0, AUTO_FAST_TRACK_DEFAULT_MIN_DELTA)
        return (
            baseline["inc_agent_score"] > 0.0
            and (baseline["inc_agent_score"] - baseline["inc_tpl_score"]) > 10.0 * min_delta
        )

    def _pending_graduated_candidate(self, view: Mapping[str, Any], state: State) -> dict[str, Any] | None:
        """Return a graduated bootstrap candidate awaiting Gen 1 planning (crash-resume safe)."""

        if state.generation != 1 or not view.get("bootstrap_completed") or not view.get("bootstrap_graduated"):
            return None
        seed_obj = view.get("seed")
        seed_digest = str(seed_obj.get("digest") or "") if isinstance(seed_obj, Mapping) else ""
        if not seed_digest or state.incumbent != seed_digest:
            return None
        for round_ in view.get("rounds") or ():
            if int(round_.get("generation", -1)) >= 1 and round_.get("plan"):
                return None
        grad = view.get("bootstrap_graduated_candidate")
        if not isinstance(grad, Mapping) or not grad.get("digest"):
            return None
        try:
            harness = resolve(str(grad["digest"]))
        except HarnessError:
            return None
        return {**dict(grad), "harness": harness}

    @staticmethod
    def _render_bootstrap_note(
        *,
        step: int,
        max_steps: int,
        inc_tpl_score: float,
        inc_agent_score: float,
        group_inc_agent: Mapping[str, float],
        frontier: Sequence[Mapping[str, Any]],
        boot_probe_floor: float | None,
        min_probe_pass_rate: float | None,
    ) -> str:
        lines = [
            f"## 模板引导阶段（Bootstrap Step {step}/{max_steps}，影子迭代不直接采用）",
            f"- 当前种子模板确定性均分 `{inc_tpl_score:.4f}`，Gen 0 智能体实测均分 `{inc_agent_score:.4f}`"
            f"（差距 `{inc_agent_score - inc_tpl_score:+.4f}`）。",
            "- 本阶段**只允许修改 `template/` 下的纯模板代码**"
            "（不得修改 `instructions.md`、`agent` 配置或工作流提示）。",
            "- 每步由宿主在全部训练任务上做确定性评分；满足完整硬门槛并达到基线（或满步）后，"
            "将提交至 Gen 1 正式全智能体对照门禁（官方 Wilcoxon 检验，零放宽）与种子对比。",
        ]
        if group_inc_agent:
            grp_str = "，".join(f"`{g}` ≥ {v - BOOTSTRAP_GROUP_TOLERANCE:.4f} (基线 {v:.4f})"
                                for g, v in sorted(group_inc_agent.items()))
            lines.append(f"- 各任务组均衡目标（每组不低于组基线 - {BOOTSTRAP_GROUP_TOLERANCE:.2f}）：{grp_str}。")
        if min_probe_pass_rate is not None:
            floor_txt = f"；引导期本地自检下限 `{boot_probe_floor:.2f}`" if boot_probe_floor is not None else ""
            lines.append(
                f"- 毕业硬门槛要求反事实探针通过率 ≥ `{min_probe_pass_rate:.2f}` 且诊断违例率达标{floor_txt}。"
            )
        if frontier:
            lines.append("- 当前模板引导前沿（综合领跑与专精前哨）：")
            for idx, item in enumerate(frontier[:BOOTSTRAP_FRONTIER_MAX_SAVED], start=1):
                lbl = str(item.get("label") or f"f{idx}")
                sc = finite_float(item.get("det_score"))
                sc_txt = f"{sc:.4f}" if sc is not None else "n/a"
                pr = finite_float(item.get("probe_pass_rate"))
                pr_txt = f", probe={pr:.2f}" if pr is not None else ""
                role_val = str(item.get("frontier_role") or "")
                role_txt = f", role={role_val}" if role_val else ""
                hg_txt = "硬门禁通过" if item.get("hard_gates_passed") else "硬门禁未过"
                lines.append(f"  {idx}. `{lbl}` (score={sc_txt}{pr_txt}{role_txt}, {hg_txt})")
        return "\n".join(lines) + "\n"

    def _run_bootstrap(
        self,
        run_id: str,
        view: dict[str, Any],
        state: State,
        *,
        stop: Callable[[], bool] | None = None,
    ) -> dict[str, Any] | None:
        """Run cold-start shadow template bootstrap steps (1..M_max) with Top-2 frontier and 2-step stall exit."""

        baseline = self._gen0_bootstrap_baseline(view)
        if baseline is None:
            return None
        inc_agent_score = float(baseline["inc_agent_score"])
        inc_tpl_score = float(baseline["inc_tpl_score"])
        group_inc_agent: dict[str, float] = dict(baseline["group_inc_agent"])
        inc_agent_probe_rate = finite_float(baseline.get("inc_agent_probe_rate"))
        incumbent = resolve(state.incumbent)
        max_steps = max(1, int(self.config.bootstrap_max_steps))

        done_steps = sorted(
            [st for st in (view.get("bootstrap_steps") or ()) if isinstance(st, Mapping) and st.get("finished")],
            key=lambda s: int(s.get("step", 0)),
        )
        frontier: list[dict[str, Any]] = [
            dict(item) for item in (view.get("bootstrap_frontier") or ()) if isinstance(item, Mapping)
        ]
        best_score = inc_tpl_score
        best_hard_score = inc_tpl_score
        step_gains: list[float] = []
        hard_step_gains: list[float] = []
        seen_behaviors: set[str] = set(state.tried) | {behavior_digest(incumbent)}
        seen_fps: set[tuple[Any, ...]] = set()
        prior_known: dict[str, str] = {}
        for st in done_steps:
            bs = finite_float(st.get("best_score"))
            if bs is not None:
                best_score = max(best_score, bs)
            sg = finite_float(st.get("step_gain"))
            if sg is not None:
                step_gains.append(sg)
            bhs = finite_float(st.get("best_hard_score"))
            if bhs is None:
                hard_cands = [
                    sc
                    for item in (*(st.get("frontier") or ()), *(st.get("candidates") or ()))
                    if isinstance(item, Mapping)
                    and item.get("hard_gates_passed")
                    and (sc := finite_float(item.get("det_score"))) is not None
                ]
                if hard_cands:
                    bhs = max(hard_cands)
            if bhs is not None:
                best_hard_score = max(best_hard_score, bhs)
            hsg = finite_float(st.get("hard_step_gain"))
            if hsg is not None:
                hard_step_gains.append(hsg)
            elif sg is not None:
                hard_step_gains.append(sg)
            for c in st.get("candidates") or ():
                if not isinstance(c, Mapping):
                    continue
                beh = str(c.get("behavior") or "")
                if beh:
                    seen_behaviors.add(beh)
                    prior_known.setdefault(beh, f"模板引导前序候选 {c.get('label') or c.get('name')}")
                seen_fps.update(_candidate_fp_keys(c, template_only=True, fast_track_mode=True))

        start_step = int(done_steps[-1]["step"]) + 1 if done_steps else 1
        gate_policy = self._gate_policy()
        gates_obj = getattr(getattr(self, "suite", None), "gates", None)
        raw_min_probe = getattr(gates_obj, "min_probe_pass_rate", None)
        min_probe_rate = (
            float(raw_min_probe)
            if isinstance(raw_min_probe, (int, float)) and not isinstance(raw_min_probe, bool)
            else None
        )
        boot_probe_floor = round(max(0.55, min_probe_rate - 0.10), 4) if min_probe_rate is not None else None

        boot_inc_naive = (
            self._incumbent_is_naive_template(view, incumbent_digest=incumbent.digest)
            or (inc_tpl_score <= COLD_START_NAIVE_LOCAL_SCORE)
        )
        probe_target_rate = self._calibrated_target_probe_bar(
            view,
            incumbent.digest,
            incumbent_probe_rate=inc_agent_probe_rate,
            mode="outer",
            incumbent_is_naive_template=boot_inc_naive,
            allow_unrequired=(min_probe_rate is not None or inc_agent_probe_rate is not None),
        )
        if probe_target_rate is None and min_probe_rate is not None:
            probe_target_rate = float(min_probe_rate)
        step_minute_cap = (
            BOOTSTRAP_COLD_START_MULTI_DOMAIN_MAX_MINUTES
            if (
                inc_tpl_score <= COLD_START_NAIVE_LOCAL_SCORE
                and len(self.tasks) >= BOOTSTRAP_COLD_START_MULTI_DOMAIN_MIN_TASKS
            )
            else BOOTSTRAP_STEP_MAX_MINUTES
        )
        bootstrap_draft_pool: list[dict[str, Any]] = []

        def _frontier_rank(item: Mapping[str, Any]) -> tuple[int, int, float, float]:
            det_s = finite_float(item.get("det_score"))
            det_v = det_s if det_s is not None else float("-inf")
            g_scores = item.get("group_scores") if isinstance(item.get("group_scores"), Mapping) else {}
            max_def = max(
                (max(0.0, group_inc_agent[g] - float(g_scores.get(g, float("-inf")))) for g in group_inc_agent),
                default=0.0,
            )
            if not math.isfinite(max_def):
                max_def = 1e6
            pr_val = finite_float(item.get("probe_pass_rate"))
            probe_def = (
                max(0.0, probe_target_rate - pr_val)
                if (probe_target_rate is not None and pr_val is not None)
                else 0.0
            )
            return (
                1 if item.get("hard_gates_passed") else 0,
                1 if item.get("diag_passed") else 0,
                det_v - 0.5 * max_def - BOOTSTRAP_PROBE_RANK_PENALTY * probe_def,
                det_v,
            )

        for step in range(start_step, max_steps + 1):
            if stop is not None and stop():
                raise RunStopped(f"stopped before bootstrap step {step}")
            live_view = self.view(run_id)
            measurement = self._measurement()
            base_measurement = self._base_measurement()
            orchestration_digest = self._orchestration_digest()
            with Ledger(self.ledger_path) as ledger:
                until = ledger.last_seq()
                snapshot = Snapshot(until, {task.id: _guidance_digest(expert.guidance(ledger, task, until=until))
                                            for task in self.tasks})
            self._log(run_id, "bootstrap_step_started", {
                "step": step,
                "max_steps": max_steps,
                "incumbent": incumbent.digest,
                "owner": owner(),
                "measurement": measurement,
                **({"base_measurement": base_measurement} if base_measurement is not None else {}),
                "orchestration_digest": orchestration_digest,
                "expert_until": snapshot.until,
                "guidance": snapshot.guidance,
                "inc_agent_score": round(inc_agent_score, 6),
                "inc_tpl_score": round(inc_tpl_score, 6),
                "frontier": [dict(item) for item in frontier],
            })

            starting = incumbent
            starting_label: str | None = None
            extra_archived: dict[str, Harness] = {}
            extra_known: dict[str, str] = dict(prior_known)
            for f_idx, f_item in enumerate(frontier[:BOOTSTRAP_FRONTIER_MAX_SAVED]):
                f_dig = str(f_item.get("digest") or "")
                if not f_dig:
                    continue
                try:
                    f_harness = incumbent if f_dig == incumbent.digest else resolve(f_dig)
                except HarnessError:
                    continue
                if f_harness is None or not getattr(f_harness, "digest", None):
                    continue
                f_label = str(f_item.get("label") or f"boot_f{f_idx + 1}")
                if f_harness.digest != incumbent.digest:
                    extra_archived[f_label] = f_harness
                    if f_idx == 0 and step > 1:
                        starting = f_harness
                        starting_label = f_label
                f_beh = str(f_item.get("behavior") or behavior_digest(f_harness))
                seen_behaviors.add(f_beh)
                extra_known[f_beh] = (
                    f"模板引导前沿版本 {f_label}（确定性评分 {f_item.get('det_score')}，请在此基础上继续改进）"
                )

            bootstrap_note = self._render_bootstrap_note(
                step=step,
                max_steps=max_steps,
                inc_tpl_score=inc_tpl_score,
                inc_agent_score=inc_agent_score,
                group_inc_agent=group_inc_agent,
                frontier=frontier,
                boot_probe_floor=boot_probe_floor,
                min_probe_pass_rate=probe_target_rate if probe_target_rate is not None else min_probe_rate,
            )
            chosen_model = self._evolver_model_for(1, relay_stage=step, view=live_view)
            boot_cands = max(1, min(2, int(self.config.candidates)))
            settings = EvolverSettings(
                minutes=min(float(self.config.evolver_minutes), step_minute_cap),
                tokens=self.config.evolver_tokens,
                model=chosen_model,
                candidates=boot_cands,
                timeouts=self.config.timeouts,
            )
            boot_inherited = _bootstrap_completed_discovery(live_view, require_records=False)
            outcome = self._run_evolver_session(
                run_id,
                1,
                incumbent,
                live_view,
                snapshot,
                settings=settings,
                starting=starting,
                starting_label=starting_label,
                extra_archived=extra_archived or None,
                extra_known=extra_known or None,
                allow_discovery=(boot_inherited is None),
                stage_tag=f"-boot{step}",
                inherited_discovery=boot_inherited,
                bootstrap_mode=True,
                bootstrap_frontier=frontier,
                force_template_only=True,
                bootstrap_probe_floor=boot_probe_floor,
                bootstrap_step=step,
                fast_track_note_override=bootstrap_note,
            )
            self._log_evolver_finished(run_id, 1, outcome, bootstrap_step=step, model=chosen_model)
            if isinstance(outcome.get("cold_start_draft"), Mapping):
                bootstrap_draft_pool.append(dict(outcome["cold_start_draft"]))
            for raw_d in outcome.get("drafts") or ():
                if isinstance(raw_d, Mapping):
                    bootstrap_draft_pool.append(dict(raw_d))

            valid_cands: list[dict[str, Any]] = []
            rejected_records: list[dict[str, Any]] = []
            for raw_cand in outcome.get("candidates") or ():
                body, template_only = self._candidate_record(
                    1,
                    incumbent,
                    raw_cand,
                    seen_behaviors,
                    seen_fps=seen_fps,
                    fast_track_mode=True,
                    proposer_model=chosen_model,
                )
                boot_label = f"b{step}{raw_cand['name']}"
                boot_shell_paths = {
                    str(ch.get("path") or "")
                    for ch in (raw_cand.get("changes") or ())
                    if isinstance(ch, Mapping)
                    and not str(ch.get("path") or "").startswith("template/")
                    and str(ch.get("path") or "") != "harness.toml"
                }
                boot_allowed_doc = bool(
                    body.get("trivial_doc_edit") and boot_shell_paths == {"memory/lessons.md"}
                )
                if raw_cand.get("status") == "proposed" and not (template_only or boot_allowed_doc):
                    raw_cand["status"] = "rejected"
                    raw_cand["ok"] = False
                    raw_cand["problems"] = [*raw_cand.get("problems", []), "模板引导阶段仅接受纯 template/ 改动"]
                    body["status"] = "rejected"
                    body["problems"] = list(raw_cand["problems"])
                if (
                    raw_cand.get("status") == "proposed"
                    and (template_only or boot_allowed_doc)
                    and raw_cand.get("harness") is not None
                ):
                    valid_cands.append({
                        **body,
                        "name": raw_cand["name"],
                        "label": boot_label,
                        "step": step,
                        "harness": raw_cand["harness"],
                        "template_only": bool(template_only),
                        **({"trivial_doc_edit": True} if boot_allowed_doc else {}),
                    })
                    if body.get("behavior"):
                        prior_known.setdefault(str(body["behavior"]), f"模板引导前序候选 {boot_label}")
                else:
                    rejected_records.append({
                        "name": raw_cand.get("name"),
                        "label": boot_label,
                        "digest": body.get("digest"),
                        "behavior": body.get("behavior"),
                        "status": body.get("status"),
                        "problems": list(body.get("problems") or []),
                        "proposer_model": chosen_model,
                    })

            entries: list[dict[str, Any]] = []
            step_plan_id: str | None = None
            evaluated_records: list[dict[str, Any]] = []
            if valid_cands:
                step_plan_id = digest({
                    "run": run_id,
                    "bootstrap_step": step,
                    "measurement": measurement,
                    "candidates": [c["digest"] for c in valid_cands],
                })
                boot_jobs = [(incumbent, "incumbent", None)] + [
                    (c["harness"], "candidate", c["name"]) for c in valid_cands
                ]
                entries = self._fast_track_templates(
                    run_id, 1, boot_jobs, snapshot, step_plan_id, bootstrap_step=step, notify=False,
                )
                shared_probe_cache = (
                    self._prefetch_round_v2_metadata(
                        run_id, 1, valid_cands, entries, incumbent_harness=incumbent
                    )
                    if any(usable(e) for e in entries)
                    else {}
                )
                inc_by_task: dict[str, list[dict[str, Any]]] = {}
                for task in self.tasks:
                    inc_by_task[task.id] = [
                        e for e in entries
                        if e.get("role") == "incumbent" and e.get("task") == task.id and usable(e)
                    ]
                conf = adjusted_confidence(self.suite.gates.confidence, len(valid_cands))
                for cand in valid_cands:
                    pairs: list[TaskPair] = []
                    missing_tasks: list[str] = []
                    task_scores: dict[str, float] = {}
                    group_vals: dict[str, list[float]] = {}
                    for task in self.tasks:
                        own = [
                            e for e in entries
                            if e.get("role") == "candidate"
                            and e.get("candidate") == cand["name"]
                            and e.get("task") == task.id
                            and usable(e)
                        ]
                        theirs = inc_by_task.get(task.id, [])
                        if not own or not theirs:
                            missing_tasks.append(task.id)
                            continue
                        own_evals = tuple(self._evaluation(e) for e in own)
                        their_evals = tuple(self._evaluation(e) for e in theirs)
                        v2_meta = self._task_pair_v2_metadata(
                            task, own, own_evals, cand.get("harness"),
                            run_id=run_id, generation=1, incumbent_entries=theirs,
                            shared_probe_cache=shared_probe_cache,
                        )
                        sc = float(sum(ev.score() for ev in own_evals) / len(own_evals))
                        if math.isfinite(sc):
                            task_scores[task.id] = sc
                            grp = str(getattr(task, "dataset", "") or task.id.partition(":")[0])
                            group_vals.setdefault(grp, []).append(sc)
                        pairs.append(self._build_task_pair(
                            task,
                            own_evals,
                            their_evals,
                            v2_meta,
                        ))
                    all_present = (
                        len(missing_tasks) == 0
                        and len(pairs) == len(self.tasks)
                        and len(task_scores) == len(self.tasks)
                    )
                    det_score = (
                        sum(task_scores.values()) / len(task_scores)
                        if task_scores
                        else None
                    )
                    group_scores = {
                        g: round(sum(vs) / len(vs), 6)
                        for g, vs in group_vals.items()
                        if vs
                    }
                    group_balanced = bool(group_inc_agent) and all(
                        group_scores.get(g, float("-inf")) >= group_inc_agent[g] - BOOTSTRAP_GROUP_TOLERANCE
                        for g in group_inc_agent
                    )
                    if pairs:
                        det_obj = compare_suite(
                            pairs,
                            self.suite.gates,
                            {"run": run_id, "bootstrap_step": step, "candidate": cand["name"]},
                            confidence=conf,
                            deterministic=True,
                            incumbent_is_naive_template=boot_inc_naive,
                        )
                        probe_verdict = evaluate_probe_gate(
                            pairs,
                            self.suite.gates,
                            min_required_rate=min_probe_rate,
                            incumbent_is_naive_template=boot_inc_naive,
                        )
                        probe_passed = bool(probe_verdict.passed)
                        probe_rate = probe_verdict.candidate_pass_rate
                        diag_passed = (not det_obj.diagnostic_violations and not det_obj.diagnostic_errors)
                        det_delta = det_obj.delta
                        det_reason = det_obj.reason
                        diag_viols = dict(det_obj.diagnostic_violations)
                        diag_errs = dict(det_obj.diagnostic_errors)
                    else:
                        probe_passed = False
                        probe_rate = None
                        diag_passed = False
                        det_delta = None
                        det_reason = "missing_tasks:" + ",".join(missing_tasks)
                        diag_viols = {}
                        diag_errs = {}

                    hard_gates_passed = (
                        all_present
                        and det_score is not None
                        and math.isfinite(det_score)
                        and probe_passed
                        and diag_passed
                    )
                    rec: dict[str, Any] = {
                        "name": cand["name"],
                        "label": cand["label"],
                        "step": step,
                        "digest": cand["digest"],
                        "behavior": cand.get("behavior"),
                        "status": "evaluated",
                        "summary": cand.get("summary", ""),
                        "proposal": cand.get("proposal", ""),
                        "agent": cand.get("agent"),
                        "changes": cand.get("changes", []),
                        "smoke": cand.get("smoke"),
                        "warnings": cand.get("warnings", []),
                        "proposer_model": cand.get("proposer_model") or chosen_model,
                        "det_score": (
                            round(det_score, 6)
                            if det_score is not None and math.isfinite(det_score)
                            else None
                        ),
                        "delta_vs_seed_tpl": (
                            round(float(det_delta), 6) if finite_float(det_delta) is not None else None
                        ),
                        "task_scores": {k: round(v, 6) for k, v in task_scores.items()},
                        "group_scores": group_scores,
                        "group_balanced": group_balanced,
                        "probe_passed": probe_passed,
                        "probe_pass_rate": (
                            round(float(probe_rate), 4) if finite_float(probe_rate) is not None else None
                        ),
                        "diag_passed": diag_passed,
                        "diagnostic_violations": diag_viols,
                        "diagnostic_errors": diag_errs,
                        "hard_gates_passed": hard_gates_passed,
                        "missing": missing_tasks,
                        "decision_reason": det_reason,
                        **({"template_digest": cand["template_digest"]} if cand.get("template_digest") else {}),
                        **(
                            {"non_template_shell_digest": cand["non_template_shell_digest"]}
                            if cand.get("non_template_shell_digest")
                            else {}
                        ),
                        **({"modules_digest": cand["modules_digest"]} if cand.get("modules_digest") else {}),
                        **({"modules_changed": True} if _candidate_has_module_changes(cand) else {}),
                        **({"template_sig": cand["template_sig"]} if cand.get("template_sig") is not None else {}),
                    }
                    evaluated_records.append(rec)

            # Update specialist-preserving bootstrap frontier (overall leader + distinct probe/group specialists)
            merged_by_beh: dict[str, dict[str, Any]] = {}
            for existing_item in (*frontier, *evaluated_records):
                if finite_float(existing_item.get("det_score")) is None:
                    continue
                beh_key = str(existing_item.get("behavior") or existing_item.get("digest") or "")
                if not beh_key:
                    continue
                prev_item = merged_by_beh.get(beh_key)
                if prev_item is None or _frontier_rank(existing_item) > _frontier_rank(prev_item):
                    merged_by_beh[beh_key] = dict(existing_item)
            frontier = _select_bootstrap_frontier(
                list(merged_by_beh.values()),
                rank_fn=_frontier_rank,
                inc_tpl_score=inc_tpl_score,
                group_names=tuple(sorted(group_inc_agent.keys())),
                base_width=BOOTSTRAP_FRONTIER_WIDTH,
                max_saved=BOOTSTRAP_FRONTIER_MAX_SAVED,
            )

            step_best_vals = [
                sc for item in (*frontier, *evaluated_records)
                if (sc := finite_float(item.get("det_score"))) is not None
            ]
            new_best_score = max([best_score, *step_best_vals]) if step_best_vals else best_score
            step_gain = round(new_best_score - best_score, 6)
            best_score = new_best_score
            step_gains.append(step_gain)

            hard_best_vals = [
                sc for item in (*frontier, *evaluated_records)
                if item.get("hard_gates_passed") and (sc := finite_float(item.get("det_score"))) is not None
            ]
            new_best_hard_score = max([best_hard_score, *hard_best_vals]) if hard_best_vals else best_hard_score
            hard_step_gain = round(new_best_hard_score - best_hard_score, 6)
            best_hard_score = new_best_hard_score
            hard_step_gains.append(hard_step_gain)

            eff_gains = [max(g, hg) for g, hg in zip(step_gains, hard_step_gains, strict=True)]
            hard_frontier = [item for item in frontier if item.get("hard_gates_passed")]
            best_hard = hard_frontier[0] if hard_frontier else None
            bh_score = finite_float(best_hard.get("det_score")) if best_hard is not None else None
            plateau_grad_floor = max(inc_tpl_score + 0.05, 0.50 * inc_agent_score)

            def _cand_strong_and_healthy(item: Mapping[str, Any] | None) -> tuple[bool, bool, float | None]:
                if item is None:
                    return False, False, None
                sc = finite_float(item.get("det_score"))
                pr = finite_float(item.get("probe_pass_rate"))
                probes_ok = bool(item.get("probe_passed")) and (
                    min_probe_rate is None or pr is None or pr >= min_probe_rate
                )
                strong = (
                    sc is not None
                    and (sc - inc_tpl_score) > BOOTSTRAP_PLATEAU_MIN_SCORE_OVER_SEED
                    and probes_ok
                )
                groups_ok = (
                    isinstance(item.get("group_scores"), Mapping)
                    and bool(item["group_scores"])
                    and all(
                        (gv := finite_float(v)) is not None and (gv - inc_tpl_score) >= 0.10
                        for v in item["group_scores"].values()
                    )
                )
                return strong, groups_ok, sc

            def _pick_graduatable(
                *,
                max_group_deficit: float,
                reason_prefix: str,
                candidates_hard: Sequence[Mapping[str, Any]] = hard_frontier,
            ) -> tuple[dict[str, Any] | None, bool, str]:
                if not candidates_hard:
                    return None, False, "hard_gates_not_passed"
                first_reason = "hard_gates_not_passed"
                for idx_h, cand_h in enumerate(candidates_hard):
                    ok_h, reason_h = _bootstrap_graduation_gate(
                        cand_h,
                        inc_tpl_score=inc_tpl_score,
                        inc_agent_score=inc_agent_score,
                        group_inc_agent=group_inc_agent,
                        max_group_deficit=max_group_deficit,
                        reason_prefix=reason_prefix,
                    )
                    if idx_h == 0:
                        first_reason = reason_h
                    if ok_h:
                        return dict(cand_h), True, reason_h
                return dict(candidates_hard[0]), False, first_reason

            completed = False
            graduated = False
            exit_reason: str | None = None
            graduated_cand: dict[str, Any] | None = None

            base_cand, base_ok, _ = _pick_graduatable(
                max_group_deficit=BOOTSTRAP_EARLY_PLATEAU_MAX_GROUP_DEFICIT,
                reason_prefix="plateau",
            )
            early_strong, early_groups_healthy, early_score = _cand_strong_and_healthy(base_cand)

            early_exit_margin = BOOTSTRAP_EARLY_GRAD_MARGIN if (max_steps >= 2 and step < max_steps) else 0.0

            if (
                base_ok
                and base_cand is not None
                and early_score is not None
                and early_score >= inc_agent_score + early_exit_margin
                and bool(base_cand.get("group_balanced"))
            ):
                completed = True
                graduated = True
                exit_reason = "reached_agent_baseline"
                graduated_cand = dict(base_cand)
            elif (
                step >= 2
                and base_ok
                and base_cand is not None
                and early_strong
                and early_score is not None
                and (
                    (eff_gains and eff_gains[-1] < BOOTSTRAP_PLATEAU_MIN_GAIN)
                    or (early_score >= inc_agent_score + early_exit_margin and early_groups_healthy)
                )
            ):
                completed = True
                graduated = True
                exit_reason = "plateau_hard_gates_passed"
                graduated_cand = dict(base_cand)
            elif step >= 2 and (
                len(eff_gains) >= 2
                and eff_gains[-2] < BOOTSTRAP_NO_PROGRESS_MIN_GAIN
                and eff_gains[-1] < BOOTSTRAP_NO_PROGRESS_MIN_GAIN
            ):
                completed = True
                plat_cand, plat_ok, plat_reason = _pick_graduatable(
                    max_group_deficit=BOOTSTRAP_MAX_STEPS_MAX_GROUP_DEFICIT,
                    reason_prefix="plateau",
                )
                plat_score = finite_float(plat_cand.get("det_score")) if plat_cand is not None else None
                if (
                    plat_ok
                    and plat_cand is not None
                    and plat_score is not None
                    and plat_score > inc_tpl_score
                    and plat_score >= plateau_grad_floor
                ):
                    graduated = True
                    exit_reason = "plateau_hard_gates_passed"
                    graduated_cand = dict(plat_cand)
                else:
                    graduated = False
                    exit_reason = (
                        "no_progress"
                        if (best_hard is None or bh_score is None or bh_score < plateau_grad_floor)
                        else plat_reason
                    )
            elif (
                step >= 2
                and best_score < 0.50 * inc_agent_score
                and (not eff_gains or eff_gains[-1] < BOOTSTRAP_PLATEAU_MIN_GAIN)
            ):
                completed = True
                graduated = False
                exit_reason = "below_half_agent_baseline"
            elif step >= max_steps:
                completed = True
                max_cand, max_ok, max_reason = _pick_graduatable(
                    max_group_deficit=BOOTSTRAP_MAX_STEPS_MAX_GROUP_DEFICIT,
                    reason_prefix="max_steps",
                )
                max_score = finite_float(max_cand.get("det_score")) if max_cand is not None else None
                if max_steps == 1:
                    if (
                        max_ok
                        and max_cand is not None
                        and max_score is not None
                        and max_score >= inc_agent_score
                    ):
                        graduated = True
                        exit_reason = max_reason
                        graduated_cand = dict(max_cand)
                    else:
                        ss_cand = next(
                            (
                                dict(c)
                                for c in hard_frontier
                                if _bootstrap_cold_start_stepping_stone_eligible(
                                    c,
                                    inc_tpl_score=inc_tpl_score,
                                    inc_agent_score=inc_agent_score,
                                    group_inc_agent=group_inc_agent,
                                    max_group_deficit=BOOTSTRAP_MAX_STEPS_MAX_GROUP_DEFICIT,
                                )
                            ),
                            None,
                        )
                        if ss_cand is not None:
                            graduated = True
                            exit_reason = "cold_start_stepping_stone"
                            graduated_cand = dict(ss_cand)
                        else:
                            graduated = False
                            if (
                                max_score is not None
                                and inc_tpl_score < max_score < inc_agent_score
                                and max_reason in ("max_steps_hard_gates_passed", "max_steps_below_agent_baseline")
                            ):
                                exit_reason = "single_step_stepping_stone"
                            else:
                                exit_reason = max_reason
                elif max_ok and max_cand is not None:
                    graduated = True
                    exit_reason = max_reason
                    graduated_cand = dict(max_cand)
                else:
                    graduated = False
                    exit_reason = max_reason

            self._log(run_id, "bootstrap_step_finished", {
                "step": step,
                "max_steps": max_steps,
                "plan_id": step_plan_id,
                "measurement": measurement,
                **({"base_measurement": base_measurement} if base_measurement is not None else {}),
                "orchestration_digest": orchestration_digest,
                "inc_agent_score": round(inc_agent_score, 6),
                "inc_tpl_score": round(inc_tpl_score, 6),
                "best_score": round(best_score, 6),
                "step_gain": step_gain,
                "best_hard_score": round(best_hard_score, 6),
                "hard_step_gain": hard_step_gain,
                "candidates": [*evaluated_records, *rejected_records],
                "episodes": entries,
                "frontier": frontier,
                "completed": completed,
                "graduated": graduated,
                "exit_reason": exit_reason,
                **({"graduated_candidate": graduated_cand} if graduated_cand is not None else {}),
            })
            if completed:
                if graduated and graduated_cand is not None:
                    try:
                        grad_harness = resolve(str(graduated_cand["digest"]))
                    except HarnessError:
                        return None
                    return {**graduated_cand, "harness": grad_harness}
                if inc_tpl_score <= COLD_START_NAIVE_LOCAL_SCORE:
                    boot_drafts = _select_cold_start_drafts(
                        [*frontier, *evaluated_records, *bootstrap_draft_pool],
                        max_drafts=max(1, int(self.config.beam_width)),
                        target_probe_bar=probe_target_rate,
                        max_diagnostic_violation_rate=gate_policy.max_diagnostic_violation_rate,
                    )
                    for boot_draft in boot_drafts:
                        self._persist_cold_start_draft(
                            run_id, 1, incumbent, boot_draft, source="bootstrap", bootstrap_step=step
                        )
                return None
        return None

    def _round(
        self,
        run_id: str,
        view: dict[str, Any],
        state: State,
        *,
        graduated_candidate: dict[str, Any] | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> None:
        incumbent = resolve(state.incumbent)
        prev_target_bar = getattr(self, "_active_target_probe_bar", None)
        self._active_target_probe_bar = self._calibrated_target_probe_bar(
            view,
            incumbent.digest,
            mode="outer",
            incumbent_is_naive_template=self._incumbent_is_naive_template(
                view, incumbent_digest=incumbent.digest
            ),
        )
        self._last_session_drafts = []
        try:
            self._round_impl(
                run_id,
                view,
                state,
                incumbent=incumbent,
                graduated_candidate=graduated_candidate,
                stop=stop,
            )
        finally:
            self._active_target_probe_bar = prev_target_bar

    def _round_impl(
        self,
        run_id: str,
        view: dict[str, Any],
        state: State,
        *,
        incumbent: Harness,
        graduated_candidate: dict[str, Any] | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> None:
        generation = state.generation
        self._active_run_id = run_id
        self._ensure_model_context(run_id, generation=generation)
        last = view["rounds"][-1] if view["rounds"] else {}
        unfinished_same = last if last.get("generation") == generation and not last["finished"] else {}
        plan = unfinished_same.get("plan")
        measurement = self._measurement()
        base_measurement = self._base_measurement()
        orchestration_digest = self._orchestration_digest()
        is_graduation = (
            bool(plan.get("bootstrap_graduation"))
            if plan
            else bool(graduated_candidate is not None and generation > 0)
        )
        ledger_relay_ckpts = (
            self._load_relay_stage_checkpoints(
                run_id, generation, incumbent, view, measurement, base_measurement
            )
            if (not plan and not is_graduation and generation > 0 and self.config.stages > 1)
            else {}
        )
        resuming_relay = (
            not plan
            and not is_graduation
            and generation > 0
            and self.config.stages > 1
            and (
                bool(ledger_relay_ckpts)
                or (
                    bool(unfinished_same.get("relay_stages"))
                    and any(
                        self._plan_measurement_matches(
                            st,
                            measurement=measurement,
                            harness=incumbent,
                            base_measurement=base_measurement,
                        )
                        for st in (unfinished_same.get("relay_stages") or ())
                    )
                    and unfinished_same.get("incumbent") == incumbent.digest
                    and unfinished_same.get("expert_until") is not None
                    and isinstance(unfinished_same.get("guidance"), dict)
                )
            )
        )
        if plan:
            if plan["incumbent"] != incumbent.digest:
                raise ValueError("the interrupted round was planned for another incumbent than the run's finished "
                                 "rounds name; the ledger is inconsistent")
            snapshot = Snapshot(plan["expert_until"], plan["guidance"])
        elif resuming_relay:
            if (
                unfinished_same.get("expert_until") is not None
                and isinstance(unfinished_same.get("guidance"), dict)
            ):
                snapshot = Snapshot(int(unfinished_same["expert_until"]), dict(unfinished_same["guidance"]))
            else:
                ckpt_restored = restore_relay_checkpoint_state(
                    ledger_relay_ckpts,
                    total_stages=self.config.stages,
                    default_starting_digest=incumbent.digest,
                    default_starting_label="incumbent",
                    default_elites=state.frontier,
                    beam_width=self.config.beam_width,
                )
                if ckpt_restored["expert_until"] is not None and isinstance(ckpt_restored["guidance"], dict):
                    snapshot = Snapshot(ckpt_restored["expert_until"], dict(ckpt_restored["guidance"]))
                else:
                    with Ledger(self.ledger_path) as ledger:
                        until = ledger.last_seq()
                        snapshot = Snapshot(
                            until,
                            {
                                task.id: _guidance_digest(expert.guidance(ledger, task, until=until))
                                for task in self.tasks
                            },
                        )
        else:
            with Ledger(self.ledger_path) as ledger:
                until = ledger.last_seq()
                snapshot = Snapshot(until, {task.id: _guidance_digest(expert.guidance(ledger, task, until=until))
                                            for task in self.tasks})
        pre_entries: list[dict[str, Any]] | None = None
        reused_incumbent: list[dict[str, Any]] | None = None
        inc_refresh_reps: int | None = None
        inc_refresh_tasks: dict[str, int] | None = None
        if generation == 0 and not plan:
            self._check_seed_invariance_advisory(run_id, view, incumbent)
            warm_inc, prior_ft_inc = self._prior_run_incumbent_gen0_profile(run_id, incumbent)
            gen0_reps = self._gen0_repeats(warm_start_incumbent=warm_inc, prior_ft_adopted=prior_ft_inc)
        elif generation == 0 and plan:
            gen0_reps = int(plan.get("incumbent_repeats") or self.config.repeats)
        else:
            gen0_reps = self.config.repeats
        defer_reprobe_this_gen = getattr(self, "_defer_voi_reprobe_for_gen", None) == int(generation)
        voi_reprobe_due, voi_reprobe_reason = (
            (False, "")
            if defer_reprobe_this_gen
            else _voi_reprobe_due(view, max_episode_seconds=self.config.minutes * 60.0)
        )
        gates_obj = getattr(getattr(self, "suite", None), "gates", None)
        raw_md = getattr(gates_obj, "min_delta", None)
        eff_min_delta = (
            float(raw_md)
            if isinstance(raw_md, (int, float))
            and not isinstance(raw_md, bool)
            and math.isfinite(float(raw_md))
            and float(raw_md) > 0.0
            else AUTO_FAST_TRACK_DEFAULT_MIN_DELTA
        )
        voi_probe_record: dict[str, Any] | None = None
        stall_is_shrinkage = _fast_track_stall_is_shrinkage(view, min_delta=eff_min_delta)
        stall_is_probe_blocked = _fast_track_stall_is_probe_blocked(view)
        stall_runtime_blocked = _fast_track_stall_reset_blocked(
            view, max_episode_seconds=self.config.minutes * 60.0
        )[0]
        latest_rp_for_stall = _latest_voi_reprobe(view, incumbent=incumbent.digest)
        recent_rp_for_stall = bool(
            latest_rp_for_stall is not None
            and (generation - int(latest_rp_for_stall.get("generation") or 0)) < FAST_TRACK_STALL_RESET
        )
        stall_preprobe_due = bool(
            not voi_reprobe_due
            and not recent_rp_for_stall
            and _trailing_unadopted_fast_track_rounds(view) >= FAST_TRACK_STALL_RESET
            and not stall_is_shrinkage
            and not stall_is_probe_blocked
            and not stall_runtime_blocked
        )
        if (
            (voi_reprobe_due or stall_preprobe_due)
            and generation > 0
            and not is_graduation
            and not plan
            and self.config.auto_fast_track
            and not self.config.template_fast_track
        ):
            eff_probe_reason = (
                voi_reprobe_reason
                if voi_reprobe_due
                else f"fast_track_stall_reset>={FAST_TRACK_STALL_RESET}"
            )
            voi_probe_record = self._run_incumbent_voi_probe(
                run_id,
                generation,
                incumbent,
                view,
                snapshot,
                measurement,
                reason=eff_probe_reason,
                min_delta=eff_min_delta,
            )
            if voi_probe_record is not None:
                prior_probes = [
                    r for r in (view.get("voi_reprobes") or ())
                    if isinstance(r, Mapping)
                    and not (
                        int(r.get("generation") or 0) == generation
                        and str(r.get("incumbent") or "") == incumbent.digest
                    )
                ]
                view = {**view, "voi_reprobes": [*prior_probes, voi_probe_record]}
                voi_reprobe_due = False
        stall_reset_probe = (
            generation > 0
            and not is_graduation
            and self.config.auto_fast_track
            and not self.config.template_fast_track
            and (
                bool(voi_probe_record.get("positive_voi"))
                if voi_probe_record is not None
                else (
                    (
                        _trailing_unadopted_fast_track_rounds(view) >= FAST_TRACK_STALL_RESET
                        and not stall_is_shrinkage
                        and not stall_is_probe_blocked
                        and not stall_runtime_blocked
                        and not (
                            recent_rp_for_stall
                            and latest_rp_for_stall is not None
                            and not bool(latest_rp_for_stall.get("positive_voi"))
                        )
                    )
                    or voi_reprobe_due
                )
            )
        )

        def _plan_incumbent_strategy(
            has_candidates: bool, *, is_fast: bool
        ) -> tuple[list[dict[str, Any]] | None, int | None, dict[str, int] | None]:
            if is_fast or not has_candidates or stall_reset_probe or generation <= 0:
                return None, None, None
            reused_pack = self._reusable_incumbent_episodes(view, incumbent, snapshot, measurement, generation)
            if is_graduation:
                if not self.config.reuse_incumbent:
                    return None, None, None
                pool_entries = self._unbiased_incumbent_pool_entries(view, incumbent, snapshot, measurement, generation)
                pool_counts = {tid: len(vals) for tid, vals in pool_entries.items()}
                min_hist = min((pool_counts.get(task.id, 0) for task in self.tasks), default=0) if self.tasks else 0
                t_cap_g = getattr(getattr(getattr(self, "suite", None), "gates", None), "task_cap", None)
                has_unstable_hist = any(
                    _task_entries_unstable_for_reuse(pool_entries.get(task.id, ()), task_cap=t_cap_g)
                    for task in self.tasks
                )
                eff_min_pool = self._effective_incumbent_min_pool_reps()
                if reused_pack is not None and min_hist >= eff_min_pool and not has_unstable_hist:
                    return reused_pack[0], None, None
                targeted_grad = self._targeted_incumbent_reuse_plan(
                    view,
                    incumbent,
                    snapshot,
                    measurement,
                    generation,
                    min_pool_reps=eff_min_pool,
                )
                if targeted_grad is not None:
                    return targeted_grad[0], None, targeted_grad[1]
                if min_hist >= 2 and self.config.repeats >= 2:
                    return None, 1, None
                return None, None, None
            if reused_pack is not None:
                return reused_pack[0], None, None
            targeted = self._targeted_incumbent_reuse_plan(view, incumbent, snapshot, measurement, generation)
            if targeted is not None:
                return targeted[0], None, targeted[1]
            refresh = self._incremental_incumbent_refresh_repeats(view, incumbent, snapshot, measurement, generation)
            if refresh is not None:
                return None, refresh, None
            refresh_tasks = self._incremental_incumbent_refresh_tasks(
                view, incumbent, snapshot, measurement, generation
            )
            if refresh_tasks is not None:
                return None, None, refresh_tasks
            return None, None, None

        def _round_plan_matches_env(
            plan_obj: Mapping[str, Any] | None,
            cand_objs: Sequence[Mapping[str, Any]] = (),
        ) -> bool:
            if not isinstance(plan_obj, Mapping):
                return False
            if plan_obj.get("measurement") == measurement:
                return True
            if self._model_tools_enabled() and not self._harness_uses_model_tools(incumbent):
                plan_base = plan_obj.get("base_measurement")
                if (
                    plan_base
                    and base_measurement
                    and plan_base == base_measurement
                    and not any(
                        self._harness_uses_model_tools(item.get("harness"))
                        for item in cand_objs
                        if isinstance(item, Mapping)
                    )
                ):
                    return True
            return False

        plan_cand_harnesses: list[dict[str, Any]] = []
        if plan and plan.get("measurement") != measurement and self._model_tools_enabled():
            for item in plan.get("candidates") or ():
                if isinstance(item, Mapping) and item.get("digest"):
                    with contextlib.suppress(HarnessError):
                        plan_cand_harnesses.append({"harness": resolve(item["digest"])})
        same_plan_resume = bool(plan and _round_plan_matches_env(plan, plan_cand_harnesses))
        if same_plan_resume and generation == 0 and self.config.use_prior_runs:
            gen0_prior_resume = self._reusable_prior_run_gen0_episodes(
                run_id, incumbent, snapshot, measurement, required_repeats=gen0_reps
            )
            if gen0_prior_resume is not None:
                reused_incumbent, inc_refresh_tasks = gen0_prior_resume
        elif same_plan_resume and not bool(plan.get("fast_track")) and plan.get("candidates") and not stall_reset_probe:
            reused_incumbent, inc_refresh_reps, inc_refresh_tasks = _plan_incumbent_strategy(True, is_fast=False)
            if (
                reused_incumbent is None
                and not inc_refresh_tasks
                and plan.get("incumbent_refresh_repeats")
                and inc_refresh_reps is None
            ):
                # Prior plan requested incremental refresh, verify pool still suffices before keeping it
                counts = self._unbiased_incumbent_pool_counts(view, incumbent, snapshot, measurement, generation)
                if self.tasks and all(counts.get(t.id, 0) >= 2 for t in self.tasks):
                    inc_refresh_reps = int(plan["incumbent_refresh_repeats"])
            elif (
                reused_incumbent is None
                and inc_refresh_reps is None
                and not inc_refresh_tasks
                and isinstance(plan.get("incumbent_refresh_tasks"), Mapping)
            ):
                inc_refresh_tasks = {str(k): int(v) for k, v in plan["incumbent_refresh_tasks"].items()}
        full_incumbent_reused = bool(reused_incumbent) and not inc_refresh_tasks
        round_seg_mono = time.monotonic()
        round_seg_outage0 = self._current_outage_seconds()
        prior_round_active_s = _prior_round_active_seconds(unfinished_same) if unfinished_same else 0.0

        def _active_round_wall_seconds() -> float:
            seg_elapsed = max(0.0, time.monotonic() - round_seg_mono)
            seg_outage = max(0.0, self._current_outage_seconds() - round_seg_outage0)
            return round(max(0.1, prior_round_active_s + max(0.0, seg_elapsed - seg_outage)), 1)

        self._log(run_id, "round_started", {"generation": generation, "incumbent": incumbent.digest, "owner": owner(),
                                            "expert_until": snapshot.until, "guidance": snapshot.guidance,
                                            **({"resume_plan": plan["id"],
                                                **({"incumbent_reused": full_incumbent_reused}
                                                   if same_plan_resume else {})} if plan else {}),
                                            **({"resume_relay": True} if resuming_relay else {}),
                                            **({"bootstrap_graduation": True} if is_graduation else {})})
        if plan:
            prior_cands = {
                str(c.get("name") or ""): c
                for c in (unfinished_same.get("candidates") or ())
                if isinstance(c, Mapping) and c.get("name")
            }
            candidates = []
            for item in plan["candidates"]:
                merged = {**item, "harness": resolve(item["digest"])}
                prior_c = prior_cands.get(str(item.get("name") or ""))
                if prior_c:
                    for meta_key in ("beam_branch", "beam_parent", "beam_parent_label", "base"):
                        if merged.get(meta_key) is None and prior_c.get(meta_key) is not None:
                            merged[meta_key] = prior_c[meta_key]
                candidates.append(merged)
            fast_tracked = bool(plan.get("fast_track"))
            if not _round_plan_matches_env(plan, candidates):
                # the data, code or runtime changed while the round was interrupted (an upgrade, a new DSH): its
                # episodes so far measured something else. The same candidates under the same expert guidance are
                # measured again, every slot, under a new plan; nothing of the old one is reused, and its episodes
                # stay in the ledger and in the run's cost.
                if not fast_tracked and candidates and not stall_reset_probe:
                    reused_incumbent, inc_refresh_reps, inc_refresh_tasks = _plan_incumbent_strategy(
                        True, is_fast=False
                    )
                full_incumbent_reused = bool(reused_incumbent) and not inc_refresh_tasks
                plan = {**{key: value for key, value in plan.items()
                           if key not in ("id", "replaces", "reason", "base_measurement", "orchestration_digest",
                                          "incumbent_reused", "incumbent_refresh_repeats", "incumbent_refresh_tasks")},
                        "measurement": measurement,
                        **({"base_measurement": base_measurement} if base_measurement is not None else {}),
                        "orchestration_digest": orchestration_digest,
                        "replaces": plan["id"], "reason": "environment_changed",
                        **({"incumbent_reused": True} if full_incumbent_reused else {}),
                        **({"incumbent_refresh_repeats": inc_refresh_reps}
                           if inc_refresh_reps is not None and not reused_incumbent else {}),
                        **({"incumbent_refresh_tasks": dict(inc_refresh_tasks)} if inc_refresh_tasks else {})}
                plan["id"] = digest({"run": run_id, **plan})
                self._log(run_id, "round_planned", plan)
        else:
            if not generation:
                candidates = []
                fast_tracked = False
            elif is_graduation and graduated_candidate is not None:
                grad_harness = graduated_candidate.get("harness") or resolve(str(graduated_candidate["digest"]))
                grad_agent_obj = getattr(grad_harness, "agent", None)
                grad_agent = (
                    asdict(grad_agent_obj)
                    if grad_agent_obj is not None
                    else graduated_candidate.get("agent")
                )
                grad_behavior = str(
                    graduated_candidate.get("behavior") or _safe_behavior(grad_harness, grad_harness.digest)
                )
                grad_tpl_dig = graduated_candidate.get("template_digest") or _safe_template_digest(grad_harness)
                grad_shell_dig = (
                    graduated_candidate.get("non_template_shell_digest") or _safe_shell_digest(grad_harness)
                )
                grad_tpl_sig = _normalize_template_sig(graduated_candidate.get("template_sig"))
                grad_body: dict[str, Any] = {
                    "generation": generation,
                    "name": "a",
                    "status": "proposed",
                    "digest": grad_harness.digest,
                    "behavior": grad_behavior,
                    "parent": incumbent.digest,
                    "base": None,
                    "summary": str(
                        graduated_candidate.get("summary")
                        or f"模板引导毕业候选（步 {graduated_candidate.get('step', '?')}）"
                    ),
                    "proposal": str(graduated_candidate.get("proposal") or ""),
                    "agent": grad_agent,
                    "changes": list(graduated_candidate.get("changes") or []),
                    "smoke": graduated_candidate.get("smoke"),
                    "problems": [],
                    "warnings": list(graduated_candidate.get("warnings") or []),
                    "origin_label": str(graduated_candidate.get("label") or f"boot_g{generation}a"),
                    "bootstrap_graduated": True,
                    "bootstrap_step": graduated_candidate.get("step"),
                    "bootstrap_det_score": graduated_candidate.get("det_score"),
                    "template_only": True,
                    "trivial_doc_edit": False,
                    **({"template_digest": grad_tpl_dig} if grad_tpl_dig else {}),
                    **({"non_template_shell_digest": grad_shell_dig} if grad_shell_dig else {}),
                    **({"template_sig": list(grad_tpl_sig)} if grad_tpl_sig is not None else {}),
                    **(
                        {"proposer_model": graduated_candidate["proposer_model"]}
                        if graduated_candidate.get("proposer_model")
                        else {}
                    ),
                }
                self._log(run_id, "candidate_proposed", grad_body)
                candidates = [{
                    "name": "a",
                    "digest": grad_harness.digest,
                    "harness": grad_harness,
                    "template_only": True,
                    "bootstrap_graduated": True,
                    **({"template_digest": grad_tpl_dig} if grad_tpl_dig else {}),
                    **({"non_template_shell_digest": grad_shell_dig} if grad_shell_dig else {}),
                    **({"template_sig": list(grad_tpl_sig)} if grad_tpl_sig is not None else {}),
                }]
                fast_tracked = False
            elif self.config.stages > 1 and (
                resuming_relay or (not self._fast_track_regime(generation, view) and not stall_reset_probe)
            ):
                candidates = self._relay_propose(run_id, generation, incumbent, view, state, snapshot, measurement)
                # Refresh view after relay stages so same-generation incumbent refresh episodes logged in
                # relay_stage_finished are immediately visible to _plan_incumbent_strategy and _pool_incumbent_entries.
                with contextlib.suppress(Exception):
                    refreshed_view = self.view(run_id)
                    refreshed_rounds = refreshed_view.get("rounds") or ()
                    if (
                        refreshed_rounds
                        and int(refreshed_rounds[-1].get("generation", -1)) == generation
                        and refreshed_rounds[-1].get("relay_stages")
                    ):
                        view = refreshed_view
                fast_tracked = self._fast_track(generation, candidates, view)
            else:
                candidates = self._propose(run_id, generation, incumbent, view, state, snapshot)
                fast_tracked = self._fast_track(generation, candidates, view)
            plan_candidates = []
            for item in candidates:
                row = {key: item[key] for key in ("name", "digest")}
                if item.get("template_only"):
                    row["template_only"] = True
                if item.get("trivial_doc_edit"):
                    row["trivial_doc_edit"] = True
                if isinstance(item.get("runtime_speedup"), Mapping):
                    row["runtime_speedup"] = dict(item["runtime_speedup"])
                if item.get("relay_origin"):
                    row["relay_origin"] = item["relay_origin"]
                if item.get("bootstrap_graduated"):
                    row["bootstrap_graduated"] = True
                if item.get("fast_track_only_gate"):
                    row["fast_track_only_gate"] = True
                for meta_key in ("beam_branch", "beam_parent", "beam_parent_label", "base"):
                    if item.get(meta_key) is not None:
                        row[meta_key] = item[meta_key]
                plan_candidates.append(row)
            if (
                not fast_tracked
                and not is_graduation
                and generation == self.config.generations
                and self.config.auto_fast_track
                and _fast_track_eligible_candidates(candidates)
                and self._auto_fast_track_state(view)[0]
                and self._incumbent_has_complete_agent_episodes(view, incumbent.digest)
            ):
                probe_plan = {
                    "schema": "ecogym.round-plan/1", "generation": generation, "incumbent": incumbent.digest,
                    "measurement": measurement,
                    **({"base_measurement": base_measurement} if base_measurement is not None else {}),
                    "orchestration_digest": orchestration_digest,
                    "expert_until": snapshot.until, "guidance": snapshot.guidance,
                    "candidates": plan_candidates, "fast_track": True,
                }
                probe_plan["id"] = digest({"run": run_id, **probe_plan})
                probe_jobs = [(incumbent, "incumbent", None)] + [
                    (item["harness"], "candidate", item["name"]) for item in candidates
                ]
                tag = run_id.partition(":")[2] or run_id
                probe_dir = ecogym_home() / "trajectories" / f"fast-{tag}-g{generation}-{probe_plan['id'][:8]}"
                probe_ep_prefix = f"fast:{tag}-g{generation}-"

                def _cleanup_probe(entries_to_drop: Sequence[dict[str, Any]] = ()) -> None:
                    dirs: set[Path] = {probe_dir}
                    for entry in entries_to_drop:
                        ep_id = entry.get("episode")
                        if ep_id:
                            self._evaluations.pop(ep_id, None)
                        pred = entry.get("predictions")
                        if pred:
                            dirs.add(Path(pred).parent)
                    for key in [k for k in self._evaluations if k.startswith(probe_ep_prefix)]:
                        self._evaluations.pop(key, None)
                    for d in dirs:
                        shutil.rmtree(d, ignore_errors=True)

                try:
                    probe_entries = self._fast_track_templates(
                        run_id, generation, probe_jobs, snapshot, probe_plan["id"], notify=False
                    )
                except BaseException:
                    _cleanup_probe()
                    raise
                if all(usable(entry) for entry in probe_entries) and not self._any_fast_track_passes(
                    run_id,
                    generation,
                    candidates,
                    probe_entries,
                    incumbent_harness=incumbent,
                    incumbent_is_naive_template=self._incumbent_is_naive_template(
                        view, incumbent_digest=incumbent.digest
                    ),
                ):
                    fast_tracked = True
                    plan = probe_plan
                    pre_entries = probe_entries
                else:
                    _cleanup_probe(probe_entries)
            if not plan:
                if generation == 0 and self.config.use_prior_runs:
                    gen0_prior = self._reusable_prior_run_gen0_episodes(
                        run_id, incumbent, snapshot, measurement, required_repeats=gen0_reps
                    )
                    if gen0_prior is not None:
                        reused_incumbent, inc_refresh_tasks = gen0_prior
                elif not fast_tracked and candidates and not stall_reset_probe:
                    reused_incumbent, inc_refresh_reps, inc_refresh_tasks = _plan_incumbent_strategy(
                        True, is_fast=False
                    )
                full_incumbent_reused = bool(reused_incumbent) and not inc_refresh_tasks
                plan = {"schema": "ecogym.round-plan/1", "generation": generation, "incumbent": incumbent.digest,
                        "measurement": measurement,
                        **({"base_measurement": base_measurement} if base_measurement is not None else {}),
                        "orchestration_digest": orchestration_digest,
                        "expert_until": snapshot.until, "guidance": snapshot.guidance,
                        "candidates": plan_candidates, "fast_track": fast_tracked,
                        **({"bootstrap_graduation": True} if is_graduation else {}),
                        **({"incumbent_repeats": gen0_reps}
                           if generation == 0 and gen0_reps != self.config.repeats else {}),
                        **({"incumbent_reused": True} if full_incumbent_reused else {}),
                        **({"incumbent_refresh_repeats": inc_refresh_reps}
                           if inc_refresh_reps is not None and not reused_incumbent else {}),
                        **({"incumbent_refresh_tasks": dict(inc_refresh_tasks)} if inc_refresh_tasks else {})}
                plan["id"] = digest({"run": run_id, **plan})
            self._log(run_id, "round_planned", plan)
        if generation and not candidates:
            cur_round = self.view(run_id)["rounds"][-1]
            relay_stages = cur_round.get("relay_stages") or ()
            is_relay_empty = bool(
                self.config.stages > 1 and any(st.get("ranking") for st in relay_stages)
            )
            outcome = "relay_no_viable_candidate" if is_relay_empty else "no_candidates"
            next_frontier = [dict(item) for item in state.frontier[: self.config.beam_width]]
            if is_relay_empty and self.config.beam_width > 1:
                relay_elites, relay_eps, relay_inc_score = _relay_elite_candidates_for_frontier(
                    relay_stages,
                    total_tasks=len(self.tasks),
                    incumbent_digest=incumbent.digest,
                    task_cap=self.suite.gates.task_cap,
                )
                if relay_elites:
                    inc_label = str(state.frontier[0].get("label") if state.frontier else "incumbent")
                    next_frontier = select_top_k_frontier(
                        state.frontier,
                        incumbent_digest=incumbent.digest,
                        incumbent_behavior=_safe_behavior(incumbent, incumbent.digest),
                        incumbent_label=inc_label,
                        incumbent_score=relay_inc_score,
                        generation=generation,
                        round_candidates=relay_elites,
                        round_episodes=relay_eps,
                        beam_width=self.config.beam_width,
                        seed_digest=str(view["seed"].get("digest") or ""),
                    )
            inc_tpl_now = self._measured_incumbent_template_score(view, incumbent)
            if inc_tpl_now is None:
                inc_tpl_now = self._incumbent_local_score(view, incumbent)
            if inc_tpl_now is not None and inc_tpl_now <= COLD_START_NAIVE_LOCAL_SCORE:
                draft_candidates = self._relay_stage_draft_candidates(relay_stages)
                for rc in cur_round.get("candidates") or ():
                    if isinstance(rc, Mapping) and rc.get("digest"):
                        draft_candidates.append(dict(rc))
                draft_candidates.extend(getattr(self, "_last_session_drafts", ()))
                policy = self._gate_policy()
                picked_drafts = _select_cold_start_drafts(
                    draft_candidates,
                    max_drafts=max(1, int(self.config.beam_width)),
                    target_probe_bar=getattr(self, "_active_target_probe_bar", None),
                    max_diagnostic_violation_rate=policy.max_diagnostic_violation_rate,
                )
                for draft_item in picked_drafts:
                    self._persist_cold_start_draft(
                        run_id,
                        generation,
                        incumbent,
                        draft_item,
                        source="relay" if is_relay_empty else "propose",
                    )
            self._log(run_id, "round_finished", {
                "generation": generation, "incumbent": incumbent.digest,
                "adopted": None, "outcome": outcome,
                "frontier": next_frontier,
                "wall_seconds": _active_round_wall_seconds(),
            })
            if is_relay_empty:
                self._record_round_playbook(run_id, generation)
            return
        ft_companions = [item for item in candidates if item.get("fast_track_only_gate")]
        agent_finalists = [item for item in candidates if not item.get("fast_track_only_gate")]
        has_ft_companions = bool(ft_companions) and not fast_tracked
        jobs = (
            [(incumbent, "incumbent", None)]
            + [
                (item["harness"], "candidate", item["name"])
                for item in (agent_finalists if has_ft_companions else candidates)
            ]
        )
        zvp_map: dict[tuple[str, str], dict[str, Any]] = {}
        if pre_entries is not None:
            entries = pre_entries
            for entry in entries:
                self._notify("episode", entry)
        elif fast_tracked:
            entries = self._fast_track_templates(run_id, generation, jobs, snapshot, plan["id"])
        else:
            eval_candidates_for_agent = agent_finalists if has_ft_companions else candidates
            if generation > 0 and eval_candidates_for_agent:
                zvp_map = self._identify_zero_variance_paired_tasks(
                    run_id, generation, incumbent, eval_candidates_for_agent, view, measurement
                )
            relay_screened_positive = bool(eval_candidates_for_agent) and all(
                isinstance(item.get("relay_origin"), Mapping)
                and bool(item["relay_origin"].get("beats_incumbent"))
                and (finite_float(item["relay_origin"].get("mean_delta")) or 0.0) > 0.0
                for item in eval_candidates_for_agent
            )
            inc_reps_kw = (
                gen0_reps
                if (generation == 0 and gen0_reps != self.config.repeats)
                else (
                    inc_refresh_reps
                    if (generation > 0 and not reused_incumbent and not inc_refresh_tasks
                        and inc_refresh_reps is not None and inc_refresh_reps != self.config.repeats)
                    else None
                )
            )
            allow_prune_pool = bool(
                generation > 0 and (self.config.reuse_incumbent or is_graduation) and not fast_tracked
            )

            def _build_prune_pool(wave_entries: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
                raw_pool = self._pool_incumbent_entries(
                    view, incumbent, snapshot, measurement, generation, wave_entries, allow_pool=True
                )
                with self._reuse_ledger([e for vals in raw_pool.values() for e in vals]) as p_ledger:
                    return {
                        tid: _filter_degenerate_arm_entries(
                            vals, ledger=p_ledger, check_crash_outlier=True, peers=vals
                        )
                        for tid, vals in raw_pool.items()
                    }

            ep_opt_kwargs: dict[str, Any] = {}
            if reused_incumbent:
                ep_opt_kwargs["reused_incumbent"] = reused_incumbent
            if relay_screened_positive:
                ep_opt_kwargs["relay_screened_positive"] = True
            if inc_reps_kw is not None:
                ep_opt_kwargs["incumbent_repeats"] = inc_reps_kw
            if inc_refresh_tasks:
                ep_opt_kwargs["incumbent_task_repeats"] = inc_refresh_tasks
            if allow_prune_pool:
                ep_opt_kwargs["incumbent_pool_fn"] = _build_prune_pool
            if zvp_map:
                ep_opt_kwargs["skip_candidate_tasks"] = set(zvp_map)
            entries = self._episodes(
                run_id, generation, jobs, snapshot, plan["id"],
                **_filter_optional_kwargs(self._episodes, ep_opt_kwargs),
            )
            starved_hit, starved_quota, starved_summary = _detect_mass_provider_starvation(
                entries,
                self.tasks,
                [] if generation == 0 else eval_candidates_for_agent,
                required_replicates=1 if fast_tracked else self.config.repeats,
                skip_candidate_tasks=set(zvp_map) if zvp_map else (),
            )
            if starved_hit:
                starve_gate = self._gate(self.config.model or incumbent.agent.model)
                if starve_gate is not None and starve_gate.limit > 0:
                    if _gate_confirm(starve_gate, starved_summary, quota_exhausted=starved_quota):
                        starve_gate.wait(self.cancel)
                    # Outage recovered within outage_minutes: re-run only missing/starved slots (already-finished
                    # usable episodes are recovered from ledger under plan["id"] automatically).
                    entries = self._episodes(
                        run_id, generation, jobs, snapshot, plan["id"],
                        **_filter_optional_kwargs(self._episodes, ep_opt_kwargs),
                    )
                    starved_hit, starved_quota, starved_summary = _detect_mass_provider_starvation(
                        entries,
                        self.tasks,
                        [] if generation == 0 else eval_candidates_for_agent,
                        required_replicates=1 if fast_tracked else self.config.repeats,
                        skip_candidate_tasks=set(zvp_map) if zvp_map else (),
                    )
                if starved_hit:
                    raise ServiceDown(
                        f"round {generation} aborted before partial missing_tasks comparison due to "
                        f"{'quota exhaustion' if starved_quota else 'mass provider starvation'}: {starved_summary}",
                        outage=True,
                        quota_exhausted=starved_quota,
                    )
            eff_stop = stop if stop is not None else getattr(self, "_active_stop", None)
            stale_tps_refreshed = False
            if (
                reused_incumbent
                and generation > 0
                and candidates
                and not self.cancel.is_set()
                and not (eff_stop is not None and eff_stop())
            ):
                reused_inc_eps = [
                    e for e in entries if e.get("role") == "incumbent" and e.get("reused")
                ]
                live_round_eps = [
                    e for e in entries if not e.get("reused") and not e.get("fast_track")
                ]
                if _stale_tps_stochastic_reuse_triggered(reused_inc_eps, live_round_eps):
                    fresh_inc_entries = self._episodes(
                        run_id,
                        generation,
                        [(incumbent, "incumbent", None)],
                        snapshot,
                        plan["id"],
                    )
                    entries = [
                        *(e for e in entries if not (e.get("role") == "incumbent" and e.get("reused"))),
                        *fresh_inc_entries,
                    ]
                    reused_incumbent = None
                    stale_tps_refreshed = True
            if (
                generation > 0
                and self.config.repeats >= 2
                and candidates
                and not self.cancel.is_set()
                and not (eff_stop is not None and eff_stop())
            ):
                entries = self._replace_under_replicated_timeout_incumbents(
                    run_id,
                    generation,
                    incumbent,
                    candidates,
                    snapshot,
                    plan["id"],
                    entries,
                    view,
                    measurement,
                    allow_pool=allow_prune_pool and not stale_tps_refreshed,
                    required_replicates=self.config.repeats,
                    stop=eff_stop,
                )
            if zvp_map:
                zvp_inc_pool = self._pool_incumbent_entries(
                    view,
                    incumbent,
                    snapshot,
                    measurement,
                    generation,
                    entries,
                    allow_pool=bool((self.config.reuse_incumbent or is_graduation) and not stale_tps_refreshed),
                )
                with self._reuse_ledger([e for vals in zvp_inc_pool.values() for e in vals]) as zvp_ledger:
                    zvp_filtered_inc = {
                        tid: _filter_degenerate_arm_entries(
                            vals, ledger=zvp_ledger, check_crash_outlier=True, peers=vals
                        )
                        for tid, vals in zvp_inc_pool.items()
                    }
                entries = self._synthesize_zero_variance_paired_entries(
                    eval_candidates_for_agent, entries, zvp_filtered_inc, zvp_map, snapshot
                )
            if has_ft_companions:
                # Zero-cost deterministic gate for surviving feasible zero-regression fast_track
                # companion finalist(s): runs ~20s pure deterministic evaluation with 0 agent episodes.
                ft_comp_jobs = [(incumbent, "incumbent", None)] + [
                    (item["harness"], "candidate", item["name"]) for item in ft_companions
                ]
                ft_comp_entries = self._fast_track_templates(
                    run_id, generation, ft_comp_jobs, snapshot, f"{plan['id']}-ftcomp"
                )
                entries = [*entries, *ft_comp_entries]
        if pre_entries is not None or fast_tracked:
            stale_tps_refreshed = False
        shared_probe_cache: dict[tuple[str, str], dict[str, Any]] = {}
        if any(usable(entry) for entry in entries):
            shared_probe_cache = self._prefetch_round_v2_metadata(
                run_id,
                generation,
                [] if generation == 0 else candidates,
                entries,
                incumbent_harness=incumbent,
            )
        ep_mt_agg = _aggregate_entries_model_tool_seconds(entries)
        self._log(run_id, "episodes_finished", {
            "generation": generation, "episodes": entries,
            **({"fast_track": True} if fast_tracked else {}),
            **({"incumbent_reused": True} if (reused_incumbent and not inc_refresh_tasks) else {}),
            **ep_mt_agg,
        })
        fresh_entries = [entry for entry in entries if not entry.get("reused")]
        _require_replies(fresh_entries or entries)
        if generation == 0:
            gen0_raw_by_task: dict[str, list[dict[str, Any]]] = {}
            for entry in entries:
                if entry.get("role") == "incumbent" and usable(entry):
                    gen0_raw_by_task.setdefault(str(entry.get("task") or ""), []).append(entry)
            gen0_pool: dict[str, list[dict[str, Any]]] = {}
            with self._reuse_ledger([e for vals in gen0_raw_by_task.values() for e in vals]) as g0_ledger:
                for tid, vals in gen0_raw_by_task.items():
                    gen0_pool[tid] = _filter_degenerate_arm_entries(vals, ledger=g0_ledger)
            gen0_task_means = [
                sum(sc_vals) / len(sc_vals)
                for task in self.tasks
                if (
                    sc_vals := [
                        val
                        for e in gen0_pool.get(task.id, ())
                        if (val := finite_float(e.get("score"))) is not None
                    ]
                )
            ]
            gen0_inc_score = (
                sum(gen0_task_means) / len(gen0_task_means)
                if gen0_task_means and len(gen0_task_means) == len(self.tasks)
                else None
            )
            next_frontier = select_top_k_frontier(
                state.frontier,
                incumbent_digest=incumbent.digest,
                incumbent_behavior=_safe_behavior(incumbent, incumbent.digest),
                incumbent_label=str(view["seed"].get("name") or "seed"),
                incumbent_score=gen0_inc_score,
                generation=0,
                round_episodes=entries,
                beam_width=self.config.beam_width,
                seed_digest=str(view["seed"].get("digest") or ""),
            )
            self._log(run_id, "round_finished", {
                "generation": 0, "incumbent": incumbent.digest, "adopted": None,
                "outcome": "baseline", "frontier": next_frontier,
                "wall_seconds": _active_round_wall_seconds(),
            })
            self._record_template_attribution(
                run_id, generation, plan, jobs, entries, view,
                incumbent_pool=gen0_pool or None,
            )
            return
        research = None
        if self.method_registry is not None:  # every relay stage's probes, not the last stage's alone
            research = round_research(self.view(run_id)["rounds"][-1])
        agent_scope_entries = [e for e in entries if not e.get("fast_track")] if has_ft_companions else entries
        ft_comp_inc_by_task: dict[str, list[dict[str, Any]]] = {}
        if has_ft_companions:
            for entry in entries:
                if entry.get("role") == "incumbent" and entry.get("fast_track") and usable(entry):
                    ft_comp_inc_by_task.setdefault(str(entry.get("task") or ""), []).append(entry)
        pool = self._pool_incumbent_entries(
            view, incumbent, snapshot, measurement, generation, agent_scope_entries,
            allow_pool=bool(
                (self.config.reuse_incumbent or is_graduation) and not fast_tracked and not stale_tps_refreshed
            ),
        )
        with self._reuse_ledger([e for vals in pool.values() for e in vals]) as pool_ledger:
            filtered_pool: dict[str, list[dict[str, Any]]] = {
                tid: _filter_degenerate_arm_entries(
                    vals, ledger=pool_ledger, check_crash_outlier=True, peers=vals
                )
                for tid, vals in pool.items()
            }
        round_inc_by_task: dict[str, list[dict[str, Any]]] = {}
        round_inc_all = [
            entry for entry in agent_scope_entries if entry.get("role") == "incumbent" and usable(entry)
        ]
        with self._reuse_ledger(round_inc_all) as inc_ledger:
            for task in self.tasks:
                cur_inc = [entry for entry in round_inc_all if entry.get("task") == task.id]
                if cur_inc:
                    round_inc_by_task[task.id] = _filter_degenerate_arm_entries(
                        cur_inc, ledger=inc_ledger, check_crash_outlier=True, peers=cur_inc
                    )
        confidence = adjusted_confidence(self.suite.gates.confidence, len(candidates))
        required_replicates = 1 if fast_tracked else self.config.repeats
        max_under_replicated = max(1, len(self.tasks) // 4) if required_replicates >= 2 else 0
        passing = []
        compared_records: list[dict[str, Any]] = []
        all_cand_usable = [
            entry for entry in entries if entry.get("role") == "candidate" and usable(entry)
        ]
        inc_is_naive_round = self._incumbent_is_naive_template(view, incumbent_digest=incumbent.digest)
        any_ft_elig_cand = any(_is_fast_track_eligible_candidate(c) for c in candidates)
        inc_tpl_probes_round = self._incumbent_template_probes_map(
            entries,
            incumbent,
            incumbent_entries_by_task=filtered_pool,
            shared_probe_cache=shared_probe_cache,
            run_id=run_id,
            generation=generation,
            snapshot=snapshot,
            plan_id=plan.get("id") if isinstance(plan, Mapping) else None,
            lazy_evaluate_missing=bool(any_ft_elig_cand and not inc_is_naive_round and not fast_tracked),
        )
        task_groups_round = {t.id: t.dataset for t in self.tasks if getattr(t, "dataset", "")}
        with self._reuse_ledger(all_cand_usable) as cand_ledger:
            for candidate in candidates:
                is_ft_companion = bool(candidate.get("fast_track_only_gate")) and not fast_tracked
                cand_req_reps = 1 if (fast_tracked or is_ft_companion) else required_replicates
                cand_max_under_rep = max(1, len(self.tasks) // 4) if cand_req_reps >= 2 else 0
                pruned = any(entry.get("status") == "pruned" and entry.get("candidate") == candidate["name"]
                             for entry in entries)
                pairs, missing, under_replicated = [], [], []
                clean_pairs: list[TaskPair] = []
                timeout_only_under_rep_incumbent: list[str] = []
                compared_entries: list[dict[str, Any]] = []
                own_by_task_cand: dict[str, list[dict[str, Any]]] = {}
                theirs_by_task_cand: dict[str, list[dict[str, Any]]] = {}
                within_round_task_deltas: list[float] = []
                within_round_complete = True
                inc_pool_count = 0
                inc_round_count = 0
                for task in self.tasks:
                    own_raw = [
                        entry for entry in entries
                        if entry["role"] == "candidate" and entry["task"] == task.id
                        and entry["candidate"] == candidate["name"] and usable(entry)
                        and (
                            bool(entry.get("fast_track"))
                            if is_ft_companion
                            else (not has_ft_companions or not entry.get("fast_track"))
                        )
                    ]
                    own = _filter_degenerate_arm_entries(
                        own_raw, ledger=cand_ledger, check_crash_outlier=True, peers=own_raw
                    )
                    theirs = (
                        ft_comp_inc_by_task.get(task.id, [])
                        if is_ft_companion
                        else filtered_pool.get(task.id, [])
                    )
                    have = min(len(own), len(theirs))
                    needed = 1 if pruned else cand_req_reps
                    if have < 1:
                        missing.append(task.id)
                        continue
                    if have < needed:
                        under_replicated.append(task.id)
                    inc_timeout_only = (
                        not pruned
                        and not is_ft_companion
                        and _is_timeout_only_incumbent_arm(theirs, required_replicates=cand_req_reps)
                    )
                    if inc_timeout_only:
                        timeout_only_under_rep_incumbent.append(task.id)
                    compared_entries.extend(own)
                    compared_entries.extend(theirs)
                    own_by_task_cand[task.id] = list(own)
                    theirs_by_task_cand[task.id] = list(theirs)
                    inc_pool_count += len(theirs)
                    cur_inc_entries = (
                        ft_comp_inc_by_task.get(task.id, [])
                        if is_ft_companion
                        else round_inc_by_task.get(task.id, [])
                    )
                    inc_round_count += len(cur_inc_entries)
                    own_scores = [s for e in own if (s := finite_float(e.get("score"))) is not None]
                    cur_inc_scores = [s for e in cur_inc_entries if (s := finite_float(e.get("score"))) is not None]
                    if own_scores and cur_inc_scores:
                        within_round_task_deltas.append(
                            (sum(own_scores) / len(own_scores)) - (sum(cur_inc_scores) / len(cur_inc_scores))
                        )
                    else:
                        within_round_complete = False
                    own_evals = tuple(self._evaluation(entry) for entry in own)
                    their_evals = tuple(self._evaluation(entry) for entry in theirs)
                    task_is_zvp = (
                        bool(own)
                        and all(is_zvp_compute_skip(entry) for entry in own)
                        and len(own_evals) == len(their_evals)
                    )
                    v2_meta = self._task_pair_v2_metadata(
                        task, own, own_evals, candidate.get("harness"), run_id=run_id, generation=generation,
                        incumbent_entries=theirs, shared_probe_cache=shared_probe_cache,
                    )
                    pair = self._build_task_pair(
                        task,
                        own_evals,
                        their_evals,
                        v2_meta,
                        zero_variance_paired=task_is_zvp,
                    )
                    pairs.append(pair)
                    if not inc_timeout_only:
                        clean_pairs.append(pair)
                too_few_replicates = not pruned and len(under_replicated) > cand_max_under_rep
                blocking_missing = [*missing, *(under_replicated if too_few_replicates else [])]
                zvp_tasks_for_cand = sorted(p.task for p in pairs if p.zero_variance_paired)
                body: dict[str, Any] = {
                    "generation": generation,
                    "name": candidate["name"],
                    "digest": candidate["digest"],
                    "missing": blocking_missing,
                }
                if zvp_tasks_for_cand:
                    body["zero_variance_paired_tasks"] = zvp_tasks_for_cand
                if under_replicated and not too_few_replicates:
                    body["under_replicated"] = under_replicated
                if timeout_only_under_rep_incumbent:
                    body["timeout_only_under_rep_incumbent"] = list(timeout_only_under_rep_incumbent)
                if fast_tracked or is_ft_companion:
                    body["fast_track"] = True
                if pairs:
                    # template programs judged once each (or agent rounds where every compared episode on both sides —
                    # including any pooled incumbent replicates — scored on its fixed start template) are deterministic:
                    # a Pareto gain may pass (compare_suite)
                    pair_det = fast_tracked or is_ft_companion or _all_scored_on_fixed_start(
                        compared_entries, candidate["name"], self.tasks
                    )
                    cand_is_tpl_only = _is_fast_track_eligible_candidate(candidate)
                    grp_probe_counts = self._pair_group_probe_counts(
                        pairs,
                        incumbent_entries_by_task=theirs_by_task_cand,
                        task_groups=task_groups_round,
                    )
                    speedup_ratio_c, inc_rt_secs_c = self._estimate_deterministic_runtime_speedup(
                        pairs,
                        own_by_task_cand,
                        theirs_by_task_cand,
                        pair_det=pair_det,
                    )
                    inc_pred_l_c, cand_pred_l_c, added_mods_c, new_mod_lines_c = self._estimate_modularize_details(
                        incumbent,
                        candidate.get("harness"),
                        pair_det=pair_det,
                    )
                    if pair_det:
                        active_mods_any_c, new_mod_lines_any_c = added_mods_c, new_mod_lines_c
                    else:
                        active_mods_any_c, new_mod_lines_any_c = self._active_predictor_modules_added_stats(
                            incumbent, candidate.get("harness")
                        )
                    # Ex-ante Bonferroni alpha split for naive-seed rounds eligible for deterministic
                    # template-vs-seed-agent escape (guarantees joint union FWER <= 1 - gates.confidence).
                    seed_escape_eligible = bool(
                        inc_is_naive_round
                        and not fast_tracked
                        and not pair_det
                        and not is_ft_companion
                        and cand_is_tpl_only
                    )
                    if seed_escape_eligible:
                        primary_conf_c, seed_escape_conf_c = seed_escape_confidence_split(confidence)
                    else:
                        primary_conf_c, seed_escape_conf_c = confidence, confidence
                    decision = compare_suite(
                        pairs,
                        self.suite.gates,
                        {"run": run_id, "generation": generation, "candidate": candidate["name"]},
                        confidence=primary_conf_c,
                        n_candidates=len(candidates),
                        incumbent_is_naive_template=inc_is_naive_round,
                        incumbent_template_probes=inc_tpl_probes_round or None,
                        candidate_is_template_only=cand_is_tpl_only,
                        group_probe_counts=grp_probe_counts or None,
                        speedup_ratio=speedup_ratio_c,
                        incumbent_runtime_seconds=inc_rt_secs_c,
                        incumbent_predictor_lines=inc_pred_l_c,
                        candidate_predictor_lines=cand_pred_l_c,
                        verified_predictor_modules_added=added_mods_c,
                        new_module_lines=new_mod_lines_c if new_mod_lines_c > 0 else None,
                        **({"deterministic": True} if pair_det else {}),
                    ).to_dict()
                    if active_mods_any_c > 0:
                        decision["verified_predictor_modules_added"] = active_mods_any_c
                    if new_mod_lines_any_c > 0:
                        decision["new_module_lines"] = new_mod_lines_any_c
                    if (
                        pair_det
                        and not pruned
                        and not blocking_missing
                        and not decision.get("adopted")
                        and new_mod_lines_c > 0
                        and added_mods_c > 0
                    ):
                        self._try_apply_pareto_modularize_new_module_lines(
                            decision,
                            policy=self._gate_policy(),
                            gates=self.suite.gates,
                            incumbent_predictor_lines=inc_pred_l_c,
                            candidate_predictor_lines=cand_pred_l_c,
                            verified_predictor_modules_added=added_mods_c,
                            new_module_lines=new_mod_lines_c,
                        )
                    decision["pooled_delta"] = decision.get("delta")
                    decision["within_round_delta"] = (
                        round(sum(within_round_task_deltas) / len(within_round_task_deltas), 6)
                        if (within_round_complete and within_round_task_deltas)
                        else None
                    )
                    decision["incumbent_pool_count"] = inc_pool_count
                    decision["incumbent_round_count"] = inc_round_count
                    if under_replicated and not too_few_replicates:
                        decision["under_replicated"] = under_replicated
                    if timeout_only_under_rep_incumbent:
                        decision["timeout_only_under_rep_incumbent"] = list(timeout_only_under_rep_incumbent)
                    if pruned:
                        decision["adopted"], decision["reason"] = False, "pruned_after_replicate_0"
                        decision["scope"] = "replicate_0_pruned"
                    elif blocking_missing:
                        decision["adopted"], decision["reason"] = False, "missing_tasks:" + ",".join(blocking_missing)
                        decision["scope"] = "partial_task_suite"
                    elif decision.get("adopted") and timeout_only_under_rep_incumbent:
                        sens_ok, sens_report = _check_timeout_incumbent_sensitivity(
                            decision,
                            pairs,
                            clean_pairs,
                            timeout_only_under_rep_incumbent,
                            self.suite.gates,
                            {
                                "run": run_id,
                                "generation": generation,
                                "candidate": candidate["name"],
                                "sensitivity": "clean_incumbent",
                            },
                            confidence=confidence,
                            deterministic=pair_det,
                            max_under_replicated=max_under_replicated,
                            incumbent_is_naive_template=inc_is_naive_round,
                        )
                        decision["timeout_incumbent_sensitivity"] = sens_report
                        if not sens_ok:
                            decision["adopted"] = False
                            decision["reason"] = "under_replicated_timeout_incumbent"
                    elif (
                        not decision.get("adopted")
                        and not fast_tracked
                        and not pair_det
                        and _is_fast_track_eligible_candidate(candidate)
                    ):
                        if inc_is_naive_round:
                            seed_esc = self._check_deterministic_template_beats_seed_agent(
                                run_id,
                                generation,
                                incumbent,
                                candidate,
                                entries,
                                decision,
                                snapshot,
                                plan["id"],
                                confidence=seed_escape_conf_c,
                                n_candidates=len(candidates),
                                incumbent_entries_by_task=theirs_by_task_cand,
                                incumbent_is_naive_template=True,
                            )
                            if seed_esc is not None:
                                decision["deterministic_template_check"] = seed_esc
                                if seed_esc.get("passed"):
                                    decision["stochastic_reason"] = decision.get("reason")
                                    decision["adopted"] = True
                                    decision["reason"] = "deterministic_template_beats_seed_agent"
                                    decision["deterministic_template_delta"] = seed_esc["delta"]
                                    decision["deterministic_template_interval"] = list(seed_esc["interval"])
                        else:
                            det_sym = self._check_deterministic_template_nondegrading_superiority(
                                run_id,
                                generation,
                                incumbent,
                                candidate,
                                entries,
                                decision,
                                snapshot,
                                plan["id"],
                                confidence=confidence,
                                incumbent_is_naive_template=inc_is_naive_round,
                            )
                            if det_sym is not None:
                                decision["deterministic_template_check"] = det_sym
                                if det_sym.get("passed"):
                                    decision["stochastic_reason"] = decision.get("reason")
                                    decision["adopted"] = True
                                    decision["reason"] = "deterministic_template_superior_nondegrading"
                                    decision["deterministic_template_delta"] = det_sym["delta"]
                                    decision["deterministic_template_interval"] = list(det_sym["interval"])
                else:
                    reason = "pruned_after_replicate_0" if pruned else "missing_tasks:" + ",".join(blocking_missing)
                    decision = {"adopted": False, "reason": reason, "delta": None,
                                "interval": [None, None], "confidence": confidence, "tasks": [], "cells": {}}
                body["decision"] = decision
                self._log(run_id, "candidate_compared", body)
                rec_item: dict[str, Any] = {
                    **body,
                    "behavior": _safe_behavior(candidate["harness"], candidate["digest"]),
                    "status": "passed" if decision["adopted"] else "not_adopted",
                }
                for meta_key in ("beam_branch", "beam_parent", "beam_parent_label", "base"):
                    if candidate.get(meta_key) is not None:
                        rec_item[meta_key] = candidate[meta_key]
                compared_records.append(rec_item)
                if decision["adopted"]:
                    passing.append((decision, candidate))
        adopted = None
        if passing:
            decision, adopted = select_winning_adoption(passing)
            self._log(run_id, "harness_adopted", {
                "generation": generation, "name": adopted["name"],
                "digest": adopted["digest"], "delta": decision["delta"],
                "interval": decision["interval"], "parent": incumbent.digest,
                "passing": len(passing),
                **({"reason": decision["reason"]} if decision.get("reason") else {}),
            })
            for rec in compared_records:
                if rec["name"] == adopted["name"]:
                    rec["status"] = "adopted"
        final_incumbent = adopted["digest"] if adopted else incumbent.digest
        final_inc_beh = (
            _safe_behavior(adopted["harness"], adopted["digest"])
            if adopted
            else _safe_behavior(incumbent, incumbent.digest)
        )
        final_inc_label = (
            f"g{generation}{adopted['name']}"
            if adopted
            else str(state.frontier[0].get("label") if state.frontier else "incumbent")
        )
        final_inc_score = None
        if adopted:
            for rec in compared_records:
                if rec["name"] == adopted["name"]:
                    cand_scores = [
                        val for t in (rec["decision"].get("tasks") or ())
                        if isinstance(t, Mapping) and (val := finite_float(t.get("candidate"))) is not None
                    ]
                    if cand_scores:
                        final_inc_score = sum(cand_scores) / len(cand_scores)
                    break
        else:
            pool_task_means = [
                sum(sc_vals) / len(sc_vals)
                for task in self.tasks
                if (
                    sc_vals := [
                        val
                        for e in filtered_pool.get(task.id, ())
                        if (val := finite_float(e.get("score"))) is not None
                    ]
                )
            ]
            if pool_task_means and len(pool_task_means) == len(self.tasks):
                final_inc_score = sum(pool_task_means) / len(pool_task_means)
        next_frontier = select_top_k_frontier(
            state.frontier,
            incumbent_digest=final_incumbent,
            incumbent_behavior=final_inc_beh,
            incumbent_label=final_inc_label,
            incumbent_score=final_inc_score,
            generation=generation,
            round_candidates=compared_records,
            round_episodes=entries,
            beam_width=self.config.beam_width,
            seed_digest=str(view["seed"].get("digest") or ""),
        )
        if generation > 0 and adopted is None:
            inc_tpl_post = self._measured_incumbent_template_score(view, incumbent)
            if inc_tpl_post is None:
                inc_tpl_post = self._incumbent_local_score(view, incumbent)
            if inc_tpl_post is not None and inc_tpl_post <= COLD_START_NAIVE_LOCAL_SCORE:
                cand_by_name_post = {
                    str(c.get("name") or ""): c for c in candidates if isinstance(c, Mapping) and c.get("name")
                }
                post_draft_cands: list[dict[str, Any]] = []
                for rec in compared_records:
                    dec = rec.get("decision") if isinstance(rec.get("decision"), Mapping) else {}
                    cname = str(rec.get("name") or "")
                    cmeta = cand_by_name_post.get(cname, {})
                    t_rows = [t for t in (dec.get("tasks") or ()) if isinstance(t, Mapping)]
                    cand_scores = [
                        sc for t in t_rows if (sc := finite_float(t.get("candidate"))) is not None
                    ]
                    mean_sc = (sum(cand_scores) / len(cand_scores)) if cand_scores else None
                    p_rate = finite_float(dec.get("probe_pass_rate"))
                    if p_rate is None:
                        p_vals = [
                            pr for t in t_rows if (pr := finite_float(t.get("probe_pass_rate"))) is not None
                        ]
                        if p_vals:
                            p_rate = sum(p_vals) / len(p_vals)
                    d_viols = dec.get("diagnostic_violations")
                    d_errs = dec.get("diagnostic_errors")
                    d_vals = [
                        dv
                        for t in t_rows
                        if (dv := finite_float(t.get("diagnostic_violation_rate"))) is not None
                    ]
                    if isinstance(d_viols, Mapping):
                        d_vals.extend(
                            dv for v in d_viols.values() if (dv := finite_float(v)) is not None
                        )
                    max_dv = max(d_vals) if d_vals else None
                    p_fails = dec.get("probe_failures")
                    reason_str = str(dec.get("reason") or "")
                    probe_ok = (not p_fails) and not reason_str.startswith("probe_")
                    diag_ok = (not d_viols) and (not d_errs) and not reason_str.startswith("diagnostic_")
                    task_diags: dict[str, Any] = {}
                    outer_tscores: dict[str, float] = {}
                    for t in t_rows:
                        tid = str(t.get("task") or "")
                        if tid:
                            cand_t_sc = finite_float(t.get("candidate"))
                            if cand_t_sc is not None:
                                outer_tscores[tid] = round(float(cand_t_sc), 6)
                            task_diags[tid] = {
                                "score": t.get("candidate"),
                                "outer_score": t.get("candidate"),
                                "outer_stage": SCORED_STAGE,
                                "score_stage": SCORED_STAGE,
                                "delta": t.get("delta"),
                                **(
                                    {"probe_pass_rate": t["probe_pass_rate"]}
                                    if t.get("probe_pass_rate") is not None
                                    else {}
                                ),
                                **(
                                    {"diagnostic_violation_rate": t["diagnostic_violation_rate"]}
                                    if t.get("diagnostic_violation_rate") is not None
                                    else {}
                                ),
                            }
                    relay_origin = cmeta.get("relay_origin")
                    gate_passed_relay = bool(
                        (isinstance(relay_origin, Mapping) and relay_origin.get("feasible") is True)
                        or (probe_ok and diag_ok)
                    )
                    missing_list = list(rec.get("missing") or ())
                    post_draft_cands.append({
                        "name": cname,
                        "label": f"g{generation}{cname}" if cname else f"g{generation}",
                        "digest": str(rec.get("digest") or cmeta.get("digest") or ""),
                        "harness": cmeta.get("harness"),
                        "smoke": cmeta.get("smoke"),
                        "missing": missing_list,
                        "coverage_complete": (not missing_list) and len(t_rows) >= len(self.tasks),
                        "outer_score": round(float(mean_sc), 6) if mean_sc is not None else None,
                        "outer_task_scores": outer_tscores,
                        "outer_stage": SCORED_STAGE,
                        "outer_eval_scale": "template_only" if fast_tracked else "agent_episode",
                        "source": "compare_rejected",
                        "probe_pass_rate": p_rate,
                        "probe_passed": probe_ok,
                        "max_diagnostic_violation_rate": max_dv,
                        "diag_passed": diag_ok,
                        "diagnostic_violations": dict(d_viols) if isinstance(d_viols, Mapping) else {},
                        "diagnostic_errors": dict(d_errs) if isinstance(d_errs, Mapping) else {},
                        "blockers": [reason_str] if reason_str else [],
                        "task_diagnostics": task_diags,
                        "gate_passed_relay": gate_passed_relay,
                    })
                cur_rounds = (self.view(run_id).get("rounds") or ())
                cur_relay_stages = (
                    (cur_rounds[-1].get("relay_stages") or ())
                    if (cur_rounds and int(cur_rounds[-1].get("generation", -1)) == generation)
                    else ()
                )
                post_draft_cands.extend(self._relay_stage_draft_candidates(cur_relay_stages))
                post_draft_cands.extend(getattr(self, "_last_session_drafts", ()))
                policy_post = self._gate_policy()
                post_drafts = _select_cold_start_drafts(
                    post_draft_cands,
                    max_drafts=max(1, int(self.config.beam_width)),
                    target_probe_bar=getattr(self, "_active_target_probe_bar", None),
                    max_diagnostic_violation_rate=policy_post.max_diagnostic_violation_rate,
                )
                for post_draft in post_drafts:
                    self._persist_cold_start_draft(
                        run_id, generation, incumbent, post_draft, source="compare_rejected"
                    )
        round_all_entries: list[Mapping[str, Any]] = list(entries)
        round_view_now = self.view(run_id)
        cur_rounds_mt = round_view_now.get("rounds") or ()
        if cur_rounds_mt and int(cur_rounds_mt[-1].get("generation", -1)) == generation:
            for st_mt in cur_rounds_mt[-1].get("relay_stages") or ():
                if isinstance(st_mt, Mapping):
                    for ep_mt in st_mt.get("episodes") or ():
                        if isinstance(ep_mt, Mapping):
                            round_all_entries.append(ep_mt)
        round_mt_agg = _aggregate_entries_model_tool_seconds(round_all_entries)
        self._log(run_id, "round_finished", {
            "generation": generation, "incumbent": final_incumbent,
            "adopted": adopted["name"] if adopted else None, "outcome": "adopted" if adopted else "kept",
            "frontier": next_frontier,
            "wall_seconds": _active_round_wall_seconds(),
            **round_mt_agg,
        })
        if not fast_tracked:
            self._record_template_attribution(
                run_id, generation, plan, jobs, entries, view, incumbent_pool=filtered_pool
            )
        self._record_round_playbook(run_id, generation)
        references = self._public_reference(research, entries, adopted["name"] if adopted else None)
        if references:
            self._log(run_id, "method_reference_checked", {"generation": generation, **references})
        if adopted:
            self._check_adoptions(run_id, [generation])

    def _record_round_playbook(
        self,
        run_id: str,
        generation: int,
        *,
        diversity: Mapping[str, Any] | None = None,
    ) -> None:
        """Deterministically append a host-verified ``playbook_updated`` delta event after round commit."""

        try:
            latest_view = self.view(run_id)
            task_groups = {
                task.id: str(getattr(task, "dataset", "") or task.id.partition(":")[0])
                for task in self.tasks
            }
            eff_diversity: dict[str, Any] | None = dict(diversity) if isinstance(diversity, Mapping) else None
            if eff_diversity is None and self.benches:
                cache_key = (
                    run_id,
                    int(latest_view.get("last_seq") or 0),
                    str(latest_view.get("incumbent") or ""),
                )
                div_cache = getattr(self, "_diversity_cache", None)
                cached_div = div_cache.get(cache_key) if isinstance(div_cache, dict) else None
                if cached_div is not None:
                    eff_diversity = cached_div
                else:
                    try:
                        eval_cache: dict[str, Evaluation | None] = {}
                        evals_map = getattr(self, "_evaluations", None) or {}
                        if evals_map:
                            for rd in latest_view.get("rounds") or ():
                                if not isinstance(rd, Mapping):
                                    continue
                                for ep in rd.get("episodes") or ():
                                    if isinstance(ep, Mapping):
                                        eid = str(ep.get("episode") or "")
                                        pp = str(ep.get("predictions") or "")
                                        if eid and pp and eid in evals_map:
                                            eval_cache[pp] = evals_map[eid]
                        extra_div_kw = (
                            _filter_optional_kwargs(version_diversity, {"cache": eval_cache})
                            if eval_cache
                            else {}
                        )
                        eff_diversity = version_diversity(
                            latest_view,
                            self.benches.__getitem__,
                            incumbent=latest_view["incumbent"],
                            **extra_div_kw,
                        )
                        if isinstance(eff_diversity, Mapping):
                            if not isinstance(div_cache, dict):
                                div_cache = {}
                                self._diversity_cache = div_cache
                            if len(div_cache) >= 16:
                                div_cache.pop(next(iter(div_cache)), None)
                            div_cache[cache_key] = dict(eff_diversity)
                    except Cancelled:
                        raise
                    except Exception:
                        eff_diversity = None
            delta_body = curate_round_deltas(
                latest_view, generation, task_groups=task_groups, diversity=eff_diversity
            )
            if delta_body:
                self._log(run_id, "playbook_updated", delta_body)
        except Cancelled:
            raise
        except Exception:  # experience curation must never block a committed round
            return

    def _record_template_attribution(self, run_id: str, generation: int, plan: dict[str, Any],
                                     jobs: list[tuple[Harness, str, str | None]], entries: list[dict[str, Any]],
                                     view: dict[str, Any], *,
                                     incumbent_pool: Mapping[str, Sequence[dict[str, Any]]] | None = None) -> None:
        raw_inc_refresh = plan.get("incumbent_refresh_repeats") if isinstance(plan, Mapping) else None
        inc_exp_reps = (
            int(raw_inc_refresh)
            if isinstance(raw_inc_refresh, int) and not isinstance(raw_inc_refresh, bool) and raw_inc_refresh > 0
            else None
        )
        try:
            result = self._template_attribution(
                jobs,
                entries,
                plan["measurement"],
                view["rounds"],
                incumbent_pool=incumbent_pool,
                incumbent_expected_repeats=inc_exp_reps,
            )
        except Cancelled:
            raise
        except Exception as error:  # a diagnostic must not block a committed round or the next one
            result = {"status": "error", "error": f"{type(error).__name__}: {error}"[:1000]}
        self._log(run_id, "template_attribution_checked", {
            "schema": "ecogym.template-attribution/1", "generation": generation, "round_plan": plan["id"],
            "stage": SCORED_STAGE, "judge_protocol": self._judge_protocol(), **result})

    def _template_attribution(
        self,
        jobs: list[tuple[Harness, str, str | None]],
        entries: list[dict[str, Any]],
        measurement: str,
        rounds: Sequence[dict[str, Any]],
        *,
        incumbent_pool: Mapping[str, Sequence[dict[str, Any]]] | None = None,
        incumbent_expected_repeats: int | None = None,
    ) -> dict[str, Any]:
        # A complete reference can be reused across identical programs, even when the surrounding harness changes.
        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for entry in entries:
            label = "incumbent" if entry["role"] == "incumbent" else entry["candidate"]
            if label == "incumbent" and incumbent_pool is not None and entry["task"] in incumbent_pool:
                continue
            groups.setdefault((label, entry["task"]), []).append(entry)
        if incumbent_pool is not None:
            for tid, pooled_vals in incumbent_pool.items():
                groups[("incumbent", tid)] = list(pooled_vals)
            for key_pair, vals in list(groups.items()):
                if key_pair[0] != "incumbent":
                    usable_vals = [e for e in vals if usable(e)]
                    if usable_vals:
                        groups[key_pair] = _filter_degenerate_arm_entries(
                            usable_vals, check_crash_outlier=True, peers=usable_vals
                        )
        prior: dict[str, tuple[int, dict[str, Any]]] = {}
        for round_ in rounds:
            for arm in (round_.get("template_attribution") or {}).get("arms", {}).values():
                for task in arm["tasks"].values():
                    reference = task["template"]
                    if reference["status"] in ("ok", "drift"):
                        prior[reference["key"]] = (round_["generation"], reference)

        started = clock.now()
        arms: dict[str, Any] = {}
        pending: dict[str, tuple[Bench, Path]] = {}
        references: dict[str, dict[str, Any]] = {}
        observed_starts: dict[str, list[dict[str, Any]]] = {}
        with tempfile.TemporaryDirectory(prefix="evolution-templates-", dir=scratch_root()) as directory:
            for harness, _, name in jobs:
                label = name or "incumbent"
                template = Path(directory) / label
                template.mkdir()
                program, problem = None, None
                try:
                    program = snapshot_program(
                        harness.root / "template",
                        template,
                        harness_modules_dir=_harness_modules_dir_of(harness.root),
                    )
                except (OSError, ToolError) as error:
                    problem = str(error)[:500]
                rows = {}
                for task in self.tasks:
                    bench = self.benches[task.id]
                    key = digest([measurement, bench.digest, SCORED_STAGE, self._judge_protocol(), program])
                    case = groups.get((label, task.id), [])
                    arm_exp_reps = incumbent_expected_repeats if label == "incumbent" else None
                    row, starts = self._episode_attribution(case, program, expected_repeats=arm_exp_reps)
                    reference = {"key": key, "program_digest": program, "bench": bench.digest}
                    if problem:
                        references[key] = {**reference, "status": "invalid_template", "error": problem}
                    else:
                        pending.setdefault(key, (bench, template))
                        observed_starts.setdefault(key, []).extend(starts)
                        references.setdefault(key, reference)
                    rows[task.id] = {**row, "template_key": key}
                arms[label] = {"harness": harness.digest, "tasks": rows}

            for key, starts in observed_starts.items():
                previous = prior.get(key)
                if previous is not None:
                    generation, saved = previous
                    if saved["status"] == "drift":
                        references[key] = {**saved, "source": "prior_round", "source_generation": generation}
                        pending.pop(key)
                        continue
                    starts.append({**saved, "source": "prior_round", "source_generation": generation})
                if not starts:
                    continue
                fingerprints = {item["forecast_digest"] for item in starts}
                if len(fingerprints) == 1:
                    references[key] = {**references[key], **starts[0],
                                       "matching_observations": len(starts)}
                else:
                    scores = [item["score"] for item in starts]
                    references[key].update({"status": "drift", "observations": len(starts),
                                            "score_range": [min(scores), max(scores)],
                                            "distinct_forecasts": len(fingerprints)})
                pending.pop(key)
            self._replay_templates(pending, references, started)

        for arm in arms.values():
            for row in arm["tasks"].values():
                reference = references[row.pop("template_key")]
                row["template"] = reference
                row["episode_over_template"] = (row["episode_mean"] - reference["score"]
                                                if reference["status"] == "ok" and row["episode_mean"] is not None
                                                else None)
        matched = sum(row["episode_over_template"] is not None
                      for arm in arms.values() for row in arm["tasks"].values())
        any_partial = any(
            bool(row.get("partial"))
            for arm in arms.values() for row in arm["tasks"].values()
        )
        expected = len(arms) * len(self.tasks)
        attr_budget = (
            TEMPLATE_ATTRIBUTION_SECONDS_MODELS
            if self._model_tools_enabled()
            else TEMPLATE_ATTRIBUTION_SECONDS
        )
        status = (
            "complete"
            if (matched == expected and not any_partial)
            else ("partial" if matched else "unavailable")
        )
        return {"status": status,
                "matched_arm_tasks": matched, "expected_arm_tasks": expected, "expected_episodes": self.config.repeats,
                "replay_budget_seconds": attr_budget, "seconds": round(clock.now() - started, 3),
                "arms": arms, "comparisons": _attribution_summary(arms, self.tasks)}

    def _episode_attribution(
        self,
        case: Sequence[dict[str, Any]],
        program: str | None,
        *,
        expected_repeats: int | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        scores, starts, coverage = [], [], []
        horizons: dict[str, list[float]] = {}
        available: set[int] = set()
        seen_eps: set[str] = set()
        failed = 0
        for entry in case:
            if is_zvp_compute_skip(entry):
                continue
            ep_id = str(entry.get("episode") or "")
            if (not usable(entry) or not entry.get("predictions_digest") or entry.get("score_stage") != SCORED_STAGE
                    or entry.get("judge_protocol") != self._judge_protocol()):
                continue
            if ep_id:
                if ep_id in seen_eps:
                    continue
                seen_eps.add(ep_id)
            elif entry["replicate"] in available:
                continue
            try:
                evaluation = self._evaluation(entry)
                score = evaluation.score()
                covered = float(np.isfinite(evaluation.predicted).mean())
                by_horizon = _horizon_scores(evaluation)
            except (OSError, ValueError, KeyError):
                failed += 1
                continue
            if not math.isfinite(score):
                failed += 1
                continue
            scores.append(score)
            coverage.append(covered)
            available.add(entry["replicate"])
            for horizon, value in by_horizon.items():
                horizons.setdefault(horizon, []).append(value)
            if (program and entry.get("scored_start") and entry.get("program_digest") == program
                    and entry.get("score_status") == "ok" and entry.get("score_limits_match")):
                starts.append({"status": "ok", "source": "episode_start", "episode": entry["episode"],
                               "score": score, "coverage": covered, "origins": evaluation.stage.size,
                               "horizons": by_horizon,
                               **({"predictions": str(entry["predictions"])} if entry.get("predictions") else {}),
                               "predictions_digest": entry["predictions_digest"],
                               "forecast_digest": _forecast_fingerprint(evaluation)})
        req_reps = max(1, int(expected_repeats)) if expected_repeats is not None else self.config.repeats
        complete = set(range(req_reps)).issubset(available) or len(scores) >= req_reps
        has_scores = bool(scores)
        partial = has_scores and not complete
        return {"episode_count": len(scores), "episode_mean": sum(scores) / len(scores) if has_scores else None,
                "episode_horizons": {key: sum(values) / len(values) for key, values in horizons.items()
                                     if has_scores and len(values) == len(scores)},
                "episode_coverage": sum(coverage) / len(coverage) if coverage else None,
                "scored_start_count": sum(
                    bool(item.get("scored_start"))
                    for item in case
                    if usable(item) and not is_zvp_compute_skip(item)
                ),
                "episodes_unreadable": failed,
                **({"partial": True} if partial else {})}, starts

    def _replay_templates(self, pending: dict[str, tuple[Bench, Path]], references: dict[str, dict[str, Any]],
                          started: float) -> None:
        if not pending:
            return
        runtime = discover_runtime()
        limits = self.config.limits
        workers = min(2, self.config.concurrency, len(pending))
        attr_budget = (
            TEMPLATE_ATTRIBUTION_SECONDS_MODELS
            if self._model_tools_enabled()
            else TEMPLATE_ATTRIBUTION_SECONDS
        )
        deadline = started + attr_budget
        per_job = attr_budget / math.ceil(len(pending) / workers)
        model_context = self._ensure_model_context()
        attr_dir = (
            self.ledger_path.parent / "trajectories" / "template-attribution"
            if getattr(self, "ledger_path", None) is not None
            else ecogym_home() / "trajectories" / "template-attribution"
        )

        def replay(key: str, bench: Bench, template: Path) -> dict[str, Any]:
            seconds = min(limits.total_seconds, per_job, deadline - clock.now())
            if seconds <= 0:
                return {"status": "budget_exhausted"}
            capped = replace(limits, total_seconds=seconds, fit_seconds=min(limits.fit_seconds, seconds),
                             forecast_seconds=min(limits.forecast_seconds, seconds))
            # judge.py enforces wall_deadline on time.monotonic(), whereas ``deadline`` is on awake clock.now().
            wall_deadline = time.monotonic() + float(seconds)
            try:
                judge_kwargs: dict[str, Any] = {
                    "limits": capped,
                    "cancel": self.cancel,
                    "wall_deadline": wall_deadline,
                }
                if model_context is not None:
                    judge_kwargs["model_context"] = model_context
                report, evaluation = _call_judge_program(
                    judge_program,
                    bench,
                    template,
                    SCORED_STAGE,
                    runtime,
                    check_runtime_diagnostics=False,
                    **judge_kwargs,
                )
            except Cancelled:
                raise
            except (OSError, ValueError, RuntimeError) as error:
                return {"status": "error", "error": f"{type(error).__name__}: {error}"[:500]}
            result = {"status": report["status"], "source": "fixed_replay", "coverage": report["coverage"],
                      "origins": report["origins"], "seconds": report["seconds"], "limit_seconds": seconds}
            if report["status"] == "ok" and math.isfinite(report["score"]):
                result.update({"score": report["score"], "forecast_digest": _forecast_fingerprint(evaluation),
                               "horizons": _horizon_scores(evaluation)})
                if isinstance(evaluation, Evaluation):
                    tmp_path: Path | None = None
                    try:
                        attr_dir.mkdir(parents=True, exist_ok=True)
                        pred_path = attr_dir / f"{key[:24]}.npz"
                        tmp_path = attr_dir / f".{key[:24]}.{uuid.uuid4().hex[:8]}.npz.tmp"
                        save_predictions(tmp_path, bench, evaluation)
                        tmp_path.replace(pred_path)
                        result["predictions"] = str(pred_path)
                        result["predictions_digest"] = file_digest(pred_path)
                    except (OSError, ValueError, TypeError, AttributeError):
                        if tmp_path is not None:
                            with contextlib.suppress(OSError):
                                tmp_path.unlink()
            elif report["status"] == "ok":
                result["status"] = "invalid_score"
            return result

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="template-attribution") as pool:
            futures = {key: pool.submit(replay, key, *item) for key, item in pending.items()}
            try:
                for key, future in futures.items():
                    references[key].update(future.result())
            except BaseException:
                if getattr(self, "cancel", None) is not None:
                    self.cancel.set()
                for future in futures.values():
                    future.cancel()
                raise

    def _public_reference(self, research: dict[str, Any] | None, entries: list[dict[str, Any]],
                          adopted: str | None) -> dict[str, Any] | None:
        """Compare one method actually probed this round on development, independently of adoption."""

        if self.method_registry is None or not research:
            return None
        completed = [probe for probe in research.get("probes", ())
                     if probe.get("status") == "evaluated" and probe.get("method")
                     and probe.get("result", {}).get("status") == "ok"]
        if not completed:
            return None
        method = max(completed, key=lambda probe: probe["result"]["mean"])["method"]
        runtime = discover_runtime()
        limits = self.config.limits
        budget = min(limits.total_seconds, PUBLIC_REFERENCE_SECONDS)
        deadline = clock.now() + budget
        tasks = {}
        for task in self.tasks:
            remaining = deadline - clock.now()
            row: dict[str, Any] = {"status": "budget_exhausted", "external": None}
            try:
                if remaining > 0:
                    capped = replace(limits, total_seconds=remaining, fit_seconds=min(limits.fit_seconds, remaining),
                                     forecast_seconds=min(limits.forecast_seconds, remaining))
                    report, _ = self.method_registry.judge(method["digest"], self.benches[task.id], SCORED_STAGE,
                                                           runtime, limits=capped, cancel=self.cancel)
                    row.update({key: report.get(key) for key in ("status", "coverage", "bench", "judge_protocol")})
                    if report.get("status") == "ok" and report.get("coverage") == 1:
                        row["external"] = report.get("score")
            except Cancelled:
                raise
            except (OSError, ValueError, RuntimeError) as error:
                row = {"status": type(error).__name__, "external": None}
            scores = [entry["score"] for entry in entries if entry["task"] == task.id and usable(entry)
                      and (entry.get("candidate") == adopted if adopted is not None else entry["role"] == "incumbent")]
            row["selected"] = sum(scores) / len(scores) if len(scores) >= self.config.repeats else None
            tasks[task.id] = row
        gaps = [row["selected"] - row["external"] for row in tasks.values()
                if row["external"] is not None and row["selected"] is not None]
        gap = sum(gaps) / len(gaps) if gaps and len(gaps) == len(tasks) else None
        return {"method": method, "stage": SCORED_STAGE, "tasks": tasks, "selected_minus_external": gap,
                "budget_seconds": budget}

    def _check_adoptions(self, run_id: str, generations: list[int]) -> None:
        """Measure these generations' adoptions on the training tasks' sealed validation period
        (``verify.check_adoptions``), between rounds: for people judging the run, never for the evolver.

        Only the programs are judged again (no agent runs), so a check takes minutes. A failed check is recorded
        and never stops the run; asking the run to stop stops it (the next resume checks again)."""

        if not self.config.check_adoptions or not generations:
            return
        from .verify import ADOPTION_STAGE, check_adoptions  # verify imports this module

        for generation in generations:
            try:
                bodies = check_adoptions(self.ledger_path, run_id, generations=[generation], cancel=self.cancel)
            except (Cancelled, KeyboardInterrupt):
                raise
            except Exception as error:
                self._sync_writer_lease(run_id)
                self._log(run_id, "adoption_checked", {"generation": generation, "stage": ADOPTION_STAGE,
                                                       "error": f"{type(error).__name__}: {error}"[:1000]})
                continue
            finally:
                self._sync_writer_lease(run_id)
            for body in bodies:
                self._notify("adoption_checked", body)

    def _incumbent_baseline(
        self,
        view: dict[str, Any],
        incumbent: Harness,
        snapshot: Snapshot,
        *,
        generation: int | None = None,
        measurement: str | None = None,
        max_pool_age: int | None = None,
    ) -> dict[str, float]:
        """Per-task pooled mean score of ``incumbent`` across recent unbiased finished rounds under the same guidance.

        Used strictly for cheap intra-generation relay screening (pooling fresh replicates across recent rounds to
        reduce screening variance while avoiding redundant incumbent episodes); the final adoption gate always runs
        fresh or strictly freshness-checked paired episodes. Enforces stochastic age expiry
        (``STOCHASTIC_INCUMBENT_REUSE_MAX_AGE``), bounded pool age (``INCUMBENT_POOL_MAX_AGE_GENS``), Winner's Curse
        guard, episode health gate, and measurement / limits / judge-protocol consistency checks.
        """

        pooled: dict[str, list[float]] = {}
        recent_counts: dict[str, int] = {}
        seen_eps: set[str] = set()
        max_pool_reps = self._max_incumbent_pool_reps()
        base_meas = self._base_measurement()
        rounds = view.get("rounds") or ()
        candidate_entries: list[Mapping[str, Any]] = []
        matching_peer_eps: list[Mapping[str, Any]] = []
        for round_ in rounds:
            if not isinstance(round_, Mapping) or not round_.get("finished"):
                continue
            src_gen_pre = int(round_.get("generation", -1))
            if (
                generation is not None
                and max_pool_age is not None
                and src_gen_pre >= 0
                and (generation - src_gen_pre) > max_pool_age
            ):
                continue
            plan_obj = round_.get("plan")
            plan_meas = (plan_obj or {}).get("measurement") if isinstance(plan_obj, Mapping) else None
            plan_ok = (
                measurement is None
                or plan_meas is None
                or self._plan_measurement_matches(
                    plan_obj,
                    measurement=measurement,
                    harness=incumbent,
                    base_measurement=base_meas,
                )
            )
            for e in round_.get("episodes") or ():
                if isinstance(e, Mapping) and e.get("harness") == incumbent.digest:
                    candidate_entries.append(e)
                    if plan_ok:
                        matching_peer_eps.append(e)
            relay_eps = self._round_relay_incumbent_entries(
                round_,
                incumbent,
                measurement=measurement,
                base_measurement=base_meas,
                require_stage_finished=False,
            )
            candidate_entries.extend(relay_eps)
            matching_peer_eps.extend(relay_eps)

        peer_pool = _group_usable_task_peers(matching_peer_eps, harness=incumbent.digest)
        fresh_tasks: set[str] = set()
        with self._reuse_ledger(candidate_entries) as ledger:
            def _collect(
                ep_list: Sequence[Any],
                matched_entries: list[dict[str, Any]],
                round_seen: set[str],
                *,
                incumbent_only: bool,
            ) -> None:
                for entry in ep_list:
                    if not isinstance(entry, Mapping):
                        continue
                    if incumbent_only and entry.get("role") != "incumbent":
                        continue
                    tid = str(entry.get("task") or "")
                    # a fast-track entry scored the template alone; a reused entry duplicates an earlier round
                    if (
                        entry.get("harness") == incumbent.digest
                        and usable(entry)
                        and not entry.get("fast_track")
                        and not _is_same_run_reuse(entry)
                        and entry.get("score_limits_match") is not False
                        and entry.get("score_stage") in (None, SCORED_STAGE)
                        and entry.get("judge_protocol") in (None, self._judge_protocol())
                        and _episode_healthy_for_reuse(entry, ledger=ledger, peers=peer_pool.get(tid))
                        and finite_float(entry.get("score")) is not None
                        and (entry.get("guidance") or None) == snapshot.guidance.get(entry["task"])
                    ):
                        ep_id = str(entry.get("episode") or "")
                        if ep_id:
                            if ep_id in seen_eps or ep_id in round_seen:
                                continue
                            round_seen.add(ep_id)
                        matched_entries.append(dict(entry))

            for round_ in reversed(rounds):
                if not isinstance(round_, Mapping) or not round_.get("finished"):
                    continue
                src_gen = int(round_.get("generation", -1))
                if generation is not None and (src_gen < 0 or src_gen >= generation):
                    continue
                if generation is not None and max_pool_age is not None and (generation - src_gen) > max_pool_age:
                    continue
                is_stale_pool_round = (
                    generation is not None and (generation - src_gen) > INCUMBENT_POOL_MAX_AGE_GENS
                )
                matched_entries: list[dict[str, Any]] = []
                round_seen: set[str] = set()
                plan_obj = round_.get("plan")
                plan_meas = (plan_obj or {}).get("measurement") if isinstance(plan_obj, Mapping) else None
                if (
                    measurement is None
                    or plan_meas is None
                    or self._plan_measurement_matches(
                        plan_obj,
                        measurement=measurement,
                        harness=incumbent,
                        base_measurement=base_meas,
                    )
                ):
                    _collect(round_.get("episodes") or (), matched_entries, round_seen, incumbent_only=False)
                relay_eps = self._round_relay_incumbent_entries(
                    round_,
                    incumbent,
                    measurement=measurement,
                    base_measurement=base_meas,
                    require_stage_finished=False,
                )
                if relay_eps:
                    _collect(relay_eps, matched_entries, round_seen, incumbent_only=True)
                if not matched_entries:
                    continue
                scored_flags = [bool(e.get("scored_start")) for e in matched_entries if "scored_start" in e]
                is_stochastic = bool(scored_flags) and (
                    (sum(scored_flags) / len(scored_flags)) < AUTO_FAST_TRACK_KEEP
                )
                # Winner's Curse guard: do not lock relay mini-batch screening onto a stochastic adopting round's
                # candidate episodes (role=="candidate" with kept_start < AUTO_FAST_TRACK_KEEP); let the next relay
                # round run 1 fresh contemporary incumbent episode per task to obtain an unbiased baseline.
                if is_stochastic and all(e.get("role") == "candidate" for e in matched_entries):
                    continue
                if generation is not None:
                    # Decouple freshness gating from bounded historical pooling (evict stale rounds older than
                    # INCUMBENT_POOL_MAX_AGE_GENS once recent generations already hold >= 4 healthy replicates).
                    freshness_limit = (
                        STOCHASTIC_INCUMBENT_REUSE_MAX_AGE if is_stochastic else INCUMBENT_REUSE_MAX_AGE_ROUNDS
                    )
                    is_fresh_round = (generation - src_gen) <= freshness_limit
                    for entry in matched_entries:
                        tid = str(entry.get("task") or "")
                        score = finite_float(entry.get("score"))
                        if not tid or score is None:
                            continue
                        if is_fresh_round:
                            if is_stochastic and entry.get("role") != "incumbent":
                                continue
                            fresh_tasks.add(tid)
                        else:
                            if entry.get("role") != "incumbent" or tid not in fresh_tasks:
                                continue
                        if (
                            is_stale_pool_round
                            and recent_counts.get(tid, 0) >= self._effective_incumbent_min_pool_reps()
                        ):
                            continue
                        bucket = pooled.setdefault(tid, [])
                        if len(bucket) < max_pool_reps:
                            ep_id = str(entry.get("episode") or "")
                            if ep_id:
                                seen_eps.add(ep_id)
                            bucket.append(score)
                            if not is_stale_pool_round:
                                recent_counts[tid] = recent_counts.get(tid, 0) + 1
                else:
                    for entry in matched_entries:
                        tid = str(entry.get("task") or "")
                        score = finite_float(entry.get("score"))
                        if not tid or score is None:
                            continue
                        bucket = pooled.setdefault(tid, [])
                        if len(bucket) < max_pool_reps:
                            ep_id = str(entry.get("episode") or "")
                            if ep_id:
                                seen_eps.add(ep_id)
                            bucket.append(score)
                    # Without a generation cutoff (legacy callers) stop once every task is covered by the newest round
                    if len(pooled) >= len(self.tasks):
                        break
        return {task_id: sum(scores) / len(scores) for task_id, scores in pooled.items() if scores}

    def _pool_incumbent_entries(
        self,
        view: Mapping[str, Any],
        incumbent: Harness,
        snapshot: Snapshot,
        measurement: str,
        generation: int,
        current_entries: Sequence[dict[str, Any]],
        *,
        allow_pool: bool = True,
        max_pool_age: int | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Build per-task incumbent replicate pool for full-gate comparison.

        When ``allow_pool=True`` (``reuse_incumbent`` on non-fast-track rounds), pools the round's incumbent
        replicates with verified unbiased ``role=="incumbent"`` replicates (including same-generation and prior
        relay refresh episodes) of the same ``incumbent.digest`` (same measurement & guidance) newest-first up to
        ``_max_incumbent_pool_reps()``, bounding cross-generation drift via ``INCUMBENT_POOL_MAX_AGE_GENS``.
        """

        raw_current: dict[str, list[dict[str, Any]]] = {}
        current_inc_list: list[dict[str, Any]] = []
        seen_cur_eps: set[str] = set()
        for entry in current_entries:
            if entry.get("role") == "incumbent" and usable(entry):
                tid = str(entry.get("task") or "")
                ep_id = str(entry.get("episode") or "")
                if ep_id:
                    if ep_id in seen_cur_eps:
                        continue
                    seen_cur_eps.add(ep_id)
                raw_current.setdefault(tid, []).append(entry)
                current_inc_list.append(entry)
        if not raw_current:
            return {}
        if not allow_pool:
            return raw_current

        max_pool_reps = self._max_incumbent_pool_reps()
        base_meas = self._base_measurement()
        rounds = view.get("rounds") or ()
        candidate_hist: list[Mapping[str, Any]] = []
        matching_hist_peers: list[Mapping[str, Any]] = []
        for round_ in rounds:
            if not isinstance(round_, Mapping):
                continue
            src_gen = int(round_.get("generation", -1))
            if max_pool_age is not None and src_gen >= 0 and (generation - src_gen) > max_pool_age:
                continue
            if round_.get("finished") and 0 <= src_gen < generation:
                plan_ok = self._plan_measurement_matches(
                    round_.get("plan"),
                    measurement=measurement,
                    harness=incumbent,
                    base_measurement=base_meas,
                )
                for e in round_.get("episodes") or ():
                    if (
                        isinstance(e, Mapping)
                        and e.get("harness") == incumbent.digest
                        and e.get("role") == "incumbent"
                        and not e.get("fast_track")
                    ):
                        candidate_hist.append(e)
                        if plan_ok:
                            matching_hist_peers.append(e)
                relay_eps = self._round_relay_incumbent_entries(
                    round_,
                    incumbent,
                    measurement=measurement,
                    base_measurement=base_meas,
                    require_stage_finished=False,
                )
                candidate_hist.extend(relay_eps)
                matching_hist_peers.extend(relay_eps)
            elif not round_.get("finished") and src_gen == generation:
                relay_eps = self._round_relay_incumbent_entries(
                    round_,
                    incumbent,
                    measurement=measurement,
                    base_measurement=base_meas,
                    require_stage_finished=True,
                )
                candidate_hist.extend(relay_eps)
                matching_hist_peers.extend(relay_eps)
        peer_pool = _group_usable_task_peers(
            [*current_inc_list, *matching_hist_peers],
            harness=incumbent.digest,
        )
        pool: dict[str, list[dict[str, Any]]] = {tid: [] for tid in raw_current}
        req_tasks: set[str] = (
            {t.id for t in self.tasks}
            if (getattr(self, "tasks", None) and all(t.id in raw_current for t in self.tasks))
            else set(raw_current.keys())
        )
        recent_counts: dict[str, int] = {}
        seen_eps: set[str] = set()
        eff_min_pool = self._effective_incumbent_min_pool_reps()
        with self._reuse_ledger([*current_inc_list, *candidate_hist]) as ledger:
            # Apply identical health/outlier filtering to current_entries and prior rounds' incumbent entries
            for tid, cur_vals in raw_current.items():
                peers_t = peer_pool.get(tid)
                for entry in cur_vals:
                    if _episode_healthy_for_reuse(entry, ledger=ledger, peers=peers_t):
                        ep_id = str(entry.get("episode") or "")
                        if ep_id:
                            seen_eps.add(ep_id)
                        pool[tid].append(entry)
                        reused_gen = entry.get("reused_from_generation")
                        cur_age = (
                            generation - int(reused_gen)
                            if isinstance(reused_gen, int) and not isinstance(reused_gen, bool)
                            else 0
                        )
                        if cur_age <= INCUMBENT_POOL_MAX_AGE_GENS:
                            recent_counts[tid] = recent_counts.get(tid, 0) + 1
            if candidate_hist:
                live_current = [
                    e
                    for e in current_entries
                    if isinstance(e, Mapping) and not e.get("reused") and not e.get("fast_track")
                ]

                def _collect_pool_wave(
                    raw_eps: Sequence[Mapping[str, Any]],
                ) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
                    wave: dict[str, list[dict[str, Any]]] = {}
                    covered_tasks: set[str] = set()
                    wave_seen: set[str] = set()
                    for entry in raw_eps:
                        tid = str(entry.get("task") or "")
                        if (
                            entry.get("harness") != incumbent.digest
                            or entry.get("fast_track")
                            or _is_same_run_reuse(entry)
                            or not usable(entry)
                            or entry.get("score_limits_match") is False
                            or entry.get("score_stage") not in (None, SCORED_STAGE)
                            or entry.get("judge_protocol") not in (None, self._judge_protocol())
                            or not _episode_healthy_for_reuse(entry, ledger=ledger, peers=peer_pool.get(tid))
                        ):
                            continue
                        if tid not in pool:
                            continue
                        if (entry.get("guidance") or None) != snapshot.guidance.get(tid):
                            continue
                        ep_id = str(entry.get("episode") or "")
                        if not ep_id:
                            continue
                        try:
                            self._evaluation(dict(entry))
                        except (OSError, ValueError, KeyError, TypeError):
                            continue
                        covered_tasks.add(tid)
                        if len(pool[tid]) >= max_pool_reps or ep_id in seen_eps or ep_id in wave_seen:
                            continue
                        wave_seen.add(ep_id)
                        wave.setdefault(tid, []).append(dict(entry))
                    return wave, covered_tasks

                def _admit_balanced_wave(
                    wave_pack: tuple[dict[str, list[dict[str, Any]]], set[str]],
                    *,
                    is_stale: bool,
                    allow_deficit_fill: bool = False,
                ) -> None:
                    wave, covered_tasks = wave_pack
                    if not wave or not req_tasks:
                        return
                    if req_tasks.issubset(covered_tasks):
                        if is_stale and all(recent_counts.get(tid, 0) >= eff_min_pool for tid in req_tasks):
                            return
                        target_level = min(
                            max_pool_reps,
                            min(len(pool[tid]) + len(wave.get(tid, ())) for tid in req_tasks),
                        )
                        for tid in sorted(req_tasks):
                            need = max(0, target_level - len(pool[tid]))
                            for item in wave.get(tid, ())[:need]:
                                ep_id = str(item.get("episode") or "")
                                if ep_id:
                                    seen_eps.add(ep_id)
                                pool[tid].append(item)
                                if not is_stale:
                                    recent_counts[tid] = recent_counts.get(tid, 0) + 1
                    elif allow_deficit_fill:
                        # Same-generation partial relay credits may only equalize tasks strictly below the
                        # round's own replicate count (e.g., incremental refresh 1+1 vs 2), never pushing any
                        # subset above max_cur to create asymmetric [2,3] pooling.
                        max_cur = max((len(pool[tid]) for tid in req_tasks), default=0)
                        for tid in sorted(req_tasks):
                            need = max(0, min(max_cur, max_pool_reps) - len(pool[tid]))
                            if need <= 0 or tid not in wave:
                                continue
                            for item in wave[tid][:need]:
                                ep_id = str(item.get("episode") or "")
                                if ep_id:
                                    seen_eps.add(ep_id)
                                pool[tid].append(item)
                                if not is_stale:
                                    recent_counts[tid] = recent_counts.get(tid, 0) + 1

                for round_ in reversed(rounds):
                    if not isinstance(round_, Mapping):
                        continue
                    src_gen = int(round_.get("generation", -1))
                    age = (generation - src_gen) if src_gen >= 0 else 0
                    if max_pool_age is not None and age > max_pool_age:
                        continue
                    is_stale_pool_round = age > INCUMBENT_POOL_MAX_AGE_GENS
                    if round_.get("finished") and 0 <= src_gen < generation:
                        if self._plan_measurement_matches(
                            round_.get("plan"),
                            measurement=measurement,
                            harness=incumbent,
                            base_measurement=base_meas,
                        ):
                            outer_eps = [
                                e
                                for e in (round_.get("episodes") or ())
                                if isinstance(e, Mapping) and e.get("role") == "incumbent"
                            ]
                            if not (
                                live_current and _stale_tps_stochastic_reuse_triggered(outer_eps, live_current)
                            ):
                                _admit_balanced_wave(
                                    _collect_pool_wave(outer_eps),
                                    is_stale=is_stale_pool_round,
                                    allow_deficit_fill=False,
                                )
                        relay_eps = self._round_relay_incumbent_entries(
                            round_,
                            incumbent,
                            measurement=measurement,
                            base_measurement=base_meas,
                            require_stage_finished=False,
                        )
                        if relay_eps and not (
                            live_current and _stale_tps_stochastic_reuse_triggered(relay_eps, live_current)
                        ):
                            _admit_balanced_wave(
                                _collect_pool_wave(relay_eps),
                                is_stale=is_stale_pool_round,
                                allow_deficit_fill=False,
                            )
                    elif not round_.get("finished") and src_gen == generation:
                        relay_eps = self._round_relay_incumbent_entries(
                            round_,
                            incumbent,
                            measurement=measurement,
                            base_measurement=base_meas,
                            require_stage_finished=True,
                        )
                        if relay_eps:
                            _admit_balanced_wave(
                                _collect_pool_wave(relay_eps),
                                is_stale=is_stale_pool_round,
                                allow_deficit_fill=True,
                            )
            # Safe fallback: never empty a task's pool if every replicate failed health filtering
            for tid, cur_vals in raw_current.items():
                if not pool[tid]:
                    pool[tid] = list(cur_vals)
        return pool

    def _incumbent_prior_entries(
        self,
        view: Mapping[str, Any],
        incumbent: Harness,
        snapshot: Snapshot,
        *,
        generation: int,
        measurement: str | None = None,
        max_pool_age: int | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Collect unbiased prior ``role=="incumbent"`` episode entries (including probe metadata) newest-first."""

        max_pool_reps = self._max_incumbent_pool_reps()
        base_meas = self._base_measurement()
        rounds = view.get("rounds") or ()
        candidate_hist: list[Mapping[str, Any]] = []
        matching_peer_eps: list[Mapping[str, Any]] = []
        for round_ in rounds:
            if not isinstance(round_, Mapping) or not round_.get("finished"):
                continue
            src_gen = int(round_.get("generation", -1))
            if src_gen < 0 or src_gen >= generation:
                continue
            if max_pool_age is not None and (generation - src_gen) > max_pool_age:
                continue
            plan_obj = round_.get("plan")
            plan_meas = (plan_obj or {}).get("measurement") if isinstance(plan_obj, Mapping) else None
            plan_ok = (
                measurement is None
                or plan_meas is None
                or self._plan_measurement_matches(
                    plan_obj,
                    measurement=measurement,
                    harness=incumbent,
                    base_measurement=base_meas,
                )
            )
            for e in round_.get("episodes") or ():
                if isinstance(e, Mapping) and e.get("harness") == incumbent.digest and e.get("role") == "incumbent":
                    candidate_hist.append(e)
                    if plan_ok:
                        matching_peer_eps.append(e)
            relay_eps = self._round_relay_incumbent_entries(
                round_,
                incumbent,
                measurement=measurement,
                base_measurement=base_meas,
                require_stage_finished=False,
            )
            candidate_hist.extend(relay_eps)
            matching_peer_eps.extend(relay_eps)
        if not candidate_hist:
            return {}
        out: dict[str, list[dict[str, Any]]] = {}
        recent_counts: dict[str, int] = {}
        seen_eps: set[str] = set()
        peer_pool = _group_usable_task_peers(matching_peer_eps, harness=incumbent.digest)
        with self._reuse_ledger(candidate_hist) as ledger:
            for round_ in reversed(rounds):
                if not isinstance(round_, Mapping) or not round_.get("finished"):
                    continue
                src_gen = int(round_.get("generation", -1))
                if src_gen < 0 or src_gen >= generation:
                    continue
                age = generation - src_gen
                if max_pool_age is not None and age > max_pool_age:
                    continue
                is_stale_pool_round = age > INCUMBENT_POOL_MAX_AGE_GENS
                round_candidates: list[Mapping[str, Any]] = []
                plan_obj = round_.get("plan")
                plan_meas = (plan_obj or {}).get("measurement") if isinstance(plan_obj, Mapping) else None
                if (
                    measurement is None
                    or plan_meas is None
                    or self._plan_measurement_matches(
                        plan_obj,
                        measurement=measurement,
                        harness=incumbent,
                        base_measurement=base_meas,
                    )
                ):
                    round_candidates.extend(
                        e
                        for e in (round_.get("episodes") or ())
                        if isinstance(e, Mapping) and e.get("role") == "incumbent"
                    )
                round_candidates.extend(
                    self._round_relay_incumbent_entries(
                        round_,
                        incumbent,
                        measurement=measurement,
                        base_measurement=base_meas,
                        require_stage_finished=False,
                    )
                )
                for entry in round_candidates:
                    tid = str(entry.get("task") or "")
                    if (
                        entry.get("harness") != incumbent.digest
                        or entry.get("fast_track")
                        or _is_same_run_reuse(entry)
                        or not usable(entry)
                        or entry.get("score_limits_match") is False
                        or entry.get("score_stage") not in (None, SCORED_STAGE)
                        or entry.get("judge_protocol") not in (None, self._judge_protocol())
                        or not _episode_healthy_for_reuse(entry, ledger=ledger, peers=peer_pool.get(tid))
                        or finite_float(entry.get("score")) is None
                    ):
                        continue
                    if (entry.get("guidance") or None) != snapshot.guidance.get(tid):
                        continue
                    if is_stale_pool_round and recent_counts.get(tid, 0) >= self._effective_incumbent_min_pool_reps():
                        continue
                    if len(out.get(tid, ())) >= max_pool_reps:
                        continue
                    ep_id = str(entry.get("episode") or "")
                    if ep_id:
                        if ep_id in seen_eps:
                            continue
                        seen_eps.add(ep_id)
                    out.setdefault(tid, []).append(dict(entry))
                    if not is_stale_pool_round:
                        recent_counts[tid] = recent_counts.get(tid, 0) + 1
        return out

    def _incumbent_prior_scores(
        self,
        view: Mapping[str, Any],
        incumbent: Harness,
        snapshot: Snapshot,
        *,
        generation: int,
        measurement: str | None = None,
        max_pool_age: int | None = None,
    ) -> dict[str, list[float]]:
        """Collect unbiased prior ``role=="incumbent"`` scores (both full-round and relay refresh episodes)
        newest-first up to ``_max_incumbent_pool_reps()``, bounding drift via ``INCUMBENT_POOL_MAX_AGE_GENS``."""

        entries_map = self._incumbent_prior_entries(
            view,
            incumbent,
            snapshot,
            generation=generation,
            measurement=measurement,
            max_pool_age=max_pool_age,
        )
        return {
            tid: [float(sc) for e in eps if (sc := finite_float(e.get("score"))) is not None]
            for tid, eps in entries_map.items()
            if eps
        }

    def _gen0_balance_scores(
        self,
        view: Mapping[str, Any],
        baseline: Mapping[str, float],
        prior_scores: Mapping[str, Sequence[float]],
    ) -> dict[str, float]:
        """Gen-0 baseline score per task for difficulty-balanced Stage 1 / Stage 2 relay interleaving."""

        by_task: dict[str, list[float]] = {}
        for round_ in view.get("rounds") or ():
            if int(round_.get("generation", -1)) != 0 or not round_.get("finished"):
                continue
            for entry in round_.get("episodes") or ():
                if (
                    isinstance(entry, Mapping)
                    and usable(entry)
                    and (score := finite_float(entry.get("score"))) is not None
                ):
                    by_task.setdefault(str(entry.get("task") or ""), []).append(score)
            break
        scores: dict[str, float] = {tid: sum(vs) / len(vs) for tid, vs in by_task.items() if vs}
        if not scores and prior_scores:
            scores = {tid: sum(vs) / len(vs) for tid, vs in prior_scores.items() if vs}
        if not scores and baseline:
            scores = {tid: float(v) for tid, v in baseline.items() if is_finite(v)}
        return scores

    @staticmethod
    def _incumbent_local_score(view: Mapping[str, Any], incumbent: Harness) -> float | None:
        """Best known template score of ``incumbent`` (0.0 fallback only for unmeasured naive seed)."""

        def _smoke_mean(smoke_obj: Any) -> float | None:
            if not isinstance(smoke_obj, Mapping):
                return None
            tasks_map = smoke_obj.get("tasks")
            if isinstance(tasks_map, Mapping):
                vals = [
                    float(v)
                    for item in tasks_map.values()
                    if isinstance(item, Mapping) and (v := finite_float(item.get("score"))) is not None
                ]
                if vals:
                    return float(sum(vals) / len(vals))
            return finite_float(smoke_obj.get("score"))

        inc_dig = str(getattr(incumbent, "digest", "") or "")
        seed_obj = view.get("seed") if isinstance(view.get("seed"), Mapping) else {}
        seed_dig = str(seed_obj.get("digest") or "")
        if seed_dig and inc_dig == seed_dig:
            if (seed_sm := _smoke_mean(seed_obj.get("smoke"))) is not None:
                return seed_sm
            for st in reversed(view.get("bootstrap_steps") or ()):
                if isinstance(st, Mapping) and (tpl_sc := finite_float(st.get("inc_tpl_score"))) is not None:
                    return tpl_sc
        for round_ in reversed(view.get("rounds") or ()):
            if not isinstance(round_, Mapping):
                continue
            for cand in round_.get("candidates") or ():
                if not isinstance(cand, Mapping) or cand.get("digest") != inc_dig:
                    continue
                if (sc := _smoke_mean(cand.get("smoke"))) is not None:
                    return sc
            for st in reversed(round_.get("relay_stages") or ()):
                if not isinstance(st, Mapping):
                    continue
                for cand in st.get("candidates") or ():
                    if not isinstance(cand, Mapping) or cand.get("digest") != inc_dig:
                        continue
                    if (sc := _smoke_mean(cand.get("smoke"))) is not None:
                        return sc
            if round_.get("finished"):
                tattr = round_.get("template_attribution")
                arms = (tattr or {}).get("arms") if isinstance(tattr, Mapping) else None
                if isinstance(arms, Mapping):
                    for adata in arms.values():
                        if not isinstance(adata, Mapping) or adata.get("harness") != inc_dig:
                            continue
                        tmap = adata.get("tasks")
                        if isinstance(tmap, Mapping):
                            t_vals = [
                                sc
                                for tdata in tmap.values()
                                if isinstance(tdata, Mapping)
                                and isinstance(tdata.get("template"), Mapping)
                                and tdata["template"].get("status") in ("ok", "drift")
                                and (sc := finite_float(tdata["template"].get("score"))) is not None
                            ]
                            if t_vals:
                                return sum(t_vals) / len(t_vals)
                ft_vals = [
                    sc
                    for ep in (round_.get("episodes") or ())
                    if isinstance(ep, Mapping)
                    and ep.get("harness") == inc_dig
                    and ep.get("fast_track")
                    and usable(ep)
                    and (sc := finite_float(ep.get("score"))) is not None
                ]
                if ft_vals:
                    return sum(ft_vals) / len(ft_vals)
        for st in reversed(view.get("bootstrap_steps") or ()):
            if not isinstance(st, Mapping):
                continue
            for cand in (*(st.get("candidates") or ()), *(st.get("frontier") or ())):
                if not isinstance(cand, Mapping) or cand.get("digest") != inc_dig:
                    continue
                if (sc := _smoke_mean(cand.get("smoke"))) is not None:
                    return sc
        if seed_dig and inc_dig == seed_dig:
            return 0.0
        return None

    def _task_difficulty(
        self, view: dict[str, Any], incumbent: Harness, baseline: dict[str, float]
    ) -> dict[str, float]:
        """Priority score per training task for high-regret relay Stage-1 screening.

        Combines gap to the best non-naive reference model (regret) with incumbent replicate spread so Stage 1
        screens the most informative/high-regret tasks across every dataset group first.
        """

        if not baseline:
            return {}
        spread: dict[str, float] = {}
        for round_ in reversed(view.get("rounds") or ()):
            if not round_.get("finished"):
                continue
            by_task: dict[str, list[float]] = {}
            for entry in round_.get("episodes") or ():
                if (entry.get("harness") == incumbent.digest and usable(entry) and not entry.get("fast_track")
                        and (score := finite_float(entry.get("score"))) is not None):
                    by_task.setdefault(entry["task"], []).append(score)
            for task_id, scores in by_task.items():
                if task_id not in spread and len(scores) >= 2:
                    spread[task_id] = max(scores) - min(scores)
            if len(spread) >= len(self.tasks):
                break
        difficulty: dict[str, float] = {}
        for task in self.tasks:
            base = baseline.get(task.id)
            if base is None:
                continue
            bench = self.benches.get(task.id)
            refs = reference_scores(bench, SCORED_STAGE) if bench is not None else {}
            non_naive = [val for k, v in refs.items() if k != "naive" and (val := finite_float(v)) is not None]
            ref_target = max(non_naive) if non_naive else 0.0
            regret = max(0.0, ref_target - base)
            difficulty[task.id] = round(regret + 0.5 * spread.get(task.id, 0.0), 6)
        return difficulty

    def _evolver_model_for(
        self,
        generation: int,
        *,
        relay_stage: int | None = None,
        view: Mapping[str, Any] | None = None,
    ) -> str:
        """Select proposer model via health + diversity-aware weighted routing within the current run.

        When all configured models are healthy (or ``view`` is omitted), rotates deterministically across
        ``config.evolver_models`` to maximize proposer diversity. Models that timed out, crashed, or
        stream-stalled in this run are downweighted so subsequent generations route around flaky models.
        """

        ring = list(dict.fromkeys(ref for ref in (self.config.evolver_model, *self.config.evolver_models) if ref))
        if len(ring) <= 1:
            return self.config.evolver_model
        offset = (max(1, generation) - 1) + (max(0, relay_stage - 1) if relay_stage is not None else 0)
        if view is None:
            return ring[offset % len(ring)]

        uses: dict[str, int] = {m: 0 for m in ring}
        valid_ok: dict[str, float] = {m: 0.0 for m in ring}
        failures: dict[str, float] = {m: 0.0 for m in ring}
        adoptions: dict[str, int] = {m: 0 for m in ring}
        last_model: str | None = None
        seen_objs: set[int] = set()
        stall_threshold = 0.25 * max(60.0, float(self.config.evolver_minutes) * 60.0)

        def _record_session(ev: Any) -> None:
            nonlocal last_model
            if not isinstance(ev, Mapping) or id(ev) in seen_objs:
                return
            seen_objs.add(id(ev))
            m = str(ev.get("model") or "")
            if m not in uses:
                return
            uses[m] += 1
            last_model = m
            cands = ev.get("candidates") or ()
            has_prop = any(isinstance(c, Mapping) and c.get("status") == "proposed" for c in cands)
            stalled_s = float(ev.get("stalled_seconds") or 0.0)
            is_stalled = bool(ev.get("stalled")) or stalled_s > stall_threshold
            status = str(ev.get("status") or "")
            if status in ("infra_failed", "error") or is_stalled or ev.get("early_abort") or ev.get("timeout_retry"):
                failures[m] += 1.0
            elif status in ("timeout", "tool_loop_aborted"):
                failures[m] += 1.0 if not has_prop else 0.5
            elif has_prop:
                valid_ok[m] += 1.0

        for round_ in view.get("rounds") or ():
            has_relay_ev = False
            for stage in round_.get("relay_stages") or ():
                for earlier in stage.get("earlier_evolvers") or ():
                    _record_session(earlier)
                stage_beams = stage.get("beam_evolvers") or ()
                if stage_beams:
                    has_relay_ev = True
                    for bev in stage_beams:
                        _record_session(bev)
                elif stage.get("evolver"):
                    has_relay_ev = True
                    _record_session(stage.get("evolver"))
            for earlier in round_.get("earlier_evolvers") or ():
                _record_session(earlier)
            if not has_relay_ev:
                round_beams = round_.get("beam_evolvers") or ()
                if round_beams:
                    for bev in round_beams:
                        _record_session(bev)
                else:
                    _record_session(round_.get("evolver"))
            if round_.get("finished") and round_.get("outcome") == "adopted":
                win_m = _adopted_candidate_model(round_)
                if win_m in adoptions:
                    adoptions[win_m] += 1

        if all(failures[m] == 0.0 for m in ring):
            return ring[offset % len(ring)]

        scores: dict[str, float] = {}
        for m in ring:
            health = (1.0 + valid_ok[m]) / (1.0 + uses[m] + 2.0 * failures[m])
            reward = 0.25 * (adoptions[m] / max(1, uses[m]))
            diversity = 0.35 / (1.0 + uses[m])
            recency_pen = 0.10 if (m == last_model and len(ring) > 1) else 0.0
            scores[m] = health + reward + diversity - recency_pen
        return max(ring, key=lambda m: (round(scores[m], 6), -((ring.index(m) - offset) % len(ring))))

    def _incumbent_fold_evals(self, incumbent: Harness) -> tuple[dict[str, Evaluation], dict[str, Evaluation]]:
        """Extract cached ``LOCAL_STAGE`` & ``PRE_LOCAL_STAGE`` evaluations from ``StartCache`` and
        ``_template_eval_cache`` (also pre-seeding ``_template_smoke_cache`` & ``_template_eval_cache``)."""

        root = getattr(incumbent, "root", None)
        if not isinstance(root, Path) or not (root / "template" / "predictor.py").is_file() or not self.benches:
            return {}, {}
        try:
            h_mods_dir = _harness_modules_dir_of(root)
            prog_digest = submission_digest_of(root / "template", harness_modules_dir=h_mods_dir)
            tpl_digest = _effective_template_digest(root / "template")
        except (OSError, ValueError):
            return {}, {}
        if not prog_digest:
            return {}, {}

        local_evals: dict[str, Evaluation] = {}
        pre_evals: dict[str, Evaluation] = {}
        smoke_reports: dict[str, dict[str, Any]] = {}
        all_ok = len(self.tasks) > 0
        for task in self.tasks:
            bench = self.benches.get(task.id)
            if bench is None:
                all_ok = False
                continue
            cached = self._start_cache.peek_local(bench, prog_digest, self.config.limits)
            if cached is None:
                all_ok = False
            else:
                report = cached.get("report") or {}
                evaluation = cached.get("evaluation")
                if evaluation is not None:
                    local_evals[task.id] = evaluation
                if report.get("status") == "ok":
                    fd = _forecast_digest(evaluation) if evaluation is not None else None
                    smoke_reports[task.id] = {**report, **({"forecast_digest": fd} if fd is not None else {})}
                else:
                    all_ok = False
            found_pre, cached_pre = self._start_cache.get_pre(bench, prog_digest, self.config.limits)
            if found_pre and cached_pre is not None:
                pre_evals[task.id] = cached_pre

        mt_digest = self._model_tools_digest()
        if all(t.id in self.benches for t in self.tasks) and self.tasks:
            local_key = smoke_cache_key(
                LOCAL_STAGE, tpl_digest, tuple(self.benches[t.id].digest for t in self.tasks), self.config.limits,
                model_tools_digest=mt_digest,
            )
            if all_ok and len(smoke_reports) == len(self.tasks):
                if local_key not in self._template_smoke_cache:
                    while len(self._template_smoke_cache) >= MAX_SHARED_JUDGED:
                        self._template_smoke_cache.pop(next(iter(self._template_smoke_cache)), None)
                    self._template_smoke_cache[local_key] = smoke_reports
                else:
                    self._template_smoke_cache[local_key] = self._template_smoke_cache.pop(local_key)
                if len(local_evals) == len(self.tasks):
                    if local_key not in self._template_eval_cache:
                        while len(self._template_eval_cache) >= MAX_SHARED_EVALS:
                            self._template_eval_cache.pop(next(iter(self._template_eval_cache)), None)
                        self._template_eval_cache[local_key] = dict(local_evals)
                    else:
                        self._template_eval_cache[local_key] = self._template_eval_cache.pop(local_key)
            elif len(local_evals) < len(self.tasks) and local_key in self._template_eval_cache:
                self._template_eval_cache[local_key] = self._template_eval_cache.pop(local_key)
                local_evals = dict(self._template_eval_cache[local_key])

            pre_benches = [
                self.benches[t.id] for t in self.tasks if calibration_pre_stage(self.benches[t.id]) is not None
            ]
            if pre_benches:
                pre_key = smoke_cache_key(
                    PRE_LOCAL_STAGE, tpl_digest, tuple(b.digest for b in pre_benches), self.config.limits,
                    model_tools_digest=mt_digest,
                )
                if len(pre_evals) == len(pre_benches):
                    if pre_key not in self._template_eval_cache:
                        while len(self._template_eval_cache) >= MAX_SHARED_EVALS:
                            self._template_eval_cache.pop(next(iter(self._template_eval_cache)), None)
                        self._template_eval_cache[pre_key] = dict(pre_evals)
                    else:
                        self._template_eval_cache[pre_key] = self._template_eval_cache.pop(pre_key)
                    if pre_key not in self._template_smoke_cache:
                        pre_smoke_reports: dict[str, dict[str, Any]] = {}
                        for b in pre_benches:
                            ev = pre_evals[b.task.id]
                            rep = report_of(b, ev, Run(np.empty(0), "ok", [], None, 0.0, ""))
                            fd = _forecast_digest(ev)
                            if fd is not None:
                                rep = {**rep, "forecast_digest": fd}
                            pre_smoke_reports[b.task.id] = rep
                        while len(self._template_smoke_cache) >= MAX_SHARED_JUDGED:
                            self._template_smoke_cache.pop(next(iter(self._template_smoke_cache)), None)
                        self._template_smoke_cache[pre_key] = pre_smoke_reports
                    else:
                        self._template_smoke_cache[pre_key] = self._template_smoke_cache.pop(pre_key)
                elif len(pre_evals) < len(pre_benches) and pre_key in self._template_eval_cache:
                    self._template_eval_cache[pre_key] = self._template_eval_cache.pop(pre_key)
                    pre_evals = dict(self._template_eval_cache[pre_key])

        return local_evals, pre_evals

    def _check_seed_invariance_advisory(
        self,
        run_id: str,
        view: Mapping[str, Any],
        seed_harness: Harness,
    ) -> dict[str, Any] | None:
        """Gen-0 non-stock/chained seed invariance pre-check (RC-P0-7).

        If the starting harness differs from the stock built-in ``seed`` and fails real-schema
        column-renaming invariance against the active suite's reference schema, persists a
        ``seed_invariance_migration_required`` advisory note into the ledger for Gen 1's brief.
        """

        cache = getattr(self, "_seed_invariance_advisories", None)
        if not isinstance(cache, dict):
            cache = {}
            self._seed_invariance_advisories = cache
        cache_key = (run_id, str(getattr(seed_harness, "digest", "") or ""))
        if cache_key in cache:
            return cache[cache_key]
        existing = _extract_seed_invariance_advisory(view, cache_key[1])
        if existing is not None:
            cache[cache_key] = existing
            return existing
        stock_digest: str | None = None
        with contextlib.suppress(Exception):
            stock_digest = resolve(SEED).digest
        if stock_digest and cache_key[1] == stock_digest:
            cache[cache_key] = None
            return None
        seed_root = getattr(seed_harness, "root", None)
        if not isinstance(seed_root, Path) or not (seed_root / "template" / "predictor.py").is_file():
            cache[cache_key] = None
            return None
        try:
            runtime = discover_runtime()
        except (SandboxUnavailable, OSError):
            return None
        benches_list = list(self.benches.values()) if isinstance(getattr(self, "benches", None), Mapping) else []
        ref_schema = _extract_reference_schema_for_invariance_probe(self.tasks, benches_list)
        try:
            probe = run_schema_renaming_invariance_probe(
                seed_root / "template",
                runtime,
                reference_schema=ref_schema,
                modules_dir=_harness_modules_dir_of(seed_root),
                limits=self.config.limits,
            )
        except Exception:
            return None
        if not (isinstance(probe, Mapping) and probe.get("checked") is True and probe.get("passed") is False):
            cache[cache_key] = None
            return None
        advisory: dict[str, Any] = {
            "kind": "seed_invariance_migration_required",
            "seed_digest": cache_key[1],
            "reason": str(probe.get("reason") or "schema_renaming_invariance_failed"),
            "max_abs_diff": finite_float(probe.get("max_abs_diff")),
            "world_a_only_keys": [str(k) for k in (probe.get("world_a_only_keys") or ()) if str(k).strip()][:20],
            "top_divergences": [str(d) for d in (probe.get("top_divergences") or ()) if str(d).strip()][:10],
            "error": str(probe.get("error") or "")[:400],
        }
        summary_text = _render_seed_invariance_advisory_note(advisory).strip()
        with contextlib.suppress(Exception):
            self._log(run_id, "evolver_note", {
                "generation": 0,
                "kind": "seed_invariance_migration_required",
                "text": summary_text,
                "seed_invariance_migration_required": advisory,
            })
        cache[cache_key] = advisory
        return advisory

    def _run_evolver_session(
        self,
        run_id: str,
        generation: int,
        incumbent: Harness,
        view: dict[str, Any],
        snapshot: Snapshot,
        *,
        settings: EvolverSettings,
        relay_stage: int | None = None,
        starting: Harness | None = None,
        starting_label: str | None = None,
        extra_archived: dict[str, Harness] | None = None,
        extra_known: dict[str, str] | None = None,
        relay_note: str = "",
        allow_discovery: bool = True,
        stage_tag: str = "",
        inherited_discovery: dict[str, Any] | None = None,
        beam_branch: int | None = None,
        beam_parent: str | None = None,
        isolated_caches: bool = False,
        workers: int | None = None,
        branch_model_context: ModelToolsContext | None = None,
        bootstrap_mode: bool = False,
        bootstrap_frontier: Sequence[Mapping[str, Any]] = (),
        force_template_only: bool | None = None,
        bootstrap_probe_floor: float | None = None,
        bootstrap_step: int | None = None,
        fast_track_note_override: str | None = None,
        suppress_discovery: bool = False,
        sibling_screens_path: Path | None = None,
    ) -> dict[str, Any]:
        config = self.config
        with Ledger(self.ledger_path) as ledger:  # the training tasks' guidance only: never a holdout task's
            advice = expert.guidance(ledger, self.tasks, until=snapshot.until)
            agent_local_baseline = _extract_agent_local_baseline(view, ledger)
        with self._cache_lock:
            inc_local_evals, inc_pre_evals = self._incumbent_fold_evals(incumbent)
            if isolated_caches:
                session_judged: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = dict(self._template_smoke_cache)
                session_evals: dict[tuple[Any, ...], dict[str, Evaluation]] = dict(self._template_eval_cache)
            else:
                session_judged = self._template_smoke_cache
                session_evals = self._template_eval_cache
        inc_tpl_meas = self._measured_incumbent_template_score(view, incumbent)
        if inc_tpl_meas is None:
            inc_tpl_meas = self._incumbent_local_score(view, incumbent)
        cold_drafts = (
            self._collect_cold_start_drafts(view, incumbent, run_id=run_id)
            if (bootstrap_mode or (inc_tpl_meas is not None and inc_tpl_meas <= COLD_START_NAIVE_LOCAL_SCORE))
            else []
        )
        draft_note = self._render_cold_start_draft_note(cold_drafts)
        seed_inv_advisory = _extract_seed_invariance_advisory(view, incumbent.digest)
        if seed_inv_advisory is None and generation == 1:
            seed_inv_advisory = self._check_seed_invariance_advisory(run_id, view, incumbent)
        seed_inv_note = _render_seed_invariance_advisory_note(seed_inv_advisory)
        note_parts = [p.strip() for p in (relay_note, seed_inv_note, draft_note) if p and p.strip()]
        effective_relay_note = ("\n\n".join(note_parts) + "\n") if note_parts else ""
        active_settings = settings
        active_allow_discovery = False if suppress_discovery else allow_discovery
        active_inherited_discovery = inherited_discovery
        retry_inherited_from_self = False
        gate, reruns, crashes = self._gate(active_settings.model), 0, 0
        while True:
            _active_mins = finite_float(active_settings.minutes)
            session_budget_s = round(max(0.0, (_active_mins if _active_mins is not None else 0.0) * 60.0), 1)
            ev_stall_cap_s: float | None = None
            session_meta = {
                **({"relay_stage": relay_stage} if relay_stage is not None else {}),
                **({"bootstrap_step": bootstrap_step} if bootstrap_step is not None else {}),
                **({"beam_branch": beam_branch} if beam_branch is not None else {}),
                **({"beam_parent": beam_parent} if beam_parent else {}),
                **({"model": active_settings.model} if active_settings.model else {}),
                "budget_seconds": session_budget_s,
                **(
                    {"reasoning_effort": active_settings.reasoning_effort}
                    if active_settings.reasoning_effort != settings.reasoning_effort
                    else {}
                ),
            }
            lease_lock = getattr(self, "_lease_lock", None)
            with lease_lock if lease_lock is not None else contextlib.nullcontext():
                self._evolver_side_writers = getattr(self, "_evolver_side_writers", 0) + 1
            try:
                model_context = (
                    branch_model_context
                    if branch_model_context is not None
                    else self._ensure_model_context(run_id, generation=generation)
                )
                ev_extra: dict[str, Any] = (
                    {
                        "model_context": model_context,
                        "model_acquire_enabled": bool(getattr(config, "model_acquire_enabled", True)),
                    }
                    if model_context is not None
                    else {}
                )
                eff_force_template_only = (
                    bool(force_template_only)
                    if force_template_only is not None
                    else self._auto_fast_track_force_template_only(generation, view)
                )
                effective_bf: tuple[dict[str, Any], ...] = tuple(
                    dict(item) for item in (bootstrap_frontier or ()) if isinstance(item, Mapping)
                )
                if not effective_bf and not bootstrap_mode:
                    raw_vbf = view.get("bootstrap_frontier") or ()
                    effective_bf = tuple(
                        dict(item)
                        for item in raw_vbf[:BOOTSTRAP_FRONTIER_MAX_SAVED]
                        if isinstance(item, Mapping) and item.get("digest")
                    )
                effective_extra_archived: dict[str, Harness] | None = (
                    dict(extra_archived) if extra_archived else None
                )
                if effective_bf and not bootstrap_mode:
                    arch_map = dict(effective_extra_archived or {})
                    seen_arch_digests = {incumbent.digest, *(h.digest for h in arch_map.values())}
                    for f_idx, f_item in enumerate(effective_bf):
                        f_dig = str(f_item.get("digest") or "")
                        if not f_dig or f_dig in seen_arch_digests:
                            continue
                        try:
                            f_harness = resolve(f_dig)
                        except HarnessError:
                            continue
                        if f_harness is None or not getattr(f_harness, "digest", None):
                            continue
                        f_label = str(f_item.get("label") or f"boot_f{f_idx + 1}")
                        if f_label in arch_map:
                            f_label = f"boot_{f_label}"
                        if f_label not in arch_map:
                            arch_map[f_label] = f_harness
                            seen_arch_digests.add(f_harness.digest)
                    effective_extra_archived = arch_map or None
                active_meas: str | None = None
                active_bmeas: str | None = None
                with contextlib.suppress(Exception):
                    active_meas = self._measurement()
                    if not self._harness_uses_model_tools(incumbent):
                        active_bmeas = self._base_measurement()
                seed_obj_ev = view.get("seed") if isinstance(view.get("seed"), Mapping) else {}
                seed_digest_ev = str(seed_obj_ev.get("digest") or "")
                ev_opt_payload: dict[str, Any] = {
                    "agent_local_baseline": agent_local_baseline or None,
                    "bootstrap_mode": bool(bootstrap_mode),
                    "bootstrap_frontier": effective_bf,
                    "force_template_only": eff_force_template_only,
                    "bootstrap_probe_floor": bootstrap_probe_floor,
                    "drafts_dir": self._drafts_dir(run_id),
                    "measurement": active_meas,
                    "base_measurement": active_bmeas,
                    "seed_digest": seed_digest_ev,
                }
                if gate is not None:
                    ev_opt_payload["service_gate"] = gate
                if cold_drafts:
                    ev_opt_payload["cold_start_drafts"] = cold_drafts
                if suppress_discovery:
                    ev_opt_payload["suppress_discovery"] = True
                if sibling_screens_path is not None:
                    ev_opt_payload["sibling_screens_path"] = sibling_screens_path
                ev_extra.update(_filter_optional_kwargs(run_evolver, ev_opt_payload))
                ft_note = (
                    fast_track_note_override
                    if fast_track_note_override is not None
                    else self._fast_track_note(generation, view)
                )
                # Cap evolver stall-stretch compensation so a dying evolver call aborts and retries fast
                # instead of stretching 2700s -> 4375s while preserving INV-10 gateway caps for episodes.
                ev_budget_s = max(60.0, float(active_settings.minutes) * 60.0)
                active_timeouts = getattr(active_settings, "timeouts", None)
                if active_timeouts is not None and hasattr(active_timeouts, "stall_compensation_seconds"):
                    cur_stall_comp = float(active_timeouts.stall_compensation_seconds)
                    ev_stall_cap = min(
                        cur_stall_comp,
                        EVOLVER_STALL_COMPENSATION_MAX_SECONDS,
                        EVOLVER_STALL_COMPENSATION_SHARE * ev_budget_s,
                    )
                    ev_stall_cap_s = round(max(0.0, float(ev_stall_cap)), 1)
                    session_meta["stall_compensation_cap_seconds"] = ev_stall_cap_s
                    if ev_stall_cap < cur_stall_comp:
                        if is_dataclass(active_timeouts) and not isinstance(active_timeouts, type):
                            capped_timeouts = replace(active_timeouts, stall_compensation_seconds=ev_stall_cap)
                        else:
                            to_attrs = dict(vars(active_timeouts))
                            to_attrs["stall_compensation_seconds"] = ev_stall_cap
                            capped_timeouts = SimpleNamespace(**to_attrs)
                        if is_dataclass(active_settings) and not isinstance(active_settings, type):
                            ev_run_settings = replace(active_settings, timeouts=capped_timeouts)
                        else:
                            set_attrs = dict(vars(active_settings))
                            set_attrs["timeouts"] = capped_timeouts
                            ev_run_settings = SimpleNamespace(**set_attrs)
                    else:
                        ev_run_settings = active_settings
                else:
                    ev_run_settings = active_settings
                outcome = run_evolver(
                    run_id=run_id, generation=generation, incumbent=incumbent, suite=self.suite,
                    tasks=self.tasks, benches=self.benches, view=view, ledger_path=self.ledger_path,
                    settings=ev_run_settings, repeats=config.repeats, episode_minutes=config.minutes,
                    episode_tokens=config.tokens, model=config.model, limits=config.limits,
                    expert_text=expert.render(advice) if advice else "", cancel=self.cancel,
                    workers=workers if workers is not None else config.concurrency,
                    method_research=config.method_research,
                    method_registry=self.method_registry, local_selection=config.local_selection,
                    starting=starting, starting_label=starting_label, extra_archived=effective_extra_archived,
                    extra_known=extra_known, relay_note=effective_relay_note, allow_discovery=active_allow_discovery,
                    stage_tag=stage_tag, inherited_discovery=active_inherited_discovery,
                    fast_track_note=ft_note,
                    shared_judged=session_judged,
                    shared_evals=session_evals,
                    local_evals=inc_local_evals or None,
                    pre_evals=inc_pre_evals or None,
                    use_prior_runs=config.use_prior_runs,
                    **ev_extra,
                )
            except (Cancelled, KeyboardInterrupt) as error:
                self._sync_writer_lease(run_id)
                stopped = getattr(error, "session", None)
                if stopped is not None:  # what the stopped session spent stays on the record (fold.spending)
                    body = stopped.to_dict()
                    cancel_ev_tel = self._evolver_extra_telemetry(
                        {},
                        body,
                        budget_seconds=session_budget_s,
                        stall_compensation_cap_seconds=ev_stall_cap_s,
                    )
                    self._log(run_id, "evolver_finished", {
                        "generation": generation, **session_meta,
                        **session_telemetry_dict(stopped),
                        **cancel_ev_tel,
                        "status": "interrupted", "candidates": [],
                        "unsettled": body.get("unsettled"),
                    })
                raise
            except AgentCrashed as error:
                self._sync_writer_lease(run_id)
                # no call reached the gateway: this machine failed the session. Once may be chance (counted as a
                # service failure, it was reviewed again); a second time the run stops, since waiting changes
                # nothing
                body = error.session.to_dict()
                crash_ev_tel = self._evolver_extra_telemetry(
                    {},
                    body,
                    budget_seconds=session_budget_s,
                    stall_compensation_cap_seconds=ev_stall_cap_s,
                )
                self._log(run_id, "evolver_finished", {
                    "generation": generation, **session_meta,
                    **session_telemetry_dict(error.session),
                    **crash_ev_tel,
                    "status": "error", "candidates": [],
                    "error": f"{type(error).__name__}: {error}"[:2000], **({"rerun": True} if not crashes else {}),
                    "exit_code": body.get("exit_code"),
                })
                crashes += 1
                if crashes > 1:
                    raise HostFailure(f"the evolver session failed on this machine twice: {error}") from error
                continue
            except Exception as error:
                self._sync_writer_lease(run_id)
                self._log(run_id, "evolver_finished", {"generation": generation, **session_meta, "status": "error",
                                                       "error": f"{type(error).__name__}: {error}"[:2000]})
                raise
            finally:
                lease_lock = getattr(self, "_lease_lock", None)
                with lease_lock if lease_lock is not None else contextlib.nullcontext():
                    self._evolver_side_writers = max(0, getattr(self, "_evolver_side_writers", 0) - 1)
                self._sync_writer_lease(run_id)
                if isolated_caches:
                    c_lock = getattr(self, "_cache_lock", None)
                    with c_lock if c_lock is not None else contextlib.nullcontext():
                        for k, v in session_judged.items():
                            self._template_smoke_cache[k] = v
                            while len(self._template_smoke_cache) > MAX_SHARED_JUDGED:
                                self._template_smoke_cache.pop(next(iter(self._template_smoke_cache)), None)
                        for k, v in session_evals.items():
                            self._template_eval_cache[k] = v
                            while len(self._template_eval_cache) > MAX_SHARED_EVALS:
                                self._template_eval_cache.pop(next(iter(self._template_eval_cache)), None)
            c_lock = getattr(self, "_cache_lock", None)
            with c_lock if c_lock is not None else contextlib.nullcontext():
                drafts_buf = getattr(self, "_last_session_drafts", None)
                if drafts_buf is None:
                    drafts_buf = []
                    self._last_session_drafts = drafts_buf
                if isinstance(outcome.get("cold_start_draft"), Mapping):
                    drafts_buf.append(dict(outcome["cold_start_draft"]))
                for raw_d in outcome.get("drafts") or ():
                    if isinstance(raw_d, Mapping):
                        drafts_buf.append(dict(raw_d))
            session = outcome["session"]
            budget = active_settings.minutes * 60
            stalled = _builder_stalled(outcome)
            if str(session.get("status") or "").strip().lower() == "crashed":
                cleaned_cands, dropped_cands = _filter_crashed_session_candidates(outcome.get("candidates") or ())
                outcome["candidates"] = cleaned_cands
                if dropped_cands:
                    session["dropped_crashed_candidates"] = list(dropped_cands)
            no_proposed = not any(item["status"] == "proposed" for item in outcome["candidates"])
            if session.get("status") in ("timeout", "tool_loop_aborted") and no_proposed:
                salvaged_cand = self._salvage_clean_timed_out_candidate(
                    outcome,
                    incumbent=incumbent,
                    generation=generation,
                    stage_tag=stage_tag,
                )
                if salvaged_cand is not None:
                    replaced_salvage = False
                    updated_cands: list[dict[str, Any]] = []
                    for item in outcome["candidates"]:
                        if isinstance(item, Mapping) and item.get("name") == salvaged_cand.get("name"):
                            updated_cands.append(salvaged_cand)
                            replaced_salvage = True
                        else:
                            updated_cands.append(item)
                    if not replaced_salvage:
                        updated_cands.append(salvaged_cand)
                    outcome["candidates"] = updated_cands
                    session["salvaged_candidate"] = salvaged_cand.get("name")
                    no_proposed = False
            # failed calls kept the evolver from working for most of its time and it left nothing to compare: the
            # provider decided this generation, not the evidence (evo:0f0d4068b8b1 generation 5: 871 of 900 s, two
            # duplicates without proposals), so the generation is reviewed again rather than spent. Also treat
            # gateway stall-aborted sessions or >=40% lost-stall empty sessions as crippled so they retry promptly.
            upstream_err_low = str(session.get("upstream_error") or "").lower()
            stall_aborted_session = bool(
                session.get("stall_aborted")
                or "consecutive upstream stream idle" in upstream_err_low
                or "repeated upstream stalls" in upstream_err_low
            )
            crippled = (
                (
                    stalled > STALL_SHARE * budget
                    or stalled >= EVOLVER_EARLY_CRIPPLED_STALL_SHARE * budget
                    or stall_aborted_session
                )
                and no_proposed
            )
            crashed_empty = (
                str(session.get("status") or "").strip().lower() == "crashed"
                and no_proposed
                and not reruns
            )
            # Transient upstream content-filter / early-abort hiccup (e.g. PI_AI_ERROR sensitive content on step 8
            # after 55 s leaving 0 candidates): retry cleanly once without failing the run.
            early_abort = (
                no_proposed
                and float(session.get("seconds") or 0.0) < min(180.0, 0.25 * budget)
                and (
                    bool(session.get("upstream_error"))
                    or (session.get("failed_calls") or 0) > 0
                    or "sensitive" in str(session.get("final_text") or "").lower()
                    or "pi_ai_error" in str(session.get("final_text") or "").lower()
                )
            )
            sess_act = session.get("activity") if isinstance(session.get("activity"), Mapping) else {}
            ev_mt_secs = (
                finite_float(outcome.get("model_tool_seconds"))
                or finite_float(session.get("model_tool_seconds"))
                or finite_float(sess_act.get("model_tool_seconds"))
                or 0.0
            )
            ev_screen_secs = (
                finite_float(outcome.get("screen_seconds"))
                or finite_float(session.get("screen_seconds"))
                or finite_float(sess_act.get("screen_seconds"))
                or 0.0
            )
            tool_latency_secs = max(0.0, float(ev_mt_secs)) + max(0.0, float(ev_screen_secs))
            tool_latency_timeout = bool(budget > 0.0 and tool_latency_secs >= 0.35 * budget)
            stepped_effort = _step_down_reasoning_effort(active_settings.reasoning_effort)
            gate_deadlocked = stalled <= 0.0 and _has_deterministic_gate_rejections(outcome, min_failures=2)
            timed_out_empty = (
                session.get("status") in ("timeout", "tool_loop_aborted")
                and no_proposed
                and not reruns
                and not gate_deadlocked
                and not tool_latency_timeout
                and (stepped_effort != active_settings.reasoning_effort or stalled > 0.20 * budget)
            )
            if (
                session.get("status") in ("timeout", "tool_loop_aborted")
                and no_proposed
                and tool_latency_timeout
            ):
                session["timeout_retry_suppressed_reason"] = "tool_gpu_latency_timeout"
                session["tool_latency_seconds"] = round(tool_latency_secs, 2)
            if (
                session["status"] != "infra_failed"
                and not crippled
                and not crashed_empty
                and not (early_abort and not reruns)
                and not timed_out_empty
            ):
                outcome["budget_seconds"] = session_budget_s
                if ev_stall_cap_s is not None and finite_float(outcome.get("stall_compensation_cap_seconds")) is None:
                    outcome["stall_compensation_cap_seconds"] = ev_stall_cap_s
                if isinstance(session, dict):
                    if finite_float(session.get("budget_seconds")) is None:
                        session["budget_seconds"] = session_budget_s
                    if (
                        ev_stall_cap_s is not None
                        and finite_float(session.get("stall_compensation_cap_seconds")) is None
                    ):
                        session["stall_compensation_cap_seconds"] = ev_stall_cap_s
                if active_settings.reasoning_effort != settings.reasoning_effort:
                    session["reasoning_effort"] = active_settings.reasoning_effort
                if retry_inherited_from_self:
                    mr = outcome.get("method_research")
                    if (
                        isinstance(mr, dict)
                        and not mr.get("discovery")
                        and isinstance(mr.get("inherited_discovery"), Mapping)
                    ):
                        mr["discovery"] = dict(mr["inherited_discovery"])
                return outcome
            retry_ev_tel = self._evolver_extra_telemetry(
                outcome,
                session,
                budget_seconds=session_budget_s,
                stall_compensation_cap_seconds=ev_stall_cap_s,
            )
            body = {
                "generation": generation,
                **session_meta,
                **session_telemetry_dict(session),
                **retry_ev_tel,
                "final_text": str(session.get("final_text") or "")[-4000:],
                "candidates": [],
                **({"method_research": outcome["method_research"]} if "method_research" in outcome else {}),
            }
            if early_abort and session["status"] != "infra_failed" and not crippled:
                body["early_abort"] = (
                    f"evolver ended early ({session.get('seconds', 0):.1f}s) with 0 candidates after upstream error; "
                    "retrying once"
                )
                body["rerun"] = True
            elif timed_out_empty and session["status"] != "infra_failed" and not crippled:
                if stepped_effort != active_settings.reasoning_effort:
                    body["timeout_retry"] = (
                        f"evolver timed out with 0 candidates; stepping down reasoning_effort "
                        f"{active_settings.reasoning_effort}->{stepped_effort} and retrying once"
                    )
                else:
                    body["timeout_retry"] = (
                        f"evolver timed out with 0 candidates after {stalled:.0f}s provider stalls; retrying once"
                    )
                body["rerun"] = True
            elif crashed_empty and session["status"] != "infra_failed" and not crippled:
                body["crashed_retry"] = (
                    "evolver session crashed leaving 0 verified candidates after dropping "
                    "unverified/placeholder slots; retrying once"
                )
                body["rerun"] = True
            elif crippled and session["status"] != "infra_failed":
                body["status"] = "infra_failed"
                body["stalled"] = (f"failed model calls kept the evolver from working for {stalled:.0f} of its "
                                   f"{budget:.0f} seconds and it left no candidate to compare")
            if not body.get("rerun") and gate is not None and gate.limit > 0 and not reruns:
                body["rerun"] = True
            self._log(run_id, "evolver_finished", body)
            if body.get("rerun"):  # one more session, after the outage if the service is down
                reruns += 1
                completed_disc = _extract_reusable_discovery(outcome)
                if completed_disc is not None:
                    active_inherited_discovery = completed_disc
                    active_allow_discovery = False
                    if inherited_discovery is None:
                        retry_inherited_from_self = True
                elif active_inherited_discovery is not None:
                    active_allow_discovery = False
                if stepped_effort != active_settings.reasoning_effort and (
                    timed_out_empty
                    or crippled
                    or session.get("status") in ("timeout", "tool_loop_aborted", "infra_failed")
                ):
                    active_settings = replace(active_settings, reasoning_effort=stepped_effort)
                ev_up_err = str(session.get("upstream_error") or body.get("stalled") or "")
                ev_is_quota = bool(session.get("quota_exhausted")) or is_quota_exhausted_error(None, ev_up_err)
                if (
                    gate is not None
                    and not body.get("early_abort")
                    and not body.get("timeout_retry")
                    and not body.get("crashed_retry")
                    and _gate_confirm(gate, ev_up_err, quota_exhausted=ev_is_quota)
                ):
                    gate.wait(self.cancel)  # ServiceDown once the outage outlasts outage_minutes
                continue
            ev_up_err = str(session.get("upstream_error") or "")
            ev_is_quota = bool(session.get("quota_exhausted")) or is_quota_exhausted_error(None, ev_up_err)
            raise ServiceDown(f"the evolver got no model reply: {session.get('upstream_error') or 'service failure'}"
                              if not body.get("stalled") else f"the evolver could not work: {body['stalled']} "
                              f"({session.get('upstream_error') or 'service failure'})",
                              quota_exhausted=ev_is_quota)

    def _salvage_clean_timed_out_candidate(
        self,
        outcome: Mapping[str, Any],
        *,
        incumbent: Harness,
        generation: int,
        stage_tag: str = "",
    ) -> dict[str, Any] | None:
        """Salvage an already-screened or validated clean candidate from disk before discarding a timed-out
        evolver session.

        Only promotes a record with zero blockers, non-failing probes, an intact ``template_dir/predictor.py``
        (or validated harness directory) on disk, zero forbidden-term violations, and a genuine diff from
        ``incumbent``.
        """

        raw_pool: list[Mapping[str, Any]] = []
        for key in ("salvaged_candidates", "drafts"):
            vals = outcome.get(key)
            if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                for item in vals:
                    if isinstance(item, Mapping):
                        raw_pool.append(item)
        cd = outcome.get("cold_start_draft")
        if isinstance(cd, Mapping):
            raw_pool.append(cd)
        if not raw_pool:
            return None

        inc_root = getattr(incumbent, "root", None)
        if not isinstance(inc_root, Path) or not inc_root.is_dir():
            return None

        forb = forbidden_terms(self.tasks) if getattr(self, "tasks", None) else ()
        inc_beh = behavior_digest(incumbent)
        policy = self._gate_policy()
        ranked: list[tuple[tuple[int, float], Mapping[str, Any], Path]] = []
        for rec in raw_pool:
            if rec.get("quarantined") is True or rec.get("adoptable") is False:
                continue
            if rec.get("blockers") or rec.get("has_blockers") or rec.get("problems"):
                continue
            if rec.get("probe_passed") is False or rec.get("diag_passed") is False:
                continue
            if policy.require_probes:
                req_probe_rate = (
                    float(policy.min_probe_pass_rate) if policy.min_probe_pass_rate is not None else 1.0
                )
                pr_val = finite_float(rec.get("probe_pass_rate"))
                if pr_val is not None:
                    if pr_val + 1e-9 < req_probe_rate:
                        continue
                elif rec.get("probe_passed") is not True:
                    continue
            if policy.max_diagnostic_violation_rate is not None:
                vr_val = finite_float(rec.get("max_diagnostic_violation_rate"))
                if vr_val is not None and vr_val > float(policy.max_diagnostic_violation_rate) + 1e-9:
                    continue
            raw_tpl = rec.get("template_dir") or rec.get("snapshot_dir")
            if not raw_tpl:
                continue
            tpl_path = Path(str(raw_tpl))
            if not tpl_path.is_dir() or not (tpl_path / "predictor.py").is_file():
                continue
            sc_val = finite_float(rec.get("local_score"))
            if sc_val is None:
                sc_val = finite_float(rec.get("score")) or 0.0
            is_val = 1 if str(rec.get("salvaged_from") or "") == "validated_candidate" else 0
            ranked.append(((is_val, float(sc_val)), rec, tpl_path))
        if not ranked:
            return None
        ranked.sort(key=lambda item: item[0], reverse=True)

        slot_name = NAMES[0]
        stage_pfx = str(stage_tag or "").lstrip("-")
        with tempfile.TemporaryDirectory(prefix="ecogym-salvage-", dir=scratch_root()) as tmp:
            tmp_root = Path(tmp)
            for _rk, rec, tpl_path in ranked:
                staging = tmp_root / "staging"
                baseline = tmp_root / "baseline"
                shutil.rmtree(staging, ignore_errors=True)
                shutil.rmtree(baseline, ignore_errors=True)
                try:
                    fork(incumbent, staging)
                    shutil.rmtree(staging / "template", ignore_errors=True)
                    copy_tree(tpl_path, staging / "template")
                    meta = {
                        "name": f"salvage-g{generation}{stage_pfx}{slot_name}",
                        "parent": incumbent.digest,
                        "author": "evolver",
                    }
                    harness = normalize(staging, **meta)
                    normalize(fork(incumbent, baseline), **meta)
                except (HarnessError, OSError):
                    continue
                if forb and term_problems(staging, forb):
                    continue
                changes = diff(baseline, staging)
                if not changes:
                    continue
                beh = behavior_digest(harness)
                if beh == inc_beh:
                    continue
                stored = store(Harness.load(staging))
                src_lbl = str(rec.get("label") or rec.get("variant") or rec.get("candidate_name") or "screened")
                return {
                    "name": slot_name,
                    "ok": True,
                    "status": "proposed",
                    "digest": stored.digest,
                    "harness": stored,
                    "summary": stored.summary or f"salvaged clean candidate ({src_lbl})",
                    "proposal": (
                        f"# 候选 {slot_name}（超时自动打捞自 `{src_lbl}`）\n\n"
                        "超时前已完成筛选与校验的洁净模板。\n"
                    ),
                    "agent": asdict(stored.agent),
                    "changes": changes,
                    "smoke": rec.get("smoke"),
                    "problems": [],
                    "warnings": [f"进化器超时，宿主已自动打捞磁盘洁净候选 `{src_lbl}`。"],
                    "template_only": True,
                    "salvaged_on_timeout": True,
                }
        return None

    def _candidate_record(
        self,
        generation: int,
        incumbent: Harness,
        candidate: dict[str, Any],
        seen: set[str],
        *,
        duplicate_msg: str | None = None,
        seen_fps: set[tuple[Any, ...]] | None = None,
        fast_track_mode: bool = False,
        proposer_model: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        changes = candidate.get("changes", [])
        raw_cand_agent = candidate.get("agent")
        raw_inc_agent = asdict(incumbent.agent)
        if bool(getattr(self.config, "model", None)) and isinstance(raw_cand_agent, Mapping):
            agent_changed = {k: v for k, v in raw_cand_agent.items() if k != "model"} != {
                k: v for k, v in raw_inc_agent.items() if k != "model"
            }
        else:
            agent_changed = raw_cand_agent != raw_inc_agent
        harness_obj = candidate.get("harness")
        inc_root = getattr(incumbent, "root", None)
        is_template_only_diff = is_fast_track_template_only_changes(
            changes,
            incumbent_root=inc_root,
            candidate_root=getattr(harness_obj, "root", None),
            agent_changed=agent_changed,
        )
        is_trivial_doc_edit = (
            not is_template_only_diff
            and _is_trivial_doc_only_shell_edit(
                changes,
                agent_changed,
                harness=harness_obj,
                incumbent_root=inc_root,
                local_selection=getattr(self.config, "local_selection", DEFAULT_LOCAL_SELECTION),
                forbidden_terms_list=forbidden_terms(self.tasks) if getattr(self, "tasks", None) else (),
            )
        )
        shell_dig = candidate.get("non_template_shell_digest") or _safe_shell_digest(harness_obj)
        tpl_dig = candidate.get("template_digest") or _safe_template_digest(harness_obj)
        mod_dig = candidate.get("modules_digest") or _safe_modules_digest(harness_obj)
        tpl_sig_norm = _normalize_template_sig(candidate.get("template_sig"))
        fp_keys = _candidate_fp_keys(
            {
                **candidate,
                **({"non_template_shell_digest": shell_dig} if shell_dig else {}),
                **({"modules_digest": mod_dig} if mod_dig else {}),
                **({"trivial_doc_edit": True} if is_trivial_doc_edit else {}),
            },
            harness=harness_obj,
            template_only=is_template_only_diff,
            trivial_doc_edit=is_trivial_doc_edit,
            fast_track_mode=fast_track_mode,
        )
        behavior = behavior_digest(harness_obj) if candidate["status"] == "proposed" else None
        if behavior is not None and behavior in seen:
            candidate["status"], candidate["ok"] = "duplicate", False
            candidate["problems"] = [
                *candidate["problems"],
                duplicate_msg or "与在任版本或以往比较过的候选内容相同（harness.toml 的名称、摘要不算）",
            ]
        elif behavior is not None and seen_fps is not None and fp_keys and any(k in seen_fps for k in fp_keys):
            candidate["status"], candidate["ok"] = "duplicate", False
            candidate["problems"] = [
                *candidate["problems"],
                "与同代其他分支或前序阶段候选的本地预测指纹完全一致（非模板外壳相同或处于纯模板快速通道）",
            ]
        elif behavior is not None:
            seen.add(behavior)
            if seen_fps is not None and fp_keys:
                seen_fps.update(fp_keys)
        patches, budget = [], PATCH_LIMIT
        for change in changes:
            patch = change["patch"][: max(budget, 0)]
            budget -= len(patch)
            patches.append({**change, "patch": patch})
        body = {"generation": generation, "name": candidate["name"], "status": candidate["status"],
                "digest": candidate.get("digest"), "behavior": behavior, "parent": incumbent.digest,
                "base": candidate.get("base"),  # the archived version it was reset to; None: the incumbent
                "summary": candidate.get("summary", ""), "proposal": candidate.get("proposal", ""),
                "agent": candidate.get("agent"), "changes": patches, "smoke": candidate.get("smoke"),
                "problems": candidate.get("problems", []), "warnings": candidate.get("warnings", [])}
        if candidate.get("method_research"):
            body["method_research"] = candidate["method_research"]
        if candidate.get("hypothesis"):
            body["hypothesis"] = candidate["hypothesis"]
        if candidate.get("origin_label"):
            body["origin_label"] = candidate["origin_label"]
        if "artifact_digests" in candidate and isinstance(candidate["artifact_digests"], (list, tuple)):
            body["artifact_digests"] = list(candidate["artifact_digests"])
        if tpl_dig:
            body["template_digest"] = tpl_dig
        if shell_dig:
            body["non_template_shell_digest"] = shell_dig
        if mod_dig:
            body["modules_digest"] = mod_dig
        if tpl_sig_norm is not None:
            body["template_sig"] = list(tpl_sig_norm)
        prop_model = proposer_model or candidate.get("proposer_model")
        if prop_model:
            body["proposer_model"] = prop_model
        template_only = candidate["status"] == "proposed" and is_template_only_diff
        trivial_doc_edit = candidate["status"] == "proposed" and is_trivial_doc_edit
        body["template_only"] = bool(template_only)
        body["trivial_doc_edit"] = bool(trivial_doc_edit)
        if _candidate_has_module_changes(candidate):
            body["modules_changed"] = True
        raw_mod_errs = candidate.get("module_load_errors")
        if isinstance(raw_mod_errs, Sequence) and not isinstance(raw_mod_errs, (str, bytes)):
            clean_mod_errs = [str(e).strip() for e in raw_mod_errs if str(e).strip()][:5]
            if clean_mod_errs:
                body["module_load_errors"] = clean_mod_errs
        if isinstance(candidate.get("runtime_speedup"), Mapping):
            body["runtime_speedup"] = dict(candidate["runtime_speedup"])
        return body, template_only

    @staticmethod
    def _evolver_extra_telemetry(
        outcome: Mapping[str, Any],
        session: Mapping[str, Any],
        *,
        budget_seconds: float | None = None,
        fallback_budget_seconds: float | None = None,
        stall_compensation_cap_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Collect numeric budget, Mode B model-tool, and GPU/stall extension telemetry for ``evolver_finished``."""

        ev_tel: dict[str, Any] = {}
        sess_act = session.get("activity") if isinstance(session.get("activity"), Mapping) else {}

        resolved_budget = finite_float(budget_seconds)
        if resolved_budget is None:
            resolved_budget = finite_float(outcome.get("budget_seconds"))
        if resolved_budget is None:
            resolved_budget = finite_float(session.get("budget_seconds"))
        if resolved_budget is None:
            resolved_budget = finite_float(fallback_budget_seconds)
        if resolved_budget is not None and resolved_budget >= 0.0:
            ev_tel["budget_seconds"] = round(float(resolved_budget), 1)

        cap_val = finite_float(stall_compensation_cap_seconds)
        if cap_val is None:
            cap_val = finite_float(outcome.get("stall_compensation_cap_seconds"))
        if cap_val is None:
            cap_val = finite_float(session.get("stall_compensation_cap_seconds"))
        if cap_val is not None and cap_val >= 0.0:
            ev_tel["stall_compensation_cap_seconds"] = round(float(cap_val), 1)

        sec_val = outcome.get("model_tool_seconds")
        if sec_val is None or sec_val == "":
            sec_val = session.get("model_tool_seconds")
        if sec_val is None or sec_val == "":
            sec_val = sess_act.get("model_tool_seconds")
        if sec_val is not None and sec_val != "":
            ev_tel["model_tool_seconds"] = sec_val

        for num_key in (
            "gpu_tool_seconds",
            "gpu_tool_extended_seconds",
            "gpu_tool_compensated_seconds",
            "screen_seconds",
            "tool_latency_seconds",
        ):
            raw_v = outcome.get(num_key)
            if raw_v is None or raw_v == "":
                raw_v = session.get(num_key)
            if raw_v is None or raw_v == "":
                raw_v = sess_act.get(num_key)
            f_v = finite_float(raw_v)
            if f_v is not None and f_v >= 0.0:
                ev_tel[num_key] = round(float(f_v), 2)

        raw_supp = session.get("timeout_retry_suppressed_reason") or outcome.get("timeout_retry_suppressed_reason")
        if isinstance(raw_supp, str) and raw_supp.strip():
            ev_tel["timeout_retry_suppressed_reason"] = raw_supp.strip()

        raw_stderr_tail = session.get("stderr_tail") or outcome.get("stderr_tail")
        if isinstance(raw_stderr_tail, str) and raw_stderr_tail.strip():
            ev_tel["stderr_tail"] = raw_stderr_tail.strip()[:1024]

        for dev_key in ("device_used", "model_tool_device_used"):
            d_val = _normalize_device_name(outcome.get(dev_key)) or _normalize_device_name(session.get(dev_key))
            if d_val is not None:
                ev_tel[dev_key] = d_val
        for devs_key in ("devices_used", "model_tool_devices_used"):
            ds_val = _normalize_device_list(outcome.get(devs_key)) or _normalize_device_list(session.get(devs_key))
            if ds_val is not None:
                ev_tel[devs_key] = ds_val
        return ev_tel

    def _log_evolver_finished(
        self,
        run_id: str,
        generation: int,
        outcome: dict[str, Any],
        *,
        relay_stage: int | None = None,
        bootstrap_step: int | None = None,
        model: str | None = None,
        beam_branch: int | None = None,
        beam_parent: str | None = None,
        budget_seconds: float | None = None,
    ) -> None:
        session = outcome["session"]
        fb_mins = finite_float(self.config.evolver_minutes)
        ev_tel = self._evolver_extra_telemetry(
            outcome,
            session,
            budget_seconds=budget_seconds,
            fallback_budget_seconds=round(max(0.0, (fb_mins if fb_mins is not None else 0.0) * 60.0), 1),
        )
        self._log(run_id, "evolver_finished", {
            "generation": generation,
            **({"relay_stage": relay_stage} if relay_stage is not None else {}),
            **({"bootstrap_step": bootstrap_step} if bootstrap_step is not None else {}),
            **({"beam_branch": beam_branch} if beam_branch is not None else {}),
            **({"beam_parent": beam_parent} if beam_parent else {}),
            **({"model": model} if model else {}),
            **({"reasoning_effort": session["reasoning_effort"]} if session.get("reasoning_effort") else {}),
            **session_telemetry_dict(session),
            **ev_tel,
            "final_text": str(session.get("final_text") or "")[-4000:],
            "candidates": [{"name": item["name"], "status": item["status"]} for item in outcome["candidates"]],
            **({"method_research": outcome["method_research"]} if "method_research" in outcome else {}),
        })

    def _scored_template_fingerprint(
        self,
        harness: Harness,
        task: TaskSpec,
        view: Mapping[str, Any],
        measurement: str,
    ) -> dict[str, Any] | None:
        """Compute or retrieve a cached deterministic ``SCORED_STAGE`` template prediction fingerprint.

        Used strictly ex-ante by ``_identify_zero_variance_paired_tasks`` to verify bit-identical template
        predictions on untouched tasks before launching stochastic agent episodes. Fail-closed: returns
        ``None`` if ``harness.root / 'template'`` or ``self.benches[task.id]`` is absent or judging fails.
        """

        bench = self.benches.get(task.id)
        h_root = getattr(harness, "root", None)
        if bench is None or not isinstance(h_root, Path) or not (h_root / "template" / "predictor.py").is_file():
            return None
        try:
            h_mods_dir = _harness_modules_dir_of(h_root)
            prog_digest = str(
                submission_digest_of(h_root / "template", harness_modules_dir=h_mods_dir) or ""
            )
        except (OSError, ValueError):
            return None
        if not prog_digest:
            return None

        cache_key = (measurement, task.id, prog_digest)
        lock = getattr(self, "_cache_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            fp_cache = getattr(self, "_scored_template_fp_cache", None)
            if isinstance(fp_cache, dict) and cache_key in fp_cache:
                return dict(fp_cache[cache_key])

        expected_proto = self._judge_protocol()
        base_meas = self._base_measurement()
        # Check prior finished rounds' template_attribution and fast_track entries first (zero compute!)
        for rd in reversed(view.get("rounds") or ()):
            if not isinstance(rd, Mapping) or not rd.get("finished"):
                continue
            plan_obj = rd.get("plan")
            if isinstance(plan_obj, Mapping) and not self._plan_measurement_matches(
                plan_obj, measurement=measurement, harness=harness, base_measurement=base_meas
            ):
                continue
            tattr = rd.get("template_attribution")
            arms = (tattr or {}).get("arms") if isinstance(tattr, Mapping) else None
            if isinstance(arms, Mapping):
                for adata in arms.values():
                    if not isinstance(adata, Mapping):
                        continue
                    trow = (adata.get("tasks") or {}).get(task.id) if isinstance(adata.get("tasks"), Mapping) else None
                    tpl = trow.get("template") if isinstance(trow, Mapping) else None
                    if (
                        isinstance(tpl, Mapping)
                        and tpl.get("status") == "ok"
                        and tpl.get("program_digest") == prog_digest
                        and (not tpl.get("bench") or tpl.get("bench") == bench.digest)
                        and tpl.get("forecast_digest")
                    ):
                        rec = {
                            "status": "ok",
                            "program_digest": prog_digest,
                            "forecast_digest": str(tpl["forecast_digest"]),
                            "predictions_digest": str(tpl.get("predictions_digest") or ""),
                            "score": finite_float(tpl.get("score")),
                        }
                        self._cache_scored_template_fp(cache_key, rec)
                        return dict(rec)
            for ep in rd.get("episodes") or ():
                if (
                    isinstance(ep, Mapping)
                    and ep.get("fast_track")
                    and usable(ep)
                    and ep.get("task") == task.id
                    and ep.get("program_digest") == prog_digest
                    and ep.get("score_stage") == SCORED_STAGE
                    and ep.get("judge_protocol") == expected_proto
                    and ep.get("predictions")
                    and ep.get("predictions_digest")
                ):
                    try:
                        ev = self._evaluation(dict(ep))
                        if np.asarray(ev.predicted).size == 0:
                            continue
                        fd = _forecast_fingerprint(ev)
                    except (OSError, ValueError, KeyError, TypeError):
                        continue
                    rec = {
                        "status": "ok",
                        "program_digest": prog_digest,
                        "forecast_digest": fd,
                        "predictions_digest": str(ep["predictions_digest"]),
                        "score": finite_float(ep.get("score")),
                    }
                    self._cache_scored_template_fp(cache_key, rec)
                    return dict(rec)

        try:
            runtime = discover_runtime()
        except (SandboxUnavailable, OSError):
            return None
        model_context = self._ensure_model_context()
        with tempfile.TemporaryDirectory(prefix="zvp-tpl-", dir=scratch_root()) as tmp:
            program_dir = Path(tmp) / "template"
            program_dir.mkdir()
            try:
                snap_dig = snapshot_program(
                    h_root / "template",
                    program_dir,
                    harness_modules_dir=_harness_modules_dir_of(h_root),
                )
                def _scored_judge(*j_args: Any, **j_kwargs: Any) -> tuple[dict[str, Any], Any]:
                    return _call_judge_program(
                        judge_program, *j_args, check_runtime_diagnostics=False, **j_kwargs
                    )

                judge_kwargs: dict[str, Any] = {
                    "limits": self.config.limits,
                    "cancel": self.cancel,
                    "judge": _scored_judge,
                }
                if model_context is not None:
                    judge_kwargs["model_context"] = model_context
                report, evaluation = judge_steady(
                    bench, program_dir, SCORED_STAGE, runtime, **judge_kwargs,
                )
            except Cancelled:
                raise
            except (OSError, ToolError, ValueError, RuntimeError):
                return None
            if (
                report.get("status") != "ok"
                or not isinstance(evaluation, Evaluation)
                or np.asarray(evaluation.predicted).size == 0
            ):
                return None
            sc = finite_float(report.get("score"))
            if sc is None:
                return None
            fd = _forecast_fingerprint(evaluation)
            pred_tmp = Path(tmp) / "preds.npz"
            save_predictions(pred_tmp, bench, evaluation)
            pd = file_digest(pred_tmp)
            rec = {
                "status": "ok",
                "program_digest": snap_dig or prog_digest,
                "forecast_digest": fd,
                "predictions_digest": pd,
                "score": sc,
            }
            self._cache_scored_template_fp(cache_key, rec)
            return dict(rec)

    def _cache_scored_template_fp(self, cache_key: tuple[str, str, str], rec: Mapping[str, Any]) -> None:
        lock = getattr(self, "_cache_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            fp_cache = getattr(self, "_scored_template_fp_cache", None)
            if not isinstance(fp_cache, dict):
                fp_cache = {}
                self._scored_template_fp_cache = fp_cache
            if len(fp_cache) >= _MAX_SCORED_PROBE_CACHE:
                fp_cache.pop(next(iter(fp_cache)), None)
            fp_cache[cache_key] = dict(rec)

    def _local_template_fingerprint(
        self,
        harness: Harness,
        task: TaskSpec,
        *,
        smoke: Mapping[str, Any] | None = None,
    ) -> str | None:
        """Compute or retrieve a cached deterministic ``LOCAL_STAGE`` template prediction fingerprint.

        Populates ``self._start_cache`` when cold so ``_identify_zero_variance_paired_tasks`` NEVER
        skips the ``LOCAL_STAGE`` bit-identity check. Fail-closed: returns ``None`` if unavailable.
        """

        bench = self.benches.get(task.id)
        h_root = getattr(harness, "root", None)
        if bench is None or not isinstance(h_root, Path) or not (h_root / "template" / "predictor.py").is_file():
            return None
        if isinstance(smoke, Mapping):
            smoke_tasks = smoke.get("tasks")
            if isinstance(smoke_tasks, Mapping) and isinstance(smoke_tasks.get(task.id), Mapping):
                st_row = smoke_tasks[task.id]
                if st_row.get("status") == "ok" and st_row.get("forecast_digest"):
                    return str(st_row["forecast_digest"])
        try:
            h_mods_dir = _harness_modules_dir_of(h_root)
            prog_digest = str(
                submission_digest_of(h_root / "template", harness_modules_dir=h_mods_dir) or ""
            )
        except (OSError, ValueError):
            return None
        if not prog_digest:
            return None
        start_cache = getattr(self, "_start_cache", None)
        model_context = self._ensure_model_context() if hasattr(self, "_ensure_model_context") else None
        key_opts: dict[str, Any] = {"model_context": model_context} if model_context is not None else {}
        if start_cache is not None:
            cached = start_cache.peek_local(bench, prog_digest, self.config.limits, **key_opts)
            if cached and cached.get("evaluation") is not None:
                ev_cached = cached["evaluation"]
                if np.asarray(getattr(ev_cached, "predicted", ())).size == 0:
                    return None
                return _forecast_digest(ev_cached)
        try:
            runtime = discover_runtime()
        except (SandboxUnavailable, OSError):
            return None
        with tempfile.TemporaryDirectory(prefix="zvp-local-", dir=scratch_root()) as tmp:
            program_dir = Path(tmp) / "template"
            program_dir.mkdir()
            try:
                snapshot_program(
                    h_root / "template",
                    program_dir,
                    harness_modules_dir=_harness_modules_dir_of(h_root),
                )

                def _compute_local() -> tuple[dict[str, Any], Evaluation]:
                    def _local_judge(*j_args: Any, **j_kwargs: Any) -> tuple[dict[str, Any], Any]:
                        return _call_judge_program(
                            judge_program, *j_args, check_runtime_diagnostics=False, **j_kwargs
                        )

                    judge_kwargs: dict[str, Any] = {
                        "limits": self.config.limits,
                        "cancel": self.cancel,
                        "judge": _local_judge,
                    }
                    if model_context is not None:
                        judge_kwargs["model_context"] = model_context
                    return judge_steady(bench, program_dir, LOCAL_STAGE, runtime, **judge_kwargs)

                if start_cache is not None:
                    report, evaluation, _ = start_cache.get_or_judge(
                        bench, prog_digest, self.config.limits, _compute_local, **key_opts
                    )
                else:
                    report, evaluation = _compute_local()
            except Cancelled:
                raise
            except (OSError, ToolError, ValueError, RuntimeError):
                return None
            if (
                report.get("status") != "ok"
                or not isinstance(evaluation, Evaluation)
                or np.asarray(evaluation.predicted).size == 0
            ):
                return None
            return _forecast_digest(evaluation)

    def _identify_zero_variance_paired_tasks(
        self,
        run_id: str,
        generation: int,
        incumbent: Harness,
        candidates: Sequence[Mapping[str, Any]],
        view: Mapping[str, Any],
        measurement: str,
        *,
        tasks: Sequence[TaskSpec] | None = None,
    ) -> dict[tuple[str, str], dict[str, Any]]:
        """Identify ex-ante ``(candidate_name, task_id)`` pairs safe for compute-only zero-variance pairing.

        Strict fail-closed behavioral-diff invariants (NEVER fires if violated or cold):
        1. Zero non-template agent-instruction/shell/``[agent]`` behavioral diff
           (``_harnesses_have_identical_agent_shell``);
        2. Bit-identical ``LOCAL_STAGE`` template predictions (populating ``_start_cache`` if cold;
           NEVER skipped when cache or smoke metadata is absent);
        3. Bit-identical ``SCORED_STAGE`` template predictions (matching canonical ``forecast_digest`` with
           ``status == 'ok'`` on both sides).
        """

        del run_id, generation
        if not candidates:
            return {}
        target_tasks = list(tasks) if tasks is not None else list(self.tasks)
        if not target_tasks or not self.benches:
            return {}
        pinned_model = bool(getattr(self.config, "model", None))
        eligible_cands = [
            cand
            for cand in candidates
            if isinstance(cand, Mapping)
            and cand.get("name")
            and cand.get("harness") is not None
            and not _is_verified_runtime_speedup(cand)
            and _harnesses_have_identical_agent_shell(cand, incumbent, pinned_model=pinned_model)
        ]
        if not eligible_cands:
            return {}

        # Step 1: Mandatory LOCAL_STAGE bit-identity check (populates StartCache if cold; never skips!)
        local_jobs: dict[tuple[str, str], tuple[Harness, TaskSpec, Mapping[str, Any] | None]] = {}
        for cand in eligible_cands:
            c_harness = cand["harness"]
            c_smoke = cand.get("smoke") if isinstance(cand.get("smoke"), Mapping) else None
            for task in target_tasks:
                if task.id not in self.benches:
                    continue
                local_jobs.setdefault((incumbent.digest, task.id), (incumbent, task, None))
                local_jobs.setdefault((c_harness.digest, task.id), (c_harness, task, c_smoke))
        if not local_jobs:
            return {}

        local_fds: dict[tuple[str, str], str | None] = {}
        workers = min(max(1, int(self.config.concurrency)), max(1, len(local_jobs)))
        if workers <= 1 or len(local_jobs) <= 1:
            for key, (h_obj, t_obj, sm_obj) in local_jobs.items():
                local_fds[key] = self._local_template_fingerprint(h_obj, t_obj, smoke=sm_obj)
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="zvp-local") as pool:
                local_futs = {
                    key: pool.submit(self._local_template_fingerprint, h_obj, t_obj, smoke=sm_obj)
                    for key, (h_obj, t_obj, sm_obj) in local_jobs.items()
                }
                for key, fut in local_futs.items():
                    local_fds[key] = fut.result()

        need_checks: list[tuple[Mapping[str, Any], TaskSpec, str]] = []
        for cand in eligible_cands:
            c_harness = cand["harness"]
            for task in target_tasks:
                if task.id not in self.benches:
                    continue
                i_local_fd = local_fds.get((incumbent.digest, task.id))
                c_local_fd = local_fds.get((c_harness.digest, task.id))
                if not i_local_fd or not c_local_fd or i_local_fd != c_local_fd:
                    continue
                need_checks.append((cand, task, c_local_fd))
        if not need_checks:
            return {}

        # Step 2: Mandatory SCORED_STAGE bit-identity check
        unique_jobs: dict[tuple[str, str], tuple[Harness, TaskSpec]] = {}
        for cand, task, _local_fd in need_checks:
            unique_jobs.setdefault((incumbent.digest, task.id), (incumbent, task))
            c_harness = cand["harness"]
            unique_jobs.setdefault((c_harness.digest, task.id), (c_harness, task))

        fps: dict[tuple[str, str], dict[str, Any] | None] = {}
        scored_workers = min(max(1, int(self.config.concurrency)), max(1, len(unique_jobs)))
        if scored_workers <= 1 or len(unique_jobs) <= 1:
            for key, (h_obj, t_obj) in unique_jobs.items():
                fps[key] = self._scored_template_fingerprint(h_obj, t_obj, view, measurement)
        else:
            with ThreadPoolExecutor(max_workers=scored_workers, thread_name_prefix="zvp-check") as pool:
                futs = {
                    key: pool.submit(self._scored_template_fingerprint, h_obj, t_obj, view, measurement)
                    for key, (h_obj, t_obj) in unique_jobs.items()
                }
                for key, fut in futs.items():
                    fps[key] = fut.result()

        paired: dict[tuple[str, str], dict[str, Any]] = {}
        for cand, task, local_fd in need_checks:
            c_name = str(cand["name"])
            c_harness = cand["harness"]
            inc_fp = fps.get((incumbent.digest, task.id))
            cand_fp = fps.get((c_harness.digest, task.id))
            if not (
                isinstance(inc_fp, Mapping)
                and isinstance(cand_fp, Mapping)
                and inc_fp.get("status") == "ok"
                and cand_fp.get("status") == "ok"
                and inc_fp.get("forecast_digest")
                and cand_fp.get("forecast_digest")
                and str(inc_fp["forecast_digest"]) == str(cand_fp["forecast_digest"])
            ):
                continue
            paired[(c_name, task.id)] = {
                "task": task.id,
                "candidate": c_name,
                "candidate_program_digest": str(cand_fp.get("program_digest") or ""),
                "incumbent_program_digest": str(inc_fp.get("program_digest") or ""),
                "local_forecast_digest": local_fd,
                "template_forecast_digest": str(cand_fp["forecast_digest"]),
                "template_predictions_digest": str(cand_fp.get("predictions_digest") or ""),
                "incumbent_template_predictions_digest": str(inc_fp.get("predictions_digest") or ""),
                "template_score": cand_fp.get("score"),
                "reason": "identical_template_predictions_and_agent_shell",
            }
        return paired

    def _synthesize_zero_variance_paired_entries(
        self,
        candidates: Sequence[Mapping[str, Any]],
        entries: list[dict[str, Any]],
        incumbent_pool: Mapping[str, Sequence[dict[str, Any]]],
        zvp_map: Mapping[tuple[str, str], Mapping[str, Any]],
        snapshot: Snapshot,
    ) -> list[dict[str, Any]]:
        """Attach typed ``zvp_compute_skip`` candidate entries mirroring incumbent episodes.

        Never fabricates fake ``"zvp:..."`` ledger episode IDs, never copies ``diagnostics`` from
        ``scored_start=False`` incumbent episodes, and omits ``probes`` so candidate counterfactual
        probes are still verified on the candidate's actual ``template/`` code.
        """

        if not zvp_map:
            return entries
        cand_by_name = {str(c["name"]): c for c in candidates if isinstance(c, Mapping) and c.get("name")}
        pruned_cands = {
            str(e.get("candidate") or "")
            for e in entries
            if e.get("status") == "pruned" and e.get("candidate")
        }
        existing_cand_tasks = {
            (str(e.get("candidate") or ""), str(e.get("task") or ""))
            for e in entries
            if e.get("role") == "candidate" and usable(e)
        }
        added: list[dict[str, Any]] = []
        default_proto = self._judge_protocol()
        for (cand_name, task_id), prov in sorted(zvp_map.items()):
            if cand_name in pruned_cands or (cand_name, task_id) in existing_cand_tasks:
                continue
            cand = cand_by_name.get(cand_name)
            if cand is None:
                continue
            inc_eps = list(incumbent_pool.get(task_id) or ())
            if not inc_eps:
                continue
            for rep_idx, inc_ep in enumerate(inc_eps):
                paired_entry = build_zvp_compute_skip_entry(
                    cand_name=cand_name,
                    cand_digest=str(cand["digest"]),
                    task_id=task_id,
                    rep_idx=rep_idx,
                    incumbent_entry=inc_ep,
                    provenance=prov,
                    guidance=snapshot.guidance.get(task_id, inc_ep.get("guidance")),
                    default_score_stage=SCORED_STAGE,
                    default_judge_protocol=default_proto,
                )
                added.append(paired_entry)
        return [*entries, *added] if added else entries

    def _load_relay_stage_checkpoints(
        self,
        run_id: str,
        generation: int,
        incumbent: Harness,
        view: Mapping[str, Any],
        measurement: str,
        base_measurement: str | None = None,
    ) -> dict[int, dict[str, Any]]:
        """Load valid ledger-persisted mid-round relay stage checkpoints merged with folded ``relay_stages``."""

        allow_base = bool(
            self._model_tools_enabled()
            and base_measurement
            and not self._harness_uses_model_tools(incumbent)
        )
        records: list[Mapping[str, Any]] = []
        rounds = view.get("rounds") or ()
        if rounds:
            last_rd = rounds[-1]
            if (
                isinstance(last_rd, Mapping)
                and not isinstance(last_rd.get("generation"), bool)
                and int(last_rd.get("generation", -1)) == int(generation)
                and not last_rd.get("finished")
                and str(last_rd.get("incumbent") or "") == incumbent.digest
            ):
                for st in last_rd.get("relay_stages") or ():
                    if isinstance(st, Mapping):
                        rec_st = dict(st)
                        rec_st.setdefault("incumbent", incumbent.digest)
                        records.append(rec_st)
        if isinstance(getattr(self, "ledger_path", None), Path) and self.ledger_path.is_file():
            with contextlib.suppress(Exception), Ledger(self.ledger_path) as ledger:
                for ev in ledger.events(run_id):
                    if ev.kind == "relay_stage_finished" and isinstance(ev.body, Mapping):
                        records.append(ev.body)
        return extract_relay_stage_checkpoints(
            records,
            generation=generation,
            incumbent_digest=incumbent.digest,
            measurement=measurement,
            base_measurement=base_measurement,
            allow_base_measurement=allow_base,
        )

    def _resolve_cold_start_beam_parents(
        self,
        view: Mapping[str, Any],
        incumbent: Harness,
        *,
        run_id: str,
        beam_width: int,
    ) -> list[tuple[dict[str, Any], Harness]]:
        """Preserve beam width ``>= 2`` during cold start when distinct valid quarantined repair drafts exist.

        Returns an empty list when zero valid cold-start drafts exist (preserving single-session cold start),
        otherwise returns ``2..beam_width`` branch parents assigning distinct repair drafts (strictly
        ``quarantined=True, adoptable=False``; raw copies are blocked via ``seen`` and never enter
        ``state.frontier`` until passing formal adoption gates).
        """

        bw = max(1, int(beam_width))
        if bw < 2:
            return []
        cold_drafts = self._collect_cold_start_drafts(view, incumbent, run_id=run_id)
        if not cold_drafts:
            return []
        policy = self._gate_policy()
        selected = _select_cold_start_drafts(
            cold_drafts,
            max_drafts=bw,
            target_probe_bar=getattr(self, "_active_target_probe_bar", None),
            max_diagnostic_violation_rate=policy.max_diagnostic_violation_rate,
        )
        if not selected:
            return []

        def _draft_parent(draft: Mapping[str, Any], idx: int) -> tuple[dict[str, Any], Harness]:
            draft_id = str(draft.get("draft_id") or f"d{idx + 1}")
            base_ref = str(draft.get("base_ref") or f"draft:{draft_id}")
            dig = str(draft.get("digest") or "")
            p_harness = incumbent
            resolved_distinct = False
            if dig and dig != incumbent.digest:
                with contextlib.suppress(HarnessError):
                    cand_h = resolve(dig)
                    if cand_h is not None and cand_h.digest != incumbent.digest:
                        p_harness = cand_h
                        resolved_distinct = True
            info: dict[str, Any] = {
                "digest": p_harness.digest,
                "behavior": _safe_behavior(p_harness, p_harness.digest),
                "label": base_ref if resolved_distinct else f"seed#{draft_id}",
                "role": "cold_start_draft_repair",
                "draft_ref": base_ref,
                "draft_id": draft_id,
                "draft_blockers": list(draft.get("blockers") or ()),
                "draft_local_score": finite_float(draft.get("local_smoke_score", draft.get("local_score"))),
                "draft_outer_score": finite_float(draft.get("outer_score")),
                "draft_probe_pass_rate": finite_float(draft.get("probe_pass_rate")),
                "quarantined": True,
                "adoptable": False,
                "resolved_draft_harness": resolved_distinct,
            }
            return info, p_harness

        if len(selected) == 1:
            # 1 valid repair draft -> keep Branch 0 on clean seed exploration and Branch 1 repairing draft_0
            inc_info = {
                "digest": incumbent.digest,
                "behavior": _safe_behavior(incumbent, incumbent.digest),
                "label": "seed",
                "role": "incumbent",
            }
            return [(inc_info, incumbent), _draft_parent(selected[0], 0)]

        # >= 2 distinct valid repair drafts across domains/blockers -> assign each branch a distinct draft
        return [_draft_parent(d, i) for i, d in enumerate(selected[:bw])]

    def _resolve_beam_parents(
        self,
        frontier: Sequence[Mapping[str, Any]],
        incumbent: Harness,
    ) -> list[tuple[dict[str, Any], Harness]]:
        """Resolve up to ``config.beam_width`` distinct frontier harnesses (falling back to incumbent)."""

        resolved: list[tuple[dict[str, Any], Harness]] = []
        seen_digests: set[str] = set()
        for raw in frontier[: self.config.beam_width]:
            dig = str(raw.get("digest") or "")
            if not dig or dig in seen_digests:
                continue
            try:
                harness = incumbent if dig == incumbent.digest else resolve(dig)
            except HarnessError:
                continue
            seen_digests.add(dig)
            resolved.append((dict(raw), harness))
        if not resolved:
            resolved.append((
                {"digest": incumbent.digest, "behavior": behavior_digest(incumbent), "label": "incumbent"},
                incumbent,
            ))
        return resolved

    def _carryover_rollover_lineage_signals(
        self,
        run_id: str,
        view: Mapping[str, Any],
        incumbent: Harness,
        *,
        inc_pred_lines: int,
    ) -> tuple[int, bool]:
        """Compute ``(stagnant_rounds, monolith_growing)`` carrying over trailing stagnation and prior incumbent
        LOC across rollover ``parent_run_id`` chains when the child run has not yet adopted a new harness."""

        stagnant_b = 0
        hit_adoption = False
        monolith_growing_b = False
        found_prev_inc = False

        def _scan_view(v: Mapping[str, Any]) -> None:
            nonlocal stagnant_b, hit_adoption, monolith_growing_b, found_prev_inc
            if not hit_adoption:
                for rd_b in reversed(v.get("rounds") or ()):
                    if not isinstance(rd_b, Mapping) or not rd_b.get("finished"):
                        continue
                    if int(rd_b.get("generation") or 0) <= 0:
                        break
                    if rd_b.get("outcome") == "adopted" or rd_b.get("adopted"):
                        hit_adoption = True
                        break
                    stagnant_b += 1
            if inc_pred_lines >= 800 and not found_prev_inc:
                for rd_prev in reversed(v.get("rounds") or ()):
                    if not isinstance(rd_prev, Mapping) or not rd_prev.get("finished"):
                        continue
                    prev_inc_dig = str(rd_prev.get("incumbent") or "")
                    if prev_inc_dig and prev_inc_dig != incumbent.digest:
                        found_prev_inc = True
                        with contextlib.suppress(Exception):
                            prev_h = resolve(prev_inc_dig)
                            prev_p = getattr(prev_h, "root", None)
                            if isinstance(prev_p, Path) and (prev_p / "template" / "predictor.py").is_file():
                                prev_l = len(
                                    (prev_p / "template" / "predictor.py")
                                    .read_text(encoding="utf-8", errors="replace")
                                    .splitlines()
                                )
                                monolith_growing_b = inc_pred_lines > prev_l
                        break
                if not found_prev_inc:
                    s_dig = str((v.get("seed") or {}).get("digest") or "")
                    if s_dig and s_dig != incumbent.digest:
                        found_prev_inc = True
                        with contextlib.suppress(Exception):
                            prev_h = resolve(s_dig)
                            prev_p = getattr(prev_h, "root", None)
                            if isinstance(prev_p, Path) and (prev_p / "template" / "predictor.py").is_file():
                                prev_l = len(
                                    (prev_p / "template" / "predictor.py")
                                    .read_text(encoding="utf-8", errors="replace")
                                    .splitlines()
                                )
                                monolith_growing_b = inc_pred_lines > prev_l

        _scan_view(view)
        if hit_adoption and (inc_pred_lines < 800 or found_prev_inc):
            return stagnant_b, monolith_growing_b

        ledger_path = getattr(self, "ledger_path", None)
        if not isinstance(ledger_path, Path) or not ledger_path.is_file():
            return stagnant_b, monolith_growing_b

        seed_obj = view.get("seed") if isinstance(view.get("seed"), Mapping) else {}
        cur_parent = str(
            view.get("parent_run_id")
            or getattr(self.config, "parent_run_id", None)
            or seed_obj.get("from_run")
            or ""
        ).strip()
        if not cur_parent and bool(getattr(self.config, "use_prior_runs", False)):
            # Fallback for warm-start without explicit parent_run_id: find latest prior run whose final == seed.
            seed_dig = str(seed_obj.get("digest") or "")
            suite_id = str((view.get("suite") or {}).get("id") or getattr(self.config, "suite", "") or "").strip()
            if seed_dig:
                with contextlib.suppress(Exception), Ledger(ledger_path) as ledger:
                    for rid in reversed(ledger.runs(first="evolve_started")):
                        if rid == run_id:
                            continue
                        evs = ledger.events(rid)
                        if not evs or evs[0].kind != "evolve_started":
                            continue
                        pv = fold(evs)
                        ps_id = str((pv.get("suite") or {}).get("id") or (pv.get("config") or {}).get("suite") or "")
                        if suite_id and ps_id and ps_id != suite_id:
                            continue
                        if str(pv.get("incumbent") or "") == seed_dig:
                            cur_parent = rid
                            break

        seen: set[str] = {run_id} if run_id else set()
        with contextlib.suppress(Exception), Ledger(ledger_path) as ledger:
            for _ in range(8):
                if not cur_parent or cur_parent in seen:
                    break
                if hit_adoption and (inc_pred_lines < 800 or found_prev_inc):
                    break
                seen.add(cur_parent)
                evs = ledger.events(cur_parent)
                if not evs or evs[0].kind != "evolve_started":
                    break
                pview = fold(evs)
                _scan_view(pview)
                p_seed_obj = pview.get("seed") if isinstance(pview.get("seed"), Mapping) else {}
                cur_parent = str(pview.get("parent_run_id") or p_seed_obj.get("from_run") or "").strip()
        return stagnant_b, monolith_growing_b

    def _run_beam_branches(
        self,
        run_id: str,
        generation: int,
        incumbent: Harness,
        view: dict[str, Any],
        snapshot: Snapshot,
        resolved_parents: Sequence[tuple[dict[str, Any], Harness]],
        *,
        total_candidates: int,
        total_minutes: float,
        total_tokens: int,
        chosen_model: str,
        relay_stage: int | None = None,
        relay_note: str = "",
        extra_archived: dict[str, Harness] | None = None,
        extra_known: dict[str, str] | None = None,
        allow_discovery: bool = True,
        stage_tag: str = "",
        inherited_discovery: dict[str, Any] | None = None,
        force_template_only: bool | None = None,
        suppress_discovery: bool = False,
    ) -> list[tuple[int, dict[str, Any], Harness, dict[str, Any]]]:
        """Run independent parallel per-parent evolver branches with strict total quota == ``total_candidates``."""

        frontier_dicts = [info for info, _ in resolved_parents]
        harness_by_digest = {info["digest"]: harness for info, harness in resolved_parents}
        # Map per-branch harnesses by branch index too so multiple branches sharing incumbent.digest
        # (e.g., disk-only cold_start_draft_repair branches) preserve distinct branch metadata cleanly.
        branch_plan = allocate_beam_slots(frontier_dicts, total_candidates)
        n_branches = len(branch_plan)
        parallel = self.config.concurrency > 1 and n_branches > 1
        branch_tokens = max(1, total_tokens // max(1, n_branches))
        branch_minutes = total_minutes if parallel else round(max(8.0, total_minutes / n_branches), 1)
        branch_workers = max(1, self.config.concurrency // n_branches) if parallel else self.config.concurrency

        fast_track_active = bool(self._fast_track_note(generation, view))
        sticky_force_tpl = (
            bool(force_template_only)
            if force_template_only is not None
            else self._auto_fast_track_force_template_only(generation, view)
        )
        cov_audit: Mapping[str, Any] | None = None
        with contextlib.suppress(Exception):
            cov_audit = audit_mechanism_coverage(
                build_attribution_records(view),
                view.get("screens") or (),
            )
        inc_pred_lines_b = 0
        inc_mod_count_b = 0
        monolith_growing_b = False
        inc_root_b = getattr(incumbent, "root", None)
        if isinstance(inc_root_b, Path):
            inc_pred_p = inc_root_b / "template" / "predictor.py"
            if inc_pred_p.is_file() and not inc_pred_p.is_symlink():
                with contextlib.suppress(OSError):
                    inc_pred_lines_b = len(inc_pred_p.read_text(encoding="utf-8", errors="replace").splitlines())
            inc_mods_p = inc_root_b / "modules"
            if inc_mods_p.is_dir() and not inc_mods_p.is_symlink():
                with contextlib.suppress(Exception):
                    inc_mod_count_b = len(load_modules_isolated_from_dir(inc_mods_p)[0])
        stagnant_b, monolith_growing_b = self._carryover_rollover_lineage_signals(
            run_id,
            view,
            incumbent,
            inc_pred_lines=inc_pred_lines_b,
        )
        branch_charters = assign_beam_branch_charters(
            n_branches,
            parents=[p_info for p_info, _ in branch_plan],
            incumbent_digest=incumbent.digest,
            coverage_audit=cov_audit,
            fast_track_active=fast_track_active,
            model_tools_enabled=self._model_tools_enabled(),
            incumbent_predictor_lines=inc_pred_lines_b,
            incumbent_module_count=inc_mod_count_b,
            stagnant_rounds=stagnant_b,
            monolith_growing=monolith_growing_b,
            generation=generation,
        )
        sibling_screens_path: Path | None = None
        if n_branches > 1 and isinstance(getattr(self, "ledger_path", None), Path):
            safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(stage_tag or "")).strip("_")
            fname = (
                f"g{generation}_{safe_tag}_sibling_screens.jsonl"
                if safe_tag
                else f"g{generation}_sibling_screens.jsonl"
            )
            sibling_screens_path = self._drafts_dir(run_id) / fname
            with contextlib.suppress(OSError):
                sibling_screens_path.parent.mkdir(parents=True, exist_ok=True)

        # Partition generation standalone-training budget across parallel beam branches so one branch
        # cannot starve sibling branches while strictly respecting model_max_trains_per_gen.
        parent_mctx = self._ensure_model_context(run_id, generation=generation)
        branch_mctxs: list[ModelToolsContext | None] = [None] * n_branches
        partitioned_budget = False
        if (
            parent_mctx is not None
            and n_branches > 1
            and parent_mctx.config.model_training_enabled
        ):
            total_b = int(parent_mctx.train_budget_remaining or 0)
            if total_b >= n_branches:
                base_q, rem_q = divmod(total_b, n_branches)
                parent_mctx.consume_train_budget(total_b)
                partitioned_budget = True
                for bi in range(n_branches):
                    bq = base_q + (1 if bi < rem_q else 0)
                    branch_mctxs[bi] = parent_mctx.fork_branch_context(bq)

        def _run_one(
            idx: int, parent_info: dict[str, Any], quota: int
        ) -> tuple[int, dict[str, Any], Harness, dict[str, Any]]:
            parent_harness = harness_by_digest[parent_info["digest"]]
            parent_label = str(parent_info.get("label") or parent_harness.name)
            inc_local_score = self._incumbent_local_score(view, incumbent)
            beam_note = render_beam_brief(
                generation=generation,
                branch_index=idx,
                total_branches=n_branches,
                parent=parent_info,
                frontier=frontier_dicts,
                branch_quota=quota,
                beam_width=self.config.beam_width,
                fast_track_active=fast_track_active,
                incumbent_digest=incumbent.digest,
                incumbent_local_score=inc_local_score,
                branch_charter=branch_charters[idx] if idx < len(branch_charters) else None,
            )
            if str(parent_info.get("role") or "") == "cold_start_draft_repair" and parent_info.get("draft_ref"):
                d_ref = str(parent_info["draft_ref"])
                d_blks = ", ".join(str(b) for b in (parent_info.get("draft_blockers") or ())[:4]) or "门禁阻塞项"
                d_sc = finite_float(parent_info.get("draft_local_score"))
                d_pr = finite_float(parent_info.get("draft_probe_pass_rate"))
                d_sc_s = f"{d_sc:+.4f}" if d_sc is not None else "n/a"
                d_pr_s = f"{d_pr:.1%}" if d_pr is not None else "n/a"
                draft_focus = (
                    f"### 本分支定向冷启动草稿修复任务（`{d_ref}`，严格隔离不可直接采纳）\n"
                    f"- 本分支专责修复隔离草稿 `{d_ref}`（本地分 {d_sc_s}，探针 {d_pr_s}，阻塞：{d_blks}）。\n"
                    + (
                        f"- 请调用 `reset_candidate(name, base=\"{d_ref}\", scope=\"template\")` 载入该草稿"
                        "并定向修复其阻塞项，避免从零重写，与并行兄弟分支形成互补。\n"
                        if not parent_info.get("resolved_draft_harness")
                        else f"- 候选目录已基于 `{d_ref}` 初始化；请针对性修复其阻塞项（严禁原样提交未修复草稿），"
                        "与并行兄弟分支形成互补。\n"
                    )
                )
                beam_note = f"{beam_note.strip()}\n\n{draft_focus}"
            combined_note = f"{relay_note.strip()}\n\n{beam_note.strip()}\n" if relay_note.strip() else beam_note
            branch_archived = dict(extra_archived or {})
            branch_known = dict(extra_known or {})
            for peer_idx, (peer_info, peer_harness) in enumerate(resolved_parents):
                peer_label = str(peer_info.get("label") or f"beam{peer_idx + 1}")
                if peer_harness.digest != incumbent.digest:
                    branch_archived.setdefault(peer_label, peer_harness)
                if peer_harness.digest == parent_harness.digest:
                    continue
                peer_beh = str(peer_info.get("behavior") or behavior_digest(peer_harness))
                branch_known.setdefault(peer_beh, f"同代并行 Top-K 精英分支 {peer_label}")
            settings = EvolverSettings(
                minutes=branch_minutes,
                tokens=branch_tokens,
                model=chosen_model,
                candidates=quota,
                timeouts=self.config.timeouts,
            )
            outcome = self._run_evolver_session(
                run_id, generation, incumbent, view, snapshot,
                settings=settings,
                relay_stage=relay_stage,
                starting=parent_harness,
                starting_label=parent_label if parent_harness.digest != incumbent.digest else None,
                extra_archived=branch_archived or None,
                extra_known=branch_known or None,
                relay_note=combined_note,
                allow_discovery=(allow_discovery and idx == 0 and not suppress_discovery),
                stage_tag=f"{stage_tag}-b{idx + 1}",
                inherited_discovery=inherited_discovery,
                beam_branch=idx + 1,
                beam_parent=parent_harness.digest,
                isolated_caches=parallel,
                workers=branch_workers,
                branch_model_context=branch_mctxs[idx],
                sibling_screens_path=sibling_screens_path,
                **({"suppress_discovery": True} if suppress_discovery else {}),
                **(
                    {"force_template_only": force_template_only}
                    if force_template_only is not None
                    else ({"force_template_only": True} if sticky_force_tpl else {})
                ),
            )
            return idx, parent_info, parent_harness, outcome

        def _run_safe(
            idx: int, parent_info: dict[str, Any], quota: int
        ) -> tuple[tuple[int, dict[str, Any], Harness, dict[str, Any]] | None, BaseException | None]:
            try:
                return _run_one(idx, parent_info, quota), None
            except Cancelled:
                raise
            except Exception as error:
                return None, error

        try:
            if parallel:
                with ThreadPoolExecutor(max_workers=min(n_branches, self.config.concurrency),
                                        thread_name_prefix="beam-evolver") as pool:
                    futures = [
                        pool.submit(_run_safe, idx, p_info, quota)
                        for idx, (p_info, quota) in enumerate(branch_plan)
                    ]
                    try:
                        outcomes = [future.result() for future in futures]
                    except BaseException:
                        if getattr(self, "cancel", None) is not None:
                            self.cancel.set()
                        for future in futures:
                            future.cancel()
                        raise
            else:
                outcomes = [_run_safe(idx, p_info, quota) for idx, (p_info, quota) in enumerate(branch_plan)]
        finally:
            if partitioned_budget and parent_mctx is not None:
                unused = sum(int(bm.train_budget_remaining or 0) for bm in branch_mctxs if bm is not None)
                if unused > 0:
                    parent_mctx.refund_train_budget(unused)
        results = [item for item, err in outcomes if item is not None and err is None]
        errors = [err for _, err in outcomes if err is not None]
        if not results and errors:
            raise errors[0]
        results.sort(key=lambda item: item[0])
        return results

    @staticmethod
    def _remap_branch_warnings(
        warnings: Sequence[Any],
        *,
        raw_name: str,
        assigned: str,
        branch_num: int,
        slot_map: Mapping[str, str],
    ) -> list[str]:
        """Remap branch-local candidate slot names (including sibling pairs like ``候选 a 和 b``) cleanly."""

        if not warnings:
            return []
        needs_remap = assigned != raw_name or any(k != v for k, v in slot_map.items())
        if not needs_remap:
            return [str(w) for w in warnings]
        pair_re = re.compile(r"候选\s+([a-j])\s*(和|与)\s*([a-j])(?![A-Za-z0-9_])")
        single_re = re.compile(r"候选\s+([a-j])(?![A-Za-z0-9_])")

        def _fmt(slot: str) -> str:
            mapped = slot_map.get(slot, slot)
            if slot == raw_name:
                return f"{assigned}（分支 {branch_num}）" if assigned != raw_name else assigned
            return f"{mapped}（分支 {branch_num}）" if mapped != slot else slot

        remapped: list[str] = []
        for warn in warnings:
            text = str(warn)
            text = pair_re.sub(
                lambda m: f"候选 {_fmt(m.group(1))} {m.group(2)} {_fmt(m.group(3))}",
                text,
            )

            def _sub_single(m: re.Match[str], src: str = text) -> str:
                slot = m.group(1)
                if slot not in slot_map or src[m.end():].startswith("（分支"):
                    return m.group(0)
                return f"候选 {_fmt(slot)}"

            text = single_re.sub(_sub_single, text)
            remapped.append(text)
        return remapped

    def _collect_beam_candidates(
        self,
        run_id: str,
        generation: int,
        incumbent: Harness,
        branch_results: Sequence[tuple[int, dict[str, Any], Harness, dict[str, Any]]],
        seen: set[str],
        *,
        budget: int,
        chosen_model: str,
        relay_stage: int | None = None,
        stage_seen: set[str] | None = None,
        seen_fps: set[tuple[Any, ...]] | None = None,
        stage_seen_fps: set[tuple[Any, ...]] | None = None,
        prefer_template_only: bool = False,
        fast_track_mode: bool = False,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Deduplicate, budget-cap, local-screen (non-relay), and log candidates across parallel Top-K beam branches."""

        found: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        pending_non_relay: list[dict[str, Any]] = []
        assigned_count = 0
        active_fps = seen_fps if seen_fps is not None else set()
        ft_dedup = fast_track_mode or prefer_template_only
        for idx, parent_info, parent_harness, outcome in branch_results:
            p_label = str(parent_info.get("label") or parent_harness.name)
            dup_msg = (
                f"与在任版本、分支起点 {p_label}、同代其他分支或以往比较过的候选内容相同"
                if parent_harness.digest != incumbent.digest
                else "与在任版本、同代其他分支或以往比较过的候选内容相同"
            )
            branch_entries: list[tuple[str, dict[str, Any], dict[str, Any], bool, str | None]] = []
            slot_map: dict[str, str] = {}
            for candidate in outcome["candidates"]:
                raw_name = candidate["name"]
                body, template_only = self._candidate_record(
                    generation,
                    incumbent,
                    candidate,
                    seen,
                    duplicate_msg=dup_msg,
                    seen_fps=active_fps,
                    fast_track_mode=ft_dedup,
                    proposer_model=chosen_model,
                )
                body["beam_branch"] = idx + 1
                body["beam_parent"] = parent_harness.digest
                body["beam_parent_label"] = p_label
                if candidate["status"] == "proposed" and assigned_count < budget:
                    assigned = NAMES[assigned_count]
                    assigned_count += 1
                    candidate["name"] = assigned
                    slot_map[raw_name] = assigned
                    branch_entries.append((raw_name, candidate, body, template_only, assigned))
                else:
                    rej_name = (
                        f"r{relay_stage}b{idx + 1}{raw_name}"
                        if relay_stage is not None
                        else f"b{idx + 1}{raw_name}"
                    )
                    slot_map[raw_name] = rej_name
                    branch_entries.append((raw_name, candidate, body, template_only, None))

            for raw_name, candidate, body, template_only, assigned in branch_entries:
                if assigned is not None:
                    if assigned != raw_name or parent_harness.digest != incumbent.digest:
                        proposal_txt = str(body.get("proposal") or "")
                        if proposal_txt:
                            p_lines = proposal_txt.splitlines()
                            branch_note = f"（束分支 {idx + 1}，起点 {p_label}）"
                            for line_idx, line in enumerate(p_lines):
                                if re.match(r"^#\s*候选\s+\S+", line.strip()):
                                    if f"束分支 {idx + 1}" not in line:
                                        suffix = "（宿主生成的占位提案：评审没有写提案）" if "占位提案" in line else ""
                                        p_lines[line_idx] = f"# 候选 {assigned}{branch_note}{suffix}"
                                    break
                            body["proposal"] = "\n".join(p_lines) + ("\n" if proposal_txt.endswith("\n") else "")
                    if body.get("warnings"):
                        body["warnings"] = self._remap_branch_warnings(
                            body["warnings"],
                            raw_name=raw_name,
                            assigned=assigned,
                            branch_num=idx + 1,
                            slot_map=slot_map,
                        )
                    if relay_stage is not None:
                        r_name = f"r{relay_stage}{assigned}"
                        r_label = f"g{generation}{r_name}"
                        record = {
                            **body, "name": r_name, "local_name": assigned,
                            "label": r_label, "origin_label": r_label, "template_only": template_only,
                        }
                        found.append({**record, "harness": candidate["harness"]})
                        if stage_seen is not None and body.get("behavior"):
                            stage_seen.add(body["behavior"])
                        if stage_seen_fps is not None:
                            stage_seen_fps.update(_candidate_fp_keys(
                                record, harness=candidate.get("harness"),
                                template_only=template_only, fast_track_mode=ft_dedup,
                            ))
                    else:
                        body["name"] = assigned
                        body.setdefault("origin_label", f"g{generation}{assigned}")
                        pending_non_relay.append({
                            "name": assigned,
                            "digest": candidate["digest"],
                            "harness": candidate["harness"],
                            "template_only": template_only,
                            **({"trivial_doc_edit": True} if body.get("trivial_doc_edit") else {}),
                            **(
                                {"runtime_speedup": dict(body["runtime_speedup"])}
                                if isinstance(body.get("runtime_speedup"), Mapping)
                                else {}
                            ),
                            "beam_branch": idx + 1,
                            "beam_parent": parent_harness.digest,
                            "beam_parent_label": p_label,
                            "smoke": body.get("smoke"),
                            "_body": body,
                            "_candidate": candidate,
                            **({"base": body["base"]} if body.get("base") else {}),
                        })
                else:
                    rej_status = "budget_capped" if candidate["status"] == "proposed" else candidate["status"]
                    if relay_stage is not None:
                        rejected.append({
                            "name": f"r{relay_stage}b{idx + 1}{raw_name}",
                            "status": rej_status,
                            "problems": candidate.get("problems", []),
                        })
                    else:
                        rej_name = f"b{idx + 1}{raw_name}"
                        body["name"] = rej_name
                        candidate["name"] = rej_name
                        body["status"] = rej_status
                        candidate["status"] = rej_status
                        self._log(run_id, "candidate_rejected", body)

        if relay_stage is None and pending_non_relay:
            found.extend(self._finalize_local_candidates(
                run_id,
                pending_non_relay,
                prefer_template_only=prefer_template_only,
                keep_keys=(
                    "name", "digest", "harness", "template_only", "trivial_doc_edit", "runtime_speedup",
                    "beam_branch", "beam_parent", "beam_parent_label", "base",
                ),
            ))

        for idx, _parent_info, parent_harness, outcome in branch_results:
            self._log_evolver_finished(
                run_id, generation, outcome, relay_stage=relay_stage, model=chosen_model,
                beam_branch=idx + 1, beam_parent=parent_harness.digest,
            )
        return found, rejected

    def _finalize_local_candidates(
        self,
        run_id: str,
        pending: Sequence[dict[str, Any]],
        *,
        prefer_template_only: bool,
        keep_keys: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        """Apply local finalist pre-screening, logging proposed survivors and local_pruned rejections."""

        suite_gates = getattr(self.suite, "gates", None)
        suite_min_delta = getattr(suite_gates, "min_delta", 0.005)
        kept, pruned = select_local_finalists(
            pending,
            limit=self._local_finalist_limit(),
            total_tasks=len(self.tasks),
            prefer_template_only=prefer_template_only,
            min_delta=suite_min_delta,
        )
        found: list[dict[str, Any]] = []
        for item in kept:
            body = item["_body"]
            if len(kept) <= 1 and body.get("warnings"):
                body["warnings"] = [w for w in body["warnings"] if not _is_sibling_overlap_warning(str(w))]
            self._log(run_id, "candidate_proposed", body)
            found.append({key: item[key] for key in keep_keys if key in item})
        for item, reason in pruned:
            body = item["_body"]
            cand_obj = item["_candidate"]
            body["status"] = "local_pruned"
            body["problems"] = [*body.get("problems", []), reason]
            cand_obj["status"] = "local_pruned"
            cand_obj["problems"] = [*cand_obj.get("problems", []), reason]
            self._log(run_id, "candidate_rejected", body)
        return found

    def _propose(self, run_id: str, generation: int, incumbent: Harness, view: dict[str, Any],
                 state: State, snapshot: Snapshot) -> list[dict[str, Any]]:
        config = self.config
        chosen_model = self._evolver_model_for(generation, view=view)
        seen = state.tried | {behavior_digest(incumbent)}
        prefer_tpl = bool(self._fast_track_note(generation, view))
        boot_disc = _round_completed_discovery(view, generation, require_records=False)
        if boot_disc is None and generation == 1:
            boot_disc = _bootstrap_completed_discovery(view, require_records=True)
        seed_dig = str(((view.get("seed") or {}) if isinstance(view.get("seed"), Mapping) else {}).get("digest") or "")
        seed_only_cold = is_seed_only_frontier(state.frontier, seed_dig) and incumbent.digest == seed_dig
        propose_suppress_disc = False
        if boot_disc is None and seed_only_cold:
            prior_run_disc = _run_completed_discovery(view, require_records=False)
            if prior_run_disc is not None:
                boot_disc = prior_run_disc
                propose_suppress_disc = True
        propose_allow_disc = boot_disc is None and not propose_suppress_disc
        propose_disc_note = (
            "## 冷启动复用说明\n"
            "- 当前前沿仍停留在种子版本，且本运行已完成前序方法调研；请直接复用已继承文献与方法卡，"
            "跳过重复的全面调研，立即编码并验证核心基础模板。\n"
            if propose_suppress_disc
            else ""
        )
        if config.beam_width > 1 and config.candidates >= 2:
            resolved_parents = self._resolve_beam_parents(state.frontier, incumbent)
            if len(resolved_parents) == 1:
                if seed_only_cold:
                    cold_parents = self._resolve_cold_start_beam_parents(
                        view, incumbent, run_id=run_id, beam_width=config.beam_width
                    )
                    if len(cold_parents) >= 2:
                        resolved_parents = cold_parents
                else:
                    base_info, base_harness = resolved_parents[0]
                    base_lbl = str(base_info.get("label") or "incumbent")
                    resolved_parents.append((
                        {**base_info, "role": "incumbent_fork", "label": f"{base_lbl}#explore"},
                        base_harness,
                    ))
            if len(resolved_parents) >= 2:
                seen |= {behavior_digest(h) for _, h in resolved_parents}
                branch_results = self._run_beam_branches(
                    run_id, generation, incumbent, view, snapshot, resolved_parents,
                    total_candidates=config.candidates,
                    total_minutes=config.evolver_minutes,
                    total_tokens=config.evolver_tokens,
                    chosen_model=chosen_model,
                    relay_note=propose_disc_note,
                    allow_discovery=propose_allow_disc,
                    inherited_discovery=boot_disc,
                    suppress_discovery=propose_suppress_disc,
                )
                found, _ = self._collect_beam_candidates(
                    run_id, generation, incumbent, branch_results, seen,
                    budget=config.candidates, chosen_model=chosen_model,
                    seen_fps=set(),
                    prefer_template_only=prefer_tpl,
                    fast_track_mode=prefer_tpl,
                )
                return found

        settings = EvolverSettings(minutes=config.evolver_minutes, tokens=config.evolver_tokens,
                                   model=chosen_model, candidates=config.candidates,
                                   timeouts=config.timeouts)
        sticky_force_tpl = self._auto_fast_track_force_template_only(generation, view)
        outcome = self._run_evolver_session(
            run_id, generation, incumbent, view, snapshot, settings=settings,
            relay_note=propose_disc_note,
            allow_discovery=propose_allow_disc,
            inherited_discovery=boot_disc,
            **({"suppress_discovery": True} if propose_suppress_disc else {}),
            **({"force_template_only": True} if sticky_force_tpl else {}),
        )
        found: list[dict[str, Any]] = []
        pending: list[dict[str, Any]] = []
        seen_fps: set[tuple[Any, ...]] = set()
        for candidate in outcome["candidates"]:
            body, template_only = self._candidate_record(
                generation, incumbent, candidate, seen,
                seen_fps=seen_fps, fast_track_mode=prefer_tpl, proposer_model=chosen_model,
            )
            body.setdefault("origin_label", f"g{generation}{candidate['name']}")
            if candidate["status"] == "proposed":
                pending.append({
                    "name": candidate["name"], "digest": candidate["digest"],
                    "harness": candidate["harness"], "template_only": template_only,
                    **({"trivial_doc_edit": True} if body.get("trivial_doc_edit") else {}),
                    **(
                        {"runtime_speedup": dict(body["runtime_speedup"])}
                        if isinstance(body.get("runtime_speedup"), Mapping)
                        else {}
                    ),
                    "smoke": body.get("smoke"),
                    "_body": body, "_candidate": candidate,
                    **({"base": body["base"]} if body.get("base") else {}),
                })
            else:
                self._log(run_id, "candidate_rejected", body)
        if pending:
            found = self._finalize_local_candidates(
                run_id,
                pending,
                prefer_template_only=prefer_tpl,
                keep_keys=(
                    "name", "digest", "harness", "template_only", "trivial_doc_edit", "runtime_speedup", "base"
                ),
            )
        self._log_evolver_finished(run_id, generation, outcome, model=chosen_model)
        return found

    def _local_finalist_limit(self) -> int:
        """Bonferroni-safe finalist cap for non-relay local screening (preserves beam diversity)."""

        req = max(1, int(self.config.candidates))
        test = str(getattr(self.suite.gates, "test", "t") or "t")
        conf = float(getattr(self.suite.gates, "confidence", 0.95))
        n = len(self.tasks)
        if req <= 1 or test != "signed_rank" or n < 3 or not (0.0 < conf < 1.0):
            return req
        c_best = signed_rank_critical(n, 1.0 - conf)
        if c_best < 0:
            return req
        if c_best == 0:
            return 1
        max_k = min(req, 2) if n <= 8 else req
        target_c = 2 if c_best >= 2 else 1
        for k in range(max_k, 0, -1):
            if signed_rank_critical(n, (1.0 - conf) / k) >= target_c:
                return k
        return 1

    def _relay_finalist_limit(self) -> int:
        """Power-preserving finalist cap for intra-generation relay promotion."""

        return effective_relay_finalists(
            self.config.candidates,
            tasks=len(self.tasks),
            test=str(getattr(self.suite.gates, "test", "t") or "t"),
            confidence=float(getattr(self.suite.gates, "confidence", 0.95)),
        )

    def _plan_relay_stage(
        self,
        run_id: str,
        generation: int,
        stage: int,
        total_stages: int,
        incumbent: Harness,
        starting: Harness,
        starting_label: str,
        state: State,
        snapshot: Snapshot,
        measurement: str,
        completed_stages: Sequence[dict[str, Any]],
        extra_archived: dict[str, Harness],
        stage_seen: set[str],
        *,
        stage_cands: int,
        stage_minutes: float,
        stage_tokens: int,
        task_difficulty: dict[str, float] | None = None,
        balance_scores: Mapping[str, float] | None = None,
        stage_elites: Sequence[Mapping[str, Any]] | None = None,
        incumbent_baseline: Mapping[str, float] | None = None,
        stage_seen_fps: set[tuple[Any, ...]] | None = None,
    ) -> tuple[str, list[TaskSpec], list[dict[str, Any]]]:
        """Run one relay stage's evolver session(s), carry prior leader for cross-batch checks, and log its plan."""

        config = self.config
        stage_tasks = select_stage_tasks(
            self.tasks, generation=generation, stage=stage,
            total_stages=total_stages, batch_size=config.relay_batch,
            task_difficulty=task_difficulty,
            balance_scores=balance_scores,
        )
        live_view = self.view(run_id)
        final_limit = self._relay_finalist_limit()
        # In bounded Top-K beam mode, reserve 1 slot inside stage_cands for the carried leader on stage > 1
        # so Stage 2 total candidates never inflate above Stage 1's stage_cands budget.
        reserve_carry = 1 if (config.beam_width > 1 and stage > 1 and starting.digest != incumbent.digest
                              and stage_cands >= 2) else 0
        new_budget = max(1, stage_cands - reserve_carry)
        beam_parents = (
            self._resolve_beam_parents(stage_elites or (), incumbent)
            if config.beam_width > 1 and new_budget >= 2
            else []
        )
        seed_dig_early = str(
            ((live_view.get("seed") or {}) if isinstance(live_view.get("seed"), Mapping) else {}).get("digest") or ""
        )
        if len(beam_parents) == 1 and config.beam_width > 1 and new_budget >= 2:
            is_cold_seed = is_seed_only_frontier(state.frontier, seed_dig_early) and incumbent.digest == seed_dig_early
            if is_cold_seed:
                cold_parents = self._resolve_cold_start_beam_parents(
                    live_view, incumbent, run_id=run_id, beam_width=config.beam_width
                )
                if len(cold_parents) >= 2:
                    beam_parents = cold_parents
            else:
                base_info, base_harness = beam_parents[0]
                base_lbl = str(base_info.get("label") or "incumbent")
                beam_parents.append((
                    {**base_info, "role": "incumbent_fork", "label": f"{base_lbl}#explore"},
                    base_harness,
                ))
        relay_note = render_relay_brief(
            generation=generation, stage=stage, total_stages=total_stages,
            stage_tasks=stage_tasks, prior_stages=completed_stages,
            starting_label=starting_label, starting_digest=starting.digest,
            incumbent_digest=incumbent.digest, final_limit=final_limit,
            requested_limit=config.candidates,
            beam_mode=(len(beam_parents) >= 2),
        )
        extra_known: dict[str, str] = {}
        if starting.digest != incumbent.digest:
            strict_won = {
                str(row.get("digest") or "")
                for st in completed_stages
                for row in (st.get("ranking") or ())
                if isinstance(row, Mapping) and row.get("beats_incumbent") and row.get("digest")
            }
            stepping_start = any(
                (st.get("leader") or {}).get("stepping_stone")
                and (st.get("leader") or {}).get("digest") == starting.digest
                for st in completed_stages
            ) and starting.digest not in strict_won
            if stepping_start:
                extra_known[behavior_digest(starting)] = (
                    f"本阶段出发的暂行踏脚石 {starting_label}"
                    "（已自动纳入本阶段互补对照验证，须跨批达标才可进入终审；请在此基础上修正尾损并改进）"
                )
            else:
                extra_known[behavior_digest(starting)] = (
                    f"本阶段出发的优胜版本 {starting_label}（已自动纳入本阶段互补对照与终审池，请在此基础上进一步改进）"
                )
        for prev in completed_stages:
            for cand in prev.get("candidates") or ():
                beh = cand.get("behavior")
                if beh and beh not in extra_known:
                    extra_known[beh] = f"本代前序接力阶段候选 {cand.get('label') or cand.get('name')}"
        chosen_model = self._evolver_model_for(generation, relay_stage=stage, view=live_view)
        seed_dig = str(
            ((live_view.get("seed") or {}) if isinstance(live_view.get("seed"), Mapping) else {}).get("digest") or ""
        )
        seed_only_cold = is_seed_only_frontier(state.frontier, seed_dig) and incumbent.digest == seed_dig
        stage_suppress_discovery = False
        if stage == 1:
            inherited = _round_completed_discovery(live_view, generation, relay_stage=1, require_records=False)
            if inherited is None and generation == 1:
                inherited = _bootstrap_completed_discovery(live_view, require_records=True)
            if inherited is None and seed_only_cold:
                prior_run_disc = _run_completed_discovery(live_view, require_records=False)
                if prior_run_disc is not None:
                    inherited = prior_run_disc
                    stage_suppress_discovery = True
            stage_allow_discovery = inherited is None and not stage_suppress_discovery
        else:
            stage_allow_discovery = False
            inherited = round_discovery(live_view["rounds"][-1]) if live_view["rounds"] else None
            if inherited is None:
                inherited = _round_completed_discovery(live_view, generation, require_records=False)
            if inherited is None and generation == 1:
                inherited = _bootstrap_completed_discovery(live_view, require_records=True)
            if inherited is None and seed_only_cold:
                prior_run_disc = _run_completed_discovery(live_view, require_records=False)
                if prior_run_disc is not None:
                    inherited = prior_run_disc
                    stage_suppress_discovery = True
        if stage_suppress_discovery:
            relay_note = (
                f"{relay_note.strip()}\n\n"
                "## 冷启动复用说明\n"
                "- 当前前沿仍停留在种子版本且本运行前序轮次已完成调研；请直接复用已继承文献与草稿，"
                "跳过重复全面调研，集中构建 1–2 个稳健的高通过率基础模板。\n"
            )
        stage_found: list[dict[str, Any]] = []
        stage_rejected: list[dict[str, Any]] = []
        seen = state.tried | {behavior_digest(incumbent)} | stage_seen
        stage_ft_mode = config.template_fast_track or bool(self._fast_track_note(generation, live_view))
        seen_fps: set[tuple[Any, ...]] = set(stage_seen_fps or ())
        for prev in completed_stages:
            for prev_cand in prev.get("candidates") or ():
                if isinstance(prev_cand, Mapping):
                    prev_beh = prev_cand.get("behavior")
                    if prev_beh:
                        seen.add(str(prev_beh))
                    seen_fps.update(_candidate_fp_keys(
                        prev_cand,
                        template_only=bool(prev_cand.get("template_only")),
                        fast_track_mode=stage_ft_mode,
                    ))
        if starting.digest != incumbent.digest:
            seen.add(behavior_digest(starting))
            prior_start = next(
                (c for st in reversed(completed_stages) for c in (st.get("candidates") or ())
                 if isinstance(c, Mapping) and c.get("digest") == starting.digest),
                None,
            )
            if prior_start is not None:
                seen_fps.update(_candidate_fp_keys(
                    prior_start,
                    harness=starting,
                    template_only=bool(prior_start.get("template_only")),
                    fast_track_mode=stage_ft_mode,
                ))
        dup_msg = (
            f"与在任版本、出发版本 {starting_label} 或已比较过的候选内容相同"
            if starting.digest != incumbent.digest
            else None
        )
        if len(beam_parents) >= 2:
            seen |= {behavior_digest(h) for _, h in beam_parents}
            branch_results = self._run_beam_branches(
                run_id, generation, incumbent, live_view, snapshot, beam_parents,
                total_candidates=new_budget,
                total_minutes=stage_minutes,
                total_tokens=stage_tokens,
                chosen_model=chosen_model,
                relay_stage=stage,
                relay_note=relay_note,
                extra_archived=extra_archived,
                extra_known=extra_known,
                allow_discovery=stage_allow_discovery,
                stage_tag=f"-r{stage}",
                inherited_discovery=inherited,
                suppress_discovery=stage_suppress_discovery,
            )
            stage_found, stage_rejected = self._collect_beam_candidates(
                run_id, generation, incumbent, branch_results, seen,
                budget=new_budget, chosen_model=chosen_model,
                relay_stage=stage, stage_seen=stage_seen,
                seen_fps=seen_fps, stage_seen_fps=stage_seen_fps,
                fast_track_mode=stage_ft_mode,
            )
        else:
            settings = EvolverSettings(minutes=stage_minutes, tokens=stage_tokens,
                                       model=chosen_model, candidates=new_budget,
                                       timeouts=config.timeouts)
            sticky_force_tpl = self._auto_fast_track_force_template_only(generation, live_view)
            outcome = self._run_evolver_session(
                run_id, generation, incumbent, live_view, snapshot,
                settings=settings, relay_stage=stage, starting=starting,
                starting_label=starting_label if starting.digest != incumbent.digest else None,
                extra_archived=extra_archived, extra_known=extra_known,
                relay_note=relay_note, allow_discovery=stage_allow_discovery, stage_tag=f"-r{stage}",
                inherited_discovery=inherited,
                **({"suppress_discovery": True} if stage_suppress_discovery else {}),
                **({"force_template_only": True} if sticky_force_tpl else {}),
            )
            for candidate in outcome["candidates"]:
                body, template_only = self._candidate_record(
                    generation, incumbent, candidate, seen,
                    duplicate_msg=dup_msg,
                    seen_fps=seen_fps,
                    fast_track_mode=stage_ft_mode,
                    proposer_model=chosen_model,
                )
                if candidate["status"] == "proposed":
                    r_name = f"r{stage}{candidate['name']}"
                    r_label = f"g{generation}{r_name}"
                    record = {
                        **body, "name": r_name, "local_name": candidate["name"],
                        "label": r_label, "origin_label": r_label, "template_only": template_only,
                    }
                    stage_found.append({**record, "harness": candidate["harness"]})
                    if body.get("behavior"):
                        stage_seen.add(body["behavior"])
                    if stage_seen_fps is not None:
                        stage_seen_fps.update(_candidate_fp_keys(
                            record, harness=candidate.get("harness"),
                            template_only=template_only, fast_track_mode=stage_ft_mode,
                        ))
                else:
                    stage_rejected.append({
                        "name": f"r{stage}{candidate['name']}", "status": candidate["status"],
                        "problems": candidate.get("problems", []),
                    })
            self._log_evolver_finished(run_id, generation, outcome, relay_stage=stage, model=chosen_model)
        # Cross-batch verification: carry the prior stage's advancing leader onto stage s's complementary batch
        # so multi-stage finalist selection scores its genuine cross-batch generalization.
        if (
            stage > 1
            and stage_found
            and starting.digest != incumbent.digest
            and (config.beam_width == 1 or len(stage_found) < stage_cands)
        ):
            lead_beh = behavior_digest(starting)
            prior_cand = next(
                (c for st in reversed(completed_stages) for c in st.get("candidates") or ()
                 if c.get("digest") == starting.digest),
                {},
            )
            lead_fps = _candidate_fp_keys(
                prior_cand,
                harness=starting,
                template_only=bool(prior_cand.get("template_only")),
                fast_track_mode=stage_ft_mode,
            )
            already_present = any(
                item.get("behavior") == lead_beh
                or bool(
                    lead_fps
                    and (lead_fps & _candidate_fp_keys(
                        item,
                        harness=item.get("harness"),
                        template_only=bool(item.get("template_only")),
                        fast_track_mode=stage_ft_mode,
                    ))
                )
                for item in stage_found
            )
            if not already_present:
                stage_found.append({
                    **prior_cand,
                    "name": f"r{stage}_lead",
                    "label": starting_label,
                    "origin_label": str(prior_cand.get("origin_label") or starting_label),
                    "digest": starting.digest,
                    "behavior": lead_beh,
                    "carried_leader": True,
                    "harness": starting,
                })
        if stage_found and stage_tasks:
            stage_found, pre_relay_rejected = self._filter_pre_relay_zvp_noops(
                run_id,
                generation,
                incumbent,
                stage_found,
                live_view,
                measurement,
                tasks=stage_tasks,
            )
            if pre_relay_rejected:
                stage_rejected.extend(pre_relay_rejected)
        stage_plan_id = digest({
            "schema": "ecogym.relay-stage-plan/1",
            "run": run_id, "generation": generation, "stage": stage, "measurement": measurement,
            "tasks": [task.id for task in stage_tasks],
            "candidates": [item["digest"] for item in stage_found],
        })
        plan_cands = [{key: val for key, val in item.items() if key != "harness"} for item in stage_found]
        ft_lane_plan, agent_lane_plan, _ = self._relay_stage_lane_plan(
            generation, stage_found, completed_stages, live_view,
            stage_tasks=stage_tasks, incumbent_baseline=incumbent_baseline,
        )
        incumbent_tasks = (
            [task.id for task in stage_tasks if task.id not in incumbent_baseline]
            if (agent_lane_plan and incumbent_baseline is not None)
            else []
        )
        base_meas = self._base_measurement()
        orch_dig = self._orchestration_digest()
        self._log(run_id, "relay_stage_planned", {
            "generation": generation, "stage": stage, "total_stages": total_stages,
            "plan_id": stage_plan_id, "measurement": measurement,
            **({"base_measurement": base_meas} if base_meas is not None else {}),
            "orchestration_digest": orch_dig,
            "tasks": [task.id for task in stage_tasks],
            "incumbent_tasks": incumbent_tasks,
            "starting": {"digest": starting.digest, "label": starting_label},
            **({"split_lane": True} if (ft_lane_plan and agent_lane_plan) else {}),
            "candidates": plan_cands, "rejected": stage_rejected,
        })
        return stage_plan_id, stage_tasks, stage_found

    def _crosscheck_unverified_s1_finalists(
        self,
        run_id: str,
        generation: int,
        incumbent: Harness,
        completed_stages: Sequence[dict[str, Any]],
        finalists: Any,
        *,
        limit: int,
        view: Mapping[str, Any],
        snapshot: Snapshot | None = None,
        measurement: str | None = None,
        min_delta: float | None = None,
        task_cap: float | None = None,
        required_probe_pass_rate: float | None = None,
        max_diagnostic_violation_rate: float | None = None,
        task_groups: Mapping[str, str] | None = None,
        min_group_probe_rate: float | None = None,
        incumbent_probes: Mapping[str, Any] | None = None,
        incumbent_template_probes: Mapping[str, Any] | None = None,
        incumbent_is_naive_template: bool = False,
    ) -> list[dict[str, Any]]:
        """Run deterministic fast-track cross-check on ``final_stage`` for any unverified S1-only FT survivors
        flagged by ``select_finalists`` (via duck-typed ``crosscheck_candidates`` attribute or per-item
        ``needs_final_stage_crosscheck`` flag), dropping any FT S1 survivor that regresses on ``final_stage``
        while preserving non-FT workflow/shell/``agent_tool`` S1 finalists cleanly."""

        fin_list = [dict(it) for it in (finalists or ()) if isinstance(it, Mapping)]
        extra_xc = [
            dict(it)
            for it in (getattr(finalists, "crosscheck_candidates", ()) or ())
            if isinstance(it, Mapping)
        ]

        def _is_xc_flagged(item: Mapping[str, Any]) -> bool:
            ro = item.get("relay_origin") if isinstance(item.get("relay_origin"), Mapping) else {}
            return bool(item.get("needs_final_stage_crosscheck") or ro.get("needs_final_stage_crosscheck"))

        xc_items: list[dict[str, Any]] = []
        xc_digests: set[str] = set()
        for item in (*[it for it in fin_list if _is_xc_flagged(it)], *extra_xc):
            if not _is_fast_track_eligible_candidate(item):
                continue
            dig = str(item.get("digest") or "")
            if not dig or dig in xc_digests:
                continue
            xc_digests.add(dig)
            xc_items.append(item)
        if not xc_items:
            return fin_list[:limit]

        verified_base = [it for it in fin_list if str(it.get("digest") or "") not in xc_digests]
        valid_stages = [st for st in completed_stages if isinstance(st, Mapping) and int(st.get("stage") or 0) > 0]
        if not valid_stages:
            return verified_base[:limit]
        final_stage_rec = max(valid_stages, key=lambda st: int(st.get("stage") or 0))
        final_stage_num = int(final_stage_rec.get("stage") or 0)
        task_by_id = {task.id: task for task in (getattr(self, "tasks", ()) or ())}
        final_stage_tasks = [
            task_by_id[str(tid)]
            for tid in (final_stage_rec.get("tasks") or ())
            if str(tid) in task_by_id
        ]
        if final_stage_num <= 1 or not final_stage_tasks:
            return verified_base[:limit]

        eff_snap = snapshot or Snapshot(0, {t.id: None for t in final_stage_tasks})
        # Reuse deterministic FT incumbent entries from final_stage when complete; otherwise judge incumbent.
        existing_inc_ft: dict[str, dict[str, Any]] = {}
        for ep in final_stage_rec.get("episodes") or ():
            if (
                isinstance(ep, Mapping)
                and ep.get("role") == "incumbent"
                and ep.get("fast_track")
                and usable(ep)
            ):
                tid = str(ep.get("task") or "")
                if tid in {t.id for t in final_stage_tasks} and tid not in existing_inc_ft:
                    existing_inc_ft[tid] = dict(ep)
        have_all_inc_ft = all(t.id in existing_inc_ft for t in final_stage_tasks)

        inc_baseline_xc: dict[str, float] | None = None
        if not incumbent_is_naive_template and not have_all_inc_ft:
            with contextlib.suppress(Exception):
                inc_baseline_xc = self._incumbent_baseline(
                    dict(view), incumbent, eff_snap, generation=generation, measurement=measurement
                )

        xc_cands: list[dict[str, Any]] = []
        xc_jobs: list[tuple[Harness, str, str | None]] = (
            [] if have_all_inc_ft else [(incumbent, "incumbent", None)]
        )
        for idx, item in enumerate(xc_items):
            dig = str(item.get("digest") or "")
            h_obj = item.get("harness")
            if h_obj is None:
                try:
                    h_obj = resolve(dig)
                except HarnessError:
                    continue
            xc_name = f"xc{final_stage_num}_{idx}"
            xc_cands.append({**item, "name": xc_name, "_orig_item": item, "harness": h_obj})
            xc_jobs.append((h_obj, "candidate", xc_name))
        if not xc_cands:
            return verified_base[:limit]

        xc_plan_id = digest({
            "schema": "ecogym.relay-s1-crosscheck/1",
            "run": run_id,
            "generation": generation,
            "stage": final_stage_num,
            "tasks": [t.id for t in final_stage_tasks],
            "candidates": [str(c.get("digest") or "") for c in xc_cands],
        })
        try:
            xc_new_entries = self._fast_track_templates(
                run_id,
                generation,
                xc_jobs,
                eff_snap,
                xc_plan_id,
                tasks=final_stage_tasks,
                relay_stage=final_stage_num,
                notify=False,
            )
        except Cancelled:
            raise
        except Exception:
            return verified_base[:limit]

        xc_entries = [*(existing_inc_ft.values() if have_all_inc_ft else ()), *xc_new_entries]
        usable_xc = [e for e in xc_entries if usable(e)]
        if usable_xc and any(
            getattr(t, "probes", None) or getattr(t, "diagnostics", None) for t in final_stage_tasks
        ):
            with contextlib.suppress(Exception):
                self._prefetch_round_v2_metadata(
                    run_id, generation, xc_cands, usable_xc, incumbent_harness=incumbent
                )

        xc_task_id_set = {t.id for t in final_stage_tasks}
        # Cross-check evaluates deterministic FT candidates only, so keep deterministic FT/template
        # incumbent probes strictly ahead of stochastic agent probes (with per-task fallback).
        xc_inc_probes = dict(incumbent_probes or {})
        if isinstance(incumbent_template_probes, Mapping):
            for tid_tpl, p_tpl in incumbent_template_probes.items():
                if p_tpl is not None:
                    xc_inc_probes[str(tid_tpl)] = p_tpl
        extra_ft_ip, _ = self._incumbent_probe_summary(
            None, incumbent.digest, extra_entries=xc_entries, task_ids=xc_task_id_set
        )
        xc_inc_probes.update(extra_ft_ip)
        missing_xc_tids = xc_task_id_set - set(xc_inc_probes)
        if missing_xc_tids:
            fallback_ip, _ = self._incumbent_probe_summary(
                view, incumbent.digest, extra_entries=(), task_ids=missing_xc_tids
            )
            for tid_fb, p_fb in fallback_ip.items():
                xc_inc_probes.setdefault(tid_fb, p_fb)
        xc_ranked = rank_stage_candidates(
            xc_cands,
            xc_entries,
            final_stage_tasks,
            incumbent_baseline=inc_baseline_xc,
            min_delta=min_delta,
            task_cap=task_cap,
            required_probe_pass_rate=required_probe_pass_rate,
            max_diagnostic_violation_rate=max_diagnostic_violation_rate,
            task_groups=task_groups,
            min_group_probe_rate=min_group_probe_rate,
            incumbent_probes=xc_inc_probes or None,
            incumbent_is_naive_template=incumbent_is_naive_template,
        )
        by_xc_name = {str(c["name"]): c["_orig_item"] for c in xc_cands}
        eff_cap = max(1e-9, float(task_cap)) if (task_cap is not None and is_finite(task_cap)) else DEFAULT_TASK_CAP
        min_req_paired = max(1, math.ceil(0.75 * len(final_stage_tasks)))
        passed_xc: list[dict[str, Any]] = []
        for row in xc_ranked:
            cname = str(row.get("name") or "")
            orig_item = by_xc_name.get(cname)
            if orig_item is None:
                continue
            paired = int(row.get("paired") or 0)
            mean_d = finite_float(row.get("mean_delta"))
            hl_d = finite_float(row.get("hl_delta"))
            min_d = finite_float(row.get("min_delta"))
            feasible = bool(row.get("feasible", True))
            catastrophic = min_d is not None and (-min_d > MAJORITY_CATASTROPHIC_LOSS_CAP_MULT * eff_cap)
            if (
                paired < min_req_paired
                or mean_d is None
                or mean_d <= 0.0
                or (hl_d is not None and hl_d <= 0.0)
                or not feasible
                or catastrophic
            ):
                continue
            updated = dict(orig_item)
            updated.pop("needs_final_stage_crosscheck", None)
            ro = dict(updated.get("relay_origin") or {})
            ro.pop("needs_final_stage_crosscheck", None)
            tested_stages = sorted({*(int(s) for s in (ro.get("stages_tested") or ())), final_stage_num})
            ro["stages_tested"] = tested_stages
            ro["final_stage_crosscheck"] = {
                "stage": final_stage_num,
                "passed": True,
                "paired": paired,
                "better": int(row.get("better") or 0),
                "mean_delta": round(float(mean_d), 6),
                "hl_delta": round(float(hl_d), 6) if hl_d is not None else None,
                "min_delta": round(float(min_d), 6) if min_d is not None else None,
                "feasible": feasible,
            }
            updated["relay_origin"] = ro
            passed_xc.append(updated)
        passed_by_digest = {str(it.get("digest") or ""): it for it in passed_xc if it.get("digest")}
        merged_out: list[dict[str, Any]] = []
        emitted: set[str] = set()
        for item in fin_list:
            dig = str(item.get("digest") or "")
            if dig in xc_digests:
                upd = passed_by_digest.get(dig)
                if upd is not None and dig not in emitted:
                    merged_out.append(upd)
                    emitted.add(dig)
            else:
                if dig:
                    emitted.add(dig)
                merged_out.append(item)
        for upd in passed_xc:
            dig = str(upd.get("digest") or "")
            if dig and dig not in emitted:
                merged_out.append(upd)
                emitted.add(dig)
        return merged_out[:limit]

    def _promote_relay_finalists(
        self,
        run_id: str,
        generation: int,
        incumbent: Harness,
        completed_stages: Sequence[dict[str, Any]],
        *,
        view: Mapping[str, Any] | None = None,
        snapshot: Snapshot | None = None,
        measurement: str | None = None,
    ) -> list[dict[str, Any]]:
        """Promote top cross-stage relay finalists as official round candidates (or early-exit if all worse)."""

        gates = getattr(getattr(self, "suite", None), "gates", None)
        policy = self._gate_policy()
        live_view = (
            view
            if isinstance(view, Mapping)
            else (self.view(run_id) if getattr(self, "ledger_path", None) is not None else {})
        )
        all_stage_eps = [
            ep
            for st in completed_stages
            if isinstance(st, Mapping)
            for ep in (st.get("episodes") or ())
            if isinstance(ep, Mapping)
        ]
        fin_inc_probes, fin_inc_probe_rate = self._incumbent_probe_summary(
            live_view, incumbent.digest, extra_entries=all_stage_eps
        )
        ft_stage_inc_eps = [
            ep
            for st in completed_stages
            if isinstance(st, Mapping)
            for ep in (st.get("episodes") or ())
            if isinstance(ep, Mapping)
            and ep.get("role") == "incumbent"
            and (ep.get("fast_track") or ep.get("scored_start") or st.get("fast_track"))
        ]
        fin_inc_tpl_probes: dict[str, dict[str, Any]] = {}
        with contextlib.suppress(Exception):
            fin_inc_tpl_probes.update(self._incumbent_template_probes_map(all_stage_eps, incumbent))
        if ft_stage_inc_eps:
            ft_stage_p, _ = self._incumbent_probe_summary(
                None, incumbent.digest, extra_entries=ft_stage_inc_eps
            )
            fin_inc_tpl_probes.update(ft_stage_p)
        fin_has_probes = any(getattr(t, "probes", None) for t in getattr(self, "tasks", ())) or any(
            isinstance(ep.get("probes"), Mapping) for ep in all_stage_eps
        )
        fin_inc_is_naive = self._incumbent_is_naive_template(live_view, incumbent_digest=incumbent.digest)
        if fin_has_probes and policy.require_probes:
            if (fin_inc_probes or fin_inc_tpl_probes) and policy.min_probe_pass_rate is not None:
                # Pass protocol floor when per-task incumbent_probes are available so select_finalists /
                # gates.py calibrates every finalist strictly against its own tested task subset.
                fin_req_probe: float | None = round(float(policy.min_probe_pass_rate), 4)
            else:
                fin_req_probe = self._calibrated_target_probe_bar(
                    live_view,
                    incumbent.digest,
                    incumbent_probe_rate=fin_inc_probe_rate,
                    extra_entries=all_stage_eps,
                    mode="relay",
                    incumbent_is_naive_template=fin_inc_is_naive,
                )
        else:
            fin_req_probe = None
        fin_task_groups = self._task_groups_map()
        fin_limit = self._relay_finalist_limit()
        finalists_raw = select_finalists(
            completed_stages,
            limit=fin_limit,
            min_delta=getattr(gates, "min_delta", None),
            task_cap=getattr(gates, "task_cap", None),
            required_probe_pass_rate=fin_req_probe,
            max_diagnostic_violation_rate=policy.max_diagnostic_violation_rate,
            task_groups=fin_task_groups or None,
            min_group_probe_rate=(policy.min_group_probe_rate if fin_req_probe is not None else None),
            incumbent_probes=fin_inc_probes or None,
            incumbent_template_probes=fin_inc_tpl_probes or None,
            incumbent_is_naive_template=fin_inc_is_naive,
        )
        finalists = self._crosscheck_unverified_s1_finalists(
            run_id,
            generation,
            incumbent,
            completed_stages,
            finalists_raw,
            limit=fin_limit,
            view=live_view,
            snapshot=snapshot,
            measurement=measurement,
            min_delta=getattr(gates, "min_delta", None),
            task_cap=getattr(gates, "task_cap", None),
            required_probe_pass_rate=fin_req_probe,
            max_diagnostic_violation_rate=policy.max_diagnostic_violation_rate,
            task_groups=fin_task_groups or None,
            min_group_probe_rate=(policy.min_group_probe_rate if fin_req_probe is not None else None),
            incumbent_probes=fin_inc_probes or None,
            incumbent_template_probes=fin_inc_tpl_probes or None,
            incumbent_is_naive_template=fin_inc_is_naive,
        )
        # Preserve a surviving feasible, zero-regression fast_track relay winner alongside an agent
        # finalist when limit=1 would otherwise evict it; the companion runs ONLY on its ~20s
        # deterministic gate (fast_track_only_gate=True) without inflating stochastic agent budget.
        protected_ft_raw = list(getattr(finalists_raw, "protected_fast_track_finalists", ()) or ())
        if protected_ft_raw:
            had_primary_finalists = bool(finalists)
            existing_digs = {str(it.get("digest") or "") for it in finalists if it.get("digest")}
            for ft_comp in protected_ft_raw:
                ft_dig = str(ft_comp.get("digest") or "")
                if not ft_dig or ft_dig in existing_digs:
                    continue
                ft_checked_list = self._crosscheck_unverified_s1_finalists(
                    run_id,
                    generation,
                    incumbent,
                    completed_stages,
                    [ft_comp],
                    limit=1,
                    view=live_view,
                    snapshot=snapshot,
                    measurement=measurement,
                    min_delta=getattr(gates, "min_delta", None),
                    task_cap=getattr(gates, "task_cap", None),
                    required_probe_pass_rate=fin_req_probe,
                    max_diagnostic_violation_rate=policy.max_diagnostic_violation_rate,
                    task_groups=fin_task_groups or None,
                    min_group_probe_rate=(policy.min_group_probe_rate if fin_req_probe is not None else None),
                    incumbent_probes=fin_inc_probes or None,
                    incumbent_template_probes=fin_inc_tpl_probes or None,
                    incumbent_is_naive_template=fin_inc_is_naive,
                )
                if ft_checked_list:
                    comp_item = dict(ft_checked_list[0])
                    if had_primary_finalists:
                        comp_item["fast_track_only_gate"] = True
                    else:
                        comp_item.pop("fast_track_only_gate", None)
                    comp_item["protected_fast_track_finalist"] = True
                    finalists.append(comp_item)
                    existing_digs.add(ft_dig)
                    break
        resolved_finalists: list[tuple[str, str, dict[str, Any], Harness]] = []
        for idx, item in enumerate(finalists):
            final_name = NAMES[idx]
            origin = item["relay_origin"]
            origin_label = str(origin.get("label") or origin.get("name") or final_name)
            harness_obj = resolve(item["digest"])
            resolved_finalists.append((final_name, origin_label, item, harness_obj))

        finalist_overlap_warns = _recompute_finalist_overlap_warnings(
            incumbent,
            [(fn, ol, h_obj) for fn, ol, _, h_obj in resolved_finalists],
        )

        promoted: list[dict[str, Any]] = []
        for final_name, origin_label, item, harness_obj in resolved_finalists:
            origin = item["relay_origin"]
            local_name = str(item.get("local_name") or str(origin.get("name") or "")[-1:])
            proposal = str(item.get("proposal") or "")
            if proposal:
                lines = proposal.splitlines()
                for line_idx, line in enumerate(lines):
                    if re.match(r"^#\s*候选\s+\S+", line.strip()):
                        if f"接力晋级自 {origin_label}" not in line:
                            suffix = "（宿主生成的占位提案：评审没有写提案）" if "占位提案" in line else ""
                            lines[line_idx] = f"# 候选 {final_name}（接力晋级自 {origin_label}）{suffix}"
                        break
                proposal = "\n".join(lines) + ("\n" if proposal.endswith("\n") else "")
            rebound_warnings: list[str] = []
            for warn in item.get("warnings") or ():
                text = str(warn)
                # Drop stale relay-stage sibling-overlap / Bonferroni warnings on promotion; overlap is
                # recomputed cleanly across the actual promoted finalists set (zero warnings when len == 1).
                if _is_sibling_overlap_warning(text):
                    continue
                if local_name and "候选" in text:
                    tagged = f"候选 {final_name}（{origin_label}）"
                    text = re.sub(
                        rf"候选\s+{re.escape(local_name)}(?!（{re.escape(origin_label)}）)(?![A-Za-z0-9_])",
                        lambda _m, tag=tagged: tag,
                        text,
                    )
                rebound_warnings.append(text)
            rebound_warnings.extend(finalist_overlap_warns.get(final_name, ()))
            body = {
                "generation": generation, "name": final_name, "status": "proposed",
                "digest": item["digest"], "behavior": item.get("behavior") or behavior_digest(harness_obj),
                "parent": incumbent.digest, "base": item.get("base"),
                "summary": item.get("summary", ""), "proposal": proposal,
                "agent": item.get("agent"), "changes": item.get("changes", []), "smoke": item.get("smoke"),
                "problems": [], "warnings": rebound_warnings,
                "relay_origin": origin,
                "origin_label": str(item.get("origin_label") or origin_label),
            }
            if "artifact_digests" in item and isinstance(item["artifact_digests"], (list, tuple)):
                body["artifact_digests"] = list(item["artifact_digests"])
            else:
                h_root = getattr(harness_obj, "root", None)
                if isinstance(h_root, Path) and h_root.is_dir():
                    scan_arts = scan_harness_model_tools(h_root).get("artifact_digests")
                    if scan_arts or self._model_tools_enabled():
                        body["artifact_digests"] = list(scan_arts or [])
            if tpl_dig := (item.get("template_digest") or _safe_template_digest(harness_obj)):
                body["template_digest"] = tpl_dig
            if shell_dig := (item.get("non_template_shell_digest") or _safe_shell_digest(harness_obj)):
                body["non_template_shell_digest"] = shell_dig
            if mod_dig := (item.get("modules_digest") or _safe_modules_digest(harness_obj)):
                body["modules_digest"] = mod_dig
            if _candidate_has_module_changes(item):
                body["modules_changed"] = True
            if item.get("template_sig"):
                body["template_sig"] = list(item["template_sig"])
            if item.get("proposer_model"):
                body["proposer_model"] = item["proposer_model"]
            if item.get("method_research"):
                body["method_research"] = item["method_research"]
            if item.get("hypothesis"):
                body["hypothesis"] = item["hypothesis"]
            if item.get("beam_branch") is not None:
                body["beam_branch"] = item["beam_branch"]
            if item.get("beam_parent"):
                body["beam_parent"] = item["beam_parent"]
            if item.get("beam_parent_label"):
                body["beam_parent_label"] = item["beam_parent_label"]
            if isinstance(item.get("runtime_speedup"), Mapping):
                body["runtime_speedup"] = dict(item["runtime_speedup"])
            body["template_only"] = bool(item.get("template_only"))
            body["trivial_doc_edit"] = bool(item.get("trivial_doc_edit"))
            if item.get("fast_track_only_gate"):
                body["fast_track_only_gate"] = True
            self._log(run_id, "candidate_proposed", body)
            promoted.append({
                "name": final_name, "digest": item["digest"], "harness": harness_obj,
                "template_only": bool(item.get("template_only")), "relay_origin": origin,
                **({"trivial_doc_edit": True} if item.get("trivial_doc_edit") else {}),
                **({"fast_track_only_gate": True} if item.get("fast_track_only_gate") else {}),
                **(
                    {"runtime_speedup": dict(item["runtime_speedup"])}
                    if isinstance(item.get("runtime_speedup"), Mapping)
                    else {}
                ),
                **({k: item[k] for k in ("beam_branch", "beam_parent", "beam_parent_label", "base")
                    if item.get(k) is not None}),
            })
        return promoted

    def _filter_pre_relay_zvp_noops(
        self,
        run_id: str,
        generation: int,
        incumbent: Harness,
        candidates: Sequence[dict[str, Any]],
        view: Mapping[str, Any],
        measurement: str,
        *,
        tasks: Sequence[TaskSpec],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Reject non-speedup, zero-shell-diff, 100%-bit-identical candidates BEFORE Relay Stage runs.

        Eliminates wasted Relay agent episodes on candidates that would be guaranteed zero-variance
        no-ops (``delta == 0.0``) while strictly preserving verified ``>=2x`` runtime speedups and
        candidates with substantive non-template shell edits.
        """

        if not candidates or not tasks:
            return list(candidates), []
        bench_task_ids = [t.id for t in tasks if t.id in self.benches]
        if not bench_task_ids:
            return list(candidates), []
        zvp_map = self._identify_zero_variance_paired_tasks(
            run_id,
            generation,
            incumbent,
            candidates,
            view,
            measurement,
            tasks=tasks,
        )
        if not zvp_map:
            return list(candidates), []
        kept: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        for cand in candidates:
            c_name = str(cand.get("name") or "")
            if (
                c_name
                and not _is_verified_runtime_speedup(cand)
                and all((c_name, tid) in zvp_map for tid in bench_task_ids)
            ):
                rejected.append({
                    "name": c_name,
                    "status": "pre_relay_zvp_noop",
                    "reason": "pre_relay_zvp_noop",
                    "digest": cand.get("digest"),
                    "problems": [
                        f"pre_relay_zvp_noop: candidate `{c_name}` has zero non-template agent-shell diff, "
                        "no verified runtime speedup, and 100%-bit-identical LOCAL+SCORED template predictions "
                        f"vs incumbent across all {len(bench_task_ids)} stage task(s); rejected before Relay."
                    ],
                })
                continue
            kept.append(cand)
        return kept, rejected

    def _relay_propose(self, run_id: str, generation: int, incumbent: Harness, view: dict[str, Any],
                       state: State, snapshot: Snapshot, measurement: str) -> list[dict[str, Any]]:
        """Run ``config.relay_stages`` mini-batch screening stages and promote the best finalist(s)."""

        config = self.config
        total_stages = config.stages
        stage_cands = effective_relay_candidates(
            config.candidates, config.relay_candidates, beam_width=config.beam_width
        )
        relay_mode_b = self._model_tools_enabled()
        front_load_s1 = bool(
            total_stages >= 2
            and (config.method_research != "internal" or generation == 1 or relay_mode_b)
        )
        stage_tokens = max(1, config.evolver_tokens // max(1, total_stages))
        task_by_id = {task.id: task for task in self.tasks}
        baseline = self._incumbent_baseline(
            view, incumbent, snapshot, generation=generation, measurement=measurement
        )
        prior_inc_entries = self._incumbent_prior_entries(
            view, incumbent, snapshot, generation=generation, measurement=measurement
        )
        prior_inc_scores = {
            tid: [float(sc) for e in eps if (sc := finite_float(e.get("score"))) is not None]
            for tid, eps in prior_inc_entries.items()
            if eps
        }
        difficulty = self._task_difficulty(view, incumbent, baseline)
        balance_scores = self._gen0_balance_scores(view, baseline, prior_inc_scores)
        current_round = (self.view(run_id).get("rounds") or [{}])[-1]
        base_meas = self._base_measurement()
        orch_dig = self._orchestration_digest()
        saved_stages = {
            int(item["stage"]): item
            for item in current_round.get("relay_stages") or ()
            if self._plan_measurement_matches(
                item,
                measurement=measurement,
                harness=incumbent,
                base_measurement=base_meas,
            )
        }
        ledger_ckpts = self._load_relay_stage_checkpoints(
            run_id, generation, incumbent, self.view(run_id), measurement, base_meas
        )
        restored_ckpt = restore_relay_checkpoint_state(
            ledger_ckpts,
            total_stages=total_stages,
            default_starting_digest=incumbent.digest,
            default_starting_label="incumbent",
            default_elites=state.frontier,
            beam_width=config.beam_width,
        )
        starting, starting_label = incumbent, "incumbent"
        if restored_ckpt["starting_digest"] and restored_ckpt["starting_digest"] != incumbent.digest:
            with contextlib.suppress(HarnessError):
                starting = resolve(restored_ckpt["starting_digest"])
                starting_label = str(restored_ckpt["starting_label"] or starting.name)
        stage_elites: list[dict[str, Any]] = list(restored_ckpt["stage_elites"])
        extra_archived: dict[str, Harness] = {}
        stage_seen: set[str] = set(restored_ckpt["stage_seen"])
        stage_seen_fps: set[tuple[Any, ...]] = set(restored_ckpt["stage_seen_fps"])
        stage_ft_mode = config.template_fast_track or bool(self._fast_track_note(generation, view))
        # Merge checkpointed stage incumbent baselines & balancing maps so S2 never loses S1 incumbent runs
        if restored_ckpt["incumbent_baseline"]:
            for tid, bval in restored_ckpt["incumbent_baseline"].items():
                baseline.setdefault(tid, bval)
        if restored_ckpt["balance_scores"]:
            balance_scores = dict(restored_ckpt["balance_scores"])
        if restored_ckpt["task_difficulty"]:
            difficulty = dict(restored_ckpt["task_difficulty"])
        for lbl, dig in restored_ckpt["archived_digests"].items():
            with contextlib.suppress(HarnessError):
                h_obj = resolve(dig)
                extra_archived[lbl] = h_obj
                stage_seen.add(behavior_digest(h_obj))
        completed_stages: list[dict[str, Any]] = list(restored_ckpt["completed_stages"])
        for saved_comp in completed_stages:
            for cand in saved_comp.get("candidates") or ():
                if isinstance(cand, Mapping) and cand.get("digest"):
                    with contextlib.suppress(HarnessError):
                        h_obj = resolve(cand["digest"])
                        stage_seen_fps.update(_candidate_fp_keys(
                            cand, harness=h_obj,
                            template_only=bool(cand.get("template_only")),
                            fast_track_mode=stage_ft_mode,
                        ))
        seed_dig = str(((view.get("seed") or {}) if isinstance(view.get("seed"), Mapping) else {}).get("digest") or "")
        inc_tpl_score = self._measured_incumbent_template_score(view, incumbent)
        cold_start_naive_relay = bool(
            is_seed_only_frontier(state.frontier, seed_dig)
            and seed_dig
            and incumbent.digest == seed_dig
            and inc_tpl_score is not None
            and inc_tpl_score <= COLD_START_NAIVE_LOCAL_SCORE
        )
        has_cold_draft_beam = bool(
            cold_start_naive_relay
            and config.beam_width > 1
            and len(self._resolve_cold_start_beam_parents(
                view, incumbent, run_id=run_id, beam_width=config.beam_width
            )) >= 2
        )

        start_stage = int(restored_ckpt["next_stage"])
        for stage in range(start_stage, total_stages + 1):
            saved = saved_stages.get(stage)
            if saved and saved.get("finished"):
                completed_stages.append(saved)
                for cand in saved.get("candidates") or ():
                    if cand.get("digest"):
                        with contextlib.suppress(HarnessError):
                            h_obj = resolve(cand["digest"])
                            extra_archived[str(cand.get("label") or cand["name"])] = h_obj
                            stage_seen.add(str(cand.get("behavior") or behavior_digest(h_obj)))
                            stage_seen_fps.update(_candidate_fp_keys(
                                cand, harness=h_obj,
                                template_only=bool(cand.get("template_only")),
                                fast_track_mode=stage_ft_mode,
                            ))
                leader = saved.get("leader") or {}
                if leader.get("advanced") and leader.get("digest"):
                    with contextlib.suppress(HarnessError):
                        starting = resolve(leader["digest"])
                        starting_label = str(leader.get("label") or leader.get("name") or starting.name)
                if isinstance(saved.get("elites"), list) and saved["elites"]:
                    stage_elites = [dict(item) for item in saved["elites"][: config.beam_width]]
                continue

            if saved and saved.get("plan_id"):
                stage_plan_id = str(saved["plan_id"])
                stage_tasks = [task_by_id[tid] for tid in saved.get("tasks") or () if tid in task_by_id]
                stage_found = [{**cand, "harness": resolve(cand["digest"])} for cand in saved.get("candidates") or ()
                               if cand.get("digest")]
                for item in stage_found:
                    if not item.get("carried_leader"):
                        stage_seen.add(str(item.get("behavior") or behavior_digest(item["harness"])))
                        stage_seen_fps.update(_candidate_fp_keys(
                            item,
                            harness=item["harness"],
                            template_only=bool(item.get("template_only")),
                            fast_track_mode=stage_ft_mode,
                        ))
            else:
                stage_minutes = effective_stage_minutes(
                    config.evolver_minutes,
                    total_stages,
                    stage,
                    front_load=(front_load_s1 or cold_start_naive_relay),
                    model_tools_enabled=relay_mode_b,
                )
                eff_stage_cands = (
                    min(stage_cands, max(1, min(int(config.candidates), 2)))
                    if (
                        cold_start_naive_relay
                        and not has_cold_draft_beam
                        and starting.digest == incumbent.digest
                        and len(stage_elites) <= 1
                    )
                    else stage_cands
                )
                stage_plan_id, stage_tasks, stage_found = self._plan_relay_stage(
                    run_id, generation, stage, total_stages, incumbent, starting, starting_label,
                    state, snapshot, measurement, completed_stages, extra_archived, stage_seen,
                    stage_cands=eff_stage_cands, stage_minutes=stage_minutes, stage_tokens=stage_tokens,
                    task_difficulty=difficulty, balance_scores=balance_scores, stage_elites=stage_elites,
                    incumbent_baseline=baseline, stage_seen_fps=stage_seen_fps,
                )

            stage_live_view = self.view(run_id)
            ft_lane, agent_lane, judge_inc_fast = self._relay_stage_lane_plan(
                generation, stage_found, completed_stages, stage_live_view,
                stage_tasks=stage_tasks, incumbent_baseline=baseline,
            )
            stage_fast = bool(ft_lane) and not bool(agent_lane)
            split_lane = bool(ft_lane) and bool(agent_lane)
            stage_gates = getattr(getattr(self, "suite", None), "gates", None)
            stage_policy = self._gate_policy()
            stage_min_delta = getattr(stage_gates, "min_delta", None)
            stage_task_cap = getattr(stage_gates, "task_cap", None)
            stage_task_groups = self._task_groups_map(stage_tasks)
            stage_inc_is_naive = self._incumbent_is_naive_template(
                stage_live_view, incumbent_digest=incumbent.digest
            )
            stage_req_probe: float | None = None
            stage_max_diag = stage_policy.max_diagnostic_violation_rate
            stage_min_group_probe: float | None = None
            stage_inc_probes: dict[str, dict[str, Any]] = {}
            stage_task_id_set = {t.id for t in stage_tasks}

            def _stage_lane_probe_setup(
                lane_entries: Sequence[Mapping[str, Any]],
                *,
                _live_view: Mapping[str, Any] = stage_live_view,
                _task_id_set: set[str] = stage_task_id_set,
                _tasks: Sequence[TaskSpec] = stage_tasks,
                _policy: GatePolicy = stage_policy,
                _inc_is_naive: bool = stage_inc_is_naive,
            ) -> tuple[dict[str, dict[str, Any]], float | None, float | None]:
                inc_p, inc_p_rate = self._incumbent_probe_summary(
                    _live_view,
                    incumbent.digest,
                    extra_entries=lane_entries,
                    task_ids=_task_id_set,
                )
                has_p = any(getattr(t, "probes", None) for t in _tasks) or any(
                    isinstance(e.get("probes"), Mapping) for e in lane_entries
                )
                if has_p and _policy.require_probes:
                    if inc_p and _policy.min_probe_pass_rate is not None:
                        # Pass protocol floor from GatePolicy so rank_stage_candidates judges incumbent
                        # feasibility symmetrically and calibrates candidate non-regression on the stage subset.
                        req_p: float | None = round(float(_policy.min_probe_pass_rate), 4)
                    else:
                        req_p = self._calibrated_target_probe_bar(
                            _live_view,
                            incumbent.digest,
                            incumbent_probe_rate=inc_p_rate,
                            extra_entries=lane_entries,
                            task_ids=_task_id_set,
                            mode="relay",
                            incumbent_is_naive_template=_inc_is_naive,
                        )
                else:
                    req_p = None
                min_gp = _policy.min_group_probe_rate if req_p is not None else None
                return inc_p, req_p, min_gp

            if not stage_found:
                stage_entries: list[dict[str, Any]] = []
                ranked: list[dict[str, Any]] = []
            elif stage_fast:
                stage_jobs = ([(incumbent, "incumbent", None)] if judge_inc_fast else []) + [
                    (item["harness"], "candidate", item["name"]) for item in ft_lane
                ]
                stage_entries = self._fast_track_templates(
                    run_id, generation, stage_jobs, snapshot, stage_plan_id,
                    tasks=stage_tasks, relay_stage=stage,
                )
                _require_replies(stage_entries)
                usable_stage_entries = [e for e in stage_entries if usable(e)]
                if usable_stage_entries and any(
                    getattr(t, "probes", None) or getattr(t, "diagnostics", None) for t in stage_tasks
                ):
                    self._prefetch_round_v2_metadata(
                        run_id, generation, ft_lane, usable_stage_entries, incumbent_harness=incumbent,
                    )
                stage_inc_probes, stage_req_probe, stage_min_group_probe = _stage_lane_probe_setup(stage_entries)
                ft_inc_baseline = None if (judge_inc_fast and stage_inc_is_naive) else baseline
                ranked = rank_stage_candidates(
                    ft_lane, stage_entries, stage_tasks,
                    incumbent_baseline=ft_inc_baseline,
                    min_delta=stage_min_delta,
                    task_cap=stage_task_cap,
                    required_probe_pass_rate=stage_req_probe,
                    max_diagnostic_violation_rate=stage_max_diag,
                    task_groups=stage_task_groups or None,
                    min_group_probe_rate=stage_min_group_probe,
                    incumbent_probes=stage_inc_probes or None,
                    incumbent_is_naive_template=stage_inc_is_naive,
                )
                for row_sf in ranked:
                    row_sf["eval_lane"] = "fast_track"
            elif split_lane:
                # Split-Lane Two-Tier Relay: pure-template/predictor-module candidates run deterministic FT
                # against deterministic incumbent; substantive workflow/shell candidates run paired stochastic
                # episodes ONLY for agent_lane, preventing one workflow sibling from dragging pure templates
                # into stochastic episodes.
                ft_jobs = ([(incumbent, "incumbent", None)] if judge_inc_fast else []) + [
                    (item["harness"], "candidate", item["name"]) for item in ft_lane
                ]
                ft_entries = self._fast_track_templates(
                    run_id, generation, ft_jobs, snapshot, f"{stage_plan_id}-ft",
                    tasks=stage_tasks, relay_stage=stage,
                )
                _require_replies(ft_entries)
                usable_ft_entries = [e for e in ft_entries if usable(e)]
                if usable_ft_entries and any(
                    getattr(t, "probes", None) or getattr(t, "diagnostics", None) for t in stage_tasks
                ):
                    self._prefetch_round_v2_metadata(
                        run_id, generation, ft_lane, usable_ft_entries, incumbent_harness=incumbent,
                    )
                ft_inc_probes, ft_req_probe, ft_min_group_probe = _stage_lane_probe_setup(ft_entries)
                ft_split_baseline = None if (judge_inc_fast and stage_inc_is_naive) else baseline
                ranked_ft = rank_stage_candidates(
                    ft_lane, ft_entries, stage_tasks,
                    incumbent_baseline=ft_split_baseline,
                    min_delta=stage_min_delta,
                    task_cap=stage_task_cap,
                    required_probe_pass_rate=ft_req_probe,
                    max_diagnostic_violation_rate=stage_max_diag,
                    task_groups=stage_task_groups or None,
                    min_group_probe_rate=ft_min_group_probe,
                    incumbent_probes=ft_inc_probes or None,
                    incumbent_is_naive_template=stage_inc_is_naive,
                )
                for row_ft in ranked_ft:
                    row_ft["eval_lane"] = "fast_track"

                need_inc_tasks = [task for task in stage_tasks if task.id not in baseline]
                agent_entries = self._relay_episodes(
                    run_id, generation, stage, agent_lane, incumbent,
                    stage_tasks, need_inc_tasks, snapshot, stage_plan_id,
                )
                _require_replies(agent_entries)
                usable_agent_entries = [e for e in agent_entries if usable(e)]
                if usable_agent_entries:
                    self._prefetch_round_v2_metadata(
                        run_id, generation, agent_lane, usable_agent_entries, incumbent_harness=incumbent,
                    )
                agent_inc_probes, agent_req_probe, agent_min_group_probe = _stage_lane_probe_setup(agent_entries)
                inc_tpl_scores = self._incumbent_template_scores_by_task(stage_live_view, incumbent)
                ranked_agent = rank_stage_candidates(
                    agent_lane, agent_entries, stage_tasks,
                    incumbent_baseline=baseline,
                    incumbent_prior_scores=prior_inc_scores or None,
                    incumbent_prior_entries=prior_inc_entries or None,
                    incumbent_template_scores=inc_tpl_scores or None,
                    min_delta=stage_min_delta,
                    task_cap=stage_task_cap,
                    required_probe_pass_rate=agent_req_probe,
                    max_diagnostic_violation_rate=stage_max_diag,
                    task_groups=stage_task_groups or None,
                    min_group_probe_rate=agent_min_group_probe,
                    incumbent_probes=agent_inc_probes or None,
                    incumbent_is_naive_template=stage_inc_is_naive,
                )
                agent_by_name = {str(c.get("name") or ""): c for c in agent_lane if isinstance(c, Mapping)}
                inc_tpl_dig_stage = _safe_template_digest(incumbent)
                for row_ag in ranked_agent:
                    row_ag["eval_lane"] = "agent"
                    cand_meta_ag = agent_by_name.get(str(row_ag.get("name") or ""))
                    if cand_meta_ag is not None:
                        c_changes = cand_meta_ag.get("changes")
                        if isinstance(c_changes, Sequence) and not isinstance(c_changes, (str, bytes)):
                            row_ag["changes"] = list(c_changes)
                        c_tpl_dig = cand_meta_ag.get("template_digest") or _safe_template_digest(
                            cand_meta_ag.get("harness")
                        )
                        tpl_unch = bool(inc_tpl_dig_stage and c_tpl_dig and c_tpl_dig == inc_tpl_dig_stage)
                        if tpl_unch:
                            row_ag["template_unchanged"] = True
                        mods_chg_ag = bool(cand_meta_ag.get("modules_changed")) or any(
                            isinstance(ch, Mapping) and str(ch.get("path") or "").strip().startswith("modules/")
                            for ch in (c_changes or ())
                            if isinstance(c_changes, Sequence) and not isinstance(c_changes, (str, bytes))
                        )
                        if mods_chg_ag:
                            row_ag["modules_changed"] = True
                        if is_prose_or_memory_only_candidate(row_ag):
                            row_ag["prose_only_edit"] = True

                stage_entries = [*ft_entries, *agent_entries]
                stage_req_probe = agent_req_probe if agent_req_probe is not None else ft_req_probe
                stage_min_group_probe = (
                    agent_min_group_probe if agent_min_group_probe is not None else ft_min_group_probe
                )
                # Leave stage_inc_probes empty when every ranked row already carries its own lane-specific
                # incumbent_task_probes so pick_stage_leader/elites never overwrite FT probes with agent probes.
                combined_inc_p = {**ft_inc_probes, **agent_inc_probes}
                stage_inc_probes = (
                    {}
                    if (
                        combined_inc_p
                        and all("incumbent_task_probes" in r for r in (*ranked_ft, *ranked_agent))
                    )
                    else combined_inc_p
                )
                constraints_active = any(
                    v is not None
                    for v in (
                        ft_req_probe,
                        agent_req_probe,
                        stage_max_diag,
                        ft_min_group_probe,
                        agent_min_group_probe,
                    )
                )
                inc_voi_diffs = [
                    float(baseline[tid]) - float(inc_tpl_scores[tid])
                    for tid in baseline
                    if tid in inc_tpl_scores
                    and is_finite(baseline[tid])
                    and is_finite(inc_tpl_scores[tid])
                ]
                stage_inc_voi_offset = (
                    max(0.0, sum(inc_voi_diffs) / len(inc_voi_diffs))
                    if inc_voi_diffs
                    else 0.0
                )
                multi_slot_relay = bool(
                    int(getattr(config, "beam_width", 1) or 1) > 1
                    or effective_relay_finalists(
                        int(getattr(config, "relay_finalists", 1) or 1),
                        tasks=len(self.tasks),
                        test=self.suite.gates.test,
                        confidence=float(self.suite.gates.confidence),
                    )
                    > 1
                )
                ranked = _merge_split_lane_rankings(
                    ranked_ft,
                    ranked_agent,
                    constraints_active=constraints_active,
                    task_cap=stage_task_cap,
                    incumbent_voi_offset=stage_inc_voi_offset,
                    protected_workflow_slot=multi_slot_relay,
                )
            else:
                need_inc_tasks = [task for task in stage_tasks if task.id not in baseline]
                stage_entries = self._relay_episodes(
                    run_id, generation, stage, agent_lane, incumbent,
                    stage_tasks, need_inc_tasks, snapshot, stage_plan_id,
                )
                _require_replies(stage_entries)
                usable_stage_entries = [e for e in stage_entries if usable(e)]
                if usable_stage_entries:
                    self._prefetch_round_v2_metadata(
                        run_id, generation, agent_lane, usable_stage_entries, incumbent_harness=incumbent,
                    )
                stage_inc_probes, stage_req_probe, stage_min_group_probe = _stage_lane_probe_setup(stage_entries)
                inc_tpl_scores = self._incumbent_template_scores_by_task(stage_live_view, incumbent)
                ranked = rank_stage_candidates(
                    agent_lane, stage_entries, stage_tasks,
                    incumbent_baseline=baseline,
                    incumbent_prior_scores=prior_inc_scores or None,
                    incumbent_prior_entries=prior_inc_entries or None,
                    incumbent_template_scores=inc_tpl_scores or None,
                    min_delta=stage_min_delta,
                    task_cap=stage_task_cap,
                    required_probe_pass_rate=stage_req_probe,
                    max_diagnostic_violation_rate=stage_max_diag,
                    task_groups=stage_task_groups or None,
                    min_group_probe_rate=stage_min_group_probe,
                    incumbent_probes=stage_inc_probes or None,
                    incumbent_is_naive_template=stage_inc_is_naive,
                )
                for row_sa in ranked:
                    row_sa["eval_lane"] = "agent"

            allow_ss = stage < total_stages
            leader = pick_stage_leader(
                ranked,
                fallback_digest=starting.digest,
                fallback_label=starting_label,
                allow_stepping_stone=allow_ss,
                min_delta=stage_min_delta,
                task_cap=stage_task_cap,
                required_probe_pass_rate=stage_req_probe,
                max_diagnostic_violation_rate=stage_max_diag,
                task_groups=stage_task_groups or None,
                min_group_probe_rate=stage_min_group_probe,
                incumbent_probes=stage_inc_probes or None,
                incumbent_is_naive_template=stage_inc_is_naive,
            )
            if config.beam_width > 1:
                stage_elites = pick_stage_elites(
                    ranked,
                    k=config.beam_width,
                    beam_width=config.beam_width,
                    fallback_elites=stage_elites,
                    allow_stepping_stone=allow_ss,
                    min_delta=stage_min_delta,
                    task_cap=stage_task_cap,
                    required_probe_pass_rate=stage_req_probe,
                    max_diagnostic_violation_rate=stage_max_diag,
                    task_groups=stage_task_groups or None,
                    min_group_probe_rate=stage_min_group_probe,
                    incumbent_probes=stage_inc_probes or None,
                    incumbent_is_naive_template=stage_inc_is_naive,
                )
            for item in stage_found:
                if not item.get("carried_leader"):
                    extra_archived[str(item.get("label") or item["name"])] = item["harness"]
                    stage_seen.add(str(item.get("behavior") or behavior_digest(item["harness"])))
                    stage_seen_fps.update(_candidate_fp_keys(
                        item,
                        harness=item["harness"],
                        template_only=bool(item.get("template_only")),
                        fast_track_mode=stage_ft_mode,
                    ))
            if leader.get("advanced") and leader.get("digest"):
                starting = resolve(leader["digest"])
                starting_label = str(leader.get("label") or leader.get("name") or starting.name)
            # Fold any fresh usable incumbent episodes from this stage into baseline before checkpointing
            # (in split-lane stages, only fold non-fast-track stochastic agent incumbent episodes so raw
            # deterministic template scores never mix into the stochastic agent baseline).
            stage_inc_vals: dict[str, list[float]] = {}
            for ep in stage_entries:
                if (
                    isinstance(ep, Mapping)
                    and ep.get("role") == "incumbent"
                    and usable(ep)
                    and not (split_lane and ep.get("fast_track"))
                    and (sc := finite_float(ep.get("score"))) is not None
                ):
                    tid = str(ep.get("task") or "")
                    if tid:
                        stage_inc_vals.setdefault(tid, []).append(sc)
            for tid, vals in stage_inc_vals.items():
                if tid not in baseline and vals:
                    baseline[tid] = round(sum(vals) / len(vals), 6)
            stage_cands_clean = [{key: val for key, val in item.items() if key != "harness"} for item in stage_found]
            stage_ckpt = build_relay_stage_checkpoint(
                run_id=run_id,
                generation=generation,
                stage=stage,
                total_stages=total_stages,
                plan_id=stage_plan_id,
                incumbent_digest=incumbent.digest,
                measurement=measurement,
                base_measurement=base_meas,
                orchestration_digest=orch_dig,
                expert_until=snapshot.until,
                guidance=snapshot.guidance,
                tasks=[task.id for task in stage_tasks],
                candidates=stage_cands_clean,
                episodes=stage_entries,
                ranking=ranked,
                leader=leader,
                elites=stage_elites if config.beam_width > 1 else (),
                fast_track=bool(stage_fast),
                starting_next_digest=starting.digest,
                starting_next_label=starting_label,
                incumbent_baseline=baseline,
                stage_seen=stage_seen,
                stage_seen_fps=stage_seen_fps,
                balance_scores=balance_scores,
                task_difficulty=difficulty,
            )
            stage_mt_agg = _aggregate_entries_model_tool_seconds(stage_entries)
            stage_body = {
                "generation": generation, "stage": stage, "total_stages": total_stages,
                "plan_id": stage_plan_id, "tasks": [task.id for task in stage_tasks],
                "measurement": measurement,
                **({"base_measurement": base_meas} if base_meas is not None else {}),
                "episodes": stage_entries, "ranking": ranked, "leader": leader,
                **({"elites": stage_elites} if config.beam_width > 1 else {}),
                **({"fast_track": True} if stage_fast else {}),
                **(
                    {
                        "split_lane": True,
                        "fast_track_candidates": [str(c["name"]) for c in ft_lane],
                        "agent_candidates": [str(c["name"]) for c in agent_lane],
                    }
                    if split_lane
                    else {}
                ),
                **stage_mt_agg,
                "checkpoint": stage_ckpt,
            }
            self._log(run_id, "relay_stage_finished", stage_body)
            completed_stages.append({
                **stage_body,
                "candidates": stage_cands_clean,
                "finished": True,
            })
            # Graceful pre-preemption checkpoint drain: after committing S1/S2 checkpoint durably to SQLite,
            # yield cleanly if host deadline_unix leaves insufficient time for the next stage/final gate + reserve.
            if self.config.deadline_unix is not None:
                rem_s = float(self.config.deadline_unix) - time.time()
                reserve_s = self._holdout_verify_reserve_seconds(self.view(run_id), assume_two_arms=True)
                next_stage_est = (
                    effective_stage_minutes(
                        config.evolver_minutes,
                        total_stages,
                        stage + 1,
                        front_load=(front_load_s1 or cold_start_naive_relay),
                        model_tools_enabled=relay_mode_b,
                    ) * 60.0 + float(config.minutes) * 60.0
                    if stage < total_stages
                    else float(config.minutes) * 60.0
                )
                if rem_s < (next_stage_est + reserve_s):
                    self.stop_reason = "deadline_relay_checkpoint"
                    raise _DeadlineWindDown(
                        f"relay stage {stage}/{total_stages} checkpointed cleanly before deadline "
                        f"({rem_s:.0f}s remaining < {next_stage_est + reserve_s:.0f}s needed)",
                        generation=generation,
                        stage=stage,
                        total_stages=total_stages,
                        remaining_seconds=rem_s,
                        next_stage_est=next_stage_est,
                        reserve_seconds=reserve_s,
                    )

        return self._promote_relay_finalists(
            run_id,
            generation,
            incumbent,
            completed_stages,
            **_filter_optional_kwargs(
                self._promote_relay_finalists,
                {"view": self.view(run_id), "snapshot": snapshot, "measurement": measurement},
            ),
        )

    def _run_episode_pool(
        self,
        batch: Sequence[tuple[Harness, str, str | None, TaskSpec, int]],
        recovered: dict[tuple[str, str, str | None, str, int], dict[str, Any]],
        attempts: dict[tuple[str, str, str | None, str, int], int],
        run_id: str,
        generation: int,
        snapshot: Snapshot,
        plan_id: str,
        *,
        relay_stage: int | None = None,
        prefix: str = "episode",
        target_probe_bar: float | None = None,
    ) -> list[dict[str, Any]]:
        """Run a batch of episode specs concurrently, reusing verified recovered slots and cancelling on error."""

        pending_count = sum(
            1 for harness, role, name, task, replicate in batch
            if (harness.digest, role, name, task.id, replicate) not in recovered
        )
        stagger = self.config.concurrency > 4 and pending_count > 4

        def _launch_slot(delay: float, spec_item: tuple[Harness, str, str | None, TaskSpec, int],
                         slot_attempts: int) -> dict[str, Any]:
            if delay > 0.0 and self.cancel.wait(delay):
                raise Cancelled("the run was cancelled")
            ep_opt: dict[str, Any] = {}
            if relay_stage is not None:
                ep_opt["relay_stage"] = relay_stage
            if target_probe_bar is not None:
                ep_opt["target_probe_bar"] = target_probe_bar
            return self._episode(
                run_id, generation, *spec_item, snapshot, plan_id, slot_attempts,
                **_filter_optional_kwargs(self._episode, ep_opt),
            )

        dispatch_workers = effective_dispatch_concurrency(self.config.concurrency)
        with ThreadPoolExecutor(max_workers=dispatch_workers, thread_name_prefix=prefix) as pool:
            pending = []
            launch_idx = 0
            for spec in batch:
                harness, role, name, task, replicate = spec
                slot = (harness.digest, role, name, task.id, replicate)
                if slot in recovered:
                    future = None
                else:
                    delay = (
                        min(EPISODE_STAGGER_SECONDS * launch_idx, EPISODE_STAGGER_MAX_SECONDS)
                        if (stagger and launch_idx < self.config.concurrency)
                        else 0.0
                    )
                    launch_idx += 1
                    future = pool.submit(_launch_slot, delay, spec, attempts.get(slot, 0))
                pending.append((slot, future))
            try:
                return [recovered[slot] if future is None else future.result() for slot, future in pending]
            except BaseException:
                self.cancel.set()
                for _, future in pending:
                    if future is not None:
                        future.cancel()
                raise

    def _run_incumbent_voi_probe(
        self,
        run_id: str,
        generation: int,
        incumbent: Harness,
        view: Mapping[str, Any],
        snapshot: Snapshot,
        measurement: str,
        *,
        reason: str = "",
        min_delta: float = AUTO_FAST_TRACK_DEFAULT_MIN_DELTA,
    ) -> dict[str, Any] | None:
        """Run a lightweight incumbent-only VOI probe (1 rep across ceil(K/2)..K stratified tasks, 0 candidate
        agent episodes) against exact deterministic ``template_score``, log ``voi_reprobe_checked`` to reset
        ``ft_rounds`` / ``ft_gain`` counters cleanly, and decide whether inner-loop agents show genuine VOI."""

        for prev in reversed(view.get("voi_reprobes") or ()):
            if (
                isinstance(prev, Mapping)
                and int(prev.get("generation") or 0) == int(generation)
                and str(prev.get("incumbent") or "") == incumbent.digest
            ):
                return dict(prev)

        probe_tasks = _select_voi_probe_tasks(self.tasks, generation=generation)
        active_tasks = [t for t in probe_tasks if t.id in self.benches]
        if not active_tasks:
            return None

        probe_plan_id = digest({
            "schema": "ecogym.voi-reprobe/1",
            "run": run_id,
            "generation": int(generation),
            "incumbent": incumbent.digest,
            "tasks": [t.id for t in active_tasks],
            "measurement": measurement,
        })
        specs: list[tuple[Harness, str, str | None, TaskSpec, int]] = [
            (incumbent, "incumbent", None, task, 0) for task in active_tasks
        ]
        recovered, attempts = self._recover_episodes(run_id, generation, probe_plan_id, snapshot)
        probe_entries = self._run_episode_pool(
            specs, recovered, attempts, run_id, generation, snapshot, probe_plan_id,
            prefix=f"voi-probe-g{generation}",
        )
        usable_entries = [e for e in probe_entries if isinstance(e, Mapping) and usable(dict(e))]
        if not usable_entries:
            return None

        policy = self._gate_policy()
        if policy.require_probes and any(getattr(t, "probes", None) for t in active_tasks):
            with contextlib.suppress(Exception):
                prefetch_kw = _filter_optional_kwargs(
                    self._prefetch_round_v2_metadata,
                    {"incumbent_harness": incumbent, "include_incumbent_probes": True},
                )
                self._prefetch_round_v2_metadata(
                    run_id,
                    generation,
                    [],
                    usable_entries,
                    **prefetch_kw,
                )

        tpl_scores = self._incumbent_template_scores_by_task(view, incumbent)
        missing_tpl_tasks: list[TaskSpec] = []
        by_task_ep: dict[str, Mapping[str, Any]] = {}
        for entry in usable_entries:
            tid = str(entry.get("task") or "")
            if tid:
                by_task_ep[tid] = entry
        for task in active_tasks:
            ep = by_task_ep.get(task.id)
            if ep is None:
                continue
            if task.id not in tpl_scores:
                if ep.get("scored_start") and (sc := finite_float(ep.get("score"))) is not None:
                    tpl_scores[task.id] = float(sc)
                else:
                    missing_tpl_tasks.append(task)
        if missing_tpl_tasks:
            with contextlib.suppress(Exception):
                tpl_entries = self._fast_track_templates(
                    run_id,
                    generation,
                    [(incumbent, "incumbent", None)],
                    snapshot,
                    f"{probe_plan_id}-tpl",
                    tasks=missing_tpl_tasks,
                    notify=False,
                )
                for te in tpl_entries:
                    tid = str(te.get("task") or "")
                    if tid and usable(te) and (sc := finite_float(te.get("score"))) is not None:
                        tpl_scores[tid] = float(sc)

        overs: list[float] = []
        tpls: list[float] = []
        task_details: dict[str, dict[str, Any]] = {}
        voi_probe_map: dict[str, Mapping[str, Any] | None] = {}
        voi_task_groups: dict[str, str] = {}

        for task in active_tasks:
            ep = by_task_ep.get(task.id)
            if ep is None:
                continue
            ep_sc = finite_float(ep.get("score"))
            tpl_sc = finite_float(tpl_scores.get(task.id))
            if ep_sc is None:
                continue
            if tpl_sc is None and ep.get("scored_start"):
                tpl_sc = ep_sc
            if tpl_sc is None:
                continue
            over = float(ep_sc - tpl_sc)
            overs.append(over)
            tpls.append(float(tpl_sc))
            task_details[task.id] = {
                "episode": ep.get("episode"),
                "episode_score": round(float(ep_sc), 6),
                "template_score": round(float(tpl_sc), 6),
                "episode_over_template": round(over, 6),
                "scored_start": bool(ep.get("scored_start")),
            }
            psum = ep.get("probes") if isinstance(ep.get("probes"), Mapping) else None
            if getattr(task, "probes", None) or psum is not None:
                voi_probe_map[task.id] = psum
                g_name = str(getattr(task, "dataset", "") or "").strip()
                if g_name:
                    voi_task_groups[task.id] = g_name

        probes_healthy = True
        probe_gate_summary: dict[str, Any] | None = None
        if policy.require_probes and voi_probe_map:
            probe_verdict = evaluate_probe_gate(
                voi_probe_map,
                policy,
                task_groups=voi_task_groups or None,
            )
            probes_healthy = bool(probe_verdict.passed)
            probe_gate_summary = {
                "passed": bool(probe_verdict.passed),
                "reason": str(probe_verdict.reason or ""),
                "mode": str(probe_verdict.mode or ""),
                "candidate_pass_rate": probe_verdict.candidate_pass_rate,
                "required_pass_rate": probe_verdict.required_pass_rate,
                "active_control_pass_rate": probe_verdict.active_control_pass_rate,
                "required_active_control_pass_rate": probe_verdict.required_active_control_pass_rate,
                "probe_failures": dict(probe_verdict.probe_failures),
                "probe_errors": dict(probe_verdict.probe_errors),
            }

        n_tasks = len(overs)
        if n_tasks <= 0:
            return None
        mean_tpl = sum(tpls) / n_tasks
        mean_over = sum(overs) / n_tasks
        scored_start_count = sum(1 for e in usable_entries if bool(e.get("scored_start")))
        scored_start_rate = scored_start_count / len(usable_entries)
        near_zero = min(AUTO_FAST_TRACK_NEAR_ZERO_OVER, 0.1 * float(min_delta))
        positive_voi = bool(
            mean_over > near_zero
            and mean_over >= float(min_delta)
            and scored_start_rate < VOI_REPROBE_FAST_TRACK_KEEP
            and probes_healthy
        )
        record: dict[str, Any] = {
            "schema": "ecogym.voi-reprobe/1",
            "generation": int(generation),
            "incumbent": incumbent.digest,
            "reason": str(reason or ""),
            "tasks": [t.id for t in active_tasks],
            "episodes": [dict(e) for e in probe_entries],
            "n_tasks": n_tasks,
            "n_episodes": len(usable_entries),
            "mean_tpl": round(mean_tpl, 6),
            "mean_over": round(mean_over, 6),
            "scored_start_count": scored_start_count,
            "scored_start_rate": round(scored_start_rate, 4),
            "min_delta": round(float(min_delta), 6),
            "near_zero": round(near_zero, 6),
            "probes_healthy": probes_healthy,
            **({"probe_gate": probe_gate_summary} if probe_gate_summary is not None else {}),
            "positive_voi": positive_voi,
            "decision": "full_agent" if positive_voi else "fast_track",
            "task_details": task_details,
        }
        self._log(run_id, "voi_reprobe_checked", record)
        return record

    def _relay_episodes(
        self,
        run_id: str,
        generation: int,
        stage: int,
        stage_candidates: Sequence[dict[str, Any]],
        incumbent: Harness,
        stage_tasks: Sequence[TaskSpec],
        need_inc_tasks: Sequence[TaskSpec],
        snapshot: Snapshot,
        plan_id: str,
    ) -> list[dict[str, Any]]:
        """Run 1 replicate per task for a relay stage's candidates (plus incumbent on tasks lacking a baseline)."""

        need_inc_ids = {task.id for task in need_inc_tasks}
        specs: list[tuple[Harness, str, str | None, TaskSpec, int]] = []
        for task in stage_tasks:
            if task.id in need_inc_ids:
                specs.append((incumbent, "incumbent", None, task, 0))
            for item in stage_candidates:
                specs.append((item["harness"], "candidate", str(item["name"]), task, 0))
        recovered, attempts = self._recover_episodes(run_id, generation, plan_id, snapshot)
        entries = self._run_episode_pool(
            specs, recovered, attempts, run_id, generation, snapshot, plan_id,
            relay_stage=stage, prefix=f"relay-s{stage}",
        )
        # Missing incumbent slot recovery: if a single incumbent task episode ended unusable (e.g. crashed/
        # infra_failed/missing) while candidates on the stage received model replies, retry the missing
        # incumbent slot(s) within the retry budget before scoring so paired coverage is preserved.
        max_slot_retries = max(0, int(getattr(self.config, "retries", 0) or 0))
        if (
            need_inc_tasks
            and max_slot_retries > 0
            and not self.cancel.is_set()
            and any(e.get("status") not in ("infra_failed", "error") for e in entries)
        ):
            for _retry_round in range(max_slot_retries):
                if self.cancel.is_set():
                    break
                usable_inc_tasks = {
                    str(e.get("task") or "")
                    for e in entries
                    if e.get("role") == "incumbent" and usable(e)
                }
                missing_inc_tasks = [t for t in need_inc_tasks if t.id not in usable_inc_tasks]
                if not missing_inc_tasks:
                    break
                retry_specs: list[tuple[Harness, str, str | None, TaskSpec, int]] = []
                retry_attempts = dict(attempts)
                for task in missing_inc_tasks:
                    slot = (incumbent.digest, "incumbent", None, task.id, 0)
                    prev_att = max(
                        (
                            int(e.get("attempt") or 0) + 1
                            for e in entries
                            if e.get("role") == "incumbent" and e.get("task") == task.id
                        ),
                        default=retry_attempts.get(slot, 0),
                    )
                    retry_attempts[slot] = max(retry_attempts.get(slot, 0), prev_att)
                    retry_specs.append((incumbent, "incumbent", None, task, 0))
                retry_entries = self._run_episode_pool(
                    retry_specs, {}, retry_attempts, run_id, generation, snapshot, plan_id,
                    relay_stage=stage, prefix=f"relay-s{stage}-inc-retry",
                )
                by_task_retry = {str(e.get("task") or ""): e for e in retry_entries}
                attempts.update({
                    (incumbent.digest, "incumbent", None, tid, 0): int(e.get("attempt") or 0) + 1
                    for tid, e in by_task_retry.items()
                })
                updated: list[dict[str, Any]] = []
                replaced_tasks: set[str] = set()
                for e in entries:
                    tid = str(e.get("task") or "")
                    if e.get("role") == "incumbent" and tid in by_task_retry and not usable(e):
                        updated.append(by_task_retry[tid])
                        replaced_tasks.add(tid)
                    else:
                        updated.append(e)
                for tid, re_entry in by_task_retry.items():
                    if tid not in replaced_tasks:
                        updated.append(re_entry)
                entries = updated
        return entries

    def _recover_episodes(self, run_id: str, generation: int, plan_id: str, snapshot: Snapshot
                          ) -> tuple[dict, dict]:
        """Find verified completed slots and the next attempt numbers from the episode events."""

        with Ledger(self.ledger_path) as ledger:
            events = ledger.evolution_episode_events(
                (run_id,), generation=generation, kinds=("episode_started", "episode_scored", "episode_finished"))
        by_episode: dict[str, list] = {}
        for event in events:
            by_episode.setdefault(event.run_id, []).append(event)
        by_slot: dict[tuple[Any, ...], list[tuple[int, int, list]]] = {}
        attempts: dict[tuple[Any, ...], int] = {}
        for order_idx, history in enumerate(by_episode.values()):
            started = history[0].body
            context = started.get("context") or {}
            if context.get("round_plan") != plan_id:
                continue
            task = started["task_id"]
            attempt_num = int(context.get("attempt") or 0)
            key_entry = {
                "task": task, "harness": started["harness"]["digest"], "role": context["role"],
                "candidate": context.get("candidate"), "replicate": context["replicate"],
                **({"relay_stage": context["relay_stage"]} if context.get("relay_stage") is not None else {}),
            }
            slot = _slot(key_entry)
            attempts[slot] = max(attempts.get(slot, 0), attempt_num + 1)
            by_slot.setdefault(slot, []).append((attempt_num, order_idx, history))

        recovered: dict[tuple[Any, ...], dict[str, Any]] = {}
        for slot, slot_histories in by_slot.items():
            # Inspect ONLY the latest attempt per slot so a discarded earlier attempt (e.g., a degenerate
            # attempt 0 retried as attempt 1) can never be resurrected on resume.
            slot_histories.sort(key=lambda item: (item[0], item[1]))
            prior_scored = 0
            for _, _, prev_hist in slot_histories[:-1]:
                if fold_episode(prev_hist).get("status") in SCORED_STATUSES:
                    prior_scored += 1
            attempt_num, _, latest_history = slot_histories[-1]
            started = latest_history[0].body
            context = started.get("context") or {}
            task = started["task_id"]
            record = fold_episode(latest_history)
            finished, scored = record.get("finished") or {}, record.get("scored") or {}
            artifact_dir = (finished.get("trajectory") or {}).get("dir")
            if (record["status"] not in SCORED_STATUSES or not artifact_dir or not scored.get("predictions")
                    or not scored.get("predictions_digest")):
                continue
            rec_minutes = finite_float(started.get("minutes"))
            rec_budget = (
                rec_minutes * 60.0
                if (rec_minutes is not None and rec_minutes > 0)
                else self.config.minutes * 60.0
            )
            rec_start_local = _extract_start_local_score(finished, started=started)
            rec_outcome = classify_episode_outcome(
                finished,
                scored=scored if isinstance(scored, Mapping) else None,
                budget_seconds=rec_budget,
            )
            max_rec_deg_reruns = (
                min(2, max(1, int(self.config.retries)))
                if rec_outcome.provider_starved
                else 1
            )
            if (
                prior_scored < max_rec_deg_reruns
                and self.config.retries > 0
                and _should_retry_degenerate_episode(
                    finished,
                    scored,
                    budget_seconds=rec_budget,
                    score=scored.get("score"),
                    start_local_score=rec_start_local,
                )
            ):
                continue
            rec_dev, rec_devs = _extract_model_tool_device_fields(finished, scored)
            rec_mt_secs = _extract_episode_model_tool_seconds(finished, scored)
            entry = {
                "task": task, "harness": started["harness"]["digest"], "role": context["role"],
                "candidate": context.get("candidate"), "replicate": context["replicate"],
                "guidance": snapshot.guidance[task], "attempt": attempt_num,
                **({"relay_stage": context["relay_stage"]} if context.get("relay_stage") is not None else {}),
                "episode": record["episode"], "status": record["status"], "score": scored["score"],
                "predictions": str(Path(artifact_dir) / scored["predictions"]),
                "predictions_digest": scored["predictions_digest"], "tokens": finished.get("tokens"),
                "metered_tokens": finished.get("metered_tokens"), "seconds": finished.get("seconds"),
                **rec_mt_secs,
                **_episode_health_fields(finished, budget_seconds=rec_budget, scored=scored, started=started),
                **_scored_program(scored),
                **({"model_tool_device_used": rec_dev} if rec_dev else {}),
                **({"model_tool_devices_used": rec_devs} if rec_devs else {}),
                **(
                    {"module_telemetry": dict(finished["module_telemetry"])}
                    if isinstance(finished.get("module_telemetry"), Mapping)
                    else {}
                ),
                "score_limits_match": started.get("limits") == asdict(self.config.limits),
            }
            if not usable(entry):
                continue
            try:
                self._evaluation(entry)
            except (OSError, ValueError, KeyError):
                continue
            recovered[slot] = entry
        return recovered, attempts

    def _prunable_candidates(
        self,
        wave1: Sequence[dict[str, Any]],
        jobs: Sequence[tuple[Harness, str, str | None]],
        *,
        incumbent_pool: Mapping[str, Sequence[dict[str, Any]]] | None = None,
        zero_variance_paired_tasks: Collection[tuple[str, str]] = (),
    ) -> set[str]:
        """Candidates clearly dominated after replicate 0 (worse on >50% of tasks and mean delta below an
        SE-aware negative margin against the pool-consistent incumbent baseline)."""

        if len(self.tasks) < 3:
            return set()
        zvp_set = set(zero_variance_paired_tasks)
        inc_by_task: dict[str, list[float]] = {}
        if incumbent_pool is not None:
            for task_id, pool_entries in incumbent_pool.items():
                for entry in pool_entries:
                    if usable(entry) and (score := finite_float(entry.get("score"))) is not None:
                        inc_by_task.setdefault(str(task_id), []).append(score)
        else:
            for entry in wave1:
                if (
                    entry.get("role") == "incumbent"
                    and usable(entry)
                    and (score := finite_float(entry.get("score"))) is not None
                ):
                    inc_by_task.setdefault(entry["task"], []).append(score)
        incumbent_scores = {task_id: sum(vals) / len(vals) for task_id, vals in inc_by_task.items() if vals}
        if len(incumbent_scores) < len(self.tasks):
            return set()
        min_inc_reps = min(len(inc_by_task[task.id]) for task in self.tasks if task.id in inc_by_task)
        # Be extra conservative against single-replicate unpooled incumbent refresh noise (N=1)
        se_mult = 1.5 if min_inc_reps < 2 else 1.0
        pruned: set[str] = set()
        min_delta = float(getattr(self.suite.gates, "min_delta", 0.005))
        for _, role, name in jobs:
            if role != "candidate" or not name:
                continue
            deltas: list[float] = []
            seen_tasks: set[str] = set()
            for entry in wave1:
                if (entry.get("role") == "candidate" and entry.get("candidate") == name and usable(entry)
                        and entry["task"] in incumbent_scores
                        and (score := finite_float(entry.get("score"))) is not None):
                    deltas.append(score - incumbent_scores[entry["task"]])
                    seen_tasks.add(str(entry["task"]))
            for task in self.tasks:
                if task.id not in seen_tasks and (name, task.id) in zvp_set and task.id in incumbent_scores:
                    deltas.append(0.0)
                    seen_tasks.add(task.id)
            if len(deltas) == len(self.tasks):
                mean_d = sum(deltas) / len(deltas)
                var_d = sum((d - mean_d) ** 2 for d in deltas) / (len(deltas) - 1)
                se_d = math.sqrt(max(0.0, var_d) / len(deltas))
                worse = sum(1 for d in deltas if d < 0.0)
                if worse > len(deltas) / 2.0 and mean_d < -max(min_delta, se_mult * se_d):
                    pruned.add(name)
        return pruned

    def _fast_track_templates(
        self,
        run_id: str,
        generation: int,
        jobs: list[tuple[Harness, str, str | None]],
        snapshot: Snapshot,
        plan_id: str,
        *,
        tasks: Sequence[TaskSpec] | None = None,
        relay_stage: int | None = None,
        bootstrap_step: int | None = None,
        notify: bool = True,
    ) -> list[dict[str, Any]]:
        """Deterministically evaluate pure template-only rounds on SCORED_STAGE without running LLM agent episodes."""

        runtime = discover_runtime()
        tag = run_id.partition(":")[2] or run_id
        stage_part = f"-r{relay_stage}" if relay_stage is not None else ""
        gen_part = f"boot{bootstrap_step}" if bootstrap_step is not None else f"g{generation}{stage_part}"
        out_dir = ecogym_home() / "trajectories" / f"fast-{tag}-{gen_part}-{plan_id[:8]}"
        out_dir.mkdir(parents=True, exist_ok=True)
        chosen_tasks = list(tasks) if tasks is not None else self.tasks
        work_items = [(harness, role, name, task) for task in chosen_tasks for harness, role, name in jobs]
        model_context = self._ensure_model_context(run_id, generation=generation)
        expected_protocol = self._judge_protocol()
        ft_cache_lock = getattr(self, "_cache_lock", None)
        with ft_cache_lock if ft_cache_lock is not None else contextlib.nullcontext():
            scored_cache = getattr(self, "_scored_probe_cache", None) or {}
            ft_probe_cache: dict[tuple[str, str], dict[str, Any]] = {
                k: dict(v) for k, v in scored_cache.items()
            }
        ft_probe_lock = threading.Lock()

        def run_one(item: tuple[Harness, str, str | None, TaskSpec]) -> dict[str, Any]:
            if getattr(self, "cancel", None) is not None and self.cancel.is_set():
                raise Cancelled("the run was cancelled")
            harness, role, name, task = item
            label = "incumbent" if role == "incumbent" else str(name)
            ep_id = f"fast:{tag}-{gen_part}-{label}-{digest([task.id, harness.digest])[:8]}"
            entry: dict[str, Any] = {
                "episode": ep_id, "task": task.id, "harness": harness.digest, "role": role,
                "candidate": name, "replicate": 0, "guidance": snapshot.guidance[task.id],
                "attempt": 0, "tokens": 0, "metered_tokens": 0, "fast_track": True,
                **({"relay_stage": relay_stage} if relay_stage is not None else {}),
                **({"bootstrap_step": bootstrap_step} if bootstrap_step is not None else {}),
            }
            bench = self.benches[task.id]
            diag_sum: dict[str, Any] | None = None
            probe_sum: dict[str, Any] | None = None
            ft_mod_telem: dict[str, Any] | None = None
            with tempfile.TemporaryDirectory(prefix="fast-template-", dir=scratch_root()) as tmp:
                program_dir = Path(tmp) / "template"
                program_dir.mkdir()
                try:
                    mod_dir = harness.root / "modules"
                    harness_modules_dir = mod_dir if (mod_dir.is_dir() and not mod_dir.is_symlink()) else None
                    prog_digest = snapshot_program(
                        harness.root / "template",
                        program_dir,
                        harness_modules_dir=harness_modules_dir,
                    )
                    if harness_modules_dir is not None:
                        h_mods = getattr(harness, "modules", ())
                        if h_mods:
                            mod_ids = [m.id for m in h_mods]
                            ft_mod_telem = {
                                "calls": {},
                                "errors": {},
                                "available": mod_ids,
                                "predictor_modules_used": scan_predictor_module_usage(program_dir, mod_ids),
                                "fast_track": True,
                            }
                    def _scored_judge(*j_args: Any, **j_kwargs: Any) -> tuple[dict[str, Any], Any]:
                        return _call_judge_program(
                            judge_program, *j_args, check_runtime_diagnostics=False, **j_kwargs
                        )

                    judge_kwargs: dict[str, Any] = {
                        "limits": self.config.limits,
                        "cancel": self.cancel,
                        "judge": _scored_judge,
                    }
                    if model_context is not None:
                        judge_kwargs["model_context"] = model_context
                    report, evaluation = judge_steady(
                        bench, program_dir, SCORED_STAGE, runtime, **judge_kwargs,
                    )
                    gates_obj = getattr(getattr(self, "suite", None), "gates", None)
                    req_probes = bool(getattr(gates_obj, "require_probes", False))
                    min_probe_rate = getattr(gates_obj, "min_probe_pass_rate", None)
                    req_diags = getattr(gates_obj, "max_diagnostic_violation_rate", None) is not None
                    want_role_probes = (
                        role == "candidate"
                        or (role == "incumbent" and min_probe_rate is not None)
                    )
                    if report.get("status") == "ok":
                        diag_sum = evaluate_program_diagnostics(bench, evaluation)
                        if want_role_probes and req_probes and getattr(bench.task, "probes", None):
                            cache_key = (task.id, prog_digest)
                            with ft_probe_lock:
                                cached_ft_probe = ft_probe_cache.get(cache_key)
                            if cached_ft_probe is not None:
                                probe_sum = dict(cached_ft_probe)
                            else:
                                try:
                                    probe_sum = run_program_counterfactual_probes(
                                        bench,
                                        program_dir,
                                        SCORED_STAGE,
                                        runtime,
                                        limits=self.config.limits,
                                        base_evaluation=evaluation,
                                        sample_size=32,
                                        cancel=self.cancel,
                                        model_context=model_context,
                                    )
                                except Cancelled:
                                    raise
                                except SandboxUnavailable:
                                    probe_sum = (
                                        None
                                        if role == "incumbent"
                                        else probe_failure_summary(bench, "probe_sandbox_unavailable")
                                    )
                                except Exception as exc:
                                    probe_sum = (
                                        None
                                        if role == "incumbent"
                                        else probe_failure_summary(bench, f"probe_error_{type(exc).__name__}")
                                    )
                                if probe_sum is None and role == "candidate":
                                    probe_sum = probe_failure_summary(bench, "probe_missing_result")
                                if probe_sum is not None:
                                    with ft_probe_lock:
                                        ft_probe_cache[cache_key] = dict(probe_sum)
                                    self._cache_scored_probe(task.id, prog_digest, probe_sum)
                    elif role == "candidate":
                        if req_probes and getattr(bench.task, "probes", None):
                            probe_sum = probe_failure_summary(bench, f"probe_score_{report.get('status')}")
                        if req_diags and getattr(bench.task, "diagnostics", None):
                            diag_sum = {
                                "count": len(bench.task.diagnostics),
                                "passed": False,
                                "violation_rate": None,
                                "diagnostic_status": "error",
                                "error": f"diagnostic_score_{report.get('status')}",
                            }
                except Cancelled:
                    raise
                except (OSError, ToolError, ValueError, RuntimeError) as error:
                    entry.update({"status": "error", "error": f"{type(error).__name__}: {error}"[:1000],
                                  "seconds": 0.0})
                    return entry
            pred_path = out_dir / f"{label}-{task.id.replace(':', '_').replace('/', '_')}.npz"
            save_predictions(pred_path, bench, evaluation)
            pred_digest = file_digest(pred_path)
            ft_step = str(getattr(getattr(bench, "frame", None), "step", "") or "").strip()
            ft_model_telemetry = _extract_fast_track_model_telemetry(
                report, model_context_active=(model_context is not None),
            )
            entry.update({
                "status": "finished",
                "score": report["score"],
                "predictions": str(pred_path),
                "predictions_digest": pred_digest,
                "program_digest": prog_digest,
                "scored_start": True,
                "score_stage": SCORED_STAGE,
                "judge_protocol": expected_protocol,
                "score_status": report["status"],
                "score_rejudged": "rejudged" in report,
                "score_limits_match": True,
                "seconds": report["seconds"],
                **ft_model_telemetry,
                **({"step": ft_step} if ft_step else {}),
                "horizons": {
                    str(h): round(float(val), 4)
                    for h, val in report_horizon_scores(report).items()
                    if is_finite(val)
                },
                "cells": [
                    {"cell": str(cell["cell"]), "skill": round(float(cell["skill"]), 4)}
                    for cell in (report.get("cells") or ())
                    if isinstance(cell, Mapping) and cell.get("cell") and is_finite(cell.get("skill"))
                ],
                **({"diagnostics": diag_sum} if diag_sum is not None else {}),
                **({"probes": probe_sum} if probe_sum is not None else {}),
                **({"module_telemetry": ft_mod_telem} if ft_mod_telem is not None else {}),
            })
            self._evaluations[ep_id] = evaluation
            if notify:
                self._notify("episode", entry)
            return entry

        with ThreadPoolExecutor(max_workers=min(self.config.concurrency, max(1, len(work_items))),
                                thread_name_prefix="fast-track") as pool:
            futures = [pool.submit(run_one, item) for item in work_items]
            try:
                return [future.result() for future in futures]
            except BaseException:
                if getattr(self, "cancel", None) is not None:
                    self.cancel.set()
                for future in futures:
                    future.cancel()
                raise

    def _relay_stage_fast_track(
        self,
        generation: int,
        stage_found: Sequence[Mapping[str, Any]],
        completed_stages: Sequence[Mapping[str, Any]],
        view: Mapping[str, Any],
        *,
        stage_tasks: Sequence[TaskSpec],
        incumbent_baseline: Mapping[str, float] | None = None,
    ) -> tuple[bool, bool]:
        """Return ``(use_fast_track, include_incumbent_template)`` for one relay screening stage.

        Honors both explicit ``template_fast_track`` and ``auto_fast_track`` when all stage candidates are
        ``template_only`` and template retention is high (either globally via ``_recent_template_keep_rate`` or
        across earlier relay stages' template-modifying candidates in the same generation). When ``incumbent``
        itself is still agent-dependent (e.g. ``seed`` in beam mode, where its raw template scores 0.0 while its
        agent baseline is positive), omits judging ``incumbent``'s raw template so candidates are compared fairly
        and conservatively against the agent-derived ``incumbent_baseline``.
        """

        if not (generation > 0 and _fast_track_eligible_candidates(stage_found)):
            return False, False
        if self.config.template_fast_track:
            return True, True
        if not self.config.auto_fast_track:
            return False, False
        if self._auto_fast_track_state(view)[0]:
            return True, True
        inc_digest = str(view.get("incumbent") or "").strip()
        inc_tpl_score = (
            self._measured_incumbent_template_score(view, inc_digest)
            if inc_digest
            else None
        )
        non_naive_tpl = inc_tpl_score is not None and inc_tpl_score > WEAK_START_THRESHOLD
        has_full_baseline = bool(
            incumbent_baseline is not None
            and stage_tasks
            and all(is_finite(incumbent_baseline.get(task.id)) for task in stage_tasks)
        )
        # V40 RC-P0-3: Enforce strict evaluation-scale parity in Two-Tier Relay Screening.
        # Pure-template (and predictor-only module / trivial-doc) candidates ALWAYS screen against
        # incumbent's raw template on the template scale (including naive incumbents with tpl <= 0.05,
        # never comparing raw templates against Gen-0's agent-episode baseline!), advancing top feasible
        # templates into the full stochastic Final Round where they compete apples-to-apples vs agent
        # episodes. Substantive non-template workflow edits are rejected above and stay on agent_lane.
        if non_naive_tpl:
            return True, True
        if has_full_baseline:
            return True, True
        return False, False

    def _relay_stage_lane_plan(
        self,
        generation: int,
        stage_found: Sequence[dict[str, Any]],
        completed_stages: Sequence[Mapping[str, Any]],
        view: Mapping[str, Any],
        *,
        stage_tasks: Sequence[TaskSpec],
        incumbent_baseline: Mapping[str, float] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
        """Partition relay stage candidates into ``(ft_lane, agent_lane, judge_incumbent_fast)``.

        Preserves identical behavior when all candidates fall in one lane (pure FT or pure agent)
        and splits mixed stages so pure-template/predictor-only-module siblings run deterministic FT
        while substantive workflow/shell siblings run stochastic paired episodes independently.
        """

        if not stage_found:
            return [], [], False
        all_fast, judge_inc_fast = self._relay_stage_fast_track(
            generation,
            stage_found,
            completed_stages,
            view,
            stage_tasks=stage_tasks,
            incumbent_baseline=incumbent_baseline,
        )
        if all_fast:
            return list(stage_found), [], judge_inc_fast
        ft_part, agent_part = _partition_relay_stage_lanes(stage_found)
        if ft_part and agent_part:
            ft_ok, ft_judge_inc = self._relay_stage_fast_track(
                generation,
                ft_part,
                completed_stages,
                view,
                stage_tasks=stage_tasks,
                incumbent_baseline=incumbent_baseline,
            )
            if ft_ok:
                return ft_part, agent_part, ft_judge_inc
        return [], list(stage_found), False

    def _episodes(
        self,
        run_id: str,
        generation: int,
        jobs: list[tuple[Harness, str, str | None]],
        snapshot: Snapshot,
        plan_id: str,
        *,
        reused_incumbent: Sequence[dict[str, Any]] | None = None,
        relay_screened_positive: bool = False,
        incumbent_repeats: int | None = None,
        incumbent_task_repeats: Mapping[str, int] | None = None,
        incumbent_pool_fn: Callable[[Sequence[dict[str, Any]]], Mapping[str, Sequence[dict[str, Any]]]] | None = None,
        skip_candidate_tasks: Collection[tuple[str, str]] | None = None,
    ) -> list[dict[str, Any]]:
        # replicate by replicate, task by task, every version in turn: no version waits behind another's queue
        reused = list(reused_incumbent or ())
        skip_set = {(str(cname), str(tid)) for cname, tid in (skip_candidate_tasks or ())}
        if incumbent_task_repeats is not None:
            inc_rep_map = {str(tid): max(0, int(cnt)) for tid, cnt in incumbent_task_repeats.items()}
            active_jobs = [job for job in jobs if job[1] != "incumbent"] if not any(inc_rep_map.values()) else jobs
            max_reps = max([self.config.repeats, *inc_rep_map.values()])
            specs = [
                (harness, role, name, task, replicate)
                for replicate in range(max_reps)
                for task in self.tasks
                for harness, role, name in active_jobs
                if replicate < (inc_rep_map.get(task.id, 0) if role == "incumbent" else self.config.repeats)
                and not (role == "candidate" and name is not None and (str(name), task.id) in skip_set)
            ]
        else:
            active_jobs = [job for job in jobs if job[1] != "incumbent"] if reused else jobs
            inc_reps = self.config.repeats if incumbent_repeats is None else max(1, int(incumbent_repeats))
            max_reps = max(self.config.repeats, inc_reps)
            specs = [
                (harness, role, name, task, replicate)
                for replicate in range(max_reps)
                for task in self.tasks
                for harness, role, name in active_jobs
                if replicate < (inc_reps if role == "incumbent" else self.config.repeats)
                and not (role == "candidate" and name is not None and (str(name), task.id) in skip_set)
            ]
        recovered, attempts = self._recover_episodes(run_id, generation, plan_id, snapshot)

        def run_batch(batch: Sequence[tuple[Harness, str, str | None, TaskSpec, int]]) -> list[dict[str, Any]]:
            return self._run_episode_pool(batch, recovered, attempts, run_id, generation, snapshot, plan_id)

        # Avoid doubling wall-clock time on high-concurrency rounds whenever all replicates fit in a single wave.
        should_split_early_prune = (
            self.config.early_prune
            and generation > 0
            and self.config.repeats >= 2
            and len(specs) > self.config.concurrency
        )
        if not should_split_early_prune:
            return [*reused, *run_batch(specs)]

        wave1_specs = [spec for spec in specs if spec[4] == 0]
        wave2_specs = [spec for spec in specs if spec[4] > 0]
        wave1_results = run_batch(wave1_specs)
        wave1_combined = [*reused, *wave1_results]
        prune_pool = incumbent_pool_fn(wave1_combined) if incumbent_pool_fn is not None else None
        pruned = self._prunable_candidates(
            wave1_combined, jobs, incumbent_pool=prune_pool, zero_variance_paired_tasks=skip_set
        )
        if not pruned:
            return [*reused, *wave1_results, *run_batch(wave2_specs)]
        kept_specs = [spec for spec in wave2_specs if spec[2] not in pruned]
        pruned_entries = [
            {"episode": None, "task": task.id, "harness": harness.digest, "role": role, "candidate": name,
             "replicate": replicate, "guidance": snapshot.guidance[task.id], "status": "pruned",
             "tokens": 0, "metered_tokens": 0, "seconds": 0.0}
            for harness, role, name, task, replicate in wave2_specs
            if name in pruned
        ]
        return [*reused, *wave1_results, *run_batch(kept_specs), *pruned_entries]

    def _replace_under_replicated_timeout_incumbents(
        self,
        run_id: str,
        generation: int,
        incumbent: Harness,
        candidates: Sequence[Mapping[str, Any]],
        snapshot: Snapshot,
        plan_id: str,
        entries: list[dict[str, Any]],
        view: Mapping[str, Any],
        measurement: str,
        *,
        allow_pool: bool,
        required_replicates: int,
        stop: Callable[[], bool] | None = None,
    ) -> list[dict[str, Any]]:
        """Attempt at most 1 targeted replacement episode per affected incumbent task (capped at
        ``MAX_INCUMBENT_TIMEOUT_REPLACEMENTS_PER_ROUND``) when ``required_replicates >= 2`` and the task's
        surviving incumbent replicates are under-replicated with zero ``status == "finished"`` replicates."""

        if (
            required_replicates < 2
            or not candidates
            or self.cancel.is_set()
            or (stop is not None and stop())
        ):
            return entries
        has_live_candidate = any(
            not any(e.get("status") == "pruned" and e.get("candidate") == c["name"] for e in entries)
            and any(e.get("role") == "candidate" and e.get("candidate") == c["name"] and usable(e) for e in entries)
            for c in candidates
        )
        if not has_live_candidate:
            return entries
        pre_pool = self._pool_incumbent_entries(
            view, incumbent, snapshot, measurement, generation, entries, allow_pool=allow_pool,
        )
        with self._reuse_ledger([e for vals in pre_pool.values() for e in vals]) as pre_ledger:
            pre_filtered = {
                tid: _filter_degenerate_arm_entries(
                    vals, ledger=pre_ledger, check_crash_outlier=True, peers=vals
                )
                for tid, vals in pre_pool.items()
            }
        affected: list[TaskSpec] = []
        for task in self.tasks:
            surv = pre_filtered.get(task.id, [])
            if _is_timeout_only_incumbent_arm(surv, required_replicates=required_replicates):
                affected.append(task)
        if not affected:
            return entries
        affected = affected[:MAX_INCUMBENT_TIMEOUT_REPLACEMENTS_PER_ROUND]
        recovered, attempts = self._recover_episodes(run_id, generation, plan_id, snapshot)
        specs: list[tuple[Harness, str, str | None, TaskSpec, int]] = []
        for task in affected:
            max_rep = max(
                (
                    int(e["replicate"])
                    for e in entries
                    if e.get("role") == "incumbent"
                    and e.get("task") == task.id
                    and isinstance(e.get("replicate"), int)
                    and not isinstance(e.get("replicate"), bool)
                ),
                default=-1,
            )
            rep_idx = max(required_replicates, max_rep + 1)
            specs.append((incumbent, "incumbent", None, task, rep_idx))
        if not specs or self.cancel.is_set() or (stop is not None and stop()):
            return entries
        replacements = self._run_episode_pool(
            specs, recovered, attempts, run_id, generation, snapshot, plan_id, prefix="inc-replace",
        )
        return [*entries, *replacements]

    def _episode(self, run_id: str, generation: int, harness: Harness, role: str, name: str | None,
                 task: TaskSpec, replicate: int, snapshot: Snapshot, plan_id: str,
                 first_attempt: int, *, relay_stage: int | None = None,
                 target_probe_bar: float | None = None) -> dict[str, Any]:
        entry: dict[str, Any] = {"task": task.id, "harness": harness.digest, "role": role, "candidate": name,
                                 "replicate": replicate, "guidance": snapshot.guidance[task.id],
                                 **({"relay_stage": relay_stage} if relay_stage is not None else {})}
        gate = self._gate(self.config.model or harness.agent.model)
        # attempts that count against ``retries``; reruns after a confirmed outage; reruns after a service failure
        # that no outage explains; bounded single rerun when a degenerate loop/budget abort left zero submission
        failures = outages = unstable = degenerate_reruns = 0
        active_effort: str | None = self.config.episode_reasoning_effort
        req_probes = bool(getattr(getattr(self.suite, "gates", None), "require_probes", False))
        eff_target_probe_bar = finite_float(target_probe_bar)
        if eff_target_probe_bar is None:
            eff_target_probe_bar = finite_float(getattr(self, "_active_target_probe_bar", None))
        if eff_target_probe_bar is None and req_probes:
            live_v: Mapping[str, Any] | None = None
            with contextlib.suppress(Exception):
                if isinstance(self.ledger_path, Path) and self.ledger_path.is_file():
                    live_v = self.view(run_id)
            eff_target_probe_bar = self._calibrated_target_probe_bar(
                live_v,
                (harness.digest if role == "incumbent" else None),
                mode="outer",
            )
        while True:
            if self.cancel.is_set():
                raise Cancelled("the run was cancelled")
            if gate is not None:
                gate.wait(self.cancel)  # no episode starts while the service is down
            attempt = first_attempt + failures + outages + unstable + degenerate_reruns
            stage_text = f"接力{relay_stage}" if relay_stage is not None else ""
            who = "在任" if role == "incumbent" else f"候选{name}"
            label = f"{run_id} 第{generation}代{stage_text} {who} {task.id}"
            config = EpisodeConfig(
                task=task.id, harness=harness.digest, minutes=self.config.minutes, tokens=self.config.tokens,
                model=self.config.model, reasoning_effort=active_effort, label=label, limits=self.config.limits,
                timeouts=self.config.timeouts, expert_until=snapshot.until, local_selection=self.config.local_selection,
                require_probes=req_probes,
                min_probe_pass_rate=getattr(getattr(self.suite, "gates", None), "min_probe_pass_rate", None),
                target_probe_bar=eff_target_probe_bar,
                model_tools_enabled=self._model_tools_enabled(),
                model_acquire_enabled=bool(getattr(self.config, "model_acquire_enabled", True)),
                model_pretrained_enabled=bool(getattr(self.config, "model_pretrained_enabled", False)),
                model_training_enabled=bool(getattr(self.config, "model_training_enabled", True)),
                enabled_models=tuple(getattr(self.config, "enabled_models", ())),
                model_device=str(getattr(self.config, "model_device", "auto")),
                model_train_seconds=float(getattr(self.config, "model_train_seconds", 300.0)),
                model_max_trains_per_gen=int(getattr(self.config, "model_max_trains_per_gen", 4)),
                context={"evolution": run_id, "generation": generation, "role": role, "candidate": name,
                         "replicate": replicate, "attempt": attempt, "round_plan": plan_id,
                         **({"relay_stage": relay_stage} if relay_stage is not None else {}),
                         **({"require_probes": True} if req_probes else {})},
            )
            model_context = self._ensure_model_context(run_id, generation=generation)
            recheck_down = False
            try:
                with _global_episode_slot(self.cancel, run_id=run_id):
                    if gate is not None and getattr(gate, "is_down", False):
                        recheck_down = True
                    else:
                        ep_kwargs: dict[str, Any] = {
                            "bench": self.benches[task.id],
                            "cancel": self.cancel,
                            "start_cache": self._start_cache,
                        }
                        if model_context is not None:
                            ep_kwargs["model_context"] = model_context
                        if gate is not None:
                            ep_kwargs.update(_filter_optional_kwargs(run_episode, {"service_gate": gate}))
                        result = run_episode(config, self.ledger_path, **ep_kwargs)
            except (Cancelled, KeyboardInterrupt):
                raise
            except Exception as error:  # a broken episode is recorded and retried, never fatal to the run
                # ``episode``: set by run_episode once the episode was logged, so the run's page links to it
                entry.update({"episode": getattr(error, "episode", None), "status": "error",
                              "error": f"{type(error).__name__}: {error}"[:1000], "attempt": attempt})
                entry.pop("model_tool_device_used", None)
                entry.pop("model_tool_devices_used", None)
                entry.pop("module_telemetry", None)
                failures += 1
                if failures > self.config.retries:
                    break
                continue
            if recheck_down:
                continue
            scored = result.get("scored") or {}
            ep_start_local = _extract_start_local_score(result)
            if ep_start_local is None:
                ep_start_local = self._episode_start_local_score(result.get("episode"))
            health_fields = _episode_health_fields(
                result,
                budget_seconds=self.config.minutes * 60.0,
                scored=scored,
                started={"start": {"local": {"score": ep_start_local}}} if ep_start_local is not None else None,
            )
            ep_dev, ep_devs = _extract_model_tool_device_fields(result, scored)
            ep_mt_secs = _extract_episode_model_tool_seconds(result, scored)
            entry.update({"episode": result["episode"], "status": result["status"], "score": result["score"],
                          "predictions": result["predictions"],
                          "predictions_digest": scored.get("predictions_digest"), **_scored_program(scored),
                          **health_fields,
                          **ep_mt_secs,
                          "score_limits_match": True,
                          "attempt": attempt, "tokens": result["tokens"], "metered_tokens": result["metered_tokens"],
                          "seconds": result["seconds"]})
            for mt_k in (
                "model_tool_seconds",
                "local_model_tool_seconds",
                "scored_model_tool_seconds",
                "warmup_wait_seconds",
            ):
                if mt_k not in ep_mt_secs:
                    entry.pop(mt_k, None)
            if ep_dev:
                entry["model_tool_device_used"] = ep_dev
            else:
                entry.pop("model_tool_device_used", None)
            if ep_devs:
                entry["model_tool_devices_used"] = ep_devs
            else:
                entry.pop("model_tool_devices_used", None)
            if isinstance(result.get("module_telemetry"), Mapping):
                entry["module_telemetry"] = dict(result["module_telemetry"])
            else:
                entry.pop("module_telemetry", None)
            entry.pop("error", None)
            gw_ep = result.get("gateway") if isinstance(result.get("gateway"), Mapping) else {}
            ep_up_err = str(
                result.get("upstream_error") or gw_ep.get("quota_exhausted_error") or ""
            )[:500]
            ep_is_quota = (
                bool(result.get("quota_exhausted"))
                or bool(gw_ep.get("quota_exhausted"))
                or is_quota_exhausted_error(None, ep_up_err)
            )
            if ep_is_quota:
                entry["quota_exhausted"] = True
                if ep_up_err:
                    entry["upstream_error"] = ep_up_err
            else:
                entry.pop("quota_exhausted", None)
            if result["status"] != "infra_failed":
                if not ep_is_quota:
                    entry.pop("upstream_error", None)
                if ep_is_quota and result["status"] in ("crashed", "timeout"):
                    if gate is not None and outages < OUTAGE_RERUNS and _gate_confirm(
                        gate, ep_up_err or "quota_exhausted", quota_exhausted=True
                    ):
                        outages += 1
                        continue
                    break
                if result["status"] == "crashed":
                    if failures < self.config.retries:
                        failures += 1
                        continue
                    break
                ep_outcome = classify_episode_outcome(
                    result,
                    scored=scored if isinstance(scored, Mapping) else None,
                    budget_seconds=self.config.minutes * 60.0,
                )
                is_provider_starved_ep = ep_outcome.provider_starved
                max_degenerate_reruns = (
                    min(2, max(1, int(self.config.retries)))
                    if is_provider_starved_ep
                    else 1
                )
                if (
                    _should_retry_degenerate_episode(
                        result,
                        scored,
                        budget_seconds=self.config.minutes * 60.0,
                        score=result.get("score"),
                        start_local_score=ep_start_local,
                    )
                    and degenerate_reruns < max_degenerate_reruns
                    and self.config.retries > 0
                ):
                    degenerate_reruns += 1
                    entry["degenerate_reruns"] = degenerate_reruns
                    if not is_provider_starved_ep:
                        cur_effort = active_effort or str(
                            getattr(getattr(harness, "agent", None), "reasoning_effort", "") or ""
                        )
                        stepped = _step_down_reasoning_effort(cur_effort) if cur_effort else ""
                        if stepped and stepped != cur_effort:
                            active_effort = stepped
                    continue
                break
            entry["upstream_error"] = ep_up_err
            if gate is not None and outages < OUTAGE_RERUNS and _gate_confirm(
                gate, entry["upstream_error"], quota_exhausted=ep_is_quota
            ):
                outages += 1  # the service was down: this attempt says nothing about the harness
                continue
            if ep_is_quota:
                # Never hammer SERVICE_RERUNS + retries on permanent billing/quota exhaustion.
                break
            if unstable < SERVICE_RERUNS:
                # the service answers a test request, yet the session got no reply or spent most of its time on
                # failed calls: an unstable provider, not the harness. Counted against ``retries`` these lost the
                # slot after two attempts, and with it the round's comparison on that task (both sides need every
                # replicate): on 2026-11-17/18 pjlab failed most calls for hours and 31-46 % of the attempts of a
                # round ended this way
                unstable += 1
                continue
            failures += 1
            if failures > self.config.retries:
                break
        if outages:
            entry["outage_reruns"] = outages
        if unstable:
            entry["service_reruns"] = unstable
        self._notify("episode", entry)
        return entry


def _all_scored_on_fixed_start(
    entries: Sequence[dict[str, Any]],
    candidate_name: str,
    tasks: Sequence[TaskSpec],
) -> bool:
    """True when every usable episode for both ``incumbent`` and ``candidate_name`` across ``tasks`` scored on its
    fixed starting template with identical ``program_digest``, consistent ``score``, and (when multi-replicate)
    identical ``predictions_digest`` per side and task, ensuring zero agent or numeric non-determinism."""

    if not tasks:
        return False
    for task in tasks:
        own = [
            e for e in entries
            if e.get("role") == "candidate" and e.get("candidate") == candidate_name
            and e.get("task") == task.id and usable(e)
        ]
        inc = [
            e for e in entries
            if e.get("role") == "incumbent" and e.get("task") == task.id and usable(e)
        ]
        if not own or not inc:
            return False
        for side in (own, inc):
            if not all(e.get("scored_start") and e.get("program_digest") for e in side):
                return False
            if len({e["program_digest"] for e in side}) != 1:
                return False
            scores = [finite_float(e.get("score")) for e in side]
            if any(s is None for s in scores):
                return False
            if len(side) > 1:
                if (max(s for s in scores if s is not None) - min(s for s in scores if s is not None)) > 1e-9:
                    return False
                pred_digests = [e.get("predictions_digest") for e in side]
                if any(not isinstance(pd, str) or not pd for pd in pred_digests):
                    return False
                if len(set(pred_digests)) != 1:
                    return False
    return True


def _round_agent_episodes(round_: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    agents = [
        e for e in (round_.get("episodes") or ())
        if not e.get("fast_track") and not is_zvp_compute_skip(e)
    ]
    if agents:
        return agents
    return [
        e for stage in (round_.get("relay_stages") or ())
        for e in (stage.get("episodes") or ())
        if not e.get("fast_track") and not is_zvp_compute_skip(e)
    ]


def _round_target_agent_episodes(
    round_: Mapping[str, Any],
    incumbent: str | None,
    *,
    min_episodes: int = 8,
) -> list[Mapping[str, Any]] | None:
    """Usable non-fast-track episodes measuring ``incumbent`` (or same-shell ``incumbent_after``) in ``round_``.

    Returns:
    - a non-empty list (length >= ``min_episodes``) when ``round_`` has a valid measurement for the target arm;
    - ``[]`` when the target arm was explicitly measured as low-keep (< ``AUTO_FAST_TRACK_KEEP``) even with fewer
      episodes, blocking a false fallback to an older high-keep round;
    - ``None`` when ``round_`` is a fast-track, empty, or relay/incomplete round lacking valid measurements for
      the target arm so callers skip it via ``continue``.
    """

    agents = _round_agent_episodes(round_)
    if not agents:
        return None
    eps = [e for e in agents if usable(e)]
    if not eps:
        return None
    if incumbent:
        for wanted in (incumbent, round_.get("incumbent_after")):
            if not wanted:
                continue
            arm_eps = [e for e in eps if e.get("harness") == wanted]
            if arm_eps:
                finished_arm_eps = [e for e in arm_eps if e.get("status") == "finished"]
                if len(finished_arm_eps) >= min_episodes:
                    return arm_eps
                kept_finished = sum(1 for e in finished_arm_eps if e.get("scored_start"))
                if (kept_finished / len(arm_eps)) < AUTO_FAST_TRACK_KEEP:
                    return []
                return None
        if any(e.get("harness") for e in eps):
            return None
    finished_eps = [e for e in eps if e.get("status") == "finished"]
    if len(finished_eps) >= min_episodes:
        return eps
    if (sum(1 for e in finished_eps if e.get("scored_start")) / len(eps)) < AUTO_FAST_TRACK_KEEP:
        return []
    return None


def _recent_template_keep_rate(view: dict[str, Any], *, min_episodes: int = 8) -> float:
    """Share of usable scored episodes that genuinely finished (``status == 'finished'``) on their start
    template in the most recent finished round with valid agent measurements for the current incumbent
    (or same-shell ``incumbent_after``). Excludes ``timeout`` / ``tool_loop_aborted`` fallbacks."""

    incumbent = view.get("incumbent")
    for round_ in reversed(view.get("rounds") or ()):
        if not round_.get("finished"):
            continue
        eps = _round_target_agent_episodes(round_, incumbent, min_episodes=min_episodes)
        if eps is None:
            continue
        if not eps:
            return 0.0
        finished_eps = [e for e in eps if e.get("status") == "finished"]
        if len(finished_eps) < min_episodes:
            return 0.0
        kept = sum(1 for e in finished_eps if e.get("scored_start"))
        return kept / len(eps)
    return 0.0


def _trailing_unadopted_fast_track_rounds(view: Mapping[str, Any]) -> int:
    """Count consecutive trailing finished fast-track rounds with no adoption.

    Resets only after an adoption or a round that actually produced fresh (non-``fast_track``, non-``reused``)
    usable incumbent agent episodes; an empty or fast-track-only round never clears stall-reset cooldown.
    """

    incumbent = view.get("incumbent")
    count = 0
    for round_ in reversed(view.get("rounds") or ()):
        if not round_.get("finished") or int(round_.get("generation") or 0) <= 0:
            continue
        if round_.get("adopted"):
            break
        plan_ft = bool((round_.get("plan") or {}).get("fast_track"))
        eps = [e for e in (round_.get("episodes") or ()) if usable(e)]
        is_ft = plan_ft or (bool(eps) and all(bool(e.get("fast_track")) for e in eps))
        if is_ft:
            count += 1
            continue
        round_inc = round_.get("incumbent_after") or round_.get("incumbent")
        fresh_inc_agent = [
            e for e in eps
            if not e.get("fast_track")
            and not e.get("reused")
            and (
                e.get("role") == "incumbent"
                or (incumbent and e.get("harness") == incumbent)
                or (round_inc and e.get("harness") == round_inc)
            )
        ]
        if fresh_inc_agent:
            break
        # Empty / no-candidate / reused-incumbent-only round without fresh incumbent agent episodes:
        # do NOT clear stall-reset cooldown.
    return count


_T_CRIT_95_ONE_SIDED: dict[int, float] = {
    1: 6.3138, 2: 2.9200, 3: 2.3534, 4: 2.1318, 5: 2.0150,
    6: 1.9432, 7: 1.8946, 8: 1.8595, 9: 1.8331, 10: 1.8125,
    11: 1.7959, 12: 1.7823, 13: 1.7709, 14: 1.7613, 15: 1.7531,
    16: 1.7459, 17: 1.7396, 18: 1.7341, 19: 1.7291, 20: 1.7247,
    25: 1.7081, 30: 1.6973,
}


def _t_upper_crit_95(df: int) -> float:
    """One-sided 95% Student-t critical value for paired VOI upper confidence bound."""

    if df <= 0:
        return 6.3138
    if df in _T_CRIT_95_ONE_SIDED:
        return _T_CRIT_95_ONE_SIDED[df]
    if df < 25:
        return 1.7247 + (1.7081 - 1.7247) * ((df - 20) / 5.0)
    if df < 30:
        return 1.7081 + (1.6973 - 1.7081) * ((df - 25) / 5.0)
    return 1.6449


def _extract_agent_local_baseline(
    view: Mapping[str, Any],
    ledger: Ledger | None,
) -> dict[str, float]:
    """Extract per-task median visible local (``calibration_uq``) score of scored submissions from Gen 0 /
    recent incumbent agent episodes.

    Strictly reads visible local-stage scores from ``episode_started`` / ``episode_submitted`` /
    ``episode_evaluated`` (never hidden ``model_selection`` scores, zero leakage).
    """

    if ledger is None:
        return {}
    rounds = [r for r in (view.get("rounds") or ()) if isinstance(r, Mapping) and r.get("finished")]
    if not rounds:
        return {}
    incumbent = str(view.get("incumbent") or "")
    seed_digest = str(((view.get("seed") or {}) if isinstance(view.get("seed"), Mapping) else {}).get("digest") or "")

    def _collect_eps(target_harness: str) -> list[tuple[str, str]]:
        seen: set[str] = set()
        found: list[tuple[str, str]] = []
        raw_eps = [
            entry
            for round_ in rounds
            for entry in (round_.get("episodes") or ())
            if isinstance(entry, Mapping)
            and (entry.get("harness") == target_harness if target_harness else entry.get("role") == "incumbent")
        ]
        peer_pool = _group_usable_task_peers(raw_eps, harness=(target_harness or None))
        # Prefer newest finished rounds + Gen 0 baseline for the target harness
        for round_ in reversed(rounds):
            for entry in round_.get("episodes") or ():
                if not isinstance(entry, Mapping):
                    continue
                tid = str(entry.get("task") or "")
                if (
                    entry.get("fast_track")
                    or is_same_run_reuse(entry)
                    or not usable(entry)
                    or not _episode_healthy_for_reuse(entry, ledger=ledger, peers=peer_pool.get(tid))
                ):
                    continue
                if target_harness and entry.get("harness") != target_harness:
                    continue
                if not target_harness and entry.get("role") != "incumbent":
                    continue
                ep_id = str(entry.get("episode") or "")
                if ep_id and tid and ep_id not in seen:
                    seen.add(ep_id)
                    found.append((ep_id, tid))
        return found

    ep_pairs = _collect_eps(incumbent) if incumbent else []
    if not ep_pairs and seed_digest and seed_digest != incumbent:
        ep_pairs = _collect_eps(seed_digest)
    if not ep_pairs:
        ep_pairs = _collect_eps("")
    if not ep_pairs:
        return {}

    try:
        grouped = ledger.events_by_runs([ep_id for ep_id, _ in ep_pairs])
    except Exception:
        return {}

    by_task: dict[str, list[float]] = {}
    for ep_id, tid in ep_pairs:
        ev_list = grouped.get(ep_id) or ()
        if not ev_list:
            continue
        started_body: Mapping[str, Any] = {}
        scored_body: Mapping[str, Any] = {}
        submitted_list: list[Mapping[str, Any]] = []
        evaluated_list: list[Mapping[str, Any]] = []
        for ev in ev_list:
            if not isinstance(ev.body, Mapping):
                continue
            if ev.kind == "episode_started":
                started_body = ev.body
            elif ev.kind == "episode_scored":
                scored_body = ev.body
            elif ev.kind == "episode_submitted":
                submitted_list.append(ev.body)
            elif ev.kind == "episode_evaluated":
                evaluated_list.append(ev.body)
        if not scored_body:
            continue
        local_score: float | None = None
        if bool(scored_body.get("start")):
            local_score = _extract_start_local_score(started=started_body)
        else:
            scored_dig = str(scored_body.get("digest") or "")
            scored_n = scored_body.get("n")
            for pool_list in (submitted_list, evaluated_list):
                for item in reversed(pool_list):
                    item_dig = str(item.get("digest") or "")
                    item_n = item.get("n")
                    matched = (
                        (scored_n is not None and item_n == scored_n)
                        or (bool(scored_dig) and item_dig == scored_dig)
                    )
                    if matched:
                        loc = item.get("local")
                        if isinstance(loc, Mapping):
                            sc = finite_float(loc.get("score"))
                            if sc is not None:
                                local_score = sc
                                break
                if local_score is not None:
                    break
            if local_score is None and submitted_list:
                loc = submitted_list[-1].get("local")
                if isinstance(loc, Mapping):
                    local_score = finite_float(loc.get("score"))
        if local_score is not None:
            by_task.setdefault(tid, []).append(float(local_score))

    baseline: dict[str, float] = {}
    for tid, vals in by_task.items():
        if not vals:
            continue
        ordered = sorted(vals)
        mid = len(ordered) // 2
        med = ordered[mid] if len(ordered) % 2 == 1 else 0.5 * (ordered[mid - 1] + ordered[mid])
        baseline[tid] = round(float(med), 6)
    return baseline


def _select_voi_probe_tasks(tasks: Sequence[TaskSpec], *, generation: int) -> list[TaskSpec]:
    """Select ``ceil(K/2)..K`` stratified tasks for the lightweight incumbent-only VOI probe."""

    n = len(tasks)
    if n <= 0:
        return []
    target_k = min(n, max(min(n, 4), math.ceil(n / 2)))
    if target_k >= n:
        return list(tasks)
    return select_stage_tasks(
        tasks,
        generation=max(1, int(generation)),
        stage=1,
        total_stages=2,
        batch_size=target_k,
    )


def _merged_outage_intervals(round_: Mapping[str, Any]) -> list[tuple[float, float]]:
    """Extract merged ``(start_ts, end_ts)`` outage sleep intervals recorded on one folded round."""

    raw_outages = round_.get("outages")
    if not isinstance(raw_outages, Sequence) or isinstance(raw_outages, (str, bytes)):
        return []
    open_by_model: dict[str, float] = {}
    intervals: list[tuple[float, float]] = []
    for item in raw_outages:
        if not isinstance(item, Mapping):
            continue
        at_raw = item.get("at")
        if not isinstance(at_raw, str):
            continue
        with contextlib.suppress(ValueError):
            ts = datetime.fromisoformat(at_raw).timestamp()
            kind = str(item.get("kind") or "")
            m_key = str(item.get("model") or "")
            if kind == "outage_started":
                open_by_model[m_key] = ts
            elif kind == "outage_ended":
                start_ts = open_by_model.pop(m_key, None)
                secs = finite_float(item.get("seconds"))
                if start_ts is not None and ts > start_ts:
                    intervals.append((start_ts, ts))
                elif secs is not None and secs > 0.0:
                    intervals.append((ts - float(secs), ts))
    if not intervals:
        return []
    intervals.sort()
    merged: list[tuple[float, float]] = [intervals[0]]
    for st, en in intervals[1:]:
        prev_st, prev_en = merged[-1]
        if st <= prev_en:
            merged[-1] = (prev_st, max(prev_en, en))
        else:
            merged.append((st, en))
    return merged


def _outage_overlap_seconds(
    intervals: Sequence[tuple[float, float]], start_ts: float, end_ts: float
) -> float:
    total = 0.0
    for st, en in intervals:
        lo = max(start_ts, st)
        hi = min(end_ts, en)
        if hi > lo:
            total += hi - lo
    return total


def _prior_round_active_seconds(round_: Mapping[str, Any], *, before_ts: float | None = None) -> float:
    """Estimate active execution seconds already completed inside an interrupted round before resume."""

    if not isinstance(round_, Mapping):
        return 0.0
    outage_intervals = _merged_outage_intervals(round_)
    active = 0.0
    stage_ev_ids: set[int] = set()
    for st in round_.get("relay_stages") or ():
        if not isinstance(st, Mapping):
            continue
        st_ev = st.get("evolver")
        if isinstance(st_ev, Mapping):
            stage_ev_ids.add(id(st_ev))
        st_wall = finite_float(st.get("wall_seconds"))
        st_fin_raw = st.get("finished_at")
        st_start_raw = st.get("started_at")
        st_fin_ts: float | None = None
        if isinstance(st_fin_raw, str):
            with contextlib.suppress(ValueError):
                st_fin_ts = datetime.fromisoformat(st_fin_raw).timestamp()
        if before_ts is not None and st_fin_ts is not None and st_fin_ts > before_ts + 1e-3:
            continue
        if st_wall is not None and st_wall > 0.0:
            active += float(st_wall)
            continue
        if isinstance(st_start_raw, str) and st_fin_ts is not None:
            with contextlib.suppress(ValueError):
                st_start_ts = datetime.fromisoformat(st_start_raw).timestamp()
                if st_fin_ts > st_start_ts:
                    out_s = _outage_overlap_seconds(outage_intervals, st_start_ts, st_fin_ts)
                    active += max(0.0, (st_fin_ts - st_start_ts) - out_s)
                    continue
        if isinstance(st_ev, Mapping) and (ev_s := finite_float(st_ev.get("seconds"))) is not None and ev_s > 0.0:
            active += float(ev_s)
    if active <= 0.0:
        ev_obj = round_.get("evolver")
        if (
            isinstance(ev_obj, Mapping)
            and id(ev_obj) not in stage_ev_ids
            and (s := finite_float(ev_obj.get("seconds"))) is not None
            and s > 0.0
        ):
            active += float(s)
    return round(active, 1)


def _round_wall_duration_seconds(round_: Mapping[str, Any]) -> float | None:
    """Observed active wall-clock seconds for one finished round, excluding outage/crash downtime."""

    for key in ("wall_seconds", "active_seconds"):
        raw_wall = finite_float(round_.get(key))
        if raw_wall is not None and raw_wall > 0.0:
            return float(raw_wall)
    started_at = round_.get("started_at")
    finished_at = round_.get("finished_at")
    if isinstance(started_at, str) and isinstance(finished_at, str):
        with contextlib.suppress(ValueError):
            start_ts = datetime.fromisoformat(started_at).timestamp()
            fin_ts = datetime.fromisoformat(finished_at).timestamp()
            raw_delta = fin_ts - start_ts
            if math.isfinite(raw_delta) and raw_delta > 0.0:
                outage_intervals = _merged_outage_intervals(round_)
                total_outage = _outage_overlap_seconds(outage_intervals, start_ts, fin_ts)
                resumed_at = round_.get("resumed_at")
                if isinstance(resumed_at, str):
                    with contextlib.suppress(ValueError):
                        res_ts = datetime.fromisoformat(resumed_at).timestamp()
                        if start_ts < res_ts <= fin_ts:
                            post_outage = _outage_overlap_seconds(outage_intervals, res_ts, fin_ts)
                            post_active = max(0.0, (fin_ts - res_ts) - post_outage)
                            pre_active = _prior_round_active_seconds(round_, before_ts=res_ts)
                            combined = min(max(0.0, raw_delta - total_outage), pre_active + post_active)
                            if combined > 0.0:
                                return float(combined)
                active_delta = raw_delta - total_outage
                if active_delta > 0.0:
                    return float(active_delta)
    ev_secs = 0.0
    ev_obj = round_.get("evolver")
    if isinstance(ev_obj, Mapping) and (s := finite_float(ev_obj.get("seconds"))) is not None and s > 0.0:
        ev_secs += float(s)
    ep_secs = [
        float(s)
        for ep in (round_.get("episodes") or ())
        if isinstance(ep, Mapping)
        and not ep.get("reused")
        and (s := finite_float(ep.get("seconds"))) is not None
        and s > 0.0
    ]
    if ev_secs > 0.0 or ep_secs:
        return float(ev_secs + (max(ep_secs) if ep_secs else 0.0))
    return None


def _observed_agent_episode_durations(view: Mapping[str, Any] | None) -> list[float]:
    """Collect real observed non-fast-track, non-reused, non-ZVP agent episode durations (seconds) from ``view``."""

    if not isinstance(view, Mapping):
        return []
    out: list[float] = []
    seen_eps: set[str] = set()

    def _collect_eps(eps: Any) -> None:
        if not isinstance(eps, Sequence) or isinstance(eps, (str, bytes)):
            return
        for ep in eps:
            if not isinstance(ep, Mapping):
                continue
            if ep.get("fast_track") or is_same_run_reuse(ep) or is_zvp_compute_skip(ep):
                continue
            ep_d = finite_float(ep.get("seconds"))
            if ep_d is None or ep_d <= 0.0:
                continue
            ep_id = str(ep.get("episode") or "")
            if ep_id:
                if ep_id in seen_eps:
                    continue
                seen_eps.add(ep_id)
            out.append(float(ep_d))

    for round_ in view.get("rounds") or ():
        if not isinstance(round_, Mapping):
            continue
        _collect_eps(round_.get("episodes"))
        for st in round_.get("relay_stages") or ():
            if isinstance(st, Mapping):
                _collect_eps(st.get("episodes"))
    for rp in view.get("voi_reprobes") or ():
        if isinstance(rp, Mapping):
            _collect_eps(rp.get("episodes"))
    return out


def _linear_quantile(values: Sequence[float], q: float) -> float:
    """Linearly interpolated quantile ``q in [0, 1]`` over non-empty finite values."""

    ordered = sorted(float(v) for v in values if is_finite(v))
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    pos = max(0.0, min(1.0, float(q))) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def resolve_holdout_target_repeats(
    config: EvolveConfig,
    n_arms: int = 2,
    n_holdout: int = 1,
    concurrency: int | None = None,
) -> int:
    """Single source of truth for target holdout replicate count shared by reserve sizing and verification.

    Returns ``1`` when ``config.repeats <= 1``; otherwise scales up to ``R = 4`` (or ``config.repeats`` if higher)
    whenever concurrency supports ``2`` waves across ``(2 * n_holdout)`` task-arms,
    matching ``verify._resolve_holdout_repeats``.
    """

    if int(config.repeats) <= 1:
        return 1
    eff_conc = max(1, int(concurrency if concurrency is not None else config.concurrency))
    eff_holdout = max(1, int(n_holdout))
    _ = max(1, int(n_arms))
    return min(
        max(int(config.repeats), 4),
        max(2, (eff_conc // (2 * eff_holdout)) * 2),
    )


def compute_holdout_verify_reserve_seconds(
    config: EvolveConfig,
    view: Mapping[str, Any] | None = None,
    *,
    holdout_task_count: int | None = None,
    assume_two_arms: bool = False,
    concurrency: int | None = None,
) -> float:
    """Single source of truth for wave-max holdout verification reserve seconds before ``deadline_unix``.

    Returns ``0.0`` when ``config.auto_verify_on_finish`` is False. Otherwise honors
    ``ECOGYM_HOLDOUT_RESERVE_MINUTES`` when set, falls back to ``config.holdout_verify_reserve_seconds``
    when no holdout tasks are present, prices waves against ``resolve_holdout_target_repeats(...)`` (so
    ``R = 4`` holdout targets on ``C >= 8`` are never starved by a stale ``R = 2`` reserve), and adapts
    from observed ``p90`` extended episode duration plus a failure/cap-saturation-driven retry buffer slot.
    """

    if not bool(getattr(config, "auto_verify_on_finish", False)):
        return 0.0
    raw_env = os.environ.get("ECOGYM_HOLDOUT_RESERVE_MINUTES")
    if raw_env is not None and raw_env.strip() != "":
        try:
            env_mins = float(raw_env.strip())
            if math.isfinite(env_mins) and env_mins >= 0.0:
                return env_mins * 60.0
        except ValueError:
            pass
    cfg_reserve = max(0.0, float(getattr(config, "holdout_verify_reserve_seconds", 2400.0)))
    if holdout_task_count is None:
        suite_meta = view.get("suite") if isinstance(view, Mapping) and isinstance(view.get("suite"), Mapping) else {}
        raw_ht = suite_meta.get("holdout_tasks")
        if isinstance(raw_ht, int) and not isinstance(raw_ht, bool) and raw_ht > 0:
            n_holdout = int(raw_ht)
        elif isinstance(suite_meta.get("holdout"), (list, tuple)):
            n_holdout = len(suite_meta["holdout"])
        else:
            n_holdout = 0
    else:
        n_holdout = max(0, int(holdout_task_count))
    if n_holdout <= 0:
        return cfg_reserve
    if assume_two_arms:
        n_arms = 2
    else:
        seed_obj = view.get("seed") if isinstance(view, Mapping) and isinstance(view.get("seed"), Mapping) else {}
        seed_dig = str(seed_obj.get("digest") or "").strip()
        inc_dig = str(view.get("incumbent") or "").strip() if isinstance(view, Mapping) else ""
        if not inc_dig and isinstance(view, Mapping):
            finished = [
                r for r in (view.get("rounds") or ())
                if isinstance(r, Mapping) and r.get("finished")
            ]
            if finished:
                inc_dig = str(finished[-1].get("incumbent_after") or "").strip()
        if not inc_dig:
            inc_dig = seed_dig
        n_arms = 1 if (seed_dig and inc_dig and inc_dig == seed_dig) else 2
    eff_conc = max(1, int(concurrency if concurrency is not None else config.concurrency))
    holdout_reps = resolve_holdout_target_repeats(config, n_arms, n_holdout, eff_conc)
    waves = max(1, math.ceil((n_arms * n_holdout * holdout_reps) / eff_conc))
    nominal_ep_s = float(config.minutes) * 60.0
    nominal_est = waves * nominal_ep_s + 900.0
    nominal_reserve = min(5400.0, max(2400.0, nominal_est))
    obs_ep_durs = _observed_agent_episode_durations(view)
    if len(obs_ep_durs) >= 2:
        p90_ep_s = _linear_quantile(obs_ep_durs, 0.90)
        eff_ep_s = max(nominal_ep_s, min(2.0 * nominal_ep_s, p90_ep_s))
        # V40 RC-P1-4: Decouple retry_mult from healthy slow-stream p90 stretching (eff_ep_s already
        # prices in p90!). Drive retry_mult strictly by observed failure/timeout/starvation/cap-saturation
        # rate (0.25 at 0%, 0.50 at <10%, 1.0 at >=10%), preventing healthy slow streams from inflating
        # holdout reserve by an extra full p90 slot.
        obs_total_eps = 0
        obs_bad_eps = 0
        obs_cap_sat_eps = 0
        seen_fail_eps: set[str] = set()
        stall_cap_s = float(
            getattr(getattr(config, "timeouts", None), "stall_compensation_seconds", 900.0) or 900.0
        )
        cap_sat_sec_threshold = max(1.30 * nominal_ep_s, nominal_ep_s + 0.75 * max(0.0, stall_cap_s))
        if isinstance(view, Mapping):
            for rd_f in view.get("rounds") or ():
                if not isinstance(rd_f, Mapping):
                    continue
                ep_lists = [rd_f.get("episodes") or ()]
                for st_f in rd_f.get("relay_stages") or ():
                    if isinstance(st_f, Mapping):
                        ep_lists.append(st_f.get("episodes") or ())
                for ep_seq in ep_lists:
                    for ep_f in ep_seq:
                        if (
                            not isinstance(ep_f, Mapping)
                            or ep_f.get("fast_track")
                            or is_same_run_reuse(ep_f)
                            or is_zvp_compute_skip(ep_f)
                        ):
                            continue
                        ep_fid = str(ep_f.get("episode") or "")
                        if ep_fid:
                            if ep_fid in seen_fail_eps:
                                continue
                            seen_fail_eps.add(ep_fid)
                        obs_total_eps += 1
                        if str(ep_f.get("status") or "").strip().lower() in (
                            "timeout", "infra_failed", "tool_loop_aborted", "crashed", "error"
                        ):
                            obs_bad_eps += 1
                        ep_dur_f = finite_float(ep_f.get("seconds"))
                        if (
                            bool(ep_f.get("throttle_cap_saturated"))
                            or bool(ep_f.get("provider_starved"))
                            or (ep_dur_f is not None and float(ep_dur_f) >= cap_sat_sec_threshold)
                        ):
                            obs_cap_sat_eps += 1
        fail_rate = (obs_bad_eps / obs_total_eps) if obs_total_eps > 0 else 0.0
        cap_sat_rate = (obs_cap_sat_eps / obs_total_eps) if obs_total_eps > 0 else 0.0
        risk_rate = max(fail_rate, cap_sat_rate)
        base_retry_s = min(eff_ep_s, p90_ep_s)
        if risk_rate >= 0.10 - 1e-9:
            retry_mult = 1.0
        elif risk_rate > 0.0:
            retry_mult = 0.50
        else:
            retry_mult = 0.25
        retry_slot_s = retry_mult * base_retry_s
        overhead_s = 300.0 if p90_ep_s > nominal_ep_s else 0.0
        adaptive_est = waves * eff_ep_s + retry_slot_s + overhead_s
        adaptive_cap = 9000.0 if (p90_ep_s > 1.05 * nominal_ep_s or risk_rate >= 0.10 - 1e-9) else 7200.0
        wave_reserve = min(adaptive_cap, max(2400.0, nominal_reserve, adaptive_est))
        return round(max(cfg_reserve, wave_reserve), 1)
    return max(cfg_reserve, nominal_reserve)


def estimate_upcoming_round_seconds(
    view: Mapping[str, Any],
    config: EvolveConfig,
    *,
    generation: int,
    fast_track_expected: bool = False,
    n_tasks: int = 0,
    stage_fast: bool | None = None,
) -> float:
    """Estimate the upcoming round duration (seconds) per execution mode as
    ``max(mode_trailing_median, analytical_wave_lb)``.

    Tracks fast-track round durations separately from stochastic agent rounds (and fast-relay vs
    stochastic-relay agent rounds separately) so fast-track regimes never inherit stale multi-hour
    agent-round durations, while preserving analytical wave floors for stochastic rounds.
    """

    ft_durs: list[float] = []
    agent_fast_relay_durs: list[float] = []
    agent_stoch_relay_durs: list[float] = []
    agent_single_durs: list[float] = []
    agent_gen_durs: list[float] = []
    obs_agent_ep_durs: list[float] = []
    obs_ft_ep_durs: list[float] = []
    obs_ev_durs: list[float] = []
    last_relay_all_fast: bool | None = None
    gen0_dur: float | None = None
    for round_ in finished_rounds(view):
        dur = _round_wall_duration_seconds(round_)
        gen = int(round_.get("generation") or 0)
        ev_obj = round_.get("evolver")
        if isinstance(ev_obj, Mapping):
            ev_d = finite_float(ev_obj.get("seconds"))
            if ev_d is not None and ev_d > 0.0:
                obs_ev_durs.append(float(ev_d))
        for ep in round_.get("episodes") or ():
            if not isinstance(ep, Mapping) or is_same_run_reuse(ep) or is_zvp_compute_skip(ep):
                continue
            ep_d = finite_float(ep.get("seconds"))
            if ep_d is None or ep_d <= 0.0:
                continue
            if ep.get("fast_track"):
                obs_ft_ep_durs.append(float(ep_d))
            else:
                obs_agent_ep_durs.append(float(ep_d))
        r_stages = round_.get("relay_stages") or ()
        valid_st = [st for st in r_stages if isinstance(st, Mapping)] if isinstance(r_stages, Sequence) else []
        round_relay_all_fast: bool | None = None
        if valid_st:
            round_relay_all_fast = all(bool(st.get("fast_track")) and not bool(st.get("split_lane")) for st in valid_st)
            last_relay_all_fast = round_relay_all_fast
            for st in valid_st:
                st_ev = st.get("evolver")
                if isinstance(st_ev, Mapping):
                    st_ev_d = finite_float(st_ev.get("seconds"))
                    if st_ev_d is not None and st_ev_d > 0.0:
                        obs_ev_durs.append(float(st_ev_d))
                for ep in st.get("episodes") or ():
                    if not isinstance(ep, Mapping) or is_same_run_reuse(ep) or is_zvp_compute_skip(ep):
                        continue
                    ep_d = finite_float(ep.get("seconds"))
                    if ep_d is None or ep_d <= 0.0:
                        continue
                    if ep.get("fast_track"):
                        obs_ft_ep_durs.append(float(ep_d))
                    else:
                        obs_agent_ep_durs.append(float(ep_d))
        if dur is None or dur <= 0.0:
            continue
        if gen == 0:
            gen0_dur = dur
            continue
        plan_ft = bool((round_.get("plan") or {}).get("fast_track"))
        has_stoch_relay = bool(valid_st) and (round_relay_all_fast is False)
        is_ft = (plan_ft or round_eval_scale(round_) == EVAL_SCALE_TEMPLATE) and not has_stoch_relay
        if is_ft:
            ft_durs.append(dur)
        else:
            agent_gen_durs.append(dur)
            if valid_st:
                if round_relay_all_fast:
                    agent_fast_relay_durs.append(dur)
                else:
                    agent_stoch_relay_durs.append(dur)
            else:
                agent_single_durs.append(dur)

    def _median(vals: Sequence[float]) -> float:
        ordered = sorted(vals)
        mid = len(ordered) // 2
        return ordered[mid] if len(ordered) % 2 == 1 else 0.5 * (ordered[mid - 1] + ordered[mid])

    def _amortized_waves(raw_waves: int) -> float:
        # For <=2 waves (e.g. c>=8), preserve exact worst-case wave count. For deeper queues
        # (low concurrency such as c=4 on T4 with 3-8 waves), model work-stealing pool amortization
        # (1 tail wave at 1.0x + interior waves at 0.55x) so multi-wave timeouts do not stack 3x too high.
        if raw_waves <= 2:
            return float(raw_waves)
        return 1.0 + 0.55 * float(raw_waves - 1)

    suite_obj = view.get("suite") if isinstance(view.get("suite"), Mapping) else {}
    suite_train = suite_obj.get("train") or ()
    eff_tasks = max(1, int(n_tasks) or len(suite_train) or 4)
    conc = max(1, int(config.concurrency))
    ev_s = float(config.evolver_minutes) * 60.0
    eff_ev_s = (
        min(ev_s, max(0.35 * ev_s, _median(obs_ev_durs[-6:])))
        if len(obs_ev_durs) >= 2
        else ev_s
    )

    if fast_track_expected:
        if ft_durs:
            return round(_median(ft_durs[-3:]), 1)
        if obs_ft_ep_durs:
            ft_med = _median(obs_ft_ep_durs[-16:])
            ft_waves = max(1, math.ceil((eff_tasks * (max(1, int(config.candidates)) + 1)) / conc))
            ft_eval_est = min(1800.0, max(120.0, ft_waves * ft_med))
            return round(max(300.0, min(2400.0, eff_ev_s * 0.5) + ft_eval_est), 1)
        return round(max(300.0, min(1800.0, eff_ev_s * 0.5) + 180.0), 1)

    reps = max(1, int(config.repeats))
    stages = max(1, int(config.stages))
    cfg_ep_s = float(config.minutes) * 60.0
    if len(obs_agent_ep_durs) >= 2:
        med_ep_s = min(1.25 * cfg_ep_s, max(0.25 * cfg_ep_s, _median(obs_agent_ep_durs[-16:])))
    else:
        med_ep_s = cfg_ep_s

    if generation == 0:
        waves_g0 = max(1, math.ceil((eff_tasks * reps) / conc))
        analytical_lb = _amortized_waves(waves_g0) * med_ep_s
        trailing = gen0_dur if gen0_dur is not None else 0.0
        return round(max(trailing, analytical_lb), 1)

    if stage_fast is not None:
        eff_stage_fast = bool(stage_fast)
    elif config.template_fast_track:
        eff_stage_fast = True
    elif last_relay_all_fast is not None:
        eff_stage_fast = bool(last_relay_all_fast)
    else:
        eff_stage_fast = bool(config.auto_fast_track)

    inc_arm = 0 if config.reuse_incumbent else 1
    if stages > 1:
        final_cands = effective_relay_finalists(
            config.candidates, tasks=eff_tasks, test="signed_rank", confidence=0.95
        )
        if eff_stage_fast:
            relay_ep_s = stages * min(300.0, max(60.0, 20.0 * eff_tasks))
        else:
            batch = effective_relay_batch(eff_tasks, total_stages=stages, batch_size=config.relay_batch)
            relay_cands = effective_relay_candidates(
                config.candidates, config.relay_candidates, beam_width=config.beam_width
            )
            relay_waves = max(1, math.ceil((batch * relay_cands) / conc))
            relay_ep_s = stages * _amortized_waves(relay_waves) * med_ep_s
    else:
        final_cands = max(1, int(config.candidates))
        relay_ep_s = 0.0
    outer_waves = max(1, math.ceil((eff_tasks * reps * (final_cands + inc_arm)) / conc))
    outer_ep_s = _amortized_waves(outer_waves) * med_ep_s
    analytical_wave_lb = eff_ev_s + relay_ep_s + outer_ep_s

    if stages > 1:
        if eff_stage_fast:
            mode_agent_durs = (
                agent_fast_relay_durs
                if agent_fast_relay_durs
                else (agent_single_durs if agent_stoch_relay_durs else agent_gen_durs)
            )
        else:
            mode_agent_durs = agent_stoch_relay_durs or agent_gen_durs
    else:
        mode_agent_durs = agent_single_durs or agent_gen_durs
    if mode_agent_durs:
        trailing_med = _median(mode_agent_durs[-3:])
        if len(mode_agent_durs) >= 2:
            # With >=2 observed active rounds in this mode, trust observed durations with a bounded
            # safety margin instead of letting an uncalibrated worst-case wave stack inflate by 2-3x.
            capped_lb = min(analytical_wave_lb, max(trailing_med * 1.25, eff_ev_s + med_ep_s))
            return round(max(trailing_med, capped_lb), 1)
        return round(max(trailing_med, analytical_wave_lb), 1)
    if gen0_dur is not None:
        return round(max(gen0_dur + eff_ev_s, analytical_wave_lb), 1)
    return round(analytical_wave_lb, 1)


def _latest_voi_reprobe(
    view: Mapping[str, Any],
    *,
    incumbent: str | None = None,
) -> Mapping[str, Any] | None:
    """Return the most recent ``voi_reprobe_checked`` record (optionally filtered to ``incumbent``)."""

    probes = view.get("voi_reprobes")
    if not isinstance(probes, Sequence) or isinstance(probes, (str, bytes)):
        return None
    best: Mapping[str, Any] | None = None
    best_gen = -1
    for item in probes:
        if not isinstance(item, Mapping):
            continue
        gen = int(item.get("generation") or 0)
        if gen <= 0:
            continue
        if incumbent and item.get("incumbent") and str(item.get("incumbent")) != incumbent:
            continue
        if gen >= best_gen:
            best_gen = gen
            best = item
    return best


def _fast_track_drift_since_last_agent_voi(
    view: Mapping[str, Any],
) -> tuple[int, float, int | None, bool]:
    """Count finished fast-track rounds and cumulative adopted fast-track gain since the last agent-episode round
    or lightweight ``voi_reprobe_checked`` event.

    Returns ``(ft_rounds, cumulative_ft_gain, last_agent_gen, last_agent_has_tattr)``.
    """

    last_reprobe = _latest_voi_reprobe(view)
    reprobe_gen = int(last_reprobe.get("generation") or 0) if last_reprobe is not None else 0
    ft_rounds = 0
    cumulative_gain = 0.0
    last_agent_gen: int | None = None
    last_agent_has_tattr = False
    for round_ in reversed(finished_rounds(view)):
        gen = int(round_.get("generation") or 0)
        if reprobe_gen > 0 and gen < reprobe_gen:
            last_agent_gen = reprobe_gen
            last_agent_has_tattr = True
            break
        scale = round_eval_scale(round_)
        plan_ft = bool((round_.get("plan") or {}).get("fast_track"))
        eps = [e for e in (round_.get("episodes") or ()) if usable(e)]
        is_ft = (
            gen > 0
            and (
                scale == EVAL_SCALE_TEMPLATE
                or plan_ft
                or (bool(eps) and all(bool(e.get("fast_track")) for e in eps))
            )
        )
        if is_ft:
            ft_rounds += 1
            adopted_name = round_.get("adopted")
            if adopted_name:
                round_delta: float | None = None
                for cand in round_.get("candidates") or ():
                    if isinstance(cand, Mapping) and cand.get("name") == adopted_name:
                        dec = cand.get("decision")
                        if isinstance(dec, Mapping):
                            round_delta = finite_float(dec.get("delta"))
                        break
                if round_delta is None:
                    round_delta = finite_float(round_.get("adoption_delta") or round_.get("delta"))
                if round_delta is None and eps:
                    c_scores = [
                        sc for e in eps
                        if e.get("role") == "candidate"
                        and e.get("candidate") == adopted_name
                        and (sc := finite_float(e.get("score"))) is not None
                    ]
                    i_scores = [
                        sc for e in eps
                        if e.get("role") == "incumbent"
                        and (sc := finite_float(e.get("score"))) is not None
                    ]
                    if c_scores and i_scores:
                        round_delta = (sum(c_scores) / len(c_scores)) - (sum(i_scores) / len(i_scores))
                if round_delta is not None and round_delta > 0.0:
                    cumulative_gain += round_delta
            continue
        agent_eps = [e for e in _round_agent_episodes(round_) if usable(e)]
        if scale == EVAL_SCALE_EPISODE or agent_eps:
            last_agent_gen = gen
            last_agent_has_tattr = bool(round_.get("template_attribution"))
            break
    if reprobe_gen > 0 and last_agent_gen is None:
        last_agent_gen = reprobe_gen
        last_agent_has_tattr = True
    return ft_rounds, round(cumulative_gain, 6), last_agent_gen, last_agent_has_tattr


def _voi_reprobe_due(
    view: Mapping[str, Any],
    *,
    max_episode_seconds: float | None = None,
    has_voi: bool | None = None,
) -> tuple[bool, str]:
    """Bounded periodic VOI re-probe trigger preventing indefinite Gen-1 fast-track lock-in.

    Triggers an agent-episode VOI check round when finished fast-track rounds since the last agent VOI
    measurement reach ``VOI_REPROBE_INTERVAL`` (or cumulative fast-track adopted gain reaches
    ``VOI_REPROBE_CUMULATIVE_GAIN``), while still respecting ``_fast_track_stall_reset_blocked``.
    """

    ft_rounds, ft_gain, _last_gen, last_has_tattr = _fast_track_drift_since_last_agent_voi(view)
    use_voi_interval = bool(has_voi) if has_voi is not None else last_has_tattr
    interval = VOI_REPROBE_INTERVAL if use_voi_interval else (VOI_REPROBE_INTERVAL + 1)
    reason = ""
    if ft_rounds >= interval:
        reason = f"fast_track_rounds={ft_rounds}>={interval}"
    elif ft_rounds >= 2 and ft_gain >= VOI_REPROBE_CUMULATIVE_GAIN:
        reason = f"fast_track_gain={ft_gain:+.4f}>={VOI_REPROBE_CUMULATIVE_GAIN:+.4f}"
    if not reason:
        return False, ""
    blocked, _med_s = _fast_track_stall_reset_blocked(view, max_episode_seconds=max_episode_seconds)
    if blocked:
        return False, ""
    return True, reason


def _paired_bootstrap_ucb95(
    values: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 20260401,
) -> float:
    """Deterministic, permutation-invariant paired bootstrap 95% upper confidence bound on unclipped lifts."""

    xs = np.sort(np.asarray([float(v) for v in values], dtype=np.float64))
    n = int(xs.size)
    if n == 0:
        return 0.0
    if n == 1:
        return float(xs[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(max(1, int(n_boot)), n))
    boot_means = xs[idx].mean(axis=1)
    return float(np.quantile(boot_means, 0.95))


def _huber_location(values: Sequence[float], *, min_scale: float = 0.01, c: float = 1.345) -> float:
    """Outlier-resistant Huber M-estimator location over task lifts ``values`` (no external deps)."""

    xs = [float(v) for v in values if is_finite(v)]
    n = len(xs)
    if n == 0:
        return 0.0
    xs_sorted = sorted(xs)
    mid = n // 2
    med = xs_sorted[mid] if n % 2 == 1 else 0.5 * (xs_sorted[mid - 1] + xs_sorted[mid])
    if n <= 2:
        return sum(xs) / n
    abs_dev = sorted(abs(x - med) for x in xs)
    mad = abs_dev[mid] if n % 2 == 1 else 0.5 * (abs_dev[mid - 1] + abs_dev[mid])
    scale = max(float(min_scale), 1.4826 * mad)
    k = c * scale
    mu = med
    for _ in range(15):
        num = 0.0
        den = 0.0
        for x in xs:
            r = abs(x - mu)
            w = 1.0 if r <= k else (k / r)
            num += w * x
            den += w
        if den <= 0.0:
            break
        nxt = num / den
        if abs(nxt - mu) <= 1e-9:
            mu = nxt
            break
        mu = nxt
    return float(mu)


def _trimmed_mean(values: Sequence[float]) -> float:
    """Symmetric 1-from-each-end trimmed mean for ``n >= 4`` (median for smaller ``n``)."""

    xs = sorted(float(v) for v in values if is_finite(v))
    n = len(xs)
    if n == 0:
        return 0.0
    if n >= 4:
        core = xs[1:-1]
        return float(sum(core) / len(core))
    mid = n // 2
    return xs[mid] if n % 2 == 1 else 0.5 * (xs[mid - 1] + xs[mid])


def _group_task_overs(task_overs: Mapping[str, float]) -> dict[str, dict[str, Any]]:
    """Aggregate per-domain/per-dataset VOI summaries across multi-task suites."""

    if len(task_overs) < 4:
        return {}
    by_domain: dict[str, list[float]] = {}
    for tid, ov in task_overs.items():
        dom = tid.split(".", 1)[0] if "." in tid else tid.partition(":")[0]
        by_domain.setdefault(dom, []).append(float(ov))
    buckets = by_domain if len(by_domain) >= 2 else {}
    if not buckets:
        by_ds: dict[str, list[float]] = {}
        for tid, ov in task_overs.items():
            ds = tid.partition(":")[0]
            by_ds.setdefault(ds, []).append(float(ov))
        if len(by_ds) >= 2:
            buckets = by_ds
    out: dict[str, dict[str, Any]] = {}
    for gname, vals in sorted(buckets.items()):
        if len(vals) < 2:
            continue
        svals = sorted(vals)
        mid = len(svals) // 2
        med = svals[mid] if len(svals) % 2 == 1 else 0.5 * (svals[mid - 1] + svals[mid])
        out[gname] = {
            "n": len(vals),
            "mean_over": sum(vals) / len(vals),
            "median_over": med,
            "huber_over": _huber_location(vals),
            "pos_count": sum(1 for v in vals if v > 0.0),
        }
    return out


def _any_domain_has_positive_voi(group_voi: Mapping[str, Mapping[str, Any]] | None, min_delta: float) -> bool:
    """True when any multi-task domain/group exhibits consistent positive agent upside over template."""

    if not isinstance(group_voi, Mapping) or not group_voi:
        return False
    thresh = max(0.0, float(min_delta))
    for gdata in group_voi.values():
        if not isinstance(gdata, Mapping):
            continue
        gn = int(gdata.get("n") or 0)
        if gn < 2:
            continue
        g_med = finite_float(gdata.get("median_over"))
        g_hub = finite_float(gdata.get("huber_over"))
        g_pos = int(gdata.get("pos_count") or 0)
        if (
            g_med is not None
            and g_hub is not None
            and g_med >= thresh - 1e-12
            and g_hub >= thresh - 1e-12
            and g_pos >= math.ceil(0.75 * gn)
        ):
            return True
    return False


def _resolve_voi_probe_target(
    *,
    gate_policy: GatePolicy | None,
    require_probes: bool | None,
    min_probe_pass_rate: float | None,
    incumbent_probe_rate: float | None,
    incumbent_is_naive_template: bool,
) -> float | None:
    """Resolve candidate-arm saturation probe target strictly via ``GatePolicy.effective_probe_target``."""

    if gate_policy is not None:
        policy = gate_policy
    elif require_probes is False:
        return None
    elif min_probe_pass_rate is not None:
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=float(min_probe_pass_rate))
    elif require_probes is True:
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=None)
    else:
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=CALIBRATED_PROBE_FLOOR)
    return policy.effective_probe_target(
        incumbent_pass_rate=incumbent_probe_rate,
        incumbent_episode_pass_rate=incumbent_probe_rate,
        incumbent_is_naive_template=incumbent_is_naive_template,
        mode="outer",
    )


def _recent_template_attribution_voi(
    view: Mapping[str, Any],
    *,
    min_tasks: int = 2,
    min_episodes: int = 1,
    require_probes: bool | None = None,
    min_probe_pass_rate: float | None = None,
    gate_policy: GatePolicy | None = None,
) -> dict[str, Any] | None:
    """Compute sign-honest paired Value-of-Information (VOI) statistics over unclipped per-task
    ``episode_over_template`` gains from the most recent finished agent round(s) measuring the incumbent.

    Returns ``{"n", "n_episodes", "mean_tpl", "mean_over", "se", "ucb", "boot_ucb", "max_over", "keep_rate"}``
    (plus robust location & candidate-arm summaries) or ``None`` when fewer than ``min_tasks`` paired tasks
    or fewer than ``min_episodes`` usable arm episodes are available.
    """

    incumbent = view.get("incumbent")
    for round_ in reversed(view.get("rounds") or ()):
        if not round_.get("finished"):
            continue
        agents = _round_agent_episodes(round_)
        if not agents:
            continue
        tattr = round_.get("template_attribution")
        arms = (tattr or {}).get("arms") if isinstance(tattr, Mapping) else None
        if not isinstance(arms, Mapping) or not arms:
            continue
        target_arm: Mapping[str, Any] | None = None
        matched_harness: str | None = None
        for wanted in (incumbent, round_.get("incumbent_after")):
            if not wanted:
                continue
            for adata in arms.values():
                if isinstance(adata, Mapping) and adata.get("harness") == wanted:
                    target_arm = adata
                    matched_harness = str(wanted)
                    break
            if target_arm is not None:
                break
        if target_arm is None:
            continue
        tasks_map = target_arm.get("tasks")
        if not isinstance(tasks_map, Mapping):
            continue
        usable_eps = [e for e in agents if usable(e)]
        arm_eps = [e for e in usable_eps if matched_harness and e.get("harness") == matched_harness] or usable_eps
        tpl_scores: list[float] = []
        ep_overs: list[float] = []
        task_over_map: dict[str, float] = {}
        pooled_ep_count = 0
        pooled_scored_start = 0
        pooled_tasks_with_ep_count = 0
        pooled_tasks_with_start_count = 0
        for tid_raw, tdata in tasks_map.items():
            if not isinstance(tdata, Mapping):
                continue
            tpl = tdata.get("template")
            if not isinstance(tpl, Mapping) or tpl.get("status") not in ("ok", "drift"):
                continue
            t_sc = tpl.get("score")
            if isinstance(t_sc, bool) or not isinstance(t_sc, (int, float)) or not math.isfinite(t_sc):
                continue
            over = tdata.get("episode_over_template")
            if over is None:
                ep_m = tdata.get("episode_mean")
                if not isinstance(ep_m, bool) and isinstance(ep_m, (int, float)) and math.isfinite(ep_m):
                    over = float(ep_m) - float(t_sc)
            if isinstance(over, bool) or not isinstance(over, (int, float)) or not math.isfinite(over):
                continue
            tpl_scores.append(float(t_sc))
            ep_overs.append(float(over))
            task_over_map[str(tid_raw)] = float(over)
            ec = tdata.get("episode_count")
            if isinstance(ec, int) and not isinstance(ec, bool) and ec > 0:
                pooled_ep_count += ec
                pooled_tasks_with_ep_count += 1
                sc = tdata.get("scored_start_count")
                if isinstance(sc, int) and not isinstance(sc, bool) and sc >= 0:
                    pooled_scored_start += min(sc, ec)
                    pooled_tasks_with_start_count += 1
        n = len(ep_overs)
        if n < max(1, int(min_tasks)):
            continue
        effective_n_episodes = max(len(arm_eps), pooled_ep_count)
        if effective_n_episodes < max(1, int(min_episodes)):
            continue
        mean_tpl = sum(tpl_scores) / n
        mean_over = sum(ep_overs) / n
        sorted_overs = sorted(ep_overs)
        mid_o = n // 2
        median_over = sorted_overs[mid_o] if n % 2 == 1 else 0.5 * (sorted_overs[mid_o - 1] + sorted_overs[mid_o])
        hl_over = _hodges_lehmann(ep_overs)
        huber_over = _huber_location(ep_overs)
        trimmed_over = _trimmed_mean(ep_overs)
        second_max_over = sorted_overs[-2] if n >= 2 else sorted_overs[0]
        group_voi = _group_task_overs(task_over_map)
        sat_task_share = sum(1 for x in ep_overs if x <= AUTO_FAST_TRACK_ROBUST_SAT_TASK_OVER + 1e-12) / n
        max_over = max(ep_overs)
        boot_ucb = _paired_bootstrap_ucb95(ep_overs)
        if n >= 2:
            var = sum((x - mean_over) ** 2 for x in ep_overs) / (n - 1)
            se = math.sqrt(max(0.0, var) / n)
            crit = _t_upper_crit_95(n - 1)
            ucb = mean_over + crit * se
        else:
            se = 0.0
            ucb = mean_over
        if (
            pooled_ep_count > len(arm_eps)
            and pooled_tasks_with_ep_count > 0
            and pooled_tasks_with_start_count == pooled_tasks_with_ep_count
        ):
            keep_rate: float | None = pooled_scored_start / pooled_ep_count
        elif arm_eps:
            keep_rate = sum(1 for e in arm_eps if e.get("scored_start")) / len(arm_eps)
        else:
            keep_rate = None

        # Extract incumbent probe pass rate (if probes ran on incumbent episodes) for candidate feasibility checks.
        inc_pr_by_task: dict[str, list[float]] = {}
        for e in arm_eps:
            pr_e = _entry_probe_pass_rate(e)
            if pr_e is not None:
                inc_pr_by_task.setdefault(str(e.get("task") or ""), []).append(pr_e)
        inc_probe_rate: float | None = (
            round(
                sum(sum(vs) / len(vs) for vs in inc_pr_by_task.values()) / len(inc_pr_by_task),
                4,
            )
            if inc_pr_by_task
            else None
        )

        # Inspect candidate arms in the same round for template_only candidate-arm saturation.
        cand_meta_by_name = {
            str(c.get("name") or ""): c
            for c in (round_.get("candidates") or ())
            if isinstance(c, Mapping) and c.get("name")
        }
        plan_cands_by_name = {
            str(c.get("name") or ""): c
            for c in ((round_.get("plan") or {}).get("candidates") or ())
            if isinstance(c, Mapping) and c.get("name")
        }
        best_cand_sat: dict[str, Any] | None = None
        for arm_label, arm_data in arms.items():
            if not isinstance(arm_data, Mapping) or arm_label == "incumbent":
                continue
            c_harness = str(arm_data.get("harness") or "")
            if matched_harness and c_harness == matched_harness:
                continue
            c_tmap = arm_data.get("tasks")
            if not isinstance(c_tmap, Mapping):
                continue
            c_tpls: list[float] = []
            c_overs: list[float] = []
            c_task_over_map: dict[str, float] = {}
            c_ep_cnt = 0
            c_kept_cnt = 0
            c_tasks_ep = 0
            c_tasks_kept = 0
            c_tmap_prs: list[float] = []
            for c_tid_raw, td in c_tmap.items():
                if not isinstance(td, Mapping):
                    continue
                c_tpl = td.get("template")
                if not isinstance(c_tpl, Mapping) or c_tpl.get("status") not in ("ok", "drift"):
                    continue
                c_sc = finite_float(c_tpl.get("score"))
                c_ov = finite_float(td.get("episode_over_template"))
                if c_ov is None:
                    c_em = finite_float(td.get("episode_mean"))
                    if c_em is not None and c_sc is not None:
                        c_ov = c_em - c_sc
                if c_sc is None or c_ov is None:
                    continue
                c_tpls.append(c_sc)
                c_overs.append(c_ov)
                c_task_over_map[str(c_tid_raw)] = float(c_ov)
                t_pr = finite_float(td.get("probe_pass_rate"))
                if t_pr is None:
                    t_pr = finite_float(c_tpl.get("probe_pass_rate"))
                if t_pr is None and isinstance(c_tpl.get("probes"), Mapping):
                    t_pr = finite_float(c_tpl["probes"].get("probe_pass_rate"))
                if t_pr is not None:
                    c_tmap_prs.append(max(0.0, min(1.0, float(t_pr))))
                ec = td.get("episode_count")
                if isinstance(ec, int) and not isinstance(ec, bool) and ec > 0:
                    c_ep_cnt += ec
                    c_tasks_ep += 1
                    sc = td.get("scored_start_count")
                    if isinstance(sc, int) and not isinstance(sc, bool) and sc >= 0:
                        c_kept_cnt += min(sc, ec)
                        c_tasks_kept += 1
            if len(c_overs) < max(1, int(min_tasks)):
                continue
            c_eps = [e for e in usable_eps if c_harness and e.get("harness") == c_harness]
            c_eff_eps = max(len(c_eps), c_ep_cnt)
            if c_eff_eps < max(1, int(min_episodes)):
                continue
            if c_ep_cnt >= len(c_eps) and c_tasks_ep > 0 and c_tasks_kept == c_tasks_ep:
                c_keep = c_kept_cnt / c_ep_cnt
            elif c_eps:
                c_keep = sum(1 for e in c_eps if e.get("scored_start")) / len(c_eps)
            else:
                continue
            c_sorted = sorted(c_overs)
            c_mid = len(c_sorted) // 2
            c_med = c_sorted[c_mid] if len(c_sorted) % 2 == 1 else 0.5 * (c_sorted[c_mid - 1] + c_sorted[c_mid])
            c_info_plan = plan_cands_by_name.get(str(arm_label)) or {}
            c_info_cand = cand_meta_by_name.get(str(arm_label)) or {}
            c_dec = c_info_cand.get("decision") if isinstance(c_info_cand.get("decision"), Mapping) else {}
            c_dec_reason = str(c_dec.get("reason") or "").lower()
            c_dec_gates = [str(g).lower() for g in (c_dec.get("gate_reasons") or ())]
            c_probe_failed = bool(
                c_dec.get("probe_feasible") is False
                or c_dec.get("probe_passed") is False
                or c_info_cand.get("probe_feasible") is False
                or c_info_cand.get("probe_passed") is False
                or "probe" in c_dec_reason
                or any("probe" in g for g in c_dec_gates)
            )
            c_probe_rate = finite_float(c_dec.get("probe_pass_rate"))
            if c_probe_rate is None:
                c_probe_rate = finite_float(c_info_cand.get("probe_pass_rate"))
            if c_probe_rate is None and c_eps:
                c_ep_pr_by_task: dict[str, list[float]] = {}
                for e in c_eps:
                    pr_e = _entry_probe_pass_rate(e)
                    if pr_e is not None:
                        c_ep_pr_by_task.setdefault(str(e.get("task") or ""), []).append(pr_e)
                if c_ep_pr_by_task:
                    c_probe_rate = round(
                        sum(sum(vs) / len(vs) for vs in c_ep_pr_by_task.values()) / len(c_ep_pr_by_task),
                        4,
                    )
            if c_probe_rate is None and c_tmap_prs:
                c_probe_rate = round(sum(c_tmap_prs) / len(c_tmap_prs), 4)
            if c_probe_rate is not None:
                c_probe_rate = max(0.0, min(1.0, float(c_probe_rate)))
            changes = c_info_cand.get("changes") or ()
            c_modified_tpl = any(
                str(ch.get("path") or "").startswith("template/")
                for ch in changes
                if isinstance(ch, Mapping)
            )
            if "template_only" in c_info_plan or "trivial_doc_edit" in c_info_plan:
                c_tpl_only = bool(c_info_plan.get("template_only") or c_info_plan.get("trivial_doc_edit"))
            elif "template_only" in c_info_cand or "trivial_doc_edit" in c_info_cand:
                c_tpl_only = bool(c_info_cand.get("template_only") or c_info_cand.get("trivial_doc_edit"))
            else:
                c_tpl_only = bool(changes) and all(
                    str(ch.get("path") or "").startswith("template/")
                    for ch in changes
                    if isinstance(ch, Mapping)
                )
            cand_summary = {
                "label": str(arm_label),
                "harness": c_harness,
                "n": len(c_overs),
                "n_episodes": c_eff_eps,
                "mean_tpl": sum(c_tpls) / len(c_tpls),
                "min_tpl": min(c_tpls),
                "mean_over": sum(c_overs) / len(c_overs),
                "median_over": c_med,
                "huber_over": _huber_location(c_overs),
                "boot_ucb": _paired_bootstrap_ucb95(c_overs),
                "max_over": max(c_overs),
                "ep_overs": list(c_overs),
                "group_voi": _group_task_overs(c_task_over_map),
                "sat_task_share": sum(1 for x in c_overs if x <= AUTO_FAST_TRACK_ROBUST_SAT_TASK_OVER + 1e-12)
                / len(c_overs),
                "keep_rate": c_keep,
                "template_only": c_tpl_only,
                "modified_template": bool(c_tpl_only or c_modified_tpl),
                "probe_pass_rate": c_probe_rate,
                "probe_failed": c_probe_failed,
                "incumbent_probe_pass_rate": inc_probe_rate,
            }
            rank_probe_bar = _resolve_voi_probe_target(
                gate_policy=gate_policy,
                require_probes=require_probes,
                min_probe_pass_rate=min_probe_pass_rate,
                incumbent_probe_rate=inc_probe_rate,
                incumbent_is_naive_template=(mean_tpl <= WEAK_START_THRESHOLD),
            )
            cand_probe_rank_ok = (not c_probe_failed) and (
                rank_probe_bar is None or c_probe_rate is None or c_probe_rate + 1e-9 >= rank_probe_bar
            )
            cand_is_sat = (
                cand_probe_rank_ok
                and cand_summary["min_tpl"] > 0.0
                and cand_summary["mean_over"] <= AUTO_FAST_TRACK_ROBUST_SAT_TASK_OVER
            )
            cand_sat_rank = (
                1 if cand_probe_rank_ok else 0,
                1 if cand_is_sat else 0,
                round(cand_summary["mean_tpl"], 6),
            )
            if best_cand_sat is not None:
                b_pr = finite_float(best_cand_sat.get("probe_pass_rate"))
                b_p_ok = (not bool(best_cand_sat.get("probe_failed"))) and (
                    rank_probe_bar is None or b_pr is None or b_pr + 1e-9 >= rank_probe_bar
                )
                b_sat = (
                    b_p_ok
                    and best_cand_sat["min_tpl"] > 0.0
                    and best_cand_sat["mean_over"] <= AUTO_FAST_TRACK_ROBUST_SAT_TASK_OVER
                )
                best_sat_rank = (1 if b_p_ok else 0, 1 if b_sat else 0, round(best_cand_sat["mean_tpl"], 6))
            else:
                best_sat_rank = (-1, -1, -math.inf)
            if best_cand_sat is None or cand_sat_rank > best_sat_rank:
                best_cand_sat = cand_summary

        ft_rounds, ft_gain, _last_agent_gen, _last_tattr = _fast_track_drift_since_last_agent_voi(view)
        src_gen = int(round_.get("generation") or 0)
        matches_inc = bool(incumbent and matched_harness == incumbent)
        return {
            "n": n,
            "n_episodes": effective_n_episodes,
            "mean_tpl": mean_tpl,
            "mean_over": mean_over,
            "median_over": median_over,
            "hl_over": hl_over,
            "huber_over": huber_over,
            "trimmed_over": trimmed_over,
            "second_max_over": second_max_over,
            "group_voi": group_voi,
            "ep_overs": list(ep_overs),
            "sat_task_share": sat_task_share,
            "se": se,
            "ucb": ucb,
            "boot_ucb": boot_ucb,
            "max_over": max_over,
            "keep_rate": keep_rate,
            "candidate_saturation": best_cand_sat,
            "source_generation": src_gen,
            "matches_current_incumbent": matches_inc,
            "stale_fast_track_rounds": ft_rounds,
            "stale_fast_track_gain": ft_gain,
            "stale_reprobe_due": bool(
                ft_rounds >= VOI_REPROBE_INTERVAL
                or (ft_rounds >= 2 and ft_gain >= VOI_REPROBE_CUMULATIVE_GAIN)
            ),
        }
    return None


def _recent_template_attribution_saturated(
    view: Mapping[str, Any],
    *,
    min_tasks: int = 2,
    min_delta: float = AUTO_FAST_TRACK_DEFAULT_MIN_DELTA,
) -> tuple[bool, float, float]:
    """Sign-honest paired-bootstrap VOI saturation check: True when the incumbent template exceeds
    ``WEAK_START_THRESHOLD`` and the deterministic paired bootstrap 95% upper confidence bound ``boot_ucb``
    on unclipped per-task ``episode_over_template`` lifts falls strictly below ``min_delta``."""

    voi = _recent_template_attribution_voi(view, min_tasks=min_tasks)
    if voi is None:
        return False, 0.0, 0.0
    boot_ucb = float(voi.get("boot_ucb", voi["ucb"]))
    saturated = float(voi["mean_tpl"]) > WEAK_START_THRESHOLD and boot_ucb < float(min_delta)
    return saturated, float(voi["mean_tpl"]), float(voi["mean_over"])


def _recent_fast_track_median_seconds(view: Mapping[str, Any]) -> float | None:
    """Median single-task template evaluation duration (seconds) of the current incumbent in the latest finished
    fast-track round, or ``None`` if unavailable.

    Strictly matches the current ``incumbent`` harness (never leaking another harness's runtime) and includes
    timed-out incumbent fast-track episodes so a 100%-timeout slow template still triggers the runtime guard.
    """

    incumbent = view.get("incumbent")
    for round_ in reversed(view.get("rounds") or ()):
        if not round_.get("finished") or int(round_.get("generation") or 0) <= 0:
            continue
        raw_ft = [
            e for e in (round_.get("episodes") or ())
            if e.get("fast_track") and (usable(e) or e.get("status") == "timeout")
        ]
        if not raw_ft:
            continue
        if incumbent:
            inc_ft = [e for e in raw_ft if e.get("harness") == incumbent]
            if not inc_ft:
                continue
        else:
            inc_ft = [e for e in raw_ft if e.get("role") == "incumbent"] or raw_ft
        secs: list[float] = []
        for e in inc_ft:
            raw_s = e.get("seconds")
            if (
                isinstance(raw_s, bool)
                or not isinstance(raw_s, (int, float))
                or not math.isfinite(float(raw_s))
                or float(raw_s) <= 0.0
            ):
                raw_s = e.get("budget_seconds") if e.get("status") == "timeout" else None
            if (
                isinstance(raw_s, (int, float))
                and not isinstance(raw_s, bool)
                and math.isfinite(float(raw_s))
                and float(raw_s) > 0.0
            ):
                secs.append(float(raw_s))
        if secs:
            secs.sort()
            mid = len(secs) // 2
            return secs[mid] if len(secs) % 2 == 1 else 0.5 * (secs[mid - 1] + secs[mid])
    return None


def _fast_track_stall_reset_blocked(
    view: Mapping[str, Any], *, max_episode_seconds: float | None = None
) -> tuple[bool, float | None]:
    """Suppress a full-episode stall-reset probe when the incumbent template alone consumes >=50% of the episode
    wall budget, preventing an unbatched/slow template from causing widespread full-episode timeouts."""

    if max_episode_seconds is None or max_episode_seconds <= 0.0:
        return False, None
    med_s = _recent_fast_track_median_seconds(view)
    if med_s is not None and med_s >= FAST_TRACK_STALL_RESET_MAX_RUNTIME_SHARE * float(max_episode_seconds):
        return True, med_s
    return False, med_s


def _fast_track_stall_is_shrinkage(
    view: Mapping[str, Any],
    *,
    min_delta: float = AUTO_FAST_TRACK_DEFAULT_MIN_DELTA,
    min_rounds: int = 2,
) -> bool:
    """True when trailing unadopted fast-track rounds failed specifically due to local-to-holdout shrinkage
    (strong positive local smoke gain shrinking >50% into ``below_practical_delta`` / ``interval_crosses_zero``),
    indicating outer-loop local overfitting rather than unlocked inner-loop agent headroom."""

    shrinkage_rounds = 0
    for round_ in reversed(view.get("rounds") or ()):
        if not round_.get("finished") or int(round_.get("generation") or 0) <= 0:
            continue
        if round_.get("adopted"):
            break
        plan_ft = bool((round_.get("plan") or {}).get("fast_track"))
        eps = [e for e in (round_.get("episodes") or ()) if usable(e)]
        is_ft = plan_ft or (bool(eps) and all(bool(e.get("fast_track")) for e in eps))
        if not is_ft:
            break
        round_shrank = False
        for cand in round_.get("candidates") or ():
            if not isinstance(cand, Mapping):
                continue
            dec = cand.get("decision")
            if not isinstance(dec, Mapping):
                continue
            reason = str(dec.get("reason") or "")
            hold_d = finite_float(dec.get("delta"))
            if hold_d is None or reason not in ("below_practical_delta", "interval_crosses_zero"):
                continue
            smoke = cand.get("smoke")
            stasks = smoke.get("tasks") if isinstance(smoke, Mapping) else None
            if not isinstance(stasks, Mapping):
                continue
            loc_deltas: list[float] = []
            for tdata in stasks.values():
                if not isinstance(tdata, Mapping) or tdata.get("status") != "ok":
                    continue
                sc = finite_float(tdata.get("score"))
                isc = finite_float(tdata.get("incumbent_score"))
                if sc is not None and isc is not None:
                    loc_deltas.append(sc - isc)
            if len(loc_deltas) >= 2:
                loc_mean = sum(loc_deltas) / len(loc_deltas)
                if loc_mean >= float(min_delta) and hold_d < 0.5 * loc_mean:
                    round_shrank = True
                    break
        if round_shrank:
            shrinkage_rounds += 1
    return shrinkage_rounds >= max(1, int(min_rounds))


def _fast_track_stall_is_probe_blocked(
    view: Mapping[str, Any],
    *,
    min_rounds: int = 2,
) -> bool:
    """True when trailing unadopted fast-track rounds stalled due to deterministic counterfactual-probe or
    diagnostic hard-gate rejections (``probe_gate_failed`` / ``diagnostic_*``) rather than unlocked inner-loop
    agent headroom. Running 24 stochastic agent episodes cannot cure deterministic template probe failures."""

    probe_blocked_rounds = 0
    for round_ in reversed(view.get("rounds") or ()):
        if not round_.get("finished") or int(round_.get("generation") or 0) <= 0:
            continue
        if round_.get("adopted"):
            break
        plan_ft = bool((round_.get("plan") or {}).get("fast_track"))
        eps = [e for e in (round_.get("episodes") or ()) if usable(e)]
        is_ft = plan_ft or (bool(eps) and all(bool(e.get("fast_track")) for e in eps))
        if not is_ft:
            break
        cands = [c for c in (round_.get("candidates") or ()) if isinstance(c, Mapping)]
        if not cands:
            continue
        saw_hard_gate_block = False
        saw_missing = False
        for cand in cands:
            dec = cand.get("decision")
            if not isinstance(dec, Mapping):
                continue
            reason = str(dec.get("reason") or "")
            if reason.startswith("missing_tasks"):
                saw_missing = True
                continue
            if (
                reason.startswith("probe_")
                or reason.startswith("diagnostic_")
                or bool(dec.get("probe_failures"))
                or bool(dec.get("diagnostic_violations"))
                or bool(dec.get("diagnostic_errors"))
            ):
                saw_hard_gate_block = True
        if saw_hard_gate_block and not saw_missing:
            probe_blocked_rounds += 1
    return probe_blocked_rounds >= max(1, int(min_rounds))


def _auto_fast_track_status(
    view: Mapping[str, Any],
    *,
    min_episodes: int = 8,
    max_episode_seconds: float | None = None,
    min_delta: float = AUTO_FAST_TRACK_DEFAULT_MIN_DELTA,
    task_cap: float | None = None,
    require_voi_evidence: bool = False,
    require_probes: bool | None = None,
    min_probe_pass_rate: float | None = None,
    gate_policy: GatePolicy | None = None,
    ignore_reprobe_due: bool = False,
    prior_ft_provenance: bool = False,
    expected_suite_tasks: int | None = None,
) -> tuple[bool, str]:
    """Outlier-robust, sign-honest VOI-based auto-fast-track gate on paired task lifts ``{d_i}`` over a
    non-naive template (``mean_tpl > WEAK_START_THRESHOLD = 0.05``):
    1) Paired deterministic bootstrap 95% upper bound ``boot_ucb < min_delta`` AND ``huber_over < min_delta``;
    2) Outlier-robust low-lift saturation: ``mean_over <= 0.25 * min_delta`` (or single-positive-outlier
       trimmed mean on ``n >= 6`` saturated suites), ``median_over <= 0.50 * min_delta``,
       ``huber_over < min_delta``, ``hl_over < min_delta``, and ``max_over < eff_task_cap``
       (or single-task outlier on ``n >= 6``);
    3) High-retention / candidate-arm saturation: ``eff_keep >= 0.85`` AND ``mean_over < 0.50 * min_delta`` AND
       ``huber_over <= 0.50 * min_delta`` (or stronger ``template_only`` candidate-arm saturation).

    Protects against both catastrophic negative-episode mean distortion (via Huber/per-domain VOI guards)
    and single-task positive-spike starvation on ``n >= 6`` saturated suites. When ``require_voi_evidence=True``
    (final generation), requires paired VOI attribution or fresh VOI re-probe confirmation rather than
    unattributed missing-attribution fallback."""

    eff_task_cap = (
        float(task_cap)
        if isinstance(task_cap, (int, float))
        and not isinstance(task_cap, bool)
        and math.isfinite(float(task_cap))
        and float(task_cap) > 0.0
        else AUTO_FAST_TRACK_DEFAULT_TASK_CAP
    )
    keep = _recent_template_keep_rate(dict(view), min_episodes=min_episodes)
    voi = _recent_template_attribution_voi(
        view,
        min_tasks=2,
        min_episodes=min_episodes,
        require_probes=require_probes,
        min_probe_pass_rate=min_probe_pass_rate,
        gate_policy=gate_policy,
    )
    latest_reprobe = _latest_voi_reprobe(view, incumbent=str(view.get("incumbent") or "") or None)
    last_agent_round_gen = max(
        (
            int(r.get("generation") or 0)
            for r in finished_rounds(view)
            if round_eval_scale(r) == EVAL_SCALE_EPISODE or bool([e for e in _round_agent_episodes(r) if usable(e)])
        ),
        default=-1,
    )
    reprobe_is_fresh = bool(
        latest_reprobe is not None and int(latest_reprobe.get("generation") or 0) > last_agent_round_gen
    )
    if reprobe_is_fresh and latest_reprobe is not None and bool(latest_reprobe.get("positive_voi")):
        return False, ""
    stalled = _trailing_unadopted_fast_track_rounds(view) >= FAST_TRACK_STALL_RESET
    runtime_guard = ""
    if stalled:
        blocked, med_s = _fast_track_stall_reset_blocked(view, max_episode_seconds=max_episode_seconds)
        if blocked:
            assert med_s is not None and max_episode_seconds is not None
            runtime_guard = (
                f"（且当前在任模板单任务耗时中位数 {med_s:.0f}s，已占单回合预算 {max_episode_seconds:.0f}s 的 "
                f"{med_s / max_episode_seconds:.0%}，为避免全回合探针大面积超时，保持快速通道并优先优化模板推理速度）"
            )
        elif (voi is not None or reprobe_is_fresh) and _fast_track_stall_is_shrinkage(view, min_delta=min_delta):
            runtime_guard = (
                "（近期快速通道未采纳源于本地→隐藏期缩水而非内循环空间回升，"
                "保持快速通道并请切换新模型族或正交特征方向）"
            )
        elif (voi is not None or reprobe_is_fresh) and _fast_track_stall_is_probe_blocked(view):
            runtime_guard = (
                "（近期快速通道未采纳源于反事实探针或诊断硬门禁阻断而非内循环空间回升，"
                "保持快速通道并请优先修复模板探针或诊断合规率）"
            )
        elif reprobe_is_fresh and latest_reprobe is not None and not bool(latest_reprobe.get("positive_voi")):
            runtime_guard = (
                "（轻量在任 VOI 探针证实内循环相对模板无正向空间，保持确定性快速通道）"
            )
        else:
            return False, ""
    if not ignore_reprobe_due:
        reprobe_due, _reprobe_reason = _voi_reprobe_due(
            view, max_episode_seconds=max_episode_seconds, has_voi=(voi is not None or reprobe_is_fresh)
        )
        if reprobe_due:
            return False, ""
    if reprobe_is_fresh and latest_reprobe is not None and not bool(latest_reprobe.get("positive_voi")):
        rp_over = finite_float(latest_reprobe.get("mean_over"))
        rp_keep = finite_float(latest_reprobe.get("scored_start_rate"))
        rp_tpl = finite_float(latest_reprobe.get("mean_tpl"))
        rp_near = min(AUTO_FAST_TRACK_NEAR_ZERO_OVER, 0.1 * float(min_delta))
        if (rp_over is not None and rp_over <= rp_near) or (
            rp_keep is not None and rp_keep >= VOI_REPROBE_FAST_TRACK_KEEP
        ):
            over_txt = f"{rp_over:+.4f}" if rp_over is not None else "n/a"
            keep_txt = f"{rp_keep:.0%}" if rp_keep is not None else "n/a"
            tpl_txt = f"{rp_tpl:+.4f}" if rp_tpl is not None else "n/a"
            return (
                True,
                f"轻量在任 VOI 探针已复核（模板固定分 {tpl_txt}，智能体净增 {over_txt}，"
                f"起始模板评分率 {keep_txt}），内循环无新增空间，保持确定性快速通道{runtime_guard}",
            )
    if voi is not None:
        voi_n_eps = int(voi.get("n_episodes") or 0)
        if voi_n_eps < max(1, int(min_episodes)):
            return False, ""
        eff_keep = (
            min(keep, float(voi["keep_rate"]))
            if voi.get("keep_rate") is not None
            else keep
        )
        boot_ucb = float(voi.get("boot_ucb", voi["ucb"]))
        mean_tpl = float(voi["mean_tpl"])
        mean_over = float(voi["mean_over"])
        median_over = float(voi.get("median_over", mean_over))
        hl_over = finite_float(voi.get("hl_over"))
        huber_over = float(voi.get("huber_over", mean_over))
        trimmed_over = float(voi.get("trimmed_over", mean_over))
        second_max_over = finite_float(voi.get("second_max_over"))
        group_voi = voi.get("group_voi") if isinstance(voi.get("group_voi"), Mapping) else None
        sat_task_share = float(voi.get("sat_task_share") or 0.0)
        n_voi = int(voi.get("n") or 0)
        max_over = float(voi.get("max_over", mean_over))
        non_naive_tpl = mean_tpl > WEAK_START_THRESHOLD
        inc_domain_has_voi = _any_domain_has_positive_voi(group_voi, float(min_delta))
        # When unlocking Gen-1 fast-track on a 1-rep warm-start rollover (n_episodes < 8) via verified parent
        # fast-track provenance, strictly require full suite coverage and 0 tasks with >= min_delta positive VOI.
        if prior_ft_provenance and voi_n_eps < 8:
            if expected_suite_tasks is not None and n_voi < int(expected_suite_tasks):
                return False, ""
            if max_over >= float(min_delta) or not non_naive_tpl or inc_domain_has_voi:
                return False, ""
            runtime_guard = f"{runtime_guard}（已继承父代快通谱系并通过本代 1-rep 零正向 VOI 复核）"
        # Resistant to a single moderate lucky spike (< eff_task_cap) on 1 of >=6 tasks when the rest of the
        # suite is flat-saturated (while strictly preserving max_over < eff_task_cap so genuine >=task_cap
        # single-task agent headroom is never suppressed).
        single_pos_outlier_ok = bool(
            n_voi >= 6
            and eff_keep >= 0.75
            and max_over < eff_task_cap
            and second_max_over is not None
            and second_max_over <= 0.50 * float(min_delta) + 1e-12
            and median_over <= 0.25 * float(min_delta) + 1e-12
            and (hl_over is None or hl_over <= 0.50 * float(min_delta) + 1e-12)
            and huber_over <= 0.50 * float(min_delta) + 1e-12
            and trimmed_over <= 0.25 * float(min_delta) + 1e-12
            and sat_task_share >= 0.75 - 1e-9
        )
        max_over_ok = max_over < eff_task_cap
        # Rule 1: Paired deterministic bootstrap 95% upper bound on unclipped task lifts < min_delta
        if (
            non_naive_tpl
            and not inc_domain_has_voi
            and boot_ucb < float(min_delta)
            and huber_over < float(min_delta)
        ):
            return (
                True,
                f"上一代 {eff_keep:.0%} 的回合按起始模板评分，且在任模板固定分 {mean_tpl:+.4f}、"
                f"智能体相对模板净增 {mean_over:+.4f}"
                f"（配对 Bootstrap 95% UCB={boot_ucb:+.4f} < min_delta {float(min_delta):+.4f}），"
                f"内循环已饱和{runtime_guard}",
            )
        # Rule 2: Outlier-robust low-lift saturation (mean/trimmed, median, Huber, Hodges-Lehmann, and max/outlier)
        low_lift_loc_ok = (
            mean_over <= 0.25 * float(min_delta) + 1e-12
            or single_pos_outlier_ok
        )
        if (
            non_naive_tpl
            and not inc_domain_has_voi
            and low_lift_loc_ok
            and median_over <= 0.50 * float(min_delta) + 1e-12
            and huber_over < float(min_delta)
            and (hl_over is None or hl_over < float(min_delta))
            and max_over_ok
        ):
            return (
                True,
                f"上一代 {eff_keep:.0%} 的回合按起始模板评分，且在任模板固定分 {mean_tpl:+.4f}"
                f"（> {WEAK_START_THRESHOLD:.2f}）上智能体相对模板低增益饱和"
                f"（均值 {mean_over:+.4f}，Huber {huber_over:+.4f}，"
                f"中位 {median_over:+.4f} ≤ {0.50 * float(min_delta):+.4f}，"
                f"最大单任务净增 {max_over:+.4f}），"
                f"内循环已饱和{runtime_guard}",
            )
        # Rule 3a: High-retention saturation (Huber-guarded against single catastrophic negative episodes)
        if (
            non_naive_tpl
            and not inc_domain_has_voi
            and eff_keep >= AUTO_FAST_TRACK_FALLBACK_KEEP
            and (mean_over < 0.50 * float(min_delta) or single_pos_outlier_ok)
            and huber_over <= 0.50 * float(min_delta) + 1e-12
            and max_over_ok
        ):
            return (
                True,
                f"上一代 {eff_keep:.0%} 的回合按起始模板评分，且智能体相对模板净增 {mean_over:+.4f}"
                f"（Huber {huber_over:+.4f}，最大单任务净增 {max_over:+.4f}），"
                f"高留存内循环已饱和{runtime_guard}",
            )
        # Rule 3b: Stronger template_only candidate-arm saturation (unclipped, guarded on candidate's own domains)
        task_sat_tol = min(AUTO_FAST_TRACK_ROBUST_SAT_TASK_OVER, 0.4 * float(min_delta))
        median_sat_tol = min(AUTO_FAST_TRACK_ROBUST_SAT_MEDIAN, 0.2 * float(min_delta))
        cand_sat = voi.get("candidate_saturation")
        probes_disabled = (
            (gate_policy is not None and not gate_policy.require_probes)
            or (gate_policy is None and require_probes is False)
        )
        probes_explicitly_required = (
            (gate_policy is not None and gate_policy.require_probes)
            or (gate_policy is None and require_probes is True)
        )
        cand_probe_ok = True
        if isinstance(cand_sat, Mapping) and not probes_disabled:
            c_p_failed = bool(cand_sat.get("probe_failed"))
            c_p_rate = finite_float(cand_sat.get("probe_pass_rate"))
            inc_p_rate = finite_float(cand_sat.get("incumbent_probe_pass_rate"))
            if c_p_failed:
                cand_probe_ok = False
            elif c_p_rate is not None:
                req_probe_bar = _resolve_voi_probe_target(
                    gate_policy=gate_policy,
                    require_probes=require_probes,
                    min_probe_pass_rate=min_probe_pass_rate,
                    incumbent_probe_rate=inc_p_rate,
                    incumbent_is_naive_template=(not non_naive_tpl),
                )
                if req_probe_bar is not None and c_p_rate + 1e-9 < req_probe_bar:
                    cand_probe_ok = False
            elif probes_explicitly_required and inc_p_rate is not None:
                cand_probe_ok = False
        cand_over_tol = min(AUTO_FAST_TRACK_CAND_SAT_OVER, 0.2 * float(min_delta))
        cand_overs_seq = cand_sat.get("ep_overs") if isinstance(cand_sat, Mapping) else None
        cand_sat_share = (
            sum(1 for x in cand_overs_seq if float(x) <= task_sat_tol + 1e-12) / len(cand_overs_seq)
            if isinstance(cand_overs_seq, Sequence) and cand_overs_seq
            else (float(cand_sat.get("sat_task_share") or 0.0) if isinstance(cand_sat, Mapping) else 0.0)
        )
        cand_huber_3b = finite_float(cand_sat.get("huber_over")) if isinstance(cand_sat, Mapping) else None
        cand_boot_ucb_3b = finite_float(cand_sat.get("boot_ucb")) if isinstance(cand_sat, Mapping) else None
        cand_mean_over_3b = finite_float(cand_sat.get("mean_over")) if isinstance(cand_sat, Mapping) else None
        cand_median_over_3b = finite_float(cand_sat.get("median_over")) if isinstance(cand_sat, Mapping) else None
        cand_keep_3b = float(cand_sat.get("keep_rate") or 0.0) if isinstance(cand_sat, Mapping) else 0.0
        cand_keep_ok_3b = (
            cand_keep_3b >= AUTO_FAST_TRACK_CAND_SAT_KEEP
            or (
                cand_keep_3b >= AUTO_FAST_TRACK_MIN_KEEP - 1e-9
                and (cand_boot_ucb_3b is None or cand_boot_ucb_3b < float(min_delta))
                and (cand_huber_3b is None or cand_huber_3b <= cand_over_tol + 1e-12)
            )
            or (
                cand_boot_ucb_3b is not None
                and cand_boot_ucb_3b < float(min_delta)
                and cand_mean_over_3b is not None
                and cand_mean_over_3b <= 0.25 * float(min_delta) + 1e-12
                and cand_median_over_3b is not None
                and cand_median_over_3b <= 0.25 * float(min_delta) + 1e-12
            )
        )
        inc_overs_seq = voi.get("ep_overs") if isinstance(voi.get("ep_overs"), Sequence) else ()
        pooled_overs_3b = [
            float(x)
            for x in (*inc_overs_seq, *(cand_overs_seq or ()))
            if is_finite(x)
        ]
        if pooled_overs_3b:
            p_sorted = sorted(pooled_overs_3b)
            p_mid = len(p_sorted) // 2
            pooled_median_3b = (
                p_sorted[p_mid] if len(p_sorted) % 2 == 1 else 0.5 * (p_sorted[p_mid - 1] + p_sorted[p_mid])
            )
            pooled_trimmed_3b = _trimmed_mean(pooled_overs_3b)
            pooled_huber_3b = _huber_location(pooled_overs_3b)
        else:
            pooled_median_3b = mean_over
            pooled_trimmed_3b = trimmed_over
            pooled_huber_3b = huber_over
        inc_std_ok_3b = bool(mean_over < 2.0 * float(min_delta) and max_over < eff_task_cap)
        # Outlier-resistant Rule 3b VOI: on n >= 4 suites, a single lucky incumbent task spike
        # (>= eff_task_cap) cannot veto Rule 3b when trimmed/median/Huber incumbent lift AND pooled
        # incumbent+candidate VOI confirm agent saturation alongside candidate-arm keep_start dominance.
        inc_outlier_resistant_ok_3b = bool(
            non_naive_tpl
            and n_voi >= 4
            and not inc_domain_has_voi
            and (second_max_over is None or second_max_over < eff_task_cap)
            and trimmed_over < 1.5 * float(min_delta)
            and median_over < float(min_delta)
            and huber_over < 1.5 * float(min_delta)
            and bool(pooled_overs_3b)
            and pooled_trimmed_3b < float(min_delta)
            and pooled_huber_3b < float(min_delta)
            and pooled_median_3b <= 0.50 * float(min_delta) + 1e-12
        )
        # Warm-start parity floor: allow saturated template candidates comparable to a strong non-naive
        # incumbent (mean_tpl - min_delta) instead of trapping warm-start plateaus behind +0.5*min_delta.
        cand_tpl_floor_3b = (
            max(WEAK_START_THRESHOLD, mean_tpl - float(min_delta))
            if non_naive_tpl
            else max(WEAK_START_THRESHOLD, mean_tpl + 0.5 * float(min_delta))
        )
        if (
            isinstance(cand_sat, Mapping)
            and cand_probe_ok
            and bool(cand_sat.get("template_only") or cand_sat.get("modified_template"))
            and not _any_domain_has_positive_voi(cand_sat.get("group_voi"), float(min_delta))
            and int(cand_sat.get("n") or 0) >= 4
            and int(cand_sat.get("n_episodes") or 0) >= max(1, int(min_episodes))
            and float(cand_sat.get("mean_tpl") or 0.0) >= cand_tpl_floor_3b - 1e-12
            and cand_keep_ok_3b
            and float(cand_sat.get("mean_over") or 0.0) <= cand_over_tol + 1e-12
            and cand_sat_share >= AUTO_FAST_TRACK_ROBUST_SAT_TASK_SHARE - 1e-9
            and float(cand_sat.get("median_over") or 0.0) <= median_sat_tol + 1e-12
            and float(cand_sat.get("max_over") or 0.0) < eff_task_cap
            and (inc_std_ok_3b or inc_outlier_resistant_ok_3b)
        ):
            return (
                True,
                f"强候选模板（固定分 {float(cand_sat['mean_tpl']):+.4f}）留存率 {float(cand_sat['keep_rate']):.0%}"
                f" 且相对模板净增 {float(cand_sat['mean_over']):+.4f} ≤ {cand_over_tol:+.4f}"
                f"（联合抗离群 VOI Huber={pooled_huber_3b:+.4f}），"
                f"模板前沿内循环已饱和{runtime_guard}",
            )
        # Rule 3c: Cold-start naive-seed escape via empirical candidate-arm saturation.
        # Breaks the catch-22 where naive seed (mean_tpl <= 0.05) has huge incumbent mean_over (+0.20)
        # while a strong, all-positive candidate template (mean_tpl >= max(0.10, 0.85 * inc_agent_score))
        # empirically proves inner-loop agents add <= threshold over the candidate template.
        inc_agent_est = mean_tpl + mean_over
        cand_min_tpl = finite_float(cand_sat.get("min_tpl")) if isinstance(cand_sat, Mapping) else None
        cand_huber_over = (
            finite_float(cand_sat.get("huber_over"))
            if isinstance(cand_sat, Mapping)
            else None
        )
        cand_boot_ucb = (
            finite_float(cand_sat.get("boot_ucb"))
            if isinstance(cand_sat, Mapping)
            else None
        )
        cold_cand_over_cap = 0.50 * float(min_delta)
        cold_cand_sat_share = (
            sum(1 for x in cand_overs_seq if float(x) <= cold_cand_over_cap + 1e-12) / len(cand_overs_seq)
            if isinstance(cand_overs_seq, Sequence) and cand_overs_seq
            else cand_sat_share
        )
        cold_tpl_floor = max(
            BOOTSTRAP_STEPPING_STONE_MIN_SCORE,
            mean_tpl + BOOTSTRAP_STEPPING_STONE_MIN_SCORE,
            BOOTSTRAP_MAX_STEPS_MIN_AGENT_SHARE * inc_agent_est
            if inc_agent_est > BOOTSTRAP_MAX_STEPS_AGENT_BASELINE_FLOOR
            else 0.0,
        )
        if (
            not non_naive_tpl
            and isinstance(cand_sat, Mapping)
            and cand_probe_ok
            and bool(cand_sat.get("template_only") or cand_sat.get("modified_template"))
            and not _any_domain_has_positive_voi(cand_sat.get("group_voi"), float(min_delta))
            and int(cand_sat.get("n") or 0) >= 4
            and int(cand_sat.get("n_episodes") or 0) >= max(1, int(min_episodes))
            and float(cand_sat.get("mean_tpl") or 0.0) >= cold_tpl_floor - 1e-12
            and (cand_min_tpl is None or cand_min_tpl > 0.0)
            and float(cand_sat.get("keep_rate") or 0.0) >= AUTO_FAST_TRACK_MIN_KEEP - 1e-9
            and float(cand_sat.get("mean_over") or 0.0) <= cold_cand_over_cap + 1e-12
            and float(cand_sat.get("median_over") or 0.0) <= cold_cand_over_cap + 1e-12
            and (cand_huber_over is None or cand_huber_over <= cold_cand_over_cap + 1e-12)
            and (cand_boot_ucb is None or cand_boot_ucb < float(min_delta))
            and cold_cand_sat_share >= AUTO_FAST_TRACK_ROBUST_SAT_TASK_SHARE - 1e-9
            and float(cand_sat.get("max_over") or 0.0) < eff_task_cap
        ):
            return (
                True,
                f"朴素在任冷启动脱困：候选强模板（固定分 {float(cand_sat['mean_tpl']):+.4f}）"
                f"回合实证相对模板净增 {float(cand_sat['mean_over']):+.4f} ≤ {cold_cand_over_cap:+.4f}"
                f"（留存率 {float(cand_sat['keep_rate']):.0%}），切换至模板前沿确定性快速通道{runtime_guard}",
            )
        return False, ""
    # Small-sample / missing-attribution fallback (not sufficient on final generation when require_voi_evidence=True)
    if not require_voi_evidence and keep >= AUTO_FAST_TRACK_FALLBACK_KEEP:
        return True, f"上一代 {keep:.0%} 的回合按起始模板评分（无配对模板归因，按高留存回退触发）{runtime_guard}"
    return False, ""


def _is_sibling_overlap_warning(text: str) -> bool:
    """True when ``text`` is an intra-stage sibling-overlap / Bonferroni warning that becomes stale once
    relay finalists are filtered/promoted into the final round."""

    if not text:
        return False
    if "Bonferroni" in text or "分走同一代的检验力" in text or "原同段槽位" in text:
        return True
    if "共享较多模板骨架代码" in text:
        return True
    return bool(
        re.search(r"候选\s+\S+\s*(?:和|与)\s*(?:原同段槽位\s*)?[a-j](?![A-Za-z0-9_])", text)
        and any(tok in text for tok in ("重叠", "相同", "方向几乎一样", "功能正交", "冷启动放行提醒"))
    )


def _recompute_finalist_overlap_warnings(
    incumbent: Harness,
    promoted_finalists: Sequence[tuple[str, str, Harness]],
) -> dict[str, list[str]]:
    """Recompute pairwise sibling edit-overlap / Bonferroni warnings solely across the promoted finalists set.

    Single-finalist rounds (``len <= 1``) always return ``{}`` (zero Bonferroni split).
    """

    if len(promoted_finalists) <= 1:
        return {}
    inc_root = getattr(incumbent, "root", None)
    if not isinstance(inc_root, Path) or not inc_root.is_dir():
        return {}
    edits_by_name: dict[str, set[str]] = {}
    labels_by_name: dict[str, str] = {}
    for final_name, origin_label, harness_obj in promoted_finalists:
        labels_by_name[final_name] = origin_label
        h_root = getattr(harness_obj, "root", None)
        if not isinstance(h_root, Path) or not h_root.is_dir():
            continue
        with contextlib.suppress(OSError, ValueError):
            edits_by_name[final_name] = edit_lines(h_root, inc_root)
    if len(edits_by_name) <= 1:
        return {}
    out: dict[str, list[str]] = {}
    names = [fn for fn, _, _ in promoted_finalists if fn in edits_by_name]
    for name in names:
        mine = edits_by_name[name]
        if not mine:
            continue
        for other in names:
            if other == name:
                continue
            theirs = edits_by_name[other]
            if not theirs:
                continue
            share = edit_overlap(mine, theirs)
            if share >= SIMILAR_EDITS:
                out.setdefault(name, []).append(
                    f"候选 {name}（{labels_by_name[name]}） 和 候选 {other}（{labels_by_name[other]}） "
                    f"新增或改动的行有 {share:.0%} 相同：两个终审候选的方向高度重合，"
                    "会分走同一代的检验力（区间按候选数做 Bonferroni 调整）。"
                )
    return out


def _relay_template_keep_rate(completed_stages: Sequence[Mapping[str, Any]], *, min_episodes: int = 8) -> float:
    """Share of usable non-fast-track episodes in prior completed relay stages (whose candidate modified
    ``template/``) that genuinely finished (``status == 'finished'``) on their start template.

    Strictly excludes ``timeout`` and ``tool_loop_aborted`` fallbacks from genuine template retention.
    """

    all_usable: list[Mapping[str, Any]] = []
    finished_eps: list[Mapping[str, Any]] = []
    for stage in completed_stages:
        stage_cands = [c for c in (stage.get("candidates") or ()) if isinstance(c, Mapping)]
        if stage_cands:
            tpl_names: set[str] | None = {
                str(c.get("name") or "")
                for c in stage_cands
                if c.get("template_only")
                or any(str(ch.get("path") or "").startswith("template/") for ch in (c.get("changes") or ()))
            }
            if not tpl_names:
                continue
        else:
            tpl_names = None
        for entry in stage.get("episodes") or ():
            if (
                isinstance(entry, Mapping)
                and entry.get("role") == "candidate"
                and not entry.get("fast_track")
                and usable(entry)
                and (tpl_names is None or str(entry.get("candidate") or "") in tpl_names)
            ):
                all_usable.append(entry)
                if entry.get("status") == "finished":
                    finished_eps.append(entry)
    if len(finished_eps) < min_episodes or not all_usable:
        return 0.0
    return sum(1 for e in finished_eps if e.get("scored_start")) / len(all_usable)


__all__ = ["Evolution", "EvolveConfig", "HostFailure", "RunBusy", "RunStopped", "ServiceDown", "Snapshot", "State",
           "claim_resume", "classify_gpu_tier", "compute_holdout_verify_reserve_seconds", "detect_runtime_hardware",
           "estimate_upcoming_round_seconds", "finish_run", "measured_sources", "orchestration_sources", "owner",
           "parse_model_ring", "recommend_hardware_concurrency", "resolve_holdout_target_repeats", "result_of",
           "run_models", "seed_escape_confidence_split", "spent_by", "stale", "usable"]
