"""One-time verification of an evolution run's result: holdout tasks, then sealed periods.

* ``verify_holdout``: the starting and the final harness each run one episode
  on every holdout task of the suite (tasks no evolving agent ever saw), and
  the final version is compared with the starting one by the suite's gates.
  Each (harness, task, model and budget) exposure is registered in the ledger
  right before its episode starts, so a version meets a holdout task once per
  model and budget across all runs; a later verification of the same version
  under the same conditions reuses the recorded episode. An exposure whose
  episode failed for service reasons or on this machine, was interrupted or
  went stale may run again, and verifying a run again fills in exactly those.
* ``verify_sealed``: the programs those versions submitted are fitted on
  every row before ``validation`` (or ``final_test``) and streamed through
  it; ``final_test`` needs all of ``validation`` first. Nobody looked at these
  periods while the harness evolved, so they measure transfer forward in
  time. The plan is fixed before anything is judged: every version on every
  task of the suite (training and holdout tasks), and for each the programs
  of every replicate in the run's first look, or its latest finished round if
  no look was taken (a holdout task: its holdout episode). A harness is a
  policy whose episodes write different programs; its last replicate alone
  would stand for whichever replicate happened to be stored last. Each task's
  result is recorded program by program (``sealed_task``): an interrupted
  verification keeps what it finished, and only resumes unjudged programs of
  the frozen look. What the plan could not judge is listed (``missing``) and
  the record says whether it is ``complete``; verifying again fills in what
  has become possible since (a holdout task verified later), never what was
  judged.
* ``check_adoptions``: each adoption of a run against the version it
  replaced, on the training tasks' ``validation`` period, with the programs
  of the adopting round on both sides (every replicate; the replaced version's
  latest earlier round where it has none there). When the run enables it
  (``EvolveConfig.check_adoptions``, off by default since 0.4.0, because each
  check spends a look at ``validation`` on programs chosen by the adoption),
  the loop runs it after every adopting round. People read the result; the
  evolver never does, and ``final_test`` stays for the verification above.

A sealed stage is looked at once per (version, model and budget, task, stage)
across all runs (``look_key``): the model and budget the programs' episodes
ran with are part of what a version's result means, so a version verified
under other conditions gets a look of its own instead of reusing one that
measured something else (2026-10-29: the seed's 4-minute deepseek-v4-flash
programs stood in for its 8-minute pjlab ones in evo:9eca5239360b). Only
those explicit conditions open a new look: changing programs, guidance or
code does not, so the sealed periods cannot be reopened at will. A previous
look is usable only when it covers the planned episode and program
identities. Every program is checked against the digest it was scored with
before it is judged again (``trajectory.extract_submission``).

A run must have finished to be verified; a stopped one can be finished where
it is (``loop.finish_run``).
"""

from __future__ import annotations

import contextlib
import fcntl
import math
import shutil
import socket
import tarfile
import tempfile
import threading
import time
import uuid
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor
from concurrent.futures import CancelledError as FutureCancelledError
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass, field, is_dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..episodes.agent import Cancelled
from ..episodes.history import fold_episode
from ..episodes.judge import JUDGE_PROTOCOL as JUDGE_PROTOCOL
from ..episodes.judge import (
    file_digest,
    judge_program,
    judge_protocol_for,
    judge_steady,
    load_predictions,
    reference_scores,
    save_predictions,
    score_usable,
)
from ..episodes.models import (
    ArtifactError,
    ModelToolsContext,
    canonical_model_tools_conditions,
    get_artifact,
    scan_harness_model_tools,
    verify_artifact,
)
from ..episodes.outcome import classify_episode_outcome
from ..episodes.providers import canonical, is_quota_exhausted_error
from ..episodes.runner import EpisodeConfig, run_episode
from ..episodes.sandbox import discover_runtime, ecogym_home, scratch_root
from ..episodes.tools import ToolError, snapshot
from ..episodes.trajectory import ProgramMismatch, extract_submission
from ..episodes.workspace import LOCAL_STAGE, SCORED_STAGE
from ..evaluation.gates import extract_active_control_info
from ..evaluation.harness import Bench, Evaluation
from ..evaluation.probes import evaluate_diagnostics as _evaluate_raw_diagnostics
from ..evaluation.suite import TaskPair, compare_suite, summarize_diagnostics
from ..harness import HarnessError
from ..harness import resolve as resolve_harness
from ..kernel.canonical import digest
from ..kernel.ledger import Ledger
from ..protocol.partitions import SEALED_STAGES
from ..protocol.views import LeakageError, SealedAccess
from ..task.spec import task_spec
from ..task.suite import suite_spec
from .ancestry import ancestry
from .fold import SCORED_STATUSES, fold
from .lifecycle import ServiceDown, _booted_at, _pid_alive
from .loop import (
    COLD_START_NAIVE_LOCAL_SCORE,
    EPISODE_STAGGER_MAX_SECONDS,
    EPISODE_STAGGER_SECONDS,
    EvolveConfig,
    compute_holdout_verify_reserve_seconds,
    recent_run_excess_slow_wait_seconds,
    resolve_dispatch_concurrency,
    resolve_hardware_dispatch_cap,
    resolve_holdout_target_repeats,
)
from .records import is_zvp_compute_skip, source_incumbent_episode_id

HOLDOUT = "holdout"
SEALED = "sealed"
TEMPLATE_DIRECT = "template_direct"
TEMPLATE_EPISODE_PREFIX = "template:"
# ``error``: the host failed the episode (its agent crashed before any model call, the judge broke); nothing ran
RETRYABLE = ("infra_failed", "interrupted", "error")
CLAIM_GRACE = 600.0  # seconds: a claim this young with no episode yet belongs to a verifier that is starting it
HOLDOUT_STAGGER_SECONDS = EPISODE_STAGGER_SECONDS
HOLDOUT_STAGGER_MAX_SECONDS = EPISODE_STAGGER_MAX_SECONDS


def verification_status(missing: Sequence[dict[str, Any]], *, complete: bool) -> str:
    """Classify a verification outcome: ``verified``, ``unverifiable_no_program``, or ``incomplete``."""

    if complete and not missing:
        return "verified"
    if missing and all(item.get("reason") == "no_program" for item in missing):
        return "unverifiable_no_program"
    return "incomplete"


def exposure_key(bench: Bench, harness: str, stage: str, kind: str, *,
                 conditions: dict[str, Any] | None = None) -> str:
    """One version's look at one task's stage; ``conditions`` adds what else defines the measurement."""

    body = {"schema": "ecogym.harness-exposure/1", "kind": kind, "frame": bench.frame.digest,
            "task": bench.task.digest, "stage": stage, "interval": bench.partitions.intervals[stage],
            "harness": harness}
    if conditions:
        body["conditions"] = conditions
    return digest(body)


def holdout_conditions(config: EvolveConfig, *, require_probes: bool | None = None) -> dict[str, Any]:
    """The model and budget of a run's holdout episodes: part of their exposure, so a version verified under
    other conditions runs again instead of reusing an episode that measured something else (on 2026-11-01 the
    seed's 4-minute deepseek-v4-flash episode on Sonoma, from the smoke run, stood in an 8-minute pjlab one)."""

    model = canonical(config.model) if config.model else None
    cond = _selection_conditions({"model": model, "minutes": float(config.minutes), "tokens": int(config.tokens)},
                                 config.local_selection)
    mt = canonical_model_tools_conditions(config)
    if mt is not None:
        cond["model_tools"] = mt
    if require_probes is None:
        req = False
        if getattr(config, "suite", None):
            with contextlib.suppress(Exception):
                req = bool(getattr(getattr(suite_spec(config.suite), "gates", None), "require_probes", False))
    else:
        req = bool(require_probes)
    cond["require_probes"] = req
    return cond


def _selection_conditions(conditions: dict[str, Any], policy: str | None) -> dict[str, Any]:
    if policy:
        conditions["local_selection"] = policy
    return conditions


def conditions_of(record: dict[str, Any]) -> dict[str, Any]:
    """The model and budget an episode ran with (its folded record): what its program measured besides the
    harness. A sealed look is about a version under these conditions."""

    model = record.get("model")
    if model:
        with contextlib.suppress(ValueError):
            model = canonical(model)
    cond = _selection_conditions({"model": model or None, "minutes": float(record.get("minutes") or 0.0),
                                  "tokens": int(record.get("tokens") or 0)}, record.get("local_selection"))
    raw_mt = record.get("model_tools")
    if raw_mt is not None:
        mt = canonical_model_tools_conditions(raw_mt)
        if mt is not None:
            cond["model_tools"] = mt
    raw_rp = record.get("require_probes")
    if raw_rp is None and isinstance(record.get("context"), dict):
        raw_rp = record["context"].get("require_probes")
    if raw_rp is not None:
        cond["require_probes"] = bool(raw_rp)
    return cond


def _look_protocol(look: Look) -> str:
    return judge_protocol_for(bool((look.conditions or {}).get("model_tools")))


@dataclass(slots=True)
class Look:
    """One version's programs on one task: what a sealed stage judges, once per (version, conditions, task,
    stage). ``episodes`` are the episodes whose scored programs are judged, all run under ``conditions``."""

    label: str
    harness: str
    task: str
    episodes: tuple[str, ...]
    conditions: dict[str, Any] = field(default_factory=dict)
    program_digests: dict[str, str | None] = field(default_factory=dict)
    bench_identity: str | None = None
    mode: str = "episodes"

    def plan(self) -> dict[str, Any]:
        body = {"version": self.label, "harness": self.harness, "task": self.task, "conditions": self.conditions,
                "episodes": list(self.episodes), "program_digests": self.program_digests,
                "bench_identity": self.bench_identity}
        if self.mode != "episodes":
            body["mode"] = self.mode
        return body


def latest_fast_track(view: dict[str, Any], harness: str, *, until: int | None = None) -> dict[str, dict[str, Any]]:
    """Task -> latest usable fast-track template evaluation entry for ``harness`` in finished rounds."""

    found: dict[str, dict[str, Any]] = {}
    for round_ in view["rounds"]:
        if not round_.get("finished") or (until is not None and round_["generation"] > until):
            continue
        plan_fast = bool((round_.get("plan") or {}).get("fast_track"))
        here: dict[str, dict[str, Any]] = {}
        for entry in round_["episodes"]:
            if (entry.get("harness") == harness and entry.get("status") in SCORED_STATUSES
                    and score_usable(entry.get("score_status"), entry.get("score_rejudged"))
                    and (entry.get("fast_track") or plan_fast)):
                here[entry["task"]] = entry
        found.update(here)
    return found


def _template_direct_look(label: str, harness: str, task: str, *, expected_digest: str | None = None,
                          model_tools: dict[str, Any] | None = None) -> Look | None:
    """Build a deterministic ``template_direct`` sealed look from a resolved harness's ``template/`` directory."""

    try:
        resolved = resolve_harness(harness)
    except HarnessError:
        return None
    template_dir = resolved.root / "template"
    if not (template_dir / "predictor.py").is_file():
        return None
    mod_dir = resolved.root / "modules"
    harness_modules_dir = mod_dir if (mod_dir.is_dir() and not mod_dir.is_symlink()) else None
    try:
        with tempfile.TemporaryDirectory(prefix="ecogym-tpl-digest-") as tmp:
            actual = snapshot(template_dir, Path(tmp) / "template", harness_modules_dir=harness_modules_dir)
    except (ToolError, OSError):
        return None
    if expected_digest and actual != expected_digest:
        return None
    slot = f"{TEMPLATE_EPISODE_PREFIX}{harness}"
    cond: dict[str, Any] = {"mode": TEMPLATE_DIRECT}
    if model_tools is not None:
        mt = canonical_model_tools_conditions(model_tools)
        if mt is not None:
            cond["model_tools"] = mt
    return Look(label=label, harness=harness, task=task, episodes=(slot,), conditions=cond,
                program_digests={slot: actual}, bench_identity=None, mode=TEMPLATE_DIRECT)


def _inherited_zvp_episodes(
    view: Mapping[str, Any], *, until: int | None = None
) -> dict[tuple[str, str], set[str]]:
    """Map ``(harness_digest, task_id)`` -> real underlying ledger episode IDs inherited via ``zvp_compute_skip``."""

    allowed: dict[tuple[str, str], set[str]] = {}
    for round_ in view.get("rounds") or ():
        if not isinstance(round_, Mapping) or not round_.get("finished"):
            continue
        if until is not None and int(round_.get("generation") or 0) > until:
            continue
        for entry in round_.get("episodes") or ():
            if not isinstance(entry, Mapping) or not is_zvp_compute_skip(entry):
                continue
            if (
                entry.get("status") not in SCORED_STATUSES
                or not score_usable(entry.get("score_status"), entry.get("score_rejudged"))
            ):
                continue
            harness = str(entry.get("harness") or "").strip()
            task_id = str(entry.get("task") or "").strip()
            src_ep = source_incumbent_episode_id(entry)
            if harness and task_id and src_ep and not src_ep.startswith("zvp:"):
                allowed.setdefault((harness, task_id), set()).add(src_ep)
    return allowed


def _latest_zvp_templates(
    view: Mapping[str, Any], harness: str, *, until: int | None = None
) -> dict[str, dict[str, Any]]:
    """Task -> latest usable ``zvp_compute_skip`` entry lacking a real ledger episode (template fallback)."""

    found: dict[str, dict[str, Any]] = {}
    for round_ in view.get("rounds") or ():
        if not isinstance(round_, Mapping) or not round_.get("finished"):
            continue
        if until is not None and int(round_.get("generation") or 0) > until:
            continue
        for entry in round_.get("episodes") or ():
            if (
                isinstance(entry, Mapping)
                and entry.get("harness") == harness
                and is_zvp_compute_skip(entry)
                and entry.get("status") in SCORED_STATUSES
                and score_usable(entry.get("score_status"), entry.get("score_rejudged"))
                and not source_incumbent_episode_id(entry)
            ):
                found[str(entry["task"])] = dict(entry)
    return found


def latest_programs(view: dict[str, Any], harness: str, *, until: int | None = None) -> dict[str, list[str]]:
    """Task -> every scored episode of a version in the latest finished round (up to generation ``until``) in
    which it has any on that task: the replicates the comparisons of that round used, not one of them.

    Cleanly resolves ``zvp_compute_skip`` entries to their underlying real ``source_incumbent_episode``
    ledger IDs (never returning fabricated ``"zvp:..."`` IDs that break ledger lookups).
    """

    found: dict[str, list[str]] = {}
    for round_ in view["rounds"]:  # in order: a later round replaces an earlier one, task by task
        if not round_.get("finished") or (until is not None and round_["generation"] > until):
            continue
        plan = round_.get("plan") or {}
        is_inc_refresh = bool(plan.get("incumbent_refresh_repeats"))
        refresh_tasks = plan.get("incumbent_refresh_tasks")
        here: dict[str, list[str]] = {}
        zvp_here: dict[str, list[str]] = {}
        inc_only_tasks: set[str] = set()
        for entry in round_["episodes"]:
            if (
                entry.get("harness") != harness
                or entry.get("status") not in SCORED_STATUSES
                or not score_usable(entry.get("score_status"), entry.get("score_rejudged"))
                or entry.get("fast_track")
            ):
                continue
            tid = entry["task"]
            if is_zvp_compute_skip(entry):
                src_ep = source_incumbent_episode_id(entry)
                if src_ep and not src_ep.startswith("zvp:"):
                    bucket = zvp_here.setdefault(tid, [])
                    if src_ep not in bucket:
                        bucket.append(src_ep)
                continue
            ep_id = entry.get("episode")
            if ep_id and not str(ep_id).startswith("zvp:"):
                bucket = here.setdefault(tid, [])
                if ep_id not in bucket:
                    bucket.append(ep_id)
                if entry.get("role") == "incumbent":
                    inc_only_tasks.add(tid)
        for tid, zvp_eps in zvp_here.items():
            if tid not in here and zvp_eps:
                here[tid] = zvp_eps
        for tid, eps in here.items():
            task_refreshed = is_inc_refresh or (
                isinstance(refresh_tasks, Mapping) and tid in refresh_tasks
            )
            if task_refreshed and tid in inc_only_tasks and tid in found and len(eps) < len(found[tid]):
                merged = list(found[tid])
                seen = set(merged)
                for ep in eps:
                    if ep not in seen:
                        seen.add(ep)
                        merged.append(ep)
                found[tid] = merged
            else:
                found[tid] = eps
    return found


def _looks(
    ledger: Ledger,
    wanted: Sequence[tuple[str, str, str, Sequence[str]]],
    *,
    inherited_episodes: Mapping[tuple[str, str], set[str] | frozenset[str] | Sequence[str]] | None = None,
) -> tuple[list[Look], list[dict[str, Any]]]:
    """Resolve the planned episode identities. A missing record or mixed conditions leave a gap."""

    looks, missing = [], []
    for label, harness, task, episodes in wanted:
        if len(set(episodes)) != len(episodes):
            missing.append({"version": label, "task": task, "reason": "duplicate_episode", "episodes": list(episodes)})
            continue
        allowed_inherited = inherited_episodes.get((harness, task), ()) if inherited_episodes is not None else ()
        records = [_episode(ledger, episode) for episode in episodes]
        if any(record is None or record["status"] not in SCORED_STATUSES
               or not score_usable((record.get("scored") or {}).get("status"),
                                   (record.get("scored") or {}).get("rejudged"))
               or record["task_id"] != task
               or ((record.get("harness") or {}).get("digest") != harness
                   and ep_id not in allowed_inherited)
               for ep_id, record in zip(episodes, records, strict=True)):
            missing.append({"version": label, "task": task, "reason": "episode_record_unavailable",
                            "episodes": list(episodes)})
            continue
        conditions = conditions_of(records[0])
        if any(conditions_of(record) != conditions for record in records):
            missing.append({"version": label, "task": task, "reason": "mixed_episode_conditions",
                            "episodes": list(episodes)})
            continue
        benches = {digest(record["bench"]) if record.get("bench") else None for record in records}
        if len(benches) != 1:
            missing.append({"version": label, "task": task, "reason": "mixed_bench_identities",
                            "episodes": list(episodes)})
            continue
        programs = {episode: (record.get("scored") or {}).get("digest")
                    for episode, record in zip(episodes, records, strict=True)}
        looks.append(Look(label, harness, task, tuple(episodes), conditions, programs, benches.pop()))
    return looks, missing


def look_key(bench: Bench, look: Look, stage: str) -> str:
    """The exposure of a sealed look: the version, the conditions its programs ran under, the task and stage."""

    return exposure_key(bench, look.harness, stage, SEALED, conditions=look.conditions)


def _key_bench(task_id: str, benches: dict[str, Bench]) -> Bench:
    """A task's bench for exposure keys only (its frame, task and partitions; nothing is evaluated)."""

    if task_id not in benches:
        benches[task_id] = Bench.open(task_spec(task_id))
    return benches[task_id]


def _first_looks(ledger: Ledger, looks: Sequence[Look], stage: str) -> tuple[list[Look], set[tuple[str, str]]]:
    """Each look as ``stage`` first saw it, and the (label, task) of the looks this replaced.

    A version judged on the stage before under the same conditions keeps that result, whichever run took it
    (``adoption_sources``): a run that starts from an earlier run's final version, or checks an adoption whose
    replaced version was judged before, plans the programs of that look. Planning its own instead would find the
    exposure taken by other programs (``prior_exposure_differs``) and could never complete: on the 2026-11-17
    ledger every run that started from a verified version was in that state."""

    judged = _judged(ledger)
    benches: dict[str, Bench] = {}
    first, replaced = [], set()
    for look in looks:
        found = _reused(judged, _key_bench(look.task, benches), look, stage)
        planned = (found or {}).get("plan")
        episodes = tuple(planned["episodes"]) if planned else tuple(program_episodes(found))
        if not episodes or set(episodes) == set(look.episodes):
            first.append(look)
            continue
        if not planned:
            first.append(look)
            continue
        earlier = Look(look.label, look.harness, look.task, episodes, look.conditions,
                       dict(planned.get("program_digests") or {}), planned.get("bench_identity"),
                       mode=planned.get("mode", look.mode))
        first.append(earlier)
        replaced.add((look.label, look.task))
    return first, replaced


def _result_conditions(result: dict[str, Any]) -> dict[str, Any] | None:
    """The conditions recorded with a sealed result."""

    return result.get("conditions") or None


def program_episodes(result: dict[str, Any] | None) -> list[str]:
    """The episodes whose programs a recorded sealed result judged (one, for results recorded before looks
    judged every replicate)."""

    if not result:
        return []
    found = [item["episode"] for item in result.get("programs") or [] if item.get("episode")]
    return found or ([result["episode"]] if result.get("episode") else [])


def _finished_view(ledger_path: Path, run_id: str) -> dict[str, Any]:
    with Ledger(ledger_path) as ledger:
        events = ledger.events(run_id)
    if not events:
        raise KeyError(f"no evolution run {run_id}")
    view = fold(events)
    if view["status"] != "finished":
        raise ValueError(f"{run_id} has not finished (status {view['status']}); a stopped run can be ended where it "
                         "is first (ecogym evolve finish)")
    return view


def versions(view: dict[str, Any]) -> list[tuple[str, str]]:
    """The starting and the final version (the one ``evolve_finished`` recorded) of a run."""

    seed, final = view["seed"]["digest"], (view.get("result") or {}).get("final") or view["incumbent"]
    return [("seed", seed)] if final == seed else [("seed", seed), ("final", final)]


def _open(task_id: str, benches: dict[str, Bench]) -> Bench:
    if task_id not in benches:
        bench = Bench.open(task_spec(task_id))
        for stage in (LOCAL_STAGE, SCORED_STAGE):
            bench.stage(stage)
            reference_scores(bench, stage)
        benches[task_id] = bench
    return benches[task_id]


def _age(at: str) -> float:
    return (datetime.now(UTC) - datetime.fromisoformat(at)).total_seconds()


def _episode(ledger: Ledger, episode: str | None) -> dict[str, Any] | None:
    events = ledger.events(episode) if episode else []
    return fold_episode(events) if events and events[0].kind == "episode_started" else None


def _entry(record: dict[str, Any], **extra: Any) -> dict[str, Any]:
    scored, finished = record.get("scored") or {}, record.get("finished") or {}
    trajectory = (finished.get("trajectory") or {}).get("dir")
    predictions = str(Path(trajectory) / scored["predictions"]) if trajectory and scored.get("predictions") else None
    return {"episode": record["episode"], "task": record["task_id"], "status": record["status"],
            "score": scored.get("score"), "interval": scored.get("interval"), "predictions": predictions,
            "predictions_digest": scored.get("predictions_digest"), "judge_protocol": scored.get("judge_protocol"),
            "score_status": scored.get("status"), "score_rejudged": bool(scored.get("rejudged")),
            **extra}


def _attempts(ledger: Ledger, keys: set[str] | None = None) -> dict[str, list[dict[str, Any]]]:
    """Holdout episodes by exposure key (it is in their context), oldest first."""

    matched: list[tuple[str, str]] = []
    for event in ledger.events(kind="episode_started"):
        key = (event.body.get("context") or {}).get("exposure")
        if key and (keys is None or key in keys):
            matched.append((key, event.run_id))
    if not matched:
        return {}
    grouped = ledger.events_by_runs([run_id for _, run_id in matched])
    found: dict[str, list[dict[str, Any]]] = {}
    for key, run_id in matched:
        events = grouped.get(run_id)
        if events:
            found.setdefault(key, []).append(fold_episode(events))
    return found


def complete(body: dict[str, Any] | None) -> bool:
    """A recorded holdout verification with a scored episode for every version and task,
    or a cleanly settled ``no_change_from_seed`` holdout verdict."""

    if not body or body.get("complete") is False:
        return False
    if body.get("status") == "no_change_from_seed" or body.get("no_change_from_seed"):
        return True
    tasks, held = body.get("tasks") or [], body.get("versions") or {}
    return bool(tasks and held) and all(
        (entry := (version.get("episodes") or {}).get(task, {})).get("status") in SCORED_STATUSES
        and score_usable(entry.get("score_status"), entry.get("score_rejudged"))
        and entry.get("episode") and entry.get("predictions") for version in held.values() for task in tasks)


def _prediction_intact(entry: dict[str, Any]) -> bool:
    if not entry.get("predictions"):
        return False
    path = Path(entry["predictions"])
    expected = entry.get("predictions_digest")
    try:
        return file_digest(path) == expected if expected else path.is_file()
    except OSError:
        return False


def _prediction_present_corrupt(entry: dict[str, Any]) -> bool:
    """True when the prediction file exists on disk yet fails digest verification (tampered/corrupt local file,
    distinct from a missing-on-disk file on a rolled-over VM where parent trajectories were not migrated)."""

    if not entry.get("predictions"):
        return False
    path = Path(entry["predictions"])
    try:
        if not path.is_file():
            return False
    except OSError:
        return False
    expected = entry.get("predictions_digest")
    if not expected:
        return False
    try:
        return file_digest(path) != expected
    except OSError:
        return False


def _find_parent_verified_holdout(
    ledger: Ledger,
    view: Mapping[str, Any],
    *,
    suite_id: str,
    seed_digest: str,
) -> tuple[str | None, dict[str, Any] | None, dict[str, Any]]:
    """Locate a completed holdout verification from an ancestor or prior run on ``suite_id`` for ``seed_digest``.

    Returns ``(source_run_id, inherited_summary, means_for_seed)``. Never fabricates scores when absent.
    """

    if not seed_digest:
        return None, None, {}
    run_id = str(view.get("run_id") or "")
    candidate_ids: list[str] = []
    seen: set[str] = {run_id} if run_id else set()

    # 1. Walk explicit parent_run_id / seed.from_run ancestry chain first (newest ancestor first).
    cur_view: Mapping[str, Any] | None = view
    for _ in range(16):
        if not isinstance(cur_view, Mapping):
            break
        raw_parent = cur_view.get("parent_run_id")
        if not raw_parent and isinstance(cur_view.get("config"), Mapping):
            raw_parent = cur_view["config"].get("parent_run_id")
        if not raw_parent and isinstance(cur_view.get("seed"), Mapping):
            raw_parent = cur_view["seed"].get("from_run")
        pid = str(raw_parent or "").strip()
        if not pid or pid in seen:
            break
        seen.add(pid)
        candidate_ids.append(pid)
        try:
            pevents = ledger.events(pid)
            cur_view = fold(pevents) if pevents and pevents[0].kind == "evolve_started" else None
        except Exception:
            cur_view = None

    # 2. Fallback to any other prior run in the ledger (newest first) for the same suite & digest.
    try:
        for rid in reversed(ledger.runs(first="evolve_started")):
            if rid not in seen:
                seen.add(rid)
                candidate_ids.append(rid)
    except Exception:
        pass

    for anc_id in candidate_ids:
        try:
            events = ledger.events(anc_id)
            if not events or events[0].kind != "evolve_started":
                continue
            anc_view = fold(events)
        except Exception:
            continue
        anc_suite_obj = anc_view.get("suite") if isinstance(anc_view.get("suite"), Mapping) else {}
        anc_cfg = anc_view.get("config") if isinstance(anc_view.get("config"), Mapping) else {}
        anc_suite_id = str(anc_suite_obj.get("id") or anc_cfg.get("suite") or "").strip()
        if suite_id and anc_suite_id and anc_suite_id != suite_id:
            continue
        anc_ver = anc_view.get("verification") if isinstance(anc_view.get("verification"), Mapping) else {}
        anc_held = anc_ver.get("holdout")
        if not isinstance(anc_held, Mapping) or anc_held.get("complete") is False:
            continue
        # Forward inherited provenance across multi-rollover chains if the ancestor itself was no_change_from_seed.
        if anc_held.get("status") == "no_change_from_seed" or anc_held.get("no_change_from_seed"):
            anc_inh = anc_held.get("inherited_holdout")
            anc_src = str(anc_held.get("inherited_from_run") or "").strip()
            if isinstance(anc_inh, Mapping) and str(anc_inh.get("digest") or "") == seed_digest and anc_src:
                anc_means = anc_held.get("means") if isinstance(anc_held.get("means"), Mapping) else {}
                seed_mean = anc_means.get("seed")
                return anc_src, dict(anc_inh), ({"seed": seed_mean} if seed_mean is not None else {})
            continue
        anc_versions = anc_held.get("versions") if isinstance(anc_held.get("versions"), Mapping) else {}
        matched_label: str | None = None
        for cand_lbl in ("final", "seed"):
            v_info = anc_versions.get(cand_lbl)
            if isinstance(v_info, Mapping) and str(v_info.get("digest") or "") == seed_digest:
                matched_label = cand_lbl
                break
        if matched_label is None:
            continue
        anc_means = anc_held.get("means") if isinstance(anc_held.get("means"), Mapping) else {}
        matched_mean = anc_means.get(matched_label)
        anc_dec = anc_held.get("decision") if isinstance(anc_held.get("decision"), Mapping) else None
        anc_dp = anc_held.get("diagnostic_probes") if isinstance(anc_held.get("diagnostic_probes"), Mapping) else None
        inherited_summary: dict[str, Any] = {
            "source_run_id": anc_id,
            "matched_version": matched_label,
            "digest": seed_digest,
            "at": anc_held.get("at"),
            "tasks": list(anc_held.get("tasks") or ()),
            "judge_protocol": anc_held.get("judge_protocol"),
            **({"repeats": anc_held.get("repeats")} if anc_held.get("repeats") is not None else {}),
            "means": dict(anc_means),
            "decision": dict(anc_dec) if anc_dec is not None else None,
            **(
                {"diagnostic_probes_mean_pass_rate": dict(anc_dp["mean_pass_rate"])}
                if isinstance(anc_dp, Mapping) and isinstance(anc_dp.get("mean_pass_rate"), Mapping)
                else {}
            ),
        }
        return anc_id, inherited_summary, ({"seed": matched_mean} if matched_mean is not None else {})
    return None, None, {}


def _holdout_outcome_payload(record: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a folded episode record or ``run_episode`` return dict for ``classify_episode_outcome``."""

    finished = record.get("finished")
    if isinstance(finished, Mapping):
        payload: dict[str, Any] = {
            **finished,
            "status": record.get("status") or finished.get("status"),
            "scored": record.get("scored"),
        }
        if "budget_seconds" not in payload and isinstance(record.get("minutes"), (int, float)):
            mins = float(record["minutes"])
            if np.isfinite(mins) and mins > 0.0:
                payload["budget_seconds"] = mins * 60.0
        return payload
    return dict(record)


def _holdout_episode_infra_valid(
    record: Mapping[str, Any],
    *,
    budget_seconds: float | None = None,
) -> bool:
    """Return True iff a holdout episode record passes ex-ante ``classify_episode_outcome().infra_valid``."""

    payload = _holdout_outcome_payload(record)
    eff_budget = budget_seconds
    if eff_budget is None and isinstance(record.get("minutes"), (int, float)):
        mins = float(record["minutes"])
        if np.isfinite(mins) and mins > 0.0:
            eff_budget = mins * 60.0
    outcome = classify_episode_outcome(
        payload,
        scored=payload.get("scored") if isinstance(payload.get("scored"), Mapping) else None,
        budget_seconds=eff_budget,
    )
    return bool(outcome.infra_valid)


def _seed_is_naive_template(view: Mapping[str, Any] | None) -> bool:
    """Return True iff the run's starting seed harness is a cold-start naive template (not a warm-start champion)."""

    if not isinstance(view, Mapping):
        return False
    seed_obj = view.get("seed") if isinstance(view.get("seed"), Mapping) else {}
    seed_dig = str(seed_obj.get("digest") or "").strip()
    if not seed_dig:
        return False

    def _smoke_mean(smoke_obj: Any) -> float | None:
        if not isinstance(smoke_obj, Mapping):
            return None
        tasks_map = smoke_obj.get("tasks")
        if isinstance(tasks_map, Mapping):
            vals = [
                v
                for item in tasks_map.values()
                if isinstance(item, Mapping) and (v := _finite_float(item.get("score"))) is not None
            ]
            if vals:
                return float(sum(vals) / len(vals))
        return _finite_float(smoke_obj.get("score"))

    if (seed_sm := _smoke_mean(seed_obj.get("smoke"))) is not None:
        return seed_sm <= COLD_START_NAIVE_LOCAL_SCORE + 1e-9
    for st in reversed(view.get("bootstrap_steps") or ()):
        if isinstance(st, Mapping) and (tpl_sc := _finite_float(st.get("inc_tpl_score"))) is not None:
            return tpl_sc <= COLD_START_NAIVE_LOCAL_SCORE + 1e-9
    for round_ in reversed(view.get("rounds") or ()):
        if not isinstance(round_, Mapping) or not round_.get("finished"):
            continue
        tattr = round_.get("template_attribution")
        arms = (tattr or {}).get("arms") if isinstance(tattr, Mapping) else None
        if isinstance(arms, Mapping):
            for adata in arms.values():
                if not isinstance(adata, Mapping) or adata.get("harness") != seed_dig:
                    continue
                tmap = adata.get("tasks")
                if isinstance(tmap, Mapping):
                    t_vals = [
                        sc
                        for tdata in tmap.values()
                        if isinstance(tdata, Mapping)
                        and isinstance(tdata.get("template"), Mapping)
                        and tdata["template"].get("status") in ("ok", "drift")
                        and (sc := _finite_float(tdata["template"].get("score"))) is not None
                    ]
                    if t_vals:
                        return (sum(t_vals) / len(t_vals)) <= COLD_START_NAIVE_LOCAL_SCORE + 1e-9
        ft_vals = [
            sc
            for ep in (round_.get("episodes") or ())
            if isinstance(ep, Mapping)
            and ep.get("harness") == seed_dig
            and ep.get("fast_track")
            and ep.get("status") in SCORED_STATUSES
            and score_usable(ep.get("score_status"), ep.get("score_rejudged"))
            and (sc := _finite_float(ep.get("score"))) is not None
        ]
        if ft_vals:
            return (sum(ft_vals) / len(ft_vals)) <= COLD_START_NAIVE_LOCAL_SCORE + 1e-9
    return True


def _holdout_record(ledger: Ledger, episode: str | None, harness: str, task: str,
                    expected: dict[str, Any]) -> dict[str, Any] | None:
    record = _episode(ledger, episode)
    scored = (record or {}).get("scored") or {}
    if (record is not None and record["status"] in SCORED_STATUSES
            and score_usable(scored.get("status"), scored.get("rejudged"))
            and _holdout_episode_infra_valid(record)
            and record["task_id"] == task
            and (record.get("harness") or {}).get("digest") == harness
            and record["context"].get("role") == HOLDOUT and _ran_under(conditions_of(record), expected)):
        return record
    return None


def _acquired_catalog_model_ids(config: EvolveConfig) -> tuple[str, ...]:
    """Return supported pretrained catalog model IDs backed by verified locally acquired weights.

    Respects ``config.enabled_models`` when explicitly pinned, and returns ``()`` whenever Mode B
    acquisition is disabled or no locally acquired weights exist in ``AcquiredResourceRegistry``.
    """

    if not getattr(config, "model_tools_enabled", False) or not getattr(config, "model_acquire_enabled", False):
        return ()
    from ..episodes.models import acquire as _acq
    from ..episodes.models import catalog as _cat

    repos: set[str] = set()
    repo_ids_fn = getattr(_acq, "acquired_repo_ids", None)
    if callable(repo_ids_fn):
        with contextlib.suppress(Exception):
            repos.update(str(r) for r in repo_ids_fn() if r)
    else:
        try:
            reg = _acq.AcquiredResourceRegistry()
            for entry in reg.list_models():
                repo = str(entry.get("repo_id") or "").strip()
                if not repo:
                    continue
                rel = str(entry.get("rel_path") or "").strip()
                loc = str(entry.get("local_path") or "").strip()
                resolved_dir: Path | None = None
                if rel and (reg.root / rel).is_dir():
                    resolved_dir = reg.root / rel
                elif loc and Path(loc).is_dir():
                    resolved_dir = Path(loc)
                if resolved_dir is not None or _cat._has_acquired_model_weights(reg.root, repo):
                    repos.add(repo)
        except Exception:
            return ()
    if not repos:
        return ()

    catalog_ids_fn = getattr(_cat, "catalog_ids_for_repo", None)
    found: list[str] = []
    seen: set[str] = set()
    if callable(catalog_ids_fn):
        for repo in sorted(repos):
            with contextlib.suppress(Exception):
                for mid in catalog_ids_fn(repo):
                    if mid not in seen:
                        seen.add(mid)
                        found.append(str(mid))
    else:
        for mid, spec in _cat.MODEL_CATALOG.items():
            if spec.supported and spec.category == "pretrained" and spec.repo_id in repos and mid not in seen:
                seen.add(mid)
                found.append(mid)

    enabled = tuple(getattr(config, "enabled_models", ()) or ())
    if enabled:
        enabled_set = set(enabled)
        found = [mid for mid in found if mid in enabled_set]
    return tuple(found)


def _build_verify_model_context(
    config: EvolveConfig,
    *,
    run_id: str,
    allowed_train_tasks: Sequence[str],
    forbidden_tasks: Sequence[str],
) -> ModelToolsContext | None:
    """Build a ``ModelToolsContext`` for holdout/sealed replay that permits verified agent-acquired models.

    When ``model_pretrained_enabled=False`` and ``model_acquire_enabled=True``, verified locally acquired
    catalog models are allowed without unlocking any unacquired pretrained models.
    """

    if not getattr(config, "model_tools_enabled", False):
        return None
    ctx = ModelToolsContext.from_config(
        config,
        run_id=run_id,
        allowed_train_tasks=tuple(allowed_train_tasks),
        forbidden_tasks=tuple(forbidden_tasks),
    )
    if ctx is None:
        return None
    if getattr(config, "model_acquire_enabled", False) and not getattr(config, "model_pretrained_enabled", False):
        acquired_mids = _acquired_catalog_model_ids(config)
        is_allowed_fn = getattr(ctx, "is_model_allowed", None)
        ctx_cfg = getattr(ctx, "config", None)
        if acquired_mids and callable(is_allowed_fn) and is_dataclass(ctx_cfg):
            blocked = [mid for mid in acquired_mids if not is_allowed_fn(mid)]
            if blocked:
                existing_allowed = tuple(getattr(ctx, "allowed_models", ()) or ())
                merged_allowed = tuple(dict.fromkeys([*existing_allowed, *acquired_mids]))
                replay_cfg = replace(ctx_cfg, model_pretrained_enabled=True)
                ctx = ModelToolsContext.from_config(
                    replay_cfg,
                    run_id=run_id,
                    allowed_models=merged_allowed,
                    allowed_train_tasks=tuple(allowed_train_tasks),
                    forbidden_tasks=tuple(forbidden_tasks),
                )
    return ctx


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if np.isfinite(val) else None


def _evaluate_bench_diagnostics(bench: Any, evaluation: Any, task_id: str) -> dict[str, Any] | None:
    """Compute compact diagnostic summary for a single ``Evaluation``, preserving pre-clip clip counts."""

    if not isinstance(evaluation, Evaluation):
        return None
    task = getattr(bench, "task", None) if bench is not None else None
    specs = getattr(task, "diagnostics", None) if task is not None else None
    if not specs:
        return None
    try:
        eval_fn = getattr(bench, "evaluate_diagnostics", None)
        report = eval_fn(evaluation) if callable(eval_fn) else _evaluate_raw_diagnostics(evaluation, specs)
        summary = summarize_diagnostics(report, task_id=task_id)
    except Exception as exc:
        return {
            "task_id": task_id,
            "diagnostic_status": "error",
            "violation_rate": None,
            "diagnostic_violation_rate": None,
            "error": f"{type(exc).__name__}: {exc}"[:300],
        }
    if not isinstance(summary, dict):
        return {
            "task_id": task_id,
            "diagnostic_status": "not_declared",
            "violation_rate": None,
            "diagnostic_violation_rate": None,
        }
    rate = _finite_float(summary.get("diagnostic_violation_rate"))
    if rate is None:
        rate = _finite_float(summary.get("violation_rate"))
    if evaluation.raw_predicted is None and evaluation.clipped is not None:
        clipped_total = int(np.sum(np.asarray(evaluation.clipped, dtype=np.int64)))
        if clipped_total > 0:
            finite_total = int(np.sum(np.isfinite(evaluation.predicted)))
            if finite_total > 0:
                clip_rate = float(clipped_total) / float(finite_total)
                rate = max(rate, clip_rate) if rate is not None else clip_rate
    out = dict(summary)
    out["diagnostic_status"] = "ok" if rate is not None else str(summary.get("diagnostic_status") or "error")
    out["violation_rate"] = rate
    out["diagnostic_violation_rate"] = rate
    return out


def _aggregate_diag_summaries(summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    if not summaries:
        return None
    rates: list[float] = []
    saw_not_declared = False
    for item in summaries:
        status = str(item.get("diagnostic_status") or "").strip().lower()
        if status == "not_declared":
            saw_not_declared = True
            continue
        if status in ("error", "missing", "unavailable"):
            return {"diagnostic_status": status, "diagnostic_violation_rate": None}
        rate = _finite_float(item.get("diagnostic_violation_rate"))
        if rate is None:
            rate = _finite_float(item.get("violation_rate"))
        if rate is None:
            return {"diagnostic_status": "error", "diagnostic_violation_rate": None}
        rates.append(rate)
    if rates:
        return {"diagnostic_status": "ok", "diagnostic_violation_rate": max(rates)}
    if saw_not_declared:
        return {"diagnostic_status": "not_declared", "diagnostic_violation_rate": None}
    return None


def _collect_stage_diagnostics(
    evaluations: Mapping[str, Mapping[str, tuple[Evaluation, ...]]],
    benches: Mapping[str, Any] | None = None,
    *,
    results: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    eval_from_spec: bool = False,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Gather or compute per-(version, task) diagnostic violation rates across ``evaluations``."""

    out: dict[str, dict[str, dict[str, Any]]] = {}
    for label, by_task in evaluations.items():
        per_task: dict[str, dict[str, Any]] = {}
        for tid, evals in by_task.items():
            # 1) Reuse diagnostics recorded alongside sealed/holdout results when complete.
            res = ((results or {}).get(label) or {}).get(tid)
            if isinstance(res, Mapping):
                prog_items = res.get("programs") if isinstance(res.get("programs"), Sequence) else None
                diag_items: list[Mapping[str, Any]] = []
                if prog_items:
                    if all(isinstance(p, Mapping) and isinstance(p.get("diagnostics"), Mapping) for p in prog_items):
                        diag_items = [p["diagnostics"] for p in prog_items]
                elif isinstance(res.get("diagnostics"), Mapping):
                    diag_items = [res["diagnostics"]]
                if diag_items:
                    agg = _aggregate_diag_summaries(diag_items)
                    if agg is not None:
                        per_task[tid] = agg
                        continue

            # 2) Compute from open Bench when available.
            bench = (benches or {}).get(tid)
            bench_task = getattr(bench, "task", None) if bench is not None else None
            if bench_task is not None:
                if not getattr(bench_task, "diagnostics", None):
                    per_task[tid] = {"diagnostic_status": "not_declared", "diagnostic_violation_rate": None}
                    continue
                if callable(getattr(bench, "evaluate_diagnostics", None)):
                    dsums = [
                        dsum
                        for ev in evals
                        if (dsum := _evaluate_bench_diagnostics(bench, ev, tid)) is not None
                    ]
                    agg = _aggregate_diag_summaries(dsums)
                    if agg is not None:
                        per_task[tid] = agg
                    continue

            # 3) Fallback to declared task spec (never crashes on synthetic unit-test task IDs).
            spec = None
            with contextlib.suppress(KeyError, ValueError, OSError):
                spec = task_spec(tid)
            if spec is not None:
                specs = getattr(spec, "diagnostics", None)
                if not specs:
                    per_task[tid] = {"diagnostic_status": "not_declared", "diagnostic_violation_rate": None}
                    continue
                if eval_from_spec:
                    fake_bench = type("_SpecDiagBench", (), {"task": spec})()
                    dsums = [
                        dsum
                        for ev in evals
                        if (dsum := _evaluate_bench_diagnostics(fake_bench, ev, tid)) is not None
                    ]
                    agg = _aggregate_diag_summaries(dsums)
                    if agg is not None:
                        per_task[tid] = agg
        if per_task:
            out[label] = per_task
    return out


def _aggregate_probe_summaries(summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    if not summaries:
        return None
    ok_items: list[Mapping[str, Any]] = []
    saw_not_declared = False
    first_non_ok: str | None = None
    for item in summaries:
        status = str(item.get("probe_status") or "").strip().lower()
        if status == "not_declared":
            saw_not_declared = True
            continue
        if status in ("error", "missing", "skipped_unavailable"):
            return {"probe_status": status, "probe_pass_rate": None, "probe_passed": False}
        rate = _finite_float(item.get("probe_pass_rate"))
        if status in ("skipped_inactive", "skipped_early_exit") or rate is None:
            if first_non_ok is None and status:
                first_non_ok = status
            continue
        ok_items.append(item)
    if ok_items:
        rates = [_finite_float(it.get("probe_pass_rate")) for it in ok_items]
        clean_rates = [r for r in rates if r is not None]
        act_rates = [
            r for it in ok_items if (r := _finite_float(it.get("active_control_pass_rate"))) is not None
        ]
        act_totals = [
            int(it["active_control_total"])
            for it in ok_items
            if isinstance(it.get("active_control_total"), int)
            and not isinstance(it.get("active_control_total"), bool)
        ]
        failed: list[str] = []
        seen_failed: set[str] = set()
        for it in ok_items:
            for name in it.get("failed_probes") or ():
                s = str(name)
                if s not in seen_failed:
                    seen_failed.add(s)
                    failed.append(s)
        return {
            "probe_status": "ok",
            "probe_pass_rate": float(np.mean(clean_rates)),
            "probe_passed": all(bool(it.get("probe_passed", True)) for it in ok_items),
            "failed_probes": failed,
            "active_control_pass_rate": float(np.mean(act_rates)) if act_rates else None,
            "active_control_total": max(act_totals) if act_totals else None,
        }
    if first_non_ok is not None:
        return {"probe_status": first_non_ok, "probe_pass_rate": None, "probe_passed": None}
    if saw_not_declared:
        return {"probe_status": "not_declared", "probe_pass_rate": None, "probe_passed": None}
    return None


def _recorded_scored_probes(
    view: Mapping[str, Any],
    looks: Sequence[Look],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Extract previously recorded ``SCORED_STAGE`` probe summaries for ``looks``.

    Strictly reads recorded ledger evidence (holdout diagnostic probes and finished-round
    ``SCORED_STAGE`` probes) and NEVER runs counterfactual probes on ``SEALED_STAGES``.
    """

    by_version: dict[str, dict[str, dict[str, Any]]] = {}
    holdout_by_ver = (
        ((view.get("verification") or {}).get("holdout") or {}).get("diagnostic_probes") or {}
    ).get("by_version") or {}
    finished_rounds = [
        rnd for rnd in (view.get("rounds") or ())
        if isinstance(rnd, Mapping) and rnd.get("finished")
    ]

    for look in looks:
        found: dict[str, Any] | None = None
        # 1) Holdout recorded SCORED_STAGE probes (preserve all explicit statuses incl. skipped_inactive & errors).
        hp = (holdout_by_ver.get(look.label) or {}).get(look.task)
        if isinstance(hp, Mapping):
            hp_status = str(hp.get("probe_status") or "").strip().lower()
            if _finite_float(hp.get("probe_pass_rate")) is not None or hp_status in (
                "ok",
                "passed",
                "failed",
                "not_declared",
                "skipped_inactive",
                "skipped_early_exit",
                "skipped_unavailable",
                "error",
                "missing",
            ):
                found = dict(hp)

        # 2) Exact episode matches in finished rounds (newest first), matching harness first so
        #    ZVP compute-skip entries resolve the candidate's own probes rather than incumbent's.
        if found is None and look.episodes:
            ep_set = set(look.episodes)
            for rnd in reversed(finished_rounds):
                matched_own = [
                    entry["probes"]
                    for entry in (rnd.get("episodes") or ())
                    if isinstance(entry, Mapping)
                    and entry.get("task") == look.task
                    and entry.get("harness") == look.harness
                    and (
                        entry.get("episode") in ep_set
                        or (is_zvp_compute_skip(entry) and source_incumbent_episode_id(entry) in ep_set)
                    )
                    and isinstance(entry.get("probes"), Mapping)
                ]
                if matched_own:
                    found = _aggregate_probe_summaries(matched_own)
                    if found is not None:
                        break
                matched = [
                    entry["probes"]
                    for entry in (rnd.get("episodes") or ())
                    if isinstance(entry, Mapping)
                    and entry.get("task") == look.task
                    and not entry.get("harness")
                    and entry.get("episode") in ep_set
                    and isinstance(entry.get("probes"), Mapping)
                ]
                if matched:
                    found = _aggregate_probe_summaries(matched)
                    if found is not None:
                        break

        # 3) Harness-level fallback in finished rounds (e.g., template_direct or carried programs).
        if found is None:
            for rnd in reversed(finished_rounds):
                matched = [
                    entry["probes"]
                    for entry in (rnd.get("episodes") or ())
                    if isinstance(entry, Mapping)
                    and entry.get("task") == look.task
                    and entry.get("harness") == look.harness
                    and isinstance(entry.get("probes"), Mapping)
                ]
                if matched:
                    found = _aggregate_probe_summaries(matched)
                    if found is not None:
                        break

        if found is not None:
            by_version.setdefault(look.label, {})[look.task] = found
    return by_version


def _compare(
    evaluations: dict[str, dict[str, tuple[Evaluation, ...]]],
    gates: Any,
    seed: Any,
    labels: tuple[str, str] = ("final", "seed"),
    *,
    probes_by_version: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    diagnostics_by_version: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    benches: Mapping[str, Any] | None = None,
    allow_unverified_gates: bool = False,
    scope: str | None = None,
    allow_mixed_scope: bool = False,
    incumbent_is_naive_template: bool = False,
    allow_pareto: bool = True,
) -> dict[str, Any] | None:
    """``labels[0]`` against ``labels[1]`` on the tasks both have, by the suite's gates; each task's programs are
    the replicates of its version.

    Enforces ``gates.require_probes`` and ``gates.max_diagnostic_violation_rate`` directly (no silent gate
    disabling) unless ``allow_unverified_gates=True`` is explicitly passed (in which case waived gates are
    recorded under ``gates_waived``). Refuses ``scope="mixed"`` unless ``allow_mixed_scope=True``.
    """

    if scope == "mixed" and not allow_mixed_scope:
        raise ValueError(
            "refusing mixed verification scope (template_direct vs episodes); "
            "pass allow_mixed_scope=True to explicitly allow cross-scale comparison"
        )

    after, before = labels
    if set(evaluations) != {after, before}:
        return None
    tasks = sorted(set(evaluations[before]) & set(evaluations[after]))
    if not tasks:
        return None

    diag_map: Mapping[str, Mapping[str, Mapping[str, Any]]] = (
        diagnostics_by_version
        if diagnostics_by_version is not None
        else (_collect_stage_diagnostics(evaluations, benches) if benches is not None else {})
    )
    cand_probes = (probes_by_version or {}).get(after) or {}
    inc_probes = (probes_by_version or {}).get(before) or {}
    cand_diags = diag_map.get(after) or {}
    inc_diags = diag_map.get(before) or {}

    pairs: list[TaskPair] = []
    for task in tasks:
        spec = task_spec(task)
        declares_probes = bool(getattr(spec, "probes", None))
        declares_diag = bool(getattr(spec, "diagnostics", None))

        cp = cand_probes.get(task)
        ip = inc_probes.get(task)
        cd = cand_diags.get(task)
        inc_d = inc_diags.get(task)

        if isinstance(cp, Mapping):
            probe_passed = cp.get("probe_passed")
            probe_pass_rate = _finite_float(cp.get("probe_pass_rate"))
            probe_status = cp.get("probe_status")
            if probe_status is None and probe_pass_rate is not None:
                probe_status = "ok"
            failed_probes = tuple(str(x) for x in (cp.get("failed_probes") or ()))
            active_control_pass_rate = _finite_float(cp.get("active_control_pass_rate"))
            raw_act_total = cp.get("active_control_total")
            active_control_total = (
                int(raw_act_total)
                if isinstance(raw_act_total, int) and not isinstance(raw_act_total, bool)
                else None
            )
        else:
            probe_passed = None
            probe_pass_rate = None
            probe_status = "not_declared" if not declares_probes else None
            failed_probes = ()
            active_control_pass_rate = None
            active_control_total = None

        inc_probe_pass_rate = _finite_float(ip.get("probe_pass_rate")) if isinstance(ip, Mapping) else None
        _, _, inc_active_control_pass_rate = (
            extract_active_control_info(ip) if isinstance(ip, Mapping) else (None, None, None)
        )

        if isinstance(cd, Mapping):
            diag_rate = _finite_float(cd.get("diagnostic_violation_rate"))
            if diag_rate is None:
                diag_rate = _finite_float(cd.get("violation_rate"))
            diag_status = cd.get("diagnostic_status")
            if diag_status is None and diag_rate is not None:
                diag_status = "ok"
        else:
            diag_rate = None
            diag_status = "not_declared" if not declares_diag else None

        if isinstance(inc_d, Mapping):
            inc_diag_rate = _finite_float(inc_d.get("diagnostic_violation_rate"))
            if inc_diag_rate is None:
                inc_diag_rate = _finite_float(inc_d.get("violation_rate"))
            inc_diag_status = inc_d.get("diagnostic_status")
            if inc_diag_status is None and inc_diag_rate is not None:
                inc_diag_status = "ok"
        else:
            inc_diag_rate = None
            inc_diag_status = "not_declared" if not declares_diag else None

        pairs.append(
            TaskPair(
                task,
                tuple(evaluations[after][task]),
                tuple(evaluations[before][task]),
                group=spec.dataset,
                probe_passed=probe_passed if isinstance(probe_passed, bool) else None,
                probe_pass_rate=probe_pass_rate,
                probe_status=str(probe_status) if probe_status is not None else None,
                failed_probes=failed_probes,
                incumbent_probe_pass_rate=inc_probe_pass_rate,
                active_control_pass_rate=active_control_pass_rate,
                active_control_total=active_control_total,
                incumbent_active_control_pass_rate=inc_active_control_pass_rate,
                diagnostic_violation_rate=diag_rate,
                diagnostic_status=str(diag_status) if diag_status is not None else None,
                incumbent_diagnostic_violation_rate=inc_diag_rate,
                incumbent_diagnostic_status=str(inc_diag_status) if inc_diag_status is not None else None,
            )
        )

    gates_waived: list[str] = []
    if allow_unverified_gates and is_dataclass(gates) and hasattr(gates, "require_probes"):
        if getattr(gates, "require_probes", False):
            gates_waived.append("require_probes")
        if getattr(gates, "max_diagnostic_violation_rate", None) is not None:
            gates_waived.append("max_diagnostic_violation_rate")
        eff_gates = replace(gates, require_probes=False, max_diagnostic_violation_rate=None)
    else:
        eff_gates = gates

    decision = compare_suite(
        pairs,
        eff_gates,
        seed,
        incumbent_is_naive_template=incumbent_is_naive_template,
        allow_pareto=allow_pareto,
    ).to_dict()
    if gates_waived:
        decision["gates_waived"] = gates_waived
    if scope == "mixed":
        decision["scope"] = "mixed"
        decision["mixed_scope"] = True
    return decision


def _collect_holdout_diagnostic_probes(
    ledger_path: Path,
    results: dict[str, dict[str, dict[str, Any]]],
    evaluations: dict[str, dict[str, tuple[Evaluation, ...]]],
    benches: dict[str, Bench],
    config: EvolveConfig,
    *,
    model_context: Any | None = None,
    cancel: threading.Event | None = None,
) -> dict[str, Any] | None:
    """Compute non-blocking diagnostic counterfactual probe pass rates on holdout ``SCORED_STAGE`` only.

    Strictly never touches ``SEALED_STAGES`` and never blocks or fails ``verify_holdout``.
    """

    probe_tasks = [
        tid for tid, bench in benches.items()
        if getattr(getattr(bench, "task", None), "probes", None)
    ]
    if not probe_tasks:
        return None
    if SCORED_STAGE in SEALED_STAGES:
        return None

    from .evolver import run_program_counterfactual_probes

    try:
        runtime = discover_runtime()
    except Exception:
        runtime = None

    by_version: dict[str, dict[str, dict[str, Any]]] = {label: {} for label in results}
    mean_pass_rate: dict[str, float | None] = {}

    ep_ids = [
        str(entry["episode"])
        for by_task in results.values()
        for tid, entry in by_task.items()
        if tid in probe_tasks and entry.get("episode")
    ]
    ep_records: dict[str, dict[str, Any]] = {}
    if ep_ids:
        with Ledger(ledger_path) as ledger:
            grouped = ledger.events_by_runs(ep_ids)
        for eid, evs in grouped.items():
            if evs and evs[0].kind == "episode_started":
                ep_records[eid] = fold_episode(evs)

    for label, by_task in results.items():
        rates: list[float] = []
        for tid in probe_tasks:
            entry = by_task.get(tid)
            evals = (evaluations.get(label) or {}).get(tid)
            if not entry or not evals:
                continue
            if cancel is not None and cancel.is_set():
                break
            rec = ep_records.get(str(entry.get("episode") or ""))
            if runtime is None or rec is None:
                by_version[label][tid] = {
                    "probe_status": "skipped_unavailable",
                    "probe_pass_rate": None,
                    "probe_passed": None,
                }
                continue
            finished = rec.get("finished") or {}
            traj_dir_raw = (finished.get("trajectory") or {}).get("dir")
            scored = rec.get("scored") or {}
            if not traj_dir_raw:
                by_version[label][tid] = {
                    "probe_status": "skipped_unavailable",
                    "probe_pass_rate": None,
                    "probe_passed": None,
                }
                continue
            scratch_dir = scratch_root()
            scratch_dir.mkdir(parents=True, exist_ok=True)
            temp_dir = Path(tempfile.mkdtemp(prefix="ecogym-holdout-probe-", dir=scratch_dir))
            try:
                prog_dir = temp_dir / "program"
                rec_h_dig = str(
                    ((rec.get("harness") or {}) if isinstance(rec.get("harness"), Mapping) else {}).get("digest")
                    or ""
                ).strip()
                h_mods_dir: Path | None = None
                if rec_h_dig:
                    with contextlib.suppress(HarnessError, OSError):
                        cand_mods = resolve_harness(rec_h_dig).root / "modules"
                        if cand_mods.is_dir() and not cand_mods.is_symlink():
                            h_mods_dir = cand_mods
                if h_mods_dir is not None:
                    extract_submission(Path(traj_dir_raw), scored, prog_dir, harness_modules_dir=h_mods_dir)
                else:
                    extract_submission(Path(traj_dir_raw), scored, prog_dir)
                psum = run_program_counterfactual_probes(
                    benches[tid],
                    prog_dir,
                    SCORED_STAGE,
                    runtime,
                    limits=config.limits,
                    base_evaluation=evals[0],
                    sample_size=32,
                    cancel=cancel,
                    model_context=model_context,
                )
            except Cancelled:
                raise
            except (OSError, ProgramMismatch, tarfile.TarError, Exception) as exc:
                psum = {
                    "probe_status": "error",
                    "probe_pass_rate": None,
                    "probe_passed": None,
                    "error": f"{type(exc).__name__}: {exc}"[:300],
                }
            finally:
                shutil.rmtree(temp_dir, ignore_errors=True)
            if isinstance(psum, dict):
                by_version[label][tid] = psum
                rate = psum.get("probe_pass_rate")
                if isinstance(rate, (int, float)) and not isinstance(rate, bool) and np.isfinite(float(rate)):
                    rates.append(float(rate))
                    entry["diagnostic_probe_pass_rate"] = round(float(rate), 4)
        mean_pass_rate[label] = round(float(np.mean(rates)), 4) if rates else None

    return {
        "stage": SCORED_STAGE,
        "non_blocking": True,
        "tasks": probe_tasks,
        "by_version": by_version,
        "mean_pass_rate": mean_pass_rate,
    }


def _means(
    results: dict[str, dict[str, dict[str, Any]]],
    *,
    task_filter: set[str] | frozenset[str] | None = None,
) -> dict[str, float | None]:
    means = {}
    for label, by_task in results.items():
        scores: list[float] = []
        for tid, item in by_task.items():
            if task_filter is not None and tid not in task_filter:
                continue
            reps = item.get("replicates")
            if isinstance(reps, list) and reps:
                rep_scores = [
                    float(r["score"])
                    for r in reps
                    if isinstance(r, Mapping)
                    and r.get("infra_valid", True)
                    and score_usable(r.get("score_status"), r.get("score_rejudged"))
                    and isinstance(r.get("score"), (int, float))
                    and not isinstance(r.get("score"), bool)
                    and math.isfinite(float(r["score"]))
                ]
                if rep_scores:
                    scores.append(float(np.mean(rep_scores)))
            elif (
                item.get("infra_valid", True)
                and score_usable(item.get("score_status"), item.get("score_rejudged"))
                and isinstance(item.get("score"), (int, float))
                and not isinstance(item.get("score"), bool)
                and math.isfinite(float(item["score"]))
            ):
                scores.append(float(item["score"]))
        means[label] = float(np.mean(scores)) if scores else None
    return means


def _split_modes(
    results: dict[str, dict[str, dict[str, Any]]],
    train_ids: set[str] | frozenset[str],
    holdout_ids: set[str] | frozenset[str],
) -> dict[str, dict[str, str]]:
    """Summarize execution mode (``episodes`` / ``template_direct`` / ``mixed``) per split and version."""

    out: dict[str, dict[str, str]] = {}
    for split_name, tids in (("train", train_ids), ("holdout", holdout_ids)):
        if not tids:
            continue
        per_ver: dict[str, str] = {}
        for label, by_task in results.items():
            modes = {
                str(item.get("mode") or (item.get("plan") or {}).get("mode") or "episodes")
                for tid, item in by_task.items()
                if tid in tids and isinstance(item, Mapping)
            }
            if len(modes) == 1:
                per_ver[label] = next(iter(modes))
            elif len(modes) > 1:
                per_ver[label] = "mixed"
        if per_ver:
            out[split_name] = per_ver
    return out


def _source_train_tasks(ledger: Ledger, source_run_id: str) -> tuple[str | None, set[str]]:
    first = ledger.first(source_run_id)
    if first is None or first.kind != "evolve_started":
        return None, set()
    suite_info = first.body.get("suite") or {}
    suite_id = suite_info.get("id")
    train = set(suite_info.get("train") or ())
    if not train and suite_id:
        with contextlib.suppress(KeyError, ValueError):
            train = set(suite_spec(suite_id).train)
    return suite_id, train


def _audit_version_artifacts(
    version_list: Sequence[tuple[str, str]],
    *,
    forbidden_tasks: Sequence[str] | set[str] | frozenset[str] = (),
) -> list[dict[str, Any]]:
    """Audit standalone model artifacts referenced by ``version_list`` for manifest, integrity, stage, and leakage."""

    forbidden_set = {str(t) for t in forbidden_tasks}
    issues: list[dict[str, Any]] = []
    for label, harness in version_list:
        resolved = None
        with contextlib.suppress(HarnessError):
            resolved = resolve_harness(harness)
        if resolved is None:
            continue
        scan = scan_harness_model_tools(resolved.root)
        if scan.get("manifest_error"):
            issues.append({
                "version": label, "harness": harness,
                "source_run": "model_tools.json", "source_suite": None,
                "tasks": [], "artifact_digest": "manifest",
                "reason": str(scan["manifest_error"]),
            })
        for art_digest in scan.get("artifact_digests") or ():
            try:
                verify_artifact(
                    art_digest,
                    forbidden_tasks=forbidden_set or None,
                    require_prefix_stage=True,
                )
            except ArtifactError as exc:
                manifest = get_artifact(art_digest)
                art_tasks = set(manifest.get("train_tasks") or ()) if isinstance(manifest, dict) else set()
                overlap = sorted(forbidden_set & art_tasks)
                issues.append({
                    "version": label,
                    "harness": harness,
                    "source_run": f"artifact:{art_digest[:12]}",
                    "source_suite": None,
                    "tasks": overlap,
                    "artifact_digest": art_digest,
                    "reason": str(exc),
                })
                continue
            if forbidden_set:
                from ..task.isolation import dev_physical_units, uses_strict_physical_isolation

                if uses_strict_physical_isolation(tuple(forbidden_set)):
                    manifest = get_artifact(art_digest)
                    art_tasks = set(manifest.get("train_tasks") or ()) if isinstance(manifest, dict) else set()
                    art_units = {u for tid in art_tasks for u in dev_physical_units(tid)}
                    if art_units:
                        overlap_tasks = sorted(
                            tid for tid in forbidden_set if (dev_physical_units(tid) & art_units)
                        )
                        if overlap_tasks:
                            shared_n = len({
                                u for tid in overlap_tasks for u in (dev_physical_units(tid) & art_units)
                            })
                            issues.append({
                                "version": label,
                                "harness": harness,
                                "source_run": f"artifact:{art_digest[:12]}",
                                "source_suite": None,
                                "tasks": overlap_tasks,
                                "artifact_digest": art_digest,
                                "leakage_kind": "physical_well_overlap",
                                "shared_wells": shared_n,
                                "reason": (
                                    f"artifact trained on tasks sharing {shared_n} physical unit(s) "
                                    f"with holdout task(s): {', '.join(overlap_tasks)}"
                                ),
                            })
    return issues


def holdout_leakage(ledger: Ledger, view: dict[str, Any], holdout_tasks: Sequence[str]) -> list[dict[str, Any]]:
    """Detect whether a run's seed/final harness inherited from a prior run whose training tasks overlap
    ``holdout_tasks``.

    Traces ``seed.from_run``, full ``ancestry`` chains, and any prior run that proposed the seed harness.
    """

    holdout_set = set(holdout_tasks)
    if not holdout_set:
        return []
    run_id = view["run_id"]
    proposed_by: dict[str, list[str]] = {}

    def _record_proposed(cand_dig: str, src_run: str) -> None:
        if cand_dig and src_run != run_id:
            runs = proposed_by.setdefault(cand_dig, [])
            if src_run not in runs:
                runs.append(src_run)

    for event in ledger.events(kind="candidate_proposed"):
        _record_proposed(str(event.body.get("digest") or ""), event.run_id)
    for event in ledger.events(kind="bootstrap_step_finished"):
        if event.run_id == run_id:
            continue
        for cand in (event.body.get("candidates") or ()):
            if isinstance(cand, Mapping):
                _record_proposed(str(cand.get("digest") or ""), event.run_id)
        grad_cand = event.body.get("graduated_candidate")
        if isinstance(grad_cand, Mapping):
            _record_proposed(str(grad_cand.get("digest") or ""), event.run_id)
    for event in ledger.events(kind="relay_stage_planned"):
        if event.run_id == run_id:
            continue
        for cand in (event.body.get("candidates") or ()):
            if isinstance(cand, Mapping) and not cand.get("carried_leader"):
                _record_proposed(str(cand.get("digest") or ""), event.run_id)
    for event in ledger.events(kind="candidate_rejected"):
        if event.run_id == run_id:
            continue
        if event.body.get("status") in ("local_pruned", "budget_capped"):
            _record_proposed(str(event.body.get("digest") or ""), event.run_id)
    seed_info_cache: dict[str, tuple[str | None, str | None]] = {}

    def _run_seed_info(src_run: str) -> tuple[str | None, str | None]:
        if src_run in seed_info_cache:
            return seed_info_cache[src_run]
        events = ledger.events(src_run, "evolve_started")
        seed_body = (events[0].body.get("seed") or {}) if events else {}
        f_run = str(seed_body.get("from_run") or "").strip() or None
        s_dig = str(seed_body.get("digest") or "").strip() or None
        seed_info_cache[src_run] = (f_run, s_dig)
        return f_run, s_dig

    leaks: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    version_list = versions(view)
    from ..task.isolation import PhysicalUnit, dev_physical_units, uses_strict_physical_isolation

    check_physical_units = uses_strict_physical_isolation(tuple(holdout_set))
    holdout_units_by_task: dict[str, set[PhysicalUnit]] = (
        {tid: dev_physical_units(tid) for tid in sorted(holdout_set)}
        if check_physical_units
        else {}
    )
    if check_physical_units:
        cur_train = tuple((view.get("suite") or {}).get("train") or ())
        cur_train_units = {u for tid in cur_train for u in dev_physical_units(tid)}
        if cur_train_units:
            self_overlap = sorted(tid for tid, us in holdout_units_by_task.items() if us & cur_train_units)
            if self_overlap:
                shared_n = len({u for tid in self_overlap for u in (holdout_units_by_task[tid] & cur_train_units)})
                for label, harness in version_list:
                    leaks.append({
                        "version": label,
                        "harness": harness,
                        "source_run": run_id,
                        "source_suite": (view.get("suite") or {}).get("id"),
                        "tasks": self_overlap,
                        "leakage_kind": "physical_well_overlap",
                        "shared_wells": shared_n,
                    })

    for label, harness in version_list:
        source_runs: list[str] = []
        seen_runs: set[str] = {run_id}
        pending_runs: list[str] = []
        seen_digests: set[str] = set()
        pending_digests: list[str] = []
        if label == "seed":
            from_run = (view.get("seed") or {}).get("from_run")
            from_run_s = str(from_run) if from_run else ""
            if from_run_s and from_run_s not in seen_runs:
                seen_runs.add(from_run_s)
                source_runs.append(from_run_s)
                pending_runs.append(from_run_s)
        if harness:
            seen_digests.add(harness)
            pending_digests.append(harness)
        while pending_digests or pending_runs:
            while pending_digests:
                cur_dig = pending_digests.pop(0)
                for other in proposed_by.get(cur_dig, ()):
                    if other and other not in seen_runs:
                        seen_runs.add(other)
                        source_runs.append(other)
                        pending_runs.append(other)
                for step in ancestry(ledger, cur_dig, exclude=run_id, limit=None):
                    step_rid = str(step.get("run_id") or "")
                    if step_rid and step_rid not in seen_runs:
                        seen_runs.add(step_rid)
                        source_runs.append(step_rid)
                        pending_runs.append(step_rid)
                    step_seed_dig = str((step.get("seed") or {}).get("digest") or "")
                    if step_seed_dig and step_seed_dig not in seen_digests:
                        seen_digests.add(step_seed_dig)
                        pending_digests.append(step_seed_dig)
            while pending_runs:
                cur_src = pending_runs.pop(0)
                parent_run, parent_seed_dig = _run_seed_info(cur_src)
                if parent_run and parent_run not in seen_runs:
                    seen_runs.add(parent_run)
                    source_runs.append(parent_run)
                    pending_runs.append(parent_run)
                if parent_seed_dig and parent_seed_dig not in seen_digests:
                    seen_digests.add(parent_seed_dig)
                    pending_digests.append(parent_seed_dig)
        for src in source_runs:
            if (label, src) in seen_pairs:
                continue
            src_suite, src_train = _source_train_tasks(ledger, src)
            overlap = sorted(holdout_set & src_train)
            if overlap:
                seen_pairs.add((label, src))
                leaks.append({"version": label, "harness": harness, "source_run": src,
                              "source_suite": src_suite, "tasks": overlap})
                continue
            if check_physical_units and src_train:
                src_units = {u for tid in src_train for u in dev_physical_units(tid)}
                if src_units:
                    phys_overlap = sorted(
                        tid for tid, us in holdout_units_by_task.items() if us & src_units
                    )
                    if phys_overlap:
                        seen_pairs.add((label, src))
                        shared_n = len({
                            u for tid in phys_overlap for u in (holdout_units_by_task[tid] & src_units)
                        })
                        leaks.append({
                            "version": label,
                            "harness": harness,
                            "source_run": src,
                            "source_suite": src_suite,
                            "tasks": phys_overlap,
                            "leakage_kind": "physical_well_overlap",
                            "shared_wells": shared_n,
                        })
    # Audit Mode B standalone model artifacts referenced by seed/final harnesses
    leaks.extend(_audit_version_artifacts(version_list, forbidden_tasks=holdout_set))
    return leaks


def _holdout_expert_until(ledger: Ledger, run_id: str, recorded: dict[str, Any]) -> int:
    """Freeze one ledger sequence cutoff for holdout expert guidance, reused across retries.

    Never hashed into ``exposure_key`` so retries and later expert notes cannot disturb the first-exposure lock.
    """

    persisted = recorded.get("expert_until")
    if isinstance(persisted, int) and not isinstance(persisted, bool):
        return persisted
    finished = ledger.events(run_id, "evolve_finished")
    if finished:
        return finished[-1].seq
    events = ledger.events(run_id)
    return events[-1].seq if events else ledger.last_seq()


def _is_running_holdout_stale(record: Mapping[str, Any]) -> bool:
    """True when a ``running`` holdout episode's recorded owner process on this host is provably gone."""

    if record.get("status") != "running":
        return False
    proc_owner = record.get("owner")
    if not isinstance(proc_owner, Mapping) or proc_owner.get("host") != socket.gethostname():
        return False
    pid = proc_owner.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    booted = _booted_at()
    updated = record.get("updated_at")
    if booted is not None and isinstance(updated, str):
        with contextlib.suppress(ValueError):
            if datetime.fromisoformat(updated).timestamp() < booted:
                return True
    return not _pid_alive(pid)


def _resolve_holdout_repeats(
    config: EvolveConfig,
    view: Mapping[str, Any],
    *,
    n_arms: int,
    n_holdout: int,
    concurrency: int | None,
    repeats: int | None,
    recorded: Mapping[str, Any] | None,
) -> int:
    """Resolve effective holdout replicate count (default up to ``R = 4`` when concurrency and reserve allow).

    Uses ``min(max(config.repeats, 4), max(2, (eff_conc // (2 * n_holdout)) * 2))`` whenever
    ``config.repeats >= 2``, stepping down gracefully (``4 -> 2 -> 1``) only when reserve or deadline
    genuinely requires fewer waves.
    """

    if repeats is not None:
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValueError(f"repeats must be a positive integer, got {repeats!r}")
        return int(repeats)
    if isinstance(recorded, Mapping) and recorded.get("versions"):
        rec_reps = recorded.get("repeats")
        if isinstance(rec_reps, int) and not isinstance(rec_reps, bool) and rec_reps >= 1:
            return int(rec_reps)
        return 1
    if int(config.repeats) <= 1:
        return 1
    eff_conc = max(1, int(concurrency or config.concurrency))
    eff_arms = max(1, int(n_arms))
    eff_holdout = max(1, int(n_holdout))
    target = resolve_holdout_target_repeats(config, eff_arms, eff_holdout, eff_conc)
    if target <= 1:
        return 1
    reserve_s = compute_holdout_verify_reserve_seconds(
        config,
        view,
        holdout_task_count=n_holdout,
        assume_two_arms=(n_arms >= 2),
        concurrency=eff_conc,
    )
    if reserve_s <= 0.0:
        return 1
    avail_s = reserve_s
    if config.deadline_unix is not None:
        rem_dl = float(config.deadline_unix) - time.time()
        if rem_dl > 0.0:
            avail_s = rem_dl
    candidate_reps = sorted({r for r in (target, 4, 2, 1) if 1 <= r <= target}, reverse=True)
    for cand_r in candidate_reps:
        if cand_r <= 1:
            return 1
        waves_r = max(1, math.ceil((eff_arms * eff_holdout * cand_r) / eff_conc))
        need_s = waves_r * (float(config.minutes) * 60.0) + 300.0
        if avail_s >= need_s:
            return cand_r
    return 1


def _holdout_replicate_conditions(base_conditions: Mapping[str, Any], rep_idx: int) -> dict[str, Any]:
    """Per-replicate exposure conditions (replicate 0 stays byte-identical to legacy n=1 exposure keys)."""

    cond = dict(base_conditions)
    if rep_idx > 0:
        cond["replicate"] = int(rep_idx)
    return cond


def _aggregate_holdout_task_replicates(
    rep_map: Mapping[int, dict[str, Any]],
    *,
    eff_repeats: int,
) -> dict[str, Any]:
    """Build backward-compatible per-task holdout entry preserving legacy schema and attaching ``replicates``."""

    ordered = [rep_map[i] for i in sorted(rep_map)]
    if not ordered:
        return {}
    if eff_repeats == 1 and len(ordered) == 1:
        return dict(ordered[0])
    ok_reps = [
        r for r in ordered
        if r.get("status") in SCORED_STATUSES
        and r.get("infra_valid", True)
        and score_usable(r.get("score_status"), r.get("score_rejudged"))
        and r.get("predictions")
    ]
    primary = dict(ok_reps[0] if ok_reps else ordered[0])
    ok_scores = [
        float(r["score"])
        for r in ok_reps
        if isinstance(r.get("score"), (int, float))
        and not isinstance(r.get("score"), bool)
        and math.isfinite(float(r["score"]))
    ]
    if ok_scores:
        primary["score"] = float(np.mean(ok_scores))
    primary["replicates"] = [dict(r) for r in ordered]
    primary["replicate_count"] = len(ordered)
    primary["usable_replicates"] = len(ok_reps)
    return primary


class _CombinedCancelEvent:
    """Composite cancel event tripped by either caller cancellation or an intra-verification circuit breaker."""

    __slots__ = ("_primary", "_secondary")

    def __init__(self, primary: threading.Event, secondary: threading.Event) -> None:
        self._primary = primary
        self._secondary = secondary

    def is_set(self) -> bool:
        return self._primary.is_set() or self._secondary.is_set()

    def set(self) -> None:
        self._secondary.set()

    def wait(self, timeout: float | None = None) -> bool:
        if self.is_set():
            return True
        if timeout is None:
            while not self.is_set():
                if self._primary.wait(0.05) or self._secondary.wait(0.05):
                    return True
            return True
        end = time.monotonic() + max(0.0, float(timeout))
        while True:
            if self.is_set():
                return True
            left = end - time.monotonic()
            if left <= 0.0:
                return False
            step = min(0.05, left)
            if self._primary.wait(step) or self._secondary.wait(step):
                return True


def _resolve_holdout_dispatch_concurrency(
    config: EvolveConfig,
    view: Mapping[str, Any] | None,
    *,
    concurrency: int | None = None,
    attempts: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    hardware: Mapping[str, Any] | None = None,
    excess_slow_wait_seconds: float | None = None,
) -> int:
    """Resolve unified AIMD-, slow-stream-, and hardware-aware dispatch concurrency for holdout verification."""

    requested = max(1, int(concurrency if concurrency is not None else config.concurrency))
    return resolve_dispatch_concurrency(
        requested,
        config=config,
        view=view,
        hardware=hardware,
        excess_slow_wait_seconds=excess_slow_wait_seconds,
        attempts=attempts,
        apply_hardware_cap=True,
    )


def _holdout_quota_error(result: Mapping[str, Any]) -> str | None:
    """Return permanent billing/quota exhaustion detail if an episode result indicates quota exhaustion."""

    gw = result.get("gateway") if isinstance(result.get("gateway"), Mapping) else {}
    up_err = str(result.get("upstream_error") or gw.get("quota_exhausted_error") or result.get("error") or "").strip()
    if bool(result.get("quota_exhausted")) or bool(gw.get("quota_exhausted")):
        return up_err or "upstream billing/quota exhausted"
    if up_err and is_quota_exhausted_error(None, up_err):
        return up_err
    return None


def verify_holdout(ledger_path: Path, run_id: str, *, concurrency: int | None = None,
                   cancel: threading.Event | None = None,
                   allow_unverified_gates: bool = False,
                   force: bool = False,
                   repeats: int | None = None,
                   settle_no_change: bool = False) -> dict[str, Any]:
    """Setting ``cancel`` stops the running episodes (recorded as interrupted, so they may run again).

    Setting ``force=True`` reclaims orphaned ``running`` holdout attempts and unstarted exposure claims left
    behind by a crashed/preempted VM without ever re-running already-scored valid holdout episodes.
    Setting ``repeats`` runs ``repeats`` independent holdout episodes per ``(version, task)`` (defaulting to
    ``resolve_holdout_target_repeats(...)`` up to ``R = 4`` when concurrency and reserve allow) and passes all
    replicate ``Evaluation`` objects into ``_compare`` with a backward-compatible ledger schema.
    When ``final == seed`` (0 adoptions in a run/rollover), cleanly settles holdout with ``complete=True``
    and ``status="no_change_from_seed"`` (inheriting parent verified holdout metadata when available) rather
    than burning GPU/CPU compute on a 1-arm comparison that unconditionally returns ``decision=None``.
    """

    view = _finished_view(ledger_path, run_id)
    config = EvolveConfig.from_dict(view["config"])
    suite = suite_spec(config.suite)
    if suite.digest != view["suite"]["digest"]:
        raise ValueError("the suite differs from the one this run used")
    tasks = suite.tasks("holdout")
    if not tasks:
        raise ValueError(f"suite {suite.id} has no holdout tasks")
    req_probes = bool(getattr(getattr(suite, "gates", None), "require_probes", False))
    conditions = holdout_conditions(config, require_probes=req_probes)
    expected_protocol = judge_protocol_for(config.model_tools_enabled)
    recorded = view["verification"]["holdout"] or {}
    version_list = versions(view)
    seed_only_no_change = (
        len(version_list) == 1
        and version_list[0][0] == "seed"
        and (
            bool(settle_no_change)
            or bool(config.parent_run_id)
            or int(config.rollover_index or 0) > 0
            or (
                isinstance(recorded, Mapping)
                and (recorded.get("status") == "no_change_from_seed" or bool(recorded.get("no_change_from_seed")))
            )
        )
    )
    eff_repeats = _resolve_holdout_repeats(
        config,
        view,
        n_arms=len(version_list),
        n_holdout=len(tasks),
        concurrency=concurrency,
        repeats=repeats,
        recorded=recorded,
    )
    rep_results: dict[str, dict[str, dict[int, dict[str, Any]]]] = {
        label: {task.id: {} for task in tasks} for label, _ in version_list
    }
    with Ledger(ledger_path) as ledger:
        leaks = holdout_leakage(ledger, view, [task.id for task in tasks])
        if leaks:
            detail = "; ".join(
                (
                    f"{item['version']} ({item['harness'][:12]}) artifact {item['artifact_digest'][:12]} "
                    f"failed audit: {item['reason']}"
                    if item.get("artifact_digest")
                    else f"{item['version']} ({item['harness'][:12]}) inherited from {item['source_run']}"
                    + (f" [{item['source_suite']}]" if item.get("source_suite") else "")
                    + (
                        f" shares {item['shared_wells']} physical unit(s) with holdout task(s): "
                        f"{', '.join(item['tasks'])}"
                        if item.get("leakage_kind") == "physical_well_overlap"
                        else f" trained on holdout task(s): {', '.join(item['tasks'])}"
                    )
                )
                for item in leaks
            )
            raise LeakageError(f"holdout isolation violated: {detail}")
        expert_until = _holdout_expert_until(ledger, run_id, recorded)
        if seed_only_no_change:
            seed_dig = str(version_list[0][1])
            if (
                isinstance(recorded, Mapping)
                and recorded.get("complete") is True
                and (recorded.get("status") == "no_change_from_seed" or recorded.get("no_change_from_seed"))
                and str(((recorded.get("versions") or {}).get("seed") or {}).get("digest") or "") == seed_dig
                and list(recorded.get("tasks") or ()) == [task.id for task in tasks]
            ):
                return dict(recorded)
            inh_run, inh_summary, inh_means = _find_parent_verified_holdout(
                ledger,
                view,
                suite_id=suite.id,
                seed_digest=seed_dig,
            )
            settled_body: dict[str, Any] = {
                "tasks": [task.id for task in tasks],
                "versions": {"seed": {"digest": seed_dig, "episodes": {}}},
                "judge_protocol": (
                    inh_summary.get("judge_protocol")
                    if isinstance(inh_summary, Mapping) and inh_summary.get("judge_protocol")
                    else expected_protocol
                ),
                "expert_until": expert_until,
                "means": inh_means,
                "decision": {
                    "adopted": False,
                    "delta": 0.0,
                    "interval": [0.0, 0.0],
                    "reason": "no_change_from_seed",
                    "no_change_from_seed": True,
                },
                "missing": [],
                "complete": True,
                "status": "no_change_from_seed",
                "no_change_from_seed": True,
                **(
                    {
                        "inherited_from_run": inh_run,
                        "inherited_holdout": inh_summary,
                    }
                    if inh_run and inh_summary
                    else {}
                ),
            }
            if recorded and settled_body == {key: value for key, value in recorded.items() if key != "at"}:
                return dict(recorded)
            ledger.append(run_id, "holdout_verified", settled_body)
            return settled_body
        recorded_corrupt: dict[tuple[str, str, int], dict[str, Any]] = {}
        for label, harness in version_list:
            held = ((recorded.get("versions") or {}).get(label) or {}).get("episodes") or {}
            for task in tasks:
                entry = held.get(task.id) or {}
                raw_reps = entry.get("replicates")
                if isinstance(raw_reps, list) and raw_reps:
                    cand_reps = [
                        (idx, r_item)
                        for idx, r_item in enumerate(raw_reps[:eff_repeats])
                        if isinstance(r_item, Mapping)
                    ]
                elif entry:
                    cand_reps = [(0, entry)]
                else:
                    cand_reps = []
                for rep_idx, rep_entry in cand_reps:
                    valid = _holdout_record(ledger, rep_entry.get("episode"), harness, task.id, conditions)
                    if valid:
                        rec_entry = _entry(valid, reused=True)
                        if _prediction_intact(rec_entry):
                            rep_results[label][task.id][rep_idx] = rec_entry
                        elif _prediction_present_corrupt(rec_entry):
                            recorded_corrupt[(label, task.id, rep_idx)] = rec_entry

    all_rec_entries = [
        r_ent
        for by_task in rep_results.values()
        for r_map in by_task.values()
        for r_ent in r_map.values()
    ]
    protocols = {entry.get("judge_protocol") for entry in all_rec_entries}
    protocol_ok = (
        protocols == {expected_protocol}
        if config.model_tools_enabled
        else (len(protocols) == 1 and all(p in (None, expected_protocol) for p in protocols))
    )
    recorded_reps_match = (
        int(recorded.get("repeats") or 1) == eff_repeats
        if isinstance(recorded, Mapping) and recorded
        else False
    )
    if (complete(recorded) and recorded["tasks"] == [task.id for task in tasks] and protocol_ok
            and recorded_reps_match
            and {label: item.get("digest") for label, item in recorded["versions"].items()} == dict(version_list)
            and all(
                len(rep_results[label][task.id]) == eff_repeats
                for label, _ in version_list
                for task in tasks
            )
            and all(_prediction_intact(entry) for entry in all_rec_entries)):
        return recorded

    benches: dict[str, Bench] = {}
    for task in tasks:
        _open(task.id, benches)
    stale = config.minutes * 60 + 900
    jobs: list[tuple[str, str, Any, int, str]] = []
    holdout_keys: set[str] = set()
    with Ledger(ledger_path) as ledger:
        attempts = _attempts(ledger)
    for label, harness in version_list:
        for task in tasks:
            for rep_idx in range(eff_repeats):
                rep_cond = _holdout_replicate_conditions(conditions, rep_idx)
                key = exposure_key(benches[task.id], harness, SCORED_STAGE, HOLDOUT, conditions=rep_cond)
                holdout_keys.add(key)
                if rep_idx in rep_results[label][task.id]:
                    continue
                done = [record for record in attempts.get(key, [])
                        if record["status"] in SCORED_STATUSES
                        and score_usable((record.get("scored") or {}).get("status"),
                                         (record.get("scored") or {}).get("rejudged"))
                        and _holdout_episode_infra_valid(record, budget_seconds=float(config.minutes) * 60.0)
                        and _ran_under(conditions_of(record), conditions)]
                if done:
                    done_entries = [_entry(record, reused=True) for record in done]
                    intact = [item for item in done_entries if _prediction_intact(item)]
                    corrupt = [item for item in done_entries if _prediction_present_corrupt(item)]
                    if intact:
                        rep_results[label][task.id][rep_idx] = intact[-1]
                    elif corrupt:
                        # On-disk corrupt/digest-mismatched file: refuse second-bite re-run.
                        rep_results[label][task.id][rep_idx] = corrupt[-1]
                    else:
                        # On-disk scored.npz is missing (e.g. rolled-over VM without parent trajectories):
                        # NEVER bind a broken record; queue a fresh evaluation instead.
                        jobs.append((label, harness, task, rep_idx, key))
                elif (label, task.id, rep_idx) in recorded_corrupt:
                    rep_results[label][task.id][rep_idx] = recorded_corrupt[(label, task.id, rep_idx)]
                else:
                    jobs.append((label, harness, task, rep_idx, key))

    user_cancel = cancel if cancel is not None else threading.Event()
    quota_tripped = threading.Event()
    job_cancel = _CombinedCancelEvent(user_cancel, quota_tripped)
    quota_lock = threading.Lock()
    quota_errors: list[str] = []
    live_slow_lock = threading.Lock()
    live_slow_waits: list[float] = []

    def _record_live_slow_wait(result: Mapping[str, Any]) -> None:
        stats = result.get("stats") if isinstance(result.get("stats"), Mapping) else {}
        gw = result.get("gateway") if isinstance(result.get("gateway"), Mapping) else {}
        has_telem = bool(stats) or bool(gw) or any(
            k in result for k in ("excess_slow_wait_seconds", "throttle_excess_seconds")
        )
        if not has_telem:
            return
        best = 0.0
        for src in (result, stats, gw):
            for key_name in ("excess_slow_wait_seconds", "throttle_excess_seconds"):
                val = _finite_float(src.get(key_name))
                if val is not None and val > best:
                    best = float(val)
        with live_slow_lock:
            live_slow_waits.append(best)

    def _trip_quota(detail: str) -> None:
        clean = str(detail or "").strip()[:500]
        with quota_lock:
            if clean and clean not in quota_errors:
                quota_errors.append(clean)
        quota_tripped.set()

    def _quota_aborted_entry(task_id: str, rep_idx: int) -> dict[str, Any]:
        with quota_lock:
            q_err = quota_errors[0] if quota_errors else "upstream billing/quota exhausted"
        return {
            "episode": None,
            "task": task_id,
            "status": "quota_aborted",
            "error": q_err,
            "score": None,
            "interval": None,
            "predictions": None,
            "predictions_digest": None,
            "judge_protocol": None,
            "reused": False,
            "quota_exhausted": True,
            **({"replicate": int(rep_idx)} if eff_repeats > 1 else {}),
        }

    def run(job: tuple[str, str, Any, int, str]) -> tuple[str, str, int, dict[str, Any]]:
        label, _harness, task, rep_idx, key = job
        if user_cancel.is_set():
            raise Cancelled("the verification was cancelled")
        if quota_tripped.is_set():
            return label, task.id, rep_idx, _quota_aborted_entry(task.id, rep_idx)
        with _stage_lock(ecogym_home() / "verifications" / "holdout-exposures" / f"{key}.lock", run_id, HOLDOUT):
            return run_claimed(job)

    model_context = _build_verify_model_context(
        config,
        run_id=run_id,
        allowed_train_tasks=[t.id for t in suite.tasks("train")],
        forbidden_tasks=[t.id for t in tasks],
    )

    def run_claimed(job: tuple[str, str, Any, int, str]) -> tuple[str, str, int, dict[str, Any]]:
        label, harness, task, rep_idx, key = job
        if user_cancel.is_set():
            raise Cancelled("the verification was cancelled")
        if quota_tripped.is_set():
            return label, task.id, rep_idx, _quota_aborted_entry(task.id, rep_idx)
        with Ledger(ledger_path) as ledger:  # claimed right before the episode, so a claim soon has an attempt
            if not ledger.claim_exposure(key, task=task.id, stage=HOLDOUT, method=harness, run_id=run_id):
                tried = _attempts(ledger, {key}).get(key, [])
                done = [record for record in tried if record["status"] in SCORED_STATUSES
                        and score_usable((record.get("scored") or {}).get("status"),
                                         (record.get("scored") or {}).get("rejudged"))
                        and _holdout_episode_infra_valid(record, budget_seconds=float(config.minutes) * 60.0)
                        and _ran_under(conditions_of(record), conditions)]
                if done:  # another verification finished it meanwhile
                    done_entries = [_entry(record, reused=True) for record in done]
                    intact = [item for item in done_entries if _prediction_intact(item)]
                    corrupt = [item for item in done_entries if _prediction_present_corrupt(item)]
                    if intact:
                        return label, task.id, rep_idx, intact[-1]
                    if corrupt:
                        return label, task.id, rep_idx, corrupt[-1]
                claim = next((item for item in ledger.exposures(task=task.id) if item["key"] == key), None)
                live = [record for record in tried
                        if (
                            (
                                record["status"] == "running"
                                and not force
                                and not _is_running_holdout_stale(record)
                            )
                            or (
                                record["status"] != "running"
                                and record["status"] not in RETRYABLE
                                and score_usable((record.get("scored") or {}).get("status"),
                                                 (record.get("scored") or {}).get("rejudged"))
                                and _holdout_episode_infra_valid(record, budget_seconds=float(config.minutes) * 60.0)
                                and (
                                    _prediction_intact(_entry(record))
                                    or _prediction_present_corrupt(_entry(record))
                                )
                            )
                        )
                        and _age(record["updated_at"]) < stale]
                claim_aborted_by_prior_quota = (
                    claim is not None
                    and str(claim.get("run_id") or "") == str(run_id)
                    and isinstance(recorded, Mapping)
                    and bool(recorded.get("quota_exhausted"))
                    and isinstance(recorded.get("at"), str)
                    and isinstance(claim.get("at"), str)
                    and str(recorded["at"]) >= str(claim["at"])
                )
                if live or (
                    not force
                    and not tried
                    and claim is not None
                    and not claim_aborted_by_prior_quota
                    and _age(claim["at"]) < CLAIM_GRACE
                ):
                    raise PermissionError(f"{label} {harness[:12]} on {task.id} is being verified elsewhere "
                                          f"({live[-1]['episode'] if live else 'starting'})")
        entry: dict[str, Any] = {}
        best_scored_entry: dict[str, Any] | None = None
        rep_suffix = f" r{rep_idx}" if eff_repeats > 1 else ""
        for attempt in range(config.retries + 1):
            if user_cancel.is_set():
                raise Cancelled("the verification was cancelled")
            if quota_tripped.is_set():
                entry = best_scored_entry if best_scored_entry is not None else _quota_aborted_entry(task.id, rep_idx)
                break
            episode = EpisodeConfig(task=task.id, harness=harness, minutes=config.minutes, tokens=config.tokens,
                                    model=config.model, reasoning_effort=config.episode_reasoning_effort,
                                    label=f"{run_id} 留出验证 {label} {task.id}{rep_suffix}",
                                    limits=config.limits, timeouts=config.timeouts,
                                    expert_until=expert_until,
                                    local_selection=config.local_selection,
                                    require_probes=req_probes,
                                    min_probe_pass_rate=getattr(
                                        getattr(suite, "gates", None), "min_probe_pass_rate", None
                                    ),
                                    model_tools_enabled=config.model_tools_enabled,
                                    model_pretrained_enabled=config.model_pretrained_enabled,
                                    model_training_enabled=config.model_training_enabled,
                                    model_acquire_enabled=config.model_acquire_enabled,
                                    enabled_models=config.enabled_models,
                                    model_device=config.model_device,
                                    model_train_seconds=config.model_train_seconds,
                                    model_max_trains_per_gen=config.model_max_trains_per_gen,
                                    context={"evolution": run_id, "role": HOLDOUT, "version": label,
                                             "exposure": key, "attempt": attempt,
                                             **({"replicate": int(rep_idx)} if eff_repeats > 1 else {}),
                                             **({"require_probes": True} if req_probes else {})})
            try:
                ep_kwargs: dict[str, Any] = {"bench": benches[task.id], "cancel": job_cancel}
                if model_context is not None:
                    ep_kwargs["model_context"] = model_context
                result = run_episode(episode, ledger_path, **ep_kwargs)
            except KeyboardInterrupt:
                raise
            except Cancelled:
                if user_cancel.is_set():
                    raise
                entry = best_scored_entry if best_scored_entry is not None else _quota_aborted_entry(task.id, rep_idx)
                break
            except ServiceDown as sd_error:
                is_sd_quota = bool(getattr(sd_error, "quota_exhausted", False)) or is_quota_exhausted_error(
                    None, str(sd_error)
                )
                if is_sd_quota:
                    _trip_quota(str(sd_error))
                sd_entry = {
                    "episode": getattr(sd_error, "episode", None),
                    "task": task.id,
                    "status": "infra_failed",
                    "error": f"ServiceDown: {sd_error}"[:1000],
                    "score": None,
                    "interval": None,
                    "predictions": None,
                    "predictions_digest": None,
                    "judge_protocol": None,
                    "reused": False,
                    **({"quota_exhausted": True} if is_sd_quota else {}),
                    **({"replicate": int(rep_idx)} if eff_repeats > 1 else {}),
                }
                entry = best_scored_entry if best_scored_entry is not None else sd_entry
                break
            except Exception as error:
                err_text = f"{type(error).__name__}: {error}"[:1000]
                is_q_err = is_quota_exhausted_error(None, err_text)
                err_entry = {
                    "episode": getattr(error, "episode", None), "task": task.id, "status": "error",
                    "error": err_text, "score": None, "interval": None,
                    "predictions": None, "predictions_digest": None, "judge_protocol": None, "reused": False,
                    **({"quota_exhausted": True} if is_q_err else {}),
                    **({"replicate": int(rep_idx)} if eff_repeats > 1 else {}),
                }
                if is_q_err:
                    _trip_quota(err_text)
                    entry = best_scored_entry if best_scored_entry is not None else err_entry
                    break
                entry = best_scored_entry if best_scored_entry is not None else err_entry
                continue
            _record_live_slow_wait(result)
            scored = result.get("scored") or {}
            ep_outcome = classify_episode_outcome(
                result,
                scored=scored if isinstance(scored, Mapping) else None,
                budget_seconds=float(config.minutes) * 60.0,
            )
            q_detail = _holdout_quota_error(result)
            attempt_entry = {
                "episode": result["episode"], "task": task.id, "status": result["status"],
                "score": result.get("score"), "interval": scored.get("interval"),
                "predictions": result.get("predictions"),
                "predictions_digest": scored.get("predictions_digest"),
                "judge_protocol": scored.get("judge_protocol"),
                "score_status": scored.get("status"),
                "score_rejudged": bool(scored.get("rejudged")), "reused": False,
                **({"replicate": int(rep_idx)} if eff_repeats > 1 else {}),
                **(
                    {"infra_valid": False, "infra_invalid_reason": ep_outcome.invalid_reason}
                    if not ep_outcome.infra_valid
                    else {}
                ),
                **({"quota_exhausted": True, "upstream_error": q_detail[:500]} if q_detail else {}),
            }
            if attempt_entry.get("score") is not None and (
                best_scored_entry is None
                or (ep_outcome.infra_valid and not best_scored_entry.get("infra_valid", True))
            ):
                best_scored_entry = attempt_entry
            if q_detail is not None:
                _trip_quota(q_detail)
                # Preserve any previously scored attempt (never overwrite with an unscored quota 429 failure).
                if best_scored_entry is not None and attempt_entry.get("score") is None:
                    entry = {**best_scored_entry, "quota_exhausted": True}
                else:
                    entry = attempt_entry
                break
            entry = (
                best_scored_entry
                if (best_scored_entry is not None and attempt_entry.get("score") is None)
                else attempt_entry
            )
            if ep_outcome.infra_valid:
                break
        return label, task.id, rep_idx, entry

    def _record_holdout_entry(label: str, task_id: str, rep_idx: int, entry: dict[str, Any]) -> None:
        existing_slot = rep_results[label][task_id].get(rep_idx)
        if (
            isinstance(existing_slot, Mapping)
            and existing_slot.get("status") in SCORED_STATUSES
            and existing_slot.get("infra_valid", True)
            and _prediction_intact(existing_slot)
            and entry.get("score") is None
        ):
            return
        rep_results[label][task_id][rep_idx] = entry

    def _run_staggered(delay: float, job: tuple[str, str, Any, int, str]) -> tuple[str, str, int, dict[str, Any]]:
        if delay > 0.0 and job_cancel.wait(delay):
            if user_cancel.is_set():
                raise Cancelled("the verification was cancelled")
            label, _harness, task, rep_idx, _key = job
            return label, task.id, rep_idx, _quota_aborted_entry(task.id, rep_idx)
        return run(job)

    try:
        if jobs:
            if user_cancel.is_set():
                raise Cancelled("the verification was cancelled")
            requested_concurrency = max(1, int(concurrency if concurrency is not None else config.concurrency))
            hw_cap = resolve_hardware_dispatch_cap(requested_concurrency, config=config)
            relevant_attempts = {k: v for k, v in attempts.items() if k in holdout_keys}
            seeded_slow_wait = recent_run_excess_slow_wait_seconds(view, attempts=relevant_attempts)

            def _current_dispatch_limit() -> int:
                with live_slow_lock:
                    live_samples = list(live_slow_waits)
                if len(live_samples) >= 2:
                    ordered = sorted(live_samples)
                    mid = len(ordered) // 2
                    live_med = (
                        ordered[mid]
                        if len(ordered) % 2 == 1
                        else 0.5 * (ordered[mid - 1] + ordered[mid])
                    )
                    slow_hint: float | None = live_med if live_med > 0.0 else None
                else:
                    slow_hint = seeded_slow_wait
                return resolve_dispatch_concurrency(
                    hw_cap,
                    excess_slow_wait_seconds=slow_hint,
                    apply_hardware_cap=False,
                )

            initial_limit = max(1, min(len(jobs), _current_dispatch_limit()))
            stagger_wave = initial_limit > 4 and len(jobs) > 4 and HOLDOUT_STAGGER_SECONDS > 0.0
            with ThreadPoolExecutor(max_workers=initial_limit, thread_name_prefix="holdout") as pool:
                in_flight: dict[Future[tuple[str, str, int, dict[str, Any]]], tuple[str, str, Any, int, str]] = {}
                next_idx = 0
                launch_idx = 0

                def _submit_available() -> None:
                    nonlocal next_idx, launch_idx
                    if quota_tripped.is_set() or user_cancel.is_set():
                        return
                    cur_limit = max(1, min(initial_limit, _current_dispatch_limit()))
                    while next_idx < len(jobs) and len(in_flight) < cur_limit:
                        if quota_tripped.is_set() or user_cancel.is_set():
                            break
                        job = jobs[next_idx]
                        next_idx += 1
                        delay = (
                            min(HOLDOUT_STAGGER_SECONDS * launch_idx, HOLDOUT_STAGGER_MAX_SECONDS)
                            if (stagger_wave and launch_idx < initial_limit)
                            else 0.0
                        )
                        launch_idx += 1
                        fut = pool.submit(_run_staggered, delay, job)
                        in_flight[fut] = job

                try:
                    _submit_available()
                    while in_flight:
                        done_futs, _ = wait_futures(tuple(in_flight), return_when=FIRST_COMPLETED)
                        for future in done_futs:
                            job = in_flight.pop(future)
                            try:
                                label, task_id, rep_idx, entry = future.result()
                            except (Cancelled, FutureCancelledError):
                                if user_cancel.is_set():
                                    raise
                                label, _harness, task, rep_idx, _key = job
                                task_id = task.id
                                entry = _quota_aborted_entry(task_id, rep_idx)
                            _record_holdout_entry(label, task_id, rep_idx, entry)
                        if quota_tripped.is_set():
                            for other_f in list(in_flight):
                                if not other_f.done():
                                    other_f.cancel()
                        elif user_cancel.is_set():
                            raise Cancelled("the verification was cancelled")
                        else:
                            _submit_available()
                    if quota_tripped.is_set():
                        while next_idx < len(jobs):
                            label, _harness, task, rep_idx, _key = jobs[next_idx]
                            next_idx += 1
                            _record_holdout_entry(label, task.id, rep_idx, _quota_aborted_entry(task.id, rep_idx))
                except BaseException:
                    user_cancel.set()
                    for future in in_flight:
                        future.cancel()
                    raise
        results: dict[str, dict[str, dict[str, Any]]] = {
            label: {
                task.id: _aggregate_holdout_task_replicates(
                    rep_results[label][task.id], eff_repeats=eff_repeats
                )
                for task in tasks
            }
            for label, _ in version_list
        }
        evaluations: dict[str, dict[str, tuple[Evaluation, ...]]] = {}
        missing = []
        with quota_lock:
            quota_msg = quota_errors[0] if quota_errors else ""
        for label, _ in version_list:
            for task in tasks:
                task_id = task.id
                task_evals: list[Evaluation] = []
                for rep_idx in range(eff_repeats):
                    entry = rep_results[label][task_id].get(rep_idx) or {}
                    rep_tag = {"replicate": rep_idx} if eff_repeats > 1 else {}
                    if (entry.get("status") in SCORED_STATUSES
                            and entry.get("infra_valid", True)
                            and score_usable(entry.get("score_status"), entry.get("score_rejudged"))
                            and entry.get("predictions")):
                        try:
                            evaluation = load_predictions(Path(entry["predictions"]), benches[task_id],
                                                          expect=entry.get("predictions_digest"))
                        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
                            missing.append({
                                "version": label, "task": task_id, "reason": "predictions_unavailable", **rep_tag
                            })
                        else:
                            task_evals.append(evaluation)
                    else:
                        if entry.get("quota_exhausted") or entry.get("status") == "quota_aborted":
                            miss_reason = "quota_exhausted"
                        elif entry.get("status") in SCORED_STATUSES and not entry.get("infra_valid", True):
                            miss_reason = "infra_invalid_episode"
                        else:
                            miss_reason = "unscored_episode"
                        miss_detail = (
                            entry.get("infra_invalid_reason")
                            if miss_reason == "infra_invalid_episode"
                            else (
                                entry.get("upstream_error") or entry.get("error") or quota_msg
                                if miss_reason == "quota_exhausted"
                                else None
                            )
                        )
                        missing.append({
                            "version": label,
                            "task": task_id,
                            "reason": miss_reason,
                            **rep_tag,
                            **({"detail": str(miss_detail)[:300]} if miss_detail else {}),
                        })
                if len(task_evals) == eff_repeats:
                    evaluations.setdefault(label, {})[task_id] = tuple(task_evals)
        diagnostic_probes = (
            _collect_holdout_diagnostic_probes(
                ledger_path,
                results,
                evaluations,
                benches,
                config,
                model_context=model_context,
                cancel=user_cancel,
            )
            if evaluations
            else None
        )
    finally:
        if model_context is not None:
            model_context.release_http_session()
    protocols = {
        rep_ent.get("judge_protocol")
        for label, tasks_ in evaluations.items()
        for task_id in tasks_
        for rep_ent in rep_results[label][task_id].values()
    }
    protocol_mismatch = len(protocols) > 1 or any(
        p != expected_protocol and (config.model_tools_enabled or p is not None)
        for p in protocols
    )
    if protocol_mismatch:
        missing.extend({"version": label, "task": task, "reason": "mixed_judge_protocols"}
                       for label, tasks_ in evaluations.items() for task in tasks_
                       if any(
                           rep_ent.get("judge_protocol") != expected_protocol
                           for rep_ent in rep_results[label][task].values()
                       ))
    holdout_diagnostics = _collect_stage_diagnostics(evaluations, benches)
    raw_holdout_probes = (
        diagnostic_probes.get("by_version") if isinstance(diagnostic_probes, Mapping) else None
    )
    holdout_probes: dict[str, dict[str, Mapping[str, Any]]] | None = None
    if isinstance(raw_holdout_probes, Mapping):
        non_blocking_diag = (
            bool(diagnostic_probes.get("non_blocking"))
            if isinstance(diagnostic_probes, Mapping)
            else False
        )
        holdout_probes = {}
        for ver_label, per_t in raw_holdout_probes.items():
            if not isinstance(per_t, Mapping):
                continue
            mapped: dict[str, Mapping[str, Any]] = {}
            for tid, psum in per_t.items():
                if (
                    non_blocking_diag
                    and isinstance(psum, Mapping)
                    and str(psum.get("probe_status") or "").strip().lower() == "skipped_unavailable"
                ):
                    mapped[tid] = {**psum, "probe_status": "skipped_inactive"}
                elif isinstance(psum, Mapping):
                    mapped[tid] = psum
            holdout_probes[str(ver_label)] = mapped
    seed_is_naive = _seed_is_naive_template(view)
    body = {"tasks": [task.id for task in tasks],
            "versions": {label: {"digest": harness, "episodes": results[label]} for label, harness in version_list},
            "judge_protocol": next(iter(protocols)) if len(protocols) == 1 else None,
            "expert_until": expert_until,
            **({"repeats": eff_repeats} if eff_repeats > 1 else {}),
            "means": _means(results),
            "decision": None if missing else _compare(
                evaluations,
                suite.gates,
                {"holdout": run_id},
                probes_by_version=holdout_probes,
                diagnostics_by_version=holdout_diagnostics,
                benches=benches,
                allow_unverified_gates=allow_unverified_gates,
                incumbent_is_naive_template=seed_is_naive,
                allow_pareto=False,
            ),
            "missing": missing, "complete": not missing,
            "status": verification_status(missing, complete=not missing),
            **(
                {
                    "quota_exhausted": True,
                    "aborted_reason": "quota_exhausted",
                    **({"quota_error": quota_msg[:500]} if quota_msg else {}),
                }
                if quota_tripped.is_set()
                else {}
            )}
    if diagnostic_probes is not None:
        body["diagnostic_probes"] = diagnostic_probes
    with Ledger(ledger_path) as ledger:
        if recorded and body == {key: value for key, value in recorded.items() if key != "at"}:
            return recorded
        ledger.append(run_id, "holdout_verified", body)
    return body


def _judged(ledger: Ledger) -> dict[str, dict[str, Any]]:
    """Recorded sealed results by exposure key, from any run: per-task events and complete verifications."""

    found: dict[str, dict[str, Any]] = {}
    for event in ledger.events(kind="sealed_verified"):
        for version in (event.body.get("versions") or {}).values():
            for item in (version.get("tasks") or {}).values():
                if item.get("exposure_key"):
                    found[item["exposure_key"]] = {**item, "run_id": event.run_id}
    for event in ledger.events(kind="sealed_task"):
        found[event.body["exposure_key"]] = {**event.body, "run_id": event.run_id}
    return found


def _frozen_validation(ledger: Ledger, run_id: str, *, protocol: str | None = None) -> dict[tuple[str, str], list[str]]:
    """The first episode-backed plan this run opened for a harness and task, including plans waiting for programs."""

    expected_protocol = protocol or judge_protocol_for(False)
    frozen = {}
    for event in ledger.events(run_id, "sealed_task"):
        body = event.body
        if (body.get("stage") == "validation" and body.get("judge_protocol") == expected_protocol
                and (plan := body.get("plan")) and plan.get("mode", "episodes") != TEMPLATE_DIRECT):
            frozen.setdefault((body["harness"], body["task"]), plan["episodes"])
    return frozen


def sealed_plan(ledger: Ledger, view: dict[str, Any], suite: Any, stage: str, *,
                prefer_episodes_on_mixed: bool = False
                ) -> tuple[list[Look], list[dict[str, Any]]]:
    """What a run's verification on ``stage`` judges, fixed before anything is judged: every version (seed and
    final) on every task of the suite. Use its first plan if it already opened a training task, or the programs
    in its latest finished round; pure fast-track versions with no scored agent episodes on a training task fall
    back to ``template_direct`` (judging their resolved ``template/`` directly under an isolated exposure key).
    A version some run already judged on ``validation`` under the same conditions keeps that look and its
    programs (``_first_looks``). A holdout task uses its holdout episode. On ``final_test``, use the programs
    judged on ``validation``. The (version, task) pairs without programs are listed with why: ``no_program``
    (no scored episode or resolvable fast-track template on a training task), ``awaiting_holdout`` (holdout not
    verified, or not scored there yet) and ``awaiting_validation``."""

    holdout = view["verification"]["holdout"] or {}
    validation = view["verification"]["sealed"].get("validation") or {}
    config = EvolveConfig.from_dict(view["config"])
    expected = holdout_conditions(
        config,
        require_probes=bool(getattr(getattr(suite, "gates", None), "require_probes", False)),
    )
    expected_protocol = judge_protocol_for(config.model_tools_enabled)
    mt_cond = canonical_model_tools_conditions(config)
    train = [task.id for task in suite.tasks("train")]
    frozen = _frozen_validation(ledger, view["run_id"], protocol=expected_protocol) if stage == "validation" else {}
    version_list = versions(view)
    trained_by_ver = {harness: latest_programs(view, harness) for _, harness in version_list}
    fast_by_ver = {harness: latest_fast_track(view, harness) for _, harness in version_list}
    zvp_tpl_by_ver = {harness: _latest_zvp_templates(view, harness) for _, harness in version_list}
    inherited_zvp = _inherited_zvp_episodes(view)
    # When any version (e.g. fast-track-adopted final) resolves to template_direct on a train task,
    # pair the other unfrozen version (e.g. seed) as template_direct on that same train task so every
    # train task keeps apples-to-apples scale parity alongside episode-backed holdout tasks — EXCEPT
    # when ``prefer_episodes_on_mixed=True`` (explicit ``--allow-mixed-scope``), where an existing
    # episode-backed baseline (e.g. Round 0 seed episodes) is preserved instead of being degraded to
    # its naive +0.0000 template.
    paired_direct_train: set[str] = set()
    if stage == "validation" and not prefer_episodes_on_mixed:
        for label, harness in version_list:
            trained = trained_by_ver[harness]
            fast_tracked = fast_by_ver[harness]
            zvp_tpls = zvp_tpl_by_ver[harness]
            for task in train:
                episodes = frozen.get((harness, task), trained.get(task, []))
                tpl_entry = fast_tracked.get(task) or zvp_tpls.get(task)
                if (
                    not episodes
                    and tpl_entry is not None
                    and _template_direct_look(
                        label,
                        harness,
                        task,
                        expected_digest=tpl_entry.get("program_digest"),
                        model_tools=mt_cond,
                    )
                    is not None
                ):
                    paired_direct_train.add(task)
    wanted, direct_looks, missing = [], [], []
    for label, harness in version_list:
        trained = trained_by_ver[harness]
        fast_tracked = fast_by_ver[harness]
        zvp_tpls = zvp_tpl_by_ver[harness]
        for task in [*train, *(task.id for task in suite.tasks("holdout"))]:
            if stage == "final_test":
                result = ((validation.get("versions") or {}).get(label, {}).get("tasks") or {}).get(task)
                planned = (result or {}).get("plan") or {}
                if result and (result.get("mode") == TEMPLATE_DIRECT or planned.get("mode") == TEMPLATE_DIRECT):
                    direct_eps = tuple(planned.get("episodes") or program_episodes(result))
                    if direct_eps:
                        default_cond: dict[str, Any] = {"mode": TEMPLATE_DIRECT}
                        if mt_cond is not None:
                            default_cond["model_tools"] = mt_cond
                        direct_looks.append(Look(
                            label, harness, task, direct_eps,
                            dict(planned.get("conditions") or default_cond),
                            dict(planned.get("program_digests") or {}),
                            planned.get("bench_identity"),
                            mode=TEMPLATE_DIRECT,
                        ))
                        continue
                episodes, reason = program_episodes(result), "awaiting_validation"
            elif task in train:
                tpl_entry = fast_tracked.get(task) or zvp_tpls.get(task)
                if task in paired_direct_train and (harness, task) not in frozen:
                    direct = _template_direct_look(
                        label,
                        harness,
                        task,
                        expected_digest=(tpl_entry or {}).get("program_digest"),
                        model_tools=mt_cond,
                    )
                    if direct is not None:
                        direct_looks.append(direct)
                        continue
                episodes, reason = frozen.get((harness, task), trained.get(task, [])), "no_program"
                if not episodes and tpl_entry is not None:
                    direct = _template_direct_look(
                        label, harness, task, expected_digest=tpl_entry.get("program_digest"),
                        model_tools=mt_cond,
                    )
                    if direct is not None:
                        direct_looks.append(direct)
                        continue
            else:
                entry = ((holdout.get("versions") or {}).get(label, {}).get("episodes") or {}).get(task) or {}
                raw_reps = entry.get("replicates")
                if isinstance(raw_reps, list) and raw_reps:
                    cand_ep_ids = [
                        str(r["episode"])
                        for r in raw_reps
                        if isinstance(r, Mapping) and r.get("status") in SCORED_STATUSES and r.get("episode")
                    ]
                    valid_ep_ids = [
                        eid for eid in cand_ep_ids if _holdout_record(ledger, eid, harness, task, expected)
                    ]
                    if valid_ep_ids and len(valid_ep_ids) == len(cand_ep_ids):
                        episodes, reason = valid_ep_ids, "awaiting_holdout"
                    elif cand_ep_ids:
                        episodes, reason = [], "holdout_conditions_differ"
                    else:
                        episodes, reason = [], "awaiting_holdout"
                else:
                    scored = entry.get("status") in SCORED_STATUSES and entry.get("episode")
                    episodes, reason = ([entry["episode"]] if scored else []), "awaiting_holdout"
                    if episodes and not _holdout_record(ledger, entry["episode"], harness, task, expected):
                        # a holdout record from before holdout exposures named their conditions may hold an episode
                        # of another model or budget (2026-11-01: the seed's 4-minute episode on one holdout task)
                        episodes, reason = [], "holdout_conditions_differ"
            if episodes:
                wanted.append((label, harness, task, episodes))
            else:
                missing.append({"version": label, "task": task, "reason": reason})
    looks, unresolved = _looks(ledger, wanted, inherited_episodes=inherited_zvp)
    looks = [*looks, *direct_looks]
    if stage == "validation":  # final_test takes the programs validation judged
        looks, replaced = _first_looks(ledger, looks, stage)
    else:
        replaced = set()
    missing.extend(_short(looks, set(train), config.repeats, replaced))
    return looks, [*missing, *unresolved]


def _short(looks: Sequence[Look], train: set[str], repeats: int,
           replaced: set[tuple[str, str]]) -> list[dict[str, Any]]:
    """The training-task looks with fewer programs than the run's replicates, as ``missing_replicates``: one
    program stands for whichever replicate happened to score, so such a look neither completes a plan nor opens a
    new look at a sealed stage (``reuse_only``). A look recorded before (``replaced``) counts the same way: a
    single-program result from an earlier run cannot complete a plan that asks for every replicate. Deterministic
    ``template_direct`` looks evaluate one fixed template and are not short replicates."""

    return [{"version": look.label, "task": look.task, "reason": "missing_replicates", "episodes": list(look.episodes),
             "expected": repeats, **({"recorded_before": True} if (look.label, look.task) in replaced else {})}
            for look in looks if look.mode != TEMPLATE_DIRECT and look.task in train
            and len(set(look.episodes)) < repeats]


def reuse_only(missing: Sequence[dict[str, Any]]) -> frozenset[tuple[str, str]]:
    """(version, task) cells whose looks may show a recorded result but must not be judged anew."""

    return frozenset((item["version"], item["task"]) for item in missing if item.get("reason") == "missing_replicates")


def _ran_under(conditions: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Whether an episode's conditions are a run's (``holdout_conditions``: its model counts only when pinned)."""

    return (conditions["minutes"] == expected["minutes"] and conditions["tokens"] == expected["tokens"]
            and conditions.get("local_selection") == expected.get("local_selection")
            and conditions.get("model_tools") == expected.get("model_tools")
            and bool(conditions.get("require_probes", False)) == bool(expected.get("require_probes", False))
            and (expected["model"] is None or conditions["model"] == expected["model"]))


def _matches(result: dict[str, Any], look: Look) -> bool:
    if _result_conditions(result) != look.conditions:
        return False
    planned = result.get("plan")
    if planned is None:
        return False
    return (planned.get("mode", "episodes") == look.mode
            and set(planned["episodes"]) == set(look.episodes)
            and planned["program_digests"] == look.program_digests
            and planned.get("bench_identity") == look.bench_identity)


def gaps(ledger: Ledger, body: dict[str, Any] | None, looks: Sequence[Look], *,
         protocol: str | None = None) -> list[Look]:
    """The planned looks a recorded verification lacks or holds under other conditions."""

    del ledger
    held = {(label, task): result for label, version in ((body or {}).get("versions") or {}).items()
            for task, result in (version.get("tasks") or {}).items() if result}
    return [look for look in looks
            if not (result := held.get((look.label, look.task))) or not _matches(result, look)
            or result.get("judge_protocol") != (protocol or _look_protocol(look))
            or set(program_episodes(result)) != set(look.episodes)
            or not all(_prediction_intact(entry) for entry in result.get("programs") or [result])]


def verify_sealed(ledger_path: Path, run_id: str, stage: str, *,
                  cancel: threading.Event | None = None,
                  allow_mixed_scope: bool = False,
                  allow_unverified_gates: bool = False) -> dict[str, Any]:
    """Setting ``cancel`` stops between tasks or inside a judge; finished tasks stay recorded.

    A recorded verification of the stage is returned as it is unless the plan (``sealed_plan``) now holds looks
    it lacks; then the stage is verified again, reusing every look judged before, and recorded anew."""

    if stage not in SEALED_STAGES:
        raise ValueError(f"{stage} is not a sealed stage")
    view = _finished_view(ledger_path, run_id)
    config = EvolveConfig.from_dict(view["config"])
    expected_protocol = judge_protocol_for(config.model_tools_enabled)
    suite = suite_spec(config.suite)
    if suite.digest != view["suite"]["digest"]:
        raise ValueError("the suite differs from the one this run used")
    art_issues = _audit_version_artifacts(
        versions(view),
        forbidden_tasks=[task.id for task in suite.tasks("holdout")],
    )
    if art_issues:
        detail = "; ".join(
            f"{item['version']} ({item['harness'][:12]}) artifact {item['artifact_digest'][:12]} "
            f"failed audit: {item['reason']}"
            for item in art_issues
        )
        raise LeakageError(f"sealed verification artifact audit failed: {detail}")
    tag = run_id.partition(":")[2] or run_id
    base = ecogym_home() / "verifications" / tag
    model_context = _build_verify_model_context(
        config,
        run_id=run_id,
        allowed_train_tasks=[t.id for t in suite.tasks("train")],
        forbidden_tasks=[t.id for t in suite.tasks("holdout")],
    )
    try:
        with _stage_lock(base / f"{stage}.lock", run_id, stage):
            with Ledger(ledger_path) as ledger:
                view = fold(ledger.events(run_id))
                if stage == "final_test":
                    validation = view["verification"]["sealed"].get("validation")
                    val_used_mixed = bool(
                        isinstance(validation, Mapping)
                        and (validation.get("scope") == "mixed" or validation.get("mixed_scope"))
                    )
                    ahead, missing = sealed_plan(
                        ledger, view, suite, "validation", prefer_episodes_on_mixed=val_used_mixed
                    )
                    if (validation is None or validation.get("complete") is False or missing
                            or gaps(ledger, validation, ahead, protocol=expected_protocol)):
                        raise PermissionError("complete the full validation plan before final_test "
                                              "(ecogym evolve verify RUN --sealed validation)")
                looks, missing = sealed_plan(
                    ledger, view, suite, stage, prefer_episodes_on_mixed=allow_mixed_scope
                )
                modes_by_task: dict[str, set[str]] = {}
                for look in looks:
                    modes_by_task.setdefault(look.task, set()).add(look.mode)
                mixed_tasks = sorted(tid for tid, modes in modes_by_task.items() if len(modes) > 1)
                if mixed_tasks and not allow_mixed_scope:
                    raise ValueError(
                        "refusing mixed sealed verification scope (template_direct vs episodes) "
                        f"on task(s) {', '.join(mixed_tasks)}; "
                        "pass allow_mixed_scope=True to explicitly allow cross-scale comparison"
                    )
                recorded = view["verification"]["sealed"].get(stage)
                if (recorded and recorded.get("complete") is not False and not missing
                        and not gaps(ledger, recorded, looks, protocol=expected_protocol)):
                    return recorded
            seal_kwargs: dict[str, Any] = {
                "limits": config.limits,
                "store": base / stage,
                "filename": lambda look, index: f"{look.label}-{look.task.replace(':', '_')}-{index}.npz",
                "cancel": cancel,
                "reuse_only": reuse_only(missing),
                "protocol": expected_protocol,
            }
            if model_context is not None:
                seal_kwargs["model_context"] = model_context
            results, evaluations, unavailable = _seal_locked(ledger_path, run_id, stage, looks, **seal_kwargs)
            missing = [*missing, *unavailable]
            results = {label: results.get(label, {}) for label, _ in versions(view)}
            has_template_direct = any(look.mode == TEMPLATE_DIRECT for look in looks)
            has_non_template = any(look.mode != TEMPLATE_DIRECT for look in looks)
            if mixed_tasks:
                scope = "mixed"
                mode_meta: dict[str, Any] = {
                    "mode": "mixed",
                    "mixed_scope": True,
                    "mixed_scope_warning": (
                        "cross-scale comparison mixes template_direct and agent episode programs; "
                        "results are not directly comparable on the same evaluation scale"
                    ),
                }
            elif has_template_direct and has_non_template:
                scope = "hybrid_paired"
                mode_meta = {"mode": "hybrid_paired"}
            elif has_template_direct:
                scope = TEMPLATE_DIRECT
                mode_meta = {"mode": TEMPLATE_DIRECT}
            else:
                scope = "fixed_programs"
                mode_meta = {}
            sealed_diagnostics = _collect_stage_diagnostics(
                evaluations,
                results=results,
                eval_from_spec=getattr(suite.gates, "max_diagnostic_violation_rate", None) is not None,
            )
            recorded_probes = _recorded_scored_probes(view, looks)
            seed_is_naive = _seed_is_naive_template(view)
            train_task_ids = {task.id for task in suite.tasks("train")}
            holdout_task_ids = {task.id for task in suite.tasks("holdout")}
            split_means: dict[str, dict[str, float | None]] = {}
            if train_task_ids:
                split_means["train"] = _means(results, task_filter=train_task_ids)
            if holdout_task_ids:
                split_means["holdout"] = _means(results, task_filter=holdout_task_ids)
            split_modes = _split_modes(results, train_task_ids, holdout_task_ids)
            with Ledger(ledger_path) as ledger:
                body = {"stage": stage, "suite": suite.digest,
                        "tasks": [task.id for task in [*suite.tasks("train"), *suite.tasks("holdout")]],
                        "plan": [look.plan() for look in looks], "scope": scope,
                        **mode_meta,
                        "judge_protocol": expected_protocol,
                        "versions": {label: {"digest": harness, "tasks": results[label]}
                                     for label, harness in versions(view)},
                        "means": _means(results),
                        **({"split_means": split_means} if split_means else {}),
                        **({"split_modes": split_modes} if split_modes else {}),
                        "decision": None if missing else _compare(
                            evaluations,
                            suite.gates,
                            {"sealed": run_id, "stage": stage},
                            probes_by_version=recorded_probes,
                            diagnostics_by_version=sealed_diagnostics,
                            allow_unverified_gates=allow_unverified_gates,
                            scope=scope,
                            allow_mixed_scope=allow_mixed_scope,
                            incumbent_is_naive_template=seed_is_naive,
                        ),
                        "missing": missing, "complete": not missing,
                        "status": verification_status(missing, complete=not missing),
                        "methods_exposed_on_stage": len({item["method"] for item in ledger.exposures()
                                                         if item["stage"] == stage})}
                if recorded and body == {key: value for key, value in recorded.items() if key != "at"}:
                    return recorded
                ledger.append(run_id, "sealed_verified", body)
        return body
    finally:
        if model_context is not None:
            model_context.release_http_session()


def _seal(ledger_path: Path, run_id: str, stage: str, looks: Sequence[Look], *, limits: Any, store: Path,
          filename: Callable[[Look, int], str], cancel: threading.Event | None = None,
          reuse_only: frozenset[tuple[str, str]] = frozenset(),
          protocol: str | None = None, model_context: Any = None
          ) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, tuple[Evaluation, ...]]],
                     list[dict[str, Any]]]:
    """Judge ``looks`` on a sealed stage, once per (version, conditions, task, stage) across all runs: a result
    recorded before, by any run, can be reused if its plan matches. Each program result is recorded as soon as
    it is judged (``sealed_task``). The stage lock serializes work in the same run. Results and evaluations by
    label and task, and the unresolved cells of the plan. The (label, task) cells in ``reuse_only`` show a result
    recorded before but are never judged: no look at the stage is opened for them."""

    tag = run_id.partition(":")[2] or run_id
    with _stage_lock(ecogym_home() / "verifications" / tag / f"{stage}.lock", run_id, stage):
        return _seal_locked(ledger_path, run_id, stage, looks, limits=limits, store=store, filename=filename,
                            cancel=cancel, reuse_only=reuse_only, protocol=protocol, model_context=model_context)


@contextlib.contextmanager
def _stage_lock(path: Path, run_id: str, stage: str) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PermissionError(f"another process is judging {run_id} on {stage}; try again when it is done") \
                from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _reused(judged: dict[str, dict[str, Any]], bench: Bench, look: Look,
            stage: str) -> dict[str, Any] | None:
    """The recorded result that stands for ``look`` under its key, or None when never taken."""

    return judged.get(look_key(bench, look, stage))


def _evaluations(result: dict[str, Any], bench: Bench, data: Any) -> tuple[Evaluation, ...]:
    programs = result.get("programs") or [result]
    return tuple(load_predictions(Path(item["predictions"]), bench, data, expect=item.get("predictions_digest"))
                 for item in programs)


def _extract_template_direct(look: Look, scratch: Path) -> tuple[list[tuple[str, Path]], list[str]]:
    """Snapshot the harness ``template/`` directly for a deterministic ``template_direct`` look."""

    found, problems = [], []
    for index, episode in enumerate(look.episodes):
        try:
            resolved = resolve_harness(look.harness)
            template_dir = resolved.root / "template"
            if not (template_dir / "predictor.py").is_file():
                raise FileNotFoundError(f"{template_dir}: missing predictor.py")
            mod_dir = resolved.root / "modules"
            harness_modules_dir = mod_dir if (mod_dir.is_dir() and not mod_dir.is_symlink()) else None
            target = scratch / f"program-{index}"
            target.mkdir(parents=True, exist_ok=False)
            actual = snapshot(template_dir, target, harness_modules_dir=harness_modules_dir)
            expected = look.program_digests.get(episode)
            if expected and actual != expected:
                shutil.rmtree(target, ignore_errors=True)
                raise ProgramMismatch(
                    f"{look.harness[:12]}: template digest {actual[:12]} does not match {expected[:12]}"
                )
            found.append((episode, target))
        except (HarnessError, ProgramMismatch, ToolError, OSError) as error:
            problems.append(f"{episode}: {type(error).__name__}: {error}"[:300])
    return found, problems


def _extract(ledger_path: Path, look: Look, scratch: Path) -> tuple[list[tuple[str, Path]], list[str]]:
    """Read back every program of a look (checked against the digest it was scored with), before the look is
    claimed: (episode, program directory) of those that could be read, and why the others could not."""

    if look.mode == TEMPLATE_DIRECT:
        return _extract_template_direct(look, scratch)
    found, problems = [], []
    look_mods_dir: Path | None = None
    if getattr(look, "harness", None):
        with contextlib.suppress(HarnessError, OSError):
            cand_mods = resolve_harness(look.harness).root / "modules"
            if cand_mods.is_dir() and not cand_mods.is_symlink():
                look_mods_dir = cand_mods
    for index, episode in enumerate(look.episodes):
        with Ledger(ledger_path) as ledger:
            record = _episode(ledger, episode) or {}
        scored = record.get("scored") or {}
        trajectory = Path(((record.get("finished") or {}).get("trajectory") or {}).get("dir", ""))
        try:
            if episode in look.program_digests and look.program_digests[episode] != scored.get("digest"):
                raise ProgramMismatch("the ledger no longer identifies the frozen program")
            extracted_prog = (
                extract_submission(
                    trajectory,
                    scored,
                    scratch / f"program-{index}",
                    harness_modules_dir=look_mods_dir,
                )
                if look_mods_dir is not None
                else extract_submission(trajectory, scored, scratch / f"program-{index}")
            )
            found.append((episode, extracted_prog))
        except (ProgramMismatch, OSError, EOFError, tarfile.TarError) as error:
            problems.append(f"{episode}: {type(error).__name__}: {error}"[:300])
    return found, problems


def _seal_locked(ledger_path: Path, run_id: str, stage: str, looks: Sequence[Look], *, limits: Any, store: Path,
                 filename: Callable[[Look, int], str], cancel: threading.Event | None = None,
                 reuse_only: frozenset[tuple[str, str]] = frozenset(),
                 protocol: str | None = None, model_context: Any = None
                 ) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, tuple[Evaluation, ...]]],
                            list[dict[str, Any]]]:
    results: dict[str, dict[str, dict[str, Any]]] = {look.label: {} for look in looks}
    evaluations: dict[str, dict[str, tuple[Evaluation, ...]]] = {}
    unavailable: list[dict[str, Any]] = []
    if not looks:
        return results, evaluations, unavailable

    runtime = None
    benches: dict[str, Bench] = {}
    for look in sorted(looks, key=lambda item: (item.label, item.task)):
        if cancel is not None and cancel.is_set():
            raise Cancelled("the verification was cancelled")
        bench = _open(look.task, benches)
        cell = {"version": look.label, "task": look.task}
        look_protocol = protocol or _look_protocol(look)
        if look.bench_identity and look.bench_identity != bench.digest:
            unavailable.append({**cell, "reason": "bench_identity_changed"})
            continue
        key = look_key(bench, look, stage)
        access = SealedAccess(stage, key)
        with _stage_lock(ecogym_home() / "verifications" / "sealed-exposures" / f"{key}.lock", run_id, stage):
            with Ledger(ledger_path) as ledger:
                found = _reused(_judged(ledger), bench, look, stage)
                matches = found is None or _matches(found, look)
            if found is not None and found.get("judge_protocol") != look_protocol:
                unavailable.append({**cell, "reason": "prior_judge_protocol_differs", "source_run": found["run_id"],
                                    "judge_protocol": found.get("judge_protocol")})
                continue
            if not matches:
                unavailable.append({**cell, "reason": "prior_exposure_differs", "source_run": found["run_id"],
                                    "expected_episodes": list(look.episodes),
                                    "judged_episodes": program_episodes(found)})
                continue
            recorded_programs = (found.get("programs") or [found]) if found else []
            judged = {
                item["episode"]: item
                for item in recorded_programs
                if item.get("episode") and _prediction_intact(item)
            }
            remaining = tuple(episode for episode in look.episodes if episode not in judged)
            if remaining and (look.label, look.task) in reuse_only:
                continue  # too few programs for the plan (listed as missing_replicates): no new look at the stage
            if remaining and found is not None and found["run_id"] != run_id:
                unavailable.append({**cell, "reason": "pending_in_source_run", "source_run": found["run_id"],
                                    "episodes": list(remaining)})
            elif remaining:
                scratch = scratch_root() / f"seal-{uuid.uuid4().hex[:12]}"
                try:
                    programs, problems = _extract(ledger_path, replace(look, episodes=remaining), scratch)
                    missing = [episode for episode in remaining if episode not in {name for name, _ in programs}]
                    if missing:
                        unavailable.append({**cell, "reason": "program_unavailable",
                                            "episodes": missing,
                                            "detail": "; ".join(problems)[:1000]})
                    if programs:
                        if runtime is None:
                            runtime = discover_runtime()
                        with Ledger(ledger_path) as ledger:
                            if not ledger.claim_exposure(key, task=look.task, stage=stage, method=look.harness,
                                                         run_id=run_id):
                                claim = next((item for item in ledger.exposures(task=look.task)
                                              if item["key"] == key), {})
                                if claim.get("run_id") != run_id:
                                    raise PermissionError(
                                        f"{look.label} {look.harness[:12]} on {look.task} was claimed "
                                        f"for {stage} by {claim.get('run_id')}; complete that run first"
                                    )
                            if found is None:
                                # Freeze the entire look before judging its first program.
                                _record_look(ledger, run_id, stage, look, key, judged, protocol=look_protocol)
                        for episode, program in programs:
                            judge_kwargs: dict[str, Any] = {
                                "limits": limits,
                                "sealed": access,
                                "cancel": cancel,
                                "judge": judge_program,
                            }
                            if model_context is not None:
                                judge_kwargs["model_context"] = model_context
                            report, evaluation = judge_steady(bench, program, stage, runtime, **judge_kwargs)
                            diag_summary = _evaluate_bench_diagnostics(bench, evaluation, look.task)
                            path = store / key / filename(look, look.episodes.index(episode))
                            path.parent.mkdir(parents=True, exist_ok=True)
                            save_predictions(path, bench, evaluation)
                            judged[episode] = {"episode": episode, "program_digest": look.program_digests.get(episode),
                                               "status": report["status"], "score": report["score"],
                                               "interval": report["interval"], "coverage": report["coverage"],
                                               "origins": report["origins"], "cells": report["cells"],
                                               "predictions": str(path), "predictions_digest": file_digest(path),
                                               **({"rejudged": report["rejudged"]} if "rejudged" in report else {}),
                                               **({"diagnostics": diag_summary} if diag_summary is not None else {})}
                            with Ledger(ledger_path) as ledger:
                                _record_look(ledger, run_id, stage, look, key, judged, protocol=look_protocol)
                finally:
                    shutil.rmtree(scratch, ignore_errors=True)
            if not judged:
                continue
            if remaining:
                result = _look_result(look, key, judged, protocol=look_protocol)
            else:
                result = {name: value for name, value in found.items()
                          if name not in ("stage", "version", "harness", "task", "run_id")}
                result["reused"] = True
                result["source_run"] = found["run_id"]
                result["judged_as"] = found.get("version")
                result["conditions"] = look.conditions
            results[look.label][look.task] = result
            if set(judged) == set(look.episodes):
                try:
                    evaluations.setdefault(look.label, {})[look.task] = _evaluations(
                        result, bench, bench.stage(stage, sealed=access))
                except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
                    unavailable.append({**cell, "reason": "predictions_unavailable"})
    return results, evaluations, unavailable


def _look_result(look: Look, key: str, judged: dict[str, dict[str, Any]], *,
                 protocol: str | None = None) -> dict[str, Any]:
    programs = [judged[episode] for episode in look.episodes if episode in judged]
    used_protocol = protocol or _look_protocol(look)
    result = {"plan": look.plan(), "exposure_key": key, "conditions": look.conditions, "judge_protocol": used_protocol,
              **({"mode": look.mode} if look.mode != "episodes" else {}),
              "episodes": [item["episode"] for item in programs], "programs": programs,
              "complete": len(programs) == len(look.episodes)}
    if not programs:
        return {**result, "status": "pending"}
    first = programs[0]
    return {**result, "episode": first["episode"], "origins": first["origins"],
            "status": next((item["status"] for item in programs if item["status"] != "ok"), "ok"),
            "score": float(np.mean([item["score"] for item in programs])),
            "coverage": float(np.mean([item["coverage"] for item in programs])),
            "interval": first["interval"] if len(programs) == 1 else None,
            "cells": first["cells"] if len(programs) == 1 else None,
            "predictions": first["predictions"], "predictions_digest": first["predictions_digest"]}


def _record_look(ledger: Ledger, run_id: str, stage: str, look: Look, key: str,
                 judged: dict[str, dict[str, Any]], *, protocol: str | None = None) -> None:
    ledger.append(run_id, "sealed_task", {"stage": stage, "version": look.label, "harness": look.harness,
                                         "task": look.task, **_look_result(look, key, judged, protocol=protocol)})


ADOPTION_STAGE = "validation"  # final_test stays untouched until the run's own verification


def unchecked(view: dict[str, Any]) -> list[int]:
    """The generations whose adoption has no settled check.

    A check whose only missing items are ``no_program`` (e.g. a fast-track adoption round that never ran
    agent episodes) cannot become complete on retry, so it is treated as settled once recorded.
    """

    done = {
        item.get("generation")
        for item in view.get("adoption_checks", [])
        if not item.get("error")
        and (
            item.get("complete") is not False
            or (item.get("missing") and all(m.get("reason") == "no_program" for m in item["missing"]))
        )
    }
    return [item["generation"] for item in view["adoptions"] if item["generation"] not in done]


def adoption_sources(view: dict[str, Any], generation: int) -> tuple[str, str, dict[str, list[str]],
                                                                     dict[str, list[str]]] | None:
    """The version adopted in ``generation`` and the incumbent it replaced, with the programs to judge for each,
    by training task: every replicate of the adopted candidate in that round, and every replicate of the replaced
    incumbent in that round (in its latest earlier round, on a task where it has none there). None when the
    generation adopted nothing.

    A version judged on the stage before under the same conditions keeps that result (``_seal``): the incumbent
    replaced in a later generation was judged when it was adopted, so its check uses the programs of its own
    adoption."""

    last = {}
    for round_ in view["rounds"]:
        last[round_["generation"]] = round_
    round_ = last.get(generation)
    if not round_ or not round_.get("finished") or not round_.get("adopted"):
        return None
    adopted = round_["incumbent_after"]
    parent = round_["incumbent"]
    mine: dict[str, list[str]] = {}
    mine_zvp: dict[str, list[str]] = {}
    for entry in round_["episodes"]:
        if (entry.get("role") == "candidate" and entry.get("candidate") == round_["adopted"]
                and entry.get("status") in SCORED_STATUSES
                and score_usable(entry.get("score_status"), entry.get("score_rejudged"))
                and not entry.get("fast_track")):
            tid = entry["task"]
            if is_zvp_compute_skip(entry):
                src_ep = source_incumbent_episode_id(entry)
                if src_ep and not src_ep.startswith("zvp:"):
                    bucket = mine_zvp.setdefault(tid, [])
                    if src_ep not in bucket:
                        bucket.append(src_ep)
                continue
            ep_id = entry.get("episode")
            if ep_id and not str(ep_id).startswith("zvp:"):
                bucket = mine.setdefault(tid, [])
                if ep_id not in bucket:
                    bucket.append(ep_id)
    for tid, zvp_eps in mine_zvp.items():
        if tid not in mine and zvp_eps:
            mine[tid] = zvp_eps
    return parent, adopted, latest_programs(view, parent, until=generation), mine


def check_adoptions(ledger_path: Path, run_id: str, *, generations: list[int] | None = None,
                    cancel: threading.Event | None = None,
                    allow_unverified_gates: bool = False) -> list[dict[str, Any]]:
    """Each adoption of a run (or those of ``generations``) against the incumbent it replaced, on the training
    tasks' sealed ``validation`` period, where no adoption was checked yet; the new ``adoption_checked`` bodies.

    The gate adopts on the training tasks' hidden period, and a run adopts many small changes chosen on that one
    period: their sum can be partly selection on its noise. The later, sealed period was looked at by nobody, so
    each adoption is measured there once: only the programs are judged again (no episodes), every version meets
    each task's stage once across all runs (results are reused), and ``final_test`` is left for the run's own
    verification. The evolver never sees these results (the evidence never reads them); people do, in the panel."""

    with Ledger(ledger_path) as ledger:
        events = ledger.events(run_id)
    if not events:
        raise KeyError(f"no evolution run {run_id}")
    view = fold(events)
    config = EvolveConfig.from_dict(view["config"])
    expected_protocol = judge_protocol_for(config.model_tools_enabled)
    with Ledger(ledger_path) as ledger:
        frozen = _frozen_validation(ledger, run_id, protocol=expected_protocol)
    suite = suite_spec(config.suite)
    if suite.digest != view["suite"]["digest"]:
        raise ValueError("the suite differs from the one this run used")
    gates = suite.gates
    train = [task.id for task in suite.tasks("train")]
    wanted = [generation for generation in unchecked(view) if generations is None or generation in generations]
    tag = run_id.partition(":")[2] or run_id
    model_context = _build_verify_model_context(
        config,
        run_id=run_id,
        allowed_train_tasks=train,
        forbidden_tasks=[t.id for t in suite.tasks("holdout")],
    )
    bodies = []
    try:
        for generation in wanted:
            found = adoption_sources(view, generation)
            if found is None:
                continue
            parent, adopted, theirs, mine = found
            for harness, side in ((parent, theirs), (adopted, mine)):
                side.update({task: frozen[(harness, task)] for task in train if (harness, task) in frozen})
            tasks = [task for task in train if theirs.get(task) and mine.get(task)]
            missing = [{"version": label, "task": task, "reason": "no_program"} for task in train
                       for label, side in (("parent", theirs), ("adopted", mine)) if not side.get(task)]
            body: dict[str, Any] = {"generation": generation, "digest": adopted, "parent": parent,
                                    "stage": ADOPTION_STAGE, "tasks": tasks}
            try:
                inherited_zvp = _inherited_zvp_episodes(view, until=generation)
                with Ledger(ledger_path) as ledger:
                    looks, unresolved = _looks(
                        ledger,
                        [(label, harness, task, side[task]) for task in tasks
                         for label, harness, side in (("parent", parent, theirs),
                                                      ("adopted", adopted, mine))],
                        inherited_episodes=inherited_zvp,
                    )
                    looks, replaced = _first_looks(ledger, looks, ADOPTION_STAGE)
                short = _short(looks, set(train), config.repeats, replaced)
                missing.extend(short)
                seal_kwargs: dict[str, Any] = {
                    "limits": config.limits,
                    "store": ecogym_home() / "verifications" / tag / ADOPTION_STAGE / "adoptions",
                    "filename": lambda look, index: f"{look.harness[:12]}-{look.task.replace(':', '_')}-{index}.npz",
                    "cancel": cancel,
                    "reuse_only": reuse_only(short),
                    "protocol": expected_protocol,
                }
                if model_context is not None:
                    seal_kwargs["model_context"] = model_context
                results, evaluations, unavailable = _seal(
                    ledger_path, run_id, ADOPTION_STAGE, looks, **seal_kwargs)
                missing = [*missing, *unresolved, *unavailable]
                frozen.update({(look.harness, look.task): list(look.episodes) for look in looks
                               if results.get(look.label, {}).get(look.task)})
                adoption_diagnostics = _collect_stage_diagnostics(
                    evaluations,
                    results=results,
                    eval_from_spec=getattr(gates, "max_diagnostic_violation_rate", None) is not None,
                )
                recorded_probes = _recorded_scored_probes(view, looks)
                body.update({"plan": [look.plan() for look in looks], "scope": "fixed_programs",
                             "judge_protocol": expected_protocol,
                             "versions": {"parent": {"digest": parent, "tasks": results.get("parent", {})},
                                          "adopted": {"digest": adopted, "tasks": results.get("adopted", {})}},
                             "means": _means(results),
                             "decision": None if missing else _compare(
                                 evaluations, gates, {"adoption": run_id, "generation": generation},
                                 labels=("adopted", "parent"),
                                 probes_by_version=recorded_probes,
                                 diagnostics_by_version=adoption_diagnostics,
                                 allow_unverified_gates=allow_unverified_gates),
                             "missing": missing, "complete": not missing,
                             "status": verification_status(missing, complete=not missing)})
            except Cancelled:
                raise
            except Exception as error:  # recorded, and tried again by the next check of this run
                body["error"] = f"{type(error).__name__}: {error}"[:1000]
            prior_check = next(
                (item for item in reversed(view.get("adoption_checks", [])) if item.get("generation") == generation),
                None,
            )
            if prior_check != body:
                with Ledger(ledger_path) as ledger:
                    ledger.append(run_id, "adoption_checked", body)
            bodies.append(body)
        return bodies
    finally:
        if model_context is not None:
            model_context.release_http_session()


__all__ = ["ADOPTION_STAGE", "HOLDOUT", "SEALED", "TEMPLATE_DIRECT", "Look", "adoption_sources", "check_adoptions",
           "complete", "conditions_of", "exposure_key", "gaps", "holdout_leakage", "latest_fast_track",
           "latest_programs", "look_key", "program_episodes", "sealed_plan", "unchecked", "verification_status",
           "verify_holdout", "verify_sealed", "versions"]
