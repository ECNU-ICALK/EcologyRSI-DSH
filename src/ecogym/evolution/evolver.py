"""One evolver session: a DSH agent reviews the evidence and writes candidate harnesses.

Workspace, inside the agent sandbox:

    work/AGENTS.md            the evolver's fixed instructions (``evolver.md``, host-owned)
    work/EVOLVE.md            this round's brief: tasks, comparison rules, options, limits, budget
    work/incumbent/           the incumbent harness, for reference
    work/archive/<label>/     versions compared before (this run's, other runs' on training tasks all among
                              this run's, the seed)
    work/candidates/<name>/   one editable copy of the incumbent per candidate
    work/proposals/<name>.md  each candidate's rationale
    work/variants/<name>/     template variants to screen (not part of any harness)
    work/evidence/            overview, archive, lessons, contrasts, prior runs, expert notes, one folder per episode

Tools: ``task_info``, ``check_candidate``, ``screen_templates``,
``reset_candidate``, ``note`` and ``ask_expert``. ``screen_templates`` runs
many template variants on every training task's local check before any of them
becomes a candidate. When the session ends the host checks every candidate again on
its own: it copies the directory without following links, writes ``name``,
``parent`` and ``author``, loads and digests it, refuses names of training
tasks and versions compared before, diffs it against the incumbent, and runs
its template program on the training tasks' local checks if the template
changed. Only candidates that pass are stored and run. Setting ``cancel`` also
stops these checks.

A candidate may start from any archived version (``reset_candidate``), not
only from the incumbent; it is still compared with the incumbent. Search that
keeps non-adopted versions as stepping stones beats always building on the
current best (the Darwin Gödel Machine's open-ended-exploration ablation,
Zhang et al., 2025; Huxley-Gödel Machine; GEPA's Pareto candidate pool;
AIRA-2's population): a candidate that was better on most tasks but missed the
gate is often a better parent than the incumbent. The archive also holds the
candidates of other runs whose training tasks are all among this run's (no
other run can carry hidden-period knowledge of this run's holdout tasks).
None of the versions compared on exactly this run's training tasks runs again
unchanged: that would only retest it until it passed by chance; a version
compared on part of them may run once more, on all of them. Two candidates of one round
whose edits mostly coincide get a warning: they split one round's power
(Bonferroni) without testing two directions (ShinkaEvolve's novelty
rejection; on 2026-10-29 and 11-01 three of nine rounds had two candidates
sharing 52 to 96 % of their added lines).
"""

from __future__ import annotations

import ast
import contextlib
import copy
import difflib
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
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from importlib import resources
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

from ..data.spec import canonical_role
from ..episodes import providers
from ..episodes import search as _episodes_search
from ..episodes.agent import AgentCrashed, AgentSpec, Cancelled, make_gateway, run_agent, web_search_disabled
from ..episodes.classical import classical_reference_tool
from ..episodes.gateway import STALL_COMPENSATION_SHARE, GatewayTimeouts
from ..episodes.governor import SlotCancelled, cpu_model_governor, gpu_governor
from ..episodes.judge import (
    DEFAULT_TOOL_CALL_SECONDS,
    DEFAULT_TSFM_WARMUP_SECONDS,
    PRE_LOCAL_STAGE,
    Limits,
    ProbeScenario,
    Stream,
    calibration_fit_prefix_data,
    calibration_pre_stage,
    judge_program,
    predictor_spec,
    reference_scores,
    run_predictor,
    run_predictor_scenarios,
    stage_stream,
)
from ..episodes.mcp import Tool, ToolError
from ..episodes.models import (
    ALL_MODEL_TOOLS,
    ALLOWED_WEIGHT_SUFFIXES,
    FORBIDDEN_WEIGHT_SUFFIXES,
    MAX_STAGE_STANDALONE,
    MAX_TRAINER_SOURCE_BYTES,
    MODEL_CATALOG,
    MODEL_TOOLS_MANIFEST_SCHEMA,
    TRAINER_CATALOG,
    ArtifactError,
    ArtifactStore,
    ModelToolsContext,
    scan_harness_model_tools,
    validate_model_tools_manifest,
)
from ..episodes.models.broker import drain_stream_bounded, kill_process_tree
from ..episodes.runner import Events
from ..episodes.sandbox import (
    Runtime,
    SandboxUnavailable,
    check_workers,
    confine_custom_trainer,
    custom_trainer_env,
    discover_runtime,
    ecogym_home,
    prepare_workspace_tree,
    scratch_root,
)
from ..episodes.tools import (
    _FALSE_ZERO_RULE,
    _NO_START_GUARD,
    DEFAULT_LOCAL_SELECTION,
    SINGLE_WINDOW_SELECTION,
    build_probe_scenario,
    instruction_warnings,
    is_scalar_only_template_diff,
    plan_local_probe_scenarios,
    reuse_base_predictions,
    run_audit_hook,
    runtime_blackbox_warnings,
    selection_rule_text,
)
from ..episodes.workspace import LOCAL_STAGE, SCORED_STAGE
from ..evaluation.harness import Bench, Evaluation
from ..evaluation.suite import (
    PLATEAU_TASK_TOLERANCE,
    adjusted_confidence,
    aggregate_diagnostic_summaries,
    evaluate_probe_gate,
    report_horizon_scores,
    signed_rank_critical,
    summarize_diagnostics,
    summarize_probes,
)
from ..harness import (
    MAX_BYTES,
    MAX_FILES,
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
    write_meta,
)
from ..kernel import clock
from ..kernel.canonical import finite_float, jsonable
from ..kernel.fs import CopyError, copy_regular_tree
from ..kernel.ledger import Ledger
from ..protocol.partitions import SEALED_STAGES
from ..task.spec import TaskSpec, base_id
from ..task.suite import SuiteGates, SuiteSpec
from .atlas import build_data_atlas, sanitize_discovery_text
from .discovery import (
    discover_methods,
    include_discovery,
    method_guidance,
    method_source,
    prior_search_broken,
    should_discover_methods,
)
from .ensemble import convex_blend_evaluation, ensemble_scores, multi_task_error_correlation, version_diversity
from .evidence import related_runs, same_tasks, version_label, write_evidence
from .experience import (
    DIMENSION_LABELS,
    MECHANISM_LABELS,
    MECHANISM_TAXONOMY,
    PROPOSAL_FRONTMATTER_TEMPLATE,
    build_experience_artifacts,
    candidate_judge_timeout_info,
    extract_change_profile,
    has_meaningful_falsification,
    hypothesis_warnings,
    parse_hypothesis,
    render_evolve_experience_summary,
    strip_hypothesis_frontmatter,
    summarize_screen_batch,
)
from .pareto import (
    _MODE_B_RUNTIME_FAMILIES,
    HorizonKey,
    _clade_exhaustion,
    _horizon_sort_key,
    _parse_horizon_key,
    behavior_distance,
    build_island_table,
    build_structural_directives,
    clade_progress,
    crossover_pairs,
    extract_absolute_scores,
    extract_model_families,
    extract_points,
    filter_families_by_runtime_telemetry,
    format_families,
    operator_schedule_section,
    prediction_rms_distance,
    render_pareto_section,
    select_stepping_stone_parent,
    unused_ml_families,
)


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _call_with_optional_kwargs(
    fn: Any,
    *args: Any,
    optional_kwargs: Mapping[str, Any] = (),  # type: ignore[assignment]
    **kwargs: Any,
) -> Any:
    """Invoke ``fn`` forwarding entries of ``optional_kwargs`` only when accepted by ``fn``'s signature."""

    extra = {k: v for k, v in dict(optional_kwargs).items() if _accepts_kwarg(fn, k)}
    if not extra:
        return fn(*args, **kwargs)
    try:
        return fn(*args, **kwargs, **extra)
    except TypeError as exc:
        msg = str(exc)
        if "unexpected keyword argument" in msg and any(k in msg for k in extra):
            return fn(*args, **kwargs)
        raise


_GPU_TRAINER_FAMILIES: tuple[str, ...] = ("deep_tabular", "deep_ts", "sciml_neural")
_GPU_LINEAGE_FAMILIES: frozenset[str] = frozenset({
    "deep_ts",
    "deep_tabular",
    "sciml_neural",
    "custom_model",
    "tsfm_foundation",
    "tabfm_foundation",
})


def _artifact_record_family(art: Mapping[str, Any]) -> str:
    """Resolve an artifact metadata entry to its canonical trainer model family."""

    trainer = str(art.get("trainer") or "").strip()
    if trainer:
        spec = ALL_MODEL_TOOLS.get(trainer) or ALL_MODEL_TOOLS.get(trainer.lower())
        if spec is not None and spec.family:
            return str(spec.family)
    raw_fam = str(art.get("family") or "").strip()
    if raw_fam and raw_fam != "standalone_artifact":
        return raw_fam
    return "custom_model"


def _build_artifact_family_and_lineage(
    view: Mapping[str, Any] | None = None,
    *,
    model_context: Any | None = None,
    artifact_store: Any | None = None,
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Build ``(artifact_family_map, artifact_lineage_meta)`` from ``ArtifactStore`` and folded ``view``.

    ``artifact_family_map`` maps lowercase digest -> canonical family (``deep_ts``, ``deep_tabular``,
    ``sciml_neural``, ``custom_model``, etc.).
    ``artifact_lineage_meta`` maps lowercase digest -> ``{family, trainer, root_digest, lineage_key}``
    so multiple failed candidates reusing the same artifact/trainer lineage deduplicate cleanly.
    """

    raw_records: list[Mapping[str, Any]] = []
    store_obj = artifact_store if artifact_store is not None else getattr(model_context, "artifacts", None)
    if store_obj is not None and callable(getattr(store_obj, "list", None)):
        with contextlib.suppress(Exception):
            for item in store_obj.list() or ():
                if isinstance(item, Mapping):
                    raw_records.append(item)
    if isinstance(view, Mapping):
        for item in view.get("model_artifacts") or ():
            if isinstance(item, Mapping):
                raw_records.append(item)
        for rd in view.get("rounds") or ():
            if isinstance(rd, Mapping):
                for item in rd.get("model_artifacts") or ():
                    if isinstance(item, Mapping):
                        raw_records.append(item)

    by_dig: dict[str, dict[str, str]] = {}
    for art in raw_records:
        dig = str(art.get("artifact_digest") or art.get("digest") or "").strip().lower()
        if not dig:
            continue
        trainer = str(art.get("trainer") or "").strip()
        parent = str(art.get("parent_artifact_digest") or "").strip().lower()
        fam = _artifact_record_family(art)
        prev = by_dig.get(dig)
        if prev is None:
            by_dig[dig] = {"family": fam, "trainer": trainer.lower(), "parent": parent}
        else:
            if trainer and not prev["trainer"]:
                prev["trainer"] = trainer.lower()
                prev["family"] = fam
            elif fam != "custom_model" and prev["family"] == "custom_model":
                prev["family"] = fam
            if parent and not prev["parent"]:
                prev["parent"] = parent

    artifact_family_map: dict[str, str] = {}
    lineage_meta: dict[str, dict[str, str]] = {}
    for dig, info in by_dig.items():
        fam = info["family"]
        trainer_l = info["trainer"]
        root_dig = dig
        seen: set[str] = {dig}
        cur_parent = info["parent"]
        while cur_parent and cur_parent not in seen:
            seen.add(cur_parent)
            root_dig = cur_parent
            cur_parent = (by_dig.get(cur_parent) or {}).get("parent", "")
        if trainer_l and (trainer_l in ALL_MODEL_TOOLS):
            lineage_key = f"trainer:{trainer_l}"
        else:
            lineage_key = f"artifact_lineage:{root_dig}"
        artifact_family_map[dig] = fam
        lineage_meta[dig] = {
            "family": fam,
            "trainer": trainer_l,
            "root_digest": root_dig,
            "lineage_key": lineage_key,
        }
    return artifact_family_map, lineage_meta


def _lookup_digest_entry(digest: str, mapping: Mapping[str, Any]) -> Any:
    """Resolve exact lowercase digest or >=8-char prefix match in ``mapping``."""

    cand = str(digest or "").strip().lower()
    if not cand or not mapping:
        return None
    if cand in mapping:
        return mapping[cand]
    if len(cand) >= 8:
        for key, val in mapping.items():
            key_l = str(key).strip().lower()
            if key_l.startswith(cand) or cand.startswith(key_l):
                return val
    return None


def _telemetry_shows_dead_mode_b(runtime_reports: Mapping[str, Any] | None) -> bool:
    """True when judge telemetry proves Mode B tools never executed or errored 100% (0 hits and 0 misses)."""

    if not isinstance(runtime_reports, Mapping) or not runtime_reports:
        return False
    tel_keys = ("model_tool_seconds", "model_cache_hits", "model_cache_misses", "model_tool_error_count")
    if "status" in runtime_reports and isinstance(runtime_reports.get("status"), str):
        items: list[Mapping[str, Any]] = [runtime_reports]
        if not any(k in runtime_reports for k in tel_keys) and isinstance(runtime_reports.get("tasks"), Mapping):
            task_items = [v for v in runtime_reports["tasks"].values() if isinstance(v, Mapping)]
            if any(any(k in rep for k in tel_keys) for rep in task_items):
                items = task_items
    elif isinstance(runtime_reports.get("tasks"), Mapping):
        items = [v for v in runtime_reports["tasks"].values() if isinstance(v, Mapping)]
        if not any(any(k in rep for k in tel_keys) for rep in items):
            items = [runtime_reports]
    else:
        items = [v for v in runtime_reports.values() if isinstance(v, Mapping)]
    ok_with_tel = [
        rep
        for rep in items
        if rep.get("status") == "ok" and any(k in rep for k in tel_keys)
    ]
    if not ok_with_tel:
        return False
    tot_sec = sum(finite_float(rep.get("model_tool_seconds")) or 0.0 for rep in ok_with_tel)
    tot_hits = sum(int(rep.get("model_cache_hits") or 0) for rep in ok_with_tel)
    tot_misses = sum(int(rep.get("model_cache_misses") or 0) for rep in ok_with_tel)
    tot_errs = sum(int(rep.get("model_tool_error_count") or 0) for rep in ok_with_tel)
    has_cache_counts = any("model_cache_hits" in rep and "model_cache_misses" in rep for rep in ok_with_tel)
    if tot_sec <= 0.0 and tot_hits == 0 and tot_misses == 0:
        return True
    if tot_errs > 0 and tot_hits == 0 and tot_misses == 0:
        return True
    return bool(has_cache_counts and tot_hits == 0 and tot_misses == 0)


def _extract_model_families_resolved(
    template_dir: Path | None,
    *,
    require_used: bool = False,
    runtime_reports: Mapping[str, Any] | None = None,
    artifact_family_map: Mapping[str, str] | None = None,
) -> frozenset[str]:
    """Extract canonical model families resolving artifact digests and stripping dead/erroring Mode B bridges."""

    if template_dir is None or not template_dir.is_dir():
        return frozenset()
    used_afm = False
    if _accepts_kwarg(extract_model_families, "artifact_family_map"):
        try:
            fams = set(
                extract_model_families(
                    template_dir,
                    require_used=require_used,
                    runtime_reports=runtime_reports,
                    artifact_family_map=artifact_family_map or None,
                )
            )
            used_afm = True
        except TypeError as exc:
            if "unexpected keyword argument" in str(exc) and "artifact_family_map" in str(exc):
                used_afm = False
            else:
                raise
    if not used_afm:
        fams = set(
            extract_model_families(
                template_dir,
                require_used=require_used,
                runtime_reports=runtime_reports,
            )
        )
        if "standalone_artifact" in fams and artifact_family_map:
            resolved_fams: set[str] = set()
            with contextlib.suppress(Exception):
                scanned = scan_harness_model_tools(template_dir)
                for dig in scanned.get("artifact_digests") or ():
                    fam = _lookup_digest_entry(str(dig), artifact_family_map)
                    if fam:
                        resolved_fams.add(str(fam))
            if resolved_fams:
                fams.discard("standalone_artifact")
                fams |= resolved_fams
    if _telemetry_shows_dead_mode_b(runtime_reports):
        fams -= set(_MODE_B_RUNTIME_FAMILIES)
    return frozenset(fams)


def _template_gpu_lineage_keys(
    template_dir: Path | None,
    *,
    artifact_meta: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, set[str]]:
    """Map Mode B GPU/artifact families referenced by ``template_dir`` to deduplicated trainer/artifact lineage keys."""

    out: dict[str, set[str]] = {}
    if template_dir is None or not template_dir.is_dir():
        return out
    with contextlib.suppress(Exception):
        scanned = scan_harness_model_tools(template_dir)
        for dig in scanned.get("artifact_digests") or ():
            meta = _lookup_digest_entry(str(dig), artifact_meta or {})
            if isinstance(meta, Mapping) and meta.get("family") and meta.get("lineage_key"):
                out.setdefault(str(meta["family"]), set()).add(str(meta["lineage_key"]))
        all_mids = (
            *(scanned.get("trainer_ids") or ()),
            *(scanned.get("pretrained_ids") or ()),
            *(scanned.get("code_referenced_models") or ()),
        )
        for mid in all_mids:
            mid_s = str(mid or "").strip()
            spec = ALL_MODEL_TOOLS.get(mid_s) or ALL_MODEL_TOOLS.get(mid_s.lower())
            if spec is not None and spec.family in _GPU_LINEAGE_FAMILIES:
                out.setdefault(str(spec.family), set()).add(f"trainer:{spec.id.lower()}")
    return out


def _collect_run_family_inventory(
    view: Mapping[str, Any],
    incumbent: Harness,
    *,
    run_own_archived: Mapping[str, Harness] | None = None,
    model_context: Any | None = None,
    incumbent_reports: Mapping[str, Any] | None = None,
    collapsed_985: bool = False,
) -> dict[str, Any]:
    """Compute run-level model family inventory, dead-bridge-safe saturation, and artifact family map."""

    artifact_family_map, artifact_meta = _build_artifact_family_and_lineage(view, model_context=model_context)
    smoke_by_digest: dict[str, Mapping[str, Any]] = {}
    for rd in view.get("rounds") or ():
        if not isinstance(rd, Mapping):
            continue
        for cand in rd.get("candidates") or ():
            if not isinstance(cand, Mapping):
                continue
            c_dig = str(cand.get("digest") or "")
            sm = cand.get("smoke")
            if c_dig and isinstance(sm, Mapping):
                smoke_by_digest[c_dig] = sm

    inc_root = getattr(incumbent, "root", None)
    inc_tpl = (inc_root / "template") if isinstance(inc_root, Path) else None
    inc_tel = incumbent_reports if incumbent_reports else smoke_by_digest.get(incumbent.digest)
    inc_families = _extract_model_families_resolved(
        inc_tpl,
        require_used=True,
        runtime_reports=inc_tel,
        artifact_family_map=artifact_family_map,
    )

    own_archived = run_own_archived if run_own_archived is not None else archive_versions(view, incumbent, ())
    run_families_by_digest: dict[str, frozenset[str]] = {incumbent.digest: inc_families}
    tpl_dir_by_digest: dict[str, Path] = {}
    if isinstance(inc_tpl, Path):
        tpl_dir_by_digest[incumbent.digest] = inc_tpl
    for h_obj in own_archived.values():
        h_root = getattr(h_obj, "root", None)
        h_tpl = (h_root / "template") if isinstance(h_root, Path) else None
        if isinstance(h_tpl, Path):
            tpl_dir_by_digest[h_obj.digest] = h_tpl
        run_families_by_digest[h_obj.digest] = _extract_model_families_resolved(
            h_tpl,
            require_used=True,
            runtime_reports=smoke_by_digest.get(h_obj.digest),
            artifact_family_map=artifact_family_map,
        )

    fam_fail_counts: dict[str, set[str]] = {}
    for _round, cand in _compared(view, finished_only=True):
        c_dig = str(cand.get("digest") or "")
        dec = cand.get("decision") or {}
        if not c_dig or dec.get("adopted") or str(dec.get("reason") or "") == "pruned_after_replicate_0":
            continue
        cand_smoke = cand.get("smoke") if isinstance(cand.get("smoke"), Mapping) else smoke_by_digest.get(c_dig)
        fams = run_families_by_digest.get(c_dig)
        c_tpl = tpl_dir_by_digest.get(c_dig)
        if fams is None:
            with contextlib.suppress(HarnessError):
                h_res = resolve(c_dig)
                c_tpl = h_res.root / "template"
                tpl_dir_by_digest[c_dig] = c_tpl
                fams = _extract_model_families_resolved(
                    c_tpl,
                    require_used=True,
                    runtime_reports=cand_smoke,
                    artifact_family_map=artifact_family_map,
                )
                run_families_by_digest[c_dig] = fams
        elif cand_smoke is not None and _telemetry_shows_dead_mode_b(cand_smoke):
            fams = frozenset(set(fams) - set(_MODE_B_RUNTIME_FAMILIES))
            run_families_by_digest[c_dig] = fams

        lineage_by_fam = _template_gpu_lineage_keys(c_tpl, artifact_meta=artifact_meta)
        for fam in fams or ():
            if fam == "standalone_artifact":
                continue  # NEVER blacklist the generic artifact transport tag
            if fam in _GPU_LINEAGE_FAMILIES:
                keys = lineage_by_fam.get(fam) or {f"cand:{c_dig}"}
                fam_fail_counts.setdefault(fam, set()).update(keys)
            else:
                fam_fail_counts.setdefault(fam, set()).add(c_dig)

    run_used_families: set[str] = set(inc_families)
    for fams in run_families_by_digest.values():
        run_used_families |= set(fams)
    saturated_families: set[str] = {fam for fam, keys in fam_fail_counts.items() if len(keys) >= 2}
    if collapsed_985:
        saturated_families |= set(inc_families)
    saturated_families.discard("standalone_artifact")
    return {
        "artifact_family_map": artifact_family_map,
        "artifact_meta": artifact_meta,
        "smoke_by_digest": smoke_by_digest,
        "inc_families": inc_families,
        "run_families_by_digest": run_families_by_digest,
        "fam_fail_counts": fam_fail_counts,
        "run_used_families": run_used_families,
        "saturated_families": saturated_families,
    }


def _norm_pkg_key(raw: str) -> str:
    m = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)", str(raw or ""))
    base = m.group(1) if m else str(raw or "").strip()
    return re.sub(r"[-_.]+", "-", base).lower()


def _compute_unused_acquired_resources(
    view: Mapping[str, Any],
    acq_snapshot: Mapping[str, Any] | None = None,
    *,
    active_template_dirs: Sequence[Path] = (),
) -> list[str]:
    """Return acquired HF weights and PyPI packages with 0 observed usage across artifacts and live templates."""

    weights_map: dict[str, str] = {}  # repo_id_lower -> display label
    pkgs_map: dict[str, str] = {}  # norm_pkg_key -> display label

    def _add_weight(repo: str) -> None:
        clean = str(repo or "").strip()
        if clean:
            weights_map.setdefault(clean.lower(), clean)

    def _add_pkg(name: str, version: str = "") -> None:
        clean = str(name or "").strip()
        key = _norm_pkg_key(clean)
        if not key:
            return
        ver = str(version or "").strip()
        label = f"{clean}=={ver}" if (ver and ver.lower() != "unknown" and "==" not in clean) else clean
        if key not in pkgs_map or ("==" in label and "==" not in pkgs_map[key]):
            pkgs_map[key] = label

    for entry in view.get("acquired_resources") or ():
        if not isinstance(entry, Mapping) or entry.get("ok") is False:
            continue
        kind = str(entry.get("kind") or "").strip().lower()
        if kind == "weights" or entry.get("repo_id"):
            _add_weight(str(entry.get("repo_id") or ""))
        if kind == "package" or entry.get("installed_versions") or entry.get("packages"):
            inst = entry.get("installed_versions")
            if isinstance(inst, Mapping) and inst:
                for p_name, p_ver in inst.items():
                    _add_pkg(str(p_name), str(p_ver or ""))
            else:
                for spec_s in entry.get("packages") or ():
                    _add_pkg(str(spec_s))

    snap = acq_snapshot if isinstance(acq_snapshot, Mapping) else {}
    for mod in snap.get("models") or ():
        if isinstance(mod, Mapping) and mod.get("repo_id"):
            _add_weight(str(mod["repo_id"]))
    for pkg in snap.get("packages") or ():
        if isinstance(pkg, Mapping):
            _add_pkg(str(pkg.get("name") or pkg.get("spec") or ""), str(pkg.get("version") or ""))

    if not weights_map and not pkgs_map:
        return []

    used_weights: set[str] = set()
    used_pkgs: set[str] = set()

    def _mark_artifact_usage(art: Mapping[str, Any]) -> None:
        for am in art.get("acquired_models") or ():
            if isinstance(am, Mapping) and am.get("repo_id"):
                used_weights.add(str(am["repo_id"]).strip().lower())
            elif isinstance(am, str) and am.strip():
                used_weights.add(am.strip().lower())
        for ap in art.get("acquired_packages") or ():
            if isinstance(ap, Mapping):
                k = _norm_pkg_key(str(ap.get("name") or ap.get("spec") or ""))
                if k:
                    used_pkgs.add(k)
            elif isinstance(ap, str) and ap.strip():
                k = _norm_pkg_key(ap)
                if k:
                    used_pkgs.add(k)

    for art in view.get("model_artifacts") or ():
        if isinstance(art, Mapping):
            _mark_artifact_usage(art)
    for rd in view.get("rounds") or ():
        if isinstance(rd, Mapping):
            for art in rd.get("model_artifacts") or ():
                if isinstance(art, Mapping):
                    _mark_artifact_usage(art)

    if active_template_dirs:
        code_blobs: list[str] = []
        for tpl_dir in active_template_dirs:
            if not isinstance(tpl_dir, Path) or not tpl_dir.is_dir():
                continue
            for py_file in sorted(tpl_dir.rglob("*.py"))[:16]:
                if py_file.is_symlink() or py_file.name == "backtest.py":
                    continue
                with contextlib.suppress(OSError):
                    code_blobs.append(py_file.read_text(encoding="utf-8", errors="replace")[:80_000])
        joined_l = "\n".join(code_blobs).lower()
        if joined_l:
            for w_key in weights_map:
                if w_key in joined_l:
                    used_weights.add(w_key)
            for p_key in pkgs_map:
                stems = {p_key, p_key.replace("-", "_"), p_key.split("-")[0]}
                for stem in stems:
                    if len(stem) >= 3 and re.search(rf"\b{re.escape(stem)}\b", joined_l):
                        used_pkgs.add(p_key)
                        break

    unused: list[str] = [lbl for k, lbl in weights_map.items() if k not in used_weights]
    unused.extend(lbl for k, lbl in pkgs_map.items() if k not in used_pkgs)
    return unused


def _compute_untouched_gpu_families(
    model_context: Any | None,
    *,
    used_families: Iterable[str] = (),
    tested_trainers: Iterable[str] = (),
) -> list[str]:
    """Return ready GPU trainer families (``deep_tabular``/``deep_ts``/``sciml_neural``) not yet trained or used."""

    if model_context is None or not getattr(model_context, "enabled", False):
        return []
    cfg = getattr(model_context, "config", None)
    if not bool(getattr(cfg, "model_training_enabled", True)):
        return []
    caps_models: dict[str, dict[str, Any]] = {}
    runtime_ready = False
    try:
        from ..episodes.models.catalog import probe_capabilities

        caps = probe_capabilities(getattr(cfg, "model_device", "auto"))
        caps_models = dict(caps.get("models") or {})
        runtime_ready = bool(caps.get("model_runtime_ready", False))
    except Exception:
        pass

    def _is_ready(mid: str) -> bool:
        st = str((caps_models.get(mid) or {}).get("status") or "")
        if st in ("gated", "unsupported", "cuda_only"):
            return False
        return not (runtime_ready and st == "missing_dep")

    ready_fams: set[str] = set()
    for mid, spec in TRAINER_CATALOG.items():
        if (
            spec.supported
            and spec.family in _GPU_TRAINER_FAMILIES
            and model_context.is_model_allowed(mid, category="trainer")
            and _is_ready(mid)
        ):
            ready_fams.add(spec.family)

    touched: set[str] = {str(f) for f in (used_families or ()) if f}
    for tr in tested_trainers or ():
        tr_s = str(tr or "").strip()
        spec = ALL_MODEL_TOOLS.get(tr_s) or ALL_MODEL_TOOLS.get(tr_s.lower())
        if spec is not None and spec.family:
            touched.add(str(spec.family))
    return [fam for fam in _GPU_TRAINER_FAMILIES if fam in ready_fams and fam not in touched]


def _collect_ancestor_digests(view: Mapping[str, Any], incumbent_digest: str) -> set[str]:
    """Collect seed, prior adopted/round incumbents, and explicit stepping-stone ancestors of ``incumbent_digest``."""

    ancestors: set[str] = set()
    seed_dig = str((view.get("seed") or {}).get("digest") or "").strip()
    if seed_dig:
        ancestors.add(seed_dig)
    for item in view.get("ancestry") or ():
        if isinstance(item, str) and item.strip():
            ancestors.add(item.strip())
        elif isinstance(item, Mapping) and item.get("digest"):
            ancestors.add(str(item["digest"]).strip())
    for item in view.get("adoptions") or ():
        if isinstance(item, Mapping) and item.get("digest"):
            ancestors.add(str(item["digest"]).strip())

    cand_by_digest: dict[str, Mapping[str, Any]] = {}
    for rd in view.get("rounds") or ():
        if not isinstance(rd, Mapping):
            continue
        for key in ("incumbent", "incumbent_after"):
            dig = str(rd.get(key) or "").strip()
            if dig:
                ancestors.add(dig)
        for cand in rd.get("candidates") or ():
            if not isinstance(cand, Mapping):
                continue
            c_dig = str(cand.get("digest") or "").strip()
            if c_dig:
                cand_by_digest.setdefault(c_dig, cand)
                if (cand.get("decision") or {}).get("adopted"):
                    ancestors.add(c_dig)

    cur = str(incumbent_digest or "").strip()
    visited: set[str] = set()
    while cur and cur not in visited:
        visited.add(cur)
        rec = cand_by_digest.get(cur)
        if rec is None:
            break
        base_obj = rec.get("base") if isinstance(rec.get("base"), Mapping) else {}
        base_dig = str(base_obj.get("digest") or "").strip()
        beam_dig = str(rec.get("beam_parent") or "").strip()
        par_dig = str(rec.get("parent") or "").strip()
        for anc in (base_dig, beam_dig, par_dig):
            if anc and anc != cur:
                ancestors.add(anc)
        next_cur = (
            base_dig
            if base_dig and base_dig != cur and base_dig not in visited
            else (
                beam_dig
                if beam_dig and beam_dig != cur and beam_dig not in visited
                else (par_dig if par_dig and par_dig != cur and par_dig not in visited else "")
            )
        )
        cur = next_cur
    ancestors.discard(str(incumbent_digest or "").strip())
    ancestors.discard("")
    return ancestors


_CROSSOVER_PAIR_RE = re.compile(
    r"\b(g\d+[a-z0-9_]+)\b(?:\s*[（(][^）)\n]{0,80}[）)])?\s*(?:[×✕]|\s+[xX]\s+)\s*\b(g\d+[a-z0-9_]+)\b"
)
_LABEL_TOKEN_RE = re.compile(r"\b(g\d+[a-z0-9_]+)\b")
_CROSSOVER_HINT_RE = re.compile(r"(?:[×✕]|交叉|crossover|合并|融合)", re.IGNORECASE)


def _collect_tried_crossover_pairs(
    view: Mapping[str, Any],
    *,
    label_to_digest: Mapping[str, str],
) -> set[tuple[str, str]]:
    """Extract unordered digest pairs ``(min_dig, max_dig)`` for crossover combinations already tried in ``view``."""

    l2d: dict[str, str] = {str(k): str(v) for k, v in (label_to_digest or {}).items() if k and v}
    for rd in view.get("rounds") or ():
        if not isinstance(rd, Mapping):
            continue
        gen = int(rd.get("generation") or 0)
        for cand in rd.get("candidates") or ():
            if not isinstance(cand, Mapping):
                continue
            nm = str(cand.get("name") or "").strip()
            dig = str(cand.get("digest") or "").strip()
            if gen > 0 and nm and dig:
                l2d.setdefault(f"g{gen}{nm}", dig)

    tried: set[tuple[str, str]] = set()
    for rd in view.get("rounds") or ():
        if not isinstance(rd, Mapping) or rd.get("finished") is False:
            continue
        round_inc = str(rd.get("incumbent") or "").strip()
        for cand in rd.get("candidates") or ():
            if not isinstance(cand, Mapping):
                continue
            c_dig = str(cand.get("digest") or "").strip()
            base_obj = cand.get("base") if isinstance(cand.get("base"), Mapping) else {}
            base_lbl = str(base_obj.get("label") or "").strip()
            base_dig = str(base_obj.get("digest") or l2d.get(base_lbl) or "").strip()
            hyp = cand.get("hypothesis") if isinstance(cand.get("hypothesis"), Mapping) else {}
            text = "\n".join(
                str(part)
                for part in (
                    cand.get("summary") or "",
                    cand.get("proposal") or "",
                    hyp.get("falsification") or "",
                )
                if part
            )
            for m in _CROSSOVER_PAIR_RE.finditer(text):
                da = l2d.get(m.group(1), "")
                db = l2d.get(m.group(2), "")
                if da and db and da != db and c_dig not in (da, db):
                    tried.add((min(da, db), max(da, db)))
            if base_dig and base_dig != round_inc and _CROSSOVER_HINT_RE.search(text):
                for m_lbl in _LABEL_TOKEN_RE.finditer(text):
                    other_dig = l2d.get(m_lbl.group(1), "")
                    if other_dig and other_dig not in (base_dig, round_inc, c_dig):
                        tried.add((min(base_dig, other_dig), max(base_dig, other_dig)))
    return tried


def _call_judge_program(
    fn: Any,
    *args: Any,
    check_runtime_diagnostics: bool,
    probe_scenarios: Sequence[ProbeScenario] | None = None,
    **kwargs: Any,
) -> Any:
    """Call ``judge_program`` forwarding ``check_runtime_diagnostics`` (and optional ``probe_scenarios``)
    while tolerating legacy mock signatures."""

    call_kw: dict[str, Any] = dict(kwargs)
    if probe_scenarios is not None:
        call_kw["probe_scenarios"] = probe_scenarios
    try:
        return fn(*args, check_runtime_diagnostics=check_runtime_diagnostics, **call_kw)
    except TypeError as exc:
        msg = str(exc)
        if "check_runtime_diagnostics" not in msg and "probe_scenarios" not in msg:
            raise
        if "probe_scenarios" in msg:
            call_kw.pop("probe_scenarios", None)
        if "check_runtime_diagnostics" in msg:
            return fn(*args, **call_kw)
        return fn(*args, check_runtime_diagnostics=check_runtime_diagnostics, **call_kw)


def _call_search_hf_hub(
    query: str = "",
    *,
    pipeline_tag: str = "",
    repo_id: str = "",
    limit: int = 5,
    timeout: float = 10.0,
    proxy: str | None = None,
) -> list[Any]:
    return list(
        _episodes_search.search_hf_hub(
            query=query,
            pipeline_tag=pipeline_tag,
            repo_id=repo_id,
            limit=limit,
            timeout=timeout,
            proxy=proxy,
        )
    )


def _call_search_pypi(
    package_name: str = "",
    *,
    query: str = "",
    limit: int = 5,
    timeout: float = 10.0,
    proxy: str | None = None,
) -> list[Any]:
    return list(
        _episodes_search.search_pypi(
            package_name=package_name,
            query=query,
            limit=limit,
            timeout=timeout,
            proxy=proxy,
        )
    )


def _execute_search_hf_hub(
    *,
    query: str = "",
    pipeline_tag: str = "",
    repo_id: str = "",
    limit: int = 5,
    extra: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if web_search_disabled():
        raise ToolError("search_hf_hub is disabled because ECOGYM_DISABLE_WEB_SEARCH is set")
    q = str(query or "").strip()
    ptag = str(pipeline_tag or "").strip()
    rid = str(repo_id or "").strip()
    if not (q or ptag or rid):
        raise ToolError("search_hf_hub requires at least one of query, pipeline_tag, or repo_id")
    eff_limit = max(1, min(20, int(limit)))
    raw = _call_search_hf_hub(query=q, pipeline_tag=ptag, repo_id=rid, limit=eff_limit)
    results = _format_registry_results(raw)
    out: dict[str, Any] = {
        "query": q,
        "pipeline_tag": ptag,
        "repo_id": rid,
        "count": len(results),
        "results": results,
    }
    if extra is not None:
        out.update(extra())
    return out


def _execute_search_pypi(
    *,
    package_name: str = "",
    query: str = "",
    limit: int = 5,
    extra: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if web_search_disabled():
        raise ToolError("search_pypi is disabled because ECOGYM_DISABLE_WEB_SEARCH is set")
    pkg = str(package_name or "").strip()
    q = str(query or "").strip()
    if not (pkg or q):
        raise ToolError("search_pypi requires at least one of package_name or query")
    eff_limit = max(1, min(20, int(limit)))
    raw = _call_search_pypi(package_name=pkg, query=q, limit=eff_limit)
    results = _format_registry_results(raw)
    out: dict[str, Any] = {
        "package_name": pkg,
        "query": q,
        "count": len(results),
        "results": results,
    }
    if extra is not None:
        out.update(extra())
    return out


def _registry_search_tools(
    *,
    check_open: Callable[[], None] | None = None,
    extra: Callable[[], dict[str, Any]] | None = None,
) -> list[Tool]:
    """Build strictly domain-neutral structured MCP tools for HuggingFace Hub and PyPI lookups."""

    def _run_hf(
        query: str = "",
        pipeline_tag: str = "",
        repo_id: str = "",
        limit: int = 5,
    ) -> dict[str, Any]:
        if check_open is not None:
            check_open()
        return _execute_search_hf_hub(
            query=query,
            pipeline_tag=pipeline_tag,
            repo_id=repo_id,
            limit=limit,
            extra=extra,
        )

    def _run_pypi(
        package_name: str = "",
        query: str = "",
        limit: int = 5,
    ) -> dict[str, Any]:
        if check_open is not None:
            check_open()
        return _execute_search_pypi(
            package_name=package_name,
            query=query,
            limit=limit,
            extra=extra,
        )

    return [
        Tool(
            "search_hf_hub",
            "结构化检索 HuggingFace Hub 公开模型仓库元数据"
            "（按关键词 query、任务标签 pipeline_tag 或精确 owner/repo 查询）。",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词"},
                    "pipeline_tag": {"type": "string", "description": "可选 HuggingFace pipeline_tag 过滤"},
                    "repo_id": {"type": "string", "description": "可选精确仓库 ID（owner/repo）"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20, "description": "返回条数上限（默认 5）"},
                },
            },
            _run_hf,
        ),
        Tool(
            "search_pypi",
            "结构化查询 PyPI 公开软件包的精确版本、摘要、依赖与主页元数据（按包名 package_name 或关键词 query 查询）。",
            {
                "type": "object",
                "properties": {
                    "package_name": {"type": "string", "description": "精确 PyPI 软件包名称"},
                    "query": {"type": "string", "description": "可选搜索关键词"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20, "description": "返回条数上限（默认 5）"},
                },
            },
            _run_pypi,
        ),
    ]


def _format_registry_results(items: Sequence[Any]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for item in items:
        if isinstance(item, Mapping):
            out.append({
                "url": str(item.get("url") or ""),
                "title": str(item.get("title") or ""),
                "snippet": str(item.get("snippet") or ""),
                "page_age": str(item.get("page_age") or ""),
                "backend": str(item.get("backend") or ""),
            })
        else:
            out.append({
                "url": str(getattr(item, "url", "") or ""),
                "title": str(getattr(item, "title", "") or ""),
                "snippet": str(getattr(item, "snippet", "") or ""),
                "page_age": str(getattr(item, "page_age", "") or ""),
                "backend": str(getattr(item, "backend", "") or ""),
            })
    return out


def _dynamic_context_length(
    specs: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None = None,
    *,
    min_len: int = 16,
    max_len: int = 512,
) -> int:
    """Derive a domain-agnostic default context length from ``season_steps`` and ``horizons``."""

    spec_list = [specs] if isinstance(specs, Mapping) else [s for s in (specs or ()) if isinstance(s, Mapping)]
    max_h = 1
    max_s = 1
    for sp in spec_list:
        for h in sp.get("horizons") or ():
            if isinstance(h, (int, float)) and not isinstance(h, bool) and int(h) > max_h:
                max_h = int(h)
        raw_s = sp.get("season_steps")
        if isinstance(raw_s, (int, float)) and not isinstance(raw_s, bool) and int(raw_s) > max_s:
            max_s = int(raw_s)
    derived = max(4 * max_h, 3 * max_s, int(min_len))
    return max(int(min_len), min(int(max_len), int(derived)))


def _dynamic_lag_offsets(season_steps: int, max_horizon: int) -> tuple[int, int, int, int]:
    """Return 4 strictly increasing log-spaced positive lag offsets derived from ``season_steps`` & ``horizons``."""

    s_val = int(season_steps) if int(season_steps) > 1 else 0
    h_val = max(1, int(max_horizon))
    cap = max(4, min(256, s_val if s_val > 1 else max(4, h_val)))
    raw = [
        1,
        max(2, round(cap ** (1.0 / 3.0))),
        max(3, round(cap ** (2.0 / 3.0))),
        cap,
    ]
    out: list[int] = []
    for val in raw:
        v = int(val)
        if out and v <= out[-1]:
            v = out[-1] + 1
        out.append(v)
    return (out[0], out[1], out[2], out[3])

if TYPE_CHECKING:
    from .methods import MethodRegistry

NAMES = "abcdefghij"
SCREEN_LIMIT = 12  # template variants screen_templates judges in one call
SCREEN_TOTAL = 48  # ... and in one evolver session
SCREEN_TIE = 0.0005  # a task's local change this small counts as neither better nor worse
SCREEN_RESERVE = 180.0  # session seconds a screen leaves for writing and checking candidates after it returns
# Cap local screening/smoke per-task judge limits (calibration_uq is ~4x smaller than model_selection):
# prevents one slow O(T^2) candidate from hanging screen_templates or triggering 30-40% hidden-stage timeouts.
SCREEN_TASK_TOTAL_SECONDS = 120.0
SCREEN_TASK_FIT_SECONDS = 90.0
SCREEN_TASK_FORECAST_SECONDS = 30.0
SCREEN_TASK_TOTAL_SECONDS_MODELS = 480.0
SCREEN_TASK_FIT_SECONDS_MODELS = 240.0
SCREEN_TASK_FORECAST_SECONDS_MODELS = 120.0
FAST_SCREEN_PROBE_SAMPLE_SIZE = 16  # lightweight counterfactual probe sample size during scope="fast"
FULL_PROBE_SAMPLE_SIZE = 32  # full counterfactual probe sample size for scope="full" and check_candidate
LOCAL_COLLAPSE_THRESHOLD = -0.25  # single-task local score collapse threshold (worse than naive by >0.25)
LOCAL_TASK_COLLAPSE_FLOOR = -0.05  # check_candidate per-task collapse floor when inc_sc >= 0: max(-0.05, inc_sc - 0.15)
LOCAL_TASK_COLLAPSE_DROP = 0.15  # check_candidate per-task drop below incumbent threshold
LOCAL_TASK_COLLAPSE_NEG_DROP = 0.10  # extra drop tolerance when inc_sc < 0: min(-0.05, inc_sc - 0.10)
LOCAL_CELL_COLLAPSE_THRESHOLD = -0.50  # check_candidate per-cell catastrophic collapse floor
ZERO_CELL_SKILL_EPS = 1e-6  # |cell skill| <= this counts as a zero-skill (naive-fallback) cell
ZERO_CELL_COLLAPSE_SHARE = 0.25  # check_candidate zero-cell collapse share floor on tasks with >= 4 cells
ZERO_CELL_MIN_CELLS = 4  # minimum cells on a task before zero-cell collapse gate applies
HORIZON_ALIAS_TOL = 1e-12  # max|y[:, 0] - y[:, -1]| <= this flags identical h_min vs h_max horizon aliasing
TEMPLATE_MONOLITH_HARD_MAX_LINES = 550  # hard cap on single-file predictor.py when ecotk/ has 0 user helper modules
TEMPLATE_BLOAT_WARN_LINES = 450  # non-blocking bloat_warnings line threshold on template/predictor.py
FRONTIER_DROP_BLOCK_THRESHOLD = 0.05  # check_candidate severe drop below archived non-naive frontier best template
FRONTIER_MIN_NON_NAIVE_SCORE = 0.05  # minimum archived frontier local score to enable frontier drop guard
FRONTIER_DROP_DISTINCT_ERR_CORR = 0.90  # distinct model family err_corr ceiling softening frontier drop to warning
AUTO_SEED_TPL_TASK_CRASH_THRESHOLD = -0.03  # severe per-task template-direct drop disqualifying auto-seeding
TARGET_STEM_HARDCODE_MIN_DISTINCT = 3  # distinct task target stems in template string literals triggering hard block
BUILTIN_FUTURE_CONDITIONED_SEQUENCE_TRAINERS = frozenset({
    "dlinear_revin",
    "itransformer_revin",
    "timexer_revin",
    "mirnn_masked",
    "nsm_ude_pulse",
})
_BUILTIN_ECOTK_FILES = frozenset({"__init__.py", "backtest.py", "features.py", "models.py"})
QUADRATIC_BLOCK_RATIO_THRESHOLD = 4.0  # confirmed severe O(T^2) ratio threshold for check_candidate hard gate
QUADRATIC_BLOCK_MS_LONG_THRESHOLD = 20.0  # confirmed severe O(T^2) 512-row median latency floor (ms)
PROBE_MIN_SESSION_REMAINING_SECONDS = 300.0
PROBE_FAST_BUDGET_CAP_SECONDS = 360.0
PROBE_FULL_BUDGET_CAP_SECONDS = 600.0
PROBE_MIN_BUDGET_SECONDS = 60.0
PROBE_SESSION_BUDGET_SHARE = 0.35
PROBE_LOW_SM_WARMUP_CAP_SECONDS = 240.0
PROBE_DEFAULT_MAX_COVARIATES = 8


class _CompositeCancel:
    """Thread-safe OR-composition of a parent cancel event and a local budget-expiry event."""

    def __init__(self, parent: Any, child: threading.Event) -> None:
        self._parent = parent
        self._child = child

    def is_set(self) -> bool:
        return bool(self._child.is_set() or (self._parent is not None and self._parent.is_set()))

    def set(self) -> None:
        self._child.set()

    def wait(self, timeout: float | None = None) -> bool:
        if self.is_set():
            return True
        if self._parent is None:
            return self._child.wait(timeout)
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        while not self.is_set():
            step = 0.05 if deadline is None else min(0.05, max(0.0, deadline - time.monotonic()))
            if step <= 0.0 and deadline is not None:
                return self.is_set()
            self._child.wait(step)
        return True


class _DeadlineCancel:
    """Thread-safe cancel view that sets when either ``parent`` is set or ``timeout_s`` elapses."""

    def __init__(
        self,
        parent: Any = None,
        timeout_s: float = 240.0,
        *,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._parent = parent
        self._clock = clock_fn
        self._timeout_s = max(0.0, float(timeout_s))
        self._deadline = self._clock() + self._timeout_s
        self._manual = threading.Event()

    @property
    def expired(self) -> bool:
        return self._clock() >= self._deadline

    def is_set(self) -> bool:
        if self._manual.is_set():
            return True
        if self._parent is not None and self._parent.is_set():
            return True
        return self.expired

    def set(self) -> None:
        self._manual.set()

    def wait(self, timeout: float | None = None) -> bool:
        if self.is_set():
            return True
        now = self._clock()
        rem = max(0.0, self._deadline - now)
        wait_until = (now + min(timeout, rem)) if timeout is not None else self._deadline
        while not self.is_set():
            left = wait_until - self._clock()
            if left <= 0.0:
                return self.is_set()
            self._manual.wait(min(0.05, left))
        return True


COLLECT_INSPECT_TIMEOUT_SECONDS = 240.0  # per-candidate post-session collect() hard cap in Mode A
COLLECT_INSPECT_TIMEOUT_SECONDS_MODELS = 360.0  # per-candidate post-session collect() hard cap in Mode B
SCREEN_VARIANT_TIMEOUT_FAST_SECONDS = 180.0  # per-variant screen_templates(scope="fast") cap in Mode A
SCREEN_VARIANT_TIMEOUT_FAST_SECONDS_MODELS = 300.0  # per-variant screen_templates(scope="fast") cap in Mode B
SCREEN_VARIANT_TIMEOUT_FULL_SECONDS = 300.0  # per-variant screen_templates(scope="full") cap in Mode A
SCREEN_VARIANT_TIMEOUT_FULL_SECONDS_MODELS = 480.0  # per-variant screen_templates(scope="full") cap in Mode B
WEAK_START_THRESHOLD = 0.05  # visible local score at/above which mid-tier anchoring risk can trigger
ANCHORING_RISK_GAP_THRESHOLD = -0.015  # cand_local - agent_local_ref below this flags anchoring risk
ANCHORING_BREAKOUT_MARGIN = 0.02  # target breakout margin above visible local agent baseline
COLD_START_GROUP_DRO_LAMBDA = 0.5  # worst-group gap penalty weight under cold-start Group-DRO ranking
BOOTSTRAP_PROBE_FLOOR_MIN = 0.60  # minimum progressive probe pre-screen floor during bootstrap
BOOTSTRAP_PROBE_FLOOR_OFFSET = 0.10  # bootstrap pre-screen relaxation below min_probe_pass_rate
DEAD_END_REPAIR_PROBE_GAIN = 0.05  # probe pass-rate gain that downgrades dead-end hard block to warning
DEAD_END_REPAIR_MIN_GROUP_GAIN = 0.03  # worst-group local gain that downgrades dead-end hard block to warning
BLEND_WEIGHT_GRID: tuple[float, ...] = (0.10, 0.20, 0.35, 0.50)  # fixed grid fitted strictly on calibration_pre
ORTHOGONAL_ERR_CORR_MAX = 0.985  # max err_corr vs incumbent to qualify for orthogonal pre-screen track
ORTHOGONAL_MIN_SOLO_GAIN = -0.05  # solo gain floor for orthogonal blend candidates
CLONAL_SIBLING_ERR_CORR = 0.995  # sibling err_corr threshold for stagnation clonal rejection
CLONAL_SIBLING_SCORE_GAP = 0.015  # siblings differing by >= this score are distinct amplitudes, not clones
PARADIGM_SWITCH_MAX_ERR_CORR = 0.992  # hard err_corr ceiling vs incumbent on paradigm-switch/reset slots
PARADIGM_SWITCH_BREAKTHROUGH_GAIN = 0.02  # genuine breakthrough gain exempts from pure-collinearity rejection
HARD_DEAD_END_OVERLAP = 0.60  # intra-run dead-end edit overlap upgraded to hard rejection under stagnation
VARIANT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,40}$")
ARCHIVE_LIMIT = 24  # earlier candidates copied into the evolver's archive/
SIMILAR_EDITS = 0.5  # two candidates sharing this share of their added lines get a warning
HARD_OVERLAP_EDITS = 0.65  # share at or above which twin candidates are rejected to protect Bonferroni power
COLD_START_NAIVE_LOCAL_SCORE = 0.05  # incumbent local mean <= this marks a naive cold-start template (Gen 1+)
FUNCTIONAL_ORTHOGONAL_ERR_CORR = 0.95  # local err_corr below which textual scaffolding overlap is functionally distinct
FAMILY_ORTHOGONAL_ERR_CORR = 0.985  # local err_corr ceiling when two candidates also use distinct ML model families
# Strictly below SCREEN_TASK_TOTAL_SECONDS (120s) so 90-119s slow/O(T^2) templates finish local judging and hit
# the explicit hard-cap diagnostic rather than leaking into hidden evaluation and triggering high-concurrency timeouts.
TEMPLATE_HARD_MAX_LOCAL_SECONDS = 90.0  # single-task local runtime cap rejecting O(T²)/timeout-prone templates early
SPEEDUP_REF_MIN_MAX_SECONDS = 10.0  # reference worst task must be at least this slow to exempt a bit-identical speedup
SPEEDUP_REF_MIN_TOTAL_SECONDS = 25.0  # or total local runtime across tasks must be at least this slow
SPEEDUP_MIN_RATIO = 2.0  # verified speedup refactor must cut total local runtime by at least 2x
SPEEDUP_MIN_TOTAL_SAVED_SECONDS = 10.0  # minimum total seconds saved across tasks
SPEEDUP_MIN_MAX_SAVED_SECONDS = 8.0  # or minimum seconds saved on the slowest task
SPEEDUP_MAX_WORST_RATIO = 0.75  # slowest task must also be at least 25% faster
LAYOUT = frozenset({"harness.toml", "instructions.md", "skills", "template", "memory", "hooks"})  # harness dirs/files
PROMPT_BLOAT_CHARS = 14_000  # combined instructions.md + memory/lessons.md chars triggering anti-bloat warning
MAX_RECOMMENDED_SKILLS = 4  # skill directory count above which selection accuracy tends to degrade
NOTE_KINDS = ("lesson", "finding", "dead_end")
PROPOSAL_LIMIT = 20_000
PROPOSAL_MIN = 80  # characters a written proposal has at least (the template's headings alone have fewer)
REMIND_SHARE = 0.3  # task_info lists what is left to do once this share of the session's time remains
METHOD_RESEARCH_MODES = ("internal", "supplied", "autonomous")
METHOD_RESEARCH_MARKER = "\n<!-- ecogym-method-research -->\n"
METHOD_RECORD_LIMIT = 12
METHOD_DECISIONS = ("direct", "adapt", "skip")
MAX_SHARED_JUDGED = 256  # bounded in-memory LRU cap for cross-generation local template smoke cache
MAX_SHARED_EVALS = 256  # bounded LRU cap matched to MAX_SHARED_JUDGED so incumbent evals never desync/evict early
PROMPT = ("请先阅读当前目录下的 EVOLVE.md 和 AGENTS.md，然后评审 evidence/ 中的证据，"
          "在 candidates/ 下完成各个候选 Harness，写好 proposals/，并用 check_candidate 逐个检查通过。")


def smoke_cache_key(
    stage: str,
    template_id: str,
    bench_digests: tuple[str, ...],
    limits: Limits,
    *,
    model_tools_digest: str = "",
) -> tuple[Any, ...]:
    """Canonical cache key for ``shared_judged`` including judge limits and Mode B model-tool digest."""

    base = (
        stage,
        template_id,
        bench_digests,
        (limits.fit_seconds, limits.forecast_seconds, limits.total_seconds, limits.max_error_share),
    )
    if model_tools_digest:
        return (*base, model_tools_digest)
    return base


@dataclass(frozen=True, slots=True)
class EvolverSettings:
    minutes: float = 60.0
    tokens: int = 6_000_000
    model: str = "deepseek-v4-pro"
    reasoning_effort: str = "high"
    candidates: int = 2
    timeouts: GatewayTimeouts = field(default_factory=GatewayTimeouts)


def template_digest(template: Path) -> str:
    """Every file of a template directory (path and bytes, in order): what the judge copies and runs."""

    sha = hashlib.sha256(b"ecogym.template/1\n")
    for path in sorted(item for item in template.rglob("*") if item.is_file() and not item.is_symlink()):
        data = path.read_bytes()
        sha.update(f"{path.relative_to(template).as_posix()}\n{len(data)}\n".encode())
        sha.update(data)
    return sha.hexdigest()


def non_template_shell_digest(harness: Harness) -> str:
    """Digest of all non-``template/``, non-``harness.toml`` content files plus ``[agent]`` options.

    Two harnesses sharing ``non_template_shell_digest`` differ only inside ``template/`` (or descriptive
    ``harness.toml`` fields), whereas strategy-only edits to ``instructions.md``, ``skills/``, ``hooks/``,
    ``memory/``, or ``[agent]`` produce a distinct digest.
    """

    sha = hashlib.sha256(b"ecogym.harness-shell/1\n")
    sha.update(json.dumps(asdict(harness.agent), sort_keys=True).encode())
    for relative in content_files(harness.root):
        rel = relative.as_posix()
        if rel == "harness.toml" or rel.startswith("template/"):
            continue
        data = (harness.root / relative).read_bytes()
        sha.update(f"\n{rel}\n{len(data)}\n".encode())
        sha.update(data)
    return sha.hexdigest()


def copy_tree(source: Path, target: Path) -> None:
    """Copy a directory the agent wrote, without following links; regular files only."""

    try:
        copy_regular_tree(
            source,
            target,
            max_files=MAX_FILES,
            max_bytes=MAX_BYTES,
            skip_dirs=("__pycache__",),
            skip_file=lambda name: name.startswith(".") or name.endswith(".pyc"),
        )
    except CopyError as error:
        raise HarnessError(str(error)) from None


def _read_text(path: Path, limit: int) -> str:
    if path.is_symlink() or not path.is_file():
        return ""
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        return stream.read(limit).decode("utf-8", "replace")


def _publish_adapter(root: Path, adapter: Path, variant: str) -> None:
    """Publish the verified source in a new variant, without following workspace links."""

    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with contextlib.ExitStack() as stack:
        directory = os.open(root, flags)
        stack.callback(os.close, directory)
        for part in ("work", "variants"):
            directory = os.open(part, flags, dir_fd=directory)
            stack.callback(os.close, directory)
        os.mkdir(variant, dir_fd=directory)
        try:
            os.rename(adapter, variant, dst_dir_fd=directory)
        except OSError:
            with contextlib.suppress(OSError):
                os.rmdir(variant, dir_fd=directory)
            raise
    prepare_workspace_tree(root / "work" / "variants" / variant)


_GENERIC_VERSION_TOKEN_RE = re.compile(r"^v\d+$", re.IGNORECASE)


def forbidden_terms(tasks: Sequence[TaskSpec]) -> list[str]:
    """Names of the training tasks: dataset, card, task and episode ids, and their identifier-like parts.

    A part that mixes letters and digits (``site2018`` in ``domain.site2018.entity.target@1``) names a
    dataset as surely as the full id; plain words, bare numbers, and generic version tags (``v1``, ``v2``)
    stay allowed because they are domain-agnostic vocabulary.
    """

    terms = set()
    for task in tasks:
        names = {task.dataset, base_id(task.id), task.id, *task.episodes}
        terms |= names
        terms |= {
            part for name in names for part in re.split(r"[._@:/-]", name)
            if re.search(r"[A-Za-z]", part)
            and re.search(r"\d", part)
            and not _GENERIC_VERSION_TOKEN_RE.match(part)
        }
    return sorted(terms)


_GENERIC_TARGET_STEMS = frozenset({
    "time", "date", "step", "index", "timestamp", "datetime", "epoch", "hour", "day", "week", "month", "year",
    "target", "targets", "label", "labels", "value", "values", "series", "signal", "state", "states",
    "action", "actions", "control", "controls", "input", "inputs", "output", "outputs",
    "feature", "features", "exog", "exogenous", "future", "history", "horizon", "horizons",
    "mean", "median", "std", "var", "min", "max", "sum", "avg", "count", "rate", "ratio", "diff", "delta",
    "log", "sqrt", "norm", "scale", "level", "trend", "slope", "drift", "residual", "residuals", "error",
    "pred", "preds", "forecast", "forecasts", "baseline", "persistence", "seasonal", "season",
    "segment", "segments", "panel", "group", "groups", "batch", "block", "fold", "split", "stage",
    "train", "valid", "test", "score", "skill", "loss", "weight", "weights", "bias", "shift", "clip",
    "model", "models", "ridge", "linear", "tree", "gbdt", "mlp", "spec", "column", "columns", "name", "role",
    "data", "frame", "array", "matrix", "vector", "tensor", "mask", "flag", "event", "pulse", "zero",
    "first", "last", "next", "prev", "prior", "post", "init", "initial", "final", "start", "stop",
    "high", "low", "true", "false", "none", "null", "auto", "default", "base", "main", "core",
    "util", "utils", "helper", "info", "meta", "config", "param", "params", "kwargs", "args", "self",
    "total", "active", "direct", "global", "local", "daily", "hourly", "weekly", "monthly",
})

_TARGET_STAT_PREFIXES = (
    "log10_", "log1p_", "log2_", "log_", "ln_", "sqrt_", "delta_", "diff_", "d_",
    "norm_", "z_", "rel_", "abs_", "raw_", "obs_", "pred_",
)
_TARGET_STAT_SUFFIXES = (
    "_log10", "_log1p", "_log", "_delta", "_diff", "_norm", "_z", "_std", "_mean",
    "_rate", "_ratio", "_conc", "_density", "_level", "_index", "_val", "_value",
    "_target", "_obs", "_pred",
)


def extract_target_stem_groups(tasks: Sequence[TaskSpec]) -> dict[str, frozenset[str]]:
    """Dynamically map each unique suite target name to its non-generic stem strings.

    Zero hardcoded domain names: strips generic statistical prefixes/suffixes and ignores
    short (<= 3 char) or generic schema/math tokens.
    """

    groups: dict[str, set[str]] = {}
    for task in tasks:
        for raw_t in getattr(task, "targets", ()) or ():
            t_name = str(getattr(raw_t, "name", raw_t) or "").strip()
            if not t_name:
                continue
            low = t_name.lower()
            stems: set[str] = set()
            if len(low) >= 4 and low not in _GENERIC_TARGET_STEMS:
                stems.add(low)
            stripped = low
            for pref in _TARGET_STAT_PREFIXES:
                if stripped.startswith(pref) and len(stripped) > len(pref):
                    stripped = stripped[len(pref):]
                    break
            for suff in _TARGET_STAT_SUFFIXES:
                if stripped.endswith(suff) and len(stripped) > len(suff):
                    stripped = stripped[:-len(suff)]
                    break
            if len(stripped) >= 4 and stripped not in _GENERIC_TARGET_STEMS:
                stems.add(stripped)
            if stems:
                groups.setdefault(low, set()).update(stems)
    return {k: frozenset(v) for k, v in sorted(groups.items())}


def _iter_code_string_literals(src: str) -> Iterable[str]:
    """Yield non-docstring Python string literals from ``src`` via AST."""

    try:
        tree = ast.parse(src)
    except SyntaxError:
        return
    docstring_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", None) or ()
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                docstring_ids.add(id(body[0].value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstring_ids:
            yield node.value


def target_stem_hardcoding_problems(
    staging: Path,
    tasks: Sequence[TaskSpec],
    *,
    min_distinct: int = TARGET_STEM_HARDCODE_MIN_DISTINCT,
) -> list[str]:
    """Reject templates whose Python code embeds >= ``min_distinct`` suite target stems as string literals."""

    stem_groups = extract_target_stem_groups(tasks)
    if len(stem_groups) < min_distinct:
        return []
    tpl_dir = staging / "template"
    if not tpl_dir.is_dir():
        return []
    stem_to_targets: dict[str, set[str]] = {}
    for t_key, stems in stem_groups.items():
        for st in stems:
            stem_to_targets.setdefault(st, set()).add(t_key)
    matched_targets: dict[str, str] = {}
    matched_files: set[str] = set()
    for py_path in sorted(tpl_dir.rglob("*.py")):
        if not py_path.is_file() or py_path.is_symlink():
            continue
        rel = py_path.relative_to(staging).as_posix()
        src = _read_text(py_path, 400_000)
        if not src:
            continue
        file_hit = False
        for lit in _iter_code_string_literals(src):
            if "\n" in lit or len(lit) > 80:
                continue
            s_low = lit.strip().lower()
            if len(s_low) < 4 or s_low in _GENERIC_TARGET_STEMS:
                continue
            hits: set[str] = set()
            if s_low in stem_to_targets:
                hits.update(stem_to_targets[s_low])
            else:
                for tok in re.split(r"[^a-z0-9]+", s_low):
                    if len(tok) >= 4 and tok not in _GENERIC_TARGET_STEMS and tok in stem_to_targets:
                        hits.update(stem_to_targets[tok])
            if hits:
                file_hit = True
                for t_key in sorted(hits):
                    matched_targets.setdefault(t_key, s_low)
        if file_hit:
            matched_files.add(rel)
    if len(matched_targets) >= min_distinct:
        shown = ", ".join(f"`{matched_targets[k]}`" for k in sorted(matched_targets)[:6])
        files_desc = ", ".join(sorted(matched_files)[:3])
        return [
            f"模板硬编码目标列/实体词干硬拦截（{files_desc} 嵌入了 {len(matched_targets)} 个套件目标词干："
            f"{shown}，≥ 上限 {min_distinct}）：禁止在模板源码中按具体目标名硬编码先验表或条件分支；"
            "请改用 `spec['targets']`、`spec['columns']`、`spec['future_pairings']` 与纯数据驱动统计规则。"
        ]
    return []


def _template_ecotk_user_helpers(template_dir: Path) -> list[Path]:
    """Return user-authored Python helper modules under ``template/ecotk/`` (excluding built-in stubs)."""

    ecotk_dir = template_dir / "ecotk"
    if not ecotk_dir.is_dir() or ecotk_dir.is_symlink():
        return []
    return sorted(
        p for p in ecotk_dir.rglob("*.py")
        if p.is_file()
        and not p.is_symlink()
        and not (len(p.relative_to(ecotk_dir).parts) == 1 and p.name in _BUILTIN_ECOTK_FILES)
    )


def _horizon_aliasing_findings(
    evals_map: Mapping[str, Any] | None,
    *,
    inc_evals_map: Mapping[str, Any] | None = None,
    tol: float = HORIZON_ALIAS_TOL,
) -> list[str]:
    """Detect non-naive multi-horizon predictors whose h_min and h_max predictions are numerically identical."""

    if not evals_map:
        return []
    aliased: list[str] = []
    for tid, ev in sorted(evals_map.items()):
        stage = getattr(ev, "stage", None)
        pred = getattr(ev, "raw_predicted", None)
        if pred is None:
            pred = getattr(ev, "predicted", None)
        obs = getattr(stage, "observed", None)
        base = getattr(stage, "baseline", None)
        cells = getattr(stage, "cells", None) or ()
        if stage is None or pred is None or obs is None or not cells:
            continue
        pred_arr = np.asarray(pred, dtype=np.float64)
        obs_arr = np.asarray(obs, dtype=np.float64)
        base_arr = np.asarray(base, dtype=np.float64) if base is not None else None
        if pred_arr.ndim != 2 or obs_arr.shape != pred_arr.shape or pred_arr.shape[1] < 4:
            continue
        by_target: dict[str, list[tuple[int, int]]] = {}
        for ci, cell in enumerate(cells):
            t_name = str(getattr(cell, "target", "") or "")
            h_val = int(getattr(cell, "horizon", 0) or 0)
            if t_name and h_val >= 1:
                by_target.setdefault(t_name, []).append((h_val, ci))
        inc_ev = (inc_evals_map or {}).get(tid)
        inc_pred_arr: np.ndarray | None = None
        inc_base_arr: np.ndarray | None = None
        inc_cell_idx: dict[tuple[str, int], int] = {}
        if inc_ev is not None and getattr(inc_ev, "stage", None) is not None:
            ip = getattr(inc_ev, "raw_predicted", None)
            if ip is None:
                ip = getattr(inc_ev, "predicted", None)
            if ip is not None:
                inc_pred_arr = np.asarray(ip, dtype=np.float64)
            ib = getattr(inc_ev.stage, "baseline", None)
            if ib is not None:
                inc_base_arr = np.asarray(ib, dtype=np.float64)
            for ici, icell in enumerate(getattr(inc_ev.stage, "cells", ()) or ()):
                inc_cell_idx[(str(getattr(icell, "target", "")), int(getattr(icell, "horizon", 0) or 0))] = ici
        for t_name, h_pairs in sorted(by_target.items()):
            h_pairs.sort(key=lambda item: item[0])
            if len(h_pairs) < 2 or h_pairs[-1][0] < 2:
                continue
            h_first, ci_first = h_pairs[0]
            h_last, ci_last = h_pairs[-1]
            p_first = pred_arr[ci_first]
            p_last = pred_arr[ci_last]
            fin = np.isfinite(p_first) & np.isfinite(p_last)
            if int(fin.sum()) < 4:
                continue
            obs_f = obs_arr[ci_first]
            obs_fin = obs_f[fin & np.isfinite(obs_f)]
            obs_std = float(np.std(obs_fin)) if obs_fin.size >= 4 else 0.0
            pred_std = float(np.std(p_first[fin]))
            if obs_std <= 1e-8 and pred_std <= 1e-8:
                continue
            if base_arr is not None and base_arr.shape == pred_arr.shape:
                b_first = base_arr[ci_first]
                bfin = fin & np.isfinite(b_first)
                if int(bfin.sum()) >= 4 and float(np.max(np.abs(p_first[bfin] - b_first[bfin]))) <= 1e-9:
                    continue
            max_h_diff = float(np.max(np.abs(p_first[fin] - p_last[fin])))
            if max_h_diff > tol:
                continue
            if (
                inc_pred_arr is not None
                and inc_pred_arr.ndim == 2
                and (t_name, h_first) in inc_cell_idx
                and (t_name, h_last) in inc_cell_idx
            ):
                ip1 = inc_pred_arr[inc_cell_idx[(t_name, h_first)]]
                ip2 = inc_pred_arr[inc_cell_idx[(t_name, h_last)]]
                ifin = np.isfinite(ip1) & np.isfinite(ip2)
                if int(ifin.sum()) >= 4 and float(np.max(np.abs(ip1[ifin] - ip2[ifin]))) <= tol:
                    inc_non_naive_target = True
                    if inc_base_arr is not None and inc_base_arr.shape == inc_pred_arr.shape:
                        ib1 = inc_base_arr[inc_cell_idx[(t_name, h_first)]]
                        ibfin = ifin & np.isfinite(ib1)
                        if int(ibfin.sum()) >= 4 and float(np.max(np.abs(ip1[ibfin] - ib1[ibfin]))) <= 1e-9:
                            inc_non_naive_target = False
                    if inc_non_naive_target:
                        continue
            aliased.append(f"`{tid}`:{t_name}(h={h_first}≡h={h_last})")
    return aliased


def _build_train_prefix_schema_preview(benches: Sequence[Bench]) -> dict[str, Any]:
    """Build a zero-leakage schema & array-shape preview strictly from ``calibration_fit_prefix``."""

    task_rows: list[dict[str, Any]] = []
    for bench in benches:
        if not isinstance(bench, Bench):
            continue
        item = calibration_fit_prefix_data(bench)
        if item.get("stage") != MAX_STAGE_STANDALONE:
            raise ToolError("internal leakage firewall violation: non-prefix stage detected in schema preview")
        spec = dict(item.get("spec") or {})
        cols = [str(c) for c in (item.get("columns") or ())]
        fcols = [str(c) for c in (item.get("future_columns") or ())]
        f_roles = _task_future_roles(spec)
        col_roles = _task_column_roles(spec)
        actions = sorted({
            c for c in (*cols, *fcols)
            if _canonical_role_bucket(f_roles.get(c) or col_roles.get(c)) == "action"
        })
        targets = [str(t) for t in (spec.get("targets") or ())]
        horizons = [int(h) for h in (spec.get("horizons") or ())]
        vals = np.asarray(item["values"], dtype=np.float64)
        t_arr = np.asarray(item["time"])
        has_future = bool(item.get("fit_future") is not None and fcols)
        has_segment_id = item.get("segment_id") is not None
        arrays_meta: dict[str, dict[str, Any]] = {
            "time": {"shape": [int(d) for d in t_arr.shape], "dtype": str(t_arr.dtype)},
            "values": {"shape": [int(d) for d in vals.shape], "dtype": str(vals.dtype)},
        }
        n_cols = int(vals.shape[1]) if vals.ndim == 2 else 0
        predict_meta: dict[str, dict[str, Any]] = {
            "history_tail": {"shape": ["<=context_length", n_cols], "dtype": "float64"},
            "values": {"shape": ["<=context_length", n_cols], "dtype": "float64"},
            "time": {"shape": ["<=context_length"], "dtype": "int64"},
            "history_len": {"shape": [1], "dtype": "int64"},
        }
        if has_future:
            ff_arr = np.asarray(item["fit_future"], dtype=np.float64)
            arrays_meta["fit_future"] = {"shape": [int(d) for d in ff_arr.shape], "dtype": str(ff_arr.dtype)}
            predict_meta["future"] = {
                "shape": [int(ff_arr.shape[1]) if ff_arr.ndim >= 2 else (max(horizons) if horizons else 1), len(fcols)],
                "dtype": "float64",
            }
        if has_segment_id:
            seg_arr = np.asarray(item["segment_id"], dtype=np.int64)
            arrays_meta["segment_id"] = {"shape": [int(d) for d in seg_arr.shape], "dtype": "int64"}
            predict_meta["segment_id"] = {"shape": ["<=context_length"], "dtype": "int64"}
        spec_cols_list = [dict(c) for c in (spec.get("columns") or ()) if isinstance(c, Mapping)]
        spec_preview: dict[str, Any] = {
            "columns": spec_cols_list,
            "targets": targets,
            "horizons": horizons,
            "known_future_columns": fcols if has_future else [],
            "season_steps": int(spec.get("season_steps") or 1),
        }
        if isinstance(spec.get("bounds"), Mapping) and spec.get("bounds"):
            spec_preview["bounds"] = dict(spec["bounds"])
        task_rows.append({
            "task_id": str(item["task_id"]),
            "group": str(getattr(bench.task, "dataset", "") or base_id(bench.task.id)),
            "stage": MAX_STAGE_STANDALONE,
            "step": str(item.get("step") or ""),
            "season_steps": int(spec.get("season_steps") or 1),
            "rows": int(item.get("rows") or 0),
            "manifest_columns": cols,
            "columns": spec_cols_list,
            "spec_columns": spec_cols_list,
            "spec": spec_preview,
            "targets": targets,
            "horizons": horizons,
            "actions": actions,
            "future_columns": fcols if has_future else [],
            "has_future": has_future,
            "has_segment_id": has_segment_id,
            "arrays": arrays_meta,
            "predict_arrays": predict_meta,
        })
    return {
        "schema": "ecogym.train-prefix-schema/1",
        "source_stage": MAX_STAGE_STANDALONE,
        "contract_notes": {
            "manifest_columns_type": "list[str] matching task['columns'] in <data-dir>/manifest.json",
            "manifest_task_columns_type": "list[str] in <data-dir>/manifest.json",
            "columns_type": (
                "list[dict] ({name, role, ...}) matching task['spec']['columns'] "
                "and model_def.predict(..., spec)['columns']"
            ),
            "spec_columns_type": (
                "list[dict] ({name, role, ...}) in task['spec']['columns'] and model_def.predict(..., spec)"
            ),
            "predict_manifest_note": (
                "model_def.predict(weights_path, arrays, manifest, spec) receives the artifact manifest "
                "(no 'tasks' key), NOT <data-dir>/manifest.json"
            ),
            "future_rank_note": (
                "task_XXX.npz['fit_future'] is 3D (rows, max_h, C_fut); "
                "model_def.predict() arrays['future'] is 2D (max_h, C_fut)"
            ),
            "segment_id_note": "When has_segment_id=true, never build lags or t+h labels across segment_id boundaries",
        },
        "tasks": task_rows,
    }


def _write_train_prefix_schema_preview(ev_dir: Path, benches: Sequence[Bench]) -> Path | None:
    """Write read-only ``evidence/train_prefix_schema.json`` derived strictly from ``calibration_fit_prefix``."""

    real_benches = [b for b in benches if isinstance(b, Bench)]
    if not real_benches:
        return None
    ev_dir.mkdir(parents=True, exist_ok=True)
    payload = _build_train_prefix_schema_preview(real_benches)
    out_path = ev_dir / "train_prefix_schema.json"
    if out_path.exists():
        with contextlib.suppress(OSError):
            os.chmod(out_path, 0o644)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with contextlib.suppress(OSError):
        os.chmod(out_path, 0o444)
    return out_path


def _summarize_eval_diagnostics(eval_result: Mapping[str, Any]) -> tuple[dict[str, dict[str, Any]], str]:
    """Extract compact per-task failure diagnostics and a concise ``eval_error`` summary string."""

    compact: dict[str, dict[str, Any]] = {}
    raw_td = eval_result.get("task_diagnostics")
    if isinstance(raw_td, Mapping):
        for tid in sorted(raw_td)[:6]:
            info = raw_td[tid]
            if isinstance(info, Mapping):
                errs = info.get("errors")
                err_txt = ""
                if isinstance(errs, (list, tuple)) and errs:
                    err_txt = str(errs[0])
                elif errs:
                    err_txt = str(errs)
                elif info.get("stderr_tail"):
                    err_txt = str(info["stderr_tail"]).strip().splitlines()[-1]
                entry: dict[str, Any] = {"status": str(info.get("status") or "error")}
                cov = finite_float(info.get("coverage"))
                if cov is not None:
                    entry["coverage"] = round(cov, 4)
                if err_txt:
                    entry["error"] = " ".join(err_txt.split())[:240]
                compact[str(tid)] = entry
            elif info is not None:
                compact[str(tid)] = {"status": "error", "error": " ".join(str(info).split())[:240]}
    raw_err = str(eval_result.get("error") or eval_result.get("problem") or "").strip()
    if raw_err:
        err_type = str(eval_result.get("error_type") or "").strip()
        prefix = f"{err_type}: " if err_type and not raw_err.startswith(f"{err_type}:") else ""
        eval_error = " ".join(f"{prefix}{raw_err}".split())[:500]
    elif compact:
        parts = []
        for tid, info in list(compact.items())[:3]:
            cov_s = f", cov={float(info['coverage']):.0%}" if isinstance(info.get("coverage"), (int, float)) else ""
            err_s = f": {info['error']}" if info.get("error") else ""
            parts.append(f"{tid}({info.get('status', 'error')}{cov_s}){err_s}")
        eval_error = "; ".join(parts)[:500]
    else:
        eval_error = ""
    return compact, eval_error


def _resolve_variant_template(source: Path) -> Path:
    """Return ``source`` or unwrap nested ``source / 'template'`` when ``cp -r`` nested ``template/``."""

    if not source.is_symlink() and source.is_dir() and not (source / "predictor.py").is_file():
        nested = source / "template"
        if (
            not nested.is_symlink()
            and nested.is_dir()
            and (nested / "predictor.py").is_file()
            and not (nested / "predictor.py").is_symlink()
        ):
            return nested
    return source


def _smoke_reports_have_gate_failure(reports: Mapping[str, Any] | None) -> bool:
    """True when any task smoke report explicitly failed counterfactual probe or diagnostic gates."""

    if not isinstance(reports, Mapping):
        return False
    for rep in reports.values():
        if not isinstance(rep, Mapping):
            continue
        pr = rep.get("probes")
        if isinstance(pr, Mapping) and (
            pr.get("probe_passed") is False
            or pr.get("passed") is False
            or str(pr.get("probe_status") or "").strip().lower() == "error"
        ):
            return True
        dg = rep.get("diagnostics")
        if isinstance(dg, Mapping) and dg.get("passed") is False:
            return True
    return False


def _smoke_reports_have_diag_or_probe_error(reports: Mapping[str, Any] | None) -> bool:
    """True when any task report has a hard diagnostic failure or probe execution error."""

    if not isinstance(reports, Mapping):
        return False
    for rep in reports.values():
        if not isinstance(rep, Mapping):
            continue
        pr = rep.get("probes")
        if isinstance(pr, Mapping) and str(pr.get("probe_status") or "").strip().lower() == "error":
            return True
        dg = rep.get("diagnostics")
        if isinstance(dg, Mapping) and dg.get("passed") is False:
            return True
    return False


def _is_disqualified_frontier_candidate(cand_rec: Mapping[str, Any]) -> bool:
    """True when an archived or relay-stage candidate failed hard probe/diagnostic gates or regressed on
    hidden/relay comparison, so its local smoke score must not become a hard-blocking frontier floor."""

    status = str(cand_rec.get("status") or "").strip().lower()
    if status in ("invalid", "rejected", "duplicate", "failed", "pruned"):
        return True
    if cand_rec.get("rejected") is True or cand_rec.get("tail_loss_rejected") is True:
        return True
    if cand_rec.get("probe_passed") is False or cand_rec.get("diag_passed") is False:
        return True
    raw_reason = str(cand_rec.get("reason") or "").strip().lower()
    if any(tok in raw_reason for tok in ("probe", "diagnostic", "tail_loss", "rejected", "invalid")):
        return True
    mean_delta = finite_float(cand_rec.get("mean_delta"))
    if mean_delta is not None and mean_delta < 0.0:
        return True
    if not cand_rec.get("adopted"):
        top_delta = finite_float(cand_rec.get("delta"))
        if top_delta is not None and top_delta < 0.0:
            return True
    sm = cand_rec.get("smoke")
    if isinstance(sm, Mapping):
        sm_probe_gate = sm.get("probe_gate")
        sm_probe_gate_passed = (
            sm_probe_gate.get("passed") if isinstance(sm_probe_gate, Mapping) else None
        )
        if sm_probe_gate_passed is False:
            return True
        if sm_probe_gate_passed is None:
            sm_probes = sm.get("probes")
            if isinstance(sm_probes, Mapping) and (
                sm_probes.get("passed") is False or sm_probes.get("probe_passed") is False
            ):
                return True
        sm_diags = sm.get("diagnostics")
        if isinstance(sm_diags, Mapping) and sm_diags.get("passed") is False:
            return True
        if sm_probe_gate_passed is True:
            if _smoke_reports_have_diag_or_probe_error(sm.get("tasks")):
                return True
        elif _smoke_reports_have_gate_failure(sm.get("tasks")):
            return True
    dec = cand_rec.get("decision")
    if isinstance(dec, Mapping):
        dec_probes = dec.get("probes")
        if isinstance(dec_probes, Mapping) and dec_probes.get("passed") is False:
            return True
        dec_diags = dec.get("diagnostics")
        if isinstance(dec_diags, Mapping) and dec_diags.get("passed") is False:
            return True
        reason = str(dec.get("reason") or "").strip().lower()
        if any(tok in reason for tok in ("probe", "diagnostic")):
            return True
        if not dec.get("adopted"):
            delta = finite_float(dec.get("delta"))
            if delta is not None and delta < 0.0:
                return True
    return False


def _collect_disqualified_frontier_digests(view: Mapping[str, Any]) -> set[str]:
    """Collect digests of all candidates (round final, relay stage, or failed bootstrap) disqualified from
    acting as a hard-blocking local frontier floor."""

    disqualified: set[str] = set()
    if not isinstance(view, Mapping):
        return disqualified
    for bstep in view.get("bootstrap_steps") or ():
        if not isinstance(bstep, Mapping):
            continue
        for bc in bstep.get("candidates") or ():
            if not isinstance(bc, Mapping):
                continue
            b_dig = str(bc.get("digest") or "")
            if not b_dig:
                continue
            if _is_disqualified_frontier_candidate(bc):
                disqualified.add(b_dig)
    for rd in view.get("rounds") or ():
        if not isinstance(rd, Mapping):
            continue
        for cand_rec in rd.get("candidates") or ():
            if not isinstance(cand_rec, Mapping):
                continue
            c_dig = str(cand_rec.get("digest") or "")
            if c_dig and _is_disqualified_frontier_candidate(cand_rec):
                disqualified.add(c_dig)
        relay_deltas: dict[str, list[float]] = {}
        for st in rd.get("relay_stages") or ():
            if not isinstance(st, Mapping):
                continue
            for rej in st.get("rejected") or ():
                if isinstance(rej, Mapping) and rej.get("digest"):
                    disqualified.add(str(rej["digest"]))
            name_to_dig: dict[str, str] = {}
            for rc in st.get("candidates") or ():
                if not isinstance(rc, Mapping):
                    continue
                r_dig = str(rc.get("digest") or "")
                r_name = str(rc.get("name") or "")
                if r_name and r_dig:
                    name_to_dig[r_name] = r_dig
                if r_dig and _is_disqualified_frontier_candidate(rc):
                    disqualified.add(r_dig)
            for rk in st.get("ranking") or ():
                if not isinstance(rk, Mapping):
                    continue
                rk_dig = str(rk.get("digest") or name_to_dig.get(str(rk.get("name") or "")) or "")
                if not rk_dig:
                    continue
                if _is_disqualified_frontier_candidate(rk):
                    disqualified.add(rk_dig)
                md = finite_float(rk.get("mean_delta"))
                if md is not None:
                    relay_deltas.setdefault(rk_dig, []).append(md)
        for r_dig, mds in relay_deltas.items():
            if mds and (sum(mds) / len(mds)) < 0.0:
                disqualified.add(r_dig)
    return disqualified


def _select_persisted_bootstrap_frontier(
    view: Mapping[str, Any],
    explicit_frontier: Sequence[Mapping[str, Any]] = (),
    *,
    limit: int = 4,
) -> list[dict[str, Any]]:
    """Select strong bootstrap specialists (best overall + best probe + best per-group) to persist post-bootstrap."""

    pool_by_digest: dict[str, dict[str, Any]] = {}

    def _entry_score(item: Mapping[str, Any]) -> float | None:
        for key in ("det_score", "score", "mean_score", "local_score"):
            v = finite_float(item.get(key))
            if v is not None:
                return v
        return None

    def _ingest(raw: Mapping[str, Any], *, step_hint: Any = None, from_frontier: bool = False) -> None:
        if not isinstance(raw, Mapping):
            return
        dig = str(raw.get("digest") or "").strip()
        raw_lbl = str(raw.get("label") or raw.get("name") or "").strip()
        pool_key = dig or (f"label:{raw_lbl}" if (from_frontier and raw_lbl) else "")
        if not pool_key:
            return
        status = str(raw.get("status") or "").strip().lower()
        if status in ("invalid", "rejected", "duplicate", "failed"):
            return
        if raw.get("diag_passed") is False:
            return
        sc = _entry_score(raw)
        if sc is None or sc <= 0.0:
            return
        entry = dict(raw)
        entry["_pool_key"] = pool_key
        if step_hint is not None and entry.get("step") is None:
            entry["step"] = step_hint
        if not str(entry.get("label") or "").strip():
            st_n = entry.get("step")
            nm = str(entry.get("name") or "").strip()
            if st_n is not None and nm:
                entry["label"] = f"b{st_n}{nm}"
            elif nm:
                entry["label"] = nm
            else:
                entry["label"] = f"boot_{dig[:8]}"
        if from_frontier:
            entry["_from_frontier"] = True
        prev = pool_by_digest.get(pool_key)
        if prev is None:
            pool_by_digest[pool_key] = entry
        else:
            # Prefer richer entry (frontier entry or one with probe_pass_rate / group_scores)
            merged = {**prev, **{k: v for k, v in entry.items() if v is not None}}
            if prev.get("_from_frontier") or entry.get("_from_frontier"):
                merged["_from_frontier"] = True
            pool_by_digest[pool_key] = merged

    for item in explicit_frontier or ():
        _ingest(item, from_frontier=True)
    if isinstance(view, Mapping):
        for item in view.get("bootstrap_frontier") or ():
            _ingest(item, from_frontier=True)
        for bstep in view.get("bootstrap_steps") or ():
            if not isinstance(bstep, Mapping):
                continue
            st_num = bstep.get("step")
            for item in bstep.get("frontier") or ():
                _ingest(item, step_hint=st_num, from_frontier=True)
            for item in bstep.get("candidates") or ():
                _ingest(item, step_hint=st_num, from_frontier=False)
            grad = bstep.get("graduated_candidate")
            if isinstance(grad, Mapping):
                _ingest(grad, step_hint=st_num, from_frontier=True)

    if not pool_by_digest:
        return []
    all_entries = list(pool_by_digest.values())
    all_entries.sort(
        key=lambda it: (
            bool(it.get("hard_gates_passed")),
            bool(it.get("probe_passed")),
            bool(it.get("_from_frontier")),
            _entry_score(it) or -1e9,
            finite_float(it.get("probe_pass_rate")) or -1.0,
        ),
        reverse=True,
    )
    chosen: list[dict[str, Any]] = []
    chosen_digests: set[str] = set()

    def _take(item: dict[str, Any] | None) -> None:
        if item is None or len(chosen) >= max(1, int(limit)):
            return
        key = str(item.get("_pool_key") or item.get("digest") or "").strip()
        if not key or key in chosen_digests:
            return
        chosen_digests.add(key)
        clean = {k: v for k, v in item.items() if not k.startswith("_")}
        chosen.append(clean)

    # 1) Best overall candidate (and top explicit frontier lead)
    _take(all_entries[0])

    # 2) Best probe specialist (high probe_pass_rate with positive score, e.g. Run #1 b3a at 83.4%/85.94%)
    probe_cands = [
        it for it in all_entries
        if (pr := finite_float(it.get("probe_pass_rate"))) is not None
        and pr >= 0.50
        and (_entry_score(it) or 0.0) > 0.05
    ]
    if probe_cands:
        best_probe = max(
            probe_cands,
            key=lambda it: (finite_float(it.get("probe_pass_rate")) or -1.0, _entry_score(it) or -1e9),
        )
        _take(best_probe)

    # 3) Best per-group specialist whenever another bootstrap candidate beat the #1 overall on a group
    top_groups = all_entries[0].get("group_scores") or all_entries[0].get("groups") or {}
    all_groups: set[str] = set()
    for it in all_entries:
        gs = it.get("group_scores") or it.get("groups")
        if isinstance(gs, Mapping):
            all_groups.update(str(k) for k in gs)
    for grp in sorted(all_groups):
        if len(chosen) >= max(1, int(limit)):
            break
        best_grp_item: dict[str, Any] | None = None
        best_grp_val: float | None = None
        for it in all_entries:
            gs = it.get("group_scores") or it.get("groups")
            if not isinstance(gs, Mapping) or grp not in gs:
                continue
            raw_v = gs[grp]
            gv = finite_float(raw_v.get("score", raw_v.get("mean")) if isinstance(raw_v, Mapping) else raw_v)
            if gv is None:
                continue
            if best_grp_val is None or gv > best_grp_val + 1e-9:
                best_grp_val = gv
                best_grp_item = it
        top_gv_raw = top_groups.get(grp) if isinstance(top_groups, Mapping) else None
        top_gv = finite_float(
            top_gv_raw.get("score", top_gv_raw.get("mean")) if isinstance(top_gv_raw, Mapping) else top_gv_raw
        )
        if best_grp_item is not None and best_grp_val is not None and (top_gv is None or best_grp_val > top_gv + 1e-4):
            _take(best_grp_item)

    # 4) Fill remaining slots from frontier / sorted entries
    for it in all_entries:
        if len(chosen) >= max(1, int(limit)):
            break
        if it.get("_from_frontier") or it.get("hard_gates_passed"):
            _take(it)
    return chosen


def _template_crash_digests(
    view: Mapping[str, Any],
    incumbent_digest: str,
    *,
    crash_threshold: float = AUTO_SEED_TPL_TASK_CRASH_THRESHOLD,
) -> set[str]:
    """Return non-incumbent digests that suffered severe per-task template-direct crashes
    (``tpl_task_delta < -0.03``)."""

    if not isinstance(view, Mapping):
        return set()
    tpl_scores: dict[tuple[str, str], float] = {}
    cand_round_inc: dict[str, str] = {}
    for rd in view.get("rounds") or ():
        if not isinstance(rd, Mapping):
            continue
        rd_inc = str(rd.get("incumbent") or "")
        for cand in rd.get("candidates") or ():
            if isinstance(cand, Mapping) and cand.get("digest") and rd_inc:
                cand_round_inc.setdefault(str(cand["digest"]), rd_inc)
        attr = rd.get("template_attribution")
        if isinstance(attr, Mapping):
            for arm in (attr.get("arms") or {}).values():
                if not isinstance(arm, Mapping):
                    continue
                h_dig = str(arm.get("harness") or "")
                if not h_dig:
                    continue
                for tid, row in (arm.get("tasks") or {}).items():
                    tpl = (row.get("template") or {}) if isinstance(row, Mapping) else {}
                    sc = finite_float(tpl.get("score")) if isinstance(tpl, Mapping) else None
                    if tpl.get("status") == "ok" and sc is not None:
                        tpl_scores[(h_dig, str(tid))] = sc
        for ep in rd.get("episodes") or ():
            if not isinstance(ep, Mapping):
                continue
            if not (ep.get("fast_track") or ep.get("scored_start")):
                continue
            if ep.get("status") != "finished":
                continue
            h_dig = str(ep.get("harness") or "")
            tid = str(ep.get("task") or "")
            sc = finite_float(ep.get("score"))
            if h_dig and tid and sc is not None:
                tpl_scores.setdefault((h_dig, tid), sc)
    if not tpl_scores:
        return set()
    seed_dig = str((view.get("seed") or {}).get("digest") or "")
    inc_by_task: dict[str, float] = {
        tid: sc for (dig, tid), sc in tpl_scores.items() if dig == incumbent_digest
    }
    by_digest: dict[str, dict[str, float]] = {}
    for (dig, tid), sc in tpl_scores.items():
        if dig == incumbent_digest:
            continue
        by_digest.setdefault(dig, {})[tid] = sc
    crashed: set[str] = set()
    for dig, task_map in by_digest.items():
        round_inc_dig = cand_round_inc.get(dig, "")
        for tid, sc in task_map.items():
            ref_sc = inc_by_task.get(tid)
            if ref_sc is None and round_inc_dig:
                ref_sc = tpl_scores.get((round_inc_dig, tid))
            if ref_sc is None and incumbent_digest == seed_dig:
                ref_sc = 0.0
            if ref_sc is not None and (sc - ref_sc) < crash_threshold - 1e-9:
                crashed.add(dig)
                break
    return crashed


def _compared(view: dict[str, Any], *, finished_only: bool = False) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """(round, candidate) for every candidate of a folded run that was compared on all training tasks."""

    return [(round_, candidate) for round_ in view["rounds"] if round_["finished"] or not finished_only
            for candidate in round_["candidates"] if candidate.get("decision")
            and not str(candidate["decision"].get("reason", "")).startswith("missing_tasks")]


def _relay_compared_map(views: Sequence[dict[str, Any]], *, current: str) -> dict[str, dict[str, Any]]:
    """Synthesize decision-compatible records for positive intra-generation relay candidates not promoted to final.

    Merges evidence across ALL relay stages of a generation (including ``carried_leader`` cross-batch
    evaluations and negative regressions) so a candidate that spiked on Stage 1 and regressed on Stage 2
    cannot enter later archives with an optimistic Stage-1-only delta.
    """

    found: dict[str, dict[str, Any]] = {}
    for other in views:
        rid = str(other.get("run_id") or "")
        for round_ in other.get("rounds") or ():
            if not round_.get("finished"):
                continue
            promoted = {c.get("digest") for c in (round_.get("candidates") or ()) if c.get("digest")}
            parent = str(round_.get("incumbent") or "")
            by_digest: dict[str, dict[str, Any]] = {}
            for st in round_.get("relay_stages") or ():
                if not isinstance(st, Mapping):
                    continue
                rank_rows = [r for r in (st.get("ranking") or ()) if isinstance(r, Mapping)]
                rankings_by_name = {str(r.get("name") or ""): (idx, r) for idx, r in enumerate(rank_rows)}
                rankings_by_dig: dict[str, tuple[int, Mapping[str, Any]]] = {}
                for idx, r in enumerate(rank_rows):
                    rdig = str(r.get("digest") or "")
                    if rdig and rdig not in rankings_by_dig:
                        rankings_by_dig[rdig] = (idx, r)
                consumed_ranks: set[int] = set()

                def _merge_rank(rec: dict[str, Any], rk: Mapping[str, Any]) -> None:
                    stage_tasks_added = 0
                    for td in rk.get("task_deltas") or ():
                        if not isinstance(td, Mapping) or not td.get("task"):
                            continue
                        td_val = finite_float(td.get("delta"))
                        if td_val is None:
                            continue
                        rec["task_deltas"].setdefault(str(td["task"]), []).append(td_val)
                        stage_tasks_added += 1
                    mean_d = finite_float(rk.get("mean_delta"))
                    if stage_tasks_added == 0 and mean_d is not None:
                        weight = max(1, int(rk.get("paired") or 1))
                        rec["stage_means"].append((mean_d, weight))

                for cand in st.get("candidates") or ():
                    if not isinstance(cand, Mapping):
                        continue
                    dig = str(cand.get("digest") or "")
                    if not dig or dig in promoted:
                        continue
                    cname = str(cand.get("name") or "")
                    matched = rankings_by_name.get(cname) or rankings_by_dig.get(dig)
                    rec = by_digest.get(dig)
                    if rec is None:
                        rec = {
                            "cand": dict(cand),
                            "has_origin": not bool(cand.get("carried_leader")),
                            "task_deltas": {},
                            "stage_means": [],
                        }
                        by_digest[dig] = rec
                    elif not rec["has_origin"] and not cand.get("carried_leader"):
                        rec["cand"] = dict(cand)
                        rec["has_origin"] = True
                    if matched is not None:
                        r_idx, rk = matched
                        if r_idx not in consumed_ranks:
                            consumed_ranks.add(r_idx)
                            _merge_rank(rec, rk)
                for r_idx, rk in enumerate(rank_rows):
                    if r_idx in consumed_ranks:
                        continue
                    rdig = str(rk.get("digest") or "")
                    if rdig and rdig in by_digest and rdig not in promoted:
                        consumed_ranks.add(r_idx)
                        _merge_rank(by_digest[rdig], rk)

            for rec in by_digest.values():
                task_map: dict[str, list[float]] = rec["task_deltas"]
                t_list = [
                    {"task": tid, "delta": sum(vals) / len(vals)}
                    for tid, vals in task_map.items()
                    if vals
                ]
                stage_means: list[tuple[float, int]] = rec["stage_means"]
                if t_list and stage_means:
                    total_w = len(t_list) + sum(w for _, w in stage_means)
                    merged_mean: float | None = (
                        sum(item["delta"] for item in t_list) + sum(m * w for m, w in stage_means)
                    ) / total_w
                elif t_list:
                    merged_mean = sum(item["delta"] for item in t_list) / len(t_list)
                elif stage_means:
                    total_w = sum(w for _, w in stage_means)
                    merged_mean = sum(m * w for m, w in stage_means) / total_w
                else:
                    merged_mean = None
                if merged_mean is None or merged_mean <= 0.0:
                    continue
                cand = {k: v for k, v in rec["cand"].items() if k != "carried_leader"}
                raw_lbl = str(cand.get("label") or f"g{round_['generation']}{cand.get('name') or ''}")
                label = raw_lbl if rid == current else f"{rid.partition(':')[2][:6]}-{raw_lbl}"
                found[label] = {
                    **cand,
                    "parent": parent,
                    "status": "relay_screened",
                    "decision": {
                        "adopted": False,
                        "reason": "relay_stage_screened",
                        "delta": merged_mean,
                        "tasks": t_list,
                        "horizons": {},
                        "groups": {},
                    },
                }
    return found


def _combined_by_label(
    view: dict[str, Any], prior: Sequence[dict[str, Any]] = ()
) -> dict[str, dict[str, Any]]:
    cur_id = str(view.get("run_id") or "")
    by_label = _relay_compared_map((*prior, view), current=cur_id)
    for other in (*prior, view):
        other_id = str(other.get("run_id") or "")
        for round_, cand in _compared(other):
            lbl = version_label(other_id, round_["generation"], cand["name"], current=cur_id)
            by_label[lbl] = cand
    return by_label


def archive_versions(view: dict[str, Any], incumbent: Harness,
                     prior: Sequence[dict[str, Any]] = ()) -> dict[str, Harness]:
    """Earlier versions a candidate may start from, keyed by label: every stored candidate this run compared
    (``g2b``, newest first), positive relay-screened stepping stones of this run, then those of ``prior`` runs on
    the same training tasks (``35ad33-g1b``: first the ones compared with this run's incumbent, by their gain),
    then the seed. The incumbent is left out (``work/incumbent`` holds it), and so is any version already listed."""

    found: dict[str, Harness] = {}
    need_seed_slot = bool((view.get("seed") or {}).get("digest") and view["seed"]["digest"] != incumbent.digest)
    cap_before_seed = ARCHIVE_LIMIT - 1 if need_seed_slot else ARCHIVE_LIMIT

    def add(label: str, digest: str | None) -> None:
        # a round interrupted and run again repeats its labels: the newer one, seen first, keeps the label
        if (len(found) < cap_before_seed and digest and digest != incumbent.digest and label not in found
                and all(harness.digest != digest for harness in found.values())):
            with contextlib.suppress(HarnessError):  # not in this machine's store: listed, not copied
                found[label] = resolve(digest)

    cur_id = str(view.get("run_id") or "")
    for round_, candidate in reversed(_compared(view)):
        add(version_label(cur_id, round_["generation"], candidate["name"], current=cur_id),
            candidate.get("digest"))
    own_relay = _relay_compared_map((view,), current=cur_id)
    for r_label, r_cand in sorted(
        own_relay.items(), key=lambda kv: -float((kv[1].get("decision") or {}).get("delta") or 0.0)
    ):
        add(r_label, r_cand.get("digest"))
    for bf_entry in _select_persisted_bootstrap_frontier(view):
        add(str(bf_entry.get("label") or ""), bf_entry.get("digest"))
    earlier = [(other, round_, candidate) for other in prior for round_, candidate in _compared(other)]
    earlier.sort(key=lambda item: (item[2].get("parent") != incumbent.digest, -(item[2]["decision"].get("delta") or 0)))
    for other, round_, candidate in earlier:
        add(version_label(other["run_id"], round_["generation"], candidate["name"], current=view["run_id"]),
            candidate.get("digest"))
    if view["seed"]["digest"] != incumbent.digest and len(found) < ARCHIVE_LIMIT:
        with contextlib.suppress(HarnessError):
            found["seed"] = resolve(view["seed"]["digest"])
    return found


def comparison_conditions(config: dict[str, Any]) -> tuple[Any, ...]:
    """What a run's comparisons measured besides the versions and tasks: the episodes' model (None: each harness
    its own), their time and token budget, and the submission selection policy."""

    model = config.get("model")
    if model:
        with contextlib.suppress(ValueError):
            model = providers.canonical(model)
    return (model or None, float(config.get("minutes") or 0.0), int(config.get("tokens") or 0),
            config.get("local_selection") or SINGLE_WINDOW_SELECTION)


def known_versions(view: dict[str, Any], incumbent: Harness, prior: Sequence[dict[str, Any]] = ()) -> dict[str, str]:
    """Behavior digest -> label of every version that will not run again: the seed, the incumbent, every candidate
    compared in a finished round of this run (the loop's ``State.tried``) and of the ``prior`` runs on exactly
    the same training tasks under the same conditions (``comparison_conditions``: model, budget and selection
    policy). A version compared on fewer tasks, or under other conditions, may run once here: the test on more
    tasks is a stronger one, as in staged evaluation (the Darwin Gödel Machine evaluates a promising agent on more
    tasks), a version measured with another model or budget has not been measured with this one (2026-11-18
    review: a candidate compared with 2-minute episodes of one model blocked a 20-minute test with another), and
    once compared here it is known like any other."""

    known = {view["seed"].get("behavior") or "": "起点版本"}
    conditions = comparison_conditions(view.get("config") or {})
    for other in prior:
        if not same_tasks(view, other) or comparison_conditions(other.get("config") or {}) != conditions:
            continue
        for round_, candidate in _compared(other, finished_only=True):
            if candidate.get("behavior"):
                label = version_label(other["run_id"], round_["generation"], candidate["name"], current=view["run_id"])
                known[candidate["behavior"]] = (f"以往运行 {other['run_id']} 第 {round_['generation']} 代的候选 "
                                                f"{candidate['name']}（{label}）")
    for round_, candidate in _compared(view, finished_only=True):
        if candidate.get("behavior"):
            label = version_label(view["run_id"], round_["generation"], candidate["name"], current=view["run_id"])
            known[candidate["behavior"]] = f"第 {round_['generation']} 代的候选 {candidate['name']}（{label}）"
    known.pop("", None)
    known[behavior_digest(incumbent)] = "在任版本"
    return known


def edit_lines(root: Path, base: Path) -> set[str]:
    """Lines a harness adds or changes relative to ``base``, each prefixed with its file; ``harness.toml``
    (names and summary) is left out. Empty when either tree cannot be read as a harness."""

    try:
        before = {path.as_posix() for path in content_files(base)}
        files = [path for path in content_files(root) if path.as_posix() != "harness.toml"]
    except HarnessError:
        return set()
    found = set()
    for relative in files:
        key = relative.as_posix()
        new = (root / relative).read_text(encoding="utf-8", errors="replace").splitlines()
        old = (base / relative).read_text(encoding="utf-8", errors="replace").splitlines() if key in before else []
        if new == old:
            continue
        for line in difflib.unified_diff(old, new, lineterm="", n=0):
            if line.startswith("+") and not line.startswith("+++") and line[1:].strip():
                found.add(f"{key}:{line[1:].strip()}")
    return found


def edit_overlap(first: set[str], second: set[str]) -> float:
    """Share of added or changed lines two candidates have in common (Jaccard); 0 when either has none."""

    return len(first & second) / len(first | second) if first and second else 0.0


def placeholder_proposal(name: str, summary: str, changes: Sequence[Mapping[str, Any]], base: str | None) -> str:
    """The proposal the host records for a candidate whose evolver wrote none: what it can tell without one."""

    files = "\n".join(f"- `{item['path']}`（{item.get('status', '')}，"
                      f"+{item.get('added', 0)}/-{item.get('removed', 0)}）"
                      for item in changes[:20])
    return (f"# 候选 {name}（宿主生成的占位提案：评审没有写提案）\n\n## 起点\n\n{base or '在任版本'}\n\n"
            f"## 改了什么\n\n摘要：{summary or '（没有摘要）'}\n\n{files}\n\n## 依据、预期和风险\n\n评审没有写。\n")


def patch_lines(changes: Sequence[Mapping[str, Any]]) -> set[str]:
    """``edit_lines`` of a recorded candidate, from the patches the ledger keeps of its changes."""

    found = set()
    for change in changes:
        path = str(change.get("path") or "")
        if not path or path == "harness.toml":
            continue
        for line in str(change.get("patch") or "").splitlines():
            if line.startswith("+") and not line.startswith("+++") and line[1:].strip():
                found.add(f"{path}:{line[1:].strip()}")
    return found


_LEGACY_CLUSTER_IDS = frozenset({
    "online_ema_bias",
    "horizon_scalar_reweight",
    "profile_median_swap",
    "exog_corr_rerank",
    "cell_zero_gate",
})
MECHANISM_CLUSTERS: tuple[tuple[str, str, re.Pattern[str]], ...] = tuple(
    (mid, label, pattern)
    for mid, label, _dim, pattern in MECHANISM_TAXONOMY
    if mid in _LEGACY_CLUSTER_IDS
)


def classify_mechanisms(lines: Iterable[str], summary: str = "") -> set[str]:
    """Map added patch lines (and optional summary text) onto recurring failed mechanism clusters."""

    blob = "\n".join(line.partition(":")[2] or line for line in lines)
    if summary:
        blob = f"{summary}\n{blob}"
    if not blob.strip():
        return set()
    return {cid for cid, _label, pattern in MECHANISM_CLUSTERS if pattern.search(blob)}


def saturated_mechanisms(
    failed: Sequence[Mapping[str, Any]], *, min_count: int = 2
) -> dict[str, tuple[str, list[str]]]:
    """Return ``{cluster_id: (human_label, [version_labels...])}`` for mechanisms failing >= ``min_count`` times."""

    buckets: dict[str, list[str]] = {}
    labels_map = {**MECHANISM_LABELS, **{cid: label for cid, label, _ in MECHANISM_CLUSTERS}}
    for item in failed:
        mechs = item.get("mechanisms")
        if mechs is None:
            mechs = classify_mechanisms(item.get("lines") or (), str(item.get("summary") or ""))
        for cid in mechs:
            buckets.setdefault(cid, []).append(str(item.get("label") or "?"))
    return {
        cid: (labels_map.get(cid, cid), list(dict.fromkeys(vers)))
        for cid, vers in buckets.items()
        if len(set(vers)) >= min_count
    }


def dead_ends(
    views: Sequence[dict[str, Any]],
    min_delta: float,
    *,
    current: str,
    task_groups: Mapping[str, str] | None = None,
    exclude_digests: Iterable[str] | None = None,
    artifact_family_map: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Candidates of these runs compared on all their training tasks that did not pass and gained less than
    ``min_delta``, with their added lines (``patch_lines``), classified mechanism clusters, and diagnostic
    failure metrics (``probe_pass_rate``, ``max_violation_rate``, ``min_group_local``) so targeted repairs
    can downgrade dead-end hard blocks to soft warnings.

    Excludes active stepping-stone / frontier ancestors and cold-start strong-baseline candidates whose
    local/deterministic score substantially beat a naive ``0.0`` incumbent while hidden delta stayed within
    noise, preventing the cold-start dead-end Catch-22.
    """

    protected_digests: set[str] = {str(d) for d in (exclude_digests or ()) if d}
    for view in views:
        if (view.get("run_id") or view.get("id")) != current:
            continue
        for entry in view.get("frontier") or ():
            if isinstance(entry, Mapping) and entry.get("digest"):
                protected_digests.add(str(entry["digest"]))
        for entry in view.get("bootstrap_frontier") or ():
            if isinstance(entry, Mapping) and entry.get("digest"):
                protected_digests.add(str(entry["digest"]))

    found = []
    for view in views:
        boot_scores_by_digest: dict[str, tuple[float, float | None]] = {}
        for bstep in view.get("bootstrap_steps") or ():
            if not isinstance(bstep, Mapping):
                continue
            inc_tpl_sc = finite_float(bstep.get("inc_tpl_score"))
            for bc in bstep.get("candidates") or ():
                if not isinstance(bc, Mapping) or not bc.get("digest"):
                    continue
                bsc = finite_float(bc.get("score"))
                if bsc is None:
                    bsc = finite_float(bc.get("det_score"))
                if bsc is not None:
                    boot_scores_by_digest[str(bc["digest"])] = (bsc, inc_tpl_sc)
            grad_c = bstep.get("graduated_candidate")
            if isinstance(grad_c, Mapping) and grad_c.get("digest"):
                gsc = finite_float(grad_c.get("score"))
                if gsc is None:
                    gsc = finite_float(grad_c.get("det_score"))
                if gsc is None:
                    gsc = finite_float(bstep.get("best_score"))
                if gsc is not None:
                    boot_scores_by_digest[str(grad_c["digest"])] = (gsc, inc_tpl_sc)

        for round_, candidate in _compared(view, finished_only=True):
            decision = candidate["decision"]
            delta = finite_float(decision.get("delta"))
            if decision.get("adopted") or delta is None or delta >= min_delta:
                continue
            cand_digest = str(candidate.get("digest") or "")
            if cand_digest and cand_digest in protected_digests:
                continue  # active stepping-stone / frontier ancestor must never hard-block follow-up edits
            reason = str(decision.get("reason") or "")
            if reason == "pruned_after_replicate_0":
                continue  # 1-replicate early-pruned candidate must not hard-block a mechanism as a dead end
            req_pr = finite_float(decision.get("required_probe_pass_rate"))
            cand_pr = finite_float(decision.get("probe_pass_rate"))
            probe_ok = (
                not bool(decision.get("probe_failures"))
                and (req_pr is None or cand_pr is None or cand_pr >= req_pr - 1e-9)
            )
            diag_ok = not bool(decision.get("diagnostic_violations")) and not bool(
                decision.get("diagnostic_errors")
            )
            if reason == "below_practical_delta" and delta > 0.0:
                task_verdicts = decision.get("tasks") or ()
                if (
                    task_verdicts
                    and probe_ok
                    and diag_ok
                    and all(
                        isinstance(tv, Mapping)
                        and tv.get("passed", True) is not False
                        and (td := finite_float(tv.get("delta"))) is not None
                        and td >= -PLATEAU_TASK_TOLERANCE
                        for tv in task_verdicts
                    )
                ):
                    continue  # non-regressing, probe-compliant positive micro-step is not a hard dead end
            smoke_obj = candidate.get("smoke") if isinstance(candidate.get("smoke"), Mapping) else {}
            # Cold-start strong-baseline exemption: when a candidate substantially beat a naive 0.0 seed
            # template locally/deterministically and its hidden delta vs agent episodes stayed within noise
            # (CI crosses zero or below_practical_delta/interval_crosses_zero with delta > -0.005) while
            # passing probes and diagnostics, do not lock it in as a hard dead end.
            local_cand_mean: float | None = None
            local_inc_mean: float | None = None
            if isinstance(smoke_obj.get("tasks"), Mapping):
                c_scs = [
                    sc for te in smoke_obj["tasks"].values()
                    if isinstance(te, Mapping) and (sc := finite_float(te.get("score"))) is not None
                ]
                i_scs = [
                    sc for te in smoke_obj["tasks"].values()
                    if isinstance(te, Mapping) and (sc := finite_float(te.get("incumbent_score"))) is not None
                ]
                if c_scs:
                    local_cand_mean = sum(c_scs) / len(c_scs)
                if i_scs:
                    local_inc_mean = sum(i_scs) / len(i_scs)
            if local_cand_mean is None:
                local_cand_mean = finite_float(smoke_obj.get("suite_score"))
            if local_cand_mean is None:
                local_cand_mean = finite_float(smoke_obj.get("score"))
            if local_inc_mean is None:
                local_inc_mean = finite_float(smoke_obj.get("incumbent_suite_score"))
            if local_inc_mean is None:
                local_inc_mean = finite_float(smoke_obj.get("incumbent_score"))
            if cand_digest and cand_digest in boot_scores_by_digest:
                b_sc, b_inc = boot_scores_by_digest[cand_digest]
                if local_cand_mean is None or b_sc > local_cand_mean:
                    local_cand_mean = b_sc
                if local_inc_mean is None and b_inc is not None:
                    local_inc_mean = b_inc
            interval = decision.get("interval")
            ci_lo = finite_float(interval[0]) if isinstance(interval, (list, tuple)) and len(interval) >= 2 else None
            ci_hi = finite_float(interval[1]) if isinstance(interval, (list, tuple)) and len(interval) >= 2 else None
            ci_crosses_zero = ci_lo is not None and ci_hi is not None and ci_lo <= 0.0 <= ci_hi
            if (
                local_inc_mean is not None
                and local_inc_mean <= COLD_START_NAIVE_LOCAL_SCORE + 1e-9
                and local_cand_mean is not None
                and local_cand_mean >= COLD_START_NAIVE_LOCAL_SCORE + 0.05
                and delta > -0.005
                and (ci_crosses_zero or reason in ("below_practical_delta", "interval_crosses_zero"))
                and probe_ok
                and diag_ok
            ):
                continue
            timeout_contaminated, _, _ = candidate_judge_timeout_info(round_, candidate)
            if timeout_contaminated:
                continue  # runtime/judge timeout crash must not block faster algorithmic fixes as dead ends
            if lines := patch_lines(candidate.get("changes") or ()):
                summary = str(candidate.get("summary") or "")
                families: list[str] | None = None
                if cand_digest:
                    with contextlib.suppress(HarnessError, OSError):
                        h_obj = resolve(cand_digest)
                        eff_afm = (
                            artifact_family_map
                            if artifact_family_map is not None
                            else _build_artifact_family_and_lineage(view)[0]
                        )
                        families = sorted(
                            _extract_model_families_resolved(
                                h_obj.root / "template",
                                require_used=True,
                                runtime_reports=smoke_obj if smoke_obj else None,
                                artifact_family_map=eff_afm,
                            )
                        )
                smoke_pr = finite_float((smoke_obj.get("probes") or {}).get("pass_rate")) if isinstance(
                    smoke_obj.get("probes"), Mapping
                ) else None
                dec_pr = finite_float(decision.get("probe_pass_rate"))
                old_pr = smoke_pr if smoke_pr is not None else dec_pr
                vr_candidates: list[float] = []
                if isinstance(smoke_obj.get("diagnostics"), Mapping):
                    s_vr = finite_float(smoke_obj["diagnostics"].get("max_violation_rate"))
                    if s_vr is not None:
                        vr_candidates.append(s_vr)
                if isinstance(decision.get("diagnostic_violations"), Mapping):
                    for raw_vr in decision["diagnostic_violations"].values():
                        f_vr = finite_float(raw_vr)
                        if f_vr is not None:
                            vr_candidates.append(f_vr)
                for tv in decision.get("tasks") or ():
                    if isinstance(tv, Mapping):
                        tv_vr = finite_float(tv.get("diagnostic_violation_rate"))
                        if tv_vr is not None:
                            vr_candidates.append(tv_vr)
                old_vr = max(vr_candidates) if vr_candidates else None
                old_min_group_local = finite_float(candidate.get("min_group_local"))
                if old_min_group_local is None and isinstance(smoke_obj.get("tasks"), Mapping):
                    grp_scores: dict[str, list[float]] = {}
                    for tid, t_entry in smoke_obj["tasks"].items():
                        if not isinstance(t_entry, Mapping):
                            continue
                        sc = finite_float(t_entry.get("score"))
                        if sc is None:
                            continue
                        grp = (
                            str(task_groups[tid])
                            if (task_groups and tid in task_groups)
                            else base_id(str(tid))
                        )
                        grp_scores.setdefault(grp, []).append(sc)
                    if grp_scores:
                        old_min_group_local = min(sum(vs) / len(vs) for vs in grp_scores.values() if vs)
                found.append({
                    "label": version_label(view["run_id"], round_["generation"], candidate["name"], current=current),
                    **({"digest": cand_digest} if cand_digest else {}),
                    "same_run": (view.get("run_id") or view.get("id")) == current,
                    "delta": delta,
                    "reason": str(decision.get("reason") or ""),
                    "lines": lines,
                    "summary": summary,
                    "mechanisms": sorted(classify_mechanisms(lines, summary)),
                    **({"families": families} if families is not None else {}),
                    **({"probe_pass_rate": round(old_pr, 4)} if old_pr is not None else {}),
                    **({"max_violation_rate": round(old_vr, 6)} if old_vr is not None else {}),
                    **({"min_group_local": round(old_min_group_local, 4)} if old_min_group_local is not None else {}),
                })
    return found


def _children_counts(view: dict[str, Any], prior: Sequence[dict[str, Any]] = ()) -> dict[str, int]:
    """How many compared candidates branched from each harness digest (base or parent) across runs.

    Deduplicates promoted relay candidates against their relay-stage records (matching ``clade_progress``)
    and skips uncompared proposal-rejected entries or unfinished rounds (except finished relay stages).
    """

    counts: dict[str, int] = {}
    seen_edges: set[tuple[str, str]] = set()
    uncompared_statuses = frozenset({"invalid", "unchanged", "duplicate", "rejected", "budget_capped", "local_pruned"})

    def _record(origin: Any, child: Any) -> None:
        if not origin:
            return
        o_dig = str(origin)
        c_dig = str(child or "")
        if c_dig:
            if c_dig == o_dig:
                return
            edge = (o_dig, c_dig)
            if edge in seen_edges:
                return
            seen_edges.add(edge)
        counts[o_dig] = counts.get(o_dig, 0) + 1

    for other in (*prior, view):
        for round_ in other.get("rounds") or ():
            round_unfinished = round_.get("finished") is False
            if not round_unfinished:
                for candidate in round_.get("candidates") or ():
                    if (
                        candidate.get("decision") is None
                        and candidate.get("status") in uncompared_statuses
                    ):
                        continue
                    origin = (candidate.get("base") or {}).get("digest") or candidate.get("parent")
                    _record(origin, candidate.get("digest"))
            for stage in round_.get("relay_stages") or ():
                if round_unfinished:
                    if stage.get("finished") is not True:
                        continue
                elif stage.get("finished") is False:
                    continue
                for candidate in stage.get("candidates") or ():
                    if candidate.get("carried_leader"):
                        continue
                    origin = (candidate.get("base") or {}).get("digest") or candidate.get("parent")
                    _record(origin, candidate.get("digest"))
    return counts


def bloat_warnings(staging: Path) -> list[str]:
    """Non-blocking complexity warnings against prompt bloat and excessive skill proliferation."""

    found: list[str] = []
    prompt_chars = len(_read_text(staging / "instructions.md", 200_000)) + len(
        _read_text(staging / "memory" / "lessons.md", 200_000)
    )
    if prompt_chars > PROMPT_BLOAT_CHARS:
        found.append(
            f"上下文可能过度膨胀：instructions.md 与 memory/lessons.md 合计 {prompt_chars:,} 字"
            f"（建议不超过 {PROMPT_BLOAT_CHARS:,} 字）。建议删除过时教训或合并冗余段落，避免淹没关键指令。"
        )
    skills_dir = staging / "skills"
    if skills_dir.is_dir():
        skill_dirs = [p for p in skills_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
        if len(skill_dirs) > MAX_RECOMMENDED_SKILLS:
            found.append(
                f"技能目录过多（{len(skill_dirs)} 个，建议 ≤ {MAX_RECOMMENDED_SKILLS} 个）："
                "过多技能会显著降低智能体选对技能的概率，建议参考 evidence/triage.md 合并或删除零激活技能。"
            )
    pred_path = staging / "template" / "predictor.py"
    if pred_path.is_file() and not pred_path.is_symlink():
        pred_lines = _read_text(pred_path, 400_000).splitlines()
        if len(pred_lines) > TEMPLATE_BLOAT_WARN_LINES:
            ecotk_helpers = _template_ecotk_user_helpers(staging / "template")
            found.append(
                f"模板主文件可能过度膨胀：template/predictor.py 已达 {len(pred_lines)} 行"
                f"（建议 ≤ {TEMPLATE_BLOAT_WARN_LINES} 行；"
                f"当前 template/ecotk/ 自定义辅助模块 {len(ecotk_helpers)} 个）。"
                "建议将特征工程、分工况模型族或 OOF 逻辑拆分到 template/ecotk/*.py，便于内循环快速阅读与局部迭代。"
            )
    return found


def _trailing_stagnant_rounds(view: Mapping[str, Any]) -> int:
    """Count consecutive trailing finished rounds without an adoption."""

    stagnant = 0
    for round_ in reversed(view.get("rounds") or ()):
        if not round_.get("finished"):
            continue
        if round_.get("generation", 0) == 0:
            break
        if round_.get("outcome") == "adopted" or round_.get("adopted"):
            break
        stagnant += 1
    return stagnant


_SUBMIT_NUDGE = re.compile(
    r"(submit\s*(it\s*)?now|call\s+submit|立刻提交|立即提交|马上提交|尽快提交)",
    re.IGNORECASE,
)


def hook_problems(staging: Path, runtime: Runtime | None) -> list[str]:
    """Static syntax check and counterfactual fixture contract tests for ``hooks/audit_submission.py`` and
    ``hooks/rescue.md``."""

    problems: list[str] = []
    rescue_path = staging / "hooks" / "rescue.md"
    if rescue_path.exists():
        if rescue_path.is_symlink() or not rescue_path.is_file():
            problems.append("hooks/rescue.md 必须是普通文件")
        else:
            rescue_text = _read_text(rescue_path, 32_000)
            if _FALSE_ZERO_RULE.search(rescue_text) and not any(cond in rescue_text for cond in _NO_START_GUARD):
                problems.append(
                    "hooks/rescue.md 包含与宿主规则矛盾的表述（误称未提交成绩记为 0）："
                    "当存在有效起始模板时，未通过替换条件默认沿用起始模板计分，请修正该条规则。"
                )

    hook_path = staging / "hooks" / "audit_submission.py"
    if not hook_path.exists():
        return problems
    if hook_path.is_symlink() or not hook_path.is_file():
        return [*problems, "hooks/audit_submission.py 必须是普通文件"]
    source = _read_text(hook_path, 64_000)
    try:
        tree = ast.parse(source, filename="hooks/audit_submission.py")
    except SyntaxError as error:
        return [*problems, f"hooks/audit_submission.py 语法错误（第 {error.lineno} 行）：{error.msg}"]
    has_audit = any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "audit"
        for node in tree.body
    ) or any(
        isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "audit" for t in node.targets)
        for node in tree.body
    )
    if not has_audit:
        return [*problems, "hooks/audit_submission.py 必须定义可调用函数 audit(summary, selection, files) -> list[str]"]

    # Counterfactual fixture A: healthy but below replace margin with a valid starting template.
    below_warns, err_a = run_audit_hook(
        hook_path,
        runtime,
        summary={"status": "ok", "score": 0.214, "coverage": 1.0, "cells": {"y@1": {"skill": 0.214}}},
        selection={
            "passed": False, "delta": 0.004, "effective_margin": 0.02,
            "reason": "overall_gain_below_margin", "has_valid_start": True,
            "scored_now": "start", "uq_horizons": {"1": 0.004},
        },
    )
    if err_a and not err_a.startswith("audit hook skipped:") and "sandbox" not in err_a.lower():
        return [*problems, f"hooks/audit_submission.py 沙箱冒烟测试失败：{err_a}"]
    if any(_SUBMIT_NUDGE.search(w) for w in below_warns):
        problems.append(
            "hooks/audit_submission.py 反事实契约校验失败：在未达替换门槛（passed=False, overall_gain_below_margin）"
            "且已有有效起始模板时误发催促提交告警，请先检查 selection.get('passed') 再决定是否提示提交。"
        )
    # Counterfactual fixture B: passing submission with strong positive gain.
    _, err_b = run_audit_hook(
        hook_path,
        runtime,
        summary={"status": "ok", "score": 0.25, "coverage": 1.0, "cells": {"y@1": {"skill": 0.25}}},
        selection={
            "passed": True, "delta": 0.03, "effective_margin": 0.02,
            "reason": "passed", "has_valid_start": True,
            "scored_now": "start", "uq_horizons": {"1": 0.03},
        },
    )
    if err_b and not err_b.startswith("audit hook skipped:") and "sandbox" not in err_b.lower():
        problems.append(f"hooks/audit_submission.py 沙箱冒烟测试失败：{err_b}")
    return problems


def archive_readme(
    view: dict[str, Any],
    archived: dict[str, Harness],
    prior: Sequence[dict[str, Any]] = (),
    incumbent: str = "",
    *,
    cross_generation: bool = False,
    incumbent_abs: Mapping[str, Any] | None = None,
    abs_by_digest: Mapping[str, Mapping[str, Any]] | None = None,
    families_by_digest: Mapping[str, frozenset[str]] | None = None,
    err_corr_by_digest: Mapping[str, float] | None = None,
    task_groups: Mapping[str, str] | None = None,
    clade_stats: Mapping[str, Mapping[str, Any]] | None = None,
    islands: Mapping[str, Any] | None = None,
) -> str:
    """``work/archive/README.md``: what each archived version is and how it did."""

    ours = len((view.get("suite") or {}).get("train") or [])
    fewer = "、".join(f"`{other['run_id']}`" for other in prior if not same_tasks(view, other))
    has_prior = bool(prior)
    lines = ["# 存档：以往比较过的版本", "",
             ("每个目录是一个以往版本的完整副本（只读参考）：`g2b` 这样的是本次运行的候选，`35ad33-g1b` 这样带前缀的"
              "来自其他运行（前缀是运行编号的开头），它们的训练任务都在本次之内。新候选可以从其中任何一个出发：调用 "
              "`reset_candidate(name, base)` 把 `candidates/<name>/` 重置为它的副本再修改，也可以把两个版本在不同任务上"
              "有效的部分合到一个候选里。比较对象始终是在任版本。与本次或训练任务相同的运行里比较过的版本内容相同的候选"
              "不会运行。"
              if has_prior else
              "每个目录是本次运行中以往版本的完整副本（只读参考），例如 `g2b`、`seed`。新候选可以从其中任何一个出发："
              "调用 `reset_candidate(name, base)` 把 `candidates/<name>/` 重置为它的副本再修改，也可以把两个版本在不同"
              "任务上有效的部分合到一个候选里。比较对象始终是在任版本。与本次运行里已比较过的版本内容相同的候选不会重复运行。")
             + (f"来自训练任务比本次少的运行（{fewer}）的版本只在那几个任务上比较过，"
                f"可以原样在本次的 {ours} 个训练任务上再比较一次：任务多了，以前分不清的小增益可能分得清。"
                if fewer else "")
             + "下表的增益是相对它当时的在任版本、在当时的训练任务上算的，"
             "“当时的在任”一列标出它是否就是本次的在任版本；"
             + ("本次运行的细节见 `evidence/archive.md`，其他运行见 `evidence/prior_runs.md`。"
                if has_prior else "本次运行的细节见 `evidence/archive.md`。")
             + "标 ★ 的版本在当时的全部训练任务上都好于在任版本，只是平均增益不够大或区间跨 0，没被采纳："
             "这样的改动多半是真的但很小，在它上面再加一处有效的改动，或把两个 ★ 版本的改动合在一起，"
             "最可能通过门槛（先用 `screen_templates` 在本地检验期上看叠加后是否还有效）。"
             "标 ◇ 的版本虽然总分未通过，但在最远预报时距上明显优于当时在任版本且总分未明显退化，"
             "适合抽取其长时距结构与当前版本组合。", "",
             "| 目录 | 摘要 | 当时的结果 | 好于当时在任的任务 | 当时的在任 |", "|---|---|---|---|---|"]
    by_label = _combined_by_label(view, prior)
    for label, harness in archived.items():
        candidate = by_label.get(label) or {}
        decision = candidate.get("decision") or {}
        tasks = decision.get("tasks") or []
        everywhere = bool(tasks) and not candidate.get("missing") and all((item.get("delta") or 0) > 0
                                                                          for item in tasks)
        stack = everywhere and candidate.get("status") not in ("adopted", "passed", "relay_screened")
        horizons = decision.get("horizons") or {}
        parsed_h = sorted(
            (
                (hk, float(v))
                for k, v in horizons.items()
                if (hk := _parse_horizon_key(k)) is not None
                and isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(float(v))
            ),
            key=lambda kv: _horizon_sort_key(kv[0]),
        )
        # Longest horizon per step unit (for single-unit suites this is simply the single largest horizon)
        longest_by_unit: dict[str, tuple[HorizonKey, float]] = {}
        for hk, hv in parsed_h:
            u_key = hk.rpartition(":")[0] if isinstance(hk, str) and ":" in hk else ""
            longest_by_unit[u_key] = (hk, hv)
        best_long = (
            max(longest_by_unit.values(), key=lambda kv: (kv[1], _horizon_sort_key(kv[0])))
            if longest_by_unit
            else None
        )
        long_stone = (not stack and candidate.get("status") not in ("adopted", "passed")
                      and best_long is not None and best_long[1] >= 0.005
                      and isinstance(decision.get("delta"), (int, float)) and decision["delta"] > -0.01)
        badge = "★ " if stack else "◇ " if long_stone else ""
        h_note = f"（h={best_long[0]} {best_long[1]:+.4f}）" if (long_stone and best_long is not None) else ""
        result = ((badge + f"Δ {decision['delta']:+.4f}，{decision.get('reason')}{h_note}"
                  + ("（采纳）" if candidate.get("status") == "adopted" else ""))
                  if isinstance(decision.get("delta"), (int, float)) else "起点版本" if label == "seed" else "–")
        better = f"{sum(1 for item in tasks if (item.get('delta') or 0) > 0)}/{len(tasks)}" if tasks else "–"
        parent = str(candidate.get("parent") or "")
        against = "–" if not parent else "本次的在任版本" if parent == incumbent else f"`{parent[:12]}`"
        summary = " ".join((harness.summary or "").split())[:200].replace("|", "/")
        lines.append(f"| `{label}/`（`{harness.digest[:12]}`） | {summary} | {result} | {better} | {against} |")
    pareto_md = render_pareto_section(
        by_label,
        {label: h.digest for label, h in archived.items()},
        children_counts=_children_counts(view, prior),
        parent=incumbent or None,
        cross_generation=cross_generation,
        incumbent_abs=incumbent_abs,
        abs_by_digest=abs_by_digest,
        families_by_digest=families_by_digest,
        err_corr_by_digest=err_corr_by_digest,
        task_groups=task_groups,
        clade_stats=clade_stats,
        islands=islands,
    )
    return "\n".join(lines) + "\n" + pareto_md


def _forecast_digest(evaluation: Any) -> str | None:
    """Canonical rounded forecast fingerprint on a local check so silent no-op edits are caught."""

    predicted = getattr(evaluation, "predicted", None)
    if predicted is None:
        return None
    arr = np.round(np.array(predicted, dtype="<f8", copy=True, order="C"), 8)
    arr[np.isnan(arr)] = np.nan
    arr[arr == 0] = 0.0
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _template_signature(
    reports: Mapping[str, Mapping[str, Any]] | None,
    task_ids: Sequence[str],
) -> tuple[str, ...] | None:
    if not reports or not task_ids:
        return None
    digests: list[str] = []
    for tid in task_ids:
        item = reports.get(tid) or {}
        fd = item.get("forecast_digest")
        if item.get("status") != "ok" or not isinstance(fd, str) or not fd:
            return None
        digests.append(fd)
    return tuple(digests)


def _verified_runtime_speedup(
    reports: Mapping[str, Mapping[str, Any]] | None,
    reference: Mapping[str, Mapping[str, Any]] | None,
    task_ids: Sequence[str],
) -> tuple[bool, float, float, float, float, float]:
    """Return ``(ok, ratio, ref_total, cand_total, ref_max, cand_max)`` for a bit-identical speedup refactor.

    Exempts a pure-template refactor whose local predictions match a slow reference template bit-for-bit only when
    the reference was genuinely slow and the candidate unambiguously cuts both total and worst-task runtime.
    """

    if not reports or not reference or not task_ids:
        return (False, 1.0, 0.0, 0.0, 0.0, 0.0)
    ref_secs: list[float] = []
    cand_secs: list[float] = []
    for tid in task_ids:
        c_item = reports.get(tid) or {}
        r_item = reference.get(tid) or {}
        if c_item.get("status") != "ok" or r_item.get("status") != "ok":
            return (False, 1.0, 0.0, 0.0, 0.0, 0.0)
        c_sec = c_item.get("seconds")
        r_sec = r_item.get("seconds")
        if (
            not isinstance(c_sec, (int, float))
            or not isinstance(r_sec, (int, float))
            or not math.isfinite(float(c_sec))
            or not math.isfinite(float(r_sec))
            or float(c_sec) <= 0.0
            or float(r_sec) <= 0.0
        ):
            return (False, 1.0, 0.0, 0.0, 0.0, 0.0)
        cand_secs.append(float(c_sec))
        ref_secs.append(float(r_sec))
    ref_total = sum(ref_secs)
    cand_total = sum(cand_secs)
    ref_max = max(ref_secs)
    cand_max = max(cand_secs)
    ratio = ref_total / max(cand_total, 1e-6)
    slow_ref = ref_max >= SPEEDUP_REF_MIN_MAX_SECONDS or ref_total >= SPEEDUP_REF_MIN_TOTAL_SECONDS
    saved_enough = (
        (ref_total - cand_total) >= SPEEDUP_MIN_TOTAL_SAVED_SECONDS
        or (ref_max - cand_max) >= SPEEDUP_MIN_MAX_SAVED_SECONDS
    )
    worst_improved = cand_max <= ref_max * SPEEDUP_MAX_WORST_RATIO
    ok = bool(slow_ref and ratio >= SPEEDUP_MIN_RATIO and saved_enough and worst_improved)
    return (ok, ratio, ref_total, cand_total, ref_max, cand_max)


_PLACEHOLDER_MARKER = "（宿主生成的占位提案：评审没有写提案）"


def _proposal_body_text(proposal: str) -> str:
    """Proposal body without its optional frontmatter block (so an untouched template stays < PROPOSAL_MIN)."""

    return strip_hypothesis_frontmatter(proposal)


def _variant_diff_meta(incumbent_template: Path | None, variant_dir: Path, tpl_digest: str | None) -> dict[str, Any]:
    """Fast, bounded diff summary of a screened template variant against ``incumbent/template``."""

    if incumbent_template is None or not incumbent_template.is_dir() or not variant_dir.is_dir():
        return {"template_digest": tpl_digest or ""}
    changes: list[dict[str, Any]] = []
    added_total = 0
    removed_total = 0
    seen_rel: set[str] = set()
    for base_dir in (variant_dir, incumbent_template):
        if len(changes) >= 8:
            break
        for py_path in sorted(base_dir.rglob("*.py")):
            if py_path.is_symlink() or not py_path.is_file():
                continue
            rel = py_path.relative_to(base_dir).as_posix()
            if rel in seen_rel or "__pycache__" in rel:
                continue
            seen_rel.add(rel)
            old_p = incumbent_template / rel
            new_p = variant_dir / rel
            old_lines = _read_text(old_p, 80_000).splitlines() if old_p.is_file() else []
            new_lines = _read_text(new_p, 80_000).splitlines() if new_p.is_file() else []
            if old_lines == new_lines:
                continue
            patch_lines_list = list(difflib.unified_diff(old_lines, new_lines, lineterm="", n=1))
            added = sum(1 for ln in patch_lines_list if ln.startswith("+") and not ln.startswith("+++"))
            removed = sum(1 for ln in patch_lines_list if ln.startswith("-") and not ln.startswith("---"))
            added_total += added
            removed_total += removed
            changes.append({
                "path": f"template/{rel}",
                "status": "added" if not old_lines else "removed" if not new_lines else "modified",
                "added": added,
                "removed": removed,
                "patch": "\n".join(patch_lines_list)[:8_000],
            })
            if len(changes) >= 8:
                break
    profile = extract_change_profile(changes)
    return {
        "template_digest": tpl_digest or "",
        "mechanisms": profile["mechanism_tags"],
        "changed_symbols": profile["changed_symbols"],
        "added": added_total,
        "removed": removed_total,
    }


def _synthesize_summary(
    proposal: str,
    changes: Sequence[Mapping[str, Any]],
    *,
    forbidden: Sequence[str] = (),
    ref_summaries: Iterable[str] = (),
) -> str:
    """Synthesize a concise harness summary when the evolver forgot to update harness.toml summary."""

    forb_lower = tuple(term.lower() for term in forbidden if term)
    stale_set = {s.strip() for s in ref_summaries if s and s.strip()}

    def _usable(text: str) -> bool:
        if not text or text in stale_set:
            return False
        low = text.lower()
        return not any(term in low for term in forb_lower)

    raw_proposal = proposal or ""
    if _PLACEHOLDER_MARKER not in raw_proposal:
        lines = [line.strip() for line in _proposal_body_text(raw_proposal).splitlines()]
        in_what = False
        for line in lines:
            if line.startswith("## "):
                in_what = "改了什么" in line
                continue
            if not in_what or not line or line.startswith("#"):
                continue
            cleaned = re.sub(r"^[-*0-9.)\s]+", "", line).strip()
            if cleaned.startswith("摘要："):
                cleaned = cleaned.removeprefix("摘要：").strip()
            if len(cleaned) >= 12 and "没有摘要" not in cleaned and "评审没有写" not in cleaned and _usable(cleaned):
                return cleaned[:240]
        for line in lines:
            if not line or line.startswith("#"):
                continue
            cleaned = re.sub(r"^[-*0-9.)\s]+", "", line).strip()
            if cleaned.startswith("摘要："):
                cleaned = cleaned.removeprefix("摘要：").strip()
            if len(cleaned) >= 16 and "评审没有写" not in cleaned and _usable(cleaned):
                return cleaned[:240]
    paths = [
        str(item.get("path") or "")
        for item in changes
        if item.get("path") and item.get("path") != "harness.toml"
    ]
    if paths:
        shown = "、".join(paths[:4]) + (" 等" if len(paths) > 4 else "")
        return f"自动更新摘要：修改 {shown}"[:240]
    return ""


_STALE_SUMMARY_WARN = (
    "harness.toml 的 summary 仍与起点版本相同，未反映本候选的实际改动；"
    "请更新 summary（会话结束仍未更新时，宿主将按提案自动生成摘要）。"
)


def _remove_path(target: Path) -> None:
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.exists():
        shutil.rmtree(target)


def _transplant_template(
    incumbent: Harness,
    source: Harness,
    target: Path,
    *,
    preserve_incumbent_backtest: bool = False,
) -> bool:
    """Fork ``incumbent`` into ``target``, replacing only ``template/`` with ``source``'s template while keeping
    ``incumbent``'s ``ecotk/backtest.py`` when ``preserve_incumbent_backtest`` is True or when ``source`` lacks
    causal ``local_fit_end``."""

    src_template = source.root / "template"
    if src_template.is_symlink() or not src_template.is_dir():
        raise HarnessError(f"{source.name} has no template/ directory")
    fork(incumbent, target)
    upgraded_backtest = False
    shutil.rmtree(target / "template", ignore_errors=True)
    copy_tree(src_template, target / "template")
    inc_bt = incumbent.root / "template" / "ecotk" / "backtest.py"
    src_bt = target / "template" / "ecotk" / "backtest.py"
    if inc_bt.is_file() and (src_bt.is_file() or preserve_incumbent_backtest):
        inc_bt_text = _read_text(inc_bt, 120_000)
        src_bt_text = _read_text(src_bt, 120_000) if src_bt.is_file() else ""
        if (preserve_incumbent_backtest and (not src_bt.is_file() or inc_bt_text != src_bt_text)) or (
            "local_fit_end" in inc_bt_text and "local_fit_end" not in src_bt_text
        ):
            created_ecotk = not src_bt.parent.exists()
            src_bt.parent.mkdir(parents=True, exist_ok=True)
            if created_ecotk:
                inc_init = incumbent.root / "template" / "ecotk" / "__init__.py"
                if inc_init.is_file():
                    shutil.copyfile(inc_init, src_bt.parent / "__init__.py")
            shutil.copyfile(inc_bt, src_bt)
            upgraded_backtest = True
    return upgraded_backtest


_ROLE_BUCKETS: tuple[str, ...] = ("action", "environment", "state", "other")


def _canonical_role_bucket(role: Any) -> str:
    """Map an arbitrary column role string into a canonical domain-agnostic bucket via ``canonical_role``."""

    canon = canonical_role(str(role) if role is not None else None)
    if canon == "forecast":
        return "environment"
    return canon if canon in _ROLE_BUCKETS else "other"


def _task_column_roles(spec: Mapping[str, Any]) -> dict[str, str]:
    roles: dict[str, str] = {}
    for entry in spec.get("columns") or ():
        if isinstance(entry, Mapping) and entry.get("name"):
            roles[str(entry["name"])] = str(entry.get("role") or "")
    return roles


def _task_future_roles(spec: Mapping[str, Any]) -> dict[str, str]:
    roles = _task_column_roles(spec)
    for entry in spec.get("known_future_specs") or ():
        if isinstance(entry, Mapping) and entry.get("name"):
            roles[str(entry["name"])] = str(entry.get("role") or "")
    return roles


def _fit_task_exog_stats(
    cols: Sequence[str],
    vals: np.ndarray,
    target_set: set[str] | frozenset[str],
    col_roles: Mapping[str, str],
) -> tuple[dict[str, list[tuple[int, float, float]]], dict[str, tuple[int, float, float]]]:
    """Per-task causal fit statistics for exogenous columns grouped by canonical role bucket."""

    buckets: dict[str, list[tuple[int, float, float]]] = {b: [] for b in _ROLE_BUCKETS}
    col_stats: dict[str, tuple[int, float, float]] = {}
    if vals.ndim != 2 or vals.shape[0] == 0:
        return buckets, col_stats
    for ci, col in enumerate(cols):
        if col in target_set or ci >= vals.shape[1]:
            continue
        bucket = _canonical_role_bucket(col_roles.get(col, ""))
        arr = vals[:, ci]
        fin = arr[np.isfinite(arr)]
        if fin.size == 0:
            if bucket == "action":
                buckets[bucket].append((ci, 0.0, 0.0))
                col_stats[col] = (ci, 0.0, 0.0)
            continue
        med_v = float(np.median(fin))
        std_v = float(np.std(fin))
        if not math.isfinite(std_v) or std_v <= 1e-8:
            if bucket == "action":
                buckets[bucket].append((ci, med_v, 0.0))
                col_stats[col] = (ci, med_v, 0.0)
            continue
        buckets[bucket].append((ci, med_v, std_v))
        col_stats[col] = (ci, med_v, std_v)
    return buckets, col_stats


def _role_exog_vector(
    vals: np.ndarray,
    idx: int,
    buckets: Mapping[str, Sequence[tuple[int, float, float]]],
    *,
    segment_id: np.ndarray | None = None,
) -> np.ndarray:
    """Fixed-width (16,) domain-agnostic exogenous role summary at ``idx``: [mean(z), std(z), mean(dz), max|dz|] x 4."""

    same_prev = idx > 0 and (
        segment_id is None
        or (
            segment_id.shape[0] == vals.shape[0]
            and int(segment_id[idx]) >= 0
            and int(segment_id[idx - 1]) == int(segment_id[idx])
        )
    )
    prev = (idx - 1) if same_prev else idx
    out = np.zeros(len(_ROLE_BUCKETS) * 4, dtype=np.float64)
    for bi, b in enumerate(_ROLE_BUCKETS):
        entries = buckets.get(b) or ()
        if not entries:
            continue
        zs: list[float] = []
        dzs: list[float] = []
        for ci, med_v, std_v in entries:
            if not math.isfinite(std_v) or std_v <= 1e-8:
                continue
            c0 = float(vals[idx, ci])
            if not math.isfinite(c0):
                continue
            z = max(-10.0, min(10.0, (c0 - med_v) / std_v))
            zs.append(z)
            c1 = float(vals[prev, ci])
            dz = max(-10.0, min(10.0, (c0 - c1) / std_v)) if math.isfinite(c1) else 0.0
            dzs.append(dz)
        if zs:
            base = bi * 4
            out[base] = float(np.mean(zs))
            out[base + 1] = float(np.std(zs)) if len(zs) >= 2 else 0.0
            out[base + 2] = float(np.mean(dzs)) if dzs else 0.0
            out[base + 3] = float(max(abs(v) for v in dzs)) if dzs else 0.0
    return out


def _role_exog_series(
    vals: np.ndarray,
    buckets: Mapping[str, Sequence[tuple[int, float, float]]],
) -> np.ndarray:
    """Fixed-width ``(T, 4)`` standardized exogenous role-mean time series for sequence models."""

    t_len = vals.shape[0]
    out = np.zeros((t_len, len(_ROLE_BUCKETS)), dtype=np.float64)
    for bi, b in enumerate(_ROLE_BUCKETS):
        entries = buckets.get(b) or ()
        if not entries:
            continue
        acc = np.zeros(t_len, dtype=np.float64)
        cnt = np.zeros(t_len, dtype=np.float64)
        for ci, med_v, std_v in entries:
            if not math.isfinite(std_v) or std_v <= 1e-8:
                continue
            col = vals[:, ci]
            fin = np.isfinite(col)
            if np.any(fin):
                z = np.clip((np.where(fin, col, med_v) - med_v) / std_v, -10.0, 10.0)
                acc += np.where(fin, z, 0.0)
                cnt += fin.astype(np.float64)
        ok = cnt > 0
        out[ok, bi] = acc[ok] / cnt[ok]
    return out


def _fit_task_future_stats(
    fcols: Sequence[str],
    fit_future: np.ndarray | None,
    future_roles: Mapping[str, str],
    pairings: Mapping[str, str],
    past_col_stats: Mapping[str, tuple[int, float, float]],
) -> dict[str, list[tuple[int, int | None, float, float]]]:
    """Per-task causal fit statistics for known-future columns grouped by canonical role bucket.

    Action columns preserve declaration order via zero-std placeholders when constant/inactive on the fit
    prefix so dedicated action slot indices never shift between prefix training and full-history inference.
    """

    buckets: dict[str, list[tuple[int, int | None, float, float]]] = {b: [] for b in _ROLE_BUCKETS}
    if not fcols or fit_future is None:
        return buckets
    arr = np.asarray(fit_future, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] == 0:
        return buckets
    for fci, fcol in enumerate(fcols):
        if fci >= arr.shape[2]:
            continue
        bucket = _canonical_role_bucket(future_roles.get(fcol, ""))
        past_name = pairings.get(fcol, fcol)
        p_stat = past_col_stats.get(past_name)
        if p_stat is not None and math.isfinite(p_stat[2]) and p_stat[2] > 1e-8:
            past_ci, med_v, std_v = p_stat
            buckets[bucket].append((fci, past_ci, med_v, std_v))
            continue
        past_ci_opt = p_stat[0] if p_stat is not None else None
        sl = arr[:, :, fci]
        fin = sl[np.isfinite(sl)]
        if fin.size == 0:
            if bucket == "action":
                med_p = p_stat[1] if p_stat is not None else 0.0
                buckets[bucket].append((fci, past_ci_opt, med_p, 0.0))
            continue
        med_v = float(np.median(fin))
        std_v = float(np.std(fin))
        if not math.isfinite(std_v) or std_v <= 1e-8:
            if bucket == "action":
                buckets[bucket].append((fci, past_ci_opt, med_v, 0.0))
            continue
        buckets[bucket].append((fci, past_ci_opt, med_v, std_v))
    return buckets


_ROLE_FUTURE_SLOT_CAPS: dict[str, int] = {
    "action": 8,
    "environment": 12,
    "state": 4,
    "other": 4,
}


def _role_future_slot_groups(
    future_buckets: Mapping[str, Sequence[tuple[int, int | None, float, float]]],
    *,
    action_slots: int | None = None,
    role_slots: Mapping[str, int] | None = None,
    role_buckets: Sequence[str] = _ROLE_BUCKETS,
) -> tuple[int, list[Sequence[tuple[int, int | None, float, float]]]]:
    """Build unpooled per-role known-future slots (preventing multi-column opposite-sign cancellation)."""

    action_entries = list(future_buckets.get("action") or ())
    if role_slots is not None:
        raw_act = role_slots.get("action", action_slots)
        cap_act = _ROLE_FUTURE_SLOT_CAPS.get("action", MAX_ACTION_FUTURE_SLOTS)
        eff_action_slots = max(1, min(cap_act, int(raw_act if raw_act is not None else max(1, len(action_entries)))))
    elif action_slots is None:
        eff_action_slots = max(1, min(MAX_ACTION_FUTURE_SLOTS, len(action_entries)))
    else:
        eff_action_slots = max(1, min(MAX_ACTION_FUTURE_SLOTS, int(action_slots)))

    def _split_entries(
        entries: Sequence[tuple[int, int | None, float, float]], n_slots: int
    ) -> list[Sequence[tuple[int, int | None, float, float]]]:
        items = list(entries)
        if n_slots <= 1:
            return [items]
        if len(items) <= n_slots:
            out_g: list[Sequence[tuple[int, int | None, float, float]]] = [(entry,) for entry in items]
            while len(out_g) < n_slots:
                out_g.append(())
            return out_g
        out_g = [(entry,) for entry in items[: n_slots - 1]]
        out_g.append(tuple(items[n_slots - 1 :]))
        return out_g

    groups: list[Sequence[tuple[int, int | None, float, float]]] = _split_entries(action_entries, eff_action_slots)
    for b in role_buckets[1:]:
        b_entries = future_buckets.get(b) or ()
        if role_slots is not None:
            b_cap = _ROLE_FUTURE_SLOT_CAPS.get(str(b), 4)
            b_slots = max(1, min(b_cap, int(role_slots.get(str(b), 1))))
            groups.extend(_split_entries(b_entries, b_slots))
        else:
            groups.append(b_entries)
    return eff_action_slots, groups


def _role_future_vector(
    vals: np.ndarray,
    idx: int,
    horizon: int,
    fit_future: np.ndarray | None,
    future_buckets: Mapping[str, Sequence[tuple[int, int | None, float, float]]],
    *,
    action_slots: int = 1,
    role_slots: Mapping[str, int] | None = None,
) -> np.ndarray:
    """Fixed-width aligned known-future summary: [mean(fz), mean(fdz), mean(path_dz)] per role slot.

    Uses dedicated per-role slots when ``role_slots`` is supplied (preventing multi-column environment
    or action opposite-sign averaging) while keeping default ``action_slots=1`` 100% backward compatible.
    """

    _eff_action_slots, groups = _role_future_slot_groups(
        future_buckets, action_slots=action_slots, role_slots=role_slots
    )
    out = np.zeros(len(groups) * 3, dtype=np.float64)
    if (
        fit_future is None
        or fit_future.ndim != 3
        or idx < 0
        or idx >= fit_future.shape[0]
        or horizon < 1
        or horizon > fit_future.shape[1]
    ):
        return out
    for slot_idx, entries in enumerate(groups):
        if not entries:
            continue
        fzs: list[float] = []
        fdzs: list[float] = []
        pdzs: list[float] = []
        for fci, past_ci, med_v, std_v in entries:
            if fci >= fit_future.shape[2] or not math.isfinite(std_v) or std_v <= 1e-8:
                continue
            fv = float(fit_future[idx, horizon - 1, fci])
            if not math.isfinite(fv):
                continue
            fz = max(-10.0, min(10.0, (fv - med_v) / std_v))
            pv: float | None = None
            if past_ci is not None and past_ci < vals.shape[1]:
                raw_pv = float(vals[idx, past_ci])
                if math.isfinite(raw_pv):
                    pv = raw_pv
            if pv is not None:
                fdz = max(-10.0, min(10.0, (fv - pv) / std_v))
            elif horizon > 1 and math.isfinite(float(fit_future[idx, 0, fci])):
                fdz = max(-10.0, min(10.0, (fv - float(fit_future[idx, 0, fci])) / std_v))
            else:
                fdz = fz
            path_sl = fit_future[idx, :horizon, fci]
            fin_p = path_sl[np.isfinite(path_sl)]
            p_mean = float(np.mean(fin_p)) if fin_p.size else fv
            ref = pv if pv is not None else med_v
            pdz = max(-10.0, min(10.0, (p_mean - ref) / std_v))
            fzs.append(fz)
            fdzs.append(fdz)
            pdzs.append(pdz)
        if fzs:
            base = slot_idx * 3
            out[base] = float(np.mean(fzs))
            out[base + 1] = float(np.mean(fdzs))
            out[base + 2] = float(np.mean(pdzs))
    return out


MAX_ACTION_FUTURE_SLOTS = 6


def _role_future_tensor_specs(
    action_slots: int = 1,
    role_buckets: Sequence[str] = _ROLE_BUCKETS,
) -> tuple[list[str], list[dict[str, str]]]:
    """Build domain-agnostic column names and role specs for 3D horizon-indexed sequence futures."""

    eff_action_slots = max(1, min(MAX_ACTION_FUTURE_SLOTS, int(action_slots)))
    cols: list[str] = []
    specs: list[dict[str, str]] = []
    for si in range(eff_action_slots):
        for suffix in ("step_dz", "path_dz"):
            cname = f"role_action_{si}_{suffix}"
            cols.append(cname)
            specs.append({"name": cname, "role": "action"})
    for b in role_buckets[1:]:
        b_role = str(b)
        for suffix in ("step_dz", "path_dz"):
            cname = f"role_{b_role}_{suffix}"
            cols.append(cname)
            specs.append({"name": cname, "role": b_role})
    return cols, specs


def _role_future_tensor_3d(
    vals: np.ndarray,
    fit_future: np.ndarray | None,
    future_buckets: Mapping[str, Sequence[tuple[int, int | None, float, float]]],
    *,
    action_slots: int = 1,
    min_horizons: int = 1,
) -> np.ndarray | None:
    """Build a 3D horizon-indexed known-future tensor ``(T, H_fut, F)`` for sequence conditioners.

    For each origin ``t`` and lead step ``k = 0 .. H_fut - 1`` (horizon ``k + 1``), emits
    ``[step_dz, cum_path_mean_dz]`` per semantic role slot so ``_FutureConditionedSeqNet`` receives
    exact per-horizon action/environment trajectories and activates ``fut_head`` + ``fut_linear``.
    """

    t_len = vals.shape[0]
    if fit_future is None or fit_future.ndim != 3 or fit_future.shape[0] != t_len or fit_future.shape[1] < 1:
        return None
    if not any(
        any(math.isfinite(e[3]) and e[3] > 1e-8 for e in (future_buckets.get(b) or ()))
        for b in _ROLE_BUCKETS
    ):
        return None
    _eff_action_slots, groups = _role_future_slot_groups(future_buckets, action_slots=action_slots)
    h_raw = int(fit_future.shape[1])
    h_out = max(h_raw, max(1, int(min_horizons)))
    out = np.zeros((t_len, h_out, len(groups) * 2), dtype=np.float64)
    for slot_idx, entries in enumerate(groups):
        if not entries:
            continue
        acc_step = np.zeros((t_len, h_out), dtype=np.float64)
        cnt_step = np.zeros((t_len, h_out), dtype=np.float64)
        acc_path = np.zeros((t_len, h_out), dtype=np.float64)
        cnt_path = np.zeros((t_len, h_out), dtype=np.float64)
        for fci, past_ci, med_v, std_v in entries:
            if fci >= fit_future.shape[2] or not math.isfinite(std_v) or std_v <= 1e-8:
                continue
            fa = fit_future[:, :, fci]
            if h_out > h_raw:
                pad = np.repeat(fa[:, -1:], h_out - h_raw, axis=1)
                fa = np.concatenate([fa, pad], axis=1)
            ok = np.isfinite(fa)
            if not np.any(ok):
                continue
            if past_ci is not None and past_ci < vals.shape[1]:
                pv = vals[:, past_ci]
                ref = np.where(np.isfinite(pv), pv, med_v)[:, None]
            else:
                ref = np.full((t_len, 1), med_v, dtype=np.float64)
            step_dz = np.clip((np.where(ok, fa, ref) - ref) / std_v, -10.0, 10.0)
            acc_step += np.where(ok, step_dz, 0.0)
            cnt_step += ok.astype(np.float64)
            cum_cnt = np.cumsum(ok.astype(np.float64), axis=1)
            cum_sum = np.cumsum(np.where(ok, fa, 0.0), axis=1)
            has_cum = cum_cnt > 0.0
            path_mean = np.where(has_cum, cum_sum / np.maximum(cum_cnt, 1.0), ref)
            path_dz = np.clip((path_mean - ref) / std_v, -10.0, 10.0)
            acc_path += np.where(has_cum, path_dz, 0.0)
            cnt_path += has_cum.astype(np.float64)
        base = slot_idx * 2
        good_s = cnt_step > 0.0
        if np.any(good_s):
            out[good_s, base] = acc_step[good_s] / cnt_step[good_s]
        good_p = cnt_path > 0.0
        if np.any(good_p):
            out[good_p, base + 1] = acc_path[good_p] / cnt_path[good_p]
    return out


def _role_future_series(
    vals: np.ndarray,
    fit_future: np.ndarray | None,
    future_buckets: Mapping[str, Sequence[tuple[int, int | None, float, float]]],
    *,
    action_slots: int | None = None,
) -> np.ndarray:
    """Fixed-width multi-horizon known-future delta series: [h1_dz, path_mean_dz, far_dz] per slot.

    Preserves distinct unpooled action-control slots (up to ``MAX_ACTION_FUTURE_SLOTS``) whenever
    multiple action controls exist, avoiding opposite-sign cancellation inside a single averaged
    ``action`` bucket while remaining 12 columns wide for single-action tasks.
    """

    t_len = vals.shape[0]
    action_entries = list(future_buckets.get("action") or ())
    if action_slots is None:
        eff_action_slots = max(1, min(MAX_ACTION_FUTURE_SLOTS, len(action_entries)))
    else:
        eff_action_slots = max(1, min(MAX_ACTION_FUTURE_SLOTS, int(action_slots)))
    total_slots = eff_action_slots + len(_ROLE_BUCKETS) - 1
    out = np.zeros((t_len, total_slots * 3), dtype=np.float64)
    if fit_future is None or fit_future.ndim != 3 or fit_future.shape[0] != t_len or fit_future.shape[1] < 1:
        return out
    row_idx = np.arange(t_len, dtype=np.int64)

    def _fill_slot(slot_idx: int, entries: Sequence[tuple[int, int | None, float, float]]) -> None:
        if not entries:
            return
        acc_near = np.zeros(t_len, dtype=np.float64)
        cnt_near = np.zeros(t_len, dtype=np.float64)
        acc_mean = np.zeros(t_len, dtype=np.float64)
        cnt_mean = np.zeros(t_len, dtype=np.float64)
        acc_far = np.zeros(t_len, dtype=np.float64)
        cnt_far = np.zeros(t_len, dtype=np.float64)
        for fci, past_ci, med_v, std_v in entries:
            if fci >= fit_future.shape[2] or not math.isfinite(std_v) or std_v <= 1e-8:
                continue
            fa = fit_future[:, :, fci]
            ok_all = np.isfinite(fa)
            cnt_all = ok_all.sum(axis=1)
            has_any = cnt_all > 0
            if not np.any(has_any):
                continue
            if past_ci is not None and past_ci < vals.shape[1]:
                pv = vals[:, past_ci]
                ref = np.where(np.isfinite(pv), pv, med_v)
            else:
                ref = np.full(t_len, med_v, dtype=np.float64)

            f_near = fa[:, 0]
            ok_near = np.isfinite(f_near)
            if np.any(ok_near):
                dz_n = np.clip((np.where(ok_near, f_near, ref) - ref) / std_v, -10.0, 10.0)
                acc_near += np.where(ok_near, dz_n, 0.0)
                cnt_near += ok_near.astype(np.float64)

            f_mean = np.where(has_any, np.where(ok_all, fa, 0.0).sum(axis=1) / np.maximum(cnt_all, 1), ref)
            dz_m = np.clip((f_mean - ref) / std_v, -10.0, 10.0)
            acc_mean += np.where(has_any, dz_m, 0.0)
            cnt_mean += has_any.astype(np.float64)

            rev_idx = fa.shape[1] - 1 - np.argmax(ok_all[:, ::-1], axis=1)
            f_far = np.where(has_any, fa[row_idx, rev_idx], ref)
            dz_f = np.clip((f_far - ref) / std_v, -10.0, 10.0)
            acc_far += np.where(has_any, dz_f, 0.0)
            cnt_far += has_any.astype(np.float64)

        base = slot_idx * 3
        good_n = cnt_near > 0
        if np.any(good_n):
            out[good_n, base] = acc_near[good_n] / cnt_near[good_n]
        good_m = cnt_mean > 0
        if np.any(good_m):
            out[good_m, base + 1] = acc_mean[good_m] / cnt_mean[good_m]
        good_f = cnt_far > 0
        if np.any(good_f):
            out[good_f, base + 2] = acc_far[good_f] / cnt_far[good_f]

    if eff_action_slots == 1:
        _fill_slot(0, action_entries)
    elif len(action_entries) <= eff_action_slots:
        for si, entry in enumerate(action_entries):
            _fill_slot(si, (entry,))
    else:
        # Preserve dedicated signed slots for the first (eff_action_slots - 1) controls and
        # pool overflow controls into the final action slot so no action channel is silently dropped.
        for si, entry in enumerate(action_entries[: eff_action_slots - 1]):
            _fill_slot(si, (entry,))
        _fill_slot(eff_action_slots - 1, action_entries[eff_action_slots - 1 :])
    for slot_idx, b in enumerate(_ROLE_BUCKETS[1:], start=eff_action_slots):
        _fill_slot(slot_idx, future_buckets.get(b) or ())
    return out


def evaluate_program_diagnostics(bench: Bench, evaluation: Evaluation | None) -> dict[str, Any] | None:
    """Run declared task diagnostics on ``evaluation`` (zero overhead when ``task.diagnostics`` is empty)."""

    declared = getattr(bench.task, "diagnostics", None)
    if not declared:
        return None
    if evaluation is None:
        return {
            "count": len(declared),
            "passed": False,
            "violation_rate": None,
            "diagnostic_status": "missing",
            "error": "diagnostic_missing_evaluation",
        }
    try:
        raw_diag = bench.evaluate_diagnostics(evaluation)
        try:
            dsum = summarize_diagnostics(raw_diag, task_id=bench.task.id)
        except TypeError:
            dsum = summarize_diagnostics(raw_diag)
    except Exception as exc:
        return {
            "count": len(declared),
            "passed": False,
            "violation_rate": None,
            "diagnostic_status": "error",
            "error": f"diagnostic_error_{type(exc).__name__}",
        }
    if dsum is None:
        return {
            "count": len(declared),
            "passed": False,
            "violation_rate": None,
            "diagnostic_status": "missing",
            "error": "diagnostic_empty_summary",
        }
    return {**dsum, "diagnostic_status": "ok"}


_REAL_RUN_PREDICTOR = run_predictor
_REAL_JUDGE_PROGRAM = judge_program


def probe_failure_summary(bench: Bench, reason: str) -> dict[str, Any]:
    """Fail-closed probe summary when sandboxed counterfactual probe execution crashes or errors."""

    total = max(1, len(getattr(bench.task, "probes", ()) or ()))
    return {
        "total": total,
        "evaluated": total,
        "passed_count": 0,
        "failed_count": total,
        "skipped_count": 0,
        "probe_passed": False,
        "probe_pass_rate": 0.0,
        "probe_status": "error",
        "failed_probes": [reason],
    }


def _is_transient_probe_summary(psum: Any) -> bool:
    """True when a probe summary represents an execution/budget error that must not poison caches."""

    if not isinstance(psum, Mapping) or not psum:
        return True
    status = str(psum.get("probe_status") or psum.get("status") or "").strip().lower()
    if status in ("error", "missing", "skipped_early_exit", "skipped_low_budget"):
        return True
    return not status and psum.get("probe_passed") is None and psum.get("probe_pass_rate") is None


def _probe_sample_size_of(psum: Any) -> int | None:
    if not isinstance(psum, Mapping):
        return None
    raw = psum.get("sample_size")
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return int(raw)
    return None


def _prefer_probe_summary(old: Any, new: Any) -> dict[str, Any] | None:
    """Return the stronger non-transient probe summary (higher sample_size wins; ties prefer newer)."""

    old_ok = isinstance(old, Mapping) and not _is_transient_probe_summary(old)
    new_ok = isinstance(new, Mapping) and not _is_transient_probe_summary(new)
    if not old_ok and not new_ok:
        return None
    if new_ok and not old_ok:
        return copy.deepcopy(dict(new))
    if old_ok and not new_ok:
        return copy.deepcopy(dict(old))
    old_sz = _probe_sample_size_of(old) or 0
    new_sz = _probe_sample_size_of(new) or 0
    if old_sz > new_sz:
        return copy.deepcopy(dict(old))
    return copy.deepcopy(dict(new))


def _is_transient_diagnostic_summary(dsum: Any) -> bool:
    """True when a diagnostic summary represents an error/missing evaluation that must not poison caches."""

    if not isinstance(dsum, Mapping) or not dsum:
        return True
    status = str(dsum.get("diagnostic_status") or "").strip().lower()
    if status in ("error", "missing"):
        return True
    return finite_float(dsum.get("violation_rate")) is None and dsum.get("passed") is False


def _cacheable_stage_reports(reports: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Deep-copy stage reports while stripping transient probe/diagnostic errors so later calls retry."""

    cleaned: dict[str, dict[str, Any]] = {}
    for tid, rep in reports.items():
        rep_copy = copy.deepcopy(dict(rep))
        if "probes" in rep_copy and _is_transient_probe_summary(rep_copy["probes"]):
            rep_copy.pop("probes", None)
        if "diagnostics" in rep_copy and _is_transient_diagnostic_summary(rep_copy["diagnostics"]):
            rep_copy.pop("diagnostics", None)
        cleaned[tid] = rep_copy
    return cleaned


def _merge_cacheable_stage_reports(
    existing: Mapping[str, Mapping[str, Any]] | None,
    incoming: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build cacheable reports from ``incoming`` without downgrading valid probes/diagnostics in ``existing``."""

    merged = _cacheable_stage_reports(incoming)
    if not isinstance(existing, Mapping):
        return merged
    for tid, rep in merged.items():
        prev_rep = existing.get(tid)
        if not isinstance(prev_rep, Mapping):
            continue
        best_probe = _prefer_probe_summary(prev_rep.get("probes"), rep.get("probes"))
        if best_probe is not None:
            rep["probes"] = best_probe
        else:
            rep.pop("probes", None)
        if "diagnostics" not in rep:
            prev_diag = prev_rep.get("diagnostics")
            if prev_diag is not None and not _is_transient_diagnostic_summary(prev_diag):
                rep["diagnostics"] = copy.deepcopy(dict(prev_diag))
    return merged


def run_program_counterfactual_probes(
    bench: Bench,
    program_dir: Path,
    stage: str,
    runtime: Runtime,
    *,
    limits: Limits | None = None,
    base_evaluation: Evaluation | None = None,
    sample_size: int = 32,
    cancel: threading.Event | None = None,
    model_context: Any | None = None,
    precomputed_runs: Sequence[Any] | None = None,
) -> dict[str, Any] | None:
    """Run declared task counterfactual probes on a sandboxed ``predictor.py`` directory (never touches sealed).

    When ``precomputed_runs`` (from an inline single-``fit()`` ``judge_program(..., probe_scenarios=...)`` call)
    matches the pending scenarios, scores them directly with zero additional sandbox launch or second ``fit()``.
    """

    if not getattr(bench.task, "probes", None):
        return None
    if stage in SEALED_STAGES:
        raise PermissionError(f"counterfactual probes cannot access sealed stage {stage}")
    if precomputed_runs is None and not (program_dir / "predictor.py").is_file():
        return probe_failure_summary(bench, "probe_missing_predictor")
    eff_limits = limits or Limits()
    base_stream, _stage_data = stage_stream(bench, stage)
    spec = predictor_spec(bench)
    max_h = bench.task.max_horizon
    targets = bench.task.target_names
    horizons = bench.task.horizons
    run_failures: list[str] = []

    base_predicted_by_pos: dict[int, np.ndarray] | None = None
    if base_evaluation is not None and base_evaluation.stage.name == stage and base_evaluation.stage.size > 0:
        bpos = np.searchsorted(base_stream.time, base_evaluation.stage.time)
        if (
            bpos.size == base_evaluation.stage.size
            and int(bpos.max()) < base_stream.time.size
            and np.array_equal(base_stream.time[bpos], base_evaluation.stage.time)
        ):
            src_arr = (
                base_evaluation.raw_predicted
                if base_evaluation.raw_predicted is not None
                else base_evaluation.predicted
            )
            cell_lookup = {cell.key: ci for ci, cell in enumerate(base_evaluation.stage.cells)}
            base_predicted_by_pos = {}
            for eval_i, stream_p in enumerate(bpos):
                mat = np.full((len(targets), len(horizons)), np.nan, dtype=np.float64)
                for ti, tgt in enumerate(targets):
                    for hi, h in enumerate(horizons):
                        ci = cell_lookup.get(f"{tgt}@{h}")
                        if ci is not None:
                            mat[ti, hi] = float(src_arr[ci, eval_i])
                base_predicted_by_pos[int(stream_p)] = mat

    class _SandboxedProbeRunner:
        def _reuse_base(self, safe_origins: Any) -> dict[str, np.ndarray] | None:
            return reuse_base_predictions(safe_origins, base_evaluation, stage)

        def _build_scenario(self, safe_origins: Any) -> ProbeScenario:
            return build_probe_scenario(safe_origins, base_stream, stage=stage, max_h=max_h)

        def _run_to_dict(self, run: Any) -> dict[str, np.ndarray]:
            if run.status != "ok":
                run_failures.append(f"probe_run_{run.status}")
            out: dict[str, np.ndarray] = {}
            for ti, tgt in enumerate(targets):
                for hi, h in enumerate(horizons):
                    out[f"{tgt}@{h}"] = np.asarray(run.predicted[ti, hi], dtype=np.float64).copy()
            return out

        def predict_many(self, origins_list: Sequence[Any], ctx: Any) -> list[dict[str, np.ndarray]]:
            results: list[dict[str, np.ndarray] | None] = [None] * len(origins_list)
            pending: list[tuple[int, ProbeScenario]] = []
            for idx, safe_origins in enumerate(origins_list):
                if safe_origins.size == 0:
                    results[idx] = {cell.key: np.empty(0, dtype=np.float64) for cell in ctx.task.cells}
                    continue
                reused = self._reuse_base(safe_origins)
                if reused is not None:
                    results[idx] = reused
                    continue
                pending.append((idx, self._build_scenario(safe_origins)))

            if pending:
                if (
                    precomputed_runs is not None
                    and len(precomputed_runs) == len(pending)
                    and all(
                        run.predicted.shape == (len(targets), len(horizons), int(sc.ask.size))
                        for (_, sc), run in zip(pending, precomputed_runs, strict=True)
                    )
                ):
                    runs = list(precomputed_runs)
                elif run_predictor is _REAL_RUN_PREDICTOR:
                    runs = run_predictor_scenarios(
                        program_dir,
                        base_stream,
                        [sc for _, sc in pending],
                        spec,
                        runtime,
                        limits=eff_limits,
                        step=bench.frame.step,
                        cancel=cancel,
                        model_context=model_context,
                        base_predicted=base_predicted_by_pos,
                    )
                else:
                    runs = []
                    for _, sc in pending:
                        end_pos = int(sc.ask.max()) + 1
                        pert_stream = Stream(
                            stage=base_stream.stage,
                            columns=base_stream.columns,
                            fit_time=base_stream.fit_time,
                            fit_values=base_stream.fit_values,
                            time=base_stream.time[:end_pos],
                            values=base_stream.values[:end_pos],
                            ask=sc.ask,
                            future_columns=base_stream.future_columns,
                            fit_future=base_stream.fit_future,
                            stage_future=(sc.stage_future[:end_pos] if sc.stage_future is not None else None),
                        )
                        runs.append(
                            run_predictor(
                                program_dir,
                                pert_stream,
                                spec,
                                runtime,
                                limits=eff_limits,
                                step=bench.frame.step,
                                cancel=cancel,
                                model_context=model_context,
                            )
                        )
                for (orig_idx, _sc), run in zip(pending, runs, strict=True):
                    results[orig_idx] = self._run_to_dict(run)

            return [item for item in results if item is not None]

        def __call__(self, safe_origins: Any, ctx: Any) -> dict[str, np.ndarray]:
            return self.predict_many([safe_origins], ctx)[0]

    raw_report = bench.run_counterfactual_probe(
        _SandboxedProbeRunner(),
        stage,
        equal_history=True,
        sample_size=sample_size,
    )
    summary = summarize_probes(raw_report)
    if run_failures:
        fail_tags = sorted(set(run_failures))
        if summary is None:
            total = len(bench.task.probes)
            return {
                "total": total,
                "evaluated": total,
                "passed_count": 0,
                "failed_count": total,
                "skipped_count": 0,
                "probe_passed": False,
                "probe_pass_rate": 0.0,
                "probe_status": "error",
                "failed_probes": fail_tags,
            }
        existing_failed = [str(x) for x in (summary.get("failed_probes") or ()) if str(x)]
        merged_failed = sorted(set(existing_failed) | set(fail_tags))
        total = int(summary.get("total") or len(bench.task.probes))
        passed_cnt = int(summary.get("passed_count") or 0)
        failed_cnt = max(1, int(summary.get("failed_count") or 0), total - passed_cnt)
        return {
            **summary,
            "evaluated": max(int(summary.get("evaluated") or 0), passed_cnt + failed_cnt),
            "failed_count": failed_cnt,
            "probe_passed": False,
            "probe_pass_rate": 0.0 if passed_cnt == 0 else round(float(passed_cnt) / float(passed_cnt + failed_cnt), 4),
            "probe_status": "error",
            "failed_probes": merged_failed,
        }
    if summary is None:
        return probe_failure_summary(bench, "probe_empty_summary")
    return summary


_REAL_RUN_PROGRAM_PROBES = run_program_counterfactual_probes


def _aggregate_probe_summaries(by_task: Mapping[str, Mapping[str, Any]]) -> dict[str, Any] | None:
    if not by_task:
        return None
    evaluated_tasks = 0
    failed_tasks: dict[str, list[str]] = {}
    rates: list[float] = []
    for tid, psum in sorted(by_task.items()):
        pp = psum.get("probe_passed")
        if pp is None:
            continue
        evaluated_tasks += 1
        pr = psum.get("probe_pass_rate")
        if isinstance(pr, (int, float)) and not isinstance(pr, bool) and math.isfinite(float(pr)):
            rates.append(float(pr))
        if pp is False:
            failed_tasks[tid] = list(psum.get("failed_probes") or ())
    return {
        "tasks": len(by_task),
        "evaluated_tasks": evaluated_tasks,
        "passed": None if evaluated_tasks == 0 else (len(failed_tasks) == 0),
        "pass_rate": round(float(sum(rates) / len(rates)), 4) if rates else None,
        "failed_tasks": failed_tasks,
    }


def _resolve_probe_gate_incumbent(
    ref_probes: Mapping[str, Mapping[str, Any]] | None,
    suite_gates: Any,
    incumbent_episode_probe_rate: float | None,
    *,
    ref_reports: Mapping[str, Mapping[str, Any]] | None = None,
    fast_track: bool = False,
) -> tuple[Mapping[str, Mapping[str, Any]] | None, float | None]:
    """Align local template probe gating with real incumbent performance while preventing apples-to-oranges deadlocks.

    When the incumbent template is non-naive (mean local score > 0.05) or already meets
    ``min_probe_pass_rate``, keep ``ref_probes`` unchanged. When the raw incumbent template is a
    naive/seed baseline (mean local score <= 0.05 and aggregate probe rate < ``min_probe_pass_rate``):
    - In ``fast_track`` mode (where bare templates compete directly in ``compare_suite`` without inner-loop
      agent episodes), promote the full observed ``incumbent_episode_probe_rate`` so ``check_candidate``
      enforces ``max(min_rate, inc_ep - tol)``.
    - In non-``fast_track`` mode (pre-episode template gate before agent episodes run), cap the hard
      ``check_candidate`` requirement at ``min_probe_pass_rate`` (returning ``min(ep_rate, min_rate)``),
      preventing Gen 0 30-minute agent-episode probe rates from deadlocking bare cross-domain templates
      while full ``inc_ep - tol`` enforcement stays active in episode ``compare_suite`` and ``fast_track``.
    """

    min_rate = finite_float(getattr(suite_gates, "min_probe_pass_rate", None))
    ep_rate = finite_float(incumbent_episode_probe_rate)
    if not ref_probes:
        if not fast_track and min_rate is not None and ep_rate is not None:
            return None, min(ep_rate, min_rate)
        return None, ep_rate
    if min_rate is not None and ep_rate is not None:
        ref_scores = [
            float(rep["score"])
            for rep in (ref_reports or {}).values()
            if isinstance(rep, Mapping)
            and rep.get("status") == "ok"
            and isinstance(rep.get("score"), (int, float))
            and not isinstance(rep.get("score"), bool)
            and math.isfinite(float(rep["score"]))
        ]
        naive_incumbent_tpl = bool(ref_scores) and (sum(ref_scores) / len(ref_scores)) <= 0.05 + 1e-9
        if naive_incumbent_tpl:
            ref_rates: list[float] = []
            for psum in ref_probes.values():
                if not isinstance(psum, Mapping):
                    continue
                status = str(psum.get("probe_status") or "").strip().lower()
                if status in ("skipped_inactive", "not_declared", "missing", "error"):
                    continue
                pr = finite_float(psum.get("probe_pass_rate"))
                if pr is None:
                    pp = psum.get("probe_passed")
                    if pp is True:
                        pr = 1.0
                    elif pp is False:
                        pr = 0.0
                if pr is not None:
                    ref_rates.append(max(0.0, min(1.0, pr)))
            if ref_rates:
                ref_agg = sum(ref_rates) / len(ref_rates)
                if ref_agg < min_rate - 1e-9 and ep_rate > ref_agg + 1e-9:
                    if fast_track:
                        return None, ep_rate
                    return None, min(ep_rate, min_rate)
    return ref_probes, None


def _aggregate_diagnostic_summaries(by_task: Mapping[str, Mapping[str, Any]]) -> dict[str, Any] | None:
    return aggregate_diagnostic_summaries(by_task)


def _format_diagnostic_by_check(
    diag_agg: Mapping[str, Any] | None,
) -> tuple[str, str, str]:
    """Format diagnostic ``by_check`` breakdown into ``(breakdown_clause, action_hint, compact_tag)``."""

    raw_bc = diag_agg.get("by_check") if isinstance(diag_agg, Mapping) else None
    if not isinstance(raw_bc, Mapping) or not raw_bc:
        return "", "请先修复预测器越界/物理约束", ""

    parsed: list[tuple[str, float, int, int]] = []
    for cname, info in raw_bc.items():
        if not isinstance(info, Mapping):
            continue
        rv = finite_float(info.get("violation_rate"))
        viol = int(info.get("violations") or 0)
        tot = int(info.get("total") or 0)
        if rv is None:
            rv = (float(viol) / float(tot)) if tot > 0 else 0.0
        parsed.append((str(cname), float(rv), viol, tot))
    if not parsed:
        return "", "请先修复预测器越界/物理约束", ""

    parsed.sort(key=lambda it: (-it[1], -it[2], it[0]))
    parts = [f"{name}={rate:.1%}" for name, rate, _v, _t in parsed[:4]]
    breakdown_clause = f"；分项违例：{'、'.join(parts)}"

    failing = [(name, rate) for name, rate, viol, _t in parsed if rate > 0.0 or viol > 0]
    compact_tag = f", {failing[0][0]}={failing[0][1]:.1%}" if failing else ""

    hints: list[str] = []
    has_zero_inoc = any("zero_inoculation" in name.lower() for name, _ in failing)
    has_bounds = any("bounds" in name.lower() for name, _ in failing)
    if has_zero_inoc:
        hints.append(
            "修复 `pre_clip_zero_inoculation`：对非负目标的未接种/全零当前段严格保留精确 0.0，"
            "且必须按 NaN 面板分隔带或 `segment_id` 边界截断当前段尾部"
            "（严禁对整列做 `values[np.isfinite(values)]` 跨面板拍平）"
        )
    if has_bounds:
        hints.append("修复 `pre_clip_bounds`：在 `forecast()` 返回前显式按 `spec['bounds']` 裁剪预测值")
    action_hint = "；".join(hints) if hints else "请先修复上述失败子项对应的物理/约束逻辑"
    return breakdown_clause, action_hint, compact_tag


def _collect_model_tool_errors(
    reports: Mapping[str, Mapping[str, Any]],
    *,
    max_items: int = 5,
) -> tuple[int, list[str], str | None]:
    """Roll up non-zero ``model_tool_error_count`` and deduplicated error strings across task reports."""

    total_count = 0
    dedup: list[str] = []
    last_err: str | None = None
    for rep in reports.values():
        if not isinstance(rep, Mapping):
            continue
        cnt = int(rep.get("model_tool_error_count") or 0)
        total_count += max(0, cnt)
        raw_errs = rep.get("model_tool_errors")
        if isinstance(raw_errs, (list, tuple)):
            for item in raw_errs:
                msg = str(item or "").strip()
                if not msg:
                    continue
                last_err = msg
                if msg not in dedup and len(dedup) < max_items:
                    dedup.append(msg)
        raw_last = rep.get("last_model_tool_error")
        if isinstance(raw_last, str) and raw_last.strip():
            msg = raw_last.strip()
            last_err = msg
            if msg not in dedup and len(dedup) < max_items:
                dedup.append(msg)
    return total_count, dedup, last_err


def _normalize_device_used(raw: Any) -> str:
    txt = str(raw or "").strip().lower()
    if txt.startswith("cuda") or txt == "gpu":
        return "cuda"
    if txt.startswith("mps"):
        return "mps"
    if txt == "cpu":
        return "cpu"
    return ""


def _import_acquire_module() -> Any:
    """Import ``ecogym.episodes.models.acquire`` lazily on the host."""

    try:
        from ..episodes.models import acquire as acquire_mod
    except ImportError as exc:
        raise ToolError(f"dynamic model acquisition runtime is unavailable: {exc}") from None
    return acquire_mod


def _import_tabular_features_module() -> Any:
    """Import shared ``ecogym.episodes.models.tabular_features`` lazily (clean fallback until merged)."""

    try:
        from ..episodes.models import tabular_features as tf_mod

        return tf_mod
    except Exception:
        return None


def _import_sequence_features_module() -> Any:
    """Import shared ``ecogym.episodes.models.sequence_features`` lazily."""

    try:
        from ..episodes.models import sequence_features as sf_mod

        return sf_mod
    except Exception:
        return None


_PEP508_DIST_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")

_IMPORT_SMOKE_SNIPPET = (
    "import importlib, importlib.metadata as im, json, sys\n"
    "specs = json.loads(sys.argv[1])\n"
    "pkg_map = {}\n"
    "try:\n"
    "    for mod, dists in im.packages_distributions().items():\n"
    "        for d in dists:\n"
    "            pkg_map.setdefault(d.lower().replace('_', '-'), []).append(mod)\n"
    "except Exception:\n"
    "    pass\n"
    "results = []\n"
    "for dist in specs:\n"
    "    norm = dist.lower().replace('_', '-')\n"
    "    mods = []\n"
    "    try:\n"
    "        d_obj = im.distribution(dist)\n"
    "        tl = d_obj.read_text('top_level.txt') or ''\n"
    "        mods = [ln.strip() for ln in tl.splitlines() if ln.strip() and not ln.strip().startswith('_')]\n"
    "    except Exception:\n"
    "        pass\n"
    "    if not mods:\n"
    "        mods = [m for m in pkg_map.get(norm, []) if m and not m.startswith('_')]\n"
    "    if not mods:\n"
    "        mods = [dist.replace('-', '_')]\n"
    "    target_mod = mods[0]\n"
    "    try:\n"
    "        importlib.import_module(target_mod)\n"
    "        results.append({'distribution': dist, 'module': target_mod, 'ok': True})\n"
    "    except Exception as exc:\n"
    "        err_s = f'{type(exc).__name__}: {exc}'[:240]\n"
    "        results.append({'distribution': dist, 'module': target_mod, 'ok': False, 'error': err_s})\n"
    "print(json.dumps(results))\n"
)


IMPORT_SMOKE_TIMEOUT_SECONDS = 45.0


def _smoke_check_installed_packages(
    py_exe: Path,
    packages: Sequence[str],
    *,
    timeout: float = IMPORT_SMOKE_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Run a bounded isolated ``import`` smoke check in ``model-python`` for installed PEP 508 specs.

    Distinguishes ``status`` in ``{"passed", "timeout", "failed"}`` and preserves ``error`` diagnostics.
    """

    dist_names: list[str] = []
    seen: set[str] = set()
    for spec in packages:
        m = _PEP508_DIST_RE.match(str(spec or ""))
        if not m:
            continue
        dn = m.group(1)
        key = dn.lower().replace("_", "-")
        if key not in seen:
            seen.add(key)
            dist_names.append(dn)
    if not dist_names:
        return {"checked": 0, "status": "passed", "passed": True, "failed": [], "results": []}
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "PYTHONPATH", "PYTHONHOME")
    }
    clean_env["HF_HUB_OFFLINE"] = "1"
    clean_env["TRANSFORMERS_OFFLINE"] = "1"
    try:
        proc = subprocess.run(
            [str(py_exe), "-I", "-B", "-c", _IMPORT_SMOKE_SNIPPET, json.dumps(dist_names)],
            capture_output=True,
            text=True,
            timeout=max(2.0, float(timeout)),
            env=clean_env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "checked": len(dist_names),
            "status": "timeout",
            "passed": False,
            "failed": dist_names,
            "error": f"import smoke check timed out after {float(timeout):.0f}s",
            "results": [],
        }
    except OSError as exc:
        return {
            "checked": len(dist_names),
            "status": "failed",
            "passed": False,
            "failed": dist_names,
            "error": f"import smoke check failed to launch: {exc}",
            "results": [],
        }
    raw_out = (proc.stdout or "").strip()
    parsed: list[dict[str, Any]] = []
    if raw_out:
        with contextlib.suppress(ValueError):
            # Take last JSON line in case an imported library printed startup logs.
            last_line = raw_out.splitlines()[-1]
            obj = json.loads(last_line)
            if isinstance(obj, list):
                parsed = [dict(r) for r in obj if isinstance(r, Mapping)]
    if not parsed:
        err_tail = (proc.stderr or raw_out or f"exit_code={proc.returncode}").strip()[-300:]
        return {
            "checked": len(dist_names),
            "status": "failed",
            "passed": False,
            "failed": dist_names,
            "error": err_tail,
            "results": [],
        }
    failed_rows = [r for r in parsed if not r.get("ok")]
    failed = [str(r.get("distribution") or r.get("module") or "") for r in failed_rows]
    if failed:
        err_summary = "; ".join(
            f"{r.get('distribution') or r.get('module')}: {r.get('error') or 'import failed'}"
            for r in failed_rows
        )[:480]
        return {
            "checked": len(parsed),
            "status": "failed",
            "passed": False,
            "failed": failed,
            "error": err_summary,
            "results": parsed,
        }
    return {
        "checked": len(parsed),
        "status": "passed",
        "passed": True,
        "failed": [],
        "results": parsed,
    }


def _train_data_has_action_columns(train_data: Sequence[Mapping[str, Any]]) -> bool:
    """True when any training task exposes known-future action columns."""

    for item in train_data:
        fcols = [str(c) for c in (item.get("future_columns") or ())]
        if not fcols or item.get("fit_future") is None:
            continue
        f_roles = _task_future_roles(item.get("spec") or {})
        if any(_canonical_role_bucket(f_roles.get(fc)) == "action" for fc in fcols):
            return True
    return False


def _build_convex_blend_probe_template(
    blend_dir: Path,
    incumbent_template: Path,
    artifact_template: Path,
    weight_artifact: float,
) -> None:
    """Create a temporary sandbox template computing ``(1 - w) * incumbent + w * artifact`` for probe checks."""

    blend_dir.mkdir(parents=True, exist_ok=True)
    inc_sub = blend_dir / "_inc_tpl"
    art_sub = blend_dir / "_art_tpl"
    shutil.copytree(incumbent_template, inc_sub)
    shutil.copytree(artifact_template, art_sub)

    merged_manifest: dict[str, Any] = {"schema": MODEL_TOOLS_MANIFEST_SCHEMA}
    for section in ("pretrained", "trainers", "artifacts"):
        items: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str]] = set()
        for sub_dir in (inc_sub, art_sub):
            mf_path = sub_dir / "model_tools.json"
            if not mf_path.is_file():
                continue
            with contextlib.suppress(OSError, ValueError):
                mf_data = json.loads(mf_path.read_text(encoding="utf-8"))
                if not isinstance(mf_data, Mapping):
                    continue
                for entry in mf_data.get(section) or ():
                    if not isinstance(entry, Mapping):
                        continue
                    ident = str(entry.get("digest") or entry.get("model_id") or "")
                    alias = str(entry.get("alias") or "")
                    k = (alias, ident)
                    if k in seen_keys:
                        continue
                    seen_keys.add(k)
                    items.append(dict(entry))
        if items:
            merged_manifest[section] = items
    if any(sec in merged_manifest for sec in ("pretrained", "trainers", "artifacts")):
        (blend_dir / "model_tools.json").write_text(
            json.dumps(merged_manifest, indent=2) + "\n", encoding="utf-8"
        )

    w = max(0.0, min(1.0, float(weight_artifact)))
    code = (
        "from __future__ import annotations\n"
        "import importlib.util\n"
        "import math\n"
        "import sys\n"
        "from pathlib import Path\n\n"
        f"BLEND_W = {w!r}\n"
        "_HERE = Path(__file__).resolve().parent\n\n"
        "def _load_predictor_cls(subdir: str, mod_name: str, *, keep_on_path: bool = False):\n"
        "    root = _HERE / subdir\n"
        "    pred_path = root / 'predictor.py'\n"
        "    root_str = str(root)\n"
        "    added = False\n"
        "    if root_str not in sys.path:\n"
        "        sys.path.insert(0, root_str)\n"
        "        added = True\n"
        "    try:\n"
        "        spec = importlib.util.spec_from_file_location(mod_name, pred_path)\n"
        "        if spec is None or spec.loader is None:\n"
        "            raise RuntimeError(f'failed to load {pred_path}')\n"
        "        mod = importlib.util.module_from_spec(spec)\n"
        "        sys.modules[mod_name] = mod\n"
        "        spec.loader.exec_module(mod)\n"
        "        return mod.Predictor\n"
        "    finally:\n"
        "        if added and not keep_on_path and root_str in sys.path:\n"
        "            sys.path.remove(root_str)\n\n"
        "_INC_CLS = _load_predictor_cls('_inc_tpl', '_ecogym_blend_inc_predictor', keep_on_path=True)\n"
        "_ART_CLS = _load_predictor_cls('_art_tpl', '_ecogym_blend_art_predictor', keep_on_path=False)\n\n"
        "class Predictor:\n"
        "    def __init__(self, spec):\n"
        "        self.spec = spec\n"
        "        self._inc = _INC_CLS(spec)\n"
        "        self._art = _ART_CLS(spec)\n\n"
        "    def fit(self, history, future=None):\n"
        "        for member in (self._inc, self._art):\n"
        "            try:\n"
        "                member.fit(history, future=future)\n"
        "            except TypeError:\n"
        "                member.fit(history)\n\n"
        "    def forecast(self, history, future=None):\n"
        "        try:\n"
        "            inc_out = self._inc.forecast(history, future=future)\n"
        "        except TypeError:\n"
        "            inc_out = self._inc.forecast(history)\n"
        "        try:\n"
        "            art_out = self._art.forecast(history, future=future)\n"
        "        except TypeError:\n"
        "            art_out = self._art.forecast(history)\n"
        "        targets = list(self.spec.get('targets') or [])\n"
        "        n_h = len(self.spec.get('horizons') or [])\n"
        "        out = {}\n"
        "        for t in targets:\n"
        "            inc_seq = list((inc_out or {}).get(t) or [])\n"
        "            art_seq = list((art_out or {}).get(t) or [])\n"
        "            vals = []\n"
        "            for hi in range(n_h):\n"
        "                iv = float(inc_seq[hi]) if hi < len(inc_seq) else float('nan')\n"
        "                av = float(art_seq[hi]) if hi < len(art_seq) else float('nan')\n"
        "                if math.isfinite(iv) and math.isfinite(av):\n"
        "                    vals.append((1.0 - BLEND_W) * iv + BLEND_W * av)\n"
        "                elif math.isfinite(iv):\n"
        "                    vals.append(iv)\n"
        "                elif math.isfinite(av):\n"
        "                    vals.append(av)\n"
        "                else:\n"
        "                    vals.append(0.0)\n"
        "            out[t] = vals\n"
        "        return out\n"
    )
    (blend_dir / "predictor.py").write_text(code, encoding="utf-8")


def _acquired_resources_snapshot() -> dict[str, Any]:
    """Read the host ``AcquiredResourceRegistry`` safely (empty fallback if unavailable)."""

    try:
        from ..episodes.models import acquire as acquire_mod

        root_path = acquire_mod.acquired_models_root()
        reg = acquire_mod.AcquiredResourceRegistry(root_path)
        pkgs = reg.list_packages() if callable(getattr(reg, "list_packages", None)) else []
        models = reg.list_models() if callable(getattr(reg, "list_models", None)) else []
        return {
            "acquired_models_dir": str(root_path),
            "packages": [dict(p) for p in pkgs if isinstance(p, Mapping)],
            "models": [dict(m) for m in models if isinstance(m, Mapping)],
        }
    except Exception:
        configured = os.environ.get("ECOGYM_ACQUIRED_MODELS_DIR", "").strip()
        fallback_dir = str(Path(configured).expanduser()) if configured else str(ecogym_home() / "acquired_models")
        return {
            "acquired_models_dir": fallback_dir,
            "packages": [],
            "models": [],
        }


def _md_cell(value: Any, *, max_len: int = 120) -> str:
    text = " ".join(str(value or "").split()).replace("|", "\\|")
    return text[:max_len] if text else "—"


def render_acquired_resources_md(
    snapshot: Mapping[str, Any] | None = None,
    *,
    acquire_enabled: bool = True,
) -> str:
    """Render ``evidence/acquired_resources.md`` summarizing agent-acquired PyPI packages and HF weights."""

    snap = dict(snapshot) if snapshot is not None else _acquired_resources_snapshot()
    acq_dir = str(snap.get("acquired_models_dir") or "")
    pkgs = [item for item in (snap.get("packages") or ()) if isinstance(item, Mapping)]
    models = [item for item in (snap.get("models") or ()) if isinstance(item, Mapping)]

    lines = [
        "# 已动态获取的模型框架与权重（Agent-Driven Acquisition）",
        "",
        "- **原则**：系统不预装、不预下载任何外部基础模型权重；"
        "以下清单完全由智能体在调研与进化过程中按需自主决定并获取。",
        f"- **动态获取开关**：`{'开启' if acquire_enabled else '关闭'}`"
        f"（宿主机只读目录 `ECOGYM_ACQUIRED_MODELS_DIR`: `{acq_dir or '未设置'}`）。",
        "",
        "## 已安装的 PyPI 建模框架（`model-python`）",
        "",
    ]
    if pkgs:
        lines.extend([
            "| 包名 | 请求规格 | 已安装版本 | 获取理由 | 安装时间 |",
            "|---|---|---|---|---|",
        ])
        for pkg in pkgs:
            lines.append(
                f"| `{_md_cell(pkg.get('name') or pkg.get('spec'))}` "
                f"| `{_md_cell(pkg.get('spec') or pkg.get('name'))}` "
                f"| `{_md_cell(pkg.get('version') or 'unknown')}` "
                f"| {_md_cell(pkg.get('reason'), max_len=160)} "
                f"| {_md_cell(pkg.get('installed_at'), max_len=40)} |"
            )
    else:
        lines.append("（尚未动态安装额外 PyPI 建模框架。）")

    lines.extend([
        "",
        "## 已下载的 HuggingFace 模型权重（无网沙箱只读缓存）",
        "",
    ])
    if models:
        lines.extend([
            "| Repo ID | Revision | 本地路径 | 体积 (MB) | 文件数 | 获取理由 |",
            "|---|---|---|---|---|---|",
        ])
        for mod in models:
            rev = mod.get("resolved_revision") or mod.get("revision") or "default"
            size_mb = mod.get("size_mb")
            if size_mb is None and isinstance(mod.get("size_bytes"), (int, float)):
                size_mb = round(float(mod["size_bytes"]) / (1024.0 * 1024.0), 2)
            size_str = f"{float(size_mb):.2f}" if isinstance(size_mb, (int, float)) else "—"
            files_str = str(mod["files_count"]) if isinstance(mod.get("files_count"), int) else "—"
            lines.append(
                f"| `{_md_cell(mod.get('repo_id'))}` "
                f"| `{_md_cell(rev, max_len=48)}` "
                f"| `{_md_cell(mod.get('local_path'), max_len=160)}` "
                f"| {size_str} "
                f"| {files_str} "
                f"| {_md_cell(mod.get('reason'), max_len=160)} |"
            )
    else:
        lines.append("（尚未动态下载任何 HuggingFace 模型权重。）")

    lines.extend([
        "",
        "## 跨代复用与无网 GPU 沙箱离线加载指引",
        "",
        "- **优先复用，避免重复下载**：若上方已列出所需包或模型仓库，直接离线加载即可，无需再次调用 "
        "`install_model_package` 或 `download_model_weights`。",
        "- **无网沙箱内离线加载（重要：区分执行环境）**：",
        "  - `template/predictor.py` 主进程运行在轻量核心 `runtime.python` 中，**不直接安装 `model-python` "
        "动态包、也不直接挂载 `ECOGYM_ACQUIRED_MODELS_DIR`**；在 `predictor.py` 中可调用 "
        "`ecogym_models.list_acquired_models()` / `list_acquired_packages()` 查询元数据，"
        "但**实际导入动态安装包并离线加载权重**必须在隔离 `model-python` GPU/CPU 沙箱内完成——"
        "即通过 `ecogym_models.fit_custom_model` / `predict_custom_model`、Track-2 `model_def.py` "
        "或 `train_standalone_model(trainer_or_script=...)`（在这些隔离 `model-python` 沙箱内，可直接调用 "
        "`ecogym_models.acquired_model_path(repo_id)` 或读取 `os.environ['ECOGYM_ACQUIRED_MODELS_DIR']`，"
        "加载 HuggingFace 模型时务必传 `local_files_only=True`）。",
        "  - 在 `train_standalone_model(trainer_or_script=...)` 中，宿主已在 `config.json` 注入 "
        "`acquired_models_dir`、`acquired_models` 与 `acquired_packages`；"
        "若训练脚本使用了已获取的模型/包，建议在 `output/metrics.json` 中显式写明 "
        "`acquired_models` 与 `acquired_packages` 以便制品清单完整记录来源谱系。",
        "",
    ])
    return "\n".join(lines)


def _resolve_artifact_acquired_provenance(
    custom_metrics: Mapping[str, Any],
    config: Mapping[str, Any],
    script_text: str,
    model_def_text: str,
    snapshot: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Resolve acquired model & package provenance for ``ArtifactStore.save`` from trainer outputs or registry."""

    reg_models = [dict(m) for m in (snapshot.get("models") or ()) if isinstance(m, Mapping) and m.get("repo_id")]
    reg_models_by_id = {str(m["repo_id"]): m for m in reg_models}
    reg_pkgs = [dict(p) for p in (snapshot.get("packages") or ()) if isinstance(p, Mapping)]

    def _compact_model(entry: Mapping[str, Any]) -> dict[str, Any]:
        repo_id = str(entry.get("repo_id") or "").strip()
        base = dict(reg_models_by_id.get(repo_id) or {})
        merged = {**base, **{k: v for k, v in entry.items() if v not in (None, "")}}
        out: dict[str, Any] = {"repo_id": repo_id}
        for key in ("revision", "resolved_revision", "local_path", "size_bytes", "size_mb", "reason"):
            if merged.get(key) not in (None, ""):
                out[key] = merged[key]
        return out

    raw_declared_models = custom_metrics.get("acquired_models")
    if raw_declared_models is None:
        raw_declared_models = config.get("acquired_models")
    if isinstance(raw_declared_models, str) and raw_declared_models.strip():
        raw_declared_models = [raw_declared_models.strip()]
    resolved_models: list[dict[str, Any]] = []
    seen_model_keys: set[tuple[str, str]] = set()
    if isinstance(raw_declared_models, (list, tuple)):
        for item in raw_declared_models:
            if isinstance(item, str) and item.strip():
                comp = _compact_model({"repo_id": item.strip()})
            elif isinstance(item, Mapping) and str(item.get("repo_id") or "").strip():
                comp = _compact_model(item)
            else:
                continue
            key = (comp["repo_id"], str(comp.get("resolved_revision") or comp.get("revision") or ""))
            if key not in seen_model_keys:
                seen_model_keys.add(key)
                resolved_models.append(comp)
    else:
        combined_src = f"{script_text}\n{model_def_text}"
        matched: list[dict[str, Any]] = []
        for m in reg_models:
            rid = str(m.get("repo_id") or "")
            lpath = str(m.get("local_path") or "")
            dirname = Path(lpath).name if lpath else ""
            if (rid and rid in combined_src) or (dirname and dirname in combined_src):
                matched.append(_compact_model(m))
        if matched:
            resolved_models = matched
        elif reg_models and any(
            marker in combined_src
            for marker in (
                "ECOGYM_ACQUIRED_MODELS_DIR",
                "acquired_models_dir",
                "acquired_models",
                "acquired_model_path",
                "list_acquired_models",
            )
        ):
            resolved_models = [_compact_model(m) for m in reg_models]

    raw_declared_pkgs = custom_metrics.get("acquired_packages")
    if raw_declared_pkgs is None:
        raw_declared_pkgs = config.get("acquired_packages")
    if isinstance(raw_declared_pkgs, str) and raw_declared_pkgs.strip():
        raw_declared_pkgs = [raw_declared_pkgs.strip()]
    resolved_pkgs: list[str] = []
    seen_pkgs: set[str] = set()
    if isinstance(raw_declared_pkgs, (list, tuple)):
        for item in raw_declared_pkgs:
            if isinstance(item, str) and item.strip():
                spec = item.strip()[:160]
            elif isinstance(item, Mapping):
                spec = str(item.get("spec") or item.get("name") or "").strip()[:160]
            else:
                continue
            if spec and spec not in seen_pkgs:
                seen_pkgs.add(spec)
                resolved_pkgs.append(spec)
    else:
        combined_src = f"{script_text}\n{model_def_text}"
        low_src = combined_src.lower()
        for p in reg_pkgs:
            name = str(p.get("name") or "").strip()
            spec = str(p.get("spec") or name).strip()
            if not spec:
                continue
            variants = {v for v in (name.lower(), name.lower().replace("-", "_")) if v}
            if (
                any(re.search(rf"(?<![a-z0-9_]){re.escape(v)}(?![a-z0-9_])", low_src) for v in variants)
                and spec not in seen_pkgs
            ):
                seen_pkgs.add(spec)
                resolved_pkgs.append(spec)
        if not resolved_pkgs and reg_pkgs and any(
            marker in combined_src for marker in ("acquired_packages", "list_acquired_packages")
        ):
            for p in reg_pkgs:
                spec = str(p.get("spec") or p.get("name") or "").strip()
                if spec and spec not in seen_pkgs:
                    seen_pkgs.add(spec)
                    resolved_pkgs.append(spec)

    return resolved_models, resolved_pkgs


class EvolverTools:
    def __init__(self, *, root: Path, incumbent: Harness, names: Sequence[str], tag: str, smoke: Bench,
                 runtime: Runtime, limits: Limits, forbidden: Sequence[str], deadline: float,
                 usage: Callable[[], dict[str, Any]], event: Callable[[str, dict[str, Any]], None],
                 generation: int, cancel: threading.Event | None = None, pinned: bool = False,
                 others: Sequence[Bench] = (), archived: dict[str, Harness] | None = None,
                 known: dict[str, str] | None = None, workers: int = 4, method_research: str = "internal",
                 method_registry: MethodRegistry | None = None, stagnant_rounds: int = 0,
                 dead_ends: Sequence[dict[str, Any]] = (),
                 local_selection: str = DEFAULT_LOCAL_SELECTION, stage_prefix: str = "",
                 shared_judged: dict[tuple[Any, ...], dict[str, dict[str, Any]]] | None = None,
                 shared_evals: dict[tuple[Any, ...], dict[str, Any]] | None = None,
                 paradigm_switch_slots: Iterable[str] = (),
                 clean_slate_slots: Iterable[str] = (),
                 deadline_fn: Callable[[], float | None] | None = None,
                 playbook_dead_ends: Sequence[Mapping[str, Any]] = (),
                 relay_stage: int | None = None,
                 fast_track_active: bool = False,
                 model_context: Any | None = None,
                 model_acquire_enabled: bool | None = None,
                 suite_gates: SuiteGates | None = None,
                 incumbent_episode_probe_rate: float | None = None,
                 web_search: bool = False,
                 agent_local_baseline: Mapping[str, float] | None = None,
                 bootstrap_mode: bool = False,
                 bootstrap_frontier: Sequence[Mapping[str, Any]] = (),
                 force_template_only: bool = False,
                 bootstrap_probe_floor: float | None = None,
                 stepping_stone_labels: Iterable[str] = (),
                 stepping_stone_digests: Iterable[str] = (),
                 frontier_local_scores: Mapping[str, float] | None = None,
                 excluded_frontier_digests: Iterable[str] = (),
                 artifact_family_map: Mapping[str, str] | None = None,
                 ) -> None:
        """``pinned``: the run fixes the episodes' model, so a candidate's ``[agent].model`` is never used.

        A changed template runs on ``smoke``'s local check (it must finish there) and on each of ``others``
        (the other training tasks; problems there are warnings), ``workers`` tasks at a time (``check_workers``).
        ``archived`` are the versions a candidate may be reset to (label -> harness); ``known`` the behavior
        digests the loop would not run again (-> label); ``dead_ends`` the failed candidates a new one is warned
        against repeating (``dead_ends``)."""

        self.root = root
        self.opened = clock.now()
        self.dead_ends = tuple(dead_ends)
        self.playbook_dead_ends = tuple(playbook_dead_ends)
        self.relay_stage = relay_stage
        self.fast_track_active = bool(fast_track_active or force_template_only)
        self.force_template_only = bool(force_template_only)
        self.bootstrap_mode = bool(bootstrap_mode)
        self.bootstrap_frontier: tuple[dict[str, Any], ...] = tuple(
            dict(entry) for entry in (bootstrap_frontier or ()) if isinstance(entry, Mapping)
        )
        self._active_stepping_stone_labels: set[str] = {
            str(lbl) for lbl in (stepping_stone_labels or ()) if str(lbl)
        }
        self._active_stepping_stone_digests: set[str] = {
            str(dig) for dig in (stepping_stone_digests or ()) if str(dig)
        } | {
            str(entry["digest"])
            for entry in self.bootstrap_frontier
            if entry.get("digest")
        }
        self._archive_tpl_lines: dict[str, set[str]] = {}
        raw_boot_floor = finite_float(bootstrap_probe_floor)
        self.bootstrap_probe_floor: float | None = (
            max(0.0, min(1.0, raw_boot_floor)) if raw_boot_floor is not None else None
        )
        self.agent_local_baseline: dict[str, float] = {
            str(tid): float(val)
            for tid, raw_val in (agent_local_baseline or {}).items()
            if (val := finite_float(raw_val)) is not None
        }
        self.suite_gates = suite_gates
        self.incumbent_episode_probe_rate: float | None = (
            max(0.0, min(1.0, float(incumbent_episode_probe_rate)))
            if isinstance(incumbent_episode_probe_rate, (int, float))
            and not isinstance(incumbent_episode_probe_rate, bool)
            and math.isfinite(float(incumbent_episode_probe_rate))
            else None
        )
        self.workers = check_workers(workers)
        self.cancel = cancel
        self.pinned = pinned
        self._models: dict[str, str] = {}  # model reference -> why it cannot run ("" when it can)
        self.work = root / "work"
        self.incumbent = incumbent
        self.archived = dict(archived or {})
        self.known = dict(known or {})
        self.bases: dict[str, str] = {}  # candidate -> archive label it was last reset to
        self._base_scopes: dict[str, str] = {}  # candidate -> "full" or "template"
        self._upgraded_backtests: set[str] = set()
        self._seeded_behaviors: dict[str, str] = {}  # host-seeded stepping-stone initial behavior digests
        self._reset_epochs: dict[str, int] = {}  # per-candidate monotonic reset counter to drop stale checks
        # candidate -> its added lines (against the incumbent, against its base) at its latest check
        self._edits: dict[str, tuple[set[str], set[str]]] = {}
        self._scalar_only: dict[str, bool] = {}
        self._template_sigs: dict[str, tuple[str, ...] | None] = {}
        self._template_digests: dict[str, str] = {}
        self._template_means: dict[str, float] = {}
        # Tracks all checked templates (even when non-template files also changed) for functional orthogonality checks
        self._checked_template_digests: dict[str, str] = {}
        self._checked_template_families: dict[str, frozenset[str]] = {}
        self._checked_template_sigs: dict[str, tuple[str, ...]] = {}
        self._validated: set[str] = set()
        self.stagnant_rounds = max(0, int(stagnant_rounds))
        self.clean_slate_slots: set[str] = set(clean_slate_slots)
        self.paradigm_switch_slots: set[str] = set(paradigm_switch_slots) | self.clean_slate_slots
        self.local_selection = local_selection
        self.stage_prefix = str(stage_prefix)
        self.names = tuple(names)
        self.tag = tag
        self.smoke = smoke
        self.others = tuple(others)
        self.runtime = runtime
        self.limits = limits
        self.forbidden = tuple(forbidden)
        self.deadline = deadline
        self._deadline_fn = deadline_fn
        self.usage = usage
        self.event = event
        self.generation = generation
        self.checks: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._counter = 0
        self._incumbent_smoke: dict[str, dict[str, Any]] | None = None  # the incumbent template's checks, once
        self._incumbent_pre_smoke: dict[str, dict[str, Any]] | None = None  # incumbent on calibration_pre (lazy)
        self._incumbent_probes: dict[str, dict[str, Any]] | None = None  # incumbent counterfactual probes (lazy)
        self._archive_smokes: dict[str, dict[str, dict[str, Any]]] = {}
        self._incumbent_lock = threading.Lock()  # held while it is judged
        self._check_lock = threading.Lock()  # serialize parallel check_candidate calls to prevent N×M judge contention
        self._screen_lock = threading.Lock()  # one screen_templates call at a time: each already judges several tasks
        self._screened: float = 0.0  # variants screened in this session (fractional under scope="fast")
        self._shared_judged = shared_judged
        self._shared_evals = shared_evals
        self._local_evals: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._partial_evals: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._judged: dict[tuple[str, tuple[str, ...]], dict[str, dict[str, Any]]] = {}
        self._judged_pre: dict[tuple[str, tuple[str, ...]], dict[str, dict[str, Any]]] = {}
        self._variant_seconds: list[float] = []  # how long each screened variant took (awake time)
        self.method_research = method_research
        self.method_registry = method_registry
        self.method_records: list[dict[str, Any]] = []
        self.method_probes: list[dict[str, Any]] = []
        self.model_context = model_context
        self._model_acquire_override = model_acquire_enabled
        self._blackbox_audit_cache: dict[tuple[str, tuple[str, ...]], tuple[list[str], list[str]]] = {}
        self._model_tool_seconds_total: float = 0.0
        self._model_devices_used: set[str] = set()
        self._telemetry_local = threading.local()
        self._artifact_family_map: dict[str, str] = {
            str(k).strip().lower(): str(v).strip()
            for k, v in (artifact_family_map or {}).items()
            if k and v
        }
        self.frontier_local_scores: dict[str, float] = {
            str(lbl): float(sc)
            for lbl, raw_sc in (frontier_local_scores or {}).items()
            if (sc := finite_float(raw_sc)) is not None
        }
        excluded_f_digests = {str(d) for d in (excluded_frontier_digests or ()) if d}
        self._excluded_frontier_digests: frozenset[str] = frozenset(excluded_f_digests)
        if self._shared_judged is not None and self.archived:
            init_benches = self._all_benches()
            if init_benches:
                init_bench_digs = tuple(b.digest for b in init_benches)
                init_mt_dig = self._model_tools_digest()
                init_inc_dig = getattr(self.incumbent, "digest", "")
                for f_lbl, f_h in sorted(self.archived.items()):
                    f_dig = str(getattr(f_h, "digest", "") or "")
                    if (
                        str(f_lbl) in self.frontier_local_scores
                        or f_dig == init_inc_dig
                        or (f_dig and f_dig in excluded_f_digests)
                    ):
                        continue
                    f_root = getattr(f_h, "root", None)
                    if not isinstance(f_root, Path) or not (f_root / "template" / "predictor.py").is_file():
                        continue
                    with contextlib.suppress(OSError):
                        f_skey = smoke_cache_key(
                            LOCAL_STAGE,
                            template_digest(f_root / "template"),
                            init_bench_digs,
                            self.limits,
                            model_tools_digest=init_mt_dig,
                        )
                        f_reps = self._shared_judged.get(f_skey)
                        if (
                            isinstance(f_reps, Mapping)
                            and not _smoke_reports_have_gate_failure(f_reps)
                            and all(b.task.id in f_reps for b in init_benches)
                        ):
                            f_scs = [
                                sc
                                for b in init_benches
                                if isinstance(f_reps.get(b.task.id), Mapping)
                                and f_reps[b.task.id].get("status") == "ok"
                                and (sc := finite_float(f_reps[b.task.id].get("score"))) is not None
                            ]
                            if len(f_scs) == len(init_benches):
                                self.frontier_local_scores[str(f_lbl)] = float(sum(f_scs) / len(f_scs))
        self.web_search = bool(web_search)
        self._acquire_md_lock = threading.Lock()
        # set when the session ends: the tools refuse, and template checks still running stop
        self.closing = threading.Event()
        self._judge_cancel: Any = self.closing  # bounded cancel once the session is over
        if self._model_tools_enabled():
            ev_dir = self.work / "evidence"
            if ev_dir.is_dir() and not (ev_dir / "train_prefix_schema.json").exists():
                with contextlib.suppress(Exception):
                    _write_train_prefix_schema_preview(ev_dir, self._all_benches())

    def _effective_bootstrap_probe_floor(self) -> float | None:
        """Progressive probe pre-screening floor active during ``bootstrap_mode``."""

        if not bool(getattr(self, "bootstrap_mode", False)):
            return None
        boot_floor = getattr(self, "bootstrap_probe_floor", None)
        if boot_floor is not None:
            return boot_floor
        min_rate = finite_float(getattr(getattr(self, "suite_gates", None), "min_probe_pass_rate", None))
        if min_rate is None:
            return None
        return round(min(min_rate, max(BOOTSTRAP_PROBE_FLOOR_MIN, min_rate - BOOTSTRAP_PROBE_FLOOR_OFFSET)), 4)

    def _evaluate_screen_probe_gate(
        self,
        cand_task_probes: Mapping[str, Mapping[str, Any] | None],
        *,
        ref_probes: Mapping[str, Mapping[str, Any]] | None,
        ref_reports: Mapping[str, Mapping[str, Any]] | None,
    ) -> Any:
        """Evaluate probe gate for screening/check_candidate, honoring ``bootstrap_probe_floor`` in bootstrap."""

        suite_gates = getattr(self, "suite_gates", None)
        boot_floor = self._effective_bootstrap_probe_floor()
        if boot_floor is not None and suite_gates is not None and bool(getattr(suite_gates, "require_probes", False)):
            if is_dataclass(suite_gates):
                boot_gates: Any = replace(suite_gates, min_probe_pass_rate=boot_floor)
            else:
                boot_gates = SimpleNamespace(
                    require_probes=True,
                    min_probe_pass_rate=boot_floor,
                    probe_regression_tol=getattr(suite_gates, "probe_regression_tol", 0.02),
                )
            return evaluate_probe_gate(
                cand_task_probes,
                boot_gates,
                incumbent_probes=None,
                incumbent_pass_rate=boot_floor,
                min_required_rate=boot_floor,
            )
        eff_ref_probes, eff_inc_rate = _resolve_probe_gate_incumbent(
            ref_probes,
            suite_gates,
            getattr(self, "incumbent_episode_probe_rate", None),
            ref_reports=ref_reports,
            fast_track=bool(getattr(self, "fast_track_active", False)),
        )
        return evaluate_probe_gate(
            cand_task_probes,
            suite_gates,
            incumbent_probes=eff_ref_probes,
            incumbent_pass_rate=eff_inc_rate,
        )

    def _model_tools_enabled(self) -> bool:
        ctx = getattr(self, "model_context", None)
        return bool(ctx is not None and getattr(ctx, "enabled", False))

    def _model_acquire_enabled(self) -> bool:
        if not self._model_tools_enabled():
            return False
        override = getattr(self, "_model_acquire_override", None)
        if override is not None:
            return bool(override)
        cfg = getattr(getattr(self, "model_context", None), "config", None)
        return bool(getattr(cfg, "model_acquire_enabled", True))

    def _refresh_acquired_resources_md(self) -> Path | None:
        ev_dir = self.work / "evidence"
        try:
            ev_dir.mkdir(parents=True, exist_ok=True)
            path = ev_dir / "acquired_resources.md"
            path.write_text(
                render_acquired_resources_md(acquire_enabled=self._model_acquire_enabled()),
                encoding="utf-8",
            )
            return path
        except OSError:
            return None

    def _model_tools_digest(self) -> str:
        if not self._model_tools_enabled():
            return ""
        return str(getattr(self.model_context, "digest", "") or "")

    def _artifact_store(self) -> ArtifactStore:
        store_obj = getattr(self.model_context, "artifacts", None) if self.model_context is not None else None
        return store_obj if isinstance(store_obj, ArtifactStore) else ArtifactStore()

    def _allowed_model_ids(self) -> set[str]:
        if not self._model_tools_enabled():
            return set()
        return {
            mid for mid in ALL_MODEL_TOOLS
            if self.model_context.is_model_allowed(mid)
        }

    def close(self) -> None:
        """The session has ended: every tool refuses from now on and running template checks stop. The host's own
        final checks (``collect``) run afterwards, stopped only by the run's cancel."""

        self.closing.set()

    def _open(self) -> None:
        if self.closing.is_set():
            raise ToolError("the session has ended")

    def catalog(self) -> list[Tool]:
        tools = [
            Tool("task_info", "剩余时间与 token，以及每个候选最近一次检查的结果。",
                 {"type": "object", "properties": {}}, self.task_info),
            Tool("check_candidate",
                 "按宿主的规则检查一个候选：能否加载、是否超出限制、是否含有训练任务的专有名称、相对在任版本改了哪些文件；"
                 "模板代码有改动时，在每个训练任务的本地检验期上按裁判协议实际运行模板程序（第一个任务上要正常完成，"
                 "其他任务上的问题作为提醒）。模板和这次会话里检查或试过的某个模板完全相同时，直接用那次的结果。"
                 "最终运行哪些候选以宿主在会话结束后的同样检查为准。",
                 {"type": "object", "required": ["name"],
                  "properties": {"name": {"type": "string", "enum": list(self.names)}}},
                 self.check_candidate),
            Tool("screen_templates",
                 "批量试模板：variants/ 下每个目录是一个完整的 template/ 副本（含 predictor.py），"
                 "在训练任务的本地检验期上按裁判协议运行并与在任版本比较，返回每个变体的平均分、平均增益、"
                 "与在任的误差相关性 err_corr、分组增益 group_gains/group_split、双折前滚增益 walk_forward_gain，"
                 "以及在 calibration_pre 上严格因果拟合权重并在 calibration_uq 上评估的"
                 "纯样本外凸融合增益 blend_uq_gain。"
                 "支持两级筛选：scope=\"fast\" 按每个数据集组确定性抽取 1 个代表任务并同时跑 pre+uq（仅扣按比例配额），"
                 "适合每代快速迭代 3–5 轮原型/调参/堆叠；scope=\"full\"（默认）在全部训练任务上验证并双轨晋级"
                 "（Top-3 正增益 + Top-2 低 err_corr 正交变体，哪怕单模型略负）做 pre 复折与因果凸融合评估。"
                 f"每次最多 {SCREEN_LIMIT} 个、每个会话最多 {SCREEN_TOTAL} 个等价全量配额，"
                 f"同时运行 {self.workers} 个任务；内容和本次试过完全相同的变体自动复用缓存。"
                 "只用本地检验期，不涉及隐藏期。",
                 {"type": "object", "required": ["variants"],
                  "properties": {
                      "variants": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                                   "maxItems": SCREEN_LIMIT},
                      "scope": {
                          "type": "string",
                          "enum": ["fast", "full"],
                          "description": (
                              "fast=每数据集组1代表任务快筛(跑pre+uq、按比例扣配额)；full=全训练任务验证(默认)"
                          ),
                      },
                  }},
                 self.screen_templates),
            Tool("reset_candidate",
                 "把一个候选目录重置为在任版本（base 为 incumbent）或 archive/ 里某个以往版本的副本。"
                 "scope 默认为 full（整包替换）；若只想从早期跨运行存档迁移 template/ 代码而保留当前在任版本的 "
                 "instructions.md、skills/、memory/lessons.md、hooks/、[agent] 及新版 ecotk/backtest.py，"
                 "请传 scope=\"template\"。比较对象始终是在任版本；与以往比较过的版本内容完全相同的候选不会运行。",
                 {"type": "object", "required": ["name", "base"],
                  "properties": {"name": {"type": "string", "enum": list(self.names)},
                                 "base": {"type": "string", "enum": ["incumbent", *self.archived]},
                                 "scope": {
                                     "type": "string",
                                     "enum": ["full", "template"],
                                     "description": "full=整包重置；template=仅替换 template/ 代码并保留在任指令层",
                                 }}},
                 self.reset_candidate),
            Tool("note", "记下关于怎样改进 Harness 的经验、发现或无效方向，供以后各代参考。",
                 {"type": "object", "required": ["kind", "text"],
                  "properties": {"kind": {"type": "string", "enum": list(NOTE_KINDS)}, "text": {"type": "string"}}},
                 self.note),
            Tool("ask_expert", "给领域专家留言。不会立即回答，请继续工作；回答会出现在以后的证据里。",
                 {"type": "object", "required": ["question"],
                  "properties": {"question": {"type": "string"}, "context": {"type": "string"}}},
                 self.ask_expert),
        ]
        if self.method_research != "internal":
            tools.append(classical_reference_tool((self.smoke, *self.others), check_open=self._open,
                                                  extra=self._clock_hint))
            tools.append(Tool("record_method", "记录你考察的公开方法、可核验来源、取舍和本地试验依据。"
                              "direct=原方法，adapt=移植思路，skip=不采用；要归因到候选时填 candidate。",
                              {"type": "object", "required": ["source", "name", "decision", "rationale"],
                               "properties": {
                                   "source": {
                                       "type": "string",
                                       "description": (
                                           "纯 HTTP(S) 链接（不要附加括号或作者说明，如 https://arxiv.org/abs/2205.13504）"
                                       ),
                                   },
                                   "name": {"type": "string", "description": "公开方法名称"},
                                   "decision": {"type": "string", "enum": list(METHOD_DECISIONS)},
                                   "rationale": {"type": "string", "description": "取舍依据与本地检验结论"},
                                   "candidate": {"type": "string", "enum": list(self.names)},
                                   "digest": {"type": "string",
                                              "description": "仅当调用了 probe_method 时填其返回的 64 位十六进制哈希；"
                                                             "否则留空不填"},
                               }}, self.record_method))
            if self.method_registry is not None:
                tools.append(Tool("probe_method", "用你找到的公开来源 URL 精确匹配宿主预先审核的方法。"
                                  "匹配多个版本时补填 digest。只在训练任务本地检验期比较；如填 variant，把"
                                  "固定版本的适配器放进 variants/ 的新目录，供你检查或修改。不下载或安装软件。",
                                  {"type": "object", "required": ["source"], "properties": {
                                      "source": {"type": "string"}, "digest": {"type": "string"},
                                      "variant": {"type": "string"}}}, self.probe_method))
        if self._model_tools_enabled():
            cfg = getattr(self.model_context, "config", None)
            pretrained_on = bool(getattr(cfg, "model_pretrained_enabled", False))
            training_on = bool(getattr(cfg, "model_training_enabled", True))
            acquire_on = self._model_acquire_enabled()
            list_desc = (
                "列出本轮 Mode B 已启用的开源预训练预测模型（TSFM/TabFM）、因果/独立训练器、"
                "制品库中已有独立模型制品、已动态获取的包/权重，以及本代剩余的独立模型训练次数预算。"
                if pretrained_on
                else (
                    "列出本轮 Mode B 自主建模算子环境（硬件/CUDA 状态）、可用内置因果训练器、"
                    "制品库中已有自训模型制品、已按需获取的开源框架/本地权重清单，以及本代剩余的独立模型训练次数预算"
                    "（零预下载任何模型权重）。"
                    if acquire_on
                    else (
                        "列出本轮 Mode B 自主建模算子环境（硬件/CUDA 状态）、可用内置因果训练器、"
                        "制品库中已有自训模型制品，以及本代剩余的独立模型训练次数预算（零预下载基座权重）。"
                    )
                )
            )
            tools.append(
                Tool(
                    "list_model_tools",
                    list_desc,
                    {"type": "object", "properties": {}},
                    self.list_model_tools,
                )
            )
            if acquire_on:
                tools.append(
                    Tool(
                        "install_model_package",
                        "在宿主机侧受控按需向隔离 `model-python` 环境安装开源 PyPI 建模框架/依赖"
                        "（严格 PEP 508 校验，拒绝 CLI 参数/URL/本地路径/覆盖核心包，"
                        "且锁定已有 CUDA PyTorch 版本不降级）。"
                        "系统不预装任何特定模型包；请先根据调研证据（web_search / METHOD_RESEARCH.md）与 "
                        "`evidence/acquired_resources.md` 自主决定是否安装，切勿重复安装已存在的包。"
                        "安装记录会写入账本（evolver_resource_acquired）并更新 `evidence/acquired_resources.md`。",
                        {
                            "type": "object",
                            "required": ["packages"],
                            "properties": {
                                "packages": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "minItems": 1,
                                    "maxItems": 8,
                                    "description": (
                                        "待安装的 PyPI PEP 508 包规格列表（最多 8 个，如 ['pkg>=1.0']；"
                                        "禁止以 '-' 开头、URL、git+ 或本地路径）"
                                    ),
                                },
                                "reason": {
                                    "type": "string",
                                    "description": "可选：依据调研证据选择安装这些包的简明理由",
                                },
                            },
                        },
                        self.install_model_package,
                    )
                )
                tools.append(
                    Tool(
                        "download_model_weights",
                        "在宿主机侧受控按需从 HuggingFace 下载公开模型权重至无网沙箱只读共享目录"
                        "（`ECOGYM_ACQUIRED_MODELS_DIR`），供后续在隔离 GPU 沙箱内通过 `local_files_only=True` "
                        "离线加载、封装、微调、校准或集成（训练与推理沙箱全程无网且绝不接触 HF_TOKEN）。"
                        "系统不预下载任何权重；请先检查 `evidence/acquired_resources.md` 避免重复下载，"
                        "仅按调研证据下载所需仓库与文件模式（如 `allow_patterns=['*.safetensors', '*.json']`）。"
                        "下载记录会写入账本（evolver_resource_acquired）并更新 `evidence/acquired_resources.md`。",
                        {
                            "type": "object",
                            "required": ["repo_id"],
                            "properties": {
                                "repo_id": {
                                    "type": "string",
                                    "description": "HuggingFace 公开仓库 ID（严格 `owner/repo` 格式）",
                                },
                                "revision": {
                                    "type": "string",
                                    "description": "可选：分支、标签或 commit SHA（留空使用默认修订）",
                                },
                                "allow_patterns": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": (
                                        "可选：仅下载匹配的相对文件 glob 列表（如 ['*.safetensors', '*.json']）"
                                    ),
                                },
                                "ignore_patterns": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "可选：排除的相对文件 glob 列表（如 ['*.bin', '*.msgpack']）",
                                },
                                "reason": {
                                    "type": "string",
                                    "description": "可选：依据调研证据选择下载该权重的简明理由",
                                },
                            },
                        },
                        self.download_model_weights,
                    )
                )
            if pretrained_on:
                tools.append(
                    Tool(
                        "probe_pretrained_model",
                        "在训练任务的本地双折（calibration_pre + calibration_uq）上快速探测一个已启用的开源预训练模型"
                        "（同时预热全行因果缓存，含已知未来协变量的时序任务默认开启 use_known_future=True），"
                        "返回单模型平均增益、各任务摘要、与在任模板的误差相关性 err_corr，"
                        "以及严格在 calibration_pre 拟合权重并在 calibration_uq 评估的"
                        "纯样本外因果凸融合增益 blend_uq_gain。",
                        {
                            "type": "object",
                            "required": ["model_id"],
                            "properties": {
                                "model_id": {"type": "string", "description": "已启用的开源预训练模型 ID"},
                                "params": {"type": "object", "description": "可选模型推理参数字典"},
                                "scope": {
                                    "type": "string",
                                    "enum": ["fast", "full"],
                                    "description": "fast=每组1代表任务快筛（默认）；full=全部训练任务",
                                },
                            },
                        },
                        self.probe_pretrained_model,
                    )
                )
            if training_on:
                tools.append(
                    Tool(
                        "train_standalone_model",
                        "严格仅使用各训练任务的 calibration_fit_prefix（绝不接触 calibration_pre/uq/封存/留出任务）"
                        "独立训练一个模型制品（内置训练器或工作区内自定义无网 .py 脚本），"
                        "以无 pickle 安全格式写入制品库"
                        "（自定义 .py 脚本源码自动以只读 trainer_source.py 归档并于下代落盘至 evidence/trainers/），"
                        "成功时自动在 calibration_pre/calibration_uq 上做严格样本外评测与反事实探针评估，"
                        "发射 evolver_model_trained 并将量化指标（含 device_used/inference_track/wf/err_corr/"
                        "blend_wf/probe_pass_rate）持久化至 evidence/model_artifacts.md；"
                        "失败/超时时发射 evolver_model_train_failed 避坑记录并自动回滚训练配额。"
                        "受 model_training_enabled、model_max_trains_per_gen 与 model_train_seconds 护栏管控。\n"
                        "【自定义 .py 训练脚本契约（ecogym.prefix-data/2）】：编写前请先读只读预览 "
                        "`evidence/train_prefix_schema.json`（仅来自 `calibration_fit_prefix`，零隐藏/验证期泄漏）。"
                        "宿主通过隔离环境 `model-python -I -B trainer.py --data-dir <dir> --output-dir <dir> "
                        "--config <path>` 启动（同时设置环境变量 "
                        "`ECOGYM_TRAIN_DATA_DIR`/`ECOGYM_TRAIN_OUTPUT_DIR`/`ECOGYM_TRAIN_CONFIG`）；"
                        "**无网络且禁止 `import ecogym`**"
                        "（仅可用标准库、numpy/scipy/torch/torchdiffeq/"
                        "lightgbm/xgboost/catboost/safetensors/onnx 等）。"
                        "`<data-dir>/manifest.json` 格式为 "
                        "`{\"schema\":\"ecogym.prefix-data/2\",\"tasks\":[{\"task_id\",\"stage\","
                        "\"step\",\"columns\",\"future_columns\",\"has_future\",\"has_segment_id\","
                        "\"spec\",\"rows\",\"npz\"}]}`。\n"
                        "⚠ **五大高频契约红线**："
                        "(1) 类型区别：`<data-dir>/manifest.json` 中 `task['columns']` 是 **`list[str]`**，"
                        "而 `task['spec']['columns']` 与 `model_def.predict(..., spec)` 中 `spec['columns']` 是 "
                        "**`list[dict]`**（每项 `{\"name\": str, \"role\": str, ...}`），切勿混用；"
                        "(2) `model_def.predict(weights_path, arrays, manifest, spec)` 收到的 `manifest` 是**制品清单**"
                        "（含 `name`/`kind`/`config`/`feature_schema`/`train_tasks`，**不含 `'tasks'` 键**），"
                        "不是 `<data-dir>/manifest.json`；"
                        "(3) 维度区别：训练 `task_XXX.npz['fit_future']` 是 "
                        "**3D float64 `(rows, max_h, len(future_columns))`**"
                        "（越界步严格为 NaN），而推理 `model_def.predict()` 中 `arrays['future']` 是 "
                        "**2D float64 `(max_h, len(spec['known_future_columns']))`**"
                        "（无已知未来列时可能缺省/为 None）；"
                        "(4) 分段/面板边界：若 `task['has_segment_id']=true`，`task_XXX.npz` 含 1D int64 `segment_id`"
                        "（推理时传 `arrays['segment_id']`），**构造滞后与 `t+h` 标签时严禁跨 `segment_id` 边界**；"
                        "(5) 多任务异构：套件内不同任务的目标数、列数与未来列数可能各不相同，"
                        "严禁直接 `np.vstack` 不定宽特征矩阵（请按角色/目标通道池化或显式对齐填充）。\n"
                        "每个 `task_XXX.npz` 含 `time`（1D int64）、`values`（2D float64，与 `task['columns']` 对齐），"
                        "以及可选 `fit_future`（3D float64）与 `segment_id`（1D int64）。\n"
                        "【双轨无 pickle 导出契约】：向 `<output-dir>` 写入：\n"
                        "- **轨 1（`.onnx`）**：导出标准计算图 `.onnx` 权重文件"
                        "（可选 `config.output_kind='forecasts'`），"
                        "由宿主 `onnxruntime` 缓存推理并自动完成 OOF+探针评测；\n"
                        "- **轨 2（`model_def.py` + `.safetensors`/`.npz`）**：复杂物理/ODE/状态空间架构可附带纯前向 "
                        "`model_def.py`（定义 `predict(weights_path, arrays, manifest, spec)`；"
                        "宿主评测端始终传入 `arrays['history_tail']`/`arrays['values']`"
                        "（2D `(T_tail, len(spec['columns']))`，"
                        "默认上下文长度按 `season_steps` 与 `horizons` 动态推导，可用 `config.context_length` 调整）、"
                        "`arrays['time']`（1D int64 步坐标，与训练 `d['time']` 一致）、"
                        "`arrays['history_len']`（1D int64 当前因果历史总行数）、"
                        "可选 `arrays['segment_id']`（1D int64）及可选 `arrays['future']`（2D `(max_h, C_fut)`））"
                        "与 `.safetensors`/`.npz` 权重，"
                        "宿主在无网降权沙箱内执行前向并在所有不同任务 Schema 上运行 `dry_run` 与自动 OOF+探针评测；\n"
                        "- 禁止 `.pkl`/`.pt`/`.pth`/`.joblib`；强烈建议在 `<output-dir>/metrics.json` 中记录 "
                        "`device_used`（`cuda`/`cpu`）、`train_loss`/`val_loss`/`best_epoch`/`early_stopped`。",
                        {
                            "type": "object",
                            "required": ["name", "kind", "trainer_or_script"],
                            "properties": {
                                "name": {"type": "string", "description": "领域无关的制品名称（禁止含任务/领域词）"},
                                "kind": {
                                    "type": "string",
                                    "description": (
                                        "开放制品类型标识（如 custom_tide / custom_ode / custom_neural / "
                                        "tabular_regressor / sequence_forecaster / residual_forecaster）"
                                    ),
                                },
                                "trainer_or_script": {
                                    "type": "string",
                                    "description": (
                                        "工作区相对 .py 自定义训练脚本路径（接收 --data-dir / --output-dir / --config，"
                                        "禁止 import ecogym）或内置训练器 ID（如 lightgbm / catboost / tabm / "
                                        "realmlp / patchtst_revin / dlinear_revin / itransformer_revin / "
                                        "timexer_revin / mirnn_masked / nsm_ude_pulse / builtin_ridge_mlp）"
                                    ),
                                },
                                "feature_schema": {
                                    "type": "object",
                                    "description": (
                                        "可选特征与推理契约（Track-2 `model_def.py` 制品可声明 `context_length`，"
                                        "始终接收 `history_tail`/`values`/`time`/`history_len`/`segment_id`/`future` "
                                        "与 `spec`，不要为 Track-2 脚本传 `input_mode='tabular'`；"
                                        "`input_mode='sequence'|'tabular'` 仅用于 Track-1 `.onnx` 或内置训练器；"
                                        "内置训练器支持 `channel_independent=False` 走共享列交集、`exog_columns` 等）"
                                    ),
                                },
                                "config": {"type": "object", "description": "可选训练超参数字典"},
                                "eval_scope": {
                                    "type": "string",
                                    "enum": ["fast", "full"],
                                    "description": (
                                        "fast=按组抽样（含 OOD/代表任务）样本外评测（默认）；"
                                        "full=全训练任务"
                                    ),
                                },
                                "parent_artifact_digest": {
                                    "type": "string",
                                    "description": (
                                        "可选：基于历史制品（如 evidence/trainers/ 中旧训练脚本或旧超参）迭代优化时，"
                                        "传入父制品的完整或前缀 digest 以记录跨代训练谱系"
                                    ),
                                },
                                "optimization_note": {
                                    "type": "string",
                                    "description": (
                                        "可选：简述本次训练或迭代优化的核心假设/改动"
                                        "（特征/损失/正则/结构/超参），记录于清单与 evidence/model_artifacts.md"
                                    ),
                                },
                                "control_blind": {
                                    "type": "boolean",
                                    "description": (
                                        "可选：是否在训练与自动评测前结构性屏蔽 `arrays['future']` 中全部 "
                                        "`role='action'` 未来列。"
                                        "自定义 `.py` 脚本、内置表格训练器（`lightgbm`/`catboost`/`xgboost`/"
                                        "`tabm`/`realmlp`）"
                                        "与内置未来条件序列训练器（`dlinear_revin`/`itransformer_revin`/"
                                        "`timexer_revin`/`mirnn_masked`/`nsm_ude_pulse`）"
                                        "在含未来控制列的任务上**默认 `false`**；"
                                        "仅无未来控制头的通道独立序列训练器（如 `patchtst_revin`）默认 `true`。"
                                        "设为 `true` 时单跑动作反事实探针记为 N/A，应重点依据 `blend_uq_score`、"
                                        "`blend_probe_pass_rate` 与掩码融合诊断违例率决策。"
                                        "⚠ 警告：设为 `true` 时宿主会在 `model_def.predict()` 看到输入前清零 "
                                        "`arrays['future']` 的 action 列；若 `model_def.py` 需要读取 `future` 控制列"
                                        "（如机制控制项 + 控制盲残差 `g`），必须传 `control_blind=false` "
                                        "并在模型内隔离 `g` 输入（否则 `dry_run` 触发 `control_blind_conflict` 阻断）。"
                                    ),
                                },
                            },
                        },
                        self.train_standalone_model,
                    )
                )
        if (self.web_search or self._model_acquire_enabled()) and not web_search_disabled():
            tools.extend(_registry_search_tools(check_open=self._open, extra=self._clock_hint))
        return tools

    def search_hf_hub(
        self,
        query: str = "",
        *,
        pipeline_tag: str = "",
        repo_id: str = "",
        limit: int = 5,
    ) -> dict[str, Any]:
        """Structured HuggingFace Hub registry search (delegates directly to ``ecogym.episodes.search``)."""

        self._open()
        return _execute_search_hf_hub(
            query=query,
            pipeline_tag=pipeline_tag,
            repo_id=repo_id,
            limit=limit,
            extra=self._clock_hint,
        )

    def search_pypi(
        self,
        package_name: str = "",
        *,
        query: str = "",
        limit: int = 5,
    ) -> dict[str, Any]:
        """Structured PyPI package metadata/search lookup (delegates directly to ``ecogym.episodes.search``)."""

        self._open()
        return _execute_search_pypi(
            package_name=package_name,
            query=query,
            limit=limit,
            extra=self._clock_hint,
        )

    def _current_deadline(self) -> float:
        if self._deadline_fn is not None:
            resolved = self._deadline_fn()
            if resolved is not None:
                return float(resolved)
        return self.deadline

    def _clock_hint(self, *, with_reminders: bool = False) -> dict[str, Any]:
        cur_deadline = self._current_deadline()
        left = max(0.0, cur_deadline - clock.now())
        hint: dict[str, Any] = {"minutes_left": round(left / 60, 1)}
        if with_reminders and left <= REMIND_SHARE * max(0.0, cur_deadline - self.opened):
            hint["reminders"] = self.reminders()
        return hint

    def task_info(self) -> dict[str, Any]:
        return {**self._clock_hint(with_reminders=True), **self.usage(),
                "candidates": {name: {"ok": item["ok"], "problems": item["problems"]} if (item := self.checks.get(name))
                               else "not checked yet" for name in self.names}}

    def reminders(self) -> list[str]:
        """What is still to do on each candidate, for ``task_info`` once ``REMIND_SHARE`` of the time is left: a
        candidate the session never checked may fail the host's final check, and one without a proposal leaves
        the next generations only a placeholder (until 0.6.0 it was not run at all)."""

        found = []
        for name in self.names:
            item = self.checks.get(name)
            if item is None:
                found.append(f"候选 {name} 还没有用 check_candidate 检查")
            elif not item["ok"]:
                found.append(f"候选 {name} 的检查没有通过：{(item['problems'] or [''])[0][:200]}")
            prop_raw = _read_text(self.work / "proposals" / f"{name}.md", PROPOSAL_LIMIT)
            if len(_proposal_body_text(prop_raw)) < PROPOSAL_MIN:
                found.append(f"proposals/{name}.md 还没有写：没写时宿主只能用摘要和改动文件生成占位提案")
        return found or ["每个候选都已检查通过、写了提案；剩下的时间可以复查提案或记笔记（note）"]

    def _evals_store(self) -> dict[tuple[Any, ...], dict[str, Any]]:
        return self._shared_evals if self._shared_evals is not None else self._local_evals

    def _all_benches(self) -> list[Bench]:
        return [self.smoke, *self.others] if self.smoke is not None else []

    def _stage_benches(self, stage: str) -> list[Bench]:
        all_benches = self._all_benches()
        if stage == PRE_LOCAL_STAGE:
            return [b for b in all_benches if calibration_pre_stage(b) is not None]
        return all_benches

    def _clear_candidate_cache(self, name: str) -> None:
        """Drop per-candidate inspection caches (caller must hold ``self._lock``)."""

        self._edits.pop(name, None)
        self._scalar_only.pop(name, None)
        self._template_sigs.pop(name, None)
        self._template_digests.pop(name, None)
        self._template_means.pop(name, None)
        self._checked_template_digests.pop(name, None)
        self._checked_template_families.pop(name, None)
        self._checked_template_sigs.pop(name, None)

    def _fast_benches(self) -> list[Bench]:
        """Deterministically pick OOD-inclusive representative benches per ``task.dataset`` group for ``scope='fast'``.

        Always includes at least one base task AND at least one sliced/OOD task (``':' in task.id``) per group
        whenever a group contains sliced/OOD tasks (so 4-task ``base + OOD`` suites run all 4 tasks, and larger
        cross-domain suites never permanently exclude OOD tasks via ``sorted[0]``). Also includes the worst
        deficit task in a group when ``agent_local_baseline`` or cached incumbent scores show a material gap.
        Plain non-OOD groups without a baseline gap keep 1 representative task per group.
        """

        all_benches = self._all_benches()
        if not all_benches:
            return []
        by_group: dict[str, list[Bench]] = {}
        for bench in all_benches:
            grp = str(getattr(bench.task, "dataset", "") or base_id(bench.task.id))
            by_group.setdefault(grp, []).append(bench)
        inc_smoke = self._incumbent_smoke if isinstance(self._incumbent_smoke, Mapping) else {}
        agent_ref = self.agent_local_baseline if isinstance(self.agent_local_baseline, Mapping) else {}
        picked: list[Bench] = []
        for grp in sorted(by_group):
            members = sorted(by_group[grp], key=lambda b: b.task.id)
            base_members = [b for b in members if ":" not in str(b.task.id)]
            sliced_members = [b for b in members if ":" in str(b.task.id)]
            group_picked: list[Bench] = []
            seen_ids: set[str] = set()

            def _add(
                b_item: Bench,
                _seen: set[str] = seen_ids,
                _dst: list[Bench] = group_picked,
            ) -> None:
                tid = str(b_item.task.id)
                if tid not in _seen:
                    _seen.add(tid)
                    _dst.append(b_item)

            _add(base_members[0] if base_members else members[0])

            if sliced_members:
                def _ood_priority(b_item: Bench) -> tuple[int, float, str]:
                    tid = str(b_item.task.id)
                    inc_sc = finite_float((inc_smoke.get(tid) or {}).get("score"))
                    ref_sc = finite_float(agent_ref.get(tid))
                    if inc_sc is not None and ref_sc is not None:
                        return (0, inc_sc - ref_sc, tid)
                    if inc_sc is not None:
                        return (1, inc_sc, tid)
                    if ref_sc is not None:
                        return (2, -ref_sc, tid)
                    return (3, 0.0, tid)

                _add(min(sliced_members, key=_ood_priority))
                if len(all_benches) <= 4:
                    for b_rem in members:
                        _add(b_rem)

            worst_gap_bench: Bench | None = None
            worst_gap_val = -abs(ANCHORING_RISK_GAP_THRESHOLD)
            for b_item in members:
                tid = str(b_item.task.id)
                if tid in seen_ids:
                    continue
                inc_sc = finite_float((inc_smoke.get(tid) or {}).get("score"))
                ref_sc = finite_float(agent_ref.get(tid))
                gap = (inc_sc - ref_sc) if (inc_sc is not None and ref_sc is not None) else None
                if gap is not None and gap < worst_gap_val - 1e-9:
                    worst_gap_val = gap
                    worst_gap_bench = b_item
                elif inc_sc is not None and inc_sc < -1e-6 and worst_gap_bench is None:
                    worst_gap_bench = b_item
            if worst_gap_bench is not None:
                _add(worst_gap_bench)

            picked.extend(group_picked)
        return picked

    @staticmethod
    def _task_group_map(benches: Sequence[Bench]) -> dict[str, str]:
        return {b.task.id: str(getattr(b.task, "dataset", "") or base_id(b.task.id)) for b in benches}

    def _incumbent_template_digest(self) -> str | None:
        if self.incumbent is None:
            return None
        template = self.incumbent.root / "template"
        if not (template / "predictor.py").is_file():
            return None
        with contextlib.suppress(OSError):
            return template_digest(template)
        return None

    def _get_cached_evals(
        self,
        stage: str,
        tpl_digest: str | None,
        benches: Sequence[Bench],
        *,
        allow_subset: bool = False,
    ) -> dict[str, Any] | None:
        """Retrieve cached Evaluation objects for ``(stage, tpl_digest, benches)`` with zero extra judging.

        Refreshes LRU order on hits so incumbent evaluations are never evicted prematurely mid-session.
        When ``allow_subset=True``, falls back to merging any cached subset evaluations (e.g. from
        ``screen_templates(scope="fast")``) matching the same ``(stage, tpl_digest, limits)`` and benches.
        """

        if not tpl_digest or not benches:
            return None
        store_map = self._evals_store()
        mt_dig = self._model_tools_digest()
        exact_key = smoke_cache_key(
            stage, tpl_digest, tuple(b.digest for b in benches), self.limits, model_tools_digest=mt_dig
        )
        with self._lock:
            found = store_map.get(exact_key)
            if found is not None:
                store_map[exact_key] = store_map.pop(exact_key)
                return dict(found)
            full_benches = self._stage_benches(stage)
            if full_benches and len(full_benches) != len(benches):
                full_key = smoke_cache_key(
                    stage, tpl_digest, tuple(b.digest for b in full_benches), self.limits, model_tools_digest=mt_dig
                )
                full_found = store_map.get(full_key)
                if full_found is not None:
                    store_map[full_key] = store_map.pop(full_key)
                    sliced = {b.task.id: full_found[b.task.id] for b in benches if b.task.id in full_found}
                    if len(sliced) == len(benches):
                        return sliced
            partial = self._partial_evals.get(exact_key)
            if partial:
                return dict(partial)
            if allow_subset:
                target_ids = {b.task.id for b in benches}
                target_digs = {b.digest for b in benches}
                lim_key = (
                    self.limits.fit_seconds,
                    self.limits.forecast_seconds,
                    self.limits.total_seconds,
                    self.limits.max_error_share,
                )
                expected_len = 5 if mt_dig else 4
                merged: dict[str, Any] = {}
                for mapping in (store_map, self._partial_evals):
                    for key, val in mapping.items():
                        if (
                            isinstance(key, tuple)
                            and len(key) == expected_len
                            and key[0] == stage
                            and key[1] == tpl_digest
                            and key[3] == lim_key
                            and (not mt_dig or key[4] == mt_dig)
                            and set(key[2]).issubset(target_digs)
                        ):
                            for tid, ev in val.items():
                                if tid in target_ids and tid not in merged:
                                    merged[tid] = ev
                if merged:
                    return merged
        return None

    def _effective_artifact_family_map(self) -> dict[str, str]:
        """Merge session-initial artifact family map with any newly trained artifacts in ``ArtifactStore``."""

        afm = dict(self._artifact_family_map)
        if self.model_context is not None and getattr(self.model_context, "artifacts", None) is not None:
            store_afm, _ = _build_artifact_family_and_lineage(model_context=self.model_context)
            afm.update(store_afm)
        return afm

    def _extract_families(
        self,
        template_dir: Path | None,
        *,
        require_used: bool = True,
        runtime_reports: Mapping[str, Any] | None = None,
    ) -> frozenset[str]:
        return _extract_model_families_resolved(
            template_dir,
            require_used=require_used,
            runtime_reports=runtime_reports,
            artifact_family_map=self._effective_artifact_family_map(),
        )

    def _incumbent_model_families(self) -> frozenset[str]:
        if self.incumbent is None:
            return frozenset()
        inc_root = getattr(self.incumbent, "root", None)
        if not isinstance(inc_root, Path):
            return frozenset()
        inc_tpl = inc_root / "template"
        inc_dig = self._incumbent_template_digest() if inc_tpl.is_dir() else None
        inc_reps = self._any_cached_template_reports(inc_dig) if inc_dig else None
        return self._extract_families(inc_tpl, require_used=True, runtime_reports=inc_reps)

    @staticmethod
    def _dead_end_family_escaped(
        item: Mapping[str, Any],
        cand_families: Iterable[str] | None,
        *,
        template_changed: bool = True,
        incumbent_families: Iterable[str] | None = None,
    ) -> bool:
        """True when a template-edited candidate introduces a live ML family absent from dead end and incumbent."""

        if not template_changed or "families" not in item or item.get("families") is None:
            return False
        cand_fam_set = {str(f) for f in (cand_families or ()) if f}
        if not cand_fam_set:
            return False
        item_fams = {str(f) for f in (item.get("families") or ()) if f}
        inc_fams = {str(f) for f in (incumbent_families or ()) if f}
        return bool(cand_fam_set - item_fams - inc_fams)

    @staticmethod
    def _dead_end_targeted_repair(
        item: Mapping[str, Any],
        *,
        cand_probe_pass_rate: float | None = None,
        cand_max_violation_rate: float | None = None,
        cand_min_group_local: float | None = None,
        violation_cap: float | None = None,
        template_changed: bool = True,
    ) -> str | None:
        """Return a human-readable reason if the new candidate measurably repaired a key failure of ``item``."""

        if not template_changed:
            return None
        old_pr = finite_float(item.get("probe_pass_rate"))
        cand_pr = finite_float(cand_probe_pass_rate)
        if old_pr is not None and cand_pr is not None and cand_pr >= old_pr + DEAD_END_REPAIR_PROBE_GAIN - 1e-9:
            return f"反事实探针通过率显著修复（{old_pr:.1%} → {cand_pr:.1%}）"
        old_vr = finite_float(item.get("max_violation_rate"))
        cand_vr = finite_float(cand_max_violation_rate)
        if old_vr is not None and cand_vr is not None:
            eff_cap = finite_float(violation_cap)
            cap = eff_cap if eff_cap is not None else 0.0
            if old_vr > cap + 1e-9 and cand_vr <= cap + 1e-9:
                return f"物理/约束违例率修复达标（{old_vr:.2%} → {cand_vr:.2%} ≤ {cap:.2%}）"
        old_mgl = finite_float(item.get("min_group_local"))
        cand_mgl = finite_float(cand_min_group_local)
        if (
            old_mgl is not None
            and cand_mgl is not None
            and cand_mgl >= old_mgl + DEAD_END_REPAIR_MIN_GROUP_GAIN - 1e-9
        ):
            return f"最差数据组本地得分显著修复（{old_mgl:+.4f} → {cand_mgl:+.4f}）"
        return None

    def _dead_end_soft_exempt_reason(
        self,
        name: str,
        item: Mapping[str, Any],
        mine: set[str],
        *,
        template_changed: bool = True,
    ) -> str | None:
        """Return a soft-warning downgrade reason when hard dead-end blocking would create a false Catch-22.

        Downgrades (keeping a soft warning) when:
        1. ``item`` is an active stepping-stone / frontier ancestor (including any slot's starting base);
        2. ``mine`` carries genuinely new non-template workflow edits (``skills/``, ``notes/``,
           ``instructions.md``, ``hooks/``, ``memory/``) sitting on top of a shared template scaffold;
        3. Cold-start template relaxation (aligned with ``_overlap_score``): the incumbent is still naive
           (local mean <= ``COLD_START_NAIVE_LOCAL_SCORE``) and the candidate adds substantive net-new
           template lines on top of the shared scaffold (rather than repeating the dead end verbatim).
        """

        del name
        lbl = str(item.get("label") or "")
        dig = str(item.get("digest") or "")
        with self._lock:
            active_base_labels = set(self.bases.values())
        if (
            (lbl and (lbl in self._active_stepping_stone_labels or lbl in active_base_labels))
            or (dig and dig in self._active_stepping_stone_digests)
        ):
            return "该历史版本属于当前活跃踏脚石/前沿祖先，仅保留软提醒"

        dead_lines = item.get("lines") or set()
        mine_non_tpl = {
            ln for ln in mine
            if not ln.startswith("template/") and not ln.startswith("harness.toml:")
        }
        if mine_non_tpl:
            dead_non_tpl = {
                ln for ln in dead_lines
                if not ln.startswith("template/") and not ln.startswith("harness.toml:")
            }
            if not dead_non_tpl or edit_overlap(mine_non_tpl, dead_non_tpl) < HARD_DEAD_END_OVERLAP:
                return "包含全新的非模板工作流/指令/技能改动，共享底层模板骨架不作硬拦截"

        if template_changed and self.smoke is not None and self.incumbent is not None:
            mine_tpl = {ln for ln in mine if ln.startswith("template/")}
            dead_tpl = {ln for ln in dead_lines if ln.startswith("template/")}
            net_new_tpl = mine_tpl - dead_tpl
            if mine_tpl and len(net_new_tpl) >= max(15, int(0.15 * len(mine_tpl))):
                try:
                    inc_mean = self._reports_mean_score(self.incumbent_smoke())
                except Cancelled:
                    raise
                except Exception:
                    inc_mean = None
                if inc_mean is not None and inc_mean <= COLD_START_NAIVE_LOCAL_SCORE:
                    return (
                        f"当前仍处于朴素模板冷启动起点（本地均分 ≤ {COLD_START_NAIVE_LOCAL_SCORE:.2f}），"
                        f"且新增 {len(net_new_tpl)} 行实质增量模板改动，降级为软提醒放行"
                    )
        return None

    def dead_end_problems(
        self,
        name: str,
        *,
        mine: set[str] | None = None,
        cand_families: Iterable[str] | None = None,
        template_changed: bool = True,
        cand_probe_pass_rate: float | None = None,
        cand_max_violation_rate: float | None = None,
        cand_min_group_local: float | None = None,
        violation_cap: float | None = None,
    ) -> list[str]:
        """Under stagnation (``stagnant_rounds >= 1``), upgrade intra-run dead-end overlap >= 60% to hard rejection.

        Downgrades to a soft warning (instead of hard blocking) when:
        - ``item`` is an active stepping-stone / frontier ancestor, OR
        - ``mine`` introduces genuinely new non-template workflow edits on top of a shared template scaffold, OR
        - cold-start relaxation applies (naive incumbent + substantive net-new incremental template diff), OR
        - the new template-edited candidate introduces a genuinely new model family absent from the dead end, OR
        - post-judge local evaluation verifies a targeted repair (probe pass-rate +0.05, violation cleared to <= cap,
          or worst-group local score +0.03).
        """

        if self.stagnant_rounds < 1:
            return []
        if mine is None:
            with self._lock:
                mine = self._edits.get(name, (set(), set()))[1]
        if not mine:
            return []
        eff_cap = (
            violation_cap
            if violation_cap is not None
            else finite_float(getattr(getattr(self, "suite_gates", None), "max_diagnostic_violation_rate", None))
        )
        inc_fams = self._incumbent_model_families()
        problems: list[str] = []
        for item in self.dead_ends:
            same_run = bool(item.get("same_run", "-" not in str(item.get("label") or "")))
            if not same_run:
                continue
            share = edit_overlap(mine, item["lines"])
            if share >= HARD_DEAD_END_OVERLAP:
                if self._dead_end_soft_exempt_reason(
                    name, item, mine, template_changed=template_changed
                ):
                    continue
                if self._dead_end_family_escaped(
                    item, cand_families, template_changed=template_changed, incumbent_families=inc_fams
                ):
                    continue  # genuinely new model family sharing prior scaffolding stays a warning, not a hard block
                if self._dead_end_targeted_repair(
                    item,
                    cand_probe_pass_rate=cand_probe_pass_rate,
                    cand_max_violation_rate=cand_max_violation_rate,
                    cand_min_group_local=cand_min_group_local,
                    violation_cap=eff_cap,
                    template_changed=template_changed,
                ):
                    continue  # targeted repair of key failure downgrades hard rejection to soft warning
                problems.append(
                    f"停滞期重复死胡同硬拦截：候选 {name} 新增或改动的行有 {share:.0%} 与本次运行已失败的 "
                    f"{item['label']} 相同（Δ {item['delta']:+.4f}，{item['reason']}；"
                    f"上限 {HARD_DEAD_END_OVERLAP:.0%}）。"
                    "请彻底切换新特征来源或异构模型族，不要重复已失败补丁。"
                )
                break
        return problems

    def dead_end_warnings(
        self,
        name: str,
        *,
        mine: set[str] | None = None,
        is_scalar_only: bool | None = None,
        changes: Sequence[Mapping[str, Any]] = (),
        summary: str = "",
        proposal: str = "",
        cand_families: Iterable[str] | None = None,
        template_changed: bool = True,
        cand_probe_pass_rate: float | None = None,
        cand_max_violation_rate: float | None = None,
        cand_min_group_local: float | None = None,
        violation_cap: float | None = None,
    ) -> list[str]:
        """Warnings for the failed candidates (``dead_ends``) whose added lines mostly coincide with ``name``'s
        (relative to the version it started from), concept-level mechanism saturation alerts, and dynamic
        Playbook dead-end / overfit-trap warnings with explicit historical boundary conditions."""

        if mine is None or is_scalar_only is None:
            with self._lock:
                if mine is None:
                    mine = self._edits.get(name, (set(), set()))[1]
                if is_scalar_only is None:
                    is_scalar_only = self._scalar_only.get(name, False)
        eff_cap = (
            violation_cap
            if violation_cap is not None
            else finite_float(getattr(getattr(self, "suite_gates", None), "max_diagnostic_violation_rate", None))
        )
        inc_fams = self._incumbent_model_families()
        found = []
        for item in self.dead_ends:
            share = edit_overlap(mine, item["lines"])
            same_run = bool(item.get("same_run", "-" not in str(item.get("label") or "")))
            repair_reason = (
                self._dead_end_targeted_repair(
                    item,
                    cand_probe_pass_rate=cand_probe_pass_rate,
                    cand_max_violation_rate=cand_max_violation_rate,
                    cand_min_group_local=cand_min_group_local,
                    violation_cap=eff_cap,
                    template_changed=template_changed,
                )
                if share >= HARD_DEAD_END_OVERLAP
                else None
            )
            soft_exempt = (
                self._dead_end_soft_exempt_reason(
                    name, item, mine, template_changed=template_changed
                )
                if share >= HARD_DEAD_END_OVERLAP
                else None
            )
            if (
                self.stagnant_rounds >= 1
                and same_run
                and share >= HARD_DEAD_END_OVERLAP
                and not soft_exempt
                and not self._dead_end_family_escaped(
                    item, cand_families, template_changed=template_changed, incumbent_families=inc_fams
                )
                and not repair_reason
            ):
                continue  # already hard-rejected by dead_end_problems
            if share >= SIMILAR_EDITS:
                if soft_exempt:
                    found.append(
                        f"候选 {name} 与 {item['label']} 共享较多行（重叠 {share:.0%}，"
                        f"Δ {item['delta']:+.4f}，{item['reason']}）；{soft_exempt}。"
                    )
                elif repair_reason:
                    found.append(
                        f"候选 {name} 新增或改动的行有 {share:.0%} 与 {item['label']} 相同"
                        f"（Δ {item['delta']:+.4f}，{item['reason']}），但已验证定向修复：{repair_reason}，"
                        "已由硬拦截降级为软提醒；请在提案中写明定向修复依据。"
                    )
                else:
                    found.append(f"候选 {name} 新增或改动的行有 {share:.0%} 和 {item['label']} 相同。"
                                 f"{item['label']} 比较过、"
                                 f"没有采纳（Δ {item['delta']:+.4f}，{item['reason']}），同一个方向多半还是通不过："
                                 "换一个方向，或者在提案里写清这次有什么不同。")
        warned_mechs: set[str] = set()
        if len(found) < 3 and mine:
            sat = saturated_mechanisms(self.dead_ends)
            if sat and (len(mine) < 60 or is_scalar_only):
                for cid in sorted(classify_mechanisms(mine) & sat.keys()):
                    human_label, vers = sat[cid]
                    shown = "、".join(vers[:4])
                    warned_mechs.add(cid)
                    found.append(
                        f"机制饱和预警：候选 {name} 重复触及已连续失败 {len(vers)} 次的同类方向「{human_label}」"
                        f"（历史未通过：{shown}）。同族局部微调在强基线上极难跨过终审门槛，"
                        "建议参考 evidence/triage.md 与 evidence/innovations.md 改试跨目标耦合、状态门控或异构模型族。"
                    )
                    if len(found) >= 3:
                        break
        if len(found) < 3 and self.playbook_dead_ends and (mine or changes or proposal):
            spec = parse_hypothesis(proposal)
            profile = extract_change_profile(
                changes, summary=summary, proposal=proposal, hypothesis=spec, added_lines=mine
            )
            cand_tags = set(profile["mechanism_tags"]) - warned_mechs
            meaningful_falsif = has_meaningful_falsification(spec)
            for entry in self.playbook_dead_ends:
                entry_tags = set(entry.get("mechanism_tags") or ())
                if entry.get("mechanism_id"):
                    entry_tags.add(str(entry["mechanism_id"]))
                matched = sorted(cand_tags & entry_tags)
                if not matched:
                    continue
                warned_mechs.update(matched)
                cand_tags -= set(matched)
                refs = "、".join(
                    f"{r.get('cand')}({r.get('delta'):+.4f})"
                    for r in (entry.get("evidence_refs") or ())[-3:]
                    if isinstance(r, Mapping) and isinstance(r.get("delta"), (int, float))
                )
                is_inherited = bool(entry.get("inherited") or entry.get("status") == "inherited_provisional")
                if entry.get("category") == "overfit_trap":
                    kind_lbl = "跨运行历史反转陷阱（待本运行复核）" if is_inherited else "本地→隐藏期反转陷阱"
                else:
                    kind_lbl = "跨运行历史证伪方向（待本运行复核）" if is_inherited else "动态经验库已证伪方向"
                boundary_note = (
                    "（已检测到你在 falsification 中声明了破界条件，请确认本地双折验证无反转）"
                    if meaningful_falsif
                    else "；如确需重探，请在提案顶部 falsification 明示本次打破了哪条旧边界条件。"
                )
                found.append(
                    f"{kind_lbl}预警：候选 {name} 命中「{entry.get('title') or matched[0]}」"
                    f"（{entry.get('condition') or '历史多次未通过'}"
                    + (f"；历史证据：{refs}" if refs else "")
                    + f"）{boundary_note}"
                )
                if len(found) >= 3:
                    break
        return found[:3]

    def _next(self) -> int:
        with self._lock:
            self._counter += 1
            return self._counter

    def reset_candidate(self, name: str, base: str, scope: str = "full") -> dict[str, Any]:
        self._open()
        if name not in self.names:
            raise ToolError(f"name must be one of {list(self.names)}")
        if base != "incumbent" and base not in self.archived:
            raise ToolError(f"base must be incumbent or one of {list(self.archived)}")
        if scope not in ("full", "template"):
            raise ToolError("scope must be 'full' or 'template'")
        if bool(getattr(self, "force_template_only", False)) and base != "incumbent":
            scope = "template"
        source = self.incumbent if base == "incumbent" else self.archived[base]
        if scope == "template" and base != "incumbent":
            src_template = source.root / "template"
            if src_template.is_symlink() or not src_template.is_dir():
                raise ToolError(f"存档 {base} 不含 template/ 目录，无法按 scope='template' 重置")
        target = self.work / "candidates" / name
        upgraded_backtest = False
        hygiene_warnings: list[str] = []
        with self._lock:  # never two resets of one directory at once
            self._reset_epochs[name] = self._reset_epochs.get(name, 0) + 1
            _remove_path(target)
            if scope == "template" and base != "incumbent":
                upgraded_backtest = _transplant_template(self.incumbent, source, target)
            else:
                fork(source, target)
                if base != "incumbent":
                    hygiene_warnings = instruction_warnings(target, local_selection=self.local_selection)
            prepare_workspace_tree(target)
            if base == "incumbent":
                self.bases.pop(name, None)
                self._base_scopes.pop(name, None)
                self._upgraded_backtests.discard(name)
            else:
                self.bases[name] = base
                self._base_scopes[name] = scope
                if upgraded_backtest:
                    self._upgraded_backtests.add(name)
                else:
                    self._upgraded_backtests.discard(name)
            self._seeded_behaviors.pop(name, None)
            self.checks.pop(name, None)
            self._clear_candidate_cache(name)
            self._validated.discard(name)
            shutil.rmtree(self.root / "validated" / name, ignore_errors=True)
            with contextlib.suppress(OSError):
                (self.root / "validated" / f"{name}.proposal.md").unlink()
        out: dict[str, Any] = {
            "reset": True, "name": name, "base": base, "scope": scope, "digest": source.digest,
            "summary": source.summary, **self._clock_hint(),
            "message": (
                f"candidates/{name}/ 已保留在任版本的指令/技能/经验/[agent]，仅将 template/ 替换为 {base} 的代码"
                + ("（并自动保留支持 local_fit_end 因果截断的 ecotk/backtest.py）" if upgraded_backtest else "")
                + f"。请在它上面修改并在 proposals/{name}.md 写明起点。"
                if scope == "template" and base != "incumbent"
                else f"candidates/{name}/ 现在是 {base} 的副本。在它上面修改；改动和比较都相对在任版本计算，"
                     f"proposals/{name}.md 里写明从哪个版本出发、为什么。"
            ),
        }
        if upgraded_backtest:
            out["upgraded_backtest"] = True
        if hygiene_warnings:
            out["warnings"] = [
                *hygiene_warnings,
                f"提示：存档 {base} 含有早期运行的旧版指令或工具包；若只需迁移其模板模型，建议改调 "
                f"reset_candidate(name={name!r}, base={base!r}, scope='template')。",
            ]
        return out

    def _ref_summaries(self, name: str, *, base_label: str | None = None, use_current_base: bool = True) -> set[str]:
        """Reference summaries (incumbent and, if any, starting archive) that indicate an un-updated summary."""

        refs = {self.incumbent.summary.strip()}
        lbl = self.bases.get(name) if use_current_base else base_label
        if lbl and lbl in self.archived:
            refs.add(self.archived[lbl].summary.strip())
        refs.discard("")
        return refs

    def _archived_template_lines(self, label: str) -> set[str]:
        """Cached template-only added lines of ``self.archived[label]`` relative to ``self.incumbent``."""

        with self._lock:
            cached = self._archive_tpl_lines.get(label)
        if cached is not None:
            return cached
        arch = self.archived.get(label)
        if arch is None or self.incumbent is None:
            return set()
        try:
            lines = {
                ln for ln in edit_lines(arch.root, self.incumbent.root)
                if ln.startswith("template/")
            }
        except OSError:
            lines = set()
        with self._lock:
            self._archive_tpl_lines[label] = lines
        return lines

    def _infer_implicit_base(self, against_incumbent: set[str]) -> str | None:
        """Infer an archived stepping-stone / frontier base when copied into a candidate without ``reset_candidate``."""

        if not self.archived or self.incumbent is None:
            return None
        cand_tpl = {ln for ln in against_incumbent if ln.startswith("template/")}
        if len(cand_tpl) < 20:
            return None
        dead_digests = {str(d.get("digest") or "") for d in self.dead_ends if d.get("digest")}
        dead_labels = {str(d.get("label") or "") for d in self.dead_ends if d.get("label")}
        best: tuple[tuple[float, float], str] | None = None
        for lbl, arch in self.archived.items():
            if arch.digest == self.incumbent.digest:
                continue
            is_active_stone = (
                lbl in self._active_stepping_stone_labels
                or arch.digest in self._active_stepping_stone_digests
            )
            if not is_active_stone and (arch.digest in dead_digests or lbl in dead_labels):
                continue
            arch_tpl = self._archived_template_lines(lbl)
            if len(arch_tpl) < 20:
                continue
            shared = len(cand_tpl & arch_tpl)
            if shared < 15:
                continue
            containment = shared / len(arch_tpl)
            union = len(cand_tpl | arch_tpl)
            jaccard = (shared / union) if union > 0 else 0.0
            if containment >= 0.70 and (jaccard >= 0.45 or containment >= 0.80):
                rank = (containment, jaccard)
                if best is None or rank > best[0]:
                    best = (rank, lbl)
        return best[1] if best is not None else None

    def _edit_sets(
        self,
        name: str,
        root: Path,
        *,
        base_label: str | None = None,
        base_scope: str | None = None,
        upgraded_bt: bool | None = None,
        use_current_base: bool = True,
    ) -> tuple[set[str], set[str]]:
        """A candidate's added lines relative to the incumbent, and relative to the starting version it was reset
        to (accounting for ``scope='template'`` hybrids and implicit archived stepping-stone copies so unchanged
        scaffolding never pollutes overlap or dead-end checks)."""

        against_incumbent = edit_lines(root, self.incumbent.root)
        if use_current_base:
            with self._lock:
                base = self.bases.get(name)
                scope = self._base_scopes.get(name)
                upgraded = name in self._upgraded_backtests
        else:
            base, scope, upgraded = base_label, base_scope, bool(upgraded_bt)
        if not base or base not in self.archived:
            inferred = self._infer_implicit_base(against_incumbent)
            if inferred and inferred in self.archived:
                against_inf = edit_lines(root, self.archived[inferred].root)
                return against_incumbent, (against_inf & against_incumbent)
            return against_incumbent, against_incumbent
        if scope == "template":
            against_base_tpl = {
                line for line in edit_lines(root, self.archived[base].root)
                if line.startswith("template/")
            }
            if upgraded:
                against_base_tpl = {
                    line for line in against_base_tpl
                    if not line.startswith("template/ecotk/backtest.py:")
                } | {
                    line for line in against_incumbent
                    if line.startswith("template/ecotk/backtest.py:")
                }
            against_base_other = {line for line in against_incumbent if not line.startswith("template/")}
            return against_incumbent, against_base_tpl | against_base_other
        return against_incumbent, edit_lines(root, self.archived[base].root)

    def _current_edits(self, name: str) -> tuple[set[str], set[str]]:
        """Another candidate's edit sets as its directory stands now (copied without following links)."""

        folder = self.root / "checks" / f"{name}-peek-{self._next():03d}"
        try:
            with self._lock:
                copy_tree(self.work / "candidates" / name, folder)
                base_label = self.bases.get(name)
                base_scope = self._base_scopes.get(name)
                upgraded_bt = name in self._upgraded_backtests
            return self._edit_sets(
                name, folder, base_label=base_label, base_scope=base_scope,
                upgraded_bt=upgraded_bt, use_current_base=False,
            )
        except (HarnessError, OSError):
            return set(), set()
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def _is_incumbent_naive_local(self) -> bool:
        """True when incumbent local template mean is known to be naive (<= COLD_START_NAIVE_LOCAL_SCORE)."""

        if self.smoke is None or self.incumbent is None:
            return False
        if self._incumbent_smoke is not None:
            inc_mean = self._reports_mean_score(self._incumbent_smoke)
            return inc_mean is not None and inc_mean <= COLD_START_NAIVE_LOCAL_SCORE
        try:
            inc_mean = self._reports_mean_score(self.incumbent_smoke())
        except Cancelled:
            raise
        except Exception:
            return False
        return inc_mean is not None and inc_mean <= COLD_START_NAIVE_LOCAL_SCORE

    def _effective_overlap_base(self, name: str, against_incumbent: set[str]) -> str | None:
        """Return explicit starting base label or implicitly inferred archived stepping-stone base."""

        base = self.bases.get(name)
        if base:
            return base
        return self._infer_implicit_base(against_incumbent)

    def _net_ecotk_scaffold_overlap(self, first: set[str], second: set[str]) -> float | None:
        """Overlap net of shared ``template/ecotk/`` helper scaffold while incumbent is naive ``seed``.

        Returns ``None`` unless both candidates share substantial ``template/ecotk/`` scaffold lines
        AND both contain substantial template edits outside that shared scaffold (so twin clones
        that duplicate ``predictor.py`` or a whole ``ecotk/`` model module remain strictly blocked).
        """

        shared_ecotk = {ln for ln in (first & second) if ln.startswith("template/ecotk/")}
        if len(shared_ecotk) < 15:
            return None
        first_net = first - shared_ecotk
        second_net = second - shared_ecotk
        if min(len(first_net), len(second_net)) < 10:
            return None
        if not any(ln.startswith("template/") for ln in first_net) or not any(
            ln.startswith("template/") for ln in second_net
        ):
            return None
        if len(first_net) / max(1, len(first)) < 0.15 or len(second_net) / max(1, len(second)) < 0.15:
            return None
        if not self._is_incumbent_naive_local():
            return None
        return edit_overlap(first_net, second_net)

    def _overlap_score(self, name: str, other: str,
                       edits: dict[str, tuple[set[str], set[str]]]) -> tuple[float, float | None]:
        """Return (effective_overlap, own_overlap_if_same_base); skips unedited sibling directories.

        When siblings share an explicit OR implicitly inferred archived stepping-stone base, measures
        overlap relative to that shared archived base instead of diffing everything against 46L ``seed``.
        While incumbent is naive, also discounts shared ``template/ecotk/`` utility scaffolding whenever
        both candidates carry substantial independent template edits outside the shared scaffold.
        """

        mine = edits.get(name, (set(), set()))
        theirs = edits.get(other, (set(), set()))
        if not mine[1] or not theirs[1]:  # sibling has not been modified from its starting base yet
            return 0.0, None
        base = self._effective_overlap_base(name, mine[0])
        other_base = self._effective_overlap_base(other, theirs[0])
        if base and other_base == base:
            own = edit_overlap(mine[1], theirs[1])
            net = self._net_ecotk_scaffold_overlap(mine[1], theirs[1])
            eff = min(own, net) if net is not None else own
            return eff, eff
        raw = edit_overlap(mine[0], theirs[0])
        eff = raw
        if base != other_base:
            # Distinct starting ancestors — including cold-start asymmetric pairs where base=None (incumbent seed)
            # meets base=<archived> — share inherited scaffolding relative to the tiny seed template even when
            # their incremental edits are orthogonal. Containment over incremental edits blocks true clones
            # (where one copied the other's delta) while unblocking genuinely distinct incremental edits.
            mine_tpl = any(line.startswith("template/") for line in mine[1])
            their_tpl = any(line.startswith("template/") for line in theirs[1])
            if mine_tpl and their_tpl:
                denom = min(len(mine[1]), len(theirs[1]))
                inc_containment = (len(mine[1] & theirs[1]) / denom) if denom > 0 else 0.0
                eff = min(eff, inc_containment)
        net = self._net_ecotk_scaffold_overlap(mine[0], theirs[0])
        if net is not None:
            eff = min(eff, net)
        return eff, None

    def _template_overlap_eligible(
        self,
        name: str,
        other: str,
        edits: Mapping[str, tuple[set[str], set[str]]] | None,
    ) -> bool:
        """True only when both candidates modified ``template/`` and non-template cloning does not dominate overlap."""

        if edits is None:
            return True
        mine = edits.get(name)
        theirs = edits.get(other)
        if not mine or not theirs:
            return False
        base = self.bases.get(name)
        if base and self.bases.get(other) == base:
            mine_lines, their_lines = mine[1], theirs[1]
        else:
            mine_lines, their_lines = mine[0], theirs[0]
        mine_tpl = {line for line in mine_lines if line.startswith("template/")}
        their_tpl = {line for line in their_lines if line.startswith("template/")}
        if not mine_tpl or not their_tpl:
            return False
        mine_non = {
            line for line in mine_lines
            if not line.startswith("template/") and not line.startswith("harness.toml:")
        }
        their_non = {
            line for line in their_lines
            if not line.startswith("template/") and not line.startswith("harness.toml:")
        }
        if mine_non and their_non:
            non_shared = len(mine_non & their_non)
            tpl_shared = len(mine_tpl & their_tpl)
            if edit_overlap(mine_non, their_non) >= HARD_OVERLAP_EDITS and non_shared >= tpl_shared:
                return False
        return True

    def _functional_orthogonality(
        self,
        name: str,
        other: str,
        *,
        edits: Mapping[str, tuple[set[str], set[str]]] | None = None,
        use_collected: bool = False,
    ) -> tuple[bool, float | None, bool]:
        """Check whether two textually overlapping candidates are functionally distinct on local validation.

        Returns ``(is_orthogonal, err_corr, distinct_families)``. Only applies when both candidates modified
        ``template/`` (and non-template cloning does not dominate the overlap) so prompt/skill clones cannot
        bypass the gate and interactive ``check_candidate`` stays consistent with ``collect()``. When
        ``use_collected=False``, hashes live ``template/`` directories directly and checks both full and
        fast-screen evaluation caches without stale-cache spoofing.
        """

        if not self._template_overlap_eligible(name, other, edits):
            return False, None, False
        if use_collected:
            with self._lock:
                my_dig = self._checked_template_digests.get(name)
                other_dig = self._checked_template_digests.get(other)
                my_fams = self._checked_template_families.get(name, frozenset())
                other_fams = self._checked_template_families.get(other, frozenset())
        else:
            my_tpl = self.work / "candidates" / name / "template"
            other_tpl = self.work / "candidates" / other / "template"
            try:
                my_dig = template_digest(my_tpl) if (my_tpl / "predictor.py").is_file() else None
                other_dig = template_digest(other_tpl) if (other_tpl / "predictor.py").is_file() else None
            except (OSError, ValueError):
                return False, None, False
            my_fams = (
                self._extract_families(
                    my_tpl, require_used=True, runtime_reports=self._any_cached_template_reports(my_dig)
                )
                if my_dig
                else frozenset()
            )
            other_fams = (
                self._extract_families(
                    other_tpl, require_used=True, runtime_reports=self._any_cached_template_reports(other_dig)
                )
                if other_dig
                else frozenset()
            )
        if not my_dig or not other_dig or my_dig == other_dig:
            return False, None, False
        diff_fams = bool(my_fams and other_fams and my_fams != other_fams)
        all_benches = self._all_benches()
        my_evals = self._get_cached_evals(LOCAL_STAGE, my_dig, all_benches, allow_subset=not use_collected)
        other_evals = self._get_cached_evals(LOCAL_STAGE, other_dig, all_benches, allow_subset=not use_collected)
        corr = multi_task_error_correlation(my_evals, other_evals)
        if corr is None:
            # Interactive check order guard: when checking candidate ``name`` (already judged) before sibling
            # ``other`` has been judged/checked yet, do not deadlock solely due to check order; exact err_corr is
            # strictly enforced once ``other`` is checked and again during ``collect()``.
            if not use_collected and my_evals is not None and other_evals is None:
                with self._lock:
                    other_checked = (
                        other in self.checks and self._checked_template_digests.get(other) == other_dig
                    )
                if not other_checked:
                    return True, None, diff_fams
            return False, None, False
        is_orth = corr < FUNCTIONAL_ORTHOGONAL_ERR_CORR or (diff_fams and corr < FAMILY_ORTHOGONAL_ERR_CORR)
        return is_orth, corr, diff_fams

    @staticmethod
    def _reports_mean_score(reports: Mapping[str, Mapping[str, Any]] | None) -> float | None:
        if not reports:
            return None
        if all(item.get("status") == "no_template" for item in reports.values()):
            return 0.0
        scores = [
            float(val)
            for item in reports.values()
            if item.get("status") == "ok"
            and isinstance((val := item.get("score")), (int, float))
            and not isinstance(val, bool)
            and math.isfinite(float(val))
        ]
        return (sum(scores) / len(scores)) if scores else None

    def _cached_template_reports(self, tpl_digest: str | None) -> dict[str, dict[str, Any]] | None:
        if not tpl_digest:
            return None
        all_benches = self._all_benches()
        if not all_benches:
            return None
        bench_digs = tuple(b.digest for b in all_benches)
        shared_key = smoke_cache_key(
            LOCAL_STAGE, tpl_digest, bench_digs, self.limits, model_tools_digest=self._model_tools_digest()
        )
        with self._lock:
            reports = self._judged.get((tpl_digest, bench_digs))
            if reports is None and self._shared_judged is not None:
                reports = self._shared_judged.get(shared_key)
        return reports

    def _any_cached_template_reports(self, tpl_digest: str | None) -> dict[str, dict[str, Any]] | None:
        """Return cached local-stage reports for ``tpl_digest`` across full or fast-screen bench subsets."""

        reports = self._cached_template_reports(tpl_digest)
        if reports is not None or not tpl_digest:
            return reports
        fast_benches = self._fast_benches()
        if fast_benches:
            fast_digs = tuple(b.digest for b in fast_benches)
            fast_shared = smoke_cache_key(
                LOCAL_STAGE, tpl_digest, fast_digs, self.limits, model_tools_digest=self._model_tools_digest()
            )
            with self._lock:
                reports = self._judged.get((tpl_digest, fast_digs))
                if reports is None and self._shared_judged is not None:
                    reports = self._shared_judged.get(fast_shared)
            if reports is not None:
                return reports
        with self._lock:
            for (dig, _bdigs), reps in self._judged.items():
                if dig == tpl_digest and reps:
                    return reps
        return None

    def _cached_template_sig(self, tpl_digest: str | None) -> tuple[str, ...] | None:
        reports = self._cached_template_reports(tpl_digest)
        if reports is None:
            return None
        task_ids = [b.task.id for b in self._all_benches()]
        return _template_signature(reports, task_ids)

    def _cold_start_template_relaxation(
        self,
        name: str,
        other: str,
        *,
        edits: Mapping[str, tuple[set[str], set[str]]] | None,
        use_collected: bool = False,
    ) -> bool:
        """Downgrade textual scaffolding overlap to a soft warning while starting from a naive template.

        Whenever both candidates start from a naive template (local mean <= ``COLD_START_NAIVE_LOCAL_SCORE``,
        including Gen 2+ after 0 prior template adoptions), two genuinely different strong baselines (e.g., pure
        exogenous Ridge vs exogenous Ridge+HistGBDT) necessarily share most of their data/exogenous-alignment/refit
        scaffolding relative to the tiny naive seed template, inflating line overlap above ``HARD_OVERLAP_EDITS``.
        Identical predictions (``sig``), identical template trees, near-clonal siblings (``err_corr >=
        CLONAL_SIBLING_ERR_CORR`` with narrow score gap), strong starting bases (incumbent or Stage-1 leader > 0.05),
        and non-template prose clones remain strictly hard-rejected.
        """

        if not self._template_overlap_eligible(name, other, edits):
            return False
        if use_collected:
            with self._lock:
                my_dig = self._checked_template_digests.get(name)
                other_dig = self._checked_template_digests.get(other)
                my_sig = self._checked_template_sigs.get(name)
                other_sig = self._checked_template_sigs.get(other)
        else:
            my_tpl = self.work / "candidates" / name / "template"
            other_tpl = self.work / "candidates" / other / "template"
            try:
                my_dig = template_digest(my_tpl) if (my_tpl / "predictor.py").is_file() else None
                other_dig = template_digest(other_tpl) if (other_tpl / "predictor.py").is_file() else None
            except (OSError, ValueError):
                my_dig = other_dig = None
            with self._lock:
                my_sig = (
                    self._checked_template_sigs.get(name)
                    if my_dig and self._checked_template_digests.get(name) == my_dig
                    else None
                )
                other_sig = (
                    self._checked_template_sigs.get(other)
                    if other_dig and self._checked_template_digests.get(other) == other_dig
                    else None
                )
            if my_sig is None:
                my_sig = self._cached_template_sig(my_dig)
            if other_sig is None:
                other_sig = self._cached_template_sig(other_dig)
        if not my_dig or not other_dig or my_dig == other_dig:
            return False
        if my_sig is not None and other_sig is not None and my_sig == other_sig:
            return False
        all_benches = self._all_benches()
        my_evals = self._get_cached_evals(LOCAL_STAGE, my_dig, all_benches, allow_subset=not use_collected)
        if my_evals is None:
            return False
        other_evals = self._get_cached_evals(LOCAL_STAGE, other_dig, all_benches, allow_subset=not use_collected)
        if other_evals is None:
            return False
        common_tasks = sorted(set(my_evals) & set(other_evals))
        if not common_tasks:
            return False
        corr = multi_task_error_correlation(my_evals, other_evals)
        if corr is not None and corr >= CLONAL_SIBLING_ERR_CORR:
            my_reps = self._cached_template_reports(my_dig) or {}
            other_reps = self._cached_template_reports(other_dig) or {}
            my_scores: list[float] = []
            other_scores: list[float] = []
            for tid in common_tasks:
                mr = my_reps.get(tid)
                or_ = other_reps.get(tid)
                mv = mr.get("score") if isinstance(mr, Mapping) and mr.get("status") == "ok" else None
                ov = or_.get("score") if isinstance(or_, Mapping) and or_.get("status") == "ok" else None
                both_rep_scores = (
                    isinstance(mv, (int, float))
                    and not isinstance(mv, bool)
                    and math.isfinite(float(mv))
                    and isinstance(ov, (int, float))
                    and not isinstance(ov, bool)
                    and math.isfinite(float(ov))
                )
                if both_rep_scores:
                    m_val, o_val = float(mv), float(ov)
                else:
                    m_val, o_val = float(my_evals[tid].score()), float(other_evals[tid].score())
                if math.isfinite(m_val) and math.isfinite(o_val):
                    my_scores.append(m_val)
                    other_scores.append(o_val)
            my_mean = (sum(my_scores) / len(my_scores)) if my_scores else None
            other_mean = (sum(other_scores) / len(other_scores)) if other_scores else None
            if (
                my_mean is None
                or other_mean is None
                or abs(my_mean - other_mean) < CLONAL_SIBLING_SCORE_GAP
            ):
                return False
        # Cold-start asymmetric bases (base=None on naive incumbent vs base=<archived> strong template):
        # allow scaffolding overlap when verified prediction-error correlation is genuinely distinct (< 0.985).
        base_name = self.bases.get(name)
        base_other = self.bases.get(other)
        if bool(base_name) != bool(base_other) and self.smoke is not None and self.incumbent is not None:
            try:
                inc_mean_val = self._reports_mean_score(self.incumbent_smoke())
            except Cancelled:
                raise
            except Exception:
                inc_mean_val = None
            if (
                inc_mean_val is not None
                and inc_mean_val <= COLD_START_NAIVE_LOCAL_SCORE
                and corr is not None
                and corr < FAMILY_ORTHOGONAL_ERR_CORR
            ):
                return True
        checked_inc = False
        for cand in (name, other):
            base = self.bases.get(cand)
            if base:
                if base not in self.archived:
                    return False
                try:
                    ref_mean = self._reports_mean_score(self._archive_smoke(base))
                except Cancelled:
                    raise
                except Exception:
                    return False
            else:
                if checked_inc:
                    continue
                if self.smoke is None or self.incumbent is None:
                    return False
                try:
                    ref_mean = self._reports_mean_score(self.incumbent_smoke())
                except Cancelled:
                    raise
                except Exception:
                    return False
                checked_inc = True
            if ref_mean is None or ref_mean > COLD_START_NAIVE_LOCAL_SCORE:
                return False
        return True

    def similar(
        self,
        name: str,
        edits: dict[str, tuple[set[str], set[str]]],
        *,
        use_collected: bool = False,
    ) -> list[str]:
        """Warnings for the candidates of this round whose edits mostly coincide with ``name``'s."""

        found = []
        for other in self.names:
            if other == name:
                continue
            share, own = self._overlap_score(name, other, edits)
            if share < SIMILAR_EDITS:
                continue
            if share >= HARD_OVERLAP_EDITS:
                is_orth, corr, diff_fams = self._functional_orthogonality(
                    name, other, edits=edits, use_collected=use_collected
                )
                if is_orth:
                    if corr is not None:
                        fam_note = "且模型族不同" if diff_fams else ""
                        found.append(
                            f"候选 {name} 与 {other} 共享较多模板骨架代码（行重叠 {share:.0%}），"
                            f"但本地预测误差相关性仅 {corr:.3f}{fam_note}，属功能正交模型，已放行。"
                        )
                    else:
                        found.append(
                            f"候选 {name} 与 {other} 共享较多模板骨架代码（行重叠 {share:.0%}），"
                            f"{other} 尚未检查评估，暂放行；请随后调用 check_candidate({other!r}) 核验误差相关性。"
                        )
                    continue
                if self._cold_start_template_relaxation(
                    name, other, edits=edits, use_collected=use_collected
                ):
                    found.append(
                        f"冷启动放行提醒：候选 {name} 与 {other} 共享较多模板骨架代码（行重叠 {share:.0%}），"
                        f"因当前仍处于朴素模板冷启动起点（本地均分 ≤ {COLD_START_NAIVE_LOCAL_SCORE:.2f}），"
                        "已降级为软提醒放行以支持强基线成对对照（逐时刻预测完全一致或同质克隆仍会被拦截）。"
                    )
                    continue
            base = self._effective_overlap_base(name, edits.get(name, (set(), set()))[0])
            if own is not None and base:
                found.append(f"候选 {name} 和 {other} 都从 {base} 出发，在 {base} 之上各自的改动有 {own:.0%} 相同："
                             "两次比较测到的大部分是同一个方向，会分走同一代的检验力"
                             "（区间按候选数做 Bonferroni 调整）。请让其中一个换一个正交方向。")
            else:
                found.append(f"候选 {name} 和 {other} 新增或改动的行有 {share:.0%} 相同：两个候选的方向几乎一样，"
                             "会分走同一代的检验力（区间按候选数做 Bonferroni 调整），比较也说明不了哪个方向有效。"
                             "请让其中一个换一个正交方向，或者只保留一个。")
        return found

    def overlap_problems(
        self,
        name: str,
        edits: dict[str, tuple[set[str], set[str]]],
        *,
        use_collected: bool = False,
    ) -> list[str]:
        """Hard rejection problems when twin candidates exceed ``HARD_OVERLAP_EDITS`` (ShinkaEvolve novelty gate).

        Allows candidates that share common feature/profile scaffolding relative to a naive baseline when their
        verified local validation predictions are functionally orthogonal (``err_corr < 0.95``, or distinct model
        families with ``err_corr < 0.985``), or while starting from a naive template (local mean <= 0.05, including
        Gen 2+ after 0 prior template adoptions) where paired strong-baseline comparisons necessarily share
        exogenous/refit scaffolding (identical predictions ``sig``, near-clonal siblings ``err_corr >= 0.995``
        with narrow score gap, and non-template prose clones are still hard-rejected).
        """

        problems = []
        for other in self.names:
            if other == name:
                continue
            share, own = self._overlap_score(name, other, edits)
            if share >= HARD_OVERLAP_EDITS:
                is_orth, _, _ = self._functional_orthogonality(
                    name, other, edits=edits, use_collected=use_collected
                )
                if is_orth:
                    continue
                if self._cold_start_template_relaxation(
                    name, other, edits=edits, use_collected=use_collected
                ):
                    continue
                eff_base = self._effective_overlap_base(name, edits.get(name, (set(), set()))[0])
                scope = (f"在共同起点 {eff_base} 之上" if own is not None and eff_base
                         else "相对在任版本")
                problems.append(
                    f"候选 {name} 与 {other} {scope}的改动重叠度高达 {share:.0%}（≥ 硬上限 {HARD_OVERLAP_EDITS:.0%}）："
                    "两候选过于同构，白白拆分同一代 Bonferroni 检验力。请将一个候选改为正交方向"
                    "（如参考 evidence/innovations.md 引入新特征、异构模型族或分时距/分目标解耦建模）。"
                )
        return problems

    def inspect(self, name: str) -> tuple[dict[str, Any], Path | None]:
        """Check one candidate; the result and the normalized copy (None when it cannot be loaded)."""

        result, staging, _epoch, _raw_prop, _edit_pair, _sig = self._inspect(name)
        return result, staging

    def _inspect(
        self, name: str
    ) -> tuple[dict[str, Any], Path | None, int, str, tuple[set[str], set[str]] | None, tuple[str, ...] | None]:
        """Thread-safe candidate inspection guarded by per-candidate reset epochs."""

        if name not in self.names:
            raise ToolError(f"name must be one of {list(self.names)}")
        folder = self.root / "checks" / f"{name}-{self._next():03d}"
        staging, baseline = folder / "harness", folder / "baseline"
        meta = {
            "name": f"{self.tag}-g{self.generation}{self.stage_prefix}{name}",
            "parent": self.incumbent.digest,
            "author": "evolver",
        }
        try:
            with self._lock:
                epoch = self._reset_epochs.get(name, 0)
                base_label = self.bases.get(name)
                base_scope = self._base_scopes.get(name)
                upgraded_bt = name in self._upgraded_backtests
                seeded_beh = self._seeded_behaviors.get(name)
                raw_proposal = _read_text(self.work / "proposals" / f"{name}.md", PROPOSAL_LIMIT).strip()
                copy_tree(self.work / "candidates" / name, staging)
            ignored = sorted(item.name for item in staging.iterdir() if item.name not in LAYOUT)
            for item in ignored:  # nothing outside the harness layout reaches the inner agent; drop it
                path = staging / item
                shutil.rmtree(path) if path.is_dir() else path.unlink()
            harness = normalize(staging, **meta)
            normalize(fork(self.incumbent, baseline), **meta)  # same meta, so only real edits show in the diff
        except HarnessError as error:
            err_res = {"name": name, "ok": False, "status": "invalid", "template_only": False, "problems": [str(error)]}
            with self._lock:
                if self._reset_epochs.get(name, 0) == epoch:
                    self._clear_candidate_cache(name)
                    self.checks[name] = dict(err_res)
            return err_res, None, epoch, "", None, None
        problems = term_problems(staging, self.forbidden)
        problems.extend(target_stem_hardcoding_problems(staging, [b.task for b in self._all_benches()]))
        problems.extend(hook_problems(staging, self.runtime))
        model_tools_warnings: list[str] = []
        mt_scan = scan_harness_model_tools(staging)
        if not self._model_tools_enabled():
            if mt_scan.get("has_manifest") or mt_scan.get("imports_ecogym_models"):
                problems.append(
                    "当前为纯 Harness 模式（Mode A，model_tools_enabled=False），"
                    "禁止在候选 Harness 中包含 template/model_tools.json 或导入 ecogym_models；"
                    "请移除模型工具依赖或开启模型工具模式后再提交。"
                )
        else:
            allowed_models = self._allowed_model_ids()
            train_task_ids = [b.task.id for b in self._all_benches()]
            art_store = self._artifact_store()
            if mt_scan.get("has_manifest"):
                if mt_scan.get("manifest_error"):
                    problems.append(f"template/model_tools.json 格式错误：{mt_scan['manifest_error']}")
                else:
                    manifest_probs = validate_model_tools_manifest(
                        mt_scan["manifest"],
                        allowed_models=allowed_models,
                        require_artifacts=True,
                        allowed_tasks=train_task_ids,
                        require_prefix_stage=True,
                        store=art_store,
                    )
                    problems.extend(f"template/model_tools.json 校验失败：{p}" for p in manifest_probs)
                    for art_entry in (mt_scan["manifest"] or {}).get("artifacts") or ():
                        if not isinstance(art_entry, Mapping):
                            continue
                        art_dig = str(art_entry.get("digest") or "").strip()
                        if not art_dig:
                            continue
                        art_meta = art_store.get(art_dig)
                        fs = (art_meta or {}).get("feature_schema") if isinstance(art_meta, Mapping) else None
                        if isinstance(fs, Mapping) and (
                            bool(fs.get("column_specific"))
                            or (
                                isinstance(fs.get("columns"), list)
                                and len(fs["columns"]) > 0
                                and not bool(fs.get("channel_independent"))
                                and not bool(fs.get("column_agnostic"))
                            )
                            or (
                                isinstance(fs.get("feature_names"), list)
                                and len(fs["feature_names"]) > 0
                                and not bool(fs.get("channel_independent"))
                                and not bool(fs.get("column_agnostic"))
                            )
                        ):
                            model_tools_warnings.append(
                                f"跨任务泛化提醒：制品 `{art_dig[:12]}` 的 feature_schema 包含特定列结构，"
                                "若留出任务列集合不同可能无法直接复用；跨任务独立训练模型建议改用列无关/角色投影特征或"
                                "通道独立时序输入，依赖特定列集的模型请优先使用 ecogym_models.fit_tabular / "
                                "fit_sequence 按任务因果现训。"
                            )
            for mid in mt_scan.get("code_referenced_models") or ():
                if mid not in allowed_models:
                    problems.append(
                        f"模板代码直接调用了未启用的模型工具 `{mid}`（请检查 enabled_models 白名单及预训练/训练开关）。"
                    )
            for art_dig in mt_scan.get("code_referenced_artifacts") or ():
                try:
                    art_store.verify(art_dig, allowed_tasks=train_task_ids, require_prefix_stage=True)
                except ArtifactError as exc:
                    problems.append(f"模板代码引用的模型制品 `{art_dig[:12]}` 校验失败：{exc}")
        if (not self.pinned and harness.agent.model != self.incumbent.agent.model
                and (problem := self.model_problem(harness.agent.model))):
            problems.append(problem)
        changes = diff(baseline, staging)
        beh = behavior_digest(harness)
        untouched_seeded = bool(seeded_beh and beh == seeded_beh)
        same = self.known.get(beh) if (changes and not untouched_seeded) else None
        if not changes:
            problems.append("与在任版本完全相同")
        elif untouched_seeded:
            problems.append(
                f"候选 {name} 尚未在宿主预置的踏脚石起点（{base_label or '存档'}）之上做出任何修改："
                "请在此基础上叠加正交改进，或用 reset_candidate 更换起点。"
            )
        elif same is not None:
            problems.append(f"与{same}内容相同（harness.toml 的名称和摘要不算）：比较过的版本不会再运行，"
                            "在它上面做出新的改动")
        edit_pair = self._edit_sets(
            name, staging, base_label=base_label, base_scope=base_scope,
            upgraded_bt=upgraded_bt, use_current_base=False,
        )
        smoke, warnings = None, [
            *bloat_warnings(staging),
            *instruction_warnings(staging, local_selection=self.local_selection),
            *model_tools_warnings,
        ]
        template_changed = any(item["path"].startswith("template/") for item in changes)
        non_template_paths = [
            str(item["path"])
            for item in changes
            if not item["path"].startswith("template/") and item["path"] != "harness.toml"
        ]
        cand_agent_dict = asdict(harness.agent)
        inc_agent_dict = asdict(self.incumbent.agent)
        agent_changed = cand_agent_dict != inc_agent_dict
        effective_agent_changed = any(
            cand_agent_dict.get(k) != inc_agent_dict.get(k)
            for k in (set(cand_agent_dict) | set(inc_agent_dict))
            if not (self.pinned and k == "model")
        )
        non_template_changed = bool(non_template_paths) or effective_agent_changed
        if bool(getattr(self, "force_template_only", False)) and changes and not untouched_seeded:
            if non_template_paths or effective_agent_changed:
                offending = [*non_template_paths[:4]]
                if effective_agent_changed:
                    offending.append("harness.toml[agent]")
                problems.append(
                    f"纯模板引导模式硬拦截（force_template_only=True）：候选 {name} 修改了非模板外壳"
                    f"（{', '.join(offending)}）；请仅修改 `template/` 下文件（及 `harness.toml` summary），"
                    "还原非模板改动后重新 `check_candidate`，以保持确定性直评快速通道资格。"
                )
            elif not template_changed:
                problems.append(
                    f"纯模板引导模式硬拦截（force_template_only=True）：候选 {name} 未修改 `template/` 下任何文件；"
                    "请在 `template/` 中做出实质建模改进后再提交。"
                )
        ref_sums = self._ref_summaries(name, base_label=base_label, use_current_base=False)
        if (template_changed or non_template_changed) and harness.summary.strip() in ref_sums:
            warnings.append(_STALE_SUMMARY_WARN)
        if base_label and base_label in self.archived:
            ref_template = self.archived[base_label].root / "template"
            inc_bt = baseline / "template" / "ecotk" / "backtest.py"
            if upgraded_bt and inc_bt.is_file():
                ref_template = folder / "ref_template"
                copy_tree(self.archived[base_label].root / "template", ref_template)
                (ref_template / "ecotk").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(inc_bt, ref_template / "ecotk" / "backtest.py")
        else:
            ref_template = baseline / "template"
        scalar_only = (
            template_changed
            and not non_template_changed
            and is_scalar_only_template_diff(ref_template, staging / "template")
        )
        cand_tpl_digest_full = template_digest(staging / "template") if (staging / "template").is_dir() else None
        cand_tpl_families = (
            self._extract_families(
                staging / "template",
                require_used=True,
                runtime_reports=self._any_cached_template_reports(cand_tpl_digest_full),
            )
            if (template_changed and (staging / "template").is_dir())
            else frozenset()
        )
        dead_end_checked = False
        if scalar_only:
            warnings.append(
                "检测到纯标量常数微调（template/*.py 的 AST 结构未变，仅改动数值字面量）："
                "强基线平台期单靠调权极难跨过终审门槛，建议优先结合 evidence/innovations.md 引入新特征或异构模型。"
            )
        func_duplicate = False
        final_sig: tuple[str, ...] | None = None
        final_tpl_digest: str | None = None
        final_tpl_mean: float | None = None
        checked_tpl_digest: str | None = None
        checked_tpl_families: frozenset[str] = frozenset()
        checked_tpl_sig: tuple[str, ...] | None = None
        executed_reports: dict[str, dict[str, Any]] | None = None
        shell_digest = non_template_shell_digest(harness)
        origin_label = f"g{self.generation}{self.stage_prefix}{name}"
        cold_start_prose_only = False
        if template_changed and not untouched_seeded:
            cand_tpl_digest = cand_tpl_digest_full or template_digest(staging / "template")
            reports = self._judge_template(staging / "template", folder)
            executed_reports = reports
            report = reports[self.smoke.task.id]
            smoke = {key: report[key] for key in ("status", "score", "coverage", "fit_seconds", "seconds")}
            suite_ok_scores = [
                sc for item in reports.values()
                if item.get("status") == "ok" and (sc := finite_float(item.get("score"))) is not None
            ]
            if suite_ok_scores:
                smoke["suite_score"] = round(sum(suite_ok_scores) / len(suite_ok_scores), 6)
            smoke["min_coverage"] = round(
                min(
                    (
                        cov if (cov := finite_float(item.get("coverage"))) is not None else 0.0
                        for item in reports.values()
                    ),
                    default=finite_float(report.get("coverage")) or 0.0,
                ),
                4,
            )
            if self._model_tools_enabled() and any(
                k in report
                for k in ("model_tool_seconds", "model_cache_hits", "model_cache_misses", "model_tool_error_count")
            ):
                smoke["model_tool_seconds"] = round(
                    sum(finite_float(r.get("model_tool_seconds")) or 0.0 for r in reports.values()), 3
                )
                smoke["model_cache_hits"] = sum(int(r.get("model_cache_hits") or 0) for r in reports.values())
                smoke["model_cache_misses"] = sum(int(r.get("model_cache_misses") or 0) for r in reports.values())
            mt_err_count, mt_errs, mt_last_err = _collect_model_tool_errors(reports)
            if mt_err_count > 0 or mt_errs:
                smoke["model_tool_error_count"] = mt_err_count
                smoke["model_tool_errors"] = mt_errs
                if mt_last_err:
                    smoke["last_model_tool_error"] = mt_last_err
                err_preview = " | ".join(mt_errs[:2]) if mt_errs else (mt_last_err or "unknown error")
                warnings.append(
                    f"⚠ 模型工具 RPC 错误警告：本地检验期间共有 {mt_err_count} 次 `ecogym_models` 调用失败"
                    f"（若模板用 try/except 静默回退，GPU/制品桥接可能完全未生效）；代表错误：{err_preview}"
                )
            smoke["template_digest"] = cand_tpl_digest[:16]
            smoke["errors"] = report["errors"][:3]
            smoke["stderr_tail"] = report["stderr"][-1200:]
            smoke["cells"] = {cell["cell"]: round(cell["skill"], 4) for cell in report["cells"]}
            smoke_cov = finite_float(report.get("coverage"))
            if report["status"] != "ok" or smoke_cov is None or smoke_cov < 1.0 - 1e-12:
                msg = (f"模板程序没有在本地检验期上正常完成：状态 {report['status']}，"
                       f"覆盖率 {(smoke_cov or 0.0):.2%}，错误 {report['errors'][:1]}")
                if report["status"] in ("timeout", "fit_timeout"):
                    if self._model_tools_enabled():
                        local_total = min(float(self.limits.total_seconds), SCREEN_TASK_TOTAL_SECONDS_MODELS)
                        local_fit = min(float(self.limits.fit_seconds), SCREEN_TASK_FIT_SECONDS_MODELS)
                    else:
                        local_total = min(float(self.limits.total_seconds), SCREEN_TASK_TOTAL_SECONDS)
                        local_fit = min(float(self.limits.fit_seconds), SCREEN_TASK_FIT_SECONDS)
                    msg += (
                        f"（本地快筛单任务硬超时上限：总计 {local_total:.0f}s / fit {local_fit:.0f}s；"
                        "请先消除 O(T²) 逐起点全量重算或降低重拟合频率后再提交）"
                    )
                problems.append(msg)
            else:
                checked_tpl_digest = cand_tpl_digest
                checked_tpl_families = filter_families_by_runtime_telemetry(cand_tpl_families, reports)
                if _telemetry_shows_dead_mode_b(reports):
                    checked_tpl_families = frozenset(set(checked_tpl_families) - set(_MODE_B_RUNTIME_FAMILIES))
                predictor_changed = any(item["path"] == "template/predictor.py" for item in changes)
                predictor_code_changed = any(
                    item["path"].startswith("template/") and item["path"] != "template/ecotk/backtest.py"
                    for item in changes
                )
                if predictor_changed and (staging / "template" / "predictor.py").is_file():
                    pred_line_count = len(_read_text(staging / "template" / "predictor.py", 400_000).splitlines())
                    ecotk_user_helpers = _template_ecotk_user_helpers(staging / "template")
                    if pred_line_count > TEMPLATE_MONOLITH_HARD_MAX_LINES and not ecotk_user_helpers:
                        problems.append(
                            f"模板模块化硬拦截：template/predictor.py 单文件已达 {pred_line_count} 行"
                            f"（> 上限 {TEMPLATE_MONOLITH_HARD_MAX_LINES} 行）且 template/ecotk/ 下无自定义辅助模块；"
                            "巨型单文件会显著拖慢内循环阅读并诱发局部修补失败/START 回退，"
                            "请将可复用特征、模型族、控制或 OOF 逻辑拆分到 template/ecotk/*.py 模块后再提交。"
                        )
                timeout_tasks: list[str] = []
                if predictor_code_changed:
                    slowest_task, slowest_sec = "", 0.0
                    mode_b = self._model_tools_enabled()
                    for t_id, t_rep in reports.items():
                        if mode_b:
                            py_sec = finite_float(t_rep.get("python_seconds"))
                            if py_sec is None:
                                tot_sec = finite_float(t_rep.get("seconds")) or 0.0
                                mt_sec = finite_float(t_rep.get("model_tool_seconds")) or 0.0
                                py_sec = max(0.0, tot_sec - mt_sec)
                            sec_val: float | None = py_sec
                        else:
                            raw_sec = t_rep.get("seconds")
                            sec_val = float(raw_sec) if isinstance(raw_sec, (int, float)) else None
                        if sec_val is not None and sec_val > slowest_sec:
                            slowest_sec = sec_val
                            slowest_task = t_id
                        if t_id != self.smoke.task.id and str(t_rep.get("status") or "") in ("timeout", "fit_timeout"):
                            timeout_tasks.append(t_id)
                    if mode_b:
                        effective_local_total = min(float(self.limits.total_seconds), SCREEN_TASK_TOTAL_SECONDS_MODELS)
                        hard_cap = min(TEMPLATE_HARD_MAX_LOCAL_SECONDS, effective_local_total)
                    else:
                        effective_local_total = min(float(self.limits.total_seconds), SCREEN_TASK_TOTAL_SECONDS)
                        hard_cap = (
                            min(
                                TEMPLATE_HARD_MAX_LOCAL_SECONDS,
                                effective_local_total,
                                0.50 * float(self.limits.total_seconds),
                            )
                            if float(self.limits.total_seconds) >= 60.0
                            else min(TEMPLATE_HARD_MAX_LOCAL_SECONDS, effective_local_total)
                        )
                    if slowest_sec >= hard_cap:
                        metric_name = "纯 Python 耗时（扣除模型工具耗时）" if mode_b else "耗时"
                        problems.append(
                            f"模板本地检验耗时严重超限：单任务 `{slowest_task}` {metric_name} {slowest_sec:.1f}s"
                            f"（≥ 硬上限 {hard_cap:.0f}s），在更长的隐藏期和高并发下极易触发裁判超时扣分并拖慢内循环。"
                            "请先消除 O(T²) 逐起点全量重算（改为增量更新）或降低重拟合频率后再提交。"
                        )
                    if timeout_tasks:
                        shown_to = "、".join(f"`{t}`" for t in timeout_tasks[:3])
                        problems.append(
                            f"模板在本地检验期触发裁判超时（{shown_to}）："
                            "短本地窗口已超时，在更长的隐藏期和高并发下极易再次超时扣分。"
                            "请先消除 O(T²) 逐起点重算或降低单次拟合/预测开销后再提交。"
                        )
                    severe_quad_tasks: list[str] = []
                    for t_id, t_rep in sorted(reports.items()):
                        qp = t_rep.get("quadratic_probe")
                        if not isinstance(qp, Mapping) or not bool(qp.get("is_quadratic")):
                            continue
                        ratio_q = finite_float(qp.get("ratio"))
                        ms_long_q = finite_float(qp.get("ms_long"))
                        if (
                            ratio_q is not None
                            and ms_long_q is not None
                            and ratio_q >= QUADRATIC_BLOCK_RATIO_THRESHOLD - 1e-9
                            and ms_long_q >= QUADRATIC_BLOCK_MS_LONG_THRESHOLD - 1e-9
                        ):
                            severe_quad_tasks.append(f"`{t_id}`({ratio_q:.1f}×, {ms_long_q:.1f}ms@512)")
                    min_quad_tasks = 2 if len(reports) >= 2 else 1
                    if len(severe_quad_tasks) >= min_quad_tasks:
                        problems.append(
                            f"模板触发严重 O(T²) 推理复杂度硬拦截（{len(severe_quad_tasks)}/{len(reports)} 个任务："
                            f"{'、'.join(severe_quad_tasks[:4])}；阈值 ratio ≥ {QUADRATIC_BLOCK_RATIO_THRESHOLD:.1f}× "
                            f"且 512 行中位耗时 ≥ {QUADRATIC_BLOCK_MS_LONG_THRESHOLD:.0f}ms）："
                            "长历史隐藏期会导致单回合裁判耗时暴涨并超时；"
                            "请将单步推理改为截取最大滞后窗口或 O(1) 增量更新后再提交。"
                        )
                reference = self.incumbent_smoke()
                timeout_task_set = set(timeout_tasks)
                unhealthy_blocking: list[str] = []
                unhealthy_preexisting: list[str] = []
                for t_id, t_rep in sorted(reports.items()):
                    if t_id == self.smoke.task.id or t_id in timeout_task_set:
                        continue
                    t_status = str(t_rep.get("status") or "")
                    t_cov = finite_float(t_rep.get("coverage"))
                    t_cov = t_cov if t_cov is not None else 0.0
                    if t_status == "ok" and t_cov >= 1.0 - 1e-12:
                        continue
                    ref_t = reference.get(t_id) if isinstance(reference.get(t_id), Mapping) else None
                    ref_status = str(ref_t.get("status") or "") if ref_t is not None else ""
                    ref_cov_f = finite_float(ref_t.get("coverage")) if ref_t is not None else None
                    # Never treat missing incumbent coverage as 0.0 (fail-closed: assume healthy incumbent = 1.0).
                    ref_cov = ref_cov_f if ref_cov_f is not None else 1.0
                    ref_ok = ref_t is not None and ref_status == "ok" and ref_cov >= 1.0 - 1e-12
                    status_regressed = ref_t is not None and ref_status == "ok" and t_status != "ok"
                    err_hint = f"，错误 {t_rep['errors'][:1]}" if t_rep.get("errors") else ""
                    desc = f"`{t_id}`（状态 {t_status or 'unknown'}，覆盖率 {t_cov:.2%}{err_hint}）"
                    if (
                        ref_ok
                        or ref_t is None
                        or ref_cov_f is None
                        or status_regressed
                        or (predictor_code_changed and t_cov < ref_cov - 1e-6)
                    ):
                        unhealthy_blocking.append(desc)
                    else:
                        unhealthy_preexisting.append(desc)
                if unhealthy_blocking:
                    shown_bad = "、".join(unhealthy_blocking[:4])
                    extra_bad = f"等 {len(unhealthy_blocking)} 个任务" if len(unhealthy_blocking) > 4 else ""
                    problems.append(
                        f"模板在非 smoke 任务本地检验期未达到完整覆盖或运行异常：{shown_bad}{extra_bad}；"
                        "低覆盖/异常起点会触发内循环 recover_invalid_start 旁路并严重拖累隐藏期得分，"
                        "请先修复缺失/异常值回退逻辑确保全任务 coverage == 100% 后再提交。"
                    )
                if unhealthy_preexisting:
                    shown_pre = "、".join(unhealthy_preexisting[:3])
                    warnings.append(
                        f"非 smoke 任务存在在任模板已有的低覆盖/异常项：{shown_pre}（未较在任退化）。"
                    )
                if predictor_code_changed:
                    cand_is_non_naive = any(
                        isinstance(r, Mapping)
                        and r.get("status") == "ok"
                        and (
                            (finite_float(r.get("score")) or 0.0) > 0.01
                            or any(
                                abs(finite_float(c.get("skill")) or 0.0) > 0.01
                                for c in (r.get("cells") or ())
                                if isinstance(c, Mapping)
                            )
                        )
                        for r in reports.values()
                    )
                    collapsed_tasks: list[str] = []
                    collapsed_cells: list[str] = []
                    zero_cell_tasks: list[str] = []
                    for t_id, t_rep in sorted(reports.items()):
                        if str(t_rep.get("status") or "") != "ok":
                            continue
                        t_sc = finite_float(t_rep.get("score"))
                        ref_t = reference.get(t_id) if isinstance(reference.get(t_id), Mapping) else None
                        inc_sc = finite_float(ref_t.get("score")) if isinstance(ref_t, Mapping) else None
                        base_inc_sc = inc_sc if inc_sc is not None else 0.0
                        if base_inc_sc >= 0.0:
                            task_floor = max(LOCAL_TASK_COLLAPSE_FLOOR, base_inc_sc - LOCAL_TASK_COLLAPSE_DROP)
                        else:
                            task_floor = min(LOCAL_TASK_COLLAPSE_FLOOR, base_inc_sc - LOCAL_TASK_COLLAPSE_NEG_DROP)
                        if t_sc is not None and t_sc < task_floor - 1e-9:
                            inc_note = (
                                f"（在任 {inc_sc:+.4f}，下限 {task_floor:+.4f}）"
                                if inc_sc is not None
                                else f"（下限 {task_floor:+.4f}）"
                            )
                            collapsed_tasks.append(f"`{t_id}` 本地得分 {t_sc:+.4f}{inc_note}")
                        ref_cell_map: dict[str, float] = {}
                        if isinstance(ref_t, Mapping):
                            for rc in ref_t.get("cells") or ():
                                if isinstance(rc, Mapping) and rc.get("cell") is not None:
                                    rv = finite_float(rc.get("skill"))
                                    if rv is not None:
                                        ref_cell_map[str(rc["cell"])] = rv
                        cand_cell_skills: list[float] = []
                        for cell in t_rep.get("cells") or ():
                            if not isinstance(cell, Mapping):
                                continue
                            c_val = finite_float(cell.get("skill"))
                            if c_val is None:
                                continue
                            cand_cell_skills.append(c_val)
                            if c_val >= LOCAL_CELL_COLLAPSE_THRESHOLD - 1e-9:
                                continue
                            c_name = str(cell.get("cell") or "?")
                            ref_cv = ref_cell_map.get(c_name)
                            if ref_cv is not None and ref_cv <= c_val + 0.05:
                                continue
                            if (
                                ref_cv is None
                                and inc_sc is not None
                                and inc_sc <= LOCAL_CELL_COLLAPSE_THRESHOLD + 0.15
                                and t_sc is not None
                                and t_sc >= inc_sc - 1e-6
                            ):
                                continue
                            collapsed_cells.append(f"`{t_id}` {c_name}={c_val:+.4f}")
                        if cand_is_non_naive and len(cand_cell_skills) >= ZERO_CELL_MIN_CELLS:
                            zero_cnt = sum(1 for s in cand_cell_skills if abs(s) <= ZERO_CELL_SKILL_EPS)
                            zero_share = zero_cnt / float(len(cand_cell_skills))
                            if zero_share >= ZERO_CELL_COLLAPSE_SHARE - 1e-9:
                                inc_skills = list(ref_cell_map.values())
                                inc_zero_cnt = sum(1 for s in inc_skills if abs(s) <= ZERO_CELL_SKILL_EPS)
                                inc_task_non_naive = (
                                    (inc_sc is not None and inc_sc > 0.01)
                                    or (bool(inc_skills) and inc_zero_cnt < len(inc_skills))
                                )
                                if not (inc_task_non_naive and inc_zero_cnt >= zero_cnt):
                                    zero_cell_tasks.append(
                                        f"`{t_id}`({zero_cnt}/{len(cand_cell_skills)}={zero_share:.0%})"
                                    )
                    if collapsed_tasks or collapsed_cells:
                        parts: list[str] = []
                        if collapsed_tasks:
                            parts.append("任务塌陷：" + "、".join(collapsed_tasks[:4]))
                        if collapsed_cells:
                            parts.append(
                                f"单格严重塌陷（< {LOCAL_CELL_COLLAPSE_THRESHOLD:+.2f}）："
                                + "、".join(collapsed_cells[:4])
                            )
                        problems.append(
                            "模板本地检验触发局部塌陷硬拦截（"
                            + "；".join(parts)
                            + "）：高风险外推/爆炸会导致内循环起始分崩盘并卡死 horizon 门槛，"
                            "请先修复异常尺度/控制外推与保护裁剪后再提交。"
                        )
                    if zero_cell_tasks:
                        problems.append(
                            f"模板触发零技能格塌陷硬拦截（{'、'.join(zero_cell_tasks[:4])} 零技能格占比 ≥ "
                            f"{ZERO_CELL_COLLAPSE_SHARE:.0%}）：大量目标×时距格静默回退至朴素基线（|skill| ≤ 1e-6），"
                            "请排查特征全 NaN、分段边界失配或静默异常捕获后再提交。"
                        )
                    if cand_is_non_naive:
                        all_benches_chk = self._all_benches()
                        cand_evals_chk = self._get_cached_evals(LOCAL_STAGE, cand_tpl_digest, all_benches_chk)
                        inc_evals_chk = self._get_cached_evals(
                            LOCAL_STAGE, self._incumbent_template_digest(), all_benches_chk
                        )
                        alias_hits = _horizon_aliasing_findings(cand_evals_chk, inc_evals_map=inc_evals_chk)
                        if alias_hits:
                            problems.append(
                                f"模板触发多时距预测混叠（Horizon Aliasing）硬拦截（{'、'.join(alias_hits[:4])}）："
                                "在非恒定评估窗口上 h_min 与 h_max 预报数值完全相同（max|Δ| ≤ 1e-12），"
                                "常见原因为跨时距共享可变全局状态/单例权重被覆盖或忽略时距参数；"
                                "请为各时距隔离独立模型权重后再提交。"
                            )
                    if suite_ok_scores:
                        cand_suite_mean = float(sum(suite_ok_scores) / len(suite_ok_scores))
                        f_label, f_score = self._best_archived_frontier_local_score()
                        if f_score is not None and f_score > FRONTIER_MIN_NON_NAIVE_SCORE:
                            f_drop = f_score - cand_suite_mean
                            if f_drop > FRONTIER_DROP_BLOCK_THRESHOLD + 1e-9:
                                eff_f_cand_fams = checked_tpl_families or cand_tpl_families
                                f_all_benches = self._all_benches()
                                f_cand_evals = self._get_cached_evals(LOCAL_STAGE, cand_tpl_digest, f_all_benches)
                                f_ref_fams: frozenset[str] = frozenset()
                                f_ref_evals: dict[str, Any] | None = None
                                if f_label and f_label in self.archived:
                                    f_arch_tpl = self.archived[f_label].root / "template"
                                    f_ref_fams = self._extract_families(f_arch_tpl, require_used=True)
                                    with contextlib.suppress(OSError):
                                        f_ref_evals = self._get_cached_evals(
                                            LOCAL_STAGE, template_digest(f_arch_tpl), f_all_benches
                                        )
                                else:
                                    f_ref_fams = self._incumbent_model_families()
                                if f_ref_evals is None:
                                    f_ref_evals = self._get_cached_evals(
                                        LOCAL_STAGE, self._incumbent_template_digest(), f_all_benches
                                    )
                                f_err_corr = multi_task_error_correlation(f_cand_evals, f_ref_evals)
                                f_new_fams = sorted(eff_f_cand_fams - f_ref_fams)
                                distinct_fam_soft = (
                                    bool(f_new_fams)
                                    and f_err_corr is not None
                                    and f_err_corr < FRONTIER_DROP_DISTINCT_ERR_CORR
                                    and cand_suite_mean > 0.0
                                )
                                if distinct_fam_soft:
                                    warnings.append(
                                        f"⚠ 前沿回退软提醒（异构新模型族放行）：候选 {name} 本地套件均分 "
                                        f"{cand_suite_mean:+.4f} 落后前沿最佳模板 `{f_label}`（{f_score:+.4f}）"
                                        f"达 {f_drop:.4f}，但引入了新模型族（{', '.join(f_new_fams[:3])}）"
                                        f"且误差相关性 {f_err_corr:.3f} < {FRONTIER_DROP_DISTINCT_ERR_CORR:.2f}，"
                                        "已降级为提醒放行探索。"
                                    )
                                elif name in self.clean_slate_slots and f_drop <= 0.10:
                                    warnings.append(
                                        f"⚠ 前沿回退提醒：洁净重写候选 {name} 本地均分 {cand_suite_mean:+.4f} "
                                        f"落后已存档前沿最佳模板 `{f_label}`（{f_score:+.4f}）达 {f_drop:.4f}。"
                                    )
                                else:
                                    problems.append(
                                        f"模板触发前沿回退硬拦截：候选本地套件均分 {cand_suite_mean:+.4f} "
                                        f"较已存档前沿最佳模板 `{f_label}`（{f_score:+.4f}）下滑 {f_drop:.4f}"
                                        f"（> 上限 {FRONTIER_DROP_BLOCK_THRESHOLD:.2f}）；"
                                        "请先修复退化任务或基于前沿模板叠加正交改进后再提交。"
                                    )
                smoke["incumbent_score"] = reference[self.smoke.task.id].get("score")
                inc_ok_scores = [
                    sc for item in reference.values()
                    if isinstance(item, Mapping) and (sc := finite_float(item.get("score"))) is not None
                ]
                if inc_ok_scores:
                    smoke["incumbent_suite_score"] = round(sum(inc_ok_scores) / len(inc_ok_scores), 6)
                smoke["tasks"] = {
                    task: {
                        "status": item["status"],
                        "score": item["score"],
                        "coverage": item["coverage"],
                        "incumbent_score": reference[task].get("score"),
                        **({"probes": item["probes"]} if item.get("probes") else {}),
                        **({"diagnostics": item["diagnostics"]} if item.get("diagnostics") else {}),
                    }
                    for task, item in reports.items()
                }
                all_benches = self._all_benches()
                probe_agg = _aggregate_probe_summaries(
                    {tid: rep["probes"] for tid, rep in reports.items() if rep.get("probes")}
                )
                if probe_agg is not None:
                    smoke["probes"] = probe_agg
                require_probes = bool(getattr(getattr(self, "suite_gates", None), "require_probes", False))
                probe_benches = [b for b in all_benches if getattr(b.task, "probes", None)]
                if require_probes and probe_benches:
                    cand_task_probes = {
                        b.task.id: reports.get(b.task.id, {}).get("probes")
                        for b in probe_benches
                    }
                    ref_probes = {
                        tid: reference[tid]["probes"]
                        for tid in cand_task_probes
                        if isinstance(reference.get(tid), Mapping)
                        and reference[tid].get("probes") is not None
                        and not _is_transient_probe_summary(reference[tid].get("probes"))
                        and (
                            (psz := _probe_sample_size_of(reference[tid].get("probes"))) is None
                            or psz >= FULL_PROBE_SAMPLE_SIZE
                        )
                    }
                    missing_ref_benches = [b for b in probe_benches if b.task.id not in ref_probes]
                    if missing_ref_benches:
                        fetched_ref = (
                            self._incumbent_probe_summaries()
                            if len(missing_ref_benches) == len(probe_benches)
                            else self._incumbent_probe_summaries(benches=missing_ref_benches)
                        )
                        for tid_f, p_f in (fetched_ref or {}).items():
                            if (
                                tid_f in cand_task_probes
                                and p_f is not None
                                and not _is_transient_probe_summary(p_f)
                            ):
                                ref_probes[tid_f] = p_f
                    probe_verdict = self._evaluate_screen_probe_gate(
                        cand_task_probes,
                        ref_probes=ref_probes,
                        ref_reports=reference,
                    )
                    smoke["probe_gate"] = (
                        probe_verdict.to_dict()
                        if hasattr(probe_verdict, "to_dict")
                        else dict(probe_verdict)
                    )
                    if not probe_verdict.passed:
                        bad_map = probe_verdict.probe_errors or probe_verdict.probe_failures
                        bad_tasks = ", ".join(
                            f"{tid}({','.join(names) or 'failed'})"
                            for tid, names in sorted(bad_map.items())
                        )
                        cand_r = probe_verdict.candidate_pass_rate
                        req_r = probe_verdict.required_pass_rate
                        inc_r = probe_verdict.incumbent_pass_rate
                        rate_bits = []
                        if isinstance(cand_r, (int, float)):
                            rate_bits.append(f"候选通过率 {cand_r:.1%}")
                        if isinstance(req_r, (int, float)):
                            rate_bits.append(f"门控要求 ≥ {req_r:.1%}")
                        if isinstance(inc_r, (int, float)):
                            rate_bits.append(f"在任通过率 {inc_r:.1%}")
                        rate_desc = f"（{'，'.join(rate_bits)}；模式 `{probe_verdict.mode}`）" if rate_bits else ""
                        problems.append(
                            f"反事实物理单调性探针门控未通过{rate_desc}：{bad_tasks or probe_verdict.reason}；"
                            "已提前拦截以避免在终审白耗数十回合预算，请先修复已知未来控制变量响应方向后再提交。"
                        )
                    else:
                        inc_ep_rate = finite_float(getattr(self, "incumbent_episode_probe_rate", None))
                        probe_tol = finite_float(getattr(self.suite_gates, "probe_regression_tol", 0.02))
                        if probe_tol is None:
                            probe_tol = 0.02
                        cand_r_ok = finite_float(probe_verdict.candidate_pass_rate)
                        if (
                            not bool(getattr(self, "fast_track_active", False))
                            and inc_ep_rate is not None
                            and cand_r_ok is not None
                            and cand_r_ok + 1e-9 < inc_ep_rate - probe_tol
                        ):
                            ep_req = max(0.0, inc_ep_rate - probe_tol)
                            warnings.append(
                                f"⚠ 反事实探针回合参考提醒：模板通过率 {cand_r_ok:.1%} 已通过预筛硬门控"
                                f"（≥ {float(probe_verdict.required_pass_rate or 0.0):.1%}），"
                                f"但仍低于在任回合历史探针门槛 {ep_req:.1%}"
                                f"（在任回合均值 {inc_ep_rate:.1%} − 容差 {probe_tol:.1%}）；"
                                "已放行进入内循环回合，但终审回合比较仍按在任回合门槛门控，建议同步补强控制响应。"
                            )
                        if (
                            (probe_agg is not None and probe_agg.get("passed") is False)
                            or (
                                isinstance(probe_verdict.candidate_pass_rate, (int, float))
                                and isinstance(getattr(self.suite_gates, "min_probe_pass_rate", None), (int, float))
                                and float(probe_verdict.candidate_pass_rate)
                                < float(self.suite_gates.min_probe_pass_rate) - 1e-9
                            )
                        ):
                            bad_tasks = ", ".join(
                                f"{tid}({','.join(names) or 'failed'})"
                                for tid, names in sorted(((probe_agg or {}).get("failed_tasks") or {}).items())
                            )
                            cand_r = probe_verdict.candidate_pass_rate
                            req_r = probe_verdict.required_pass_rate
                            target_min_r = getattr(self.suite_gates, "min_probe_pass_rate", None)
                            if (
                                isinstance(cand_r, (int, float))
                                and isinstance(target_min_r, (int, float))
                                and float(cand_r) < float(target_min_r) - 1e-9
                            ):
                                req_txt = f"{float(req_r):.1%}" if isinstance(req_r, (int, float)) else "降低筛查下限"
                                bad_txt = f"；未通过项：{bad_tasks}" if bad_tasks else ""
                                warnings.append(
                                    f"⚠ 模板反事实探针通过率 {float(cand_r):.1%} 低于套件目标门控 "
                                    f"min_probe_pass_rate={float(target_min_r):.1%}（当前仅通过校准筛查下限 {req_txt}"
                                    f"{bad_txt}）；建议先补强已知未来控制符号响应与 1..h 累计路径特征，"
                                    "以免后续回合或外循环采纳阶段因探针不达标受阻。"
                                )
                            else:
                                warnings.append(
                                    f"反事实探针存在局部未通过项（{bad_tasks}），但已满足校准探针门控"
                                    f"（通过率 {cand_r:.1%} ≥ {req_r:.1%}）"
                                    if isinstance(cand_r, (int, float)) and isinstance(req_r, (int, float))
                                    else f"反事实探针存在局部未通过项（{bad_tasks}），但已满足探针门控。"
                                )
                elif probe_agg is not None and probe_agg.get("passed") is False:
                    bad_tasks = ", ".join(
                        f"{tid}({','.join(names) or 'failed'})"
                        for tid, names in sorted((probe_agg.get("failed_tasks") or {}).items())
                    )
                    warnings.append(f"反事实物理单调性探针未通过：{bad_tasks}")
                diag_agg = _aggregate_diagnostic_summaries(
                    {tid: rep["diagnostics"] for tid, rep in reports.items() if rep.get("diagnostics")}
                )
                cap_vr = finite_float(
                    getattr(getattr(self, "suite_gates", None), "max_diagnostic_violation_rate", None)
                )
                diag_benches = [b for b in all_benches if getattr(b.task, "diagnostics", None)]
                diag_errors: dict[str, str] = {}
                if cap_vr is not None and diag_benches:
                    for b in diag_benches:
                        tid_b = b.task.id
                        t_rep_b = reports.get(tid_b) if isinstance(reports.get(tid_b), Mapping) else None
                        if t_rep_b is None or t_rep_b.get("status") != "ok":
                            continue
                        d_rep_b = t_rep_b.get("diagnostics")
                        if not isinstance(d_rep_b, Mapping):
                            diag_errors[tid_b] = "missing"
                            continue
                        d_st = str(d_rep_b.get("diagnostic_status") or "").strip().lower()
                        d_vr = finite_float(d_rep_b.get("violation_rate"))
                        if d_st in ("error", "missing") or d_vr is None:
                            diag_errors[tid_b] = d_st or "missing"
                if diag_agg is not None:
                    if diag_errors:
                        diag_agg = {**diag_agg, "passed": False, "error_tasks": dict(sorted(diag_errors.items()))}
                    smoke["diagnostics"] = diag_agg
                elif diag_errors:
                    smoke["diagnostics"] = {
                        "tasks": len(diag_benches),
                        "passed": False,
                        "max_violation_rate": None,
                        "error_tasks": dict(sorted(diag_errors.items())),
                    }
                if cap_vr is not None and diag_errors:
                    err_desc = "、".join(f"`{tid}` ({st})" for tid, st in sorted(diag_errors.items())[:4])
                    problems.append(
                        f"模板诊断门控未通过：已声明诊断的任务未能完成有效诊断检查（{err_desc}）；"
                        "已按 fail-closed 拦截以避免终审诊断门控直接失败，请先修复诊断异常后再提交。"
                    )
                if diag_agg is not None:
                    max_vr = finite_float(diag_agg.get("max_violation_rate"))
                    if max_vr is not None and cap_vr is not None and max_vr > cap_vr + 1e-9:
                        exceeded_items = sorted(
                            (
                                (tid, float(rate))
                                for tid, rate in (diag_agg.get("nonzero_tasks") or {}).items()
                                if isinstance(rate, (int, float))
                                and not isinstance(rate, bool)
                                and float(rate) > cap_vr + 1e-9
                            ),
                            key=lambda pair: -pair[1],
                        )
                        blocking_diag: list[tuple[str, float]] = []
                        preexisting_diag: list[tuple[str, float, float]] = []
                        for tid, rate in exceeded_items:
                            ref_entry = reference.get(tid) if isinstance(reference.get(tid), Mapping) else None
                            ref_d = ref_entry.get("diagnostics") if isinstance(ref_entry, Mapping) else None
                            ref_d_st = (
                                str(ref_d.get("diagnostic_status") or "ok").strip().lower()
                                if isinstance(ref_d, Mapping)
                                else ""
                            )
                            ref_vr = (
                                finite_float(ref_d.get("violation_rate"))
                                if isinstance(ref_d, Mapping) and ref_d_st not in ("error", "missing")
                                else None
                            )
                            if ref_vr is None or ref_vr <= cap_vr + 1e-9 or rate > ref_vr + 1e-9:
                                blocking_diag.append((tid, rate))
                            else:
                                preexisting_diag.append((tid, rate, ref_vr))
                        if blocking_diag:
                            bad_diag_desc = "、".join(f"`{tid}` ({rate:.1%})" for tid, rate in blocking_diag[:4])
                            bad_diag_clause = f"（超限任务：{bad_diag_desc}）"
                            bc_clause, bc_hint, _ = _format_diagnostic_by_check(diag_agg)
                            problems.append(
                                f"模板诊断门控未通过：裁剪前物理/约束违例率最高 {max_vr:.2%} "
                                f"> 套件硬上限 {cap_vr:.2%}{bad_diag_clause}{bc_clause}；"
                                "已提前拦截以避免在终审白耗数十回合预算，"
                                f"{bc_hint}后再提交。"
                            )
                        elif preexisting_diag:
                            pre_desc = "、".join(
                                f"`{tid}` ({rate:.1%} ≤ 在任 {ref_vr:.1%})"
                                for tid, rate, ref_vr in preexisting_diag[:4]
                            )
                            bc_clause, _bc_hint, _ = _format_diagnostic_by_check(diag_agg)
                            warnings.append(
                                f"诊断检查发现裁剪前物理/约束违例率最高 {max_vr:.2%}"
                                f"（超过套件上限 {cap_vr:.2%}，逐任务未高于在任模板：{pre_desc}）{bc_clause}"
                            )
                    elif max_vr is not None and cap_vr is None and max_vr > 0.0:
                        bc_clause, _bc_hint, _ = _format_diagnostic_by_check(diag_agg)
                        warnings.append(f"诊断检查发现裁剪前物理/约束违例率最高 {max_vr:.2%}{bc_clause}")
                if changes:
                    cand_de_pr = (
                        finite_float(probe_agg.get("pass_rate"))
                        if isinstance(probe_agg, Mapping)
                        else None
                    )
                    cand_de_vr = (
                        finite_float(diag_agg.get("max_violation_rate"))
                        if isinstance(diag_agg, Mapping)
                        else None
                    )
                    de_group_map = self._task_group_map(all_benches)
                    de_grp_scores: dict[str, list[float]] = {}
                    for tid_d, rep_d in reports.items():
                        if rep_d.get("status") != "ok":
                            continue
                        sc_d = finite_float(rep_d.get("score"))
                        if sc_d is None:
                            continue
                        g_d = de_group_map.get(tid_d, base_id(tid_d))
                        de_grp_scores.setdefault(g_d, []).append(sc_d)
                    cand_de_min_gl = (
                        min(sum(vs) / len(vs) for vs in de_grp_scores.values() if vs)
                        if de_grp_scores
                        else None
                    )
                    eff_de_fams = checked_tpl_families or cand_tpl_families
                    problems.extend(self.dead_end_problems(
                        name,
                        mine=edit_pair[1],
                        cand_families=eff_de_fams,
                        template_changed=template_changed,
                        cand_probe_pass_rate=cand_de_pr,
                        cand_max_violation_rate=cand_de_vr,
                        cand_min_group_local=cand_de_min_gl,
                        violation_cap=cap_vr,
                    ))
                    warnings.extend(self.dead_end_warnings(
                        name,
                        mine=edit_pair[1],
                        is_scalar_only=scalar_only,
                        changes=changes,
                        summary=harness.summary,
                        proposal=raw_proposal,
                        cand_families=eff_de_fams,
                        template_changed=template_changed,
                        cand_probe_pass_rate=cand_de_pr,
                        cand_max_violation_rate=cand_de_vr,
                        cand_min_group_local=cand_de_min_gl,
                        violation_cap=cap_vr,
                    ))
                    dead_end_checked = True
                cand_evals = self._get_cached_evals(LOCAL_STAGE, cand_tpl_digest, all_benches)
                inc_evals = self._get_cached_evals(LOCAL_STAGE, self._incumbent_template_digest(), all_benches)
                inc_err_corr = multi_task_error_correlation(cand_evals, inc_evals)
                if inc_err_corr is not None:
                    smoke["err_corr"] = round(inc_err_corr, 4)
                inc_rms_dist = prediction_rms_distance(cand_evals, inc_evals)
                if inc_rms_dist is not None:
                    smoke["pred_rms_dist"] = round(inc_rms_dist, 4)
                inc_bdist = behavior_distance(inc_err_corr, inc_rms_dist)
                if inc_bdist is not None:
                    smoke["behavior_dist"] = round(inc_bdist, 4)
                ok_scores = [
                    float(item["score"])
                    for item in reports.values()
                    if item.get("status") == "ok" and isinstance(item.get("score"), (int, float))
                ]
                ref_scores = [
                    float(item["score"])
                    for item in reference.values()
                    if isinstance(item.get("score"), (int, float))
                ]
                cand_mean = float(sum(ok_scores) / len(ok_scores)) if ok_scores else None
                inc_mean = float(sum(ref_scores) / len(ref_scores)) if ref_scores else None
                cand_evals_map = cand_evals or {}
                fut_benches = (
                    [
                        b for b in all_benches
                        if getattr(b.task, "known_future_roles", ())
                        and (b.task.id in cand_evals_map or b.task.id in reports)
                    ]
                    if (predictor_changed and (staging / "template" / "predictor.py").is_file())
                    else []
                )
                warnings.extend(template_warnings(
                    reports, reference, main=self.smoke.task.id,
                    predictor_changed=predictor_changed,
                    runtime_changed=predictor_code_changed,
                    template_dir=staging / "template",
                    target_count=len(getattr(self.smoke.task, "targets", ())),
                    mode_b=self._model_tools_enabled(),
                    evals_map=cand_evals,
                    include_future_sensitivity=not bool(fut_benches),
                ))
                if fut_benches:
                    inline_unused: list[str] = []
                    fallback_benches: list[Bench] = []
                    for fb in fut_benches:
                        tid = fb.task.id
                        fsens = (reports.get(tid) or {}).get("future_sensitivity")
                        if isinstance(fsens, Mapping) and bool(fsens.get("checked")):
                            if bool(fsens.get("future_ignored")):
                                inline_unused.append(tid)
                        elif tid in cand_evals_map:
                            fallback_benches.append(fb)
                    fb_warns = (
                        probe_future_sensitivity_warnings(
                            fallback_benches,
                            staging / "template",
                            LOCAL_STAGE,
                            self.runtime,
                            limits=self.limits,
                            evals_map=cand_evals_map,
                            cancel=self._judge_cancel,
                            model_context=self.model_context if self._model_tools_enabled() else None,
                        )
                        if fallback_benches
                        else []
                    )
                    if inline_unused:
                        if fb_warns:
                            extra_tids = [
                                fb.task.id for fb in fallback_benches
                                if any(fb.task.id in w for w in fb_warns) and fb.task.id not in inline_unused
                            ]
                            warnings.extend(_format_future_sensitivity_warning([*inline_unused, *extra_tids]))
                        else:
                            warnings.extend(_format_future_sensitivity_warning(inline_unused))
                    elif fb_warns:
                        warnings.extend(fb_warns)
                if (
                    predictor_changed
                    and (staging / "template" / "predictor.py").is_file()
                    and cand_evals_map
                ):
                    fk_drop_warns, orig_mut_warns = self._run_cached_blackbox_integrity_audit(
                        all_benches,
                        staging / "template",
                        tpl_digest=cand_tpl_digest,
                        evals_map=cand_evals_map,
                        reports=reports,
                    )
                    warnings.extend(fk_drop_warns)
                    warnings.extend(orig_mut_warns)
                task_ids = [bench.task.id for bench in all_benches]
                sig = _template_signature(reports, task_ids)
                checked_tpl_sig = sig
                inc_sig = _template_signature(reference, task_ids)
                blocked_sig = False
                if not non_template_changed and sig is not None and sig == inc_sig:
                    is_speedup, ratio, ref_total, cand_total, ref_max, cand_max = _verified_runtime_speedup(
                        reports, reference, task_ids
                    )
                    if is_speedup:
                        warnings.append(
                            f"检测到逐位一致的性能加速重构（本地总耗时 {ref_total:.1f}s → {cand_total:.1f}s，"
                            f"单任务峰值 {ref_max:.1f}s → {cand_max:.1f}s，约提速 {ratio:.1f}×），已豁免功能重复拦截；"
                            "注意纯提速版本不直接改变确定性模板得分，需靠释放的内循环试错时间或叠加模型/护栏改动才能跨过终审采纳门槛。"
                        )
                    else:
                        if not problems:
                            func_duplicate = True
                        problems.append(
                            "模板虽修改了代码，但在全部训练任务本地检验期上的逐时刻预测与在任版本模板完全一致"
                            "（常见原因：新增分支被 try/except 静默吞掉回退，或门控条件从未触发）；请修复后再提交。"
                        )
                        blocked_sig = True
                elif base_label and base_label in self.archived and sig is not None:
                    arch_obj = self.archived[base_label]
                    arch_reports = self._archive_smoke(base_label)
                    arch_sig = _template_signature(arch_reports, task_ids)
                    if sig == arch_sig:
                        arch_tpl_edited = any(line.startswith("template/") for line in edit_pair[1])
                        arch_other_edited = (
                            non_template_changed
                            if base_scope == "template"
                            else (
                                any(not item["path"].startswith("template/") and item["path"] != "harness.toml"
                                    for item in diff(arch_obj.root, staging))
                                or harness.agent != arch_obj.agent
                            )
                        )
                        if name in self.clean_slate_slots:
                            if not problems:
                                func_duplicate = True
                            problems.append(
                                f"Clean-Slate 岛屿重置槽位 {name} 的模板预测与最小起点 {base_label} 完全一致"
                                "（尚未构建有效异构模型）；请在重置后的模板上实现新范式后再提交。"
                            )
                            blocked_sig = True
                        elif behavior_digest(arch_obj) in self.known and not arch_other_edited:
                            is_speedup, ratio, ref_total, cand_total, ref_max, cand_max = _verified_runtime_speedup(
                                reports, arch_reports, task_ids
                            )
                            if is_speedup:
                                warnings.append(
                                    f"检测到相对起点存档 {base_label} 的逐位一致性能加速重构"
                                    f"（本地总耗时 {ref_total:.1f}s → {cand_total:.1f}s，"
                                    f"单任务峰值 {ref_max:.1f}s → {cand_max:.1f}s，约提速 {ratio:.1f}×），"
                                    "已豁免功能重复拦截；注意纯提速版本不直接改变确定性模板得分，"
                                    "建议结合内循环试错空间或叠加模型/护栏改动。"
                                )
                            else:
                                if not problems:
                                    func_duplicate = True
                                problems.append(
                                    f"模板在全部训练任务本地检验期上的逐时刻预测与已比较过的起点存档 {base_label} "
                                    "完全一致（新增门控或修改未产生任何预测变化）；"
                                    "请检查条件是否触发或是否存在静默异常回退。"
                                )
                                blocked_sig = True
                        elif arch_tpl_edited:
                            warnings.append(
                                f"提醒：相对起点存档 {base_label} 修改了 template/，"
                                f"但在全部训练任务本地检验期上的预测与 {base_label} 完全一致，"
                                "请检查新增分支是否生效。"
                            )
                if (
                    not blocked_sig
                    and self.stagnant_rounds >= 1
                    and name in self.paradigm_switch_slots
                    and inc_err_corr is not None
                    and inc_err_corr >= PARADIGM_SWITCH_MAX_ERR_CORR
                ):
                    cand_gain = (cand_mean - inc_mean) if (cand_mean is not None and inc_mean is not None) else 0.0
                    if cand_gain < PARADIGM_SWITCH_BREAKTHROUGH_GAIN:
                        inc_tpl_fams = self._incumbent_model_families()
                        eff_cand_fams_nov = checked_tpl_families or cand_tpl_families
                        added_fams = sorted(eff_cand_fams_nov - inc_tpl_fams)
                        paired_local_deltas = [
                            float(rep["score"]) - float(reference[tid]["score"])
                            for tid, rep in reports.items()
                            if rep.get("status") == "ok"
                            and isinstance(rep.get("score"), (int, float))
                            and not isinstance(rep.get("score"), bool)
                            and isinstance((reference.get(tid) or {}).get("score"), (int, float))
                            and not isinstance((reference.get(tid) or {}).get("score"), bool)
                        ]
                        all_tasks_improved = (
                            len(paired_local_deltas) >= 2
                            and len(paired_local_deltas) == len(reports)
                            and all(d > 0.001 for d in paired_local_deltas)
                            and cand_gain >= 0.003
                        )
                        if added_fams or all_tasks_improved:
                            reason_parts: list[str] = []
                            if added_fams:
                                reason_parts.append(f"引入新模型族 {', '.join(added_fams[:3])}")
                            if all_tasks_improved:
                                reason_parts.append(
                                    f"全部 {len(paired_local_deltas)}/{len(reports)} 个任务"
                                    f"本地一致正向（均增 {cand_gain:+.4f}）"
                                )
                            warnings.append(
                                f"⚠ 停滞期高相关软提醒：候选 {name} 原始本地误差相关性 {inc_err_corr:.4f}"
                                f"（≥ {PARADIGM_SWITCH_MAX_ERR_CORR:.3f}），但因{'且'.join(reason_parts)}，"
                                "已降级为提醒放行（切勿为强压相关性而附加破坏性边界清洗或噪声扰动）。"
                            )
                        else:
                            problems.append(
                                f"停滞期行为新颖性硬拦截：候选 {name} 为范式切换/岛屿重置槽位，"
                                f"但与在任模板在本地检验期上的误差相关性高达 {inc_err_corr:.4f}"
                                f"（≥ 上限 {PARADIGM_SWITCH_MAX_ERR_CORR:.3f}），仍坍缩在原局部最优盆地；"
                                "请换用异构模型族或特征范式后再提交。"
                            )
                            blocked_sig = True
                if not blocked_sig and not non_template_changed and not problems:
                    final_sig = sig
                    final_tpl_digest = cand_tpl_digest
                    final_tpl_mean = cand_mean
        elif (
            not template_changed
            and non_template_changed
            and not untouched_seeded
            and self.smoke is not None
            and self.incumbent is not None
            and (self.pinned or harness.agent.model == self.incumbent.agent.model)
        ):
            try:
                inc_ref = self.incumbent_smoke()
                inc_ref_mean = self._reports_mean_score(inc_ref)
            except Cancelled:
                raise
            except Exception:
                inc_ref_mean = None
            if inc_ref_mean is not None and inc_ref_mean <= COLD_START_NAIVE_LOCAL_SCORE:
                cold_start_prose_only = not problems
                problems.append(
                    f"冷启动纯文稿拦截：当前在任模板仍为朴素基线（本地均分 {inc_ref_mean:.4f} ≤ "
                    f"{COLD_START_NAIVE_LOCAL_SCORE:.2f}），禁止提交未改动 `template/` 的纯指令/文档候选；"
                    "纯文稿改动会绕过模板本地检验与反事实探针门控，并迫使内循环每回合从零重造基线。"
                    "请先在 `variants/` 构建并通过双折筛选与探针门控的通用强基线模板写入 `template/` 后再提交。"
                )
        if changes and not dead_end_checked:
            problems.extend(self.dead_end_problems(
                name, mine=edit_pair[1], cand_families=cand_tpl_families, template_changed=template_changed,
            ))
            warnings.extend(self.dead_end_warnings(
                name, mine=edit_pair[1], is_scalar_only=scalar_only,
                changes=changes, summary=harness.summary, proposal=raw_proposal,
                cand_families=cand_tpl_families, template_changed=template_changed,
            ))
        proposal = raw_proposal
        is_placeholder_prop = len(_proposal_body_text(proposal)) < PROPOSAL_MIN
        if is_placeholder_prop and changes:
            # a candidate is judged by its episodes, not its write-up: until 0.6.0 a missing proposal kept a checked
            # candidate from running, and a generation whose evolver wrote none had nothing to compare
            warnings.append(f"proposals/{name}.md 还没有写（写清改动、依据、预期和风险）。会话结束时仍没有，"
                            "宿主用摘要和"
                            "改动文件生成占位提案，以后各代只能读到这些")
            proposal = placeholder_proposal(name, harness.summary, changes, base_label)
        hyp_spec = parse_hypothesis(raw_proposal) if not is_placeholder_prop else parse_hypothesis("")
        if changes and not is_placeholder_prop:
            cand_profile = extract_change_profile(
                changes,
                summary=harness.summary,
                proposal=raw_proposal,
                hypothesis=hyp_spec,
                template_dir=(staging / "template" if (staging / "template").is_dir() else None),
                runtime_reports=executed_reports,
            )
            warnings.extend(hypothesis_warnings(
                raw_proposal,
                is_placeholder=is_placeholder_prop,
                template_mechanisms=cand_profile["mechanism_tags"],
            ))
        status = (
            "unchanged" if (not changes or untouched_seeded)
            else "duplicate" if (same is not None or func_duplicate)
            else "invalid" if problems
            else "proposed"
        )
        agent_changed = asdict(harness.agent) != asdict(self.incumbent.agent)
        template_only = (
            status == "proposed"
            and template_changed
            and not agent_changed
            and all(item["path"].startswith("template/") or item["path"] == "harness.toml" for item in changes)
        )
        result = {"name": name, "ok": status == "proposed", "status": status, "digest": harness.digest,
                  "summary": harness.summary, "agent": asdict(harness.agent), "problems": problems,
                  "warnings": warnings, "changes": changes, "smoke": smoke, "proposal": proposal,
                  "scalar_only": scalar_only, "template_only": template_only,
                  **({"cold_start_prose_only": True} if cold_start_prose_only else {}),
                  "origin_label": origin_label,
                  "non_template_shell_digest": shell_digest,
                  **(
                      {"artifact_digests": list(mt_scan.get("artifact_digests") or [])}
                      if (
                          self._model_tools_enabled()
                          or mt_scan.get("uses_model_tools")
                          or mt_scan.get("artifact_digests")
                      )
                      else {}
                  ),
                  **({"template_digest": cand_tpl_digest_full} if cand_tpl_digest_full else {}),
                  **({"template_sig": list(checked_tpl_sig)} if checked_tpl_sig is not None else {}),
                  **({"hypothesis": hyp_spec.to_dict()} if hyp_spec.has_frontmatter else {}),
                  "base": {"label": base_label, "digest": self.archived[base_label].digest}
                  if (base_label and base_label in self.archived) else None,
                  "ignored": [f"{item}（不属于 Harness 的目录结构，已忽略）" for item in ignored]}
        with self._lock:
            if self._reset_epochs.get(name, 0) == epoch:
                self._edits[name] = edit_pair
                if status == "proposed":
                    self._scalar_only[name] = scalar_only
                else:
                    self._scalar_only.pop(name, None)
                if checked_tpl_digest is None:
                    self._checked_template_digests.pop(name, None)
                    self._checked_template_families.pop(name, None)
                    self._checked_template_sigs.pop(name, None)
                else:
                    self._checked_template_digests[name] = checked_tpl_digest
                    self._checked_template_families[name] = checked_tpl_families
                    if checked_tpl_sig is not None:
                        self._checked_template_sigs[name] = checked_tpl_sig
                    else:
                        self._checked_template_sigs.pop(name, None)
                if final_sig is None:
                    self._template_sigs.pop(name, None)
                    self._template_digests.pop(name, None)
                    self._template_means.pop(name, None)
                else:
                    self._template_sigs[name] = final_sig
                    if final_tpl_digest is not None:
                        self._template_digests[name] = final_tpl_digest
                    if final_tpl_mean is not None:
                        self._template_means[name] = final_tpl_mean
                self.checks[name] = {key: value for key, value in result.items() if key != "changes"}
        return result, staging, epoch, raw_proposal, edit_pair, final_sig

    def _judge_template_stage(
        self,
        template: Path,
        folder: Path,
        *,
        stage: str,
        benches: Sequence[Bench],
        cache: dict[tuple[str, tuple[str, ...]], dict[str, dict[str, Any]]],
        prefix: str,
        max_workers: int | None = None,
        cancel_override: Any = None,
        budget_event: threading.Event | None = None,
        total_seconds_cap: float | None = None,
        run_probes: bool | None = None,
        probe_sample_size: int = FULL_PROBE_SAMPLE_SIZE,
    ) -> dict[str, dict[str, Any]]:
        """Judge ``template`` on ``stage`` across ``benches`` in parallel with content-digest caching."""

        if not benches:
            return {}
        want_probes = (
            bool(run_probes)
            if run_probes is not None
            else bool(getattr(getattr(self, "suite_gates", None), "require_probes", False))
        )
        key = template_digest(template)
        bench_digs = tuple(b.digest for b in benches)
        mt_dig = self._model_tools_digest()
        cache_key = (key, bench_digs)
        shared_key = smoke_cache_key(stage, key, bench_digs, self.limits, model_tools_digest=mt_dig)
        evals_store = self._evals_store()
        full_benches = self._stage_benches(stage)
        is_strict_subset = bool(full_benches and len(full_benches) != len(benches))
        full_digs = tuple(b.digest for b in full_benches) if is_strict_subset else ()
        full_cache_key = (key, full_digs) if is_strict_subset else None
        full_shared_key = (
            smoke_cache_key(stage, key, full_digs, self.limits, model_tools_digest=mt_dig)
            if is_strict_subset
            else None
        )
        with self._lock:
            known = cache.get(cache_key)
            if known is None and self._shared_judged is not None:
                known = self._shared_judged.get(shared_key)
                if known is not None:
                    self._shared_judged[shared_key] = self._shared_judged.pop(shared_key)
                    cache[cache_key] = _cacheable_stage_reports(known)
            if known is None and is_strict_subset and full_cache_key is not None and full_shared_key is not None:
                # Subset hit from a full-suite cached evaluation (e.g. scope="fast" after scope="full")
                full_known = cache.get(full_cache_key)
                if full_known is None and self._shared_judged is not None:
                    full_known = self._shared_judged.get(full_shared_key)
                if full_known is not None:
                    sliced = {b.task.id: full_known[b.task.id] for b in benches if b.task.id in full_known}
                    if len(sliced) == len(benches):
                        known = _cacheable_stage_reports(sliced)
                        cache[cache_key] = copy.deepcopy(known)
            if known is not None and shared_key in evals_store:
                evals_store[shared_key] = evals_store.pop(shared_key)

        def _parent_cancelled() -> bool:
            return bool(
                (self.cancel is not None and self.cancel.is_set())
                or (self._judge_cancel is not None and self._judge_cancel.is_set())
            )

        def _budget_expired_only() -> bool:
            return bool(budget_event is not None and budget_event.is_set() and not _parent_cancelled())

        def _store_cached_reports(incoming: Mapping[str, Mapping[str, Any]]) -> None:
            merged_local = _merge_cacheable_stage_reports(cache.get(cache_key), incoming)
            cache[cache_key] = copy.deepcopy(merged_local)
            if self._shared_judged is not None:
                existing_shared = self._shared_judged.pop(shared_key, None)
                merged_shared = _merge_cacheable_stage_reports(existing_shared, merged_local)
                while len(self._shared_judged) >= MAX_SHARED_JUDGED:
                    self._shared_judged.pop(next(iter(self._shared_judged)), None)
                self._shared_judged[shared_key] = copy.deepcopy(merged_shared)
            # Propagate any valid subset probes back into an existing full-suite cache entry so
            # subsequent full-suite calls never re-run already-completed tasks (and never downgrade).
            if is_strict_subset and full_cache_key is not None and full_shared_key is not None:
                for store_dict, fkey in (
                    (cache, full_cache_key),
                    (self._shared_judged, full_shared_key),
                ):
                    if store_dict is None or fkey not in store_dict:
                        continue
                    full_entry = store_dict[fkey]
                    if not isinstance(full_entry, dict):
                        continue
                    updated_full = dict(full_entry)
                    changed_full = False
                    for tid, sub_rep in merged_local.items():
                        if tid not in updated_full or not isinstance(updated_full[tid], Mapping):
                            continue
                        best_p = _prefer_probe_summary(updated_full[tid].get("probes"), sub_rep.get("probes"))
                        if best_p is not None and best_p != updated_full[tid].get("probes"):
                            updated_full[tid] = {**updated_full[tid], "probes": best_p}
                            changed_full = True
                        elif best_p is None and "probes" in updated_full[tid]:
                            cleaned_task = dict(updated_full[tid])
                            cleaned_task.pop("probes", None)
                            updated_full[tid] = cleaned_task
                            changed_full = True
                        sub_diag = sub_rep.get("diagnostics")
                        if (
                            isinstance(sub_diag, Mapping)
                            and not _is_transient_diagnostic_summary(sub_diag)
                            and (
                                "diagnostics" not in updated_full[tid]
                                or _is_transient_diagnostic_summary(updated_full[tid].get("diagnostics"))
                            )
                        ):
                            updated_full[tid] = {**updated_full[tid], "diagnostics": copy.deepcopy(dict(sub_diag))}
                            changed_full = True
                    if changed_full:
                        store_dict[fkey] = updated_full
        cancel = cancel_override if cancel_override is not None else self._judge_cancel
        if self._model_tools_enabled():
            local_limits = replace(
                self.limits,
                total_seconds=min(self.limits.total_seconds, SCREEN_TASK_TOTAL_SECONDS_MODELS),
                fit_seconds=min(self.limits.fit_seconds, SCREEN_TASK_FIT_SECONDS_MODELS),
                forecast_seconds=min(self.limits.forecast_seconds, SCREEN_TASK_FORECAST_SECONDS_MODELS),
            )
        else:
            local_limits = replace(
                self.limits,
                total_seconds=min(self.limits.total_seconds, SCREEN_TASK_TOTAL_SECONDS),
                fit_seconds=min(self.limits.fit_seconds, SCREEN_TASK_FIT_SECONDS),
                forecast_seconds=min(self.limits.forecast_seconds, SCREEN_TASK_FORECAST_SECONDS),
            )
        capped_total: float | None = None
        if total_seconds_cap is not None and total_seconds_cap > 0:
            capped_total = min(local_limits.total_seconds, float(total_seconds_cap))
            local_limits = replace(
                local_limits,
                total_seconds=capped_total,
                fit_seconds=min(local_limits.fit_seconds, capped_total),
                forecast_seconds=min(local_limits.forecast_seconds, capped_total),
            )
        judge_model_ctx = self.model_context
        if self._model_tools_enabled() and capped_total is not None and is_dataclass(judge_model_ctx):
            cur_tc = float(getattr(judge_model_ctx, "tool_call_seconds", DEFAULT_TOOL_CALL_SECONDS))
            raw_wu = getattr(judge_model_ctx, "warmup_call_seconds", None)
            cur_wu = float(raw_wu) if isinstance(raw_wu, (int, float)) and raw_wu > 0 else DEFAULT_TSFM_WARMUP_SECONDS
            judge_model_ctx = replace(
                judge_model_ctx,
                tool_call_seconds=min(cur_tc, capped_total),
                warmup_call_seconds=min(cur_wu, capped_total),
            )
        eff_probe_sample_size = max(1, int(probe_sample_size))
        if known is not None:
            result_known = copy.deepcopy(known)
            cache_dirty = False
            cacheable_known: dict[str, dict[str, Any]] | None = None
            if stage == LOCAL_STAGE:
                missing_diag_benches = []
                for b in benches:
                    if not getattr(b.task, "diagnostics", None):
                        continue
                    rep_b = result_known.get(b.task.id, {})
                    if rep_b.get("status") != "ok":
                        continue
                    existing_d = rep_b.get("diagnostics")
                    if "diagnostics" not in rep_b or _is_transient_diagnostic_summary(existing_d):
                        missing_diag_benches.append(b)
                if missing_diag_benches:
                    cached_ev_map_diag = self._get_cached_evals(stage, key, benches, allow_subset=True) or {}
                    cacheable_known = _cacheable_stage_reports(known)
                    for b in missing_diag_benches:
                        ev_b = cached_ev_map_diag.get(b.task.id)
                        if ev_b is None:
                            prog_d = folder / f"{prefix}-diag-{b.task.id.replace(':', '_')}"
                            shutil.rmtree(prog_d, ignore_errors=True)
                            shutil.copytree(template, prog_d)
                            try:
                                _rep_d, ev_b = _call_judge_program(
                                    judge_program,
                                    b,
                                    prog_d,
                                    stage,
                                    self.runtime,
                                    limits=local_limits,
                                    cancel=cancel,
                                    check_runtime_diagnostics=True,
                                    **({"model_context": judge_model_ctx} if self._model_tools_enabled() else {}),
                                )
                            except Cancelled:
                                if _budget_expired_only():
                                    ev_b = None
                                else:
                                    raise
                            except Exception:
                                ev_b = None
                        dsum = evaluate_program_diagnostics(b, ev_b)
                        if dsum is not None:
                            result_known[b.task.id] = {**result_known[b.task.id], "diagnostics": dsum}
                            if not _is_transient_diagnostic_summary(dsum):
                                cacheable_known[b.task.id] = {
                                    **cacheable_known[b.task.id],
                                    "diagnostics": copy.deepcopy(dsum),
                                }
                                cache_dirty = True
            if stage == LOCAL_STAGE and want_probes:
                missing_probe_benches = []
                for b in benches:
                    if not getattr(b.task, "probes", None):
                        continue
                    rep_b = result_known.get(b.task.id, {})
                    if rep_b.get("status") != "ok":
                        continue
                    existing_p = rep_b.get("probes")
                    existing_sz = _probe_sample_size_of(existing_p)
                    if (
                        "probes" not in rep_b
                        or _is_transient_probe_summary(existing_p)
                        or (existing_sz is not None and existing_sz < eff_probe_sample_size)
                    ):
                        missing_probe_benches.append(b)
                if missing_probe_benches:
                    cached_ev_map = self._get_cached_evals(stage, key, benches, allow_subset=True) or {}

                    def _fill_probe(bench_i: Bench) -> tuple[str, dict[str, Any] | None]:
                        if _budget_expired_only():
                            return bench_i.task.id, probe_failure_summary(bench_i, "probe_budget_expired")
                        try:
                            psum = run_program_counterfactual_probes(
                                bench_i,
                                template,
                                stage,
                                self.runtime,
                                limits=local_limits,
                                base_evaluation=cached_ev_map.get(bench_i.task.id),
                                sample_size=eff_probe_sample_size,
                                cancel=cancel,
                                model_context=judge_model_ctx if self._model_tools_enabled() else None,
                            )
                        except Cancelled:
                            if _budget_expired_only():
                                psum = probe_failure_summary(bench_i, "probe_budget_expired")
                            else:
                                raise
                        except SandboxUnavailable:
                            psum = probe_failure_summary(bench_i, "probe_sandbox_unavailable")
                        except Exception as exc:
                            psum = probe_failure_summary(bench_i, f"probe_error_{type(exc).__name__}")
                        if (
                            isinstance(psum, Mapping)
                            and not _is_transient_probe_summary(psum)
                            and "sample_size" not in psum
                        ):
                            psum = {**psum, "sample_size": eff_probe_sample_size}
                        return bench_i.task.id, psum

                    if cacheable_known is None:
                        cacheable_known = _cacheable_stage_reports(known)
                    w_cap = self.workers if max_workers is None else max(1, min(self.workers, int(max_workers)))
                    p_workers = min(len(missing_probe_benches), w_cap)
                    with ThreadPoolExecutor(max_workers=p_workers, thread_name_prefix="template-probe") as pool:
                        for tid, psum in pool.map(_fill_probe, missing_probe_benches):
                            if psum is not None:
                                result_known[tid] = {**result_known[tid], "probes": psum}
                                if not _is_transient_probe_summary(psum):
                                    cacheable_known[tid] = {**cacheable_known[tid], "probes": copy.deepcopy(psum)}
                                    cache_dirty = True
            if cache_dirty and cacheable_known is not None:
                with self._lock:
                    _store_cached_reports(cacheable_known)
            return result_known
        judge_extra: dict[str, Any] = (
            {"model_context": judge_model_ctx} if self._model_tools_enabled() else {}
        )

        def _budget_capped(reason: str) -> tuple[dict[str, Any], Any]:
            return (
                {
                    "status": "budget_capped",
                    "score": None,
                    "coverage": 0.0,
                    "fit_seconds": None,
                    "seconds": 0.0,
                    "errors": [reason],
                    "stderr": "",
                    "cells": [],
                },
                None,
            )

        def one(index: int) -> tuple[dict[str, Any], Any]:
            if budget_event is not None and budget_event.is_set() and not _parent_cancelled():
                return _budget_capped("variant screening budget expired before task started")
            bench_i = benches[index]
            program = folder / f"{prefix}-{index}"
            shutil.rmtree(program, ignore_errors=True)
            shutil.copytree(template, program)
            planned_scenarios: list[ProbeScenario] | None = None
            if (
                stage == LOCAL_STAGE
                and want_probes
                and getattr(bench_i.task, "probes", None)
                and self.runtime is not None
                and run_program_counterfactual_probes is _REAL_RUN_PROGRAM_PROBES
                and _accepts_kwarg(judge_program, "probe_scenarios")
                and not _budget_expired_only()
            ):
                try:
                    cand_scenarios = plan_local_probe_scenarios(
                        bench_i, stage, sample_size=eff_probe_sample_size
                    )
                    if cand_scenarios:
                        planned_scenarios = cand_scenarios
                except Exception:
                    planned_scenarios = None
            inline_runs: list[Any] | None = None
            try:
                raw_judged = _call_judge_program(
                    judge_program,
                    bench_i,
                    program,
                    stage,
                    self.runtime,
                    limits=local_limits,
                    cancel=cancel,
                    check_runtime_diagnostics=(stage == LOCAL_STAGE),
                    probe_scenarios=planned_scenarios,
                    **judge_extra,
                )
            except Cancelled:
                if budget_event is not None and budget_event.is_set() and not _parent_cancelled():
                    return _budget_capped("variant screening budget expired while evaluating task")
                raise
            if isinstance(raw_judged, tuple) and len(raw_judged) == 3:
                report, evaluation, inline_runs = raw_judged
            else:
                report, evaluation = raw_judged
            if report.get("status") == "ok":
                fd = _forecast_digest(evaluation)
                if fd is not None:
                    report = {**report, "forecast_digest": fd}
                if stage == LOCAL_STAGE:
                    diag_sum = evaluate_program_diagnostics(bench_i, evaluation)
                    if diag_sum is not None:
                        report = {**report, "diagnostics": diag_sum}
                    if want_probes and getattr(bench_i.task, "probes", None):
                        if inline_runs is not None:
                            try:
                                probe_sum: dict[str, Any] | None = run_program_counterfactual_probes(
                                    bench_i,
                                    program,
                                    stage,
                                    self.runtime,
                                    limits=local_limits,
                                    base_evaluation=evaluation,
                                    sample_size=eff_probe_sample_size,
                                    cancel=cancel,
                                    model_context=judge_model_ctx if self._model_tools_enabled() else None,
                                    precomputed_runs=inline_runs,
                                )
                            except Cancelled:
                                if _budget_expired_only():
                                    probe_sum = probe_failure_summary(bench_i, "probe_budget_expired")
                                else:
                                    raise
                            except SandboxUnavailable:
                                probe_sum = probe_failure_summary(bench_i, "probe_sandbox_unavailable")
                            except Exception as exc:
                                probe_sum = probe_failure_summary(bench_i, f"probe_error_{type(exc).__name__}")
                        elif _budget_expired_only():
                            probe_sum = probe_failure_summary(bench_i, "probe_budget_expired")
                        else:
                            try:
                                probe_sum = run_program_counterfactual_probes(
                                    bench_i,
                                    program,
                                    stage,
                                    self.runtime,
                                    limits=local_limits,
                                    base_evaluation=evaluation,
                                    sample_size=eff_probe_sample_size,
                                    cancel=cancel,
                                    model_context=judge_model_ctx if self._model_tools_enabled() else None,
                                )
                            except Cancelled:
                                if _budget_expired_only():
                                    probe_sum = probe_failure_summary(bench_i, "probe_budget_expired")
                                else:
                                    raise
                            except SandboxUnavailable:
                                probe_sum = probe_failure_summary(bench_i, "probe_sandbox_unavailable")
                            except Exception as exc:
                                probe_sum = probe_failure_summary(bench_i, f"probe_error_{type(exc).__name__}")
                        if probe_sum is not None:
                            if (
                                isinstance(probe_sum, Mapping)
                                and not _is_transient_probe_summary(probe_sum)
                                and "sample_size" not in probe_sum
                            ):
                                probe_sum = {**probe_sum, "sample_size": eff_probe_sample_size}
                            report = {**report, "probes": probe_sum}
            return report, evaluation

        worker_cap = self.workers if max_workers is None else max(1, min(self.workers, int(max_workers)))
        workers = min(len(benches), worker_cap)
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="template-check") as pool:
            judged_pairs = list(pool.map(one, range(len(benches))))
        reports = [pair[0] for pair in judged_pairs]
        mt_task_secs = [
            sec
            for r in reports
            if isinstance(r, Mapping) and (sec := finite_float(r.get("model_tool_seconds"))) is not None and sec > 0.0
        ]
        if mt_task_secs and not self._inner_model_telemetry_suppressed():
            eff_parallel = max(1, min(workers, len(mt_task_secs)))
            mt_batch_sec = max(max(mt_task_secs), sum(mt_task_secs) / eff_parallel)
            self._record_model_telemetry(seconds=mt_batch_sec)
        evals = {
            bench.task.id: pair[1]
            for bench, pair in zip(benches, judged_pairs, strict=True)
            if pair[0].get("status") == "ok" and pair[1] is not None
        }
        result = {bench.task.id: report for bench, report in zip(benches, reports, strict=True)}
        if all(report["status"] == "ok" for report in reports):
            with self._lock:
                _store_cached_reports(result)
                if len(evals) == len(benches):
                    evals_store.pop(shared_key, None)
                    while len(evals_store) >= MAX_SHARED_EVALS:
                        evals_store.pop(next(iter(evals_store)), None)
                    evals_store[shared_key] = evals
                self._partial_evals.pop(shared_key, None)
        elif evals:
            with self._lock:
                self._partial_evals.pop(shared_key, None)
                while len(self._partial_evals) >= 32:
                    self._partial_evals.pop(next(iter(self._partial_evals)), None)
                self._partial_evals[shared_key] = evals
        return result

    def _judge_template(
        self, template: Path, folder: Path, *, benches: Sequence[Bench] | None = None,
        max_workers: int | None = None,
        cancel_override: Any = None,
        budget_event: threading.Event | None = None,
        total_seconds_cap: float | None = None,
        run_probes: bool | None = None,
        probe_sample_size: int = FULL_PROBE_SAMPLE_SIZE,
    ) -> dict[str, dict[str, Any]]:
        """Judge reports of a template on local check across ``benches`` (all check tasks by default)."""

        target = list(benches) if benches is not None else self._all_benches()
        return self._judge_template_stage(
            template, folder, stage=LOCAL_STAGE, benches=target,
            cache=self._judged, prefix="program", max_workers=max_workers,
            cancel_override=cancel_override, budget_event=budget_event,
            total_seconds_cap=total_seconds_cap,
            run_probes=run_probes,
            probe_sample_size=probe_sample_size,
        )

    def _judge_template_pre(
        self, template: Path, folder: Path, *, benches: Sequence[Bench] | None = None,
        max_workers: int | None = None,
        cancel_override: Any = None,
        budget_event: threading.Event | None = None,
        total_seconds_cap: float | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Judge a template on ``calibration_pre`` for tasks supporting the earlier walk-forward fold."""

        source = list(benches) if benches is not None else self._all_benches()
        eligible = [bench for bench in source if calibration_pre_stage(bench) is not None]
        return self._judge_template_stage(
            template, folder, stage=PRE_LOCAL_STAGE, benches=eligible,
            cache=self._judged_pre, prefix="pre-program", max_workers=max_workers,
            cancel_override=cancel_override, budget_event=budget_event,
            total_seconds_cap=total_seconds_cap,
        )

    @staticmethod
    def _smoke_entries(
        reports: Mapping[str, Mapping[str, Any]], *, include_details: bool = True
    ) -> dict[str, dict[str, Any]]:
        entries: dict[str, dict[str, Any]] = {}
        for task, report in reports.items():
            ok = report["status"] == "ok"
            cov = finite_float(report.get("coverage"))
            origins_raw = report.get("origins")
            entry: dict[str, Any] = {
                "status": report["status"],
                "score": report["score"] if ok else None,
                "coverage": cov if cov is not None else (0.0 if not ok else None),
                "horizons": report_horizon_scores(report) if ok else {},
            }
            if isinstance(origins_raw, int) and not isinstance(origins_raw, bool):
                entry["origins"] = origins_raw
            if include_details:
                entry["seconds"] = (
                    float(report["seconds"])
                    if ok and isinstance(report.get("seconds"), (int, float))
                    else None
                )
                entry["forecast_digest"] = report.get("forecast_digest") if ok else None
                diag = report.get("diagnostics")
                if isinstance(diag, Mapping) and diag:
                    entry["diagnostics"] = copy.deepcopy(dict(diag))
                probes = report.get("probes")
                if isinstance(probes, Mapping) and probes and not _is_transient_probe_summary(probes):
                    entry["probes"] = copy.deepcopy(dict(probes))
                mt_ec = int(report.get("model_tool_error_count") or 0)
                if mt_ec > 0:
                    entry["model_tool_error_count"] = mt_ec
                    if report.get("model_tool_errors"):
                        entry["model_tool_errors"] = list(report["model_tool_errors"][:5])
                    if report.get("last_model_tool_error"):
                        entry["last_model_tool_error"] = str(report["last_model_tool_error"])
                raw_cells = report.get("cells")
                if ok and isinstance(raw_cells, Sequence):
                    clean_cells = [
                        {"cell": str(c["cell"]), "skill": float(c["skill"])}
                        for c in raw_cells
                        if isinstance(c, Mapping)
                        and c.get("cell") is not None
                        and finite_float(c.get("skill")) is not None
                    ]
                    if clean_cells:
                        entry["cells"] = clean_cells
            entries[task] = entry
        return entries

    def incumbent_pre_smoke(self, benches: Sequence[Bench] | None = None) -> dict[str, dict[str, Any]]:
        with self._incumbent_lock:
            if benches is not None and self._incumbent_pre_smoke is not None:
                return {b.task.id: self._incumbent_pre_smoke[b.task.id]
                        for b in benches if b.task.id in self._incumbent_pre_smoke}
            if benches is not None:
                template = self.incumbent.root / "template"
                if not (template / "predictor.py").is_file():
                    return {}
                reports = self._judge_template_pre(template, self.root / "checks" / "incumbent-pre-sub",
                                                   benches=benches)
                return self._smoke_entries(reports, include_details=False)
            if self._incumbent_pre_smoke is None:
                template = self.incumbent.root / "template"
                if not (template / "predictor.py").is_file():
                    self._incumbent_pre_smoke = {}
                else:
                    reports = self._judge_template_pre(template, self.root / "checks" / "incumbent-pre")
                    self._incumbent_pre_smoke = self._smoke_entries(reports, include_details=False)
            return self._incumbent_pre_smoke

    def _smoke_summary(
        self,
        template: Path | None,
        check_dir: Path,
        *,
        run_probes: bool = False,
        probe_sample_size: int = FULL_PROBE_SAMPLE_SIZE,
    ) -> dict[str, dict[str, Any]]:
        if template is None or not (template / "predictor.py").is_file():
            return {bench.task.id: {"status": "no_template", "score": None} for bench in (self.smoke, *self.others)}
        return self._smoke_entries(
            self._judge_template(
                template,
                check_dir,
                run_probes=run_probes,
                probe_sample_size=probe_sample_size,
            )
        )

    def _record_incumbent_probes_from_entries(self, entries: Mapping[str, Mapping[str, Any]]) -> None:
        cache_map: dict[str, dict[str, Any]] = dict(self._incumbent_probes or {})
        changed = False
        for tid, ent in entries.items():
            if not isinstance(ent, Mapping) or not isinstance(ent.get("probes"), Mapping):
                continue
            best_p = _prefer_probe_summary(cache_map.get(tid), ent["probes"])
            if best_p is not None and best_p != cache_map.get(tid):
                cache_map[tid] = best_p
                changed = True
        if changed:
            self._incumbent_probes = cache_map

    def incumbent_smoke(
        self,
        benches: Sequence[Bench] | None = None,
        *,
        run_probes: bool = False,
        probe_sample_size: int = FULL_PROBE_SAMPLE_SIZE,
    ) -> dict[str, dict[str, Any]]:
        """The incumbent's own template on the same local checks, by task (judged once per session; concurrent
        checks wait for it): the reference for a candidate's template scores."""

        with self._incumbent_lock:
            template = self.incumbent.root / "template"
            has_tpl = (template / "predictor.py").is_file()
            if benches is not None and self._incumbent_smoke is not None:
                stale_sub = [
                    b
                    for b in benches
                    if has_tpl
                    and getattr(b.task, "diagnostics", None)
                    and b.task.id in self._incumbent_smoke
                    and self._incumbent_smoke[b.task.id].get("status") == "ok"
                    and (
                        "diagnostics" not in self._incumbent_smoke[b.task.id]
                        or _is_transient_diagnostic_summary(self._incumbent_smoke[b.task.id].get("diagnostics"))
                    )
                ]
                if stale_sub:
                    refreshed = self._judge_template(
                        template,
                        self.root / "checks" / "incumbent-diag-refresh",
                        benches=stale_sub,
                        run_probes=False,
                    )
                    for tid_r, ent_r in self._smoke_entries(refreshed).items():
                        if "diagnostics" in ent_r and tid_r in self._incumbent_smoke:
                            self._incumbent_smoke[tid_r] = {
                                **self._incumbent_smoke[tid_r],
                                "diagnostics": ent_r["diagnostics"],
                            }
                return {b.task.id: self._incumbent_smoke[b.task.id]
                        for b in benches if b.task.id in self._incumbent_smoke}
            if benches is not None:
                if not has_tpl:
                    return {b.task.id: {"status": "no_template", "score": None} for b in benches}
                reports = self._judge_template(
                    template,
                    self.root / "checks" / "incumbent-sub",
                    benches=benches,
                    run_probes=run_probes,
                    probe_sample_size=probe_sample_size,
                )
                entries = self._smoke_entries(reports)
                if run_probes:
                    self._record_incumbent_probes_from_entries(entries)
                return entries
            if self._incumbent_smoke is None:
                self._incumbent_smoke = self._smoke_summary(
                    template,
                    self.root / "checks" / "incumbent",
                    run_probes=run_probes,
                    probe_sample_size=probe_sample_size,
                )
                if run_probes:
                    self._record_incumbent_probes_from_entries(self._incumbent_smoke)
            elif has_tpl:
                stale_all = [
                    b
                    for b in self._all_benches()
                    if getattr(b.task, "diagnostics", None)
                    and b.task.id in self._incumbent_smoke
                    and self._incumbent_smoke[b.task.id].get("status") == "ok"
                    and (
                        "diagnostics" not in self._incumbent_smoke[b.task.id]
                        or _is_transient_diagnostic_summary(self._incumbent_smoke[b.task.id].get("diagnostics"))
                    )
                ]
                if stale_all:
                    refreshed = self._judge_template(
                        template,
                        self.root / "checks" / "incumbent-diag-refresh",
                        benches=stale_all,
                        run_probes=False,
                    )
                    for tid_r, ent_r in self._smoke_entries(refreshed).items():
                        if "diagnostics" in ent_r and tid_r in self._incumbent_smoke:
                            self._incumbent_smoke[tid_r] = {
                                **self._incumbent_smoke[tid_r],
                                "diagnostics": ent_r["diagnostics"],
                            }
            return self._incumbent_smoke

    def _incumbent_probe_summaries(
        self,
        *,
        benches: Sequence[Bench] | None = None,
        probe_sample_size: int = FULL_PROBE_SAMPLE_SIZE,
        total_seconds_cap: float | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Lazily compute and cache the incumbent template's local counterfactual probe summaries.

        Supports subset evaluation (e.g. ``scope="fast"`` at ``FAST_SCREEN_PROBE_SAMPLE_SIZE``) with
        per-task caching and sample-size upgrade so ``scope="fast"`` never blocks on evaluating all
        full-suite tasks at 32 samples, while ``check_candidate`` / ``scope="full"`` upgrades cleanly.
        """

        eff_sample_size = max(1, int(probe_sample_size))
        with self._incumbent_lock:
            target_benches = list(benches) if benches is not None else self._all_benches()
            probe_benches = [b for b in target_benches if getattr(b.task, "probes", None)]
            inc_root = getattr(self.incumbent, "root", None)
            template = (inc_root / "template") if isinstance(inc_root, Path) else None
            if not probe_benches or template is None or not (template / "predictor.py").is_file():
                if self._incumbent_probes is None and benches is None:
                    self._incumbent_probes = {}
                return {}
            cache_map: dict[str, dict[str, Any]] = dict(self._incumbent_probes or {})
            needed_benches = []
            for b in probe_benches:
                existing_p = cache_map.get(b.task.id)
                existing_sz = _probe_sample_size_of(existing_p)
                if (
                    b.task.id not in cache_map
                    or _is_transient_probe_summary(existing_p)
                    or (existing_sz is not None and existing_sz < eff_sample_size)
                ):
                    needed_benches.append(b)
            if needed_benches:
                reports = self._judge_template(
                    template,
                    self.root / "checks" / "incumbent-probes",
                    benches=needed_benches,
                    total_seconds_cap=total_seconds_cap,
                    run_probes=True,
                    probe_sample_size=eff_sample_size,
                )
                for tid, rep in reports.items():
                    if isinstance(rep, Mapping) and isinstance(rep.get("probes"), Mapping):
                        best_p = _prefer_probe_summary(cache_map.get(tid), rep["probes"])
                        if best_p is not None:
                            cache_map[tid] = best_p
                        else:
                            cache_map.pop(tid, None)
                self._incumbent_probes = cache_map
            if benches is None:
                return {tid: val for tid, val in cache_map.items() if not _is_transient_probe_summary(val)}
            return {
                b.task.id: cache_map[b.task.id]
                for b in probe_benches
                if b.task.id in cache_map and not _is_transient_probe_summary(cache_map[b.task.id])
            }

    def _archive_smoke(self, label: str) -> dict[str, dict[str, Any]]:
        """Local check reports for an archived harness's template (judged lazily once per label)."""

        with self._incumbent_lock:
            cached = self._archive_smokes.get(label)
            if cached is None:
                arch = self.archived.get(label)
                template = (arch.root / "template") if arch is not None else None
                safe = re.sub(r"[^A-Za-z0-9._-]", "_", label)[:40]
                cached = self._smoke_summary(template, self.root / "checks" / f"archive-{safe}")
                self._archive_smokes[label] = cached
            return cached

    def model_problem(self, ref: str) -> str:
        """Why a candidate's own model cannot run (route, key, one tiny request; cached per run), or ""."""

        with self._lock:
            known = self._models.get(ref)
        if known is None:
            try:
                providers.check(ref)
                providers.probe(ref)
                known = ""
            except providers.ModelError as error:
                known = f"harness.toml 的 [agent].model = {ref} 不能用：{error}"
            with self._lock:
                self._models[ref] = known
        return known

    def _clonal_sibling_problem(self, name: str, peers: Sequence[str]) -> str | None:
        """Under stagnation (``stagnant_rounds >= 1``), reject clonal sibling template-only candidates whose
        local error correlation ``err_corr >= CLONAL_SIBLING_ERR_CORR`` (0.995) with nearly indistinguishable skill."""

        if self.stagnant_rounds < 1:
            return None
        with self._lock:
            my_dig = self._template_digests.get(name)
            my_mean = self._template_means.get(name)
            peer_info = [
                (other, self._template_digests.get(other), self._template_means.get(other))
                for other in peers
                if other != name
            ]
        if not my_dig:
            return None
        all_benches = self._all_benches()
        my_evals = self._get_cached_evals(LOCAL_STAGE, my_dig, all_benches)
        if not my_evals:
            return None
        for other, other_dig, other_mean in peer_info:
            if not other_dig:
                continue
            other_evals = self._get_cached_evals(LOCAL_STAGE, other_dig, all_benches)
            corr = multi_task_error_correlation(my_evals, other_evals)
            if corr is None or corr < CLONAL_SIBLING_ERR_CORR:
                continue
            if (
                my_mean is not None
                and other_mean is not None
                and abs(my_mean - other_mean) >= CLONAL_SIBLING_SCORE_GAP
            ):
                continue
            return (
                f"停滞期行为同质克隆硬拦截：候选 {name} 与 {other} 均仅修改模板，"
                f"在本地检验期上的误差相关性高达 {corr:.4f}（≥ 上限 {CLONAL_SIBLING_ERR_CORR:.3f}），"
                "两者几乎落入同一局部最优盆地，白白消耗同一代 Bonferroni 检验力；"
                "请将其中一个改为异构模型族或正交特征方向。"
            )
        return None

    def check_candidate(self, name: str) -> dict[str, Any]:
        self._open()
        with self._check_lock:
            self._open()
            return self._check_candidate_locked(name)

    def _check_candidate_locked(self, name: str) -> dict[str, Any]:
        result, staging, epoch, raw_proposal, edit_pair, sig = self._inspect(name)
        shown = {key: value for key, value in result.items()
                 if key not in ("changes", "proposal", "template_sig", "non_template_shell_digest")}
        shown["changes"] = [{key: item[key] for key in ("path", "status", "added", "removed")}
                            for item in result.get("changes", [])]
        rejected_post = False
        if shown.get("ok") and sig is not None:
            with self._lock:
                twin = next(
                    (other for other in self.names
                     if other != name and self.checks.get(other, {}).get("ok")
                     and self._template_sigs.get(other) == sig),
                    None,
                )
            if twin is not None:
                shown["problems"] = [
                    *shown.get("problems", []),
                    f"候选 {name} 与 {twin} 均仅修改模板，且在全部训练任务本地检验期上的逐时刻预测完全一致；"
                    "请将其中一个改为正交方向。",
                ]
                shown["ok"] = False
                shown["status"] = "duplicate"
                rejected_post = True
        if not rejected_post and edit_pair is not None:  # the other candidates as their directories stand now
            edits = {other: self._current_edits(other) for other in self.names if other != name}
            all_edits = {**edits, name: edit_pair}
            hard_overlap = self.overlap_problems(name, all_edits)
            if hard_overlap:
                shown["problems"] = [*shown.get("problems", []), *hard_overlap]
                shown["ok"] = False
                if shown.get("status") == "proposed":
                    shown["status"] = "invalid"
                rejected_post = True
            else:
                shown["warnings"] = [*shown.get("warnings", []), *self.similar(name, all_edits)]
        if shown.get("ok") and result.get("scalar_only") and self.stagnant_rounds >= 1 and len(self.names) >= 2:
            with self._lock:
                other_scalar = any(
                    other != name and self.checks.get(other, {}).get("ok") and self._scalar_only.get(other)
                    for other in self.names
                )
            if other_scalar:
                shown["problems"] = [
                    *shown.get("problems", []),
                    f"已连续 {self.stagnant_rounds} 代未采纳，禁止多个候选均仅微调数值常数："
                    "请将本候选改为结构性改动（新增物理/统计特征、引入异构模型族，或优化技能/钩子/流程）。",
                ]
                shown["ok"] = False
                shown["status"] = "invalid"
                rejected_post = True
        if shown.get("ok") and self.stagnant_rounds >= 1:
            with self._lock:
                ok_peers = [other for other in self.names if other != name and self.checks.get(other, {}).get("ok")]
            clonal_msg = self._clonal_sibling_problem(name, ok_peers)
            if clonal_msg is not None:
                shown["problems"] = [*shown.get("problems", []), clonal_msg]
                shown["ok"] = False
                shown["status"] = "duplicate"
                rejected_post = True
        if shown.get("ok") and self.fast_track_active and not shown.get("template_only"):
            changed_paths = [str(item.get("path") or "") for item in shown.get("changes", [])]
            has_tpl = any(p.startswith("template/") for p in changed_paths)
            non_tpl = [p for p in changed_paths if p and not p.startswith("template/") and p != "harness.toml"]
            if self.force_template_only:
                offending_ft = non_tpl[:4] or ["harness.toml[agent]"]
                shown["problems"] = [
                    *shown.get("problems", []),
                    f"自动快速通道纯模板硬拦截（force_template_only=True）：候选 {name} 改动了非模板外壳"
                    f"（{', '.join(offending_ft)}），会破坏在任外壳与 2 分钟模板直评快速通道资格；"
                    "请还原非模板改动并仅修改 template/ 后重新 check_candidate。",
                ]
                shown["ok"] = False
                shown["status"] = "invalid"
                rejected_post = True
            elif has_tpl and non_tpl:
                shown["warnings"] = [
                    *shown.get("warnings", []),
                    f"⚠ 本代已满足快速通道条件，但候选 {name} 在修改 template/ 的同时还改动了非模板文件"
                    f"（{', '.join(non_tpl[:3])}），会导致整代放弃 2 分钟模板直评快速通道并退回耗时数小时的"
                    "完整智能体回合；若非刻意修改内循环指令/技能，请还原这些非模板文件并重新 check_candidate。",
                ]
        if rejected_post:
            shown["template_only"] = False
            with self._lock:
                if self._reset_epochs.get(name, 0) == epoch:
                    self._template_sigs.pop(name, None)
                    self._template_digests.pop(name, None)
                    self._template_means.pop(name, None)
                    self._scalar_only.pop(name, None)
                    self.checks[name] = {
                        **self.checks.get(name, {}),
                        "ok": False,
                        "status": shown["status"],
                        "template_only": False,
                        "problems": list(shown.get("problems", [])),
                    }
        elif shown.get("ok") and staging is not None:
            snap_dir = self.root / "validated" / name
            prop_snap = self.root / "validated" / f"{name}.proposal.md"
            with self._lock:
                if self._reset_epochs.get(name, 0) == epoch:
                    shutil.rmtree(snap_dir, ignore_errors=True)
                    with contextlib.suppress(HarnessError, OSError):
                        copy_tree(staging, snap_dir)
                        self._validated.add(name)
                        if len(_proposal_body_text(raw_proposal)) >= PROPOSAL_MIN:
                            prop_snap.write_text(raw_proposal + "\n", encoding="utf-8")
                        else:
                            with contextlib.suppress(OSError):
                                prop_snap.unlink()
        shown.update(self._clock_hint(with_reminders=True))
        return shown

    @staticmethod
    def _screen_sort_key(
        item: Mapping[str, Any],
        *,
        cold_start: bool = False,
    ) -> tuple[int, float, float, str]:
        """Tiered ranking using pure out-of-sample blend gain (``blend_uq_gain``) and walk-forward gain
        so in-sample ``blend_pre_gain`` never biases ranking.

        Under cold start (``cold_start=True`` when ``agent_local_baseline`` is available), ranks valid
        variants by the Group-DRO score ``mean(gap_vs_agent_local) - 0.5 * max(0.0, -min_group_gap)`` so
        strong-group gains cannot mask weak-group anchoring valleys.
        """

        wf = item.get("walk_forward_gain")
        buq = item.get("blend_uq_gain")
        if not isinstance(buq, (int, float)) or isinstance(buq, bool):
            buq = item.get("blend_wf_gain")
        gain = item.get("gain")
        wf_vals = [float(v) for v in (wf, buq) if isinstance(v, (int, float)) and not isinstance(v, bool)]
        best_wf = max(wf_vals) if wf_vals else None
        g_val = float(gain) if isinstance(gain, (int, float)) and not isinstance(gain, bool) else None
        name = str(item.get("name") or "")
        if cold_start and item.get("status", "ok") == "ok":
            dro = finite_float(item.get("group_dro_score"))
            if dro is None:
                mg = finite_float(item.get("mean_gap_vs_agent_local"))
                mgg = finite_float(item.get("min_group_gap_vs_agent_local"))
                if mg is not None and mgg is not None:
                    dro = mg - COLD_START_GROUP_DRO_LAMBDA * max(0.0, -mgg)
            if dro is not None:
                tie_g = best_wf if best_wf is not None else (g_val if g_val is not None else -1e9)
                return (0, -dro, -tie_g, name)
        if best_wf is not None and best_wf > 0.0:
            return (0, -best_wf, -(g_val if g_val is not None else -1e9), name)
        if best_wf is None and g_val is not None and g_val > 0.0:
            return (1, -g_val, 0.0, name)
        if best_wf is not None or g_val is not None:
            primary = best_wf if best_wf is not None else g_val
            assert primary is not None
            return (2, -primary, -(g_val if g_val is not None else -1e9), name)
        return (3, 0.0, 0.0, name)

    def screen_templates(self, variants: Sequence[str], scope: str = "full") -> dict[str, Any]:
        """Judge template variants (directories under ``work/variants/``) on training tasks' local checks and
        compare each with the incumbent's template.

        Supports a 2-tier evaluation cascade:
        - ``scope="fast"``: deterministically selects 1 representative task per ``task.dataset`` group, runs
          both ``calibration_uq`` and ``calibration_pre``, and charges fractional quota (``len(fast)/len(all)``).
        - ``scope="full"`` (default): judges every training task on ``calibration_uq``, computes zero-extra-judge
          ``err_corr`` vs incumbent, and runs dual-track promotion (Top-3 positive gain + Top-2 orthogonal
          lowest-``err_corr`` down to ``-0.05``) to ``calibration_pre`` + strictly causal convex blend evaluation.
        """

        self._open()
        scope_norm = str(scope or "full").strip().lower()
        if scope_norm not in ("fast", "full"):
            raise ToolError("scope must be 'fast' or 'full'")
        names = [str(item).strip().removeprefix("variants/").strip("/") for item in (variants or [])]
        if not names:
            raise ToolError("variants must name at least one directory under variants/")
        if len(names) > SCREEN_LIMIT:
            raise ToolError(f"at most {SCREEN_LIMIT} variants per call")
        if len(set(names)) != len(names):
            raise ToolError("name each variant once")
        bad = [name for name in names if not VARIANT_NAME.fullmatch(name)]
        if bad:
            raise ToolError(f"{bad[0]}: a variant is the name of a directory under variants/ (letters, digits, . _ -)")
        started = time.monotonic()
        all_benches = self._all_benches()
        active_benches = self._fast_benches() if scope_norm == "fast" else all_benches
        task_groups = self._task_group_map(active_benches)
        unit_cost = (
            1.0
            if scope_norm == "full" or len(active_benches) >= len(all_benches)
            else max(0.25, round(len(active_benches) / max(1, len(all_benches)), 2))
        )
        with self._screen_lock:
            if self._screened + len(names) * unit_cost > SCREEN_TOTAL + 1e-9:
                left_val = max(0.0, SCREEN_TOTAL - self._screened)
                raise ToolError(f"this session may screen {SCREEN_TOTAL} variants; {left_val:g} left")
            screen_run_probes = bool(
                getattr(getattr(self, "suite_gates", None), "require_probes", False)
            )
            fast_covers_all_multi = bool(
                scope_norm == "fast"
                and len(active_benches) >= len(all_benches)
                and len(all_benches) >= 2
            )
            screen_probe_sample_size = (
                FAST_SCREEN_PROBE_SAMPLE_SIZE
                if (scope_norm == "fast" and not fast_covers_all_multi)
                else FULL_PROBE_SAMPLE_SIZE
            )
            inc_benches_arg = active_benches if scope_norm == "fast" else None
            inc_left_now = self._current_deadline() - clock.now()
            if (
                screen_run_probes
                and inc_left_now >= SCREEN_RESERVE
                and _accepts_kwarg(self.incumbent_smoke, "run_probes")
            ):
                reference = self.incumbent_smoke(
                    inc_benches_arg,
                    run_probes=True,
                    probe_sample_size=screen_probe_sample_size,
                )
            else:
                reference = self.incumbent_smoke(inc_benches_arg)
            inc_tpl_dig = self._incumbent_template_digest()
            inc_uq_evals = self._get_cached_evals(LOCAL_STAGE, inc_tpl_dig, active_benches)
            scores = [item["score"] for item in reference.values() if isinstance(item.get("score"), float)]
            base = float(sum(scores) / len(scores)) if scores else None
            results = []
            tpl_digests: dict[str, str] = {}
            if len(active_benches) >= max(1, self.workers // 2):
                variant_workers = 1
            else:
                variant_workers = min(len(names), max(1, self.workers // max(1, len(active_benches))))
            task_workers = max(1, self.workers // variant_workers)
            mode_b_screen = self._model_tools_enabled()
            variant_timeout_s = (
                (SCREEN_VARIANT_TIMEOUT_FAST_SECONDS_MODELS if mode_b_screen else SCREEN_VARIANT_TIMEOUT_FAST_SECONDS)
                if scope_norm == "fast"
                else (
                    SCREEN_VARIANT_TIMEOUT_FULL_SECONDS_MODELS
                    if mode_b_screen
                    else SCREEN_VARIANT_TIMEOUT_FULL_SECONDS
                )
            )
            index = 0
            while index < len(names):
                if self.cancel is not None and self.cancel.is_set():
                    raise Cancelled("the run was cancelled")
                self._open()
                left = self._current_deadline() - clock.now()
                need = max(self._variant_seconds, default=0.0)  # the slowest variant judged so far this session
                if left - need < SCREEN_RESERVE:  # results that come after the session ends help nobody
                    problem = f"会话只剩 {left / 60:.1f} 分钟，来不及试它：先把已有的结果做成候选、检查候选"
                    results += [{"name": skipped, "status": "skipped", "problem": problem} for skipped in names[index:]]
                    break
                wave_cap = max(30.0, left - SCREEN_RESERVE) if math.isfinite(left) else None
                eff_var_timeout = min(wave_cap, variant_timeout_s) if wave_cap is not None else variant_timeout_s
                wave = names[index:index + variant_workers]
                index += len(wave)
                if len(wave) == 1:
                    began = clock.now()
                    item_res, cand_dig = self._screen_one(
                        wave[0], reference, benches=active_benches, task_groups=task_groups,
                        inc_evals=inc_uq_evals, max_workers=task_workers, total_seconds_cap=eff_var_timeout,
                        run_probes=screen_run_probes,
                        probe_sample_size=screen_probe_sample_size,
                        variant_timeout_seconds=eff_var_timeout,
                        scope_label=scope_norm,
                    )
                    wave_out = [(wave[0], item_res, cand_dig, clock.now() - began)]
                else:
                    def _run_screen_variant(
                        vname: str,
                        _cap: float = eff_var_timeout,
                        _rp: bool = screen_run_probes,
                        _ps: int = screen_probe_sample_size,
                    ) -> tuple[str, dict[str, Any], str | None, float]:
                        t0 = clock.now()
                        res_i, dig_i = self._screen_one(
                            vname, reference, benches=active_benches, task_groups=task_groups,
                            inc_evals=inc_uq_evals, max_workers=task_workers, total_seconds_cap=_cap,
                            run_probes=_rp,
                            probe_sample_size=_ps,
                            variant_timeout_seconds=_cap,
                            scope_label=scope_norm,
                        )
                        return vname, res_i, dig_i, clock.now() - t0

                    with ThreadPoolExecutor(max_workers=len(wave), thread_name_prefix="screen-variant") as pool:
                        wave_out = list(pool.map(_run_screen_variant, wave))
                for vname, item_res, cand_dig, elapsed_v in wave_out:
                    results.append(item_res)
                    if cand_dig:
                        tpl_digests[vname] = cand_dig
                    if item_res["status"] in ("ok", "failed"):  # judged: a missing or broken directory costs nothing
                        self._screened = round(self._screened + unit_cost, 4)
                        if not item_res.get("timed_out"):
                            self._variant_seconds.append(elapsed_v)
            # Pre-fold walk-forward & strictly causal convex blend evaluation:
            # - scope="fast" (true subset): run on ok variants down to ORTHOGONAL_MIN_SOLO_GAIN
            # - scope="full" or full-coverage scope="fast" (len(active) == len(all)):
            #   dual-track promotion (Top-3 positive gain + Top-2 orthogonal lowest err_corr)
            pre_benches = [b for b in active_benches if calibration_pre_stage(b) is not None]
            use_dual_track_pre = scope_norm == "full" or len(active_benches) >= len(all_benches)
            if not use_dual_track_pre:
                promising = [
                    item
                    for item in results
                    if item.get("status") == "ok"
                    and (
                        not isinstance(item.get("gain"), (int, float))
                        or isinstance(item.get("gain"), bool)
                        or float(item["gain"]) >= ORTHOGONAL_MIN_SOLO_GAIN
                    )
                ]
            else:
                track1 = sorted(
                    (item for item in results if item.get("status") == "ok" and (item.get("gain") or 0.0) > 0.0),
                    key=lambda item: -(item.get("gain") or 0.0),
                )[:3]
                track1_names = {item["name"] for item in track1}
                track2 = sorted(
                    (
                        item for item in results
                        if item.get("status") == "ok"
                        and item["name"] not in track1_names
                        and isinstance(item.get("err_corr"), (int, float))
                        and float(item["err_corr"]) < ORTHOGONAL_ERR_CORR_MAX
                        and isinstance(item.get("gain"), (int, float))
                        and float(item["gain"]) >= ORTHOGONAL_MIN_SOLO_GAIN
                    ),
                    key=lambda item: (float(item["err_corr"]), -float(item["gain"])),
                )[:2]
                promising = [*track1, *track2]
            if promising and pre_benches:
                need = max(self._variant_seconds, default=0.0)
                if self._current_deadline() - clock.now() - need * 1.5 >= SCREEN_RESERVE:
                    pre_ref = self.incumbent_pre_smoke(pre_benches if scope_norm == "fast" else None)
                    pre_variant_workers = min(len(promising), max(1, self.workers // max(1, len(pre_benches))))
                    pre_task_workers = max(1, self.workers // pre_variant_workers)
                    p_idx = 0
                    while p_idx < len(promising):
                        if self.cancel is not None and self.cancel.is_set():
                            raise Cancelled("the run was cancelled")
                        self._open()
                        pre_left = self._current_deadline() - clock.now()
                        if pre_left - need < SCREEN_RESERVE:
                            break
                        pre_cap = max(30.0, pre_left - SCREEN_RESERVE) if math.isfinite(pre_left) else None
                        eff_pre_timeout = min(pre_cap, variant_timeout_s) if pre_cap is not None else variant_timeout_s
                        p_wave = promising[p_idx:p_idx + pre_variant_workers]
                        p_idx += len(p_wave)
                        if len(p_wave) == 1:
                            self._attach_pre_screen(
                                p_wave[0],
                                pre_ref,
                                active_benches=active_benches,
                                pre_benches=pre_benches,
                                tpl_digest=tpl_digests.get(p_wave[0]["name"]),
                                task_groups=task_groups,
                                max_workers=pre_task_workers,
                                total_seconds_cap=eff_pre_timeout,
                                variant_timeout_seconds=eff_pre_timeout,
                            )
                        else:
                            def _run_pre_variant(it: dict[str, Any], _cap: float = eff_pre_timeout) -> None:
                                self._attach_pre_screen(
                                    it,
                                    pre_ref,
                                    active_benches=active_benches,
                                    pre_benches=pre_benches,
                                    tpl_digest=tpl_digests.get(it["name"]),
                                    task_groups=task_groups,
                                    max_workers=pre_task_workers,
                                    total_seconds_cap=_cap,
                                    variant_timeout_seconds=_cap,
                                )

                            with ThreadPoolExecutor(max_workers=len(p_wave),
                                                    thread_name_prefix="screen-pre-variant") as pool:
                                list(pool.map(_run_pre_variant, p_wave))
        agent_baseline = getattr(self, "agent_local_baseline", None) or {}
        cold_start_dro = bool(
            agent_baseline
            and base is not None
            and base <= COLD_START_NAIVE_LOCAL_SCORE + 1e-9
        )
        results.sort(key=lambda it: self._screen_sort_key(it, cold_start=cold_start_dro))
        elapsed_screen = round(time.monotonic() - started, 1)
        # Early counterfactual probe-gate & single-task collapse diagnostics right inside screen_templates
        # (including scope="fast") so the evolver fixes control pathways early rather than failing check_candidate late.
        probe_warn_variants: list[str] = []
        collapse_warn_variants: list[str] = []
        diag_warn_variants: list[str] = []
        suite_gates = getattr(self, "suite_gates", None)
        if suite_gates is not None and bool(getattr(suite_gates, "require_probes", False)):
            ref_sample = screen_probe_sample_size
            ref_probes_screen = {
                tid: rep["probes"]
                for tid, rep in reference.items()
                if isinstance(rep, Mapping)
                and rep.get("probes") is not None
                and not _is_transient_probe_summary(rep.get("probes"))
                and (
                    (psz := _probe_sample_size_of(rep.get("probes"))) is None
                    or psz >= ref_sample
                )
            }
            target_probe_benches = [
                b
                for b in (active_benches if scope_norm == "fast" else self._all_benches())
                if getattr(b.task, "probes", None)
            ]
            missing_screen_ref_benches = [b for b in target_probe_benches if b.task.id not in ref_probes_screen]
            if missing_screen_ref_benches:
                probe_left = self._current_deadline() - clock.now()
                if probe_left >= SCREEN_RESERVE:
                    ref_cap = max(30.0, probe_left - SCREEN_RESERVE) if math.isfinite(probe_left) else None
                    fetched_screen_ref = self._incumbent_probe_summaries(
                        benches=(
                            None
                            if (scope_norm != "fast" and len(missing_screen_ref_benches) == len(target_probe_benches))
                            else missing_screen_ref_benches
                        ),
                        probe_sample_size=ref_sample,
                        total_seconds_cap=ref_cap,
                    )
                    for tid_f, p_f in (fetched_screen_ref or {}).items():
                        if p_f is not None and not _is_transient_probe_summary(p_f):
                            ref_probes_screen[tid_f] = p_f
                elif isinstance(self._incumbent_probes, Mapping):
                    for b in missing_screen_ref_benches:
                        if (
                            b.task.id in self._incumbent_probes
                            and not _is_transient_probe_summary(self._incumbent_probes[b.task.id])
                        ):
                            ref_probes_screen[b.task.id] = self._incumbent_probes[b.task.id]
            for item in results:
                if item.get("status") != "ok":
                    continue
                t_map = item.get("tasks") or {}
                cand_p = {
                    tid: t_entry["probes"]
                    for tid, t_entry in t_map.items()
                    if isinstance(t_entry, Mapping) and t_entry.get("probes") is not None
                }
                if not cand_p:
                    continue
                verdict = self._evaluate_screen_probe_gate(
                    cand_p,
                    ref_probes=ref_probes_screen,
                    ref_reports=reference,
                )
                if not verdict.passed:
                    pr_c = verdict.candidate_pass_rate
                    pr_req = verdict.required_pass_rate
                    bad_map = verdict.probe_errors or verdict.probe_failures
                    bad_preview = "、".join(
                        f"{tid.split('.')[-1]}({','.join(names[:2])})"
                        for tid, names in sorted(bad_map.items())[:3]
                    )
                    pr_str = f"{pr_c:.1%}" if isinstance(pr_c, (int, float)) else "N/A"
                    req_str = f"{pr_req:.1%}" if isinstance(pr_req, (int, float)) else "要求"
                    item["probe_warning"] = (
                        f"⚠ 反事实探针通过率 {pr_str} 低于 check_candidate 硬门控下限 {req_str}"
                        + (f"（代表失败项：{bad_preview}）" if bad_preview else "")
                        + "；直接提交将被拦截，请优先修复已知未来控制变量响应方向与 1..h 累计路径特征。"
                    )
                    probe_warn_variants.append(f"{item['name']}({pr_str}<{req_str})")
                else:
                    inc_ep_r = finite_float(getattr(self, "incumbent_episode_probe_rate", None))
                    p_tol = finite_float(getattr(suite_gates, "probe_regression_tol", 0.02))
                    if p_tol is None:
                        p_tol = 0.02
                    pr_c_ok = finite_float(verdict.candidate_pass_rate)
                    if (
                        not bool(getattr(self, "fast_track_active", False))
                        and inc_ep_r is not None
                        and pr_c_ok is not None
                        and pr_c_ok + 1e-9 < inc_ep_r - p_tol
                    ):
                        item["probe_advisory"] = (
                            f"提示：模板探针通过率 {pr_c_ok:.1%} 已通过预筛硬门控"
                            f"（≥ {float(verdict.required_pass_rate or 0.0):.1%}），"
                            f"但低于在任回合探针门槛 {max(0.0, inc_ep_r - p_tol):.1%}（在任回合均值 {inc_ep_r:.1%}），"
                            "建议继续增强控制响应以利于终审回合比较。"
                        )
        for item in results:
            if item.get("status") != "ok":
                continue
            collapsed = [
                (tid, float(t_entry["score"]))
                for tid, t_entry in (item.get("tasks") or {}).items()
                if isinstance(t_entry, Mapping)
                and isinstance(t_entry.get("score"), (int, float))
                and not isinstance(t_entry.get("score"), bool)
                and float(t_entry["score"]) < LOCAL_COLLAPSE_THRESHOLD
            ]
            if collapsed:
                collapsed.sort(key=lambda pair: pair[1])
                worst_tid, worst_sc = collapsed[0]
                item["collapse_warning"] = (
                    f"⚠ 单任务严重塌陷：{worst_tid} 本地得分 {worst_sc:+.3f}（< {LOCAL_COLLAPSE_THRESHOLD:+.2f}）；"
                    "切勿用固定大增益硬编码地板覆盖漂移任务，请改用按残差尺度自适应或 OOF 缩放的控制响应。"
                )
                collapse_warn_variants.append(f"{item['name']}({worst_tid.split('.')[-1]}={worst_sc:+.3f})")
        screen_cap_vr = finite_float(getattr(suite_gates, "max_diagnostic_violation_rate", None))
        if screen_cap_vr is not None:
            for item in results:
                if item.get("status") != "ok":
                    continue
                diag = item.get("diagnostics")
                max_vr = finite_float(diag.get("max_violation_rate")) if isinstance(diag, Mapping) else None
                if max_vr is not None and max_vr > screen_cap_vr + 1e-9:
                    bad_d = sorted(
                        (
                            (tid, float(r))
                            for tid, r in (diag.get("nonzero_tasks") or {}).items()
                            if isinstance(r, (int, float))
                            and not isinstance(r, bool)
                            and float(r) > screen_cap_vr + 1e-9
                        ),
                        key=lambda pair: -pair[1],
                    )
                    bad_prev = "、".join(f"{tid.split('.')[-1]}({r:.1%})" for tid, r in bad_d[:3])
                    bc_clause, bc_hint, bc_tag = _format_diagnostic_by_check(diag)
                    item["diagnostic_warning"] = (
                        f"⚠ 裁剪前物理/约束违例率最高 {max_vr:.2%} 超过 check_candidate 硬上限 {screen_cap_vr:.2%}"
                        + (f"（超限任务：{bad_prev}）" if bad_prev else "")
                        + bc_clause
                        + f"；直接提交将被拦截，{bc_hint}。"
                    )
                    diag_warn_variants.append(f"{item['name']}({max_vr:.1%}>{screen_cap_vr:.1%}{bc_tag})")
        if self.stagnant_rounds >= 1:
            slot_hint = (
                f"（槽位 {'/'.join(sorted(self.paradigm_switch_slots))}）"
                if self.paradigm_switch_slots
                else ""
            )
            inc_screen_fams = self._incumbent_model_families()
            for item in results:
                ec_val = item.get("err_corr")
                gain_val = item.get("gain")
                breakthrough = (
                    isinstance(gain_val, (int, float))
                    and not isinstance(gain_val, bool)
                    and float(gain_val) >= PARADIGM_SWITCH_BREAKTHROUGH_GAIN
                )
                if (
                    item.get("status") == "ok"
                    and isinstance(ec_val, (int, float))
                    and float(ec_val) >= PARADIGM_SWITCH_MAX_ERR_CORR
                    and not breakthrough
                ):
                    vdir_nov = _resolve_variant_template(self.work / "variants" / str(item.get("name") or ""))
                    v_fams = (
                        self._extract_families(vdir_nov, require_used=True)
                        if vdir_nov.is_dir()
                        else frozenset()
                    )
                    v_added_fams = sorted(v_fams - inc_screen_fams)
                    t_map_nov = item.get("tasks") or {}
                    t_deltas_nov = [
                        float(t_ent["delta"])
                        for t_ent in t_map_nov.values()
                        if isinstance(t_ent, Mapping)
                        and isinstance(t_ent.get("delta"), (int, float))
                        and not isinstance(t_ent.get("delta"), bool)
                    ]
                    v_gain_f = float(gain_val) if isinstance(gain_val, (int, float)) else 0.0
                    v_all_improved = (
                        len(t_deltas_nov) >= 2
                        and len(t_deltas_nov) == len(t_map_nov)
                        and all(d > 0.001 for d in t_deltas_nov)
                        and v_gain_f >= 0.003
                    )
                    if v_added_fams or v_all_improved:
                        item["novelty_advisory"] = (
                            f"停滞期高相关软提醒：原始本地误差相关性 {float(ec_val):.4f}"
                            f"（≥ {PARADIGM_SWITCH_MAX_ERR_CORR}），但已引入新模型族或全任务一致正向，"
                            "check_candidate 将仅作软提醒放行（勿为降相关性附加破坏性清洗）。"
                        )
                    else:
                        item["novelty_warning"] = (
                            f"停滞期高相关预警：与在任模板本地误差相关性高达 {float(ec_val):.4f}"
                            f"（≥ 上限 {PARADIGM_SWITCH_MAX_ERR_CORR}），"
                            f"若直接放进范式切换槽位{slot_hint}将在 check_candidate 被硬拦截。"
                        )
        fk_drop_warn_variants: list[str] = []
        orig_mut_warn_variants: list[str] = []
        if getattr(self, "runtime", None) is not None and judge_program is _REAL_JUDGE_PROGRAM:
            bb_checked = 0
            for item in results:
                if item.get("status") != "ok" or bb_checked >= 3:
                    continue
                vname_bb = str(item.get("name") or "")
                vdig_bb = tpl_digests.get(vname_bb)
                vdir_bb = _resolve_variant_template(self.work / "variants" / vname_bb)
                if not vdig_bb or not (vdir_bb / "predictor.py").is_file():
                    continue
                v_evals_bb = self._get_cached_evals(LOCAL_STAGE, vdig_bb, active_benches, allow_subset=True)
                if not v_evals_bb:
                    continue
                v_reps_bb = self._any_cached_template_reports(vdig_bb) or {}
                max_fit_s = max(
                    (finite_float(r.get("fit_seconds")) or 0.0 for r in v_reps_bb.values() if isinstance(r, Mapping)),
                    default=0.0,
                )
                if max_fit_s > 20.0:
                    continue
                fk_w, om_w = self._run_cached_blackbox_integrity_audit(
                    active_benches,
                    vdir_bb,
                    tpl_digest=vdig_bb,
                    evals_map=v_evals_bb,
                    reports=v_reps_bb,
                    max_tasks=2,
                )
                bb_checked += 1
                if fk_w:
                    item["future_known_drop_warning"] = fk_w[0]
                    fk_drop_warn_variants.append(vname_bb)
                if om_w:
                    item["origin_mutation_warning"] = om_w[0]
                    orig_mut_warn_variants.append(vname_bb)
        # Compute zero-extra-cost pairwise error correlations among ok variants in this batch so the evolver
        # spots near-clonal pairs BEFORE copying them to candidates/ and hitting check_candidate overlap rejection.
        ok_digests = [
            (str(item.get("name") or ""), tpl_digests.get(str(item.get("name") or "")))
            for item in results
            if item.get("status") == "ok" and tpl_digests.get(str(item.get("name") or ""))
        ]
        high_corr_pairs: list[dict[str, Any]] = []
        if len(ok_digests) >= 2:
            evals_by_name = {
                vname: self._get_cached_evals(LOCAL_STAGE, vdig, active_benches)
                for vname, vdig in ok_digests
            }
            for i in range(len(ok_digests)):
                na, da = ok_digests[i]
                ea = evals_by_name.get(na)
                if not ea:
                    continue
                for j in range(i + 1, len(ok_digests)):
                    nb, db = ok_digests[j]
                    eb = evals_by_name.get(nb)
                    if not eb:
                        continue
                    pair_ec = 1.0 if da == db else multi_task_error_correlation(ea, eb)
                    if pair_ec is not None and pair_ec >= FUNCTIONAL_ORTHOGONAL_ERR_CORR:
                        high_corr_pairs.append({"pair": [na, nb], "err_corr": round(float(pair_ec), 4)})
            high_corr_pairs.sort(key=lambda item: -item["err_corr"])
            high_corr_pairs = high_corr_pairs[:6]
        cache_hits = [str(item.get("name") or "") for item in results if item.get("cached")]
        judged_items = [item for item in results if item.get("status") in ("ok", "failed")]
        need_cache_note = bool(
            cache_hits
            and (
                len(cache_hits) == len(judged_items)
                or any(item.get("cached") and item.get("mean") == 0.0 for item in results)
            )
        )
        cache_note = (
            f"缓存提示：变体 {'、'.join(cache_hits)} 的目录内容摘要（template_digest）与此前筛过的结果完全一致，"
            "本次直接复用了缓存（并非按目录名缓存）；若你刚改的是 candidates/<名>/template/，"
            "请先同步复制到 variants/<变体名>/ 再筛。"
            if need_cache_note
            else ""
        )
        dead_h_items = [
            f"{item['name']}({','.join(f'h={h}' for h in item['dead_horizons'])})"
            for item in results
            if item.get("status") == "ok" and item.get("dead_horizons")
        ]
        dead_h_note = (
            f"死时距提醒：变体 {'、'.join(dead_h_items[:4])} 存在整时距本地技能全为 0（退化回朴素基线），"
            "请排查该时距的启用门槛或异常静默回退，避免白白损失该时距得分。"
            if dead_h_items
            else ""
        )
        pair_note = (
            "变体间高相关提醒："
            + "、".join(f"{p['pair'][0]}↔{p['pair'][1]} (err_corr={p['err_corr']:.4f})" for p in high_corr_pairs[:3])
            + " 误差高度同向；多候选分工时请避免把共享骨架且高相关的变体同时塞进候选槽位。"
            if high_corr_pairs
            else ""
        )
        inc_tpl_dir = (self.incumbent.root / "template") if self.incumbent is not None else None
        variant_diffs: dict[str, dict[str, Any]] = {}
        for item in results:
            vname = str(item.get("name") or "")
            if vname and item.get("status") in ("ok", "failed"):
                with contextlib.suppress(OSError, HarnessError):
                    variant_diffs[vname] = _variant_diff_meta(
                        inc_tpl_dir,
                        _resolve_variant_template(self.work / "variants" / vname),
                        tpl_digests.get(vname),
                    )
        screen_event = summarize_screen_batch(
            generation=self.generation,
            scope=scope_norm,
            incumbent_digest=self.incumbent.digest if self.incumbent is not None else "",
            incumbent_mean=base,
            tasks=[bench.task.id for bench in active_benches],
            results=results,
            seconds=elapsed_screen,
            variant_diffs=variant_diffs,
            relay_stage=self.relay_stage,
        )
        if screen_event["variants"]:
            with contextlib.suppress(Exception):
                self.event("evolver_screen", screen_event)
        skipped = [item["name"] for item in results if item["status"] == "skipped"]
        without = sorted(task for task, item in reference.items() if not isinstance(item.get("score"), float))
        left_raw = max(0.0, SCREEN_TOTAL - self._screened)
        left_out: int | float = round(left_raw) if abs(left_raw - round(left_raw)) < 1e-6 else round(left_raw, 2)
        fast_note = (
            f"本次为快速分层初筛（scope=\"fast\"，覆盖 {len(active_benches)}/{len(all_benches)} 个代表任务，"
            f"每个变体仅扣 {unit_cost:g} 配额，且已同步运行 pre+uq 双折与因果凸融合评估）；"
            "入围最终候选前请再用 scope=\"full\" 做全任务确认。"
            if scope_norm == "fast"
            else ""
        )
        probe_note = (
            f"反事实探针预警：变体 {'、'.join(probe_warn_variants[:4])} 未达 check_candidate 门控下限，"
            "切勿继续盲调超参，请先修复已知未来控制通路并复筛确认达标。"
            if probe_warn_variants
            else ""
        )
        collapse_note = (
            f"单任务塌陷预警：变体 {'、'.join(collapse_warn_variants[:4])} "
            f"在局部任务严重为负（< {LOCAL_COLLAPSE_THRESHOLD:+.2f}），"
            "提交前请先消除固定增益漂移塌陷。"
            if collapse_warn_variants
            else ""
        )
        diag_note = (
            f"诊断违例预警：变体 {'、'.join(diag_warn_variants[:4])} 裁剪前违例率超过套件硬上限，"
            "直接提交将在 check_candidate 被拦截，请按各变体 `diagnostic_warning` 中的分项违例提示定向修复。"
            if diag_warn_variants
            else ""
        )
        mt_err_warn_variants = [
            f"{item['name']}({int(item.get('model_tool_error_count') or 0)}次)"
            for item in results
            if int(item.get("model_tool_error_count") or 0) > 0
        ]
        mt_err_note = (
            f"模型工具 RPC 错误预警：变体 {'、'.join(mt_err_warn_variants[:4])} 在运行期间触发 `ecogym_models` 调用失败"
            "（即使状态为 ok 也可能已被模板 try/except 静默回退导致 GPU/制品桥接失效），"
            "请查看各变体的 `model_tool_errors` 并先修复接口/输入契约。"
            if mt_err_warn_variants
            else ""
        )
        anchoring_warn_variants = [
            f"{item['name']}({item['anchoring_risk_tasks'][0]['task'].split('.')[-1]}"
            f"={item['anchoring_risk_tasks'][0]['gap_vs_agent_local']:+.3f})"
            for item in results
            if item.get("status") == "ok" and item.get("anchoring_risk_tasks")
        ]
        anchoring_note = (
            f"锚定风险预警：变体 {'、'.join(anchoring_warn_variants[:4])} 在部分任务上落入中位锚定区间"
            f"（≥ {WEAK_START_THRESHOLD:.2f} 且落后可见本地智能体基线 > {abs(ANCHORING_RISK_GAP_THRESHOLD):.3f}），"
            f"请针对短板任务组补强使其突破 agent_local_ref + {ANCHORING_BREAKOUT_MARGIN:.2f}。"
            if anchoring_warn_variants
            else ""
        )
        active_agent_ref = {
            b.task.id: round(agent_baseline[b.task.id], 4)
            for b in active_benches
            if b.task.id in agent_baseline
        }
        bb_note = ""
        if fk_drop_warn_variants:
            bb_note += (
                f"仅未来可见协变量丢失预警：变体 {'、'.join(fk_drop_warn_variants[:4])} 完全忽略了仅存在于 "
                "`future`（不在 `history.columns`）中的已知未来列，"
                "请检查是否误按 `history.columns` 过滤了已知未来特征。"
            )
        if orig_mut_warn_variants:
            bb_note += (
                f"预测起点篡改预警：变体 {'、'.join(orig_mut_warn_variants[:4])} 在 `forecast()` 边界对单步大幅下跌的 "
                "起点目标值 `y0` 发生非对称覆写（`fit()` 双向清洗误伤单边推理边界），请移除或改用严格因果边界处理。"
            )
        return {"scope": scope_norm, "incumbent_mean": base,
                "tasks": [bench.task.id for bench in active_benches],
                "variants": results, "left": left_out,
                "seconds": elapsed_screen, **self._clock_hint(with_reminders=True),
                **({"agent_local_baseline": active_agent_ref} if active_agent_ref else {}),
                **({"sort_mode": "group_dro_cold_start"} if cold_start_dro else {}),
                **({"incumbent_failed": without} if without else {}),
                **({"cache_hit_variants": cache_hits} if cache_hits else {}),
                **({"high_corr_pairs": high_corr_pairs} if high_corr_pairs else {}),
                "note": fast_note
                        + cache_note
                        + mt_err_note
                        + probe_note
                        + anchoring_note
                        + collapse_note
                        + diag_note
                        + bb_note
                        + dead_h_note
                        + pair_note
                        + "本地检验期比隐藏期短得多：以多个任务的平均增益、双折前滚增益（walk_forward_gain）、"
                        "分组一致性（group_gains/group_split）、误差相关性（err_corr）与纯样本外因果凸融合增益"
                        "（blend_uq_gain）为准。即使单模型 gain 略负，只要 err_corr 低且 blend_uq_gain 为正，"
                        "就适合作为异构成员与在任模型做因果 OOF 融合。"
                        "选中的变体复制进 candidates/<名字>/template/，"
                        "再用 check_candidate 检查；最终由隐藏期上的比较决定。"
                        + ("在任版本的模板在 incumbent_failed 列出的任务上没有正常完成，增益只在其他任务上算。"
                           if without else "")
                        + (f"会话剩下的时间不够，{'、'.join(skipped)} 没有试（status 为 skipped，不计入次数）："
                           "现在就把最好的结果做成候选，写好提案，用 check_candidate 检查。" if skipped else "")}

    def _attach_pre_screen(
        self,
        item: dict[str, Any],
        pre_ref: dict[str, dict[str, Any]],
        *,
        active_benches: Sequence[Bench] | None = None,
        pre_benches: Sequence[Bench] | None = None,
        tpl_digest: str | None = None,
        task_groups: Mapping[str, str] | None = None,
        max_workers: int | None = None,
        total_seconds_cap: float | None = None,
        variant_timeout_seconds: float | None = None,
    ) -> None:
        if not pre_ref:
            return
        raw_source = self.work / "variants" / item["name"]
        if raw_source.is_symlink() or not raw_source.is_dir():
            return
        source = _resolve_variant_template(raw_source)
        if source.is_symlink() or not source.is_dir():
            return
        folder = self.root / "checks" / f"screen-pre-{self._next():03d}-{item['name']}"
        template = folder / "template"
        pre_deadline = (
            _DeadlineCancel(parent=None, timeout_s=variant_timeout_seconds)
            if variant_timeout_seconds is not None and variant_timeout_seconds > 0
            else None
        )
        judge_cancel = getattr(self, "_judge_cancel", None)
        outer_cancel = getattr(self, "cancel", None)
        pre_cancel = (
            _CompositeCancel(judge_cancel, pre_deadline)
            if pre_deadline is not None
            else None
        )
        try:
            copy_tree(source, template)
            cand_dig = tpl_digest or template_digest(template)
            reports = self._judge_template_pre(
                template, folder, benches=pre_benches, max_workers=max_workers,
                cancel_override=pre_cancel,
                budget_event=pre_deadline,
                total_seconds_cap=total_seconds_cap,
            )
        except Cancelled:
            if (
                pre_deadline is not None
                and pre_deadline.expired
                and not (judge_cancel is not None and judge_cancel.is_set())
                and not (outer_cancel is not None and outer_cancel.is_set())
            ):
                item["pre_timed_out"] = True
                return
            raise
        except (HarnessError, OSError):
            return
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        pre_deltas: list[float] = []
        for task, report in reports.items():
            ref_score = (pre_ref.get(task) or {}).get("score")
            if report.get("status") == "ok" and report.get("coverage", 0) >= 0.999 and isinstance(ref_score, float):
                pre_deltas.append(float(report["score"]) - ref_score)
        if pre_deltas:
            pre_gain = float(sum(pre_deltas) / len(pre_deltas))
            item["pre_gain"] = round(pre_gain, 4)
            item["pre_worse"] = sum(1 for d in pre_deltas if d < -SCREEN_TIE)
            if isinstance(item.get("gain"), (int, float)):
                item["walk_forward_gain"] = round(0.5 * (float(item["gain"]) + pre_gain), 4)

        # Strictly causal convex blend: fit blend_w on calibration_pre ONLY (zero calibration_uq peeking!),
        # then evaluate that frozen weight on calibration_uq to report blend_pre_gain, blend_uq_gain, blend_wf_gain.
        uq_target = list(active_benches) if active_benches is not None else self._all_benches()
        pre_target = (
            list(pre_benches)
            if pre_benches is not None
            else [b for b in uq_target if calibration_pre_stage(b) is not None]
        )
        blend = self._compute_causal_blend(
            cand_dig,
            active_benches=uq_target,
            pre_benches=pre_target,
            task_groups=task_groups,
        )
        if blend:
            item.update(blend)

    def _is_stage_cached(
        self,
        tpl_digest: str,
        benches: Sequence[Bench],
        *,
        stage: str = LOCAL_STAGE,
        cache: dict[tuple[str, tuple[str, ...]], dict[str, dict[str, Any]]] | None = None,
    ) -> bool:
        """Read-only check whether judging ``(stage, tpl_digest, benches)`` will hit the content-digest cache."""

        if not tpl_digest or not benches:
            return False
        target_cache = cache if cache is not None else (self._judged if stage == LOCAL_STAGE else self._judged_pre)
        bench_digs = tuple(b.digest for b in benches)
        mt_dig = self._model_tools_digest()
        cache_key = (tpl_digest, bench_digs)
        shared_key = smoke_cache_key(stage, tpl_digest, bench_digs, self.limits, model_tools_digest=mt_dig)
        with self._lock:
            if cache_key in target_cache:
                return True
            if self._shared_judged is not None and shared_key in self._shared_judged:
                return True
            full_benches = self._stage_benches(stage)
            if full_benches and len(full_benches) != len(benches):
                full_digs = tuple(b.digest for b in full_benches)
                full_known = target_cache.get((tpl_digest, full_digs))
                if full_known is None and self._shared_judged is not None:
                    full_known = self._shared_judged.get(
                        smoke_cache_key(stage, tpl_digest, full_digs, self.limits, model_tools_digest=mt_dig)
                    )
                if full_known is not None and all(b.task.id in full_known for b in benches):
                    return True
        return False

    def _screen_one(
        self,
        name: str,
        reference: dict[str, dict[str, Any]],
        *,
        benches: Sequence[Bench] | None = None,
        task_groups: Mapping[str, str] | None = None,
        inc_evals: Mapping[str, Any] | None = None,
        max_workers: int | None = None,
        total_seconds_cap: float | None = None,
        run_probes: bool | None = None,
        probe_sample_size: int = FULL_PROBE_SAMPLE_SIZE,
        variant_timeout_seconds: float | None = None,
        scope_label: str = "full",
    ) -> tuple[dict[str, Any], str | None]:
        raw_source = self.work / "variants" / name
        if raw_source.is_symlink() or not raw_source.is_dir():
            return {"name": name, "status": "missing", "problem": f"variants/{name}/ 不存在或不是目录"}, None
        source = _resolve_variant_template(raw_source)
        folder = self.root / "checks" / f"screen-{self._next():03d}-{name}"
        template = folder / "template"
        cand_dig: str | None = None
        was_cached = False
        active = list(benches) if benches is not None else self._all_benches()
        var_deadline = (
            _DeadlineCancel(parent=None, timeout_s=variant_timeout_seconds)
            if variant_timeout_seconds is not None and variant_timeout_seconds > 0
            else None
        )
        judge_cancel = getattr(self, "_judge_cancel", None)
        outer_cancel = getattr(self, "cancel", None)
        var_cancel = (
            _CompositeCancel(judge_cancel, var_deadline)
            if var_deadline is not None
            else None
        )
        try:
            try:
                copy_tree(source, template)
            except (HarnessError, OSError) as error:
                return {"name": name, "status": "invalid", "problem": str(error)}, None
            if not (template / "predictor.py").is_file():
                return {"name": name, "status": "invalid",
                        "problem": "没有 predictor.py：变体应是扁平的 template/ 目录副本（predictor.py 直接位于 "
                                   f"variants/{name}/ 根目录），例如 "
                                   f"rm -rf variants/{name} && cp -r candidates/a/template variants/{name}"}, None
            cand_dig = template_digest(template)
            was_cached = self._is_stage_cached(cand_dig, active, stage=LOCAL_STAGE, cache=self._judged)
            try:
                reports = self._judge_template(
                    template, folder, benches=active, max_workers=max_workers,
                    cancel_override=var_cancel,
                    budget_event=var_deadline,
                    total_seconds_cap=total_seconds_cap,
                    run_probes=run_probes,
                    probe_sample_size=probe_sample_size,
                )
            except Cancelled:
                if (
                    var_deadline is not None
                    and var_deadline.expired
                    and not (judge_cancel is not None and judge_cancel.is_set())
                    and not (outer_cancel is not None and outer_cancel.is_set())
                ):
                    timeout_sec = round(float(variant_timeout_seconds or 0.0), 1)
                    return {
                        "name": name,
                        "status": "failed",
                        "timed_out": True,
                        "variant_timeout_seconds": timeout_sec,
                        "template_digest": cand_dig[:12],
                        "cached": False,
                        "problem": (
                            f"单变体筛选超出分级硬超时上限 {timeout_sec:.0f}s"
                            f"（scope={scope_label}），已中止该变体以防阻塞其余变体"
                        ),
                    }, cand_dig
                raise
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        task_steps = {
            b.task.id: str(getattr(getattr(b, "frame", None), "step", "") or "").strip()
            for b in active
        }
        res = self._screen_result(
            name,
            reports,
            reference,
            task_groups=task_groups,
            task_steps=task_steps,
            agent_local_baseline=getattr(self, "agent_local_baseline", None) or None,
        )
        hit_var_timeout = bool(
            (var_deadline is not None and var_deadline.expired)
            or any(rep.get("status") == "budget_capped" for rep in reports.values())
        )
        if hit_var_timeout and res.get("status") != "ok":
            res["timed_out"] = True
            if variant_timeout_seconds is not None:
                res["variant_timeout_seconds"] = round(float(variant_timeout_seconds), 1)
                res["problem"] = (
                    f"单变体筛选超出分级硬超时上限 {float(variant_timeout_seconds):.0f}s"
                    f"（scope={scope_label}），已中止该变体以防阻塞其余变体；"
                    f"{res.get('problem') or ''}"
                ).rstrip("；")
        if cand_dig:
            res["template_digest"] = cand_dig[:12]
        res["cached"] = bool(was_cached)
        cand_evals = (
            self._get_cached_evals(LOCAL_STAGE, cand_dig, active)
            if (res.get("status") == "ok" and cand_dig)
            else None
        )
        if cand_evals and inc_evals:
            ec = multi_task_error_correlation(cand_evals, inc_evals)
            if ec is not None:
                res["err_corr"] = round(ec, 4)
            rms_d = prediction_rms_distance(cand_evals, inc_evals)
            if rms_d is not None:
                res["pred_rms_dist"] = round(rms_d, 4)
            bdist = behavior_distance(ec, rms_d)
            if bdist is not None:
                res["behavior_dist"] = round(bdist, 4)
        feat_warns = _report_feature_degeneracy_warnings(reports, cand_evals)
        if feat_warns:
            res["feature_warnings"] = list(dict.fromkeys(feat_warns))[:4]
        return res, cand_dig

    @staticmethod
    def _screen_result(
        name: str,
        reports: dict[str, dict[str, Any]],
        reference: dict[str, dict[str, Any]],
        *,
        task_groups: Mapping[str, str] | None = None,
        task_steps: Mapping[str, str] | None = None,
        agent_local_baseline: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        tasks, failed = {}, []
        horizon_deltas: dict[HorizonKey, list[float]] = {}
        group_deltas: dict[str, list[float]] = {}
        task_gaps: list[float] = []
        group_gaps: dict[str, list[float]] = {}
        anchoring_risks: list[tuple[str, float, float, float, float]] = []
        step_by_task: dict[str, str] = {}
        for tid, rep in reports.items():
            ref_t = reference.get(tid) or {}
            st = str(
                (task_steps or {}).get(tid)
                or (rep.get("step") if isinstance(rep, Mapping) else "")
                or (ref_t.get("step") if isinstance(ref_t, Mapping) else "")
                or ""
            ).strip()
            if st:
                step_by_task[tid] = st
        multi_unit = len({st for st in step_by_task.values() if st}) > 1
        for task, report in reports.items():
            ref_task = reference.get(task) or {}
            incumbent = ref_task.get("score")
            ok = report["status"] == "ok" and report["coverage"] >= 0.999
            score = report["score"] if ok else None
            cand_h = report_horizon_scores(report) if ok else {}
            ref_h = ref_task.get("horizons") or (report_horizon_scores(ref_task) if ref_task.get("cells") else {})
            unit = step_by_task.get(task, "")
            task_h_delta = {}
            for h, c_val in sorted(cand_h.items()):
                ref_val = ref_h.get(h)
                if ref_val is None:
                    ref_val = ref_h.get(str(h))
                if ref_val is None and unit:
                    ref_val = ref_h.get(f"{unit}:{h}")
                if (
                    isinstance(ref_val, (int, float))
                    and not isinstance(ref_val, bool)
                    and math.isfinite(float(ref_val))
                ):
                    d_val = c_val - float(ref_val)
                    agg_key: HorizonKey = f"{unit or 'step'}:{h}" if multi_unit else h
                    task_h_delta[str(agg_key)] = round(d_val, 4)
                    horizon_deltas.setdefault(agg_key, []).append(d_val)
            task_delta = score - incumbent if isinstance(score, float) and isinstance(incumbent, float) else None
            if task_delta is not None and task_groups and task in task_groups:
                group_deltas.setdefault(task_groups[task], []).append(task_delta)
            entry: dict[str, Any] = {
                "score": score,
                "incumbent": incumbent,
                "delta": task_delta,
            }
            agent_ref = (
                finite_float(agent_local_baseline.get(task))
                if isinstance(agent_local_baseline, Mapping)
                else None
            )
            if agent_ref is not None:
                entry["agent_local_ref"] = round(agent_ref, 4)
                if isinstance(score, float) and math.isfinite(score):
                    gap_val = score - agent_ref
                    entry["gap_vs_agent_local"] = round(gap_val, 4)
                    task_gaps.append(gap_val)
                    grp_key = str(task_groups[task]) if (task_groups and task in task_groups) else str(task)
                    group_gaps.setdefault(grp_key, []).append(gap_val)
                    if (
                        score >= WEAK_START_THRESHOLD - 1e-9
                        and gap_val < ANCHORING_RISK_GAP_THRESHOLD - 1e-9
                    ):
                        anchoring_risks.append(
                            (task, score, agent_ref, gap_val, agent_ref + ANCHORING_BREAKOUT_MARGIN)
                        )
            if task_h_delta:
                entry["horizons"] = task_h_delta
            if report.get("probes"):
                entry["probes"] = report["probes"]
            if report.get("diagnostics"):
                entry["diagnostics"] = report["diagnostics"]
            mt_ec_t = int(report.get("model_tool_error_count") or 0)
            if mt_ec_t > 0:
                entry["model_tool_error_count"] = mt_ec_t
                if report.get("model_tool_errors"):
                    entry["model_tool_errors"] = list(report["model_tool_errors"][:3])
            tasks[task] = entry
            if not ok:
                failed.append(f"{task}：状态 {report['status']}，覆盖率 {report['coverage']:.0%}，"
                              f"错误 {report['errors'][:1]}")
        mt_err_count_all, mt_errs_all, mt_last_err_all = _collect_model_tool_errors(reports)
        if failed:
            fail_out: dict[str, Any] = {
                "name": name,
                "status": "failed",
                "problem": "；".join(failed[:3]),
                "tasks": tasks,
            }
            if mt_err_count_all > 0 or mt_errs_all:
                fail_out["model_tool_error_count"] = mt_err_count_all
                fail_out["model_tool_errors"] = mt_errs_all
                if mt_last_err_all:
                    fail_out["last_model_tool_error"] = mt_last_err_all
            return fail_out
        values = [item["score"] for item in tasks.values()]
        deltas = [item["delta"] for item in tasks.values() if item["delta"] is not None]
        mean_horizons = {
            str(h): round(float(sum(vals) / len(vals)), 4)
            for h, vals in sorted(horizon_deltas.items(), key=lambda kv: _horizon_sort_key(kv[0]))
        }
        out: dict[str, Any] = {
            "name": name,
            "status": "ok",
            "mean": float(sum(values) / len(values)),
            "gain": float(sum(deltas) / len(deltas)) if deltas else None,  # over the tasks the incumbent scored
            "better": sum(1 for delta in deltas if delta > SCREEN_TIE),
            "worse": sum(1 for delta in deltas if delta < -SCREEN_TIE),
            "worst": min(deltas) if deltas else None,
            "tasks": tasks,
        }
        if mean_horizons:
            out["horizons"] = mean_horizons
            out["worst_horizon"] = min(mean_horizons.values())
        dead_h = _dead_horizons(reports)
        if dead_h:
            out["dead_horizons"] = dead_h
            h_desc = "、".join(f"h={h}" for h in dead_h)
            out["dead_horizon_warning"] = (
                f"死时距预警：{h_desc} 在全部评测任务上的本地技能均接近 0（|skill| < 1e-4），"
                "表明该时距分支未生效或触发了静默回退。"
            )
        if group_deltas:
            g_means = {g: round(float(sum(vs) / len(vs)), 4) for g, vs in sorted(group_deltas.items()) if vs}
            out["group_gains"] = g_means
            out["group_split"] = bool(
                len(g_means) >= 2 and max(g_means.values()) > SCREEN_TIE and min(g_means.values()) < -SCREEN_TIE
            )
        if task_gaps:
            mean_gap = float(sum(task_gaps) / len(task_gaps))
            g_gap_means = {g: float(sum(vs) / len(vs)) for g, vs in sorted(group_gaps.items()) if vs}
            min_group_gap = min(g_gap_means.values())
            dro_score = mean_gap - COLD_START_GROUP_DRO_LAMBDA * max(0.0, -min_group_gap)
            out["mean_gap_vs_agent_local"] = round(mean_gap, 4)
            out["group_gaps_vs_agent_local"] = {g: round(v, 4) for g, v in g_gap_means.items()}
            out["min_group_gap_vs_agent_local"] = round(min_group_gap, 4)
            out["group_dro_score"] = round(dro_score, 4)
        if anchoring_risks:
            anchoring_risks.sort(key=lambda item: item[3])
            out["anchoring_risk_tasks"] = [
                {
                    "task": tid,
                    "score": round(sc, 4),
                    "agent_local_ref": round(aref, 4),
                    "gap_vs_agent_local": round(gap, 4),
                    "breakout_target": round(bt, 4),
                }
                for tid, sc, aref, gap, bt in anchoring_risks
            ]
            preview = "、".join(
                f"{tid}({sc:.4f} vs ref {aref:.4f}, gap {gap:+.4f}, 目标破壁 ≥ {bt:.4f})"
                for tid, sc, aref, gap, bt in anchoring_risks[:3]
            )
            out["anchoring_risk_warning"] = (
                f"⚠ 锚定风险预警：{preview}（本地分已 ≥ {WEAK_START_THRESHOLD:.2f} 且落后可见本地智能体基线 "
                f"> {abs(ANCHORING_RISK_GAP_THRESHOLD):.3f}，易诱使内循环陷入局部修补而非洁净突破）；"
                f"请优先补强短板任务组使其跨过 agent_local_ref + {ANCHORING_BREAKOUT_MARGIN:.2f} 目标破壁线。"
            )
        probe_agg = _aggregate_probe_summaries(
            {tid: rep["probes"] for tid, rep in reports.items() if rep.get("probes")}
        )
        if probe_agg is not None:
            out["probes"] = probe_agg
        diag_agg = _aggregate_diagnostic_summaries(
            {tid: rep["diagnostics"] for tid, rep in reports.items() if rep.get("diagnostics")}
        )
        if diag_agg is not None:
            out["diagnostics"] = diag_agg
        if mt_err_count_all > 0 or mt_errs_all:
            out["model_tool_error_count"] = mt_err_count_all
            out["model_tool_errors"] = mt_errs_all
            if mt_last_err_all:
                out["last_model_tool_error"] = mt_last_err_all
            err_prev = " | ".join(mt_errs_all[:2]) if mt_errs_all else (mt_last_err_all or "unknown error")
            out["model_tool_error_warning"] = (
                f"⚠ 模型工具 RPC 失败 {mt_err_count_all} 次（可能被模板内 try/except 静默吞掉导致 GPU/制品未生效）："
                f"{err_prev}"
            )
        return out

    def probe_method(self, source: str, digest: str = "", variant: str = "") -> dict[str, Any]:
        self._open()
        source = method_source(source)
        if self.method_registry is None or self.method_research == "internal":
            raise ToolError("this session has no registered methods")
        if not isinstance(variant, str) or (variant and not VARIANT_NAME.fullmatch(variant)):
            raise ToolError("variant must be a new directory name under variants/")
        with self._screen_lock:
            self._open()
            if len(self.method_probes) >= METHOD_RECORD_LIMIT:
                raise ToolError(f"at most {METHOD_RECORD_LIMIT} method probes per review")
            found = self.method_registry.find_source(source)
            matched = [item for item in found if not digest or digest == item.digest]
            if len(matched) != 1:
                result = {"source": source, "status": "select_digest" if found else "unregistered",
                          **({"matches": [item.describe() for item in found[:METHOD_RECORD_LIMIT]]} if found else {})}
                self.method_probes.append({"source": source, "status": result["status"]})
                return {**result, **self._clock_hint(with_reminders=True)}
            if self.cancel is not None and self.cancel.is_set():
                raise Cancelled("the run was cancelled")
            left_for_probe = self._current_deadline() - clock.now() - max(self._variant_seconds, default=0.0)
            if self._screened >= SCREEN_TOTAL or left_for_probe < SCREEN_RESERVE:
                result = {"source": source, "status": "budget_reserved", "method": matched[0].describe()}
                self.method_probes.append(result)
                return {**result, **self._clock_hint(with_reminders=True)}
            with tempfile.TemporaryDirectory(prefix="ecogym-method-", dir=scratch_root()) as scratch:
                folder = Path(scratch)
                template = folder / "template"
                method = self.method_registry.materialize(matched[0].digest, template)
                template_id = template_digest(template)
                started = clock.now()
                reference = self.incumbent_smoke()
                reports = self._judge_template(template, folder, run_probes=False)
                self._screened += 1
                self._variant_seconds.append(clock.now() - started)
                method_steps = {
                    b.task.id: str(getattr(getattr(b, "frame", None), "step", "") or "").strip()
                    for b in self._all_benches()
                }
                result = {"source": source, "status": "evaluated", "method": method.describe(),
                          "template_digest": template_id,
                          "result": self._screen_result(method.id, reports, reference, task_steps=method_steps)}
                self.method_probes.append(result)
                if variant:
                    self._open()
                    try:
                        _publish_adapter(self.root, template, variant)
                    except OSError as error:
                        raise ToolError(f"could not stage a fresh variant: {error.strerror}") from None
                    result["variant"] = variant
            return {**result, **self._clock_hint(with_reminders=True)}

    def record_method(self, source: str, name: str, decision: str, rationale: str, candidate: str = "",
                      digest: str = "") -> dict[str, Any]:
        self._open()
        if self.method_research == "internal":
            raise ToolError("this session is not configured for method research")
        if decision not in METHOD_DECISIONS or (candidate and candidate not in self.names):
            raise ToolError("unknown method decision or candidate")
        if not isinstance(name, str) or not name.strip() or not isinstance(rationale, str) or not rationale.strip():
            raise ToolError("name and rationale must be nonempty text")
        ignored_digest = False
        if digest and (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            if self.method_registry is None:
                # Models occasionally confuse "digest" with a Chinese summary string when no probe_method exists.
                digest = ""
                ignored_digest = True
            else:
                raise ToolError("digest 仅用于填写 probe_method 返回的 64 位十六进制哈希；未调用 probe_method 时请留空")
        raw_source = str(source).strip() if isinstance(source, str) else source
        if isinstance(raw_source, str) and re.match(r"^https?://\S+\s+[\(（\[].+[\)）\]]$", raw_source):
            raw_source = raw_source.split(None, 1)[0]
        source = method_source(raw_source)
        if self.method_research == "supplied" and not (
                self.method_registry and self.method_registry.find_source(source)):
            raise ToolError("supplied mode records sources listed in the method cards")
        item = {"source": source, "name": name.strip()[:160], "decision": decision,
                "rationale": rationale.strip()[:1200], "candidate": candidate, "digest": digest}
        with self._lock:
            self._open()
            if len(self.method_records) >= METHOD_RECORD_LIMIT:
                raise ToolError(f"at most {METHOD_RECORD_LIMIT} method records per review")
            self.method_records.append(item)
        ignored = {"note": "未配置 probe_method，已自动忽略非哈希 digest 参数"} if ignored_digest else {}
        return {"recorded": True, **self._clock_hint(), **ignored}

    def _run_cached_blackbox_integrity_audit(
        self,
        benches: Sequence[Bench],
        program_dir: Path,
        *,
        tpl_digest: str,
        evals_map: Mapping[str, Any] | None,
        reports: Mapping[str, Mapping[str, Any]] | None = None,
        max_tasks: int = 2,
    ) -> tuple[list[str], list[str]]:
        """Run cached single-fit black-box ``future_known``-drop & origin-mutation audits."""

        rt = getattr(self, "runtime", None)
        if rt is None or judge_program is not _REAL_JUDGE_PROGRAM:
            return [], []
        if not benches or not tpl_digest or not (program_dir / "predictor.py").is_file():
            return [], []
        bench_digs = tuple(b.digest for b in benches)
        cache_key = (tpl_digest, bench_digs)
        with self._lock:
            cached = self._blackbox_audit_cache.get(cache_key)
        if cached is not None:
            return list(cached[0]), list(cached[1])
        # Skip tasks whose template already reported all-future ignored to avoid duplicate noise on future_only
        skip_fut_only_tids: set[str] = set()
        for tid, rep in (reports or {}).items():
            if not isinstance(rep, Mapping):
                continue
            fs = rep.get("future_sensitivity")
            if isinstance(fs, Mapping) and bool(fs.get("checked")) and bool(fs.get("future_ignored")):
                skip_fut_only_tids.add(str(tid))
        bounded_limits = Limits(
            fit_seconds=min(float(self.limits.fit_seconds), 25.0),
            forecast_seconds=min(float(self.limits.forecast_seconds), 5.0),
            total_seconds=min(float(self.limits.total_seconds), 35.0),
            max_error_share=self.limits.max_error_share,
        )
        fk_warns, om_warns = _probe_blackbox_integrity_warnings(
            benches,
            program_dir,
            LOCAL_STAGE,
            self.runtime,
            limits=bounded_limits,
            evals_map=evals_map,
            cancel=self._judge_cancel,
            model_context=self.model_context if self._model_tools_enabled() else None,
            max_tasks=max_tasks,
            skip_future_only_tasks=skip_fut_only_tids,
        )
        with self._lock:
            if len(self._blackbox_audit_cache) >= MAX_SHARED_JUDGED:
                self._blackbox_audit_cache.pop(next(iter(self._blackbox_audit_cache)))
            self._blackbox_audit_cache[cache_key] = (list(fk_warns), list(om_warns))
        return fk_warns, om_warns

    def _best_archived_frontier_local_score(self) -> tuple[str | None, float | None]:
        """Return ``(label, mean_local_score)`` for the best archived non-naive frontier template on this suite.

        Uses only the immutable session-start frontier baseline (``frontier_local_scores`` snapshotted at
        init/session start and ``bootstrap_frontier``) so checking another candidate never mutates earlier
        candidates' frontier threshold mid-session.
        """

        best_label: str | None = None
        best_score: float | None = None

        def _consider(label: str, score: float | None) -> None:
            nonlocal best_label, best_score
            if score is None or not math.isfinite(score):
                return
            if best_score is None or score > best_score + 1e-12:
                best_label = label
                best_score = float(score)

        for lbl, sc in (getattr(self, "frontier_local_scores", None) or {}).items():
            _consider(str(lbl), finite_float(sc))
        excl_digs = getattr(self, "_excluded_frontier_digests", frozenset())
        for entry in getattr(self, "bootstrap_frontier", ()) or ():
            if not isinstance(entry, Mapping):
                continue
            e_dig = str(entry.get("digest") or "")
            if (
                (e_dig and e_dig in excl_digs)
                or entry.get("probe_passed") is False
                or entry.get("diag_passed") is False
            ):
                continue
            lbl = str(entry.get("label") or entry.get("digest") or "bootstrap_frontier")[:24]
            sc = finite_float(entry.get("local_score"))
            if sc is None:
                sc = finite_float(entry.get("score"))
            _consider(lbl, sc)
        return best_label, best_score

    def _resolve_frontier_blend_reference(
        self,
        active_benches: Sequence[Bench],
        pre_benches: Sequence[Bench],
        *,
        folder: Path,
        cancel_override: Any = None,
        budget_event: threading.Event | None = None,
        task_total_cap: float | None = None,
    ) -> tuple[str, Harness, str, float] | None:
        """Select and warm the best archived frontier template when incumbent is naive (``det_score <= 0.01``)."""

        if not self.archived or not active_benches:
            return None
        inc_dig = getattr(self.incumbent, "digest", "")
        inc_tpl_dig = self._incumbent_template_digest()
        excluded_digests = getattr(self, "_excluded_frontier_digests", frozenset()) or frozenset()
        validated_frontier_labels = set((getattr(self, "frontier_local_scores", None) or {}).keys())
        score_hints: dict[str, float] = dict(getattr(self, "frontier_local_scores", None) or {})
        digest_hints: dict[str, float] = {}
        for entry in getattr(self, "bootstrap_frontier", ()) or ():
            if not isinstance(entry, Mapping):
                continue
            e_dig = str(entry.get("digest") or "")
            if (
                (e_dig and e_dig in excluded_digests)
                or entry.get("probe_passed") is False
                or entry.get("diag_passed") is False
                or _is_disqualified_frontier_candidate(entry)
            ):
                continue
            sc = finite_float(entry.get("local_score"))
            if sc is None:
                sc = finite_float(entry.get("score"))
            if sc is None:
                continue
            if entry.get("label"):
                score_hints.setdefault(str(entry["label"]), sc)
            if e_dig:
                digest_hints.setdefault(e_dig, sc)

        candidates: list[tuple[int, float, str, Harness, str]] = []
        bench_digs = tuple(b.digest for b in active_benches)
        mt_dig = self._model_tools_digest()
        for lbl, h_obj in sorted(self.archived.items()):
            h_dig = str(getattr(h_obj, "digest", "") or "")
            if h_dig == inc_dig or (h_dig and h_dig in excluded_digests):
                continue
            h_root = getattr(h_obj, "root", None)
            if not isinstance(h_root, Path):
                continue
            tpl_dir = h_root / "template"
            if not (tpl_dir / "predictor.py").is_file():
                continue
            try:
                tdig = template_digest(tpl_dir)
            except OSError:
                continue
            if inc_tpl_dig and tdig == inc_tpl_dig:
                continue
            cached = self._judged.get((tdig, bench_digs))
            if cached is None and self._shared_judged is not None:
                cached = self._shared_judged.get(
                    smoke_cache_key(LOCAL_STAGE, tdig, bench_digs, self.limits, model_tools_digest=mt_dig)
                )
            if isinstance(cached, Mapping):
                if lbl in validated_frontier_labels:
                    if _smoke_reports_have_diag_or_probe_error(cached):
                        continue
                elif _smoke_reports_have_gate_failure(cached):
                    continue
            hint = score_hints.get(lbl)
            if hint is None and h_dig:
                hint = digest_hints.get(h_dig)
            if hint is None and isinstance(cached, Mapping):
                scs = [
                    sc
                    for b in active_benches
                    if isinstance(cached.get(b.task.id), Mapping)
                    and cached[b.task.id].get("status") == "ok"
                    and (sc := finite_float(cached[b.task.id].get("score"))) is not None
                ]
                if scs:
                    hint = float(sum(scs) / len(scs))
            is_stone = int(
                lbl in getattr(self, "_active_stepping_stone_labels", ())
                or (h_dig and h_dig in getattr(self, "_active_stepping_stone_digests", ()))
            )
            candidates.append((0 if hint is not None else (1 if is_stone else 2), -(hint or 0.0), lbl, h_obj, tdig))

        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))

        best_choice: tuple[str, Harness, str, float] | None = None
        for _prio, _neg_hint, lbl, h_obj, tdig in candidates[:3]:
            if budget_event is not None and budget_event.is_set():
                break
            tpl_dir = h_obj.root / "template"
            try:
                f_reps = self._judge_template(
                    tpl_dir,
                    folder / f"_frontier_uq_{self._safe_alias(lbl, 'f')[:16]}",
                    benches=active_benches,
                    cancel_override=cancel_override,
                    budget_event=budget_event,
                    total_seconds_cap=task_total_cap,
                    run_probes=False,
                )
            except Cancelled:
                if budget_event is not None and budget_event.is_set():
                    break
                raise
            except Exception:
                continue
            if lbl in validated_frontier_labels:
                if _smoke_reports_have_diag_or_probe_error(f_reps):
                    continue
            elif _smoke_reports_have_gate_failure(f_reps):
                continue
            ok_scs = [
                sc
                for b in active_benches
                if isinstance(f_reps.get(b.task.id), Mapping)
                and f_reps[b.task.id].get("status") == "ok"
                and float(f_reps[b.task.id].get("coverage") or 0.0) >= 0.999
                and (sc := finite_float(f_reps[b.task.id].get("score"))) is not None
            ]
            if len(ok_scs) != len(active_benches):
                continue
            mean_sc = float(sum(ok_scs) / len(ok_scs))
            if mean_sc <= 0.01:
                continue
            if best_choice is None or mean_sc > best_choice[3] + 1e-12:
                best_choice = (lbl, h_obj, tdig, mean_sc)

        if best_choice is None:
            return None
        lbl, h_obj, tdig, mean_sc = best_choice
        if (
            pre_benches
            and not (budget_event is not None and budget_event.is_set())
            and not self._get_cached_evals(PRE_LOCAL_STAGE, tdig, pre_benches)
        ):
            try:
                self._judge_template_pre(
                    h_obj.root / "template",
                    folder / f"_frontier_pre_{self._safe_alias(lbl, 'f')[:16]}",
                    benches=pre_benches,
                    cancel_override=cancel_override,
                    budget_event=budget_event,
                    total_seconds_cap=task_total_cap,
                )
            except Cancelled:
                if budget_event is None or not budget_event.is_set():
                    raise
            except Exception:
                pass
        return (lbl, h_obj, tdig, mean_sc)

    def _inner_model_telemetry_suppressed(self) -> bool:
        return int(getattr(self._telemetry_local, "suppress_depth", 0)) > 0

    @contextlib.contextmanager
    def _suppress_inner_model_telemetry(self) -> Any:
        """Suppress overlapping inner ``_judge_template_stage`` telemetry when outer wall time is recorded."""

        depth = int(getattr(self._telemetry_local, "suppress_depth", 0))
        self._telemetry_local.suppress_depth = depth + 1
        try:
            yield
        finally:
            self._telemetry_local.suppress_depth = depth

    def _record_model_telemetry(self, *, seconds: float = 0.0, device: str = "") -> None:
        """Accumulate Mode B model-tool wall seconds and active compute devices across the session."""

        sec_v = finite_float(seconds)
        dev_v = _normalize_device_used(device)
        with self._lock:
            if sec_v is not None and sec_v > 0.0:
                self._model_tool_seconds_total += sec_v
            if dev_v:
                self._model_devices_used.add(dev_v)

    def model_telemetry_summary(self) -> dict[str, Any]:
        """Return rolled-up Mode B ``model_tool_seconds`` and ``device_used`` metadata for ``evolver_finished``."""

        with self._lock:
            total_sec = round(float(self._model_tool_seconds_total), 3)
            devs = sorted(self._model_devices_used)
        primary_dev = (
            "cuda" if "cuda" in devs
            else ("mps" if "mps" in devs else ("cpu" if "cpu" in devs else ""))
        )
        return {
            "model_tool_seconds": total_sec,
            "device_used": primary_dev,
            "devices_used": devs,
        }

    def _compute_causal_blend(
        self,
        cand_dig: str,
        *,
        active_benches: Sequence[Bench],
        pre_benches: Sequence[Bench],
        task_groups: Mapping[str, str] | None = None,
        ref_tpl_digest: str | None = None,
    ) -> dict[str, Any]:
        """Fit convex blend weight strictly on ``calibration_pre`` and evaluate out-of-sample on ``calibration_uq``."""

        inc_dig = ref_tpl_digest if ref_tpl_digest is not None else self._incumbent_template_digest()
        inc_pre_evals = self._get_cached_evals(PRE_LOCAL_STAGE, inc_dig, pre_benches)
        cand_pre_evals = self._get_cached_evals(PRE_LOCAL_STAGE, cand_dig, pre_benches)
        inc_uq_evals = self._get_cached_evals(LOCAL_STAGE, inc_dig, active_benches)
        cand_uq_evals = self._get_cached_evals(LOCAL_STAGE, cand_dig, active_benches)
        if not (inc_pre_evals and cand_pre_evals and inc_uq_evals and cand_uq_evals):
            return {}
        shared_pre = [
            tid
            for tid in sorted(set(inc_pre_evals) & set(cand_pre_evals))
            if np.isfinite(inc_pre_evals[tid].predicted).all() and np.isfinite(cand_pre_evals[tid].predicted).all()
        ]
        shared_uq = [
            tid
            for tid in sorted(set(inc_uq_evals) & set(cand_uq_evals))
            if np.isfinite(inc_uq_evals[tid].predicted).all() and np.isfinite(cand_uq_evals[tid].predicted).all()
        ]
        if not shared_pre or not shared_uq:
            return {}
        best_w: float | None = None
        best_pre_gain = -1e18
        for w in BLEND_WEIGHT_GRID:
            deltas_w: list[float] = []
            for tid in shared_pre:
                try:
                    blended = convex_blend_evaluation(inc_pre_evals[tid], cand_pre_evals[tid], w)
                    s_bl = blended.score()
                    s_inc = inc_pre_evals[tid].score()
                except ValueError:
                    continue
                if np.isfinite(s_bl) and np.isfinite(s_inc):
                    deltas_w.append(float(s_bl - s_inc))
            if deltas_w:
                mean_w = float(sum(deltas_w) / len(deltas_w))
                if mean_w > best_pre_gain + 1e-12:
                    best_pre_gain = mean_w
                    best_w = w
        if best_w is None:
            return {}
        uq_deltas: dict[str, float] = {}
        uq_blended_scores: list[float] = []
        for tid in shared_uq:
            try:
                blended_uq = convex_blend_evaluation(inc_uq_evals[tid], cand_uq_evals[tid], best_w)
                s_bl = blended_uq.score()
                s_inc = inc_uq_evals[tid].score()
            except ValueError:
                continue
            if np.isfinite(s_bl) and np.isfinite(s_inc):
                uq_deltas[tid] = float(s_bl - s_inc)
                uq_blended_scores.append(float(s_bl))
        if not uq_deltas:
            return {}
        blend_uq_gain = float(sum(uq_deltas.values()) / len(uq_deltas))
        blend_uq_score = float(sum(uq_blended_scores) / len(uq_blended_scores)) if uq_blended_scores else None
        # Use pure out-of-sample blend_uq_gain for blend_wf_gain so in-sample best_pre_gain
        # (maximized over BLEND_WEIGHT_GRID on calibration_pre) never biases ranking or gating.
        blend_wf_gain = blend_uq_gain
        out: dict[str, Any] = {
            "blend_w": best_w,
            "blend_pre_gain": round(best_pre_gain, 4),
            "blend_uq_gain": round(blend_uq_gain, 4),
            **({"blend_uq_score": round(blend_uq_score, 4)} if blend_uq_score is not None else {}),
            "blend_wf_gain": round(blend_wf_gain, 4),
        }
        if task_groups:
            bg_vals: dict[str, list[float]] = {}
            for tid, d_val in uq_deltas.items():
                grp = task_groups.get(tid)
                if grp:
                    bg_vals.setdefault(grp, []).append(d_val)
            if len(bg_vals) >= 2:
                bg_means = {g: round(float(sum(vs) / len(vs)), 4) for g, vs in sorted(bg_vals.items()) if vs}
                out["blend_group_gains"] = bg_means
                out["blend_group_split"] = bool(
                    max(bg_means.values()) > SCREEN_TIE and min(bg_means.values()) < -SCREEN_TIE
                )
        return out

    @staticmethod
    def _safe_alias(raw: str, prefix: str = "model_tool") -> str:
        cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(raw or "").strip()).strip("._-")
        if not cleaned or not (cleaned[0].isalpha() or cleaned[0] == "_"):
            cleaned = f"{prefix}_{cleaned}" if cleaned else prefix
        return cleaned[:48]

    @staticmethod
    def _render_pretrained_probe_template(template_dir: Path, model_id: str, params: Mapping[str, Any]) -> None:
        spec = MODEL_CATALOG[model_id]
        template_dir.mkdir(parents=True, exist_ok=True)
        alias = EvolverTools._safe_alias(f"probe_{model_id}", prefix="probe")
        manifest: dict[str, Any] = {
            "schema": MODEL_TOOLS_MANIFEST_SCHEMA,
            "pretrained": [{"alias": alias, "model_id": model_id, "params": dict(params)}],
        }
        if spec.interface == "tsfm":
            code = (
                "from __future__ import annotations\n"
                "import ecogym_models\n\n"
                f"MODEL_ID = {model_id!r}\n"
                f"PARAMS = {dict(params)!r}\n\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n\n"
                "    def fit(self, history, future=None):\n"
                "        return None\n\n"
                "    def forecast(self, history, future=None):\n"
                "        kw = dict(PARAMS)\n"
                "        if self.spec.get('known_future_columns') and 'use_known_future' not in kw:\n"
                "            kw['use_known_future'] = True\n"
                "        return ecogym_models.forecast_tsfm(\n"
                "            MODEL_ID, history, self.spec, use_raw_history=True, **kw\n"
                "        )\n"
            )
        else:
            code = (
                "from __future__ import annotations\n"
                "import math\n"
                "import numpy as np\n"
                "import ecogym_models\n\n"
                f"MODEL_ID = {model_id!r}\n"
                f"PARAMS = {dict(params)!r}\n\n"
                "def _clean_inf(arr):\n"
                "    out = np.asarray(arr, dtype=np.float64).copy()\n"
                "    out[~np.isfinite(out)] = np.nan\n"
                "    return out\n\n"
                "def _lag_offsets(spec):\n"
                "    raw_s = spec.get('season_steps')\n"
                "    s_val = (\n"
                "        int(raw_s)\n"
                "        if isinstance(raw_s, (int, float)) and not isinstance(raw_s, bool) and int(raw_s) > 1\n"
                "        else 0\n"
                "    )\n"
                "    horizons = [int(h) for h in (spec.get('horizons') or [1]) if int(h) > 0]\n"
                "    max_h = max(horizons) if horizons else 1\n"
                "    cap = max(4, min(256, s_val if s_val > 1 else max(4, max_h)))\n"
                "    raw = [1, max(2, round(cap ** (1.0 / 3.0))), max(3, round(cap ** (2.0 / 3.0))), cap]\n"
                "    out = []\n"
                "    for v in raw:\n"
                "        if out and v <= out[-1]:\n"
                "            v = out[-1] + 1\n"
                "        out.append(int(v))\n"
                "    return tuple(out), max(cap, max_h)\n\n"
                "def _lag_features(vals, idx, ti, target_scale, lags, run_cap):\n"
                "    cur = vals[idx]\n"
                "    prev1 = vals[idx - 1] if idx >= 1 else np.full_like(cur, np.nan)\n"
                "    t0 = cur[ti]\n"
                "    scale = target_scale if target_scale > 1e-6 else 1.0\n"
                "    # Preserve native NaNs for TabFM / GBDT models\n"
                "    diffs = []\n"
                "    for lag in lags:\n"
                "        tl = vals[idx - lag, ti] if idx >= lag else np.nan\n"
                "        diffs.append((t0 - tl) / scale if (np.isfinite(t0) and np.isfinite(tl)) else np.nan)\n"
                "    run_len = 0\n"
                "    k = idx\n"
                "    while k >= 0 and run_len < run_cap and np.isfinite(vals[k, ti]):\n"
                "        run_len += 1\n"
                "        k -= 1\n"
                "    summary = np.array([\n"
                "        t0 / scale if np.isfinite(t0) else np.nan,\n"
                "        *diffs,\n"
                "        float(run_len) / float(max(1, run_cap)),\n"
                "    ], dtype=np.float64)\n"
                "    return np.concatenate([cur, cur - prev1, summary], axis=0)\n\n"
                "def _future_features_fit(future_map, fcols, pairings, col_idx, vals, idx, h):\n"
                "    if not fcols:\n"
                "        return np.empty(0, dtype=np.float64)\n"
                "    feats = []\n"
                "    for fc in fcols:\n"
                "        arr = future_map.get(fc) if isinstance(future_map, dict) else None\n"
                "        fv = np.nan\n"
                "        p_mean = np.nan\n"
                "        fdz = np.nan\n"
                "        if arr is not None and arr.ndim == 2 and idx < arr.shape[0] and h <= arr.shape[1]:\n"
                "            v = float(arr[idx, h - 1])\n"
                "            if np.isfinite(v):\n"
                "                fv = v\n"
                "            sl = arr[idx, :h]\n"
                "            fin = sl[np.isfinite(sl)]\n"
                "            if fin.size:\n"
                "                p_mean = float(np.mean(fin))\n"
                "            pcol = pairings.get(fc, fc)\n"
                "            pv = float(vals[idx, col_idx[pcol]]) if pcol in col_idx else np.nan\n"
                "            if np.isfinite(fv) and np.isfinite(pv):\n"
                "                fdz = fv - pv\n"
                "            elif np.isfinite(fv) and h > 1 and np.isfinite(float(arr[idx, 0])):\n"
                "                fdz = fv - float(arr[idx, 0])\n"
                "        feats.extend([fv, p_mean, fdz])\n"
                "    return np.asarray(feats, dtype=np.float64)\n\n"
                "def _future_features_forecast(future, fcols, pairings, col_idx, vals, last_idx, h):\n"
                "    if not fcols:\n"
                "        return np.empty(0, dtype=np.float64)\n"
                "    feats = []\n"
                "    for fc in fcols:\n"
                "        col_vals = None\n"
                "        if future is not None:\n"
                "            if hasattr(future, 'columns') and fc in future.columns:\n"
                "                col_vals = future[fc].to_numpy(dtype=np.float64, copy=False)\n"
                "            elif isinstance(future, dict) and fc in future:\n"
                "                col_vals = np.asarray(future[fc], dtype=np.float64)\n"
                "        fv = np.nan\n"
                "        p_mean = np.nan\n"
                "        fdz = np.nan\n"
                "        if col_vals is not None and col_vals.size >= h:\n"
                "            v = float(col_vals[h - 1])\n"
                "            if np.isfinite(v):\n"
                "                fv = v\n"
                "            sl = col_vals[:h]\n"
                "            fin = sl[np.isfinite(sl)]\n"
                "            if fin.size:\n"
                "                p_mean = float(np.mean(fin))\n"
                "            pcol = pairings.get(fc, fc)\n"
                "            pv = (\n"
                "                float(vals[last_idx, col_idx[pcol]])\n"
                "                if (pcol in col_idx and last_idx >= 0)\n"
                "                else np.nan\n"
                "            )\n"
                "            if np.isfinite(fv) and np.isfinite(pv):\n"
                "                fdz = fv - pv\n"
                "            elif np.isfinite(fv) and h > 1 and np.isfinite(float(col_vals[0])):\n"
                "                fdz = fv - float(col_vals[0])\n"
                "        feats.extend([fv, p_mean, fdz])\n"
                "    return np.asarray(feats, dtype=np.float64)\n\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.handle = None\n"
                "        self.scales = {}\n"
                "        self.keep_cols = None\n"
                "        self.target_ids = {}\n"
                "        self.last_finite = {}\n"
                "        self.future_cols = []\n"
                "        self.lags, self.run_cap = _lag_offsets(spec)\n\n"
                "    def fit(self, history, future=None):\n"
                "        self.handle = None\n"
                "        self.scales = {}\n"
                "        self.keep_cols = None\n"
                "        self.target_ids = {}\n"
                "        self.last_finite = {}\n"
                "        self.future_cols = []\n"
                "        cols = list(history.columns)\n"
                "        vals = _clean_inf(history.to_numpy(dtype=np.float64, copy=False))\n"
                "        if vals.ndim != 2 or vals.shape[0] < 8:\n"
                "            return\n"
                "        col_idx = {c: i for i, c in enumerate(cols)}\n"
                "        targets = list(self.spec.get('targets') or [])\n"
                "        horizons = [int(h) for h in (self.spec.get('horizons') or [])]\n"
                "        pairings = dict(self.spec.get('future_pairings') or {})\n"
                "        kf_decl = list(self.spec.get('known_future_columns') or [])\n"
                "        if isinstance(future, dict) and kf_decl:\n"
                "            self.future_cols = [fc for fc in kf_decl if fc in future]\n"
                "        n = vals.shape[0]\n"
                "        rows_x, rows_y = [], []\n"
                "        max_per_pair = max(64, min(320, 1800 // max(1, len(targets) * max(1, len(horizons)))))\n"
                "        for t_ord, t_name in enumerate(targets):\n"
                "            if t_name not in col_idx:\n"
                "                continue\n"
                "            self.target_ids[t_name] = float(t_ord)\n"
                "            ti = col_idx[t_name]\n"
                "            fin = vals[np.isfinite(vals[:, ti]), ti]\n"
                "            scale = float(np.std(fin)) if fin.size >= 4 else 1.0\n"
                "            if not np.isfinite(scale) or scale <= 1e-6:\n"
                "                scale = 1.0\n"
                "            self.scales[t_name] = scale\n"
                "            self.last_finite[t_name] = float(fin[-1]) if fin.size else 0.0\n"
                "            for h in horizons:\n"
                "                if n <= h + 4:\n"
                "                    continue\n"
                "                valid_indices = [\n"
                "                    idx for idx in range(1, n - h)\n"
                "                    if np.isfinite(vals[idx, ti]) and np.isfinite(vals[idx + h, ti])\n"
                "                ]\n"
                "                if len(valid_indices) > max_per_pair:\n"
                "                    valid_indices = valid_indices[-max_per_pair:]\n"
                "                h_meta = np.array([float(t_ord), float(h), math.log1p(float(h))], dtype=np.float64)\n"
                "                for idx in valid_indices:\n"
                "                    base_f = _lag_features(vals, idx, ti, scale, self.lags, self.run_cap)\n"
                "                    if self.future_cols:\n"
                "                        fut_f = _future_features_fit(\n"
                "                            future, self.future_cols, pairings, col_idx, vals, idx, h\n"
                "                        )\n"
                "                        rows_x.append(np.concatenate([h_meta, base_f, fut_f], axis=0))\n"
                "                    else:\n"
                "                        rows_x.append(np.concatenate([h_meta, base_f], axis=0))\n"
                "                    # Predict scale-normalized delta so one pooled handle serves all pairs\n"
                "                    rows_y.append(float((vals[idx + h, ti] - vals[idx, ti]) / scale))\n"
                "        if len(rows_y) >= 8:\n"
                "            X = _clean_inf(np.asarray(rows_x, dtype=np.float64))\n"
                "            keep = np.any(np.isfinite(X), axis=0)\n"
                "            if np.any(keep):\n"
                "                self.keep_cols = keep\n"
                "                X = X[:, keep]\n"
                "                y = np.asarray(rows_y, dtype=np.float64)\n"
                "                self.handle = ecogym_models.fit_tabular(\n"
                "                    MODEL_ID, X, y, config=PARAMS, seed=0\n"
                "                )\n\n"
                "    def forecast(self, history, future=None):\n"
                "        cols = list(history.columns)\n"
                "        tail_w = max(self.run_cap, max(self.lags) + 1) + 1\n"
                "        tail_df = (\n"
                "            history.iloc[-tail_w:]\n"
                "            if hasattr(history, 'iloc') and hasattr(history, '__len__') and len(history) > tail_w\n"
                "            else history\n"
                "        )\n"
                "        vals = _clean_inf(tail_df.to_numpy(dtype=np.float64, copy=False))\n"
                "        col_idx = {c: i for i, c in enumerate(cols)}\n"
                "        targets = list(self.spec.get('targets') or [])\n"
                "        horizons = [int(h) for h in (self.spec.get('horizons') or [])]\n"
                "        pairings = dict(self.spec.get('future_pairings') or {})\n"
                "        last_idx = vals.shape[0] - 1\n"
                "        out = {}\n"
                "        batch_rows = []\n"
                "        batch_slots = []\n"
                "        for t_name in targets:\n"
                "            ti = col_idx.get(t_name)\n"
                "            raw_last = float(vals[last_idx, ti]) if (ti is not None and last_idx >= 0) else np.nan\n"
                "            if np.isfinite(raw_last):\n"
                "                self.last_finite[t_name] = raw_last\n"
                "                last_v = raw_last\n"
                "            else:\n"
                "                last_v = float(self.last_finite.get(t_name, 0.0))\n"
                "            out[t_name] = [last_v for _ in horizons]\n"
                "            if (\n"
                "                self.handle is None\n"
                "                or ti is None\n"
                "                or not np.isfinite(raw_last)\n"
                "                or t_name not in self.target_ids\n"
                "            ):\n"
                "                continue\n"
                "            scale = float(self.scales.get(t_name, 1.0))\n"
                "            base_f = _lag_features(vals, last_idx, ti, scale, self.lags, self.run_cap)\n"
                "            t_ord = self.target_ids[t_name]\n"
                "            for hi, h in enumerate(horizons):\n"
                "                h_meta = np.array([t_ord, float(h), math.log1p(float(h))], dtype=np.float64)\n"
                "                if self.future_cols:\n"
                "                    fut_f = _future_features_forecast(\n"
                "                        future, self.future_cols, pairings, col_idx, vals, last_idx, h\n"
                "                    )\n"
                "                    row = np.concatenate([h_meta, base_f, fut_f], axis=0)\n"
                "                else:\n"
                "                    row = np.concatenate([h_meta, base_f], axis=0)\n"
                "                if self.keep_cols is not None:\n"
                "                    row = row[self.keep_cols]\n"
                "                batch_rows.append(row)\n"
                "                batch_slots.append((t_name, hi, last_v, scale))\n"
                "        if batch_rows and self.handle is not None:\n"
                "            X_batch = _clean_inf(np.asarray(batch_rows, dtype=np.float64))\n"
                "            raw_p = ecogym_models.predict_tabular(self.handle, X_batch)\n"
                "            p_arr = np.asarray(raw_p, dtype=np.float64).ravel()\n"
                "            for idx, (t_name, hi, last_v, scale) in enumerate(batch_slots):\n"
                "                if idx < p_arr.size and np.isfinite(p_arr[idx]):\n"
                "                    out[t_name][hi] = last_v + float(p_arr[idx]) * scale\n"
                "        return out\n"
            )
        (template_dir / "model_tools.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (template_dir / "predictor.py").write_text(code, encoding="utf-8")

    @staticmethod
    def _segment_ids_or_runs(
        series: np.ndarray,
        segment_id: np.ndarray | Sequence[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(finite_mask, seg_ids)`` using explicit ``segment_id`` when provided, or generic contiguous
        finite run IDs as a fallback when ``segment_id`` is absent."""

        fin = np.isfinite(series)
        n = series.shape[0]
        if segment_id is not None:
            seg = np.asarray(segment_id, dtype=np.int64).ravel()
            if seg.shape[0] == n:
                if n == 0:
                    return fin, seg
                runs = np.zeros(n, dtype=np.int64)
                if n >= 2:
                    runs[1:] = np.cumsum(seg[1:] != seg[:-1], dtype=np.int64)
                runs = np.where(seg < 0, -1, runs)
                return fin, runs
        # Generic fallback when segment_id is absent: split on multi-step (>=2) non-finite gaps
        # so isolated 1-step missing sensor readings do not wipe out continuous h>1 training samples.
        seg_fallback = np.zeros(n, dtype=np.int64)
        if n >= 2:
            seg_fallback[1:] = np.cumsum((~fin[:-1]) & (~fin[1:]), dtype=np.int64)
        return fin, seg_fallback

    @staticmethod
    def _channel_lag_features(
        series: np.ndarray,
        idx: int,
        horizon: int,
        *,
        scale_floor: float = 0.0,
        season_steps: int = 0,
        max_horizon: int = 1,
        use_seasonal_anchor: bool = False,
        include_seasonal_slots: bool = False,
        segment_id: np.ndarray | Sequence[int] | None = None,
    ) -> tuple[np.ndarray, float, float] | None:
        """Build affine-invariant (shift- and unit-invariant) causal lag features strictly up to ``idx``.

        Respects explicit ``segment_id`` boundaries when provided (falling back to contiguous finite runs
        when absent). Lag offsets, run-length scaling, and horizon scaling derive dynamically from
        ``season_steps`` and ``max_horizon`` rather than hardcoded step constants.
        """

        last = float(series[idx])
        if not math.isfinite(last):
            return None
        s_steps = int(season_steps) if int(season_steps) > 1 else 0
        eff_max_h = max(1, int(max_horizon), int(horizon))
        lags = _dynamic_lag_offsets(s_steps, eff_max_h)
        lookback_span = max(lags[-1], s_steps, eff_max_h, 8)
        scan_floor = max(0, idx - lookback_span)
        seg_arr: np.ndarray | None = None
        if segment_id is not None:
            cand_seg = np.asarray(segment_id, dtype=np.int64).ravel()
            if cand_seg.shape[0] == series.shape[0]:
                seg_arr = cand_seg
        seg_start = scan_floor
        if seg_arr is not None:
            cur_seg = int(seg_arr[idx])
            if cur_seg < 0:
                seg_start = idx
            else:
                for pos in range(idx - 1, scan_floor - 1, -1):
                    if int(seg_arr[pos]) != cur_seg:
                        seg_start = pos + 1
                        break
        else:
            nan_run = 0
            for pos in range(idx - 1, scan_floor - 1, -1):
                if not math.isfinite(float(series[pos])):
                    nan_run += 1
                    if nan_run >= 2:
                        seg_start = pos + nan_run
                        break
                else:
                    nan_run = 0
        win_span = max(lags[-1], 8)
        win = series[max(seg_start, max(0, idx - win_span)) : idx + 1]
        finite_win = win[np.isfinite(win)]
        if finite_win.size == 0:
            return None
        w_mean = float(np.mean(finite_win))
        w_std = float(np.std(finite_win))
        floor_v = float(scale_floor) if math.isfinite(scale_floor) and scale_floor > 0.0 else 0.0
        scale = max(w_std, floor_v, 1e-6)

        def _val(offset: int) -> float:
            pos = idx - offset
            if pos < seg_start:
                return last
            v = float(series[pos])
            return v if math.isfinite(v) else last

        p_l0, p_l1, p_l2, p_l3 = _val(lags[0]), _val(lags[1]), _val(lags[2]), _val(lags[3])
        run_cap = max(8, lookback_span)
        run_len = 0
        k = idx
        while k >= seg_start and run_len < run_cap and math.isfinite(float(series[k])):
            run_len += 1
            k -= 1
        h_scale = float(max(eff_max_h, s_steps if s_steps > 1 else 1))
        raw_feats = [
            (last - w_mean) / scale,
            (last - p_l0) / scale,
            (last - p_l1) / scale,
            (last - p_l2) / scale,
            (last - p_l3) / scale,
            (p_l0 - p_l1) / scale,
            float(run_len) / float(run_cap),
            math.log1p(float(horizon)),
            float(horizon) / h_scale,
        ]
        anchor = last
        if s_steps > 1:
            s_anc = _val(s_steps - horizon) if 0 < horizon <= s_steps else last
            s_prev = _val(s_steps)
            if use_seasonal_anchor:
                anchor = s_anc
            raw_feats.extend([
                (s_anc - last) / scale,
                (last - s_prev) / scale,
                (s_anc - w_mean) / scale,
                1.0 if use_seasonal_anchor else 0.0,
            ])
        elif include_seasonal_slots:
            raw_feats.extend([0.0, 0.0, 0.0, 0.0])
        feat = np.clip(np.asarray(raw_feats, dtype=np.float64), -10.0, 10.0)
        return feat, anchor, scale

    @staticmethod
    def _shared_column_intersection(
        prefix_items: Sequence[Mapping[str, Any]],
        feature_schema: Mapping[str, Any],
        *,
        max_exog: int = 24,
    ) -> tuple[list[str], list[str]]:
        """Compute strictly shared target and exogenous columns across all prefix tasks."""

        if not prefix_items:
            return [], []
        first_spec = dict(prefix_items[0].get("spec") or {})
        first_targets = [str(t) for t in (first_spec.get("targets") or ())]
        target_sets = [
            {str(t) for t in ((it.get("spec") or {}).get("targets") or ()) if str(t) in (it.get("columns") or ())}
            for it in prefix_items
        ]
        shared_targets = [t for t in first_targets if all(t in ts for ts in target_sets)]

        exog_sets: list[set[str]] = []
        for it in prefix_items:
            cols = [str(c) for c in (it.get("columns") or ())]
            t_set = {str(t) for t in ((it.get("spec") or {}).get("targets") or ())}
            exog_sets.append({c for c in cols if c not in t_set})
        common_exog = sorted(set.intersection(*exog_sets)) if exog_sets else []

        requested = feature_schema.get("exog_columns")
        if isinstance(requested, (list, tuple)):
            req_order = [str(c) for c in requested if str(c) in common_exog]
            common_exog = req_order

        if feature_schema.get("univariate_only") is True:
            common_exog = []
        elif len(common_exog) > max_exog:
            common_exog = common_exog[:max_exog]
        return shared_targets, common_exog

    @classmethod
    def _prepare_standalone_train_data(
        cls,
        prefix_items: Sequence[Mapping[str, Any]],
        *,
        is_sequence: bool,
        feature_schema: Mapping[str, Any],
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        """Convert zero-leakage ``calibration_fit_prefix`` items into ``ModelBroker.train_standalone`` payload.

        Uses shared column intersection across heterogeneous multi-task suites instead of silent
        column-count downgrades or 8-lag-only truncation. Returns
        ``(payload_dict, channel_independent, resolved_schema)``.
        """

        for item in prefix_items:
            if item.get("stage") != MAX_STAGE_STANDALONE:
                raise ToolError("internal leakage firewall violation: non-prefix stage detected")

        shared_targets, shared_exog = cls._shared_column_intersection(prefix_items, feature_schema)
        resolved_schema: dict[str, Any] = dict(feature_schema)
        control_blind = bool(feature_schema.get("control_blind", False))
        if control_blind:
            resolved_schema["control_blind"] = True
        univariate_only = feature_schema.get("univariate_only") is True
        explicit_empty_exog = (
            isinstance(feature_schema.get("exog_columns"), (list, tuple))
            and len(feature_schema["exog_columns"]) == 0
        )
        has_any_exog = any(
            any(
                str(c) not in {str(t) for t in ((it.get("spec") or {}).get("targets") or ())}
                for c in (it.get("columns") or ())
            )
            for it in prefix_items
        )
        use_role_exog = (
            not univariate_only
            and not explicit_empty_exog
            and (
                (not shared_exog and has_any_exog)
                or feature_schema.get("role_semantic_exog") is True
            )
        )
        use_role_future = (
            not univariate_only
            and any(
                it.get("fit_future") is not None and bool(it.get("future_columns"))
                for it in prefix_items
            )
        )

        if is_sequence:
            sf_mod = _import_sequence_features_module()
            if sf_mod is not None and callable(getattr(sf_mod, "build_sequence_train_payload", None)):
                try:
                    seq_payload, seq_ci, sf_schema = sf_mod.build_sequence_train_payload(
                        prefix_items,
                        feature_schema=dict(resolved_schema),
                        stage=MAX_STAGE_STANDALONE,
                    )
                except ValueError as exc:
                    raise ToolError(str(exc)) from None
                resolved_schema.update(dict(sf_schema or {}))
                if control_blind:
                    resolved_schema["control_blind"] = True
                return seq_payload, bool(seq_ci), resolved_schema
            raise ToolError("shared sequence_features module is unavailable for sequence standalone training")

        # Tabular standalone trainer: delegate to shared ``ecogym.episodes.models.tabular_features``
        # when available (guarantees exact train/serve parity for ``predict_artifact(digest, history, future, spec)``),
        # with a V2-compatible fallback (per-role future slots, constant-zero/bounds metadata) until merged.
        tf_mod = _import_tabular_features_module()
        if tf_mod is not None and callable(getattr(tf_mod, "build_tabular_train_dataset", None)):
            try:
                x_tf, y_tf, tf_schema = tf_mod.build_tabular_train_dataset(
                    prefix_items, feature_schema=dict(resolved_schema)
                )
            except ValueError as exc:
                raise ToolError(str(exc)) from None
            resolved_schema.update(dict(tf_schema or {}))
            if control_blind:
                resolved_schema["control_blind"] = True
            r_slots = resolved_schema.get("role_future_slots")
            if isinstance(r_slots, Mapping) and "action_future_slots" not in resolved_schema:
                resolved_schema["action_future_slots"] = max(1, int(r_slots.get("action") or 1))
            return {
                "X_train": np.asarray(x_tf, dtype=np.float64),
                "y_train": np.asarray(y_tf, dtype=np.float64),
                "stage": MAX_STAGE_STANDALONE,
                "prefix_tasks": [str(it["task_id"]) for it in prefix_items],
            }, True, resolved_schema

        active_exog = [] if use_role_exog else list(shared_exog)
        exog_med: list[float] = []
        exog_std: list[float] = []
        if active_exog:
            pooled_cols: list[list[np.ndarray]] = [[] for _ in active_exog]
            for it in prefix_items:
                cols = [str(c) for c in (it.get("columns") or ())]
                vals = np.asarray(it["values"], dtype=np.float64)
                if vals.ndim != 2 or vals.shape[0] == 0:
                    continue
                col_idx = {c: i for i, c in enumerate(cols)}
                for ei, ec in enumerate(active_exog):
                    if ec in col_idx:
                        v = vals[:, col_idx[ec]]
                        fin = v[np.isfinite(v)]
                        if fin.size:
                            pooled_cols[ei].append(fin)
            live_exog: list[str] = []
            for ei, ec in enumerate(active_exog):
                if not pooled_cols[ei]:
                    continue
                cat_v = np.concatenate(pooled_cols[ei])
                med_v = float(np.median(cat_v))
                std_v = float(np.std(cat_v))
                if not math.isfinite(std_v) or std_v <= 1e-8:
                    continue
                live_exog.append(ec)
                exog_med.append(med_v)
                exog_std.append(std_v)
            active_exog = live_exog

        # Prefix-only per-target robust scales so flat local windows never explode (y_fut - last)/scale.
        pooled_targets: dict[str, list[np.ndarray]] = {}
        for it in prefix_items:
            cols = [str(c) for c in (it.get("columns") or ())]
            vals = np.asarray(it["values"], dtype=np.float64)
            spec = dict(it.get("spec") or {})
            if vals.ndim != 2 or vals.shape[0] == 0:
                continue
            col_idx = {c: i for i, c in enumerate(cols)}
            for t_name in spec.get("targets") or ():
                if t_name in col_idx:
                    v = vals[:, col_idx[t_name]]
                    fin = v[np.isfinite(v)]
                    if fin.size:
                        pooled_targets.setdefault(str(t_name), []).append(fin)
        target_scales: dict[str, float] = {}
        for t_name, chunks in pooled_targets.items():
            std_t = float(np.std(np.concatenate(chunks)))
            if math.isfinite(std_t) and std_t > 1e-8:
                target_scales[t_name] = std_t
        global_target_scale = float(np.median(list(target_scales.values()))) if target_scales else 0.0
        target_onehot_names = list(shared_targets) if len(shared_targets) > 1 else []
        target_onehot_idx = {t: i for i, t in enumerate(target_onehot_names)}

        # Prefix-only PER-TASK & PER-REGIME season detection (strictly zero-leakage; never leaks S=24 to S=1 tasks!).
        task_season_map: dict[str, int] = {}
        task_seasonal_horizons_map: dict[str, list[int]] = {}
        regime_h_sq_err: dict[int, dict[int, list[tuple[float, float]]]] = {}
        task_h_sq_err_map: dict[str, dict[int, list[tuple[float, float]]]] = {}
        for it in prefix_items:
            tid = str(it.get("task_id") or "")
            spec = dict(it.get("spec") or {})
            raw_s = spec.get("season_steps")
            task_s = (
                int(raw_s)
                if isinstance(raw_s, (int, float)) and not isinstance(raw_s, bool) and int(raw_s) > 1
                else 1
            )
            task_season_map[tid] = task_s
            if task_s <= 1:
                task_seasonal_horizons_map[tid] = []
                continue
            cols = [str(c) for c in (it.get("columns") or ())]
            vals = np.asarray(it["values"], dtype=np.float64)
            if vals.ndim != 2 or vals.shape[0] <= task_s + 2:
                task_seasonal_horizons_map[tid] = []
                continue
            col_idx = {c: i for i, c in enumerate(cols)}
            t_err: dict[int, list[tuple[float, float]]] = {}
            r_err = regime_h_sq_err.setdefault(task_s, {})
            for t_name in spec.get("targets") or ():
                if t_name not in col_idx:
                    continue
                series = vals[:, col_idx[t_name]]
                seg_id_t = it.get("segment_id")
                fin, seg_ids = cls._segment_ids_or_runs(series, seg_id_t)
                t_sc = target_scales.get(str(t_name), global_target_scale)
                inv_sc = 1.0 / max(t_sc, 1e-6)
                for h in (int(x) for x in (spec.get("horizons") or (1,))):
                    if not (0 < h < task_s) or series.shape[0] <= h + task_s:
                        continue
                    t_pairs = t_err.setdefault(h, [])
                    r_pairs = r_err.setdefault(h, [])
                    start_s = max(task_s - h, series.shape[0] - h - 512)
                    for idx in range(start_s, series.shape[0] - h):
                        s_pos = idx + h - task_s
                        if not (fin[idx] and fin[idx + h] and fin[s_pos]):
                            continue
                        if seg_ids[idx] < 0 or seg_ids[idx + h] != seg_ids[idx] or seg_ids[s_pos] != seg_ids[idx]:
                            continue
                        yf = float(series[idx + h])
                        pair_v = (
                            ((float(series[idx]) - yf) * inv_sc) ** 2,
                            ((float(series[s_pos]) - yf) * inv_sc) ** 2,
                        )
                        t_pairs.append(pair_v)
                        r_pairs.append(pair_v)
            task_h_sq_err_map[tid] = t_err

        seasonal_horizons_by_season: dict[str, list[int]] = {}
        for s_val in sorted(set(task_season_map.values())):
            if s_val <= 1:
                seasonal_horizons_by_season["1"] = []
                continue
            sh_list: list[int] = []
            for h, pairs in sorted((regime_h_sq_err.get(s_val) or {}).items()):
                if len(pairs) >= 16:
                    p_mse = sum(p for p, _ in pairs) / len(pairs)
                    s_mse = sum(s for _, s in pairs) / len(pairs)
                    if s_mse < p_mse:
                        sh_list.append(h)
            seasonal_horizons_by_season[str(s_val)] = sh_list

        for tid, task_s in task_season_map.items():
            if task_s <= 1:
                task_seasonal_horizons_map[tid] = []
                continue
            t_err = task_h_sq_err_map.get(tid) or {}
            regime_sh = set(seasonal_horizons_by_season.get(str(task_s), ()))
            chosen_sh: list[int] = []
            for h in sorted(set(t_err) | regime_sh):
                pairs = t_err.get(h) or ()
                if len(pairs) >= 16:
                    p_mse = sum(p for p, _ in pairs) / len(pairs)
                    s_mse = sum(s for _, s in pairs) / len(pairs)
                    if s_mse < p_mse:
                        chosen_sh.append(h)
                elif h in regime_sh:
                    chosen_sh.append(h)
            task_seasonal_horizons_map[tid] = chosen_sh

        distinct_seasons = sorted(set(task_season_map.values()))
        has_any_season = any(s > 1 for s in distinct_seasons)
        single_season = distinct_seasons[0] if len(distinct_seasons) == 1 else None

        exog_med_arr = np.asarray(exog_med, dtype=np.float64)
        exog_std_arr = np.asarray(exog_std, dtype=np.float64)
        tab_prepared: list[tuple[
            str,
            dict[str, Any],
            np.ndarray,
            dict[str, int],
            list[int],
            dict[str, list[tuple[int, float, float]]],
            dict[str, list[tuple[int, int | None, float, float]]],
            np.ndarray | None,
            Any,
        ]] = []
        tab_max_role_cols: dict[str, int] = {b: 0 for b in _ROLE_BUCKETS}
        for it in prefix_items:
            tid = str(it.get("task_id") or "")
            cols = [str(c) for c in (it.get("columns") or ())]
            vals = np.asarray(it["values"], dtype=np.float64)
            spec = dict(it.get("spec") or {})
            if vals.ndim != 2 or vals.shape[0] < 8:
                continue
            col_idx = {c: i for i, c in enumerate(cols)}
            ex_indices = [col_idx[c] for c in active_exog] if active_exog else []
            role_buckets_t: dict[str, list[tuple[int, float, float]]] = {}
            future_buckets_t: dict[str, list[tuple[int, int | None, float, float]]] = {}
            fit_fut_t: np.ndarray | None = None
            if use_role_exog or use_role_future:
                t_set = {str(t) for t in (spec.get("targets") or ())}
                role_buckets_t, past_stats_t = _fit_task_exog_stats(cols, vals, t_set, _task_column_roles(spec))
                if use_role_future:
                    fcols_t = [str(c) for c in (it.get("future_columns") or ())]
                    if it.get("fit_future") is not None and fcols_t:
                        fit_fut_t = np.asarray(it["fit_future"], dtype=np.float64)
                        future_buckets_t = _fit_task_future_stats(
                            fcols_t,
                            fit_fut_t,
                            _task_future_roles(spec),
                            dict(spec.get("future_pairings") or {}),
                            past_stats_t,
                        )
                        if control_blind:
                            future_buckets_t["action"] = []
                        for b in _ROLE_BUCKETS:
                            tab_max_role_cols[b] = max(tab_max_role_cols[b], len(future_buckets_t.get(b) or ()))
            tab_prepared.append((
                tid, spec, vals, col_idx, ex_indices,
                role_buckets_t, future_buckets_t, fit_fut_t, it.get("segment_id"),
            ))
        tab_role_future_slots: dict[str, int] = (
            {
                b: max(1, min(_ROLE_FUTURE_SLOT_CAPS.get(b, 4), tab_max_role_cols[b]))
                for b in _ROLE_BUCKETS
            }
            if use_role_future
            else {b: 1 for b in _ROLE_BUCKETS}
        )
        tab_action_future_slots = tab_role_future_slots["action"]
        x_rows: list[np.ndarray] = []
        y_rows: list[float] = []
        max_samples_per_series = 512
        for tid, spec, vals, col_idx, ex_indices, role_buckets_t, future_buckets_t, fit_fut_t, seg_id_t in tab_prepared:
            task_s = task_season_map.get(tid, 1)
            task_sh_set = set(task_seasonal_horizons_map.get(tid, ()))
            horizons = [int(h) for h in (spec.get("horizons") or (1,))]
            max_h_task = max(horizons) if horizons else 1
            for t_name in spec.get("targets") or ():
                if t_name not in col_idx:
                    continue
                series = vals[:, col_idx[t_name]]
                n = series.shape[0]
                fin, seg_ids = cls._segment_ids_or_runs(series, seg_id_t)
                t_scale = target_scales.get(str(t_name), global_target_scale)
                s_floor = 0.20 * t_scale if t_scale > 0.0 else 0.0
                for h in horizons:
                    if n <= h + 4:
                        continue
                    start = max(2, n - h - max_samples_per_series)
                    use_s_anchor = task_s > 1 and h in task_sh_set
                    for idx in range(start, n - h):
                        # Segment-boundary guard: require finite endpoints within the same valid segment.
                        if not (fin[idx] and fin[idx + h]) or seg_ids[idx] < 0 or seg_ids[idx + h] != seg_ids[idx]:
                            continue
                        y_fut = float(series[idx + h])
                        built = cls._channel_lag_features(
                            series,
                            idx,
                            h,
                            scale_floor=s_floor,
                            season_steps=task_s,
                            max_horizon=max_h_task,
                            use_seasonal_anchor=use_s_anchor,
                            include_seasonal_slots=has_any_season,
                            segment_id=seg_ids,
                        )
                        if built is None:
                            continue
                        feat, anchor, scale = built
                        if target_onehot_names:
                            oh = np.zeros(len(target_onehot_names), dtype=np.float64)
                            if str(t_name) in target_onehot_idx:
                                oh[target_onehot_idx[str(t_name)]] = 1.0
                            feat = np.concatenate([feat, oh], axis=0)
                        if use_role_exog:
                            feat = np.concatenate(
                                [feat, _role_exog_vector(vals, idx, role_buckets_t, segment_id=seg_ids)],
                                axis=0,
                            )
                        elif ex_indices:
                            cur_ex = vals[idx, ex_indices]
                            prev_idx = (
                                (idx - 1)
                                if (idx > 0 and seg_ids[idx] >= 0 and seg_ids[idx - 1] == seg_ids[idx])
                                else idx
                            )
                            prev_ex = vals[prev_idx, ex_indices]
                            cur_imp = np.where(np.isfinite(cur_ex), cur_ex, exog_med_arr)
                            prev_imp = np.where(np.isfinite(prev_ex), prev_ex, cur_imp)
                            ex_z = np.clip((cur_imp - exog_med_arr) / exog_std_arr, -10.0, 10.0)
                            ex_dz = np.clip((cur_imp - prev_imp) / exog_std_arr, -10.0, 10.0)
                            feat = np.concatenate([feat, ex_z, ex_dz], axis=0)
                        if use_role_future:
                            feat = np.concatenate(
                                [
                                    feat,
                                    _role_future_vector(
                                        vals,
                                        idx,
                                        h,
                                        fit_fut_t,
                                        future_buckets_t,
                                        action_slots=tab_action_future_slots,
                                        role_slots=tab_role_future_slots,
                                    ),
                                ],
                                axis=0,
                            )
                        x_rows.append(feat)
                        y_rows.append(max(-5.0, min(5.0, (y_fut - anchor) / scale)))
        if len(y_rows) < 8:
            raise ToolError("insufficient calibration_fit_prefix samples for tabular standalone training")
        x_arr = np.asarray(x_rows, dtype=np.float64)
        y_arr = np.asarray(y_rows, dtype=np.float64)
        trained_targets = sorted({
            str(t) for it in prefix_items for t in ((it.get("spec") or {}).get("targets") or ())
        })
        trained_horizons = sorted({
            int(h) for it in prefix_items for h in ((it.get("spec") or {}).get("horizons") or (1,))
        })
        resolved_schema["tabular_feature_version"] = 2
        resolved_schema["feature_dim"] = int(x_arr.shape[1]) if x_arr.ndim == 2 else 0
        resolved_schema["trained_targets"] = trained_targets
        resolved_schema["trained_horizons"] = trained_horizons
        resolved_schema["shared_exog"] = active_exog
        if target_onehot_names:
            resolved_schema["shared_targets"] = target_onehot_names
        if target_scales:
            resolved_schema["target_scales"] = target_scales
        if global_target_scale > 0.0:
            resolved_schema["global_target_scale"] = global_target_scale
        if has_any_season:
            resolved_schema["has_seasonal_features"] = True
            resolved_schema["season_steps_by_task"] = task_season_map
            resolved_schema["seasonal_horizons_by_task"] = task_seasonal_horizons_map
            resolved_schema["seasonal_horizons_by_season"] = seasonal_horizons_by_season
            if single_season is not None and single_season > 1:
                resolved_schema["season_steps"] = single_season
                resolved_schema["seasonal_horizons"] = seasonal_horizons_by_season.get(str(single_season), [])
            else:
                resolved_schema["per_task_season"] = True
        if use_role_exog:
            resolved_schema["role_semantic_exog"] = True
            resolved_schema["role_buckets"] = list(_ROLE_BUCKETS)
            resolved_schema["column_agnostic"] = True
        elif active_exog:
            resolved_schema["exog_med"] = exog_med
            resolved_schema["exog_std"] = exog_std
        if use_role_future:
            resolved_schema["role_semantic_future"] = True
            resolved_schema["role_buckets"] = list(_ROLE_BUCKETS)
            resolved_schema["action_future_slots"] = tab_action_future_slots
            resolved_schema["role_future_slots"] = dict(tab_role_future_slots)
            resolved_schema["column_agnostic"] = True
        return {
            "X_train": x_arr,
            "y_train": y_arr,
            "stage": MAX_STAGE_STANDALONE,
            "prefix_tasks": [str(it["task_id"]) for it in prefix_items],
        }, True, resolved_schema

    @staticmethod
    def _render_artifact_probe_template(
        template_dir: Path,
        artifact_digest: str,
        kind: str,
        alias: str,
        *,
        is_sequence: bool = False,
        channel_independent: bool = True,
        feature_schema: Mapping[str, Any] | None = None,
    ) -> None:
        template_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema": MODEL_TOOLS_MANIFEST_SCHEMA,
            "artifacts": [{"alias": alias, "digest": artifact_digest, "kind": kind}],
        }
        fs = dict(feature_schema or {})
        shared_targets = [str(c) for c in (fs.get("shared_targets") or ())]
        shared_exog = [str(c) for c in (fs.get("shared_exog") or ())]
        exog_med = [float(v) for v in (fs.get("exog_med") or ())]
        exog_std = [float(v) for v in (fs.get("exog_std") or ())]
        target_scales = {
            str(k): float(v)
            for k, v in (fs.get("target_scales") or {}).items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) > 0.0
        }
        raw_gscale = fs.get("global_target_scale", 0.0)
        global_target_scale = (
            float(raw_gscale)
            if isinstance(raw_gscale, (int, float))
            and not isinstance(raw_gscale, bool)
            and math.isfinite(float(raw_gscale))
            and float(raw_gscale) > 0.0
            else 0.0
        )
        raw_season = fs.get("season_steps", 0)
        season_steps = (
            int(raw_season)
            if isinstance(raw_season, int) and not isinstance(raw_season, bool) and raw_season > 1
            else 0
        )
        seasonal_horizons = sorted({
            int(h) for h in (fs.get("seasonal_horizons") or ())
            if isinstance(h, int) and not isinstance(h, bool) and h > 0
        }) if season_steps > 1 else []
        has_seasonal_features = bool(fs.get("has_seasonal_features") or season_steps > 1)
        seasonal_horizons_by_task = {
            str(k): sorted({
                int(h) for h in (v or ())
                if isinstance(h, int) and not isinstance(h, bool) and h > 0
            })
            for k, v in (fs.get("seasonal_horizons_by_task") or {}).items()
            if isinstance(v, (list, tuple))
        }
        seasonal_horizons_by_season = {
            str(k): sorted({
                int(h) for h in (v or ())
                if isinstance(h, int) and not isinstance(h, bool) and h > 0
            })
            for k, v in (fs.get("seasonal_horizons_by_season") or {}).items()
            if isinstance(v, (list, tuple))
        }
        role_semantic_exog = bool(fs.get("role_semantic_exog", False))
        role_semantic_future = bool(fs.get("role_semantic_future", False))
        control_blind = bool(fs.get("control_blind", False))
        role_buckets = list(fs.get("role_buckets") or _ROLE_BUCKETS)
        raw_tab_ver = fs.get("tabular_feature_version")
        tabular_feature_version = (
            int(raw_tab_ver) if isinstance(raw_tab_ver, int) and not isinstance(raw_tab_ver, bool) else 1
        )
        raw_seq_ver = fs.get("sequence_feature_version")
        sequence_feature_version = (
            int(raw_seq_ver) if isinstance(raw_seq_ver, int) and not isinstance(raw_seq_ver, bool) else 0
        )
        raw_role_slots = fs.get("role_future_slots")
        role_future_slots: dict[str, int] | None = None
        if isinstance(raw_role_slots, Mapping) and raw_role_slots:
            role_future_slots = {
                str(b): max(0, min(_ROLE_FUTURE_SLOT_CAPS.get(str(b), 4), int(raw_role_slots.get(b, 0))))
                for b in role_buckets
            }
        act_cap = _ROLE_FUTURE_SLOT_CAPS.get("action", MAX_ACTION_FUTURE_SLOTS)
        action_future_slots = max(
            1,
            min(
                act_cap,
                int(
                    (role_future_slots or {}).get("action")
                    or fs.get("action_future_slots", 1)
                ),
            ),
        )
        future_tensor_mode = str(fs.get("future_tensor_mode") or "")
        raw_shared_fcols = fs.get("shared_future_columns")
        shared_future_columns = (
            [str(c) for c in raw_shared_fcols]
            if isinstance(raw_shared_fcols, (list, tuple))
            else []
        )
        trained_max_horizon = max(1, int(fs.get("trained_max_horizon", 1)))
        future_columns = [str(c) for c in (fs.get("future_columns") or ())]
        future_specs = [
            {"name": str(c.get("name") or ""), "role": str(c.get("role") or "")}
            for c in (fs.get("future_specs") or ())
            if isinstance(c, Mapping) and c.get("name")
        ]
        if future_tensor_mode == "horizon_3d" and (not future_columns or not future_specs):
            def_cols, def_specs = _role_future_tensor_specs(
                action_slots=action_future_slots, role_buckets=role_buckets
            )
            if not future_columns:
                future_columns = def_cols
            if not future_specs:
                future_specs = def_specs

        role_bucket_fn_src = (
            "_ROLE_TOKEN_SPLIT = re.compile(r'[^a-z0-9]+')\n"
            "_AUDIT_ROLE_TOKENS = frozenset({\n"
            "    'audit', 'strata', 'stratum', 'outcome', 'diagnostic', 'diagnostics',\n"
            "    'meta', 'metadata', 'eval', 'evaluation',\n"
            "})\n"
            "_TARGET_ROLE_TOKENS = frozenset({'target', 'targets', 'response', 'dependent'})\n"
            "_FORECAST_ROLE_TOKENS = frozenset({\n"
            "    'forecast', 'forecasts', 'forecasted', 'prediction', 'predictions', 'predicted', 'outlook', 'nwp',\n"
            "})\n"
            "_ACTION_ROLE_TOKENS = frozenset({\n"
            "    'action', 'actions', 'control', 'controls', 'controller', 'actuator', 'actuators',\n"
            "    'setpoint', 'setpoints', 'intervention', 'interventions', 'treatment', 'treatments',\n"
            "    'command', 'commands', 'policy', 'decision', 'manipulation', 'manipulated', 'vip',\n"
            "})\n"
            "_CALENDAR_ROLE_TOKENS = frozenset({\n"
            "    'calendar', 'time', 'temporal', 'clock', 'cyclical', 'seasonal', 'seasonality', 'date',\n"
            "})\n"
            "_ENVIRONMENT_ROLE_TOKENS = frozenset({\n"
            "    'environment', 'environmental', 'env', 'weather', 'forcing', 'forcings', 'driver', 'drivers',\n"
            "    'exogenous', 'external', 'ambient', 'boundary', 'climate', 'meteo', 'meteorological',\n"
            "    'disturbance', 'input', 'inputs', 'resource', 'resources',\n"
            "})\n"
            "_STATE_ROLE_TOKENS = frozenset({\n"
            "    'state', 'states', 'status', 'stock', 'stocks', 'inventory', 'level', 'levels',\n"
            "    'sensor', 'observation', 'observations', 'internal', 'endogenous',\n"
            "    'population', 'composition', 'static',\n"
            "})\n\n"
            "def _bucket(role):\n"
            "    if role is None:\n"
            "        return 'other'\n"
            "    raw = str(role).strip().lower()\n"
            "    if not raw:\n"
            "        return 'other'\n"
            "    tokens = {tok for tok in _ROLE_TOKEN_SPLIT.split(raw) if tok}\n"
            "    if not tokens:\n"
            "        return 'other'\n"
            "    if tokens & _AUDIT_ROLE_TOKENS:\n"
            "        return 'other'\n"
            "    if tokens & _TARGET_ROLE_TOKENS:\n"
            "        return 'other'\n"
            "    if tokens & _FORECAST_ROLE_TOKENS:\n"
            "        return 'environment'\n"
            "    if tokens & _ACTION_ROLE_TOKENS:\n"
            "        return 'action'\n"
            "    if tokens & _CALENDAR_ROLE_TOKENS:\n"
            "        return 'other'\n"
            "    if tokens & _ENVIRONMENT_ROLE_TOKENS:\n"
            "        return 'environment'\n"
            "    if tokens & _STATE_ROLE_TOKENS:\n"
            "        return 'state'\n"
            "    return 'other'\n\n"
        )
        seg_extract_fn_src = (
            "def _extract_segment_id(history, tail_len=None):\n"
            "    raw = None\n"
            "    attrs = getattr(history, 'attrs', None)\n"
            "    if attrs is not None and hasattr(attrs, 'get'):\n"
            "        raw = attrs.get('segment_id')\n"
            "    if raw is None and hasattr(history, 'columns') and 'segment_id' in history.columns:\n"
            "        raw = history['segment_id'].to_numpy(copy=False)\n"
            "    if raw is None:\n"
            "        return None\n"
            "    arr = np.asarray(raw).ravel()\n"
            "    if arr.shape[0] != len(history):\n"
            "        return None\n"
            "    if np.issubdtype(arr.dtype, np.integer) and not np.issubdtype(arr.dtype, np.bool_):\n"
            "        seg = np.asarray(arr, dtype=np.int64)\n"
            "    elif np.issubdtype(arr.dtype, np.floating):\n"
            "        ok = np.isfinite(arr) & (arr >= -9223372036854774784.0) & (arr <= 9223372036854774784.0)\n"
            "        seg = np.where(ok, arr, -1.0).astype(np.int64)\n"
            "    else:\n"
            "        seg = np.full(arr.shape[0], -1, dtype=np.int64)\n"
            "        for _i, _v in enumerate(arr.tolist()):\n"
            "            if _v is None or isinstance(_v, bool):\n"
            "                continue\n"
            "            try:\n"
            "                if isinstance(_v, int):\n"
            "                    if -9223372036854775808 <= _v <= 9223372036854775807:\n"
            "                        seg[_i] = _v\n"
            "                else:\n"
            "                    _fv = float(_v)\n"
            "                    if np.isfinite(_fv) and -9223372036854774784.0 <= _fv <= 9223372036854774784.0:\n"
            "                        seg[_i] = int(_fv)\n"
            "            except (TypeError, ValueError, OverflowError):\n"
            "                continue\n"
            "    if seg.shape[0] > 0:\n"
            "        runs = np.zeros(seg.shape[0], dtype=np.int64)\n"
            "        if seg.shape[0] >= 2:\n"
            "            runs[1:] = np.cumsum(seg[1:] != seg[:-1], dtype=np.int64)\n"
            "        seg = np.where(seg < 0, -1, runs)\n"
            "    if tail_len is not None:\n"
            "        return seg[-tail_len:] if tail_len > 0 else seg[:0]\n"
            "    return seg\n\n"
        )
        role_fit_helper_src = (
            "    def _fit_role_buckets(self, history, future=None):\n"
            "        t_set = set(self.spec.get('targets') or [])\n"
            "        col_roles = {\n"
            "            str(c.get('name')): str(c.get('role') or '')\n"
            "            for c in (self.spec.get('columns') or [])\n"
            "            if isinstance(c, dict) and c.get('name')\n"
            "        }\n"
            "        for col in history.columns:\n"
            "            if col in t_set:\n"
            "                continue\n"
            "            b_key = _bucket(col_roles.get(col, ''))\n"
            "            arr = history[col].to_numpy(dtype=np.float64, copy=False)\n"
            "            fin = arr[np.isfinite(arr)]\n"
            "            if fin.size == 0:\n"
            "                if b_key == 'action':\n"
            "                    self._past_stats[col] = (0.0, 0.0)\n"
            "                    self._exog_buckets[b_key].append((col, 0.0, 0.0))\n"
            "                continue\n"
            "            med = float(np.median(fin))\n"
            "            sd = float(np.std(fin))\n"
            "            if not math.isfinite(sd) or sd <= 1e-8:\n"
            "                if b_key == 'action':\n"
            "                    self._past_stats[col] = (med, 0.0)\n"
            "                    self._exog_buckets[b_key].append((col, med, 0.0))\n"
            "                continue\n"
            "            self._past_stats[col] = (med, sd)\n"
            "            self._exog_buckets[b_key].append((col, med, sd))\n"
            "        if ROLE_SEMANTIC_FUTURE:\n"
            "            fut_roles = dict(col_roles)\n"
            "            for c in (self.spec.get('known_future_specs') or []):\n"
            "                if isinstance(c, dict) and c.get('name'):\n"
            "                    fut_roles[str(c['name'])] = str(c.get('role') or '')\n"
            "            pairings = dict(self.spec.get('future_pairings') or {})\n"
            "            fcols = list(self.spec.get('known_future_columns') or [])\n"
            "            for fc in fcols:\n"
            "                b_key = _bucket(fut_roles.get(fc, ''))\n"
            "                if CONTROL_BLIND and b_key == 'action':\n"
            "                    continue\n"
            "                pcol = pairings.get(fc, fc)\n"
            "                p_stat = self._past_stats.get(pcol)\n"
            "                if p_stat is not None and math.isfinite(p_stat[1]) and p_stat[1] > 1e-8:\n"
            "                    self._fut_buckets[b_key].append((fc, pcol, p_stat[0], p_stat[1]))\n"
            "                    continue\n"
            "                p_ref = pcol if pcol in history.columns else None\n"
            "                added = False\n"
            "                if isinstance(future, dict) and fc in future:\n"
            "                    fa = np.asarray(future[fc], dtype=np.float64)\n"
            "                    fin = fa[np.isfinite(fa)]\n"
            "                    if fin.size:\n"
            "                        med_f = float(np.median(fin))\n"
            "                        sd_f = float(np.std(fin))\n"
            "                        if math.isfinite(sd_f) and sd_f > 1e-8:\n"
            "                            self._fut_buckets[b_key].append((fc, p_ref, med_f, sd_f))\n"
            "                            added = True\n"
            "                        elif b_key == 'action':\n"
            "                            self._fut_buckets[b_key].append((fc, p_ref, med_f, 0.0))\n"
            "                            added = True\n"
            "                if not added and b_key == 'action':\n"
            "                    med_p = p_stat[0] if p_stat is not None else 0.0\n"
            "                    self._fut_buckets[b_key].append((fc, p_ref, med_p, 0.0))\n\n"
        )

        phys_postprocess_src = (
            "def _parse_target_bounds(spec, t_name):\n"
            "    bounds = spec.get('bounds') if isinstance(spec, dict) else None\n"
            "    if not isinstance(bounds, dict) or t_name not in bounds:\n"
            "        return None, None\n"
            "    ent = bounds.get(t_name)\n"
            "    lo = hi = None\n"
            "    if isinstance(ent, dict):\n"
            "        raw_lo, raw_hi = ent.get('min'), ent.get('max')\n"
            "    elif isinstance(ent, (list, tuple)) and len(ent) >= 2:\n"
            "        raw_lo, raw_hi = ent[0], ent[1]\n"
            "    else:\n"
            "        return None, None\n"
            "    if isinstance(raw_lo, (int, float)) and not isinstance(raw_lo, bool):\n"
            "        if math.isfinite(float(raw_lo)):\n"
            "            lo = float(raw_lo)\n"
            "    if isinstance(raw_hi, (int, float)) and not isinstance(raw_hi, bool):\n"
            "        if math.isfinite(float(raw_hi)):\n"
            "            hi = float(raw_hi)\n"
            "    return lo, hi\n\n"
            "def _is_constant_zero_target_segment(series, seg_ids=None, lower_bound=None, tail_window=8):\n"
            "    n = series.shape[0]\n"
            "    if n == 0:\n"
            "        return False\n"
            "    idx = n - 1\n"
            "    has_seg = seg_ids is not None and len(seg_ids) == n\n"
            "    latest_seg = int(seg_ids[idx]) if has_seg else None\n"
            "    if latest_seg is not None and latest_seg < 0:\n"
            "        return False\n"
            "    while idx >= 0 and not math.isfinite(float(series[idx])):\n"
            "        if latest_seg is not None and int(seg_ids[idx]) != latest_seg:\n"
            "            return False\n"
            "        idx -= 1\n"
            "    if idx < 0 or abs(float(series[idx])) > 1e-12:\n"
            "        return False\n"
            "    nonneg_series = (lower_bound is not None and lower_bound >= -1e-12)\n"
            "    if not nonneg_series:\n"
            "        all_fin = series[np.isfinite(series)]\n"
            "        nonneg_series = bool(all_fin.size > 0 and float(np.min(all_fin)) >= -1e-12)\n"
            "    if not nonneg_series:\n"
            "        return False\n"
            "    seg_start = max(0, idx - max(2, int(tail_window)) + 1)\n"
            "    if has_seg:\n"
            "        for pos in range(idx - 1, seg_start - 1, -1):\n"
            "            if int(seg_ids[pos]) != latest_seg:\n"
            "                seg_start = pos + 1\n"
            "                break\n"
            "    else:\n"
            "        nan_run = 0\n"
            "        for pos in range(idx - 1, seg_start - 1, -1):\n"
            "            if not math.isfinite(float(series[pos])):\n"
            "                nan_run += 1\n"
            "                if nan_run >= 2:\n"
            "                    seg_start = pos + nan_run\n"
            "                    break\n"
            "            else:\n"
            "                nan_run = 0\n"
            "    win = series[seg_start : idx + 1]\n"
            "    fin = win[np.isfinite(win)]\n"
            "    if fin.size == 0:\n"
            "        return False\n"
            "    return float(np.std(fin)) <= 1e-12 and float(np.max(np.abs(fin))) <= 1e-12\n\n"
            "def _apply_physical_postprocess(out, history, spec, seg_ids=None):\n"
            "    cleaned = {}\n"
            "    for t_name, vals in out.items():\n"
            "        lo, hi = _parse_target_bounds(spec, t_name)\n"
            "        zero_seg = False\n"
            "        if hasattr(history, 'columns') and t_name in history.columns:\n"
            "            t_ser = history[t_name].to_numpy(dtype=np.float64, copy=False)\n"
            "            zero_seg = _is_constant_zero_target_segment(t_ser, seg_ids=seg_ids, lower_bound=lo)\n"
            "        row_out = []\n"
            "        for v in vals:\n"
            "            fv = 0.0 if zero_seg else float(v)\n"
            "            if not math.isfinite(fv):\n"
            "                fv = 0.0\n"
            "            if lo is not None and fv < lo:\n"
            "                fv = lo\n"
            "            if hi is not None and fv > hi:\n"
            "                fv = hi\n"
            "            row_out.append(fv)\n"
            "        cleaned[t_name] = row_out\n"
            "    return cleaned\n\n"
        )

        if is_sequence and not channel_independent:
            code = (
                "from __future__ import annotations\n"
                "import math\n"
                "import numpy as np\n"
                "import ecogym_models\n\n"
                f"ARTIFACT_DIGEST = {artifact_digest!r}\n"
                f"SHARED_TARGETS = {shared_targets!r}\n"
                f"SHARED_EXOG = {shared_exog!r}\n"
                f"SHARED_FUTURE_COLUMNS = {shared_future_columns!r}\n"
                f"FUTURE_SPECS = {future_specs!r}\n"
                f"TRAINED_MAX_HORIZON = {trained_max_horizon!r}\n"
                f"SEQUENCE_FEATURE_VERSION = {sequence_feature_version!r}\n\n"
                + seg_extract_fn_src
                + phys_postprocess_src
                + "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self._direct_mode = None\n\n"
                "    def fit(self, history, future=None):\n"
                "        self._direct_mode = None\n"
                "        return None\n\n"
                "    def _shared_fut_matrix(self, future, horizons):\n"
                "        if not SHARED_FUTURE_COLUMNS:\n"
                "            return None\n"
                "        h_out = max(max(horizons) if horizons else 1, TRAINED_MAX_HORIZON)\n"
                "        mat = np.full((h_out, len(SHARED_FUTURE_COLUMNS)), np.nan, dtype=np.float64)\n"
                "        if future is None:\n"
                "            return mat\n"
                "        for fi, fc in enumerate(SHARED_FUTURE_COLUMNS):\n"
                "            farr = None\n"
                "            if hasattr(future, 'columns') and fc in future.columns and len(future) >= 1:\n"
                "                farr = future[fc].to_numpy(dtype=np.float64, copy=False).reshape(-1)\n"
                "            elif isinstance(future, dict) and fc in future and len(future[fc]) >= 1:\n"
                "                farr = np.asarray(future[fc], dtype=np.float64).reshape(-1)\n"
                "            if farr is None or farr.size == 0:\n"
                "                continue\n"
                "            if farr.size < h_out:\n"
                "                tail_pad = np.full(h_out - farr.size, farr[-1], dtype=np.float64)\n"
                "                farr = np.concatenate([farr, tail_pad])\n"
                "            else:\n"
                "                farr = farr[:h_out]\n"
                "            mat[:, fi] = farr\n"
                "        return mat\n\n"
                "    def forecast(self, history, future=None):\n"
                "        seg_arr = _extract_segment_id(history)\n"
                "        targets = list(self.spec.get('targets') or [])\n"
                "        horizons = [int(h) for h in (self.spec.get('horizons') or [1])]\n"
                "        if SEQUENCE_FEATURE_VERSION >= 1 and self._direct_mode is not False:\n"
                "            try:\n"
                "                direct = ecogym_models.predict_artifact(\n"
                "                    ARTIFACT_DIGEST, history, future=future, spec=self.spec\n"
                "                )\n"
                "                if (\n"
                "                    isinstance(direct, dict)\n"
                "                    and targets\n"
                "                    and all(t in direct and len(direct[t]) == len(horizons) for t in targets)\n"
                "                ):\n"
                "                    self._direct_mode = True\n"
                "                    return _apply_physical_postprocess(direct, history, self.spec, seg_ids=seg_arr)\n"
                "                if self._direct_mode is None:\n"
                "                    self._direct_mode = False\n"
                "            except (TypeError, KeyError, ValueError, RuntimeError):\n"
                "                if self._direct_mode is None:\n"
                "                    self._direct_mode = False\n"
                "        fut_mat = self._shared_fut_matrix(future, horizons)\n"
                "        call_spec = (\n"
                "            {\n"
                "                **dict(self.spec),\n"
                "                'known_future_columns': SHARED_FUTURE_COLUMNS,\n"
                "                'known_future_specs': FUTURE_SPECS,\n"
                "            }\n"
                "            if fut_mat is not None\n"
                "            else self.spec\n"
                "        )\n"
                "        if SHARED_TARGETS:\n"
                "            n = len(history)\n"
                "            cols_out = []\n"
                "            for col in [*SHARED_TARGETS, *SHARED_EXOG]:\n"
                "                if col in history.columns:\n"
                "                    cols_out.append(history[col].to_numpy(dtype=np.float64, copy=False))\n"
                "                else:\n"
                "                    cols_out.append(np.full(n, np.nan, dtype=np.float64))\n"
                "            mat = np.column_stack(cols_out)\n"
                "            payload = {'history_tail': mat}\n"
                "            if fut_mat is not None:\n"
                "                payload['future'] = fut_mat\n"
                "            if seg_arr is not None:\n"
                "                payload['segment_id'] = seg_arr\n"
                "            out = ecogym_models.predict_artifact(\n"
                "                ARTIFACT_DIGEST, payload, spec=call_spec\n"
                "            )\n"
                "            return _apply_physical_postprocess(out, history, self.spec, seg_ids=seg_arr)\n"
                "        if seg_arr is not None or fut_mat is not None:\n"
                "            payload = {'history_tail': history}\n"
                "            if fut_mat is not None:\n"
                "                payload['future'] = fut_mat\n"
                "            if seg_arr is not None:\n"
                "                payload['segment_id'] = seg_arr\n"
                "            out = ecogym_models.predict_artifact(\n"
                "                ARTIFACT_DIGEST, payload, spec=call_spec\n"
                "            )\n"
                "            return _apply_physical_postprocess(out, history, self.spec, seg_ids=seg_arr)\n"
                "        out = ecogym_models.predict_artifact(ARTIFACT_DIGEST, history, spec=call_spec)\n"
                "        return _apply_physical_postprocess(out, history, self.spec, seg_ids=seg_arr)\n"
            )
        elif is_sequence:
            code = (
                "from __future__ import annotations\n"
                "import math\n"
                "import re\n"
                "import numpy as np\n"
                "import ecogym_models\n\n"
                f"ARTIFACT_DIGEST = {artifact_digest!r}\n"
                f"SHARED_EXOG = {shared_exog!r}\n"
                f"ROLE_SEMANTIC_EXOG = {role_semantic_exog!r}\n"
                f"ROLE_SEMANTIC_FUTURE = {role_semantic_future!r}\n"
                f"CONTROL_BLIND = {control_blind!r}\n"
                f"ROLE_BUCKETS = {role_buckets!r}\n"
                f"ACTION_FUTURE_SLOTS = {action_future_slots!r}\n"
                f"FUTURE_TENSOR_MODE = {future_tensor_mode!r}\n"
                f"FUTURE_COLUMNS = {future_columns!r}\n"
                f"FUTURE_SPECS = {future_specs!r}\n"
                f"TRAINED_MAX_HORIZON = {trained_max_horizon!r}\n"
                f"SEQUENCE_FEATURE_VERSION = {sequence_feature_version!r}\n\n"
                + role_bucket_fn_src
                + seg_extract_fn_src
                + phys_postprocess_src
                + "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self._fitted = False\n"
                "        self._direct_mode = None\n"
                "        self._exog_buckets = {b: [] for b in ROLE_BUCKETS}\n"
                "        self._past_stats = {}\n"
                "        self._fut_buckets = {b: [] for b in ROLE_BUCKETS}\n"
                "        self._fut_by_ts = {}\n"
                "        self._fut_dim = (ACTION_FUTURE_SLOTS + len(ROLE_BUCKETS) - 1) * 3\n"
                "        self._fut_tensor_dim = (ACTION_FUTURE_SLOTS + len(ROLE_BUCKETS) - 1) * 2\n"
                "        self._fut_buf = np.zeros((0, self._fut_dim), dtype=np.float64)\n"
                "        self._fut_len = 0\n"
                "        self._fut_first_ts = None\n"
                "        self._fut_last_ts = None\n\n"
                "    def _fut_slot_groups(self):\n"
                "        act = list(self._fut_buckets.get('action') or [])\n"
                "        if ACTION_FUTURE_SLOTS == 1:\n"
                "            groups = [act]\n"
                "        elif len(act) <= ACTION_FUTURE_SLOTS:\n"
                "            groups = [(e,) for e in act]\n"
                "            while len(groups) < ACTION_FUTURE_SLOTS:\n"
                "                groups.append(())\n"
                "        else:\n"
                "            groups = [(e,) for e in act[: ACTION_FUTURE_SLOTS - 1]]\n"
                "            groups.append(tuple(act[ACTION_FUTURE_SLOTS - 1 :]))\n"
                "        for b in ROLE_BUCKETS[1:]:\n"
                "            groups.append(self._fut_buckets.get(b) or ())\n"
                "        return groups\n\n"
                "    def _ensure_fut_cap(self, needed):\n"
                "        if needed <= self._fut_buf.shape[0]:\n"
                "            return\n"
                "        new_cap = max(needed, max(64, self._fut_buf.shape[0] * 2))\n"
                "        new_buf = np.zeros((new_cap, self._fut_dim), dtype=np.float64)\n"
                "        if self._fut_len > 0:\n"
                "            new_buf[: self._fut_len] = self._fut_buf[: self._fut_len]\n"
                "        self._fut_buf = new_buf\n\n"
                + role_fit_helper_src
                + "    def _ensure_fit(self, history, future=None):\n"
                "        if self._fitted or not (ROLE_SEMANTIC_EXOG or ROLE_SEMANTIC_FUTURE):\n"
                "            return\n"
                "        self._fitted = True\n"
                "        self._fit_role_buckets(history, future)\n"
                "        if ROLE_SEMANTIC_FUTURE:\n"
                "            if isinstance(future, dict) and len(history) > 0:\n"
                "                idx_vals = list(history.index)\n"
                "                n = len(idx_vals)\n"
                "                row_idx = np.arange(n, dtype=np.int64)\n"
                "                mat = np.zeros((n, self._fut_dim), dtype=np.float64)\n"
                "                for bi, entries in enumerate(self._fut_slot_groups()):\n"
                "                    acc_n = np.zeros(n, dtype=np.float64)\n"
                "                    cnt_n = np.zeros(n, dtype=np.float64)\n"
                "                    acc_m = np.zeros(n, dtype=np.float64)\n"
                "                    cnt_m = np.zeros(n, dtype=np.float64)\n"
                "                    acc_f = np.zeros(n, dtype=np.float64)\n"
                "                    cnt_f = np.zeros(n, dtype=np.float64)\n"
                "                    for fc, pcol, med, sd in entries:\n"
                "                        if fc not in future or not math.isfinite(sd) or sd <= 1e-8:\n"
                "                            continue\n"
                "                        fa = np.asarray(future[fc], dtype=np.float64)\n"
                "                        if fa.ndim != 2 or fa.shape[0] != n or fa.shape[1] < 1:\n"
                "                            continue\n"
                "                        ok_all = np.isfinite(fa)\n"
                "                        cnt_all = ok_all.sum(axis=1)\n"
                "                        has_any = cnt_all > 0\n"
                "                        if not np.any(has_any):\n"
                "                            continue\n"
                "                        if pcol and pcol in history.columns:\n"
                "                            pv = history[pcol].to_numpy(dtype=np.float64, copy=False)\n"
                "                            ref = np.where(np.isfinite(pv), pv, med)\n"
                "                        else:\n"
                "                            ref = np.full(n, med, dtype=np.float64)\n"
                "                        fv0 = fa[:, 0]\n"
                "                        ok0 = np.isfinite(fv0)\n"
                "                        if np.any(ok0):\n"
                "                            dz0 = np.clip((np.where(ok0, fv0, ref) - ref) / sd, -10.0, 10.0)\n"
                "                            acc_n += np.where(ok0, dz0, 0.0)\n"
                "                            cnt_n += ok0.astype(np.float64)\n"
                "                        s_all = np.where(ok_all, fa, 0.0).sum(axis=1)\n"
                "                        fm = np.where(has_any, s_all / np.maximum(cnt_all, 1), ref)\n"
                "                        dzm = np.clip((fm - ref) / sd, -10.0, 10.0)\n"
                "                        acc_m += np.where(has_any, dzm, 0.0)\n"
                "                        cnt_m += has_any.astype(np.float64)\n"
                "                        rev_i = fa.shape[1] - 1 - np.argmax(ok_all[:, ::-1], axis=1)\n"
                "                        ff = np.where(has_any, fa[row_idx, rev_i], ref)\n"
                "                        dzf = np.clip((ff - ref) / sd, -10.0, 10.0)\n"
                "                        acc_f += np.where(has_any, dzf, 0.0)\n"
                "                        cnt_f += has_any.astype(np.float64)\n"
                "                    base = bi * 3\n"
                "                    gn = cnt_n > 0\n"
                "                    if np.any(gn):\n"
                "                        mat[gn, base] = acc_n[gn] / cnt_n[gn]\n"
                "                    gm = cnt_m > 0\n"
                "                    if np.any(gm):\n"
                "                        mat[gm, base + 1] = acc_m[gm] / cnt_m[gm]\n"
                "                    gf = cnt_f > 0\n"
                "                    if np.any(gf):\n"
                "                        mat[gf, base + 2] = acc_f[gf] / cnt_f[gf]\n"
                "                self._fut_buf = mat.copy()\n"
                "                self._fut_len = n\n"
                "                self._fut_first_ts = idx_vals[0]\n"
                "                self._fut_last_ts = idx_vals[-1]\n"
                "                for i, ts in enumerate(idx_vals):\n"
                "                    self._fut_by_ts[ts] = mat[i].copy()\n\n"
                "    def fit(self, history, future=None):\n"
                "        self._fitted = False\n"
                "        self._direct_mode = None\n"
                "        self._exog_buckets = {b: [] for b in ROLE_BUCKETS}\n"
                "        self._past_stats = {}\n"
                "        self._fut_buckets = {b: [] for b in ROLE_BUCKETS}\n"
                "        self._fut_by_ts = {}\n"
                "        self._fut_buf = np.zeros((0, self._fut_dim), dtype=np.float64)\n"
                "        self._fut_len = 0\n"
                "        self._fut_first_ts = None\n"
                "        self._fut_last_ts = None\n"
                "        self._ensure_fit(history, future)\n\n"
                "    def _step_fut_vec(self, history, future):\n"
                "        vec = np.zeros(self._fut_dim, dtype=np.float64)\n"
                "        if future is None:\n"
                "            return vec\n"
                "        n = len(history)\n"
                "        for bi, entries in enumerate(self._fut_slot_groups()):\n"
                "            near_v, mean_v, far_v = [], [], []\n"
                "            for fc, pcol, med, sd in entries:\n"
                "                if not math.isfinite(sd) or sd <= 1e-8:\n"
                "                    continue\n"
                "                farr = None\n"
                "                if hasattr(future, 'columns') and fc in future.columns and len(future) >= 1:\n"
                "                    farr = future[fc].to_numpy(dtype=np.float64, copy=False).reshape(-1)\n"
                "                elif isinstance(future, dict) and fc in future and len(future[fc]) >= 1:\n"
                "                    farr = np.asarray(future[fc], dtype=np.float64).reshape(-1)\n"
                "                if farr is None or farr.size == 0:\n"
                "                    continue\n"
                "                ok = np.isfinite(farr)\n"
                "                if not np.any(ok):\n"
                "                    continue\n"
                "                ref = med\n"
                "                if pcol and pcol in history.columns and n > 0:\n"
                "                    pv = float(history[pcol].iloc[-1])\n"
                "                    if math.isfinite(pv):\n"
                "                        ref = pv\n"
                "                if ok[0]:\n"
                "                    near_v.append(max(-10.0, min(10.0, (float(farr[0]) - ref) / sd)))\n"
                "                fin_vals = farr[ok]\n"
                "                mean_v.append(max(-10.0, min(10.0, (float(np.mean(fin_vals)) - ref) / sd)))\n"
                "                far_v.append(max(-10.0, min(10.0, (float(fin_vals[-1]) - ref) / sd)))\n"
                "            base = bi * 3\n"
                "            if near_v:\n"
                "                vec[base] = float(np.mean(near_v))\n"
                "            if mean_v:\n"
                "                vec[base + 1] = float(np.mean(mean_v))\n"
                "            if far_v:\n"
                "                vec[base + 2] = float(np.mean(far_v))\n"
                "        return vec\n\n"
                "    def _step_fut_matrix(self, history, future, max_h):\n"
                "        h_out = max(1, int(max_h))\n"
                "        mat = np.zeros((h_out, self._fut_tensor_dim), dtype=np.float64)\n"
                "        if future is None:\n"
                "            return mat\n"
                "        n = len(history)\n"
                "        for bi, entries in enumerate(self._fut_slot_groups()):\n"
                "            acc_s = np.zeros(h_out, dtype=np.float64)\n"
                "            cnt_s = np.zeros(h_out, dtype=np.float64)\n"
                "            acc_p = np.zeros(h_out, dtype=np.float64)\n"
                "            cnt_p = np.zeros(h_out, dtype=np.float64)\n"
                "            for fc, pcol, med, sd in entries:\n"
                "                if not math.isfinite(sd) or sd <= 1e-8:\n"
                "                    continue\n"
                "                farr = None\n"
                "                if hasattr(future, 'columns') and fc in future.columns and len(future) >= 1:\n"
                "                    farr = future[fc].to_numpy(dtype=np.float64, copy=False).reshape(-1)\n"
                "                elif isinstance(future, dict) and fc in future and len(future[fc]) >= 1:\n"
                "                    farr = np.asarray(future[fc], dtype=np.float64).reshape(-1)\n"
                "                if farr is None or farr.size == 0:\n"
                "                    continue\n"
                "                if farr.size < h_out:\n"
                "                    tail_pad = np.full(h_out - farr.size, farr[-1], dtype=np.float64)\n"
                "                    farr = np.concatenate([farr, tail_pad])\n"
                "                else:\n"
                "                    farr = farr[:h_out]\n"
                "                ok = np.isfinite(farr)\n"
                "                if not np.any(ok):\n"
                "                    continue\n"
                "                ref = med\n"
                "                if pcol and pcol in history.columns and n > 0:\n"
                "                    pv = float(history[pcol].iloc[-1])\n"
                "                    if math.isfinite(pv):\n"
                "                        ref = pv\n"
                "                step_dz = np.clip((np.where(ok, farr, ref) - ref) / sd, -10.0, 10.0)\n"
                "                acc_s += np.where(ok, step_dz, 0.0)\n"
                "                cnt_s += ok.astype(np.float64)\n"
                "                cum_c = np.cumsum(ok.astype(np.float64))\n"
                "                cum_s = np.cumsum(np.where(ok, farr, 0.0))\n"
                "                has_c = cum_c > 0.0\n"
                "                p_mean = np.where(has_c, cum_s / np.maximum(cum_c, 1.0), ref)\n"
                "                path_dz = np.clip((p_mean - ref) / sd, -10.0, 10.0)\n"
                "                acc_p += np.where(has_c, path_dz, 0.0)\n"
                "                cnt_p += has_c.astype(np.float64)\n"
                "            base = bi * 2\n"
                "            gs = cnt_s > 0.0\n"
                "            if np.any(gs):\n"
                "                mat[gs, base] = acc_s[gs] / cnt_s[gs]\n"
                "            gp = cnt_p > 0.0\n"
                "            if np.any(gp):\n"
                "                mat[gp, base + 1] = acc_p[gp] / cnt_p[gp]\n"
                "        return mat\n\n"
                "    def forecast(self, history, future=None):\n"
                "        targets = list(self.spec.get('targets') or [])\n"
                "        horizons = [int(h) for h in (self.spec.get('horizons') or [1])]\n"
                "        seg_arr = _extract_segment_id(history)\n"
                "        if SEQUENCE_FEATURE_VERSION >= 1 and self._direct_mode is not False:\n"
                "            try:\n"
                "                direct = ecogym_models.predict_artifact(\n"
                "                    ARTIFACT_DIGEST, history, future=future, spec=self.spec\n"
                "                )\n"
                "                if (\n"
                "                    isinstance(direct, dict)\n"
                "                    and targets\n"
                "                    and all(t in direct and len(direct[t]) == len(horizons) for t in targets)\n"
                "                ):\n"
                "                    self._direct_mode = True\n"
                "                    return _apply_physical_postprocess(direct, history, self.spec, seg_ids=seg_arr)\n"
                "                if self._direct_mode is None:\n"
                "                    self._direct_mode = False\n"
                "            except (TypeError, KeyError, ValueError, RuntimeError):\n"
                "                if self._direct_mode is None:\n"
                "                    self._direct_mode = False\n"
                "        self._ensure_fit(history, None)\n"
                "        n = len(history)\n"
                "        extra = []\n"
                "        if ROLE_SEMANTIC_EXOG:\n"
                "            mat = np.zeros((n, len(ROLE_BUCKETS)), dtype=np.float64)\n"
                "            for bi, b in enumerate(ROLE_BUCKETS):\n"
                "                acc = np.zeros(n, dtype=np.float64)\n"
                "                cnt = np.zeros(n, dtype=np.float64)\n"
                "                for col, med, sd in self._exog_buckets[b]:\n"
                "                    if col not in history.columns or not math.isfinite(sd) or sd <= 1e-8:\n"
                "                        continue\n"
                "                    c_arr = history[col].to_numpy(dtype=np.float64, copy=False)\n"
                "                    ok = np.isfinite(c_arr)\n"
                "                    if np.any(ok):\n"
                "                        z = np.clip((np.where(ok, c_arr, med) - med) / sd, -10.0, 10.0)\n"
                "                        acc += np.where(ok, z, 0.0)\n"
                "                        cnt += ok.astype(np.float64)\n"
                "                good = cnt > 0\n"
                "                mat[good, bi] = acc[good] / cnt[good]\n"
                "            extra.append(mat)\n"
                "        elif SHARED_EXOG:\n"
                "            ex_cols = [\n"
                "                history[c].to_numpy(dtype=np.float64, copy=False) if c in history.columns\n"
                "                else np.full(n, np.nan, dtype=np.float64)\n"
                "                for c in SHARED_EXOG\n"
                "            ]\n"
                "            extra.append(np.column_stack(ex_cols))\n"
                "        if ROLE_SEMANTIC_FUTURE:\n"
                "            if n == 0:\n"
                "                fmat = np.zeros((0, self._fut_dim), dtype=np.float64)\n"
                "            else:\n"
                "                idx = history.index\n"
                "                first_ts = idx[0]\n"
                "                last_ts = idx[-1]\n"
                "                cur_f = self._step_fut_vec(history, future)\n"
                "                if (\n"
                "                    self._fut_len == n\n"
                "                    and first_ts == self._fut_first_ts\n"
                "                    and last_ts == self._fut_last_ts\n"
                "                ):\n"
                "                    fmat = self._fut_buf[:n].copy()\n"
                "                    fmat[-1] = cur_f\n"
                "                elif (\n"
                "                    self._fut_len > 0\n"
                "                    and n == self._fut_len + 1\n"
                "                    and first_ts == self._fut_first_ts\n"
                "                    and idx[n - 2] == self._fut_last_ts\n"
                "                ):\n"
                "                    self._ensure_fut_cap(n)\n"
                "                    self._fut_buf[n - 1] = cur_f\n"
                "                    self._fut_len = n\n"
                "                    self._fut_last_ts = last_ts\n"
                "                    self._fut_by_ts[last_ts] = cur_f\n"
                "                    fmat = self._fut_buf[:n]\n"
                "                elif (\n"
                "                    self._fut_len > 0\n"
                "                    and n > self._fut_len + 1\n"
                "                    and first_ts == self._fut_first_ts\n"
                "                    and idx[self._fut_len - 1] == self._fut_last_ts\n"
                "                ):\n"
                "                    self._ensure_fut_cap(n)\n"
                "                    self._fut_buf[self._fut_len : n] = 0.0\n"
                "                    for i in range(self._fut_len, n - 1):\n"
                "                        prev = self._fut_by_ts.get(idx[i])\n"
                "                        if prev is not None:\n"
                "                            self._fut_buf[i] = prev\n"
                "                    self._fut_buf[n - 1] = cur_f\n"
                "                    self._fut_len = n\n"
                "                    self._fut_last_ts = last_ts\n"
                "                    self._fut_by_ts[last_ts] = cur_f\n"
                "                    fmat = self._fut_buf[:n]\n"
                "                else:\n"
                "                    self._fut_buf = np.zeros((n, self._fut_dim), dtype=np.float64)\n"
                "                    for i, ts in enumerate(idx):\n"
                "                        prev = self._fut_by_ts.get(ts)\n"
                "                        if prev is not None:\n"
                "                            self._fut_buf[i] = prev\n"
                "                    self._fut_buf[n - 1] = cur_f\n"
                "                    self._fut_len = n\n"
                "                    self._fut_first_ts = first_ts\n"
                "                    self._fut_last_ts = last_ts\n"
                "                    self._fut_by_ts[last_ts] = cur_f\n"
                "                    fmat = self._fut_buf[:n]\n"
                "            extra.append(fmat)\n"
                "        fut_mat = (\n"
                "            self._step_fut_matrix(\n"
                "                history,\n"
                "                future,\n"
                "                max(max(horizons) if horizons else 1, TRAINED_MAX_HORIZON),\n"
                "            )\n"
                "            if (ROLE_SEMANTIC_FUTURE and FUTURE_TENSOR_MODE == 'horizon_3d')\n"
                "            else None\n"
                "        )\n"
                "        call_spec = {\n"
                "            'targets': ['y'],\n"
                "            'horizons': horizons,\n"
                "            'step': self.spec.get('step', ''),\n"
                "            'season_steps': self.spec.get('season_steps', 1),\n"
                "        }\n"
                "        if fut_mat is not None:\n"
                "            call_spec['known_future_columns'] = FUTURE_COLUMNS\n"
                "            call_spec['known_future_specs'] = FUTURE_SPECS\n"
                "        out = {}\n"
                "        for t_name in targets:\n"
                "            t_arr = history[t_name].to_numpy(dtype=np.float64, copy=False)[:, None]\n"
                "            arr = np.concatenate([t_arr, *extra], axis=1) if extra else t_arr\n"
                "            payload = {'history_tail': arr}\n"
                "            if fut_mat is not None:\n"
                "                payload['future'] = fut_mat\n"
                "            if seg_arr is not None:\n"
                "                payload['segment_id'] = seg_arr\n"
                "            res = ecogym_models.predict_artifact(\n"
                "                ARTIFACT_DIGEST,\n"
                "                payload,\n"
                "                spec=call_spec,\n"
                "            )\n"
                "            out[t_name] = list(res['y'])\n"
                "        return _apply_physical_postprocess(out, history, self.spec, seg_ids=seg_arr)\n"
            )
        else:
            target_onehot = shared_targets if len(shared_targets) > 1 else []
            code = (
                "from __future__ import annotations\n"
                "import math\n"
                "import re\n"
                "import numpy as np\n"
                "import ecogym_models\n\n"
                f"ARTIFACT_DIGEST = {artifact_digest!r}\n"
                f"SHARED_TARGETS = {target_onehot!r}\n"
                f"TARGET_SCALES = {target_scales!r}\n"
                f"GLOBAL_TARGET_SCALE = {global_target_scale!r}\n"
                f"SEASON_STEPS = {season_steps!r}\n"
                f"SEASONAL_HORIZONS = {seasonal_horizons!r}\n"
                f"HAS_SEASONAL_FEATURES = {has_seasonal_features!r}\n"
                f"SEASONAL_HORIZONS_BY_TASK = {seasonal_horizons_by_task!r}\n"
                f"SEASONAL_HORIZONS_BY_SEASON = {seasonal_horizons_by_season!r}\n"
                f"SHARED_EXOG = {shared_exog!r}\n"
                f"EXOG_MED = np.asarray({exog_med!r}, dtype=np.float64)\n"
                f"EXOG_STD = np.asarray({exog_std!r}, dtype=np.float64)\n"
                f"ROLE_SEMANTIC_EXOG = {role_semantic_exog!r}\n"
                f"ROLE_SEMANTIC_FUTURE = {role_semantic_future!r}\n"
                f"CONTROL_BLIND = {control_blind!r}\n"
                f"ROLE_BUCKETS = {role_buckets!r}\n"
                f"ACTION_FUTURE_SLOTS = {action_future_slots!r}\n"
                f"ROLE_FUTURE_SLOTS = {role_future_slots!r}\n"
                f"TABULAR_FEATURE_VERSION = {tabular_feature_version!r}\n\n"
                + role_bucket_fn_src
                + seg_extract_fn_src
                + phys_postprocess_src
                + "def _task_season_cfg(spec):\n"
                "    if not HAS_SEASONAL_FEATURES:\n"
                "        return 1, ()\n"
                "    raw_s = spec.get('season_steps')\n"
                "    if isinstance(raw_s, (int, float)) and not isinstance(raw_s, bool):\n"
                "        task_s = int(raw_s) if int(raw_s) > 1 else 1\n"
                "    else:\n"
                "        task_s = SEASON_STEPS if SEASON_STEPS > 1 else 1\n"
                "    if task_s <= 1:\n"
                "        return 1, ()\n"
                "    tid = str(spec.get('task') or '')\n"
                "    if tid and tid in SEASONAL_HORIZONS_BY_TASK:\n"
                "        return task_s, tuple(SEASONAL_HORIZONS_BY_TASK[tid])\n"
                "    if str(task_s) in SEASONAL_HORIZONS_BY_SEASON:\n"
                "        return task_s, tuple(SEASONAL_HORIZONS_BY_SEASON[str(task_s)])\n"
                "    if task_s == SEASON_STEPS:\n"
                "        return task_s, tuple(SEASONAL_HORIZONS)\n"
                "    return task_s, ()\n\n"
                "def _dynamic_lags(task_s, max_h):\n"
                "    cap = max(4, min(256, task_s if task_s > 1 else max(4, max_h)))\n"
                "    raw = [1, max(2, round(cap ** (1.0 / 3.0))), max(3, round(cap ** (2.0 / 3.0))), cap]\n"
                "    out = []\n"
                "    for v in raw:\n"
                "        if out and v <= out[-1]:\n"
                "            v = out[-1] + 1\n"
                "        out.append(int(v))\n"
                "    return tuple(out)\n\n"
                "def _feat(series, horizon, t_name, task_s, task_sh, max_h=1, seg_ids=None):\n"
                "    idx = series.shape[0] - 1\n"
                "    has_seg = seg_ids is not None and len(seg_ids) == series.shape[0]\n"
                "    latest_seg = int(seg_ids[idx]) if (has_seg and idx >= 0) else None\n"
                "    if latest_seg is not None and latest_seg < 0:\n"
                "        idx = -1\n"
                "    else:\n"
                "        while idx >= 0 and not math.isfinite(float(series[idx])):\n"
                "            if latest_seg is not None and int(seg_ids[idx]) != latest_seg:\n"
                "                idx = -1\n"
                "                break\n"
                "            idx -= 1\n"
                "        if idx >= 0 and latest_seg is not None and int(seg_ids[idx]) != latest_seg:\n"
                "            idx = -1\n"
                "    base_len = 13 if HAS_SEASONAL_FEATURES else 9\n"
                "    if idx < 0:\n"
                "        base_f = np.zeros(base_len + len(SHARED_TARGETS), dtype=np.float64)\n"
                "        if SHARED_TARGETS and t_name in SHARED_TARGETS:\n"
                "            base_f[base_len + SHARED_TARGETS.index(t_name)] = 1.0\n"
                "        return base_f, 0.0, 1.0\n"
                "    last = float(series[idx])\n"
                "    eff_max_h = max(1, int(max_h), int(horizon))\n"
                "    lags = _dynamic_lags(task_s, eff_max_h)\n"
                "    lookback_span = max(lags[-1], task_s, eff_max_h, 8)\n"
                "    scan_floor = max(0, idx - lookback_span)\n"
                "    seg_start = scan_floor\n"
                "    if seg_ids is not None and len(seg_ids) == series.shape[0]:\n"
                "        cur_seg = int(seg_ids[idx])\n"
                "        if cur_seg < 0:\n"
                "            seg_start = idx\n"
                "        else:\n"
                "            for pos in range(idx - 1, scan_floor - 1, -1):\n"
                "                if int(seg_ids[pos]) != cur_seg:\n"
                "                    seg_start = pos + 1\n"
                "                    break\n"
                "    else:\n"
                "        nan_run = 0\n"
                "        for pos in range(idx - 1, scan_floor - 1, -1):\n"
                "            if not math.isfinite(float(series[pos])):\n"
                "                nan_run += 1\n"
                "                if nan_run >= 2:\n"
                "                    seg_start = pos + nan_run\n"
                "                    break\n"
                "            else:\n"
                "                nan_run = 0\n"
                "    win_span = max(lags[-1], 8)\n"
                "    win = series[max(seg_start, max(0, idx - win_span)) : idx + 1]\n"
                "    fin = win[np.isfinite(win)]\n"
                "    w_mean = float(np.mean(fin)) if fin.size else last\n"
                "    w_std = float(np.std(fin)) if fin.size else 1.0\n"
                "    t_scale = float(TARGET_SCALES.get(t_name, GLOBAL_TARGET_SCALE))\n"
                "    s_floor = 0.20 * t_scale if t_scale > 0.0 else 0.0\n"
                "    scale = max(w_std, s_floor, 1e-6)\n"
                "    def _v(off):\n"
                "        pos = idx - off\n"
                "        if pos < seg_start:\n"
                "            return last\n"
                "        v = float(series[pos])\n"
                "        return v if math.isfinite(v) else last\n"
                "    p0, p1, p2, p3 = _v(lags[0]), _v(lags[1]), _v(lags[2]), _v(lags[3])\n"
                "    run_cap = max(8, lookback_span)\n"
                "    run_len = 0\n"
                "    k = idx\n"
                "    while k >= seg_start and run_len < run_cap and math.isfinite(float(series[k])):\n"
                "        run_len += 1\n"
                "        k -= 1\n"
                "    h_scale = float(max(eff_max_h, task_s if task_s > 1 else 1))\n"
                "    raw = [\n"
                "        (last - w_mean) / scale, (last - p0) / scale, (last - p1) / scale,\n"
                "        (last - p2) / scale, (last - p3) / scale, (p0 - p1) / scale,\n"
                "        float(run_len) / float(run_cap), math.log1p(float(horizon)), float(horizon) / h_scale,\n"
                "    ]\n"
                "    anchor = last\n"
                "    if HAS_SEASONAL_FEATURES and task_s > 1:\n"
                "        s_anc = _v(task_s - horizon) if 0 < horizon <= task_s else last\n"
                "        s_prev = _v(task_s)\n"
                "        use_s = horizon in task_sh\n"
                "        if use_s:\n"
                "            anchor = s_anc\n"
                "        raw.extend([\n"
                "            (s_anc - last) / scale, (last - s_prev) / scale,\n"
                "            (s_anc - w_mean) / scale, 1.0 if use_s else 0.0,\n"
                "        ])\n"
                "    elif HAS_SEASONAL_FEATURES:\n"
                "        raw.extend([0.0, 0.0, 0.0, 0.0])\n"
                "    base_f = np.clip(np.asarray(raw, dtype=np.float64), -10.0, 10.0)\n"
                "    if SHARED_TARGETS:\n"
                "        oh = np.zeros(len(SHARED_TARGETS), dtype=np.float64)\n"
                "        if t_name in SHARED_TARGETS:\n"
                "            oh[SHARED_TARGETS.index(t_name)] = 1.0\n"
                "        base_f = np.concatenate([base_f, oh], axis=0)\n"
                "    return base_f, anchor, scale\n\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self._fitted = False\n"
                "        self._direct_mode = None\n"
                "        self._exog_buckets = {b: [] for b in ROLE_BUCKETS}\n"
                "        self._past_stats = {}\n"
                "        self._fut_buckets = {b: [] for b in ROLE_BUCKETS}\n\n"
                + role_fit_helper_src
                + "    def _ensure_fit(self, history, future=None):\n"
                "        if self._fitted or not (ROLE_SEMANTIC_EXOG or ROLE_SEMANTIC_FUTURE):\n"
                "            return\n"
                "        self._fitted = True\n"
                "        self._fit_role_buckets(history, future)\n\n"
                "    def fit(self, history, future=None):\n"
                "        self._fitted = False\n"
                "        self._direct_mode = None\n"
                "        self._exog_buckets = {b: [] for b in ROLE_BUCKETS}\n"
                "        self._past_stats = {}\n"
                "        self._fut_buckets = {b: [] for b in ROLE_BUCKETS}\n"
                "        self._ensure_fit(history, future)\n\n"
                "    def _role_exog_tail(self, history, seg_ids=None):\n"
                "        out = np.zeros(len(ROLE_BUCKETS) * 4, dtype=np.float64)\n"
                "        n = len(history)\n"
                "        if n == 0:\n"
                "            return out\n"
                "        same_prev = n >= 2 and (\n"
                "            seg_ids is None\n"
                "            or len(seg_ids) != n\n"
                "            or (int(seg_ids[-1]) >= 0 and int(seg_ids[-2]) == int(seg_ids[-1]))\n"
                "        )\n"
                "        for bi, b in enumerate(ROLE_BUCKETS):\n"
                "            zs, dzs = [], []\n"
                "            for col, med, sd in self._exog_buckets[b]:\n"
                "                if col not in history.columns or not math.isfinite(sd) or sd <= 1e-8:\n"
                "                    continue\n"
                "                arr = history[col].to_numpy(dtype=np.float64, copy=False)\n"
                "                c0 = float(arr[-1])\n"
                "                if not math.isfinite(c0):\n"
                "                    continue\n"
                "                c1 = float(arr[-2]) if same_prev else c0\n"
                "                zs.append(max(-10.0, min(10.0, (c0 - med) / sd)))\n"
                "                dzs.append(max(-10.0, min(10.0, (c0 - c1) / sd)) if math.isfinite(c1) else 0.0)\n"
                "            if zs:\n"
                "                base = bi * 4\n"
                "                out[base] = float(np.mean(zs))\n"
                "                out[base + 1] = float(np.std(zs)) if len(zs) >= 2 else 0.0\n"
                "                out[base + 2] = float(np.mean(dzs)) if dzs else 0.0\n"
                "                out[base + 3] = float(max(abs(v) for v in dzs)) if dzs else 0.0\n"
                "        return out\n\n"
                "    def _fut_slot_groups(self):\n"
                "        def _split(items, n_slots):\n"
                "            if n_slots <= 0:\n"
                "                return []\n"
                "            items = list(items)\n"
                "            if n_slots == 1:\n"
                "                return [items]\n"
                "            if len(items) <= n_slots:\n"
                "                res = [(e,) for e in items]\n"
                "                while len(res) < n_slots:\n"
                "                    res.append(())\n"
                "                return res\n"
                "            res = [(e,) for e in items[: n_slots - 1]]\n"
                "            res.append(tuple(items[n_slots - 1 :]))\n"
                "            return res\n"
                "        if isinstance(ROLE_FUTURE_SLOTS, dict):\n"
                "            groups = []\n"
                "            for b in ROLE_BUCKETS:\n"
                "                b_slots = max(0, int(ROLE_FUTURE_SLOTS.get(b, 0)))\n"
                "                if b_slots > 0:\n"
                "                    if CONTROL_BLIND and b == 'action':\n"
                "                        entries = []\n"
                "                    else:\n"
                "                        entries = self._fut_buckets.get(b) or []\n"
                "                    groups.extend(_split(entries, b_slots))\n"
                "            return groups\n"
                "        groups = _split(self._fut_buckets.get('action') or [], max(1, int(ACTION_FUTURE_SLOTS)))\n"
                "        for b in ROLE_BUCKETS[1:]:\n"
                "            groups.append(self._fut_buckets.get(b) or ())\n"
                "        return groups\n\n"
                "    def _role_future_tail(self, history, future, h):\n"
                "        groups = self._fut_slot_groups()\n"
                "        out = np.zeros(len(groups) * 3, dtype=np.float64)\n"
                "        if future is None or h < 1:\n"
                "            return out\n"
                "        n = len(history)\n"
                "        for bi, entries in enumerate(groups):\n"
                "            fzs, fdzs, pdzs = [], [], []\n"
                "            for fc, pcol, med, sd in entries:\n"
                "                if not math.isfinite(sd) or sd <= 1e-8:\n"
                "                    continue\n"
                "                col_vals = None\n"
                "                if hasattr(future, 'columns') and fc in future.columns:\n"
                "                    col_vals = future[fc].to_numpy(dtype=np.float64, copy=False)\n"
                "                elif isinstance(future, dict) and fc in future:\n"
                "                    col_vals = np.asarray(future[fc], dtype=np.float64)\n"
                "                if col_vals is None or col_vals.size < h:\n"
                "                    continue\n"
                "                fv = float(col_vals[h - 1])\n"
                "                if not math.isfinite(fv):\n"
                "                    continue\n"
                "                fz = max(-10.0, min(10.0, (fv - med) / sd))\n"
                "                pv = None\n"
                "                if pcol and pcol in history.columns and n > 0:\n"
                "                    raw_pv = float(history[pcol].iloc[-1])\n"
                "                    if math.isfinite(raw_pv):\n"
                "                        pv = raw_pv\n"
                "                if pv is not None:\n"
                "                    fdz = max(-10.0, min(10.0, (fv - pv) / sd))\n"
                "                elif h > 1 and math.isfinite(float(col_vals[0])):\n"
                "                    fdz = max(-10.0, min(10.0, (fv - float(col_vals[0])) / sd))\n"
                "                else:\n"
                "                    fdz = fz\n"
                "                p_sl = col_vals[:h]\n"
                "                fin_p = p_sl[np.isfinite(p_sl)]\n"
                "                p_mean = float(np.mean(fin_p)) if fin_p.size else fv\n"
                "                ref = pv if pv is not None else med\n"
                "                pdz = max(-10.0, min(10.0, (p_mean - ref) / sd))\n"
                "                fzs.append(fz)\n"
                "                fdzs.append(fdz)\n"
                "                pdzs.append(pdz)\n"
                "            if fzs:\n"
                "                base = bi * 3\n"
                "                out[base] = float(np.mean(fzs))\n"
                "                out[base + 1] = float(np.mean(fdzs))\n"
                "                out[base + 2] = float(np.mean(pdzs))\n"
                "        return out\n\n"
                "    def forecast(self, history, future=None):\n"
                "        self._ensure_fit(history, None)\n"
                "        targets = list(self.spec.get('targets') or [])\n"
                "        horizons = [int(h) for h in (self.spec.get('horizons') or [1])]\n"
                "        seg_ids = _extract_segment_id(history)\n"
                "        if TABULAR_FEATURE_VERSION >= 2 and self._direct_mode is not False:\n"
                "            try:\n"
                "                direct = ecogym_models.predict_artifact(\n"
                "                    ARTIFACT_DIGEST, history, future=future, spec=self.spec\n"
                "                )\n"
                "                if (\n"
                "                    isinstance(direct, dict)\n"
                "                    and targets\n"
                "                    and all(t in direct and len(direct[t]) == len(horizons) for t in targets)\n"
                "                ):\n"
                "                    self._direct_mode = True\n"
                "                    return _apply_physical_postprocess(direct, history, self.spec, seg_ids=seg_ids)\n"
                "                if self._direct_mode is None:\n"
                "                    self._direct_mode = False\n"
                "            except (TypeError, KeyError, ValueError, RuntimeError):\n"
                "                if self._direct_mode is None:\n"
                "                    self._direct_mode = False\n"
                "        task_s, task_sh = _task_season_cfg(self.spec)\n"
                "        ex_tail = None\n"
                "        if ROLE_SEMANTIC_EXOG:\n"
                "            ex_tail = self._role_exog_tail(history, seg_ids=seg_ids)\n"
                "        elif SHARED_EXOG:\n"
                "            cur_v, prev_v = [], []\n"
                "            n = len(history)\n"
                "            same_prev = n >= 2 and (\n"
                "                seg_ids is None\n"
                "                or len(seg_ids) != n\n"
                "                or (int(seg_ids[-1]) >= 0 and int(seg_ids[-2]) == int(seg_ids[-1]))\n"
                "            )\n"
                "            for ei, col in enumerate(SHARED_EXOG):\n"
                "                if col in history.columns and n > 0:\n"
                "                    arr_c = history[col].to_numpy(dtype=np.float64, copy=False)\n"
                "                    c0 = float(arr_c[-1])\n"
                "                    c1 = float(arr_c[-2]) if same_prev else c0\n"
                "                else:\n"
                "                    c0 = float(EXOG_MED[ei])\n"
                "                    c1 = c0\n"
                "                c0 = c0 if math.isfinite(c0) else float(EXOG_MED[ei])\n"
                "                c1 = c1 if math.isfinite(c1) else c0\n"
                "                cur_v.append(c0)\n"
                "                prev_v.append(c1)\n"
                "            cur_a = np.asarray(cur_v, dtype=np.float64)\n"
                "            prev_a = np.asarray(prev_v, dtype=np.float64)\n"
                "            ex_z = np.clip((cur_a - EXOG_MED) / EXOG_STD, -10.0, 10.0)\n"
                "            ex_dz = np.clip((cur_a - prev_a) / EXOG_STD, -10.0, 10.0)\n"
                "            ex_tail = np.concatenate([ex_z, ex_dz], axis=0)\n"
                "        fut_by_h = (\n"
                "            {h: self._role_future_tail(history, future, h) for h in horizons}\n"
                "            if ROLE_SEMANTIC_FUTURE\n"
                "            else {}\n"
                "        )\n"
                "        max_h_val = max(horizons) if horizons else 1\n"
                "        rows, meta = [], []\n"
                "        for t_name in targets:\n"
                "            series = history[t_name].to_numpy(dtype=np.float64, copy=False)\n"
                "            for h in horizons:\n"
                "                f, last, scale = _feat(\n"
                "                    series, h, t_name, task_s, task_sh, max_h=max_h_val, seg_ids=seg_ids\n"
                "                )\n"
                "                if ex_tail is not None:\n"
                "                    f = np.concatenate([f, ex_tail], axis=0)\n"
                "                if ROLE_SEMANTIC_FUTURE:\n"
                "                    f = np.concatenate([f, fut_by_h[h]], axis=0)\n"
                "                rows.append(f)\n"
                "                meta.append((t_name, last, scale))\n"
                "        X = np.asarray(rows, dtype=np.float64)\n"
                "        raw_p = ecogym_models.predict_artifact(ARTIFACT_DIGEST, {'X_test': X})\n"
                "        preds = np.asarray(raw_p, dtype=np.float64).ravel()\n"
                "        out = {t_name: [] for t_name in targets}\n"
                "        for i, (t_name, last, scale) in enumerate(meta):\n"
                "            dz = float(preds[i]) if i < preds.size and math.isfinite(float(preds[i])) else 0.0\n"
                "            dz = max(-5.0, min(5.0, dz))\n"
                "            out[t_name].append(last + dz * scale)\n"
                "        return _apply_physical_postprocess(out, history, self.spec, seg_ids=seg_ids)\n"
            )
        (template_dir / "model_tools.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (template_dir / "predictor.py").write_text(code, encoding="utf-8")

    @staticmethod
    def _render_custom_artifact_probe_template(
        template_dir: Path,
        artifact_digest: str,
        kind: str,
        alias: str,
        *,
        context_length: int = 48,
        include_values_alias: bool = True,
        control_blind: bool = False,
    ) -> None:
        """Render generic OOF/probe template for Track-1 ``.onnx`` or Track-2 ``model_def.py`` artifacts."""

        template_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema": MODEL_TOOLS_MANIFEST_SCHEMA,
            "artifacts": [{"alias": alias, "digest": artifact_digest, "kind": kind}],
        }
        ctx_len = max(0, int(context_length))
        eff_cb = bool(control_blind)
        if include_values_alias:
            payload_init = (
                "        _idx = getattr(tail, 'index', None)\n"
                "        _dt_s = None\n"
                "        if _idx is not None:\n"
                "            _dtype = getattr(_idx, 'dtype', None)\n"
                "            _is_dt = (\n"
                "                (isinstance(_dtype, np.dtype) and np.issubdtype(_dtype, np.datetime64))\n"
                "                or (getattr(_dtype, 'kind', None) == 'M')\n"
                "                or ('datetime64' in str(_dtype or ''))\n"
                "            )\n"
                "            if _is_dt:\n"
                "                if getattr(_idx, 'tz', None) is not None and hasattr(_idx, 'tz_convert'):\n"
                "                    _idx = _idx.tz_convert('UTC').tz_localize(None)\n"
                "                if hasattr(_idx, 'to_numpy'):\n"
                "                    _dt_s = _idx.to_numpy(dtype='datetime64[s]').astype(np.int64)\n"
                "                elif hasattr(_idx, 'asi8'):\n"
                "                    _dt_s = np.asarray(_idx.asi8, dtype=np.int64) // 1_000_000_000\n"
                "            elif _dtype is None and hasattr(_idx, 'asi8'):\n"
                "                _dt_s = np.asarray(_idx.asi8, dtype=np.int64) // 1_000_000_000\n"
                "        if _dt_s is not None:\n"
                "            _epoch_s = int(np.datetime64('1899-12-30T00:00', 's').astype(np.int64))\n"
                "            _step_s = _parse_step_seconds(self.spec.get('step') or '1h')\n"
                "            t_arr = (_dt_s - _epoch_s) // _step_s\n"
                "        else:\n"
                "            t_arr = np.arange(len(history) - len(tail), len(history), dtype=np.int64)\n"
                "        payload = {\n"
                "            'history_tail': vals,\n"
                "            'values': vals,\n"
                "            'time': t_arr,\n"
                "            'history_len': np.array([len(history)], dtype=np.int64),\n"
                "        }\n"
            )
        else:
            payload_init = "        payload = {'history_tail': vals}\n"
        code = (
            "from __future__ import annotations\n"
            "import math\n"
            "import re\n"
            "import numpy as np\n"
            "import ecogym_models\n\n"
            f"ARTIFACT_DIGEST = {artifact_digest!r}\n"
            f"CONTEXT_LENGTH = {ctx_len!r}\n"
            f"CONTROL_BLIND = {eff_cb!r}\n\n"
            "_ROLE_TOKEN_SPLIT = re.compile(r'[^a-z0-9]+')\n"
            "_AUDIT_ROLE_TOKENS = frozenset({\n"
            "    'audit', 'strata', 'stratum', 'outcome', 'diagnostic', 'diagnostics',\n"
            "    'meta', 'metadata', 'eval', 'evaluation',\n"
            "})\n"
            "_TARGET_ROLE_TOKENS = frozenset({'target', 'targets', 'response', 'dependent'})\n"
            "_FORECAST_ROLE_TOKENS = frozenset({\n"
            "    'forecast', 'forecasts', 'forecasted', 'prediction', 'predictions', 'predicted', 'outlook', 'nwp',\n"
            "})\n"
            "_ACTION_ROLE_TOKENS = frozenset({\n"
            "    'action', 'actions', 'control', 'controls', 'controller', 'actuator', 'actuators',\n"
            "    'setpoint', 'setpoints', 'intervention', 'interventions', 'treatment', 'treatments',\n"
            "    'command', 'commands', 'policy', 'decision', 'manipulation', 'manipulated', 'vip',\n"
            "})\n\n"
            "def _is_action_role(role):\n"
            "    if role is None:\n"
            "        return False\n"
            "    tokens = {tok for tok in _ROLE_TOKEN_SPLIT.split(str(role).strip().lower()) if tok}\n"
            "    if (\n"
            "        not tokens\n"
            "        or (tokens & _AUDIT_ROLE_TOKENS)\n"
            "        or (tokens & _TARGET_ROLE_TOKENS)\n"
            "        or (tokens & _FORECAST_ROLE_TOKENS)\n"
            "    ):\n"
            "        return False\n"
            "    return bool(tokens & _ACTION_ROLE_TOKENS)\n\n"
            "_STEP_RE = re.compile(r'^\\s*([0-9]+)\\s*([a-zA-Z]+)\\s*$')\n"
            "_STEP_UNITS = {'s': 1, 'sec': 1, 'secs': 1, 'second': 1, 'seconds': 1, "
            "'m': 60, 'min': 60, 'mins': 60, 'minute': 60, 'minutes': 60, "
            "'h': 3600, 'hr': 3600, 'hrs': 3600, 'hour': 3600, 'hours': 3600, "
            "'d': 86400, 'day': 86400, 'days': 86400, "
            "'w': 604800, 'wk': 604800, 'wks': 604800, 'week': 604800, 'weeks': 604800}\n\n"
            "def _parse_step_seconds(step):\n"
            "    m = _STEP_RE.match(str(step or '').strip())\n"
            "    if m:\n"
            "        n_val = int(m.group(1))\n"
            "        u_val = _STEP_UNITS.get(m.group(2).lower())\n"
            "        if n_val > 0 and u_val:\n"
            "            return n_val * u_val\n"
            "    return 3600\n\n"
            "def _last_finite(history, col):\n"
            "    if col in history.columns:\n"
            "        arr = history[col].to_numpy(dtype=np.float64, copy=False)\n"
            "        fin = arr[np.isfinite(arr)]\n"
            "        if fin.size:\n"
            "            return float(fin[-1])\n"
            "    return 0.0\n\n"
            "def _normalize_output(raw, history, targets, horizons):\n"
            "    n_t = len(targets)\n"
            "    n_h = len(horizons)\n"
            "    if isinstance(raw, dict):\n"
            "        out = {}\n"
            "        for t in targets:\n"
            "            fb = _last_finite(history, t)\n"
            "            seq = raw.get(t)\n"
            "            if seq is None:\n"
            "                out[t] = [fb for _ in range(n_h)]\n"
            "            else:\n"
            "                vals = list(seq)\n"
            "                out[t] = [\n"
            "                    float(vals[i]) if i < len(vals) and math.isfinite(float(vals[i])) else fb\n"
            "                    for i in range(n_h)\n"
            "                ]\n"
            "        return out\n"
            "    arr = np.asarray(raw, dtype=np.float64)\n"
            "    if arr.ndim == 3 and arr.shape[0] == 1:\n"
            "        arr = arr[0]\n"
            "    if arr.shape == (n_t, n_h):\n"
            "        mat = arr\n"
            "    elif arr.ndim == 1 and n_t == 1 and arr.size == n_h:\n"
            "        mat = arr.reshape(1, n_h)\n"
            "    elif arr.ndim == 1 and n_h == 1 and arr.size == n_t:\n"
            "        mat = arr.reshape(n_t, 1)\n"
            "    elif arr.size == n_t * n_h:\n"
            "        mat = arr.reshape(n_t, n_h)\n"
            "    else:\n"
            "        raise ValueError(f'incompatible custom artifact output shape {arr.shape} for ({n_t}, {n_h})')\n"
            "    out = {}\n"
            "    for ti, t in enumerate(targets):\n"
            "        fb = _last_finite(history, t)\n"
            "        out[t] = [\n"
            "            float(mat[ti, hi]) if math.isfinite(float(mat[ti, hi])) else fb\n"
            "            for hi in range(n_h)\n"
            "        ]\n"
            "    return out\n\n"
            "class Predictor:\n"
            "    def __init__(self, spec):\n"
            "        self.spec = spec\n\n"
            "    def fit(self, history, future=None):\n"
            "        return None\n\n"
            "    def forecast(self, history, future=None):\n"
            "        targets = list(self.spec.get('targets') or [])\n"
            "        horizons = [int(h) for h in (self.spec.get('horizons') or [])]\n"
            "        tail = history.iloc[-CONTEXT_LENGTH:] if CONTEXT_LENGTH > 0 else history\n"
            "        vals = tail.to_numpy(dtype=np.float64, copy=False)\n"
            + payload_init
            + "        _attrs = getattr(history, 'attrs', None)\n"
            "        _seg_raw = _attrs.get('segment_id') if (_attrs is not None and hasattr(_attrs, 'get')) else None\n"
            "        if _seg_raw is None and hasattr(history, 'columns') and 'segment_id' in history.columns:\n"
            "            _seg_raw = history['segment_id'].to_numpy(copy=False)\n"
            "        if _seg_raw is not None:\n"
            "            _seg_a = np.asarray(_seg_raw).ravel()\n"
            "            if _seg_a.shape[0] == len(history):\n"
            "                if (\n"
            "                    np.issubdtype(_seg_a.dtype, np.integer)\n"
            "                    and not np.issubdtype(_seg_a.dtype, np.bool_)\n"
            "                ):\n"
            "                    _seg_i64 = np.asarray(_seg_a, dtype=np.int64)\n"
            "                elif np.issubdtype(_seg_a.dtype, np.floating):\n"
            "                    _ok = (\n"
            "                        np.isfinite(_seg_a)\n"
            "                        & (_seg_a >= -9223372036854774784.0)\n"
            "                        & (_seg_a <= 9223372036854774784.0)\n"
            "                    )\n"
            "                    _seg_i64 = np.where(_ok, _seg_a, -1.0).astype(np.int64)\n"
            "                else:\n"
            "                    _seg_i64 = np.full(_seg_a.shape[0], -1, dtype=np.int64)\n"
            "                    for _i, _v in enumerate(_seg_a.tolist()):\n"
            "                        if _v is None or isinstance(_v, bool):\n"
            "                            continue\n"
            "                        try:\n"
            "                            if isinstance(_v, int):\n"
            "                                if -9223372036854775808 <= _v <= 9223372036854775807:\n"
            "                                    _seg_i64[_i] = _v\n"
            "                            else:\n"
            "                                _fv = float(_v)\n"
            "                                if (\n"
            "                                    math.isfinite(_fv)\n"
            "                                    and -9223372036854774784.0 <= _fv <= 9223372036854774784.0\n"
            "                                ):\n"
            "                                    _seg_i64[_i] = int(_fv)\n"
            "                        except (TypeError, ValueError, OverflowError):\n"
            "                            continue\n"
            "                payload['segment_id'] = _seg_i64[-len(tail):] if len(tail) > 0 else _seg_i64[:0]\n"
            "        eff_future = future\n"
            "        if future is not None:\n"
            "            _dict_cols = None\n"
            "            if isinstance(future, dict):\n"
            "                _dict_cols = [\n"
            "                    str(_x) for _x in (self.spec.get('known_future_columns') or list(future.keys()))\n"
            "                ]\n"
            "                _col_vecs = {}\n"
            "                _h_len = 0\n"
            "                for _fc in _dict_cols:\n"
            "                    if _fc in future:\n"
            "                        _v = np.asarray(future[_fc], dtype=np.float64).reshape(-1)\n"
            "                        _col_vecs[_fc] = _v\n"
            "                        if _v.shape[0] > _h_len:\n"
            "                            _h_len = int(_v.shape[0])\n"
            "                if _h_len == 0 and horizons:\n"
            "                    _h_len = max(horizons)\n"
            "                fut_arr = np.full((_h_len, len(_dict_cols)), np.nan, dtype=np.float64)\n"
            "                for _ci, _fc in enumerate(_dict_cols):\n"
            "                    if _fc in _col_vecs:\n"
            "                        _v = _col_vecs[_fc]\n"
            "                        _n = min(_h_len, int(_v.shape[0]))\n"
            "                        if _n > 0:\n"
            "                            fut_arr[:_n, _ci] = _v[:_n]\n"
            "            elif hasattr(future, 'to_numpy'):\n"
            "                fut_arr = future.to_numpy(dtype=np.float64, copy=False)\n"
            "            else:\n"
            "                fut_arr = np.asarray(future, dtype=np.float64)\n"
            "            if CONTROL_BLIND:\n"
            "                fut_arr = np.array(fut_arr, dtype=np.float64, copy=True)\n"
            "                _froles = {}\n"
            "                for _c in (self.spec.get('columns') or []):\n"
            "                    if isinstance(_c, dict) and _c.get('name'):\n"
            "                        _froles[str(_c['name'])] = str(_c.get('role') or '')\n"
            "                for _c in (self.spec.get('known_future_specs') or []):\n"
            "                    if isinstance(_c, dict) and _c.get('name'):\n"
            "                        _froles[str(_c['name'])] = str(_c.get('role') or '')\n"
            "                _fcols = (\n"
            "                    [str(_x) for _x in list(future.columns)]\n"
            "                    if hasattr(future, 'columns')\n"
            "                    else (\n"
            "                        list(_dict_cols)\n"
            "                        if _dict_cols is not None\n"
            "                        else [str(_x) for _x in (self.spec.get('known_future_columns') or [])]\n"
            "                    )\n"
            "                )\n"
            "                _act_idx = [\n"
            "                    _ci for _ci, _fc in enumerate(_fcols)\n"
            "                    if _is_action_role(_froles.get(_fc, ''))\n"
            "                ]\n"
            "                if _act_idx and fut_arr.ndim == 2:\n"
            "                    for _ci in _act_idx:\n"
            "                        if _ci < fut_arr.shape[1]:\n"
            "                            fut_arr[:, _ci] = np.where(\n"
            "                                np.isfinite(fut_arr[:, _ci]), 0.0, fut_arr[:, _ci]\n"
            "                            )\n"
            "                    if hasattr(future, 'copy') and hasattr(future, 'columns'):\n"
            "                        eff_future = future.copy()\n"
            "                        for _ci in _act_idx:\n"
            "                            _fc = _fcols[_ci]\n"
            "                            if _fc in eff_future.columns:\n"
            "                                _col_arr = eff_future[_fc].to_numpy(dtype=np.float64, copy=True)\n"
            "                                eff_future[_fc] = np.where(np.isfinite(_col_arr), 0.0, _col_arr)\n"
            "                    elif isinstance(future, dict):\n"
            "                        eff_future = dict(future)\n"
            "                        for _ci in _act_idx:\n"
            "                            _fc = _fcols[_ci]\n"
            "                            if _fc in eff_future:\n"
            "                                _col_arr = np.asarray(eff_future[_fc], dtype=np.float64)\n"
            "                                eff_future[_fc] = np.where(np.isfinite(_col_arr), 0.0, _col_arr)\n"
            "                    else:\n"
            "                        eff_future = fut_arr\n"
            "            payload['future'] = fut_arr\n"
            "        try:\n"
            "            raw = ecogym_models.predict_artifact(\n"
            "                ARTIFACT_DIGEST, payload, future=eff_future, spec=self.spec\n"
            "            )\n"
            "        except TypeError:\n"
            "            raw = ecogym_models.predict_artifact(ARTIFACT_DIGEST, payload, spec=self.spec)\n"
            "        return _normalize_output(raw, history, targets, horizons)\n"
        )
        (template_dir / "model_tools.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (template_dir / "predictor.py").write_text(code, encoding="utf-8")

    def _evaluate_probe_template(
        self,
        template_dir: Path,
        *,
        label: str,
        scope: str,
        cancel_override: Any = None,
        budget_event: threading.Event | None = None,
        task_total_cap: float | None = None,
        budget_seconds: float | None = None,
        run_probes: bool | None = None,
        evaluate_blend_gates: bool = False,
    ) -> dict[str, Any]:
        """Evaluate a temporary probe template on ``calibration_uq`` + ``calibration_pre`` with causal blend."""

        all_benches = self._all_benches()
        active_benches = self._fast_benches() if scope == "fast" else all_benches
        pre_benches = [b for b in active_benches if calibration_pre_stage(b) is not None]
        task_groups = self._task_group_map(active_benches)
        reference = self.incumbent_smoke(active_benches if scope == "fast" else None)
        inc_tpl_dig = self._incumbent_template_digest()
        inc_uq_evals = self._get_cached_evals(LOCAL_STAGE, inc_tpl_dig, active_benches)
        inc_det_scores = [
            sc
            for rep in reference.values()
            if isinstance(rep, Mapping)
            and rep.get("status") == "ok"
            and (sc := finite_float(rep.get("score"))) is not None
        ]
        inc_det_score = float(sum(inc_det_scores) / len(inc_det_scores)) if inc_det_scores else None
        inc_is_naive = inc_det_score is None or inc_det_score <= 0.01
        folder = self.root / "checks" / f"probe-{self._next():03d}-{self._safe_alias(label, 'p')[:24]}"
        eff_run_probes = (
            bool(run_probes)
            if run_probes is not None
            else bool(
                scope == "full"
                and getattr(getattr(self, "suite_gates", None), "require_probes", False)
            )
        )
        try:
            frontier_ref: tuple[str, Harness, str, float] | None = None
            if inc_is_naive and self.archived and not (budget_event is not None and budget_event.is_set()):
                frontier_ref = self._resolve_frontier_blend_reference(
                    active_benches,
                    pre_benches,
                    folder=folder,
                    cancel_override=cancel_override,
                    budget_event=budget_event,
                    task_total_cap=task_total_cap,
                )
            blend_ref_label = (
                frontier_ref[0]
                if frontier_ref is not None
                else str(getattr(self.incumbent, "name", "") or "incumbent")
            )
            blend_ref_tpl_dig = frontier_ref[2] if frontier_ref is not None else inc_tpl_dig
            blend_ref_tpl_dir = (
                frontier_ref[1].root / "template"
                if frontier_ref is not None
                else (self.incumbent.root / "template" if self.incumbent is not None else None)
            )
            blend_ref_uq_evals = (
                self._get_cached_evals(LOCAL_STAGE, blend_ref_tpl_dig, active_benches)
                if frontier_ref is not None
                else inc_uq_evals
            )
            cand_dig = template_digest(template_dir)
            uq_reports = self._judge_template(
                template_dir,
                folder,
                benches=active_benches,
                cancel_override=cancel_override,
                budget_event=budget_event,
                total_seconds_cap=task_total_cap,
                run_probes=eff_run_probes,
            )
            task_steps = {
                b.task.id: str(getattr(getattr(b, "frame", None), "step", "") or "").strip()
                for b in active_benches
            }
            res = self._screen_result(label, uq_reports, reference, task_groups=task_groups, task_steps=task_steps)
            completed_uq = [
                tid
                for tid, rep in uq_reports.items()
                if rep.get("status") == "ok" and float(rep.get("coverage") or 0.0) >= 0.999
            ]
            incomplete_uq = [tid for tid in uq_reports if tid not in completed_uq]
            if incomplete_uq:
                task_diag: dict[str, dict[str, Any]] = {}
                for tid in incomplete_uq:
                    rep = uq_reports.get(tid) or {}
                    raw_errs = rep.get("errors")
                    if isinstance(raw_errs, (list, tuple)):
                        errs_list = list(raw_errs[:3])
                    elif raw_errs:
                        errs_list = [str(raw_errs)]
                    else:
                        errs_list = []
                    task_diag[tid] = {
                        "status": rep.get("status"),
                        "coverage": rep.get("coverage"),
                        "errors": errs_list,
                        "stderr_tail": str(rep.get("stderr") or "")[-600:],
                    }
                res["task_diagnostics"] = task_diag
            timed_out_uq = bool(
                budget_event is not None and budget_event.is_set()
            ) or any(rep.get("status") == "budget_capped" for rep in uq_reports.values())
            if res.get("status") == "ok" and inc_uq_evals:
                cand_uq_evals = self._get_cached_evals(LOCAL_STAGE, cand_dig, active_benches)
                ec = multi_task_error_correlation(cand_uq_evals, inc_uq_evals)
                if ec is not None:
                    res["err_corr"] = round(ec, 4)
            elif completed_uq and inc_uq_evals:
                cand_uq_evals = self._get_cached_evals(LOCAL_STAGE, cand_dig, active_benches, allow_subset=True)
                if cand_uq_evals:
                    ec = multi_task_error_correlation(cand_uq_evals, inc_uq_evals)
                    if ec is not None:
                        res["err_corr"] = round(ec, 4)
            if frontier_ref is not None:
                res["blend_ref_version"] = blend_ref_label
                res["blend_ref_digest"] = frontier_ref[1].digest
                res["blend_ref_score"] = round(frontier_ref[3], 4)
            if frontier_ref is not None and blend_ref_uq_evals:
                cand_uq_for_f = self._get_cached_evals(
                    LOCAL_STAGE, cand_dig, active_benches, allow_subset=(res.get("status") != "ok")
                )
                if cand_uq_for_f:
                    f_ec = multi_task_error_correlation(cand_uq_for_f, blend_ref_uq_evals)
                    if f_ec is not None:
                        res["frontier_err_corr"] = round(f_ec, 4)
            if (
                res.get("status") == "ok"
                and pre_benches
                and not (budget_event is not None and budget_event.is_set())
            ):
                pre_ref = self.incumbent_pre_smoke(pre_benches if scope == "fast" else None)
                pre_reports = self._judge_template_pre(
                    template_dir,
                    folder,
                    benches=pre_benches,
                    cancel_override=cancel_override,
                    budget_event=budget_event,
                    total_seconds_cap=task_total_cap,
                )
                pre_mt_cnt, pre_mt_errs, pre_mt_last = _collect_model_tool_errors(pre_reports)
                if pre_mt_cnt > 0:
                    prev_mt_cnt = int(res.get("model_tool_error_count") or 0)
                    res["model_tool_error_count"] = prev_mt_cnt + pre_mt_cnt
                    merged_mt_errs = list(res.get("model_tool_errors") or [])
                    for err_s in pre_mt_errs:
                        if err_s not in merged_mt_errs and len(merged_mt_errs) < 5:
                            merged_mt_errs.append(err_s)
                    if merged_mt_errs:
                        res["model_tool_errors"] = merged_mt_errs
                    if pre_mt_last:
                        res["last_model_tool_error"] = pre_mt_last
                pre_scores: list[float] = []
                pre_deltas: list[float] = []
                for tid, rep in pre_reports.items():
                    if (
                        rep.get("status") == "ok"
                        and rep.get("coverage", 0) >= 0.999
                        and isinstance(rep.get("score"), float)
                    ):
                        pre_scores.append(float(rep["score"]))
                        ref_sc = (pre_ref.get(tid) or {}).get("score")
                        if isinstance(ref_sc, float):
                            pre_deltas.append(float(rep["score"]) - ref_sc)
                if pre_scores:
                    res["pre_mean"] = round(float(sum(pre_scores) / len(pre_scores)), 4)
                if pre_deltas:
                    pre_gain = float(sum(pre_deltas) / len(pre_deltas))
                    res["pre_gain"] = round(pre_gain, 4)
                    res["pre_worse"] = sum(1 for d in pre_deltas if d < -SCREEN_TIE)
                    if isinstance(res.get("gain"), (int, float)):
                        res["walk_forward_gain"] = round(0.5 * (float(res["gain"]) + pre_gain), 4)
                if not (budget_event is not None and budget_event.is_set()):
                    blend_info = self._compute_causal_blend(
                        cand_dig,
                        active_benches=active_benches,
                        pre_benches=pre_benches,
                        task_groups=task_groups,
                        ref_tpl_digest=blend_ref_tpl_dig,
                    )
                    res.update(blend_info)
                    res["blend_ref_version"] = blend_ref_label
                    if frontier_ref is not None:
                        res["blend_ref_digest"] = frontier_ref[1].digest
                        res["blend_ref_score"] = round(frontier_ref[3], 4)
                        if isinstance(blend_info, Mapping):
                            for bk, fk in (
                                ("blend_w", "frontier_blend_w"),
                                ("blend_pre_gain", "frontier_blend_pre_gain"),
                                ("blend_uq_gain", "frontier_blend_uq_gain"),
                                ("blend_uq_score", "frontier_blend_uq_score"),
                                ("blend_wf_gain", "frontier_blend_wf_gain"),
                            ):
                                if bk in blend_info:
                                    res[fk] = blend_info[bk]
                    raw_bw = blend_info.get("blend_w") if isinstance(blend_info, Mapping) else None
                    bw = finite_float(raw_bw)
                    if evaluate_blend_gates and bw is not None and 0.0 <= bw <= 1.0:
                        cand_uq_evals_b = self._get_cached_evals(LOCAL_STAGE, cand_dig, active_benches)
                        if blend_ref_uq_evals and cand_uq_evals_b:
                            blend_diags_by_task: dict[str, Mapping[str, Any]] = {}
                            masked_blend_diags_by_task: dict[str, Mapping[str, Any]] = {}
                            for b in active_benches:
                                tid_b = b.task.id
                                if tid_b not in blend_ref_uq_evals or tid_b not in cand_uq_evals_b:
                                    continue
                                if not getattr(b.task, "diagnostics", None):
                                    continue
                                with contextlib.suppress(ValueError, RuntimeError):
                                    ref_ev_b = blend_ref_uq_evals[tid_b]
                                    blended_ev = convex_blend_evaluation(
                                        ref_ev_b, cand_uq_evals_b[tid_b], bw
                                    )
                                    dsum_b = evaluate_program_diagnostics(b, blended_ev)
                                    if dsum_b is not None:
                                        blend_diags_by_task[tid_b] = dsum_b
                                    # Also compute masked blend diagnostics (preserving exact 0.0 on constant-zero
                                    # non-negative cells where reference & baseline are 0.0 + target bounds clipping)
                                    stg_b = blended_ev.stage
                                    raw_bp = np.asarray(blended_ev.predicted, dtype=np.float64).copy()
                                    ref_p = np.asarray(ref_ev_b.predicted, dtype=np.float64)
                                    base_p = np.asarray(stg_b.baseline, dtype=np.float64)
                                    t_bounds = {
                                        str(t.name): (
                                            finite_float(getattr(t, "lo", None)),
                                            finite_float(getattr(t, "hi", None)),
                                        )
                                        for t in (getattr(b.task, "targets", ()) or ())
                                    }
                                    for ci_b, cell_b in enumerate(stg_b.cells):
                                        lo_b, hi_b = t_bounds.get(str(cell_b.target), (None, None))
                                        if ci_b < raw_bp.shape[0]:
                                            row_p = raw_bp[ci_b]
                                            if (
                                                lo_b is not None
                                                and lo_b >= -1e-12
                                                and ci_b < ref_p.shape[0]
                                                and ci_b < base_p.shape[0]
                                            ):
                                                zero_mask = (
                                                    np.isfinite(ref_p[ci_b])
                                                    & np.isfinite(base_p[ci_b])
                                                    & (np.abs(ref_p[ci_b]) <= 1e-12)
                                                    & (np.abs(base_p[ci_b]) <= 1e-12)
                                                )
                                                row_p = np.where(zero_mask, 0.0, row_p)
                                            if lo_b is not None:
                                                row_p = np.where(np.isfinite(row_p), np.maximum(row_p, lo_b), row_p)
                                            if hi_b is not None:
                                                row_p = np.where(np.isfinite(row_p), np.minimum(row_p, hi_b), row_p)
                                            raw_bp[ci_b] = row_p
                                    masked_ev = Evaluation(
                                        blended_ev.genome,
                                        stg_b,
                                        raw_bp,
                                        np.zeros(len(stg_b.cells), dtype=np.int64),
                                    )
                                    dsum_m = evaluate_program_diagnostics(b, masked_ev)
                                    if dsum_m is not None:
                                        masked_blend_diags_by_task[tid_b] = dsum_m
                            if blend_diags_by_task:
                                blend_diag_agg = _aggregate_diagnostic_summaries(blend_diags_by_task)
                                if blend_diag_agg is not None:
                                    res["blend_diagnostics"] = blend_diag_agg
                                    b_vr = finite_float(blend_diag_agg.get("max_violation_rate"))
                                    if b_vr is not None:
                                        res["blend_diagnostic_violation_rate"] = round(b_vr, 6)
                                        if frontier_ref is not None:
                                            res["frontier_blend_diagnostic_violation_rate"] = round(b_vr, 6)
                            if masked_blend_diags_by_task:
                                masked_diag_agg = _aggregate_diagnostic_summaries(masked_blend_diags_by_task)
                                if masked_diag_agg is not None:
                                    res["masked_blend_diagnostics"] = masked_diag_agg
                                    mb_vr = finite_float(masked_diag_agg.get("max_violation_rate"))
                                    if mb_vr is not None:
                                        res["masked_blend_diagnostic_violation_rate"] = round(mb_vr, 6)
                                        if frontier_ref is not None:
                                            res["frontier_masked_blend_diagnostic_violation_rate"] = round(mb_vr, 6)
                        if (
                            eff_run_probes
                            and not (budget_event is not None and budget_event.is_set())
                        ):
                            probe_benches_b = [b for b in active_benches if getattr(b.task, "probes", None)]
                            if probe_benches_b:
                                if bw >= 1.0 - 1e-9:
                                    art_probes = res.get("probes")
                                    if isinstance(art_probes, Mapping):
                                        res["blend_probes"] = dict(art_probes)
                                        art_pr = finite_float(art_probes.get("pass_rate"))
                                        if art_pr is not None:
                                            res["blend_probe_pass_rate"] = round(art_pr, 4)
                                            if frontier_ref is not None:
                                                res["frontier_blend_probe_pass_rate"] = round(art_pr, 4)
                                elif (
                                    blend_ref_tpl_dir is not None
                                    and (blend_ref_tpl_dir / "predictor.py").is_file()
                                ):
                                    blend_tpl_dir = folder / "_blend_tpl"
                                    try:
                                        _build_convex_blend_probe_template(
                                            blend_tpl_dir,
                                            blend_ref_tpl_dir,
                                            template_dir,
                                            bw,
                                        )
                                        eff_probe_cancel = (
                                            cancel_override if cancel_override is not None else self._judge_cancel
                                        )
                                        probe_lim = (
                                            Limits(
                                                fit_seconds=self.limits.fit_seconds,
                                                forecast_seconds=self.limits.forecast_seconds,
                                                total_seconds=min(self.limits.total_seconds, float(task_total_cap)),
                                                max_error_share=self.limits.max_error_share,
                                            )
                                            if task_total_cap is not None
                                            else self.limits
                                        )
                                        blend_probe_by_task: dict[str, Mapping[str, Any]] = {}
                                        for b in probe_benches_b:
                                            if budget_event is not None and budget_event.is_set():
                                                break
                                            try:
                                                psum_b = run_program_counterfactual_probes(
                                                    b,
                                                    blend_tpl_dir,
                                                    LOCAL_STAGE,
                                                    self.runtime,
                                                    limits=probe_lim,
                                                    base_evaluation=None,
                                                    sample_size=FAST_SCREEN_PROBE_SAMPLE_SIZE,
                                                    cancel=eff_probe_cancel,
                                                    model_context=(
                                                        self.model_context if self._model_tools_enabled() else None
                                                    ),
                                                )
                                            except Cancelled:
                                                if budget_event is not None and budget_event.is_set():
                                                    break
                                                raise
                                            except Exception as exc:
                                                psum_b = probe_failure_summary(
                                                    b, f"blend_probe_error_{type(exc).__name__}"
                                                )
                                            if psum_b is not None:
                                                blend_probe_by_task[b.task.id] = psum_b
                                        if blend_probe_by_task:
                                            blend_probe_agg = _aggregate_probe_summaries(blend_probe_by_task)
                                            if blend_probe_agg is not None:
                                                res["blend_probes"] = blend_probe_agg
                                                b_pr = finite_float(blend_probe_agg.get("pass_rate"))
                                                if b_pr is not None:
                                                    res["blend_probe_pass_rate"] = round(b_pr, 4)
                                                    if frontier_ref is not None:
                                                        res["frontier_blend_probe_pass_rate"] = round(b_pr, 4)
                                    finally:
                                        shutil.rmtree(blend_tpl_dir, ignore_errors=True)
            if timed_out_uq or (budget_event is not None and budget_event.is_set()):
                if completed_uq and "mean" not in res:
                    task_map = res.get("tasks") or {}
                    ok_vals = [
                        float(task_map[t]["score"])
                        for t in completed_uq
                        if isinstance((task_map.get(t) or {}).get("score"), (int, float))
                    ]
                    ok_deltas = [
                        float(task_map[t]["delta"])
                        for t in completed_uq
                        if isinstance((task_map.get(t) or {}).get("delta"), (int, float))
                    ]
                    if ok_vals:
                        res["mean"] = round(float(sum(ok_vals) / len(ok_vals)), 4)
                    if ok_deltas:
                        res["gain"] = round(float(sum(ok_deltas) / len(ok_deltas)), 4)
                res["status"] = "budget_capped"
                res["budget_capped"] = True
                if budget_seconds is not None:
                    res["probe_budget_seconds"] = round(float(budget_seconds), 1)
                res["tasks_completed"] = completed_uq
                res["tasks_incomplete"] = incomplete_uq
                pretrained_on = bool(
                    self._model_tools_enabled()
                    and getattr(getattr(self.model_context, "config", None), "model_pretrained_enabled", False)
                )
                if label.startswith("pretrained:") and pretrained_on:
                    res["fallback_suggestions"] = [
                        "Switch to chronos3_univar (univariate TSFM with much faster warmup)",
                        "Retry with max_covariates=6 (or context_length=256) to reduce covariate warmup latency",
                        "On short-trajectory/panel tasks, prefer probe_pretrained_model('tabpfn_v2') or 'tabicl_v2'",
                    ]
                    res["note"] = (
                        f"probe 触发会话剩余时间硬上限（完成 {len(completed_uq)}/{len(uq_reports)} 个任务），"
                        "已返回已完成任务的局部结果；建议改用 `chronos3_univar` 或降低 `max_covariates=6` 重试。"
                    )
                else:
                    res["fallback_suggestions"] = [
                        "Reduce artifact forward-pass width/context_length or batch inference calls",
                        "Use eval_scope='fast' during iterative architecture screening",
                    ]
                    res["note"] = (
                        f"样本外评测触发剩余时间上限（完成 {len(completed_uq)}/{len(uq_reports)} 个任务），"
                        "已返回已完成任务的局部结果；建议精简模型推理开销或使用 `eval_scope='fast'`。"
                    )
            res["scope"] = scope
            res["tasks_evaluated"] = [b.task.id for b in active_benches]
            return res
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def _run_custom_trainer_script(
        self,
        *,
        script_rel: str,
        name: str,
        kind: str,
        train_data: Sequence[Mapping[str, Any]],
        train_task_ids: Sequence[str],
        feature_schema: Mapping[str, Any],
        config: Mapping[str, Any],
        timeout: float,
        parent_artifact_digest: str = "",
        optimization_note: str = "",
        control_blind: bool = False,
    ) -> dict[str, Any]:
        """Run a custom workspace training script in a no-network sandbox over ``calibration_fit_prefix`` only."""

        raw = str(script_rel or "").strip()
        if not raw or Path(raw).is_absolute() or ".." in Path(raw).parts or not raw.endswith(".py"):
            raise ToolError("custom trainer script must be a workspace-relative .py path without '..'")
        work_resolved = self.work.resolve()
        candidate_path = (self.work / raw).resolve()
        if not candidate_path.is_relative_to(work_resolved):
            raise ToolError("custom trainer script escapes the workspace directory")
        orig_path = self.work / raw
        if orig_path.is_symlink() or not orig_path.is_file():
            raise ToolError(f"custom trainer script not found: {raw}")

        script_bytes = orig_path.read_bytes()
        code_digest = hashlib.sha256(script_bytes).hexdigest()
        train_dir = Path(tempfile.mkdtemp(prefix=f"ecogym-custom-train-{self._next():03d}-", dir=scratch_root()))
        profile = train_dir.parent / f"{train_dir.name}.sb"
        dry_profile = train_dir.parent / f"{train_dir.name}-dry.sb"
        data_dir = train_dir / "train_data"
        out_dir = train_dir / "output"
        data_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            script_copy = train_dir / "trainer.py"
            script_copy.write_bytes(script_bytes)
            manifest_rows: list[dict[str, Any]] = []
            for idx, item in enumerate(train_data):
                assert item.get("stage") == MAX_STAGE_STANDALONE
                npz_path = data_dir / f"task_{idx:03d}.npz"
                npz_payload: dict[str, np.ndarray] = {
                    "time": np.asarray(item["time"]),
                    "values": np.asarray(item["values"], dtype=np.float64),
                }
                raw_seg = item.get("segment_id")
                has_segment_id = raw_seg is not None
                if has_segment_id:
                    seg_raw_arr = np.asarray(raw_seg)
                    if np.issubdtype(seg_raw_arr.dtype, np.floating):
                        seg_clean = np.where(np.isfinite(seg_raw_arr), seg_raw_arr, -1.0).astype(np.int64)
                    else:
                        seg_clean = np.asarray(seg_raw_arr, dtype=np.int64)
                    npz_payload["segment_id"] = seg_clean
                raw_fcols = [str(c) for c in (item.get("future_columns") or ())]
                raw_fit_future = item.get("fit_future")
                has_future = bool(raw_fit_future is not None and raw_fcols)
                row_meta: dict[str, Any] = {
                    "task_id": str(item["task_id"]),
                    "stage": MAX_STAGE_STANDALONE,
                    "step": item.get("step"),
                    "columns": list(item.get("columns") or ()),
                    "future_columns": raw_fcols if has_future else [],
                    "has_future": has_future,
                    "has_segment_id": has_segment_id,
                    "spec": dict(item.get("spec") or {}),
                    "rows": int(item.get("rows") or 0),
                    "npz": npz_path.name,
                }
                if has_future:
                    ff_arr = np.asarray(raw_fit_future, dtype=np.float64)
                    if control_blind and ff_arr.ndim == 3 and ff_arr.shape[2] == len(raw_fcols):
                        f_roles_tr = _task_future_roles(item.get("spec") or {})
                        act_cols_tr = [
                            ci for ci, fc in enumerate(raw_fcols)
                            if _canonical_role_bucket(f_roles_tr.get(fc)) == "action"
                        ]
                        if act_cols_tr:
                            ff_arr = ff_arr.copy()
                            for ci in act_cols_tr:
                                finite_m = np.isfinite(ff_arr[:, :, ci])
                                ff_arr[:, :, ci] = np.where(finite_m, 0.0, ff_arr[:, :, ci])
                    npz_payload["fit_future"] = ff_arr
                    row_meta["fit_future_shape"] = [int(d) for d in ff_arr.shape]
                np.savez_compressed(npz_path, **npz_payload)
                manifest_rows.append(row_meta)
            (data_dir / "manifest.json").write_text(
                json.dumps({"schema": "ecogym.prefix-data/2", "tasks": manifest_rows}, indent=2) + "\n",
                encoding="utf-8",
            )
            acq_snap = _acquired_resources_snapshot()
            from ..episodes import sandbox as _sandbox_mod

            safe_acq_path = _sandbox_mod._safe_acquired_models_dir(must_exist=False)
            eff_acq_dir = str(safe_acq_path) if safe_acq_path is not None else ""
            acq_models_summary = [dict(m) for m in (acq_snap.get("models") or ()) if isinstance(m, Mapping)]
            acq_packages_summary = [dict(p) for p in (acq_snap.get("packages") or ()) if isinstance(p, Mapping)]
            cfg_path = train_dir / "config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "name": name,
                        "kind": kind,
                        "feature_schema": dict(feature_schema),
                        "config": dict(config),
                        "control_blind": bool(control_blind),
                        "train_tasks": list(train_task_ids),
                        "max_stage": MAX_STAGE_STANDALONE,
                        "acquired_models_dir": eff_acq_dir,
                        "acquired_models": acq_models_summary,
                        "acquired_packages": acq_packages_summary,
                        **({"parent_artifact_digest": parent_artifact_digest} if parent_artifact_digest else {}),
                        **({"optimization_note": optimization_note} if optimization_note else {}),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            py_exe = getattr(self.runtime, "model_python", None) or self.runtime.python
            argv = [
                str(py_exe),
                "-I",
                "-B",
                str(script_copy),
                "--data-dir",
                str(data_dir),
                "--output-dir",
                str(out_dir),
                "--config",
                str(cfg_path),
            ]
            allow_gpu = str(getattr(self.model_context.config, "model_device", "auto")) != "cpu"
            # Prepare env & TMPDIR BEFORE confining so UserIsolationBackend chowns tmp/ too.
            env = custom_trainer_env(train_dir, allow_gpu=allow_gpu)
            env.update({
                "ECOGYM_TRAIN_DATA_DIR": str(data_dir),
                "ECOGYM_TRAIN_OUTPUT_DIR": str(out_dir),
                "ECOGYM_TRAIN_CONFIG": str(cfg_path),
            })
            if eff_acq_dir:
                env.setdefault("ECOGYM_ACQUIRED_MODELS_DIR", eff_acq_dir)
            env.setdefault("HF_HUB_OFFLINE", "1")
            env.setdefault("TRANSFORMERS_OFFLINE", "1")
            env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            env.pop("HF_TOKEN", None)
            env.pop("HUGGING_FACE_HUB_TOKEN", None)
            cmd = confine_custom_trainer(train_dir, self.runtime, profile, argv, allow_gpu=allow_gpu)

            eff_timeout = max(1.0, float(timeout))
            if self._judge_cancel is not None and self.cancel is not None and self._judge_cancel is not self.cancel:
                gov_cancel: Any = _CompositeCancel(self._judge_cancel, self.cancel)
            else:
                gov_cancel = self._judge_cancel or self.cancel
            gov_slot = gpu_governor().slot(cancel=gov_cancel) if allow_gpu else cpu_model_governor().slot(
                cancel=gov_cancel
            )
            try:
                with gov_slot:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(train_dir),
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        start_new_session=True,
                    )
                    stdout_chunks: list[bytes] = []
                    stderr_chunks: list[bytes] = []
                    t_out = threading.Thread(
                        target=drain_stream_bounded, args=(proc.stdout, stdout_chunks, 200_000), daemon=True
                    )
                    t_err = threading.Thread(
                        target=drain_stream_bounded, args=(proc.stderr, stderr_chunks, 200_000), daemon=True
                    )
                    t_out.start()
                    t_err.start()

                    deadline_t = time.monotonic() + eff_timeout
                    cancelled = False
                    timed_out = False
                    while proc.poll() is None:
                        if (self._judge_cancel is not None and self._judge_cancel.is_set()) or (
                            self.cancel is not None and self.cancel.is_set()
                        ):
                            cancelled = True
                            kill_process_tree(proc, timeout=3.0)
                            break
                        rem = deadline_t - time.monotonic()
                        if rem <= 0.0:
                            timed_out = True
                            kill_process_tree(proc, timeout=3.0)
                            break
                        with contextlib.suppress(subprocess.TimeoutExpired):
                            proc.wait(timeout=min(0.2, rem))
                    t_out.join(timeout=1.0)
                    t_err.join(timeout=1.0)
            except SlotCancelled:
                raise Cancelled("custom trainer cancelled") from None
            if cancelled:
                raise Cancelled("custom trainer cancelled")
            if timed_out:
                raise TimeoutError(f"custom trainer timed out after {timeout:.0f}s")
            if proc.returncode != 0:
                stderr_txt = b"".join(stderr_chunks).decode("utf-8", "replace")
                stdout_txt = b"".join(stdout_chunks).decode("utf-8", "replace")
                tail = (stderr_txt or stdout_txt).strip()[-1200:]
                raise ToolError(f"custom trainer exited with code {proc.returncode}: {tail}")

            train_dir_resolved = train_dir.resolve()
            if (
                out_dir.is_symlink()
                or not out_dir.is_dir()
                or not out_dir.resolve().is_relative_to(train_dir_resolved)
            ):
                raise ToolError("custom trainer replaced or escaped output directory (symlinks forbidden)")
            out_dir_resolved = out_dir.resolve()
            out_files = sorted(
                p
                for p in out_dir.iterdir()
                if not p.is_symlink() and p.is_file() and p.resolve().is_relative_to(out_dir_resolved)
            )
            for cand_f in out_files:
                if cand_f.suffix.lower() in FORBIDDEN_WEIGHT_SUFFIXES:
                    raise ToolError(
                        f"custom trainer wrote forbidden pickle/unsafe weight format {cand_f.name!r}; "
                        f"only {sorted(ALLOWED_WEIGHT_SUFFIXES)} are allowed"
                    )
            model_def_path = out_dir / "model_def.py"
            model_def_file: Path | None = None
            if model_def_path.is_symlink() or model_def_path.exists():
                if (
                    model_def_path.is_symlink()
                    or not model_def_path.is_file()
                    or not model_def_path.resolve().is_relative_to(out_dir_resolved)
                ):
                    raise ToolError("custom trainer model_def.py must be a regular file (symlinks forbidden)")
                md_size = model_def_path.lstat().st_size
                if md_size > MAX_TRAINER_SOURCE_BYTES:
                    raise ToolError(f"custom trainer model_def.py exceeds {MAX_TRAINER_SOURCE_BYTES} bytes ({md_size})")
                try:
                    md_src = model_def_path.read_bytes().decode("utf-8")
                    md_tree = ast.parse(md_src, filename="model_def.py")
                except (UnicodeDecodeError, SyntaxError) as exc:
                    raise ToolError(f"custom trainer model_def.py is invalid Python UTF-8 source: {exc}") from None
                has_predict_fn = any(
                    isinstance(node, ast.FunctionDef) and node.name == "predict"
                    for node in md_tree.body
                )
                if not has_predict_fn:
                    raise ToolError(
                        "custom trainer model_def.py must define top-level "
                        "`def predict(weights_path, arrays, manifest, spec)`"
                    )
                model_def_file = model_def_path

            weight_files = [p for p in out_files if p.suffix.lower() in ALLOWED_WEIGHT_SUFFIXES]
            if not weight_files:
                raise ToolError(
                    f"custom trainer produced no safe weights file in output/ "
                    f"(expected one of {sorted(ALLOWED_WEIGHT_SUFFIXES)})"
                )
            has_onnx = any(p.suffix.lower() == ".onnx" for p in weight_files)

            def _primary_weight_rank(p: Path) -> tuple[int, int, str]:
                stem_pri = 0 if p.stem.lower() in ("weights", "model") else 1
                suf = p.suffix.lower()
                if model_def_file is not None:
                    ext_pri = 0 if suf == ".safetensors" else (1 if suf == ".npz" else 2)
                elif has_onnx:
                    ext_pri = 0 if suf == ".onnx" else (1 if suf == ".safetensors" else 2)
                else:
                    ext_pri = 0 if suf == ".safetensors" else 1
                return (stem_pri, ext_pri, p.name)

            weight_file = min(weight_files, key=_primary_weight_rank)
            if model_def_file is not None:
                inference_track = "sandbox_py"
            elif weight_file.suffix.lower() == ".onnx":
                inference_track = "onnx"
            else:
                inference_track = "builtin"

            custom_metrics: dict[str, Any] = {}
            metrics_path = out_dir / "metrics.json"
            if (
                not metrics_path.is_symlink()
                and metrics_path.is_file()
                and metrics_path.resolve().is_relative_to(out_dir_resolved)
            ):
                try:
                    m_size = metrics_path.lstat().st_size
                    if m_size > 512 * 1024:
                        custom_metrics = {"metrics_truncated": True, "metrics_bytes": int(m_size)}
                    else:
                        parsed_m = json.loads(metrics_path.read_text(encoding="utf-8"))
                        if isinstance(parsed_m, dict):
                            custom_metrics = jsonable(parsed_m)
                except (OSError, ValueError):
                    pass

            device_used = _normalize_device_used(
                custom_metrics.get("device_used")
                or custom_metrics.get("device")
                or custom_metrics.get("torch_device")
            )
            if not device_used:
                if not allow_gpu or env.get("CUDA_VISIBLE_DEVICES") == "":
                    device_used = "cpu"
                else:
                    try:
                        from ..episodes.models.catalog import probe_capabilities

                        hw = (probe_capabilities(getattr(self.model_context.config, "model_device", "auto")) or {}).get(
                            "hardware"
                        ) or {}
                        if hw.get("cuda_available") and str(hw.get("effective_device") or "") == "cuda":
                            device_used = "cuda"
                        elif hw.get("mps_available") and str(hw.get("effective_device") or "") == "mps":
                            device_used = "mps"
                        else:
                            device_used = "cpu"
                    except Exception:
                        device_used = "cpu"
            custom_metrics["device_used"] = device_used
            custom_metrics["inference_track"] = inference_track

            contract_dry_run: dict[str, Any] | None = None
            if inference_track == "sandbox_py" and model_def_file is not None and train_data:
                group_by_tid = self._task_group_map(self._all_benches())
                dry_samples: list[Mapping[str, Any]] = []
                seen_schema_sigs: set[tuple[str, tuple[str, ...], int]] = set()
                for it in train_data:
                    if not (
                        isinstance(it, Mapping)
                        and it.get("values") is not None
                        and np.asarray(it["values"]).ndim == 2
                        and np.asarray(it["values"]).shape[0] > 0
                    ):
                        continue
                    it_tid = str(it.get("task_id") or "")
                    it_spec = it.get("spec") if isinstance(it.get("spec"), Mapping) else {}
                    it_grp = group_by_tid.get(it_tid) or base_id(it_tid)
                    it_targets = tuple(str(t) for t in (it_spec.get("targets") or ()))
                    it_ncols = len(it.get("columns") or ()) or int(np.asarray(it["values"]).shape[1])
                    s_sig = (it_grp, it_targets, it_ncols)
                    if s_sig not in seen_schema_sigs:
                        seen_schema_sigs.add(s_sig)
                        dry_samples.append(it)
                if dry_samples:
                    dry_dir = train_dir / "_dry_run"
                    dry_dir.mkdir(parents=True, exist_ok=True)
                    task_specs_dr = [
                        it.get("spec")
                        for it in train_data
                        if isinstance(it, Mapping) and isinstance(it.get("spec"), Mapping)
                    ]
                    def_ctx_dr = _dynamic_context_length(task_specs_dr)
                    raw_ctx_dr = feature_schema.get("context_length", config.get("context_length", def_ctx_dr))
                    ctx_dr = (
                        int(raw_ctx_dr)
                        if isinstance(raw_ctx_dr, int) and not isinstance(raw_ctx_dr, bool) and raw_ctx_dr > 0
                        else def_ctx_dr
                    )
                    dry_cases: list[dict[str, Any]] = []
                    for c_idx, sample_item in enumerate(dry_samples):
                        sample_tid = str(sample_item.get("task_id") or f"task_{c_idx:03d}")
                        sample_spec = dict(sample_item.get("spec") or {})
                        sample_targets = [str(t) for t in (sample_spec.get("targets") or ())]
                        sample_horizons = [int(h) for h in (sample_spec.get("horizons") or (1,))]
                        s_vals = np.asarray(sample_item["values"], dtype=np.float64)
                        sample_cols = [str(c) for c in (sample_item.get("columns") or ())]
                        if not sample_cols:
                            for c_ent in sample_spec.get("columns") or ():
                                if isinstance(c_ent, Mapping) and c_ent.get("name"):
                                    sample_cols.append(str(c_ent["name"]))
                                elif isinstance(c_ent, str) and c_ent:
                                    sample_cols.append(c_ent)
                        tgt_col_idx = [
                            ci for ci, cname in enumerate(sample_cols)
                            if cname in sample_targets and ci < s_vals.shape[1]
                        ]

                        def _has_nonzero_targets(mat: np.ndarray, _tidx: list[int] = tgt_col_idx) -> bool:
                            if mat.ndim != 2 or mat.shape[0] == 0:
                                return False
                            sub = mat[:, _tidx] if _tidx else mat
                            fin = np.isfinite(sub)
                            return bool(np.any(fin) and float(np.max(np.abs(sub[fin]))) > 1e-12)

                        w1_end = int(s_vals.shape[0])
                        w1_start = max(0, w1_end - ctx_dr) if ctx_dr > 0 else 0
                        s_tail = s_vals[w1_start:w1_end]
                        if tgt_col_idx and not _has_nonzero_targets(s_tail):
                            t_sub = s_vals[:, tgt_col_idx]
                            nz_rows = np.flatnonzero(
                                np.any(np.isfinite(t_sub) & (np.abs(t_sub) > 1e-12), axis=1)
                            )
                            if nz_rows.size > 0:
                                w1_end = int(nz_rows[-1]) + 1
                                w1_start = max(0, w1_end - ctx_dr) if ctx_dr > 0 else 0
                                s_tail = s_vals[w1_start:w1_end]
                        s_time = np.asarray(sample_item.get("time", np.arange(s_vals.shape[0])), dtype=np.int64).ravel()
                        s_time_tail = (
                            s_time[w1_start:w1_end]
                            if s_time.shape[0] == s_vals.shape[0]
                            else np.arange(w1_start, w1_end, dtype=np.int64)
                        )
                        dry_npz: dict[str, np.ndarray] = {
                            "history_tail": s_tail,
                            "values": s_tail,
                            "time": s_time_tail,
                            "history_len": np.array([w1_end], dtype=np.int64),
                        }
                        # Build a genuinely distinct second dry-run input window to catch constant / fallback models
                        mid_end = max(1, w1_end // 2)
                        alt_start = max(0, mid_end - s_tail.shape[0])
                        alt_tail = s_vals[alt_start:mid_end].copy()
                        if alt_tail.shape[0] < 2 or (
                            alt_tail.shape == s_tail.shape and bool(np.allclose(alt_tail, s_tail, equal_nan=True))
                        ):
                            alt_tail = s_tail.copy()
                            if alt_tail.ndim == 2:
                                for col_i in range(alt_tail.shape[1]):
                                    col_v = alt_tail[:, col_i]
                                    fin_m = np.isfinite(col_v)
                                    if bool(fin_m.any()):
                                        std_v = float(np.std(col_v[fin_m]))
                                        shift = max(1.0, std_v)
                                        alt_tail[:, col_i] = np.where(fin_m, col_v + shift, col_v)
                            else:
                                fin_m = np.isfinite(alt_tail)
                                alt_tail = np.where(fin_m, alt_tail + 1.0, alt_tail)
                        alt_time_tail = (
                            s_time[alt_start:alt_start + alt_tail.shape[0]]
                            if s_time.shape[0] >= alt_start + alt_tail.shape[0]
                            else np.arange(alt_start, alt_start + alt_tail.shape[0], dtype=np.int64)
                        )
                        dry_npz_alt: dict[str, np.ndarray] = {
                            "history_tail": alt_tail,
                            "values": alt_tail,
                            "time": alt_time_tail,
                            "history_len": np.array([max(1, mid_end)], dtype=np.int64),
                        }
                        raw_seg_dr = sample_item.get("segment_id")
                        if raw_seg_dr is not None:
                            seg_dr = np.asarray(raw_seg_dr).ravel()
                            if seg_dr.shape[0] == s_vals.shape[0]:
                                if np.issubdtype(seg_dr.dtype, np.floating):
                                    seg_dr = np.where(np.isfinite(seg_dr), seg_dr, -1.0).astype(np.int64)
                                else:
                                    seg_dr = np.asarray(seg_dr, dtype=np.int64)
                                dry_npz["segment_id"] = seg_dr[w1_start:w1_end]
                                dry_npz_alt["segment_id"] = seg_dr[alt_start:alt_start + alt_tail.shape[0]]
                        fut_shape_desc = "none"
                        dry_npz_act: dict[str, np.ndarray] | None = None
                        act_mode = ""
                        raw_ff_dr = sample_item.get("fit_future")
                        raw_fcols_dr = [str(c) for c in (sample_item.get("future_columns") or ())]
                        if raw_ff_dr is not None and raw_fcols_dr:
                            ff_dr = np.asarray(raw_ff_dr, dtype=np.float64)
                            if ff_dr.ndim == 3 and ff_dr.shape[0] > 0 and ff_dr.shape[2] == len(raw_fcols_dr):
                                picked_f: np.ndarray | None = None
                                picked_idx = -1
                                first_f_idx = max(0, min(w1_end - 1, ff_dr.shape[0] - 1))
                                for r_i in range(first_f_idx, -1, -1):
                                    if bool(np.isfinite(ff_dr[r_i]).any()):
                                        picked_f = np.where(np.isfinite(ff_dr[r_i]), ff_dr[r_i], 0.0).copy()
                                        picked_idx = r_i
                                        break
                                if picked_f is None:
                                    for r_i in range(ff_dr.shape[0] - 1, first_f_idx, -1):
                                        if bool(np.isfinite(ff_dr[r_i]).any()):
                                            picked_f = np.where(np.isfinite(ff_dr[r_i]), ff_dr[r_i], 0.0).copy()
                                            picked_idx = r_i
                                            break
                                if picked_f is None:
                                    picked_f = np.zeros((ff_dr.shape[1], ff_dr.shape[2]), dtype=np.float64)
                                alt_f: np.ndarray | None = None
                                for r_i in range(max(0, min(mid_end - 1, ff_dr.shape[0] - 1)), -1, -1):
                                    if r_i != picked_idx and bool(np.isfinite(ff_dr[r_i]).any()):
                                        alt_f = np.where(np.isfinite(ff_dr[r_i]), ff_dr[r_i], 0.0).copy()
                                        break
                                if alt_f is None:
                                    alt_f = picked_f.copy()
                                f_roles_dr = _task_future_roles(sample_spec)
                                act_idx_dr = [
                                    ci for ci, fc in enumerate(raw_fcols_dr)
                                    if _canonical_role_bucket(f_roles_dr.get(fc)) == "action"
                                ]
                                picked_f_unmasked = picked_f.copy()
                                if control_blind:
                                    for ci in act_idx_dr:
                                        picked_f[:, ci] = 0.0
                                        alt_f[:, ci] = 0.0
                                dry_npz["future"] = picked_f
                                dry_npz_alt["future"] = alt_f
                                fut_shape_desc = str(tuple(int(d) for d in picked_f.shape))
                                if act_idx_dr:
                                    act_f = picked_f_unmasked.copy()
                                    for ci in act_idx_dr:
                                        col_all = ff_dr[:, :, ci]
                                        fin_vals = col_all[np.isfinite(col_all)]
                                        is_binary = (
                                            fin_vals.size > 0
                                            and bool(
                                                np.all((np.abs(fin_vals) <= 1e-6) | (np.abs(fin_vals - 1.0) <= 1e-6))
                                            )
                                        )
                                        if control_blind:
                                            # Compare masked (all 0.0) vs unmasked perturbed action values.
                                            if is_binary:
                                                act_f[:, ci] = 1.0
                                            else:
                                                std_c = float(np.std(fin_vals)) if fin_vals.size > 1 else 0.0
                                                delta_c = max(1.0, std_c)
                                                cand_v = act_f[:, ci] + delta_c
                                                act_f[:, ci] = np.where(np.abs(cand_v) > 1e-6, cand_v, delta_c)
                                        else:
                                            if is_binary:
                                                act_f[:, ci] = np.where(act_f[:, ci] >= 0.5, 0.0, 1.0)
                                            else:
                                                std_c = float(np.std(fin_vals)) if fin_vals.size > 1 else 0.0
                                                delta_c = max(1.0, std_c)
                                                act_f[:, ci] = act_f[:, ci] + delta_c
                                    dry_npz_act = {**dry_npz, "future": act_f}
                                    act_mode = "conflict" if control_blind else "require_sensitive"
                        p_inp1 = dry_dir / f"inputs_{c_idx:02d}.npz"
                        p_inp2 = dry_dir / f"inputs_alt_{c_idx:02d}.npz"
                        p_spec = dry_dir / f"spec_{c_idx:02d}.json"
                        np.savez(p_inp1, **dry_npz)
                        np.savez(p_inp2, **dry_npz_alt)
                        p_spec.write_text(json.dumps(sample_spec), encoding="utf-8")
                        p_act_str = ""
                        if dry_npz_act is not None:
                            p_act = dry_dir / f"inputs_act_{c_idx:02d}.npz"
                            np.savez(p_act, **dry_npz_act)
                            p_act_str = str(p_act)
                        dry_cases.append({
                            "task_id": sample_tid,
                            "targets": sample_targets,
                            "horizons": sample_horizons,
                            "history_shape": [int(d) for d in s_tail.shape],
                            "future_shape": fut_shape_desc,
                            "inputs": str(p_inp1),
                            "inputs_alt": str(p_inp2),
                            "inputs_act": p_act_str,
                            "act_mode": act_mode,
                            "win1_has_nonzero_target": _has_nonzero_targets(s_tail),
                            "win2_has_nonzero_target": _has_nonzero_targets(alt_tail),
                            "spec": str(p_spec),
                        })
                    dry_cases_path = dry_dir / "cases.json"
                    dry_cases_path.write_text(json.dumps(dry_cases), encoding="utf-8")
                    dry_manifest_path = dry_dir / "manifest.json"
                    dry_manifest_path.write_text(
                        json.dumps(
                            {
                                "name": name,
                                "kind": kind,
                                "trainer": f"custom:{raw}",
                                "weights_file": weight_file.name,
                                "model_def_file": "model_def.py",
                                "inference_track": "sandbox_py",
                                "config": dict(config),
                                "feature_schema": dict(feature_schema),
                                "train_tasks": list(train_task_ids),
                                "max_stage": MAX_STAGE_STANDALONE,
                                "metrics": dict(custom_metrics),
                            }
                        ),
                        encoding="utf-8",
                    )
                    verdict_path = dry_dir / "verdict.json"
                    dry_runner = dry_dir / "dry_run.py"
                    dry_runner.write_text(
                        "import importlib.util, json, math, sys, traceback\n"
                        "from pathlib import Path\n"
                        "import numpy as np\n"
                        "md_path, w_path, cases_path, mf_path, out_path = [Path(a) for a in sys.argv[1:6]]\n"
                        "cases = json.loads(cases_path.read_text(encoding='utf-8'))\n"
                        "manifest_d = json.loads(mf_path.read_text(encoding='utf-8'))\n"
                        "def _load_npz(p):\n"
                        "    with np.load(p, allow_pickle=False) as z:\n"
                        "        return {k: z[k] for k in z.files}\n"
                        "def _fail(kind, detail, tb='', case_d=None):\n"
                        "    payload = {'ok': False, 'kind': kind, 'detail': detail, 'traceback': tb}\n"
                        "    if case_d is not None:\n"
                        "        payload['task_id'] = case_d.get('task_id')\n"
                        "        meta_keys = ('task_id', 'targets', 'horizons', 'history_shape', 'future_shape')\n"
                        "        payload['case_meta'] = {k: case_d.get(k) for k in meta_keys}\n"
                        "    out_path.write_text(json.dumps(payload), encoding='utf-8')\n"
                        "    sys.exit(1)\n"
                        "def _validate(raw, targets, horizons, case_d):\n"
                        "    n_t, n_h = len(targets), len(horizons)\n"
                        "    if isinstance(raw, dict):\n"
                        "        missing = [t for t in targets if t not in raw]\n"
                        "        if missing:\n"
                        "            rkeys = sorted(map(str, raw.keys()))\n"
                        "            msg = f'missing target keys {missing}; returned keys={rkeys}'\n"
                        "            _fail('missing_targets', msg, case_d=case_d)\n"
                        "        chunks = []\n"
                        "        for t in targets:\n"
                        "            try:\n"
                        "                vals = np.asarray(list(raw[t]), dtype=np.float64).ravel()\n"
                        "            except Exception as exc:\n"
                        "                msg = f'target {t!r} output not convertible to float sequence: {exc}'\n"
                        "                _fail('invalid_target_value', msg, case_d=case_d)\n"
                        "            if vals.size != n_h:\n"
                        "                msg = f'target {t!r} len {vals.size}, expected {n_h} for {horizons}'\n"
                        "                _fail('shape_mismatch', msg, case_d=case_d)\n"
                        "            bad_idx = [\n"
                        "                i for i, v in enumerate(vals.tolist()) if not math.isfinite(float(v))\n"
                        "            ]\n"
                        "            if bad_idx:\n"
                        "                msg = (\n"
                        "                    f'target {t!r} produced {len(bad_idx)} NaN/Inf value(s) '\n"
                        "                    f'at horizon indices {bad_idx}: {vals.tolist()}'\n"
                        "                )\n"
                        "                _fail('non_finite_output', msg, case_d=case_d)\n"
                        "            chunks.append(vals)\n"
                        "        vec = np.concatenate(chunks) if chunks else np.zeros((0,), dtype=np.float64)\n"
                        "        return 'dict', vec, None\n"
                        "    try:\n"
                        "        arr = np.asarray(raw, dtype=np.float64)\n"
                        "    except Exception as exc:\n"
                        "        msg = f'predict() returned unsupported type {type(raw).__name__}: {exc}'\n"
                        "        _fail('invalid_output_type', msg, case_d=case_d)\n"
                        "    if arr.ndim == 3 and arr.shape[0] == 1:\n"
                        "        arr = arr[0]\n"
                        "    shape_ok = (\n"
                        "        arr.shape == (n_t, n_h)\n"
                        "        or (arr.ndim == 1 and n_t == 1 and arr.size == n_h)\n"
                        "        or (arr.ndim == 1 and n_h == 1 and arr.size == n_t)\n"
                        "        or (arr.size == n_t * n_h)\n"
                        "    )\n"
                        "    if not shape_ok:\n"
                        "        sh = tuple(int(d) for d in arr.shape)\n"
                        "        msg = (\n"
                        "            f'incompatible ndarray output shape {sh}, '\n"
                        "            f'expected ({n_t}, {n_h}) for targets={targets} horizons={horizons}'\n"
                        "        )\n"
                        "        _fail('shape_mismatch', msg, case_d=case_d)\n"
                        "    non_fin = int(np.size(arr) - np.count_nonzero(np.isfinite(arr)))\n"
                        "    if non_fin > 0:\n"
                        "        sh = tuple(int(d) for d in arr.shape)\n"
                        "        msg = f'ndarray output shape {sh} contains {non_fin} NaN/Inf'\n"
                        "        _fail('non_finite_output', msg, case_d=case_d)\n"
                        "    return 'ndarray', arr.ravel(), [int(d) for d in arr.shape]\n"
                        "try:\n"
                        "    ms = importlib.util.spec_from_file_location('_ecogym_dry_model_def', md_path)\n"
                        "    if ms is None or ms.loader is None:\n"
                        "        _fail('import_error', f'could not load {md_path}')\n"
                        "    mod = importlib.util.module_from_spec(ms)\n"
                        "    ms.loader.exec_module(mod)\n"
                        "    fn = getattr(mod, 'predict', None)\n"
                        "    if not callable(fn):\n"
                        "        _fail('missing_predict', 'model_def.py does not expose callable predict(...)')\n"
                        "except BaseException as exc:\n"
                        "    _fail('exception', f'{type(exc).__name__}: {exc}', traceback.format_exc()[-2400:])\n"
                        "first_out_kind, first_n_t, first_n_h, first_shape = 'ok', 0, 0, None\n"
                        "max_in_diff_all = 0.0\n"
                        "max_act_diff_all = None\n"
                        "checked_tids = []\n"
                        "for c_idx, case_d in enumerate(cases):\n"
                        "    spec_d = json.loads(Path(case_d['spec']).read_text(encoding='utf-8'))\n"
                        "    targets = [str(t) for t in (spec_d.get('targets') or [])]\n"
                        "    horizons = [int(h) for h in (spec_d.get('horizons') or [])]\n"
                        "    arrays_1 = _load_npz(Path(case_d['inputs']))\n"
                        "    arrays_2 = _load_npz(Path(case_d['inputs_alt']))\n"
                        "    act_p = Path(case_d['inputs_act']) if case_d.get('inputs_act') else None\n"
                        "    arrays_act = _load_npz(act_p) if (act_p and act_p.is_file()) else None\n"
                        "    act_mode = str(case_d.get('act_mode') or '')\n"
                        "    try:\n"
                        "        raw_1 = fn(str(w_path), arrays_1, manifest_d, spec_d)\n"
                        "    except BaseException as exc:\n"
                        "        tb = traceback.format_exc()[-2400:]\n"
                        "        _fail('exception', f'{type(exc).__name__}: {exc}', tb, case_d=case_d)\n"
                        "    out_kind, vec_1, arr_shape = _validate(raw_1, targets, horizons, case_d)\n"
                        "    if c_idx == 0:\n"
                        "        first_out_kind = out_kind\n"
                        "        first_n_t, first_n_h, first_shape = len(targets), len(horizons), arr_shape\n"
                        "    try:\n"
                        "        raw_2 = fn(str(w_path), arrays_2, manifest_d, spec_d)\n"
                        "    except BaseException as exc:\n"
                        "        tb = traceback.format_exc()[-2400:]\n"
                        "        _fail('exception', f'window 2: {type(exc).__name__}: {exc}', tb, case_d=case_d)\n"
                        "    _, vec_2, _ = _validate(raw_2, targets, horizons, case_d)\n"
                        "    w1_nz = bool(case_d.get('win1_has_nonzero_target', True))\n"
                        "    w2_nz = bool(case_d.get('win2_has_nonzero_target', True))\n"
                        "    nz_zero_flags = []\n"
                        "    if w1_nz:\n"
                        "        nz_zero_flags.append(float(np.max(np.abs(vec_1))) <= 1e-12)\n"
                        "    if w2_nz:\n"
                        "        nz_zero_flags.append(float(np.max(np.abs(vec_2))) <= 1e-12)\n"
                        "    if vec_1.size > 0 and nz_zero_flags and all(nz_zero_flags):\n"
                        "        _fail(\n"
                        "            'constant_zero_output',\n"
                        "            'predict() returned all zeros on dry-run windows with non-zero input targets '\n"
                        "            '(likely silent fallback or spec[\"columns\"] list-of-dict bug)',\n"
                        "            case_d=case_d,\n"
                        "        )\n"
                        "    max_in_diff = float(np.max(np.abs(vec_2 - vec_1))) if vec_1.size > 0 else 0.0\n"
                        "    if vec_1.size > 0 and max_in_diff <= 1e-12:\n"
                        "        _fail(\n"
                        "            'zero_input_variance',\n"
                        "            f'predict() returned identical output across 2 distinct input windows '\n"
                        "            f'(max|dy|={max_in_diff:.2e}; likely constant fallback ignoring history)',\n"
                        "            case_d=case_d,\n"
                        "        )\n"
                        "    if max_in_diff > max_in_diff_all:\n"
                        "        max_in_diff_all = max_in_diff\n"
                        "    if arrays_act is not None and vec_1.size > 0:\n"
                        "        try:\n"
                        "            raw_act = fn(str(w_path), arrays_act, manifest_d, spec_d)\n"
                        "        except BaseException as exc:\n"
                        "            tb = traceback.format_exc()[-2400:]\n"
                        "            msg = f'action probe: {type(exc).__name__}: {exc}'\n"
                        "            _fail('exception', msg, tb, case_d=case_d)\n"
                        "        _, vec_act, _ = _validate(raw_act, targets, horizons, case_d)\n"
                        "        max_act_diff = float(np.max(np.abs(vec_act - vec_1)))\n"
                        "        if act_mode == 'conflict':\n"
                        "            if max_act_diff > 1e-12:\n"
                        "                msg = (\n"
                        "                    f'predict() reads future actions (max|dy|={max_act_diff:.2e}) '\n"
                        "                    'but control_blind=True zeroes arrays[\"future\"] action cols before '\n"
                        "                    'model_def.py runs; pass control_blind=False (and isolate blind '\n"
                        "                    'sub-modules inside model_def.py) or stop reading future actions'\n"
                        "                )\n"
                        "                _fail('control_blind_conflict', msg, case_d=case_d)\n"
                        "        elif act_mode == 'require_sensitive':\n"
                        "            if max_act_diff <= 1e-12:\n"
                        "                msg = (\n"
                        "                    f'predict() output invariant to future action perturbation '\n"
                        "                    f'(max|dy|={max_act_diff:.2e}) while control_blind=False; '\n"
                        "                    'wire arrays[\"future\"] action cols or pass control_blind=True'\n"
                        "                )\n"
                        "                _fail('action_invariant_output', msg, case_d=case_d)\n"
                        "            if max_act_diff_all is None or max_act_diff > max_act_diff_all:\n"
                        "                max_act_diff_all = max_act_diff\n"
                        "    checked_tids.append(str(case_d.get('task_id') or ''))\n"
                        "ok_d = {\n"
                        "    'ok': True,\n"
                        "    'output_kind': first_out_kind,\n"
                        "    'n_targets': first_n_t,\n"
                        "    'n_horizons': first_n_h,\n"
                        "    'max_input_diff': round(max_in_diff_all, 6),\n"
                        "    'tasks_checked': checked_tids,\n"
                        "    'schemas_checked': len(checked_tids),\n"
                        "}\n"
                        "if first_shape is not None:\n"
                        "    ok_d['shape'] = first_shape\n"
                        "if max_act_diff_all is not None:\n"
                        "    ok_d['max_action_diff'] = round(max_act_diff_all, 6)\n"
                        "out_path.write_text(json.dumps(ok_d), encoding='utf-8')\n",
                        encoding="utf-8",
                    )
                    dry_argv = [
                        str(py_exe),
                        "-I",
                        "-B",
                        str(dry_runner),
                        str(model_def_file),
                        str(weight_file),
                        str(dry_cases_path),
                        str(dry_manifest_path),
                        str(verdict_path),
                    ]
                    dry_cmd = confine_custom_trainer(
                        train_dir, self.runtime, dry_profile, dry_argv, allow_gpu=allow_gpu
                    )
                    dry_timeout = min(45.0, max(5.0, eff_timeout))
                    dry_started = time.monotonic()
                    dry_slot = gpu_governor().slot(cancel=gov_cancel) if allow_gpu else cpu_model_governor().slot(
                        cancel=gov_cancel
                    )
                    try:
                        with dry_slot:
                            dproc = subprocess.Popen(
                                dry_cmd,
                                cwd=str(train_dir),
                                env=env,
                                stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                start_new_session=True,
                            )
                            d_out_chunks: list[bytes] = []
                            d_err_chunks: list[bytes] = []
                            dt_out = threading.Thread(
                                target=drain_stream_bounded, args=(dproc.stdout, d_out_chunks, 64_000), daemon=True
                            )
                            dt_err = threading.Thread(
                                target=drain_stream_bounded, args=(dproc.stderr, d_err_chunks, 64_000), daemon=True
                            )
                            dt_out.start()
                            dt_err.start()
                            dry_deadline = time.monotonic() + dry_timeout
                            dry_cancelled = False
                            dry_timed_out = False
                            while dproc.poll() is None:
                                if (self._judge_cancel is not None and self._judge_cancel.is_set()) or (
                                    self.cancel is not None and self.cancel.is_set()
                                ):
                                    dry_cancelled = True
                                    kill_process_tree(dproc, timeout=3.0)
                                    break
                                rem_d = dry_deadline - time.monotonic()
                                if rem_d <= 0.0:
                                    dry_timed_out = True
                                    kill_process_tree(dproc, timeout=3.0)
                                    break
                                with contextlib.suppress(subprocess.TimeoutExpired):
                                    dproc.wait(timeout=min(0.15, rem_d))
                            dt_out.join(timeout=1.0)
                            dt_err.join(timeout=1.0)
                    except SlotCancelled:
                        raise Cancelled("custom trainer model_def.py contract dry-run cancelled") from None
                    if dry_cancelled:
                        raise Cancelled("custom trainer model_def.py contract dry-run cancelled")
                    dry_elapsed = round(time.monotonic() - dry_started, 2)
                    verdict: dict[str, Any] = {}
                    if verdict_path.is_file():
                        with contextlib.suppress(OSError, ValueError):
                            parsed_v = json.loads(verdict_path.read_text(encoding="utf-8"))
                            if isinstance(parsed_v, dict):
                                verdict = parsed_v
                    raw_case_meta = verdict.get("case_meta")
                    fail_meta = raw_case_meta if isinstance(raw_case_meta, Mapping) else dry_cases[0]
                    fail_tid = str(fail_meta.get("task_id") or dry_cases[0]["task_id"])
                    ctx_hdr = (
                        f"model_def.py contract dry-run failed on task {fail_tid!r} "
                        f"(targets={fail_meta.get('targets')}, horizons={fail_meta.get('horizons')}, "
                        f"history_shape={tuple(fail_meta.get('history_shape') or ())}, "
                        f"future_shape={fail_meta.get('future_shape', 'none')})"
                    )
                    if dry_timed_out:
                        raise ToolError(f"{ctx_hdr}: timed out after {dry_timeout:.0f}s")
                    if dproc.returncode != 0 or not verdict.get("ok"):
                        v_kind = str(verdict.get("kind") or "runtime_error")
                        v_detail = str(verdict.get("detail") or "").strip()
                        v_tb = str(verdict.get("traceback") or "").strip()
                        d_stderr = b"".join(d_err_chunks).decode("utf-8", "replace").strip()
                        d_stdout = b"".join(d_out_chunks).decode("utf-8", "replace").strip()
                        diag_parts = [f"{ctx_hdr} [{v_kind}]"]
                        if v_detail:
                            diag_parts.append(v_detail)
                        if v_tb:
                            diag_parts.append(v_tb[-1600:])
                        elif d_stderr or d_stdout:
                            diag_parts.append((d_stderr or d_stdout)[-1200:])
                        err_msg = ": ".join(diag_parts[:2])
                        if len(diag_parts) > 2:
                            err_msg += f"\n{diag_parts[2]}"
                        raise ToolError(err_msg)
                    checked_tids = [str(t) for t in (verdict.get("tasks_checked") or [c["task_id"] for c in dry_cases])]
                    contract_dry_run = {
                        "ok": True,
                        "task_id": checked_tids[0] if checked_tids else dry_cases[0]["task_id"],
                        "tasks_checked": checked_tids,
                        "schemas_checked": len(checked_tids),
                        "output_kind": str(verdict.get("output_kind") or "ok"),
                        "seconds": dry_elapsed,
                        **(
                            {"max_input_diff": float(verdict["max_input_diff"])}
                            if isinstance(verdict.get("max_input_diff"), (int, float))
                            else {}
                        ),
                        **(
                            {"max_action_diff": float(verdict["max_action_diff"])}
                            if isinstance(verdict.get("max_action_diff"), (int, float))
                            else {}
                        ),
                    }

            extra_allowed = ALLOWED_WEIGHT_SUFFIXES | {".json"}
            extra_files = [
                p
                for p in out_files
                if p != weight_file
                and p.name != "metrics.json"
                and p.suffix.lower() in extra_allowed
            ]
            script_text = script_bytes.decode("utf-8", errors="replace")
            model_def_text = (
                model_def_file.read_text(encoding="utf-8", errors="replace")
                if model_def_file is not None
                else ""
            )
            prov_models, prov_packages = _resolve_artifact_acquired_provenance(
                custom_metrics, config, script_text, model_def_text, acq_snap
            )
            art_store = self._artifact_store()
            saved_manifest = art_store.save(
                name=name,
                kind=kind,
                trainer=f"custom:{raw}",
                weights=weight_file,
                weights_filename=weight_file.name,
                extra_files=extra_files or None,
                config=config,
                train_tasks=train_task_ids,
                max_stage=MAX_STAGE_STANDALONE,
                feature_schema=feature_schema,
                code_digest=code_digest,
                metrics=custom_metrics,
                trainer_source=script_bytes,
                model_def=model_def_file,
                inference_track=inference_track,
                device_used=device_used,
                acquired_models=prov_models or None,
                acquired_packages=prov_packages or None,
                parent_artifact_digest=parent_artifact_digest,
                optimization_note=optimization_note,
                created_by_run=str(getattr(self.model_context, "run_id", "")),
                created_by_gen=self.generation,
            )
            return {
                "artifact_digest": saved_manifest["digest"],
                "manifest": saved_manifest,
                "device_used": str(saved_manifest.get("device_used") or device_used),
                "inference_track": str(saved_manifest.get("inference_track") or inference_track),
                "has_model_def": bool(model_def_file is not None or saved_manifest.get("model_def_file")),
                **({"contract_dry_run": contract_dry_run} if contract_dry_run is not None else {}),
                **({"acquired_models": prov_models} if prov_models else {}),
                **({"acquired_packages": prov_packages} if prov_packages else {}),
            }
        finally:
            shutil.rmtree(train_dir, ignore_errors=True)
            with contextlib.suppress(OSError):
                profile.unlink()
            with contextlib.suppress(OSError):
                dry_profile.unlink()

    def list_model_tools(self) -> dict[str, Any]:
        """List enabled Mode B pretrained models, trainers, stored artifacts, and remaining train budget."""

        self._open()
        if not self._model_tools_enabled():
            raise ToolError("model tools are disabled in Mode A (model_tools_enabled=False)")
        ctx = self.model_context
        cfg = ctx.config
        caps_hw: dict[str, Any] = {}
        caps_models: dict[str, dict[str, Any]] = {}
        runtime_ready = False
        try:
            from ..episodes.models.catalog import probe_capabilities

            caps = probe_capabilities(cfg.model_device)
            caps_hw = dict(caps.get("hardware") or {})
            caps_models = dict(caps.get("models") or {})
            runtime_ready = bool(caps.get("model_runtime_ready", False))
        except Exception:
            pass

        unavailable: list[dict[str, Any]] = []
        pretrained = []
        if bool(getattr(cfg, "model_pretrained_enabled", False)):
            for spec in MODEL_CATALOG.values():
                if not ctx.is_model_allowed(spec.id, category="pretrained"):
                    continue
                meta = caps_models.get(spec.id) or {}
                st = str(meta.get("status") or ("ready" if spec.builtin else "unknown"))
                if st in ("gated", "unsupported", "cuda_only") or (runtime_ready and st == "missing_dep"):
                    unavailable.append({"id": spec.id, "status": st, "reason": meta.get("reason") or st})
                    continue
                pretrained.append({
                    "id": spec.id,
                    "name": spec.name,
                    "group": spec.group,
                    "interface": spec.interface,
                    "family": spec.family,
                    "description": spec.description,
                    "default_params": dict(spec.default_params),
                    "status": st,
                    "runtime_device": meta.get("device"),
                })
        trainers = []
        for spec in TRAINER_CATALOG.values():
            if not ctx.is_model_allowed(spec.id, category="trainer"):
                continue
            meta = caps_models.get(spec.id) or {}
            st = str(meta.get("status") or ("ready" if spec.builtin else "unknown"))
            if st in ("gated", "unsupported", "cuda_only") or (runtime_ready and st == "missing_dep"):
                unavailable.append({"id": spec.id, "status": st, "reason": meta.get("reason") or st})
                continue
            speed_tier = str(meta.get("speed_tier") or getattr(spec, "speed_tier", "") or "")
            trainers.append({
                "id": spec.id,
                "name": spec.name,
                "group": spec.group,
                "interface": spec.interface,
                "family": spec.family,
                "description": spec.description,
                "builtin": spec.builtin,
                "status": st,
                "runtime_device": meta.get("device"),
                **({"speed_tier": speed_tier} if speed_tier else {}),
            })
        art_store = self._artifact_store()
        train_task_ids = [b.task.id for b in self._all_benches()]
        ctx_allowed = getattr(ctx, "allowed_train_tasks", ()) or ()
        ctx_forbidden = getattr(ctx, "forbidden_tasks", ()) or ()
        eff_allowed = list(ctx_allowed) if ctx_allowed else (train_task_ids if train_task_ids else None)
        eff_forbidden = list(ctx_forbidden) if ctx_forbidden else None
        artifacts = []
        for item in art_store.list():
            dig = str(item.get("digest") or "")
            if not dig:
                continue
            try:
                art_store.verify(
                    dig,
                    allowed_tasks=eff_allowed,
                    forbidden_tasks=eff_forbidden,
                    require_prefix_stage=True,
                )
            except ArtifactError:
                continue
            item_metrics = item.get("metrics") if isinstance(item.get("metrics"), Mapping) else {}
            item_dev = str(item.get("device_used") or item_metrics.get("device_used") or "")
            item_track = str(item.get("inference_track") or item_metrics.get("inference_track") or "")
            artifacts.append({
                "digest": item.get("digest"),
                "name": item.get("name"),
                "kind": item.get("kind"),
                "trainer": item.get("trainer"),
                "weights_file": item.get("weights_file"),
                **({"device_used": item_dev} if item_dev else {}),
                **({"inference_track": item_track} if item_track else {}),
                **(
                    {"has_model_def": True}
                    if (item.get("model_def_file") or item_metrics.get("model_def_file"))
                    else {}
                ),
                **(
                    {"extra_files": sorted(item["extra_files"].keys())}
                    if isinstance(item.get("extra_files"), Mapping)
                    else {}
                ),
                **(
                    {"tensor_schema": item["tensor_schema"]}
                    if isinstance(item.get("tensor_schema"), Mapping)
                    else {}
                ),
                "max_stage": item.get("max_stage"),
                "train_tasks": item.get("train_tasks") or [],
                "config": item.get("config") or {},
                "feature_schema": item.get("feature_schema") or {},
                "metrics": item.get("metrics") or {},
                **(
                    {"parent_artifact_digest": item["parent_artifact_digest"]}
                    if item.get("parent_artifact_digest")
                    else {}
                ),
                **(
                    {"optimization_note": item["optimization_note"]}
                    if item.get("optimization_note")
                    else {}
                ),
                **({"has_trainer_source": True} if item.get("trainer_source_file") else {}),
                "created_by_run": item.get("created_by_run"),
                "created_by_gen": item.get("created_by_gen"),
            })
        acq_snap = _acquired_resources_snapshot()
        return {
            "enabled": True,
            "acquire_enabled": self._model_acquire_enabled(),
            "pretrained_enabled": bool(cfg.model_pretrained_enabled),
            "training_enabled": bool(cfg.model_training_enabled),
            "device": cfg.model_device,
            "effective_device": caps_hw.get("effective_device") or cfg.model_device,
            "hardware": caps_hw,
            "train_seconds_limit": float(cfg.model_train_seconds),
            "max_trains_per_gen": int(cfg.model_max_trains_per_gen),
            "train_budget_remaining": int(ctx.train_budget_remaining),
            "pretrained_models": pretrained,
            "trainers": trainers,
            "unavailable_models": unavailable,
            "artifacts": artifacts,
            "acquired_models_dir": acq_snap["acquired_models_dir"],
            "acquired_packages": acq_snap["packages"],
            "acquired_models": acq_snap["models"],
            **self._clock_hint(with_reminders=True),
        }

    def _run_acquire_call(
        self,
        tool_name: str,
        acquire_fn: Callable[..., Any],
        primary_arg: Any,
        call_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        """Shared cancel-wiring, error-translation, and result normalization for dynamic acquire tools."""

        self._open()
        eff_cancel: Any = (
            _CompositeCancel(self.closing, self.cancel)
            if (self.cancel is not None and self.closing is not self.cancel)
            else self.closing
        )
        sig_target = getattr(acquire_fn, "side_effect", None)
        sig_fn = sig_target if callable(sig_target) else acquire_fn
        with contextlib.suppress(TypeError, ValueError):
            params = inspect.signature(sig_fn).parameters
            if "cancel" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                call_kwargs["cancel"] = eff_cancel
        try:
            raw_res = acquire_fn(primary_arg, **call_kwargs)
        except ValueError as exc:
            raise ToolError(str(exc)) from None
        except (RuntimeError, OSError, TimeoutError) as exc:
            raise ToolError(f"{tool_name} failed: {exc}") from None
        return dict(raw_res) if isinstance(raw_res, Mapping) else {"ok": False, "error": "invalid acquire result"}

    def _finalize_acquire_result(
        self,
        kind: str,
        res: dict[str, Any],
        event_fields: dict[str, Any],
        clean_reason: str,
    ) -> dict[str, Any]:
        """Emit ``evolver_resource_acquired``, refresh ``acquired_resources.md``, and attach clock hint."""

        event_body: dict[str, Any] = {
            "generation": self.generation,
            "kind": kind,
            "ok": bool(res.get("ok", False)),
            **event_fields,
            "reason": clean_reason,
            "at_unix": time.time(),
            **({"error": str(res["error"])[:600]} if res.get("error") else {}),
            **({"relay_stage": self.relay_stage} if self.relay_stage is not None else {}),
        }
        with contextlib.suppress(Exception):
            self.event("evolver_resource_acquired", event_body)
        with self._acquire_md_lock:
            self._refresh_acquired_resources_md()
        return {
            **res,
            "kind": kind,
            **self._clock_hint(with_reminders=True),
        }

    def install_model_package(
        self,
        packages: Sequence[str],
        reason: str = "",
    ) -> dict[str, Any]:
        """Host-side controlled installation of agent-chosen PyPI ML packages into isolated ``model-python``."""

        self._open()
        if not self._model_tools_enabled():
            raise ToolError("model tools are disabled in Mode A (model_tools_enabled=False)")
        if not self._model_acquire_enabled():
            raise ToolError("model_acquire_enabled is False: dynamic package acquisition is disabled")
        if isinstance(packages, (str, bytes)) or not isinstance(packages, Sequence):
            raise ToolError("packages must be a non-empty list of PEP 508 package specification strings")
        clean_pkgs: list[str] = []
        for item in packages:
            if not isinstance(item, str) or not item.strip():
                raise ToolError("each package specification must be a non-empty string")
            clean_pkgs.append(item.strip())
        if not clean_pkgs:
            raise ToolError("packages must contain at least one package specification")
        clean_reason = " ".join(str(reason or "").split())[:400]

        from ..episodes.models.catalog import invalidate_capability_cache, resolve_model_python

        py_exe = getattr(self.runtime, "model_python", None) or resolve_model_python()
        if py_exe is None:
            raise ToolError(
                "isolated model-python runtime was not found; cannot install packages into host Python"
            )
        acquire_mod = _import_acquire_module()
        res = self._run_acquire_call(
            "install_model_package",
            acquire_mod.install_model_package,
            clean_pkgs,
            {"model_python": Path(py_exe), "reason": clean_reason},
        )
        if bool(res.get("ok", False)):
            with contextlib.suppress(Exception):
                invalidate_capability_cache()
            smoke = (
                dict(res["import_smoke"])
                if isinstance(res.get("import_smoke"), Mapping)
                else _smoke_check_installed_packages(
                    Path(py_exe), list(res.get("packages") or clean_pkgs)
                )
            )
            res["import_smoke"] = smoke
            smoke_status = str(smoke.get("status") or ("passed" if smoke.get("passed") else "failed"))
            if smoke_status == "failed":
                err_detail = str(
                    smoke.get("error")
                    or ", ".join(str(x) for x in (smoke.get("failed") or ()))
                    or "import failed"
                )[:480]
                res["ok"] = False
                res["error"] = f"package import smoke check failed: {err_detail}"
                with contextlib.suppress(Exception):
                    reg_cls = getattr(acquire_mod, "AcquiredResourceRegistry", None)
                    if reg_cls is not None and hasattr(reg_cls, "remove_package"):
                        reg = reg_cls()
                        for spec_s in list(res.get("packages") or clean_pkgs):
                            m_dist = _PEP508_DIST_RE.match(str(spec_s or ""))
                            if m_dist:
                                reg.remove_package(m_dist.group(1))
        smoke_obj = res.get("import_smoke") if isinstance(res.get("import_smoke"), Mapping) else None
        smoke_status_ev = (
            str(smoke_obj.get("status") or ("passed" if smoke_obj.get("passed") else "failed"))
            if smoke_obj is not None
            else None
        )
        smoke_err_ev = (
            str(smoke_obj["error"])[:600]
            if smoke_obj is not None and smoke_obj.get("error")
            else None
        )
        return self._finalize_acquire_result(
            "package",
            res,
            {
                "packages": list(res.get("packages") or clean_pkgs),
                "installed_versions": dict(res.get("installed_versions") or {}),
                "protected_torch": res.get("protected_torch"),
                "elapsed_seconds": res.get("elapsed_seconds"),
                **(
                    {"import_smoke_passed": bool(smoke_obj.get("passed"))}
                    if smoke_obj is not None
                    else {}
                ),
                **({"import_smoke_status": smoke_status_ev} if smoke_status_ev else {}),
                **({"import_smoke_error": smoke_err_ev} if smoke_err_ev else {}),
            },
            clean_reason,
        )

    def download_model_weights(
        self,
        repo_id: str,
        revision: str = "",
        allow_patterns: Sequence[str] | None = None,
        ignore_patterns: Sequence[str] | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        """Host-side controlled download of agent-chosen HuggingFace weights into offline sandbox cache."""

        self._open()
        if not self._model_tools_enabled():
            raise ToolError("model tools are disabled in Mode A (model_tools_enabled=False)")
        if not self._model_acquire_enabled():
            raise ToolError("model_acquire_enabled is False: dynamic weight acquisition is disabled")
        if not isinstance(repo_id, str) or not repo_id.strip():
            raise ToolError("repo_id must be a non-empty 'owner/repo' string")
        clean_repo = repo_id.strip()
        if revision is not None and not isinstance(revision, str):
            raise ToolError("revision must be a string")
        clean_rev = (revision or "").strip()

        def _norm_patterns(val: Sequence[str] | None, field_name: str) -> list[str] | None:
            if val is None:
                return None
            if isinstance(val, (str, bytes)) or not isinstance(val, Sequence):
                raise ToolError(f"{field_name} must be a list of glob strings")
            out: list[str] = []
            for item in val:
                if not isinstance(item, str) or not item.strip():
                    raise ToolError(f"each item in {field_name} must be a non-empty string")
                out.append(item.strip())
            return out or None

        clean_allow = _norm_patterns(allow_patterns, "allow_patterns")
        clean_ignore = _norm_patterns(ignore_patterns, "ignore_patterns")
        clean_reason = " ".join(str(reason or "").split())[:400]

        from ..episodes.models.catalog import resolve_model_python

        py_exe = getattr(self.runtime, "model_python", None) or resolve_model_python()
        acquire_mod = _import_acquire_module()
        res = self._run_acquire_call(
            "download_model_weights",
            acquire_mod.download_model_weights,
            clean_repo,
            {
                "revision": clean_rev or None,
                "allow_patterns": clean_allow,
                "ignore_patterns": clean_ignore,
                "reason": clean_reason,
                "model_python": Path(py_exe) if py_exe is not None else None,
            },
        )
        size_bytes = res.get("size_bytes")
        size_mb = res.get("size_mb")
        if size_mb is None and isinstance(size_bytes, (int, float)) and not isinstance(size_bytes, bool):
            size_mb = round(float(size_bytes) / (1024.0 * 1024.0), 2)
            res["size_mb"] = size_mb
        return self._finalize_acquire_result(
            "weights",
            res,
            {
                "repo_id": str(res.get("repo_id") or clean_repo),
                "revision": res.get("revision") or clean_rev or "",
                "resolved_revision": res.get("resolved_revision") or "",
                "local_path": str(res.get("local_path") or ""),
                **({"size_bytes": int(size_bytes)} if isinstance(size_bytes, int) else {}),
                **({"size_mb": float(size_mb)} if isinstance(size_mb, (int, float)) else {}),
                **({"files_count": int(res["files_count"])} if isinstance(res.get("files_count"), int) else {}),
                "cached": bool(res.get("cached", False)),
            },
            clean_reason,
        )

    def probe_pretrained_model(
        self,
        model_id: str,
        params: dict[str, Any] | None = None,
        scope: str = "fast",
    ) -> dict[str, Any]:
        """Evaluate an enabled pretrained model on training tasks' ``calibration_pre`` + ``calibration_uq``."""

        self._open()
        if not self._model_tools_enabled():
            raise ToolError("model tools are disabled in Mode A (model_tools_enabled=False)")
        if not bool(getattr(self.model_context.config, "model_pretrained_enabled", False)):
            raise ToolError("model_pretrained_enabled is False: pretrained foundation model probing is disabled")
        mid = str(model_id or "").strip()
        if mid not in MODEL_CATALOG:
            raise ToolError(f"unknown pretrained model_id {mid!r}; call list_model_tools() to see enabled models")
        if not MODEL_CATALOG[mid].supported:
            raise ToolError(
                MODEL_CATALOG[mid].unsupported_reason
                or f"pretrained model {mid!r} is experimental and not supported"
            )
        if not self.model_context.is_model_allowed(mid, category="pretrained"):
            raise ToolError(f"pretrained model {mid!r} is not enabled in this run's configuration")
        scope_norm = str(scope or "fast").strip().lower()
        if scope_norm not in ("fast", "full"):
            raise ToolError("scope must be 'fast' or 'full'")
        if params is not None and not isinstance(params, dict):
            raise ToolError("params must be a JSON object")

        rem = self._current_deadline() - clock.now()
        if rem < PROBE_MIN_SESSION_REMAINING_SECONDS:
            raise ToolError(
                f"remaining session budget ({max(0.0, rem):.0f}s < {PROBE_MIN_SESSION_REMAINING_SECONDS:.0f}s) "
                f"is insufficient to run probe_pretrained_model({mid!r}); preserve remaining time to finalize "
                "candidates, write proposals, and run check_candidate (or reuse already-screened variants)."
            )

        spec = MODEL_CATALOG[mid]
        clean_params = dict(params or {})
        default_p = dict(spec.default_params)
        is_cov_tsfm = spec.interface == "tsfm" and (
            "cov" in mid or bool(default_p.get("use_covariates")) or bool(clean_params.get("use_covariates"))
        )
        if is_cov_tsfm:
            clean_params.setdefault("max_covariates", PROBE_DEFAULT_MAX_COVARIATES)

        budget_ceiling = PROBE_FAST_BUDGET_CAP_SECONDS if scope_norm == "fast" else PROBE_FULL_BUDGET_CAP_SECONDS
        probe_budget = min(budget_ceiling, max(PROBE_MIN_BUDGET_SECONDS, PROBE_SESSION_BUDGET_SHARE * rem))

        probe_task_cap = probe_budget
        probe_dev_used = _normalize_device_used(self.model_context.config.model_device)
        try:
            from ..episodes.models.catalog import probe_capabilities

            caps = probe_capabilities(self.model_context.config.model_device)
            hw = caps.get("hardware") or {}
            probe_dev_used = _normalize_device_used(hw.get("effective_device") or probe_dev_used)
            sm_major = hw.get("cuda_sm_major")
            sm_minor = hw.get("cuda_sm_minor")
            if (
                isinstance(sm_major, int)
                and not isinstance(sm_major, bool)
                and isinstance(sm_minor, int)
                and not isinstance(sm_minor, bool)
                and (sm_major, sm_minor) < (8, 0)
            ):
                probe_task_cap = min(probe_task_cap, PROBE_LOW_SM_WARMUP_CAP_SECONDS)
        except Exception:
            pass

        probe_timed_out = threading.Event()
        composite_cancel = _CompositeCancel(self._judge_cancel, probe_timed_out)
        timer = threading.Timer(probe_budget, probe_timed_out.set)
        timer.daemon = True

        started = time.monotonic()
        with self._screen_lock:
            self._open()
            folder = self.root / "checks" / f"probe-tpl-{self._next():03d}"
            tpl_dir = folder / "template"
            timer.start()
            try:
                self._render_pretrained_probe_template(tpl_dir, mid, clean_params)
                with self._suppress_inner_model_telemetry():
                    result = self._evaluate_probe_template(
                        tpl_dir,
                        label=f"pretrained:{mid}",
                        scope=scope_norm,
                        cancel_override=composite_cancel,
                        budget_event=probe_timed_out,
                        task_total_cap=probe_task_cap,
                        budget_seconds=probe_budget,
                    )
            finally:
                timer.cancel()
                shutil.rmtree(folder, ignore_errors=True)
        elapsed = round(time.monotonic() - started, 1)
        self._record_model_telemetry(seconds=elapsed, device=probe_dev_used or "cpu")
        alias = self._safe_alias(f"{spec.interface}_{mid}", prefix="tool")
        snippet = {
            "schema": MODEL_TOOLS_MANIFEST_SCHEMA,
            "pretrained": [{"alias": alias, "model_id": mid, "params": clean_params}],
        }
        return {
            "model_id": mid,
            "interface": spec.interface,
            "family": spec.family,
            "params": clean_params,
            "probe_budget_seconds": round(probe_budget, 1),
            "seconds": elapsed,
            **result,
            "model_tools_snippet": snippet,
            **self._clock_hint(with_reminders=True),
        }

    def train_standalone_model(
        self,
        name: str,
        kind: str,
        trainer_or_script: str,
        feature_schema: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
        eval_scope: str = "fast",
        parent_artifact_digest: str = "",
        optimization_note: str = "",
        control_blind: bool | None = None,
    ) -> dict[str, Any]:
        """Train a standalone pickle-free model artifact strictly on ``calibration_fit_prefix``."""

        self._open()
        if not self._model_tools_enabled():
            raise ToolError("model tools are disabled in Mode A (model_tools_enabled=False)")
        if not self.model_context.config.model_training_enabled:
            raise ToolError("model_training_enabled is False: standalone model training is disabled")
        if control_blind is not None and not isinstance(control_blind, bool):
            raise ToolError("control_blind must be a boolean")
        clean_name = str(name or "").strip()
        if not clean_name or not re.match(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$", clean_name):
            raise ToolError("name must be a clean domain-agnostic identifier (letters, digits, _, ., -)")
        low_name = clean_name.lower()
        for bad_term in self.forbidden:
            if bad_term and not _GENERIC_VERSION_TOKEN_RE.match(bad_term) and bad_term.lower() in low_name:
                raise ToolError(
                    f"artifact name {clean_name!r} contains forbidden training-task/domain term {bad_term!r}; "
                    "use a domain-agnostic identifier (e.g. 'channel_indep_v1')"
                )
        clean_kind = str(kind or "").strip()
        if not clean_kind or not re.match(r"^[A-Za-z][A-Za-z0-9_.:-]{0,63}$", clean_kind):
            raise ToolError(
                "kind must be a non-empty identifier starting with a letter "
                "(e.g. 'custom_tide', 'tabular_regressor', or 'sequence_forecaster')"
            )
        eval_scope_norm = str(eval_scope or "fast").strip().lower()
        if eval_scope_norm not in ("fast", "full"):
            raise ToolError("eval_scope must be 'fast' or 'full'")
        if feature_schema is not None and not isinstance(feature_schema, dict):
            raise ToolError("feature_schema must be a JSON object")
        if config is not None and not isinstance(config, dict):
            raise ToolError("config must be a JSON object")
        f_schema = dict(feature_schema or {})
        cfg_dict = dict(config or {})
        raw_seed = cfg_dict.get("seed", 0)
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            raise ToolError(f"config.seed must be an integer, got {raw_seed!r}")
        clean_parent = str(parent_artifact_digest or "").strip().lower()
        if clean_parent and not re.match(r"^[0-9a-f]{8,64}$", clean_parent):
            raise ToolError(f"invalid parent_artifact_digest {parent_artifact_digest!r}")
        if clean_parent and len(clean_parent) < 64:
            art_store_pre = self._artifact_store()
            train_ids_pre = [b.task.id for b in self._all_benches()]
            ctx_allowed_pre = getattr(self.model_context, "allowed_train_tasks", ()) or ()
            ctx_forbidden_pre = getattr(self.model_context, "forbidden_tasks", ()) or ()
            eff_allowed_pre = list(ctx_allowed_pre) if ctx_allowed_pre else (train_ids_pre if train_ids_pre else None)
            eff_forbidden_pre = list(ctx_forbidden_pre) if ctx_forbidden_pre else None
            with contextlib.suppress(ArtifactError):
                p_info = art_store_pre.verify(
                    clean_parent,
                    allowed_tasks=eff_allowed_pre,
                    forbidden_tasks=eff_forbidden_pre,
                    require_prefix_stage=True,
                )
                clean_parent = str(p_info["digest"])
        clean_opt_note = " ".join(str(optimization_note or "").split())[:500]

        trainer_ref = str(trainer_or_script or "").strip()
        is_builtin_trainer = trainer_ref in TRAINER_CATALOG
        if is_builtin_trainer:
            if not TRAINER_CATALOG[trainer_ref].supported:
                raise ToolError(
                    TRAINER_CATALOG[trainer_ref].unsupported_reason
                    or f"trainer {trainer_ref!r} is experimental and not supported"
                )
            if not self.model_context.is_model_allowed(trainer_ref, category="trainer"):
                raise ToolError(f"trainer {trainer_ref!r} is not enabled in this run's configuration")
        elif not trainer_ref.endswith(".py"):
            raise ToolError(
                f"unknown trainer {trainer_ref!r}; supply an enabled trainer ID from list_model_tools() "
                "or a workspace-relative .py custom training script path"
            )
        else:
            if Path(trainer_ref).is_absolute() or ".." in Path(trainer_ref).parts:
                raise ToolError("custom trainer script must be a workspace-relative .py path without '..'")
            work_resolved = self.work.resolve()
            cand_script = (self.work / trainer_ref).resolve()
            if not cand_script.is_relative_to(work_resolved):
                raise ToolError("custom trainer script escapes the workspace directory")
            raw_script = self.work / trainer_ref
            if raw_script.is_symlink() or not raw_script.is_file():
                raise ToolError(f"custom trainer script not found: {trainer_ref}")
            script_size = raw_script.lstat().st_size
            if script_size > MAX_TRAINER_SOURCE_BYTES:
                raise ToolError(
                    f"custom trainer script exceeds {MAX_TRAINER_SOURCE_BYTES} bytes ({script_size})"
                )
            try:
                raw_script.read_bytes().decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ToolError(f"custom trainer script must be valid UTF-8 text: {exc}") from None

        try:
            remaining_budget = self.model_context.consume_train_budget(1)
        except ValueError as exc:
            raise ToolError(str(exc)) from None

        started = time.monotonic()
        train_succeeded = False
        train_timed_out = False
        trainer_label = trainer_ref if is_builtin_trainer else f"custom:{trainer_ref}"
        try:
            # Strict dual-fold anti-leakage firewall: export ONLY calibration_fit_prefix for training tasks.
            all_benches = self._all_benches()
            train_data = [calibration_fit_prefix_data(bench) for bench in all_benches]
            for item in train_data:
                if item.get("stage") != MAX_STAGE_STANDALONE:
                    raise ToolError("internal leakage firewall violation: non-prefix stage detected")
            train_task_ids = [bench.task.id for bench in all_benches]
            train_timeout = float(self.model_context.config.model_train_seconds)

            is_sequence = clean_kind.startswith("sequence") or (
                is_builtin_trainer and TRAINER_CATALOG[trainer_ref].interface == "sequence"
            )
            channel_independent = bool(f_schema.get("channel_independent", True))
            has_action_cols = _train_data_has_action_columns(train_data)
            if control_blind is not None:
                eff_control_blind = bool(control_blind)
            elif isinstance(f_schema.get("control_blind"), bool):
                eff_control_blind = bool(f_schema["control_blind"])
            elif has_action_cols and (
                not is_builtin_trainer
                or not is_sequence
                or trainer_ref in BUILTIN_FUTURE_CONDITIONED_SEQUENCE_TRAINERS
                or cfg_dict.get("action_monotonicity") is not None
            ):
                eff_control_blind = False
            else:
                eff_control_blind = bool(channel_independent)
            f_schema["control_blind"] = eff_control_blind
            cfg_dict["control_blind"] = eff_control_blind
            resolved_schema = dict(f_schema)
            if is_builtin_trainer:
                broker_train_data, channel_independent, resolved_schema = self._prepare_standalone_train_data(
                    train_data, is_sequence=is_sequence, feature_schema=f_schema
                )
                resolved_schema["control_blind"] = eff_control_blind
                broker = self.model_context.ensure_broker(cancel=self._judge_cancel)
                try:
                    train_out = broker.train_standalone(
                        name=clean_name,
                        kind=clean_kind,
                        trainer=trainer_ref,
                        train_data=broker_train_data,
                        feature_schema=resolved_schema,
                        config=cfg_dict,
                        seed=raw_seed,
                        train_tasks=train_task_ids,
                        max_stage=MAX_STAGE_STANDALONE,
                        created_by_run=str(getattr(self.model_context, "run_id", "")),
                        created_by_gen=self.generation,
                        device=self.model_context.config.model_device,
                        cache=self.model_context.cache,
                        artifacts=self._artifact_store(),
                        timeout=train_timeout,
                        cancel=self._judge_cancel,
                        **({"parent_artifact_digest": clean_parent} if clean_parent else {}),
                        **({"optimization_note": clean_opt_note} if clean_opt_note else {}),
                    )
                except (ArtifactError, ValueError, RuntimeError, TimeoutError) as exc:
                    if (self._judge_cancel is not None and self._judge_cancel.is_set()) or (
                        self.cancel is not None and self.cancel.is_set()
                    ):
                        raise Cancelled("standalone model training cancelled") from None
                    if isinstance(exc, TimeoutError):
                        train_timed_out = True
                    raise ToolError(f"standalone model training failed: {exc}") from None
                artifact_digest = str(train_out.get("artifact_digest") or train_out.get("digest") or "")
                manifest = train_out.get("manifest") if isinstance(train_out.get("manifest"), dict) else train_out
                trainer_label = trainer_ref
                backend_str = str(
                    train_out.get("backend")
                    or manifest.get("backend")
                    or (manifest.get("metrics") or {}).get("backend")
                    or ""
                )
                backend_dev = backend_str.split(":")[-1] if ":" in backend_str else ""
                device_used = _normalize_device_used(
                    manifest.get("device_used")
                    or (manifest.get("metrics") or {}).get("device_used")
                    or train_out.get("device_used")
                    or backend_dev
                    or self.model_context.config.model_device
                ) or "cpu"
                inference_track = str(manifest.get("inference_track") or "builtin")
                has_model_def = bool(manifest.get("model_def_file"))
            else:
                try:
                    train_out = self._run_custom_trainer_script(
                        script_rel=trainer_ref,
                        name=clean_name,
                        kind=clean_kind,
                        train_data=train_data,
                        train_task_ids=train_task_ids,
                        feature_schema=f_schema,
                        config=cfg_dict,
                        timeout=train_timeout,
                        parent_artifact_digest=clean_parent,
                        optimization_note=clean_opt_note,
                        control_blind=eff_control_blind,
                    )
                except TimeoutError as exc:
                    train_timed_out = True
                    raise ToolError(str(exc)) from None
                except ArtifactError as exc:
                    raise ToolError(f"standalone model artifact rejected: {exc}") from None
                artifact_digest = str(train_out["artifact_digest"])
                manifest = train_out["manifest"]
                trainer_label = f"custom:{trainer_ref}"
                device_used = _normalize_device_used(
                    train_out.get("device_used")
                    or manifest.get("device_used")
                    or (manifest.get("metrics") or {}).get("device_used")
                ) or "cpu"
                inference_track = str(
                    train_out.get("inference_track")
                    or manifest.get("inference_track")
                    or "builtin"
                )
                has_model_def = bool(train_out.get("has_model_def") or manifest.get("model_def_file"))

            art_store = self._artifact_store()
            try:
                verified = art_store.verify(
                    artifact_digest,
                    allowed_tasks=train_task_ids,
                    require_prefix_stage=True,
                )
            except ArtifactError as exc:
                raise ToolError(f"trained artifact failed verification: {exc}") from None
            manifest = verified["manifest"]
            train_succeeded = True
        except Cancelled:
            raise
        except Exception as exc:
            err_summary = " ".join(str(exc).split())[:600]
            is_timeout = train_timed_out or isinstance(exc, TimeoutError)
            fail_body: dict[str, Any] = {
                "generation": self.generation,
                "name": clean_name,
                "kind": clean_kind,
                "trainer": trainer_label,
                "error": err_summary,
                "timed_out": is_timeout,
                "seconds": round(time.monotonic() - started, 2),
                **({"parent_artifact_digest": clean_parent} if clean_parent else {}),
                **({"optimization_note": clean_opt_note} if clean_opt_note else {}),
                **({"config": cfg_dict} if cfg_dict else {}),
                **({"relay_stage": self.relay_stage} if self.relay_stage is not None else {}),
            }
            with contextlib.suppress(Exception):
                self.event("evolver_model_train_failed", fail_body)
            raise
        finally:
            if not train_succeeded:
                with contextlib.suppress(Exception):
                    self.model_context.refund_train_budget(1)

        # Evaluate strictly out-of-sample on calibration_pre and calibration_uq (+ counterfactual probes if present).
        # Auto-evaluate built-in trainers, Track-1 .onnx, Track-2 model_def.py, and standard runnable formats;
        # raw bespoke .npz/.safetensors without model_def.py stay ready for load_artifact_tensors() unless opted in.
        alias = self._safe_alias(clean_name, prefix="artifact")
        wf_name = str(manifest.get("weights_file") or "")
        wf_suffix = Path(wf_name).suffix.lower() if wf_name else ""
        raw_ts = manifest.get("tensor_schema")
        tensor_keys = set(raw_ts.keys()) if isinstance(raw_ts, Mapping) else set()
        standard_custom_format = (
            inference_track in ("onnx", "sandbox_py")
            or has_model_def
            or wf_suffix in (".onnx", ".cbm", ".ubj", ".lgb")
            or "ridge_w" in tensor_keys
        )
        run_auto_eval = is_builtin_trainer or standard_custom_format or bool(f_schema.get("generic_probe", False))
        active_eval_benches = self._fast_benches() if eval_scope_norm == "fast" else self._all_benches()
        tasks_have_probes = any(bool(getattr(b.task, "probes", None)) for b in active_eval_benches)
        eval_result: dict[str, Any]
        if run_auto_eval:
            with self._screen_lock:
                folder = self.root / "checks" / f"art-eval-{self._next():03d}"
                tpl_dir = folder / "template"
                try:
                    use_custom_track_tpl = (
                        inference_track == "sandbox_py"
                        or has_model_def
                        or (
                            not is_builtin_trainer
                            and inference_track == "onnx"
                            and str(resolved_schema.get("input_mode") or "").strip().lower() != "tabular"
                        )
                    )
                    if use_custom_track_tpl:
                        task_specs = [
                            it.get("spec")
                            for it in train_data
                            if isinstance(it, Mapping) and isinstance(it.get("spec"), Mapping)
                        ]
                        default_ctx_len = (
                            min(48, _dynamic_context_length(task_specs))
                            if inference_track == "onnx"
                            else _dynamic_context_length(task_specs)
                        )
                        raw_ctx_len = resolved_schema.get(
                            "context_length", cfg_dict.get("context_length", default_ctx_len)
                        )
                        ctx_len = (
                            int(raw_ctx_len)
                            if isinstance(raw_ctx_len, int) and not isinstance(raw_ctx_len, bool)
                            else default_ctx_len
                        )
                        self._render_custom_artifact_probe_template(
                            tpl_dir,
                            artifact_digest,
                            clean_kind,
                            alias,
                            context_length=ctx_len,
                            include_values_alias=(inference_track != "onnx"),
                            control_blind=eff_control_blind,
                        )
                    else:
                        self._render_artifact_probe_template(
                            tpl_dir,
                            artifact_digest,
                            clean_kind,
                            alias,
                            is_sequence=is_sequence,
                            channel_independent=channel_independent,
                            feature_schema=resolved_schema,
                        )
                    with self._suppress_inner_model_telemetry():
                        eval_result = self._evaluate_probe_template(
                            tpl_dir,
                            label=f"artifact:{clean_name}",
                            scope=eval_scope_norm,
                            run_probes=tasks_have_probes,
                            evaluate_blend_gates=True,
                        )
                    if (
                        eval_result.get("status") not in ("ok", "budget_capped")
                        and not eval_result.get("task_diagnostics")
                    ):
                        task_errs = {
                            tid: (
                                t_info.get("errors")
                                or t_info.get("error")
                                or t_info.get("stderr")
                                or t_info.get("status")
                            )
                            for tid, t_info in (eval_result.get("tasks") or {}).items()
                            if isinstance(t_info, Mapping)
                            and t_info.get("status") is not None
                            and t_info.get("status") != "ok"
                        }
                        if task_errs:
                            eval_result["task_diagnostics"] = task_errs
                except Cancelled:
                    raise
                except Exception as exc:
                    eval_result = {
                        "status": "eval_unavailable",
                        "scope": eval_scope_norm,
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:1200],
                        "note": (
                            "制品已保存，自动 OOF 探测未能直接推理"
                            f"（可用 load_artifact_tensors 或自定义 predictor 推理）："
                            f"{type(exc).__name__}: {exc}"
                        ),
                    }
                finally:
                    shutil.rmtree(folder, ignore_errors=True)
        else:
            eval_result = {
                "status": "custom_artifact_ready",
                "scope": eval_scope_norm,
                "note": (
                    "自定义张量制品已通过无 pickle / SHA-256 校验并入库；"
                    "若需自动 OOF 与反事实探针评测，请导出 Track-1 `.onnx` 或 "
                    "Track-2 `model_def.py` + `.safetensors`/`.npz`，"
                    "否则可在候选 template/predictor.py 中按你的特征契约调用 "
                    "ecogym_models.load_artifact_tensors(digest) "
                    "并用 screen_templates 评估严格样本外得分。"
                ),
            }

        elapsed = round(time.monotonic() - started, 2)
        self._record_model_telemetry(seconds=elapsed, device=device_used)
        eval_metrics: dict[str, Any] = {
            k: eval_result[k]
            for k in (
                "mean", "gain", "pre_mean", "pre_gain",
                "walk_forward_gain", "err_corr", "blend_w", "blend_pre_gain",
                "blend_uq_gain", "blend_uq_score", "blend_wf_gain",
                "blend_ref_version", "blend_ref_digest", "blend_ref_score",
                "frontier_err_corr", "frontier_blend_w", "frontier_blend_pre_gain",
                "frontier_blend_uq_gain", "frontier_blend_uq_score", "frontier_blend_wf_gain",
                "frontier_blend_probe_pass_rate", "frontier_blend_diagnostic_violation_rate",
                "masked_blend_diagnostic_violation_rate", "frontier_masked_blend_diagnostic_violation_rate",
            )
            if k in eval_result
        }
        eval_metrics["device_used"] = device_used
        eval_metrics["inference_track"] = inference_track
        eval_metrics["control_blind"] = eff_control_blind
        mt_err_count = int(eval_result.get("model_tool_error_count") or 0)
        mt_errors = [
            str(err_s).strip()
            for err_s in (eval_result.get("model_tool_errors") or ())
            if str(err_s).strip()
        ][:5]
        mt_last_err = str(eval_result.get("last_model_tool_error") or "").strip()
        if mt_err_count > 0:
            eval_metrics["model_tool_error_count"] = mt_err_count
            if mt_errors:
                eval_metrics["model_tool_errors"] = mt_errors
            if mt_last_err:
                eval_metrics["last_model_tool_error"] = mt_last_err
        if has_model_def:
            eval_metrics["model_def_file"] = str(manifest.get("model_def_file") or "model_def.py")
        blend_uq_score = finite_float(eval_result.get("blend_uq_score"))
        if blend_uq_score is not None:
            blend_uq_score = round(blend_uq_score, 4)
            eval_metrics["blend_uq_score"] = blend_uq_score
        blend_probe_pass_rate = finite_float(eval_result.get("blend_probe_pass_rate"))
        if blend_probe_pass_rate is not None:
            blend_probe_pass_rate = round(blend_probe_pass_rate, 4)
            eval_metrics["blend_probe_pass_rate"] = blend_probe_pass_rate
        blend_diagnostic_violation_rate = finite_float(eval_result.get("blend_diagnostic_violation_rate"))
        if blend_diagnostic_violation_rate is not None:
            blend_diagnostic_violation_rate = round(blend_diagnostic_violation_rate, 6)
            eval_metrics["blend_diagnostic_violation_rate"] = blend_diagnostic_violation_rate
        masked_blend_diagnostic_violation_rate = finite_float(
            eval_result.get("masked_blend_diagnostic_violation_rate")
        )
        if masked_blend_diagnostic_violation_rate is not None:
            masked_blend_diagnostic_violation_rate = round(masked_blend_diagnostic_violation_rate, 6)
            eval_metrics["masked_blend_diagnostic_violation_rate"] = masked_blend_diagnostic_violation_rate
        if eff_control_blind:
            eval_result["standalone_action_probes_na"] = True
            eval_metrics["standalone_action_probes_na"] = True
            eval_metrics["standalone_probe_note"] = (
                "control_blind=True: standalone action probes are N/A; "
                "evaluate integration by blend_uq_score, blend_probe_pass_rate, "
                "and masked_blend_diagnostic_violation_rate"
            )
            eval_result["standalone_probe_note"] = eval_metrics["standalone_probe_note"]
        probes_agg = eval_result.get("probes")
        if isinstance(probes_agg, Mapping):
            raw_pr = probes_agg.get("pass_rate")
            if isinstance(raw_pr, (int, float)) and not isinstance(raw_pr, bool):
                eval_metrics["probe_pass_rate"] = round(float(raw_pr), 4)
            if probes_agg.get("passed") is not None:
                eval_metrics["probe_passed"] = bool(probes_agg["passed"])
            if isinstance(probes_agg.get("evaluated_tasks"), int):
                eval_metrics["probe_evaluated_tasks"] = int(probes_agg["evaluated_tasks"])
        probe_status = str(eval_result.get("status") or "")
        compact_task_diag, eval_error_summary = _summarize_eval_diagnostics(eval_result)
        if probe_status == "ok":
            eval_metrics["status"] = "ok"
        elif probe_status == "custom_artifact_ready":
            eval_metrics["status"] = "ready"
            eval_metrics["probe_status"] = "custom_artifact_ready"
        elif not is_builtin_trainer:
            # Never poison a verified custom artifact's manifest with status="failed" when the auto probe mismatches.
            eval_metrics["status"] = "ready"
            eval_metrics["probe_status"] = "eval_unavailable"
        elif probe_status:
            eval_metrics["status"] = probe_status
        if compact_task_diag:
            eval_metrics["task_diagnostics"] = compact_task_diag
        if eval_error_summary and probe_status not in ("ok", "custom_artifact_ready"):
            eval_metrics["eval_error"] = eval_error_summary
        if "mean" in eval_result:
            eval_metrics["calibration_uq_mean"] = eval_result["mean"]
        if "pre_mean" in eval_result:
            eval_metrics["calibration_pre_mean"] = eval_result["pre_mean"]
        if eval_metrics:
            with contextlib.suppress(ArtifactError, OSError):
                manifest = art_store.update_metrics(artifact_digest, eval_metrics)

        event_body = {
            "generation": self.generation,
            "name": clean_name,
            "kind": clean_kind,
            "trainer": trainer_label,
            "artifact_digest": artifact_digest,
            "digest": artifact_digest,
            "weights_file": manifest.get("weights_file"),
            "device_used": device_used,
            "inference_track": inference_track,
            **({"model_def_file": manifest.get("model_def_file") or "model_def.py"} if has_model_def else {}),
            **(
                {"extra_files": sorted(manifest["extra_files"].keys())}
                if isinstance(manifest.get("extra_files"), Mapping) and manifest.get("extra_files")
                else {}
            ),
            **(
                {"tensor_schema": manifest["tensor_schema"]}
                if isinstance(manifest.get("tensor_schema"), Mapping) and manifest.get("tensor_schema")
                else {}
            ),
            "max_stage": MAX_STAGE_STANDALONE,
            "train_tasks": train_task_ids,
            "config": dict(manifest.get("config") or cfg_dict),
            "feature_schema": resolved_schema,
            **({"parent_artifact_digest": clean_parent} if clean_parent else {}),
            **({"optimization_note": clean_opt_note} if clean_opt_note else {}),
            **(
                {
                    "has_trainer_source": True,
                    "trainer_source_sha256": manifest["trainer_source_sha256"],
                }
                if manifest.get("trainer_source_file") and manifest.get("trainer_source_sha256")
                else {}
            ),
            "seconds": elapsed,
            "eval_scope": eval_scope_norm,
            "metrics": dict(manifest.get("metrics") or eval_metrics),
            **(
                {"eval_error": eval_error_summary}
                if eval_error_summary and probe_status not in ("ok", "custom_artifact_ready")
                else {}
            ),
            **({"task_diagnostics": compact_task_diag} if compact_task_diag else {}),
            **({"model_tool_error_count": mt_err_count} if mt_err_count > 0 else {}),
            **({"model_tool_errors": mt_errors} if mt_err_count > 0 and mt_errors else {}),
            **({"last_model_tool_error": mt_last_err} if mt_err_count > 0 and mt_last_err else {}),
            "train_budget_remaining": int(remaining_budget),
            **(
                {"acquired_models": manifest["acquired_models"]}
                if isinstance(manifest.get("acquired_models"), list) and manifest.get("acquired_models")
                else (
                    {"acquired_models": train_out["acquired_models"]}
                    if isinstance(train_out.get("acquired_models"), list) and train_out.get("acquired_models")
                    else {}
                )
            ),
            **(
                {"acquired_packages": manifest["acquired_packages"]}
                if isinstance(manifest.get("acquired_packages"), list) and manifest.get("acquired_packages")
                else (
                    {"acquired_packages": train_out["acquired_packages"]}
                    if isinstance(train_out.get("acquired_packages"), list) and train_out.get("acquired_packages")
                    else {}
                )
            ),
            **({"relay_stage": self.relay_stage} if self.relay_stage is not None else {}),
        }
        with contextlib.suppress(Exception):
            self.event("evolver_model_trained", event_body)
        # Keep in-session evidence/model_artifacts.md up to date with control_blind, blend & eval diagnostics.
        ev_dir = self.work / "evidence"
        if ev_dir.is_dir():
            meta_bits = [
                f"digest=`{artifact_digest[:16]}`",
                f"trainer=`{trainer_label}`",
                f"control_blind=`{str(eff_control_blind).lower()}`",
            ]
            if eff_control_blind:
                meta_bits.append("standalone_action_probes=`N/A(control_blind)`")
            if eval_metrics.get("probe_status"):
                meta_bits.append(f"probe_status=`{eval_metrics['probe_status']}`")
            if eval_result.get("blend_ref_version"):
                meta_bits.append(f"blend_ref=`{eval_result['blend_ref_version']}`")
            if "blend_w" in eval_result and finite_float(eval_result.get("blend_w")) is not None:
                meta_bits.append(f"blend_w=`{float(eval_result['blend_w']):.2f}`")
            if blend_uq_score is not None:
                meta_bits.append(f"blend_uq_score=`{blend_uq_score:+.4f}`")
            if "blend_uq_gain" in eval_result and finite_float(eval_result.get("blend_uq_gain")) is not None:
                meta_bits.append(f"blend_uq=`{float(eval_result['blend_uq_gain']):+.4f}`")
            f_blend_gain = finite_float(eval_result.get("frontier_blend_uq_gain"))
            if "frontier_blend_uq_gain" in eval_result and f_blend_gain is not None:
                meta_bits.append(f"frontier_blend_uq=`{f_blend_gain:+.4f}`")
            if blend_probe_pass_rate is not None:
                meta_bits.append(f"blend_probe_pass_rate=`{blend_probe_pass_rate:.4f}`")
            if blend_diagnostic_violation_rate is not None:
                meta_bits.append(f"blend_diagnostic_violation_rate=`{blend_diagnostic_violation_rate:.6f}`")
            if masked_blend_diagnostic_violation_rate is not None:
                meta_bits.append(
                    f"masked_blend_diagnostic_violation_rate=`{masked_blend_diagnostic_violation_rate:.6f}`"
                )
            if eval_error_summary and probe_status not in ("ok", "custom_artifact_ready"):
                meta_bits.append(f"eval_error=`{eval_error_summary[:220]}`")
            if mt_err_count > 0:
                meta_bits.append(f"model_tool_error_count=`{mt_err_count}`")
                if mt_last_err:
                    meta_bits.append(f"last_model_tool_error=`{mt_last_err[:180]}`")
                elif mt_errors:
                    meta_bits.append(f"model_tool_errors=`{'; '.join(mt_errors)[:180]}`")
            note_line = f"- **本代新训 `{clean_name}`**：" + "，".join(meta_bits) + "\n"
            md_lock = getattr(self, "_acquire_md_lock", None)
            with (
                md_lock if md_lock is not None else contextlib.nullcontext(),
                contextlib.suppress(OSError),
            ):
                art_md = ev_dir / "model_artifacts.md"
                if art_md.is_file():
                    existing = art_md.read_text(encoding="utf-8")
                    if "## 本代新增独立模型制品" not in existing:
                        existing = existing.rstrip() + "\n\n## 本代新增独立模型制品\n\n"
                    content = existing + note_line
                else:
                    content = "# 独立训练模型制品汇总（Mode B）\n\n## 本代新增独立模型制品\n\n" + note_line
                fd, tmp_name = tempfile.mkstemp(prefix=".model_artifacts.", suffix=".tmp", dir=str(ev_dir))
                tmp_path = Path(tmp_name)
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as fh:
                        fh.write(content)
                    os.replace(tmp_path, art_md)
                except BaseException:
                    with contextlib.suppress(OSError):
                        tmp_path.unlink(missing_ok=True)
                    raise

        snippet = {
            "schema": MODEL_TOOLS_MANIFEST_SCHEMA,
            "artifacts": [{"alias": alias, "digest": artifact_digest, "kind": clean_kind}],
        }
        return {
            "ok": True,
            "artifact_digest": artifact_digest,
            "manifest": manifest,
            "device_used": device_used,
            "inference_track": inference_track,
            "control_blind": eff_control_blind,
            **({"standalone_action_probes_na": True} if eff_control_blind else {}),
            **({"blend_uq_score": blend_uq_score} if blend_uq_score is not None else {}),
            "blend_probe_pass_rate": blend_probe_pass_rate,
            "blend_diagnostic_violation_rate": blend_diagnostic_violation_rate,
            **(
                {"masked_blend_diagnostic_violation_rate": masked_blend_diagnostic_violation_rate}
                if masked_blend_diagnostic_violation_rate is not None
                else {}
            ),
            **({"contract_dry_run": train_out["contract_dry_run"]} if train_out.get("contract_dry_run") else {}),
            "max_stage": MAX_STAGE_STANDALONE,
            "train_tasks": train_task_ids,
            "seconds": elapsed,
            "train_budget_remaining": int(remaining_budget),
            **({"model_tool_error_count": mt_err_count} if mt_err_count > 0 else {}),
            **({"model_tool_errors": mt_errors} if mt_err_count > 0 and mt_errors else {}),
            **({"last_model_tool_error": mt_last_err} if mt_err_count > 0 and mt_last_err else {}),
            "evaluation": eval_result,
            "model_tools_snippet": snippet,
            "naming_reminder": (
                "请在 template/model_tools.json 中始终使用领域无关的 alias 标识符（满足 term_problems 校验）；"
                "跨任务独立制品应基于列无关/角色投影特征或通道独立时序输入，以泛化到未见留出任务。"
            ),
            **self._clock_hint(with_reminders=True),
        }

    def note(self, kind: str, text: str) -> dict[str, Any]:
        self._open()
        if kind not in NOTE_KINDS:
            raise ToolError(f"kind must be one of {NOTE_KINDS}")
        self.event("evolver_note", {"generation": self.generation, "kind": kind, "text": str(text)[:4000],
                                    "at_unix": time.time()})
        return {"recorded": True, **self._clock_hint(with_reminders=True)}

    def ask_expert(self, question: str, context: str = "") -> dict[str, Any]:
        self._open()
        self.event("expert_question", {"generation": self.generation, "question": str(question)[:4000],
                                       "context": str(context)[:4000], "at_unix": time.time()})
        return {"recorded": True, **self._clock_hint(), "message": "已转给专家；不会立即回答，请继续工作。"}

    def collect(self) -> list[dict[str, Any]]:
        """The host's own final check of every candidate (after the session); valid ones are stored."""

        self.closing.set()  # no tool of the session runs alongside
        inspect_timeout = (
            COLLECT_INSPECT_TIMEOUT_SECONDS_MODELS
            if self._model_tools_enabled()
            else COLLECT_INSPECT_TIMEOUT_SECONDS
        )
        self._scalar_only.clear()  # recompute from final directories so stale interactive checks never poison siblings
        self._template_sigs.clear()
        self._template_digests.clear()
        self._template_means.clear()
        self._checked_template_digests.clear()
        self._checked_template_families.clear()
        self._checked_template_sigs.clear()
        found = []
        try:
            for name in self.names:
                if self.cancel is not None and self.cancel.is_set():
                    raise Cancelled("the run was cancelled")
                cand_cancel = _DeadlineCancel(parent=self.cancel, timeout_s=inspect_timeout)
                self._judge_cancel = cand_cancel
                try:
                    result, staging = self.inspect(name)
                except Cancelled:
                    if self.cancel is not None and self.cancel.is_set():
                        raise
                    result = {
                        "name": name,
                        "ok": False,
                        "status": "invalid",
                        "template_only": False,
                        "problems": [
                            f"会话结束后终检候选 {name} 超出硬超时上限（{inspect_timeout:.0f}s），"
                            "已中止终检以防挂死。"
                        ],
                        "warnings": [],
                        "changes": [],
                        "collect_timed_out": True,
                    }
                    staging = None
                if (not result["ok"] and result.get("status") in ("invalid", "unchanged", "duplicate")
                        and name in self._validated and (self.root / "validated" / name).is_dir()):
                    target = self.work / "candidates" / name
                    with contextlib.suppress(HarnessError, OSError):
                        _remove_path(target)
                        copy_tree(self.root / "validated" / name, target)
                        prop_path = self.work / "proposals" / f"{name}.md"
                        saved_prop = self.root / "validated" / f"{name}.proposal.md"
                        if (
                            len(_proposal_body_text(_read_text(prop_path, PROPOSAL_LIMIT))) < PROPOSAL_MIN
                            and saved_prop.is_file()
                        ):
                            shutil.copyfile(saved_prop, prop_path)
                        restore_cancel = _DeadlineCancel(parent=self.cancel, timeout_s=inspect_timeout)
                        self._judge_cancel = restore_cancel
                        try:
                            restored, restored_staging = self.inspect(name)
                        except Cancelled:
                            if self.cancel is not None and self.cancel.is_set():
                                raise
                            restored, restored_staging = {"ok": False}, None
                        if restored["ok"]:
                            restored["warnings"] = [
                                *restored.get("warnings", []),
                                "会话结束时工作区处于未完成、报错或终检超时状态，宿主已自动回滚至本会话最近一次通过 "
                                "check_candidate 的健康快照。",
                            ]
                            restored["restored_snapshot"] = True
                            result, staging = restored, restored_staging
                if self.method_records:
                    records = [item for item in self.method_records if item["candidate"] == name]
                    if records:
                        result["method_research"] = records
                if result["ok"] and staging is not None:
                    ref_sums = self._ref_summaries(name)
                    if result["summary"].strip() in ref_sums:
                        auto_sum = _synthesize_summary(
                            result.get("proposal", ""),
                            result.get("changes", ()),
                            forbidden=self.forbidden,
                            ref_summaries=ref_sums,
                        )
                        if auto_sum and auto_sum not in ref_sums:
                            loaded_pre = Harness.load(staging)
                            write_meta(
                                staging,
                                name=loaded_pre.name,
                                parent=loaded_pre.parent,
                                author=loaded_pre.author,
                                summary=auto_sum,
                                agent=loaded_pre.agent,
                            )
                            reloaded = Harness.load(staging)
                            result["summary"] = reloaded.summary
                            result["digest"] = reloaded.digest
                            baseline_dir = staging.parent / "baseline"
                            if baseline_dir.is_dir():
                                result["changes"] = diff(baseline_dir, staging)
                            if _PLACEHOLDER_MARKER in str(result.get("proposal") or ""):
                                result["proposal"] = placeholder_proposal(
                                    name, reloaded.summary, result["changes"], self.bases.get(name)
                                )
                            result["warnings"] = [w for w in result.get("warnings", []) if w != _STALE_SUMMARY_WARN]
                            result["auto_summary"] = True
                    if records := result.get("method_research"):
                        template_id = template_digest(staging / "template")
                        for item in records:
                            item["exact_probed_template"] = any(
                                probe.get("template_digest") == template_id and probe["source"] == item["source"]
                                and (not item["digest"] or probe["method"]["digest"] == item["digest"])
                                for probe in self.method_probes)
                    stored = store(Harness.load(staging))
                    result["digest"] = stored.digest
                    result["harness"] = stored
                found.append(result)
        finally:
            self._judge_cancel = self.cancel
        edits = {result["name"]: self._edits[result["name"]] for result in found
                 if result["ok"] and result["name"] in self._edits}  # every directory final: the overlap is exact
        accepted_names: list[str] = []
        accepted_scalar = False
        accepted_sigs: dict[tuple[str, ...], str] = {}
        for result in found:
            name = result["name"]
            if not result["ok"] or name not in edits:
                if (
                    result.get("cold_start_prose_only")
                    and result.get("status") == "invalid"
                    and name in self._edits
                    and accepted_names
                ):
                    prior_edits = {prev: edits[prev] for prev in accepted_names if prev in edits}
                    hard_overlap = (
                        self.overlap_problems(name, {**prior_edits, name: self._edits[name]}, use_collected=True)
                        if prior_edits else []
                    )
                    if hard_overlap:
                        result["status"] = "duplicate"
                        result["problems"] = [*result.get("problems", []), *hard_overlap]
                continue
            if self.stagnant_rounds >= 1 and len(self.names) >= 2 and result.get("scalar_only") and accepted_scalar:
                result["ok"] = False
                result["status"] = "invalid"
                result["problems"] = [
                    *result.get("problems", []),
                    f"已连续 {self.stagnant_rounds} 代未采纳，禁止多个候选均仅微调数值常数："
                    "请将本候选改为结构性改动（新增物理/统计特征、引入异构模型族，或优化技能/钩子/流程）。",
                ]
                result.pop("harness", None)
                continue
            sig = self._template_sigs.get(name)
            if sig is not None and sig in accepted_sigs:
                twin = accepted_sigs[sig]
                result["ok"] = False
                result["status"] = "duplicate"
                result["problems"] = [
                    *result.get("problems", []),
                    f"候选 {name} 与 {twin} 均仅修改模板，且在全部训练任务本地检验期上的逐时刻预测完全一致；"
                    "已跳过重复候选以保护同一代 Bonferroni 检验力。",
                ]
                result.pop("harness", None)
                continue
            clonal_msg = self._clonal_sibling_problem(name, accepted_names)
            if clonal_msg is not None:
                result["ok"] = False
                result["status"] = "duplicate"
                result["problems"] = [*result.get("problems", []), clonal_msg]
                result.pop("harness", None)
                continue
            prior_edits = {prev: edits[prev] for prev in accepted_names}
            hard_overlap = (
                self.overlap_problems(name, {**prior_edits, name: edits[name]}, use_collected=True)
                if prior_edits else []
            )
            if hard_overlap:
                result["ok"] = False
                result["status"] = "duplicate"
                result["problems"] = [*result.get("problems", []), *hard_overlap]
                result.pop("harness", None)
                continue
            accepted_names.append(name)
            if result.get("scalar_only"):
                accepted_scalar = True
            if sig is not None:
                accepted_sigs[sig] = name
        final_edits = {name: edits[name] for name in accepted_names}
        for result in found:
            if result["name"] in final_edits:
                result["warnings"] = [
                    *result.get("warnings", []),
                    *self.similar(result["name"], final_edits, use_collected=True),
                ]
        return found


FOLLOW_UP_SHARE = 0.5  # an evolver that ends with more than this share of its time left gets one follow-up session


def evolver_follow_up(*, deadline: float, minutes: float, widest: Sequence[str] | None,
                      deadline_fn: Callable[[], float | None] | None = None,
                      ) -> Callable[[int, str], str | None]:
    """The prompt of the one follow-up an evolver gets when it ends early: read the two sessions of the widest
    contrast, then keep or revise the candidates.

    Evolvers end early, like the inner agents (2026-11-01: 271 s and 278 s of 15 minutes), and neither of those
    sessions opened a single transcript although both read ``contrasts.md`` and the instructions asked for it.
    The raw sessions are what Meta-Harness found a proposer needs most, so the spare time goes to them."""

    def ask(n: int, reply: str) -> str | None:
        current_dl = float(dl) if (deadline_fn is not None and (dl := deadline_fn()) is not None) else deadline
        left = current_dl - clock.now()
        if n > 1 or not widest or left < FOLLOW_UP_SHARE * minutes * 60:
            return None
        best, worst = widest
        return "\n".join([
            f"这是同一个评审会话的第 2 段。上一段已经结束，但还剩约 {left / 60:.0f} 分钟（共 {minutes:g} 分钟）；"
            "候选目录、提案和检查结果都还在，用 task_info 查看。",
            f"请先对照 `evidence/{best}`（好回合）和 `evidence/{worst}`（差回合）：它们是 `evidence/contrasts.md` 里"
            "差距最大的一组，同一版 Harness、同一个任务。看两个智能体在哪一步做了不同的选择、各自把时间花在哪里、"
            "差回合为什么没有做对。",
            "然后判断候选要不要据此修改：要改就改，并重新用 check_candidate 检查；不需要改就不要改。"
            "注意：若已有候选通过 `check_candidate` 且 `template_only: true`（仅修改 `template/`），"
            "复盘总结请优先用 `note` 工具记录，切勿为了补充少量经验而随意编辑候选目录里的 "
            "`memory/lessons.md` 或 `instructions.md`——改动非 `template/` 文件会破坏纯模板快速通道资格，"
            "使原本秒级完成的模板验证退回高成本全量智能体回合；仅当确认必须改动指令/流程且收益明确时再改。",
            "最终回复里先写一段你从这两份会话记录里看到的差别，再写各候选的方向、依据和预期。",
            "", "上一段会话的最终回复（节选）：", "", reply.strip()[-1500:] or "（没有）",
        ])

    return ask


TEMPLATE_DROP = 0.02  # a changed template this far below the incumbent's on a task's check gets a warning
TEMPLATE_FLOOR = -0.2  # ... and one this far below the naive baseline gets one whatever the incumbent scored
TEMPLATE_SLOW_TASK_SECONDS = 25.0  # local check single-task runtime above which throughput warning fires
DEAD_HORIZON_SKILL_EPS = 1e-4  # |skill| below this across every cell/task of a horizon flags silent fallback


def _dead_horizons(reports: Mapping[str, Mapping[str, Any]], *, eps: float = DEAD_HORIZON_SKILL_EPS) -> list[int]:
    """Horizons whose cells are all near-zero across every ok task while at least one other horizon is active."""

    by_horizon: dict[int, list[float]] = {}
    for report in reports.values():
        if report.get("status") != "ok":
            continue
        for cell in report.get("cells") or ():
            if not isinstance(cell, Mapping):
                continue
            _, sep, h_text = str(cell.get("cell", "")).rpartition("@")
            if not sep or not h_text.isdigit():
                continue
            val = cell.get("objective")
            if val is None:
                val = cell.get("skill")
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                by_horizon.setdefault(int(h_text), []).append(abs(float(val)))
    if len(by_horizon) < 2:
        return []
    dead = [h for h, vals in sorted(by_horizon.items()) if vals and max(vals) < eps]
    if len(dead) == len(by_horizon):
        return []  # all-zero template is already flagged by the existing all-cells-zero warning
    return dead


_STDERR_NAN_WARN_RE = re.compile(
    r"(?:All-NaN\s+(?:slice|axis)|Mean\s+of\s+empty\s+slice|Degrees\s+of\s+freedom\s*<=\s*0"
    r"|invalid\s+value\s+encountered|divide\s+by\s+zero)",
    re.IGNORECASE,
)


def probe_future_sensitivity_warnings(
    benches: Sequence[Bench],
    program_dir: Path,
    stage: str,
    runtime: Runtime,
    *,
    limits: Limits | None = None,
    evals_map: Mapping[str, Any] | None = None,
    cancel: threading.Event | None = None,
    model_context: Any | None = None,
    max_tasks: int = 2,
    max_origins: int = 4,
) -> list[str]:
    """Black-box runtime check for unused known-future covariates (100% invariant to variable renaming).

    Perturbs ALL finite known-future columns simultaneously across a small sample of origins and measures
    ``max|Δy|`` across all targets and horizons. ``max|Δy| == 0`` proves the predictor ignores ``future``.
    """

    if not benches or not (program_dir / "predictor.py").is_file():
        return []
    if stage in SEALED_STAGES:
        raise PermissionError(f"future sensitivity probe cannot access sealed stage {stage}")
    eff_limits = limits or Limits()
    # Select up to 1 representative task per dataset group, capped at max_tasks
    selected: list[Bench] = []
    seen_groups: set[str] = set()
    for bench in benches:
        if not getattr(bench.task, "known_future_roles", ()):
            continue
        grp = str(getattr(bench.task, "dataset", "") or bench.task.id)
        if grp in seen_groups:
            continue
        seen_groups.add(grp)
        selected.append(bench)
        if len(selected) >= max(1, int(max_tasks)):
            break
    if not selected:
        return []

    unused_tasks: list[str] = []
    for bench in selected:
        if cancel is not None and cancel.is_set():
            break
        try:
            base_stream, _stage_data = stage_stream(bench, stage)
        except Exception:
            continue
        if not base_stream.future_columns or base_stream.stage_future is None:
            continue
        sf = np.asarray(base_stream.stage_future, dtype=np.float64)
        ask = np.asarray(base_stream.ask, dtype=np.int64)
        if sf.ndim != 3 or ask.size == 0:
            continue
        # Keep origins where stage_future has at least one finite entry
        valid_ask = [
            int(p) for p in ask
            if 0 <= int(p) < sf.shape[0] and bool(np.isfinite(sf[int(p)]).any())
        ]
        if not valid_ask:
            continue
        if len(valid_ask) > max_origins:
            idxs = np.linspace(0, len(valid_ask) - 1, num=max_origins, dtype=int)
            sample_ask = np.asarray([valid_ask[i] for i in dict.fromkeys(int(x) for x in idxs)], dtype=np.int64)
        else:
            sample_ask = np.asarray(valid_ask, dtype=np.int64)
        # Joint perturbation across ALL future columns by +max(col_std, 1.0)
        pert_sf = sf.copy()
        for ci in range(sf.shape[2]):
            col_vals = sf[:, :, ci]
            fin_mask = np.isfinite(col_vals)
            if not fin_mask.any():
                continue
            col_sd = float(np.std(col_vals[fin_mask]))
            delta = col_sd if (math.isfinite(col_sd) and col_sd > 1e-6) else 1.0
            pert_sf[fin_mask, ci] = col_vals[fin_mask] + delta

        spec = predictor_spec(bench)
        end_pos = int(sample_ask.max()) + 1
        base_ev = (evals_map or {}).get(bench.task.id)
        base_mat: np.ndarray | None = None
        if base_ev is not None and getattr(base_ev, "stage", None) is not None and base_ev.stage.name == stage:
            bpos = np.searchsorted(base_stream.time, base_ev.stage.time)
            if (
                bpos.size == base_ev.stage.size
                and bpos.size > 0
                and int(bpos.max()) < base_stream.time.size
                and np.array_equal(base_stream.time[bpos], base_ev.stage.time)
            ):
                pos_to_ei = {int(p): ei for ei, p in enumerate(bpos)}
                if all(int(p) in pos_to_ei for p in sample_ask):
                    src_arr = (
                        base_ev.raw_predicted
                        if getattr(base_ev, "raw_predicted", None) is not None
                        else base_ev.predicted
                    )
                    cell_lookup = {cell.key: ci for ci, cell in enumerate(base_ev.stage.cells)}
                    targets = bench.task.target_names
                    horizons = bench.task.horizons
                    mat = np.full((len(targets), len(horizons), sample_ask.size), np.nan, dtype=np.float64)
                    for si, sp in enumerate(sample_ask):
                        ei = pos_to_ei[int(sp)]
                        for ti, tgt in enumerate(targets):
                            for hi, h in enumerate(horizons):
                                ci = cell_lookup.get(f"{tgt}@{h}")
                                if ci is not None:
                                    mat[ti, hi, si] = float(src_arr[ci, ei])
                    base_mat = mat

        try:
            if base_mat is not None:
                sc_pert = ProbeScenario(ask=sample_ask, stage_future=pert_sf)
                if run_predictor is _REAL_RUN_PREDICTOR:
                    runs = run_predictor_scenarios(
                        program_dir,
                        base_stream,
                        [sc_pert],
                        spec,
                        runtime,
                        limits=eff_limits,
                        step=bench.frame.step,
                        cancel=cancel,
                        model_context=model_context,
                    )
                    pert_run = runs[0]
                else:
                    pert_stream = Stream(
                        stage=base_stream.stage,
                        columns=base_stream.columns,
                        fit_time=base_stream.fit_time,
                        fit_values=base_stream.fit_values,
                        time=base_stream.time[:end_pos],
                        values=base_stream.values[:end_pos],
                        ask=sample_ask,
                        future_columns=base_stream.future_columns,
                        fit_future=base_stream.fit_future,
                        stage_future=pert_sf[:end_pos],
                    )
                    pert_run = run_predictor(
                        program_dir,
                        pert_stream,
                        spec,
                        runtime,
                        limits=eff_limits,
                        step=bench.frame.step,
                        cancel=cancel,
                        model_context=model_context,
                    )
                if pert_run.status != "ok":
                    continue
                pert_mat = np.asarray(pert_run.predicted, dtype=np.float64)
            else:
                sc_base = ProbeScenario(ask=sample_ask, stage_future=sf)
                sc_pert = ProbeScenario(ask=sample_ask, stage_future=pert_sf)
                if run_predictor is _REAL_RUN_PREDICTOR:
                    runs = run_predictor_scenarios(
                        program_dir,
                        base_stream,
                        [sc_base, sc_pert],
                        spec,
                        runtime,
                        limits=eff_limits,
                        step=bench.frame.step,
                        cancel=cancel,
                        model_context=model_context,
                    )
                    base_run, pert_run = runs[0], runs[1]
                else:
                    s_base = Stream(
                        stage=base_stream.stage,
                        columns=base_stream.columns,
                        fit_time=base_stream.fit_time,
                        fit_values=base_stream.fit_values,
                        time=base_stream.time[:end_pos],
                        values=base_stream.values[:end_pos],
                        ask=sample_ask,
                        future_columns=base_stream.future_columns,
                        fit_future=base_stream.fit_future,
                        stage_future=sf[:end_pos],
                    )
                    s_pert = Stream(
                        stage=base_stream.stage,
                        columns=base_stream.columns,
                        fit_time=base_stream.fit_time,
                        fit_values=base_stream.fit_values,
                        time=base_stream.time[:end_pos],
                        values=base_stream.values[:end_pos],
                        ask=sample_ask,
                        future_columns=base_stream.future_columns,
                        fit_future=base_stream.fit_future,
                        stage_future=pert_sf[:end_pos],
                    )
                    base_run = run_predictor(
                        program_dir, s_base, spec, runtime, limits=eff_limits,
                        step=bench.frame.step, cancel=cancel, model_context=model_context,
                    )
                    pert_run = run_predictor(
                        program_dir, s_pert, spec, runtime, limits=eff_limits,
                        step=bench.frame.step, cancel=cancel, model_context=model_context,
                    )
                if base_run.status != "ok" or pert_run.status != "ok":
                    continue
                base_mat = np.asarray(base_run.predicted, dtype=np.float64)
                pert_mat = np.asarray(pert_run.predicted, dtype=np.float64)
        except Cancelled:
            raise
        except Exception:
            continue
        if base_mat.shape != pert_mat.shape:
            continue
        fin = np.isfinite(base_mat) & np.isfinite(pert_mat)
        if not fin.any():
            continue
        max_diff = float(np.max(np.abs(pert_mat[fin] - base_mat[fin])))
        if max_diff <= 1e-12:
            unused_tasks.append(bench.task.id)

    return _format_future_sensitivity_warning(unused_tasks)


def _format_future_sensitivity_warning(unused_tasks: Sequence[str]) -> list[str]:
    if not unused_tasks:
        return []
    shown = "、".join(f"`{t}`" for t in unused_tasks[:3])
    return [
        f"已知未来协变量未生效告警（黑盒联合扰动校验）：在 {shown} 上对全部已知未来列施加联合扰动后，"
        "全部目标与时距的预测变化 max|Δy|=0，表明模板未消费 `future` 参数或映射全部失效；"
        "请核查 `fit(history, future=...)` / `forecast(history, future=...)` 与 `spec['future_pairings']`。"
    ]


def _format_future_known_only_drop_warning(dropped_tasks: Sequence[str]) -> list[str]:
    if not dropped_tasks:
        return []
    shown = "、".join(f"`{t}`" for t in dropped_tasks[:3])
    return [
        f"⚠ 仅未来可见协变量被忽略告警（黑盒扰动校验）：在 {shown} 上对仅出现在 `future`"
        "（不在 `history.columns`）中的已知未来列施加扰动后，全部目标与时距的预测变化 max|Δy|=0；"
        "常见原因为误按 `history.columns` 统计覆盖率或过滤列导致外生预报特征被静默丢弃，"
        "请直接基于 `spec['known_future_columns']` 与 `future` 读取这些列。"
    ]


def _format_origin_mutation_warning(mutated_targets: Sequence[str]) -> list[str]:
    if not mutated_targets:
        return []
    shown = "、".join(f"`{t}`" for t in mutated_targets[:4])
    return [
        f"⚠ 预测起点非对称篡改告警（黑盒因果边界校验）：在 {shown} 上，当最近两步同步下移时预测随之锚定移动，"
        "但当仅预测起点 `y0` 发生单步大幅下跌时预测几乎不动（单边推理边界将真实急跌覆写回前值 `y[-1]`）；"
        "常见原因为 `fit()` 依赖前后邻点的去尖峰/清洗函数在 `forecast()` 无后继点时误伤真实状态突变，"
        "请移除该清洗逻辑或仅在严格因果双侧确认后处理。"
    ]


def _extract_cached_base_mat(
    bench: Bench,
    base_stream: Stream,
    stage: str,
    sample_ask: np.ndarray,
    evals_map: Mapping[str, Any] | None,
) -> np.ndarray | None:
    """Slice ``(n_targets, n_horizons, len(sample_ask))`` baseline predictions from ``evals_map`` if aligned."""

    base_ev = (evals_map or {}).get(bench.task.id)
    if base_ev is None or getattr(base_ev, "stage", None) is None or base_ev.stage.name != stage:
        return None
    bpos = np.searchsorted(base_stream.time, base_ev.stage.time)
    if not (
        bpos.size == base_ev.stage.size
        and bpos.size > 0
        and int(bpos.max()) < base_stream.time.size
        and np.array_equal(base_stream.time[bpos], base_ev.stage.time)
    ):
        return None
    pos_to_ei = {int(p): ei for ei, p in enumerate(bpos)}
    if not all(int(p) in pos_to_ei for p in sample_ask):
        return None
    src_arr = (
        base_ev.raw_predicted
        if getattr(base_ev, "raw_predicted", None) is not None
        else base_ev.predicted
    )
    cell_lookup = {cell.key: ci for ci, cell in enumerate(base_ev.stage.cells)}
    targets = bench.task.target_names
    horizons = bench.task.horizons
    mat = np.full((len(targets), len(horizons), sample_ask.size), np.nan, dtype=np.float64)
    for si, sp in enumerate(sample_ask):
        ei = pos_to_ei[int(sp)]
        for ti, tgt in enumerate(targets):
            for hi, h in enumerate(horizons):
                ci = cell_lookup.get(f"{tgt}@{h}")
                if ci is not None:
                    mat[ti, hi, si] = float(src_arr[ci, ei])
    return mat


def _probe_blackbox_integrity_warnings(
    benches: Sequence[Bench],
    program_dir: Path,
    stage: str,
    runtime: Runtime | None,
    *,
    limits: Limits | None = None,
    evals_map: Mapping[str, Any] | None = None,
    cancel: threading.Event | None = None,
    model_context: Any | None = None,
    max_tasks: int = 2,
    max_origins: int = 3,
    check_future_only: bool = True,
    check_origin_mutation: bool = True,
    skip_future_only_tasks: Iterable[str] = (),
) -> tuple[list[str], list[str]]:
    """Combined single-fit black-box runtime audit for (1) dropped ``future``-only columns and
    (2) asymmetric origin ``y0`` mutation at ``forecast()`` vs ``fit()``.

    100% domain-agnostic, affine-equivariant, and invariant to identifier obfuscation.
    """

    if stage in SEALED_STAGES:
        raise PermissionError(f"black-box integrity probe cannot access sealed stage {stage}")
    if runtime is None or not benches or not (program_dir / "predictor.py").is_file():
        return [], []
    if not check_future_only and not check_origin_mutation:
        return [], []
    eff_limits = limits or Limits()
    skip_fk = {str(t) for t in skip_future_only_tasks}

    # Select up to 1 representative task per dataset group, capped at max_tasks
    selected: list[Bench] = []
    seen_groups: set[str] = set()
    for bench in benches:
        grp = str(getattr(bench.task, "dataset", "") or bench.task.id)
        if grp in seen_groups:
            continue
        seen_groups.add(grp)
        selected.append(bench)
        if len(selected) >= max(1, int(max_tasks)):
            break
    if not selected:
        return [], []

    dropped_fk_tasks: list[str] = []
    mutated_targets: list[str] = []

    for bench in selected:
        if cancel is not None and cancel.is_set():
            break
        try:
            base_stream, _stage_data = stage_stream(bench, stage)
        except Exception:
            continue
        ask = np.asarray(base_stream.ask, dtype=np.int64)
        if ask.size == 0:
            continue
        spec = predictor_spec(bench)
        scenarios: list[ProbeScenario] = []
        fut_only_slot: tuple[int, int | None, np.ndarray, np.ndarray | None] | None = None
        mut_slot: tuple[
            int, int, int | None, np.ndarray, np.ndarray | None, dict[tuple[int, int], float]
        ] | None = None

        # 1) Future-known-only column drop scenario (columns in future_columns NOT in history columns)
        if (
            check_future_only
            and bench.task.id not in skip_fk
            and base_stream.future_columns
            and base_stream.stage_future is not None
        ):
            hist_cols = set(base_stream.columns)
            sf = np.asarray(base_stream.stage_future, dtype=np.float64)
            fut_only_idx = [ci for ci, fc in enumerate(base_stream.future_columns) if fc not in hist_cols]
            if sf.ndim == 3 and fut_only_idx:
                valid_fk_ask = [
                    int(p) for p in ask
                    if 0 <= int(p) < sf.shape[0] and bool(np.isfinite(sf[int(p), :, fut_only_idx]).any())
                ]
                if valid_fk_ask:
                    if len(valid_fk_ask) > max_origins:
                        idxs = np.linspace(0, len(valid_fk_ask) - 1, num=max_origins, dtype=int)
                        sample_fk = np.asarray(
                            [valid_fk_ask[i] for i in dict.fromkeys(int(x) for x in idxs)], dtype=np.int64
                        )
                    else:
                        sample_fk = np.asarray(valid_fk_ask, dtype=np.int64)
                    pert_sf = sf.copy()
                    for ci in fut_only_idx:
                        col_vals = sf[:, :, ci]
                        fin_mask = np.isfinite(col_vals)
                        if not fin_mask.any():
                            continue
                        col_sd = float(np.std(col_vals[fin_mask]))
                        delta_c = col_sd if (math.isfinite(col_sd) and col_sd > 1e-6) else 1.0
                        pert_sf[fin_mask, ci] = col_vals[fin_mask] + delta_c
                    base_mat_fk = _extract_cached_base_mat(bench, base_stream, stage, sample_fk, evals_map)
                    base_fk_idx: int | None = None
                    if base_mat_fk is None:
                        base_fk_idx = len(scenarios)
                        scenarios.append(ProbeScenario(ask=sample_fk, stage_future=sf))
                    pert_fk_idx = len(scenarios)
                    scenarios.append(ProbeScenario(ask=sample_fk, stage_future=pert_sf))
                    fut_only_slot = (pert_fk_idx, base_fk_idx, sample_fk, base_mat_fk)

        # 2) Asymmetric origin-y0 mutation scenario (single-step sharp drop at y0 vs 2-step sustained drop)
        if check_origin_mutation and base_stream.values is not None:
            vals = np.asarray(base_stream.values, dtype=np.float64)
            if vals.ndim == 2 and vals.shape[0] >= 4:
                seg_raw = getattr(base_stream, "segment_id", None)
                seg_arr = (
                    np.asarray(seg_raw, dtype=np.int64).ravel()
                    if seg_raw is not None and np.asarray(seg_raw).size == vals.shape[0]
                    else None
                )
                col_idx = {c: i for i, c in enumerate(base_stream.columns)}
                bounds_map = dict(spec.get("bounds") or {}) if isinstance(spec.get("bounds"), Mapping) else {}
                target_info: list[tuple[int, str, int, float, float | None]] = []
                for ti_ord, t_name in enumerate(bench.task.target_names):
                    ci = col_idx.get(t_name)
                    if ci is None or ci >= vals.shape[1]:
                        continue
                    col = vals[:, ci]
                    fin_col = col[np.isfinite(col)]
                    if fin_col.size < 8:
                        continue
                    t_sd = float(np.std(fin_col))
                    if not math.isfinite(t_sd) or t_sd <= 1e-6:
                        continue
                    b_ent = bounds_map.get(t_name)
                    lo_v: float | None = None
                    if isinstance(b_ent, Mapping):
                        lo_v = finite_float(b_ent.get("min"))
                    elif isinstance(b_ent, (list, tuple)) and len(b_ent) >= 1:
                        lo_v = finite_float(b_ent[0])
                    target_info.append((ti_ord, str(t_name), ci, t_sd, lo_v))
                if target_info:
                    # Pick well-spaced origins (>= 3 steps apart) where at least one target is smooth & inside bounds
                    cand_origins: list[int] = []
                    for raw_p in ask:
                        p = int(raw_p)
                        if p < 1 or p >= vals.shape[0]:
                            continue
                        if seg_arr is not None and (int(seg_arr[p]) < 0 or int(seg_arr[p - 1]) != int(seg_arr[p])):
                            continue
                        ok_any = False
                        for _ti, _tn, ci, t_sd, lo_v in target_info:
                            y0 = float(vals[p, ci])
                            y1 = float(vals[p - 1, ci])
                            if not (math.isfinite(y0) and math.isfinite(y1)):
                                continue
                            if abs(y0 - y1) > 1.0 * t_sd:
                                continue
                            if lo_v is not None and (min(y0, y1) - lo_v) < 2.5 * t_sd:
                                continue
                            ok_any = True
                            break
                        if ok_any:
                            cand_origins.append(p)
                    # Select up to max_origins well-spaced origins
                    spaced: list[int] = []
                    if cand_origins:
                        pick_pool = cand_origins
                        if len(pick_pool) > max_origins * 2:
                            idxs_m = np.linspace(0, len(pick_pool) - 1, num=max_origins * 2, dtype=int)
                            pick_pool = [pick_pool[i] for i in dict.fromkeys(int(x) for x in idxs_m)]
                        for p in pick_pool:
                            if not spaced or p - spaced[-1] >= 3:
                                spaced.append(p)
                                if len(spaced) >= max_origins:
                                    break
                    if spaced:
                        sample_mut = np.asarray(spaced, dtype=np.int64)
                        vals_drop1 = vals.copy()
                        vals_drop2 = vals.copy()
                        deltas_map: dict[tuple[int, int], float] = {}
                        for si, p in enumerate(spaced):
                            for ti_ord, _tn, ci, t_sd, lo_v in target_info:
                                y0 = float(vals[p, ci])
                                y1 = float(vals[p - 1, ci])
                                if not (math.isfinite(y0) and math.isfinite(y1)) or abs(y0 - y1) > 1.0 * t_sd:
                                    continue
                                if lo_v is not None:
                                    headroom = min(y0, y1) - lo_v
                                    if headroom < 2.5 * t_sd:
                                        continue
                                    delta_t = min(4.0 * t_sd, 0.9 * headroom)
                                else:
                                    delta_t = 4.0 * t_sd
                                if delta_t < 2.0 * t_sd:
                                    continue
                                vals_drop1[p, ci] = y0 - delta_t
                                vals_drop2[p - 1, ci] = y1 - delta_t
                                vals_drop2[p, ci] = y0 - delta_t
                                deltas_map[(ti_ord, si)] = delta_t
                        if deltas_map:
                            base_mat_mut = _extract_cached_base_mat(bench, base_stream, stage, sample_mut, evals_map)
                            base_mut_idx: int | None = None
                            if base_mat_mut is None:
                                base_mut_idx = len(scenarios)
                                scenarios.append(ProbeScenario(ask=sample_mut))
                            drop1_idx = len(scenarios)
                            scenarios.append(ProbeScenario(ask=sample_mut, stage_values=vals_drop1))
                            drop2_idx = len(scenarios)
                            scenarios.append(ProbeScenario(ask=sample_mut, stage_values=vals_drop2))
                            mut_slot = (drop1_idx, drop2_idx, base_mut_idx, sample_mut, base_mat_mut, deltas_map)

        if not scenarios:
            continue
        try:
            runs = run_predictor_scenarios(
                program_dir,
                base_stream,
                scenarios,
                spec,
                runtime,
                limits=eff_limits,
                step=bench.frame.step,
                cancel=cancel,
                model_context=model_context,
            )
        except Cancelled:
            raise
        except Exception:
            continue

        if fut_only_slot is not None:
            pert_fk_idx, base_fk_idx, _sample_fk, base_mat_fk = fut_only_slot
            pert_run = runs[pert_fk_idx]
            if pert_run.status == "ok":
                if base_mat_fk is None and base_fk_idx is not None and runs[base_fk_idx].status == "ok":
                    base_mat_fk = np.asarray(runs[base_fk_idx].predicted, dtype=np.float64)
                pert_mat_fk = np.asarray(pert_run.predicted, dtype=np.float64)
                if base_mat_fk is not None and base_mat_fk.shape == pert_mat_fk.shape:
                    fin_fk = np.isfinite(base_mat_fk) & np.isfinite(pert_mat_fk)
                    if fin_fk.any() and float(np.max(np.abs(pert_mat_fk[fin_fk] - base_mat_fk[fin_fk]))) <= 1e-12:
                        dropped_fk_tasks.append(bench.task.id)

        if mut_slot is not None:
            drop1_idx, drop2_idx, base_mut_idx, _sample_mut, base_mat_mut, deltas_map = mut_slot
            r1 = runs[drop1_idx]
            r2 = runs[drop2_idx]
            if r1.status == "ok" and r2.status == "ok":
                if base_mat_mut is None and base_mut_idx is not None and runs[base_mut_idx].status == "ok":
                    base_mat_mut = np.asarray(runs[base_mut_idx].predicted, dtype=np.float64)
                m1 = np.asarray(r1.predicted, dtype=np.float64)
                m2 = np.asarray(r2.predicted, dtype=np.float64)
                if (
                    base_mat_mut is not None
                    and base_mat_mut.shape == m1.shape == m2.shape
                    and m1.ndim == 3
                    and m1.shape[1] >= 1
                ):
                    by_ti: dict[int, list[tuple[int, float]]] = {}
                    for (ti_ord, si), dt in deltas_map.items():
                        by_ti.setdefault(ti_ord, []).append((si, dt))
                    for ti_ord, pairs_ti in sorted(by_ti.items()):
                        tested_cnt = 0
                        flagged_cnt = 0
                        for si, dt in pairs_ti:
                            bv = float(base_mat_mut[ti_ord, 0, si])
                            v1 = float(m1[ti_ord, 0, si])
                            v2 = float(m2[ti_ord, 0, si])
                            if not (math.isfinite(bv) and math.isfinite(v1) and math.isfinite(v2)):
                                continue
                            tested_cnt += 1
                            anchor_resp = (bv - v2) / dt
                            origin_resp = (bv - v1) / dt
                            if (
                                anchor_resp >= 0.40
                                and origin_resp <= min(0.28, 0.32 * anchor_resp)
                                and (anchor_resp - origin_resp) >= 0.40
                            ):
                                flagged_cnt += 1
                        if tested_cnt >= 1 and flagged_cnt >= max(1, (tested_cnt + 1) // 2):
                            t_name = bench.task.target_names[ti_ord]
                            mutated_targets.append(f"{bench.task.id}:{t_name}")

    return (
        _format_future_known_only_drop_warning(dropped_fk_tasks),
        _format_origin_mutation_warning(mutated_targets),
    )


def probe_future_known_only_drop_warnings(
    benches: Sequence[Bench],
    program_dir: Path,
    stage: str,
    runtime: Runtime | None,
    *,
    limits: Limits | None = None,
    evals_map: Mapping[str, Any] | None = None,
    cancel: threading.Event | None = None,
    model_context: Any | None = None,
    max_tasks: int = 2,
    max_origins: int = 3,
) -> list[str]:
    """Black-box runtime check detecting templates that completely ignore ``future``-only columns."""

    fk_warns, _ = _probe_blackbox_integrity_warnings(
        benches,
        program_dir,
        stage,
        runtime,
        limits=limits,
        evals_map=evals_map,
        cancel=cancel,
        model_context=model_context,
        max_tasks=max_tasks,
        max_origins=max_origins,
        check_future_only=True,
        check_origin_mutation=False,
    )
    return fk_warns


def probe_origin_mutation_warnings(
    benches: Sequence[Bench],
    program_dir: Path,
    stage: str,
    runtime: Runtime | None,
    *,
    limits: Limits | None = None,
    evals_map: Mapping[str, Any] | None = None,
    cancel: threading.Event | None = None,
    model_context: Any | None = None,
    max_tasks: int = 2,
    max_origins: int = 3,
) -> list[str]:
    """Black-box runtime check detecting asymmetric origin ``y0`` mutation at ``forecast()`` vs ``fit()``."""

    _, om_warns = _probe_blackbox_integrity_warnings(
        benches,
        program_dir,
        stage,
        runtime,
        limits=limits,
        evals_map=evals_map,
        cancel=cancel,
        model_context=model_context,
        max_tasks=max_tasks,
        max_origins=max_origins,
        check_future_only=False,
        check_origin_mutation=True,
    )
    return om_warns


def _report_feature_degeneracy_warnings(
    reports: Mapping[str, Mapping[str, Any]],
    evals_map: Mapping[str, Any] | None = None,
) -> list[str]:
    """Runtime diagnostics for silent NaN stderr warnings, constant/bound-clipped predictions, and per-task fallback."""

    found: list[str] = []
    stderr_nan_tasks: list[str] = []
    zero_skill_tasks: list[str] = []
    active_skill_tasks = 0
    for tid, rep in sorted(reports.items()):
        if not isinstance(rep, Mapping):
            continue
        stderr_txt = str(rep.get("stderr") or "")
        if stderr_txt and _STDERR_NAN_WARN_RE.search(stderr_txt):
            stderr_nan_tasks.append(tid)
        cells = rep.get("cells") or ()
        if rep.get("status") == "ok" and cells:
            skills = [
                abs(float(c["skill"]))
                for c in cells
                if isinstance(c, Mapping)
                and isinstance(c.get("skill"), (int, float))
                and math.isfinite(float(c["skill"]))
            ]
            if skills:
                if max(skills) < 1e-6:
                    zero_skill_tasks.append(tid)
                elif max(skills) >= 0.01:
                    active_skill_tasks += 1
    if stderr_nan_tasks:
        shown = "、".join(f"`{t}`" for t in stderr_nan_tasks[:3])
        found.append(
            f"静默 NaN/空切片运行警告：{shown} 的 stderr 出现 NumPy/pandas "
            "`All-NaN / Mean of empty slice / invalid value` 告警，"
            "表明部分特征或 `future_pairings` 列全为 NaN，请核查列名映射与缺失填充。"
        )
    if zero_skill_tasks and active_skill_tasks > 0:
        shown = "、".join(f"`{t}`" for t in zero_skill_tasks[:3])
        found.append(
            f"分任务静默回退基线：{shown} 所有计分格本地技能均为 0.000（其他任务已建模生效），"
            "常见原因为该域特征全 NaN、列名不匹配或异常被静默吞掉。"
        )
    if evals_map:
        const_cells: list[str] = []
        clipped_cells: list[str] = []
        for tid, ev in sorted(evals_map.items()):
            stage = getattr(ev, "stage", None)
            pred = getattr(ev, "predicted", None)
            obs = getattr(stage, "observed", None)
            clipped = getattr(ev, "clipped", None)
            if stage is None or pred is None or obs is None:
                continue
            pred_arr = np.asarray(pred, dtype=float)
            obs_arr = np.asarray(obs, dtype=float)
            n_orig = int(getattr(stage, "size", 0) or (pred_arr.shape[1] if pred_arr.ndim == 2 else 0))
            if pred_arr.ndim != 2 or obs_arr.shape != pred_arr.shape or n_orig < 8:
                continue
            for ci, cell in enumerate(getattr(stage, "cells", ()) or ()):
                p_row = pred_arr[ci]
                o_row = obs_arr[ci]
                fin = np.isfinite(p_row) & np.isfinite(o_row)
                if int(fin.sum()) < 8:
                    continue
                if float(np.std(p_row[fin])) <= 1e-10 and float(np.std(o_row[fin])) > 1e-4:
                    const_cells.append(f"{tid}:{cell.key}")
                if clipped is not None and ci < len(clipped) and float(clipped[ci]) / float(n_orig) >= 0.30:
                    clipped_cells.append(f"{tid}:{cell.key}({float(clipped[ci]) / float(n_orig):.0%})")
        if const_cells:
            found.append(
                f"常量预测输出告警：{', '.join(const_cells[:3])} 预测值在全部起点完全为常数（std≈0），"
                "请检查特征截断、常数归一化或异常回退逻辑。"
            )
        if clipped_cells:
            found.append(
                f"高频边界截断告警：{', '.join(clipped_cells[:3])} 超过 30% 预测点触发物理界限截断，"
                "请检查外推尺度、残差方向或异常特征值。"
            )
    return found[:4]


def _observed_incumbent_episode_probe_rate(view: Mapping[str, Any], incumbent_digest: str) -> float | None:
    """Pool the observed incumbent episode counterfactual probe pass rate across ALL valid rounds in ``view``.

    Deduplicates reused episode IDs across rounds so a later round's reused subset never overwrites
    or double-weights the full multi-replicate Gen 0 / refresh incumbent episode pool.
    """

    if not isinstance(view, Mapping) or not incumbent_digest:
        return None
    seen_ep_ids: set[str] = set()
    fresh_rates: list[float] = []
    fresh_by_task: dict[str, list[float]] = {}
    all_have_task = True
    reused_untagged_rates: list[float] = []
    reused_by_task: dict[str, list[float]] = {}
    reused_all_have_task = True
    dec_rates: list[float] = []

    for round_ in view.get("rounds") or ():
        if not isinstance(round_, Mapping):
            continue
        # 1) Direct incumbent episode probe summaries on this incumbent digest
        for ep in round_.get("episodes") or ():
            if not isinstance(ep, Mapping):
                continue
            if ep.get("role") != "incumbent" or ep.get("harness") != incumbent_digest:
                continue
            psum = ep.get("probes")
            if not isinstance(psum, Mapping):
                continue
            st = str(psum.get("probe_status") or "").strip().lower()
            if st in ("error", "missing", "skipped_inactive", "not_declared", "skipped_early_exit"):
                continue
            r = psum.get("probe_pass_rate")
            if not (isinstance(r, (int, float)) and not isinstance(r, bool) and math.isfinite(float(r))):
                continue
            val = max(0.0, min(1.0, float(r)))
            ep_id = str(ep.get("episode") or ep.get("id") or "").strip()
            tid = str(ep.get("task") or "").strip()
            if ep_id:
                if ep_id in seen_ep_ids:
                    continue
                seen_ep_ids.add(ep_id)
            elif ep.get("reused"):
                reused_untagged_rates.append(val)
                if tid:
                    reused_by_task.setdefault(tid, []).append(val)
                else:
                    reused_all_have_task = False
                continue
            fresh_rates.append(val)
            if tid:
                fresh_by_task.setdefault(tid, []).append(val)
            else:
                all_have_task = False
        # 2) SuiteDecision.incumbent_probe_pass_rate fallback from compared candidates against this incumbent
        if str(round_.get("incumbent") or "") == incumbent_digest:
            for cand in round_.get("candidates") or ():
                if not isinstance(cand, Mapping):
                    continue
                dec = cand.get("decision")
                if not isinstance(dec, Mapping):
                    continue
                r = dec.get("incumbent_probe_pass_rate")
                if isinstance(r, (int, float)) and not isinstance(r, bool) and math.isfinite(float(r)):
                    dec_rates.append(max(0.0, min(1.0, float(r))))

    if fresh_rates:
        if all_have_task and fresh_by_task:
            per_task = [sum(vs) / len(vs) for vs in fresh_by_task.values() if vs]
            return round(float(sum(per_task) / len(per_task)), 4)
        return round(float(sum(fresh_rates) / len(fresh_rates)), 4)
    if reused_untagged_rates:
        if reused_all_have_task and reused_by_task:
            per_task = [sum(vs) / len(vs) for vs in reused_by_task.values() if vs]
            return round(float(sum(per_task) / len(per_task)), 4)
        return round(float(sum(reused_untagged_rates) / len(reused_untagged_rates)), 4)
    if dec_rates:
        return round(float(sum(dec_rates) / len(dec_rates)), 4)
    return None


def template_warnings(reports: dict[str, dict[str, Any]], reference: dict[str, dict[str, Any]], *, main: str,
                      predictor_changed: bool = True, runtime_changed: bool = False,
                      template_dir: Path | None = None, target_count: int = 0,
                      mode_b: bool = False,
                      evals_map: Mapping[str, Any] | None = None,
                      include_future_sensitivity: bool = True) -> list[str]:
    """What a changed template's check runs (judge reports by task, ``main`` first) suggest is wrong, without
    blocking the candidate; ``reference`` holds the incumbent template's status and score by task."""

    found = []
    cells = reports[main].get("cells") or []
    if (predictor_changed or runtime_changed) and cells and all(abs(cell["skill"]) < 1e-9 for cell in cells):
        found.append("模板在每一格的预报都和朴素基线完全相同（本地技能恰好为 0）：在基线上加的修正一格也没有生效。"
                     "如果模板本该建模，检查残差的方向（目标应为 真值 − 基线，预报 = 基线 + 修正）、"
                     "启用门槛和回退条件。")
    elif predictor_changed or runtime_changed:
        dead_h = _dead_horizons(reports)
        if dead_h:
            h_desc = "、".join(f"h={h}" for h in dead_h)
            found.append(
                f"部分时距退化为朴素基线（本地技能全为 0）：{h_desc} 在全部训练任务的所有目标格上本地技能均接近 0"
                f"（|skill| < {DEAD_HORIZON_SKILL_EPS:g}），表明该时距的建模分支未生效或触发了静默回退"
                "（如过严门控或异常捕获）；请排查该时距的特征与启用条件。"
            )
    _ = target_count  # preserved in signature for backward compatibility; runtime black-box probes replace static AST
    from ..episodes import tools as _episodes_tools

    agg_rt_fn = getattr(_episodes_tools, "aggregate_runtime_blackbox_warnings", None)
    if callable(agg_rt_fn):
        found.extend(agg_rt_fn(reports, include_future_sensitivity=include_future_sensitivity))
    else:
        seen_rt_warns: set[str] = set()
        quad_hits: list[tuple[str, float, float, float]] = []
        for tid, rep in sorted(reports.items()):
            if not isinstance(rep, Mapping):
                continue
            qp = rep.get("quadratic_probe")
            if isinstance(qp, Mapping) and qp.get("is_quadratic"):
                ms_s = finite_float(qp.get("ms_short")) or 0.0
                ms_l = finite_float(qp.get("ms_long")) or 0.0
                rat = finite_float(qp.get("ratio")) or 0.0
                quad_hits.append((str(tid), ms_s, ms_l, rat))
            rep_for_rt = {
                k: v for k, v in rep.items()
                if k != "quadratic_probe" and (include_future_sensitivity or k != "future_sensitivity")
            }
            for rw in runtime_blackbox_warnings(rep_for_rt):
                if rw not in seen_rt_warns:
                    seen_rt_warns.add(rw)
                    found.append(rw)
        if quad_hits:
            quad_hits.sort(key=lambda item: (-item[3], -item[2], item[0]))
            details = "、".join(
                f"`{tid}`({rat:.2f}×, {ms_s:.2f}→{ms_l:.2f}ms)"
                for tid, ms_s, ms_l, rat in quad_hits[:4]
            )
            extra_q = f" 等 {len(quad_hits)} 个任务" if len(quad_hits) > 4 else ""
            found.append(
                f"性能瓶颈告警（实测 O(T²) 推理复杂度，命中 {details}{extra_q}）："
                "单步预报耗时随历史长度近似线性增长，在长隐藏期会显著拖慢或超时；"
                "请将单步推理改为仅截取最大滞后所需尾部窗口或 O(1) 增量状态更新。"
            )
    found.extend(_report_feature_degeneracy_warnings(reports, evals_map))
    if predictor_changed and template_dir is not None and (template_dir / "predictor.py").is_file():
        pred_src = _read_text(template_dir / "predictor.py", 200_000)
        lines = pred_src.splitlines()
        builtin_ecotk = {"__init__.py", "backtest.py", "features.py", "models.py"}
        helper_py = [
            p for p in template_dir.rglob("*.py")
            if p.is_file()
            and not p.is_symlink()
            and p.relative_to(template_dir).as_posix() != "predictor.py"
            and not (
                p.relative_to(template_dir).parts[:1] == ("ecotk",)
                and len(p.relative_to(template_dir).parts) == 2
                and p.name in builtin_ecotk
            )
        ]
        if len(lines) > 260 and not helper_py:
            found.append(
                f"可编辑性提醒：template/predictor.py 单文件已达 {len(lines)} 行且未拆分辅助模块，"
                "建议按特征/模型/融合拆分文件或标记 `# EVOLVE-BLOCK` 槽位，"
                "降低内循环局部修改时触发 NameError/作用域错误的概率。"
            )
        elif len(lines) > 500:
            found.append(
                f"可编辑性提醒：template/predictor.py 主文件已达 {len(lines)} 行"
                f"（已拆分 {len(helper_py)} 个辅助模块），"
                "建议继续把独立模型成员或特征块抽离至子模块或标记 `# EVOLVE-BLOCK` 槽位，"
                "避免主文件过度膨胀拖累内循环修改效率。"
            )
    slowest_task = ""
    slowest_sec = 0.0
    for task, report in reports.items():
        sec = (
            report.get("python_seconds")
            if mode_b and isinstance(report.get("python_seconds"), (int, float))
            else report.get("seconds")
        )
        if isinstance(sec, (int, float)) and float(sec) > slowest_sec:
            slowest_sec = float(sec)
            slowest_task = task
    if slowest_sec >= TEMPLATE_SLOW_TASK_SECONDS:
        found.append(
            f"本地检验耗时偏长：单任务最高耗时 {slowest_sec:.1f}s（`{slowest_task}`）。"
            "过慢的模板会大幅压缩每代 `screen_templates` 可试变体数并增加隐藏期超时风险；"
            "请检查是否存在每步重算全量历史特征矩阵（O(T²)）或过频的提升树重拟合。"
        )
    paired_deltas: list[float] = []
    for task, report in reports.items():
        if report["status"] != "ok" or report["coverage"] < 0.999:
            if task != main:  # on the main task this is a problem, not a warning
                found.append(f"模板在 {task} 的本地检验期上没有正常完成：状态 {report['status']}，"
                             f"覆盖率 {report['coverage']:.0%}，错误 {report['errors'][:1]}。")
            continue
        score, incumbent = report.get("score"), (reference.get(task) or {}).get("score")
        if (
            isinstance(score, (int, float))
            and isinstance(incumbent, (int, float))
            and math.isfinite(float(score))
            and math.isfinite(float(incumbent))
        ):
            paired_deltas.append(float(score) - float(incumbent))
        versus = f"（在任版本的模板 {incumbent:+.3f}）" if isinstance(incumbent, float) else ""
        if isinstance(score, float) and isinstance(incumbent, float) and score < incumbent - TEMPLATE_DROP:
            found.append(f"模板在 {task} 上本地 {score:+.3f}，低于在任版本模板的 {incumbent:+.3f}："
                         "这个任务的回合从更差的起点开始。")
        elif isinstance(score, float) and score < TEMPLATE_FLOOR:
            found.append(f"模板在 {task} 上本地 {score:+.3f}{versus}，比朴素基线差很多：这个任务的回合从比朴素基线"
                         "还差的起点开始。常见原因是数值问题，例如近乎常数的列标准化后被放大、外推失控或缺失值处理。")
    if len(paired_deltas) >= 2:
        mean_delta = sum(paired_deltas) / len(paired_deltas)
        better = sum(1 for d in paired_deltas if d > 1e-9)
        if (better == 0 and mean_delta < -0.001) or (mean_delta <= -0.005 and better <= len(paired_deltas) // 2):
            found.append(
                f"本地整体退化提醒：模板在训练任务本地检验期上整体弱于在任模板"
                f"（均值差 {mean_delta:+.4f}，仅 {better}/{len(paired_deltas)} 个任务更好）；"
                "建议优先放弃或修复后再占用小批/终审算力（无需为凑满候选名额提交本地已证伪的方向）。"
            )
    return found


def _seed_stepping_stone_slot(
    incumbent: Harness,
    source: Harness,
    target: Path,
    *,
    local_selection: str = DEFAULT_LOCAL_SELECTION,
    preserve_incumbent_shell: bool = False,
) -> tuple[str, bool]:
    """Initialize a candidate directory from ``source``, preserving ``incumbent``'s clean instruction/backtest layer
    whenever ``preserve_incumbent_shell`` is True or ``source`` carries legacy instruction contradictions that
    ``incumbent`` already fixed.

    Returns ``(scope, upgraded_backtest)`` where ``scope`` is ``"template"`` or ``"full"``.
    """

    _remove_path(target)
    src_tpl = source.root / "template"
    if preserve_incumbent_shell and not src_tpl.is_symlink() and src_tpl.is_dir():
        upgraded = _transplant_template(incumbent, source, target)
        return "template", upgraded
    src_warns = instruction_warnings(source.root, local_selection=local_selection)
    inc_warns = instruction_warnings(incumbent.root, local_selection=local_selection)
    if len(src_warns) > len(inc_warns):
        upgraded = _transplant_template(incumbent, source, target)
        return "template", upgraded
    fork(source, target)
    return "full", False


def _rank_crossover_pairwise_rows(
    pairwise_rows: Sequence[Mapping[str, Any]],
    *,
    incumbent_score: float | None = None,
) -> list[Mapping[str, Any]]:
    """Prioritize full-task coverage and incumbent-competitive blend scores over stale partial-task relics."""

    rows = [row for row in (pairwise_rows or ()) if isinstance(row, Mapping)]
    if not rows:
        return []
    max_tasks = max((int(row.get("tasks") or 0) for row in rows), default=0)
    inc_floor = (float(incumbent_score) - 0.015) if incumbent_score is not None else None

    def _row_key(row: Mapping[str, Any]) -> tuple[int, int, int, float, float, float]:
        t_cnt = int(row.get("tasks") or 0)
        b_score = finite_float(row.get("blend_score"))
        b_gain = finite_float(row.get("blend_gain"))
        ec = finite_float(row.get("err_corr"))
        is_full = 0 if t_cnt >= max_tasks else 1
        is_competitive = 0 if (inc_floor is None or (b_score is not None and b_score >= inc_floor - 1e-12)) else 1
        return (
            is_full,
            is_competitive,
            -t_cnt,
            -(b_gain if b_gain is not None else -1e9),
            -(b_score if b_score is not None else -1e9),
            ec if ec is not None else 1.0,
        )

    return sorted(rows, key=_row_key)


def render_crossover_brief(
    incumbent: Harness,
    archived: Mapping[str, Harness],
    pairs: Sequence[Mapping[str, Any]],
    points: Sequence[Any],
    *,
    max_diff_chars: int = 10_000,
    diversity: Mapping[str, Any] | None = None,
    families_by_label: Mapping[str, frozenset[str]] | None = None,
    incumbent_score: float | None = None,
) -> str:
    """AlphaEvolve-style Inspiration Context: side-by-side unified diffs of complementary stepping stones relative
    to ``incumbent``, enriched with pairwise error correlations, 50/50 blend gain estimates (including fast-track
    evaluations), and AST model families."""

    label_by_digest = {h.digest: lbl for lbl, h in archived.items()}
    label_by_digest[incumbent.digest] = "incumbent"
    err_vs_inc: Mapping[str, float] = (diversity or {}).get("err_corr_vs_incumbent") or {}
    raw_pairwise_rows: Sequence[Mapping[str, Any]] = (diversity or {}).get("pairwise") or ()
    eff_inc_score = finite_float(incumbent_score)
    if eff_inc_score is None:
        inc_candidates: list[tuple[int, float]] = []
        for row in raw_pairwise_rows:
            if not isinstance(row, Mapping):
                continue
            t_cnt = int(row.get("tasks") or 0)
            if str(row.get("a_digest") or "") == incumbent.digest:
                sc = finite_float(row.get("score_a"))
                if sc is not None:
                    inc_candidates.append((t_cnt, sc))
            elif str(row.get("b_digest") or "") == incumbent.digest:
                sc = finite_float(row.get("score_b"))
                if sc is not None:
                    inc_candidates.append((t_cnt, sc))
        if inc_candidates:
            inc_candidates.sort(key=lambda item: (-item[0], -item[1]))
            eff_inc_score = inc_candidates[0][1]
    pairwise_rows = _rank_crossover_pairwise_rows(raw_pairwise_rows, incumbent_score=eff_inc_score)
    pair_lookup: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in pairwise_rows:
        da, db = str(row.get("a_digest") or ""), str(row.get("b_digest") or "")
        if da and db:
            pair_lookup[(da, db)] = row
            pair_lookup[(db, da)] = row

    chosen_labels: list[tuple[str, str]] = []
    if pairs:
        top = pairs[0]
        a_lbl, b_lbl = str(top["a"]), str(top["b"])
        if a_lbl in archived and b_lbl in archived:
            chosen_labels = [
                (a_lbl, f"擅长 {top['a_strength']}"),
                (b_lbl, f"擅长 {top['b_strength']}"),
            ]
    incumbent_pair_mode = False
    if not chosen_labels and pairwise_rows:
        # Surface complementary low-err_corr / positive-blend archived pairs (including fast-track runs!)
        for row in pairwise_rows:
            la = label_by_digest.get(str(row.get("a_digest") or ""))
            lb = label_by_digest.get(str(row.get("b_digest") or ""))
            b_gain = float(row.get("blend_gain") or 0.0)
            is_comp = b_gain > 0.0 or (
                row.get("err_corr") is not None and float(row["err_corr"]) < 0.97 and b_gain >= -0.005
            )
            if not is_comp or not la or not lb or la == lb or "seed" in (la, lb):
                continue
            ec_s = f"err_corr={row['err_corr']:.3f}" if row.get("err_corr") is not None else "互补误差"
            if la in archived and lb in archived:
                chosen_labels = [
                    (la, f"隐藏均分 {row['score_a']:+.4f}（{ec_s}）"),
                    (
                        lb,
                        f"隐藏均分 {row['score_b']:+.4f}"
                        f"（50/50 融合 {row['blend_score']:+.4f}，Δ {row['blend_gain']:+.4f}）",
                    ),
                ]
                break
            partner = (
                lb
                if la == "incumbent" and lb in archived
                else (la if lb == "incumbent" and la in archived else "")
            )
            if partner:
                p_score = row["score_b"] if partner == lb else row["score_a"]
                chosen_labels = [
                    (
                        partner,
                        f"相对在任互补（{ec_s}，单分 {p_score:+.4f}，"
                        f"与在任 50/50 融合 {row['blend_score']:+.4f}，Δ {row['blend_gain']:+.4f}）",
                    ),
                ]
                incumbent_pair_mode = True
                break
    if not chosen_labels:
        viable = sorted(
            (pt for pt in points if pt.delta > -0.002 and pt.label in archived),
            key=lambda pt: (-pt.delta, -pt.win_share, pt.label),
        )
        seen_digests: set[str] = set()
        for pt in viable:
            if pt.digest in seen_digests or pt.digest == incumbent.digest:
                continue
            seen_digests.add(pt.digest)
            chosen_labels.append((pt.label, f"Δ {pt.delta:+.4f}，胜率 {pt.win_share:.0%}"))
            if len(chosen_labels) >= 2:
                break
    min_sections = 1 if incumbent_pair_mode else 2
    if len(chosen_labels) < min_sections:
        return ""

    per_budget = max(2_000, max_diff_chars // len(chosen_labels))
    sections: list[tuple[str, str, Harness, list[dict[str, Any]]]] = []
    for label, strength in chosen_labels:
        cand_h = archived.get(label)
        if cand_h is None:
            continue
        changes = [
            ch for ch in diff(incumbent.root, cand_h.root, limit=per_budget)
            if str(ch.get("path") or "").startswith("template/")
        ]
        if changes:
            sections.append((label, strength, cand_h, changes))
    if len(sections) < min_sections:
        return ""

    lines = [
        "# 帕累托互补父本交叉参考（Inspiration Context）",
        "",
        (
            "以下展示与当前在任版本误差互补的存档版本相对在任的 `template/` 核心代码差异。"
            "建议在 `variants/` 中把两者的正交有效结构合并或做因果 OOF 凸堆叠后用 `screen_templates` 验证："
            if len(sections) == 1
            else "以下并列展示两个互补踏脚石版本相对当前在任版本的 `template/` 核心代码差异。"
            "建议在 `variants/` 中把两者的正交有效结构（如分时距特征、异构子模型、稳健锚点）合并后"
            "用 `screen_templates` 验证："
        ),
        "",
    ]

    # Surface pairwise error correlation & complementary 50/50 blend diagnostics (episodes + fast-track)
    pair_key = (
        (sections[0][2].digest, sections[1][2].digest)
        if len(sections) >= 2
        else (incumbent.digest, sections[0][2].digest)
    )
    top_div_rows: list[Mapping[str, Any]] = []
    direct_pair = pair_lookup.get(pair_key)
    if direct_pair is not None:
        top_div_rows.append(direct_pair)
    for row in pairwise_rows:
        if len(top_div_rows) >= 5:
            break
        if row is direct_pair:
            continue
        la = label_by_digest.get(str(row.get("a_digest") or ""))
        lb = label_by_digest.get(str(row.get("b_digest") or ""))
        if la and lb:
            top_div_rows.append(row)
    if top_div_rows:
        lines += [
            "## 版本对误差相关性与 50/50 互补融合估计（含快速通道直评）",
            "",
            "| 版本 A | 版本 B | 共享任务 | 误差相关 err_corr | 各自均分 | 50/50 融合均分 | 相对较强者增益 |",
            "|---|---|---:|---:|---|---:|---:|",
        ]
        for row in top_div_rows:
            la = label_by_digest.get(str(row.get("a_digest") or ""), str(row.get("a_digest") or "")[:10])
            lb = label_by_digest.get(str(row.get("b_digest") or ""), str(row.get("b_digest") or "")[:10])
            ec_s = f"{row['err_corr']:.4f}" if row.get("err_corr") is not None else "–"
            lines.append(
                f"| `{la}` | `{lb}` | {row['tasks']} | {ec_s} | "
                f"{row['score_a']:+.4f} / {row['score_b']:+.4f} | "
                f"{row['blend_score']:+.4f} | {row['blend_gain']:+.4f} |"
            )
        lines.append("")

    for label, strength, cand_h, changes in sections:
        meta_bits: list[str] = []
        if families_by_label and label in families_by_label:
            meta_bits.append(f"模型族 `{format_families(families_by_label[label])}`")
        if cand_h.digest in err_vs_inc:
            meta_bits.append(f"相对在任 `err_corr={err_vs_inc[cand_h.digest]:.4f}`")
        meta_line = f"- 多样性画像：{'；'.join(meta_bits)}" if meta_bits else ""
        lines += [
            f"## 存档 `{label}`（`{cand_h.digest[:12]}` · {strength}）",
            "",
            f"- 摘要：{(cand_h.summary or '').strip()[:300]}",
            *([meta_line] if meta_line else []),
            "",
            "```diff",
        ]
        patch_blob = "\n".join(str(ch.get("patch") or "") for ch in changes)
        if len(patch_blob) > per_budget:
            patch_blob = patch_blob[:per_budget] + "\n…（其余 diff 见 archive/" + label + "/）"
        lines.append(patch_blob)
        lines += ["```", ""]
    return "\n".join(lines).rstrip() + "\n"


def _task_rows(tasks: Sequence[TaskSpec], benches: dict[str, Bench]) -> list[str]:
    rows = []
    for task in tasks:
        bench = benches[task.id]
        references = reference_scores(bench, SCORED_STAGE)
        shown = "、".join(f"{name} {value:+.3f}" for name, value in references.items() if name != "naive")
        start = bench.partitions.intervals[SCORED_STAGE][task.episodes[0]][0]
        rows.append(f"| `{task.id}` | {', '.join(task.target_names)} | {list(task.horizons)} | {bench.frame.step} | "
                    f"{bench.stage(SCORED_STAGE).size}（起于第 {start} 步） | {shown or '–'} |")
    return rows


def _archive_rows(archived: dict[str, Harness]) -> list[str]:
    if not archived:
        return ["还没有比较过的候选，`archive/` 是空的；候选从在任版本出发。", ""]
    return ["`archive/` 里是以往比较过的版本的完整副本（`archive/README.md` 列出每个版本当时的结果）："
            + "、".join(f"`{label}`" for label in archived) + "。"
            "`g2b` 这样的是本次运行的候选，带前缀的来自训练任务都在本次之内的其他运行。"
            "候选不必从在任版本出发：没被采纳、但在多数任务上好于当时在任版本的候选，常常是更好的起点。"
            "`reset_candidate(name, base)` 把 `candidates/<name>/` 重置为在任版本或某个存档版本，再在上面修改；"
            "也可以把两个版本在不同任务上有效的部分合进一个候选。比较对象始终是在任版本。"
            "与在同样的训练任务上比较过的版本内容完全相同的候选不会运行；只在更少的任务上比较过的版本"
            "（`archive/README.md` 写明是哪些）可以原样提交，在本次的全部训练任务上再比较一次。",
            ""]


def _discovery_bottleneck_hint(
    generation: int,
    view: Mapping[str, Any],
    tasks: Sequence[Any],
    *,
    min_delta: float = 0.005,
    atlas_bullets: Sequence[str] = (),
    used_families: Iterable[str] = (),
    saturated_families: Iterable[str] = (),
    unused_ml_hints: Sequence[str] = (),
    blind_dimensions: Sequence[str] = (),
    refuted_mechanisms: Sequence[str] = (),
) -> str:
    """Strictly sanitized methodological bottleneck brief for discovery (zero task IDs/scores)."""

    stagnant = _trailing_stagnant_rounds(view)
    clean_atlas = [item.strip() for item in atlas_bullets if isinstance(item, str) and item.strip()]
    clean_used = sorted({str(f) for f in used_families if f})
    clean_sat = sorted({str(f) for f in saturated_families if f})
    clean_unused = [item.strip() for item in unused_ml_hints if isinstance(item, str) and item.strip()]
    clean_refuted = [str(item).strip() for item in refuted_mechanisms if str(item).strip()]
    if not clean_atlas and not clean_sat and not clean_refuted and generation <= 1 and stagnant < 1:
        return ""
    if clean_atlas:
        bullets = list(clean_atlas)
        if not any("O(1)" in item for item in bullets):
            bullets.append(
                "必须在标准 Python 科学计算栈（numpy / pandas / scipy / scikit-learn / statsmodels / "
                "lightgbm / xgboost）内实现 O(1) 单步在线推理，"
                "避免在每个预报起点重算全量历史特征矩阵。"
            )
    else:
        multi_target = any(len(getattr(t, "targets", ())) >= 2 for t in tasks)
        bullets = [
            "中长预报时距（h > 1）残差技能显著低于短时距：单靠自回归滞后与全局分时距收缩权重微调已接近上限，"
            "优先检索直接多步（direct multi-horizon）状态空间、物理守恒耦合或分时距异构子模型方法。",
            "高变化率或工况跃变时段的残差远大于平稳期：优先检索状态门控"
            "（regime-switching / threshold gating）、非对称/鲁棒损失或分段线性+梯度提升混合残差结构。",
            "必须在标准 Python 科学计算栈（numpy / pandas / scipy / scikit-learn / statsmodels / "
            "lightgbm / xgboost）内实现 O(1) 单步在线推理，"
            "避免在每个预报起点重算全量历史特征矩阵（O(T²)）。",
        ]
        if multi_target:
            bullets.insert(
                1,
                "多目标时序状态之间存在显著跨目标耦合，优先检索跨目标联合状态滞后特征、"
                "向量自回归（VAR）或多输出联合残差修正方案。",
            )
    if clean_used:
        bullets.append(f"本轮进化已尝试的模型族：{', '.join(clean_used)}。")
    if clean_sat:
        bullets.append(
            f"以下模型族在本轮进化中已饱和停滞，检索时请刻意避开同类方案并寻找结构正交的新范式："
            f"{', '.join(clean_sat)}。"
        )
    if clean_unused:
        mb_unused = [h for h in clean_unused if "Mode B" in h]
        ma_unused = [h for h in clean_unused if "Mode B" not in h]
        if mb_unused:
            bullets.append(
                "当前运行已启用但尚未探索的 Mode B 模型工具 / 独立制品族（全量保留）："
                + "；".join(mb_unused)
                + "。"
            )
        if ma_unused:
            bullets.append(
                "当前运行沙箱已安装但尚未探索的异构 ML 模型族可作为落地候选："
                + "；".join(ma_unused[:4])
                + "。"
            )
    local_failed = dead_ends((dict(view),), min_delta, current=str(view.get("run_id") or ""))
    sat = saturated_mechanisms(local_failed)
    avoid_names = list(dict.fromkeys([
        *(label for label, _vers in sat.values()),
        *clean_refuted,
    ]))
    if avoid_names:
        bullets.append(f"以下局部修补或高反转方向在本轮进化中已多次证伪，请避开同质方案：{'、'.join(avoid_names[:6])}。")
    clean_blind = [
        DIMENSION_LABELS.get(str(d), str(d))
        for d in blind_dimensions
        if str(d).strip() and str(d) != "harness_workflow"
    ]
    if clean_blind:
        bullets.append(f"本轮尚未探索的空白改进维度（优先定向检索）：{'、'.join(clean_blind[:4])}。")
    return sanitize_discovery_text("\n".join(f"- {item}" for item in bullets), tasks)


def _discover_methods(*, root: Path, trajectory: Path, runtime: Runtime, settings: EvolverSettings,
                      tasks: Sequence[TaskSpec], benches: dict[str, Bench], limits: Limits, started: float,
                      cancel: threading.Event | None, observe_search: Callable[[dict[str, Any]], None],
                      bottleneck_hint: str = "", model_context: Any | None = None,
                      event: Callable[[str, dict[str, Any]], None] | None = None,
                      generation: int = 0, model_acquire_enabled: bool | None = None):
    """``discovery.discover_methods`` with this module's gateway and agent (plus structured HF/PyPI lookup
    and verified pre-installation/weight-download tools when Mode B acquisition is enabled)."""

    cfg = getattr(model_context, "config", None) if model_context is not None else None
    eff_acquire = bool(
        model_context is not None
        and getattr(model_context, "enabled", False)
        and (
            model_acquire_enabled
            if model_acquire_enabled is not None
            else getattr(cfg, "model_acquire_enabled", True)
        )
    )
    attach_registry = bool(eff_acquire and not web_search_disabled())

    reg_lock = threading.Lock()
    reg_sources: dict[str, str] = {}
    reg_queries: list[str] = []
    acq_records: list[dict[str, Any]] = []

    def _wrap_registry_tool(reg_tool: Tool) -> Tool:
        orig_handler = reg_tool.handler

        def _wrapped(**call_kwargs: Any) -> Any:
            res = orig_handler(**call_kwargs)
            if isinstance(res, Mapping):
                q_bits = [
                    str(call_kwargs.get(k) or "").strip()
                    for k in ("repo_id", "package_name", "query", "pipeline_tag")
                    if str(call_kwargs.get(k) or "").strip()
                ]
                with reg_lock:
                    if q_bits:
                        reg_queries.append(f"{reg_tool.name}:{' '.join(q_bits)}")
                    for item in res.get("results") or ():
                        if isinstance(item, Mapping):
                            url = str(item.get("url") or "").strip()
                            if url:
                                reg_sources[url] = str(item.get("title") or "")[:250]
            return res

        return Tool(reg_tool.name, reg_tool.description, reg_tool.schema, _wrapped)

    def _call_acquire_checked(
        tool_name: str,
        acquire_fn: Callable[..., Any],
        primary_arg: Any,
        call_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        sig_target = getattr(acquire_fn, "side_effect", None)
        sig_fn = sig_target if callable(sig_target) else acquire_fn
        with contextlib.suppress(TypeError, ValueError):
            params = inspect.signature(sig_fn).parameters
            if "cancel" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                call_kwargs["cancel"] = cancel
        try:
            raw_res = acquire_fn(primary_arg, **call_kwargs)
        except ValueError as exc:
            raise ToolError(str(exc)) from None
        except (RuntimeError, OSError, TimeoutError) as exc:
            raise ToolError(f"{tool_name} failed: {exc}") from None
        return dict(raw_res) if isinstance(raw_res, Mapping) else {"ok": False, "error": "invalid acquire result"}

    def _disc_install_package(packages: Sequence[str], reason: str = "") -> dict[str, Any]:
        if isinstance(packages, (str, bytes)) or not isinstance(packages, Sequence):
            raise ToolError("packages must be a non-empty list of PEP 508 package specification strings")
        clean_pkgs: list[str] = []
        for item in packages:
            if not isinstance(item, str) or not item.strip():
                raise ToolError("each package specification must be a non-empty string")
            clean_pkgs.append(item.strip())
        if not clean_pkgs:
            raise ToolError("packages must contain at least one package specification")
        clean_reason = " ".join(str(reason or "").split())[:400]

        from ..episodes.models.catalog import invalidate_capability_cache, resolve_model_python

        py_exe = getattr(runtime, "model_python", None) or resolve_model_python()
        if py_exe is None:
            raise ToolError(
                "isolated model-python runtime was not found; cannot install packages into host Python"
            )
        acquire_mod = _import_acquire_module()
        res = _call_acquire_checked(
            "install_model_package",
            acquire_mod.install_model_package,
            clean_pkgs,
            {"model_python": Path(py_exe), "reason": clean_reason},
        )
        if bool(res.get("ok", False)):
            with contextlib.suppress(Exception):
                invalidate_capability_cache()
            smoke = (
                dict(res["import_smoke"])
                if isinstance(res.get("import_smoke"), Mapping)
                else _smoke_check_installed_packages(
                    Path(py_exe), list(res.get("packages") or clean_pkgs)
                )
            )
            res["import_smoke"] = smoke
            smoke_status = str(smoke.get("status") or ("passed" if smoke.get("passed") else "failed"))
            if smoke_status == "failed":
                err_detail = str(
                    smoke.get("error")
                    or ", ".join(str(x) for x in (smoke.get("failed") or ()))
                    or "import failed"
                )[:480]
                res["ok"] = False
                res["error"] = f"package import smoke check failed: {err_detail}"
                with contextlib.suppress(Exception):
                    reg_cls = getattr(acquire_mod, "AcquiredResourceRegistry", None)
                    if reg_cls is not None and hasattr(reg_cls, "remove_package"):
                        reg = reg_cls()
                        for spec_s in list(res.get("packages") or clean_pkgs):
                            m_dist = _PEP508_DIST_RE.match(str(spec_s or ""))
                            if m_dist:
                                reg.remove_package(m_dist.group(1))
            else:
                with reg_lock:
                    for spec_s in list(res.get("packages") or clean_pkgs):
                        m_dist = _PEP508_DIST_RE.match(str(spec_s or ""))
                        if m_dist:
                            dist_n = m_dist.group(1)
                            reg_sources.setdefault(f"https://pypi.org/project/{dist_n}/", f"PyPI: {dist_n}")
        smoke_obj = res.get("import_smoke") if isinstance(res.get("import_smoke"), Mapping) else None
        smoke_status_ev = (
            str(smoke_obj.get("status") or ("passed" if smoke_obj.get("passed") else "failed"))
            if smoke_obj is not None
            else None
        )
        smoke_err_ev = (
            str(smoke_obj["error"])[:600]
            if smoke_obj is not None and smoke_obj.get("error")
            else None
        )
        rec_body: dict[str, Any] = {
            "generation": generation,
            "kind": "package",
            "phase": "discovery",
            "ok": bool(res.get("ok", False)),
            "packages": list(res.get("packages") or clean_pkgs),
            "installed_versions": dict(res.get("installed_versions") or {}),
            "protected_torch": res.get("protected_torch"),
            "elapsed_seconds": res.get("elapsed_seconds"),
            **(
                {"import_smoke_passed": bool(smoke_obj.get("passed"))}
                if smoke_obj is not None
                else {}
            ),
            **({"import_smoke_status": smoke_status_ev} if smoke_status_ev else {}),
            **({"import_smoke_error": smoke_err_ev} if smoke_err_ev else {}),
            "reason": clean_reason,
            "at_unix": time.time(),
            **({"error": str(res["error"])[:600]} if res.get("error") else {}),
        }
        with reg_lock:
            acq_records.append(dict(rec_body))
        if event is not None:
            with contextlib.suppress(Exception):
                event("evolver_resource_acquired", rec_body)
        return {**res, "kind": "package"}

    def _disc_download_weights(
        repo_id: str,
        revision: str = "",
        allow_patterns: Sequence[str] | None = None,
        ignore_patterns: Sequence[str] | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        if not isinstance(repo_id, str) or not repo_id.strip():
            raise ToolError("repo_id must be a non-empty 'owner/repo' string")
        clean_repo = repo_id.strip()
        if revision is not None and not isinstance(revision, str):
            raise ToolError("revision must be a string")
        clean_rev = (revision or "").strip()

        def _norm_patterns(val: Sequence[str] | None, field_name: str) -> list[str] | None:
            if val is None:
                return None
            if isinstance(val, (str, bytes)) or not isinstance(val, Sequence):
                raise ToolError(f"{field_name} must be a list of glob strings")
            out_p: list[str] = []
            for item in val:
                if not isinstance(item, str) or not item.strip():
                    raise ToolError(f"each item in {field_name} must be a non-empty string")
                out_p.append(item.strip())
            return out_p or None

        clean_allow = _norm_patterns(allow_patterns, "allow_patterns")
        clean_ignore = _norm_patterns(ignore_patterns, "ignore_patterns")
        clean_reason = " ".join(str(reason or "").split())[:400]

        from ..episodes.models.catalog import resolve_model_python

        py_exe = getattr(runtime, "model_python", None) or resolve_model_python()
        acquire_mod = _import_acquire_module()
        res = _call_acquire_checked(
            "download_model_weights",
            acquire_mod.download_model_weights,
            clean_repo,
            {
                "revision": clean_rev or None,
                "allow_patterns": clean_allow,
                "ignore_patterns": clean_ignore,
                "reason": clean_reason,
                "model_python": Path(py_exe) if py_exe is not None else None,
            },
        )
        size_bytes = res.get("size_bytes")
        size_mb = res.get("size_mb")
        if size_mb is None and isinstance(size_bytes, (int, float)) and not isinstance(size_bytes, bool):
            size_mb = round(float(size_bytes) / (1024.0 * 1024.0), 2)
            res["size_mb"] = size_mb
        if bool(res.get("ok", False)):
            with reg_lock:
                reg_sources.setdefault(f"https://huggingface.co/{clean_repo}", f"HF: {clean_repo}")
        rec_body: dict[str, Any] = {
            "generation": generation,
            "kind": "weights",
            "phase": "discovery",
            "ok": bool(res.get("ok", False)),
            "repo_id": str(res.get("repo_id") or clean_repo),
            "revision": res.get("revision") or clean_rev or "",
            "resolved_revision": res.get("resolved_revision") or "",
            "local_path": str(res.get("local_path") or ""),
            **({"size_bytes": int(size_bytes)} if isinstance(size_bytes, int) else {}),
            **({"size_mb": float(size_mb)} if isinstance(size_mb, (int, float)) else {}),
            **({"files_count": int(res["files_count"])} if isinstance(res.get("files_count"), int) else {}),
            "cached": bool(res.get("cached", False)),
            "reason": clean_reason,
            "at_unix": time.time(),
            **({"error": str(res["error"])[:600]} if res.get("error") else {}),
        }
        with reg_lock:
            acq_records.append(dict(rec_body))
        if event is not None:
            with contextlib.suppress(Exception):
                event("evolver_resource_acquired", rec_body)
        return {**res, "kind": "weights"}

    def _discovery_acquire_tools() -> list[Tool]:
        return [
            Tool(
                "install_model_package",
                "在调研阶段受控预装已核验的开源 PyPI 建模框架/依赖至隔离 `model-python` 环境"
                "（复用全部 PEP 508 校验、核心包保护与 CUDA PyTorch 版本锁，并自动执行最小 import 冒烟测试），"
                "使下游无网 GPU 构建会话第 1 轮即可直接导入使用。",
                {
                    "type": "object",
                    "required": ["packages"],
                    "properties": {
                        "packages": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                            "maxItems": 8,
                            "description": "已核验的 PEP 508 PyPI 包规格列表（如 ['pkg>=1.0']）",
                        },
                        "reason": {"type": "string", "description": "可选：预装该包的简明调研依据"},
                    },
                },
                _disc_install_package,
            ),
            Tool(
                "download_model_weights",
                "在调研阶段受控预下载已核验的 HuggingFace 公开模型权重至无网沙箱只读共享目录"
                "（复用全部仓库格式、开源许可与磁盘配额校验），供下游无网 GPU 构建会话直接离线加载。",
                {
                    "type": "object",
                    "required": ["repo_id"],
                    "properties": {
                        "repo_id": {"type": "string", "description": "HuggingFace 公开仓库 ID（owner/repo）"},
                        "revision": {"type": "string", "description": "可选：分支、标签或 commit SHA"},
                        "allow_patterns": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "可选：仅下载匹配的相对文件 glob 列表",
                        },
                        "ignore_patterns": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "可选：排除的相对文件 glob 列表",
                        },
                        "reason": {"type": "string", "description": "可选：预下载该权重的简明调研依据"},
                    },
                },
                _disc_download_weights,
            ),
        ]

    def _run_discovery_agent(*args: Any, **kwargs: Any) -> Any:
        if attach_registry or eff_acquire:
            tools = list(kwargs.get("tools") or ())
            existing_names = {getattr(t, "name", "") for t in tools}
            if attach_registry:
                for reg_tool in _registry_search_tools():
                    if reg_tool.name not in existing_names:
                        tools.append(_wrap_registry_tool(reg_tool))
                        existing_names.add(reg_tool.name)
            if eff_acquire:
                for acq_tool in _discovery_acquire_tools():
                    if acq_tool.name not in existing_names:
                        tools.append(acq_tool)
                        existing_names.add(acq_tool.name)
            kwargs["tools"] = tools
        return run_agent(*args, **kwargs)

    def _get_reg_sources() -> dict[str, str]:
        with reg_lock:
            return dict(reg_sources)

    def _get_reg_queries() -> list[str]:
        with reg_lock:
            return list(reg_queries)

    handoff, session = discover_methods(
        root=root, trajectory=trajectory, runtime=runtime, settings=settings, tasks=tasks, benches=benches,
        limits=limits, started=started, cancel=cancel, observe_search=observe_search,
        make_gateway_fn=make_gateway, run_agent_fn=_run_discovery_agent, bottleneck_hint=bottleneck_hint,
        model_context=model_context,
        extra_sources=_get_reg_sources if (attach_registry or eff_acquire) else None,
        extra_queries=_get_reg_queries if attach_registry else None,
    )
    with reg_lock:
        if acq_records:
            handoff = {**handoff, "acquired_resources": list(acq_records)}
    return handoff, session


def _render_bootstrap_frontier_md(bootstrap_frontier: Sequence[Mapping[str, Any]]) -> str:
    """Render concise Markdown summary of Top-K deterministic bootstrap frontier templates."""

    lines = [
        "# 确定性模板引导前沿（Bootstrap Frontier）",
        "",
        "以下为冷启动确定性模板引导阶段保留的 Top-K 正交前哨模板（尚未触发正式采纳；"
        "可通过 `reset_candidate(name, label, scope='template')` 复用或在 `variants/` 中交叉组合）：",
        "",
    ]
    for rank, item in enumerate(bootstrap_frontier, 1):
        if not isinstance(item, Mapping):
            continue
        label = str(item.get("label") or item.get("name") or f"frontier_{rank}")
        dig = str(item.get("digest") or "")[:12]
        score = finite_float(item.get("score", item.get("mean_score", item.get("det_score"))))
        delta = finite_float(item.get("delta", item.get("mean_delta", item.get("delta_vs_seed_tpl"))))
        pr = finite_float(item.get("probe_pass_rate"))
        vr = finite_float(item.get("max_violation_rate", item.get("violation_rate")))
        if vr is None:
            raw_dv = item.get("diagnostic_violations")
            if isinstance(raw_dv, Mapping):
                dv_vals = [v for v in (finite_float(x) for x in raw_dv.values()) if v is not None]
                if dv_vals:
                    vr = max(dv_vals)
            elif isinstance(raw_dv, (list, tuple)):
                dv_vals = [v for v in (finite_float(x) for x in raw_dv) if v is not None]
                if dv_vals:
                    vr = max(dv_vals)
        step = item.get("step")
        bits: list[str] = []
        if dig:
            bits.append(f"digest=`{dig}`")
        if step is not None:
            bits.append(f"step={step}")
        if score is not None:
            bits.append(f"det_score={score:+.4f}")
        if delta is not None:
            bits.append(f"Δ={delta:+.4f}")
        if pr is not None:
            bits.append(f"probe={pr:.1%}")
        if vr is not None:
            bits.append(f"viol={vr:.2%}")
        grp_scores = item.get("group_scores") or item.get("groups")
        if isinstance(grp_scores, Mapping) and grp_scores:
            g_bits = []
            for gk, gv in sorted(grp_scores.items()):
                g_num = finite_float(gv.get("score", gv.get("mean")) if isinstance(gv, Mapping) else gv)
                if g_num is not None:
                    g_bits.append(f"{gk}:{g_num:+.4f}")
            if g_bits:
                bits.append("groups={" + ", ".join(g_bits[:6]) + "}")
        summary = " ".join(str(item.get("summary") or "").split())[:180]
        header = f"{rank}. **`{label}`**" + (f"（{'，'.join(bits)}）" if bits else "")
        lines.append(header + (f" — {summary}" if summary else ""))
    lines.append("")
    return "\n".join(lines)


def _render_bootstrap_brief_section(
    *,
    bootstrap_frontier: Sequence[Mapping[str, Any]],
    bootstrap_probe_floor: float | None,
    min_probe_pass_rate: float | None,
) -> list[str]:
    floor_v = finite_float(bootstrap_probe_floor)
    target_v = finite_float(min_probe_pass_rate)
    if floor_v is None and target_v is not None:
        floor_v = round(max(BOOTSTRAP_PROBE_FLOOR_MIN, target_v - BOOTSTRAP_PROBE_FLOOR_OFFSET), 4)
    floor_clause = ""
    if floor_v is not None:
        target_txt = f"（毕业与正式采纳仍严格要求 ≥ {target_v:.1%}）" if target_v is not None else ""
        floor_clause = f"引导期本地探针预筛下限为 ≥ {floor_v:.1%}{target_txt}。"
    lines = [
        "- **冷启动确定性模板引导模式（`bootstrap_mode=True`）**：本阶段直接对 `template/` 做零随机性确定性评估，"
        f"旨在快速跨越各任务组本地基准并推进前哨质量；{floor_clause}",
    ]
    if bootstrap_frontier:
        lines.append("  - 当前引导前沿（详见 `evidence/bootstrap_frontier.md` 与 `archive/README.md`）：")
        for idx, item in enumerate(bootstrap_frontier[:4], 1):
            if not isinstance(item, Mapping):
                continue
            lbl = str(item.get("label") or item.get("name") or f"frontier_{idx}")
            sc = finite_float(item.get("score", item.get("mean_score", item.get("det_score"))))
            pr = finite_float(item.get("probe_pass_rate"))
            sm = " ".join(str(item.get("summary") or "").split())[:120]
            meta = []
            if sc is not None:
                meta.append(f"det_score={sc:+.4f}")
            if pr is not None:
                meta.append(f"probe={pr:.1%}")
            lines.append(
                f"    {idx}. `{lbl}`"
                + (f" ({', '.join(meta)})" if meta else "")
                + (f": {sm}" if sm else "")
            )
    return lines


def brief(*, generation: int, suite: SuiteSpec, tasks: Sequence[TaskSpec], benches: dict[str, Bench],
          names: Sequence[str], repeats: int, episode_minutes: float, episode_tokens: int, model: str | None,
          incumbent: Harness, limits: Limits, forbidden: Sequence[str], minutes: float, tokens: int,
          deadline: float, archived: dict[str, Harness] | None = None,
          local_selection: str = DEFAULT_LOCAL_SELECTION, relay_note: str = "",
          starting_label: str | None = None, operator_guide: str = "", fast_track_note: str = "",
          has_crossover_brief: bool = False, seeded_bases: Mapping[str, str] | None = None,
          has_data_atlas: bool = False, has_experience_bank: bool = False,
          has_attribution_ledger: bool = False, has_lineage_chain: bool = False,
          has_trial_journal: bool = False,
          model_context: Any | None = None, has_model_artifacts: bool = False,
          has_model_trainers: bool = False, model_artifact_count: int | None = None,
          has_acquired_resources: bool = False, model_acquire_enabled: bool | None = None,
          stagnant_rounds: int = 0,
          tested_trainers: Sequence[str] = (),
          acquired_resource_count: int | None = None,
          agent_local_baseline: Mapping[str, float] | None = None,
          bootstrap_mode: bool = False,
          bootstrap_frontier: Sequence[Mapping[str, Any]] = (),
          force_template_only: bool = False,
          bootstrap_probe_floor: float | None = None) -> str:
    gates = suite.gates
    confidence = adjusted_confidence(gates.confidence, len(names))
    critical = signed_rank_critical(len(tasks), 1.0 - confidence) if gates.test == "signed_rank" else -1
    if len(tasks) < 3:
        interval_text = "任务少于 3 个时区间由分层自助法给出（依次重抽任务、回合和天），只反映任务内的随机差异。"
        rank_rule = ""
    elif critical >= 0:
        interval_text = ("区间是各任务增益的符号秩区间（Wilcoxon 符号秩检验对应的 Hodges–Lehmann 区间）：只看每个任务"
                         "是变好还是变差、变化的大小在各任务里排第几，不看具体差多少。所以一个任务上特别大的增益不会把区间"
                         "拉宽，但几乎每个任务都要变好；平均增益（条件 1）仍按各任务增益的平均算。")
        worse = "在所有任务里最小" if critical == 1 else f"是最小的 {critical} 个之一"
        rank_rule = (f"这时要 {len(tasks)} 个训练任务全部更好" if critical == 0 else
                     f"这时要 {len(tasks)} 个训练任务全部更好，或者变差的任务按变化大小（绝对值从小到大）排的名次加起来"
                     f"不超过 {critical}，例如只有一个任务变差、且它的变化{worse}")
    else:
        interval_text = "区间是各任务增益的 t 区间，回合间和任务间的差异都会让它变宽。"
        rank_rule = ""
    ends = time.strftime("%Y-%m-%d %H:%M", time.localtime(clock.wall(deadline)))
    pinned = (f"本次运行把内循环的模型固定为 `{model}`，修改 `model` 不起作用。" if model
              else f"在任版本用 `{incumbent.agent.model}`；可以改，但更强的模型也更贵、更慢。")
    candidate_list = "、".join(f"`candidates/{name}/`" for name in names)
    start_kind = (
        "本分支进化起点" if ("束进化" in relay_note)
        else ("上一阶段暂行踏脚石" if ("暂行晋级的踏脚石" in relay_note or "暂行踏脚石" in relay_note)
              else "上一阶段胜出版本")
    )
    start_desc = (
        f"{start_kind} `{starting_label}`（在任版本为 `{incumbent.digest[:12]}`）"
        if starting_label
        else f"在任版本 `{incumbent.digest[:12]}`"
    )
    custom_seeds = {
        cname: blbl for cname, blbl in (seeded_bases or {}).items()
        if cname in names and blbl != starting_label
    }
    seeded_desc = "、".join(f"`candidates/{c}/` 已预置为踏脚石 `{b}`" for c, b in custom_seeds.items())
    seed_note = (
        f"（其中 {seeded_desc}，其余为{start_desc}副本）"
        if custom_seeds
        else (
            f"，均已保留在任版本非模板外壳并移植了{start_desc}的 `template/`（以保持快速通道）"
            if (fast_track_note and starting_label)
            else f"，每个都已是{start_desc}的完整副本"
        )
    )
    mode_b = bool(model_context is not None and getattr(model_context, "enabled", False))
    mode_b_section: list[str] = []
    if mode_b:
        cfg = model_context.config
        pretrained_on = bool(getattr(cfg, "model_pretrained_enabled", False))
        training_on = bool(getattr(cfg, "model_training_enabled", True))
        acquire_on = (
            bool(model_acquire_enabled)
            if model_acquire_enabled is not None
            else bool(getattr(cfg, "model_acquire_enabled", True))
        )
        hw_label = f"设备 `{cfg.model_device}`"
        caps_models: dict[str, dict[str, Any]] = {}
        runtime_ready = False
        try:
            from ..episodes.models.catalog import probe_capabilities

            caps = probe_capabilities(cfg.model_device)
            hw = caps.get("hardware") or {}
            if hw.get("label"):
                hw_label = f"`{hw['label']}`（运行设备 `{hw.get('effective_device', cfg.model_device)}`）"
            caps_models = dict(caps.get("models") or {})
            runtime_ready = bool(caps.get("model_runtime_ready", False))
        except Exception:
            pass

        def _is_usable(mid: str) -> bool:
            st = str((caps_models.get(mid) or {}).get("status") or "")
            if st in ("gated", "unsupported", "cuda_only"):
                return False
            return not (runtime_ready and st == "missing_dep")

        enabled_pre = (
            [
                mid for mid in MODEL_CATALOG
                if model_context.is_model_allowed(mid, category="pretrained") and _is_usable(mid)
            ]
            if pretrained_on
            else []
        )
        enabled_tr = (
            [
                mid for mid in TRAINER_CATALOG
                if TRAINER_CATALOG[mid].supported
                and model_context.is_model_allowed(mid, category="trainer")
                and _is_usable(mid)
            ]
            if training_on
            else []
        )
        eff_art_count = (
            int(model_artifact_count)
            if model_artifact_count is not None
            else (1 if has_model_artifacts else 0)
        )
        tested_tr_set = {str(t).strip() for t in (tested_trainers or ()) if str(t).strip()}
        untested_generic_trainers = [
            mid for mid in enabled_tr if mid != "builtin_ridge_mlp" and mid not in tested_tr_set
        ]
        untested_trainer_lines = (
            [
                "- **尚未测试的就绪通用 GPU/树训练器**（内置序列与表格训练器均支持统一 "
                "`predict_artifact(digest, history, future=..., spec=...)` 原始历史直调"
                "（序列训练器支持最多 4 路独立动作槽位 + 按角色聚合的非动作未来特征，"
                "表格训练器支持逐列未来外生/控制特征）、"
                "常量零段延续与 `spec['bounds']` 物理裁剪；优先选用 GPU 独享算子 "
                "`realmlp`/`tabm`/`dlinear_revin`/`timexer_revin`，"
                "避免对 `PRED_VENV` 原生已有的 CPU `lightgbm` 做低效逐行 IPC 包装）："
                f"`{', '.join(untested_generic_trainers[:10])}`。",
            ]
            if (training_on and untested_generic_trainers)
            else []
        )
        eff_acq_count = (
            int(acquired_resource_count)
            if acquired_resource_count is not None
            else (1 if has_acquired_resources else 0)
        )
        zero_acquire_lines = (
            [
                "- **宿主动态获取工具提醒（当前已获取资源数 = 0）**：本运行已开启按需动态获取能力，"
                "截至目前尚未调用过 `install_model_package` 或 `download_model_weights`。"
                "环境未预下载任何外部模型权重；若你在调研证据（`METHOD_RESEARCH.md`）中"
                "发现值得对比或离线微调的开源框架/公开权重，可自主调用 `install_model_package` 与 "
                "`download_model_weights` 获取并在无网 GPU 沙箱内离线封装或微调，"
                "也完全可继续从零设计并训练新架构（两条路径完全平等，由实证结果决定）。",
            ]
            if (acquire_on and eff_acq_count == 0)
            else []
        )
        if pretrained_on:
            gen2_ablation_lines = (
                [
                    f"- **第 {generation} 代轻量独立制品消融指令（当前 `artifacts == 0`）**："
                    "若本轮尚无任何独立训练模型制品，请为 **1 个候选槽位** 安排 1 次快速跨任务独立制品消融——"
                    "先查看 `list_model_tools()` 中的训练器速度档位（`speed_tier`），"
                    "优先选用自定义架构脚本或 GPU 轻量训练器"
                    "（`dlinear_revin` / `realmlp` / `tabm`，配 `eval_scope='fast'`）调用 "
                    "`train_standalone_model`，将真实样本外实证写入 `evidence/model_artifacts.md`，"
                    "再经 `screen_templates` 与无制品基线成对消融决定保留或移除。",
                ]
                if (training_on and eff_art_count == 0 and (generation >= 2 or stagnant_rounds >= 1))
                else []
            )
            mode_b_section = [
                "## 预测模型工具与独立训练（Mode B）",
                "",
                f"本轮已启用 **Model-as-Tool 模式**（宿主硬件：{hw_label}；"
                "裁判协议 `causal_stream/3`，仍保持零网络沙箱隔离）："
                "**开源预训练模型调用与自主独立模型训练只是候选工具分支之一，绝不耽误普通 Harness 的进化**"
                "（`instructions.md`、`skills/`、`memory/`、`hooks/`、外生特征工程与在线残差融合照常演化，并在同一统计门控下配对竞争）。",
                "",
                "- 预训练基座开关：`开启`"
                + (
                    f"（已启用：`{', '.join(enabled_pre[:8])}`{'…' if len(enabled_pre) > 8 else ''}）"
                    if enabled_pre else ""
                )
                + f"；因果现训/独立训练开关：`{'开启' if training_on else '关闭'}`"
                + (
                    f"（已启用：`{', '.join(enabled_tr[:8])}`{'…' if len(enabled_tr) > 8 else ''}）"
                    if enabled_tr else ""
                )
                + f"；独立训练护栏：单次 ≤ `{cfg.model_train_seconds:.0f}s`，"
                f"每代最多 `{cfg.model_max_trains_per_gen}` 次。",
                "- **专用 MCP 工具**：",
                "  - `list_model_tools()`：查看本轮启用的预训练基座、训练器（含预估速度档位 `speed_tier`）、"
                "制品库已有制品与本代剩余训练次数；",
                "  - `probe_pretrained_model(model_id, params={}, scope='fast'|'full')`："
                "在本地 `calibration_pre` + `calibration_uq` 上快速探测预训练模型并预热全行因果缓存"
                "（含 `known_future_columns` 任务自动开启 `use_known_future=True`），"
                "返回单跑增益、`err_corr` 与纯样本外 `blend_uq_gain`"
                "（受会话剩余时间硬预算保护，协变量 TSFM 默认 `max_covariates=8`）；",
                *(
                    [
                        "  - `train_standalone_model(name, kind, trainer_or_script, feature_schema={}, config={}, "
                        "eval_scope='fast', parent_artifact_digest='', optimization_note='', control_blind=None)`："
                        "严格仅在训练任务 "
                        "`calibration_fit_prefix`（含 `fit_future` / `future_columns`）上独立训练无 pickle 模型制品"
                        "（支持工作区自定义无网 `.py` 脚本导出 Track-1 `.onnx` 或 "
                        "Track-2 `model_def.py` + `.safetensors`/`.npz`，"
                        "或内置训练器），自动在 `calibration_pre`/`calibration_uq` 与反事实探针上评测并写回 "
                        "`evidence/model_artifacts.md`。",
                    ]
                    if training_on
                    else []
                ),
                "- **自主协同进化三步闭环（不强行炼丹）**：",
                "  1. **自主决策是否训练**：仅当经典方法、开源预训练基座（`forecast_tsfm` / `tabpfn_v2` / `tabicl_v2`）"
                "与按任务因果现训（`fit_custom_model` / `fit_tabular` / `fit_sequence`）仍存在跨任务结构性缺口时，"
                "才启动 `train_standalone_model`；否则优先调用合适工具并协同演化 Harness 主体。",
                "  2. **跨代迭代优化训练过程**：准备改进已有独立制品时，先读 `evidence/model_artifacts.md`"
                "（查看 `wf`/`err_corr`/`blend_wf`/`probe_pass_rate`/`device_used`、超参、失败/超时避坑记录及下游状态）"
                "与 `evidence/trainers/` 中的历史自定义脚本，针对架构、特征、损失或物理约束做定向改进，并传入 "
                "`parent_artifact_digest` 与 `optimization_note` 记录训练谱系。",
                "  3. **工具采纳前必须消融**：任何写入 `template/model_tools.json` 的独立制品，都须在 `variants/` 中用 "
                "`screen_templates` 与**无该制品的基线模板**成对消融（可结合因果分段块 OOF 融合对照）；"
                "若未能带来稳定净增益，果断从 `template/model_tools.json` 移除，切勿强行保留。",
                *gen2_ablation_lines,
                *untested_trainer_lines,
                *zero_acquire_lines,
                "- **数据形态分工（长连续序列 TSFM vs 短轨迹面板 TabFM）**：",
                "  - **长连续时序任务**（连续数百步以上）：优先探测 `chronos3_cov`"
                "（配 `max_covariates=8`，已知未来任务自动 "
                "`use_known_future=True`）/`chronos3_univar` / `timesfm25` 并结合在线因果残差校准；",
                "  - **短轨迹/分段面板任务**（每段步数较短或含分段间隔）："
                "优先尝试表格基座/表格训练器（保留原生 NaN + 跨目标/时距批量推理），并与经典模型做因果 OOF 融合。",
                "- **模板内 `ecogym_models` 统一 API**（在 `template/predictor.py` 中直接 `import ecogym_models`）：",
                "  1. `forecast_tsfm(model_id, history, spec, *, use_raw_history=True, "
                "use_known_future=None, covariates=None, "
                "context_length=512, max_covariates=8, **params)`：**批预热契约**——`use_raw_history=True` 会在第 1 步"
                "一次性批量预热整段评测期（可耗时 10–200s，裁判 watchdog 独立延长不计入纯 Python 预算），"
                "随后第 2..N 步直接命中内存缓存 `<1ms` 返回；**严禁编写包含第 1 步预热耗时的均时熔断开关**"
                "（如 `total / calls > 2.5` 关闭 TSFM），否则在未预热的隐藏期 `model_selection` 上必然自我熔断失活！",
                "  2. `fit_tabular(model_id, X_train, y_train, *, config=None, seed=0) -> handle` / "
                "`predict_tabular(handle, X_test)` / `predict_tabular_batch(requests)`"
                "（支持 `tabpfn_v2` / `tabicl_v2` / GBDT / `tabm` / `realmlp`；**批量推理要求**："
                "在 `forecast()` 内严禁在 `for target ... for horizon ...` 嵌套循环中"
                "逐行 `(1, F)` 调用 `predict_tabular`，"
                "须将同一句柄的全部目标拼为 `(n_targets, F)` 并跨句柄一次调用 `predict_tabular_batch`）；",
                "  3. `fit_sequence(trainer_id, history, spec, *, future=None, future_columns=None, "
                "config=None, seed=0) -> handle` / "
                "`predict_sequence(handle, history_tail, *, future=None, future_columns=None, spec=None)`；",
                "  4. `fit_custom_model(script_source, history, spec, *, future=None, config=None, "
                "timeout=180.0) -> handle` / "
                "`predict_custom_model(handle, history, spec, *, future=None)`；",
                "  5. `predict_artifact(digest, payload, *, future=None, history_columns=None, "
                "future_columns=None, segment_id=None, spec=None)` / "
                "`load_artifact_tensors(digest)`（内置序列/表格制品均支持直接传原始 `history` + `future` + `spec` "
                "调用，亦支持 Track-1 `.onnx` 与 Track-2 `model_def.py` 制品）。",
                "- **`template/model_tools.json` 声明规范**：使用 `\"schema\": \"ecogym.model-tools/1\"` 声明 "
                "`pretrained` / `trainers` / `artifacts`。"
                "**所有 `alias` 必须为领域无关标识符**（满足 `term_problems` 校验，禁止出现任务/领域专有词）。"
                "`pretrained`/`trainers` 每项**必须**是含 `\"alias\"` 与 `\"model_id\"` 的 JSON 对象"
                "（**禁止写 `\"trainer_id\"` 或裸字符串**），`artifacts` 每项**必须**含 `\"alias\"` 与 `\"digest\"`；"
                "跨任务独立训练制品应基于列无关/角色投影特征或通道独立时序输入；"
                "依赖特定列结构的模型请优先使用 `fit_custom_model` / `fit_tabular` / `fit_sequence` 按任务因果现训：",
                "  ```json",
                '  {"schema": "ecogym.model-tools/1", "pretrained": [{"alias": "tsfm_a", "model_id": "chronos3_cov"}],',
                '   "trainers": [{"alias": "seq_a", "model_id": "dlinear_revin"}],',
                '   "artifacts": [{"alias": "art_a", "digest": "<64-hex-digest>"}]}',
                "  ```",
                "",
            ]
        else:
            gen2_ablation_lines = (
                [
                    f"- **第 {generation} 代自主建模实证指引（当前 `artifacts == 0`）**："
                    "当前尚无已归档模型制品。请结合 `METHOD_RESEARCH.md` 蓝图与当前任务形态，"
                    "为 **1 个候选槽位** 落地一次可定量验证的建模实验——"
                    "既可自主编写从零训练脚本（读入 `fit_future`，导出 Track-1 `.onnx` 或 "
                    "Track-2 `model_def.py` + `.safetensors`）并调用 `train_standalone_model(..., eval_scope='fast')`，"
                    + (
                        "也可按调研证据通过 `install_model_package` / `download_model_weights` "
                        "动态获取开源框架或权重并在无网 GPU 沙箱内通过 `train_standalone_model` 或 "
                        "`fit_custom_model` 离线封装、微调或集成，"
                        if acquire_on
                        else ""
                    )
                    + "获取真实的 OOF 增益与反事实探针通过率（自动写入 `evidence/model_artifacts.md`），"
                    "再经 `screen_templates` 严格消融。",
                ]
                if (training_on and eff_art_count == 0 and (generation >= 2 or stagnant_rounds >= 1))
                else []
            )
            acquire_tools_lines = (
                [
                    "  - `search_hf_hub(query='', pipeline_tag='', repo_id='', limit=5)` / "
                    "`search_pypi(package_name='', query='', limit=5)`："
                    "结构化查询 HuggingFace Hub 模型仓库与 PyPI 软件包元数据；",
                    "  - `install_model_package(packages, reason='')`：按你的调研决策，在宿主机受控向隔离 "
                    "`model-python` 按需安装开源 PyPI 建模框架（严格 PEP 508 校验、锁定 CUDA `torch` 版本、"
                    "记录至 `evidence/acquired_resources.md`）；",
                    "  - `download_model_weights(repo_id, revision='', allow_patterns=None, "
                    "ignore_patterns=None, reason='')`：按你的调研决策，在宿主机受控从 HuggingFace "
                    "下载公开模型权重至无网沙箱只读目录 `ECOGYM_ACQUIRED_MODELS_DIR`"
                    "（记录至 `evidence/acquired_resources.md`，后续在隔离 GPU 沙箱内 "
                    "`local_files_only=True` 离线使用）；",
                ]
                if acquire_on
                else []
            )
            path_b_lines = (
                [
                    "     - **路径 B（基于调研证据自主动态获取开源框架与权重）**：先读 `METHOD_RESEARCH.md`"
                    "（含独立调研阶段核验并给出的精确 PyPI 包规格与 HuggingFace `owner/repo` ID；"
                    "若本会话本身开启了 `web_search` 也可补充检索）与 `evidence/acquired_resources.md`"
                    "（优先复用已获取资源），"
                    "再由你自主决定是否通过 `install_model_package` 安装所需 PyPI 框架、"
                    "通过 `download_model_weights` 下载公开 HuggingFace 权重；"
                    "下载完成后，在无网 GPU 沙箱内通过 `ECOGYM_ACQUIRED_MODELS_DIR` + `local_files_only=True` "
                    "经 `train_standalone_model(trainer_or_script=...)`"
                    "（导出 `model_def.py` + 权重）或单任务 `fit_custom_model` "
                    "完成离线封装、微调、残差校准或集成。",
                ]
                if acquire_on
                else [
                    "     - **路径 B（单任务因果现训）**：针对跨领域异构 Schema，"
                    "在 `template/predictor.py` 的 `Predictor.fit(history, future=...)` 中用 "
                    "`ecogym_models.fit_custom_model` / `predict_custom_model`"
                    "（或带 `future` 的 `fit_sequence` / `fit_tabular`）"
                    "按任务从零因果现训自研神经网络/状态空间/物理约束模型。",
                ]
            )
            acquire_api_line = (
                [
                    "  5. `ecogym_models.list_acquired_models()` / `ecogym_models.list_acquired_packages()` / "
                    "`ecogym_models.acquired_model_path(repo_id)`：在无网沙箱内只读查询已动态获取的本地模型权重目录"
                    "与包列表（配合 `ECOGYM_ACQUIRED_MODELS_DIR` 与 `local_files_only=True` 离线加载）。",
                ]
                if acquire_on
                else []
            )
            acquire_status_str = (
                "；按需动态获取开关：`开启`（**环境未预下载任何模型，装什么/下什么完全由你依据调研证据决定**）"
                if acquire_on
                else "；按需动态获取开关：`关闭`"
            )
            mode_b_section = [
                "## 自主调研 → 自主设计训练 或 按需动态获取（Mode B · 零预下载模型权重）"
                if acquire_on
                else "## 自主调研 → 架构设计 → 自主训练（Mode B · 零预下载模型权重）",
                "",
                f"本轮已启用 **自主建模 Mode B 模式**（宿主硬件：{hw_label}；"
                "裁判协议 `causal_stream/3`，训练与推理全程无网络降权沙箱隔离；"
                "**系统未预先下载任何外部基础模型权重**）："
                "宿主 `model-python` 提供通用深度学习与科学计算算子底座（`torch`、`torchdiffeq`、`lightgbm`、"
                "`xgboost`、`catboost`、`scikit-learn`、`scipy`、`safetensors`、`onnx`、`onnxruntime`）。"
                + (
                    "**你可以基于调研证据平等自由选择（或组合）：从零自主设计训练新架构，"
                    "或按需动态安装开源 ML 框架并下载公开预训练权重离线微调/封装/集成**；"
                    if acquire_on
                    else ""
                )
                + "模型进化与普通 Harness 进化并行协同（`instructions.md`、`skills/`、`memory/`、`hooks/`、"
                "外生特征工程、物理单调约束与在线残差融合照常演化，并在同一统计门控下配对竞争）。",
                "",
                f"- 预置外挂基座开关：`关闭`（零预下载）；自主训练开关：`{'开启' if training_on else '关闭'}`"
                + (
                    f"（内置训练器：`{', '.join(enabled_tr[:8])}`{'…' if len(enabled_tr) > 8 else ''}；"
                    "且完全开放自定义 `.py` 训练脚本与单任务 `fit_custom_model`）"
                    if enabled_tr else "（完全开放自定义 `.py` 训练脚本与单任务 `fit_custom_model`）"
                )
                + acquire_status_str
                + f"；独立训练护栏：单次 ≤ `{cfg.model_train_seconds:.0f}s`，"
                f"每代最多 `{cfg.model_max_trains_per_gen}` 次。",
                "- **专用 MCP 工具**：",
                "  - `list_model_tools()`：查看硬件/CUDA 状态、可用内置训练器、已有自训制品、"
                "已获取的包/权重与本代剩余训练次数；",
                *acquire_tools_lines,
                "  - `train_standalone_model(name, kind, trainer_or_script, feature_schema={}, config={}, "
                "eval_scope='fast', parent_artifact_digest='', optimization_note='', control_blind=None)`："
                "严格仅在训练任务 "
                "`calibration_fit_prefix`（`ecogym.prefix-data/2`，**完整包含 `fit_future` 与 `future_columns`**）"
                "上运行你编写的无网自定义 GPU `.py` 训练脚本（或内置训练器），导出 **Track-1 `.onnx`** 或 "
                "**Track-2 `model_def.py` + `.safetensors`/`.npz`** 不可变无 pickle 制品，保存后**自动在 "
                "`calibration_pre`/`calibration_uq` 上评测 OOF 增益、`err_corr`、`blend_uq_gain` 与反事实探针通过率**"
                "并回写 `evidence/model_artifacts.md`（源码自动归档至 `evidence/trainers/`）。",
                "- **两条平等自主建模路径（无预设偏见，完全由证据驱动）**：",
                "  1. **依据调研与数据形态自主决策**：先读 `METHOD_RESEARCH.md` 与 `evidence/`，"
                "在两条平等路径中自由选择或组合：\n"
                "     - **路径 A（从零自主设计与训练）**：针对任务结构与物理单调性约束，自主设计架构"
                "（如 PyTorch / Neural ODE / TiDE / N-BEATSx / SSM / 物理单调约束网络 / GBDT），"
                "经跨任务 `train_standalone_model(trainer_or_script=...)`"
                "（读入 `values` + `fit_future`，导出 `.onnx` 或 "
                "`model_def.py` + `.safetensors`）或单任务 `ecogym_models.fit_custom_model` 从零因果训练；\n"
                + "\n".join(path_b_lines),
                "  2. **基于实测指标跨代迭代**：每次改进已有制品前，先读 `evidence/model_artifacts.md`"
                + (
                    "与 `evidence/acquired_resources.md`（直接复用已下载权重与已安装包，避免重复下载）"
                    if acquire_on
                    else ""
                )
                + "（核查 `device_used`/`inference_track`、`wf`/`err_corr`/`blend_wf`、`probe_pass_rate`、失败避坑记录"
                "与下游采纳状态）及 `evidence/trainers/` 历史源码，定向迭代架构/微调/损失/单调约束，并传入 "
                "`parent_artifact_digest` 与 `optimization_note` 记录谱系。",
                "  3. **严格消融与探针校验**：任何写入 `template/model_tools.json` 的制品或 `fit_custom_model` 架构，"
                "都须在 `variants/` 中用 `screen_templates` 与无该组件基线成对消融，并确保反事实探针合规；"
                "无稳定净增益则果断移除。",
                *gen2_ablation_lines,
                *untested_trainer_lines,
                *zero_acquire_lines,
                "- **模板内 `ecogym_models` 自主建模 API**"
                "（在 `template/predictor.py` 中直接 `import ecogym_models`）：",
                "  1. `fit_custom_model(script_source, history, spec, *, future=None, config=None, "
                "timeout=180.0) -> handle` / "
                "`predict_custom_model(handle, history, spec, *, future=None)`："
                "无网降权 GPU `model-python` 沙箱内按任务因果现训、微调或封装"
                "（支持从零自研 PyTorch/`torchdiffeq`/单调约束/状态空间架构，"
                + ("以及离线加载 `ECOGYM_ACQUIRED_MODELS_DIR` 中的已获取权重，" if acquire_on else "")
                + "脚本定义 `fit(history, spec, future=None, config=None)` 与 "
                "`predict(weights, history, spec, future=None, meta=None)`）；",
                "  2. `predict_artifact(digest, payload, *, future=None, history_columns=None, "
                "future_columns=None, segment_id=None, spec=None)` / "
                "`load_artifact_tensors(digest)`："
                "调用跨任务无 pickle 制品"
                "（支持内置序列/表格制品直接传原始 `history` + `future` + `spec`，"
                "以及 Track-1 `.onnx` 或 Track-2 沙箱 `model_def.py` + `.safetensors`/`.npz`）；",
                "  3. `fit_sequence(trainer_id, history, spec, *, future=None, future_columns=None, "
                "config=None, seed=0) -> handle` / "
                "`predict_sequence(handle, history_tail, *, future=None, future_columns=None, spec=None)`；",
                "  4. `fit_tabular(model_id, X_train, y_train, *, config=None, seed=0) -> handle` / "
                "`predict_tabular(handle, X_test)` / `predict_tabular_batch(requests)`"
                "（支持 `catboost` / `tabm` / `realmlp` 等；"
                "轻量 `lightgbm`/`xgboost`/`sklearn` 优先沙箱直调零 IPC；"
                "多目标务必拼成 `(n_targets, F)` 并调用 `predict_tabular_batch`）；",
                *acquire_api_line,
                "- **`template/model_tools.json` 声明规范**：使用 `\"schema\": \"ecogym.model-tools/1\"` 声明 "
                "`trainers` / `artifacts`。"
                "**所有 `alias` 与 `kind` 必须为领域无关标识符**"
                "（满足 `term_problems` 校验，禁止出现任务/领域专有词）；"
                "`trainers` 每项**必须**是含 `\"alias\"` 与 `\"model_id\"` 的 JSON 对象"
                "（**禁止写 `\"trainer_id\"` 或裸字符串**），`artifacts` 每项**必须**含 `\"alias\"` 与 `\"digest\"`"
                "（未用到的数组可省略或留空 `[]`）：",
                "  ```json",
                '  {"schema": "ecogym.model-tools/1",',
                '   "trainers": [{"alias": "seq_a", "model_id": "dlinear_revin"}],',
                '   "artifacts": [{"alias": "art_a", "digest": "<64-hex-digest>"}]}',
                "  ```",
                "",
            ]
    return "\n".join([
        f"# 第 {generation} 代：改进 Harness",
        "",
        *([relay_note.strip(), ""] if relay_note.strip() else []),
        "## 内循环",
        "",
        "每个回合，DSH 智能体按一版 Harness 独立解一个训练任务：读可见数据（隐藏期之前的部分），"
        "可以用 `web_search` 查资料，"
        f"自己写代码、做实验，用 ecogym 工具做本地检验和提交；每个回合限时 {episode_minutes:g} 分钟、"
        f"{episode_tokens:,} 计费 token。宿主在隐藏期（`model_selection`）上逐时刻运行被评分的程序并打分："
        "每格技能 = (RMSE基线 − RMSE) / max(RMSE, RMSE基线)，缺失的预报按 −1 计，总分是逐格加权平均。",
        "",
        selection_rule_text(local_selection) +
        "本地检验期比隐藏期短得多，智能体在本地的小幅提升常常不能在隐藏期上成立。"
        "所以模板的好坏直接决定回合成绩的下限，智能体只在本地明显好过模板时才会改变它。"
        "请保持 `instructions.md` 简洁克制，**禁止注入无条件提前 `keep_start` 规则**（必须保留 `TASK.md` "
        "的“前 2 次本地实验无净增益后允许干净重写”逃生阀）；仅当起始模板已在可见本地检验期显著高于参考基线"
        "且洁净重写仍无法超越时，才调用 `keep_start` 保留起始模板。"
        "回合摘要里写明了每个回合评的是哪个程序。",
        "",
        "## 训练任务",
        "",
        "| 任务 | 目标 | 时距（步） | 步长 | 隐藏期计分起点 | 参考成绩（隐藏期，宿主内置方法） |",
        "|---|---|---|---|---|---|",
        *_task_rows(tasks, benches),
        "",
        "## 比较与采纳",
        "",
        f"本代每个通过检查的候选和在任版本在每个训练任务上各跑 {repeats} 个回合，按任务交替排队、预算相同，"
        "看到的专家意见也相同（本代开始时账本里的内容）。候选 − 在任的增益按任务配对，"
        + interval_text + "采纳需要同时满足：",
        "",
        f"1. 各任务平均增益大于 {gates.min_delta}；",
        f"2. 区间下限大于 0（置信度按实际比较的候选数 K 做 Bonferroni 调整，为 1 − {1 - gates.confidence:.2g}/K："
        f"{len(names)} 个候选都通过检查时是 {confidence:.1%}，即单侧 {(1 - confidence) / 2:.2%}"
        + (f"；{rank_rule}" if rank_rule else "") + "）；",
        f"3. 没有任务的损失超过 {gates.task_cap} 且它自己的 {gates.confidence:.0%} 区间整体低于 0"
        "（两个版本在这个任务上都至少有 2 个回合时才判断：只有一个回合时区间不含回合间的随机差异）。",
        *(
            [
                "4. 关键时距平均损失不超过上限："
                + "、".join(f"h={h} ≤ {cap:g}" for h, cap in gates.max_horizon_loss)
                + "。"
            ]
            if gates.max_horizon_loss
            else []
        ),
        *(
            [
                (
                    f"- 声明了反事实物理探针的任务必须通过校准探针门控（`require_probes = true`，"
                    f"目标通过率 ≥ {float(gates.min_probe_pass_rate):.0%} 且不得较在任退步超过 "
                    f"{float(getattr(gates, 'probe_regression_tol', 0.02)):.0%}，任何探针报错均 fail-closed；"
                    "`screen_templates(scope=\"fast\")` 已同步返回探针通过率与失败项预警，请在调优初期即修复控制通路，"
                    "`check_candidate` 也会提前拦截未达标候选）；"
                )
                if getattr(gates, "min_probe_pass_rate", None) is not None
                else (
                    "- 所有声明了反事实物理探针的任务必须通过探针检查"
                    "（`require_probes = true`，`check_candidate` 会提前拦截未通过候选）；"
                )
            ]
            if getattr(gates, "require_probes", False)
            else []
        ),
        *(
            [
                f"- 所有声明了诊断检查的任务，裁剪前物理/约束违例率不得超过 "
                f"{gates.max_diagnostic_violation_rate:.2%}（`max_diagnostic_violation_rate`）。"
            ]
            if getattr(gates, "max_diagnostic_violation_rate", None) is not None
            else []
        ),
        "",
        *([fast_track_note.strip(), ""] if fast_track_note.strip() else []),
        "通过的候选中增益最大的一个成为新的在任版本。在任版本在以后的每一代都会重新运行，它的成绩估计会越来越准。"
        "与在任版本或以往比较过的候选内容相同的候选不会运行。"
        "被采纳的版本最后还要在你看不到的留出任务和更晚的封存时期上各验证一次。",
        "",
        "## 你的产出",
        "",
        f"- 候选：{candidate_list}{seed_note}，直接修改，"
        "或先用 `reset_candidate` 换成在任版本或某个存档版本；",
        "- 理由：写在工作区根目录的 `proposals/<名字>.md`（已有模板），不要放进候选目录——候选目录里的每个文件都会成为"
        "这个 Harness 的一部分，交给内循环智能体；建议在提案顶部添加结构化假设头（YAML Frontmatter）"
        "以便宿主自动核销：\n"
        "  ```yaml\n"
        "  ---\n"
        "  base: incumbent\n"
        "  evidence_refs: [triage.md, data_atlas.md]\n"
        "  mechanism_tags: [cross_target_coupling]\n"
        "  edit_scope: [template_feature]\n"
        "  expected_direction: {overall: '+', h1: '+', h6: '+'}\n"
        "  expected_groups: {all: '+'}\n"
        "  falsification: '若目标时距在隐藏期未见正增益则推翻'\n"
        "  ablation_variants: []\n"
        "  ---\n"
        "  ```",
        "- 用 `check_candidate` 检查每个候选。没有通过检查、与在任版本或以往比较过的版本相同的候选不会运行；"
        "两个候选的改动大部分相同时会有提醒。可选 `hooks/audit_submission.py` 会做语法与沙箱冒烟测试。",
        *(
            [
                "- **纯模板约束（`force_template_only=True`）**：本阶段仅允许修改 `template/` 下文件"
                "（及 `harness.toml` `summary`），**禁止改动 `instructions.md`、`skills/`、"
                "`memory/`、`hooks/` 或 `[agent]` 设置**；"
                "`check_candidate` 会硬拦截任何非模板外壳改动，以保证全部候选可直通确定性模板评测。",
            ]
            if force_template_only
            else []
        ),
        *(
            _render_bootstrap_brief_section(
                bootstrap_frontier=bootstrap_frontier,
                bootstrap_probe_floor=bootstrap_probe_floor,
                min_probe_pass_rate=getattr(gates, "min_probe_pass_rate", None),
            )
            if bootstrap_mode
            else []
        ),
        *(
            [
                "- **可见本地智能体参考基线（`agent_local_baseline`，零隐藏期泄漏）**："
                "`screen_templates` 已注入各任务可见本地 `calibration_uq` 参考分并汇报 "
                "`agent_local_ref` 与 `gap_vs_agent_local`；若任意任务触发 `anchoring_risk_warning`"
                f"（本地分 ≥ {WEAK_START_THRESHOLD:.2f} 且落后参考分 > {abs(ANCHORING_RISK_GAP_THRESHOLD):.3f}），"
                f"请针对短板组补强使其跨过 `agent_local_ref + {ANCHORING_BREAKOUT_MARGIN:.2f}` 目标破壁线。",
            ]
            if agent_local_baseline
            else []
        ),
        *([operator_guide.strip(), ""] if operator_guide.strip() else [""]),
        "## 批量试模板（`variants/`）",
        "",
        f"每个候选要 {repeats} × {len(tasks)} 个回合、约一小时才知道结果，每代只有 {len(names)} 个；"
        "模板在本地检验期上跑一遍只要几秒。所以先在 `variants/` 里多试：把模板复制成扁平目录"
        "（`rm -rf variants/<名字> && cp -r candidates/a/template variants/<名字>`，"
        "确保 `predictor.py` 直接位于 `variants/<名字>/` 根目录），各改一处，调用 `screen_templates` 比较"
        f"（单次最多 {SCREEN_LIMIT} 个，每个会话总配额 {SCREEN_TOTAL} 个），再把最好的复制进候选。"
        "**多变体探索请先调用 `screen_templates(variants, scope=\"fast\")`**（每数据集组抽 1 个代表任务先做快筛、"
        "按比例扣减配额并节省时间），筛选出入围变体后再调用 `screen_templates(variants, scope=\"full\")` "
        "在全部训练任务上做全量双折终筛。"
        "可以用它扫一个参数的几个取值、比较几种结构，或检查两个改动叠在一起是否还有效。"
        "以多个任务的平均增益和更好的任务数为准：单个任务上的本地差别常常在隐藏期上不成立。"
        "`variants/` 不属于任何 Harness，不会交给内循环智能体。",
        "",
        "## 存档（`archive/`）",
        "",
        *_archive_rows(archived or {}),
        "## harness.toml 的 [agent]（DSH 设置）",
        "",
        f"- `model`：`<提供方>/<模型>` 或 DeepSeek 模型 id。{pinned}",
        "- `reasoning_effort`：off、low、high、max",
        "- `web_search`：true 或 false",
        "- `subagent_depth`：0–2，0 表示不用子智能体",
        "- `parallel_tool_calls`：1–16，一步内并行的工具调用数",
        "",
        "## 限制",
        "",
        "- 文件类型 .md .py .toml .txt .json .yaml .yml .csv；最多 300 个文件、4 MB；不能有符号链接。",
        "- 预测程序在裁判的沙箱里运行：只有 Python 标准库和 numpy、pandas、scipy、scikit-learn、statsmodels、"
        "lightgbm、xgboost"
        + (" 以及宿主注入的 `ecogym_models` 工具客户端" if mode_b else "")
        + "，不能联网；"
        f"fit ≤ {limits.fit_seconds:.0f} 秒，单次 forecast ≤ {limits.forecast_seconds:.0f} 秒，"
        f"拟合加全部预报 ≤ {limits.total_seconds:.0f} 秒。",
        f"- 不能出现训练任务的专有名称：{'、'.join(f'`{term}`' for term in forbidden)}。",
        "",
        *mode_b_section,
        "## 证据（`evidence/`）",
        "",
        "- `triage.md`：零 LLM 自动分诊报告（模板结构复杂度与衰减诊断、本地检验期分相位 MSE 占比/因果工况残差剖析、"
        "提交损耗、本地→隐藏期过拟合反转、分时距瓶颈、技能激活归因 ACT 及成本效率 HDA）；建议最先阅读；",
        *(
            [
                "- `experience_bank.md`：确认式结构化进化经验库（已确认有效机制、时距/数据组边界条件、"
                "本地→隐藏期过拟合陷阱、已证伪死路、已合入当前在任模板清单，以及 7 维正交机制覆盖度盲区审计）；"
            ]
            if has_experience_bank
            else []
        ),
        *(
            [
                "- `attribution_ledger.md`：四维确定性对账账本（改动机制/符号 ↔ 事前预期 ↔ 本地双折 ↔ 隐藏期多维实测"
                "与 6 态确认裁决、CONFOUNDED_BUNDLE 标记及高惊奇反转预警）；"
            ]
            if has_attribution_ledger
            else []
        ),
        *(
            [
                "- `lineage_chain.md`：祖先谱系因果链（seed→在任每跳采纳机制与分时距增益）"
                "及当前在任节点上已证伪的派生分支日志；"
            ]
            if has_lineage_chain
            else []
        ),
        *(
            [
                "- `trial_journal.md`：跨代持久化的 `screen_templates` 本地试错账本"
                "（保留正交低相关原型、已证伪原型与单因子消融分解）；"
            ]
            if has_trial_journal
            else []
        ),
        *(
            [
                "- `data_atlas.md`：零 LLM 全域可见数据图谱与双折残差体检（按天气/数据集组 `N_eff` 统计覆盖异质性与"
                "漂移、在任模板选列审计 `A_data`、残差 Lag-1 自相关与跨目标耦合、以及 Thresholdout 式 `pre` 提议 + "
                "`uq` 1-bit 同号确认的 Top 未捕获因果信号，物理零暴露 `uq` 原始残差）；建议紧随 `triage.md` 阅读；"
            ]
            if has_data_atlas
            else []
        ),
        *(
            [
                "- `crossover_brief.md`：帕累托互补踏脚石父本的 `template/` 核心代码 Diff 并列对照"
                "（平台期做算子交叉合并时直接参考）；"
            ]
            if has_crossover_brief
            else []
        ),
        *(
            [
                "- `train_prefix_schema.json`：只读的 `calibration_fit_prefix` Schema 与数组维度/类型预览"
                "（各任务的 `columns`、`targets`、`actions`、`has_segment_id` 及 `fit_future`/`arrays` 形状，"
                "零原始数据与零隐藏期泄漏）；编写自定义 `.py` 训练脚本前请先阅读；"
            ]
            if mode_b
            else []
        ),
        *(
            [
                "- `model_artifacts.md`：本运行独立训练模型制品汇总"
                "（训练器、关键超参、`metrics.json` 诊断、跨代谱系、近期失败/超时避坑记录、"
                "严格样本外 `pre`/`uq` 参考分及下游候选采纳/拒收/消融状态）"
                + ("；历史自定义训练脚本已落盘于 `evidence/trainers/` 可直接读取迭代；" if has_model_trainers else "；")
            ]
            if has_model_artifacts
            else []
        ),
        *(
            [
                "- `acquired_resources.md`：智能体按需动态安装的 PyPI 建模框架与下载的 HuggingFace 本地只读权重清单"
                "（含本地路径、版本与用途；后续代优先直接离线复用，切勿重复下载）；"
            ]
            if has_acquired_resources
            else []
        ),
        "- `innovations.md`："
        "内循环踏脚石代码 Diff 池（自动提取未跨过单回合替换门槛但多窗口一致为正的物理特征与模型改动，"
        "含完整代码路径与 diff；平台期请优先浏览并移植到 `variants/` 做跨任务 `screen_templates` 验证）；",
        "- `overview.md`：各版本在各训练任务上的隐藏期成绩、在任版本的逐格技能、各版本几个回合的预报平均后的成绩、"
        "上一代的比较结果，以及在任版本一路被采纳时的增益（采纳记录）；",
        "- `archive.md`：以往所有候选的改动、提案、结果和原因，以及评审员的笔记；",
        "- `lessons.md`：内循环智能体在各回合记下的发现、经验和无效方向；",
        "- `contrasts.md`：同一版本在同一任务上成绩最好和最差的回合、两者评分程序的差别；",
        "- `prior_runs.md`（如果有）：训练任务都在本次之内的以往运行里各候选的结果和评审员的笔记；",
        "- `expert.md`：领域专家的意见（如果有）；",
        "- `episodes/<回合>/summary.md` 和 `submission/`：每个回合的成绩、时间线、笔记、工具使用、错误、"
        "最终回复和被评分的代码；",
        "- `episodes/<回合>/transcript.md`：这个回合智能体的会话记录（推理、工具调用和结果，过长处保留首尾）。"
        "摘要只告诉你结果，会话记录告诉你智能体是怎么做的：时间花在哪里、在哪一步走偏、为什么本地分和隐藏期不一致。"
        "文件较大，先看摘要和 `contrasts.md`，再针对具体问题读或用 grep 查。",
        "",
        "## 预算",
        "",
        f"{minutes:g} 分钟，截止约 {ends}（机器休眠的时间不计，剩余时间以 `task_info` 为准）；"
        f"最多 {tokens:,} 个计费 token。"
        "到截止时间时会话会被终止，以当时的候选目录为准。",
        "",
    ])


def _warm_incumbent_evals(
    *,
    incumbent: Harness,
    tasks: Sequence[TaskSpec],
    benches: Mapping[str, Any],
    runtime: Any,
    limits: Limits,
    workers: int,
    cancel: threading.Event | None,
    shared_judged: dict[tuple[Any, ...], dict[str, dict[str, Any]]],
    shared_evals: dict[tuple[Any, ...], dict[str, Any]],
    local_evals: Mapping[str, Any] | None,
    pre_evals: Mapping[str, Any] | None,
    model_context: Any | None = None,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Reuse or pre-warm incumbent ``LOCAL_STAGE`` and ``PRE_LOCAL_STAGE`` evaluations so both ``data_atlas.md``
    and ``EvolverTools.incumbent_smoke()`` / ``incumbent_pre_smoke()`` hit cache with ~0s net overhead."""

    resolved_local: dict[str, Any] = dict(local_evals or {})
    resolved_pre: dict[str, Any] = dict(pre_evals or {})
    inc_root = getattr(incumbent, "root", None)
    template = (inc_root / "template") if isinstance(inc_root, Path) else None
    if template is None or not (template / "predictor.py").is_file():
        return resolved_local, resolved_pre, False
    real_benches = [benches[t.id] for t in tasks if isinstance(benches.get(t.id), Bench)]
    if not real_benches or len(real_benches) != len(tasks):
        return resolved_local, resolved_pre, False
    try:
        tpl_dig = template_digest(template)
    except OSError:
        return resolved_local, resolved_pre, False

    mt_dig = (
        str(getattr(model_context, "digest", "") or "")
        if (model_context is not None and getattr(model_context, "enabled", False))
        else ""
    )
    local_key = smoke_cache_key(
        LOCAL_STAGE, tpl_dig, tuple(b.digest for b in real_benches), limits, model_tools_digest=mt_dig
    )
    if local_key in shared_evals:
        shared_evals[local_key] = shared_evals.pop(local_key)
        if len(resolved_local) < len(real_benches):
            resolved_local = dict(shared_evals[local_key])
    pre_benches = [b for b in real_benches if calibration_pre_stage(b) is not None]
    pre_key = (
        smoke_cache_key(
            PRE_LOCAL_STAGE, tpl_dig, tuple(b.digest for b in pre_benches), limits, model_tools_digest=mt_dig
        )
        if pre_benches
        else None
    )
    if pre_benches and pre_key is not None and pre_key in shared_evals:
        shared_evals[pre_key] = shared_evals.pop(pre_key)
        if len(resolved_pre) < len(pre_benches):
            resolved_pre = dict(shared_evals[pre_key])

    if not isinstance(runtime, Runtime):
        return resolved_local, resolved_pre, False

    warmed_any = False
    stage_jobs: list[tuple[str, list[Bench], tuple[Any, ...], dict[str, Any]]] = []
    if len(resolved_local) < len(real_benches):
        stage_jobs.append((LOCAL_STAGE, real_benches, local_key, resolved_local))
    if pre_benches and pre_key is not None and len(resolved_pre) < len(pre_benches):
        stage_jobs.append((PRE_LOCAL_STAGE, pre_benches, pre_key, resolved_pre))
    if not stage_jobs:
        return resolved_local, resolved_pre, False
    if cancel is not None and cancel.is_set():
        raise Cancelled("judging was cancelled")

    max_workers = check_workers(workers)
    with tempfile.TemporaryDirectory(prefix="warm-incumbent-", dir=scratch_root()) as tmp:
        tmp_root = Path(tmp)
        for stage_name, stage_benches, stage_key, target_map in stage_jobs:
            if cancel is not None and cancel.is_set():
                raise Cancelled("judging was cancelled")

            def _run_one(index: int, *, _stage: str = stage_name, _benches: list[Bench] = stage_benches) -> tuple[
                dict[str, Any], Any
            ]:
                if cancel is not None and cancel.is_set():
                    raise Cancelled("judging was cancelled")
                prog_dir = tmp_root / f"{_stage}-{index}"
                shutil.rmtree(prog_dir, ignore_errors=True)
                shutil.copytree(template, prog_dir)
                judge_extra = (
                    {"model_context": model_context}
                    if (model_context is not None and getattr(model_context, "enabled", False))
                    else {}
                )
                report, evaluation = _call_judge_program(
                    judge_program,
                    _benches[index],
                    prog_dir,
                    _stage,
                    runtime,
                    limits=limits,
                    cancel=cancel,
                    check_runtime_diagnostics=(_stage == LOCAL_STAGE),
                    **judge_extra,
                )
                if report.get("status") == "ok":
                    fd = _forecast_digest(evaluation)
                    if fd is not None:
                        report = {**report, "forecast_digest": fd}
                return report, evaluation

            try:
                with ThreadPoolExecutor(
                    max_workers=min(len(stage_benches), max_workers), thread_name_prefix="warm-incumbent"
                ) as pool:
                    pairs = list(pool.map(_run_one, range(len(stage_benches))))
            except Cancelled:
                raise
            except (OSError, ValueError, RuntimeError):
                continue
            warmed_any = True
            reports = {bench.task.id: pair[0] for bench, pair in zip(stage_benches, pairs, strict=True)}
            evals = {
                bench.task.id: pair[1]
                for bench, pair in zip(stage_benches, pairs, strict=True)
                if pair[0].get("status") == "ok" and pair[1] is not None
            }
            target_map.update(evals)
            if all(rep.get("status") == "ok" for rep in reports.values()):
                shared_judged.pop(stage_key, None)
                while len(shared_judged) >= MAX_SHARED_JUDGED:
                    shared_judged.pop(next(iter(shared_judged)), None)
                shared_judged[stage_key] = copy.deepcopy(reports)
                if len(evals) == len(stage_benches):
                    shared_evals.pop(stage_key, None)
                    while len(shared_evals) >= MAX_SHARED_EVALS:
                        shared_evals.pop(next(iter(shared_evals)), None)
                    shared_evals[stage_key] = dict(evals)
    return resolved_local, resolved_pre, warmed_any


def run_evolver(*, run_id: str, generation: int, incumbent: Harness, suite: SuiteSpec, tasks: Sequence[TaskSpec],
                benches: dict[str, Bench], view: dict[str, Any], ledger_path: Path, settings: EvolverSettings,
                repeats: int, episode_minutes: float, episode_tokens: int, model: str | None, limits: Limits,
                expert_text: str = "", cancel: threading.Event | None = None, workers: int = 4,
                method_research: str = "internal", method_registry: MethodRegistry | None = None,
                local_selection: str = DEFAULT_LOCAL_SELECTION, starting: Harness | None = None,
                starting_label: str | None = None, extra_archived: Mapping[str, Harness] | None = None,
                extra_known: Mapping[str, str] | None = None, relay_note: str = "",
                allow_discovery: bool = True, stage_tag: str = "",
                inherited_discovery: Mapping[str, Any] | None = None, fast_track_note: str = "",
                shared_judged: dict[tuple[Any, ...], dict[str, dict[str, Any]]] | None = None,
                shared_evals: dict[tuple[Any, ...], dict[str, Any]] | None = None,
                local_evals: Mapping[str, Any] | None = None,
                pre_evals: Mapping[str, Any] | None = None,
                use_prior_runs: bool | None = None,
                model_context: Any | None = None,
                model_acquire_enabled: bool | None = None,
                agent_local_baseline: Mapping[str, float] | None = None,
                bootstrap_mode: bool = False,
                bootstrap_frontier: Sequence[Mapping[str, Any]] = (),
                force_template_only: bool = False,
                bootstrap_probe_floor: float | None = None,
                ) -> dict[str, Any]:
    """One evolver session. ``inherited_discovery``: the research an earlier relay stage of this generation
    handed over (``fold.round_discovery``); a session that runs no discovery of its own reads it as its handoff,
    with its own web search off as after any discovery, and records it as ``inherited_discovery``.
    ``fast_track_note``: how this generation's template-only candidates would be compared (``EVOLVE.md``)."""

    if method_research not in METHOD_RESEARCH_MODES:
        raise ValueError(f"method_research must be one of {', '.join(METHOD_RESEARCH_MODES)}")
    if method_research == "internal":
        method_registry = None
    elif method_research == "supplied" and (method_registry is None or not method_registry.available()):
        raise ValueError("supplied method research needs at least one host-supplied method")
    runtime = discover_runtime()
    tag = run_id.partition(":")[2] or run_id
    stamp = time.strftime("%Y%m%d%H%M%S")
    name = f"evo-{tag}-g{generation}{stage_tag}-{stamp}"
    root = scratch_root() / name
    work = root / "work"
    trajectory = ecogym_home() / "trajectories" / name
    names = NAMES[: settings.candidates]
    started = clock.now()
    base_budget = settings.minutes * 60
    timeouts = settings.timeouts
    deadline = started + base_budget  # awake time: a sleeping machine spends none of it
    gateway = make_gateway(trajectory, tokens=settings.tokens, deadline=deadline,
                           model=settings.model)  # an unusable model fails before anything is created
    timeouts.apply(gateway, base_budget=base_budget, share=STALL_COMPENSATION_SHARE)
    gateway.tool_call_timeout_ms = max(
        2_400_000, int(limits.total_seconds * 1500), int(timeouts.stream_call_timeout * 1500)
    )
    search_broken, search_skip_reason = prior_search_broken(view)
    search_env_off = web_search_disabled()
    has_free_search = bool(getattr(gateway, "has_free_search", False))
    if has_free_search and search_broken and "鉴权失败" in search_skip_reason:
        # Prior DeepSeek-only auth failure does not block hybrid/free multi-source search.
        search_broken = False
        search_skip_reason = ""
    if search_env_off and not search_skip_reason:
        search_skip_reason = "已通过 ECOGYM_DISABLE_WEB_SEARCH 关闭网页检索。"
    has_search = bool(getattr(gateway, "has_search", gateway.has_deepseek))
    search_available = (
        method_research != "supplied"
        and has_search
        and bool(getattr(gateway, "search_enabled", True))
        and not search_env_off
        and not search_broken
    )
    search_responses = {"attempted": 0, "http_200": 0, "auth_failed": 0}
    search_lock = threading.Lock()

    def observe_search(call: dict[str, Any]) -> None:
        if "/anthropic/v1/" in str(call.get("path") or ""):
            with search_lock:
                search_responses["attempted"] += 1
                search_responses["http_200"] += call.get("status") == 200
                search_responses["auth_failed"] += call.get("status") in (401, 403)

    if method_registry is not None:
        method_registry.check_agent_isolation(root, runtime)
    session_shared_judged = shared_judged if shared_judged is not None else {}
    session_shared_evals = shared_evals if shared_evals is not None else {}
    mode_b = bool(model_context is not None and getattr(model_context, "enabled", False))
    warm_extra = {"model_context": model_context} if mode_b else {}
    resolved_local_evals, resolved_pre_evals, warmed_inc = _warm_incumbent_evals(
        incumbent=incumbent, tasks=tasks, benches=benches, runtime=runtime, limits=limits, workers=workers,
        cancel=cancel, shared_judged=session_shared_judged, shared_evals=session_shared_evals,
        local_evals=local_evals, pre_evals=pre_evals, **warm_extra,
    )
    if warmed_inc:
        started = clock.now()
        deadline = gateway.deadline = started + settings.minutes * 60
    inc_root = getattr(incumbent, "root", None)
    inc_tpl = (inc_root / "template") if isinstance(inc_root, Path) else None
    atlas = build_data_atlas(
        tasks, benches, incumbent_template=inc_tpl,
        pre_evals=resolved_pre_evals or None, local_evals=resolved_local_evals or None,
    )
    task_groups = {t.id: str(getattr(t, "dataset", "") or base_id(t.id)) for t in tasks}
    task_steps = {
        t.id: str(getattr(getattr(benches.get(t.id), "frame", None), "step", "") or "").strip()
        for t in tasks
    }
    abs_by_digest = extract_absolute_scores(view, task_groups=task_groups, task_steps=task_steps)
    inc_abs = abs_by_digest.get(incumbent.digest)
    inc_score = finite_float((inc_abs or {}).get("score"))
    if inc_score is None:
        inc_score = finite_float((inc_abs or {}).get("template_score"))
    prediction_cache: dict[str, Evaluation | None] = {}
    diversity = _call_with_optional_kwargs(
        version_diversity,
        view,
        benches.__getitem__,
        incumbent=incumbent.digest,
        cache=prediction_cache,
        optional_kwargs={"incumbent_score": inc_score},
    )
    all_collapsed_985 = bool(diversity.get("all_collapsed_985"))
    all_collapsed_990 = bool(diversity.get("all_collapsed_990"))
    recent_collapsed_985 = bool(diversity.get("recent_collapsed_985"))
    recent_collapsed_990 = bool(diversity.get("recent_collapsed_990"))
    collapsed_985 = all_collapsed_985 or recent_collapsed_985
    collapsed_990 = all_collapsed_990 or recent_collapsed_990

    # Pre-scan current run's model-family inventory & saturation (resolving artifact digests & excluding dead bridges)
    run_own_archived = archive_versions(view, incumbent, ())
    inc_cached_reports: Mapping[str, Any] | None = None
    if inc_tpl is not None and (inc_tpl / "predictor.py").is_file():
        inv_benches = [benches[t.id] for t in tasks if isinstance(benches.get(t.id), Bench)]
        if inv_benches:
            with contextlib.suppress(OSError):
                inc_inv_key = smoke_cache_key(
                    LOCAL_STAGE,
                    template_digest(inc_tpl),
                    tuple(b.digest for b in inv_benches),
                    limits,
                    model_tools_digest=(str(getattr(model_context, "digest", "") or "") if mode_b else ""),
                )
                inc_cached_reports = session_shared_judged.get(inc_inv_key)
    fam_inv = _collect_run_family_inventory(
        view,
        incumbent,
        run_own_archived=run_own_archived,
        model_context=(model_context if mode_b else None),
        incumbent_reports=inc_cached_reports,
        collapsed_985=collapsed_985,
    )
    artifact_family_map: dict[str, str] = fam_inv["artifact_family_map"]
    smoke_by_digest: dict[str, Mapping[str, Any]] = fam_inv["smoke_by_digest"]
    inc_families: frozenset[str] = fam_inv["inc_families"]
    run_families_by_digest: dict[str, frozenset[str]] = fam_inv["run_families_by_digest"]
    run_used_families: set[str] = fam_inv["run_used_families"]
    saturated_families: set[str] = fam_inv["saturated_families"]
    unused_ml_hints = unused_ml_families(
        run_used_families, runtime=runtime, model_context=(model_context if mode_b else None)
    )

    read_prior = (
        bool((view.get("config") or {}).get("use_prior_runs", False))
        if use_prior_runs is None
        else bool(use_prior_runs)
    )
    if read_prior:
        with Ledger(ledger_path) as ledger:
            prior = related_runs(ledger, view)
    else:
        prior = []
    exp_artifacts = build_experience_artifacts(view, prior=prior, task_groups=task_groups, diversity=diversity)

    events = Events(
        ledger_path, run_id,
        frozenset({
            "evolver_note", "expert_question", "evolver_screen",
            "evolver_model_trained", "evolver_model_train_failed",
            "evolver_resource_acquired",
        }),
    )
    mode_b_training_on = bool(
        mode_b and getattr(getattr(model_context, "config", None), "model_training_enabled", True)
    )
    mode_b_acquire_on = bool(
        mode_b
        and (
            model_acquire_enabled
            if model_acquire_enabled is not None
            else getattr(getattr(model_context, "config", None), "model_acquire_enabled", True)
        )
    )
    discovery = discovery_session = None
    inherited = False
    disc_kwargs = {"collapsed": True} if collapsed_990 else {}
    if allow_discovery and should_discover_methods(method_research, generation, view, **disc_kwargs):
        if search_available:
            discovery_root = root.with_name(name + "-discovery")
            if method_registry is not None:
                method_registry.check_agent_isolation(discovery_root, runtime)
            disc_hint = _discovery_bottleneck_hint(
                generation, view, tasks, min_delta=suite.gates.min_delta if suite is not None else 0.005,
                atlas_bullets=atlas.discovery_bullets,
                used_families=run_used_families if generation > 1 else (),
                saturated_families=saturated_families if generation > 1 else (),
                unused_ml_hints=unused_ml_hints if generation > 1 else (),
                blind_dimensions=(
                    (exp_artifacts["playbook"]["coverage"].get("blind_spots") or ())
                    if generation > 1 else ()
                ),
                refuted_mechanisms=(
                    [
                        str(e.get("title") or e.get("mechanism_id") or "")
                        for e in exp_artifacts["playbook_dead_ends"]
                    ]
                    if (generation > 1 or prior) else ()
                ),
            )
            disc_extra: dict[str, Any] = {"bottleneck_hint": disc_hint} if disc_hint else {}
            if mode_b:
                disc_extra["model_context"] = model_context
                disc_extra["event"] = events
                disc_extra["generation"] = generation
                disc_extra["model_acquire_enabled"] = mode_b_acquire_on
            discovery, discovery_session = _discover_methods(
                root=discovery_root, trajectory=trajectory.with_name(discovery_root.name), runtime=runtime,
                settings=settings, tasks=tasks, benches=benches, limits=limits, started=clock.now(), cancel=cancel,
                observe_search=observe_search, **disc_extra)
            discovery["search_responses"] = dict(search_responses)
            if (
                discovery.get("search_auth_failed")
                or (search_responses["http_200"] == 0 and search_responses["auth_failed"] > 0)
            ):
                search_broken = True
                search_available = False
                detail = (
                    f"（{search_responses['attempted']} 次尝试、0 次 HTTP 200）"
                    if search_responses["attempted"] > 0
                    else ""
                )
                search_skip_reason = (
                    f"本代独立调研阶段公开网页搜索鉴权失败{detail}，已自动关闭后续网页检索以节省评审时间。"
                )
            # the research had its own time and tokens: the builder's budget starts now and whole, as in any other
            # generation (its gateway, made before the research only so that an unusable model fails first, has
            # spent nothing yet)
            deadline = gateway.deadline = clock.now() + settings.minutes * 60
        else:
            discovery = {
                "status": "search_unavailable",
                "records": [],
                **({"reason": search_skip_reason} if search_skip_reason else {}),
            }
    elif inherited_discovery and method_research == "autonomous":
        # the session that found it is on the earlier stage's record (its time, tokens and stalls)
        discovery = {key: value for key, value in inherited_discovery.items()
                     if key not in ("session", "builder_started_at", "handoff_sha256")}
        inherited = True

    for path in (work / "candidates", work / "proposals", work / "variants", root / "harness" / "skills", trajectory):
        path.mkdir(parents=True, exist_ok=True)
    instructions = resources.files("ecogym.evolution").joinpath("evolver.md").read_text("utf-8")
    base, _, research = instructions.partition(METHOD_RESEARCH_MARKER)
    prompt = PROMPT
    if method_research != "internal":
        gateway.on_call = observe_search
        base += "\n" + research
        if discovery is None:
            prompt += " 本代先查看 METHOD_RESEARCH.md，按所列模式调研和记录公开方法，再决定是否采用。"
        elif mode_b_training_on:
            if mode_b_acquire_on:
                prompt = (
                    "先读 METHOD_RESEARCH.md 中的独立调研交接与 Model Architecture Blueprints（模型架构蓝图），"
                    "结合数据形态与反事实探针约束，自主决定从零实现训练新架构或按需动态安装开源框架/下载公开权重后离线微调封装，"
                    "并保留相应依据。 "
                    + prompt
                )
            else:
                prompt = (
                    "先读 METHOD_RESEARCH.md 中的独立调研交接与 Model Architecture Blueprints（模型架构蓝图），"
                    "结合数据形态与反事实探针约束直接实现并自主训练适配架构（自定义脚本或单任务现训），"
                    "并保留相应依据。 "
                    + prompt
                )
        else:
            prompt = ("先读 METHOD_RESEARCH.md 中的独立调研交接，判断哪些原理值得借鉴，并保留相应依据。"
                      "公开方法可借鉴、跳过或与内部想法组合，无需复现。 " + prompt)
        guidance = method_guidance(method_research, generation=generation, registry=method_registry,
                                   search=search_available, view=view, discovery=discovery,
                                   search_skip_reason=search_skip_reason,
                                   mode_b_training=mode_b_training_on,
                                   mode_b_acquire=mode_b_acquire_on)
        (work / "METHOD_RESEARCH.md").write_text(guidance, encoding="utf-8")
        if discovery is not None:
            discovery["handoff_sha256"] = hashlib.sha256(guidance.encode("utf-8")).hexdigest()
    if mode_b:
        pretrained_on = bool(getattr(getattr(model_context, "config", None), "model_pretrained_enabled", False))
        acquire_cfg_note = (
            "  - `config.json` 同时注入 `acquired_models_dir`、`acquired_models` 与 `acquired_packages` 摘要，"
            "并且沙箱环境变量已设置只读 `ECOGYM_ACQUIRED_MODELS_DIR`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`"
            "（无网络且绝不暴露 `HF_TOKEN`）；若脚本使用了已下载权重或已安装包，"
            "请在 `<output-dir>/metrics.json` 中记录 `acquired_models` / `acquired_packages` 以保留制品谱系。\n"
            if mode_b_acquire_on
            else ""
        )
        custom_trainer_contract = (
            "- **自定义 `.py` 独立训练脚本完整契约（`ecogym.prefix-data/2`）**"
            "（传给 `train_standalone_model(..., trainer_or_script='train_my_model.py')`）：\n"
            "  - 宿主在无网降权 GPU/CPU 沙箱内以 `model-python -I -B trainer.py --data-dir <dir> --output-dir <dir> "
            "--config <path>` 运行（同时注入 `ECOGYM_TRAIN_DATA_DIR` / `ECOGYM_TRAIN_OUTPUT_DIR` / "
            "`ECOGYM_TRAIN_CONFIG`）；**严禁 `import ecogym`**（不在 `sys.path` 中），仅可使用标准库与 "
            "`numpy`/`scipy`/`torch`/`torchdiffeq`/`lightgbm`/`xgboost`/`catboost`/`safetensors`/`onnx`"
            + (" 及你通过 `install_model_package` 按需安装的框架。\n" if mode_b_acquire_on else "。\n")
            + acquire_cfg_note
            + "  - 编写自定义脚本前先读只读预览 **`evidence/train_prefix_schema.json`**"
            "（仅来自 `calibration_fit_prefix`，零原始数据与零隐藏期泄漏），"
            "可直接核对各任务 `columns`/`targets`/`actions`/`has_segment_id` 与数组形状。\n"
            + "  - `<data-dir>/manifest.json` 结构：`{\"schema\": \"ecogym.prefix-data/2\", \"tasks\": "
            "[{\"task_id\", \"stage\", \"step\", \"columns\", \"future_columns\", \"has_future\", \"has_segment_id\", "
            "\"spec\", \"rows\", \"npz\"}]}`；\n"
            "    各 `task_XXX.npz` 含 `time`（1D int64）、`values`（2D float64，列与 `task['columns']` 对齐），"
            "在 `has_future=true` 时含 **`fit_future`（3D float64 `(rows, max_h, len(future_columns))`，"
            "越界严格为 NaN）**，在 `has_segment_id=true` 时含 **`segment_id`（1D int64 分段/面板边界标识）**。\n"
            "  - ⚠ **五大高频契约红线（避免 `TypeError`/`IndexError`/`control_blind_conflict`）**：\n"
            "    1. **`task['columns']` vs `spec['columns']` 类型不同**：`<data-dir>/manifest.json` 中 "
            "`task['columns']` 是 **`list[str]`**，而 `task['spec']['columns']` 与 "
            "`model_def.predict(..., spec)` 中 `spec['columns']` 是 **`list[dict]`**"
            "（`[{\"name\": str, \"role\": str, ...}]`）；"
            "统一用 `[c['name'] if isinstance(c, dict) else str(c) for c in (spec.get('columns') or [])]` 解析。\n"
            "    2. **`predict()` 的 `manifest` 是制品清单**："
            "`model_def.predict(weights_path, arrays, manifest, spec)` "
            "收到的是**制品** `manifest`（含 `name`/`kind`/`config`/`feature_schema`/`train_tasks`，"
            "**无 `'tasks'` 键**），不是 `<data-dir>/manifest.json`。\n"
            "    3. **`fit_future` (3D) vs `arrays['future']` (2D)**：训练 `d['fit_future']` 是 "
            "**3D `(rows, max_h, C_fut)`**，而推理 `arrays['future']` 是 "
            "**2D `(max_h, len(spec['known_future_columns']))`**（无已知未来列时可能缺省或为 None）。\n"
            "    4. **尊重 `segment_id` 分段边界**：当 `task['has_segment_id']=true`"
            "（或 `arrays.get('segment_id') is not None`）时，"
            "构造滞后与 `t+h` 训练目标严禁跨越 `segment_id` 边界。\n"
            "    5. **多任务异构目标/列数与 `control_blind`**：不同任务的目标数与列数可能各异"
            "（切勿直接 `np.vstack` 不定宽特征矩阵）；自定义脚本含控制列时默认 `control_blind=false`，"
            "**若设为 `control_blind=true` 则宿主会在 `model_def.predict()` 前清零 `arrays['future']` 的 action 列**"
            "（且 `dry_run` 会在全部不同 Schema 上检测 `control_blind_conflict`）。\n"
            "  - `<output-dir>` 支持**双轨无 pickle 安全导出**（禁止 `.pkl`/`.pt`/`.pth`/`.joblib`）：\n"
            "    - **轨 1（`.onnx`）**：直接导出标准计算图 `.onnx` 权重文件，"
            "宿主以 `onnxruntime` 推理并自动跑 OOF + 反事实探针评测；\n"
            "    - **轨 2（`model_def.py` + `.safetensors`/`.npz`）**：复杂物理/Neural ODE/受控状态空间架构"
            + ("或基于本地已下载权重的离线适配器/微调封装" if mode_b_acquire_on else "")
            + "可同时写入 `model_def.py`（定义顶层 `def predict(weights_path, arrays, manifest, spec)`，"
            "其中 `arrays` 含 2D `history_tail`/`values`、1D `time`/`history_len`、"
            "可选 1D `segment_id` 及可选 2D `future`；"
            "**Track-2 始终走 `model_def.py` 通道，不要传 `input_mode='tabular'`**）与 `.safetensors`/`.npz` 权重，"
            "宿主在无网降权沙箱内执行前向并在所有不同任务 Schema 上跑 `dry_run` + 自动 OOF/反事实探针评测；\n"
            "    - 务必在 `<output-dir>/metrics.json` 中写入 `device_used`（`'cuda'`/`'cpu'`）与 "
            "`train_loss`/`val_loss` 等诊断；评测后的 `wf`/`err_corr`/`blend_uq`/`probe_pass_rate`/"
            "`device_used`/`inference_track`（及失败时的 `eval_error`/`task_diagnostics`）"
            "会自动持久化至 `evidence/model_artifacts.md`。\n"
            "  - **自研架构通用原则**：优先预测相对基线的尺度不变残差；有已知未来协变量时提取相对当前增量与 "
            "`1..h` 路径特征并尊重分段标识（若 `task_XXX.npz` 含 `segment_id`）。\n"
            "  - 最小可运行自定义训练脚本模板（含 `columns` 类型安全解析、`segment_id`、`fit_future` 3D、"
            "`arrays['future']` 2D、GPU 检测与 Track-2 导出）：\n"
            "```python\n"
            "import argparse, json\n"
            "from pathlib import Path\n"
            "import numpy as np\n\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--data-dir', required=True)\n"
            "ap.add_argument('--output-dir', required=True)\n"
            "ap.add_argument('--config', required=True)\n"
            "args = ap.parse_args()\n"
            "data_dir, out_dir = Path(args.data_dir), Path(args.output_dir)\n"
            "manifest = json.loads((data_dir / 'manifest.json').read_text())\n"
            "cfg = json.loads(Path(args.config).read_text())\n"
            "try:\n"
            "    import torch\n"
            "    device_used = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "except Exception:\n"
            "    device_used = 'cpu'\n"
            "# 遍历 manifest['tasks']：t['columns'] 是 list[str]；t['spec']['columns'] 是 list[dict]\n"
            "# d = np.load(data_dir / t['npz'], allow_pickle=False)\n"
            "# values = d['values']  # 2D (T, C)\n"
            "# seg = d['segment_id'] if t.get('has_segment_id') else None  # 1D int64, 严禁跨 seg 造样本\n"
            "# fit_future = d['fit_future'] if t.get('has_future') else None  # 3D (T, max_h, C_fut)\n"
            "try:\n"
            "    from safetensors.numpy import save_file\n"
            "    save_file({'bias': np.zeros((1,), dtype=np.float32)}, str(out_dir / 'model.safetensors'))\n"
            "except Exception:\n"
            "    np.savez(out_dir / 'weights.npz', bias=np.zeros((1,), dtype=np.float32))\n"
            "(out_dir / 'model_def.py').write_text(\n"
            "    'import numpy as np\\n'\n"
            "    'def predict(weights_path, arrays, manifest, spec):\\n'\n"
            "    '    # 注意：此处 manifest 是制品清单(无 tasks 键)，spec[\"columns\"] 是 list[dict]\\n'\n"
            "    '    vals = np.asarray(arrays[\"history_tail\"], dtype=np.float64)  # 2D (T_tail, C)\\n'\n"
            "    '    fut = arrays.get(\"future\")  # 2D (max_h, C_fut) 或 None\\n'\n"
            "    '    seg = arrays.get(\"segment_id\")  # 1D int64 或 None\\n'\n"
            "    '    raw_c = spec.get(\"columns\") or []\\n'\n"
            "    '    cols = [c[\"name\"] if isinstance(c, dict) else str(c) for c in raw_c]\\n'\n"
            "    '    cidx = {c: i for i, c in enumerate(cols)}\\n'\n"
            "    '    out = {}\\n'\n"
            "    '    for t in spec.get(\"targets\", []):\\n'\n"
            "    '        col = vals[:, cidx[t]] if t in cidx else np.zeros(1)\\n'\n"
            "    '        fin = col[np.isfinite(col)]\\n'\n"
            "    '        last = float(fin[-1]) if fin.size else 0.0\\n'\n"
            "    '        out[t] = [last for _ in spec.get(\"horizons\", [])]\\n'\n"
            "    '    return out\\n'\n"
            ")\n"
            "diag = {'tasks': len(manifest['tasks']), 'device_used': device_used, 'train_loss': 0.0, 'val_loss': 0.0}\n"
            "(out_dir / 'metrics.json').write_text(json.dumps(diag))\n"
            "```\n"
        )
        if pretrained_on:
            base += (
                "\n\n## Mode B 模型工具契约（详见 EVOLVE.md）\n\n"
                "- 可用 `list_model_tools`、`probe_pretrained_model` 与 `train_standalone_model`"
                "（仅读 `calibration_fit_prefix`；失败训练自动回滚配额）；集成进 `template/model_tools.json` "
                "（`schema: \"ecogym.model-tools/1\"`，所有 `alias` 须领域无关）前须经 `screen_templates` 配对消融。\n"
                "- 批量调用 `predict_tabular_batch` 避免逐格单行 IPC；"
                "对连续多列序列调用协变量 TSFM 时精选 Top-K 协变量并复用批预热缓存。\n"
                + custom_trainer_contract
            )
            prompt += (
                " 本轮已开启 Mode B 模型工具模式，请自主决定是否调用 list_model_tools / probe_pretrained_model / "
                "train_standalone_model，并与普通 Harness 进化协同推进。"
            )
        else:
            if mode_b_acquire_on:
                base += (
                    "\n\n## Mode B 自主建模与按需获取契约（零预下载权重，详见 EVOLVE.md）\n\n"
                    "- 两条平等自主路径自由选择或组合：（1）从零设计与训练"
                    "（`train_standalone_model` 导出 Track-1 `.onnx` 或 "
                    "Track-2 `model_def.py` + `.safetensors`/`.npz`，"
                    "或单任务 `ecogym_models.fit_custom_model`）；"
                    "（2）依据调研与 `search_hf_hub` / `search_pypi` 核验结果按需调用 "
                    "`install_model_package` / `download_model_weights`"
                    "（先查 `evidence/acquired_resources.md` 复用），在无网 GPU 沙箱内通过 "
                    "`ECOGYM_ACQUIRED_MODELS_DIR` + `local_files_only=True` 离线封装、微调或集成。\n"
                    "- 迭代旧制品先读 `evidence/model_artifacts.md` 与 `evidence/trainers/` "
                    "并传 `parent_artifact_digest`；"
                    "所有 `alias` 与制品名称须保持领域无关；"
                    "集成前须用 `screen_templates` 严格消融并验证反事实探针。\n"
                    + custom_trainer_contract
                )
                prompt += (
                    " 本轮已开启 Mode B 自主建模模式（零预下载权重）：先读 METHOD_RESEARCH.md、"
                    "evidence/acquired_resources.md 与 list_model_tools，"
                    "自由选择从零自训（train_standalone_model / fit_custom_model）或经 "
                    "search_hf_hub / search_pypi 核验后按需调用 "
                    "install_model_package / download_model_weights 离线集成；"
                    "集成前务必用 screen_templates 消融。"
                )
            else:
                base += (
                    "\n\n## Mode B 自主建模与自研训练契约（零预下载权重，详见 EVOLVE.md）\n\n"
                    "- 支持跨任务 `train_standalone_model(trainer_or_script=...)`"
                    "（读 `values` + `fit_future`，导出 Track-1 `.onnx` 或 "
                    "Track-2 `model_def.py` + `.safetensors`/`.npz`）与单任务 "
                    "`ecogym_models.fit_custom_model` / "
                    "`fit_sequence` / `fit_tabular` + `predict_tabular_batch`。\n"
                    "- 迭代旧制品先读 `evidence/model_artifacts.md` 与 `evidence/trainers/` "
                    "并传 `parent_artifact_digest`；"
                    "所有 `alias` 与制品名称须保持领域无关；"
                    "集成前须用 `screen_templates` 严格消融并验证反事实探针。\n"
                    + custom_trainer_contract
                )
                prompt += (
                    " 本轮已开启 Mode B 自主建模与自训模式（零预下载权重），请结合 "
                    "METHOD_RESEARCH.md 与 list_model_tools 自主编写并训练模型架构"
                    "（train_standalone_model 或 fit_custom_model），"
                    "集成前务必用 screen_templates 消融。"
                )
    (work / "AGENTS.md").write_text(base, encoding="utf-8")
    if mode_b:
        from ..episodes.models import install_pyshim

        install_pyshim(root)
    fork(incumbent, work / "incumbent")
    archived = archive_versions(view, incumbent, prior)
    eff_bootstrap_frontier = _select_persisted_bootstrap_frontier(view, bootstrap_frontier)
    for bf_entry in eff_bootstrap_frontier:
        bf_lbl = str(bf_entry.get("label") or "").strip()
        bf_dig = str(bf_entry.get("digest") or "").strip()
        if (
            bf_lbl
            and bf_dig
            and bf_dig != incumbent.digest
            and bf_lbl not in archived
            and all(h.digest != bf_dig for h in archived.values())
        ):
            with contextlib.suppress(HarnessError):
                archived[bf_lbl] = resolve(bf_dig)
    if extra_archived:
        for label, version in extra_archived.items():
            if version.digest != incumbent.digest and label not in archived:
                archived[label] = version
    for label, version in archived.items():
        fork(version, work / "archive" / label)
    seed_harness = starting or incumbent
    seed_base_label = (
        starting_label
        if starting is not None and starting.digest != incumbent.digest and starting_label in archived
        else None
    )
    by_label = _combined_by_label(view, prior)
    children = _children_counts(view, prior)
    clade_stats = clade_progress(view, prior, abs_by_digest=abs_by_digest)
    archived_digests = {label: h.digest for label, h in archived.items()}
    families_by_digest: dict[str, frozenset[str]] = dict(run_families_by_digest)
    families_by_label: dict[str, frozenset[str]] = {}
    for label, h_obj in archived.items():
        if h_obj.digest not in families_by_digest:
            h_root = getattr(h_obj, "root", None)
            families_by_digest[h_obj.digest] = _extract_model_families_resolved(
                (h_root / "template") if isinstance(h_root, Path) else None,
                require_used=True,
                runtime_reports=smoke_by_digest.get(h_obj.digest),
                artifact_family_map=artifact_family_map,
            )
        families_by_label[label] = families_by_digest[h_obj.digest]

    # Exact current-parent stepping stones plus cross-generation absolute-score re-anchored points
    # (retains Gen 1 siblings without orphaning while blocking stale cross-parent deltas lacking absolute scores).
    own_points = extract_points(
        by_label, archived_digests, parent=incumbent.digest,
        incumbent_abs=inc_abs, abs_by_digest=abs_by_digest,
        families_by_digest=families_by_digest,
        err_corr_by_digest=diversity["err_corr_vs_incumbent"],
        task_groups=task_groups,
    )
    all_points = extract_points(
        by_label, archived_digests, parent=incumbent.digest,
        cross_generation=True, incumbent_abs=inc_abs, abs_by_digest=abs_by_digest,
        families_by_digest=families_by_digest,
        err_corr_by_digest=diversity["err_corr_vs_incumbent"],
        task_groups=task_groups,
    )
    cross_points: list[Any] = []
    if len(all_points) < 2 and archived:
        known_lbls = {pt.label for pt in all_points}
        cross_points = [
            pt
            for pt in extract_points(
                by_label,
                archived_digests,
                parent=None,
                incumbent_abs=inc_abs,
                abs_by_digest=abs_by_digest,
                families_by_digest=families_by_digest,
                err_corr_by_digest=diversity["err_corr_vs_incumbent"],
                task_groups=task_groups,
            )
            if pt.label not in known_lbls and pt.delta > 0.0
        ]
    islands = build_island_table(
        all_points,
        incumbent_digest=incumbent.digest,
        incumbent_families=inc_families,
        incumbent_abs=inc_abs,
        children_counts=children,
        clade_stats=clade_stats,
    )
    if archived or eff_bootstrap_frontier:
        (work / "archive").mkdir(parents=True, exist_ok=True)
        arch_text = (
            archive_readme(
                view, archived, prior, incumbent.digest,
                cross_generation=True, incumbent_abs=inc_abs, abs_by_digest=abs_by_digest,
                families_by_digest=families_by_digest, err_corr_by_digest=diversity["err_corr_vs_incumbent"],
                task_groups=task_groups, clade_stats=clade_stats, islands=islands,
            )
            if archived
            else "# 存档（`archive/`）\n"
        )
        if eff_bootstrap_frontier:
            arch_text = arch_text.rstrip() + "\n\n" + _render_bootstrap_frontier_md(eff_bootstrap_frontier)
        (work / "archive" / "README.md").write_text(arch_text, encoding="utf-8")
    ancestor_digests = _collect_ancestor_digests(view, incumbent.digest)
    tried_pairs = _collect_tried_crossover_pairs(view, label_to_digest=archived_digests)
    crossover_opt_kwargs = {
        "incumbent_digest": incumbent.digest,
        "ancestor_digests": ancestor_digests,
        "tried_pairs": tried_pairs,
    }
    pairs = (
        _call_with_optional_kwargs(
            crossover_pairs, all_points, incumbent_abs=inc_abs, optional_kwargs=crossover_opt_kwargs
        )
        or (
            _call_with_optional_kwargs(
                crossover_pairs, cross_points, incumbent_abs=inc_abs, optional_kwargs=crossover_opt_kwargs
            )
            if cross_points
            else []
        )
    )
    brief_points = all_points if len(all_points) >= 2 else [*all_points, *cross_points]
    stagnant = _trailing_stagnant_rounds(view)
    seeded_bases: dict[str, str] = {}
    seeded_scopes: dict[str, str] = {}
    seeded_upgraded: set[str] = set()
    seeded_behaviors: dict[str, str] = {}
    clean_slate_slots: set[str] = set()
    paradigm_switch_slots: set[str] = set()

    if seed_base_label:
        for candidate in names:
            seeded_bases[candidate] = seed_base_label
    elif stagnant >= 1 and len(names) >= 2 and (starting is None or starting.digest == incumbent.digest):
        fast_track_auto_seed = bool(fast_track_note)
        fast_track_island_floor = -0.012
        seed_arch = archived.get("seed")
        # In fast-track template-only rounds, select_local_finalists auto-prunes locally degraded templates and no
        # inner-loop agent runs to climb back from a 0.0 seed or a deeply lagging (-0.03) island relic.
        can_clean_slate = (
            not fast_track_auto_seed
            and seed_arch is not None
            and seed_arch.digest != incumbent.digest
            and (seed_arch.root / "template" / "predictor.py").is_file()
        )

        tpl_crash_digests = _template_crash_digests(view, incumbent.digest)

        def _eligible_island_member(
            island_key: str,
            *,
            min_delta: float | None = None,
            extra_check: Callable[[Mapping[str, Any]], bool] | None = None,
        ) -> Mapping[str, Any] | None:
            return _select_eligible_island_member(
                islands,
                island_key,
                archived=archived,
                incumbent_digest=incumbent.digest,
                clade_stats=clade_stats,
                min_delta=min_delta,
                extra_check=extra_check,
                excluded_digests=tpl_crash_digests,
            )

        ft_floor = fast_track_island_floor if fast_track_auto_seed else None
        i1_pick = _eligible_island_member("island_1", min_delta=ft_floor)
        i2_pick = _eligible_island_member(
            "island_2",
            min_delta=ft_floor,
            extra_check=lambda item: not own_points or float(item.get("niche_gain") or 0.0) >= 0.002,
        )
        should_clean_slate = all_collapsed_985 or (recent_collapsed_985 and i1_pick is None)

        if should_clean_slate and can_clean_slate:
            # Clean-Slate island reset: all compared candidates collapsed (or recent candidates collapsed
            # against the current incumbent with no eligible un-exhausted Island 1 leader) ->
            # reset slot b's template/ to minimal seed template while keeping improved instructions & backtest!
            seeded_bases[names[1]] = "seed"
            clean_slate_slots.add(names[1])
            paradigm_switch_slots.add(names[1])
        else:
            i1_delta = finite_float(i1_pick.get("delta")) if isinstance(i1_pick, Mapping) else None
            # In fast-track rounds, prefer a near-parity horizon/group specialist over a lagging Island 1 relic so
            # Slot b stays competitive through select_local_finalists instead of getting auto-pruned.
            if (
                fast_track_auto_seed
                and i2_pick is not None
                and (i1_pick is None or (i1_delta is not None and i1_delta < -0.008))
            ):
                seeded_bases[names[1]] = str(i2_pick["label"])
            elif i1_pick is not None:
                seeded_bases[names[1]] = str(i1_pick["label"])
                paradigm_switch_slots.add(names[1])
            elif i2_pick is not None:
                seeded_bases[names[1]] = str(i2_pick["label"])
            else:
                stone = (
                    select_stepping_stone_parent(
                        own_points, children, clade_stats=clade_stats, incumbent_abs=inc_abs
                    )
                    or select_stepping_stone_parent(
                        all_points, children, clade_stats=clade_stats, incumbent_abs=inc_abs
                    )
                )
                stone_delta = finite_float(stone.get("delta")) if isinstance(stone, Mapping) else None
                if (
                    stone
                    and stone["label"] in archived
                    and archived[stone["label"]].digest != incumbent.digest
                    and archived[stone["label"]].digest not in tpl_crash_digests
                    and (ft_floor is None or (stone_delta is not None and stone_delta >= ft_floor))
                ):
                    seeded_bases[names[1]] = str(stone["label"])
            if collapsed_985:
                paradigm_switch_slots.add(names[1])

    for candidate in names:
        custom_base = seeded_bases.get(candidate)
        if candidate in clean_slate_slots and custom_base in archived:
            _remove_path(work / "candidates" / candidate)
            slot_upgraded = _transplant_template(
                incumbent,
                archived[custom_base],
                work / "candidates" / candidate,
                preserve_incumbent_backtest=True,
            )
            seeded_scopes[candidate] = "template"
            if slot_upgraded:
                seeded_upgraded.add(candidate)
            with contextlib.suppress(HarnessError):
                seeded_behaviors[candidate] = behavior_digest(Harness.load(work / "candidates" / candidate))
            start_text = f"{custom_base}\n"
        elif custom_base and custom_base != seed_base_label and custom_base in archived:
            slot_scope, slot_upgraded = _seed_stepping_stone_slot(
                incumbent,
                archived[custom_base],
                work / "candidates" / candidate,
                local_selection=local_selection,
                preserve_incumbent_shell=bool(fast_track_note or force_template_only),
            )
            seeded_scopes[candidate] = slot_scope
            if slot_upgraded:
                seeded_upgraded.add(candidate)
            with contextlib.suppress(HarnessError):
                seeded_behaviors[candidate] = behavior_digest(Harness.load(work / "candidates" / candidate))
            start_text = f"{custom_base}\n"
        elif (
            (fast_track_note or force_template_only)
            and seed_harness.digest != incumbent.digest
            and (seed_harness.root / "template").is_dir()
        ):
            # Keep incumbent's non-template shell while transplanting the branch parent's template/ so
            # template-only edits on non-incumbent beam branches qualify for 2-minute fast-track evaluation.
            _remove_path(work / "candidates" / candidate)
            slot_upgraded = _transplant_template(incumbent, seed_harness, work / "candidates" / candidate)
            seeded_scopes[candidate] = "template"
            if slot_upgraded:
                seeded_upgraded.add(candidate)
            with contextlib.suppress(HarnessError):
                seeded_behaviors[candidate] = behavior_digest(Harness.load(work / "candidates" / candidate))
            start_text = f"{seed_base_label}\n" if seed_base_label else ""
        else:
            fork(seed_harness, work / "candidates" / candidate)
            start_text = f"{seed_base_label}\n" if seed_base_label else ""
        prop_base = start_text.strip() or "incumbent"
        (work / "proposals" / f"{candidate}.md").write_text(
            f"{PROPOSAL_FRONTMATTER_TEMPLATE.format(base=prop_base)}\n"
            f"# 候选 {candidate}\n\n## 起点\n{start_text}\n## 改了什么\n\n## 依据\n\n## 预期\n\n## 风险\n",
            encoding="utf-8",
        )
    forbidden = forbidden_terms(tasks)
    max_targets = max((len(getattr(task, "targets", ())) for task in tasks), default=0)
    season_map = {task.id: int(getattr(task, "season_steps", 24) or 24) for task in tasks}
    with Ledger(ledger_path) as ledger:
        evidence = write_evidence(
            work / "evidence", ledger=ledger, view=view, tasks=[task.id for task in tasks],
            names=_names(view, incumbent), expert_text=expert_text,
            ensembles=ensemble_scores(
                view, benches.__getitem__, include_fast_track=True, cache=prediction_cache
            ), archived=archived,
            prior=prior,
            incumbent=incumbent, target_count=max_targets, local_evals=resolved_local_evals or None,
            season_by_task=season_map, task_steps=task_steps, data_atlas_md=atlas.markdown,
            diversity=diversity, task_groups=task_groups, experience_artifacts=exp_artifacts,
            artifact_store=(model_context.artifacts if mode_b and model_context is not None else None),
        )
    if relay_note.strip():
        (work / "evidence" / "relay.md").write_text(relay_note, encoding="utf-8")
    if eff_bootstrap_frontier:
        (work / "evidence").mkdir(parents=True, exist_ok=True)
        (work / "evidence" / "bootstrap_frontier.md").write_text(
            _render_bootstrap_frontier_md(eff_bootstrap_frontier),
            encoding="utf-8",
        )
    acq_round_snap = _acquired_resources_snapshot() if mode_b else {"packages": [], "models": []}
    has_acquired_resources = bool(
        mode_b and (mode_b_acquire_on or acq_round_snap.get("packages") or acq_round_snap.get("models"))
    )
    if has_acquired_resources:
        (work / "evidence").mkdir(parents=True, exist_ok=True)
        (work / "evidence" / "acquired_resources.md").write_text(
            render_acquired_resources_md(acq_round_snap, acquire_enabled=mode_b_acquire_on),
            encoding="utf-8",
        )
    if mode_b:
        with contextlib.suppress(Exception):
            _write_train_prefix_schema_preview(
                work / "evidence",
                [benches[t.id] for t in tasks if isinstance(benches.get(t.id), Bench)],
            )
    crossover_md = render_crossover_brief(
        incumbent, archived, pairs, brief_points,
        diversity=diversity, families_by_label=families_by_label,
        incumbent_score=inc_score,
    )
    if crossover_md:
        (work / "evidence" / "crossover_brief.md").write_text(crossover_md, encoding="utf-8")
    active_stone_labels = {
        lbl for lbl in seeded_bases.values()
        if lbl and lbl in archived and archived[lbl].digest != incumbent.digest
    }
    active_stone_digests = {archived[lbl].digest for lbl in active_stone_labels}
    for f_entry in view.get("frontier") or ():
        if isinstance(f_entry, Mapping) and f_entry.get("digest"):
            active_stone_digests.add(str(f_entry["digest"]))
    for bf_entry in eff_bootstrap_frontier:
        if isinstance(bf_entry, Mapping) and bf_entry.get("digest"):
            active_stone_digests.add(str(bf_entry["digest"]))
    failed = dead_ends(
        (*prior, view),
        suite.gates.min_delta if suite is not None else 0.0,
        current=run_id,
        task_groups=task_groups,
        exclude_digests=active_stone_digests,
        artifact_family_map=artifact_family_map,
    )
    sat = saturated_mechanisms(failed)
    custom_seeded_bases = {c: b for c, b in seeded_bases.items() if b != seed_base_label}

    # Build domain-agnostic structural directives from template warnings, local runtime, and Data Atlas.
    # For non-incumbent beam branches, inspect the branch parent's own template so O(T^2) / runtime bottlenecks
    # on Branch 2+ receive the same direct optimization directive.
    active_tpl = (
        seed_harness.root / "template"
        if seed_harness.digest != incumbent.digest and (seed_harness.root / "template").is_dir()
        else inc_tpl
    )
    inc_struct_warnings: list[str] = []
    max_inc_local_sec = 0.0
    if active_tpl is not None and (active_tpl / "predictor.py").is_file():
        real_benches = [benches[t.id] for t in tasks if isinstance(benches.get(t.id), Bench)]
        if real_benches:
            with contextlib.suppress(OSError):
                inc_key = smoke_cache_key(
                    LOCAL_STAGE, template_digest(active_tpl), tuple(b.digest for b in real_benches), limits,
                    model_tools_digest=(str(getattr(model_context, "digest", "") or "") if mode_b else ""),
                )
                cached_reps = session_shared_judged.get(inc_key) or {}
                seen_inc_warns: set[str] = set()
                for rep in cached_reps.values():
                    if isinstance(rep, Mapping):
                        for rw in runtime_blackbox_warnings(rep):
                            if rw not in seen_inc_warns:
                                seen_inc_warns.add(rw)
                                inc_struct_warnings.append(rw)
                max_inc_local_sec = max(
                    (
                        float(
                            rep.get("python_seconds")
                            if mode_b and isinstance(rep.get("python_seconds"), (int, float))
                            else (rep.get("seconds") or 0.0)
                        )
                        for rep in cached_reps.values()
                        if isinstance(rep, Mapping)
                    ),
                    default=0.0,
                )
    struct_directives = build_structural_directives(
        inc_struct_warnings, max_local_seconds=max_inc_local_sec, atlas=atlas,
    )
    is_seed_start = str((view.get("seed") or {}).get("digest") or "") == incumbent.digest
    artifact_count = len(view.get("model_artifacts") or ())
    tested_trainers_run = sorted({
        str(a.get("trainer") or "").strip()
        for a in (view.get("model_artifacts") or ())
        if isinstance(a, Mapping) and str(a.get("trainer") or "").strip()
    })
    mode_b_pretrained_on = bool(
        mode_b and getattr(getattr(model_context, "config", None), "model_pretrained_enabled", False)
    )
    mode_b_any_on = bool(mode_b_pretrained_on or mode_b_training_on)
    live_tpl_dirs: list[Path] = []
    if isinstance(inc_tpl, Path) and not _telemetry_shows_dead_mode_b(inc_cached_reports):
        live_tpl_dirs.append(inc_tpl)
    for h_obj in run_own_archived.values():
        h_root = getattr(h_obj, "root", None)
        if isinstance(h_root, Path) and not _telemetry_shows_dead_mode_b(smoke_by_digest.get(h_obj.digest)):
            live_tpl_dirs.append(h_root / "template")
    unused_acquired_resources = (
        _compute_unused_acquired_resources(view, acq_round_snap, active_template_dirs=live_tpl_dirs)
        if mode_b
        else []
    )
    untouched_gpu_fams = (
        _compute_untouched_gpu_families(
            model_context,
            used_families=(set(run_used_families) | set(inc_families)),
            tested_trainers=tested_trainers_run,
        )
        if mode_b_training_on
        else []
    )
    op_supports_mb_pre = _accepts_kwarg(operator_schedule_section, "mode_b_pretrained")
    op_guide = _call_with_optional_kwargs(
        operator_schedule_section,
        names, points=all_points, children_counts=children, pairs=pairs,
        seeded_bases=custom_seeded_bases, has_crossover_brief=bool(crossover_md),
        generation=generation, is_seed_start=is_seed_start, islands=islands,
        clade_stats=clade_stats, clean_slate_slots=clean_slate_slots,
        incumbent_families=inc_families, used_families=run_used_families,
        saturated_families=saturated_families, unused_ml_hints=unused_ml_hints,
        structural_directives=struct_directives,
        fast_track_active=bool(fast_track_note),
        mode_b=(mode_b_any_on if op_supports_mb_pre else mode_b_pretrained_on),
        mode_b_training=mode_b_training_on,
        model_artifact_count=artifact_count,
        stagnant_rounds=stagnant,
        optional_kwargs={
            "mode_b_pretrained": mode_b_pretrained_on,
            "unused_acquired": unused_acquired_resources,
            "untouched_gpu_families": untouched_gpu_fams,
        },
    )
    if mode_b and not mode_b_pretrained_on:
        mode_b_fams = frozenset({
            "tsfm_foundation",
            "tabfm_foundation",
            "deep_ts",
            "deep_tabular",
            "sciml_neural",
            "standalone_artifact",
            "custom_model",
        })
        extra_mb_notes: list[str] = []
        if (
            not ((set(run_used_families) | set(inc_families)) & mode_b_fams)
            and "Mode B 尚未激活提醒" not in op_guide
            and "Mode B 自主建模探索提醒" not in op_guide
        ):
            target_slot = names[-1] if len(names) >= 2 else names[0]
            acq_hint = (
                "，或按调研证据通过 `install_model_package` / `download_model_weights` "
                "动态获取开源框架与权重并在无网 GPU 沙箱离线微调/封装"
                if mode_b_acquire_on
                else ""
            )
            extra_mb_notes.append(
                f"- **Mode B 自主建模探索提醒**：本运行已开启自主 Mode B（零预下载模型权重），"
                f"截至目前尚无使用 `ecogym_models` 的候选模板；建议至少在候选 `{target_slot}` "
                "结合 `METHOD_RESEARCH.md` 与 `list_model_tools()` 验证自主建模路线——"
                "既可自主设计架构经 `train_standalone_model` / `fit_custom_model` 从零训练"
                f"{acq_hint}，并在 `variants/` 中用 `screen_templates` 与基线严格消融。"
            )
        if (
            not op_supports_mb_pre
            and mode_b_training_on
            and artifact_count == 0
            and (generation >= 2 or stagnant >= 1)
            and "独立制品轻量消融建议" not in op_guide
        ):
            ablation_slot = names[-1] if len(names) >= 2 else names[0]
            extra_mb_notes.append(
                f"- **第 {generation} 代独立制品轻量消融建议（`artifacts == 0`）**："
                f"截至目前尚无已归档独立模型制品，建议在候选 `{ablation_slot}` 执行 1 次快速跨任务独立制品消融"
                "（调用 `train_standalone_model(..., eval_scope='fast')` "
                "并在 `variants/` 中用 `screen_templates` 严格消融）。"
            )
        if (
            not op_supports_mb_pre
            and mode_b_training_on
            and stagnant >= 1
            and (untouched_gpu_fams or unused_acquired_resources)
        ):
            nudge_parts: list[str] = []
            if untouched_gpu_fams:
                nudge_parts.append(
                    "尚未训练/使用的就绪 GPU 模型族：" + "、".join(f"`{f}`" for f in untouched_gpu_fams)
                )
            if unused_acquired_resources:
                nudge_parts.append(
                    "已获取但尚未使用的框架/权重：" + "、".join(f"`{r}`" for r in unused_acquired_resources[:6])
                )
            extra_mb_notes.append(
                f"- **停滞期自主 Mode B 资源利用提醒**：当前已连续 {stagnant} 代停滞，"
                + "；".join(nudge_parts)
                + "；请优先利用上述未探索 GPU 训练器或已下载离线权重突破局部平台。"
            )
        if extra_mb_notes:
            mb_block = "\n".join(extra_mb_notes) + "\n"
            op_guide = (op_guide.rstrip() + "\n" + mb_block) if op_guide.strip() else mb_block
    if sat:
        sat_lines = [
            "### 历史饱和死胡同预警（请勿重复微调）",
            "",
            *[
                f"- **{human_label}**：已在 {len(vers)} 个候选（{'、'.join(vers[:4])}）中未通过终审门槛，"
                "请勿再提交仅微调该机制的候选。"
                for _cid, (human_label, vers) in sat.items()
            ],
            "",
        ]
        op_guide = (op_guide.rstrip() + "\n\n" + "\n".join(sat_lines)) if op_guide.strip() else "\n".join(sat_lines)
    exp_summary = render_evolve_experience_summary(exp_artifacts["playbook"], stagnant_rounds=stagnant)
    if exp_summary.strip():
        op_guide = (op_guide.rstrip() + "\n\n" + exp_summary.strip()) if op_guide.strip() else exp_summary.strip()
    # Start the builder's full budget right after workspace/evidence preparation finishes so disk & ledger
    # assembly overhead never subtracts from the evolver's allotted minutes.
    deadline = gateway.deadline = clock.now() + base_budget
    deadline_fn = getattr(gateway, "effective_deadline", None)
    acquired_res_count = max(
        len([r for r in (view.get("acquired_resources") or ()) if isinstance(r, Mapping)]),
        len(acq_round_snap.get("packages") or ()) + len(acq_round_snap.get("models") or ()),
    )
    inc_ep_probe_rate = _observed_incumbent_episode_probe_rate(view, incumbent.digest)
    eff_boot_probe_floor = finite_float(bootstrap_probe_floor)
    if eff_boot_probe_floor is not None:
        eff_boot_probe_floor = max(0.0, min(1.0, eff_boot_probe_floor))
    elif bootstrap_mode and suite is not None:
        suite_min_pr = finite_float(getattr(suite.gates, "min_probe_pass_rate", None))
        if suite_min_pr is not None:
            eff_boot_probe_floor = round(
                min(suite_min_pr, max(BOOTSTRAP_PROBE_FLOOR_MIN, suite_min_pr - BOOTSTRAP_PROBE_FLOOR_OFFSET)), 4
            )
    (work / "EVOLVE.md").write_text(brief(
        generation=generation, suite=suite, tasks=tasks, benches=benches, names=names, repeats=repeats,
        episode_minutes=episode_minutes, episode_tokens=episode_tokens, model=model, incumbent=incumbent,
        limits=limits, forbidden=forbidden, minutes=settings.minutes, tokens=gateway.token_budget, deadline=deadline,
        archived=archived, local_selection=local_selection, relay_note=relay_note, starting_label=seed_base_label,
        operator_guide=op_guide, fast_track_note=fast_track_note, has_crossover_brief=bool(crossover_md),
        seeded_bases=seeded_bases, has_data_atlas=bool(atlas.markdown),
        has_experience_bank=bool(evidence.get("experience_bank")),
        has_attribution_ledger=bool(evidence.get("attribution")),
        has_lineage_chain=bool(evidence.get("lineage_chain")),
        has_trial_journal=bool(evidence.get("trial_journal")),
        model_context=model_context if mode_b else None,
        has_model_artifacts=bool(evidence.get("model_artifacts")),
        has_model_trainers=bool(evidence.get("model_trainers")),
        model_artifact_count=artifact_count,
        has_acquired_resources=has_acquired_resources,
        model_acquire_enabled=mode_b_acquire_on,
        stagnant_rounds=stagnant,
        tested_trainers=tested_trainers_run,
        acquired_resource_count=acquired_res_count,
        agent_local_baseline=agent_local_baseline,
        bootstrap_mode=bootstrap_mode,
        bootstrap_frontier=eff_bootstrap_frontier,
        force_template_only=force_template_only,
        bootstrap_probe_floor=eff_boot_probe_floor,
    ), encoding="utf-8")
    known = known_versions(view, incumbent, prior)
    if extra_known:
        known.update(extra_known)
    m_stage = re.match(r"^-r(\d+)(?:$|-)", stage_tag)
    relay_stage_num = int(m_stage.group(1)) if m_stage else None
    agent_web_search = (
        method_research != "supplied"
        and discovery is None
        and not search_broken
        and not search_env_off
    )
    frontier_local_scores: dict[str, float] = {}
    disqualified_frontier_digests: set[str] = _collect_disqualified_frontier_digests(view)
    real_benches_for_frontier = [benches[t.id] for t in tasks if isinstance(benches.get(t.id), Bench)]
    if real_benches_for_frontier and archived:
        req_tids = [b.task.id for b in real_benches_for_frontier]
        archived_by_digest = {
            h_obj.digest: lbl for lbl, h_obj in archived.items() if h_obj.digest != incumbent.digest
        }
        for rd in view.get("rounds") or ():
            if not isinstance(rd, Mapping):
                continue
            for cand_rec in rd.get("candidates") or ():
                if not isinstance(cand_rec, Mapping):
                    continue
                c_dig = str(cand_rec.get("digest") or "")
                f_lbl = archived_by_digest.get(c_dig)
                if not f_lbl:
                    continue
                if c_dig in disqualified_frontier_digests or _is_disqualified_frontier_candidate(cand_rec):
                    disqualified_frontier_digests.add(c_dig)
                    frontier_local_scores.pop(f_lbl, None)
                    continue
                sm_obj = cand_rec.get("smoke")
                sm_tasks = sm_obj.get("tasks") if isinstance(sm_obj, Mapping) else None
                if isinstance(sm_tasks, Mapping) and all(tid in sm_tasks for tid in req_tids):
                    sm_scs = [
                        sc
                        for tid in req_tids
                        if isinstance(sm_tasks.get(tid), Mapping)
                        and sm_tasks[tid].get("status") == "ok"
                        and (sc := finite_float(sm_tasks[tid].get("score"))) is not None
                    ]
                    if len(sm_scs) == len(req_tids):
                        frontier_local_scores[f_lbl] = float(sum(sm_scs) / len(sm_scs))
        f_bench_digs = tuple(b.digest for b in real_benches_for_frontier)
        f_mt_dig = str(getattr(model_context, "digest", "") or "") if mode_b else ""
        for f_lbl, f_h in archived.items():
            if f_h.digest == incumbent.digest or f_h.digest in disqualified_frontier_digests:
                continue
            f_tpl = getattr(f_h, "root", None)
            if not isinstance(f_tpl, Path) or not (f_tpl / "template" / "predictor.py").is_file():
                continue
            with contextlib.suppress(OSError):
                f_key = smoke_cache_key(
                    LOCAL_STAGE, template_digest(f_tpl / "template"), f_bench_digs, limits, model_tools_digest=f_mt_dig
                )
                f_reps = session_shared_judged.get(f_key)
                if (
                    isinstance(f_reps, Mapping)
                    and not _smoke_reports_have_gate_failure(f_reps)
                    and all(b.task.id in f_reps for b in real_benches_for_frontier)
                ):
                    f_scs = [
                        sc
                        for b in real_benches_for_frontier
                        if isinstance(f_reps.get(b.task.id), Mapping)
                        and f_reps[b.task.id].get("status") == "ok"
                        and (sc := finite_float(f_reps[b.task.id].get("score"))) is not None
                    ]
                    if len(f_scs) == len(real_benches_for_frontier):
                        frontier_local_scores[f_lbl] = float(sum(f_scs) / len(f_scs))
    tools = EvolverTools(root=root, incumbent=incumbent, names=names, tag=tag, smoke=benches[tasks[0].id],
                         others=[benches[task.id] for task in tasks[1:]], runtime=runtime, limits=limits,
                         forbidden=forbidden, deadline=deadline, usage=gateway.usage, event=events,
                         generation=generation, cancel=cancel, pinned=model is not None, archived=archived,
                         known=known, workers=workers,
                         method_research=method_research, method_registry=method_registry,
                         stagnant_rounds=stagnant, dead_ends=failed,
                         local_selection=local_selection, stage_prefix=stage_tag.lstrip("-"),
                         shared_judged=session_shared_judged, shared_evals=session_shared_evals,
                         paradigm_switch_slots=paradigm_switch_slots, clean_slate_slots=clean_slate_slots,
                         deadline_fn=deadline_fn,
                         playbook_dead_ends=exp_artifacts["playbook_dead_ends"],
                         relay_stage=relay_stage_num,
                         fast_track_active=bool(fast_track_note or force_template_only),
                         model_context=model_context if mode_b else None,
                         model_acquire_enabled=mode_b_acquire_on if mode_b else None,
                         suite_gates=suite.gates if suite is not None else None,
                         incumbent_episode_probe_rate=inc_ep_probe_rate,
                         web_search=agent_web_search,
                         agent_local_baseline=agent_local_baseline,
                         bootstrap_mode=bootstrap_mode,
                         bootstrap_frontier=eff_bootstrap_frontier,
                         force_template_only=force_template_only,
                         bootstrap_probe_floor=eff_boot_probe_floor,
                         stepping_stone_labels=active_stone_labels,
                         stepping_stone_digests=active_stone_digests,
                         frontier_local_scores=frontier_local_scores or None,
                         excluded_frontier_digests=disqualified_frontier_digests,
                         artifact_family_map=artifact_family_map)
    for candidate, base_lbl in seeded_bases.items():
        tools.bases[candidate] = base_lbl
        if candidate in seeded_scopes:
            tools._base_scopes[candidate] = seeded_scopes[candidate]
        if candidate in seeded_upgraded:
            tools._upgraded_backtests.add(candidate)
        if candidate in seeded_behaviors:
            tools._seeded_behaviors[candidate] = seeded_behaviors[candidate]
    agent = AgentSpec(model=settings.model, reasoning_effort=settings.reasoning_effort,
                      web_search=agent_web_search,
                      subagent_depth=1, parallel_tool_calls=10)
    follow_up = evolver_follow_up(deadline=deadline, minutes=settings.minutes, widest=evidence.get("widest"),
                                  deadline_fn=deadline_fn)
    ev_http_cancel = threading.Event()
    if cancel is not None and cancel.is_set():
        ev_http_cancel.set()

    class _EvHttpCancel:
        __slots__ = ("_local", "_outer")

        def __init__(self, local: threading.Event, outer: threading.Event | None) -> None:
            self._local = local
            self._outer = outer

        def is_set(self) -> bool:
            return self._local.is_set() or (self._outer is not None and self._outer.is_set())

    ev_agent_model_ctx: ModelToolsContext | None = None
    if mode_b and model_context is not None:
        ev_agent_model_ctx = ModelToolsContext(
            config=model_context.config,
            allowed_models=model_context.allowed_models,
            broker=model_context.broker,
            cache=model_context.cache,
            artifacts=model_context.artifacts,
            run_id=model_context.run_id or run_id,
            generation=model_context.generation,
            train_budget_remaining=model_context.train_budget_remaining,
            tool_call_seconds=model_context.tool_call_seconds,
            warmup_call_seconds=getattr(model_context, "warmup_call_seconds", None),
            allowed_train_tasks=getattr(model_context, "allowed_train_tasks", ()),
            forbidden_tasks=getattr(model_context, "forbidden_tasks", ()),
        )
        if ev_agent_model_ctx.broker is None or callable(
            getattr(ev_agent_model_ctx.broker, "register_http_session", None)
        ):
            ev_agent_model_ctx.ensure_broker(
                start_http=True, cancel=_EvHttpCancel(ev_http_cancel, cancel)
            )

    def _close_evolver_session() -> None:
        ev_http_cancel.set()
        if ev_agent_model_ctx is not None:
            with contextlib.suppress(Exception):
                ev_agent_model_ctx.release_http_session()
        tools.close()

    session = None
    try:
        if discovery is not None:
            discovery["builder_started_at"] = time.time()
        agent_extra: dict[str, Any] = {"model_context": ev_agent_model_ctx} if ev_agent_model_ctx is not None else {}
        session = run_agent(root=root, prompt=prompt, agent=agent, tools=tools.catalog(), gateway=gateway,
                            deadline=deadline, trajectory=trajectory, runtime=runtime, cancel=cancel,
                            follow_up=follow_up, on_close=_close_evolver_session, **agent_extra)
        candidates = tools.collect()
    except Cancelled as error:
        if discovery_session is not None:
            if error.session is not None:
                include_discovery(error.session, discovery_session)
            elif session is not None:
                session.status = "interrupted"
                include_discovery(session, discovery_session)
                error.session = session
        raise
    except AgentCrashed as error:  # the loop reviews once more, then stops the run (``_run_evolver_session``)
        if discovery_session is not None:
            include_discovery(error.session, discovery_session)
        raise
    finally:
        ev_http_cancel.set()
        if ev_agent_model_ctx is not None:
            with contextlib.suppress(Exception):
                ev_agent_model_ctx.release_http_session()
        shutil.rmtree(root, ignore_errors=True)
    # the builder's own searches, counted before the discovery session's activity is merged into the round's record
    # (the merged count read as the builder searching while its search was off)
    builder_searches = (session.activity.get("tool_calls") or {}).get("web_search", 0)
    if discovery_session is not None:
        include_discovery(session, discovery_session)
    session_dict = session.to_dict()
    raw_model_tel = (
        tools.model_telemetry_summary() if callable(getattr(tools, "model_telemetry_summary", None)) else {}
    )
    model_tel: dict[str, Any] = dict(raw_model_tel) if isinstance(raw_model_tel, Mapping) else {}
    tel_secs = finite_float(model_tel.get("model_tool_seconds")) or 0.0
    tel_dev = str(model_tel.get("device_used") or "").strip() or None
    tel_devs = list(model_tel.get("devices_used") or []) if isinstance(model_tel.get("devices_used"), list) else []
    has_model_tel = bool(mode_b or tel_secs > 0.0 or tel_dev)
    if has_model_tel:
        act_dict = dict(session_dict.get("activity") or {})
        act_dict["model_tool_seconds"] = tel_secs
        if tel_dev:
            act_dict["device_used"] = tel_dev
        if tel_devs:
            act_dict["devices_used"] = tel_devs
        session_dict["activity"] = act_dict
        session_dict["model_tool_seconds"] = tel_secs
        if tel_dev:
            session_dict["device_used"] = tel_dev
    outcome = {
        "session": session_dict,
        "candidates": candidates,
        **(
            {
                "model_tool_seconds": tel_secs,
                **({"device_used": tel_dev} if tel_dev else {}),
                **({"devices_used": tel_devs} if tel_devs else {}),
            }
            if has_model_tel
            else {}
        ),
    }
    if method_research != "internal":
        activity = session.activity
        queries = (activity.get("web_queries") or [])[:METHOD_RECORD_LIMIT]
        outcome["method_research"] = {
            "mode": method_research, "search_available": search_available,
            "web_search_calls": builder_searches,
            "discovery_web_search_calls": (discovery_session.activity.get("tool_calls") or {}).get("web_search", 0)
            if discovery_session is not None else 0,
            "web_queries": [query[:300] for query in queries if isinstance(query, str)],
            "search_responses": search_responses, "probes": tools.method_probes, "records": tools.method_records,
        }
        if discovery is not None:
            discovered_sources = {item["source"] for item in discovery["records"]}
            lead_sources = {item["source"] for lead in discovery.get("search_leads", []) for item in lead["sources"]}
            for item in tools.method_records:
                item["discovered_before_build"] = item["source"] in discovered_sources
                item["lead_found_before_build"] = item["source"] in lead_sources
            outcome["method_research"]["inherited_discovery" if inherited else "discovery"] = discovery
    return outcome


def _select_eligible_island_member(
    islands: Mapping[str, Any],
    island_key: str,
    *,
    archived: Mapping[str, Harness],
    incumbent_digest: str,
    clade_stats: Mapping[str, Any],
    min_delta: float | None = None,
    extra_check: Callable[[Mapping[str, Any]], bool] | None = None,
    excluded_digests: Iterable[str] | None = None,
) -> Mapping[str, Any] | None:
    """Select the first eligible archived member from ``island_key``.

    When ``min_delta`` is enforced (e.g. fast-track ``-0.012`` floor), entries with missing/``None`` delta
    are rejected rather than bypassing the floor; missing-delta entries belong strictly in exploration slots
    where ``min_delta is None``. Digests in ``excluded_digests`` (such as candidates with severe per-task
    template-direct crashes ``tpl_task_delta < -0.03``) are strictly skipped.
    """

    excl_set = {str(d) for d in (excluded_digests or ()) if d}
    island = islands.get(island_key) or {}
    ordered: list[Mapping[str, Any]] = []
    lead = island.get("leader")
    if isinstance(lead, Mapping):
        ordered.append(lead)
    for member in island.get("members") or ():
        if isinstance(member, Mapping) and all(
            member.get("digest") != item.get("digest") for item in ordered
        ):
            ordered.append(member)
    for item in ordered:
        lbl = str(item.get("label") or "")
        dig = str(item.get("digest") or "")
        if not lbl or lbl not in archived or archived[lbl].digest == incumbent_digest:
            continue
        if excl_set and (dig in excl_set or archived[lbl].digest in excl_set):
            continue
        item_children = max(0, int(item.get("children") or 0))
        eff_dig = dig or archived[lbl].digest
        _, stagnant_clade, exhausted = _clade_exhaustion(
            eff_dig,
            {eff_dig: item_children},
            clade_stats,
        )
        if stagnant_clade or exhausted:
            continue
        item_delta = finite_float(item.get("delta"))
        if min_delta is not None and (item_delta is None or item_delta < min_delta):
            continue
        if extra_check is not None and not extra_check(item):
            continue
        return item
    return None


def _names(view: dict[str, Any], incumbent: Harness) -> dict[str, str]:
    names = {view["seed"]["digest"]: view["seed"].get("name", "seed"), incumbent.digest: incumbent.name}
    for round_ in view["rounds"]:
        for stage in round_.get("relay_stages") or ():
            for candidate in stage.get("candidates") or ():
                if candidate.get("digest"):
                    names[candidate["digest"]] = str(
                        candidate.get("label") or f"g{round_['generation']}{candidate['name']}"
                    )
        for candidate in round_["candidates"]:
            if candidate.get("digest"):
                names[candidate["digest"]] = f"g{round_['generation']}{candidate['name']}"
    return names


__all__ = ["COLD_START_NAIVE_LOCAL_SCORE", "HARD_OVERLAP_EDITS", "METHOD_RESEARCH_MODES", "NAMES",
           "EvolverSettings", "EvolverTools",
           "archive_readme", "archive_versions", "bloat_warnings", "brief", "copy_tree", "dead_ends",
           "edit_lines", "edit_overlap", "evaluate_program_diagnostics", "evolver_follow_up",
           "extract_target_stem_groups", "forbidden_terms", "hook_problems",
           "instruction_warnings", "is_scalar_only_template_diff", "known_versions", "non_template_shell_digest",
           "patch_lines", "placeholder_proposal", "probe_failure_summary", "render_acquired_resources_md",
           "run_evolver", "run_program_counterfactual_probes", "target_stem_hardcoding_problems"]
