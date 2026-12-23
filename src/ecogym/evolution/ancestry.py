"""Where a run's starting version came from: the runs that evolved it, newest first.

A run can start from a version an earlier run adopted (``ecogym evolve run --harness <digest>``). Its own record then
shows no change from its start, though the start already holds the earlier run's gains; the panel says so. The
adoptions are followed back one run at a time: the run that adopted the version, the comparison that adopted it,
and that run's independent verification when the version is the run's final one. Only adoptions that took effect
count (a round cut short adopts nothing, see ``fold``).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from collections.abc import Set as AbstractSet
from typing import Any

import numpy as np

from ..kernel.ledger import Ledger
from .fold import fold

LIMIT = 5  # runs followed back
_PROVENANCE_EVENT_KINDS = (
    "evolve_started",
    "round_started",
    "round_planned",
    "bootstrap_step_started",
    "bootstrap_step_finished",
    "relay_stage_planned",
    "candidate_proposed",
    "candidate_rejected",
    "harness_adopted",
    "round_finished",
    "evolve_finished",
)


def _mean(values: Iterable[Any]) -> float | None:
    found = [float(value) for value in values if isinstance(value, (int, float))]
    return float(np.mean(found)) if found else None


def _verification(body: dict[str, Any] | None) -> dict[str, Any] | None:
    """The seed's and the final version's means, the gain with its interval and the verdict of one verification."""

    if not body:
        return None
    decision = body.get("decision") or {}
    means = body.get("means") or {}
    return {"seed": means.get("seed"), "final": means.get("final"), "delta": decision.get("delta"),
            "interval": decision.get("interval"), "reason": decision.get("reason"),
            "tasks": len(decision.get("tasks") or body.get("tasks") or [])}


def _step(view: dict[str, Any], digest: str) -> dict[str, Any] | None:
    """How the run ``view`` adopted ``digest``; None when it never did (or the adoption did not take effect)."""

    adoption = next((item for item in view["adoptions"] if item["digest"] == digest), None)
    if adoption is None:
        return None
    round_ = next((item for item in reversed(view["rounds"]) if item["generation"] == adoption["generation"]
                   and item.get("adopted") == adoption["name"]), {})
    candidate = next((item for item in round_.get("candidates", []) if item["name"] == adoption["name"]), {})
    decision = candidate.get("decision") or {}
    tasks = decision.get("tasks") or []
    final = view["incumbent"] == digest
    verification = view["verification"]
    return {"run_id": view["run_id"], "label": view.get("label", ""), "started_at": view["started_at"],
            "suite": (view.get("suite") or {}).get("id"),
            "seed": {key: view["seed"].get(key) for key in ("name", "digest")},
            "generation": adoption["generation"], "name": adoption["name"], "digest": digest,
            "summary": candidate.get("summary", ""),
            "before": _mean(item.get("incumbent") for item in tasks),
            "after": _mean(item.get("candidate") for item in tasks),
            "delta": decision.get("delta"), "interval": decision.get("interval"),
            "better": sum(1 for item in tasks if (item.get("delta") or 0) > 0), "tasks": len(tasks),
            "final": final,
            "holdout": _verification(verification.get("holdout")) if final else None,
            "sealed": {stage: _verification(body) for stage, body in (verification.get("sealed") or {}).items()}
            if final else {}}


def ancestry(ledger: Ledger, digest: str, *, exclude: str = "", limit: int | None = LIMIT) -> list[dict[str, Any]]:
    """The runs that evolved ``digest`` (a run's starting version), newest first; the entry after a run's is about
    that run's own starting version. ``exclude`` is the run asking, never its own ancestor."""

    adopters: dict[str, list[str]] = {}
    for event in ledger.events(kind="harness_adopted"):
        runs = adopters.setdefault(str(event.body.get("digest")), [])
        if event.run_id != exclude and event.run_id not in runs:
            runs.append(event.run_id)
    chain: list[dict[str, Any]] = []
    seen = {exclude}
    seen_digests: set[str] = set()
    while (limit is None or len(chain) < limit) and digest not in seen_digests:
        seen_digests.add(digest)
        step = None
        for run_id in adopters.get(digest, []):
            if run_id in seen:
                continue
            try:
                step = _step(fold(ledger.events(run_id)), digest)
            except (ValueError, KeyError):
                continue
            if step is not None:
                seen.add(run_id)
                break
        if step is None:
            break
        chain.append(step)
        digest = str(step["seed"]["digest"])
    return chain


def resolve_candidate_origin(
    candidate: Mapping[str, Any],
    *,
    round_incumbent: str = "",
    valid_digests: AbstractSet[str] | None = None,
) -> tuple[str, str]:
    """Canonical candidate origin resolver shared across evolution modules.

    Returns ``(origin_digest, origin_source)`` where ``origin_source`` is one of
    ``"base" | "beam_parent" | "parent" | "incumbent"`` (or ``("", "")`` when no valid digest exists).
    """

    def _accept(dig: str) -> bool:
        return bool(dig) and (valid_digests is None or dig in valid_digests)

    round_inc = str(round_incumbent or "").strip()
    raw_base = candidate.get("base")
    base_dig = str(raw_base.get("digest") or "").strip() if isinstance(raw_base, Mapping) else ""
    if not base_dig:
        base_dig = str(candidate.get("base_digest") or "").strip()
    if _accept(base_dig):
        return (base_dig, "base")

    beam_parent = str(candidate.get("beam_parent") or "").strip()
    if beam_parent and beam_parent != round_inc and _accept(beam_parent):
        return (beam_parent, "beam_parent")

    parent = str(candidate.get("parent") or "").strip()
    if _accept(parent):
        return (parent, "parent")

    if _accept(round_inc):
        return (round_inc, "incumbent")

    return ("", "")


def _candidate_upstream_digests(candidate: Mapping[str, Any], *, round_incumbent: str = "") -> set[str]:
    """Collect every explicit upstream digest referenced by ``candidate`` (for conservative DAG traversal)."""

    dig = str(candidate.get("digest") or "").strip()
    found: set[str] = set()
    origin_dig, _ = resolve_candidate_origin(candidate, round_incumbent=round_incumbent)
    raw_base = candidate.get("base")
    base_dig = str(raw_base.get("digest") or "").strip() if isinstance(raw_base, Mapping) else ""
    for item in (
        origin_dig,
        base_dig,
        str(candidate.get("base_digest") or "").strip(),
        str(candidate.get("beam_parent") or "").strip(),
        str(candidate.get("parent") or "").strip(),
        str(round_incumbent or "").strip(),
    ):
        if item and item != dig:
            found.add(item)
    return found


def provenance_runs(
    ledger: Ledger,
    digest: str,
    *,
    exclude: str = "",
    limit: int | None = None,
) -> set[str]:
    """Full multi-adopter + ``base`` + ``beam_parent`` + ``parent`` + ``seed.from_run`` provenance DAG traversal.

    Returns every evolution ``run_id`` (except ``exclude``) that directly or transitively produced, adopted,
    bootstrapped, relayed, or seeded ``digest`` or any of its upstream digests. Unlike ``ancestry()``, this
    follows all adopters/producers (not only the first), all non-incumbent ``base``/``beam_parent``/``parent``
    edges, and multi-hop cross-run chains without stopping at shared universal seeds.
    """

    start_digest = str(digest or "").strip()
    if not start_digest or (limit is not None and limit <= 0):
        return set()

    run_ids = ledger.runs(first="evolve_started")
    if not run_ids:
        return set()
    grouped = ledger.events_by_runs(run_ids, kinds=_PROVENANCE_EVENT_KINDS)

    producers: dict[str, set[str]] = {}
    parents_in_run: dict[tuple[str, str], set[str]] = {}
    run_seed_digest: dict[str, str] = {}
    run_from_run: dict[str, str] = {}

    def _register_candidate(
        cand: Mapping[str, Any],
        *,
        run_id: str,
        seed_digest: str,
        round_inc: str,
    ) -> None:
        dig = str(cand.get("digest") or "").strip()
        if not dig or dig == seed_digest:
            return
        producers.setdefault(dig, set()).add(run_id)
        upstream = _candidate_upstream_digests(cand, round_incumbent=round_inc)
        if upstream:
            parents_in_run.setdefault((run_id, dig), set()).update(upstream)

    for run_id, events in grouped.items():
        seed_digest = ""
        current_incumbent = ""
        incumbent_by_gen: dict[int, str] = {}

        for event in events:
            body = event.body
            kind = event.kind
            if kind == "evolve_started":
                seed = body.get("seed") if isinstance(body.get("seed"), Mapping) else {}
                seed_digest = str(seed.get("digest") or "").strip()
                current_incumbent = seed_digest
                if seed_digest:
                    run_seed_digest[run_id] = seed_digest
                from_run = str(seed.get("from_run") or "").strip()
                if from_run:
                    run_from_run[run_id] = from_run
            elif kind == "round_started":
                inc = str(body.get("incumbent") or "").strip()
                if inc:
                    current_incumbent = inc
                    raw_gen = body.get("generation")
                    if isinstance(raw_gen, int) and not isinstance(raw_gen, bool):
                        incumbent_by_gen[raw_gen] = inc
            elif kind == "round_planned":
                inc = str(body.get("incumbent") or current_incumbent or "").strip()
                if inc:
                    current_incumbent = inc
                    raw_gen = body.get("generation")
                    if isinstance(raw_gen, int) and not isinstance(raw_gen, bool):
                        incumbent_by_gen[raw_gen] = inc
                for cand in body.get("candidates") or ():
                    if isinstance(cand, Mapping):
                        _register_candidate(cand, run_id=run_id, seed_digest=seed_digest, round_inc=inc)
            elif kind == "bootstrap_step_started":
                inc = str(body.get("incumbent") or current_incumbent or "").strip()
                if inc:
                    current_incumbent = inc
            elif kind == "bootstrap_step_finished":
                inc = current_incumbent or seed_digest
                for seq_key in ("candidates", "frontier"):
                    for cand in body.get(seq_key) or ():
                        if isinstance(cand, Mapping):
                            _register_candidate(cand, run_id=run_id, seed_digest=seed_digest, round_inc=inc)
                grad = body.get("graduated_candidate")
                if isinstance(grad, Mapping):
                    _register_candidate(grad, run_id=run_id, seed_digest=seed_digest, round_inc=inc)
            elif kind == "relay_stage_planned":
                starting = str(body.get("starting") or current_incumbent or "").strip()
                for cand in body.get("candidates") or ():
                    if isinstance(cand, Mapping):
                        _register_candidate(
                            cand,
                            run_id=run_id,
                            seed_digest=seed_digest,
                            round_inc=starting or current_incumbent,
                        )
            elif kind in ("candidate_proposed", "candidate_rejected"):
                raw_gen = body.get("generation")
                round_inc = (
                    incumbent_by_gen.get(raw_gen, current_incumbent)
                    if isinstance(raw_gen, int) and not isinstance(raw_gen, bool)
                    else current_incumbent
                )
                _register_candidate(body, run_id=run_id, seed_digest=seed_digest, round_inc=round_inc)
            elif kind == "harness_adopted":
                dig = str(body.get("digest") or "").strip()
                if dig and dig != seed_digest:
                    producers.setdefault(dig, set()).add(run_id)
                    raw_gen = body.get("generation")
                    round_inc = (
                        incumbent_by_gen.get(raw_gen, current_incumbent)
                        if isinstance(raw_gen, int) and not isinstance(raw_gen, bool)
                        else current_incumbent
                    )
                    for parent_dig in (round_inc, seed_digest):
                        if parent_dig and parent_dig != dig:
                            parents_in_run.setdefault((run_id, dig), set()).add(parent_dig)
            elif kind == "round_finished":
                inc_after = str(body.get("incumbent") or "").strip()
                raw_gen = body.get("generation")
                prev_inc = (
                    incumbent_by_gen.get(raw_gen, current_incumbent)
                    if isinstance(raw_gen, int) and not isinstance(raw_gen, bool)
                    else current_incumbent
                )
                if inc_after:
                    if inc_after != seed_digest and inc_after != prev_inc:
                        producers.setdefault(inc_after, set()).add(run_id)
                        for parent_dig in (prev_inc, seed_digest):
                            if parent_dig and parent_dig != inc_after:
                                parents_in_run.setdefault((run_id, inc_after), set()).add(parent_dig)
                    current_incumbent = inc_after
            elif kind == "evolve_finished":
                fin = str(body.get("final") or "").strip()
                if fin and fin != seed_digest:
                    producers.setdefault(fin, set()).add(run_id)
                    for parent_dig in (current_incumbent, seed_digest):
                        if parent_dig and parent_dig != fin:
                            parents_in_run.setdefault((run_id, fin), set()).add(parent_dig)

    found: set[str] = set()
    seen_digests: set[str] = {start_digest}
    seen_runs: set[str] = set()
    digest_queue: deque[str] = deque([start_digest])
    run_queue: deque[str] = deque()

    while digest_queue or run_queue:
        if limit is not None and len(found) >= limit:
            break
        while digest_queue:
            if limit is not None and len(found) >= limit:
                break
            cur_dig = digest_queue.popleft()
            for rid in sorted(producers.get(cur_dig, ())):
                if rid != exclude and rid not in found:
                    found.add(rid)
                    if limit is not None and len(found) >= limit:
                        break
                if rid not in seen_runs:
                    seen_runs.add(rid)
                    run_queue.append(rid)
                for p_dig in sorted(parents_in_run.get((rid, cur_dig), ())):
                    if p_dig not in seen_digests:
                        seen_digests.add(p_dig)
                        digest_queue.append(p_dig)
        while run_queue:
            if limit is not None and len(found) >= limit:
                break
            cur_run = run_queue.popleft()
            from_run = run_from_run.get(cur_run, "")
            if from_run:
                if from_run != exclude and from_run not in found:
                    found.add(from_run)
                    if limit is not None and len(found) >= limit:
                        break
                if from_run not in seen_runs:
                    seen_runs.add(from_run)
                    run_queue.append(from_run)
            s_dig = run_seed_digest.get(cur_run, "")
            if s_dig and s_dig not in seen_digests:
                seen_digests.add(s_dig)
                digest_queue.append(s_dig)
    return found


__all__ = ["LIMIT", "ancestry", "provenance_runs", "resolve_candidate_origin"]
