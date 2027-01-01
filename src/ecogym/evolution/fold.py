"""Fold an evolution run's ledger events into one readable record.

Round 0 runs the starting harness on every training task. Each later round
has an evolver session that reviews the evidence and proposes candidates,
the candidates' and the incumbent's episodes, one comparison per candidate
and at most one adoption. The loop's state (incumbent, its unbiased episodes,
the versions already tried) is recomputed from this record, so a run can be
resumed after any finished round; an adoption takes effect only when its
round finishes (a round cut short reruns with the old incumbent).
``owner`` is the process that runs the run (named by ``evolve_resumed`` as
soon as a process continues it, then by each ``round_started``);
``stop_reason`` says why a stopped or failed run stopped. An adoption's check
on a sealed period (``adoption_checked``) is attached to its round as
``sealed_check``, an error never replacing a result. A run ended before its
last generation finishes with ``ended_early``. ``evolve_finished`` is final:
only verification events count after it (a process still running the run
cannot change its final version or reopen it).

A round's record holds the episodes its comparisons used: the last attempt
of each, written once the whole round has run. What a run spent is wider
(``spending``): every attempt it started, retried and interrupted ones and
whole rounds cut short included, its holdout episodes and every evolver
session; read from the episodes' own events, not from the rounds (on
2026-11-06 the rounds of evo:23336384a1aa held 352 of its 401 attempts and
262.9 of the 285.5 million tokens they used).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from ..kernel.canonical import canonical_json
from ..kernel.ledger import Event, Ledger

EVAL_SCALE_TEMPLATE = "template_direct"
EVAL_SCALE_EPISODE = "agent_episode"
_UNCONFIRMED_SCORE_STATUSES = frozenset({"timeout", "fit_timeout", "crashed", "fit_failed"})

START = "evolve_started"
EVENT_KINDS = frozenset({
    START,
    "round_started",
    "round_planned",
    "bootstrap_step_started",  # cold-start shadow deterministic template bootstrap step
    "bootstrap_step_finished",
    "relay_stage_planned",
    "relay_stage_finished",
    "evolver_finished",
    "evolver_note",
    "evolver_screen",  # compact screen_templates local trial batch recorded for cross-generation trial journal
    "evolver_model_trained",  # Mode B standalone model artifact trained strictly on calibration_fit_prefix
    "evolver_model_train_failed",  # Mode B standalone model training failure / timeout memory for future generations
    "evolver_resource_acquired",  # Mode B dynamic host-side PyPI package install / HF weight download record
    "expert_question",
    "candidate_proposed",
    "candidate_rejected",
    "episodes_finished",
    "candidate_compared",
    "harness_adopted",
    "round_finished",
    "playbook_updated",  # host-verified incremental ACE experience playbook delta after round commit
    "evolve_finished",
    "evolve_failed",
    "holdout_verified",
    "sealed_task",  # one task's sealed result, recorded as soon as it is judged
    "sealed_verified",
    "verify_failed",  # durable verification failure (e.g. LeakageError) surviving VM restarts
    "adoption_checked",  # an adopted version against the one it replaced, on the training tasks' validation period
    "method_reference_checked",  # optional public-method reference on development, after round commit
    "template_attribution_checked",  # fixed vs episode-selected programs on development, after round commit
    "voi_reprobe_checked",  # lightweight incumbent-only VOI probe resetting fast-track drift counters
    "outage_started",  # a model service stopped answering: no session starts until it answers again
    "outage_ended",
    "evolve_resumed",  # who continued a stopped run (a person, or the service by itself) and why it had stopped
    "rollover_triggered",  # idempotent record linking a finished wall_clock_deadline run to its chained child session
})
SCORED_STATUSES = (
    "finished",
    "timeout",
    "tool_loop_aborted",
)  # agent ran; unrecovered tool_loop_aborted is retried/excluded via infra_valid
AFTER_FINISH = frozenset({
    "holdout_verified",
    "sealed_task",
    "sealed_verified",
    "verify_failed",
    "adoption_checked",
    "rollover_triggered",
})
_EVOLVER_SIDE_FIELDS = {
    "evolver_note": "notes",
    "evolver_screen": "screens",
    "evolver_model_trained": "model_artifacts",
    "evolver_model_train_failed": "model_train_failures",
    "evolver_resource_acquired": "acquired_resources",
}


def _dedupe_entries(entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    merged: list[dict[str, Any]] = []
    for item in entries:
        key = canonical_json(item)
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
    return merged


def _prepend_unique(
    prefix: Sequence[dict[str, Any]], existing: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Idempotently prepend ``prefix`` before ``existing``, deduplicating identical entries in order."""

    return _dedupe_entries([*prefix, *existing])


def _is_usable_for_scale(item: Any) -> bool:
    if not isinstance(item, Mapping):
        return False
    role = item.get("role")
    if role is not None and role not in ("candidate", "incumbent"):
        return False
    status = item.get("status")
    if status is not None and status not in SCORED_STATUSES:
        return False
    return not (item.get("score_status") in _UNCONFIRMED_SCORE_STATUSES and not item.get("score_rejudged"))


def round_eval_scale(round_: Mapping[str, Any]) -> str:
    """Return ``'template_direct'`` for fast-track rounds or rounds whose usable entries are all fast-track,
    otherwise ``'agent_episode'``."""

    plan = round_.get("plan")
    if bool(round_.get("fast_track")) or (isinstance(plan, Mapping) and bool(plan.get("fast_track"))):
        return EVAL_SCALE_TEMPLATE
    usable_eps = [item for item in (round_.get("episodes") or ()) if _is_usable_for_scale(item)]
    if usable_eps:
        return EVAL_SCALE_TEMPLATE if all(bool(item.get("fast_track")) for item in usable_eps) else EVAL_SCALE_EPISODE
    stages = [st for st in (round_.get("relay_stages") or ()) if isinstance(st, Mapping)]
    usable_stage_eps = [
        item for st in stages for item in (st.get("episodes") or ()) if _is_usable_for_scale(item)
    ]
    if usable_stage_eps:
        return (
            EVAL_SCALE_TEMPLATE
            if all(bool(item.get("fast_track")) for item in usable_stage_eps)
            else EVAL_SCALE_EPISODE
        )
    finished_stages = [st for st in stages if st.get("finished")]
    if finished_stages and all(bool(st.get("fast_track")) for st in finished_stages):
        return EVAL_SCALE_TEMPLATE
    if round_.get("eval_scale") == EVAL_SCALE_TEMPLATE:
        return EVAL_SCALE_TEMPLATE
    return EVAL_SCALE_EPISODE


def finished_rounds(view: Mapping[str, Any], *, include_gen0: bool = True) -> list[dict[str, Any]]:
    """Canonical deduplicated list of finalized (``finished=True``) rounds, latest per generation, ordered by
    generation."""

    by_gen: dict[int, dict[str, Any]] = {}
    for round_ in view.get("rounds") or ():
        if not isinstance(round_, Mapping) or not round_.get("finished"):
            continue
        raw_gen = round_.get("generation")
        if isinstance(raw_gen, bool):
            continue
        if isinstance(raw_gen, int):
            gen = raw_gen
        else:
            try:
                gen = int(raw_gen)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
        if not include_gen0 and gen <= 0:
            continue
        by_gen[gen] = round_ if isinstance(round_, dict) else dict(round_)
    return [by_gen[gen] for gen in sorted(by_gen)]


def _record_beam_evolver(container: dict[str, Any], body: dict[str, Any]) -> None:
    """Keep the latest evolver session per ``beam_branch`` and archive superseded attempts in ``earlier_evolvers``."""

    branches = container.setdefault("beam_evolvers", [])
    branch = body.get("beam_branch")
    prev_idx = next((i for i, ev in enumerate(branches) if ev.get("beam_branch") == branch), None)
    if prev_idx is not None:
        container.setdefault("earlier_evolvers", []).append(branches[prev_idx])
        branches[prev_idx] = body
    else:
        branches.append(body)


def fold(events: Sequence[Event]) -> dict[str, Any]:
    if not events or events[0].kind != START:
        raise ValueError("an evolution run starts with evolve_started")
    start = events[0]
    _start_cfg = start.body.get("config") if isinstance(start.body.get("config"), Mapping) else {}
    _raw_parent = start.body.get("parent_run_id", _start_cfg.get("parent_run_id"))
    _parent_run_id = str(_raw_parent).strip() if isinstance(_raw_parent, str) and _raw_parent.strip() else None
    _raw_ridx = start.body.get("rollover_index", _start_cfg.get("rollover_index", 0))
    _rollover_index = int(_raw_ridx) if isinstance(_raw_ridx, int) and not isinstance(_raw_ridx, bool) else 0
    _auto_rollover = bool(start.body.get("auto_rollover", _start_cfg.get("auto_rollover", False)))
    _raw_rhours = start.body.get("rollover_session_hours", _start_cfg.get("rollover_session_hours", 24.0))
    _rollover_session_hours = (
        float(_raw_rhours)
        if isinstance(_raw_rhours, (int, float))
        and not isinstance(_raw_rhours, bool)
        and math.isfinite(float(_raw_rhours))
        and float(_raw_rhours) > 0.0
        else 24.0
    )
    _raw_max_r = start.body.get("max_rollovers", _start_cfg.get("max_rollovers", 8))
    _max_rollovers = int(_raw_max_r) if isinstance(_raw_max_r, int) and not isinstance(_raw_max_r, bool) else 8
    view: dict[str, Any] = {
        "run_id": start.run_id,
        "started_at": start.at,
        "updated_at": events[-1].at,
        "status": "running",
        **start.body,
        "parent_run_id": _parent_run_id,
        "rollover_index": _rollover_index,
        "auto_rollover": _auto_rollover,
        "rollover_session_hours": _rollover_session_hours,
        "max_rollovers": _max_rollovers,
        "rollover_child_run_id": None,
        "rounds": [],
        "bootstrap_steps": [],
        "bootstrap_frontier": [],
        "bootstrap_completed": False,
        "bootstrap_graduated": False,
        "bootstrap_exit_reason": None,
        "bootstrap_graduated_candidate": None,
        "bootstrap_evolvers": [],
        "notes": [],
        "screens": [],
        "model_artifacts": [],
        "model_train_failures": [],
        "acquired_resources": [],
        "playbook_deltas": [],
        "questions": [],
        "incumbent": start.body["seed"]["digest"],
        "frontier": [{
            "digest": start.body["seed"]["digest"],
            "behavior": start.body["seed"].get("behavior") or start.body["seed"]["digest"],
            "label": start.body["seed"].get("name") or "seed",
            "score": None,
            "delta": 0.0,
            "generation": 0,
            "role": "incumbent",
            "passed": True,
        }],
        "adoptions": [],
        "verification": {"holdout": None, "sealed": {}, "sealed_tasks": []},
        "last_seq": events[-1].seq,
    }
    current: dict[str, Any] | None = None
    current_bootstrap: dict[str, Any] | None = None
    pending: dict[str, Any] | None = None  # the current round's adoption, applied when the round finishes
    waiting_by_model: dict[str, dict[str, Any]] = {}
    for event in events[1:]:
        body = event.body
        if view["status"] == "finished" and event.kind not in AFTER_FINISH:
            view["ignored_after_finish"] = view.get("ignored_after_finish", 0) + 1
            continue
        if event.kind == "rollover_triggered":
            child_id = body.get("child_run_id") or body.get("rollover_child_run_id")
            if isinstance(child_id, str) and child_id.strip():
                view["rollover_child_run_id"] = child_id.strip()
                view["rollover_triggered_at"] = event.at
            continue
        if event.kind == "adoption_checked":  # attached to the round that adopted, whenever the check ran
            view["adoption_checks"] = [*view.get("adoption_checks", []), body]
            target = next((item for item in reversed(view["rounds"]) if item["generation"] == body.get("generation")
                           and item["finished"]), None)
            held = target.get("sealed_check") if target is not None else None
            if target is not None and not (body.get("error") and held and not held.get("error")):
                target["sealed_check"] = body
            continue
        if event.kind == "method_reference_checked":
            target = next((item for item in reversed(view["rounds"]) if item["generation"] == body.get("generation")
                           and item["finished"]), None)
            if target is not None:
                target["public_references"] = body
            continue
        if event.kind == "template_attribution_checked":
            target = next((item for item in reversed(view["rounds"]) if item["generation"] == body.get("generation")
                           and item["finished"] and (item.get("plan") or {}).get("id") == body.get("round_plan")), None)
            if target is not None:
                held = target.get("template_attribution")
                held_is_err = isinstance(held, Mapping) and (bool(held.get("error")) or held.get("status") == "error")
                body_is_err = bool(body.get("error")) or body.get("status") == "error"
                if held is None or (held_is_err and not body_is_err):
                    target["template_attribution"] = body
            continue
        if event.kind == "playbook_updated":
            entry = {"at": event.at, **body}
            view["playbook_deltas"].append(entry)
            target = next(
                (item for item in reversed(view["rounds"])
                 if item["generation"] == body.get("generation") and item["finished"]),
                None,
            )
            if target is not None:
                target["playbook_update"] = entry
            continue
        if event.kind in ("outage_started", "outage_ended"):
            model_name = str(body.get("model") or "")
            if event.kind == "outage_started":
                waiting_entry = {"since": event.at, **body}
                waiting_by_model.pop(model_name, None)
                waiting_by_model[model_name] = waiting_entry
                view["waiting"] = waiting_entry
                view["waiting_models"] = dict(waiting_by_model)
            else:
                if model_name:
                    waiting_by_model.pop(model_name, None)
                else:
                    waiting_by_model.clear()
                if waiting_by_model:
                    view["waiting"] = next(reversed(waiting_by_model.values()))
                    view["waiting_models"] = dict(waiting_by_model)
                else:
                    view.pop("waiting", None)
                    view.pop("waiting_models", None)
            if current is not None:
                current.setdefault("outages", []).append({"at": event.at, "kind": event.kind, **body})
            continue
        if event.kind == "voi_reprobe_checked":
            view.setdefault("voi_reprobes", []).append({"at": event.at, "seq": event.seq, **body})
            continue
        if event.kind == "evolve_resumed":  # the resuming process owns the run from here, before its first round
            view.setdefault("resumes", []).append({"at": event.at, **body})
            _running(view)
            if body.get("owner"):
                view["owner"] = body["owner"]
            cfg_updates: dict[str, Any] = {}
            if (isinstance(body.get("concurrency"), int)
                    and not isinstance(body.get("concurrency"), bool)
                    and body["concurrency"] > 0):
                cfg_updates["concurrency"] = body["concurrency"]
            for str_key in ("model", "evolver_model"):
                raw_s = body.get(str_key)
                if isinstance(raw_s, str) and raw_s.strip():
                    cfg_updates[str_key] = raw_s.strip()
            raw_dl = body.get("deadline_unix")
            if (isinstance(raw_dl, (int, float)) and not isinstance(raw_dl, bool)
                    and math.isfinite(float(raw_dl)) and float(raw_dl) > 0.0):
                cfg_updates["deadline_unix"] = float(raw_dl)
            raw_res = body.get("holdout_verify_reserve_seconds")
            if (isinstance(raw_res, (int, float)) and not isinstance(raw_res, bool)
                    and math.isfinite(float(raw_res)) and float(raw_res) >= 0.0):
                cfg_updates["holdout_verify_reserve_seconds"] = float(raw_res)
            if isinstance(body.get("auto_verify_on_finish"), bool):
                cfg_updates["auto_verify_on_finish"] = body["auto_verify_on_finish"]
            if cfg_updates:
                view["config"] = {**(view.get("config") or {}), **cfg_updates}
            continue
        if event.kind == "bootstrap_step_started":
            waiting_by_model.clear()
            view.pop("waiting", None)
            view.pop("waiting_models", None)
            _running(view)
            if body.get("owner"):
                view["owner"] = body.get("owner")
            step_num = int(body.get("step") or (len(view["bootstrap_steps"]) + 1))
            existing = next((item for item in view["bootstrap_steps"] if int(item.get("step", -1)) == step_num), None)
            if existing is None:
                existing = {
                    "step": step_num,
                    "max_steps": body.get("max_steps"),
                    "incumbent": body.get("incumbent"),
                    "started_at": event.at,
                    "measurement": body.get("measurement"),
                    "base_measurement": body.get("base_measurement"),
                    "expert_until": body.get("expert_until"),
                    "guidance": body.get("guidance"),
                    "inc_agent_score": body.get("inc_agent_score"),
                    "inc_tpl_score": body.get("inc_tpl_score"),
                    "evolver": None,
                    "notes": [],
                    "screens": [],
                    "model_artifacts": [],
                    "model_train_failures": [],
                    "acquired_resources": [],
                    "candidates": [],
                    "episodes": [],
                    "frontier": list(body.get("frontier") or []),
                    "finished": False,
                }
                view["bootstrap_steps"].append(existing)
            else:
                existing.update({
                    "max_steps": body.get("max_steps", existing.get("max_steps")),
                    "incumbent": body.get("incumbent", existing.get("incumbent")),
                    "resumed_at": event.at,
                    "measurement": body.get("measurement", existing.get("measurement")),
                    "base_measurement": body.get("base_measurement", existing.get("base_measurement")),
                    "expert_until": body.get("expert_until", existing.get("expert_until")),
                    "guidance": body.get("guidance", existing.get("guidance")),
                    "inc_agent_score": body.get("inc_agent_score", existing.get("inc_agent_score")),
                    "inc_tpl_score": body.get("inc_tpl_score", existing.get("inc_tpl_score")),
                    "frontier": list(body.get("frontier") or existing.get("frontier") or []),
                    "finished": False,
                })
                existing.pop("finished_at", None)
            current_bootstrap = existing
            if isinstance(body.get("frontier"), list):
                view["bootstrap_frontier"] = list(body["frontier"])
            continue
        if event.kind == "bootstrap_step_finished":
            step_num = int(body.get("step") or len(view["bootstrap_steps"]) or 1)
            existing = next((item for item in view["bootstrap_steps"] if int(item.get("step", -1)) == step_num), None)
            if existing is None:
                existing = {
                    "step": step_num,
                    "started_at": event.at,
                    "evolver": None,
                    "notes": [],
                    "screens": [],
                    "model_artifacts": [],
                    "model_train_failures": [],
                    "acquired_resources": [],
                }
                view["bootstrap_steps"].append(existing)
            existing.update({
                "max_steps": body.get("max_steps", existing.get("max_steps")),
                "plan_id": body.get("plan_id", existing.get("plan_id")),
                "measurement": body.get("measurement", existing.get("measurement")),
                "base_measurement": body.get("base_measurement", existing.get("base_measurement")),
                "candidates": list(body.get("candidates") or []),
                "episodes": list(body.get("episodes") or []),
                "frontier": list(body.get("frontier") or []),
                "best_score": body.get("best_score"),
                "step_gain": body.get("step_gain"),
                "best_hard_score": body.get("best_hard_score"),
                "hard_step_gain": body.get("hard_step_gain"),
                "inc_agent_score": body.get("inc_agent_score", existing.get("inc_agent_score")),
                "inc_tpl_score": body.get("inc_tpl_score", existing.get("inc_tpl_score")),
                "completed": bool(body.get("completed")),
                "graduated": bool(body.get("graduated")),
                "exit_reason": body.get("exit_reason"),
                **(
                    {"graduated_candidate": dict(body["graduated_candidate"])}
                    if isinstance(body.get("graduated_candidate"), Mapping)
                    else {}
                ),
                "finished": True,
                "finished_at": event.at,
            })
            if isinstance(body.get("frontier"), list):
                view["bootstrap_frontier"] = list(body["frontier"])
            if body.get("completed"):
                view["bootstrap_completed"] = True
            if body.get("graduated"):
                view["bootstrap_graduated"] = True
            if body.get("exit_reason") is not None:
                view["bootstrap_exit_reason"] = body.get("exit_reason")
            if isinstance(body.get("graduated_candidate"), Mapping):
                view["bootstrap_graduated_candidate"] = dict(body["graduated_candidate"])
            current_bootstrap = None
            continue
        if event.kind == "evolver_finished" and body.get("bootstrap_step") is not None:
            step_num = int(body["bootstrap_step"])
            existing = next((item for item in view["bootstrap_steps"] if int(item.get("step", -1)) == step_num), None)
            if existing is None:
                existing = {
                    "step": step_num,
                    "started_at": event.at,
                    "evolver": None,
                    "candidates": [],
                    "episodes": [],
                    "frontier": [],
                    "finished": False,
                }
                view["bootstrap_steps"].append(existing)
            if existing.get("evolver") is not None:
                existing.setdefault("earlier_evolvers", []).append(existing["evolver"])
            existing["evolver"] = body
            view["bootstrap_evolvers"].append(body)
            continue
        if event.kind == "round_started":
            current_bootstrap = None
            waiting_by_model.clear()
            view.pop("waiting", None)
            view.pop("waiting_models", None)
            _running(view)
            view["owner"] = body.get("owner")
            if (current is not None and not current["finished"]
                    and current["generation"] == body["generation"]
                    and ((body.get("resume_plan") and (current.get("plan") or {}).get("id") == body["resume_plan"])
                         or (body.get("resume_relay") and current.get("relay_stages")))):
                current["resumed_at"] = event.at
                if "incumbent_reused" in body:
                    current["incumbent_reused"] = bool(body["incumbent_reused"])
                pending = None
                continue
            current = {"generation": body["generation"], "incumbent": body["incumbent"], "started_at": event.at,
                       "evolver": None, "notes": [], "screens": [], "model_artifacts": [],
                       "model_train_failures": [], "acquired_resources": [],
                       "candidates": {}, "episodes": [], "adopted": None,
                       "finished": False, "guidance": body.get("guidance"),
                       "expert_until": body.get("expert_until"), "relay_stages": [],
                       **({"bootstrap_graduation": True} if body.get("bootstrap_graduation") else {})}
            pending = None
            view["rounds"].append(current)
        elif event.kind in _EVOLVER_SIDE_FIELDS:
            field = _EVOLVER_SIDE_FIELDS[event.kind]
            entry = {"at": event.at, **body}
            view[field].append(entry)
            ev_gen = body.get("generation")
            if (
                current is not None
                and not current["finished"]
                and (ev_gen is None or ev_gen == current["generation"])
            ):
                current.setdefault(field, []).append(entry)
            elif current_bootstrap is not None:
                current_bootstrap.setdefault(field, []).append(entry)
        elif event.kind == "expert_question":
            view["questions"].append({"id": f"{event.run_id}#{event.seq}", "at": event.at, **body})
        elif current is None:
            if event.kind in (
                "evolve_finished",
                "evolve_failed",
                "holdout_verified",
                "sealed_task",
                "sealed_verified",
                "verify_failed",
            ):
                if event.kind in ("evolve_finished", "evolve_failed"):
                    waiting_by_model.clear()
                    current_bootstrap = None
                _closing(view, event)
            continue
        elif event.kind == "round_planned":
            current["plan"] = body
            if body.get("bootstrap_graduation"):
                current["bootstrap_graduation"] = True
            if "incumbent_reused" in body:
                current["incumbent_reused"] = bool(body["incumbent_reused"])
            else:
                current.pop("incumbent_reused", None)
        elif event.kind == "relay_stage_planned":
            stage_num = int(body["stage"])
            existing = next((item for item in current["relay_stages"] if item["stage"] == stage_num), None)
            if existing is None:
                existing = {"stage": stage_num, "started_at": event.at, "episodes": [], "ranking": [],
                            "leader": None, "finished": False, "evolver": None}
                current["relay_stages"].append(existing)
            existing.update({
                "total_stages": body.get("total_stages"),
                "plan_id": body.get("plan_id"),
                "measurement": body.get("measurement"),
                "base_measurement": body.get("base_measurement"),
                "tasks": list(body.get("tasks") or []),
                "incumbent_tasks": list(body.get("incumbent_tasks") or []),
                "starting": body.get("starting"),
                "candidates": list(body.get("candidates") or []),
                "rejected": list(body.get("rejected") or []),
                "episodes": [],
                "ranking": [],
                "leader": None,
                "fast_track": False,
                "finished": False,
            })
            existing.pop("finished_at", None)
        elif event.kind == "relay_stage_finished":
            stage_num = int(body["stage"])
            existing = next((item for item in current["relay_stages"] if item["stage"] == stage_num), None)
            if existing is None:
                existing = {"stage": stage_num, "started_at": event.at, "evolver": None, "candidates": []}
                current["relay_stages"].append(existing)
            existing.update({
                "total_stages": body.get("total_stages", existing.get("total_stages")),
                "plan_id": body.get("plan_id", existing.get("plan_id")),
                "tasks": list(body.get("tasks") or existing.get("tasks") or []),
                "episodes": list(body.get("episodes") or []),
                "ranking": list(body.get("ranking") or []),
                "leader": body.get("leader"),
                **({"elites": list(body["elites"])} if isinstance(body.get("elites"), list) else {}),
                "fast_track": bool(body.get("fast_track")),
                "finished": True,
                "finished_at": event.at,
            })
        elif event.kind == "evolver_finished":
            relay_stage = body.get("relay_stage")
            if relay_stage is not None:
                stage_num = int(relay_stage)
                existing = next((item for item in current["relay_stages"] if item["stage"] == stage_num), None)
                if existing is None:
                    existing = {"stage": stage_num, "started_at": event.at, "episodes": [], "ranking": [],
                                "leader": None, "finished": False, "evolver": None, "candidates": []}
                    current["relay_stages"].append(existing)
                if body.get("beam_branch") is not None:
                    _record_beam_evolver(existing, body)
                elif existing.get("evolver") is not None:
                    existing.setdefault("earlier_evolvers", []).append(existing["evolver"])
                existing["evolver"] = body
                current.setdefault("relay_evolvers", []).append(body)
                current["evolver"] = body
            elif body.get("beam_branch") is not None:
                _record_beam_evolver(current, body)
                current["evolver"] = body
            else:
                if current["evolver"] is not None:  # a session the service cut short, reviewed again (``rerun``)
                    current.setdefault("earlier_evolvers", []).append(current["evolver"])
                current["evolver"] = body
        elif event.kind in ("candidate_proposed", "candidate_rejected"):
            status = "proposed" if event.kind == "candidate_proposed" else body.get("status", "rejected")
            current["candidates"][body["name"]] = {**body, "status": status, "decision": None}
        elif event.kind == "episodes_finished":
            current["episodes"] = body["episodes"]
            if body.get("fast_track"):
                current["fast_track"] = True
            if body.get("incumbent_reused"):
                current["incumbent_reused"] = True
            else:
                current.pop("incumbent_reused", None)
        elif event.kind == "candidate_compared":
            entry = current["candidates"].setdefault(body["name"], {"name": body["name"], "status": "proposed"})
            entry["decision"] = body["decision"]
            entry["missing"] = body.get("missing") or []  # training tasks without usable episodes
            if body["decision"]["adopted"]:
                entry["status"] = "passed"
            elif entry["status"] in ("proposed", "passed"):
                entry["status"] = "not_adopted"
        elif event.kind == "harness_adopted":
            pending = body
        elif event.kind == "round_finished":
            current["finished"] = True
            current["finished_at"] = event.at
            current["incumbent_after"] = body["incumbent"]
            current["outcome"] = body.get("outcome")
            if body.get("wall_seconds") is not None:
                current["wall_seconds"] = body["wall_seconds"]
            if isinstance(body.get("frontier"), list):
                current["frontier"] = list(body["frontier"])
                view["frontier"] = list(body["frontier"])
            view["incumbent"] = body["incumbent"]
            if pending is not None and body.get("adopted") == pending["name"]:
                current["adopted"] = pending["name"]
                current["candidates"][pending["name"]]["status"] = "adopted"
                view["adoptions"].append({"generation": pending["generation"], "name": pending["name"],
                                          "digest": pending["digest"], "delta": pending.get("delta")})
            pending = None
        else:
            if event.kind in ("evolve_finished", "evolve_failed"):
                waiting_by_model.clear()
                current_bootstrap = None
            _closing(view, event)
    boot_evolvers = [dict(ev) for ev in (view.get("bootstrap_evolvers") or ()) if isinstance(ev, Mapping)]
    boot_steps_with_ev = [
        dict(st) for st in (view.get("bootstrap_steps") or ()) if isinstance(st, Mapping) and st.get("evolver")
    ]
    boot_side_entries: dict[str, list[dict[str, Any]]] = {
        field: _dedupe_entries([
            item
            for st in (view.get("bootstrap_steps") or ())
            if isinstance(st, Mapping)
            for item in (st.get(field) or ())
        ])
        for field in _EVOLVER_SIDE_FIELDS.values()
    }
    for round_ in view["rounds"]:
        round_["candidates"] = [round_["candidates"][name] for name in sorted(round_["candidates"])]
        is_boot_grad = bool(
            round_.get("bootstrap_graduation")
            or (round_.get("plan") or {}).get("bootstrap_graduation")
        )
        if is_boot_grad:
            if boot_evolvers and not round_.get("bootstrap_evolvers"):
                round_["bootstrap_evolvers"] = list(boot_evolvers)
                if boot_steps_with_ev and not round_.get("bootstrap_steps"):
                    round_["bootstrap_steps"] = list(boot_steps_with_ev)
            for field, items in boot_side_entries.items():
                if items:
                    existing_items = list(round_.get(field) or ())
                    round_[field] = _prepend_unique(items, existing_items)
        if research := round_research(round_):
            round_["method_research"] = research
        round_["eval_scale"] = round_eval_scale(round_)
    return view


def round_sessions(round_: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The evolver sessions whose work a round kept: each relay stage's/beam branch's kept session(s), or else the
    round's last session (including bootstrap evolver sessions attached to a graduation round)."""

    stages = sorted((stage for stage in round_.get("relay_stages") or () if stage.get("evolver")),
                    key=lambda stage: int(stage["stage"]))
    if stages:
        found: list[dict[str, Any]] = []
        for stage in stages:
            branches = stage.get("beam_evolvers") or []
            if branches:
                found.extend(branches)
            else:
                found.append(stage["evolver"])
        return found
    beam_evs = round_.get("beam_evolvers") or []
    if beam_evs:
        return list(beam_evs)
    if round_.get("evolver"):
        return [round_["evolver"]]
    boot_evs = round_.get("bootstrap_evolvers") or []
    if boot_evs:
        return list(boot_evs)
    return []


def round_discovery(round_: Mapping[str, Any]) -> dict[str, Any] | None:
    """The research a round's independent discovery session handed over (relay stage 1, or the round's only
    session); None when none ran or search was unavailable."""

    for session in round_sessions(round_):
        found = (session.get("method_research") or {}).get("discovery")
        if found and found.get("status") != "search_unavailable":
            return found
    return None


def round_research(round_: Mapping[str, Any]) -> dict[str, Any] | None:
    """A round's method research over its kept sessions (``round_sessions``): the probes, records and queries of
    every relay stage together, and the discovery handed over. A round's ``evolver`` is its last relay stage's
    session, so until 0.6.0 every reader of a relay round's research (later discoveries' cooldown, the next
    generations' guidance, the public reference check, the panel) missed stage 1's discovery."""

    found = [research for session in round_sessions(round_) if (research := session.get("method_research"))]
    if len(found) <= 1:
        return found[0] if found else None
    merged: dict[str, Any] = {**found[-1], "sessions": len(found)}
    for key in ("probes", "records", "web_queries"):
        merged[key] = [item for research in found for item in research.get(key) or ()]
    for key in ("web_search_calls", "discovery_web_search_calls"):
        merged[key] = sum(int(research.get(key) or 0) for research in found)
    merged["search_responses"] = {key: sum(int((research.get("search_responses") or {}).get(key) or 0)
                                           for research in found) for key in ("attempted", "http_200", "auth_failed")}
    merged.pop("inherited_discovery", None)
    discovery = next((research["discovery"] for research in found if research.get("discovery")), None)
    if discovery is not None:
        merged["discovery"] = discovery
    else:
        merged.pop("discovery", None)
    return merged


def _going_on(view: dict[str, Any], status: str) -> None:
    """A stopped or failed run goes on (``running``) or is ended (``finished``): why it stopped becomes history."""

    if view["status"] in ("failed", "stopped"):
        view.setdefault("interruptions", []).append(view.pop("error", None))
        view.pop("stop_reason", None)
        view.pop("quota_exhausted", None)
    view["status"] = status


def _running(view: dict[str, Any]) -> None:
    _going_on(view, "running")


def _closing(view: dict[str, Any], event: Event) -> None:
    if event.kind == "evolve_finished":
        _going_on(view, "finished")
        view["finished_at"] = event.at
        view["result"] = event.body
        view["ended_early"] = bool(event.body.get("ended_early"))
        view.pop("waiting", None)
        view.pop("waiting_models", None)
    elif event.kind == "evolve_failed":
        view["status"] = "stopped" if event.body.get("stopped") else "failed"
        view["error"] = event.body.get("error")
        view["stop_reason"] = event.body.get("reason")  # user | shutdown | service_down | None (other failures)
        if event.body.get("quota_exhausted"):
            view["quota_exhausted"] = True
        else:
            view.pop("quota_exhausted", None)
        view.pop("waiting", None)
        view.pop("waiting_models", None)
    elif event.kind == "holdout_verified":
        held = view["verification"].get("holdout")
        if not (event.body.get("complete") is False and held and held.get("complete") is not False):
            view["verification"]["holdout"] = {"at": event.at, **event.body}
        if event.body.get("complete") is not False:
            failures = view["verification"].get("failures")
            if isinstance(failures, dict):
                failures.pop("holdout", None)
                last_f = view["verification"].get("last_failure")
                if isinstance(last_f, Mapping) and last_f.get("kind") == "holdout":
                    if failures:
                        view["verification"]["last_failure"] = next(reversed(failures.values()))
                    else:
                        view["verification"].pop("last_failure", None)
    elif event.kind == "sealed_task":
        view["verification"].setdefault("sealed_tasks", []).append({"at": event.at, **event.body})
    elif event.kind == "sealed_verified":
        stage = event.body["stage"]
        held = view["verification"]["sealed"].get(stage)
        if not (event.body.get("complete") is False and held and held.get("complete") is not False):
            view["verification"]["sealed"][stage] = {"at": event.at, **event.body}
        if event.body.get("complete") is not False:
            failures = view["verification"].get("failures")
            if isinstance(failures, dict):
                failures.pop(stage, None)
                last_f = view["verification"].get("last_failure")
                if isinstance(last_f, Mapping) and last_f.get("kind") == "sealed" and last_f.get("stage") == stage:
                    if failures:
                        view["verification"]["last_failure"] = next(reversed(failures.values()))
                    else:
                        view["verification"].pop("last_failure", None)
    elif event.kind == "verify_failed":
        kind = str(event.body.get("kind") or "holdout")
        stage = event.body.get("stage")
        fail_key = str(stage) if (kind == "sealed" and stage) else kind
        err_type = str(event.body.get("error_type") or "Error")
        msg = str(event.body.get("message") or event.body.get("error") or "")
        err_text = str(event.body.get("error") or f"verification failed: {err_type}: {msg}")
        rec: dict[str, Any] = {
            "at": event.at,
            "kind": kind,
            **({"stage": str(stage)} if stage else {}),
            "error_type": err_type,
            "message": msg,
            "error": err_text,
        }
        failures = view["verification"].setdefault("failures", {})
        failures.pop(fail_key, None)
        failures[fail_key] = rec
        view["verification"]["last_failure"] = rec


def round_episodes(round_: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every episode recorded in one round and its intra-generation relay stages (deduplicated by episode id)."""

    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for stage in round_.get("relay_stages") or ():
        for item in stage.get("episodes") or ():
            ep = item.get("episode")
            if ep and ep in seen:
                continue
            if ep:
                seen.add(ep)
            found.append(item)
    for item in round_.get("episodes") or ():
        ep = item.get("episode")
        if ep and ep in seen:
            continue
        if ep:
            seen.add(ep)
        found.append(item)
    return found


def all_round_episodes(view: Mapping[str, Any], *, include_unfinished: bool = False) -> list[dict[str, Any]]:
    """Every episode recorded in the run's rounds and intra-generation relay stages (deduplicated by episode id).

    By default only finalized rounds (``finished_rounds``) are included so in-progress or interrupted rounds do not
    corrupt aggregates; pass ``include_unfinished=True`` to include unfinished rounds as well.
    """

    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    rounds = list(view.get("rounds") or ()) if include_unfinished else finished_rounds(view)
    for round_ in rounds:
        for item in round_episodes(round_):
            ep = item.get("episode")
            if ep and ep in seen:
                continue
            if ep:
                seen.add(ep)
            found.append(item)
    return found


def evolver_sessions(view: dict[str, Any]) -> list[dict[str, Any]]:
    """Every evolver session's record, including reruns after outages, relay stages, beam branches, and bootstrap."""

    found: list[dict[str, Any]] = []
    boot_evs = view.get("bootstrap_evolvers") or []
    if boot_evs:
        found.extend(boot_evs)
    for round_ in view["rounds"]:
        found.extend(round_.get("earlier_evolvers", []))
        relay_evs = round_.get("relay_evolvers") or []
        beam_evs = round_.get("beam_evolvers") or []
        if relay_evs:
            found.extend(relay_evs)
            ev = round_.get("evolver")
            if ev and not any(item is ev or item == ev for item in relay_evs):
                found.append(ev)
        elif beam_evs:
            found.extend(beam_evs)
            ev = round_.get("evolver")
            if ev and not any(item is ev or item == ev for item in beam_evs):
                found.append(ev)
        elif round_.get("evolver"):
            found.append(round_["evolver"])
    return found


def _bucket() -> dict[str, Any]:
    return {"attempts": 0, "tokens": 0, "metered_tokens": 0, "statuses": {}, "unfinished": 0}


def spending(ledger: Ledger, views: Mapping[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """What each run of ``views`` (run id -> folded view) spent: every episode attempt it started, in its rounds
    (``episodes``) and in its holdout verification (``verification``), and every evolver session (``evolver``),
    whether or not it entered a comparison. ``unfinished`` counts attempts with no end recorded (the process
    died): their use is unknown and not in the totals. Totals are what the ledger recorded, not a provider's bill.
    """

    found: dict[str, dict[str, Any]] = {run: {"episodes": _bucket(), "verification": _bucket(),
                                               "evolver": {"sessions": 0, "tokens": 0, "metered_tokens": 0}}
                                        for run in views}
    owners: dict[str, tuple[str, str]] = {}  # episode -> (run, bucket)
    for event in ledger.evolution_episode_events(tuple(views), kinds=("episode_started", "episode_finished")):
        if event.kind == "episode_started":
            context = event.body["context"]
            run = context["evolution"]
            name = "verification" if context.get("role") == "holdout" else "episodes"
            owners[event.run_id] = (run, name)
            bucket = found[run][name]
            bucket["attempts"] += 1
            bucket["unfinished"] += 1
            continue
        if event.run_id not in owners:
            continue
        run, name = owners.pop(event.run_id)
        bucket = found[run][name]
        bucket["unfinished"] -= 1
        bucket["tokens"] += int(event.body.get("tokens") or 0)
        bucket["metered_tokens"] += int(event.body.get("metered_tokens") or 0)
        status = str(event.body.get("status") or "unknown")
        bucket["statuses"][status] = bucket["statuses"].get(status, 0) + 1
    for run, view in views.items():
        evolver = found[run]["evolver"]
        for session in evolver_sessions(view):
            evolver["sessions"] += 1
            evolver["tokens"] += int(session.get("tokens") or 0)
            evolver["metered_tokens"] += int(session.get("metered_tokens") or 0)
        parts = (found[run]["episodes"], found[run]["verification"], evolver)
        found[run]["tokens"] = sum(part["tokens"] for part in parts)
        found[run]["metered_tokens"] = sum(part["metered_tokens"] for part in parts)
    return found


def verified_gains(view: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Final minus starting version in each independent verification done: holdout, validation, final_test."""

    sealed = sorted(view["verification"]["sealed"].items(), key=lambda item: (item[0] != "validation", item[0]))
    checks = [("holdout", view["verification"]["holdout"]), *sealed]
    return {name: {**{key: decision.get(key) for key in ("delta", "interval", "reason")},
                   "complete": body.get("complete") is not False}
            for name, body in checks if body and (decision := body.get("decision"))}


def summary(
    view: dict[str, Any],
    spent: dict[str, Any] | None = None,
    *,
    include_unfinished: bool = False,
) -> dict[str, Any]:
    """A run's listing. ``episodes`` counts the agent episodes its comparisons used (``fast_evaluations`` counts
    deterministic template evaluations); with ``spent`` (``spending``), ``tokens`` is what the run spent on every
    attempt and session, ``attempts`` how many episodes it started. Without it, ``tokens`` covers those comparison
    episodes and the recorded evolver sessions only."""

    rounds = list(view.get("rounds") or ()) if include_unfinished else finished_rounds(view)
    episodes = [
        item
        for item in all_round_episodes(view, include_unfinished=include_unfinished)
        if not item.get("reused") and item.get("status") != "pruned"
    ]
    agent_episodes = [item for item in episodes if not item.get("fast_track")]
    fast_evaluations = [item for item in episodes if item.get("fast_track")]
    sessions = [*episodes, *evolver_sessions(view)]
    result = view.get("result") or {}
    timing = {
        key: result[key]
        for key in ("seconds", "wall_seconds")
        if isinstance(result.get(key), (int, float))
    }
    extra = {} if spent is None else {"tokens": spent["tokens"], "metered_tokens": spent["metered_tokens"],
                                      "attempts": spent["episodes"]["attempts"] + spent["verification"]["attempts"],
                                      "spent": spent}
    boot_steps_done = sum(1 for st in (view.get("bootstrap_steps") or ()) if st.get("finished"))
    boot_meta = (
        {
            "bootstrap_steps": boot_steps_done,
            "bootstrap_graduated": bool(view.get("bootstrap_graduated")),
        }
        if boot_steps_done or view.get("bootstrap_completed")
        else {}
    )
    v_failures = view["verification"].get("failures")
    v_last_fail = view["verification"].get("last_failure")
    summary_error = (view.get("error") or "")[:300] or None
    if summary_error is None and isinstance(v_last_fail, Mapping):
        summary_error = str(v_last_fail.get("error") or "")[:300] or None
    verify_error_type = (
        str(v_last_fail.get("error_type") or "") or None
        if isinstance(v_last_fail, Mapping)
        else None
    )
    return {
        "run_id": view["run_id"], "label": view.get("label", ""), "status": view["status"],
        "started_at": view["started_at"], "updated_at": view["updated_at"], "finished_at": view.get("finished_at"),
        "suite": view["suite"], "seed": view["seed"], "incumbent": view["incumbent"],
        "generations": view["config"]["generations"],
        "rounds_finished": len(finished_rounds(view, include_gen0=False)),
        "adoptions": len(view["adoptions"]), "episodes": len(agent_episodes),
        "fast_evaluations": len(fast_evaluations),
        "candidates": sum(len(round_.get("candidates") or ()) for round_ in rounds),
        "tokens": sum(item.get("tokens") or 0 for item in sessions),
        "metered_tokens": sum(item.get("metered_tokens") or 0 for item in sessions),
        "verified": {"holdout": view["verification"]["holdout"] is not None,
                     "sealed": sorted(view["verification"]["sealed"]),
                     # verifications done on part of their plan (``verify.sealed_plan``; a holdout verification
                     # with tasks lacking a scored episode): read with care
                     "incomplete": sorted(stage for stage, body in [("holdout", view["verification"]["holdout"]),
                                                                    *view["verification"]["sealed"].items()]
                                          if body and body.get("complete") is False),
                     "gains": verified_gains(view),
                     **({"failures": dict(v_failures)} if isinstance(v_failures, Mapping) and v_failures else {}),
                     **({"last_failure": dict(v_last_fail)} if isinstance(v_last_fail, Mapping) else {})},
        "adoption_gains": [item.get("delta") for item in view["adoptions"]],
        "ended_early": bool(view.get("ended_early")),
        "finish_reason": result.get("reason"),
        "auto_verify_on_finish": bool(view["config"].get("auto_verify_on_finish", True)),
        "parent_run_id": view.get("parent_run_id"),
        "rollover_index": int(view.get("rollover_index") or 0),
        "auto_rollover": bool(view.get("auto_rollover", view["config"].get("auto_rollover", False))),
        "rollover_session_hours": float(
            view.get("rollover_session_hours") or view["config"].get("rollover_session_hours") or 24.0
        ),
        "max_rollovers": int(
            view.get("max_rollovers")
            if view.get("max_rollovers") is not None
            else view["config"].get("max_rollovers", 8)
        ),
        "rollover_child_run_id": view.get("rollover_child_run_id"),
        "model": view["config"].get("model"),
        "evolver_model": view["config"].get("evolver_model"),
        **({"stop_reason": view.get("stop_reason")} if view.get("stop_reason") else {}),
        "error": summary_error,
        **({"verify_error_type": verify_error_type} if verify_error_type else {}),
        **boot_meta,
        **timing,
        **extra,
    }


__all__ = [
    "EVAL_SCALE_EPISODE",
    "EVAL_SCALE_TEMPLATE",
    "EVENT_KINDS",
    "SCORED_STATUSES",
    "START",
    "all_round_episodes",
    "evolver_sessions",
    "finished_rounds",
    "fold",
    "round_discovery",
    "round_episodes",
    "round_eval_scale",
    "round_research",
    "round_sessions",
    "spending",
    "summary",
]
