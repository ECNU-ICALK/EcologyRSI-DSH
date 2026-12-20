"""What one generation's evolver did, read back from its recorded session: what it looked at in its workspace,
what it asked the ecogym tools and what they answered, which steps changed candidate files, step by step.

The evolver works in ``work/`` (``evolver.run_evolver``): ``EVOLVE.md`` (the brief), ``AGENTS.md`` (its guide),
``evidence/`` (``evidence.write_evidence``; one folder per episode), ``archive/`` (earlier versions it may start
from), ``incumbent/``, ``candidates/<name>/`` and ``proposals/<name>.md``. Its transcript is sanitized
(``episodes.transcripts``), so the workspace shows as ``/workspace/work``. Which files a shell command read or
wrote is read off the command line, so that part is a best guess; the steps themselves are as recorded.

The panel's evolver page shows this; the run page shows the reads of each generation (``steps=False``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from ..episodes.transcripts import PANEL_LIMITS, cut, session_threads

ECOGYM = "mcp__ecogym__"
LAYOUT = ("evidence", "archive", "incumbent", "candidates", "proposals")
PATH = re.compile(r"(?<![\w.-])(?:/workspace/work/)?((?:EVOLVE|AGENTS)\.md\b|(?:" + "|".join(LAYOUT)
                  + r")/[A-Za-z0-9_.*?@+{}/-]*)")
REDIRECT = re.compile(r"(?<![0-9&>])>>?\s*['\"]?(?:/workspace/work/)?([A-Za-z0-9_.*?@+{}/-]+)")
TEE = re.compile(r"\btee\s+(?:-a\s+)?['\"]?(?:/workspace/work/)?([A-Za-z0-9_.*?@+{}/-]+)")
# scripts run from the shell (python3 - <<EOF): a variable bound to a path, files opened or written
ASSIGNED = re.compile(r"\b([A-Za-z_]\w*)\s*=\s*(?:Path\(\s*)?f?(['\"])(.+?)\2")
OPENED = re.compile(r"\bopen\(\s*(?:f?(['\"])(.+?)\1|([A-Za-z_]\w*))\s*,\s*['\"][wax]\+?b?['\"]")
WRITTEN = re.compile(r"(?:\bPath\(\s*(?:f?(['\"])(.+?)\1|([A-Za-z_]\w*))\s*\)|\b([A-Za-z_]\w*))"
                     r"\.write_(?:text|bytes)\(")
IN_PLACE = re.compile(r"\bsed\s+-i|\bperl\s+-p?i")
COPIES = re.compile(r"(?:^|[;&|]\s*)(?:cp|mv|rsync)\b")
FILE_TOOLS = ("edit", "write", "multi_edit")
LOOK_TOOLS = ("read", "grep", "glob", "ls")
LISTINGS = (*LAYOUT, "evidence/episodes")  # folders whose listing says nothing about what was read
RESULT_TEXT = 600


def workspace_paths(text: str) -> list[str]:
    """The paths into the evolver's workspace that a piece of text (a command, a file argument) names."""

    found = []
    for match in PATH.finditer(text):
        path = match.group(1).rstrip("./")
        if path and path not in found:
            found.append(path)
    return found


def classify(path: str) -> tuple[str, str]:
    """(kind, key) of a workspace path: ``("transcript", "ep:…")``, ``("archive", "35ad33-g1b")``, ``("evidence",
    "overview.md")``, ``("candidate", "a")``, ``("incumbent", "template/predictor.py")``…"""

    parts = path.split("/")
    head, rest = parts[0], parts[1:]
    if head in ("EVOLVE.md", "AGENTS.md"):
        return ("brief" if head == "EVOLVE.md" else "guide"), head
    if head == "evidence":
        if rest[:1] == ["episodes"] and len(rest) > 1:
            folder = rest[1]
            episode = folder.replace("-", ":", 1) if folder.startswith("ep-") else folder
            leaf = rest[2] if len(rest) > 2 else ""
            kinds = {"transcript.md": "transcript", "summary.md": "summary", "submission": "program"}
            return kinds.get(leaf, "episode"), episode
        return "evidence", "/".join(rest) or "evidence"
    if head == "archive":
        return "archive", rest[0] if rest else "archive"
    if head == "incumbent":
        return "incumbent", "/".join(rest) or "incumbent"
    if head == "candidates":
        return "candidate", rest[0] if rest else "candidates"
    if head == "proposals":
        return "proposal", (rest[0] if rest else "proposals").removesuffix(".md")
    return "other", path


def _output(path: str) -> bool:
    """A file of a candidate or a proposal (not the folders that hold them)."""

    depth = {"candidates": 3, "proposals": 2}.get(path.split("/")[0], 0)
    return bool(depth) and len(path.split("/")) >= depth


def _script_writes(command: str) -> tuple[bool, list[str]]:
    """Whether a script in the command writes files, and the paths it writes (a literal, or a variable bound to
    one: ``p=f'candidates/{name}/instructions.md' … open(p, 'w')``)."""

    bound: dict[str, list[str]] = {}
    for name, _, value in ASSIGNED.findall(command):
        bound.setdefault(name, []).append(value)
    found, targets = False, []
    for match in (*OPENED.finditer(command), *WRITTEN.finditer(command)):
        found = True
        literal, variable = match.group(2), match.group(3) or (match.group(4) if match.re is WRITTEN else None)
        targets += [literal] if literal else bound.get(variable or "", [])
    return found, [path for target in targets for path in workspace_paths(target)]


def _shell_writes(command: str) -> list[str]:
    """The candidate and proposal files a shell command may write: the targets of its redirections, ``tee`` and
    the scripts it runs; every one it names for ``sed -i`` (or a script whose targets cannot be read off); the
    last one for ``cp``/``mv``."""

    named = [path for path in workspace_paths(command) if _output(path)]
    written = [match.group(1).rstrip("./") for pattern in (REDIRECT, TEE) for match in pattern.finditer(command)]
    scripted, targets = _script_writes(command)
    written += targets
    if IN_PLACE.search(command) or (scripted and not any(_output(path) for path in targets)):
        written += named
    elif COPIES.search(command) and named:
        written.append(named[-1])  # cp/mv: the last path is the destination
    return [path for path in dict.fromkeys(written) if _output(path)]


def _compact_diagnostics(raw: Any) -> dict[str, Any] | None:
    """Compact diagnostic summary for panel timeline payloads (keeps ``by_check`` & ``error_tasks``)."""

    if not isinstance(raw, Mapping) or not raw:
        return None
    out: dict[str, Any] = {}
    if "passed" in raw:
        out["passed"] = bool(raw["passed"])
    if "max_violation_rate" in raw:
        out["max_violation_rate"] = raw["max_violation_rate"]
    elif "violation_rate" in raw:
        out["max_violation_rate"] = raw["violation_rate"]
    raw_bc = raw.get("by_check")
    if isinstance(raw_bc, Mapping) and raw_bc:
        by_check: dict[str, dict[str, Any]] = {}
        for check_name, check_val in list(raw_bc.items())[:16]:
            if not isinstance(check_val, Mapping):
                continue
            entry: dict[str, Any] = {
                key: check_val[key]
                for key in ("violations", "total", "violation_rate")
                if key in check_val
            }
            if isinstance(check_val.get("tasks"), (list, tuple)):
                entry["tasks"] = [str(task) for task in check_val["tasks"][:8]]
            if entry:
                by_check[str(check_name)] = entry
        if by_check:
            out["by_check"] = by_check
    raw_err = raw.get("error_tasks")
    if isinstance(raw_err, Mapping) and raw_err:
        out["error_tasks"] = {str(key): cut(str(val), 120) for key, val in list(raw_err.items())[:8]}
    return out or None


def _compact_model_tool_errors(source: Mapping[str, Any] | None) -> dict[str, Any]:
    """Preserve non-zero ``model_tool_error*`` RPC failure telemetry in compact timeline entries."""

    if not isinstance(source, Mapping):
        return {}
    out: dict[str, Any] = {}
    raw_count = source.get("model_tool_error_count")
    if isinstance(raw_count, int) and not isinstance(raw_count, bool) and raw_count > 0:
        out["model_tool_error_count"] = raw_count
    raw_errors = source.get("model_tool_errors")
    if isinstance(raw_errors, (list, tuple)):
        errs = [cut(str(item), 240) for item in raw_errors[:5] if str(item).strip()]
        if errs:
            out["model_tool_errors"] = errs
    raw_last = source.get("last_model_tool_error")
    if isinstance(raw_last, str) and raw_last.strip():
        out["last_model_tool_error"] = cut(raw_last.strip(), 240)
    if out and "model_tool_error_count" not in out:
        out["model_tool_error_count"] = len(out.get("model_tool_errors") or ()) or 1
    return out


def _condensed(tool: str, data: dict[str, Any] | None, text: str) -> dict[str, Any]:
    """What an ecogym tool answered, without what the panel shows elsewhere (full diffs, proposals)."""

    if data is None:  # a tool error is plain text
        return {"error": cut(text, RESULT_TEXT)} if text.strip() else {}
    if tool == "check_candidate":
        smoke_in = data.get("smoke")
        smoke_out: dict[str, Any] | None = None
        if isinstance(smoke_in, Mapping) and smoke_in:
            smoke_out = {
                key: smoke_in.get(key)
                for key in ("status", "score", "incumbent_score", "coverage", "tasks")
                if key in smoke_in
            }
            if (diag := _compact_diagnostics(smoke_in.get("diagnostics"))) is not None:
                smoke_out["diagnostics"] = diag
            smoke_out.update(_compact_model_tool_errors(smoke_in))
            if isinstance(smoke_in.get("diagnostic_warning"), str) and smoke_in["diagnostic_warning"].strip():
                smoke_out["diagnostic_warning"] = cut(smoke_in["diagnostic_warning"].strip(), RESULT_TEXT)
        out: dict[str, Any] = {
            "name": data.get("name"), "ok": data.get("ok"), "status": data.get("status"),
            "digest": data.get("digest"), "summary": data.get("summary"), "base": data.get("base"),
            "problems": data.get("problems") or [], "warnings": data.get("warnings") or [],
            "changes": [{key: item.get(key) for key in ("path", "status", "added", "removed")}
                        for item in data.get("changes") or [] if isinstance(item, dict)],
            "smoke": smoke_out,
        }
        if (top_diag := _compact_diagnostics(data.get("diagnostics"))) is not None:
            out["diagnostics"] = top_diag
        out.update(_compact_model_tool_errors(data))
        if isinstance(data.get("diagnostic_warning"), str) and data["diagnostic_warning"].strip():
            out["diagnostic_warning"] = cut(data["diagnostic_warning"].strip(), RESULT_TEXT)
        return out
    if tool == "reset_candidate":
        return {key: data.get(key) for key in ("name", "base", "digest", "summary")}
    if tool == "screen_templates":  # the per-task scores stay in the transcript
        variants_out: list[dict[str, Any]] = []
        for item in data.get("variants") or []:
            if not isinstance(item, dict):
                continue
            entry: dict[str, Any] = {
                key: item.get(key)
                for key in ("name", "status", "mean", "gain", "better", "worse", "worst", "problem")
                if item.get(key) is not None
            }
            if (diag := _compact_diagnostics(item.get("diagnostics"))) is not None:
                entry["diagnostics"] = diag
            entry.update(_compact_model_tool_errors(item))
            if isinstance(item.get("diagnostic_warning"), str) and item["diagnostic_warning"].strip():
                entry["diagnostic_warning"] = cut(item["diagnostic_warning"].strip(), RESULT_TEXT)
            variants_out.append(entry)
        return {
            "incumbent_mean": data.get("incumbent_mean"),
            "left": data.get("left"),
            "seconds": data.get("seconds"),
            "variants": variants_out,
        }
    if tool == "task_info":
        return {key: data.get(key) for key in ("minutes_left", "tokens_used", "tokens_left", "candidates")}
    return {key: (cut(value, RESULT_TEXT) if isinstance(value, str) else value) for key, value in data.items()}


def summarize(threads: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """``reads``: every workspace item the session looked at, in the order it first did, with the steps that did
    (``[thread, step]``); ``timeline``: its ecogym tool calls and the steps that changed candidate files, in order.

    Call steps need their ``arguments`` (``session_threads(..., arguments=True)``)."""

    reads: dict[tuple[str, str], dict[str, Any]] = {}
    timeline: list[dict[str, Any]] = []

    def wrote(where: list[int], tool: str, paths: list[str], *, certain: bool, description: str = "") -> None:
        last = timeline[-1] if timeline else {}
        if (last.get("kind") == "write" and last["where"] == where and last["tool"] == tool
                and last["paths"] == paths):
            last["count"] += 1  # five edits of one file in one step read as one line
            return
        timeline.append({"where": where, "kind": "write", "tool": tool, "paths": paths, "certain": certain,
                         "count": 1, **({"description": description} if description else {})})

    for index, thread in enumerate(threads):
        results = {item["id"]: item for item in thread["steps"] if item["kind"] == "result"}
        for item in thread["steps"]:
            if item["kind"] != "call":
                continue
            where = [index, item["step"]]
            name, arguments = item["name"], item.get("arguments") or {}
            result = results.get(item["id"]) or {}
            looked: list[str] = []
            if name.startswith(ECOGYM):
                tool = name.removeprefix(ECOGYM)
                timeline.append({"where": where, "kind": "tool", "tool": tool,
                                 "arguments": {key: (cut(value, RESULT_TEXT) if isinstance(value, str) else value)
                                               for key, value in arguments.items()},
                                 "result": _condensed(tool, result.get("data"), result.get("text", ""))})
            elif name in FILE_TOOLS:
                paths = workspace_paths(str(arguments.get("file_path") or arguments.get("path") or ""))
                if paths:
                    wrote(where, name, paths, certain=True)
            elif name == "bash":
                command = str(arguments.get("command") or "")
                written = _shell_writes(command)
                if written:
                    wrote(where, name, written, certain=False,
                          description=str(arguments.get("description") or "")[:200])
                looked = [path for path in workspace_paths(command) if path not in written]
            elif name in LOOK_TOOLS:
                looked = [path for value in arguments.values() if isinstance(value, str)
                          for path in workspace_paths(value)]
            for path in looked:
                if path in LISTINGS:
                    continue
                kind, key = classify(path)
                entry = reads.setdefault((kind, key), {"kind": kind, "key": key, "paths": [], "steps": []})
                if path not in entry["paths"]:
                    entry["paths"].append(path)
                if where not in entry["steps"]:
                    entry["steps"].append(where)
    return {"reads": list(reads.values()), "timeline": timeline}


SESSION_FIELDS = ("status", "model", "seconds", "tokens", "metered_tokens", "llm_calls", "answered_calls",
                  "failed_calls", "continuations", "error", "upstream_error", "stalled", "stalled_seconds",
                  "activity", "rerun")
_BOOTSTRAP_TOKEN_RE = re.compile(
    r"^(?:(?:bootstrap|boot)(?:[_-]?(\d+))?|b[_-]?(\d+))$",
    re.IGNORECASE,
)


def _parse_bootstrap_token(raw: str) -> tuple[bool, int | None]:
    match = _BOOTSTRAP_TOKEN_RE.match(raw)
    if match is None:
        return False, None
    digits = match.group(1) or match.group(2)
    if digits is None:
        return True, None
    step_num = int(digits)
    if step_num < 1:
        raise ValueError("bootstrap step must be a positive whole number")
    return True, step_num


def parse_evolver_selector(
    generation: int | str,
    *,
    stage: int | str | None = None,
    bootstrap: bool = False,
) -> tuple[int, int | None, bool]:
    """Normalize ``(generation, stage, bootstrap)`` into ``(generation_num, stage_num, want_bootstrap)``.

    Accepts whole-number ``generation``/``stage`` as well as explicit bootstrap tokens
    (``bootstrap``, ``bootstrap_1``, ``bootstrap-2``, ``boot``, ``boot_1``, ``b1``, etc.)
    on either ``generation`` or ``stage`` so bootstrap transcripts stay addressable after Gen 1 starts.
    """

    gen_boot = False
    gen_boot_step: int | None = None
    if isinstance(generation, int) and not isinstance(generation, bool):
        if generation < 0:
            raise ValueError("generation must be a whole number")
        gen_num = generation
    elif isinstance(generation, str):
        g_str = generation.strip()
        if g_str.isascii() and g_str.isdigit():
            gen_num = int(g_str)
        else:
            gen_boot, gen_boot_step = _parse_bootstrap_token(g_str)
            if not gen_boot:
                raise ValueError("generation must be a whole number or bootstrap selector")
            gen_num = 1
    else:
        raise ValueError("generation must be a whole number or bootstrap selector")

    stage_boot = False
    stage_num: int | None = None
    if stage is None or stage == "":
        pass
    elif isinstance(stage, int) and not isinstance(stage, bool):
        if stage < 0:
            raise ValueError("stage must be a whole number")
        stage_num = stage
    elif isinstance(stage, str):
        s_str = stage.strip()
        if s_str.isascii() and s_str.isdigit():
            stage_num = int(s_str)
        else:
            stage_boot, stage_num = _parse_bootstrap_token(s_str)
            if not stage_boot:
                raise ValueError("stage must be a whole number or bootstrap selector")
    else:
        raise ValueError("stage must be a whole number or bootstrap selector")

    if gen_boot_step is not None and stage_num is not None and gen_boot_step != stage_num:
        raise ValueError("conflicting bootstrap step in generation and stage")
    eff_stage = stage_num if stage_num is not None else gen_boot_step
    return gen_num, eff_stage, bool(bootstrap or gen_boot or stage_boot)


def _bootstrap_evolver_session(
    view: dict[str, Any],
    generation: int,
    *,
    steps: bool = True,
    stage: int | None = None,
    branch: int | None = None,
) -> dict[str, Any] | None:
    """Resolve cold-start bootstrap evolver session(s) for ``generation`` (typically Gen 1 graduation)."""

    if generation <= 0:
        return None
    boot_steps = sorted(
        (
            st
            for st in (view.get("bootstrap_steps") or ())
            if isinstance(st, Mapping)
            and isinstance(st.get("evolver"), Mapping)
            and int((st["evolver"]).get("generation", 1)) == generation
        ),
        key=lambda st: int(st.get("step", 0)),
    )
    boot_evs = [
        ev
        for ev in (view.get("bootstrap_evolvers") or ())
        if isinstance(ev, Mapping) and int(ev.get("generation", 1)) == generation
    ]
    if not boot_steps and not boot_evs:
        return None
    if branch is not None and branch != 1:
        return None

    selected_step: Mapping[str, Any] | None = None
    evolver: Mapping[str, Any] | None = None
    if stage is not None:
        if boot_steps:
            selected_step = next((st for st in boot_steps if int(st.get("step", -1)) == stage), None)
            if selected_step is None:
                return None
            evolver = selected_step["evolver"]
        else:
            evolver = next((ev for ev in boot_evs if int(ev.get("bootstrap_step", -1)) == stage), None)
            if evolver is None:
                return None
    elif boot_steps:
        selected_step = next(
            (st for st in reversed(boot_steps) if (st["evolver"].get("trajectory") or {}).get("dir")),
            boot_steps[-1],
        )
        evolver = selected_step["evolver"]
    else:
        evolver = next(
            (ev for ev in reversed(boot_evs) if (ev.get("trajectory") or {}).get("dir")),
            boot_evs[-1],
        )

    assert evolver is not None
    gen_rounds = [r for r in (view.get("rounds") or ()) if int(r.get("generation", -1)) == generation]
    round_ = gen_rounds[-1] if gen_rounds else None
    boot_round = (
        round_
        if round_ is not None
        and bool(
            round_.get("bootstrap_graduation")
            or (round_.get("plan") or {}).get("bootstrap_graduation")
            or (view.get("bootstrap_graduated") and not round_.get("evolver"))
        )
        else None
    )
    directory = str((evolver.get("trajectory") or {}).get("dir") or "")
    found = session_threads(Path(directory) / "llm_calls.jsonl.gz", (), PANEL_LIMITS, arguments=True) \
        if directory else []
    summary = summarize(found)
    for thread in found:
        for item in thread["steps"]:
            item.pop("arguments", None)

    if stage is not None and selected_step is not None:
        raw_cands = selected_step.get("candidates") or ()
        candidates = [
            {
                **{
                    key: cand.get(key)
                    for key in ("name", "label", "status", "digest", "summary", "det_score", "hard_gates_passed")
                    if key in cand
                },
            }
            for cand in raw_cands
            if isinstance(cand, Mapping)
        ]
    elif boot_round is not None and boot_round.get("candidates"):
        candidates = [
            {
                **{key: cand.get(key) for key in ("name", "status", "digest", "summary", "base")},
                **{
                    key: cand[key]
                    for key in ("beam_branch", "beam_parent", "beam_parent_label", "hypothesis")
                    if key in cand
                },
            }
            for cand in boot_round["candidates"]
        ]
    elif selected_step is not None:
        candidates = [
            {
                **{
                    key: cand.get(key)
                    for key in ("name", "label", "status", "digest", "summary", "det_score", "hard_gates_passed")
                    if key in cand
                },
            }
            for cand in (selected_step.get("candidates") or ())
            if isinstance(cand, Mapping)
        ]
    else:
        candidates = []

    step_num = (
        int(selected_step["step"])
        if selected_step is not None and selected_step.get("step") is not None
        else (int(evolver["bootstrap_step"]) if evolver.get("bootstrap_step") is not None else 1)
    )
    incumbent = (
        selected_step.get("incumbent")
        if selected_step is not None and selected_step.get("incumbent")
        else (
            boot_round["incumbent"]
            if boot_round is not None and boot_round.get("incumbent")
            else (
                round_["incumbent"]
                if round_ is not None and round_.get("incumbent")
                else view.get("incumbent") or (view.get("seed") or {}).get("digest")
            )
        )
    )
    started_at = (
        selected_step.get("started_at")
        if selected_step is not None and selected_step.get("started_at")
        else (boot_round.get("started_at") if boot_round is not None else view.get("started_at"))
    )
    if stage is not None and selected_step is not None:
        if "notes" in selected_step and selected_step.get("notes") is not None:
            notes = list(selected_step.get("notes") or ())
        else:
            notes = list(boot_round.get("notes") or ()) if boot_round is not None else []
    elif boot_round is not None and boot_round.get("notes"):
        notes = list(boot_round.get("notes") or ())
    elif selected_step is not None:
        notes = list(selected_step.get("notes") or ())
    else:
        notes = []
    result: dict[str, Any] = {
        "run_id": view["run_id"],
        "generation": generation,
        "incumbent": incumbent,
        "started_at": started_at,
        "session": {key: evolver.get(key) for key in SESSION_FIELDS},
        "final_text": evolver.get("final_text") or "",
        "notes": notes,
        "candidates": candidates,
        "turns": len({(index, item["step"]) for index, thread in enumerate(found) for item in thread["steps"]
                      if "step" in item}),
        "recorded": bool(found),
        "bootstrap": True,
        "bootstrap_step": step_num,
        **summary,
    }
    if boot_steps:
        result["bootstrap_steps"] = [
            {
                "step": st.get("step"),
                "max_steps": st.get("max_steps"),
                "best_score": st.get("best_score"),
                "step_gain": st.get("step_gain"),
                "graduated": bool(st.get("graduated")),
                "exit_reason": st.get("exit_reason"),
                "status": (st.get("evolver") or {}).get("status"),
                "model": (st.get("evolver") or {}).get("model"),
                "seconds": (st.get("evolver") or {}).get("seconds"),
                "tokens": (st.get("evolver") or {}).get("tokens"),
            }
            for st in boot_steps
        ]
    if steps:
        result["threads"] = found
    return result


def evolver_session(
    view: dict[str, Any],
    generation: int | str,
    *,
    steps: bool = True,
    stage: int | str | None = None,
    branch: int | None = None,
    bootstrap: bool = False,
) -> dict[str, Any] | None:
    """The evolver session of ``generation`` in the run ``view`` (``evolution.fold``): the round's facts, the
    ``summarize`` of its session and, with ``steps``, its threads (``episodes.transcripts``). Surfaces cold-start
    bootstrap evolver sessions for bootstrap-graduated generations (e.g. Gen 1) or whenever explicitly requested
    via ``bootstrap=True`` or a bootstrap selector (``stage="bootstrap"`` / ``"bootstrap_1"`` / ``"b1"``, or
    ``generation="bootstrap"`` / ``"b1"``) even after Gen 1..N have their own rounds. None when the generation
    had no evolver session (generation 0, or a round that ended before one finished)."""

    try:
        gen_num, stage_num, want_bootstrap = parse_evolver_selector(
            generation, stage=stage, bootstrap=bootstrap,
        )
    except ValueError:
        return None
    if want_bootstrap:
        return _bootstrap_evolver_session(view, gen_num, steps=steps, stage=stage_num, branch=branch)
    rounds = [round_ for round_ in view["rounds"] if round_["generation"] == gen_num and round_.get("evolver")]
    if not rounds:
        return _bootstrap_evolver_session(view, gen_num, steps=steps, stage=stage_num, branch=branch)
    round_ = rounds[-1]  # a round interrupted and run again: the last attempt
    container: dict[str, Any] = round_
    stage_entry: dict[str, Any] | None = None
    if stage_num is not None:
        stage_entry = next((item for item in round_.get("relay_stages") or ()
                            if item.get("stage") == stage_num and item.get("evolver")), None)
        if stage_entry is None:
            return None
        container = stage_entry
    elif not round_.get("beam_evolvers"):
        relay_with_evolver = [
            item for item in round_.get("relay_stages") or ()
            if item.get("evolver")
        ]
        if relay_with_evolver:
            ev_stage = (round_.get("evolver") or {}).get("relay_stage")
            matched_stage = (
                next((item for item in relay_with_evolver if item.get("stage") == ev_stage), None)
                if ev_stage is not None
                else None
            )
            latest_stage = matched_stage if matched_stage is not None else max(
                relay_with_evolver, key=lambda item: int(item.get("stage") or 0)
            )
            if latest_stage.get("beam_evolvers"):
                container = latest_stage
    beam_list = list(container.get("beam_evolvers") or ())
    if branch is not None:
        if beam_list:
            matched = next((item for item in beam_list if item.get("beam_branch") == branch), None)
            if matched is None:
                return None
            evolver = matched
        elif (
            container["evolver"].get("beam_branch") == branch
            or (branch == 1 and container["evolver"].get("beam_branch") is None)
        ):
            evolver = container["evolver"]
        else:
            return None
    else:
        evolver = container["evolver"]
        if not (evolver.get("trajectory") or {}).get("dir") and beam_list:
            recorded_beam = next(
                (item for item in reversed(beam_list) if (item.get("trajectory") or {}).get("dir")),
                None,
            )
            if recorded_beam is not None:
                evolver = recorded_beam
    directory = str((evolver.get("trajectory") or {}).get("dir") or "")
    found = session_threads(Path(directory) / "llm_calls.jsonl.gz", (), PANEL_LIMITS, arguments=True) \
        if directory else []
    summary = summarize(found)
    for thread in found:
        for item in thread["steps"]:
            item.pop("arguments", None)  # its text holds the same, written out
    if stage_entry is not None:
        raw_candidates = stage_entry.get("candidates") or ()
        candidates = [{**{key: candidate.get(key) for key in ("name", "label", "digest", "summary", "base",
                                                              "beam_branch", "beam_parent", "beam_parent_label",
                                                              "hypothesis")
                          if key in candidate},
                       "status": "carried" if candidate.get("carried_leader") else candidate.get("status", "proposed")}
                      for candidate in raw_candidates]
    else:
        candidates = [{**{key: candidate.get(key) for key in ("name", "status", "digest", "summary", "base")},
                       **({key: candidate[key]
                           for key in ("beam_branch", "beam_parent", "beam_parent_label", "hypothesis")
                           if key in candidate})}
                      for candidate in round_["candidates"]]
    result: dict[str, Any] = {
        "run_id": view["run_id"], "generation": gen_num, "incumbent": round_["incumbent"],
        "started_at": round_["started_at"], "session": {key: evolver.get(key) for key in SESSION_FIELDS},
        "final_text": evolver.get("final_text") or "", "notes": round_["notes"],
        "candidates": candidates,
        "turns": len({(index, item["step"]) for index, thread in enumerate(found) for item in thread["steps"]
                      if "step" in item}),
        "recorded": bool(found), **summary,
    }
    if evolver.get("beam_branch") is not None:
        result["beam_branch"] = evolver.get("beam_branch")
    if evolver.get("beam_parent"):
        result["beam_parent"] = evolver.get("beam_parent")
    if beam_list:
        result["beam_branches"] = [
            {
                "branch": item.get("beam_branch"),
                "parent": item.get("beam_parent"),
                "status": item.get("status"),
                "model": item.get("model"),
                "seconds": item.get("seconds"),
                "tokens": item.get("tokens"),
            }
            for item in beam_list
        ]
    if stage_entry is not None:
        result["stage"] = stage_num
        result["total_stages"] = stage_entry.get("total_stages")
        result["stage_tasks"] = stage_entry.get("tasks") or []
    if steps:
        result["threads"] = found
    return result


__all__ = ["classify", "evolver_session", "parse_evolver_selector", "summarize", "workspace_paths"]
