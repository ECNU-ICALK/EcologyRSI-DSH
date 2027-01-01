"""ecogym command line.

DeepSeek Harness plugin (the user interface):

    ecogym dsh install [--profile web]          DSH starts ecogym and shows a 生态进化 panel
    ecogym dsh status | uninstall               what is installed where; remove it again

Agent harnesses (inner and outer loop):

    ecogym setup [--with-models]                agent runtime (and optional model-tool runtime)
    ecogym suites                               task suites: training and holdout tasks
    ecogym models                               model routes: DeepSeek and the providers in DSH's settings
    ecogym episode run TASK [--harness H]       one sandboxed agent episode, judged on the hidden stage
    ecogym episode list | show EP               recorded episodes
    ecogym evolve run --suite S                 evolve a harness on the suite's training tasks
    ecogym evolve run --resume EVO              continue an interrupted evolution run
    ecogym evolve list | show EVO               evolution runs: rounds, candidates, decisions
    ecogym evolve verify EVO --holdout          one-time check on the holdout tasks
    ecogym evolve verify EVO --sealed validation   one-time check on a sealed period
    ecogym harness show H | diff A B            inspect harness versions
    ecogym harness bundle H -o FILE | import FILE  export/import a harness with its model artifacts
    ecogym export --out DIR                     SFT threads, preference pairs, notes, episode index
    ecogym expert list | answer Q TEXT | note SCOPE TEXT   expert participation

Method arena (parameter-level baselines):

    ecogym list                                 datasets, tasks (with presets), solvers
    ecogym describe TASK                        partitions, origins, baselines
    ecogym evaluate TASK --preset expert        score a method on a development stage
    ecogym run TASK --preset expert             arena run (sweep, random or LLM proposer)
    ecogym runs | show RUN | replay RUN         inspect and re-execute runs
    ecogym seal RUN --stage validation          sealed evaluation of a run's final method
    ecogym report RUN --out run.html            static HTML report
    ecogym verify                               check the ledger hash chain

Everything goes to one ledger, ``$ECOGYM_HOME/ledger.sqlite3`` (``~/.ecogym``
by default) unless ``--ledger`` names another file.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import agents as _agents  # noqa: F401  (registers the llm proposer)
from .arena import Arena, RunConfig, fold, make_proposer, replay, seal
from .arena.proposers import PROPOSERS
from .data.catalog import data_root, dataset_specs
from .domains import load_domains
from .evaluation.gates import objective_interval
from .evaluation.harness import Bench
from .kernel.canonical import finite_float, is_finite, jsonable
from .kernel.ledger import Ledger
from .report import render_run
from .solvers.base import Genome, solver_specs
from .task.spec import task_spec, task_specs


def default_ledger() -> Path:
    home = Path(os.environ.get("ECOGYM_HOME") or Path.home() / ".ecogym").expanduser()
    return home / "ledger.sqlite3"


def _print_json(value: Any) -> None:
    print(json.dumps(jsonable(value), indent=2, ensure_ascii=False))


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    text = [[str(item) for item in row] for row in rows]
    widths = [max(len(str(header)), *(len(row[index]) for row in text)) for index, header in enumerate(headers)]
    line = "  ".join(str(header).ljust(width) for header, width in zip(headers, widths, strict=True))
    body = ["  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)) for row in text]
    return "\n".join([line, "  ".join("-" * width for width in widths), *body])


def _genome(bench: Bench, args: argparse.Namespace) -> Genome:
    if getattr(args, "genome", None):
        path = Path(args.genome)
        body = tomllib.loads(path.read_text()) if path.suffix == ".toml" else json.loads(path.read_text())
        return bench.genome(body)
    return bench.preset(args.preset)


def _cells(cells: Sequence[dict[str, Any]]) -> str:
    return _table(
        ["cell", "n", "baseline RMSE", "RMSE", "skill", "bias", "clipped"],
        [[c["cell"], c["n"], f"{c['baseline_rmse']:.4f}", f"{c['rmse']:.4f}", f"{c['skill']:+.4f}",
          f"{c['bias']:+.4f}", c["clipped"]] for c in cells],
    )


def cmd_list(args: argparse.Namespace) -> int:
    datasets = [{"id": d.id, "title": d.title, "step": d.step, "path": d.path} for d in dataset_specs()]
    tasks = [
        {"id": t.id, "dataset": t.dataset, "cells": len(t.cells), "presets": sorted(t.presets)} for t in task_specs()
    ]
    solvers = [s.describe() for s in solver_specs()]
    if args.json:
        _print_json({"data_root": str(data_root()), "datasets": datasets, "tasks": tasks, "solvers": solvers})
        return 0
    print(f"data root: {data_root()}\n")
    print(_table(["dataset", "step", "title"], [[d["id"], d["step"], d["title"]] for d in datasets]), "\n")
    print(_table(["task", "dataset", "cells", "presets"],
                 [[t["id"], t["dataset"], t["cells"], ", ".join(t["presets"])] for t in tasks]), "\n")
    print(_table(["solver", "title", "parameters"],
                 [[s["ref"], s["title"], ", ".join(s["params"])] for s in solvers]))
    return 0


def cmd_describe(args: argparse.Namespace) -> int:
    bench = Bench.open(args.task)
    stages = {}
    for stage, by_episode in bench.partitions.summary().items():
        sealed = stage in ("validation", "final_test")
        stages[stage] = {"episodes": by_episode, "eligible_origins": None if sealed else bench.stage(stage).size}
    body = {"task": bench.task.id, "bench": bench.identity, "stages": stages,
            "baselines": bench.baselines.kinds, "scales": bench.scales}
    if args.json:
        _print_json(body)
        return 0
    print(f"{bench.task.title}\nbench {bench.digest[:16]}\n")
    rows = []
    for stage, item in stages.items():
        for episode, part in item["episodes"].items():
            rows.append([stage, episode, part["start"], part["end"], part["rows"],
                         "sealed" if item["eligible_origins"] is None else item["eligible_origins"]])
    print(_table(["stage", "episode", "start", "end", "rows", "eligible origins"], rows), "\n")
    print(_table(["cell", "baseline"], list(bench.baselines.kinds.items())))
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    bench = Bench.open(args.task)
    genome = _genome(bench, args)
    evaluation = bench.evaluate(genome, args.stage)
    low, high = objective_interval(evaluation, None, bench.task.gates, {"evaluate": genome.digest})
    body = {"genome": genome.to_dict(), "digest": genome.digest, "stage": args.stage, "origins": evaluation.stage.size,
            "score": evaluation.score(), "interval": [low, high], "cells": evaluation.cells()}
    if args.json:
        _print_json(body)
        return 0
    print(f"{genome.solver}  {genome.digest[:12]}  on {args.stage} ({evaluation.stage.size} origins)\n")
    print(_cells(body["cells"]))
    print(f"\noverall skill {body['score']:+.4f}  95% day-block interval [{low:+.4f}, {high:+.4f}]")
    return 0


def _options(pairs: Sequence[str]) -> dict[str, Any]:
    """``key=value`` pairs; values are parsed as JSON when they can be (numbers, lists, true)."""

    options: dict[str, Any] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise ValueError(f"--option needs key=value, got {pair!r}")
        try:
            options[key] = json.loads(value)
        except json.JSONDecodeError:
            options[key] = value
    return options


def cmd_run(args: argparse.Namespace) -> int:
    bench = Bench.open(args.task)
    seed = _genome(bench, args)
    config = RunConfig(generations=args.generations, candidates=args.candidates, seed=args.seed,
                       max_step=args.max_step, max_changes=args.max_changes)
    with Ledger(args.ledger) as ledger:
        arena = Arena(bench, ledger, config, make_proposer(args.proposer, _options(args.option)))
        result = arena.run(seed, label=args.label)
        view = fold(ledger.events(result["run_id"]))
    if args.json:
        _print_json(result)
        return 0
    print(f"{result['run_id']}  ({result['seconds']} s, ledger {args.ledger})")
    for generation in view["generations"]:
        comparison = generation["comparison"]
        outcome = comparison["decision"]["reason"] if comparison else "no finalist"
        delta = f"{comparison['decision']['delta']:+.4f}" if comparison else ""
        print(f"  generation {generation['generation']}: {len(generation['proposed'])} candidates, "
              f"{len(generation['rejected'])} rejected -> {outcome} {delta}")
    print(f"seed {result['seed_score']:+.4f} -> final {result['incumbent_score']:+.4f} "
          f"({result['promotions']} promotions); final method {result['incumbent_digest'][:12]}")
    return 0


def _run_view(ledger: Ledger, run_id: str) -> dict[str, Any]:
    matches = [run for run in ledger.runs(first="run_started")
               if run == run_id or run.startswith(run_id) or run == f"run:{run_id}"]
    if len(matches) != 1:
        raise SystemExit(f"run {run_id!r} matches {len(matches)} runs in {ledger.path}")
    return fold(ledger.events(matches[0]))


def _fmt_score(value: Any) -> str:
    score = finite_float(value)
    return f"{score:+.4f}" if score is not None else "–"


def cmd_runs(args: argparse.Namespace) -> int:
    with Ledger(args.ledger) as ledger:
        runs = [fold(ledger.events(run_id)) for run_id in ledger.runs(first="run_started")]
    if args.json:
        _print_json(runs)
        return 0
    rows = []
    for run in runs:
        result = run.get("result") or {}
        score = (
            f"{_fmt_score(result.get('seed_score'))} -> {_fmt_score(result.get('incumbent_score'))}"
            if result else ""
        )
        rows.append([run["run_id"], run["started_at"][:19], run["task_id"], run["proposer"]["name"], run["status"],
                     score, len(run["sealed"])])
    print(_table(["run", "started", "task", "proposer", "status", "score", "sealed"], rows) if rows else "no runs")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    with Ledger(args.ledger) as ledger:
        _print_json(_run_view(ledger, args.run))
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    with Ledger(args.ledger) as ledger:
        run = _run_view(ledger, args.run)
        result = replay(ledger, run["run_id"], Bench.open(run["task_id"]))
    _print_json(result)
    return 0 if result["identical"] else 1


def cmd_seal(args: argparse.Namespace) -> int:
    with Ledger(args.ledger) as ledger:
        run = _run_view(ledger, args.run)
        if run["status"] != "finished":
            raise SystemExit(f"{run['run_id']} has not finished")
        bench = Bench.open(run["task_id"])
        genome = bench.genome(run["result"]["incumbent"])
        report = seal(bench, ledger, genome, args.stage, run_id=run["run_id"], label=args.label)
    if args.json:
        _print_json(report)
        return 0
    low, high = report["interval"]
    print(f"{args.stage}: {genome.digest[:12]} on {report['origins']} origins\n")
    print(_cells(report["cells"]))
    print(f"\noverall skill {report['score']:+.4f}  95% day-block interval [{low:+.4f}, {high:+.4f}]")
    print(f"methods evaluated on this {args.stage} so far: {report['methods_exposed_on_stage']}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    with Ledger(args.ledger) as ledger:
        run = _run_view(ledger, args.run)
    page = render_run(run, Bench.open(run["task_id"]))
    out = Path(args.out or f"{run['run_id'].replace(':', '-')}.html")
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """The JSON API; the DSH plugin starts it with ``--port 0 --exit-with-stdin`` and reads the port back."""

    import signal
    import threading

    from .service import Service, make_server

    service = Service(args.ledger, token=args.token or os.environ.get("ECOGYM_SERVICE_TOKEN") or None)
    server = make_server(service, args.host, args.port)
    print(f"ecogym serving http://{args.host}:{server.server_address[1]}/  (ledger {args.ledger}; Ctrl-C to stop)",
          flush=True)
    stopping = threading.Event()  # the first signal or end of stdin starts the shutdown; later ones wait for it

    def interrupt(*_: Any) -> None:
        if not stopping.is_set():
            stopping.set()
            raise KeyboardInterrupt

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):  # Ctrl-C twice or a closed terminal included
        signal.signal(signum, interrupt)
    if args.exit_with_stdin:  # the parent holds the pipe open; EOF means it is gone
        def watch() -> None:
            try:  # the raw descriptor: a thread blocked in a buffered read would hold its lock at exit
                while os.read(sys.stdin.fileno(), 4096):
                    pass
            except (OSError, ValueError):
                pass
            if not stopping.is_set():
                stopping.set()
                server.shutdown()

        threading.Thread(target=watch, name="stdin watch", daemon=True).start()
    threading.Thread(target=service.warm, name="warm up", daemon=True).start()
    if not args.no_auto_resume:
        threading.Thread(target=service.auto_resume, name="auto resume", daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stopping.set()
        server.server_close()
        if not service.close():  # a step outlived the deadline; close() recorded its run as stopped
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)  # do not wait for it: the interpreter would join the episode workers first
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from .kernel.ledger import LedgerError

    with Ledger(args.ledger) as ledger:
        try:
            count = ledger.verify()
        except LedgerError as error:
            if args.json:
                _print_json({"ok": False, "ledger": str(args.ledger), "error": str(error)})
            else:
                print(f"{args.ledger}: {error}", file=sys.stderr)
            return 1
    if args.json:
        _print_json({"ok": True, "events": count, "ledger": str(args.ledger)})
        return 0
    print(f"{count} events verified in {args.ledger}")
    return 0


RUNTIME_PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "statsmodels")


def cmd_setup(args: argparse.Namespace) -> int:
    """Create the agent runtime: a Python venv with the scientific stack, outside any project."""

    import shutil
    import subprocess

    from .episodes.sandbox import runtime_python

    python = runtime_python()
    venv = python.parent.parent
    rebuilt = False
    if python.exists() and not args.force:
        if not args.json:
            print(f"agent runtime already at {venv} (use --force to rebuild)")
    else:
        uv = shutil.which("uv")
        if uv:
            subprocess.run([uv, "venv", "-q", "--python", "3.12", str(venv), *(["--clear"] if args.force else [])],
                           check=True)
            subprocess.run([uv, "pip", "install", "-q", "--python", str(python), *RUNTIME_PACKAGES], check=True)
        else:
            subprocess.run([sys.executable, "-m", "venv", *(["--clear"] if args.force else []), str(venv)], check=True)
            subprocess.run([str(python), "-m", "pip", "install", "-q", *RUNTIME_PACKAGES], check=True)
        rebuilt = True
        if not args.json:
            print(f"agent runtime ready at {venv}")
    dsh = shutil.which("dsh")
    if not args.json:
        print(f"dsh: {dsh or 'not found (install DeepSeek Harness, or set ECOGYM_DSH_BIN)'}")
    model_result: dict[str, Any] | None = None
    if getattr(args, "with_models", False) or getattr(args, "prefetch_weights", False):
        from .episodes.models import setup_model_runtime

        model_result = setup_model_runtime(
            profile=args.profile,
            prefetch_weights=bool(args.prefetch_weights),
            force=bool(args.force),
        )
        if not args.json:
            print(f"model runtime ready at {model_result['venv']} (profile {model_result['profile']})")
            if model_result.get("optional_installed"):
                print(f"  optional packages installed: {', '.join(model_result['optional_installed'])}")
            for pkg, err in (model_result.get("optional_errors") or {}).items():
                print(f"  optional package skipped ({pkg}): {err}", file=sys.stderr)
            if model_result.get("prefetched"):
                print(f"  prefetched weights: {', '.join(model_result['prefetched'])}")
            for repo, err in (model_result.get("prefetch_errors") or {}).items():
                print(f"  prefetch warning ({repo}): {err}", file=sys.stderr)
    if args.json:
        _print_json({
            "agent_runtime": str(venv),
            "agent_python": str(python),
            "rebuilt": rebuilt,
            "dsh": dsh,
            **({"model_runtime": model_result} if model_result is not None else {}),
        })
    return 0


def cmd_dsh_install(args: argparse.Namespace) -> int:
    from .web import install, status

    env = {}
    for item in args.env:
        key, sep, value = item.partition("=")
        if not sep or not key.isidentifier():
            raise ValueError(f"--env takes KEY=VALUE, not {item!r}")
        env[key] = value
    try:
        result = install(profile=args.profile, home=args.home, ledger=args.ledger, env=env)
    except (RuntimeError, OSError) as error:
        print(f"ecogym: {error}", file=sys.stderr)
        return 2
    check = status(profile=args.profile)
    if args.json:
        _print_json({**result, "status": check})
        return 0
    print(f"@ecogym/dsh-plugin is a layer of DSH profile {args.profile} ({result['profile_dir']})\n"
          f"  DSH starts: {result['python']} -m ecogym serve   (ECOGYM_HOME {result['home']})\n"
          f"  settings:   {result['settings']}")
    for key, value in result["env"].items():
        print(f"              {key}={value}")
    for note in result.get("notes") or []:
        print(f"  note: {note}")
    if not check["agent_runtime_found"]:
        print(f"  warning: no agent runtime at {check['agent_runtime']}; run `ecogym setup` "
              "(or pass --env ECOGYM_RUNTIME_PYTHON=...)")
    print(f"\nstart DSH with `dsh --profile {args.profile}`{' (or `dsh web`)' if args.profile == 'web' else ''} "
          "and open 生态进化 in the sidebar")
    return 0


def cmd_dsh_uninstall(args: argparse.Namespace) -> int:
    from .web import uninstall

    try:
        result = uninstall(profile=args.profile)
    except (RuntimeError, OSError) as error:
        print(f"ecogym: {error}", file=sys.stderr)
        return 2
    if args.json:
        _print_json(result)
        return 0
    print(f"{'removed @ecogym/dsh-plugin from' if result['removed'] else 'no @ecogym/dsh-plugin in'} "
          f"{result['profile']}" + (f"; deleted {result['settings_removed']}" if result["settings_removed"] else "")
          + (f"; kept the settings, they configure profile {result['settings_kept_for']}"
             if result.get("settings_kept_for") else ""))
    return 0


def cmd_dsh_status(args: argparse.Namespace) -> int:
    from .web import status

    result = status(profile=args.profile)
    if args.json:
        _print_json(result)
        return 0
    width = max(len(key) for key in result)
    for key, value in result.items():
        print(f"{key:<{width}}  {value}")
    return 0


def cmd_dsh_remote(args: argparse.Namespace) -> int:
    from .web import configure_remote

    if args.off:
        result = configure_remote(url=None)
    elif args.url:
        result = configure_remote(url=args.url, token=args.token, proxy=args.proxy)
    else:
        raise ValueError("pass a remote URL (e.g. https://...trycloudflare.com) or --off to return to local mode")
    if args.json:
        _print_json(result)
        return 0
    if result["mode"] == "remote":
        print(f"DSH plugin set to remote backend: {result['remote_url']} "
              f"(token {'set' if result['remote_token_configured'] else 'not set'})")
        print(f"  settings: {result['settings']}")
        print("  在本地 DSH「生态进化」面板点击「重新启动后端」或重启 `dsh web` 即生效。")
    else:
        print(f"DSH plugin restored to local backend ({result['settings']})")
        print("  在本地 DSH「生态进化」面板点击「重新启动后端」或重启 `dsh web` 即生效。")
    return 0


def cmd_dsh_autostart(args: argparse.Namespace) -> int:
    from .web import autostart, autostart_log, autostart_status

    if args.action == "status":
        result = autostart_status(profile=args.profile)
    else:
        log = autostart_log(args.profile)
        before = log.stat().st_size if log.is_file() else 0
        try:
            result = autostart(profile=args.profile, enable=args.action == "on")
        except (RuntimeError, OSError) as error:
            print(f"ecogym: {error}", file=sys.stderr)
            return 2
        if args.action == "on":
            deadline = time.monotonic() + args.wait
            while True:  # the address DSH prints once it listens, with this start's token
                state = autostart_status(profile=args.profile, since=before)
                if state["url"] or time.monotonic() > deadline:
                    break
                time.sleep(2)
            result["status"] = state
    if args.json:
        _print_json(result)
        return 0
    if args.action == "off":
        print(f"{result['label']}: {'stopped' if result['stopped'] else 'was not loaded'}; "
              f"{'removed ' + result['plist'] if result['removed'] else 'no job file'}")
        return 0
    state = result.get("status") or result
    if args.action == "on":
        print(f"launchd job {result['label']} ({result['plist']}) starts {' '.join(result['program'])} at login "
              f"and after a crash")
        for note in result.get("notes") or []:
            print(f"  note: {note}")
    elif not state["plist"]:
        print(f"no launchd job for profile {args.profile}; `ecogym dsh autostart on` adds it")
        return 0
    else:
        print(f"launchd job {state['label']} ({state['plist']}){'' if state['loaded'] else ', not loaded'}")
    print(f"  {'running, pid ' + str(state['pid']) if state['pid'] else 'not running'}"
          f"{'; last exit ' + str(state['last_exit']) if state.get('last_exit') else ''} (log {state['log']})")
    if state["url"] and state["pid"]:
        print(f"  open {state['url']}")
    elif state["url"]:
        print(f"  last address (DSH is not running now): {state['url']}")
    elif args.action == "on":
        print(f"  no web address yet; see {state['log']}")
    if state.get("service"):
        print(f"  {state['service']}")
    return 0


def _limits_from_args(args: argparse.Namespace):
    from .episodes.judge import Limits

    return Limits(
        fit_seconds=args.fit_seconds,
        forecast_seconds=args.forecast_seconds,
        total_seconds=args.total_seconds,
    )


def _timeouts_from_args(args: argparse.Namespace):
    from .episodes.gateway import GatewayTimeouts

    return GatewayTimeouts(
        connect_timeout=args.connect_timeout,
        upstream_timeout=args.upstream_timeout,
        stream_timeout=args.stream_timeout,
        call_timeout=args.call_timeout,
        stream_call_timeout=args.stream_call_timeout,
        wrap_up_grace=args.wrap_up_grace,
        stall_compensation_seconds=args.stall_compensation_seconds,
    )


def _add_timeout_args(parser: argparse.ArgumentParser) -> None:
    from .episodes.gateway import GatewayTimeouts
    from .episodes.judge import Limits

    lim = Limits()
    to = GatewayTimeouts()
    parser.add_argument("--fit-seconds", type=float, default=lim.fit_seconds,
                        help=f"judge fit(history) timeout in seconds (default {lim.fit_seconds:g})")
    parser.add_argument("--forecast-seconds", type=float, default=lim.forecast_seconds,
                        help=f"judge per-origin forecast timeout in seconds (default {lim.forecast_seconds:g})")
    parser.add_argument("--total-seconds", type=float, default=lim.total_seconds,
                        help=f"judge total fit+forecast timeout per task in seconds (default {lim.total_seconds:g})")
    parser.add_argument("--connect-timeout", type=float, default=to.connect_timeout,
                        help=f"LLM TCP/TLS connect timeout in seconds (default {to.connect_timeout:g})")
    parser.add_argument("--upstream-timeout", type=float, default=to.upstream_timeout,
                        help=f"LLM headers/TTFB timeout in seconds (default {to.upstream_timeout:g})")
    parser.add_argument("--stream-timeout", type=float, default=to.stream_timeout,
                        help=f"LLM SSE idle silence timeout between chunks in seconds (default {to.stream_timeout:g})")
    parser.add_argument("--call-timeout", type=float, default=to.call_timeout,
                        help=f"non-streaming LLM call timeout in seconds (default {to.call_timeout:g})")
    parser.add_argument("--stream-call-timeout", type=float, default=to.stream_call_timeout,
                        help=f"streaming LLM single-call wall-time cap in seconds (default {to.stream_call_timeout:g})")
    parser.add_argument("--wrap-up-grace", type=float, default=to.wrap_up_grace,
                        help="post-deadline grace seconds for active streams & final submit "
                             f"(default {to.wrap_up_grace:g})")
    parser.add_argument("--stall-compensation-seconds", type=float, default=to.stall_compensation_seconds,
                        help="max seconds returned to deadline for recovered provider stalls/queueing "
                             f"(0 disables, default {to.stall_compensation_seconds:g})")


def _add_model_tool_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model-tools",
        action="store_true",
        default=False,
        help="enable Mode B autonomous predictive model tools and self-training (default off; pure Harness Mode A)",
    )
    parser.add_argument(
        "--model-acquire",
        dest="model_acquire_enabled",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="allow the Agent to dynamically install PyPI ML frameworks and download HuggingFace model weights "
             "on demand during research/evolution when --model-tools is enabled (default on; zero pre-downloads)",
    )
    parser.add_argument(
        "--pretrained-models",
        dest="model_pretrained_enabled",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="opt-in ablation: enable built-in external pretrained foundation model wrappers (e.g. Chronos/TabPFN) "
             "when --model-tools is enabled (default off; Agent decides self-design or dynamic acquisition)",
    )
    parser.add_argument(
        "--model-training",
        dest="model_training_enabled",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable autonomous causal on-the-fly and standalone model training when --model-tools is enabled "
             "(default on)",
    )
    parser.add_argument(
        "--enabled-models",
        default="",
        help="comma-separated whitelist of enabled model/trainer IDs when --model-tools is enabled",
    )
    parser.add_argument(
        "--model-device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
        help="compute device for predictive model tools (default auto)",
    )
    parser.add_argument(
        "--model-train-seconds",
        type=float,
        default=300.0,
        help="per-run standalone model training wall-time limit in seconds (default 300)",
    )
    parser.add_argument(
        "--model-max-trains-per-gen",
        type=int,
        default=4,
        help="maximum standalone model training runs per generation (default 4)",
    )


def _model_tool_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    from .episodes.models import parse_id_tuple

    mt_enabled = bool(getattr(args, "model_tools", False))
    return {
        "model_tools_enabled": mt_enabled,
        "model_acquire_enabled": bool(getattr(args, "model_acquire_enabled", True)) if mt_enabled else False,
        "model_pretrained_enabled": bool(getattr(args, "model_pretrained_enabled", False)),
        "model_training_enabled": bool(getattr(args, "model_training_enabled", True)),
        "enabled_models": parse_id_tuple(getattr(args, "enabled_models", "")),
        "model_device": str(getattr(args, "model_device", "auto")),
        "model_train_seconds": float(getattr(args, "model_train_seconds", 300.0)),
        "model_max_trains_per_gen": int(getattr(args, "model_max_trains_per_gen", 4)),
    }


def cmd_episode_run(args: argparse.Namespace) -> int:
    from .episodes.runner import EpisodeConfig, run_episode

    config = EpisodeConfig(task=args.task, harness=args.harness, minutes=args.minutes, tokens=args.tokens,
                           model=args.model, reasoning_effort=getattr(args, "reasoning_effort", None),
                           label=args.label, keep=args.keep,
                           limits=_limits_from_args(args), timeouts=_timeouts_from_args(args),
                           local_selection=args.local_selection, **_model_tool_kwargs(args))
    if not args.json:
        print(f"episode on {args.task} with harness {args.harness}, {args.minutes:g} min; "
              "this runs the agent end to end")
    result = run_episode(config, args.ledger)
    if args.json:
        _print_json(result)
        return 0
    _print_episode(result)
    return 0


def _print_episode(result: dict[str, Any]) -> None:
    scored = result.get("scored")
    print(f"\n{result['episode']}  {result['status']}  {result['seconds']:.0f} s  {result['tokens']:,} tokens "
          f"({result['metered_tokens']:,} metered)  {result['llm_calls']} model calls  "
          f"{result['submissions']} submissions")
    if scored:
        low, high = scored["interval"]
        print(f"\nhidden {scored['stage']}: {scored['score']:+.4f}  95% day-block interval [{low:+.4f}, {high:+.4f}]  "
              f"coverage {scored['coverage']:.0%}  ({scored['status']}{', auto-submitted' if scored['auto'] else ''}"
              f"{', the starting program' if scored.get('start') else ''})")
        print("references on the same origins: "
              + ", ".join(f"{name} {value:+.4f}" for name, value in scored["references"].items()))
        print(_cells(scored["cells"]))
    print(f"\ntrajectory: {result['trajectory']['dir']}")


def cmd_episode_list(args: argparse.Namespace) -> int:
    from .episodes.history import episode_records, summary

    with Ledger(args.ledger) as ledger:
        episodes = [summary(record) for record in episode_records(ledger)]
    if args.json:
        _print_json(episodes)
        return 0
    rows = []
    for item in episodes:
        role = item["context"].get("role", "")
        rows.append([item["episode"], item["started_at"][:16].replace("T", " "), item["task_id"],
                     (item["harness"].get("digest") or "")[:12], item["model"], item["status"],
                     f"{item['score']:+.4f}" if isinstance(item["score"], float) else "", role, item["label"]])
    print(_table(["episode", "started", "task", "harness", "model", "status", "hidden score", "role", "label"], rows)
          if rows else "no episodes in this ledger")
    return 0


def cmd_episode_show(args: argparse.Namespace) -> int:
    with Ledger(args.ledger) as ledger:
        matches = [run for run in ledger.runs(first="episode_started") if run.startswith(args.episode)
                   or run == f"ep:{args.episode}"]
        if len(matches) != 1:
            raise SystemExit(f"episode {args.episode!r} matches {len(matches)} episodes in {ledger.path}")
        events = [{"seq": event.seq, "at": event.at, "kind": event.kind, "body": event.body}
                  for event in ledger.events(matches[0])]
    if args.json:
        _print_json(events)
        return 0
    for event in events:
        body = event["body"]
        detail = ""
        if event["kind"] in ("episode_evaluated", "episode_submitted"):
            local = body.get("local") or {}
            detail = f"local {_fmt_score(local.get('score'))} ({local.get('status', '–')})"
        elif event["kind"] == "episode_note":
            detail = f"[{body['kind']}] {body['text'][:120]}"
        elif event["kind"] == "episode_scored":
            detail = f"hidden {_fmt_score(body.get('score'))}"
        elif event["kind"] == "episode_finished":
            secs = body.get("seconds")
            toks = body.get("tokens")
            status_s = str(body.get("status", "–"))
            detail = f"{status_s}, {secs:.0f} s" if isinstance(secs, (int, float)) else status_s
            if isinstance(toks, int):
                detail += f", {toks:,} tokens"
        print(f"{event['at'][:19].replace('T', ' ')}  {event['kind']:<18} {detail}")
    return 0


def cmd_suites(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from .task.suite import suite_specs

    suites = [{"id": suite.id, "title": suite.title, "train": list(suite.train), "holdout": list(suite.holdout),
               "gates": asdict(suite.gates), "notes": suite.notes.strip()} for suite in suite_specs()]
    if args.json:
        _print_json(suites)
        return 0
    for suite in suites:
        print(f"{suite['id']}  {suite['title']}")
        print(f"  train   ({len(suite['train'])}): " + ", ".join(suite["train"]))
        print(f"  holdout ({len(suite['holdout'])}): " + ", ".join(suite["holdout"]))
        gates = suite["gates"]
        basis = ("tasks x replicates x days interval" if len(suite["train"]) < 3
                 else "signed-rank (Hodges-Lehmann) interval of the task gains" if gates["test"] == "signed_rank"
                 else "t interval of the task gains")
        print(f"  gates: mean gain > {gates['min_delta']}; {gates['confidence']:.0%} {basis} above 0 (Bonferroni "
              f"across a round's candidates); no task credibly losing more than {gates['task_cap']} (judged once "
              "both versions have 2+ episodes on it)\n")
    return 0 if suites else 1


def cmd_models(args: argparse.Namespace) -> int:
    from .episodes import providers

    body = providers.describe()
    if args.json:
        _print_json(body)
        return 0
    print(f"model routes ({body['settings']}; write --model <provider>/<model>):")
    for route in body["routes"]:
        state = "runnable" if route["runnable"] else f"not runnable: {route['problem']}"
        print(f"  {route['provider']}  {route['name']}  {route['api']}  {route['host']}  key {route['key_env']}  "
              f"[{state}]")
        for model in route["models"]:
            print(f"      {route['provider']}/{model}")
    if body["dsh_default"]:
        print(f"DSH's own default: {body['dsh_default'].get('provider')}/{body['dsh_default'].get('model')}")
    if body["error"]:
        print(f"note: {body['error']}")
    return 0


def _match(ledger: Ledger, ref: str, first: str, prefix: str) -> str:
    matches = [run for run in ledger.runs(first=first) if run == ref or run.startswith(ref) or run == f"{prefix}{ref}"]
    if len(matches) != 1:
        raise SystemExit(f"{ref!r} matches {len(matches)} runs in {ledger.path}")
    return matches[0]


def _progress(kind: str, body: dict[str, Any]) -> None:
    stamp = time.strftime("%H:%M:%S")
    if kind == "round_started":
        print(f"{stamp} round {body['generation']}: incumbent {body['incumbent'][:12]}", flush=True)
    elif kind == "episode":
        score = body.get("score")
        who = "incumbent" if body["role"] == "incumbent" else f"candidate {body['candidate']}"
        print(f"{stamp}   {who:<12} {body['task']:<52} {body.get('status', ''):<12} "
              f"{f'{score:+.4f}' if isinstance(score, float) else '–'}  {body.get('episode') or body.get('error', '')}",
              flush=True)
    elif kind == "evolver_finished":
        found = ", ".join(f"{item['name']}={item['status']}" for item in body.get("candidates", []))
        stage = f" [relay {body['relay_stage']}]" if body.get("relay_stage") is not None else ""
        model = f" ({body['model']})" if body.get("model") else ""
        print(f"{stamp}   evolver{stage}{model} {body.get('status')} in {body.get('seconds', 0):.0f} s: "
              f"{found or body.get('error')}", flush=True)
    elif kind == "relay_stage_planned":
        names = ", ".join(item["name"] for item in body.get("candidates", [])) or "none"
        print(f"{stamp}   relay stage {body['stage']}/{body.get('total_stages')}: "
              f"{len(body.get('tasks', []))} tasks, candidates [{names}]", flush=True)
    elif kind == "relay_stage_finished":
        leader = body.get("leader") or {}
        delta = leader.get("mean_delta")
        lead = (f"leader {leader.get('label')} ({delta:+.4f}, {leader.get('better', 0)}/{leader.get('paired', 0)})"
                if leader.get("advanced") and isinstance(delta, (int, float))
                else f"kept {leader.get('label') or 'incumbent'}")
        print(f"{stamp}   relay stage {body['stage']}/{body.get('total_stages')} done -> {lead}", flush=True)
    elif kind == "candidate_proposed":
        print(f"{stamp}   candidate {body['name']} {body['digest'][:12]}: {body.get('summary', '')[:100]}", flush=True)
    elif kind == "candidate_rejected":
        print(f"{stamp}   candidate {body['name']} {body['status']}: {'; '.join(body.get('problems', []))[:160]}",
              flush=True)
    elif kind == "candidate_compared":
        decision = body["decision"]
        if decision.get("delta") is None:
            print(f"{stamp}   {body['name']}: {decision['reason']}", flush=True)
        else:
            low, high = decision["interval"]
            print(f"{stamp}   {body['name']}: gain {decision['delta']:+.4f} [{low:+.4f}, {high:+.4f}] -> "
                  f"{decision['reason']}", flush=True)
    elif kind == "harness_adopted":
        print(f"{stamp}   adopted {body['name']} {body['digest'][:12]} (gain {body['delta']:+.4f})", flush=True)
    elif kind == "round_finished":
        print(f"{stamp} round {body['generation']} done: {body.get('outcome')}", flush=True)
    elif kind == "adoption_checked":
        print(f"{stamp}   round {body.get('generation')} adoption {_adoption_check(body)}", flush=True)
    elif kind == "outage_started":
        print(f"{stamp}   {body['model']} gives no reply ({body.get('probe')}); waiting up to "
              f"{body.get('limit_minutes')} min, no episode starts meanwhile", flush=True)
    elif kind == "outage_ended":
        print(f"{stamp}   {body['model']} {'answers again' if body.get('recovered') else 'still gives no reply'} "
              f"after {body.get('seconds', 0) / 60:.0f} min", flush=True)
    elif kind == "evolver_model_trained":
        name = body.get("name") or body.get("alias") or "artifact"
        trainer = body.get("trainer") or ""
        digest = str(body.get("digest") or body.get("artifact_digest") or "")[:12]
        print(f"{stamp}   trained model artifact {name} ({trainer}) {digest}", flush=True)
    elif kind == "evolver_model_train_failed":
        name = body.get("name") or "artifact"
        trainer = body.get("trainer") or ""
        err = " ".join(str(body.get("error") or "").split())[:140]
        print(f"{stamp}   model train failed {name} ({trainer}): {err}", flush=True)
    elif kind == "evolver_resource_acquired":
        rkind = body.get("kind") or "resource"
        target = body.get("repo_id") or ", ".join(body.get("packages") or ()) or ""
        ok = body.get("ok", True)
        status = "acquired" if ok else f"acquire failed ({' '.join(str(body.get('error') or '').split())[:100]})"
        print(f"{stamp}   {status} {rkind}: {target}", flush=True)


def cmd_evolve_run(args: argparse.Namespace) -> int:
    from .episodes import providers
    from .evolution import Evolution, EvolveConfig, fold
    from .evolution.relay import MIN_STAGE_MINUTES

    run_id = None
    resume_overrides: dict[str, Any] = {}
    resume_model_overrides: list[str] = []
    if args.resume:
        from .evolution.loop import (
            RunBusy,
            _preflight_model_tools,
            claim_resume,
            detect_runtime_hardware,
            recommend_hardware_concurrency,
        )
        from .kernel.ledger import LedgerConflict

        with Ledger(args.ledger) as ledger:
            run_id = _match(ledger, args.resume, "evolve_started", "evo:")
            cfg_dict = dict(fold(ledger.events(run_id))["config"])
        req_resume_conc = (
            int(args.concurrency)
            if args.concurrency is not None
            else int(cfg_dict.get("concurrency") or 3)
        )
        hw_rec_res = recommend_hardware_concurrency(
            req_resume_conc,
            detect_runtime_hardware(cfg_dict.get("model_device")),
            model_tools_enabled=bool(cfg_dict.get("model_tools_enabled")),
        )
        eff_resume_conc = int(hw_rec_res.get("recommended_concurrency") or req_resume_conc)
        if hw_rec_res.get("clamped") and not args.json:
            print(f"concurrency: {hw_rec_res.get('reason')}", flush=True)
        if args.concurrency is not None or eff_resume_conc != int(cfg_dict.get("concurrency") or req_resume_conc):
            cfg_dict["concurrency"] = eff_resume_conc
            resume_overrides["concurrency"] = eff_resume_conc
        if args.model is not None:
            model_ref = args.model.strip()
            if not model_ref:
                raise SystemExit("--model must be a non-empty string")
            cfg_dict["model"] = model_ref
            resume_overrides["model"] = model_ref
            resume_model_overrides.append(model_ref)
        if args.evolver_model is not None:
            ev_model_ref = args.evolver_model.strip()
            if not ev_model_ref:
                raise SystemExit("--evolver-model must be a non-empty string")
            cfg_dict["evolver_model"] = ev_model_ref
            resume_overrides["evolver_model"] = ev_model_ref
            resume_model_overrides.append(ev_model_ref)
        if args.deadline_unix is not None:
            cfg_dict["deadline_unix"] = args.deadline_unix
            resume_overrides["deadline_unix"] = args.deadline_unix
        if args.holdout_verify_reserve_seconds is not None:
            cfg_dict["holdout_verify_reserve_seconds"] = args.holdout_verify_reserve_seconds
            resume_overrides["holdout_verify_reserve_seconds"] = args.holdout_verify_reserve_seconds
        if args.auto_verify_on_finish is not None:
            cfg_dict["auto_verify_on_finish"] = args.auto_verify_on_finish
            resume_overrides["auto_verify_on_finish"] = args.auto_verify_on_finish
        try:
            config = EvolveConfig.from_dict(cfg_dict)
            for ref in dict.fromkeys(resume_model_overrides):
                providers.check(ref)
        except ValueError as error:
            raise SystemExit(f"{error}") from None
    else:
        if not args.suite:
            raise SystemExit("evolve run needs --suite (or --resume RUN)")
        from .evolution.loop import detect_runtime_hardware, recommend_hardware_concurrency
        from .task.suite import suite_spec

        repeats = args.repeats if args.repeats is not None else suite_spec(args.suite).repeats
        evolver_model = args.evolver_model if args.evolver_model is not None else "deepseek-v4-pro"
        reserve_seconds = (
            2400.0
            if args.holdout_verify_reserve_seconds is None
            else args.holdout_verify_reserve_seconds
        )
        req_concurrency = 3 if args.concurrency is None else args.concurrency
        mt_kwargs = _model_tool_kwargs(args)
        hw_rec_cli = recommend_hardware_concurrency(
            req_concurrency,
            detect_runtime_hardware(mt_kwargs.get("model_device")),
            model_tools_enabled=bool(mt_kwargs.get("model_tools_enabled")),
        )
        eff_concurrency = int(hw_rec_cli.get("recommended_concurrency") or req_concurrency)
        if hw_rec_cli.get("clamped") and not args.json:
            print(f"concurrency: {hw_rec_cli.get('reason')}", flush=True)
        config = EvolveConfig(suite=args.suite, harness=args.harness, generations=args.generations,
                              candidates=args.candidates, repeats=repeats, minutes=args.minutes,
                              tokens=args.tokens, model=args.model,
                              episode_reasoning_effort=getattr(args, "episode_reasoning_effort", None),
                              evolver_minutes=args.evolver_minutes,
                              evolver_tokens=args.evolver_tokens, evolver_model=evolver_model,
                              evolver_models=getattr(args, "evolver_models", ""),
                              concurrency=eff_concurrency, retries=args.retries,
                              outage_minutes=args.outage_minutes, auto_resume=args.auto_resume,
                              check_adoptions=args.check_adoptions, method_research=args.method_research,
                              method_registry=args.method_registry or os.environ.get("ECOGYM_METHOD_REGISTRY"),
                              limits=_limits_from_args(args), timeouts=_timeouts_from_args(args),
                              local_selection=args.local_selection,
                              template_fast_track=args.template_fast_track,
                              auto_fast_track=args.auto_fast_track,
                              early_prune=args.early_prune,
                              beam_width=args.beam_width,
                              reuse_incumbent=args.reuse_incumbent,
                              gen0_auto_repeats=getattr(args, "gen0_auto_repeats", True),
                              bootstrap_max_steps=getattr(args, "bootstrap_max_steps", 3),
                              use_prior_runs=args.use_prior_runs,
                              relay_stages=args.relay_stages,
                              relay_batch=args.relay_batch,
                              relay_candidates=args.relay_candidates,
                              deadline_unix=args.deadline_unix,
                              holdout_verify_reserve_seconds=reserve_seconds,
                              auto_verify_on_finish=bool(args.auto_verify_on_finish),
                              **mt_kwargs)
    evolution = Evolution(config, args.ledger, on_event=None if args.json else _progress)
    if run_id is not None:
        try:  # claim only after checking the environment that will resume it
            _preflight_model_tools(config)
            claim_resume(args.ledger, run_id, by="cli", force=args.force, **resume_overrides)
        except (ValueError, RunBusy, LedgerConflict) as error:
            raise SystemExit(f"{error}" + ("; pass --force if it is not" if isinstance(error, RunBusy)
                                           else "")) from None
    run_id = run_id or evolution.start(label=args.label)
    first, later = config.episodes_per_round(
        len(evolution.tasks),
        test=str(getattr(evolution.suite.gates, "test", "") or "") or None,
        confidence=float(getattr(evolution.suite.gates, "confidence", 0.95)),
    )
    if not args.json:
        seed = evolution.view(run_id)["seed"]
        origin = (f" (latest: from {seed['from_run']})" if seed.get("from_run") else
                  " (latest: no version evolved on these tasks yet)" if seed.get("requested") else "")
        print(f"start {seed.get('name', '')} {seed['digest'][:12]}{origin}", flush=True)
        if config.relay_stages > config.stages:
            print(f"relay: {config.relay_stages} stages asked, {config.stages} run (each stage needs "
                  f"{MIN_STAGE_MINUTES:g} of the {config.evolver_minutes:g} evolver minutes)", flush=True)
        print(f"{run_id} on {config.suite}: {len(evolution.tasks)} training tasks, {config.generations} rounds x "
              f"{config.candidates} candidates, {config.repeats} episode(s) per harness and task\n"
              f"  {first + config.generations * later} episodes (plus retries and rerun rounds) of "
              f"{config.minutes:g} min and "
              f"{config.generations * config.stages} evolver sessions of "
              f"{config.evolver_minutes / config.stages:g} min, "
              f"{config.concurrency} at a time (ledger {args.ledger})", flush=True)
    result = evolution.run(run_id)
    if args.json:
        _print_json({"run_id": run_id, **result})
        return 0
    fast_note = f", {result['fast_evaluations']} fast-track evals" if result.get("fast_evaluations") else ""
    print(f"\n{run_id} finished: seed {result['seed'][:12]} -> final {result['final'][:12]}, "
          f"{result['adoptions']} adoption(s), {result['episodes']} episodes compared{fast_note} "
          f"({result.get('attempts', result['episodes'])} started), {result['tokens']:,} tokens spent")
    print(f"next: ecogym evolve verify {run_id} --holdout")
    return 0


def cmd_method_register(args: argparse.Namespace) -> int:
    from .evolution.methods import MethodRegistry

    method = MethodRegistry(args.registry).approve(
        args.method_id, args.program, source=args.source, license=args.license, revision=args.revision,
        summary=args.summary)
    _print_json(method.describe())
    return 0


def cmd_evolve_list(args: argparse.Namespace) -> int:
    from .evolution import fold, summary
    from .evolution.fold import spending

    with Ledger(args.ledger) as ledger:
        views = {run_id: fold(ledger.events(run_id)) for run_id in ledger.runs(first="evolve_started")}
        spent = spending(ledger, views)
        runs = [summary(view, spent[run_id]) for run_id, view in views.items()]
    if args.json:
        _print_json(runs)
        return 0
    rows = [[item["run_id"], item["started_at"][:16].replace("T", " "), item["suite"]["id"], item["status"],
             f"{item['rounds_finished']}/{item['generations']}", item["adoptions"],
             f"{item['episodes']}+{item['fast_evaluations']}ft" if item.get("fast_evaluations") else item["episodes"],
             f"{item['seed']['digest'][:12]} -> {item['incumbent'][:12]}",
             ", ".join((["holdout"] if item["verified"]["holdout"] else []) + item["verified"]["sealed"]),
             item["label"]] for item in runs]
    print(_table(["run", "started", "suite", "status", "rounds", "adopted", "episodes", "seed -> final", "verified",
                  "label"], rows) if rows else "no evolution runs in this ledger")
    return 0


def cmd_evolve_show(args: argparse.Namespace) -> int:
    from .episodes.judge import score_usable
    from .evolution import fold
    from .evolution.fold import SCORED_STATUSES
    from .evolution.loop import spent_by

    with Ledger(args.ledger) as ledger:
        view = fold(ledger.events(_match(ledger, args.run, "evolve_started", "evo:")))
    if args.json:
        _print_json(view)
        return 0
    print(f"{view['run_id']}  {view['status']}  suite {view['suite']['id']}  seed {view['seed']['digest'][:12]} -> "
          f"incumbent {view['incumbent'][:12]}")
    for round_ in view["rounds"]:
        scores: dict[str, list[float]] = {}
        for entry in round_["episodes"]:
            if (entry.get("status") in SCORED_STATUSES
                    and score_usable(entry.get("score_status"), entry.get("score_rejudged"))
                    and (score := finite_float(entry.get("score"))) is not None):
                key = "incumbent" if entry["role"] == "incumbent" else f"candidate {entry['candidate']}"
                scores.setdefault(key, []).append(score)
        means = ", ".join(f"{key} {sum(values) / len(values):+.4f} ({len(values)})" for key, values in scores.items())
        print(f"\nround {round_['generation']}  {round_.get('outcome') or 'unfinished'}  episodes: {means or '–'}")
        for st in round_.get("relay_stages") or []:
            leader = st.get("leader") or {}
            delta = leader.get("mean_delta")
            lead = (f"-> {leader.get('label')} ({delta:+.4f}, {leader.get('better', 0)}/{leader.get('paired', 0)})"
                    if leader.get("advanced") and isinstance(delta, (int, float))
                    else f"-> kept {leader.get('label') or 'incumbent'}")
            print(f"  [relay {st.get('stage')}/{st.get('total_stages')}] {len(st.get('tasks') or [])} tasks, "
                  f"{len(st.get('candidates') or [])} candidates {lead}")
        for candidate in round_["candidates"]:
            decision = candidate.get("decision") or {}
            if decision.get("delta") is not None:
                lo, hi = (decision.get("interval") or [None, None])[:2]
                gain = (
                    f"gain {_fmt_score(decision['delta'])} [{_fmt_score(lo)}, {_fmt_score(hi)}] "
                    f"{decision.get('reason', '')}"
                )
            elif decision.get("reason"):
                gain = str(decision["reason"])[:120]
            else:
                gain = "; ".join(candidate.get("problems", []))[:120]
            print(f"  {candidate['name']} {str(candidate.get('digest') or '')[:12]:<12} {candidate['status']:<12} "
                  f"{gain}")
            if candidate.get("summary"):
                print(f"      {candidate['summary'][:160]}")
        if round_.get("sealed_check"):
            print(f"  {_adoption_check(round_['sealed_check'])}")
    if view.get("ended_early"):
        print(f"\nended early after round {view['result'].get('last_generation')} of "
              f"{view['result'].get('planned_generations')}")
    verification = view["verification"]
    for name, body in [("holdout", verification["holdout"]), *verification["sealed"].items()]:
        if body:
            decision = body.get("decision") or {}
            means = ", ".join(f"{key} {_fmt_score(body['means'][key])}" for key in ("seed", "final")
                              if body["means"].get(key) is not None)
            gain = (
                f"; final - seed {_fmt_score(decision.get('delta'))} -> {decision.get('reason', '')}"
                if decision else ""
            )
            partial = f" (incomplete: {_missing(body.get('missing'))})" if body.get("complete") is False else ""
            split_line = _format_split_means_line(body)
            print(f"\nverified on {name}: {means}{gain}{partial}")
            if split_line:
                print(f"  {split_line}")
    v_failures = verification.get("failures") or {}
    if isinstance(v_failures, dict):
        for fkey, frec in v_failures.items():
            if isinstance(frec, dict):
                print(
                    f"\nverification failed on {fkey}: "
                    f"{frec.get('error_type') or 'Error'}: {str(frec.get('message') or frec.get('error') or '')[:240]}"
                )
    with Ledger(args.ledger) as ledger:
        spent = spent_by(ledger, view)
    print(f"\nspent: {spent['tokens']:,} tokens ({spent['metered_tokens']:,} metered) on "
          f"{spent['episodes']['attempts']} episode attempts, {spent['verification']['attempts']} holdout episodes and "
          f"{spent['evolver']['sessions']} evolver sessions"
          + (f"; {spent['episodes']['unfinished'] + spent['verification']['unfinished']} attempts without a "
             "recorded end are not counted" if spent['episodes']['unfinished'] + spent['verification']['unfinished']
             else ""))
    return 0


def cmd_evolve_verify(args: argparse.Namespace) -> int:
    from .episodes.judge import score_usable
    from .evolution import verify_holdout, verify_sealed
    from .evolution.fold import SCORED_STATUSES

    with Ledger(args.ledger) as ledger:
        run_id = _match(ledger, args.run, "evolve_started", "evo:")
    if args.holdout:
        if getattr(args, "allow_mixed_scope", False):
            raise SystemExit("--allow-mixed-scope is only valid with --sealed")
        verify_conc = getattr(args, "concurrency", None)
        if verify_conc is not None and verify_conc < 1:
            raise SystemExit("--concurrency must be >= 1")
        body = verify_holdout(
            args.ledger,
            run_id,
            concurrency=verify_conc,
            force=bool(getattr(args, "force", False)),
        )
    else:
        if getattr(args, "force", False):
            raise SystemExit("--force is only valid with --holdout")
        if getattr(args, "concurrency", None) is not None:
            raise SystemExit("--concurrency is only valid with --holdout")
        body = verify_sealed(
            args.ledger,
            run_id,
            args.sealed,
            allow_mixed_scope=bool(getattr(args, "allow_mixed_scope", False)),
        )
    if args.json:
        _print_json(body)
        return 0
    stage = "holdout" if args.holdout else args.sealed
    print(f"{run_id} on {stage}:")
    for label in ("seed", "final"):
        version = body["versions"].get(label)
        if version is None:
            continue
        items = version.get("episodes") or version.get("tasks") or {}
        cells = ", ".join(
            f"{task} {_fmt_score(item['score'])}" for task, item in items.items()
            if (not args.holdout or (item.get("status") in SCORED_STATUSES and item.get("infra_valid", True)))
            and score_usable(item.get("score_status"), item.get("score_rejudged"))
            and is_finite(item.get("score"))
        )
        mean = body["means"].get(label)
        print(f"  {label} {version['digest'][:12]}: mean {_fmt_score(mean)}; {cells}")
    decision = body.get("decision")
    split_line = _format_split_means_line(body)
    if split_line:
        print(f"  {split_line}")
    if decision:
        low, high = (decision.get("interval") or [None, None])[:2]
        print(f"  final - seed: {_fmt_score(decision.get('delta'))} [{_fmt_score(low)}, {_fmt_score(high)}] -> "
              f"{decision.get('reason', '')}")
    if body.get("complete") is False:
        print(f"  incomplete: {_missing(body.get('missing'))}; the result covers the judged tasks only")
    return 0


def _format_split_means_line(body: Mapping[str, Any]) -> str:
    """Render train vs holdout sub-means and modes when present on a sealed verification body."""

    split_means = body.get("split_means")
    if not isinstance(split_means, Mapping):
        return ""
    split_modes = body.get("split_modes") if isinstance(body.get("split_modes"), Mapping) else {}
    parts: list[str] = []
    for split_name in ("train", "holdout"):
        sm = split_means.get(split_name)
        if not isinstance(sm, Mapping):
            continue
        vals = ", ".join(
            f"{lbl} {_fmt_score(sm[lbl])}"
            for lbl in ("seed", "final")
            if sm.get(lbl) is not None
        )
        if not vals:
            continue
        modes_map = split_modes.get(split_name) if isinstance(split_modes.get(split_name), Mapping) else {}
        mode_vals = [f"{lbl}={modes_map[lbl]}" for lbl in ("seed", "final") if modes_map.get(lbl)]
        mode_tag = f" ({', '.join(mode_vals)})" if mode_vals else ""
        parts.append(f"{split_name}{mode_tag}: {vals}")
    return " | ".join(parts) if len(parts) >= 2 or body.get("scope") in ("hybrid_paired", "mixed") else ""


def _missing(items: list[dict[str, Any]] | None) -> str:
    """What a sealed verification or check could not judge, by reason (``verify.sealed_plan``)."""

    counts: dict[str, int] = {}
    for item in items or []:
        counts[item.get("reason", "?")] = counts.get(item.get("reason", "?"), 0) + 1
    return ", ".join(f"{count} {reason}" for reason, count in counts.items()) or "nothing listed"


def _adoption_check(body: dict[str, Any]) -> str:
    """One line on an adoption's check on the training tasks' sealed period."""

    stage = body.get("stage", "validation")
    if body.get("error"):
        return f"check on {stage} failed: {body['error'][:200]}"
    decision = body.get("decision")
    if not decision:
        return f"check on {stage}: no task to compare"
    tasks = decision.get("tasks") or []
    better = sum(1 for item in tasks if (item.get("delta") or 0) > 0)
    low, high = decision["interval"]
    return (f"check on {stage}: adopted - replaced {decision['delta']:+.4f} [{low:+.4f}, {high:+.4f}], "
            f"better on {better}/{len(tasks)} tasks"
            + (f" (incomplete: {_missing(body.get('missing'))})" if body.get("complete") is False else ""))


def _not_running(view: dict[str, Any], force: bool) -> None:
    from .evolution.loop import stale

    if view["status"] == "running" and not stale(view) and not force:
        raise SystemExit(f"{view['run_id']} may still be running (owner {view.get('owner') or 'unknown'}, last "
                         f"event {view['updated_at']}); stop it first, or pass --force if it is not")


def cmd_evolve_finish(args: argparse.Namespace) -> int:
    from .evolution.loop import RunBusy, finish_run
    from .kernel.ledger import LedgerConflict

    with Ledger(args.ledger) as ledger:
        run_id = _match(ledger, args.run, "evolve_started", "evo:")
    try:
        body = finish_run(args.ledger, run_id, force=args.force)
    except (ValueError, RunBusy, LedgerConflict) as error:
        raise SystemExit(f"{error}" + ("; pass --force if it is not" if isinstance(error, RunBusy) else "")) from None
    if args.json:
        _print_json({"run_id": run_id, **body})
        return 0
    print(f"{run_id} ended after round {body['last_generation']} of {body['planned_generations']}: final "
          f"{body['final'][:12]} ({body['adoptions']} adoption(s)); it cannot be resumed now\n"
          f"next: ecogym evolve verify {run_id} --holdout")
    return 0


def cmd_evolve_check_adoptions(args: argparse.Namespace) -> int:
    from .evolution import fold
    from .evolution.verify import check_adoptions, unchecked

    with Ledger(args.ledger) as ledger:
        run_id = _match(ledger, args.run, "evolve_started", "evo:")
        view = fold(ledger.events(run_id))
    _not_running(view, args.force)
    if not args.json:
        pending = unchecked(view)
        print(f"{run_id}: {len(pending)} adoption(s) to check" + (f" (generations {pending})" if pending else ""),
              flush=True)
    bodies = check_adoptions(args.ledger, run_id)
    if args.json:
        _print_json(bodies)
        return 0
    for body in bodies:
        print(f"  round {body['generation']} {body['parent'][:12]} -> {body['digest'][:12]}: {_adoption_check(body)}")
    return 0


def cmd_harness_show(args: argparse.Namespace) -> int:
    from .harness import content_files, resolve

    harness = resolve(args.harness)
    body = {**harness.describe(), "root": str(harness.root),
            "files": [path.as_posix() for path in content_files(harness.root)]}
    if args.json:
        _print_json(body)
        return 0
    print(f"{harness.name}  {harness.digest}\n  parent {harness.parent or '–'}  author {harness.author}\n"
          f"  {harness.summary}\n  agent {body['agent']}\n  {harness.root}")
    for path in body["files"]:
        print(f"    {path}")
    return 0


def cmd_harness_diff(args: argparse.Namespace) -> int:
    from .harness import diff, resolve

    changes = diff(resolve(args.before).root, resolve(args.after).root)
    if args.json:
        _print_json(changes)
        return 0
    for change in changes:
        print(change["patch"] or f"{change['status']} {change['path']}")
    print(f"\n{len(changes)} file(s) changed")
    return 0


def cmd_harness_bundle(args: argparse.Namespace) -> int:
    from .episodes.models import bundle_harness_with_artifacts

    result = bundle_harness_with_artifacts(args.harness, args.out)
    if args.json:
        _print_json(result)
        return 0
    print(f"bundled {result['harness_name']} {result['harness_digest'][:12]} "
          f"({len(result['artifacts'])} artifact(s)) -> {result['output']}")
    return 0


def cmd_harness_import(args: argparse.Namespace) -> int:
    from .episodes.models import import_harness_bundle

    result = import_harness_bundle(args.archive)
    if args.json:
        _print_json(result)
        return 0
    print(f"imported {result['harness_name']} {result['harness_digest'][:12]} "
          f"({len(result['artifacts_imported'])} artifact(s))")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from .episodes.export import export

    manifest = export(args.ledger, Path(args.out), min_score=None if args.all else args.min_score,
                      include_failed=args.all, evolver=not args.no_evolver, margin=args.margin,
                      cross_prompt=args.cross_prompt, holdout_of=args.holdout_of)
    if args.json:
        _print_json(manifest)
        return 0
    counts = manifest["counts"]
    print(f"wrote {args.out}: {counts['sft']} SFT threads from {counts['sessions']} sessions, "
          f"{counts['preferences']} preference pairs, {counts['episodes']} episodes, {counts['notes']} notes")
    for reason, count in manifest["skipped"].items():
        print(f"  skipped {count}: {reason}")
    return 0


def cmd_expert_list(args: argparse.Namespace) -> int:
    from .episodes import expert

    with Ledger(args.ledger) as ledger:
        questions, notes = expert.questions(ledger), expert.notes(ledger)
    if args.json:
        _print_json({"questions": questions, "notes": notes})
        return 0
    shown = [item for item in questions if args.all or not item["answers"]]
    for item in shown:
        print(f"{item['id']}  {item['at'][:16].replace('T', ' ')}  {item['task_id'] or 'evolver'}"
              f"{'  (answered)' if item['answers'] else ''}\n  Q: {item['question']}")
        if item["context"]:
            print(f"     {item['context'][:300]}")
        for answer in item["answers"]:
            print(f"  A: {answer['text']}")
    for note in notes:
        print(f"note {note['seq']}  [{note['scope']}]  {note['text']}")
    if not shown and not notes:
        print("no open questions" if questions else "no questions or notes yet")
    return 0


def cmd_expert_answer(args: argparse.Namespace) -> int:
    from .episodes import expert

    with Ledger(args.ledger) as ledger:
        body = expert.answer(ledger, args.question, args.text, by=args.by)
    if args.json:
        _print_json(body)
        return 0
    print(f"answered {args.question} (seq {body['seq']}); later episodes on matching tasks will see it")
    return 0


def cmd_expert_note(args: argparse.Namespace) -> int:
    from .episodes import expert

    with Ledger(args.ledger) as ledger:
        body = expert.add_note(ledger, args.scope, args.text, by=args.by)
    if args.json:
        _print_json(body)
        return 0
    print(f"noted for {args.scope} (seq {body['seq']})")
    return 0


def _add_subcommand(group, name: str, handler, help_text: str, *, ledger: bool = False):
    sub = group.add_parser(name, help=help_text)
    sub.set_defaults(handler=handler)
    sub.add_argument("--json", action="store_true", help="machine-readable output")
    if ledger:
        sub.add_argument("--ledger", type=Path, default=default_ledger(), help="ledger file")
    return sub


def _add_dsh_commands(commands) -> None:
    dsh = commands.add_parser("dsh", help="the DSH plugin: DSH starts ecogym and shows the 生态进化 panel")
    dshs = dsh.add_subparsers(dest="dsh_command", required=True)
    for name, handler, text in (("install", cmd_dsh_install, "add the plugin to a DSH profile"),
                                ("uninstall", cmd_dsh_uninstall, "remove the plugin from a DSH profile"),
                                ("status", cmd_dsh_status, "where the plugin is installed and what it starts")):
        sub = _add_subcommand(dshs, name, handler, text)
        sub.add_argument("--profile", default="web", help="DSH profile under $DSH_HOME/profiles (default web)")
        if name == "install":
            sub.add_argument("--home", type=Path, default=None,
                             help="ECOGYM_HOME of the service (default $ECOGYM_HOME or ~/.ecogym)")
            sub.add_argument("--ledger", type=Path, default=None, help="ledger file (default <home>/ledger.sqlite3)")
            sub.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                             help="extra environment for the service (repeatable); ECOGYM_DATA_ROOT, "
                                  "ECOGYM_RUNTIME_PYTHON, ECOGYM_DSH_BIN and ECOGYM_CACHE_DIR are taken from "
                                  "this shell")
    auto = _add_subcommand(dshs, "autostart", cmd_dsh_autostart,
                           "macOS: launchd starts `dsh --profile web --no-open` at login and after "
                           "a crash (on), stops it and removes the job (off), or reports it")
    auto.add_argument("action", choices=("on", "off", "status"))
    auto.add_argument("--profile", default="web", help="a DSH profile that serves the web UI (default web)")
    auto.add_argument("--wait", type=float, default=90.0, help="seconds `on` waits for the web address (default 90)")
    remote = _add_subcommand(dshs, "remote", cmd_dsh_remote,
                             "point the local DSH 生态进化 panel at a remote `ecogym serve` URL (e.g. Colab), "
                             "or --off to switch back to local mode")
    remote.add_argument("url", nargs="?", default=None, help="remote `ecogym serve` base URL (http:// or https://)")
    remote.add_argument("--token", default=None, help="Bearer token of the remote `ecogym serve`")
    remote.add_argument("--proxy", default=None,
                        help="optional HTTP proxy URL (e.g. http://127.0.0.1:7890; auto-detects macOS proxy if unset)")
    remote.add_argument("--off", action="store_true", help="clear remote mode and return to local backend")


def _add_evolve_commands(commands, default_sel: str, sel_policies: Sequence[str]) -> None:
    from .evolution.relay import MIN_STAGE_MINUTES
    from .harness import EFFORTS

    evolve = commands.add_parser("evolve", help="evolve an agent harness on a suite's training tasks")
    evolves = evolve.add_subparsers(dest="evolve_command", required=True)
    start = _add_subcommand(evolves, "run", cmd_evolve_run, "start (or --resume) an evolution run", ledger=True)
    start.add_argument("--suite", help="suite id (see `ecogym suites`) or a suite TOML file")
    start.add_argument("--resume", metavar="RUN", help="continue this run after its last finished round")
    start.add_argument("--harness", default="seed",
                       help="starting harness: seed (default, independent start from the built-in original harness), "
                            "latest (the final version of the newest run that adopted one on this suite), a directory "
                            "or a stored digest")
    start.add_argument("--generations", type=int, default=3, help="proposal rounds after the baseline round")
    start.add_argument("--candidates", type=int, default=2, help="candidate harnesses per round (1-6)")
    start.add_argument("--repeats", type=int, default=None,
                       help="episodes per harness and training task per round (default: what the suite is designed "
                            "for, 2 unless it says otherwise)")
    start.add_argument("--minutes", type=float, default=45.0, help="time budget of one episode (awake time)")
    start.add_argument("--tokens", type=int, default=5_000_000, help="cost-weighted token budget of one episode")
    start.add_argument("--model", default=None,
                       help="pin the inner agents' model, <provider>/<model> (default: each harness's own; "
                            "overrides saved value on --resume)")
    start.add_argument("--episode-reasoning-effort", choices=EFFORTS, default=None,
                       help="override inner-loop episode reasoning_effort (off/low/high/max; default: harness's own)")
    start.add_argument("--evolver-minutes", type=float, default=60.0)
    start.add_argument("--evolver-tokens", type=int, default=6_000_000)
    start.add_argument("--evolver-model", default=None,
                       help="the evolver's model, <provider>/<model> (default: deepseek-v4-pro; "
                            "overrides saved value on --resume)")
    start.add_argument("--evolver-models", default="",
                       help="optional comma-separated rotation ring of proposer models across generations/stages")
    start.add_argument("--method-research", choices=("internal", "supplied", "autonomous"), default="autonomous",
                       help="investigate external methods, use supplied methods, or use internal evidence")
    start.add_argument("--method-registry", help="host-approved method directory (or ECOGYM_METHOD_REGISTRY)")
    start.add_argument("--local-selection", choices=sel_policies, default=default_sel)
    start.add_argument("--concurrency", type=int, default=None,
                       help="episodes running at the same time (default 3; overrides saved value on --resume)")
    start.add_argument("--retries", type=int, default=1, help="reruns of an episode that never got a model reply")
    start.add_argument("--outage-minutes", type=float, default=120.0,
                       help="how long a round waits for a model service that stopped answering (0: stop at once)")
    start.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=False,
                       help="let the service resume the run if it stops for an outage or this process dies")
    start.add_argument("--deadline-unix", type=float, default=None,
                       help="optional host wall-clock deadline in Unix seconds for graceful wind-down "
                            "(overrides saved value on --resume)")
    start.add_argument("--holdout-verify-reserve-seconds", type=float, default=None,
                       help="seconds reserved before --deadline-unix for final holdout verification "
                            "(default 2400; overrides saved value on --resume)")
    start.add_argument("--auto-verify-on-finish", action=argparse.BooleanOptionalAction, default=None,
                       help="automatically run holdout verification when the run finishes "
                            "(off by default; overrides saved value on --resume)")
    start.add_argument("--check-adoptions", action=argparse.BooleanOptionalAction, default=False,
                       help="check each adoption on the training tasks' sealed validation period (off by default)")
    start.add_argument("--template-fast-track", action=argparse.BooleanOptionalAction, default=False,
                       help="evaluate pure template-only rounds deterministically without LLM agent episodes")
    start.add_argument("--auto-fast-track", action=argparse.BooleanOptionalAction, default=True,
                       help="do so by itself when the last round's agents kept their start template in 85%% of "
                            "their episodes, except in the last generation (on by default)")
    start.add_argument("--early-prune", action=argparse.BooleanOptionalAction, default=True,
                       help="prune clearly dominated candidates after replicate 0 when repeats >= 2 (on by default)")
    start.add_argument("--beam-width", type=int, default=1,
                       help="bounded Top-K elite frontier width (1-4); splits the fixed candidate budget across K "
                            "parents so each evolves independently without multiplying episodes")
    start.add_argument("--reuse-incumbent", action=argparse.BooleanOptionalAction, default=False,
                       help="reuse verified recent same-measurement incumbent episodes instead of re-running "
                            "incumbent every generation (off by default)")
    start.add_argument("--gen0-auto-repeats", action=argparse.BooleanOptionalAction, default=True,
                       help="expand Gen 0 repeats up to 4 when concurrency > 4 and concurrency >= tasks "
                            "(for <= 8 tasks) or concurrency >= 2 * tasks (on by default)")
    start.add_argument("--bootstrap-max-steps", type=int, default=3,
                       help="cold-start deterministic template bootstrap steps (0-10; 0 disables, default 3)")
    start.add_argument("--use-prior-runs", action=argparse.BooleanOptionalAction, default=False,
                       help="expose prior runs' candidates, archives, and notes to the evolver (off by default so "
                            "each run is independent)")
    start.add_argument("--relay-stages", type=int, default=1,
                       help="intra-generation mini-batch relay stages (1: off, 2-3: multi-stage relay); each stage "
                            f"needs {MIN_STAGE_MINUTES:g} of the evolver minutes, fewer stages run otherwise")
    start.add_argument("--relay-batch", type=int, default=0,
                       help="training tasks per relay stage (0: auto stratified ceil(tasks / relay_stages))")
    start.add_argument("--relay-candidates", type=int, default=0,
                       help="parallel candidates explored per relay stage (0: auto, reserves beam_width + 1 when "
                            "beam_width > 1 so Stage 2+ keeps all beam branches active)")
    start.add_argument("--force", action="store_true", help="--resume even though the ledger says it is running")
    start.add_argument("--label", default="")
    _add_model_tool_args(start)
    _add_timeout_args(start)
    _add_subcommand(evolves, "list", cmd_evolve_list, "evolution runs in the ledger", ledger=True)
    _add_subcommand(evolves, "show", cmd_evolve_show, "rounds, candidates and decisions of a run",
                    ledger=True).add_argument("run")
    check = _add_subcommand(evolves, "verify", cmd_evolve_verify,
                            "one-time verification on holdout tasks or a sealed period", ledger=True)
    check.add_argument("run")
    target = check.add_mutually_exclusive_group(required=True)
    target.add_argument("--holdout", action="store_true", help="run seed and final harness on the holdout tasks")
    target.add_argument("--sealed", choices=("validation", "final_test"),
                        help="re-judge their programs on a sealed period")
    check.add_argument("--allow-mixed-scope", action="store_true",
                       help="allow --sealed verification across mixed template_direct and agent_episode scopes")
    check.add_argument(
        "--force",
        action="store_true",
        help="for --holdout, reclaim orphaned running attempts or unstarted exposure claims from a dead VM",
    )
    check.add_argument("--concurrency", type=int, default=None,
                       help="for --holdout, override parallel holdout episode concurrency")
    for name, handler, text in (
        ("finish", cmd_evolve_finish,
         "end a stopped run where it is (its incumbent becomes the final version), to verify it"),
        ("check-adoptions", cmd_evolve_check_adoptions,
         "check each adoption not checked yet on the training tasks' sealed validation period"),
    ):
        sub = _add_subcommand(evolves, name, handler, text, ledger=True)
        sub.add_argument("run")
        sub.add_argument("--force", action="store_true", help="even though the ledger says it is running")
    register_method = evolves.add_parser("register-method", help="approve a reviewed local method implementation")
    register_method.set_defaults(handler=cmd_method_register)
    register_method.add_argument("--registry", type=Path, required=True)
    register_method.add_argument("method_id")
    register_method.add_argument("program", type=Path, help="reviewed directory containing predictor.py")
    register_method.add_argument("--source", required=True, help="canonical public source URL")
    register_method.add_argument("--license", required=True)
    register_method.add_argument("--revision", default="")
    register_method.add_argument("--summary", default="")


def build_parser() -> argparse.ArgumentParser:
    from .episodes.tools import DEFAULT_LOCAL_SELECTION, LOCAL_SELECTION_POLICIES

    parser = argparse.ArgumentParser(prog="ecogym", description="Ecological forecasting training ground")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, handler, help_text: str, *, task: bool = False, ledger: bool = False, method: bool = False):
        sub = _add_subcommand(commands, name, handler, help_text, ledger=ledger)
        if task:
            sub.add_argument("task", help="task id (see `ecogym list`)")
        if method:
            group = sub.add_mutually_exclusive_group(required=True)
            group.add_argument("--preset", help="seed method declared in the task card")
            group.add_argument("--genome", help="JSON or TOML file holding {solver, params}")
        return sub

    command("list", cmd_list, "datasets, tasks and solvers")
    command("describe", cmd_describe, "partitions, origins and baselines of a task", task=True)
    evaluate = command("evaluate", cmd_evaluate, "score a method on a development stage", task=True, method=True)
    evaluate.add_argument("--stage", default="model_selection", choices=("model_selection", "calibration_uq"))
    run = command("run", cmd_run, "run the arena from a seed method", task=True, ledger=True, method=True)
    run.add_argument("--proposer", default="sweep", choices=sorted(PROPOSERS))
    run.add_argument("--generations", type=int, default=3)
    run.add_argument("--candidates", type=int, default=4)
    run.add_argument("--seed", type=int, default=0, help="run seed (cohorts, random proposals)")
    run.add_argument("--max-step", type=float, default=0.15, help="trust region per coordinate")
    run.add_argument("--max-changes", type=int, default=3, help="coordinates an edit may change")
    run.add_argument("--option", action="append", default=[], metavar="KEY=VALUE",
                     help="proposer option, e.g. model=glm-5.3 (repeatable)")
    run.add_argument("--label", default="")
    command("runs", cmd_runs, "list runs in the ledger", ledger=True)
    for name, handler, text in (("show", cmd_show, "a run's folded record"),
                                ("replay", cmd_replay, "re-execute a run and compare its events")):
        command(name, handler, text, ledger=True).add_argument("run")
    seal_parser = command("seal", cmd_seal, "sealed evaluation of a run's final method", ledger=True)
    seal_parser.add_argument("run")
    seal_parser.add_argument("--stage", required=True, choices=("validation", "final_test"))
    seal_parser.add_argument("--label", default="")
    report = command("report", cmd_report, "static HTML report of a run", ledger=True)
    report.add_argument("run")
    report.add_argument("--out")
    command("verify", cmd_verify, "check the ledger hash chain", ledger=True)
    serve = command("serve", cmd_serve, "JSON API for the DSH plugin (DSH starts it)", ledger=True)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8850, help="0 lets the OS choose; the URL line reports it")
    serve.add_argument("--token", default=None,
                       help="bearer token for every API call (default $ECOGYM_SERVICE_TOKEN); required beyond loopback")
    serve.add_argument("--exit-with-stdin", action="store_true", help="shut down when stdin reaches end of file")
    serve.add_argument("--no-auto-resume", action="store_true",
                       help="never resume runs by itself")
    setup = command("setup", cmd_setup, "create the agent runtime (Python with the scientific stack)")
    setup.add_argument("--force", action="store_true", help="rebuild it")
    setup.add_argument("--with-models", action="store_true",
                       help="also create/update the isolated model-python runtime for predictive model tools")
    setup.add_argument("--profile", choices=("core", "gbdt", "tsfm", "tabfm", "all"), default="core",
                       help="model-python dependency profile when --with-models is set (default core)")
    setup.add_argument("--prefetch-weights", action=argparse.BooleanOptionalAction, default=False,
                       help="opt-in ablation: pre-download selected external HuggingFace model checkpoints "
                            "(default off; autonomous Mode B requires zero pre-downloaded weights)")

    _add_dsh_commands(commands)

    from .harness import EFFORTS

    episode = commands.add_parser("episode", help="agent episodes: a DSH agent solves a task, the judge scores it")
    episodes = episode.add_subparsers(dest="episode_command", required=True)
    run_ep = _add_subcommand(episodes, "run", cmd_episode_run, "run one sandboxed agent episode on a task", ledger=True)
    run_ep.add_argument("task", help="task id, or <task id>:<episode> for another episode of its dataset")
    run_ep.add_argument("--harness", default="seed", help="seed, a harness directory, or a stored digest prefix")
    run_ep.add_argument("--minutes", type=float, default=45.0, help="time budget (awake time)")
    run_ep.add_argument("--tokens", type=int, default=5_000_000,
                        help="token budget (cost-weighted: cached prompt tokens count a tenth)")
    run_ep.add_argument("--model", default=None,
                        help="override the harness model: <provider>/<model> or a DeepSeek model id")
    run_ep.add_argument("--reasoning-effort", choices=EFFORTS, default=None,
                        help="override episode reasoning_effort (off/low/high/max; default: harness's own)")
    run_ep.add_argument("--label", default="")
    run_ep.add_argument("--local-selection", choices=LOCAL_SELECTION_POLICIES, default=DEFAULT_LOCAL_SELECTION)
    run_ep.add_argument("--keep", action="store_true", help="keep the scratch workspace after the episode")
    _add_model_tool_args(run_ep)
    _add_timeout_args(run_ep)
    _add_subcommand(episodes, "list", cmd_episode_list, "episodes in the ledger", ledger=True)
    _add_subcommand(episodes, "show", cmd_episode_show, "an episode's events", ledger=True).add_argument("episode")

    command("suites", cmd_suites, "task suites: training and holdout tasks")
    command("models", cmd_models, "model routes the agents can use: DeepSeek and DSH's providers")
    _add_evolve_commands(commands, DEFAULT_LOCAL_SELECTION, LOCAL_SELECTION_POLICIES)

    harness = commands.add_parser("harness", help="inspect harness versions")
    harnesses = harness.add_subparsers(dest="harness_command", required=True)
    show = _add_subcommand(harnesses, "show", cmd_harness_show, "a harness's metadata and files")
    show.add_argument("harness", help="seed, a directory or a stored digest prefix")
    compare = _add_subcommand(harnesses, "diff", cmd_harness_diff, "unified diff between two harness versions")
    compare.add_argument("before")
    compare.add_argument("after")
    bundle = _add_subcommand(harnesses, "bundle", cmd_harness_bundle,
                             "bundle a harness version with its referenced model artifacts into a portable tar.gz")
    bundle.add_argument("harness", help="seed, a directory or a stored digest prefix")
    bundle.add_argument("-o", "--out", required=True, type=Path, help="output archive path (.tar.gz)")
    imp = _add_subcommand(harnesses, "import", cmd_harness_import,
                          "import a bundled harness archive and its verified model artifacts")
    imp.add_argument("archive", type=Path, help="bundle archive path (.tar.gz)")

    export = command("export", cmd_export, "training data: SFT threads, preference pairs, notes", ledger=True)
    export.add_argument("--out", required=True, help="output directory")
    export.add_argument("--min-score", type=float, default=0.0,
                        help="SFT only from episodes with an accepted submission scoring above this")
    export.add_argument("--all", action="store_true", help="export every session; filter later with meta")
    export.add_argument("--margin", type=float, default=0.02, help="smallest score gap of a preference pair")
    export.add_argument("--cross-prompt", action="store_true",
                        help="also pair episodes whose prompts differ (they carry rejected_prompt)")
    export.add_argument("--no-evolver", action="store_true", help="leave out evolver sessions")
    export.add_argument("--holdout-of", action="append", default=[], metavar="SUITE",
                        help="also leave out every episode on this suite's holdout tasks (repeatable)")

    expert = commands.add_parser("expert", help="expert questions, answers and notes")
    experts = expert.add_subparsers(dest="expert_command", required=True)
    _add_subcommand(experts, "list", cmd_expert_list, "open questions (--all: answered too) and notes",
                    ledger=True).add_argument("--all", action="store_true")
    reply = _add_subcommand(experts, "answer", cmd_expert_answer, "answer a question", ledger=True)
    reply.add_argument("question", help="question id, as shown by `ecogym expert list`")
    reply.add_argument("text")
    reply.add_argument("--by", default="")
    note = _add_subcommand(experts, "note", cmd_expert_note, "leave a note for every episode in a scope", ledger=True)
    note.add_argument("scope", help="* (all tasks), a dataset id, a task id or <task id>:<episode>")
    note.add_argument("text")
    note.add_argument("--by", default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    load_domains()
    try:
        if getattr(args, "task", None):
            task_spec(args.task)  # fail early with the list of known tasks
        return int(args.handler(args) or 0)
    except (KeyError, ValueError, PermissionError, FileNotFoundError, LookupError) as error:
        message = error.args[0] if isinstance(error, KeyError) and error.args else error
        print(f"ecogym: {message}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
