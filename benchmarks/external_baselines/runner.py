#!/usr/bin/env python3
"""Unified dual-mode benchmark orchestrator for EcologyRSI-DSH external baselines.

Provides one clean entrypoint for Google Colab notebooks and local terminals:
- ``--mode smoke`` (default): 1-3 min end-to-end verification on free Colab T4 across
  representative Track I (Foundation), Track II (R2 Scratch), and Track III (R3 Online)
  baselines on 1 episode/domain. Outputs strictly isolated into ``smoke_results/``.
- ``--mode standard``: Full reproducible experiment suite across all train + holdout tasks
  with atomic per-task checkpointing/resume (optimized for Colab T4/L4/A100; excludes
  slowest optional Chronos3/AutoML unless opted in).
- ``--mode full``: Complete suite including heavy optional TSFMs (``Chronos3_Small_*``)
  and optional multi-seed evaluation (recommended on Colab L4/A100).

Usage:
    python -m benchmarks.external_baselines.runner --mode smoke --domain all
    python -m benchmarks.external_baselines.runner --mode standard --domain microcosm --device cuda
    python -m benchmarks.external_baselines.runner --mode full --domain all --device cuda --results-dir /content/drive/MyDrive/ecogym_bench/results
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
for _cand in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _cand not in sys.path:
        sys.path.insert(0, _cand)

from benchmarks.external_baselines.data_fetch import (  # noqa: E402
    GREENHOUSE_DATASETS,
    GREENHOUSE_DATASETS_V2,
    is_synthetic_data_root,
    prepare_greenhouse_data,
    verify_microcosm_data,
)

DEFAULT_FULL_RESULTS_DIR = BENCH_DIR / "results"
DEFAULT_SMOKE_RESULTS_DIR = BENCH_DIR / "smoke_results"
DEFAULT_V2_RESULTS_DIR = BENCH_DIR / "results_v2_control"
DEFAULT_SMOKE_V2_RESULTS_DIR = BENCH_DIR / "smoke_results_v2"
DEFAULT_V2_DISJOINT_RESULTS_DIR = BENCH_DIR / "results_v2_control_disjoint"
DEFAULT_SMOKE_V2_DISJOINT_RESULTS_DIR = BENCH_DIR / "smoke_results_v2_disjoint"
SYNTHETIC_RUN_MARKER = ".synthetic_smoke_run.json"

SUITE_SCRIPTS: dict[str, Path] = {
    "microcosm_cpu": BENCH_DIR / "microcosm_cpu.py",
    "microcosm_gpu": BENCH_DIR / "microcosm_gpu.py",
    "greenhouse_cpu": BENCH_DIR / "greenhouse_cpu.py",
    "greenhouse_gpu": BENCH_DIR / "greenhouse_gpu.py",
}

# Deterministic / zero-shot baselines with zero cross-seed variance (run 1 seed under --smart-seeds).
DETERMINISTIC_METHODS: frozenset[str] = frozenset(
    {
        # Built-ins
        "naive",
        "recipe_seed",
        "recipe_seed_eq",
        "past_only_expert",
        "past_only_expert_equal_history",
        "expert",
        "expert_equal_history",
        # Greenhouse CPU deterministic / linear / statistical / EWMA
        "Anomaly-Ridge",
        "Control_Ridge",
        "DHR_TargetOnly",
        "DLinear_Proxy",
        "EWMA_Diurnal_StaticAR",
        "StatsForecast_MSTL_ARIMA",
        "Online_EW4d_AdaptiveAR",
        "Online_EWMA_Anomaly_Ridge",
        "Online_Control_Ridge",
        # Microcosm CPU deterministic / linear / kernel / EDM / mechanistic
        "Univar_AR1",
        "Pooled_Ridge",
        "Huber_a10",
        "SVR_RBF",
        "EDM_SMap",
        "MDR_SMap_EN",
        "MAR1_Gompertz_Pulse",
        "gLV_Abundance_Pulse",
        "PySINDy_Discrete_Pulse",
        # Zero-shot frozen-weight TSFMs (deterministic forecasts)
        "Chronos2_Univar",
        "Chronos2_Covariates",
        "Chronos2_FutureCov",
        "Chronos2_ActionMasked",
        "ChronosBolt_Base",
        "Chronos3_Small_Univar",
        "Chronos3_Small_Covariates",
        "Chronos3_Small_FutureCov",
        "Chronos3_Small_WeatherOnly",
        "Chronos3_Small_ActionMasked",
        "TimesFM25_Univar",
        "TimesFM25_XReg",
        "TimesFM25_XReg_Future",
        "TiRex2_Univar",
        "TiRex2_Multivar",
        "Online_Chronos2_BiasCal",
        "Online_Chronos2_Future_BiasCal",
        "Chronos2_ShortSeq_Control",
    }
)


def is_stochastic_method(method: str) -> bool:
    """Return True if ``method`` is stochastic/seeded and benefits from multi-seed runs."""
    return method not in DETERMINISTIC_METHODS


def _extract_script_method_tuples(script_path: Path) -> dict[str, tuple[str, ...]]:
    """Parse top-level ``*_METHODS`` string-tuple constants from a suite script via AST."""
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    env_tuples: dict[str, tuple[str, ...]] = {}

    def _eval_node(node: ast.AST) -> tuple[str, ...] | None:
        if isinstance(node, (ast.Tuple, ast.List)):
            items: list[str] = []
            for elt in node.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    items.append(elt.value)
                else:
                    return None
            return tuple(items)
        if isinstance(node, ast.Name) and node.id in env_tuples:
            return env_tuples[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if left is not None and right is not None:
                return left + right
        return None

    for stmt in tree.body:
        target_name: str | None = None
        val_node: ast.AST | None = None
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            target_name, val_node = stmt.target.id, stmt.value
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            target_name, val_node = stmt.targets[0].id, stmt.value
        if target_name and target_name.endswith(("_METHODS", "_METHODS_V2")) and val_node is not None:
            resolved = _eval_node(val_node)
            if resolved is not None:
                env_tuples[target_name] = resolved
    return env_tuples


def resolve_suite_mode_methods(
    suite_name: str,
    *,
    mode: str,
    protocol: str = "v1",
    include_chronos3: bool = False,
    include_automl: bool = False,
) -> list[str]:
    """Resolve the exact default method list a suite script runs for ``mode`` and ``protocol``."""
    tuples = _extract_script_method_tuples(SUITE_SCRIPTS[suite_name])
    is_v2 = str(protocol) in ("v2", "v2_disjoint")
    if suite_name == "greenhouse_cpu":
        if is_v2:
            if mode == "smoke":
                base = list(tuples.get("SMOKE_CPU_METHODS_V2", tuples.get("SMOKE_CPU_METHODS", ())))
            elif mode == "full":
                base = list(tuples.get("FULL_CPU_METHODS_V2", tuples.get("DEFAULT_CPU_METHODS_V2", ())))
            else:
                base = list(tuples.get("DEFAULT_CPU_METHODS_V2", ()))
        else:
            if mode == "smoke":
                base = list(tuples.get("SMOKE_CPU_METHODS", ()))
            elif mode == "full":
                base = list(tuples.get("FULL_CPU_METHODS", tuples.get("DEFAULT_CPU_METHODS", ())))
            else:
                base = list(tuples.get("DEFAULT_CPU_METHODS", ()))
        if mode != "smoke" and include_automl and "AutoGluon_TimeSeries" not in base:
            base.append("AutoGluon_TimeSeries")
        return base

    if suite_name == "greenhouse_gpu":
        if is_v2:
            if mode == "smoke":
                return list(tuples.get("SMOKE_GPU_METHODS_V2", tuples.get("SMOKE_GPU_METHODS", ())))
            if mode == "full":
                return list(tuples.get("FULL_GPU_METHODS_V2", tuples.get("DEFAULT_GPU_METHODS_V2", ())))
            base = list(tuples.get("DEFAULT_GPU_METHODS_V2", ()))
            if include_chronos3:
                for c3 in (
                    "Chronos3_Small_Univar",
                    "Chronos3_Small_FutureCov",
                    "Chronos3_Small_WeatherOnly",
                    "Chronos3_Small_ActionMasked",
                ):
                    if c3 not in base:
                        base.append(c3)
            return base
        if mode == "smoke":
            return list(tuples.get("SMOKE_GPU_METHODS", ()))
        if mode == "full":
            return list(tuples.get("FULL_GPU_METHODS", tuples.get("ALL_GPU_METHODS", tuples.get("DEFAULT_GPU_METHODS", ()))))
        base = list(tuples.get("DEFAULT_GPU_METHODS", ()))
        if include_chronos3:
            for c3 in ("Chronos3_Small_Univar", "Chronos3_Small_Covariates"):
                if c3 not in base:
                    base.append(c3)
        return base

    if suite_name == "microcosm_cpu":
        if is_v2:
            key = "SMOKE_CPU_METHODS_V2" if mode == "smoke" else "DEFAULT_CPU_METHODS_V2"
            fallback = "SMOKE_CPU_METHODS" if mode == "smoke" else "DEFAULT_CPU_METHODS"
            base = list(tuples.get(key, tuples.get(fallback, ())))
        else:
            base = list(tuples.get("SMOKE_CPU_METHODS" if mode == "smoke" else "DEFAULT_CPU_METHODS", ()))
        if mode != "smoke" and include_automl and "AutoGluon_Tabular_Pooled" not in base:
            base.append("AutoGluon_Tabular_Pooled")
        return base

    if suite_name == "microcosm_gpu":
        if is_v2:
            key = "SMOKE_GPU_METHODS_V2" if mode == "smoke" else "DEFAULT_GPU_METHODS_V2"
            fallback = "SMOKE_GPU_METHODS" if mode == "smoke" else "DEFAULT_GPU_METHODS"
            return list(tuples.get(key, tuples.get(fallback, ())))
        return list(tuples.get("SMOKE_GPU_METHODS" if mode == "smoke" else "DEFAULT_GPU_METHODS", ()))

    return []


def split_methods_for_smart_seeds(methods: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split ``methods`` into ``(deterministic_methods, stochastic_methods)`` preserving order."""
    det = [m for m in methods if not is_stochastic_method(m)]
    stoch = [m for m in methods if is_stochastic_method(m)]
    return det, stoch


def _detect_gpu_available(python_exe: str = sys.executable) -> dict[str, Any]:
    """Detect CUDA / MPS availability in ``python_exe`` without failing if torch is absent."""
    fallback: dict[str, Any] = {
        "cuda": False,
        "mps": False,
        "device": "cpu",
        "name": None,
        "vram_gb": None,
        "sm": None,
    }
    try:
        same_exe = Path(python_exe).resolve() == Path(sys.executable).resolve()
    except OSError:
        same_exe = str(python_exe) == str(sys.executable)

    if not same_exe:
        probe_src = (
            "import json, os\n"
            "os.environ.setdefault('MPLBACKEND', 'Agg')\n"
            "out = {'cuda': False, 'mps': False, 'device': 'cpu', 'name': None, 'vram_gb': None, 'sm': None}\n"
            "try:\n"
            "    import torch\n"
            "    if torch.cuda.is_available():\n"
            "        props = torch.cuda.get_device_properties(0)\n"
            "        out = {'cuda': True, 'mps': False, 'device': 'cuda', 'name': str(props.name), "
            "'vram_gb': round(float(props.total_memory) / (1024**3), 2), 'sm': [int(props.major), int(props.minor)]}\n"
            "    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():\n"
            "        out = {'cuda': False, 'mps': True, 'device': 'mps', 'name': 'Apple MPS', 'vram_gb': None, 'sm': None}\n"
            "except Exception:\n"
            "    pass\n"
            "print(json.dumps(out))\n"
        )
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        try:
            proc = subprocess.run([python_exe, "-c", probe_src], env=env, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and proc.stdout.strip():
                return dict(json.loads(proc.stdout.strip().splitlines()[-1]))
        except Exception:
            pass
        return fallback

    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "cuda": True,
                "mps": False,
                "device": "cuda",
                "name": str(props.name),
                "vram_gb": round(float(props.total_memory) / (1024**3), 2),
                "sm": [int(props.major), int(props.minor)],
            }
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return {"cuda": False, "mps": True, "device": "mps", "name": "Apple MPS", "vram_gb": None, "sm": None}
    except Exception:
        pass
    return fallback


def _parse_seed_tokens(seeds: str | Sequence[str] | None) -> list[str]:
    """Normalize ``--seeds`` input (supporting ``'0,1'``, ``['0,1']``, or ``['0', '1']``)."""
    if seeds is None:
        return []
    raw_items = [seeds] if isinstance(seeds, str) else list(seeds)
    tokens: list[str] = []
    for item in raw_items:
        for part in str(item).split(","):
            tok = part.strip()
            if tok:
                int(tok)  # validate integer seed early
                if tok not in tokens:
                    tokens.append(tok)
    return tokens


def _normalize_method_tokens(methods: Sequence[str] | None) -> list[str]:
    if not methods:
        return []
    out: list[str] = []
    for item in methods:
        for part in str(item).split(","):
            tok = part.strip()
            if tok and tok not in out:
                out.append(tok)
    return out


def _script_supported_methods(script_path: Path, python_exe: str) -> list[str]:
    """Query ``--list-methods`` from a suite script so runner routes ``--methods`` per suite."""
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT / 'src'}:" + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [python_exe, str(script_path), "--list-methods"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    methods: list[str] = []
    for line in (proc.stdout or "").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "[")):
            continue
        tok = stripped.split()[0]
        if tok not in methods:
            methods.append(tok)
    return methods


def _script_supported_flags(script_path: Path, python_exe: str) -> set[str]:
    """Inspect ``--help`` once so runner only passes flags supported by each suite script."""
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT / 'src'}:" + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [python_exe, str(script_path), "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    flags: set[str] = set()
    for token in text.split():
        cleaned = token.strip(",[]()|")
        if cleaned.startswith("--"):
            flags.add(cleaned.split("=", 1)[0])
    return flags


def _build_suite_command(
    suite_name: str,
    *,
    python_exe: str,
    mode: str,
    results_dir: Path,
    data_root: Path | None,
    device: str,
    n_jobs: int,
    seed: int,
    seeds: str | Sequence[str] | None,
    methods: Sequence[str] | None,
    include_chronos3: bool,
    include_automl: bool,
    n_folds: int | None,
    force_gpu_sciml: bool,
    force: bool,
    protocol: str = "v1",
    probe_sample_size: int | None = None,
) -> list[str]:
    script = SUITE_SCRIPTS[suite_name]
    supported = _script_supported_flags(script, python_exe)
    cmd = [python_exe, "-u", str(script), "--results-dir", str(results_dir)]

    if "--protocol" in supported:
        cmd.extend(["--protocol", str(protocol)])
    if probe_sample_size is not None and "--probe-sample-size" in supported:
        cmd.extend(["--probe-sample-size", str(int(probe_sample_size))])
    if "--mode" in supported:
        cmd.extend(["--mode", mode])
    if data_root is not None and "--data-root" in supported:
        cmd.extend(["--data-root", str(data_root)])
    if suite_name.endswith("_gpu") and "--device" in supported:
        cmd.extend(["--device", device])
    if suite_name.endswith("_cpu") and "--n-jobs" in supported:
        cmd.extend(["--n-jobs", str(n_jobs)])
    if n_folds is not None and "--n-folds" in supported:
        cmd.extend(["--n-folds", str(n_folds)])
    if force_gpu_sciml and "--force-gpu-sciml" in supported:
        cmd.append("--force-gpu-sciml")
    if "--seed" in supported:
        cmd.extend(["--seed", str(seed)])
    seed_tokens = _parse_seed_tokens(seeds)
    if seed_tokens and "--seeds" in supported:
        cmd.extend(["--seeds", *seed_tokens])
    if methods and "--methods" in supported:
        cmd.extend(["--methods", *methods])
    if (include_chronos3 or mode == "full") and "--include-chronos3" in supported:
        cmd.append("--include-chronos3")
    if include_automl and "--include-automl" in supported:
        cmd.append("--include-automl")
    if force and "--force" in supported:
        cmd.append("--force")
    return cmd


def _run_step(
    label: str,
    cmd: list[str],
    *,
    env: dict[str, str],
    dry_run: bool = False,
) -> dict[str, Any]:
    print(f"\n[runner] >>> {label}", flush=True)
    print(f"[runner] cmd: {' '.join(cmd)}", flush=True)
    if dry_run:
        return {"label": label, "cmd": cmd, "status": "dry_run", "rc": 0, "wall_seconds": 0.0}
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
    dt = round(time.monotonic() - t0, 2)
    status = "ok" if proc.returncode == 0 else "error"
    print(f"[runner] <<< {label}: status={status} rc={proc.returncode} ({dt:.1f}s)", flush=True)
    return {"label": label, "cmd": cmd, "status": status, "rc": int(proc.returncode), "wall_seconds": dt}


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    python_exe = args.python_exe or sys.executable
    mode = str(args.mode)
    domain = str(args.domain)
    protocol = str(getattr(args, "protocol", "v1"))
    raw_probe_sample_size = getattr(args, "probe_sample_size", None)
    probe_sample_size = (
        int(raw_probe_sample_size)
        if raw_probe_sample_size is not None
        else (32 if protocol in ("v2", "v2_disjoint") else None)
    )

    # Isolate smoke outputs strictly away from canonical results/, results_v2_control/, and results_v2_control_disjoint/
    if args.results_dir is not None:
        results_dir = args.results_dir.expanduser().resolve()
    elif protocol == "v2_disjoint":
        results_dir = (
            DEFAULT_SMOKE_V2_DISJOINT_RESULTS_DIR if mode == "smoke" else DEFAULT_V2_DISJOINT_RESULTS_DIR
        ).resolve()
    elif protocol == "v2":
        results_dir = (DEFAULT_SMOKE_V2_RESULTS_DIR if mode == "smoke" else DEFAULT_V2_RESULTS_DIR).resolve()
    else:
        results_dir = (DEFAULT_SMOKE_RESULTS_DIR if mode == "smoke" else DEFAULT_FULL_RESULTS_DIR).resolve()

    if mode == "smoke" and results_dir in (
        DEFAULT_FULL_RESULTS_DIR.resolve(),
        DEFAULT_V2_RESULTS_DIR.resolve(),
        DEFAULT_V2_DISJOINT_RESULTS_DIR.resolve(),
    ):
        raise ValueError(
            "Refusing to run --mode smoke into canonical results/, results_v2_control/, or results_v2_control_disjoint/. "
            "Use the default smoke_results[_v2|_v2_disjoint]/ directory or pass an explicit separate --results-dir."
        )

    plots_dir = (args.plots_dir.expanduser().resolve() if args.plots_dir else results_dir / "plots")
    if not args.dry_run:
        results_dir.mkdir(parents=True, exist_ok=True)

    # Hardware probe & GPU execution policy
    hw_probe = _detect_gpu_available(python_exe)
    req_dev = str(args.device)
    if req_dev == "auto":
        eff_device = hw_probe["device"]
        run_gpu = (not args.skip_gpu) and (hw_probe["cuda"] or hw_probe["mps"] or args.run_gpu_on_cpu)
    elif req_dev == "cpu":
        eff_device = "cpu"
        run_gpu = (not args.skip_gpu) and bool(args.run_gpu_on_cpu)
    else:
        eff_device = req_dev
        run_gpu = not args.skip_gpu

    run_cpu = not args.skip_cpu
    print(
        f"[runner] protocol={protocol} | mode={mode} | domain={domain} | device={eff_device} "
        f"(gpu={hw_probe.get('name') or 'none'}, vram={hw_probe.get('vram_gb')}GB) | "
        f"run_cpu={run_cpu} run_gpu={run_gpu} | results_dir={results_dir}",
        flush=True,
    )
    if not run_gpu and not args.skip_gpu:
        print(
            "[runner] NOTE: No CUDA/MPS accelerator detected; skipping GPU suites "
            "(switch Colab runtime to T4/L4/A100 GPU or pass --run-gpu-on-cpu).",
            flush=True,
        )

    # Data verification & staging (Three-Tier data strategy)
    data_report: dict[str, Any] = {}
    resolved_gh_data_root: Path | None = args.data_root.expanduser().resolve() if args.data_root else None
    used_synthetic_smoke = False

    if domain in ("all", "microcosm"):
        mc_info = verify_microcosm_data(protocol=protocol)
        data_report["microcosm"] = mc_info
        if not mc_info["ok"]:
            raise FileNotFoundError(f"Bundled microcosm data check failed: {mc_info}")

    if domain in ("all", "greenhouse"):
        allow_syn = bool(args.allow_synthetic_smoke and mode == "smoke")
        if args.allow_synthetic_smoke and mode != "smoke":
            raise ValueError("--allow-synthetic-smoke is permitted ONLY with --mode smoke.")
        gh_datasets = GREENHOUSE_DATASETS_V2 if protocol in ("v2", "v2_disjoint") else GREENHOUSE_DATASETS
        gh_info = prepare_greenhouse_data(
            data_root=resolved_gh_data_root,
            datasets=gh_datasets,
            archive_path=args.agc_archive,
            download_agc=bool(args.download_agc),
            allow_synthetic_smoke=allow_syn,
            synthetic_out=(results_dir / "_synthetic_greenhouse_data") if allow_syn else None,
        )
        data_report["greenhouse"] = gh_info
        if not gh_info["ok"]:
            raise FileNotFoundError(f"Greenhouse data unavailable: {gh_info.get('error')}")
        resolved_gh_data_root = Path(gh_info["data_root"]).resolve()
        used_synthetic_smoke = bool(gh_info.get("synthetic_smoke") or is_synthetic_data_root(resolved_gh_data_root))
        if used_synthetic_smoke and mode != "smoke":
            raise ValueError(
                f"Refusing to run --mode {mode} against synthetic smoke data root {resolved_gh_data_root}."
            )
        if used_synthetic_smoke and not args.dry_run:
            marker_payload = {
                "synthetic_smoke": True,
                "mode": mode,
                "data_root": str(resolved_gh_data_root),
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            (results_dir / SYNTHETIC_RUN_MARKER).write_text(json.dumps(marker_payload, indent=2) + "\n", encoding="utf-8")

    # Build ordered suite list
    suites_to_run: list[str] = []
    if domain in ("all", "microcosm"):
        if run_cpu:
            suites_to_run.append("microcosm_cpu")
        if run_gpu:
            suites_to_run.append("microcosm_gpu")
    if domain in ("all", "greenhouse"):
        if run_cpu:
            suites_to_run.append("greenhouse_cpu")
        if run_gpu:
            suites_to_run.append("greenhouse_gpu")

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT / 'src'}:" + env.get("PYTHONPATH", "")
    if resolved_gh_data_root is not None:
        env["ECOGYM_DATA_ROOT"] = str(resolved_gh_data_root)

    # Validate & route --methods per suite using each suite's live --list-methods roster.
    requested_methods = _normalize_method_tokens(args.methods)
    suite_method_routing: dict[str, list[str] | None] = {s: None for s in suites_to_run}
    if requested_methods:
        suite_rosters: dict[str, list[str]] = {
            s: _script_supported_methods(SUITE_SCRIPTS[s], python_exe) for s in suites_to_run
        }
        all_active_known: set[str] = set().union(*suite_rosters.values()) if suite_rosters else set()
        unknown = [m for m in requested_methods if m not in all_active_known]
        if unknown:
            # Give a targeted hint if an unknown method belongs to a skipped GPU/CPU suite.
            inactive_suites = [s for s in SUITE_SCRIPTS if s not in suites_to_run]
            hint = ""
            for s in inactive_suites:
                inactive_roster = set(_script_supported_methods(SUITE_SCRIPTS[s], python_exe))
                in_inactive = [m for m in unknown if m in inactive_roster]
                if in_inactive:
                    hint = (
                        f" Note: {in_inactive} belong(s) to inactive suite '{s}' "
                        "(check --domain, --run-gpu-on-cpu, or --skip-cpu/--skip-gpu)."
                    )
                    break
            raise ValueError(
                f"Unknown --methods {unknown} for active suites {suites_to_run}.{hint}"
            )
        routed_suites: list[str] = []
        for s in suites_to_run:
            roster_set = set(suite_rosters[s])
            matched = [m for m in requested_methods if m in roster_set]
            if matched:
                suite_method_routing[s] = matched
                routed_suites.append(s)
            else:
                print(f"[runner] Skipping suite {s}: none of --methods {requested_methods} belong to it.", flush=True)
        suites_to_run = routed_suites

    steps: list[dict[str, Any]] = []
    had_error = False
    t_all = time.monotonic()

    seed_tokens = _parse_seed_tokens(args.seeds)
    smart_seeds_enabled = bool(getattr(args, "smart_seeds", True))
    smart_seeds_active = smart_seeds_enabled and len(seed_tokens) > 1
    primary_seed = int(seed_tokens[0]) if seed_tokens else int(args.seed)

    if smart_seeds_active:
        print(
            f"[runner] Smart multi-seed routing ACTIVE: deterministic/zero-shot methods -> seed=[{primary_seed}]; "
            f"stochastic/seeded methods -> seeds={seed_tokens} (pass --all-methods-multiseed to disable).",
            flush=True,
        )

    for suite_name in suites_to_run:
        if smart_seeds_active:
            target_methods = (
                list(suite_method_routing[suite_name])
                if suite_method_routing[suite_name] is not None
                else resolve_suite_mode_methods(
                    suite_name,
                    mode=mode,
                    protocol=protocol,
                    include_chronos3=args.include_chronos3,
                    include_automl=args.include_automl,
                )
            )
            det_methods, stoch_methods = split_methods_for_smart_seeds(target_methods)
            sub_passes: list[tuple[str, list[str], list[str] | None]] = []
            if det_methods:
                sub_passes.append((f"{mode}, deterministic 1-seed", det_methods, None))
            if stoch_methods:
                sub_passes.append((f"{mode}, stochastic {len(seed_tokens)}-seed", stoch_methods, seed_tokens))
            if not sub_passes:
                sub_passes.append((mode, suite_method_routing[suite_name] or [], seed_tokens))

            for pass_desc, pass_methods, pass_seeds in sub_passes:
                cmd = _build_suite_command(
                    suite_name,
                    python_exe=python_exe,
                    mode=mode,
                    results_dir=results_dir,
                    data_root=resolved_gh_data_root if suite_name.startswith("greenhouse") else None,
                    device=eff_device,
                    n_jobs=args.n_jobs,
                    seed=primary_seed,
                    seeds=pass_seeds,
                    methods=pass_methods if pass_methods else None,
                    include_chronos3=args.include_chronos3,
                    include_automl=args.include_automl,
                    n_folds=args.n_folds,
                    force_gpu_sciml=args.force_gpu_sciml,
                    force=args.force,
                    protocol=protocol,
                    probe_sample_size=probe_sample_size,
                )
                res = _run_step(f"Suite: {suite_name} ({pass_desc})", cmd, env=env, dry_run=args.dry_run)
                steps.append(res)
                if res["rc"] != 0:
                    had_error = True
        else:
            cmd = _build_suite_command(
                suite_name,
                python_exe=python_exe,
                mode=mode,
                results_dir=results_dir,
                data_root=resolved_gh_data_root if suite_name.startswith("greenhouse") else None,
                device=eff_device,
                n_jobs=args.n_jobs,
                seed=primary_seed,
                seeds=seed_tokens if seed_tokens else None,
                methods=suite_method_routing[suite_name],
                include_chronos3=args.include_chronos3,
                include_automl=args.include_automl,
                n_folds=args.n_folds,
                force_gpu_sciml=args.force_gpu_sciml,
                force=args.force,
                protocol=protocol,
                probe_sample_size=probe_sample_size,
            )
            res = _run_step(f"Suite: {suite_name} ({mode})", cmd, env=env, dry_run=args.dry_run)
            steps.append(res)
            if res["rc"] != 0:
                had_error = True

    summary_json = results_dir / "benchmark_summary.json"
    summary_md = results_dir / "BENCHMARK_SUMMARY.md"

    if not args.skip_aggregate:
        agg_cmd = [
            python_exe,
            "-u",
            "-m",
            "benchmarks.external_baselines.aggregate",
            "--protocol",
            protocol,
            "--results-dir",
            str(results_dir),
            "--output-md",
            str(summary_md),
            "--output-json",
            str(summary_json),
        ]
        res = _run_step("Aggregate Four-Track Summary", agg_cmd, env=env, dry_run=args.dry_run)
        steps.append(res)
        if res["rc"] != 0:
            had_error = True

    if not args.skip_plots and not args.skip_aggregate:
        plot_cmd = [
            python_exe,
            "-u",
            str(BENCH_DIR / "plot_benchmarks.py"),
            "--summary-json",
            str(summary_json),
            "--out-dir",
            str(plots_dir),
            "--lang",
            args.plot_lang,
        ]
        res = _run_step("Generate Diagnostic Plots", plot_cmd, env=env, dry_run=args.dry_run)
        steps.append(res)
        if res["rc"] != 0:
            had_error = True

    manifest = {
        "ok": not had_error,
        "protocol": protocol,
        "mode": mode,
        "domain": domain,
        "device": eff_device,
        "smart_seeds_active": smart_seeds_active,
        "hardware_probe": hw_probe,
        "synthetic_smoke": used_synthetic_smoke,
        "results_dir": str(results_dir),
        "summary_md": str(summary_md),
        "summary_json": str(summary_json),
        "plots_dir": str(plots_dir),
        "data_report": data_report,
        "total_wall_seconds": round(time.monotonic() - t_all, 2),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "steps": steps,
    }
    if not args.dry_run:
        (results_dir / "_run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n[runner] DONE ok={manifest['ok']} | total={manifest['total_wall_seconds']:.1f}s | "
        f"summary={summary_md}",
        flush=True,
    )
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unified EcologyRSI-DSH external baseline runner (Colab & local).")
    p.add_argument(
        "--protocol",
        choices=("v1", "v2", "v2_disjoint"),
        default="v1",
        help=(
            "v1 (historical ecogym.external_baseline/2 -> results/), "
            "v2 (legacy @1 Control World Model -> results_v2_control/), or "
            "v2_disjoint (@2 physically well-disjoint Control World Model -> results_v2_control_disjoint/)."
        ),
    )
    p.add_argument(
        "--probe-sample-size",
        type=int,
        default=None,
        help="Optional counterfactual probe origin sample size override for v2 protocol (default: 32 on v2/v2_disjoint, matching ecogym).",
    )
    p.add_argument(
        "--mode",
        choices=("smoke", "standard", "full"),
        default="smoke",
        help="smoke (1-3m T4 verification -> smoke_results/), standard (full core), full (+Chronos3_Small).",
    )
    p.add_argument("--domain", choices=("microcosm", "greenhouse", "all"), default="all")
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p.add_argument("--results-dir", type=Path, default=None, help="Output directory (defaults to smoke_results/ or results/).")
    p.add_argument("--plots-dir", type=Path, default=None, help="Output directory for PNG charts (default: <results-dir>/plots).")
    p.add_argument("--data-root", type=Path, default=None, help="ECOGYM_DATA_ROOT containing greenhouse/agc_* CSVs.")
    p.add_argument("--agc-archive", type=Path, default=None, help="Optional uploaded ecogym_agc_data.tar.gz or .zip.")
    p.add_argument("--download-agc", action="store_true", help="Auto-download real AGC 2018/2019 from 4TU.ResearchData if absent.")
    p.add_argument("--allow-synthetic-smoke", action="store_true", help="In --mode smoke ONLY, build Tier 3 synthetic greenhouse fixture if real AGC CSVs are absent.")
    p.add_argument("--n-jobs", type=int, default=max(1, min(os.cpu_count() or 1, 8)), help="CPU worker threads (default: min(cpus, 8)).")
    p.add_argument("--n-folds", type=int, default=None, help="Optional CV fold count override forwarded to suites supporting --n-folds.")
    p.add_argument("--force-gpu-sciml", action="store_true", help="Force GPU execution for tiny-tensor microcosm SciML models.")
    p.add_argument("--seed", type=int, default=0, help="Primary random seed (default: 0).")
    p.add_argument(
        "--seeds",
        nargs="+",
        default=None,
        help="Optional multi-seed list (accepts both '0,1,2' and '0 1 2').",
    )
    smart_group = p.add_mutually_exclusive_group()
    smart_group.add_argument(
        "--smart-seeds",
        dest="smart_seeds",
        action="store_true",
        default=True,
        help="When multiple --seeds are given, run deterministic/zero-shot models once and stochastic/seeded models across all seeds [default].",
    )
    smart_group.add_argument(
        "--all-methods-multiseed",
        dest="smart_seeds",
        action="store_false",
        help="Force EVERY method (including deterministic/zero-shot models) to run across all --seeds.",
    )
    p.add_argument("--methods", nargs="+", default=None, help="Optional subset of method names routed to matching suites.")
    p.add_argument("--include-chronos3", action="store_true", help="Include Chronos3_Small_* in standard mode.")
    p.add_argument("--include-automl", action="store_true", help="Include optional AutoGluon baselines.")
    p.add_argument("--skip-cpu", action="store_true", help="Skip CPU baseline scripts.")
    p.add_argument("--skip-gpu", action="store_true", help="Skip GPU baseline scripts.")
    p.add_argument("--run-gpu-on-cpu", action="store_true", help="Run GPU scripts even when no CUDA/MPS GPU is present.")
    p.add_argument("--skip-aggregate", action="store_true", help="Skip aggregate.py summary generation.")
    p.add_argument("--skip-plots", action="store_true", help="Skip plot_benchmarks.py chart generation.")
    p.add_argument("--plot-lang", choices=("auto", "en", "zh"), default="auto")
    p.add_argument("--force", action="store_true", help="Recompute even if completed JSONs already exist.")
    p.add_argument("--python", dest="python_exe", default=None, help="Override Python interpreter for subprocesses.")
    p.add_argument("--dry-run", action="store_true", help="Print planned commands without running them.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    manifest = run_benchmark(args)
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
    return 0 if manifest["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
