#!/usr/bin/env python3
"""Google Colab & Google Drive orchestration helper for EcologyRSI-DSH external baselines.

Owned by `colab-ops`. Uses the official `google-colab-cli` (`colab`) to provision
Colab CPU and GPU runtimes, stage repository code + AGC CSV data, install baseline
dependencies without clobbering Colab's CUDA PyTorch, run the CPU/GPU baseline
suites, capture verified hardware telemetry, pull result JSONs back into
`benchmarks/external_baselines/results/`, and release Colab VMs cleanly.

Also provides a `drive-scan` helper wrapping the `gdrive` CLI (once signed in) to
locate existing AGC CSVs, Colab notebooks, and V9 evolution backups
(`evo:34c1dafba48d` microcosm, `evo:b01313f21b48` greenhouse).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "benchmarks" / "external_baselines"
DEFAULT_RESULTS_DIR = BENCH_DIR / "results"
DEFAULT_RESULTS_DIR_V2 = BENCH_DIR / "results_v2_control"
DEFAULT_SMOKE_RESULTS_DIR_V2 = BENCH_DIR / "smoke_results_v2"
DEFAULT_RESULTS_DIR_V2_DISJOINT = BENCH_DIR / "results_v2_control_disjoint"
DEFAULT_SMOKE_RESULTS_DIR_V2_DISJOINT = BENCH_DIR / "smoke_results_v2_disjoint"
DEFAULT_LOCAL_DATA_ROOT = Path.home() / ".ecologyrsi-dsh" / "data"
REMOTE_WORK_ROOT = "/content/ecogym_bench"
REMOTE_DATA_ROOT = "/content/ecogym_data"
REMOTE_RESULTS_DIR = "/content/ecogym_results"
REMOTE_RESULTS_DIR_V2 = "/content/ecogym_results_v2"
REMOTE_RESULTS_DIR_V2_DISJOINT = "/content/ecogym_results_v2_disjoint"

CPU_BASE_PACKAGES = [
    "pandas>=2.0",
    "scipy>=1.11",
    "scikit-learn>=1.6,<1.10",
    "lightgbm>=4.0",
    "xgboost>=2.0",
    "catboost>=1.2",
    "statsforecast>=1.7",
    "pysindy>=1.7",
    "matplotlib>=3.8",
]

GPU_CORE_PACKAGES = [
    "pandas>=2.0",
    "scipy>=1.11",
    "scikit-learn>=1.6,<1.10",
    "lightgbm>=4.0",
    "xgboost>=2.0",
    "catboost>=1.2",
    "statsforecast>=1.7",
    "pysindy>=1.7",
    "matplotlib>=3.8",
    "chronos-forecasting>=3.0",
    "tabicl>=0.1",
    "pytabkit>=1.4",
    "tabm>=0.0.2",
    "huggingface-hub>=0.24",
]

# Best-effort optional GPU packages installed individually so version conflicts
# never break the core GPU stack. Note: install `timesfm[torch,xreg]` (v2.5 torch + XReg),
# `tirex-2` (never v1 `tirex-ts`, to prevent mislabeling v1 as TiRex2), and `tabpfn`
# (enabling open-weights Apache-2.0 TabPFNv2_Pooled with zero HF_TOKEN).
GPU_OPTIONAL_PACKAGES = [
    "timesfm[torch,xreg]",
    "tirex-2",
    "tabpfn",
]

SCRIPT_MAP = {
    "microcosm_cpu": "benchmarks/external_baselines/microcosm_cpu.py",
    "greenhouse_cpu": "benchmarks/external_baselines/greenhouse_cpu.py",
    "microcosm_gpu": "benchmarks/external_baselines/microcosm_gpu.py",
    "greenhouse_gpu": "benchmarks/external_baselines/greenhouse_gpu.py",
}


def _colab_bin() -> str:
    found = shutil.which("colab")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "colab"
    if candidate.exists():
        return str(candidate)
    raise RuntimeError(
        "google-colab-cli (`colab`) not found on PATH or ~/.local/bin/colab. "
        "Install with `uv tool install google-colab-cli`."
    )


def _build_env(proxy: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    if proxy:
        env["HTTP_PROXY"] = proxy
        env["HTTPS_PROXY"] = proxy
        env["http_proxy"] = proxy
        env["https_proxy"] = proxy
        env.pop("ALL_PROXY", None)
        env.pop("all_proxy", None)
    return env


def _colab_cmd(
    *args: str,
    config_path: str | None = None,
    auth: str | None = None,
) -> list[str]:
    cmd = [_colab_bin()]
    if config_path:
        cmd.extend(["--config", config_path])
    if auth:
        cmd.extend(["--auth", auth])
    cmd.extend(args)
    return cmd


def _run(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    input_text: str | None = None,
    capture: bool = False,
    check: bool = True,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        input=input_text,
        stdin=subprocess.DEVNULL if input_text is None else None,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=True,
        env=env,
        check=check,
        timeout=timeout,
    )


def build_code_tarball(out_path: Path) -> Path:
    """Create a minimal code tarball containing src/, benchmarks/external_baselines/, and packaging metadata."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    include_files = ["pyproject.toml", "MANIFEST.in", "LICENSE", "NOTICE", "README.md"]
    include_dirs = ["src", "benchmarks/external_baselines"]
    skip_parts = {
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "results",
        "results_v2_control",
        "results_v2_control_disjoint",
        "smoke_results",
        "smoke_results_v2",
        "smoke_results_v2_disjoint",
        ".tasks",
        "_synthetic_greenhouse_data",
        ".DS_Store",
    }

    with tarfile.open(out_path, "w:gz") as tf:
        for rel in include_files:
            p = REPO_ROOT / rel
            if p.exists():
                tf.add(p, arcname=rel)
        for rel_dir in include_dirs:
            base = REPO_ROOT / rel_dir
            if not base.exists():
                continue
            for root, dirs, files in os.walk(base):
                dirs[:] = [d for d in dirs if d not in skip_parts]
                for fname in files:
                    if fname in skip_parts or fname.endswith((".pyc", ".pyo", ".tar.gz", ".zip")):
                        continue
                    fp = Path(root) / fname
                    arc = fp.relative_to(REPO_ROOT).as_posix()
                    tf.add(fp, arcname=arc)
    return out_path


def build_agc_data_tarball(data_root: Path, out_path: Path) -> Path:
    """Create a slim AGC greenhouse CSV tarball excluding _archives/ and *.pdf."""
    gh_dir = data_root / "greenhouse"
    if not gh_dir.exists():
        raise FileNotFoundError(f"Greenhouse data directory not found: {gh_dir}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    datasets = ["agc_cucumber_2018", "agc_tomato_2019"]
    with tarfile.open(out_path, "w:gz") as tf:
        for ds in datasets:
            ds_dir = gh_dir / ds
            if not ds_dir.exists():
                raise FileNotFoundError(f"Missing AGC dataset directory: {ds_dir}")
            for root, dirs, files in os.walk(ds_dir):
                dirs[:] = [d for d in dirs if d not in {"_archives", "__pycache__", ".DS_Store"}]
                for fname in files:
                    if fname.startswith(".") or fname.lower().endswith((".pdf", ".zip")):
                        continue
                    fp = Path(root) / fname
                    arc = Path("greenhouse") / fp.relative_to(gh_dir)
                    tf.add(fp, arcname=arc.as_posix())
    return out_path


def colab_exec_python(
    session: str,
    code: str,
    *,
    env: dict[str, str] | None = None,
    config_path: str | None = None,
    auth: str | None = None,
    remote_env: dict[str, str] | None = None,
    timeout_idle: float = 0.0,
    capture: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    args = ["exec", "-s", session, "--timeout", str(timeout_idle)]
    if remote_env:
        for k, v in remote_env.items():
            args.extend(["--env", f"{k}={v}"])
    cmd = _colab_cmd(*args, config_path=config_path, auth=auth)
    return _run(cmd, env=env, input_text=code, capture=capture, check=check)


def cmd_check(args: argparse.Namespace) -> int:
    env = _build_env(args.proxy)
    print("=== 1. google-colab-cli (`colab`) ===")
    try:
        ver = _run([_colab_bin(), "version"], env=env, capture=True, check=False)
        print(f"binary: {_colab_bin()} | {ver.stdout.strip() or ver.stderr.strip()}")
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1

    who = _run(
        _colab_cmd("whoami", config_path=args.config, auth=args.auth),
        env=env,
        capture=True,
        check=False,
        timeout=30,
    )
    if who.returncode == 0:
        print("colab whoami:")
        print(who.stdout.strip())
        if "colaboratory" not in who.stdout:
            print(
                "\nWARNING: `https://www.googleapis.com/auth/colaboratory` scope is MISSING from token!\n"
                "Run `colab logout && colab sessions`, and tick 'Select all' (Colaboratory / Cloud Platform / Drive) "
                "on the Google OAuth consent screen before clicking Continue."
            )
        api_chk = _run(
            _colab_cmd("test-public-api", config_path=args.config, auth=args.auth),
            env=env,
            capture=True,
            check=False,
            timeout=30,
        )
        print("API check:")
        print((api_chk.stdout + "\n" + api_chk.stderr).strip())
        sess = _run(
            _colab_cmd("sessions", config_path=args.config, auth=args.auth),
            env=env,
            capture=True,
            check=False,
            timeout=30,
        )
        print("active sessions:")
        print((sess.stdout or sess.stderr).strip()[:500] or "(none)")
        usage = _run(
            _colab_cmd("usage", config_path=args.config, auth=args.auth),
            env=env,
            capture=True,
            check=False,
            timeout=30,
        )
        if usage.returncode == 0 and usage.stdout.strip():
            print("compute usage:")
            print(usage.stdout.strip())
    else:
        print("colab auth: NOT AUTHENTICATED")
        msg = (who.stdout + "\n" + who.stderr).strip()
        print(msg[:500])
        print(
            "\nAction needed: run `colab sessions` once in your local terminal, "
            "complete the Google OAuth flow in browser, and paste the authorization code."
        )

    print("\n=== 2. Google Drive (`gdrive`) ===")
    gdrive = shutil.which("gdrive")
    if not gdrive:
        print("gdrive CLI: not on PATH")
    else:
        q = _run([gdrive, "readonly", "quota"], env=env, capture=True, check=False, timeout=20)
        if q.returncode == 0:
            print("gdrive auth: OK")
            print(q.stdout.strip())
        else:
            print("gdrive auth: NOT AUTHENTICATED")
            print((q.stdout + "\n" + q.stderr).strip()[:400])
    return 0


def cmd_provision(args: argparse.Namespace) -> int:
    env = _build_env(args.proxy)
    gpu_candidates: list[str | None]
    if args.gpu == "none" or not args.gpu:
        gpu_candidates = [None]
    elif args.gpu.lower() == "auto":
        gpu_candidates = ["L4", "T4", "A100"]
    else:
        gpu_candidates = [args.gpu.upper()]

    last_err = ""
    for gpu in gpu_candidates:
        cli_args = ["new", "-s", args.session]
        if gpu:
            cli_args.extend(["--gpu", gpu])
        if args.high_mem and gpu not in {"L4"}:
            cli_args.append("--high-mem")
        print(f"[colab-ops] Provisioning session={args.session} gpu={gpu or 'CPU'} high_mem={args.high_mem}")
        proc = _run(
            _colab_cmd(*cli_args, config_path=args.config, auth=args.auth),
            env=env,
            capture=True,
            check=False,
        )
        if proc.returncode == 0:
            print(proc.stdout.strip())
            return 0
        last_err = (proc.stdout + "\n" + proc.stderr).strip()
        print(f"[colab-ops] Provision attempt gpu={gpu or 'CPU'} failed: {last_err}")

    print(f"[colab-ops] ERROR: all provision attempts failed.\n{last_err}", file=sys.stderr)
    return 1


def capture_hardware(
    session: str,
    *,
    env: dict[str, str],
    config_path: str | None = None,
    auth: str | None = None,
    out_local: Path | None = None,
) -> dict[str, Any]:
    probe_code = textwrap.dedent(
        f"""
        import json, os, platform, shutil, subprocess
        from pathlib import Path

        def _sh(cmd):
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
                return p.stdout.strip() if p.returncode == 0 else ""
            except Exception as exc:
                return f"ERR: {{exc}}"

        info = {{
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "lscpu": _sh(["lscpu"]),
            "meminfo_head": "\\n".join(Path("/proc/meminfo").read_text().splitlines()[:5])
            if Path("/proc/meminfo").exists() else "",
            "nvidia_smi": _sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
            if shutil.which("nvidia-smi") else "",
            "nvidia_smi_full": _sh(["nvidia-smi"]) if shutil.which("nvidia-smi") else "",
        }}
        try:
            import torch
            info["torch_version"] = torch.__version__
            info["cuda_available"] = bool(torch.cuda.is_available())
            info["cuda_device_count"] = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
            info["cuda_device_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        except Exception as exc:
            info["torch_error"] = str(exc)

        Path("{REMOTE_RESULTS_DIR}").mkdir(parents=True, exist_ok=True)
        Path("{REMOTE_RESULTS_DIR}/_hardware_{session}.json").write_text(json.dumps(info, indent=2))
        print("HARDWARE_JSON_BEGIN")
        print(json.dumps(info, indent=2))
        print("HARDWARE_JSON_END")
        """
    )
    proc = colab_exec_python(
        session,
        probe_code,
        env=env,
        config_path=config_path,
        auth=auth,
        timeout_idle=60.0,
        capture=True,
        check=True,
    )
    out = proc.stdout
    marker_a = "HARDWARE_JSON_BEGIN"
    marker_b = "HARDWARE_JSON_END"
    if marker_a in out and marker_b in out:
        payload = out.split(marker_a, 1)[1].split(marker_b, 1)[0].strip()
        info = json.loads(payload)
    else:
        info = {"raw_stdout": out}
    if out_local is not None:
        out_local.parent.mkdir(parents=True, exist_ok=True)
        out_local.write_text(json.dumps(info, indent=2))
    return info


def cmd_hardware(args: argparse.Namespace) -> int:
    env = _build_env(args.proxy)
    out_local = Path(args.out) if args.out else None
    info = capture_hardware(
        args.session,
        env=env,
        config_path=args.config,
        auth=args.auth,
        out_local=out_local,
    )
    print(json.dumps(info, indent=2))
    return 0


def cmd_stage(args: argparse.Namespace) -> int:
    env = _build_env(args.proxy)
    with tempfile.TemporaryDirectory(prefix="ecogym_stage_") as tmp:
        tmp_dir = Path(tmp)
        code_tgz = Path(args.code_tarball) if args.code_tarball else build_code_tarball(tmp_dir / "ecogym_code.tar.gz")
        print(f"[colab-ops] Uploading code bundle ({code_tgz.stat().st_size / 1e6:.2f} MB)...")
        _run(
            _colab_cmd("upload", "-s", args.session, str(code_tgz), "/content/ecogym_code.tar.gz", config_path=args.config, auth=args.auth),
            env=env,
        )

        if args.with_agc_data:
            data_tgz = (
                Path(args.data_tarball)
                if args.data_tarball
                else build_agc_data_tarball(Path(args.data_root), tmp_dir / "agc_data.tar.gz")
            )
            print(f"[colab-ops] Uploading AGC data bundle ({data_tgz.stat().st_size / 1e6:.2f} MB)...")
            _run(
                _colab_cmd("upload", "-s", args.session, str(data_tgz), "/content/agc_data.tar.gz", config_path=args.config, auth=args.auth),
                env=env,
            )

    pkgs_core = GPU_CORE_PACKAGES if args.profile == "gpu" else CPU_BASE_PACKAGES
    pkgs_opt = GPU_OPTIONAL_PACKAGES if args.profile == "gpu" else []
    if args.extra_packages:
        pkgs_core = list(pkgs_core) + list(args.extra_packages)

    setup_code = textwrap.dedent(
        f"""
        import os, shutil, subprocess, sys, tarfile
        from pathlib import Path

        work = Path("{REMOTE_WORK_ROOT}")
        data = Path("{REMOTE_DATA_ROOT}")
        results = Path("{REMOTE_RESULTS_DIR}")
        work.mkdir(parents=True, exist_ok=True)
        data.mkdir(parents=True, exist_ok=True)
        results.mkdir(parents=True, exist_ok=True)

        with tarfile.open("/content/ecogym_code.tar.gz", "r:gz") as tf:
            tf.extractall(work)
        print("[remote] Extracted code to", work)

        agc_tgz = Path("/content/agc_data.tar.gz")
        if agc_tgz.exists():
            with tarfile.open(agc_tgz, "r:gz") as tf:
                tf.extractall(data)
            print("[remote] Extracted AGC data to", data)

        # Install ecogym editable without disturbing Colab's CUDA torch stack
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "--no-deps", "-e", str(work)],
            check=True,
        )
        print("[remote] Installed editable ecogym")

        core_pkgs = {json.dumps(pkgs_core)}
        opt_pkgs = {json.dumps(pkgs_opt)}
        installer = ["uv", "pip", "install", "--system", "-q"] if shutil.which("uv") else [sys.executable, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed"]

        pre_torch = None
        try:
            import torch as _t
            pre_torch = (_t.__version__, bool(_t.cuda.is_available()))
            print("[remote] Pre-install torch:", pre_torch)
        except Exception:
            pass

        if not {str(bool(args.skip_pip))}:
            print("[remote] Installing core packages:", core_pkgs)
            p = subprocess.run(installer + core_pkgs)
            if p.returncode != 0:
                print("[remote] Bulk install failed, installing core packages individually...")
                for pkg in core_pkgs:
                    r = subprocess.run(installer + [pkg])
                    print(f"[remote] pkg {{pkg}} -> rc={{r.returncode}}")
            for pkg in opt_pkgs:
                print("[remote] Best-effort optional package:", pkg)
                r = subprocess.run(installer + [pkg])
                print(f"[remote] optional {{pkg}} -> rc={{r.returncode}}")

        if {str(bool(args.include_automl))}:
            print("[remote] Installing optional AutoGluon packages...")
            ag_pkgs = ["autogluon.tabular", "autogluon.timeseries"]
            r = subprocess.run(installer + ag_pkgs)
            print(f"[remote] autogluon -> rc={{r.returncode}}")

        import ecogym
        print("[remote] ecogym imported from:", ecogym.__file__)
        try:
            import importlib, torch
            importlib.reload(torch)
            post_torch = (torch.__version__, bool(torch.cuda.is_available()))
            print("[remote] Post-install torch:", post_torch,
                  torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
            if pre_torch and pre_torch[1] and not post_torch[1]:
                print("[remote] WARNING: CUDA torch was disrupted during pip install!", file=sys.stderr)
        except Exception as exc:
            print("[remote] torch check:", exc)
        """
    )
    print(f"[colab-ops] Unpacking and installing profile={args.profile} on session={args.session}...")
    colab_exec_python(
        args.session,
        setup_code,
        env=env,
        config_path=args.config,
        auth=args.auth,
        timeout_idle=0.0,
        capture=False,
        check=True,
    )
    return 0


def cmd_run_suite(args: argparse.Namespace) -> int:
    env = _build_env(args.proxy)
    script_rel = SCRIPT_MAP.get(args.suite, args.suite)
    extra_cli = list(args.script_args or [])
    if extra_cli and extra_cli[0] == "--":
        extra_cli = extra_cli[1:]

    # Build clean remote command
    remote_cmd = [
        "__PYTHON__",
        f"{REMOTE_WORK_ROOT}/{script_rel}",
        "--results-dir",
        REMOTE_RESULTS_DIR,
    ]
    if "greenhouse" in script_rel and "--data-root" not in extra_cli:
        remote_cmd.extend(["--data-root", REMOTE_DATA_ROOT])
    remote_cmd.extend(extra_cli)

    omp_threads = str(args.omp_threads) if args.omp_threads else ""
    run_code = textwrap.dedent(
        f"""
        import os, subprocess, sys, time
        from pathlib import Path

        os.chdir("{REMOTE_WORK_ROOT}")
        env = os.environ.copy()
        env["ECOGYM_DATA_ROOT"] = "{REMOTE_DATA_ROOT}"
        env["PYTHONPATH"] = "{REMOTE_WORK_ROOT}:" + env.get("PYTHONPATH", "")
        if "{omp_threads}":
            env["OMP_NUM_THREADS"] = "{omp_threads}"
            env["OPENBLAS_NUM_THREADS"] = "{omp_threads}"
            env["MKL_NUM_THREADS"] = "{omp_threads}"

        cmd = {json.dumps(remote_cmd)}
        cmd[0] = sys.executable
        print("[remote] Running:", " ".join(cmd), flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, env=env)
        dt = time.time() - t0
        print(f"[remote] Finished rc={{proc.returncode}} in {{dt:.1f}}s", flush=True)
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)
        """
    )
    print(f"[colab-ops] Executing suite={args.suite} on session={args.session}...")
    colab_exec_python(
        args.session,
        run_code,
        env=env,
        config_path=args.config,
        auth=args.auth,
        timeout_idle=0.0,
        capture=False,
        check=True,
    )
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    env = _build_env(args.proxy)
    local_results = Path(args.results_dir)
    local_results.mkdir(parents=True, exist_ok=True)
    remote_results = getattr(args, "remote_dir", None) or REMOTE_RESULTS_DIR

    pack_code = textwrap.dedent(
        f"""
        import tarfile
        from pathlib import Path

        src = Path("{remote_results}")
        out = Path("/content/ecogym_results_pull.tar.gz")
        files = sorted(p for p in src.rglob("*") if p.is_file())
        with tarfile.open(out, "w:gz") as tf:
            for p in files:
                tf.add(p, arcname=p.relative_to(src).as_posix())
        print(f"[remote] Packed {{len(files)}} result files into {{out}} ({{out.stat().st_size}} bytes)")
        """
    )
    colab_exec_python(
        args.session,
        pack_code,
        env=env,
        config_path=args.config,
        auth=args.auth,
        timeout_idle=120.0,
        capture=False,
        check=True,
    )

    with tempfile.TemporaryDirectory(prefix="ecogym_pull_") as tmp:
        local_tgz = Path(tmp) / "ecogym_results_pull.tar.gz"
        _run(
            _colab_cmd(
                "download",
                "-s",
                args.session,
                "/content/ecogym_results_pull.tar.gz",
                str(local_tgz),
                config_path=args.config,
                auth=args.auth,
            ),
            env=env,
        )
        extracted = 0
        skipped = 0
        with tarfile.open(local_tgz, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                rel = Path(member.name)
                if rel.is_absolute() or ".." in rel.parts:
                    continue
                dest = local_results / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists() and not args.overwrite:
                    skipped += 1
                    continue
                src_f = tf.extractfile(member)
                if src_f is None:
                    continue
                data = src_f.read()
                if dest.suffix == ".json":
                    # Validate JSON integrity before writing atomically
                    json.loads(data.decode("utf-8"))
                tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
                tmp_dest.write_bytes(data)
                tmp_dest.replace(dest)
                extracted += 1
        print(f"[colab-ops] Pulled {extracted} file(s) into {local_results} (skipped existing: {skipped})")
    return 0


def cmd_export_bundle(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    code_tgz = build_code_tarball(out_dir / "ecogym_code.tar.gz")
    print(f"[colab-ops] Wrote {code_tgz} ({code_tgz.stat().st_size / 1e6:.2f} MB)")
    if args.with_agc_data:
        data_tgz = build_agc_data_tarball(Path(args.data_root), out_dir / "agc_data.tar.gz")
        print(f"[colab-ops] Wrote {data_tgz} ({data_tgz.stat().st_size / 1e6:.2f} MB)")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    env = _build_env(args.proxy)
    cli_args = ["stop", "--all"] if args.all else ["stop", "-s", args.session]
    _run(_colab_cmd(*cli_args, config_path=args.config, auth=args.auth), env=env)
    return 0


def _colab_venv_python() -> str:
    candidate = Path.home() / ".local" / "share" / "uv" / "tools" / "google-colab-cli" / "bin" / "python"
    if candidate.exists():
        return str(candidate)
    raise RuntimeError(
        "google-colab-cli Python interpreter not found at ~/.local/share/uv/tools/google-colab-cli/bin/python."
    )


def cmd_rest_sessions(args: argparse.Namespace) -> int:
    env = _build_env(args.proxy)
    code = textwrap.dedent(
        """
        import json
        from colab_cli.common import state
        out = []
        for a in state.client.list_assignments():
            out.append({
                "endpoint": a.endpoint,
                "accelerator": str(getattr(a, "accelerator", "")),
                "machine_shape": str(getattr(a, "machine_shape", "")),
                "variant": str(getattr(a, "variant", "")),
            })
        print(json.dumps(out, indent=2))
        """
    )
    proc = _run([_colab_venv_python(), "-c", code], env=env, capture=True, check=True)
    print(proc.stdout.strip())
    return 0


def cmd_rest_upload(args: argparse.Namespace) -> int:
    env = _build_env(args.proxy)
    code = textwrap.dedent(
        f"""
        import json, time
        from types import SimpleNamespace
        from colab_cli.common import state
        from colab_cli.contents import ContentsClient

        endpoint = {json.dumps(args.endpoint)}
        files = {json.dumps(args.files)}
        assignments = None
        for attempt in range(5):
            try:
                assignments = state.client.list_assignments()
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))
        matches = [a for a in assignments if (not endpoint or a.endpoint == endpoint)]
        if not matches:
            raise SystemExit(f"No active Colab assignment matching endpoint={{endpoint!r}}")
        a = matches[0]
        cc = ContentsClient(SimpleNamespace(url=a.runtime_proxy_info.url, token=a.runtime_proxy_info.token))
        for spec in files:
            local_p, remote_p = spec.split(":", 1)
            for attempt in range(5):
                try:
                    cc.upload(local_p, remote_p.lstrip("/"))
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(2 * (attempt + 1))
            print(f"[rest-upload] {{a.endpoint}}: {{local_p}} -> /{{remote_p.lstrip('/')}}")
        listing = [(x["name"], x.get("size")) for x in cc.list_dir("content").get("content", [])]
        print("[rest-upload] /content:", listing)
        """
    )
    _run([_colab_venv_python(), "-c", code], env=env, capture=False, check=True)
    return 0


def cmd_rest_pull(args: argparse.Namespace) -> int:
    """Recursively pull files (e.g. JSON results) from a live Colab session via HTTPS REST."""
    env = _build_env(args.proxy)
    local_root = Path(args.results_dir).resolve()
    local_root.mkdir(parents=True, exist_ok=True)
    code = textwrap.dedent(
        f"""
        import json, time
        from pathlib import Path
        from types import SimpleNamespace
        from colab_cli.common import state
        from colab_cli.contents import ContentsClient

        endpoint = {json.dumps(args.endpoint)}
        remote_root = {json.dumps(args.remote_dir.strip("/"))}
        local_root = Path({json.dumps(str(local_root))})
        overwrite = {str(bool(args.overwrite))}

        assignments = None
        for attempt in range(4):
            try:
                assignments = state.client.list_assignments()
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        matches = [a for a in assignments if (not endpoint or a.endpoint == endpoint)]
        if not matches:
            raise SystemExit(f"No active Colab assignment matching endpoint={{endpoint!r}}")
        a = matches[0]
        cc = ContentsClient(SimpleNamespace(url=a.runtime_proxy_info.url, token=a.runtime_proxy_info.token))

        pulled, skipped = [], []

        def walk(rpath: str):
            listing = cc.list_dir(rpath)
            for item in listing.get("content") or []:
                itype = item.get("type")
                ipath = item.get("path", "").lstrip("/")
                if itype == "directory":
                    walk(ipath)
                elif itype == "file":
                    rel = Path(ipath).relative_to(remote_root)
                    dest = local_root / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.exists() and not overwrite:
                        skipped.append(rel.as_posix())
                        continue
                    tmp = dest.with_suffix(dest.suffix + ".tmp")
                    cc.download(ipath, str(tmp))
                    if dest.suffix == ".json":
                        json.loads(tmp.read_text(encoding="utf-8"))
                    tmp.replace(dest)
                    pulled.append(rel.as_posix())

        try:
            walk(remote_root)
        except FileNotFoundError:
            print(f"[rest-pull] Remote dir /{{remote_root}} does not exist yet on {{a.endpoint}}")
            raise SystemExit(0)

        print(json.dumps({{"endpoint": a.endpoint, "pulled": pulled, "skipped": skipped}}, indent=2))
        """
    )
    _run([_colab_venv_python(), "-c", code], env=env, capture=False, check=True)
    return 0


def cmd_drive_scan(args: argparse.Namespace) -> int:
    """Search Google Drive via `gdrive` CLI for EcologyRSI assets and V9 backups."""
    env = _build_env(args.proxy)
    gdrive = shutil.which("gdrive")
    if not gdrive:
        print("gdrive CLI not found on PATH.", file=sys.stderr)
        return 1

    queries = [
        "34c1dafba48d",
        "b01313f21b48",
        "agc_cucumber_2018",
        "agc_tomato_2019",
        "EcologyRSI",
        "ecogym",
    ]
    found: dict[str, Any] = {}
    for q in queries:
        proc = _run(
            [gdrive, "readonly", "search", "--name-contains", q, "--json"],
            env=env,
            capture=True,
            check=False,
            timeout=30,
        )
        if proc.returncode != 0:
            print(f"[drive-scan] query={q!r} failed:\n{(proc.stdout + proc.stderr).strip()}", file=sys.stderr)
            return proc.returncode
        try:
            found[q] = json.loads(proc.stdout)
        except json.JSONDecodeError:
            found[q] = proc.stdout.strip()
    print(json.dumps(found, indent=2, ensure_ascii=False))
    return 0


AUDITED_MICROCOSM_CPU_METHODS = [
    "PySINDy_Pulse",
    "CatBoost_Pooled_Huber",
]

AUDITED_GREENHOUSE_CPU_METHODS = [
    "ExtraTrees_Anomaly",
    "LightGBM_Anomaly",
    "CatBoost_Anomaly",
    "XGBoost_Anomaly",
]

AUDITED_MICROCOSM_GPU_METHODS = [
    "TabM_Pooled",
    "RealMLP_Pooled",
    "MiRNN_Masked",
    "NSM_UDE_Pulse",
    "Chronos2_ShortSeq_Control",
]

REMAINING_GH_GPU_FAST_METHODS = [
    "TimesFM25",
    "TiRex2",
    "DLinear_RevIN",
    "PatchTST_RevIN",
    "iTransformer_RevIN",
    "TimeXer_RevIN",
    "TabM_Anomaly",
]


def cmd_run_audited_refresh(args: argparse.Namespace) -> int:
    """Consolidated 1-command Colab L4/A100 refresh covering ALL #78 audit fixes + 15 pending Greenhouse GPU JSONs.

    Executes Phases A -> B -> C sequentially on one NVIDIA GPU VM (12 vCPU + 53 GB RAM + 22+ GB VRAM),
    pulling fresh JSONs atomically after EACH phase (overwriting only newly produced remote JSONs while
    leaving untouched local JSONs intact), always stopping the VM in `finally:`, and auto re-running
    `benchmarks.external_baselines.aggregate` locally.
    """
    code_tgz = Path(args.code_tarball)
    data_tgz = Path(args.data_tarball)
    if not code_tgz.is_file():
        raise FileNotFoundError(f"Code bundle not found: {code_tgz}")
    if not data_tgz.is_file():
        raise FileNotFoundError(f"AGC data bundle not found: {data_tgz}")

    phases: list[tuple[str, list[str]]] = [
        (
            "Phase A1/4 (Patched Microcosm CPU: PySINDy_Pulse, CatBoost_Pooled_Huber — 4 JSONs)",
            [
                "/content/.bench-gpu-venv/bin/python",
                "-u",
                f"{REMOTE_WORK_ROOT}/benchmarks/external_baselines/microcosm_cpu.py",
                "--methods",
                *AUDITED_MICROCOSM_CPU_METHODS,
                "--force",
                "--results-dir",
                REMOTE_RESULTS_DIR,
            ],
        ),
        (
            "Phase A2/4 (Patched Greenhouse CPU GBDTs/Trees — 8 JSONs)",
            [
                "/content/.bench-gpu-venv/bin/python",
                "-u",
                f"{REMOTE_WORK_ROOT}/benchmarks/external_baselines/greenhouse_cpu.py",
                "--methods",
                *AUDITED_GREENHOUSE_CPU_METHODS,
                "--force",
                "--n-jobs",
                "4",
                "--results-dir",
                REMOTE_RESULTS_DIR,
                "--data-root",
                REMOTE_DATA_ROOT,
            ],
        ),
        (
            "Phase B/4 (Patched Microcosm GPU: TabM, RealMLP, MiRNN, NSM_UDE, Chronos2_ShortSeq — 10 JSONs)",
            [
                "/content/.bench-gpu-venv/bin/python",
                "-u",
                f"{REMOTE_WORK_ROOT}/benchmarks/external_baselines/microcosm_gpu.py",
                "--methods",
                *AUDITED_MICROCOSM_GPU_METHODS,
                "--force",
                "--device",
                "cuda",
                "--results-dir",
                REMOTE_RESULTS_DIR,
            ],
        ),
        (
            "Phase C1/4 (Pending Greenhouse GPU fast batch: TimesFM25, TiRex2, 4 RevIN DL, TabM — 14 JSONs)",
            [
                "/content/.bench-gpu-venv/bin/python",
                "-u",
                f"{REMOTE_WORK_ROOT}/benchmarks/external_baselines/greenhouse_gpu.py",
                "--datasets",
                "agc_cucumber_2018",
                "agc_tomato_2019",
                "--methods",
                *REMAINING_GH_GPU_FAST_METHODS,
                "--force",
                "--device",
                "cuda",
                "--results-dir",
                REMOTE_RESULTS_DIR,
                "--data-root",
                REMOTE_DATA_ROOT,
            ],
        ),
        (
            "Phase C2/4 (Final Greenhouse GPU JSON: agc_tomato_2019 Chronos3_Covariates — 1 JSON)",
            [
                "/content/.bench-gpu-venv/bin/python",
                "-u",
                f"{REMOTE_WORK_ROOT}/benchmarks/external_baselines/greenhouse_gpu.py",
                "--datasets",
                "agc_tomato_2019",
                "--methods",
                "Chronos3_Covariates",
                "--include-chronos3",
                "--device",
                "cuda",
                "--results-dir",
                REMOTE_RESULTS_DIR,
                "--data-root",
                REMOTE_DATA_ROOT,
            ],
        ),
    ]

    plan = {
        "session": args.session,
        "gpu": args.gpu,
        "proxy": args.proxy,
        "code_tarball": str(code_tgz),
        "data_tarball": str(data_tgz),
        "results_dir": str(args.results_dir),
        "remote_venv": "/content/.bench-gpu-venv (Python 3.12 via uv)",
        "packages_core": [
            "torch",
            "pandas>=2.0",
            "scipy>=1.11",
            "scikit-learn>=1.6,<1.10",
            "lightgbm>=4.0",
            "xgboost>=2.0",
            "catboost>=1.2",
            "statsforecast>=1.7",
            "pysindy>=1.7",
            "matplotlib>=3.8",
            "chronos-forecasting>=3.0",
            "tabicl>=0.1",
            "pytabkit>=1.4",
            "tabm>=0.0.2",
            "huggingface-hub>=0.24",
        ],
        "packages_optional": ["timesfm[torch,xreg]", "tirex-2", "tabpfn"],
        "phases": [{"label": lbl, "cmd": cmd} for lbl, cmd in phases],
        "total_refreshed_or_new_jsons": 37,
        "pull_overwrite_newly_produced_only": True,
        "auto_stop_vm": not args.keep_alive,
        "auto_aggregate": bool(args.aggregate),
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    env = _build_env(args.proxy)
    prov_ns = argparse.Namespace(
        session=args.session,
        gpu=args.gpu,
        high_mem=False,
        proxy=args.proxy,
        config=args.config,
        auth=args.auth,
    )
    if cmd_provision(prov_ns) != 0:
        return 1

    rc = 0
    try:
        hw_path = Path(args.results_dir) / f"_hardware_{args.session}.json"
        hw = capture_hardware(
            args.session,
            env=env,
            config_path=args.config,
            auth=args.auth,
            out_local=hw_path,
        )
        print(
            f"[colab-ops] Verified GPU VM {args.session}: "
            f"CPUs={hw.get('cpu_count')} GPU={hw.get('cuda_device_name') or hw.get('nvidia_smi') or 'NONE'}",
            flush=True,
        )

        print(f"[colab-ops] Uploading {code_tgz} ({code_tgz.stat().st_size / 1e6:.2f} MB)...", flush=True)
        _run(
            _colab_cmd(
                "upload", "-s", args.session, str(code_tgz), "/content/ecogym_code.tar.gz",
                config_path=args.config, auth=args.auth,
            ),
            env=env,
        )
        print(f"[colab-ops] Uploading {data_tgz} ({data_tgz.stat().st_size / 1e6:.2f} MB)...", flush=True)
        _run(
            _colab_cmd(
                "upload", "-s", args.session, str(data_tgz), "/content/agc_data.tar.gz",
                config_path=args.config, auth=args.auth,
            ),
            env=env,
        )

        setup_py312 = textwrap.dedent(
            f"""
            import os, shutil, subprocess, sys, tarfile
            from pathlib import Path

            work = Path("{REMOTE_WORK_ROOT}")
            data = Path("{REMOTE_DATA_ROOT}")
            results = Path("{REMOTE_RESULTS_DIR}")
            for d in (work, data, results):
                d.mkdir(parents=True, exist_ok=True)

            with tarfile.open("/content/ecogym_code.tar.gz", "r:gz") as tf:
                tf.extractall(work)
            with tarfile.open("/content/agc_data.tar.gz", "r:gz") as tf:
                tf.extractall(data)

            if not shutil.which("uv"):
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
            uv = shutil.which("uv") or "uv"

            venv = Path("/content/.bench-gpu-venv")
            if not (venv / "bin" / "python").exists():
                subprocess.run([uv, "venv", str(venv), "--python", "3.12"], check=True)
            vpy = str(venv / "bin" / "python")

            subprocess.run(
                [uv, "pip", "install", "--python", vpy, "-q", "--no-build-isolation", "--no-deps", "-e", str(work)],
                check=True,
            )

            core_pkgs = [
                "torch",
                "pandas>=2.0",
                "scipy>=1.11",
                "scikit-learn>=1.6,<1.10",
                "lightgbm>=4.0",
                "xgboost>=2.0",
                "catboost>=1.2",
                "statsforecast>=1.7",
                "pysindy>=1.7",
                "matplotlib>=3.8",
                "chronos-forecasting>=3.0",
                "tabicl>=0.1",
                "pytabkit>=1.4",
                "tabm>=0.0.2",
                "huggingface-hub>=0.24",
            ]
            print("[remote] Installing Python 3.12 audited GPU+CPU stack:", core_pkgs, flush=True)
            p = subprocess.run([uv, "pip", "install", "--python", vpy, "-q", *core_pkgs])
            if p.returncode != 0:
                for pkg in core_pkgs:
                    r = subprocess.run([uv, "pip", "install", "--python", vpy, "-q", pkg])
                    print(f"[remote] core {{pkg}} -> rc={{r.returncode}}", flush=True)

            for opt in ("timesfm[torch,xreg]", "tirex-2", "tabpfn"):
                r = subprocess.run([uv, "pip", "install", "--python", vpy, "-q", opt])
                print(f"[remote] optional {{opt}} -> rc={{r.returncode}}", flush=True)

            verify_code = (
                "import torch, sklearn, pysindy, catboost, lightgbm, xgboost, chronos, ecogym; "
                "assert torch.cuda.is_available(), 'CUDA GPU not available in .bench-gpu-venv!'; "
                "print('[remote] READY:', torch.__version__, 'GPU:', torch.cuda.get_device_name(0), "
                "'sklearn:', sklearn.__version__, 'chronos:', getattr(chronos, '__version__', '?'), "
                "'pysindy:', getattr(pysindy, '__version__', '?'))"
            )
            subprocess.run([vpy, "-c", verify_code], check=True)
            """
        )
        print("[colab-ops] Bootstrapping Python 3.12 audited GPU+CPU venv on Colab...", flush=True)
        colab_exec_python(
            args.session,
            setup_py312,
            env=env,
            config_path=args.config,
            auth=args.auth,
            timeout_idle=0.0,
            capture=False,
            check=True,
        )

        # Remote /content/ecogym_results starts empty on this fresh VM, so overwrite=True
        # safely updates ONLY the newly produced Phase A/B/C JSONs while preserving all
        # other already-verified local JSONs untouched!
        pull_ns = argparse.Namespace(
            session=args.session,
            results_dir=args.results_dir,
            overwrite=True,
            proxy=args.proxy,
            config=args.config,
            auth=args.auth,
        )

        for label, remote_cmd in phases:
            print(f"\n[colab-ops] Running {label}...", flush=True)
            run_code = textwrap.dedent(
                f"""
                import os, subprocess, time
                os.chdir("{REMOTE_WORK_ROOT}")
                env = os.environ.copy()
                env["MPLBACKEND"] = "Agg"
                env["ECOGYM_DATA_ROOT"] = "{REMOTE_DATA_ROOT}"
                env["PYTHONPATH"] = "{REMOTE_WORK_ROOT}:{REMOTE_WORK_ROOT}/src:" + env.get("PYTHONPATH", "")
                env["OMP_NUM_THREADS"] = "4"
                env["TOKENIZERS_PARALLELISM"] = "false"
                cmd = {json.dumps(remote_cmd)}
                t0 = time.time()
                proc = subprocess.run(cmd, env=env)
                print(f"[remote] {label} finished rc={{proc.returncode}} in {{time.time() - t0:.1f}}s", flush=True)
                if proc.returncode != 0:
                    raise SystemExit(proc.returncode)
                """
            )
            try:
                colab_exec_python(
                    args.session,
                    run_code,
                    env=env,
                    config_path=args.config,
                    auth=args.auth,
                    timeout_idle=0.0,
                    capture=False,
                    check=True,
                )
            except subprocess.CalledProcessError as exc:
                print(f"[colab-ops] {label} exited with rc={exc.returncode}; pulling partial JSONs...", file=sys.stderr)
                rc = exc.returncode
            cmd_pull(pull_ns)
    finally:
        if not args.keep_alive:
            print(f"[colab-ops] Releasing Colab GPU VM session={args.session}...", flush=True)
            _run(
                _colab_cmd("stop", "-s", args.session, config_path=args.config, auth=args.auth),
                env=env,
                check=False,
            )

    if args.aggregate:
        print("[colab-ops] Re-running benchmarks.external_baselines.aggregate locally...", flush=True)
        agg_env = os.environ.copy()
        agg_env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
        agg_env.setdefault("ECOGYM_DATA_ROOT", str(DEFAULT_LOCAL_DATA_ROOT))
        _run(
            [
                sys.executable,
                "-m",
                "benchmarks.external_baselines.aggregate",
                "--results-dir",
                str(args.results_dir),
            ],
            env=agg_env,
            check=False,
        )
    return rc


def cmd_finish_greenhouse_gpu(args: argparse.Namespace) -> int:
    """One-command runner (for user's local terminal outside sandbox) to finish the remaining 15 Greenhouse GPU JSONs.

    Bootstraps uv + Python 3.12 venv (/content/.bench-gpu-venv) with MPLBACKEND=Agg,
    scikit-learn>=1.6,<1.10, CUDA PyTorch, chronos-forecasting>=2.2, pytabkit, tabm,
    and best-effort timesfm/tirex; runs the 14 fast GPU methods across 2018+2019,
    pulls results, then runs Chronos3_Covariates on agc_tomato_2019, pulls results,
    and always releases the Colab GPU VM in a finally block.
    """
    code_tgz = Path(args.code_tarball)
    data_tgz = Path(args.data_tarball)
    if not code_tgz.is_file():
        raise FileNotFoundError(f"Code bundle not found: {code_tgz}")
    if not data_tgz.is_file():
        raise FileNotFoundError(f"AGC data bundle not found: {data_tgz}")

    batch1_methods = list(REMAINING_GH_GPU_FAST_METHODS)
    plan = {
        "session": args.session,
        "gpu": args.gpu,
        "proxy": args.proxy,
        "code_tarball": str(code_tgz),
        "data_tarball": str(data_tgz),
        "results_dir": str(args.results_dir),
        "remote_venv": "/content/.bench-gpu-venv (Python 3.12 via uv)",
        "batch1_14_jsons": {
            "datasets": ["agc_cucumber_2018", "agc_tomato_2019"],
            "methods": batch1_methods,
        },
        "batch2_1_json": {
            "datasets": ["agc_tomato_2019"],
            "methods": ["Chronos3_Covariates"],
            "flags": ["--include-chronos3"],
        },
        "auto_stop_vm": not args.keep_alive,
        "auto_aggregate": bool(args.aggregate),
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    env = _build_env(args.proxy)
    prov_ns = argparse.Namespace(
        session=args.session,
        gpu=args.gpu,
        high_mem=False,
        proxy=args.proxy,
        config=args.config,
        auth=args.auth,
    )
    if cmd_provision(prov_ns) != 0:
        return 1

    rc = 0
    try:
        hw_path = Path(args.results_dir) / f"_hardware_{args.session}.json"
        hw = capture_hardware(
            args.session,
            env=env,
            config_path=args.config,
            auth=args.auth,
            out_local=hw_path,
        )
        print(
            f"[colab-ops] Verified GPU VM {args.session}: "
            f"CPUs={hw.get('cpu_count')} GPU={hw.get('cuda_device_name') or hw.get('nvidia_smi') or 'NONE'}"
        )

        print(f"[colab-ops] Uploading {code_tgz} ({code_tgz.stat().st_size / 1e6:.2f} MB)...")
        _run(
            _colab_cmd(
                "upload", "-s", args.session, str(code_tgz), "/content/ecogym_code.tar.gz",
                config_path=args.config, auth=args.auth,
            ),
            env=env,
        )
        print(f"[colab-ops] Uploading {data_tgz} ({data_tgz.stat().st_size / 1e6:.2f} MB)...")
        _run(
            _colab_cmd(
                "upload", "-s", args.session, str(data_tgz), "/content/agc_data.tar.gz",
                config_path=args.config, auth=args.auth,
            ),
            env=env,
        )

        setup_py312 = textwrap.dedent(
            f"""
            import os, shutil, subprocess, sys, tarfile
            from pathlib import Path

            work = Path("{REMOTE_WORK_ROOT}")
            data = Path("{REMOTE_DATA_ROOT}")
            results = Path("{REMOTE_RESULTS_DIR}")
            for d in (work, data, results):
                d.mkdir(parents=True, exist_ok=True)

            with tarfile.open("/content/ecogym_code.tar.gz", "r:gz") as tf:
                tf.extractall(work)
            with tarfile.open("/content/agc_data.tar.gz", "r:gz") as tf:
                tf.extractall(data)

            if not shutil.which("uv"):
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
            uv = shutil.which("uv") or "uv"

            venv = Path("/content/.bench-gpu-venv")
            if not (venv / "bin" / "python").exists():
                subprocess.run([uv, "venv", str(venv), "--python", "3.12"], check=True)
            vpy = str(venv / "bin" / "python")

            subprocess.run(
                [uv, "pip", "install", "--python", vpy, "-q", "--no-build-isolation", "--no-deps", "-e", str(work)],
                check=True,
            )

            core_pkgs = [
                "torch",
                "pandas>=2.0",
                "scipy>=1.11",
                "scikit-learn>=1.6,<1.10",
                "lightgbm>=4.0",
                "xgboost>=2.0",
                "catboost>=1.2",
                "matplotlib>=3.8",
                "chronos-forecasting>=3.0",
                "tabicl>=0.1",
                "pytabkit>=1.4",
                "tabm>=0.0.2",
                "huggingface-hub>=0.24",
            ]
            print("[remote] Installing Python 3.12 GPU stack:", core_pkgs, flush=True)
            p = subprocess.run([uv, "pip", "install", "--python", vpy, "-q", *core_pkgs])
            if p.returncode != 0:
                for pkg in core_pkgs:
                    r = subprocess.run([uv, "pip", "install", "--python", vpy, "-q", pkg])
                    print(f"[remote] core {{pkg}} -> rc={{r.returncode}}", flush=True)

            for opt in ("timesfm[torch,xreg]", "tirex-2", "tabpfn"):
                r = subprocess.run([uv, "pip", "install", "--python", vpy, "-q", opt])
                print(f"[remote] optional {{opt}} -> rc={{r.returncode}}", flush=True)

            verify_code = (
                "import torch, sklearn, ecogym; "
                "print('[remote] ready:', torch.__version__, 'cuda:', torch.cuda.is_available(), "
                "torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', 'sklearn:', sklearn.__version__)"
            )
            subprocess.run([vpy, "-c", verify_code], check=True)
            """
        )
        print("[colab-ops] Bootstrapping Python 3.12 GPU venv on Colab...", flush=True)
        colab_exec_python(
            args.session,
            setup_py312,
            env=env,
            config_path=args.config,
            auth=args.auth,
            timeout_idle=0.0,
            capture=False,
            check=True,
        )

        pull_ns = argparse.Namespace(
            session=args.session,
            results_dir=args.results_dir,
            overwrite=args.overwrite,
            proxy=args.proxy,
            config=args.config,
            auth=args.auth,
        )

        batches = [
            (
                "Batch 1/2 (14 fast Greenhouse GPU JSONs)",
                [
                    "/content/.bench-gpu-venv/bin/python",
                    "-u",
                    f"{REMOTE_WORK_ROOT}/benchmarks/external_baselines/greenhouse_gpu.py",
                    "--datasets",
                    "agc_cucumber_2018",
                    "agc_tomato_2019",
                    "--methods",
                    *batch1_methods,
                    "--device",
                    "cuda",
                    "--results-dir",
                    REMOTE_RESULTS_DIR,
                    "--data-root",
                    REMOTE_DATA_ROOT,
                ],
            ),
            (
                "Batch 2/2 (1 remaining JSON: agc_tomato_2019 Chronos3_Covariates)",
                [
                    "/content/.bench-gpu-venv/bin/python",
                    "-u",
                    f"{REMOTE_WORK_ROOT}/benchmarks/external_baselines/greenhouse_gpu.py",
                    "--datasets",
                    "agc_tomato_2019",
                    "--methods",
                    "Chronos3_Covariates",
                    "--include-chronos3",
                    "--device",
                    "cuda",
                    "--results-dir",
                    REMOTE_RESULTS_DIR,
                    "--data-root",
                    REMOTE_DATA_ROOT,
                ],
            ),
        ]

        for label, remote_cmd in batches:
            print(f"\n[colab-ops] Running {label}...", flush=True)
            run_code = textwrap.dedent(
                f"""
                import os, subprocess, time
                os.chdir("{REMOTE_WORK_ROOT}")
                env = os.environ.copy()
                env["MPLBACKEND"] = "Agg"
                env["ECOGYM_DATA_ROOT"] = "{REMOTE_DATA_ROOT}"
                env["PYTHONPATH"] = "{REMOTE_WORK_ROOT}:{REMOTE_WORK_ROOT}/src:" + env.get("PYTHONPATH", "")
                env["OMP_NUM_THREADS"] = "4"
                env["TOKENIZERS_PARALLELISM"] = "false"
                cmd = {json.dumps(remote_cmd)}
                t0 = time.time()
                proc = subprocess.run(cmd, env=env)
                print(f"[remote] {label} finished rc={{proc.returncode}} in {{time.time() - t0:.1f}}s", flush=True)
                if proc.returncode != 0:
                    raise SystemExit(proc.returncode)
                """
            )
            try:
                colab_exec_python(
                    args.session,
                    run_code,
                    env=env,
                    config_path=args.config,
                    auth=args.auth,
                    timeout_idle=0.0,
                    capture=False,
                    check=True,
                )
            except subprocess.CalledProcessError as exc:
                print(f"[colab-ops] {label} exited with rc={exc.returncode}; pulling partial JSONs...", file=sys.stderr)
                rc = exc.returncode
            cmd_pull(pull_ns)
    finally:
        if not args.keep_alive:
            print(f"[colab-ops] Releasing Colab GPU VM session={args.session}...", flush=True)
            _run(
                _colab_cmd("stop", "-s", args.session, config_path=args.config, auth=args.auth),
                env=env,
                check=False,
            )

    if args.aggregate:
        print("[colab-ops] Re-running benchmarks.external_baselines.aggregate locally...", flush=True)
        agg_env = os.environ.copy()
        agg_env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
        agg_env.setdefault("ECOGYM_DATA_ROOT", str(DEFAULT_LOCAL_DATA_ROOT))
        _run(
            [
                sys.executable,
                "-m",
                "benchmarks.external_baselines.aggregate",
                "--results-dir",
                str(args.results_dir),
            ],
            env=agg_env,
            check=False,
        )
    return rc


def cmd_run_v2(args: argparse.Namespace) -> int:
    """End-to-end Control World Model (protocol v2 / v2_disjoint, schema v3) runner on Colab GPU.

    Stages code + AGC data, runs `env_setup.py --profile gpu --include-optional` preserving Colab's
    preinstalled CUDA PyTorch, runs `benchmarks.external_baselines.runner --protocol <v2|v2_disjoint>`,
    pulls all result JSONs into `benchmarks/external_baselines/results_v2_control[_disjoint]/`
    (or `--results-dir`), releases the Colab VM cleanly in `finally:` unless `--keep-alive`,
    and optionally re-aggregates.
    """
    mode = str(args.mode)
    domain = str(args.domain)
    protocol = str(getattr(args, "protocol", "v2_disjoint"))
    if protocol == "v2_disjoint":
        default_remote = "/content/ecogym_smoke_v2_disjoint" if mode == "smoke" else REMOTE_RESULTS_DIR_V2_DISJOINT
        default_local = DEFAULT_SMOKE_RESULTS_DIR_V2_DISJOINT if mode == "smoke" else DEFAULT_RESULTS_DIR_V2_DISJOINT
    else:
        default_remote = "/content/ecogym_smoke_v2" if mode == "smoke" else REMOTE_RESULTS_DIR_V2
        default_local = DEFAULT_SMOKE_RESULTS_DIR_V2 if mode == "smoke" else DEFAULT_RESULTS_DIR_V2
    remote_results = getattr(args, "remote_results_dir", None) or default_remote
    local_results = Path(args.results_dir if args.results_dir else default_local)

    runner_cmd = [
        "__PYTHON__",
        "-u",
        "-m",
        "benchmarks.external_baselines.runner",
        "--protocol",
        protocol,
        "--mode",
        mode,
        "--domain",
        domain,
        "--device",
        "cuda" if str(args.gpu).lower() != "none" else "cpu",
        "--results-dir",
        remote_results,
        "--data-root",
        REMOTE_DATA_ROOT,
        "--n-jobs",
        str(args.n_jobs),
        "--plot-lang",
        "en",
        "--skip-plots",
    ]
    if args.seeds:
        seed_tokens = [tok.strip() for tok in str(args.seeds).replace(",", " ").split() if tok.strip()]
        if seed_tokens:
            runner_cmd.extend(["--seeds", *seed_tokens])
    if args.all_methods_multiseed:
        runner_cmd.append("--all-methods-multiseed")
    else:
        runner_cmd.append("--smart-seeds")
    if args.methods:
        runner_cmd.extend(["--methods", *args.methods])
    if args.probe_sample_size is not None:
        runner_cmd.extend(["--probe-sample-size", str(args.probe_sample_size)])
    if args.include_chronos3:
        runner_cmd.append("--include-chronos3")
    if args.skip_cpu:
        runner_cmd.append("--skip-cpu")
    if args.skip_gpu:
        runner_cmd.append("--skip-gpu")
    if args.force:
        runner_cmd.append("--force")

    plan = {
        "session": args.session,
        "gpu": args.gpu,
        "protocol": protocol,
        "mode": mode,
        "domain": domain,
        "remote_results_dir": remote_results,
        "local_results_dir": str(local_results),
        "runner_cmd": runner_cmd,
        "auto_stop_vm": not args.keep_alive,
        "auto_aggregate": bool(args.aggregate),
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    env = _build_env(args.proxy)
    if not args.skip_provision:
        prov_ns = argparse.Namespace(
            session=args.session,
            gpu=args.gpu,
            high_mem=False,
            proxy=args.proxy,
            config=args.config,
            auth=args.auth,
        )
        if cmd_provision(prov_ns) != 0:
            return 1

    rc = 0
    tmp_dir_ctx = tempfile.TemporaryDirectory(prefix="ecogym_v2_bundle_")
    try:
        tmp_dir = Path(tmp_dir_ctx.name)
        code_tgz = Path(args.code_tarball) if args.code_tarball else build_code_tarball(tmp_dir / "ecogym_code.tar.gz")
        if not code_tgz.is_file():
            raise FileNotFoundError(f"Code bundle not found: {code_tgz}")

        data_tgz: Path | None = None
        if domain in ("all", "greenhouse"):
            data_tgz = (
                Path(args.data_tarball)
                if args.data_tarball
                else build_agc_data_tarball(Path(args.data_root), tmp_dir / "ecogym_agc_data.tar.gz")
            )
            if not data_tgz.is_file():
                raise FileNotFoundError(f"AGC data bundle not found: {data_tgz}")

        hw_path = local_results / f"_hardware_{args.session}.json"
        hw = capture_hardware(
            args.session,
            env=env,
            config_path=args.config,
            auth=args.auth,
            out_local=hw_path,
        )
        print(
            f"[colab-ops] Verified VM {args.session}: "
            f"CPUs={hw.get('cpu_count')} GPU={hw.get('cuda_device_name') or hw.get('nvidia_smi') or 'CPU-only'}",
            flush=True,
        )

        if not args.skip_setup:
            print(f"[colab-ops] Uploading {code_tgz} ({code_tgz.stat().st_size / 1e6:.2f} MB)...", flush=True)
            _run(
                _colab_cmd(
                    "upload",
                    "-s",
                    args.session,
                    str(code_tgz),
                    "/content/ecogym_code.tar.gz",
                    config_path=args.config,
                    auth=args.auth,
                ),
                env=env,
            )
            if data_tgz is not None:
                print(f"[colab-ops] Uploading {data_tgz} ({data_tgz.stat().st_size / 1e6:.2f} MB)...", flush=True)
                _run(
                    _colab_cmd(
                        "upload",
                        "-s",
                        args.session,
                        str(data_tgz),
                        "/content/agc_data.tar.gz",
                        config_path=args.config,
                        auth=args.auth,
                    ),
                    env=env,
                )

            profile = "gpu" if str(args.gpu).lower() != "none" else "cpu"
            setup_code = textwrap.dedent(
                f"""
                import inspect, os, shutil, subprocess, sys, tarfile
                from pathlib import Path

                work = Path("{REMOTE_WORK_ROOT}")
                data = Path("{REMOTE_DATA_ROOT}")
                results = Path("{remote_results}")
                hf_cache = Path("/content/hf_cache")
                for d in (work, data, results, hf_cache):
                    d.mkdir(parents=True, exist_ok=True)

                tar_kw = {{"filter": "data"}} if "filter" in inspect.signature(tarfile.TarFile.extractall).parameters else {{}}
                for stale_dir in (work / "src", work / "benchmarks", work / "repo" / "src", work / "repo" / "benchmarks"):
                    if stale_dir.is_dir():
                        shutil.rmtree(stale_dir, ignore_errors=True)
                with tarfile.open("/content/ecogym_code.tar.gz", "r:gz") as tf:
                    tf.extractall(work, **tar_kw)
                agc_tgz = Path("/content/agc_data.tar.gz")
                if agc_tgz.is_file():
                    with tarfile.open(agc_tgz, "r:gz") as tf:
                        tf.extractall(data, **tar_kw)

                env = os.environ.copy()
                env["MPLBACKEND"] = "Agg"
                env["HF_HOME"] = str(hf_cache)
                env["HUGGINGFACE_HUB_CACHE"] = str(hf_cache / "hub")
                env_cmd = [
                    sys.executable,
                    str(work / "benchmarks" / "external_baselines" / "env_setup.py"),
                    "--profile", "{profile}",
                    "--repo-root", str(work),
                    "--include-optional",
                    "--include-tabpfn",
                    "--quiet",
                ]
                print("[remote] Running env_setup:", " ".join(env_cmd), flush=True)
                subprocess.run(env_cmd, env=env, check=True)
                """
            )
            colab_exec_python(
                args.session,
                setup_code,
                env=env,
                config_path=args.config,
                auth=args.auth,
                timeout_idle=0.0,
                capture=False,
                check=True,
            )

        run_code = textwrap.dedent(
            f"""
            import os, subprocess, sys, time
            from pathlib import Path

            os.chdir("{REMOTE_WORK_ROOT}")
            env = os.environ.copy()
            env["MPLBACKEND"] = "Agg"
            env["PYTHONUNBUFFERED"] = "1"
            env["TOKENIZERS_PARALLELISM"] = "false"
            env["HF_HOME"] = "/content/hf_cache"
            env["HUGGINGFACE_HUB_CACHE"] = "/content/hf_cache/hub"
            env["ECOGYM_DATA_ROOT"] = "{REMOTE_DATA_ROOT}"
            env["PYTHONPATH"] = "{REMOTE_WORK_ROOT}:{REMOTE_WORK_ROOT}/src:" + env.get("PYTHONPATH", "")
            cmd = {json.dumps(runner_cmd)}
            cmd[0] = sys.executable
            print("[remote] Running v2 runner:", " ".join(cmd), flush=True)
            t0 = time.time()
            proc = subprocess.run(cmd, env=env)
            print(f"[remote] v2 runner finished rc={{proc.returncode}} in {{time.time() - t0:.1f}}s", flush=True)
            if proc.returncode != 0:
                raise SystemExit(proc.returncode)
            """
        )
        try:
            colab_exec_python(
                args.session,
                run_code,
                env=env,
                config_path=args.config,
                auth=args.auth,
                timeout_idle=0.0,
                capture=False,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            print(f"[colab-ops] run-v2 exited with rc={exc.returncode}; pulling partial JSONs...", file=sys.stderr)
            rc = exc.returncode

        pull_ns = argparse.Namespace(
            session=args.session,
            results_dir=str(local_results),
            remote_dir=remote_results,
            overwrite=True,
            proxy=args.proxy,
            config=args.config,
            auth=args.auth,
        )
        cmd_pull(pull_ns)
    finally:
        tmp_dir_ctx.cleanup()
        if not args.keep_alive:
            print(f"[colab-ops] Releasing Colab VM session={args.session}...", flush=True)
            _run(
                _colab_cmd("stop", "-s", args.session, config_path=args.config, auth=args.auth),
                env=env,
                check=False,
            )

    if args.aggregate and mode != "smoke":
        print(
            f"[colab-ops] Re-running benchmarks.external_baselines.aggregate --protocol {protocol} locally...",
            flush=True,
        )
        agg_env = os.environ.copy()
        agg_env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
        agg_env.setdefault("ECOGYM_DATA_ROOT", str(DEFAULT_LOCAL_DATA_ROOT))
        _run(
            [
                sys.executable,
                "-m",
                "benchmarks.external_baselines.aggregate",
                "--protocol",
                protocol,
                "--results-dir",
                str(local_results),
            ],
            env=agg_env,
            check=False,
        )
    return rc


def cmd_run_all(args: argparse.Namespace) -> int:
    """Provision -> stage -> capture hardware -> run suite(s) -> pull -> stop (with guaranteed cleanup)."""
    env = _build_env(args.proxy)
    if cmd_provision(args) != 0:
        return 1
    rc = 0
    try:
        hw_path = Path(args.results_dir) / f"_hardware_{args.session}.json"
        hw = capture_hardware(
            args.session,
            env=env,
            config_path=args.config,
            auth=args.auth,
            out_local=hw_path,
        )
        print(
            f"[colab-ops] Verified hardware on {args.session}: "
            f"CPUs={hw.get('cpu_count')} GPU={hw.get('cuda_device_name') or hw.get('nvidia_smi') or 'CPU-only'}"
        )
        cmd_stage(args)
        for suite in args.suites:
            suite_ns = argparse.Namespace(**vars(args))
            suite_ns.suite = suite
            suite_ns.script_args = args.script_args
            t0 = time.time()
            try:
                cmd_run_suite(suite_ns)
            except subprocess.CalledProcessError as exc:
                print(f"[colab-ops] Suite {suite} failed (rc={exc.returncode}) after {time.time() - t0:.1f}s", file=sys.stderr)
                rc = exc.returncode
            # Pull partial results right after each suite so nothing is lost
            cmd_pull(args)
    finally:
        if not args.keep_alive:
            print(f"[colab-ops] Releasing Colab VM session={args.session}...")
            _run(
                _colab_cmd("stop", "-s", args.session, config_path=args.config, auth=args.auth),
                env=env,
                check=False,
            )
    return rc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EcologyRSI-DSH Google Colab & Drive runner")
    p.add_argument("--config", default=None, help="Optional isolated colab-cli session state JSON path")
    p.add_argument("--auth", default=None, choices=["oauth2", "adc"], help="colab-cli auth mode")
    p.add_argument("--proxy", default=None, help="Optional HTTP/HTTPS proxy URL (e.g. http://127.0.0.1:7890)")

    sub = p.add_subparsers(dest="command", required=True)

    sp_check = sub.add_parser("check", help="Check colab-cli and gdrive auth status non-interactively")
    sp_check.set_defaults(func=cmd_check)

    sp_prov = sub.add_parser("provision", help="Create a Colab CPU or GPU session")
    sp_prov.add_argument("-s", "--session", required=True)
    sp_prov.add_argument("--gpu", default="none", help="none | auto | T4 | L4 | A100 | G4 | H100")
    sp_prov.add_argument("--high-mem", action="store_true")
    sp_prov.set_defaults(func=cmd_provision)

    sp_hw = sub.add_parser("hardware", help="Probe and record Colab runtime CPU/RAM/GPU hardware")
    sp_hw.add_argument("-s", "--session", required=True)
    sp_hw.add_argument("--out", default=None, help="Local JSON path to save hardware info")
    sp_hw.set_defaults(func=cmd_hardware)

    sp_stage = sub.add_parser("stage", help="Upload code (+ AGC data) and install profile deps")
    sp_stage.add_argument("-s", "--session", required=True)
    sp_stage.add_argument("--profile", choices=["cpu", "gpu"], required=True)
    sp_stage.add_argument("--with-agc-data", action="store_true")
    sp_stage.add_argument("--data-root", default=str(DEFAULT_LOCAL_DATA_ROOT))
    sp_stage.add_argument("--code-tarball", default=None)
    sp_stage.add_argument("--data-tarball", default=None)
    sp_stage.add_argument("--skip-pip", action="store_true")
    sp_stage.add_argument("--include-automl", action="store_true")
    sp_stage.add_argument("--extra-packages", nargs="*", default=[])
    sp_stage.set_defaults(func=cmd_stage)

    sp_run = sub.add_parser("run", help="Run a baseline script inside an active Colab session")
    sp_run.add_argument("-s", "--session", required=True)
    sp_run.add_argument("--suite", required=True, help="microcosm_cpu | greenhouse_cpu | microcosm_gpu | greenhouse_gpu | relative script path")
    sp_run.add_argument("--omp-threads", type=int, default=None, help="Set OMP/OPENBLAS/MKL_NUM_THREADS")
    sp_run.add_argument("script_args", nargs=argparse.REMAINDER, help="Arguments passed through to the baseline script")
    sp_run.set_defaults(func=cmd_run_suite)

    sp_pull = sub.add_parser("pull", help="Pull result JSONs from Colab session back to local repo")
    sp_pull.add_argument("-s", "--session", required=True)
    sp_pull.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    sp_pull.add_argument("--remote-dir", default=REMOTE_RESULTS_DIR)
    sp_pull.add_argument("--overwrite", action="store_true")
    sp_pull.set_defaults(func=cmd_pull)

    sp_bundle = sub.add_parser("export-bundle", help="Build reusable local code (+ AGC data) tarballs")
    sp_bundle.add_argument("--out-dir", required=True)
    sp_bundle.add_argument("--with-agc-data", action="store_true")
    sp_bundle.add_argument("--data-root", default=str(DEFAULT_LOCAL_DATA_ROOT))
    sp_bundle.set_defaults(func=cmd_export_bundle)

    sp_stop = sub.add_parser("stop", help="Stop a Colab session (or --all)")
    sp_stop.add_argument("-s", "--session", default=None)
    sp_stop.add_argument("--all", action="store_true")
    sp_stop.set_defaults(func=cmd_stop)

    sp_rsess = sub.add_parser("rest-sessions", help="List live Colab assignments via HTTPS REST (no WebSocket)")
    sp_rsess.set_defaults(func=cmd_rest_sessions)

    sp_rup = sub.add_parser("rest-upload", help="Upload local:remote files to a live Colab session via HTTPS REST")
    sp_rup.add_argument("--endpoint", default="", help="Optional Colab endpoint ID (defaults to first active)")
    sp_rup.add_argument("files", nargs="+", help="Pairs of local_path:remote_path (e.g. a.tgz:content/a.tgz)")
    sp_rup.set_defaults(func=cmd_rest_upload)

    sp_rpull = sub.add_parser("rest-pull", help="Recursively pull result files from a live Colab session via HTTPS REST")
    sp_rpull.add_argument("--endpoint", default="", help="Optional Colab endpoint ID (defaults to first active)")
    sp_rpull.add_argument("--remote-dir", default="content/ecogym_results")
    sp_rpull.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    sp_rpull.add_argument("--overwrite", action="store_true")
    sp_rpull.set_defaults(func=cmd_rest_pull)

    sp_drive = sub.add_parser("drive-scan", help="Search Google Drive for V9 backups and AGC datasets")
    sp_drive.set_defaults(func=cmd_drive_scan)

    sp_ref = sub.add_parser(
        "run-audited-refresh",
        help="Consolidated L4/A100 run: Phase A (patched CPU) + Phase B (patched Microcosm GPU) + Phase C (15 pending GH GPU), pull, stop, aggregate",
    )
    sp_ref.add_argument("-s", "--session", default="ecogym-l4-refresh")
    sp_ref.add_argument("--gpu", default="L4", help="L4 | A100 | auto (L4->T4->A100) | T4")
    sp_ref.add_argument("--code-tarball", default="build/colab_bundles/ecogym_code.tar.gz")
    sp_ref.add_argument("--data-tarball", default="build/colab_bundles/ecogym_agc_data.tar.gz")
    sp_ref.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    sp_ref.add_argument("--keep-alive", action="store_true")
    sp_ref.add_argument("--no-aggregate", dest="aggregate", action="store_false", default=True)
    sp_ref.add_argument("--dry-run", action="store_true", help="Print resolved execution plan without provisioning a VM")
    sp_ref.set_defaults(func=cmd_run_audited_refresh)

    sp_fin = sub.add_parser(
        "finish-greenhouse-gpu",
        help="Run ONLY the remaining 15 Greenhouse GPU JSONs on Colab GPU, pull locally, stop VM, and re-aggregate",
    )
    sp_fin.add_argument("-s", "--session", default="ecogym-gh-gpu")
    sp_fin.add_argument("--gpu", default="auto", help="auto (L4->T4->A100) | L4 | A100 | T4")
    sp_fin.add_argument("--code-tarball", default="build/colab_bundles/ecogym_code.tar.gz")
    sp_fin.add_argument("--data-tarball", default="build/colab_bundles/ecogym_agc_data.tar.gz")
    sp_fin.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    sp_fin.add_argument("--overwrite", action="store_true")
    sp_fin.add_argument("--keep-alive", action="store_true")
    sp_fin.add_argument("--no-aggregate", dest="aggregate", action="store_false", default=True)
    sp_fin.add_argument("--dry-run", action="store_true", help="Print resolved execution plan without provisioning a VM")
    sp_fin.set_defaults(func=cmd_finish_greenhouse_gpu)

    sp_v2 = sub.add_parser(
        "run-v2",
        help="End-to-end Control World Model (protocol v2_disjoint @2 or legacy v2 @1) run on Colab L4/A100",
    )
    sp_v2.add_argument("-s", "--session", default="ecogym-l4-v2")
    sp_v2.add_argument("--protocol", choices=["v2_disjoint", "v2"], default="v2_disjoint")
    sp_v2.add_argument("--gpu", default="L4", help="L4 | A100 | auto | T4 | none")
    sp_v2.add_argument("--mode", choices=["smoke", "standard", "full"], default="standard")
    sp_v2.add_argument("--domain", choices=["all", "greenhouse", "microcosm"], default="all")
    sp_v2.add_argument("--seeds", default="0,1,2", help="Multi-seed list (default: 0,1,2)")
    sp_v2.add_argument("--all-methods-multiseed", action="store_true")
    sp_v2.add_argument("--methods", nargs="+", default=None)
    sp_v2.add_argument("--probe-sample-size", type=int, default=None)
    sp_v2.add_argument("--include-chronos3", action="store_true")
    sp_v2.add_argument("--skip-cpu", action="store_true")
    sp_v2.add_argument("--skip-gpu", action="store_true")
    sp_v2.add_argument("--n-jobs", type=int, default=8)
    sp_v2.add_argument("--code-tarball", default=None)
    sp_v2.add_argument("--data-tarball", default=None)
    sp_v2.add_argument("--data-root", default=str(DEFAULT_LOCAL_DATA_ROOT))
    sp_v2.add_argument("--results-dir", default=None)
    sp_v2.add_argument("--remote-results-dir", default=None)
    sp_v2.add_argument("--skip-provision", action="store_true")
    sp_v2.add_argument("--skip-setup", action="store_true")
    sp_v2.add_argument("--force", action="store_true")
    sp_v2.add_argument("--keep-alive", action="store_true")
    sp_v2.add_argument("--no-aggregate", dest="aggregate", action="store_false", default=True)
    sp_v2.add_argument("--dry-run", action="store_true")
    sp_v2.set_defaults(func=cmd_run_v2)

    sp_all = sub.add_parser("run-all", help="End-to-end provision -> stage -> run -> pull -> stop")
    sp_all.add_argument("-s", "--session", required=True)
    sp_all.add_argument("--profile", choices=["cpu", "gpu"], required=True)
    sp_all.add_argument("--gpu", default="none", help="none | auto | T4 | L4 | A100")
    sp_all.add_argument("--high-mem", action="store_true")
    sp_all.add_argument("--with-agc-data", action="store_true")
    sp_all.add_argument("--data-root", default=str(DEFAULT_LOCAL_DATA_ROOT))
    sp_all.add_argument("--code-tarball", default=None)
    sp_all.add_argument("--data-tarball", default=None)
    sp_all.add_argument("--skip-pip", action="store_true")
    sp_all.add_argument("--include-automl", action="store_true")
    sp_all.add_argument("--extra-packages", nargs="*", default=[])
    sp_all.add_argument("--suites", nargs="+", required=True, help="Ordered list of suites to run")
    sp_all.add_argument("--omp-threads", type=int, default=None)
    sp_all.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    sp_all.add_argument("--overwrite", action="store_true")
    sp_all.add_argument("--keep-alive", action="store_true")
    sp_all.add_argument("script_args", nargs=argparse.REMAINDER)
    sp_all.set_defaults(func=cmd_run_all)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
