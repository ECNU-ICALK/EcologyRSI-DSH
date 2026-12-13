#!/usr/bin/env python3
"""Colab-safe environment bootstrapper and dependency verifier for EcologyRSI-DSH baselines.

Guarantees:
1. Single source of truth via ``requirements-colab-cpu.txt`` & ``requirements-colab-gpu.txt``.
2. Snapshots preinstalled ``torch``, ``torchvision``, ``torchaudio``, and ``numpy`` into a
   temporary pip constraints file (``-c``) so installing baseline packages NEVER clobbers
   Google Colab's CUDA-matched PyTorch or breaks NumPy/scikit-learn ABIs.
3. Enforces ``scikit-learn>=1.6,<1.10`` and ``MPLBACKEND=Agg`` (fixing Colab's
   ``matplotlib_inline`` subprocess failures and ``pytabkit`` import ValueErrors).
4. Installs ``ecogym`` editable with ``--no-build-isolation --no-deps``.
5. Verifies CUDA availability did not regress during installation and prints a structured
   import/hardware health report (failing loudly with non-zero exit code on core failures).

Usage:
    python benchmarks/external_baselines/env_setup.py --profile gpu --include-optional
    python benchmarks/external_baselines/env_setup.py --profile cpu --check-only
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
CPU_REQ_FILE = BENCH_DIR / "requirements-colab-cpu.txt"
GPU_REQ_FILE = BENCH_DIR / "requirements-colab-gpu.txt"

# Packages pinned to their already-installed version (when present) in pip constraints
# so Colab's preinstalled CUDA PyTorch and NumPy stack stay untouched.
PRESERVED_PREINSTALLED = ("torch", "torchvision", "torchaudio", "numpy")

# Extra safety constraints always enforced during pip resolution.
STATIC_CONSTRAINTS = (
    "scikit-learn>=1.6,<1.10",
)

# Best-effort optional GPU packages installed individually so resolver conflicts
# never disrupt the core GPU stack. Never install `tirex-ts` (v1) for TiRex-2.
# `tabpfn` is installed best-effort here too so open-weights `TabPFNv2_Pooled` works
# out-of-the-box on Colab without HF_TOKEN.
GPU_OPTIONAL_PACKAGES = (
    "timesfm[torch,xreg]",
    "tirex-2",
    "tabpfn",
)

# Strictly opt-in packages (legacy alias for tabpfn; heavy AutoML with strict pins).
TABPFN_PACKAGES = ("tabpfn",)
AUTOML_PACKAGES = ("autogluon.tabular", "autogluon.timeseries")

# Core modules that MUST import cleanly for each profile.
CPU_REQUIRED_IMPORTS: tuple[tuple[str, str], ...] = (
    ("ecogym", "ecogym"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
    ("lightgbm", "lightgbm"),
    ("xgboost", "xgboost"),
    ("catboost", "catboost"),
    ("matplotlib", "matplotlib"),
)

# Recommended CPU modules (gracefully skipped by scripts if absent, warned in health check).
CPU_RECOMMENDED_IMPORTS: tuple[tuple[str, str], ...] = (
    ("statsforecast", "statsforecast"),
    ("pysindy", "pysindy"),
)

GPU_REQUIRED_IMPORTS: tuple[tuple[str, str], ...] = (
    ("torch", "torch"),
    ("chronos", "chronos-forecasting"),
    ("tabicl", "tabicl"),
    ("pytabkit", "pytabkit"),
    ("tabm", "tabm"),
)

GPU_OPTIONAL_IMPORTS: tuple[tuple[str, str], ...] = (
    ("timesfm", "timesfm[torch,xreg]"),
    ("tirex2", "tirex-2"),
    ("tabpfn", "tabpfn"),
)


def _installed_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def _parse_requirements(path: Path) -> list[str]:
    """Recursively read requirement specs from a requirements file (resolving ``-r``)."""
    specs: list[str] = []
    if not path.is_file():
        raise FileNotFoundError(f"Requirements file not found: {path}")
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith(("-r ", "--requirement ")):
            nested = line.split(None, 1)[1].strip()
            specs.extend(_parse_requirements((path.parent / nested).resolve()))
            continue
        specs.append(line)
    # Deduplicate preserving order
    seen: set[str] = set()
    deduped: list[str] = []
    for item in specs:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


def probe_torch_cuda(python_exe: str = sys.executable) -> dict[str, Any]:
    """Probe PyTorch and CUDA state in a fresh subprocess (reflecting newly installed wheels)."""
    probe_src = (
        "import json, os\n"
        "os.environ.setdefault('MPLBACKEND', 'Agg')\n"
        "info = {'installed': False, 'version': None, 'cuda_version': None, "
        "'cuda_available': False, 'device_name': None, 'vram_gb': None, "
        "'compute_capability': None, 'bf16_native': False}\n"
        "try:\n"
        "    import torch\n"
        "    info['installed'] = True\n"
        "    info['version'] = str(getattr(torch, '__version__', ''))\n"
        "    info['cuda_version'] = getattr(getattr(torch, 'version', None), 'cuda', None)\n"
        "    if torch.cuda.is_available():\n"
        "        info['cuda_available'] = True\n"
        "        props = torch.cuda.get_device_properties(0)\n"
        "        info['device_name'] = str(props.name)\n"
        "        info['vram_gb'] = round(float(props.total_memory) / (1024**3), 2)\n"
        "        info['compute_capability'] = [int(props.major), int(props.minor)]\n"
        "        try:\n"
        "            info['bf16_native'] = bool(torch.cuda.is_bf16_supported(including_emulation=False))\n"
        "        except TypeError:\n"
        "            info['bf16_native'] = bool(props.major >= 8)\n"
        "except Exception as exc:\n"
        "    info['error'] = f'{type(exc).__name__}: {exc}'\n"
        "print(json.dumps(info))\n"
    )
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    proc = subprocess.run(
        [python_exe, "-c", probe_src],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        try:
            return json.loads(proc.stdout.strip().splitlines()[-1])
        except json.JSONDecodeError:
            pass
    return {
        "installed": False,
        "cuda_available": False,
        "error": (proc.stderr or proc.stdout).strip()[:400],
    }


_CUDA_LOCAL_TAG_RE = re.compile(r"\+(cu\d+)\b")


def _snapshot_preserved_versions(python_exe: str = sys.executable) -> dict[str, str | None]:
    """Read installed versions of PRESERVED_PREINSTALLED in ``python_exe``."""
    if Path(python_exe).resolve() == Path(sys.executable).resolve():
        return {pkg: _installed_version(pkg) for pkg in PRESERVED_PREINSTALLED}
    code = (
        "import importlib.metadata, json\n"
        f"pkgs = {list(PRESERVED_PREINSTALLED)!r}\n"
        "out = {}\n"
        "for p in pkgs:\n"
        "    try:\n"
        "        out[p] = importlib.metadata.version(p)\n"
        "    except Exception:\n"
        "        out[p] = None\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.run([python_exe, "-c", code], capture_output=True, text=True, check=False)
    return json.loads(proc.stdout.strip()) if proc.returncode == 0 and proc.stdout.strip() else {}


def format_constraint_pin(pkg: str, version: str) -> str:
    """Format a pip constraint line safe for ``+cuNNN`` local version tags.

    In PEP 440, ``==<public_version>`` (e.g. ``torch==2.6.0``) matches BOTH already-installed
    ``2.6.0+cu124`` AND public PyPI metadata, preventing pip from failing with
    ``No matching distribution found for torch==2.6.0+cu124`` while keeping preinstalled
    CUDA wheels untouched under ``--upgrade-strategy only-if-needed``.
    """
    public_ver = version.split("+", 1)[0].strip()
    return f"{pkg}=={public_ver}" if public_ver else f"{pkg}=={version}"


def detect_pytorch_extra_index_urls(versions: dict[str, str | None]) -> list[str]:
    """Detect PyTorch CUDA wheel index URLs from ``+cuNNN`` local tags on torch packages."""
    urls: list[str] = []
    for pkg in ("torch", "torchvision", "torchaudio"):
        ver = versions.get(pkg) or ""
        m = _CUDA_LOCAL_TAG_RE.search(ver)
        if m:
            url = f"https://download.pytorch.org/whl/{m.group(1)}"
            if url not in urls:
                urls.append(url)
    return urls


def build_constraints_lines(
    python_exe: str = sys.executable,
    *,
    versions: dict[str, str | None] | None = None,
) -> list[str]:
    """Snapshot preinstalled PyTorch/NumPy versions into pip constraints lines."""
    vers = versions if versions is not None else _snapshot_preserved_versions(python_exe)
    lines: list[str] = []
    for pkg in PRESERVED_PREINSTALLED:
        ver = vers.get(pkg)
        if ver:
            lines.append(format_constraint_pin(pkg, ver))
    lines.extend(STATIC_CONSTRAINTS)
    return lines


def _run_pip(
    args: Sequence[str],
    *,
    python_exe: str = sys.executable,
    use_uv: bool = False,
    quiet: bool = False,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")
    if use_uv and shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", python_exe]
        if quiet:
            cmd.append("-q")
        cmd.extend(args)
    else:
        cmd = [python_exe, "-m", "pip", "install"]
        if quiet:
            cmd.append("-q")
        cmd.extend(args)
    return subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)


def verify_imports(
    profile: str,
    *,
    python_exe: str = sys.executable,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Run a clean subprocess import check across required, recommended, and optional packages."""
    required = list(CPU_REQUIRED_IMPORTS) + (list(GPU_REQUIRED_IMPORTS) if profile == "gpu" else [])
    recommended = list(CPU_RECOMMENDED_IMPORTS)
    optional = list(GPU_OPTIONAL_IMPORTS) if profile == "gpu" else []

    check_code = (
        "import importlib, importlib.metadata, json, os, sys\n"
        "os.environ['MPLBACKEND'] = 'Agg'\n"
        f"for p in ({str(repo_root)!r}, {str(repo_root / 'src')!r}):\n"
        "    if p not in sys.path:\n"
        "        sys.path.insert(0, p)\n"
        "def check(pairs):\n"
        "    out = {}\n"
        "    for mod, dist in pairs:\n"
        "        try:\n"
        "            m = importlib.import_module(mod)\n"
        "            ver = getattr(m, '__version__', None)\n"
        "            if not ver:\n"
        "                try:\n"
        "                    ver = importlib.metadata.version(dist.split('[')[0])\n"
        "                except Exception:\n"
        "                    ver = 'imported'\n"
        "            extra = {}\n"
        "            if mod == 'timesfm':\n"
        "                extra['has_2p5_torch'] = hasattr(m, 'TimesFM_2p5_200M_torch')\n"
        "            out[mod] = {'ok': True, 'version': str(ver), **extra}\n"
        "        except Exception as exc:\n"
        "            out[mod] = {'ok': False, 'error': f'{type(exc).__name__}: {str(exc)[:240]}'}\n"
        "    return out\n"
        f"res = {{'required': check({required!r}), 'recommended': check({recommended!r}), 'optional': check({optional!r})}}\n"
        "print(json.dumps(res))\n"
    )
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    proc = subprocess.run([python_exe, "-c", check_code], env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        return {
            "required": {},
            "recommended": {},
            "optional": {},
            "probe_error": (proc.stderr or proc.stdout).strip()[:500],
        }
    return json.loads(proc.stdout.strip().splitlines()[-1])


def setup_environment(
    *,
    profile: str = "gpu",
    repo_root: Path = REPO_ROOT,
    python_exe: str = sys.executable,
    check_only: bool = False,
    include_optional: bool = True,
    include_tabpfn: bool = False,
    include_automl: bool = False,
    use_uv: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
    """Install and verify Colab-safe dependencies without breaking preinstalled CUDA PyTorch."""
    os.environ["MPLBACKEND"] = "Agg"
    pre_torch = probe_torch_cuda(python_exe)
    preserved_versions = _snapshot_preserved_versions(python_exe)
    constraints = build_constraints_lines(python_exe, versions=preserved_versions)
    extra_index_urls = detect_pytorch_extra_index_urls(preserved_versions)
    install_log: list[dict[str, Any]] = []

    if not check_only:
        # 1. Editable install of ecogym without touching any dependencies.
        r_eco = _run_pip(
            ["--no-build-isolation", "--no-deps", "-e", str(repo_root)],
            python_exe=python_exe,
            use_uv=use_uv,
            quiet=quiet,
        )
        install_log.append(
            {
                "step": "editable_ecogym",
                "rc": r_eco.returncode,
                "stderr_tail": r_eco.stderr.strip()[-300:] if r_eco.returncode != 0 else "",
            }
        )
        if r_eco.returncode != 0:
            raise RuntimeError(f"Failed editable install of ecogym: {r_eco.stderr.strip()[-500:]}")

        req_file = GPU_REQ_FILE if profile == "gpu" else CPU_REQ_FILE
        core_specs = _parse_requirements(req_file)

        with tempfile.TemporaryDirectory(prefix="ecogym_pip_constraints_") as tmp:
            c_file = Path(tmp) / "constraints.txt"
            c_file.write_text("\n".join(constraints) + "\n", encoding="utf-8")

            base_flags = ["-c", str(c_file)]
            for idx_url in extra_index_urls:
                base_flags.extend(["--extra-index-url", idx_url])
            if not (use_uv and shutil.which("uv")):
                base_flags.extend(["--upgrade-strategy", "only-if-needed"])

            # 2. Core packages (bulk first, then individual fallback preserving constraints).
            r_bulk = _run_pip(base_flags + core_specs, python_exe=python_exe, use_uv=use_uv, quiet=quiet)
            install_log.append(
                {
                    "step": f"core_{profile}_bulk",
                    "packages": core_specs,
                    "rc": r_bulk.returncode,
                    "stderr_tail": r_bulk.stderr.strip()[-400:] if r_bulk.returncode != 0 else "",
                }
            )
            if r_bulk.returncode != 0:
                for spec in core_specs:
                    r_one = _run_pip(base_flags + [spec], python_exe=python_exe, use_uv=use_uv, quiet=quiet)
                    install_log.append(
                        {
                            "step": f"core_fallback:{spec}",
                            "rc": r_one.returncode,
                            "stderr_tail": r_one.stderr.strip()[-300:] if r_one.returncode != 0 else "",
                        }
                    )

            # 3. Best-effort optional GPU packages (installed individually, always constrained).
            opt_list: list[str] = []
            if profile == "gpu" and include_optional:
                opt_list.extend(GPU_OPTIONAL_PACKAGES)
            if profile == "gpu" and include_tabpfn:
                for p in TABPFN_PACKAGES:
                    if p not in opt_list:
                        opt_list.append(p)
            if include_automl:
                for p in AUTOML_PACKAGES:
                    if p not in opt_list:
                        opt_list.append(p)

            for pkg in opt_list:
                r_opt = _run_pip(base_flags + [pkg], python_exe=python_exe, use_uv=use_uv, quiet=quiet)
                install_log.append(
                    {
                        "step": f"optional:{pkg}",
                        "rc": r_opt.returncode,
                        "stderr_tail": r_opt.stderr.strip()[-300:] if r_opt.returncode != 0 else "",
                    }
                )

    post_torch = probe_torch_cuda(python_exe)
    imports = verify_imports(profile, python_exe=python_exe, repo_root=repo_root)

    cuda_regressed = bool(pre_torch.get("cuda_available") and not post_torch.get("cuda_available"))
    torch_changed = bool(
        pre_torch.get("installed")
        and post_torch.get("installed")
        and pre_torch.get("version") != post_torch.get("version")
    )
    missing_required = [mod for mod, info in imports.get("required", {}).items() if not info.get("ok")]
    missing_recommended = [mod for mod, info in imports.get("recommended", {}).items() if not info.get("ok")]
    ok = (not cuda_regressed) and (not missing_required) and ("probe_error" not in imports)

    return {
        "ok": ok,
        "profile": profile,
        "check_only": check_only,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "mplbackend": os.environ.get("MPLBACKEND"),
        "constraints": constraints,
        "extra_index_urls": extra_index_urls,
        "pre_torch": pre_torch,
        "post_torch": post_torch,
        "cuda_regressed": cuda_regressed,
        "torch_version_changed": torch_changed,
        "missing_required": missing_required,
        "missing_recommended": missing_recommended,
        "imports": imports,
        "install_log": install_log,
    }


def _print_report(report: dict[str, Any]) -> None:
    print(f"[env_setup] profile={report['profile']} | ok={report['ok']} | python={report['python']} | MPLBACKEND={report['mplbackend']}")
    post = report["post_torch"]
    if post.get("installed"):
        gpu_desc = (
            f"{post.get('device_name')} ({post.get('vram_gb')} GB, sm={post.get('compute_capability')}, bf16_native={post.get('bf16_native')})"
            if post.get("cuda_available")
            else "CPU only"
        )
        print(f"  PyTorch: {post.get('version')} | CUDA={post.get('cuda_available')} | {gpu_desc}")
    else:
        print("  PyTorch: not installed")

    if report["cuda_regressed"]:
        print("  [ERROR] CUDA PyTorch REGRESSED during pip install! Restart runtime and re-run with constraints.", file=sys.stderr)
    elif report["torch_version_changed"]:
        print(
            f"  [WARN] PyTorch version changed: {report['pre_torch'].get('version')} -> {post.get('version')}",
            file=sys.stderr,
        )

    for group in ("required", "recommended", "optional"):
        entries = report["imports"].get(group, {})
        if not entries:
            continue
        print(f"  [{group.upper()}]")
        for mod, info in entries.items():
            if info.get("ok"):
                extra = ""
                if "has_2p5_torch" in info:
                    extra = f" (TimesFM_2p5_200M_torch={info['has_2p5_torch']})"
                print(f"    OK   {mod:16s} {info.get('version')}{extra}")
            else:
                tag = "FAIL" if group == "required" else "SKIP"
                print(f"    {tag} {mod:16s} {info.get('error')}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Colab-safe dependency installer & verifier for EcologyRSI-DSH baselines.")
    p.add_argument("--profile", choices=("cpu", "gpu"), default="gpu", help="Target runtime profile (default: gpu).")
    p.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root containing pyproject.toml.")
    p.add_argument("--python", dest="python_exe", default=sys.executable, help="Python interpreter to target.")
    p.add_argument("--check-only", action="store_true", help="Do not run pip; only verify imports and CUDA.")
    opt_group = p.add_mutually_exclusive_group()
    opt_group.add_argument(
        "--include-optional",
        dest="include_optional",
        action="store_true",
        default=True,
        help="Install optional GPU TSFMs/TabFM (timesfm[torch,xreg], tirex-2, tabpfn) [default].",
    )
    opt_group.add_argument(
        "--no-optional",
        dest="include_optional",
        action="store_false",
        help="Skip optional GPU TSFMs/TabFM (timesfm[torch,xreg], tirex-2, tabpfn).",
    )
    p.add_argument("--include-tabpfn", action="store_true", help="Explicitly install tabpfn (open TabPFNv2 + gated TabPFN25).")
    p.add_argument("--include-automl", action="store_true", help="Also install autogluon.tabular / autogluon.timeseries.")
    p.add_argument("--use-uv", action="store_true", help="Use `uv pip install` when uv is available.")
    p.add_argument("--quiet", action="store_true", help="Pass -q to pip.")
    p.add_argument("--json", dest="as_json", action="store_true", help="Emit full JSON report to stdout.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = setup_environment(
        profile=args.profile,
        repo_root=args.repo_root.resolve(),
        python_exe=args.python_exe,
        check_only=args.check_only,
        include_optional=args.include_optional,
        include_tabpfn=args.include_tabpfn,
        include_automl=args.include_automl,
        use_uv=args.use_uv,
        quiet=args.quiet,
    )
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        _print_report(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
