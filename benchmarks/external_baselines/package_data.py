"""Package EcologyRSI-DSH code and optional AGC greenhouse CSV data for Google Colab.

Produces clean, deterministic ``.tar.gz`` (or ``.zip``) archives:
1. Code bundle (``ecogym_code.tar.gz``): ``pyproject.toml``, ``MANIFEST.in``,
   ``README.md``, ``LICENSE``, ``NOTICE``, ``src/`` (including bundled microcosm
   CSVs), and ``benchmarks/external_baselines/`` (excluding caches and results).
2. AGC CSV data bundle (``ecogym_agc_data.tar.gz``): exact loader source CSVs
   under ``greenhouse/agc_cucumber_2018/`` and ``greenhouse/agc_tomato_2019/``,
   excluding ``_archives/``, PDFs, and OS metadata (~10-15 MB compressed).

Usage:
    PYTHONPATH=src:. python -m benchmarks.external_baselines.package_data \\
        --out-dir build/colab_bundles --include-agc
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
import tempfile
import zipfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from ecogym.data.catalog import dataset_spec
from ecogym.data.loaders import source_files
from ecogym.domains import load_domains

GREENHOUSE_DATASETS: tuple[str, ...] = ("agc_cucumber_2018", "agc_tomato_2019")


def _resolve_data_root(data_root: str | Path | None = None) -> Path:
    """Lightweight data-root resolver (zero pandas / core.py import for minimal .venv)."""
    if data_root is not None:
        return Path(data_root).expanduser().resolve()
    env_root = os.environ.get("ECOGYM_DATA_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    for cand in (
        Path.home() / ".ecologyrsi-dsh" / "data",
        Path.home() / ".ecogym" / "data",
        Path("/content/ecogym_data"),
        Path("/content/ecogym_bench/ecogym_data"),
    ):
        if (cand / "greenhouse").is_dir():
            return cand.resolve()
    return (Path.home() / ".ecologyrsi-dsh" / "data").resolve()

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "build" / "colab_bundles"

_ROOT_META_FILES = ("pyproject.toml", "MANIFEST.in", "README.md", "LICENSE", "NOTICE")
_EXCLUDED_DIR_NAMES = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".git",
        ".venv",
        ".ipynb_checkpoints",
        ".tasks",
        "smoke_results",
        "smoke_results_v2",
        "_synthetic_greenhouse_data",
    }
)
_EXCLUDED_FILE_NAMES = frozenset({".DS_Store", "Thumbs.db"})
_EXCLUDED_SUFFIXES = (".pyc", ".pyo", ".pyd", ".so", ".tar.gz", ".tgz", ".zip")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _should_skip_code_path(path: Path, rel: Path, *, include_results: bool) -> bool:
    parts = rel.parts
    if any(p in _EXCLUDED_DIR_NAMES or p.endswith(".egg-info") for p in parts):
        return True
    if len(parts) >= 3 and parts[:2] == ("benchmarks", "external_baselines") and parts[2] in (
        "smoke_results",
        "smoke_results_v2",
        "smoke_results_v2_disjoint",
    ):
        return True
    if not include_results and len(parts) >= 3 and parts[:2] == ("benchmarks", "external_baselines") and parts[2] in (
        "results",
        "results_v2_control",
        "results_v2_control_disjoint",
    ):
        return True
    if path.name in _EXCLUDED_FILE_NAMES:
        return True
    lower = path.name.lower()
    if any(lower.endswith(suf) for suf in _EXCLUDED_SUFFIXES):
        return True
    return False


def _collect_code_files(repo_root: Path, *, include_results: bool = False) -> list[tuple[Path, str]]:
    entries: list[tuple[Path, str]] = []
    for name in _ROOT_META_FILES:
        p = repo_root / name
        if p.is_file():
            entries.append((p, name))

    for root_dir in ("src", "benchmarks/external_baselines"):
        base = repo_root / root_dir
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(repo_root)
            if _should_skip_code_path(p, rel, include_results=include_results):
                continue
            entries.append((p, rel.as_posix()))

    # Also ensure benchmarks/__init__.py is optional; package works via namespace package if omitted.
    bench_init = repo_root / "benchmarks" / "__init__.py"
    if bench_init.is_file():
        entries.append((bench_init, "benchmarks/__init__.py"))

    entries.sort(key=lambda item: item[1])
    return entries


def _collect_agc_files(
    data_root: Path,
    datasets: Sequence[str] = GREENHOUSE_DATASETS,
) -> list[tuple[Path, str]]:
    load_domains()
    entries: list[tuple[Path, str]] = []
    for ds in datasets:
        spec = dataset_spec(ds)
        ds_dir = data_root / spec.path
        if not ds_dir.is_dir():
            raise FileNotFoundError(
                f"AGC dataset {ds!r} not found at {ds_dir}. "
                "Pass --data-root or set ECOGYM_DATA_ROOT (e.g. ~/.ecologyrsi-dsh/data)."
            )
        files = source_files(spec, ds_dir)
        if not files:
            raise FileNotFoundError(f"No source CSV files matched for {ds!r} under {ds_dir}")
        for fpath in files:
            rel = Path(spec.path) / fpath.relative_to(ds_dir)
            entries.append((fpath, rel.as_posix()))
    entries.sort(key=lambda item: item[1])
    return entries


def _write_archive(
    output_path: Path,
    entries: Iterable[tuple[Path, str]],
    *,
    fmt: str = "tar.gz",
    arc_prefix: str = "",
) -> dict[str, Any]:
    if fmt not in ("tar.gz", "zip"):
        raise ValueError(f"Unsupported archive format {fmt!r}; expected 'tar.gz' or 'zip'")
    entry_list = list(entries)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=output_path.name + ".", suffix=".tmp", dir=output_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    raw_bytes = 0
    try:
        if fmt == "tar.gz":
            with tarfile.open(tmp_path, mode="w:gz", compresslevel=6) as tf:
                for src, rel in entry_list:
                    raw_bytes += src.stat().st_size
                    arcname = f"{arc_prefix}/{rel}".lstrip("/") if arc_prefix else rel
                    tf.add(src, arcname=arcname, recursive=False)
        else:
            with zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                for src, rel in entry_list:
                    raw_bytes += src.stat().st_size
                    arcname = f"{arc_prefix}/{rel}".lstrip("/") if arc_prefix else rel
                    zf.write(src, arcname=arcname)
        os.replace(tmp_path, output_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    compressed_bytes = output_path.stat().st_size
    return {
        "path": str(output_path),
        "format": fmt,
        "file_count": len(entry_list),
        "uncompressed_bytes": raw_bytes,
        "compressed_bytes": compressed_bytes,
        "compressed_mb": round(compressed_bytes / (1024 * 1024), 3),
        "sha256": _sha256_file(output_path),
    }


def build_code_bundle(
    output_path: str | Path,
    *,
    repo_root: str | Path | None = None,
    fmt: str = "tar.gz",
    include_results: bool = False,
) -> dict[str, Any]:
    """Bundle ``src/``, ``benchmarks/external_baselines/``, and build metadata."""
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    entries = _collect_code_files(root, include_results=include_results)
    info = _write_archive(Path(output_path), entries, fmt=fmt)
    info["kind"] = "code"
    return info


def build_agc_data_bundle(
    output_path: str | Path,
    *,
    data_root: str | Path | None = None,
    fmt: str = "tar.gz",
    datasets: Sequence[str] = GREENHOUSE_DATASETS,
) -> dict[str, Any]:
    """Bundle exact AGC 2018 & 2019 source CSVs (excluding ``_archives/`` and PDFs)."""
    root = _resolve_data_root(data_root)
    entries = _collect_agc_files(root, datasets=datasets)
    info = _write_archive(Path(output_path), entries, fmt=fmt)
    info["kind"] = "agc_data"
    info["datasets"] = list(datasets)
    info["data_root"] = str(root)
    return info


def build_combined_bundle(
    output_path: str | Path,
    *,
    repo_root: str | Path | None = None,
    data_root: str | Path | None = None,
    fmt: str = "tar.gz",
    include_results: bool = False,
    datasets: Sequence[str] = GREENHOUSE_DATASETS,
) -> dict[str, Any]:
    """Bundle code under ``repo/`` and AGC CSVs under ``ecogym_data/`` in one archive."""
    r_root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    d_root = _resolve_data_root(data_root)
    code_entries = [(p, f"repo/{rel}") for p, rel in _collect_code_files(r_root, include_results=include_results)]
    data_entries = [(p, f"ecogym_data/{rel}") for p, rel in _collect_agc_files(d_root, datasets=datasets)]
    info = _write_archive(Path(output_path), code_entries + data_entries, fmt=fmt)
    info["kind"] = "combined"
    info["datasets"] = list(datasets)
    return info


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bundle ecogym code and AGC CSVs for Google Colab upload.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for archives.")
    parser.add_argument("--format", dest="fmt", choices=("tar.gz", "zip"), default="tar.gz")
    parser.add_argument("--data-root", type=Path, default=None, help="Local ECOGYM_DATA_ROOT for AGC CSVs.")
    parser.add_argument("--include-agc", action="store_true", help="Also build ecogym_agc_data archive.")
    parser.add_argument("--agc-only", action="store_true", help="Build only the AGC CSV data archive.")
    parser.add_argument("--combined", action="store_true", help="Build a single combined code+data archive.")
    parser.add_argument("--include-results", action="store_true", help="Include existing results JSONs in code bundle.")
    args = parser.parse_args(argv)

    ext = "tar.gz" if args.fmt == "tar.gz" else "zip"
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifests: list[dict[str, Any]] = []

    if args.combined:
        manifests.append(
            build_combined_bundle(
                out_dir / f"ecogym_colab_combined.{ext}",
                data_root=args.data_root,
                fmt=args.fmt,
                include_results=args.include_results,
            )
        )
    else:
        if not args.agc_only:
            manifests.append(
                build_code_bundle(
                    out_dir / f"ecogym_code.{ext}",
                    fmt=args.fmt,
                    include_results=args.include_results,
                )
            )
        if args.include_agc or args.agc_only:
            manifests.append(
                build_agc_data_bundle(
                    out_dir / f"ecogym_agc_data.{ext}",
                    data_root=args.data_root,
                    fmt=args.fmt,
                )
            )

    print(json.dumps({"bundles": manifests}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
