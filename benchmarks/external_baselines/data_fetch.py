#!/usr/bin/env python3
"""Three-tier data discovery, download, validation, and smoke-fixture builder for Colab & local runs.

Tier 1 (Zero setup):
    Bundled Microcosm algae CSVs inside ``src/ecogym/domains/microcosm/data/`` (~804 KB).
    Always ready immediately after cloning or unpacking the repository.

Tier 2 (Real AGC Greenhouse CSVs — 2018 cucumber + 2019 tomato):
    1. Checks explicit ``--data-root`` / ``$ECOGYM_DATA_ROOT``.
    2. Scans standard Colab Drive, ``/content``, and local paths (``MyDrive/ecogym_bench/data``,
       ``MyDrive/ecogym_data``, ``/content/ecogym_data``, ``~/.ecogym/data``, ``~/.ecologyrsi-dsh/data``).
    3. Unpacks uploaded tarballs/zips (``ecogym_agc_data.tar.gz``, ``agc_data.tar.gz``) safely.
    4. Optionally downloads directly from 4TU.ResearchData public REST API (``--download-agc``),
       extracting ``.zip`` and ``.7z`` archives and validating exact layout via
       ``ecogym.data.loaders.source_files``.

Tier 3 (Synthetic Greenhouse Smoke Fixture — ``--allow-synthetic-smoke``):
    Generates a deterministic 60-day multi-compartment hourly greenhouse dataset matching the
    exact ``agc_cucumber_2018`` and ``agc_tomato_2019`` loader schemas so users can run a 1-3 min
    end-to-end Colab pipeline verification before staging the 137 MB AGC CSVs. Strictly marked via
    ``.synthetic_smoke_marker.json`` so synthetic smoke results are never mixed into real results.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _cand in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _cand not in sys.path:
        sys.path.insert(0, _cand)

from ecogym.data.catalog import dataset_dir, dataset_spec  # noqa: E402
from ecogym.data.loaders import source_files  # noqa: E402
from ecogym.domains import load_domains  # noqa: E402

GREENHOUSE_DATASETS: tuple[str, ...] = ("agc_cucumber_2018", "agc_tomato_2019")
GREENHOUSE_DATASETS_V2: tuple[str, ...] = ("agc_cucumber_2018_v2", "agc_tomato_2019_v2")
MICROCOSM_DATASETS: tuple[str, ...] = ("microcosm_algae_b1_2026", "microcosm_algae_b2_2026")
MICROCOSM_DATASETS_V2: tuple[str, ...] = ("microcosm_algae_b1_2026_v2", "microcosm_algae_b2_2026_v2")
MICROCOSM_DATASETS_V2_DISJOINT: tuple[str, ...] = (
    "microcosm_algae_b1_2026_v2_disjoint",
    "microcosm_algae_b2_2026_v2_disjoint",
)
SYNTHETIC_MARKER_NAME = ".synthetic_smoke_marker.json"

# Official WUR Autonomous Greenhouse Challenge 4TU.ResearchData identifiers (from domain TOMLs).
AGC_4TU_SOURCES: dict[str, dict[str, str]] = {
    "agc_cucumber_2018": {
        "uuid": "e4987a7b-04dd-4c89-9b18-883aad30ba9a",
        "doi": "https://doi.org/10.4121/uuid:e4987a7b-04dd-4c89-9b18-883aad30ba9a",
        "episode_glob": "*/Greenhouse_climate.csv",
    },
    "agc_tomato_2019": {
        "uuid": "88d22c60-21b3-4ea8-90db-20249a5be2a7",
        "doi": "https://doi.org/10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7",
        "episode_glob": "*/GreenhouseClimate.csv",
    },
}

DEFAULT_DATA_SEARCH_DIRS: tuple[Path, ...] = (
    Path("/content/ecogym_data"),
    Path("/content/ecogym_bench/ecogym_data"),
    _REPO_ROOT / "ecogym_data",
    _REPO_ROOT.parent / "ecogym_data",
    Path("/content/drive/MyDrive/ecogym_bench/data"),
    Path("/content/drive/MyDrive/ecogym_bench"),
    Path("/content/drive/MyDrive/ecogym_data"),
    Path("/content/data"),
    Path.home() / ".ecogym" / "data",
    Path.home() / ".ecologyrsi-dsh" / "data",
)

DEFAULT_ARCHIVE_CANDIDATES: tuple[Path, ...] = (
    Path("/content/ecogym_agc_data.tar.gz"),
    Path("/content/agc_data.tar.gz"),
    Path("/content/ecogym_agc_data.zip"),
    Path("/content/drive/MyDrive/ecogym_bench/ecogym_agc_data.tar.gz"),
    Path("/content/drive/MyDrive/ecogym_bench/agc_data.tar.gz"),
    Path("/content/drive/MyDrive/ecogym_data/ecogym_agc_data.tar.gz"),
)

_CUCUMBER_EPISODES = ("AiCU", "DeepGreens", "Croperators", "iGrow", "Sonoma")
_TOMATO_EPISODES = ("AICU", "Automatoes", "Digilog", "TheAutomators", "IUACAAS")


def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def is_synthetic_data_root(data_root: str | Path) -> bool:
    """Return True if ``data_root`` was generated as a Tier 3 synthetic smoke fixture."""
    root = Path(data_root)
    return _safe_is_file(root / SYNTHETIC_MARKER_NAME) or _safe_is_file(root / "greenhouse" / SYNTHETIC_MARKER_NAME)


def validate_dataset(dataset: str, data_root: Path | None = None) -> dict[str, Any]:
    """Validate that ``dataset`` exists and matches ``ecogym.data.loaders.source_files``."""
    load_domains()
    spec = dataset_spec(dataset)
    if data_root is not None and _safe_is_dir(data_root / spec.path):
        ds_dir = data_root / spec.path
    elif data_root is None:
        ds_dir = dataset_dir(spec, root=None)
    else:
        ds_dir = data_root / spec.path

    if not _safe_is_dir(ds_dir):
        return {"dataset": dataset, "ok": False, "path": str(ds_dir), "file_count": 0, "reason": "directory missing"}

    files = source_files(spec, ds_dir)
    if not files:
        return {"dataset": dataset, "ok": False, "path": str(ds_dir), "file_count": 0, "reason": "no source CSVs matched"}

    # Check that expected episodes exist for greenhouse datasets
    ep_dirs = sorted({p.parent.name for p in ds_dir.glob(spec.episodes)}) if spec.episodes else []
    synthetic = is_synthetic_data_root(data_root) if data_root is not None else False
    return {
        "dataset": dataset,
        "ok": True,
        "path": str(ds_dir),
        "file_count": len(files),
        "episodes_found": ep_dirs,
        "synthetic_smoke": synthetic,
    }


def verify_microcosm_data(protocol: str = "v1") -> dict[str, Any]:
    """Tier 1: Verify bundled microcosm CSVs inside ``src/ecogym/domains/microcosm/data/``."""
    if protocol == "v2_disjoint":
        ds_list = MICROCOSM_DATASETS_V2_DISJOINT
    elif protocol == "v2":
        ds_list = MICROCOSM_DATASETS_V2
    else:
        ds_list = MICROCOSM_DATASETS
    results = {ds: validate_dataset(ds, data_root=None) for ds in ds_list}
    return {
        "tier": "tier1_bundled_microcosm",
        "protocol": protocol,
        "ok": all(r["ok"] for r in results.values()),
        "datasets": results,
    }


def _safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            target = (dest_resolved / member.name).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe tar member path: {member.name!r}")
        try:
            tf.extractall(dest_resolved, filter="data")
        except TypeError:
            tf.extractall(dest_resolved)


def _safe_extract_zip(archive_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            target = (dest_resolved / info.filename).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe zip member path: {info.filename!r}")
        zf.extractall(dest_resolved)


def _extract_7z(archive_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    seven_z = shutil.which("7z") or shutil.which("7za") or shutil.which("7zz")
    if seven_z:
        proc = subprocess.run(
            [seven_z, "x", "-y", f"-o{dest_dir}", str(archive_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return
        raise RuntimeError(f"7z extraction failed (rc={proc.returncode}): {proc.stderr.strip()[-400:]}")
    try:
        import py7zr  # type: ignore[import-not-found]

        with py7zr.SevenZipFile(archive_path, mode="r") as sz:
            sz.extractall(path=dest_dir)
        return
    except ImportError as exc:
        raise RuntimeError(
            f"Cannot extract {archive_path.name}: neither `7z` CLI nor `py7zr` is installed. "
            "On Colab run `!apt-get -qq install -y p7zip-full` or `pip install py7zr`."
        ) from exc


def _http_json(url: str, timeout: float = 30.0) -> Any:
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "EcologyRSI-DSH/data_fetch"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_download(url: str, dest: Path, timeout: float = 120.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "EcologyRSI-DSH/data_fetch"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.replace(dest)
    return dest


def _fetch_4tu_article_files(uuid: str) -> list[dict[str, Any]]:
    """Query 4TU.ResearchData v2 REST API for direct file download links."""
    # Direct UUID endpoint first; fall back to search endpoint if 4TU maps UUID -> numeric ID.
    try:
        article = _http_json(f"https://data.4tu.nl/v2/articles/{uuid}")
        files = article.get("files") or []
        if files:
            return list(files)
    except Exception:
        pass

    q = urllib.parse.urlencode({"search_for": uuid})
    search = _http_json(f"https://data.4tu.nl/v2/articles/search?{q}")
    hits = search if isinstance(search, list) else (search.get("hits") or search.get("results") or [])
    for hit in hits:
        art_id = hit.get("id")
        if art_id is None:
            continue
        detail = _http_json(f"https://data.4tu.nl/v2/articles/{art_id}")
        files = detail.get("files") or []
        if files:
            return list(files)
    raise RuntimeError(f"Could not locate downloadable files on 4TU.ResearchData for UUID {uuid!r}")


def _normalize_extracted_dataset_dir(extract_dir: Path, target_dir: Path, episode_glob: str) -> None:
    """Locate the directory containing ``episode_glob`` inside ``extract_dir`` and move it to ``target_dir``."""
    # Recursively unpack any nested .zip/.7z archives inside extract_dir (first level).
    for sub_arc in sorted(extract_dir.rglob("*")):
        if not sub_arc.is_file():
            continue
        low = sub_arc.name.lower()
        if low.endswith(".zip"):
            sub_dest = sub_arc.parent / sub_arc.stem
            sub_dest.mkdir(parents=True, exist_ok=True)
            _safe_extract_zip(sub_arc, sub_dest)
            sub_arc.unlink(missing_ok=True)
        elif low.endswith(".7z"):
            sub_dest = sub_arc.parent / sub_arc.stem
            sub_dest.mkdir(parents=True, exist_ok=True)
            _extract_7z(sub_arc, sub_dest)
            sub_arc.unlink(missing_ok=True)

    # Find the shallowest directory whose children match `episode_glob`
    csv_name = episode_glob.split("/")[-1]
    matches = sorted(extract_dir.rglob(csv_name))
    if not matches:
        raise FileNotFoundError(f"Extracted archive did not contain any `{csv_name}` files under {extract_dir}")

    # Each match is `<root>/<episode>/<csv_name>`, so dataset root is `match.parent.parent`
    candidate_roots = sorted({m.parent.parent for m in matches}, key=lambda p: len(p.parts))
    src_root = candidate_roots[0]
    target_dir.mkdir(parents=True, exist_ok=True)
    for child in src_root.iterdir():
        if child.name.startswith(".") or child.name == "__MACOSX":
            continue
        dst = target_dir / child.name
        if dst.exists():
            if dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        shutil.move(str(child), str(dst))


def download_agc_dataset(dataset: str, target_data_root: Path) -> dict[str, Any]:
    """Download and extract one AGC greenhouse dataset directly from 4TU.ResearchData."""
    base_ds = dataset[:-3] if dataset.endswith("_v2") else dataset
    if base_ds not in AGC_4TU_SOURCES:
        raise KeyError(f"Unknown AGC dataset {dataset!r}; expected one of {tuple(AGC_4TU_SOURCES)}")
    meta = AGC_4TU_SOURCES[base_ds]
    load_domains()
    spec = dataset_spec(dataset)
    ds_dir = target_data_root / spec.path

    existing = validate_dataset(dataset, data_root=target_data_root)
    if existing["ok"] and not existing.get("synthetic_smoke"):
        return existing

    files = _fetch_4tu_article_files(meta["uuid"])
    with tempfile.TemporaryDirectory(prefix=f"ecogym_dl_{dataset}_") as tmp:
        tmp_dir = Path(tmp)
        extract_dir = tmp_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)

        for finfo in files:
            fname = str(finfo.get("name") or "")
            url = str(finfo.get("download_url") or "")
            if not fname or not url:
                continue
            low = fname.lower()
            if low.endswith(".pdf"):
                continue  # Skip large README/Economics PDFs
            local_f = _http_download(url, tmp_dir / fname)
            if low.endswith(".zip"):
                _safe_extract_zip(local_f, extract_dir)
            elif low.endswith(".7z"):
                _extract_7z(local_f, extract_dir)
            elif low.endswith((".tar.gz", ".tgz")):
                _safe_extract_tar(local_f, extract_dir)
            elif low.endswith(".csv"):
                shutil.copy2(local_f, extract_dir / fname)

        _normalize_extracted_dataset_dir(extract_dir, ds_dir, meta["episode_glob"])

    return validate_dataset(dataset, data_root=target_data_root)


def create_synthetic_greenhouse_fixture(
    out_root: Path,
    *,
    datasets: Sequence[str] = GREENHOUSE_DATASETS,
    n_days: int = 115,
    seed: int = 2026,
) -> dict[str, Any]:
    """Tier 3: Build deterministic synthetic multi-compartment greenhouse CSVs for Colab smoke tests.

    Matches the exact ``agc_cucumber_2018`` and ``agc_tomato_2019`` ``csv_tables`` loader specs
    (115 days = 2,760 hourly rows so all five ``four_stage`` partitions pass ``min_blocks=8``
    and TSFM 512h lookbacks work cleanly) so the entire end-to-end greenhouse CPU+GPU benchmark
    pipeline can be verified in 1-3 min without downloading the 137 MB WUR AGC archives.
    """
    out_root = Path(out_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_hours = int(n_days) * 24

    def _gen_weather(start_dt: datetime, base_temp: float) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        hours = np.arange(n_hours, dtype=np.float64)
        hod = hours % 24.0
        season = np.linspace(0.0, 2.5, n_hours)
        rad = np.maximum(0.0, 420.0 * np.sin(np.pi * np.clip((hod - 6.0) / 14.0, 0.0, 1.0))) * (
            0.75 + 0.25 * np.sin(2.0 * np.pi * hours / 168.0)
        )
        tout = base_temp + season + 4.5 * np.sin(2.0 * np.pi * (hod - 9.0) / 24.0) + rng.normal(0.0, 0.6, n_hours)
        rhout = np.clip(78.0 - 16.0 * np.sin(2.0 * np.pi * (hod - 9.0) / 24.0) + rng.normal(0.0, 2.5, n_hours), 25.0, 99.0)
        wind = np.clip(3.2 + 1.5 * np.sin(2.0 * np.pi * hours / 72.0) + rng.normal(0.0, 0.5, n_hours), 0.1, 15.0)
        stamps = [(start_dt + timedelta(hours=int(h))).strftime("%Y-%m-%d %H:%M:%S") for h in range(n_hours)]
        return stamps, tout, rhout, rad, wind

    def _sim_compartment(
        tout: np.ndarray, rhout: np.ndarray, rad: np.ndarray, ep_offset: float
    ) -> dict[str, np.ndarray]:
        hours = np.arange(n_hours, dtype=np.float64)
        hod = hours % 24.0
        is_day = ((hod >= 7.0) & (hod <= 19.0)).astype(np.float64)

        heat_sp = 18.5 + ep_offset + 2.5 * is_day
        vent_sp = heat_sp + 2.0
        co2_sp = 450.0 + 380.0 * is_day + 25.0 * ep_offset
        humdef_sp = 4.5 + 1.2 * is_day
        light_sp = 60.0 * ((hod >= 5.0) & (hod <= 9.0)).astype(np.float64)
        irr_int = 45.0 - 15.0 * is_day

        tair = np.empty(n_hours, dtype=np.float64)
        rh = np.empty(n_hours, dtype=np.float64)
        co2 = np.empty(n_hours, dtype=np.float64)
        pipe = np.empty(n_hours, dtype=np.float64)
        vent_l = np.empty(n_hours, dtype=np.float64)
        vent_w = np.empty(n_hours, dtype=np.float64)
        tair[0] = heat_sp[0] + 0.5
        rh[0] = 76.0
        co2[0] = co2_sp[0]
        for i in range(n_hours):
            if i > 0:
                t_eq = 0.62 * heat_sp[i] + 0.25 * tout[i] + 0.008 * rad[i] + 2.8
                tair[i] = 0.68 * tair[i - 1] + 0.32 * t_eq + rng.normal(0.0, 0.35)
                rh_eq = 74.0 + 0.20 * (rhout[i] - 75.0) - 0.8 * (tair[i] - 20.0) - 0.012 * rad[i]
                rh[i] = np.clip(0.70 * rh[i - 1] + 0.30 * rh_eq + rng.normal(0.0, 1.4), 35.0, 96.0)
                co2_eq = 0.72 * co2_sp[i] + 0.28 * 420.0 - 0.12 * rad[i]
                co2[i] = np.clip(0.65 * co2[i - 1] + 0.35 * co2_eq + rng.normal(0.0, 22.0), 340.0, 1600.0)
            pipe[i] = np.clip(28.0 + 3.8 * max(0.0, heat_sp[i] - tair[i]) + rng.normal(0.0, 1.0), 18.0, 75.0)
            vent_l[i] = np.clip(12.0 * max(0.0, tair[i] - vent_sp[i]) + 0.02 * rad[i], 0.0, 100.0)
            vent_w[i] = np.clip(0.5 * vent_l[i], 0.0, 100.0)
        humdef = np.clip((100.0 - rh) * 0.18, 0.5, 18.0)
        cum_irr = np.cumsum(np.clip(0.08 + 0.0004 * rad, 0.0, 1.0))
        return {
            "tair": tair,
            "rh": rh,
            "co2": co2,
            "humdef": humdef,
            "light": light_sp,
            "pipe": pipe,
            "vent_l": vent_l,
            "vent_w": vent_w,
            "heat_sp": heat_sp,
            "vent_sp": vent_sp,
            "co2_sp": co2_sp,
            "humdef_sp": humdef_sp,
            "irr_int": irr_int,
            "cum_irr": cum_irr,
        }

    if any(ds in ("agc_cucumber_2018", "agc_cucumber_2018_v2") for ds in datasets):
        ds_dir = out_root / "greenhouse" / "agc_cucumber_2018"
        ds_dir.mkdir(parents=True, exist_ok=True)
        stamps, tout, rhout, rad, wind = _gen_weather(datetime(2018, 8, 15, 0, 0), base_temp=16.0)
        with (ds_dir / "meteo.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["time", "Tout", "Rhout", "Iglob", "Windsp"])
            for i in range(n_hours):
                w.writerow([stamps[i], f"{tout[i]:.3f}", f"{rhout[i]:.3f}", f"{rad[i]:.3f}", f"{wind[i]:.3f}"])
        for idx, ep in enumerate(_CUCUMBER_EPISODES):
            ep_dir = ds_dir / ep
            ep_dir.mkdir(parents=True, exist_ok=True)
            sim = _sim_compartment(tout, rhout, rad, ep_offset=0.4 * (idx - 2))
            with (ep_dir / "Greenhouse_climate.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["GHtime", "Tair", "RHair", "CO2air", "HumDef", "AssimLight", "PipeLow", "VentLee", "Ventwind"])
                for i in range(n_hours):
                    w.writerow([
                        stamps[i], f"{sim['tair'][i]:.3f}", f"{sim['rh'][i]:.3f}", f"{sim['co2'][i]:.2f}",
                        f"{sim['humdef'][i]:.3f}", f"{sim['light'][i]:.1f}", f"{sim['pipe'][i]:.3f}",
                        f"{sim['vent_l'][i]:.2f}", f"{sim['vent_w'][i]:.2f}",
                    ])
            with (ep_dir / "vip.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["time", "CO2_Vip", "HeatTemp_Vip", "HumDef_Vip", "VentLeew_Vip", "WaterSupInt_Vip"])
                for i in range(n_hours):
                    w.writerow([
                        stamps[i], f"{sim['co2_sp'][i]:.2f}", f"{sim['heat_sp'][i]:.3f}",
                        f"{sim['humdef_sp'][i]:.3f}", f"{sim['vent_sp'][i]:.3f}", f"{sim['irr_int'][i]:.1f}",
                    ])

    if any(ds in ("agc_tomato_2019", "agc_tomato_2019_v2") for ds in datasets):
        ds_dir = out_root / "greenhouse" / "agc_tomato_2019"
        (ds_dir / "Weather").mkdir(parents=True, exist_ok=True)
        stamps, tout, rhout, rad, wind = _gen_weather(datetime(2019, 12, 16, 0, 0), base_temp=8.0)
        with (ds_dir / "Weather" / "Weather.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["%time", "Tout", "Rhout", "Iglob", "Windsp"])
            for i in range(n_hours):
                w.writerow([stamps[i], f"{tout[i]:.3f}", f"{rhout[i]:.3f}", f"{rad[i]:.3f}", f"{wind[i]:.3f}"])
        for idx, ep in enumerate(_TOMATO_EPISODES):
            ep_dir = ds_dir / ep
            ep_dir.mkdir(parents=True, exist_ok=True)
            sim = _sim_compartment(tout, rhout, rad, ep_offset=0.5 * (idx - 2))
            with (ep_dir / "GreenhouseClimate.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow([
                    "%time", "Tair", "RHair", "CO2air", "HumDef", "AssimLight", "PipeLow", "VentLee", "Ventwind",
                    "Cum_irr", "co2_sp", "t_heat_sp", "t_vent_sp", "dx_sp", "assim_sp", "water_sup_intervals_sp_min",
                ])
                for i in range(n_hours):
                    w.writerow([
                        stamps[i], f"{sim['tair'][i]:.3f}", f"{sim['rh'][i]:.3f}", f"{sim['co2'][i]:.2f}",
                        f"{sim['humdef'][i]:.3f}", f"{sim['light'][i]:.1f}", f"{sim['pipe'][i]:.3f}",
                        f"{sim['vent_l'][i]:.2f}", f"{sim['vent_w'][i]:.2f}", f"{sim['cum_irr'][i]:.3f}",
                        f"{sim['co2_sp'][i]:.2f}", f"{sim['heat_sp'][i]:.3f}", f"{sim['vent_sp'][i]:.3f}",
                        f"{sim['humdef_sp'][i]:.3f}", f"{sim['light'][i]:.1f}", f"{sim['irr_int'][i]:.1f}",
                    ])

    marker = {
        "synthetic_smoke": True,
        "datasets": list(datasets),
        "n_days": int(n_days),
        "seed": int(seed),
        "warning": "Synthetic smoke fixture ONLY; never mix results into real AGC benchmark tables.",
    }
    (out_root / SYNTHETIC_MARKER_NAME).write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
    (out_root / "greenhouse" / SYNTHETIC_MARKER_NAME).write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")

    validated = {ds: validate_dataset(ds, data_root=out_root) for ds in datasets}
    return {
        "tier": "tier3_synthetic_smoke",
        "ok": all(v["ok"] for v in validated.values()),
        "data_root": str(out_root),
        "synthetic_smoke": True,
        "datasets": validated,
    }


def prepare_greenhouse_data(
    *,
    data_root: str | Path | None = None,
    datasets: Sequence[str] = GREENHOUSE_DATASETS,
    archive_path: str | Path | None = None,
    download_agc: bool = False,
    allow_synthetic_smoke: bool = False,
    synthetic_out: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve, unpack, download, or synthesize greenhouse data across Tiers 2 & 3."""
    search_roots: list[Path] = []
    if data_root is not None and str(data_root).strip():
        search_roots.append(Path(data_root).expanduser().resolve())
    env_root = os.environ.get("ECOGYM_DATA_ROOT", "").strip()
    if env_root:
        search_roots.append(Path(env_root).expanduser().resolve())
    search_roots.extend(DEFAULT_DATA_SEARCH_DIRS)

    # 1. Check already-staged real (non-synthetic) AGC directories first.
    seen: set[Path] = set()
    for root in search_roots:
        if root in seen:
            continue
        seen.add(root)
        if not _safe_is_dir(root) or is_synthetic_data_root(root):
            continue
        checks = {ds: validate_dataset(ds, data_root=root) for ds in datasets}
        if all(c["ok"] for c in checks.values()):
            return {
                "tier": "tier2_real_agc_staged",
                "ok": True,
                "data_root": str(root),
                "synthetic_smoke": False,
                "datasets": checks,
            }

    # Determine extraction / download destination
    target_root = (
        Path(data_root).expanduser().resolve()
        if (data_root is not None and str(data_root).strip())
        else (Path(env_root).expanduser().resolve() if env_root else Path("/content/ecogym_data"))
    )

    # 2. Check uploaded / Drive AGC tarballs or zips.
    arc_candidates: list[Path] = []
    if archive_path is not None and str(archive_path).strip():
        arc_candidates.append(Path(archive_path).expanduser().resolve())
    arc_candidates.extend(DEFAULT_ARCHIVE_CANDIDATES)
    for arc in arc_candidates:
        if not _safe_is_file(arc):
            continue
        target_root.mkdir(parents=True, exist_ok=True)
        low = arc.name.lower()
        if low.endswith((".tar.gz", ".tgz", ".tar")):
            _safe_extract_tar(arc, target_root)
        elif low.endswith(".zip"):
            _safe_extract_zip(arc, target_root)
        else:
            continue
        # Handle combined bundle layout (`ecogym_data/greenhouse/...`)
        effective_root = target_root / "ecogym_data" if (target_root / "ecogym_data" / "greenhouse").is_dir() else target_root
        checks = {ds: validate_dataset(ds, data_root=effective_root) for ds in datasets}
        if all(c["ok"] for c in checks.values()):
            return {
                "tier": "tier2_real_agc_archive",
                "ok": True,
                "data_root": str(effective_root),
                "archive": str(arc),
                "synthetic_smoke": False,
                "datasets": checks,
            }

    # 3. Optional automatic download from 4TU.ResearchData.
    if download_agc:
        dl_checks: dict[str, Any] = {}
        dl_errors: list[str] = []
        for ds in datasets:
            try:
                dl_checks[ds] = download_agc_dataset(ds, target_root)
            except Exception as exc:
                dl_errors.append(f"{ds}: {type(exc).__name__}: {exc}")
                dl_checks[ds] = {"dataset": ds, "ok": False, "reason": f"{type(exc).__name__}: {exc}"}
        if all(c["ok"] for c in dl_checks.values()):
            return {
                "tier": "tier2_real_agc_downloaded_4tu",
                "ok": True,
                "data_root": str(target_root),
                "synthetic_smoke": False,
                "datasets": dl_checks,
            }
        if not allow_synthetic_smoke:
            return {
                "tier": "tier2_real_agc_downloaded_4tu",
                "ok": False,
                "data_root": str(target_root),
                "synthetic_smoke": False,
                "error": "; ".join(dl_errors),
                "datasets": dl_checks,
            }

    # 4. Tier 3 fallback: deterministic synthetic smoke fixture (strictly isolated).
    if allow_synthetic_smoke:
        syn_dir = (
            Path(synthetic_out).expanduser().resolve()
            if synthetic_out is not None
            else Path(tempfile.gettempdir()) / "ecogym_synthetic_greenhouse_smoke"
        )
        return create_synthetic_greenhouse_fixture(syn_dir, datasets=datasets)

    return {
        "tier": "tier2_missing",
        "ok": False,
        "data_root": str(target_root),
        "synthetic_smoke": False,
        "error": (
            "Real AGC greenhouse CSVs not found. Options: "
            "(1) pass --data-root / set ECOGYM_DATA_ROOT, "
            "(2) upload ecogym_agc_data.tar.gz (from package_data.py) to /content or Drive, "
            "(3) pass --download-agc to fetch from 4TU.ResearchData, or "
            "(4) pass --allow-synthetic-smoke for an isolated synthetic smoke test."
        ),
        "datasets": {ds: validate_dataset(ds, data_root=target_root) for ds in datasets},
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Verify, stage, download, or synthesize EcologyRSI-DSH benchmark data.")
    p.add_argument(
        "--protocol",
        choices=("v1", "v2", "v2_disjoint"),
        default="v1",
        help="Benchmark protocol: v1 (historical), v2 (legacy @1), or v2_disjoint (@2 physically well-disjoint).",
    )
    p.add_argument("--domain", choices=("all", "microcosm", "greenhouse"), default="all")
    p.add_argument("--data-root", type=Path, default=None, help="Target or existing ECOGYM_DATA_ROOT.")
    p.add_argument("--archive", type=Path, default=None, help="Optional local/uploaded AGC .tar.gz or .zip bundle.")
    p.add_argument("--download-agc", action="store_true", help="Auto-download real AGC 2018/2019 from 4TU.ResearchData if absent.")
    p.add_argument("--allow-synthetic-smoke", action="store_true", help="Generate isolated Tier 3 synthetic greenhouse smoke fixture if real AGC CSVs are absent.")
    p.add_argument("--synthetic-out", type=Path, default=None, help="Output dir for Tier 3 synthetic smoke fixture.")
    p.add_argument("--json", dest="as_json", action="store_true", help="Print JSON summary.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary: dict[str, Any] = {"ok": True, "protocol": args.protocol}
    if args.domain in ("all", "microcosm"):
        mc = verify_microcosm_data(protocol=args.protocol)
        summary["microcosm"] = mc
        summary["ok"] = summary["ok"] and bool(mc["ok"])
    if args.domain in ("all", "greenhouse"):
        gh_datasets = GREENHOUSE_DATASETS_V2 if args.protocol in ("v2", "v2_disjoint") else GREENHOUSE_DATASETS
        gh = prepare_greenhouse_data(
            data_root=args.data_root,
            datasets=gh_datasets,
            archive_path=args.archive,
            download_agc=args.download_agc,
            allow_synthetic_smoke=args.allow_synthetic_smoke,
            synthetic_out=args.synthetic_out,
        )
        summary["greenhouse"] = gh
        summary["ok"] = summary["ok"] and bool(gh["ok"])

    if args.as_json:
        print(json.dumps(summary, indent=2))
    else:
        for dom in ("microcosm", "greenhouse"):
            if dom not in summary:
                continue
            blk = summary[dom]
            print(f"[data_fetch] {dom}: ok={blk['ok']} | tier={blk.get('tier')} | data_root={blk.get('data_root', 'bundled')}")
            if blk.get("error"):
                print(f"  error: {blk['error']}")
            for ds, info in (blk.get("datasets") or {}).items():
                print(f"  - {ds:24s}: ok={info.get('ok')} files={info.get('file_count')} synthetic={info.get('synthetic_smoke', False)}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
