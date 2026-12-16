"""Downloader & ETL script for ResOpsUS (Zenodo 5893641) + Caravan/CARS (Zenodo 6578598).

Downloads authentic public daily reservoir operations from ResOpsUS (Steyaert et al., 2022)
and optional catchment meteorological forcing from Caravan/CARS (Kratzert et al., 2023) into
``$ECOGYM_DATA_ROOT/hydrology/resopsus_reservoir_daily/<RES_ID>/reservoir.csv``.

NEVER fabricates synthetic data pretending to be real observations: if upstream Zenodo
archives are unreachable or a requested reservoir is missing, raises a clear error.

Usage::

    python -m ecogym.domains.hydrology.fetch
    python -m ecogym.domains.hydrology.fetch --dest /path/to/data_root --caravan-dir /path/to/caravan
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import urllib.request
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path, PurePosixPath

from ...data.catalog import data_root
from .loader import SEC_PER_DAY_TO_MCM

RESOPSUS_ZENODO_RECORD = "5893641"
RESOPSUS_DOI = "10.5281/zenodo.5893641"
CARAVAN_ZENODO_RECORD = "6578598"
CARAVAN_DOI = "10.5281/zenodo.6578598"

_NA_TOKENS = frozenset({"", "na", "nan", "null", "none"})

# Canonical USPS 2-letter <-> full state name mapping (ResOpsUS reservoir_attributes.csv uses full state names).
US_STATE_ABBR_TO_NAME: dict[str, str] = {
    "AL": "ALABAMA",
    "AK": "ALASKA",
    "AZ": "ARIZONA",
    "AR": "ARKANSAS",
    "CA": "CALIFORNIA",
    "CO": "COLORADO",
    "CT": "CONNECTICUT",
    "DE": "DELAWARE",
    "DC": "DISTRICT OF COLUMBIA",
    "FL": "FLORIDA",
    "GA": "GEORGIA",
    "HI": "HAWAII",
    "ID": "IDAHO",
    "IL": "ILLINOIS",
    "IN": "INDIANA",
    "IA": "IOWA",
    "KS": "KANSAS",
    "KY": "KENTUCKY",
    "LA": "LOUISIANA",
    "ME": "MAINE",
    "MD": "MARYLAND",
    "MA": "MASSACHUSETTS",
    "MI": "MICHIGAN",
    "MN": "MINNESOTA",
    "MS": "MISSISSIPPI",
    "MO": "MISSOURI",
    "MT": "MONTANA",
    "NE": "NEBRASKA",
    "NV": "NEVADA",
    "NH": "NEW HAMPSHIRE",
    "NJ": "NEW JERSEY",
    "NM": "NEW MEXICO",
    "NY": "NEW YORK",
    "NC": "NORTH CAROLINA",
    "ND": "NORTH DAKOTA",
    "OH": "OHIO",
    "OK": "OKLAHOMA",
    "OR": "OREGON",
    "PA": "PENNSYLVANIA",
    "RI": "RHODE ISLAND",
    "SC": "SOUTH CAROLINA",
    "SD": "SOUTH DAKOTA",
    "TN": "TENNESSEE",
    "TX": "TEXAS",
    "UT": "UTAH",
    "VT": "VERMONT",
    "VA": "VIRGINIA",
    "WA": "WASHINGTON",
    "WV": "WEST VIRGINIA",
    "WI": "WISCONSIN",
    "WY": "WYOMING",
}
US_STATE_NAME_TO_ABBR: dict[str, str] = {name: abbr for abbr, name in US_STATE_ABBR_TO_NAME.items()}


@dataclass(frozen=True, slots=True)
class ReservoirTarget:
    episode_id: str
    dam_name_tokens: tuple[str, ...]
    state: str
    regime: str
    split_role: str  # "train" or "holdout"
    dam_id: str | None = None


# Ten cross-climate US reservoirs spanning rain-on-snow, snowmelt, humid rainfall, continental, and arid regimes.
# Verified DAM_IDs from Zenodo 5893641 (ResOpsUS/attributes/reservoir_attributes.csv).
DEFAULT_RESERVOIRS: tuple[ReservoirTarget, ...] = (
    ReservoirTarget("RES_SHASTA", ("SHASTA",), "CA", "mediterranean_rain_on_snow", "train", dam_id="132"),
    ReservoirTarget("RES_FONTANA", ("FONTANA",), "NC", "humid_appalachian_rainfall", "train", dam_id="1801"),
    ReservoirTarget("RES_GRAND_COULEE", ("GRAND COULEE",), "WA", "pnw_snowmelt", "train", dam_id="310"),
    ReservoirTarget("RES_GLEN_CANYON", ("GLEN CANYON",), "AZ", "semi_arid_colorado_plateau", "train", dam_id="597"),
    ReservoirTarget("RES_GARRISON", ("GARRISON",), "ND", "continental_plains", "train", dam_id="753"),
    ReservoirTarget("RES_BUFORD", ("BUFORD", "LANIER"), "GA", "humid_southeast_rainfall", "train", dam_id="1863"),
    ReservoirTarget("RES_OROVILLE", ("OROVILLE",), "CA", "sierra_rain_snow", "train", dam_id="148"),
    ReservoirTarget("RES_ELEPHANT_BUTTE", ("ELEPHANT BUTTE",), "NM", "arid_southwest", "train", dam_id="657"),
    ReservoirTarget("RES_FOLSOM", ("FOLSOM",), "CA", "sierra_flash_snowmelt", "holdout", dam_id="182"),
    ReservoirTarget("RES_HOOVER", ("HOOVER", "MEAD"), "NV", "arid_lower_colorado", "holdout", dam_id="610"),
)

# Optional explicit ResOpsUS DAM_ID -> Caravan/CARS catchment gauge ID overrides (pass custom via --caravan-map).
DEFAULT_CARAVAN_GAUGE_MAP: dict[str, str] = {}


def _is_valid_zip_member(member: str) -> bool:
    """Reject directory entries, macOS ``__MACOSX/`` metadata, and AppleDouble ``._`` resource forks."""

    if not member or member.endswith("/"):
        return False
    parts = PurePosixPath(member).parts
    return bool(parts) and not any(part == "__MACOSX" or part.startswith("._") for part in parts)


def _canonical_state(raw_state: str) -> str:
    """Normalize a US state abbreviation or full state name (e.g. ``'California'`` -> ``'CA'``)."""

    cleaned = " ".join(raw_state.strip().upper().split())
    if not cleaned:
        return ""
    if cleaned in US_STATE_ABBR_TO_NAME:
        return cleaned
    if cleaned in US_STATE_NAME_TO_ABBR:
        return US_STATE_NAME_TO_ABBR[cleaned]
    return cleaned


def _state_matches(target_state: str, row_state: str) -> bool:
    """Exact canonical US state match supporting both 2-letter codes and full state names."""

    if not row_state.strip():
        return True
    if not target_state.strip():
        return True
    return _canonical_state(target_state) == _canonical_state(row_state)


def _token_match(text: str, phrase: str) -> bool:
    """Word-boundary phrase match so e.g. ``'MEAD'`` never matches ``'NEW SPICER MEADOW'``."""

    norm_phrase = " ".join(phrase.strip().upper().split())
    if not norm_phrase:
        return False
    norm_text = " ".join(text.strip().upper().split())
    if not norm_text:
        return False
    pattern = r"(?<![A-Z0-9])" + re.escape(norm_phrase) + r"(?![A-Z0-9])"
    return re.search(pattern, norm_text) is not None


def _name_matches(row: Mapping[str, str | None], tokens: tuple[str, ...]) -> bool:
    dam_name = str(row.get("DAM_NAME") or row.get("dam_name") or "")
    res_name = str(row.get("RES_NAME") or row.get("res_name") or "")
    return any(_token_match(dam_name, tok) or _token_match(res_name, tok) for tok in tokens)


def _zenodo_file_url(record_id: str, preferred_suffix: str = ".zip") -> tuple[str, str]:
    api_url = f"https://zenodo.org/api/records/{record_id}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "ecogym-hydrology-fetch/1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    files = payload.get("files") or []
    for entry in files:
        key = str(entry.get("key") or "")
        link = (entry.get("links") or {}).get("self")
        if link and key.lower().endswith(preferred_suffix):
            return key, str(link)
    if files:
        first = files[0]
        link = (first.get("links") or {}).get("self")
        if link:
            return str(first.get("key") or "archive.zip"), str(link)
    raise RuntimeError(f"Zenodo record {record_id} exposes no downloadable files")


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "ecogym-hydrology-fetch/1"})
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    return dest


def _resolve_dam_ids(zf: zipfile.ZipFile, targets: tuple[ReservoirTarget, ...]) -> dict[str, str]:
    """Match target reservoirs to exact ResOpsUS DAM_IDs via ``reservoir_attributes.csv``."""

    valid_members = [m for m in zf.namelist() if _is_valid_zip_member(m)]
    attr_member = next((m for m in valid_members if PurePosixPath(m).name.lower() == "reservoir_attributes.csv"), None)
    if attr_member is None:
        raise RuntimeError("ResOpsUS archive is missing reservoir_attributes.csv")
    with zf.open(attr_member) as raw:
        reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace"))
        rows = list(reader)

    rows_by_id: dict[str, dict[str, str | None]] = {}
    for row in rows:
        did = str(row.get("DAM_ID") or row.get("dam_id") or "").strip()
        if did:
            rows_by_id[did] = row

    matched: dict[str, str] = {}
    for target in targets:
        best_id: str | None = None
        # 1) Prefer verified pinned DAM_ID when it exists in the archive and agrees with name + state.
        if target.dam_id and target.dam_id in rows_by_id:
            pinned_row = rows_by_id[target.dam_id]
            pinned_state = str(pinned_row.get("STATE") or pinned_row.get("state") or "")
            if _name_matches(pinned_row, target.dam_name_tokens) and _state_matches(target.state, pinned_state):
                best_id = target.dam_id

        # 2) Otherwise resolve via word-boundary token + canonical state matching.
        if best_id is None:
            for row in rows:
                dam_id = str(row.get("DAM_ID") or row.get("dam_id") or "").strip()
                if not dam_id:
                    continue
                row_state = str(row.get("STATE") or row.get("state") or "")
                if _name_matches(row, target.dam_name_tokens) and _state_matches(target.state, row_state):
                    best_id = dam_id
                    break

        if best_id is None:
            raise RuntimeError(
                f"Could not resolve ResOpsUS DAM_ID for {target.episode_id} "
                f"({target.dam_name_tokens}, {target.state})"
            )
        matched[target.episode_id] = best_id
    return matched


def _clean_cell(raw: str | None) -> str:
    if raw is None:
        return ""
    stripped = raw.strip()
    if stripped.casefold() in _NA_TOKENS:
        return ""
    return stripped


def _parse_float(raw: str) -> float | None:
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _extract_reservoir_csv(
    zf: zipfile.ZipFile,
    dam_id: str,
    dest_csv: Path,
    *,
    start_date: str = "2000-01-01",
    derive_missing_inflow: bool = True,
) -> int:
    """Extract standardized daily ResOpsUS CSV for one ``dam_id``.

    Filters out ``__MACOSX/`` and ``._`` AppleDouble archive artifacts. For ResOpsUS reservoirs
    whose operating agency reports daily storage and outflow without a separate inflow column
    (e.g. Fontana ``1801``, Buford ``1863``, Hoover ``610``), optionally computes causal net inflow
    from consecutive-day reservoir mass balance ``max(0, Q_out(t) + (S(t) - S(t-1))/0.0864 + E(t)/0.0864)``
    ONLY on rows where reported ``inflow`` is absent.
    """

    target_lower = f"resopsus_{dam_id}.csv".lower()
    bare_lower = f"{dam_id}.csv".lower()
    candidates = [
        m
        for m in zf.namelist()
        if _is_valid_zip_member(m) and PurePosixPath(m).name.lower() in (target_lower, bare_lower)
    ]
    if not candidates:
        raise RuntimeError(f"ResOpsUS archive has no time series file for DAM_ID={dam_id}")
    # Prefer processed time_series_all/ over any auxiliary folder
    candidates.sort(key=lambda m: (0 if "time_series_all" in m.lower() else 1, len(m), m))
    member = candidates[0]

    dest_csv.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    prev_day: date | None = None
    prev_storage: float | None = None

    with (
        zf.open(member) as raw,
        dest_csv.open("w", encoding="utf-8", newline="") as out_stream,
    ):
        reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace"))
        writer = csv.writer(out_stream)
        writer.writerow(["date", "inflow_m3s", "storage_mcm", "outflow_m3s", "elevation_m", "evaporation_mcm"])
        for row in reader:
            day_str = str(row.get("date") or row.get("DATE") or "").strip()[:10]
            if not day_str:
                continue
            try:
                cur_day = date.fromisoformat(day_str)
            except ValueError:
                continue

            inflow_str = _clean_cell(row.get("inflow"))
            storage_str = _clean_cell(row.get("storage"))
            outflow_str = _clean_cell(row.get("outflow"))
            elev_str = _clean_cell(row.get("elevation"))
            evap_str = _clean_cell(row.get("evaporation"))

            storage_val = _parse_float(storage_str)
            outflow_val = _parse_float(outflow_str)
            evap_val = _parse_float(evap_str)

            if day_str >= start_date:
                if (
                    derive_missing_inflow
                    and not inflow_str
                    and storage_val is not None
                    and outflow_val is not None
                    and prev_storage is not None
                    and prev_day is not None
                    and (cur_day - prev_day).days == 1
                ):
                    evap_m3s = (evap_val / SEC_PER_DAY_TO_MCM) if (evap_val is not None and evap_val >= 0.0) else 0.0
                    q_net = outflow_val + (storage_val - prev_storage) / SEC_PER_DAY_TO_MCM + evap_m3s
                    q_net = min(100_000.0, max(0.0, q_net))
                    inflow_str = f"{q_net:.4f}"

                # Skip empty trailing/gap rows that observe neither target (inflow nor storage)
                if inflow_str or storage_str:
                    writer.writerow([day_str, inflow_str, storage_str, outflow_str, elev_str, evap_str])
                    written += 1

            prev_day = cur_day
            prev_storage = storage_val
    return written


def _copy_caravan_forcing(
    caravan_dir: Path,
    dam_id: str,
    dest_forcing: Path,
    *,
    gauge_map: Mapping[str, str] | None = None,
    episode_id: str | None = None,
) -> bool:
    """Copy matching Caravan/CARS catchment meteorological forcing CSV using explicit ``DAM_ID -> gauge_id`` mapping.

    Integer ResOpsUS ``DAM_ID`` values are distinct from Caravan/USGS/HYSETS gauge identifiers, so
    an explicit mapping (``gauge_map`` or ``DEFAULT_CARAVAN_GAUGE_MAP``) is required rather than
    blindly globbing ``*_{dam_id}.csv``.
    """

    mapping: dict[str, str] = dict(DEFAULT_CARAVAN_GAUGE_MAP)
    if gauge_map:
        mapping.update({str(k): str(v).strip() for k, v in gauge_map.items() if str(v).strip()})

    gauge_id = mapping.get(str(dam_id))
    if not gauge_id and episode_id:
        gauge_id = mapping.get(episode_id)
    if not gauge_id:
        return False

    clean_gid = gauge_id.removesuffix(".csv")
    if "_" in clean_gid:
        patterns = (f"**/{clean_gid}.csv",)
    else:
        patterns = (
            f"**/camels_{clean_gid}.csv",
            f"**/hysets_{clean_gid}.csv",
            f"**/usgs_{clean_gid}.csv",
            f"**/{clean_gid}.csv",
        )
    for pattern in patterns:
        matches = [
            p
            for p in sorted(caravan_dir.glob(pattern))
            if p.is_file() and not p.name.startswith("._") and "__MACOSX" not in p.parts
        ]
        if matches:
            dest_forcing.parent.mkdir(parents=True, exist_ok=True)
            dest_forcing.write_bytes(matches[0].read_bytes())
            return True
    return False


def fetch_resopsus(
    *,
    dest_root: Path | None = None,
    archive_path: Path | None = None,
    caravan_dir: Path | None = None,
    caravan_gauge_map: Mapping[str, str] | None = None,
    start_date: str = "2000-01-01",
    targets: tuple[ReservoirTarget, ...] = DEFAULT_RESERVOIRS,
) -> dict[str, int]:
    """Download/extract ResOpsUS (+ optional local Caravan/CARS forcing) into ``dest_root``."""

    out_dir = (dest_root or data_root()) / "hydrology" / "resopsus_reservoir_daily"
    out_dir.mkdir(parents=True, exist_ok=True)

    if archive_path is None:
        filename, url = _zenodo_file_url(RESOPSUS_ZENODO_RECORD, preferred_suffix=".zip")
        archive_path = out_dir / "_downloads" / filename
        if not archive_path.is_file():
            _download_file(url, archive_path)
    elif not archive_path.is_file():
        raise FileNotFoundError(f"ResOpsUS archive not found: {archive_path}")

    counts: dict[str, int] = {}
    with zipfile.ZipFile(archive_path) as zf:
        dam_map = _resolve_dam_ids(zf, targets)
        for target in targets:
            dam_id = dam_map[target.episode_id]
            ep_dir = out_dir / target.episode_id
            counts[target.episode_id] = _extract_reservoir_csv(
                zf, dam_id, ep_dir / "reservoir.csv", start_date=start_date
            )
            if caravan_dir is not None and caravan_dir.is_dir():
                _copy_caravan_forcing(
                    caravan_dir,
                    dam_id,
                    ep_dir / "forcing.csv",
                    gauge_map=caravan_gauge_map,
                    episode_id=target.episode_id,
                )
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            f"Fetch real ResOpsUS ({RESOPSUS_DOI}) daily reservoir operations "
            f"and optional Caravan/CARS ({CARAVAN_DOI}) forcing."
        )
    )
    parser.add_argument(
        "--dest",
        "--root",
        dest="dest",
        type=Path,
        default=None,
        help="ECOGYM_DATA_ROOT destination (default: catalog root)",
    )
    parser.add_argument("--archive", type=Path, default=None, help="Path to already-downloaded ResOpsUS.zip")
    parser.add_argument("--caravan-dir", type=Path, default=None, help="Optional local Caravan/CARS CSV directory")
    parser.add_argument(
        "--caravan-map",
        type=Path,
        default=None,
        help="Optional JSON file mapping ResOpsUS DAM_ID or episode_id -> Caravan gauge ID",
    )
    parser.add_argument("--start-date", default="2000-01-01", help="Earliest YYYY-MM-DD date to keep")
    args = parser.parse_args(argv)
    gauge_map: dict[str, str] | None = None
    if args.caravan_map is not None:
        gauge_map = json.loads(args.caravan_map.read_text(encoding="utf-8"))
    counts = fetch_resopsus(
        dest_root=args.dest,
        archive_path=args.archive,
        caravan_dir=args.caravan_dir,
        caravan_gauge_map=gauge_map,
        start_date=args.start_date,
    )
    for ep, n_rows in sorted(counts.items()):
        print(f"{ep}: {n_rows} daily rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
