"""Downloader & ETL script for Jena Municipal WWTP 15-minute dataset (Zenodo 24832738).

Downloads Engelke & Gamboa (2025), *"Aeration-system signals of a municipal WWTP:
cleaned 15-minute dataset (48 signals, 2025)"*, DOI ``10.5281/zenodo.24832738`` (CC-BY-4.0),
into ``$ECOGYM_DATA_ROOT/bioreactor/jena_wwtp_hourly/WWTP_JENA_MAIN/aeration.csv``.

NEVER fabricates synthetic data pretending to be real observations: raises an error if
Zenodo is unreachable or the upstream archive lacks required signals.

Usage::

    python -m ecogym.domains.bioreactor.fetch
    python -m ecogym.domains.bioreactor.fetch --dest /path/to/data_root --source-csv /path/to/raw.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import urllib.request
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath

from ...data.catalog import data_root
from .._loader_utils import download_file

JENA_WWTP_ZENODO_RECORD = "24832738"
JENA_WWTP_DOI = "10.5281/zenodo.24832738"
DEFAULT_EPISODE = "WWTP_JENA_MAIN"

# European 3-phase 400 V / 50 Hz industrial VFD blower motor (constant V/f, cos phi ~ 0.85):
# P_k (kW) = sqrt(3) * V_ll * (f_k / f_nom) * I_k * cos_phi / 1000
VFD_LINE_VOLTAGE_V = 400.0
VFD_NOMINAL_FREQ_HZ = 50.0
VFD_POWER_FACTOR = 0.85
VFD_KW_PER_AMP_HZ = math.sqrt(3.0) * VFD_LINE_VOLTAGE_V * VFD_POWER_FACTOR / (1000.0 * VFD_NOMINAL_FREQ_HZ)
_CURRENT_STRIP_TOKENS = frozenset({"current", "amp", "amps"})
_FREQ_STRIP_TOKENS = frozenset({"frequency", "freq", "hz"})

_NORM = re.compile(r"[^a-z0-9]+")
_METADATA_CSV_NAMES = frozenset({"variables.csv", "observation_masks.csv", "metadata.csv", "manifest.csv"})
_EXCLUDED_CSV_KEYWORDS = ("variable", "mask", "manifest", "readme", "meta")

# Token-boundary keyword matchers for Engelke & Gamboa (2025) 48-signal header names.
# Every tuple is matched against exact underscore-delimited normalized tokens so short tokens
# like "do", "o2", or "flow" never match unrelated columns (e.g. "window", "co2", "overflow").
SIGNAL_PATTERNS: dict[str, tuple[tuple[str, ...], ...]] = {
    "timestamp": (
        ("interval", "start"),
        ("timestamp",),
        ("datetime",),
        ("time",),
        ("date",),
    ),
    "dissolved_oxygen": (
        ("dissolved", "oxygen"),
        ("do", "concentration"),
        ("do",),
        ("o2",),
        ("oxygen",),
    ),
    "ammonium_n": (
        ("nh4",),
        ("ammonium",),
    ),
    "nitrate_n": (
        ("nitrate", "nitri"),
        ("no3", "nitri"),
        ("nitrate",),
        ("no3",),
    ),
    "aeration_airflow": (
        ("air", "volume"),
        ("aeration", "airflow"),
        ("air", "flow"),
        ("airflow",),
        ("luft",),
    ),
    "water_temperature": (
        ("water", "temperature"),
        ("water", "temp"),
        ("temperature",),
        ("temp",),
    ),
    "influent_flow": (
        ("influent", "flow"),
        ("total", "effluent", "flow"),
        ("effluent", "flow"),
        ("durchfluss",),
        ("flow",),
    ),
    "return_sludge_flow": (
        ("return", "sludge"),
        ("ras",),
        ("ruecklauf",),
    ),
    "blower_power_kw": (
        ("blower", "power"),
        ("blower", "kw"),
        ("compressor", "power"),
        ("compressor", "kw"),
        ("blower", "current"),
        ("compressor", "current"),
        ("blower", "freq"),
        ("compressor", "frequency"),
        ("compressor",),
        ("geblaese",),
    ),
    "air_header_pressure_mbar": (
        ("header", "pressure"),
        ("air", "pressure"),
        ("druck",),
    ),
    "valve_opening_pct": (
        ("valve", "opening"),
        ("valve", "open"),
        ("valve",),
        ("klappe",),
    ),
}

# Per-signal token exclusions to prevent cross-zone or cross-role contamination on broad fallbacks.
_SIGNAL_EXCLUDED_TOKENS: dict[str, frozenset[str]] = {
    "nitrate_n": frozenset({"deni", "denitrification"}),
    "influent_flow": frozenset({"air", "airflow", "sludge", "ras", "return"}),
    "blower_power_kw": frozenset({"operating", "hours"}),
}


def _norm(text: str) -> str:
    return _NORM.sub("_", text.strip().lower()).strip("_")


def _tokens(text: str) -> frozenset[str]:
    normed = _norm(text)
    return frozenset(tok for tok in normed.split("_") if tok)


def _match_columns(fieldnames: list[str]) -> dict[str, list[str]]:
    """Map canonical bioreactor signal names to raw CSV columns using token-boundary matching."""

    tokenized_cols = [(_tokens(col), col) for col in fieldnames if col]
    matched: dict[str, list[str]] = {}
    for canonical, token_groups in SIGNAL_PATTERNS.items():
        excluded = _SIGNAL_EXCLUDED_TOKENS.get(canonical, frozenset())
        hits: list[str] = []
        for tokens in token_groups:
            req = frozenset(tokens)
            group_hits = [
                orig
                for col_toks, orig in tokenized_cols
                if req <= col_toks and not (excluded and (col_toks & excluded))
            ]
            if group_hits:
                hits = group_hits
                break
        # Fallback if all nitrate columns were denitrification-only (no nitri/generic columns)
        if not hits and excluded:
            for tokens in token_groups:
                req = frozenset(tokens)
                if canonical == "influent_flow" and req == frozenset({"flow"}):
                    continue
                if canonical == "blower_power_kw" and req == frozenset({"compressor"}):
                    continue
                group_hits = [orig for col_toks, orig in tokenized_cols if req <= col_toks]
                if group_hits:
                    hits = group_hits
                    break
        if hits:
            matched[canonical] = hits
    return matched


def _parse_values(row: Mapping[str, str | None], cols: Sequence[str]) -> list[float]:
    vals: list[float] = []
    for col in cols:
        raw = row.get(col)
        if raw is None:
            continue
        text = raw.strip().replace(",", ".")
        if not text:
            continue
        try:
            v = float(text)
        except ValueError:
            continue
        if math.isfinite(v):
            vals.append(v)
    return vals


def _mean_str(row: Mapping[str, str | None], cols: Sequence[str], *, scale: float = 1.0) -> str:
    vals = _parse_values(row, cols)
    if not vals:
        return ""
    return f"{(sum(vals) / len(vals)) * scale:.6g}"


def _scaled_total_str(row: Mapping[str, str | None], cols: Sequence[str], *, scale: float = 1.0) -> str:
    """Convert multi-zone 15-min volumes into total hourly plant flow (preserving scale if a sensor drops)."""

    vals = _parse_values(row, cols)
    if not vals:
        return ""
    mean_zone = sum(vals) / len(vals)
    return f"{mean_zone * len(cols) * scale:.6g}"


def _blower_unit_key(
    col: str,
    drop_tokens: frozenset[str],
    *,
    strip_trailing_unit: str | None = None,
) -> tuple[str, ...]:
    """Extract blower/compressor identity key (e.g. ``('compressor', '1')`` or ``('compressor', 'a')``).

    Only strips a single-letter trailing unit suffix (like ``_a`` in ``blower_1_current_a``) when
    preceded by a measurement keyword in ``drop_tokens``, so letter-indexed units such as
    ``compressor_a_current`` / ``compressor_a_frequency`` keep their ``'a'`` identifier and pair cleanly.
    """

    toks = [tok for tok in _norm(col).split("_") if tok]
    if (
        strip_trailing_unit is not None
        and len(toks) >= 2
        and toks[-1] == strip_trailing_unit
        and any(tok in drop_tokens for tok in toks[:-1])
    ):
        toks = toks[:-1]
    return tuple(tok for tok in toks if tok not in drop_tokens)


def _pair_blower_columns(
    current_cols: Sequence[str],
    freq_cols: Sequence[str],
) -> list[tuple[str, str]]:
    """Pair each blower/compressor current column with its matching frequency column by unit index."""

    freq_by_key: dict[tuple[str, ...], str] = {}
    for fcol in freq_cols:
        key = _blower_unit_key(fcol, _FREQ_STRIP_TOKENS)
        if key not in freq_by_key:
            freq_by_key[key] = fcol
    pairs: list[tuple[str, str]] = []
    for ccol in current_cols:
        key = _blower_unit_key(ccol, _CURRENT_STRIP_TOKENS, strip_trailing_unit="a")
        fcol = freq_by_key.get(key)
        if fcol is not None:
            pairs.append((ccol, fcol))
    return pairs


def _is_direct_power_cols(cols: Sequence[str]) -> bool:
    """True when matched blower columns directly measure electrical power in kW."""

    return bool(cols) and all(bool(_tokens(c) & {"power", "kw"}) for c in cols)


def _blower_proxy_str(
    row: Mapping[str, str | None],
    blower_cols: Sequence[str],
    freq_cols: Sequence[str],
    *,
    is_direct_power: bool | None = None,
    paired_cur_freq: Sequence[tuple[str, str]] | None = None,
    kw_per_amp_hz: float = VFD_KW_PER_AMP_HZ,
) -> str:
    """Compute realistic per-blower electrical power (kW) from direct power or paired ``mean(I_k * f_k)``.

    For VFD current+frequency signals (e.g. Jena WWTP ``compressor_<k>_current`` and
    ``compressor_<k>_frequency``), computes per-blower ``I_k * f_k`` before averaging across
    blowers (avoiding cross-blower ``mean(I) * mean(f)`` bias) and scales to kW via
    :data:`VFD_KW_PER_AMP_HZ`. If frequency is missing on a row (or absent from the table),
    emits ``""`` (NaN) rather than mixing raw Amperes into a kW column.
    """

    direct = _is_direct_power_cols(blower_cols) if is_direct_power is None else is_direct_power
    if direct:
        return _mean_str(row, blower_cols)
    pairs = list(paired_cur_freq) if paired_cur_freq is not None else _pair_blower_columns(blower_cols, freq_cols)
    if not pairs:
        return ""
    per_blower_if: list[float] = []
    for cur_col, freq_col in pairs:
        c_vals = _parse_values(row, (cur_col,))
        f_vals = _parse_values(row, (freq_col,))
        if not c_vals or not f_vals:
            continue
        i_k = c_vals[0]
        f_k = f_vals[0]
        if i_k < 0.0 or f_k < 0.0:
            continue
        per_blower_if.append(i_k * f_k)
    if not per_blower_if:
        return ""
    mean_kw = (sum(per_blower_if) / len(per_blower_if)) * kw_per_amp_hz
    return f"{mean_kw:.6g}"


def _is_air_volume_15m(cols: Sequence[str]) -> bool:
    """True when matched aeration columns represent 15-min air volumes (m^3 per 15 min) rather than m^3/h."""

    return bool(cols) and all("volume" in _tokens(c) and "m3h" not in _tokens(c) for c in cols)


def _is_effluent_volume_15m(cols: Sequence[str]) -> bool:
    """True when matched flow columns are Jena 15-min effluent volumes (m^3 per 15 min)."""

    return bool(cols) and all(
        "effluent" in _tokens(c) and "flow" in _tokens(c) and not ({"m3h", "h", "hr"} & _tokens(c)) for c in cols
    )


def _select_csv_asset(entries: Sequence[tuple[str, str]]) -> tuple[str, str] | None:
    """Select the primary signal CSV from Zenodo record files, preferring ``cleaned_signals.csv``.

    Explicitly rejects metadata/mask CSVs such as ``variables.csv`` (6.8 KB) and ``observation_masks.csv``.
    """

    csv_entries = [(k, u) for k, u in entries if k.lower().endswith(".csv")]
    if not csv_entries:
        return None

    def rank(entry: tuple[str, str]) -> tuple[int, int, str]:
        name = PurePosixPath(entry[0]).name.lower()
        if name == "cleaned_signals.csv":
            return (0, 0, name)
        if name in _METADATA_CSV_NAMES or any(bad in name for bad in _EXCLUDED_CSV_KEYWORDS):
            return (9, len(name), name)
        if any(good in name for good in ("signal", "aeration", "cleaned")):
            return (1, len(name), name)
        return (2, len(name), name)

    ranked = sorted(csv_entries, key=rank)
    best = ranked[0]
    if rank(best)[0] >= 9:
        return None
    return best


def _select_zip_csv_member(members: Sequence[str]) -> str | None:
    """Select the primary signal CSV inside a ZIP archive, excluding ``__MACOSX`` and metadata tables."""

    clean = [
        m
        for m in members
        if m.lower().endswith(".csv")
        and not m.endswith("/")
        and not any(part == "__MACOSX" or part.startswith("._") for part in PurePosixPath(m).parts)
    ]
    selected = _select_csv_asset([(m, m) for m in clean])
    return selected[0] if selected is not None else None


def _zenodo_files(record_id: str) -> list[tuple[str, str]]:
    api_url = f"https://zenodo.org/api/records/{record_id}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "ecogym-bioreactor-fetch/1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    out: list[tuple[str, str]] = []
    for entry in payload.get("files") or []:
        key = str(entry.get("key") or "")
        link = (entry.get("links") or {}).get("self")
        if key and link:
            out.append((key, str(link)))
    if not out:
        raise RuntimeError(f"Zenodo record {record_id} exposes no downloadable files")
    return out


def _download_file(url: str, dest: Path) -> Path:
    return download_file(url, dest, user_agent="ecogym-bioreactor-fetch/1")


def _convert_csv(source_csv: Path, dest_csv: Path) -> int:
    """Standardize a Jena WWTP 15-minute CSV into ecogym's canonical column layout.

    Converts 15-minute ``air_volume`` signals (m^3 per 15 min across aeration zones) into total
    plant hourly airflow (``m^3/h``, i.e. ``4 * sum(zones)``), separates nitrification-zone
    ``nitrate_no3_nitri_*`` from denitrification-zone sensors, and computes the VODIWABEKA
    blower load proxy ``mean(current) * mean(frequency)`` when compressor current & frequency
    columns are both present.
    """

    with source_csv.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        sample = stream.read(4096)
        stream.seek(0)
        delimiter = ";" if sample.count(";") > sample.count(",") else ","
        reader = csv.DictReader(stream, delimiter=delimiter)
        if not reader.fieldnames:
            raise RuntimeError(f"Jena WWTP CSV has no header: {source_csv}")
        fieldnames = list(reader.fieldnames)
        col_map = _match_columns(fieldnames)
        required = ("timestamp", "dissolved_oxygen", "ammonium_n", "nitrate_n", "aeration_airflow")
        missing = [k for k in required if k not in col_map]
        if missing:
            raise RuntimeError(f"Jena WWTP CSV {source_csv} lacks required signals: {missing}")

        air_cols = col_map["aeration_airflow"]
        air_is_vol15 = _is_air_volume_15m(air_cols)
        flow_cols = col_map.get("influent_flow", [])
        flow_scale = 4.0 if _is_effluent_volume_15m(flow_cols) else 1.0

        blower_cols = col_map.get("blower_power_kw", [])
        blower_is_direct_power = _is_direct_power_cols(blower_cols)
        blower_freq_cols: list[str] = []
        blower_pairs: list[tuple[str, str]] = []
        if blower_cols and not blower_is_direct_power and all("current" in _tokens(c) for c in blower_cols):
            excluded_blower = _SIGNAL_EXCLUDED_TOKENS["blower_power_kw"]
            blower_freq_cols = [
                c
                for c in fieldnames
                if c
                and not (_tokens(c) & excluded_blower)
                and (
                    {"compressor", "frequency"} <= _tokens(c)
                    or {"compressor", "freq"} <= _tokens(c)
                    or {"blower", "frequency"} <= _tokens(c)
                    or {"blower", "freq"} <= _tokens(c)
                )
            ]
            blower_pairs = _pair_blower_columns(blower_cols, blower_freq_cols)

        out_cols = [
            "timestamp",
            "dissolved_oxygen",
            "ammonium_n",
            "nitrate_n",
            "aeration_airflow",
            "water_temperature",
            "influent_flow",
            "return_sludge_flow",
            "blower_power_kw",
            "air_header_pressure_mbar",
            "valve_opening_pct",
        ]
        dest_csv.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with dest_csv.open("w", encoding="utf-8", newline="") as out_stream:
            writer = csv.writer(out_stream)
            writer.writerow(out_cols)
            ts_col = col_map["timestamp"][0]
            for row in reader:
                ts = str(row.get(ts_col) or "").strip()
                if not ts:
                    continue
                air_val = (
                    _scaled_total_str(row, air_cols, scale=4.0) if air_is_vol15 else _mean_str(row, air_cols)
                )
                flow_val = _mean_str(row, flow_cols, scale=flow_scale) if flow_cols else ""
                blower_val = (
                    _blower_proxy_str(
                        row,
                        blower_cols,
                        blower_freq_cols,
                        is_direct_power=blower_is_direct_power,
                        paired_cur_freq=blower_pairs,
                    )
                    if blower_cols
                    else ""
                )
                writer.writerow([
                    ts,
                    _mean_str(row, col_map["dissolved_oxygen"]),
                    _mean_str(row, col_map["ammonium_n"]),
                    _mean_str(row, col_map["nitrate_n"]),
                    air_val,
                    _mean_str(row, col_map["water_temperature"]) if "water_temperature" in col_map else "",
                    flow_val,
                    _mean_str(row, col_map["return_sludge_flow"]) if "return_sludge_flow" in col_map else "",
                    blower_val,
                    _mean_str(row, col_map["air_header_pressure_mbar"])
                    if "air_header_pressure_mbar" in col_map
                    else "",
                    _mean_str(row, col_map["valve_opening_pct"]) if "valve_opening_pct" in col_map else "",
                ])
                written += 1
    return written


def fetch_jena_wwtp(
    *,
    dest_root: Path | None = None,
    source_csv: Path | None = None,
    episode_id: str = DEFAULT_EPISODE,
) -> Path:
    """Download/standardize the Jena WWTP 15-minute dataset into ``dest_root``."""

    out_dir = (dest_root or data_root()) / "bioreactor" / "jena_wwtp_hourly"
    ep_csv = out_dir / episode_id / "aeration.csv"

    if source_csv is None:
        dl_dir = out_dir / "_downloads"
        files = _zenodo_files(JENA_WWTP_ZENODO_RECORD)
        csv_entry = _select_csv_asset(files)
        zip_entry = next(((k, u) for k, u in files if k.lower().endswith(".zip")), None)
        if csv_entry is not None:
            fname, url = csv_entry
            source_csv = dl_dir / fname
            if not source_csv.is_file():
                _download_file(url, source_csv)
        elif zip_entry is not None:
            fname, url = zip_entry
            zpath = dl_dir / fname
            if not zpath.is_file():
                _download_file(url, zpath)
            with zipfile.ZipFile(zpath) as zf:
                member = _select_zip_csv_member(zf.namelist())
                if member is None:
                    raise RuntimeError(f"Zenodo archive {zpath} contains no signal CSV files")
                extracted = dl_dir / Path(member).name
                extracted.write_bytes(zf.read(member))
                source_csv = extracted
        else:
            raise RuntimeError(f"No signal CSV or ZIP asset found in Zenodo record {JENA_WWTP_ZENODO_RECORD}")
    elif not source_csv.is_file():
        raise FileNotFoundError(f"Jena WWTP source CSV not found: {source_csv}")

    _convert_csv(source_csv, ep_csv)
    return ep_csv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=f"Fetch real Jena WWTP 15-minute aeration dataset ({JENA_WWTP_DOI}, CC-BY-4.0)."
    )
    parser.add_argument(
        "--dest",
        "--root",
        dest="dest",
        type=Path,
        default=None,
        help="ECOGYM_DATA_ROOT destination (default: catalog root)",
    )
    parser.add_argument("--source-csv", type=Path, default=None, help="Path to already-downloaded Jena WWTP CSV")
    parser.add_argument("--episode", default=DEFAULT_EPISODE, help=f"Episode folder name (default: {DEFAULT_EPISODE})")
    args = parser.parse_args(argv)
    out = fetch_jena_wwtp(dest_root=args.dest, source_csv=args.source_csv, episode_id=args.episode)
    print(f"Wrote standardized Jena WWTP data to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
