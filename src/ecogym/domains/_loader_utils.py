"""Shared CSV table aggregation, sorted quantile, and streaming download helpers for domain loaders/fetchers."""

from __future__ import annotations

import csv
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from statistics import fmean

from ..data.loaders import _normalize, _number
from ..data.spec import DatasetSpec, TableSpec


def read_normalized_csv_table(
    path: Path,
    table: TableSpec,
    spec: DatasetSpec,
    parse_step: Callable[[str | None], int | None],
    *,
    on_value: Callable[[dict[int, dict[str, list[float]]], int, str, float], None] | None = None,
) -> dict[int, dict[str, float]]:
    """Read a CSV table with normalized column aliases, physical validity filtering, and per-step mean aggregation."""

    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            return {}
        normalized = {_normalize(name): name for name in reader.fieldnames if name}
        time_aliases = [_normalize(alias) for alias in table.time_columns]
        time_cols = [normalized[alias] for alias in time_aliases if alias in normalized]
        if not time_cols:
            raise ValueError(f"no time column {table.time_columns} in {path}")
        sources: dict[str, tuple[str, ...]] = {}
        for col_name in table.columns:
            col_spec = spec.column(col_name)
            matches: set[str] = set()
            for alias in (col_name, *col_spec.aliases):
                key = _normalize(alias)
                if key in normalized:
                    matches.add(normalized[key])
            sources[col_name] = tuple(sorted(matches))
        rows = list(reader)

    acc: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    col_specs = [(name, spec.column(name), sources[name]) for name in table.columns if sources[name]]
    for row in rows:
        stamp = next((row.get(tc) for tc in time_cols if row.get(tc)), None)
        step = parse_step(stamp)
        if step is None:
            continue
        for name, col_spec, matched in col_specs:
            vals = [v for v in (_number(row.get(src)) for src in matched) if v is not None and col_spec.admits(v)]
            if not vals:
                continue
            val = fmean(vals)
            acc[step][name].append(val)
            if on_value is not None:
                on_value(acc, step, name, val)

    return {step: {name: fmean(vals) for name, vals in by_col.items() if vals} for step, by_col in acc.items()}


def sorted_quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated quantile on a pre-sorted list (matches ``np.quantile(..., method='linear')``)."""

    m = len(sorted_vals)
    pos = q * (m - 1)
    lo = int(pos)
    hi = min(lo + 1, m - 1)
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def download_file(url: str, dest: Path, *, user_agent: str, timeout: int = 300) -> Path:
    """Atomically stream-download ``url`` to ``dest`` via a ``.part`` sibling file."""

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    return dest
