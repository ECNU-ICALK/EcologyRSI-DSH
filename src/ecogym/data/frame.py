"""The dense time grid every task reads from.

A ``Frame`` concatenates episodes (teams, sites) end to end. Within an
episode every time step from its first to its last observation has a row, so
a lag of k steps is always k rows back; steps missing from the source are
rows with ``present`` false and NaN values. ``time`` holds the true step index
(for hourly data, hours since 1899-12-30) and ``episode`` the episode code.
Reads never cross an episode boundary.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..kernel.canonical import canonical_json
from .spec import ColumnSpec, parse_step_seconds


@dataclass(frozen=True, slots=True, eq=False)
class Frame:
    dataset_id: str
    step: str
    time: np.ndarray
    episode: np.ndarray
    episode_ids: tuple[str, ...]
    present: np.ndarray
    columns: Mapping[str, np.ndarray]
    specs: Mapping[str, ColumnSpec]
    digest: str
    vintages: Mapping[str, np.ndarray] = field(default_factory=dict)
    vintage_specs: Mapping[str, ColumnSpec] = field(default_factory=dict)
    segment_id: np.ndarray | None = None

    def __post_init__(self) -> None:
        parse_step_seconds(self.step)
        if self.segment_id is not None and (
            not isinstance(self.segment_id, np.ndarray)
            or self.segment_id.ndim != 1
            or self.segment_id.shape != self.time.shape
            or self.segment_id.dtype != np.int64
        ):
            raise ValueError(
                "segment_id must be a 1D int64 ndarray aligned to time "
                f"{self.time.shape}, got {type(self.segment_id).__name__} "
                f"shape={getattr(self.segment_id, 'shape', None)} dtype={getattr(self.segment_id, 'dtype', None)}"
            )

    def __len__(self) -> int:
        return int(self.time.shape[0])

    @classmethod
    def build(
        cls,
        dataset_id: str,
        step: str,
        episodes: Sequence[tuple[str, np.ndarray, Mapping[str, np.ndarray]]],
        specs: Mapping[str, ColumnSpec],
        *,
        vintages: Mapping[str, Mapping[str, np.ndarray]] | None = None,
        vintage_specs: Mapping[str, ColumnSpec] | None = None,
        segment_ids: Mapping[str, np.ndarray] | None = None,
    ) -> Frame:
        """Assemble episodes given as ``(name, sorted unique times, values)``.

        Optional ``vintages`` maps ``episode_name -> {column: 2D array (len(times), H)}``
        for horizon-indexed forecast vintages aligned to each episode's present steps.
        Optional ``segment_ids`` maps ``episode_name -> 1D int64 array (len(times),)``
        identifying contiguous trajectory segments on present rows (absent rows get ``-1``).
        """

        parse_step_seconds(step)
        names = sorted(set().union(*(values.keys() for _, _, values in episodes))) if episodes else []
        episode_ids = tuple(name for name, _, _ in episodes)
        if segment_ids is not None:
            unknown_seg_eps = sorted(set(segment_ids) - set(episode_ids))
            if unknown_seg_eps:
                raise ValueError(f"segment_ids references unknown episodes: {unknown_seg_eps}")
        if vintages:
            unknown_eps = sorted(set(vintages) - set(episode_ids))
            if unknown_eps:
                raise ValueError(f"vintages references unknown episodes: {unknown_eps}")
            vnames = sorted(set().union(*(ep_v.keys() for ep_v in vintages.values())))
        else:
            vnames = []
        overlap = sorted(set(names) & set(vnames))
        if overlap:
            raise ValueError(f"columns cannot be both 1D columns and 3D vintages: {overlap}")

        vintage_horizons: dict[str, int] = {}
        if vnames:
            assert vintages is not None
            for name, episode_times, _ in episodes:
                ep_v = vintages.get(name)
                if not ep_v:
                    continue
                n_obs = int(np.asarray(episode_times).size)
                for vcol, raw in ep_v.items():
                    arr = np.asarray(raw, dtype=np.float64)
                    if arr.ndim != 2 or arr.shape[0] != n_obs or arr.shape[1] < 1:
                        raise ValueError(
                            f"vintage {vcol!r} for episode {name!r} must have shape ({n_obs}, H>=1), got {arr.shape}"
                        )
                    prev = vintage_horizons.get(vcol, 0)
                    if arr.shape[1] > prev:
                        vintage_horizons[vcol] = int(arr.shape[1])

        times, codes, present = [], [], []
        columns: dict[str, list[np.ndarray]] = {name: [] for name in names}
        vintage_parts: dict[str, list[np.ndarray]] = {vcol: [] for vcol in vnames}
        segment_parts: list[np.ndarray] = []
        for code, (name, episode_times, values) in enumerate(episodes):
            episode_times = np.asarray(episode_times, dtype=np.int64)
            if episode_times.size == 0 or np.any(np.diff(episode_times) <= 0):
                raise ValueError(f"episode {name} needs strictly increasing times")
            dense = np.arange(episode_times[0], episode_times[-1] + 1, dtype=np.int64)
            position = episode_times - episode_times[0]
            mask = np.zeros(dense.size, dtype=bool)
            mask[position] = True
            times.append(dense)
            codes.append(np.full(dense.size, code, dtype=np.int32))
            present.append(mask)
            if segment_ids is not None:
                sgrid = np.full(dense.size, -1, dtype=np.int64)
                if name in segment_ids:
                    sarr = np.asarray(segment_ids[name], dtype=np.int64)
                    if sarr.ndim != 1 or sarr.shape[0] != episode_times.size:
                        raise ValueError(
                            f"segment_ids for episode {name!r} must have shape "
                            f"({episode_times.size},), got {sarr.shape}"
                        )
                    sgrid[position] = sarr
                else:
                    sgrid[position] = 0
                segment_parts.append(sgrid)
            for column in names:
                grid = np.full(dense.size, np.nan)
                if column in values:
                    grid[position] = np.asarray(values[column], dtype=np.float64)
                columns[column].append(grid)
            if vnames:
                assert vintages is not None
                ep_v = vintages.get(name, {})
                for vcol in vnames:
                    vgrid = np.full((dense.size, vintage_horizons[vcol]), np.nan, dtype=np.float64)
                    if vcol in ep_v:
                        arr = np.asarray(ep_v[vcol], dtype=np.float64)
                        vgrid[position, : arr.shape[1]] = arr
                    vintage_parts[vcol].append(vgrid)

        frame_columns = {name: _readonly(np.concatenate(parts)) for name, parts in columns.items()}
        frame_vintages = {
            vcol: _readonly(np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float64))
            for vcol, parts in vintage_parts.items()
        }
        time = _readonly(np.concatenate(times) if times else np.zeros(0, np.int64))
        episode = _readonly(np.concatenate(codes) if codes else np.zeros(0, np.int32))
        present_rows = _readonly(np.concatenate(present) if present else np.zeros(0, bool))
        frame_segment_id = (
            _readonly(np.concatenate(segment_parts) if segment_parts else np.zeros(0, np.int64))
            if segment_ids is not None
            else None
        )
        kept_specs = {name: specs[name] for name in names}
        vspec_source = vintage_specs if vintage_specs is not None else {}
        kept_vintage_specs: dict[str, ColumnSpec] = {}
        for vcol in vnames:
            if vcol in vspec_source:
                kept_vintage_specs[vcol] = vspec_source[vcol]
            elif vcol in specs:
                kept_vintage_specs[vcol] = specs[vcol]
            else:
                raise KeyError(f"missing ColumnSpec for vintage column {vcol!r}")
        return cls(
            dataset_id=dataset_id,
            step=step,
            time=time,
            episode=episode,
            episode_ids=episode_ids,
            present=present_rows,
            columns=frame_columns,
            specs=kept_specs,
            digest=_frame_digest(
                dataset_id,
                step,
                episode_ids,
                time,
                episode,
                present_rows,
                frame_columns,
                kept_specs,
                vintages=frame_vintages,
                vintage_specs=kept_vintage_specs,
                segment_id=frame_segment_id,
            ),
            vintages=frame_vintages,
            vintage_specs=kept_vintage_specs,
            segment_id=frame_segment_id,
        )

    def episode_code(self, name: str) -> int:
        try:
            return self.episode_ids.index(name)
        except ValueError:
            raise KeyError(f"{self.dataset_id} has no episode {name}") from None

    def episode_rows(self, name: str) -> slice:
        rows = np.flatnonzero(self.episode == self.episode_code(name))
        return slice(int(rows[0]), int(rows[-1]) + 1)

    def present_times(self, name: str) -> np.ndarray:
        rows = self.episode_rows(name)
        return self.time[rows][self.present[rows]]

    def select(self, names: Sequence[str]) -> Frame:
        """A frame holding only the named episodes, in the given order."""

        episodes = []
        ep_vintages: dict[str, dict[str, np.ndarray]] | None = {} if self.vintages else None
        ep_segments: dict[str, np.ndarray] | None = {} if self.segment_id is not None else None
        for name in names:
            rows = self.episode_rows(name)
            keep = self.present[rows]
            episodes.append(
                (
                    name,
                    self.time[rows][keep],
                    {column: values[rows][keep] for column, values in self.columns.items()},
                )
            )
            if ep_vintages is not None:
                ep_vintages[name] = {
                    vname: arr[rows][keep] for vname, arr in self.vintages.items()
                }
            if ep_segments is not None and self.segment_id is not None:
                ep_segments[name] = self.segment_id[rows][keep]
        return Frame.build(
            self.dataset_id,
            self.step,
            episodes,
            self.specs,
            vintages=ep_vintages,
            vintage_specs=self.vintage_specs if self.vintages else None,
            segment_ids=ep_segments,
        )


def _readonly(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


_CANONICAL_NAN_U64 = np.uint64(0x7FF8000000000000)
_DIGEST_DECIMALS = 9
_DIGEST_ROUND_BOUND = 1e15


def _canonical_float_bytes(array: np.ndarray) -> bytes:
    """Canonical little-endian float64 bytes invariant to 1-ULP SIMD drift, -0.0, and NaN payloads."""

    arr = np.array(array, dtype="<f8", copy=True, order="C")
    roundable = np.isfinite(arr) & (np.abs(arr) < _DIGEST_ROUND_BOUND)
    if np.any(roundable):
        rounded = np.round(arr[roundable], _DIGEST_DECIMALS)
        rounded[rounded == 0.0] = 0.0
        arr[roundable] = rounded
    zeros = arr == 0.0
    if np.any(zeros):
        arr[zeros] = 0.0
    nans = np.isnan(arr)
    if np.any(nans):
        arr.view("<u8")[nans] = _CANONICAL_NAN_U64
    return arr.tobytes()


def _frame_digest(
    dataset_id: str,
    step: str,
    episode_ids: tuple[str, ...],
    time: np.ndarray,
    episode: np.ndarray,
    present: np.ndarray,
    columns: Mapping[str, np.ndarray],
    specs: Mapping[str, ColumnSpec],
    *,
    vintages: Mapping[str, np.ndarray] | None = None,
    vintage_specs: Mapping[str, ColumnSpec] | None = None,
    segment_id: np.ndarray | None = None,
    canonicalize: bool = True,
) -> str:
    sha = hashlib.sha256()
    if not vintages:
        header: dict[str, object] = {
            "schema": "ecogym.frame/1",
            "dataset_id": dataset_id,
            "step": step,
            "episodes": list(episode_ids),
            "columns": {name: [specs[name].role, specs[name].unit] for name in sorted(columns)},
        }
        if segment_id is not None:
            header["has_segment_id"] = True
        sha.update(canonical_json(header).encode("utf-8"))
        sha.update(time.astype("<i8").tobytes())
        sha.update(episode.astype("<i4").tobytes())
        sha.update(present.astype("u1").tobytes())
        for name in sorted(columns):
            sha.update(name.encode("utf-8"))
            sha.update(
                _canonical_float_bytes(columns[name])
                if canonicalize
                else columns[name].astype("<f8").tobytes()
            )
        if segment_id is not None:
            sha.update(b"segment_id:" + segment_id.astype("<i8").tobytes())
        return sha.hexdigest()
    vspecs = vintage_specs if vintage_specs is not None else specs
    header = {
        "schema": "ecogym.frame/2",
        "dataset_id": dataset_id,
        "step": step,
        "episodes": list(episode_ids),
        "columns": {name: [specs[name].role, specs[name].unit] for name in sorted(columns)},
        "vintages": {
            name: [vspecs[name].role, vspecs[name].unit, int(vintages[name].shape[1])]
            for name in sorted(vintages)
        },
    }
    if segment_id is not None:
        header["has_segment_id"] = True
    sha.update(canonical_json(header).encode("utf-8"))
    sha.update(time.astype("<i8").tobytes())
    sha.update(episode.astype("<i4").tobytes())
    sha.update(present.astype("u1").tobytes())
    for name in sorted(columns):
        sha.update(name.encode("utf-8"))
        sha.update(
            _canonical_float_bytes(columns[name])
            if canonicalize
            else columns[name].astype("<f8").tobytes()
        )
    for name in sorted(vintages):
        sha.update(b"vintage:" + name.encode("utf-8"))
        sha.update(
            _canonical_float_bytes(vintages[name])
            if canonicalize
            else np.ascontiguousarray(vintages[name], dtype="<f8").tobytes()
        )
    if segment_id is not None:
        sha.update(b"segment_id:" + segment_id.astype("<i8").tobytes())
    return sha.hexdigest()


__all__ = ["Frame", "_canonical_float_bytes"]
