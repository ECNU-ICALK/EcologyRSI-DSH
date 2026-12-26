"""Domain-agnostic grouped stratified cross-validation splits for segmented panel tasks.

When a ``Frame`` carries explicit ``segment_id`` labels and ``calibration_fit`` contains
at least ``MIN_PANEL_PRE_SEGMENTS`` distinct non-negative trajectory segments, chronological
prefix/suffix cuts can confound experimental factors or omit active targets from one half
depending on raw segment concatenation order.

``select_panel_pre_split`` fingerprints every segment strictly from visible columns
(active-target binary presence + quantile/discrete bins of varying visible covariates) and
deterministically partitions segments into disjoint ``fit_prefix`` (~60-65%) and ``pre``
(~35-40%) folds with simultaneous marginal balance across target signatures, active targets,
and covariate levels. The partition is invariant to raw segment concatenation order and
strictly respects segment boundaries (keeping each segment's trailing barrier rows intact).
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from ..data.frame import Frame, _canonical_float_bytes
from ..task.spec import TaskSpec

DEFAULT_PANEL_PRE_FIT_SHARE = 0.625
MIN_PANEL_PRE_SEGMENTS = 4
_ACTIVE_EPS = 1e-12
_MAX_DISCRETE_LEVELS = 4
_QUANTILE_PROBS = (0.25, 0.50, 0.75)


@dataclass(frozen=True, slots=True, eq=False)
class PanelPreSplit:
    """Grouped stratified ``calibration_fit_prefix`` vs ``calibration_pre`` split over panel segments."""

    episode: str
    fit_prefix_segments: tuple[int, ...]
    pre_segments: tuple[int, ...]
    fit_prefix_mask: np.ndarray
    pre_mask: np.ndarray
    fit_prefix_origin_mask: np.ndarray
    pre_origin_mask: np.ndarray
    fit_share: float


def _visible_covariate_columns(frame: Frame, task: TaskSpec) -> tuple[str, ...]:
    """Sorted visible 1D covariate columns eligible for segment stratification (never targets/audit)."""

    allowed_roles = (set(task.known_future_roles) | {"action", "environment"}) - {"audit", "outcome"}
    readable_roles = set(task.exogenous_roles) | set(task.known_future_roles)
    excluded = set(task.target_names)
    if task.strata_column:
        excluded.add(task.strata_column)
    return tuple(
        sorted(
            name
            for name, spec in frame.specs.items()
            if name in frame.columns
            and name not in excluded
            and spec.role in allowed_roles
            and spec.role in readable_roles
        )
    )


def _segment_slot_mask(
    ep_len: int,
    in_fit: np.ndarray,
    ep_seg: np.ndarray,
    selected: frozenset[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Build ``(slot_mask, origin_mask)`` over episode rows for ``selected`` segments strictly inside ``in_fit``.

    ``origin_mask`` marks active rows where ``ep_seg in selected``.
    ``slot_mask`` additionally attaches any immediately trailing negative-id barrier rows
    strictly inside ``in_fit`` so lag/horizon shifts never bridge across adjacent segments.
    """

    origin_mask = np.zeros(ep_len, dtype=bool)
    slot_mask = np.zeros(ep_len, dtype=bool)
    if in_fit.size == 0 or not selected:
        return slot_mask, origin_mask

    in_fit_list = in_fit.tolist()
    fit_segs = ep_seg[in_fit].tolist()
    n_fit = len(in_fit_list)
    idx = 0
    while idx < n_fit:
        seg_val = int(fit_segs[idx])
        if seg_val < 0:
            idx += 1
            continue
        run_start = idx
        while idx < n_fit and int(fit_segs[idx]) == seg_val:
            idx += 1
        run_end = idx
        barrier_end = run_end
        while barrier_end < n_fit and int(fit_segs[barrier_end]) < 0:
            barrier_end += 1
        if seg_val in selected:
            for pos in range(run_start, run_end):
                row_i = int(in_fit_list[pos])
                origin_mask[row_i] = True
                slot_mask[row_i] = True
            for pos in range(run_end, barrier_end):
                slot_mask[int(in_fit_list[pos])] = True
        idx = barrier_end
    return slot_mask, origin_mask


def select_panel_pre_split(
    frame: Frame,
    episode: str,
    in_fit_idx: np.ndarray,
    task: TaskSpec,
    *,
    fit_share: float = DEFAULT_PANEL_PRE_FIT_SHARE,
) -> PanelPreSplit | None:
    """Deterministically partition segmented ``calibration_fit`` units into ``fit_prefix`` and ``pre``.

    Returns ``None`` when ``frame.segment_id`` is absent or ``in_fit_idx`` contains fewer than
    ``MIN_PANEL_PRE_SEGMENTS`` distinct non-negative segments, allowing callers to retain standard
    chronological splitting on continuous time series.
    """

    raw_seg = getattr(frame, "segment_id", None)
    if raw_seg is None:
        return None
    in_fit = np.asarray(in_fit_idx, dtype=np.int64).ravel()
    if in_fit.size == 0:
        return None

    rows = frame.episode_rows(episode)
    ep_start = int(rows.start)
    ep_len = int(rows.stop - rows.start)
    if ep_len <= 0:
        return None

    ep_seg = np.asarray(raw_seg[rows], dtype=np.int64).ravel()
    if ep_seg.shape[0] != ep_len:
        return None
    fit_seg = ep_seg[in_fit]
    seg_ids = sorted({int(s) for s in fit_seg.tolist() if int(s) >= 0})
    n_segs = len(seg_ids)
    if n_segs < MIN_PANEL_PRE_SEGMENTS:
        return None

    target_cols = tuple(name for name in task.target_names if name in frame.columns)
    cov_cols = _visible_covariate_columns(frame, task)
    seg_gidx: dict[int, np.ndarray] = {
        sid: ep_start + in_fit[fit_seg == sid] for sid in seg_ids
    }

    # 1. Binary active-target presence signature per segment (visible targets only).
    target_sig: dict[int, tuple[int, ...]] = {}
    for sid in seg_ids:
        g_idx = seg_gidx[sid]
        bits: list[int] = []
        for tcol in target_cols:
            vals = frame.columns[tcol][g_idx]
            fin = vals[np.isfinite(vals)]
            bits.append(1 if (fin.size > 0 and bool(np.any(np.abs(fin) > _ACTIVE_EPS))) else 0)
        target_sig[sid] = tuple(bits)

    # 2. Discrete/quantile-binned covariate levels per segment (varying visible covariates only).
    cov_means: dict[str, dict[int, float]] = {}
    for ccol in cov_cols:
        arr = frame.columns[ccol]
        by_seg: dict[int, float] = {}
        for sid in seg_ids:
            vals = arr[seg_gidx[sid]]
            fin = vals[np.isfinite(vals)]
            by_seg[sid] = float(np.mean(fin)) if fin.size > 0 else float("nan")
        cov_means[ccol] = by_seg

    varying_cols: list[str] = []
    cov_bins: dict[str, dict[int, int]] = {}
    for ccol in cov_cols:
        by_seg = cov_means[ccol]
        finite_rounded = [round(v, 9) for v in by_seg.values() if math.isfinite(v)]
        uniq = sorted(set(finite_rounded))
        if len(uniq) < 2:
            continue
        varying_cols.append(ccol)
        if len(uniq) <= _MAX_DISCRETE_LEVELS:
            rank = {val: idx for idx, val in enumerate(uniq)}
            cov_bins[ccol] = {
                sid: (rank[round(val, 9)] if math.isfinite(val) else -1)
                for sid, val in by_seg.items()
            }
        else:
            edges = np.unique(np.quantile(np.asarray(finite_rounded, dtype=np.float64), _QUANTILE_PROBS))
            cov_bins[ccol] = {
                sid: (int(np.searchsorted(edges, round(val, 9), side="right")) if math.isfinite(val) else -1)
                for sid, val in by_seg.items()
            }

    factor_sig: dict[int, tuple[int, ...]] = {
        sid: tuple(cov_bins[ccol][sid] for ccol in varying_cols) for sid in seg_ids
    }

    # 3. Order-invariant visible content digest per segment (independent of segment_id and timestamps).
    hash_cols = tuple(dict.fromkeys((*target_cols, *cov_cols)))
    content_hash: dict[int, str] = {}
    for sid in seg_ids:
        sha = hashlib.sha256()
        g_idx = seg_gidx[sid]
        for col in hash_cols:
            sha.update(col.encode("utf-8"))
            sha.update(b":")
            sha.update(_canonical_float_bytes(frame.columns[col][g_idx]))
        content_hash[sid] = sha.hexdigest()

    # 4. Marginal and joint covariate-signature frequencies for stratified round-robin assignment.
    sig_counts: Counter[tuple[int, ...]] = Counter(target_sig[sid] for sid in seg_ids)
    fac_sig_counts: Counter[tuple[int, ...]] = Counter(factor_sig[sid] for sid in seg_ids)
    tgt_counts: dict[int, int] = {
        ti: sum(target_sig[sid][ti] for sid in seg_ids) for ti in range(len(target_cols))
    }
    fac_counts: Counter[tuple[int, int]] = Counter()
    for sid in seg_ids:
        for ci, bval in enumerate(factor_sig[sid]):
            fac_counts[(ci, bval)] += 1

    seg_keys: dict[int, tuple[tuple[tuple[object, ...], float, int], ...]] = {}
    for sid in seg_ids:
        entries: list[tuple[tuple[object, ...], float, int]] = [
            (("sig", target_sig[sid]), 4.0, sig_counts[target_sig[sid]])
        ]
        if varying_cols and fac_sig_counts[factor_sig[sid]] >= 2:
            entries.append((("fac_sig", factor_sig[sid]), 3.5, fac_sig_counts[factor_sig[sid]]))
        for ti, bit in enumerate(target_sig[sid]):
            if bit:
                entries.append((("tgt", ti), 3.0, tgt_counts[ti]))
        for ci, bval in enumerate(factor_sig[sid]):
            entries.append((("fac", ci, bval), 2.0, fac_counts[(ci, bval)]))
        seg_keys[sid] = tuple(entries)

    def _canonical_sort_key(sid: int) -> tuple[object, ...]:
        min_fac = min((fac_counts[(ci, bval)] for ci, bval in enumerate(factor_sig[sid])), default=n_segs)
        return (
            min_fac,
            sig_counts[target_sig[sid]],
            target_sig[sid],
            factor_sig[sid],
            content_hash[sid],
            sid,
        )

    ordered = sorted(seg_ids, key=_canonical_sort_key)
    clamped_share = max(0.5, min(0.8, float(fit_share)))
    n_fit = max(2, min(n_segs - 2, math.floor(n_segs * clamped_share + 0.5)))
    n_pre = n_segs - n_fit
    target_p = float(n_fit) / float(n_segs)

    fit_list: list[int] = []
    pre_list: list[int] = []
    fit_k: Counter[tuple[object, ...]] = Counter()
    pre_k: Counter[tuple[object, ...]] = Counter()

    for sid in ordered:
        keys = seg_keys[sid]
        if len(fit_list) >= n_fit:
            choose_fit = False
        elif len(pre_list) >= n_pre:
            choose_fit = True
        else:
            cost_fit = 0.0
            cost_pre = 0.0
            for key, weight, nk in keys:
                fk = fit_k[key]
                pk = pre_k[key]
                rem = nk - (fk + pk)
                # Preserve non-zero marginal coverage on both folds whenever a level occurs >= 2 times.
                if nk >= 2 and pk == 0 and rem == 1:
                    cost_fit += 100.0 * weight
                if nk >= 2 and fk == 0 and rem == 1:
                    cost_pre += 100.0 * weight
                tot_next = fk + pk + 1
                scale = weight / float(max(nk, 1))
                cost_fit += scale * (((fk + 1) - target_p * tot_next) ** 2)
                cost_pre += scale * (((pk + 1) - (1.0 - target_p) * tot_next) ** 2)
            if abs(cost_fit - cost_pre) <= 1e-12:
                choose_fit = (len(fit_list) / float(n_fit)) <= (len(pre_list) / float(n_pre))
            else:
                choose_fit = cost_fit < cost_pre

        if choose_fit:
            fit_list.append(sid)
            for key, _, _ in keys:
                fit_k[key] += 1
        else:
            pre_list.append(sid)
            for key, _, _ in keys:
                pre_k[key] += 1

    fit_sorted = tuple(sorted(fit_list))
    pre_sorted = tuple(sorted(pre_list))
    fit_slot_mask, fit_origin_mask = _segment_slot_mask(ep_len, in_fit, ep_seg, frozenset(fit_sorted))
    pre_slot_mask, pre_origin_mask = _segment_slot_mask(ep_len, in_fit, ep_seg, frozenset(pre_sorted))
    fit_slot_mask.setflags(write=False)
    fit_origin_mask.setflags(write=False)
    pre_slot_mask.setflags(write=False)
    pre_origin_mask.setflags(write=False)

    return PanelPreSplit(
        episode=episode,
        fit_prefix_segments=fit_sorted,
        pre_segments=pre_sorted,
        fit_prefix_mask=fit_slot_mask,
        pre_mask=pre_slot_mask,
        fit_prefix_origin_mask=fit_origin_mask,
        pre_origin_mask=pre_origin_mask,
        fit_share=float(len(fit_sorted)) / float(n_segs),
    )


__all__ = [
    "DEFAULT_PANEL_PRE_FIT_SHARE",
    "MIN_PANEL_PRE_SEGMENTS",
    "PanelPreSplit",
    "select_panel_pre_split",
]
