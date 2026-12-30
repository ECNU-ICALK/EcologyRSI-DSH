"""Averaged forecasts of a run's episodes: what the spread between independent attempts is worth.

Episodes of one harness version on one task are independent attempts: each agent writes its own program, and
the judge stores its hidden-period forecasts. Averaging them origin by origin shows how much of the episodes'
errors are independent of each other. Only members that forecast every scored origin take part, so the gain
over the members' mean cannot come from filling one member's gaps with the others' forecasts. The scores are
read from the record and never reach the adoption gate, which compares single episodes because a harness is
judged by what one agent does with it. They show which forecaster a run could ship, and tell the evolver
whether the programs of different episodes complement each other.
"""

from __future__ import annotations

import math
import zipfile
from collections.abc import Callable, Collection, Mapping
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from ..episodes.judge import SUBMISSION, average, load_predictions, score_usable
from ..evaluation.harness import Bench, Evaluation
from ..solvers.base import Genome
from .fold import (
    EVAL_SCALE_EPISODE,
    EVAL_SCALE_TEMPLATE,
    SCORED_STATUSES,
    finished_rounds,
    round_episodes,
)
from .pareto import (
    detect_template_task_crashes,
    extract_template_direct_scores,
    prediction_rms_distance,
)
from .records import is_same_run_reuse

EVERY = "all"  # the key of every version's episodes together
MAX_PAIRWISE_VERSIONS = 16  # cap O(V^2) pairwise blend comparisons to O(1) across long runs
MAX_REPLICATE_PAIR_SAMPLE = 6  # cap O(R^2) matched-replicate pair sampling per (version, task)


def _completed_rounds(view: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return completed rounds via ``fold.finished_rounds`` (tolerating synthetic fixtures omitting ``finished``)."""

    raw = [r for r in (view.get("rounds") or ()) if isinstance(r, Mapping)]
    if not raw:
        return []
    normalized = [{**r, "finished": bool(r.get("finished", True))} for r in raw]
    return finished_rounds({"rounds": normalized}, include_gen0=True)


def _pair_key(a: str, b: str) -> str:
    return f"{a}|{b}" if a <= b else f"{b}|{a}"


def multi_task_prediction_rms_distance(
    evals_a: Mapping[str, Evaluation] | None,
    evals_b: Mapping[str, Evaluation] | None,
) -> float | None:
    """Mean normalized ``prediction_rms_distance`` across shared tasks in two task->Evaluation maps."""

    if not evals_a or not evals_b:
        return None
    val = prediction_rms_distance(evals_a, evals_b)
    return float(val) if (val is not None and math.isfinite(val)) else None


def error_correlation(eval_a: Evaluation, eval_b: Evaluation) -> float | None:
    """Weighted mean per-cell Pearson correlation of forecast errors between two aligned evaluations.

    Computing per-cell correlation (weighted by ``stage.weights``) makes the metric invariant to target
    physical units (e.g. temperature vs concentration) while yielding ``1.0`` for identical or positively
    scaled error patterns and dropping when two predictors err on different origins or regimes.
    """

    stage_a, stage_b = eval_a.stage, eval_b.stage
    if (
        stage_a is not stage_b
        and (
            stage_a.name != stage_b.name
            or not np.array_equal(stage_a.time, stage_b.time)
            or [cell.key for cell in stage_a.cells] != [cell.key for cell in stage_b.cells]
        )
    ):
        return None
    err_a = np.asarray(eval_a.predicted, dtype=np.float64) - np.asarray(stage_a.observed, dtype=np.float64)
    err_b = np.asarray(eval_b.predicted, dtype=np.float64) - np.asarray(stage_a.observed, dtype=np.float64)
    if err_a.ndim != 2 or err_a.shape != err_b.shape:
        return None
    weights = np.asarray(stage_a.weights, dtype=np.float64)
    if weights.size != err_a.shape[0]:
        weights = np.ones(err_a.shape[0], dtype=np.float64)

    weighted_sum = 0.0
    weight_total = 0.0
    for idx in range(err_a.shape[0]):
        w = float(weights[idx]) if idx < weights.size and math.isfinite(float(weights[idx])) else 1.0
        if w <= 0.0:
            continue
        va = err_a[idx]
        vb = err_b[idx]
        ok = np.isfinite(va) & np.isfinite(vb)
        if int(ok.sum()) < 4:
            continue
        xa = va[ok]
        xb = vb[ok]
        ma = xa - float(np.mean(xa))
        mb = xb - float(np.mean(xb))
        na = float(np.dot(ma, ma))
        nb = float(np.dot(mb, mb))
        if na <= 1e-18 and nb <= 1e-18:
            if np.allclose(xa, xb, atol=1e-12, rtol=1e-9):
                weighted_sum += w * 1.0
                weight_total += w
            continue
        if na <= 1e-18 or nb <= 1e-18:
            continue
        corr = float(np.dot(ma, mb) / math.sqrt(na * nb))
        if math.isfinite(corr):
            corr = max(-1.0, min(1.0, corr))
            weighted_sum += w * corr
            weight_total += w
    if weight_total <= 0.0:
        return None
    return weighted_sum / weight_total


def multi_task_error_correlation(
    evals_a: Mapping[str, Evaluation] | None,
    evals_b: Mapping[str, Evaluation] | None,
) -> float | None:
    """Mean ``error_correlation`` across every shared task in two task->Evaluation maps."""

    if not evals_a or not evals_b:
        return None
    corrs: list[float] = []
    for task_id in sorted(set(evals_a) & set(evals_b)):
        ev_a = evals_a.get(task_id)
        ev_b = evals_b.get(task_id)
        if ev_a is None or ev_b is None:
            continue
        val = error_correlation(ev_a, ev_b)
        if val is not None and math.isfinite(val):
            corrs.append(val)
    return float(sum(corrs) / len(corrs)) if corrs else None


def convex_blend_evaluation(
    eval_a: Evaluation,
    eval_b: Evaluation,
    weight_b: float,
    *,
    label: str = "blend",
) -> Evaluation:
    """Pointwise convex blend ``(1 - weight_b) * eval_a + weight_b * eval_b`` on aligned origins.

    Origins missing from either member stay NaN so blending never gains coverage artificially.
    """

    w = float(weight_b)
    if not (0.0 <= w <= 1.0):
        raise ValueError(f"weight_b must lie in [0, 1], got {weight_b}")
    data = eval_a.stage
    if (
        eval_b.stage is not data
        and (
            eval_b.stage.name != data.name
            or not np.array_equal(eval_b.stage.time, data.time)
            or [cell.key for cell in eval_b.stage.cells] != [cell.key for cell in data.cells]
        )
    ):
        raise ValueError("only evaluations of the same stage, origins and cells can be blended")
    pa = np.asarray(eval_a.predicted, dtype=np.float64)
    pb = np.asarray(eval_b.predicted, dtype=np.float64)
    both = np.isfinite(pa) & np.isfinite(pb)
    blended = np.where(both, (1.0 - w) * pa + w * pb, np.nan)
    return Evaluation(
        Genome(SUBMISSION, {"label": label, "weight_b": round(w, 4)}),
        data,
        blended,
        np.zeros(len(data.cells), dtype=np.int64),
    )


def _load_cached_prediction(
    entry: Mapping[str, Any],
    bench: Callable[[str], Bench],
    loaded: dict[str, Evaluation | None],
    *,
    failures: list[str] | None,
    reported_failures: set[str],
) -> Evaluation | None:
    """Load one episode's stored ``.npz`` predictions at most once per shared ``loaded`` cache."""

    path = str(entry.get("predictions") or "")
    if not path:
        return None
    if path not in loaded:
        try:
            loaded[path] = load_predictions(
                Path(path), bench(str(entry["task"])), expect=entry.get("predictions_digest")
            )
        except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile) as error:
            loaded[path] = None
            if failures is not None:
                reported_failures.add(path)
                failures.append(f"{path}: {type(error).__name__}: {error}")
    elif loaded[path] is None and failures is not None and path not in reported_failures:
        reported_failures.add(path)
        failures.append(f"{path}: cached load failure")
    return loaded[path]


def ensemble_scores(
    view: dict[str, Any],
    bench: Callable[[str], Bench],
    *,
    failures: list[str] | None = None,
    include_fast_track: bool = False,
    cache: dict[str, Evaluation | None] | None = None,
    scale: str | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """``{harness digest or "all": {task: {"n", "score", "mean", "left_out"}}}`` for a folded evolution run.

    ``n`` members forecast every origin; ``score`` is their averaged forecasts' objective and ``mean`` the mean
    of their own; ``left_out`` counts the group's episodes with missing forecasts. Only groups of at least two
    complete members, and "all" only where a task has episodes of several versions. Members whose stored
    forecasts cannot be read (moved, changed, judged on other data) are skipped and named in ``failures``.

    Deterministic ``template_direct`` (``fast_track``) evaluations and stochastic ``agent_episode`` evaluations
    are NEVER averaged together in ``"all"``: they are strictly partitioned by ``eval_scale`` (and surfaced in
    ``by_scale`` when both exist). Pass ``scale="template_direct"`` or ``scale="agent_episode"`` to restrict
    ``"all"`` to one evaluation scale. Pass a shared ``cache`` dict (keyed by prediction file path) to reuse
    loaded evaluations across ``version_diversity`` and ``ensemble_scores``.
    """

    ep_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    ep_every: dict[str, list[dict[str, Any]]] = {}
    fast_latest: dict[tuple[str, str], dict[str, Any]] = {}
    seen_eps: set[str] = set()
    for round_ in _completed_rounds(view):
        entries: list[dict[str, Any]] = []
        if include_fast_track:
            for stage in round_.get("relay_stages") or ():
                entries.extend(stage.get("episodes") or ())
        entries.extend(round_.get("episodes") or ())
        for entry in entries:
            if is_same_run_reuse(entry):
                continue
            if not (
                entry.get("status") in SCORED_STATUSES
                and entry.get("predictions")
                and score_usable(entry.get("score_status"), entry.get("score_rejudged"))
            ):
                continue
            if entry.get("fast_track"):
                if include_fast_track and entry.get("harness") and entry.get("task"):
                    fast_latest[(str(entry["harness"]), str(entry["task"]))] = entry
                continue
            ep_id = str(entry.get("episode") or "")
            if ep_id and ep_id in seen_eps:
                continue
            if ep_id:
                seen_eps.add(ep_id)
            h_dig = str(entry["harness"])
            tid = str(entry["task"])
            ep_groups.setdefault((h_dig, tid), []).append(entry)
            ep_every.setdefault(tid, []).append(entry)

    tpl_every: dict[str, list[dict[str, Any]]] = {}
    if include_fast_track:
        for (_harness, tid), entry in sorted(fast_latest.items()):
            tpl_every.setdefault(tid, []).append(entry)

    loaded: dict[str, Evaluation | None] = cache if cache is not None else {}
    reported_failures: set[str] = set()

    def member(entry: dict[str, Any]) -> Evaluation | None:
        return _load_cached_prediction(
            entry, bench, loaded, failures=failures, reported_failures=reported_failures
        )

    def _score_group(
        entries: list[dict[str, Any]],
        *,
        require_multi_harness: bool,
        eval_scale: str,
    ) -> dict[str, Any] | None:
        if require_multi_harness and len({str(e["harness"]) for e in entries}) < 2:
            return None
        loaded_pairs: list[tuple[str, Evaluation]] = []
        for entry in entries:
            ev = member(entry)
            if ev is not None:
                loaded_pairs.append((str(entry["harness"]), ev))
        complete_pairs = [(h, ev) for h, ev in loaded_pairs if np.isfinite(ev.predicted).all()]
        if len(complete_pairs) < 2:
            return None
        if require_multi_harness and len({h for h, _ in complete_pairs}) < 2:
            return None
        complete = [ev for _, ev in complete_pairs]
        return {
            "n": len(complete),
            "score": average(complete).score(),
            "mean": float(np.mean([item.score() for item in complete])),
            "left_out": len(loaded_pairs) - len(complete),
            "eval_scale": eval_scale,
            "versions": len({h for h, _ in complete_pairs}),
        }

    found: dict[str, dict[str, dict[str, Any]]] = {}
    if scale != EVAL_SCALE_TEMPLATE:
        for (h_dig, tid), entries in ep_groups.items():
            res = _score_group(entries, require_multi_harness=False, eval_scale=EVAL_SCALE_EPISODE)
            if res is not None:
                found.setdefault(h_dig, {})[tid] = {
                    "n": res["n"],
                    "score": res["score"],
                    "mean": res["mean"],
                    "left_out": res["left_out"],
                    "eval_scale": EVAL_SCALE_EPISODE,
                }

    all_every_tasks = sorted(set(ep_every) | set(tpl_every))
    for tid in all_every_tasks:
        ep_res = (
            _score_group(ep_every[tid], require_multi_harness=True, eval_scale=EVAL_SCALE_EPISODE)
            if tid in ep_every and scale != EVAL_SCALE_TEMPLATE
            else None
        )
        tpl_res = (
            _score_group(tpl_every[tid], require_multi_harness=True, eval_scale=EVAL_SCALE_TEMPLATE)
            if include_fast_track and tid in tpl_every and scale != EVAL_SCALE_EPISODE
            else None
        )
        if ep_res is None and tpl_res is None:
            continue
        by_sc: dict[str, dict[str, Any]] = {}
        if ep_res is not None:
            by_sc[EVAL_SCALE_EPISODE] = {
                "n": ep_res["n"],
                "score": ep_res["score"],
                "mean": ep_res["mean"],
                "left_out": ep_res["left_out"],
            }
        if tpl_res is not None:
            by_sc[EVAL_SCALE_TEMPLATE] = {
                "n": tpl_res["n"],
                "score": tpl_res["score"],
                "mean": tpl_res["mean"],
                "left_out": tpl_res["left_out"],
            }
        if scale == EVAL_SCALE_TEMPLATE:
            chosen = tpl_res
        elif scale == EVAL_SCALE_EPISODE:
            chosen = ep_res
        elif ep_res is not None and tpl_res is not None:
            chosen = tpl_res if int(tpl_res["versions"]) > int(ep_res["versions"]) else ep_res
        else:
            chosen = ep_res if ep_res is not None else tpl_res
        assert chosen is not None
        found.setdefault(EVERY, {})[tid] = {
            "n": chosen["n"],
            "score": chosen["score"],
            "mean": chosen["mean"],
            "left_out": chosen["left_out"],
            "eval_scale": chosen["eval_scale"],
            "by_scale": by_sc,
        }
    return found


def version_diversity(
    view: Mapping[str, Any],
    bench: Callable[[str], Bench],
    *,
    incumbent: str | None = None,
    digests: Mapping[str, str] | None = None,
    failures: list[str] | None = None,
    cache: dict[str, Evaluation | None] | None = None,
    incumbent_score: float | None = None,
    incumbent_template_score: float | None = None,
    ancestor_digests: Collection[str] | None = None,
    tried_pairs: Collection[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Cross-version error correlation and equal-weight blend diagnostics across episodes AND fast-track runs.

    Returns a dict with:
    - ``err_corr_vs_incumbent``: ``{harness_digest: float}``
    - ``pairwise``: complementary pair dicts ranked by task coverage and same-scale ``excess_over_incumbent``
      (``template_direct`` pairs compare against the incumbent's template-direct baseline; ``episode`` pairs
      compare against the incumbent's agent-episode score, recording ``incumbent_ref_score`` on each row)
    - ``compared_count``: count of non-incumbent versions with measured error correlation vs incumbent
    - ``min_err_corr`` / ``max_err_corr``: extrema of ``err_corr_vs_incumbent``
    - ``all_collapsed_985`` / ``all_collapsed_990``: True when >=2 compared candidates all exceed 0.985 / 0.990
    - ``recent_compared_count`` / ``recent_min_err_corr`` / ``recent_collapsed_985`` / ``recent_collapsed_990``:
      collapse metrics restricted to trailing finished rounds compared against the current ``incumbent``
      (preventing an early weak outlier from masking recent basin collapse).

    Pass ``incumbent_template_score`` to supply an explicit template-direct incumbent baseline (otherwise
    auto-derived from the incumbent's loaded template-direct evaluations or ``template_attribution`` records),
    and an optional ``cache`` dict (keyed by prediction file path) to share loaded ``.npz`` evaluations with
    ``ensemble_scores``.
    """

    inc_digest = str(incumbent or view.get("incumbent") or "")
    seed_digest = str((view.get("seed") or {}).get("digest") or "")
    ancestor_incumbents: set[str] = {d for d in (inc_digest, seed_digest) if d}
    past_incumbents: set[str] = {d for d in (seed_digest,) if d}
    for ad in view.get("adoptions") or ():
        if isinstance(ad, Mapping) and ad.get("digest"):
            past_incumbents.add(str(ad["digest"]))
    for anc in ancestor_digests or ():
        if anc and str(anc).strip():
            past_incumbents.add(str(anc).strip())
    tried_set: set[frozenset[str]] = set()
    for pair in tried_pairs or ():
        if isinstance(pair, (tuple, list)) and len(pair) == 2:
            px, py = str(pair[0] or "").strip(), str(pair[1] or "").strip()
            if px and py and px != py:
                tried_set.add(frozenset((px, py)))
    wanted: set[str] | None = None
    if digests is not None:
        wanted = {str(d) for d in digests.values() if d}
        if inc_digest:
            wanted.add(inc_digest)

    # Collect usable entries per (harness, task), strictly partitioned by evaluation scale:
    # - ``agent_by_ht_gen`` holds stochastic agent-episode evaluations (``EVAL_SCALE_EPISODE``).
    # - ``tpl_by_ht_gen`` holds deterministic template-direct evaluations (``EVAL_SCALE_TEMPLATE``).
    # The two scales are NEVER overlaid or averaged together.
    agent_by_ht_gen: dict[tuple[str, str], tuple[int, list[dict[str, Any]]]] = {}
    tpl_by_ht_gen: dict[tuple[str, str], tuple[int, list[dict[str, Any]]]] = {}
    candidate_digests: set[str] = set()
    historical_pairs: set[tuple[str, str]] = set()
    has_role_meta = False
    round_records: list[tuple[int, int, str, set[str], set[str], set[str], set[str]]] = []
    for round_idx, round_ in enumerate(_completed_rounds(view)):
        gen = int(round_.get("generation") or 0)
        r_inc = str(round_.get("incumbent") or "")
        if r_inc:
            ancestor_incumbents.add(r_inc)
        r_final_cands: set[str] = set()
        r_cands: set[str] = set()
        r_adopted: set[str] = set()
        cand_parents: set[str] = set()
        if round_.get("outcome") == "adopted" and round_.get("incumbent_after"):
            r_adopted.add(str(round_["incumbent_after"]))
        for cand in round_.get("candidates") or ():
            if isinstance(cand, Mapping):
                has_role_meta = True
                c_par = str(cand.get("parent") or "")
                if c_par:
                    cand_parents.add(c_par)
                if cand.get("digest"):
                    c_dig = str(cand["digest"])
                    candidate_digests.add(c_dig)
                    r_final_cands.add(c_dig)
                    r_cands.add(c_dig)
                    ref_inc = c_par or r_inc
                    if ref_inc and ref_inc != c_dig:
                        historical_pairs.add((min(ref_inc, c_dig), max(ref_inc, c_dig)))
                    base_obj = cand.get("base") if isinstance(cand.get("base"), Mapping) else {}
                    base_dig = str(base_obj.get("digest") or "")
                    if base_dig and base_dig != c_dig:
                        historical_pairs.add((min(base_dig, c_dig), max(base_dig, c_dig)))
                    if cand.get("status") == "adopted" or (
                        bool(round_.get("finished"))
                        and bool(cand.get("name"))
                        and round_.get("adopted") == cand.get("name")
                    ):
                        r_adopted.add(c_dig)
        if not r_inc and len(cand_parents) == 1:
            r_inc = next(iter(cand_parents))
        if r_inc:
            past_incumbents.add(r_inc)
        if round_.get("incumbent_after"):
            past_incumbents.add(str(round_["incumbent_after"]))
        past_incumbents |= r_adopted
        for st in round_.get("relay_stages") or ():
            for cand in st.get("candidates") or ():
                if isinstance(cand, Mapping) and not cand.get("carried_leader"):
                    has_role_meta = True
                    if cand.get("digest"):
                        c_dig = str(cand["digest"])
                        candidate_digests.add(c_dig)
                        r_cands.add(c_dig)
                        ref_inc = str(cand.get("parent") or r_inc)
                        if ref_inc and ref_inc != c_dig:
                            historical_pairs.add((min(ref_inc, c_dig), max(ref_inc, c_dig)))
                        base_obj = cand.get("base") if isinstance(cand.get("base"), Mapping) else {}
                        base_dig = str(base_obj.get("digest") or "")
                        if base_dig and base_dig != c_dig:
                            historical_pairs.add((min(base_dig, c_dig), max(base_dig, c_dig)))
        all_entries = round_episodes(round_)
        per_ht_agent: dict[tuple[str, str], list[dict[str, Any]]] = {}
        per_ht_tpl: dict[tuple[str, str], list[dict[str, Any]]] = {}
        r_ep_digs: set[str] = set()
        for entry in all_entries:
            h_dig = str(entry.get("harness") or "")
            task_id = str(entry.get("task") or "")
            if not h_dig or not task_id:
                continue
            role = entry.get("role")
            if role:
                has_role_meta = True
                if role == "candidate":
                    candidate_digests.add(h_dig)
                    r_cands.add(h_dig)
            if wanted is not None and h_dig not in wanted:
                continue
            if (
                entry.get("status") in SCORED_STATUSES
                and entry.get("predictions")
                and score_usable(entry.get("score_status"), entry.get("score_rejudged"))
            ):
                r_ep_digs.add(h_dig)
                if entry.get("fast_track"):
                    per_ht_tpl.setdefault((h_dig, task_id), []).append(entry)
                else:
                    per_ht_agent.setdefault((h_dig, task_id), []).append(entry)
                    if entry.get("scored_start"):
                        per_ht_tpl.setdefault((h_dig, task_id), []).append(entry)
        # Also ingest any stored template-direct predictions attached to template_attribution arms
        attr_pools = [round_.get("template_attribution")] + [
            st.get("template_attribution")
            for st in (round_.get("relay_stages") or ())
            if isinstance(st, Mapping)
        ]
        for tattr in attr_pools:
            if not isinstance(tattr, Mapping):
                continue
            for arm in (tattr.get("arms") or {}).values():
                if not isinstance(arm, Mapping):
                    continue
                h_dig = str(arm.get("harness") or "")
                if not h_dig or (wanted is not None and h_dig not in wanted):
                    continue
                for tid, row in (arm.get("tasks") or {}).items():
                    if not isinstance(row, Mapping):
                        continue
                    tpl = row.get("template") if isinstance(row.get("template"), Mapping) else {}
                    pred_path = str(tpl.get("predictions") or "")
                    if tpl.get("status") == "ok" and pred_path:
                        syn_entry = {
                            "harness": h_dig,
                            "task": str(tid),
                            "predictions": pred_path,
                            "predictions_digest": tpl.get("predictions_digest"),
                            "fast_track": True,
                            "status": "finished",
                            "score_status": "ok",
                        }
                        per_ht_tpl.setdefault((h_dig, str(tid)), []).append(syn_entry)
        for key, items in per_ht_agent.items():
            prev = agent_by_ht_gen.get(key)
            if prev is None or gen >= prev[0]:
                agent_by_ht_gen[key] = (gen, items)
        for key, items in per_ht_tpl.items():
            prev = tpl_by_ht_gen.get(key)
            if prev is None or gen >= prev[0]:
                tpl_by_ht_gen[key] = (gen, items)
        if r_inc:
            for d_ep in r_ep_digs:
                if d_ep != r_inc:
                    historical_pairs.add((min(r_inc, d_ep), max(r_inc, d_ep)))
        round_records.append((gen, round_idx, r_inc, r_adopted, r_final_cands, r_cands, r_ep_digs))

    loaded: dict[str, Evaluation | None] = cache if cache is not None else {}
    reported_failures: set[str] = set()

    def _load(entry: Mapping[str, Any]) -> Evaluation | None:
        return _load_cached_prediction(
            entry, bench, loaded, failures=failures, reported_failures=reported_failures
        )

    agent_ep_evals: dict[str, dict[str, list[Evaluation]]] = {}
    agent_rep_evals: dict[str, dict[str, Evaluation]] = {}
    for (h_dig, task_id), (_gen, entries) in agent_by_ht_gen.items():
        evs = [ev for ev in (_load(e) for e in entries) if ev is not None and np.isfinite(ev.predicted).all()]
        if not evs:
            continue
        agent_ep_evals.setdefault(h_dig, {})[task_id] = evs
        agent_rep_evals.setdefault(h_dig, {})[task_id] = (
            evs[0] if len(evs) == 1 else average(evs, label=f"{h_dig[:12]}:ep")
        )

    tpl_rep_evals: dict[str, dict[str, Evaluation]] = {}
    for (h_dig, task_id), (_gen, entries) in tpl_by_ht_gen.items():
        evs = [ev for ev in (_load(e) for e in entries) if ev is not None and np.isfinite(ev.predicted).all()]
        if not evs:
            continue
        tpl_rep_evals.setdefault(h_dig, {})[task_id] = (
            evs[0] if len(evs) == 1 else average(evs, label=f"{h_dig[:12]}:tpl")
        )

    # Detect severe per-task template crashes (< -0.03 vs incumbent or prior best) to disqualify crashed
    # versions from crossover parent / 50-50 blend recommendations.
    tpl_score_map = extract_template_direct_scores(view)
    for h_dig, tmap in tpl_rep_evals.items():
        dest = tpl_score_map.setdefault(h_dig, {})
        for tid, ev in tmap.items():
            if tid not in dest:
                sc = ev.score()
                if math.isfinite(sc):
                    dest[tid] = float(sc)
    tpl_crashed = detect_template_task_crashes(view, tpl_scores=tpl_score_map)

    # Scale-pure error correlation & normalized prediction RMS distance vs incumbent
    # (never compare template-direct predictions against agent-episode predictions).
    err_corr_vs_inc: dict[str, float] = {}
    pred_rms_dist_vs_inc: dict[str, float] = {}
    err_corr_by_scale: dict[str, dict[str, float]] = {
        EVAL_SCALE_TEMPLATE: {},
        EVAL_SCALE_EPISODE: {},
    }
    rms_dist_by_scale: dict[str, dict[str, float]] = {
        EVAL_SCALE_TEMPLATE: {},
        EVAL_SCALE_EPISODE: {},
    }
    inc_agent_map = agent_rep_evals.get(inc_digest) or {}
    inc_tpl_map = tpl_rep_evals.get(inc_digest) or {}
    if inc_agent_map or inc_tpl_map:
        for h_dig in set(agent_rep_evals) | set(tpl_rep_evals):
            if h_dig == inc_digest:
                continue
            ep_tmap = agent_rep_evals.get(h_dig) or {}
            tpl_tmap = tpl_rep_evals.get(h_dig) or {}
            ep_shared = set(ep_tmap) & set(inc_agent_map)
            tpl_shared = set(tpl_tmap) & set(inc_tpl_map)
            tpl_corr = multi_task_error_correlation(tpl_tmap, inc_tpl_map) if tpl_shared else None
            ep_corr = multi_task_error_correlation(ep_tmap, inc_agent_map) if ep_shared else None
            tpl_rms = multi_task_prediction_rms_distance(tpl_tmap, inc_tpl_map) if tpl_shared else None
            ep_rms = multi_task_prediction_rms_distance(ep_tmap, inc_agent_map) if ep_shared else None
            if tpl_corr is not None and math.isfinite(tpl_corr):
                err_corr_by_scale[EVAL_SCALE_TEMPLATE][h_dig] = round(tpl_corr, 4)
            if ep_corr is not None and math.isfinite(ep_corr):
                err_corr_by_scale[EVAL_SCALE_EPISODE][h_dig] = round(ep_corr, 4)
            if tpl_rms is not None and math.isfinite(tpl_rms):
                rms_dist_by_scale[EVAL_SCALE_TEMPLATE][h_dig] = round(tpl_rms, 4)
            if ep_rms is not None and math.isfinite(ep_rms):
                rms_dist_by_scale[EVAL_SCALE_EPISODE][h_dig] = round(ep_rms, 4)
            use_tpl = bool(tpl_shared) and len(tpl_shared) >= len(ep_shared)
            corr = tpl_corr if use_tpl else ep_corr
            rms = tpl_rms if use_tpl else ep_rms
            if corr is not None and math.isfinite(corr):
                err_corr_vs_inc[h_dig] = round(corr, 4)
            if rms is not None and math.isfinite(rms):
                pred_rms_dist_vs_inc[h_dig] = round(rms, 4)

    # Preserve same-scale historical pairwise error correlations for superseded incumbents & non-incumbent
    # base parents so historical INEFFECTIVE_NOOP verdicts never retroactively flip to INCONCLUSIVE_NOISE.
    historical_err_corr: dict[str, float] = {}
    for da, db in sorted(historical_pairs):
        tpl_a, tpl_b = tpl_rep_evals.get(da) or {}, tpl_rep_evals.get(db) or {}
        ep_a, ep_b = agent_rep_evals.get(da) or {}, agent_rep_evals.get(db) or {}
        tpl_sh = set(tpl_a) & set(tpl_b)
        ep_sh = set(ep_a) & set(ep_b)
        if not tpl_sh and not ep_sh:
            continue
        use_tpl_h = bool(tpl_sh) and len(tpl_sh) >= len(ep_sh)
        h_corr = (
            multi_task_error_correlation(tpl_a, tpl_b)
            if use_tpl_h
            else multi_task_error_correlation(ep_a, ep_b)
        )
        if h_corr is not None and math.isfinite(h_corr):
            historical_err_corr[_pair_key(da, db)] = round(h_corr, 4)

    # Pairwise error correlation & equal-weight 50/50 blend score across bounded non-superseded versions.
    # Exclude seed and every superseded prior incumbent (all past incumbents except current inc_digest)
    # so stale ancestor pairings never crowd out current-generation crossover candidates, while keeping
    # err_corr_vs_incumbent and historical_err_corr intact for diversity/collapse/attribution tracking.
    superseded_ancestors: set[str] = {d for d in past_incumbents if d and d != inc_digest}
    all_version_ids = sorted(
        d for d in (set(agent_rep_evals) | set(tpl_rep_evals))
        if d not in superseded_ancestors
    )
    if len(all_version_ids) <= MAX_PAIRWISE_VERSIONS:
        version_ids = all_version_ids
    else:
        priority_ids: list[str] = []
        seen_p: set[str] = set()

        def _add_p(dig: str) -> None:
            if dig and dig in all_version_ids and dig not in seen_p:
                seen_p.add(dig)
                priority_ids.append(dig)

        _add_p(inc_digest)
        for item in view.get("frontier") or ():
            if isinstance(item, Mapping):
                _add_p(str(item.get("digest") or ""))
        for _gen, _idx, _r_inc, _r_ad, r_final_cands, r_cands, _r_eps in sorted(
            round_records, key=lambda item: (item[0], item[1]), reverse=True
        )[:2]:
            for dig in sorted(r_final_cands or r_cands):
                _add_p(dig)
        # Fill remaining slots up to MAX_PAIRWISE_VERSIONS by highest mean task score
        scored_rest: list[tuple[float, str]] = []
        for dig in all_version_ids:
            if dig in seen_p:
                continue
            eval_map = tpl_rep_evals.get(dig) or agent_rep_evals.get(dig) or {}
            vals = [s for ev in eval_map.values() if math.isfinite(s := ev.score())]
            mean_s = (sum(vals) / len(vals)) if vals else float("-inf")
            scored_rest.append((mean_s, dig))
        scored_rest.sort(key=lambda item: (-item[0], item[1]))
        for _, dig in scored_rest:
            if len(priority_ids) >= MAX_PAIRWISE_VERSIONS:
                break
            priority_ids.append(dig)
        version_ids = sorted(priority_ids[:MAX_PAIRWISE_VERSIONS])

    def _pair_blend_stats(
        ma: Mapping[str, Evaluation],
        mb: Mapping[str, Evaluation],
        *,
        reps_a: Mapping[str, list[Evaluation]] | None = None,
        reps_b: Mapping[str, list[Evaluation]] | None = None,
    ) -> tuple[dict[str, Any], list[str]] | None:
        shared = sorted(set(ma) & set(mb))
        if not shared:
            return None
        corrs: list[float] = []
        sa_list: list[float] = []
        sb_list: list[float] = []
        blend_list: list[float] = []
        used_tasks: list[str] = []
        matched_k = 1
        for tid in shared:
            eva, evb = ma[tid], mb[tid]
            c_val = error_correlation(eva, evb)
            if c_val is not None and math.isfinite(c_val):
                corrs.append(c_val)
            ra_list = (reps_a.get(tid) if reps_a else None) or [eva]
            rb_list = (reps_b.get(tid) if reps_b else None) or [evb]
            # Matched-replicate Jensen-free comparison: whenever stochastic agent episodes have
            # multi-replicate lists (len >= 2), evaluate all 2-episode cross-version blends (1 of A + 1 of B)
            # against 2-episode within-version replicate means (2 of A, 2 of B) instead of blending 2R
            # episodes and comparing against R-episode or 1-episode baselines.
            if reps_a is not None and reps_b is not None and (len(ra_list) >= 2 or len(rb_list) >= 2):
                matched_k = 2
                ra_sub = ra_list[:MAX_REPLICATE_PAIR_SAMPLE]
                rb_sub = rb_list[:MAX_REPLICATE_PAIR_SAMPLE]
                cross_scores: list[float] = []
                for e_a in ra_sub:
                    for e_b in rb_sub:
                        try:
                            sc_bl = average([e_a, e_b], label="pair").score()
                        except ValueError:
                            continue
                        if math.isfinite(sc_bl):
                            cross_scores.append(float(sc_bl))
                if not cross_scores:
                    continue
                if len(ra_sub) >= 2:
                    sa_vals = [
                        float(s)
                        for p_a, q_a in combinations(ra_sub, 2)
                        if math.isfinite(s := average([p_a, q_a], label="self_a").score())
                    ]
                    sa = float(sum(sa_vals) / len(sa_vals)) if sa_vals else float("nan")
                else:
                    sa = float(ra_sub[0].score())
                if len(rb_sub) >= 2:
                    sb_vals = [
                        float(s)
                        for p_b, q_b in combinations(rb_sub, 2)
                        if math.isfinite(s := average([p_b, q_b], label="self_b").score())
                    ]
                    sb = float(sum(sb_vals) / len(sb_vals)) if sb_vals else float("nan")
                else:
                    sb = float(rb_sub[0].score())
                s_bl = float(sum(cross_scores) / len(cross_scores))
            else:
                try:
                    blended = average([eva, evb], label="pair")
                except ValueError:
                    continue
                sa, sb, s_bl = float(eva.score()), float(evb.score()), float(blended.score())
            if all(math.isfinite(v) for v in (sa, sb, s_bl)):
                sa_list.append(sa)
                sb_list.append(sb)
                blend_list.append(s_bl)
                used_tasks.append(tid)
        if not blend_list:
            return None
        mean_a = float(sum(sa_list) / len(sa_list))
        mean_b = float(sum(sb_list) / len(sb_list))
        mean_blend = float(sum(blend_list) / len(blend_list))
        mean_corr = float(sum(corrs) / len(corrs)) if corrs else None
        out_stats: dict[str, Any] = {
            "tasks": len(blend_list),
            "err_corr": round(mean_corr, 4) if mean_corr is not None else None,
            "score_a": round(mean_a, 4),
            "score_b": round(mean_b, 4),
            "blend_score": round(mean_blend, 4),
            "blend_gain": round(mean_blend - max(mean_a, mean_b), 4),
            "mean_gain": round(mean_blend - 0.5 * (mean_a + mean_b), 4),
        }
        if matched_k > 1:
            out_stats["matched_replicates"] = matched_k
        return out_stats, used_tasks

    # Maintain separate same-scale incumbent baselines:
    # - agent/episode scale (``eff_inc_score`` / ``inc_agent_task_scores`` / ``inc_agent_pair_scores``)
    #   for ``eval_basis == "episode"`` (comparing R-replicate ensembles strictly against same-R incumbent means)
    # - template-direct scale (``eff_inc_tpl_score`` / ``inc_tpl_task_scores``) for ``eval_basis == "template_direct"``
    # so template-direct pairs are never penalized by subtracting an inflated multi-agent episode score, and
    # multi-replicate episode blends are never inflated by subtracting a 1-replicate incumbent mean.
    explicit_inc_score: float | None = (
        float(incumbent_score) if (incumbent_score is not None and math.isfinite(incumbent_score)) else None
    )
    inc_agent_task_scores: dict[str, float] = {}
    inc_agent_pair_scores: dict[str, float] = {}
    inc_agent_raw = agent_ep_evals.get(inc_digest) or {}
    for tid, ev in inc_agent_map.items():
        sc = ev.score()
        if math.isfinite(sc):
            inc_agent_task_scores[tid] = float(sc)
        raw_evs = inc_agent_raw.get(tid) or []
        if len(raw_evs) >= 2:
            sub = raw_evs[:MAX_REPLICATE_PAIR_SAMPLE]
            p_vals = [
                float(s)
                for p_i, q_i in combinations(sub, 2)
                if math.isfinite(s := average([p_i, q_i], label="inc_pair").score())
            ]
            if p_vals:
                inc_agent_pair_scores[tid] = float(sum(p_vals) / len(p_vals))

    eff_inc_score: float | None = None
    if explicit_inc_score is not None:
        eff_inc_score = explicit_inc_score
    elif inc_agent_task_scores:
        eff_inc_score = float(sum(inc_agent_task_scores.values()) / len(inc_agent_task_scores))

    explicit_inc_tpl: float | None = (
        float(incumbent_template_score)
        if (incumbent_template_score is not None and math.isfinite(incumbent_template_score))
        else None
    )
    inc_tpl_task_scores: dict[str, float] = {}
    for tid, sc in (tpl_score_map.get(inc_digest) or {}).items():
        if math.isfinite(sc):
            inc_tpl_task_scores[tid] = float(sc)
    for tid, ev in inc_tpl_map.items():
        sc = ev.score()
        if math.isfinite(sc):
            inc_tpl_task_scores[tid] = float(sc)

    eff_inc_tpl_score: float | None = None
    if explicit_inc_tpl is not None:
        eff_inc_tpl_score = explicit_inc_tpl
    elif inc_tpl_task_scores:
        eff_inc_tpl_score = float(sum(inc_tpl_task_scores.values()) / len(inc_tpl_task_scores))

    def _inc_tpl_baseline(tasks_used: list[str]) -> float | None:
        common = [inc_tpl_task_scores[t] for t in tasks_used if t in inc_tpl_task_scores]
        has_full_match = bool(tasks_used) and len(common) == len(tasks_used)
        if explicit_inc_tpl is None:
            if has_full_match:
                return float(sum(common) / len(common))
            return eff_inc_tpl_score
        if has_full_match and len(tasks_used) < len(inc_tpl_task_scores):
            return float(sum(common) / len(common))
        return explicit_inc_tpl

    def _inc_ep_baseline(tasks_used: list[str], *, matched_k: int = 1) -> float | None:
        if matched_k >= 2 and tasks_used:
            common_pair = [inc_agent_pair_scores[t] for t in tasks_used if t in inc_agent_pair_scores]
            if len(common_pair) == len(tasks_used):
                return float(sum(common_pair) / len(common_pair))
        common = [inc_agent_task_scores[t] for t in tasks_used if t in inc_agent_task_scores]
        has_full_match = bool(tasks_used) and len(common) == len(tasks_used)
        if explicit_inc_score is None:
            if has_full_match:
                return float(sum(common) / len(common))
            return eff_inc_score
        if has_full_match and len(tasks_used) < len(inc_agent_task_scores):
            return float(sum(common) / len(common))
        return explicit_inc_score

    pairwise: list[dict[str, Any]] = []
    template_direct_pairwise: list[dict[str, Any]] = []
    episode_pairwise: list[dict[str, Any]] = []
    disqualified_pairwise: list[dict[str, Any]] = []
    for i in range(len(version_ids)):
        for j in range(i + 1, len(version_ids)):
            da, db = version_ids[i], version_ids[j]
            if frozenset((da, db)) in tried_set:
                continue
            # Always keep each pair on a consistent evaluation basis: pure template-direct x template-direct
            # or pure agent-episode x agent-episode, never mixing fixed template replay of A with multi-agent
            # rewritten episodes of B when one version is missing a template prediction on a task.
            tpl_res = _pair_blend_stats(tpl_rep_evals.get(da, {}), tpl_rep_evals.get(db, {}))
            ep_res = _pair_blend_stats(
                agent_rep_evals.get(da, {}),
                agent_rep_evals.get(db, {}),
                reps_a=agent_ep_evals.get(da, {}),
                reps_b=agent_ep_evals.get(db, {}),
            )
            if tpl_res is None and ep_res is None:
                continue
            tpl_stats, tpl_tasks = tpl_res if tpl_res is not None else (None, [])
            ep_stats, ep_tasks = ep_res if ep_res is not None else (None, [])
            use_tpl_pair = tpl_stats is not None and (
                ep_stats is None or int(tpl_stats["tasks"]) >= int(ep_stats["tasks"])
            )
            if use_tpl_pair:
                assert tpl_stats is not None
                pair_ref = _inc_tpl_baseline(tpl_tasks)
                row: dict[str, Any] = {
                    "a_digest": da,
                    "b_digest": db,
                    **tpl_stats,
                    "eval_basis": "template_direct",
                    "eval_scale": EVAL_SCALE_TEMPLATE,
                }
                if ep_stats is not None:
                    row["episode_blend"] = ep_stats
            else:
                assert ep_stats is not None
                pair_ref = _inc_ep_baseline(
                    ep_tasks, matched_k=int(ep_stats.get("matched_replicates") or 1)
                )
                row = {
                    "a_digest": da,
                    "b_digest": db,
                    **ep_stats,
                    "eval_basis": "episode",
                    "eval_scale": EVAL_SCALE_EPISODE,
                }
                if tpl_stats is not None:
                    row["template_blend"] = tpl_stats
            if pair_ref is not None:
                row["incumbent_ref_score"] = round(pair_ref, 6)
                row["excess_over_incumbent"] = round(float(row["blend_score"]) - pair_ref, 4)
            crashed_pair = [d for d in (da, db) if d in tpl_crashed and d != inc_digest]
            if crashed_pair:
                disqualified_pairwise.append({
                    **row,
                    "disqualified_reason": "template_task_crash",
                    "crashed_digests": crashed_pair,
                })
                continue
            pairwise.append(row)
            if use_tpl_pair:
                assert tpl_stats is not None
                tpl_ref = _inc_tpl_baseline(tpl_tasks)
                tpl_row = {
                    "a_digest": da,
                    "b_digest": db,
                    **tpl_stats,
                    "eval_basis": "template_direct",
                    "eval_scale": EVAL_SCALE_TEMPLATE,
                }
                if tpl_ref is not None:
                    tpl_row["incumbent_ref_score"] = round(tpl_ref, 6)
                    tpl_row["excess_over_incumbent"] = round(float(tpl_stats["blend_score"]) - tpl_ref, 4)
                template_direct_pairwise.append(tpl_row)
            if ep_stats is not None:
                ep_ref = _inc_ep_baseline(
                    ep_tasks, matched_k=int(ep_stats.get("matched_replicates") or 1)
                )
                ep_row = {
                    "a_digest": da,
                    "b_digest": db,
                    **ep_stats,
                    "eval_basis": "episode",
                    "eval_scale": EVAL_SCALE_EPISODE,
                }
                if ep_ref is not None:
                    ep_row["incumbent_ref_score"] = round(ep_ref, 6)
                    ep_row["excess_over_incumbent"] = round(float(ep_stats["blend_score"]) - ep_ref, 4)
                episode_pairwise.append(ep_row)

    has_any_inc_ref = (eff_inc_score is not None) or (eff_inc_tpl_score is not None)

    def _pair_sort_key(item: Mapping[str, Any]) -> tuple[int, int, float, float, float, str, str]:
        tasks_n = int(item.get("tasks") or 0)
        blend_sc = float(item["blend_score"])
        blend_gain = float(item["blend_gain"])
        err_c = float(item["err_corr"]) if item["err_corr"] is not None else 1.0
        a_d = str(item["a_digest"])
        b_d = str(item["b_digest"])
        if not has_any_inc_ref:
            return (-tasks_n, 0, -blend_gain, -blend_sc, err_c, a_d, b_d)
        raw_ref = item.get("incumbent_ref_score")
        if raw_ref is None or not math.isfinite(float(raw_ref)):
            # No same-scale incumbent baseline for this eval_basis: never outrank proven
            # incumbent-beating pairs (Tier 0/1), but rank ahead of proven sub-incumbent pairs (Tier 3).
            return (-tasks_n, 2, -blend_gain, -blend_sc, err_c, a_d, b_d)
        excess = blend_sc - float(raw_ref)
        if excess > 1e-6:
            # Tier 0: strictly beats current incumbent on the same evaluation scale with positive synergy;
            # Tier 1: beats incumbent on the same scale without positive synergy.
            # Rank primarily by excess above incumbent (genuine lift over champion), then blend_gain & diversity.
            tier = 0 if blend_gain > 0.0 else 1
            return (-tasks_n, tier, -excess, -blend_gain, err_c, a_d, b_d)
        # Tier 3: sub-incumbent (<= same-scale incumbent baseline) — never outranks incumbent-beating pairs.
        return (-tasks_n, 3, -excess, -blend_gain, err_c, a_d, b_d)

    pairwise.sort(key=_pair_sort_key)
    template_direct_pairwise.sort(key=_pair_sort_key)
    episode_pairwise.sort(key=_pair_sort_key)
    disqualified_pairwise.sort(key=_pair_sort_key)

    # Collapse metrics must exclude ``seed`` and ancestor incumbents so Round-0 naive baseline
    # never masks genuine candidate basin collapse onto the current incumbent.
    eligible_digests = {
        h_dig
        for h_dig in err_corr_vs_inc
        if h_dig not in ancestor_incumbents and (not has_role_meta or h_dig in candidate_digests)
    }
    corr_vals = [err_corr_vs_inc[h_dig] for h_dig in eligible_digests]
    compared_count = len(corr_vals)
    min_corr = min(corr_vals) if corr_vals else None
    max_corr = max(corr_vals) if corr_vals else None

    # Trailing collapse against the current incumbent: walk backwards over finished rounds matching
    # ``inc_digest`` until >= 2 compared candidates are collected so an early weak outlier cannot mask
    # recent basin collapse. Prefer authoritative final ``round_["candidates"]`` over dropped intermediate
    # relay-stage candidates when present so a weak dropped Stage-1 reject cannot mask final-round collapse.
    recent_digests: set[str] = set()
    for _gen, _idx, r_inc, r_adopted, r_final_cands, r_cands, r_ep_digs in sorted(
        round_records, key=lambda item: (item[0], item[1]), reverse=True
    ):
        if inc_digest:
            if r_inc and r_inc != inc_digest:
                break
            if not r_inc and inc_digest in r_adopted:
                break
        final_elig = r_final_cands & eligible_digests
        round_elig = final_elig if final_elig else ((r_cands if has_role_meta else r_ep_digs) & eligible_digests)
        if not round_elig:
            continue
        recent_digests |= round_elig
        if len(recent_digests) >= 2:
            break
    recent_corr_vals = [err_corr_vs_inc[h_dig] for h_dig in recent_digests]
    recent_compared_count = len(recent_corr_vals)
    recent_min_corr = min(recent_corr_vals) if recent_corr_vals else None
    recent_collapsed_985 = bool(
        recent_compared_count >= 2 and recent_min_corr is not None and recent_min_corr > 0.985
    )
    recent_collapsed_990 = bool(
        recent_compared_count >= 2 and recent_min_corr is not None and recent_min_corr > 0.990
    )

    return {
        "err_corr_vs_incumbent": err_corr_vs_inc,
        "pred_rms_dist_vs_incumbent": pred_rms_dist_vs_inc,
        "historical_err_corr": historical_err_corr,
        "pairwise": pairwise,
        "template_direct_pairwise": template_direct_pairwise,
        "episode_pairwise": episode_pairwise,
        "disqualified_pairwise": disqualified_pairwise,
        "template_crashed_digests": tpl_crashed,
        "by_scale": {
            EVAL_SCALE_TEMPLATE: {
                "err_corr_vs_incumbent": err_corr_by_scale[EVAL_SCALE_TEMPLATE],
                "pred_rms_dist_vs_incumbent": rms_dist_by_scale[EVAL_SCALE_TEMPLATE],
                "pairwise": template_direct_pairwise,
            },
            EVAL_SCALE_EPISODE: {
                "err_corr_vs_incumbent": err_corr_by_scale[EVAL_SCALE_EPISODE],
                "pred_rms_dist_vs_incumbent": rms_dist_by_scale[EVAL_SCALE_EPISODE],
                "pairwise": episode_pairwise,
            },
        },
        "compared_count": compared_count,
        "min_err_corr": min_corr,
        "max_err_corr": max_corr,
        "all_collapsed_985": bool(compared_count >= 2 and min_corr is not None and min_corr > 0.985),
        "all_collapsed_990": bool(compared_count >= 2 and min_corr is not None and min_corr > 0.990),
        "recent_compared_count": recent_compared_count,
        "recent_min_err_corr": recent_min_corr,
        "recent_collapsed_985": recent_collapsed_985,
        "recent_collapsed_990": recent_collapsed_990,
    }


__all__ = [
    "EVERY",
    "convex_blend_evaluation",
    "ensemble_scores",
    "error_correlation",
    "multi_task_error_correlation",
    "multi_task_prediction_rms_distance",
    "version_diversity",
]
