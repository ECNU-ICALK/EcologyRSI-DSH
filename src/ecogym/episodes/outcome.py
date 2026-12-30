"""Canonical episode outcome, accepted-submission, and provider-starvation classification.

Single source of truth shared across ``episodes/runner.py`` and ``evolution/loop.py``.

Invariants:
- Strict ex-ante validity: ``infra_valid`` depends exclusively on ex-ante execution and
  infrastructure health (never on hidden evaluation score ``Y``, hidden probe pass rate,
  or peer score divergence).
- Closed retry/reuse partition: an episode is eligible for degenerate retry (excluding
  ``infra_failed``, which uses the infra-retry lane) if and only if ``not infra_valid``
  (zero dead zone between retry and incumbent reuse).
- Unified starvation accounting: combines pre-first-byte/intra-stream stalls with
  uncompensated active SSE throttling and relative throughput degradation against the
  calibrated run-lifetime baseline ``baseline_stream_tps`` (fallback ``12.0 tok/s``).
- Never blames the provider when the agent aborted on a degenerate tool-call loop.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

PROVIDER_STARVED_STALL_SHARE = 0.20
PROVIDER_STARVED_LOW_PROGRESS_STALL_SECONDS = 240.0
PROVIDER_STARVED_UNCOMP_DELAY_SHARE = 0.30
PROVIDER_STARVED_RELATIVE_TPS_RATIO = 0.65
PROVIDER_STARVED_FALLBACK_MIN_TPS = 12.0
PROVIDER_STARVED_MIN_CALLS = 3
PROVIDER_STARVED_LOW_PROGRESS_MIN_CALLS = 2
PROVIDER_STARVED_MIN_STREAM_SECONDS = 180.0
PROVIDER_STARVED_ACTIVE_STREAM_SHARE = 0.35
PROVIDER_STARVED_LEGACY_EXCESS_SHARE = 0.25
PROVIDER_STARVED_LEGACY_LOW_PROGRESS_SECONDS = 300.0
PROVIDER_STARVED_LEGACY_LOW_PROGRESS_MIN_CALLS = 4
PROVIDER_STARVED_LEGACY_EXCESS_SECONDS = 600.0
PROVIDER_STARVED_COMBINED_LOSS_SHARE = 0.45
UNCOMPENSATED_LOST_BUDGET_SHARE = 0.25
_LEGACY_SLOW_WAIT_COMP_WEIGHT = 0.75

_INFRA_INVALID_STATUSES = frozenset({"infra_failed", "error", "crashed", "interrupted"})
_SPLIT_TELEMETRY_KEYS = (
    "ttfb_excess_seconds",
    "stream_pause_seconds",
    "throttle_excess_seconds",
    "throttle_compensated_seconds",
    "output_tokens",
    "active_stream_seconds",
    "qualifying_output_tokens",
    "streaming_tokens_per_sec",
    "uncompensated_excess_slow_wait_seconds",
    "baseline_stream_tps",
)


@dataclass(frozen=True, slots=True)
class EpisodeOutcome:
    """Canonical ex-ante outcome classification for a completed episode attempt."""

    status: str  # "finished" | "timeout" | "tool_loop_aborted" | "infra_failed" | "crashed" | "error" | "interrupted"
    termination_reason: str
    tool_loop_aborted: bool
    provider_starved: bool
    has_accepted_submission: bool
    kept_start: bool
    infra_valid: bool
    invalid_reason: str  # "" if infra_valid else ex-ante reason

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _finite_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        return float(value)
    return None


def _exact_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    return None


def _nested_stats(mapping: Mapping[str, Any]) -> Mapping[str, Any]:
    raw = mapping.get("stats")
    return raw if isinstance(raw, Mapping) else {}


def _lookup_float(primary: Mapping[str, Any], secondary: Mapping[str, Any], key: str) -> float | None:
    val = _finite_float(primary.get(key))
    if val is not None:
        return val
    return _finite_float(secondary.get(key))


def _lookup_int(primary: Mapping[str, Any], secondary: Mapping[str, Any], key: str) -> int | None:
    val = _exact_int(primary.get(key))
    if val is not None:
        return val
    return _exact_int(secondary.get(key))


def _is_tool_loop_aborted(payload: Mapping[str, Any]) -> bool:
    stats = _nested_stats(payload)
    return bool(
        payload.get("tool_loop_aborted")
        or stats.get("tool_loop_aborted")
        or str(payload.get("status") or "").strip().lower() == "tool_loop_aborted"
        or str(payload.get("termination_reason") or "").strip().lower() == "tool_loop_aborted"
        or str(stats.get("termination_reason") or "").strip().lower() == "tool_loop_aborted"
    )


def episode_has_accepted_submission(
    finished: Mapping[str, Any],
    scored: Mapping[str, Any] | None = None,
) -> bool:
    """True iff the episode produced an accepted submission replacing the starting program.

    Returns ``True`` iff:
    - ``accepted_submissions > 0``, OR
    - ``scored`` explicitly records ``start is False`` (with a real scored program, never ``digest=None, n=None``), OR
    - ``auto_ratchet`` is truthy, OR
    - ``auto_workspace_ratchet`` is truthy.

    Never fooled by archived rejected submissions (``replaces_start=False``, ``submissions > 0`` while
    ``accepted_submissions == 0`` and ``scored["start"] is True``).
    """

    if not isinstance(finished, Mapping):
        return False
    stats = _nested_stats(finished)
    scored_map: Mapping[str, Any] = (
        scored
        if isinstance(scored, Mapping)
        else (finished.get("scored") if isinstance(finished.get("scored"), Mapping) else {})
    )

    acc_count = _lookup_int(finished, stats, "accepted_submissions")
    if acc_count is not None and acc_count > 0:
        return True

    auto_ratchet = (
        bool(scored_map.get("auto_ratchet"))
        if "auto_ratchet" in scored_map
        else bool(finished.get("auto_ratchet") or stats.get("auto_ratchet"))
    )
    if auto_ratchet:
        return True

    auto_ws_ratchet = (
        bool(scored_map.get("auto_workspace_ratchet"))
        if "auto_workspace_ratchet" in scored_map
        else bool(finished.get("auto_workspace_ratchet") or stats.get("auto_workspace_ratchet"))
    )
    if auto_ws_ratchet:
        return True

    if "start" in scored_map and scored_map.get("start") is False:
        # Guard against runner.py's missing-program record (final is None -> start=False, digest=None, n=None).
        return not (
            "digest" in scored_map and scored_map.get("digest") is None and scored_map.get("n") is None
        )

    # Backwards-compatible fallback for flattened legacy round entries lacking ``accepted_submissions``
    # and nested ``scored``: only trust ``scored_start is False`` when the episode actually had
    # submissions and did not terminate in an unscored infra/error status.
    if (
        acc_count is None
        and not scored_map
        and "scored_start" in finished
        and finished.get("scored_start") is False
    ):
        raw_status = str(finished.get("status") or "").strip().lower()
        subs = _lookup_int(finished, stats, "submissions") or 0
        if raw_status not in _INFRA_INVALID_STATUSES and subs > 0:
            return True

    return False


def combined_provider_loss(
    stats: Mapping[str, Any],
    *,
    budget_seconds: float | None = None,
    has_passing_override: bool | None = None,
) -> tuple[bool, float, float, float]:
    """Single source of truth for combined uncompensated hard-stall + slow-stream/throttle delay.

    Detects timeout episodes without a passing submission where neither standalone hard-stall nor
    standalone slow-stream delay crosses its individual threshold, yet their sum reaches
    ``>= PROVIDER_STARVED_COMBINED_LOSS_SHARE * budget_seconds`` (``0.45 * B``).
    Returns ``(starved, uncomp_hard, uncomp_slow, combined)``.
    """

    if not isinstance(stats, Mapping):
        return False, 0.0, 0.0, 0.0
    nested = _nested_stats(stats)
    raw_status = str(stats.get("status") or nested.get("status") or "").strip().lower()
    if raw_status != "timeout":
        return False, 0.0, 0.0, 0.0
    if _is_tool_loop_aborted(stats):
        return False, 0.0, 0.0, 0.0
    eff_budget = _finite_float(budget_seconds)
    if eff_budget is None:
        eff_budget = _lookup_float(stats, nested, "budget_seconds")
    if eff_budget is None or eff_budget <= 0.0:
        return False, 0.0, 0.0, 0.0
    has_passing = (
        bool(has_passing_override)
        if has_passing_override is not None
        else bool(
            stats.get("has_passing")
            or nested.get("has_passing")
            or episode_has_accepted_submission(stats)
        )
    )
    if has_passing:
        return False, 0.0, 0.0, 0.0

    uncomp_hard = _resolved_uncompensated_lost(stats, nested)
    ttfb_excess = max(0.0, _lookup_float(stats, nested, "ttfb_excess_seconds") or 0.0)
    stream_pause = max(0.0, _lookup_float(stats, nested, "stream_pause_seconds") or 0.0)
    throttle_excess = max(0.0, _lookup_float(stats, nested, "throttle_excess_seconds") or 0.0)
    slow_comp = max(0.0, _lookup_float(stats, nested, "slow_wait_compensated_seconds") or 0.0)
    throttle_comp = max(0.0, _lookup_float(stats, nested, "throttle_compensated_seconds") or 0.0)
    uncomp_slow = max(0.0, (ttfb_excess + stream_pause + throttle_excess) - (slow_comp + throttle_comp))
    combined = uncomp_hard + uncomp_slow
    starved = bool(
        uncomp_hard > 0.0
        and uncomp_slow > 0.0
        and combined >= PROVIDER_STARVED_COMBINED_LOSS_SHARE * eff_budget
    )
    return starved, uncomp_hard, uncomp_slow, combined


def is_provider_starved(
    stats: Mapping[str, Any],
    *,
    budget_seconds: float | None = None,
    baseline_stream_tps: float | None = None,
) -> bool:
    """Canonical unified provider-starvation classifier.

    Detects HTTP-200 slow-streaming and provider-stall starvation using:
    1. True provider stall (``ttfb_excess_seconds + stream_pause_seconds``);
    2. Uncompensated stall + active SSE throttle delay (``>= 0.30 * budget_seconds``);
    3. Relative streaming throughput degradation (``tps < 0.65 * ref_tps`` when calibrated,
       falling back to ``12.0 tok/s`` when uncalibrated).

    Strictly returns ``False`` for ``tool_loop_aborted`` episodes and cleanly ``finished`` episodes.
    """

    if not isinstance(stats, Mapping):
        return False
    nested = _nested_stats(stats)

    if _is_tool_loop_aborted(stats):
        return False

    raw_status = str(stats.get("status") or nested.get("status") or "").strip().lower()
    if raw_status in ("finished", "interrupted", "error", "crashed"):
        return False

    if bool(stats.get("provider_starved") or nested.get("provider_starved")):
        return True

    explicit_split_flag = stats.get("has_split_telemetry")
    has_split_telem = (
        bool(explicit_split_flag)
        if isinstance(explicit_split_flag, bool)
        else any(k in src for src in (stats, nested) for k in _SPLIT_TELEMETRY_KEYS)
    )

    if not has_split_telem and (
        stats.get("provider_starved") is False or nested.get("provider_starved") is False
    ):
        return False

    eff_budget = _finite_float(budget_seconds)
    if eff_budget is None:
        eff_budget = _lookup_float(stats, nested, "budget_seconds")
    budget_s = max(60.0, eff_budget if (eff_budget is not None and eff_budget > 0.0) else 1800.0)

    ref_tps = _finite_float(baseline_stream_tps)
    if ref_tps is None or ref_tps <= 0.0:
        ref_tps = _lookup_float(stats, nested, "baseline_stream_tps")
    if ref_tps is not None and ref_tps <= 0.0:
        ref_tps = None

    ttfb_excess = max(0.0, _lookup_float(stats, nested, "ttfb_excess_seconds") or 0.0)
    stream_pause = max(0.0, _lookup_float(stats, nested, "stream_pause_seconds") or 0.0)
    stall_wait = ttfb_excess + stream_pause
    slow_comp = max(0.0, _lookup_float(stats, nested, "slow_wait_compensated_seconds") or 0.0)

    has_throttle_field = ("throttle_excess_seconds" in stats) or ("throttle_excess_seconds" in nested)
    throttle_excess = max(0.0, _lookup_float(stats, nested, "throttle_excess_seconds") or 0.0)
    throttle_comp = max(0.0, _lookup_float(stats, nested, "throttle_compensated_seconds") or 0.0)
    throttle_measured = (ref_tps is not None) or (throttle_excess > 0.0) or (throttle_comp > 0.0)

    llm_wait = max(0.0, _lookup_float(stats, nested, "llm_wait_seconds") or 0.0)
    explicit_active_stream = _lookup_float(stats, nested, "active_stream_seconds")
    explicit_qual_tokens = _lookup_float(stats, nested, "qualifying_output_tokens")
    has_explicit_active = bool(explicit_active_stream is not None and explicit_active_stream > 0.0)
    active_stream_s = (
        explicit_active_stream
        if has_explicit_active
        else max(0.0, llm_wait - stall_wait)
    )

    tps = _lookup_float(stats, nested, "streaming_tokens_per_sec")
    if tps is None:
        if (
            has_explicit_active
            and explicit_qual_tokens is not None
            and explicit_qual_tokens > 0.0
            and active_stream_s >= 1.0
        ):
            tps = explicit_qual_tokens / active_stream_s
        else:
            out_tokens = _lookup_float(stats, nested, "output_tokens")
            if out_tokens is not None and active_stream_s >= 1.0:
                tps = out_tokens / active_stream_s
            elif active_stream_s >= PROVIDER_STARVED_MIN_STREAM_SECONDS:
                total_tokens = _lookup_float(stats, nested, "tokens")
                if total_tokens is not None and total_tokens > 0.0:
                    upper_bound_tps = total_tokens / active_stream_s
                    if upper_bound_tps < PROVIDER_STARVED_FALLBACK_MIN_TPS:
                        tps = upper_bound_tps

    raw_slow_calls = _lookup_int(stats, nested, "slow_call_count")
    slow_calls = max(0, raw_slow_calls) if raw_slow_calls is not None else 0
    raw_answered = _lookup_int(stats, nested, "answered_calls")
    if raw_answered is None:
        raw_answered = _lookup_int(stats, nested, "llm_calls")
    call_count = max(raw_answered or 0, slow_calls)

    evals = _lookup_int(stats, nested, "local_evaluations") or 0
    subs = _lookup_int(stats, nested, "submissions") or 0
    has_passing = bool(
        stats.get("has_passing")
        or nested.get("has_passing")
        or episode_has_accepted_submission(stats)
    )
    low_progress = (not has_passing) and evals <= 1 and subs == 0

    tps_floor = (
        PROVIDER_STARVED_RELATIVE_TPS_RATIO * ref_tps
        if ref_tps is not None
        else PROVIDER_STARVED_FALLBACK_MIN_TPS
    )
    tps_degraded = bool(tps is not None and tps < tps_floor)

    if has_split_telem:
        # Strictly exogenous guard (matching Rule 5 combined_provider_loss): an episode that already
        # produced a valid accepted submission before timing out MUST NOT be discarded as provider-starved
        # (never peeks at hidden score Y; zero-submission timeouts still classify via Rules 1-5).
        if has_passing:
            return False

        # 1. True provider stall (pre-first-byte queueing + intra-stream silent freezes)
        if stall_wait > 0.0:
            if stall_wait >= PROVIDER_STARVED_STALL_SHARE * budget_s and (
                raw_slow_calls is None or max(slow_calls, 1) >= PROVIDER_STARVED_MIN_CALLS
            ):
                return True
            if (
                low_progress
                and stall_wait >= PROVIDER_STARVED_LOW_PROGRESS_STALL_SECONDS
                and (raw_slow_calls is None or max(slow_calls, 1) >= PROVIDER_STARVED_LOW_PROGRESS_MIN_CALLS)
            ):
                return True

        # 2. Unified uncompensated provider delay (stall + active SSE throttling minus compensations)
        uncomp_stall = max(0.0, stall_wait - slow_comp)
        uncomp_delay = max(0.0, (stall_wait + throttle_excess) - (slow_comp + throttle_comp))
        if uncomp_delay >= PROVIDER_STARVED_UNCOMP_DELAY_SHARE * budget_s:
            if uncomp_stall >= PROVIDER_STARVED_UNCOMP_DELAY_SHARE * budget_s:
                return True
            if tps_degraded:
                return True
            if tps is None and (low_progress or throttle_excess > 0.0):
                return True

        # 3. Legacy uncompensated excess slow wait when active throttling was not calibrated/measured
        if not throttle_measured:
            uncomp_excess = _lookup_float(stats, nested, "uncompensated_excess_slow_wait_seconds")
            if uncomp_excess is None:
                raw_excess = _lookup_float(stats, nested, "excess_slow_wait_seconds")
                if raw_excess is not None:
                    uncomp_excess = max(0.0, raw_excess - slow_comp - throttle_comp)
            slow_calls_ok = (raw_slow_calls is None) or (slow_calls >= PROVIDER_STARVED_MIN_CALLS)
            if (
                uncomp_excess is not None
                and slow_calls_ok
                and uncomp_excess >= PROVIDER_STARVED_UNCOMP_DELAY_SHARE * budget_s
                and (tps_degraded or (tps is None and low_progress))
            ):
                return True

        # 4. Sustained degraded streaming throughput (calibrated relative < 0.65*ref_tps or fallback < 12 tok/s)
        calls_ok = (call_count >= PROVIDER_STARVED_MIN_CALLS) or (
            raw_answered is None and raw_slow_calls is None
        )
        throttle_fully_compensated = bool(
            has_throttle_field
            and throttle_comp > 0.0
            and uncomp_delay < 0.15 * budget_s
            and (tps is None or tps >= PROVIDER_STARVED_FALLBACK_MIN_TPS)
        )
        if (
            tps_degraded
            and not throttle_fully_compensated
            and calls_ok
            and active_stream_s >= PROVIDER_STARVED_MIN_STREAM_SECONDS
            and (active_stream_s >= PROVIDER_STARVED_ACTIVE_STREAM_SHARE * budget_s or low_progress)
        ):
            return True

        # 5. Combined uncompensated hard-stall + slow-stream/throttle delay (>= 0.45 * budget) on timeout
        comb_starved, _uh, _us, _tot = combined_provider_loss(
            stats, budget_seconds=budget_s, has_passing_override=has_passing
        )
        return comb_starved

    # Legacy pre-V27 stubs lacking split telemetry fields fall back cleanly to excess_slow_wait_seconds.
    if has_passing:
        return False
    excess_slow = _lookup_float(stats, nested, "uncompensated_excess_slow_wait_seconds")
    if excess_slow is None:
        raw_excess = _lookup_float(stats, nested, "excess_slow_wait_seconds")
        if raw_excess is not None:
            excess_slow = max(0.0, raw_excess - slow_comp - throttle_comp)
    if excess_slow is None or excess_slow <= 0.0:
        return False
    if raw_slow_calls is not None:
        if (
            excess_slow >= PROVIDER_STARVED_LEGACY_EXCESS_SHARE * budget_s
            and slow_calls >= PROVIDER_STARVED_MIN_CALLS
        ):
            return True
        return bool(
            low_progress
            and excess_slow >= PROVIDER_STARVED_LEGACY_LOW_PROGRESS_SECONDS
            and slow_calls >= PROVIDER_STARVED_LEGACY_LOW_PROGRESS_MIN_CALLS
        )
    return excess_slow >= PROVIDER_STARVED_LEGACY_EXCESS_SECONDS


def _resolved_uncompensated_lost(ep: Mapping[str, Any], stats: Mapping[str, Any]) -> float:
    explicit = _lookup_float(ep, stats, "uncompensated_lost_seconds")
    if explicit is not None:
        return max(0.0, explicit)
    lost = max(
        _lookup_float(ep, stats, "lost_seconds") or 0.0,
        _lookup_float(ep, stats, "stalled_seconds") or 0.0,
    )
    if lost <= 0.0:
        return 0.0
    extended = max(0.0, _lookup_float(ep, stats, "extended_seconds") or 0.0)
    hard_val = _lookup_float(ep, stats, "hard_stall_compensated_seconds")
    slow_val = _lookup_float(ep, stats, "slow_wait_compensated_seconds")
    throttle_val = _lookup_float(ep, stats, "throttle_compensated_seconds")
    if (
        (hard_val is not None and hard_val > 0.0)
        or (slow_val is not None and slow_val > 0.0)
        or (throttle_val is not None and throttle_val > 0.0)
    ):
        hard_comp = min(extended, max(0.0, hard_val or 0.0)) if extended > 0.0 else max(0.0, hard_val or 0.0)
    elif extended > 0.0:
        excess_slow = max(0.0, _lookup_float(ep, stats, "excess_slow_wait_seconds") or 0.0)
        if excess_slow > 0.0:
            est_slow_comp = min(extended, _LEGACY_SLOW_WAIT_COMP_WEIGHT * excess_slow)
            hard_comp = max(0.0, extended - est_slow_comp)
        else:
            hard_comp = extended
    else:
        hard_comp = 0.0
    return max(0.0, lost - hard_comp)


def classify_episode_outcome(
    ep: Mapping[str, Any],
    *,
    scored: Mapping[str, Any] | None = None,
    budget_seconds: float | None = None,
    baseline_stream_tps: float | None = None,
) -> EpisodeOutcome:
    """Classify an episode attempt strictly from ex-ante execution and infrastructure telemetry.

    Normalizes both new V30 ``status == "tool_loop_aborted"`` and legacy V28/V29
    ``status == "timeout" + termination_reason == "tool_loop_aborted"`` records identically.
    Never inspects hidden evaluation score ``Y``, hidden probe pass rate, or peer scores.
    """

    stats = _nested_stats(ep) if isinstance(ep, Mapping) else {}
    scored_map: Mapping[str, Any] = (
        scored
        if isinstance(scored, Mapping)
        else (ep.get("scored") if isinstance(ep, Mapping) and isinstance(ep.get("scored"), Mapping) else {})
    )
    raw_status = str(ep.get("status") or "").strip().lower() if isinstance(ep, Mapping) else ""
    raw_term = str(
        (ep.get("termination_reason") if isinstance(ep, Mapping) else None)
        or stats.get("termination_reason")
        or ""
    ).strip().lower()
    tool_loop_aborted = _is_tool_loop_aborted(ep) if isinstance(ep, Mapping) else False

    if tool_loop_aborted and raw_status not in _INFRA_INVALID_STATUSES:
        status = "tool_loop_aborted"
    else:
        status = raw_status or "unknown"

    termination_reason = (
        "tool_loop_aborted"
        if tool_loop_aborted
        else (raw_term or status)
    )

    provider_starved = (
        is_provider_starved(
            ep,
            budget_seconds=budget_seconds,
            baseline_stream_tps=baseline_stream_tps,
        )
        if isinstance(ep, Mapping)
        else False
    )

    has_accepted = (
        episode_has_accepted_submission(ep, scored=scored)
        if isinstance(ep, Mapping)
        else False
    )
    kept_start = bool(
        isinstance(ep, Mapping)
        and (ep.get("kept_start") or ep.get("explicit_keep_start") or stats.get("explicit_keep_start"))
    )
    auto_ws_ratchet = bool(
        scored_map.get("auto_workspace_ratchet")
        if "auto_workspace_ratchet" in scored_map
        else (
            isinstance(ep, Mapping)
            and (ep.get("auto_workspace_ratchet") or stats.get("auto_workspace_ratchet"))
        )
    )

    eff_budget = _finite_float(budget_seconds)
    if eff_budget is None and isinstance(ep, Mapping):
        eff_budget = _lookup_float(ep, stats, "budget_seconds")
    uncomp_lost = _resolved_uncompensated_lost(ep, stats) if isinstance(ep, Mapping) else 0.0

    exit_code = _lookup_int(ep, stats, "exit_code") if isinstance(ep, Mapping) else None
    raw_evals = _lookup_int(ep, stats, "local_evaluations") if isinstance(ep, Mapping) else None
    explicit_zero_evals = raw_evals is not None and raw_evals == 0
    raw_subs = _lookup_int(ep, stats, "submissions") if isinstance(ep, Mapping) else None
    zero_subs = (raw_subs or 0) == 0
    fast_track = bool(
        isinstance(ep, Mapping)
        and (
            ep.get("fast_track")
            or stats.get("fast_track")
            or ep.get("template_only_fast_track")
            or stats.get("template_only_fast_track")
        )
    )

    # Strictly 6 ex-ante infra_valid=False conditions (zero conditioning on hidden outcome Y):
    invalid_reason = ""
    if status in _INFRA_INVALID_STATUSES:
        invalid_reason = f"status_{status}"
    elif provider_starved:
        invalid_reason = "provider_starved"
    elif (
        eff_budget is not None
        and eff_budget > 0.0
        and uncomp_lost > UNCOMPENSATED_LOST_BUDGET_SHARE * eff_budget
    ):
        invalid_reason = "uncompensated_lost_seconds"
    elif tool_loop_aborted and not auto_ws_ratchet and not has_accepted:
        invalid_reason = "tool_loop_aborted"
    elif (status == "timeout" or exit_code not in (0, None)) and not has_accepted and not kept_start:
        invalid_reason = (
            "timeout_without_accepted_submission"
            if status == "timeout"
            else "nonzero_exit_without_accepted_submission"
        )
    elif (
        status == "finished"
        and not fast_track
        and explicit_zero_evals
        and zero_subs
        and not kept_start
        and not has_accepted
    ):
        invalid_reason = "zero_work_premature_exit"

    return EpisodeOutcome(
        status=status,
        termination_reason=termination_reason,
        tool_loop_aborted=tool_loop_aborted,
        provider_starved=provider_starved,
        has_accepted_submission=has_accepted,
        kept_start=kept_start,
        infra_valid=not bool(invalid_reason),
        invalid_reason=invalid_reason,
    )


__all__ = [
    "PROVIDER_STARVED_ACTIVE_STREAM_SHARE",
    "PROVIDER_STARVED_COMBINED_LOSS_SHARE",
    "PROVIDER_STARVED_FALLBACK_MIN_TPS",
    "PROVIDER_STARVED_LEGACY_EXCESS_SECONDS",
    "PROVIDER_STARVED_LEGACY_EXCESS_SHARE",
    "PROVIDER_STARVED_LEGACY_LOW_PROGRESS_MIN_CALLS",
    "PROVIDER_STARVED_LEGACY_LOW_PROGRESS_SECONDS",
    "PROVIDER_STARVED_LOW_PROGRESS_MIN_CALLS",
    "PROVIDER_STARVED_LOW_PROGRESS_STALL_SECONDS",
    "PROVIDER_STARVED_MIN_CALLS",
    "PROVIDER_STARVED_MIN_STREAM_SECONDS",
    "PROVIDER_STARVED_RELATIVE_TPS_RATIO",
    "PROVIDER_STARVED_STALL_SHARE",
    "PROVIDER_STARVED_UNCOMP_DELAY_SHARE",
    "UNCOMPENSATED_LOST_BUDGET_SHARE",
    "EpisodeOutcome",
    "classify_episode_outcome",
    "combined_provider_loss",
    "episode_has_accepted_submission",
    "is_provider_starved",
]
