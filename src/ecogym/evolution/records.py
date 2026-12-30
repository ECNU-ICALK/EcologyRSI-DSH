"""Typed episode record helpers and evaluation-scale constants for Layer 8 evolution modules.

Replaces ad-hoc untyped dict flag inspection (``fast_track``, ``reused``, ``zero_variance_paired``,
synthetic ``"zvp:..."`` episode IDs) with a single explicit ``EpisodeKind`` taxonomy while preserving
full backward compatibility when reading legacy ledger records.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from .fold import EVAL_SCALE_EPISODE, EVAL_SCALE_TEMPLATE, SCORED_STATUSES

EPISODE_KIND_REAL = "real"
EPISODE_KIND_FAST_TRACK = "fast_track"
EPISODE_KIND_REUSED_INCUMBENT = "reused_incumbent"
EPISODE_KIND_REUSED_PRIOR_RUN = "reused_prior_run"
EPISODE_KIND_ZVP_COMPUTE_SKIP = "zvp_compute_skip"


class EpisodeKind(StrEnum):
    """Canonical provenance classification for a round episode entry."""

    REAL = EPISODE_KIND_REAL
    FAST_TRACK = EPISODE_KIND_FAST_TRACK
    REUSED_INCUMBENT = EPISODE_KIND_REUSED_INCUMBENT
    REUSED_PRIOR_RUN = EPISODE_KIND_REUSED_PRIOR_RUN
    ZVP_COMPUTE_SKIP = EPISODE_KIND_ZVP_COMPUTE_SKIP


class EvalScale(StrEnum):
    """Evaluation scale of a round or candidate comparison."""

    TEMPLATE_DIRECT = EVAL_SCALE_TEMPLATE
    AGENT_EPISODE = EVAL_SCALE_EPISODE


_VALID_EPISODE_KINDS = frozenset(item.value for item in EpisodeKind)


def episode_kind_of(entry: Mapping[str, Any] | None) -> EpisodeKind:
    """Classify a round episode dict into its canonical ``EpisodeKind`` (backward-compatible with legacy records)."""

    if not isinstance(entry, Mapping):
        return EpisodeKind.REAL
    raw_kind = str(entry.get("episode_kind") or "").strip().lower()
    if raw_kind in _VALID_EPISODE_KINDS:
        return EpisodeKind(raw_kind)
    ep_id = str(entry.get("episode") or "").strip()
    if bool(entry.get("zero_variance_paired")) or ep_id.startswith("zvp:"):
        return EpisodeKind.ZVP_COMPUTE_SKIP
    if bool(entry.get("fast_track")):
        return EpisodeKind.FAST_TRACK
    if bool(entry.get("reused")):
        if bool(entry.get("reused_from_run")):
            return EpisodeKind.REUSED_PRIOR_RUN
        return EpisodeKind.REUSED_INCUMBENT
    return EpisodeKind.REAL


def is_same_run_reuse(entry: Mapping[str, Any] | None) -> bool:
    """True when ``entry`` is a within-run reused duplicate (never True for prior-run Gen-0 imports)."""

    if not isinstance(entry, Mapping):
        return False
    raw_kind = str(entry.get("episode_kind") or "").strip().lower()
    if raw_kind == EPISODE_KIND_REUSED_PRIOR_RUN:
        return False
    return bool(entry.get("reused")) and not bool(entry.get("reused_from_run"))


def is_zvp_compute_skip(entry: Mapping[str, Any] | None) -> bool:
    """True when ``entry`` is a zero-variance compute-skip entry rather than a freshly run episode."""

    return episode_kind_of(entry) is EpisodeKind.ZVP_COMPUTE_SKIP


def source_incumbent_episode_id(entry: Mapping[str, Any] | None) -> str | None:
    """Return the underlying real ledger episode ID referenced by a ZVP compute-skip entry, or ``None``."""

    if not isinstance(entry, Mapping):
        return None
    for key in ("source_incumbent_episode", "paired_incumbent_episode"):
        raw = str(entry.get(key) or "").strip()
        if raw and not raw.startswith(("zvp:", "fast:")):
            return raw
    ep_id = str(entry.get("episode") or "").strip()
    if ep_id and not ep_id.startswith(("zvp:", "fast:")) and not is_zvp_compute_skip(entry):
        return ep_id
    return None


def real_ledger_episode_id(entry: Mapping[str, Any] | None) -> str | None:
    """Return a real ledger episode ID for ``entry``, unwrapping ZVP compute-skip provenance cleanly."""

    if not isinstance(entry, Mapping):
        return None
    if is_zvp_compute_skip(entry):
        return source_incumbent_episode_id(entry)
    ep_id = str(entry.get("episode") or "").strip()
    if not ep_id or ep_id.startswith("zvp:") or ep_id.startswith("fast:"):
        return None
    return ep_id


@dataclass(frozen=True, slots=True)
class TypedEpisodeRecord:
    """Immutable typed view over a round episode record."""

    episode_kind: EpisodeKind
    task: str
    harness: str
    role: str
    status: str
    episode: str | None = None
    candidate: str | None = None
    source_incumbent_episode: str | None = None
    replicate: int = 0
    scored_start: bool = False
    program_digest: str | None = None
    predictions: str | None = None
    predictions_digest: str | None = None

    @classmethod
    def from_mapping(cls, entry: Mapping[str, Any]) -> TypedEpisodeRecord:
        kind = episode_kind_of(entry)
        raw_ep = str(entry.get("episode") or "").strip() or None
        if kind is EpisodeKind.ZVP_COMPUTE_SKIP and raw_ep is not None and raw_ep.startswith("zvp:"):
            raw_ep = None
        src_inc = source_incumbent_episode_id(entry) if kind is EpisodeKind.ZVP_COMPUTE_SKIP else None
        raw_rep = entry.get("replicate", 0)
        rep = int(raw_rep) if isinstance(raw_rep, int) and not isinstance(raw_rep, bool) else 0
        return cls(
            episode_kind=kind,
            task=str(entry.get("task") or ""),
            harness=str(entry.get("harness") or ""),
            role=str(entry.get("role") or ""),
            status=str(entry.get("status") or ""),
            episode=raw_ep,
            candidate=str(entry.get("candidate")) if entry.get("candidate") is not None else None,
            source_incumbent_episode=src_inc,
            replicate=rep,
            scored_start=bool(entry.get("scored_start")),
            program_digest=str(entry.get("program_digest") or "") or None,
            predictions=str(entry.get("predictions") or "") or None,
            predictions_digest=str(entry.get("predictions_digest") or "") or None,
        )

    @property
    def is_zvp_compute_skip(self) -> bool:
        return self.episode_kind is EpisodeKind.ZVP_COMPUTE_SKIP

    @property
    def is_fast_track(self) -> bool:
        return self.episode_kind is EpisodeKind.FAST_TRACK

    @property
    def ledger_episode_id(self) -> str | None:
        if self.is_zvp_compute_skip:
            return self.source_incumbent_episode
        if self.is_fast_track:
            return None
        return self.episode


def build_zvp_compute_skip_entry(
    *,
    cand_name: str,
    cand_digest: str,
    task_id: str,
    rep_idx: int,
    incumbent_entry: Mapping[str, Any],
    provenance: Mapping[str, Any],
    guidance: Any,
    default_score_stage: str,
    default_judge_protocol: str,
) -> dict[str, Any]:
    """Construct a typed ``zvp_compute_skip`` round entry without fabricating fake ledger episode IDs.

    Invariants:
    - ``episode`` is ``None`` (never a fake ``"zvp:..."`` ID that breaks ledger lookups in ``verify.py``);
    - ``episode_kind == "zvp_compute_skip"`` and ``source_incumbent_episode`` points to the underlying
      real ledger episode ID (unwrapping any chained ZVP entry);
    - ``diagnostics`` are copied from ``incumbent_entry`` ONLY when ``incumbent_entry["scored_start"]``
      is True (never copying incumbent inner-agent modified-program diagnostics onto candidate template);
    - ``probes`` are omitted so candidate counterfactual probes are verified on the candidate's own code.
    """

    real_inc_ep = real_ledger_episode_id(incumbent_entry)
    if real_inc_ep is not None and real_inc_ep.startswith("zvp:"):
        real_inc_ep = None
    cand_prog = str(provenance.get("candidate_program_digest") or "").strip()
    inc_scored_start = bool(incumbent_entry.get("scored_start"))
    entry: dict[str, Any] = {
        "episode": None,
        "episode_kind": EPISODE_KIND_ZVP_COMPUTE_SKIP,
        "source_incumbent_episode": real_inc_ep,
        "paired_incumbent_episode": real_inc_ep,
        "task": task_id,
        "harness": cand_digest,
        "role": "candidate",
        "candidate": cand_name,
        "replicate": int(rep_idx),
        "guidance": guidance,
        "attempt": 0,
        "status": str(incumbent_entry.get("status") or "finished"),
        "score": incumbent_entry.get("score"),
        "predictions": incumbent_entry.get("predictions"),
        "predictions_digest": incumbent_entry.get("predictions_digest"),
        "program_digest": cand_prog or incumbent_entry.get("program_digest"),
        "scored_start": inc_scored_start,
        "score_stage": incumbent_entry.get("score_stage", default_score_stage),
        "judge_protocol": incumbent_entry.get("judge_protocol", default_judge_protocol),
        "score_status": incumbent_entry.get("score_status", "ok"),
        "score_rejudged": bool(incumbent_entry.get("score_rejudged", False)),
        "score_limits_match": bool(incumbent_entry.get("score_limits_match", True)),
        "tokens": 0,
        "metered_tokens": 0,
        "seconds": 0.0,
        "reused": True,
        "zero_variance_paired": True,
        "zero_variance_provenance": dict(provenance),
    }
    if inc_scored_start and isinstance(incumbent_entry.get("diagnostics"), Mapping):
        entry["diagnostics"] = dict(incumbent_entry["diagnostics"])
    return entry


__all__ = [
    "EPISODE_KIND_FAST_TRACK",
    "EPISODE_KIND_REAL",
    "EPISODE_KIND_REUSED_INCUMBENT",
    "EPISODE_KIND_REUSED_PRIOR_RUN",
    "EPISODE_KIND_ZVP_COMPUTE_SKIP",
    "EVAL_SCALE_EPISODE",
    "EVAL_SCALE_TEMPLATE",
    "SCORED_STATUSES",
    "EpisodeKind",
    "EvalScale",
    "TypedEpisodeRecord",
    "build_zvp_compute_skip_entry",
    "episode_kind_of",
    "is_same_run_reuse",
    "is_zvp_compute_skip",
    "real_ledger_episode_id",
    "source_incumbent_episode_id",
]
