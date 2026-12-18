"""Domain-agnostic physical-unit isolation registry for suites and holdout verification.

Domain packs whose episodes re-use underlying physical experimental units (for example,
re-slicing panels across pooled and out-of-distribution folds) can register a stage-level
physical-unit inventory provider per dataset. When any task in a suite or holdout set uses
a dataset marked ``strict_disjoint=True``, pre-start suite checks and holdout leakage
audits enforce:

1. Zero intersection between training and holdout development physical units.
2. Zero intersection between development and sealed (validation / final_test) physical units.
3. Optional OOD treatment/stratum separation between ``calibration_fit + calibration_uq``
   and ``model_selection`` when a domain pack supplies a treatment-extractor callback.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

PhysicalUnit = tuple[Any, ...]
StageUnitProvider = Callable[[str, str], dict[str, set[PhysicalUnit]] | None]
OodTreatmentExtractor = Callable[[str, dict[str, set[PhysicalUnit]]], tuple[set[Any], set[Any]] | None]


@dataclass(frozen=True, slots=True)
class _PhysicalUnitRegistration:
    provider: StageUnitProvider
    strict_disjoint: bool = False
    ood_treatments: OodTreatmentExtractor | None = None


_PROVIDERS: dict[str, _PhysicalUnitRegistration] = {}


def register_physical_unit_provider(
    dataset_id: str,
    provider: StageUnitProvider,
    *,
    strict_disjoint: bool = False,
    ood_treatments: OodTreatmentExtractor | None = None,
) -> None:
    """Register a physical-unit inventory provider for ``dataset_id``."""

    _PROVIDERS[str(dataset_id)] = _PhysicalUnitRegistration(
        provider=provider,
        strict_disjoint=bool(strict_disjoint),
        ood_treatments=ood_treatments,
    )


def _resolve_task_units(
    task_ref: str,
) -> tuple[str, str, dict[str, set[PhysicalUnit]], _PhysicalUnitRegistration] | None:
    from .spec import task_spec

    try:
        spec = task_spec(task_ref)
    except (KeyError, ValueError):
        return None
    if len(spec.episodes) != 1:
        return None
    reg = _PROVIDERS.get(spec.dataset)
    if reg is None:
        return None
    ep = spec.episodes[0]
    stages = reg.provider(spec.dataset, ep)
    if stages is None:
        return None
    return spec.dataset, ep, stages, reg


def dev_physical_units(task_ref: str) -> set[PhysicalUnit]:
    """Return physical development units (``calibration_fit | calibration_uq | model_selection``) for ``task_ref``."""

    resolved = _resolve_task_units(task_ref)
    if resolved is None:
        return set()
    _, _, stages, _ = resolved
    return set().union(
        stages.get("calibration_fit", set()),
        stages.get("calibration_uq", set()),
        stages.get("model_selection", set()),
    )


def sealed_physical_units(task_ref: str) -> set[PhysicalUnit]:
    """Return physical sealed units (``validation | final_test``) for ``task_ref``."""

    resolved = _resolve_task_units(task_ref)
    if resolved is None:
        return set()
    _, _, stages, _ = resolved
    return set().union(stages.get("validation", set()), stages.get("final_test", set()))


def uses_strict_physical_isolation(task_refs: Sequence[str]) -> bool:
    """True when any task reference in ``task_refs`` belongs to a ``strict_disjoint`` dataset."""

    from .spec import task_spec

    for ref in task_refs:
        try:
            spec = task_spec(ref)
        except (KeyError, ValueError):
            continue
        reg = _PROVIDERS.get(spec.dataset)
        if reg is not None and reg.strict_disjoint:
            return True
    return False


def check_suite_physical_isolation(
    train_refs: Sequence[str],
    holdout_refs: Sequence[str],
    *,
    suite_id: str = "",
) -> list[str]:
    """Verify physical-unit train/holdout zero-intersection, sealed protection, and OOD treatment isolation."""

    prefix = f"suite {suite_id}: " if suite_id else ""
    violations: list[str] = []
    train_dev: set[PhysicalUnit] = set()
    holdout_dev: set[PhysicalUnit] = set()
    sealed_all: set[PhysicalUnit] = set()

    for side, refs, dev_acc in (("train", train_refs, train_dev), ("holdout", holdout_refs, holdout_dev)):
        for ref in refs:
            resolved = _resolve_task_units(ref)
            if resolved is None:
                continue
            _ds, ep, stages, reg = resolved
            dev_units = set().union(
                stages.get("calibration_fit", set()),
                stages.get("calibration_uq", set()),
                stages.get("model_selection", set()),
            )
            sealed_units = set().union(stages.get("validation", set()), stages.get("final_test", set()))
            dev_acc.update(dev_units)
            sealed_all.update(sealed_units)
            if dev_units & sealed_units:
                violations.append(
                    f"{prefix}{ref} ({side}) overlaps {len(dev_units & sealed_units)} physical dev/sealed units"
                )
            if reg.ood_treatments is not None:
                pair = reg.ood_treatments(ep, stages)
                if pair is not None:
                    cal_t, ms_t = pair
                    overlap_t = sorted(cal_t & ms_t)
                    if overlap_t:
                        violations.append(
                            f"{prefix}{ref} ({side}) OOD calibration_fit+calibration_uq overlaps "
                            f"model_selection treatments {overlap_t}"
                        )

    cross_overlap = train_dev & holdout_dev
    if cross_overlap:
        violations.append(
            f"{prefix}train and holdout share {len(cross_overlap)} physical development units (must be 0)"
        )
    if (train_dev | holdout_dev) & sealed_all:
        violations.append(
            f"{prefix}development and sealed pools share {len((train_dev | holdout_dev) & sealed_all)} "
            "physical units (must be 0)"
        )
    return violations


__all__ = [
    "PhysicalUnit",
    "check_suite_physical_isolation",
    "dev_physical_units",
    "register_physical_unit_provider",
    "sealed_physical_units",
    "uses_strict_physical_isolation",
]
